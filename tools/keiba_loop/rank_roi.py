"""rank_lab.py の予測スコアで馬券を買った場合の回収率。

  python rank_roi.py --scores reports/roi_wf/rank_lab_wf_scores.csv.gz --payouts payouts.csv.gz,ledger/payouts_new.csv \
      [--fit-from <別期間の scores>] --out reports/roi.md

- 「上位をそのまま買う」: 単勝1位 / 複勝1位 / 馬連1-2 / ワイド1-2 / 馬単1→2 / 三連複1-2-3 / 三連単1→2→3 (各100円)
- 「期待値で買う」(単勝): スコアをレース内 softmax で勝率に直し (温度 T は勝ち馬の対数尤度最大で決める)、勝率 × 確定オッズ >= 閾値
  T は --fit-from を指定するとその期間で決める (2026 の確認では 2023-25 で決めた T を使う)
- 確定オッズ・確定払戻で計算するので、実際の購入 (締切前) より楽観的な上限
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from bet_simulator import ORDERED, SUSPECT_RATIO, TAKEOUT, normalize_payouts  # noqa: E402

META = {"race_id", "finish", "um", "odds", "date", "Unnamed: 0"}


def load_scores(path):
    d = pd.read_csv(path, dtype={"race_id": str})
    d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")])
    d["um"] = pd.to_numeric(d.um, errors="coerce").astype("Int64")
    d["date"] = pd.to_datetime(d.date)
    return d.dropna(subset=["um"])


def logscore(d, col):
    s = d[col].astype(float)
    if col == "market":  # -odds → 市場の勝率の log
        p = C.market_prob(-s, d.race_id)
        return np.log(p.clip(lower=1e-9))
    if s.between(0, 1).all():  # 確率を出すモデル
        return np.log(s.clip(lower=1e-9))
    # 順位付けモデルのスコアは fold (= 年ごとに学習したモデル) ごとに尺度が違うので、モデル単位 (年) で標準化する。
    # 結果は使わず予想の分布だけで揃えるので、本番でも学習データのスコア分布で同じことができる
    g = s.groupby(d.date.dt.year)
    return (s - g.transform("mean")) / g.transform("std")


def softmax_p(d, ls, T):
    z = ls * T
    z = z - z.groupby(d.race_id).transform("max")
    e = np.exp(z)
    return e / e.groupby(d.race_id).transform("sum")


def fit_T(d, ls):
    best = (None, -1e9)
    for T in np.r_[np.linspace(0.2, 3.0, 57)]:
        p = softmax_p(d, ls, T)
        ll = np.log(p[d.finish == 1].clip(lower=1e-12)).mean()
        if ll > best[1]:
            best = (T, ll)
    return best[0]


def _harville(pm, nums, bt):
    from itertools import permutations
    def seq(order):
        pr, used = 1.0, 0.0
        for u in order:
            q = pm.get(u)
            if q is None or used >= 1:
                return np.nan
            pr *= q / (1 - used)
            used += q
        return pr
    if bt in ("umatan", "sanrentan"):
        return seq(nums)
    if bt in ("umaren", "sanrenpuku"):
        return sum(seq(o) for o in permutations(nums))
    if bt == "wide":  # 2頭とも3着内 ≈ 馬連の確率の約3倍 (粗い近似, 15倍の判定には十分)
        return 3 * sum(seq(o) for o in permutations(nums))
    return np.nan


def pay_lookup(paths, d):
    """払戻 → dict。単勝オッズから推定した配当の SUSPECT_RATIO 倍を超える払戻 (読み取りエラー) があるレースは除外する。"""
    p = pd.concat([pd.read_csv(x, dtype={"race_id": str}) for x in paths.split(",")])
    # 馬番 (combo) が抜けた払戻行があるレースは、当たりが 0 円扱いになるので除外する (約1%のレース)
    nocombo = set(p.loc[p["combo"].isna() & p["payout"].notna(), "race_id"].astype(str))
    p = normalize_payouts(p).drop_duplicates(["race_id", "bet_type", "combo"], keep="last")
    mp = C.market_prob(d.odds, d.race_id)
    pmap = {}
    for r, u, q in zip(d.race_id, d.um, mp):
        pmap.setdefault(r, {})[int(u)] = q
    bad = set()
    ex = p[p.bet_type.isin(["umaren", "wide", "umatan", "sanrenpuku", "sanrentan"]) & p.race_id.isin(pmap)]
    for r, bt, c, v in zip(ex.race_id, ex.bet_type, ex.combo, ex.payout):
        nums = [int(x) for x in str(c).split("-") if x.isdigit()]
        pr = _harville(pmap[r], nums, bt)
        if np.isfinite(pr) and pr > 0 and v / 100 > SUSPECT_RATIO * (1 - TAKEOUT[bt]) / pr:
            bad.add(r)
    # 勝ち馬の馬番が単勝の払戻と一致しないレース (払戻データの馬番ずれ: 札幌・函館・新潟・小倉に多い) も除外
    tan = p[p.bet_type == "tansho"].groupby("race_id").combo.apply(lambda s: set(s.astype(str)))
    w = d[d.finish == 1].groupby("race_id").um.apply(lambda s: set(str(int(x)) for x in s))
    w = w[w.index.isin(tan.index)]
    mis = {r for r, u in w.items() if not (u & tan[r])}
    print(f"[info] 勝ち馬の馬番が単勝払戻と一致しないレース {len(mis)} 件を全モデル共通で除外")
    bad |= mis
    print(f"[info] 払戻が推定配当の {SUSPECT_RATIO:.0f} 倍を超える (読み取りエラーの疑い) レース {len(bad)} 件を全モデル共通で除外")
    print(f"[info] 払戻の馬番が抜けているレース {len(nocombo)} 件を全モデル共通で除外")
    bad |= nocombo
    p = p[~p.race_id.isin(bad)]
    return {(r, b, c): v for r, b, c, v in zip(p.race_id, p.bet_type, p.combo, p.payout)}, set(p.race_id), len(bad)


def key(bt, nums):
    return "-".join(str(int(x)) for x in (nums if bt in ORDERED else sorted(nums)))


def top_pick_bets(d, col, pay):
    d = d.assign(_s=d[col].astype(float)).sample(frac=1, random_state=0)
    d["_rk"] = d.groupby("race_id")._s.rank(ascending=False, method="first")
    top = d[d._rk <= 3].sort_values(["race_id", "_rk"])
    rows = []
    for rid, g in top.groupby("race_id", sort=False):
        u = g.um.tolist()
        if len(u) < 3:
            continue
        rec = {"race_id": rid, "year": g.date.iloc[0].year}
        for name, bt, nums in [("単勝 1位", "tansho", u[:1]), ("複勝 1位", "fukusho", u[:1]),
                               ("馬連 1-2位", "umaren", u[:2]), ("ワイド 1-2位", "wide", u[:2]),
                               ("馬単 1→2位", "umatan", u[:2]), ("三連複 1-3位", "sanrenpuku", u[:3]),
                               ("三連単 1→2→3位", "sanrentan", u[:3])]:
            rec[name] = pay.get((rid, bt, key(bt, nums)), 0.0)
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(ret, stake=None, years=None):
    ret = np.asarray(ret, float)
    stake = np.full(len(ret), 100.0) if stake is None else np.asarray(stake, float)
    m = stake > 0
    if m.sum() == 0:
        return {"点数": 0}
    roi, lo, hi = C.race_bootstrap_roi(stake, ret, n=1000)
    out = {"点数": int((stake[m] / 100).sum()), "的中率": f"{(ret[m] > 0).mean() * 100:.1f}%",
           "回収率": f"{roi * 100:.1f}%", "95%区間": f"{lo * 100:.0f}〜{hi * 100:.0f}%",
           "最大払戻を除く": f"{(ret.sum() - ret.max()) / stake.sum() * 100:.1f}%"}
    if years is not None:
        for y in sorted(set(years)):
            k = (years == y) & m
            out[f"{y}年"] = f"{ret[k].sum() / stake[k].sum() * 100:.0f}%" if stake[k].sum() else "-"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--fit-from")
    ap.add_argument("--models", default="")
    ap.add_argument("--names", default="market=人気,win_base=現行,win_elo_perf=現行+指数,rank_elo_perf=順位付け+レーティング+指数")
    ap.add_argument("--title", default="回収率")
    ap.add_argument("--out")
    a = ap.parse_args()
    names = dict(x.split("=", 1) for x in a.names.split(","))
    d = load_scores(a.scores)
    pay, have, nbad = pay_lookup(a.payouts, d)
    d = d[d.race_id.isin(have)]
    yc = d.groupby(d.date.dt.year).race_id.nunique()
    d = d[d.date.dt.year.isin(yc[yc >= 300].index)]  # 数日分しかない年は外す
    models = a.models.split(",") if a.models else [c for c in d.columns if c not in META]
    fit_d = load_scores(a.fit_from) if a.fit_from else d
    lines = [f"# {a.title}", "", f"- レース数 {d.race_id.nunique():,} (払戻データがあるレース)。確定オッズ・確定払戻での計算 (楽観的な上限)",
             f"- 払戻の読み取りエラー・馬番ずれが疑われるレース {nbad} 件は全モデル共通で除外", ""]

    # 1. 上位をそのまま買う
    lines += ["## 1. 予想の上位をそのまま買った場合 (各 100 円)", ""]
    for col in models:
        tb = top_pick_bets(d, col, pay)
        rows = {bt: summarize(tb[bt].values, years=tb.year.values) for bt in tb.columns if bt not in ("race_id", "year")}
        t = pd.DataFrame(rows).T
        t.index.name = names.get(col, col)
        lines += [f"### {names.get(col, col)}", C.df_to_md(t.reset_index()), ""]

    # 2. 期待値で単勝を買う
    lines += ["## 2. 期待値 (予想勝率 × 確定オッズ) で単勝を買った場合", ""]
    rows = {}
    yrs = d.date.dt.year.values
    for col in [m for m in models if m != "market"]:
        T = fit_T(fit_d, logscore(fit_d, col)) if col != "market" else 1.0
        p = softmax_p(d, logscore(d, col), T)
        ev = p * d.odds
        win = (d.finish == 1).values
        ret_all = np.where(win, d.odds.values * 100, 0.0)
        nm = names.get(col, col)
        for thr, cap in [(1.0, 999), (1.2, 999), (1.5, 999), (1.0, 20), (1.2, 20), (1.2, 10)]:
            buy = ((ev >= thr) & (d.odds <= cap)).values
            lab = f"EV>={thr}" + (f" かつ {cap}倍以下" if cap < 999 else "")
            rows[f"{nm}: {lab}"] = {"T": round(T, 2), **summarize(np.where(buy, ret_all, 0), np.where(buy, 100.0, 0), yrs)}
        # 人気と食い違ったときに1位を買う
        rk = d.assign(_s=d[col].astype(float)).groupby("race_id")._s.rank(ascending=False, method="first")
        fav = d.groupby("race_id").odds.rank(method="first") == 1
        buy = ((rk == 1) & ~fav).values
        rows[f"{nm}: 1位が1番人気でないとき単勝"] = {"T": round(T, 2), **summarize(np.where(buy, ret_all, 0), np.where(buy, 100.0, 0), yrs)}
    t = pd.DataFrame(rows).T
    t.index.name = "戦略"
    lines += [C.df_to_md(t.reset_index()), ""]
    text = "\n".join(lines)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
