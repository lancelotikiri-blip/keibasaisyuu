"""モデルが市場より当たる / 回収率が高い「条件」を探す。2023-25 で選び、2026 で確認するだけ (選び直さない)。

  python segment_search.py --scores-wf <wf scores> --scores-ho <holdout scores> --features <features.csv.gz> \
      --payouts payouts.csv.gz,ledger/payouts_new.csv --model rank_elo_perf --out reports/segments.md

多重比較の対策:
- 条件は事前に決めた一覧 (1条件 / 2条件の組み合わせ) だけ。2026 は選ぶときに一切見ない
- 採用基準 (2023-25): 点数 >= MIN_BETS、回収率 >= 100%、3年中2年以上で 100% 以上、最大払戻を除いても 100% 以上
- 同じ探索を「人気順で買った場合」にも行い、偶然でどれくらい通るかの目安にする
"""
import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from rank_roi import load_scores, pay_lookup, key  # noqa: E402

MIN_BETS = 150
BETS = [("単勝", "tansho", 1), ("複勝", "fukusho", 1), ("ワイド1-2", "wide", 2), ("馬連1-2", "umaren", 2)]


def race_table(d, col, pay, feats):
    """1レース1行: モデル1位の馬の属性・レース条件・各買い方の払戻。"""
    d = d.assign(_s=d[col].astype(float)).sample(frac=1, random_state=0)
    d["_rk"] = d.groupby("race_id")._s.rank(ascending=False, method="first")
    d["_pop"] = d.groupby("race_id").odds.rank(method="first")
    top = d[d._rk <= 2].sort_values(["race_id", "_rk"])
    t1 = top[top._rk == 1].set_index("race_id")
    t2 = top[top._rk == 2].set_index("race_id")
    r = pd.DataFrame(index=t1.index)
    r["year"] = t1.date.dt.year
    r["um1"], r["um2"] = t1.um, t2.um.reindex(t1.index)
    r["人気(1位の馬)"] = pd.cut(t1._pop, [0, 1, 3, 6, 99], labels=["1番人気", "2-3番人気", "4-6番人気", "7番人気以下"])
    r["単勝オッズ(1位の馬)"] = pd.cut(t1.odds, [0, 3, 6, 10, 20, 9999], labels=["3倍未満", "3-6倍", "6-10倍", "10-20倍", "20倍以上"])
    gap = t1._s - t2._s.reindex(t1.index)
    r["自信(1位と2位の差)"] = pd.qcut(gap.rank(method="first"), 3, labels=["小", "中", "大"])
    f = feats.set_index(["race_id", "um"])
    fi = f.reindex(list(zip(t1.index, t1.um.astype(int))))
    fi.index = t1.index
    r["芝ダ"] = fi.surface.values
    r["距離"] = pd.cut(fi.distance, [0, 1400, 1800, 2200, 9999], labels=["~1400", "1401-1800", "1801-2200", "2201~"]).values
    r["頭数"] = pd.cut(d.groupby("race_id").size().reindex(t1.index), [0, 10, 14, 18], labels=["10頭以下", "11-14頭", "15-18頭"]).values
    r["クラス"] = fi.class_rank.map(lambda v: f"class_rank={int(v)}" if pd.notna(v) else "不明").values
    r["競馬場"] = fi.venue.values
    r["馬場"] = fi.going.values
    r["キャリア(1位の馬)"] = pd.cut(fi.h_n, [-1, 2, 5, 10, 999], labels=["0-2戦", "3-5戦", "6-10戦", "11戦以上"]).values
    r["ハンデ戦"] = np.where(fi.wt_type_handicap.fillna(0).values > 0, "ハンデ", "定量等")
    for name, bt, n in BETS:
        nums_list = [[u1] if n == 1 else [u1, u2] for u1, u2 in zip(r.um1, r.um2)]
        r[name] = [pay.get((rid, bt, key(bt, [int(x) for x in nums])), 0.0) if all(pd.notna(nums)) else 0.0
                   for rid, nums in zip(r.index, nums_list)]
    return r


def seg_stats(r, mask, bet):
    x = r.loc[mask, bet].values
    if len(x) == 0:
        return None
    yrs = r.loc[mask, "year"].values
    by = {y: x[yrs == y].mean() / 100 for y in np.unique(yrs)}
    roi = x.mean() / 100
    ex = (x.sum() - x.max()) / (100 * len(x))
    return {"n": len(x), "hit": (x > 0).mean(), "roi": roi, "roi_exmax": ex, "years": by}


def search(r, dims, years_needed=2):
    out = []
    conds = []
    for dmn in dims:
        for v in r[dmn].dropna().unique():
            conds.append(((dmn, v),))
    for a, b in itertools.combinations(dims, 2):
        for va in r[a].dropna().unique():
            for vb in r[b].dropna().unique():
                conds.append(((a, va), (b, vb)))
    for cond in conds:
        m = np.ones(len(r), bool)
        for dmn, v in cond:
            m &= (r[dmn] == v).values
        if m.sum() < MIN_BETS:
            continue
        for name, _, _ in BETS:
            s = seg_stats(r, m, name)
            ok = (s["roi"] >= 1.0 and s["roi_exmax"] >= 1.0
                  and sum(v >= 1.0 for v in s["years"].values()) >= years_needed)
            out.append({"cond": cond, "bet": name, **s, "pass": ok})
    return pd.DataFrame(out), len(conds)


def label(cond):
    return " かつ ".join(f"{d}={v}" for d, v in cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-wf", required=True)
    ap.add_argument("--scores-ho", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--model", default="rank_elo_perf")
    ap.add_argument("--out")
    a = ap.parse_args()
    feats = pd.read_csv(a.features, usecols=["race_id", "um", "surface", "distance", "class_rank", "venue", "going",
                                             "h_n", "wt_type_handicap"], dtype={"race_id": str})
    feats["um"] = pd.to_numeric(feats.um, errors="coerce").astype("Int64")
    dims = ["人気(1位の馬)", "単勝オッズ(1位の馬)", "自信(1位と2位の差)", "芝ダ", "距離", "頭数", "クラス", "競馬場", "馬場",
            "キャリア(1位の馬)", "ハンデ戦"]
    res = {}
    tables = {}
    for tag, path in [("wf", a.scores_wf), ("ho", a.scores_ho)]:
        d = load_scores(path)
        pay, have, _ = pay_lookup(a.payouts, d)
        d = d[d.race_id.isin(have)]
        if tag == "wf":
            d = d[d.date.dt.year <= 2025]
        for col in [a.model, "market"]:
            tables[(tag, col)] = race_table(d, col, pay, feats)
    lines = [f"# 条件探し: {a.model} (2023-25 で選び、2026 で確認)", "",
             f"採用基準 (2023-25): 点数 {MIN_BETS} 以上 / 回収率 100% 以上 / 最大払戻を除いても 100% 以上 / 3年中2年以上で 100% 以上", ""]
    sel = {}
    for col, nm in [(a.model, "新モデル"), ("market", "人気順 (偶然の目安)")]:
        df, ncond = search(tables[("wf", col)], dims)
        passed = df[df["pass"]].sort_values("roi", ascending=False)
        sel[col] = passed
        lines += [f"## {nm}: 調べた条件 {ncond} 通り × 買い方 {len(BETS)} = {len(df)} 件 (点数が足りたもの) → 基準を通過 {len(passed)} 件", ""]
    # 2026 で確認
    for col, nm in [(a.model, "新モデル"), ("market", "人気順")]:
        passed = sel[col]
        if passed.empty:
            continue
        r26 = tables[("ho", col)]
        rows = []
        for _, p in passed.iterrows():
            m = np.ones(len(r26), bool)
            for dmn, v in p.cond:
                m &= (r26[dmn] == v).values
            s = seg_stats(r26, m, p.bet) if m.sum() else None
            rows.append({"条件": label(p.cond), "買い方": p.bet,
                         "2023-25 点数": p.n, "2023-25 的中率": f"{p.hit*100:.1f}%", "2023-25 回収率": f"{p.roi*100:.0f}%",
                         "年別": " / ".join(f"{v*100:.0f}" for v in p.years.values()),
                         "2026 点数": s["n"] if s else 0,
                         "2026 回収率": f"{s['roi']*100:.0f}%" if s else "-",
                         "_r26": s["roi"] if s else np.nan, "_n26": s["n"] if s else 0, "_x": s["roi"] * s["n"] * 100 if s else 0})
        t = pd.DataFrame(rows)
        tot_n = t._n26.sum()
        pooled = t._x.sum() / (100 * tot_n) if tot_n else np.nan
        n_hold = int((t._r26 >= 1).sum())
        lines += [f"## {nm}: 通過した条件の 2026 での成績",
                  f"- 2026 で 100% 以上だった条件: {n_hold} / {len(t)}。通過した条件を全部買った場合の 2026 回収率 (重複あり): {pooled*100:.1f}% ({tot_n} 点)", "",
                  C.df_to_md(t.drop(columns=["_r26", "_n26", "_x"])), ""]
    text = "\n".join(lines)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
