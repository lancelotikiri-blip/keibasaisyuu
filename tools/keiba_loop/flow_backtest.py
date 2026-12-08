"""図解の流れ (時間分割 → LightGBM 単勝/複勝 → 等調回帰で較正 → Brier → EV≥1.10 → 1/4ケリー → 資金曲線) をそのまま検証する。

  学習 2016-2023 / 較正 2024 / テスト 2025 (+ 2026 は追加の確認)。モデルは1回だけ学習し、テスト年では作り直さない。
  特徴量にオッズは入れない。オッズは EV の計算 (買うかどうか) にだけ使う。

  A. 単勝のみ: EV = p × 単勝オッズ ≥ 1.10 の馬に 1/4 ケリーで賭ける (1レースの合計は資金の 20% まで)
  B. 同時ケリー: 単勝・複勝・馬連を、Harville で作った1-3着の全シナリオで log 資金の期待値が最大になるように配分 (×1/4)
     複勝・馬連は発走前のオッズがデータに無いので、単勝オッズから Harville で推定した配当で EV を計算し、
     実際の払戻で精算する。

  python flow_backtest.py --config ks_local_feat.yaml --raw ... --agari ... --payouts ... --out report.md
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from rank_lab import ODDS_COLS, lgb_params  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402
from rating_features import PERF_FEATURES, RATING_FEATURES, add_perf_index, add_ratings  # noqa: E402
from venue_features import VENUE_FEATURES, add_venue_features  # noqa: E402

BANK0, KELLY, FMAX, EV_MIN = 100_000, 0.25, 0.20, 1.10
TAKE = {"fukusho": 0.20, "umaren": 0.225}


def load(a, cfg):
    df = C.load_data(cfg)
    df["date"] = pd.to_datetime(df["date"])
    df["race_id"] = df["race_id"].astype(str)
    df = df[df.finish_rank.notna()].reset_index(drop=True)
    df = add_ratings(df)
    raw = pd.concat([pd.read_csv(p, usecols=["race_id", "um", "time_diff_win"], low_memory=False) for p in a.raw.split(",")])
    raw = raw.astype({"race_id": str}).drop_duplicates(["race_id", "um"], keep="last")
    raw["um"] = pd.to_numeric(raw.um, errors="coerce")
    df["um"] = pd.to_numeric(df.um, errors="coerce")
    df = add_perf_index(df.merge(raw, on=["race_id", "um"], how="left"))
    vd, vcols = add_venue_features(df, a.agari)
    vd["um"] = pd.to_numeric(vd.um, errors="coerce")
    df = df.merge(vd[["race_id", "um"] + vcols].drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
    comp = C.complete_race_mask(df.odds, df.race_id, df.get("field_size"))
    return df[comp.values].reset_index(drop=True)


def harville_top3(p):
    """p: 勝率 (合計1)。全ての (1着,2着,3着) の確率を返す。"""
    n = len(p)
    i, j, k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    ok = (i != j) & (j != k) & (i != k)
    i, j, k = i[ok], j[ok], k[ok]
    pr = p[i] * p[j] / (1 - p[i]) * p[k] / (1 - p[i] - p[j])
    return i, j, k, pr


def place_n(n):
    return 0 if n <= 4 else (2 if n <= 7 else 3)


def est_odds(q, n):
    """単勝の市場確率 q から、複勝・馬連の推定オッズ (Harville)。"""
    i, j, k, pr = harville_top3(q)
    m = place_n(n)
    pl = np.zeros(n)
    for pos, arr in enumerate([i, j, k][:m]):
        np.add.at(pl, arr, pr)
    pair = np.zeros((n, n))
    np.add.at(pair, (np.minimum(i, j), np.maximum(i, j)), pr)
    o_pl = np.where(pl > 0, np.maximum(1.0, (1 - TAKE["fukusho"]) / np.maximum(pl, 1e-9)), 0)
    o_pair = np.where(pair > 0, (1 - TAKE["umaren"]) / np.maximum(pair, 1e-12), 0)
    return o_pl, o_pair


def joint_kelly(P, R):
    """P: シナリオ確率, R: シナリオ×馬券 の払戻倍率。log 資金の期待値を最大化する賭け割合 (合計 ≤ FMAX)。"""
    from scipy.optimize import minimize
    m = R.shape[1]

    def f(x):
        w = 1 - x.sum() + R @ x
        return -(P * np.log(np.maximum(w, 1e-9))).sum()

    def g(x):
        w = np.maximum(1 - x.sum() + R @ x, 1e-9)
        return -((P / w)[:, None] * (R - 1)).sum(0)

    x0 = np.full(m, 0.001)
    res = minimize(f, x0, jac=g, method="SLSQP", bounds=[(0, FMAX)] * m,
                   constraints=[{"type": "ineq", "fun": lambda x: FMAX - x.sum()}], options={"maxiter": 100})
    return np.clip(res.x, 0, None)


def simulate(d, pay, pcol, mode):
    """d: テスト年の行。レースを日付順に処理し、資金を更新する。"""
    bank, peak, maxdd = BANK0, BANK0, 0.0
    curve, recs = [], []
    for rid, g in d.sort_values(["date", "race_id"]).groupby("race_id", sort=False):
        if rid not in pay["races"]:
            continue
        p = g[pcol].values
        p = p / p.sum()
        o = g.odds.values.astype(float)
        um = g.um.astype(int).values
        n = len(g)
        bets = []  # (種類, 組番, 割合, 推定オッズ)
        if mode == "win":
            ev = p * o
            f = np.where(ev >= EV_MIN, (p * o - 1) / (o - 1), 0) * KELLY
            f = np.minimum(f, FMAX)
            if f.sum() > FMAX:
                f *= FMAX / f.sum()
            bets = [("tansho", str(um[x]), f[x], o[x]) for x in np.nonzero(f > 0)[0]]
        else:
            q = (1 / o) / (1 / o).sum()
            o_pl, o_pair = est_odds(q, n)
            i, j, k, pr = harville_top3(p)
            m = place_n(n)
            cand = []
            for x in range(n):
                cand.append(("tansho", (x,), o[x], i == x))
                if m:
                    cand.append(("fukusho", (x,), o_pl[x], np.any(np.stack([i, j, k][:m]) == x, 0)))
            for x in range(n):
                for y in range(x + 1, n):
                    cand.append(("umaren", (x, y), o_pair[x, y], ((i == x) & (j == y)) | ((i == y) & (j == x))))
            sel = [(bt, c, od, hit) for bt, c, od, hit in cand if od > 0 and pr[hit].sum() * od >= EV_MIN]
            sel = sorted(sel, key=lambda t: -pr[t[3]].sum() * t[2])[:8]
            if sel:
                R = np.stack([hit * od for _, _, od, hit in sel], 1).astype(float)
                fr = joint_kelly(pr, R) * KELLY
                bets = [(bt, "-".join(str(um[x]) for x in sorted(c, key=lambda z: um[z])), fx, od)
                        for (bt, c, od, _), fx in zip(sel, fr) if fx > 1e-4]
        stake_tot = ret_tot = 0
        for bt, combo, frac, od in bets:
            st = int(bank * frac // 100) * 100
            if st < 100:
                continue
            ret = pay["map"].get((rid, bt, combo), 0.0) / 100 * st
            stake_tot += st
            ret_tot += ret
            recs.append({"race_id": rid, "year": g.date.iloc[0].year, "bet": bt, "stake": st, "ret": ret,
                         "flat_ret": pay["map"].get((rid, bt, combo), 0.0), "est_odds": od})
        bank += ret_tot - stake_tot
        peak = max(peak, bank)
        maxdd = max(maxdd, 1 - bank / peak)
        curve.append((g.date.iloc[0], bank))
    return pd.DataFrame(recs), pd.DataFrame(curve, columns=["date", "bank"]), maxdd


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--agari", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.isotonic import IsotonicRegression
    import lightgbm as lgb
    t0 = time.time()
    cfg = C.load_config(a.config)
    df = load(a, cfg)
    print(f"[info] 読み込み {len(df):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    yr = df.date.dt.year
    tr, va = (yr >= 2016) & (yr <= 2023), yr == 2024
    base = [f for f in cfg["features"] if f not in ODDS_COLS and f in df.columns]
    fsets = {"現行の特徴量": base,
             "新しい特徴量 (レーティング+指数+競馬場)": base + RATING_FEATURES +
             [c for c in PERF_FEATURES + VENUE_FEATURES if c in df]}
    d_pay = df.rename(columns={"finish_rank": "finish"})
    pmap, races, nbad = pay_lookup(a.payouts, d_pay)
    pay = {"map": pmap, "races": races}
    y_win = (df.finish_rank == 1).astype(int).values
    y_pl = (df.finish_rank <= 3).astype(int).values
    mkt = C.market_prob(df.odds, df.race_id).values

    L = ["# 図解の流れで検証 (時間分割 → 単勝/複勝モデル → 等調回帰 → EV≥1.10 → 1/4ケリー)", "",
         "- 学習 2016-2023 / 較正 (等調回帰) 2024 / テスト 2025。2026 は追加の確認 (同じモデル・同じ較正のまま)",
         "- 特徴量にオッズは入れない。オッズは EV の計算にだけ使う",
         f"- 資金 {BANK0:,} 円から開始、1/4 ケリー、1レースの賭け金は資金の {FMAX:.0%} まで、100円単位",
         "- 単勝オッズは **確定オッズ** (図解は前日オッズ。データに無いため。確定オッズの方が楽観的になりやすい)",
         "- 同時ケリーの複勝・馬連は発走前オッズが無いので、単勝オッズから Harville で推定した配当で EV を判断し、実際の払戻で精算",
         f"- 払戻データに不備のあるレース {nbad} 件は除外", ""]
    curves = {}
    for fname, feats in fsets.items():
        X = C.prepare_X(df, feats)
        P = {}
        for tgt, y in [("win", y_win), ("place", y_pl)]:
            m = lgb.LGBMClassifier(**lgb_params({}))
            m.fit(X[tr.values], y[tr.values])
            raw = m.predict_proba(X)[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw[va.values], y[va.values])
            P[tgt] = (raw, iso.predict(raw))
        print(f"[info] {fname} 学習・較正 ({time.time()-t0:.0f}s)", flush=True)
        df["p_win"] = P["win"][1]
        L += [f"## {fname}", "", "### 較正の評価 (Brier スコア, 小さいほど良い)", "",
              "| 年 | 単勝 生 | 単勝 較正後 | 単勝 市場 (参考) | 複勝 生 | 複勝 較正後 | 1位が1着 |", "|---|---|---|---|---|---|---|"]
        for y0 in [2025, 2026]:
            s = (yr == y0).values
            dd = df[s]
            top = dd.loc[dd.groupby("race_id").p_win.idxmax()]
            L.append(f"| {y0} | {brier(P['win'][0][s], y_win[s]):.4f} | {brier(P['win'][1][s], y_win[s]):.4f} | "
                     f"{brier(mkt[s], y_win[s]):.4f} | {brier(P['place'][0][s], y_pl[s]):.4f} | "
                     f"{brier(P['place'][1][s], y_pl[s]):.4f} | {(top.finish_rank == 1).mean():.1%} |")
        L += ["", "1頭ずつの Brier は「勝つ/勝たない」の2択なので、どのモデルでも 0.06 前後になる (図解の 0.20 基準は満たすが、差を見るには小さすぎる)。", ""]
        for mode, label in [("win", "A. 単勝のみ (EV≥1.10, 1/4ケリー)"), ("joint", "B. 同時ケリー (単勝・複勝・馬連)")]:
            L += [f"### {label}", "", "| 年 | 買ったレース | 点数 | 的中率 | 回収率 (ケリー金額) | 回収率 (1点100円) | 資金 (開始→終了) | 最大ドローダウン |",
                  "|---|---|---|---|---|---|---|---|"]
            for y0 in [2025, 2026]:
                rec, cur, dd_ = simulate(df[(yr == y0).values], pay, "p_win", mode)
                curves[(fname, mode, y0)] = cur
                if rec.empty:
                    L.append(f"| {y0} | 0 | – | – | – | – | – | – |")
                    continue
                L.append(f"| {y0} | {rec.race_id.nunique()} | {len(rec)} | {(rec.ret > 0).mean():.1%} | "
                         f"{rec.ret.sum()/rec.stake.sum():.0%} | {rec.flat_ret.sum()/(100*len(rec)):.0%} | "
                         f"{BANK0:,} → {int(cur.bank.iloc[-1]):,} | {dd_:.0%} |")
                if mode == "joint":
                    by = rec.groupby("bet").agg(n=("stake", "size"), stake=("stake", "sum"), ret=("ret", "sum"),
                                                hit=("ret", lambda s: (s > 0).mean()))
                    L.append("|  | 内訳 | " + " / ".join(f"{b}: {r.n}点 的中{r.hit:.0%} 回収{r.ret/r.stake:.0%}"
                                                       for b, r in by.iterrows()) + " | | | | | |")
                print(f"[info] {fname} {mode} {y0} ({time.time()-t0:.0f}s)", flush=True)
            L.append("")
    # 資金曲線の図
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for ax, mode, ttl in [(axes[0], "win", "単勝のみ"), (axes[1], "joint", "同時ケリー")]:
            for (fname, md, y0), cur in curves.items():
                if md == mode and not cur.empty:
                    ax.plot(cur.date, cur.bank, label=f"{fname[:6]} {y0}")
            ax.axhline(BANK0, color="gray", lw=0.8)
            ax.set_title(ttl)
            ax.legend(fontsize=8)
        fig.tight_layout()
        png = pathlib.Path(a.out).with_suffix(".png")
        fig.savefig(png, dpi=110)
        L += [f"![資金曲線]({png.name})", ""]
    except Exception as e:  # noqa: BLE001
        print("[warn] 図を作れませんでした", e)
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
