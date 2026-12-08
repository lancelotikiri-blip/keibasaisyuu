"""図解の流れ (学習 2016-23 → 較正 2024 → EV → 1/4ケリー) に「自信度の高いレースだけ買う」を加えて検証する。

  自信度: 1位の予想勝率 (p1) / 1位と2位の差 (gap)。しきい値 (上位 X%) は 2024 年 (学習に使っていない年) の分布で決める。
  買い方を 2024 年の成績だけで1つ選び、2025・2026 年で確認する。2025・2026 は選ぶときに見ない。

  python flow_confident.py --config ... --raw ... --agari ... --payouts ... --out report.md [--cache preds.csv.gz]
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from flow_backtest import BANK0, FMAX, KELLY, est_odds, load  # noqa: E402
from rank_lab import ODDS_COLS, lgb_params  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402
from rating_features import PERF_FEATURES, RATING_FEATURES  # noqa: E402
from venue_features import VENUE_FEATURES  # noqa: E402

TOPS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
YEARS = [2024, 2025, 2026]


def predict(a, cfg):
    from sklearn.isotonic import IsotonicRegression
    import lightgbm as lgb
    df = load(a, cfg)
    yr = df.date.dt.year
    tr, va = ((yr >= 2016) & (yr <= 2023)).values, (yr == 2024).values
    base = [f for f in cfg["features"] if f not in ODDS_COLS and f in df.columns]
    fsets = {"cur": base, "new": base + RATING_FEATURES + [c for c in PERF_FEATURES + VENUE_FEATURES if c in df]}
    y = (df.finish_rank == 1).astype(int).values
    out = df.loc[yr >= 2024, ["race_id", "date", "um", "odds", "finish_rank"]].copy()
    for k, feats in fsets.items():
        X = C.prepare_X(df, feats)
        m = lgb.LGBMClassifier(**lgb_params({}))
        m.fit(X[tr], y[tr])
        raw = m.predict_proba(X)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw[va], y[va])
        out[f"p_{k}"] = iso.predict(raw)[(yr >= 2024).values]
        print(f"[info] {k} 学習・較正", flush=True)
    return out


def race_table(d, pcol, pay):
    """レースごとに、自信度と各買い方の (賭け割合, 払戻倍率) を作る。"""
    rows = []
    for rid, g in d.groupby("race_id", sort=False):
        if rid not in pay["races"] or len(g) < 5:
            continue
        p = g[pcol].values / g[pcol].values.sum()
        o = g.odds.values.astype(float)
        um = g.um.astype(int).values
        srt = np.argsort(-p)
        t1, t2 = srt[0], srt[1]
        q = (1 / o) / (1 / o).sum()
        o_pl, _ = est_odds(q, len(g))
        # 複勝1位の的中確率 (モデル, Harville)
        from flow_backtest import harville_top3, place_n
        i, j, k, pr = harville_top3(p)
        mpl = place_n(len(g))
        p_pl = pr[np.any(np.stack([i, j, k][:mpl]) == t1, 0)].sum() if mpl else 0
        rec = {"race_id": rid, "date": g.date.iloc[0], "year": g.date.iloc[0].year, "p1": p[t1], "gap": p[t1] - p[t2],
               "win_mult": pay["map"].get((rid, "tansho", str(um[t1])), 0) / 100,
               "pl_mult": pay["map"].get((rid, "fukusho", str(um[t1])), 0) / 100,
               "ev_win": p[t1] * o[t1], "f_win": max(0, (p[t1] * o[t1] - 1) / (o[t1] - 1)),
               "ev_pl": p_pl * o_pl[t1], "f_pl": max(0, (p_pl * o_pl[t1] - 1) / (o_pl[t1] - 1)) if o_pl[t1] > 1 else 0,
               "odds1": o[t1]}
        # 全馬 EV≥1.10 の単勝 (図解どおり)
        ev = p * o
        sel = np.nonzero(ev >= 1.10)[0]
        rec["all_bets"] = [((p[x] * o[x] - 1) / (o[x] - 1), pay["map"].get((rid, "tansho", str(um[x])), 0) / 100) for x in sel]
        rows.append(rec)
    return pd.DataFrame(rows)


def sim(bets_by_race):
    """bets_by_race: [(割合のリスト, 払戻倍率のリスト)] をレース順に。1/4 ケリー、レース合計 FMAX まで。"""
    bank, peak, mdd, n, hit, st_sum, ret_sum, flat_ret = BANK0, BANK0, 0.0, 0, 0, 0, 0, 0
    for fr, mu in bets_by_race:
        fr = np.minimum(np.array(fr) * KELLY, FMAX)
        if fr.sum() > FMAX:
            fr *= FMAX / fr.sum()
        r_st = r_ret = 0
        for f, m in zip(fr, mu):
            n += 1
            hit += m > 0
            flat_ret += m
            s = int(bank * f // 100) * 100
            if s < 100:
                continue
            r_st += s
            r_ret += s * m
        bank += r_ret - r_st
        st_sum += r_st
        ret_sum += r_ret
        peak = max(peak, bank)
        mdd = max(mdd, 1 - bank / peak)
    return dict(n=n, hit=hit / n if n else np.nan, roi=ret_sum / st_sum if st_sum else np.nan,
                flat=flat_ret / n if n else np.nan, bank=bank, mdd=mdd)


STRATS = {
    "単勝 全馬EV≥1.10": lambda r: (r.all_bets and ([b[0] for b in r.all_bets], [b[1] for b in r.all_bets])) or None,
    "単勝1位 EV≥1.00": lambda r: ([r.f_win], [r.win_mult]) if r.ev_win >= 1.0 else None,
    "単勝1位 EV≥1.10": lambda r: ([r.f_win], [r.win_mult]) if r.ev_win >= 1.10 else None,
    "複勝1位 推定EV≥1.00": lambda r: ([r.f_pl], [r.pl_mult]) if r.ev_pl >= 1.0 else None,
    "単勝1位 常に資金1%": lambda r: ([0.04], [r.win_mult]),   # ×1/4 で資金の 1%
    "複勝1位 常に資金2%": lambda r: ([0.08], [r.pl_mult]),   # ×1/4 で資金の 2%
}


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "raw", "agari", "payouts", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    t0 = time.time()
    cfg = C.load_config(a.config)
    if a.cache and pathlib.Path(a.cache).exists():
        d = pd.read_csv(a.cache, dtype={"race_id": str}, parse_dates=["date"])
    else:
        d = predict(a, cfg)
        if a.cache:
            d.to_csv(a.cache, index=False)
    print(f"[info] 予測 {len(d):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    pmap, races, nbad = pay_lookup(a.payouts, d.rename(columns={"finish_rank": "finish"}))
    pay = {"map": pmap, "races": races}

    L = ["# 図解の流れ + 自信度の高いレースに絞る (学習 2016-23 / 較正・選択 2024 / テスト 2025・2026)", "",
         "- 自信度のしきい値は 2024 年の分布で決める (例: 上位10% = 2024 年に p1 が上位10% に入る値以上)",
         "- 買い方は **2024 年の成績だけ** で選ぶ (資金 10万円・1/4ケリーで最終資金が最大、かつ 60 点以上)。2025・2026 はそのまま当てはめるだけ",
         "- 「常に資金1%/2%」はケリーを使わない定率買い。複勝の EV は単勝オッズからの推定配当で判断 (精算は実際の払戻)",
         "- 確定オッズでの計算 (実際より楽観的)", ""]
    for k, label in [("cur", "現行の特徴量"), ("new", "新しい特徴量 (レーティング+指数+競馬場)")]:
        rt = race_table(d.sort_values(["date", "race_id"]), f"p_{k}", pay)
        print(f"[info] {k} レース表 ({time.time()-t0:.0f}s)", flush=True)
        thr = {c: {t: rt.loc[rt.year == 2024, c].quantile(1 - t) if t < 1 else -1 for t in TOPS} for c in ["p1", "gap"]}
        res = []
        for c in ["p1", "gap"]:
            for t in TOPS:
                if t == 1.0 and c == "gap":
                    continue
                for sname, fn in STRATS.items():
                    row = {"自信度": "全レース" if t == 1 else f"{'1位の予想勝率' if c == 'p1' else '1位と2位の差'} 上位{t:.0%}",
                           "馬券": sname}
                    for y0 in YEARS:
                        sub = rt[(rt.year == y0) & (rt[c] >= thr[c][t])]
                        bl = [b for b in (fn(r) for r in sub.itertuples()) if b]
                        row[y0] = sim(bl)
                    res.append(row)
        ok = [r for r in res if r[2024]["n"] >= 60]
        best = max(ok, key=lambda r: r[2024]["bank"])
        # 1点100円の回収率で選んだ場合も
        best_flat = max(ok, key=lambda r: r[2024]["flat"])

        def fmt(s):
            if not s["n"]:
                return "– | – | – | –"
            return f"{s['n']} | {s['hit']:.0%} | {s['flat']:.0%} | {int(s['bank']):,}"

        L += [f"## {label}", "",
              f"- 2024 の最終資金で選んだ買い方: **{best['自信度']} / {best['馬券']}**",
              f"- 2024 の1点100円回収率で選んだ買い方: **{best_flat['自信度']} / {best_flat['馬券']}**", "",
              "| 自信度 | 馬券 | 2024 点数 | 的中 | 回収(100円) | 資金 | 2025 点数 | 的中 | 回収(100円) | 資金 | 2026 点数 | 的中 | 回収(100円) | 資金 |",
              "|---|---|" + "---|" * 12]
        res_sorted = sorted(res, key=lambda r: -r[2024]["bank"])
        for r in res_sorted:
            mark = " ★" if r is best else (" ☆" if r is best_flat else "")
            L.append(f"| {r['自信度']}{mark} | {r['馬券']} | " + " | ".join(fmt(r[y]) for y in YEARS) + " |")
        L += ["", "★ = 2024 の最終資金で選んだもの、☆ = 2024 の1点100円回収率で選んだもの。資金は 10万円から1/4ケリー (定率買いはその割合) で1年間続けた結果。", ""]
        # まとめ用: 2025・2026 の両方で 100円回収率 100% 超え
        both = [r for r in res if r[2025]["n"] >= 30 and r[2026]["n"] >= 30 and r[2025]["flat"] >= 1 and r[2026]["flat"] >= 1]
        L.append(f"- 2025・2026 の両方で1点100円の回収率が100%を超えた組み合わせ: {len(both)} / {len(res)} " +
                 ("(" + ", ".join(f"{r['自信度']} / {r['馬券']} (2024: {r[2024]['flat']:.0%})" for r in both) + ")" if both else ""))
        L.append("")
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
