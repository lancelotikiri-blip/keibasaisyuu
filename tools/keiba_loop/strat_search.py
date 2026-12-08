"""レース選び × 馬券の組み立て を仕組み化して、年ごとに安定して「回収率も的中率も高い」ものを選べるか検証する。

  python strat_search.py --scores-wf <wf scores> --scores-ho <holdout scores> --payouts ... --model rank_elo_perf --out x.md

戦略 = レースの絞り方 (自信度の種類 × 上位何% × 1位の馬の単勝オッズ帯) × 馬券の組み立て (11 通り)
選び方 (前向き検証):
  - 2023-24 だけで戦略を選ぶ → 2025 で成績を見る
  - 2023-25 だけで戦略を選ぶ → 2026 で成績を見る
  しきい値 (上位何%) の値も選ぶ期間のデータで決め、テストの年にはそのまま当てはめる
選ぶ基準 (年ごとの安定を重視):
  score = 選ぶ期間の各年の回収率の最小値 (一番悪い年の回収率)。ただし 1年あたり 80 レース以上、レース単位の的中率 >= MIN_HIT
同じ手順を「人気順」にもかけ、選び方だけでどれくらい良く見えるか (選択の偏り) の目安にする
"""
import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from rank_roi import fit_T, key, load_scores, logscore, pay_lookup, softmax_p  # noqa: E402

MIN_HIT = 0.20
MIN_RACES_PER_YEAR = 80
TOPS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
CRITS = ["p1", "gap", "top3", "value", "none"]
ODDS_BANDS = {"全部": (0, 1e9), "3倍未満": (0, 3), "3-6倍": (3, 6), "6-10倍": (6, 10), "10-20倍": (10, 20), "6倍以上": (6, 1e9)}
# 馬券の組み立て: (名前, [(券種, 何位の馬の組), ...])  各100円
BETSETS = {
    "単勝1": [("tansho", (1,))],
    "複勝1": [("fukusho", (1,))],
    "単勝1+複勝1": [("tansho", (1,)), ("fukusho", (1,))],
    "ワイド1-2": [("wide", (1, 2))],
    "ワイド1-2,1-3": [("wide", (1, 2)), ("wide", (1, 3))],
    "複勝1+ワイド1-2": [("fukusho", (1,)), ("wide", (1, 2))],
    "馬連1-2": [("umaren", (1, 2))],
    "馬連1-2,1-3": [("umaren", (1, 2)), ("umaren", (1, 3))],
    "馬単1→2": [("umatan", (1, 2))],
    "三連複1-2-3": [("sanrenpuku", (1, 2, 3))],
    "三連複1軸-2,3,4": [("sanrenpuku", (1, 2, 3)), ("sanrenpuku", (1, 2, 4)), ("sanrenpuku", (1, 3, 4))],
}


def race_frame(d, col, pay, T):
    d = d.copy()
    d["p"] = softmax_p(d, logscore(d, col), T).values
    d = d.sample(frac=1, random_state=0)
    d["rk"] = d.groupby("race_id").p.rank(ascending=False, method="first")
    top = d[d.rk <= 4].sort_values(["race_id", "rk"])
    g = top.groupby("race_id")
    r = pd.DataFrame({"year": g.date.first().dt.year, "p1": g.p.nth(0).values, "p2": g.p.nth(1).values,
                      "p3": g.p.nth(2).values, "odds1": g.odds.nth(0).values}, index=g.size().index)
    r["gap"] = r.p1 - r.p2
    r["top3"] = r.p1 + r.p2 + r.p3
    r["value"] = np.where(r.odds1 <= 20, r.p1 * r.odds1, -1)
    r["none"] = 0.0
    ums = g.um.apply(list)
    for name, legs in BETSETS.items():
        ret = np.zeros(len(r))
        for i, (rid, u) in enumerate(zip(ums.index, ums.values)):
            for bt, pos in legs:
                if max(pos) <= len(u):
                    ret[i] += pay.get((rid, bt, key(bt, [int(u[k - 1]) for k in pos])), 0.0)
        r["ret:" + name] = ret
    return r


def stats(r, mask, name):
    x = r.loc[mask, "ret:" + name].values
    stake = 100.0 * len(BETSETS[name])
    yrs = r.loc[mask, "year"].values
    out = {"races": len(x), "hit": (x > 0).mean() if len(x) else np.nan,
           "roi": x.sum() / (stake * len(x)) if len(x) else np.nan, "years": {}}
    for y in np.unique(r.year):
        k = yrs == y
        out["years"][int(y)] = (int(k.sum()), (x[k] > 0).mean() if k.any() else np.nan,
                                x[k].sum() / (stake * k.sum()) if k.any() else np.nan)
    return out


def masks(r_sel, r_all):
    """選ぶ期間 r_sel でしきい値を決め、r_all に同じしきい値を当てはめた mask を返す。"""
    for crit, top, (bname, (lo, hi)) in itertools.product(CRITS, TOPS, ODDS_BANDS.items()):
        if crit == "none" and top < 1:
            continue
        if crit != "none" and top == 1:
            continue
        thr = r_sel[crit].quantile(1 - top) if top < 1 else -np.inf
        if crit == "value":
            thr = max(thr, 0)
        band = lambda r, lo=lo, hi=hi: (r.odds1 >= lo) & (r.odds1 < hi)  # noqa: E731
        yield (crit, top, bname), (lambda r, thr=thr, crit=crit, band=band: (r[crit] >= thr) & band(r))


def select(r, sel_years):
    rs = r[r.year.isin(sel_years)]
    rows = []
    for spec, f in masks(rs, r):
        m_sel = f(rs).values
        for name in BETSETS:
            s = stats(rs, m_sel, name)
            ys = [s["years"].get(y, (0, np.nan, np.nan)) for y in sel_years]
            if min(v[0] for v in ys) < MIN_RACES_PER_YEAR or s["hit"] < MIN_HIT:
                continue
            rows.append({"spec": spec, "bet": name, "f": f, "score": min(v[2] for v in ys),
                         "roi": s["roi"], "hit": s["hit"], "races": s["races"],
                         "yr": " / ".join(f"{v[2]*100:.0f}" for v in ys)})
    return pd.DataFrame(rows).sort_values("score", ascending=False)


def fmt_spec(spec):
    crit, top, band = spec
    names = {"p1": "1位の予想勝率", "gap": "1位と2位の差", "top3": "上位3頭の合計", "value": "1位の期待値", "none": "全レース"}
    s = names[crit] + (f" 上位{int(top*100)}%" if crit != "none" else "")
    return s + ("" if band == "全部" else f" かつ 1位が{band}")


def evaluate(r, cand, test_year, k=10):
    out = []
    for _, c in cand.head(k).iterrows():
        m = c.f(r).values & (r.year == test_year).values
        s = stats(r, m, c.bet)
        y = s["years"].get(test_year, (0, np.nan, np.nan))
        out.append({"レースの選び方": fmt_spec(c.spec), "馬券": c.bet, "選ぶ期間 年別回収率": c.yr,
                    "選ぶ期間 的中率": f"{c.hit*100:.0f}%", "選ぶ期間 回収率": f"{c.roi*100:.0f}%",
                    f"{test_year} レース数": y[0], f"{test_year} 的中率": f"{y[1]*100:.0f}%" if y[0] else "-",
                    f"{test_year} 回収率": f"{y[2]*100:.0f}%" if y[0] else "-", "_t": y[2], "_n": y[0],
                    "_ret": y[2] * y[0] * 100 * len(BETSETS[c.bet]) if y[0] else 0, "_stake": y[0] * 100 * len(BETSETS[c.bet])})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-wf", required=True)
    ap.add_argument("--scores-ho", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--model", default="rank_elo_perf")
    ap.add_argument("--out")
    a = ap.parse_args()
    dw = load_scores(a.scores_wf)
    dw = dw[dw.date.dt.year <= 2025]
    dh = load_scores(a.scores_ho)
    pw, hw, _ = pay_lookup(a.payouts, dw)
    ph, hh, _ = pay_lookup(a.payouts, dh)
    dw, dh = dw[dw.race_id.isin(hw)], dh[dh.race_id.isin(hh)]
    n_strat = sum(1 for _ in masks(pd.DataFrame({c: [0.0] for c in CRITS + ["odds1"]}), None)) * len(BETSETS)
    lines = ["# レース選び × 馬券の組み立ての仕組み化 (前向き検証)", "",
             f"- 戦略の候補: {n_strat} 通り (自信度 {len(CRITS)} 種 × 上位% × 1位の単勝オッズ帯 {len(ODDS_BANDS)} × 馬券 {len(BETSETS)} 通り)",
             f"- 選ぶ基準: 選ぶ期間の **一番悪い年の回収率** が高い順。条件: 1年 {MIN_RACES_PER_YEAR} レース以上、的中率 (レース単位) {MIN_HIT*100:.0f}% 以上",
             "- 2023-24 で選んで 2025 を見る / 2023-25 で選んで 2026 を見る。テストの年は選ぶときに使わない",
             "- 確定オッズ・確定払戻での計算 (実際の購入より楽観的)。払戻データの不備があるレースは除外", ""]
    summary = []
    for col, nm in [(a.model, "新モデル"), ("market", "人気順 (選び方の偏りの目安)")]:
        T = fit_T(dw, logscore(dw, col)) if col != "market" else 1.0
        r = pd.concat([race_frame(dw, col, pw, T), race_frame(dh, col, ph, T)])
        lines += [f"## {nm}", ""]
        for sel_years, test in [([2023, 2024], 2025), ([2023, 2024, 2025], 2026)]:
            cand = select(r, sel_years)
            ev = evaluate(r, cand, test)
            top1 = ev.iloc[0]
            pooled = ev._ret.sum() / ev._stake.sum()
            summary.append({"ランキング": nm, "選ぶ期間": f"{sel_years[0]}-{str(sel_years[-1])[2:]}", "テスト年": test,
                            "1位の戦略": f"{top1['レースの選び方']} / {top1['馬券']}",
                            "選ぶ期間 最悪年": f"{cand.iloc[0].score*100:.0f}%",
                            "テスト年 回収率": top1[f"{test} 回収率"], "テスト年 的中率": top1[f"{test} 的中率"],
                            "上位10戦略の平均 (テスト年)": f"{pooled*100:.0f}%",
                            "上位10のうち100%超": int((ev._t >= 1).sum())})
            lines += [f"### {sel_years[0]}-{sel_years[-1]} で選んだ上位10戦略 → {test} の成績",
                      f"- 候補 {len(cand)} 通りが条件を満たした。上位10戦略を全部買った場合の {test} 回収率: {pooled*100:.0f}%", "",
                      C.df_to_md(ev.drop(columns=["_t", "_n", "_ret", "_stake"])), ""]
    lines = lines[:6] + ["## まとめ", C.df_to_md(pd.DataFrame(summary)), ""] + lines[6:]
    text = "\n".join(lines)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
