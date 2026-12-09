"""モデルの勝率と市場 (単勝オッズ) の勝率を比べ、「モデルの方が高い馬」が実際どれだけ馬券に来て、どれだけ回収できたかを見る。

  python value_check.py --preds b_preds.csv.gz --payouts payouts.csv.gz,ledger/payouts_new.csv --out report.md
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rank_roi import pay_lookup  # noqa: E402


def harville_top3(q):
    n = len(q)
    out = q.copy()
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            pij = q[i] * q[j] / (1 - q[i])
            out[j] += pij
            rest = 1 - q[i] - q[j]
            if rest <= 0:
                continue
            for k in range(n):
                if k != i and k != j:
                    out[k] += pij * q[k] / rest
    return out


def prep(d):
    d = d[d.odds > 0].copy()
    g = d.groupby("race_id")
    d["p"] = d.b_win / g.b_win.transform("sum")
    d["p3"] = 3 * d.b_top3 / g.b_top3.transform("sum")
    d["inv"] = 1 / d.odds
    d["q"] = d.inv / d.groupby("race_id").inv.transform("sum")
    d["q3"] = np.nan
    for rid, idx in d.groupby("race_id").indices.items():
        d.iloc[idx, d.columns.get_loc("q3")] = harville_top3(d.q.values[idx])
    d["ratio"] = d.p / d.q
    d["ratio3"] = d.p3 / d.q3
    d["mrank"] = d.groupby("race_id").p.rank(ascending=False, method="first")
    d["pop"] = d.groupby("race_id").odds.rank(method="first")
    d["win"] = (d.finish_rank == 1).astype(int)
    d["in3"] = (d.finish_rank <= 3).astype(int)
    return d


def summ(s):
    n = len(s)
    if n == 0:
        return {}
    hit3 = s.in3.sum()
    return {"頭数": n, "モデル勝率": s.p.mean(), "市場勝率": s.q.mean(), "実際の勝率": s.win.mean(),
            "モデル3着内": s.p3.mean(), "市場3着内": s.q3.mean(), "実際の3着内": s.in3.mean(),
            "単勝回収": s.tan.sum() / (100 * n), "複勝回収": s.fuku.sum() / (100 * n),
            "来た時の複勝平均": s.fuku[s.in3 == 1].mean() / 100 if hit3 else np.nan,
            "来た時の単勝平均": s.tan[s.win == 1].mean() / 100 if s.win.sum() else np.nan,
            "平均オッズ": s.odds.median()}


FMT = {"頭数": "{:,.0f}", "単勝回収": "{:.0%}", "複勝回収": "{:.0%}", "来た時の複勝平均": "{:.2f}倍",
       "来た時の単勝平均": "{:.1f}倍", "平均オッズ": "{:.1f}"}


def table(rows, keys=None):
    df = pd.DataFrame(rows).T
    keys = keys or list(df.columns)
    out = ["| | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in df.iterrows():
        cells = []
        for k in keys:
            v = r.get(k, np.nan)
            cells.append("-" if pd.isna(v) else FMT.get(k, "{:.1%}").format(v))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.preds, dtype={"race_id": str})
    d["date"] = pd.to_datetime(d.date)
    pmap, races, _ = pay_lookup(a.payouts, d.rename(columns={"finish_rank": "finish"}))
    d = d[d.race_id.isin(races)]
    d = prep(d)
    d["tan"] = [pmap.get((r, "tansho", str(int(u))), 0) for r, u in zip(d.race_id, d.um)]
    d["fuku"] = [pmap.get((r, "fukusho", str(int(u))), 0) for r, u in zip(d.race_id, d.um)]
    d.to_csv(pathlib.Path(a.preds).with_name("value_rows.csv.gz"), index=False)

    W = ["頭数", "モデル勝率", "市場勝率", "実際の勝率", "実際の3着内", "単勝回収", "複勝回収", "来た時の単勝平均", "来た時の複勝平均"]
    L = [f"# モデルの勝率 vs 市場の勝率 (2022-2026, {d.race_id.nunique():,} レース / {len(d):,} 頭)", "",
         "- モデル勝率: B の補正モデルの勝率をレース内で合計100%に割り直したもの (どの年もその年より前のデータだけで作った予想)",
         "- 市場勝率: 確定単勝オッズの逆数をレース内で合計100%に割り直したもの",
         "- 倍率 = モデル勝率 ÷ 市場勝率。1.5 なら「市場より 1.5 倍勝てると見ている」",
         "- 回収率は実際の払戻で1頭100円ずつ買った場合。確定オッズで判定しているので実際より楽観的", ""]

    bins = [0, .5, .8, 1.0, 1.25, 1.5, 2.0, 3.0, np.inf]
    labs = ["0.5未満", "0.5-0.8", "0.8-1.0", "1.0-1.25", "1.25-1.5", "1.5-2", "2-3", "3以上"]
    d["rb"] = pd.cut(d.ratio, bins, labels=labs, right=False)
    L += ["## 1. 倍率ごとの成績 (全頭)", "", table({k: summ(g) for k, g in d.groupby("rb", observed=True)}, W), ""]

    ob = pd.cut(d.odds, [1, 3, 5, 10, 20, 50, np.inf], labels=["1-3倍", "3-5倍", "5-10倍", "10-20倍", "20-50倍", "50倍以上"], right=False)
    L += ["## 2. モデルの方が高い馬 (倍率 1.25 以上) を人気帯で分けると", "",
          table({k: summ(g) for k, g in d[d.ratio >= 1.25].groupby(ob[d.ratio >= 1.25], observed=True)}, W), "",
          "比較: 同じ人気帯の全馬", "", table({k: summ(g) for k, g in d.groupby(ob, observed=True)}, W), ""]

    rows = {}
    for th in [1.0, 1.25, 1.5, 2.0]:
        for y, g in d[d.ratio >= th].groupby("year"):
            rows[f"倍率{th}以上 {y}"] = summ(g)
    L += ["## 3. 年ごと", "", table(rows, W), ""]

    W3 = ["頭数", "モデル3着内", "市場3着内", "実際の3着内", "複勝回収", "来た時の複勝平均"]
    d["rb3"] = pd.cut(d.ratio3, bins, labels=labs, right=False)
    L += ["## 4. 3着内の確率で比べた場合 (市場の3着内確率は単勝オッズからの推定)", "",
          table({k: summ(g) for k, g in d.groupby("rb3", observed=True)}, W3), ""]
    rows = {}
    for y, g in d[d.ratio3 >= 1.25].groupby("year"):
        rows[f"3着内倍率1.25以上 {y}"] = summ(g)
    L += [table(rows, W3), ""]

    rows = {}
    for (lo, hi, name) in [(1, 1, "モデル1位"), (2, 3, "モデル2-3位")]:
        m = d.mrank.between(lo, hi)
        for plo, phi, pname in [(1, 1, "1番人気"), (2, 3, "2-3番人気"), (4, 6, "4-6番人気"), (7, 99, "7番人気以下")]:
            rows[f"{name} × {pname}"] = summ(d[m & d["pop"].between(plo, phi)])
    L += ["## 5. モデルの順位 × 人気", "", table(rows, W), ""]
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
