"""B の補正モデル (外れ方から学ぶ2段目) で、自信度の高いレースに絞った買い方を検証する。

  error_loop.py --save-preds で保存した予想 (2022-2026, どれもその年より前のデータだけで作った予想) を使う。
  自信度のしきい値 (上位 X%) は、前の年の予想の分布で決める (2023 は 2022 の分布、…)。
  買い方は 2023-2024 の成績で1つ選び (2年のうち悪い方の回収率が最大、各年 50 点以上)、2025・2026 で確かめる。
  比較として、補正前 (1段目) の予想でも同じことをする。

  python confident_b.py --preds b_preds.csv.gz --payouts ... --out report.md
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from flow_confident import STRATS, TOPS, race_table, sim  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402

SEL, TEST = [2023, 2024], [2025, 2026]


def evaluate(d, pcol, pay):
    rt = race_table(d.sort_values(["date", "race_id"]), pcol, pay)
    res = []
    for c in ["p1", "gap"]:
        for t in TOPS:
            if t == 1.0 and c == "gap":
                continue
            for sname, fn in STRATS.items():
                row = {"自信度": "全レース" if t == 1 else f"{'1位の予想勝率' if c == 'p1' else '1位と2位の差'} 上位{t:.0%}",
                       "馬券": sname}
                for y0 in SEL + TEST:
                    thr = rt.loc[rt.year == y0 - 1, c].quantile(1 - t) if t < 1 else -1
                    sub = rt[(rt.year == y0) & (rt[c] >= thr)]
                    row[y0] = sim([b for b in (fn(r) for r in sub.itertuples()) if b])
                res.append(row)
    return res


def fmt(s):
    if not s["n"]:
        return "– | – | –"
    return f"{s['n']} | {s['hit']:.0%} | {s['flat']:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.preds, dtype={"race_id": str}, parse_dates=["date"])
    pmap, races, _ = pay_lookup(a.payouts, d.rename(columns={"finish_rank": "finish"}))
    pay = {"map": pmap, "races": races}
    L = ["# B の補正モデル × 自信度の高いレース", "",
         "- 予想はどれも、その年より前のデータと外れ方だけで作ったもの (2022-2026)",
         "- 自信度のしきい値は前の年の分布で決める。買い方は 2023-2024 で選び、2025・2026 で確認",
         "- 選ぶ基準: 2023・2024 のうち悪い方の1点100円回収率が最大 (各年 50 点以上)",
         "- 確定オッズでの計算 (実際より楽観的)。複勝の EV は単勝オッズからの推定配当で判断", ""]
    summary = []
    for pcol, label in [("b_win", "B: 補正モデル"), ("s1_p", "補正前 (1段目)")]:
        res = evaluate(d, pcol, pay)
        ok = [r for r in res if all(r[y]["n"] >= 50 for y in SEL)]
        best = max(ok, key=lambda r: min(r[y]["flat"] for y in SEL))
        top10 = sorted(ok, key=lambda r: -min(r[y]["flat"] for y in SEL))[:10]
        both = [r for r in res if all(r[y]["n"] >= 30 and r[y]["flat"] >= 1 for y in TEST)]
        allyrs = [r for r in res if all(r[y]["n"] >= 30 and r[y]["flat"] >= 1 for y in SEL + TEST)]
        summary.append((label, best, top10, both, allyrs))
        L += [f"## {label}", "", f"- 2023-2024 で選んだ買い方: **{best['自信度']} / {best['馬券']}**", "",
              "| 自信度 | 馬券 | " + " | ".join(f"{y} 点数 | 的中 | 回収" for y in SEL + TEST) + " |",
              "|---|---|" + "---|---|---|" * len(SEL + TEST)]
        for r in top10:
            mark = " ★" if r is best else ""
            L.append(f"| {r['自信度']}{mark} | {r['馬券']} | " + " | ".join(fmt(r[y]) for y in SEL + TEST) + " |")
        L += ["", f"- 上位10の買い方を 2025・2026 で全部買った場合の回収率: " +
              " / ".join(f"{y}: {np.mean([r[y]['flat'] for r in top10 if r[y]['n']]):.0%}" for y in TEST),
              f"- 2025・2026 の両方で回収率 100% 超え: {len(both)} / {len(res)}" +
              (" (" + ", ".join(f"{r['自信度']} / {r['馬券']}" for r in both) + ")" if both else ""),
              f"- 2023-2026 の4年すべてで回収率 100% 超え: {len(allyrs)} / {len(res)}" +
              (" (" + ", ".join(f"{r['自信度']} / {r['馬券']}" for r in allyrs) + ")" if allyrs else ""), ""]
        # 主な買い方を全年で比較
        L += ["### 主な買い方 (全年)", "", "| 自信度 | 馬券 | " + " | ".join(f"{y} 点数 | 的中 | 回収" for y in SEL + TEST) + " |",
              "|---|---|" + "---|---|---|" * len(SEL + TEST)]
        for r in res:
            if r["馬券"] in ("単勝1位 常に資金1%", "複勝1位 常に資金2%", "単勝1位 EV≥1.10") and \
                    r["自信度"] in ("全レース", "1位の予想勝率 上位5%", "1位の予想勝率 上位10%", "1位の予想勝率 上位20%",
                                  "1位と2位の差 上位5%", "1位と2位の差 上位10%"):
                L.append(f"| {r['自信度']} | {r['馬券']} | " + " | ".join(fmt(r[y]) for y in SEL + TEST) + " |")
        L.append("")
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
