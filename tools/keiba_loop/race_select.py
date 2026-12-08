"""勝てそうなレースだけを選んで買う評価。全レース買いではなく「自信のあるレース」に絞ったとき、的中率と回収率はどうなるか。

  python race_select.py --scores-wf <wf scores> --scores-ho <holdout scores> --payouts ... --model rank_elo_perf --out x.md

自信度 (モデルだけで決まるもの。オッズは使わない):
  p1      : 1位の予想勝率 (スコアをレース内 softmax。温度は 2023-25 で決定)
  gap     : 1位と2位の予想勝率の差
  top3    : 上位3頭の予想勝率の合計 (三連複・ワイド向け)
参考 (オッズを使う選び方。購入時オッズで判断する前提):
  agree   : 1位が1番人気と同じで、かつ p1 が高い
  value   : 1位の予想勝率 × 単勝オッズ (期待値) が高い。20倍以下

しきい値は 2023-25 の分布の上位 x% で決め、2026 では同じ値をそのまま使う (選び直さない)。
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from rank_roi import fit_T, key, load_scores, logscore, pay_lookup, softmax_p  # noqa: E402

BETS = [("単勝1位", "tansho", 1), ("複勝1位", "fukusho", 1), ("ワイド1-2位", "wide", 2),
        ("馬連1-2位", "umaren", 2), ("三連複1-3位", "sanrenpuku", 3)]
TOPS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]


def race_table(d, col, pay, T):
    d = d.copy()
    d["p"] = softmax_p(d, logscore(d, col), T).values
    d = d.sample(frac=1, random_state=0)
    d["rk"] = d.groupby("race_id").p.rank(ascending=False, method="first")
    d["pop"] = d.groupby("race_id").odds.rank(method="first")
    top = d[d.rk <= 3].sort_values(["race_id", "rk"])
    g = top.groupby("race_id")
    r = pd.DataFrame({"year": g.date.first().dt.year, "p1": g.p.nth(0).values, "p2": g.p.nth(1).values,
                      "p3": g.p.nth(2).values, "pop1": g["pop"].nth(0).values, "odds1": g.odds.nth(0).values},
                     index=g.size().index)
    ums = g.um.apply(list)
    r["gap"] = r.p1 - r.p2
    r["top3"] = r.p1 + r.p2 + r.p3
    r["agree"] = np.where(r.pop1 == 1, r.p1, -1)
    r["value"] = np.where(r.odds1 <= 20, r.p1 * r.odds1, -1)
    for name, bt, n in BETS:
        r[name] = [pay.get((rid, bt, key(bt, [int(x) for x in u[:n]])), 0.0) if len(u) >= n else 0.0
                   for rid, u in zip(ums.index, ums.values)]
    return r


def run_stats(x):
    """x: レース順 (日付順) の払戻 (100円賭け)。的中率・回収率・最大ドローダウン・最大連敗。"""
    x = np.asarray(x, float)
    if len(x) == 0:
        return {}
    prof = np.cumsum(x - 100)
    dd = (np.maximum.accumulate(np.r_[0, prof])[1:] - prof).max()
    streak = cur = 0
    for v in x:
        cur = cur + 1 if v == 0 else 0
        streak = max(streak, cur)
    roi, lo, hi = C.race_bootstrap_roi(np.full(len(x), 100.0), x, n=500)
    return {"点数": len(x), "的中率": f"{(x > 0).mean()*100:.1f}%", "回収率": f"{roi*100:.1f}%",
            "95%区間": f"{lo*100:.0f}〜{hi*100:.0f}%", "収支(円)": f"{int(x.sum() - 100*len(x)):+,}",
            "最大ドローダウン(円)": f"{int(dd):,}", "最大連敗": streak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-wf", required=True)
    ap.add_argument("--scores-ho", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--model", default="rank_elo_perf")
    ap.add_argument("--compare", default="win_base")
    ap.add_argument("--out")
    a = ap.parse_args()
    dw = load_scores(a.scores_wf)
    dw = dw[dw.date.dt.year <= 2025]
    dh = load_scores(a.scores_ho)
    pw, hw, _ = pay_lookup(a.payouts, dw)
    ph, hh, _ = pay_lookup(a.payouts, dh)
    dw, dh = dw[dw.race_id.isin(hw)], dh[dh.race_id.isin(hh)]
    lines = ["# 勝てそうなレースだけを選んで買う (2023-25 でしきい値を決め、2026 は同じしきい値で確認)", "",
             "確定オッズ・確定払戻での計算。自信度は p1=1位の予想勝率 / gap=1位と2位の差 / top3=上位3頭の合計 (以上オッズ不使用)、",
             "agree=1位が1番人気と一致しているレースで p1 順 / value=1位の期待値 (20倍以下) 順 (オッズ使用)", ""]
    summary = []
    for col, nm in [(a.model, "新モデル"), (a.compare, "現行")]:
        T = fit_T(dw, logscore(dw, col))
        rw, rh = race_table(dw, col, pw, T), race_table(dh, col, ph, T)
        lines += [f"## {nm} (温度 T={T:.2f})", ""]
        for crit in ["p1", "gap", "top3", "agree", "value"]:
            rows = []
            for top in TOPS:
                thr = rw[crit].quantile(1 - top) if top < 1 else -np.inf
                if crit in ("agree", "value") and top < 1:
                    thr = max(thr, -0.5)
                for tag, r in [("2023-25", rw), ("2026", rh)]:
                    m = (r[crit] >= thr).values
                    rs = r[m].sort_index()
                    row = {"上位": f"{int(top*100)}%", "期間": tag, "レース数": int(m.sum())}
                    for b, _, _ in BETS:
                        x = rs[b].values
                        row[b] = f"{(x>0).mean()*100:.0f}% / {x.mean():.0f}%" if len(x) else "-"
                        if tag == "2026" or True:
                            summary.append({"モデル": nm, "自信度": crit, "上位": top, "期間": tag, "買い方": b,
                                            **run_stats(rs[b].values)})
                    rows.append(row)
            t = pd.DataFrame(rows)
            lines += [f"### 自信度 = {crit} (各セル: 的中率 / 回収率)", C.df_to_md(t), ""]
    s = pd.DataFrame(summary)
    # 2023-25 で回収率が高かった組み合わせ上位 → 2026 の成績
    sw = s[s["期間"] == "2023-25"].copy()
    sw["_roi"] = sw["回収率"].str.rstrip("%").astype(float)
    sw = sw[sw["点数"] >= 300].sort_values("_roi", ascending=False).head(12)
    rows = []
    for _, r in sw.iterrows():
        h = s[(s["期間"] == "2026") & (s["モデル"] == r["モデル"]) & (s["自信度"] == r["自信度"]) &
              (s["上位"] == r["上位"]) & (s["買い方"] == r["買い方"])].iloc[0]
        rows.append({"モデル": r["モデル"], "選び方": f"{r['自信度']} 上位{int(r['上位']*100)}%", "買い方": r["買い方"],
                     "2023-25 点数": r["点数"], "2023-25 的中率": r["的中率"], "2023-25 回収率": r["回収率"],
                     "2023-25 最大DD": r["最大ドローダウン(円)"], "2023-25 最大連敗": r["最大連敗"],
                     "2026 点数": h["点数"], "2026 的中率": h["的中率"], "2026 回収率": h["回収率"], "2026 95%区間": h["95%区間"]})
    lines += ["## 2023-25 で回収率が高かった選び方・買い方 (300点以上) と、その 2026 の成績", C.df_to_md(pd.DataFrame(rows)), ""]
    # 的中率重視: 2023-25 で的中率が高い順
    sw2 = s[(s["期間"] == "2023-25") & (s["点数"] >= 300)].copy()
    sw2["_hit"] = sw2["的中率"].str.rstrip("%").astype(float)
    sw2 = sw2.sort_values("_hit", ascending=False).head(10)
    rows = []
    for _, r in sw2.iterrows():
        h = s[(s["期間"] == "2026") & (s["モデル"] == r["モデル"]) & (s["自信度"] == r["自信度"]) &
              (s["上位"] == r["上位"]) & (s["買い方"] == r["買い方"])].iloc[0]
        rows.append({"モデル": r["モデル"], "選び方": f"{r['自信度']} 上位{int(r['上位']*100)}%", "買い方": r["買い方"],
                     "2023-25 的中率": r["的中率"], "2023-25 回収率": r["回収率"], "2023-25 最大連敗": r["最大連敗"],
                     "2026 的中率": h["的中率"], "2026 回収率": h["回収率"], "2026 収支(円)": h["収支(円)"]})
    lines += ["## 的中率重視: 2023-25 で的中率が高かった選び方・買い方 (300点以上) と 2026", C.df_to_md(pd.DataFrame(rows)), ""]
    s.to_csv(pathlib.Path(a.out).with_suffix(".csv") if a.out else "race_select.csv", index=False, encoding="utf-8-sig")
    text = "\n".join(lines)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
