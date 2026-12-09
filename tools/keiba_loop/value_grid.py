"""「モデルの順位は高いのに人気がない馬」を、モデル1位以外にも広げて検証する。

value_check.py が出力した value_rows.csv.gz を使う。ルールは 2022-2024 で選び、2025-2026 で確認する。
  python value_grid.py --rows value_rows.csv.gz --out report.md
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

TRAIN, TEST = [2022, 2023, 2024], [2025, 2026]
MIN_N = 30  # 選ぶ期間の各年の最低点数


def rules():
    for rk in [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (4, 5)]:
        for pop in [4, 5, 6, 7, 8, 10]:
            if pop > rk[1]:
                yield f"モデル{rk[0]}位" if rk[0] == rk[1] else f"モデル{rk[0]}-{rk[1]}位", rk, ("pop", pop), f"{pop}番人気以下"
    for rk in [(1, 1), (1, 2), (1, 3), (1, 5)]:
        for gap in [3, 5, 7]:
            yield (f"モデル{rk[0]}位" if rk[0] == rk[1] else f"モデル{rk[0]}-{rk[1]}位"), rk, ("gap", gap), f"人気がモデル順位より{gap}以上下"


def stats(s):
    n = len(s)
    return n, s.win.mean() if n else np.nan, s.in3.mean() if n else np.nan, \
        s.tan.sum() / (100 * n) if n else np.nan, s.fuku.sum() / (100 * n) if n else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.rows, dtype={"race_id": str})
    d["score_mix"] = d.p + d.p3 / 3  # 勝率と3着内率を半分ずつ
    g = d.groupby("race_id")
    ranks = {"B 勝率": g.p.rank(ascending=False, method="first"),
             "B 勝率+3着内": g.score_mix.rank(ascending=False, method="first"),
             "補正前 (1段目)": g.s1_p.rank(ascending=False, method="first")}
    out = []
    for mname, mr in ranks.items():
        for rname, (lo, hi), (kind, v), pname in rules():
            m = mr.between(lo, hi) & ((d["pop"] >= v) if kind == "pop" else (d["pop"] - mr >= v))
            s = d[m]
            for bt, col in [("単勝", "tan"), ("複勝", "fuku")]:
                rec = {"順位の決め方": mname, "モデル順位": rname, "人気": pname, "馬券": bt}
                for y in TRAIN + TEST:
                    sy = s[s.year == y]
                    n, w, i3, rt, rf = stats(sy)
                    rec[f"{y}点"] = n
                    rec[f"{y}"] = rt if bt == "単勝" else rf
                    rec[f"{y}的中"] = w if bt == "単勝" else i3
                st = s[s.year.isin(TEST)]
                rec["テスト通算"] = st[col].sum() / (100 * len(st)) if len(st) else np.nan
                rec["テスト点"] = len(st)
                rec["選ぶ期間の最低"] = min(rec[f"{y}"] for y in TRAIN)
                rec["選ぶ期間の点"] = min(rec[f"{y}点"] for y in TRAIN)
                out.append(rec)
    r = pd.DataFrame(out)
    r.to_csv(pathlib.Path(a.out).with_suffix(".csv"), index=False)
    elig = r[r["選ぶ期間の点"] >= MIN_N].copy()

    def fmt(df, k=15):
        cols = ["順位の決め方", "モデル順位", "人気", "馬券"] + [f"{y}" for y in TRAIN + TEST] + ["テスト通算", "テスト点"]
        L = ["| " + " | ".join(c if c.isdigit() is False else c + "回収" for c in cols) + " |", "|---" * len(cols) + "|"]
        for _, x in df.head(k).iterrows():
            cells = []
            for c in cols:
                v = x[c]
                cells.append(f"{v:.0%}" if c.isdigit() or c == "テスト通算" else (f"{v:,.0f}" if c == "テスト点" else str(v)))
            L.append("| " + " | ".join(cells) + " |")
        return "\n".join(L)

    elig["test_both100"] = (elig["2025"] > 1) & (elig["2026"] > 1)
    elig["all5_100"] = elig[[str(y) for y in TRAIN + TEST]].gt(1).all(axis=1)
    sel = elig.sort_values("選ぶ期間の最低", ascending=False)
    L = ["# モデルの順位は高いのに人気がない馬 (2022-2026)", "",
         "- モデル1位だけでなく、2位・3位・1-3位・4-5位 × 人気 (4〜10番人気以下 / モデル順位より 3〜7 以上人気が下) を調べた",
         "- 順位の決め方は3通り: B の勝率 / B の勝率と3着内率を半分ずつ / 補正前 (1段目)",
         f"- ルールは 2022-2024 で選び (各年 {MIN_N} 点以上、3年のうち一番悪い年の回収率が高い順)、2025-2026 で確認",
         "- 回収率は実際の払戻で1点100円。確定オッズで人気を判定しているので実際より楽観的", "",
         f"調べたルール: {len(r)} 通り (各年 {MIN_N} 点以上は {len(elig)} 通り)", "",
         f"- 2025・2026 の両方で 100% 超え: {elig.test_both100.sum()} / {len(elig)}",
         f"- 5年すべてで 100% 超え: {elig.all5_100.sum()} / {len(elig)}", "",
         "## 2022-2024 で選んだ上位 (この順番は 2025-26 を見ずに決めた)", "", fmt(sel, 15), "",
         f"- 上位5ルールのテスト期間の回収率 (平均): {sel.head(5)['テスト通算'].mean():.0%}",
         f"- 上位15ルールのテスト期間の回収率 (平均): {sel.head(15)['テスト通算'].mean():.0%}", ""]
    for bt in ["単勝", "複勝"]:
        L += [f"## {bt}: 2022-2024 で選んだ上位", "", fmt(sel[sel["馬券"] == bt], 10), ""]
    L += ["## 参考: 5年すべてで 100% を超えたルール", "", fmt(elig[elig.all5_100].sort_values("テスト通算", ascending=False), 20)
          if elig.all5_100.any() else "なし", ""]
    L += ["## 参考: 5年通算の回収率が高いルール (後から見たもの)", ""]
    for y in TRAIN + TEST:
        elig[f"r{y}"] = elig[f"{y}"] * elig[f"{y}点"]
    elig["通算"] = elig[[f"r{y}" for y in TRAIN + TEST]].sum(axis=1) / elig[[f"{y}点" for y in TRAIN + TEST]].sum(axis=1)
    top = elig.sort_values("通算", ascending=False)
    L += [fmt(top, 10), ""]
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
