"""ワイドの組み合わせを、モデルの順位 × 人気で検証する。

ルールは 2022-2024 で選び (各年 30 レース以上、3年のうち一番悪い年の回収率が高い順)、2025-2026 で確認する。
  python wide_check.py --preds b_preds.csv.gz --payouts payouts.csv.gz,ledger/payouts_new.csv --out report.md
"""
import argparse
import pathlib
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rank_roi import pay_lookup  # noqa: E402

TRAIN, TEST = [2022, 2023, 2024], [2025, 2026]
MIN_N = 30


def pairs_for(g):
    """1レース分 (モデル順位順に並んだ DataFrame) → {ルール名: [(um, um), ...]}"""
    um = g.um.astype(int).tolist()
    pop = g["pop"].tolist()
    fav = um[pop.index(min(pop))]
    R = {}
    R["モデル1-2位"] = [(um[0], um[1])]
    R["モデル1-3位"] = [(um[0], um[2])]
    R["モデル2-3位"] = [(um[1], um[2])]
    R["モデル1-2-3位 ボックス (3点)"] = list(combinations(um[:3], 2))
    R["モデル1位から2-5位へ流し (4点)"] = [(um[0], x) for x in um[1:5]]
    R["モデル1-2位 ボックス+3位 (1-2,1-3,2-3 と同じ)"] = R["モデル1-2-3位 ボックス (3点)"]
    if um[0] != fav:
        R["モデル1位-1番人気 (別の馬のとき)"] = [(um[0], fav)]
    for th in [5, 6, 7]:
        val = [um[i] for i in range(min(3, len(um))) if pop[i] >= th]  # モデル1-3位で人気薄
        val2 = [um[i] for i in range(min(2, len(um))) if pop[i] >= th]  # モデル1-2位で人気薄
        tag = f"{th}番人気以下"
        if val2:
            v = val2[0]
            R[f"[穴軸] モデル1-2位の{tag} - 1番人気"] = [(v, fav)] if v != fav else []
            others = [x for x in um[:3] if x != v][:2]
            R[f"[穴軸] モデル1-2位の{tag} - モデル上位の残り2頭 (2点)"] = [(v, x) for x in others]
            R[f"[穴軸] モデル1-2位の{tag} - モデル上位の残り1頭"] = [(v, others[0])]
            topfav = [x for x, p in zip(um, pop) if p <= 3 and x != v]
            R[f"[穴軸] モデル1-2位の{tag} - 1-3番人気 (最大3点)"] = [(v, x) for x in topfav]
        if val:
            v = val[0]
            R[f"[穴軸] モデル1-3位の{tag} - 1番人気"] = [(v, fav)] if v != fav else []
            others = [x for x in um[:4] if x != v][:3]
            R[f"[穴軸] モデル1-3位の{tag} - モデル上位の残り3頭 (3点)"] = [(v, x) for x in others]
        if len(val) >= 2:
            R[f"[穴同士] モデル1-3位の{tag} 2頭"] = [(val[0], val[1])]
        lo = [x for x, p in zip(um[:5], pop[:5]) if p >= th]
        if len(lo) >= 2:
            R[f"[穴同士] モデル1-5位の{tag} ボックス"] = list(combinations(lo, 2))
    # モデル1位が人気馬のとき / 人気薄のとき
    for th in [2, 4]:
        if pop[0] >= th:
            R[f"モデル1-2位 (モデル1位が{th}番人気以下のとき)"] = [(um[0], um[1])]
    return R


def key(a, b):
    a, b = sorted((int(a), int(b)))
    return f"{a}-{b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.preds, dtype={"race_id": str})
    d["date"] = pd.to_datetime(d.date)
    pmap, races, _ = pay_lookup(a.payouts, d.rename(columns={"finish_rank": "finish"}))
    d = d[d.race_id.isin(races) & (d.odds > 0)].copy()
    g = d.groupby("race_id")
    d["score"] = d.b_win / g.b_win.transform("sum") + d.b_top3 / g.b_top3.transform("sum")
    d["pop"] = g.odds.rank(method="first")
    d = d.sort_values(["race_id", "score"], ascending=[True, False])
    acc = {}
    for rid, gr in d.groupby("race_id", sort=False):
        if len(gr) < 5:
            continue
        y = int(gr.year.iloc[0])
        for name, ps in pairs_for(gr).items():
            if not ps:
                continue
            ret = sum(pmap.get((rid, "wide", key(*p)), 0) for p in ps)
            hit = sum(pmap.get((rid, "wide", key(*p)), 0) > 0 for p in ps)
            s = acc.setdefault(name, {}).setdefault(y, [0, 0, 0, 0, 0])
            s[0] += 1; s[1] += len(ps); s[2] += ret; s[3] += hit; s[4] += hit > 0
    rows = []
    for name, ys in acc.items():
        rec = {"買い方": name}
        for y in TRAIN + TEST:
            races_, pts, ret, hit, rhit = ys.get(y, [0, 0, 0, 0, 0])
            rec[f"{y}R"] = races_
            rec[f"{y}点"] = pts
            rec[f"{y}"] = ret / (100 * pts) if pts else np.nan
            rec[f"{y}的中"] = rhit / races_ if races_ else np.nan
        tp = sum(ys.get(y, [0, 0, 0])[1] for y in TEST)
        rec["テスト通算"] = sum(ys.get(y, [0, 0, 0])[2] for y in TEST) / (100 * tp) if tp else np.nan
        ap_ = sum(ys.get(y, [0, 0, 0])[1] for y in TRAIN + TEST)
        rec["5年通算"] = sum(ys.get(y, [0, 0, 0])[2] for y in TRAIN + TEST) / (100 * ap_) if ap_ else np.nan
        rec["選ぶ期間の最低"] = min(rec[f"{y}"] for y in TRAIN)
        rec["選ぶ期間のR"] = min(rec[f"{y}R"] for y in TRAIN)
        rows.append(rec)
    r = pd.DataFrame(rows)
    r = r[~r["買い方"].str.contains("と同じ")]
    r.to_csv(pathlib.Path(a.out).with_suffix(".csv"), index=False)
    el = r[r["選ぶ期間のR"] >= MIN_N].sort_values("選ぶ期間の最低", ascending=False)

    def fmt(df):
        cols = ["買い方"] + [str(y) for y in TRAIN + TEST] + ["テスト通算", "5年通算"]
        L = ["| 買い方 | " + " | ".join(f"{y}回収 (的中率)" for y in TRAIN + TEST) + " | テスト通算 | 5年通算 | 1年のレース数 |",
             "|---" * (len(cols) + 1) + "|"]
        for _, x in df.iterrows():
            cells = [f"{x[str(y)]:.0%} ({x[f'{y}的中']:.0%})" for y in TRAIN + TEST]
            n = int(np.mean([x[f"{y}R"] for y in TRAIN + TEST]))
            L.append(f"| {x['買い方']} | " + " | ".join(cells) + f" | {x['テスト通算']:.0%} | {x['5年通算']:.0%} | {n:,} |")
        return "\n".join(L)

    both = ((el["2025"] > 1) & (el["2026"] > 1)).sum()
    all5 = el[[str(y) for y in TRAIN + TEST]].gt(1).all(axis=1).sum()
    L = ["# ワイドの組み合わせ (2022-2026)", "",
         "- モデルの順位は B の勝率と3着内率を半分ずつ混ぜた点数で決めた (どの年もその年より前のデータだけで作った予想)",
         "- 人気は確定単勝オッズの順位 (実際より楽観的)。回収率は実際のワイド払戻で1点100円",
         f"- 買い方は 2022-2024 で選び (各年 {MIN_N} レース以上、3年のうち一番悪い年の回収率が高い順)、2025-2026 で確認",
         "- 的中率は「そのレースで1点でも当たった割合」", "",
         f"調べた買い方: {len(r)} 通り (各年 {MIN_N} レース以上は {len(el)} 通り)",
         f"- 2025・2026 の両方で 100% 超え: {both} / {len(el)}",
         f"- 5年すべてで 100% 超え: {all5} / {len(el)}", "",
         "## 全買い方 (2022-2024 の成績で並べた順)", "", fmt(el), "",
         f"- 上位5の買い方の 2025-26 の回収率 (平均): {el.head(5)['テスト通算'].mean():.0%}", ""]
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
