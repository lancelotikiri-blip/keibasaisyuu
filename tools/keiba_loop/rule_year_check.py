"""「モデル1-2位 × 6番人気以下 の単勝」が年によって負ける理由を調べる。

  python rule_year_check.py --rows tuned/value_rows.csv.gz --oof tuned/oof_err.csv.gz --year 2023 --out report.md
"""
import argparse
import pathlib

import numpy as np
import pandas as pd


def load(rows, oof):
    d = pd.read_csv(rows, dtype={"race_id": str})
    d["mix"] = d.p + d.p3 / 3
    d["rk"] = d.groupby("race_id").mix.rank(ascending=False, method="first")
    fav = d[d["pop"] == 1][["race_id", "odds"]].rename(columns={"odds": "fav_odds"})
    d = d.merge(fav, on="race_id", how="left")
    o = pd.read_csv(oof, dtype={"race_id": str}, low_memory=False).drop(columns=["date", "year", "finish_rank", "odds"])
    d = d.merge(o, on=["race_id", "um"], how="left")
    s = d[(d.rk <= 2) & (d["pop"] >= 6)].copy()
    s["date"] = pd.to_datetime(s.date)
    s["ret"] = s.tan / 100
    return s


def cuts(s):
    C = {}
    C["モデル順位"] = s.rk.map({1: "モデル1位", 2: "モデル2位"})
    C["人気"] = pd.cut(s["pop"], [5, 7, 9, 99], labels=["6-7番人気", "8-9番人気", "10番人気以下"])
    C["単勝オッズ"] = pd.cut(s.odds, [0, 15, 30, 60, 1e9], labels=["15倍未満", "15-30倍", "30-60倍", "60倍以上"])
    C["芝・ダート"] = s.surface.astype(str)
    C["距離"] = pd.cut(s.distance, [0, 1400, 1800, 2200, 9999], labels=["1400m以下", "1500-1800m", "1900-2200m", "2300m以上"])
    C["クラス"] = pd.cut(s.class_rank, [-1, 1, 2, 3, 99], labels=["新馬・未勝利", "1勝クラス", "2勝クラス", "3勝以上・重賞"])
    C["頭数"] = pd.cut(s.field_size, [0, 11, 14, 99], labels=["11頭以下", "12-14頭", "15頭以上"])
    C["馬場"] = s.going.astype(str)
    C["競馬場"] = s.venue.astype(str)
    C["季節"] = s.date.dt.month.map(lambda m: "1-3月" if m <= 3 else "4-6月" if m <= 6 else "7-9月" if m <= 9 else "10-12月")
    C["休養"] = pd.cut(s.h_rest_days, [-1, 35, 90, 9999], labels=["中5週以内", "中6週-3か月", "3か月超"])
    C["キャリア"] = pd.cut(s.h_n, [-1, 0, 5, 9999], labels=["初出走", "1-5戦", "6戦以上"])
    C["1番人気のオッズ"] = pd.cut(s.fav_odds, [0, 2, 3.5, 99], labels=["2倍未満 (堅い本命)", "2-3.5倍", "3.5倍以上 (混戦)"])
    C["モデル勝率 / 市場勝率"] = pd.cut(s.ratio, [0, 2, 3, 99], labels=["2倍未満", "2-3倍", "3倍以上"])
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = load(a.rows, a.oof)
    Y = a.year
    rng = np.random.default_rng(0)
    L = [f"# 「モデル1-2位 × 6番人気以下 の単勝」はなぜ {Y} 年に負けたか", "",
         "- 調整後の B (勝率+3着内) の順位、確定オッズの人気、実際の単勝払戻 (1点100円)", ""]

    # 1. 年ごとの分解
    g = s.groupby("year")
    t = pd.DataFrame({"点数": g.size(), "的中": g.win.sum(), "的中率": g.win.mean(),
                      "市場が見込む的中数": g.q.sum(), "モデルが見込む的中数": g.p.sum(),
                      "当たった時の平均配当": g.apply(lambda x: x.ret[x.win == 1].mean()),
                      "20倍以上の当たり": g.apply(lambda x: ((x.win == 1) & (x.ret >= 20)).sum()),
                      "平均オッズ": g.odds.median(), "回収率": g.ret.mean()})
    L += ["## 1. 年ごと: 当たる数と配当に分けると", "",
          "| 年 | 点数 | 的中 | 的中率 | 市場が見込む的中数 | 当たった時の平均配当 | 20倍以上の当たり | オッズの中央値 | 回収率 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for y, r in t.iterrows():
        L.append(f"| {y} | {r['点数']:.0f} | {r['的中']:.0f} | {r['的中率']:.1%} | {r['市場が見込む的中数']:.1f} | "
                 f"{r['当たった時の平均配当']:.1f}倍 | {r['20倍以上の当たり']:.0f} | {r['平均オッズ']:.1f} | {r['回収率']:.0%} |")
    oth = s[s.year != Y]
    L += ["", f"- 回収率 = 的中率 × 当たった時の平均配当。{Y} 年は的中率 {t.loc[Y,'的中率']:.1%} (他の年 {oth.win.mean():.1%})、"
          f"当たった時の平均配当 {t.loc[Y,'当たった時の平均配当']:.1f}倍 (他の年 {oth.ret[oth.win == 1].mean():.1f}倍)", ""]

    # 2. 運だけでどれくらい起こるか
    pool = s.ret.values
    n = int(t.loc[Y, "点数"])
    sims = np.array([rng.choice(pool, n).mean() for _ in range(20000)])
    p_le = (sims <= t.loc[Y, "回収率"]).mean()
    # 的中数: 他の年の的中率が本当の実力だとしたときの二項分布
    rate = oth.win.mean()
    hits = rng.binomial(n, rate, 20000)
    p_hit = (hits <= t.loc[Y, "的中"]).mean()
    L += ["## 2. 運だけでどれくらい起こるか", "",
          f"- 5年分の当たり外れから {n} 点を無作為に選び直す (2万回): 回収率 {t.loc[Y,'回収率']:.0%} 以下になる確率は **{p_le:.0%}**",
          f"  (5年でいうと {5*p_le:.1f} 年に1回くらいは起こる)",
          f"- 他の年と同じ的中率 {rate:.1%} だとして、{n} 点で {t.loc[Y,'的中']:.0f} 回以下しか当たらない確率: **{p_hit:.0%}**",
          f"- 市場 (オッズ) が見込む的中数は {t.loc[Y,'市場が見込む的中数']:.1f} 回、実際は {t.loc[Y,'的中']:.0f} 回", ""]

    # 3. 要素ごとの寄与
    C = cuts(s)
    base = oth.ret.mean()
    rows = []
    for fac, lab in C.items():
        for k in lab.dropna().unique():
            m = lab == k
            sy, so = s[m & (s.year == Y)], s[m & (s.year != Y)]
            if len(sy) < 8:
                continue
            rows.append({"要素": fac, "区分": k, f"{Y} 点数": len(sy), f"{Y} 的中": int(sy.win.sum()),
                         f"{Y} 回収": sy.ret.mean(), "他の年 点数/年": len(so) / 4, "他の年 回収": so.ret.mean(),
                         "損の寄与": len(sy) * (sy.ret.mean() - base)})
    r = pd.DataFrame(rows)
    short = n * (t.loc[Y, "回収率"] - base)
    L += ["## 3. どの要素で負けたか", "",
          f"- 他の4年の回収率は {base:.0%}。{Y} 年はそれより 1点あたり {base - t.loc[Y,'回収率']:.0%} 少なく、"
          f"{n} 点で合計 {-short:.0f} 点分 (1点100円なら {-short*100:,.0f}円) 足りない",
          "- 「損の寄与」= その区分の点数 × (その区分の回収率 − 他の4年の回収率)。マイナスが大きいほど足を引っ張った", "",
          "### 足を引っ張った区分 (上位15)", "",
          f"| 要素 | 区分 | {Y} 点数 | {Y} 的中 | {Y} 回収 | 他の年 点数/年 | 他の年 回収 | 損の寄与 (点) |", "|---|---|---|---|---|---|---|---|"]
    for _, x in r.sort_values("損の寄与").head(15).iterrows():
        L.append(f"| {x['要素']} | {x['区分']} | {x[f'{Y} 点数']} | {x[f'{Y} 的中']} | {x[f'{Y} 回収']:.0%} | "
                 f"{x['他の年 点数/年']:.0f} | {x['他の年 回収']:.0%} | {x['損の寄与']:.1f} |")
    # 要素ごとに、点数の配分が変わったのか、区分内の成績が落ちたのか
    L += ["", "### 要素ごとに: 買った馬の中身が変わったのか、同じ中身で成績が落ちたのか", "",
          "- 中身の変化 = 区分の割合の変化 × 他の年の区分の回収率 (買う馬の種類が変わったことによる差)",
          "- 成績の低下 = 区分の割合 × 区分内の回収率の差 (同じ種類の馬でも当たらなかったことによる差)", "",
          "| 要素 | 中身の変化 | 成績の低下 |", "|---|---|---|"]
    for fac, lab in C.items():
        my = lab[s.year == Y].value_counts(normalize=True)
        mo = lab[s.year != Y].value_counts(normalize=True)
        ro = s[s.year != Y].groupby(lab[s.year != Y], observed=True).ret.mean()
        ry = s[s.year == Y].groupby(lab[s.year == Y], observed=True).ret.mean()
        ks = [k for k in mo.index if k in ro.index]
        mix = sum((my.get(k, 0) - mo[k]) * ro[k] for k in ks)
        perf = sum(my.get(k, 0) * (ry.get(k, ro[k]) - ro[k]) for k in ks)
        L.append(f"| {fac} | {mix:+.0%} | {perf:+.0%} |")

    # 4. 月ごとの推移
    s["ym"] = s.date.dt.month
    m = s[s.year == Y].groupby("ym").agg(n=("ret", "size"), w=("win", "sum"), r=("ret", "sum"))
    m["cum"] = (m.r.cumsum() - m.n.cumsum())
    L += ["", f"## 4. {Y} 年の月ごとの推移 (1点100円、累計の損益)", "", "| 月 | 点数 | 的中 | 回収 | 累計損益 |", "|---|---|---|---|---|"]
    for k, x in m.iterrows():
        L.append(f"| {k}月 | {x.n:.0f} | {x.w:.0f} | {x.r / x.n:.0%} | {x.cum * 100:+,.0f}円 |")

    # 5. 2023 の的中
    h = s[(s.year == Y) & (s.win == 1)].sort_values("date")
    L += ["", f"## 5. {Y} 年に当たった馬", "", "| 日付 | 競馬場 | 芝ダ | 距離 | 人気 | 配当 |", "|---|---|---|---|---|---|"]
    for _, x in h.iterrows():
        L.append(f"| {x.date:%m/%d} | {x.venue} | {x.surface} | {x.distance:.0f} | {x['pop']:.0f} | {x.ret:.1f}倍 |")
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
