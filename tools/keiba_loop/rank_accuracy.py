"""予想順位 (確率の高い順) と実際の着順のズレを見る。回収率ではなく予想そのものの精度。

使い方:
  python rank_accuracy.py --oof reports/clean/oof.csv --pred モデル=pred_prob --pred 人気=market_prob \
      [--oof2 名前=path:col ...] --out reports/rank_accuracy.md

oof.csv には race_id, finish (着順), 予測確率の列が必要。複数ファイルの予測を比べるときは --extra 名前=path:col
(race_id と umaban / horse_id で結合)。
"""
import argparse

import numpy as np
import pandas as pd


def ranks(df, col):
    # 確率の高い順に 1,2,3...  同値は馬番順
    key = "umaban" if "umaban" in df.columns else None
    tmp = df[["race_id", col] + ([key] if key else [])].copy()
    tmp["_neg"] = -tmp[col]
    sort_cols = ["race_id", "_neg"] + ([key] if key else [])
    order = tmp.sort_values(sort_cols).index
    r = pd.Series(0, index=df.index)
    r.loc[order] = tmp.loc[order].groupby("race_id").cumcount().values + 1
    return r


def bucket_finish(f):
    return pd.cut(f, [0, 1, 2, 3, 5, 99], labels=["1着", "2着", "3着", "4-5着", "6着以下"])


def bucket_rank(r):
    return pd.cut(r, [0, 1, 2, 3, 5, 99], labels=["予想1位", "予想2位", "予想3位", "予想4-5位", "予想6位以下"])


def race_level(df, rk):
    """1レース1行: 各種的中 (券種の形での「当たり」)。"""
    d = df.assign(rk=rk)
    g = d.groupby("race_id")
    out = pd.DataFrame(index=g.size().index)
    out["n"] = g.size()
    top = d[d.rk <= 3].pivot_table(index="race_id", columns="rk", values="finish", aggfunc="first")
    top = top.reindex(out.index)
    f1, f2, f3 = top.get(1), top.get(2), top.get(3)
    out["単勝 (1位が1着)"] = (f1 == 1)
    out["複勝 (1位が3着内)"] = (f1 <= 3)
    out["馬連 (1・2位が1・2着)"] = ((f1 <= 2) & (f2 <= 2))
    out["馬単 (1位1着・2位2着)"] = ((f1 == 1) & (f2 == 2))
    out["ワイド (1・2位がともに3着内)"] = ((f1 <= 3) & (f2 <= 3))
    out["三連複 (1-3位が1-3着)"] = ((f1 <= 3) & (f2 <= 3) & (f3 <= 3))
    out["三連単 (1-3位が着順どおり)"] = ((f1 == 1) & (f2 == 2) & (f3 == 3))
    out["上位3頭のうち3着内の頭数"] = (top <= 3).sum(axis=1)
    win = d[d.finish == 1].groupby("race_id").rk.min()
    out["勝ち馬の予想順位"] = win.reindex(out.index)
    # 順位相関 (Spearman) と NDCG@3
    d["_fr"] = d.groupby("race_id").finish.rank(method="average")
    d["_pr"] = d.rk.astype(float)
    sp = d.groupby("race_id")[["_fr", "_pr"]].corr().unstack().iloc[:, 1]
    out["順位相関"] = sp.reindex(out.index)
    rel = np.where(d.finish == 1, 3, np.where(d.finish == 2, 2, np.where(d.finish == 3, 1, 0)))
    d["_gain"] = np.where(d.rk <= 3, rel / np.log2(d.rk + 1), 0.0)
    dcg = d.groupby("race_id")._gain.sum()
    ideal = 3 / np.log2(2) + 2 / np.log2(3) + 1 / np.log2(4)
    out["NDCG@3"] = (dcg / ideal).reindex(out.index)
    return out


def md(df, floatfmt="{:.3f}"):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row.values]
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def pct(x):
    return f"{100 * x:.1f}%"


def analyze(df, preds, title):
    out = [f"## {title}", f"- レース数 {df.race_id.nunique():,} / 出走 {len(df):,} 頭"]
    rk = {name: ranks(df, col) for name, col in preds.items()}
    rl = {name: race_level(df, r) for name, r in rk.items()}
    n_avg = df.groupby("race_id").size().mean()

    # 1. 券種の形での的中率
    hit_cols = [c for c in next(iter(rl.values())).columns if c.startswith(("単勝", "複勝", "馬連", "馬単", "ワイド", "三連"))]
    t = pd.DataFrame({name: r[hit_cols].mean() for name, r in rl.items()})
    t.index.name = "上位をそのまま買った場合"
    out += ["", "### 1. 予想の上位がそのまま着順に入ったか (的中率)", md(t.map(pct))]

    # 2. 平均的な一致度
    s = pd.DataFrame({name: {
        "順位相関 (1=完全一致, 0=無関係)": r["順位相関"].mean(),
        "NDCG@3 (1=上位3頭を完全に当てた)": r["NDCG@3"].mean(),
        "予想上位3頭のうち3着内に来た平均頭数": r["上位3頭のうち3着内の頭数"].mean(),
        "勝ち馬の予想順位 (平均)": r["勝ち馬の予想順位"].mean(),
        "勝ち馬の予想順位 (中央値)": r["勝ち馬の予想順位"].median(),
    } for name, r in rl.items()})
    s.index.name = "指標"
    out += ["", f"### 2. 予想順位と着順の一致度 (平均 {n_avg:.1f} 頭立て。ランダムなら順位相関 0、上位3頭のうち3着内は平均 {3*3/n_avg:.2f} 頭)", md(s)]

    # 3. 予想順位 × 実着順 (行ごとに 100%)
    for name, r in rk.items():
        ct = pd.crosstab(bucket_rank(r), bucket_finish(df.finish), normalize="index")
        ct["平均着順"] = df.groupby(bucket_rank(r), observed=True).finish.mean()
        ct.index.name = name
        body = ct.copy()
        for c in body.columns[:-1]:
            body[c] = body[c].map(pct)
        body["平均着順"] = body["平均着順"].map(lambda v: f"{v:.1f}")
        out += ["", f"### 3. {name}: 予想順位ごとの実際の着順の分布", md(body)]

    # 4. 勝ち馬はどこにいたか / 3着内の馬はどこにいたか
    w = {}
    for name, r in rl.items():
        b = pd.cut(r["勝ち馬の予想順位"], [0, 1, 2, 3, 5, 8, 99], labels=["1位", "2位", "3位", "4-5位", "6-8位", "9位以下"])
        w[name] = b.value_counts(normalize=True).sort_index()
    wt = pd.DataFrame(w)
    wt.index.name = "勝ち馬の予想順位"
    cum = wt.cumsum()
    out += ["", "### 4. 勝ち馬は予想の何位にいたか", md(wt.map(pct)),
            "", "累積 (予想の上位 k 頭までに勝ち馬が入っていた割合)", md(cum.map(pct))]

    # 5. 頭数別
    names = list(rk)
    fs = pd.cut(rl[names[0]]["n"], [0, 10, 14, 18], labels=["10頭以下", "11-14頭", "15-18頭"])
    rows = {}
    for lab in fs.cat.categories:
        m = fs == lab
        row = {"レース数": int(m.sum())}
        for name in names:
            row[f"{name} 単勝"] = pct(rl[name].loc[m, "単勝 (1位が1着)"].mean())
            row[f"{name} 複勝"] = pct(rl[name].loc[m, "複勝 (1位が3着内)"].mean())
            row[f"{name} 三連複"] = pct(rl[name].loc[m, "三連複 (1-3位が1-3着)"].mean())
            row[f"{name} 順位相関"] = f"{rl[name].loc[m, '順位相関'].mean():.3f}"
        rows[lab] = row
    ft = pd.DataFrame(rows).T
    ft.index.name = "頭数"
    out += ["", "### 5. 頭数別", md(ft)]

    # 6. 自信度別 (1位の予想勝率) — 予想勝率どおりに勝っているか
    for name, col in preds.items():
        top1 = df[rk[name] == 1]
        b = pd.cut(top1[col], [0, .15, .2, .25, .3, .4, .5, 1.0])
        g = top1.groupby(b, observed=True)
        ct = pd.DataFrame({"レース数": g.size(), "予想勝率(平均)": g[col].mean().map(pct),
                           "実際の勝率": g.finish.apply(lambda f: (f == 1).mean()).map(pct),
                           "実際の3着内率": g.finish.apply(lambda f: (f <= 3).mean()).map(pct)})
        ct.index = ct.index.astype(str)
        ct.index.name = f"{name} 1位の予想勝率"
        out += ["", f"### 6. {name}: 1位の自信度ごとの成績 (予想勝率と実際の勝率が近いほど良い)", md(ct)]

    # 7. モデルと人気が食い違ったとき
    for a in names[:-1]:
        b_ = names[-1]
        ra, rb = rl[a], rl[b_]
        top_a = df[rk[a] == 1].set_index("race_id")
        top_b = df[rk[b_] == 1].set_index("race_id")
        same = (top_a["umaban"] if "umaban" in df else top_a.index) == (top_b["umaban"] if "umaban" in df else top_b.index)
        same = same.reindex(ra.index)
        rows = {}
        for lab, m in [("1位が同じ馬", same), ("1位が違う馬", ~same)]:
            rows[lab] = {"レース数": int(m.sum()), "割合": pct(m.mean()),
                         f"{a} 1位の勝率": pct(ra.loc[m, "単勝 (1位が1着)"].mean()),
                         f"{b_} 1位の勝率": pct(rb.loc[m, "単勝 (1位が1着)"].mean()),
                         f"{a} 1位の3着内率": pct(ra.loc[m, "複勝 (1位が3着内)"].mean()),
                         f"{b_} 1位の3着内率": pct(rb.loc[m, "複勝 (1位が3着内)"].mean())}
        dt = pd.DataFrame(rows).T
        dt.index.name = f"{a} と {b_}"
        out += ["", f"### 7. {a} と {b_} の1位が食い違ったとき、どちらが当たったか", md(dt)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--pred", action="append", required=True, help="表示名=列名 (oof 内)")
    ap.add_argument("--extra", action="append", default=[], help="表示名=path:列名 (別の oof から結合)")
    ap.add_argument("--base", default="人気", help="比較の基準 (最後の列・食い違い比較の相手)")
    ap.add_argument("--title", default="予想順位と着順の比較")
    ap.add_argument("--out")
    a = ap.parse_args()

    df = pd.read_csv(a.oof, dtype={"race_id": str})
    preds = {}
    for p in a.pred:
        k, v = p.split("=", 1)
        preds[k] = v
    key = ["race_id", "umaban"] if "umaban" in df.columns else ["race_id", "horse_id"]
    for e in a.extra:
        k, v = e.split("=", 1)
        path, col = v.rsplit(":", 1)
        o = pd.read_csv(path, dtype={"race_id": str})[key + [col]].rename(columns={col: f"_x_{k}"})
        df = df.merge(o, on=key, how="inner")
        preds[k] = f"_x_{k}"
    # 全予測がそろったレースだけ / 結合で頭数が欠けたレースは除外
    full = pd.read_csv(a.oof, dtype={"race_id": str}).groupby("race_id").size()
    df = df[df.race_id.map(full) == df.groupby("race_id").race_id.transform("size")]
    df = df.dropna(subset=["finish"] + list(preds.values()))
    if a.base in preds:
        preds[a.base] = preds.pop(a.base)
    # 表示順: モデル類 → 最後に人気 (食い違い比較は先頭と最後)
    text = f"# {a.title}\n\n" + analyze(df, preds, a.title)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
