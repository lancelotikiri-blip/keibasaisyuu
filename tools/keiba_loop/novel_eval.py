"""novel_features の3つの着眼点を確かめる。

1. 特徴量を作って保存 (--feat-cache)。年ごとのカバー率と、値の有無で勝ちやすさが変わらないか (リークの検査 G と同じ考え方)
2. 市場が見落としているか: レースごとの条件付きロジット
     勝つ確率 ∝ exp(a·log 市場の勝率 + b·log B の勝率 + Σ c·特徴量)
   を、テストの年より前の年だけで当てはめ、テストの年の対数尤度が「市場 + B」だけより良くなるかを見る。
   良くなるなら、その特徴量は市場もモデルもまだ使っていない情報を持っている。

python novel_eval.py --config <yaml> --raw ... --agari ... --payouts ... --rows value_rows.csv.gz --feat-cache f.csv.gz --out report.md
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402
from novel_features import GROUPS, NOVEL_FEATURES, add_novel  # noqa: E402


def build(a):
    from flow_backtest import load
    cfg = C.load_config(a.config)
    df = load(a, cfg)
    f = add_novel(df, a.agari)
    keep = ["race_id", "um", "date", "horse_key", "finish_rank", "odds"] + NOVEL_FEATURES
    return f[keep]


# ---------- 条件付きロジット ----------
def fit_clogit(X, y, starts, l2=1e-3):
    k = X.shape[1]

    def f(w):
        u = X @ w
        m = np.maximum.reduceat(u, starts)
        mm = np.repeat(m, np.diff(np.append(starts, len(u))))
        e = np.exp(u - mm)
        s = np.add.reduceat(e, starts)
        ll = (u * y).sum() - (np.log(s) + m).sum()
        p = e / np.repeat(s, np.diff(np.append(starts, len(u))))
        g = X.T @ (y - p)
        return -ll + l2 * w @ w, -g + 2 * l2 * w

    w0 = np.zeros(k)
    w0[0] = 1.0
    r = minimize(f, w0, jac=True, method="L-BFGS-B")
    return r.x


def race_ll(X, y, starts, w):
    u = X @ w
    m = np.maximum.reduceat(u, starts)
    mm = np.repeat(m, np.diff(np.append(starts, len(u))))
    s = np.add.reduceat(np.exp(u - mm), starts)
    return np.add.reduceat(u * y, starts) - (np.log(s) + m)   # レースごとの対数尤度


def design(d, cols, mu=None, sd=None):
    base = [np.log(d.q.clip(1e-4)), np.log(d.p.clip(1e-4))]
    Z, miss = [], []
    for c in cols:
        v = d[c].astype(float)
        Z.append(v)
    Z = pd.concat(Z, axis=1) if cols else pd.DataFrame(index=d.index)
    if cols:
        mu = Z.mean() if mu is None else mu
        sd = Z.std().replace(0, 1) if sd is None else sd
        miss = Z.isna().astype(float).add_suffix("_na")
        Z = ((Z - mu) / sd).fillna(0).clip(-5, 5)
        M = np.column_stack(base + [Z.values, miss.values])
    else:
        M = np.column_stack(base)
    return M, mu, sd


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "raw", "agari", "payouts", "rows", "feat_cache", "out"]:
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    t0 = time.time()
    fc = pathlib.Path(a.feat_cache)
    if fc.exists():
        F = pd.read_csv(fc, dtype={"race_id": str}, parse_dates=["date"], low_memory=False)
    else:
        F = build(a)
        F.to_csv(fc, index=False)
    print(f"[info] 特徴量 {len(F):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    F["year"] = F.date.dt.year
    L = ["# 誰も見ていない着眼点を3つ試す (騎手の選択 / 展開を差し引いた走り / 負かした相手のその後)", "",
         "どの特徴量も、そのレースの前日までの情報だけで作った (作り方は tools/keiba_loop/novel_features.py)。", ""]

    # ---- 1. カバー率 ----
    L += ["## 1. 年ごとのカバー率 (値がある割合)", "", "| 特徴量 | " + " | ".join(str(y) for y in range(2016, 2027)) + " |",
          "|---|" + "---|" * 11]
    for c in NOVEL_FEATURES:
        cov = F.groupby("year")[c].apply(lambda s: s.notna().mean())
        L.append(f"| {c} | " + " | ".join(f"{cov.get(y, np.nan):.0%}" for y in range(2016, 2027)) + " |")

    # ---- 2. 値の有無で勝ちやすさが変わらないか / 単独での勝ち馬の当てやすさ ----
    F["win"] = (F.finish_rank == 1).astype(int)
    inv = 1 / F.odds.where(F.odds > 0)
    F["q"] = inv / inv.groupby(F.race_id).transform("sum")
    L += ["", "## 2. リークの検査", "",
          "- 値の有無: 「実際の勝率 ÷ 市場の勝率」を値がある馬・ない馬で比べる (1.00 が中立。片方だけ大きくずれるならリークの疑い)",
          "- 単独の AUC: その特徴量だけで勝ち馬を当てられる度合い (0.5 = 当てられない)。オッズ並み (0.8 超) ならリークを疑う", "",
          "| 特徴量 | 値あり 実際/市場 | 値なし 実際/市場 | 単独 AUC (2023-26) |", "|---|---|---|---|"]
    from sklearn.metrics import roc_auc_score
    t = F[(F.year >= 2023) & F.q.notna()]
    for c in NOVEL_FEATURES:
        has = t[c].notna()
        r1 = t.loc[has, "win"].sum() / t.loc[has, "q"].sum() if has.any() else np.nan
        r0 = t.loc[~has, "win"].sum() / t.loc[~has, "q"].sum() if (~has).any() else np.nan
        v = t.loc[has, c]
        auc = roc_auc_score(t.loc[has, "win"], v) if has.sum() > 1000 else np.nan
        auc = max(auc, 1 - auc) if auc == auc else auc
        L.append(f"| {c} | {r1:.2f} | {r0:.2f} | {auc:.3f} |")

    # ---- 3. 市場と B が見落としている情報か ----
    R = pd.read_csv(a.rows, dtype={"race_id": str}, low_memory=False)
    R["um"] = pd.to_numeric(R.um, errors="coerce")
    F["um"] = pd.to_numeric(F.um, errors="coerce")
    D = R[["race_id", "um", "year", "win", "q", "p", "tan"]].merge(F[["race_id", "um"] + NOVEL_FEATURES], on=["race_id", "um"], how="left")
    D = D[D.q.notna() & D.p.notna()].sort_values(["race_id", "um"]).reset_index(drop=True)
    sets = {"市場 + B (基準)": []}
    sets.update({f"基準 + {g}": cols for g, cols in GROUPS.items()})
    sets["基準 + 3つ全部"] = NOVEL_FEATURES
    years = [2023, 2024, 2025, 2026]
    res = {s: {} for s in sets}
    diffs = {s: [] for s in sets}
    coefs = {}
    base_ll = {}
    for Y in years:
        tr, te = D[D.year < Y], D[D.year == Y]
        st_tr = np.flatnonzero(np.r_[True, tr.race_id.values[1:] != tr.race_id.values[:-1]])
        st_te = np.flatnonzero(np.r_[True, te.race_id.values[1:] != te.race_id.values[:-1]])
        for s, cols in sets.items():
            Xtr, mu, sd = design(tr, cols)
            Xte, _, _ = design(te, cols, mu, sd)
            w = fit_clogit(Xtr, tr.win.values.astype(float), st_tr)
            ll = race_ll(Xte, te.win.values.astype(float), st_te, w)
            res[s][Y] = ll.mean()
            if s == "市場 + B (基準)":
                base_ll[Y] = ll
            else:
                diffs[s].append(ll - base_ll[Y])
            if Y == 2026 and s == "基準 + 3つ全部":
                coefs = dict(zip(["log 市場", "log B"] + cols, w[:2 + len(cols)]))
        print(f"[info] {Y} ({time.time()-t0:.0f}s)", flush=True)
    L += ["", "## 3. 市場と B が見落としている情報か (条件付きロジット、テストの年より前だけで当てはめ)", "",
          "数字はテストの年の「1レースあたりの対数尤度」の、基準 (市場 + B) からの改善 ×1000。正なら情報が増えている。", "",
          "| 組み合わせ | " + " | ".join(str(y) for y in years) + " | 4年通算 | 95% の幅 |", "|---|" + "---|" * (len(years) + 2)]
    for s in sets:
        if s == "市場 + B (基準)":
            L.append(f"| {s} | " + " | ".join(f"{res[s][y]:.4f}" for y in years) + " | (対数尤度) | |")
            continue
        dd = np.concatenate(diffs[s])
        se = dd.std() / np.sqrt(len(dd))
        L.append(f"| {s} | " + " | ".join(f"{(res[s][y]-res['市場 + B (基準)'][y])*1000:+.2f}" for y in years) +
                 f" | {dd.mean()*1000:+.2f} | {(dd.mean()-1.96*se)*1000:+.2f} 〜 {(dd.mean()+1.96*se)*1000:+.2f} |")
    L += ["", "### 係数 (2026 年のテスト用、2022-25 で当てはめ。特徴量は標準化済み、正なら勝ちやすい方向)", "",
          "| 項目 | 係数 |", "|---|---|"] + [f"| {k} | {v:+.3f} |" for k, v in coefs.items()]
    pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-40:]))


if __name__ == "__main__":
    main()
