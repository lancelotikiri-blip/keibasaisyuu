"""風向き × 直線の向き が展開 (前が有利か・後ろが有利か) を変えるか、そして市場がそれを見落としているかを確かめる。

1. レースごとの「前の有利さ」b: 最終コーナーの位置の割合から着順の割合への傾き (novel_features と同じ。正 = 前が有利)
2. 発走時刻の風を、気象庁の10分値 (ledger/jma_wind10.csv) から取る。風が「吹いていく向き」のベクトル (東向き成分 u, 北向き成分 v)
3. 競馬場ごとに b = a + c_u·u + c_v·v を当てはめる。(c_u, c_v) の向きが「追い風になると前が有利になる向き」=
   データから推定した直線の向き。テストの年より前の年だけで当てはめる (毎年作り直す)
4. 馬ごとの特徴量: 風で予想される前の有利さの変化 × その馬の脚質 (前走までの位置。前に行く馬ほど正)
5. 市場 + B に対して情報が増えるか (novel_eval と同じ条件付きロジット)

python wind_eval.py --raw ml_dataset.csv.gz,ledger/new_ml_rows.csv --agari ledger/horse_agari.csv --wind ledger/jma_wind10.csv \
    --feat <novel feat.csv.gz> --rows <value_rows.csv.gz> --out report.md
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from novel_eval import design, fit_clogit, race_ll  # noqa: E402
from novel_features import _corner_last  # noqa: E402

DIRS = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東", "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
DEG = {d: i * 22.5 for i, d in enumerate(DIRS)}
COMPASS = lambda deg: DIRS[int(((deg % 360) + 11.25) // 22.5) % 16]  # noqa: E731


def race_wind(raw_paths, wind_path):
    races = pd.concat([pd.read_csv(p, usecols=lambda c: c in ("race_id", "date", "venue", "post_time", "surface"), low_memory=False)
                       for p in raw_paths.split(",")]).astype({"race_id": str}).drop_duplicates("race_id", keep="last")
    w = pd.read_csv(wind_path, low_memory=False)
    w["ws"] = pd.to_numeric(w.ws.astype(str).str.replace(r"[\)\]\s]", "", regex=True), errors="coerce")
    w["wd"] = w.wd.astype(str).str.replace(r"[\)\]\s]", "", regex=True)
    w["wdeg"] = w.wd.map(DEG)
    w.loc[w.wd.astype(str).str.contains("静穏"), ["ws", "wdeg"]] = [0.0, 0.0]
    # 風が吹いていく向き (風向 = 吹いてくる向き の反対)
    to = np.deg2rad(w.wdeg + 180)
    w["u"] = w.ws * np.sin(to)
    w["v"] = w.ws * np.cos(to)
    w["t"] = pd.to_datetime(w.date + " " + w.time.astype(str), errors="coerce")
    races["t"] = pd.to_datetime(races.date.astype(str).str[:10] + " " + races.post_time.astype(str), errors="coerce")
    # 発走の10分前〜発走後10分 (レース中) の平均
    out = []
    w = w.dropna(subset=["t"]).sort_values("t")
    for v, g in races.dropna(subset=["t"]).groupby("venue"):
        ww = w[w.venue == v].set_index("t")[["ws", "u", "v"]]
        if ww.empty:
            continue
        roll = ww.rolling("20min", closed="both").mean()   # t の時点で [t-20分, t] の平均
        g = g.sort_values("t").copy()
        g["t2"] = g.t + pd.Timedelta(minutes=10)
        m = pd.merge_asof(g, roll.reset_index().rename(columns={"t": "t2"}), on="t2", direction="backward",
                          tolerance=pd.Timedelta(minutes=10))
        out.append(m)
    r = pd.concat(out, ignore_index=True)
    r["date"] = pd.to_datetime(r.date)
    return r[[c for c in ["race_id", "date", "venue", "surface", "ws", "u", "v"] if c in r]]


def race_bias(F, agari_path):
    ag = pd.read_csv(agari_path, dtype={"race_id": str})
    ag["um"] = pd.to_numeric(ag.um, errors="coerce")
    ag["pos"] = ag.corners.map(_corner_last)
    r = F[["race_id", "um", "horse_key", "date", "finish_rank"]].merge(
        ag[["race_id", "um", "pos"]].drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
    g = r.groupby("race_id")
    n = g.finish_rank.transform("count")
    r["fp"] = (r.finish_rank - 1) / (n - 1).where(n > 1)
    c = g.pos.transform("count")
    r["pp"] = (g.pos.rank(method="average") - 1) / (c - 1).where(c > 1)
    t = r.dropna(subset=["fp", "pp"])
    gg = t.groupby("race_id")
    mx, my = gg.pp.transform("mean"), gg.fp.transform("mean")
    cov = ((t.pp - mx) * (t.fp - my)).groupby(t.race_id).sum()
    var = ((t.pp - mx) ** 2).groupby(t.race_id).sum()
    # b > 0 = 位置が前 (pp 小) ほど着順も前 (fp 小) = 前が有利
    b = (cov / var.where(var > 0)).clip(-1.5, 1.5).rename("b")
    # 馬の脚質: 前走まで3走の位置の割合の平均 (0 = 先頭)
    r = r.sort_values(["horse_key", "date", "race_id"])
    h = r.groupby("horse_key", sort=False).pp
    r["style"] = pd.concat([h.shift(1), h.shift(2), h.shift(3)], axis=1).mean(axis=1)
    return b.reset_index(), r[["race_id", "um", "style"]]


def fit_venue(R, years):
    """年ごとに、その年より前だけで 競馬場別に b = a + cu·u + cv·v を当てはめる"""
    coefs, rows = {}, []
    for Y in years:
        tr = R[(R.date.dt.year < Y) & R.b.notna() & R.u.notna()]
        for v, g in tr.groupby("venue"):
            if len(g) < 300:
                continue
            X = np.column_stack([np.ones(len(g)), g.u, g.v])
            beta, *_ = np.linalg.lstsq(X, g.b.values, rcond=None)
            res = g.b.values - X @ beta
            s2 = res @ res / (len(g) - 3)
            se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
            coefs[(Y, v)] = beta
            rows.append({"year": Y, "venue": v, "n": len(g), "cu": beta[1], "cv": beta[2], "se_u": se[1], "se_v": se[2]})
    return coefs, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ["raw", "agari", "wind", "feat", "rows", "out"]:
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    F = pd.read_csv(a.feat, dtype={"race_id": str}, parse_dates=["date"], low_memory=False)
    F["um"] = pd.to_numeric(F.um, errors="coerce")
    W = race_wind(a.raw, a.wind)
    B, S = race_bias(F, a.agari)
    R = W.merge(B, on="race_id", how="left")
    print(f"[info] 風が取れたレース {R.ws.notna().sum():,} / {len(R):,}", flush=True)
    years = list(range(2017, 2027))
    coefs, C = fit_venue(R, years)
    # 全期間で当てはめた値 (説明用)
    _, Call = fit_venue(R, [2027])
    L = ["# 風向き × 直線の向き で展開が変わるか", "",
         "風のデータ: 気象庁「過去の気象データ」の10分値 (競馬場の近くの観測点)。発走の10分前〜10分後の平均。",
         "前の有利さ b: レースごとに「最終コーナーの位置の割合 → 着順の割合」の傾き (正 = 前が有利、平均は約 0.4)。", "",
         "## 1. 風で前の有利さは変わるか (2015-2026 全期間で当てはめ、説明用)", "",
         "風のベクトル (吹いていく向き) で b を説明した。「前が有利になる風の向き」= 直線で追い風になる向き と考えられる。", "",
         "| 競馬場 | レース | 前が有利になる風の向き (吹いていく先) | 風 1m/s あたりの b の変化 | t 値 |", "|---|---|---|---|---|"]
    for _, r in Call.iterrows():
        mag = np.hypot(r.cu, r.cv)
        se = np.hypot(r.cu * r.se_u, r.cv * r.se_v) / mag if mag > 0 else np.nan
        deg = np.rad2deg(np.arctan2(r.cu, r.cv)) % 360
        L.append(f"| {r.venue} | {int(r.n):,} | {COMPASS(deg)} ({deg:.0f}°) | {mag:+.4f} | {mag / se:.1f} |")

    # ---- 年ごとに作り直した係数で、テストの年の b をどれだけ説明できるか ----
    R["wind_b"] = np.nan
    for (Y, v), beta in coefs.items():
        m = (R.date.dt.year == Y) & (R.venue == v)
        R.loc[m, "wind_b"] = beta[1] * R.loc[m, "u"] + beta[2] * R.loc[m, "v"]
    t = R[(R.date.dt.year >= 2020) & R.wind_b.notna() & R.b.notna()]
    corr = t.groupby(t.date.dt.year).apply(lambda g: np.corrcoef(g.wind_b, g.b)[0, 1])
    L += ["", "## 2. 前の年までの当てはめで、その年の展開をどれだけ説明できるか", "",
          "風から予想した b の変化 と 実際の b の相関 (0 なら説明できない)", "",
          "| 年 | " + " | ".join(str(y) for y in corr.index) + " |", "|---|" + "---|" * len(corr),
          "| 相関 | " + " | ".join(f"{c:+.3f}" for c in corr.values) + " |"]
    strong = t[t.wind_b.abs() >= t.wind_b.abs().quantile(0.8)]
    L += ["", f"- 風の影響が大きいと予想したレース (上位20%) で: 予想が前有利 → 実際の b 平均 "
          f"{strong[strong.wind_b > 0].b.mean():.3f}、予想が後ろ有利 → {strong[strong.wind_b < 0].b.mean():.3f} (全体平均 {t.b.mean():.3f})"]

    # ---- 馬ごとの特徴量と、市場 + B に対する上乗せ ----
    H = F[["race_id", "um", "date", "finish_rank", "odds"]].merge(S, on=["race_id", "um"], how="left") \
        .merge(R[["race_id", "ws", "wind_b"]], on="race_id", how="left")
    H["front"] = 0.5 - H["style"]                     # 前に行く馬ほど正
    H["wind_x_style"] = H.wind_b * H.front             # 正 = 風がこの馬の脚質に味方
    Rw = pd.read_csv(a.rows, dtype={"race_id": str}, low_memory=False)
    Rw["um"] = pd.to_numeric(Rw.um, errors="coerce")
    D = Rw[["race_id", "um", "year", "win", "q", "p", "pop", "tan"]].merge(
        H[["race_id", "um", "wind_x_style", "front", "ws"]], on=["race_id", "um"], how="left") \
        .merge(F[["race_id", "um", "ap_bias_last"]], on=["race_id", "um"], how="left")
    D = D[D.q.notna() & D.p.notna()].sort_values(["race_id", "um"]).reset_index(drop=True)
    sets = {"市場 + B (基準)": [], "基準 + 風×脚質": ["wind_x_style"],
            "基準 + 前走の展開の不利": ["ap_bias_last"], "基準 + 風×脚質 + 前走の展開の不利": ["wind_x_style", "ap_bias_last"]}
    res, diffs = {s: {} for s in sets}, {s: [] for s in sets}
    yrs = [2023, 2024, 2025, 2026]
    for Y in yrs:
        tr, te = D[D.year < Y], D[D.year == Y]
        st_tr = np.flatnonzero(np.r_[True, tr.race_id.values[1:] != tr.race_id.values[:-1]])
        st_te = np.flatnonzero(np.r_[True, te.race_id.values[1:] != te.race_id.values[:-1]])
        for s, cols in sets.items():
            Xtr, mu, sd = design(tr, cols)
            Xte, _, _ = design(te, cols, mu, sd)
            w = fit_clogit(Xtr, tr.win.values.astype(float), st_tr)
            ll = race_ll(Xte, te.win.values.astype(float), st_te, w)
            res[s][Y] = ll.mean()
            if cols:
                diffs[s].append(ll - base)
            else:
                base = ll
    L += ["", "## 3. 市場と B が見落としている情報か (条件付きロジット、改善 ×1000、テストの年より前だけで当てはめ)", "",
          "| 組み合わせ | " + " | ".join(map(str, yrs)) + " | 4年 | 95% の幅 |", "|---|" + "---|" * (len(yrs) + 2)]
    for s in list(sets)[1:]:
        dd = np.concatenate(diffs[s])
        se = dd.std() / np.sqrt(len(dd))
        L.append(f"| {s} | " + " | ".join(f"{(res[s][y]-res['市場 + B (基準)'][y])*1000:+.2f}" for y in yrs) +
                 f" | {dd.mean()*1000:+.2f} | {(dd.mean()-1.96*se)*1000:+.2f}〜{(dd.mean()+1.96*se)*1000:+.2f} |")

    # ---- 風が味方する馬は市場より勝つか ----
    D["pay"] = D.tan.fillna(0) * D.win
    x = D[D.wind_x_style.notna()].copy()
    x["bin"] = pd.qcut(x.wind_x_style, 5, labels=["1 風が敵", "2", "3", "4", "5 風が味方"])
    L += ["", "## 4. 風がその馬の脚質に味方するか (5等分、2022-2026)", "",
          "| 区分 | 頭数 | 実際の勝率 ÷ 市場の勝率 | 単勝回収 | 1-6番人気の 実際/市場 | 1-6番人気の単勝回収 |", "|---|---|---|---|---|---|"]
    for k, g in x.groupby("bin", observed=True):
        h = g[g["pop"] <= 6]
        L.append(f"| {k} | {len(g):,} | {g.win.sum()/g.q.sum():.3f} | {g.pay.sum()/len(g)/100:.1%} | "
                 f"{h.win.sum()/h.q.sum():.3f} | {h.pay.sum()/len(h)/100:.1%} |")
    top = x[x.bin == "5 風が味方"]
    L += ["", "「風が味方」の年ごと: " + ", ".join(f"{y}: 実際/市場 {g.win.sum()/g.q.sum():.2f} 単勝 {g.pay.sum()/len(g)/100:.0%}"
                                           for y, g in top.groupby("year"))]
    pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
