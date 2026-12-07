"""特徴量の診断レポート.

1. Permutation importance (テスト fold 上, 勝ち馬対数尤度の低下量) と fold 間の安定性
2. 市場残差との相関: 特徴量が「オッズに織り込まれていない情報」を持つか (回収率に直結)
3. 分位ごとの勝率・複勝率・単勝ベタ買い回収率 (レース単位ブートストラップ区間付き)
4. (任意) drop-column ablation: 1つ抜いて再学習したときの変化 (--ablation, 重い)

gain/split ベースの重要度はカーディナリティの高い特徴量に偏り、学習データ上の値なので使わない。

  python feature_report.py --config keiba_loop.yaml --exp-id baseline [--ablation]
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

import common as C


def perm_importance(cfg, df, feats, rng, repeats=3):
    d, ev = cfg["data"], cfg.get("eval", {})
    race, date = df[d["race_id"]], df[d["date"]]
    y = C.target_series(cfg, df)
    win = (pd.to_numeric(df[d["finish"]], errors="coerce") == 1).astype(int)
    X = C.prepare_X(df, feats)
    folds = C.time_folds(date, ev.get("n_folds", 6), ev.get("test_months", 3),
                         ev.get("min_train_months", 24), ev.get("embargo_days", 0),
                         ev.get("holdout_months", 0))
    off = C.market_offset(cfg, df)
    rows = []
    for i, (tr, te, s, e) in enumerate(folds):
        _, m = C.fit_predict(cfg, X[tr], y[tr], X[te].iloc[:1], off[tr], off[te][:1])
        Xt = X[te].copy()
        rt, wt = race[te].reset_index(drop=True), win[te].reset_index(drop=True)
        Xt = Xt.reset_index(drop=True)
        ot = off[te]
        base = C.winner_loglik(C.normalize_in_race(pd.Series(C.predict_with(cfg, m, Xt, ot)), rt), wt, rt)
        for f in feats:
            drops = []
            for _ in range(repeats):
                Xp = Xt.copy()
                Xp[f] = rng.permutation(Xp[f].values)
                ll = C.winner_loglik(C.normalize_in_race(pd.Series(C.predict_with(cfg, m, Xp, ot)), rt), wt, rt)
                drops.append(base - ll)
            rows.append(dict(fold=i, feature=f, drop=float(np.mean(drops))))
    t = pd.DataFrame(rows)
    agg = t.groupby("feature")["drop"].agg(perm_mean="mean", perm_std="std",
                                           folds_positive=lambda s: int((s > 0).sum()),
                                           n_folds="size").reset_index()
    return agg.sort_values("perm_mean", ascending=False)


def market_residual(cfg, df, feats):
    d = cfg["data"]
    race = df[d["race_id"]]
    win = (pd.to_numeric(df[d["finish"]], errors="coerce") == 1).astype(int)
    mp = C.market_prob(df[d["win_odds"]], race)
    resid = win - mp
    rows = []
    for f in feats:
        x = pd.to_numeric(df[f], errors="coerce")
        # レース内順位に変換してからの相関 (レース間の水準差を除く)
        xr = x.groupby(race).rank(pct=True)
        ok = xr.notna() & resid.notna()
        rho_res = float(np.corrcoef(xr[ok], resid[ok])[0, 1]) if ok.sum() > 100 else np.nan
        rho_win = float(np.corrcoef(xr[ok], win[ok])[0, 1]) if ok.sum() > 100 else np.nan
        rho_mkt = float(np.corrcoef(xr[ok], mp[ok])[0, 1]) if ok.sum() > 100 else np.nan
        within = float((x.groupby(race).transform("nunique") > 1).mean())
        rows.append(dict(feature=f, within_race_var=within, corr_win=rho_win, corr_market=rho_mkt,
                         corr_market_residual=rho_res, coverage=float(x.notna().mean())))
    return pd.DataFrame(rows)


def quantile_table(cfg, df, f, q=5):
    d = cfg["data"]
    race = df[d["race_id"]]
    x = pd.to_numeric(df[f], errors="coerce")
    fin = pd.to_numeric(df[d["finish"]], errors="coerce")
    odds = pd.to_numeric(df[d["win_odds"]], errors="coerce")
    try:
        b = pd.qcut(x.groupby(race).rank(pct=True), q, labels=False, duplicates="drop")
    except ValueError:
        return None
    rows = []
    for k in sorted(b.dropna().unique()):
        s = b == k
        ret = np.where(fin[s] == 1, odds[s], 0.0)
        per = pd.DataFrame({"r": race[s].values, "ret": ret}).groupby("r")["ret"].agg(["size", "sum"])
        roi, lo, hi = C.race_bootstrap_roi(per["size"].values, per["sum"].values, n=500)
        rows.append(dict(bin=int(k) + 1, n=int(s.sum()), win_rate=float((fin[s] == 1).mean()),
                         top3_rate=float((fin[s] <= 3).mean()), roi=roi, roi_lo95=lo, roi_hi95=hi))
    return pd.DataFrame(rows)


def ablation(cfg, df, feats):
    import walkforward_eval as W
    base, _ = W.run(cfg, df, feats)
    b = W.metrics(base)["winner_loglik_model"]
    rows = []
    for f in feats:
        o, _ = W.run(cfg, df, [g for g in feats if g != f])
        rows.append(dict(feature=f, loglik_without=W.metrics(o)["winner_loglik_model"], delta=b - W.metrics(o)["winner_loglik_model"]))
    return pd.DataFrame(rows).sort_values("delta", ascending=False)


def verdict(r):
    if r.get("within_race_var", 1) < 0.05:
        return "レース単位の特徴量 (単独では順位を付けられない。展開適性など交互作用で評価)"
    if r["coverage"] < 0.3:
        return "欠損多: 要確認"
    if r["folds_positive"] <= r["n_folds"] / 2 and r["perm_mean"] <= 0:
        return "削除候補 (寄与なし/不安定)"
    if abs(r["corr_market_residual"]) < 0.005 and abs(r["corr_market"]) > 0.2:
        return "的中率向け (市場に織り込み済み → 回収率への寄与は小)"
    if abs(r["corr_market_residual"]) >= 0.01 and r["folds_positive"] > r["n_folds"] / 2:
        return "回収率向け候補 (市場が見落とす情報)"
    return "保留"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--data")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--repeats", type=int, default=3, help="permutation の繰り返し回数")
    ap.add_argument("--out-dir", default="reports")
    a = ap.parse_args()

    cfg = C.load_config(a.config)
    df = C.load_data(cfg, a.data)
    ev = cfg.get("eval", {})
    feats = list(cfg["features"])
    if ev.get("holdout_months"):
        df = df[~C.holdout_mask(df[cfg["data"]["date"]], ev["holdout_months"])].reset_index(drop=True)

    rng = np.random.default_rng(0)
    pi = perm_importance(cfg, df, feats, rng, a.repeats)
    mr = market_residual(cfg, df, feats)
    t = pi.merge(mr, on="feature", how="outer")
    t["verdict"] = t.apply(verdict, axis=1)

    out = pathlib.Path(a.out_dir) / a.exp_id
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "feature_report.csv", index=False)
    L = [f"# 特徴量レポート: {a.exp_id}", "",
         "- perm_mean: テスト fold で値をシャッフルしたときの勝ち馬対数尤度の低下 (大きいほど重要)",
         "- folds_positive: 重要度が正だった fold 数 (少ない = 期間によって効いたり効かなかったり)",
         "- corr_market_residual: (実際の勝ち - 市場確率) との相関。0 から離れるほどオッズが見落とす情報",
         "  ※ 単純相関なので非線形/交互作用の情報は拾わない。目安として使う", "",
         C.df_to_md(t), ""]
    for f in feats:
        qt = quantile_table(cfg, df, f)
        if qt is not None:
            L += [f"### {f} (レース内順位の5分位, 1=小さい)", C.df_to_md(qt), ""]
    if a.ablation:
        ab = ablation(cfg, df, feats)
        ab.to_csv(out / "ablation.csv", index=False)
        L += ["## Drop-column ablation (delta>0 = その特徴量を抜くと悪化)", C.df_to_md(ab), ""]
    C.write_md(out / "feature_report.md", L)
    print("\n".join(L[:12 + len(t)]))


if __name__ == "__main__":
    main()
