"""時系列 walk-forward 評価.

- 学習は常に「テスト期間より過去」のデータのみ (ランダム K-fold は使わない)
- 予測確率はレース内で正規化 (合計 1)
- 市場 (単勝オッズから逆算した確率) と比較し、モデルが市場より情報を持っているかを測る
- 回収率はレース単位ブートストラップで 95% 区間を付ける

使い方:
  python walkforward_eval.py --config keiba_loop.yaml --exp-id baseline
  python walkforward_eval.py --config keiba_loop.yaml --exp-id myexp --drop-features f1,f2 --add-features g1
  python walkforward_eval.py --config keiba_loop.yaml --exp-id current --use-existing-pred pred_prob
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

import common as C


def run(cfg, df, features, use_existing=None):
    d = cfg["data"]
    ev = cfg.get("eval", {})
    race, date = df[d["race_id"]], df[d["date"]]
    y = C.target_series(cfg, df)
    win = (pd.to_numeric(df[d["finish"]], errors="coerce") == 1).astype(int)
    folds = C.time_folds(date, ev.get("n_folds", 6), ev.get("test_months", 3),
                         ev.get("min_train_months", 24), ev.get("embargo_days", 0),
                         ev.get("holdout_months", 0))
    oof = pd.Series(np.nan, index=df.index)
    fold_id = pd.Series(-1, index=df.index)
    X = C.prepare_X(df, features) if use_existing is None else None
    off = C.market_offset(cfg, df)
    for i, (tr, te, s, e) in enumerate(folds):
        if use_existing is None:
            oof[te], _ = C.fit_predict(cfg, X[tr], y[tr], X[te], off[tr], off[te])
        else:
            oof[te] = df.loc[te, use_existing]
        fold_id[te] = i
    mask = fold_id >= 0
    out = pd.DataFrame({
        "race_id": race[mask], "date": date[mask], "fold": fold_id[mask],
        "horse_id": df.loc[mask, d["horse_id"]],
        "finish": df.loc[mask, d["finish"]], "win": win[mask],
        "win_odds": pd.to_numeric(df.loc[mask, d["win_odds"]], errors="coerce"),
        "pred_raw": oof[mask],
    })
    if d.get("umaban") and d["umaban"] in df:
        out["umaban"] = df.loc[mask, d["umaban"]]
    fs = df.loc[mask, d["field_size"]] if d.get("field_size") in df else None
    ok = C.complete_race_mask(out["win_odds"], out["race_id"], fs, cfg.get("eval", {}).get("min_overround", 1.15))
    n_bad = out.loc[~ok, "race_id"].nunique()
    if n_bad:
        print(f"[info] 出走馬の行が欠けたレース {n_bad} 件を評価から除外")
    out = out[ok].copy()
    out["pred_prob"] = C.normalize_in_race(out["pred_raw"], out["race_id"])
    out["market_prob"] = C.market_prob(out["win_odds"], out["race_id"])
    return out, folds


def strategies(o: pd.DataFrame, thresholds):
    rows = []
    o = o.copy()
    o["rank"] = o.groupby("race_id")["pred_prob"].rank(ascending=False, method="first")
    o["ev"] = o["pred_prob"] * o["win_odds"]
    o["ret"] = np.where(o["win"] == 1, o["win_odds"], 0.0)

    def summarize(name, sel):
        b = o[sel]
        per = b.groupby("race_id").agg(stake=("ret", "size"), ret=("ret", "sum"))
        roi, lo, hi = C.race_bootstrap_roi(per["stake"].values, per["ret"].values)
        rows.append(dict(strategy=name, races=len(per), bets=len(b),
                         hit_rate=float((b["win"] == 1).mean()) if len(b) else np.nan,
                         roi=roi, roi_lo95=lo, roi_hi95=hi))

    summarize("単勝: モデル1位", o["rank"] == 1)
    summarize("単勝: 1番人気(市場基準)", o.groupby("race_id")["market_prob"].rank(ascending=False, method="first") == 1)
    for t in thresholds:
        summarize(f"単勝: EV>={t}", o["ev"] >= t)
    return pd.DataFrame(rows)


def calibration(o: pd.DataFrame, bins=10):
    q = pd.qcut(o["pred_prob"], bins, duplicates="drop")
    t = o.groupby(q, observed=True).agg(pred=("pred_prob", "mean"), actual=("win", "mean"),
                                        market=("market_prob", "mean"), n=("win", "size"))
    t.index = t.index.astype(str)
    return t.reset_index(names="bin")


def metrics(o: pd.DataFrame):
    rk = o.groupby("race_id")["pred_prob"].rank(ascending=False, method="first")
    mk = o.groupby("race_id")["market_prob"].rank(ascending=False, method="first")
    fin = pd.to_numeric(o["finish"], errors="coerce")
    res = {
        "n_races": int(o["race_id"].nunique()),
        "winner_loglik_model": C.winner_loglik(o["pred_prob"], o["win"], o["race_id"]),
        "winner_loglik_market": C.winner_loglik(o["market_prob"], o["win"], o["race_id"]),
        "top1_win_rate_model": float(o.loc[rk == 1, "win"].mean()),
        "top1_win_rate_market": float(o.loc[mk == 1, "win"].mean()),
        "top1_in_top3_model": float((fin[rk == 1] <= 3).mean()),
        "brier_model": float(((o["pred_prob"] - o["win"]) ** 2).mean()),
        "brier_market": float(((o["market_prob"] - o["win"]) ** 2).mean()),
    }
    # 市場とのブレンド: モデルが市場に「追加情報」を持つなら最適な重み w>0 になる
    best = (0.0, res["winner_loglik_market"])
    for w in np.linspace(0, 1, 21):
        lp = w * np.log(o["pred_prob"].clip(lower=1e-9)) + (1 - w) * np.log(o["market_prob"].clip(lower=1e-9))
        p = C.normalize_in_race(np.exp(lp), o["race_id"])
        ll = C.winner_loglik(p, o["win"], o["race_id"])
        if ll > best[1]:
            best = (float(w), ll)
    res["blend_best_model_weight"], res["blend_best_loglik"] = best
    res["edge_vs_market"] = res["winner_loglik_model"] - res["winner_loglik_market"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--data", help="設定の data.path を上書き")
    ap.add_argument("--drop-features", default="")
    ap.add_argument("--add-features", default="")
    ap.add_argument("--use-existing-pred", help="既存モデルの予測列を評価だけする (再学習しない)")
    ap.add_argument("--out-dir", default="reports")
    a = ap.parse_args()

    cfg = C.load_config(a.config)
    df = C.load_data(cfg, a.data)
    feats = list(cfg["features"])
    feats = [f for f in feats if f not in set(filter(None, a.drop_features.split(",")))]
    feats += [f for f in filter(None, a.add_features.split(",")) if f not in feats]
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise SystemExit(f"データに無い特徴量: {missing}")

    o, folds = run(cfg, df, feats, a.use_existing_pred)
    thr = cfg.get("eval", {}).get("ev_thresholds", [1.0, 1.1, 1.2, 1.5])
    met = metrics(o)
    per_fold = []
    for f, g in o.groupby("fold"):
        m = metrics(g)
        per_fold.append(dict(fold=int(f), start=str(folds[f][2]), end=str(folds[f][3]),
                             races=m["n_races"], ll_model=m["winner_loglik_model"],
                             ll_market=m["winner_loglik_market"], edge=m["edge_vs_market"],
                             top1_win=m["top1_win_rate_model"]))
    per_fold = pd.DataFrame(per_fold)
    st = strategies(o, thr)
    cal = calibration(o)

    out = pathlib.Path(a.out_dir) / a.exp_id
    out.mkdir(parents=True, exist_ok=True)
    o.to_csv(out / "oof.csv", index=False)
    met["features"] = feats
    met["folds_edge_positive"] = int((per_fold["edge"] > 0).sum())
    met["n_folds"] = int(len(per_fold))
    met["strategies"] = st.to_dict(orient="records")
    met["per_fold"] = per_fold.to_dict(orient="records")
    (out / "metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    L = [f"# Walk-forward 評価: {a.exp_id}", "",
         f"- 特徴量数: {len(feats)} / 評価レース数: {met['n_races']} / fold数: {len(per_fold)}",
         f"- 勝ち馬対数尤度 モデル {met['winner_loglik_model']:.4f} vs 市場 {met['winner_loglik_market']:.4f}"
         f" → edge {met['edge_vs_market']:+.4f} (正なら市場より良い)",
         f"- 市場とのブレンド最適重み (モデル側): {met['blend_best_model_weight']:.2f}"
         f" (0 ならモデルは市場に追加情報を持っていない)",
         f"- モデル1位の勝率 {C.fmt_pct(met['top1_win_rate_model'])} vs 1番人気 {C.fmt_pct(met['top1_win_rate_market'])}",
         f"- モデル1位の複勝圏率 {C.fmt_pct(met['top1_in_top3_model'])}", "",
         "## fold 別", C.df_to_md(per_fold), "",
         "## 単勝戦略 (確定オッズ使用 = 楽観的上限。実運用は購入時オッズで再確認)", C.df_to_md(st), "",
         "## キャリブレーション (pred と actual が近いほど良い)", C.df_to_md(cal), ""]
    C.write_md(out / "report.md", L)
    print("\n".join(L))


if __name__ == "__main__":
    main()
