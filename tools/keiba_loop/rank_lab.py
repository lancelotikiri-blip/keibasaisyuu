"""オッズを使わずに「予想順位がどれだけ着順どおりか」を上げる実験。

  python rank_lab.py --config keiba_loop.yaml --exp all [--holdout]

評価 (回収率ではなく予想精度):
  1位が1着 / 1位が3着内 / 1・2位が1・2着 / 1-3位が1-3着 / 勝ち馬の予想順位(平均) / 順位相関
基準として人気順の値も並べる (学習・特徴量にはオッズを使わない。欠けたレースの除外にだけオッズの合計を使う)。
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from venue_features import VENUE_FEATURES, add_venue_features  # noqa: E402
from rating_features import PERF_FEATURES, RATING_FEATURES, add_perf_index, add_ratings  # noqa: E402

ODDS_COLS = {"odds", "log_odds", "popularity", "pop_rel", "mkt_prob", "mark_glyph"}


# ---------- 評価 ----------
def rank_metrics(race, finish, score):
    d = pd.DataFrame({"race": race, "fin": finish, "s": score})
    d = d.sample(frac=1.0, random_state=0)  # 同点は無作為
    d["rk"] = d.groupby("race").s.rank(ascending=False, method="first")
    p = d[d.rk <= 3].pivot_table(index="race", columns="rk", values="fin", aggfunc="first")
    f1, f2, f3 = p[1.0], p[2.0], p[3.0]
    win_rk = d[d.fin == 1].groupby("race").rk.min()
    d["fr"] = d.groupby("race").fin.rank()
    sp = d.groupby("race")[["fr", "rk"]].corr().unstack().iloc[:, 1]
    return {
        "1位が1着": (f1 == 1).mean(),
        "1位が3着内": (f1 <= 3).mean(),
        "1・2位が1・2着": ((f1 <= 2) & (f2 <= 2)).mean(),
        "1-3位が1-3着": ((f1 <= 3) & (f2 <= 3) & (f3 <= 3)).mean(),
        "勝ち馬の予想順位": win_rk.mean(),
        "順位相関": sp.mean(),
    }


# ---------- モデル ----------
def lgb_params(obj):
    base = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1)
    return {**base, **obj}


def fit_score(kind, Xtr, tr, Xte, te):
    import lightgbm as lgb
    fin_tr = tr.finish_rank.values
    n_tr = tr.groupby("race_id").race_id.transform("size").values
    if kind == "win":
        m = lgb.LGBMClassifier(**lgb_params({}))
        m.fit(Xtr, (fin_tr == 1).astype(int))
        return m.predict_proba(Xte)[:, 1]
    if kind == "top3":
        m = lgb.LGBMClassifier(**lgb_params({}))
        m.fit(Xtr, (fin_tr <= 3).astype(int))
        return m.predict_proba(Xte)[:, 1]
    if kind == "pct":  # 着順の割合 (0=1着, 1=最下位) を回帰
        m = lgb.LGBMRegressor(**lgb_params({}))
        m.fit(Xtr, (fin_tr - 1) / np.maximum(n_tr - 1, 1))
        return -m.predict(Xte)
    if kind.startswith("rank"):  # LambdaRank: 上位ほど高い関連度
        rel = {"rank": [0, 5, 3, 2, 1, 1], "rank_top1": [0, 7, 3, 1, 0, 0]}[kind]
        lab = np.select([fin_tr == 1, fin_tr == 2, fin_tr == 3, fin_tr <= 5], rel[1:5], 0)
        order = np.argsort(tr.race_id.values, kind="stable")
        Xs = Xtr.iloc[order]
        grp = tr.race_id.values[order]
        _, sizes = np.unique(grp, return_counts=True)
        # np.unique はソート済み順に数える → order もソート済み
        m = lgb.LGBMRanker(**lgb_params({"objective": "lambdarank", "lambdarank_truncation_level": 5,
                                         "label_gain": list(range(0, 32))}))
        m.fit(Xs, lab[order], group=sizes)
        return m.predict(Xte)
    raise ValueError(kind)


def clogit_index(Xtr, tr, Xte, cols):
    """条件付きロジット (レース内 softmax) の線形指数。係数が読める独自指数。"""
    from scipy.optimize import minimize
    mu = Xtr[cols].mean()
    sd = Xtr[cols].std().replace(0, 1)
    A = ((Xtr[cols] - mu) / sd).fillna(0).values
    B = ((Xte[cols] - mu) / sd).fillna(0).values
    race = pd.factorize(tr.race_id)[0]
    win = (tr.finish_rank.values == 1).astype(float)
    nr = race.max() + 1

    def nll(w):
        s = A @ w
        s = s - s.max()
        e = np.exp(s)
        den = np.bincount(race, e, nr)
        ll = (s * win).sum() - np.log(den[race[win == 1]]).sum()
        p = e / den[race]
        grad = A.T @ (win - p)
        l2 = 1e-3 * len(A) / 100
        return -ll + l2 * w @ w, -grad + 2 * l2 * w

    w = minimize(nll, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
    return B @ w, dict(zip(cols, w))


# ---------- メイン ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp", default="all")
    ap.add_argument("--holdout", action="store_true", help="2026 (holdout) で確認する")
    ap.add_argument("--out", default="reports/rank_lab")
    ap.add_argument("--agari", default="", help="ledger/horse_agari.csv (コースの脚質の偏りに使う)")
    ap.add_argument("--raw", default="", help="タイム差を取る生データ (カンマ区切り)")
    ap.add_argument("--k-horse", type=float, default=24)
    ap.add_argument("--k-person", type=float, default=8)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    t0 = time.time()
    df = C.load_data(cfg)
    df["date"] = pd.to_datetime(df["date"])
    df["race_id"] = df["race_id"].astype(str)
    df = df[df.finish_rank.notna()].reset_index(drop=True)
    print(f"[info] 読み込み {len(df):,} 行 ({time.time()-t0:.0f}s)")
    df = add_ratings(df, k_horse=a.k_horse, k_person=a.k_person)
    if a.raw and "time_diff_win" not in df:
        raw = []
        for pth in a.raw.split(","):
            r = pd.read_csv(pth, usecols=["race_id", "um", "time_diff_win"], low_memory=False)
            raw.append(r)
        raw = pd.concat(raw).astype({"race_id": str}).drop_duplicates(["race_id", "um"], keep="last")
        raw["um"] = pd.to_numeric(raw.um, errors="coerce")
        df["um"] = pd.to_numeric(df.um, errors="coerce")
        df = df.merge(raw, on=["race_id", "um"], how="left")
        print(f"[info] タイム差の結合率 {df.time_diff_win.notna().mean():.3f}")
    if "time_diff_win" in df:
        df = add_perf_index(df)
        print(f"[info] パフォーマンス指数 ({time.time()-t0:.0f}s)")
    print(f"[info] レーティング計算 ({time.time()-t0:.0f}s)")
    if a.agari:
        vd, vcols = add_venue_features(df, a.agari)
        vd["um"] = pd.to_numeric(vd.um, errors="coerce")
        df["um"] = pd.to_numeric(df.um, errors="coerce")
        df = df.merge(vd[["race_id", "um"] + vcols].drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
        print(f"[info] 競馬場・コース特徴量 ({time.time()-t0:.0f}s) " +
              ", ".join(f"{c} {df[c].notna().mean():.2f}" for c in vcols), flush=True)
    comp = C.complete_race_mask(df.odds, df.race_id, df.get("field_size"))
    base_feats = [f for f in cfg["features"] if f not in ODDS_COLS and f in df.columns]
    ev = cfg["eval"]
    if a.holdout:
        ho = C.holdout_mask(df.date, ev["holdout_months"])
        folds = [(~ho, ho)]
    else:
        folds = C.time_folds(df.date, ev["n_folds"], ev["test_months"], ev.get("min_train_months", 36),
                             ev.get("embargo_days", 0), ev["holdout_months"])
    PF = [c for c in PERF_FEATURES if c in df]
    VF = [c for c in VENUE_FEATURES if c in df]
    X_all = C.prepare_X(df, base_feats + RATING_FEATURES + PF + VF)

    exps = {
        "win_base": ("win", base_feats),
        "top3_base": ("top3", base_feats),
        "pct_base": ("pct", base_feats),
        "rank_base": ("rank", base_feats),
        "rank_top1_base": ("rank_top1", base_feats),
        "win_elo": ("win", base_feats + RATING_FEATURES),
        "rank_elo": ("rank", base_feats + RATING_FEATURES),
        "top3_elo": ("top3", base_feats + RATING_FEATURES),
        "win_perf": ("win", base_feats + PF),
        "win_elo_perf": ("win", base_feats + RATING_FEATURES + PF),
        "rank_elo_perf": ("rank_top1", base_feats + RATING_FEATURES + PF),
        "rank_venue": ("rank_top1", base_feats + RATING_FEATURES + PF + VF),
        "idx_perf_only": ("col:pi_ewm", []),
        "idx_perf_best5": ("col:pi_best5", []),
        "idx_elo_only": ("col:elo_h", []),
        "idx_sf3_only": ("col:h_sf3", []),
        "idx_clogit_perf": ("clogit", ["pi_ewm_rel", "pi_best5_rel", "pi_mean3_rel", "pi_vs_field", "elo_j_rel", "elo_t",
                                       "h_fin3", "h_top3_rate", "h_dist_z", "jt_top3", "h_rest_days", "wt_carried", "age", "elo_n"]),
        "idx_clogit": ("clogit", ["elo_h_rel", "elo_hs_rel", "elo_j_rel", "elo_t", "h_sf3_rel", "h_sf_best5",
                                  "h_fin3", "h_top3_rate", "h_dist_z", "jt_top3", "j_win", "h_rest_days",
                                  "wt_carried", "age", "elo_n"]),
    }
    if a.exp != "all":
        exps = {k: v for k, v in exps.items() if k in a.exp.split(",")}
    exps = {"market": ("market", [])} | exps

    rows, preds = {}, {}
    test_idx_all = []
    for name, (kind, feats) in exps.items():
        scores = []
        cm = comp.values
        for f in folds:
            tr_i = np.nonzero(f[0] & cm)[0]
            te_i = np.nonzero(f[1] & cm)[0]
            tr, te = df.iloc[tr_i], df.iloc[te_i]
            if kind == "market":
                s = -te.odds.values
            elif kind.startswith("col:"):
                s = te[kind[4:]].fillna(te[kind[4:]].min() - 1 if te[kind[4:]].notna().any() else 0).values
            elif kind == "clogit":
                s, w = clogit_index(X_all.iloc[tr_i], tr, X_all.iloc[te_i], feats)
                rows.setdefault("_clogit_w", {}).update({k: round(float(v), 3) for k, v in w.items()})
            else:
                s = fit_score(kind, X_all.iloc[tr_i][feats], tr, X_all.iloc[te_i][feats], te)
            scores.append(pd.Series(s, index=te.index))
        sc = pd.concat(scores)
        te_all = df.loc[sc.index]
        rows[name] = rank_metrics(te_all.race_id.values, te_all.finish_rank.values, sc.values)
        preds[name] = sc
        print(f"[{time.time()-t0:5.0f}s] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in rows[name].items()), flush=True)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = rows.pop("_clogit_w", None)
    res = pd.DataFrame(rows).T
    tag = "holdout" if a.holdout else "wf"
    res.to_csv(out / f"rank_lab_{tag}.csv", encoding="utf-8-sig")
    pd.DataFrame(preds).assign(race_id=df.race_id, finish=df.finish_rank, um=df.um, odds=df.odds, date=df.date).dropna(how="all", subset=list(preds)) \
        .to_csv(out / f"rank_lab_{tag}_scores.csv.gz", index=True)
    if w:
        json.dump(w, open(out / f"clogit_weights_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
