# -*- coding: utf-8 -*-
"""勝率・3着内率を『直接』予測するモデル(市場補正型)

  ・市場(単勝オッズ)の確率を出発点に置き、モデルは『市場とのズレ』だけを学ぶ(勾配ブースティングの init_score / base_margin)
  ・勝率はレース内で softmax して合計1にし、市場補正の強さ(温度)を別の期間のデータで校正する
  ・成績は的中率ではなく、対数損失(log loss)を市場と比べて見る。市場より小さければ、本当に精度が上がっている

  python winmodel.py                 # 学習して models/winmodel/ に保存(retrain からも呼ばれる)
  python winmodel.py --fallback --max-rows 60000 --iters 60 --out /tmp/x    # ライブラリ未導入環境での動作確認(代用モデル)
"""
import argparse
import json
import logging
import sys
import time

import joblib
import numpy as np
import pandas as pd

import config
import data_loader
import models
import preprocess

log = logging.getLogger("keiba")
OUT_NAME = "winmodel"
PARAMS = {
    "lightgbm": dict(learning_rate=0.04, num_leaves=31, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=0.1),
    "xgboost": dict(learning_rate=0.04, max_depth=5, min_child_weight=10.0, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=0.1),
}


def out_dir():
    return config.OUTPUT_DIR / OUT_NAME


def exists():
    return (out_dir() / "model.joblib").exists()


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def race_softmax(score, race_ids):
    """レース内で softmax(合計1)"""
    s = pd.Series(score)
    mx = s.groupby(race_ids).transform("max")
    e = np.exp(s - mx)
    return (e / e.groupby(race_ids).transform("sum")).values


# ---------------------------------------------------------------- 市場の確率
def market_offsets(df, coef3=None):
    """(勝ちの市場スコア log p, 3着内の市場スコア)。市場の勝率は単勝オッズの逆数をレース内で正規化"""
    inv = 1.0 / df["odds"].astype(float)
    p = (inv / inv.groupby(df["race_id"].values).transform("sum")).clip(lower=1e-5).values
    off_w = np.log(p)
    a, b, c = coef3 if coef3 is not None else (-1.0, 0.8, 0.0)
    lf = np.log(df["field_size"].astype(float).clip(lower=2).values)
    off_3 = a + b * _logit(p) + c * lf
    return p, off_w, off_3


def fit_coef3(df):
    """3着内の市場スコアを、勝率の logit と頭数から最小二乗(ロジスティック)で当てはめる"""
    from sklearn.linear_model import LogisticRegression
    p, _, _ = market_offsets(df)
    lf = np.log(df["field_size"].astype(float).clip(lower=2).values)
    X = np.c_[_logit(p), lf]
    y = (df["finish_rank"] <= 3).astype(int).values
    m = LogisticRegression(C=100.0, max_iter=200).fit(X, y)
    return (float(m.intercept_[0]), float(m.coef_[0][0]), float(m.coef_[0][1]))


# ---------------------------------------------------------------- 分類器
def _fit(name, p, X, y, off, Xv=None, yv=None, offv=None, n_iter=None):
    """返り値: (モデル, 最良の反復回数)。Xvがあれば early stopping"""
    es = Xv is not None
    if name == "lightgbm" and not models.is_standin(name):
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=n_iter or 1500, learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                               min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
                               colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"],
                               random_state=config.SEED, n_jobs=config.N_JOBS, verbose=-1)
        if es:
            m.fit(X, y, init_score=off, eval_set=[(Xv, yv)], eval_init_score=[offv],
                  callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
            return m, int(m.best_iteration_ or m.n_estimators)
        m.fit(X, y, init_score=off)
        return m, m.n_estimators
    if name == "xgboost" and not models.is_standin(name):
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=n_iter or 1500, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                              min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                              reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"], tree_method="hist", eval_metric="logloss", base_score=0.5,
                              random_state=config.SEED, n_jobs=config.N_JOBS,
                              early_stopping_rounds=(config.EARLY_STOPPING_ROUNDS if es else None))
        if es:
            m.fit(X, y, base_margin=off, eval_set=[(Xv, yv)], base_margin_eval_set=[offv], verbose=False)
            return m, int(m.best_iteration + 1)
        m.fit(X, y, base_margin=off)
        return m, m.n_estimators
    # 代用(動作確認専用): オフセットが使えないので、log_oddsなどの特徴量だけで学習する
    from sklearn.ensemble import HistGradientBoostingClassifier
    q = PARAMS["lightgbm"]
    if es:
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=q["learning_rate"] * 2, max_leaf_nodes=q["num_leaves"],
                                           min_samples_leaf=q["min_child_samples"], l2_regularization=q["reg_lambda"], early_stopping=False,
                                           random_state=config.SEED)
        m.fit(X, y)
        errs = [-np.mean(yv * np.log(np.clip(pp[:, 1], 1e-6, 1)) + (1 - yv) * np.log(np.clip(pp[:, 0], 1e-6, 1))) for pp in m.staged_predict_proba(Xv)]
        best = int(np.argmin(errs)) + 1
        n_iter = min(best, n_iter or best)
    m = HistGradientBoostingClassifier(max_iter=n_iter, learning_rate=q["learning_rate"] * 2, max_leaf_nodes=q["num_leaves"],
                                       min_samples_leaf=q["min_child_samples"], l2_regularization=q["reg_lambda"], early_stopping=False,
                                       random_state=config.SEED)
    m.fit(X, y)
    return m, n_iter


def _margin(name, m, X):
    """モデルが足す『市場からのズレ』(ロジット)。代用モデルは全体の log-odds を返す(オフセットは別扱い)"""
    if name in ("lightgbm", "xgboost") and not models.is_standin(name):
        if name == "lightgbm":
            return m.predict(X, raw_score=True)
        return m.predict(X, output_margin=True)
    return m.decision_function(X) if hasattr(m, "decision_function") else _logit(m.predict_proba(X)[:, 1])


def _standin(name):
    return models.is_standin(name)


# ---------------------------------------------------------------- 予測(学習済みの一式から)
def predict_bundle(b, x):
    """x: 1レース以上の出走表(add_features 済み。odds・field_size 必須)。返り値: (p_win, p_top3)。レースごとに合計 1 / 3"""
    X = b["encoder"].transform(x, "num")
    pm, off_w, off_3 = market_offsets(x, b["coef3"])
    rid = x["race_id"].values
    mw = _margin(b["name"], b["model_w"], X)
    m3 = _margin(b["name"], b["model_3"], X)
    if b["standin"]:     # 代用: 全体のスコアが返るので、市場スコアとの差をズレとして扱う
        mw, m3 = mw - off_w, m3 - off_3
    score = off_w + b["a_w"] * mw
    pw = race_softmax(score, rid)
    p3 = _sigmoid(off_3 + b["a_3"] * m3)
    p3 = _norm_top3(p3, rid)
    return pw, p3


def _norm_top3(p, rid):
    """レースごとに、ロジット空間で一律にずらして、3着内率の合計を min(3, 頭数-... ) に合わせる"""
    out = p.copy()
    s = pd.Series(np.arange(len(p)))
    for _, idx in s.groupby(rid, sort=False):
        ix = idx.values
        n = len(ix)
        tgt = float(min(3, n))
        if n <= 3:
            out[ix] = 1.0
            continue
        z = _logit(p[ix])
        lo, hi = -8.0, 8.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if _sigmoid(z + mid).sum() > tgt:
                hi = mid
            else:
                lo = mid
        out[ix] = _sigmoid(z + (lo + hi) / 2)
    return out


# ---------------------------------------------------------------- 評価
def race_nll(p, df):
    """勝ち馬に付けた確率の −log の、レース平均(小さいほど良い)"""
    w = (df["finish_rank"].values == 1)
    pp = pd.Series(np.clip(p, 1e-6, 1)[w])
    pp.index = df["race_id"].values[w]
    return float(-np.log(pp).groupby(level=0).mean().mean())


def binary_ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------- 学習
def train_on(tr, name, params=None, iters=None, cal_frac=0.15, es_frac=0.15):
    """tr(日付順・add_features済み)で学習。前半で学習 → 次の期間で early stopping → 最後の期間で校正と成績 → 全体で作り直す。
    返り値: (bundle, report)"""
    params = params or PARAMS.get(name, PARAMS["lightgbm"])
    tr = tr.dropna(subset=["odds"]).copy()
    tr = tr[tr["odds"] > 1.0].reset_index(drop=True)
    n = len(tr)
    d1, d2 = tr["date"].iloc[int(n * (1 - cal_frac - es_frac))], tr["date"].iloc[int(n * (1 - cal_frac))]
    core, es, cal = tr[tr["date"] < d1], tr[(tr["date"] >= d1) & (tr["date"] < d2)], tr[tr["date"] >= d2]
    enc = preprocess.Encoder().fit(tr)
    coef3 = fit_coef3(core)
    X = {k: enc.transform(v, "num") for k, v in (("core", core), ("es", es), ("cal", cal), ("all", tr))}
    D = {}
    for k, v in (("core", core), ("es", es), ("cal", cal), ("all", tr)):
        p, ow, o3 = market_offsets(v, coef3)
        D[k] = dict(p=p, ow=ow, o3=o3, yw=(v["finish_rank"] == 1).astype(int).values, y3=(v["finish_rank"] <= 3).astype(int).values)
    standin = _standin(name)
    mw, iw = _fit(name, params, X["core"], D["core"]["yw"], D["core"]["ow"], X["es"], D["es"]["yw"], D["es"]["ow"], iters)
    m3, i3 = _fit(name, params, X["core"], D["core"]["y3"], D["core"]["o3"], X["es"], D["es"]["y3"], D["es"]["o3"], iters)
    # 校正(最後の期間): 市場補正の強さ a を、レース内softmaxの対数損失が最小になるように選ぶ
    cw, c3 = _margin(name, mw, X["cal"]), _margin(name, m3, X["cal"])
    if standin:
        cw, c3 = cw - D["cal"]["ow"], c3 - D["cal"]["o3"]
    grid = np.arange(0.0, 1.61, 0.1)
    rid = cal["race_id"].values
    nll = [race_nll(race_softmax(D["cal"]["ow"] + a * cw, rid), cal) for a in grid]
    a_w = float(grid[int(np.argmin(nll))])
    ll3 = [binary_ll(_sigmoid(D["cal"]["o3"] + a * c3), D["cal"]["y3"]) for a in grid]
    a_3 = float(grid[int(np.argmin(ll3))])
    rep = {
        "cal_from": str(cal["date"].min().date()), "cal_to": str(cal["date"].max().date()), "cal_races": int(cal["race_id"].nunique()),
        "win_nll_market": race_nll(D["cal"]["p"], cal), "win_nll_model": float(min(nll)), "win_nll_model_raw": race_nll(race_softmax(D["cal"]["ow"] + cw, rid), cal),
        "top3_ll_market": binary_ll(_sigmoid(D["cal"]["o3"]), D["cal"]["y3"]), "top3_ll_model": float(min(ll3)),
        "a_win": a_w, "a_top3": a_3, "iters_win": iw, "iters_top3": i3,
        "win_hit_model": float(((pd.Series(race_softmax(D["cal"]["ow"] + a_w * cw, rid)).groupby(rid).transform("max").values == race_softmax(D["cal"]["ow"] + a_w * cw, rid)) & (D["cal"]["yw"] == 1)).sum() / cal["race_id"].nunique()),
        "win_hit_market": float(((pd.Series(D["cal"]["p"]).groupby(rid).transform("max").values == D["cal"]["p"]) & (D["cal"]["yw"] == 1)).sum() / cal["race_id"].nunique()),
    }
    rep["win_nll_gain"] = rep["win_nll_market"] - rep["win_nll_model"]      # 正なら市場より精度が高い
    rep["top3_ll_gain"] = rep["top3_ll_market"] - rep["top3_ll_model"]
    # 全期間で作り直す
    mwf, _ = _fit(name, params, X["all"], D["all"]["yw"], D["all"]["ow"], n_iter=max(int(iw * 1.1), 30))
    m3f, _ = _fit(name, params, X["all"], D["all"]["y3"], D["all"]["o3"], n_iter=max(int(i3 * 1.1), 30))
    bundle = {"name": name, "standin": standin, "encoder": enc, "coef3": coef3, "model_w": mwf, "model_3": m3f, "a_w": a_w, "a_3": a_3}
    return bundle, rep


def load():
    return joblib.load(out_dir() / "model.joblib")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lightgbm", choices=["lightgbm", "xgboost"])
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--max-rows", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--out")
    ap.add_argument("--until", help="この日より前だけで学習(検証用)")
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    if a.fallback:
        config.ALLOW_FALLBACK = True
    if not models.lib_ok(models.LIB[a.model]) and not config.ALLOW_FALLBACK:
        raise ImportError(f"{a.model} が入っていません。--fallback で代用モデルによる動作確認はできます")
    t0 = time.time()
    df = data_loader.load_data()
    d = preprocess.add_features(preprocess.filter_rows(df))
    if a.until:
        d = d[d["date"] < pd.Timestamp(a.until)]
    if a.max_rows:
        d = d.tail(a.max_rows)
    d = d.reset_index(drop=True)
    log.info("勝率・3着内率モデルを学習: %s行 / %s", f"{len(d):,}", a.model + ("(代用)" if models.is_standin(a.model) else ""))
    b, rep = train_on(d, a.model, iters=a.iters)
    out = type(out_dir())(a.out) if a.out else out_dir()
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, out / "model.joblib")
    rep["trained_at"] = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M JST")
    rep["model"] = a.model + ("(代用)" if b["standin"] else "")
    rep["rows"] = int(len(d))
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("勝ち馬の対数損失(小さいほど良い): 市場 %.4f → モデル %.4f (差 %+.4f)。3着内: 市場 %.4f → モデル %.4f",
             rep["win_nll_market"], rep["win_nll_model"], rep["win_nll_gain"], rep["top3_ll_market"], rep["top3_ll_model"])
    log.info("市場補正の強さ: 勝率 %.1f / 3着内 %.1f。保存: %s (%.0f秒)", rep["a_win"], rep["a_top3"], out, time.time() - t0)
    return rep


if __name__ == "__main__":
    main()
