# -*- coding: utf-8 -*-
"""XGBoost / LightGBM / CatBoost の回帰モデルと Optuna による探索

ライブラリが入っていない環境で ALLOW_FALLBACK=True にした場合のみ、scikit-learn の
HistGradientBoostingRegressor で代用する(動作確認専用。結果は本物のXGBoost等ではない)。
"""
import importlib.util as iu
import logging
import time

import numpy as np

import config

log = logging.getLogger("keiba")
MODEL_NAMES = ["xgboost", "lightgbm", "catboost"]
LIB = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}


def lib_ok(name):
    return iu.find_spec(name) is not None


def is_standin(name):
    return not lib_ok(LIB[name])


def check_libraries():
    missing = [LIB[n] for n in MODEL_NAMES if not lib_ok(LIB[n])] + ([] if lib_ok("optuna") else ["optuna"])
    if missing and not config.ALLOW_FALLBACK:
        raise ImportError(
            "次のライブラリが入っていません: " + ", ".join(missing) +
            "\n  pip install -r requirements.txt を実行してください。"
            "\n  (動作確認だけしたい場合は config.ALLOW_FALLBACK=True か --fallback で scikit-learn に代用できますが、"
            "本物のXGBoost等の結果ではありません)")
    return missing


def out_name(name):
    return name + ("_standin" if is_standin(name) else "")


# ----------------------------------------------------------------------------
# 探索空間 (Optunaの trial を受け取り、パラメータ辞書を返す)
def space(name, t):
    if name == "xgboost":
        return dict(
            learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            max_depth=t.suggest_int("max_depth", 3, 10),
            min_child_weight=t.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=t.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10.0, log=True))
    if name == "lightgbm":
        return dict(
            learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=t.suggest_int("min_child_samples", 10, 200, log=True),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=t.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10.0, log=True))
    if name == "catboost":
        sp = config.CATBOOST_SPEED          # 1.0=通常 / 0.1=処理を約1/10に(反復数を減らし、学習率を上げ、深さを抑える)
        return dict(
            learning_rate=t.suggest_float("learning_rate", min(0.03 / sp ** 0.5, 0.2), min(0.3 / sp ** 0.5, 0.5), log=True),
            depth=t.suggest_int("depth", 4, 10 if sp >= 1 else 8),
            l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            random_strength=t.suggest_float("random_strength", 0.1, 5.0),
            bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 3.0))
    raise ValueError(name)


# ----------------------------------------------------------------------------
# モデルの作成・学習
def _hgb(name, p, n_iter):
    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = dict(max_iter=n_iter, learning_rate=p["learning_rate"], early_stopping=False, random_state=config.SEED)
    if name == "xgboost":
        kw.update(max_depth=p["max_depth"], max_leaf_nodes=None, min_samples_leaf=int(10 + 5 * p["min_child_weight"]),
                  l2_regularization=p["reg_lambda"])
        kw["max_features"] = p["colsample_bytree"]
    elif name == "lightgbm":
        kw.update(max_leaf_nodes=p["num_leaves"], min_samples_leaf=p["min_child_samples"],
                  l2_regularization=p["reg_lambda"], max_depth=None)
        kw["max_features"] = p["colsample_bytree"]
    else:
        kw.update(max_depth=p["depth"], max_leaf_nodes=None, min_samples_leaf=40, l2_regularization=p["l2_leaf_reg"])
    try:
        return HistGradientBoostingRegressor(**kw)
    except TypeError:
        kw.pop("max_features", None)
        return HistGradientBoostingRegressor(**kw)


def _build(name, p, n_iter, es, cat_cols):
    if is_standin(name):
        return _hgb(name, p, n_iter)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=n_iter, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
            min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
            reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"], tree_method="hist", eval_metric="rmse",
            random_state=config.SEED, n_jobs=config.N_JOBS, early_stopping_rounds=(config.EARLY_STOPPING_ROUNDS if es else None))
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=n_iter, learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
            min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
            colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"],
            random_state=config.SEED, n_jobs=config.N_JOBS, verbose=-1)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=n_iter, learning_rate=p["learning_rate"], depth=p["depth"], l2_leaf_reg=p["l2_leaf_reg"],
        random_strength=p["random_strength"], bagging_temperature=p["bagging_temperature"], loss_function="RMSE",
        random_seed=config.SEED, thread_count=config.N_JOBS, verbose=0, allow_writing_files=False, cat_features=cat_cols)


def fit_es(name, params, Xtr, ytr, Xva, yva, cat_cols=None):
    """検証データで early stopping。(モデル, 最良の反復回数) を返す"""
    if is_standin(name):
        m = _hgb(name, params, 400)
        m.fit(Xtr, ytr)
        errs = [np.mean((p - yva.values) ** 2) for p in m.staged_predict(Xva)]
        best = int(np.argmin(errs)) + 1
        m = _hgb(name, params, best)
        m.fit(Xtr, ytr)
        return m, best
    n_max, es_rounds = config.MAX_ESTIMATORS, config.EARLY_STOPPING_ROUNDS
    if name == "catboost":
        n_max = max(50, int(n_max * config.CATBOOST_SPEED))
        es_rounds = max(5, int(es_rounds * config.CATBOOST_SPEED))
    m = _build(name, params, n_max, True, cat_cols)
    if name == "xgboost":
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return m, int(m.best_iteration) + 1
    if name == "lightgbm":
        import lightgbm as lgb
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
        return m, int(m.best_iteration_)
    m.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=es_rounds, use_best_model=True)
    return m, int(m.get_best_iteration()) + 1


def fit_fixed(name, params, n_iter, X, y, cat_cols=None):
    m = _build(name, params, max(int(n_iter), 1), False, cat_cols)
    if name == "xgboost" and not is_standin(name):
        m.fit(X, y, verbose=False)
    else:
        m.fit(X, y)
    return m


def predict(m, X):
    return np.asarray(m.predict(X), dtype="float64")


def importance(name, m, X, y, seed=0):
    """特徴量重要度(名前→値)。本物のライブラリは内蔵の重要度、代用モデルは置換重要度"""
    cols = list(X.columns)
    if not is_standin(name):
        imp = np.asarray(m.feature_importances_, dtype="float64")
        return dict(zip(cols, imp / (imp.sum() or 1.0)))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(15000, len(X)), replace=False)
    Xs, ys = X.iloc[idx].reset_index(drop=True), y.iloc[idx].values
    base = np.mean((m.predict(Xs) - ys) ** 2)
    out = {}
    for c in cols:
        t = Xs.copy()
        t[c] = rng.permutation(t[c].values)
        out[c] = max(np.mean((m.predict(t) - ys) ** 2) - base, 0.0)
    s = sum(out.values()) or 1.0
    return {k: v / s for k, v in out.items()}


# ----------------------------------------------------------------------------
# Optuna (未導入で ALLOW_FALLBACK=True のときだけ、同じ書き方のランダム探索で代用)
class _MiniTrial:
    def __init__(self, rng):
        self.rng, self.params, self.user_attrs = rng, {}, {}

    def suggest_float(self, n, lo, hi, log=False):
        v = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))) if log else float(self.rng.uniform(lo, hi))
        self.params[n] = v
        return v

    def suggest_int(self, n, lo, hi, log=False):
        v = int(round(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))) if log else int(self.rng.randint(lo, hi + 1))
        v = min(max(v, lo), hi)
        self.params[n] = v
        return v

    def set_user_attr(self, k, v):
        self.user_attrs[k] = v


class _MiniStudy:
    def __init__(self, seed):
        self.rng = np.random.RandomState(seed)
        self.best_value, self.best_trial, self.best_params = np.inf, None, None

    def optimize(self, objective, n_trials):
        for i in range(n_trials):
            t = _MiniTrial(self.rng)
            v = objective(t)
            log.info("    trial %d/%d  value=%.4f", i + 1, n_trials, v)
            if v < self.best_value:
                self.best_value, self.best_trial, self.best_params = v, t, dict(t.params)


def make_study():
    if lib_ok("optuna"):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.INFO)
        return optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
    return _MiniStudy(config.SEED)


def tune(name, Xtr, ytr, Xva, yva, n_trials, cat_cols=None):
    """RMSE(検証データ)が最小になるパラメータを探す。 (best_params, best_iter, best_rmse) を返す"""
    study = make_study()
    t0 = time.time()

    def objective(trial):
        p = space(name, trial)
        m, best_it = fit_es(name, p, Xtr, ytr, Xva, yva, cat_cols)
        rmse = float(np.sqrt(np.mean((predict(m, Xva) - yva.values) ** 2)))
        trial.set_user_attr("best_iter", best_it)
        return rmse

    study.optimize(objective, n_trials=n_trials)
    log.info("  [%s] 探索完了 %.0f秒  最良RMSE=%.4f", name, time.time() - t0, study.best_value)
    return dict(study.best_params), int(study.best_trial.user_attrs["best_iter"]), float(study.best_value)
