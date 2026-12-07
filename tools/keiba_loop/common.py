"""keiba-ml-loop 共通ユーティリティ.

前提データ形式: 1行 = 1頭 × 1レース (出走表 + 結果)。列名は keiba_loop.yaml で対応付ける。
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- config / data
def load_config(path: str) -> dict:
    p = pathlib.Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError:
            sys.exit("PyYAML が必要です: pip install pyyaml  (または設定を .json で書く)")
        return yaml.safe_load(text)
    return json.loads(text)


def load_table(path: str) -> pd.DataFrame:
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def load_data(cfg: dict, path: str | None = None) -> pd.DataFrame:
    d = cfg["data"]
    df = load_table(path or d["path"])
    df[d["date"]] = pd.to_datetime(df[d["date"]])
    return df.sort_values([d["date"], d["race_id"]]).reset_index(drop=True)


def target_series(cfg: dict, df: pd.DataFrame) -> pd.Series:
    d = cfg["data"]
    kind = cfg.get("model", {}).get("target", "win")
    fin = pd.to_numeric(df[d["finish"]], errors="coerce")
    if kind == "top3":
        return (fin <= 3).astype(int)
    if kind == "top2":
        return (fin <= 2).astype(int)
    return (fin == 1).astype(int)


def prepare_X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(float)
        elif not pd.api.types.is_numeric_dtype(X[c]):
            num = pd.to_numeric(X[c], errors="coerce")
            if num.notna().sum() >= 0.9 * X[c].notna().sum():      # 数字の列が文字列で読まれただけ
                X[c] = num
            else:                                                   # カテゴリ → 整数コード
                codes = X[c].astype("category").cat.codes.astype(float)
                X[c] = codes.where(codes >= 0, np.nan)
    return X


# ---------------------------------------------------------------- probabilities
def normalize_in_race(p: pd.Series, race: pd.Series) -> pd.Series:
    p = p.clip(lower=1e-9)
    return p / p.groupby(race).transform("sum")


def complete_race_mask(odds: pd.Series, race: pd.Series, field_size: pd.Series | None = None,
                       min_overround: float = 1.15) -> pd.Series:
    """出走馬の行が欠けていないレースか。sum(1/単勝オッズ) が控除率から期待される値 (JRA ≈1.25) より小さい、
    または行数が頭数の8割未満なら「欠けている」。欠けたレースではレース内正規化で残った馬の確率が過大になり、回収率が水増しされる。"""
    ov = (1.0 / pd.to_numeric(odds, errors="coerce")).groupby(race).transform("sum")
    ok = ov >= min_overround
    if field_size is not None:
        n = race.groupby(race).transform("size")
        ok &= n >= 0.8 * pd.to_numeric(field_size, errors="coerce").fillna(n)
    return ok


def market_prob(odds: pd.Series, race: pd.Series) -> pd.Series:
    inv = 1.0 / pd.to_numeric(odds, errors="coerce").where(lambda s: s > 0)
    return inv / inv.groupby(race).transform("sum")


def winner_loglik(p: pd.Series, win: pd.Series, race: pd.Series) -> float:
    """レース単位の多項対数尤度 (勝ち馬に付けた確率の log の平均)。大きいほど良い。"""
    m = win == 1
    vals = np.log(p[m].clip(lower=1e-9))
    return float(vals.groupby(race[m]).first().mean())


# ---------------------------------------------------------------- folds
def time_folds(dates: pd.Series, n_folds: int, test_months: int,
               min_train_months: int, embargo_days: int = 0,
               holdout_months: int = 0):
    """拡張ウィンドウ型 walk-forward。最新 holdout_months は評価から除外 (最終確認用に温存)。"""
    end = dates.max() + pd.Timedelta(days=1)
    if holdout_months:
        end = end - pd.DateOffset(months=holdout_months)
    start = dates.min()
    folds = []
    for k in range(n_folds, 0, -1):
        te_start = end - pd.DateOffset(months=test_months * k)
        te_end = te_start + pd.DateOffset(months=test_months)
        if te_start - start < pd.Timedelta(days=int(30.4 * min_train_months)):
            continue
        tr = dates < (te_start - pd.Timedelta(days=embargo_days))
        te = (dates >= te_start) & (dates < te_end)
        if te.sum() == 0:
            continue
        folds.append((tr.values, te.values, te_start.date(), te_end.date()))
    if not folds:
        sys.exit("fold が作れません: データ期間に対して min_train_months / test_months が大きすぎます")
    return folds


def holdout_mask(dates: pd.Series, holdout_months: int) -> np.ndarray:
    end = dates.max() + pd.Timedelta(days=1)
    return (dates >= end - pd.DateOffset(months=holdout_months)).values


# ---------------------------------------------------------------- model
def make_model(cfg: dict):
    params = cfg.get("model", {}).get("params", {})
    try:
        import lightgbm as lgb
        base = dict(n_estimators=400, learning_rate=0.03, num_leaves=31,
                    min_child_samples=50, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
        base.update(params)
        return lgb.LGBMClassifier(**base)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)


def fit_predict(cfg: dict, X_tr, y_tr, X_te, off_tr=None, off_te=None):
    """学習して X_te のスコアを返す。model.market_offset=true なら市場の log 確率を初期値 (init_score) にして
    「市場とのズレ」だけを学習する (市場補正型)。返り値はレース内正規化前の確率 or exp(スコア)。"""
    m = make_model(cfg)
    use_off = cfg.get("model", {}).get("market_offset") and off_tr is not None
    if use_off and m.__class__.__name__.startswith("LGBM"):
        m.fit(X_tr, y_tr, init_score=off_tr)
        return np.exp(m.predict(X_te, raw_score=True) + off_te), m
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1], m


def predict_with(cfg: dict, m, X, off=None):
    if cfg.get("model", {}).get("market_offset") and off is not None and m.__class__.__name__.startswith("LGBM"):
        return np.exp(m.predict(X, raw_score=True) + off)
    return m.predict_proba(X)[:, 1]


def market_offset(cfg: dict, df: pd.DataFrame) -> np.ndarray:
    d = cfg["data"]
    return np.log(market_prob(df[d["win_odds"]], df[d["race_id"]]).clip(lower=1e-5).fillna(1e-5)).values


# ---------------------------------------------------------------- statistics
def race_bootstrap_roi(stake: np.ndarray, ret: np.ndarray, n: int = 1000,
                       seed: int = 0, chunk: int = 100):
    """レース単位でリサンプリングした回収率の 95% 区間。(roi, lo, hi)"""
    s = np.asarray(stake, float)
    r = np.asarray(ret, float)
    m = len(s)
    if m == 0 or s.sum() == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, n, chunk):
        idx = rng.integers(0, m, (min(chunk, n - i), m))
        S = s[idx].sum(1)
        R = r[idx].sum(1)
        out.append(np.where(S > 0, R / np.where(S > 0, S, 1), np.nan))
    roi = np.concatenate(out)
    return (float(r.sum() / s.sum()), float(np.nanpercentile(roi, 2.5)),
            float(np.nanpercentile(roi, 97.5)))


def drawdown_stats(stake: np.ndarray, ret: np.ndarray):
    pnl = np.cumsum(np.asarray(ret, float) - np.asarray(stake, float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], pnl]))[1:]
    max_dd = float((peak - pnl).max()) if len(pnl) else 0.0
    streak = best = 0
    for s, r in zip(stake, ret):
        if s > 0 and r == 0:
            streak += 1
            best = max(best, streak)
        elif s > 0:
            streak = 0
    return max_dd, best


def fmt_pct(x: float) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def write_md(path: pathlib.Path, lines: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def df_to_md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v) if np.isfinite(v) else "nan")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
