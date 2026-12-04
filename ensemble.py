# -*- coding: utf-8 -*-
"""アンサンブル5種類: 単純平均 / 重み付け平均 / スタッキング(Ridge) / 投票(順位平均) / ブレンディング"""
import numpy as np
from sklearn.linear_model import Ridge


def _stack(preds, names):
    return np.column_stack([preds[n] for n in names])


def simple_average(test_preds):
    names = list(test_preds)
    return _stack(test_preds, names).mean(axis=1), {n: 1.0 / len(names) for n in names}


def weighted_average(valid_preds, y_valid, test_preds):
    """検証データでのR2を重みにする(負のR2は0。全部0なら均等)"""
    names = list(test_preds)
    y = np.asarray(y_valid, dtype="float64")
    sst = np.sum((y - y.mean()) ** 2)
    r2 = np.array([1 - np.sum((y - valid_preds[n]) ** 2) / sst for n in names])
    w = np.clip(r2, 0, None)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(names)) / len(names)
    return _stack(test_preds, names) @ w, dict(zip(names, w))


def stacking(oof_preds, y_oof, test_preds, alpha=1.0):
    """out-of-fold予測でRidgeを学習し、テストの予測に適用(ベースモデルは全学習データで再学習したもの)"""
    names = list(test_preds)
    meta = Ridge(alpha=alpha, random_state=0)
    meta.fit(_stack(oof_preds, names), np.asarray(y_oof, dtype="float64"))
    pred = meta.predict(_stack(test_preds, names))
    return pred, {"coef": dict(zip(names, meta.coef_.round(4))), "intercept": round(float(meta.intercept_), 4)}


def blending(holdout_preds, y_holdout, test_preds_core, alpha=1.0):
    """学習データの前80%で学習したベースモデルが後ろ20%に出した予測でRidgeを学習。
    テストには『前80%で学習したベースモデル』の予測にメタモデルを適用する"""
    names = list(test_preds_core)
    meta = Ridge(alpha=alpha, random_state=0)
    meta.fit(_stack(holdout_preds, names), np.asarray(y_holdout, dtype="float64"))
    pred = meta.predict(_stack(test_preds_core, names))
    return pred, {"coef": dict(zip(names, meta.coef_.round(4))), "intercept": round(float(meta.intercept_), 4)}


def voting(test_preds, race_ids):
    """各モデルがレース内で付けた順位を平均して予想順位を決める。
    評価(R2/RMSE/MAE)のため、単純平均した予測タイムを『投票で決まった順位の並び』に割り当て直して予測タイムとする"""
    names = list(test_preds)
    race_ids = np.asarray(race_ids)
    P = _stack(test_preds, names)
    avg_time = P.mean(axis=1)
    order = np.argsort(race_ids, kind="stable")
    rid_sorted = race_ids[order]
    bounds = np.flatnonzero(np.r_[True, rid_sorted[1:] != rid_sorted[:-1], True])
    out_time = np.empty(len(avg_time))
    mean_rank = np.empty(len(avg_time))
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        ranks = np.column_stack([_rank(P[idx, j]) for j in range(P.shape[1])]).mean(axis=1)
        mean_rank[idx] = ranks
        voted = np.lexsort((avg_time[idx], ranks))          # 平均順位が小さい順(同順位は平均タイムで)
        t_sorted = np.sort(avg_time[idx])
        tmp = np.empty(len(idx))
        tmp[voted] = t_sorted
        out_time[idx] = tmp
    return out_time, mean_rank


def _rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    return r
