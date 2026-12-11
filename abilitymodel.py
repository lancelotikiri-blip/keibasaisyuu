# -*- coding: utf-8 -*-
"""オッズなしの能力モデル(オッズ・人気を一切使わない勝率・3着内率)。印(marks.py)の予想順位に使う

  ・特徴量: 通常の特徴量からオッズ・人気を除き、血統を除く(血統の収録が最近の馬に偏り、古い年では未来情報になるため)
            + 前走の不利(trouble.py)+ 展開マップの指数(mapfeat.py、USE_MAP=True のとき)
  ・学習: 勝ちは3つのモデル(全特徴量の LightGBM・展開マップの指数だけの LightGBM・能力指数)をそれぞれ作り、4種類のアンサンブル(単純平均・重み付け平均・スタッキング(Ridge)・ブレンディング)を作る。3着内は LightGBM。
          日付順に 70%で学習・15%で早期終了・15%でレース内 softmax の温度とブレンドの重みを校正し、全期間で作り直す
  ・印: 3つのモデルの勝率で3位以内に入れたモデルの数(票)が多い順に ◎○▲△☆×(marks.py)
  ・検証(experiments/nomarket.py ほか): 2024〜2026年、各年はその前の年までで学習

  python abilitymodel.py            # 学習して models/ability/ に保存(daily_job.py retrain からも呼ばれる)
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
import data_loader
import preprocess
import trouble
import winmodel

log = logging.getLogger("keiba")
OUT_NAME = "ability"
MARKET = ["odds", "log_odds", "popularity", "pop_rel", "mkt_prob"]
USE_MAP = False


def out_dir():
    return config.OUTPUT_DIR / OUT_NAME


def exists():
    return (out_dir() / "model.joblib").exists()


def load():
    return joblib.load(out_dir() / "model.joblib")


def add_features(d):
    """preprocess.add_features の後のデータに、前走の不利(と展開マップの指数)を足す。行の並びは日付順になる"""
    d = trouble.fill_agari(d, config.LEDGER_DIR / "horse_agari.csv")
    d = trouble.add_trouble(d)
    import mapfeat
    d = mapfeat.add_map(d)                  # 展開マップモデル用(LightGBM の特徴量に入れるのは USE_MAP=True のときだけ)
    return d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True)


def _feature_lists():
    nums = [c for c in config.NUMERIC_FEATURES if c not in MARKET]
    hist = [c for c in config.HISTORY_FEATURES if c not in config.PEDIGREE_FEATURES] + trouble.FEATURES
    if USE_MAP:
        import mapfeat
        hist += [c for c in mapfeat.FEATURES if c not in hist]
    return nums, hist


def make_encoder(tr):
    keep = config.NUMERIC_FEATURES, config.HISTORY_FEATURES
    config.NUMERIC_FEATURES, config.HISTORY_FEATURES = _feature_lists()
    try:
        enc = preprocess.Encoder().fit(tr)
    finally:
        config.NUMERIC_FEATURES, config.HISTORY_FEATURES = keep
    assert not set(MARKET) & set(enc.nums)
    return enc


MODELS = ("lightgbm", "mapmodel", "ability")      # 勝率を出す3つのモデル(印の票はこの3つ)
BLENDS = ("simple_average", "weighted_average", "stacking_ridge", "blending")
BLEND_MAIN = "stacking_ridge"   # 印の同票の並べ替え・サイトのメインの勝率。2024〜2026年の検証で対数損失が最も小さかった(単純平均は弱いモデルに引っぱられて悪い)
ALGO_JA = {"lightgbm": "LightGBM", "mapmodel": "展開マップ", "ability": "能力指数", "simple_average": "単純平均",
           "weighted_average": "重み付け平均", "stacking_ridge": "スタッキング(Ridge)", "blending": "ブレンディング"}
MAP_FEATS = ["map_pos", "map_pos4", "map_ag", "map_csi_med", "map_csi_min", "map_csi_max", "map_prom", "map_ag_adj",
             "map_pos_rank", "map_ag_rank", "apt_hi", "apt_sl", "lead_compete", "field_size"]
# 3つのモデル:
#   lightgbm  オッズ・人気・血統なしの全部の特徴量の LightGBM
#   mapmodel  展開マップの指数(位置取り・上がり順位・CSI・突出度・ペース適性 = mapfeat.FEATURES)と頭数だけの LightGBM
#   ability   サイトの能力指数(strategy.ability_index と同じ式)を、レース内 softmax で勝率にしたもの(温度と、指数が無い馬の値を校正)
# アンサンブル4種類(どれも勝率はレース内で合計1):
#   simple_average   3モデルの勝率の単純平均
#   weighted_average 校正期間の対数損失が最小になる重み(合計1、0.05刻み)で勝率を平均
#   stacking_ridge   校正期間で、各モデルの log(勝率) から 1着(0/1) を Ridge 回帰で学習し、その値をレース内 softmax(温度も校正)。
#                    全期間で作り直したモデルの予測に使う
#   blending         stacking_ridge と同じメタモデルを、作り直す前(前70%で学習)のモデルの予測に使う(メタモデルの学習と同じ条件)


def ability_values(x):
    """能力指数(0〜100、strategy.ability_index と同じ)を全行まとめて。実績が無い馬は NaN"""
    a = x["h_sf3"].astype(float)
    b = x["h_sf_best5"].astype(float).where(x["h_sf_best5"].notna(), a)
    raw = (0.6 * a + 0.4 * b).where(a.notna())
    g = raw.groupby(x["race_id"].astype(str).values)
    sd = g.transform("std", ddof=0).clip(lower=0.5)
    ok = g.transform("count") >= 2
    return ((50 + 12 * (raw - g.transform("mean")) / sd).clip(0, 100)).where(ok)


def _ability_prob(m, x):
    v = ability_values(x).fillna(m["fill"]).values
    return winmodel.race_softmax(m["temp"] * (v - 50) / 12, x["race_id"].astype(str).values)


def _fit_ability(cal):
    v = ability_values(cal)
    best = (np.inf, None)
    for fill in np.arange(20, 52.5, 2.5):
        s = ((v.fillna(fill)) - 50) / 12
        for t in np.arange(0.3, 3.01, 0.05):
            nll = winmodel.race_nll(winmodel.race_softmax(t * s.values, cal["race_id"].astype(str).values), cal)
            if nll < best[0]:
                best = (nll, {"temp": float(t), "fill": float(fill)})
    return best[1]


def _map_X(x):
    return x[MAP_FEATS].astype(float)


def _blend_weights(ps, cal, step=0.05):
    """ps: {名前: 校正期間の勝率}。重み(合計1、step刻み)を全通り試し、レース単位の対数損失が最小の組を返す"""
    names = list(ps)
    k = len(names)
    if k == 1:
        return {names[0]: 1.0}
    n = int(round(1 / step))
    best, bw = np.inf, None

    def rec(i, left, cur):
        nonlocal best, bw
        if i == k - 1:
            w = cur + [left]
            p = sum(wj / n * ps[nm] for wj, nm in zip(w, names))
            v = winmodel.race_nll(p, cal)
            if v < best:
                best, bw = v, w
            return
        for j in range(left + 1):
            rec(i + 1, left - j, cur + [j])
    rec(0, n, [])
    return {nm: wj / n for wj, nm in zip(bw, names)}


def _logp(ps, names):
    return np.column_stack([np.log(np.clip(ps[k], 1e-6, 1.0)) for k in names])


def _fit_ridge(ps, cal, alpha=1.0):
    """各モデルの log(勝率) → 1着 の Ridge と、そのスコアの softmax の温度"""
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import Ridge
    names = list(ps)
    Z = _logp(ps, names)
    y = (cal["finish_rank"] == 1).astype(float).values
    r = Ridge(alpha=alpha).fit(Z, y)
    s = Z @ r.coef_
    rid = cal["race_id"].values
    f = lambda lt: winmodel.race_nll(winmodel.race_softmax(np.exp(lt) * s, rid), cal)
    lt = minimize_scalar(f, bounds=(-3, 8), method="bounded").x
    return {"names": names, "coef": r.coef_.tolist(), "temp": float(np.exp(lt))}


def _apply_ridge(meta, ps, rid):
    s = _logp(ps, meta["names"]) @ np.asarray(meta["coef"])
    return winmodel.race_softmax(meta["temp"] * s, rid)


def _gbm_prob(m, X, rid):
    return winmodel.race_softmax(m["temp"] * winmodel._margin("lightgbm", m["model"], X), rid)


def train_on(d):
    """d: add_features 済み・日付順。→ (bundle, report)
    勝ち: 3モデルをそれぞれ学習(70%で学習・15%で早期終了・15%で温度とアンサンブルを校正)し、全期間で作り直す
    3着内: LightGBM 1つ"""
    tr = d[d["date"] >= pd.Timestamp("2016-01-01")].dropna(subset=["finish_rank"]).reset_index(drop=True)
    n = len(tr)
    d1, d2 = tr["date"].iloc[int(n * 0.70)], tr["date"].iloc[int(n * 0.85)]
    core, es, cal = tr[tr["date"] < d1], tr[(tr["date"] >= d1) & (tr["date"] < d2)], tr[tr["date"] >= d2]
    enc = make_encoder(tr)
    X = {k: enc.transform(v, "num") for k, v in (("core", core), ("es", es), ("cal", cal), ("all", tr))}
    XM = {k: _map_X(v) for k, v in (("core", core), ("es", es), ("cal", cal), ("all", tr))}
    yw = lambda v: (v["finish_rank"] == 1).astype(int).values
    y3 = lambda v: (v["finish_rank"] <= 3).astype(int).values
    z = lambda v: np.zeros(len(v))
    rid_cal = cal["race_id"].values
    grid = np.arange(0.5, 2.01, 0.05)
    top1 = lambda p: float(cal.assign(_p=p).loc[lambda q: q.groupby("race_id")["_p"].idxmax(), "finish_rank"].eq(1).mean())
    rep = {"cal_from": str(cal["date"].min().date()), "cal_to": str(cal["date"].max().date()), "cal_races": int(cal["race_id"].nunique()),
           "n_features": len(enc.nums), "use_map": USE_MAP, "models": {}, "blends": {}}
    fitted, core_m, pcal = {}, {}, {}
    p = winmodel.PARAMS["lightgbm"]
    for name, XX in (("lightgbm", X), ("mapmodel", XM)):
        t0 = time.time()
        m, it = winmodel._fit("lightgbm", p, XX["core"], yw(core), z(core), XX["es"], yw(es), z(es))
        sc = winmodel._margin("lightgbm", m, XX["cal"])
        nll = [winmodel.race_nll(winmodel.race_softmax(t * sc, rid_cal), cal) for t in grid]
        temp = float(grid[int(np.argmin(nll))])
        pcal[name] = winmodel.race_softmax(temp * sc, rid_cal)
        core_m[name] = {"model": m, "temp": temp}
        mf, _ = winmodel._fit("lightgbm", p, XX["all"], yw(tr), z(tr), n_iter=max(int(it * 1.1), 30))
        fitted[name] = {"model": mf, "temp": temp}
        rep["models"][name] = {"iter": int(it), "temp": temp, "win_nll": float(min(nll)), "top1_hit": top1(pcal[name]), "sec": round(time.time() - t0)}
        log.info("  %s: 反復 %d / 温度 %.2f / 校正期間の対数損失 %.4f / 1位の勝率 %.1f%% (%.0f秒)", ALGO_JA[name], it, temp, min(nll),
                 rep["models"][name]["top1_hit"] * 100, time.time() - t0)
    am = _fit_ability(cal)
    fitted["ability"] = core_m["ability"] = am
    pcal["ability"] = _ability_prob(am, cal)
    rep["models"]["ability"] = {**am, "win_nll": float(winmodel.race_nll(pcal["ability"], cal)), "top1_hit": top1(pcal["ability"])}
    log.info("  能力指数: 温度 %.2f / 指数が無い馬 %.1f / 校正期間の対数損失 %.4f / 1位の勝率 %.1f%%", am["temp"], am["fill"],
             rep["models"]["ability"]["win_nll"], rep["models"]["ability"]["top1_hit"] * 100)
    w = _blend_weights(pcal, cal)
    meta = _fit_ridge(pcal, cal)
    pb = {"simple_average": sum(pcal.values()) / len(pcal), "weighted_average": sum(w[k] * pcal[k] for k in pcal),
          "stacking_ridge": _apply_ridge(meta, pcal, rid_cal)}
    pb["blending"] = pb["stacking_ridge"]                  # 校正期間では同じ(使うベースモデルが違うだけ)
    for k, v in pb.items():
        rep["blends"][k] = {"win_nll": float(winmodel.race_nll(v, cal)), "top1_hit": top1(v)}
    rep["blend"] = {"main": BLEND_MAIN, "weights": w, "ridge": meta, **rep["blends"][BLEND_MAIN]}
    log.info("  アンサンブル(校正期間。重み付け平均とRidgeは同じ期間で決めたので少し有利): %s / 重み %s / Ridge %s",
             {ALGO_JA[k]: round(v["win_nll"], 4) for k, v in rep["blends"].items()}, w, [round(c, 3) for c in meta["coef"]])
    rep["temp"] = fitted["lightgbm"]["temp"]
    rep["win_nll_model"], rep["top1_hit_model"] = rep["blend"]["win_nll"], rep["blend"]["top1_hit"]
    m3, i3 = winmodel._fit("lightgbm", p, X["core"], y3(core), z(core), X["es"], y3(es), z(es))
    m3f, _ = winmodel._fit("lightgbm", p, X["all"], y3(tr), z(tr), n_iter=max(int(i3 * 1.1), 30))
    rep["iter_top3"] = int(i3)
    return {"encoder": enc, "win_models": fitted, "core_models": core_m, "blend_w": w, "ridge": meta, "blend_main": BLEND_MAIN,
            "model_3": m3f, "use_map": USE_MAP, "version": 3}, rep


def _each(bundle_models, x, X, rid):
    out = {}
    for k, m in bundle_models.items():
        if k == "lightgbm":
            out[k] = _gbm_prob(m, X, rid)
        elif k == "mapmodel":
            out[k] = _gbm_prob(m, _map_X(x), rid)
        elif k == "ability":
            out[k] = _ability_prob(m, x)
    return out


def predict_all(bundle, x, blends=False):
    """x: 1レース以上(add_features 済み)→ (メインのアンサンブルの勝率, 3着内率, {モデル名: 勝率})。
    blends=True なら {アンサンブル名: 勝率} も4つ目に返す。勝率はレースごとに合計1、3着内率は合計3"""
    X = bundle["encoder"].transform(x, "num")
    rid = x["race_id"].astype(str).values
    if bundle.get("version") == 3:
        each = _each(bundle["win_models"], x, X, rid)
        w = bundle["blend_w"]
        bl = {"simple_average": sum(each.values()) / len(each), "weighted_average": sum(w[k] * each[k] for k in each),
              "stacking_ridge": _apply_ridge(bundle["ridge"], each, rid),
              "blending": _apply_ridge(bundle["ridge"], _each(bundle["core_models"], x, X, rid), rid)}
        pw = bl[bundle.get("blend_main", BLEND_MAIN)]
    else:                                              # 以前の形式(LightGBM 1つ)
        pw = winmodel.race_softmax(bundle["temp"] * winmodel._margin("lightgbm", bundle["model_w"], X), rid)
        each, bl = {"lightgbm": pw}, {}
    p3 = winmodel._norm_top3(winmodel._sigmoid(winmodel._margin("lightgbm", bundle["model_3"], X)), rid)
    return (pw, p3, each, bl) if blends else (pw, p3, each)


def predict(bundle, x):
    """x: 1レース分(add_features 済み)→ (勝率, 3着内率)。勝率はメインのアンサンブル"""
    pw, p3, _ = predict_all(bundle, x)
    return pw, p3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--until", help="この日より前だけで学習(検証用)")
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    t0 = time.time()
    d = preprocess.add_features(preprocess.filter_rows(data_loader.load_data()))
    d = add_features(d)
    if a.until:
        d = d[d["date"] < pd.Timestamp(a.until)].reset_index(drop=True)
    log.info("オッズなしの能力モデルを学習: %s行", f"{len(d):,}")
    b, rep = train_on(d)
    out = Path(a.out) if a.out else out_dir()
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, out / "model.joblib")
    rep["trained_at"] = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M JST")
    rep["rows"] = int(len(d))
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("能力モデル: メインは%s / 重み %s / 校正期間の1位の勝率 %.1f%% / 保存 %s (%.0f秒)", ALGO_JA[rep["blend"]["main"]],
             {ALGO_JA[k]: v for k, v in rep["blend"]["weights"].items()}, rep["top1_hit_model"] * 100, out, time.time() - t0)
    return rep


if __name__ == "__main__":
    main()
