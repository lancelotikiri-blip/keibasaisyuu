# -*- coding: utf-8 -*-
"""オッズなしの能力モデル(オッズ・人気を一切使わない勝率・3着内率)。印(marks.py)の予想順位に使う

  ・特徴量: 通常の特徴量からオッズ・人気を除き、血統を除く(血統の収録が最近の馬に偏り、古い年では未来情報になるため)
            + 前走の不利(trouble.py)+ 展開マップの指数(mapfeat.py、USE_MAP=True のとき)
  ・学習: 勝ち / 3着内 の2つの LightGBM。日付順に 70%で学習・15%で早期終了・15%でレース内 softmax の温度を校正し、全期間で作り直す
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
    if USE_MAP:
        import mapfeat
        d = mapfeat.add_map(d)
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


def train_on(d):
    """d: add_features 済み・日付順。→ (bundle, report)"""
    tr = d[d["date"] >= pd.Timestamp("2016-01-01")].dropna(subset=["finish_rank"]).reset_index(drop=True)
    n = len(tr)
    d1, d2 = tr["date"].iloc[int(n * 0.70)], tr["date"].iloc[int(n * 0.85)]
    core, es, cal = tr[tr["date"] < d1], tr[(tr["date"] >= d1) & (tr["date"] < d2)], tr[tr["date"] >= d2]
    enc = make_encoder(tr)
    X = {k: enc.transform(v, "num") for k, v in (("core", core), ("es", es), ("cal", cal), ("all", tr))}
    yw = lambda v: (v["finish_rank"] == 1).astype(int).values
    y3 = lambda v: (v["finish_rank"] <= 3).astype(int).values
    z = lambda v: np.zeros(len(v))
    p = winmodel.PARAMS["lightgbm"]
    mw, iw = winmodel._fit("lightgbm", p, X["core"], yw(core), z(core), X["es"], yw(es), z(es))
    m3, i3 = winmodel._fit("lightgbm", p, X["core"], y3(core), z(core), X["es"], y3(es), z(es))
    sc = winmodel._margin("lightgbm", mw, X["cal"])
    grid = np.arange(0.5, 2.01, 0.05)
    nll = [winmodel.race_nll(winmodel.race_softmax(t * sc, cal["race_id"].values), cal) for t in grid]
    temp = float(grid[int(np.argmin(nll))])
    # 校正期間の成績(学習に使っていない期間。市場はオッズのある行だけで比べる)
    pw = winmodel.race_softmax(temp * sc, cal["race_id"].values)
    c = cal.assign(pw=pw)
    rep = {"cal_from": str(cal["date"].min().date()), "cal_to": str(cal["date"].max().date()), "cal_races": int(cal["race_id"].nunique()),
           "temp": temp, "iter_win": int(iw), "iter_top3": int(i3), "win_nll_model": float(min(nll)),
           "top1_hit_model": float(c.loc[c.groupby("race_id")["pw"].idxmax(), "finish_rank"].eq(1).mean()), "n_features": len(enc.nums),
           "use_map": USE_MAP}
    mwf, _ = winmodel._fit("lightgbm", p, X["all"], yw(tr), z(tr), n_iter=max(int(iw * 1.1), 30))
    m3f, _ = winmodel._fit("lightgbm", p, X["all"], y3(tr), z(tr), n_iter=max(int(i3 * 1.1), 30))
    return {"encoder": enc, "model_w": mwf, "model_3": m3f, "temp": temp, "use_map": USE_MAP}, rep


def predict(bundle, x):
    """x: 1レース分(add_features 済み)→ (勝率, 3着内率)。勝率は合計1、3着内率は合計3"""
    X = bundle["encoder"].transform(x, "num")
    rid = x["race_id"].astype(str).values
    pw = winmodel.race_softmax(bundle["temp"] * winmodel._margin("lightgbm", bundle["model_w"], X), rid)
    p3 = winmodel._norm_top3(winmodel._sigmoid(winmodel._margin("lightgbm", bundle["model_3"], X)), rid)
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
    log.info("能力モデル: 温度 %.2f / 校正期間の1着的中 %.1f%% / 保存 %s (%.0f秒)", rep["temp"], rep["top1_hit_model"] * 100, out, time.time() - t0)
    return rep


if __name__ == "__main__":
    main()
