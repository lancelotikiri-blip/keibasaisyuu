# -*- coding: utf-8 -*-
"""重賞だけの成績を、格・芝ダート・距離・競馬場ごとに検証して ledger/graded_eval.json に保存する(サイトの『モデル・検証』で図にする)

各年 Y は「Y 年より前のデータだけで学習した印のモデル(abilitymodel.train_on そのもの)」で、Y 年の重賞(graded_races.py の一覧)を予想する。
比べるもの: 市場(単勝オッズ) / スタッキング(印の勝率) / LightGBM / 展開マップ / 能力指数(どれもオッズを使わない)
指標: ◎(勝率1位)の勝率・3着内率・単勝回収率(確定オッズ×100)と、勝ち馬の対数損失(小さいほど良い)

年ごとの予想は models/graded_eval/pred_YYYY.pkl に保存し、次からは今年の分だけ作り直す(--all で全部)
  python graded_eval.py [--all]
"""
import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
FIRST_YEAR = 2021
MODELS = ["market", "stacking_ridge", "lightgbm", "mapmodel", "ability"]
LABELS = {"market": "市場(オッズ)", "stacking_ridge": "スタッキング(印)", "lightgbm": "LightGBM", "mapmodel": "展開マップ", "ability": "能力指数"}
DBANDS = [(0, 1400, "短距離(〜1400m)"), (1401, 1800, "マイル(1500〜1800m)"), (1801, 2200, "中距離(1900〜2200m)"), (2201, 9999, "長距離(2300m〜)")]
AXES = [("all", "全体"), ("grade", "格"), ("surface", "芝・ダート"), ("dband", "距離"), ("sd", "芝ダ×距離"), ("venue", "競馬場"), ("year", "年")]
ORDER = {"grade": ["G1", "G2", "G3"], "surface": ["芝", "ダート"], "dband": [b[2] for b in DBANDS],
         "venue": ["東京", "中山", "京都", "阪神", "中京", "新潟", "福島", "小倉", "札幌", "函館"]}
OUT_JSON = config.LEDGER_DIR / "graded_eval.json"


def cache_dir():
    p = config.OUTPUT_DIR / "graded_eval"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _dband(x):
    for lo, hi, nm in DBANDS:
        if lo <= x <= hi:
            return nm
    return ""


def predict_years(years, d):
    import abilitymodel
    for Y in years:
        t0 = time.time()
        te = d[(d["date"].dt.year == Y) & (d["grade"] != "")].dropna(subset=["finish_rank"]).reset_index(drop=True)
        if te.empty:
            continue
        b, _ = abilitymodel.train_on(d[d["date"] < pd.Timestamp(f"{Y}-01-01")].reset_index(drop=True))
        _, _, each, bl = abilitymodel.predict_all(b, te, blends=True)
        out = te[["race_id", "date", "race_name", "grade", "venue", "surface", "distance", "um", "finish_rank", "odds"]].copy()
        out["race_id"] = out["race_id"].astype(str)
        o = out["odds"].astype(float)
        inv = (1 / o).where(o > 1)
        out["p_market"] = (inv / inv.groupby(out["race_id"]).transform("sum")).values
        for k, v in {**each, **bl}.items():
            out["p_" + k] = v
        out["year"] = Y
        out.to_pickle(cache_dir() / f"pred_{Y}.pkl")
        log.info("重賞の検証 %d年: %dレース (%.0f秒)", Y, out["race_id"].nunique(), time.time() - t0)


def race_table(h):
    """1レース1行: 各モデルの ◎ の着順・単勝払戻と、勝ち馬の対数損失"""
    rows = []
    for rid, g in h.groupby("race_id", sort=False):
        fr = g["finish_rank"].values
        if (fr == 1).sum() != 1 or g["p_market"].isna().any():
            continue                                   # 同着・オッズ欠けのレースは比べられないので除く
        f = g.iloc[0]
        r = {"race_id": rid, "year": int(f["year"]), "grade": f["grade"], "venue": f["venue"], "surface": f["surface"],
             "dband": _dband(float(f["distance"]))}
        r["sd"] = f"{r['surface']}・{r['dband']}"
        for m in MODELS:
            p = g["p_" + m].values.astype(float)
            if np.isnan(p).any():
                continue
            top = int(np.argmax(p))
            r[m + ":nll"] = -np.log(max(float(p[fr == 1][0]), 1e-6))
            r[m + ":hit"] = float(fr[top] == 1)
            r[m + ":top3"] = float(fr[top] <= 3)
            r[m + ":tan"] = float(g["odds"].values[top]) * 100 if fr[top] == 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def _summ(df):
    o = {"n": int(len(df)), "m": {}}
    for m in MODELS:
        if m + ":nll" not in df or df[m + ":nll"].isna().all():
            continue
        o["m"][m] = {"hit": round(float(df[m + ":hit"].mean() * 100), 1), "top3": round(float(df[m + ":top3"].mean() * 100), 1),
                     "tan": round(float(df[m + ":tan"].mean()), 1), "nll": round(float(df[m + ":nll"].mean()), 3)}
    return o


def build_json(R):
    axes = {}
    for key, _ in AXES:
        if key == "all":
            axes[key] = [{"seg": "全重賞", **_summ(R)}]
            continue
        segs = ORDER.get(key) or sorted(R[key].dropna().unique())
        if key == "sd":
            segs = [f"{s}・{b}" for s in ORDER["surface"] for b in ORDER["dband"]]
        axes[key] = [{"seg": str(s), **_summ(R[R[key] == s])} for s in segs if (R[key] == s).any()]
    prev = {}
    if OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    j = {"updated": datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d"), "years": sorted(int(y) for y in R["year"].unique()),
         "n_races": int(len(R)), "models": MODELS, "labels": LABELS, "axes_order": [{"key": k, "label": l} for k, l in AXES], "axes": axes}
    if prev.get("experiment"):
        j["experiment"] = prev["experiment"]           # 試した改良案の結果(手で入れたもの)はそのまま残す
    OUT_JSON.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("重賞の検証を保存: %s (%dレース)", OUT_JSON, len(R))
    return j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="過去の年も作り直す")
    a = ap.parse_args(argv)
    import abilitymodel, data_loader, graded_races, preprocess
    now = datetime.now(timezone(timedelta(hours=9))).year
    years = list(range(FIRST_YEAR, now + 1))
    todo = [y for y in years if a.all or y == now or not (cache_dir() / f"pred_{y}.pkl").exists()]
    if todo:
        d = abilitymodel.add_features(preprocess.add_features(preprocess.filter_rows(data_loader.load_data())))
        d["grade"] = d["race_name"].map(graded_races.lookup)
        predict_years(todo, d)
    fs = [cache_dir() / f"pred_{y}.pkl" for y in years if (cache_dir() / f"pred_{y}.pkl").exists()]
    if not fs:
        log.warning("重賞の検証: 予想がありません")
        return None
    return build_json(race_table(pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main()
