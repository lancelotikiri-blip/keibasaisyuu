# -*- coding: utf-8 -*-
"""予想サイトの参考欄用に、7つの指数と総合予想を ledger/index.json に書く。印・買い目・購入の判断には使わない"""
import json
import logging

import joblib
import pandas as pd

import config
from index_model import indices, model

log = logging.getLogger("keiba")
NAME = "index.json"
DAYS = 14


def load_model(d):
    """学習済みモデル。まだ無ければ、渡された過去データで学習して保存する(毎週の retrain でも作り直す)"""
    if not model.PATH.exists():
        log.info("指数モデルがまだ無いので学習します")
        model.save(d)
    return joblib.load(model.PATH)


def save(raw, rids):
    """raw: 過去データ + 予想するレースの行(preprocess.add_features の前)。rids: 予想するレース"""
    d = indices.add(raw, model.agari())
    b, path = load_model(d), config.LEDGER_DIR / NAME
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for rid in map(str, rids):
        x = d[d["race_id"].astype(str) == rid].reset_index(drop=True)
        if x.empty or x["um"].duplicated().any() or (x["um"].astype(float) < 1).any():      # 枠順が未確定
            continue
        t = model.table(b, x)
        old[rid] = {"date": str(x["date"].iloc[0].date()), "horses": [
            {"um": int(r["馬番"]), "name": str(r["馬名"]), "total": round(float(r["総合"])), "ix": [round(float(r[j])) for j in indices.INDEX.values()],
             "pw": round(float(r["1着率%"]), 1), "p3": round(float(r["3着内率%"]), 1), "hist": r["過去走"] != "なし"} for _, r in t.iterrows()]}
    if old:
        lim = str((pd.Timestamp(max(v["date"] for v in old.values())) - pd.Timedelta(days=DAYS)).date())
        old = {k: v for k, v in old.items() if v["date"] >= lim}
    path.write_text(json.dumps(old, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log.info("7つの指数を保存: %dレース", len(rids))


def read(rids):
    """サイト用: {race_id: 馬のリスト}"""
    path = config.LEDGER_DIR / NAME
    if not path.exists():
        return {}
    j = json.loads(path.read_text(encoding="utf-8"))
    return {r: j[r]["horses"] for r in rids if r in j}
