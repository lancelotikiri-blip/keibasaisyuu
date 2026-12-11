# -*- coding: utf-8 -*-
"""幾何学マップ: 過去10年の『同じレース』10レースの好走位置(1着・2着・3着のゾーン)に、今日の出走馬を重ねる

  横 = 隊列位置   … 過去5走の平均位置取り(map_pos)を、そのレースの出走馬の中で 0(最も前)〜1(最も後ろ)にしたもの
  縦 = 総合スピード評価 … 直近3走の走破指数の中央値(map_csi_med)を、そのレースの中で 0(最も低い)〜1(最も高い)にしたもの
  どちらもそのレースより前の情報だけで作る(過去のレースも、その時点の値)

  使うレース:
    重賞   … 同じレース名の過去10年(10回分)
    それ以外 … 同じ競馬場・芝ダ・距離・クラスの過去10年から、マップの形が今日に最も近い10レース
  マップの形 = 出走馬の (横, 縦) を 4×4 のマスに数えたベクトル。近さはコサイン距離
  クラスタリング: 10レースと今日のレースの形を DBSCAN(コサイン距離)で分け、今日と同じグループのレースに印を付ける
  ゾーン: 10レースの1着・2着・3着の馬の位置の平均を中心に、標準偏差を半径にした楕円
"""
import re

import numpy as np
import pandas as pd

YEARS = 10
N_RACES = 10
GRID = 4
_cache = {}


def _race_key(name):
    import graded_races
    k = graded_races.canonical(name)
    if k:
        return k
    n = graded_races.norm(name)
    return re.sub(r"^(第\d+回|(19|20)\d{2})", "", n)


def prepare(ab):
    """ab: abilitymodel.add_features 後の全データ(未来レースを含む)。レースごとの正規化した位置と形のベクトル"""
    key = id(ab)
    if key in _cache:
        return _cache[key]
    d = ab[["race_id", "date", "race_name", "venue", "surface", "distance", "class_rank", "um", "name", "finish_rank", "map_pos", "map_csi_med"]].copy()
    d["race_id"] = d["race_id"].astype(str)
    ok = d["map_pos"].notna() & d["map_csi_med"].notna()
    g = d[ok].groupby("race_id")
    for src, dst in (("map_pos", "gx"), ("map_csi_med", "gy")):
        lo, hi = g[src].transform("min"), g[src].transform("max")
        d.loc[ok, dst] = ((d.loc[ok, src] - lo) / (hi - lo).where(hi - lo > 1e-9)).fillna(0.5)
    d["n_ok"] = d["race_id"].map(d[ok].groupby("race_id").size()).fillna(0).astype(int)
    v = d[ok & (d["n_ok"] >= 4)]
    cell = (np.minimum((v["gx"] * GRID).astype(int), GRID - 1) * GRID + np.minimum((v["gy"] * GRID).astype(int), GRID - 1))
    H = pd.crosstab(v["race_id"], cell).reindex(columns=range(GRID * GRID), fill_value=0).astype(float)
    H = H.div(np.linalg.norm(H.values, axis=1), axis=0)
    races = d.groupby("race_id").agg(date=("date", "first"), race_name=("race_name", "first"), venue=("venue", "first"), surface=("surface", "first"),
                                     distance=("distance", "first"), class_rank=("class_rank", "first"), done=("finish_rank", lambda s: s.notna().any()))
    races["key"] = races["race_name"].map(_race_key)
    out = {"d": d, "H": H, "races": races}
    _cache.clear()
    _cache[key] = out
    return out


def _dbscan_labels(V, eps=0.3):
    """V: 正規化済みの形ベクトル(行)。コサイン距離の DBSCAN(min_samples=2)"""
    try:
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=eps, min_samples=2, metric="cosine").fit_predict(V)
    except Exception:
        return np.full(len(V), -1)


def _zone_of(x, y, zones):
    best = None
    for k, z in zones.items():
        r = ((x - z[0]) / z[2]) ** 2 + ((y - z[1]) / z[3]) ** 2
        if r <= 1 and (best is None or r < best[1]):
            best = (k, r)
    return int(best[0]) if best else 0


def _style(x, y):
    return ("先行寄り" if x < 0.5 else "後方寄り") + "-" + ("高評価" if y >= 0.5 else "低評価")


def race_geo(ab, rid):
    import graded_races
    P = prepare(ab)
    d, H, R = P["d"], P["H"], P["races"]
    rid = str(rid)
    if rid not in R.index:
        return None
    me = R.loc[rid]
    t0 = pd.Timestamp(me["date"])
    past = R[(R["date"] < t0) & (R["date"] >= t0 - pd.DateOffset(years=YEARS, months=6)) & R["done"] & R.index.isin(H.index)]
    grade = graded_races.lookup(me["race_name"])
    mode = "same_race"
    cand = past[(past["key"] == me["key"]) & (past["surface"] == me["surface"])] if grade else past.iloc[0:0]
    if len(cand) < 5:                                      # 重賞でない・同じ名前が少ない → 同じコース・クラスで形が近いもの
        mode = "same_course"
        cand = past[(past["venue"] == me["venue"]) & (past["surface"] == me["surface"]) & (past["distance"] == me["distance"])]
        same_cls = cand[cand["class_rank"] == me["class_rank"]]
        if len(same_cls) >= N_RACES:
            cand = same_cls
    if cand.empty:
        return None
    today = d[d["race_id"] == rid].sort_values("um")
    have = today["gx"].notna()
    vme = H.loc[rid].values if rid in H.index else None
    sims = H.loc[cand.index].values @ vme if vme is not None else np.zeros(len(cand))
    cand = cand.assign(sim=sims)
    cand = cand.sort_values("date", ascending=False).head(N_RACES) if mode == "same_race" else cand.sort_values("sim", ascending=False).head(N_RACES)
    lab = _dbscan_labels(np.vstack([H.loc[cand.index].values] + ([vme] if vme is not None else [])))
    grp = lab[-1] if vme is not None else -1
    rows = d[d["race_id"].isin(cand.index) & d["gx"].notna()]
    pts = [[round(float(x), 3), round(float(y), 3), int(f) if pd.notna(f) and f <= 3 else 0] for x, y, f in zip(rows["gx"], rows["gy"], rows["finish_rank"])]
    zones = {}
    for k in (1, 2, 3):
        z = rows[rows["finish_rank"] == k]
        if len(z):
            zones[k] = [round(float(z["gx"].mean()), 3), round(float(z["gy"].mean()), 3),
                        round(max(0.06, float(z["gx"].std(ddof=0)) if len(z) > 1 else 0.06), 3),
                        round(max(0.06, float(z["gy"].std(ddof=0)) if len(z) > 1 else 0.06), 3)]
    pat = {}
    for r_, g in rows[rows["finish_rank"] <= 3].groupby("race_id"):
        g = g.sort_values("finish_rank")
        if list(g["finish_rank"].astype(int))[:3] == [1, 2, 3]:
            p = " → ".join(_style(x, y) for x, y in zip(g["gx"], g["gy"]))
            pat[p] = pat.get(p, 0) + 1
    tl = []
    for x in today.itertuples():
        if pd.isna(x.gx):
            continue
        tl.append({"um": int(x.um), "name": x.name, "x": round(float(x.gx), 3), "y": round(float(x.gy), 3), "zone": _zone_of(x.gx, x.gy, zones)})
    win = d[d["race_id"].isin(cand.index) & (d["finish_rank"] == 1)].set_index("race_id")
    races = [{"date": str(pd.Timestamp(r.date).date()), "name": r.race_name, "sim": round(float(r.sim), 3),
              "same_group": bool(grp != -1 and lab[i] == grp), "winner": str(win.loc[i_, "name"]) if i_ in win.index and isinstance(win.loc[i_, "name"], str) else ""}
             for i, (i_, r) in enumerate(cand.iterrows())]
    cls_ja = {1: "未勝利・新馬", 2: "1勝クラス", 3: "2勝クラス", 4: "3勝クラス", 5: "オープン"}
    label = (f"{me['race_name']} の過去{YEARS}年" if mode == "same_race" else
             f"{me['venue']}{me['surface']}{int(me['distance'])}m" + (f"・{cls_ja.get(int(me['class_rank']), '')}" if (cand['class_rank'] == me['class_rank']).all() and pd.notna(me['class_rank']) else "")
             + f" の過去{YEARS}年から、形が近い{len(cand)}レース")
    return {"mode": mode, "label": label, "n_races": len(cand), "races": races, "pts": pts, "zones": {str(k): v for k, v in zones.items()},
            "today": tl, "nodata": [int(u) for u in today.loc[~have, "um"]], "patterns": sorted([{"p": k, "n": v} for k, v in pat.items()], key=lambda t: -t["n"])[:3],
            "group_n": int(sum(r["same_group"] for r in races))}
