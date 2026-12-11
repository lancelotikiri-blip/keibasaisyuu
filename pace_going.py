"""馬場を加味した展開予想(展開マップ用)。

先行したい馬の数だけでペースを決めず、次の3つを足し合わせて予想する:
  1. コースの平均(競馬場・芝ダ・距離・内外回り)
  2. 馬場(良/稍重/重/不良)による差  … 同じ出走馬で馬場だけを良に変えたときとの差
  3. 出走馬の構成による差  … 逃げたい馬の数と強さ、騎手の逃げ率、枠、まくる馬、距離短縮の先行馬など
予想するもの:
  pace_diff  前半3F − 後半3F(マイナス = 前半が速い = ハイペース)
  first_3f / last_3f  前半3F・後半3F
  top3_pos   1〜3着の馬の4コーナーの位置(0 = 先頭 … 1 = 最後方)。小さいほど前に行った馬が残る
学習は毎週の retrain(models/pace_going.pkl)。予想は predict_future から。
"""
import logging
import pickle

import numpy as np
import pandas as pd

import config
import pace_model as pm

log = logging.getLogger("keiba")
PATH = config.BASE_DIR / "models" / "pace_going.pkl"
GOING = {"良": 0, "稍重": 1, "重": 2, "不良": 3}
TARGETS = ["pace_diff", "first_3f", "last_3f", "top3_pos"]
CODES = [("course_code", "course"), ("venue_code", "venue"), ("surf_code", "surface"), ("ring_code", "ring"),
         ("dir_code", "course_dir")]


def exists():
    return PATH.exists()


def _top3_pos(d):
    d = d[d["surface"].isin(["芝", "ダート"])]
    fs1 = (d["field_size"] - 1).clip(lower=1)
    p4 = (d["pos_last_corner"] - 1) / fs1
    return p4[d["finish_rank"] <= 3].groupby(d["race_id"].astype(str)).mean().rename("top3_pos")


def _codes(r, maps):
    r = r.copy()
    for c, s in CODES:
        r[c] = r[s].fillna("-").astype(str).map(maps[c]).fillna(-1).astype(int)
    r["going_code"] = r["going"].map(GOING).astype(float)
    return r


def _table(d, rids=None, h=None):
    if h is None:
        h = pm.horse_rows(d)
    r = pm.race_table(d, h=h, rids=rids)
    r["race_id"] = r["race_id"].astype(str)
    return r


def train(d):
    """d: 過去の全データ(add_features 済み)"""
    log.info("展開予想(馬場あり)の学習: レース表を作成中")
    r = _table(d)
    r = r.merge(_top3_pos(d), left_on="race_id", right_index=True, how="left")
    r = r[r["going"].isin(GOING.keys())].copy()
    maps = {c: {v: i for i, v in enumerate(sorted(r[s].fillna("-").astype(str).unique()))} for c, s in CODES}
    r = _codes(r, maps)
    COND, COMP = pm.COND, pm.COMP
    models = {}
    for t in TARGETS:
        models[t] = {"B": pm.fit(r, COND, t, rounds=500), "C": pm.fit(r, COND + COMP, t, rounds=500)}
    recent = r[r["date"] >= r["date"].max() - pd.DateOffset(years=5)]
    course = recent.groupby("course").agg(n=("pace_diff", "count"), pace=("pace_diff", "mean"), f3=("first_3f", "mean"),
                                           l3=("last_3f", "mean"), top3=("top3_pos", "mean"))
    # 馬場ごとの実績(競馬場×芝ダ×馬場。前に行った馬がどれだけ残るか)
    vg = recent.groupby(["venue", "surface", "going"]).agg(n=("top3_pos", "count"), top3=("top3_pos", "mean"),
                                                           pace=("pace_diff", "mean")).reset_index()
    # ラベル用: 予想(コース平均との差)の分布
    q = {}
    for t, col in (("pace_diff", "pace"), ("top3_pos", "top3")):
        p = models[t]["C"].predict(recent[COND + COMP]) - recent["course"].map(course[col]).values
        q[t] = {s: np.nanquantile(p[(recent["surface"] == s).values], [.2, .4, .6, .8]).tolist() for s in ("芝", "ダート")}
    b = {"models": models, "maps": maps, "course": course, "vg": vg, "q": q, "n": len(r),
         "trained": str(pd.Timestamp.now().date()), "last_date": str(r["date"].max().date())}
    PATH.parent.mkdir(exist_ok=True)
    with open(PATH, "wb") as f:
        pickle.dump(b, f)
    log.info("展開予想(馬場あり)を保存: %d レース", len(r))
    return b


def load():
    with open(PATH, "rb") as f:
        return pickle.load(f)


def _label(v, qs, names):
    for x, n in zip(qs, names):
        if v < x:
            return n
    return names[-1]


PACE_NAMES = ["ハイ", "やや速い", "平均", "やや遅い", "スロー"]
POS_NAMES = ["前が残る", "やや前有利", "平均", "やや差し有利", "差し・追い込み有利"]


def predict(b, allr, rids):
    """allr: 未来レースを含む全データ(add_features 済み)。rids: 予想するレース → {race_id: dict}"""
    rids = [str(x) for x in rids]
    allr = allr[allr["surface"].isin(["芝", "ダート"])].copy()
    for c in ("course_ring", "course_dir", "going"):          # add_features 後は欠けた値が "NA" になっている(学習時は欠損)
        if c in allr:
            allr[c] = allr[c].where(allr[c].astype(str) != "NA")
    allr["distance"] = pd.to_numeric(allr["distance"], errors="coerce").round().astype("Int64")
    keys = set(allr.loc[allr["race_id"].astype(str).isin(rids), "horse_key"])
    jk = set(allr.loc[allr["race_id"].astype(str).isin(rids), "jockey"])
    sub = allr[allr["horse_key"].isin(keys) | allr["jockey"].isin(jk) | allr["race_id"].astype(str).isin(rids)]
    r = _table(sub, rids=rids)
    if r.empty:
        return {}
    r = _codes(r, b["maps"])
    COND, COMP = pm.COND, pm.COMP
    hr = pm.horse_rows(sub)
    hr = hr[hr["race_id"].astype(str).isin(rids)]
    out = {}
    for i, row in r.iterrows():
        rid = row["race_id"]
        X = r.loc[[i]]
        c_mean = b["course"].loc[row["course"]] if row["course"] in b["course"].index else None
        surf = row["surface"]
        res = {"going": row["going"] if row["going"] in GOING else None, "course_n": int(c_mean["n"]) if c_mean is not None else 0}
        for t in TARGETS:
            C = float(b["models"][t]["C"].predict(X[COND + COMP])[0])
            B = float(b["models"][t]["B"].predict(X[COND])[0])
            X0 = X.copy()
            X0["going_code"] = 0.0
            C0 = float(b["models"][t]["C"].predict(X0[COND + COMP])[0])
            res[t] = {"pred": round(C, 2), "going_eff": round(C - C0, 2) if res["going"] else None, "comp_eff": round(C - B, 2)}
        base_p = float(c_mean["pace"]) if c_mean is not None else np.nan
        base_t = float(c_mean["top3"]) if c_mean is not None else np.nan
        res["pace_diff"]["course"] = None if np.isnan(base_p) else round(base_p, 2)
        res["top3_pos"]["course"] = None if np.isnan(base_t) else round(base_t, 3)
        for t, base in (("pace_diff", base_p), ("top3_pos", base_t)):
            if not np.isnan(base):                  # 足し算が合うように: クラス・頭数・時期など(馬場と構成以外の条件)
                res[t]["other"] = round(res[t]["pred"] - base - (res[t]["going_eff"] or 0) - res[t]["comp_eff"], 2 if t == "pace_diff" else 3)
        if not np.isnan(base_p) and surf in b["q"]["pace_diff"]:
            res["label"] = _label(res["pace_diff"]["pred"] - base_p, b["q"]["pace_diff"][surf], PACE_NAMES)
            res["pos_label"] = _label(res["top3_pos"]["pred"] - base_t, b["q"]["top3_pos"][surf], POS_NAMES)
        # 馬場ごとの実績(同じ競馬場・芝ダ)
        vg = b["vg"]
        vv = vg[(vg["venue"] == row["venue"]) & (vg["surface"] == surf)]
        res["going_hist"] = [{"going": g_, "n": int(q.n), "top3": round(float(q.top3), 3), "pace": round(float(q.pace), 2)}
                             for g_ in GOING for q in vv[vv["going"] == g_].itertuples()]
        # 逃げ・先行争い
        g = hr[hr["race_id"].astype(str) == rid]
        lm = 0.1
        lead = g["h_lead"].fillna(lm).values
        front = g["h_front"].values
        jkl = g["jk_lead"].fillna(lm).values
        ums = g["um"].astype(int).values
        cand = [{"um": int(u), "lead": round(float(l), 2), "front": None if pd.isna(f) else round(float(f), 2), "jk": round(float(j), 2)}
                for u, l, f, j in zip(ums, lead, front, jkl) if l >= .15 or (pd.notna(f) and f < .2)]
        res["leaders"] = sorted(cand, key=lambda c: -c["lead"])[:6]
        res["n_lead30"] = int((lead >= .30).sum())
        res["n_front"] = int(np.nansum(front < .25))
        res["text"] = _text(res, row)
        out[rid] = res
    return out


def _sec(v):
    return f"{'+' if v > 0 else '−' if v < 0 else '±'}{abs(v):.1f}秒"


def _text(res, row):
    surf, dist = row["surface"], int(row["distance"])
    g = res["going"]
    p = res["pace_diff"]
    s = [f"{surf}{dist}m・馬場{g or '不明'}。"]
    if p.get("course") is not None:
        s.append(f"このコースのふだんの前半3F−後半3Fは{p['course']:+.1f}秒(マイナス = 前半が速い)。")
    if g == "良":
        pass
    elif g and p["going_eff"] is not None:
        if abs(p["going_eff"]) < 0.1:
            s.append(f"{g}でもペースへの影響はほぼなし(良と比べて)。")
        else:
            s.append(f"{g}のため良より前半が{'速く' if p['going_eff'] < 0 else '遅く'}なりやすい({_sec(p['going_eff'])})。")
    if p.get("other") is not None and abs(p["other"]) >= 0.2:
        s.append(f"クラス・頭数・時期などの条件から前半が{'速く' if p['other'] < 0 else '遅く'}なりやすい({_sec(p['other'])})。")
    ld = [c for c in res["leaders"] if c["lead"] >= .3]
    if ld:
        s.append(f"逃げたい馬{len(ld)}頭(" + "・".join(f"{c['um']}番 逃げ率{c['lead'] * 100:.0f}%" for c in ld[:3]) + ")、")
    else:
        s.append("はっきりした逃げ馬はおらず、")
    ce = p["comp_eff"]
    s.append("出走馬の構成からは" + ("ペースへの影響は小さい。" if abs(ce) < 0.15 else f"前半が{'速く' if ce < 0 else '遅く'}なりそう({_sec(ce)})。"))
    if res.get("label"):
        s.append(f"予想: 前半3F {res['first_3f']['pred']:.1f}・後半3F {res['last_3f']['pred']:.1f}(差 {p['pred']:+.1f}秒) = {res['label']}。")
        t = res["top3_pos"]
        s.append(f"上位に来る馬の4角の位置は{res['pos_label']}の見込み(予想 {t['pred']:.2f}、このコースの平均 {t['course']:.2f}。0 = 先頭・1 = 最後方)。")
    gh = {q["going"]: q for q in res.get("going_hist", [])}
    if g in gh and "良" in gh and g != "良" and gh[g]["n"] >= 20:
        a, b_ = gh[g]["top3"], gh["良"]["top3"]
        s.append(f"この競馬場の{surf}で{g}だった{gh[g]['n']}レースでは、上位の馬の4角の位置が{a:.2f}(良は{b_:.2f})で、"
                 + ("前が残りやすい。" if a < b_ - .02 else "差しが届きやすい。" if a > b_ + .02 else "良とほぼ同じ。"))
    return "".join(s)


def main(argv=None):
    import sys
    import time
    import data_loader
    import preprocess
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    t0 = time.time()
    d = preprocess.filter_rows(data_loader.load_data())
    d["date"] = pd.to_datetime(d["date"])
    train(d)
    log.info("展開予想(馬場あり)の学習 %.0f秒", time.time() - t0)


if __name__ == "__main__":
    main()
