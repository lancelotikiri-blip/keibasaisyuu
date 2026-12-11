# -*- coding: utf-8 -*-
"""走破指数(独自スピード指数 v2)。preprocess._speed_index から使う。

時間の単位はすべて「1600mあたりの秒」(t16 = 走破タイム × 1600 ÷ 距離)。

  勝ちタイム t16 = 基準(競馬場×芝ダ×距離×回り×内外) + クラスの効果(芝ダ×クラス) + 当日の馬場差(日×競馬場×芝ダ)
  を全レースで交互に推定し、基準を 2勝クラス(class_rank=3)にそろえる。
  1kg あたりの斤量の効果は、同じ馬の連続2走の差から推定する。

  走破指数 = 基準 + 当日の馬場差 − 自分の t16 + 斤量の効果 × (斤量 − 55)        (+ほど速い。2勝クラスの勝ち馬が 0 くらい)
  当日の馬場差は2段階:
    1. その日の(同じ競馬場・芝ダの)全レースの勝ちタイムの、基準とクラスの効果からのずれ
    2. 出走馬の『過去3走の指数の平均』から予想したタイムと実際のタイムのずれ(中央値)で推定し直す(頭数が多いほど 2 を重く)
  2 によって、遅いペースの日やメンバーが弱い日を『馬場が遅い』と間違えにくくなる。

基準・クラスの効果・斤量の効果は ledger/speed_params.json に保存し、毎週の学習し直し(daily_job.py retrain)の前に
daily_job.py speedfit で推定し直す。ファイルが無いときは、その場で推定して使う。

検証(2023〜2026年、年ごとにその年より前で推定): 予想モデルの走破指数の特徴量を入れ替えると、オッズなしのモデルの対数損失が
年 0.008〜0.021 改善、オッズありのモデルは市場との差が +0.0027 → +0.0042。
"""
import json
import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
PARAMS_PATH = config.LEDGER_DIR / "speed_params.json"
REF_CLASS = 3            # 2勝クラス
DAY1_SHRINK = 1.0        # 当日の馬場差(勝ちタイムから)の縮約: 合計 / (レース数 + 1)
DAY2_SHRINK = 15.0       # 出走馬から推定し直すときの縮約: n / (n + 15)
CLIP = (-6.0, 4.0)


def _s(x):
    return x.astype("object").where(x.notna(), "NA").astype(str)


def _prep(d):
    """d: 1行1頭(date, venue, race_no, um, horse_key, surface, distance, course_dir, course_ring, class_rank, time_sec, finish_rank, wt_carried)"""
    x = pd.DataFrame(index=d.index)
    x["race_id"] = d["race_id"].astype(str)
    x["date"] = pd.to_datetime(d["date"])
    x["horse_key"] = d["horse_key"]
    x["surface"] = _s(d["surface"])
    dist = pd.to_numeric(d["distance"], errors="coerce")
    t = pd.to_numeric(d["time_sec"], errors="coerce")
    x["t16"] = (t * 1600.0 / dist).where((t > 0) & d["finish_rank"].notna())
    x["k"] = _s(d["venue"]) + "|" + x["surface"] + "|" + dist.astype("Int64").astype(str) + "|" + _s(d["course_dir"]) + "|" + _s(d["course_ring"])
    x["sdk"] = x["surface"] + "|" + dist.astype("Int64").astype(str)
    x["cls"] = x["surface"] + "|" + pd.to_numeric(d["class_rank"], errors="coerce").fillna(-1).astype(int).astype(str)
    x["day"] = x["date"].dt.strftime("%Y%m%d") + "|" + _s(d["venue"]) + "|" + x["surface"]
    x["kg"] = pd.to_numeric(d["wt_carried"], errors="coerce") if "wt_carried" in d else np.nan
    x["class_rank"] = pd.to_numeric(d["class_rank"], errors="coerce")
    x["flat"] = x["surface"].isin(["芝", "ダート"])
    return x


def _races(x):
    R = x[x["flat"]].groupby("race_id", sort=False).agg(date=("date", "first"), k=("k", "first"), sdk=("sdk", "first"), cls=("cls", "first"),
                                                        day=("day", "first"), wt=("t16", "min")).reset_index()
    R = R[R["wt"].notna()]
    return R[(R["wt"] - R.groupby("k")["wt"].transform("median")).abs() < 4]       # 明らかなタイムの誤りを外す


def _base_of(R_or_x, p):
    b = R_or_x["k"].map(p["base"])
    return b.fillna(R_or_x["sdk"].map(p["base_sd"]))


def _day1(R, p):
    r = R["wt"] - _base_of(R, p) - R["cls"].map(p["cls"]).fillna(0.0)
    g = r.groupby(R["day"])
    return g.sum() / (g.count() + DAY1_SHRINK)


def fit(d, n_iter=15):
    """全レース(タイムのあるもの)から基準・クラスの効果・斤量の効果を推定して dict で返す"""
    x = _prep(d)
    R = _races(x)
    base = R.groupby("k")["wt"].mean()
    cls = pd.Series(0.0, index=R["cls"].unique())
    for _ in range(n_iter):
        r = R["wt"] - R["k"].map(base) - R["cls"].map(cls)
        g = r.groupby(R["day"]); day = g.sum() / (g.count() + DAY1_SHRINK)
        base = (R["wt"] - R["cls"].map(cls) - R["day"].map(day)).groupby(R["k"]).mean()
        c = (R["wt"] - R["k"].map(base) - R["day"].map(day)).groupby(R["cls"]).mean()
        for s in ("芝", "ダート"):
            c[c.index.str.startswith(s + "|")] -= c.get(f"{s}|{REF_CLASS}", 0.0)
        cls = c
    bsd = base.groupby(base.index.str.split("|").str[1] + "|" + base.index.str.split("|").str[2]).median()
    p = {"base": base.to_dict(), "base_sd": bsd.to_dict(), "cls": cls.to_dict(), "w_kg": 0.0}
    # 斤量: 同じ馬の連続2走で Δ(指数) = a + w × Δ斤量 + c × Δクラス
    day1 = _day1(R, p)
    x = x.sort_values(["date"], kind="stable")
    raw = _base_of(x, p) + x["day"].map(day1).fillna(0.0) - x["t16"]
    h = x.groupby("horse_key", sort=False)
    dr = raw - raw.groupby(x["horse_key"]).shift(1); dk = x["kg"] - h["kg"].shift(1); dc = x["class_rank"] - h["class_rank"].shift(1)
    m = dr.notna() & dk.notna() & dc.notna() & (dk.abs() <= 6) & (dr.abs() < 4)
    if m.sum() > 1000:
        coef = np.linalg.lstsq(np.c_[np.ones(m.sum()), dk[m], dc[m]], dr[m], rcond=None)[0]
        p["w_kg"] = float(max(-coef[1], 0.0))
    p["fitted_until"] = str(x["date"].max().date())
    p["n_races"] = int(len(R))
    return p


def save(p):
    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(p, ensure_ascii=False, indent=0), encoding="utf-8")


def load():
    if PARAMS_PATH.exists():
        return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    return None


def compute(d, p=None):
    """d の各行の走破指数(Series、d と同じ index)。タイムが無い行(未来のレースなど)や障害は NaN"""
    if p is None:
        p = load()
        if p is None:
            log.warning("ledger/speed_params.json が無いので、走破指数の基準をその場で推定します(daily_job.py speedfit で保存できます)")
            p = fit(d)
    x = _prep(d)
    order = x.sort_values("date", kind="stable").index
    x = x.loc[order]
    R = _races(x)
    day1 = _day1(R, p)
    base = _base_of(x, p)
    wadj = p["w_kg"] * (x["kg"] - 55).fillna(0.0)
    d1 = x["day"].map(day1).fillna(0.0)
    v1 = (base + d1 - x["t16"] + wadj).clip(*CLIP)
    # 2段階目: 出走馬の過去3走の v1 の平均から、当日の馬場差を推定し直す
    h = v1.groupby(x["horse_key"], sort=False)
    with np.errstate(all="ignore"):
        prior = pd.Series(np.nanmean(np.vstack([h.shift(i).values for i in (1, 2, 3)]), axis=0), index=x.index)
    e = x["t16"] - base - wadj + prior
    ge = e.groupby(x["day"]); med = ge.median(); n = ge.count()
    day2 = (n / (n + DAY2_SHRINK)) * med + (DAY2_SHRINK / (n + DAY2_SHRINK)) * day1.reindex(med.index).fillna(0.0)
    d2 = x["day"].map(day2).fillna(d1)
    v2 = (base + d2 - x["t16"] + wadj).clip(*CLIP)
    v2[~x["flat"]] = np.nan
    return v2.reindex(d.index)


def refit_and_save():
    """daily_job.py speedfit から: 全データで推定し直して保存"""
    import data_loader
    import preprocess
    d = preprocess.filter_rows(data_loader.load_data())
    p = fit(d)
    save(p)
    c = {k: round(v, 2) for k, v in sorted(p["cls"].items()) if not k.endswith("|-1")}
    print(f"走破指数の基準を保存: {p['n_races']:,}レース(〜{p['fitted_until']})、斤量1kg = {p['w_kg']:.3f}秒/1600m、クラスの効果 {c}")
    return p
