# -*- coding: utf-8 -*-
"""前走の不利(着順に出ていない走り)を表す特徴量。すべて「その馬の前のレース」の値なので、予想するレースの結果は使わない

  レース内で作る値(そのレースの結果から作り、次走以降の特徴量として使う):
    agari_rank   上がり3Fのレース内順位(0=最速, 1=最遅)
    agari_gap    最速の上がりとの差(秒)
    late_vs_fin  着順率 − 上がり順位率。プラス=上がりは速いのに着順が悪い(届かず・詰まり)
    straight     4角位置率 − 着順率。プラス=直線で前に出た / マイナス=直線で下がった
    early        1角(最初のコーナー)位置率。0=先頭
    start_loss   early − その馬の過去の平均early。プラス=いつもより後ろから(出遅れ・挟まれ)
    front_z      レースの前半の速さ(先頭の「走破タイム−上がり」をコース別の過去平均で標準化。マイナス=速い流れ)
    pace_bad     front_z × (4角位置率 − 0.5)。プラス=展開不向き(速い流れで前 / 遅い流れで後ろ)
    race_level   出走馬の事前の能力(h_sf_all)の平均 = メンバーの強さ
  予想するレースの特徴量: 上の値の前走(_p1)と近3走の平均(_m3)、前走とのメンバーの強さの差(level_drop)
"""
import numpy as np
import pandas as pd

RACE_VALS = ["agari_rank", "agari_gap", "late_vs_fin", "straight", "start_loss", "pace_bad", "race_level", "front_z"]
FEATURES = ([f"{c}_p1" for c in RACE_VALS] + [f"{c}_m3" for c in ("late_vs_fin", "straight", "start_loss", "pace_bad", "agari_rank")]
            + ["level_drop", "tdiff_p1", "unlucky_p1"])


def fill_agari(d, path):
    """各馬の上がり3Fを ledger/horse_agari.csv で入れる。
    ml_dataset の agari_3f はレース全体の上がり(全馬同じ値)なので、馬ごとの値で全年を置き換える"""
    a = pd.read_csv(path, dtype={"race_id": str}, usecols=["race_id", "um", "agari"])
    d = d.copy()
    key = d["race_id"].astype(str) + "_" + d["um"].astype(int).astype(str)
    m = dict(zip(a["race_id"] + "_" + a["um"].astype(int).astype(str), a["agari"]))
    d["agari_3f"] = key.map(m).astype("float64")
    return d


def add_trouble(d):
    d = d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True)
    n = d["field_size"].astype(float).clip(lower=2)
    g = d.groupby("race_id")
    ag = d["agari_3f"].where(d["agari_3f"].between(30, 45))
    d["agari_rank"] = (g["agari_3f"].rank(method="average") - 1) / (n - 1)
    d.loc[ag.isna(), "agari_rank"] = np.nan
    d["agari_gap"] = ag - ag.groupby(d["race_id"]).transform("min")
    fin = (d["finish_rank"] - 1) / (n - 1)
    d["late_vs_fin"] = fin - d["agari_rank"]
    c4 = d["pos_pct_c4"].clip(0, 1)
    d["straight"] = c4 - fin
    d["early"] = ((d["pos_first_corner"] - 1) / (n - 1)).clip(0, 1)
    h = d.groupby("horse_key", sort=False)
    prev_early = h["early"].transform(lambda s: s.shift(1).expanding().mean())
    d["start_loss"] = d["early"] - prev_early
    # レースの前半の速さ: 先頭集団の「走破タイム − 上がり」(距離−600m の通過タイム)の最小値を、コース別の過去平均と比べる
    d["_front"] = d["time_sec"] - ag
    r = d.groupby("race_id", sort=False).agg(front=("_front", "min"), date=("date", "first"), venue=("venue", "first"),
                                             race_no=("race_no", "first"), surf=("surface", "first"), dist=("distance", "first"),
                                             going=("going", "first"))
    r = r.sort_values(["date", "venue", "race_no"])
    r["k"] = r["venue"].astype(str) + "|" + r["surf"].astype(str) + "|" + r["dist"].astype(str)
    f0 = r["front"].fillna(0.0)
    has = r["front"].notna().astype(float)
    gk = r.groupby("k", sort=False)
    cnt = gk["front"].transform(lambda s: s.notna().astype(float).cumsum()) - has
    s1 = gk["front"].transform(lambda s: s.fillna(0.0).cumsum()) - f0
    s2 = gk["front"].transform(lambda s: (s.fillna(0.0) ** 2).cumsum()) - f0 ** 2
    mu = s1 / cnt.where(cnt >= 10)
    sd = np.sqrt((s2 / cnt.where(cnt >= 10) - mu ** 2).clip(lower=1e-4))
    r["front_z"] = ((r["front"] - mu) / sd).clip(-4, 4)
    d = d.merge(r[["front_z"]], left_on="race_id", right_index=True, how="left")
    d["pace_bad"] = d["front_z"] * (c4 - 0.5)
    d["race_level"] = d.groupby("race_id")["h_sf_all"].transform("mean")
    d["_unlucky"] = ((d["agari_rank"] <= 0.2) & (fin >= 0.4)).astype(float).where(d["agari_rank"].notna())

    d = d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True)
    h = d.groupby("horse_key", sort=False)
    for c in RACE_VALS:
        d[f"{c}_p1"] = h[c].shift(1)
    for c in ("late_vs_fin", "straight", "start_loss", "pace_bad", "agari_rank"):
        arr = np.vstack([h[c].shift(k).values for k in (1, 2, 3)])
        with np.errstate(all="ignore"):
            d[f"{c}_m3"] = np.nanmean(arr, axis=0)
    d["level_drop"] = d["race_level_p1"] - d["race_level"]      # プラス=前走より弱いメンバー(今回のメンバーの事前能力は出走前に分かる)
    d["tdiff_p1"] = h["time_diff_win"].shift(1)
    d["unlucky_p1"] = h["_unlucky"].shift(1)
    return d.drop(columns=["_front", "_unlucky"])
