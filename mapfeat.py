# -*- coding: utf-8 -*-
"""展開マップ(mapchart.py)で使っている指数を、全レースの馬について学習用の特徴量にする。すべてそのレースより前の値

  map_pos       過去5走の通過位置の割合(最初と最終コーナーの平均、0=先頭)の平均   ← マップの「位置取り」
  map_pos4      過去5走の最終コーナーの位置の割合の平均                            ← 「4角位置取り」
  map_ag        過去5走の上がり順位の割合(0=最速)の平均                           ← 「上がり順位」(馬ごとの上がり3F)
  map_csi_med / map_csi_min / map_csi_max  直近3走の走破指数の中央値・最小・最大   ← 「CSI」
  map_prom      map_csi_med のレース内の偏差(25=平均、1標準偏差で±8)              ← 「突出度」
  map_ag_adj    能力で補正した上がり順位の割合                                     ← 「D図」
  map_pos_rank / map_ag_rank  出走馬の中での位置取り・上がりの順位(割合)
  apt_hi / apt_sl / lead_compete  ペース別の得意不得意と、逃げ争いの激しさ(pace_model.py)

abilitymodel.py の「展開マップモデル」(これらだけで勝率を出す LightGBM)に使う
"""
import numpy as np
import pandas as pd

FEATURES = ["map_pos", "map_pos4", "map_ag", "map_csi_med", "map_csi_min", "map_csi_max", "map_prom", "map_ag_adj",
            "map_pos_rank", "map_ag_rank", "apt_hi", "apt_sl", "lead_compete"]


def _lags(h, col, k):
    return np.vstack([h[col].shift(i).values for i in range(1, k + 1)])


def add_map(d):
    """d: trouble.add_trouble の後(馬ごとの上がり順位 agari_rank を持つ)"""
    d = d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True)
    d["_pa"] = d[["pos_pct_c1", "pos_pct_c4"]].astype(float).mean(axis=1)
    h = d.groupby("horse_key", sort=False)
    with np.errstate(all="ignore"):
        d["map_pos"] = np.nanmean(_lags(h, "_pa", 5), axis=0)
        d["map_pos4"] = np.nanmean(_lags(h, "pos_pct_c4", 5), axis=0)
        ag = _lags(h, "agari_rank", 5)
        n_ag = np.sum(~np.isnan(ag), axis=0)
        d["map_ag"] = np.where(n_ag >= 2, np.nanmean(ag, axis=0), np.nan)
        cs = (50 + 8 * _lags(h, "_sf", 3)).clip(0, 90)
        d["map_csi_med"] = np.nanmedian(cs, axis=0)
        d["map_csi_min"] = np.nanmin(cs, axis=0)
        d["map_csi_max"] = np.nanmax(cs, axis=0)
    g = d.groupby("race_id")
    mu, sd = g["map_csi_med"].transform("mean"), g["map_csi_med"].transform("std", ddof=0)
    z = (d["map_csi_med"] - mu) / sd.where(sd > 1e-9)
    d["map_prom"] = 25 + 8 * z
    n = d["field_size"].astype(float).clip(lower=2)
    d["map_ag_adj"] = (d["map_ag"] - 1.2 * z.fillna(0) / (n - 1)).clip(0, 1)
    d["map_pos_rank"] = g["map_pos"].rank(pct=True)
    d["map_ag_rank"] = g["map_ag"].rank(pct=True)
    import pace_model
    hp = pace_model.horse_pace_rows(d)
    hp["race_id"] = hp["race_id"].astype(str)
    d["race_id"] = d["race_id"].astype(str)
    d = d.merge(hp[["race_id", "um", "apt_hi", "apt_sl", "lead_compete"]].drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
    return d.drop(columns=["_pa"])
