# -*- coding: utf-8 -*-
"""血統情報

【データの制約】ml_dataset の血統列(win_sire/win_dam/win_damsire)は『そのレースの勝ち馬』の分だけです。
  → 全出走馬の血統で学習することはできません(勝った馬だけ血統が分かる=結果で選別された情報になり、リークします)。
そこで次の2段構えにしています。
  1. 勝ち馬の血統から、種牡馬ごとの『芝/ダート傾向』『勝ち距離の傾向』を作り、予想時に“補正値”として表示(既定は補正0=参考表示のみ)
  2. 未来レースの出走馬は、netkeibaから全頭の父・母・母父を取得して ledger/horse_pedigree.csv に蓄積
     → 将来、全頭の血統が十分たまれば、特徴量として学習に組み込める
"""
import numpy as np
import pandas as pd

import ledger


def winner_table(df):
    w = df[(df["finish_rank"] == 1) & df["win_sire"].notna() & df["surface"].isin(["芝", "ダート"])]
    return w.drop_duplicates("race_id")


def sire_stats(df, k=10.0):
    w = winner_table(df)
    p0 = (w["surface"] == "芝").mean()
    gd, gsd = w["distance"].mean(), w["distance"].std()
    g = w.groupby("win_sire").agg(n=("race_id", "size"), turf=("surface", lambda s: (s == "芝").sum()),
                                  dist=("distance", "mean"))
    g["turf_lean"] = (g["turf"] + k * p0) / (g["n"] + k) - p0
    g["dist_shr"] = (g["dist"] * g["n"] + gd * k) / (g["n"] + k)
    big = g[g["n"] >= 20]
    g.attrs.update(p0=p0, gd=gd, gsd=gsd, lean_sd=big["turf_lean"].std() or 1.0)
    return g


def horse_to_sire(df):
    """過去に勝った馬については、その馬の父を勝ち馬紹介から引ける(馬名+生年)"""
    w = winner_table(df)
    return dict(zip(w["horse_key"], w["win_sire"]))


def fit_z(sire, surface, distance, stats):
    """種牡馬が今回の芝/ダート・距離に合うか(標準化した値。大きいほど合う)。不明ならNaN"""
    if sire not in stats.index:
        return np.nan
    r = stats.loc[sire]
    lean = r["turf_lean"] if surface == "芝" else -r["turf_lean"]
    z_s = lean / stats.attrs["lean_sd"]
    z_d = -abs(r["dist_shr"] - distance) / stats.attrs["gsd"]
    return float((z_s + (z_d + 0.8)) / 2)


def load_pedigree():
    return ledger.read("horse_pedigree.csv", ["horse_key", "name", "horse_id", "sire", "dam", "damsire"])
