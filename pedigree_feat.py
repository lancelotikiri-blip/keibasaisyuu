# -*- coding: utf-8 -*-
"""血統(父・母父)から作る特徴量。ledger/horse_pedigree.csv(netkeibaから取得した父・母・母父)を使う

産駒(その種牡馬の子)の『これまでの』成績から、次を作る(未来のレースは使わない=リークしない):
  sire_venue_top3   父の産駒の、同じ競馬場での3着内率          (コース適性: 競馬場ごと)
  sire_sd_top3      父の産駒の、同じ芝/ダート・同じ距離帯での3着内率
  sire_age_top3     父の産駒の、同じ馬齢での3着内率            (馬齢ごとの戦績)
  sire_style        父の産駒の、最初のコーナーの位置(小さいほど前に行く)の平均  (脚質の傾向)
  dsire_*           母の父についての同様の値
少ないデータの暴れを抑えるため、全体の平均に寄せる(ベイズ縮約)。血統が分からない馬はNaN。
"""
import numpy as np
import pandas as pd

import ledger

K = 25.0


def _race_cum(d, keys, val, prior, k=K):
    """keysごとに、自分より前のレースまでの『valの平均』(縮約付き)と件数を返す。同じレースの他馬は使わない"""
    sub = d[keys + ["race_id", "date", val]].copy()
    sub["_c"] = sub[val].notna().astype(float)
    sub[val] = sub[val].fillna(0.0)
    agg = sub.groupby(keys + ["race_id", "date"], sort=False).agg(s=(val, "sum"), c=("_c", "sum")).reset_index()
    agg = agg.sort_values(["date", "race_id"], kind="stable")
    g = agg.groupby(keys, sort=False)
    agg["cs"] = g["s"].cumsum() - agg["s"]
    agg["cc"] = g["c"].cumsum() - agg["c"]
    m = d[keys + ["race_id"]].merge(agg[keys + ["race_id", "cs", "cc"]], on=keys + ["race_id"], how="left")
    rate = (m["cs"].values + prior * k) / (m["cc"].values + k)
    return rate, m["cc"].values


def add(d):
    d = d.copy()
    for c in ("sire_n", "sire_venue_top3", "sire_sd_top3", "sire_age_top3", "sire_style", "dsire_sd_top3", "dsire_venue_top3", "dsire_style"):
        d[c] = np.nan
    ped = ledger.read("horse_pedigree.csv", ["horse_key", "sire", "damsire"])
    if not len(ped) or "horse_key" not in d.columns:
        return d
    ped = ped.dropna(subset=["horse_key"]).drop_duplicates("horse_key").set_index("horse_key")
    d["_sire"] = d["horse_key"].map(ped["sire"]) if "sire" in ped else np.nan
    d["_dsire"] = d["horse_key"].map(ped["damsire"]) if "damsire" in ped else np.nan
    if d["_sire"].notna().sum() == 0:
        return d.drop(columns=["_sire", "_dsire"])
    d["_t3"] = (d["finish_rank"] <= 3).astype(float).where(d["finish_rank"].notna())
    d["_sd"] = d["surface"].astype(str) + "|" + (d["distance"] // 400).astype(str)
    d["_age"] = d["age"].clip(upper=7)
    pos = d["pos_pct_c1"] if "pos_pct_c1" in d.columns else pd.Series(np.nan, index=d.index)
    d["_pos"] = pos
    p3 = float(d["_t3"].mean()) if d["_t3"].notna().any() else 0.22
    pp = float(pos.mean()) if pos.notna().any() else 0.5
    d = d.sort_values(["date", "race_id"], kind="stable").reset_index(drop=True)
    for who, pre in (("_sire", "sire"), ("_dsire", "dsire")):
        s = d[d[who].notna()]
        if s.empty:
            continue
        parts = {}
        for name, keys, val, prior in ((f"{pre}_venue_top3", [who, "venue"], "_t3", p3), (f"{pre}_sd_top3", [who, "_sd"], "_t3", p3),
                                       (f"{pre}_age_top3", [who, "_age"], "_t3", p3), (f"{pre}_style", [who], "_pos", pp)):
            if pre == "dsire" and name.endswith("_age_top3"):
                continue
            rate, cc = _race_cum(s, keys, val, prior)
            parts[name] = pd.Series(rate, index=s.index)
            if name.endswith("_style") and pre == "sire":
                parts["sire_n"] = pd.Series(cc, index=s.index)
        for name, ser in parts.items():
            d.loc[ser.index, name] = ser
    return d.drop(columns=["_sire", "_dsire", "_t3", "_sd", "_age", "_pos"])
