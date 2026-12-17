# -*- coding: utf-8 -*-
"""7つの指数を計算する。どの値も、予想するレースの日より前に終わったレースだけから作る(調教は使わない)

  枠番       過去5年、同じ競馬場・芝ダ・距離での枠の3着内率 − 頭数から見た期待値(3/頭数)。件数が少ない枠は0へ縮める
  騎手       過去5年、同じ競馬場・芝ダ・似た距離(BANDS)での騎手の同じ値。件数が少なければ、その騎手の全体の値へ縮める
  過去走の偏差値(近10走・5年以内。先行=走破タイム−上がり3F / 追込=上がり3F / TIME=走破タイム。速いほど高い)
    レースなり  同じレースを走った馬の中での偏差値
    能力        その走りより前の5年間に同じ競馬場・芝ダ・距離(と馬場が良かどうか)を走った全頭の中での偏差値
    新しい走り・今回と同じ芝ダ・近い距離ほど重くして平均する(重みは結果を見る前に決めた固定値)
  先行・追込・TIME    レースなりと能力の平均
  レースなり・能力    それぞれの先行・追込・TIMEの平均
  最後に、7つとも今回の出走馬の中での偏差値(平均50、標準偏差10)にする。過去走が無い馬は50とし、no_hist=1 を付ける
"""
import numpy as np
import pandas as pd

YEARS = pd.DateOffset(years=5)
RUNS, DECAY, OTHER_SURF, DIST_SCALE, PRIOR = 10, 0.8, 0.3, 400.0, 0.5
BANDS = [0, 1400, 1800, 2200, 9999]
PARTS = {"front": "先行", "close": "追込", "time": "TIME"}
INDEX = {"ix_waku": "枠番", "ix_jockey": "騎手", "ix_front": "先行", "ix_close": "追込", "ix_time": "TIME", "ix_race": "レースなり", "ix_abil": "能力"}
RAW = ["raw_waku", "raw_jockey"] + [f"{g}_{p}" for g in ("race", "abil") for p in PARTS]


def window(d, key, val):
    """key ごとに、その行の日付より前・5年以内の val の (件数, 合計, 二乗和)"""
    x = pd.DataFrame({"k": pd.factorize(key)[0], "date": d["date"].to_numpy(), "v": val.to_numpy(float)})
    v = x.dropna(subset=["v"])
    a = v.assign(c=1.0, s=v["v"], q=v["v"] ** 2).groupby(["k", "date"])[["c", "s", "q"]].sum()
    a = a.groupby(level=0).cumsum().reset_index().sort_values("date", kind="stable")
    out = 0
    for sign, t in ((1, x["date"]), (-1, x["date"] - YEARS)):
        q = pd.DataFrame({"k": x["k"], "date": t, "i": np.arange(len(x))}).sort_values("date", kind="stable")
        m = pd.merge_asof(q, a, on="date", by="k", allow_exact_matches=False).sort_values("i")
        out = out + sign * np.nan_to_num(m[["c", "s", "q"]].to_numpy())
    return out.T


def dev(v, mean, sd, lo):
    return (50 + 10 * (v - mean) / np.maximum(sd, lo)).clip(20, 80)


def race_dev(v, rid):
    g = v.groupby(rid)
    sd = g.transform("std", ddof=0)
    return (50 + 10 * (v - g.transform("mean")) / sd.where(sd > 1e-9)).clip(20, 80)


def add(d, agari):
    """d: preprocess.filter_rows 済み(+これから走るレースの行)。agari: ledger/horse_agari.csv。行は日付順になる"""
    d = d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True).copy()
    rid = d["race_id"].astype(str)
    key = rid + "_" + d["um"].astype(int).astype(str)
    ag = key.map(dict(zip(agari["race_id"].astype(str) + "_" + agari["um"].astype(int).astype(str), agari["agari"]))).astype(float)
    ag = ag.where(ag.between(30, 48))
    t = d["time_sec"].astype(float)
    n = d["field_size"].astype(float).clip(lower=2)
    txt = lambda c: d[c].astype("object").where(d[c].notna(), "").astype(str).str.replace(r"\s", "", regex=True)
    dist = d["distance"].astype(int).astype(str)
    place = txt("venue") + txt("surface")

    over = ((d["finish_rank"] <= 3) - np.minimum(3 / n, 1)).where(d["finish_rank"].notna())
    c, s, _ = window(d, place + dist + "_" + d["wk"].astype(str), over)
    d["raw_waku"] = s / (c + 60)
    jk = txt("jockey")
    c, s, _ = window(d, jk, over)
    allj = s / (c + 50)
    band = pd.cut(d["distance"], BANDS, labels=False).astype(str)
    c, s, _ = window(d, jk + "_" + place + band, over)
    d["raw_jockey"] = np.where(jk == "", np.nan, (s + 30 * allj) / (c + 30))

    good = np.where(txt("going") == "良", "良", "他")
    run = {}
    for p, v in (("front", -(t - ag)), ("close", -ag), ("time", -t)):
        sec = v * 1600 / d["distance"] if p != "close" else v          # 距離で散らばりが違うので揃える(下限の判定だけに効く)
        run[f"race_{p}"] = race_dev(sec, rid)
        out = pd.Series(np.nan, index=d.index)
        for k, need in ((place + dist + txt("course_ring") + good, 100), (place + dist + txt("course_ring"), 50), (txt("surface") + dist, 50)):
            c, s, q = window(d, k, sec)
            c1 = np.maximum(c, 1)
            sd = np.sqrt(np.maximum(q / c1 - (s / c1) ** 2, 0))
            out = out.fillna(pd.Series(np.where(c >= need, dev(sec, s / c1, sd, 0.3), np.nan), index=d.index))
        run[f"abil_{p}"] = out
    run = pd.DataFrame(run)
    h = d.groupby("horse_key", sort=False)
    g = run.groupby(d["horse_key"], sort=False)
    num, den = np.zeros(run.shape), np.zeros(run.shape)
    for k in range(1, RUNS + 1):
        w = DECAY ** (k - 1) * np.where(h["surface"].shift(k) == d["surface"], 1.0, OTHER_SURF) * np.exp(-(h["distance"].shift(k) - d["distance"]).abs() / DIST_SCALE)
        w = np.where(h["date"].shift(k) >= d["date"] - YEARS, w, 0.0)[:, None]
        v = g.shift(k)[run.columns].to_numpy()
        ok = np.isfinite(v)
        num += np.where(ok, np.nan_to_num(v) - 50, 0) * np.nan_to_num(w)
        den += ok * np.nan_to_num(w)
    d[run.columns] = np.where(den > 0, 50 + num / (den + PRIOR), np.nan)

    for p in PARTS:
        d[f"ix_{p}"] = (d[f"race_{p}"] + d[f"abil_{p}"]) / 2
    d["ix_race"] = d[[f"race_{p}" for p in PARTS]].mean(axis=1)
    d["ix_abil"] = d[[f"abil_{p}" for p in PARTS]].mean(axis=1)
    d["ix_waku"], d["ix_jockey"] = d["raw_waku"], d["raw_jockey"]
    d["no_hist"] = d["ix_time"].isna().astype(float)
    for c in INDEX:
        d[c] = race_dev(d[c], rid).fillna(50.0)
    return d
