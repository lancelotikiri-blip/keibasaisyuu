# -*- coding: utf-8 -*-
"""過去レースの予測と払戻を、検証に使える形にそろえる"""
import numpy as np
import pandas as pd

import adapter
from adapter import TYPES, combo_key
from order_model import market

# 払戻データには数字が連結した行がある。experiments/roi_experiments.py の clean_payouts と同じ基準で見つけ、レースごと外す
CAP = {"tan": 300000, "fuku": 100000, "waku": 500000, "umaren": 1500000, "wide": 500000, "umatan": 3000000, "sanrenpuku": 5000000, "sanrentan": 30000000}
RATIO = (("umatan", "umaren", 0.4, 8), ("sanrentan", "sanrenpuku", 1, 25), ("sanrenpuku", "umaren", 0.3, 150))


def broken_races(p):
    bad = set(p.loc[(p["payout"] > p["bet_type"].map(CAP)) | p["combo"].isna(), "race_id"])
    w = p.pivot_table(index="race_id", columns="bet_type", values="payout", aggfunc="max")
    for a, b, lo, hi in RATIO:
        r = w[a] / w[b]
        bad |= set(r[(r < lo) | (r > hi)].index)
    return bad | set(w.index[w[list(TYPES)].isna().any(axis=1)])


def load(years=range(2019, 2027)):
    """→ ([レースごとの DataFrame], {race_id: {(券種, 組): 払戻}}, 件数の記録)。新馬・7頭以下は除く"""
    import data_loader
    h = adapter.load_history(years)
    log = {"全レース": h["race_id"].nunique()}
    n = h.groupby("race_id")["um"].transform("size")
    h = h[(h["class_rank"] != 0) & (n >= 8)]
    log["新馬・7頭以下を除く"] = h["race_id"].nunique()
    p = data_loader.load_payouts()
    p["race_id"] = p["race_id"].astype(str)
    p = p[p["race_id"].isin(set(h["race_id"])) & p["bet_type"].isin(TYPES)]
    p = p[~p["race_id"].isin(broken_races(p))]
    h = h[h["race_id"].isin(set(p["race_id"]))].sort_values(["date", "race_id", "um"])
    log["壊れた払戻を除く"] = h["race_id"].nunique()
    pay = {}
    for r, t, c, v in p[["race_id", "bet_type", "combo", "payout"]].itertuples(index=False):
        pay.setdefault(r, {})[(t, combo_key(t, c))] = float(v)
    races = []
    for rid, g in h.groupby("race_id", sort=False):
        g = g.reset_index(drop=True)
        fr = dict(zip(g["um"], g["finish_rank"]))
        w = {c[0] for (t, c) in pay[rid] if t == "tan"}
        tri = [[fr.get(u, 99) for u in c] for (t, c) in pay[rid] if t == "sanrentan"]
        if w != {u for u, f in fr.items() if f == 1} or any(k[0] != 1 or k[1] > 2 or k[2] > 3 for k in tri):
            continue
        g["q"] = market(g["odds"])
        if g["q"].isna().any():
            continue
        races.append(g)
    log["着順と払戻が合わない・オッズ欠けを除く"] = len(races)
    return races, pay, log
