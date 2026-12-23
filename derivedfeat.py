# -*- coding: utf-8 -*-
"""今あるデータを加工した特徴量(95個)。加工入りのオッズなしモデル(shadow.py)だけが使う
  rel 同じレースの相手との差・順位 / form 調子 / people 騎手・調教師の近況 / elo 相手の強さを織り込んだ点数
  どれも、そのレースより前の結果だけから作る(騎手・調教師は前日まで)。検証は experiments/derived_feat.py と derived_ens.py"""
import numpy as np
import pandas as pd

REL = ["h_sf_last", "h_sf_best5", "h_sf_all", "h_z3", "h_z_all", "h_fin3", "h_tdiff3", "h_top3_rate", "h_win_rate", "j_top3", "j_win", "t_top3", "jt_top3",
       "wt_carried", "body_weight", "h_rest_days", "h_class_last", "h_prize_last", "h_surf_z", "h_dist_z", "h_gain3", "h_pos4_3", "age", "h_n"]


def asof(d, keys, val, k, days=None):
    """前日までの val の平均(0 に縮約 k)。days を指定すると直近 days 日だけ。同じ日の結果は使わない"""
    a = d.assign(_v=d[val].fillna(0.0), _c=d[val].notna().astype(float)).groupby(keys + ["date"], sort=False)[["_v", "_c"]].sum().reset_index().sort_values("date", kind="stable")
    g = a.groupby(keys, sort=False)
    a["s1"], a["c1"] = g["_v"].cumsum(), g["_c"].cumsum()
    a["s"], a["c"] = a["s1"] - a["_v"], a["c1"] - a["_c"]
    if days:
        q = a[keys + ["date"]].assign(date=a["date"] - pd.Timedelta(days=days + 1), _i=np.arange(len(a)))
        o = pd.merge_asof(q, a[keys + ["date", "s1", "c1"]], on="date", by=keys).sort_values("_i")
        a["s"] -= o["s1"].fillna(0).values; a["c"] -= o["c1"].fillna(0).values
    a["out"] = a["s"] / (a["c"] + k)
    return d[keys + ["date"]].merge(a[keys + ["date", "out"]], on=keys + ["date"], how="left")["out"].values


def elo(d, K=0.35):
    """レースごとの総当たりの勝ち負けで更新する点数。予想に使うのは、そのレースの前の点数"""
    codes = pd.factorize(d["horse_key"])[0]
    R, N = np.zeros(codes.max() + 1), np.zeros(codes.max() + 1)
    pre, fr = np.zeros(len(d)), d["finish_rank"].to_numpy(float)
    rid = d["race_id"].astype(str).to_numpy()
    cut = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1], True])
    assert len(cut) - 1 == len(set(rid))
    for a, b in zip(cut[:-1], cut[1:]):
        c = codes[a:b]; pre[a:b] = R[c]
        ok = ~np.isnan(fr[a:b]); c = c[ok]; f = fr[a:b][ok]
        if len(c) < 2:
            continue
        r = R[c]
        E = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
        S = (f[:, None] < f[None, :]) + .5 * (f[:, None] == f[None, :])
        up = (S - E).sum(1) / (len(c) - 1)
        R[c] = r + K * (1 + 4 / (1 + N[c])) * up; N[c] += 1
    return pre


def add(d):
    """d: abilitymodel.add_features の後(日付・競馬場・レース番号・馬番の順)。→ 新しい列だけの表と、組ごとの列名"""
    d = d.reset_index(drop=True); rid = d["race_id"].astype(str); o = {}; G = {}
    def rel(name, s, out):
        g = s.groupby(rid)
        out["rd_" + name] = s - g.transform("mean"); out["rk_" + name] = g.rank(pct=True)
    a = {}
    for c in REL:
        rel(c, d[c].astype(float), a)
    s = d["h_sf_best5"]; a["gap_top"] = s - s.groupby(rid).transform("max")
    G["rel"] = a
    h = d.groupby("horse_key", sort=False); sf = d["_sf"]
    L = np.column_stack([h["_sf"].shift(k).to_numpy(float) for k in range(1, 7)])
    w = .7 ** np.arange(6) * ~np.isnan(L)
    f = {"sf_decay": pd.Series(np.nansum(np.nan_to_num(L) * w, 1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)), "sf_std": pd.Series(np.nanstd(L, 1)).where((~np.isnan(L)).sum(1) >= 2),
         "sf_trend": pd.Series(L[:, 0] - np.nanmean(L[:, 1:4], 1))}
    d["_wet"] = d["going"].isin(["重", "不良"]).astype(int)
    for nm, k in (("surf", ["horse_key", "surface"]), ("dist", ["horse_key", "surface", "_db"]), ("ven", ["horse_key", "venue", "surface"]), ("wet", ["horse_key", "_wet"])):
        f["sf_" + nm] = pd.Series(asof(d, k, "_sf", 0.0)).replace([np.inf, -np.inf], np.nan)
    d["_fs"] = d["h_sf_all"].groupby(rid).transform("mean")
    f["opp_last"] = d.groupby("horse_key", sort=False)["_fs"].shift(1)
    f["opp_now"] = d["_fs"]; f["opp_diff"] = d["_fs"] - f["opp_last"]
    ex = d["h_sf3"].groupby(rid).rank(ascending=False, pct=True); d["_sur"] = ex - d["fin_pct"]
    f["surprise_last"] = d.groupby("horse_key", sort=False)["_sur"].shift(1)
    for c in ("sf_decay", "sf_surf", "sf_dist"):
        rel(c, f[c], f)
    G["form"] = f
    e = pd.Series(elo(d)); d["_e"] = e
    p = np.exp(e); p = p / p.groupby(rid).transform("sum")
    q = {"elo": e, "elo_p": p, "elo_field": e.groupby(rid).transform("mean"), "elo_top": e - e.groupby(rid).transform("max")}
    rel("elo", e, q); q["elo_chg3"] = e - d.groupby("horse_key", sort=False)["_e"].shift(3)
    G["elo"] = q
    d["_voe"] = d["_t3x"] - (np.minimum(3 * p, 1.0) - np.minimum(3 / d["field_size"].astype(float), 1.0))        # 3着内 − 点数から見た見込み
    d["_voe"] = d["_voe"].where(d["finish_rank"].notna()); t3 = d["_t3x"].where(d["finish_rank"].notna()); d["_t"] = t3
    d["_deb"] = (d["h_n"] == 0).astype(int); d["_rb"] = pd.cut(d["h_rest_days"].fillna(-1), [-2, 0, 21, 70, 180, 9999], labels=False)
    u = {"j365": asof(d, ["jockey"], "_t", 40, 365), "j90": asof(d, ["jockey"], "_t", 40, 90), "t365": asof(d, ["trainer"], "_t", 40, 365), "t90": asof(d, ["trainer"], "_t", 40, 90),
         "jven": asof(d, ["jockey", "venue"], "_t", 60), "jsd": asof(d, ["jockey", "surface", "_db"], "_t", 60), "tdeb": asof(d, ["trainer", "_deb"], "_t", 60), "trest": asof(d, ["trainer", "_rb"], "_t", 60),
         "jvoe": asof(d, ["jockey"], "_voe", 60, 730), "tvoe": asof(d, ["trainer"], "_voe", 60, 730)}
    u = {k: pd.Series(v) for k, v in u.items()}
    d["_j365"], d["_jk"] = u["j365"], d["jockey"]; hh = d.groupby("horse_key", sort=False)
    u["jk_up"] = u["j365"] - hh["_j365"].shift(1); u["jk_same"] = (hh["_jk"].shift(1) == d["_jk"]).astype(float).where(d["h_n"] > 0)
    for c in ("j365", "t365", "jvoe", "tvoe", "tdeb"):
        rel(c, u[c], u)
    G["people"] = u
    out = pd.DataFrame({f"{g}__{k}": np.asarray(v, dtype="float32") for g, m in G.items() for k, v in m.items()})
    return out
