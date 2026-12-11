# -*- coding: utf-8 -*-
"""展開マップ: 出走馬の『位置取り』『上がり順位』『能力指数(CSI)』を1頭ずつ数字にして、散布図(バブル)で見られるようにする。

  位置取り     過去5走の通過順位(最初のコーナー・最終コーナー)の平均を、今回の頭数に直した順位(1=先頭)
  4角位置取り  過去5走の最終コーナーの位置だけ
  上がり順位   過去5走の『その馬の上がり3Fがレース内で何番目か』の平均(1=最速)。馬ごとの上がり3Fが取れていないレースは
               『終いで何頭抜いたか』から作った代用の順位で埋める(real=False の馬は代用)
  CSI          走破指数(同条件の標準タイム−その日の馬場の速さで補正したタイム差)を 50+8×(1600mあたり速い秒) の目盛りにしたもの
               csi_med=直近3走の中央値 / csi_min=直近3走の最小 / csi_max=直近3走の最大
  突出度       csi_med が、このレースの出走馬の中でどれだけ高いか(25=平均、1標準偏差で±8)
  テン指数     過去5走の個別ラップ(推定、lap_est.py)のテン3Fを、同じコースの全馬の平均と比べた指数の平均(50=平均、速いほど高い)
  上がり指数   同じく上がり3F(実測)の指数の平均
  前後半差     過去5走の(個別テン3F − 上がり3F)の平均(マイナス = 前半から飛ばす走り)
  last_laps    直近の1走の個別ラップ(推定、200mごと)
"""
import numpy as np
import pandas as pd

N_RUNS = 5


def _csi(sf):
    return (50 + 8 * pd.Series(sf, dtype=float)).clip(0, 90)


def _zone(p):
    return "逃げ" if p < 3 else "先行" if p < 7 else "差し" if p < 11 else "追込"


def race_map(allr, rid, agari_rank=None, laps=None):
    """allr: 特徴量づくり後の全データ(未来レースの出走馬を含む)。rid: レースID。→ dict(馬ごとの数字)"""
    r = allr[allr["race_id"].astype(str) == str(rid)]
    if r.empty:
        return None
    d0 = r["date"].iloc[0]
    n_now = max(len(r), 2)
    keys = list(r["horse_key"])
    past = allr[allr["horse_key"].isin(keys) & (allr["date"] < d0) & allr["finish_rank"].notna()].sort_values("date")
    ar = None
    if agari_rank is not None and len(agari_rank):
        agari_rank = agari_rank.copy()
        agari_rank["um"] = pd.to_numeric(agari_rank["um"], errors="coerce").astype("Int64")
        if "n_ag" not in agari_rank:                     # 頭数(上がりが取れた馬の数)
            agari_rank["n_ag"] = agari_rank.groupby("race_id")["um"].transform("size")
        ar = agari_rank.dropna(subset=["um"]).assign(race_id=lambda x: x["race_id"].astype(str)).set_index(["race_id", "um"])[["agari_rank", "n_ag"]]
    rows = []
    for x in r.itertuples():
        g = past[past["horse_key"] == x.horse_key].tail(N_RUNS)
        m = {"um": int(x.um), "name": x.name, "n": int(len(g))}
        if len(g):
            nn = g["field_size"].astype(float).clip(lower=2)
            c1 = g["pos_pct_c1"].astype(float) if "pos_pct_c1" in g else pd.Series(np.nan, index=g.index)
            c4 = g["pos_pct_c4"].astype(float) if "pos_pct_c4" in g else pd.Series(np.nan, index=g.index)
            pa = pd.concat([c1, c4], axis=1).mean(axis=1, skipna=True)      # 通過した位置の割合(0=先頭 … 1=最後方)
            m["pos"] = 1 + float(pa.mean()) * (n_now - 1) if pa.notna().any() else np.nan
            m["pos4"] = 1 + float(c4.mean()) * (n_now - 1) if c4.notna().any() else np.nan
            # 上がり順位
            real = []
            if ar is not None:
                for q in g.itertuples():
                    k = (str(q.race_id), int(q.um))
                    if k in ar.index:
                        a = ar.loc[k]
                        a = a.iloc[0] if isinstance(a, pd.DataFrame) else a
                        real.append((float(a["agari_rank"]) - 1) / max(float(a["n_ag"]) - 1, 1))
            m["ag_pct"] = float(np.mean(real)) if len(real) >= 2 else np.nan
            m["real"] = bool(len(real) >= 2)
            m["gain"] = float(g["pos_gain"].astype(float).mean()) if "pos_gain" in g and g["pos_gain"].notna().any() else np.nan
            if laps is not None and len(laps):
                ks = [(str(q.race_id), int(q.um)) for q in g.itertuples()]
                lp = laps.reindex(ks).dropna(subset=["ten_idx"]) if len(ks) else None
                if lp is not None and len(lp):
                    m["ten"] = float(lp["ten_idx"].mean())
                    m["agi"] = float(lp["ag_idx"].mean()) if lp["ag_idx"].notna().any() else np.nan
                    m["paceh"] = float(lp["pace_h"].mean()) if lp["pace_h"].notna().any() else np.nan
                    m["n_lap"] = int(len(lp))
                    last = lp.iloc[-1]
                    m["last_laps"] = [float(v) for v in str(last["laps"]).split("-")]
                    q0 = g[(g["race_id"].astype(str) == last.name[0]) & (g["um"].astype(int) == last.name[1])]
                    if len(q0):
                        q0 = q0.iloc[0]
                        m["last_info"] = f"{str(q0['date'])[:10]} {q0.get('venue', '')} {q0.get('surface', '')}{int(q0['distance']) if pd.notna(q0.get('distance')) else ''}m {int(q0['finish_rank']) if pd.notna(q0.get('finish_rank')) else '-'}着"
            cs = _csi(g["_sf"]).dropna().tail(3) if "_sf" in g else pd.Series(dtype=float)
            if len(cs):
                m["csi_med"], m["csi_min"], m["csi_max"] = float(cs.median()), float(cs.min()), float(cs.max())
        rows.append(m)
    M = pd.DataFrame(rows)
    for c in ("pos", "pos4", "ag_pct", "gain", "csi_med", "csi_min", "csi_max", "ten", "agi", "paceh", "n_lap"):
        if c not in M:
            M[c] = np.nan
    if "real" not in M:
        M["real"] = False
    M["real"] = M["real"].fillna(False).astype(bool)
    # 代用: 取れていない馬は、終いで順位を上げた量(大きいほど上がり上位)の、出走馬内での順位から作る
    prox = M["gain"].rank(ascending=False, method="average")
    prox_pct = (prox - 1) / max(M["gain"].notna().sum() - 1, 1)
    M["ag_pct_use"] = M["ag_pct"].where(M["real"], prox_pct)
    M["agari"] = 1 + M["ag_pct_use"] * (n_now - 1)
    mu, sd = M["csi_med"].mean(), M["csi_med"].std(ddof=0)
    M["prom"] = 25 + 8 * ((M["csi_med"] - mu) / sd) if sd and sd > 1e-9 else 25.0
    M["prom"] = M["prom"].where(M["csi_med"].notna()) if isinstance(M["prom"], pd.Series) else pd.Series(25.0, index=M.index).where(M["csi_med"].notna())
    # D図: CSIで補正した上がり順位(能力が高い馬ほど、上がりの順位を良い方へ補正。平均の馬は補正なし)
    z = (M["csi_med"] - mu) / sd if sd and sd > 1e-9 else pd.Series(0.0, index=M.index)
    M["agari_adj"] = (M["agari"] - 1.2 * z.fillna(0)).clip(1, n_now)
    rows_by_um = {m_["um"]: m_ for m_ in rows}
    out = []
    for q in M.itertuples():
        def f(v, nd=2):
            return None if pd.isna(v) else round(float(v), nd)
        out.append({"um": q.um, "name": q.name, "n": q.n, "pos": f(q.pos), "pos4": f(q.pos4), "agari": f(q.agari), "agari_adj": f(q.agari_adj),
                    "real": bool(q.real), "csi": f(q.csi_med, 1), "csi_min": f(q.csi_min, 1), "csi_max": f(q.csi_max, 1), "prom": f(q.prom, 1),
                    "zone": _zone(q.pos) if pd.notna(q.pos) else None,
                    "ten": f(q.ten, 1), "agi": f(q.agi, 1), "paceh": f(q.paceh), "n_lap": None if pd.isna(q.n_lap) else int(q.n_lap),
                    "last_laps": rows_by_um.get(q.um, {}).get("last_laps"), "last_info": rows_by_um.get(q.um, {}).get("last_info")})
    # 想定ペース: テン指数が高い馬(60以上 = 同じコースの上位16%ほど)の数と、上位3頭のテン指数の平均
    tv = M["ten"].dropna().sort_values(ascending=False)
    pace = None
    if len(tv) >= 3:
        n_fast, top3 = int((tv >= 60).sum()), float(tv.head(3).mean())
        pace = {"n_fast": n_fast, "top3": round(top3, 1),
                "label": "ハイ寄り" if (n_fast >= 3 or top3 >= 63) else "スロー寄り" if (n_fast == 0 and top3 < 56) else "平均"}
    return {"n": int(n_now), "n_real": int(M["real"].sum()), "pace": pace, "horses": sorted(out, key=lambda h: h["um"])}
