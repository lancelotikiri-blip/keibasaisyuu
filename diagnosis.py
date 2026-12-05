# -*- coding: utf-8 -*-
"""全頭診断(重賞): 出走馬すべてを5つの軸で0〜5点に採点し、総合評価を0〜100点で付ける。

  前走内容 / 瞬発力 / 持続力 / コース適性 / パワー  → そのレースの出走馬の中での相対評価(平均が2.5点)
  ※ 各馬の『上がり3F』のデータは無いため、瞬発力・持続力は『終いで何頭抜いたか』『前半が速い(遅い)レースでの着順』から見た代理指標。
  ※ 追い切り(調教)のデータは取得していない。
"""
import numpy as np
import pandas as pd

AXES = ["前走内容", "瞬発力", "持続力", "コース適性", "パワー"]
WEIGHTS = {"前走内容": 0.25, "瞬発力": 0.20, "持続力": 0.20, "コース適性": 0.20, "パワー": 0.15}
HEAVY = ("稍重", "重", "不良", "稍", "不")


def _z(s):
    s = pd.Series(s, dtype=float)
    sd = s.std(ddof=0)
    if s.notna().sum() < 2 or not sd or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return ((s - s.mean()) / max(sd, 1e-6)).fillna(0.0)


def _std(s):
    """合成した値を、そのレースの出走馬の中で平均0・ばらつき1にそろえる(軸ごとに差がはっきり出る)"""
    s = pd.Series(s, dtype=float)
    sd = s.std(ddof=0)
    if not sd or np.isnan(sd) or sd < 1e-9:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / sd


def _score(z):
    """0〜5点。平均2.5点、1標準偏差で1.2点動く(最高5.0・最低0.0)"""
    return (2.5 + 1.2 * _std(z)).clip(0.0, 5.0).round(1)


def _mmss(t):
    t = float(t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def diagnose(x, hist, race):
    """x: 出走馬(add_features済み)。hist: 過去の全出走データ。race: dict(surface, distance, venue, going, class_rank, bias, n_front)
    返り値: 馬ごとのリスト(総合評価の高い順)"""
    surf, dist, venue, going = race["surface"], float(race["distance"]), race["venue"], str(race.get("going") or "")
    keys = list(x["horse_key"])
    h = hist[hist["horse_key"].isin(keys)].copy().sort_values("date")
    n = h["field_size"].astype(float).clip(lower=2)
    h["fp"] = (h["finish_rank"].astype(float) - 1) / (n - 1)                       # 0=1着 … 1=最下位
    h["dpm"] = h["time_diff_win"].astype(float) * 1600.0 / h["distance"].astype(float)   # 勝ち馬との差(1600mあたり秒)
    if "first_3f" in h and "agari_3f" in h:
        h["kick"] = h["first_3f"].astype(float) - h["agari_3f"].astype(float)       # +: 前半が遅く上がり勝負 / −: 前半が速い消耗戦
    else:
        h["kick"] = np.nan
    rows = []
    for r in x.itertuples():
        g = h[h["horse_key"] == r.horse_key]
        l5 = g.tail(5)
        last = g.iloc[-1] if len(g) else None
        m = {"um": int(r.um), "name": r.name, "n": len(g)}
        # 前走内容
        m["last_fp"] = float(last["fp"]) if last is not None and pd.notna(last["fp"]) else np.nan
        m["last_dpm"] = float(last["dpm"]) if last is not None and pd.notna(last["dpm"]) else np.nan
        m["last_cls"] = (float(last["class_rank"]) - float(race.get("class_rank") or 0)) if last is not None and pd.notna(last.get("class_rank")) else np.nan
        m["sf_last"] = float(getattr(r, "h_sf_last", np.nan)) if pd.notna(getattr(r, "h_sf_last", np.nan)) else np.nan
        # 瞬発力: 終いで順位を上げた量 + 上がり勝負だったレースでの着順
        m["gain"] = float(l5["pos_gain"].mean()) if "pos_gain" in l5 and l5["pos_gain"].notna().any() else np.nan
        k = l5[l5["kick"] > 0]
        m["fp_slow"] = float(k["fp"].mean()) if len(k) else np.nan
        # 持続力: 前半が速かった(消耗戦の)レースでの着順 + 同じかそれ以上の距離での着順 + 先行して粘った率
        k2 = g[g["kick"] < 0].tail(5)
        m["fp_fast"] = float(k2["fp"].mean()) if len(k2) else np.nan
        lg = g[g["distance"].astype(float) >= dist - 100].tail(5)
        m["fp_long"] = float(lg["fp"].mean()) if len(lg) else np.nan
        fr = g[g["pos_pct_c1"].astype(float) < 0.3].tail(5) if "pos_pct_c1" in g else g.iloc[0:0]
        m["hold"] = float((fr["finish_rank"] <= 3).mean()) if len(fr) else np.nan
        # コース適性: 同じ競馬場・同じ芝ダ×距離(±200m)での3着内率(縮約) + 血統
        sv = g[g["venue"] == venue]
        sd = g[(g["surface"] == surf) & ((g["distance"].astype(float) - dist).abs() <= 200)]
        m["venue_t3"] = (float((sv["finish_rank"] <= 3).sum()) + 0.22 * 3) / (len(sv) + 3)
        m["sd_t3"] = (float((sd["finish_rank"] <= 3).sum()) + 0.22 * 3) / (len(sd) + 3)
        m["sire_sd"] = float(getattr(r, "sire_sd_top3", np.nan)) if pd.notna(getattr(r, "sire_sd_top3", np.nan)) else np.nan
        m["sire_v"] = float(getattr(r, "sire_venue_top3", np.nan)) if pd.notna(getattr(r, "sire_venue_top3", np.nan)) else np.nan
        # パワー: 馬体重 + 道悪での着順 + ダート/芝の経験
        m["bw"] = float(r.body_weight) if pd.notna(getattr(r, "body_weight", np.nan)) else np.nan
        hv = g[g["going"].astype(str).isin(HEAVY)] if "going" in g else g.iloc[0:0]
        m["fp_heavy"] = float(hv["fp"].mean()) if len(hv) else np.nan
        m["n_heavy"] = len(hv)
        m["_g"], m["_sd"], m["_sv"], m["_hv"], m["_lg"] = g, sd, sv, hv, lg
        rows.append(m)
    M = pd.DataFrame(rows)
    z = {c: _z(M[c]) for c in ("last_fp", "last_dpm", "last_cls", "sf_last", "gain", "fp_slow", "fp_fast", "fp_long", "hold",
                                "venue_t3", "sd_t3", "sire_sd", "sire_v", "bw", "fp_heavy")}
    sc = pd.DataFrame(index=M.index)
    sc["前走内容"] = _score(-0.35 * z["last_fp"] - 0.25 * z["last_dpm"] + 0.15 * z["last_cls"] + 0.25 * z["sf_last"])
    sc["瞬発力"] = _score(0.6 * z["gain"] - 0.4 * z["fp_slow"])
    sc["持続力"] = _score(-0.45 * z["fp_fast"] - 0.3 * z["fp_long"] + 0.25 * z["hold"])
    sc["コース適性"] = _score(0.3 * z["venue_t3"] + 0.3 * z["sd_t3"] + 0.2 * z["sire_sd"] + 0.2 * z["sire_v"])
    sc["パワー"] = _score(0.4 * z["bw"] - 0.6 * z["fp_heavy"]) if M["fp_heavy"].notna().any() else _score(0.8 * z["bw"])
    sc.loc[M["n"] == 0, AXES] = 2.0                                     # 過去データがない馬(初出走など)は、低めの中立
    # 総合評価: 5つの軸の(丸める前の)得点を重みで足し、出走馬の中でばらつきをそろえて 50点±20点 に直す。
    # 平均50点・上位は70〜90点・下位は10〜30点になり、軸の差がそのまま総合点の差になる。
    zc = pd.DataFrame({a: (sc[a] - 2.5) / 1.2 for a in AXES})
    zc.loc[M["n"] == 0, :] = -1.5
    raw = sum(zc[a] * w for a, w in WEIGHTS.items())
    M["total"] = (50 + 20 * _std(raw)).clip(0, 100).round(0)
    M["rank"] = M["total"].rank(ascending=False, method="min").astype(int)
    front = race.get("bias")
    out = []
    for i, r in M.iterrows():
        g, sd_, sv_, hv_, lg_ = r["_g"], r["_sd"], r["_sv"], r["_hv"], r["_lg"]
        notes = []
        if not len(g):
            notes.append("過去の出走データがなく、初出走または照合できない馬。")
        else:
            w = g[(g["finish_rank"] == 1) & ((g["distance"].astype(float) - dist).abs() <= 200) & (g["surface"] == surf)]
            if len(w):
                b = w.sort_values("time_sec").iloc[0]
                notes.append(f"勝ちタイム: 同じ{surf}{int(dist)}m前後で勝利あり(最速 {int(b['distance'])}m {_mmss(b['time_sec'])}、{b['venue']})。")
            else:
                notes.append(f"勝ちタイム: 同じ{surf}{int(dist)}m前後での勝利はまだない。")
            ld = float(g.iloc[-1]["distance"]) if pd.notna(g.iloc[-1]["distance"]) else None
            if ld is not None:
                chg = "距離短縮" if ld > dist + 50 else "距離延長" if ld < dist - 50 else "同じ距離"
                at = f"この距離帯(±200m)は{len(sd_)}走で3着内{int((sd_['finish_rank'] <= 3).sum())}回" if len(sd_) else "この距離帯の経験はなし"
                notes.append(f"距離: 前走{int(ld)}mから{int(dist)}mへ{chg}。{at}。")
            deb = g.iloc[0]
            if str(deb.get("class_label") or "").startswith("新馬") or deb.get("class_rank") == 0:
                notes.append(f"新馬戦の時計: {int(deb['finish_rank'])}着、{deb['surface']}{int(deb['distance'])}m {_mmss(deb['time_sec'])}(勝ち馬と{float(deb['time_diff_win']):.1f}秒差)。")
            if r["n_heavy"]:
                notes.append(f"道悪(稍重〜不良): {int(r['n_heavy'])}走で3着内{int((hv_['finish_rank'] <= 3).sum())}回、平均で上位{r['fp_heavy'] * 100:.0f}%。" +
                             (f"今回は馬場{going}。" if going in HEAVY else ""))
            else:
                notes.append("道悪の経験はなし。" + (f"今回は馬場{going}で未知数。" if going in HEAVY else ""))
            st = ""
            if pd.notna(r["fp_slow"]):
                st += f"上がり勝負のレースでは平均で上位{(r['fp_slow']) * 100:.0f}%"
            if pd.notna(r["fp_fast"]):
                st += ("、" if st else "") + f"前半が速いレースでは上位{r['fp_fast'] * 100:.0f}%"
            if st:
                notes.append(f"前残りか上がり勝負か: {st}。今回の想定は" + {"front": "前残り(前に行く馬が少ない)", "back": "差し有利(前に行く馬が多い)", "mid": "平均的なペース"}.get(front, "不明") + "。")
        s_ = sorted(AXES, key=lambda a: -sc.loc[i, a])
        strong = [a for a in s_ if sc.loc[i, a] >= 3.5][:2]
        weak = [a for a in s_[::-1] if sc.loc[i, a] <= 1.5][:2]
        out.append({"strong": strong, "weak": weak, "um": int(r["um"]), "name": r["name"], "scores": {a: float(sc.loc[i, a]) for a in AXES}, "total": int(r["total"]), "rank": int(r["rank"]),
                    "notes": notes, "n": int(r["n"])})
    return sorted(out, key=lambda d: (d["rank"], d["um"]))
