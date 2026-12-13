"""あまり使われていない3つの着眼点の特徴量 (どれも「そのレースの前日まで」の情報だけで作る)。

1. 騎手の選択 (jc_*)
   同じレースに、騎手が前に乗った馬が2頭以上いるとき、騎手がどちらを選んだか。
   - jc_chose : 騎手が、前に乗った別の馬 (同じレースに出走) ではなく、この馬を選んだ
   - jc_dumped: この馬の前走の騎手が、同じレースの別の馬に乗っている (乗り替わられた)
   - jc_kept  : 前走と同じ騎手
   - jc_up    : 騎手の強さ (Elo) − 前走の騎手の強さ。強い騎手への乗り替わりは正
   - jc_gap   : 騎手の強さ − 調教師の強さ (トップ騎手が格下の厩舎の馬に乗りに来ると正)

2. 展開を差し引いた走り (ap_*)
   過去のレースごとに「最終コーナーの位置から予想される着順」を、そのレースの中で直線で当てはめる。
   実際の着順がそれより良ければ、展開 (前が有利・後ろが有利) に逆らって走ったことになる。
   - ap_last / ap_mean3 / ap_best3: 予想より良かった分 (正ほど良い。着順の割合で 0〜1 の差)
   - ap_bias_last: 前走で展開が不利だった度合い (前有利のレースで後ろにいた → 正)
   - ag_last / ag_mean3: 上がり3F のレース内の順位の割合 (0 = 最速)

3. 負かした相手のその後 (op_*)
   前走で一緒に走った馬が、そのレースの後〜今日の前日までにどれだけ好走したか。
   相手がその後に勝っていれば、前走は見た目よりレベルが高かったことになる。
   - op_all  : 前走の相手全体の、その後の3着内率
   - op_beat : 前走で自分が負かした相手の、その後の3着内率
   - op_lost : 前走で自分に先着した相手の、その後の3着内率
   - op_n    : その後の出走数 (少ないと値がぶれる)
"""
import numpy as np
import pandas as pd

NOVEL_FEATURES = ["jc_chose", "jc_dumped", "jc_kept", "jc_up", "jc_gap",
                  "ap_last", "ap_mean3", "ap_best3", "ap_bias_last", "ag_last", "ag_mean3",
                  "op_all", "op_beat", "op_lost", "op_n"]
GROUPS = {"騎手の選択": NOVEL_FEATURES[:5], "展開を差し引いた走り": NOVEL_FEATURES[5:11],
          "負かした相手のその後": NOVEL_FEATURES[11:]}


def _prev(d, col, k=1):
    """馬ごとに k 走前の値 (d は horse_key, date, race_id の順に並んでいること)"""
    return d.groupby("horse_key", sort=False)[col].shift(k)


# ---------- 1. 騎手の選択 ----------
def jockey_choice(d):
    d = d.sort_values(["horse_key", "date", "race_id"])
    d["prev_jockey"] = _prev(d, "jockey")
    d["prev_elo_j"] = _prev(d, "elo_j")
    out = d[["race_id", "um", "horse_key", "jockey", "prev_jockey"]].copy()
    # 同じレースで「前走の騎手 = 今日この騎手」の馬が何頭いるか
    pj = out.dropna(subset=["prev_jockey"])
    cnt = pj.groupby(["race_id", "prev_jockey"]).size().rename("n_prev_rides").reset_index()
    out = out.merge(cnt.rename(columns={"prev_jockey": "jockey"}), on=["race_id", "jockey"], how="left")
    n = out.n_prev_rides.fillna(0)
    kept = (out.jockey == out.prev_jockey)
    # この騎手が前に乗った馬が同じレースにいて (n>=1)、自分の馬はその馬ではない → この馬を選んだ
    out["jc_chose"] = ((n - kept.astype(int)) >= 1).astype(float)
    # 前走の騎手が、同じレースで別の馬に乗っている
    jr = d[["race_id", "jockey"]].drop_duplicates().assign(_ride=1)
    out = out.merge(jr.rename(columns={"jockey": "prev_jockey"}), on=["race_id", "prev_jockey"], how="left")
    out["jc_dumped"] = ((out._ride == 1) & ~kept).astype(float)
    out["jc_kept"] = kept.astype(float)
    out.loc[out.prev_jockey.isna(), ["jc_chose", "jc_dumped", "jc_kept"]] = np.nan  # 初出走
    out = out.merge(d[["race_id", "um", "elo_j", "elo_t", "prev_elo_j"]], on=["race_id", "um"], how="left")
    out["jc_up"] = out.elo_j - out.prev_elo_j
    out["jc_gap"] = out.elo_j - out.elo_t
    return out[["race_id", "um", "jc_chose", "jc_dumped", "jc_kept", "jc_up", "jc_gap"]]


# ---------- 2. 展開を差し引いた走り ----------
def _corner_last(s):
    if not isinstance(s, str) or not s:
        return np.nan
    v = s.split("-")[-1]
    return float(v) if v.isdigit() else np.nan


def pace_adjusted(d, agari_path):
    ag = pd.read_csv(agari_path, dtype={"race_id": str})
    ag["um"] = pd.to_numeric(ag.um, errors="coerce")
    ag["pos"] = ag.corners.map(_corner_last)
    r = d[["race_id", "um", "horse_key", "date", "finish_rank"]].merge(
        ag[["race_id", "um", "pos", "agari"]].drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
    g = r.groupby("race_id")
    n = g.finish_rank.transform("count")
    r["fp"] = (r.finish_rank - 1) / (n - 1).where(n > 1)          # 着順の割合 (0 = 1着)
    r["pp"] = (g.pos.rank(method="average") - 1) / (g.pos.transform("count") - 1).where(g.pos.transform("count") > 1)
    # レース内で 着順の割合 = a + b × 位置の割合 を当てはめる (b > 0 なら前が有利)
    ok = r.fp.notna() & r.pp.notna()
    t = r[ok]
    gg = t.groupby("race_id")
    mx, my = gg.pp.transform("mean"), gg.fp.transform("mean")
    cov = ((t.pp - mx) * (t.fp - my)).groupby(t.race_id).transform("sum")
    var = ((t.pp - mx) ** 2).groupby(t.race_id).transform("sum")
    b = (cov / var.where(var > 0)).clip(-1.5, 1.5)
    exp_fp = my + b * (t.pp - mx)
    r.loc[ok, "ap"] = exp_fp - t.fp                              # 正 = 位置から予想されるより良い着順
    r.loc[ok, "ap_bias"] = b * (t.pp - 0.5)                      # 正 = 展開が不利な位置にいた
    r["ag"] = (g.agari.rank(method="average") - 1) / (g.agari.transform("count") - 1).where(g.agari.transform("count") > 1)
    r = r.sort_values(["horse_key", "date", "race_id"])
    h = r.groupby("horse_key", sort=False)
    sh = lambda c, k=1: h[c].shift(k)  # noqa: E731 (前走以前だけ)
    p1, p2, p3 = sh("ap"), sh("ap", 2), sh("ap", 3)
    stack = pd.concat([p1, p2, p3], axis=1)
    r["ap_last"] = p1
    r["ap_mean3"] = stack.mean(axis=1)
    r["ap_best3"] = stack.max(axis=1)
    r["ap_bias_last"] = sh("ap_bias")
    a1, a2, a3 = sh("ag"), sh("ag", 2), sh("ag", 3)
    r["ag_last"] = a1
    r["ag_mean3"] = pd.concat([a1, a2, a3], axis=1).mean(axis=1)
    return r[["race_id", "um", "ap_last", "ap_mean3", "ap_best3", "ap_bias_last", "ag_last", "ag_mean3"]]


# ---------- 3. 負かした相手のその後 ----------
def opponents_later(d):
    r = d[["race_id", "um", "horse_key", "date", "finish_rank"]].dropna(subset=["horse_key"]).copy()
    r["t3"] = (r.finish_rank <= 3).astype(np.int32)
    # 馬ごと・日ごとの累計 (その日を含む)
    day = r.groupby(["horse_key", "date"]).agg(s=("t3", "size"), w=("t3", "sum")).reset_index()
    day = day.sort_values(["horse_key", "date"])
    day[["cs", "cw"]] = day.groupby("horse_key")[["s", "w"]].cumsum()
    day = day[["horse_key", "date", "cs", "cw"]]

    r = r.sort_values(["horse_key", "date", "race_id"])
    r["prev_race"] = r.groupby("horse_key", sort=False).race_id.shift()
    r["prev_fin"] = r.groupby("horse_key", sort=False).finish_rank.shift()
    q = r.dropna(subset=["prev_race"])[["race_id", "um", "horse_key", "date", "prev_race", "prev_fin"]]
    field = r[["race_id", "horse_key", "date", "finish_rank"]].rename(
        columns={"race_id": "prev_race", "horse_key": "opp", "date": "pdate", "finish_rank": "opp_fin"})
    pairs = q.merge(field, on="prev_race")
    pairs = pairs[pairs.opp != pairs.horse_key]

    def cum_at(df, datecol, strict):
        x = df[["opp", datecol]].rename(columns={"opp": "horse_key", datecol: "date"}).reset_index()
        x = x.sort_values("date")
        m = pd.merge_asof(x, day.sort_values("date"), on="date", by="horse_key",
                          allow_exact_matches=not strict, direction="backward")
        m = m.set_index("index").reindex(df.index)
        return m.cs.fillna(0).values, m.cw.fillna(0).values

    s_t, w_t = cum_at(pairs, "date", strict=True)     # 今日の前日まで
    s_r, w_r = cum_at(pairs, "pdate", strict=False)   # 前走の日まで (その日を含む)
    pairs["ls"] = s_t - s_r
    pairs["lw"] = w_t - w_r
    pairs["beat"] = pairs.opp_fin > pairs.prev_fin
    pairs["lost"] = pairs.opp_fin < pairs.prev_fin
    key = ["race_id", "um"]
    agg = pairs.groupby(key).agg(s=("ls", "sum"), w=("lw", "sum"))
    b = pairs[pairs.beat].groupby(key).agg(sb=("ls", "sum"), wb=("lw", "sum"))
    lo = pairs[pairs.lost].groupby(key).agg(sl=("ls", "sum"), wl=("lw", "sum"))
    o = agg.join(b, how="left").join(lo, how="left").reset_index()
    o["op_all"] = o.w / o.s.where(o.s > 0)
    o["op_beat"] = o.wb / o.sb.where(o.sb > 0)
    o["op_lost"] = o.wl / o.sl.where(o.sl > 0)
    o["op_n"] = o.s
    return o[key + ["op_all", "op_beat", "op_lost", "op_n"]]


def add_novel(df, agari_path):
    d = df.copy()
    d["race_id"] = d.race_id.astype(str)
    d["um"] = pd.to_numeric(d.um, errors="coerce")
    d["date"] = pd.to_datetime(d.date)
    out = df.drop(columns=[c for c in NOVEL_FEATURES if c in df.columns]).copy()
    out["um"] = pd.to_numeric(out.um, errors="coerce")
    for part in (jockey_choice(d), pace_adjusted(d, agari_path), opponents_later(d)):
        out = out.merge(part.drop_duplicates(["race_id", "um"]), on=["race_id", "um"], how="left")
    return out
