"""競馬場・コースの偏りを加味した特徴量 (オッズ不使用、そのレースより前の結果だけ、更新は翌日から)。

コース = 競馬場 × 芝ダ × 距離
- vf_style_bias : このコースで「その馬の脚質 (前3走の最初のコーナー位置)」が過去にどれだけ得だったか
                  (3着内 − 期待値 3/頭数 の平均, 縮約あり)
- vf_draw_bias  : このコースで内/中/外 (馬番/頭数) が過去にどれだけ得だったか
- vf_front_adv  : このコースの「先行有利度」(前の1/3 の得 − 後ろの1/3 の得)。レース単位の値
- vf_h_venue_fp / vf_h_venue_n : その馬のこの競馬場での平均着順割合 (0=1着, 1=最下位) と出走数
- vf_h_course_fp / vf_h_course_n : 同じコースでの平均着順割合と出走数
- vf_j_venue    : 騎手のこの競馬場での 3着内 − 期待値 の平均 (縮約)
- vf_pi_venue   : パフォーマンス指数のこの競馬場での平均 − 全体平均 (その馬が得意な競馬場か)
"""
import numpy as np
import pandas as pd


def _first_corner(corners, n):
    s = corners.astype("object").where(corners.notna(), "").astype(str).str.split("-")
    first = pd.to_numeric(s.str[0], errors="coerce")
    return ((first - 1) / (n - 1).clip(lower=1)).clip(0, 1)


def _day_cum(d, keys, val, prior=0.0, k=50.0):
    """keys ごとに、前日までの val の縮約平均。同じ日の結果は使わない (前日予想と同じ条件)。"""
    agg = d.groupby(keys + ["date"], sort=False)[val].agg(["sum", "count"]).reset_index().sort_values("date")
    g = agg.groupby(keys, sort=False)
    agg["cs"] = g["sum"].cumsum() - agg["sum"]
    agg["cc"] = g["count"].cumsum() - agg["count"]
    agg["out"] = (agg.cs + prior * k) / (agg.cc + k)
    agg["n"] = agg.cc
    m = d[keys + ["date"]].merge(agg[keys + ["date", "out", "n"]], on=keys + ["date"], how="left")
    return m["out"].values, m["n"].values


def add_venue_features(df, agari_path=None):
    d = df.copy()
    d["_n"] = d.groupby("race_id").race_id.transform("size")
    d["_fp"] = (d.finish_rank - 1) / (d._n - 1).clip(lower=1)
    d["_t3x"] = (d.finish_rank <= 3).astype(float) - np.minimum(3.0 / d._n, 1.0)
    d["_course"] = d.venue.astype(str) + "|" + d.surface.astype(str) + "|" + d.distance.astype(str)
    # そのレースの最初のコーナー位置 (結果。集計にだけ使う)
    if "corners_h" not in d and agari_path:
        a = pd.read_csv(agari_path, encoding="utf-8-sig", dtype={"race_id": str})
        a["um"] = pd.to_numeric(a.um, errors="coerce")
        d["um"] = pd.to_numeric(d.um, errors="coerce")
        d = d.merge(a[["race_id", "um", "corners"]].drop_duplicates(["race_id", "um"]).rename(columns={"corners": "corners_h"}),
                    on=["race_id", "um"], how="left")
    d["_c1"] = _first_corner(d.corners_h, d._n) if "corners_h" in d else np.nan
    d["_sty_now"] = pd.cut(d._c1, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["前", "中", "後"]).astype(str)
    # 馬の脚質 (前3走の平均。当該レースは含めない)
    d = d.sort_values(["date", "race_id"]).reset_index(drop=True)
    if "a_c1p3" in d:  # preprocess で作った「前3走の最初のコーナー位置」をそのまま使う
        d["_c1_prev3"] = d["a_c1p3"]
    else:
        h = d.groupby("horse_key", sort=False)
        d["_c1_prev3"] = h._c1.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    d["_sty_exp"] = pd.cut(d._c1_prev3, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["前", "中", "後"]).astype(str)
    # コース × 脚質 の得 (当該レースの実際の位置で集計し、馬の予想される脚質で引く)
    tab = d[d._sty_now != "nan"][["_course", "_sty_now", "date", "_t3x"]].rename(columns={"_sty_now": "_sty"})
    agg = tab.groupby(["_course", "_sty", "date"])._t3x.agg(["sum", "count"]).reset_index().sort_values("date")
    g = agg.groupby(["_course", "_sty"])
    agg["cs"] = g["sum"].cumsum()
    agg["cc"] = g["count"].cumsum()  # その日を含む累積 → 翌日以降に使うので merge_asof で「前日まで」を取る
    agg["out"] = agg.cs / (agg.cc + 50.0)
    d["vf_style_bias"] = np.nan
    for sty in ["前", "中", "後"]:
        sub = agg[agg._sty == sty][["_course", "date", "out"]].sort_values("date")
        m = (d._sty_exp == sty)
        if not m.any() or sub.empty:
            continue
        left = d.loc[m, ["_course", "date"]].reset_index().sort_values("date")
        mm = pd.merge_asof(left, sub, on="date", by="_course", allow_exact_matches=False)
        d.loc[mm["index"].values, "vf_style_bias"] = mm["out"].values
    # 先行有利度 (レース単位): 前の得 − 後ろの得
    piv = {}
    for sty in ["前", "後"]:
        sub = agg[agg._sty == sty][["_course", "date", "out"]].sort_values("date")
        left = d[["_course", "date"]].reset_index().sort_values("date")
        mm = pd.merge_asof(left, sub, on="date", by="_course", allow_exact_matches=False)
        piv[sty] = pd.Series(mm["out"].values, index=mm["index"].values).reindex(d.index)
    d["vf_front_adv"] = piv["前"] - piv["後"]
    # 枠 (内/中/外)
    d["_draw"] = pd.cut(pd.to_numeric(d.um, errors="coerce") / d._n, [0, 1 / 3, 2 / 3, 1.01], labels=["内", "中", "外"]).astype(str)
    d["vf_draw_bias"], _ = _day_cum(d, ["_course", "_draw"], "_t3x", 0.0, 50.0)
    # 馬 × 競馬場 / コース
    for key, name in [(["horse_key", "venue"], "venue"), (["horse_key", "_course"], "course")]:
        g = d.groupby(key, sort=False)
        cnt = g.cumcount()
        s = g._fp.cumsum() - d._fp
        d[f"vf_h_{name}_n"] = cnt
        d[f"vf_h_{name}_fp"] = (s / cnt.replace(0, np.nan))
    # 騎手 × 競馬場
    d["vf_j_venue"], _ = _day_cum(d, ["jockey", "venue"], "_t3x", 0.0, 30.0)
    # パフォーマンス指数の競馬場別 (pi_last が前走の出来なので、その競馬場での出来を前走ベースで集計)
    if "pi_ewm" in d:
        d["_pi_now"] = d.groupby("horse_key", sort=False).pi_last.shift(-1)  # そのレースの出来 = 次走時点の pi_last
        d["_pv"] = d._pi_now.fillna(0.0)
        d["_pc"] = d._pi_now.notna().astype(float)
        g = d.groupby(["horse_key", "venue"], sort=False)
        s = g._pv.cumsum() - d._pv
        c = g._pc.cumsum() - d._pc
        d["vf_pi_venue"] = s / c.replace(0, np.nan) - d.pi_ewm
    keep = [c for c in d.columns if c.startswith("vf_")]
    # 元の並びに戻す
    return d, keep


VENUE_FEATURES = ["vf_style_bias", "vf_front_adv", "vf_draw_bias", "vf_h_venue_fp", "vf_h_venue_n",
                  "vf_h_course_fp", "vf_h_course_n", "vf_j_venue", "vf_pi_venue"]
