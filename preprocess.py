# -*- coding: utf-8 -*-
"""前処理・特徴量づくり・エンコード・日付での分割

特徴量はすべて『そのレースの発走前に分かる情報』だけで作る。
  - 馬の過去成績・騎手/調教師の成績・同条件の平均タイムは、そのレースより前の行だけから集計(shift/累積和で自分を含めない)
  - 当日のレース結果(上がり、通過順、ラップ、着差など)は一切使わない
"""
import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger("keiba")


# ----------------------------------------------------------------------------
def filter_rows(df):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    n0 = len(d)
    # 競走中止など(発走したが着順なし。単勝オッズがある)は最下位として残す。除くと、中止した馬(人気馬のことも)の分の確率が
    # ほかの馬に回り、検証が甘くなる。出走馬の中での順位などの特徴量も、発走した全頭で作る。取消・除外(オッズなし)は除く
    st = d["status"].astype(object) if "status" in d.columns else pd.Series(np.nan, index=d.index)
    odds = pd.to_numeric(d["odds"], errors="coerce") if "odds" in d.columns else pd.Series(np.nan, index=d.index)
    dnf = d["finish_rank"].isna() & odds.gt(0) & ~st.isin(["取消", "除外", "出走取消", "競走除外"])
    d["dnf"] = dnf.astype(int)
    d = d[(d["time_sec"].notna() & d["finish_rank"].notna()) | dnf]
    last = d.groupby("race_id")["um"].transform("size")
    d["finish_rank"] = d["finish_rank"].where(d["dnf"] == 0, last).astype(d["finish_rank"].dtype)
    log.info("  着順・タイムが数字でない行(取消/除外など)を除外: %s → %s (競走中止 %s 頭は最下位で残す)", f"{n0:,}", f"{len(d):,}", f"{int(d['dnf'].sum()):,}")
    if config.EXCLUDE_JUMP and "is_jump" in d.columns:
        n1 = len(d)
        d = d[d["is_jump"] == 0]
        log.info("  障害レースを除外: %s → %s", f"{n1:,}", f"{len(d):,}")
    d = d[d["surface"].isin(["芝", "ダート"]) | d["surface"].isna()]
    return d.sort_values(["date", "venue", "race_no", "um"]).reset_index(drop=True)


def _excl_cum(d, keys, col):
    """keysごとの『自分より前の行』の累積和(自分は含めない)"""
    return d.groupby(keys, sort=False)[col].cumsum() - d[col]


def _prev_mean(g, col, ks=(1, 2, 3)):
    arr = np.vstack([g[col].shift(k).values for k in ks])
    with np.errstate(all="ignore"):
        return np.nanmean(arr, axis=0)


def add_features(d):
    """基本特徴量 + (USE_HISTORY=True なら)過去成績特徴量を追加"""
    d = d.copy()
    n = d["field_size"].astype(float)
    d["um_rel"] = d["um"] / n
    d["log_odds"] = np.log(d["odds"])
    inv = 1.0 / d["odds"]
    d["mkt_prob"] = inv / inv.groupby(d["race_id"]).transform("sum")
    d["pop_rel"] = (d["popularity"] - 1) / (n - 1)
    d["post_hour"] = pd.to_numeric(d["post_time"].astype(str).str[:2], errors="coerce")
    for c in ("jockey", "trainer", "birth_region", "grade", "apprentice_mark", "color", "course_dir", "course_ring",
              "weather", "going", "venue", "sex", "surface"):
        d[c] = d[c].astype("object").where(d[c].notna(), "NA").astype(str)
    if not config.USE_HISTORY:
        return d

    # --- レース内で標準化した『その走りの速さ』(後のレースの過去成績として使う) ---
    g = d.groupby("race_id")["time_sec"]
    sd = g.transform("std").replace(0, np.nan)
    d["z_speed"] = -(d["time_sec"] - g.transform("mean")) / sd
    d["is_win_"] = (d["finish_rank"] == 1).astype(float)
    d["is_top3_"] = (d["finish_rank"] <= 3).astype(float)
    d["fin_pct"] = (d["finish_rank"] - 1) / (n - 1)
    zf = d["z_speed"].fillna(0.0)
    if "dnf" in d.columns:                            # 競走中止は、そのレースで一番遅かった馬と同じ速さとして数える
        zf = zf.mask(d["dnf"] == 1, d.groupby("race_id")["z_speed"].transform("min").fillna(0.0))
    d["_z0"] = zf

    h = d.groupby("horse_key", sort=False)
    d["h_n"] = h.cumcount()
    nn = d["h_n"].replace(0, np.nan)
    d["h_win_rate"] = _excl_cum(d, "horse_key", "is_win_") / nn
    d["h_top3_rate"] = _excl_cum(d, "horse_key", "is_top3_") / nn
    d["h_last_fin"] = h["fin_pct"].shift(1)
    d["h_fin3"] = _prev_mean(h, "fin_pct")
    d["h_rest_days"] = (d["date"] - h["date"].shift(1)).dt.days
    d["h_z_last"] = h["z_speed"].shift(1)
    d["h_z3"] = _prev_mean(h, "z_speed")
    d["h_z_all"] = _excl_cum(d, "horse_key", "_z0") / nn
    d["h_tdiff3"] = _prev_mean(h, "time_diff_win")
    d["h_dist_diff"] = d["distance"] - h["distance"].shift(1)
    # 同じ芝/ダート・同じ距離帯での過去の速さ
    ks = ["horse_key", "surface"]
    cs = d.groupby(ks, sort=False).cumcount().replace(0, np.nan)
    d["h_surf_z"] = _excl_cum(d, ks, "_z0") / cs
    d["_db"] = (d["distance"] // 400)
    kd = ["horse_key", "_db"]
    cd = d.groupby(kd, sort=False).cumcount().replace(0, np.nan)
    d["h_dist_z"] = _excl_cum(d, kd, "_z0") / cd

    # --- 騎手・調教師(レース単位に集計→累積。同じレースの他馬の結果は使わない) ---
    for key, pre in (("jockey", "j"), ("trainer", "t")):
        agg = d.groupby([key, "date", "race_no", "venue"], sort=False).agg(
            w=("is_win_", "sum"), t3=("is_top3_", "sum"), c=("is_win_", "size")).reset_index()
        agg = agg.sort_values(["date", "venue", "race_no"])
        for c in ("w", "t3", "c"):
            agg["cs_" + c] = agg.groupby(key, sort=False)[c].cumsum() - agg[c]
        m = d[[key, "date", "race_no", "venue"]].merge(
            agg[[key, "date", "race_no", "venue", "cs_w", "cs_t3", "cs_c"]],
            on=[key, "date", "race_no", "venue"], how="left")
        k = 30.0   # 少数サンプルの暴れを抑えるベイズ縮約
        d[pre + "_win"] = ((m["cs_w"] + 0.075 * k) / (m["cs_c"] + k)).values
        d[pre + "_top3"] = ((m["cs_t3"] + 0.22 * k) / (m["cs_c"] + k)).values

    # --- 同じコース条件で過去に出た勝ち時計の平均(距離・馬場でタイムは大きく変わるため強力な基準) ---
    r = d.groupby("race_id", sort=False).agg(
        date=("date", "first"), venue=("venue", "first"), race_no=("race_no", "first"),
        dist=("distance", "first"), surf=("surface", "first"), ring=("course_ring", "first"),
        dirn=("course_dir", "first"), going=("going", "first"), wt=("time_sec", "min")).reset_index()
    r = r.sort_values(["date", "venue", "race_no"]).reset_index(drop=True)
    r["k1"] = r["venue"] + "|" + r["surf"] + "|" + r["dist"].astype(str) + "|" + r["dirn"] + "|" + r["ring"]
    r["k2"] = r["k1"] + "|" + r["going"]
    r["wt0"] = r["wt"].fillna(0.0)          # 未来レース(タイム未確定)でもNaNにならないようにする
    r["has"] = r["wt"].notna().astype(float)
    for k, name in (("k1", "cond_time"), ("k2", "cond_time_g")):
        cs_ = r.groupby(k, sort=False)["wt0"].cumsum() - r["wt0"]
        cn_ = (r.groupby(k, sort=False)["has"].cumsum() - r["has"]).replace(0, np.nan)
        r[name] = cs_ / cn_
    d = d.merge(r[["race_id", "cond_time", "cond_time_g"]], on="race_id", how="left")
    d = d.sort_values(["date", "venue", "race_no", "um"]).reset_index(drop=True)
    d = _speed_index(d, r)
    d = _extra_features(d)
    import pedigree_feat
    d = pedigree_feat.add(d)                    # 血統(父・母父)の特徴量。血統データが無ければNaN
    d = d.sort_values(["date", "venue", "race_no", "um"]).reset_index(drop=True)
    return d


def _race_cum(d, keys, val, prior, k):
    """keys(列名のリスト)ごとに『前のレースまで』の val の累積平均(ベイズ縮約 k)。同じレースの他馬の結果は使わない"""
    agg = d.groupby(keys + ["race_id"], sort=False).agg(s=(val, "sum"), c=(val, "count"), _dt=("date", "first"),
                                                       _vn=("venue", "first"), _rn=("race_no", "first")).reset_index()
    agg = agg.sort_values(["_dt", "_vn", "_rn"])
    agg["cs"] = agg.groupby(keys, sort=False)["s"].cumsum() - agg["s"]
    agg["cc"] = agg.groupby(keys, sort=False)["c"].cumsum() - agg["c"]
    agg["out"] = (agg["cs"] + prior * k) / (agg["cc"] + k)
    m = d[keys + ["race_id"]].merge(agg[keys + ["race_id", "out"]], on=keys + ["race_id"], how="left")
    return m["out"].values


def _speed_index(d, r):
    """走破指数: 同条件の標準タイムとの差を、その日の馬場の速さ(同じ日・同じ競馬場・同じ芝/ダートの先に終わったレースの傾向)で補正し、
    1600m あたりの秒に直したもの(大きいほど速い)。後のレースの『過去の指数』として使う"""
    r = r.copy()
    base = r["cond_time_g"].fillna(r["cond_time"])
    rr = (r["wt"] - base)
    r["rr0"] = rr.fillna(0.0)
    r["rhas"] = rr.notna().astype(float)
    r = r.sort_values(["date", "venue", "race_no"]).reset_index(drop=True)
    g = r.groupby(["date", "venue", "surf"], sort=False)
    cs = g["rr0"].cumsum() - r["rr0"]
    cn = (g["rhas"].cumsum() - r["rhas"]).replace(0, np.nan)
    r["day_variant"] = (cs / cn).clip(-3, 3)
    r["base_time"] = base
    d = d.merge(r[["race_id", "day_variant", "base_time"]], on="race_id", how="left")
    if config.SPEED_FIGURE == "v2":
        import speedfig                          # クラス込みの基準タイム・出走馬から推定した馬場差・斤量(speedfig.py)
        d["_sf"] = speedfig.compute(d)
    else:                                        # 旧方式: 同条件の勝ちタイムの平均との差を、その日の先のレースの傾向で補正
        sf = -(d["time_sec"] - d["base_time"] - d["day_variant"].fillna(0.0)) * 1600.0 / d["distance"]
        d["_sf"] = sf.clip(-6, 3)
    d = d.sort_values(["date", "venue", "race_no", "um"]).reset_index(drop=True)
    h = d.groupby("horse_key", sort=False)
    d["h_sf_last"] = h["_sf"].shift(1)
    d["h_sf3"] = _prev_mean(h, "_sf")
    d["h_sf_best5"] = np.nanmax(np.vstack([h["_sf"].shift(k).values for k in (1, 2, 3, 4, 5)]), axis=0) if len(d) else np.nan
    d["_sf0"] = d["_sf"].fillna(0.0)
    d["_sfh"] = d["_sf"].notna().astype(float)
    cnt = (d.groupby("horse_key", sort=False)["_sfh"].cumsum() - d["_sfh"]).replace(0, np.nan)
    d["h_sf_all"] = (d.groupby("horse_key", sort=False)["_sf0"].cumsum() - d["_sf0"]) / cnt
    # レース内での相対(そのレースの出走馬の中でどれだけ速い実績か)
    gr = d.groupby("race_id")
    d["h_sf3_rel"] = d["h_sf3"] - gr["h_sf3"].transform("mean")
    d["h_sf3_rank"] = gr["h_sf3"].rank(ascending=False, method="min")
    return d


def _extra_features(d):
    """クラス変化・枠順のコース別の偏り・騎手×調教師・脚質(前に行く馬の多さ=展開)"""
    n = d["field_size"].astype(float)
    h = d.groupby("horse_key", sort=False)
    d["h_class_last"] = h["class_rank"].shift(1)
    d["class_change"] = d["class_rank"] - d["h_class_last"]
    d["h_prize_last"] = h["prize_1"].shift(1)
    # 馬体重の長期的な変化
    d["bw_vs_avg"] = d["body_weight"] - h["body_weight"].transform(lambda s: s.shift(1).expanding().mean())
    # 枠順のコース別の偏り: (3着内 − 期待値3/頭数) の累積平均。同じ競馬場・芝ダ・距離・枠
    d["_t3x"] = d["is_top3_"] - np.minimum(3.0 / n, 1.0)
    d["bias_wk"] = _race_cum(d, ["venue", "surface", "distance", "wk"], "_t3x", 0.0, 60.0)
    d["jt_top3"] = _race_cum(d, ["jockey", "trainer"], "_t3x", 0.0, 20.0)
    # 脚質と展開
    d["h_pos1_3"] = _prev_mean(h, "pos_pct_c1")
    d["h_pos4_3"] = _prev_mean(h, "pos_pct_c4")
    d["h_gain3"] = _prev_mean(h, "pos_gain")
    gr = d.groupby("race_id")
    d["n_front"] = (d["h_pos1_3"] < 0.25).groupby(d["race_id"]).transform("sum")
    d["pos1_rank"] = gr["h_pos1_3"].rank(method="min")
    d["pos1_rel"] = d["h_pos1_3"] - gr["h_pos1_3"].transform("mean")
    return d


def feature_names():
    nums = list(config.NUMERIC_FEATURES)
    if config.USE_HISTORY:
        nums += config.HISTORY_FEATURES
    return nums, list(config.CAT_FEATURES)


# ----------------------------------------------------------------------------
class Encoder:
    """学習データだけでカテゴリのコード表を作り、全データに適用する。
    - mode='num'  : XGBoost / LightGBM 用。低カーディナリティ=整数コード、高カーディナリティ=出現頻度
    - mode='cat'  : CatBoost 用。カテゴリは文字列のまま(CatBoostが内部でエンコード)
    """

    def fit(self, train):
        self.nums, self.cats = feature_names()
        self.empty = [c for c in self.nums if c in train and train[c].isna().all()]   # 学習データに値が1つも無い列(血統CSV未作成など)
        self.maps, self.freq = {}, {}
        for c in self.cats:
            if c in config.HIGH_CARD:
                self.freq[c] = train[c].value_counts(normalize=True).to_dict()
            else:
                self.maps[c] = {v: i for i, v in enumerate(sorted(train[c].unique()))}
        return self

    def transform(self, df, mode="num"):
        X = df[self.nums].astype("float64").copy()
        for c in getattr(self, "empty", []):
            X[c] = 0.0
        if mode == "num":
            for c in self.cats:
                if c in self.freq:
                    X[c + "_freq"] = df[c].map(self.freq[c]).fillna(0.0).astype("float64")
                else:
                    X[c] = df[c].map(self.maps[c]).fillna(-1).astype("float64")
        else:
            for c in self.cats:
                X[c] = df[c].astype(str)
        return X

    def cat_columns(self):
        return list(self.cats)


# ----------------------------------------------------------------------------
def split_by_date(d, split_date=None, valid_frac=None):
    """日付で train / test に分け、train の後ろ valid_frac(日付順)を valid(=core の外側)にする"""
    split_date = pd.Timestamp(split_date or config.SPLIT_DATE)
    valid_frac = config.VALID_FRAC if valid_frac is None else valid_frac
    train = d[d["date"] < split_date].reset_index(drop=True)
    test = d[d["date"] >= split_date].reset_index(drop=True)
    if config.MAX_TRAIN_ROWS:
        train = train.tail(int(config.MAX_TRAIN_ROWS)).reset_index(drop=True)
    if test.empty:
        raise ValueError(f"{split_date.date()} 以降のテストデータがありません。2026年分を取り込む(python daily_job.py backfill)か、"
                         "--split-date 2025-01-01 を指定してください")
    cut_date = train["date"].iloc[int(len(train) * (1 - valid_frac))]
    core = train[train["date"] < cut_date].reset_index(drop=True)
    valid = train[train["date"] >= cut_date].reset_index(drop=True)
    log.info("  学習 %s行 (%s〜%s)  うち core %s行 / 検証 %s行(%s〜)  テスト %s行 (%s〜%s)",
             f"{len(train):,}", train["date"].min().date(), train["date"].max().date(),
             f"{len(core):,}", f"{len(valid):,}", cut_date.date(),
             f"{len(test):,}", test["date"].min().date(), test["date"].max().date())
    return train, core, valid, test


def date_folds(train, k):
    """スタッキング用: 日付順に (k+1) 個のチャンクへ。chunk[i] の予測は chunk[:i] で学習したモデルが行う"""
    n = len(train)
    edges = [int(n * i / (k + 1)) for i in range(k + 2)]
    # 同じ日付をまたがないよう調整
    dates = train["date"].values
    for i in range(1, len(edges) - 1):
        e = edges[i]
        while 0 < e < n and dates[e] == dates[e - 1]:
            e += 1
        edges[i] = e
    return [(edges[i], edges[i + 1]) for i in range(k + 1)]
