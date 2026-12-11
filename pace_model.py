"""ペース(展開)予測モデル:出走表からレースのラップの形を予測する。

目的変数(レース単位):
  pace_diff = 前半3F - 後半3F (マイナス = 前半が速い = ハイペース)
  first_3f  = 前半3F
  last_3f   = 後半3F(ラップから)
  mid       = 中盤のラップ平均(前半3Fと後半3Fを除いた200mあたり。8ハロン以上のみ)

比べるモデル:
  A  コースの平均だけ(競馬場・芝ダ・距離・内外回り)
  B  レース条件だけ(コース・馬場・クラス・頭数・月 など)
  C  B + 出走馬の構成(逃げ候補・先行馬・まくる馬・騎手の傾向・枠)

使い方:  python pace_model.py            # 2019〜2025年を年ごとに検証
"""
import sys, logging, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb

log = logging.getLogger("keiba")
TARGETS = ["pace_diff", "first_3f", "last_3f", "mid"]
COND = ["course_code", "venue_code", "surf_code", "distance", "ring_code", "dir_code", "going_code",
        "class_rank", "field_size", "month", "age_min", "wt_type_handicap", "fillies_only", "is_2yo"]
COMP = ["lead_sum", "lead_max", "lead_2nd", "n_lead30", "n_lead15", "front_top3", "n_front25", "front_sum",
        "leader_wk", "leader2_wk", "front_wk_mean", "front_inner", "gain_max", "n_gain15", "gain_top3",
        "jk_lead_max", "jk_lead_2nd", "jk_lead_sum", "nohist_frac", "dist_short_front", "pace_hist_front",
        "lead_x_jk_max"]


def _code(s):
    return s.astype("category").cat.codes.astype(int)


def horse_rows(d):
    """各馬の、そのレースより前のレースだけを使った傾向。"""
    d = d[(d.is_jump != 1) & d.surface.isin(["芝", "ダート"])].copy()
    d = d.sort_values(["date", "race_id", "um"]).reset_index(drop=True)
    fs1 = (d.field_size - 1).clip(lower=1)
    d["lead"] = (d.pos_first_corner == 1).astype(float).where(d.pos_first_corner.notna())
    d["front"] = ((d.pos_first_corner - 1) / fs1).where(d.pos_first_corner.notna())
    d["gain"] = ((d.pos_first_corner - d.pos_last_corner) / fs1).where(d.pos_last_corner.notna())
    # レースのペース(コース平均からのズレ)を、その馬が走ったレースの経験として持つ
    key = d.venue.astype(str) + d.surface + d.distance.astype(str)
    d["_pace_rel"] = d.pace_diff - d.groupby(key).pace_diff.transform("mean")
    g = d.groupby("horse_key", sort=False)
    for c, n in [("lead", 5), ("front", 5), ("gain", 5), ("_pace_rel", 5)]:
        d[f"h_{c}"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    d["h_n"] = g.cumcount()
    d["h_prev_dist"] = g.distance.shift(1)
    # 騎手の逃げ率(前日までの累計、少数は全体平均に寄せる)
    jd = d.groupby(["jockey", "date"]).agg(n=("lead", "count"), s=("lead", "sum")).reset_index()
    jd = jd.sort_values(["jockey", "date"])
    jg = jd.groupby("jockey")
    jd["pn"] = jg.n.cumsum() - jd.n
    jd["ps"] = jg.s.cumsum() - jd.s
    m, k = d.lead.mean(), 30
    jd["jk_lead"] = (jd.ps + m * k) / (jd.pn + k)
    d = d.merge(jd[["jockey", "date", "jk_lead"]], on=["jockey", "date"], how="left")
    return d


def _second(s):
    v = np.sort(s.dropna().values)[::-1]
    return v[1] if len(v) > 1 else 0.0


def race_table(d, h=None, rids=None):
    """レース単位の表:条件・出走馬の構成・目的変数。h: horse_rows(d) を作り済みなら渡す。rids: このレースだけ作る"""
    if h is None:
        h = horse_rows(d)
    if rids is not None:
        h = h[h.race_id.astype(str).isin(set(map(str, rids)))]
    lm = h.lead.mean()
    h["lead_f"] = h.h_lead.fillna(lm)
    h["front_f"] = h.h_front.fillna(0.5)
    h["is_front"] = (h.front_f < 0.25).astype(int)
    h["dist_short"] = ((h.h_prev_dist - h.distance) > 0).astype(float).where(h.h_prev_dist.notna())
    g = h.groupby("race_id", sort=False)

    def agg(x):
        lead = x.lead_f.values; order = np.argsort(-lead)
        fr = x[x.is_front == 1]
        top3 = np.sort(x.front_f.values)[:3]
        gain = x.h_gain.dropna()
        jk = x.jk_lead.fillna(lm)
        return pd.Series({
            "lead_sum": lead.sum(), "lead_max": lead[order[0]],
            "lead_2nd": lead[order[1]] if len(lead) > 1 else 0.0,
            "n_lead30": (lead >= .30).sum(), "n_lead15": (lead >= .15).sum(),
            "front_top3": top3.mean(), "n_front25": len(fr), "front_sum": (1 - x.front_f).sum(),
            "leader_wk": x.wk.values[order[0]],
            "leader2_wk": x.wk.values[order[1]] if len(lead) > 1 else np.nan,
            "front_wk_mean": fr.wk.mean() if len(fr) else np.nan,
            "front_inner": (fr.wk <= 4).mean() if len(fr) else np.nan,
            "gain_max": gain.max() if len(gain) else np.nan,
            "n_gain15": (gain >= .15).sum(), "gain_top3": np.sort(gain.values)[::-1][:3].mean() if len(gain) else np.nan,
            "jk_lead_max": jk.max(), "jk_lead_2nd": _second(jk), "jk_lead_sum": jk.sum(),
            "nohist_frac": (x.h_n == 0).mean(),
            "dist_short_front": fr.dist_short.mean() if len(fr) else np.nan,
            "pace_hist_front": fr.h__pace_rel.mean() if len(fr) else np.nan,
            "lead_x_jk_max": (x.lead_f * jk).max(),
        })

    comp = g.apply(agg)
    first = g.first()
    lapc = [f"lap_{i}" for i in range(1, 19) if f"lap_{i}" in first]
    r = first[["date", "venue", "surface", "distance", "course_ring", "course_dir", "going", "class_rank", "field_size",
               "age_min", "wt_type_handicap", "fillies_only", "n_laps", "pace_diff", "first_3f", "last_3f_laps"] + lapc].copy()
    r = r.join(comp)
    r["last_3f"] = r.last_3f_laps
    mid = np.full(len(r), np.nan)
    if len(lapc) == 18:
        laps = r[lapc].values
        nl = r.n_laps.fillna(0).astype(int).values
        for i in range(len(r)):
            if nl[i] >= 8:
                mid[i] = np.nanmean(laps[i, 3:nl[i] - 3])
    r["mid"] = mid
    r["date"] = pd.to_datetime(r.date)
    r["month"] = r.date.dt.month
    r["is_2yo"] = (r.age_min.isna() & (r.date.dt.month >= 6) & (r.class_rank <= 2)).astype(int)
    r["ring"] = r.course_ring.fillna("-")
    r["course"] = r.venue.astype(str) + "_" + r.surface + "_" + r.distance.astype(str) + "_" + r.ring
    for c, s in [("course_code", "course"), ("venue_code", "venue"), ("surf_code", "surface"), ("ring_code", "ring"),
                 ("dir_code", "course_dir"), ("going_code", "going")]:
        r[c] = _code(r[s].fillna("-"))
    return r.reset_index()


PACE_FEATURES = ["pace_pred", "h_front_p", "apt_hi", "apt_sl", "front_x_pace", "apt_x_pace", "lead_compete"]


def horse_pace_rows(d):
    """馬ごとの、ペース別の得意・不得意(そのレースより前だけ)と先行力。
    apt_hi / apt_sl: ハイ/スローのレースでの着順の割合 - ふだんの着順の割合(マイナス = そのペースで得意)"""
    h = horse_rows(d)
    fp = ((h.finish_rank - 1) / (h.field_size - 1).clip(lower=1)).where(h.finish_rank.notna())
    ok = fp.notna().astype(float); v = fp.fillna(0)
    hi = (h._pace_rel <= -1).astype(float) * ok; sl = (h._pace_rel >= 1).astype(float) * ok
    cum = lambda s: s.groupby(h.horse_key).cumsum() - s
    n_all, s_all = cum(ok), cum(v * ok)
    n_hi, s_hi = cum(hi), cum(v * hi)
    n_sl, s_sl = cum(sl), cum(v * sl)
    m, k = 0.5, 2.0
    base = (s_all + m * k) / (n_all + k)
    h["apt_hi"] = ((s_hi + base * k) / (n_hi + k) - base).where(n_all > 0)
    h["apt_sl"] = ((s_sl + base * k) / (n_sl + k) - base).where(n_all > 0)
    h["h_front_p"] = h.h_front
    lm = h.lead.mean()
    lead = h.h_lead.fillna(lm)
    h["lead_compete"] = lead * (lead.groupby(h.race_id).transform("sum") - lead)
    return h[["race_id", "um", "h_front_p", "apt_hi", "apt_sl", "lead_compete"]]


def pace_features(d, pace_pred):
    """d: 馬ごとの行(race_id, um)。pace_pred: race_id → 予測したペース(コース平均との差。マイナス = ハイ)"""
    hp = horse_pace_rows(d)
    hp["race_id"] = hp.race_id.astype(str)
    hp["pace_pred"] = hp.race_id.map(pace_pred)
    p = hp.pace_pred
    hp["front_x_pace"] = (0.5 - hp.h_front_p) * p
    hp["apt_x_pace"] = np.where(p < 0, hp.apt_hi * (-p), hp.apt_sl * p)
    return hp


PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)


def fit(tr, feats, target, rounds=800):
    t = tr.dropna(subset=[target])
    ds = lgb.Dataset(t[feats], t[target], categorical_feature=["course_code"], free_raw_data=False)
    return lgb.train(PARAMS, ds, rounds)


def walk_forward(r, years=range(2019, 2026)):
    rows, imp = [], []
    preds = []
    for y in years:
        tr = r[r.date.dt.year < y]; te = r[r.date.dt.year == y].copy()
        for t in TARGETS:
            ok = te[t].notna()
            base = tr.groupby("course")[t].mean()
            fb = tr.groupby(["surface", "distance"])[t].mean()
            a = te.course.map(base)
            a = a.fillna(pd.Series(list(zip(te.surface, te.distance)), index=te.index).map(fb)).fillna(tr[t].mean())
            mb = fit(tr, COND, t); mc = fit(tr, COND + COMP, t)
            b = mb.predict(te[COND]); c = mc.predict(te[COND + COMP])
            yv = te[t]
            for nm, p in [("A_コース平均", a), ("B_条件", b), ("C_条件+出走馬", c)]:
                e = (yv - p)[ok]
                rows.append(dict(year=y, target=t, model=nm, n=int(ok.sum()), rmse=float(np.sqrt((e ** 2).mean())),
                                 mae=float(e.abs().mean())))
            if t == "pace_diff":
                te["pA"], te["pB"], te["pC"] = a.values, b, c
                imp.append(pd.Series(mc.feature_importance("gain"), index=COND + COMP))
        preds.append(te[["race_id", "date", "course", "field_size", "pace_diff", "pA", "pB", "pC"]])
        log.info("%d 完了", y)
    return pd.DataFrame(rows), pd.concat(preds), pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    d = pd.read_csv("ml_dataset.csv.gz", low_memory=False)
    log.info("レース表を作成中")
    r = race_table(d)
    r.to_pickle(f"{out}/pace_races.pkl")
    log.info("%d レース", len(r))
    res, pr, imp = walk_forward(r)
    res.to_csv(f"{out}/pace_results.csv", index=False)
    pr.to_csv(f"{out}/pace_preds.csv", index=False)
    imp.to_csv(f"{out}/pace_importance.csv")
    s = res.groupby(["target", "model"]).apply(lambda x: pd.Series({
        "rmse": np.sqrt((x.rmse ** 2 * x.n).sum() / x.n.sum()), "mae": (x.mae * x.n).sum() / x.n.sum()})).round(3)
    print(s)
    print(imp.head(15).round(0))
