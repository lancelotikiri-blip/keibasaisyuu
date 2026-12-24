# -*- coding: utf-8 -*-
"""ラップから推定した「馬の力」(11個)。並行記録のモデル(shadow.py の power)だけが使う。印・買い目・サイトには使わない

  1走ごとの値(コースの過去の平均との差。斤量・当日の馬場の速さ・流れの影響を引いたもの。小さいほど良い)
    w 総合(秒/1600m) / j 末脚の質(流れと自分の前半・中盤から普通に出る上がりとの差) / t 前半3F
  力 = カルマンフィルタで1走ごとに更新した値。はじめはそのクラスの平均で、出走が少ない馬ほど平均に近い。レース前の値だけを使う
  特徴量: K_{w,j,t}(力) と _rel(出走馬の平均との差) _rk(出走馬の中の順位)、Ks_w・Ks_j(推定の不確かさ)

  基準(クラスの水準・斤量の効果・式の係数など)は2018年までのデータで決めて ledger/power_params.json に固定してある。
  検証(experiments/power_ens.py)と同じ条件を保つため、毎週の学習では作り直さない。作り直すとき: python powerfeat.py fit
"""
import json
import sys

import numpy as np
import pandas as pd

import config

NAMES = [f"K_{w}{s}" for w in "wjt" for s in ("", "_rel", "_rk")] + ["Ks_w", "Ks_j"]
FL = ["f1", "f2", "f3"]
_LAPS = {}


def path():
    return config.LEDGER_DIR / "power_params.json"


def _race_laps():
    """レースのハロンラップ {race_id: [秒, …]}。同じ実行内では1回だけ読む"""
    if "r" not in _LAPS:
        c = [f"lap_{i}" for i in range(1, 19)]
        m = pd.read_csv(config.BASE_DIR / "ml_dataset.csv.gz", usecols=["race_id"] + c, dtype={"race_id": str}).drop_duplicates("race_id")
        v = {a[0]: [x for x in a[1:] if x == x] for a in m[["race_id"] + c].itertuples(index=False)}
        p = config.LEDGER_DIR / "race_laps.csv"
        if p.exists():
            q = pd.read_csv(p, dtype=str, encoding="utf-8-sig").dropna(subset=["laps"])
            v.update({a: [float(x) for x in b.split("-")] for a, b in zip(q["race_id"], q["laps"])})
        _LAPS["r"] = v
    return _LAPS["r"]


def _horse_laps():
    if "h" not in _LAPS:
        h = pd.read_csv(config.LEDGER_DIR / "horse_laps.csv.gz", dtype={"race_id": str}, usecols=["race_id", "um", "ten3f", "mid", "agari"])
        h["um"] = h["um"].astype(float)
        _LAPS["h"] = h.drop_duplicates(["race_id", "um"])
    return _LAPS["h"]


def _prev_mean(r, key, cols):
    """レースの表 r(日付順)で、同じ key の前のレースまでの平均。10レース未満は空欄"""
    out = {}
    for c in cols:
        v, h = r[c].fillna(0), r[c].notna().astype(float)
        n = h.groupby(r[key]).cumsum() - h
        out[c] = ((v.groupby(r[key]).cumsum() - v) / n).where(n >= 10)
    return pd.DataFrame(out)


def _runs(d, P, fit):
    """1走ごとの値 _w _j _t。fit=True なら2018年までのデータで基準を決めて P に書く"""
    d = d[["race_id", "um", "date", "venue", "race_no", "surface", "distance", "going", "course_ring", "class_rank", "wt_carried", "horse_key"]].copy()
    d["_i"] = np.arange(len(d))
    d["race_id"], d["um"] = d["race_id"].astype(str), pd.to_numeric(d["um"], errors="coerce").astype(float)
    d = d.merge(_horse_laps(), on=["race_id", "um"], how="left", validate="many_to_one")
    d = d.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True)
    old, km = (d["date"].dt.year <= 2018).to_numpy(), d["distance"].astype(float)

    # レースの表: ラップと、同じコースの過去の平均
    r = d.drop_duplicates("race_id")[["race_id", "date", "venue", "race_no", "surface", "distance", "going", "course_ring"]].copy()
    laps = _race_laps()
    v = [laps.get(i, []) for i in r["race_id"]]
    r["x1"] = [sum(x[:3]) if len(x) >= 5 else np.nan for x in v]                                                    # 前半
    r["x2"] = [np.mean(x[3:-3]) - (sum(x[1:3]) + sum(x[-3:])) / 5 if len(x) >= 7 else np.nan for x in v]             # 中盤の緩み
    r["x3"] = [x[-1] - (x[-2] + x[-3]) / 2 if len(x) >= 5 else np.nan for x in v]                                    # 終いの落ち方
    C, X = ["ten3f", "mid", "agari"], ["x1", "x2", "x3"]
    r = r.merge(d.groupby("race_id")[C].mean(), left_on="race_id", right_index=True, how="left").sort_values(["date", "venue", "race_no"], kind="stable").reset_index(drop=True)
    r["ck"] = r["venue"].astype(str) + r["surface"].astype(str) + r["distance"].fillna(0).astype(int).astype(str) + r["course_ring"].astype(object).fillna("nan").astype(str)
    r["cw"] = r["ck"] + r["going"].isin(["重", "不良", "不"]).astype(str)
    s = _prev_mean(r, "cw", C).fillna(_prev_mean(r, "ck", C))
    r[["s_" + c for c in C]] = s.to_numpy()
    r[X] = r[X] - _prev_mean(r, "ck", X)
    d = d.merge(r[["race_id", "ck"] + X + ["s_" + c for c in C]], on="race_id", how="left", validate="many_to_one")

    # コースの標準との差 → 斤量と当日の馬場の速さを引く
    x = {"t": (d["ten3f"] - d["s_ten3f"]).clip(-5, 5), "a": (d["agari"] - d["s_agari"]).clip(-5, 7), "m": (d["mid"] - d["s_mid"]).clip(-2, 2)}
    share, nm = {"t": 600 / 1600, "a": 600 / 1600, "m": 200 / 1600}, (km - 1200).clip(lower=0) / 200
    tot = lambda z: ((z["t"] + z["a"] + z["m"].fillna(0) * nm) * 1600 / km).clip(-7, 9)
    cls = d["surface"].astype(str) + pd.cut(km, [0, 1400, 1800, 9999], labels=False).astype(str) + "_" + d["class_rank"].astype(str)

    def level(z, name):
        if fit:
            P["level_" + name] = {k: float(q) for k, q in z[old].groupby(cls[old]).mean().dropna().items()}
        return cls.map(P["level_" + name]).astype(float).fillna(0)

    if fit:
        y = tot(x)
        q = pd.DataFrame({"h": d["horse_key"], "y": y, "w": d["wt_carried"].astype(float), "c": level(y, "raw"), "s": d["surface"]})
        g = q.groupby("h", sort=False)
        D = pd.DataFrame({"y": g["y"].diff(), "w": g["w"].diff(), "c": g["c"].diff(), "same": g["s"].shift(1) == q["s"]})[old]
        D = D[D["same"]].dropna()
        P["wt"] = float(np.clip(np.linalg.lstsq(np.column_stack([np.ones(len(D)), D["w"], D["c"]]), D["y"], rcond=None)[0][1], 0, .25))
    dk, var_t = d["date"].dt.strftime("%Y%m%d") + d["venue"].astype(str) + d["surface"].astype(str), 0.0
    for k in x:
        x[k] = x[k] - P["wt"] * (d["wt_carried"].astype(float).fillna(55) - 55) * share[k]
        q = pd.DataFrame({"r": d["race_id"], "k": dk, "v": x[k] - level(x[k], k)}).groupby("r").agg(k=("k", "first"), v=("v", "mean")).dropna().groupby("k")["v"].agg(["sum", "size"])
        z = dk.map(q["sum"] / (q["size"] + 2)).astype(float).fillna(0)
        x[k], var_t = x[k] - z, (z if k == "t" else var_t)
    d["_t"], d["_m"], d["_a"], d["_w"] = x["t"], x["m"], x["a"], tot(x)
    lw = level(d["_w"], "w")

    # 流れ3つ(馬場の速さを引いて、2018年までの標準偏差で割る)
    d["x1"] -= var_t
    if fit:
        P["sd"] = [float(z) for z in d.drop_duplicates("race_id").loc[lambda q: q["date"].dt.year <= 2018, X].std()]
        P["cks"], P["goings"] = sorted(d["ck"].unique()), sorted(d["going"].dropna().unique())
    d[FL] = (d[X] / P["sd"]).clip(-3.5, 3.5).to_numpy()
    d["ckc"] = d["ck"].map({c: i for i, c in enumerate(P["cks"])}).fillna(-1).astype(int)
    d["c_going"] = d["going"].map({c: i for i, c in enumerate(P["goings"])}).fillna(-1).astype(int)
    d["sf"] = (d["surface"] == "芝").astype(int)

    # 末脚の質: 流れと自分の前半・中盤から普通に出る上がりとの差
    import lightgbm as lgb
    V = FL + ["_t", "_m", "distance", "ckc", "sf", "c_going"]
    k = (d["_a"].notna() & d["_t"].notna() & d["f1"].notna()).to_numpy()
    if fit:
        o = k & old
        b = lgb.train(dict(objective="huber", alpha=1.5, learning_rate=.05, num_leaves=31, min_data_in_leaf=500, verbose=-1, num_threads=6, seed=1),
                      lgb.Dataset(d.loc[o, V].astype(float), d.loc[o, "_a"]), 250)
        P["agari_model"] = b.model_to_string()
    b = lgb.Booster(model_str=P["agari_model"])
    d["_j"] = np.nan
    d.loc[k, "_j"] = d.loc[k, "_a"] - b.predict(d.loc[k, V].astype(float))

    # 流れが馬全体に与える影響を引く
    for sf in (0, 1):
        for c in ("_w", "_t"):
            z = (d["sf"].eq(sf) & d[c].notna() & d["f1"].notna()).to_numpy()
            F = d.loc[z, FL].fillna(0).to_numpy()
            A = np.column_stack([np.ones(len(F)), F, F ** 2])
            if fit:
                y = d.loc[z, c].to_numpy() - (lw[z].to_numpy() if c == "_w" else 0)
                P[f"flow{c}{sf}"] = [float(q) for q in np.linalg.lstsq(A[old[z]], y[old[z]], rcond=None)[0]]
            d.loc[z, c] = d.loc[z, c] - A @ np.array(P[f"flow{c}{sf}"])
    d["_c"] = cls
    return d.drop(columns=X)


def _order(d):
    """馬ごと・日付順に並べ、「何走目か」ごとの行番号の組を作る"""
    d = d.sort_values(["horse_key", "date"], kind="stable").reset_index(drop=True)
    k = d.groupby("horse_key").cumcount().to_numpy()
    o, cut = np.argsort(k, kind="stable"), np.r_[0, np.cumsum(np.bincount(k))]
    return d, d["horse_key"].astype("category").cat.codes.to_numpy(), [o[cut[i]:cut[i + 1]] for i in range(len(cut) - 1)]


def _filter(y, prior, dt, h, steps, p):
    """p = log[はじめの分散, 1か月の変化の分散, 1走の誤差の分散] → レース前の力・不確かさ、1走先の予測誤差とその分散"""
    va, q, R = np.exp(p)
    M, S = np.zeros(h.max() + 1), np.zeros(h.max() + 1)
    out, sd, err, sv = np.zeros(len(y)), np.zeros(len(y)), np.full(len(y), np.nan), np.full(len(y), np.nan)
    for i, ix in enumerate(steps):
        a = h[ix]
        if i == 0:
            M[a], S[a] = prior[ix], va
        else:
            S[a] += q * dt[ix]
        out[ix], sd[ix] = M[a], np.sqrt(S[a])
        ix = ix[~np.isnan(y[ix])]
        a = h[ix]
        s, e = S[a] + R, y[ix] - M[a]
        err[ix], sv[ix] = e, s
        K = S[a] / s
        M[a] += K * np.clip(e, -2.5 * np.sqrt(s), 2.5 * np.sqrt(s))
        S[a] -= K * S[a]
    return out, sd, err, sv


def _power(d, P, w, fit):
    d, h, steps = _order(d)
    y, yr = d["_" + w].to_numpy(float), d["date"].dt.year
    if fit:
        o = (yr <= 2018).to_numpy()
        P["prior_" + w] = {k: float(q) for k, q in pd.Series(y[o]).groupby(d["_c"][o].to_numpy()).mean().dropna().items()}
        P["mean_" + w] = float(np.nanmean(y[o]))
    prior = d["_c"].map(P["prior_" + w]).astype(float).fillna(P["mean_" + w]).to_numpy()
    dt = (d.groupby("horse_key")["date"].diff().dt.days.fillna(0).clip(0, 365) / 30).to_numpy()
    if fit:                                            # ばらつきの大きさ: 1走先の予測がよく当たる値を、2018年までの走りで決める
        from scipy.optimize import minimize
        u = np.flatnonzero((d.groupby("horse_key")["date"].transform("min").dt.year <= 2016).to_numpy() & o)
        _, h2, s2 = _order(d.loc[u])
        R0 = np.nanvar(y[o])

        def loss(p):
            _, _, e, s = _filter(y[u], prior[u], dt[u], h2, s2, p)
            g = ~np.isnan(e)
            return float((np.log(s[g]) + np.minimum(e[g] ** 2 / s[g], 9)).mean())
        P["kal_" + w] = [float(q) for q in minimize(loss, np.log([R0 * .4, R0 * .01, R0 * .5]), method="Nelder-Mead", options=dict(maxfev=45)).x]
    m, sd, _, _ = _filter(y, prior, dt, h, steps, np.array(P["kal_" + w]))
    return pd.DataFrame({"K_" + w: m, "Ks_" + w: sd}, index=d["_i"].to_numpy())


def fit(d):
    """d: preprocess.add_features の後 → 固定する基準"""
    P = {}
    x = _runs(d, P, True)
    for w in "wjt":
        _power(x, P, w, True)
    P["fitted_to"] = "2018-12-31"
    return P


def add(d, only=None):
    """d: preprocess.add_features の後(過去のレースをすべて含む) → 11列(行の順番は d と同じ、番号は0から)。
    only: race_id の集まり。そのレースの分だけ計算し、ほかの行は空欄(予想のときに速くするため)"""
    P = json.loads(path().read_text(encoding="utf-8"))
    x = _runs(d, P, False)
    x["horse_key"] = x["horse_key"].astype(object).where(x["horse_key"].notna(), "?" + x["_i"].astype(str))
    rid = d["race_id"].astype(str).reset_index(drop=True)
    if only is not None:
        only = {str(r) for r in only}
        x = x[x["horse_key"].isin(set(x.loc[x["race_id"].isin(only), "horse_key"]))]
    o = pd.DataFrame(index=np.arange(len(d)))
    for w in "wjt":
        o = o.join(_power(x, P, w, False))
    if only is not None:
        o[~rid.isin(only).to_numpy()] = np.nan
    for w in "wjt":
        g = o["K_" + w].groupby(rid)
        o[f"K_{w}_rel"], o[f"K_{w}_rk"] = o["K_" + w] - g.transform("mean"), g.rank(method="min")
    return o[NAMES].astype("float32")


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        import data_loader
        import preprocess
        p = fit(preprocess.add_features(preprocess.filter_rows(data_loader.load_data())))
        path().write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        print("保存", path())
    else:
        sys.exit("使い方: python powerfeat.py fit")
