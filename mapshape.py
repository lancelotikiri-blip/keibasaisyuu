# -*- coding: utf-8 -*-
"""予想マップ・幾何学マップの「形」: 位置取り x 能力 の図に、馬番・馬場傾向・レースのラップを加えたときの3着以内の来やすさ

  3着以内のなりやすさ(ロジスティック回帰)を、芝ダ x 距離帯ごとに過去のレースから求める。式は掛け算の項の足し算なので、画面でラップを動かすとすぐ計算し直せる
    x 隊列位置(0=最も前 … 1=最も後ろ) / y 能力(レース内 0〜1) / g 馬番(0=最内 … 1=大外)      … x, y は geomap と同じ値
    cp, cg そのコースの傾向(前が残る・内が残る。そのレースより前の平均) / bp, bg その日の馬場傾向(同じ日・場・芝ダのほかのレース)
           どれもプラス = 差し・外が来る。標準偏差で割った値
    w  馬場状態(良=0 稍重=0.5 重・不良=1)
    f1 全体の時計の割に前半が速いか(マイナス=速い) / f2 中盤の緩み(プラス=緩む) / f3 終いの落ち方(プラス=落ちる)   … 同じコース・クラスの平均との差 ÷ 標準偏差
  f と b はレースが終わるまで分からない値。「もしこの流れ・馬場なら」を見るためのもので、印・買い目の確率には使わない

  検証(2026-12-24): 馬番・コースの傾向・ラップは 2023-24年 と 2025-26年 の両方で効果が残った。当日の馬場傾向(bp, bg)と馬場状態(w)は残らなかったので、形には使わない

  python mapshape.py check [表の元のpkl]   効果が別の年でも残るか(〜2022年で学習 → 2023-24年 → 2025-26年)
  python mapshape.py fit   [表の元のpkl]   全期間で求めて ledger/map_shape.json に保存
"""
import json
import sys

import numpy as np
import pandas as pd

import config

BASE = ["x", "y", "x*x", "y*y", "x*y"]
BLOCKS = {
    "gate": ["g", "g*g", "g*x", "g*y"],
    "course": ["cp*x", "cp*y", "cg*g"],
    "going": ["bp*x", "bp*x*x", "bp*y", "bg*g"],
    "wet": ["w*x", "w*y", "w*g"],
    "laps": [f"{f}*{t}" for f in ("f1", "f2", "f3") for t in ("x", "x*x", "y")]           # 馬番との掛け算は入れない(情報を混ぜないため),
}
WET = {"良": 0, "稍": .5, "稍重": .5, "重": 1, "不": 1, "不良": 1}
X = ["x1", "x2", "x3"]


def path():
    return config.LEDGER_DIR / "map_shape.json"


def flow_of(v):
    """ハロンラップ → 前半の速さ(前半3つのラップ − 全体の時計から見たふつうの分)・中盤の緩み・終いの落ち方(秒)。全体の時計の分を引くのは、馬場の速さやクラスと流れを分けるため"""
    if len(v) < 5:
        return [np.nan] * 3
    k = (500 if v[0] < 9 else 600) / (200 * len(v) - (100 if v[0] < 9 else 0))          # 2500m などは最初のラップが100m
    return [sum(v[:3]) - k * sum(v), np.mean(v[3:-3]) - (sum(v[1:3]) + sum(v[-3:])) / 5 if len(v) >= 7 else np.nan, v[-1] - (v[-2] + v[-3]) / 2]


def group(surface, distance):
    return ("芝" if surface == "芝" else "ダ") + ("短" if distance <= 1400 else "中" if distance <= 1800 else "長")


def races(ab):
    """レースごとのラップ・4コーナーの位置と馬番の傾向(コースの過去の平均、その日のほかのレース、同じ開催の前の日まで)"""
    import powerfeat
    d = ab[["race_id", "date", "venue", "race_no", "surface", "distance", "course_ring", "class_rank", "going", "um", "finish_rank", "pos_last_corner"]].copy()
    d["race_id"], d["date"] = d["race_id"].astype(str), pd.to_datetime(d["date"])
    d["um"] = pd.to_numeric(d["um"], errors="coerce").astype(float)
    n = d.groupby("race_id")["um"].transform("size")
    d["g"], d["p4"] = ((d["um"].groupby(d["race_id"]).rank() - 1) / (n - 1).clip(lower=1)), ((d["pos_last_corner"] - 1) / (n - 1).clip(lower=1)).clip(0, 1)
    t = d[d["finish_rank"] <= 3].groupby("race_id").agg(sp=("p4", "mean"), sg=("g", "mean"))
    r = d.drop_duplicates("race_id").drop(columns=["um", "finish_rank", "pos_last_corner", "g", "p4"]).merge(t, left_on="race_id", right_index=True, how="left")
    r = r.sort_values(["date", "venue", "race_no"], kind="stable").reset_index(drop=True)
    laps = powerfeat._race_laps()
    r[X] = [flow_of(laps.get(i, [])) for i in r["race_id"]]
    r["ck"] = r["venue"].astype(str) + r["surface"].astype(str) + r["distance"].fillna(0).astype(int).astype(str) + r["course_ring"].astype(object).fillna("nan").astype(str)
    r["cc"] = r["ck"] + "_" + r["class_rank"].astype(str)
    m = powerfeat._prev_mean(r, "cc", X).fillna(powerfeat._prev_mean(r, "ck", X))
    r[["d1", "d2", "d3"]] = (r[X] - m).to_numpy()
    c = powerfeat._prev_mean(r, "ck", ["sp", "sg"])
    r["cp_"], r["cg_"] = c["sp"] - .33, c["sg"] - .5
    e = pd.DataFrame({"p": r["sp"] - c["sp"], "g": r["sg"] - c["sg"]})
    day = r["date"].dt.strftime("%Y%m%d") + r["venue"].astype(str) + r["surface"].astype(str)
    s, k = e.groupby(day).transform("sum"), e.notna().astype(float).groupby(day).transform("sum")
    o = (s - e.fillna(0)) / (k - e.notna() + 3)                                    # その日のほかのレース(少ないほど0に寄せる)
    r["bp_"], r["bg_"] = o["p"], o["g"]
    # 同じ競馬場・芝ダの、前の日までの8日間(レース前に分かる分)
    q = pd.concat([e.fillna(0), e.notna().add_prefix("n").astype(float), r[["date"]].assign(v=r["venue"].astype(str) + r["surface"].astype(str))], axis=1).groupby(["v", "date"]).sum().reset_index().sort_values("date")
    for a in ("p", "g"):
        w = q.groupby("v").rolling("9D", on="date", closed="left")[[a, "n" + a]].sum().reset_index()
        q = q.merge(pd.DataFrame({"v": w["v"], "date": w["date"], "r" + a: w[a].fillna(0) / (w["n" + a].fillna(0) + 3)}), on=["v", "date"])
    r = r.assign(v=r["venue"].astype(str) + r["surface"].astype(str)).merge(q[["v", "date", "rp", "rg"]], on=["v", "date"], how="left")
    r["w"] = r["going"].map(WET).fillna(0).astype(float)
    r["grp"] = [group(s, k) for s, k in zip(r["surface"], r["distance"].fillna(0))]
    return r


SC = {"cp": "cp_", "cg": "cg_", "bp": "bp_", "bg": "bg_", "f1": "d1", "f2": "d2", "f3": "d3"}


def table(ab, sd=None, upto=None):
    import geomap
    r = races(ab)
    if sd is None:
        o = r if upto is None else r[r["date"].dt.year <= upto]
        sd = {k: float(o[c].clip(*o[c].quantile([.005, .995])).std()) for k, c in SC.items()}
    for k, c in SC.items():
        r[k] = (r[c] / sd[k]).clip(-3, 3).fillna(0)
    d = geomap.prepare(ab)["d"][["race_id", "date", "um", "finish_rank", "gx", "gy", "n_ok"]].rename(columns={"gx": "x", "gy": "y"})
    n = d.groupby("race_id")["um"].transform("size")
    d["g"] = (pd.to_numeric(d["um"], errors="coerce").groupby(d["race_id"]).rank() - 1) / (n - 1).clip(lower=1)
    d["l0"] = np.log((3 / n).clip(upper=.75) / (1 - (3 / n).clip(upper=.75)))
    d["surface_ok"] = d["race_id"].map(r.drop_duplicates("race_id").set_index("race_id")["surface"]).isin(["芝", "ダート"])
    d = d[d["surface_ok"] & d["x"].notna() & (d["n_ok"] >= 5) & (n >= 7)].merge(r[["race_id", "grp", "w"] + list(SC)], on="race_id")
    d["y3"] = (d["finish_rank"] <= 3).astype(int)
    return d, r, sd


def design(d, terms):
    return np.column_stack([d["l0"]] + [np.prod([d[v].to_numpy(float) for v in t.split("*")], axis=0) for t in terms])


def fit_one(d, terms):
    from sklearn.linear_model import LogisticRegression
    A = design(d, terms)
    s = A.std(0) + 1e-9
    m = LogisticRegression(C=.05, max_iter=500).fit(A / s, d["y3"])
    return m.coef_[0] / s, float(m.intercept_[0])


def prob(d, terms, m):
    return 1 / (1 + np.exp(-(design(d, terms) @ m[0] + m[1])))


def check(ab):
    d, r, sd = table(ab, upto=2022)
    d = d[d["finish_rank"].notna()]
    yr = d["date"].dt.year
    print("1標準偏差", {k: round(v, 3) for k, v in sd.items()})
    q = r[(r["date"].dt.year >= 2017) & r["bp_"].notna()]
    print("前の日までの傾向と当日の傾向の相関  前後", round(q["rp"].corr(q["bp_"]), 3), "内外", round(q["rg"].corr(q["bg_"]), 3))
    steps = [("位置x能力", BASE)]
    for k in ("gate", "course", "going", "laps", "wet"):
        steps.append(("+" + {"gate": "馬番", "course": "コースの傾向", "going": "当日の馬場傾向", "laps": "ラップ", "wet": "馬場状態"}[k], steps[-1][1] + BLOCKS[k]))
    P = {n: pd.Series(np.nan, d.index) for n, _ in steps}
    for g, z in d.groupby("grp"):
        tr = z[z["date"].dt.year.between(2016, 2022)]
        for n, t in steps:
            P[n].loc[z.index] = prob(z, t, fit_one(tr, t))
    ll = {n: -(d["y3"] * np.log(p) + (1 - d["y3"]) * np.log(1 - p)) for n, p in P.items()}
    rng = np.random.default_rng(0)
    for a, b in ((2023, 2024), (2025, 2026)):
        k = yr.between(a, b)
        print(f"\n## {a}-{b}  {d.loc[k, 'race_id'].nunique()}レース  位置x能力だけの損失 {ll['位置x能力'][k].mean():.5f}")
        for (n0, _), (n1, _) in zip(steps, steps[1:]):
            f = ll[n1] - ll[n0]
            c = f[k].groupby(d.loc[k, "race_id"]).agg(["sum", "size"]).to_numpy(float)
            bs = [(lambda i: c[i, 0].sum() / c[i, 1].sum())(rng.integers(0, len(c), len(c))) for _ in range(500)]
            by = " ".join(f"{g} {f[k & (d['grp'] == g)].mean():+.5f}" for g in sorted(d["grp"].unique()))
            print(f"  {n1:8s} {f[k].mean():+.5f} [{np.percentile(bs, 2.5):+.5f} {np.percentile(bs, 97.5):+.5f}]  {by}")


USE = ["gate", "course", "laps"]                        # マップに入れる情報(check で効果が2期間とも残ったもの)


def fit(ab):
    """全期間で係数を求める(1つの式で同時に求めるので、各情報の効果はほかの情報の分を含まない)"""
    d, _, sd = table(ab)
    d = d[d["finish_rank"].notna() & (d["date"] >= "2016-01-01")]
    terms = BASE + sum((BLOCKS[k] for k in USE), [])
    out = {"terms": {"base": BASE, **{k: BLOCKS[k] for k in USE}}, "sd": sd, "to": str(d["date"].max().date()), "groups": {}}
    for g, z in d.groupby("grp"):
        c, b = fit_one(z, terms)
        q, i = {"n": int(z["race_id"].nunique()), "l0": float(c[0]), "b": b}, 1
        for k, t in out["terms"].items():
            q[k], i = [round(float(v), 5) for v in c[i:i + len(t)]], i + len(t)
        out["groups"][g] = q
    return out


_R = {}


def race_shape(ab, rid):
    """マップの1レース分。画面はこれだけで計算する。作れないときは None"""
    import powerfeat
    if not path().exists():
        return None
    P = json.loads(path().read_text(encoding="utf-8"))
    if _R.get("id") != id(ab):
        _R.update(id=id(ab), r=races(ab), n=ab.groupby(ab["race_id"].astype(str))["um"].size())
    r, rid = _R["r"], str(rid)
    me = r[r["race_id"] == rid]
    if me.empty or me["grp"].iloc[0] not in P["groups"] or me["surface"].iloc[0] not in ("芝", "ダート"):
        return None
    me, laps, n = me.iloc[0], powerfeat._race_laps(), int(_R["n"][rid])
    past = r[(r["date"] < me["date"]) & r["x1"].notna()]
    for key, src in (("cc", "同じコース・同じクラス"), ("ck", "同じコース")):
        v = [laps[i] for i in past.loc[past[key] == me[key], "race_id"]]
        m = max({len(x) for x in v}, key=[len(x) for x in v].count) if v else 0
        v = [x for x in v if len(x) == m]
        if len(v) >= 10 and m >= 5:
            break
    else:
        return None
    p0, G = min(3 / n, .75), P["groups"][me["grp"]]
    num = lambda z, k=3: None if pd.isna(z) else round(float(z), k)
    return {"terms": P["terms"], "b0": round(G["b"] + G["l0"] * float(np.log(p0 / (1 - p0))), 4), "c": {k: G[k] for k in P["terms"]},
            "lap": [round(float(z), 2) for z in np.mean(v, axis=0)], "lap_n": len(v), "lap_src": src, "sd": [round(P["sd"][f], 3) for f in ("f1", "f2", "f3")],
            "cp": num(np.clip((me["cp_"] if pd.notna(me["cp_"]) else 0) / P["sd"]["cp"], -3, 3)), "cg": num(np.clip((me["cg_"] if pd.notna(me["cg_"]) else 0) / P["sd"]["cg"], -3, 3)),
            "recent": [num(me["rp"]), num(me["rg"])]}


if __name__ == "__main__":
    if len(sys.argv) > 2:
        ab_ = pd.read_pickle(sys.argv[2])
    else:
        import abilitymodel, data_loader, preprocess
        ab_ = abilitymodel.add_features(preprocess.add_features(preprocess.filter_rows(data_loader.load_data())))
    if sys.argv[1] == "check":
        check(ab_)
    else:
        path().write_text(json.dumps(fit(ab_), ensure_ascii=False), encoding="utf-8")
        print("保存", path())
