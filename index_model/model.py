# -*- coding: utf-8 -*-
"""7つの指数から総合予想(1着率・3着内率)を作る。オッズ・人気・血統・調教は使わない

  linear    指数の重み付き合計をレース内 softmax で1着率にする(重みは過去の勝ち馬に合うように決める。式が見える)
  lightgbm  指数と、その元の値・頭数・芝ダ・距離から LightGBM で1着率を出す(組み合わせの効果も使う)
  どちらも3着内率は別に学習し、レース内の合計を3にする

  python -m index_model.model check      # 未来の情報が混ざらないかの点検
  python -m index_model.model backtest   # 2019〜2026年。各年はその年より前だけで学習
  python -m index_model.model train      # 全期間で学習して models/index/model.joblib に保存
  python -m index_model.model predict 202609050411   # 1レースの指数と総合予想(netkeiba の出馬表を読む)
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import data_loader  # noqa: E402
import preprocess  # noqa: E402
import winmodel  # noqa: E402
from index_model import indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
PATH = config.OUTPUT_DIR / "index" / "model.joblib"
IX = list(indices.INDEX)
MAIN = "lightgbm"                # backtest の 2023-24 年で選んだほう(score.py)


def agari():
    return pd.read_csv(config.LEDGER_DIR / "horse_agari.csv", dtype={"race_id": str}, usecols=["race_id", "um", "agari"])


def history():
    return preprocess.filter_rows(data_loader.load_data())


def lin_X(x):
    return np.column_stack([(x[IX].to_numpy(float) - 50) / 10, x["no_hist"]])


def gbm_X(x):
    X = x[IX + indices.RAW + ["no_hist", "field_size", "distance"]].astype(float)
    return X.assign(turf=(x["surface"] == "芝").astype(float))


def fit_linear(x):
    """条件付きロジット: 勝ち馬の対数確率の合計を最大にする重み"""
    X, g = lin_X(x), pd.factorize(x["race_id"])[0]
    w = (x["finish_rank"] == 1).to_numpy(float)
    nr = g.max() + 1

    def f(b):
        s = X @ b
        m = np.full(nr, -np.inf)
        np.maximum.at(m, g, s)
        e = np.exp(s - m[g])
        z = np.bincount(g, e, nr)
        p = e / z[g]
        cnt = np.bincount(g, w, nr)
        return -(w @ np.log(np.maximum(p, 1e-300))) / nr + 1e-4 * b @ b, -(X.T @ (w - cnt[g] * p)) / nr + 2e-4 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def train(d):
    """d: indices.add 済み・日付順。学習70% / 早期終了15% / 温度15%、その後に全期間で作り直す(既存モデルと同じ分け方)"""
    from sklearn.linear_model import LogisticRegression
    tr = d[(d["date"] >= "2016-01-01") & d["finish_rank"].notna()].reset_index(drop=True)
    d1, d2 = tr["date"].iloc[int(len(tr) * 0.70)], tr["date"].iloc[int(len(tr) * 0.85)]
    core, es, cal = tr[tr["date"] < d1], tr[(tr["date"] >= d1) & (tr["date"] < d2)], tr[tr["date"] >= d2]
    z, P = (lambda v: np.zeros(len(v))), winmodel.PARAMS["lightgbm"]
    b = {"coef": fit_linear(tr), "lin3": LogisticRegression(C=100).fit(np.column_stack([lin_X(tr), np.log(tr["field_size"])]), tr["finish_rank"] <= 3)}
    for k, y in (("win", lambda v: (v["finish_rank"] == 1).astype(int)), ("top3", lambda v: (v["finish_rank"] <= 3).astype(int))):
        m, it = winmodel._fit("lightgbm", P, gbm_X(core), y(core), z(core), gbm_X(es), y(es), z(es))
        if k == "win":
            s, grid = winmodel._margin("lightgbm", m, gbm_X(cal)), np.arange(0.5, 2.01, 0.05)
            b["temp"] = float(min(grid, key=lambda t: winmodel.race_nll(winmodel.race_softmax(t * s, cal["race_id"].values), cal)))
        b[k], _ = winmodel._fit("lightgbm", P, gbm_X(tr), y(tr), z(tr), n_iter=max(int(it * 1.1), 30))
    return b


def predict(b, x):
    """→ {モデル名: (1着率, 3着内率)}"""
    rid, n3 = x["race_id"].astype(str).values, lambda p: winmodel._norm_top3(p, rid)
    L = np.column_stack([lin_X(x), np.log(x["field_size"].astype(float))])
    return {"linear": (winmodel.race_softmax(lin_X(x) @ b["coef"], rid), n3(b["lin3"].predict_proba(L)[:, 1])),
            "lightgbm": (winmodel.race_softmax(b["temp"] * winmodel._margin("lightgbm", b["win"], gbm_X(x)), rid), n3(winmodel._sigmoid(winmodel._margin("lightgbm", b["top3"], gbm_X(x)))))}


def check():
    raw, ag = history(), agari()
    a = indices.add(raw, ag)
    cols = IX + indices.RAW + ["no_hist"]
    assert len(a) == len(raw) and np.isfinite(a[IX]).all().all()
    for D in ("2021-05-16", "2023-10-22", "2026-06-07"):
        D = pd.Timestamp(D)
        t = raw[raw["date"] <= D].copy()
        fut = t["date"] >= D
        ids = set(t.loc[fut, "race_id"].astype(str))
        t.loc[fut, ["finish_rank", "time_sec", "time_diff_win"]] = np.nan
        b = indices.add(t, ag[~ag["race_id"].isin(ids)])
        x, y = a[a["date"] == D], b[b["date"] == D]
        assert len(x) and (x["race_id"].values == y["race_id"].values).all() and (x["um"].values == y["um"].values).all()
        print(D.date(), len(x), "頭: 当日以降の結果を消しても同じ =", bool(np.allclose(x[cols], y[cols], equal_nan=True)))
    # 手計算: 枠番と騎手
    r = a[a["date"] == "2023-10-22"].iloc[100]
    p = raw[(raw["date"] < r["date"]) & (raw["date"] >= r["date"] - indices.YEARS) & (raw["venue"] == r["venue"]) & (raw["surface"] == r["surface"])]
    q = p[(p["distance"] == r["distance"]) & (p["wk"] == r["wk"])]
    print("枠番 手計算", round(((q["finish_rank"] <= 3) - np.minimum(3 / q["field_size"], 1)).sum() / (len(q) + 60), 6), "/ 指数の元の値", round(r["raw_waku"], 6))
    s = a[a["date"] >= "2019-01-01"]
    print("過去走の無い馬の割合(年別)", s.groupby(s["date"].dt.year)["no_hist"].mean().round(3).to_dict())
    j = s["jockey"].astype(str).str.replace(r"\s", "", regex=True)
    print("年ごとの騎手の人数", j.groupby(s["date"].dt.year).nunique().to_dict())
    print("元の値の平均(年別)\n" + s.groupby(s["date"].dt.year)[indices.RAW].mean().round(3).to_string())


def backtest():
    t0, res = time.time(), []
    d = indices.add(history(), agari())
    OUT.mkdir(exist_ok=True)
    for y in range(2019, 2027):
        b = train(d[d["date"] < f"{y}-01-01"])
        te = d[(d["date"].dt.year == y) & d["finish_rank"].notna()].reset_index(drop=True)
        o = te[["race_id", "um", "date", "class_rank", "field_size", "odds", "finish_rank", "no_hist", *IX]].copy()
        for k, (w, t) in predict(b, te).items():
            o[f"pw_{k}"], o[f"p3_{k}"] = w, t
        res.append(o)
        print(y, len(o), "重み", dict(zip([*indices.INDEX.values(), "過去走なし"], b["coef"].round(3).tolist())), f"{time.time() - t0:.0f}秒", flush=True)
    pd.concat(res).to_csv(OUT / "backtest.csv.gz", index=False)


def table(b, x):
    """1レース分の指数と総合予想の表(総合の高い順)"""
    w, t = predict(b, x)[MAIN]
    z = np.log(w)
    return pd.DataFrame({"馬番": x["um"].astype(int), "馬名": x["name"], "総合": 50 + 10 * (z - z.mean()) / max(z.std(), 1e-9), **{j: x[i] for i, j in indices.INDEX.items()},
                         "1着率%": w * 100, "3着内率%": t * 100, "過去走": np.where(x["no_hist"] == 1, "なし", "")}).sort_values("総合", ascending=False)


def save(d=None):
    """全期間で学習して保存。.new_cache は GitHub Actions に models/ の保存を頼む印"""
    PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(train(indices.add(history(), agari()) if d is None else d), PATH)
    (config.OUTPUT_DIR / ".new_cache").touch()


def predict_race(rid):
    import harmonize
    import names
    import netkeiba
    import predict_future as pf
    hist, rid = history(), netkeiba.race_id_from(rid)
    if (hist["race_id"].astype(str) == rid).any():                      # 終わったレース: その日より前だけで指数を出す
        al = hist
    else:
        it = pf.fetch_inputs(rid, {})
        al = pd.concat([hist, harmonize.fix(names.canon(pf.build_rows(it["info"], it["horses"], {}), names.build_maps(hist)), hist=hist)], ignore_index=True)
        al["date"] = pd.to_datetime(al["date"])
    x = indices.add(al, agari())
    x = x[x["race_id"].astype(str) == rid].reset_index(drop=True)
    o, r = table(joblib.load(PATH), x), x.iloc[0]
    print(f"{r['date'].date()} {r['venue']}{int(r['race_no'])}R {r['race_name']} {r['surface']}{int(r['distance'])}m\n" + o.round(1).to_string(index=False))
    return o


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.unicode.east_asian_width", True)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "backtest", "train", "predict"])
    ap.add_argument("race", nargs="?")
    a = ap.parse_args()
    if a.cmd == "train":
        save()
        print("保存", PATH)
    elif a.cmd == "predict":
        predict_race(a.race)
    else:
        {"check": check, "backtest": backtest}[a.cmd]()
