# -*- coding: utf-8 -*-
"""backtest の採点。結果を見る前に決めたこと
  ・総合予想は linear と lightgbm の2つだけ。2023-24年の勝ち馬の対数損失が小さいほうを使い、2025-26年は採点だけ
  ・比べる相手: 既存のオッズなし勝率予測モデル(experiments/next_out.py の base。同じデータ・同じ年の分け方)と市場(確定オッズ)
  ・既存モデルとの混合の重みは2019-22年で決める(確率 ∝ 既存^a × 総合^b)。2023-26年の差の95%の範囲が0未満なら「足す価値あり」
  ・回収率は、1位の単勝と、3位以内で1着率×確定オッズ>=1.2 の最上位1頭の単勝。選ぶのには使わない
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from index_model.indices import INDEX  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220, "display.max_columns", 40, "display.unicode.east_asian_width", True)
d = pd.read_csv(ROOT / "index_model" / "output" / "backtest.csv.gz", dtype={"race_id": str}, parse_dates=["date"])
e = pd.read_csv(ROOT / "bet_strategy" / "output" / "next_out.csv.gz", dtype={"race_id": str}, usecols=["race_id", "um", "finish_rank", "odds", "pw_base", "p3_base"])
n0 = len(d)
d = d.merge(e, on=["race_id", "um"], suffixes=("", "_e"), validate="1:1")
assert len(d) == n0 == len(e) and (d["finish_rank"] == d["finish_rank_e"]).all() and np.allclose(d["odds"], d["odds_e"], equal_nan=True)
d = d[d["class_rank"] != 0]
ok = d.groupby("race_id").agg(w=("finish_rank", lambda s: (s == 1).sum()), o=("odds", lambda s: s.gt(0).all()))
d = d[d["race_id"].isin(ok.index[(ok["w"] == 1) & ok["o"]])].reset_index(drop=True)
P = ["2019-22", "2023-24", "2025-26"]
d["期"] = pd.cut(d["date"].dt.year, [0, 2022, 2024, 2100], labels=P).astype(str)
d["pw_市場"] = 1 / d["odds"]
d["pw_市場"] /= d.groupby("race_id")["pw_市場"].transform("sum")
W = d["finish_rank"] == 1
G = d["race_id"]
per = d.loc[W, "期"].to_numpy()
late = per != P[0]
rng = np.random.default_rng(0)


def ci(v):
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], [2.5, 97.5])


def pool(x, cols, w):
    s = sum(wi * np.log(x[c].clip(1e-6)) for wi, c in zip(w, cols))
    p = np.exp(s - s.groupby(x["race_id"]).transform("max"))
    return p / p.groupby(x["race_id"]).transform("sum")


tr = d[d["期"] == P[0]]
for nm, cols in (("既存+linear", ["pw_base", "pw_linear"]), ("既存+lightgbm", ["pw_base", "pw_lightgbm"]), ("市場+既存", ["pw_市場", "pw_base"]), ("市場+linear", ["pw_市場", "pw_linear"]), ("市場+lightgbm", ["pw_市場", "pw_lightgbm"])):
    r = minimize(lambda w: -np.log(pool(tr, cols, w)[tr["finish_rank"] == 1]).mean(), [0.7, 0.3], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7})
    d[f"pw_{nm}"] = pool(d, cols, r.x)
    print("混合の重み", nm, r.x.round(3).tolist())
M = ["linear", "lightgbm", "base", "既存+linear", "既存+lightgbm", "市場", "市場+既存", "市場+linear", "市場+lightgbm"]
nll = {k: -np.log(d.loc[W, f"pw_{k}"].clip(1e-6)).to_numpy() for k in M}


def table(f):
    return pd.DataFrame({p: {JA.get(k, k): f(k, p) for k in M} for p in P})


JA = {"base": "既存のオッズなしモデル"}
print("\nレース数", {p: int((per == p).sum()) for p in P})
print("\n■ 勝ち馬の対数損失(小さいほど良い)\n" + table(lambda k, p: nll[k][per == p].mean()).round(4).to_string())
top = {k: d.loc[d.groupby("race_id")[f"pw_{k}"].idxmax()] for k in M}
print("\n■ 1位の勝率%\n" + table(lambda k, p: (top[k].loc[top[k]["期"] == p, "finish_rank"] == 1).mean() * 100).round(1).to_string())
print("\n■ 1位の3着内率%\n" + table(lambda k, p: (top[k].loc[top[k]["期"] == p, "finish_rank"] <= 3).mean() * 100).round(1).to_string())
t3 = d["finish_rank"] <= 3
print("\n■ 3着内率の対数損失")
for k in ("linear", "lightgbm", "base"):
    q = d[f"p3_{k}"].clip(1e-6, 1 - 1e-6)
    print(" ", k, pd.Series(-np.where(t3, np.log(q), np.log(1 - q))).groupby(d["期"]).mean().round(4).to_dict())
print("\n■ 対数損失の差 2023-26年 [95%の範囲](マイナス=左が良い)")
for a, b in (("linear", "base"), ("lightgbm", "base"), ("lightgbm", "linear"), ("既存+linear", "base"), ("既存+lightgbm", "base"), ("市場+lightgbm", "市場"), ("市場+linear", "市場")):
    v = (nll[a] - nll[b])[late]
    c = ci(v)
    print(f"  {a} − {b}: {v.mean():+.4f} [{c[0]:+.4f}〜{c[1]:+.4f}]")
print("\n■ 単勝回収率%(確定オッズ)")
rows = []
for k in M[:5]:
    v12 = d[(d.groupby("race_id")[f"pw_{k}"].rank(ascending=False, method="first") <= 3) & (d[f"pw_{k}"] * d["odds"] >= 1.2)].sort_values(f"pw_{k}", ascending=False).drop_duplicates("race_id")
    for nm, x in (("1位", top[k]), ("期待値1.2", v12)):
        for p in P:
            y = x[x["期"] == p]
            v = np.where(y["finish_rank"] == 1, y["odds"], 0) * 100
            c = ci(v)
            rows.append([JA.get(k, k), nm, p, len(v), (v > 0).mean() * 100, v.mean(), f"{c[0]:.0f}〜{c[1]:.0f}"])
print(pd.DataFrame(rows, columns=["モデル", "買い方", "期", "点数", "的中%", "回収%", "95%"]).round(1).to_string(index=False))
print("\n■ 指数ごとの1位(2023-26年。同じ値が複数なら馬番の若いほう)")
x = d[d["期"] != P[0]]
rows = []
for c, j in INDEX.items():
    y = x.loc[x.groupby("race_id")[c].idxmax()]
    rows.append([j, (y["finish_rank"] == 1).mean() * 100, (y["finish_rank"] <= 3).mean() * 100, np.where(y["finish_rank"] == 1, y["odds"], 0).mean() * 100])
print(pd.DataFrame(rows, columns=["指数", "勝率%", "3着内率%", "単勝回収%"]).round(1).to_string(index=False))
print("\n■ 予想した1着率と実際(2023-26年)")
for k in ("linear", "lightgbm"):
    g = pd.cut(x[f"pw_{k}"], [0, .03, .06, .1, .15, .2, .3, 1])
    print(k, "\n" + x.assign(y=x["finish_rank"] == 1).groupby(g, observed=True).agg(頭=("y", "size"), 予想=(f"pw_{k}", "mean"), 実際=("y", "mean")).round(3).to_string())
