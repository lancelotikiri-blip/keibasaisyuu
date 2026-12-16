# -*- coding: utf-8 -*-
"""STEP 5・6: 着順モデル・市場補正・オッズ推定の係数を 2019〜2022年だけで決め、2023〜2024年で比べる → params.json

  python bet_strategy/fit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import adapter
import dataset
import order_model as om
from ev import est_odds

PARAMS = Path(__file__).with_name("params.json")
COLS = ["pw", "p3", "q", "finish_rank"]


def year(g):
    return int(str(g["date"].iloc[0])[:4])


def with_blend(A, b):
    v = b["alpha"] * np.log(np.clip(A["pw"], om.EPS, None)) + b["beta"] * np.log(np.clip(A["q"], om.EPS, None))
    e = np.exp(v - np.nanmax(v, axis=1, keepdims=True))
    return {**A, "pc": e / np.nansum(e, axis=1, keepdims=True)}


def win_nll(A, c):
    R = A["finish_rank"]
    ok = (R == 1).sum(1) == 1
    return float(-np.log(np.clip(A[c][ok][np.arange(ok.sum()), (R[ok] == 1).argmax(1)], om.EPS, None)).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    races, pay, log = dataset.load()
    print(log)
    tr, va = [g for g in races if year(g) <= 2022], [g for g in races if 2023 <= year(g) <= 2024]
    A, V = om.pad(tr, COLS), om.pad(va, COLS)
    b = om.fit_blend(A)
    A, V = with_blend(A, b), with_blend(V, b)
    print(f"学習 {len(tr)}レース / 比較 {len(va)}レース\n市場補正: モデル^{b['alpha']:.3f} × 市場^{b['beta']:.3f}")
    print("1着の対数損失(2023-24):", {k: round(win_nll(V, c), 4) for k, c in (("モデル", "pw"), ("市場", "q"), ("補正後", "pc"))})

    rows, best = [], {}
    for lab, c in (("モデルそのまま", "pw"), ("市場補正", "pc"), ("市場だけ", "q")):
        cand = {"普通のPL(Harville)": om.HARVILLE, "2・3着を補正": om.fit_order(A, False, pw=c), "2・3着を補正＋3着内率": om.fit_order(A, True, pw=c)}
        for k, prm in cand.items():
            e2, e3 = om.order_nll(V, prm, pw=c)
            rows.append({"1着率": lab, "着順モデル": k, "2着": e2, "3着": e3, "計": e2 + e3, "選べる": not (c == "q" and "3着内率" in k), **{x: round(v, 3) for x, v in prm.items()}})
            rows[-1]["prm"] = prm
        best[c] = min((r for r in rows if r["1着率"] == lab and r["選べる"]), key=lambda r: r["計"])
    print("\n■ 着順モデルの比較(2着・3着の対数損失、2023-24年、小さいほど正確)\n" + pd.DataFrame(rows).drop(columns=["prm", "選べる"]).round(4).to_string(index=False))
    print("選んだもの:", {k: v["着順モデル"] for k, v in best.items()})
    prm = {"fitted_on": "2019-2022", "blend": b, "order_raw": best["pw"]["prm"], "order_cor": best["pc"]["prm"], "order_mkt": best["q"]["prm"]}

    # 整合性: 着順モデルから出る3着内率と、既存モデルの3着内率・実際の結果
    D = []
    for g in va:
        for lab, p in (("raw", g["pw"].to_numpy()), ("cor", om.blend(g["pw"], g["q"], b))):
            P = om.Probs(g["um"], om.tensor(p, g["p3"].to_numpy(), prm[f"order_{lab}"]))
            D.append(pd.DataFrame({"lab": lab, "pl3": P.top3, "p3": g["p3"], "y": (g["finish_rank"] <= 3).astype(int)}))
    D = pd.concat(D)
    print("\n■ 3着内率の整合性(2023-24年)")
    ll = lambda p, y: float(-(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))).mean())
    for lab, x in D.groupby("lab"):
        print(f"  {lab}: 既存モデルとの平均のずれ {(x.pl3 - x.p3).abs().mean() * 100:.1f}ポイント / 相関 {x.pl3.corr(x.p3):.3f} / 対数損失 着順モデル {ll(x.pl3, x.y):.4f} 既存の3着内率 {ll(x.p3, x.y):.4f}")
        z = x.groupby(pd.cut(x.pl3, [0, .05, .1, .2, .3, .45, .6, 1])).agg(予測=("pl3", "mean"), 実際=("y", "mean"), 頭数=("y", "size"))
        print((z.assign(予測=(z.予測 * 100).round(1), 実際=(z.実際 * 100).round(1))).to_string())

    # オッズの推定: 的中した組の払戻に合わせる
    def hits(gs):
        o = []
        for g in gs:
            P = om.Probs(g["um"], om.tensor(g["q"].to_numpy(), g["p3"].to_numpy(), prm["order_mkt"]))
            o += [(t, P.prob(t, c), v / 100) for (t, c), v in pay[g["race_id"].iloc[0]].items() if t != "tan" and all(u in P.ix for u in c)]
        return pd.DataFrame(o, columns=["t", "p", "o"]).query("p > 0 and o >= 1")
    H, HV = hits(tr), hits(va)
    prm["odds"] = {}
    for t, x in H.groupby("t"):
        bb, a = np.polyfit(np.log(1 / x["p"]), np.log(x["o"]), 1)
        prm["odds"][t] = {"a": float(a), "b": float(bb)}
    prm["odds"]["tan"] = {"a": float(np.log(0.8)), "b": 1.0}
    HV["e"] = [est_odds(p, prm["odds"][t]) for p, t in zip(HV["p"], HV["t"])]
    HV["r"] = HV["o"] / HV["e"]
    print("\n■ 推定オッズの正確さ(2023-24年の的中した組。実際の払戻÷推定)")
    print(HV.groupby("t")["r"].quantile([.1, .25, .5, .75, .9]).unstack().rename(index=adapter.JA).round(2).to_string())

    # 的中した組だけで合わせた偏りを、全組のオッズが残っている日で調べる(12/5〜)
    R, B = [], {g["race_id"].iloc[0]: g for g in races if str(g["date"].iloc[0]) >= "2026-12-05"}
    for f in sorted((adapter.ROOT / "ledger" / "odds_log").glob("*.csv.gz")):
        o = pd.read_csv(f, dtype={"race_id": str, "combo": str})
        o = o[o["ts"] == o.groupby(["race_id", "bet_type"])["ts"].transform("max")]
        for rid, x in o.groupby("race_id"):
            if rid not in B:
                continue
            w = x[x["bet_type"] == "tan"]
            od = dict(zip(w["combo"].astype(int), w["odds"]))
            g = B[rid]
            q = om.market([od.get(u, np.nan) for u in g["um"]])                       # 同じ時刻の単勝オッズから推定する
            if np.isnan(q).any():
                continue
            P = om.Probs(g["um"], om.tensor(q, g["p3"].to_numpy(), prm["order_mkt"]))
            for t, c, v in x.loc[x["bet_type"].isin(["umaren", "sanrenpuku"]), ["bet_type", "combo", "odds"]].itertuples(index=False):
                k = adapter.combo_key(t, c)
                if all(u in P.ix for u in k):
                    R.append((t, est_odds(P.prob(t, k), prm["odds"][t]), v))
    R = pd.DataFrame(R, columns=["t", "e", "o"])
    R["r"], R["帯"] = R["o"] / R["e"], pd.cut(R["e"], [0, 5, 10, 20, 40, 60])
    print("\n■ 全組の実オッズ÷推定(2026年12月。100倍超は記録されないので推定60倍以下だけ)")
    print(R.groupby(["t", "帯"], observed=True)["r"].describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]].round(2).to_string())
    PARAMS.write_text(json.dumps(prm, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n保存:", PARAMS.name, json.dumps(prm["odds"]))


if __name__ == "__main__":
    main()
