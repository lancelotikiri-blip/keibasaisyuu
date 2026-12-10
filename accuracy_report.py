# -*- coding: utf-8 -*-
"""予想した勝率の『精度』を、市場(単勝オッズ)と比べて測る

  入力: 1行=1頭の DataFrame。必要な列: race_id, finish_rank, odds, pw(モデルの勝率)
        あると使う列: popularity(人気), win_return(単勝100円の払戻), p3(3着内率), date
  report(df) → 指標をまとめた dict。print_report(rep) で表示

  指標
    対数損失      勝ち馬に付けた確率の −log のレース平均(小さいほど良い)。市場との差が + ならモデルのほうが正確
    人気帯        1〜3番人気 / 4〜8番人気 / 9番人気以下 ごとの、実際の勝率・予想の平均・市場の平均・対数損失
    確率のずれ    予想勝率を区切り(0〜5%, 5〜10% …)に分け、予想の平均と実際の勝率を比べる
    順位の一致    予想1位の勝率・3着内率、予想上位3頭に勝ち馬がいる率、予想順位と着順の順位相関(レース平均)
    買い方        予想1位を毎レース単勝100円買ったときの回収率(市場の1番人気と比較)
"""
import numpy as np
import pandas as pd

BANDS = [(1, 3, "1〜3番人気"), (4, 8, "4〜8番人気"), (9, 99, "9番人気以下")]
CAL_BINS = [0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.0001]


def prepare(df):
    """市場の勝率(オッズの逆数をレース内で正規化)・人気・順位を付け足す"""
    d = df.dropna(subset=["odds", "pw", "finish_rank"]).copy()
    d = d[d["odds"] > 1.0]
    d["race_id"] = d["race_id"].astype(str)
    inv = 1.0 / d["odds"].astype(float)
    d["pmk"] = inv / inv.groupby(d["race_id"]).transform("sum")
    d["pw"] = d["pw"] / d.groupby("race_id")["pw"].transform("sum")
    d["win"] = (d["finish_rank"] == 1).astype(int)
    d["top3"] = (d["finish_rank"] <= 3).astype(int)
    if "popularity" not in d or d["popularity"].isna().all():
        d["popularity"] = d.groupby("race_id")["odds"].rank(method="first")
    d["rank_m"] = d.groupby("race_id")["pw"].rank(ascending=False, method="first")
    d["rank_k"] = d.groupby("race_id")["pmk"].rank(ascending=False, method="first")
    return d[d.groupby("race_id")["win"].transform("sum") >= 1]


def _nll(d, col):
    w = d[d["win"] == 1]
    return float(-np.log(w[col].clip(lower=1e-6)).groupby(w["race_id"]).mean().mean())


def _bll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _spearman(d, col):
    def one(g):
        if len(g) < 3:
            return np.nan
        return g[col].rank(ascending=False).corr(g["finish_rank"].rank(), method="pearson")
    return float(d.groupby("race_id").apply(one).mean())


def _topk(d, rank_col):
    t1 = d[d[rank_col] == 1]
    nr = d["race_id"].nunique()
    roi = float(t1["win_return"].mean()) if "win_return" in t1 and t1["win_return"].notna().any() else np.nan
    return {"top1_win": float(t1["win"].mean()), "top1_top3": float(t1["top3"].mean()),
            "winner_in_top3": float(d[(d[rank_col] <= 3) & (d["win"] == 1)]["race_id"].nunique() / nr),
            "top1_roi": roi}


def bands(d):
    out = []
    for lo, hi, lab in BANDS:
        g = d[(d["popularity"] >= lo) & (d["popularity"] <= hi)]
        if g.empty:
            continue
        out.append({"band": lab, "horses": int(len(g)), "wins": int(g["win"].sum()), "actual": float(g["win"].mean()),
                    "pred_model": float(g["pw"].mean()), "pred_market": float(g["pmk"].mean()),
                    "ll_model": _bll(g["pw"], g["win"]), "ll_market": _bll(g["pmk"], g["win"]),
                    # 勝った馬に、市場より高い確率を付けていた割合(取りこぼしの少なさ)
                    "winners_model_above_market": float((g.loc[g["win"] == 1, "pw"] > g.loc[g["win"] == 1, "pmk"]).mean()) if g["win"].any() else np.nan,
                    # 市場の1.5倍以上の確率を付けた馬の、実際の勝率と予想の平均(過大評価の確認)
                    "boosted_n": int((g["pw"] >= 1.5 * g["pmk"]).sum()),
                    "boosted_actual": float(g.loc[g["pw"] >= 1.5 * g["pmk"], "win"].mean()) if (g["pw"] >= 1.5 * g["pmk"]).any() else np.nan,
                    "boosted_pred": float(g.loc[g["pw"] >= 1.5 * g["pmk"], "pw"].mean()) if (g["pw"] >= 1.5 * g["pmk"]).any() else np.nan})
    return out


def calibration(d, col):
    c = pd.cut(d[col], CAL_BINS, right=False)
    g = d.groupby(c, observed=True).agg(n=("win", "size"), pred=(col, "mean"), actual=("win", "mean"))
    return [{"bin": f"{iv.left * 100:.0f}〜{min(iv.right, 1) * 100:.0f}%", "n": int(r.n), "pred": float(r.pred), "actual": float(r.actual)}
            for iv, r in g.iterrows()]


def report(df):
    d = prepare(df)
    rep = {"races": int(d["race_id"].nunique()), "horses": int(len(d)),
           "nll_model": _nll(d, "pw"), "nll_market": _nll(d, "pmk"),
           "spearman_model": _spearman(d, "pw"), "spearman_market": _spearman(d, "pmk"),
           "model": _topk(d, "rank_m"), "market": _topk(d, "rank_k"),
           "bands": bands(d), "cal_model": calibration(d, "pw"), "cal_market": calibration(d, "pmk")}
    rep["nll_gain"] = rep["nll_market"] - rep["nll_model"]
    diff = d[(d["rank_m"] == 1) & (d["rank_k"] != 1)]      # 予想1位が1番人気と違うレース
    rep["top1_differs"] = {"races": int(len(diff)), "share": float(len(diff) / rep["races"]), "win": float(diff["win"].mean()) if len(diff) else np.nan,
                           "roi": float(diff["win_return"].mean()) if len(diff) and "win_return" in diff else np.nan}
    if "date" in d:
        y = pd.to_datetime(d["date"]).dt.year
        rep["years"] = [{"year": int(k), "races": int(g["race_id"].nunique()), "nll_model": _nll(g, "pw"), "nll_market": _nll(g, "pmk"),
                         "top1_win_model": float(g.loc[g["rank_m"] == 1, "win"].mean()), "top1_win_market": float(g.loc[g["rank_k"] == 1, "win"].mean()),
                         "top1_roi_model": float(g.loc[g["rank_m"] == 1, "win_return"].mean()) if "win_return" in g else np.nan}
                        for k, g in d.groupby(y)]
    return rep


def print_report(rep):
    p = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.1f}%"
    print(f"レース {rep['races']:,} / 馬 {rep['horses']:,}")
    print(f"対数損失  モデル {rep['nll_model']:.4f}  市場 {rep['nll_market']:.4f}  差 {rep['nll_gain']:+.4f}(+ならモデルが正確)")
    print(f"順位相関  モデル {rep['spearman_model']:.3f}  市場 {rep['spearman_market']:.3f}")
    for k, lab in (("model", "予想1位"), ("market", "1番人気")):
        t = rep[k]
        print(f"{lab}: 勝率 {p(t['top1_win'])} / 3着内 {p(t['top1_top3'])} / 上位3頭に勝ち馬 {p(t['winner_in_top3'])} / 単勝回収率 {t['top1_roi']:.1f}%")
    t = rep["top1_differs"]
    print(f"予想1位が1番人気と違うレース: {t['races']:,} ({p(t['share'])}) 勝率 {p(t['win'])} 回収率 {t['roi']:.1f}%")
    print("人気帯:")
    for b in rep["bands"]:
        print(f"  {b['band']:<8} 馬 {b['horses']:>7,} 実際 {p(b['actual'])} 予想 {p(b['pred_model'])} 市場 {p(b['pred_market'])}"
              f"  損失 モデル {b['ll_model']:.4f} 市場 {b['ll_market']:.4f}  勝ち馬に市場より高い確率 {p(b['winners_model_above_market'])}"
              f"  市場の1.5倍以上: {b['boosted_n']:,}頭 予想 {p(b['boosted_pred'])} 実際 {p(b['boosted_actual'])}")
    print("確率のずれ(予想の区切り: 頭数 / 予想の平均 / 実際の勝率):")
    for m, k in zip(rep["cal_model"], rep["cal_market"]):
        print(f"  {m['bin']:>8}  モデル {m['n']:>7,} {p(m['pred'])} → {p(m['actual'])}   市場 {k['n']:>7,} {p(k['pred'])} → {p(k['actual'])}")
    for y in rep.get("years", []):
        print(f"  {y['year']}: {y['races']:,}R 損失 モデル {y['nll_model']:.4f} 市場 {y['nll_market']:.4f} / 1位勝率 モデル {p(y['top1_win_model'])} 市場 {p(y['top1_win_market'])} / 1位回収率 {y['top1_roi_model']:.1f}%")
