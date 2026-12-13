"""外れ方から学ぶ再学習の検証。

「予想1位が馬券外 (4着以下)」と「予想4位以下が馬券内 (3着以内)」を毎年分析し、その結果を使って翌年の予想を変える。
どの年も、その年より前のデータと、その年より前の「予想と結果のずれ」だけを使う (前向き検証)。

1. 年ごとの予想 (2018-2026): その年より前の全データで単勝・複勝モデルを学習し、その年を予想する。
   → 学習に使っていない予想 (OOF) が毎年そろう。これが「過去にモデルがどう外したか」の記録になる。
2. 外れ方の分析: OOF で、予想1位が馬券外になったレース・予想4位以下が馬券内に来た馬の特徴を集計する。
3. 外れ方を使った3つの直し方 (テスト 2022-2026):
   A. ずれの履歴: 馬・騎手・調教師ごとに「過去にモデルの予想より良かった/悪かったか」(実績 − 予想) を前日までで累積し、
      2段目のモデルの特徴量にする。
   B. 補正モデル (2段目): 1段目の予想 (確率・順位・差) と、レース条件・ずれの履歴を入れ、過去年の OOF で
      「本当に3着以内に来るか」「本当に勝つか」を学習し直す。モデルが苦手な条件を学ぶ。
   C. 外れの重み付け: 過去年の OOF で外した馬 (予想1位で馬券外、予想4位以下で馬券内) の重みを上げて、1段目を学習し直す。

  python error_loop.py --config ks_local_feat_fixed2.yaml --raw ... --agari ... --payouts ... --out report.md [--cache oof.csv.gz]
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import common as C  # noqa: E402
from flow_backtest import load  # noqa: E402
from rank_lab import ODDS_COLS  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402
from rating_features import PERF_FEATURES, RATING_FEATURES  # noqa: E402
from venue_features import VENUE_FEATURES  # noqa: E402

OOF_YEARS = list(range(2018, 2027))
TEST_YEARS = list(range(2022, 2027))
CTX = ["field_size", "class_rank", "distance", "h_n", "h_rest_days", "age", "h_dist_diff", "wt_carried",
       "h_last_fin", "h_fin3", "um_rel"]
CTX_CAT = ["going", "surface", "venue", "weather"]
ERR = ["eh_h_top3", "eh_h_win", "eh_h_n", "eh_j_top3", "eh_j_win", "eh_t_top3", "eh_t_win", "eh_dark_h"]


def params(n=400):
    return dict(n_estimators=n, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1)


S1_PARAMS = None  # --params-json で 1段目の設定を差し替える (hp_tune.py の結果)


def fit_pred(X, y, tr, te, w=None, n=400, stage1=False):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(**(S1_PARAMS if stage1 and S1_PARAMS else params(n)))
    m.fit(X[tr], y[tr], sample_weight=None if w is None else w[tr])
    return m.predict_proba(X[te])[:, 1]


def add_rank(d, col, out):
    p = d[col] / d.groupby("race_id")[col].transform("sum")
    d[out + "_p"] = p
    d[out + "_rk"] = p.groupby(d["race_id"]).rank(ascending=False, method="first")
    return d


def err_history(o):
    """OOF の「実績 − 予想」を、馬・騎手・調教師ごとに前日までで累積 (縮約付き平均)。"""
    o = o.sort_values(["date", "race_id", "um"]).reset_index(drop=True)
    o["r_top3"] = (o.finish_rank <= 3).astype(float) - o.p_top3n
    o["r_win"] = (o.finish_rank == 1).astype(float) - o.s1_p
    o["dark"] = ((o.s1_rk >= 4) & (o.finish_rank <= 3)).astype(float)
    for key, pre, k in [("horse_key", "h", 3.0), ("jockey", "j", 50.0), ("trainer", "t", 50.0)]:
        for r in ["r_top3", "r_win"] + (["dark"] if pre == "h" else []):
            day = o.groupby([key, "date"], sort=False)[r].agg(["sum", "count"]).reset_index().sort_values("date")
            g = day.groupby(key)
            day["cs"] = g["sum"].cumsum() - day["sum"]
            day["cn"] = g["count"].cumsum() - day["count"]
            prior = 0.0 if r != "dark" else 0.15
            day["v"] = (day.cs + prior * k) / (day.cn + k)
            name = {"r_top3": f"eh_{pre}_top3", "r_win": f"eh_{pre}_win", "dark": f"eh_dark_{pre}"}[r]
            o = o.merge(day[[key, "date", "v"]].rename(columns={"v": name}), on=[key, "date"], how="left")
            if pre == "h" and r == "r_top3":
                o = o.merge(day[[key, "date", "cn"]].rename(columns={"cn": "eh_h_n"}), on=[key, "date"], how="left")
    return o


def metrics(d, rk_col, pay):
    g = d.assign(rk=d[rk_col])
    top = g[g.rk == 1]
    t3 = g[g.finish_rank <= 3]
    wins = g[g.finish_rank == 1]
    top3set = g[g.rk <= 3]
    n_r = g.race_id.nunique()
    tan = np.mean([pay.get((r, "tansho", str(int(u))), 0) for r, u in zip(top.race_id, top.um)]) / 100
    fuku = np.mean([pay.get((r, "fukusho", str(int(u))), 0) for r, u in zip(top.race_id, top.um)]) / 100
    return {"1位が1着": (top.finish_rank == 1).mean(), "1位が馬券内": (top.finish_rank <= 3).mean(),
            "馬券内のうち4位以下": (t3.rk >= 4).mean(), "上位3頭の馬券内頭数": (top3set.finish_rank <= 3).sum() / n_r,
            "勝ち馬の予想順位": wins.rk.mean(), "単勝1位 回収": tan, "複勝1位 回収": fuku}


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "raw", "agari", "payouts", "out"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--save-preds", default="", help="B の予想 (テスト年) を保存する")
    ap.add_argument("--lam", type=float, default=1.0, help="C の外れの重み (1 + lam)")
    ap.add_argument("--params-json", default="", help="hp_tune.py の結果 (例: hp/cmaes.json)。1段目の設定に使う")
    ap.add_argument("--skip-c", action="store_true", help="C (外れの重み付け) を省く")
    ap.add_argument("--novel", action="store_true", help="novel_features (騎手の選択・展開を差し引いた走り・負かした相手のその後) を1段目に足す")
    a = ap.parse_args()
    if a.params_json:
        import json
        global S1_PARAMS
        r = json.loads(pathlib.Path(a.params_json).read_text(encoding="utf-8"))
        b = r["best"]
        S1_PARAMS = dict(n_estimators=int(r["rounds"]), learning_rate=b["learning_rate"], num_leaves=int(b["num_leaves"]),
                         min_child_samples=int(b["min_child_samples"]), colsample_bytree=b["feature_fraction"],
                         subsample=b["bagging_fraction"], subsample_freq=1, reg_lambda=b["lambda_l2"],
                         reg_alpha=b["lambda_l1"], min_split_gain=b["min_gain_to_split"], verbose=-1)
        print(f"[info] 1段目の設定: {S1_PARAMS}", flush=True)
    t0 = time.time()
    cfg = C.load_config(a.config)
    df = load(a, cfg)
    if a.novel:
        from novel_features import NOVEL_FEATURES, add_novel
        df = add_novel(df, a.agari)
    df["year"] = df.date.dt.year
    print(f"[info] 読み込み {len(df):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    base = [f for f in cfg["features"] if f not in ODDS_COLS and f in df.columns]
    feats = base + RATING_FEATURES + [c for c in PERF_FEATURES + VENUE_FEATURES if c in df]
    if a.novel:
        feats += NOVEL_FEATURES
    X = C.prepare_X(df, feats)
    yw = (df.finish_rank == 1).astype(int).values
    y3 = (df.finish_rank <= 3).astype(int).values
    yr = df.year.values

    # ---- 1. 年ごとの OOF ----
    cp = pathlib.Path(a.cache) if a.cache else None
    keep = ["race_id", "date", "year", "um", "horse_key", "jockey", "trainer", "finish_rank", "odds"] + \
        [c for c in CTX + CTX_CAT if c in df.columns]
    if cp and cp.exists():
        oof = pd.read_csv(cp, dtype={"race_id": str}, parse_dates=["date"], low_memory=False)
    else:
        parts = []
        for Y in OOF_YEARS:
            tr, te = yr < Y, yr == Y
            o = df.loc[te, keep].copy()
            o["s1_win"] = fit_pred(X, yw, tr, te, stage1=True)
            o["s1_top3"] = fit_pred(X, y3, tr, te, stage1=True)
            parts.append(o)
            print(f"[info] OOF {Y} ({time.time()-t0:.0f}s)", flush=True)
        oof = pd.concat(parts, ignore_index=True)
        if cp:
            oof.to_csv(cp, index=False)
    oof = add_rank(oof, "s1_win", "s1")
    n = oof.groupby("race_id").race_id.transform("size")
    oof["p_top3n"] = oof.s1_top3 / oof.groupby("race_id").s1_top3.transform("sum") * np.minimum(3, n)
    oof = err_history(oof)
    print(f"[info] ずれの履歴 ({time.time()-t0:.0f}s)", flush=True)

    pmap, races, _ = pay_lookup(a.payouts, oof.rename(columns={"finish_rank": "finish"}))
    oof = oof[oof.race_id.isin(races)].reset_index(drop=True)

    L = ["# 外れ方から学ぶ再学習の検証", "",
         "- 毎年「その年より前の全データ」で学習したモデルの予想 (OOF, 2018-2026) を作り、外れ方を記録",
         "- 直し方 A/B/C は、テストの年より前の外れ方だけを使う。テスト 2022-2026",
         "- オッズは学習・特徴量に使わない (回収率の計算だけに使う)", ""]

    # ---- 2. 外れ方の分析 (2018-2025) ----
    an = oof[oof.year <= 2025]
    top = an[an.s1_rk == 1].copy()
    top["miss"] = top.finish_rank > 3
    L += ["## 1. 外れ方の分析 (2018-2025 の OOF)", "",
          f"- 予想1位が馬券外 (4着以下): {top.miss.mean():.1%} のレース",
          f"- 馬券内 (3着以内) の馬のうち、予想4位以下だった馬: {(an[an.finish_rank <= 3].s1_rk >= 4).mean():.1%}", "",
          "### 予想1位が馬券外になりやすい条件", "", "| 条件 | 区分 | レース数 | 1位が馬券外 |", "|---|---|---|---|"]

    def seg(name, s, frame, target):
        for k, g in frame.groupby(s, observed=True):
            if len(g) >= 200:
                L.append(f"| {name} | {k} | {len(g)} | {g[target].mean():.1%} |")
    seg("頭数", pd.cut(top.field_size, [0, 10, 13, 16, 18]), top, "miss")
    seg("1位の予想勝率", pd.cut(top.s1_p, [0, .15, .2, .25, .3, .4, 1]), top, "miss")
    seg("クラス", top.class_rank, top, "miss")
    seg("馬場", top.going, top, "miss")
    seg("芝ダ", top.surface, top, "miss")
    seg("1位の馬の出走数", pd.cut(top.h_n, [-1, 0, 2, 5, 10, 200]), top, "miss")
    seg("1位の馬の休養 (日)", pd.cut(top.h_rest_days, [0, 20, 40, 90, 180, 2000]), top, "miss")
    seg("1位の馬の過去のずれ (eh_h_top3)", pd.qcut(top.eh_h_top3, 5, duplicates="drop"), top, "miss")
    lo = an[an.s1_rk >= 4].copy()
    lo["hit"] = lo.finish_rank <= 3
    L += ["", "### 予想4位以下が馬券内に来やすい条件 (予想4位以下の馬だけで集計)", "",
          "| 条件 | 区分 | 頭数 | 馬券内に来た割合 |", "|---|---|---|---|"]
    seg("予想順位", lo.s1_rk.clip(upper=10), lo, "hit")
    seg("その馬の過去のずれ (eh_h_top3)", pd.qcut(lo.eh_h_top3, 5, duplicates="drop"), lo, "hit")
    seg("その馬が過去に穴で来た率 (eh_dark_h)", pd.qcut(lo.eh_dark_h, 5, duplicates="drop"), lo, "hit")
    seg("騎手の過去のずれ (eh_j_top3)", pd.qcut(lo.eh_j_top3, 5, duplicates="drop"), lo, "hit")
    seg("調教師の過去のずれ (eh_t_top3)", pd.qcut(lo.eh_t_top3, 5, duplicates="drop"), lo, "hit")
    seg("出走数", pd.cut(lo.h_n, [-1, 0, 2, 5, 10, 200]), lo, "hit")
    seg("頭数", pd.cut(lo.field_size, [0, 10, 13, 16, 18]), lo, "hit")
    L.append("")

    # ---- 3. 直し方 A/B/C ----
    oc = oof.copy()
    for c in CTX_CAT:
        if c in oc:
            oc[c] = oc[c].astype("category").cat.codes
    oc["s1_logit"] = np.log(oc.s1_p.clip(lower=1e-4) / (1 - oc.s1_p.clip(upper=0.999)))
    oc["s1_top3_logit"] = np.log(oc.p_top3n.clip(1e-4, 0.999) / (1 - oc.p_top3n.clip(1e-4, 0.999)))
    oc["s1_gap"] = oc.s1_p - oc.groupby("race_id").s1_p.transform("max")
    oc["s1_rk_pct"] = (oc.s1_rk - 1) / (oc.groupby("race_id").race_id.transform("size") - 1)
    S1 = ["s1_logit", "s1_top3_logit", "s1_rk", "s1_gap", "s1_rk_pct"]
    sets = {"A: 1段目 + ずれの履歴だけ": S1 + ERR,
            "B: 補正モデル (1段目 + 条件 + ずれの履歴)": S1 + ERR + [c for c in CTX + CTX_CAT if c in oc]}
    res = {"そのまま (1段目)": {}, **{k: {} for k in sets}, "C: 外れの重み付けで再学習": {}}
    saved = []
    for Y in TEST_YEARS:
        te = oc.year == Y
        tr = (oc.year < Y)
        d = oc[te].copy()
        res["そのまま (1段目)"][Y] = metrics(d, "s1_rk", pmap)
        for name, cols in sets.items():
            Xs = oc[cols].astype(float)
            pw = fit_pred(Xs.values, (oc.finish_rank == 1).astype(int).values, tr.values, te.values, n=300)
            p3 = fit_pred(Xs.values, (oc.finish_rank <= 3).astype(int).values, tr.values, te.values, n=300)
            d["s2"] = pw * 0.5 + p3 / np.minimum(3, d.groupby("race_id").race_id.transform("size")) * 0.5
            d = add_rank(d, "s2", "s2")
            res[name][Y] = metrics(d, "s2_rk", pmap)
            if name.startswith("B"):
                saved.append(d[["race_id", "date", "year", "um", "odds", "finish_rank", "s1_p"]].assign(b_win=pw, b_top3=p3))
        if a.skip_c:
            res["C: 外れの重み付けで再学習"][Y] = res["そのまま (1段目)"][Y]
            print(f"[info] テスト {Y} ({time.time()-t0:.0f}s)", flush=True)
            continue
        # C: 過去の OOF で外した馬の重みを上げて 1段目を学習し直す
        w = np.ones(len(df))
        key = oof[oof.year < Y].assign(um=lambda x: x.um.astype(int), race_id=lambda x: x.race_id.astype(str)).set_index(["race_id", "um"])
        miss = key[((key.s1_rk == 1) & (key.finish_rank > 3)) | ((key.s1_rk >= 4) & (key.finish_rank <= 3))].index
        idx = pd.MultiIndex.from_arrays([df.race_id.astype(str), df.um.astype(int)])
        w[idx.isin(miss)] = 1 + a.lam
        trm, tem = yr < Y, yr == Y
        cw = df.loc[tem, ["race_id", "um"]].copy()
        cw["c"] = fit_pred(X, yw, trm, tem, w=w, stage1=True)
        dc = d.drop(columns=[c for c in d.columns if c.startswith("c_")], errors="ignore").merge(
            cw.astype({"race_id": str}), on=["race_id", "um"], how="left")
        dc = add_rank(dc, "c", "c")
        res["C: 外れの重み付けで再学習"][Y] = metrics(dc, "c_rk", pmap)
        print(f"[info] テスト {Y} ({time.time()-t0:.0f}s) 外れとして重みを上げた馬 {len(miss):,}", flush=True)

    if a.save_preds:
        pd.concat(saved).to_csv(a.save_preds, index=False)
    keys = list(next(iter(res.values()))[TEST_YEARS[0]].keys())
    L += ["## 2. 外れ方を使って予想を変えた結果 (テストの年ごと)", ""]
    for k in keys:
        better = "低いほど良い" if k in ("馬券内のうち4位以下", "勝ち馬の予想順位") else "高いほど良い"
        L += [f"### {k} ({better})", "", "| 方法 | " + " | ".join(map(str, TEST_YEARS)) + " | 平均 |",
              "|---|" + "---|" * (len(TEST_YEARS) + 1)]
        for name, r in res.items():
            vals = [r[Y][k] for Y in TEST_YEARS]
            f = (lambda v: f"{v:.2f}") if k in ("上位3頭の馬券内頭数", "勝ち馬の予想順位") else (lambda v: f"{v:.1%}")
            L.append(f"| {name} | " + " | ".join(f(v) for v in vals) + f" | {f(np.mean(vals))} |")
        L.append("")
    pathlib.Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
