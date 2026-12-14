"""① 馬の基礎能力 をさらに細かく分け (スピード / 瞬発力 / 持続力 / スタミナ / 安定性 / 実績・格 / 馬体・状態)、
② 条件適性 ③ レース内容 ④ 外部要因 は常に入れたまま、それぞれを抜いた・それだけ足した場合を比べる。

モデルと評価のしかたは ablation4.py と同じ (LightGBM 単勝モデル、オッズなし、2022-2026 のウォークフォワード)。
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402
from ablation4 import GROUPS, YEARS, add_new, metrics, race_norm  # noqa: E402
from flow_backtest import load  # noqa: E402
from novel_features import add_novel  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402

SUB = {
    "スピード": ["h_sf_last", "h_sf3", "h_sf_best5", "h_sf_all", "h_sf3_rel", "h_sf3_rank", "h_tdiff3",
               "h_z_last", "h_z3", "h_z_all",
               "pi_ewm", "pi_last", "pi_mean3", "pi_best5", "pi_field", "pi_ewm_rel", "pi_ewm_rk",
               "pi_best5_rel", "pi_best5_rk", "pi_mean3_rel", "pi_mean3_rk", "pi_vs_field"],
    "瞬発力": ["kk_last", "kk_mean3", "kk_best5"],
    "持続力": ["su_last", "su_mean3", "su_best5"],
    "スタミナ": ["st_maxdist_ratio", "st_long_fp", "st_longer_fp"],
    "安定性": ["ab_pi_std5", "ab_fin_std5"],
    "実績・格": ["h_n", "h_win_rate", "h_top3_rate", "h_last_fin", "h_fin3", "h_class_last", "h_prize_last",
              "class_change", "elo_h", "elo_n", "elo_h_rel", "elo_h_rk"],
    "馬体・状態": ["age", "sex", "color", "birth_region", "body_weight", "bw_change", "bw_vs_avg", "h_rest_days"],
}
OTHER = [g for g in GROUPS if not g.startswith("①")]
S = list(SUB)
CONFIGS = {"全部": S, "① なし (②③④ だけ)": []}
CONFIGS.update({f"{s} を抜く": [x for x in S if x != s] for s in S})
CONFIGS.update({f"{s} だけ足す": [s] for s in S})


def _hist(d, col, how, k=None):
    """馬ごとの、前走までの col の 直前 / 直近 k 走平均 / 直近 k 走の最小 (d は馬・日付順)"""
    g = d.groupby("horse_key", sort=False)[col]
    if how == "last":
        return g.shift()
    if how == "mean":
        return g.transform(lambda s: s.shift().rolling(k, min_periods=1).mean())
    return g.transform(lambda s: s.shift().rolling(k, min_periods=1).min())


def add_ability(df, raw_paths, agari_path):
    """新しい能力の列。どれも「そのレースより前」の自分のレースだけから計算する"""
    d = df.sort_values(["horse_key", "date", "race_id"]).copy()
    raw = pd.concat([pd.read_csv(p, usecols=["race_id", "um", "time_sec"], low_memory=False) for p in raw_paths.split(",")])
    raw = raw.astype({"race_id": str}).drop_duplicates(["race_id", "um"], keep="last")
    ag = pd.read_csv(agari_path, dtype={"race_id": str}, usecols=["race_id", "um", "agari"]).drop_duplicates(["race_id", "um"], keep="last")
    d["um"] = pd.to_numeric(d.um, errors="coerce")
    for t in (raw, ag):
        t["um"] = pd.to_numeric(t.um, errors="coerce")
    idx = d.index
    d = d.merge(raw, on=["race_id", "um"], how="left").merge(ag, on=["race_id", "um"], how="left")
    d.index = idx
    d.loc[(d.agari < 30) | (d.agari > 50), "agari"] = np.nan
    n = d.groupby("race_id").finish_rank.transform("count")
    d["_fp"] = ((d.finish_rank - 1) / (n - 1).where(n > 1)).astype(float)
    # 瞬発力: そのレースの中での上がり3F の順位の割合 (0 = 最速)
    d["_kk"] = d.groupby("race_id").agari.rank(pct=True)
    # 持続力: 上がり3F より前の 200m あたりの速さ と 上がりの 200m あたりの速さ の差 (失速の小ささ) の、レース内の順位の割合 (0 = 一番失速しない)
    pre = (d.time_sec - d.agari) / ((d.distance - 600) / 200)
    d["_decay"] = (d.agari / 3 - pre).where((d.distance > 1000) & (d.time_sec > 0))
    d["_su"] = d.groupby("race_id")._decay.rank(pct=True)
    for c, p in [("_kk", "kk"), ("_su", "su")]:
        d[f"{p}_last"] = _hist(d, c, "last")
        d[f"{p}_mean3"] = _hist(d, c, "mean", 3)
        d[f"{p}_best5"] = _hist(d, c, "min", 5)
    # スタミナ: 3着内に入った最長距離 ÷ 今日の距離、2000m 以上での着順の割合の平均、今日より長い距離での着順の割合の平均
    h = d.groupby("horse_key", sort=False)
    d["_top3d"] = d.distance.where(d.finish_rank <= 3)
    d["st_maxdist_ratio"] = h._top3d.transform(lambda s: s.shift().cummax()) / d.distance
    d["_long"] = d._fp.where(d.distance >= 2000)
    d["st_long_fp"] = h._long.transform(lambda s: s.shift().expanding().mean())
    # 今日より長い距離での成績: 馬ごとに過去の (距離, 着順の割合) を順に見る
    out = np.full(len(d), np.nan)
    hk, dist, fp = d.horse_key.values, d.distance.values, d._fp.values
    start = 0
    for i in range(1, len(d) + 1):
        if i == len(d) or hk[i] != hk[start]:
            for j in range(start + 1, i):
                m = (dist[start:j] > dist[j]) & ~np.isnan(fp[start:j])
                if m.any():
                    out[j] = fp[start:j][m].mean()
            start = i
    d["st_longer_fp"] = out
    keep = sum(SUB.values(), [])
    new = [c for c in keep if c not in df.columns and c in d.columns]
    return df.join(d[new])


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "raw", "agari", "payouts", "params_json", "cache_dir", "out"]:
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    import lightgbm as lgb
    r = json.loads(pathlib.Path(a.params_json).read_text(encoding="utf-8"))
    b = r["best"]
    P = dict(n_estimators=int(r["rounds"]), learning_rate=b["learning_rate"], num_leaves=int(b["num_leaves"]),
             min_child_samples=int(b["min_child_samples"]), colsample_bytree=b["feature_fraction"],
             subsample=b["bagging_fraction"], subsample_freq=1, reg_lambda=b["lambda_l2"],
             reg_alpha=b["lambda_l1"], min_split_gain=b["min_gain_to_split"], verbose=-1)
    cd = pathlib.Path(a.cache_dir)
    cd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = C.load_config(a.config)
    df = load(a, cfg)
    df = add_novel(df, a.agari)
    df = add_new(df, a.raw).reset_index(drop=True)
    df = add_ability(df, a.raw, a.agari)
    df["year"] = df.date.dt.year
    print(f"[info] 読み込み {len(df):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    te_mask = np.isin(df.year.values, YEARS)
    cov = {s: {c: df.loc[te_mask, c].notna().mean() if c in df else None for c in cols} for s, cols in SUB.items()}
    for s, cs in cov.items():
        print(f"[info] {s}: " + ", ".join(f"{c} {v:.0%}" if v is not None else f"{c} 無し" for c, v in cs.items()), flush=True)
    other_cols = [c for g in OTHER for c in GROUPS[g] if c in df.columns]
    sub_cols = {s: [c for c in cols if c in df.columns] for s, cols in SUB.items()}
    allcols = other_cols + sum(sub_cols.values(), [])
    X_all = C.prepare_X(df, allcols)
    y = (df.finish_rank == 1).astype(int).values
    yr = df.year.values

    pmap, races, _ = pay_lookup(a.payouts, df.rename(columns={"finish_rank": "finish"}))
    preds = {}
    for name, ss in CONFIGS.items():
        cols = other_cols + sum((sub_cols[s] for s in ss), [])
        f = cd / f"pred_{hashlib.md5(','.join(sorted(cols)).encode()).hexdigest()[:12]}.csv.gz"
        if f.exists():
            preds[name] = pd.read_csv(f).p.values
            continue
        X = X_all[cols]
        p = np.full(len(df), np.nan)
        for Y in YEARS:
            tr, te = yr < Y, yr == Y
            m = lgb.LGBMClassifier(**P)
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        preds[name] = p
        pd.DataFrame({"p": p}).to_csv(f, index=False)
        print(f"[info] {name} ({len(cols)} 列) ({time.time()-t0:.0f}s)", flush=True)

    te = te_mask & df.race_id.isin(races).values
    base = df.loc[te, ["race_id", "year", "finish_rank", "odds"]].copy()
    base["win"] = (base.finish_rank == 1).astype(int)
    rows, per_race = [], {}
    for name in CONFIGS:
        t = base.copy()
        t["p"] = race_norm(preds[name][te], t.race_id.values)
        t["rk"] = t.groupby("race_id").p.rank(ascending=False, method="first")
        t["pay"] = np.where((t.rk == 1) & (t.win == 1), t.odds * 100, 0.0)
        for Y in YEARS + ["通算"]:
            s = t if Y == "通算" else t[t.year == Y]
            rows.append({"設定": name, "年": Y, **metrics(s)})
        w = t[t.win == 1].set_index("race_id")
        per_race[name] = -np.log(w.p.clip(1e-6))
    R = pd.DataFrame(rows)
    tot = R[R["年"] == "通算"].set_index("設定")
    rng = np.random.default_rng(0)

    def ci(x, ref):
        d = (per_race[x] - per_race[ref]).dropna().values
        bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{d.mean():+.4f} ({lo:+.4f}〜{hi:+.4f})"

    L = ["# ① 馬の基礎能力 を細かく分けた比較", "",
         "- ② 条件適性 ③ レース内容 ④ 外部要因 は常に入れたまま、① の中身だけを抜いたり足したりする",
         "- モデル: LightGBM の単勝モデル (オッズ・人気は使わない)、設定は hp_tune の CMA-ES。2022-2026 のウォークフォワード、数字は5年通算",
         "- 対数損失は勝ち馬に付けた勝率 (レース内で合計1) の −log の平均。小さいほど良い。差の幅はレースごとの差のブートストラップ 95%", "",
         "## 1. 中身と、2022-2026 で値がある割合", "", "| 中身 | 列 (値がある割合) |", "|---|---|"]
    for s, cs in cov.items():
        L.append(f"| {s} | " + ", ".join(f"{c} ({v:.0%})" if v is not None else f"{c} (無し)" for c, v in cs.items()) + " |")
    L += ["", "## 2. 結果", "",
          "| 設定 | 対数損失 | 全部との差 (95% の幅) | ① なしとの差 (95% の幅) | 1位が1着 | 1位が3着内 | 勝ち馬の予想順位 | 単勝1位 回収 |",
          "|---|---|---|---|---|---|---|---|"]
    for name in CONFIGS:
        r_ = tot.loc[name]
        a1 = "–" if name == "全部" else ci(name, "全部")
        a2 = "–" if name.startswith("① なし") else ci(name, "① なし (②③④ だけ)")
        L.append(f"| {name} | {r_['対数損失']:.4f} | {a1} | {a2} | {r_['1位が1着']:.1%} | {r_['1位が3着内']:.1%} | "
                 f"{r_['勝ち馬の予想順位']:.2f} | {r_['単勝1位 回収']:.1%} |")
    L += ["", "## 3. 中身ごとの寄与", "",
          "抜くと悪くなる分 = ほかの中身では代わりがきかない情報。足すと良くなる分 = ②③④ に対してその中身が単独で持ち込む情報。", "",
          "| 中身 | 列数 | 抜くと対数損失が増える分 | 抜くと 1位が1着 が下がる分 | ②③④ に足すと対数損失が減る分 | 足したときの 1位が1着 |",
          "|---|---|---|---|---|---|"]
    for s in S:
        dl = tot.loc[f"{s} を抜く", "対数損失"] - tot.loc["全部", "対数損失"]
        dw = tot.loc["全部", "1位が1着"] - tot.loc[f"{s} を抜く", "1位が1着"]
        ga = tot.loc["① なし (②③④ だけ)", "対数損失"] - tot.loc[f"{s} だけ足す", "対数損失"]
        L.append(f"| {s} | {len(sub_cols[s])} | {dl:+.4f} | {dw*100:+.2f}pt | {ga:+.4f} | {tot.loc[f'{s} だけ足す', '1位が1着']:.1%} |")
    L += ["", "## 4. 年ごとの 1位が1着", "", "| 設定 | " + " | ".join(map(str, YEARS)) + " |", "|---|" + "---|" * len(YEARS)]
    for name in CONFIGS:
        s = R[(R["設定"] == name) & (R["年"] != "通算")]
        L.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in s["1位が1着"]) + " |")
    pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    R.to_csv(pathlib.Path(a.out).with_suffix(".csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
