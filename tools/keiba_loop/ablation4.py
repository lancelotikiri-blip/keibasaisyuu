"""特徴量を4つの要素 (① 馬の基礎能力 / ② 条件適性 / ③ レース内容 / ④ 外部要因) に分け、1つのモデルで評価したあと、
要素ごとに抜いた・その要素だけ・順に足した場合を比べて、各要素がどれだけ効いているかを確かめる。

- モデル: LightGBM の単勝モデル (1段目、hp_tune の CMA-ES の設定)。オッズ・人気は使わない
- 評価: 2022-2026 を1年ずつ、その年より前の全データで学習して予想 (ウォークフォワード)
- 指標: 勝ち馬の対数損失 (レース内で合計1にした勝率)、1位が1着、勝ち馬の予想順位、1位が3着内、単勝1位の回収率
- 差の幅: 全部入りとの差を、レースごとの差のブートストラップで 95% の幅にする

python ablation4.py --config <yaml> --raw ... --agari ... --payouts ... --params-json hp/cmaes.json --cache-dir <dir> --out report.md
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402
from flow_backtest import load  # noqa: E402
from novel_features import add_novel  # noqa: E402
from rank_roi import pay_lookup  # noqa: E402

# ---------- 4つの要素 ----------
GROUPS = {
    "① 基礎能力": [
        # スピード (走破タイム・指数)
        "h_sf_last", "h_sf3", "h_sf_best5", "h_sf_all", "h_sf3_rel", "h_sf3_rank", "h_tdiff3",
        "pi_ewm", "pi_last", "pi_mean3", "pi_best5", "pi_field", "pi_ewm_rel", "pi_ewm_rk",
        "pi_best5_rel", "pi_best5_rk", "pi_mean3_rel", "pi_mean3_rk", "pi_vs_field",
        # 実績・強さ
        "h_n", "h_win_rate", "h_top3_rate", "h_last_fin", "h_fin3", "h_z_last", "h_z3", "h_z_all",
        "h_class_last", "h_prize_last", "class_change", "elo_h", "elo_n", "elo_h_rel", "elo_h_rk",
        # 安定性 (新規)
        "ab_pi_std5", "ab_fin_std5",
        # 馬そのもの・状態
        "age", "sex", "color", "birth_region", "body_weight", "bw_change", "bw_vs_avg", "h_rest_days",
    ],
    "② 条件適性": [
        "h_surf_z", "h_dist_z", "h_dist_diff", "elo_hs", "elo_hs_rel", "elo_hs_rk",
        "vf_h_venue_fp", "vf_h_venue_n", "vf_h_course_fp", "vf_h_course_n", "vf_pi_venue",
        # 新規: 馬場 (良 / 道悪)・季節・距離帯・芝ダ・競馬場 ごとの、全体と比べた着順の良さ
        "apt_going", "apt_season", "apt_distband", "apt_surface", "apt_venue",
    ],
    "③ レース内容": [
        "h_pos1_3", "h_pos4_3", "h_gain3",
        "ap_last", "ap_mean3", "ap_best3", "ap_bias_last", "ag_last", "ag_mean3",
        "op_all", "op_beat", "op_lost", "op_n",
        # 新規: 前走のペース (前半−後半) と、前半が速いレースでの着順
        "rc_pace_last", "rc_fastpace_fp",
    ],
    "④ 外部要因": [
        # 騎手・厩舎
        "jockey", "j_win", "j_top3", "elo_j", "elo_j_rel", "apprentice_mark", "trainer", "t_win", "t_top3",
        "elo_t", "elo_jt", "jt_top3", "vf_j_venue", "jc_chose", "jc_dumped", "jc_kept", "jc_up", "jc_gap",
        # 枠順
        "wk", "um", "um_rel", "bias_wk", "vf_draw_bias",
        # 展開 (メンバーとの位置関係)
        "n_front", "pos1_rank", "pos1_rel", "vf_style_bias", "vf_front_adv",
        # 当日の馬場
        "going", "weather", "day_variant", "cond_time", "cond_time_g",
        # 競走条件
        "field_size", "distance", "surface", "venue", "course_dir", "course_ring", "class_rank", "prize_1",
        "age_min", "age_up", "fillies_only", "wt_type_handicap", "grade", "wt_carried", "wt_base",
        "wt_reduction", "blinker", "month", "kaisai_day", "race_no", "post_hour",
    ],
}
G = list(GROUPS)
CONFIGS = {"全部": G}
CONFIGS.update({f"{g} を抜く": [x for x in G if x != g] for g in G})
CONFIGS.update({f"{g} だけ": [g] for g in G})
CONFIGS.update({"①+②": G[:2], "①+②+③": G[:3]})
YEARS = [2022, 2023, 2024, 2025, 2026]


# ---------- 新しく足す特徴量 ----------
def _cum_mean(d, key, val):
    """馬ごと × key ごとに、前走までの val の合計と回数 (今日の行は含めない)"""
    g = d.groupby(["horse_key"] + ([key] if key else []), sort=False)[val]
    s = g.cumsum() - d[val].fillna(0)
    n = g.cumcount()
    return s, n


def add_new(df, raw_paths):
    d = df.sort_values(["horse_key", "date", "race_id"]).copy()
    n = d.groupby("race_id").finish_rank.transform("count")
    d["_fp"] = ((d.finish_rank - 1) / (n - 1).where(n > 1)).astype(float)
    d["_fp0"] = d._fp.fillna(0.5)
    h = d.groupby("horse_key", sort=False)
    # 安定性: 直近5走の 出来 (pi_last は前走の出来) と着順の割合 のばらつき
    d["ab_pi_std5"] = h.pi_last.transform(lambda s: s.rolling(5, min_periods=3).std())
    d["ab_fin_std5"] = h._fp.transform(lambda s: s.shift().rolling(5, min_periods=3).std())
    # 条件適性: 同じ条件での着順の割合の平均 と 全体の平均 の差 (正 = その条件で良い)。回数が少ないと 0 に寄せる
    d["_going"] = np.where(d.going.astype(str).str.contains("稍|重|不"), "wet", "dry")
    d["_season"] = ((pd.to_datetime(d.date).dt.month % 12) // 3).astype(str)
    d["_distband"] = pd.cut(d.distance, [0, 1400, 1800, 2200, 9999], labels=["s", "m", "i", "l"]).astype(str)
    s_all, n_all = _cum_mean(d, None, "_fp0")
    m_all = s_all / n_all.where(n_all > 0)
    for name, key in [("apt_going", "_going"), ("apt_season", "_season"), ("apt_distband", "_distband"),
                      ("apt_surface", "surface"), ("apt_venue", "venue")]:
        s, k = _cum_mean(d, key, "_fp0")
        shr = (s + 2 * m_all.fillna(0.5)) / (k + 2)
        d[name] = (m_all - shr).where(n_all > 0)
    # レース内容: 前走のペース (前半−後半、正 = 前半が速い) と、前半が速かったレースでの着順の割合
    raw = pd.concat([pd.read_csv(p, usecols=lambda c: c in ("race_id", "pace_diff"), low_memory=False)
                     for p in raw_paths.split(",")])
    if "pace_diff" in raw:
        pdm = raw.astype({"race_id": str}).drop_duplicates("race_id", keep="last").set_index("race_id").pace_diff
        d["_pace"] = d.race_id.map(pdm)
    else:
        d["_pace"] = np.nan
    d["rc_pace_last"] = h._pace.shift()
    # 「速いペース」の境目は、その年より前の年だけで決める (2015 年はその年の値)
    yy = pd.to_datetime(d.date).dt.year
    qy = {y: d.loc[(yy < y) if (yy < y).any() else (yy == y), "_pace"].quantile(0.7) for y in sorted(yy.unique())}
    q = yy.map(qy)
    d["_fast"] = np.where(d._pace >= q, "fast", "other")
    # 前半が速かったレースだけの、着順の割合の平均 (前走まで)
    fast_only = d.assign(_v=np.where(d._fast == "fast", d._fp0, np.nan))
    cs = fast_only.groupby("horse_key", sort=False)._v.transform(lambda s: s.shift().expanding().mean())
    d["rc_fastpace_fp"] = cs
    return d.drop(columns=[c for c in d.columns if c.startswith("_")]).sort_index()


# ---------- 評価 ----------
def race_norm(p, rid):
    return p / pd.Series(p).groupby(rid).transform("sum").values


def metrics(t):
    """t: race_id, p (レース内で合計1), win, finish_rank, pay (単勝1位の払戻 or 0)"""
    t = t.copy()
    t["rk"] = t.groupby("race_id").p.rank(ascending=False, method="first")
    w = t[t.win == 1]
    top = t[t.rk == 1]
    return {"対数損失": -np.log(w.p.clip(1e-6)).mean(), "1位が1着": top.win.mean(), "1位が3着内": (top.finish_rank <= 3).mean(),
            "勝ち馬の予想順位": w.rk.mean(), "単勝1位 回収": top.pay.sum() / len(top) / 100}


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
    df["year"] = df.date.dt.year
    print(f"[info] 読み込み {len(df):,} 行 ({time.time()-t0:.0f}s)", flush=True)
    miss = {g: [c for c in cols if c not in df.columns] for g, cols in GROUPS.items()}
    for g, m in miss.items():
        if m:
            print(f"[warn] {g} に無い列: {m}", flush=True)
    cols_g = {g: [c for c in cols if c in df.columns] for g, cols in GROUPS.items()}
    allcols = sum(cols_g.values(), [])
    X_all = C.prepare_X(df, allcols)
    y = (df.finish_rank == 1).astype(int).values
    yr = df.year.values

    pmap, races, _ = pay_lookup(a.payouts, df.rename(columns={"finish_rank": "finish"}))
    preds = {}
    for name, gs in CONFIGS.items():
        f = cd / f"pred_{len(preds):02d}.csv.gz"
        if f.exists():
            preds[name] = pd.read_csv(f).p.values
            continue
        cols = sum((cols_g[g] for g in gs), [])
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

    te = np.isin(yr, YEARS) & df.race_id.isin(races).values
    base = df.loc[te, ["race_id", "um", "year", "finish_rank", "odds"]].copy()
    base["win"] = (base.finish_rank == 1).astype(int)
    base["um"] = pd.to_numeric(base.um, errors="coerce")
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
    L = ["# 4つの要素に分けた特徴量の比較 (① 基礎能力 / ② 条件適性 / ③ レース内容 / ④ 外部要因)", "",
         "- モデル: LightGBM の単勝モデル (オッズ・人気は使わない)、設定は hp_tune の CMA-ES",
         "- 2022-2026 を1年ずつ、その年より前の全データで学習して予想。数字は5年通算",
         "- 対数損失は「勝ち馬に付けた勝率 (レース内で合計1)」の −log の平均。小さいほど良い",
         "- 単勝1位の回収率は確定オッズ ×100 で計算 (払戻データの不備があるレースは除外)", "",
         "## 1. 各要素の列", "", "| 要素 | 列数 | 列 |", "|---|---|---|"]
    for g, cols in cols_g.items():
        L.append(f"| {g} | {len(cols)} | {', '.join(cols)} |")
    L += ["", "## 2. 結果 (5年通算)", "",
          "| 設定 | 対数損失 | 全部との差 (95% の幅) | 1位が1着 | 1位が3着内 | 勝ち馬の予想順位 | 単勝1位 回収 |", "|---|---|---|---|---|---|---|"]
    ref = per_race["全部"]
    for name in CONFIGS:
        r_ = tot.loc[name]
        d = (per_race[name] - ref).dropna().values
        bs = [rng.choice(d, len(d)).mean() for _ in range(1000)] if name != "全部" else [0]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        diff = "–" if name == "全部" else f"{d.mean():+.4f} ({lo:+.4f}〜{hi:+.4f})"
        L.append(f"| {name} | {r_['対数損失']:.4f} | {diff} | {r_['1位が1着']:.1%} | {r_['1位が3着内']:.1%} | "
                 f"{r_['勝ち馬の予想順位']:.2f} | {r_['単勝1位 回収']:.1%} |")
    L += ["", "## 3. 年ごとの 1位が1着", "", "| 設定 | " + " | ".join(map(str, YEARS)) + " |", "|---|" + "---|" * len(YEARS)]
    for name in CONFIGS:
        s = R[(R["設定"] == name) & (R["年"] != "通算")]
        L.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in s["1位が1着"]) + " |")
    L += ["", "## 4. 各要素の寄与 (抜いたときに悪くなる分 = その要素にしかない情報、だけのときの良さ = その要素が単独で持つ情報)", "",
          "| 要素 | 抜くと対数損失が増える分 | 抜くと 1位が1着 が下がる分 | その要素だけの 1位が1着 |", "|---|---|---|---|"]
    for g in G:
        dl = tot.loc[f"{g} を抜く", "対数損失"] - tot.loc["全部", "対数損失"]
        dw = tot.loc["全部", "1位が1着"] - tot.loc[f"{g} を抜く", "1位が1着"]
        L.append(f"| {g} | {dl:+.4f} | {dw*100:+.2f}pt | {tot.loc[f'{g} だけ', '1位が1着']:.1%} |")
    pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    R.to_csv(pathlib.Path(a.out).with_suffix(".csv"), index=False)
    print("\n".join(L[-40:]))


if __name__ == "__main__":
    main()
