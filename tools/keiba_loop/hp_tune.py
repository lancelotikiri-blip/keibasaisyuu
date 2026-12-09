"""LightGBM (単勝モデル) のハイパーパラメータを、いくつかの探索方法で調整して比べる。

- 探索: 2016-2022 で学習 → 2023-2024 で評価 (レース内で割り直した勝率の対数損失)。全方法で同じ回数
- 確認: 選ばれた設定で「その年より前で学習 → 2025・2026 を予想」し、精度と回収率を見る
- 方法: いまの設定 / グリッド / ランダム / 準乱数 (Sobol) / ベイズ最適化 (TPE) / CMA-ES /
        TPE + 途中打ち切り (Hyperband) / 回収率を直接最大化する TPE (参考)

  python hp_tune.py --config ../ks_local_feat_fixed2.yaml --raw ... --agari ... --payouts ... \
      --methods default,grid,random,qmc,tpe,cmaes,hyperband,roi --trials 30 --workdir ../ks_reports/hp --out report.md
"""
import argparse
import json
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

SEARCH_TRAIN_END, VAL_YEARS, TEST_YEARS = 2023, [2023, 2024], [2025, 2026]
MAX_ROUNDS, ES = 3000, 100
CURRENT = dict(learning_rate=0.05, num_leaves=31, min_child_samples=100, feature_fraction=0.7,
               bagging_fraction=0.8, lambda_l2=1.0, lambda_l1=0.0, min_gain_to_split=0.0)
CURRENT_ROUNDS = 400


def lgb_params(p):
    q = dict(objective="binary", verbose=-1, bagging_freq=1, num_threads=8, seed=0, feature_pre_filter=False,
             learning_rate=p["learning_rate"], num_leaves=int(p["num_leaves"]),
             min_data_in_leaf=int(p["min_child_samples"]), feature_fraction=p["feature_fraction"],
             bagging_fraction=p["bagging_fraction"], lambda_l2=p["lambda_l2"], lambda_l1=p["lambda_l1"],
             min_gain_to_split=p["min_gain_to_split"])
    return q


def suggest(t):
    return dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                num_leaves=t.suggest_int("num_leaves", 7, 255, log=True),
                min_child_samples=t.suggest_int("min_child_samples", 20, 2000, log=True),
                feature_fraction=t.suggest_float("feature_fraction", 0.3, 1.0),
                bagging_fraction=t.suggest_float("bagging_fraction", 0.5, 1.0),
                lambda_l2=t.suggest_float("lambda_l2", 1e-3, 100, log=True),
                lambda_l1=t.suggest_float("lambda_l1", 1e-3, 10, log=True),
                min_gain_to_split=t.suggest_float("min_gain_to_split", 0.0, 1.0))


GRID = dict(learning_rate=[0.03, 0.1], num_leaves=[15, 63, 255], min_child_samples=[50, 300, 1500],
            feature_fraction=[0.5, 0.8])  # 36 通り → 先頭から trials 個 (順番はランダム)


def race_metrics(p, rid, fin):
    """レース内で割り直した勝率での指標。"""
    d = pd.DataFrame({"r": rid, "p": p, "f": fin})
    d["pn"] = d.p / d.groupby("r").p.transform("sum")
    d["rk"] = d.groupby("r").pn.rank(ascending=False, method="first")
    w = d[d.f == 1]
    return {"logloss": float(-np.log(w.pn.clip(lower=1e-6)).mean()), "top1_win": float((w.rk == 1).mean()),
            "winner_rank": float(w.rk.mean()), "pn": d.pn.values, "rk": d.rk.values}


def roi_table(pn, rk, sub, pmap):
    """sub: race_id, um, odds, pop の DataFrame (pn, rk と同じ並び)。"""
    s = sub.assign(pn=pn, rk=rk)
    tan = np.array([pmap.get((r, "tansho", str(int(u))), 0) for r, u in zip(s.race_id, s.um)])
    fuku = np.array([pmap.get((r, "fukusho", str(int(u))), 0) for r, u in zip(s.race_id, s.um)])
    rules = {"単勝1位": (s.rk == 1, tan), "複勝1位": (s.rk == 1, fuku),
             "単勝1位 EV≥1.10": ((s.rk == 1) & (s.pn * s.odds >= 1.10), tan),
             "単勝 モデル2位×6番人気以下": ((s.rk == 2) & (s["pop"] >= 6), tan),
             "単勝 モデル1-2位×6番人気以下": ((s.rk <= 2) & (s["pop"] >= 6), tan),
             "単勝 全馬EV≥1.10": (s.pn * s.odds >= 1.10, tan)}
    out = {}
    for k, (m, pay) in rules.items():
        m = np.asarray(m)
        out[k] = (int(m.sum()), float(pay[m].sum() / (100 * m.sum())) if m.sum() else np.nan)
    return out


class Ctx:
    def __init__(self, a):
        import lightgbm as lgb
        self.lgb = lgb
        cfg = C.load_config(a.config)
        df = load(a, cfg)
        df["year"] = df.date.dt.year
        base = [f for f in cfg["features"] if f not in ODDS_COLS and f in df.columns]
        feats = base + RATING_FEATURES + [c for c in PERF_FEATURES + VENUE_FEATURES if c in df]
        self.X = C.prepare_X(df, feats)
        self.y = (df.finish_rank == 1).astype(int).values
        self.yr = df.year.values
        self.rid = df.race_id.astype(str).values
        self.fin = df.finish_rank.values
        self.sub = df[["race_id", "um", "odds"]].copy()
        self.sub["race_id"] = self.sub.race_id.astype(str)
        self.sub["pop"] = self.sub.groupby("race_id").odds.rank(method="first")
        pmap, races, _ = pay_lookup(a.payouts, df.rename(columns={"finish_rank": "finish"}).assign(race_id=self.rid))
        self.pmap = pmap
        self.okrace = np.isin(self.rid, list(races)) & (df.odds.values > 0)
        tr = self.yr < SEARCH_TRAIN_END
        va = np.isin(self.yr, VAL_YEARS)
        self.tr, self.va = tr, va
        self.dtr = lgb.Dataset(self.X[tr], self.y[tr], free_raw_data=False, params={"feature_pre_filter": False})
        self.dva = lgb.Dataset(self.X[va], self.y[va], reference=self.dtr, free_raw_data=False)
        print(f"[info] {len(df):,} 行 / 特徴量 {self.X.shape[1]} / 探索の学習 {tr.sum():,} 行 / 評価 {va.sum():,} 行", flush=True)

    def fit_val(self, p, rounds=None, trial=None):
        lgb = self.lgb
        cbs = []
        if rounds is None:
            cbs.append(lgb.early_stopping(ES, verbose=False))
        if trial is not None:
            import optuna

            def prune_cb(env):
                if env.iteration % 50 == 49:
                    v = env.evaluation_result_list[0][2]
                    trial.report(v, env.iteration)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
            cbs.append(prune_cb)
        m = lgb.train(lgb_params(p), self.dtr, num_boost_round=rounds or MAX_ROUNDS, valid_sets=[self.dva],
                      callbacks=cbs)
        n = rounds or m.best_iteration
        pv = m.predict(self.X[self.va], num_iteration=n)
        return pv, n

    def val_score(self, pv):
        m = race_metrics(pv, self.rid[self.va], self.fin[self.va])
        return m

    def val_roi(self, pv, rule="単勝 モデル1-2位×6番人気以下"):
        m = race_metrics(pv, self.rid[self.va], self.fin[self.va])
        ok = self.okrace[self.va]
        r = roi_table(m["pn"][ok], m["rk"][ok], self.sub[self.va][ok], self.pmap)
        return r[rule][1]

    def walk(self, p, rounds, years):
        res = {}
        for Y in years:
            tr, te = self.yr < Y, self.yr == Y
            d = self.lgb.Dataset(self.X[tr], self.y[tr], params={"feature_pre_filter": False})
            m = self.lgb.train(lgb_params(p), d, num_boost_round=rounds)
            pt = m.predict(self.X[te])
            mt = race_metrics(pt, self.rid[te], self.fin[te])
            ok = self.okrace[te]
            roi = roi_table(mt["pn"][ok], mt["rk"][ok], self.sub[te][ok], self.pmap)
            res[Y] = {k: v for k, v in mt.items() if k not in ("pn", "rk")} | {"roi": roi}
        return res


def run_method(ctx, name, trials, wd):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    f = wd / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    t0 = time.time()
    log = []
    if name == "default":
        pv, n = ctx.fit_val(CURRENT, rounds=CURRENT_ROUNDS)
        best, best_n, best_v = CURRENT, CURRENT_ROUNDS, ctx.val_score(pv)["logloss"]
    else:
        def obj(t):
            p = suggest(t)
            try:
                pv, n = ctx.fit_val(p, trial=t if name == "hyperband" else None)
            except optuna.TrialPruned:
                log.append({"trial": t.number, "pruned": True, "sec": time.time() - t0})
                raise
            t.set_user_attr("rounds", int(n))
            sc = ctx.val_score(pv)
            roi = ctx.val_roi(pv)
            t.set_user_attr("roi", roi)
            log.append({"trial": t.number, "logloss": sc["logloss"], "top1_win": sc["top1_win"], "roi": roi,
                        "rounds": int(n), "sec": time.time() - t0, "params": p})
            print(f"[{name}] #{t.number} logloss {sc['logloss']:.4f} 1位勝率 {sc['top1_win']:.3f} 回収 {roi:.2f} "
                  f"({n}本, {time.time()-t0:.0f}s)", flush=True)
            return -roi if name == "roi" else sc["logloss"]

        pruner = optuna.pruners.NopPruner()
        if name == "grid":
            sampler = optuna.samplers.GridSampler({k: v for k, v in GRID.items()}, seed=0)
        elif name == "random":
            sampler = optuna.samplers.RandomSampler(seed=0)
        elif name == "qmc":
            sampler = optuna.samplers.QMCSampler(qmc_type="sobol", scramble=True, seed=0)
        elif name == "cmaes":
            sampler = optuna.samplers.CmaEsSampler(seed=0, n_startup_trials=5)
        elif name == "hyperband":
            sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=8)
            pruner = optuna.pruners.HyperbandPruner(min_resource=100, max_resource=MAX_ROUNDS, reduction_factor=3)
        else:  # tpe, roi
            sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=8)
        st = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        if name == "grid":
            # 固定していない軸はいまの設定で埋める
            fixed = {k: v for k, v in CURRENT.items() if k not in GRID}
            orig = suggest

            def g_obj(t):
                p = dict(fixed)
                for k, v in GRID.items():
                    p[k] = t.suggest_categorical(k, v)
                pv, n = ctx.fit_val(p)
                t.set_user_attr("rounds", int(n))
                sc = ctx.val_score(pv)
                roi = ctx.val_roi(pv)
                log.append({"trial": t.number, "logloss": sc["logloss"], "top1_win": sc["top1_win"], "roi": roi,
                            "rounds": int(n), "sec": time.time() - t0, "params": p})
                print(f"[grid] #{t.number} logloss {sc['logloss']:.4f} 1位勝率 {sc['top1_win']:.3f} 回収 {roi:.2f} "
                      f"({n}本, {time.time()-t0:.0f}s)", flush=True)
                return sc["logloss"]
            st.optimize(g_obj, n_trials=trials)
            best = dict(fixed) | st.best_params
        else:
            st.optimize(obj, n_trials=trials)
            best = st.best_params
        best_n = st.best_trial.user_attrs["rounds"]
        best_v = st.best_value
    pv, _ = ctx.fit_val(best, rounds=best_n)
    vs = ctx.val_score(pv)
    ok = ctx.okrace[ctx.va]
    vroi = roi_table(vs["pn"][ok], vs["rk"][ok], ctx.sub[ctx.va][ok], ctx.pmap)
    test = ctx.walk(best, best_n, TEST_YEARS)
    out = {"method": name, "best": best, "rounds": int(best_n), "search_sec": time.time() - t0,
           "val": {k: v for k, v in vs.items() if k not in ("pn", "rk")} | {"roi": vroi},
           "test": {str(k): v for k, v in test.items()}, "log": log, "best_value": best_v}
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"[done] {name} ({time.time()-t0:.0f}s)", flush=True)
    return out


NAMES = {"default": "いまの設定 (手で決めた値)", "grid": "グリッドサーチ", "random": "ランダムサーチ",
         "qmc": "準乱数 (Sobol)", "tpe": "ベイズ最適化 (TPE)", "cmaes": "CMA-ES (進化戦略)",
         "hyperband": "TPE + 途中打ち切り (Hyperband)", "roi": "回収率を直接最大化 (TPE)"}


def report(res, out, trials):
    L = ["# LightGBM のハイパーパラメータ調整: 方法の比較", "",
         "- 対象は単勝モデル (1段目)。オッズは学習に使わない",
         f"- 探索: 2016-2022 で学習 → 2023-2024 で評価。各方法 {trials} 回 (いまの設定は 1 回)",
         "- 探索の評価指標: レース内で合計100%に割り直した勝率で、勝ち馬に付けた確率の対数損失 (小さいほど良い)",
         "  (「回収率を直接最大化」だけは、2023-24 の『単勝 モデル1-2位×6番人気以下』の回収率を最大化)",
         "- 確認: 選ばれた設定で、その年より前の全データで学習し直して 2025・2026 を予想",
         "- 回収率は実際の払戻で1点100円。確定オッズで判定しているので実際より楽観的", "",
         "## 1. 探索結果と予想の精度", "",
         "| 方法 | 探索時間 | 2023-24 対数損失 | 2025-26 対数損失 | 2025-26 1位の勝率 | 2025-26 勝ち馬の予想順位 |",
         "|---|---|---|---|---|---|"]
    for k, r in res.items():
        t = [r["test"][str(y)] for y in TEST_YEARS]
        L.append(f"| {NAMES[k]} | {r['search_sec']/60:.0f}分 | {r['val']['logloss']:.4f} | "
                 f"{np.mean([x['logloss'] for x in t]):.4f} | {np.mean([x['top1_win'] for x in t]):.1%} | "
                 f"{np.mean([x['winner_rank'] for x in t]):.2f} |")
    rules = list(next(iter(res.values()))["val"]["roi"].keys())
    L += ["", "## 2. 回収率 (2023-24 は探索に使った年、2025・2026 は確認用)", ""]
    for rule in rules:
        L += [f"### {rule}", "", "| 方法 | 2023-24 | 2025 | 2026 | 2025-26 点数 |", "|---|---|---|---|---|"]
        for k, r in res.items():
            v = r["val"]["roi"][rule]
            t = [r["test"][str(y)]["roi"][rule] for y in TEST_YEARS]
            L.append(f"| {NAMES[k]} | {v[1]:.0%} | {t[0][1]:.0%} | {t[1][1]:.0%} | {t[0][0] + t[1][0]:,} |")
        L.append("")
    L += ["## 3. 選ばれた設定", "", "| 方法 | 学習率 | 葉の数 | 葉の最低頭数 | 列の割合 | 行の割合 | L2 | L1 | 分割の最低改善 | 木の本数 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        b = r["best"]
        L.append(f"| {NAMES[k]} | {b['learning_rate']:.3f} | {int(b['num_leaves'])} | {int(b['min_child_samples'])} | "
                 f"{b['feature_fraction']:.2f} | {b['bagging_fraction']:.2f} | {b['lambda_l2']:.3g} | {b['lambda_l1']:.3g} | "
                 f"{b['min_gain_to_split']:.2f} | {r['rounds']} |")
    L += ["", "## 4. 探索の進み方 (その回までの一番良い対数損失)", "", "| 方法 | 5回目 | 10回目 | 20回目 | 最後 | 打ち切った回数 |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        if not r["log"]:
            continue
        lg = [x for x in r["log"] if not x.get("pruned")]
        best = []
        cur = np.inf
        for x in sorted(r["log"], key=lambda z: z["trial"]):
            if not x.get("pruned"):
                cur = min(cur, x["logloss"])
            best.append(cur)
        pick = lambda i: f"{best[min(i, len(best)) - 1]:.4f}" if best else "-"
        L.append(f"| {NAMES[k]} | {pick(5)} | {pick(10)} | {pick(20)} | {pick(len(best))} | "
                 f"{sum(1 for x in r['log'] if x.get('pruned'))} |")
    pathlib.Path(out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    for k in ["config", "raw", "agari", "payouts", "out", "workdir"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--methods", default="default,grid,random,qmc,tpe,cmaes,hyperband,roi")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    wd = pathlib.Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    ms = a.methods.split(",")
    if not a.report_only:
        ctx = Ctx(a)
        for m in ms:
            run_method(ctx, m, a.trials, wd)
    res = {m: json.loads((wd / f"{m}.json").read_text(encoding="utf-8")) for m in ms if (wd / f"{m}.json").exists()}
    report(res, a.out, a.trials)


if __name__ == "__main__":
    main()
