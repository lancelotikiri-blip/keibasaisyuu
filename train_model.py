# -*- coding: utf-8 -*-
"""全体を実行するスクリプト

  python train_model.py                      # 本番設定(config.py の試行回数)
  python train_model.py --trials 2           # Optunaの試行回数を減らして通し確認
  python train_model.py --split-date 2024-07-01
  python train_model.py --fallback --trials 2   # ライブラリ未導入の環境で scikit-learn に代用して動作確認だけ行う
Colab:  main(["--trials", "2"])
"""
import argparse
import json
import logging
import random
import sys
import time

import joblib
import numpy as np
import pandas as pd

import config
import data_loader
import ensemble
import evaluate
import models
import preprocess

log = logging.getLogger("keiba")

ENSEMBLES = ["simple_average", "weighted_average", "stacking_ridge", "voting", "blending"]


def setup_logging(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "train.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--payouts", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split-date", default=None, help="この日より前を学習、以降をテスト (既定: config.SPLIT_DATE)")
    ap.add_argument("--trials", type=int, default=None, help="全モデル共通のOptuna試行回数")
    ap.add_argument("--fallback", action="store_true", help="ライブラリ未導入時にscikit-learnで代用(動作確認専用)")
    ap.add_argument("--max-rows", type=int, default=None, help="デバッグ用: 学習データを新しい側からN行に絞る")
    ap.add_argument("--no-history", action="store_true", help="過去成績の特徴量を使わない")
    return ap.parse_args(argv if argv is not None else (sys.argv[1:] if "ipykernel" not in sys.modules else []))


def _norm_name(c):
    return c[:-5] if c.endswith("_freq") else c


def main(argv=None):
    a = parse(argv)
    if a.fallback:
        config.ALLOW_FALLBACK = True
    if a.no_history:
        config.USE_HISTORY = False
    if a.max_rows:
        config.MAX_TRAIN_ROWS = a.max_rows
    if a.trials:
        config.N_TRIALS = {k: a.trials for k in config.N_TRIALS}
    out = type(config.OUTPUT_DIR)(a.out) if a.out else config.OUTPUT_DIR
    setup_logging(out)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    t_start = time.time()

    missing = models.check_libraries()
    info = [f"split_date={a.split_date or config.SPLIT_DATE}  valid_frac={config.VALID_FRAC}  seed={config.SEED}",
            f"trials={config.N_TRIALS}  use_history={config.USE_HISTORY}  exclude_jump={config.EXCLUDE_JUMP}"]
    if missing:
        info.append("【注意】未導入のライブラリ: " + ", ".join(missing) +
                    " → scikit-learnで代用した動作確認用の結果です。本物のXGBoost/LightGBM/CatBoost/Optunaの結果ではありません。")
        for m in missing:
            log.warning("  %s が無いため代用します (動作確認専用)", m)
    for lib in ("xgboost", "lightgbm", "catboost", "optuna", "sklearn", "pandas", "numpy"):
        try:
            info.append(f"{lib} {__import__(lib).__version__}")
        except Exception:
            info.append(f"{lib} (なし)")
    (out / "RUN_INFO.txt").write_text("\n".join(info), encoding="utf-8")

    # ---------------- データ確認 ----------------
    df = data_loader.load_data(a.data)
    report = data_loader.data_report(df)
    (out / "data_report.txt").write_text(report, encoding="utf-8")
    log.info("\n%s", report)
    payouts = data_loader.load_payouts(a.payouts)
    pay_idx = evaluate.build_payout_index(payouts)

    # ---------------- 前処理 ----------------
    log.info("前処理・特徴量作成中 ...")
    d = preprocess.filter_rows(df)
    del df
    d = preprocess.add_features(d)
    train, core, valid, test = preprocess.split_by_date(d, a.split_date)
    enc = preprocess.Encoder().fit(train)
    nums, cats = preprocess.feature_names()
    log.info("  特徴量 %d個 (数値 %d + カテゴリ %d)", len(nums) + len(cats), len(nums), len(cats))
    frames = {mode: {k: enc.transform(v, mode) for k, v in (("train", train), ("core", core), ("valid", valid), ("test", test))}
              for mode in ("num", "cat")}
    y = {k: v["time_sec"] for k, v in (("train", train), ("core", core), ("valid", valid), ("test", test))}

    # ---------------- 3モデル ----------------
    res = {}
    folds = preprocess.date_folds(train, config.STACK_FOLDS)
    oof_start = folds[1][0]
    for name in models.MODEL_NAMES:
        mode = "cat" if (name == "catboost" and not models.is_standin(name)) else "num"
        F = frames[mode]
        cat_cols = enc.cat_columns() if mode == "cat" else None
        log.info("== %s%s ==", name, " (代用)" if models.is_standin(name) else "")
        params, best_it, best_rmse = models.tune(name, F["core"], y["core"], F["valid"], y["valid"],
                                                  config.N_TRIALS[name], cat_cols)
        log.info("  最良パラメータ %s  反復=%d  検証RMSE=%.4f", json.dumps(params, ensure_ascii=False), best_it, best_rmse)
        m_core, bi = models.fit_es(name, params, F["core"], y["core"], F["valid"], y["valid"], cat_cols)
        v_pred = models.predict(m_core, F["valid"])
        tc_pred = models.predict(m_core, F["test"])
        m_full = models.fit_fixed(name, params, int(bi * 1.1), F["train"], y["train"], cat_cols)
        tf_pred = models.predict(m_full, F["test"])
        log.info("  全学習データで再学習済み (反復=%d)", int(bi * 1.1))
        oof = np.full(len(train), np.nan)
        for i in range(1, len(folds)):
            s0, e0 = folds[i]
            m_i = models.fit_fixed(name, params, bi, F["train"].iloc[:s0], y["train"].iloc[:s0], cat_cols)
            oof[s0:e0] = models.predict(m_i, F["train"].iloc[s0:e0])
            log.info("  out-of-fold %d/%d 完了", i, len(folds) - 1)
        imp = models.importance(name, m_full, F["valid"], y["valid"])
        res[name] = dict(params=params, best_iter=bi, best_rmse=best_rmse, m_core=m_core, m_full=m_full,
                         valid=v_pred, test_core=tc_pred, test_full=tf_pred, oof=oof, imp=imp, mode=mode)

    # ---------------- アンサンブル5種類 ----------------
    log.info("== アンサンブル ==")
    names = models.MODEL_NAMES
    P_full = {n: res[n]["test_full"] for n in names}
    P_core = {n: res[n]["test_core"] for n in names}
    V = {n: res[n]["valid"] for n in names}
    OOF = {n: res[n]["oof"][oof_start:] for n in names}
    y_oof = y["train"].values[oof_start:]
    ens = {}
    ens["simple_average"] = (*ensemble.simple_average(P_full), "全モデルの予測タイムの単純平均")
    ens["weighted_average"] = (*ensemble.weighted_average(V, y["valid"], P_full), "検証データのR2を重みにした加重平均")
    ens["stacking_ridge"] = (*ensemble.stacking(OOF, y_oof, P_full),
                             f"日付順の拡張窓でout-of-fold予測({config.STACK_FOLDS}分割)を作り、Ridgeで統合")
    vt, mean_rank = ensemble.voting(P_full, test["race_id"].values)
    ens["voting"] = (vt, {"note": "レース内順位の平均で予想順位を決定"}, "各モデルのレース内順位を平均(予測タイムは順位に合わせて割当)")
    ens["blending"] = (*ensemble.blending(V, y["valid"], P_core),
                       "学習データの前80%で学習した各モデルの、後ろ20%への予測でRidgeを学習")
    for k, (_, w, _) in ens.items():
        log.info("  %s: %s", k, w)

    # ---------------- 評価・保存 ----------------
    log.info("== 評価・保存 ==")
    all_preds = {n: res[n]["test_full"] for n in names}
    all_preds.update({k: v[0] for k, v in ens.items()})
    base_imp = {n: {_norm_name(c): v for c, v in res[n]["imp"].items()} for n in names}
    rows = []
    for key, pred in all_preds.items():
        is_base = key in names
        label = models.out_name(key) if is_base else key
        mdir = out / label
        mdir.mkdir(parents=True, exist_ok=True)
        dfp = pd.DataFrame({"race_id": test["race_id"].values, "um": test["um"].values, "y": test["time_sec"].values,
                            "pred": pred, "finish_rank": test["finish_rank"].values})
        if key == "voting":
            dfp["pred_rank"] = mean_rank
        met = {"model": label}
        met.update(evaluate.reg_metrics(dfp["y"], dfp["pred"]))
        hits, um_top = evaluate.hit_metrics(dfp)
        met.update(hits)
        met.update(evaluate.race_extra_metrics(dfp))
        met.update(evaluate.roi_metrics(um_top, pay_idx))
        rows.append(met)
        pd.DataFrame([met]).to_csv(mdir / "metrics.csv", index=False, encoding="utf-8-sig")
        # 予測結果
        dfp["pred_order"] = dfp.groupby("race_id")["pred"].rank(method="first").astype(int)
        if key == "voting":
            dfp["pred_order"] = pd.Series(mean_rank).groupby(dfp["race_id"].values).rank(method="first").values.astype(int)
        out_p = pd.DataFrame({"race_id": dfp["race_id"], "馬番": dfp["um"], "実タイム": dfp["y"],
                              "予測タイム": dfp["pred"].round(3), "予想順位": dfp["pred_order"], "実着順": dfp["finish_rank"]})
        out_p.to_csv(mdir / "predictions.csv", index=False, encoding="utf-8-sig")
        evaluate.plot_scatter(dfp, f"{label}  R2={met['r2']:.4f}  RMSE={met['rmse']:.3f}s", mdir / "scatter.png")
        # 重要度
        if is_base:
            imp = base_imp[key]
            txt = [f"model: {label}", f"best_iterations(検証でのearly stopping): {res[key]['best_iter']}",
                   f"検証RMSE(Optuna最良): {res[key]['best_rmse']:.4f}", "params:"]
            txt += [f"  {k}: {v}" for k, v in res[key]["params"].items()]
            if models.is_standin(key):
                txt.insert(1, "※ ライブラリ未導入のため scikit-learn(HistGradientBoosting)で代用した動作確認用の結果です")
            joblib.dump({"model": res[key]["m_full"], "params": res[key]["params"], "encoder": enc,
                         "mode": res[key]["mode"], "best_iter": res[key]["best_iter"]}, mdir / "model.joblib")
        else:
            w = ens[key][1]
            wt = w if all(isinstance(x, (int, float)) for x in w.values()) else None
            if wt:
                imp = {}
                for n in names:
                    for c, v in base_imp[n].items():
                        imp[c] = imp.get(c, 0.0) + wt[n] * v
            else:
                imp = {}
                for n in names:
                    for c, v in base_imp[n].items():
                        imp[c] = imp.get(c, 0.0) + v / len(names)
            txt = [f"ensemble: {key}", f"説明: {ens[key][2]}", "構成: " + ", ".join(models.out_name(n) for n in names),
                   f"重み/係数: {w}", "※ 学習するハイパーパラメータは構成モデル側のbest_params.txtを参照"]
            joblib.dump({"type": key, "info": w, "base_models": names,
                         "core_models": {n: res[n]["m_core"] for n in names} if key == "blending" else None},
                        mdir / "model.joblib")
        evaluate.plot_importance(imp, f"{label} 特徴量重要度" + ("" if is_base else "(構成モデルの重要度を合成)"),
                                 mdir / "feature_importance.png")
        (mdir / "best_params.txt").write_text("\n".join(txt), encoding="utf-8")

    table = pd.DataFrame(rows).set_index("model")
    table["score"] = evaluate.composite_scores(table)
    table = table.sort_values("score", ascending=False)
    table.to_csv(out / "comparison.csv", encoding="utf-8-sig")
    best = table.index[0]
    cols = ["score", "r2", "rmse", "mae", "win", "place", "umaren", "wide", "sanrenpuku"]
    log.info("\n%s", table[cols].round(4).to_string())
    roi_cols = [c for c in table.columns if c.startswith("roi_") and not c.startswith("roi_n_")]
    if roi_cols:
        log.info("\n[回収率(%%) 予想上位の組を100円ずつ購入]\n%s", table[roi_cols].round(1).to_string())
    log.info("総合スコア最良: %s   (所要 %.1f分)", best, (time.time() - t_start) / 60)
    (out / "best_model.txt").write_text(f"{best}\n", encoding="utf-8")
    return table


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
