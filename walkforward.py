# -*- coding: utf-8 -*-
"""ウォークフォワード検証: 『それ以前の年だけで学習 → その年で評価』を年ごとに繰り返し、
買い方の設定(期待値の基準・オッズの上限・市場とのブレンド)を、回収率−1標準誤差が最大のものに決める。

  python walkforward.py                       # 検証 2023・2024・2025 / 本番テスト 2026(設定の選択には一切使わない)
  python walkforward.py --val 2022 2023 2024 --holdout 2025
  python walkforward.py --fallback --max-rows 60000 --iters 60   # ライブラリ未導入の環境での動作確認(代用モデル)

出力: ledger/tuned.json(選ばれた設定。config.pyが自動で読み込む) / ledger/walkforward.json(ホームページ用) / ledger/walkforward_grid.csv(全設定の成績)
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config
import data_loader
import models
import preprocess
import winmodel

log = logging.getLogger("keiba")
MIXES = [0.5, 0.6, 0.75, 0.9, 1.0]
EV_THS = [1.0, 1.05, 1.1, 1.2, 1.3, 1.5]
CAPS = [10, 20, 30, 50, 100]
MIN_BETS_TOTAL, MIN_BETS_YEAR = 600, 50
N_SIM = 6000
DEFAULT_PARAMS = {
    "lightgbm": dict(learning_rate=0.06, num_leaves=63, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.01),
    "xgboost": dict(learning_rate=0.06, max_depth=7, min_child_weight=5.0, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.01),
    "catboost": dict(learning_rate=0.15, depth=7, l2_leaf_reg=5.0, random_strength=1.0, bagging_temperature=1.0),
}


def fit_predict(d, year, name, max_rows=None, iters=None):
    """year より前だけで学習して year を予想する。返り値: (year のデータ + pred_time, 校正に使う年内ゆらぎσ)"""
    tr = d[d["date"] < pd.Timestamp(f"{year}-01-01")]
    te = d[(d["date"] >= pd.Timestamp(f"{year}-01-01")) & (d["date"] < pd.Timestamp(f"{year + 1}-01-01"))].copy()
    if te.empty:
        raise ValueError(f"{year}年のデータがありません")
    if max_rows:
        tr = tr.tail(max_rows)
    tr = tr.reset_index(drop=True)
    cut = tr["date"].iloc[int(len(tr) * 0.85)]
    core, valid = tr[tr["date"] < cut], tr[tr["date"] >= cut]
    enc = preprocess.Encoder().fit(tr)
    mode = "cat" if (name == "catboost" and not models.is_standin(name)) else "num"
    cat_cols = enc.cat_columns() if mode == "cat" else None
    Xc, Xv, Xt, Xa = (enc.transform(x, mode) for x in (core, valid, te, tr))
    p = DEFAULT_PARAMS[name]
    m, bi = models.fit_es(name, p, Xc, core["time_sec"], Xv, valid["time_sec"], cat_cols)
    # σ: 検証データでの『レース内のずれ』(これから予想する年のデータは使わない)
    v = valid.assign(pred=models.predict(m, Xv))
    resid = v["time_sec"] - v["pred"]
    resid = resid - resid.groupby(v["race_id"]).transform("mean")
    sigma = float(np.sqrt((resid ** 2).mean()))
    n_it = int(bi * 1.1) if not iters else min(int(bi * 1.1), iters)
    mf = models.fit_fixed(name, p, n_it, Xa, tr["time_sec"], cat_cols)
    te["pred_time"] = models.predict(mf, Xt)
    return te, sigma


def _complete(te):
    """出走馬の行が欠けたレース(取り込み漏れ・中止馬の除外などで sum(1/単勝オッズ) が控除率から見て小さすぎる)を除く。
    欠けたレースでは残った馬の確率がレース内正規化で過大になり(1頭だけなら100%)、期待値と回収率が水増しされる。"""
    ov = (1.0 / te["odds"]).groupby(te["race_id"]).transform("sum")
    n = te.groupby("race_id")["race_id"].transform("size")
    ok = (ov >= 1.15) & (n >= 0.8 * te["field_size"].astype(float).fillna(n))
    return te[ok].reset_index(drop=True)


def fit_predict_win(d, year, name, max_rows=None, iters=None):
    """市場補正型の勝率モデル: year より前だけで学習し、year の各馬の勝率を直接予測する。返り値: (year のデータ + pw, 成績の辞書)"""
    tr = d[d["date"] < pd.Timestamp(f"{year}-01-01")]
    te = d[(d["date"] >= pd.Timestamp(f"{year}-01-01")) & (d["date"] < pd.Timestamp(f"{year + 1}-01-01"))].copy()
    if te.empty:
        raise ValueError(f"{year}年のデータがありません")
    if max_rows:
        tr = tr.tail(max_rows)
    tr = tr.reset_index(drop=True)
    b, rep = winmodel.train_on(tr, name, iters=iters)
    te = te.dropna(subset=["odds", "win_return"])
    te = _complete(te[te["odds"] > 1.0].reset_index(drop=True))
    pw, p3 = winmodel.predict_bundle(b, te)
    te["pm"] = pw
    inv = 1.0 / te["odds"]
    mk = (inv / inv.groupby(te["race_id"]).transform("sum")).values
    y3 = (te["finish_rank"] <= 3).astype(int).values
    res = {"nll_market": winmodel.race_nll(mk, te), "nll_model": winmodel.race_nll(pw, te), "ll3_model": winmodel.binary_ll(p3, y3),
           "races": int(te["race_id"].nunique()), "a_win": rep["a_win"]}
    return te, res


def win_probs(te, sigma, seed=42):
    """各馬の勝率: 予想タイムにレース内のばらつきを足してモンテカルロ(距離に応じて拡大)"""
    rng = np.random.default_rng(seed)
    out = pd.Series(0.0, index=te.index)
    for rid, g in te.groupby("race_id", sort=False):
        n = len(g)
        if n < 2:
            out.loc[g.index] = 1.0
            continue
        sig = sigma * float(g["distance"].iloc[0]) / 1600.0
        t = g["pred_time"].values[None, :] + sig * rng.standard_normal((N_SIM, n))
        w = np.bincount(t.argmin(axis=1), minlength=n) / N_SIM
        out.loc[g.index] = np.maximum(w, 1e-4)
    return out


def prep_bets(te, sigma):
    te = te.dropna(subset=["odds", "win_return"]).copy()
    te = _complete(te[te["odds"] > 1.0])
    te["pm"] = win_probs(te, sigma)
    te["pm"] = te["pm"] / te.groupby("race_id")["pm"].transform("sum")
    inv = 1.0 / te["odds"]
    te["mkt"] = inv / inv.groupby(te["race_id"]).transform("sum")
    return te[["race_id", "date", "odds", "pm", "mkt", "win_return"]]


def _with_mkt(te):
    inv = 1.0 / te["odds"]
    te = te.copy()
    te["mkt"] = inv / inv.groupby(te["race_id"]).transform("sum")
    return te[["race_id", "date", "odds", "pm", "mkt", "win_return"]]


def evaluate(b, mix, ev_th, cap):
    """b: prep_bets の結果。モデル確率と市場確率を混ぜ(幾何平均)、期待値・オッズ上限で絞った単勝100円均等買いの成績"""
    lp = mix * np.log(b["pm"]) + (1 - mix) * np.log(b["mkt"])
    p = np.exp(lp)
    p = p / p.groupby(b["race_id"]).transform("sum")
    sel = (p * b["odds"] >= ev_th) & (b["odds"] <= cap)
    r = b.loc[sel, "win_return"].values / 100.0
    n = len(r)
    if n < 2:
        return {"n": n, "roi": np.nan, "se": np.nan, "hit": np.nan}
    return {"n": n, "roi": float(r.mean() * 100), "se": float(r.std(ddof=1) / np.sqrt(n) * 100), "hit": float((r > 0).mean() * 100)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", type=int, default=[2023, 2024, 2025], help="検証する年(それ以前で学習)")
    ap.add_argument("--holdout", type=int, default=2026, help="設定の選択に使わない、最後の本番テストの年")
    ap.add_argument("--model", default="lightgbm", choices=["lightgbm", "xgboost"])
    ap.add_argument("--engine", default="win", choices=["win", "time"], help="win=市場補正型の勝率モデル(既定) / time=従来のタイム回帰+シミュレーション")
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--max-rows", type=int)
    ap.add_argument("--iters", type=int, help="代用モデルの動作確認用に反復回数を制限")
    ap.add_argument("--no-apply", action="store_true", help="tuned.json を書かない(結果の確認だけ)")
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    if a.fallback:
        config.ALLOW_FALLBACK = True
    if not models.lib_ok(models.LIB[a.model]) and not config.ALLOW_FALLBACK:
        raise ImportError(f"{a.model} が入っていません。--fallback で代用モデルによる動作確認はできます")
    t0 = time.time()
    df = data_loader.load_data()
    d = preprocess.add_features(preprocess.filter_rows(df))
    del df
    d["year"] = d["date"].dt.year
    # ---- 年ごとの予想 ----
    per, ll = {}, {}
    for y in a.val:
        log.info("%d年を評価: %d年より前で学習 ...", y, y)
        if a.engine == "win":
            te, res = fit_predict_win(d, y, a.model, a.max_rows, a.iters)
            per[y] = te[["race_id", "date", "odds", "pm", "mkt", "win_return"]] if "mkt" in te else _with_mkt(te)
            ll[y] = res
            log.info("  完了(レース %d / 勝ち馬の対数損失 市場 %.4f → モデル %.4f / %.0f秒経過)", res["races"], res["nll_market"], res["nll_model"], time.time() - t0)
        else:
            te, sg = fit_predict(d, y, a.model, a.max_rows, a.iters)
            per[y] = prep_bets(te, sg)
            log.info("  完了(レース %d / σ=%.2f秒 / %.0f秒経過)", per[y]["race_id"].nunique(), sg, time.time() - t0)
    # ---- 設定の探索: 検証年の合計で『回収率−1標準誤差』が最大 ----
    rows = []
    for mix in MIXES:
        for th in EV_THS:
            for cap in CAPS:
                ys = {y: evaluate(per[y], mix, th, cap) for y in per}
                allr = pd.concat([per[y] for y in per])
                tot = evaluate(allr, mix, th, cap)
                rows.append({"mix": mix, "ev_th": th, "odds_cap": cap, "n": tot["n"], "roi": tot["roi"], "se": tot["se"], "hit": tot["hit"],
                             "score": tot["roi"] - tot["se"] if tot["n"] >= MIN_BETS_TOTAL and all(v["n"] >= MIN_BETS_YEAR for v in ys.values()) else np.nan,
                             **{f"roi_{y}": ys[y]["roi"] for y in per}, **{f"n_{y}": ys[y]["n"] for y in per}})
    grid = pd.DataFrame(rows)
    ok = grid.dropna(subset=["score"]).sort_values("score", ascending=False)
    ledger_dir = config.LEDGER_DIR
    ledger_dir.mkdir(parents=True, exist_ok=True)
    grid.sort_values("score", ascending=False).to_csv(ledger_dir / "walkforward_grid.csv", index=False, encoding="utf-8-sig")
    base_roi = {y: float((per[y]["win_return"] / 100).mean() * 100) for y in per}
    jst = timezone(timedelta(hours=9))
    out = {"updated": datetime.now(jst).strftime("%Y-%m-%d %H:%M JST"), "model": a.model + ("(代用)" if models.is_standin(a.model) else ""),
           "val_years": list(per), "holdout_year": a.holdout, "all_horses_roi": {str(y): round(v, 1) for y, v in base_roi.items()},
           "engine": a.engine, "logloss": {str(y): {"market": round(v["nll_market"], 4), "model": round(v["nll_model"], 4), "races": v["races"]} for y, v in ll.items()},
           "top": [], "chosen": None, "holdout": None}
    for r in ok.head(6).itertuples():
        out["top"].append({"mix": r.mix, "ev_th": r.ev_th, "odds_cap": int(r.odds_cap), "n": int(r.n), "roi": round(r.roi, 1), "se": round(r.se, 1),
                           "years": {str(y): (None if pd.isna(getattr(r, f"roi_{y}")) else round(getattr(r, f"roi_{y}"), 1)) for y in per}})
    if ok.empty:
        log.warning("購入数の条件(合計%d点・各年%d点以上)を満たす設定がありません。設定は変更しません", MIN_BETS_TOTAL, MIN_BETS_YEAR)
    else:
        c = ok.iloc[0]
        out["chosen"] = out["top"][0]
        log.info("選ばれた設定: model_weight=%.2f EV>=%.2f オッズ<=%d  (検証 %d点 回収率%.1f%% ±%.1f)", c.mix, c.ev_th, c.odds_cap, c.n, c.roi, c.se)
        # ---- 本番テスト(設定の選択に使っていない最後の年) ----
        try:
            if a.engine == "win":
                te, hres = fit_predict_win(d, a.holdout, a.model, a.max_rows, a.iters)
                hb = _with_mkt(te)
            else:
                te, sg = fit_predict(d, a.holdout, a.model, a.max_rows, a.iters)
                hb = prep_bets(te, sg)
                hres = None
            hv = evaluate(hb, c.mix, c.ev_th, c.odds_cap)
            out["holdout"] = {"year": a.holdout, "races": int(hb["race_id"].nunique()), "n": hv["n"],
                              "roi": None if pd.isna(hv["roi"]) else round(hv["roi"], 1), "se": None if pd.isna(hv["se"]) else round(hv["se"], 1),
                              "hit": None if pd.isna(hv["hit"]) else round(hv["hit"], 1), "all_horses_roi": round(float((hb["win_return"] / 100).mean() * 100), 1),
                              "nll_market": None if not hres else round(hres["nll_market"], 4), "nll_model": None if not hres else round(hres["nll_model"], 4)}
            log.info("本番テスト %d年: %s", a.holdout, out["holdout"])
        except ValueError as e:
            log.warning("本番テスト(%d年)はデータが足りないため省略: %s", a.holdout, e)
        except Exception as e:
            log.warning("本番テストに失敗: %s", e)
        if not a.no_apply and not models.is_standin(a.model):
            (ledger_dir / "tuned.json").write_text(json.dumps(
                {"engine": "winmodel" if a.engine == "win" else "time", "market_model_weight": float(c.mix), "ev_threshold": float(c.ev_th), "max_odds_single": int(c.odds_cap),
                 "selected_at": out["updated"], "val_years": list(per), "roi": round(float(c.roi), 1), "se": round(float(c.se), 1), "n": int(c.n)},
                ensure_ascii=False, indent=1), encoding="utf-8")
            log.info("設定を ledger/tuned.json に保存しました(次回の予想から自動で使われます)")
        elif models.is_standin(a.model):
            log.info("代用モデルの結果なので、設定(tuned.json)は書きません")
    (ledger_dir / "walkforward.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("完了 (%.0f秒)", time.time() - t0)
    return out


if __name__ == "__main__":
    main()
