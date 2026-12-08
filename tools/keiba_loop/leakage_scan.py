"""データ側のリーク (未来情報の混入) を機械的に検出する.

チェック内容:
  A. availability 宣言: post_race / unknown の特徴量が features に入っていないか
  B. 名前パターン: 上がり・タイム・着差・通過順・確定オッズ・払戻 など当該レース結果を示す名前
  C. 単独で強すぎる特徴量: 1変数で勝ち馬判別 AUC > 0.85 は結果そのものの疑い
  D. 初出走時の履歴特徴量: 馬の初出走行で「過去成績系」が非欠損 → 当該レースや未来を含む集計の疑い
  E. 当該レース結果との一致: 特徴量 == 着順 / 確定オッズ と高相関
  G. 欠損パターンのリーク: 値が「ある馬」と「無い馬」で、市場の予想以上に勝率が違う
     (例: 後から一括取得した血統・調教データが、その後も現役を続けた馬にだけ付いている = 生存バイアス)
  H. 学習時と本番時のずれ: 最新の年だけ欠損率が急に増えた特徴量 (本番データの取り込みで列が抜けている)
  F. データ整合: (race_id, horse_id) 重複、レース内頭数のばらつき、日付の欠損

コード側のリーク (ランダム分割・shift 漏れ・全期間での fit) は keiba-leakage-hunter エージェントで grep する。

  python leakage_scan.py --config keiba_loop.yaml [--out reports/leakage.md]
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

import common as C

POST_RACE_PATTERNS = [
    r"agari(?!.*(prev|lag|past|last_?\d|avg|mean|best))", r"last_?3f(?!.*(prev|lag|past|avg|mean|best))",
    r"上がり(?!.*(前走|過去|平均|最高))", r"着差", r"margin", r"(^|_)time($|_)", r"走破",
    r"corner", r"通過", r"passing", r"確定", r"final_?odds", r"payout", r"払戻", r"result",
    r"finish", r"着順(?!.*(前走|過去|平均))", r"pace_actual", r"実際", r"weight_diff_actual",
]
HISTORY_HINTS = [r"prev", r"lag", r"past", r"前走", r"過去", r"rate", r"率", r"avg", r"mean",
                 r"best", r"career", r"通算", r"rolling", r"_n\d", r"last\d"]


def auc(x, y):
    ok = x.notna()
    x, y = x[ok], y[ok]
    if y.nunique() < 2 or len(x) < 200:
        return np.nan
    r = x.rank()
    n1 = y.sum()
    n0 = len(y) - n1
    a = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(max(a, 1 - a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out", default="reports/leakage.md")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    d = cfg["data"]
    df = C.load_data(cfg, a.data)
    feats = list(cfg["features"])
    avail = cfg.get("availability", {}) or {}
    win = (pd.to_numeric(df[d["finish"]], errors="coerce") == 1).astype(int)
    fin = pd.to_numeric(df[d["finish"]], errors="coerce")
    issues = []  # (severity, feature, check, message)

    # A
    for f in feats:
        v = avail.get(f)
        if v is None:
            issues.append(("WARN", f, "A", "availability 未宣言。いつ確定する情報か yaml に書く"))
        elif v == "post_race":
            issues.append(("FAIL", f, "A", "レース後に確定する情報が特徴量に入っている"))
        elif v == "race_close" and cfg.get("eval", {}).get("bet_timing") != "race_close":
            issues.append(("WARN", f, "A", "締切直前の情報 (確定オッズ等)。購入タイミングより後なら使えない"))

    # B
    for f in feats:
        lf = f.lower()
        if any(re.search(p, lf) for p in POST_RACE_PATTERNS) and avail.get(f) not in ("pre_entry", "pre_race_day", "race_morning"):
            issues.append(("WARN", f, "B", "名前が当該レース結果を示唆。前走以前の値 (shift 済み) か確認"))

    # C, E
    for f in feats:
        x = pd.to_numeric(df[f], errors="coerce")
        if x.notna().sum() < 200:
            continue
        au = auc(x, win)
        if np.isfinite(au) and au > 0.85:
            issues.append(("FAIL", f, "C", f"単独で勝ち馬判別 AUC={au:.3f}。結果情報の混入を強く疑う"))
        elif np.isfinite(au) and au > 0.75:
            issues.append(("WARN", f, "C", f"単独 AUC={au:.3f}。オッズ/人気系以外でこの値なら要確認"))
        ok = x.notna() & fin.notna()
        if ok.sum() > 200:
            rho = pd.Series(x[ok]).rank().corr(fin[ok].rank())
            if abs(rho) > 0.8:
                issues.append(("FAIL", f, "E", f"着順と順位相関 {rho:+.3f}。ほぼ着順そのもの"))
        if f != d["win_odds"] and d["win_odds"] in df:
            o = pd.to_numeric(df[d["win_odds"]], errors="coerce")
            ok = x.notna() & o.notna()
            if ok.sum() > 200 and abs(x[ok].rank().corr(o[ok].rank())) > 0.97:
                issues.append(("WARN", f, "E", "確定単勝オッズとほぼ同一。購入時点で取得できる値か確認"))

    # D
    first = ~df.duplicated(subset=[d["horse_id"]], keep="first")
    for f in feats:
        lf = f.lower()
        if any(re.search(p, lf) for p in HISTORY_HINTS):
            nn = df.loc[first, f].notna() & (pd.to_numeric(df.loc[first, f], errors="coerce").fillna(0) != 0)
            rate = float(nn.mean()) if first.sum() else 0.0
            if rate > 0.2:
                issues.append(("WARN", f, "D", f"初出走行の {rate*100:.0f}% で非欠損・非ゼロ。データ開始前の履歴なら可、"
                               "そうでなければ当該レース/未来を含む集計の疑い"))

    # G: 欠損パターン
    if d["win_odds"] in df:
        inv = 1.0 / pd.to_numeric(df[d["win_odds"]], errors="coerce")
        mp = inv / inv.groupby(df[d["race_id"]]).transform("sum")
        yr = df[d["date"]].dt.year
        for f in feats:
            has = df[f].notna()
            cov = has.mean()
            if cov < 0.02 or cov > 0.98:
                continue
            covy = has.groupby(yr).mean()
            worst = None   # (gap, year, r_has, r_na) 年ごとに比較 (カバー率が年で変わると全期間では薄まる)
            for y_, idx in has.groupby(yr).groups.items():
                h_ = has.loc[idx]
                if h_.sum() < 1000 or (~h_).sum() < 1000:
                    continue
                w_, m_ = win.loc[idx], mp.loc[idx]
                r1 = w_[h_].sum() / m_[h_].sum()
                r0 = w_[~h_].sum() / m_[~h_].sum()
                if worst is None or abs(r1 - r0) > worst[0]:
                    worst = (abs(r1 - r0), y_, r1, r0)
            if worst is None:
                continue
            gap, y_, r1, r0 = worst
            msg = (f"{y_}年: 値あり 実勝率/市場={r1:.2f}, 欠損 {r0:.2f} (1.00 が中立)。年別カバー率 {covy.min():.0%}〜{covy.max():.0%}。"
                   "値があること自体が結果を示している疑い (後から取得したデータの生存バイアス等)")
            if gap > 0.15:
                issues.append(("FAIL", f, "G", msg))
            elif gap > 0.07:
                issues.append(("WARN", f, "G", msg))

    # F
    dup = df.duplicated(subset=[d["race_id"], d["horse_id"]]).sum()
    if dup:
        issues.append(("FAIL", "-", "F", f"(race_id, horse_id) 重複 {dup} 行"))
    wins_per_race = win.groupby(df[d["race_id"]]).sum()
    bad = int((wins_per_race != 1).sum())
    if bad:
        issues.append(("WARN", "-", "F", f"1着が1頭でないレース {bad} 件 (同着/中止/欠損)。評価から除外推奨"))
    ok = C.complete_race_mask(df[d["win_odds"]], df[d["race_id"]], df[d["field_size"]] if d.get("field_size") in df else None)
    n_inc = df.loc[~ok, d["race_id"]].nunique()
    if n_inc:
        issues.append(("WARN", "-", "F", f"出走馬の行が欠けたレース {n_inc} 件 (sum(1/odds)<1.15 または行数<頭数の8割)。"
                       "レース内正規化で残った馬の確率が過大になり回収率が水増しされる → 評価から除外 (walkforward_eval は自動除外)"))
    if df[d["date"]].isna().any():
        issues.append(("FAIL", "-", "F", "日付欠損あり。時系列分割が壊れる"))

    # H: 最新の年だけ欠損が増えた特徴量 (train/serve skew)
    dt = pd.to_datetime(df[d["date"]], errors="coerce")
    yr = dt.dt.year
    last = yr.max()
    if yr.nunique() >= 2:
        for f in feats:
            if f not in df:
                continue
            na = df[f].isna()
            r_last = na[yr == last].mean()
            r_prev = na[yr == last - 1].mean()
            if r_last - r_prev >= 0.5:
                issues.append(("FAIL", f, "H", f"{last}年の欠損率 {r_last:.0%} (前年 {r_prev:.0%})。本番データで列が抜けている。"
                                               "学習時と予想時で値が違うので、取り込みを直すか特徴量から外す"))
            elif r_last - r_prev >= 0.2:
                issues.append(("WARN", f, "H", f"{last}年の欠損率 {r_last:.0%} (前年 {r_prev:.0%})"))

    order = {"FAIL": 0, "WARN": 1}
    issues.sort(key=lambda t: order[t[0]])
    nf = sum(1 for i in issues if i[0] == "FAIL")
    L = ["# リークスキャン結果", "",
         f"- FAIL {nf} 件 / WARN {len(issues) - nf} 件 (FAIL が 0 になるまで他の実験結果は信用しない)", "",
         "| 重大度 | 特徴量 | チェック | 内容 |", "|---|---|---|---|"]
    L += [f"| {s} | {f} | {c} | {m} |" for s, f, c, m in issues]
    C.write_md(__import__("pathlib").Path(a.out), L)
    print("\n".join(L))
    raise SystemExit(1 if nf else 0)


if __name__ == "__main__":
    main()
