"""券種別の馬券戦略バックテスト.

入力: walkforward_eval.py が出力した oof.csv (out-of-sample 予測) + 任意で払戻データ
  払戻データ列: race_id, bet_type, combo, payout   (payout は 100円あたり)
    bet_type: tansho / fukusho / umaren / wide / umatan / sanrenpuku / sanrentan
    combo   : 馬番を "-" 区切り。umatan/sanrentan は着順通り、それ以外は昇順 ("3-7-12")

確率: モデルの単勝確率から Harville 式で連系の確率を計算
推定オッズ: 単勝オッズ由来の市場確率に同じ式を適用し、控除率で割り戻す (購入前に連系オッズが無い場合の近似)
  → 実際の連系オッズとはずれる (Harville は人気馬の2,3着確率を過大評価しがち)。
    連系オッズの時系列データがあれば必ずそちらに置き換えること。
的中時の払戻は払戻データの実額を使う。

  python bet_simulator.py --config keiba_loop.yaml --oof reports/baseline/oof.csv [--payouts data/payouts.csv]
"""
from __future__ import annotations

import argparse
import itertools
import pathlib

import numpy as np
import pandas as pd

import common as C

TAKEOUT = {"tansho": 0.20, "fukusho": 0.20, "umaren": 0.225, "wide": 0.225,
           "umatan": 0.25, "sanrenpuku": 0.25, "sanrentan": 0.275}   # JRA 標準控除率
ORDERED = {"umatan", "sanrentan"}
ALIASES = {"tan": "tansho", "fuku": "fukusho", "win": "tansho", "place": "fukusho", "quinella": "umaren",
           "exacta": "umatan", "trio": "sanrenpuku", "trifecta": "sanrentan"}


# 100円あたり払戻の上限 (JRA の歴代最高配当より十分大きい値)。これを超えるのは読み取りエラー (数字の連結など)
PAYOUT_CAP = {"tansho": 300_000, "fukusho": 100_000, "umaren": 3_000_000, "wide": 1_000_000,
              "umatan": 5_000_000, "sanrenpuku": 10_000_000, "sanrentan": 60_000_000}
SUSPECT_RATIO = 15.0   # 的中時の実オッズが、市場から推定したオッズの 15 倍を超えたら読み取りエラーとみなす


def normalize_payouts(p: pd.DataFrame) -> pd.DataFrame:
    """bet_type の別名 (tan/fuku 等) と combo の区切り ("12->6", "3,7") を揃える"""
    p = p.dropna(subset=["combo", "payout"]).copy()
    p["race_id"] = p["race_id"].astype(str)
    p["bet_type"] = p["bet_type"].astype(str).str.strip().replace(ALIASES)
    p["combo"] = p["combo"].astype(str).str.replace("->", "-", regex=False).str.replace(r"[,\s>→]+", "-", regex=True)
    p["payout"] = pd.to_numeric(p["payout"], errors="coerce")
    cap = p["bet_type"].map(PAYOUT_CAP)
    bad = p["payout"].isna() | (cap.notna() & (p["payout"] > cap))
    if bad.any():
        print(f"[warn] 払戻データの異常値 {int(bad.sum())} 行を除外 (上限超え・数値でない)。払戻データの読み取りを確認すること")
    p = p[~bad].copy()
    un = ~p["bet_type"].isin(ORDERED)
    p.loc[un, "combo"] = p.loc[un, "combo"].map(
        lambda c: "-".join(str(x) for x in sorted(int(v) for v in str(c).split("-") if v.isdigit())))
    return p


def harville(p: np.ndarray):
    """戻り値: dict bet_type -> {combo_tuple(index): prob}"""
    n = len(p)
    p = np.clip(p / p.sum(), 1e-9, None)
    p = p / p.sum()
    I = np.arange(n)
    r1 = 1 - p                                             # 1着が i のときの残り
    r2 = r1[:, None] - p[None, :]                          # 1着 i, 2着 j のときの残り
    ex = p[:, None] * p[None, :] / r1[:, None]             # 馬単 P(i→j)
    ex[I, I] = 0
    tri = ex[:, :, None] * p[None, None, :] / np.where(r2 > 1e-12, r2, np.inf)[:, :, None]
    tri[I, I, :] = 0
    tri[I, :, I] = 0
    tri[:, I, I] = 0
    # 三連単テンソルから各券種を集計
    in_top3 = tri.sum((1, 2)) + tri.sum((0, 2)) + tri.sum((0, 1))
    in_top2 = ex.sum(1) + ex.sum(0)
    pair3 = (tri.sum(2) + tri.sum(1) + tri.sum(0))         # 順序付き: i,j が (1,2)(1,3)(2,3) 着
    wide_m = pair3 + pair3.T
    fuku = in_top3 if n >= 8 else in_top2                  # 7頭以下は複勝2着まで
    out = {"tansho": {(i,): p[i] for i in range(n)},
           "fukusho": {(i,): fuku[i] for i in range(n)},
           "umatan": {(i, j): ex[i, j] for i in range(n) for j in range(n) if i != j},
           "umaren": {(i, j): ex[i, j] + ex[j, i] for i, j in itertools.combinations(range(n), 2)},
           "wide": {(i, j): wide_m[i, j] for i, j in itertools.combinations(range(n), 2)},
           "sanrentan": {(i, j, k): tri[i, j, k] for i, j, k in itertools.permutations(range(n), 3)}}
    out["sanrenpuku"] = {c: sum(tri[a, b, d] for a, b, d in itertools.permutations(c))
                         for c in itertools.combinations(range(n), 3)}
    return out


def combo_key(bt, nums):
    return "-".join(str(int(x)) for x in (nums if bt in ORDERED else sorted(nums)))


def simulate(o, payouts, bet_types, cfg):
    bc = cfg.get("bets", {})
    thr_list = bc.get("ev_thresholds", [1.0, 1.2, 1.5])
    max_tickets = bc.get("max_tickets", {"tansho": 2, "fukusho": 2, "umaren": 5, "wide": 5,
                                          "umatan": 6, "sanrenpuku": 10, "sanrentan": 20})
    min_prob = bc.get("min_prob", {"tansho": 0.03, "fukusho": 0.10, "umaren": 0.01, "wide": 0.03,
                                    "umatan": 0.005, "sanrenpuku": 0.003, "sanrentan": 0.001})
    pay = {}
    if payouts is not None:
        for r in payouts.itertuples(index=False):
            pay[(r.race_id, r.bet_type, str(r.combo))] = float(r.payout) / 100.0
    rec = []  # 1行 = レース × 券種 × 戦略
    suspects = []
    for rid, g in o.groupby("race_id", sort=False):
        if g["win_odds"].isna().any() or len(g) < 5 or len(g) > 18 or (1.0 / g["win_odds"]).sum() < 1.15:
            continue
        nums = g["umaban"].values
        pm = harville(g["pred_prob"].values)
        pk = harville(g["market_prob"].values)
        fin = pd.to_numeric(g["finish"], errors="coerce").values
        order = nums[np.argsort(np.where(np.isnan(fin), 99, fin))]
        for bt in bet_types:
            if bt != "tansho" and payouts is None:
                continue
            combos = list(pm[bt].keys())
            p = np.array([pm[bt][c] for c in combos])
            q = np.array([pk[bt][c] for c in combos])
            est_odds = (1 - TAKEOUT[bt]) / np.clip(q, 1e-6, None)
            if bt == "tansho":
                est_odds = g["win_odds"].values  # 単勝は実オッズ
            ev = p * est_odds

            def payout_of(c, est=None):
                key = combo_key(bt, [nums[i] for i in c])
                if bt == "tansho":
                    return float(g["win_odds"].values[c[0]]) if fin[c[0]] == 1 else 0.0
                v = pay.get((rid, bt, key), 0.0)
                if v > 0 and est is not None and v > SUSPECT_RATIO * est and v > 50:
                    suspects.append((rid, bt, key, v * 100, est))
                    return np.nan       # 読み取りエラーの疑い → このレースは集計から除外
                return v

            strategies = {"top1": [int(np.argmax(p))]}
            for t in thr_list:
                idx = np.where((ev >= t) & (p >= min_prob.get(bt, 0)))[0]
                idx = idx[np.argsort(-ev[idx])][: max_tickets.get(bt, 5)]
                strategies[f"EV>={t}"] = list(idx)
            for sname, idx in strategies.items():
                if not idx:
                    continue
                ret = sum(payout_of(combos[i], est_odds[i]) for i in idx)
                if not np.isfinite(ret):
                    continue
                rec.append(dict(race_id=rid, date=g["date"].iloc[0], bet_type=bt, strategy=sname,
                                stake=float(len(idx)), ret=ret, hit=int(ret > 0),
                                mean_p=float(p[idx].mean()), mean_ev=float(ev[idx].mean())))
    if suspects:
        sp = pd.DataFrame(suspects, columns=["race_id", "bet_type", "combo", "payout", "est_odds"]).drop_duplicates()
        print(f"[warn] 推定オッズの{SUSPECT_RATIO:g}倍を超える払戻 {len(sp)} 件を読み取りエラーの疑いとして除外。例:")
        print(sp.head(5).to_string(index=False))
    return pd.DataFrame(rec)


def summarize(rec):
    rows = []
    for (bt, st), g in rec.groupby(["bet_type", "strategy"]):
        g = g.sort_values("date")
        roi, lo, hi = C.race_bootstrap_roi(g["stake"].values, g["ret"].values)
        dd, streak = C.drawdown_stats(g["stake"].values, g["ret"].values)
        rows.append(dict(bet_type=bt, strategy=st, races=len(g), tickets=int(g["stake"].sum()),
                         race_hit_rate=g["hit"].mean(), roi=roi, roi_lo95=lo, roi_hi95=hi,
                         max_drawdown_units=dd, max_losing_streak=streak,
                         pred_ev=g["mean_ev"].mean()))
    return pd.DataFrame(rows).sort_values("roi", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--payouts")
    ap.add_argument("--bet-types", default="tansho,fukusho,umaren,wide,umatan,sanrenpuku,sanrentan")
    ap.add_argument("--blend-weight", type=float,
                    help="モデル確率と市場確率の幾何ブレンド重み (0=市場のみ,1=モデルのみ)。"
                         "未指定なら oof と同じ場所の metrics.json の blend_best_model_weight を使う")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    o = pd.read_csv(a.oof, parse_dates=["date"])
    if "umaban" not in o:
        raise SystemExit("oof.csv に umaban 列がありません (config の data.umaban を設定して再評価)")
    w = a.blend_weight
    mj = pathlib.Path(a.oof).parent / "metrics.json"
    if w is None and mj.exists():
        import json
        w = json.loads(mj.read_text(encoding="utf-8")).get("blend_best_model_weight")
    if w is not None and w < 1:
        lp = w * np.log(o["pred_prob"].clip(lower=1e-9)) + (1 - w) * np.log(o["market_prob"].clip(lower=1e-9))
        o["pred_prob"] = C.normalize_in_race(np.exp(lp), o["race_id"])
    payouts = normalize_payouts(C.load_table(a.payouts)) if a.payouts else None
    o["race_id"] = o["race_id"].astype(str)
    rec = simulate(o, payouts, a.bet_types.split(","), cfg)
    s = summarize(rec)
    out = pathlib.Path(a.out) if a.out else pathlib.Path(a.oof).parent / "bets.md"
    rec.to_csv(out.with_suffix(".csv"), index=False)
    L = ["# 券種別バックテスト", "",
         "- 単位: 1点100円 = 1。roi は払戻/購入額。roi_lo95-hi95 はレース単位ブートストラップ 95% 区間",
         "- pred_ev と実 roi の乖離が大きい券種は、確率またはオッズ推定が歪んでいる",
         "- 区間の下限が 1.0 を超えない限り「プラス収支の戦略」とは言えない",
         f"- 確率 = モデルと市場の幾何ブレンド (モデル重み {w if w is not None else 1.0})。"
         "重みを同じ期間で選んでいるので、最終判断はホールドアウト期間で行う", "",
         C.df_to_md(s), ""]
    if a.payouts is None:
        L.insert(2, "- ⚠ 払戻データ未指定のため単勝のみ")
    C.write_md(out, L)
    print("\n".join(L))


if __name__ == "__main__":
    main()
