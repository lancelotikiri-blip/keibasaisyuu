# -*- coding: utf-8 -*-
"""仮想購入の月別成績と、3分前オッズ→確定オッズの差を集計する(読み取りだけ。ファイルは書かない)"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import odds_track  # noqa: E402

TARGET, NEAR = 3.0, (2.0, 5.0)      # 発走3分前にいちばん近い記録を使う。2〜5分前に記録が無いレースは外す
BANDS = [(1, 3), (3, 10), (10, 30), (30, 1e9)]


def load_bets(since=None):
    out = []
    for name, kind in (("bets.csv", None), ("mark_bets.csv", "kind")):
        f = config.LEDGER_DIR / name
        if not f.exists():
            continue
        b = pd.read_csv(f, dtype={"race_id": str, "combo": str}, low_memory=False)
        b["種類"] = "本番の買い目" if kind is None else "印の記録:" + b[kind].astype(str)
        out.append(b[["race_id", "date", "種類", "stake", "payout", "status"]])
    if not out:
        return pd.DataFrame(columns=["race_id", "date", "種類", "stake", "payout", "status"])
    b = pd.concat(out, ignore_index=True)
    b = b[(b["status"] == "settled") & (b["stake"] > 0)]          # 返還・未確定は除く
    return b[b["date"] >= since] if since else b


def summarize(b, seed=0):
    """1グループの成績。95%の範囲はレース単位の復元抽出"""
    r = b.groupby(["date", "race_id"])[["stake", "payout"]].sum().sort_index()
    st, pb = r["stake"].to_numpy(float), r["payout"].fillna(0).to_numpy(float)
    lo = hi = np.nan
    if len(r) >= 20:
        ix = np.random.default_rng(seed).integers(0, len(r), (4000, len(r)))
        lo, hi = np.percentile(pb[ix].sum(1) / st[ix].sum(1) * 100, [2.5, 97.5])
    bal = np.r_[0, np.cumsum(pb - st)]
    return pd.Series({"レース": len(r), "点数": len(b), "的中率%": (b["payout"] > 0).mean() * 100, "投資": st.sum(), "回収率%": pb.sum() / st.sum() * 100,
                      "下限": lo, "上限": hi, "最大の落ち込み": (np.maximum.accumulate(bal) - bal).max()})


def odds_gap(since=None):
    """単勝の全馬について、3分前のオッズと確定オッズを並べる"""
    fin = pd.read_csv(config.LEDGER_DIR / "new_ml_rows.csv", dtype={"race_id": str}, low_memory=False,
                      usecols=["race_id", "um", "odds", "post_time"])
    fin = fin.dropna(subset=["um", "odds"]).assign(um=lambda x: x["um"].astype(int))
    post = fin.dropna(subset=["post_time"]).drop_duplicates("race_id").set_index("race_id")["post_time"]
    rows = []
    for f in sorted((config.LEDGER_DIR / odds_track.LOG_DIR).glob("*.csv.gz")):
        day = f.name[:10]
        if since and day < since:
            continue
        d = odds_track.load_day(day)
        d = d[(d["bet_type"] == "tan") & d["race_id"].isin(post.index)].copy()
        if d.empty:
            continue
        pt = pd.to_datetime(day + " " + d["race_id"].map(post).astype(str), errors="coerce")
        d["mtp"] = (pt - d["ts"]).dt.total_seconds() / 60
        d = d[d["mtp"].between(*NEAR)]
        d["_g"] = (d["mtp"] - TARGET).abs()
        d = d.sort_values("_g").drop_duplicates(["race_id", "combo"])
        rows.append(d.assign(um=d["combo"].astype(int))[["race_id", "um", "odds", "mtp"]].rename(columns={"odds": "o3"}))
    if not rows:
        return pd.DataFrame(columns=["race_id", "um", "o3", "mtp", "odds", "ratio"])
    m = pd.concat(rows).merge(fin[["race_id", "um", "odds"]], on=["race_id", "um"])
    m = m[(m["o3"] > 1) & (m["odds"] > 1)]
    return m.assign(ratio=m["odds"] / m["o3"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="この日以降だけ (例 2026-12-01)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    b = load_bets(a.since)
    if b.empty:
        print("精算済みの買い目がありません")
    else:
        print(f"■ 種類別 ({b['date'].min()}〜{b['date'].max()}、仮想購入)")
        print(pd.DataFrame({k: summarize(g) for k, g in b.groupby("種類")}).T.round(1).to_string())
        print("\n■ 月別")
        b = b.assign(月=b["date"].str[:7])
        print(pd.DataFrame({k: summarize(g) for k, g in b.groupby(["種類", "月"])}).T.round(1).to_string())
        print("※ 20レース未満は範囲を出さない")
    g = odds_gap(a.since)
    print(f"\n■ 単勝オッズ 確定÷3分前 ({g['race_id'].nunique()}レース・{len(g)}頭)")
    for lo, hi in BANDS:
        x = g.loc[(g["o3"] >= lo) & (g["o3"] < hi), "ratio"]
        if len(x):
            q = x.quantile([.1, .5, .9]).round(3).tolist()
            print(f"  {lo}〜{'' if hi > 1e8 else hi}倍: {len(x)}頭  中央値 {q[1]}  (10%点 {q[0]} / 90%点 {q[2]})")


if __name__ == "__main__":
    main()
