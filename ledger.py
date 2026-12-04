# -*- coding: utf-8 -*-
"""台帳(予想・購入・払戻・確定レース)の読み書き。ledger/ フォルダのCSVに全部残る"""
import contextlib
import pandas as pd

import config

BET_COLS = ["race_id", "date", "race_name", "bet_type", "combo", "stake", "odds", "prob", "ev", "status", "payout", "profit", "reason", "track"]


def path(name):
    config.LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    return config.LEDGER_DIR / name


def read(name, cols=None, **kw):
    p = path(name)
    if p.exists():
        return pd.read_csv(p, dtype={"combo": str, "race_id": str}, **kw)
    return pd.DataFrame(columns=cols or [])


def write(df, name):
    df.to_csv(path(name), index=False, encoding="utf-8-sig")


def append(df, name, cols=None):
    old = read(name, cols)
    new = pd.concat([old, df], ignore_index=True) if len(old) else df
    write(new, name)
    return new


def read_bets():
    """買い目の台帳。track: buy=実際に買う(提案する)買い目 / all=全レースの基準(予想1位の単勝100円)"""
    b = read("bets.csv", BET_COLS)
    if "track" not in b.columns:
        b["track"] = "buy"
    b["track"] = b["track"].fillna("buy")
    return b


def bankroll():
    b = read_bets()
    b = b[b["track"] == "buy"]
    prof = pd.to_numeric(b.loc[b["status"] == "settled", "profit"], errors="coerce").sum() if len(b) else 0
    pend = pd.to_numeric(b.loc[b["status"] == "pending", "stake"], errors="coerce").sum() if len(b) else 0
    return config.INITIAL_BANKROLL + prof - pend, prof


def summary_text():
    b = read_bets()
    s = b[(b["status"] == "settled") & (b["track"] == "buy")].copy()
    if s.empty:
        return "確定済みの購入はまだありません。"
    for c in ("stake", "payout", "profit"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    inv, ret = s["stake"].sum(), s["payout"].sum()
    lines = [f"確定レース {s['race_id'].nunique()} / 購入 {len(s)}点",
             f"投資額 {inv:,.0f}円  回収額 {ret:,.0f}円  損益 {ret - inv:+,.0f}円  回収率 {ret / inv * 100:.1f}%",
             f"的中 {int((s['payout'] > 0).sum())}点 (的中率 {(s['payout'] > 0).mean() * 100:.1f}%)", "券種別:"]
    g = s.groupby("bet_type").agg(点数=("stake", "size"), 投資=("stake", "sum"), 回収=("payout", "sum"))
    g["回収率%"] = (g["回収"] / g["投資"] * 100).round(1)
    lines.append(g.to_string())
    return "\n".join(lines)


@contextlib.contextmanager
def lock():
    """台帳を書き換える間の排他(予想の作り直しと、締切直前の監視が同時に台帳を書いても壊れないようにする)"""
    try:
        import fcntl
    except ImportError:          # Windowsなどでは排他なしで進める
        yield
        return
    f = open(path(".lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(f, fcntl.LOCK_UN)
        finally:
            f.close()


def archive(old, why, ts):
    """買い目を変更するとき、変更前の買い目(理由つき)を bets_prev.csv に残す"""
    if old is None or not len(old):
        return
    o = old[BET_COLS].copy()
    o["replaced_at"] = ts
    o["why"] = why
    prev = read("bets_prev.csv")
    write(pd.concat([prev, o], ignore_index=True) if len(prev) else o, "bets_prev.csv")
