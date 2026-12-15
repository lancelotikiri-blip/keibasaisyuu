"""印と印からの買い目を、実際には買っていないが 100円ずつ買ったことにして記録する(投資と回収)。

ledger/mark_bets.csv に1点1行で貯める。marks.json は2週間で消えるが、こちらはずっと残す。
- 印: 印の付いた馬それぞれの 単勝・複勝 を 100円ずつ
- 買い目: 印からの買い目(◎軸)を 1点 100円ずつ
- 固さケリー: 固さ30%以上・期待値1超えのときの馬連1点(firmbet.py)。100円ずつと、1/4ケリーの仮想資金(kelly 列)の両方で集計
結果が出る前の行は status=pending で、再予想で印が変わると付け直す。確定した行(settled)は変えない。
"""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd

import config

FILE = "mark_bets.csv"
COLS = ["race_id", "date", "venue", "race_no", "race_name", "grade", "kind", "mark", "bet_type", "combo",
        "stake", "status", "payout", "recorded_at", "kelly"]
STAKE = 100
BT = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複", "umatan": "馬単", "sanrentan": "三連単"}
JST = timezone(timedelta(hours=9))


def path():
    return config.LEDGER_DIR / FILE


def read():
    p = path()
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(p, dtype={"race_id": str, "combo": str}).reindex(columns=COLS)


def _rows(rid, v):
    base = {"race_id": rid, "date": str(v.get("date", "")), "venue": v.get("venue", ""), "race_no": v.get("race_no"),
            "race_name": v.get("race_name", ""), "grade": v.get("grade") or ""}
    out = []
    for h in v.get("horses", []):
        if h.get("mark"):
            for bt in ("tan", "fuku"):
                out.append({**base, "kind": "印", "mark": h["mark"], "bet_type": bt, "combo": str(int(h["um"]))})
    for b in v.get("bets", []):
        out.append({**base, "kind": "買い目", "mark": "◎軸", "bet_type": b["type"], "combo": str(b["combo"])})
    fb = v.get("firm_bet") or {}
    if fb.get("buy"):
        out.append({**base, "kind": "固さケリー", "mark": f"固さ{fb.get('firm')}%", "bet_type": "umaren", "combo": str(fb["combo"]),
                    "kelly": fb.get("kelly")})
    return out


def update(mj, fin, pay):
    """mj: marks.json の中身。fin: {(race_id, 馬番): 着順}。pay: {(race_id, 券種, 組): 100円あたりの払戻}"""
    old = read()
    now = datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    settled = old[old["status"] != "pending"]
    done_ids = set(settled["race_id"].astype(str))
    keep_pending = old[(old["status"] == "pending") & ~old["race_id"].astype(str).isin(mj.keys())]
    paid = {r for r, _, _ in pay}
    new = []
    for rid, v in mj.items():
        if rid in done_ids:
            continue
        ums = {int(h["um"]) for h in v.get("horses", [])}
        done = rid in paid and any((rid, u) in fin for u in ums)
        for r in _rows(rid, v):
            r.update(stake=STAKE, recorded_at=now, status="pending", payout=None)
            if done:
                horses = [int(u) for u in r["combo"].replace("->", "-").split("-")]
                if any((rid, u) not in fin for u in horses):            # 出走取消・除外の馬を含む → 返還
                    r.update(status="返還", payout=float(STAKE))
                else:
                    r.update(status="settled", payout=float(pay.get((rid, r["bet_type"], r["combo"]), 0.0)) * STAKE / 100)
            new.append(r)
    df = pd.concat([settled, keep_pending, pd.DataFrame(new, columns=COLS)], ignore_index=True)
    df = df.sort_values(["date", "race_id", "kind", "mark", "bet_type", "combo"], kind="stable")[COLS]
    if not df.equals(old.reindex(columns=COLS)) or not path().exists():
        df.to_csv(path(), index=False, encoding="utf-8")
    return df


def summary(df=None):
    """サイト用: 確定した分の投資・回収(印別・券種別・月別・累計の推移)"""
    df = read() if df is None else df
    if df is None or df.empty:
        return None
    s = df[df["status"] != "pending"].copy()
    pend = df[df["status"] == "pending"]
    fp = pend[pend["kind"] == "固さケリー"]
    firm_pending = [{"date": str(r.date), "race": f"{r.venue}{int(float(r.race_no)) if pd.notna(r.race_no) else ''}R {r.race_name}",
                     "combo": r.combo, "firm": r.mark, "kelly": None if pd.isna(r.kelly) else round(float(r.kelly) * 100, 1)}
                    for r in fp.itertuples()]
    if s.empty:
        return {"n_races": 0, "pending_races": int(pend["race_id"].nunique()), "pending_stake": int(pend["stake"].sum()),
                "firm_pending": firm_pending}
    s["stake"] = pd.to_numeric(s["stake"], errors="coerce").fillna(0)
    s["payout"] = pd.to_numeric(s["payout"], errors="coerce").fillna(0)
    s["hit"] = (s["payout"] > 0) & (s["status"] == "settled")

    def agg(g):
        st, py = float(g["stake"].sum()), float(g["payout"].sum())
        return {"n": int(len(g)), "races": int(g["race_id"].nunique()), "hit": int(g["hit"].sum()), "stake": int(st),
                "payout": int(round(py)), "profit": int(round(py - st)), "roi": round(py / st * 100, 1) if st else None}

    out = {"n_races": int(s["race_id"].nunique()), "pending_races": int(pend["race_id"].nunique()),
           "pending_stake": int(pd.to_numeric(pend["stake"], errors="coerce").sum()),
           "first": str(s["date"].min()), "last": str(s["date"].max())}
    out["total"] = {k: agg(g) for k, g in s.groupby("kind")}
    fk = s[s["kind"] == "固さケリー"]
    s = s[s["kind"] != "固さケリー"]                       # 合計・月別などは印と買い目だけ(固さケリーは別に出す)
    if len(fk):
        import firmbet
        fk = fk.sort_values(["date", "race_no", "race_id"])
        out["firm"] = {**agg(fk), "start": firmbet.START,
                       "bank": firmbet.bankroll([(str(r.date), r.kelly if pd.notna(r.kelly) else 0, r.payout / r.stake * 100 if r.stake else 0)
                                                for r in fk.itertuples()]),
                       "list": [{"date": str(r.date), "race": f"{r.venue}{int(float(r.race_no)) if pd.notna(r.race_no) else ''}R {r.race_name}",
                                 "combo": r.combo, "firm": r.mark, "kelly": None if pd.isna(r.kelly) else round(float(r.kelly) * 100, 1),
                                 "status": r.status, "payout": int(round(r.payout))} for r in fk.sort_values("date", ascending=False).head(50).itertuples()]}
    out["firm_pending"] = firm_pending
    if s.empty:
        return out
    out["all"] = agg(s)
    mo = ["◎", "○", "▲", "△", "☆", "×"]
    m = s[s["kind"] == "印"]
    out["marks"] = [{"mark": mk, "type": BT.get(bt, bt), **agg(g)} for mk in mo for bt in ("tan", "fuku")
                    for g in [m[(m["mark"] == mk) & (m["bet_type"] == bt)]] if len(g)]
    b = s[s["kind"] == "買い目"]
    out["bets"] = [{"type": BT[bt], **agg(g)} for bt in BT for g in [b[b["bet_type"] == bt]] if len(g)]
    s["month"] = s["date"].astype(str).str[:7]
    out["months"] = [{"month": mo_, "kind": k, **agg(g)} for (mo_, k), g in s.groupby(["month", "kind"])]
    d = s.groupby(["date", "kind"]).agg(stake=("stake", "sum"), payout=("payout", "sum")).reset_index()
    cum = []
    for k, g in d.groupby("kind"):
        g = g.sort_values("date")
        g["cs"], g["cp"] = g["stake"].cumsum(), g["payout"].cumsum()
        cum += [{"kind": k, "date": r.date, "stake": int(r.cs), "payout": int(round(r.cp))} for r in g.itertuples()]
    out["cum"] = cum
    out["recent"] = [{"date": r.date, "race_id": r.race_id, "race": f"{r.venue}{int(float(r.race_no)) if pd.notna(r.race_no) else ''}R {r.race_name}",
                      "kind": r.kind, "mark": r.mark, "type": BT.get(r.bet_type, r.bet_type), "combo": r.combo,
                      "payout": int(round(r.payout))}
                     for r in s[s["hit"]].sort_values("date", ascending=False).head(30).itertuples()]
    return out
