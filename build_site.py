# -*- coding: utf-8 -*-
"""台帳(ledger/)から、成績・予想・買い目を見られるホームページ(docs/index.html)を作る"""
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config
import graded_races
import ledger
import odds_track

log = logging.getLogger("keiba")
JST = timezone(timedelta(hours=9))
BT = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}


def _f(x, nd=None):
    if pd.isna(x):
        return None
    return round(float(x), nd) if nd is not None else float(x)


def perf(st):
    inv, ret = st["stake"].sum(), st["payout"].sum()
    kpi = {"invest": _f(inv), "ret": _f(ret), "profit": _f(ret - inv), "roi": _f(ret / inv * 100, 1) if inv else None,
           "hit": _f((st["payout"] > 0).mean() * 100, 1) if len(st) else None,
           "races": int(st["race_id"].nunique()), "bets": int(len(st)),
           "bankroll": _f(config.INITIAL_BANKROLL + (ret - inv)), "initial": config.INITIAL_BANKROLL}
    curve = []
    if len(st):
        d = st.groupby("date").agg(invest=("stake", "sum"), ret=("payout", "sum")).sort_index()
        d["profit"] = d["ret"] - d["invest"]
        d["cum"] = d["profit"].cumsum()
        curve = [{"date": k, "profit": _f(r.profit), "cum": _f(r.cum), "bankroll": _f(config.INITIAL_BANKROLL + r.cum)}
                 for k, r in d.iterrows()]
    by_type = []
    for bt, g in st.groupby("bet_type"):
        by_type.append({"type": BT.get(bt, bt), "n": int(len(g)), "invest": _f(g["stake"].sum()), "ret": _f(g["payout"].sum()),
                        "roi": _f(g["payout"].sum() / g["stake"].sum() * 100, 1), "hit": _f((g["payout"] > 0).mean() * 100, 1)})
    by_day, by_month = [], []
    if len(st):
        for key, out in (("date", by_day), ("month", by_month)):
            g = st.assign(month=st["date"].astype(str).str[:7]).groupby(key).agg(
                races=("race_id", "nunique"), n=("stake", "size"), invest=("stake", "sum"), ret=("payout", "sum")).sort_index(ascending=False)
            for k, r in g.iterrows():
                out.append({"key": k, "races": int(r.races), "n": int(r.n), "invest": _f(r.invest), "ret": _f(r.ret),
                            "profit": _f(r.ret - r.invest), "roi": _f(r.ret / r.invest * 100, 1)})
    return {"kpi": kpi, "curve": curve, "by_type": by_type, "by_day": by_day, "by_month": by_month}


MK_BET = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}


def marks_data():
    """ledger/marks.json(印と印からの買い目)に、確定したレースの着順・払戻をつけて返す"""
    try:
        mj = json.loads((config.LEDGER_DIR / "marks.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "marks.json").exists() else {}
    except Exception:
        mj = {}
    try:
        bt = json.loads((config.LEDGER_DIR / "marks_votes_backtest.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "marks_votes_backtest.json").exists() else None
    except Exception:
        bt = None
    if not mj:
        return [], None, bt
    fin, pay = {}, {}
    try:
        nr = pd.read_csv(config.LEDGER_DIR / "new_ml_rows.csv", usecols=["race_id", "um", "finish_rank"], dtype={"race_id": str})
        nr = nr[nr["race_id"].isin(mj.keys())]
        fin = {(r, int(u)): f for r, u, f in zip(nr["race_id"], nr["um"], nr["finish_rank"]) if pd.notna(f)}
        pn = pd.read_csv(config.LEDGER_DIR / "payouts_new.csv", dtype={"race_id": str, "combo": str})
        pn = pn[pn["race_id"].isin(mj.keys())]
        pay = {(r, b, c): float(v) for r, b, c, v in zip(pn["race_id"], pn["bet_type"], pn["combo"], pn["payout"])}
    except Exception:
        pass
    paid = {r for r, _, _ in pay}
    try:                                     # 印・買い目を 100円ずつ買ったことにした記録(ledger/mark_bets.csv)
        import marklog
        marklog.update(mj, fin, pay)
    except Exception as e:
        print("印の収支の記録に失敗:", e)
    out, rec = [], {"races": 0, "bets": {}, "marks": {}}
    for rid, v in mj.items():
        v = {**v, "race_id": rid}
        done = any((rid, h["um"]) in fin for h in v.get("horses", [])) and rid in paid
        hs = []
        for h in v.get("horses", []):
            f = fin.get((rid, h["um"]))
            hs.append({**h, "fin": int(f) if f is not None and pd.notna(f) else None})
        v["horses"] = sorted(hs, key=lambda h: h["rank"])
        bl = []
        for b in v.get("bets", []):
            r_ = pay.get((rid, b["type"], str(b["combo"])), 0.0) if done else None
            bl.append({"type": MK_BET.get(b["type"], b["type"]), "key": b["type"], "combo": b["combo"], "ret": r_})
            if done:
                q = rec["bets"].setdefault(MK_BET.get(b["type"], b["type"]), {"n": 0, "hit": 0, "ret": 0.0})
                q["n"] += 1; q["hit"] += int(r_ > 0); q["ret"] += r_
        v["bets"] = bl
        fb = v.get("firm_bet")
        if fb and fb.get("buy") and done:
            v["firm_bet"] = {**fb, "ret": pay.get((rid, "umaren", str(fb["combo"])), 0.0)}
        v["done"] = bool(done)
        if done:
            rec["races"] += 1
            for h in hs:
                if h["mark"] and h["fin"] is not None:
                    q = rec["marks"].setdefault(h["mark"], {"n": 0, "win": 0, "top3": 0})
                    q["n"] += 1; q["win"] += int(h["fin"] == 1); q["top3"] += int(h["fin"] <= 3)
        out.append(v)
    out.sort(key=lambda v: (str(v.get("date")), str(v.get("venue")), v.get("race_no") or 0))
    lim = (datetime.now(JST) - timedelta(days=3)).strftime("%Y-%m-%d")
    out = [v for v in out if str(v.get("date")) >= lim]
    return out, (rec if rec["races"] else None), bt


def collect():
    bets = ledger.read_bets()
    for c in ("stake", "payout", "profit", "odds", "prob", "ev"):
        if c in bets:
            bets[c] = pd.to_numeric(bets[c], errors="coerce")
    stall = bets[bets["status"] == "settled"].copy()
    pend = bets[(bets["status"] == "pending") & (bets["track"] == "buy")].copy()
    pend_all = bets[(bets["status"] == "pending") & (bets["track"] == "all")].copy()
    perfs = {"buy": perf(stall[stall["track"] == "buy"]), "all": perf(stall[stall["track"] == "all"])}
    # 買うレースは「すべての予想」用の行が購入と同じ買い目なので、履歴では重複させない
    bought = set(bets.loc[bets["track"] == "buy", "race_id"].astype(str))
    bets = bets[~((bets["track"] == "all") & bets["race_id"].astype(str).isin(bought))]
    allb = bets.sort_values(["date", "race_id"], ascending=[False, True])
    history = []
    for r in allb.itertuples():
        reason = getattr(r, "reason", None)
        history.append({"date": r.date, "race_id": str(r.race_id), "race": r.race_name, "track": r.track, "type": BT.get(r.bet_type, r.bet_type), "combo": str(r.combo),
                        "stake": _f(r.stake), "odds": _f(r.odds, 1), "prob": _f(r.prob * 100, 2) if pd.notna(r.prob) else None, "ev": _f(r.ev, 2),
                        "status": r.status, "payout": _f(r.payout), "profit": _f(r.profit),
                        "reason": reason if isinstance(reason, str) else ""})
    # 予想(結果待ちのレース)
    pr = ledger.read("predictions.csv")
    pe = ledger.read("pending_entries.csv", usecols=["race_id"]) if (config.LEDGER_DIR / "pending_entries.csv").exists() else pd.DataFrame(columns=["race_id"])
    waiting = set(pe["race_id"].astype(str)) if len(pe) else set()
    try:
        gj = json.loads((config.LEDGER_DIR / "grades.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "grades.json").exists() else {}
    except Exception:
        gj = {}
    upcoming = []
    if len(pr):
        pr["race_id"] = pr["race_id"].astype(str)
        pr = pr[pr["race_id"].isin(waiting)]
        for rid, g in pr.groupby("race_id"):
            g = g.sort_values("pred_rank")
            h = g.iloc[0]
            bl = pend[pend["race_id"].astype(str) == rid]
            al = pend_all[pend_all["race_id"].astype(str) == rid]
            upcoming.append({
                "race_id": rid, "grade": (gj.get(rid) or {}).get("grade"), "score": (gj.get(rid) or {}).get("score"), "gparts": (gj.get(rid) or {}).get("parts"),
                "gnote": (gj.get(rid) or {}).get("why"), "ifbuy": (gj.get(rid) or {}).get("ifbuy"), "gmode": (gj.get(rid) or {}).get("mode"), "date": h.get("date"), "venue": h.get("venue"), "race_no": _f(h.get("race_no")),
                "race_name": h.get("race_name") if pd.notna(h.get("race_name")) else "", "post_time": h.get("post_time") if pd.notna(h.get("post_time")) else "",
                "course": h.get("course") if pd.notna(h.get("course")) else "",
                "horses": [{"um": int(r.um), "name": r.name, "jockey": r.jockey if pd.notna(r.jockey) else "", "odds": _f(r.odds, 1),
                            "p_win": _f(r.p_win * 100, 1), "p_top3": _f(r.p_top3 * 100, 1), "rank": int(r.pred_rank)} for r in g.head(6).itertuples()],
                "bets": [{"type": BT.get(r.bet_type, r.bet_type), "combo": r.combo, "stake": _f(r.stake), "odds": _f(r.odds, 1),
                          "prob": _f(r.prob * 100, 2), "ev": _f(r.ev, 2),
                          "reason": r.reason if isinstance(getattr(r, "reason", None), str) else ""} for r in bl.itertuples()],
                "base": [{"type": BT.get(r.bet_type, r.bet_type), "combo": r.combo, "stake": _f(r.stake), "odds": _f(r.odds, 1)} for r in al.head(1).itertuples()],
                "limits": {"races": config.MAX_RACES_PER_DAY, "budget": config.DAY_BUDGET}})
        upcoming.sort(key=lambda r: (str(r["date"]), str(r["venue"]), r["race_no"] or 0))
    # モデル
    model = None
    cp = config.OUTPUT_DIR / "comparison.csv"
    if cp.exists():
        c = pd.read_csv(cp, index_col=0)
        info = (config.OUTPUT_DIR / "RUN_INFO.txt").read_text(encoding="utf-8") if (config.OUTPUT_DIR / "RUN_INFO.txt").exists() else ""
        cols = [x for x in ("score", "win", "place", "umaren", "wide", "sanrenpuku", "rmse", "roi_win", "roi_place") if x in c.columns]
        model = {"best": c.index[0], "standin": "代用" in info or "standin" in info, "info": info.splitlines()[0] if info else "",
                 "rows": [{"model": i, **{k: _f(v, 3) for k, v in r[cols].items()}} for i, r in c.head(8).iterrows()]}
    # 取り込み済みデータ
    nr = config.LEDGER_DIR / "new_ml_rows.csv"
    data_info = None
    if nr.exists():
        d = pd.read_csv(nr, usecols=["race_id", "date"])
        data_info = {"races": int(d["race_id"].nunique()), "last": str(d["date"].max())}
    prev = ledger.read("bets_prev.csv")
    if len(prev):
        for c in ("stake", "odds", "prob", "ev"):
            prev[c] = pd.to_numeric(prev[c], errors="coerce")
        for u in upcoming:
            g = prev[(prev["race_id"].astype(str) == u["race_id"]) & (prev["track"].fillna("buy") == "buy")]
            vers = []
            for at, gg in g.groupby("replaced_at", sort=True):
                vers.append({"at": at, "why": gg["why"].iloc[0],
                             "bets": [{"type": BT.get(r.bet_type, r.bet_type), "combo": str(r.combo), "stake": _f(r.stake), "odds": _f(r.odds, 1), "ev": _f(r.ev, 2),
                                       "reason": r.reason if isinstance(r.reason, str) else ""} for r in gg.itertuples()]})
            u["prev"] = vers
    plan = [u for u in upcoming if u["bets"]]
    plan_sum = {"races": len(plan), "points": sum(len(u["bets"]) for u in plan), "stake": _f(sum((b["stake"] or 0) for u in plan for b in u["bets"])), "skipped": len(upcoming) - len(plan), "total": len(upcoming)}
    try:
        oc = odds_track.calib_summary()
    except Exception:
        oc = None
    rush_list = []
    try:
        import json as _j
        rs = _j.loads((config.LEDGER_DIR / "rush.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "rush.json").exists() else {}
        today = datetime.now(JST).strftime("%Y-%m-%d")
        for rid, v in rs.items():
            o = v.get("last")
            if o and str(o.get("date")) == today:
                rush_list.append(o)
        rush_list.sort(key=lambda o: str(o.get("post_time")))
    except Exception:
        rush_list = []
    try:
        wf = json.loads((config.LEDGER_DIR / "walkforward.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "walkforward.json").exists() else None
        tn = json.loads((config.LEDGER_DIR / "tuned.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "tuned.json").exists() else None
    except Exception:
        wf, tn = None, None
    try:
        wm = json.loads((config.OUTPUT_DIR / "winmodel" / "report.json").read_text(encoding="utf-8")) if (config.OUTPUT_DIR / "winmodel" / "report.json").exists() else None
    except Exception:
        wm = None
    gperf = []
    try:
        for g in "SABCD":
            for tr, lab in (("all", "全レース(各レース1点)"), ("buy", "買ったレース")):
                s_ = stall[(stall["track"] == tr) & stall["race_id"].astype(str).map(lambda r_: (gj.get(r_) or {}).get("grade") == g)]
                if len(s_):
                    stake_, pay_ = float(s_["stake"].sum()), float(s_["payout"].fillna(0).sum())
                    gperf.append({"grade": g, "kind": lab, "races": int(s_["race_id"].nunique()), "bets": int(len(s_)), "stake": round(stake_), "payout": round(pay_),
                                  "roi": round(pay_ / stake_ * 100, 1) if stake_ else None, "hit": round(float((s_["payout"].fillna(0) > 0).mean() * 100), 1)})
    except Exception:
        gperf = []
    diag = []
    try:
        dj = json.loads((config.LEDGER_DIR / "diagnosis.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "diagnosis.json").exists() else {}
        lim = (datetime.now(JST) - timedelta(days=14)).strftime("%Y-%m-%d")
        diag = sorted([{"race_id": k, **{**v, "grade": graded_races.lookup(v.get("race_name", ""))}} for k, v in dj.items() if str(v.get("date")) >= lim and graded_races.lookup(v.get("race_name", ""))], key=lambda v: (str(v["date"]), str(v["venue"]), v.get("race_no") or 0))
    except Exception:
        diag = []
    pmap = []
    try:
        mpp = config.LEDGER_DIR / "map.json"
        mj = json.loads(mpp.read_text(encoding="utf-8")) if mpp.exists() else {}
        lim2 = (datetime.now(JST) - timedelta(days=3)).strftime("%Y-%m-%d")
        pmap = sorted([{"race_id": k, **v} for k, v in mj.items() if str(v.get("date")) >= lim2], key=lambda v: (str(v["date"]), str(v["venue"]), v.get("race_no") or 0))
    except Exception:
        pmap = []
    mk_list, mk_rec, mk_bt = marks_data()
    try:
        from index_model import site as index_site
        ix = index_site.read([v["race_id"] for v in mk_list])      # 7つの指数(参考欄)
    except Exception as e:
        print("7つの指数の読み込みに失敗:", e)
        ix = {}
    try:
        gev = json.loads((config.LEDGER_DIR / "graded_eval.json").read_text(encoding="utf-8")) if (config.LEDGER_DIR / "graded_eval.json").exists() else None
    except Exception:
        gev = None
    try:
        import marklog
        mlog = marklog.summary()
    except Exception as e:
        print("印の収支の集計に失敗:", e)
        mlog = None
    return {"graded": gev, "marks": mk_list, "ix": ix, "marks_rec": mk_rec, "mark_log": mlog, "marks_bt": mk_bt, "pmap": pmap, "diag": diag, "gperf": gperf, "winm": wm, "walk": wf, "tuned": tn, "rush": rush_list, "odds_calib": oc, "updated": datetime.now(JST).strftime("%Y-%m-%d %H:%M JST"), "perf": perfs, "plan_sum": plan_sum,
            "history": history, "upcoming": upcoming,
            "repo": os.environ.get("GITHUB_REPOSITORY") or config.REPO, "model": model, "data": data_info, "pending_bets": int(len(pend))}


PAGE = r'''<title>競馬AI DATA LAB | 予想・買い目・収益</title>
<meta name="theme-color" content="#060a14">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700;900&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#060a14;--bg2:#0a1120;--panel:#0d1628;--panel2:#111d35;--sunk:#0a1324;--line:#1b2a47;--line2:#24365a;--fg:#e8eefc;--fg2:#c3cde6;--muted:#8a9bbd;--cy:#22d3ee;--cy2:#38bdf8;--vi:#8b5cf6;--vi2:#a78bfa;--pos:#34d399;--neg:#fb7185;--gold:#fbbf24;--pink:#f472b6;--orange:#fb923c;
--head:"Rajdhani","Noto Sans JP",system-ui,sans-serif;--body:"Noto Sans JP","Hiragino Sans","Yu Gothic",system-ui,sans-serif;
--fs-xs:11.5px;--fs-s:12.5px;--fs-m:14.5px;--r-l:16px;--r-m:12px;--r-s:8px;color-scheme:dark}
*{box-sizing:border-box}
html{scroll-behavior:smooth;background:var(--bg)}
body{margin:0;min-height:100vh;background:var(--bg);color:var(--fg);font-family:var(--body);font-size:var(--fs-m);line-height:1.7;padding-bottom:64px;-webkit-text-size-adjust:100%}
body:before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(1200px 500px at 85% -10%,rgba(139,92,246,.16),transparent 60%),radial-gradient(900px 500px at -10% 0%,rgba(34,211,238,.12),transparent 55%)}
a{color:var(--cy)}
b,strong{font-weight:700}
.wrap{max-width:1120px;margin:0 auto;padding:0 max(16px,env(safe-area-inset-left,0px))}
/* nav */
.nav{position:sticky;top:0;z-index:20;background:rgba(6,10,20,.86);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border-bottom:1px solid var(--line)}
.nav .wrap{display:flex;align-items:center;gap:8px 18px;padding-block:9px}
.logo{display:flex;align-items:center;gap:10px;font-family:var(--head);font-weight:700;font-size:19px;letter-spacing:.06em;color:var(--fg);text-decoration:none;white-space:nowrap;flex:none}
.logo i{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:8px;background:linear-gradient(135deg,var(--cy),var(--vi));color:#04101c;font-style:normal;font-weight:700;font-size:15px;box-shadow:0 0 18px rgba(34,211,238,.4)}
.nav nav{display:flex;gap:2px;margin-left:auto;overflow-x:auto;scrollbar-width:none;-webkit-overflow-scrolling:touch}
.nav nav::-webkit-scrollbar{display:none}
.nav nav a{color:var(--muted);text-decoration:none;font-size:13px;font-weight:500;padding:5px 11px;border-radius:999px;white-space:nowrap;transition:color .15s,background .15s}
.nav nav a:hover{color:var(--fg);background:rgba(255,255,255,.05)}

.nav nav a.lv{color:#fca5a5}.nav nav a.lv:hover{color:#fff;background:rgba(239,68,68,.25)}
.nav nav a.on{color:#04101c;background:linear-gradient(135deg,var(--cy),var(--cy2));font-weight:700}
/* hero */
.hero{padding:30px 0 4px}
.eyebrow{font-family:var(--head);letter-spacing:.28em;color:var(--cy);font-size:12px;font-weight:600}
h1{font-family:var(--head);font-weight:700;font-size:clamp(30px,5.6vw,50px);line-height:1.1;margin:6px 0 10px;letter-spacing:.02em}
h1 span{background:linear-gradient(90deg,var(--cy),var(--vi2));-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:var(--fg2);max-width:62ch;margin:0 0 16px;font-size:14px}
.upd{color:var(--muted);font-size:var(--fs-s);line-height:1.7}
p.upd{line-height:1.8}
.btn{display:inline-flex;align-items:center;gap:6px;background:linear-gradient(135deg,var(--cy),var(--cy2));color:#04101c;text-decoration:none;border-radius:999px;padding:7px 16px;font-weight:700;font-size:13px;box-shadow:0 0 22px rgba(34,211,238,.25)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:20px 0 6px}
.stat{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:var(--r-m);padding:13px 16px;position:relative;overflow:hidden;min-width:0}
.stat:before{content:"";position:absolute;inset:0 0 auto 0;height:2px;background:linear-gradient(90deg,var(--cy),transparent)}
.stat small{display:block;color:var(--muted);font-size:var(--fs-xs);letter-spacing:.06em}
.stat b{font-family:var(--head);font-size:30px;font-weight:700;line-height:1.2;font-variant-numeric:tabular-nums}
.stat em{font-style:normal;color:var(--muted);font-size:12px;margin-left:4px;font-family:var(--body);font-weight:400}
.meter{height:6px;border-radius:99px;background:#16233d;margin-top:8px;overflow:hidden}.meter i{display:block;height:100%;background:linear-gradient(90deg,var(--cy),var(--vi))}
/* page head & sections */
.phead{padding:28px 0 18px;border-bottom:1px solid var(--line);margin-bottom:6px}
.phead h1{font-size:clamp(26px,4.4vw,34px);margin:0 0 4px}
.phead h1:before{content:"";display:inline-block;width:6px;height:.8em;border-radius:3px;margin-right:12px;vertical-align:-.04em;background:linear-gradient(180deg,var(--cy),var(--vi))}
.phead p{margin:0;color:var(--fg2);font-size:13.5px;max-width:80ch}
body.one .phead+section .sh{display:none}
body.one .phead+section{padding-top:22px}
section{padding-top:40px;scroll-margin-top:70px}
.sh{display:flex;align-items:baseline;gap:4px 12px;margin-bottom:14px;flex-wrap:wrap}
.sh h2{font-family:var(--head);font-size:23px;font-weight:700;margin:0;letter-spacing:.04em}
.sh h2:before{content:"";display:inline-block;width:4px;height:19px;border-radius:3px;margin-right:10px;vertical-align:-2px;background:linear-gradient(180deg,var(--cy),var(--vi))}
.sh p{margin:0;color:var(--muted);font-size:var(--fs-s)}
.sth{font-family:var(--head);font-size:19px;font-weight:700;letter-spacing:.04em;margin:30px 0 12px;display:flex;align-items:baseline;gap:4px 10px;flex-wrap:wrap}
.sth small{font-family:var(--body);font-size:var(--fs-s);font-weight:400;color:var(--muted);letter-spacing:0}
.sth:first-child{margin-top:4px}
.dgh{font-family:var(--head);font-size:16px;font-weight:700;color:var(--cy);letter-spacing:.06em;margin:18px 0 8px;display:flex;align-items:center;gap:10px}.dgh:after{content:"";flex:1;height:1px;background:var(--line)}.dgh small{font-family:var(--body);font-size:12px;color:var(--muted);font-weight:400;letter-spacing:0}
/* cards */
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-l);padding:16px 18px;margin-bottom:14px;min-width:0;box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 8px 24px -16px rgba(0,0,0,.7)}
.card h3,h3.ct{font-size:15px;font-weight:700;margin:0 0 8px;line-height:1.5;letter-spacing:.02em}
.card h3+p.upd{margin-top:-4px}
.card .card,.card .stat{background:rgba(255,255,255,.025);border-color:var(--line);border-radius:var(--r-m)}
.card .stats{margin:4px 0 6px}
.card>p:first-child{margin-top:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px}
.grid2>.card{margin-bottom:0}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.empty{color:var(--muted);padding:16px 18px;border:1px dashed var(--line2);border-radius:var(--r-m);background:rgba(255,255,255,.015);font-size:13.5px}
.badge{display:inline-block;font-size:11px;font-weight:700;line-height:1.6;padding:0 9px;border-radius:99px;border:1px solid var(--line2);color:var(--muted);vertical-align:2px;margin-left:4px;white-space:nowrap}
.badge.g{color:#1a1203;background:var(--gold);border-color:var(--gold)}.badge.l{color:#04101c;background:var(--cy);border-color:var(--cy)}.badge.v{color:#fff;background:var(--vi);border-color:var(--vi)}
.badge.ana{color:#fff;background:#be185d;border-color:#be185d;margin-left:0}
.badge.gS{color:#1a1203;background:var(--gold);border-color:var(--gold)}.badge.gA{color:#04101c;background:var(--cy);border-color:var(--cy)}.badge.gB{color:var(--fg)}.badge.gC,.badge.gD{opacity:.7}
.badge.gg{font-weight:700;border:0}.badge.gg.G1{background:#b45309;color:#fff}.badge.gg.G2{background:#475569;color:#fff}.badge.gg.G3{background:#7c4a2d;color:#fff}
.gleg{font-size:var(--fs-s);color:var(--muted);margin:0 0 10px}
.rt{font-family:var(--head);font-size:22px;font-weight:700;line-height:1.3}
.rtt{font-family:var(--head);font-size:19px;font-weight:700;color:var(--fg);letter-spacing:.02em}
/* plan card */
.plan{position:relative}
.plan .top{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:flex-start}
.plan .rt{font-size:24px;line-height:1.25}
.plan .rn{font-weight:700}
.plan .rm{color:var(--muted);font-size:12px}
.plan .tot{text-align:right}.plan .tot small{display:block;color:var(--muted);font-size:11px}.plan .tot b{font-family:var(--head);font-size:28px;color:var(--cy)}
.tks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:10px;margin:14px 0 6px}
.tk{border:1px solid var(--line);border-radius:var(--r-m);padding:10px 12px;background:rgba(255,255,255,.02)}
.tk.main{border-color:rgba(34,211,238,.55);background:linear-gradient(180deg,rgba(34,211,238,.10),rgba(34,211,238,.02));box-shadow:0 0 20px rgba(34,211,238,.10)}
.tk .tt{font-size:11px;color:var(--cy);font-weight:700;letter-spacing:.08em}
.tk .tc{font-family:var(--head);font-size:26px;font-weight:700;line-height:1.1;margin-right:6px}
.tk .ty{font-family:var(--head);font-size:20px;font-weight:600;float:right}
.tk .tm{color:var(--muted);font-size:11.5px;margin-top:2px;clear:both}
.pbar{height:5px;border-radius:9px;background:#16233d;margin-top:6px;overflow:hidden}.pbar i{display:block;height:100%;background:linear-gradient(90deg,var(--vi),var(--cy))}
/* details */
details{margin-top:8px}
summary{cursor:pointer;color:var(--cy);font-size:var(--fs-s);font-weight:700;list-style:none;-webkit-tap-highlight-color:transparent}
summary::-webkit-details-marker{display:none}
summary:before{content:"▸";display:inline-block;width:1.1em;color:var(--cy)}details[open]>summary:before{content:"▾"}
summary.upd{color:var(--cy)}
details.card{padding:0 18px 16px;margin-top:0;margin-bottom:8px}
details.card:not([open]){padding-bottom:0}
details.card>summary{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;margin:0 -18px;padding:13px 18px;color:var(--fg);font-weight:500;font-size:13.5px;border-radius:var(--r-l)}
details.card>summary:before{flex:none;width:auto}
details.card>summary:hover{background:rgba(255,255,255,.025)}
details.card[open]>summary{border-bottom:1px solid var(--line);border-radius:var(--r-l) var(--r-l) 0 0;margin-bottom:10px}
details.card .rtt{margin-right:2px}
.why{font-size:13px;color:var(--fg2);line-height:1.85;max-width:84ch;padding:10px 0 0}
.why p{margin:0 0 9px}.why b.rh{display:inline-block;color:var(--cy);font-size:12px;letter-spacing:.06em;margin-right:6px;padding:0 8px;border:1px solid rgba(34,211,238,.4);border-radius:6px}
/* tables */
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;max-width:100%}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top;word-break:keep-all}
td .why,td.w,td ul,td .note{word-break:normal}
#histtbl td:first-child,table.stk td:nth-child(2){white-space:nowrap}
th{color:var(--muted);font-size:var(--fs-xs);font-weight:500;letter-spacing:.04em;vertical-align:bottom;line-height:1.45;border-bottom-color:var(--line2)}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover td{background:rgba(34,211,238,.035)}
td.r,th.r{text-align:right;white-space:nowrap}
td.w{min-width:240px}
@media (max-width:900px){
table.stk th:nth-child(1),table.stk td:nth-child(1){position:sticky;left:0;z-index:1;min-width:42px;width:42px;max-width:42px;background:var(--panel)}
table.stk th:nth-child(2),table.stk td:nth-child(2){position:sticky;left:42px;z-index:1;background:var(--panel);box-shadow:6px 0 8px -6px rgba(0,0,0,.6)}
table.stk tbody tr:hover td:nth-child(-n+2){background:#0f1b31}
}
.hb{display:flex;align-items:center;gap:8px;justify-content:flex-end}.hb i{display:block;height:5px;border-radius:9px;background:linear-gradient(90deg,var(--vi),var(--cy))}
/* perf */
.pf{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px}
.pf .card{margin-bottom:0}
.pf .card h3{margin:0 0 2px}.pf .card p{margin:0 0 10px;color:var(--muted);font-size:12px}
.pf .big{font-family:var(--head);font-size:42px;font-weight:700;line-height:1.1}
.pf .row{display:grid;grid-template-columns:repeat(auto-fill,minmax(88px,1fr));gap:8px 16px;margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}.pf .row small{display:block;color:var(--muted);font-size:11px}.pf .row b{font-family:var(--head);font-size:19px;white-space:nowrap}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:0 0 6px}.legend i{display:inline-block;width:18px;height:3px;border-radius:3px;vertical-align:middle;margin-right:6px}
svg text{font-size:11px;font-family:var(--body)}
svg text:not([fill]):not(g[fill] text){fill:var(--muted)}
.filters{display:flex;flex-wrap:wrap;gap:8px 12px;margin-bottom:12px;align-items:center;color:var(--muted);font-size:var(--fs-s)}
.filters label{display:inline-flex;align-items:center;gap:6px}
select,input,button.pg{font:inherit;font-size:13px;background:var(--sunk);color:var(--fg);border:1px solid var(--line2);border-radius:var(--r-s);padding:5px 9px;max-width:100%}
select:focus,input:focus,button:focus-visible{outline:2px solid rgba(34,211,238,.5);outline-offset:1px}
button.pg{cursor:pointer}button.pg:disabled{opacity:.4}
.mrule div{padding:7px 0;border-bottom:1px solid var(--line)}.mrule div:last-child{border-bottom:0}.mrule span{color:var(--muted);font-size:13px}
.note{font-size:var(--fs-s);color:var(--fg2);border-left:3px solid var(--vi);padding:8px 12px;margin:14px 0;background:rgba(139,92,246,.08);border-radius:0 var(--r-s) var(--r-s) 0;line-height:1.75}
.rush .hl{display:inline-block;padding:0 6px;border-radius:5px;background:rgba(52,211,153,.14);color:var(--pos);font-weight:700}
.prop{margin-top:10px;border:1px solid rgba(251,191,36,.5);background:rgba(251,191,36,.07);border-radius:var(--r-m);padding:10px 14px;font-size:13px}
.tb{height:5px;background:rgba(148,163,184,.22);border-radius:3px;margin-top:3px;min-width:60px;overflow:hidden}.tb i{display:block;height:100%;background:linear-gradient(90deg,var(--cy),var(--pos));border-radius:3px}
.dtabs{display:flex;gap:8px;margin:0 0 14px;overflow-x:auto;padding-bottom:4px;scrollbar-width:thin}.dtabs button{flex:none;font:inherit;font-size:13px;color:var(--fg2);background:var(--sunk);border:1px solid var(--line2);border-radius:999px;padding:6px 14px;cursor:pointer;white-space:nowrap}.dtabs button:hover{color:var(--fg)}.dtabs button.on{border-color:var(--cy);color:var(--cy);background:rgba(34,211,238,.1);font-weight:700}
.gvc{display:flex;gap:8px 16px;flex-wrap:wrap;align-items:center;margin-bottom:8px}.gvc .seg{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line2);border-radius:10px;overflow:hidden;max-width:100%;background:var(--sunk)}.gvc .seg button{background:transparent;color:var(--muted);border:0;padding:6px 11px;white-space:nowrap;font:inherit;font-size:12.5px;cursor:pointer}.gvc .seg button.on{background:rgba(34,211,238,.12);color:var(--cy);font-weight:700}
.gvleg{display:flex;gap:6px 14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:4px 0 6px}.gvleg span{display:inline-flex;align-items:center;gap:5px}.gvleg i{display:inline-block;width:14px;height:3px;border-radius:2px}
.mlk{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:10px}.mlk>div{background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:var(--r-m);padding:10px 12px}.mlk b{font-family:var(--head);letter-spacing:.02em}
.gvbox{position:relative}.gvbox svg{width:100%;height:auto;display:block}.gvtip{position:absolute;pointer-events:none;background:#0b1324;border:1px solid var(--line2);border-radius:10px;padding:8px 10px;font-size:12px;line-height:1.6;box-shadow:0 6px 20px rgba(0,0,0,.4);display:none;z-index:5;white-space:nowrap}
.mgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:14px;margin-top:14px}.mc{border:1px solid var(--line);border-radius:var(--r-l);padding:12px;background:var(--panel);min-width:0}.mc svg{width:100%;height:auto;display:block}.mc .mt{font-weight:700;font-size:15px;margin:2px 4px 2px}.mc .md{font-size:12.5px;color:var(--muted);margin:0 4px 8px;line-height:1.7}
.msel{background:var(--sunk);color:inherit;border:1px solid var(--line2);border-radius:10px;padding:8px 10px;font-size:14px;max-width:100%;font-weight:700}
.dgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr));gap:12px;margin-top:14px}
.hc{border:1px solid var(--line);border-radius:var(--r-l);padding:12px 14px;background:var(--panel)}.hc.top{border-color:rgba(34,211,238,.5);box-shadow:0 0 18px rgba(34,211,238,.08)}
.hc .hh{display:flex;justify-content:space-between;align-items:baseline;gap:8px}.hc .hn{font-weight:700;font-size:14px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.hc .ht{flex:none;font-family:var(--head);font-size:30px;font-weight:700;color:var(--cy);line-height:1}.hc .ht small{font-size:11px;color:var(--muted);font-weight:400}
.hc svg{display:block;margin:2px auto}
.hc ul{margin:6px 0 0;padding-left:16px;font-size:12px;color:var(--fg2);line-height:1.7}
.axlist{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:6px 18px;font-size:12px;color:var(--muted);margin:10px 0 0}.axlist b{color:var(--fg)}
.foot{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}
@media (max-width:720px){
 .nav .wrap{flex-wrap:wrap;gap:4px 10px;padding-block:8px 6px}
 .nav nav{margin-left:0;width:100%;margin-inline:-4px}
 .nav nav a{padding:4px 10px;font-size:12.5px}
 .logo{font-size:17px}.logo i{width:26px;height:26px;font-size:13px}
}
@media (max-width:560px){
 body{font-size:14px}
 .wrap{padding:0 max(12px,env(safe-area-inset-left,0px))}
 .hero{padding-top:20px}
 .stats{grid-template-columns:1fr 1fr;gap:8px}
 .stat{padding:11px 12px}.stat b{font-size:24px}.stat em{display:block;margin:0}
 .plan .rt{font-size:21px}
 .card{padding:14px 13px;border-radius:14px}
 details.card{padding:0 13px 14px}
 details.card>summary{margin:0 -13px;padding:12px 13px}
 .sh h2{font-size:21px}
 section{padding-top:32px}
 table{font-size:12.5px}
 th,td{padding:7px 8px}
 table.stk th:nth-child(1),table.stk td:nth-child(1){min-width:40px;width:40px;max-width:40px}
 table.stk th:nth-child(2),table.stk td:nth-child(2){left:40px}
 .pf .big{font-size:36px}
 .mc{padding:10px 8px}
}
</style>
<header class="nav"><div class="wrap"><a class="logo" href="#top"><i>AI</i>KEIBA AI DATA LAB</a>
<nav><a href="#plan">購入プラン</a><a href="#rush">直前の動き</a><a href="#perf">収益</a><a href="#all">全レースの予想</a><a href="#hist">履歴</a><a href="#walk">検証</a><a href="#odds">オッズ分析</a><a href="#model">モデル</a></nav></div></header>
<div class="wrap" id="top">
<div class="hero">
<div class="eyebrow">AI × DATA × HORSE RACING</div>
<h1>勝てるレースを、<span>データ</span>で選ぶ。</h1>
<p class="lead">全レースを予想し、展開と能力指数で本命を選ぶ。買うのは信頼度がSとAのレースだけ(1日5レース・1万円まで)。締切前のオッズの動きも見て、買い目を更新します。</p>
<div style="display:flex;gap:10px 14px;flex-wrap:wrap;align-items:center"><a class="btn" id="runbtn" target="_blank" rel="noopener">⟳ 今すぐ更新(GitHub)</a><span class="upd" id="upd"></span></div>
<div class="stats" id="stats"></div>
</div>

<section id="plan"><div class="sh"><h2>購入プラン</h2><p>買うレース・馬券・金額・理由(各レース最大3点)</p></div><div id="planbox"></div></section>

<section id="rush" class="rush"><div class="sh"><h2>締切直前の動き</h2><p>発走20分前から1分おきに監視。急に下がった馬券と、その原因の馬</p></div><div id="rushbox"></div></section>

<section id="perf"><div class="sh"><h2>収益</h2><p>買ったレースだけ と すべての予想 の2本立て</p></div>
<div class="pf" id="pf"></div>
<div class="card" style="margin-top:14px"><div class="legend"><span><i style="background:var(--cy)"></i>買ったレースだけ</span><span><i style="background:var(--vi)"></i>すべての予想</span></div><div id="curve"></div></div>
<div class="note">買ったレースだけ=購入プランの買い目の収益。すべての予想=予想した全レースの買い目で計算した収益(買うレースは購入と同じ、見送りのレースは期待値が最も高い1点を100円)。実績が少ないうちの回収率は、ぶれが大きい参考値です。</div>
<div class="filters"><label>詳細の表示 <select id="trk"><option value="buy">買ったレースだけ</option><option value="all">すべての予想</option></select></label></div>
<div class="grid2"><div class="card"><h3>券種別</h3><div class="scroll" id="bytype"></div></div><div class="card"><h3>月別</h3><div class="scroll" id="bymonth"></div></div></div>
<div class="card"><h3>日別</h3><div class="scroll" id="byday"></div></div>
</section>

<section id="diag"><div class="sh"><h2>全頭診断(重賞)</h2><p>出走馬すべてを5つの軸で採点。そのレースの出走馬の中での相対評価です</p></div><div id="diagbox"></div></section>

<section id="marks"><div class="sh"><h2>印と買い目</h2><p>オッズを使わない3つのモデルの勝率と、4種類のアンサンブル。各モデルの上位3頭に入った数で印をつける</p></div><div id="markbox"></div></section>
<section id="pmap"><div class="sh"><h2>展開マップ</h2><p>各馬の『位置取り』『上がり順位』『能力指数(CSI)』を1頭ずつ点にして、レースの形を見る</p></div><div id="mapbox"></div></section>
<section id="all"><div class="sh"><h2>全レースの予想</h2><p>勝率・3着内・オッズ(予想上位6頭)</p></div><div id="upcoming"></div></section>

<section id="hist"><div class="sh"><h2>買い目と回収の履歴</h2><p>これまでのすべて</p></div><div class="filters" id="filters"></div><div class="card"><div class="scroll" id="histtbl"></div></div><div class="filters" id="pager"></div></section>

<section id="graded"><div class="sh"><h2>重賞での成績(格・芝ダ・距離・競馬場別)</h2><p>各年は、その前の年までで学習した印のモデルで予想。◎ = 勝率1位の馬</p></div><div id="gradedev"></div></section>
<section id="walk"><div class="sh"><h2>ウォークフォワード検証</h2><p>過去の年だけで学習 → 次の年で評価、を繰り返して買い方を選ぶ</p></div><div id="walkbox"></div></section>
<section id="odds"><div class="sh"><h2>オッズ変動の分析</h2><p>締切前→確定のズレを、的中馬券から学習</p></div><div id="oddsan"></div></section>
<section id="model"><div class="sh"><h2>モデルの成績</h2><p>勝率モデルは、市場より正確かを『勝ち馬に付けた確率の対数損失』で比べる(小さいほど良い)</p></div><div id="gradebox"></div><div id="winbox"></div><div id="modelbox"></div></section>
<div class="foot">買い目はモデルの推定にもとづく記録用の提案で、利益を保証するものではありません。馬券の購入は自己責任で、無理のない範囲でお願いします。</div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const DUM={style:{},classList:{add(){},remove(){}},addEventListener(){},set innerHTML(v){},set textContent(v){},set href(v){}};
const el=id=>document.getElementById(id)||DUM;
{const a=document.querySelector('.nav nav a.on');if(a&&a.parentNode.scrollWidth>a.parentNode.clientWidth)a.parentNode.scrollLeft=a.offsetLeft-a.parentNode.offsetLeft-40}
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const yen=v=>v==null?'-':'¥'+Math.round(v).toLocaleString('ja-JP');
const sgn=v=>v==null?'-':(v>0?'+':v<0?'-':'')+'¥'+Math.abs(Math.round(v)).toLocaleString('ja-JP');
const cls=v=>v==null?'':(v>=0?'pos':'neg');
const pct=v=>v==null?'-':v+'%';
function fmtWhy(t){return String(t||'(理由の記録なし)').split('\n').filter(Boolean).map(l=>{const m=l.match(/^【(.+?)】([\s\S]*)$/);return m?`<p><b class="rh">${esc(m[1])}</b>${esc(m[2])}</p>`:`<p>${esc(l)}</p>`}).join('')}
el('runbtn').href='https://github.com/'+D.repo+'/actions/workflows/daily.yml';
el('upd').textContent='最終更新 '+D.updated+(D.data?'  /  学習に取り込み済み '+D.data.races+'レース(〜'+D.data.last+')':'');
// ---- hero stats
(function(){const S=D.plan_sum,b=D.perf.buy.kpi,a=D.perf.all.kpi;
 const lim=(D.upcoming[0]&&D.upcoming[0].limits)||{races:5,budget:10000};
 const used=Math.min(100,(S.stake||0)/lim.budget*100);
 const cards=[
 ['今日の購入',`${S.races}<em>/ ${lim.races}レース</em>`,''],
 ['購入金額',`${yen(S.stake)}<em>/ ${yen(lim.budget)}</em>`,`<div class="meter"><i style="width:${used}%"></i></div>`],
 ['買ったレースの回収率',b.roi==null?'-':`<span class="${b.roi>=100?'pos':'neg'}">${b.roi}%</span>`,`<small style="color:var(--muted)">${b.races}レース / ${sgn(b.profit)}</small>`],
 ['すべての予想の回収率',a.roi==null?'-':`<span class="${a.roi>=100?'pos':'neg'}">${a.roi}%</span>`,`<small style="color:var(--muted)">${a.races}レース / ${sgn(a.profit)}</small>`]];
 el('stats').innerHTML=cards.map(([t,v,x])=>`<div class="stat"><small>${t}</small><b>${v}</b>${x}</div>`).join('');})();
// ---- 購入プラン
(function(){const P=D.upcoming.filter(r=>r.bets.length);
 if(!P.length){el('planbox').innerHTML='<div class="empty">いま買う条件を満たすレースはありません。期待値が高いレースが見つかると、ここに「買うレース・馬券・金額・理由」が出ます。</div>';return}
 let html='',cur='';
 P.forEach(r=>{
  if(r.date!==cur){cur=r.date;const day=P.filter(q=>q.date===cur),tot=day.reduce((a,q)=>a+q.bets.reduce((x,b)=>x+(b.stake||0),0),0);
   html+=`<div class="sh" style="margin:18px 0 10px"><h2 style="font-size:19px">${esc(cur)}</h2><p>買うレース ${day.length}/${r.limits.races} ・ 合計 ${yen(tot)}(上限${yen(r.limits.budget)})</p></div>`}
  const tot=r.bets.reduce((a,b)=>a+(b.stake||0),0),graded=r.bets.some(b=>(b.reason||'').includes('重賞のため')),late=r.bets.some(b=>(b.reason||'').startsWith('【締切直前'));
  const tk=r.bets.map((b,i)=>`<div class="tk ${i==0?'main':''}"><span class="tt">${i==0?'主軸 ':'追加 '}${esc(b.type)}</span><span class="ty">${yen(b.stake)}</span><div><span class="tc">${esc(b.combo)}</span></div><div class="tm">オッズ ${b.odds} ・ 確率 ${b.prob}% ・ 期待値 ${b.ev}</div><div class="pbar"><i style="width:${Math.min(100,(b.prob||0)*2.5)}%"></i></div></div>`).join('');
  const why=r.bets.map(b=>fmtWhy(b.reason)).join('<hr style="border:0;border-top:1px dashed var(--line);margin:8px 0">');
  html+=`<article class="card plan"><div class="top"><div><div class="rt">${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''}${graded?'<span class="badge g">重賞</span>':''}${r.grade?`<span class="badge g${r.grade}">信頼度 ${r.grade} ・ ${Math.round(r.score)}点</span>`:''}${late?'<span class="badge l">直前更新</span>':''}</div><div class="rn">${esc(r.race_name)}</div><div class="rm">${esc(r.post_time)}発走 ・ ${esc(r.course)}</div></div><div class="tot"><small>${r.bets.length}点 合計</small><b>${yen(tot)}</b></div></div><div class="tks">${tk}</div><details open><summary>買う理由・候補の馬券・オッズ分析・展開</summary><div class="why">${why}</div></details>${(r.prev&&r.prev.length)?`<details><summary>変更前の買い目と理由(${r.prev.length}回変更)</summary>${r.prev.map(v=>`<div class="note"><b>${esc(v.at)}に変更前</b> ・ ${esc(v.why)}<div style="margin-top:6px">${v.bets.map(b=>`<span class="badge">${esc(b.type)} ${esc(b.combo)} ${yen(b.stake)}(オッズ${b.odds}・期待値${b.ev})</span>`).join(' ')}</div><details><summary>変更前の理由</summary><div class="why">${v.bets.map(b=>fmtWhy(b.reason)).join('<hr style="border:0;border-top:1px dashed var(--line);margin:8px 0">')}</div></details></div>`).join('')}</details>`:''}</article>`});
 el('planbox').innerHTML=html;})();
// ---- 締切直前
(function(){const R=D.rush||[];
 el('rushbox').innerHTML=R.length?R.map(o=>{
  const hs=o.horses.length?'<div class="scroll"><table><thead><tr><th>馬</th><th class="r">単勝(直近15分)</th><th class="r">変化</th><th class="r">人気の割合</th><th class="r">複勝</th><th class="r">組合せ</th></tr></thead><tbody>'+o.horses.slice(0,4).map(h=>`<tr><td>${h.um} ${esc(h.name)}</td><td class="r">${h.tan_ref}→${h.tan_now}倍</td><td class="r ${h.tan_drop>0.05?'pos':''}">${(-h.tan_drop*100).toFixed(0)}%</td><td class="r">${h.share_ref.toFixed(1)}→${h.share_now.toFixed(1)}%</td><td class="r">${(-h.fuku_drop*100).toFixed(0)}%</td><td class="r">${(-h.combo_drop*100).toFixed(0)}%</td></tr>`).join('')+'</tbody></table></div>':'<div class="empty">オッズの記録がまだ少なく、急落の判定はこれからです。</div>';
  const cb=o.combos.length?`<div class="upd" style="margin-top:6px">下がった組合せ: ${o.combos.slice(0,4).map(c=>esc(c.bt+' '+c.combo)+'('+c.ref+'→'+c.now+'倍)').join('、')}</div>`:'';
  const pp=o.proposal?`<div class="prop"><b>提案 ${esc(o.proposal.at)}(発走${o.proposal.mtp}分前)</b> ${esc(o.proposal.driver)}を軸に <b>${esc(o.proposal.type)} ${esc(o.proposal.combo)} ほか${yen(o.proposal.stake)}</b>(オッズ${o.proposal.odds}→最終予想${o.proposal.ofin}倍、期待値${o.proposal.ev})</div>`:'';
  return `<div class="card"><div class="rt">${esc(o.venue)}${o.race_no?Math.round(o.race_no)+'R':''} ${esc(o.race_name)} <span class="badge l">${esc(o.post_time)}発走</span></div><div class="upd">${esc(o.updated)}時点 / 発走まで約${o.mtp==null?'-':Math.max(0,Math.round(o.mtp))}分 / 確認済み: ${o.cps.length?o.cps.join('・')+'分前':'まだ'}</div>${hs}${cb}${pp}${o.note?`<div class="upd" style="margin-top:6px">${esc(o.note)}</div>`:''}</div>`}).join(''):'<div class="empty">今日の開催で、発走20分前に入ったレースがここに出ます。急に下がった馬券と、その原因の馬、提案する買い目を表示します。</div>';})();
// ---- 収益
const P2=D.perf;
(function(){const one=(name,sub,p)=>{const k=p.kpi;return `<div class="card"><h3>${name}</h3><p>${sub}</p><div class="big ${k.roi==null?'':(k.roi>=100?'pos':'neg')}">${k.roi==null?'-':k.roi+'%'}</div><div class="upd">回収率</div><div class="row"><div><small>損益</small><b class="${cls(k.profit)}">${sgn(k.profit)}</b></div><div><small>投資</small><b>${yen(k.invest)}</b></div><div><small>回収</small><b>${yen(k.ret)}</b></div><div><small>的中率</small><b>${k.hit==null?'-':k.hit+'%'}</b></div><div><small>レース/点</small><b>${k.races} / ${k.bets}</b></div></div></div>`};
 el('pf').innerHTML=one('買ったレースだけ','購入プランで実際に買う買い目',P2.buy)+one('すべての予想','全レースの買い目(見送りは最も期待値が高い1点を100円)',P2.all);
 const W=980,H=250,L=66,R=16,T0=14,B=30;const sets=[['buy','var(--cy)'],['all','var(--vi)']];
 const dates=[...new Set([].concat(P2.buy.curve,P2.all.curve).map(c=>c.date))].sort();
 if(!dates.length){el('curve').innerHTML='<div class="empty">まだ精算済みのレースがありません。結果が出ると、累計損益の推移が出ます。</div>';return}
 const series=sets.map(([k,c])=>{let cum=0;const m={};P2[k].curve.forEach(x=>m[x.date]=x.cum);return {c,pts:[{d:'開始',v:0}].concat(dates.map(d=>{if(m[d]!=null)cum=m[d];return {d,v:cum}}))}});
 const ys=series.flatMap(s=>s.pts.map(p=>p.v));let lo=Math.min(0,...ys),hi=Math.max(0,...ys);if(hi==lo){hi+=1000;lo-=1000}const pad=(hi-lo)*.12;lo-=pad;hi+=pad;
 const n=dates.length+1,X=i=>L+(W-L-R)*(n==1?0:i/(n-1)),Y=v=>T0+(H-T0-B)*(1-(v-lo)/(hi-lo));
 let g='';for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end">${v<0?'-':''}¥${Math.abs(Math.round(v)).toLocaleString('ja-JP')}</text>`}
 const step=Math.max(1,Math.ceil(n/7));let xl='';series[0].pts.forEach((p,i)=>{if(i%step==0||i==n-1)xl+=`<text x="${X(i)}" y="${H-8}" text-anchor="middle">${esc(String(p.d).slice(5))}</text>`});
 const paths=series.map(s=>{let d='M'+X(0)+','+Y(s.pts[0].v);for(let i=1;i<s.pts.length;i++)d+=' H'+X(i)+' V'+Y(s.pts[i].v);const e=s.pts[s.pts.length-1];return `<path d="${d}" fill="none" stroke="${s.c}" stroke-width="2.4" stroke-linejoin="round"/><circle cx="${X(s.pts.length-1)}" cy="${Y(e.v)}" r="4.5" fill="${s.c}"/>`}).join('');
 el('curve').innerHTML=`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="累計損益の推移">${g}<line x1="${L}" x2="${W-R}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--muted)" stroke-dasharray="4 3"/>${paths}${xl}</svg>`;})();
function tbl(rows,cols){return rows.length?'<table><thead><tr>'+cols.map(c=>`<th class="${c[2]||''}">${c[0]}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+cols.map(c=>`<td class="${c[2]||''}">${c[1](r)}</td>`).join('')+'</tr>').join('')+'</tbody></table>':'<div class="empty">精算済みのデータがありません。</div>'}
function showPerf(){const P=P2[el('trk').value];
 const roi=r=>`<span class="${r.roi>=100?'pos':'neg'}">${r.roi}%</span>`;
 el('bytype').innerHTML=tbl(P.by_type,[['券種',r=>r.type],['点数',r=>r.n,'r'],['投資',r=>yen(r.invest),'r'],['回収',r=>yen(r.ret),'r'],['回収率',roi,'r'],['的中率',r=>r.hit+'%','r']]);
 const dm=[['期間',r=>esc(r.key)],['レース',r=>r.races,'r'],['投資',r=>yen(r.invest),'r'],['回収',r=>yen(r.ret),'r'],['損益',r=>`<span class="${cls(r.profit)}">${sgn(r.profit)}</span>`,'r'],['回収率',roi,'r']];
 el('bymonth').innerHTML=tbl(P.by_month,dm);el('byday').innerHTML=tbl(P.by_day.slice(0,60),dm);}
el('trk').onchange=showPerf;showPerf();
// ---- 全レースの予想
el('upcoming').innerHTML=D.upcoming.length?D.upcoming.map(r=>{
 const mx=Math.max(...r.horses.map(h=>h.p_win||0),1);
 const hs='<div class="scroll"><table class="stk"><thead><tr><th>予想</th><th>馬</th><th class="r">勝率</th><th class="r">3着内</th><th class="r">単勝</th></tr></thead><tbody>'+r.horses.map(h=>`<tr><td>${h.rank}</td><td>${h.um} ${esc(h.name)}<br><span class="upd">${esc(h.jockey)}</span></td><td class="r"><div class="hb">${h.p_win}%<i style="width:${Math.max(4,h.p_win/mx*60)}px"></i></div></td><td class="r">${h.p_top3}%</td><td class="r">${h.odds==null?'-':h.odds}</td></tr>`).join('')+'</tbody></table></div>';
 const gb=r.grade?`<span class="badge g${r.grade}">信頼度 ${r.grade} ・ ${Math.round(r.score)}点</span>`:'';
 const buy=gb+(r.bets.length?`<span class="badge l">購入 ${r.bets.map(b=>esc(b.type+' '+b.combo)).join(' / ')}</span>`:'<span class="badge">見送り</span>');
 const bb=!r.bets.length&&r.base&&r.base.length?`<div class="upd" style="margin-top:6px">見送り(記録用の1点): ${esc(r.base[0].type)} ${esc(r.base[0].combo)} ${yen(r.base[0].stake)}(オッズ${r.base[0].odds})</div>`:'';
 const ib=!r.bets.length&&r.ifbuy?`<div class="note" style="margin:8px 0 0">もし買うなら: 本命 <b>${r.ifbuy.horse}番${esc(r.ifbuy.name)}</b> ・ ${esc(r.ifbuy.type)} ${esc(r.ifbuy.combo)}(${r.ifbuy.odds}倍・確率${r.ifbuy.prob}%・期待値${r.ifbuy.ev}) ─ ${esc(r.ifbuy.why)}<details><summary>もし買うなら、の理由を見る</summary><div class="why">${fmtWhy(r.ifbuy.reason)}</div></details></div>`:(!r.bets.length&&r.gnote?`<div class="note" style="margin:8px 0 0">見送りの理由: ${esc(r.gnote)}</div>`:'');
 return `<details class="card"><summary><b class="rtt">${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''}</b> ${esc(r.race_name)} <span class="upd">${esc(r.date)} ${esc(r.post_time)} ・ ${esc(r.course)}</span> ${buy}</summary>${hs}${bb}${ib}</details>`}).join(''):'<div class="empty">予想済みで結果待ちのレースはありません。開催の前日20:00に自動で予想が出ます。</div>';
// ---- 全頭診断
(function(){const L=D.diag||[];
 if(!L.length){el('diagbox').innerHTML='<div class="empty">診断する重賞(G1・G2・G3)の出走表が出ると、ここに全頭の診断が出ます。</div>';return}
 const AX=['前走内容','瞬発力','持続力','コース適性','パワー'];
 const radar=(sc,size)=>{const c=size/2,R=size/2-30,pt=(i,v)=>{const a=-Math.PI/2+i*2*Math.PI/5;return [c+R*v/5*Math.cos(a),c+R*v/5*Math.sin(a)]};
  let g='';for(let k=1;k<=5;k++)g+=`<polygon points="${AX.map((_,i)=>pt(i,k).join(',')).join(' ')}" fill="none" stroke="#24324f" stroke-width="1"/>`;
  AX.forEach((a,i)=>{const [x,y]=pt(i,5),[lx,ly]=pt(i,6.3);g+=`<line x1="${c}" y1="${c}" x2="${x}" y2="${y}" stroke="#24324f"/><text x="${lx}" y="${ly+4}" text-anchor="${Math.abs(lx-c)<4?'middle':lx>c?'start':'end'}" style="font-size:11px">${a}</text>`});
  const poly=AX.map((a,i)=>pt(i,sc[a]).join(',')).join(' ');
  return `<svg viewBox="-24 0 ${size+48} ${size}" width="100%" style="max-width:${size+48}px">${g}<polygon points="${poly}" fill="rgba(34,211,238,.25)" stroke="#22d3ee" stroke-width="2"/>${AX.map((a,i)=>{const [x,y]=pt(i,sc[a]);return `<circle cx="${x}" cy="${y}" r="2.6" fill="#22d3ee"/>`}).join('')}</svg>`};
 const gl=r=>({GI:'G1',GII:'G2',GIII:'G3',G1:'G1',G2:'G2',G3:'G3'}[r.grade]||((String(r.race_name).match(/[\(（]G([123])[\)）]/)||[])[1]?'G'+String(r.race_name).match(/[\(（]G([123])[\)）]/)[1]:''));
 let cur=Math.max(0,L.findIndex(r=>String(r.date)>=new Date(Date.now()+9*3600e3).toISOString().slice(0,10)));
 const draw=()=>{const r=L[cur];
  const tabs='<div class="dtabs">'+L.map((x,i)=>`<button class="${i==cur?'on':''}" data-i="${i}">${gl(x)?'['+gl(x)+'] ':''}${String(x.date).slice(5)} ${esc(x.venue)}${x.race_no?Math.round(x.race_no)+'R':''} ${esc(x.race_name)}</button>`).join('')+'</div>';
  const pace={front:'前に行きたい馬が少なく、前残りの想定',back:'前に行きたい馬が多く、差し有利の想定',mid:'平均的なペースの想定'}[r.bias]||'展開は未判定';
  const head=`<div class="card"><div class="rt">${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''} ${esc(r.race_name)} <span class="badge gg ${gl(r)}">${gl(r)||'重賞'}</span></div><div class="upd">${esc(r.date)} ${esc(r.post_time||'')}発走 ・ ${esc(r.course)} ・ 馬場${esc(r.going||'不明')} ・ ${pace}</div>
  <div class="axlist"><span><b>前走内容</b> 着順・勝ち馬との差・前走のクラス・走破指数</span><span><b>瞬発力</b> 終いで上げた順位・上がり勝負での着順</span><span><b>持続力</b> 前半が速いレースや長い距離での着順・先行して粘る力</span><span><b>コース適性</b> 同じ競馬場・距離での3着内率と血統</span><span><b>パワー</b> 馬体重・道悪での着順</span></div>
  <p class="upd" style="margin:10px 0 0">各軸は0〜5点(出走馬の平均が2.5点・最高5.0)。総合評価は、5つの軸の点を重み(前走25%・瞬発力20%・持続力20%・コース適性20%・パワー15%)で足し、そのレースの出走馬の中で『平均50点・上位は70〜90点・下位は10〜30点』に広げた0〜100点の相対評価です。軸の点が高い馬ほど、そのまま総合点が高くなります。各馬の上がり3Fのデータは無いため、瞬発力・持続力は着順などから見た代理の指標です。追い切り(調教)は取得していません。</p></div>`;
  const hs=r.horses;
  const rank='<div class="card" style="margin-top:14px"><div class="scroll"><table class="stk"><thead><tr><th>順位</th><th>馬</th><th class="r">総合</th>'+AX.map(a=>`<th class="r">${a}</th>`).join('')+'<th class="r">単勝</th></tr></thead><tbody>'+hs.map(h=>`<tr><td>${h.rank}</td><td>${h.um} ${esc(h.name)}<br><span class="upd">${esc(h.jockey||'')}</span></td><td class="r"><b style="font-size:18px">${h.total}</b><div class="tb"><i style="width:${h.total}%"></i></div></td>${AX.map(a=>`<td class="r" style="${h.scores[a]>=3.5?'color:var(--pos,#34d399);font-weight:700':h.scores[a]<=1.5?'color:var(--neg,#f87171)':''}">${h.scores[a].toFixed(1)}</td>`).join('')}<td class="r">${h.odds==null?'-':h.odds}</td></tr>`).join('')+'</tbody></table></div></div>';
  const grid='<div class="dgrid">'+hs.map(h=>`<div class="hc ${h.rank<=3?'top':''}"><div class="hh"><span class="hn">${h.rank}位 ${h.um}番 ${esc(h.name)}</span><span class="ht">${h.total}<small>/100</small></span></div><div class="tb"><i style="width:${h.total}%"></i></div><div class="upd" style="margin:4px 0">${(h.strong&&h.strong.length)?'強み: '+h.strong.join('・'):'突出した強みなし'}${(h.weak&&h.weak.length)?' ／ 弱み: '+h.weak.join('・'):''}</div>${radar(h.scores,230)}<details><summary>補足の根拠</summary><ul>${h.notes.map(n=>`<li>${esc(n)}</li>`).join('')}</ul></details></div>`).join('')+'</div>';
  el('diagbox').innerHTML=tabs+head+rank+grid;
  document.querySelectorAll('#diagbox .dtabs button').forEach(bt=>bt.onclick=()=>{cur=+bt.dataset.i;draw()})};
 draw();})();
// ---- 印と買い目
(function(){const L=D.marks||[],R=D.marks_rec,B=D.marks_bt;
 const MC={'◎':'#fbbf24','○':'#22d3ee','▲':'#8b5cf6','△':'#94a3b8','☆':'#34d399','×':'#fb7185'};
 const MN={'◎':'本命','○':'対抗','▲':'単穴','△':'4番手','☆':'5番手','×':'6番手'};
 const MO=['◎','○','▲','△','☆','×'];
 const AJ={lightgbm:'LightGBM',mapmodel:'展開マップ',ability:'能力指数',xgboost:'XGBoost',catboost:'CatBoost',simple_average:'単純平均',weighted_average:'重み付け平均',stacking_ridge:'スタッキング(Ridge)',blending:'ブレンディング'};
 const AS={simple_average:'単純<br>平均',weighted_average:'重み付け<br>平均',stacking_ridge:'Ridge',blending:'ブレン<br>ディング',lightgbm:'Light<br>GBM',mapmodel:'展開<br>マップ',ability:'能力<br>指数',xgboost:'XG<br>Boost',catboost:'Cat<br>Boost'};
 const mb=m=>m?`<b style="color:${MC[m]};font-size:17px">${m}</b>`:'';
 const isA=x=>!!(x.ana&&x.ana.on),ab=x=>isA(x)?'<span class="badge ana">穴</span>':'';
 const IXN=['枠番','騎手','先行','追込','TIME','レース<br>なり','能力'];
 const ixBox=r=>{const H=(D.ix||{})[r.race_id];if(!H||!H.length)return '';const mk={};r.horses.forEach(h=>mk[h.um]=h.mark);
  const no=H.every(h=>!h.hist),c=(v,g)=>`<td class="r" style="${v>=60?'color:var(--cy);font-weight:700':v<40?'color:var(--muted)':''}">${g?'-':v}</td>`;
  return `<details class="ixb" style="margin-top:6px"><summary class="upd">参考: 7つの指数(出走馬の中での偏差値。印・買い目には使っていません)</summary><div class="scroll"><table><thead><tr><th>印</th><th>馬</th><th class="r">総合</th>${IXN.map(x=>`<th class="r">${x}</th>`).join('')}<th class="r">1着率</th><th class="r">3着内率</th></tr></thead><tbody>`
   +H.map(h=>`<tr><td>${mb(mk[h.um])}</td><td style="white-space:nowrap">${h.um} ${esc(h.name)}</td><td class="r"><b>${h.total}</b></td>${h.ix.map((v,i)=>c(v,i>1&&!h.hist)).join('')}<td class="r">${h.pw}%</td><td class="r">${h.p3}%</td></tr>`).join('')
   +`</tbody></table></div><p class="upd" style="margin:4px 0 0">平均は50、60以上は青。「-」は過去5年の走りが無い馬です${no?'(このレースは全頭)':''}。枠番・騎手=過去5年の同じ競馬場・距離帯での3着内率 / 先行・追込・TIME=レースなりと能力の平均 / レースなり=同じレースの馬との比較 / 能力=同じコースを走った全頭との比較。<br>2025〜2026年の検証では、総合1位の勝率27.1%・3着内率58.5%・単勝回収率75%で、スタッキング(印のモデル)の精度には届いていません。各馬の強みと弱みを見るための資料です。</p></details>`};
 const whyBox=r=>{const ws=r.horses.filter(x=>x.mark&&x.why&&MO.indexOf(x.mark)<4).sort((a,c)=>MO.indexOf(a.mark)-MO.indexOf(c.mark));if(!ws.length)return '';
  const it=(l,cls)=>l.map(([n,v])=>`<span class="${cls}" style="white-space:nowrap">${esc(n)} ${v>0?'+':'−'}${Math.abs(v).toFixed(1)}</span>`).join('、');
  return `<details style="margin-top:6px"><summary class="upd">印の理由(◎〜△。LightGBM の勝率を、出走馬の平均と比べて上げた・下げた特徴量)</summary><div class="scroll"><table><thead><tr><th>印</th><th>馬</th><th>勝率を上げた(ポイント)</th><th>下げた</th></tr></thead><tbody>`+ws.map(x=>`<tr><td>${mb(x.mark)}</td><td style="white-space:nowrap">${x.um} ${esc(x.name)}<br><span class="upd">LightGBM ${x.why.p}%</span></td><td>${it(x.why.up,'pos')||'-'}</td><td>${it(x.why.down,'neg')||'-'}</td></tr>`).join('')+`</tbody></table></div><p class="upd" style="margin:4px 0 0">SHAP(木のモデルの予想を特徴量ごとに分ける方法)で、その特徴量の分を取り除いたときにその馬の勝率が何ポイント変わるかを出しています。印は3モデルの組み合わせで決まるので、LightGBM の理由は目安です。</p></details>`};
 const rule=`<details class="card"><summary>印の決め方と、印からの買い目の作り方(オッズ・人気は使いません)</summary><div class="mrule" style="margin-top:6px"><div>オッズを使わない3つのモデルがそれぞれ勝率を予想し、3つを組み合わせた<b>メインのアンサンブル(スタッキング(Ridge))の勝率</b>が高い順に印を付けます。<b>票</b>は、各モデルで勝率3位以内に入った数(0〜3票)で、参考として表示します。</div><div>3つのモデル: <b>LightGBM</b>(オッズ・人気・血統以外の全部の特徴量で学習) / <b>展開マップ</b>(展開マップの位置取り・上がり順位・CSI・突出度・ペース適性だけで学習したLightGBM) / <b>能力指数</b>(サイトの能力指数(走破指数の直近3走平均60%+直近5走の最高40%をレース内で標準化)を、過去のレースに合わせて勝率に換算)。</div><div>アンサンブルは4種類: <b>単純平均</b>(3つの平均) / <b>重み付け平均</b>(過去の成績が最も良くなる重みで平均) / <b>スタッキング(Ridge)</b>(3つの予想からRidge回帰で1着を予想し直す) / <b>ブレンディング</b>(スタッキングと同じ式を、学習の途中の時点のモデルに使う)。上から ${MO.map(m=>mb(m)+' '+MN[m]).join(' / ')} を1頭ずつ付けます。</div><div><span class="badge ana">穴</span> は注目用の別枠の印で、買い目には使いません。6番人気以下・単勝10〜100倍(8頭以上、新馬戦と障害を除く)で、「LightGBMの勝率が3位以内」「近3走の走破指数が3位以内」「前走は上がりが上位20%なのに中位以下」の2つ以上に当てはまる馬です。人気とオッズは予想した時点の値です。2023〜2026年の検証では3着内率は約21%(穴馬全体は約13%)でしたが、回収率は単勝86〜90%・複勝87〜88%で、100%には届いていません。</div></div>
 <p class="upd" style="margin:8px 0 0">買い目は本命 ◎ を軸に機械的に作ります: 単勝 ◎ / 複勝 ◎ / ワイド ◎-○▲ / 馬連 ◎-○▲△ / 三連複 ◎軸で ○▲△☆ へ流し(6点)。印はオッズを使わないので、オッズが変わっても変わりません(出走取消などで頭数が変わると付け直します)。期待値で選ぶ馬券は別に「買い目」ページで買い続け、記録としてずっと残します。3つのモデルとアンサンブルは毎週の学習し直しで作り直します。</p></details>`;let h='';
 {const K=D.mark_log;const yen=v=>(v<0?'-':'')+Math.abs(Math.round(v)).toLocaleString()+'円';const roi=q=>q.roi==null?'-':`<span class="${q.roi>=100?'pos':'neg'}">${q.roi}%</span>`;
  let k=`<div class="card" id="mlog"><h3>印と買い目の収支の記録(実際には買っていません・100円ずつ買ったことにした場合)</h3><p class="upd" style="margin:0 0 8px">印: 印の付いた馬の単勝・複勝を100円ずつ。買い目: ◎軸の買い目を1点100円ずつ。発走前の最後の印で記録し、確定したら払戻を付けます(出走取消は返還)。期待値で選んで実際に買う馬券(買い目ページ)とは別の記録です。</p>`;
  if(!K||!K.all){k+=`<div class="empty">まだ確定したレースがありません。${K&&K.pending_races?`結果待ち ${K.pending_races}レース(投資 ${yen(K.pending_stake)} の予定)。`:''}</div></div>`}
  else{const tl=[['合計',K.all],['印(単勝・複勝)',K.total['印']],['買い目(◎軸)',K.total['買い目']]].filter(x=>x[1]);
   k+=`<div class="mlk">`+tl.map(([n,q])=>`<div><div class="upd">${n}</div><b style="font-size:20px">${roi(q)}</b><div class="upd">投資 ${yen(q.stake)} / 回収 ${yen(q.payout)}<br>収支 <span class="${q.profit>=0?'pos':'neg'}">${q.profit>=0?'+':''}${yen(q.profit)}</span> ・ ${q.races}レース</div></div>`).join('')+`</div>`+
   `<p class="upd" style="margin:4px 0 8px">${esc(K.first)}〜${esc(K.last)} ・ 確定 ${K.n_races}レース${K.pending_races?` ・ 結果待ち ${K.pending_races}レース`:''}</p><div id="mlchart"></div>`;
   const tb=(hd,rows)=>`<div class="scroll" style="margin-top:8px"><table><thead><tr>${hd.map((x,i)=>`<th${i?' class="r"':''}>${x}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
   k+=tb(['印','点数','的中','的中率','投資','回収','回収率'],K.marks.map(q=>`<tr><td>${mb(q.mark)} ${esc(q.type)}</td><td class="r">${q.n}</td><td class="r">${q.hit}</td><td class="r">${(q.hit/q.n*100).toFixed(1)}%</td><td class="r">${yen(q.stake)}</td><td class="r">${yen(q.payout)}</td><td class="r">${roi(q)}</td></tr>`));
   k+=tb(['買い目(◎軸)','点数','的中','的中率','投資','回収','回収率'],K.bets.map(q=>`<tr><td>${esc(q.type)}</td><td class="r">${q.n}</td><td class="r">${q.hit}</td><td class="r">${(q.hit/q.n*100).toFixed(1)}%</td><td class="r">${yen(q.stake)}</td><td class="r">${yen(q.payout)}</td><td class="r">${roi(q)}</td></tr>`));
   k+=`<details style="margin-top:8px"><summary class="upd">月別</summary>`+tb(['月','種類','レース','投資','回収','収支','回収率'],K.months.map(q=>`<tr><td>${esc(q.month)}</td><td>${esc(q.kind)}</td><td class="r">${q.races}</td><td class="r">${yen(q.stake)}</td><td class="r">${yen(q.payout)}</td><td class="r ${q.profit>=0?'pos':'neg'}">${yen(q.profit)}</td><td class="r">${roi(q)}</td></tr>`))+`</details>`;
   if(K.recent&&K.recent.length)k+=`<details style="margin-top:6px"><summary class="upd">最近の的中(${K.recent.length})</summary>`+tb(['日付','レース','種類','券種','組','払戻'],K.recent.map(q=>`<tr><td>${esc(q.date)}</td><td>${esc(q.race)}</td><td>${esc(q.kind)}${q.kind=='印'?' '+mb(q.mark):''}</td><td>${esc(q.type)}</td><td>${esc(q.combo)}</td><td class="r">${yen(q.payout)}</td></tr>`))+`</details>`;
   k+=`</div>`}
  h+=k;
  {const F=K&&K.firm,FP=(K&&K.firm_pending)||[];const tb=(hd,rows)=>`<div class="scroll" style="margin-top:8px"><table><thead><tr>${hd.map((x,i)=>`<th${i?' class="r"':''}>${x}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
   let f=`<div class="card" id="firmk"><h3>検証中: 固さ×ケリーの馬連1点(実際には買っていません)</h3><p class="upd" style="margin:0 0 8px">ルール: 新馬戦・障害・6頭以下を除き、<b>固さ</b>(スタッキングの勝率から出した、三連複で最も確率の高い組の確率)が<b>30%以上</b>のレースで、勝率1位-2位の<b>馬連1点</b>。その組が来る確率を過去の的中率に合わせて補正し、馬連オッズ(取れなければ単勝オッズから推定)を掛けた<b>期待値が1を超えるときだけ</b>買います。賭け金は<b>1/4ケリー</b>(資金の上限5%)で、10万円から始めた仮想資金と、100円ずつの両方で記録します。<br>過去の検証(2025・2026年、補正は2023・2024年で決定): 約100レース、回収率133%、10万円→19.1万円(途中の最大の落ち込み39%)。ただし30%の基準は2023〜2026年の結果を見て決めたもので、まだ見ていないレースでの確認はこれからです。</p>`;
   if(F){const last=F.bank.length?F.bank[F.bank.length-1].bank:F.start;
    f+=`<div class="mlk"><div><div class="upd">100円ずつ</div><b style="font-size:20px">${roi(F)}</b><div class="upd">${F.races}レース ・ 的中 ${F.hit}<br>投資 ${yen(F.stake)} / 回収 ${yen(F.payout)}</div></div><div><div class="upd">1/4ケリーの仮想資金</div><b style="font-size:20px" class="${last>=F.start?'pos':'neg'}">${yen(last)}</b><div class="upd">${yen(F.start)}から</div></div></div>`;
    f+=tb(['日付','レース','馬連','固さ','ケリー','結果'],F.list.map(q=>`<tr><td>${esc(q.date)}</td><td>${esc(q.race)}</td><td>${esc(q.combo)}</td><td>${esc(q.firm)}</td><td class="r">${q.kelly==null?'-':q.kelly+'%'}</td><td class="r ${q.payout>100?'pos':''}">${q.status=='返還'?'返還':q.payout>0?yen(q.payout):'はずれ'}</td></tr>`))}
   else f+=`<div class="empty">まだ確定したレースがありません。</div>`;
   if(FP.length)f+=`<p class="upd" style="margin:8px 0 2px">結果待ち</p>`+tb(['日付','レース','馬連','固さ','ケリー'],FP.map(q=>`<tr><td>${esc(q.date)}</td><td>${esc(q.race)}</td><td>${esc(q.combo)}</td><td>${esc(q.firm)}</td><td class="r">${q.kelly==null?'-':q.kelly+'%'}</td></tr>`));
   h+=f+`</div>`}
  setTimeout(()=>{const box=document.getElementById('mlchart');if(!box||!K||!K.cum||!K.cum.length)return;
   const SR=[['印','#38bdf8'],['買い目','#fb923c']];const ds=[...new Set(K.cum.map(c=>c.date))].sort();if(ds.length<2){box.innerHTML='';return}
   const W=Math.max(320,Math.min(box.clientWidth||600,720)),H=200,L=62,R=14,T=12,Bm=26;
   const se=SR.map(([n,c])=>({n,c,p:K.cum.filter(q=>q.kind==n).map(q=>({d:q.date,v:q.payout-q.stake}))})).filter(s=>s.p.length);
   const vs=se.flatMap(s=>s.p.map(p=>p.v)).concat([0]);let lo=Math.min(...vs),hi=Math.max(...vs);if(hi==lo){hi+=100;lo-=100}const pd=(hi-lo)*.08;lo-=pd;hi+=pd;
   const X=d=>L+(W-L-R)*ds.indexOf(d)/(ds.length-1),Y=v=>T+(H-T-Bm)*(hi-v)/(hi-lo);
   let g=`<svg width="${W}" height="${H}" style="display:block;max-width:100%" role="img" aria-label="累計収支の推移">`;
   [lo+pd,(lo+hi)/2,hi-pd].forEach(v=>{g+=`<text x="${L-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--muted)">${Math.round(v).toLocaleString()}</text>`});
   g+=`<line x1="${L}" x2="${W-R}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--muted)" stroke-dasharray="3 3" stroke-width="1"/>`;
   g+=`<text x="${L}" y="${H-8}" font-size="11" fill="var(--muted)">${ds[0]}</text><text x="${W-R}" y="${H-8}" text-anchor="end" font-size="11" fill="var(--muted)">${ds[ds.length-1]}</text>`;
   se.forEach(s=>{g+=`<path d="${s.p.map((p,i)=>(i?'L':'M')+X(p.d).toFixed(1)+' '+Y(p.v).toFixed(1)).join('')}" fill="none" stroke="${s.c}" stroke-width="2"/>`;const e=s.p[s.p.length-1];g+=`<circle cx="${X(e.d)}" cy="${Y(e.v)}" r="4" fill="${s.c}" stroke="var(--bg,#0b1220)" stroke-width="2"><title>${s.n} ${e.d}: ${e.v.toLocaleString()}円</title></circle>`});
   g+=`</svg><div class="gvleg">`+se.map(s=>`<span><i style="background:${s.c}"></i>${s.n}の累計収支</span>`).join('')+`</div>`;box.innerHTML=g},0);}
 if(B&&B.marks&&B.scheme=='votes'){const ys=B.years;
  h+=`<div class="card"><h3>過去の検証(${ys[0]}〜${ys[ys.length-1]}年、各年はその前の年までで学習したモデル)</h3><div class="scroll"><table><thead><tr><th>印</th><th class="r">頭数</th><th class="r">勝率</th><th class="r">3着内</th><th class="r">同じ人気の平均</th><th class="r">単勝回収</th><th class="r">複勝回収</th></tr></thead><tbody>`+B.marks.map(r=>`<tr><td>${mb(r.mark)} ${MN[r.mark]}</td><td class="r">${r.n.toLocaleString()}</td><td class="r">${r.win}%</td><td class="r ${r.top3>r.exp3?'pos':'neg'}">${r.top3}%</td><td class="r">${r.exp3}%</td><td class="r">${r.tan}%</td><td class="r">${r.fuku}%</td></tr>`).join('')+`</tbody></table></div>`+
  `<div class="scroll" style="margin-top:10px"><table><thead><tr><th>買い目</th><th class="r">点数</th><th class="r">的中率</th><th class="r">回収率</th></tr></thead><tbody>`+B.bets.map(r=>`<tr><td>${esc(r.type)}</td><td class="r">${r.n.toLocaleString()}</td><td class="r">${r.hit}%</td><td class="r ${r.roi>=100?'pos':'neg'}">${r.roi}%</td></tr>`).join('')+`</tbody></table></div>`+(B.models?`<div class="scroll" style="margin-top:10px"><table><thead><tr><th>モデル</th><th class="r">対数損失(小さいほど良い。3年平均)</th></tr></thead><tbody>`+B.models.map(r=>`<tr><td>${esc({market:'参考: 市場(単勝オッズ)'}[r.model]||AJ[r.model]||r.model)}</td><td class="r">${r.nll}</td></tr>`).join('')+`</tbody></table></div>`:'')+`<p class="upd" style="margin:8px 0 0">${esc(B.note||'')}</p></div>`;}
 if(R){h+=`<div class="card"><h3>直近2週間の実績(${R.races}レース)</h3><div class="scroll"><table><thead><tr><th>印</th><th class="r">頭数</th><th class="r">勝率</th><th class="r">3着内</th></tr></thead><tbody>`+MO.filter(m=>R.marks[m]).map(m=>{const q=R.marks[m];return `<tr><td>${mb(m)} ${MN[m]}</td><td class="r">${q.n}</td><td class="r">${(q.win/q.n*100).toFixed(1)}%</td><td class="r">${(q.top3/q.n*100).toFixed(1)}%</td></tr>`}).join('')+`</tbody></table></div>`+
  `<div class="scroll" style="margin-top:10px"><table><thead><tr><th>買い目</th><th class="r">点数</th><th class="r">的中</th><th class="r">回収率(100円ずつ)</th></tr></thead><tbody>`+Object.entries(R.bets).map(([k,q])=>`<tr><td>${esc(k)}</td><td class="r">${q.n}</td><td class="r">${q.hit}</td><td class="r ${q.ret/q.n>=100?'pos':'neg'}">${(q.ret/q.n).toFixed(0)}%</td></tr>`).join('')+`</tbody></table></div><p class="upd" style="margin:6px 0 0">印の決め方を変える前のレースも含みます。</p></div>`;}
 const recH='<h3 class="sth">印の収支の記録と検証<small>100円ずつ買ったことにした記録・過去の検証・直近の実績</small></h3>';
 if(!L.length){el('markbox').innerHTML=rule+'<h3 class="sth">各レースの印</h3><div class="empty">出馬表が出て予想されると、ここに全レースの印が出ます(能力モデルの学習後)。</div>'+recH+h;return}
 let mday='';const races=L.map(r=>{const dh=r.date!==mday?(mday=r.date,`<div class="dgh">${esc(r.date)}<small>${L.filter(q=>q.date===r.date).length}レース</small></div>`):'';
  const ms=r.models||[];const nv=ms.length;const bn=r.blends||[];
  const pmc=(x,k)=>{const v=x.pm&&x.pm[k];if(v==null||(k=='ability'&&x.has_hist===false))return `<td class="r upd">データなし${v!=null?'<br>('+v+'%)':''}</td>`;const rk=x.pm_rank&&x.pm_rank[k];return `<td class="r" style="${rk&&rk<=3?'color:var(--pos,#34d399);font-weight:700':''}">${v}%${rk?'<br><span class="upd">'+rk+'位</span>':''}</td>`};
  const w=r.blend_w||{};
  const hs='<div class="scroll"><table class="stk"><thead><tr><th>印</th><th>馬</th>'+(nv?'<th class="r">票</th>':'')+(bn.length?bn.map(k=>`<th class="r" style="white-space:nowrap">${AS[k]||k}${k==r.blend_main?'<br><span class="upd">メイン</span>':''}</th>`).join(''):'<th class="r">勝率</th>')+ms.map(k=>`<th class="r" style="white-space:nowrap">${AS[k]||k}</th>`).join('')+'<th class="r">3着内</th><th class="r">人気</th><th class="r">単勝</th>'+(r.done?'<th class="r">着順</th>':'')+'</tr></thead><tbody>'+r.horses.map(x=>`<tr${x.mark||isA(x)?'':' style="opacity:.6"'}><td>${mb(x.mark)}${ab(x)}</td><td style="white-space:nowrap">${x.um} ${esc(x.name)}${x.has_hist===false?' <span class="badge">過去の出走データなし</span>':''}<br><span class="upd">${esc(x.jockey)}${isA(x)?' ・ '+esc(x.ana.why.join('・')):''}</span></td>${nv?`<td class="r"><b>${x.votes==null?'-':x.votes}</b><span class="upd">/${nv}</span></td>`:''}${bn.length?bn.map(k=>`<td class="r">${k==r.blend_main?'<b>':''}${x.pb&&x.pb[k]!=null?x.pb[k]+'%':'-'}${k==r.blend_main?'</b>':''}</td>`).join(''):`<td class="r"><b>${x.pw}%</b></td>`}${ms.map(k=>pmc(x,k)).join('')}<td class="r">${x.p3}%</td><td class="r">${x.pop==null?'-':x.pop+'番'}</td><td class="r">${x.odds==null?'-':x.odds}</td>${r.done?`<td class="r ${x.fin!=null&&x.fin<=3?'pos':''}">${x.fin==null?'-':x.fin+'着'}</td>`:''}</tr>`).join('')+'</tbody></table></div>'+whyBox(r);
  const firmLine=r=>{const b=r.firm_bet;if(!b||!b.target)return '';return `<div class="upd" style="margin-top:6px">固さ×ケリー(検証用): 固さ${b.firm}% → `+(b.buy?`<b>馬連 ${esc(b.combo)}</b>(補正後の確率${b.p}% × オッズ${b.odds} ${esc(b.odds_src||'')} = 期待値${b.ev}、1/4ケリーで資金の${(b.kelly*100).toFixed(1)}%)`+(r.done?` <span class="${b.ret>0?'pos':''}">${b.ret>0?'的中 '+Math.round(b.ret).toLocaleString()+'円':'はずれ'}</span>`:''):`見送り(馬連 ${esc(b.combo)} の期待値${b.ev==null?'-':b.ev}が1以下)`)+`</div>`};
  const g={};r.bets.forEach(b=>{(g[b.type]=g[b.type]||[]).push(b)});
  const bs=Object.entries(g).map(([t,bb])=>`<div><b>${esc(t)}</b> ${bb.map(b=>r.done?`<span class="${b.ret>0?'pos':''}">${esc(b.combo)}${b.ret>0?'('+b.ret.toLocaleString()+'円)':''}</span>`:esc(b.combo)).join(', ')}</div>`).join('');
  const top=r.horses.filter(x=>x.mark&&MO.indexOf(x.mark)<3).sort((a,c)=>MO.indexOf(a.mark)-MO.indexOf(c.mark)).map(x=>`${x.mark}${x.um}`).join(' ');
  const hole=r.horses.filter(isA).map(x=>x.um);
  const tag=r.scheme=='votes'?'':'<span class="badge">旧方式の印</span>';
  const gg=r.grade?`<span class="badge gg ${esc(String(r.grade).replace('GIII','G3').replace('GII','G2').replace('GI','G1'))}">${esc(r.grade)}</span>`:'';
  return dh+`<details class="card"${r.grade?' open':''}><summary><b class="rtt">${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''}</b> ${esc(r.race_name)} ${gg} <span class="upd">${esc(r.date)} ${esc(r.post_time)} ・ ${esc(r.course)}</span> <b style="margin-left:6px">${top}</b> ${hole.length?`<span class="badge ana">穴 ${hole.join(' ')}</span>`:''} ${tag}${r.has_odds?'':'<span class="badge">オッズ発表前</span>'}</summary>${hs}<p class="upd" style="margin:6px 0 0">左の4列はアンサンブル(太字がメイン)、右の3列は各モデルの勝率とレース内の順位。緑の太字 = そのモデルで勝率3位以内(1票)。横にスクロールできます。</p><div class="card" style="margin:10px 0 0;padding:10px 14px"><div class="upd" style="margin-bottom:4px">印からの買い目(◎軸・100円ずつの目安)</div>${bs||'-'}</div>${firmLine(r)}${ixBox(r)}</details>`}).join('');
 el('markbox').innerHTML=rule+`<h3 class="sth">各レースの印<small>${L.length}レース・重賞は開いた状態。行を押すと開閉</small></h3>`+races+recH+h;})();
// ---- 展開マップ
(function(){const L=D.pmap||[];
 if(!L.length){el('mapbox').innerHTML='<div class="empty">出馬表が出ると、ここに全レースの展開マップが出ます。</div>';return}
 const COL=['#e5e7eb','#475569','#ef4444','#3b82f6','#facc15','#22c55e','#f97316','#f472b6'];
 let FN=16;                                  // 表示中のレースの頭数(馬番から枠を出すのに使う。draw で入れる)
 const wk=(u,n)=>n<=8?u:n<=16?(u<=16-n?u:16-n+Math.ceil((u-16+n)/2)):n==17?Math.min(8,Math.ceil(u/2)):u<=12?Math.ceil(u/2):u<=15?7:8,
  fieldN=hs=>Math.max(hs.length,...hs.map(h=>h.um)),cl=um=>COL[wk(um,FN)-1],tc=um=>[1,5].includes(wk(um,FN))?'#0f172a':'#fff';
 const rad=v=>v==null?5:Math.max(6,Math.min(24,7+(v-30)/60*17));
 const bub=(P,o)=>{const W=470,H=360,Lm=46,Rm=14,Tm=30,Bm=44,id='c'+Math.random().toString(36).slice(2,8);
  const sx=v=>Lm+(v-o.x0)/(o.x1-o.x0)*(W-Lm-Rm),sy=v=>o.yrev?Tm+(v-o.y0)/(o.y1-o.y0)*(H-Tm-Bm):Tm+(o.y1-v)/(o.y1-o.y0)*(H-Tm-Bm);
  let g='';
  for(let v=Math.ceil(o.x0/o.xs)*o.xs;v<=o.x1+1e-9;v+=o.xs)g+=`<line x1="${sx(v)}" x2="${sx(v)}" y1="${Tm}" y2="${H-Bm}" stroke="rgba(148,163,184,.18)"/><text x="${sx(v)}" y="${H-Bm+14}" font-size="10" fill="#94a3b8" text-anchor="middle">${Math.round(v*10)/10}</text>`;
  for(let v=Math.ceil(o.y0/o.ys)*o.ys;v<=o.y1+1e-9;v+=o.ys)g+=`<line y1="${sy(v)}" y2="${sy(v)}" x1="${Lm}" x2="${W-Rm}" stroke="rgba(148,163,184,.18)"/><text x="${Lm-5}" y="${sy(v)+3}" font-size="10" fill="#94a3b8" text-anchor="end">${Math.round(v*10)/10}</text>`;
  let ov='';
  (o.vl||[]).forEach(a=>{ov+=`<line x1="${sx(a.v)}" x2="${sx(a.v)}" y1="${Tm}" y2="${H-Bm}" stroke="#ef4444" stroke-dasharray="2 3" opacity=".8"/>`+(a.t?`<text x="${sx(a.v)+4}" y="${Tm+12}" font-size="11" fill="#f87171">${a.t}</text>`:'')});
  (o.hl||[]).forEach(v=>{ov+=`<line y1="${sy(v)}" y2="${sy(v)}" x1="${Lm}" x2="${W-Rm}" stroke="#fb923c" stroke-dasharray="5 4"/>`});
  (o.vd||[]).forEach(v=>{ov+=`<line x1="${sx(v)}" x2="${sx(v)}" y1="${Tm}" y2="${H-Bm}" stroke="#fb923c" stroke-dasharray="5 4"/>`});
  (o.dg||[]).forEach(c=>{ov+=`<line x1="${sx(c-o.y0)}" y1="${sy(o.y0)}" x2="${sx(c-o.y1)}" y2="${sy(o.y1)}" stroke="#fb923c" stroke-dasharray="6 4" opacity=".8"/>`});
  (o.tx||[]).forEach(a=>{ov+=`<text x="${sx(a.x)}" y="${Tm+12}" font-size="11" fill="#f87171" text-anchor="${a.a||'start'}">${a.t}</text>`});
  const pts=P.filter(p=>p.x!=null&&p.y!=null).sort((a,c)=>rad(c.r)-rad(a.r)).map(p=>`<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="${rad(p.r)}" fill="${cl(p.um)}" fill-opacity=".62" stroke="${p.real===false?'#f59e0b':'#e2e8f0'}" stroke-width="${p.real===false?1.4:.8}" ${p.real===false?'stroke-dasharray="3 2"':''}/><text x="${sx(p.x)}" y="${sy(p.y)+4}" font-size="${rad(p.r)>9?11:9}" font-weight="700" text-anchor="middle" fill="${tc(p.um)}">${p.um}</text>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}"><defs><clipPath id="${id}"><rect x="${Lm}" y="${Tm}" width="${W-Lm-Rm}" height="${H-Tm-Bm}"/></clipPath></defs>${g}<g clip-path="url(#${id})">${ov}</g>${pts}<text x="${(Lm+W-Rm)/2}" y="${H-6}" font-size="11" fill="#cbd5e1" text-anchor="middle">${o.xl}</text><text transform="translate(12 ${(Tm+H-Bm)/2}) rotate(-90)" font-size="11" fill="#cbd5e1" text-anchor="middle">${o.yl}</text></svg>`};
 const bars=(hs,n)=>{const W=470,H=360,Lm=40,Rm=14,Tm=14,Bm=36,k=Math.max(n,hs.length),bw=(W-Lm-Rm)/k,sy=v=>H-Bm-(v/90)*(H-Tm-Bm);let s='';
  for(let v=0;v<=90;v+=10)s+=`<line x1="${Lm}" x2="${W-Rm}" y1="${sy(v)}" y2="${sy(v)}" stroke="rgba(148,163,184,.18)"/><text x="${Lm-5}" y="${sy(v)+3}" font-size="10" fill="#94a3b8" text-anchor="end">${v}</text>`;
  hs.forEach(h=>{const x=Lm+(h.um-1)*bw+bw*.18,w=bw*.64;
   if(h.pos!=null){const f=(n-h.pos)/Math.max(n-1,1)*70+10;s+=`<rect x="${x}" y="${sy(f)}" width="${w}" height="${sy(0)-sy(f)}" fill="#22d3ee" fill-opacity=".75" stroke="#0e7490"/>`}
   if(h.csi_min!=null){s+=`<rect x="${x+w*.15}" y="${sy(h.csi_max)}" width="${w*.7}" height="${Math.max(2,sy(h.csi_min)-sy(h.csi_max))}" fill="#facc15" fill-opacity=".85" stroke="#a16207"/><line x1="${x}" x2="${x+w}" y1="${sy(h.csi)}" y2="${sy(h.csi)}" stroke="#ea580c" stroke-width="2"/>`}
   s+=`<text x="${x+w/2}" y="${H-Bm+14}" font-size="10" fill="#94a3b8" text-anchor="middle">${h.um}</text>`});
  return `<svg viewBox="0 0 ${W} ${H}">${s}<text x="${(Lm+W-Rm)/2}" y="${H-6}" font-size="11" fill="#cbd5e1" text-anchor="middle">馬番</text></svg>`};
 const lines=(hs)=>{const W=470,H=360,Lm=40,Rm=24,Tm=14,Bm=40;const S=hs.filter(h=>h.last_laps&&h.last_laps.length>2).map(h=>({um:h.um,v:h.last_laps.slice(1)}));
  if(!S.length)return '<div class="empty">個別ラップのある馬がいません。</div>';
  const K=Math.min(12,Math.max(...S.map(s=>s.v.length)));const ys=S.flatMap(s=>s.v.slice(-K));let lo=Math.floor(Math.min(...ys)*2)/2-.2,hi=Math.ceil(Math.max(...ys)*2)/2+.2;if(hi-lo>4){lo=Math.max(lo,10.5);hi=Math.min(hi,14.5)}
  const sx=i=>Lm+i/(K-1)*(W-Lm-Rm),sy=v=>Tm+(Math.min(hi,Math.max(lo,v))-lo)/(hi-lo)*(H-Tm-Bm);let g='';
  for(let v=Math.ceil(lo*2)/2;v<=hi;v+=.5)g+=`<line x1="${Lm}" x2="${W-Rm}" y1="${sy(v)}" y2="${sy(v)}" stroke="rgba(148,163,184,.18)"/><text x="${Lm-5}" y="${sy(v)+3}" font-size="10" fill="#94a3b8" text-anchor="end">${v.toFixed(1)}</text>`;
  for(let i=0;i<K;i++)g+=`<text x="${sx(i)}" y="${H-Bm+14}" font-size="10" fill="#94a3b8" text-anchor="middle">${(K-i)*200}</text>`;
  const ln=S.map(s=>{const v=s.v.slice(-K),o=K-v.length;const pts=v.map((x,i)=>`${sx(i+o)},${sy(x)}`).join(' ');const e=v.length-1;
   return `<polyline points="${pts}" fill="none" stroke="${cl(s.um)}" stroke-width="1.8" opacity=".85"/><circle cx="${sx(e+o)}" cy="${sy(v[e])}" r="7" fill="${cl(s.um)}"/><text x="${sx(e+o)}" y="${sy(v[e])+3.5}" font-size="9" font-weight="700" text-anchor="middle" fill="${tc(s.um)}">${s.um}</text>`}).join('');
  return `<svg viewBox="0 0 ${W} ${H}">${g}${ln}<text x="${(Lm+W-Rm)/2}" y="${H-6}" font-size="11" fill="#cbd5e1" text-anchor="middle">ゴールまでの距離(m)・直近1走</text><text transform="translate(11 ${(Tm+H-Bm)/2}) rotate(-90)" font-size="11" fill="#cbd5e1" text-anchor="middle">200mのタイム(秒・下ほど速い)</text></svg>`};
 // ---- マップの形: 馬番・コースの傾向・ラップを、混ぜずに別々の見た目で重ねる
 const LAY={den:['密度','#f59e0b'],gate:['馬番','#e879f9'],course:['馬場(コース)傾向','#4ade80'],laps:['ラップ','#22d3ee']},onFull={den:0,gate:1,course:0,laps:1};
 let dl=[],easy=true,foc='laps',selP='ai',hsel=null,anim=0,on={den:0,gate:0,course:0,laps:1};
 const setOn=()=>{on=easy?{den:0,gate:+(foc=='gate'),course:+(foc=='course'),laps:+(foc=='laps')}:onFull};
 const UP='#22d3ee',DN='#f43f5e';
 const sig=z=>1/(1+Math.exp(-z)),cl01=v=>Math.max(0,Math.min(1,v));
 const flow=v=>{const n=v.length,m=v.slice(3,-3);const k=(v[0]<9?500:600)/(200*n-(v[0]<9?100:0));return [v[0]+v[1]+v[2]-k*v.reduce((s,a)=>s+a,0),n>=7?m.reduce((s,a)=>s+a,0)/m.length-(v[1]+v[2]+v[n-3]+v[n-2]+v[n-1])/5:0,v[n-1]-(v[n-2]+v[n-3])/2]};
 // 1レース分の計算。馬の材料は x=隊列位置 y=能力 g=馬番(どれも0〜1)
 const mkShape=(r)=>{const s=r.shape;if(!s)return null;const H=r.horses.filter(h=>h.pos!=null&&h.csi!=null);if(H.length<3)return null;
  const mm=f=>{const a=H.map(f);return [Math.min(...a),Math.max(...a)]},[px,qx]=mm(h=>h.pos),[py,qy]=mm(h=>h.csi),N=(v,a,b)=>b-a>1e-9?cl01((v-a)/(b-a)):.5;
  const ums=r.horses.map(h=>h.um).sort((a,b)=>a-b);
  const P=H.map(h=>({um:h.um,x:N(h.pos,px,qx),y:N(h.csi,py,qy),g:ums.length>1?ums.indexOf(h.um)/(ums.length-1):.5}));
  const blk=(k,v)=>s.terms[k].reduce((t,q,i)=>t+s.c[k][i]*q.split('*').reduce((m,n)=>m*v[n],1),0);
  const F=()=>{const a=flow(s.lap),b=flow(s.lap.map((v,i)=>v+(dl[i]||0)));return b.map((v,i)=>Math.max(-3,Math.min(3,(v-a[i])/s.sd[i])))};
  const ref=(x,y)=>s.b0+blk('base',{x,y})+blk('gate',{x,y,g:.5});
  // 3着以内は合計3頭なので、条件を変えても合計が同じになるようにならす
  const T=P.reduce((t,p)=>t+sig(ref(p.x,p.y)),0);
  const lift=z=>{let a=-8,b=8;for(let i=0;i<40;i++){const m=(a+b)/2;if(z.reduce((t,v)=>t+sig(v+m),0)>T)b=m;else a=m}return (a+b)/2};
  const layer=(fh,fs)=>{const z=P.map(fh),c=lift(z);return {pt:Object.fromEntries(P.map((p,i)=>[p.um,(sig(z[i]+c)-sig(ref(p.x,p.y)))*100])),at:(x,y)=>sig(fs(x,y)+c)}};
  const f=F(),fv={f1:f[0],f2:f[1],f3:f[2]},cv={cp:s.cp,cg:s.cg};
  return {s,P,f,box:[px,qx,py,qy],ref:(x,y)=>sig(ref(x,y)),den:(()=>{const f=(x,y)=>P.reduce((t,p)=>t+Math.exp(-.5*(((x-p.x)/.12)**2+((y-p.y)/.14)**2)),0),m=Math.max(...P.map(p=>f(p.x,p.y)));return (x,y)=>f(x,y)/m})(),
   gate:layer(p=>s.b0+blk('base',p)+blk('gate',p),(x,y)=>ref(x,y)),
   course:layer(p=>ref(p.x,p.y)+blk('course',{...p,...cv}),(x,y)=>ref(x,y)+blk('course',{x,y,g:.5,...cv})),
   laps:layer(p=>ref(p.x,p.y)+blk('laps',{...p,...fv}),(x,y)=>ref(x,y)+blk('laps',{x,y,g:.5,...fv})),
   tilt:(x,y)=>Math.exp(blk('laps',{x,y,g:.5,...fv}))}};
 // 等高線(マーチングスクエア)。fn(横の割合, 縦の割合) → 値
 const contour=(fn,t,L,T,w,h)=>{const NX=44,NY=28,cw=w/NX,ch=h/NY,V=[];let d='';for(let j=0;j<=NY;j++){V.push([]);for(let i=0;i<=NX;i++)V[j].push(fn(i/NX,j/NY))}
  for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const a=V[j][i],b=V[j][i+1],c=V[j+1][i+1],e=V[j+1][i],X=i*cw+L,Y=j*ch+T,q=(m,n)=>(t-m)/(n-m);
   const k=(a>t?8:0)|(b>t?4:0)|(c>t?2:0)|(e>t?1:0),S={1:'lb',2:'br',3:'lr',4:'tr',5:'ltbr',6:'tb',7:'lt',8:'lt',9:'tb',10:'trlb',11:'tr',12:'lr',13:'br',14:'lb'}[k];if(!S)continue;
   const pt=z=>z=='t'?[X+cw*q(a,b),Y]:z=='r'?[X+cw,Y+ch*q(b,c)]:z=='b'?[X+cw*q(e,c),Y+ch]:[X,Y+ch*q(a,e)];
   for(let m=0;m<S.length;m+=2){const u=pt(S[m]),v=pt(S[m+1]);d+=`M${u[0].toFixed(1)} ${u[1].toFixed(1)}L${v[0].toFixed(1)} ${v[1].toFixed(1)}`}}return d};
 // 図の中の線: 灰の破線=平均的な流れ、水色=今のラップ、緑=このコースの傾向
 const LV=[.15,.3,.45];
 // L,T,w,h は馬のいる範囲(隊列位置0〜1・能力0〜1)の四角
 const lines3=(M,L,T,w,h)=>{if(!M)return '';const F=fn=>(a,b)=>fn(a,1-b);let o='';
  const K=on.laps?'laps':easy&&on.course?'course':null;
  if(K&&(K=='course'||M.f.some(v=>Math.abs(v)>1e-6))){const NX=30,NY=18,q=[];let mx=0;for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const x=(i+.5)/NX,y=1-(j+.5)/NY,d=(M[K].at(x,y)-M.ref(x,y))*100;q.push([i,j,d]);mx=Math.max(mx,Math.abs(d))}
   if(mx>.05)o+=q.map(([i,j,d])=>{const a=Math.abs(d)/mx*.5;return a<.04?'':`<rect x="${(L+i*w/NX).toFixed(1)}" y="${(T+j*h/NY).toFixed(1)}" width="${(w/NX+.5).toFixed(1)}" height="${(h/NY+.5).toFixed(1)}" fill="${d>0?'#22d3ee':'#f43f5e'}" fill-opacity="${a.toFixed(3)}"/>`}).join('');M.mx=mx}
  if(easy)return o;
  const nm=(fn,c)=>{for(let j=0;j<=28;j++){if(fn(.02,1-j/28)<LV[1])return j?`<text x="${L+5}" y="${(T+Math.max(12,j/28*h-4)).toFixed(1)}" font-size="10" fill="${c}" paint-order="stroke" stroke="#0d1628" stroke-width="3">30%</text>`:''}return ''};
  if(on.laps||on.course)o+=`<path d="${LV.map(t=>contour(F(M.ref),t,L,T,w,h)).join('')}" fill="none" stroke="#94a3b8" stroke-opacity=".75" stroke-width="1.1" stroke-dasharray="4 4"/>`;
  if(on.course)o+=`<path d="${contour(F(M.course.at),LV[1],L,T,w,h)}" fill="none" stroke="${LAY.course[1]}" stroke-width="2.2"/>`;
  if(on.laps)o+=LV.map((t,i)=>`<path d="${contour(F(M.laps.at),t,L,T,w,h)}" fill="none" stroke="${LAY.laps[1]}" stroke-width="${i==1?2.6:1.4}"/>`).join('')+nm(M.laps.at,LAY.laps[1]);
  return o};
 // 馬ごとの印: 紫の針=馬番(左が内・右が外、長いほど影響が大きい) / 水色の▲▼=ラップの影響
 const glyph=(M,um,x,y,R)=>{if(!M)return '';const p=M.P.find(q=>q.um==um);if(!p)return '';let o='';
  if(easy){const e=M[foc].pt[um];return Math.abs(e)<.3?'':`<circle cx="${x}" cy="${y}" r="${R+4}" fill="none" stroke="${e>0?UP:DN}" stroke-width="${(2+Math.min(5,Math.abs(e)*1.6)).toFixed(1)}"/>`}
  if(on.gate){const e=M.gate.pt[um],a=(p.g-.5)*Math.PI*.9,l=7+Math.min(16,Math.abs(e)*4),x1=x+Math.sin(a)*(R+1),y1=y-Math.cos(a)*(R+1),x2=x+Math.sin(a)*(R+l),y2=y-Math.cos(a)*(R+l);
   o+=`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${LAY.gate[1]}" stroke-width="3" stroke-linecap="round" ${e<0?'stroke-opacity=".45"':''}/>`}
  if(on.laps){const e=M.laps.pt[um];if(Math.abs(e)>=.3){const z=Math.min(8,3+Math.abs(e)),b=y+R+3;o+=e>0?`<path d="M${x} ${b}l${z} ${z*1.4}h${-2*z}z" fill="${LAY.laps[1]}"/>`:`<path d="M${x-z} ${b}h${2*z}l${-z} ${z*1.4}z" fill="none" stroke="${LAY.laps[1]}" stroke-width="1.6"/>`}}
  return o};
 // 馬場(コース)の傾向の目盛り。図の中には混ぜず、図の上に置く
 const gauge=(s)=>{const g=(t,a,b,v,q)=>`<div style="min-width:230px;flex:1"><div class="upd">${t}</div><div style="display:flex;gap:8px;align-items:center;font-size:12px"><span>${a}</span><span style="position:relative;flex:1;height:8px;border-radius:4px;background:var(--panel2)"><i style="position:absolute;left:50%;top:-3px;width:1px;height:14px;background:var(--muted)"></i><i style="position:absolute;top:-3px;width:14px;height:14px;border-radius:50%;background:${LAY.course[1]};left:calc(${(50+v/3*46).toFixed(1)}% - 7px)"></i>${q==null?'':`<i title="直近8日間" style="position:absolute;top:-5px;width:14px;height:14px;border-radius:50%;border:2px solid #f8fafc;left:calc(${(50+Math.max(-3,Math.min(3,q))/3*46).toFixed(1)}% - 9px)"></i>`}</span><span>${b}</span></div></div>`;
  const z=s.recent||[];return `<div style="display:flex;gap:18px;flex-wrap:wrap;margin:10px 0 4px">${g('前後の傾向','前が残る','差しが届く',s.cp,z[0]==null?null:z[0]/.041)}${g('内外の傾向','内が良い','外が良い',s.cg,z[1]==null?null:z[1]/.049)}</div><div class="upd">緑の丸 = このコースの過去の傾向(図の緑の線に使う)。白い輪 = 同じ競馬場の直近8日間の傾向(参考。当日の傾向とはほとんど一致しないので、図の形には使わない)</div>`};
 const grpOf=(i,n)=>i<3?0:i>=n-1?2:(n>=7&&i<n-3)?1:3;
 const lapSvg=(s)=>{const W=Math.max(300,Math.min(900,(el('lapbox')||{}).clientWidth||900)),nw=W<560,H=210,L=44,R=16,T=16,B=34,n=s.lap.length,v=s.lap.map((a,i)=>a+(dl[i]||0)),lo=Math.floor((Math.min(...s.lap.slice(1))-1)*2)/2,hi=Math.ceil((Math.max(...s.lap)+1)*2)/2;
  const sx=i=>L+(i+.5)/n*(W-L-R),sy=a=>T+(Math.min(hi,Math.max(lo,a))-lo)/(hi-lo)*(H-T-B);let g='';
  for(let a=Math.ceil(lo);a<=hi;a++)g+=`<line x1="${L}" x2="${W-R}" y1="${sy(a)}" y2="${sy(a)}" stroke="rgba(148,163,184,.18)"/><text x="${L-6}" y="${sy(a)+4}" font-size="11" fill="#94a3b8" text-anchor="end">${a}</text>`;
  const pl=(a,c,x)=>`<polyline points="${a.map((q,i)=>sx(i)+','+sy(q)).join(' ')}" fill="none" stroke="${c}" ${x}/>`;
  g+=pl(s.lap,'#94a3b8','stroke-width="1.4" stroke-dasharray="4 4"')+pl(v,LAY.laps[1],'stroke-width="2.6"');
  v.forEach((a,i)=>{g+=`<circle cx="${sx(i)}" cy="${sy(a)}" r="${nw?7:9}" fill="#0d1628" stroke="${LAY.laps[1]}" stroke-width="2.6"/><text x="${sx(i)}" y="${sy(a)-14<T-2?sy(a)+24:sy(a)-14}" font-size="${nw?(n>10?8.5:10):12}" font-weight="700" fill="#e8eefc" text-anchor="middle">${nw&&n>8&&i%2&&i<n-1?'':a.toFixed(1)}</text><text x="${sx(i)}" y="${H-B+16}" font-size="10" fill="#94a3b8" text-anchor="middle">${nw?(i==0?'発走':i%2&&i<n-1?'':(n-i)*200):i==0?'スタート':i==n-1?'ゴール前':'残り'+(n-i)*200+'m'}</text>`});
  return {svg:`<svg id="lapsvg" viewBox="0 0 ${W} ${H}" style="touch-action:none;cursor:ns-resize" role="img" aria-label="ハロンラップ。点を上下に動かすと図の形が変わる">${g}</svg>`,n,W,H,L,R,T,B,lo,hi}};
 const fl=s=>s.lap[0]<9?'500m':'3F';                      // 2500m などは最初のラップが100m
 const PRE={'平均':[0,0,0],'消耗戦':[-1,-.1,.6],'持続戦':[-.2,-.35,.2],'瞬発戦':[.5,.4,-.3],'前残り':[1.2,.1,-.2]};
 const setG=(s,a)=>{const n=s.lap.length;dl=s.lap.map((_,i)=>{const g=grpOf(i,n);return g==0?a[0]/3:g==1?a[1]:g==2?a[2]:0})};
 const getG=(s)=>{const n=s.lap.length,q=[0,0,0],k=[0,0,0];s.lap.forEach((_,i)=>{const g=grpOf(i,n);if(g<3){q[g]+=dl[i]||0;k[g]++}});return [q[0],k[1]?q[1]/k[1]:0,q[2]]};
 const advCard=(r)=>{const s=mkShape(r)?r.shape:null;if(!s)return '<div class="card"><p class="upd" style="margin:0">このレースは、馬番・傾向・ラップを重ねる材料が足りません(走ったことのある馬が3頭未満、同じコースの過去のラップが10レース未満、または次の予想の更新を待っています)。</p></div>';
  const mid=s.lap.length>=7,sl=(i,t,m)=>`<label style="flex:1;min-width:190px;font-size:12.5px">${t} <b id="sv${i}"></b><input type="range" id="sl${i}" min="${-m}" max="${m}" step="0.05" value="0" style="width:100%"></label>`;
  const key=(k,t)=>`<label style="display:flex;gap:8px;align-items:center;border:1.5px solid ${LAY[k][1]};border-radius:10px;padding:7px 12px;font-size:13px;cursor:pointer;flex:1;min-width:150px"><input type="checkbox" data-lay="${k}" ${onFull[k]?'checked':''} style="accent-color:${LAY[k][1]};width:17px;height:17px"><span><b>${LAY[k][0]}</b><br><span class="upd">${t}</span></span></label>`;
  return `<div id="adv" ${easy?'hidden':''}>
   <p style="margin:0 0 8px"><b>山が高い所ほど、3着以内に来やすい。</b>流れを変えると山の形が変わります(変化は見やすいよう${EX}倍に強調)。横になぞると回せます</p>
   <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px">${Object.keys(PRE).map(k=>[k,(FLOW.find(f=>f[0]==k)||[])[1]]).concat([['ai','出走馬から予想']]).map(([k,t])=>`<button type="button" class="lpb" data-pre="${k}" ${btn(false,'padding:6px 12px;font-size:13px')}>${t}</button>`).join('')}</div>
   <div style="position:relative"><canvas id="cv3" tabindex="0" role="img" aria-label="3次元の図。横が前後の位置、奥が能力、高さが3着以内の来やすさ。矢印キーで回せる" style="width:100%;height:470px;display:block;border-radius:10px;background:#0b1220;touch-action:pan-y;cursor:grab"></canvas><div style="position:absolute;right:8px;top:8px;display:flex;gap:4px">${['ななめ','正面','横','真上'].map(v=>`<button type="button" data-view="${v}" ${btn(false,'padding:4px 9px;font-size:12px')}>${v}</button>`).join('')}</div></div>
   <div style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0">${key('laps','山の形と色(青=上がる 赤=下がる)')}${key('gate','棒の長さ(長い=枠が有利)')}${key('course','緑の網の高さ')}${key('den','床の色(濃い=馬が多い)')}</div>
   <div id="ans3"></div>
   <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:12px"><b>ラップを自分で動かす</b><span class="upd">点を上下に(上ほど速い)。山がその場で変わります</span></div><div class="upd" id="lapinfo"></div>
   <div id="lapbox" style="overflow-x:auto;margin-top:6px"></div>
   <details style="margin-top:8px"><summary>つまみ・コースの傾向・読み方</summary><div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:8px">${sl(0,'前半'+fl(s),2)}${mid?sl(1,'中盤(1ハロンあたり)',.8):''}${sl(2,'最後の1ハロン',1)}</div>${gauge(s)}
   <p class="upd" style="margin:8px 0 0">山は、馬番が真ん中の馬がその場所にいるときの3着以内の割合。変化は小さいので、見えるように<b>${EX}倍に強調</b>しています(<b id="mxs"></b>)。棒の白い目盛りが、枠の影響が無いときの長さ。黄色いふちは能力の上位3頭。灰の破線は${esc(s.lap_src)}の過去${s.lap_n}レースの平均ラップ。下の2つの図の線は15%・30%・45%で、太い線が30%。</p></details></div>`};
 // ---- かんたん表示: 上から見た隊列。横 = 前後(過去の位置取り)、縦 = 枠の内外、色と大きさ = 選んだ情報での有利・不利
 const FLOW=[['ai','出走馬から予想','この顔ぶれなら'],['平均','ふつう','いつもの流れ'],['消耗戦','前半とばす','最後に脚が止まる'],['持続戦','ずっと速い','息が入らない'],['瞬発戦','直線で一気','中盤でひと息'],['前残り','ゆっくり','前の馬が楽']];
 const FOC={laps:['流れ','レースの流れで変わる'],gate:['枠','馬番の内・外で変わる'],course:['コース','このコースの傾向で変わる']};
 // 出走馬の構成から予想した「前半3F−後半3F」の差を、半分ずつ前半と後半のラップに分ける
 const target=(r,k)=>{const s=r.shape,n=s.lap.length;if(k!='ai'){const o=dl;setG(s,PRE[k]||[0,0,0]);const t=dl;dl=o;return t}
  const d=((r.pace_g||{}).pace_diff||{}).comp_eff||0;return s.lap.map((_,i)=>i<3?d/6:i>=n-3?-d/6:0)};
 const spark=(r,k)=>{const s=r.shape,n=s.lap.length,t=target(r,k),W=104,H=40,mx=.55,sx=i=>6+i/(n-1)*(W-12),sy=v=>H/2+Math.max(-1,Math.min(1,v/mx))*(H/2-5);
  return `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true" style="width:100%;display:block"><line x1="6" x2="${W-6}" y1="${H/2}" y2="${H/2}" stroke="#64748b" stroke-dasharray="3 3"/><polyline points="${t.map((v,i)=>sx(i).toFixed(1)+','+sy(v).toFixed(1)).join(' ')}" fill="none" stroke="${UP}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></svg>`};
 const field=(r,M,hs)=>{const w=(el('fieldbox')||{}).clientWidth||860,nw=w<560,W=nw?360:900,H=nw?300:300,L=nw?20:34,R=nw?20:34,T=26,B=34,turf=!String(r.course).startsWith('ダ');
  const k=foc,sx=x=>L+18+x*(W-L-R-36),sy=g=>H-B-20-g*(H-T-B-40),top=M.P.slice().sort((a,b)=>b.y-a.y).slice(0,3).map(p=>p.um);
  let g=`<rect x="0" y="${T}" width="${W}" height="${H-T-B}" fill="${turf?'#14532d':'#5b3a1e'}" fill-opacity=".55"/>`;
  for(let i=1;i<4;i++)g+=`<line x1="0" x2="${W}" y1="${T+(H-T-B)*i/4}" y2="${T+(H-T-B)*i/4}" stroke="#fff" stroke-opacity=".07"/>`;
  g+=`<line x1="0" x2="${W}" y1="${H-B}" y2="${H-B}" stroke="#f8fafc" stroke-width="4"/><text x="${L}" y="17" font-size="12.5" font-weight="700" fill="#e8eefc">← 前の馬</text><text x="${W-R}" y="17" font-size="12.5" font-weight="700" fill="#e8eefc" text-anchor="end">後ろの馬</text><text x="${W/2}" y="17" font-size="11.5" fill="#94a3b8" text-anchor="middle">外枠</text><text x="${W/2}" y="${H-10}" font-size="11.5" fill="#94a3b8" text-anchor="middle">内枠(内側の柵)</text>`;
  // 重なる馬は少しずらして離す(前後・内外の並びはほぼ変わらない)
  const Q=Object.fromEntries(M.P.map(p=>[p.um,[sx(p.x),sy(p.g)]])),ks=Object.keys(Q),mg=nw?27:46,vy=nw?1:1.25;
  for(let t=0;t<60;t++)for(let i=0;i<ks.length;i++)for(let j=i+1;j<ks.length;j++){const a=Q[ks[i]],b=Q[ks[j]],dx=b[0]-a[0],dy=(b[1]-a[1])*vy,d=Math.hypot(dx,dy)||.01;if(d<mg){const f=(mg-d)/2/d*.5;a[0]-=dx*f;b[0]+=dx*f;a[1]-=dy*f;b[1]+=dy*f;[a,b].forEach(c=>{c[0]=Math.max(18,Math.min(W-18,c[0]));c[1]=Math.max(T+18,Math.min(H-B-(nw?18:30),c[1]))})}}
  g+=M.P.slice().sort((a,b)=>M[k].pt[a.um]-M[k].pt[b.um]).map(p=>{const e=M[k].pt[p.um],q=Math.max(-3,Math.min(3,e)),b=nw?12:15,R0=Math.abs(e)<.3?b:q>0?b+q*(nw?3.4:4.6):b+q*(nw?1.4:1.9),[x,y]=Q[p.um],c=Math.abs(e)<.3?'#94a3b8':e>0?UP:DN,nm=String((hs.find(h=>h.um==p.um)||{}).name||'');
   return `<g data-h="${p.um}" style="cursor:pointer" tabindex="0" role="button" aria-label="${p.um}番 ${esc(nm)} ${e>.3?'有利':e<-.3?'不利':'ほぼ変わらない'}">${e>=.3?`<circle cx="${x}" cy="${y}" r="${R0+6}" fill="${UP}" fill-opacity=".22"/>`:''}<circle cx="${x}" cy="${y}" r="${R0.toFixed(1)}" fill="${c}" fill-opacity="${e<=-.3?.75:.95}" stroke="${top.includes(p.um)?'#facc15':hsel==p.um?'#fff':'#0d1628'}" stroke-width="${top.includes(p.um)?3.5:hsel==p.um?3:1.5}"/><text x="${x}" y="${y+4.5}" font-size="${nw?11.5:13.5}" font-weight="800" text-anchor="middle" fill="#0b1220">${p.um}</text>${nw?'':`<text x="${x}" y="${y+R0+13}" font-size="10.5" text-anchor="middle" fill="#e8eefc" paint-order="stroke" stroke="#0d1628" stroke-width="3">${esc(nm.slice(0,6))}</text>`}</g>`}).join('');
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;display:block;border-radius:10px" role="img" aria-label="上から見た隊列。青く大きい馬が有利、赤く小さい馬が不利">${g}</svg>`};
 const chip=(M,u,hs,c)=>`<span style="display:inline-flex;align-items:center;gap:6px;margin:0 10px 6px 0"><b style="display:inline-grid;place-items:center;min-width:26px;height:26px;border-radius:13px;background:${c};color:#0b1220">${u}</b>${esc((hs.find(h=>h.um==u)||{}).name||'')}</span>`;
 const answer=(M,hs)=>{const e=M.P.map(p=>[p.um,M[foc].pt[p.um]]),up=e.filter(a=>a[1]>=.3).sort((a,b)=>b[1]-a[1]).slice(0,3),dn=e.filter(a=>a[1]<=-.3).sort((a,b)=>a[1]-b[1]).slice(0,3),mx=Math.max(...e.map(a=>Math.abs(a[1]))),lv=mx<.3?0:mx<1?1:mx<2.5?2:3;
  const row=(t,a,c)=>`<div style="display:flex;gap:10px;align-items:baseline;flex-wrap:wrap"><b style="color:${c};min-width:3em">${t}</b><span>${a.length?a.map(x=>chip(M,x[0],hs,c)).join(''):'<span class="upd">目立つ馬はいません</span>'}</span></div>`;
  const h=hsel!=null&&M.P.find(p=>p.um==hsel),w=v=>v>=.3?`<b style="color:${UP}">有利</b>(+${v.toFixed(1)})`:v<=-.3?`<b style="color:${DN}">不利</b>(−${Math.abs(v).toFixed(1)})`:'ほぼ変わらない';
  return row('有利',up,UP)+row('不利',dn,DN)+`<div style="display:flex;gap:8px;align-items:center;margin-top:4px" class="upd">影響の大きさ ${[1,2,3].map(i=>`<i style="width:22px;height:8px;border-radius:4px;background:${i<=lv?'#facc15':'var(--panel2)'}"></i>`).join('')} <b>${['ほぼなし','小','中','大'][lv]}</b></div>`
   +(h?`<div style="margin-top:8px;padding:8px 12px;border-radius:8px;background:var(--panel2)"><b>${h.um} ${esc((hs.find(q=>q.um==h.um)||{}).name||'')}</b> ・ 流れ: ${w(M.laps.pt[h.um])} ・ 枠: ${w(M.gate.pt[h.um])} ・ コース: ${w(M.course.pt[h.um])}<div class="upd">数字は、3着以内に入る割合が何ポイント変わるか。3つは別々の情報なので足していません</div></div>`:'<div class="upd" style="margin-top:6px">馬を押すと、その馬の有利・不利が3つとも出ます</div>')};
 const btn=(on,x)=>`style="cursor:pointer;color:inherit;border-radius:10px;border:2px solid ${on?UP:'transparent'};background:var(--panel2);${x}"`;
 const easyTop=(r)=>`<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">${Object.entries(FOC).map(([k,[t,d]])=>`<button type="button" data-foc="${k}" aria-pressed="${foc==k}" ${btn(foc==k,'padding:8px 14px;flex:1;min-width:92px;text-align:left')}><b style="font-size:15px">${t}</b><br><span class="upd">${d}</span></button>`).join('')}</div>`
  +(foc=='laps'?`<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(96px,1fr));gap:8px;margin-bottom:10px">${FLOW.map(([k,t,d])=>`<button type="button" data-flow="${k}" aria-pressed="${selP==k}" ${btn(selP==k,'padding:6px 8px;text-align:center')}>${spark(r,k)}<b style="font-size:13.5px">${t}</b><br><span class="upd" style="font-size:11px">${d}</span></button>`).join('')}</div>`:'');
 const ctlCard=(r)=>{if(!mkShape(r))return advCard(r);
  return `<div class="card"><div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px"><h3 style="margin:0">どの馬に有利？</h3><span style="display:inline-flex;gap:6px">${[['1','かんたん'],['0','くわしく']].map(([v,t])=>`<button type="button" data-mode="${v}" aria-pressed="${easy==(v=='1')}" ${btn(easy==(v=='1'),'padding:5px 14px;font-size:13px')}>${t}</button>`).join('')}</span></div><div id="easy" ${easy?'':'hidden'}><div id="easytop"></div><div id="fieldbox"></div><p class="upd" style="margin:6px 0 10px"><b style="color:${UP}">青くて大きい</b> = 有利 ・ <b style="color:${DN}">赤くて小さい</b> = 不利 ・ <b style="color:#facc15">黄色いふち</b> = 能力の上位3頭。「流れ」の小さな線は、上ほど速い</p><div id="ansbox"></div></div>${advCard(r)}</div>`};
 // ---- くわしく: 3次元の山。横 = 前後、奥 = 能力、高さ = 3着以内の来やすさ(平均の流れの山 + ラップによる変化を EX 倍に強調)
 //   床の色 = 密度 / 山の形と色 = ラップ / 緑の網 = コースの傾向 / 棒の長さ = 馬番。それぞれ別の形なので混ざらない
 const EX=6,V3={yaw:-.42,pit:.62};let ball=[];
 const draw3=(r,M,hs)=>{const cv=el('cv3');if(!cv||!cv.clientWidth)return;const W=cv.clientWidth,nw=W<560,H=nw?340:470,dp=Math.min(2,window.devicePixelRatio||1);cv.style.height=H+'px';cv.width=W*dp;cv.height=H*dp;
  const c=cv.getContext('2d');c.scale(dp,dp);const cy=Math.cos(V3.yaw),sy=Math.sin(V3.yaw),cp=Math.cos(V3.pit),sp=Math.sin(V3.pit);
  const TOP=Math.max(.45,...M.P.map(p=>M.ref(p.x,p.y)),M.ref(0,1),M.ref(1,1)),hz=v=>Math.max(0,Math.min(1.25,v/TOP))*.6,Z0=-.16;
  // 世界(x 0〜1, y 0〜1, 高さ) → 画面と奥行き
  const p1=(x,y,z)=>{const X=(x-.5)*(nw?2:2.7),Z=(y-.5)*1.5,a=X*cy-Z*sy,b=X*sy+Z*cy,q=1/(1+(b*cp-z*sp)*.13);return [a*q,-(b*sp+z*cp)*q,b*cp-z*sp]};
  // どの向きでも全体が収まる大きさにする(流れを変えても大きさは変わらない)
  const bx=[];[-.06,1.06].forEach(x=>[-.06,1.06].forEach(y=>{bx.push(p1(x,y,Z0),p1(x,y,y>.5?.9:.42))}));const lo=i=>Math.min(...bx.map(b=>b[i])),hi=i=>Math.max(...bx.map(b=>b[i])),pt=nw?40:46,S=Math.min((W-(nw?24:60))/(hi(0)-lo(0)),(H-pt-22)/(hi(1)-lo(1))),ox=W/2-(hi(0)+lo(0))/2*S,oy=pt+(H-pt-22)/2-(hi(1)+lo(1))/2*S;
  const pj=(x,y,z)=>{const p=p1(x,y,z);return [ox+p[0]*S,oy+p[1]*S,p[2]]};
  const NX=30,NY=20,G=[],mx={v:.3};for(let j=0;j<=NY;j++){G.push([]);for(let i=0;i<=NX;i++){const x=i/NX,y=j/NY,b=M.ref(x,y),d=on.laps?M.laps.at(x,y)-b:0;mx.v=Math.max(mx.v,Math.abs(d)*100);G[j].push([x,y,hz(b+d*EX),d*100,M.den(x,y),hz(b+(M.course.at(x,y)-b)*EX),b])}}
  const it=[],path=(a,f,k,w)=>{c.beginPath();a.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));if(f){c.closePath();c.fillStyle=f;c.fill()}if(k){c.strokeStyle=k;c.lineWidth=w||1;c.stroke()}};
  const mix=(a,b,t)=>a.map((v,i)=>Math.round(v+(b[i]-v)*t));
  // 床
  for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const q=[G[j][i],G[j][i+1],G[j+1][i+1],G[j+1][i]].map(g=>pj(g[0],g[1],Z0)),v=on.den?(G[j][i][4]+G[j+1][i+1][4])/2:0;path(q,`rgb(${mix([18,28,48],[245,158,11],Math.min(1,v)*.8).join()})`)}
  // 山
  for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const g=[G[j][i],G[j][i+1],G[j+1][i+1],G[j+1][i]],q=g.map(a=>pj(a[0],a[1],a[2])),h=(g[0][2]+g[2][2])/2,d=(g[0][3]+g[2][3])/2,t=Math.min(1,Math.abs(d)/Math.max(1.2,mx.v)),
    sl=Math.max(-.25,Math.min(.25,(g[1][2]-g[0][2])*2.2+(g[0][2]-g[3][2])*.8)),b=mix([44,62,96],[176,196,226],Math.min(1,h)*.75).map(v=>v*(1+sl)),k=mix(b,d>0?[34,211,238]:[244,63,94],t*.85);
    it.push([q.reduce((s,p)=>s+p[2],0)/4,()=>path(q,`rgba(${k.map(v=>Math.max(0,Math.min(255,Math.round(v)))).join()},.93)`,'rgba(11,18,32,.16)',.5)])}
  const side=(a)=>{for(let i=0;i<a.length-1;i++){const p=a[i],q=a[i+1],f=[pj(p[0],p[1],p[2]),pj(q[0],q[1],q[2]),pj(q[0],q[1],Z0),pj(p[0],p[1],Z0)];it.push([(f[0][2]+f[2][2])/2,()=>path(f,'rgba(30,44,72,.82)')])}};
  if(cy>0)side(G[0]);else side(G[NY]);if(sy<0)side(G.map(g=>g[NX]));else side(G.map(g=>g[0]));
  const mk=[];
  // コースの傾向の網
  if(on.course){for(let j=0;j<=NY;j+=4)for(let i=0;i<NX;i++){const a=G[j][i],b=G[j][i+1],p=pj(a[0],a[1],a[5]+.012),q=pj(b[0],b[1],b[5]+.012);it.push([(p[2]+q[2])/2-.03,()=>path([p,q],null,LAY.course[1],nw?1.3:1.8)])}
   for(let i=0;i<=NX;i+=5)for(let j=0;j<NY;j++){const a=G[j][i],b=G[j+1][i],p=pj(a[0],a[1],a[5]+.012),q=pj(b[0],b[1],b[5]+.012);it.push([(p[2]+q[2])/2-.03,()=>path([p,q],null,LAY.course[1],nw?1.3:1.8)])}}
  // 馬: 棒の長さ = 馬番の影響(ふつう = 白い目盛りの高さ)
  const nmq=[];ball=[];const top=M.P.slice().sort((a,b)=>b.y-a.y).slice(0,3).map(p=>p.um);
  M.P.forEach(p=>{const b=M.ref(p.x,p.y),z=hz(b+(on.laps?(M.laps.at(p.x,p.y)-b)*EX:0)),e=on.gate?M.gate.pt[p.um]:0,L0=.17,L=L0+Math.max(-.12,Math.min(.17,e*.05)),a=pj(p.x,p.y,z),m=pj(p.x,p.y,z+L0),t=pj(p.x,p.y,z+L),d=on.laps?M.laps.pt[p.um]:0,R=nw?9:12;ball.push([p.um,t[0],t[1]]);
   it.push([a[2]-.06,()=>{path([a,t],null,on.gate?LAY.gate[1]:'#cbd5e1',on.gate?4:2);c.beginPath();c.ellipse(a[0],a[1],4,2.2,0,0,7);c.fillStyle='#0b1220';c.fill()}]);
   mk.push([a[2],()=>{if(on.gate)path([[m[0]-6,m[1]],[m[0]+6,m[1]]],null,'#f8fafc',2);c.beginPath();c.arc(t[0],t[1],R,0,7);c.fillStyle=Math.abs(d)<.3?'#cbd5e1':d>0?UP:DN;c.fill();c.lineWidth=top.includes(p.um)?3:hsel==p.um?3:1.5;c.strokeStyle=hsel==p.um?'#fff':top.includes(p.um)?'#facc15':'#0b1220';c.stroke();c.fillStyle='#0b1220';c.font=`800 ${nw?10.5:12.5}px sans-serif`;c.textAlign='center';c.textBaseline='middle';c.fillText(p.um,t[0],t[1]+.5);
     if(hsel==p.um||(!nw&&top.includes(p.um))){nmq.push([String((hs.find(h=>h.um==p.um)||{}).name||''),t[0],t[1]-R-10])}}])});
  it.sort((a,b)=>b[0]-a[0]).forEach(a=>a[1]());mk.sort((a,b)=>b[0]-a[0]).forEach(a=>a[1]());
  const bxs=ball.map(b=>[b[1]-11,b[1]+11,b[2]-11,b[2]+11]);c.font='700 12px sans-serif';c.textAlign='center';c.textBaseline='middle';
  // 向きの文字は床のふちに置く。山の向こう側になるものは山の上に出す
  c.font=`700 ${nw?11:13}px sans-serif`;c.textAlign='center';c.textBaseline='middle';[['前の馬',-.09,.5],['後ろの馬',1.09,.5],['能力 低い',.5,-.12],['能力 高い',.5,1.12]].forEach(([t,x,y])=>{const e=[Math.max(0,Math.min(1,x)),Math.max(0,Math.min(1,y))],far=pj(x,y,0)[2]>pj(.5,.5,0)[2]+.12,p=pj(x,y,far?hz(M.ref(e[0],e[1]))+.2:Z0);c.lineWidth=4;c.strokeStyle='#0b1220';const X=Math.max(30,Math.min(W-30,p[0])),Y=Math.max(12,Math.min(H-10,p[1]));c.strokeText(t,X,Y);c.fillStyle='#e8eefc';c.fillText(t,X,Y);const w=c.measureText(t).width/2+3;bxs.push([X-w,X+w,Y-8,Y+8])});
  c.font='700 12px sans-serif';
  nmq.sort((a,b)=>b[2]-a[2]).forEach(([n,x,y])=>{const w=c.measureText(n).width/2+3;x=Math.max(w+4,Math.min(W-w-4,x));for(let k=0;k<12&&bxs.some(b=>x-w<b[1]&&x+w>b[0]&&y-7<b[3]&&y+7>b[2]);k++)y-=8;bxs.push([x-w,x+w,y-7,y+7]);c.lineWidth=3.5;c.strokeStyle='#0b1220';c.strokeText(n,x,y);c.fillStyle='#fff';c.fillText(n,x,y)});};
 const wire3=(r,hs,go,get)=>{const cv=el('cv3');if(!cv)return;let p=null,mv=0;const re=()=>draw3(r,get(),hs);
  cv.onpointerdown=e=>{p=[e.clientX,e.clientY];mv=0;cv.setPointerCapture(e.pointerId)};
  cv.onpointermove=e=>{if(!p)return;const dx=e.clientX-p[0],dy=e.clientY-p[1];mv+=Math.abs(dx)+Math.abs(dy);p=[e.clientX,e.clientY];V3.yaw+=dx*.008;if(e.pointerType!='touch')V3.pit=Math.max(.12,Math.min(1.5,V3.pit+dy*.006));re()};
  cv.onpointerup=e=>{if(p&&mv<6){const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,q=ball.map(a=>[a[0],Math.hypot(a[1]-x,a[2]-y)]).sort((a,b)=>a[1]-b[1])[0];hsel=q&&q[1]<26?(hsel==q[0]?null:q[0]):null;go()}p=null};cv.onpointercancel=()=>{p=null};
  cv.onkeydown=e=>{const k={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];if(!k)return;e.preventDefault();V3.yaw+=k[0];V3.pit=Math.max(.12,Math.min(1.5,V3.pit+k[1]));re()};
  const vw={'ななめ':[-.42,.62],'正面':[0,.3],'横':[-1.57,.3],'真上':[0,1.5]};
  el('adv').querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{const a=[V3.yaw,V3.pit],t=vw[b.dataset.view],t0=performance.now();a[0]=((a[0]+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI)-Math.PI;const f=n=>{const q=Math.min(1,Math.max(0,(n-t0)/400)),k=1-(1-q)**3;V3.yaw=a[0]+(t[0]-a[0])*k;V3.pit=a[1]+(t[1]-a[1])*k;re();if(q<1)requestAnimationFrame(f)};requestAnimationFrame(f)});
  window.onresize=()=>{if(el('cv3'))go()}};
 const effT=(M,hs)=>{if(!M)return '';const c=(v,k)=>`<td class="r" style="white-space:nowrap;color:${Math.abs(v)<.3?'var(--muted)':LAY[k][1]}">${v>0?'+':v<0?'−':'±'}${Math.abs(v).toFixed(1)}</td>`;
  return `<details open style="margin-top:8px"><summary>馬ごとの影響(情報ごと・3着以内の割合の変化、ポイント)</summary><div class="scroll"><table><thead><tr><th>馬</th><th class="r">馬番</th><th class="r">コースの傾向</th><th class="r">ラップ</th></tr></thead><tbody>${M.P.map(p=>`<tr><td>${p.um} ${esc((hs.find(h=>h.um==p.um)||{}).name||'')}</td>${c(M.gate.pt[p.um],'gate')}${c(M.course.pt[p.um],'course')}${c(M.laps.pt[p.um],'laps')}</tr>`).join('')}</tbody></table></div></details><p class="upd" style="margin:6px 0 0">それぞれ、ほかの2つを「ふつう」にしたときの変化です。足し合わせた予想ではなく、印や買い目にも使っていません。</p>`};
 const lg4=(x,y)=>easy?`<g transform="translate(${x} ${y})"><circle cx="7" cy="6" r="6" fill="none" stroke="${UP}" stroke-width="3.5"/><text x="20" y="10">有利になる馬</text><circle cx="7" cy="28" r="6" fill="none" stroke="${DN}" stroke-width="3.5"/><text x="20" y="32">不利になる馬</text><text x="0" y="52" fill="#94a3b8">輪が太いほど影響大</text></g>`:`<g transform="translate(${x} ${y})"><line x1="0" x2="14" y1="4" y2="4" stroke="#94a3b8" stroke-dasharray="4 3"/><text x="20" y="8">平均的な流れ</text><line x1="0" x2="14" y1="24" y2="24" stroke="${LAY.laps[1]}" stroke-width="2.6"/><text x="20" y="28">今のラップ</text><line x1="0" x2="14" y1="44" y2="44" stroke="${LAY.course[1]}" stroke-width="2.4"/><text x="20" y="48">コースの傾向</text><line x1="7" x2="1" y1="70" y2="58" stroke="${LAY.gate[1]}" stroke-width="3" stroke-linecap="round"/><text x="20" y="68">馬番(左=内 右=外)</text><text x="20" y="82" fill="#94a3b8">薄い針はマイナス</text><path d="M7 94l5 8h-10z" fill="${LAY.laps[1]}"/><text x="20" y="102">ラップで上がる馬</text><path d="M2 114h10l-5 8z" fill="none" stroke="${LAY.laps[1]}" stroke-width="1.6"/><text x="20" y="122">ラップで下がる馬</text></g>`;
 // 図だけを描き直す(ラップを動かすたびに呼ぶ)
 const redraw=(r,hs,xm)=>{const M=mkShape(r),s=M?r.shape:null;const keep=['vmapbox','geobox'].map(i=>{const e=el(i).querySelector('div');return e?e.scrollLeft:0}),op=[...el('geobox').querySelectorAll('details')].map(d=>d.open);
  el('vmapbox').innerHTML=vmap(hs,xm,M);el('geobox').innerHTML=geo(r.geo,hs,M);const od=el('effbox').querySelector('details'),oo=od?od.open:true;el('effbox').innerHTML=effT(M,hs);if(el('effbox').querySelector('details'))el('effbox').querySelector('details').open=oo;
  ['vmapbox','geobox'].forEach((i,k)=>{const e=el(i).querySelector('div');if(e)e.scrollLeft=keep[k]});[...el('geobox').querySelectorAll('details')].forEach((d,i)=>{d.open=!!op[i]});
  if(!s)return;
  el('easytop').innerHTML=easyTop(r);el('fieldbox').innerHTML=field(r,M,hs);el('ansbox').innerHTML=answer(M,hs);
  if(!easy){draw3(r,M,hs);const f0=foc;foc='laps';el('ans3').innerHTML=answer(M,hs);foc=f0;el('adv').querySelectorAll('[data-pre]').forEach(b=>{b.style.borderColor=selP==b.dataset.pre?UP:'transparent';b.setAttribute('aria-pressed',selP==b.dataset.pre)})}
  el('mxs').textContent=M&&M.mx?`いまは最大 ${M.mx.toFixed(1)}ポイント`:'いまは平均の流れ';const b=el('lapbox'),x=b.scrollLeft;b.innerHTML=lapSvg(s).svg;b.scrollLeft=x;
  const q=getG(s),sg=v=>(v>0?'+':v<0?'−':'±')+Math.abs(v).toFixed(2)+'秒';q.forEach((v,i)=>{if(el('sl'+i)){el('sl'+i).value=v;el('sv'+i).textContent=sg(v)}});
  const v=s.lap.map((a,i)=>a+(dl[i]||0)),t=v.reduce((a,c)=>a+c,0),n=v.length;el('lapinfo').textContent=`前半${fl(s)} ${(v[0]+v[1]+v[2]).toFixed(1)}秒 ・ 後半3F ${(v[n-3]+v[n-2]+v[n-1]).toFixed(1)}秒 ・ 合計 ${Math.floor(t/60)}分${(t%60).toFixed(1)}秒`};
 const wire=(r,hs,xm)=>{const s=mkShape(r)?r.shape:null,go=()=>redraw(r,hs,xm);setOn();hsel=null;cancelAnimationFrame(anim);if(s){if(!selP)selP='ai';dl=target(r,selP)}go();if(!s)return;
  // 流れを選ぶと、今の形から選んだ形へなめらかに動く
  const to=k=>{selP=k;const a=s.lap.map((_,i)=>dl[i]||0),b=target(r,k);cancelAnimationFrame(anim);if(matchMedia('(prefers-reduced-motion: reduce)').matches){dl=b;return go()}
   const t0=performance.now(),f=t=>{const p=Math.min(1,Math.max(0,(t-t0)/450)),q=1-(1-p)**3;dl=p<1?a.map((v,i)=>v+(b[i]-v)*q):b;go();if(p<1)anim=requestAnimationFrame(f)};anim=requestAnimationFrame(f)};
  wire3(r,hs,go,()=>mkShape(r));
  const card=el('easy');
  card.onclick=e=>{const f=e.target.closest('[data-flow]'),k=e.target.closest('[data-foc]'),h=e.target.closest('[data-h]');if(f)to(f.dataset.flow);else if(k){foc=k.dataset.foc;setOn();go()}else if(h){hsel=hsel==h.dataset.h?null:+h.dataset.h;go()}};
  card.onkeydown=e=>{const h=e.target.closest&&e.target.closest('[data-h]');if(h&&(e.key=='Enter'||e.key==' ')){e.preventDefault();hsel=+h.dataset.h;go()}};
  el('mapbox').querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{easy=b.dataset.mode=='1';setOn();el('easy').hidden=!easy;el('adv').hidden=easy;el('mapbox').querySelectorAll('[data-mode]').forEach(c=>{const o=easy==(c.dataset.mode=='1');c.setAttribute('aria-pressed',o);c.style.borderColor=o?UP:'transparent'});go()});
  el('mapbox').querySelectorAll('[data-lay]').forEach(c=>c.onchange=()=>{onFull[c.dataset.lay]=c.checked?1:0;go()});
  el('mapbox').querySelectorAll('[data-pre]').forEach(c=>c.onclick=()=>to(c.dataset.pre));
  [0,1,2].forEach(i=>{const e=el('sl'+i);if(e)e.oninput=()=>{selP=null;const n=s.lap.length,q=getG(s),d=e.value-q[i];dl=s.lap.map((_,j)=>(dl[j]||0)+(grpOf(j,n)==i?(i==0?d/3:d):0));go()}});
  const b=el('lapbox');let at=-1;
  const mv=e=>{const g=lapSvg(s),k=el('lapsvg').getBoundingClientRect(),y=(e.clientY-k.top)/k.height*g.H,v=g.lo+(y-g.T)/(g.H-g.T-g.B)*(g.hi-g.lo);dl=s.lap.map((_,j)=>dl[j]||0);dl[at]=Math.max(-2,Math.min(2,Math.round((Math.max(g.lo,Math.min(g.hi,v))-s.lap[at])*20)/20));go()};
  b.onpointerdown=e=>{const g=lapSvg(s),k=el('lapsvg').getBoundingClientRect(),x=(e.clientX-k.left)/k.width*g.W;selP=null;at=Math.max(0,Math.min(g.n-1,Math.floor((x-g.L)/(g.W-g.L-g.R)*g.n)));b.setPointerCapture(e.pointerId);e.preventDefault();mv(e)};
  b.onpointermove=e=>{if(at>=0)mv(e)};b.onpointerup=b.onpointercancel=()=>{at=-1}};
 const vmap=(hs,xm,M)=>{const S=hs.filter(h=>h.pos!=null&&h.csi!=null);if(S.length<3)return '<div class="empty">位置取りと能力指数がそろった馬が3頭未満なので、予想マップは出せません。</div>';
  const W=900,H=440,Lm=52,Rm=150,Tm=18,Bm=46,pw=W-Lm-Rm,ph=H-Tm-Bm;
  const ys=S.map(h=>h.csi);let y0=Math.floor(Math.min(...ys)/5)*5-5,y1=Math.ceil(Math.max(...ys)/5)*5+5;const x0=0,x1=xm;
  const sx=v=>Lm+(v-x0)/(x1-x0)*pw,sy=v=>Tm+(y1-v)/(y1-y0)*ph;
  // 密度(全頭の点からのガウスの和)
  const NX=60,NY=30,bx=Math.max(1.2,(x1-x0)*.09),by=Math.max(3,(y1-y0)*.12),V=[];let mx=0;
  for(let j=0;j<=NY;j++){V.push([]);for(let i=0;i<=NX;i++){const x=x0+i/NX*(x1-x0),y=y1-j/NY*(y1-y0);let v=0;S.forEach(h=>{v+=Math.exp(-.5*(((x-h.pos)/bx)**2+((y-h.csi)/by)**2))});V[j].push(v);mx=Math.max(mx,v)}}
  const cw=pw/NX,ch=ph/NY;let g='';
  for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const v=(V[j][i]+V[j][i+1]+V[j+1][i]+V[j+1][i+1])/4/mx;if(on.den&&v>.04)g+=`<rect x="${(Lm+i*cw).toFixed(1)}" y="${(Tm+j*ch).toFixed(1)}" width="${(cw+.6).toFixed(1)}" height="${(ch+.6).toFixed(1)}" fill="#f59e0b" fill-opacity="${(v*(M&&on.laps&&dl.some(q=>q)?.22:.5)).toFixed(3)}"/>`}
  // 等高線(マーチングスクエア)
  const lv=[.2,.4,.6,.8];let ct='';
  lv.forEach(L=>{const t=L*mx;for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){const a=V[j][i],b=V[j][i+1],c=V[j+1][i+1],d=V[j+1][i];
   const X=i*cw+Lm,Y=j*ch+Tm,f=(p,q)=>(t-p)/(q-p);const e={t:[X+cw*f(a,b),Y],r:[X+cw,Y+ch*f(b,c)],b:[X+cw*f(d,c),Y+ch],l:[X,Y+ch*f(a,d)]};
   const k=(a>t?8:0)|(b>t?4:0)|(c>t?2:0)|(d>t?1:0);const T={1:['l','b'],2:['b','r'],3:['l','r'],4:['t','r'],5:['l','t','b','r'],6:['t','b'],7:['l','t'],8:['l','t'],9:['t','b'],10:['t','r','l','b'],11:['t','r'],12:['l','r'],13:['b','r'],14:['l','b']}[k];
   if(T)for(let s=0;s<T.length;s+=2){const p=e[T[s]],q=e[T[s+1]];ct+=`M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}`}}});
  if(on.den)g+=`<path d="${ct}" fill="none" stroke="#fde68a" stroke-opacity=".55" stroke-width="1"/>`;
  if(M){const b=M.box;g+=lines3(M,sx(b[0]),sy(b[3]),sx(b[1])-sx(b[0]),sy(b[2])-sy(b[3]))}
  for(let v=0;v<=x1;v+=2)g+=`<line x1="${sx(v)}" x2="${sx(v)}" y1="${Tm}" y2="${H-Bm}" stroke="rgba(148,163,184,.15)"/><text x="${sx(v)}" y="${H-Bm+15}" font-size="11" fill="#94a3b8" text-anchor="middle">${v}</text>`;
  for(let v=y0;v<=y1;v+=5)g+=`<line y1="${sy(v)}" y2="${sy(v)}" x1="${Lm}" x2="${W-Rm}" stroke="rgba(148,163,184,.15)"/><text x="${Lm-6}" y="${sy(v)+4}" font-size="11" fill="#94a3b8" text-anchor="end">${v}</text>`;
  // 3つのグループ(k-means。位置取りと能力を標準化して分ける)
  const K=Math.min(3,S.length),sdv=a=>{const m=a.reduce((s,v)=>s+v,0)/a.length;return Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/a.length)||1};
  const ux=sdv(S.map(h=>h.pos)),uy=sdv(S.map(h=>h.csi)),Pz=S.map(h=>[h.pos/ux,h.csi/uy]),dd=(p,q)=>(p[0]-q[0])**2+(p[1]-q[1])**2;
  let C=[Pz[ys.indexOf(Math.max(...ys))].slice()];while(C.length<K){let bi=0,bd=-1;Pz.forEach((p,i)=>{const m=Math.min(...C.map(c=>dd(p,c)));if(m>bd){bd=m;bi=i}});C.push(Pz[bi].slice())}
  let A=[];for(let it=0;it<50;it++){A=Pz.map(p=>{let b=0;C.forEach((c,k)=>{if(dd(p,c)<dd(p,C[b]))b=k});return b});C=C.map((c,k)=>{const m=Pz.filter((_,i)=>A[i]==k);return m.length?[m.reduce((s,p)=>s+p[0],0)/m.length,m.reduce((s,p)=>s+p[1],0)/m.length]:c})}
  const GN=['A','B','C'],ord=C.map((c,k)=>k).sort((a,b)=>C[b][1]-C[a][1]),gname=k=>GN[ord.indexOf(k)];
  const mxp=S.reduce((s,h)=>s+h.pos,0)/S.length,myc=S.reduce((s,h)=>s+h.csi,0)/S.length;
  C.forEach((c,k)=>{const x=sx(c[0]*ux),y=sy(c[1]*uy);g+=`<g stroke="#f8fafc" stroke-width="3" stroke-linecap="round"><line x1="${x-7}" y1="${y-7}" x2="${x+7}" y2="${y+7}"/><line x1="${x-7}" y1="${y+7}" x2="${x+7}" y2="${y-7}"/></g><text x="${x+10}" y="${y-8}" font-size="12" font-weight="700" fill="#f8fafc">${gname(k)}</text>`});
  // 馬(枠の色・馬番と馬名)
  S.slice().sort((a,b)=>a.csi-b.csi).forEach(h=>{const x=sx(h.pos),y=sy(h.csi);g+=`<circle cx="${x}" cy="${y}" r="9" fill="${cl(h.um)}" stroke="#0d1628" stroke-width="2"/><text x="${x}" y="${y+4}" font-size="10" font-weight="700" text-anchor="middle" fill="${tc(h.um)}">${h.um}</text><text x="${x+12}" y="${y+4}" font-size="11" fill="#e8eefc" paint-order="stroke" stroke="#0d1628" stroke-width="3">${esc(h.name||'')}</text>`});
  S.forEach(h=>{g+=glyph(M,h.um,sx(h.pos),sy(h.csi),9)});
  const leg=`<g font-size="11" fill="#cbd5e1"><rect x="${W-Rm+16}" y="${Tm+4}" width="14" height="10" fill="#f59e0b" fill-opacity=".45"/><text x="${W-Rm+36}" y="${Tm+13}">馬が集まる所</text><path d="M${W-Rm+16} ${Tm+30}h14" stroke="#fde68a" stroke-opacity=".7"/><text x="${W-Rm+36}" y="${Tm+34}">密度の等高線</text><g stroke="#f8fafc" stroke-width="2.4"><line x1="${W-Rm+18}" y1="${Tm+46}" x2="${W-Rm+28}" y2="${Tm+56}"/><line x1="${W-Rm+18}" y1="${Tm+56}" x2="${W-Rm+28}" y2="${Tm+46}"/></g><text x="${W-Rm+36}" y="${Tm+55}">グループの中心</text>${M?lg4(W-Rm+16,Tm+76):''}</g>`;
  const svg=`<div style="overflow-x:auto"><svg viewBox="0 0 ${W} ${H}" style="min-width:660px" role="img" aria-label="予想マップ">${g}${leg}<text x="${Lm+pw/2}" y="${H-8}" font-size="12" fill="#cbd5e1" text-anchor="middle">予想位置取り(過去5走の平均順位・小さいほど前)</text><text transform="translate(14 ${Tm+ph/2}) rotate(-90)" font-size="12" fill="#cbd5e1" text-anchor="middle">能力指数 CSI(直近3走の中央値)</text></svg></div>`;
  const grp=[0,1,2].slice(0,K).map(r=>{const k=ord[r],m=S.filter((_,i)=>A[i]==k);if(!m.length)return '';const ax=m.reduce((s,h)=>s+h.pos,0)/m.length,ay=m.reduce((s,h)=>s+h.csi,0)/m.length;
   return `<li><b>グループ${GN[r]}</b>(${ax<mxp-.5?'前め':ax>mxp+.5?'後ろめ':'中団'}・能力${ay>myc+1?'上位':ay<myc-1?'下位':'平均'}): ${m.sort((a,b)=>a.um-b.um).map(h=>h.um+' '+esc(h.name||'')).join('、')}</li>`}).join('');
  return svg+`<ul class="upd" style="margin:6px 0 0;padding-left:18px">${grp}</ul>`};
 const geo=(G,hs,M)=>{if(!G)return '<div class="empty">過去10年に同じ条件のレースが無いので、幾何学マップは出せません。</div>';
  const W=900,H=480,Lm=56,Rm=210,Tm=50,Bm=50,pw=W-Lm-Rm,ph=H-Tm-Bm,x0=-.06,x1=1.06,y0=-.12,y1=1.12;
  const sx=v=>Lm+(v-x0)/(x1-x0)*pw,sy=v=>Tm+(y1-v)/(y1-y0)*ph,id='g'+Math.random().toString(36).slice(2,8);
  const ZC={1:'#f472b6',2:'#38bdf8',3:'#0aac23'},ZN={1:'1着',2:'2着',3:'3着'};
  const star=(x,y,r,c)=>{let p='';for(let i=0;i<10;i++){const a=-Math.PI/2+i*Math.PI/5,rr=i%2?r*.45:r;p+=(i?'L':'M')+(x+rr*Math.cos(a)).toFixed(1)+' '+(y+rr*Math.sin(a)).toFixed(1)}return `<path d="${p}Z" fill="${c}" stroke="#0d1628" stroke-width="1.2"/>`};
  const tri=(x,y,r,c)=>`<path d="M${x} ${y-r}L${x+r*.95} ${y+r*.7}L${x-r*.95} ${y+r*.7}Z" fill="${c}" stroke="#0d1628" stroke-width="1.2"/>`;
  const sq=(x,y,r,c)=>`<rect x="${x-r*.75}" y="${y-r*.75}" width="${r*1.5}" height="${r*1.5}" fill="${c}" stroke="#0d1628" stroke-width="1.2"/>`;
  const MK={1:star,2:tri,3:sq};
  let g='';
  for(let v=0;v<=1.0001;v+=.2)g+=`<line x1="${sx(v)}" x2="${sx(v)}" y1="${Tm}" y2="${H-Bm}" stroke="rgba(148,163,184,.15)"/><text x="${sx(v)}" y="${H-Bm+16}" font-size="11" fill="#94a3b8" text-anchor="middle">${v.toFixed(1)}</text><line y1="${sy(v)}" y2="${sy(v)}" x1="${Lm}" x2="${W-Rm}" stroke="rgba(148,163,184,.15)"/><text x="${Lm-6}" y="${sy(v)+4}" font-size="11" fill="#94a3b8" text-anchor="end">${v.toFixed(1)}</text>`;
  const moved=k=>{const q=G.zones[k];if(!M||!on.laps||!dl.some(v=>v))return q;const p=G.pts.filter(a=>a[2]==k),w=p.map(a=>M.tilt(a[0],a[1])),t=w.reduce((s,v)=>s+v,0);if(p.length<2)return q;
   const mu=i=>p.reduce((s,a,j)=>s+a[i]*w[j],0)/t,a=mu(0),b=mu(1),sd=(i,c)=>Math.max(.06,Math.sqrt(p.reduce((s,e,j)=>s+w[j]*(e[i]-c)**2,0)/t));return [a,b,sd(0,a),sd(1,b)]};
  let z='';[3,2,1].forEach(k=>{const o=G.zones[k];if(!o)return;const q=moved(k);if(q!==o)z+=`<ellipse cx="${sx(o[0])}" cy="${sy(o[1])}" rx="${o[2]/(x1-x0)*pw}" ry="${o[3]/(y1-y0)*ph}" fill="none" stroke="${ZC[k]}" stroke-opacity=".35" stroke-dasharray="2 4"/>`;const rx=q[2]/(x1-x0)*pw,ry=q[3]/(y1-y0)*ph;
   z+=`<ellipse cx="${sx(q[0])}" cy="${sy(q[1])}" rx="${rx}" ry="${ry}" fill="${ZC[k]}" fill-opacity=".16" stroke="${ZC[k]}" stroke-opacity=".7" stroke-dasharray="5 4"/><text x="${sx(q[0])}" y="${sy(q[1])-ry+15}" font-size="12" font-weight="700" fill="${ZC[k]}" text-anchor="middle">${ZN[k]}ゾーン</text>`});
  const bg=G.pts.filter(p=>!p[2]).map(p=>`<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="3" fill="#94a3b8" fill-opacity=".35"/>`).join('');
  const top=[3,2,1].map(k=>G.pts.filter(p=>p[2]==k).map(p=>MK[k](sx(p[0]),sy(p[1]),8,ZC[k])).join('')).join('');
  const td=(M?lines3(M,sx(0),sy(1),sx(1)-sx(0),sy(0)-sy(1)):'')+G.today.map(t=>glyph(M,t.um,sx(t.x),sy(t.y),11)+`<circle cx="${sx(t.x)}" cy="${sy(t.y)}" r="11" fill="none" stroke="#f8fafc" stroke-width="2.6"/><text x="${sx(t.x)+11}" y="${sy(t.y)-10}" font-size="12" font-weight="700" fill="#f8fafc" paint-order="stroke" stroke="#0d1628" stroke-width="3">${t.um}</text>`).join('');
  const lg=`<g font-size="11" fill="#cbd5e1" transform="translate(${W-Rm+22} ${Tm+6})"><circle cx="8" cy="8" r="3" fill="#94a3b8" fill-opacity=".5"/><text x="22" y="12">グループ内の全馬(着外含む)</text>${star(8,27,7,ZC[1])}<text x="22" y="31">1着馬(過去実績)</text>${tri(8,45,7,ZC[2])}<text x="22" y="49">2着馬(過去実績)</text>${sq(8,63,7,ZC[3])}<text x="22" y="67">3着馬(過去実績)</text><circle cx="8" cy="82" r="7" fill="none" stroke="#f8fafc" stroke-width="2"/><text x="22" y="86">今日の出走馬</text>${M?lg4(0,104):''}</g>`;
  const svg=`<div style="overflow-x:auto"><svg viewBox="0 0 ${W} ${H}" style="min-width:660px" role="img" aria-label="幾何学マップ"><defs><clipPath id="${id}"><rect x="${Lm}" y="${Tm}" width="${pw}" height="${ph}"/></clipPath></defs><text x="${Lm+pw/2}" y="18" font-size="13.5" font-weight="700" fill="#e8eefc" text-anchor="middle">予想マップ類似グループ(${esc(G.label)})</text><text x="${Lm+pw/2}" y="36" font-size="12" fill="#cbd5e1" text-anchor="middle">白丸 = 今日の出走馬(数字は馬番)</text>${g}<g clip-path="url(#${id})">${z}${bg}${top}${td}</g>${lg}<text x="${Lm+pw/2}" y="${H-10}" font-size="12" fill="#cbd5e1" text-anchor="middle">隊列位置(0=先行寄り ← → 1=後方寄り)</text><text transform="translate(16 ${Tm+ph/2}) rotate(-90)" font-size="12" fill="#cbd5e1" text-anchor="middle">総合スピード評価(低い ← → 高い)</text></svg></div>`;
  const nm=u=>{const h=hs.find(x=>x.um==u);return u+' '+esc(h&&h.name||'')};
  const inz=[1,2,3].map(k=>{const m=G.today.filter(t=>t.zone==k);return `<li><b style="color:${ZC[k]}">${ZN[k]}ゾーンに入る馬</b>: ${m.length?m.map(t=>nm(t.um)).join('、'):'なし'}</li>`}).join('');
  const pat=G.patterns.length?G.patterns.map(p=>`<li>${esc(p.p)}: ${p.n}回 / ${G.n_races}レース中</li>`).join(''):'<li>なし</li>';
  const rl=`<details style="margin-top:6px"><summary>使ったレース(${G.n_races}レース${G.group_n?'・今日と同じグループ '+G.group_n+'レース':''})</summary><div class="scroll"><table><thead><tr><th>日付</th><th>レース</th><th>1着馬</th><th class="r">形の近さ</th><th>グループ</th></tr></thead><tbody>${G.races.map(r=>`<tr><td>${esc(r.date)}</td><td>${esc(r.name)}</td><td>${esc(r.winner)}</td><td class="r">${Math.round(r.sim*100)}%</td><td>${r.same_group?'今日と同じ':'-'}</td></tr>`).join('')}</tbody></table></div></details>`;
  return svg+`<ul class="upd" style="margin:8px 0 0;padding-left:18px">${inz}</ul><div class="upd" style="margin-top:6px">頻出パターン(1着→2着→3着):</div><ul class="upd" style="margin:2px 0 0;padding-left:18px">${pat}</ul>`+(G.nodata&&G.nodata.length?`<div class="upd" style="margin-top:4px">データなし: ${G.nodata.map(nm).join('、')}</div>`:'')+rl};
 const mean=a=>{a=a.filter(v=>v!=null);return a.length?a.reduce((s,v)=>s+v,0)/a.length:null};
 const days=[...new Set(L.map(r=>r.date))];
 const today=new Date(Date.now()+9*3600e3).toISOString().slice(0,10);
 let cur=Math.max(0,L.findIndex(r=>String(r.date)>=today));
 const pgCard=r=>{const g=r.pace_g;if(!g)return '';const p=g.pace_diff,t=g.top3_pos;
  const sg=v=>v==null?'-':(v>0?'+':v<0?'−':'±')+Math.abs(v).toFixed(1)+'秒';
  const parts=[['コースのふだん',p.course,'#94a3b8'],['馬場('+(g.going||'不明')+')',p.going_eff,'#38bdf8'],['クラス・頭数・時期など',p.other,'#34d399'],['出走馬の構成',p.comp_eff,'#fb923c']];
  const mx=Math.max(1,...parts.slice(1).map(x=>Math.abs(x[1]||0)),Math.abs((p.pred||0)-(p.course||0)));
  const bar=(v,c)=>{if(v==null)return '<span class="upd">-</span>';const w=Math.abs(v)/mx*50;return `<div style="position:relative;height:10px;background:var(--panel2);border-radius:5px"><div style="position:absolute;top:0;height:10px;border-radius:5px;background:${c};${v<0?`right:50%;width:${w}%`:`left:50%;width:${w}%`}"></div><div style="position:absolute;left:50%;top:-2px;width:1px;height:14px;background:var(--muted)"></div></div>`};
  const rows=parts.map(([n,v,c],i)=>`<tr><td style="white-space:nowrap">${n}</td><td style="width:48%">${i?bar(v,c):'<span class="upd">基準</span>'}</td><td class="r">${sg(v)}</td></tr>`).join('')+`<tr><td><b>予想</b>(ふだんとの差 ${sg(p.course!=null?p.pred-p.course:null)})</td><td>${bar(p.course!=null?p.pred-p.course:null,'#f472b6')}</td><td class="r"><b>${sg(p.pred)}</b></td></tr>`;
  const gh=(g.going_hist||[]).map(q=>`<tr${q.going==g.going?' style="font-weight:700"':''}><td>${esc(q.going)}</td><td class="r">${q.n}</td><td class="r">${q.top3.toFixed(2)}</td><td class="r">${sg(q.pace)}</td></tr>`).join('');
  const ld=(g.leaders||[]).map(c=>`${c.um}番(逃げ率${Math.round(c.lead*100)}%${c.front!=null?'・最初のコーナー上位'+Math.round(c.front*100)+'%':''}・騎手の逃げ率${Math.round(c.jk*100)}%)`).join(' / ');
  return `<div class="card"><h3>展開予想(コース・馬場・出走馬の構成から): <b style="color:#f472b6">${esc(g.label||'-')}</b> ・ 上位の馬の位置: <b>${esc(g.pos_label||'-')}</b></h3>
   <p style="margin:0 0 8px;line-height:1.7">${esc(g.text||'')}</p>
   <div class="scroll"><table><thead><tr><th>前半3F − 後半3F(マイナス = 前半が速い)</th><th></th><th class="r">秒</th></tr></thead><tbody>${rows}</tbody></table></div>
   <p class="upd" style="margin:4px 0 8px">予想の前半3F ${g.first_3f.pred.toFixed(1)}秒・後半3F ${g.last_3f.pred.toFixed(1)}秒${g.last_3f.going_eff!=null&&Math.abs(g.last_3f.going_eff)>=.1?`(後半3Fは馬場で${sg(g.last_3f.going_eff)})`:''}。上位の馬の4角の位置 ${t.pred.toFixed(2)}(このコースの平均 ${t.course!=null?t.course.toFixed(2):'-'}。0 = 先頭・1 = 最後方)。</p>
   ${ld?`<p class="upd" style="margin:0 0 8px">前に行きそうな馬: ${ld}</p>`:''}
   ${gh?`<details><summary class="upd">この競馬場・${esc(r.course.slice(0,r.course.startsWith('ダ')?3:1))}の馬場ごとの実績(過去5年)</summary><div class="scroll"><table><thead><tr><th>馬場</th><th class="r">レース</th><th class="r">上位の馬の4角の位置</th><th class="r">前半−後半</th></tr></thead><tbody>${gh}</tbody></table></div></details>`:''}
   <p class="upd" style="margin:6px 0 0">先行したい馬の数だけで決めず、コースのふだんのペースに、馬場(同じ出走馬で馬場だけ良に変えたときとの差)と出走馬の構成(逃げたい馬の数と強さ・騎手・枠・まくる馬・距離短縮)の影響を足したもの。2021〜2025年の検証で、前半−後半の誤差は コース平均だけ 1.30秒 → このモデル 1.17秒、重・不良の後半3Fは 馬場なし 1.03秒 → 0.86秒。上位の馬の位置の予想は当たりにくく(誤差の改善は小さい)、目安です。</p></div>`};
 const draw=()=>{const r=L[cur],n=r.n,hs=r.horses,xm=Math.max(18,n);FN=fieldN(hs);
  const sel='<select class="msel" id="msel">'+days.map(d=>`<optgroup label="${d}">`+L.map((x,i)=>x.date==d?`<option value="${i}" ${i==cur?'selected':''}>${esc(x.venue)}${x.race_no?Math.round(x.race_no)+'R':''} ${esc(x.race_name)}${x.grade?' ['+x.grade+']':''}</option>`:'').join('')+'</optgroup>').join('')+'</select>';
  const nreal=r.n_real,anyProxy=nreal<hs.filter(h=>h.n>0).length;
  const head=`<div class="card"><div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">${sel}<span class="upd">${esc(r.date)} ${esc(r.post_time||'')}発走 ・ ${esc(r.course)} ・ 馬場 <b>${esc(r.going||'未発表')}</b>${r.going_note?'('+esc(r.going_note)+')':''} ・ 天気 ${esc(r.weather||'不明')}${r.weather_forecast?'(予報)':''}${r.pace?` ・ テン指数から見た先行力: ${esc(r.pace.label)}(テン指数60以上 ${r.pace.n_fast}頭、上位3頭の平均 ${r.pace.top3})`:''}</span></div>
   <p class="upd" style="margin:8px 0 0">円の中の数字は馬番、円の大きさは能力指数(CSI)。${anyProxy?`<b style="color:#f59e0b">黄色の破線の円は『上がり順位』が代用の値</b>(馬ごとの上がり3Fが取れていない馬。本物は ${nreal}頭 / ${hs.length}頭)。`:'上がり順位は、すべて馬ごとの上がり3Fから作った本物の値です。'}過去5走の平均で、データが無い馬は点が出ず、各図の下に「データなし」と出ます。</p></div>`+pgCard(r);
  const P=(f)=>hs.map(h=>({um:h.um,real:h.real,r:h.csi,...f(h)}));
  const ZV=[{v:3,t:'先行'},{v:7,t:'差し'},{v:11,t:'追込'}],TX=[{x:.2,t:'逃げ'}];
  const mA=P(h=>({x:h.pos,y:h.agari})),mD=P(h=>({x:h.pos4,y:h.agari_adj}));
  const base={x0:0,x1:xm,y0:0,y1:xm,xs:2,ys:2,yrev:true,vl:ZV,tx:TX,dg:[7,11,15]};
  const cA=bub(mA,{...base,xl:'位置取り(順位・過去5走の平均)',yl:'平均上がり順位'});
  const cD=bub(mD,{...base,xl:'4角位置取り',yl:'上がり順位(CSI補正)'});
  const cx=hs.map(h=>h.pos!=null&&h.agari!=null?h.pos-h.agari:null),cy=hs.map(h=>h.pos!=null&&h.agari!=null?(h.pos+h.agari)/2:null);
  const mC=hs.map((h,i)=>({um:h.um,real:h.real,r:h.csi,x:cx[i],y:cy[i]}));
  const cC=bub(mC,{x0:-12,x1:14,y0:1,y1:xm,xs:2,ys:2,yrev:true,hl:[mean(cy)||xm/2],vl:[{v:0,t:''}],tx:[{x:-11.7,t:'先行'},{x:13.7,t:'追込',a:'end'}],xl:'平均位置取り順 − 平均上がり順',yl:'(上がり順+位置取り順)の平均'});
  const mE=P(h=>({x:h.prom,y:h.pos,r:h.csi_min})),mF=P(h=>({x:h.prom,y:h.agari,r:h.csi_min}));
  const ex={x0:0,x1:50,y0:1,y1:xm,xs:10,ys:2,yrev:true,vd:[25]};
  const cE=bub(mE,{...ex,hl:[mean(hs.map(h=>h.pos))||xm/2],xl:'CSI中央値の突出度(25=平均)',yl:'位置取り平均'});
  const cF=bub(mF,{...ex,hl:[mean(hs.map(h=>h.agari))||xm/2],xl:'CSI中央値の突出度(25=平均)',yl:'上がり順位の平均'});
  const mG=P(h=>({x:h.ten,y:h.agi}));
  const cG=bub(mG,{x0:20,x1:85,y0:20,y1:85,xs:10,ys:10,vd:[50],hl:[50],tx:[{x:21,t:'後ろから'},{x:84,t:'前で速い',a:'end'}],xl:'テン指数(前半600mの速さ・過去5走)',yl:'上がり指数(終い600mの速さ・過去5走)'});
  const nd=(f)=>{const m=hs.filter(h=>f(h)==null);return !m.length?'':m.length==hs.length?'<div class="upd" style="margin-top:4px">データなし: 全頭(過去の出走データがありません)</div>':`<div class="upd" style="margin-top:4px">データなし: ${m.map(h=>h.um+' '+esc(h.name||'')).join('、')}</div>`};
  const card=(t,d,s,f)=>`<div class="mc"><div class="mt">${t}</div><div class="md">${d}</div>${s}${f?nd(f):''}</div>`;
  dl=[];el('mapbox').innerHTML=head+ctlCard(r)+'<div class="mgrid">'
   +`<div class="mc" style="grid-column:1/-1"><div class="mt">予想マップ(位置取り × 能力指数・密度と3つのグループ)</div><div class="md">横は前に行く位置、縦は能力。オレンジが濃い所ほど馬が集まっている所で、線は密度の等高線。× は位置取りと能力で3つに分けたグループの中心(A が能力の高いグループ)。点の色は枠の色</div><div id="vmapbox"></div><div id="effbox"></div>${nd(h=>h.pos==null||h.csi==null?null:1)}</div>`
   +`<div class="mc" style="grid-column:1/-1"><div class="mt">幾何学マップ(過去10年の同じレースの好走ゾーン)</div><div class="md">過去10年の同じレース(重賞は同じレース名、それ以外は同じ競馬場・芝ダ・距離・クラスで出走馬の並びの形が近いもの)10レースの馬を、レースごとに 0〜1 にそろえて重ねた図。★▲■ は1〜3着の馬、色の楕円はその着順の馬が集まった所(平均 ± 標準偏差)。白丸が今日の出走馬で、楕円の中にいる馬は過去の好走位置に近い。形の近さはコサイン類似度、グループは DBSCAN で分けたもの。<b>検証の結果(2021〜2026年の約7,000レース): 楕円の中の馬はオッズ通りにしか勝っておらず、描き方を384通り学習で選んでも、オッズや印のモデルを超える予想の力はありませんでした。レースの形を見るための参考の図です</b>。ラップを動かすと、楕円は「その流れで来やすくなる場所の馬」を重く見た形に変わる(元の形は細い点線)</div><div id="geobox"></div></div>`
   +card('A: 位置取り × 上がり順位','右上に近いほど「後ろから速い脚」、左下は「前で粘る馬」。斜めの線は、位置取りと上がりの合計が7・11・15',cA,h=>h.pos==null||h.agari==null?null:1)
   +card('B: 位置取りとCSI','青い棒は前に行く力(高いほど前)、黄色は直近3走のCSIの幅、オレンジの線は中央値',bars(hs,n),h=>h.csi)
   +card('C: 位置取り±上がり順位','左は「前に行って上がりは遅い」(先行型)、右は「後ろから上がりが速い」(追込型)。上ほど両方が良い',cC,h=>h.pos==null||h.agari==null?null:1)
   +card('D: 4角位置 × 上がり順位(CSI補正)','最終コーナーの位置と、能力で補正した上がり順位。CSIが高い馬ほど上がり順位を良い方に補正',cD,h=>h.pos4==null||h.agari_adj==null?null:1)
   +card('E: CSIと位置取りの平均','右上は「前にいて能力も高い」馬。円の大きさは過去3走のCSIの最小(安定感)',cE,h=>h.prom==null||h.pos==null?null:1)
   +card('F: CSIと上がり順の平均','右上は「上がりが速くて能力も高い」馬。円の大きさは過去3走のCSIの最小',cF,h=>h.prom==null||h.agari==null?null:1)
   +card('G: テン指数 × 上がり指数(個別ラップ)','右は前半が速い馬、上は終いが速い馬。右上は「前に行けて終いも速い」。同じコース・同じクラスの平均が50',cG,h=>h.ten==null||h.agi==null?null:1)
   +card('H: 直近1走の個別ラップ(推定)','各馬の直近1走の200mごとのタイムを、ゴールからの距離でそろえて重ねた図。下ほど速い',lines(hs),h=>h.last_laps&&h.last_laps.length>2?1:null)
   +'</div>'
   +`<details class="card" style="margin-top:14px"><summary>数字の作り方</summary><ul class="upd"><li><b>位置取り</b>: 過去5走の最初のコーナー・最終コーナーの位置を平均し、今回の頭数に直した順位(1が先頭)</li><li><b>上がり順位</b>: 過去5走の「その馬の上がり3Fがレースで何番目か」の平均。馬ごとの上がり3Fが取れていない走は、「終いで順位を上げた量」から作った代用の順位</li><li><b>CSI</b>: 走破指数(標準タイムとの差を、その日の馬場の速さで補正)を、50＋8×(1600mあたりの速い秒数) の目盛りにしたもの。Caniさんの指数そのものではなく、このシステムの走破指数です</li><li><b>突出度</b>: 直近3走のCSI中央値が、そのレースの出走馬の中でどれだけ高いか(25が平均、1標準偏差で±8)</li><li><b>D図のCSI補正</b>: 上がり順位から、CSIの偏差×1.2を引いた値(私の定義)</li><li><b>個別ラップ(推定)</b>: レースのハロンラップ(先頭の通過タイム)に、各馬の「先頭からの遅れ」を足して作る。遅れが分かる地点は、スタート(0)、最初のコーナー(通過順の差の記号「,」1〜2馬身・「-」2〜5馬身・「=」5馬身以上・( )並走 を馬身にして、1馬身＝約3.0m÷その地点の速さ で秒にする。記号が無いレースは通過順位から)、ゴール前600m(走破タイム−上がり3F)、ゴール(着差)。地点のあいだは経過時間に比例してつなぐ。勝ち馬の公開ラップ40レースと比べた誤差は、200mあたり平均約0.15秒、テン3Fで約0.18秒</li><li><b>テン指数・上がり指数</b>: 個別ラップのテン3F(推定)と上がり3F(実測)を、同じコース・同じクラスの全馬の平均と比べた指数(50が平均、1標準偏差で±10、速いほど高い)。過去5走の平均</li><li><b>想定ペース</b>: 出走馬のうちテン指数60以上の馬が3頭以上、または上位3頭の平均が63以上なら「ハイ寄り」、60以上が0頭で上位3頭の平均が56未満なら「スロー寄り」(私の定義。精度は未検証)</li></ul></details>`;
  wire(r,hs,xm);
  document.getElementById('msel').onchange=e=>{cur=+e.target.value;draw()}};
 draw();})();
// ---- 履歴
(function(){const H=D.history,PS=40;let page=0;
 const months=[...new Set(H.map(h=>String(h.date).slice(0,7)))],types=[...new Set(H.map(h=>h.type))];
 el('filters').innerHTML=`<label>月 <select id="fm"><option value="">すべて</option>${months.map(m=>`<option>${m}</option>`).join('')}</select></label><label>券種 <select id="ft"><option value="">すべて</option>${types.map(m=>`<option>${m}</option>`).join('')}</select></label><label>種類 <select id="fk"><option value="">すべて</option><option value="buy">買った</option><option value="all">見送り分の記録</option></select></label><label>結果 <select id="fs"><option value="">すべて</option><option value="hit">的中</option><option value="miss">外れ</option><option value="pending">結果待ち</option></select></label><label>検索 <input id="fq" placeholder="レース名・馬番"></label><span id="fc"></span>`;
 const rows=()=>{const m=el('fm').value,t=el('ft').value,s=el('fs').value,k=el('fk').value,q=el('fq').value.trim();
  return H.filter(h=>(!m||String(h.date).startsWith(m))&&(!t||h.type==t)&&(!k||h.track==k)&&(!q||(h.race+' '+h.combo).includes(q))&&(!s||(s=='pending'?h.status=='pending':s=='hit'?(h.status=='settled'&&h.payout>0):(h.status=='settled'&&!(h.payout>0)))))};
 function draw(){const R=rows(),n=Math.max(1,Math.ceil(R.length/PS));if(page>=n)page=n-1;const cur=R.slice(page*PS,(page+1)*PS);
  const st=R.filter(h=>h.status=='settled'),inv=st.reduce((a,h)=>a+h.stake,0),ret=st.reduce((a,h)=>a+(h.payout||0),0);
  el('fc').textContent=R.length+'件 / 精算済みの合計: 投資 '+yen(inv)+' 回収 '+yen(ret)+(inv?' 回収率 '+(ret/inv*100).toFixed(1)+'%':'');
  el('histtbl').innerHTML=R.length?'<table><thead><tr><th>日付</th><th>レース</th><th>券種・組</th><th class="r">金額</th><th class="r">オッズ</th><th class="r">払戻</th><th class="r">損益</th><th class="w">理由</th></tr></thead><tbody>'+cur.map(h=>`<tr><td>${esc(h.date)}</td><td>${esc(h.race)}</td><td>${h.track=='all'?'<span class="badge v">記録用</span> ':''}${h.type} ${esc(h.combo)}</td><td class="r">${yen(h.stake)}</td><td class="r">${h.odds==null?'-':h.odds}</td><td class="r">${h.status=='pending'?'結果待ち':yen(h.payout)}</td><td class="r ${cls(h.profit)}">${h.status=='pending'?'-':sgn(h.profit)}</td><td class="w"><details style="margin:0"><summary>理由を見る</summary><div class="why">${fmtWhy(h.reason)}</div></details></td></tr>`).join('')+'</tbody></table>':'<div class="empty">条件に合う買い目がありません。</div>';
  el('pager').innerHTML=`<button class="pg" id="pp" ${page==0?'disabled':''}>前へ</button><span>${page+1} / ${n}</span><button class="pg" id="pn" ${page>=n-1?'disabled':''}>次へ</button>`;
  el('pp').onclick=()=>{page--;draw()};el('pn').onclick=()=>{page++;draw()};}
 ['fm','ft','fs','fk'].forEach(i=>el(i).onchange=()=>{page=0;draw()});el('fq').oninput=()=>{page=0;draw()};draw();})();
// ---- 重賞の検証
(function(){const G=D.graded;if(!G||!G.axes){el('gradedev').innerHTML='<div class="empty">まだ検証していません。毎週の retrain(または Actions の task に gradedeval)で作られます。</div>';return}
 const MS=['market','stacking_ridge','lightgbm','mapmodel'],ALL=G.models,LB=G.labels;
 const COL={market:'#cbd5e1',stacking_ridge:'#38bdf8',lightgbm:'#fb923c',mapmodel:'#34d399'};
 const MET={hit:{t:'◎の勝率',u:'%',d:'高いほど良い'},top3:{t:'◎の3着内率',u:'%',d:'高いほど良い'},tan:{t:'◎の単勝回収率',u:'%',d:'100%で元が取れる。点が少ないとぶれが大きい'},nll:{t:'対数損失',u:'',d:'勝ち馬に付けた確率の −log の平均。小さいほど良い'}};
 let ax='grade',mt='hit';
 const mark=(m,x,y,r)=>m=='market'?`<rect x="${x-r}" y="${y-r}" width="${2*r}" height="${2*r}" transform="rotate(45 ${x} ${y})" fill="#0d1628" stroke="${COL[m]}" stroke-width="2"/>`:`<circle cx="${x}" cy="${y}" r="${r}" fill="${COL[m]}" stroke="#0d1628" stroke-width="2"/>`;
 const legend=()=>MS.map(m=>`<span><svg width="14" height="14" viewBox="0 0 14 14">${mark(m,7,7,m=='market'?4:5)}</svg>${esc(LB[m])}</span>`).join('');
 const fmt=(v)=>v==null?'データなし':(mt=='nll'?v.toFixed(3):v.toFixed(1)+'%');
 function chart(rows){const cw=(document.getElementById('gradedev')||{}).clientWidth||720,W=Math.max(330,Math.min(720,cw-40)),nw=W<520,lw=nw?92:170,rw=nw?40:60,Tm=26,rh=30,H=Tm+rows.length*rh+30,x0=lw,x1=W-rw;
  const vs=rows.flatMap(r=>MS.map(m=>r.m[m]&&r.m[m][mt]).filter(v=>v!=null));if(mt=='tan')vs.push(100);
  let lo=Math.min(...vs),hi=Math.max(...vs);const pad=(hi-lo)*.08||1;lo-=pad;hi+=pad;if(mt!='nll')lo=Math.max(0,lo);
  const st=mt=='nll'?.1:(hi-lo>120?50:hi-lo>40?10:5);lo=Math.floor(lo/st)*st;hi=Math.ceil(hi/st)*st;
  const sx=v=>x0+(v-lo)/(hi-lo)*(x1-x0);let g='';
  for(let v=lo;v<=hi+1e-9;v+=st)g+=`<line x1="${sx(v)}" x2="${sx(v)}" y1="${Tm-6}" y2="${H-24}" stroke="rgba(148,163,184,.14)"/><text x="${sx(v)}" y="${H-8}" font-size="11" fill="#8a9bbd" text-anchor="middle">${mt=='nll'?v.toFixed(1):Math.round(v)+'%'}</text>`;
  if(mt=='tan')g+=`<line x1="${sx(100)}" x2="${sx(100)}" y1="${Tm-6}" y2="${H-24}" stroke="#8a9bbd" stroke-dasharray="4 3"/><text x="${sx(100)+4}" y="${Tm-10}" font-size="10.5" fill="#8a9bbd">100%(元が取れる)</text>`;
  g+=`<text x="${x1}" y="${Tm-10}" font-size="10.5" fill="#8a9bbd" text-anchor="end">${mt=='nll'?'← 良い':'良い →'}</text>`;
  rows.forEach((r,i)=>{const y=Tm+i*rh+rh/2,few=r.n<30;
   g+=`<g data-i="${i}"><rect x="0" y="${y-rh/2}" width="${W}" height="${rh}" fill="${i%2?'rgba(255,255,255,.025)':'transparent'}"/>`
    +`<text x="${lw-10}" y="${y+4}" font-size="12.5" fill="${few?'#8a9bbd':'#e8eefc'}" text-anchor="end">${esc(nw?String(r.seg).replace(/\(.*?\)/g,''):r.seg)}</text>`
    +`<text x="${W-6}" y="${y+4}" font-size="11" fill="#8a9bbd" text-anchor="end">${r.n}R</text>`;
   const ps=MS.map(m=>r.m[m]&&r.m[m][mt]!=null?{m,v:r.m[m][mt]}:null).filter(Boolean);
   if(ps.length>1){const xs=ps.map(p=>sx(p.v));g+=`<line x1="${Math.min(...xs)}" x2="${Math.max(...xs)}" y1="${y}" y2="${y}" stroke="rgba(148,163,184,.3)" stroke-width="2"/>`}
   ps.slice().reverse().forEach(p=>g+=`<g opacity="${few?.55:1}">${mark(p.m,sx(p.v),y,p.m=='market'?5:6)}</g>`);
   g+='</g>'});
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(MET[mt].t)}の比較">${g}</svg>`}
 function table(rows){return '<div class="scroll"><table><thead><tr><th>区分</th><th class="r">レース</th>'+ALL.map(m=>`<th class="r">${esc(LB[m])}</th>`).join('')+'</tr></thead><tbody>'
  +rows.map(r=>`<tr><td>${esc(r.seg)}${r.n<30?' <span class="badge">少ない</span>':''}</td><td class="r">${r.n}</td>`+ALL.map(m=>`<td class="r">${fmt(r.m[m]?r.m[m][mt]:null)}</td>`).join('')+'</tr>').join('')+'</tbody></table></div>'}
 function draw(){const rows=G.axes[ax]||[];
  const axb=G.axes_order.map(a=>`<button data-ax="${a.key}" class="${a.key==ax?'on':''}">${esc(a.label)}</button>`).join('');
  const mtb=Object.keys(MET).map(k=>`<button data-mt="${k}" class="${k==mt?'on':''}">${MET[k].t}</button>`).join('');
  let h=`<div class="card"><p style="margin:0 0 10px">${G.years[0]}〜${G.years[G.years.length-1]}年の重賞 <b>${G.n_races}レース</b>。各年は、その前の年までのデータだけで学習した印のモデル(オッズを使わない)で予想し、市場(単勝オッズ。◎ = 1番人気)と比べています。単勝回収率は確定オッズから計算。更新 ${esc(G.updated)}</p>`
   +`<div class="gvc"><span class="upd">区分</span><div class="seg" id="gvax">${axb}</div></div><div class="gvc"><span class="upd">指標</span><div class="seg" id="gvmt">${mtb}</div><span class="upd">${esc(MET[mt].d)}</span></div>`
   +`<div class="gvleg">${legend()}<span style="opacity:.7">薄い行 = 30レース未満で、ぶれが大きい</span></div><div class="gvbox" id="gvbox">${chart(rows)}<div class="gvtip" id="gvtip"></div></div>`
   +`<details style="margin-top:8px"><summary>表で見る(能力指数も含む)</summary>${table(rows)}</details></div>`;
  const E=G.experiment;
  if(E)h+=`<div class="card"><h3>改良案の検証(${esc(E.years)}年の重賞 ${E.n_races}レース・${esc(E.date)})</h3><p class="upd" style="margin:0 0 8px">${esc(E.note)}</p><div class="scroll"><table><thead><tr><th>モデル</th><th class="r">対数損失</th><th class="r">今のものとの差</th><th class="r">◎の勝率</th><th class="r">◎の3着内</th></tr></thead><tbody>`
   +E.rows.map(r=>`<tr><td>${esc(r.name)}</td><td class="r">${r.nll.toFixed(3)}</td><td class="r ${r.d_nll==null?'':(r.d_nll-r.ci>0?'neg':(r.d_nll+r.ci<0?'pos':''))}">${r.d_nll==null?'-':(r.d_nll>0?'+':'')+r.d_nll.toFixed(3)+' ±'+r.ci.toFixed(3)}</td><td class="r">${r.hit}%</td><td class="r">${r.top3}%</td></tr>`).join('')
   +`</tbody></table></div><p style="margin:8px 0 0"><b>結論:</b> ${esc(E.verdict)}</p></div>`;
  el('gradedev').innerHTML=h;
  document.querySelectorAll('#gvax button').forEach(b=>b.onclick=()=>{ax=b.dataset.ax;draw()});
  document.querySelectorAll('#gvmt button').forEach(b=>b.onclick=()=>{mt=b.dataset.mt;draw()});
  const box=document.getElementById('gvbox'),tip=document.getElementById('gvtip');
  box.querySelectorAll('g[data-i]').forEach(gr=>{gr.onmousemove=e=>{const r=rows[+gr.dataset.i],bb=box.getBoundingClientRect();
    tip.innerHTML=`<b>${esc(r.seg)}</b> ${r.n}レース<br>`+ALL.map(m=>`${esc(LB[m])}: <b>${fmt(r.m[m]?r.m[m][mt]:null)}</b>`).join('<br>');
    tip.style.display='block';let x=e.clientX-bb.left+14;if(x+tip.offsetWidth>bb.width)x=e.clientX-bb.left-tip.offsetWidth-14;tip.style.left=Math.max(0,x)+'px';tip.style.top=(e.clientY-bb.top+12)+'px'};
   gr.onmouseleave=()=>{tip.style.display='none'}})}
 draw();let rz=0;window.addEventListener('resize',()=>{clearTimeout(rz);rz=setTimeout(draw,200)});})();
// ---- ウォークフォワード
(function(){const w=D.walk;if(!w){el('walkbox').innerHTML='<div class="empty">まだ検証していません。Actionsで task に walkforward を入れて実行すると(毎週の retrain でも自動)、検証結果と選ばれた設定がここに出ます。</div>';return}
 const ys=w.val_years,c=w.chosen,h=w.holdout;
 let html=`<div class="card"><p style="margin:0 0 8px">${esc(w.model)}を、各年について「それ以前の年だけで学習」し、その年で単勝を試したときの回収率です(100円均等買い)。検証: ${ys.join('・')}年 / 本番テスト: ${w.holdout_year}年(設定の選択には一切使いません)。更新 ${esc(w.updated)}</p>`;
 html+=c?`<div class="stats"><div class="stat"><small>選ばれた設定</small><b style="font-size:22px">市場ブレンド ${c.mix} ・ EV≥${c.ev_th} ・ オッズ≤${c.odds_cap}</b></div><div class="stat"><small>検証の合計(回収率 ± 誤差)</small><b>${c.roi==null?'-':c.roi+'%'}<em>${c.se==null?'':'± '+c.se}(${c.n}点)</em></b></div>${h?`<div class="stat"><small>本番テスト ${h.year}年</small><b class="${h.roi>=100?'pos':'neg'}">${h.roi==null?'-':h.roi+'%'}<em>${h.n}点${h.se!=null?' ± '+h.se:''}</em></b></div>`:''}</div>`:'<div class="empty">購入数の条件を満たす設定がなく、設定は変更していません。</div>';
 if(w.top.length)html+='<div class="scroll"><table><thead><tr><th>ブレンド</th><th>EV基準</th><th>オッズ上限</th><th class="r">購入点数</th><th class="r">回収率</th><th class="r">誤差</th>'+ys.map(y=>`<th class="r">${y}年</th>`).join('')+'</tr></thead><tbody>'+w.top.map(r=>`<tr><td>${r.mix}</td><td>${r.ev_th}</td><td>${r.odds_cap}</td><td class="r">${r.n}</td><td class="r ${r.roi>=100?'pos':'neg'}">${r.roi}%</td><td class="r">±${r.se}</td>${ys.map(y=>`<td class="r">${r.years[y]==null?'-':r.years[y]+'%'}</td>`).join('')}</tr>`).join('')+'</tbody></table></div>';
 if(w.logloss&&Object.keys(w.logloss).length)html+='<p class="upd" style="margin:10px 0 0">勝ち馬の対数損失(市場→モデル): '+Object.entries(w.logloss).map(([y,v])=>`${y}年 ${v.market.toFixed(4)}→${v.model.toFixed(4)}`).join('、')+'(モデルが小さいほど市場より正確)</p>';
 html+=`<p class="upd" style="margin:10px 0 0">参考: 全頭を均等に買うと${ys.map(y=>y+'年 '+w.all_horses_roi[y]+'%').join('、')}。誤差(標準誤差)が回収率の差より大きいときは、その差は運の範囲です。購入点数が少ないほど、回収率は信用できません。</p></div>`;
 el('walkbox').innerHTML=html;})();
// ---- オッズ分析
(function(){const o=D.odds_calib;if(!o){el('oddsan').innerHTML='<div class="empty">まだ記録がありません。</div>';return}
 el('oddsan').innerHTML=`<div class="card"><p style="margin:0 0 8px">開催日は30分おき(発走20分前からは1分おき)に各馬券のオッズを記録し、人気の動きを最終オッズの予想に反映しています。記録した日数: <b>${o.days}日</b>${o.last?'(最新 '+esc(o.last)+')':''} / 変動の勢いの係数: <b>${o.beta}</b></p>`+(o.rows.length?`<div class="scroll"><table><thead><tr><th>馬券</th><th>オッズ帯</th><th class="r">的中馬券の件数</th><th class="r">確定/締切前</th><th>使用</th></tr></thead><tbody>`+o.rows.map(r=>`<tr><td>${esc(r.group)}</td><td>${esc(r.bucket)}</td><td class="r">${r.n}</td><td class="r ${r.ratio<1?'neg':'pos'}">${r.ratio}</td><td>${r.used?'使用中':'件数が少なく未使用('+o.min_n+'件から)'}</td></tr>`).join('')+`</tbody></table></div><p class="upd" style="margin:8px 0 0">「確定/締切前」が1より小さいと、当たった馬券の払い戻しが、締切前に見えていたオッズより少なかったことを表します。</p>`:'<div class="empty">的中馬券でのオッズのズレは、レースの結果が出るたびに学習され、ここに表示されます。</div>')+'</div>';})();
// ---- モデル
(function(){const G=D.gperf||[];
 let h='<div class="card"><p class="gleg">レースの信頼度は0〜100点を5段階にしたもの(S 80点〜 / A 60点〜 / B 40点〜 / C 20点〜 / D 19点以下)。的中の見込み・期待値の余裕・展開の確かさ・能力指数の抜け・データの充足で採点し、買うのはSとAだけ(Sは金額を大きく)。下の表は、結果が出たレースの実際の成績です。件数が少ないうちは参考程度に。</p>';
 h+=G.length?'<div class="scroll"><table><thead><tr><th>信頼度</th><th>対象</th><th class="r">レース</th><th class="r">点数</th><th class="r">的中率</th><th class="r">回収率</th></tr></thead><tbody>'+G.map(r=>`<tr><td><span class="badge g${r.grade}">${r.grade}</span></td><td>${esc(r.kind)}</td><td class="r">${r.races}</td><td class="r">${r.bets}</td><td class="r">${r.hit}%</td><td class="r ${r.roi>=100?'pos':'neg'}">${r.roi==null?'-':r.roi+'%'}</td></tr>`).join('')+'</tbody></table></div>':'<div class="empty">信頼度つきで結果が出たレースが、まだありません。</div>';
 el('gradebox').innerHTML=h+'</div>';})();
(function(){const w=D.winm;if(!w){el('winbox').innerHTML='<div class="empty">勝率モデルはまだ学習されていません(Actions の retrain を実行すると作られます)。</div>';return}
 const g=w.win_nll_gain,g3=w.top3_ll_gain,f=x=>x.toFixed(4);
 el('winbox').innerHTML=(String(w.model).includes('代用')?'<div class="note">この成績は代用モデルによる動作確認用です。</div>':'')+`<div class="card"><div class="stats"><div class="stat"><small>勝ち馬の対数損失 市場→モデル</small><b>${f(w.win_nll_market)} → ${f(w.win_nll_model)}<em class="${g>0?'pos':'neg'}">${g>0?'市場より正確 ':'市場に及ばない '}${g>0?'+':''}${f(g)}</em></b></div><div class="stat"><small>3着内の対数損失 市場→モデル</small><b>${f(w.top3_ll_market)} → ${f(w.top3_ll_model)}<em class="${g3>0?'pos':'neg'}">${g3>0?'+':''}${f(g3)}</em></b></div><div class="stat"><small>1番手の的中率 市場→モデル</small><b>${(w.win_hit_market*100).toFixed(1)}% → ${(w.win_hit_model*100).toFixed(1)}%</b></div></div><p class="upd" style="margin:8px 0 0">${esc(w.model)} / 学習 ${w.rows.toLocaleString()}行 / 評価期間 ${esc(w.cal_from)}〜${esc(w.cal_to)}(${w.cal_races}レース、学習に使っていない期間) / 市場補正の強さ ${w.a_win.toFixed(1)}(0=市場そのまま)/ 更新 ${esc(w.trained_at)}。対数損失の差が小さい(0.00x)のは普通で、市場はすでにかなり正確です。</p></div>`;})();
(function(){const m=D.model;if(!m){el('modelbox').innerHTML='<div class="empty">モデルの成績はまだありません。</div>';return}
 const cols=Object.keys(m.rows[0]).filter(x=>x!='model');const nm={score:'総合',win:'単勝',place:'複勝',umaren:'馬連',wide:'ワイド',sanrenpuku:'三連複',rmse:'RMSE',roi_win:'単勝回収%',roi_place:'複勝回収%'};
 const pc=new Set(['win','place','umaren','wide','sanrenpuku']);
 el('modelbox').innerHTML=(m.standin?'<div class="note">この成績は、本物のXGBoost・LightGBM・CatBoostではなく代用モデルによる動作確認用です。</div>':'')+`<div class="card"><p style="margin:0 0 8px">総合スコア最良: <b>${esc(m.best)}</b>(的中率はテスト期間のレース単位)</p><div class="scroll"><table><thead><tr><th>モデル</th>${cols.map(c=>`<th class="r">${nm[c]||c}</th>`).join('')}</tr></thead><tbody>`+m.rows.map(r=>`<tr><td>${esc(r.model)}</td>${cols.map(c=>`<td class="r">${r[c]==null?'-':(pc.has(c)?(r[c]*100).toFixed(1)+'%':r[c])}</td>`).join('')}</tr>`).join('')+'</tbody></table></div></div>';})();
</script>
'''


LIVE = r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LIVE | 競馬AI DATA LAB</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700;900&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#050912;--panel:#0c1527;--panel2:#101c34;--line:#1b2a47;--line2:#26395f;--fg:#eef3ff;--fg2:#c3cde6;--muted:#8a9bbd;--cy:#22d3ee;--cy2:#38bdf8;--vi:#8b5cf6;--vi2:#a78bfa;--pos:#34d399;--neg:#fb7185;--gold:#fbbf24;--red:#ef4444;
--head:"Rajdhani","Noto Sans JP",system-ui,sans-serif;--body:"Noto Sans JP","Hiragino Sans","Yu Gothic",system-ui,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);overflow:hidden;color:var(--fg);font-family:var(--body)}
#stage{position:absolute;left:0;top:0;width:1920px;height:1080px;transform-origin:0 0;display:grid;grid-template-columns:330px 1fr 590px;grid-template-rows:76px 1fr 168px;gap:18px;padding:22px 26px;
 background:radial-gradient(1100px 600px at 90% -10%,rgba(139,92,246,.20),transparent 60%),radial-gradient(900px 600px at -5% 110%,rgba(34,211,238,.13),transparent 60%),var(--bg)}
#stage:after{content:"";position:absolute;inset:0;pointer-events:none;background:repeating-linear-gradient(0deg,rgba(255,255,255,.012) 0 1px,transparent 1px 3px)}
.pnl{background:linear-gradient(180deg,rgba(16,28,52,.92),rgba(12,21,39,.92));border:1px solid var(--line);border-radius:18px;box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 18px 40px -24px rgba(0,0,0,.8);min-width:0;min-height:0;overflow:hidden;position:relative}
.pnl:before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:linear-gradient(90deg,var(--cy),transparent 70%)}
.ttl{font-family:var(--head);font-size:15px;font-weight:700;letter-spacing:.24em;color:var(--cy)}
/* top */
.top{grid-column:1/-1;display:flex;align-items:center;gap:22px;padding:0 6px}
.logo{display:flex;align-items:center;gap:14px;font-family:var(--head);font-weight:700;font-size:30px;letter-spacing:.08em}
.logo i{display:inline-grid;place-items:center;width:46px;height:46px;border-radius:12px;background:linear-gradient(135deg,var(--cy),var(--vi));color:#04101c;font-style:normal;font-size:22px;box-shadow:0 0 26px rgba(34,211,238,.5)}
.live{display:inline-flex;align-items:center;gap:9px;background:var(--red);color:#fff;font-family:var(--head);font-weight:700;font-size:20px;letter-spacing:.18em;padding:4px 14px 4px 12px;border-radius:8px;box-shadow:0 0 22px rgba(239,68,68,.55)}
.live b{width:11px;height:11px;border-radius:50%;background:#fff;animation:bl 1.2s infinite}
@keyframes bl{50%{opacity:.15}}
.top .day{font-size:22px;font-weight:700;color:var(--fg2)}
.top .sp{flex:1}
.top .upd{font-size:15px;color:var(--muted);text-align:right;line-height:1.4}
.clock{font-family:var(--head);font-size:46px;font-weight:700;letter-spacing:.04em;font-variant-numeric:tabular-nums;line-height:1}
/* schedule */
.sched{padding:18px 16px 12px;display:flex;flex-direction:column}
.sched .ttl{margin:0 4px 10px}
.srow{display:grid;grid-template-columns:62px 1fr auto;align-items:center;gap:10px;padding:8px 10px;border-radius:12px;font-size:17px;border:1px solid transparent}
.srow+.srow{margin-top:3px}
.srow .t{font-family:var(--head);font-size:20px;font-weight:600;color:var(--muted);font-variant-numeric:tabular-nums}
.srow .n{min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.srow .n b{font-family:var(--head);font-size:21px;margin-right:6px}
.srow .n small{color:var(--muted);font-size:14px}
.srow .s{font-size:15px;font-weight:700;white-space:nowrap}
.srow.done{opacity:.55}
.srow.on{border-color:rgba(34,211,238,.7);background:linear-gradient(90deg,rgba(34,211,238,.16),rgba(34,211,238,.03));opacity:1;box-shadow:0 0 22px rgba(34,211,238,.15)}
.srow.on .t{color:var(--cy)}
/* focus */
.focus{padding:20px 26px;display:flex;flex-direction:column;gap:12px}
.fh{display:flex;align-items:flex-start;justify-content:space-between;gap:20px}
.tag{display:inline-block;font-family:var(--head);font-size:17px;font-weight:700;letter-spacing:.2em;padding:3px 12px;border-radius:7px;background:rgba(34,211,238,.14);color:var(--cy);border:1px solid rgba(34,211,238,.5)}
.tag.run{background:var(--red);color:#fff;border-color:var(--red)}.tag.fin{background:rgba(251,191,36,.15);color:var(--gold);border-color:rgba(251,191,36,.6)}
.rname{display:flex;align-items:baseline;gap:16px;margin-top:8px;flex-wrap:wrap}
.rname .vr{font-family:var(--head);font-size:68px;font-weight:700;line-height:1}
.rname .nm{font-size:36px;font-weight:900;letter-spacing:.02em}
.gb{display:inline-block;font-family:var(--head);font-size:22px;font-weight:700;padding:0 12px;border-radius:8px;color:#fff;vertical-align:6px}
.gb.G1{background:#b45309}.gb.G2{background:#475569}.gb.G3{background:#7c4a2d}.gb.Gx{background:#334155}
.rmeta{font-size:19px;color:var(--fg2);margin-top:8px}
.rmeta span+span:before{content:"・";color:var(--muted);margin:0 6px}
.cd{text-align:right;flex:none}
.cd small{display:block;font-size:16px;color:var(--muted);letter-spacing:.1em}
.cd b{display:block;font-family:var(--head);font-size:84px;line-height:1;font-weight:700;font-variant-numeric:tabular-nums;background:linear-gradient(180deg,#fff,#a5f3fc);-webkit-background-clip:text;background-clip:text;color:transparent}
.cd b.hot{background:linear-gradient(180deg,#fff,#fca5a5);-webkit-background-clip:text;background-clip:text}
.cd em{font-style:normal;font-size:17px;color:var(--fg2)}
table{border-collapse:separate;border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
.mt th{font-size:14px;font-weight:500;color:var(--muted);text-align:left;padding:0 10px 8px;letter-spacing:.06em;border-bottom:1px solid var(--line2)}
.mt td{padding:7px 8px;border-bottom:1px solid var(--line);font-size:20px;vertical-align:middle;white-space:nowrap}
.mt tr:last-child td{border-bottom:0}
.mt .r{text-align:right}
.mk{font-size:32px;font-weight:900;line-height:1;width:50px;text-align:center}
.um{display:inline-grid;place-items:center;width:40px;height:40px;border-radius:10px;flex:none;font-family:var(--head);font-size:24px;font-weight:700}
.hn{font-size:25px;font-weight:900;white-space:nowrap;max-width:310px;overflow:hidden;text-overflow:ellipsis}
.hn small{font-size:15px;color:var(--muted);font-weight:500;margin-left:12px}
.bar{display:flex;align-items:center;gap:12px}
.bar b{font-family:var(--head);font-size:30px;width:80px;text-align:right}
.bar i{display:block;height:12px;border-radius:9px;background:linear-gradient(90deg,var(--vi),var(--cy));box-shadow:0 0 14px rgba(34,211,238,.35)}
.num{font-family:var(--head);font-size:26px;font-weight:600}
.dim{color:var(--muted);font-size:15px}
.fin{font-family:var(--head);font-size:28px;font-weight:700}
.top1 td{background:linear-gradient(90deg,rgba(251,191,36,.10),transparent 60%)}
.bets{display:flex;flex-wrap:wrap;gap:8px 10px;margin-top:auto;padding-top:14px;border-top:1px solid var(--line)}
.bets .bl{font-size:15px;color:var(--muted);width:100%;letter-spacing:.06em}
.bt{display:inline-flex;align-items:baseline;gap:8px;padding:6px 12px;border-radius:10px;background:rgba(255,255,255,.04);border:1px solid var(--line2);font-size:18px}
.bt b{font-size:15px;color:var(--cy);font-weight:700}
.bt.hit{border-color:rgba(52,211,153,.8);background:rgba(52,211,153,.12)}
.bt.hit em{font-style:normal;color:var(--pos);font-weight:700}
.firm{font-size:17px;color:var(--fg2)}
/* side */
.side{display:flex;flex-direction:column;padding:18px 22px 20px}
.ptabs{display:flex;gap:6px;margin-bottom:14px}
.ptabs span{flex:1;text-align:center;font-size:15px;font-weight:700;color:var(--muted);padding:7px 4px 9px;border-radius:10px;background:rgba(255,255,255,.03);position:relative;overflow:hidden;white-space:nowrap}
.ptabs span.on{color:#04101c;background:linear-gradient(135deg,var(--cy),var(--cy2))}
.ptabs span.on:after{content:"";position:absolute;left:0;bottom:0;height:3px;background:rgba(4,16,28,.55);animation:pg var(--rot) linear forwards}
@keyframes pg{from{width:0}to{width:100%}}
.pbody{flex:1;min-height:0;display:flex;flex-direction:column;gap:12px;animation:fd .5s ease}
@keyframes fd{from{opacity:0;transform:translateY(8px)}}
.ph{font-size:26px;font-weight:900}
.ph small{display:block;font-size:15px;color:var(--muted);font-weight:500;margin-top:2px}
.ptxt{font-size:17px;line-height:1.7;color:var(--fg2);display:-webkit-box;-webkit-box-orient:vertical;overflow:hidden}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;background:rgba(255,255,255,.05);border:1px solid var(--line2);font-size:16px;margin:0 6px 6px 0}
.kv{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.kv>div{background:rgba(255,255,255,.035);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
.kv small{display:block;font-size:14px;color:var(--muted)}
.kv b{font-family:var(--head);font-size:30px;font-weight:700}
.st td{font-size:18px;padding:7px 8px;border-bottom:1px solid var(--line)}
.st th{font-size:13.5px;color:var(--muted);font-weight:500;text-align:left;padding:0 8px 6px;border-bottom:1px solid var(--line2)}
.st .r{text-align:right}
.st tr:last-child td{border-bottom:0}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.emp{color:var(--muted);font-size:18px;padding:18px;border:1px dashed var(--line2);border-radius:14px;line-height:1.7}
svg text{font-family:var(--body)}
/* strip */
.strip{grid-column:1/-1;display:grid;grid-template-columns:520px 1fr;gap:18px}
.sum{padding:16px 22px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.sum .row{display:flex;gap:26px;align-items:baseline}
.sum .row div small{display:block;font-size:14px;color:var(--muted)}
.sum .row div b{font-family:var(--head);font-size:34px;font-weight:700}
.res{padding:16px 20px;display:flex;flex-direction:column;gap:10px}
.rcs{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;flex:1;min-height:0}
.rc{background:rgba(255,255,255,.035);border:1px solid var(--line);border-radius:12px;padding:9px 14px;min-width:0}
.rc .h{font-size:16px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rc .h b{font-family:var(--head);font-size:20px;margin-right:6px}
.rc .o{display:flex;gap:8px;margin-top:6px;align-items:center}
.rc .o span{display:inline-flex;align-items:center;gap:4px;font-family:var(--head);font-size:20px;font-weight:700}
.rc .o span small{font-size:12px;color:var(--muted);font-family:var(--body);font-weight:500}
.rc .p{font-size:15px;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style></head><body>
<div id="stage">
 <header class="top"><div class="logo"><i>AI</i>KEIBA AI LIVE</div><span class="live"><b></b>LIVE</span><span class="day" id="day"></span><span class="sp"></span><div class="upd" id="upd"></div><div class="clock" id="clock">--:--:--</div></header>
 <aside class="pnl sched"><div class="ttl">RACE SCHEDULE</div><div id="sched"></div></aside>
 <main class="pnl focus" id="focus"></main>
 <section class="pnl side"><div class="ptabs" id="ptabs"></div><div class="pbody" id="pbody"></div></section>
 <footer class="strip"><div class="pnl sum" id="sum"></div><div class="pnl res"><div class="ttl">LATEST RESULTS</div><div class="rcs" id="rcs"></div></div></footer>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
let D=JSON.parse(document.getElementById('data').textContent);
const Q=new URLSearchParams(location.search),OFF=Q.get('now')?Date.parse(Q.get('now')+'+09:00')-Date.now():0,NOW=()=>Date.now()+OFF,ROT=Math.max(5,+(Q.get('rotate')||12))*1000;
document.documentElement.style.setProperty('--rot',ROT/1000+'s');
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const MC={'◎':'#fbbf24','○':'#22d3ee','▲':'#a78bfa','△':'#cbd5e1','☆':'#34d399','×':'#fb7185'},MO=['◎','○','▲','△','☆','×'];
const COL=['#e5e7eb','#475569','#ef4444','#3b82f6','#facc15','#22c55e','#f97316','#f472b6'],wk=(u,n)=>n<=8?u:n<=16?(u<=16-n?u:16-n+Math.ceil((u-16+n)/2)):n==17?Math.min(8,Math.ceil(u/2)):u<=12?Math.ceil(u/2):u<=15?7:8,
 fieldN=hs=>Math.max(hs.length,...hs.map(h=>h.um)),cl=u=>COL[wk(u,FN)-1],tc=u=>[1,5].includes(wk(u,FN))?'#0f172a':'#fff';
let FN=16;                                   // 描いているレースの頭数
const chip=(u,s)=>`<span class="um" style="background:${cl(u)};color:${tc(u)}${s?';width:'+s+'px;height:'+s+'px;font-size:'+(s*.55)+'px;border-radius:'+(s*.24)+'px':''}">${u}</span>`;
const mk=m=>m?`<span style="color:${MC[m]}">${m}</span>`:'';
const RN=r=>esc(r.venue)+(r.race_no?Math.round(r.race_no)+'R':'');
const GL=g=>({GI:'G1',GII:'G2',GIII:'G3',G1:'G1',G2:'G2',G3:'G3'}[g]||(g?'Gx':''));
const nowJ=()=>new Date(NOW()+9*3600e3),today=()=>nowJ().toISOString().slice(0,10);
const pms=r=>Date.parse(r.date+'T'+(r.post_time||'00:00')+':00+09:00');
const yen=v=>(v<0?'-':'')+'¥'+Math.abs(Math.round(v)).toLocaleString('ja-JP');
const pw=(r,x)=>{const k=r.blend_main;return x.pb&&k&&x.pb[k]!=null?x.pb[k]:x.pw};
let manual=null,manualAt=0,panel=0,panelAt=Date.now(),lastKey='';
function races(){return (D.marks||[]).slice().sort((a,b)=>pms(a)-pms(b)||String(a.venue).localeCompare(b.venue))}
function pick(){const R=races();if(!R.length)return {R,f:null,day:null,mode:'none'};
 const t=today(),now=NOW();let f,mode;
 const tr=R.filter(r=>r.date==t);
 if(tr.length){f=tr.find(r=>pms(r)>now-4*60e3);mode=f?(pms(f)<=now?'run':'next'):'recap';if(!f)f=tr[tr.length-1]}
 else{f=R.find(r=>r.date>t);mode=f?'next':'recap';if(!f)f=R[R.length-1]}
 if(manual!=null&&Date.now()-manualAt<15*60e3){const i=R.findIndex(r=>r.race_id==manual);if(i>=0){f=R[i];mode=f.done?'fin':pms(f)>now?'next':'run'}}else manual=null;
 if(f.done&&mode!='next')mode='fin';
 return {R,f,day:f.date,mode}}
function pm(r){return (D.pmap||[]).find(p=>p.race_id==r.race_id)}
function dg(r){return (D.diag||[]).find(p=>p.date==r.date&&p.venue==r.venue&&Math.round(p.race_no||0)==Math.round(r.race_no||0))}
function rs(r){return r.date==today()?(D.rush||[]).find(p=>p.venue==r.venue&&Math.round(p.race_no||0)==Math.round(r.race_no||0)):null}
function topH(r){return r.horses.filter(x=>x.mark).sort((a,b)=>MO.indexOf(a.mark)-MO.indexOf(b.mark))}
// ---- clock & countdown (every second)
function tick(){const n=nowJ();$('clock').textContent=n.toISOString().slice(11,19);
 const S=pick();const key=S.f?S.f.race_id+S.mode:'';
 if(key!==lastKey){lastKey=key;panel=0;panelAt=Date.now();render()}
 else if(Date.now()-panelAt>=ROT){panel++;panelAt=Date.now();renderSide(S)}
 const e=document.getElementById('cdv');if(e&&S.f&&S.mode=='next'){const s=Math.max(0,Math.floor((pms(S.f)-NOW())/1000)),h=Math.floor(s/3600),m=Math.floor(s%3600/60),ss=s%60;
  e.textContent=h>=24?Math.floor(h/24)+'日 '+(h%24)+'時間':h?h+':'+String(m).padStart(2,'0')+':'+String(ss).padStart(2,'0'):String(m).padStart(2,'0')+':'+String(ss).padStart(2,'0');e.classList.toggle('hot',s<600)}}
function render(){const S=pick();
 $('upd').innerHTML='データ更新<br>'+esc(String(D.updated||'').replace(' JST',''));
 $('day').textContent=S.day?S.day.replace(/-/g,'.')+' ('+'日月火水木金土'[new Date(S.day+'T00:00:00+09:00').getUTCDay()]+')':'';
 if(!S.f){$('focus').innerHTML='<div class="emp">出馬表が出て予想されると、ここに次のレースが出ます。</div>';$('sched').innerHTML='';$('pbody').innerHTML='';$('ptabs').innerHTML='';renderStrip(S);return}
 renderSched(S);renderFocus(S);renderSide(S);renderStrip(S)}
function renderSched(S){const L=S.R.filter(r=>r.date==S.day),i=L.indexOf(S.f),N=18,st=Math.max(0,Math.min(i-4,L.length-N));
 $('sched').innerHTML=L.slice(st,st+N).map(r=>{const h=topH(r)[0],on=r===S.f;
  let s='';if(r.done){const f=h&&h.fin;s=h?`<span class="${f<=3?'pos':'dim'}">◎${f?f+'着':'-'}</span>`:''}else if(on)s=`<span style="color:var(--cy)">${S.mode=='run'?'発走':'NEXT'}</span>`;else s=h?`<span style="color:var(--gold)">◎</span>${h.um}`:'';
  return `<div class="srow ${on?'on':''} ${r.done&&!on?'done':''}"><span class="t">${esc(r.post_time)}</span><span class="n"><b>${RN(r)}</b><small>${esc(r.race_name)}</small></span><span class="s">${s}</span></div>`}).join('');const bx=$('sched'),pn=bx.parentNode;while(bx.children.length>1&&pn.scrollHeight>pn.clientHeight){const k=[...bx.children].findIndex(e=>e.classList.contains('on'));(k>4?bx.firstChild:bx.lastChild).remove()}}
function renderFocus(S){FN=fieldN(S.f.horses);const r=S.f,p=pm(r),g=GL(r.grade);
 const tag={next:'<span class="tag">NEXT RACE</span>',run:'<span class="tag run">発走 / レース中</span>',fin:'<span class="tag fin">結果確定</span>',recap:'<span class="tag fin">本日の最終レース</span>'}[S.mode]||'';
 const meta=[esc(r.course),p&&p.going?'馬場 '+esc(p.going):'',p&&p.weather?'天気 '+esc(p.weather):'',r.horses.length+'頭',r.has_odds?'':'オッズ発表前'].filter(Boolean).map(x=>`<span>${x}</span>`).join('');
 const cd=S.mode=='next'?`<div class="cd"><small>発走まで</small><b id="cdv">--:--</b><em>${esc(r.post_time)} 発走</em></div>`:`<div class="cd"><small>発走</small><b style="font-size:64px">${esc(r.post_time)}</b></div>`;
 const H=topH(r),mx=Math.max(...r.horses.map(x=>pw(r,x)||0),1),done=r.done;
 const rows=H.map(x=>`<tr class="${x.mark=='◎'?'top1':''}"><td class="mk">${mk(x.mark)}</td><td style="width:60px">${chip(x.um)}</td><td><div class="hn">${esc(x.name)}<small>${esc(x.jockey||'')}</small></div></td><td><div class="bar"><b>${pw(r,x)}%</b><i style="width:${Math.max(6,(pw(r,x)||0)/mx*130)}px"></i></div></td><td class="r num">${x.p3}%</td><td class="r"><span class="num">${x.odds==null?'-':x.odds}</span> <span class="dim">${x.pop==null?'':x.pop+'人気'}</span></td>${done?`<td class="r fin ${x.fin!=null&&x.fin<=3?'pos':'dim'}">${x.fin==null?'-':x.fin+'着'}</td>`:''}</tr>`).join('');
 const g2={};(r.bets||[]).forEach(b=>(g2[b.type]=g2[b.type]||[]).push(b));
 const bets=Object.entries(g2).map(([t,bb])=>`<span class="bt ${bb.some(b=>b.ret>0)?'hit':''}"><b>${esc(t)}</b>${bb.map(b=>b.ret>0?`<em>${esc(b.combo)} ${Math.round(b.ret).toLocaleString()}円</em>`:esc(b.combo)).join(' / ')}</span>`).join('');
 const fb=r.firm_bet&&r.firm_bet.target?`<div class="firm" style="width:100%">固さ×ケリー(検証用): 固さ${r.firm_bet.firm}% → ${r.firm_bet.buy?`<b>馬連 ${esc(r.firm_bet.combo)}</b>(期待値${r.firm_bet.ev})`:'見送り'}</div>`:'';
 const hole=r.horses.filter(x=>x.ana&&x.ana.on).map(x=>`<b>${x.um} ${esc(x.name)}</b>(${x.pop}人気${done&&x.fin!=null?'・'+x.fin+'着':''})`).join(' / ');
 $('focus').innerHTML=`<div class="fh"><div>${tag}<div class="rname"><span class="vr">${RN(r)}</span><span class="nm">${esc(r.race_name)}</span>${g?`<span class="gb ${g}">${g=='Gx'?esc(r.grade):g}</span>`:''}</div><div class="rmeta">${meta}</div></div>${cd}</div>
 <table class="mt"><thead><tr><th>印</th><th>馬番</th><th>馬名・騎手</th><th>AI勝率</th><th class="r">3着内</th><th class="r">単勝・人気</th>${done?'<th class="r">着順</th>':''}</tr></thead><tbody>${rows}</tbody></table>
 <div class="bets"><div class="bl">印からの買い目(◎軸・100円ずつの記録)${done?' ・ 緑 = 的中':''}</div>${bets||'<span class="dim">-</span>'}${hole?`<div class="firm" style="width:100%">穴の注目馬(買い目には使いません): ${hole}</div>`:''}${fb}</div>`}
// ---- side panels
function panels(r){const p=pm(r),d=dg(r),ru=rs(r),P=[];
 if(r.done)P.push(['結果',()=>pResult(r)]);
 if(p)P.push(['展開マップ',()=>pMap(r,p)]);
 P.push(['過去の傾向',()=>pPast(r,p)]);
 P.push(['オッズの動き',()=>pOdds(r,ru)]);
 if(d)P.push(['全頭診断',()=>pDiag(r,d)]);
 return P}
function renderSide(S){if(!S.f)return;FN=fieldN(S.f.horses);const P=panels(S.f),i=panel%P.length;
 $('ptabs').innerHTML=P.map((x,j)=>`<span class="${j==i?'on':''}">${x[0]}</span>`).join('');
 const b=$('pbody');b.style.animation='none';b.offsetHeight;b.style.animation='';b.innerHTML=P[i][1]()}
function pMap(r,p){const S=p.horses.filter(h=>h.pos!=null&&h.csi!=null);const g=p.pace_g;
 const head=`<div class="ph">展開マップ<small>横 = 予想位置取り(左ほど前)・縦 = 能力指数 CSI</small></div>`;
 const pace=g?`<div><span class="chip">展開予想 <b style="color:#f472b6">${esc(g.label||'-')}</b></span><span class="chip">上位の位置 <b>${esc(g.pos_label||'-')}</b></span>${p.pace?`<span class="chip">先行力 <b>${esc(p.pace.label)}</b></span>`:''}</div>`:'';
 if(S.length<3)return head+pace+'<div class="emp">位置取りと能力指数がそろった馬が少なく、図は出せません。</div>';
 const W=566,H=440,L=44,R=14,T=14,B=40,n=Math.max(p.n||S.length,...S.map(h=>Math.ceil(h.pos)));
 const ys=S.map(h=>h.csi);let y0=Math.floor(Math.min(...ys)/5)*5-3,y1=Math.ceil(Math.max(...ys)/5)*5+3;
 const sx=v=>L+(v-1)/(Math.max(n,2)-1)*(W-L-R),sy=v=>T+(y1-v)/(y1-y0)*(H-T-B);
 const M={};r.horses.forEach(x=>{if(x.mark)M[x.um]=x.mark});
 let s='';for(let v=Math.ceil(y0/5)*5;v<=y1;v+=5)s+=`<line x1="${L}" x2="${W-R}" y1="${sy(v)}" y2="${sy(v)}" stroke="rgba(148,163,184,.14)"/><text x="${L-8}" y="${sy(v)+5}" font-size="13" fill="#8a9bbd" text-anchor="end">${v}</text>`;
 for(let v=2;v<=n;v+=2)s+=`<line y1="${T}" y2="${H-B}" x1="${sx(v)}" x2="${sx(v)}" stroke="rgba(148,163,184,.10)"/><text x="${sx(v)}" y="${H-B+20}" font-size="13" fill="#8a9bbd" text-anchor="middle">${v}</text>`;
 s+=`<text x="${L}" y="${H-4}" font-size="14" fill="#c3cde6">← 前に行く</text><text x="${W-R}" y="${H-4}" font-size="14" fill="#c3cde6" text-anchor="end">後ろから →</text>`;
 S.slice().sort((a,b)=>(M[a.um]?1:0)-(M[b.um]?1:0)).forEach(h=>{const x=sx(h.pos),y=sy(h.csi),m=M[h.um];
  s+=(m?`<circle cx="${x}" cy="${y}" r="21" fill="none" stroke="${MC[m]}" stroke-width="3"/><text x="${x+20}" y="${y-16}" font-size="22" font-weight="900" fill="${MC[m]}">${m}</text>`:'')+`<circle cx="${x}" cy="${y}" r="15" fill="${cl(h.um)}" stroke="#0c1527" stroke-width="2"/><text x="${x}" y="${y+6}" font-size="16" font-weight="700" text-anchor="middle" fill="${tc(h.um)}">${h.um}</text>`});
 return head+pace+`<svg viewBox="0 0 ${W} ${H}" width="100%" style="flex:1;min-height:0">${s}</svg>`}
function pPast(r,p){const G=p&&p.geo,g=p&&p.pace_g,B=D.marks_bt;let h=`<div class="ph">過去の傾向<small>${G?esc(G.label)+'・'+G.n_races+'レース':'このコース・条件の過去のレース'}</small></div>`;
 if(G){const zn={1:'#f472b6',2:'#38bdf8',3:'#34d399'},nm=u=>{const x=r.horses.find(q=>q.um==u);return x?mk(x.mark)+u+' '+esc(x.name):u};
  h+=`<div>`+[1,2,3].map(k=>{const m=G.today.filter(t=>t.zone==k);return `<div style="font-size:17px;margin-bottom:6px"><b style="color:${zn[k]}">${k}着ゾーン</b> <span style="color:var(--fg2)">${m.length?m.map(t=>nm(t.um)).join('、'):'該当なし'}</span></div>`}).join('')+`</div>`;
  if(G.patterns&&G.patterns.length)h+=`<div style="font-size:15px;color:var(--muted)">よく出た形(1着→2着→3着)</div><div>${G.patterns.slice(0,3).map(q=>`<span class="chip">${esc(q.p)} <b>${q.n}回</b></span>`).join('')}</div>`}
 if(g&&g.going_hist&&g.going_hist.length)h+=`<table class="st"><thead><tr><th>馬場(過去5年)</th><th class="r">レース</th><th class="r">上位の4角位置</th><th class="r">前半−後半</th></tr></thead><tbody>${g.going_hist.slice(0,4).map(q=>`<tr${q.going==g.going?' style="color:var(--cy);font-weight:700"':''}><td>${esc(q.going)}</td><td class="r">${q.n}</td><td class="r">${q.top3.toFixed(2)}</td><td class="r">${q.pace==null?'-':(q.pace>0?'+':'')+q.pace.toFixed(1)+'秒'}</td></tr>`).join('')}</tbody></table>`;
 if(B&&B.marks){const ys=B.years||[];h+=`<div style="font-size:15px;color:var(--muted);margin-top:auto">AIの印の過去成績(${ys[0]||''}〜${ys[ys.length-1]||''}年)</div><div class="kv">${B.marks.slice(0,2).map(q=>`<div><small>${mk(q.mark)} 勝率 / 3着内</small><b>${q.win}% <span style="font-size:22px;color:var(--fg2)">/ ${q.top3}%</span></b></div>`).join('')}</div>`}
 if(!G&&!(g&&g.going_hist&&g.going_hist.length)&&!(B&&B.marks))h+='<div class="emp">過去の傾向のデータがありません。</div>';
 return h}
function pOdds(r,ru){let h=`<div class="ph">オッズの動き<small>${ru?esc(ru.updated)+'時点・発走前の単勝の変化':'AIの評価と人気の差'}</small></div>`;
 if(ru&&ru.horses&&ru.horses.length){h+=`<table class="st"><thead><tr><th>馬</th><th class="r">単勝</th><th class="r">変化</th><th class="r">人気の割合</th></tr></thead><tbody>${ru.horses.slice(0,6).map(x=>{const m=(r.horses.find(q=>q.um==x.um)||{}).mark;return `<tr><td>${mk(m)} ${chip(x.um,28)} ${esc(x.name)}</td><td class="r">${x.tan_ref}→<b>${x.tan_now}</b></td><td class="r ${x.tan_drop>0.05?'pos':''}">${(-x.tan_drop*100).toFixed(0)}%</td><td class="r">${x.share_ref.toFixed(1)}→${x.share_now.toFixed(1)}%</td></tr>`}).join('')}</tbody></table>`;
  if(ru.combos&&ru.combos.length)h+=`<div>${ru.combos.slice(0,4).map(c=>`<span class="chip">${esc(c.bt)} ${esc(c.combo)} <b class="pos">${c.ref}→${c.now}倍</b></span>`).join('')}</div>`;
  if(ru.proposal)h+=`<div class="emp" style="border-color:rgba(251,191,36,.6);color:var(--fg)"><b style="color:var(--gold)">直前の提案</b> ${esc(ru.proposal.driver)}を軸に ${esc(ru.proposal.type)} ${esc(ru.proposal.combo)}(オッズ${ru.proposal.odds}・期待値${ru.proposal.ev})</div>`;
  return h}
 if(!r.has_odds)return h+'<div class="emp">まだオッズが発表されていません。発走20分前からは1分おきにオッズを見て、急に下がった馬券をここに出します。</div>';
 const H=r.horses.filter(x=>x.pop!=null).map(x=>({...x,d:x.pop-x.rank})).sort((a,b)=>b.d-a.d);
 h+=`<table class="st"><thead><tr><th>馬</th><th class="r">AIの順位</th><th class="r">人気</th><th class="r">単勝</th></tr></thead><tbody>${H.slice(0,7).map(x=>`<tr><td>${mk(x.mark)} ${chip(x.um,28)} ${esc(x.name)}</td><td class="r"><b>${x.rank}位</b></td><td class="r">${x.pop}番人気</td><td class="r">${x.odds==null?'-':x.odds}</td></tr>`).join('')}</tbody></table><div class="dim">人気よりAIの評価が高い順。発走20分前からは、急に下がった馬券を表示します。</div>`;
 return h}
function pDiag(r,d){const hs=d.horses.slice(0,7);let h=`<div class="ph">全頭診断<small>5つの軸の総合評価(出走馬の中での相対評価・100点満点)</small></div>`;
 h+=`<table class="st"><tbody>${hs.map(x=>{const m=(r.horses.find(q=>q.um==x.um)||{}).mark;return `<tr><td style="width:30px;font-size:22px">${mk(m)}</td><td>${chip(x.um,30)} <b style="font-size:19px">${esc(x.name)}</b><div class="dim" style="margin-top:2px">${x.strong&&x.strong.length?'強み: '+x.strong.join('・'):'突出した強みなし'}</div></td><td class="r" style="width:170px"><b style="font-family:var(--head);font-size:30px;color:var(--cy)">${x.total}</b><div style="height:7px;border-radius:5px;background:rgba(148,163,184,.2);margin-top:2px"><i style="display:block;height:100%;width:${x.total}%;border-radius:5px;background:linear-gradient(90deg,var(--cy),var(--pos))"></i></div></td></tr>`}).join('')}</tbody></table>`;
 return h}
function pResult(r){const H=r.horses.filter(x=>x.fin!=null).sort((a,b)=>a.fin-b.fin).slice(0,5);const hit=(r.bets||[]).filter(b=>b.ret>0),ret=hit.reduce((a,b)=>a+b.ret,0),st=(r.bets||[]).length*100;
 return `<div class="ph">レース結果<small>着順と印・印からの買い目の的中</small></div><table class="st"><thead><tr><th>着順</th><th>印</th><th>馬</th><th class="r">人気</th></tr></thead><tbody>${H.map(x=>`<tr${x.fin<=3?' style="font-weight:700"':''}><td class="fin" style="font-size:24px">${x.fin}着</td><td style="font-size:22px">${mk(x.mark)}</td><td>${chip(x.um,30)} ${esc(x.name)}</td><td class="r">${x.pop==null?'-':x.pop+'番人気'}</td></tr>`).join('')}</tbody></table>
 <div class="kv"><div><small>的中した買い目</small><b class="${hit.length?'pos':''}">${hit.length}<span style="font-size:20px"> / ${(r.bets||[]).length}点</span></b></div><div><small>払戻(100円ずつ)</small><b class="${ret>=st?'pos':'neg'}">${yen(ret)}<span style="font-size:18px;color:var(--muted)"> / ${yen(st)}</span></b></div></div>
 <div>${hit.map(b=>`<span class="chip" style="border-color:rgba(52,211,153,.7)">${esc(b.type)} ${esc(b.combo)} <b class="pos">${Math.round(b.ret).toLocaleString()}円</b></span>`).join('')}</div>`}
// ---- bottom strip
function renderStrip(S){const L=S.R.filter(r=>r.date==S.day&&r.done);
 let n=0,w=0,t3=0,st=0,ret=0;L.forEach(r=>{const h=topH(r)[0];if(h&&h.fin!=null){n++;w+=h.fin==1;t3+=h.fin<=3}(r.bets||[]).forEach(b=>{st+=100;ret+=b.ret||0})});
 const roi=st?Math.round(ret/st*1000)/10:null,K=D.mark_log&&D.mark_log.all;
 $('sum').innerHTML=`<div class="ttl">${S.day==today()?'TODAY':esc(S.day||'')} ・ AIの印の成績</div><div class="row"><div><small>◎ 1着 / 3着内</small><b>${n?w+' / '+t3:'-'}<span style="font-size:18px;color:var(--muted)"> (${n}R)</span></b></div><div><small>印の買い目 回収率</small><b class="${roi==null?'':roi>=100?'pos':'neg'}">${roi==null?'-':roi+'%'}</b></div><div><small>収支(100円ずつ)</small><b class="${ret-st>=0?'pos':'neg'}">${st?(ret-st>=0?'+':'')+yen(ret-st):'-'}</b></div></div>${K?`<div class="dim">通算 ${esc(D.mark_log.first)}〜 ・ 回収率 <b class="${K.roi>=100?'pos':'neg'}">${K.roi}%</b> ・ ${K.races}レース</div>`:''}`;
 const Rc=L.slice().sort((a,b)=>pms(b)-pms(a)).slice(0,3);
 $('rcs').innerHTML=Rc.length?Rc.map(r=>{FN=fieldN(r.horses);const top=r.horses.filter(x=>x.fin!=null&&x.fin<=3).sort((a,b)=>a.fin-b.fin),hit=(r.bets||[]).filter(b=>b.ret>0);
  return `<div class="rc"><div class="h"><b>${RN(r)}</b>${esc(r.race_name)}</div><div class="o">${top.map(x=>`<span><small>${x.fin}着</small>${chip(x.um,30)}${mk(x.mark)}</span>`).join('')}</div><div class="p ${hit.length?'pos':'dim'}">${hit.length?'的中 '+hit.map(b=>esc(b.type)+' '+Math.round(b.ret).toLocaleString()+'円').join(' / '):'印の買い目は不的中'}</div></div>`}).join(''):'<div class="emp" style="grid-column:1/-1;padding:12px 16px">結果が確定したレースがここに出ます。</div>'}
// ---- fit, keys, refresh
function fit(){const s=Math.min(innerWidth/1920,innerHeight/1080),st=$('stage');st.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`}
addEventListener('resize',fit);fit();
addEventListener('keydown',e=>{const S=pick(),R=S.R;if(!S.f)return;let i=R.indexOf(S.f);
 if(e.key=='ArrowRight'||e.key=='ArrowLeft'){i=Math.max(0,Math.min(R.length-1,i+(e.key=='ArrowRight'?1:-1)));manual=R[i].race_id;manualAt=Date.now();lastKey='';tick()}
 else if(e.key=='Escape'){manual=null;lastKey='';tick()}
 else if(e.key==' '){panel++;panelAt=Date.now();renderSide(S);e.preventDefault()}});
async function refresh(){try{const r=await fetch('data.json?t='+Date.now(),{cache:'no-store'});if(r.ok){const j=await r.json();if(j&&j.marks){D=j;lastKey='';tick()}}}catch(e){}}
if(Q.get('race')){manual=Q.get('race');manualAt=Date.now()+1e12}
render();tick();setInterval(tick,1000);if(location.protocol.startsWith('http'))setInterval(refresh,60e3);
</script></body></html>'''
LIVE_KEYS = {"updated", "marks", "pmap", "diag", "rush", "marks_bt", "mark_log"}


PAGES = [
    ("index.html", "今日", "今日の買い目", "買うレース・馬券・金額・理由と、締切直前の動き", ["plan", "rush"], {"repo", "updated", "data", "plan_sum", "upcoming", "rush", "perf"}),
    ("races.html", "全レース", "全レースの予想", "信頼度(S〜D)・勝率・3着内。見送ったレースは『もし買うなら』も見られます", ["all"], {"repo", "updated", "data", "upcoming"}),
    ("diag.html", "全頭診断", "重賞の全頭診断", "G1・G2・G3の出走馬すべてを5つの軸で採点", ["diag"], {"repo", "updated", "data", "diag"}),
    ("marks.html", "印・買い目", "印と買い目", "オッズなしの3モデル(LightGBM・展開マップ・能力指数)と4種類のアンサンブルの勝率、スタッキングの勝率順の印(◎○▲△☆×)と、◎軸の買い目", ["marks"], {"repo", "updated", "data", "marks", "ix", "marks_rec", "marks_bt", "mark_log"}),
    ("map.html", "展開マップ", "展開マップ", "位置取り・上がり順位・能力指数(CSI)・個別ラップ(推定)を、馬ごとに図で見る(全レース)", ["pmap"], {"repo", "updated", "data", "pmap"}),
    ("results.html", "収益・履歴", "収益と履歴", "買ったレースの収益と、これまでの買い目すべて", ["perf", "hist"], {"repo", "updated", "data", "perf", "history"}),
    ("model.html", "モデル・検証", "モデルと検証", "モデルの精度・重賞での成績(格・芝ダ・距離・競馬場別)・ウォークフォワード検証・オッズ変動の分析", ["model", "graded", "walk", "odds"],
     {"repo", "updated", "data", "gperf", "winm", "walk", "tuned", "odds_calib", "model", "graded"}),
]


def _wrap_js(js):
    """ページに無い部品を触ってもほかの部品が止まらないよう、// ---- ごとに try で囲む"""
    parts = js.split("\n// ---- ")
    out = [parts[0]]
    import re as _re
    for p in parts[1:]:
        m = _re.search(r"el\('(\w+)'\)", p)
        guard = f"if(document.getElementById('{m.group(1)}'))" if m else ""
        out.append("try{" + guard + "{// ---- " + p.rstrip() + "\n}}catch(e){console.error(e)}")
    return "\n".join(out)


def build(out_dir=None):
    import re
    out = out_dir or config.SITE_DIR
    out.mkdir(parents=True, exist_ok=True)
    data = collect()
    head, body = PAGE.split('<header class="nav">', 1)
    head = re.sub(r"<title>.*?</title>", "", head, flags=re.S)
    hero = re.search(r'<div class="hero">.*?<div class="stats" id="stats"></div>\n</div>', body, re.S).group(0)
    secs = {m.group(1): m.group(0) for m in re.finditer(r'<section id="(\w+)"[^>]*>.*?</section>', body, re.S)}
    foot = re.search(r'<div class="foot">.*?</div>', body, re.S).group(0)
    mjs = re.search(r"<script>\n(const D=.*?)</script>", body, re.S).group(1)
    mjs = _wrap_js(mjs)
    for fname, label, title, sub, ids, keys in PAGES:
        nav = ('<header class="nav"><div class="wrap"><a class="logo" href="index.html"><i>AI</i>KEIBA AI DATA LAB</a><nav>'
               + "".join(f'<a href="{f}"{" class=on" if f == fname else ""}>{l}</a>' for f, l, *_ in PAGES)
               + '<a href="live.html" class="lv">● ライブ</a></nav></div></header>')
        top = hero if fname == "index.html" else f'<div class="phead"><h1>{title}</h1><p>{sub}</p></div>'
        js = json.dumps({k: v for k, v in data.items() if k in keys}, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
        html = ("<!doctype html><html lang=\"ja\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">"
                f"<title>{label} | 競馬AI DATA LAB</title>" + head + "</head><body" + (' class="one"' if len(ids) == 1 else "") + ">" + nav + '<div class="wrap" id="top">' + top
                + "".join(secs[i] for i in ids) + foot + "</div>"
                + f'<script id="data" type="application/json">{js}</script><script>\n{mjs}</script></body></html>')
        (out / fname).write_text(html, encoding="utf-8")
    lj = json.dumps({k: v for k, v in data.items() if k in LIVE_KEYS}, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    (out / "live.html").write_text(LIVE.replace("__DATA__", lj), encoding="utf-8")
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    log.info("ホームページを更新しました: %s (%dページ)", out / "index.html", len(PAGES))
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build()
