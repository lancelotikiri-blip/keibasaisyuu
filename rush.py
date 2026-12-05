# -*- coding: utf-8 -*-
"""締切直前(最後の15〜20分)の監視

発走20分前から1分おきにオッズを記録し、
  1. 直近15分で急に下がった馬券(=お金が集まっている馬券)を探す
  2. どの馬が原因かを、単勝・複勝・馬連・ワイド・三連複の下がり方から特定する(人気の割合の変化も出す)
  3. その馬を軸にした馬券の中から、期待値が最も高い1点を提案し、購入プランに反映する
結果は ledger/rush.json に残り、ホームページの「締切直前の動き」に出る。
"""
import json
import logging

import numpy as np
import pandas as pd

import config
import ledger
import odds_track
import predict_future as pf
import strategy

log = logging.getLogger("keiba")
BTJ = pf.BTJ
RUSH_FILE = "rush.json"


def load_state():
    f = config.LEDGER_DIR / RUSH_FILE
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(st):
    (config.LEDGER_DIR).mkdir(parents=True, exist_ok=True)
    (config.LEDGER_DIR / RUSH_FILE).write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def _window(pts, now, minutes):
    """直近minutes分の点(古い順)。2点以上で4分以上離れていなければ空"""
    p = [x for x in pts if (now - x[0]).total_seconds() / 60 <= minutes]
    if len(p) >= 2 and (p[-1][0] - p[0][0]).total_seconds() >= 240:
        return p
    return []


def movers(ser, now, names):
    """急に下がった馬を探す。返り値: (馬ごとの一覧, 下がった組合せ馬券の一覧)"""
    tan = {}
    for (bt, combo), pts in ser.items():
        if bt == "tan":
            w = _window(pts, now, config.RUSH_LOOKBACK_MIN)
            if w:
                tan[int(combo)] = w
    inv_now = {u: 1 / w[-1][1] for u, w in tan.items()}
    inv_ref = {u: 1 / w[0][1] for u, w in tan.items()}
    sn, sr = sum(inv_now.values()) or 1, sum(inv_ref.values()) or 1
    horses = {}
    for u, w in tan.items():
        horses[u] = {"um": u, "name": names.get(u, ""), "tan_ref": w[0][1], "tan_now": w[-1][1], "tan_drop": 1 - w[-1][1] / w[0][1],
                     "share_ref": inv_ref[u] / sr * 100, "share_now": inv_now[u] / sn * 100, "fuku_drop": 0.0, "combo_drop": 0.0}
    combos, per_h = [], {}
    for (bt, combo), pts in ser.items():
        if bt == "tan":
            continue
        w = _window(pts, now, config.RUSH_LOOKBACK_MIN)
        if not w:
            continue
        drop = 1 - w[-1][1] / w[0][1]
        if bt == "fuku" and int(combo) in horses:
            horses[int(combo)]["fuku_drop"] = drop
            continue
        if bt in ("umaren", "wide", "sanrenpuku"):
            combos.append({"bt": bt, "combo": combo, "ref": w[0][1], "now": w[-1][1], "drop": drop})
            for u in map(int, combo.split("-")):
                per_h.setdefault(u, []).append(drop)
    for u, v in per_h.items():
        if u in horses and len(v) >= 3:
            horses[u]["combo_drop"] = float(np.mean(v))
    for h in horses.values():
        h["score"] = max(h["tan_drop"], 0) + 0.5 * max(h["combo_drop"], 0) + 0.3 * max(h["fuku_drop"], 0)
    hs = sorted(horses.values(), key=lambda h: -h["score"])
    combos = sorted(combos, key=lambda c: -c["drop"])[:8]
    return hs, combos


def quick_probs(pr, dist):
    """予想として保存した各馬の予想タイム(市場補正後)から、各馬券の確率を作り直す"""
    pr = pr.sort_values("um").reset_index(drop=True)
    n = len(pr)
    if pr["pred_time"].isna().all() and pr["p_win"].notna().all():       # 勝率モデルの予想: 勝率を強さとするシミュレーション
        top3 = pf.pl_top3(pr["p_win"].values.astype(float), 20000, config.SEED)
    else:
        sig = pf.sigma_ref() * dist / 1600.0
        top3 = pf.simulate(pr["pred_time"].values.astype(float), sig, 20000, config.SEED)
    win, top3p, umaren, wide, s3 = pf.probabilities(top3, n)
    return pr["um"].astype(int).values, win, top3p, umaren, wide, s3


def market_top3(ser, now):
    """複勝オッズから見た市場評価(3着以内に来る確率。全頭で合計3)。直近15分の最初と最新"""
    ref, cur = {}, {}
    for (bt, combo), pts in ser.items():
        if bt != "fuku":
            continue
        w = _window(pts, now, config.RUSH_LOOKBACK_MIN)
        if w:
            ref[int(combo)], cur[int(combo)] = 1 / w[0][1], 1 / w[-1][1]
    sr, sc = sum(ref.values()) or 1, sum(cur.values()) or 1
    return {u: (ref[u] / sr * 3, cur[u] / sc * 3) for u in ref}


def propose(rid, date_s, pr, hs, odds, ser, mtp, model, now=None):
    """急落の中心の馬を軸にした馬券から、期待値最大の1点を選び、買い目を変えるかを判断する。
    変える条件(すべて満たす): ①市場評価(3着内)が上がっている ②もともとの期待値が基準以上 ③3着以内に来る可能性(モデル60%+市場40%)が十分 ④展開に向く ⑤新しい期待値が基準以上
    返り値: (候補dict or None, 軸の馬, 判断の内容)"""
    drivers = [h for h in hs if h["score"] >= config.RUSH_DROP][:2]
    if not drivers:
        return None, [], None
    now = now or odds_track.now_jst()
    try:
        fj = json.loads((config.LEDGER_DIR / "flow.json").read_text(encoding="utf-8")).get(rid, {})
    except Exception:
        fj = {}
    fits = {int(k): v for k, v in (fj.get("fits") or {}).items()}
    bias = fj.get("bias")
    dist = float("".join(ch for ch in str(pr["course"].iloc[0]).split("m")[0] if ch.isdigit()) or 1600)
    um, win, top3p, umaren, wide, s3 = quick_probs(pr, dist)
    idx = {int(u): i for i, u in enumerate(um)}
    drv = {h["um"] for h in drivers}
    top_model = [int(u) for u in pr.sort_values("pred_rank")["um"].head(5)]
    cands = []

    def add(bt, combo, p):
        o = odds.get(bt, {}).get(combo)
        cap = config.MAX_ODDS_SINGLE if bt in ("tan", "fuku") else config.MAX_ODDS_COMBO
        if o and 1 < o <= cap:
            of, _ = odds_track.expected_final(bt, o, ser.get((bt, combo)), mtp, model)
            fs = [fits.get(int(u), 0) for u in combo.split("-")]
            fmin, fsum = min(fs), sum(fs)
            fok = fmin >= 0 and (fsum >= 1 or bias in (None, "mid"))
            cands.append({"bet_type": bt, "combo": combo, "prob": p, "odds": o, "ofin": of, "ev": p * of, "fmin": fmin, "fsum": fsum, "fok": fok})
    for d in drv:
        if d not in idx:
            continue
        i = idx[d]
        add("tan", str(d), win[i])
        add("fuku", str(d), top3p[i])
    for (i, j), p in umaren.items():
        a, b = int(um[i]), int(um[j])
        if (a in drv or b in drv):
            add("umaren", "-".join(map(str, sorted((a, b)))), p)
    for (i, j), p in wide.items():
        a, b = int(um[i]), int(um[j])
        if (a in drv or b in drv):
            add("wide", "-".join(map(str, sorted((a, b)))), p)
    for (i, j, l), p in s3.items():
        t = sorted((int(um[i]), int(um[j]), int(um[l])))
        if drv & set(t) and sum(1 for u in t if u in top_model or u in drv) >= 2:
            add("sanrenpuku", "-".join(map(str, t)), p)
    cands = pd.DataFrame(cands, columns=["bet_type", "combo", "prob", "odds", "ofin", "ev", "fmin", "fsum", "fok"])
    d0 = drivers[0]["um"]
    ab = {int(k): float(v) for k, v in (fj.get("ability") or {}).items()}
    prof2 = {"fits": fits, "style_ok": fj.get("style_ok") or [], "difficult": bool(fj.get("difficult")), "bias": bias}
    plan = strategy.plan_race(cands, prof2, ab, config.RUSH_EV, axis=d0, min_fit=1)
    c = None
    if plan["pts"]:
        c = plan["main"]
        c["pts"] = plan["pts"]
    mk = market_top3(ser, now).get(d0)
    pm = float(top3p[idx[d0]]) if d0 in idx else None
    info = {"ability": ab.get(d0), "driver": d0, "p_model": pm, "m_ref": mk[0] if mk else None, "m_now": mk[1] if mk else None, "fit": fits.get(d0), "bias": bias}
    if mk and pm is not None:
        info["gain"] = mk[1] / mk[0] - 1 if mk[0] else 0.0
        info["blend"] = 0.6 * pm + 0.4 * mk[1]
    if c is not None:
        w = _window(ser.get((c["bet_type"], c["combo"]), []), now, config.RUSH_LOOKBACK_MIN)
        o_ref = w[0][1] if w else c["odds"]
        info["ev_orig"], info["ev_new"], info["ticket"] = c["prob"] * o_ref, c["ev"], f"{BTJ[c['bet_type']]} {c['combo']}"
    fail = []
    if info.get("gain") is None or info["gain"] < config.RUSH_MKT_GAIN:
        fail.append(f"市場評価の上昇が{config.RUSH_MKT_GAIN * 100:.0f}%に届かない")
    if c is None:
        fail.append(f"軸の馬を含み、展開に向き、脚質のデータがある買い目で期待値{config.RUSH_EV}以上のものがない")
    else:
        if info["ev_orig"] < config.RUSH_ORIG_EV:
            fail.append(f"もともとの期待値{info['ev_orig']:.2f}が基準{config.RUSH_ORIG_EV}未満(人気に乗るだけになる)")
    if info.get("blend") is not None and info["blend"] < config.RUSH_MIN_TOP3:
        fail.append(f"3着以内に来る可能性{info['blend'] * 100:.0f}%が基準{config.RUSH_MIN_TOP3 * 100:.0f}%未満")
    if d0 not in set(prof2["style_ok"]):
        fail.append("脚質のデータがない馬(買い目に入れない)")
    elif not (info.get("fit") or 0) > 0:
        fail.append("展開に向く馬ではない")
    info["ok"], info["fail"] = not fail, fail
    return (c if not fail else None), drivers, info


def _reason(c, drivers, hs, combos, mtp, stake, day_n, day_total, xi, info=None, prev=None):
    d = drivers[0]
    ab_txt = f"{info['ability']:.0f}" if info and info.get("ability") is not None else "-"
    t = [f"【締切直前の提案】発走まであと約{mtp:.0f}分。直近{config.RUSH_LOOKBACK_MIN}分で、"
         + "、".join(f"{h['um']}番{h['name']}の単勝が{h['tan_ref']:g}倍→{h['tan_now']:g}倍({-h['tan_drop'] * 100:+.0f}%)、人気の割合 {h['share_ref']:.1f}%→{h['share_now']:.1f}%" for h in drivers) + "。"]
    ex = []
    if d["fuku_drop"] > 0.03:
        ex.append(f"複勝も{d['fuku_drop'] * 100:.0f}%下落")
    if d["combo_drop"] > 0.03:
        ex.append(f"この馬を含む馬連・ワイド・三連複が平均{d['combo_drop'] * 100:.0f}%下落")
    if ex:
        t.append(" 連動: " + "、".join(ex) + "。複数の馬券が同時に下がっているので、一部の大口ではなく、この馬への投票が増えている動きと見る。")
    top = [x for x in combos if d["um"] in map(int, x["combo"].split("-"))][:3]
    if top:
        t.append(" 特に下がった組合せ: " + "、".join(f"{BTJ[x['bt']]} {x['combo']}({x['ref']:g}→{x['now']:g}倍)" for x in top) + "。")
    t.append(f" そこで、{d['um']}番{d['name']}を軸にした馬券(展開に向き、脚質のデータがあり、期待値の基準を満たすもの)から提案: {BTJ[c['bet_type']]} {c['combo']}"
             f"(確率{c['prob'] * 100:.1f}%、いま{c['odds']:g}倍→最終予想{c['ofin']:.1f}倍、期待値{c['ev']:.2f})。")
    alts = c.get("alts") or []
    if alts:
        t.append(" 他の候補: " + "、".join(f"{BTJ[a['bet_type']]} {a['combo']}(確率{a['prob'] * 100:.1f}%、{a['odds']:g}→{a['ofin']:.1f}倍、期待値{a['ev']:.2f})" for a in alts) + "。")
    notes = [f"{u}番{xi.loc[u]['name']}: 予想{int(xi.loc[u]['pred_rank'])}位、単勝{xi.loc[u]['odds']:g}倍" for u in map(int, str(c["combo"]).split("-")) if u in xi.index and pd.notna(xi.loc[u].get("odds"))]
    if notes:
        t.append(" 根拠: " + " / ".join(notes) + "。")
    if info:
        t.append(f" 【変更の判断】{info['driver']}番の3着以内に来る可能性: モデル{info['p_model'] * 100:.0f}%、市場評価 {info['m_ref'] * 100:.0f}%→{info['m_now'] * 100:.0f}%({info['gain'] * 100:+.0f}%)、"
                 f"合成(モデル60%+市場40%)で{info['blend'] * 100:.0f}%。もともとの期待値(モデルの確率×15分前のオッズ)は{info['ev_orig']:.2f}、いまは{info['ev_new']:.2f}。"
                 f"展開に向く馬(能力指数{ab_txt})。以上から買い目を変更する。")
    if prev:
        t.append(" 変更前の買い目: " + prev + "(理由は「変更前の買い目」に残してある)。")
    t.append(f" 金額: {int(stake):,}円(この日の購入は{day_n}レース・合計{day_total:,}円。1日{config.MAX_RACES_PER_DAY}レース・{config.DAY_BUDGET:,}円の上限内)。")
    return "\n".join(t)


def upsert(rid, date_s, race_name, c, drivers, hs, combos, mtp, pr, bank, info=None, now=None):
    """購入プランに反映。すでにこのレースを買う予定なら置き換え、無ければ枠と金額に余裕がある時だけ追加"""
    with ledger.lock():
        b = ledger.read_bets()
        buy = b[(b["track"] == "buy") & (b["date"].astype(str) == date_s)] if len(b) else b
        mine = buy[buy["race_id"].astype(str) == rid] if len(buy) else buy
        others = buy[buy["race_id"].astype(str) != rid] if len(buy) else buy
        n_lock = int(others["race_id"].nunique()) if len(others) else 0
        stake_lock = float(pd.to_numeric(others["stake"], errors="coerce").sum()) if len(others) else 0.0
        if len(mine) and (mine["status"] != "pending").any():
            return None, "すでに精算済み"
        if not len(mine):
            return None, "このレースは買う予定がないため、買い目は追加しない(変化だけを記録)"
        room = config.DAY_BUDGET - stake_lock
        if room < config.MIN_BET:
            return None, "1日の購入金額の上限に達している"
        prev = None
        if len(mine):
            prev = " / ".join(f"{BTJ[a]} {b}({int(s):,}円)" for a, b, s in zip(mine["bet_type"], mine["combo"], mine["stake"]))
        pts = pf.pick_points(c)
        try:
            import json as _j
            gr = _j.loads((config.LEDGER_DIR / "grades.json").read_text(encoding="utf-8")).get(rid, {}).get("grade")
        except Exception:
            gr = None
        total = int(min(pf.race_raw(pts, bank, config.GRADE_MULT.get(gr, 1.0)), room) // 100) * 100
        total = max(total, config.MIN_BET)
        tickets = pf.split_race(total, pts)
        stake = sum(s for _, s in tickets)
        xi = pr.set_index(pr["um"].astype(int))
        day_n = n_lock + 1
        day_total = int(stake_lock + stake)
        rows = []
        for k, (pt, stk) in enumerate(tickets):
            row = {kk: pt[kk] for kk in ("bet_type", "combo", "prob", "odds", "ev")}
            row.update(race_id=rid, race_name=race_name, date=date_s, stake=stk, status="pending", payout=np.nan, profit=np.nan)
            if k == 0:
                row["reason"] = _reason(c, drivers, hs, combos, mtp, stk, day_n, day_total, xi, info, prev) + (f" このレースは{len(tickets)}点・合計{stake:,}円。" if len(tickets) > 1 else "")
            else:
                row["reason"] = pf.extra_reason({**pt}, tickets[0][0], xi.iloc[0:0], k)
            rows += [dict(row, track="buy"), dict(row, track="all")]
        if len(mine) and {(a, str(x)) for a, x in zip(mine["bet_type"], mine["combo"])} != {(q["bet_type"], str(q["combo"])) for q, _ in tickets}:
            ledger.archive(mine, f"締切直前(発走{mtp:.0f}分前)の人気上昇で買い目を変更", (now or odds_track.now_jst()).strftime("%Y-%m-%d %H:%M"))
        b = b[~((b["race_id"].astype(str) == rid) & (b["status"] == "pending") & (b["track"].isin(["buy", "all"])))] if len(b) else b
        b = pd.concat([b, pd.DataFrame(rows)[ledger.BET_COLS]], ignore_index=True)
        ledger.write(b, "bets.csv")
    return stake, ""


def _process(rid, date_s, now, odds, pr, bank, state, model):
    """1レース・1回の監視。ledger/rush.json用の辞書を返し、チェックポイントで買い目を決め直す"""
    r0 = pr.iloc[0]
    mtp = odds_track.mins_to_post(date_s, r0["post_time"], now)
    ser = odds_track.race_series(date_s, rid)
    names = dict(zip(pr["um"].astype(int), pr["name"]))
    hs, combos = movers(ser, now, names)
    st = state.get(rid, {"cps": []})
    out = {"race_id": rid, "date": date_s, "venue": r0.get("venue"), "race_no": None if pd.isna(r0.get("race_no")) else float(r0["race_no"]),
           "race_name": r0.get("race_name") if pd.notna(r0.get("race_name")) else "", "post_time": r0["post_time"],
           "updated": now.strftime("%H:%M:%S"), "mtp": round(mtp, 1) if mtp is not None else None,
           "horses": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()} for h in hs[:5]],
           "combos": [{**c, "ref": round(c["ref"], 1), "now": round(c["now"], 1), "drop": round(c["drop"], 3)} for c in combos[:5]],
           "cps": st["cps"], "proposal": st.get("proposal"), "note": st.get("note", "")}
    if mtp is None or mtp <= 0.5:
        return out
    due = [cp for cp in config.RUSH_CHECKPOINTS if mtp <= cp and cp not in st["cps"]]
    if due:
        st["cps"] = sorted(set(st["cps"]) | {cp for cp in config.RUSH_CHECKPOINTS if mtp <= cp})
        c, drivers, info = propose(rid, date_s, pr, hs, odds, ser, mtp, model, now)
        if c is None:
            if not drivers:
                st["note"] = f"{max(due)}分前の確認: 急に下がった馬はなく、買い目は変更なし。"
            else:
                d0 = drivers[0]
                nums = ""
                if info and info.get("blend") is not None:
                    nums = (f"(3着以内の可能性 モデル{info['p_model'] * 100:.0f}%・市場評価{info['m_ref'] * 100:.0f}%→{info['m_now'] * 100:.0f}%、合成{info['blend'] * 100:.0f}%"
                            + (f"、もともとの期待値{info['ev_orig']:.2f}" if info.get("ev_orig") is not None else "") + ")")
                st["note"] = f"{max(due)}分前の確認: {d0['um']}番{d0['name']}に資金が集まっているが、買い目は変更しない。理由: " + "、".join((info or {}).get("fail") or ["条件を満たさない"]) + nums + "。"
        elif not config.RUSH_ACT:
            d0 = drivers[0]
            st["note"] = (f"{max(due)}分前: {d0['um']}番{d0['name']}に資金が集まり、{BTJ[c['bet_type']]} {c['combo']}(期待値{c['ev']:.2f})が候補。"
                          "ただし、直前の動きで買い目を変える効果はまだ検証できていないため、買い目は変えず記録だけ残す。")
            try:
                f = config.LEDGER_DIR / "rush_virtual.csv"
                row = pd.DataFrame([{"ts": now.strftime("%Y-%m-%d %H:%M:%S"), "race_id": rid, "bet_type": c["bet_type"], "combo": c["combo"],
                                     "odds": c["odds"], "ofin": round(c["ofin"], 2), "prob": round(c["prob"], 4), "ev": round(c["ev"], 3), "mtp": round(mtp, 1)}])
                row.to_csv(f, mode="a", header=not f.exists(), index=False, encoding="utf-8-sig")
            except Exception:
                pass
        else:
            stake, why = upsert(rid, date_s, out["race_name"], c, drivers, hs, combos, mtp, pr, bank, info, now)
            if stake:
                st["proposal"] = {"type": BTJ[c["bet_type"]], "combo": c["combo"], "stake": int(stake), "points": len(pf.pick_points(c)), "odds": c["odds"], "ofin": round(c["ofin"], 2),
                                  "ev": round(c["ev"], 2), "driver": f"{drivers[0]['um']}番{drivers[0]['name']}", "at": now.strftime("%H:%M"), "mtp": round(mtp)}
                st["note"] = f"{max(due)}分前: {drivers[0]['um']}番{drivers[0]['name']}の人気上昇を受けて買い目を更新。"
            else:
                st["note"] = f"{max(due)}分前: 提案はあるが反映できない({why})。"
        state[rid] = st
        out.update(cps=st["cps"], proposal=st.get("proposal"), note=st.get("note", ""))
    return out


def process_race(rid, date_s, now, odds, pr, bank, state, model):
    out = _process(rid, date_s, now, odds, pr, bank, state, model)
    st = state.setdefault(rid, {"cps": []})
    st["last"] = out
    return out
