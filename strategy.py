# -*- coding: utf-8 -*-
"""展開と能力指数にもとづく買い目の選び方・レースの信頼度(S〜D)

  ・能力指数: 過去の走破指数(馬場差を補正した速さ)を、そのレースの出走馬の中で50点が平均になるように直した点数
  ・展開: 過去の『最初のコーナーでの位置』で前に行く馬を数える(少ない→前が残りやすい / 多い→差しが届きやすい)。最終コーナーの位置も見る
  ・本命: その展開に向く馬のうち、能力指数が最も高い馬。展開が読みにくいレースは、展開に関係なく能力指数が最も高い馬
  ・脚質のデータがない馬は、予想はするが、買い目には入れない
  ・信頼度: 0〜100点を5段階(S 80〜 / A 60〜 / B 40〜 / C 20〜 / D 〜19)。買うのはSとAだけ
"""
import numpy as np
import pandas as pd

import config

GRADES = [(80, "S"), (60, "A"), (40, "B"), (20, "C"), (0, "D")]
BTJ = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}


def grade_of(score):
    return next(g for th, g in GRADES if score >= th)


# ---------------------------------------------------------------- 能力指数
def ability_index(x):
    """{馬番: 能力指数(0〜100)}。過去の走破指数(直近3走平均60%+直近5走の最高40%)をレース内で標準化。実績が無い馬は含めない"""
    a = x["h_sf3"].astype(float)
    b = x["h_sf_best5"].astype(float).where(x["h_sf_best5"].notna(), a)
    raw = (0.6 * a + 0.4 * b).where(a.notna())
    if raw.notna().sum() < 2:
        return {}
    sd = max(float(raw.std(ddof=0)), 0.5)
    z = (raw - raw.mean()) / sd
    idx = (50 + 12 * z).clip(0, 100)
    return {int(u): float(v) for u, v in zip(x["um"], idx) if pd.notna(v)}


# ---------------------------------------------------------------- 展開
def flow_profile(x, sty1, sty4=None, proxy=None):
    """展開の読み。返り値: bias(front/mid/back/None), pct(最初のコーナー), pct4(最終コーナー), fits(+1向く/0/-1向きにくい), front(前に行く馬),
    style_ok(脚質データがある馬番), difficult(展開が読みにくいか), why(読みにくい理由)"""
    sty4 = sty4 or {}
    proxy = proxy or set()
    pct = {int(r.um): sty1.get(r.horse_key) for r in x.itertuples()}
    pct4 = {int(r.um): sty4.get(r.horse_key) for r in x.itertuples()}
    known = {u: float(v) for u, v in pct.items() if v is not None and pd.notna(v)}
    n = len(x)
    if not known:
        return {"bias": None, "pct": {}, "pct4": {}, "fits": {}, "front": [], "style_ok": [], "difficult": True, "why": "脚質のデータがある馬がいない", "proxy": []}
    front = sorted([u for u, v in known.items() if v < 0.25], key=lambda u: known[u])
    bias = "front" if len(front) <= 1 else "mid" if len(front) == 2 else "back"
    fits = {}
    for u, v in known.items():
        v4 = pct4.get(u)
        eff = v if v4 is None or pd.isna(v4) else (v + float(v4)) / 2
        if bias == "mid":
            fits[u] = 0
        elif bias == "front":                       # 前が残りやすい: 前めにつけて最終コーナーでも前にいる馬が向く
            fits[u] = 1 if (v < 0.35 and eff < 0.5) else -1 if eff > 0.65 else 0
        else:                                       # 差しが届きやすい: 後ろから運んで、最終コーナーでも前すぎない馬が向く
            fits[u] = 1 if (eff >= 0.5 and v >= 0.45) else -1 if v < 0.25 else 0
    cover = len(known) / max(n, 1)
    why = None
    if cover < 0.6:
        why = f"脚質のデータがある馬が{len(known)}/{n}頭と少ない"
    elif bias == "mid":
        why = "前に行く馬が2頭で、ペースが平均的"
    elif not any(f > 0 for f in fits.values()):
        why = "展開に向く馬がいない"
    return {"bias": bias, "pct": known, "pct4": {u: float(v) for u, v in pct4.items() if v is not None and pd.notna(v)},
            "fits": fits, "front": front, "style_ok": sorted(known), "difficult": why is not None, "why": why,
            "proxy": sorted(int(r.um) for r in x.itertuples() if r.horse_key in proxy and int(r.um) in known)}


def flow_text(x, prof, ab, surf, dist, going, picks, mode):
    """展開予想の文章。前に行く馬の数 → ペース → 買い目の馬が向くか(最初と最終コーナーの位置、能力指数)"""
    nm = dict(zip(x["um"].astype(int), x["name"]))
    if prof["bias"] is None:
        return "脚質のデータが足りず、展開は予想できません(初出走の馬が多い、または位置取りの記録がない)。"
    ff = "、".join(f"{u}番{nm[u]}" for u in prof["front"][:5]) if prof["front"] else "なし"
    pace = {"front": f"前に行きたい馬は{len(prof['front'])}頭と少なく、楽なペース(スロー寄り)。前の馬が残りやすい",
            "mid": "前に行きたい馬は2頭で、平均的なペース。位置取りの差は出にくい",
            "back": f"前に行きたい馬が{len(prof['front'])}頭と多く、前が競り合うハイペース寄り。差し・追い込みが届きやすい"}[prof["bias"]]
    t = f"{surf}{int(dist)}m(馬場{going or '不明'})。最初のコーナーで前めにいた馬: {ff}。{pace}。"
    if prof.get("proxy"):
        t += f" ※{len(prof['proxy'])}頭は最初のコーナーの記録がなく、最終コーナーでの位置で代用している。"
    if prof["difficult"]:
        t += f" ただし展開が読みにくいレース({prof['why']})。展開に関係なく、能力指数が高い馬を本命にする。"

    def lab(v):
        return "逃げ・先行" if v < 0.25 else "好位" if v < 0.5 else "中団" if v < 0.75 else "後方"
    for u in picks:
        v = prof["pct"].get(u)
        if v is None:
            t += f" {u}番{nm.get(u, '')}は脚質のデータなし(買い目には入れない)。"
            continue
        f = prof["fits"].get(u, 0)
        v4 = prof["pct4"].get(u)
        t += (f" {u}番{nm.get(u, '')}は「{lab(v)}」タイプ(最初のコーナーで上位{v * 100:.0f}%" + (f"、最終コーナーで上位{v4 * 100:.0f}%" if v4 is not None else "") +
              f")で、この展開では{'向く' if f > 0 else '向きにくい' if f < 0 else '有利不利は小さい'}。能力指数{ab.get(u, float('nan')):.0f}。")
    return t


# ---------------------------------------------------------------- 買い目の選び方
def _kelly(c):
    c["f"] = ((c["prob"] * c["ofin"] - 1) / (c["ofin"] - 1)).clip(lower=0)
    return c


def plan_race(cands, prof, ab, min_ev, axis=None, min_fit=None):
    """そのレースの買い目を決める。
    返り値 dict: mode('flow' 展開と能力指数で選んだ / 'ev' 展開に向く候補がなく期待値を優先 / 'none' 買える候補なし), honmei, pts(買い目のリスト。先頭が本命), note
    axis: 軸の馬を指定(直前の提案用)。min_fit: 軸に必要な展開の適性(1なら『向く』馬だけ)"""
    out = {"mode": "none", "honmei": None, "pts": [], "note": "", "order": [], "partners": []}
    if cands is None or cands.empty:
        out["note"] = "買える候補がない(オッズが取得できていない)"
        return out
    ok_set = set(prof.get("style_ok") or [])
    c = cands.copy()
    c = c[[all(int(u) in ok_set for u in str(k).split("-")) for k in c["combo"]]]       # 脚質データのない馬を含む買い目は除く
    c = c[c["bet_type"].isin(config.BET_TYPES)]
    if c.empty:
        out["note"] = "脚質のデータがある馬を軸にした買い目の候補がない"
        return out
    c = _kelly(c)
    fits = prof.get("fits", {})
    horses = [u for u in sorted(ok_set) if u in ab]               # 脚質も能力指数もある馬
    if prof.get("difficult"):
        order = sorted(horses, key=lambda u: -ab[u])
    else:
        order = sorted([u for u in horses if fits.get(u, 0) > 0], key=lambda u: -ab[u])
    if axis is not None:
        order = [axis] if (axis in horses or axis in ok_set) else []
        if min_fit is not None:
            order = [u for u in order if fits.get(u, 0) >= min_fit]
    order = order[:3]
    out["order"] = order

    def partners(h):
        p = [u for u in horses if u != h and (prof.get("difficult") or fits.get(u, 0) >= 0)]
        return sorted(p, key=lambda u: -ab[u])[:4]

    for h in order:
        P = partners(h)
        keys = {str(h)} | {"-".join(map(str, sorted((h, p)))) for p in P}
        o = c[c["combo"].isin(keys) & (c["ev"] >= min_ev)]
        o = o[(o["bet_type"].isin(["tan", "fuku"]) & (o["combo"] == str(h))) | (o["bet_type"].isin(["umaren", "wide"]) & o["combo"].str.contains("-"))]
        # 馬連・ワイドは最大3点。3点を超える候補になるなら、本命の単勝か複勝だけにする
        for bt in ("umaren", "wide"):
            if (o["bet_type"] == bt).sum() > 3:
                o = o[o["bet_type"] != bt]
        if o.empty:
            continue
        o = o.sort_values("f", ascending=False)
        main = o.iloc[0].to_dict()
        pts = [main]
        if main["bet_type"] in ("umaren", "wide"):
            same = o[(o["bet_type"] == main["bet_type"])].iloc[1:]
            for r in same.to_dict("records"):
                if len(pts) < config.MAX_POINTS_PER_RACE:
                    pts.append(r)
        seen = {p["bet_type"] for p in pts}
        for r in o.to_dict("records"):
            if len(pts) >= config.MAX_POINTS_PER_RACE:
                break
            if r["bet_type"] not in seen:
                pts.append(r)
                seen.add(r["bet_type"])
        for p in pts:
            p["axis"] = h
        main["alts"] = [r for r in o.to_dict("records") if not (r["bet_type"] == main["bet_type"] and r["combo"] == main["combo"])][:8]
        out.update(mode="flow", honmei=h, pts=pts, partners=P, main=main,
                   note=("展開が読みにくいレースなので、能力指数が最も高い馬を本命にした" if prof.get("difficult") else "展開に向く馬の中で、能力指数が最も高い馬を本命にした"))
        return out
    if axis is not None:
        out["note"] = "軸の馬を含み、展開に向く買い目で期待値の基準を満たすものがない"
        return out
    # 展開に向く候補がない(または期待値の基準に届かない) → 期待値を優先(脚質データがある馬だけ)
    e = c[c["ev"] >= min_ev].sort_values("f", ascending=False)
    if e.empty:
        out["note"] = "期待値の基準に届く買い目がない"
        return out
    main = e.iloc[0].to_dict()
    pts, seen = [main], {main["bet_type"]}
    for r in e.iloc[1:].to_dict("records"):
        if len(pts) >= config.MAX_POINTS_PER_RACE:
            break
        if r["bet_type"] not in seen:
            pts.append(r)
            seen.add(r["bet_type"])
    main["alts"] = [r for r in e.to_dict("records") if not (r["bet_type"] == main["bet_type"] and r["combo"] == main["combo"])][:8]
    out.update(mode="ev", honmei=None, pts=pts, main=main,
               note="展開に向く候補がない(または期待値の基準に届かない)ため、期待値を優先して選んだ(脚質のデータがある馬だけ)")
    return out


# ---------------------------------------------------------------- 信頼度
def reliability(plan, cands, prof, ab, n_horses):
    """レースの信頼度 0〜100 と内訳。買える買い目の本命の1点で見る。買える買い目が無ければ(期待値の基準に届かない)Bを上限にする"""
    parts = {}
    main = plan.get("main") if plan.get("pts") else None
    buyable = main is not None
    if main is None and cands is not None and len(cands):
        ok_set = set(prof.get("style_ok") or [])
        c = cands[[all(int(u) in ok_set for u in str(k).split("-")) for k in cands["combo"]]]
        c = c[c["bet_type"].isin(config.BET_TYPES)]
        if len(c):
            main = c.sort_values("ev", ascending=False).iloc[0].to_dict()
    if main is None:
        return 0.0, {"的中の見込み": 0, "期待値の余裕": 0, "展開の確かさ": 0, "能力の抜け": 0, "データ": 0}, False
    parts["的中の見込み"] = min(float(main["prob"]) / 0.45, 1.0) * 35
    parts["期待値の余裕"] = min(max(float(main["ev"]) - 1.0, 0) / 0.4, 1.0) * 20
    h = plan.get("honmei")
    fits = prof.get("fits", {})
    if plan["mode"] == "ev":
        flow = 3.0
    elif prof.get("difficult"):
        flow = 6.0
    elif h is not None and fits.get(h, 0) > 0:
        flow = 20.0 if prof.get("bias") in ("front", "back") else 10.0
    else:
        flow = 3.0
    parts["展開の確かさ"] = flow
    if h is not None and h in ab:
        others = sorted([v for u, v in ab.items() if u != h], reverse=True)
        gap = ab[h] - (others[0] if others else 50)
        parts["能力の抜け"] = min(max(gap, 0) / 15, 1.0) * 8 + min(max(ab[h] - 50, 0) / 25, 1.0) * 7
    else:
        parts["能力の抜け"] = 0.0
    parts["データ"] = min(len(prof.get("style_ok") or []) / max(n_horses, 1), 1.0) * 10
    score = float(sum(parts.values()))
    if not buyable:
        score = min(score, 59.0)
    return score, {k: round(v, 1) for k, v in parts.items()}, buyable
