# -*- coding: utf-8 -*-
"""未来レースの予想(1レースでも、まとめて複数でも)

  python predict_future.py --race "https://race.netkeiba.com/race/shutuba.html?race_id=202609050811"
  python predict_future.py --race 202609050811 --set going=稍重 class_rank=5 prize_1=60000000
  python predict_future.py --race 202609050811 --entries-csv my_entries.csv --odds-csv my_odds.csv --no-fetch

出力: 各馬の予想タイム・勝率・3着内率 / 連系の上位組 / 推奨買い目と金額 → ledger/ に記録(結果確定後 settle.py が回収)
"""
import argparse
import json
import logging
import sys
import unicodedata

import joblib
import numpy as np
import pandas as pd

import config
import data_loader
import ledger
import models
import names
import odds_track
import diagnosis
import strategy
import winmodel
import netkeiba
import pedigree
import graded_races
import mapchart
import harmonize
import abilitymodel
import marks
import preprocess

log = logging.getLogger("keiba")
CLASS_RANK = [("新馬", 0), ("未勝利", 1), ("1勝", 2), ("500万", 2), ("2勝", 3), ("1000万", 3), ("3勝", 4), ("1600万", 4),
              ("オープン", 5), ("OP", 5), ("(L)", 5), ("(G3)", 6), ("(GIII)", 6), ("(G2)", 7), ("(GII)", 7), ("(G1)", 8), ("(GI)", 8)]
GRADE_RANK = {"L": 5, "GIII": 6, "GII": 7, "GI": 8}
RACE_NUM = ["distance", "wt_base", "prize_1", "kaisai_day", "race_no", "age_min", "age_up", "fillies_only",
            "wt_type_handicap", "class_rank"]


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_rows(info, horses, over):
    info = {**info, **over}
    for k in RACE_NUM:
        if k in info:
            info[k] = pd.to_numeric(info[k], errors="coerce")
    rid = str(info["race_id"])
    n = len(horses)
    d = pd.DataFrame(horses)
    for k, v in info.items():
        if k not in d.columns and k not in ("going_note", "weather_forecast"):   # 表示用(学習の列にはしない)
            d[k] = v
    d["race_id"] = rid
    d["date"] = pd.to_datetime(info.get("date") or pd.Timestamp.today().normalize())
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["field_size"] = n
    d["name"] = d["name"].map(lambda s: unicodedata.normalize("NFKC", str(s)))
    d["birth_year_est"] = d["year"] - d["age"]
    d["horse_key"] = d["name"] + "_" + d["birth_year_est"].astype(int).astype(str)
    if "odds" in d and d["odds"].notna().any():
        d["popularity"] = d["odds"].rank(method="min")
    else:
        d["odds"], d["popularity"] = np.nan, np.nan
    if "class_rank" not in info or pd.isna(info.get("class_rank")):
        txt = str(info.get("class_text", "")) + str(info.get("race_name", "")) + "(" + str(info.get("grade", "")) + ")"
        cr = next((v for k, v in CLASS_RANK if k in txt), np.nan)
        gl_ = graded_races.lookup(info.get("race_name", ""))
        if gl_:
            cr = {"G1": 8, "G2": 7, "G3": 6}[gl_]
        elif info.get("grade") == "L":
            cr = 5
        elif cr in (6, 7, 8):
            cr = 5                      # 一覧に無いレースは重賞として扱わない(オープン止まり)
        d["class_rank"] = cr
    d["age_up"] = d.get("age_up", pd.Series(1 if "以上" in str(info.get("class_text", "")) else 0, index=d.index))
    d["fillies_only"] = 1 if "牝" in str(info.get("class_text", "")) else 0
    d["is_jump"] = 0
    for c in ("time_sec", "finish_rank"):
        if c not in d:
            d[c] = np.nan
    for c in ("blinker", "mark_glyph"):
        if c not in d:
            d[c] = 0
    if "grade" not in d:
        d["grade"] = np.nan
    return d


def load_models():
    out = []
    for name in models.MODEL_NAMES:
        p = config.OUTPUT_DIR / models.out_name(name) / "model.joblib"
        if not p.exists():
            raise FileNotFoundError(f"{p} がありません。先に python train_model.py を実行して、models/ を作ってください")
        out.append((name, joblib.load(p)))
    return out


def sigma_ref():
    p = config.OUTPUT_DIR / "comparison.csv"
    if p.exists():
        c = pd.read_csv(p, index_col=0)
        if "simple_average" in c.index and "rmse_within_race" in c.columns:
            return float(c.loc["simple_average", "rmse_within_race"])
    return 1.2


def simulate(pred, sigma, n_sim, seed):
    rng = np.random.default_rng(seed)
    t = pred[None, :] + sigma * rng.standard_normal((n_sim, len(pred)))
    return np.argsort(t, axis=1)[:, :3]


def pl_top3(pw, n_sim, seed):
    """各馬の勝率 pw を強さとする Plackett-Luce(Harville)で、上位3頭を n_sim 回シミュレーション(Gumbel法)"""
    rng = np.random.default_rng(seed)
    k = np.log(np.clip(pw, 1e-6, None))[None, :] + rng.gumbel(size=(n_sim, len(pw)))
    return np.argsort(-k, axis=1)[:, :3]


def probabilities(top3, n):
    ns = len(top3)
    win = np.bincount(top3[:, 0], minlength=n) / ns
    top3p = np.bincount(top3.ravel(), minlength=n) / ns

    def cnt(keys):
        u, c = np.unique(keys, return_counts=True, axis=0)
        return {tuple(int(x) for x in k): v / ns for k, v in zip(u, c)}
    umaren = cnt(np.sort(top3[:, :2], axis=1))
    wide = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for k, v in cnt(np.sort(top3[:, [a, b]], axis=1)).items():
            wide[k] = wide.get(k, 0) + v
    return win, top3p, umaren, wide, cnt(np.sort(top3, axis=1))


def recommend(cands, bankroll):
    """EV≥閾値の買い目を、ケリー基準の一部で金額化。1レースの総額上限あり"""
    c = cands[cands["ev"] >= config.EV_THRESHOLD].sort_values("ev", ascending=False).copy()
    if c.empty:
        return c
    f = ((c["prob"] * c["odds"] - 1) / (c["odds"] - 1)).clip(lower=0) * config.KELLY_FRACTION
    c["stake"] = (np.minimum(f, config.MAX_BET_FRACTION) * bankroll / 100).round().astype(int) * 100
    c = c[c["stake"] >= config.MIN_BET]
    cap = bankroll * config.RACE_BUDGET_FRACTION
    if len(c) and c["stake"].sum() > cap:
        c["stake"] = (c["stake"] * cap / c["stake"].sum() / 100).round().astype(int) * 100
        c = c[c["stake"] >= config.MIN_BET]
    return c


def best_for(cands, min_ev, force=False):
    """そのレースの買い目を1点選ぶ。期待値がmin_ev以上の候補のうち、ケリー基準の賭け率(期待値とあたりやすさのバランス)が最大の1点。
    force=Trueのとき(重賞)は、基準に届かなくても期待値が最も高い1点を選ぶ。選べなければNone"""
    if cands is None or cands.empty:
        return None
    c = cands.copy()
    c["f"] = ((c["prob"] * c["ofin"] - 1) / (c["ofin"] - 1)).clip(lower=0)
    if "fok" not in c:
        c["fok"], c["fsum"] = True, 0
    if config.FLOW_HARD:
        gate = c["fok"]                                                  # 従来: 展開に向かない買い目は買わない
        c["score"] = c["f"] * (1 + 0.15 * c["fsum"].clip(lower=0))
    else:
        # 展開は『足し引き』: 向く馬を含めば少し優先、向きにくい馬を含めば割り引く(外さない)
        gate = pd.Series(True, index=c.index)
        c["score"] = c["f"] * (1 + 0.1 * c["fsum"].clip(-2, 3)) * np.where(c["fmin"] < 0, 0.8, 1.0)
    ok = c[(c["ev"] >= min_ev) & gate].sort_values("score", ascending=False)
    if ok.empty:
        if not force:
            return None
        ok = c[(c["ev"] >= 1.0) & (c["fmin"] >= 0)].sort_values("score", ascending=False) if "fmin" in c else c[c["ev"] >= 1.0]
        if ok.empty:
            ok = c[c["ev"] >= 1.0].sort_values("score", ascending=False)
        if ok.empty:
            ok = c.sort_values("ev", ascending=False)
    top = ok.iloc[0].to_dict()
    ok2 = c[(c["ev"] >= config.EV_THRESHOLD) & gate].sort_values("score", ascending=False)
    top["alts"] = [r for r in ok2.to_dict("records") if not (r["bet_type"] == top["bet_type"] and r["combo"] == top["combo"])][:8]
    return top


def pick_points(top):
    """主軸の1点に、券種の違う候補を足して、1レース最大MAX_POINTS_PER_RACE点にする(期待値が基準以上のものだけ)"""
    if top.get("pts"):
        return top["pts"]
    pts = [top]
    alts = [a for a in (top.get("alts") or []) if a["ev"] >= config.EV_THRESHOLD]
    seen = {top["bet_type"]}
    for a in alts:
        if len(pts) >= config.MAX_POINTS_PER_RACE:
            break
        if a["bet_type"] not in seen:
            pts.append(a)
            seen.add(a["bet_type"])
    for a in alts:
        if len(pts) >= config.MAX_POINTS_PER_RACE:
            break
        if a not in pts:
            pts.append(a)
    return pts


def race_raw(pts, bank, mult=1.0):
    """1レースの合計金額(ケリー基準の一部を点ごとに足す。信頼度がSのレースは大きく、Aは標準。1点・1レースの上限あり)"""
    t = sum(max(min(q["f"] * config.KELLY_FRACTION, config.MAX_BET_FRACTION) * bank, config.MIN_BET) for q in pts) * mult
    return max(min(t, config.RACE_BUDGET_FRACTION * bank * max(mult, 1.0)), config.MIN_BET * len(pts))


def split_race(total, pts):
    """合計金額を点ごとに分ける(あたりやすさと期待値のバランスを示すケリーの賭け率に比例、最低100円)。返り値: [(点, 金額)]"""
    units = int(total // 100)
    pts = list(pts)
    while len(pts) > max(units, 1):
        pts.pop()
    w = np.array([max(q["f"], 1e-6) for q in pts], float)
    base = np.ones(len(pts), int)
    rest = units - len(pts)
    if rest > 0:
        share = w / w.sum() * rest
        add = np.floor(share).astype(int)
        left = rest - add.sum()
        for i in np.argsort(-(share - add))[:left]:
            add[i] += 1
        base = base + add
    return [(q, int(u) * 100) for q, u in zip(pts, base)]


def day_stakes(sel, bank, budget=None):
    """選んだレースの合計金額: 1日の上限(DAY_BUDGET)に収まるよう按分する。100円単位"""
    raw = [race_raw(p["pts"], bank, p.get("mult", 1.0)) for p in sel]
    budget = config.DAY_BUDGET if budget is None else budget
    tot = sum(raw)
    if tot > budget:
        raw = [r * budget / max(tot, 1) for r in raw]
    mn = [config.MIN_BET * len(p["pts"]) for p in sel]
    st = [max(int(r // 100) * 100, m) for r, m in zip(raw, mn)]
    while sum(st) > budget:
        i = max((k for k in range(len(st)) if st[k] > mn[k]), key=lambda k: st[k], default=None)
        if i is None:
            break
        st[i] -= 100
    return st


def select_day(pres, bank, max_races=None, budget=None):
    """1日の購入レースを決める。信頼度がSかAで、期待値の基準を満たす買い目があるレースだけ。信頼度の高い順に、最大MAX_RACES_PER_DAYレース・合計DAY_BUDGET円。
    信頼度がSのレースは、金額を大きくする"""
    max_races = config.MAX_RACES_PER_DAY if max_races is None else max_races
    elig = [p for p in pres if p.get("plan") and p["plan"]["pts"] and p["grade"] in config.BUY_GRADES]
    sel = sorted(elig, key=lambda p: -p["score"])[:max_races]
    for p in sel:
        p["pts"] = p["plan"]["pts"]
        p["cand"] = p["pts"][0]
        p["mult"] = config.GRADE_MULT.get(p["grade"], 1.0)
    for p, s_ in zip(sel, day_stakes(sel, bank, budget)):
        p["stake"] = s_
        p["tickets"] = split_race(s_, p["pts"])
    return sel


STYLE = [(0.25, "逃げ・先行"), (0.5, "好位"), (0.75, "中団"), (9, "後方")]


def running_style(hist, keys, col="pos_pct_c1"):
    """各馬の脚質: 過去5走の最初のコーナー(col=pos_pct_c4なら最終コーナー)での位置(0に近いほど前)の平均"""
    if col not in hist.columns:
        return {}
    h = hist[hist["horse_key"].isin(set(keys))].sort_values("date")
    h = h.dropna(subset=[col]).groupby("horse_key").tail(5)
    return h.groupby("horse_key")[col].mean().to_dict()


def flow_profile(x, sty):
    """展開の読み: 先行したい馬の数からペースを見て、各馬がその展開に向くか(+1向く/0どちらでもない/-1向きにくい)を出す"""
    pct = {int(r.um): sty.get(r.horse_key) for r in x.itertuples()}
    known = {u: float(v) for u, v in pct.items() if v is not None and pd.notna(v)}
    if not known:
        return {"bias": None, "pct": {}, "fits": {}, "front": []}
    front = sorted([u for u, v in known.items() if v < 0.25], key=lambda u: known[u])
    bias = "front" if len(front) <= 1 else "mid" if len(front) == 2 else "back"
    fits = {}
    for u in pct:
        v = known.get(u)
        if v is None or bias == "mid":
            fits[u] = 0
        elif bias == "front":
            fits[u] = 1 if v < 0.35 else -1 if v > 0.65 else 0
        else:
            fits[u] = 1 if v >= 0.55 else -1 if v < 0.25 else 0
    return {"bias": bias, "pct": known, "fits": fits, "front": front}


def flow_text(x, prof, surf, dist, going, picks):
    """展開予想の文章。買い目の馬がこの展開に向くかも書く"""
    if prof["bias"] is None:
        return "脚質のデータが足りず、展開は予想できません(初出走の馬が多い、または位置取りの記録がない)。"
    nm = dict(zip(x["um"].astype(int), x["name"]))
    ff = "、".join(f"{u}番{nm[u]}" for u in prof["front"][:4]) if prof["front"] else "なし"
    pace = {"front": "先行争いは起きにくく、楽なペース(スロー寄り)。前の馬が残りやすい",
            "mid": "平均的なペース。位置取りの差は出にくい",
            "back": "先行したい馬が多く、前が競り合うハイペース寄り。差し・追い込みが届きやすい"}[prof["bias"]]
    t = f"{surf}{int(dist)}m(馬場{going or '不明'})。前に行く馬(最初のコーナーで前め): {ff}。{pace}。"
    def lab(v):
        return next(n for th, n in STYLE if v < th)
    for u in picks:
        v = prof["pct"].get(u)
        if v is None:
            t += f" {u}番{nm.get(u, '')}は脚質のデータなし。"
            continue
        f = prof["fits"].get(u, 0)
        t += f" {u}番{nm.get(u, '')}は「{lab(v)}」タイプ(平均で最初のコーナー上位{v * 100:.0f}%)で、この展開では{'向く' if f > 0 else '向きにくい' if f < 0 else '有利不利は小さい'}。"
    return t


def odds_text(x, odds, cands):
    """オッズの分析: 市場の人気とモデルの予想の違い、馬券の種類ごとの最大期待値"""
    xs = x.sort_values("pred_rank")
    mk = x.sort_values("odds").head(3)
    mod = xs.head(3)
    same = len(set(mk["um"]) & set(mod["um"]))
    t = f"市場の1〜3番人気は{'・'.join(str(int(u)) for u in mk['um'])}番、モデルの予想上位3頭は{'・'.join(str(int(u)) for u in mod['um'])}番(重なり{same}頭)。"
    parts = []
    for r in mod.itertuples():
        s = f"{int(r.um)}番 単勝{r.odds:g}倍(市場{100 / r.odds:.1f}%→モデル{r.p_win * 100:.1f}%)"
        fo = odds.get("fuku", {}).get(str(int(r.um)))
        if fo:
            s += f"、複勝{fo:g}倍(市場{100 / fo:.1f}%→モデル{r.p_top3 * 100:.1f}%)"
        parts.append(s)
    t += " " + " / ".join(parts) + "。"
    if cands is not None and len(cands):
        best = cands.sort_values("ev", ascending=False).groupby("bet_type").head(1)
        t += " 馬券の種類ごとの最大期待値: " + "、".join(f"{BTJ[r.bet_type]} {r.combo}(オッズ{r.odds:g}倍・期待値{r.ev:.2f})" for r in best.itertuples()) + "。"
    return t


def horse_note(r):
    """1頭ぶんの根拠(予想順位・人気・過去成績・騎手)を短い文にする"""
    t = [f"{int(r['um'])}番{r['name']}: 予想{int(r['pred_rank'])}位"]
    if pd.notna(r.get("popularity")) and pd.notna(r.get("odds")):
        t.append(f"{int(r['popularity'])}番人気(単勝{r['odds']:g}倍)")
    if pd.notna(r.get("h_n")) and r["h_n"] > 0:
        s = f"過去{int(r['h_n'])}走"
        if pd.notna(r.get("h_z3")):
            s += f"、直近3走の速さ指数{r['h_z3']:+.1f}"
        if pd.notna(r.get("h_last_fin")):
            s += f"、前走は上位{r['h_last_fin'] * 100:.0f}%"
        t.append(s)
    else:
        t.append("過去成績なし(初出走か照合できず)")
    if pd.notna(r.get("j_win")):
        t.append(f"騎手の勝率{r['j_win'] * 100:.0f}%")
    return "、".join(t)


def bet_reason(row, xi, bank, ctx):
    """買い目の理由。5項目: 候補の馬券 / オッズの分析 / 展開の予想 / 買う理由 / 金額。見出しごとに改行して保存する"""
    pl, ab, prof = ctx["plan"], ctx["ab"], ctx["prof"]
    what = {"tan": "1着になる", "fuku": "3着以内に入る", "umaren": "この2頭が1・2着になる", "wide": "この2頭が3着以内に入る",
            "sanrenpuku": "この3頭が1〜3着になる"}[row["bet_type"]]
    ums = [int(u) for u in str(row["combo"]).split("-")]
    of = row.get("ofin") or row["odds"]
    mk = 100.0 / of
    nm = lambda u: f"{u}番{xi.loc[u]['name']}" if u in xi.index else f"{u}番"
    def fitw(u):
        f = prof["fits"].get(u)
        return "展開に向く" if f and f > 0 else "展開に向きにくい" if f and f < 0 else "展開の有利不利は小さい" if f == 0 else "脚質データなし"
    # 候補の馬券
    h = pl.get("honmei")
    cand = ""
    if h is not None:
        cand += f"本命は{nm(h)}(能力指数{ab.get(h, float('nan')):.0f}、{fitw(h)}、予想{int(xi.loc[h]['pred_rank'])}位)。"
    cand += f" 本命の買い目: {BTJ[row['bet_type']]} {row['combo']}(確率{row['prob'] * 100:.1f}%、いま{row['odds']:g}倍→最終予想{of:.1f}倍、期待値{row['ev']:.2f})。"
    others = [q for q in pl["pts"][1:]] + [a for a in (row.get("alts") or []) if not any(a["bet_type"] == q["bet_type"] and a["combo"] == q["combo"] for q in pl["pts"])]
    if others:
        def one(a):
            us = [int(u) for u in str(a["combo"]).split("-")]
            return (f"{BTJ[a['bet_type']]} {a['combo']}(確率{a['prob'] * 100:.1f}%、{a['odds']:g}→{a.get('ofin', a['odds']):.1f}倍、期待値{a['ev']:.2f}、"
                    + "・".join(f"{u}番能力指数{ab.get(u, float('nan')):.0f}" for u in us) + ")")
        cand += " 他の候補(展開に向き、脚質のデータがあり、期待値の基準を満たすもの): " + "、".join(one(a) for a in others[:6]) + "。"
        cand += f" 馬連・ワイドは最大3点まで。候補が3点を超えるときは本命の単勝か複勝だけにする。このレースは{len(pl['pts'])}点を買う。"
    parts = ["【候補の馬券】" + cand]
    od = ctx["odds_text"] + ((" 【オッズの推移と最終オッズ予想】" + ctx["trend"]) if ctx.get("trend") else "")
    parts.append("【オッズの分析】" + od)
    parts.append("【展開の予想】" + ctx["flow"])
    notes = [horse_note(xi.loc[u]) for u in ums if u in xi.index]
    why = (f"信頼度{ctx['grade']}({ctx['score']:.0f}点。内訳: " + "、".join(f"{k}{v:g}" for k, v in ctx["parts"].items()) + ")。"
           f" {BTJ[row['bet_type']]} {row['combo']}は{what}確率をモデルが{row['prob'] * 100:.1f}%と推定。いまのオッズ{row['odds']:g}倍、締切時は{of:.1f}倍と予想"
           f"(市場の確率{mk:.1f}%)。確率×最終オッズ予想の期待値は{row['ev']:.2f}(基準{config.EV_THRESHOLD}以上)。")
    why += " " + pl["note"] + "。"
    why += f" この日の{ctx['day_rank']}番目に信頼度が高いレース(1日{config.MAX_RACES_PER_DAY}レースまで)。"
    parts.append("【買う理由】" + why + (" 根拠: " + " / ".join(notes) + "。" if notes else ""))
    n = ctx.get("n_points", 1)
    mu = ctx.get("mult", 1.0)
    parts.append(f"【金額】ケリー基準の{config.KELLY_FRACTION:g}倍を基本に、信頼度{ctx['grade']}のレースなので" + (f"金額を標準の{mu:g}倍に大きくし" if mu > 1 else "標準の金額にし") +
                 f"、1日の上限{config.DAY_BUDGET:,}円・{config.MAX_RACES_PER_DAY}レースに収まるよう按分。"
                 f"このレースは{n}点・合計{int(ctx.get('race_total', row['stake'])):,}円で、この1点は{int(row['stake']):,}円(この日の購入は{ctx['day_n']}レース・合計{ctx['day_total']:,}円)。")
    return "\n".join(parts)


def extra_reason(row, main, xi, k):
    """追加の点(2点目以降)の理由: 主軸との役割の違いを書く"""
    what = {"tan": "1着", "fuku": "3着以内", "umaren": "1・2着", "wide": "ともに3着以内", "sanrenpuku": "1〜3着"}[row["bet_type"]]
    role = "主軸より当たりやすく、的中の取りこぼしを減らす保険" if row["prob"] >= main["prob"] else "主軸より当たりにくいが配当が高く、当たったときの回収を厚くする狙い"
    ums = [int(u) for u in str(row["combo"]).split("-")]
    notes = [horse_note(xi.loc[u]) for u in ums if u in xi.index]
    of = row.get("ofin") or row["odds"]
    t = (f"【追加の1点】{BTJ[row['bet_type']]} {row['combo']}。{what}になる確率をモデルは{row['prob'] * 100:.1f}%と推定、いま{row['odds']:g}倍→最終予想{of:.1f}倍で期待値{row['ev']:.2f}。"
         f" 役割: {role}(主軸は{BTJ[main['bet_type']]} {main['combo']})。")
    if notes:
        t += " 根拠: " + " / ".join(notes) + "。"
    return t


BTJ = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}
_HIST = {}


def get_history():
    """過去データ(台帳の確定レース含む)。同じ実行内では1回だけ読む"""
    if "h" not in _HIST:
        _HIST["h"] = preprocess.filter_rows(data_loader.load_data())
        _HIST["maps"] = names.build_maps(_HIST["h"])
    return _HIST["h"], _HIST["maps"]


def _tan_odds_from_horses(horses, odds):
    if "tan" not in odds:
        t = {str(h["um"]): float(h["odds"]) for h in horses if pd.notna(h.get("odds")) and float(h["odds"]) > 0}
        if t:
            odds["tan"] = t
    if "tan" in odds:
        for h in horses:
            h["odds"] = odds["tan"].get(str(h["um"]), h.get("odds"))
    return odds


def grade_label(info, x):
    """G1/G2/G3(重賞でなければ空)。graded_races.py の一覧にあるレース名だけを重賞とする"""
    return graded_races.lookup(info.get("race_name", ""))


def graded_race(info, x):
    return bool(grade_label(info, x))



def make_ifbuy(p, why):
    """見送るレースの『もし買うなら』: 本命の馬と買う馬券、その理由(期待値の基準は問わない)"""
    pl = p["plan0"]
    if not pl.get("pts"):
        return None
    t = dict(pl["main"])
    fi = p["finfo"].get((t["bet_type"], t["combo"]))
    ctx = {"graded": p["graded"], "day_rank": 0, "plan": pl, "grade": p["grade"], "score": p["score"], "parts": p["parts"], "ab": p["ab"], "prof": p["prof"],
           "mult": 1.0, "odds_text": odds_text(p["x"], p["odds"], p["cands"]),
           "trend": odds_track.trend_text(fi[0], t["odds"], t["ofin"], fi[1]) if fi else "", "day_n": 0, "day_total": 0, "race_total": config.MIN_BET, "n_points": 1,
           "flow": strategy.flow_text(p["x"], p["prof"], p["ab"], p["surf"], p["dist"], p["going"],
                                      sorted({int(u) for q in pl["pts"][:1] for u in str(q["combo"]).split("-")}), pl["mode"], pg=p.get("pace_g"))}
    full = bet_reason({**t, "stake": config.MIN_BET}, p["xi"], 0, ctx)
    keep = [ln for ln in full.split("\n") if ln.startswith(("【候補の馬券】", "【オッズの分析】", "【展開の予想】"))]
    h = pl["honmei"]
    nm = p["xi"].loc[h]["name"] if h in p["xi"].index else ""
    keep.append(f"【もし買うなら】本命は{h}番{nm}(能力指数{p['ab'].get(h, float('nan')):.0f})。{BTJ[t['bet_type']]} {t['combo']}を買う"
                f"(確率{t['prob'] * 100:.1f}%、いま{t['odds']:g}倍→最終予想{t['ofin']:.1f}倍、期待値{t['ev']:.2f})。信頼度{p['grade']}({p['score']:.0f}点)。")
    keep.append("【見送る理由】" + why)
    return {"ticket": t, "reason": "\n".join(keep), "horse": int(h), "name": nm, "why": why}


def skip_reason(p, n_races=None):
    t = p["plan0"]["pts"][0] if p["plan0"].get("pts") else None
    ev = f"(この買い目の期待値は{t['ev']:.2f}で、基準{config.EV_THRESHOLD}に" + ("届かない)" if t["ev"] < config.EV_THRESHOLD else "届いている)") if t else ""
    if p["grade"] not in config.BUY_GRADES:
        return f"信頼度が{p['grade']}({p['score']:.0f}点)で、買うのはSとAだけ。{ev}"
    if not p["plan"]["pts"]:
        return p["plan"]["note"] + "。" + ev
    return f"信頼度は{p['grade']}だが、この日の購入枠({config.MAX_RACES_PER_DAY}レース・{config.DAY_BUDGET:,}円)の外になった。"


BET_JA = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}


def mark_race(abundle, allr_ab, x, info, rid, date_s, ptime, surf, dist, grade, odds_all=None):
    """オッズなしの各モデルの勝率から印・買い目を作り、ledger/marks.json に保存。予想の本文に足す行を返す"""
    xa = allr_ab[allr_ab["race_id"].astype(str) == rid].sort_values("um").reset_index(drop=True)
    pa, p3a, ea, ba = abilitymodel.predict_all(abundle, xa, blends=True)
    ua = xa["um"].astype(int).values
    um = x["um"].astype(int).values
    pos = {u: i for i, u in enumerate(ua)}
    if any(u not in pos for u in um):
        return []
    ix = np.array([pos[u] for u in um])
    pw, p3 = np.asarray(pa)[ix], np.asarray(p3a)[ix]
    each = {k: np.asarray(v)[ix] for k, v in ea.items()}
    blends = {k: np.asarray(v)[ix] for k, v in ba.items()}
    if np.isnan(pw).any():
        return []
    odds = x["odds"].astype(float).values if "odds" in x else np.full(len(x), np.nan)
    mk, mi = marks.assign(each, pw, odds)
    bl = marks.bets(um, mk)
    horses = []
    for i, u in enumerate(um):
        horses.append({"um": int(u), "name": str(x["name"].iloc[i]), "jockey": str(x["jockey"].iloc[i]).lstrip("▲△☆◇★") if pd.notna(x["jockey"].iloc[i]) else "",
                       "odds": None if not np.isfinite(odds[i]) else round(float(odds[i]), 1), "pop": mi["pop"][i], "rank": int(mi["order_rank"][i]),
                       "pw": round(float(pw[i]) * 100, 1), "p3": round(float(p3[i]) * 100, 1), "votes": int(mi["votes"][i]),
                       "pm": {k: round(float(v[i]) * 100, 1) for k, v in each.items()},
                       "pb": {k: round(float(v[i]) * 100, 1) for k, v in blends.items()},
                       "pm_rank": {k: int(r[i]) for k, r in mi["model_ranks"].items()}, "mark": mk[i],
                       "has_hist": bool(pd.notna(x["h_sf3"].iloc[i])) if "h_sf3" in x else None})
    cr = float(x["class_rank"].iloc[0]) if "class_rank" in x and pd.notna(x["class_rank"].iloc[0]) else None
    try:                                              # 穴の印(注目用。買い目には使わない)
        an = marks.ana(mi["model_ranks"]["lightgbm"], xa["h_sf3_rank"].values[ix], xa["unlucky_p1"].values[ix], mi["pop"], odds, cr, surf)
        for h, a in zip(horses, an):
            if a:
                h["ana"] = a
    except Exception as e:
        log.warning("穴の印の判定に失敗 %s: %s", rid, e)
    try:                                              # 印の理由(SHAP): 各馬の勝率を上げた・下げた特徴量
        import explain
        why = explain.race_reasons(abundle, xa)
        for i, h in enumerate(horses):
            h["why"] = why[ix[i]]
    except Exception as e:
        log.warning("印の理由の計算に失敗 %s: %s", rid, e)
    fb = None
    try:                                              # 固さ×ケリーの馬連1点(検証用・記録だけ)
        import firmbet
        fb = firmbet.decide(pw, um, odds, (odds_all or {}).get("umaren"), cr, surf)
    except Exception as e:
        log.warning("固さ×ケリーの判定に失敗 %s: %s", rid, e)
    mp = ledger.path("marks.json")
    try:
        mj = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    except Exception:
        mj = {}
    lim = (pd.Timestamp(date_s) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    mj = {k: v for k, v in mj.items() if str(v.get("date")) >= lim}
    mj[rid] = {"race_name": info.get("race_name", ""), "date": date_s, "venue": str(x["venue"].iloc[0]), "race_no": float(x["race_no"].iloc[0]),
               "post_time": ptime, "course": f"{surf}{int(dist)}m", "grade": grade, "scheme": "votes", "models": list(each.keys()), "blends": list(blends.keys()), "blend_main": abundle.get("blend_main", "weighted_average"),
               "blend_w": {k: round(float(v), 2) for k, v in abundle.get("blend_w", {"lightgbm": 1.0}).items()},
               "has_odds": bool(np.isfinite(odds).all()), "horses": horses, "bets": [{"type": b, "combo": c} for b, c in bl], "firm_bet": fb}
    mp.write_text(json.dumps(mj, ensure_ascii=False), encoding="utf-8")
    nm = {int(u): str(x["name"].iloc[i]) for i, u in enumerate(um)}
    order = sorted(range(len(um)), key=lambda i: marks.MARKS.index(mk[i]) if mk[i] else 99)
    txt = []
    for i in order:
        if not mk[i]:
            continue
        txt.append(f"{mk[i]}{um[i]} {nm[int(um[i])]}({mi['votes'][i]}/{mi['n_models']}票・勝率{pw[i] * 100:.1f}%)")
    out = ["\n【印】(オッズなしの3モデルのスタッキング(Ridge)の勝率順。票 = 各モデルで勝率3位以内に入った数)", " ".join(txt)]
    hole = [f"{h['um']} {h['name']}({h['pop']}番人気・{'、'.join(h['ana']['why'])})" for h in horses if h.get("ana", {}).get("on")]
    if hole:
        out.append("【穴】(注目用。買い目には使わない)" + " / ".join(hole))
    if bl:
        g = {}
        for b, c in bl:
            g.setdefault(b, []).append(c)
        out.append("【印からの買い目】(◎軸)" + " / ".join(f"{BET_JA[b]} {', '.join(cs)}" for b, cs in g.items()))
    if fb and fb.get("target"):
        if fb.get("buy"):
            out.append(f"【固さ×ケリー(検証用・記録のみ)】馬連 {fb['combo']} 1点  固さ{fb['firm']}% ・ 補正後の確率{fb['p']}% × オッズ{fb['odds']}({fb['odds_src']}) = 期待値{fb['ev']} ・ 1/4ケリーで資金の{fb['kelly'] * 100:.1f}%")
        else:
            out.append(f"【固さ×ケリー(検証用)】固さ{fb['firm']}%で対象だが、馬連 {fb['combo']} の期待値が1以下なので見送り" + (f"(期待値{fb['ev']})" if fb.get("ev") is not None else f"({fb.get('note', '')})"))
    return out


def analyze_batch(items, bankroll=None, want_pedigree=False, quiet=False, now=None):
    """items: [{'info','horses','odds','over'}...] → 各レースの予想を作って台帳に保存。結果のlistを返す"""
    hist, maps = get_history()
    futs = []
    for it in items:
        it["odds"] = _tan_odds_from_horses(it["horses"], it.get("odds") or {})
        info = {**it["info"], **(it.get("over") or {})}
        it["info"] = info
        f = build_rows(info, it["horses"], {})
        need = [c for c in ("distance", "surface", "venue", "date") if c not in f or f[c].isna().any()]
        if need:
            raise ValueError(f"{info['race_id']}: レース情報が不足 {need} (--set distance=2000 surface=芝 venue=中山 date=2026-12-06)")
        futs.append(data_loader.fix_class_rank(harmonize.fix(names.canon(f, maps), hist=hist)))
    fut = pd.concat(futs, ignore_index=True)
    allr = pd.concat([hist, fut], ignore_index=True)
    allr["date"] = pd.to_datetime(allr["date"])
    try:                                          # 7つの指数(サイトの参考欄だけ。印・買い目には使わない)
        from index_model import site as index_site
        index_site.save(allr, [it["info"]["race_id"] for it in items])
    except Exception as e:
        log.warning("7つの指数の作成に失敗: %s", e)
    allr = preprocess.add_features(allr.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True))
    wbundle = winmodel.load() if winmodel.exists() else None
    mods = [] if wbundle is not None else load_models()
    abundle, allr_ab = None, None
    if abilitymodel.exists():                     # オッズなしの能力モデル(印に使う)
        try:
            abundle = abilitymodel.load()
            abilitymodel.USE_MAP = bool(abundle.get("use_map"))
            allr_ab = abilitymodel.add_features(allr)
        except Exception as e:
            log.warning("能力モデル(印)の準備に失敗: %s", e)
            abundle = None
    if abundle is not None:                       # 加工入りモデルを並べて記録(比較用。印・買い目・サイトには使わない)
        try:
            import shadow
            shadow.record(allr_ab, abundle, items)
        except Exception as e:
            log.warning("加工入りモデルの記録に失敗: %s", e)
    sig0 = sigma_ref() if mods else 1.2
    stats = pedigree.sire_stats(hist)
    h2s = pedigree.horse_to_sire(hist)
    ped_df = pedigree.load_pedigree()
    try:
        import agari
        agari_rank_ = agari.rank_table()
    except Exception:
        agari_rank_ = None
    try:                                                      # 個別ラップ(推定)とテン指数・上がり指数(展開マップ用)
        import lap_est
        laps_ = lap_est.load_all().set_index(["race_id", "um"]).sort_index()
    except Exception as e:
        log.warning("個別ラップの読み込みに失敗(展開マップのラップ指数は出ません): %s", e)
        laps_ = None
    pace_g = {}
    try:                                                      # 馬場を加味した展開予想(ペース・前が残るか)
        import pace_going
        if pace_going.exists():
            pace_g = pace_going.predict(pace_going.load(), allr, [str(it["info"]["race_id"]) for it in items])
        else:
            log.info("馬場を加味した展開予想のモデルがまだありません(retrain か pacefit で作られます)")
    except Exception as e:
        log.warning("馬場を加味した展開予想に失敗: %s", e)
    prof = ledger.bankroll()[1]
    bank = bankroll if bankroll else config.INITIAL_BANKROLL + prof     # 未精算の購入額は引かない(全レース同じ資金で計算)
    results = []
    pres = []
    now = now or odds_track.now_jst()
    omodel = odds_track.calib_model()
    for it in items:
        info = it["info"]
        rid = str(info["race_id"])
        x = allr[allr["race_id"].astype(str) == rid].sort_values("um").reset_index(drop=True)
        if x.empty:
            continue
        use_win = wbundle is not None and x["odds"].notna().all() and (x["odds"] > 1.0).all()
        if use_win:
            x["pred_time"] = np.nan
        else:
            if not mods:
                mods = load_models()          # 勝率モデルは使えない(オッズ未取得など)ので、従来のタイムモデルで代用
            preds = []
            for name, bundle in mods:
                preds.append(models.predict(bundle["model"], bundle["encoder"].transform(x, bundle["mode"])))
            x["pred_time"] = np.mean(preds, axis=0)
        odds = it["odds"]
        # 血統(参考表示)
        if want_pedigree:
            rows = []
            for h in it["horses"]:
                nm = unicodedata.normalize("NFKC", h["name"])
                _hk = x.loc[x["um"] == h["um"], "horse_key"]
                if len(_hk) and len(ped_df) and ((ped_df["horse_key"] == _hk.iloc[0]) & ped_df["sire"].notna()).any():
                    continue                       # すでに血統を取得済み
                try:
                    p = netkeiba.fetch_pedigree(h.get("horse_id"))
                except Exception as e:
                    log.warning("  血統取得失敗 %s: %s", nm, e)
                    p = {}
                hk = x.loc[x["um"] == h["um"], "horse_key"]
                if len(hk):
                    rows.append({"horse_key": hk.iloc[0], "name": nm, "horse_id": h.get("horse_id"), **p})
            if rows:
                newp = pd.DataFrame(rows)
                ped_df = pd.concat([ped_df[~ped_df["horse_key"].isin(newp["horse_key"])], newp], ignore_index=True)
                ledger.write(ped_df, "horse_pedigree.csv")
        pd_idx = ped_df.drop_duplicates("horse_key").set_index("horse_key") if len(ped_df) else pd.DataFrame()
        sires = []
        for hk in x["horse_key"]:
            sv = pd_idx.loc[hk, "sire"] if len(pd_idx) and hk in pd_idx.index and pd.notna(pd_idx.loc[hk, "sire"]) else h2s.get(hk)
            sires.append(sv)
        x["sire"] = sires
        surf, dist = x["surface"].iloc[0], float(x["distance"].iloc[0])
        x["sire_fit"] = [pedigree.fit_z(sv, surf, dist, stats) if sv else np.nan for sv in x["sire"]]
        if config.PEDIGREE_WEIGHT:
            x["pred_time"] -= config.PEDIGREE_WEIGHT * x["sire_fit"].fillna(0)
        n = len(x)
        sig = sig0 * dist / 1600.0
        if use_win:
            # 市場補正型の勝率モデル: 勝率・3着内率を直接予測 → 馬連・ワイド・三連複は勝率を強さとするシミュレーションで作る
            pw, p3m = winmodel.predict_bundle(wbundle, x)
            if config.WIN_MIX < 1.0:
                inv = 1.0 / x["odds"].values
                mk = inv / inv.sum()
                lp = config.WIN_MIX * np.log(np.clip(pw, 1e-6, None)) + (1 - config.WIN_MIX) * np.log(mk)
                pw = np.exp(lp) / np.exp(lp).sum()
            top3 = pl_top3(pw, config.N_SIM, config.SEED)
            win, top3p, umaren, wide, s3 = probabilities(top3, n)
            win, top3p = pw, p3m
            x["pred_rank"] = pd.Series(-pw).rank(method="first").astype(int).values
        else:
          # 市場との混合(穴馬の過大評価を抑える)
          pt = x["pred_time"].values.copy()
          if config.MARKET_MODEL_WEIGHT < 1 and x["odds"].notna().all() and (x["odds"] > 0).all():
              inv = 1.0 / x["odds"].values
              mkt = inv / inv.sum()
              w0 = np.bincount(simulate(pt, sig, 12000, config.SEED)[:, 0], minlength=n) / 12000 + 1e-4
              tgt = np.exp(config.MARKET_MODEL_WEIGHT * np.log(w0 / w0.sum()) + (1 - config.MARKET_MODEL_WEIGHT) * np.log(mkt))
              tgt /= tgt.sum()
              for _ in range(4):
                  wc = np.bincount(simulate(pt, sig, 12000, config.SEED)[:, 0], minlength=n) / 12000 + 1e-4
                  pt += 0.8 * sig * (np.log(wc / wc.sum()) - np.log(tgt))
              pt += x["pred_time"].values.mean() - pt.mean()
              x["pred_time"] = pt
          top3 = simulate(x["pred_time"].values, sig, config.N_SIM, config.SEED)
          win, top3p, umaren, wide, s3 = probabilities(top3, n)
        um = x["um"].astype(int).values
        x["p_win"], x["p_top3"] = win, top3p
        if not use_win:
            x["pred_rank"] = x["pred_time"].rank(method="first").astype(int)

        cands = []

        date_s = x["date"].dt.strftime("%Y-%m-%d").iloc[0]
        ptime = x["post_time"].iloc[0] if "post_time" in x else ""
        mtp = odds_track.mins_to_post(date_s, ptime, now)
        ser = odds_track.race_series(date_s, rid)
        finfo = {}
        sty = running_style(hist, x["horse_key"])
        sty4 = running_style(hist, x["horse_key"], "pos_pct_c4")
        # 最初のコーナーの記録がない馬(短い距離のレースなどで記録が無い)は、最終コーナーの位置で代用する
        proxy = {k for k in x["horse_key"] if k not in sty and k in sty4}
        sty_eff = {**{k: v for k, v in sty4.items() if k in proxy}, **sty}
        prof = strategy.flow_profile(x, sty_eff, sty4, proxy)
        ab = strategy.ability_index(x)
        fl = ledger.path("flow.json")
        try:
            fj = json.loads(fl.read_text(encoding="utf-8")) if fl.exists() else {}
        except Exception:
            fj = {}
        fj[rid] = {"bias": prof["bias"], "fits": {str(k): v for k, v in prof["fits"].items()}, "style_ok": prof["style_ok"],
                   "difficult": prof["difficult"], "ability": {str(k): round(v, 1) for k, v in ab.items()}}
        fl.write_text(json.dumps(fj, ensure_ascii=False), encoding="utf-8")

        try:                                                  # 展開マップ(全レース): 位置取り・上がり順位・能力指数
            mp = mapchart.race_map(allr, rid, agari_rank_, laps_)
            if mp:
                if allr_ab is not None:
                    try:                              # 幾何学マップ: 過去10年の同じレース10レースの好走ゾーンに今日の出走馬を重ねる
                        import geomap
                        geo = geomap.race_geo(allr_ab, rid)
                        if geo:
                            mp["geo"] = geo
                    except Exception as e:
                        log.warning("幾何学マップの作成に失敗 %s: %s", rid, e)
                    try:                              # 2つのマップの形(馬番・コースの傾向・ラップ)。表示だけに使う
                        import mapshape
                        shp = mapshape.race_shape(allr_ab, rid)
                        if shp:
                            mp["shape"] = shp
                    except Exception as e:
                        log.warning("マップの形の作成に失敗 %s: %s", rid, e)
                mpp = ledger.path("map.json")
                mj = json.loads(mpp.read_text(encoding="utf-8")) if mpp.exists() else {}
                lim_ = (pd.Timestamp(date_s) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
                mj = {k: v for k, v in mj.items() if str(v.get("date")) >= lim_}
                mj[rid] = {"race_name": info.get("race_name", ""), "date": date_s, "venue": x["venue"].iloc[0], "race_no": float(x["race_no"].iloc[0]),
                           "post_time": ptime, "course": f"{surf}{int(dist)}m", "going": info.get("going", ""), "going_note": info.get("going_note", ""), "weather": info.get("weather", ""), "weather_forecast": bool(info.get("weather_forecast")), "grade": grade_label(info, x),
                           "bias": prof["bias"], **mp, "pace_g": pace_g.get(rid)}
                mpp.write_text(json.dumps(mj, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log.warning("展開マップの作成に失敗 %s: %s", rid, e)

        if not grade_label(info, x):
            try:                                  # 重賞でないレースが前の版で混ざっていたら取り除く
                dp0 = ledger.path("diagnosis.json")
                if dp0.exists():
                    dj0 = json.loads(dp0.read_text(encoding="utf-8"))
                    if dj0.pop(rid, None) is not None:
                        dp0.write_text(json.dumps(dj0, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        if grade_label(info, x):
            try:
                dg = diagnosis.diagnose(x, hist, {"surface": surf, "distance": dist, "venue": x["venue"].iloc[0], "going": info.get("going", ""), "going_note": info.get("going_note", ""), "weather": info.get("weather", ""), "weather_forecast": bool(info.get("weather_forecast")),
                                                  "class_rank": x["class_rank"].iloc[0] if "class_rank" in x else 0, "bias": prof["bias"]})
                dp = ledger.path("diagnosis.json")
                dj = json.loads(dp.read_text(encoding="utf-8")) if dp.exists() else {}
                dj[rid] = {"race_name": info.get("race_name", ""), "date": date_s, "venue": x["venue"].iloc[0], "race_no": float(x["race_no"].iloc[0]),
                           "post_time": ptime, "course": f"{surf}{int(dist)}m", "going": info.get("going", ""), "going_note": info.get("going_note", ""), "weather": info.get("weather", ""), "weather_forecast": bool(info.get("weather_forecast")), "grade": grade_label(info, x),
                           "bias": prof["bias"], "front": [int(u) for u in prof.get("front", [])],
                           "horses": [{**d, "odds": float(x.loc[x["um"] == d["um"], "odds"].iloc[0]) if (x["um"] == d["um"]).any() and pd.notna(x.loc[x["um"] == d["um"], "odds"].iloc[0]) else None,
                                       "jockey": str(x.loc[x["um"] == d["um"], "jockey"].iloc[0]) if (x["um"] == d["um"]).any() else ""} for d in dg]}
                dp.write_text(json.dumps(dj, ensure_ascii=False), encoding="utf-8")
            except Exception as e:
                log.warning("全頭診断に失敗 %s: %s", rid, e)

        def add(bt, combo, p, o):
            if bt not in config.BET_TYPES:
                return
            cap = config.MAX_ODDS_SINGLE if bt in ("tan", "fuku") else config.MAX_ODDS_COMBO
            if o and 1 < o <= cap:
                pts = ser.get((bt, combo))
                of, inf = odds_track.expected_final(bt, o, pts, mtp, omodel)
                finfo[(bt, combo)] = (pts, inf)
                fs = [prof["fits"].get(int(u), 0) for u in str(combo).split("-")]
                fmin, fsum = min(fs), sum(fs)
                fok = fmin >= 0 and (fsum >= 1 or prof["bias"] in (None, "mid"))      # 表示・理由用(買う条件ではない)
                cands.append({"bet_type": bt, "combo": combo, "prob": p, "odds": o, "ofin": of, "ev": p * of, "fmin": fmin, "fsum": fsum, "fok": fok})
        for i in range(n):
            add("tan", str(um[i]), win[i], odds.get("tan", {}).get(str(um[i])))
            add("fuku", str(um[i]), top3p[i], odds.get("fuku", {}).get(str(um[i])))
        for (i, j), p in umaren.items():
            k = "-".join(map(str, sorted((um[i], um[j]))))
            add("umaren", k, p, odds.get("umaren", {}).get(k))
        for (i, j), p in wide.items():
            k = "-".join(map(str, sorted((um[i], um[j]))))
            add("wide", k, p, odds.get("wide", {}).get(k))
        for (i, j, l), p in s3.items():
            k = "-".join(map(str, sorted((um[i], um[j], um[l]))))
            add("sanrenpuku", k, p, odds.get("sanrenpuku", {}).get(k))
        cands = pd.DataFrame(cands, columns=["bet_type", "combo", "prob", "odds", "ofin", "ev", "fmin", "fsum", "fok"])
        cr = x["class_rank"].iloc[0] if "class_rank" in x else np.nan
        graded = bool(pd.notna(cr) and cr >= 6) or str(info.get("grade", "")) in ("GI", "GII", "GIII")
        plan = strategy.plan_race(cands, prof, ab, config.EV_THRESHOLD)
        plan0 = strategy.plan_race(cands, prof, ab, 0.0)            # 見送るレースの『もし買うなら』用(期待値の基準なし)
        score, parts, buyable = strategy.reliability(plan, cands, prof, ab, n)
        grade = strategy.grade_of(score)
        try:
            gp = ledger.path("grades.json")
            gj = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
            gj[rid] = {"score": round(score, 1), "grade": grade, "parts": parts, "mode": plan["mode"], "honmei": plan.get("honmei"),
                       "difficult": prof["difficult"], "why": prof.get("why"), "bias": prof["bias"], "date": x["date"].dt.strftime("%Y-%m-%d").iloc[0]}
            gp.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log.warning("信頼度の保存に失敗: %s", e)
        rec = pd.DataFrame()

        # ---- 表示 ----
        show = x[["um", "name", "jockey", "odds", "popularity", "pred_time", "pred_rank", "p_win", "p_top3", "sire", "sire_fit"]].copy()
        show = show.sort_values("pred_rank")
        for c in ("p_win", "p_top3"):
            show[c] = (show[c] * 100).round(1)
        show["pred_time"] = show["pred_time"].round(2)
        show["sire_fit"] = show["sire_fit"].round(2)
        nh = int((x["h_n"] > 0).sum())
        lines = [f"■ {info.get('race_name', '')} ({rid})  {surf}{int(dist)}m  {n}頭  σ={sig:.2f}秒  資金 {bank:,.0f}円",
                 f"過去成績を照合できた馬: {nh}/{n}頭" + ("" if nh == n else "  (照合できない馬は初出走か、馬名・年齢の表記が過去データと違う可能性)"),
                 "【各馬の予想】(確率%はモンテカルロ。sire_fitは血統の芝/距離適性の参考値で、既定では予想に反映していません)",
                 show.to_string(index=False)]
        if abundle is not None:
            try:
                lines += mark_race(abundle, allr_ab, x, info, rid, date_s, ptime, surf, dist, grade_label(info, x), odds)
            except Exception as e:
                log.warning("印の作成に失敗 %s: %s", rid, e)
        lines.append("\n【馬連(1-2着)の上位】" + " / ".join(f"{um[i]}-{um[j]}:{p * 100:.1f}%" for (i, j), p in sorted(umaren.items(), key=lambda kv: -kv[1])[:5]))
        lines.append("【三連複の上位】" + " / ".join(f"{um[i]}-{um[j]}-{um[l]}:{p * 100:.1f}%" for (i, j, l), p in sorted(s3.items(), key=lambda kv: -kv[1])[:5]))
        if cands.empty:
            lines.append("\n※ オッズが取得できていないため期待値は計算できません(--odds-csv で手入力できます)")
        else:
            best = cands.sort_values("ev", ascending=False).head(3)
            lines.append("\n【期待値の高い候補】" + ", ".join(f"{BTJ[r.bet_type]} {r.combo} EV{r.ev:.2f}" for r in best.itertuples()) +
                         ("  [重賞]" if graded else ""))
        lines.append(f"\n【信頼度】{grade}({score:.0f}点)  内訳: " + "、".join(f"{k}{v:g}" for k, v in parts.items()) + f"  買い目の選び方: {plan['note'] or '買える候補なし'}")
        lines.append("\n※ 確率はモデル推定で、利益を保証するものではありません。")
        text = "\n".join(lines)

        # ---- 台帳に記録 ----
        ledger.path("reports").mkdir(exist_ok=True)
        date_s = x["date"].dt.strftime("%Y-%m-%d").iloc[0]
        keep = x[["race_id", "um", "name", "jockey", "pred_time", "pred_rank", "p_win", "p_top3", "odds", "sire"]].copy()
        keep["date"] = date_s
        keep["race_name"] = info.get("race_name", "")
        keep["venue"] = x["venue"].iloc[0]
        keep["race_no"] = x["race_no"].iloc[0]
        keep["post_time"] = x["post_time"].iloc[0] if "post_time" in x else ""
        keep["course"] = f"{surf}{int(dist)}m"
        old = ledger.read("predictions.csv")
        old = old[old["race_id"].astype(str) != rid] if len(old) else old
        ledger.write(pd.concat([old, keep], ignore_index=True), "predictions.csv")
        pe = ledger.read("pending_entries.csv", low_memory=False)
        pe = pe[pe["race_id"].astype(str) != rid] if len(pe) else pe
        raw = futs[items.index(it)].copy()
        raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
        ledger.write(pd.concat([pe, raw], ignore_index=True), "pending_entries.csv")
        pres.append({"rid": rid, "date": date_s, "race_name": info.get("race_name", ""), "x": x, "xi": x.set_index(x["um"].astype(int)),
                     "cands": cands, "odds": odds, "sty": sty, "prof": prof, "finfo": finfo, "surf": surf, "dist": dist, "going": info.get("going", ""), "pace_g": pace_g.get(rid), "going_note": info.get("going_note", ""), "weather": info.get("weather", ""), "weather_forecast": bool(info.get("weather_forecast")),
                     "graded": graded, "class_rank": float(cr) if pd.notna(cr) else 0.0, "normal": None, "forced": None,
                     "plan": plan, "plan0": plan0, "score": score, "grade": grade, "parts": parts, "ab": ab,
                     "text": text, "cand": None, "stake": 0})
        results.append({"rid": rid, "text": text, "n_bets": 0})

    # ---- 購入の決定: 1日ごとに、重賞は必ず・残りは期待値の高いレースから、最大5レース・合計1万円 ----
    with ledger.lock():
        bets_all = ledger.read_bets()
        done_ids = {p["rid"] for p in pres}
        removed = bets_all[bets_all["race_id"].astype(str).isin(done_ids) & (bets_all["status"] == "pending")] if len(bets_all) else bets_all
        if len(bets_all):
            bets_all = bets_all[~(bets_all["race_id"].astype(str).isin(done_ids) & (bets_all["status"] == "pending"))]
        newrows = []
        for date_s, grp in pd.DataFrame({"d": [p["date"] for p in pres], "i": range(len(pres))}).groupby("d"):
            day = [pres[i] for i in grp["i"]]
            # すでに始まった(=この実行で予想し直さない)レースの購入は固定。その分を、1日の枠と金額から引く
            lk = bets_all[(bets_all["track"] == "buy") & (bets_all["date"].astype(str) == date_s)] if len(bets_all) else bets_all
            n_lock = int(lk["race_id"].nunique()) if len(lk) else 0
            stake_lock = float(pd.to_numeric(lk["stake"], errors="coerce").sum()) if len(lk) else 0.0
            sel = select_day(day, bank, max(config.MAX_RACES_PER_DAY - n_lock, 0), max(config.DAY_BUDGET - stake_lock, 0))
            order = sorted(sel, key=lambda p: -p["score"])
            for p in sel:
                fi = p["finfo"].get((p["cand"]["bet_type"], p["cand"]["combo"]))
                ctx = {"graded": p["graded"], "day_rank": order.index(p) + 1, "plan": p["plan"], "grade": p["grade"], "score": p["score"], "parts": p["parts"],
                       "ab": p["ab"], "prof": p["prof"], "mult": p.get("mult", 1.0),
                       "odds_text": odds_text(p["x"], p["odds"], p["cands"]),
                       "trend": odds_track.trend_text(fi[0], p["cand"]["odds"], p["cand"]["ofin"], fi[1]) if fi else "",
                       "day_n": len(sel) + n_lock, "day_total": int(sum(q["stake"] for q in sel) + stake_lock),
                       "flow": strategy.flow_text(p["x"], p["prof"], p["ab"], p["surf"], p["dist"], p["going"],
                                                  sorted({int(u) for q in p["pts"] for u in str(q["combo"]).split("-")}), p["plan"]["mode"], pg=p.get("pace_g"))}
                ctx["race_total"], ctx["n_points"] = p["stake"], len(p["tickets"])
                for k, (pt, stk) in enumerate(p["tickets"]):
                    r0 = {k2: v for k2, v in pt.items() if k2 not in ("f", "alts")}
                    r0.update(race_id=p["rid"], race_name=p["race_name"], status="pending", date=date_s, payout=np.nan, profit=np.nan, stake=stk, track="buy")
                    if k == 0:
                        r0["alts"] = pt.get("alts")
                        r0["reason"] = bet_reason(r0, p["xi"], bank, ctx)
                        r0.pop("alts", None)
                    else:
                        r0["reason"] = extra_reason(r0, p["tickets"][0][0], p["xi"], k)
                    newrows.append(r0)
                    a0 = dict(r0); a0["track"] = "all"; newrows.append(a0)
            chosen = {p["rid"] for p in sel}
            gp = ledger.path("grades.json")
            try:
                gj = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
            except Exception:
                gj = {}
            for p in day:
                if p["rid"] in chosen:
                    continue
                why = skip_reason(p)
                ib = make_ifbuy(p, why)
                if ib:
                    c2 = {k: v for k, v in ib["ticket"].items() if k not in ("alts", "f")}
                    c2.update(race_id=p["rid"], race_name=p["race_name"], status="pending", date=date_s, payout=np.nan, profit=np.nan, stake=config.MIN_BET, track="all",
                              reason=ib["reason"])
                    newrows.append(c2)
                    t = ib["ticket"]
                    gj.setdefault(p["rid"], {})["ifbuy"] = {"horse": ib["horse"], "name": ib["name"], "type": BTJ[t["bet_type"]], "combo": t["combo"], "odds": round(float(t["odds"]), 1),
                                                           "prob": round(float(t["prob"]) * 100, 1), "ev": round(float(t["ev"]), 2), "reason": ib["reason"], "why": why}
                    continue
                c = p["cands"]
                ok_set = set(p["prof"].get("style_ok") or [])
                if c is not None and len(c) and ok_set:
                    c = c[[all(int(u) in ok_set for u in str(k).split("-")) for k in c["combo"]]]
                if c is not None and len(c):
                    c2 = c.sort_values("ev", ascending=False).iloc[0].to_dict()
                    c2.update(race_id=p["rid"], race_name=p["race_name"], status="pending", date=date_s, payout=np.nan, profit=np.nan, stake=config.MIN_BET, track="all",
                              reason=f"見送りのレース。{why} 展開に向く本命の馬券を作れなかったため、「すべての予想」の記録用に、期待値が最も高かった{BTJ[c2['bet_type']]} {c2['combo']}(期待値{c2['ev']:.2f})を{config.MIN_BET}円で記録。")
                    newrows.append(c2)
                gj.setdefault(p["rid"], {})["ifbuy"] = None
            try:
                gp.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
            for p in day:
                for r in results:
                    if r["rid"] == p["rid"]:
                        r["n_bets"] = 1 if p["rid"] in chosen else 0
                tail = ("\n【購入判断】買う: " + " / ".join(f"{BTJ[q['bet_type']]} {q['combo']} {s:,}円(オッズ{q['odds']:g}倍、期待値{q['ev']:.2f})" for q, s in p["tickets"])
                        if p["rid"] in chosen else "\n【購入判断】見送り")
                (ledger.path("reports") / f"{p['rid']}.txt").write_text(p["text"] + tail, encoding="utf-8")
                if not quiet:
                    print(p["text"] + tail)
        # 買い目が変わったレースは、変更前の買い目と理由を残す
        stamp = now.strftime("%Y-%m-%d %H:%M")
        for rid in done_ids:
            old = removed[(removed["race_id"].astype(str) == rid) & (removed["track"] == "buy")] if len(removed) else removed
            if not len(old):
                continue
            new_set = {(r["bet_type"], str(r["combo"])) for r in newrows if str(r["race_id"]) == rid and r["track"] == "buy"}
            if {(a, str(b)) for a, b in zip(old["bet_type"], old["combo"])} != new_set:
                ledger.archive(old, "再予想(オッズ・展開の更新)で買い目を変更" if new_set else "再予想で買わないレースに変更", stamp)
        if newrows:
            bets_all = pd.concat([bets_all, pd.DataFrame(newrows)[ledger.BET_COLS]], ignore_index=True)
        ledger.write(bets_all, "bets.csv")
    log.info("台帳に保存しました: %s (%dレース)", config.LEDGER_DIR, len(results))
    return results


_PREV_GOING = {}


def guess_going(rid, surface):
    """馬場がまだ発表されていないレース: 同じ開催の前日の、同じ芝ダの一番遅いレースの馬場(出馬表に出ている)を使う"""
    rid = str(rid)
    day = int(rid[8:10])
    if day <= 1 or surface not in ("芝", "ダート"):
        return None
    key = (rid[:8], day - 1, surface)
    if key not in _PREV_GOING:
        _PREV_GOING[key] = None
        for rn in range(12, 0, -1):
            try:
                inf, _ = netkeiba.fetch_shutuba(f"{rid[:8]}{day - 1:02d}{rn:02d}")
            except Exception:
                continue
            if inf.get("surface") == surface and inf.get("going"):
                _PREV_GOING[key] = inf["going"]
                break
    return _PREV_GOING[key]


def fetch_inputs(rid, over, no_fetch=False, entries_csv=None, odds_csv=None):
    info, horses, odds = {"race_id": rid}, [], {}
    if not no_fetch:
        try:
            info, horses = netkeiba.fetch_shutuba(rid)
            odds = netkeiba.fetch_odds(rid)
        except Exception as e:
            log.warning("netkeibaから取得できませんでした: %s → CSV/--setの手入力を使います", e)
        if info.get("going"):
            now_ = odds_track.now_jst()
            if str(info.get("date", ""))[:10] == now_.strftime("%Y-%m-%d"):
                info["going_note"] = f"当日の発表・{now_:%H:%M}時点"
        if not info.get("going") and not (over or {}).get("going"):
            try:
                g_ = guess_going(rid, info.get("surface"))
                if g_:
                    info["going"], info["going_note"] = g_, "前日の馬場(当日の発表前の推定)"
            except Exception as e:
                log.warning("前日の馬場を取得できません: %s", e)
    if entries_csv:
        horses = pd.read_csv(entries_csv).to_dict("records")
    if not horses:
        raise RuntimeError("出走馬が取得できません(枠順が未確定の可能性)。--entries-csv で手入力してください(列: um,name,sex,age,wt_carried,jockey,trainer,body_weight,bw_change,odds,wk)")
    if odds_csv:
        o = pd.read_csv(odds_csv, dtype={"combo": str})
        for bt, g in o.groupby("bet_type"):
            odds.setdefault(bt, {}).update(dict(zip(g["combo"], g["odds"].astype(float))))
    return {"info": {**info, "race_id": rid}, "horses": horses, "odds": odds, "over": over}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", required=True, help="netkeibaの出馬表URL または 12桁のrace_id")
    ap.add_argument("--set", nargs="*", help="取れなかったレース情報を手入力: going=稍重 distance=2000 surface=芝 date=2026-12-06 ...")
    ap.add_argument("--entries-csv", help="出馬表を手入力したCSV(um,name,sex,age,wt_carried,jockey,trainer,body_weight,bw_change,odds,wk)")
    ap.add_argument("--odds-csv", help="手入力オッズ: bet_type,combo,odds (tan/fuku/umaren/wide/sanrenpuku)")
    ap.add_argument("--no-fetch", action="store_true", help="ネットから取得せず、CSVと--setだけを使う")
    ap.add_argument("--bankroll", type=float, help="現在の資金(円)。省略時は台帳から計算")
    ap.add_argument("--pedigree", action="store_true", help="各馬の血統(父/母/母父)をnetkeibaから取得して台帳に蓄積")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    rid = netkeiba.race_id_from(a.race)
    try:
        item = fetch_inputs(rid, parse_set(a.set), a.no_fetch, a.entries_csv, a.odds_csv)
        analyze_batch([item], a.bankroll, a.pedigree)
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
