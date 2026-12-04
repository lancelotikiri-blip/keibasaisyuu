# -*- coding: utf-8 -*-
"""未来レースの予想(1レースでも、まとめて複数でも)

  python predict_future.py --race "https://race.netkeiba.com/race/shutuba.html?race_id=202609050811"
  python predict_future.py --race 202609050811 --set going=稍重 class_rank=5 prize_1=60000000
  python predict_future.py --race 202609050811 --entries-csv my_entries.csv --odds-csv my_odds.csv --no-fetch

出力: 各馬の予想タイム・勝率・3着内率 / 連系の上位組 / 推奨買い目と金額 → ledger/ に記録(結果確定後 settle.py が回収)
"""
import argparse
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
import netkeiba
import pedigree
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
        if k not in d.columns:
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
        if info.get("grade") in GRADE_RANK:
            cr = GRADE_RANK[info["grade"]]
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
    c["f"] = ((c["prob"] * c["odds"] - 1) / (c["odds"] - 1)).clip(lower=0)
    ok = c[c["ev"] >= min_ev].sort_values("f", ascending=False)
    if ok.empty:
        if not force:
            return None
        ok = c[c["ev"] >= 1.0].sort_values("f", ascending=False)
        if ok.empty:
            ok = c.sort_values("ev", ascending=False)
    top = ok.iloc[0].to_dict()
    ok2 = c[c["ev"] >= config.EV_THRESHOLD].sort_values("f", ascending=False)
    top["alts"] = [r for r in ok2.to_dict("records") if not (r["bet_type"] == top["bet_type"] and r["combo"] == top["combo"])][:3]
    return top


def day_stakes(sel, bank):
    """選んだレースの金額: ケリー基準の額を、1日の上限(DAY_BUDGET)に収まるよう按分する。100円単位"""
    raw = []
    for p in sel:
        f = p["cand"]["f"] * config.KELLY_FRACTION
        raw.append(max(min(f, config.MAX_BET_FRACTION) * bank, config.MIN_BET))
    tot = sum(raw)
    if tot > config.DAY_BUDGET:
        raw = [r * config.DAY_BUDGET / tot for r in raw]
    st = [max(int(r // 100) * 100, config.MIN_BET) for r in raw]
    while sum(st) > config.DAY_BUDGET:
        i = max(range(len(st)), key=lambda k: st[k])
        if st[i] <= config.MIN_BET:
            break
        st[i] -= 100
    return st


def select_day(pres, bank):
    """1日の購入レースを決める。重賞は必ず買う(1レースに数える)。残りの枠は期待値が高いレースから。最大MAX_RACES_PER_DAYレース・合計DAY_BUDGET円"""
    graded = sorted([p for p in pres if p["graded"] and p["forced"]], key=lambda p: (-p["class_rank"], -p["forced"]["ev"]))
    for p in graded:
        p["cand"] = p["forced"]
    sel = graded[:config.MAX_RACES_PER_DAY]
    rest = sorted([p for p in pres if not p["graded"] and p["normal"]], key=lambda p: -p["normal"]["f"])
    for p in rest[:config.MAX_RACES_PER_DAY - len(sel)]:
        p["cand"] = p["normal"]
        sel.append(p)
    for p, s in zip(sel, day_stakes(sel, bank)):
        p["stake"] = s
    return sel


STYLE = [(0.25, "逃げ・先行"), (0.5, "好位"), (0.75, "中団"), (9, "後方")]


def running_style(hist, keys):
    """各馬の脚質: 過去5走の最初のコーナーでの位置(0に近いほど前)の平均"""
    if "pos_pct_c1" not in hist.columns:
        return {}
    h = hist[hist["horse_key"].isin(set(keys))].sort_values("date")
    h = h.dropna(subset=["pos_pct_c1"]).groupby("horse_key").tail(5)
    return h.groupby("horse_key")["pos_pct_c1"].mean().to_dict()


def flow_text(x, sty, surf, dist, going, picks):
    """展開予想: 先行馬の数からペースを見て、買い目の馬が有利か不利かを書く"""
    pct = {int(r.um): sty.get(r.horse_key) for r in x.itertuples()}
    known = {u: v for u, v in pct.items() if v is not None and pd.notna(v)}
    if not known:
        return "脚質のデータが足りず、展開は予想できません(初出走の馬が多い、または位置取りの記録がない)。"
    nm = dict(zip(x["um"].astype(int), x["name"]))
    front = sorted([u for u, v in known.items() if v < 0.25], key=lambda u: known[u])
    ff = "、".join(f"{u}番{nm[u]}" for u in front[:4]) if front else "なし"
    if len(front) <= 1:
        pace = "先行争いは起きにくく、楽なペース(スロー寄り)。前の馬が残りやすい"
        bias = "front"
    elif len(front) == 2:
        pace = "平均的なペース。位置取りの差は出にくい"
        bias = "mid"
    else:
        pace = "先行したい馬が多く、前が競り合うハイペース寄り。差し・追い込みが届きやすい"
        bias = "back"
    t = f"{surf}{int(dist)}m(馬場{going or '不明'})。前に行く馬(最初のコーナーで前め): {ff}。{pace}。"
    def lab(v):
        return next(n for th, n in STYLE if v < th)
    for u in picks:
        v = known.get(u)
        if v is None:
            t += f" {u}番{nm.get(u, '')}は脚質のデータなし。"
            continue
        fit = {"front": v < 0.4, "mid": True, "back": v >= 0.5}[bias]
        t += f" {u}番{nm.get(u, '')}は「{lab(v)}」タイプ(平均で最初のコーナー上位{v * 100:.0f}%)で、この展開では{'向く' if fit and bias != 'mid' else '有利不利は小さい' if bias == 'mid' else '向きにくい'}。"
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
    """買い目の理由: 買う理由 / 候補の馬券 / オッズの分析 / 展開 / 金額。見出しごとに改行して保存する"""
    what = {"tan": "1着になる", "fuku": "3着以内に入る", "umaren": "この2頭が1・2着になる", "wide": "この2頭が3着以内に入る",
            "sanrenpuku": "この3頭が1〜3着になる"}[row["bet_type"]]
    ums = [int(u) for u in str(row["combo"]).split("-")]
    mk = 100.0 / row["odds"]
    head = f"{BTJ[row['bet_type']]} {row['combo']}。{what}確率をモデルは{row['prob'] * 100:.1f}%と推定。オッズ{row['odds']:g}倍が示す確率は{mk:.1f}%で、確率×オッズの期待値は{row['ev']:.2f}。"
    if ctx.get("graded"):
        head += f" 重賞のため必ず1点買うレース(期待値の基準{config.EV_THRESHOLD}" + ("以上を満たす)。" if row["ev"] >= config.EV_THRESHOLD else "に届かないため、最も期待値の高い1点を最低限の金額で)。")
    else:
        head += f" 期待値が基準{config.BUY_EV_THRESHOLD}以上のレースの中で、この日の{ctx['day_rank']}番目に有望(1日{config.MAX_RACES_PER_DAY}レースまで)。"
    notes = [horse_note(xi.loc[u]) for u in ums if u in xi.index]
    parts = ["【買う理由】" + head + (" 根拠: " + " / ".join(notes) + "。" if notes else "")]
    alts = row.get("alts") or []
    cand = f"本命の買い目: {BTJ[row['bet_type']]} {row['combo']}(確率{row['prob'] * 100:.1f}%、オッズ{row['odds']:g}倍、期待値{row['ev']:.2f})。"
    if alts:
        cand += " 他の候補: " + "、".join(f"{BTJ[a['bet_type']]} {a['combo']}(確率{a['prob'] * 100:.1f}%、オッズ{a['odds']:g}倍、期待値{a['ev']:.2f})" for a in alts) + "。"
        cand += " 1レース1点のルールで、期待値とあたりやすさのバランス(ケリー基準の賭け率)が最も高い上の1点を選んだ。"
    parts.append("【候補の馬券】" + cand)
    parts.append("【オッズの分析】" + ctx["odds_text"])
    parts.append("【展開の予想】" + ctx["flow"])
    parts.append(f"【金額】ケリー基準の{config.KELLY_FRACTION:g}倍を基本に、1日の上限{config.DAY_BUDGET:,}円・{config.MAX_RACES_PER_DAY}レースに収まるよう按分して{int(row['stake']):,}円(この日の購入は{ctx['day_n']}レース・合計{ctx['day_total']:,}円)。")
    return "\n".join(parts)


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


def analyze_batch(items, bankroll=None, want_pedigree=False, quiet=False):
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
        futs.append(names.canon(f, maps))
    fut = pd.concat(futs, ignore_index=True)
    allr = pd.concat([hist, fut], ignore_index=True)
    allr["date"] = pd.to_datetime(allr["date"])
    allr = preprocess.add_features(allr.sort_values(["date", "venue", "race_no", "um"], kind="stable").reset_index(drop=True))
    mods = load_models()
    sig0 = sigma_ref()
    stats = pedigree.sire_stats(hist)
    h2s = pedigree.horse_to_sire(hist)
    ped_df = pedigree.load_pedigree()
    prof = ledger.bankroll()[1]
    bank = bankroll if bankroll else config.INITIAL_BANKROLL + prof     # 未精算の購入額は引かない(全レース同じ資金で計算)
    results = []
    pres = []
    for it in items:
        info = it["info"]
        rid = str(info["race_id"])
        x = allr[allr["race_id"].astype(str) == rid].sort_values("um").reset_index(drop=True)
        if x.empty:
            continue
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
        x["pred_rank"] = x["pred_time"].rank(method="first").astype(int)

        cands = []

        def add(bt, combo, p, o):
            cap = config.MAX_ODDS_SINGLE if bt in ("tan", "fuku") else config.MAX_ODDS_COMBO
            if o and 1 < o <= cap:
                cands.append({"bet_type": bt, "combo": combo, "prob": p, "odds": o, "ev": p * o})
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
        cands = pd.DataFrame(cands, columns=["bet_type", "combo", "prob", "odds", "ev"])
        cr = x["class_rank"].iloc[0] if "class_rank" in x else np.nan
        graded = bool(pd.notna(cr) and cr >= 6) or str(info.get("grade", "")) in ("GI", "GII", "GIII")
        normal = best_for(cands, config.BUY_EV_THRESHOLD)
        forced = best_for(cands, config.EV_THRESHOLD, force=True) if graded else None
        sty = running_style(hist, x["horse_key"])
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
        lines.append("\n【馬連(1-2着)の上位】" + " / ".join(f"{um[i]}-{um[j]}:{p * 100:.1f}%" for (i, j), p in sorted(umaren.items(), key=lambda kv: -kv[1])[:5]))
        lines.append("【三連複の上位】" + " / ".join(f"{um[i]}-{um[j]}-{um[l]}:{p * 100:.1f}%" for (i, j, l), p in sorted(s3.items(), key=lambda kv: -kv[1])[:5]))
        if cands.empty:
            lines.append("\n※ オッズが取得できていないため期待値は計算できません(--odds-csv で手入力できます)")
        else:
            best = cands.sort_values("ev", ascending=False).head(3)
            lines.append("\n【期待値の高い候補】" + ", ".join(f"{BTJ[r.bet_type]} {r.combo} EV{r.ev:.2f}" for r in best.itertuples()) +
                         ("  [重賞]" if graded else ""))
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
                     "cands": cands, "odds": odds, "sty": sty, "surf": surf, "dist": dist, "going": info.get("going", ""),
                     "graded": graded, "class_rank": float(cr) if pd.notna(cr) else 0.0, "normal": normal, "forced": forced,
                     "text": text, "cand": None, "stake": 0})
        results.append({"rid": rid, "text": text, "n_bets": 0})

    # ---- 購入の決定: 1日ごとに、重賞は必ず・残りは期待値の高いレースから、最大5レース・合計1万円 ----
    bets_all = ledger.read_bets()
    done_ids = {p["rid"] for p in pres}
    if len(bets_all):
        bets_all = bets_all[~(bets_all["race_id"].astype(str).isin(done_ids) & (bets_all["status"] == "pending"))]
    newrows = []
    for date_s, grp in pd.DataFrame({"d": [p["date"] for p in pres], "i": range(len(pres))}).groupby("d"):
        day = [pres[i] for i in grp["i"]]
        sel = select_day(day, bank)
        order = sorted(sel, key=lambda p: -p["cand"]["ev"])
        for p in sel:
            ctx = {"graded": p["graded"], "day_rank": order.index(p) + 1, "day_n": len(sel), "day_total": int(sum(q["stake"] for q in sel)),
                   "odds_text": odds_text(p["x"], p["odds"], p["cands"]),
                   "flow": flow_text(p["x"], p["sty"], p["surf"], p["dist"], p["going"], [int(u) for u in str(p["cand"]["combo"]).split("-")])}
            r0 = {k: v for k, v in p["cand"].items() if k not in ("f",)}
            r0.update(race_id=p["rid"], race_name=p["race_name"], status="pending", date=date_s, payout=np.nan, profit=np.nan, stake=p["stake"], track="buy")
            r0["reason"] = bet_reason(r0, p["xi"], bank, ctx)
            newrows.append(r0)
            a0 = dict(r0); a0["track"] = "all"; newrows.append(a0)
        chosen = {p["rid"] for p in sel}
        for p in day:
            if p["rid"] in chosen:
                continue
            c = p["cands"]
            if c is not None and len(c):
                c2 = c.sort_values("ev", ascending=False).iloc[0].to_dict()
                c2.update(race_id=p["rid"], race_name=p["race_name"], status="pending", date=date_s, payout=np.nan, profit=np.nan,
                          stake=config.MIN_BET, track="all",
                          reason=f"見送りのレース(期待値が購入の基準{config.BUY_EV_THRESHOLD}に届かない、またはこの日の購入枠{config.MAX_RACES_PER_DAY}レースの外)。"
                                 f"「すべての予想」の記録用に、期待値が最も高かった{BTJ[c2['bet_type']]} {c2['combo']}(期待値{c2['ev']:.2f})を{config.MIN_BET}円で記録。")
                newrows.append(c2)
        for p in day:
            for r in results:
                if r["rid"] == p["rid"]:
                    r["n_bets"] = 1 if p["rid"] in chosen else 0
            tail = (f"\n【購入判断】買う: {BTJ[p['cand']['bet_type']]} {p['cand']['combo']} {p['stake']:,}円(オッズ{p['cand']['odds']:g}倍、期待値{p['cand']['ev']:.2f})"
                    if p["rid"] in chosen else "\n【購入判断】見送り")
            (ledger.path("reports") / f"{p['rid']}.txt").write_text(p["text"] + tail, encoding="utf-8")
            if not quiet:
                print(p["text"] + tail)
    if newrows:
        bets_all = pd.concat([bets_all, pd.DataFrame(newrows)[ledger.BET_COLS]], ignore_index=True)
    ledger.write(bets_all, "bets.csv")
    log.info("台帳に保存しました: %s (%dレース)", config.LEDGER_DIR, len(results))
    return results


def fetch_inputs(rid, over, no_fetch=False, entries_csv=None, odds_csv=None):
    info, horses, odds = {"race_id": rid}, [], {}
    if not no_fetch:
        try:
            info, horses = netkeiba.fetch_shutuba(rid)
            odds = netkeiba.fetch_odds(rid)
        except Exception as e:
            log.warning("netkeibaから取得できませんでした: %s → CSV/--setの手入力を使います", e)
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
