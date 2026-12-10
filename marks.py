# -*- coding: utf-8 -*-
"""オッズなしモデルの予想順位と、市場の人気を並べて、印(◎○▲☆△×)と買い目を決める

印の決め方(1レースに◎○▲☆は最大1頭ずつ):
  ◎ 本命   モデル2位以内 かつ 3番人気以内(モデルと市場が一致して上位)のうち、モデル勝率が最も高い馬
           一致する馬がいなければモデル1位(「モデル単独」と表示)
  ☆ 穴     モデル6位以内 かつ 6番人気以下 かつ モデル勝率が市場の2倍以上(モデルだけが高く評価)のうち最上位
  ○ 対抗   残りのうちモデル4位以内の最上位
  ▲ 単穴   残りのうちモデル5位以内の最上位
  △ 連下   残りのモデル6位以内(最大2頭)
  × 危険   3番人気以内なのにモデル7位以下(人気ほど強くないと見る馬)

買い目(印から機械的に作る):
  単勝 ◎ / 複勝 ☆ / 馬連 ◎-○▲☆ / ワイド ◎-☆ / 三連複 ◎軸 - ○▲☆△ 流し
"""
from itertools import combinations

import numpy as np

MARKS = ("◎", "○", "▲", "☆", "△", "×")
MARK_NAME = {"◎": "本命", "○": "対抗", "▲": "単穴", "☆": "穴", "△": "連下", "×": "危険な人気馬"}


def _rank(v, desc=True):
    v = np.asarray(v, dtype=float)
    o = np.argsort(-v if desc else v, kind="stable")
    r = np.empty(len(v), dtype=int)
    r[o] = np.arange(1, len(v) + 1)
    return r


def assign(pw, odds):
    """pw: オッズなしモデルの勝率(配列)、odds: 単勝オッズ(配列、無ければNaN) → (印のlist, 情報dict)"""
    pw = np.asarray(pw, dtype=float)
    odds = np.asarray(odds, dtype=float)
    n = len(pw)
    mr = _rank(pw)
    has_odds = np.isfinite(odds).all() and (odds > 0).all()
    if has_odds:
        pop = _rank(odds, desc=False)
        inv = 1.0 / odds
        pmk = inv / inv.sum()
    else:
        pop = np.full(n, np.nan)
        pmk = np.full(n, np.nan)
    ratio = pw / pmk
    mk = [""] * n
    free = lambda i: mk[i] == ""
    best = lambda idx: max(idx, key=lambda i: pw[i]) if idx else None

    agree = [i for i in range(n) if mr[i] <= 2 and has_odds and pop[i] <= 3]
    i = best(agree)
    honmei_type = "一致" if i is not None else "モデル単独"
    if i is None:
        i = int(np.argmin(mr))
    mk[i] = "◎"
    if has_odds:
        i = best([j for j in range(n) if free(j) and mr[j] <= 6 and pop[j] >= 6 and ratio[j] >= 2])
        if i is not None:
            mk[i] = "☆"
    for m, lim in (("○", 4), ("▲", 5)):
        i = best([j for j in range(n) if free(j) and mr[j] <= lim])
        if i is not None:
            mk[i] = m
    for j in sorted([j for j in range(n) if free(j) and mr[j] <= 6], key=lambda j: -pw[j])[:2]:
        mk[j] = "△"
    if has_odds:
        for j in range(n):
            if free(j) and pop[j] <= 3 and mr[j] >= 7:
                mk[j] = "×"
    return mk, {"honmei_type": honmei_type, "model_rank": mr.tolist(), "pop": [None if np.isnan(p) else int(p) for p in pop],
                "ratio": [None if not np.isfinite(r) else float(r) for r in ratio]}


def bets(um, mk):
    """um: 馬番の配列、mk: assign の印 → [(馬券種, 組番)]。組番は昇順の 'a-b' 形式"""
    by = {}
    for u, m in zip(um, mk):
        if m:
            by.setdefault(m, []).append(int(u))
    h = by.get("◎", [None])[0]
    key = lambda *xs: "-".join(str(x) for x in sorted(xs))
    out = []
    if h is None:
        return out
    out.append(("tan", str(h)))
    if by.get("☆"):
        out.append(("fuku", str(by["☆"][0])))
        out.append(("wide", key(h, by["☆"][0])))
    aite = by.get("○", []) + by.get("▲", []) + by.get("☆", [])
    for a in aite:
        out.append(("umaren", key(h, a)))
    himo = aite + by.get("△", [])
    for a, b in combinations(himo, 2):
        out.append(("sanrenpuku", key(h, a, b)))
    return out
