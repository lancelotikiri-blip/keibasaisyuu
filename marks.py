# -*- coding: utf-8 -*-
"""オッズなしの3つのモデル(LightGBM・展開マップ・能力指数、abilitymodel.py)の予想勝率から、印(◎○▲△☆×)と買い目を決める

印の決め方:
  メインのアンサンブル(スタッキング(Ridge))の勝率が高い順に、上から ◎ ○ ▲ △ ☆ × を1頭ずつ付ける。
  各モデルで勝率3位以内に入った数(票)は表示用に数える(票の多い順にすると、2024〜2026年の検証で◎の勝率が30.2%→27.2%に下がったため使わない)。
  オッズ・人気は使わないので、オッズが変わっても印は変わらない(出走取消などで頭数が変われば付け直す)

買い目(本命 ◎ が軸):
  単勝 ◎ / 複勝 ◎ / ワイド ◎-○▲ / 馬連 ◎-○▲△ / 三連複 ◎軸 - ○▲△☆ 流し(6点)
"""
from itertools import combinations

import numpy as np

MARKS = ("◎", "○", "▲", "△", "☆", "×")
MARK_NAME = {"◎": "本命", "○": "対抗", "▲": "単穴", "△": "4番手", "☆": "5番手", "×": "6番手"}
TOP = 3                     # 何位以内を1票とするか


def _rank(v, desc=True):
    v = np.asarray(v, dtype=float)
    o = np.argsort(-v if desc else v, kind="stable")
    r = np.empty(len(v), dtype=int)
    r[o] = np.arange(1, len(v) + 1)
    return r


def assign(each, pw, odds=None):
    """each: {モデル名: 勝率の配列}(票の表示用)、pw: メインのアンサンブルの勝率(印の順番)、odds: 単勝オッズ(表示用の人気だけに使う)→ (印のlist, 情報dict)"""
    pw = np.asarray(pw, dtype=float)
    n = len(pw)
    ranks = {k: _rank(v) for k, v in each.items()}
    votes = np.zeros(n, dtype=int)
    for r in ranks.values():
        votes += (r <= TOP).astype(int)
    order = sorted(range(n), key=lambda i: -pw[i])
    mk = [""] * n
    for m, i in zip(MARKS, order):
        mk[i] = m
    odds = np.full(n, np.nan) if odds is None else np.asarray(odds, dtype=float)
    has_odds = np.isfinite(odds).all() and (odds > 0).all()
    pop = _rank(odds, desc=False) if has_odds else np.full(n, np.nan)
    mr = np.empty(n, dtype=int)
    mr[order] = np.arange(1, n + 1)
    return mk, {"votes": votes.tolist(), "n_models": len(each), "order_rank": mr.tolist(), "blend_rank": _rank(pw).tolist(),
                "model_ranks": {k: r.tolist() for k, r in ranks.items()},
                "pop": [None if np.isnan(p) else int(p) for p in pop]}


def bets(um, mk):
    """um: 馬番の配列、mk: assign の印 → [(馬券種, 組番)]。組番は昇順の 'a-b' 形式。本命 ◎ が軸"""
    by = {}
    for u, m in zip(um, mk):
        if m:
            by.setdefault(m, []).append(int(u))
    g = lambda m: by.get(m, [])
    h = (g("◎") or [None])[0]
    key = lambda *xs: "-".join(str(x) for x in sorted(xs))
    out = []
    if h is None:
        return out
    out.append(("tan", str(h)))
    out.append(("fuku", str(h)))
    for a in g("○") + g("▲"):
        out.append(("wide", key(h, a)))
    for a in g("○") + g("▲") + g("△"):
        out.append(("umaren", key(h, a)))
    himo = g("○") + g("▲") + g("△") + g("☆")
    for a, b in combinations(himo, 2):
        out.append(("sanrenpuku", key(h, a, b)))
    return out
