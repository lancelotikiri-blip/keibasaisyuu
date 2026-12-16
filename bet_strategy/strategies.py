# -*- coding: utf-8 -*-
"""STEP 8: 馬の役割分類と、中井式を参考にした買い方(本人の買い方の再現ではない)"""
import numpy as np

import stake
import tickets as tk

GROUP = {"単勝中心": "軸馬信頼型", "3連複1頭軸": "軸馬信頼型", "3連複2頭軸": "軸馬信頼型", "単勝＋3連複": "軸馬信頼型", "3連単1頭軸マルチ": "着順変動対応型",
         "3連単2頭軸マルチ": "着順変動対応型", "3連単フォーメーション": "着順予測型", "本線・押さえ・穴": "資金集中型"}
NAMES = list(GROUP)


def roles(race, g=1.0):
    """→ {軸候補, 相手候補, 穴候補, 消し候補: 馬番のリスト(優先順)}。確率は市場補正後、val = 補正した1着率×単勝オッズ(約0.8が平均)

    3着内率の基準は頭数に合わせる(base=3/頭数)。軸の点数 = 3着内率 × val^g (gが大きいほど割安な馬を優先)"""
    p3, pc, val, odds = race.cor.top3, race.cor.win, race.cor.win * race.odds, race.odds
    base = 3 / len(race.um)
    rank = (-pc).argsort().argsort() + 1
    sc = p3 * np.clip(val, 0.01, None) ** g
    by = lambda m, k: [int(i) for i in np.argsort(-k) if m[i]]
    ax = by((rank <= 5) & (p3 >= 1.3 * base) & (val >= 0.70), sc) or by(np.ones(len(p3), bool), sc)[:1]
    ax = ax[:3]
    used = np.zeros(len(p3), bool)
    used[ax] = True
    mate = by(~used & (p3 >= 0.8 * base) & (val >= 0.70), sc)[:5]
    used[mate] = True
    hole = by(~used & (odds >= 10) & (val >= 0.80) & (p3 >= 0.4 * base), val)[:3]
    used[hole] = True
    u = lambda ix: [race.um[i] for i in ix]
    return {"軸候補": u(ax), "相手候補": u(mate), "穴候補": u(hole), "消し候補": u(by(~used, p3))}


def build(race, ro, name, budget):
    """→ [(券種, 組, 金額, 区分)]。どの買い方も同じ予算を使う"""
    a, rest = ro["軸候補"][0], ro["軸候補"][1:] + ro["相手候補"]
    opp = rest[:4] + ro["穴候補"][:1] + rest[4:] + ro["穴候補"][1:] + ro["消し候補"]          # 相手の優先順。足りなければ3着内率の順に足す
    pr = lambda x: race.quote(*x)["prob_cor"]
    ev = lambda x: race.quote(*x)["ev_cor"]
    even = lambda ts, b: [(*t, s, "本線") for t, s in zip(ts, stake.equal(len(ts), b, sorted(range(len(ts)), key=lambda i: -pr(ts[i]))))]
    if name == "単勝中心":
        r = even(tk.tan(a), budget)
    elif name == "3連複1頭軸":
        r = even(tk.trio_axis1(a, opp[:5]), budget)
    elif name == "3連複2頭軸":
        r = even(tk.trio_axis2(a, opp[0], opp[1:6]), budget)
    elif name == "3連単1頭軸マルチ":
        r = even(tk.tri_axis1_multi(a, opp[:3]), budget)
    elif name == "3連単2頭軸マルチ":
        r = even(tk.tri_axis2_multi(a, opp[0], opp[1:4]), budget)
    elif name == "3連単フォーメーション":
        r = even(tk.tri_form([a], opp[:3], opp[:5]), budget)
    elif name == "単勝＋3連複":
        half = budget // 200 * 100
        r = even(tk.tan(a), half) + even(tk.trio_axis1(a, opp[:5]), budget - half)
    elif name == "本線・押さえ・穴":
        pool = tk.merge(tk.tan(a), tk.pair_flow("umaren", a, opp[:5]), tk.pair_flow("wide", a, opp[:5]), tk.trio_axis1(a, opp[:6]))
        main = sorted((t for t in pool if pr(t) >= 0.05), key=ev, reverse=True)[:3]
        sub = sorted((t for t in pool if t not in main), key=pr, reverse=True)[:4]
        hole = sorted((t for t in pool if t not in main + sub and race.quote(*t)["odds"] >= 50), key=ev, reverse=True)[:3]
        ts, lb = main + sub + hole, ["本線"] * len(main) + ["押さえ"] * len(sub) + ["穴"] * len(hole)
        r = [(*t, s, l) for t, s, l in zip(ts, stake.grouped(lb, budget), lb)]
    else:
        raise KeyError(name)
    return [b for b in r if b[2] > 0]


def label_groups(race, bets):
    """表示用: 買い目を本線(補正後の期待値が高い)・穴(50倍以上)・押さえに分ける"""
    q = {(b[0], b[1]): race.quote(b[0], b[1]) for b in bets}
    top = set(sorted((k for k in q if q[k]["prob_cor"] >= 0.01), key=lambda k: -q[k]["ev_cor"])[:3])
    return ["本線" if (b[0], b[1]) in top else "穴" if q[(b[0], b[1])]["odds"] >= 50 else "押さえ" for b in bets]
