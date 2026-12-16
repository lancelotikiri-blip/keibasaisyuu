# -*- coding: utf-8 -*-
"""STEP 8: 100円単位の資金配分。1レースの予算だけを見て決める(過去の損益は受け取らない=追い上げはできない作り)"""
UNIT = 100
SHARE = {"本線": 0.60, "押さえ": 0.25, "穴": 0.15}


def equal(n, budget, order=None):
    """n点に均等。余りは order(優先順の番号)の先頭から100円ずつ。予算が足りなければ優先順に100円ずつ"""
    units = int(budget // UNIT)
    order = list(order) if order is not None else list(range(n))
    s = [units // n * UNIT] * n if n else []
    for i in order[:units % n if n else 0]:
        s[i] += UNIT
    return s


def grouped(labels, budget, share=None):
    """本線・押さえ・穴の割合で分け、組の中は均等。100円未満は切り捨てて余らせる。無い組の予算は使わない"""
    share = share or SHARE
    s = [0] * len(labels)
    for g, w in share.items():
        ix = [i for i, x in enumerate(labels) if x == g]
        for i, v in zip(ix, equal(len(ix), round(budget * w))):
            s[i] = v
    return s


def keep_positive(bets, evs, th=1.0):
    """期待回収率が th 以下の買い目を外す。浮いた予算はほかに回さない"""
    return [b for b, e in zip(bets, evs) if b[2] > 0 and e == e and e > th]
