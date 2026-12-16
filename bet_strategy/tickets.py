# -*- coding: utf-8 -*-
"""STEP 7: 買い目の生成。どの関数も [(券種, 組)] を返す。同じ馬の重複・同じ買い目の重複は除く"""
from itertools import combinations, permutations, product

from adapter import combo_key


def uniq(items):
    out = {}
    for t, c in items:
        if len(set(c)) == len(c):
            out[(t, combo_key(t, c))] = 1
    return list(out)


def tan(a): return [("tan", (a,))]
def fuku(a): return [("fuku", (a,))]
def pair_flow(t, a, ps): return uniq((t, (a, p)) for p in ps)
def pair_box(t, hs): return uniq((t, c) for c in (permutations(hs, 2) if t == "umatan" else combinations(hs, 2)))


# 3連複
def trio_box(hs): return uniq(("sanrenpuku", c) for c in combinations(hs, 3))
def trio_axis1(a, ps): return uniq(("sanrenpuku", (a, *c)) for c in combinations(ps, 2))
def trio_axis2(a, b, ps): return uniq(("sanrenpuku", (a, b, p)) for p in ps)
def trio_form(c1, c2, c3): return uniq(("sanrenpuku", c) for c in product(c1, c2, c3))


# 3連単
def tri_box(hs): return uniq(("sanrentan", c) for c in permutations(hs, 3))
def tri_first(a, ps): return uniq(("sanrentan", (a, *c)) for c in permutations(ps, 2))
def tri_first2(a, b, ps): return uniq(("sanrentan", (a, b, p)) for p in ps)
def tri_axis1_multi(a, ps): return uniq(("sanrentan", q) for c in combinations(ps, 2) for q in permutations((a, *c)))
def tri_axis2_multi(a, b, ps): return uniq(("sanrentan", q) for p in ps for q in permutations((a, b, p)))
def tri_form(c1, c2, c3): return uniq(("sanrentan", c) for c in product(c1, c2, c3))


def merge(*lists):
    """複数の買い方の組み合わせ(単勝＋3連複など)。重なった買い目は1つにまとめる"""
    return uniq(x for l in lists for x in l)
