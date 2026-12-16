# -*- coding: utf-8 -*-
import sys
import unittest
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapter  # noqa: E402
import order_model as om  # noqa: E402
import stake  # noqa: E402
import strategies as st  # noqa: E402
import tickets as tk  # noqa: E402
from ev import RaceEV, est_odds, summary  # noqa: E402

rng = np.random.default_rng(1)
PRM = {"order_raw": {"a2": .8, "b2": .1, "a3": .6, "b3": .2}, "order_cor": om.HARVILLE, "order_mkt": om.HARVILLE, "blend": {"alpha": .2, "beta": .8},
       "odds": {t: {"a": -0.25, "b": 1.0} for t in adapter.TYPES}}


def race(n=10, miss=False):
    p = rng.dirichlet(np.ones(n) * 2)
    z = rng.random(n) + p * 3
    for _ in range(50):
        z = np.clip(z / z.sum() * 3, 0.001, 0.95)
    o = np.maximum(1.1, 0.8 / rng.dirichlet(np.ones(n) * 2))
    if miss:
        o[0] = np.nan
    return pd.DataFrame({"race_id": "x", "um": range(1, n + 1), "horse_id": "h", "horse_name": "n", "win_probability": p, "top3_probability": z, "odds_win": o,
                         "odds_place_low": np.nan, "odds_place_high": np.nan})


class Core(unittest.TestCase):
    def test_adapter(self):
        adapter.check(race())
        b = race(); b.loc[0, "win_probability"] += 0.2
        with self.assertRaises(ValueError): adapter.check(b)
        self.assertEqual(adapter.combo_key("sanrentan", "6->3->5"), (6, 3, 5))
        self.assertEqual(adapter.combo_key("sanrenpuku", "6-3-5"), (3, 5, 6))

    def test_tensor(self):
        for n in (3, 5, 8, 18):
            d = race(n) if n > 3 else race(4).iloc[:3]
            T = om.tensor(d.win_probability.to_numpy(), d.top3_probability.to_numpy(), PRM["order_raw"])
            self.assertAlmostEqual(T.sum(), 1, 9)
            P = om.Probs(d.um, T, 8)
            um = list(d.um)
            s = lambda t, cs: sum(P.prob(t, c) for c in cs)
            self.assertAlmostEqual(s("tan", [(u,) for u in um]), 1, 9)
            self.assertAlmostEqual(s("fuku", [(u,) for u in um]), 3, 9)
            self.assertAlmostEqual(s("umaren", combinations(um, 2)), 1, 9)
            self.assertAlmostEqual(s("umatan", permutations(um, 2)), 1, 9)
            self.assertAlmostEqual(s("wide", combinations(um, 2)), 3, 9)
            self.assertAlmostEqual(s("sanrenpuku", combinations(um, 3)), 1, 9)
            if n <= 8: self.assertAlmostEqual(s("sanrentan", permutations(um, 3)), 1, 9)

    def test_harville_by_hand(self):
        P = om.Probs([1, 2, 3, 4], om.tensor(np.array([.4, .3, .2, .1]), np.full(4, .75), om.HARVILLE), 8)
        self.assertAlmostEqual(P.prob("sanrentan", (1, 2, 3)), .4 * .3 / .6 * .2 / .3, 9)
        self.assertAlmostEqual(P.prob("umaren", (1, 2)), .4 * .3 / .6 + .3 * .4 / .7, 9)

    def test_any_hit(self):
        d = race(9)
        P = om.Probs(d.um, om.tensor(d.win_probability.to_numpy(), d.top3_probability.to_numpy(), PRM["order_raw"]))
        box = tk.trio_box([1, 2, 3, 4])
        self.assertAlmostEqual(P.any_hit(box), sum(P.prob(*t) for t in box), 9)
        self.assertAlmostEqual(P.any_hit(tk.merge(tk.tan(1), tk.tri_first(1, [2, 3, 4]))), P.prob("tan", (1,)), 9)
        self.assertAlmostEqual(P.any_hit(tk.fuku(2)), P.prob("fuku", (2,)), 9)
        self.assertAlmostEqual(P.any_hit([("wide", (1, 2))]), P.prob("wide", (1, 2)), 9)
        self.assertEqual(om.Probs(range(1, 8), om.tensor(np.full(7, 1 / 7), np.full(7, 3 / 7), om.HARVILLE)).place_k, 2)

    def test_counts(self):
        p = [2, 3, 4, 5, 6]
        for got, want in ((tk.trio_box([1] + p), comb(6, 3)), (tk.trio_axis1(1, p), comb(5, 2)), (tk.trio_axis2(1, 2, p[1:]), 4), (tk.tri_box([1, 2, 3, 4]), 24), (tk.tri_first(1, p), 20),
                          (tk.tri_first2(1, 2, p[1:]), 4), (tk.tri_axis1_multi(1, p), 60), (tk.tri_axis2_multi(1, 2, p[1:]), 24), (tk.tri_form([1], [2, 3, 4], p), 12),
                          (tk.trio_form([1], [2, 3], [2, 3, 4]), 3), (tk.pair_box("umatan", [1, 2, 3]), 6), (tk.pair_flow("wide", 1, [1, 2, 3]), 2)):
            self.assertEqual(len(got), want)
            self.assertEqual(len(set(got)), want)
            self.assertTrue(all(len(set(c)) == len(c) for _, c in got))

    def test_ev(self):
        d = race(); r = RaceEV(d, PRM)
        q = r.quote("tan", (3,))
        self.assertAlmostEqual(q["ev_raw"], d.win_probability[2] * d.odds_win[2], 9)
        self.assertEqual((q["source"], r.quote("sanrentan", (1, 2, 3))["source"]), ("実オッズ", "推定"))
        self.assertAlmostEqual(est_odds(0.1, {"a": np.log(.75), "b": 1}), 7.5, 9)
        s = summary(r, [("tan", (3,), 1000)])
        self.assertAlmostEqual(s["back_cor"] - 1000, s["profit_cor"], 9)
        self.assertAlmostEqual(s["hit_cor"], q["prob_cor"], 9)
        m = RaceEV(race(miss=True), PRM)                                  # 単勝オッズが欠けたら推定しない
        self.assertFalse(m.ok)
        self.assertTrue(np.isnan(m.quote("sanrenpuku", (1, 2, 3))["ev_cor"]))

    def test_place_range(self):
        d = race(); d["odds_place_low"], d["odds_place_high"] = 1.5, 2.5
        q = RaceEV(d, PRM, {("fuku", (1,)): 1.5}).quote("fuku", (1,))
        self.assertAlmostEqual(q["ev_cor"] / 1.5, q["ev_cor_high"] / 2.5, 9)

    def test_stake(self):
        self.assertEqual(stake.equal(3, 1000, [2, 0, 1]), [300, 300, 400])
        self.assertEqual(stake.equal(5, 300), [100, 100, 100, 0, 0])
        g = stake.grouped(["本線", "本線", "押さえ"], 3600)
        self.assertEqual(g, [1100, 1000, 900]); self.assertLessEqual(sum(g), 3600)
        self.assertTrue(all(x % 100 == 0 for x in g))
        self.assertEqual(stake.keep_positive([("tan", (1,), 100), ("tan", (2,), 100)], [0.9, 1.1]), [("tan", (2,), 100)])
        self.assertEqual(stake.keep_positive([("tan", (1,), 100)], [float("nan")]), [])

    def test_strategies(self):
        for n in (8, 12, 18):
            for _ in range(5):
                r = RaceEV(race(n), PRM); ro = st.roles(r)
                al = sum(ro.values(), [])
                self.assertEqual(sorted(al), sorted(r.um))                # 全馬がちょうど1つの役割
                for nm in st.NAMES:
                    b = st.build(r, ro, nm, 3600)
                    self.assertTrue(b and all(x[2] % 100 == 0 for x in b))
                    self.assertEqual(len({(x[0], x[1]) for x in b}), len(b))
                    t = sum(x[2] for x in b)
                    self.assertTrue(t == 3600 if nm != "本線・押さえ・穴" else 0 < t <= 3600, (nm, t))

    def test_settle(self):
        from backtest import settle, stats                                # 2026-12-13 阪神12R の払戻で確認
        pay = {("tan", (6,)): 300, ("sanrenpuku", (3, 5, 6)): 570, ("sanrentan", (6, 3, 5)): 2450, ("wide", (3, 5)): 260}
        bets = [(t, c, 200, "") for t, c in tk.merge(tk.tan(6), tk.trio_axis1(6, [3, 5, 1]), tk.tri_axis1_multi(6, [3, 5]), [("wide", (5, 3))])]
        self.assertEqual(sum(settle(bets, pay)), 2 * (300 + 570 + 2450 + 260))
        d = pd.DataFrame({"投資": [100] * 4, "払戻": [0, 0, 350, 0], "点数": 1, "期待払戻": 80.0, "date": "2026-01-01"})
        s = stats(d)
        self.assertEqual((s["収支"], s["最大の落ち込み"], s["最長連敗"], s["回収率%"]), (-50, 200, 2, 87.5))


if __name__ == "__main__":
    unittest.main()
