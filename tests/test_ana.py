# -*- coding: utf-8 -*-
"""python -m unittest tests.test_ana"""
import unittest

import marks

N = float("nan")


def run(r=1, s=1, u=1, pop=8, odds=25.0, n=10, **k):
    f = lambda v, d: [v] + [d] * (n - 1)
    return marks.ana(f(r, 9), f(s, 9), f(u, 0), f(pop, 1), f(odds, 2.0), **k)[0]


class Ana(unittest.TestCase):
    def test_on(self):
        self.assertEqual(run()["why"], list(marks.ANA_WHY))
        for k in ({"r": 4}, {"s": 4}, {"u": 0}):
            self.assertTrue(run(**k)["on"])
            self.assertEqual(len(run(**k)["why"]), 2)

    def test_needs_two(self):
        self.assertIsNone(run(r=4, s=4))
        self.assertIsNone(run(s=N, u=N))                 # 過去の走りが無い馬

    def test_range(self):
        for k in ({"pop": 5}, {"odds": 9.9}, {"odds": 100.1}, {"n": 7}, {"class_rank": 0.0}, {"surface": "障害"}, {"pop": None, "odds": N}):
            self.assertFalse(run(**k)["on"], k)
        for k in ({"pop": 6}, {"odds": 10.0}, {"odds": 100.0}, {"n": 8}, {"class_rank": 1.0}):
            self.assertTrue(run(**k)["on"], k)


if __name__ == "__main__":
    unittest.main()
