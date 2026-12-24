# -*- coding: utf-8 -*-
"""python -m unittest tests.test_mapshape"""
import unittest

import numpy as np

import mapshape


class MapShape(unittest.TestCase):
    def test_flow_removes_overall_speed(self):
        a = [12.0, 11.0, 11.5, 12.0, 12.2, 11.8, 11.5, 12.0]
        b = [x * .99 for x in a]                                                 # 全体が1%速いだけなら、前半の速さはほとんど変わらない
        self.assertLess(abs(mapshape.flow_of(a)[0] - mapshape.flow_of(b)[0]), .02)
        c = [x - .3 if i < 3 else x for i, x in enumerate(a)]
        self.assertLess(mapshape.flow_of(c)[0], mapshape.flow_of(a)[0])          # 前半だけ速い → マイナス

    def test_flow_short_or_missing(self):
        self.assertTrue(np.isnan(mapshape.flow_of([])).all())
        self.assertTrue(np.isnan(mapshape.flow_of([12.0] * 6)[1]))               # 1200m には中盤が無い

    def test_information_is_not_mixed(self):
        """馬番・コースの傾向・ラップの式に、ほかの情報の値が入っていない"""
        own = {"gate": {"g"}, "course": {"cp", "cg"}, "laps": {"f1", "f2", "f3"}}
        for k in mapshape.USE:
            for t in mapshape.BLOCKS[k]:
                v = set(t.split("*")) - {"x", "y"} - ({"g"} if "cg" in t else set())
                self.assertTrue(v and v <= own[k], t)


if __name__ == "__main__":
    unittest.main()
