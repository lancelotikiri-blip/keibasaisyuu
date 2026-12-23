# -*- coding: utf-8 -*-
"""python -m unittest tests.test_shadow"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
import derivedfeat
import shadow


class Shadow(unittest.TestCase):
    def setUp(self):
        self.keep = config.LEDGER_DIR
        self.t = tempfile.TemporaryDirectory()
        config.LEDGER_DIR = Path(self.t.name)

    def tearDown(self):
        config.LEDGER_DIR = self.keep
        self.t.cleanup()

    def write(self, at="2026-12-26 09:00"):
        s = pd.DataFrame([("1", 1, .5, .2), ("1", 2, .3, .7), ("1", 3, .2, .1), ("2", 1, .6, .6), ("2", 2, .4, .4)], columns=["race_id", "um", "p_now", "p_plus"])
        s = s.assign(date="2026-12-26", post_time="10:00", at=at, odds=2.0, p3_now=.5, p3_plus=.5)
        s[shadow.COLS].to_csv(config.LEDGER_DIR / shadow.FILE, index=False)
        pd.DataFrame({"race_id": ["1", "1", "1", "2", "2"], "um": [1, 2, 3, 1, 2], "finish_rank": [2, 1, np.nan, 1, 2], "odds": [2.0, 4.0, 9.0, 1.5, 3.0]}).to_csv(config.LEDGER_DIR / "new_ml_rows.csv", index=False)

    def test_compare(self):
        self.write()
        c = shadow.compare()
        self.assertEqual(c["races"], 2)
        self.assertAlmostEqual(c["loss"]["now"], -(np.log(.3 / .8) + np.log(.6)) / 2)          # 結果の無い3番を除いてならす
        self.assertAlmostEqual(c["loss"]["plus"], -(np.log(.7 / .9) + np.log(.6)) / 2)
        self.assertEqual((c["top1"]["now"], c["top1"]["plus"]), (50, 100))
        self.assertAlmostEqual(c["roi"]["plus"], (400 + 150) / 2)
        self.assertFalse(c["switch"])                                                           # レース数が足りない

    def test_after_start_is_ignored(self):
        self.write(at="2026-12-26 10:05")
        self.assertIsNone(shadow.compare())

    def test_no_file(self):
        self.assertIsNone(shadow.compare())

    def test_asof_uses_only_earlier_days(self):
        d = pd.DataFrame({"k": ["a"] * 4, "date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-03-01"]), "v": [1.0, 3.0, 5.0, 7.0]})
        np.testing.assert_allclose(derivedfeat.asof(d, ["k"], "v", 1.0), [0, 0, 4 / 3, 9 / 4])
        np.testing.assert_allclose(derivedfeat.asof(d, ["k"], "v", 1.0, 30), [0, 0, 4 / 3, 0])


if __name__ == "__main__":
    unittest.main()
