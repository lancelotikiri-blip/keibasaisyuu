# -*- coding: utf-8 -*-
"""python -m unittest tests.test_names"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import harmonize
import names
import pedigree


def base():
    J = [("§島 克駿", "2025-01-05"), ("石神 深", "2018-01-06"), ("石神 深", "2025-01-05"), ("角田 大", "2021-05-01"), ("角田 大", "2023-05-01"), ("角田 大", "2025-01-05"),
         ("C.ルメール", "2025-01-05"), ("A.ルメートル", "2025-01-05"), ("M.デムーロ", "2025-01-05"), ("C.デムーロ", "2025-01-05"), ("R.キング", "2025-01-05"), ("T.マーカンド", "2025-01-05"), ("横山 武史", "2025-01-05")]
    d = pd.DataFrame(J, columns=["jockey", "date"])
    d["trainer"] = (["§野 泰之", "§ 哲英", "氏 矢嶋", "レーシング矢嶋", "佐々木晶三", "古賀 慎明"] + ["国枝 栄"] * 7)
    return names.clean_base(d)


class Names(unittest.TestCase):
    def setUp(self):
        self.b = base()
        self.m = names.build_maps(self.b)
        self.m["_pairs"] = {}

    def one(self, s, col="jockey"):
        return names.canon(pd.DataFrame({col: [s]}), self.m)[col].iloc[0]

    def test_base(self):
        self.assertEqual(self.b["jockey"].tolist()[:6], ["鮫島 克駿", "石神 深", "石神 深道", "角田 大和", "角田 大", "角田 大和"])
        self.assertEqual(self.b["trainer"].tolist()[:4], ["辻野 泰之", "辻 哲英", "矢嶋 大樹", "矢嶋 大樹"])

    def test_other_person(self):
        d = names.clean_base(pd.DataFrame({"jockey": ["§島 克", "§島 克駿"]}))
        self.assertEqual(d["jockey"].tolist(), ["§島 克", "鮫島 克駿"])

    def test_new(self):
        for a, b in (("鮫島克駿", "鮫島 克駿"), ("▲石神深道", "石神 深道"), ("角田大和", "角田 大和"), ("ルメール", "C.ルメール"), ("マーカン", "T.マーカンド"), ("横山武", "横山 武史")):
            self.assertEqual(self.one(a), b)
        for a, b in (("辻野泰之", "辻野 泰之"), ("矢嶋大樹", "矢嶋 大樹"), ("佐々木", "佐々木晶三"), ("古賀", "古賀 慎明")):
            self.assertEqual(self.one(a, "trainer"), b)

    def test_ambiguous(self):
        for a in ("デムーロ", "キング", "ルメ", "新人太郎"):      # 1人に決まらない・知らない名前はそのまま
            self.assertEqual(self.one(a), a)

    def test_horse_mark(self):
        d = names.clean_base(pd.DataFrame({"name": ["§ゴリアット", "§§ヒロミ", "ゴリアット", None], "horse_key": ["§ゴリアット_2020", "§§ヒロミ_2015", "ゴリアット_2020", None]}))
        self.assertEqual(d["name"].tolist()[:3], ["ゴリアット", "ヒロミ", "ゴリアット"])
        self.assertEqual(d["horse_key"].tolist()[:3], ["ゴリアット_2020", "ヒロミ_2015", "ゴリアット_2020"])
        self.assertTrue(d.iloc[3].isna().all())

    def test_birth_region(self):
        h = pd.DataFrame({"horse_key": ["ア_2020"] * 3 + ["イ_2021"] * 2, "birth_region": ["浦河", "浦河", "千葉", "米", "英"], "v": 1})
        self.assertEqual(harmonize._most(h, "birth_region").to_dict(), {"ア_2020": "浦河", "イ_2021": "英"})

    def test_pedigree_mark(self):
        p = pd.DataFrame({"horse_key": ["ア_2020", "§ア_2020", "§イ_2021", "ウ_2022"], "name": ["ア", "§ア", "§イ", "ウ"], "sire": [np.nan, "父1", "父2", np.nan]})
        with mock.patch.object(pedigree.ledger, "read", return_value=p):
            r = pedigree.load_pedigree()
        self.assertEqual(r["horse_key"].tolist(), ["ア_2020", "イ_2021", "ウ_2022"])      # 同じ馬は血統のある行だけ残す
        self.assertEqual(r["sire"].tolist()[:2], ["父1", "父2"])


if __name__ == "__main__":
    unittest.main()
