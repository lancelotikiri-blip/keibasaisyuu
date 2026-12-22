# -*- coding: utf-8 -*-
"""python -m unittest tests.test_class"""
import unittest

import pandas as pd

import data_loader
import graded_races

OP = "1回 東京 8日目 サラ系４歳以上 オープン (国際)(指) 定量 16頭 本賞金:"
ROWS = [  # レース名, 条件の文字列, 格, 1着賞金, 元のclass_rank, 正しい格, 正しいclass_rank
    ("フェブラリーS", OP + "15000,6000,3800,2300,1500万円", "GI", 1.5e8, 8, "GI", 8),
    ("フローラS", OP + "5200,2100,1300,780,520万円", "GII", 5.2e7, 7, "GII", 7),
    ("京阪杯", OP + "4100,1600,1000,620,410万円", "GIII", 4.1e7, 5, "GIII", 6),
    ("府中牝馬S", OP + "3800,1500,950,570,380万円", "GIII", 3.8e7, 7, "GIII", 6),
    ("クリスマスローズS", OP + "1700,680,430,260,170万円", None, 1.7e7, 7, None, 5),
    ("ポルックスS", OP + "2200,880,550,330,220万円", "GI", 2.2e7, 8, None, 5),
    ("ディセンバーS", OP + "2400,960,600,360,240万円", "L", 2.4e7, 5, "L", 5),
    ("寒椿賞", "4回 中京 6日目 サラ系２歳 １勝クラス 馬齢 14頭 本賞金:1140,460,290,170,114万円", None, 1.14e7, None, None, 2),
    ("飛騨S", "4回 中京 1日目 サラ系３歳以上 ３勝クラス ハンデ 14頭 本賞金:1870,750,470,280,187万円", "GI", 1.87e7, 8, None, 4),
    ("新しいGI", OP + "10000,4000,2500,1500,1000万円", "GI", 1e8, 8, "GI", 8),
]


class ClassRank(unittest.TestCase):
    def test_rows(self):
        d = pd.DataFrame([r[:5] for r in ROWS], columns=["race_name", "class_text", "grade", "prize_1", "class_rank"])
        d["race_id"] = range(len(d))
        o = data_loader.fix_class_rank(d)
        for r, g, c in zip(ROWS, o["grade"], o["class_rank"]):
            self.assertEqual((None if pd.isna(g) else g, c), (r[5], r[6]), r[0])

    def test_base_rows_keep_grade(self):       # 過去データの行(条件の文字列なし)の GI はそのまま
        d = pd.DataFrame({"race_id": [1], "race_name": ["有馬記念"], "class_text": [None], "grade": ["GI"], "prize_1": [5e8], "class_rank": [8]})
        o = data_loader.fix_class_rank(d)
        self.assertEqual((o["grade"][0], o["class_rank"][0]), ("GI", 8))

    def test_name(self):
        self.assertEqual(graded_races.lookup("クリスマスローズS"), "")
        self.assertEqual(graded_races.lookup("ローズS"), "G2")


if __name__ == "__main__":
    unittest.main()
