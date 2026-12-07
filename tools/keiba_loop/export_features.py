# -*- coding: utf-8 -*-
"""本番と同じ前処理 (preprocess.filter_rows + add_features) で特徴量を作り、分析用に書き出す.

  python tools/keiba_loop/export_features.py --out analysis/features.csv.gz [--since 2018-01-01]

出力には特徴量 + race_id/date/horse_key/um/finish_rank/odds/win_return と、上がり3F・通過順 (agari_3f, pos_pct_c1 等。
当該レースの値 = レース後情報なので、そのまま特徴量にはしない。agari3f_features.py で前走以前の値に変換して使う) を含む。
"""
import argparse
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import data_loader  # noqa: E402
import preprocess  # noqa: E402

KEEP = ["race_id", "date", "horse_key", "um", "finish_rank", "odds", "win_return", "place_return",
        "venue", "surface", "distance", "going", "field_size", "agari_3f", "pos_c1", "pos_pct_c1", "pos_first_corner"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/features.csv.gz")
    ap.add_argument("--since", default=None, help="この日以降だけ書き出す (特徴量の計算自体は全期間で行う)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    d = preprocess.add_features(preprocess.filter_rows(data_loader.load_data()))
    nums, cats = preprocess.feature_names()
    extra = [c for c in getattr(config, "AGARI_FEATURES", []) if c in d.columns]   # 評価用(学習に使っていなくても書き出す)
    cols = list(dict.fromkeys(KEEP + [c for c in nums + cats + extra if c in d.columns]))
    d = d[cols]
    if a.since:
        d = d[d["date"] >= a.since]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"wrote {out}: {len(d):,} rows x {len(cols)} cols; features={len(nums) + len(cats)}")


if __name__ == "__main__":
    main()
