# -*- coding: utf-8 -*-
"""検証用の過去予測(1着率・3着内率)を 2019〜2026年について作る。既存モデルの学習関数を呼ぶだけで、保存済みモデルは変えない

  各年は、その年より前のデータだけで学習する。未来情報を外すため、このプロセスの中だけで次の2つを差し替える
    ・走破指数の基準は2018年までで推定(保存済みの speed_params.json は全期間で推定されているため)
    ・day_variant(当日の馬場の速さ)は使わない
  python -m bet_strategy.make_history      # 約12分。出力 bet_strategy/output/history_年.csv.gz
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bet_strategy" / "output"
sys.path.insert(0, str(ROOT))
import abilitymodel  # noqa: E402
import config  # noqa: E402
import data_loader  # noqa: E402
import preprocess  # noqa: E402
import speedfig  # noqa: E402

KEEP = ["race_id", "um", "name", "horse_key", "date", "race_no", "venue", "race_name", "surface", "distance", "field_size", "class_rank", "odds", "finish_rank"]


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    raw = preprocess.filter_rows(data_loader.load_data())
    params = speedfig.fit(raw[pd.to_datetime(raw["date"]) < "2019-01-01"])
    speedfig.load = lambda: params
    config.HISTORY_FEATURES = [c for c in config.HISTORY_FEATURES if c != "day_variant"]
    d = abilitymodel.add_features(preprocess.add_features(raw))
    for y in range(2019, 2027):
        b, _ = abilitymodel.train_on(d[d["date"] < pd.Timestamp(f"{y}-01-01")].reset_index(drop=True))
        bad = [c for c in b["encoder"].nums if c in abilitymodel.MARKET or c == "day_variant" or "sire" in c]
        assert not bad, f"使ってはいけない特徴量: {bad}"
        te = d[(d["date"].dt.year == y) & d["finish_rank"].notna()].reset_index(drop=True)
        o = te[[c for c in KEEP if c in te]].copy()
        o["pw"], o["p3"], _ = abilitymodel.predict_all(b, te)
        o.to_csv(OUT / f"history_{y}.csv.gz", index=False)
        print(y, len(o), f"{time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
