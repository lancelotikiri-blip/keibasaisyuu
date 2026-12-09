# -*- coding: utf-8 -*-
"""台帳 (new_ml_rows.csv) のレースの 馬場状態・天気・コースの向き を netkeiba の結果ページから取り直す。

  python tools/keiba_loop/fetch_race_conditions.py [--out ledger/race_conditions.csv]

取得済みのレースは飛ばす (途中で止めても続きから)。アクセス間隔は config.REQUEST_INTERVAL。
"""
import argparse
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import netkeiba  # noqa: E402

COLS = ["race_id", "going", "weather", "course_dir", "course_ring"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.LEDGER_DIR / "race_conditions.csv"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    rids = pd.read_csv(config.LEDGER_DIR / "new_ml_rows.csv", usecols=["race_id"], dtype=str).race_id.unique().tolist()
    done = set(pd.read_csv(out, dtype=str).race_id) if out.exists() else set()
    todo = [r for r in rids if r not in done]
    print(f"対象 {len(rids)} レース / 取得済み {len(done)} / 残り {len(todo)}", flush=True)
    buf, t0 = [], time.time()
    for i, rid in enumerate(todo, 1):
        try:
            info = netkeiba._parse_info(netkeiba._get(f"https://race.netkeiba.com/race/result.html?race_id={rid}"), rid)
            buf.append({c: info.get(c) for c in COLS} | {"race_id": rid})
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {rid}: {e}", flush=True)
        if len(buf) >= 50 or i == len(todo):
            pd.DataFrame(buf, columns=COLS).to_csv(out, mode="a", header=not out.exists(), index=False)
            buf = []
            print(f"[{i}/{len(todo)}] {time.time()-t0:.0f}s", flush=True)
    d = pd.read_csv(out, dtype=str)
    print("going 取得率 %.3f / weather %.3f" % (d.going.notna().mean(), d.weather.notna().mean()))


if __name__ == "__main__":
    main()
