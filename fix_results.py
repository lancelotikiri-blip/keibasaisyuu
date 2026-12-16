"""ml_dataset の着順が欠けたレースを netkeiba の結果ページで取り直す。

ml_dataset.csv.gz の一部のレース(2015〜2025年に89レース・949頭)で、上位の数頭以外の着順・タイムが空になり、
着差の列に体重の増減とタイムが連結した文字が入っている(元データの読み取りのずれ)。
そのままだと学習・検証で残った上位の馬だけが使われ、結果で馬を選んだのと同じになる(勝率・回収率が高く出る)。

ml_dataset.csv.gz は変えずに、取り直した着順を ledger/result_fix.csv に保存し、data_loader.load_data で上書きする。
使い方: python fix_results.py   (取り直していない壊れたレースだけ取る。1レース約1秒)
"""
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
COLS = ["race_id", "um", "finish_rank", "time_sec", "time_diff_win", "status"]


def path():
    return Path(config.LEDGER_DIR) / "result_fix.csv"


def broken_races(df):
    """着順が空で、取消・中止などの印も無い馬がいるレース"""
    st = df["status"].astype(object) if "status" in df.columns else pd.Series(np.nan, index=df.index)
    bad = df["finish_rank"].isna() & st.isna()
    return sorted(df.loc[bad, "race_id"].astype(str).unique())


def load():
    p = path()
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(p, dtype={"race_id": str})


def apply(df):
    """df(ml_dataset ＋ 台帳の行)に取り直した着順を上書きする"""
    fx = load()
    if fx.empty:
        return df
    fx = fx.drop_duplicates(["race_id", "um"], keep="last")
    rid = df["race_id"].astype(str)
    key = pd.MultiIndex.from_arrays([rid, pd.to_numeric(df["um"], errors="coerce")])
    fk = pd.MultiIndex.from_arrays([fx["race_id"].astype(str), pd.to_numeric(fx["um"], errors="coerce")])
    pos = fk.get_indexer(key)
    hit = pos >= 0
    if not hit.any():
        return df
    for c in ("finish_rank", "time_sec", "time_diff_win"):
        if c in df.columns:
            col = pd.to_numeric(df[c], errors="coerce").astype("float64")
            col[hit] = pd.to_numeric(fx[c], errors="coerce").values[pos[hit]]
            df[c] = col.astype(df[c].dtype) if df[c].dtype.kind == "f" else col
    if "finish_pos" in df.columns:
        fp = pd.to_numeric(df["finish_pos"], errors="coerce").astype("float64")
        fp[hit] = pd.to_numeric(fx["finish_rank"], errors="coerce").values[pos[hit]]
        df["finish_pos"] = fp
    if "status" in df.columns:
        st = df["status"].astype(object)
        s = fx["status"].astype(object).values[pos[hit]]
        st[hit] = np.where(pd.isna(s), st[hit], s)
        df["status"] = st
    if "margin_raw" in df.columns:                       # 連結した壊れた文字は消す
        mr = df["margin_raw"].astype(object)
        mr[hit] = np.nan
        df["margin_raw"] = mr
    log.info("  着順の取り直しを反映: %s 頭 (%s レース)", f"{int(hit.sum()):,}", rid[hit].nunique())
    return df


def fetch(race_ids, sleep=1.0):
    import netkeiba
    old = load()
    done = set(old["race_id"].astype(str))
    rows, fail = [], []
    for i, rid in enumerate([r for r in race_ids if r not in done]):
        try:
            info, horses, _ = netkeiba.fetch_result_full(rid)
            win = [h["time_sec"] for h in horses if h.get("finish_rank") == 1 and h.get("time_sec")]
            for h in horses:
                fr = h.get("finish_rank")
                rows.append({"race_id": rid, "um": h["um"], "finish_rank": fr, "time_sec": h.get("time_sec"),
                             "time_diff_win": (h["time_sec"] - win[0]) if (win and h.get("time_sec") and fr) else np.nan,
                             "status": np.nan if fr else "競走中止"})
            if not horses:
                fail.append(rid)
        except Exception as e:
            log.warning("取得に失敗 %s: %s", rid, e)
            fail.append(rid)
        if (i + 1) % 10 == 0:
            log.info("  %d レース取得", i + 1)
        time.sleep(sleep)
    if rows:
        out = pd.concat([old, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
        out.to_csv(path(), index=False)
    return len({r["race_id"] for r in rows}), fail


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import data_loader                    # ml_dataset だけを見る(台帳の行の着順なしは取消・中止で、壊れていない)
    df = pd.read_csv(data_loader.resolve_path(config.DATA_PATH), low_memory=False, usecols=["race_id", "um", "finish_rank", "status"])
    ids = broken_races(df)
    log.info("着順が欠けたレース: %d", len(ids))
    n, fail = fetch(ids)
    log.info("取り直し %d レース / 失敗 %d %s", n, len(fail), fail[:10])


if __name__ == "__main__":
    main()
