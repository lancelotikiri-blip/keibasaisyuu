# -*- coding: utf-8 -*-
"""レースのハロンラップと、コーナー通過順(差の記号つき)を netkeiba の結果ページから取って ledger/race_laps.csv に貯める。
個別ラップの推定(lap_est.py)に使う。

  python daily_job.py racelaps --minutes 120 --since 2026-01-01

  * 新しいレースから順にさかのぼる。取得済みは飛ばすので、途中で止めても続きから再開できる
  * 20レースごとに保存(一時ファイル → 置き換え)。失敗は最大3回まで再試行
  * agari.py の取得でも同じページを読むので、そのときに一緒に保存する(record_info)
  列: race_id, laps("12.1-11.0-…"), c1〜c4(各コーナーの通過順の文字列。例 "9,14(3,16)-5")、
      win_um / win_laps(勝ち馬の個別ラップ。ページで無料表示される1行だけ。無いレースは "-")。推定の答え合わせ用
"""
import logging
import os
import time

import pandas as pd

import config

log = logging.getLogger("keiba")
FILE = "race_laps.csv"
COLS = ["race_id", "laps", "c1", "c2", "c3", "c4", "win_um", "win_laps"]
SAVE_EVERY, RETRIES, PROGRESS_SEC = 20, 3, 180


def path():
    return config.LEDGER_DIR / FILE


def load():
    p = path()
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    d = pd.read_csv(p, dtype=str, encoding="utf-8-sig")
    for c in COLS:
        if c not in d:
            d[c] = None
    return d[COLS]


def _row(rid, info):
    laps = info.get("laps") or []
    cg = info.get("corner_text") or {}
    if not laps:
        return None
    r = {"race_id": str(rid), "laps": "-".join(f"{x:.1f}" for x in laps)}
    for c in range(1, 5):
        r[f"c{c}"] = cg.get(c)
    wl = info.get("win_laps") or []
    r["win_um"] = str(info.get("win_um")) if wl else "-"
    r["win_laps"] = "-".join(f"{x:.1f}" for x in wl) if wl else "-"
    return r


def _save(rows):
    if not rows:
        return
    d = pd.concat([load(), pd.DataFrame(rows)], ignore_index=True).drop_duplicates("race_id", keep="last")
    tmp = path().with_suffix(".tmp")
    d.to_csv(tmp, index=False, encoding="utf-8-sig")
    for k in range(10):
        try:
            os.replace(tmp, path())
            return
        except PermissionError:
            time.sleep(1 + k)
    raise PermissionError(path())


def record_info(rid, info):
    """結果ページを読んだついでに1レース分を保存(agari.py から呼ぶ)"""
    r = _row(rid, info)
    if r:
        _save([r])


def target_races(since="2026-01-01"):
    """取得の対象: 台帳(new_ml_rows)と ml_dataset のレースのうち since 以降。新しい順"""
    import data_loader
    d = data_loader.load_data()
    d = d[(pd.to_datetime(d["date"]) >= pd.Timestamp(since)) & (d.get("is_jump", 0) != 1)]
    r = d[["race_id", "date"]].drop_duplicates("race_id")
    r["race_id"] = r["race_id"].astype(str)
    return r.sort_values(["date", "race_id"], ascending=False).reset_index(drop=True)


def build_job(minutes=120, since="2026-01-01"):
    import netkeiba
    t0, last = time.time(), time.time()
    races = target_races(since)
    cur = load()
    have = set(cur.loc[cur["win_laps"].notna(), "race_id"].astype(str))     # 勝ち馬のラップの列が無い古い行は取り直す
    todo = races[~races["race_id"].isin(have)]
    log.info("レースラップ: 対象 %d レース / 取得済み %d / 残り %d", len(races), len(races) - len(todo), len(todo))
    rows, done, failed, empty = [], 0, [], 0
    for i, r in enumerate(todo.itertuples(), 1):
        if time.time() - t0 > minutes * 60:
            log.info("時間切れ(%.0f分)。残りは次回", minutes)
            break
        info = None
        for k in range(RETRIES):
            try:
                info = netkeiba.fetch_result_full(r.race_id, str(r.date)[:10])[0]
                break
            except Exception as e:
                log.warning("  %s: 取得失敗(%d/%d) %s", r.race_id, k + 1, RETRIES, e)
                time.sleep(5 * (k + 1))
        if info is None:
            failed.append(r.race_id)
            continue
        row = _row(r.race_id, info)
        if row is None:
            empty += 1
            continue
        rows.append(row); done += 1
        if done % SAVE_EVERY == 0:
            _save(rows); rows = []
        if time.time() - last > PROGRESS_SEC:
            log.info("%d レース完了、残り %d (ラップ無し %d / 失敗 %d / %.0f分経過)", done, len(todo) - i, empty, len(failed), (time.time() - t0) / 60)
            last = time.time()
    _save(rows)
    log.info("レースラップ 終了: 今回 %d レース、ラップ無し %d、失敗 %d。台帳の合計 %d レース", done, empty, len(failed), len(load()))
    return done, failed
