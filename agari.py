# -*- coding: utf-8 -*-
"""馬ごとの上がり3F(結果ページの「後3F」)とコーナー通過順を netkeiba から取得して ledger/horse_agari.csv に貯める

  python daily_job.py agari --minutes 600 --since 2023-01-01

  * 新しいレースから順にさかのぼる。すでに取得したレースは飛ばすので、途中で止めても続きから再開できる
  * 20レースごとに保存。1リクエストの間隔は config.REQUEST_INTERVAL 秒(netkeiba._get が守る)
  * 失敗したら最大3回まで、間隔をあけて再試行する
  * 上がりが1頭も取れないレース(中止など)は飛ばし、同じ回では取りに行かない
  * 上がりが 30〜45 秒の範囲外なら空にして保存する(clean)
  * rank_table() で馬ごとの「上がり順位」(レース内で速い順, 1=最速)を作れる
"""
import logging
import time

import pandas as pd

import config
import data_loader
import ledger

log = logging.getLogger("keiba")
FILE = "horse_agari.csv"
COLS = ["race_id", "um", "agari", "corners"]
SAVE_EVERY = 20
RETRIES = 3
PROGRESS_SEC = 180
AGARI_MIN, AGARI_MAX = 30.0, 45.0   # この範囲外の上がりは空にする(障害戦の約13秒台や、極端に遅い馬)


def load():
    """取得済みの台帳(race_id は文字列, um は整数)"""
    d = ledger.read(FILE, COLS)
    if len(d):
        d["race_id"] = d["race_id"].astype(str)
        d["um"] = pd.to_numeric(d["um"], errors="coerce").astype("Int64")
        d["agari"] = pd.to_numeric(d["agari"], errors="coerce")
    return d


def merge(*frames):
    """複数の台帳を合体し (race_id, um) で重複を除く(後に渡したほうを優先)"""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame(columns=COLS)
    d = pd.concat(frames, ignore_index=True)[COLS]
    d["race_id"] = d["race_id"].astype(str)
    d["um"] = pd.to_numeric(d["um"], errors="coerce").astype("Int64")
    d = d.dropna(subset=["um"]).drop_duplicates(["race_id", "um"], keep="last")
    return d.sort_values(["race_id", "um"], ascending=[False, True]).reset_index(drop=True)


def clean(d):
    """上がりが AGARI_MIN〜AGARI_MAX 秒の範囲外なら空(NaN)にする。行とコーナー通過順は残す"""
    d = d.copy()
    a = pd.to_numeric(d["agari"], errors="coerce")
    d["agari"] = a.where(a.between(AGARI_MIN, AGARI_MAX))
    return d


def record(rows):
    """新しく取った行を台帳に足して保存する(範囲外の上がりは空にする)。保存後の台帳を返す"""
    out = clean(merge(load(), pd.DataFrame(rows, columns=COLS)))
    _safe_write(out)
    return out


def _safe_write(df, tries=10):
    """一時ファイルに書いてから置き換える。ほかのプログラムが一瞬ファイルを開いていても、間隔をあけて再試行する"""
    import os
    p = ledger.path(FILE)
    tmp = p.with_suffix(".csv.tmp")
    for k in range(tries):
        try:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, p)
            return
        except OSError as e:
            log.warning("  保存失敗(%d/%d) %s", k + 1, tries, e)
            time.sleep(3 * (k + 1))
    raise OSError(f"{p} に保存できません")


def rank_table(df=None):
    """馬ごとの上がり順位。agari_rank: レース内で速い順(同タイムは同順位, 1=最速), agari_diff: 最速との差(秒)"""
    d = load() if df is None else df.copy()
    d = d.dropna(subset=["agari"])
    g = d.groupby("race_id")["agari"]
    d["agari_rank"] = g.rank(method="min").astype(int)
    d["agari_diff"] = (d["agari"] - g.transform("min")).round(1)
    return d


def target_races(since="2023-01-01"):
    """ml_dataset + 台帳(new_ml_rows)のうち since 以降のレース (race_id, date) を新しい順に"""
    parts = [pd.read_csv(data_loader.resolve_path(config.DATA_PATH), usecols=["race_id", "date"])]
    p = config.LEDGER_DIR / "new_ml_rows.csv"
    if p.exists():
        parts.append(pd.read_csv(p, usecols=["race_id", "date"]))
    r = pd.concat(parts, ignore_index=True)
    r["race_id"] = r["race_id"].astype(str)
    r["date"] = pd.to_datetime(r["date"], errors="coerce")
    r = r.dropna(subset=["date"]).drop_duplicates("race_id")
    r = r[r["date"] >= pd.Timestamp(since)]
    return r.sort_values(["date", "race_id"], ascending=False).reset_index(drop=True)


def _fetch(rid, date):
    import netkeiba
    last = None
    for k in range(RETRIES):
        try:
            info, horses, _ = netkeiba.fetch_result_full(rid, date)
            try:                                            # 同じページのレースラップ・通過順も保存(個別ラップの推定用)
                import racelaps
                racelaps.record_info(rid, info)
            except Exception as e:
                log.warning("  %s: レースラップの保存に失敗 %s", rid, e)
            return horses
        except Exception as e:
            last = e
            log.warning("  %s: 取得失敗(%d/%d) %s", rid, k + 1, RETRIES, e)
            time.sleep(5 * (k + 1))
    raise last


def build_job(minutes=150, since="2023-01-01"):
    t0 = time.time()
    races = target_races(since)
    have = set(load()["race_id"]) if len(load()) else set()
    todo = races[~races["race_id"].isin(have)]
    log.info("上がり3F: 対象 %d レース / 取得済み %d / 残り %d", len(races), len(races) - len(todo), len(todo))
    rows, done, n_horse, skipped, failed = [], 0, 0, [], []
    last_report = time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        if time.time() - t0 > minutes * 60:
            log.info("時間切れ(%.0f分)。残りは次回", minutes)
            break
        rid = r.race_id
        try:
            horses = _fetch(rid, str(r.date)[:10])
        except Exception:
            failed.append(rid)
            continue
        got = [{"race_id": rid, "um": int(h["um"]), "agari": h.get("agari"), "corners": h.get("corners") or ""}
               for h in horses if h.get("um") is not None]
        if not any(x["agari"] is not None for x in got):
            skipped.append(rid)
            log.info("  %s: 上がりが取れないので飛ばす(%d頭)", rid, len(got))
            continue
        rows += got
        done += 1
        n_horse += len(got)
        if done % SAVE_EVERY == 0:
            record(rows)
            rows = []
        if time.time() - last_report > PROGRESS_SEC:
            log.info("%d レース完了、残り %d (%d頭 / 飛ばし %d / 失敗 %d / %.0f分経過)",
                     done, len(todo) - i, n_horse, len(skipped), len(failed), (time.time() - t0) / 60)
            last_report = time.time()
    if rows:
        record(rows)
    tot = load()
    log.info("上がり3F 終了: 今回 %d レース / %d頭 取得、取れなかった %d レース(上がり無し %d, 通信失敗 %d)",
             done, n_horse, len(skipped) + len(failed), len(skipped), len(failed))
    log.info("台帳の合計: %d レース / %d頭", tot["race_id"].nunique(), len(tot))
    if skipped:
        log.info("上がり無し: %s", " ".join(skipped[:50]) + (" ..." if len(skipped) > 50 else ""))
    if failed:
        log.info("通信失敗: %s", " ".join(failed[:50]) + (" ..." if len(failed) > 50 else ""))
    return done, n_horse, skipped, failed
