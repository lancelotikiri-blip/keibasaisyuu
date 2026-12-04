# -*- coding: utf-8 -*-
"""自動運用(毎日の実行を想定)

  python daily_job.py backfill --start 2026-01-01        # 2026年の今日までのレース結果を取り込む(学習・テスト用データ)
  python daily_job.py daily                              # ①結果が出たレースを精算 ②明日以降のレースを予想 ③ホームページ更新
  python daily_job.py retrain                            # 取り込んだデータも含めてモデルを学習し直す
  python daily_job.py site                               # ホームページだけ作り直す

GitHub Actions(.github/workflows/daily.yml)から毎日自動で実行する想定。手元(Colab)でも同じコマンドで動く。
"""
import argparse
import logging
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import build_site
import config
import data_loader
import ledger
import names
import netkeiba
import predict_future
import preprocess
import settle

log = logging.getLogger("keiba")
JST = timezone(timedelta(hours=9))


def today_jst():
    return datetime.now(JST).date()


def daterange(a, b):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def known_race_ids():
    ids = set()
    try:
        base = pd.read_csv(data_loader.resolve_path(config.DATA_PATH), usecols=["race_id"])
        ids |= set(base["race_id"].astype(str))
    except Exception:
        pass
    nr = ledger.read("new_ml_rows.csv", usecols=["race_id"]) if (config.LEDGER_DIR / "new_ml_rows.csv").exists() else None
    if nr is not None and len(nr):
        ids |= set(nr["race_id"].astype(str))
    return ids


def cmd_backfill(a):
    start = date.fromisoformat(a.start)
    end = date.fromisoformat(a.end) if a.end else today_jst() - timedelta(days=1)
    known = known_race_ids()
    base = pd.read_csv(data_loader.resolve_path(config.DATA_PATH), usecols=["jockey", "trainer"])
    maps = names.build_maps(base)
    del base
    n_new = 0
    for d in daterange(start, end):
        if d.weekday() not in (5, 6, 0) and not a.all_days:      # JRAは土日(と月曜の祝日)開催。他の曜日は飛ばす
            continue
        try:
            ids = netkeiba.fetch_race_ids(d)
        except Exception as e:
            log.warning("%s: レース一覧を取得できません: %s", d, e)
            continue
        ids = [i for i in ids if i not in known]
        if not ids:
            continue
        rows, pays = [], []
        for rid in ids:
            try:
                info, horses, pay = netkeiba.fetch_result_full(rid, d)
                if not horses or info.get("surface") not in ("芝", "ダート"):
                    continue
                f = predict_future.build_rows(info, horses, {})
                f = names.canon(f, maps)
                f["time_diff_win"] = f["time_sec"] - f["time_sec"].min()
                f["is_win"], f["is_top3"] = (f["finish_rank"] == 1).astype(int), (f["finish_rank"] <= 3).astype(int)
                f["date"] = f["date"].dt.strftime("%Y-%m-%d")
                rows.append(f)
                pays += pay
            except Exception as e:
                log.warning("  %s の取り込みに失敗: %s", rid, e)
        if rows:
            ledger.append(pd.concat(rows, ignore_index=True), "new_ml_rows.csv")
            if pays:
                ledger.append(pd.DataFrame(pays), "payouts_new.csv")
            n_new += len(rows)
            log.info("%s: %dレースを取り込み (累計 %d)", d, len(rows), n_new)
    log.info("取り込み完了: %dレース", n_new)


def cmd_daily(a):
    today = today_jst()
    # ① 精算: 開催日が今日以前で、まだ精算していないレース
    pe = ledger.read("pending_entries.csv", low_memory=False)
    if len(pe):
        pe["date"] = pd.to_datetime(pe["date"])
        due = sorted(set(pe.loc[pe["date"].dt.date <= today, "race_id"].astype(str)))
        log.info("精算対象 %dレース", len(due))
        for rid in due:
            try:
                settle.main(["--race", rid])
            except SystemExit as e:
                log.info("  %s: 結果がまだ出ていません (%s)", rid, e)
            except Exception as e:
                log.warning("  %s: 精算に失敗: %s", rid, e)
    # ② 予想: 明日以降のレース(まとめて特徴量を作るので速い)
    items = []
    for k in range(1, config.PREDICT_DAYS_AHEAD + 1):
        d = today + timedelta(days=k)
        try:
            ids = netkeiba.fetch_race_ids(d)
        except Exception as e:
            log.warning("%s: レース一覧を取得できません: %s", d, e)
            continue
        for rid in ids:
            try:
                items.append(predict_future.fetch_inputs(rid, {"date": str(d)}))
            except Exception as e:
                log.warning("  %s: 出馬表を取得できません: %s", rid, e)
    log.info("予想対象 %dレース", len(items))
    if items:
        predict_future.analyze_batch(items, want_pedigree=a.pedigree, quiet=True)
    # ③ ホームページ
    build_site.build()


def cmd_retrain(a):
    import train_model
    train_model.main(["--trials", str(a.trials)] if a.trials else [])
    build_site.build()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--start", default="2026-01-01")
    b.add_argument("--end")
    b.add_argument("--all-days", action="store_true")
    d = sub.add_parser("daily")
    d.add_argument("--pedigree", action="store_true")
    r = sub.add_parser("retrain")
    r.add_argument("--trials", type=int)
    sub.add_parser("site")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    {"backfill": cmd_backfill, "daily": cmd_daily, "retrain": cmd_retrain, "site": lambda a: build_site.build()}[a.cmd](a)


if __name__ == "__main__":
    main()
