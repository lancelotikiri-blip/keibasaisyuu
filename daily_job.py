# -*- coding: utf-8 -*-
"""自動運用(毎日の実行を想定)

  python daily_job.py backfill --start 2026-01-01        # 2026年の今日までのレース結果を取り込む(学習・テスト用データ)
  python daily_job.py daily                              # ①結果が出たレースを精算 ②明日以降のレースを予想 ③ホームページ更新
  python daily_job.py odds                               # 開催日の日中(30分おき): オッズを記録し、オッズ変動を使って買い目を作り直す
  python daily_job.py retrain                            # 取り込んだデータも含めてモデルを学習し直す
  python daily_job.py site                               # ホームページだけ作り直す

GitHub Actions(.github/workflows/daily.yml)から毎日自動で実行する想定。手元(Colab)でも同じコマンドで動く。
"""
import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import build_site
import config
import data_loader
import ledger
import names
import netkeiba
import odds_track
import predict_future
import rush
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
    base = pd.read_csv(data_loader.resolve_path(config.DATA_PATH), usecols=["jockey", "trainer", "date"])
    maps = names.build_maps(names.clean_base(base))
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
    try:                                             # 馬場を加味した展開予想のモデルがまだ無ければ作る(初回だけ。以後は毎週の retrain)
        import pace_going
        if not pace_going.exists():
            cmd_pacefit(a)
    except Exception as e:
        log.warning("展開予想(馬場あり)の学習に失敗: %s", e)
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
        odds_track.record_items(items)          # 前日のオッズも記録しておく(変動の分析用)
        predict_future.analyze_batch(items, want_pedigree=True, quiet=True)
    odds_track.prune()
    # ③ ホームページ
    build_site.build()


def cmd_odds(a):
    """開催日の日中に30分おきに実行: 各馬券のオッズを記録 → まだ始まっていないレースの予想と買い目を、オッズの変動を使って作り直す"""
    now = datetime.now(JST)
    today = now.date()
    try:
        ids = netkeiba.fetch_race_ids(today)
    except Exception as e:
        log.warning("レース一覧を取得できません: %s", e)
        return
    if not ids:
        log.info("%s は開催がありません。終了します。", today)
        return
    pr = ledger.read("predictions.csv")
    ptime = {}
    if len(pr):
        ptime = dict(zip(pr["race_id"].astype(str), pr["post_time"].astype(str)))
    items = []
    for rid in ids:
        pt = ptime.get(rid)
        m = odds_track.mins_to_post(str(today), pt, now) if pt else None
        if m is not None and m < a.min_mtp:
            continue                                   # 締切間近か、始まったレース(間近のレースは監視側が見る)
        try:
            it = predict_future.fetch_inputs(rid, {"date": str(today)})
        except Exception as e:
            log.warning("  %s: 取得できません: %s", rid, e)
            continue
        m = odds_track.mins_to_post(str(today), it["info"].get("post_time") or pt, now)
        if m is not None and m < a.min_mtp:
            continue
        items.append(it)
    log.info("オッズを記録して再予想するレース: %d / %d", len(items), len(ids))
    if items:
        n = odds_track.record_items(items, now)
        log.info("オッズ記録 %d行 (%s)", n, now.strftime("%H:%M"))
        if not a.no_predict:
            predict_future.analyze_batch(items, quiet=True, now=now)
    build_site.build()


def git_push(msg):
    """Actions上でだけ、記録とホームページをコミットして公開する(失敗しても監視は続ける)"""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    try:
        subprocess.run("git add ledger docs", shell=True, check=True)
        if subprocess.run("git diff --cached --quiet", shell=True).returncode == 0:
            return
        subprocess.run(["git", "commit", "-q", "-m", msg], check=True)
        for _ in range(3):
            subprocess.run("git pull --rebase --autostash -q -X theirs", shell=True)
            if subprocess.run("git push -q", shell=True).returncode == 0:
                return
            time.sleep(5)
    except Exception as e:
        log.warning("push失敗: %s", e)


def cmd_watch(a):
    """開催日の日中に動かし続ける: 発走20分前からは1分おきにオッズを見て急落を探し、買い目を提案する。
    30分おきに、まだ先のレースの予想・買い目をオッズの変動を使って作り直す(別プロセス)"""
    today = today_jst()
    hh, mm = a.until.split(":")
    end = datetime.now(JST).replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
    try:
        ids = netkeiba.fetch_race_ids(today)
    except Exception as e:
        log.warning("レース一覧を取得できません: %s", e)
        return
    if not ids:
        log.info("%s は開催がありません。終了します。", today)
        return
    try:                                             # 馬場を加味した展開予想のモデルが無ければ最初に作る(30分おきの再予想で使う)
        import pace_going
        if not pace_going.exists():
            cmd_pacefit(a)
    except Exception as e:
        log.warning("展開予想(馬場あり)の学習に失敗: %s", e)
    model = odds_track.calib_model()
    planner, last_plan, last_push = None, None, time.time()
    state = rush.load_state()
    while datetime.now(JST) < end:
        now = datetime.now(JST)
        # (A) 30分おきに、先のレースの再予想を別プロセスで(監視を止めないため)
        if (planner is None or planner.poll() is not None) and (last_plan is None or (now - last_plan).total_seconds() >= 1680):
            planner = subprocess.Popen([sys.executable, "daily_job.py", "odds", "--min-mtp", str(config.RUSH_WINDOW_MIN + 2)])
            last_plan = now
        # (B) 発走20分前〜発走の直前
        pr = ledger.read("predictions.csv")
        window = []
        if len(pr):
            pr = pr[pr["date"].astype(str).str[:10] == str(today)]
            for rid, g in pr.groupby(pr["race_id"].astype(str)):
                m = odds_track.mins_to_post(str(today), g["post_time"].iloc[0], now)
                if m is not None and 0.5 < m <= config.RUSH_WINDOW_MIN:
                    window.append((rid, g))
        changed = False
        if window:
            bank = config.INITIAL_BANKROLL + ledger.bankroll()[1]
            for rid, g in window:
                try:
                    odds = netkeiba.fetch_odds(rid)
                    t = datetime.now(JST)
                    odds_track.record(str(today), t, {rid: odds})
                    rush.process_race(rid, str(today), t, odds, g, bank, state, model)
                    changed = True
                except Exception as e:
                    log.warning("  %s: 監視に失敗: %s", rid, e)
            rush.save_state(state)
            if changed:
                build_site.build()
                if time.time() - last_push > 150:
                    git_push(f"rush {now:%F %H:%M}")
                    last_push = time.time()
            time.sleep(max(5, 60 - (datetime.now(JST) - now).total_seconds()))
        else:
            if time.time() - last_push > 900:
                git_push(f"watch {now:%F %H:%M}")
                last_push = time.time()
            time.sleep(60)
    if planner is not None and planner.poll() is None:
        planner.wait(timeout=600)
    build_site.build()
    git_push(f"watch end {datetime.now(JST):%F %H:%M}")


def cmd_pedigree(a):
    """過去レースの出走馬の血統(父・母・母父)をnetkeibaから取得してCSVに貯める。時間で区切り、続きは次回"""
    import pedigree
    pedigree.build_job(a.minutes, a.since, a.interval)
    build_site.build()


def cmd_agari(a):
    """過去レースの馬ごとの上がり3F・コーナー通過順をnetkeibaから取得して ledger/horse_agari.csv に貯める。続きは次回"""
    import agari
    agari.build_job(a.minutes, a.since)


def cmd_raceinfo(a):
    """確定済みレースの騎手・調教師の正式名と天候・馬場・回りを db.netkeiba.com から取得して ledger/race_extra.csv に貯める。続きは次回"""
    import raceinfo
    raceinfo.build_job(a.minutes, a.since)


def cmd_racelaps(a):
    """確定済みレースのハロンラップとコーナー通過順(差の記号つき)を取得して ledger/race_laps.csv に貯める(個別ラップの推定用)。続きは次回"""
    import racelaps
    racelaps.build_job(a.minutes, a.since)


def cmd_laps(a):
    """全レースの個別ラップ(推定)とテン指数・上がり指数を作り直して ledger/horse_laps.csv.gz に保存(展開マップ用、約4分)"""
    import lap_est
    lap_est.build_all()


def cmd_walkforward(a):
    """ウォークフォワード検証で、今の設定(期待値の基準・オッズの上限・市場とのブレンド)を採点し直す(時間がかかる)。
    毎週の実行では設定を変えない。選び直すのは python walkforward.py --reselect を手で実行したときだけ"""
    import walkforward
    walkforward.main([])
    build_site.build()


def cmd_speedfit(a):
    """走破指数(speedfig.py)の基準タイム・クラスの効果・斤量の効果を全データで推定し直して ledger/speed_params.json に保存"""
    import speedfig
    speedfig.refit_and_save()


def cmd_retrain(a):
    try:
        cmd_speedfit(a)                                 # 毎週: 走破指数の基準を推定し直してから学習する
    except Exception as e:
        print("走破指数の基準の推定し直しに失敗(前回の基準のまま):", e)
    import winmodel
    winmodel.main([])                                   # 勝率・3着内率を直接予測する市場補正型モデル(予想はこれを使う)
    try:
        import abilitymodel
        abilitymodel.main([])                           # オッズなしの能力モデル(印・印からの買い目に使う)
    except Exception as e:
        print("能力モデル(印)の学習に失敗:", e)
    try:
        import shadow
        shadow.train()                                  # 加工した特徴量入りのモデル(比較の記録だけ。python shadow.py score)
    except Exception as e:
        print("加工入りモデルの学習に失敗:", e)
    try:
        from index_model import model as index_model_
        index_model_.save()                             # 7つの指数の総合予想(サイトの参考欄だけに使う)
    except Exception as e:
        print("7つの指数の学習に失敗:", e)
    if config.TRAIN_TIME_MODELS or not winmodel.exists():
        import train_model                              # 従来のタイム回帰(3モデル+Optuna+アンサンブル)。既定では学習しない
        train_model.main(["--trials", str(a.trials)] if a.trials else [])
    try:
        cmd_pacefit(a)                                  # 馬場を加味した展開予想(展開マップ・展開の文章)
    except Exception as e:
        print("展開予想(馬場あり)の学習に失敗:", e)
    try:
        cmd_gradedeval(a)                               # 重賞の成績を格・芝ダ・距離・競馬場ごとに(サイトの『モデル・検証』)
    except Exception as e:
        print("重賞の検証に失敗:", e)
    build_site.build()


def cmd_morning(a):
    """開催日の朝(8:00): 当日発表の馬場・天気を出馬表から取り直して、今日の全レースを予想し直す。
    その後の監視(9:07〜)でも30分おきに取り直すので、雨で馬場が変わっても追いかける"""
    try:
        import pace_going
        if not pace_going.exists():
            cmd_pacefit(a)
    except Exception as e:
        log.warning("展開予想(馬場あり)の学習に失敗: %s", e)
    a.min_mtp = getattr(a, "min_mtp", 3)
    a.no_predict = False
    cmd_odds(a)


def cmd_pacefit(a):
    import pace_going
    pace_going.main([])
    (config.BASE_DIR / "models" / ".new_cache").touch()      # Actions: このあと models をキャッシュに保存する印


def cmd_gradedeval(a):
    import graded_eval
    graded_eval.main(["--all"] if getattr(a, "all", False) else [])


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
    sub.add_parser("pacefit")
    sub.add_parser("morning")
    ge = sub.add_parser("gradedeval")
    ge.add_argument("--all", action="store_true")
    o = sub.add_parser("odds")
    o.add_argument("--no-predict", action="store_true")
    o.add_argument("--min-mtp", type=float, default=3)
    pg = sub.add_parser("pedigree")
    pg.add_argument("--minutes", type=float, default=150)
    pg.add_argument("--since", default="2025-01-01")
    pg.add_argument("--interval", type=float, default=0, help="netkeiba へのアクセス間隔(秒)。0 なら config の値")
    ag = sub.add_parser("agari")
    ag.add_argument("--minutes", type=float, default=150)
    ag.add_argument("--since", default="2023-01-01")
    ri = sub.add_parser("raceinfo")
    ri.add_argument("--minutes", type=float, default=120)
    ri.add_argument("--since", default="2026-01-01")
    rl = sub.add_parser("racelaps")
    rl.add_argument("--minutes", type=float, default=120)
    rl.add_argument("--since", default="2026-01-01")
    sub.add_parser("laps")
    sub.add_parser("speedfit")
    sub.add_parser("walkforward")
    w = sub.add_parser("watch")
    w.add_argument("--until", default="16:50", help="監視を終える時刻(日本時間 HH:MM)")
    sub.add_parser("site")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    {"backfill": cmd_backfill, "daily": cmd_daily, "odds": cmd_odds, "watch": cmd_watch, "pedigree": cmd_pedigree, "agari": cmd_agari, "raceinfo": cmd_raceinfo, "racelaps": cmd_racelaps, "laps": cmd_laps, "speedfit": cmd_speedfit, "gradedeval": cmd_gradedeval, "pacefit": cmd_pacefit, "morning": cmd_morning, "walkforward": cmd_walkforward, "retrain": cmd_retrain, "site": lambda a: build_site.build()}[a.cmd](a)


if __name__ == "__main__":
    main()
