# -*- coding: utf-8 -*-
"""オッズの時間変動の記録と、締切時の最終オッズの予想

  ・記録: 当日、30分おきにnetkeibaから各馬券(単勝・複勝・馬連・ワイド・三連複)のオッズを取り、
          ledger/odds_log/日付.csv.gz に残す
  ・予想: 最終オッズ ≒ 今のオッズ × 直近の変動の勢い(下がっている馬券は締切までさらに下がる傾向) × 補正
  ・補正: 的中した馬券で「締切前の最後に見たオッズ」と「確定オッズ(払戻)」を比べ、ズレ(払戻が思ったより少ない等)を
          券種・オッズ帯ごとに学習する。レースが終わるたびに増えるので、使うほど当たるようになる
"""
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config

log = logging.getLogger("keiba")
JST = timezone(timedelta(hours=9))
LOG_DIR = "odds_log"
LOG_COLS = ["ts", "race_id", "bet_type", "combo", "odds"]
CALIB_FILE = "odds_calib.csv"
CALIB_COLS = ["date", "race_id", "bet_type", "combo", "last_odds", "final_odds", "mins_before", "slope"]
GROUP = {"tan": "tan", "fuku": "tan", "umaren": "umaren", "wide": "umaren", "sanrenpuku": "sanrenpuku"}  # 同じ補正を使う組
CALIB_FROM = ("tan", "umaren", "sanrenpuku")          # 払戻が1つの値で決まる券種だけで学習する(複勝・ワイドは幅があるため)
BUCKETS = [(0, 3, "〜3倍"), (3, 10, "3〜10倍"), (10, 30, "10〜30倍"), (30, 1e9, "30倍〜")]
LOG_MAX_ODDS = 100.0            # 組合せ馬券は、これ以下のオッズだけ記録(容量のため)
MIN_N = 30                      # 補正を使う最小のサンプル数
BETA_DEFAULT = 0.5              # 変動の勢いをどれだけ先まで伸ばすか(学習できるまでの初期値)
HORIZON_H = 1.0                 # 勢いを伸ばす最大の時間(時間)
LOOKBACK_MIN = 150              # 勢いを見る直近の時間(分)


def _dir():
    d = config.LEDGER_DIR / LOG_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(date_s):
    return _dir() / f"{date_s}.csv.gz"


def now_jst():
    return datetime.now(JST)


# ---------------------------------------------------------------- 記録
def record(date_s, ts, odds_by_race):
    """odds_by_race: {race_id: {'tan':{um:odds},...}} を、時刻tsのスナップショットとして追記"""
    rows = []
    t = ts.strftime("%Y-%m-%d %H:%M:%S")
    for rid, odds in odds_by_race.items():
        for bt, d in (odds or {}).items():
            for combo, o in d.items():
                if bt in ("umaren", "wide", "sanrenpuku") and o > LOG_MAX_ODDS:
                    continue
                rows.append((t, str(rid), bt, str(combo), float(o)))
    if not rows:
        return 0
    new = pd.DataFrame(rows, columns=LOG_COLS)
    f = _file(date_s)
    import ledger
    with ledger.lock():
        if f.exists():
            old = pd.read_csv(f, dtype={"race_id": str, "combo": str})
            new = pd.concat([old, new], ignore_index=True).drop_duplicates(["ts", "race_id", "bet_type", "combo"], keep="last")
        new.to_csv(f, index=False, compression="gzip")
    return len(rows)


def record_items(items, ts=None):
    """予想用に取得したitems(日付ごと)のオッズをまとめて記録"""
    ts = ts or now_jst()
    by_day = {}
    for it in items:
        d = str((it.get("over") or {}).get("date") or it["info"].get("date") or "")[:10]
        if d:
            by_day.setdefault(d, {})[str(it["info"]["race_id"])] = it.get("odds") or {}
    return sum(record(d, ts, o) for d, o in by_day.items())


def prune(keep_days=None):
    """古いオッズ記録を消す。日数が None なら何も消さない(直前オッズでの検証に使うため、既定は残す)"""
    keep_days = config.ODDS_LOG_KEEP_DAYS if keep_days is None else keep_days
    if keep_days is None:
        return
    lim = (now_jst() - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    for f in _dir().glob("*.csv.gz"):
        if f.name[:10] < lim:
            f.unlink()


def load_day(date_s):
    f = _file(date_s)
    if not f.exists():
        return pd.DataFrame(columns=LOG_COLS)
    d = pd.read_csv(f, dtype={"race_id": str, "combo": str})
    d["ts"] = pd.to_datetime(d["ts"])
    return d


def race_series(date_s, rid):
    """{(bet_type, combo): [(時刻, オッズ), ...]} 古い順"""
    d = load_day(date_s)
    d = d[d["race_id"] == str(rid)].sort_values("ts")
    out = {}
    for r in d.itertuples():
        out.setdefault((r.bet_type, r.combo), []).append((r.ts.to_pydatetime().replace(tzinfo=JST), float(r.odds)))
    return out


# ---------------------------------------------------------------- 変動の勢い
def slope_per_hour(pts, now=None):
    """直近LOOKBACK_MIN分のオッズ(対数)の1時間あたりの変化。点が足りなければNone"""
    if not pts or len(pts) < 2:
        return None
    end = pts[-1][0]
    p = [x for x in pts if (end - x[0]).total_seconds() / 60 <= LOOKBACK_MIN]
    if len(p) < 2:
        return None
    dt = (p[-1][0] - p[0][0]).total_seconds() / 3600
    if dt < 0.2:
        return None
    return float((np.log(p[-1][1]) - np.log(p[0][1])) / dt)


def mins_to_post(date_s, post_time, now=None):
    now = now or now_jst()
    try:
        h, m = str(post_time).split(":")[:2]
        t = datetime.fromisoformat(date_s).replace(hour=int(h), minute=int(m), tzinfo=JST)
        return (t - now).total_seconds() / 60
    except Exception:
        return None


# ---------------------------------------------------------------- 補正(学習)
def load_calib():
    f = config.LEDGER_DIR / CALIB_FILE
    if not f.exists():
        return pd.DataFrame(columns=CALIB_COLS)
    return pd.read_csv(f, dtype={"race_id": str, "combo": str})


def _bucket(o):
    return next(i for i, (a, b, _) in enumerate(BUCKETS) if a <= o < b)


def calib_model(df=None):
    """(補正の表, 勢いの係数β)。表: {(組, バケット): (n, 倍率)}"""
    df = load_calib() if df is None else df
    table, beta = {}, BETA_DEFAULT
    if len(df):
        df = df.copy()
        df["g"] = df["bet_type"].map(GROUP)
        df["b"] = df["last_odds"].map(_bucket)
        df["y"] = np.log(df["final_odds"] / df["last_odds"])
        for (g, b), s in df.groupby(["g", "b"]):
            table[(g, int(b))] = (int(len(s)), float(np.clip(np.exp(s["y"].median()), 0.6, 1.1)))
        s = df.dropna(subset=["slope"])
        if len(s) >= 100:
            x = s["slope"] * np.minimum(s["mins_before"].clip(lower=0) / 60, HORIZON_H)
            y = s["y"] - s["y"].median()
            if (x ** 2).sum() > 0:
                beta = float(np.clip((x * y).sum() / (x ** 2).sum(), 0.0, 1.5))
    return table, beta


def expected_final(bet_type, odds_now, pts, mtp, model):
    """最終オッズの予想。返り値: (予想オッズ, 説明用の辞書)"""
    table, beta = model
    g = GROUP[bet_type]
    n, fac = table.get((g, _bucket(odds_now)), (0, 1.0))
    shrink = fac if n >= MIN_N else 1.0
    sl = slope_per_hour(pts) if pts else None
    mom = 0.0
    if sl is not None:
        h = HORIZON_H if mtp is None else min(max(mtp, 0) / 60, HORIZON_H)
        mom = float(np.clip(beta * sl * h, -0.3, 0.3))
    of = max(odds_now * np.exp(mom) * shrink, 1.01)
    return float(of), {"slope": sl, "mom": mom, "shrink": shrink, "n": n, "beta": beta}


def trend_text(pts, odds_now, of, info, now=None):
    """1つの馬券のオッズ推移を文章にする"""
    now = now or now_jst()
    t = ""
    if pts and len(pts) >= 2:
        pick = []
        last = pts[-1][0]
        for lab, m in (("約2時間前", 120), ("約1時間前", 60), ("約30分前", 30), ("約15分前", 15)):
            c = [x for x in pts if abs((last - x[0]).total_seconds() / 60 - m) <= 20]
            if c:
                pick.append(f"{lab} {c[0][1]:g}倍")
        pick.append(f"最新 {pts[-1][1]:g}倍")
        t = "推移: " + " → ".join(pick) + "。"
        sl = info.get("slope")
        if sl is not None:
            t += "下がっている(人気が集まっている)" if sl < -0.05 else "上がっている(人気が離れている)" if sl > 0.05 else "ほぼ横ばい"
            t += "。"
    else:
        t = "推移の記録がまだ少なく、変動の勢いは使っていません。"
    t += f" 最終オッズの予想 {of:.1f}倍(いま{odds_now:g}倍"
    if info.get("mom"):
        t += f"、変動の勢いで{(np.exp(info['mom']) - 1) * 100:+.0f}%"
    if info.get("n", 0) >= MIN_N and abs(info.get("shrink", 1) - 1) > 0.005:
        t += f"、過去{info['n']}件の的中馬券で見た「確定は締切前より{(info['shrink'] - 1) * 100:+.0f}%」の補正"
    t += ")。"
    return t


# ---------------------------------------------------------------- 的中馬券で学習
def update_calib(rid, date_s, post_time, pay):
    """精算時に呼ぶ。pay: DataFrame(bet_type, combo, payout)。締切前の最後のオッズと確定オッズを記録"""
    ser = race_series(date_s, rid)
    if not ser:
        return 0
    cal = load_calib()
    if len(cal) and (cal["race_id"].astype(str) == str(rid)).any():
        return 0
    rows = []
    for r in pay.itertuples():
        if r.bet_type not in CALIB_FROM:
            continue
        pts = ser.get((r.bet_type, str(r.combo)))
        if not pts:
            continue
        last_t, last_o = pts[-1]
        mb = mins_to_post(date_s, post_time, last_t)
        fo = float(r.payout) / 100.0
        if fo <= 1.0 or last_o <= 1.0:
            continue
        rows.append({"date": date_s, "race_id": str(rid), "bet_type": r.bet_type, "combo": str(r.combo), "last_odds": last_o,
                     "final_odds": fo, "mins_before": mb, "slope": slope_per_hour(pts)})
    if rows:
        new = pd.concat([cal, pd.DataFrame(rows)], ignore_index=True) if len(cal) else pd.DataFrame(rows)
        new.to_csv(config.LEDGER_DIR / CALIB_FILE, index=False, encoding="utf-8-sig")
    return len(rows)


def calib_summary():
    """ホームページ用: 補正の表と記録の量"""
    table, beta = calib_model()
    nm = {"tan": "単勝・複勝", "umaren": "馬連・ワイド", "sanrenpuku": "三連複"}
    rows = [{"group": nm[g], "bucket": BUCKETS[b][2], "n": n, "ratio": round(f, 3), "used": n >= MIN_N}
            for (g, b), (n, f) in sorted(table.items())]
    files = sorted(_dir().glob("*.csv.gz"))
    return {"rows": rows, "beta": round(beta, 2), "days": len(files), "min_n": MIN_N,
            "last": files[-1].name[:10] if files else None}
