# -*- coding: utf-8 -*-
"""netkeiba のデータベースページ(db.netkeiba.com/race/<race_id>/)から、
騎手・調教師の正式な名前(とID)、天候・馬場・回り・内外を取得して ledger/race_extra.csv に貯める

  python daily_job.py raceinfo --minutes 120 --since 2026-01-01

  * new_ml_rows(確定済みの台帳)のレースが対象。取得済みは飛ばすので、途中で止めても続きから再開できる
  * 20レースごとに保存。1リクエストの間隔は config.REQUEST_INTERVAL 秒(netkeiba._get が守る)
  * 出馬表(race.netkeiba.com)の騎手・調教師は『戸崎圭』のような略称なので、同じレース・馬番の正式名と組にして、
    略称 → 正式名 の対応表(name_pairs)を作る。names.py がこれを使って表記をそろえる
"""
import logging
import os
import re
import time
import unicodedata

import pandas as pd

import config
import ledger

log = logging.getLogger("keiba")
FILE = "race_extra.csv"
COLS = ["race_id", "um", "jockey_full", "jockey_id", "trainer_full", "trainer_id", "weather", "going", "course_dir", "course_ring"]
SAVE_EVERY = 20
RETRIES = 3
PROGRESS_SEC = 180


def load():
    d = ledger.read(FILE, COLS)
    if len(d):
        d["race_id"] = d["race_id"].astype(str)
        d["um"] = pd.to_numeric(d["um"], errors="coerce").astype("Int64")
        for c in ("jockey_id", "trainer_id"):
            d[c] = d[c].astype(str).str.replace(r"\.0$", "", regex=True)
    return d


def _save(df, tries=10):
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


def record(rows):
    old = load()
    new = pd.DataFrame(rows, columns=COLS)
    d = pd.concat([old, new], ignore_index=True) if len(old) else new
    d["race_id"] = d["race_id"].astype(str)
    d["um"] = pd.to_numeric(d["um"], errors="coerce").astype("Int64")
    d = d.dropna(subset=["um"]).drop_duplicates(["race_id", "um"], keep="last")
    d = d.sort_values(["race_id", "um"], ascending=[False, True]).reset_index(drop=True)
    _save(d)
    return d


def parse_race_info(text):
    """ページの文字列 → 天候・馬場・回り・内外"""
    t = unicodedata.normalize("NFKC", text)
    out = {}
    m = re.search(r"(芝|ダ|障)\s*(右|左|直線)?\s*(外-内|内-外|外|内)?\s*(\d{3,4})\s*m", t)
    if m:
        if m.group(2):
            out["course_dir"] = m.group(2)
        if m.group(3):
            out["course_ring"] = {"外-内": "外内", "内-外": "内外"}.get(m.group(3), m.group(3))
    m = re.search(r"天候\s*:\s*(晴|曇|小雨|雨|小雪|雪)", t)
    if m:
        out["weather"] = m.group(1)
    m = re.search(r"(?:芝|ダート)\s*:\s*(良|稍重|重|不良)", t)
    if m:
        out["going"] = m.group(1)
    return out


def fetch(rid):
    """db.netkeiba.com のレースページ → 馬ごとの行(list[dict])"""
    import netkeiba
    soup = netkeiba._get(f"https://db.netkeiba.com/race/{rid}/")
    tbl = soup.select_one("table.race_table_01")
    if tbl is None:
        return []
    head = soup.select_one(".data_intro") or soup
    info = parse_race_info(head.get_text(" ", strip=True))
    trs = tbl.select("tr")
    heads = [unicodedata.normalize("NFKC", c.get_text(strip=True)) for c in trs[0].find_all(["th", "td"])]
    col = {}
    for i, h in enumerate(heads):
        for key in ("馬番", "騎手", "調教師"):
            if h.startswith(key) and key not in col:
                col[key] = i
    rows = []
    for tr in trs[1:]:
        tds = tr.find_all("td")
        if len(tds) < len(heads) or "馬番" not in col:
            continue
        um = re.sub(r"\D", "", tds[col["馬番"]].get_text(strip=True))
        if not um:
            continue
        r = {"race_id": str(rid), "um": int(um), **info}
        for key, nm, idc, kind in (("騎手", "jockey_full", "jockey_id", "jockey"), ("調教師", "trainer_full", "trainer_id", "trainer")):
            if key not in col:
                continue
            td = tds[col[key]]
            a = td.select_one(f'a[href*="/{kind}/"]')
            txt = unicodedata.normalize("NFKC", (a.get_text(strip=True) if a else td.get_text(" ", strip=True)))
            r[nm] = re.sub(r"^\[[^\]]*\]\s*", "", txt).strip()
            mm = re.search(rf"/{kind}/(?:result/recent/)?(\w+)", a["href"]) if a and a.has_attr("href") else None
            r[idc] = mm.group(1) if mm else ""
        rows.append(r)
    return rows


def _fetch(rid):
    last = None
    for k in range(RETRIES):
        try:
            return fetch(rid)
        except Exception as e:
            last = e
            log.warning("  %s: 取得失敗(%d/%d) %s", rid, k + 1, RETRIES, e)
            time.sleep(5 * (k + 1))
    raise last


def target_races(since="2026-01-01"):
    p = config.LEDGER_DIR / "new_ml_rows.csv"
    if not p.exists():
        return pd.DataFrame(columns=["race_id", "date"])
    r = pd.read_csv(p, usecols=["race_id", "date"])
    r["race_id"] = r["race_id"].astype(str)
    r["date"] = pd.to_datetime(r["date"], errors="coerce")
    r = r.dropna(subset=["date"]).drop_duplicates("race_id")
    r = r[r["date"] >= pd.Timestamp(since)]
    return r.sort_values(["date", "race_id"], ascending=False).reset_index(drop=True)


MAX_FAILS = 5                          # 続けてこれだけ失敗したら打ち切る


def build_job(minutes=120, since="2026-01-01"):
    t0 = time.time()
    races = target_races(since)
    old = load()
    have = set(old["race_id"]) if len(old) else set()
    todo = races[~races["race_id"].isin(have)]
    log.info("レース情報(db): 対象 %d レース / 取得済み %d / 残り %d", len(races), len(races) - len(todo), len(todo))
    rows, done, n_horse, empty, failed = [], 0, 0, [], []
    streak = []                        # 続けて失敗したレース
    last = time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        if time.time() - t0 > minutes * 60:
            log.info("時間切れ(%.0f分)。残りは次回", minutes)
            break
        if len(streak) >= MAX_FAILS:
            log.warning("db.netkeiba.com の取得が %d レース続けて失敗したので打ち切ります (アクセス制限の可能性)", MAX_FAILS)
            break
        try:
            got = _fetch(r.race_id)
        except Exception:
            failed.append(r.race_id)
            streak.append(r.race_id)
            continue
        streak.clear()
        if not got:
            empty.append(r.race_id)
            continue
        rows += got
        done += 1
        n_horse += len(got)
        if done % SAVE_EVERY == 0:
            record(rows)
            rows = []
        if time.time() - last > PROGRESS_SEC:
            log.info("%d レース完了、残り %d (%d頭 / 取れない %d / 失敗 %d / %.0f分経過)",
                     done, len(todo) - i, n_horse, len(empty), len(failed), (time.time() - t0) / 60)
            last = time.time()
    if rows:
        record(rows)
    tot = load()
    log.info("レース情報 終了: 今回 %d レース / %d頭、取れなかった %d レース(表なし %d, 通信失敗 %d)。台帳の合計 %d レース",
             done, n_horse, len(empty) + len(failed), len(empty), len(failed), tot["race_id"].nunique() if len(tot) else 0)
    return done, n_horse, empty, failed


COND_FILE = "race_cond.csv"
COND_COLS = ["race_id", "weather", "going", "course_dir", "course_ring"]


def cond_job(minutes=60):
    """天候・馬場が空のレースを、結果ページ(race.netkeiba.com。毎日の精算と同じページ)から埋めて ledger/race_cond.csv に貯める。
    2026年1〜6月の取り込み時に読めていなかった分。途中で止めても続きから再開できる"""
    import netkeiba
    t0 = time.time()
    nr = pd.read_csv(config.LEDGER_DIR / "new_ml_rows.csv", usecols=["race_id", "going", "weather"], dtype={"race_id": str}, low_memory=False)
    nr = nr.drop_duplicates("race_id")
    have = set(load()["race_id"]) if len(load()) else set()
    old = ledger.read(COND_FILE, COND_COLS)
    if len(old):
        have |= set(old["race_id"].astype(str))
    todo = [r for r in nr.loc[nr["going"].isna() | nr["weather"].isna(), "race_id"] if r not in have]
    log.info("天候・馬場: 残り %d レース", len(todo))
    rows, fails, done = [], 0, 0
    for rid in todo:
        if time.time() - t0 > minutes * 60 or fails >= MAX_FAILS:
            log.warning("打ち切り(%s)", "失敗が続いたため" if fails >= MAX_FAILS else "時間切れ")
            break
        try:
            info = netkeiba._parse_info(netkeiba._get(f"https://race.netkeiba.com/race/result.html?race_id={rid}"), rid)
        except Exception as e:
            fails += 1
            log.warning("  %s: 取得失敗 %s", rid, e)
            continue
        fails = 0
        if not info.get("going") and not info.get("weather"):
            continue
        rows.append({c: info.get(c) for c in COND_COLS})
        done += 1
        if len(rows) >= SAVE_EVERY:
            ledger.append(pd.DataFrame(rows, columns=COND_COLS), COND_FILE)
            rows = []
    if rows:
        ledger.append(pd.DataFrame(rows, columns=COND_COLS), COND_FILE)
    log.info("天候・馬場 終了: 今回 %d レース", done)
    return done


def name_pairs():
    """new_ml_rows の略称と race_extra の正式名を (race_id, 馬番) で組にして、略称 → 正式名 の対応を返す
    返り値: {"jockey": {略称: 正式名}, "trainer": {...}}(同じ略称に複数の正式名があるときは多いほう)"""
    ex = load()
    p = config.LEDGER_DIR / "new_ml_rows.csv"
    if not len(ex) or not p.exists():
        return {"jockey": {}, "trainer": {}}
    nr = pd.read_csv(p, usecols=["race_id", "um", "jockey", "trainer"], low_memory=False)
    nr["race_id"] = nr["race_id"].astype(str)
    nr["um"] = pd.to_numeric(nr["um"], errors="coerce").astype("Int64")
    j = nr.merge(ex, on=["race_id", "um"], how="inner")
    out = {}
    for col in ("jockey", "trainer"):
        s = j[[col, f"{col}_full"]].dropna()
        s[col] = s[col].astype(str).str.lstrip("▲△☆◇★").str.strip()
        s = s[s[f"{col}_full"].astype(str).str.len() > 0]
        top = s.groupby([col, f"{col}_full"]).size().reset_index(name="n").sort_values("n", ascending=False).drop_duplicates(col)
        out[col] = dict(zip(top[col], top[f"{col}_full"]))
    return out
