# -*- coding: utf-8 -*-
"""netkeibaから出馬表・オッズ・結果/払戻・血統を取得する(ベストエフォート)

重要:
  * サイトのHTML構造が変わると取れなくなります。取れない項目は --set / --entries-csv / --odds-csv で手入力できます。
  * アクセスは1.5秒間隔。サイトの利用規約を確認し、個人利用の範囲で、取得回数を増やしすぎないでください。
"""
import json
import logging
import re
import time
import unicodedata

import requests
from bs4 import BeautifulSoup

import config

log = logging.getLogger("keiba")
UA = {"User-Agent": "Mozilla/5.0 (keiba-ai personal use)"}
_last = [0.0]


def _get(url, as_json=False):
    wait = config.REQUEST_INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=UA, timeout=20)
    _last[0] = time.time()
    r.raise_for_status()
    if as_json:
        return json.loads(r.content.decode("utf-8", "ignore"))
    enc = None
    m = re.search(rb'charset=["\']?([\w-]+)', r.content[:3000])
    if m:
        enc = m.group(1).decode()
    return BeautifulSoup(r.content.decode(enc or "euc-jp", "ignore"), "lxml")


def race_id_from(s):
    m = re.search(r"race_id=(\d{12})", s) or re.search(r"(\d{12})", s)
    if not m:
        raise ValueError("race_id(12桁)が見つかりません: " + s)
    return m.group(1)


def _num(s, default=None):
    m = re.search(r"-?\d+(?:\.\d+)?", (s or "").replace(",", ""))
    return float(m.group()) if m else default


def _parse_info(soup, rid):
    """レース情報(出馬表・結果ページ共通のRaceData部分)"""
    t = lambda sel: (soup.select_one(sel).get_text(" ", strip=True) if soup.select_one(sel) else "")
    d1, d2, name = t(".RaceData01"), t(".RaceData02"), t(".RaceName")
    info = {"race_id": rid, "race_name": name}
    m = re.search(r"(\d{1,2}):(\d{2})発走", d1)
    if m:
        info["post_time"] = f"{int(m.group(1)):02d}:{m.group(2)}"
    m = re.search(r"(芝|ダ|障)\s*(?:右|左|直線)?\s*(?:外|内)?\s*(\d{3,4})m", d1) or re.search(r"(芝|ダ|障)(\d{3,4})m", d1)
    if m:
        info["surface"] = {"芝": "芝", "ダ": "ダート", "障": "障害"}[m.group(1)]
        info["distance"] = int(m.group(2))
    m = re.search(r"\((右|左|直線)\s*(外-内|内-外|外|内)?", d1) or         re.search(r"\d{3,4}m\s*[\(（]?\s*(右|左|直線)\s*(外-内|内-外|外|内)?", d1)      # 今のページは『ダ1800m 左』
    if m:
        info["course_dir"] = m.group(1)
        if m.group(2):
            info["course_ring"] = {"外-内": "外内", "内-外": "内外"}.get(m.group(2), m.group(2))
    m = re.search(r"天候\s*:\s*(\S+)", d1)
    if m:
        info["weather"] = m.group(1)
    rd = soup.select_one(".RaceData01")
    if "weather" not in info and rd is not None:         # 今の出馬表: 天気はアイコンの title(『予報』の後なら予報)
        ic = rd.select_one("[class*=Icon_Weather]")
        if ic is not None and (ic.get("title") or ic.get("aria-label")):
            info["weather"] = (ic.get("title") or ic.get("aria-label")).strip()
            info["weather_forecast"] = "予報" in rd.get_text(" ", strip=True)
    m = re.search(r"馬場\s*:\s*(良|稍重?|重|不良?)", d1) or re.search(r"/\s*(良|稍重?|重|不良?)\s*(?:/|$)", d1)   # 『/ 重 /』『/ 稍』
    if not m and rd is not None:                          # 今の出馬表: 『<span class="Item03"> 稍</span>』(馬場で Item03/Item04 などに変わる)
        for it in rd.select("span[class*=Item]"):
            m = re.match(r"\s*(良|稍重?|重|不良?)\s*$", it.get_text(" ", strip=True))
            if m:
                break
    if m:
        info["going"] = {"稍": "稍重", "不": "不良"}.get(m.group(1), m.group(1))
    html_title = str(soup.select_one(".RaceList_Item02") or soup.select_one(".RaceName") or "")
    gt = {"1": "GI", "2": "GII", "3": "GIII", "15": "L"}
    for g_ in re.findall(r"Icon_GradeType(\d+)(?!\d)", html_title):
        if g_ in gt:
            info["grade"] = gt[g_]
    if "grade" not in info:
        mg = re.search(r"[\(（]\s*(G\s*[1-3１-３]|GIII|GII|GI|Ｇ[1-3１-３])\s*[\)）]", str(name) + str(d2))
        if mg:
            k_ = re.sub(r"[^0-9１-３IG]", "", mg.group(1)).replace("１", "1").replace("２", "2").replace("３", "3")
            info["grade"] = {"G1": "GI", "G2": "GII", "G3": "GIII"}.get(k_, k_)
    m = re.search(r"(\d+)回\s*(\S+?)\s*(\d+)日目", d2)
    if m:
        info["kai"], info["venue"], info["kaisai_day"] = int(m.group(1)), m.group(2), int(m.group(3))
    m = re.search(r"本賞金\s*:\s*([\d.]+)", d2)          # 『本賞金:15000,6000,…万円』の最初(1着)だけ
    if m:
        info["prize_1"] = int(round(float(m.group(1)) * 10000))
    info["class_text"] = d2
    m = re.search(r"(\d+)R", t(".RaceNum") or "")
    info["race_no"] = int(m.group(1)) if m else int(rid[-2:])
    m = re.search(r"(\d{4})(\d{2})(\d{2})", str(soup.select_one("#RaceList_DateList .Active a") or "")) or \
        re.search(r"kaisai_date=(\d{4})(\d{2})(\d{2})", str(soup))
    if m:
        info["date"] = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    return info


def _cls(tag, key):
    """classに key を含む最初のtd(Umaban1 / Waku3 のように数字が付く場合にも対応)"""
    return tag.select_one(f"td[class*={key}]")


def _structure_hint(soup):
    """読み取れなかったときに、ページの作りをログに出す(直すための手がかり)"""
    trs = [tr for tr in soup.select("tr") if tr.select_one('a[href*="/horse/"]')][:2]
    out = [f"tr総数={len(soup.select('tr'))} 馬リンク付きtr={len(trs)}"]
    for tr in trs:
        out.append("  td class: " + " | ".join(" ".join(td.get("class", [])) or "-" for td in tr.find_all("td")))
    return "\n".join(out)


def fetch_shutuba(race):
    """出馬表 → (レース情報dict, 馬ごとのlist[dict])"""
    rid = race_id_from(race)
    soup = _get(f"https://race.netkeiba.com/race/shutuba.html?race_id={rid}")
    info = _parse_info(soup, rid)
    horses = []
    rows = soup.select("tr.HorseList") or [tr for tr in soup.select("tr") if tr.select_one('a[href*="/horse/"]')]
    for tr in rows:
        tds = tr.find_all("td")
        a = tr.select_one('a[href*="/horse/"]')
        if not a or len(tds) < 4:
            continue
        if "Cancel" in (tr.get("class") or []):            # 出走取消・除外の馬は出走しないので入れない
            continue
        u = _cls(tr, "Umaban")
        um = _num(u.get_text()) if u else (_num(tds[1].get_text()) if len(tds) > 1 else None)
        if um is None:
            continue
        name = unicodedata.normalize("NFKC", a.get_text(strip=True))
        h = {"um": int(um), "name": name, "horse_id": (re.search(r"/horse/(\w+)", a["href"]) or [None, ""])[1]}
        w = _cls(tr, "Waku")
        wv = _num(w.get_text()) if w else _num(tds[0].get_text())
        h["wk"] = int(wv) if wv else None
        b = _cls(tr, "Barei")
        m = re.match(r"(牡|牝|セ)(\d+)", b.get_text(strip=True)) if b else None
        if m:
            h["sex"], h["age"] = m.group(1), int(m.group(2))
        if b:
            nxt = b.find_next_sibling("td")
            h["wt_carried"] = _num(nxt.get_text()) if nxt else None
        ja = tr.select_one('td[class*=Jockey] a') or tr.select_one('a[href*="/jockey/"]')
        h["jockey"] = unicodedata.normalize("NFKC", ja.get_text(strip=True)) if ja else ""
        ta = tr.select_one('td[class*=Trainer] a') or tr.select_one('a[href*="/trainer/"]')
        h["trainer"] = unicodedata.normalize("NFKC", ta.get_text(strip=True)) if ta else ""
        wt = _cls(tr, "Weight")
        m = re.search(r"(\d{3})\s*\(([+-]?\d+)\)", wt.get_text(" ", strip=True)) if wt else None
        if m:
            h["body_weight"], h["bw_change"] = int(m.group(1)), int(m.group(2))
        o = _cls(tr, "Popular")
        if o and _num(o.get_text()):
            h["odds"] = _num(o.get_text())
        horses.append(h)
    if not horses:
        linked = [tr for tr in rows if tr.select_one('a[href*="/horse/"]')]
        if linked:      # 馬は載っているが馬番・枠が空 = 枠順がまだ確定していない(翌日以降のレースで起こる)
            log.info("  %s: 枠順(馬番)が未確定のため、確定後に予想します", rid)
        else:
            log.warning("  出馬表の読み取りに失敗 %s\n%s", rid, _structure_hint(soup))
    log.info("出馬表: %s %s  %d頭", rid, info.get("race_name", ""), len(horses))
    return info, horses


def fetch_odds(race):
    """オッズAPI → {'tan':{um:odds},'fuku':{um:low},'umaren':{'a-b':odds},'wide':{..:low},'sanrenpuku':{..}} (取れた分だけ)"""
    rid = race_id_from(race)
    out = {}
    for typ, key, name in ((1, "1", "tan"), (1, "2", "fuku"), (4, "4", "umaren"), (5, "5", "wide"), (7, "7", "sanrenpuku")):
        try:
            if name != "fuku":
                js = _get(f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={rid}&type={typ}&action=init", True)
                cache = js
            else:
                js = cache
            tbl = (js.get("data") or {}).get("odds", {}).get(key, {})
            d = {}
            for k, v in tbl.items():
                try:
                    val = float(v[0])
                except (TypeError, ValueError, IndexError):
                    continue
                if val <= 0:
                    continue
                parts = [int(k[i:i + 2]) for i in range(0, len(k), 2)]
                d["-".join(map(str, sorted(parts))) if name in ("umaren", "wide", "sanrenpuku") else str(parts[0])] = val
            if d:
                out[name] = d
        except Exception as e:
            log.warning("  オッズ取得失敗(%s): %s", name, e)
    return out


def _t2s(x):
    m = re.match(r"(\d+):(\d{2})\.(\d)", x.strip())
    if m:
        return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 10
    m = re.match(r"(\d{2})\.(\d)$", x.strip())
    return float(x) if m else None


def _parse_payouts(soup, rid):
    pay = []
    kind = {"Tansho": "tan", "Fukusho": "fuku", "Umaren": "umaren", "Wide": "wide", "Umatan": "umatan",
            "Fuku3": "sanrenpuku", "Tan3": "sanrentan"}
    for tr in soup.select("table.Payout_Detail_Table tr"):
        cls = " ".join(tr.get("class", []))
        bt = next((v for k, v in kind.items() if k in cls), None)
        if not bt:
            continue
        r_td, p_td = tr.select_one("td.Result"), tr.select_one("td.Payout")
        if not r_td or not p_td:
            continue
        groups = [[int(_num(s.get_text())) for s in ul.select("span") if _num(s.get_text()) is not None]
                  for ul in r_td.select("ul")]
        if not groups:
            nums = [int(x) for x in re.findall(r"\d+", r_td.get_text(" "))]
            groups = [[n] for n in nums] if bt in ("tan", "fuku") else [nums]
        for br in p_td.select("br"):
            br.replace_with("\n")
        pays = [int(x.replace(",", "")) for x in re.findall(r"([\d,]+)円", p_td.get_text())]
        for g, p in zip(groups, pays):
            combo = "-".join(map(str, sorted(g))) if bt in ("umaren", "wide", "sanrenpuku") else \
                ("->".join(map(str, g)) if bt in ("umatan", "sanrentan") else str(g[0]))
            pay.append({"race_id": rid, "bet_type": bt, "combo": combo, "payout": p})
    return pay


def fetch_result(race):
    """結果ページ → (着順list[dict(um,finish_rank,time_sec,odds=確定単勝オッズ)], 払戻list[dict(race_id,bet_type,combo,payout)])"""
    info, horses, pay = fetch_result_full(race)
    res = [{"um": h["um"], "finish_rank": h["finish_rank"], "time_sec": h["time_sec"], "odds": h.get("odds")} for h in horses]
    log.info("結果: %s  着順%d頭 / 払戻%d行", info["race_id"], len(res), len(pay))
    return res, pay


def fetch_pedigree(horse_id):
    """db.netkeiba.com の血統表 → {'sire','dam','damsire'}"""
    if not horse_id:
        return {}
    soup = _get(f"https://db.netkeiba.com/horse/ped/{horse_id}/")
    tbl = soup.select_one("table.blood_table")
    if not tbl:
        return {}
    cells = [unicodedata.normalize("NFKC", a.get_text(strip=True)) for a in tbl.select("td a")]
    # 5代表: 順に 父, 父父, 父父父..., 母の位置は表構造に依存 → 行ごとに取る
    rows = tbl.select("tr")
    first = [r.select("td") for r in rows]
    out = {}
    try:
        out["sire"] = unicodedata.normalize("NFKC", rows[0].select("td")[0].select_one("a").get_text(strip=True))
        dam_tr = rows[16] if len(rows) > 16 else None
        if dam_tr:
            tds = dam_tr.select("td")
            out["dam"] = unicodedata.normalize("NFKC", tds[0].select_one("a").get_text(strip=True))
            if len(tds) > 1:
                out["damsire"] = unicodedata.normalize("NFKC", tds[1].select_one("a").get_text(strip=True))
            else:
                nxt = rows[17].select("td")
                out["damsire"] = unicodedata.normalize("NFKC", nxt[0].select_one("a").get_text(strip=True))
    except Exception as e:
        log.warning("  血統の解析失敗 %s: %s", horse_id, e)
    return out


def fetch_race_ids(date):
    """指定日(YYYY-MM-DD)のJRAレースid一覧。開催が無い日は空"""
    d = str(date).replace("-", "")
    soup = _get(f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={d}")
    ids = []
    for m in re.finditer(r"race_id=(\d{12})", str(soup)):
        rid = m.group(1)
        if 1 <= int(rid[4:6]) <= 10 and rid not in ids:      # 01〜10 = 中央競馬の競馬場
            ids.append(rid)
    return ids


def _strip_region(s):
    return re.sub(r"^[\[\(（]?[東西美栗地外][\]\)）]?\s*", "", s)


_RESULT_KEYS = ("着順", "枠", "馬番", "馬名", "性齢", "斤量", "騎手", "タイム", "人気", "単勝", "厩舎", "馬体重")
# 見出しの表記ゆれ → 内部キー(「後3F」「上り」「上がり3F」「コーナー通過順」「通過」など)
_RESULT_ALIASES = (("後3F", "後3F"), ("上り", "後3F"), ("上がり", "後3F"), ("コーナー", "コーナー"), ("通過", "コーナー"))


def _map_result_head(col, i, h):
    h = unicodedata.normalize("NFKC", h)
    for key in _RESULT_KEYS:
        if h.startswith(key) and key not in col:
            col[key] = i
            return
    for pre, key in _RESULT_ALIASES:
        if h.startswith(pre) and key not in col:
            col[key] = i
            return


def parse_laps_corners(soup):
    """結果ページ → (レースのハロンラップのリスト, {コーナー番号: 通過順の文字列(差の記号つき)})。
    勝ち馬の個別ラップ(無料で表示される1行)は parse_winner_laps で別に取る"""
    laps = []
    ht = soup.select_one("table.Race_HaronTime")
    if ht and ht.select("tr"):
        for x in ht.select("tr")[-1].get_text(" ", strip=True).split():
            try:
                laps.append(float(x))
            except ValueError:
                pass
    cg = {}
    ct = soup.select_one("table.Corner_Num")
    for tr in (ct.select("tr") if ct else []):
        th, td = tr.find("th"), tr.find("td")
        m = re.search(r"(\d)", th.get_text() if th else "")
        if m and td and td.get_text(strip=True):
            cg[int(m.group(1))] = re.sub(r"\s+", "", unicodedata.normalize("NFKC", td.get_text(" ", strip=True)))
    return laps, cg


def parse_winner_laps(soup):
    """結果ページの「個別ラップ」表のうち、無料で表示される勝ち馬の1行 → (馬番, [200mごとのタイム])。無ければ (None, [])。
    個別ラップの推定(lap_est.py)の答え合わせとコーナー位置の調整に使う"""
    t = soup.select_one("table.RapSummary_Table")
    for tr in (t.select("tr") if t else []):
        td = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
        if len(td) > 9 and td[1] == "1" and td[2].isdigit():
            v = [float(x) for x in td[8:][0::2] if re.match(r"^\d+\.\d$", x)]
            if v:
                return int(td[2]), v
    return None, []


def fetch_result_full(race, date=None):
    """結果ページ → (レース情報, 馬ごとの全情報(着順・タイム含む), 払戻list)。過去レースの取り込み用"""
    rid = race_id_from(race)
    soup = _get(f"https://race.netkeiba.com/race/result.html?race_id={rid}")
    info = _parse_info(soup, rid)
    if date:
        info["date"] = str(date)[:10]
    try:
        info["laps"], info["corner_text"] = parse_laps_corners(soup)
        info["win_um"], info["win_laps"] = parse_winner_laps(soup)
    except Exception:
        info["laps"], info["corner_text"] = [], {}
    tbl = soup.select_one("table.RaceTable01") or soup.select_one("table#All_Result_Table")
    heads = [th.get_text(strip=True) for th in tbl.select("thead th")] if tbl else []
    col = {}
    for i, h in enumerate(heads):
        _map_result_head(col, i, h)
    horses = []
    if not tbl:
        tbl = next((t for t in soup.select("table") if t.select_one('a[href*="/horse/"]')), None)
        heads = [th.get_text(strip=True) for th in tbl.select("th")][:20] if tbl else []
        for i, h in enumerate(heads):
            _map_result_head(col, i, h)
    for tr in (tbl.select("tr.HorseList") or [t for t in tbl.select("tr") if t.select_one('a[href*="/horse/"]')] if tbl else []):
        tds = tr.find_all("td")
        if len(tds) < len(heads) or "馬番" not in col:
            continue
        g = lambda k: tds[col[k]].get_text(" ", strip=True) if k in col else ""
        um = _num(g("馬番"))
        if um is None:
            continue
        a = tds[col["馬名"]].select_one("a") if "馬名" in col else None
        h = {"um": int(um), "name": unicodedata.normalize("NFKC", a.get_text(strip=True) if a else g("馬名")),
             "horse_id": (re.search(r"/horse/(\w+)", a["href"]) or [None, ""])[1] if a and a.has_attr("href") else "",
             "wk": int(_num(g("枠"))) if _num(g("枠")) else None,
             "finish_rank": _num(g("着順")), "time_sec": _t2s(g("タイム")) if g("タイム") else None,
             "wt_carried": _num(g("斤量")), "odds": _num(g("単勝"))}
        m = re.match(r"(牡|牝|セ)(\d+)", g("性齢"))
        if m:
            h["sex"], h["age"] = m.group(1), int(m.group(2))
        h["jockey"] = unicodedata.normalize("NFKC", g("騎手"))
        tr_a = tds[col["厩舎"]].select_one("a") if "厩舎" in col else None
        h["trainer"] = unicodedata.normalize("NFKC", tr_a.get_text(strip=True) if tr_a else _strip_region(g("厩舎")))
        m = re.search(r"(\d{3})\s*\(([+-]?\d+)\)", g("馬体重"))
        if m:
            h["body_weight"], h["bw_change"] = int(m.group(1)), int(m.group(2))
        h["agari"] = _num(g("後3F"))                       # 馬ごとの上がり3F(秒)。取消・中止などは None
        h["corners"] = re.sub(r"\s+", "", g("コーナー"))   # コーナー通過順 例 "11-10"
        horses.append(h)
    if not horses:
        log.warning("  結果表の読み取りに失敗 %s 見出し=%s\n%s", rid, heads, _structure_hint(soup))
    pay = _parse_payouts(soup, rid)
    return info, horses, pay
