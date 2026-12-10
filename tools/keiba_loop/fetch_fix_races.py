"""ml_dataset / 払戻データで値が抜けているレースを、db.netkeiba.com のレース結果ページから取り直す。

対象 (平地のみ): 騎手・調教師の欠け / クラスの欠け / 2戦目以降の馬体重増減の欠け / 馬場の欠け /
               着順の欠け (状態も空) / 払戻の馬番の欠け
取ったページは JSONL に1レース1行で保存する (途中で止めても続きから再開できる)。

  python tools/keiba_loop/fetch_fix_races.py --raw ml_dataset.csv.gz --payouts payouts.csv.gz,ledger/payouts_new.csv \
      --cache ../ks_reports/nkfix/races.jsonl
"""
import argparse
import json
import pathlib
import re
import sys
import time
import unicodedata

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import netkeiba as nk  # noqa: E402

BT = {"単勝": "tan", "複勝": "fuku", "枠連": "waku", "馬連": "umaren", "ワイド": "wide", "馬単": "umatan",
      "三連複": "sanrenpuku", "三連単": "sanrentan"}


def targets(raw, payouts):
    d = pd.read_csv(raw, low_memory=False, dtype={"race_id": str},
                    usecols=["race_id", "horse_key", "jockey", "trainer", "class_rank", "bw_change", "_going_main",
                             "finish_rank", "status", "is_jump", "date"]).sort_values(["date", "race_id"])
    fl = d.is_jump == 0
    p = pd.concat([pd.read_csv(f, dtype={"race_id": str}) for f in payouts.split(",")])
    reasons = {}
    masks = {"騎手": d.jockey.isna(), "調教師": d.trainer.isna(), "クラス": d.class_rank.isna(),
             "体重増減": d.bw_change.isna() & d.duplicated("horse_key"), "馬場": d._going_main.isna(),
             "着順": d.finish_rank.isna() & d.status.isna()}
    for k, m in masks.items():
        for r in d.loc[m & fl, "race_id"].unique():
            reasons.setdefault(r, []).append(k)
    flat = set(d.loc[fl, "race_id"])
    for r in set(p.loc[p.combo.isna(), "race_id"].astype(str)) & flat:
        reasons.setdefault(r, []).append("払戻")
    return reasons


def parse(rid):
    s = nk._get(f"https://db.netkeiba.com/race/{rid}/")
    t = s.select_one("table.race_table_01")
    if t is None:
        return None
    rows = t.select("tr")
    head = [unicodedata.normalize("NFKC", th.get_text(strip=True)) for th in rows[0].select("th")]
    ix = lambda name: next((i for i, h in enumerate(head) if h.startswith(name)), None)
    c = {k: ix(k) for k in ["着順", "枠番", "馬番", "馬名", "騎手", "タイム", "通過", "上り", "単勝", "人気", "馬体重", "調教師"]}
    horses = []
    for tr in rows[1:]:
        td = tr.select("td")
        if len(td) < len(head) - 2:
            continue
        g = lambda k: unicodedata.normalize("NFKC", td[c[k]].get_text(" ", strip=True)) if c[k] is not None else ""
        um = nk._num(g("馬番"))
        if um is None:
            continue
        h = {"um": int(um), "finish": g("着順"), "name": g("馬名"), "jockey": re.sub(r"^[▲△☆◇★]+", "", g("騎手")).strip(),
             "jockey_mark": (re.match(r"^([▲△☆◇★])", g("騎手")) or [None, None])[1],
             "trainer": re.sub(r"^\[\S\]\s*", "", g("調教師")).strip(), "corners": g("通過").replace(" ", ""),
             "agari": nk._num(g("上り")), "odds": nk._num(g("単勝")), "pop": nk._num(g("人気")), "time": g("タイム")}
        m = re.search(r"(\d{3})\s*\(([+-]?\d+)\)", g("馬体重"))
        if m:
            h["body_weight"], h["bw_change"] = int(m.group(1)), int(m.group(2))
        horses.append(h)
    pay = []
    for pt in s.select("table.pay_table_01"):
        for tr in pt.select("tr"):
            th = tr.select_one("th")
            tds = tr.select("td")
            if th is None or len(tds) < 2:
                continue
            bt = BT.get(th.get_text(strip=True))
            if not bt:
                continue
            for br in tds[0].select("br") + tds[1].select("br"):
                br.replace_with("|")
            combos = [x.strip() for x in tds[0].get_text().split("|") if x.strip()]
            pays = [x.strip() for x in tds[1].get_text().split("|") if x.strip()]
            for cb, pv in zip(combos, pays):
                nums = [int(x) for x in re.findall(r"\d+", cb)]
                if not nums:
                    continue
                if bt in ("umatan", "sanrentan"):
                    combo = "->".join(map(str, nums))
                elif bt in ("tan", "fuku"):
                    combo = str(nums[0])
                else:
                    combo = "-".join(map(str, sorted(nums)))
                pay.append({"bet_type": bt, "combo": combo, "payout": int(pv.replace(",", ""))})
    intro = s.select_one("div.data_intro")
    it = unicodedata.normalize("NFKC", intro.get_text(" ", strip=True)) if intro else ""
    info = {"intro": it}
    m = re.search(r"天候\s*:\s*(\S+)", it)
    if m:
        info["weather"] = m.group(1)
    m = re.search(r"(芝|ダート)\s*:\s*(良|稍重|重|不良)", it)
    if m:
        info["going"] = m.group(2)
    m = re.search(r"(芝|ダ|障)(右|左|直線)?\s*(外|内)?\s*(\d{3,4})m", it)
    if m:
        info["course_dir"] = m.group(2)
        info["distance"] = int(m.group(4))
    return {"race_id": rid, "info": info, "horses": horses, "pay": pay}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--payouts", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0, help="アクセス間隔(秒)。0 なら config.REQUEST_INTERVAL")
    ap.add_argument("--extra", default="", help="追加で取り直す race_id の CSV (列名 race_id) と理由。例: payout_bad_races.csv:払戻の不一致")
    a = ap.parse_args()
    if a.interval:
        nk.config.REQUEST_INTERVAL = a.interval
    cp = pathlib.Path(a.cache)
    cp.parent.mkdir(parents=True, exist_ok=True)
    reasons = targets(a.raw, a.payouts)
    if a.extra:
        f_, why = (a.extra.split(":", 1) + ["追加"])[:2]
        for r in pd.read_csv(f_, dtype={"race_id": str}).race_id:
            reasons.setdefault(r, []).append(why)
    (cp.parent / "targets.json").write_text(json.dumps(reasons, ensure_ascii=False), encoding="utf-8")
    done = set()
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").splitlines():
            try:
                j = json.loads(line)
                if not j.get("error"):  # 失敗したレースは取り直す
                    done.add(j["race_id"])
            except Exception:
                pass
    todo = [r for r in sorted(reasons) if r not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[info] 対象 {len(reasons):,} レース / 取得済み {len(done):,} / 今回 {len(todo):,}", flush=True)
    t0, fails = time.time(), 0
    with cp.open("a", encoding="utf-8") as f:
        for i, rid in enumerate(todo, 1):
            rec = None
            for k in range(3):
                try:
                    rec = parse(rid)
                    break
                except Exception as e:
                    print(f"[warn] {rid} 取得失敗 ({k+1}回目): {e}", flush=True)
                    time.sleep(10 * (k + 1))
            if rec is None:
                fails += 1
                if fails >= 5:
                    print("[error] 連続して取得に失敗。止めます (アクセス制限の可能性)", flush=True)
                    break
                continue
            else:
                fails = 0
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                f.flush()
                el = time.time() - t0
                print(f"[info] {i:,}/{len(todo):,} ({el/60:.0f}分, 残り約 {el/i*(len(todo)-i)/60:.0f}分)", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
