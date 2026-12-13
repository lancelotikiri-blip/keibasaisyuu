"""開催日ごとに、競馬場の近くの気象庁の観測点の10分ごとの風向・風速を取る (出典: 気象庁ホームページ 過去の気象データ)。

python fetch_jma_wind.py --raw ml_dataset.csv.gz,ledger/new_ml_rows.csv --out ledger/jma_wind10.csv [--interval 2]
続きから再開できる (取得済みの 競馬場×日 は飛ばす)。
"""
import argparse
import pathlib
import time
from io import StringIO

import pandas as pd
import requests

# 競馬場 → (種別 s=気象官署 / a=アメダス, 都府県番号, 観測点番号, 観測点名)
STATIONS = {
    "札幌": ("s", 14, "47412", "札幌"),
    "函館": ("s", 23, "47430", "函館"),
    "福島": ("s", 36, "47595", "福島"),
    "新潟": ("s", 54, "47604", "新潟"),
    "東京": ("a", 44, "1133", "府中"),
    "中山": ("a", 45, "1236", "船橋"),
    "中京": ("s", 51, "47636", "名古屋"),
    "京都": ("s", 61, "47759", "京都"),
    "阪神": ("a", 62, "0602", "豊中"),
    "小倉": ("a", 82, "0780", "八幡"),
}
UA = {"User-Agent": "Mozilla/5.0 (personal research script)"}


def fetch_day(venue, date):
    kind, prec, block, _ = STATIONS[venue]
    url = (f"https://www.data.jma.go.jp/stats/etrn/view/10min_{kind}1.php?"
           f"prec_no={prec}&block_no={block}&year={date.year}&month={date.month}&day={date.day}&view=")
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    t = pd.read_html(StringIO(r.content.decode("utf-8", "ignore")), attrs={"id": "tablefix1"})[0]
    t.columns = range(t.shape[1])
    if kind == "a":   # 時分 降水 気温 湿度 平均風速 風向 最大瞬間 風向 日照
        cols = {0: "time", 1: "precip", 2: "temp", 4: "ws", 5: "wd"}
    else:             # 時分 現地気圧 海面気圧 降水 気温 湿度 平均風速 風向 最大瞬間 風向 日照
        cols = {0: "time", 3: "precip", 4: "temp", 6: "ws", 7: "wd"}
    t = t[list(cols)].rename(columns=cols)
    t = t[t.time.astype(str).between("09:00", "17:00")]
    t.insert(0, "date", date.strftime("%Y-%m-%d"))
    t.insert(0, "venue", venue)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    days = pd.concat([pd.read_csv(p, usecols=["venue", "date"], low_memory=False) for p in a.raw.split(",")])
    days = days.drop_duplicates()
    days = days[days.venue.isin(STATIONS)]
    days["date"] = pd.to_datetime(days.date)
    out = pathlib.Path(a.out)
    done = set()
    if out.exists():
        o = pd.read_csv(out, usecols=["venue", "date"])
        done = set(zip(o.venue, o.date))
    todo = [(v, d) for v, d in sorted(zip(days.venue, days.date), key=lambda x: (x[1], x[0]))
            if (v, d.strftime("%Y-%m-%d")) not in done]
    print(f"[info] 開催日 {len(days):,} / 取得済み {len(done):,} / 今回 {len(todo):,}", flush=True)
    t0, fails, last = time.time(), 0, 0.0
    for i, (v, d) in enumerate(todo, 1):
        rec = None
        for k in range(3):
            wait = a.interval - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            try:
                last = time.time()
                rec = fetch_day(v, d)
                break
            except Exception as e:
                print(f"[warn] {v} {d:%Y-%m-%d} 失敗 ({k+1}回目): {e}", flush=True)
                time.sleep(10 * (k + 1))
        if rec is None:
            fails += 1
            if fails >= 5:
                print("[error] 続けて失敗したので止めます", flush=True)
                break
            continue
        fails = 0
        rec.to_csv(out, mode="a", header=not out.exists(), index=False)
        if i % 100 == 0:
            el = time.time() - t0
            print(f"[info] {i:,}/{len(todo):,} ({el/60:.0f}分, 残り約 {el/i*(len(todo)-i)/60:.0f}分)", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
