# -*- coding: utf-8 -*-
"""STEP 3: 既存モデルの出力を共通の形に変換する。既存ファイルは読むだけ。オッズが無ければ NaN のままにする(補完しない)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bet_strategy" / "output"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COLS = ["race_id", "um", "horse_id", "horse_name", "win_probability", "top3_probability", "odds_win", "odds_place_low", "odds_place_high"]
TYPES = ("tan", "fuku", "wide", "umaren", "umatan", "sanrenpuku", "sanrentan")
JA = {"tan": "単勝", "fuku": "複勝", "wide": "ワイド", "umaren": "馬連", "umatan": "馬単", "sanrenpuku": "3連複", "sanrentan": "3連単"}
ORDERED = ("umatan", "sanrentan")


def check(df):
    """1レース分の確率の点検。1着率の合計=1、3着内率の合計=3(5頭未満などの特殊な場合は頭数まで)。問題があれば ValueError"""
    p, q = df["win_probability"].to_numpy(float), df["top3_probability"].to_numpy(float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("確率に欠損がある")
    if df["um"].duplicated().any():
        raise ValueError("馬番が重複している")
    if abs(p.sum() - 1) > 0.01 or abs(q.sum() - min(3, len(q))) > 0.03:
        raise ValueError(f"確率の合計がおかしい(1着率 {p.sum():.3f} / 3着内率 {q.sum():.3f})")
    if (p < 0).any() or (q < 0).any() or (q > 1.0001).any():
        raise ValueError("確率が0〜1の外にある")
    return df


def from_history(h):
    """make_history.py の出力 → 共通の形(複勝の事前オッズは過去に無いので NaN)"""
    o = h.rename(columns={"horse_key": "horse_id", "name": "horse_name", "pw": "win_probability", "p3": "top3_probability", "odds": "odds_win"}).copy()
    o["odds_place_low"] = o["odds_place_high"] = np.nan
    return o


def load_history(years=range(2019, 2027)):
    return pd.concat([pd.read_csv(OUT / f"history_{y}.csv.gz", dtype={"race_id": str}) for y in years], ignore_index=True)


def combo_key(bet_type, combo):
    """'3-5-6' や '6->3->5' や (6,3,5) → 比べられる組。着順のない券種は小さい順"""
    if isinstance(combo, str):
        combo = [int(x) for x in combo.replace("->", "-").split("-")]
    t = tuple(int(x) for x in combo)
    return t if bet_type in ORDERED else tuple(sorted(t))


def load_live(race_id, marks_path=None):
    """日々の予想(ledger/marks.json のオッズなし確率)と、記録済みの最新オッズ → (共通の形, レース情報, 実オッズ{(券種,組):倍率})

    marks.json の確率は0.1%単位に丸めてあるので、合計を1と3に直す。複勝・ワイドのオッズは下限だけが記録されている"""
    m = json.loads(Path(marks_path or ROOT / "ledger" / "marks.json").read_text(encoding="utf-8"))
    if race_id not in m:
        raise KeyError(f"{race_id} の予想が marks.json に無い")
    r = m[race_id]
    h = pd.DataFrame(r["horses"])
    d = pd.DataFrame({"race_id": race_id, "um": h["um"].astype(int), "horse_id": h.get("horse_id", np.nan), "horse_name": h["name"],
                      "win_probability": h["pw"].clip(lower=0.05) / h["pw"].clip(lower=0.05).sum(),
                      "top3_probability": h["p3"].clip(lower=0.05) / h["p3"].clip(lower=0.05).sum() * min(3, len(h))})
    d["top3_probability"] = d["top3_probability"].clip(upper=0.999)
    real, f = {}, ROOT / "ledger" / "odds_log" / f"{r['date']}.csv.gz"
    info = {"race_name": r.get("race_name", ""), "date": r["date"], "venue": r.get("venue", ""), "race_no": int(r.get("race_no") or 0), "course": r.get("course", ""), "odds_time": None}
    if f.exists():
        o = pd.read_csv(f, dtype={"race_id": str, "combo": str})
        o = o[o["race_id"] == race_id]
        if len(o):
            o = o.sort_values("ts").groupby(["bet_type", "combo"]).tail(1)
            # 100倍を超えた組は記録が途切れるので、最後の時刻の行だけを使う
            last = o.groupby("bet_type")["ts"].transform("max")
            o = o[o["ts"] == last]
            real = {(b, combo_key(b, c)): float(v) for b, c, v in zip(o["bet_type"], o["combo"], o["odds"])}
            info["odds_time"] = str(o["ts"].max())
    d["odds_win"] = [real.get(("tan", (u,)), np.nan) for u in d["um"]]
    if d["odds_win"].isna().all():
        d["odds_win"] = pd.to_numeric(h["odds"], errors="coerce")
    d["odds_place_low"] = [real.get(("fuku", (u,)), np.nan) for u in d["um"]]
    d["odds_place_high"] = np.nan
    return check(d[COLS].sort_values("um").reset_index(drop=True)), info, real
