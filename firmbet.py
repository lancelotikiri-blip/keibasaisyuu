# -*- coding: utf-8 -*-
"""固さ×ケリーの馬連1点(検証用。実際には買わず、ledger/mark_bets.csv に記録するだけ)

ルール(experiments/firm_switch.py・kelly_sim.py の検証、2023〜2026年):
  ・新馬戦・障害・6頭以下は対象外
  ・固さ = スタッキングの勝率から Plackett-Luce で出した『三連複で最も確率の高い組』の確率。30%以上のレースだけ
  ・買うのは スタッキングの勝率1位-2位 の馬連1点
  ・その組が来る確率を、過去の的中率に合わせて補正(等調回帰)し、馬連オッズを掛けた期待値が 1 を超えるときだけ買う
  ・賭け金は 1/4ケリー(資金の上限5%)。記録は 100円ずつと、10万円から始めた仮想資金の両方
  ・馬連オッズは取得できればその時点の実オッズ、無ければ単勝オッズから推定(×補正)
補正の値は ledger/firm_kelly.json(python firmbet.py --fit で experiments の結果から作り直す)
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

import config

FIRM_MIN = 0.30
MIN_FIELD = 7
KELLY_FRAC = 0.25
CAP = 0.05
START = 100_000
UMAREN_RETURN = 0.775          # 馬連の払戻率
FILE = "firm_kelly.json"


def firmness(p):
    """三連複で最も確率の高い組の確率(Plackett-Luce、上位6頭の組。experiments/ens_bets.py の pl3 と同じ)"""
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    s3 = {}
    for a, b, c in permutations(np.argsort(-p)[:6], 3):
        k = tuple(sorted((a, b, c)))
        s3[k] = s3.get(k, 0.0) + p[a] * p[b] / (1 - p[a]) * p[c] / (1 - p[a] - p[b])
    return max(s3.values())


def pair_prob(p, i, j):
    return p[i] * p[j] / (1 - p[i]) + p[j] * p[i] / (1 - p[j])


def load():
    f = config.LEDGER_DIR / FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def decide(pw, um, tan_odds=None, umaren_odds=None, class_rank=None, surface=None, cal=None):
    """pw: スタッキングの勝率、um: 馬番、tan_odds: 単勝オッズの配列、umaren_odds: {'a-b': オッズ} → 判定の dict(対象外なら None)"""
    cal = load() if cal is None else cal
    pw = np.asarray(pw, dtype=float)
    n = len(pw)
    if cal is None or n < MIN_FIELD or class_rank is None or not np.isfinite(class_rank) or int(class_rank) == 0 \
            or (surface and str(surface) not in ("芝", "ダート")):
        return None
    p = pw / pw.sum()
    firm = firmness(p)
    o = np.argsort(-p)
    i, j = int(o[0]), int(o[1])
    combo = "-".join(str(int(x)) for x in sorted((um[i], um[j])))
    out = {"firm": round(float(firm) * 100, 1), "combo": combo, "target": bool(firm >= FIRM_MIN)}
    pr = pair_prob(p, i, j)
    pc = float(np.interp(pr, cal["iso_x"], cal["iso_y"]))
    live = (umaren_odds or {}).get(combo)
    if live and live > 1:
        odds, src = float(live), "実オッズ"
    else:
        to = None if tan_odds is None else np.asarray(tan_odds, dtype=float)
        if to is None or not (np.isfinite(to).all() and (to > 1).all()):
            out.update(p=round(pc * 100, 1), buy=False, note="オッズなし")
            return out
        q = (1 / to) / (1 / to).sum()
        odds, src = UMAREN_RETURN / pair_prob(q, i, j) * cal["adj"], "単勝オッズから推定"
    ev = pc * odds
    f = max(0.0, (pc * odds - 1) / (odds - 1)) * KELLY_FRAC if odds > 1 else 0.0
    out.update(p=round(pc * 100, 1), odds=round(float(odds), 1), odds_src=src, ev=round(float(ev), 2), kelly=round(min(f, CAP), 4),
               buy=bool(out["target"] and ev > 1))
    return out


def fit(path=None):
    """experiments/results/kelly_races.csv.gz(各年はその前の年までで学習したモデルの予想)から補正を作る"""
    import pandas as pd
    from sklearn.isotonic import IsotonicRegression
    path = path or Path(__file__).resolve().parent / "experiments" / "results" / "kelly_races.csv.gz"
    r = pd.read_csv(path)
    iso = IsotonicRegression(out_of_bounds="clip").fit(r["um_p"], (r["um_ret"] > 0).astype(float))
    h = r[r["um_ret"] > 0]
    adj = float(np.median(h["um_ret"] / 100 / h["um_odds_est"]))
    cal = {"iso_x": [float(v) for v in iso.X_thresholds_], "iso_y": [float(v) for v in iso.y_thresholds_], "adj": round(adj, 3),
           "years": sorted(int(y) for y in r["year"].unique()), "n_races": int(len(r))}
    (config.LEDGER_DIR / FILE).write_text(json.dumps(cal, ensure_ascii=False), encoding="utf-8")
    print("保存:", config.LEDGER_DIR / FILE, "補正", cal["adj"], "点数", len(cal["iso_x"]))


def bankroll(rows):
    """確定した記録(日付・レース順)から 1/4ケリーの仮想資金の推移を作る。rows: [(date, kelly, payout_per_100yen), ...]"""
    bank, path = float(START), []
    for d, f, pay in rows:
        amt = np.floor(bank * min(float(f), CAP) / 100) * 100
        if amt >= 100:
            bank += amt * (pay / 100 - 1)
        path.append({"date": d, "bank": int(round(bank))})
    return path


if __name__ == "__main__":
    if "--fit" in sys.argv:
        fit()
