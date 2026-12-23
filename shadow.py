# -*- coding: utf-8 -*-
"""加工した特徴量(derivedfeat.py)を足したオッズなしモデルを、今のモデルと並べて記録する。印・買い目・サイトには使わない

  学習: 毎週の retrain で models/ability_plus/ に保存(今の能力モデル abilitymodel.py と同じ作り方 + 95個の特徴量)
  記録: 予想のたびに、同じ出走馬への両モデルの勝率・3着内率を ledger/shadow.csv に書く(発走前の最後の予想が残る)
  比較: python shadow.py score

  切り替えの目安(記録を始める前に決めた): NEED レース以上たまり、勝率の損失の差の95%範囲が0より下で、
  ◎の勝率・3着内率がはっきり下がっていないこと。検証で出た差(-0.015)を確かめるには、これくらいのレース数が要る

  python shadow.py train | score
"""
import json
import logging
import sys
import time

import joblib
import numpy as np
import pandas as pd

import abilitymodel
import config
import derivedfeat
import ledger

log = logging.getLogger("keiba")
FILE = "shadow.csv"
COLS = ["race_id", "date", "post_time", "at", "um", "odds", "p_now", "p3_now", "p_plus", "p3_plus"]
NEED = 1300


def path():
    return config.OUTPUT_DIR / "ability_plus" / "model.joblib"


def with_features(d):
    """d: abilitymodel.add_features の後 → 95個を足した表と、足した列名(d は書き換えない)"""
    n = derivedfeat.add(d)
    return pd.concat([d.reset_index(drop=True), n], axis=1), list(n.columns)


def train_on(d):
    """d: abilitymodel.add_features の後。検証と同じく、同じ日の結果から作る day_variant は使わない"""
    x, extra = with_features(d)
    keep = config.HISTORY_FEATURES
    config.HISTORY_FEATURES = [c for c in keep if c != "day_variant"] + extra
    try:
        return abilitymodel.train_on(x)
    finally:
        config.HISTORY_FEATURES = keep


def train():
    import data_loader
    import preprocess
    t0 = time.time()
    d = abilitymodel.add_features(preprocess.add_features(preprocess.filter_rows(data_loader.load_data())))
    b, rep = train_on(d)
    path().parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, path())
    rep["trained_at"], rep["rows"] = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M JST"), int(len(d))
    (path().parent / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("加工入りモデル: 特徴量 %d個 / 保存 %s (%.0f秒)", rep["n_features"], path(), time.time() - t0)


def record(allr_ab, abundle, items):
    """allr_ab: 過去 + 予想するレース(abilitymodel.add_features の後)。両モデルの確率を ledger/shadow.csv に書く"""
    if not path().exists():
        log.info("加工入りモデルはまだありません(次の retrain で作られます)")
        return 0
    post = {str(it["info"]["race_id"]): it["info"].get("post_time") or "" for it in items}
    x, _ = with_features(allr_ab)
    x = x[x["race_id"].astype(str).isin(post)].reset_index(drop=True)
    x["race_id"] = x["race_id"].astype(str)
    x = x[~(x.duplicated(["race_id", "um"], keep=False) | (x["um"].astype(float) < 1)).groupby(x["race_id"]).transform("any")].reset_index(drop=True)      # 枠順が未確定
    if x.empty:
        return 0
    o = pd.DataFrame({"race_id": x["race_id"], "date": x["date"].dt.strftime("%Y-%m-%d"), "post_time": x["race_id"].map(post),
                      "at": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"), "um": x["um"].astype(int), "odds": x["odds"]})
    for k, b in (("now", abundle), ("plus", joblib.load(path()))):
        p, p3, _ = abilitymodel.predict_all(b, x)
        o[f"p_{k}"], o[f"p3_{k}"] = np.round(p, 5), np.round(p3, 5)
    old = ledger.read(FILE, COLS)
    new = pd.concat([old[~old["race_id"].astype(str).isin(set(o["race_id"]))], o], ignore_index=True) if len(old) else o
    ledger.write(new[COLS], FILE)
    log.info("加工入りモデルを並べて記録: %dレース", o["race_id"].nunique())
    return o["race_id"].nunique()


def _ci(f):
    r = np.random.default_rng(0)
    return np.percentile([f[r.integers(0, len(f), len(f))].mean() for _ in range(3000)], [2.5, 97.5])


def compare():
    """結果の出たレースで両モデルを比べる。1着が1頭に決まり、記録が発走前のレースだけ"""
    s = ledger.read(FILE, COLS)
    res = config.LEDGER_DIR / "new_ml_rows.csv"
    if s.empty or not res.exists():
        return None
    r = pd.read_csv(res, usecols=["race_id", "um", "finish_rank", "odds"], dtype={"race_id": str}, low_memory=False).rename(columns={"odds": "final_odds"})
    r = r.drop_duplicates(["race_id", "um"])
    s = s[s["at"].astype(str) < s["date"].astype(str) + " " + s["post_time"].fillna("").astype(str)]
    m = s.merge(r, on=["race_id", "um"])
    m = m[m["finish_rank"].notna()]
    m = m[(m["finish_rank"] == 1).groupby(m["race_id"]).transform("sum") == 1].reset_index(drop=True)
    if m.empty:
        return None
    w, out = m[m["finish_rank"] == 1].sort_values("race_id"), {"races": int(m["race_id"].nunique()), "from": m["date"].min(), "to": m["date"].max()}
    v = {}
    for k in ("now", "plus"):
        q = m[f"p_{k}"] / m.groupby("race_id")[f"p_{k}"].transform("sum")          # 出走取消の馬の分をならす
        t = m.loc[q.groupby(m["race_id"]).idxmax()].sort_values("race_id")
        hit = (t["finish_rank"] == 1).to_numpy(float) * 100
        v[k] = {"loss": -np.log(np.clip(q[w.index].to_numpy(), 1e-6, 1)), "top1": hit, "top3": (t["finish_rank"] <= 3).to_numpy(float) * 100,
                "roi": hit * t["final_odds"].fillna(0).to_numpy(float)}
    for c in ("loss", "top1", "top3", "roi"):
        f = v["plus"][c] - v["now"][c]
        out[c] = {"now": float(v["now"][c].mean()), "plus": float(v["plus"][c].mean()), "diff": float(f.mean()), "ci": [float(z) for z in _ci(f)]}
    out["switch"] = bool(out["races"] >= NEED and out["loss"]["ci"][1] < 0 and out["top1"]["ci"][1] >= 0 and out["top3"]["ci"][1] >= 0)
    return out


def score():
    c = compare()
    if c is None:
        print("結果の出た記録がまだありません")
        return
    print(f"{c['from']}〜{c['to']} {c['races']}レース(目安 {NEED}レース)")
    for k, n, u in (("loss", "勝率のずれ(小さいほど良い)", ".4f"), ("top1", "◎の勝率%", ".1f"), ("top3", "◎の3着内率%", ".1f"), ("roi", "◎の単勝回収率%(確定オッズ)", ".1f")):
        z = c[k]
        print(f"  {n}: 今 {z['now']:{u}} / 加工入り {z['plus']:{u}} / 差 {z['diff']:+{u}} [{z['ci'][0]:+{u}} 〜 {z['ci'][1]:+{u}}]")
    print("切り替えの目安:", "満たした" if c["switch"] else "まだ満たしていない")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    {"train": train, "score": score}[sys.argv[1]]()
