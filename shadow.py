# -*- coding: utf-8 -*-
"""加工した特徴量を足したオッズなしモデル2つを、今のモデルと並べて記録する。印・買い目・サイトには使わない

  now   今の能力モデル(abilitymodel.py)
  plus  今のモデルと同じ作り方 + 加工した95個の特徴量(derivedfeat.py)      → models/ability_plus/
  power plus + ラップから推定した馬の力11個(powerfeat.py)                  → models/ability_power/
  学習: 毎週の retrain(どちらかが失敗しても、もう片方は続ける)
  記録: 予想のたびに、同じ出走馬への各モデルの勝率・3着内率を ledger/shadow.csv に書く(発走前の最後の予想が残る)
  比較: python shadow.py score

  切り替えの目安(記録を始める前に決めた): NEED レース以上たまり、勝率の損失の差の95%範囲が0より下で、
  ◎の勝率・3着内率がはっきり下がっていないこと。検証で出た差(-0.015)を確かめるには、これくらいのレース数が要る
  power を今のモデルと比べるときも同じ目安。plus と power の差は検証で -0.0035 と小さく、確かめるには NEED_POWER レースほど要る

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
import powerfeat

log = logging.getLogger("keiba")
FILE = "shadow.csv"
COLS = ["race_id", "date", "post_time", "at", "um", "odds", "p_now", "p3_now", "p_plus", "p3_plus", "p_power", "p3_power"]
NEED = 1300
NEED_POWER = 6600
JA = {"now": "今", "plus": "加工入り", "power": "加工+馬の力"}


def path(k="plus"):
    return config.OUTPUT_DIR / f"ability_{k}" / "model.joblib"


def with_features(d):
    """d: abilitymodel.add_features の後 → 95個を足した表と、足した列名(d は書き換えない)"""
    n = derivedfeat.add(d)
    return pd.concat([d.reset_index(drop=True), n], axis=1), list(n.columns)


def with_power(x, only=None):
    """x: with_features の後 → 馬の力11個を足した表と、足した列名"""
    n = powerfeat.add(x, only)
    return pd.concat([x.reset_index(drop=True), n], axis=1), list(n.columns)


def train_on(d, k="plus"):
    """d: abilitymodel.add_features の後。検証と同じく、同じ日の結果から作る day_variant は使わない"""
    x, extra = with_features(d)
    if k == "power":
        x, more = with_power(x)
        extra = extra + more
    keep = config.HISTORY_FEATURES
    config.HISTORY_FEATURES = [c for c in keep if c != "day_variant"] + extra
    try:
        return abilitymodel.train_on(x)
    finally:
        config.HISTORY_FEATURES = keep


def train():
    import data_loader
    import preprocess
    d = abilitymodel.add_features(preprocess.add_features(preprocess.filter_rows(data_loader.load_data())))
    for k in ("plus", "power"):
        t0 = time.time()
        try:
            b, rep = train_on(d, k)
        except Exception as e:
            log.warning("%sモデルの学習に失敗: %s", JA[k], e)
            continue
        path(k).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(b, path(k))
        rep["trained_at"], rep["rows"] = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M JST"), int(len(d))
        (path(k).parent / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info("%sモデル: 特徴量 %d個 / 保存 %s (%.0f秒)", JA[k], rep["n_features"], path(k), time.time() - t0)


def record(allr_ab, abundle, items):
    """allr_ab: 過去 + 予想するレース(abilitymodel.add_features の後)。各モデルの確率を ledger/shadow.csv に書く"""
    if not path().exists():
        log.info("加工入りモデルはまだありません(次の retrain で作られます)")
        return 0
    post = {str(it["info"]["race_id"]): it["info"].get("post_time") or "" for it in items}
    x, _ = with_features(allr_ab)
    power = path("power").exists()
    if power:
        try:
            x, _ = with_power(x, post)
        except Exception as e:                         # 馬の力が作れなくても、ほかの2つは記録する
            log.warning("馬の力の計算に失敗(加工入りモデルだけ記録します): %s", e)
            power = False
    x = x[x["race_id"].astype(str).isin(post)].reset_index(drop=True)
    x["race_id"] = x["race_id"].astype(str)
    x = x[~(x.duplicated(["race_id", "um"], keep=False) | (x["um"].astype(float) < 1)).groupby(x["race_id"]).transform("any")].reset_index(drop=True)      # 枠順が未確定
    if x.empty:
        return 0
    o = pd.DataFrame({"race_id": x["race_id"], "date": x["date"].dt.strftime("%Y-%m-%d"), "post_time": x["race_id"].map(post),
                      "at": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"), "um": x["um"].astype(int), "odds": x["odds"]})
    o["p_power"] = o["p3_power"] = np.nan
    for k, b in [("now", abundle), ("plus", joblib.load(path()))] + ([("power", joblib.load(path("power")))] if power else []):
        p, p3, _ = abilitymodel.predict_all(b, x)
        o[f"p_{k}"], o[f"p3_{k}"] = np.round(p, 5), np.round(p3, 5)
    old = ledger.read(FILE, COLS)
    new = pd.concat([old[~old["race_id"].astype(str).isin(set(o["race_id"]))], o], ignore_index=True) if len(old) else o
    ledger.write(new[COLS], FILE)
    log.info("加工入りモデルを並べて記録: %dレース%s", o["race_id"].nunique(), "" if power else "(馬の力なし)")
    return o["race_id"].nunique()


def _ci(f):
    r = np.random.default_rng(0)
    return np.percentile([f[r.integers(0, len(f), len(f))].mean() for _ in range(3000)], [2.5, 97.5])


def compare(a="now", b="plus", need=NEED):
    """結果の出たレースで、モデル a と b を比べる(両方の記録があるレースだけ)。1着が1頭に決まり、記録が発走前のレースだけ"""
    s = ledger.read(FILE, COLS)
    res = config.LEDGER_DIR / "new_ml_rows.csv"
    if s.empty or not res.exists():
        return None
    r = pd.read_csv(res, usecols=["race_id", "um", "finish_rank", "odds"], dtype={"race_id": str}, low_memory=False).rename(columns={"odds": "final_odds"})
    r = r.drop_duplicates(["race_id", "um"])
    s = s[s["at"].astype(str) < s["date"].astype(str) + " " + s["post_time"].fillna("").astype(str)]
    m = s.merge(r, on=["race_id", "um"])
    if b == "power":
        m = m[m["p_power"].notna()]
    m = m[m["finish_rank"].notna()]
    m = m[(m["finish_rank"] == 1).groupby(m["race_id"]).transform("sum") == 1].reset_index(drop=True)
    if m.empty:
        return None
    w, out = m[m["finish_rank"] == 1].sort_values("race_id"), {"races": int(m["race_id"].nunique()), "from": m["date"].min(), "to": m["date"].max()}
    v = {}
    for k in (a, b):
        q = m[f"p_{k}"] / m.groupby("race_id")[f"p_{k}"].transform("sum")          # 出走取消の馬の分をならす
        t = m.loc[q.groupby(m["race_id"]).idxmax()].sort_values("race_id")
        hit = (t["finish_rank"] == 1).to_numpy(float) * 100
        v[k] = {"loss": -np.log(np.clip(q[w.index].to_numpy(), 1e-6, 1)), "top1": hit, "top3": (t["finish_rank"] <= 3).to_numpy(float) * 100,
                "roi": hit * t["final_odds"].fillna(0).to_numpy(float)}
    for c in ("loss", "top1", "top3", "roi"):
        f = v[b][c] - v[a][c]
        out[c] = {a: float(v[a][c].mean()), b: float(v[b][c].mean()), "diff": float(f.mean()), "ci": [float(z) for z in _ci(f)]}
    out["switch"] = bool(out["races"] >= need and out["loss"]["ci"][1] < 0 and out["top1"]["ci"][1] >= 0 and out["top3"]["ci"][1] >= 0)
    return out


def score():
    for a, b, need in (("now", "plus", NEED), ("now", "power", NEED), ("plus", "power", NEED_POWER)):
        _show(a, b, need)


def _show(a, b, need):
    c = compare(a, b, need)
    print(f"\n■ {JA[a]} と {JA[b]}")
    if c is None:
        print("結果の出た記録がまだありません")
        return
    print(f"{c['from']}〜{c['to']} {c['races']}レース(目安 {need}レース)")
    for k, n, u in (("loss", "勝率のずれ(小さいほど良い)", ".4f"), ("top1", "◎の勝率%", ".1f"), ("top3", "◎の3着内率%", ".1f"), ("roi", "◎の単勝回収率%(確定オッズ)", ".1f")):
        z = c[k]
        print(f"  {n}: {JA[a]} {z[a]:{u}} / {JA[b]} {z[b]:{u}} / 差 {z['diff']:+{u}} [{z['ci'][0]:+{u}} 〜 {z['ci'][1]:+{u}}]")
    print("切り替えの目安:", "満たした" if c["switch"] else "まだ満たしていない")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    {"train": train, "score": score}[sys.argv[1]]()
