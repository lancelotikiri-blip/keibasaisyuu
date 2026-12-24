# -*- coding: utf-8 -*-
"""血統情報

【データの制約】ml_dataset の血統列(win_sire/win_dam/win_damsire)は『そのレースの勝ち馬』の分だけです。
  → 全出走馬の血統で学習することはできません(勝った馬だけ血統が分かる=結果で選別された情報になり、リークします)。
そこで次の2段構えにしています。
  1. 勝ち馬の血統から、種牡馬ごとの『芝/ダート傾向』『勝ち距離の傾向』を作り、予想時に“補正値”として表示(既定は補正0=参考表示のみ)
  2. 未来レースの出走馬は、netkeibaから全頭の父・母・母父を取得して ledger/horse_pedigree.csv に蓄積
     → 将来、全頭の血統が十分たまれば、特徴量として学習に組み込める
"""
import numpy as np
import pandas as pd

import ledger


def winner_table(df):
    w = df[(df["finish_rank"] == 1) & df["win_sire"].notna() & df["surface"].isin(["芝", "ダート"])]
    return w.drop_duplicates("race_id")


def sire_stats(df, k=10.0):
    w = winner_table(df)
    p0 = (w["surface"] == "芝").mean()
    gd, gsd = w["distance"].mean(), w["distance"].std()
    g = w.groupby("win_sire").agg(n=("race_id", "size"), turf=("surface", lambda s: (s == "芝").sum()),
                                  dist=("distance", "mean"))
    g["turf_lean"] = (g["turf"] + k * p0) / (g["n"] + k) - p0
    g["dist_shr"] = (g["dist"] * g["n"] + gd * k) / (g["n"] + k)
    big = g[g["n"] >= 20]
    g.attrs.update(p0=p0, gd=gd, gsd=gsd, lean_sd=big["turf_lean"].std() or 1.0)
    return g


def horse_to_sire(df):
    """過去に勝った馬については、その馬の父を勝ち馬紹介から引ける(馬名+生年)"""
    w = winner_table(df)
    return dict(zip(w["horse_key"], w["win_sire"]))


def fit_z(sire, surface, distance, stats):
    """種牡馬が今回の芝/ダート・距離に合うか(標準化した値。大きいほど合う)。不明ならNaN"""
    if sire not in stats.index:
        return np.nan
    r = stats.loc[sire]
    lean = r["turf_lean"] if surface == "芝" else -r["turf_lean"]
    z_s = lean / stats.attrs["lean_sd"]
    z_d = -abs(r["dist_shr"] - distance) / stats.attrs["gsd"]
    return float((z_s + (z_d + 0.8)) / 2)


def load_pedigree():
    """血統の台帳。以前の『§』付きの馬名は外し、同じ馬が2行になったら血統のある行を残す"""
    import names
    p = names.clean_horse(ledger.read("horse_pedigree.csv", ["horse_key", "name", "horse_id", "sire", "dam", "damsire"]))
    if not p.duplicated("horse_key").any():
        return p
    keep = p.assign(_no=p["sire"].isna()).sort_values("_no", kind="stable").drop_duplicates("horse_key").index
    return p.loc[p.index.isin(keep)].reset_index(drop=True)


def build_job(minutes=150, since="2025-01-01", interval=0, max_fails=10):
    """過去のレースの出走馬について、netkeibaから父・母・母父を取得して ledger/horse_pedigree.csv に貯める(続きから再開できる)。
    新しいレースから順にさかのぼる。時間(minutes)で打ち切り、残りは次回に回す"""
    import logging
    import time
    import unicodedata

    import data_loader
    import netkeiba
    log = logging.getLogger("keiba")
    if interval:                       # netkeiba への負担を減らす (アクセス間隔を広げる)
        import config
        config.REQUEST_INTERVAL = interval
    t0 = time.time()
    fails = 0                          # 続けて失敗した回数。アクセスを止められたら打ち切る
    base = data_loader.load_data()
    base = base[pd.to_datetime(base["date"]) >= pd.Timestamp(since)][["race_id", "um", "horse_key", "name", "date"]].dropna(subset=["horse_key"])
    ped = load_pedigree()
    have = set(ped.loc[ped["sire"].notna(), "horse_key"]) if len(ped) else set()
    new_rows, n_race, n_horse = [], 0, 0
    order = base.assign(d=pd.to_datetime(base["date"])).sort_values("d", ascending=False)
    for rid, g in order.groupby("race_id", sort=False):
        if time.time() - t0 > minutes * 60:
            break
        if fails >= max_fails:
            log.warning("netkeiba の取得が %d 回続けて失敗したので打ち切ります (アクセス制限の可能性)", fails)
            break
        miss = g[~g["horse_key"].isin(have)]
        if miss.empty:
            continue
        try:
            _, horses, _ = netkeiba.fetch_result_full(str(rid), str(g["date"].iloc[0])[:10])
        except Exception as e:
            log.warning("  %s: 結果ページを取得できません: %s", rid, e)
            fails += 1
            continue
        fails = 0
        n_race += 1
        idmap = {int(h["um"]): h.get("horse_id") for h in horses if h.get("um") is not None}
        for r in miss.itertuples():
            hid = idmap.get(int(r.um))
            if not hid or time.time() - t0 > minutes * 60:
                continue
            if fails >= max_fails:
                break
            try:
                p = netkeiba.fetch_pedigree(hid)
                fails = 0
            except Exception as e:
                log.warning("  血統取得失敗 %s: %s", hid, e)
                fails += 1
                continue
            if p.get("sire"):
                new_rows.append({"horse_key": r.horse_key, "name": unicodedata.normalize("NFKC", str(r.name)), "horse_id": hid, **p})
                have.add(r.horse_key)
                n_horse += 1
        if n_race % 10 == 0 and new_rows:
            _save(ped, new_rows)
            ped, new_rows = load_pedigree(), []
            log.info("血統 %d頭を追加(累計 %d頭 / %dレースを確認)", n_horse, len(have), n_race)
    if new_rows:
        _save(ped, new_rows)
    log.info("血統の取得を終了: 今回 %d頭 / %dレース(累計 %d頭)", n_horse, n_race, len(have))
    return n_horse


def _save(ped, rows):
    new = pd.DataFrame(rows)
    out = pd.concat([ped[~ped["horse_key"].isin(new["horse_key"])] if len(ped) else ped, new], ignore_index=True)
    ledger.write(out, "horse_pedigree.csv")
