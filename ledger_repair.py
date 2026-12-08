# -*- coding: utf-8 -*-
"""台帳 (ledger/new_ml_rows.csv) の行に欠けている列を、手元のデータから補う。

new_ml_rows は netkeiba の出馬表・結果から作るため、ml_dataset (JRA の成績 PDF 由来) の列の多くが入っていない。
学習時 (ml_dataset) と予想時 (台帳) で特徴量の中身が変わると、予想勝率がずれる (leakage_scan の check H)。

補える列:
  prize_1           class_text の「本賞金:590,240,...万円」の先頭 × 1万円 (台帳の値は数字がつながって壊れている)
  wt_type_*         class_text の 馬齢 / 定量 / 別定 / ハンデ
  age_min           「N歳以上」なら N (ml_dataset と同じく、年齢を限定した平場戦は NaN)
  course_dir        過去の同じ 競馬場|芝ダ|距離 で一番多い向き
  color, birth_region  同じ馬の過去の値
  apprentice_mark, wt_reduction, wt_base
                    騎手の直近の減量記号。平場戦 (特別戦・重賞以外) のときだけ減量する。wt_base = 斤量 + 減量
  pos_c1..c4, pos_pct_c1..c4, pos_first_corner, pos_last_corner, pos_gain
                    horse_agari.csv の通過順 (右詰めで c4 が最終コーナー)
補えない列 (netkeiba から取り直す必要がある): going, weather
"""
import re
import unicodedata

import numpy as np
import pandas as pd

RED = {"▲": 3.0, "△": 2.0, "☆": 1.0, "◇": 2.0, "★": 4.0}
PLAIN_RACE = re.compile(r"^(障害)?\d歳(以上)?(新馬|未勝利|[123]勝クラス)$")


def _nfkc(s):
    return unicodedata.normalize("NFKC", str(s)) if isinstance(s, str) else ""


def repair(extra, hist, agari=None):
    """extra: 台帳の行, hist: ml_dataset (補うための過去データ), agari: horse_agari.csv の DataFrame。"""
    e = extra.copy()
    txt = e["class_text"].map(_nfkc) if "class_text" in e else pd.Series("", index=e.index)
    rname = e["race_name"].map(_nfkc) if "race_name" in e else pd.Series("", index=e.index)

    # 本賞金
    pr = txt.str.extract(r"本賞金:(\d+)")[0]
    old = pd.to_numeric(e["prize_1"], errors="coerce") if "prize_1" in e else pd.Series(np.nan, index=e.index)
    e["prize_1"] = (pd.to_numeric(pr, errors="coerce") * 10000).fillna(old.where(old < 1e9))   # 読めなければ元の値 (壊れた値は捨てる)
    has_txt = txt.str.len() > 0

    # 斤量の種類
    for col, kw in [("wt_type_barei", "馬齢"), ("wt_type_teiryo", "定量"), ("wt_type_betsujo", "別定"), ("wt_type_handicap", "ハンデ")]:
        v = txt.str.contains(kw).astype(float)
        e[col] = v.where(has_txt, e[col] if col in e else np.nan)

    # 年齢条件
    am = txt.str.extract(r"(\d)歳以上")[0]
    e["age_min"] = pd.to_numeric(am, errors="coerce")
    two_three = txt.str.extract(r"サラ系(\d)歳")[0]
    plain = rname.str.match(PLAIN_RACE)
    e.loc[e["age_min"].isna() & ~plain, "age_min"] = pd.to_numeric(two_three, errors="coerce")

    # コースの向き
    h = hist.dropna(subset=["course_dir"])
    cmap = h.groupby(["venue", "surface", "distance"])["course_dir"].agg(lambda s: s.value_counts().index[0])
    key = pd.MultiIndex.from_arrays([e["venue"], e["surface"], pd.to_numeric(e["distance"], errors="coerce")])
    e["course_dir"] = cmap.reindex(key).values
    vmap = h.groupby(["venue", "surface"])["course_dir"].agg(lambda s: s.value_counts().index[0])
    miss = e["course_dir"].isna()
    e.loc[miss, "course_dir"] = vmap.reindex(pd.MultiIndex.from_arrays([e.loc[miss, "venue"], e.loc[miss, "surface"]])).values

    # 毛色・産地 (同じ馬の過去の値)
    for c in ["color", "birth_region"]:
        last = hist.dropna(subset=[c]).sort_values("date").groupby("horse_key")[c].last()
        e[c] = e["horse_key"].map(last)

    # 減量 (騎手の直近の記号、平場戦だけ)
    hj = hist.sort_values("date").groupby("jockey")["apprentice_mark"].agg(lambda s: s.iloc[-1])  # 卒業したら NaN
    mark = e["jockey"].map(hj)
    known = e["jockey"].isin(hj.index)
    mark = mark.where(known, "▲")   # 過去データに無い騎手 = 新人 (見習 3kg) とみなす
    if "_jmark" in e:                    # 名前に付いていた記号があればそれを使う (いちばん確か)
        mark = e["_jmark"].where(e["_jmark"].notna(), mark)
    mark = mark.where(plain)
    e["apprentice_mark"] = mark
    e["wt_reduction"] = mark.map(RED).fillna(0.0)
    e["wt_base"] = pd.to_numeric(e["wt_carried"], errors="coerce") + e["wt_reduction"]

    # 通過順
    if agari is not None:
        a = agari.copy()
        a["race_id"] = a["race_id"].astype(str)
        a["um"] = pd.to_numeric(a["um"], errors="coerce")
        a = a.dropna(subset=["um"]).drop_duplicates(["race_id", "um"], keep="last")
        k = pd.DataFrame({"race_id": e["race_id"].astype(str).str.replace(r"\.0$", "", regex=True),
                          "um": pd.to_numeric(e["um"], errors="coerce")})
        cs = k.merge(a[["race_id", "um", "corners"]], on=["race_id", "um"], how="left")["corners"].values
        pos = np.full((len(e), 4), np.nan)
        for r, s in enumerate(cs):
            if isinstance(s, str) and s:
                v = [float(x) for x in s.split("-") if x.strip().isdigit()][-4:]
                if v:
                    pos[r, 4 - len(v):] = v
        n = pd.to_numeric(e["field_size"], errors="coerce").values
        for j in range(4):
            e[f"pos_c{j+1}"] = pos[:, j]
            e[f"pos_pct_c{j+1}"] = (pos[:, j] - 1) / np.maximum(n - 1, 1)
        first = pd.DataFrame(pos).bfill(axis=1).iloc[:, 0].values
        e["pos_first_corner"] = first
        e["pos_last_corner"] = pos[:, 3]
        e["pos_gain"] = first - pd.to_numeric(e["finish_rank"], errors="coerce").values
    return e.drop(columns=["_jmark"], errors="ignore")
