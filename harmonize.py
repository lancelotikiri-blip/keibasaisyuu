# -*- coding: utf-8 -*-
"""netkeiba から作った行(確定済みの台帳 new_ml_rows / これから予想する出走表)を、過去データ(ml_dataset)と同じ形にそろえる

  ml_dataset にはあるのに、netkeiba から作った行では空(または壊れていた)列を埋める:
    wt_reduction      減量騎手の記号から(☆1 △2 ◇2 ▲3 ★4、記号なし0)
    wt_base           斤量 + 減量(減量前の斤量)
    wt_type_handicap  条件の文字列(class_text)に『ハンデ』があれば1
    age_min           『３歳以上』『４歳以上』の数字(『以上』のないレースは空。ml_dataset と同じ)
    prize_1           『本賞金:590,240,…万円』の最初の数字(1着)×1万円。前の版はすべての数字をつなげて壊れていた
    going / weather / course_dir / course_ring   ledger/race_extra.csv(db.netkeiba.com)と race_cond.csv(結果ページ)から
    color / birth_region                         同じ馬の過去の行から
  騎手・調教師の名前は names.canon がそろえる
"""
import re
import unicodedata

import numpy as np
import pandas as pd

import config

REDUCTION = {"☆": 1.0, "△": 2.0, "◇": 2.0, "▲": 3.0, "★": 4.0}
RACE_COLS = ["going", "weather", "course_dir", "course_ring"]
HORSE_COLS = ["color", "birth_region"]


def _txt(s):
    return unicodedata.normalize("NFKC", str(s)) if isinstance(s, str) else ""


def _prize(s):
    m = re.search(r"本賞金\s*:\s*([\d.]+)", _txt(s))
    return float(m.group(1)) * 10000 if m else np.nan


def _age_min(s):
    m = re.search(r"(\d)歳以上", _txt(s))
    return float(m.group(1)) if m else np.nan


def _blank(df, col, text=False):
    """列が無い、または空の行。text=True の列は文字を入れられる型にしておく"""
    if col not in df.columns:
        df[col] = pd.Series(np.nan, index=df.index, dtype="object" if text else "float64")
    elif text and df[col].dtype != object:
        df[col] = df[col].astype(object)
    return df[col].isna()


def race_extra():
    p = config.LEDGER_DIR / "race_extra.csv"
    if not p.exists():
        return None
    try:
        ex = pd.read_csv(p, usecols=["race_id"] + RACE_COLS, dtype={"race_id": str}, encoding="utf-8-sig")
    except Exception:
        return None
    p2 = config.LEDGER_DIR / "race_cond.csv"      # 結果ページから埋めた分(raceinfo.cond_job)
    if p2.exists():
        ex = pd.concat([ex, pd.read_csv(p2, usecols=["race_id"] + RACE_COLS, dtype={"race_id": str}, encoding="utf-8-sig")], ignore_index=True)
    return ex.drop_duplicates("race_id").set_index("race_id")


def horse_static(hist):
    """horse_key → 毛色・産地(一番多く記録された値)"""
    if hist is None or "horse_key" not in hist.columns:
        return None
    cols = [c for c in HORSE_COLS if c in hist.columns]
    if not cols:
        return None
    return pd.DataFrame({c: _most(hist, c) for c in cols})


def _most(hist, col):
    """馬ごとに一番多い値(同数なら新しい行の値)。過去データには、欄がずれて産地が壊れた行がたまにある"""
    h = pd.DataFrame({"k": hist["horse_key"].to_numpy(), "v": hist[col].to_numpy(), "no": np.arange(len(hist))}).dropna(subset=["k", "v"])
    g = h.groupby(["k", "v"], sort=False)["no"].agg(["size", "max"]).reset_index().sort_values(["size", "max"], kind="stable")
    return g.drop_duplicates("k", keep="last").set_index("k")["v"]


def fix(df, hist=None, extra=None):
    """df: netkeiba から作った行。hist: 過去データ(毛色・産地の参照用)。extra: race_extra(省略時は台帳から読む)"""
    if df is None or not len(df):
        return df
    df = df.copy()
    ct = df["class_text"] if "class_text" in df.columns else pd.Series("", index=df.index)
    # 減量と斤量
    if "apprentice_mark" in df.columns:
        red = df["apprentice_mark"].map(lambda m: REDUCTION.get(m, 0.0) if isinstance(m, str) else 0.0)
    else:
        red = pd.Series(0.0, index=df.index)
    b = _blank(df, "wt_reduction")
    df.loc[b, "wt_reduction"] = red[b]
    b = _blank(df, "wt_base")
    df.loc[b, "wt_base"] = pd.to_numeric(df.loc[b, "wt_carried"], errors="coerce") + df.loc[b, "wt_reduction"].astype(float)
    # 条件の文字列から
    if "class_text" in df.columns:
        b = _blank(df, "wt_type_handicap")
        df.loc[b & ct.notna(), "wt_type_handicap"] = ct[b & ct.notna()].map(lambda s: 1.0 if "ハンデ" in _txt(s) else 0.0)
        b = _blank(df, "age_min")
        df.loc[b, "age_min"] = ct[b].map(_age_min)
        pz = ct.map(_prize)
        cur = pd.to_numeric(df["prize_1"], errors="coerce") if "prize_1" in df.columns else pd.Series(np.nan, index=df.index)
        bad = cur.isna() | (cur > 1e10) | (cur <= 0)
        df["prize_1"] = cur.where(~bad, pz)
    # 天候・馬場・回り(db.netkeiba.com)
    ex = race_extra() if extra is None else extra
    if ex is not None and len(ex):
        rid = df["race_id"].astype(str)
        for c in RACE_COLS:
            b = _blank(df, c, text=True)
            df.loc[b, c] = rid[b].map(ex[c]) if c in ex.columns else np.nan
    # 毛色・産地(同じ馬の過去の行)
    hs = horse_static(hist)
    if hs is not None and "horse_key" in df.columns:
        for c in hs.columns:
            b = _blank(df, c, text=True)
            df.loc[b, c] = df.loc[b, "horse_key"].map(hs[c])
    return df
