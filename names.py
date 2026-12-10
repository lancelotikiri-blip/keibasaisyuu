# -*- coding: utf-8 -*-
"""騎手・調教師の表記ゆれをそろえる

  過去データ(ml_dataset)は『吉田 豊』『松山 弘平』のような正式名(姓名の間に空白)。
  netkeiba の出馬表・結果ページは『吉田豊』『横山武』『▲石神道』のような略称で、減量騎手は記号が頭に付く。
  そろえ方:
    1. 頭の減量記号(▲△☆◇★)を外して apprentice_mark 列に入れる
    2. 略称 → 正式名: db.netkeiba.com から取った同じレース・馬番の正式名との組(raceinfo.name_pairs)
    3. 正式名 → 過去データの表記: 空白・記号を除いて一致するもの。無ければ、過去3年に出てくる名前のうち、
       先頭が一致する名前が1つだけのとき(『加藤士津』→『加藤士津八』)
"""
import re
import unicodedata

import pandas as pd

MARKS = "▲△☆◇★"


def _k(s):
    return re.sub(r"[\s　.・･]+", "", unicodedata.normalize("NFKC", str(s)))


def build_maps(df):
    maps = {}
    recent = df
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        recent = df[dt >= dt.max() - pd.Timedelta(days=365 * 3)]
    for col in ("jockey", "trainer"):
        if col not in df.columns:
            continue
        d = {}
        for name in df[col].dropna().astype(str).value_counts().index:     # 多い表記を優先
            if name and name[0] not in MARKS:
                d.setdefault(_k(name), name)
        maps[col] = d
        maps[f"_recent_{col}"] = sorted({_k(n) for n in recent[col].dropna().astype(str) if n and n[0] not in MARKS})
    try:
        import raceinfo
        maps["_pairs"] = raceinfo.name_pairs()
    except Exception:
        maps["_pairs"] = {}
    return maps


def _one(s, col, maps, cache):
    if not isinstance(s, str) or not s:
        return s
    if (col, s) in cache:
        return cache[(col, s)]
    full = maps.get("_pairs", {}).get(col, {}).get(s, s)
    d = maps.get(col, {})
    k = _k(full)
    out = d.get(k)
    if out is None and len(k) >= 2:
        c = [x for x in maps.get(f"_recent_{col}", []) if x.startswith(k)]
        if len(c) == 1:
            out = d.get(c[0], full)
    cache[(col, s)] = out if out is not None else full
    return cache[(col, s)]


def canon(df, maps):
    if "jockey" in df.columns:
        j = df["jockey"].astype("object")
        mk = j.map(lambda s: s[0] if isinstance(s, str) and s and s[0] in MARKS else None)
        if "apprentice_mark" not in df.columns:
            df["apprentice_mark"] = mk
        else:
            df["apprentice_mark"] = df["apprentice_mark"].where(df["apprentice_mark"].notna(), mk)
        df["jockey"] = j.map(lambda s: s.lstrip(MARKS).strip() if isinstance(s, str) else s)
    cache = {}
    for col in ("jockey", "trainer"):
        if col in df.columns and col in maps:
            df[col] = df[col].map(lambda s: _one(s, col, maps, cache))
    return df
