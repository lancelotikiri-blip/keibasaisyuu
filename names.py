# -*- coding: utf-8 -*-
"""騎手・調教師の表記ゆれをそろえる

  過去データ(ml_dataset)は『吉田 豊』『松山 弘平』のような正式名(姓名の間に空白)。
  netkeiba の出馬表・結果ページは『吉田豊』『横山武』『▲石神道』のような略称で、減量騎手は記号が頭に付く。
  そろえ方:
    1. 頭の減量記号(▲△☆◇★)を外して apprentice_mark 列に入れる
    2. 略称 → 正式名: db.netkeiba.com から取った同じレース・馬番の正式名との組(raceinfo.name_pairs)
    3. 正式名 → 過去データの表記: 空白・記号を除いて一致するもの。無ければ、過去3年に出てくる名前のうち、
       先頭が一致する名前が1つだけのとき(『加藤士津』→『加藤士津八』)
    4. 外国人騎手: 過去データは『C.ルメール』、netkeiba は『ルメール』。イニシャルを除いて先頭が一致する名前が1つだけのとき
  過去データの側で壊れている名前(読めない字の『§』、途中で切れた名前、馬主名の混ざった調教師)は clean_base で直す。
  馬名の先頭の『§』も外す。外国産馬・地方馬などの印が読めない字になったものとみられ、そのままだと同じ馬の前後の成績がつながらない
  本人と確かめられないものは直さない: 『§島 克』(鮫島克駿と同じレースにいる別人)、『R.キング』(過去データに2人いる)、2022年〜2024年6月の『角田 大』(2人が混ざり、同じレースに2頭いることがある)
"""
import re
import unicodedata

import pandas as pd

MARKS = "▲△☆◇★"
INITIAL = re.compile(r"^[A-Z]{1,2}[.．]\s*")
ALIAS = {
    "jockey": {"§島 克駿": "鮫島 克駿", "§島 良太": "鮫島 良太"},
    # 佐々木・土田・古賀: 2026年1〜3月の netkeiba の略称。担当馬の前走の調教師で本人と確かめた
    "trainer": {"§野 泰之": "辻野 泰之", "§ 哲英": "辻 哲英", "§島 一歩": "鮫島 一歩", "佐々木": "佐々木晶三", "土田": "土田 稔", "古賀": "古賀 慎明"},
}
MIXED = {"キング"}                       # 過去データで2人が同じ表記になっている名前。つながない


def clean_horse(df):
    """馬名と horse_key(馬名_生年)の先頭の『§』を外す(df を書き換えて返す)"""
    for col in ("name", "horse_key"):
        if col in df.columns:
            bad = df[col].astype("object").str.startswith("§", na=False)
            if bad.any():
                df.loc[bad, col] = df.loc[bad, col].astype("object").str.lstrip("§")
    return df


def clean_base(df):
    """過去データの壊れた馬名・騎手・調教師名を直す(df を書き換えて返す)。date が無ければ、時期で分ける名前は直さない"""
    df = clean_horse(df)
    for col, m in ALIAS.items():
        if col in df.columns:
            df[col] = df[col].replace(m)
    if "trainer" in df.columns:          # 『レーシング矢嶋』『氏 矢嶋』: 馬主名の後ろに調教師の姓だけが残ったもの(矢嶋姓は1人だけ)
        df.loc[df["trainer"].astype("object").str.endswith("矢嶋", na=False), "trainer"] = "矢嶋 大樹"
    if "jockey" in df.columns and "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        j = df["jockey"]
        df.loc[(j == "石神 深") & (dt >= "2024-01-01"), "jockey"] = "石神 深道"      # それより前は別人(深一)
        df.loc[(j == "角田 大") & ((dt < "2022-01-01") | (dt >= "2024-07-01")), "jockey"] = "角田 大和"
    return df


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
    if "jockey" in df.columns:
        maps["_foreign"] = {_k(INITIAL.sub("", n)): [] for n in maps["jockey"].values() if INITIAL.match(n)}
        for n in maps["jockey"].values():
            if INITIAL.match(n):
                maps["_foreign"][_k(INITIAL.sub("", n))].append(n)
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
    full = ALIAS.get(col, {}).get(full, full)
    d = maps.get(col, {})
    k = _k(full)
    out = d.get(k)
    if out is None and len(k) >= 2:
        c = [x for x in maps.get(f"_recent_{col}", []) if x.startswith(k)]
        if len(c) == 1:
            out = d.get(c[0], full)
    if out is None and col == "jockey" and len(k) >= 2 and k not in MIXED:
        c = [n for x, ns in maps.get("_foreign", {}).items() if x.startswith(k) for n in ns]
        if len(c) == 1:
            out = c[0]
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
