# -*- coding: utf-8 -*-
"""騎手・調教師の表記ゆれをそろえる。

過去データ (JRA 成績) は『横山 武史』のようにフルネーム (姓名の間に空白)。
netkeiba は『横山武』『戸崎圭』『丹内』のように「姓 + 名の頭の数文字」に略す (同じ姓が他にいなければ姓だけ)。
略称 → フルネームの対応を、過去データの「姓」「姓+名の先頭k文字」から作る。同じ略称に複数の候補があるときは、
直近 (date があれば最近2年) によく出ている人を優先する。
"""
import re
import unicodedata

import pandas as pd


MARKS = "▲△☆◇★"


def _k(s):
    return re.sub(r"[\s　.．・" + MARKS + r"]+", "", unicodedata.normalize("NFKC", str(s)))


def mark_of(s):
    """netkeiba の騎手名の頭に付く減量記号 (▲△☆◇★)。無ければ None。"""
    m = re.match(r"^\s*([" + MARKS + r"])", str(s))
    return m.group(1) if m else None


def _subseq(a, b):
    it = iter(b)
    return all(ch in it for ch in a)


def _keys(name):
    """フルネームから、netkeiba の略称になりうる文字列 (空白なし)。"""
    parts = re.split(r"[\s　]+", str(name).strip())
    full = "".join(parts)
    out = [full]
    if len(parts) >= 2:
        sur, given = parts[0], "".join(parts[1:])
        out += [sur + given[:k] for k in range(len(given) - 1, -1, -1)]   # 長い順 (より具体的なものから)
    return out


def build_maps(df):
    maps = {}
    recent = df
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        recent = df[dt >= dt.max() - pd.Timedelta(days=730)]
    for col in ("jockey", "trainer"):
        if col not in df.columns:
            continue
        d = {}
        order = list(recent[col].dropna().astype(str).value_counts().index) + \
            list(df[col].dropna().astype(str).value_counts().index)       # 最近よく出ている人を先に
        for name in dict.fromkeys(order):
            d.setdefault(_k(name), name)                                   # 空白違いは常に最優先
        for name in dict.fromkeys(order):
            for key in _keys(name)[1:]:
                d.setdefault(key, name)
        d["__order__"] = [_k(n) for n in dict.fromkeys(order)], list(dict.fromkeys(order))
        maps[col] = d
    return maps


def _lookup(d, s):
    key = _k(s)
    if key in d:
        return d[key]
    # 『鮫島駿』(鮫島 克駿)・『ルメー』(ルメール) のような略し方: 先頭2文字が同じで、文字の並びが含まれる人 (最近よく出ている人を優先)
    keys, full = d["__order__"]
    head = key[:2]
    for kk, nm in zip(keys, full):
        if kk.startswith(head) and _subseq(key, kk):
            d[key] = nm
            return nm
    d[key] = s
    return s


def canon(df, maps):
    for col, d in maps.items():
        if col in df.columns:
            df[col] = df[col].map(lambda s: _lookup(d, s) if isinstance(s, str) else s)
    return df
