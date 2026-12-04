# -*- coding: utf-8 -*-
"""騎手・調教師の表記ゆれをそろえる(過去データは『吉田 豊』のように姓名の間に空白、netkeibaは『吉田豊』)"""
import re


def _k(s):
    return re.sub(r"[\s　]+", "", str(s))


def build_maps(df):
    maps = {}
    for col in ("jockey", "trainer"):
        d = {}
        for name in df[col].dropna().astype(str).value_counts().index:     # 多い表記を優先
            d.setdefault(_k(name), name)
        maps[col] = d
    return maps


def canon(df, maps):
    for col, d in maps.items():
        if col in df.columns:
            df[col] = df[col].map(lambda s: d.get(_k(s), s) if isinstance(s, str) else s)
    return df
