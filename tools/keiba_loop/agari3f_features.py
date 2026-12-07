"""上がり3ハロン (上がり3F) と展開 (ペース) 特徴量を「リークなし」で作る.

原則: 当該レースの上がり3F・通過順は「レース後の情報」。使えるのは前走以前の値だけ。
     出力列はすべて *_prev / *_avg3 / *_best5 / 当日出走メンバー内の相対値 で、当該レースの値は含まない。

作る特徴量:
  agari_adj_*      : 上がり3F - 同条件(場・芝ダ・距離・馬場)の「過去日付のみ」の平均  (速いほどマイナス)
  agari_vs_field_* : 上がり3F - そのレースの出走馬中央値 (ペースの影響を自動で相殺)
  agari_rank_*     : そのレース内での上がり順位 / 頭数 (0 に近いほど上位)
  senko_avg3       : 前3走の1コーナー(または最初の通過)位置 / 頭数 の平均 (小さいほど先行)
  today_*          : 当日メンバー内での相対値 (上がり能力順位、先行力順位)
  pace_pressure    : 当日メンバーの先行馬比率 (高いほどハイペース予想 = 差し有利の「展開」)
  tenkai_fit       : 差し脚 × ハイペース予想 / 先行力 × スローペース予想 の展開適性

  python agari3f_features.py --config keiba_loop.yaml --out data/with_agari.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common as C


def cond_baseline(df, cond, date, val, min_n=30):
    g = df.groupby(cond + [date])[val].agg(["sum", "count"]).reset_index().sort_values(date)
    g["cs"] = g.groupby(cond)["sum"].cumsum() - g["sum"]      # 当日を除く過去の合計
    g["cc"] = g.groupby(cond)["count"].cumsum() - g["count"]
    g["base"] = np.where(g["cc"] >= min_n, g["cs"] / g["cc"].where(g["cc"] > 0), np.nan)
    return df.merge(g[cond + [date, "base"]], on=cond + [date], how="left")["base"].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    d, ag = cfg["data"], cfg["agari3f"]
    df = C.load_data(cfg, a.data)
    race, horse, date = d["race_id"], d["horse_id"], d["date"]
    l3f = ag["last3f"]
    cond = [c for c in ag.get("condition_cols", []) if c in df.columns]
    x = pd.to_numeric(df[l3f], errors="coerce")
    df["_l3f"] = x.where((x > 25) & (x < 50))  # 異常値除外 (秒)

    # ---- 当該レースでの値 (レース後情報。この後 shift して前走以前の値としてだけ使う)
    df["_adj"] = df["_l3f"] - cond_baseline(df, cond, date, "_l3f") if cond else np.nan
    df["_vs_field"] = df["_l3f"] - df.groupby(race)["_l3f"].transform("median")
    n_run = df.groupby(race)["_l3f"].transform("count")
    df["_rank"] = df.groupby(race)["_l3f"].rank(method="min") / n_run
    if ag.get("corner_first") and ag["corner_first"] in df:
        fs = df[ag["field_size"]] if ag.get("field_size") in df else df.groupby(race)[horse].transform("size")
        df["_senko"] = pd.to_numeric(df[ag["corner_first"]], errors="coerce") / fs
    else:
        df["_senko"] = np.nan

    # ---- 馬ごとに時系列で shift(1) → 前走以前のみ
    df = df.sort_values([date, race]).reset_index(drop=True)
    g = df.groupby(horse, sort=False)
    new = {}
    for k in ["_adj", "_vs_field", "_rank", "_senko"]:
        s = g[k].shift(1)
        name = k.strip("_")
        new[f"agari_{name}_prev" if name != "senko" else "senko_prev"] = s
        sh = s.groupby(df[horse])
        new[f"agari_{name}_avg3" if name != "senko" else "senko_avg3"] = sh.transform(lambda v: v.rolling(3, min_periods=1).mean())
        if name in ("adj", "vs_field", "rank"):
            new[f"agari_{name}_best5"] = sh.transform(lambda v: v.rolling(5, min_periods=1).min())
    for k, v in new.items():
        df[k] = v.values

    # ---- 当日メンバー内の相対値 (全員の前走以前データだけを使うのでリークなし)
    df["today_agari_rank"] = df.groupby(race)["agari_vs_field_avg3"].rank(pct=True)   # 小さい = 上がり上位
    df["today_senko_rank"] = df.groupby(race)["senko_avg3"].rank(pct=True)            # 小さい = 先行
    front = (df["senko_avg3"] <= ag.get("front_threshold", 0.25)).astype(float).where(df["senko_avg3"].notna())
    df["pace_pressure"] = front.groupby(df[race]).transform("mean")
    pp = df["pace_pressure"] - df["pace_pressure"].median()
    df["tenkai_fit"] = np.where(pp > 0,
                                pp * (1 - df["today_agari_rank"]) * df["today_senko_rank"],   # ハイペース: 差し/上がり上位が有利
                                -pp * (1 - df["today_senko_rank"]))                           # スロー: 先行が有利

    df = df.drop(columns=["_l3f", "_adj", "_vs_field", "_rank", "_senko"])
    if a.out.endswith(".parquet"):
        df.to_parquet(a.out, index=False)
    else:
        df.to_csv(a.out, index=False)
    added = list(new) + ["today_agari_rank", "today_senko_rank", "pace_pressure", "tenkai_fit"]
    print("追加した特徴量 (availability はすべて pre_entry 扱いで可):")
    for c in added:
        print(f"  {c}: coverage={df[c].notna().mean():.2f}")


if __name__ == "__main__":
    main()
