# -*- coding: utf-8 -*-
"""データの読み込みと、列・欠損・型の確認レポート"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config

log = logging.getLogger("keiba")

# 依頼文で想定していた列 → 実際の列名
EXPECTED_COLUMNS = {
    "race_id": "race_id", "日付": "date", "着順": "finish_rank", "time(走破タイム)": "time_sec",
    "馬番": "um", "枠番": "wk", "斤量": "wt_carried", "馬体重": "body_weight", "距離": "distance",
    "芝ダート": "surface", "馬場状態": "going", "天気": "weather", "競馬場": "venue",
    "騎手": "jockey", "調教師": "trainer", "単勝オッズ": "odds", "人気": "popularity",
}

# レース結果から作られている列(予測時点では分からない) → 特徴量に使ってはいけない
LEAK_PREFIXES = ("pos_", "lap_", "ninki_", "winvotes_", "votes_", "sales_", "win_", "pass_")
LEAK_COLUMNS = {
    "finish_pos", "finish_rank", "time_sec", "time_raw", "time_diff_win", "margin_raw", "margin_len",
    "margin_frac_lost", "record_flag", "status", "is_win", "is_top2", "is_top3", "win_return", "place_return",
    "agari_3f", "agari_4f", "agari_mile", "first_3f", "last_3f_laps", "first_4f", "last_4f_laps", "pace_diff",
    "laps_sum", "n_laps", "pos_first_corner", "pos_last_corner", "pos_gain", "win_payout", "place_payout",
    "win_time", "win_speed", "payout_map_flag", "dead_heat_win", "n_corners",
}


def resolve_path(p):
    p = Path(p)
    if p.exists():
        return p
    alt = config.BASE_DIR / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"データが見つかりません: {p}  (data/ フォルダに ml_dataset.csv.gz を置いてください)")


# 使わない(結果から作られた)列は読み込まない: メモリを半分近く減らす
DROP_PREFIXES = ("sales_", "votes_", "ninki_", "winvotes_", "lap_")


def _slim(df):
    df = df.drop(columns=[c for c in df.columns if c.startswith(DROP_PREFIXES)])
    f = df.select_dtypes("float64").columns
    df[f] = df[f].astype("float32")
    return df


def load_data(path=None):
    path = resolve_path(path or config.DATA_PATH)
    log.info("データ読み込み: %s", path)
    df = pd.read_csv(path, low_memory=False, usecols=lambda c: not c.startswith(DROP_PREFIXES))
    df = _slim(df)
    log.info("  %s 行 × %s 列", f"{len(df):,}", len(df.columns))
    led = Path(config.LEDGER_DIR) / "new_ml_rows.csv"
    if led.exists():                       # 予想→結果確定したレースは次回から既知データとして使う
        extra = _slim(pd.read_csv(led, low_memory=False, usecols=lambda c: not c.startswith(DROP_PREFIXES)))
        extra = extra[~extra["race_id"].isin(df["race_id"])]
        if len(extra):
            # 台帳 (netkeiba 由来) は騎手・調教師が略称で、ml_dataset の列の多くも無い。過去データに合わせてそろえる
            import ledger_repair
            import names
            extra["_jmark"] = extra["jockey"].map(names.mark_of)   # netkeiba は騎手名の頭に減量記号が付く
            extra = names.canon(extra, names.build_maps(df))
            fa = Path(config.LEDGER_DIR) / "horse_agari.csv"
            ag = pd.read_csv(fa, dtype={"race_id": str, "corners": str}, encoding="utf-8-sig") if fa.exists() else None
            extra = ledger_repair.repair(extra, df, ag)
            fc = Path(config.LEDGER_DIR) / "race_conditions.csv"       # 馬場・天気 (fetch_race_conditions.py で取得)
            if fc.exists():
                rc = pd.read_csv(fc, dtype=str).drop_duplicates("race_id", keep="last").set_index("race_id")
                rid = extra["race_id"].astype(str).str.replace(r"\.0$", "", regex=True)
                for c in ("going", "weather", "course_dir", "course_ring"):
                    if c in rc:
                        v = rid.map(rc[c])
                        extra[c] = v.where(v.notna(), extra[c] if c in extra else None)
            df = pd.concat([df, extra], ignore_index=True)
            log.info("  台帳の確定済みレースを追加: %s 行 (%s レース)", f"{len(extra):,}", extra["race_id"].nunique())
    return attach_horse_agari(df)


def attach_horse_agari(df):
    """ledger/horse_agari.csv(netkeibaの結果ページの『後3F』と通過順。馬ごと)を agari_h / corners_h として結合する。
    ※ ml_dataset の agari_3f は『レース全体のラップの上がり』(全馬同じ値)で、馬ごとの上がりではない。
    ※ どちらも当該レースの結果(レース後の情報)なので、preprocess では前走以前の値(shift)としてだけ使う。"""
    f = Path(config.LEDGER_DIR) / "horse_agari.csv"
    df["agari_h"], df["corners_h"] = np.nan, None
    if not f.exists():
        return df
    a = pd.read_csv(f, dtype={"race_id": str, "corners": str}, encoding="utf-8-sig")
    a["um"] = pd.to_numeric(a["um"], errors="coerce")
    a = a.dropna(subset=["um"]).drop_duplicates(["race_id", "um"], keep="last")
    key = pd.DataFrame({"race_id": df["race_id"].astype(str).str.replace(r"\.0$", "", regex=True),
                        "um": pd.to_numeric(df["um"], errors="coerce")})
    m = key.merge(a.rename(columns={"agari": "agari_h", "corners": "corners_h"}), on=["race_id", "um"], how="left")
    df["agari_h"] = pd.to_numeric(m["agari_h"], errors="coerce").values
    df["corners_h"] = m["corners_h"].values
    log.info("  馬ごとの上がり3F(horse_agari.csv)を結合: %.1f%% の行に値あり", 100 * df["agari_h"].notna().mean())
    return df


def load_payouts(path=None):
    try:
        path = resolve_path(path or config.PAYOUT_PATH)
    except FileNotFoundError:
        log.warning("払戻データが無いので回収率は計算しません")
        return None
    p = pd.read_csv(path, dtype={"combo": str})
    led = Path(config.LEDGER_DIR) / "payouts_new.csv"
    if led.exists():
        e = pd.read_csv(led, dtype={"combo": str})
        p = pd.concat([p, e[~e["race_id"].isin(p["race_id"])]], ignore_index=True)
    log.info("払戻データ: %s 行", f"{len(p):,}")
    return p


def data_report(df):
    """列・欠損・型を確認し、依頼の想定との違いを文章で返す"""
    L = []
    L.append(f"行数 {len(df):,} / 列数 {len(df.columns)}  期間 {df['date'].min()} 〜 {df['date'].max()}")
    L.append("")
    L.append("[想定していた列の対応と欠損]")
    for jp, col in EXPECTED_COLUMNS.items():
        if col in df.columns:
            L.append(f"  {jp:<12} → {col:<12} 型={str(df[col].dtype):<8} 欠損={df[col].isna().mean():.2%}")
        else:
            L.append(f"  {jp:<12} → (列なし)")
    L.append("")
    L.append("[想定と違う点]")
    L.append("  - 列名は日本語ではなく英語名(上の対応表)。走破タイムは time_sec(秒)で、すでに秒に変換済み。")
    if "surface" in df.columns:
        L.append(f"  - 芝ダートの値: {df['surface'].value_counts().to_dict()}  (『芝・ダート』は障害、『芝芝』は読み取り揺れ)")
    nrank = int(df["finish_rank"].isna().sum())
    L.append(f"  - 着順/タイムが欠損の行(競走中止・取消・除外): {nrank:,} 行 → 除外する")
    if "is_jump" in df.columns:
        L.append(f"  - 障害レース: {int(df['is_jump'].sum()):,} 行 → EXCLUDE_JUMP={config.EXCLUDE_JUMP}")
    for c in ("jockey", "trainer"):
        L.append(f"  - {c} の欠損 {df[c].isna().mean():.2%} (PDF上で名前が連結されていて切り出せなかった分)")
    leak = [c for c in df.columns if c in LEAK_COLUMNS or c.startswith(LEAK_PREFIXES)]
    L.append(f"  - レース結果から作られた列(結果リーク) {len(leak)} 列は特徴量に使わない: 例 {leak[:8]} ...")
    L.append("  - odds / popularity は『確定オッズ』。発売締切時点でしか確定しないため、予測に使うなら締切直前の運用になる。")
    L.append("  - 人気(popularity)は元PDFで欠落していたため、確定オッズの順位から再計算した値。")
    return "\n".join(L)
