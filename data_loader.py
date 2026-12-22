# -*- coding: utf-8 -*-
"""データの読み込みと、列・欠損・型の確認レポート"""
import logging
import re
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
    import names
    df = names.clean_base(df)              # 壊れた騎手・調教師名を直す(台帳の行より先に。台帳の行はこの表記に合わせる)
    log.info("  %s 行 × %s 列", f"{len(df):,}", len(df.columns))
    led = Path(config.LEDGER_DIR) / "new_ml_rows.csv"
    if led.exists():                       # 予想→結果確定したレースは次回から既知データとして使う
        extra = _slim(pd.read_csv(led, low_memory=False, usecols=lambda c: not c.startswith(DROP_PREFIXES)))
        extra = extra[~extra["race_id"].isin(df["race_id"])]
        if len(extra):
            extra = fill_positions(extra)
            extra = harmonize_new_rows(extra, df)
            df = pd.concat([df, extra], ignore_index=True)
            log.info("  台帳の確定済みレースを追加: %s 行 (%s レース)", f"{len(extra):,}", extra["race_id"].nunique())
    import fix_results                     # 着順が欠けたレースを取り直した分で上書き(ledger/result_fix.csv)
    df = fix_results.apply(df)
    return fix_class_rank(df)


_CLASS_TEXT = [("新馬", 0), ("未勝利", 1), ("1勝クラス", 2), ("500万", 2), ("2勝クラス", 3), ("1000万", 3), ("3勝クラス", 4), ("1600万", 4)]


def fix_class_rank(df):
    """class_rank(0 新馬 / 1 未勝利 / 2 1勝 / 3 2勝 / 4 3勝 / 5 OP / 6〜8 重賞)の取り違えを直す。
    ・netkeiba から作った行: 条件の文字列(class_text)に新馬〜3勝クラスがあれば、それを使う
      (特別戦にグレード GI が誤って付き、class_rank=8 になっていたもの。2026年の約600レース)
      賞金の『1500万円』が旧クラス名の『500万』に一致しないよう、本賞金より前だけを見る
      格(grade)の GI は、重賞の一覧で G1 か、1着賞金が 6,500万円以上のときだけ残す。オープンのクラスは格に合わせる
    ・ml_dataset の行: 名前に『未勝利』が無いのに 1 になっていて、1着賞金が 1,700万円以上のレースは
      3勝クラス(〜2,100万円未満)かオープンに直す(2024〜2025年に多い。3勝は 1,840万円、OP は 2,200万円〜)"""
    if "class_rank" not in df.columns:
        return df
    import unicodedata
    cr = pd.to_numeric(df["class_rank"], errors="coerce")
    before = cr.copy()
    if "class_text" in df.columns:
        ct = df["class_text"].astype(object).fillna("").map(lambda s: unicodedata.normalize("NFKC", str(s)).split("本賞金")[0])
        for pat, v in _CLASS_TEXT:
            cr = cr.mask(ct.str.contains(pat, regex=False), v)
        if "race_name" in df.columns and "grade" in df.columns:
            import graded_races
            gi = (ct != "") & (df["grade"] == "GI")
            if gi.any():
                real = (df.loc[gi, "race_name"].map(graded_races.lookup) == "G1") | (pd.to_numeric(df.loc[gi, "prize_1"], errors="coerce") >= 6.5e7)
                bad = real.index[~real]
                if len(bad):
                    df["grade"] = df["grade"].astype(object)
                    df.loc[bad, "grade"] = np.nan
                    log.info("  誤って付いた GI を外しました: %s レース", df.loc[bad, "race_id"].nunique())
            op = ct.str.contains("オープン", regex=False)
            cr = cr.mask(op, df["grade"].map({"GI": 8, "GII": 7, "GIII": 6}).fillna(5))
    if "race_name" in df.columns and "prize_1" in df.columns:
        rn = df["race_name"].astype(object).fillna("").map(lambda s: unicodedata.normalize("NFKC", str(s)))
        pz = pd.to_numeric(df["prize_1"], errors="coerce")
        bad = (cr == 1) & ~rn.str.contains("未勝利", regex=False) & (pz >= 1.7e7)
        cr = cr.mask(bad & (pz < 2.1e7), 4).mask(bad & (pz >= 2.1e7), 5)
    ch = (cr != before) & cr.notna()
    if ch.any():
        log.info("  クラス(class_rank)の取り違えを修正: %s 行 (%s レース)", f"{int(ch.sum()):,}", df.loc[ch, "race_id"].nunique())
    df["class_rank"] = cr
    return df


def harmonize_new_rows(extra, base):
    """netkeiba から作った行の騎手・調教師の表記、減量・斤量・条件・賞金・天候・馬場・毛色などを ml_dataset と同じ形にそろえる"""
    try:
        import harmonize
        import names
        extra = names.canon(extra, names.build_maps(base))
        return harmonize.fix(extra, hist=base)
    except Exception as e:
        log.warning("台帳の行の整形に失敗(そのまま使います): %s", e)
        return extra


_POS_SLOTS = {1: (1,), 2: (3, 4), 3: (2, 3, 4), 4: (1, 2, 3, 4)}     # 通過順の数 → 入れる pos_c 列(ml_dataset と同じ並べ方)


def fill_positions(df):
    """通過順の列(pos_c1〜c4, pos_pct_c*, pos_first/last_corner, pos_gain, n_corners)が空の行を、
    ledger/horse_agari.csv のコーナー通過順から埋める(作り方は ml_dataset と同じ)。new_ml_rows の行に使う"""
    p = Path(config.LEDGER_DIR) / "horse_agari.csv"
    if not p.exists() or not len(df):
        return df
    try:
        ag = pd.read_csv(p, usecols=["race_id", "um", "corners"], dtype={"race_id": str, "corners": str}, encoding="utf-8-sig")
    except Exception as e:
        log.warning("通過順の読み込みに失敗: %s", e)
        return df
    ag = ag.dropna(subset=["corners", "um"]).drop_duplicates(["race_id", "um"])
    ag["um"] = pd.to_numeric(ag["um"], errors="coerce")
    cmap = {(r, int(u)): c for r, u, c in zip(ag["race_id"], ag["um"], ag["corners"]) if pd.notna(u)}
    df = df.copy()
    cols = [f"pos_c{k}" for k in range(1, 5)] + [f"pos_pct_c{k}" for k in range(1, 5)] + ["pos_first_corner", "pos_last_corner", "pos_gain", "n_corners"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    fin = df["finish_pos"] if "finish_pos" in df else df.get("finish_rank")
    fin = pd.to_numeric(fin, errors="coerce") if fin is not None else pd.Series(np.nan, index=df.index)
    nfs = pd.to_numeric(df.get("field_size"), errors="coerce")
    need = df["n_corners"].isna() & df["pos_first_corner"].isna()
    n_fill = 0
    for i in df.index[need]:
        um = pd.to_numeric(df.at[i, "um"], errors="coerce")
        cs = cmap.get((str(df.at[i, "race_id"]), int(um))) if pd.notna(um) else None
        pos = [int(v) for v in re.findall(r"\d+", cs)] if isinstance(cs, str) else []
        if not pos:
            continue
        pos = pos[-4:]
        fs = nfs.at[i] if nfs is not None else np.nan
        for slot, v in zip(_POS_SLOTS[len(pos)], pos):
            df.at[i, f"pos_c{slot}"] = v
            df.at[i, f"pos_pct_c{slot}"] = (v - 1) / (fs - 1) if pd.notna(fs) and fs > 1 else np.nan
        df.at[i, "pos_first_corner"], df.at[i, "pos_last_corner"], df.at[i, "n_corners"] = pos[0], pos[-1], len(pos)
        df.at[i, "pos_gain"] = pos[0] - fin.at[i] if pd.notna(fin.at[i]) else np.nan
        n_fill += 1
    if n_fill:
        log.info("  通過順を horse_agari.csv から補完: %s 行", f"{n_fill:,}")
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
