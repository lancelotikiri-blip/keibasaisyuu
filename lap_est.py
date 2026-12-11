# -*- coding: utf-8 -*-
"""馬ごとの個別ラップ(推定)。公開されているデータだけから作る:
  レースのハロンラップ(先頭の通過タイム)、各馬の走破タイム、各馬の上がり3F(horse_agari.csv)、コーナー通過順。

考え方:
  レースのラップ = 先頭の馬の通過タイム C(x)。各馬の通過タイムは H(x) = C(x) + g(x)(g = 先頭からの遅れ, 秒)。
  g が分かっている地点:
    スタート            g = 0
    ゴール前600m        g = (走破タイム − 上がり3F) − C(D−600)   … 上がり3Fは馬ごとに計測された値なので正確
    ゴール              g = 走破タイム − C(D)                    … 勝ち馬との着差(秒)
    各コーナー          g = s × (通過順 − 1) × √(コーナーの地点 / 最終コーナーの地点)
                        s(1頭あたりの秒)は、レースごとに「最終コーナーの通過順」と「その地点での遅れ」から求める
  コーナーの地点は、競馬場ごとの直線の長さから近似する(最終コーナー = ゴール − 直線、3角 = その280m手前、
  2角 = さらに直線と同じ長さの向こう正面の手前、1角 = その280m手前)。
  コーナーは最初のコーナーだけを使う(2026年の40レースで、勝ち馬の公開ラップと比べて誤差が最小だった)。
  g を地点のあいだで「先頭の経過時間」に比例してつなぎ、200mごとの H の差を個別ラップとする。
  ※ 推定値。勝ち馬40頭での誤差は1ハロンあたり平均0.15秒、テン3Fで平均0.22秒(レースラップをそのまま使うと0.18秒/0.49秒)。
    勝ち馬以外の答えは公開されていないので、後方の馬の誤差はこれより大きいかもしれない。

指標(1走ごと):
  ten3f   スタートから600mまでの個別タイム(テン3F)
  mid     600m地点からゴール前600mまでの200mあたりの平均(中盤。距離が1400m以上のときだけ)
  agari   上がり3F(実測)
  pace_h  ten3f − agari(マイナス = 前半が速い = 前傾)
"""
import re
import numpy as np
import pandas as pd

TURN = 280.0
# 直線の長さ(m)。(競馬場, 芝/ダート, 外回りか) → 長さ
STRAIGHT = {
    ("札幌", "芝"): 266, ("函館", "芝"): 262, ("福島", "芝"): 292, ("新潟", "芝"): 359, ("新潟", "芝", "外"): 659,
    ("東京", "芝"): 526, ("中山", "芝"): 310, ("中京", "芝"): 413, ("京都", "芝"): 328, ("京都", "芝", "外"): 404,
    ("阪神", "芝"): 357, ("阪神", "芝", "外"): 474, ("小倉", "芝"): 293,
    ("札幌", "ダート"): 264, ("函館", "ダート"): 260, ("福島", "ダート"): 296, ("新潟", "ダート"): 354, ("東京", "ダート"): 502,
    ("中山", "ダート"): 308, ("中京", "ダート"): 411, ("京都", "ダート"): 329, ("阪神", "ダート"): 353, ("小倉", "ダート"): 291,
}


def straight(venue, surface, ring):
    v, s = str(venue), str(surface)
    if isinstance(ring, str) and "外" in ring and (v, s, "外") in STRAIGHT:
        return STRAIGHT[(v, s, "外")]
    return STRAIGHT.get((v, s), 330)


def corner_points(D, S, k):
    """最後の k 個のコーナーの地点(スタートからの距離, m)。古い順"""
    c4 = D - S
    c3 = c4 - TURN
    c2 = c3 - S
    c1 = c2 - TURN
    pts = [c1, c2, c3, c4][-k:] if k else []
    return [p for p in pts if p > 50]


def parse_corners(s):
    if not isinstance(s, str) or not s:
        return []
    out = []
    for t in s.split("-"):
        t = re.sub(r"[^\d]", "", t)
        out.append(int(t) if t else np.nan)
    return out


# コーナー通過順の記号 → 先行馬との差(馬身)。記号の意味は netkeiba の結果ページの「記号の見方」より
#   ,  1馬身以上2馬身未満   -  2馬身以上5馬身未満   =  5馬身以上   記号なし/( ) の中  1馬身未満(並走)
SEP_LEN = {",": 1.5, "-": 3.5, "=": 6.0, "": 0.5}
GROUP_LEN = 0.0          # ( ) の中の馬どうし(並走)
METER_PER_LEN = 3.0      # 1馬身を秒にするときの長さ(m)。ml_dataset の着差 47万組で 1馬身≒0.16〜0.19秒 = 約3.0m÷速度


def parse_corner_text(text):
    """例 "9,14(3,16)(5,12,8)(1,7)13(2,6,10)4(11,15)" → {馬番: 先頭からの差(馬身)}"""
    import unicodedata
    t = unicodedata.normalize("NFKC", str(text or "")).replace("*", "")
    toks = re.findall(r"\d+|[(),=\-]", t.replace(" ", ""))
    out, gap, sep, depth, first = {}, 0.0, "", 0, True
    for k in toks:
        if k == "(":
            depth += 1
            gap += 0.0 if first else SEP_LEN.get(sep, 0.5)
            sep, first = "", False
            in_first = True
        elif k == ")":
            depth -= 1; sep = ""
        elif k in ",-=":
            sep = k if depth == 0 else sep
        else:
            if depth > 0:
                if not in_first:
                    gap += GROUP_LEN
                in_first = False
            else:
                gap += 0.0 if first else SEP_LEN.get(sep, 0.5)
                first = False
            out[int(k)] = round(gap, 2)
            sep = "" if depth == 0 else sep
    return out


# コーナーの位置: 競馬場・芝ダートごとに (コーナーの長さ m, 向こう正面 = 直線 × 倍率, 最終コーナー = ゴール − 直線 − ずれ m)。
# 2026年の勝ち馬の公開ラップ(約3,100レース)の半分で選び、残り半分で確かめた(中盤のラップの誤差 0.167 → 0.148 秒)
GEOM = {"中京_ダート": (200, 1.6, 0), "中京_芝": (280, 1.6, -60), "中山_ダート": (360, 1.6, -60), "中山_芝": (360, 1.6, -60),
        "京都_ダート": (360, 1.6, -60), "京都_芝": (450, 1.3, 60), "京都_芝_外": (450, 1.0, 60), "函館_ダート": (360, 1.6, -60),
        "函館_芝": (450, 1.6, -60), "小倉_ダート": (360, 0.8, 60), "小倉_芝": (360, 1.6, -60), "札幌_ダート": (450, 0.8, 0),
        "札幌_芝": (450, 1.6, -60), "東京_ダート": (450, 1.6, 0), "東京_芝": (450, 1.3, 0), "福島_ダート": (280, 1.6, 60),
        "福島_芝": (280, 1.6, 60), "阪神_ダート": (200, 1.6, 60), "阪神_芝": (450, 1.6, 60)}
# 新潟は全コーナーを使うと確かめのレースで悪くなったので、最初のコーナーだけ使う
FIRST_ONLY = {"新潟_ダート", "新潟_芝", "新潟_芝_外"}


def course_group(venue, surface, ring):
    return f"{venue}_{surface}" + ("_外" if isinstance(ring, str) and "外" in ring else "")


def corner_point_no(D, S, c, geom=None):
    """コーナー番号(1〜4) → スタートからの距離(m)。geom = (コーナーの長さ, 向こう正面の倍率, 最終コーナーのずれ)"""
    turn, back, off = geom or (TURN, 1.0, 0)
    c4 = D - S - off
    return {4: c4, 3: c4 - turn, 2: c4 - turn - S * back, 1: c4 - 2 * turn - S * back}.get(int(c))


def race_laps(laps, D):
    """laps: 200mごとのレースラップ(最初は端数の距離のことがある)。→ 各ラップの終点の距離と、先頭の通過タイム"""
    laps = [float(x) for x in laps if pd.notna(x)]
    n = len(laps)
    if n == 0:
        return None, None
    first = D - 200 * (n - 1)
    xs = np.array([first + 200 * i for i in range(n)], dtype=float)
    return xs, np.cumsum(laps)


def estimate_race(D, laps, venue, surface, ring, horses, corner_gaps=None, use="auto"):
    """horses: DataFrame(um, time_sec, agari, corners)。corner_gaps: {コーナー番号: {馬番: 差(馬身)}}(あれば通過順より優先)。
    use: "auto"(GEOM のある場所は全コーナー、それ以外は最初のコーナーだけ) / "all" / "first"。→ DataFrame(um, laps(リスト), ten3f, mid, agari, pace_h)"""
    grp = course_group(venue, surface, ring)
    geom = GEOM.get(grp) if use != "first" else None
    if use == "auto":
        use = "all" if (geom and grp not in FIRST_ONLY) else "first"
    xs, C = race_laps(laps, D)
    if xs is None or abs(xs[-1] - D) > 1:
        return None
    S = straight(venue, surface, ring)
    Cx = lambda x: float(np.interp(x, np.r_[0.0, xs], np.r_[0.0, C]))
    win = C[-1]
    h = horses.dropna(subset=["time_sec"]).copy()
    if h.empty:
        return None
    h["gfin"] = h.time_sec - win
    h["g600"] = (h.time_sec - h.agari) - Cx(D - 600)
    h["pos"] = h.corners.map(parse_corners)
    k = int(h.pos.map(len).max()) if len(h) else 0
    cps = corner_points(D, S, k)
    # 1頭あたりの秒 s を、最終コーナーの通過順と、その地点での遅れから求める
    xl = cps[-1] if cps else None
    s = np.nan
    if xl is not None:
        w = (xl - (D - 600)) / 600.0
        gl = h.g600 if xl <= D - 600 else h.g600 * (1 - w) + h.gfin * w
        pl = h.pos.map(lambda p: p[-1] if len(p) else np.nan)
        ok = gl.notna() & pl.notna() & (pl > 1)
        if ok.sum() >= 3:
            s = float(np.median(gl[ok].clip(lower=0) / (pl[ok] - 1)))
    if not np.isfinite(s) or s <= 0:
        s = 0.12
    s = float(np.clip(s, 0.03, 0.4))
    out = []
    for q in h.itertuples():
        px, py = [0.0], [0.0]
        p = q.pos[-len(cps):] if cps else []
        off = len(cps) - len(p)
        if corner_gaps:
            cs = sorted(corner_gaps)
            for c in (cs if use == "all" else cs[:1]):
                x = corner_point_no(D, S, c, geom if use == "all" else None)
                L = corner_gaps[c].get(int(q.um))
                if x is None or L is None or not (50 < x < D - 650):
                    continue
                i = min(int(np.searchsorted(xs, x)), len(xs) - 1)
                v = (xs[i] - (xs[i - 1] if i else 0.0)) / (C[i] - (C[i - 1] if i else 0.0))   # その地点の先頭の速さ(m/秒)
                px.append(x); py.append(L * METER_PER_LEN / v)
        elif len(p) and pd.notna(p[0]) and cps[off] < D - 650:        # 差の記号が無いときは、最初のコーナーの通過順から
            x = cps[off]
            px.append(x); py.append(s * (p[0] - 1) * np.sqrt(x / xl))
        if pd.notna(q.g600) and D > 700:
            px.append(D - 600.0); py.append(float(q.g600))
        px.append(float(D)); py.append(float(q.gfin))
        o = np.argsort(px); px, py = np.array(px)[o], np.array(py)[o]
        g = np.interp(C, [Cx(x) for x in px], py)                       # 地点のあいだは先頭の経過時間で補間
        H = C + g
        lp = np.diff(np.r_[0.0, H])
        ten = float(np.interp(600, np.r_[0.0, xs], np.r_[0.0, H])) if D >= 1000 else np.nan
        mid = np.nan
        if D >= 1400 and pd.notna(q.agari):
            t_mid = (q.time_sec - q.agari) - ten
            mid = t_mid / ((D - 1200) / 200.0)
        out.append({"um": int(q.um), "laps": [round(float(v), 2) for v in lp], "ten3f": round(ten, 2) if pd.notna(ten) else np.nan,
                    "mid": round(mid, 2) if pd.notna(mid) else np.nan, "agari": q.agari,
                    "pace_h": round(ten - q.agari, 2) if pd.notna(ten) and pd.notna(q.agari) else np.nan, "s": round(s, 3)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 全レースの一括計算
OUT_FILE = "horse_laps.csv.gz"
OUT_COLS = ["race_id", "um", "ten3f", "mid", "agari", "pace_h", "ten_idx", "ag_idx", "src", "laps"]


def build_all(save=True):
    """全レースの個別ラップ(推定)と指数を作って ledger/horse_laps.csv.gz に保存。
    ラップ: ledger/race_laps.csv(差の記号つき通過順あり)を優先、無ければ ml_dataset の lap_1〜lap_18(通過順の順位だけ使う)。
    ten_idx / ag_idx: テン3F・上がり3Fを、同じコース(競馬場・芝ダ・距離・内外)・同じクラスの全馬の平均と比べた指数(50が平均、速いほど高い、1標準偏差=10)"""
    import logging
    import config
    import data_loader
    log = logging.getLogger("keiba")
    d = data_loader.load_data()
    d = d[(d.get("is_jump", 0) != 1) & d["surface"].isin(["芝", "ダート"])].copy()
    d["race_id"] = d["race_id"].astype(str)
    d["um"] = pd.to_numeric(d["um"], errors="coerce")
    d = d.dropna(subset=["um"])
    d["um"] = d["um"].astype(int)
    ag = pd.read_csv(config.LEDGER_DIR / "horse_agari.csv", dtype={"race_id": str}, encoding="utf-8-sig")
    ag["um"] = pd.to_numeric(ag["um"], errors="coerce")
    ag = ag.dropna(subset=["um"]).astype({"um": int}).drop_duplicates(["race_id", "um"])
    d = d.drop(columns=[c for c in ("agari", "corners") if c in d]).merge(ag[["race_id", "um", "agari", "corners"]], on=["race_id", "um"], how="left")
    rl = {}
    p = config.LEDGER_DIR / "race_laps.csv"
    if p.exists():
        t = pd.read_csv(p, dtype=str, encoding="utf-8-sig")
        rl = {r.race_id: r for r in t.itertuples()}
    lapcols = [f"lap_{i}" for i in range(1, 19)]
    ml = pd.read_csv(config.BASE_DIR / "ml_dataset.csv.gz", usecols=["race_id"] + lapcols, low_memory=False).drop_duplicates("race_id")
    ml["race_id"] = ml["race_id"].astype(str)
    mlaps = {r[0]: [x for x in r[1:] if pd.notna(x)] for r in ml.itertuples(index=False)}
    out = []
    for n, (rid, g) in enumerate(d.groupby("race_id", sort=False)):
        f = g.iloc[0]
        D = int(f["distance"]) if pd.notna(f["distance"]) else 0
        cg, src = None, "pos"
        if rid in rl and isinstance(rl[rid].laps, str):
            laps = [float(x) for x in rl[rid].laps.split("-")]
            cg = {c: parse_corner_text(getattr(rl[rid], f"c{c}")) for c in range(1, 5) if isinstance(getattr(rl[rid], f"c{c}"), str)}
            src = "gap" if cg else "pos"
        elif mlaps.get(rid):
            laps = mlaps[rid]
        else:
            continue
        try:
            e = estimate_race(D, laps, f["venue"], f["surface"], f.get("course_ring"), g[["um", "time_sec", "agari", "corners"]], corner_gaps=cg or None)
        except Exception:
            e = None
        if e is None or e.empty:
            continue
        e.insert(0, "race_id", rid)
        e["src"] = src
        e["key"] = f"{f['venue']}_{f['surface']}_{D}_{'外' if isinstance(f.get('course_ring'), str) and '外' in f.get('course_ring') else ''}"
        e["cls"] = f.get("class_rank")
        out.append(e)
        if n % 5000 == 0:
            log.info("  個別ラップ: %d レース", n)
    r = pd.concat(out, ignore_index=True)
    # 走破タイムやラップの誤りで不自然になった馬は外す(最初のラップは端数の距離のことがあるので 5〜17秒 で見る)
    bad = r["laps"].map(lambda v: (len(v) < 2 or min(v[1:]) < 9.5 or max(v[1:]) > 17.0 or not 5.0 <= v[0] <= 17.0))
    r = r[~bad].copy()
    log.info("  不自然なラップで外した馬: %d頭", int(bad.sum()))
    # 基準は「同じコース・同じクラス」の全馬(30頭未満なら同じコースの全クラス)
    r["key2"] = r["key"] + "_" + r["cls"].astype(str)
    for c, nm in (("ten3f", "ten_idx"), ("agari", "ag_idx")):
        z = pd.Series(np.nan, index=r.index)
        for k in ("key", "key2"):
            st = r.groupby(k)[c].agg(["mean", "std", "count"])
            mu, sd, n_ = r[k].map(st["mean"]), r[k].map(st["std"]), r[k].map(st["count"])
            z = ((mu - r[c]) / sd).where(n_ >= 30, z)
        r[nm] = (50 + 10 * z).clip(0, 100).round(1)
    r["laps"] = r["laps"].map(lambda v: "-".join(f"{x:.2f}" for x in v))
    r = r[OUT_COLS]
    if save:
        r.to_csv(config.LEDGER_DIR / OUT_FILE, index=False, encoding="utf-8", compression="gzip")
        log.info("個別ラップ: %d レース / %d頭 を %s に保存(差の記号つき %d頭)", r.race_id.nunique(), len(r), OUT_FILE, (r.src == "gap").sum())
    return r


def load_all():
    import config
    p = config.LEDGER_DIR / OUT_FILE
    if not p.exists():
        return pd.DataFrame(columns=OUT_COLS)
    r = pd.read_csv(p, dtype={"race_id": str})
    r["um"] = r["um"].astype(int)
    return r
