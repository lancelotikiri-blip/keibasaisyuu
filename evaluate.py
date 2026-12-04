# -*- coding: utf-8 -*-
"""評価指標・的中率・回収率・総合スコア・グラフ"""
import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger("keiba")


# ----------------------------------------------------------------------------
def reg_metrics(y, p):
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    sse = np.sum((y - p) ** 2)
    return {"r2": 1 - sse / np.sum((y - y.mean()) ** 2), "rmse": float(np.sqrt(sse / len(y))),
            "mae": float(np.mean(np.abs(y - p)))}


def _top3_table(df):
    d = df.sort_values(["race_id", "pred"], kind="stable").copy()
    d["pr"] = d.groupby("race_id").cumcount() + 1
    top = d[d["pr"] <= 3]
    um = top.pivot(index="race_id", columns="pr", values="um")
    fr = top.pivot(index="race_id", columns="pr", values="finish_rank")
    ok = fr.notna().all(axis=1)
    return um[ok], fr[ok]


def hit_metrics(df):
    """レースごとに、予測タイムが速い順に並べて的中を判定"""
    um, fr = _top3_table(df)
    f1, f2, f3 = fr[1], fr[2], fr[3]
    hits = {
        "win": f1 == 1,
        "place": f1 <= 3,
        "umaren": (f1 <= 2) & (f2 <= 2),
        "wide": (f1 <= 3) & (f2 <= 3),
        "sanrenpuku": (f1 <= 3) & (f2 <= 3) & (f3 <= 3),
    }
    out = {k: float(v.mean()) for k, v in hits.items()}
    out["n_races"] = int(len(fr))
    return out, um


def race_extra_metrics(df):
    """レース内の並びの良さ(参考指標): レース平均を引いたRMSEと、予測と実タイムのスピアマン相関の平均"""
    y, p = df["y"].values, df["pred"].values
    g = df["race_id"].values
    ym = pd.Series(y).groupby(g).transform("mean").values
    pm = pd.Series(p).groupby(g).transform("mean").values
    within = float(np.sqrt(np.mean(((y - ym) - (p - pm)) ** 2)))
    ry = pd.Series(y).groupby(g).rank().values
    rp = pd.Series(p).groupby(g).rank().values
    t = pd.DataFrame({"g": g, "a": ry, "b": rp})
    sp = t.groupby("g").apply(lambda x: x["a"].corr(x["b"]), include_groups=False) if _has_include_groups() \
        else t.groupby("g").apply(lambda x: x["a"].corr(x["b"]))
    return {"rmse_within_race": within, "spearman_mean": float(sp.mean())}


def _has_include_groups():
    try:
        pd.DataFrame({"g": [1], "a": [1]}).groupby("g").apply(lambda x: 0, include_groups=False)
        return True
    except TypeError:
        return False


# ----------------------------------------------------------------------------
BETS = ["win", "place", "umaren", "wide", "sanrenpuku"]
PAY_KEY = {"win": "tan", "place": "fuku", "umaren": "umaren", "wide": "wide", "sanrenpuku": "sanrenpuku"}


def build_payout_index(payouts):
    """(race_id, 券種) -> {組番: 払戻額}。組番が復元できていない行(同着等)は除く"""
    if payouts is None:
        return None
    idx = {}
    p = payouts.dropna(subset=["combo"])
    # 元データに桁が連結した壊れた配当(例: 馬連 2,140,688,000円)があるため、現実的な上限を超えた行を含む(レース,券種)は除外する
    caps = {"tan": 1_000_000, "fuku": 100_000, "umaren": 700_000, "wide": 200_000, "sanrenpuku": 10_000_000}
    allp = payouts
    for bt in PAY_KEY.values():
        bad = set(allp.loc[(allp["bet_type"] == bt) & (allp["payout"] > caps[bt]), "race_id"])
        if bad:
            log.info("  配当の異常値を含むため回収率の計算から除外: %s %dレース", bt, len(bad))
        g = p[(p["bet_type"] == bt) & ~p["race_id"].isin(bad)]
        d = {}
        for r, c, v in zip(g["race_id"].values, g["combo"].values, g["payout"].values):
            d.setdefault(r, {})[str(c)] = v
        idx[bt] = d
    return idx


def roi_metrics(um, idx):
    """各券種を1レース100円ずつ(予想上位の組)購入した場合の回収率(%)。払戻の組番が分かるレースだけが対象"""
    if idx is None:
        return {}
    out = {}
    u = um.astype(int)
    cands = {
        "win": u[1].astype(str),
        "place": u[1].astype(str),
        "umaren": u[[1, 2]].apply(lambda r: "-".join(map(str, sorted(r))), axis=1),
        "wide": u[[1, 2]].apply(lambda r: "-".join(map(str, sorted(r))), axis=1),
        "sanrenpuku": u[[1, 2, 3]].apply(lambda r: "-".join(map(str, sorted(r))), axis=1),
    }
    for b in BETS:
        table = idx[PAY_KEY[b]]
        races = [r for r in cands[b].index if r in table]
        if not races:
            out[f"roi_{b}"], out[f"roi_n_{b}"] = np.nan, 0
            continue
        ret = sum(table[r].get(cands[b][r], 0) for r in races)
        out[f"roi_{b}"] = ret / (100.0 * len(races)) * 100
        out[f"roi_n_{b}"] = len(races)
    return out


# ----------------------------------------------------------------------------
def composite_scores(table, weights=None):
    """総合スコア: 各指標をモデル間で min-max 正規化(0〜1)し、RMSE/MAEは向きを反転(小さいほど1)して重み付き合計"""
    w = dict(weights or config.SCORE_WEIGHTS)
    cols = [c for c in w if c in table.columns]
    z = pd.DataFrame(index=table.index)
    for c in cols:
        v = table[c].astype(float)
        rng = v.max() - v.min()
        s = (v - v.min()) / rng if rng > 0 else pd.Series(0.5, index=v.index)
        z[c] = 1 - s if c in ("rmse", "mae") else s
    tot = sum(w[c] for c in cols)
    return sum(z[c] * w[c] for c in cols) / tot


# ----------------------------------------------------------------------------
def setup_font():
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    cand = ["Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "Yu Gothic", "Meiryo",
            "Hiragino Sans", "MS Gothic"]
    names = {f.name for f in fm.fontManager.ttflist}
    if not any(c in names for c in cand):
        for pat in ("/usr/share/fonts/**/*CJK*", "/usr/share/fonts/**/*Gothic*", "/usr/share/fonts/**/*IPA*"):
            for f in glob.glob(pat, recursive=True):
                try:
                    fm.fontManager.addfont(f)
                except Exception:
                    pass
        names = {f.name for f in fm.fontManager.ttflist}
    for c in cand:
        if c in names:
            plt.rcParams["font.family"] = c
            break
    else:
        log.warning("日本語フォントが見つからないためグラフの日本語が□になります (Colab: !apt-get install -y fonts-noto-cjk)")
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_scatter(df, title, path, seed=0):
    plt = setup_font()
    s = df.sample(min(20000, len(df)), random_state=seed)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    ax[0].scatter(s["y"], s["pred"], s=3, alpha=0.25, color="#2a6fdb")
    lo, hi = float(min(s["y"].min(), s["pred"].min())), float(max(s["y"].max(), s["pred"].max()))
    ax[0].plot([lo, hi], [lo, hi], color="red", lw=1)
    ax[0].set_xlabel("実タイム(秒)")
    ax[0].set_ylabel("予測タイム(秒)")
    ax[0].set_title("実タイム vs 予測タイム(全体)")
    # レース内の並びを見る: レース平均を引いた差
    ym = s["y"] - df.groupby("race_id")["y"].transform("mean").reindex(s.index)
    pm = s["pred"] - df.groupby("race_id")["pred"].transform("mean").reindex(s.index)
    ax[1].scatter(ym, pm, s=3, alpha=0.25, color="#e08a1e")
    m = float(max(ym.abs().max(), pm.abs().max()))
    ax[1].plot([-m, m], [-m, m], color="red", lw=1)
    ax[1].set_xlabel("実タイム − レース平均(秒)")
    ax[1].set_ylabel("予測タイム − レース平均(秒)")
    ax[1].set_title("レース内での差(順位予想に効く部分)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_importance(imp, title, path, top=25):
    plt = setup_font()
    s = pd.Series(imp).sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(s) + 1.5))
    ax.barh(s.index, s.values, color="#6a5acd")
    ax.set_title(title)
    ax.set_xlabel("重要度(合計1に正規化)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
