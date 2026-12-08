"""過去の着順だけから作るレーティング (多頭数 Elo)。オッズは使わない。

各レースの出走馬どうしを総当たりで「先着したか」で比べ、期待値との差でレーティングを更新する。
- 特徴量に入れるのは **そのレースの前** のレーティングだけ (リークなし)
- 騎手・調教師も同じように「乗った馬の着順」で更新
- 当日の他レースの結果は前日予想では分からないので、更新は1日分まとめて翌日から反映する
"""
from collections import defaultdict

import numpy as np
import pandas as pd


def _race_delta(r, fin, k):
    n = len(r)
    if n < 2:
        return np.zeros(n)
    e = 1.0 / (1.0 + 10 ** ((r[None, :] - r[:, None]) / 400.0))  # e[i,j]: i が j に先着する期待
    s = (fin[:, None] < fin[None, :]).astype(float) + 0.5 * (fin[:, None] == fin[None, :])
    np.fill_diagonal(e, 0)
    np.fill_diagonal(s, 0)
    return k / (n - 1) * (s - e).sum(axis=1)


def add_ratings(df, k_horse=24.0, k_person=8.0, init=1500.0,
                race="race_id", date="date", horse="horse_key", fin="finish_rank",
                surface="surface", jockey="jockey", trainer="trainer"):
    d = df.sort_values([date, race]).copy()
    keys = {
        "elo_h": d[horse].astype(str).values,
        "elo_hs": (d[horse].astype(str) + "|" + d[surface].astype(str)).values,
    }
    ks = {"elo_h": k_horse, "elo_hs": k_horse}
    if jockey in d:
        keys["elo_j"] = d[jockey].astype(str).values
        ks["elo_j"] = k_person
    if trainer in d:
        keys["elo_t"] = d[trainer].astype(str).values
        ks["elo_t"] = k_person
    state = {name: defaultdict(lambda: init) for name in keys}
    count = defaultdict(int)
    out = {name: np.empty(len(d)) for name in keys}
    n_prev = np.empty(len(d))
    hk = keys["elo_h"]
    finv = d[fin].values.astype(float)
    dates = d[date].values
    races = d[race].values
    # 日ごとのブロック → 日の中でレースごと
    day_starts = np.r_[0, np.nonzero(dates[1:] != dates[:-1])[0] + 1, len(d)]
    for a, b in zip(day_starts[:-1], day_starts[1:]):
        pend = {name: defaultdict(float) for name in keys}
        rs = np.r_[a, a + np.nonzero(races[a + 1:b] != races[a:b - 1])[0] + 1, b]
        for s0, s1 in zip(rs[:-1], rs[1:]):
            f = finv[s0:s1]
            ok = ~np.isnan(f)
            for name, kv in keys.items():
                st = state[name]
                r = np.array([st[x] for x in kv[s0:s1]])
                out[name][s0:s1] = r
                if ok.sum() >= 2:
                    dl = _race_delta(r[ok], f[ok], ks[name])
                    for x, v in zip(kv[s0:s1][ok], dl):
                        pend[name][x] += v
            for i in range(s0, s1):
                n_prev[i] = count[hk[i]]
        for name in keys:
            st = state[name]
            for x, v in pend[name].items():
                st[x] += v
        for i in range(a, b):
            count[hk[i]] += 1
    for name in keys:
        d[name] = out[name]
    d["elo_n"] = n_prev
    # 初出走はレーティングに意味がないので欠損にする
    d.loc[d.elo_n == 0, ["elo_h"]] = np.nan
    d["elo_hs"] = d["elo_hs"].where(d["elo_hs"] != init)
    # レース内の相対値
    g = d.groupby(race)
    for c in ["elo_h", "elo_hs"]:
        d[c + "_rel"] = d[c] - g[c].transform("mean")
        d[c + "_rk"] = g[c].rank(ascending=False, pct=True)
    if "elo_j" in d:
        d["elo_jt"] = d["elo_j"] + d.get("elo_t", 0) - 2 * init
        d["elo_j_rel"] = d["elo_j"] - g["elo_j"].transform("mean")
    return d.sort_index()


RATING_FEATURES = ["elo_h", "elo_hs", "elo_n", "elo_h_rel", "elo_h_rk", "elo_hs_rel", "elo_hs_rk",
                   "elo_j", "elo_t", "elo_jt", "elo_j_rel"]


def add_perf_index(df, scale=12.0, cap=3.0, alpha=0.4, init=0.0,
                   race="race_id", date="date", horse="horse_key", tdiff="time_diff_win",
                   dist="distance", cls="class_rank"):
    """独自のパフォーマンス指数 (オッズ不使用)。
    レースの格 = 出走馬の (そのレース前の) 指数の平均。歴のある馬が3頭未満ならクラス別のこれまでの平均。
    その馬の出来 = レースの格 - scale * (勝ち馬とのタイム差 秒/km, 上限 cap)。勝ち馬は2着との差だけ加点。
    指数 = 出来の指数加重平均 (新しいほど重い)。結果は翌日から反映。"""
    d = df.sort_values([date, race]).copy()
    hk = d[horse].astype(str).values
    td = pd.to_numeric(d[tdiff], errors="coerce").values
    km = pd.to_numeric(d[dist], errors="coerce").fillna(1600).values / 1000.0
    cl = d[cls].fillna(-1).values if cls in d else np.zeros(len(d))
    races, dates = d[race].values, d[date].values
    ewm, last, hist = {}, {}, defaultdict(list)
    cls_sum, cls_n = defaultdict(float), defaultdict(int)
    o = {k: np.full(len(d), np.nan) for k in ["pi_ewm", "pi_last", "pi_mean3", "pi_best5", "pi_field"]}
    day_starts = np.r_[0, np.nonzero(dates[1:] != dates[:-1])[0] + 1, len(d)]
    for a, b in zip(day_starts[:-1], day_starts[1:]):
        pend = []
        rs = np.r_[a, a + np.nonzero(races[a + 1:b] != races[a:b - 1])[0] + 1, b]
        for s0, s1 in zip(rs[:-1], rs[1:]):
            idx = range(s0, s1)
            pre = np.array([ewm.get(hk[i], np.nan) for i in idx])
            for i in idx:
                h = hist.get(hk[i])
                if h:
                    o["pi_ewm"][i] = ewm[hk[i]]
                    o["pi_last"][i] = h[-1]
                    o["pi_mean3"][i] = np.mean(h[-3:])
                    o["pi_best5"][i] = np.max(h[-5:])
            c = cl[s0]
            if np.isfinite(pre).sum() >= 3:
                level = np.nanmean(pre)
            else:
                level = cls_sum[c] / cls_n[c] if cls_n[c] else init
            o["pi_field"][s0:s1] = level
            t = td[s0:s1] / km[s0:s1]
            if np.isfinite(t).sum() < 2:
                continue
            ts = np.sort(t[np.isfinite(t)])
            win_bonus = min(ts[1] - ts[0], cap) if len(ts) > 1 else 0.0
            ok = np.isfinite(t)
            m = np.where(t <= ts[0], -win_bonus, np.minimum(t - ts[0], cap))
            m = m - m[ok].mean()  # レース内で平均 0 → 指数が全体に下がっていかない
            for j, i in enumerate(idx):
                if ok[j]:
                    pend.append((hk[i], level - scale * m[j]))
            cls_sum[c] += level
            cls_n[c] += 1
        for h, p in pend:
            hist[h].append(p)
            ewm[h] = p if h not in ewm else alpha * p + (1 - alpha) * ewm[h]
    for k, v in o.items():
        d[k] = v
    g = d.groupby(race)
    for c in ["pi_ewm", "pi_best5", "pi_mean3"]:
        d[c + "_rel"] = d[c] - g[c].transform("mean")
        d[c + "_rk"] = g[c].rank(ascending=False, pct=True)
    d["pi_vs_field"] = d["pi_ewm"] - d["pi_field"]
    return d.sort_index()


PERF_FEATURES = ["pi_ewm", "pi_last", "pi_mean3", "pi_best5", "pi_field", "pi_ewm_rel", "pi_ewm_rk",
                 "pi_best5_rel", "pi_best5_rk", "pi_mean3_rel", "pi_mean3_rk", "pi_vs_field"]
