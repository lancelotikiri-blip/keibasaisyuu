# -*- coding: utf-8 -*-
"""STEP 5・6: 1〜3着の同時確率

  1着は1着率のまま、2着・3着は残った馬の中での強さの割合で決める(Plackett-Luce の拡張)
     2着の強さ = 1着率^a2 × (3着内率のオッズ)^b2 、3着の強さ = 1着率^a3 × (3着内率のオッズ)^b3
     a=1・b=0 が普通の Plackett-Luce(Harville)
  全ての着順の組(最大18×17×16通り)を直接計算するので、シミュレーションの誤差は無い。確率の単純な掛け算(独立の仮定)は使わない
"""
import numpy as np
from scipy.optimize import minimize

EPS = 1e-6
HARVILLE = {"a2": 1.0, "b2": 0.0, "a3": 1.0, "b3": 0.0}


def feats(pw, p3):
    q = np.clip(p3, 1e-4, 1 - 1e-4)
    return np.log(np.clip(pw, EPS, None)), np.log(q / (1 - q))


def tensor(pw, p3, prm):
    """T[i,j,k] = 1着i・2着j・3着k の確率。合計1、同じ馬の重複は0"""
    n = len(pw)
    if n < 3:
        raise ValueError("3頭未満は推定不能")
    s1 = np.clip(np.asarray(pw, float), EPS, None)
    s1 = s1 / s1.sum()
    x, z = feats(s1, np.asarray(p3, float))
    e = lambda a, b: (lambda v: np.exp(v - v.max()))(a * x + b * z)
    s2, s3 = e(prm["a2"], prm["b2"]), e(prm["a3"], prm["b3"])
    i, j, k = np.ogrid[:n, :n, :n]
    ok = (i != j) & (j != k) & (i != k)
    off = ~np.eye(n, dtype=bool)
    d2 = np.array([s2[off[a]].sum() for a in range(n)])
    P2 = s2[None, :] / d2[:, None] * off
    M = np.where(ok, s3[None, None, :], 0.0)
    P3 = M / np.maximum(M.sum(2, keepdims=True), 1e-300)
    return s1[:, None, None] * P2[:, :, None] * P3


class Probs:
    """1レースの券種別の的中確率"""

    def __init__(self, um, T, n_sale=None):
        self.um = [int(u) for u in um]
        self.ix = {u: i for i, u in enumerate(self.um)}
        self.T = T
        n = n_sale or len(self.um)
        self.place_k = 3 if n >= 8 else 2 if n >= 5 else 0     # 複勝の対象: 8頭以上=3着まで、5〜7頭=2着まで、4頭以下=発売なし
        self.win = T.sum((1, 2))
        self.ex = T.sum(2)
        self.pos2, self.pos3 = T.sum((0, 2)), T.sum((0, 1))
        self.top3 = self.win + self.pos2 + self.pos3
        S = T + T.transpose(0, 2, 1) + T.transpose(1, 0, 2) + T.transpose(1, 2, 0) + T.transpose(2, 0, 1) + T.transpose(2, 1, 0)
        self.tri = S                                           # 3頭が(順不同で)3着以内
        self.pair3 = S.sum(2)                                  # 2頭がともに3着以内

    def prob(self, t, c):
        i = [self.ix[u] for u in c]
        if t == "tan":
            return float(self.win[i[0]])
        if t == "fuku":
            return float({3: self.top3, 2: self.win + self.pos2, 0: np.full(len(self.um), np.nan)}[self.place_k][i[0]])
        if t == "wide":
            return float(self.pair3[i[0], i[1]])
        if t == "umaren":
            return float(self.ex[i[0], i[1]] + self.ex[i[1], i[0]])
        if t == "umatan":
            return float(self.ex[i[0], i[1]])
        if t == "sanrenpuku":
            return float(self.tri[i[0], i[1], i[2]])
        if t == "sanrentan":
            return float(self.T[i[0], i[1], i[2]])
        raise KeyError(t)

    def any_hit(self, tickets):
        """買い目のどれか1つ以上が当たる確率(重なりを二重に数えない)"""
        n = len(self.um)
        m = np.zeros((n, n, n), bool)
        for t, c in tickets:
            i = [self.ix[u] for u in c]
            if t == "tan":
                m[i[0]] = True
            elif t == "fuku":
                m[i[0]] = True
                m[:, i[0]] = True
                if self.place_k == 3:
                    m[:, :, i[0]] = True
            elif t in ("umaren", "umatan"):
                m[i[0], i[1]] = True
                if t == "umaren":
                    m[i[1], i[0]] = True
            elif t == "wide":
                for a, b in (i, i[::-1]):
                    m[a, b, :] = m[a, :, b] = m[:, a, b] = True
            elif t == "sanrentan":
                m[tuple(i)] = True
            else:
                from itertools import permutations
                for q in permutations(i):
                    m[q] = True
        return float(self.T[m].sum())


# ---------------------------------------------------------------- 推定(過去の着順から最尤法)
def pad(races, cols, width=18):
    """races: 1レースずつの DataFrame のリスト → {列: (レース数, width)}。余りは NaN"""
    out = {c: np.full((len(races), width), np.nan) for c in cols}
    for r, g in enumerate(races):
        for c in cols:
            out[c][r, :len(g)] = g[c].to_numpy(float)
    return out


def _nll_stage(w, X, alive, y):
    s = np.where(alive, sum(a * x for a, x in zip(w, X)), -np.inf)
    m = s.max(1, keepdims=True)
    return float(np.mean(m[:, 0] + np.log(np.exp(s - m).sum(1)) - s[np.arange(len(y)), y]))


def stage_data(A, pw="pw", p3="p3"):
    """着順が1・2・3着とも1頭ずつのレースだけを使う(同着は除く)"""
    R = A["finish_rank"]
    ok = ((R == 1).sum(1) == 1) & ((R == 2).sum(1) == 1) & ((R == 3).sum(1) == 1)
    R = R[ok]
    x, z = feats(np.nan_to_num(A[pw][ok], nan=.1), np.nan_to_num(A[p3][ok], nan=.1))
    here = np.isfinite(R)
    f, s, t = (R == 1).argmax(1), (R == 2).argmax(1), (R == 3).argmax(1)
    i = np.arange(len(R))
    a2 = here.copy()
    a2[i, f] = False
    a3 = a2.copy()
    a3[i, s] = False
    return x, z, here, a2, a3, f, s, t


def fit_order(A, use_p3=True, pw="pw", p3="p3"):
    x, z, _, a2, a3, _, s, t = stage_data(A, pw, p3)
    prm = {}
    for k, alive, y in ((2, a2, s), (3, a3, t)):
        X = [x, z] if use_p3 else [x]
        r = minimize(_nll_stage, [0.8] + [0.1] * (len(X) - 1), args=(X, alive, y), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
        prm[f"a{k}"], prm[f"b{k}"] = float(r.x[0]), float(r.x[1]) if use_p3 else 0.0
    return prm


def order_nll(A, prm, pw="pw", p3="p3"):
    """2着・3着を当てる対数損失(小さいほど正確)"""
    x, z, _, a2, a3, _, s, t = stage_data(A, pw, p3)
    return _nll_stage((prm["a2"], prm["b2"]), [x, z], a2, s), _nll_stage((prm["a3"], prm["b3"]), [x, z], a3, t)


def fit_blend(A):
    """市場で補正した1着率 ∝ モデルの1着率^α × 市場の確率^β の α・β"""
    R = A["finish_rank"]
    ok = (R == 1).sum(1) == 1
    here = np.isfinite(R[ok])
    X = [np.log(np.clip(np.nan_to_num(A[c][ok], nan=.1), EPS, None)) for c in ("pw", "q")]
    y = (R[ok] == 1).argmax(1)
    r = minimize(_nll_stage, [0.3, 0.7], args=(X, here, y), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
    return {"alpha": float(r.x[0]), "beta": float(r.x[1])}


def market(odds):
    """単勝オッズ → 市場の確率(合計1)。1頭でも欠けていれば全部 NaN(補完しない)"""
    o = np.asarray(odds, float)
    if not np.isfinite(o).all() or (o < 1).any():
        return np.full(len(o), np.nan)
    v = 1 / o
    return v / v.sum()


def blend(pw, q, b):
    v = b["alpha"] * np.log(np.clip(pw, EPS, None)) + b["beta"] * np.log(np.clip(q, EPS, None))
    v = np.exp(v - v.max())
    return v / v.sum()
