# -*- coding: utf-8 -*-
"""STEP 4・6: オッズ(実オッズ・推定)と期待値

  期待回収率 = 的中確率 × オッズ。確率は2種類を並べる
    raw = オッズなしモデルそのまま / cor = 市場(単勝オッズ)で補正した確率。購入の判断には cor を使う
  実オッズが無い券種は、単勝オッズから推定して source='推定' と付ける(参考値)。単勝オッズが欠けたレースは計算しない
"""
import numpy as np

from order_model import Probs, blend, market, tensor


def est_odds(prob_market, c):
    """市場の確率から推定した確定オッズ。log(オッズ) = a + b・log(1/確率) を過去の払戻で合わせたもの"""
    if not np.isfinite(prob_market) or prob_market <= 0:
        return np.nan
    return max(1.0, float(np.exp(c["a"] + c["b"] * np.log(1 / prob_market))))


class RaceEV:
    def __init__(self, df, prm, real=None):
        self.df = df.reset_index(drop=True)
        self.um = self.df["um"].astype(int).tolist()
        pw, p3 = self.df["win_probability"].to_numpy(float), self.df["top3_probability"].to_numpy(float)
        self.odds = self.df["odds_win"].to_numpy(float)
        self.q = market(self.odds)
        self.prm, self.real = prm, real or {}
        self.raw = Probs(self.um, tensor(pw, p3, prm["order_raw"]))
        self.ok = bool(np.isfinite(self.q).all())
        if self.ok:
            self.pc = blend(pw, self.q, prm["blend"])
            self.cor = Probs(self.um, tensor(self.pc, p3, prm["order_cor"]))
            self.mkt = Probs(self.um, tensor(self.q, p3, prm["order_mkt"]))
        self._c = {}

    def quote(self, t, c):
        """→ dict(prob_raw, prob_cor, odds, odds_high, source, ev_raw, ev_cor)"""
        if (t, c) in self._c:
            return self._c[(t, c)]
        o = hi = np.nan
        src = "なし"
        if (t, c) in self.real:
            o, src = self.real[(t, c)], "実オッズ(下限)" if t in ("fuku", "wide") else "実オッズ"
        elif t == "tan":
            o = self.odds[self.um.index(c[0])]
            src = "実オッズ" if np.isfinite(o) else "なし"
        elif self.ok:
            o, src = est_odds(self.mkt.prob(t, c), self.prm["odds"][t]), "推定"
        if t == "fuku":
            hi = float(self.df["odds_place_high"].iloc[self.um.index(c[0])])
        pr = self.raw.prob(t, c)
        pc = self.cor.prob(t, c) if self.ok else np.nan
        r = {"prob_raw": pr, "prob_cor": pc, "odds": o, "odds_high": hi, "source": src, "ev_raw": pr * o, "ev_cor": pc * o, "ev_cor_high": pc * hi}
        self._c[(t, c)] = r
        return r


def summary(race, bets):
    """bets: [(券種, 組, 金額)] → 買い方全体の的中確率・期待払戻・期待収益・期待回収率・点数"""
    inv = sum(b[2] for b in bets)
    q = [race.quote(t, c) for t, c, _ in bets]
    back = {k: sum(b[2] * x[f"ev_{k}"] for b, x in zip(bets, q)) for k in ("raw", "cor")}
    tk = [(t, c) for t, c, _ in bets]
    return {"points": len(bets), "invest": inv, "hit_cor": race.cor.any_hit(tk) if race.ok and tk else np.nan, "hit_raw": race.raw.any_hit(tk) if tk else np.nan,
            "back_cor": back["cor"], "profit_cor": back["cor"] - inv, "roi_cor": back["cor"] / inv if inv else np.nan, "roi_raw": back["raw"] / inv if inv else np.nan,
            "estimated": any(x["source"] == "推定" for x in q)}
