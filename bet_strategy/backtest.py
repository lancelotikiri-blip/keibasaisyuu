# -*- coding: utf-8 -*-
"""STEP 9・10: 同じ予算・同じレースで8つの買い方を比べる

■ 結果を見る前に決めたこと
  予算: 1レース3,600円。対象は dataset.load の条件(新馬・7頭以下・壊れた払戻を除く)
  期間: 2019-22=係数と軸の選び方(g)を決める / 2023-24=買い方を1つ選ぶ / 2025-26=採点だけ(過去の分析で何度か見ている期間)
  方式: 全部買う=形だけの比較 / 補正EV=市場補正後の期待回収率が1を超えた買い目だけ / そのままEV=モデルの確率で1を超えた買い目だけ(過信の確認用)
  軸の選び方 g: 0(3着内率だけ)・1・2(割安さを重視)から、2019-22年の『全部買う』の8つの平均回収率で1つ選ぶ
  レースごとの選択: 8つのうち補正後の期待回収率が最も高いものを買う(自動選択)
  選び方: 2023-24年の(回収率−1標準誤差)が最大で、150レース以上買ったもの
  判定: 合格 = 採点年の回収率の95%下限が100%超
  python bet_strategy/backtest.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import adapter
import dataset
import stake
import strategies as st
from adapter import JA, OUT
from ev import RaceEV
from fit import PARAMS, year

BUDGET = 3600
SUMMARY = PARAMS.with_name("backtest_summary.json")
AUTO = "自動選択"
MODES = ("全部買う", "補正EV", "そのままEV")


def settle(bets, pay):
    """[(券種, 組, 金額, 区分)] → 払戻額のリスト(払戻は100円あたり)"""
    return [b[2] / 100 * pay.get((b[0], b[1]), 0) for b in bets]


def one_race(a):
    g, pay, prm, gs, modes = a
    race, rid, y = RaceEV(adapter.from_history(g), prm), g["race_id"].iloc[0], year(g)
    rows, types = [], []
    for gg in gs:
        ro, exp = st.roles(race, gg), {}
        for nm in st.NAMES:
            bets = st.build(race, ro, nm, BUDGET)
            q = [race.quote(b[0], b[1]) for b in bets]
            exp[nm] = sum(b[2] * x["ev_cor"] for b, x in zip(bets, q)) / sum(b[2] for b in bets)
            for mode in modes:
                bb = bets if mode == "全部買う" else stake.keep_positive(bets, [x["ev_cor" if mode == "補正EV" else "ev_raw"] for x in q])
                if not bb:
                    continue
                r = settle(bb, pay)
                e = sum(b[2] * race.quote(b[0], b[1])["ev_cor"] for b in bb)
                hit = race.cor.any_hit([(b[0], b[1]) for b in bb]) if y >= 2023 and mode == "全部買う" else np.nan
                rows.append((rid, str(g["date"].iloc[0])[:10], y, gg, mode, nm, len(bb), sum(b[2] for b in bb), sum(r), e, hit))
                if y >= 2023:
                    for t in {b[0] for b in bb}:
                        i = [k for k, b in enumerate(bb) if b[0] == t]
                        types.append((y, mode, nm, t, len(i), sum(bb[k][2] for k in i), sum(r[k] for k in i), any(r[k] > 0 for k in i)))
        top = max(exp, key=exp.get)
        rows += [(*x[:5], AUTO, *x[6:]) for x in rows if x[3] == gg and x[4] == "全部買う" and x[5] == top]
    return rows, types


def run(races, pay, prm, gs, modes):
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(one_race, [(g, pay[g["race_id"].iloc[0]], prm, gs, modes) for g in races], chunksize=100))
    return (pd.DataFrame([r for o in out for r in o[0]], columns=["race_id", "date", "year", "g", "方式", "買い方", "点数", "投資", "払戻", "期待払戻", "予測的中率"]),
            pd.DataFrame([r for o in out for r in o[1]], columns=["year", "方式", "買い方", "券種", "点数", "投資", "払戻", "的中"]))


def stats(x, boot=0):
    """1レース1行(日付順)の成績。最大の落ち込みは累計損益の山から谷まで、連敗は払戻0円が続いた数"""
    i, r = x["投資"].to_numpy(float), x["払戻"].to_numpy(float)
    roi = r.sum() / i.sum()
    bal = np.r_[0, np.cumsum(r - i)]
    run_, worst = 0, 0
    for v in r:
        run_ = 0 if v > 0 else run_ + 1
        worst = max(worst, run_)
    o = {"レース": len(x), "的中率%": (r > 0).mean() * 100, "回収率%": roi * 100, "se": np.sqrt(((r - roi * i) ** 2).sum()) / i.sum() * 100, "投資": int(i.sum()), "払戻": int(r.sum()), "収支": int((r - i).sum()),
         "最大の落ち込み": int((np.maximum.accumulate(bal) - bal).max()), "最長連敗": worst, "平均点数": x["点数"].mean(), "平均投資": i.mean(), "予想回収率%": x["期待払戻"].sum() / i.sum() * 100}
    if boot:
        k = np.random.default_rng(0).integers(0, len(x), (boot, len(x)))
        lo, hi = np.percentile(r[k].sum(1) / i[k].sum(1) * 100, [2.5, 97.5])
        m = x.groupby(x["date"].str[:7])[["投資", "払戻"]].sum()
        keep = np.argsort(-r)[5:]
        o |= {"95%": f"{lo:.0f}〜{hi:.0f}", "下限": lo, "100%超の月": f"{(m['払戻'] > m['投資']).sum()}/{len(m)}", "上位5レースを除く%": r[keep].sum() / i[keep].sum() * 100}
    return pd.Series(o)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.unicode.east_asian_width", True)
    prm = json.loads(PARAMS.read_text(encoding="utf-8"))
    races, pay, log = dataset.load()
    print(log, "最後の日", max(str(g["date"].iloc[0]) for g in races))
    a, _ = run([g for g in races if year(g) <= 2022], pay, prm, (0, 1, 2), ("全部買う",))
    z = a[a["買い方"] != AUTO].groupby(["g", "買い方"])[["投資", "払戻"]].sum()
    t = (z["払戻"] / z["投資"] * 100).unstack("g")
    print("\n■ 軸の選び方 g の比較(2019-22年、全部買う、回収率%)\n" + t.reindex(st.NAMES).round(1).to_string())
    g = int(t.mean().idxmax())
    print("平均", t.mean().round(1).to_dict(), "→ 選んだ g =", g)
    prm["axis_g"] = g
    PARAMS.write_text(json.dumps(prm, ensure_ascii=False, indent=1), encoding="utf-8")
    b, ty = run([x for x in races if year(x) >= 2023], pay, prm, (g,), MODES)
    d = pd.concat([a[a["g"] == g], b]).sort_values(["date", "race_id"])
    d["期"] = np.select([d["year"] <= 2022, d["year"] <= 2024], ["2019-22", "2023-24"], "2025-26")
    d.to_csv(OUT / "backtest_races.csv.gz", index=False)
    order = st.NAMES + [AUTO]
    for mode in MODES:
        print(f"\n===== 方式: {mode} =====")
        for per in ("2019-22", "2023-24", "2025-26"):
            x = d[(d["方式"] == mode) & (d["期"] == per)]
            if len(x):
                s = pd.DataFrame({k: stats(v, 4000 if per != "2019-22" else 0) for k, v in x.groupby("買い方")}).T
                s = s.reindex([o for o in order if o in s.index]).drop(columns=["下限"], errors="ignore")
                print(f"\n■ {per}\n" + s.map(lambda v: round(v, 1) if isinstance(v, float) else v).to_string())
    v = d[d["期"] == "2023-24"].groupby(["方式", "買い方"]).apply(stats, include_groups=False)
    v = v[(v["レース"] >= 150) & (v.index.get_level_values(0) != "そのままEV")]
    v["点"] = v["回収率%"] - v["se"]
    best = v["点"].idxmax()
    s = stats(d[(d["期"] == "2025-26") & (d["方式"] == best[0]) & (d["買い方"] == best[1])], 10000)
    print(f"\n■ 2023-24年で選んだ1つ: {best} → 採点 {s['回収率%']:.1f}% (95% {s['95%']}) {'合格' if s['下限'] > 100 else '不合格'}")
    past = d[(d["方式"] == "全部買う") & (d["year"] >= 2023)].groupby("買い方")[["投資", "払戻"]].sum()
    ev = d[(d["方式"] == "補正EV") & (d["year"] >= 2023)][["投資", "払戻", "期待払戻"]].sum()
    SUMMARY.write_text(json.dumps({"期間": "2023-2026", "買い方別の回収率": (past["払戻"] / past["投資"]).round(4).to_dict(),
                                   "補正EVが1を超えた買い目": {"予想": round(ev["期待払戻"] / ev["投資"], 4), "実際": round(ev["払戻"] / ev["投資"], 4)}}, ensure_ascii=False, indent=1), encoding="utf-8")
    y = d[d["方式"] == "全部買う"].groupby(["買い方", "year"])[["投資", "払戻"]].sum()
    print("\n■ 年別の回収率%(全部買う)\n" + (y["払戻"] / y["投資"] * 100).unstack().reindex(order).round(0).astype(int).to_string())
    q = b[b["方式"] == "全部買う"].groupby("買い方").apply(lambda x: pd.Series({"予測的中率%": x["予測的中率"].mean() * 100, "実際%": (x["払戻"] > 0).mean() * 100}), include_groups=False)
    print("\n■ 的中率の予測は正しいか(2023-26年)\n" + q.reindex(order).round(1).to_string())
    ty["券種"] = ty["券種"].map(JA)
    w = ty[ty["year"] >= 2025].groupby(["方式", "券種"]).agg(買ったレース数=("点数", "size"), 点数=("点数", "sum"), 投資=("投資", "sum"), 払戻=("払戻", "sum"), 的中率=("的中", "mean"))
    print("\n■ 券種別(2025-26年、8つの買い方の合計)\n" + w.assign(**{"回収率%": w["払戻"] / w["投資"] * 100, "的中率": w["的中率"] * 100}).round(1).to_string())


if __name__ == "__main__":
    main()
