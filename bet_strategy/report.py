# -*- coding: utf-8 -*-
"""STEP 10: 1レースの馬券戦略分析を表示する(分析用。購入はしない)

  python bet_strategy/report.py 202609050411 --budget 3600     # ledger/marks.json にあるレース
  python bet_strategy/report.py --list                         # 分析できるレースの一覧
"""
import argparse
import json
import sys

import numpy as np

import adapter
import stake
import strategies as st
from adapter import JA
from ev import RaceEV, summary
from fit import PARAMS

pct = lambda v, d=1: "-" if v is None or not np.isfinite(v) else f"{v * 100:.{d}f}%"


def name(t, c):
    return f"{JA[t]} " + ("→" if t in adapter.ORDERED else "-").join(map(str, c))


def render(df, info, real, prm, budget, past=None):
    past = past or {}
    hist = past.get("買い方別の回収率", {})
    r = RaceEV(df, prm, real)
    L = ["【ARIMA-2026 馬券戦略分析】", "", f"レース名：{info['venue']}{info['race_no']}R {info['race_name']} {info['course']}", f"開催日：{info['date']}", f"予算：{budget:,}円",
         f"オッズ：{info['odds_time'] or '記録なし'}", ""]
    if not r.ok:
        return "\n".join(L + ["単勝オッズが欠けているため、期待値は計算できません(補完はしません)。"])
    ro = st.roles(r, prm.get("axis_g", 1))
    role = {u: k for k, v in ro.items() for u in v}
    L += ["| 馬番 | 馬名 | 1着率 | 3着内率 | 市場補正後の1着率 | 単勝オッズ | 単勝の期待回収率(補正後) | 役割 |", "|---:|---|---:|---:|---:|---:|---:|---|"]
    for i in np.argsort(-r.raw.win):
        u = r.um[i]
        q = r.quote("tan", (u,))
        L.append(f"| {u} | {df['horse_name'].iloc[i]} | {pct(df['win_probability'].iloc[i])} | {pct(df['top3_probability'].iloc[i])} | {pct(r.cor.win[i])} | {q['odds']:.1f} | {pct(q['ev_cor'], 0)} | {role[u]} |")
    res = {}
    for nm in st.NAMES:
        b = st.build(r, ro, nm, budget)
        if b:
            res[nm] = (b, summary(r, [x[:3] for x in b]))
    L += ["", f"【戦略比較】(補正後の確率。「参考」は推定オッズを含む。実績は{past.get('期間', '-')}年の過去レース)", "", "| 買い方 | 分類 | 点数 | 投資額 | 的中確率 | 期待払戻 | 期待収益 | 期待回収率 | 補正なしの期待回収率 | 過去の実績回収率 | |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for nm, (b, s) in sorted(res.items(), key=lambda kv: -kv[1][1]["roi_cor"]):
        L.append(f"| {nm} | {st.GROUP[nm]} | {s['points']} | {s['invest']:,}円 | {pct(s['hit_cor'])} | {s['back_cor']:,.0f}円 | {s['profit_cor']:+,.0f}円 | {pct(s['roi_cor'], 0)} | {pct(s['roi_raw'], 0)} | {pct(hist.get(nm), 0)} | {'参考' if s['estimated'] else ''} |")
    nm = max(res, key=lambda k: res[k][1]["roi_cor"])
    b, s = res[nm]
    lab = [x[3] for x in b] if nm == "本線・押さえ・穴" else st.label_groups(r, b)
    L += ["", "【推奨戦略の分析】", "", f"- 期待回収率が最も高い買い方：{nm}（{st.GROUP[nm]}）", f"- 適した券種：{'・'.join(dict.fromkeys(JA[x[0]] for x in b))}"]
    L += [f"- {k}：{', '.join(map(str, v)) or 'なし'}" for k, v in ro.items() if k != "消し候補"]
    L += [f"- 購入点数：{s['points']}点 / 期待回収率：{pct(s['roi_cor'], 0)}", f"- 想定リスク：外れる確率 {pct(1 - s['hit_cor'])}。外れると{s['invest']:,}円を失う", "",
          "| 買い目 | 区分 | 金額 | 的中確率 | オッズ | 的中時の払戻 | 期待回収率 | オッズの種類 |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for x, l in sorted(zip(b, lab), key=lambda v: (list(stake.SHARE).index(v[1]), -r.quote(v[0][0], v[0][1])["ev_cor"])):
        q = r.quote(x[0], x[1])
        L.append(f"| {name(x[0], x[1])} | {l} | {x[2]:,}円 | {pct(q['prob_cor'], 2)} | {q['odds']:.1f} | {x[2] * q['odds']:,.0f}円 | {pct(q['ev_cor'], 0)} | {q['source']}{'(参考値)' if q['source'] == '推定' else ''} |")
    allb = {(x[0], x[1]) for v, _ in res.values() for x in v}
    plus = sorted((k for k in allb if r.quote(*k)["ev_cor"] > 1), key=lambda k: -r.quote(*k)["ev_cor"])
    L += ["", "【購入の判断】", ""]
    txt = lambda ks: "、".join(f"{name(*k)}({pct(r.quote(*k)['ev_cor'], 0)})" for k in ks[:8])
    sure, guess = [k for k in plus if r.quote(*k)["source"] != "推定"], [k for k in plus if r.quote(*k)["source"] == "推定"]
    L += [f"実オッズで期待回収率が100%を超えた買い目：{txt(sure)}" if sure else "見送り：実オッズで期待回収率が100%を超える買い目がありません。"]
    if guess:
        L += [f"推定オッズでは100%を超えた買い目(参考値。購入の根拠にしない)：{txt(guess)}"]
    e = past.get("補正EVが1を超えた買い目")
    if plus and e:
        L += [f"注意：過去のレースで推定の期待回収率が100%を超えた買い目は、予想{pct(e['予想'], 0)}に対して実際は{pct(e['実際'], 0)}でした。"]
    return "\n".join(L + ["", "※ 確率と期待値は推定で、利益を保証するものではありません。"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("race_id", nargs="?")
    ap.add_argument("--budget", type=int, default=3600)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.race_id:
        m = json.loads((adapter.ROOT / "ledger" / "marks.json").read_text(encoding="utf-8"))
        for k, v in sorted(m.items(), key=lambda kv: (kv[1]["date"], kv[0]))[-40:]:
            print(k, v["date"], v["venue"], f"{int(v['race_no'])}R", v["race_name"])
        return
    f = PARAMS.with_name("backtest_summary.json")
    txt = render(*adapter.load_live(a.race_id), json.loads(PARAMS.read_text(encoding="utf-8")), a.budget, json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
    adapter.OUT.mkdir(exist_ok=True)
    (adapter.OUT / f"report_{a.race_id}.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
