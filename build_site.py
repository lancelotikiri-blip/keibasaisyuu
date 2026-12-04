# -*- coding: utf-8 -*-
"""台帳(ledger/)から、成績・予想・買い目を見られるホームページ(docs/index.html)を作る"""
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config
import ledger

log = logging.getLogger("keiba")
JST = timezone(timedelta(hours=9))
BT = {"tan": "単勝", "fuku": "複勝", "umaren": "馬連", "wide": "ワイド", "sanrenpuku": "三連複"}


def _f(x, nd=None):
    if pd.isna(x):
        return None
    return round(float(x), nd) if nd is not None else float(x)


def perf(st):
    inv, ret = st["stake"].sum(), st["payout"].sum()
    kpi = {"invest": _f(inv), "ret": _f(ret), "profit": _f(ret - inv), "roi": _f(ret / inv * 100, 1) if inv else None,
           "hit": _f((st["payout"] > 0).mean() * 100, 1) if len(st) else None,
           "races": int(st["race_id"].nunique()), "bets": int(len(st)),
           "bankroll": _f(config.INITIAL_BANKROLL + (ret - inv)), "initial": config.INITIAL_BANKROLL}
    curve = []
    if len(st):
        d = st.groupby("date").agg(invest=("stake", "sum"), ret=("payout", "sum")).sort_index()
        d["profit"] = d["ret"] - d["invest"]
        d["cum"] = d["profit"].cumsum()
        curve = [{"date": k, "profit": _f(r.profit), "cum": _f(r.cum), "bankroll": _f(config.INITIAL_BANKROLL + r.cum)}
                 for k, r in d.iterrows()]
    by_type = []
    for bt, g in st.groupby("bet_type"):
        by_type.append({"type": BT.get(bt, bt), "n": int(len(g)), "invest": _f(g["stake"].sum()), "ret": _f(g["payout"].sum()),
                        "roi": _f(g["payout"].sum() / g["stake"].sum() * 100, 1), "hit": _f((g["payout"] > 0).mean() * 100, 1)})
    by_day, by_month = [], []
    if len(st):
        for key, out in (("date", by_day), ("month", by_month)):
            g = st.assign(month=st["date"].astype(str).str[:7]).groupby(key).agg(
                races=("race_id", "nunique"), n=("stake", "size"), invest=("stake", "sum"), ret=("payout", "sum")).sort_index(ascending=False)
            for k, r in g.iterrows():
                out.append({"key": k, "races": int(r.races), "n": int(r.n), "invest": _f(r.invest), "ret": _f(r.ret),
                            "profit": _f(r.ret - r.invest), "roi": _f(r.ret / r.invest * 100, 1)})
    return {"kpi": kpi, "curve": curve, "by_type": by_type, "by_day": by_day, "by_month": by_month}


def collect():
    bets = ledger.read_bets()
    for c in ("stake", "payout", "profit", "odds", "prob", "ev"):
        if c in bets:
            bets[c] = pd.to_numeric(bets[c], errors="coerce")
    stall = bets[bets["status"] == "settled"].copy()
    pend = bets[(bets["status"] == "pending") & (bets["track"] == "buy")].copy()
    pend_all = bets[(bets["status"] == "pending") & (bets["track"] == "all")].copy()
    perfs = {"buy": perf(stall[stall["track"] == "buy"]), "all": perf(stall[stall["track"] == "all"])}
    # 買うレースは「すべての予想」用の行が購入と同じ買い目なので、履歴では重複させない
    bought = set(bets.loc[bets["track"] == "buy", "race_id"].astype(str))
    bets = bets[~((bets["track"] == "all") & bets["race_id"].astype(str).isin(bought))]
    allb = bets.sort_values(["date", "race_id"], ascending=[False, True])
    history = []
    for r in allb.itertuples():
        reason = getattr(r, "reason", None)
        history.append({"date": r.date, "race_id": str(r.race_id), "race": r.race_name, "track": r.track, "type": BT.get(r.bet_type, r.bet_type), "combo": str(r.combo),
                        "stake": _f(r.stake), "odds": _f(r.odds, 1), "prob": _f(r.prob * 100, 2) if pd.notna(r.prob) else None, "ev": _f(r.ev, 2),
                        "status": r.status, "payout": _f(r.payout), "profit": _f(r.profit),
                        "reason": reason if isinstance(reason, str) else ""})
    # 予想(結果待ちのレース)
    pr = ledger.read("predictions.csv")
    pe = ledger.read("pending_entries.csv", usecols=["race_id"]) if (config.LEDGER_DIR / "pending_entries.csv").exists() else pd.DataFrame(columns=["race_id"])
    waiting = set(pe["race_id"].astype(str)) if len(pe) else set()
    upcoming = []
    if len(pr):
        pr["race_id"] = pr["race_id"].astype(str)
        pr = pr[pr["race_id"].isin(waiting)]
        for rid, g in pr.groupby("race_id"):
            g = g.sort_values("pred_rank")
            h = g.iloc[0]
            bl = pend[pend["race_id"].astype(str) == rid]
            al = pend_all[pend_all["race_id"].astype(str) == rid]
            upcoming.append({
                "race_id": rid, "date": h.get("date"), "venue": h.get("venue"), "race_no": _f(h.get("race_no")),
                "race_name": h.get("race_name") if pd.notna(h.get("race_name")) else "", "post_time": h.get("post_time") if pd.notna(h.get("post_time")) else "",
                "course": h.get("course") if pd.notna(h.get("course")) else "",
                "horses": [{"um": int(r.um), "name": r.name, "jockey": r.jockey if pd.notna(r.jockey) else "", "odds": _f(r.odds, 1),
                            "p_win": _f(r.p_win * 100, 1), "p_top3": _f(r.p_top3 * 100, 1), "rank": int(r.pred_rank)} for r in g.head(6).itertuples()],
                "bets": [{"type": BT.get(r.bet_type, r.bet_type), "combo": r.combo, "stake": _f(r.stake), "odds": _f(r.odds, 1),
                          "prob": _f(r.prob * 100, 2), "ev": _f(r.ev, 2),
                          "reason": r.reason if isinstance(getattr(r, "reason", None), str) else ""} for r in bl.head(1).itertuples()],
                "base": [{"type": BT.get(r.bet_type, r.bet_type), "combo": r.combo, "stake": _f(r.stake), "odds": _f(r.odds, 1)} for r in al.head(1).itertuples()]})
        upcoming.sort(key=lambda r: (str(r["date"]), str(r["venue"]), r["race_no"] or 0))
    # モデル
    model = None
    cp = config.OUTPUT_DIR / "comparison.csv"
    if cp.exists():
        c = pd.read_csv(cp, index_col=0)
        info = (config.OUTPUT_DIR / "RUN_INFO.txt").read_text(encoding="utf-8") if (config.OUTPUT_DIR / "RUN_INFO.txt").exists() else ""
        cols = [x for x in ("score", "win", "place", "umaren", "wide", "sanrenpuku", "rmse", "roi_win", "roi_place") if x in c.columns]
        model = {"best": c.index[0], "standin": "代用" in info or "standin" in info, "info": info.splitlines()[0] if info else "",
                 "rows": [{"model": i, **{k: _f(v, 3) for k, v in r[cols].items()}} for i, r in c.head(8).iterrows()]}
    # 取り込み済みデータ
    nr = config.LEDGER_DIR / "new_ml_rows.csv"
    data_info = None
    if nr.exists():
        d = pd.read_csv(nr, usecols=["race_id", "date"])
        data_info = {"races": int(d["race_id"].nunique()), "last": str(d["date"].max())}
    plan = [u for u in upcoming if u["bets"]]
    plan_sum = {"races": len(plan), "stake": _f(sum(u["bets"][0]["stake"] or 0 for u in plan)), "skipped": len(upcoming) - len(plan), "total": len(upcoming)}
    return {"updated": datetime.now(JST).strftime("%Y-%m-%d %H:%M JST"), "perf": perfs, "plan_sum": plan_sum,
            "history": history, "upcoming": upcoming,
            "repo": os.environ.get("GITHUB_REPOSITORY") or config.REPO, "model": model, "data": data_info, "pending_bets": int(len(pend))}


PAGE = r'''<title>競馬AI 成績ボード</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root{--bg:#f6f7f4;--fg:#1b2420;--muted:#5d6a63;--line:#d6dcd6;--panel:#ecefe9;--accent:#1f6b45;--accent-soft:#dcebe2;--pos:#1f6b45;--neg:#b23a2e;--warn:#9a5b12;--warn-soft:#f4e8d4;
--head:"Zen Kaku Gothic New","Noto Sans JP","Hiragino Sans",system-ui,sans-serif;--body:"Noto Sans JP","Hiragino Sans","Yu Gothic",system-ui,sans-serif;--mono:ui-monospace,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141a17;--fg:#e5ebe6;--muted:#9aa8a0;--line:#2c3832;--panel:#1b2420;--accent:#5fc08b;--accent-soft:#1f3328;--pos:#5fc08b;--neg:#ef8a7d;--warn:#e0a458;--warn-soft:#352a17;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#141a17;--fg:#e5ebe6;--muted:#9aa8a0;--line:#2c3832;--panel:#1b2420;--accent:#5fc08b;--accent-soft:#1f3328;--pos:#5fc08b;--neg:#ef8a7d;--warn:#e0a458;--warn-soft:#352a17;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--body);font-size:15px;line-height:1.7;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1000px;margin:0 auto}
h1{font-family:var(--head);font-size:clamp(24px,5vw,34px);margin:0 0 4px;line-height:1.3}
.sub{color:var(--muted);margin:0 0 24px;font-size:13px}
h2{font-family:var(--head);font-size:17px;margin:0 0 12px}
section{padding-block:24px;border-top:1px solid var(--line)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px 24px}
.kpi small{display:block;color:var(--muted);font-size:12px}
.kpi b{font-family:var(--head);font-size:24px;font-variant-numeric:tabular-nums}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.fig{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px;overflow-x:auto}
svg text{fill:var(--muted);font-size:11px;font-family:var(--body)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:520px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-size:12px;font-weight:600}
td.r,th.r{text-align:right}
.race{border:1px solid var(--line);border-radius:6px;padding:12px 14px;margin-bottom:14px;background:var(--panel)}
.race h3{margin:0 0 2px;font-size:15px;font-family:var(--head)}
.race .meta{color:var(--muted);font-size:12px;margin-bottom:8px}
.cols{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:8px 20px}
.cols>div{min-width:0;overflow-x:auto}
.cols table{min-width:0}
@media (max-width:720px){.cols{grid-template-columns:minmax(0,1fr)}}
.tag{display:inline-block;background:var(--accent-soft);color:var(--accent);border-radius:3px;padding:0 6px;font-size:12px}
.note{background:var(--warn-soft);border-left:3px solid var(--warn);padding:9px 13px;font-size:13px;margin-bottom:14px}
.empty{color:var(--muted);padding:10px 0}
.bar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:-8px 0 20px}
.btn{display:inline-block;background:var(--accent);color:#fff;text-decoration:none;border-radius:4px;padding:6px 14px;font-size:13px}
:root[data-theme="dark"] .btn,:root:not([data-theme="light"]) .btn{color:#0e1512}
.filters{display:flex;flex-wrap:wrap;gap:8px 12px;margin-bottom:10px;align-items:center}
select,input,button.pg{font:inherit;font-size:13px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:4px 8px}
button.pg{cursor:pointer}details{margin:2px 0}summary{cursor:pointer;color:var(--accent);font-size:12px}
.why{font-size:12.5px;color:var(--muted);line-height:1.7;margin:4px 0 6px;max-width:78ch;white-space:pre-line}
td.w{min-width:200px}
</style>
<div class="wrap">
<h1>競馬AI 成績ボード</h1>
<p class="sub" id="upd"></p>
<div class="bar"><a class="btn" id="runbtn" target="_blank" rel="noopener">今すぐ更新(GitHubで実行)</a><span class="sub" style="margin:0">自動更新: 毎日20:00(日本時間)。手動更新は、ボタンの先で「Run workflow」を押します(GitHubにログインした本人のみ)。</span></div>
<div class="note">買い目はモデルの推定にもとづく記録用の提案です。利益を保証するものではありません。実績が少ないうちの回収率は、ぶれが大きい参考値です。</div>
<section id="plan"><h2>次に買うレース(購入プラン)</h2><div id="plansum"></div><div class="scroll" id="plantbl"></div></section>
<section><h2>収益の比較:買ったレースだけ と すべての予想</h2><div class="scroll" id="cmp"></div>
<p class="sub" style="margin:8px 0 0">買ったレースだけ=上の購入プランで実際に買う(提案した)1レース1点の買い目の収益。すべての予想=予想した全レースについて、各レース1点の買い目の購入金額と払い戻しで計算した収益。買うレースは購入と同じ金額、見送りのレースは期待値が最も高かった1点を100円で記録します。</p></section>
<section><h2>成績の詳細</h2><div class="filters"><label>表示 <select id="trk"><option value="buy">買ったレースだけ</option><option value="all">すべての予想(全レースの1点)</option></select></label></div>
<div class="kpis" id="kpis"></div>
<div class="fig" style="margin-top:16px"><div id="curve"></div></div>
<h3 style="font-size:14px;margin:18px 0 6px">券種別の回収率</h3><div class="scroll" id="bytype"></div></section>
<section><h2>明日以降の全レースの予想</h2><div id="upcoming"></div></section>
<section><h2>日別・月別の成績</h2><div class="scroll" id="bydm"></div></section>
<section><h2>これまでの買い目と回収(すべて)</h2><div class="filters" id="filters"></div><div class="scroll" id="hist"></div><div class="filters" id="pager" style="margin-top:10px"></div></section>
<section><h2>モデルの成績</h2><div id="model"></div></section>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const yen=v=>v==null?'-':Math.round(v).toLocaleString('ja-JP')+'円';
const sgn=v=>v==null?'-':(v>0?'+':'')+Math.round(v).toLocaleString('ja-JP')+'円';
const cls=v=>v==null?'':(v>=0?'pos':'neg');
const el=(id)=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
el('runbtn').href='https://github.com/'+D.repo+'/actions/workflows/daily.yml';
el('upd').textContent='最終更新 '+D.updated+(D.data?'  /  取り込み済みの新規データ '+D.data.races+'レース(〜'+D.data.last+')':'');
// 購入プラン
(function(){const P=D.upcoming.filter(r=>r.bets.length),S=D.plan_sum;
 el('plansum').innerHTML=`<div class="kpis" style="margin-bottom:14px"><div class="kpi"><small>買うレース</small><b>${S.races}レース</b></div><div class="kpi"><small>合計の購入金額</small><b>${yen(S.stake)}</b></div><div class="kpi"><small>見送り</small><b>${S.skipped}レース</b></div><div class="kpi"><small>予想したレース</small><b>${S.total}レース</b></div></div>`;
 el('plantbl').innerHTML=P.length?'<table><thead><tr><th>レース</th><th>馬券</th><th class="r">金額</th><th class="r">オッズ</th><th class="r">期待値</th><th class="w">理由</th></tr></thead><tbody>'+P.map((r,i)=>{const b=r.bets[0];const same=P.filter(q=>q.date==r.date);const hd=(i==0||P[i-1].date!=r.date)?`<tr><td colspan="6" style="background:var(--accent-soft);font-weight:600">${esc(r.date)}  買うレース ${same.length}/5 ・ 合計 ${yen(same.reduce((a,q)=>a+q.bets[0].stake,0))}(1日上限10,000円)</td></tr>`:'';return hd+`<tr><td>${esc(r.date)}<br>${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''} ${esc(r.race_name)}<br><span style="color:var(--muted);font-size:12px">${esc(r.post_time)}発走</span></td><td><b>${b.type}</b> ${esc(b.combo)}</td><td class="r"><b>${yen(b.stake)}</b></td><td class="r">${b.odds}</td><td class="r">${b.ev}</td><td class="w"><details open><summary>理由</summary><div class="why">${esc(b.reason||'(理由の記録なし)')}</div></details></td></tr>`}).join('')+'</tbody></table>':'<div class="empty">いま買う条件を満たすレースはありません(期待値が高いレースがない、または予想の前です)。</div>';})();
// 2つの収益の比較
(function(){const row=(n,p)=>`<tr><td>${n}</td><td class="r">${p.kpi.races}</td><td class="r">${p.kpi.bets}</td><td class="r">${yen(p.kpi.invest)}</td><td class="r">${yen(p.kpi.ret)}</td><td class="r ${cls(p.kpi.profit)}">${sgn(p.kpi.profit)}</td><td class="r ${p.kpi.roi==null?'':(p.kpi.roi>=100?'pos':'neg')}">${p.kpi.roi==null?'-':p.kpi.roi+'%'}</td><td class="r">${p.kpi.hit==null?'-':p.kpi.hit+'%'}</td></tr>`;
 el('cmp').innerHTML='<table><thead><tr><th>収益の種類</th><th class="r">レース</th><th class="r">点数</th><th class="r">投資</th><th class="r">回収</th><th class="r">損益</th><th class="r">回収率</th><th class="r">的中率</th></tr></thead><tbody>'+row('買ったレースだけ',D.perf.buy)+row('すべての予想(全レースの1点)',D.perf.all)+'</tbody></table>';})();
function showPerf(){const T=el('trk').value,P=D.perf[T],k=P.kpi;
el('kpis').innerHTML=[['資金',yen(k.bankroll),''],['損益',sgn(k.profit),cls(k.profit)],['回収率',k.roi==null?'-':k.roi+'%',k.roi==null?'':(k.roi>=100?'pos':'neg')],
['投資額',yen(k.invest),''],['回収額',yen(k.ret),''],['的中率',k.hit==null?'-':k.hit+'%',''],['レース数',k.races+'レース / '+k.bets+'点','']]
.map(([a,b,c])=>`<div class="kpi"><small>${a}</small><b class="${c}">${b}</b></div>`).join('');
(function(){const c=P.curve;const box=el('curve');
 if(!c.length){box.innerHTML='<div class="empty">まだ精算済みのレースがありません。結果が出ると、ここに資金の推移が出ます。</div>';return;}
 const W=900,H=240,L=64,R=14,T0=14,B=30;const pts=[{date:'開始',bankroll:k.initial}].concat(c);
 const ys=pts.map(p=>p.bankroll);let lo=Math.min(...ys,k.initial),hi=Math.max(...ys,k.initial);if(hi==lo){hi+=1000;lo-=1000}const pad=(hi-lo)*.1;lo-=pad;hi+=pad;
 const X=i=>L+(W-L-R)*(pts.length==1?0:i/(pts.length-1)),Y=v=>T0+(H-T0-B)*(1-(v-lo)/(hi-lo));
 let d='M'+X(0)+','+Y(pts[0].bankroll);for(let i=1;i<pts.length;i++){d+=' H'+X(i)+' V'+Y(pts[i].bankroll)}
 let g='';for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${Math.round(v/1000)}千円</text>`}
 const step=Math.max(1,Math.ceil(pts.length/6));let xl='';pts.forEach((p,i)=>{if(i%step==0||i==pts.length-1)xl+=`<text x="${X(i)}" y="${H-8}" text-anchor="middle">${esc(p.date.slice(5))}</text>`});
 box.innerHTML=`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="資金の推移">${g}<line x1="${L}" x2="${W-R}" y1="${Y(k.initial)}" y2="${Y(k.initial)}" stroke="var(--muted)" stroke-dasharray="4 3"/><path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2"/><circle cx="${X(pts.length-1)}" cy="${Y(pts[pts.length-1].bankroll)}" r="4" fill="var(--accent)"/>${xl}</svg>`;})();
el('bytype').innerHTML=P.by_type.length?'<table><thead><tr><th>券種</th><th class="r">点数</th><th class="r">投資</th><th class="r">回収</th><th class="r">回収率</th><th class="r">的中率</th></tr></thead><tbody>'+P.by_type.map(r=>`<tr><td>${r.type}</td><td class="r">${r.n}</td><td class="r">${yen(r.invest)}</td><td class="r">${yen(r.ret)}</td><td class="r ${r.roi>=100?'pos':'neg'}">${r.roi}%</td><td class="r">${r.hit}%</td></tr>`).join('')+'</tbody></table>':'<div class="empty">精算済みの購入がありません。</div>';
dayMonth(P);}
el('trk').onchange=showPerf;
el('upcoming').innerHTML=D.upcoming.length?D.upcoming.map(r=>{
 const hs='<table><thead><tr><th>予想</th><th>馬</th><th class="r">勝率</th><th class="r">3着内</th><th class="r">オッズ</th></tr></thead><tbody>'+r.horses.map(h=>`<tr><td>${h.rank}</td><td>${h.um} ${esc(h.name)}<br><span style="color:var(--muted);font-size:12px">${esc(h.jockey)}</span></td><td class="r">${h.p_win}%</td><td class="r">${h.p_top3}%</td><td class="r">${h.odds==null?'-':h.odds}</td></tr>`).join('')+'</tbody></table>';
 const bs=r.bets.length?'<table><thead><tr><th>券種</th><th>組</th><th class="r">金額</th><th class="r">オッズ</th><th class="r">期待値</th></tr></thead><tbody>'+r.bets.map(b=>`<tr><td>${b.type}</td><td>${esc(b.combo)}<details><summary>理由</summary><div class="why">${esc(b.reason||'(理由の記録なし)')}</div></details></td><td class="r">${yen(b.stake)}</td><td class="r">${b.odds}</td><td class="r">${b.ev}</td></tr>`).join('')+'</tbody></table>':'<div class="empty"><span class="tag">見送り</span> 期待値が基準に届く買い目はありません。</div>';
 const bb=!r.bets.length&&r.base&&r.base.length?`<div class="sub" style="margin:6px 0 0">見送り(記録用の1点): ${r.base[0].type} ${esc(r.base[0].combo)} ${yen(r.base[0].stake)}(オッズ${r.base[0].odds})</div>`:'';
 return `<div class="race"><h3>${esc(r.date)} ${esc(r.venue)}${r.race_no?Math.round(r.race_no)+'R':''} ${esc(r.race_name)}</h3><div class="meta">${esc(r.course)} ${esc(r.post_time)}発走</div><div class="cols"><div>${hs}</div><div>${bs}${bb}</div></div></div>`}).join(''):'<div class="empty">予想済みで結果待ちのレースはありません。次の開催の前日に自動で予想が出ます。</div>';
el('runbtn').href='https://github.com/'+D.repo+'/actions/workflows/daily.yml';
function dayMonth(P){const dm=(rows,lab)=>rows.length?`<table><thead><tr><th>${lab}</th><th class="r">レース</th><th class="r">点数</th><th class="r">投資</th><th class="r">回収</th><th class="r">損益</th><th class="r">回収率</th></tr></thead><tbody>`+rows.map(r=>`<tr><td>${esc(r.key)}</td><td class="r">${r.races}</td><td class="r">${r.n}</td><td class="r">${yen(r.invest)}</td><td class="r">${yen(r.ret)}</td><td class="r ${cls(r.profit)}">${sgn(r.profit)}</td><td class="r ${r.roi>=100?'pos':'neg'}">${r.roi}%</td></tr>`).join('')+'</tbody></table>':'<div class="empty">精算済みの購入がありません。</div>';
 el('bydm').innerHTML='<h3 style="font-size:14px;margin:0 0 6px">月別</h3>'+dm(P.by_month,'月')+'<h3 style="font-size:14px;margin:16px 0 6px">日別</h3>'+dm(P.by_day.slice(0,60),'日付');}
(function(){const H=D.history,PS=40;let page=0;
 const months=[...new Set(H.map(h=>String(h.date).slice(0,7)))],types=[...new Set(H.map(h=>h.type))];
 el('filters').innerHTML=`<label>月 <select id="fm"><option value="">すべて</option>${months.map(m=>`<option>${m}</option>`).join('')}</select></label><label>券種 <select id="ft"><option value="">すべて</option>${types.map(m=>`<option>${m}</option>`).join('')}</select></label><label>種類 <select id="fk"><option value="">すべて</option><option value="buy">買った</option><option value="all">見送り分の記録</option></select></label><label>結果 <select id="fs"><option value="">すべて</option><option value="hit">的中</option><option value="miss">外れ</option><option value="pending">結果待ち</option></select></label><label>検索 <input id="fq" placeholder="レース名・馬番"></label><span class="sub" style="margin:0" id="fc"></span>`;
 function rows(){const m=el('fm').value,t=el('ft').value,s=el('fs').value,q=el('fq').value.trim();
  return H.filter(h=>(!m||String(h.date).startsWith(m))&&(!t||h.type==t)&&(!el('fk').value||h.track==el('fk').value)&&(!q||(h.race+' '+h.combo).includes(q))&&(!s||(s=='pending'?h.status=='pending':s=='hit'?(h.status=='settled'&&h.payout>0):(h.status=='settled'&&!(h.payout>0)))))}
 function draw(){const R=rows(),n=Math.max(1,Math.ceil(R.length/PS));if(page>=n)page=n-1;const cur=R.slice(page*PS,(page+1)*PS);
  const inv=R.filter(h=>h.status=='settled').reduce((a,h)=>a+h.stake,0),ret=R.filter(h=>h.status=='settled').reduce((a,h)=>a+(h.payout||0),0);
  el('fc').textContent=R.length+'件 / 精算済みの合計: 投資 '+yen(inv)+' 回収 '+yen(ret)+(inv?' 回収率 '+(ret/inv*100).toFixed(1)+'%':'');
  el('hist').innerHTML=R.length?'<table><thead><tr><th>日付</th><th>レース</th><th>券種・組</th><th class="r">金額</th><th class="r">オッズ</th><th class="r">払戻</th><th class="r">損益</th><th class="w">理由</th></tr></thead><tbody>'+cur.map(h=>`<tr><td>${esc(h.date)}</td><td>${esc(h.race)}</td><td>${h.track=='all'?'<span class="tag">記録用</span> ':''}${h.type} ${esc(h.combo)}</td><td class="r">${yen(h.stake)}</td><td class="r">${h.odds==null?'-':h.odds}</td><td class="r">${h.status=='pending'?'結果待ち':yen(h.payout)}</td><td class="r ${cls(h.profit)}">${h.status=='pending'?'-':sgn(h.profit)}</td><td class="w"><details><summary>理由を見る</summary><div class="why">${esc(h.reason||'(理由の記録なし)')}</div></details></td></tr>`).join('')+'</tbody></table>':'<div class="empty">条件に合う買い目がありません。</div>';
  el('pager').innerHTML=`<button class="pg" id="pp" ${page==0?'disabled':''}>前へ</button><span>${page+1} / ${n}</span><button class="pg" id="pn" ${page>=n-1?'disabled':''}>次へ</button>`;
  el('pp').onclick=()=>{page--;draw()};el('pn').onclick=()=>{page++;draw()};}
 ['fm','ft','fs','fk'].forEach(i=>el(i).onchange=()=>{page=0;draw()});el('fq').oninput=()=>{page=0;draw()};draw();})();
showPerf();
(function(){const m=D.model;if(!m){el('model').innerHTML='<div class="empty">モデルの成績はまだありません。</div>';return}
 const cols=Object.keys(m.rows[0]).filter(x=>x!='model');const nm={score:'総合',win:'単勝',place:'複勝',umaren:'馬連',wide:'ワイド',sanrenpuku:'三連複',rmse:'RMSE',roi_win:'単勝回収%',roi_place:'複勝回収%'};
 const pc=new Set(['win','place','umaren','wide','sanrenpuku']);
 el('model').innerHTML=(m.standin?'<div class="note">この成績は、本物のXGBoost・LightGBM・CatBoostではなく代用モデルによる動作確認用です。</div>':'')+`<p style="margin:0 0 8px">総合スコア最良: <b>${esc(m.best)}</b>(的中率はテスト期間のレース単位)</p><div class="scroll"><table><thead><tr><th>モデル</th>${cols.map(c=>`<th class="r">${nm[c]||c}</th>`).join('')}</tr></thead><tbody>`+m.rows.map(r=>`<tr><td>${esc(r.model)}</td>${cols.map(c=>`<td class="r">${r[c]==null?'-':(pc.has(c)?(r[c]*100).toFixed(1)+'%':r[c])}</td>`).join('')}</tr>`).join('')+'</tbody></table></div>';})();
</script>
'''


def build(out_dir=None):
    out = out_dir or config.SITE_DIR
    out.mkdir(parents=True, exist_ok=True)
    data = collect()
    js = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    head, body = PAGE.split('<div class="wrap">', 1)
    html = ("<!doctype html><html lang=\"ja\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">"
            + head + "</head><body><div class=\"wrap\">" + body.replace("__DATA__", js) + "</body></html>")
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    log.info("ホームページを更新しました: %s", out / "index.html")
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build()
