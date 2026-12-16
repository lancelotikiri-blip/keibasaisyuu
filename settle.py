# -*- coding: utf-8 -*-
"""レース結果の確定と台帳の更新

  python settle.py --race "https://race.netkeiba.com/race/result.html?race_id=202609050811"
  python settle.py --race 202609050811 --result-csv res.csv --payout-csv pay.csv --no-fetch   # 手入力
  python settle.py --summary                                                                   # 累計だけ表示

やること: 払戻を取得 → 購入した買い目を精算(投資/回収/損益) → 確定した出走表と結果を ledger/new_ml_rows.csv に追加
          (次回以降の train_model.py / predict_future.py が、このレースを既知データとして使う)
"""
import argparse
import logging
import sys
import time

import numpy as np
import pandas as pd

import config
import ledger
import netkeiba

log = logging.getLogger("keiba")


def settle_bets(bets, pay):
    """pay: DataFrame(bet_type, combo, payout)。払戻は100円あたり。購入額が100円単位なので stake/100 倍"""
    table = {(r.bet_type, str(r.combo)): r.payout for r in pay.itertuples()}
    out = bets.copy()
    out["payout"] = [table.get((r.bet_type, str(r.combo)), 0) * float(r.stake) / 100.0 for r in out.itertuples()]
    out["profit"] = out["payout"] - out["stake"].astype(float)
    out["status"] = "settled"
    return out


def final_odds(ent, res):
    """出走表(予想した時点のオッズ)の odds・popularity を、結果ページの確定オッズに置き換える(1レース分)。
    取消・除外(着順もオッズも無い)は空にする。結果にオッズが無いとき(手入力など)は変えない"""
    if "odds" not in res or "odds" not in ent:
        return ent
    fin = pd.to_numeric(res.set_index("um")["odds"], errors="coerce")
    if not fin.gt(0).any():
        return ent
    rank = pd.to_numeric(res.set_index("um")["finish_rank"], errors="coerce")
    um = pd.to_numeric(ent["um"], errors="coerce")
    new, ran = um.map(fin), um.map(rank).notna()
    out = ent.copy()
    out["odds"] = new.where(new.gt(0) | ~ran, pd.to_numeric(ent["odds"], errors="coerce"))
    out["popularity"] = out["odds"].rank(method="min")        # 過去データ・予想と同じ決め方
    return out


def fix_odds(since, sleep=1.0):
    """台帳(new_ml_rows)の since 以降のレースのうち、1着馬のオッズが単勝の払戻と合わないものを、結果ページの確定オッズに直す"""
    nr = ledger.read("new_ml_rows.csv", low_memory=False)
    p = ledger.read("payouts_new.csv")
    p = p[p["bet_type"] == "tan"]
    pay = {(r.race_id, int(r.combo)): float(r.payout) / 100 for r in p.itertuples()}
    rid = nr["race_id"].astype(str)

    def bad(ids):
        w = nr[rid.isin(ids) & (nr["finish_rank"] == 1)]
        return [r.race_id for r in w.itertuples() if abs(pay.get((r.race_id, int(r.um)), r.odds) - r.odds) > 0.051]
    ids = sorted(set(bad(set(rid[nr["date"].astype(str) >= since]))))
    log.info("確定オッズになっていないレース: %d", len(ids))
    fail = []
    for i, r in enumerate(ids):
        try:
            res = pd.DataFrame(netkeiba.fetch_result(r)[0])
            m = rid == r
            nr.loc[m, ["odds", "popularity"]] = final_odds(nr[m], res)[["odds", "popularity"]]
        except Exception as e:
            log.warning("取得に失敗 %s: %s", r, e)
            fail.append(r)
        time.sleep(sleep)
    if ids:
        ledger.write(nr, "new_ml_rows.csv")
    log.info("直したレース: %d / 取得に失敗: %s / まだ払戻と合わない: %s", len(ids) - len(fail), fail, sorted(set(bad(set(ids)))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--race")
    ap.add_argument("--result-csv", help="手入力の結果: um,finish_rank,time_sec")
    ap.add_argument("--payout-csv", help="手入力の払戻: bet_type,combo,payout (100円あたり。例: tan,5,420 / umaren,3-5,1560)")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--fix-odds", metavar="YYYY-MM-DD", help="この日以降の台帳のうち、確定オッズでないレースを取り直す")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    if a.fix_odds:
        fix_odds(a.fix_odds)
        return
    if a.summary or not a.race:
        print(ledger.summary_text())
        return
    rid = netkeiba.race_id_from(a.race)
    res, pay = [], []
    if not a.no_fetch:
        try:
            res, pay = netkeiba.fetch_result(rid)
        except Exception as e:
            log.warning("結果を取得できませんでした: %s → CSVで手入力してください", e)
    res = pd.DataFrame(pd.read_csv(a.result_csv) if a.result_csv else res)
    pay = pd.DataFrame(pd.read_csv(a.payout_csv, dtype={"combo": str}) if a.payout_csv else pay)
    if res.empty or pay.empty:
        sys.exit("結果または払戻が取得できていません(--result-csv / --payout-csv で手入力できます)")
    if "race_id" not in pay:
        pay["race_id"] = rid
    pay["combo"] = pay["combo"].astype(str)

    bets = ledger.read_bets()
    mine = (bets["race_id"].astype(str) == rid) & (bets["status"] == "pending")
    if mine.any():
        done = settle_bets(bets[mine], pay)
        bets.loc[mine, ["payout", "profit", "status"]] = done[["payout", "profit", "status"]].values
        ledger.write(bets, "bets.csv")
        done_buy = done[done["track"].fillna("buy") == "buy"] if "track" in done else done
        inv, ret = done_buy["stake"].astype(float).sum(), done_buy["payout"].sum()
        print(f"\n■ {rid} の精算\n" + done[["track", "bet_type", "combo", "stake", "odds", "payout", "profit"]].to_string(index=False))
        if inv:
            print(f"(購入分) 投資 {inv:,.0f}円  回収 {ret:,.0f}円  損益 {ret - inv:+,.0f}円  回収率 {ret / inv * 100:.1f}%")
        ledger.append(pd.DataFrame([{"race_id": rid, "invest": inv, "return": ret, "profit": ret - inv}]), "race_log.csv")
    else:
        print(f"{rid} に未精算の購入はありません(見送り、または記録済み)。結果データだけ更新します。")

    # 払戻と確定データを、次回以降の既知データとして保存
    old = ledger.read("payouts_new.csv", ["race_id", "bet_type", "combo", "payout"])
    old = old[old["race_id"].astype(str) != rid] if len(old) else old
    ledger.write(pd.concat([old, pay[["race_id", "bet_type", "combo", "payout"]]], ignore_index=True), "payouts_new.csv")

    pe = ledger.read("pending_entries.csv", low_memory=False)
    if len(pe) and (pe["race_id"].astype(str) == rid).any():
        ent = pe[pe["race_id"].astype(str) == rid].copy()
        ent = ent.drop(columns=[c for c in ("finish_rank", "time_sec") if c in ent])
        ent = ent.merge(res[["um", "finish_rank", "time_sec"]], on="um", how="left")
        ent = final_odds(ent, res)
        ent["time_diff_win"] = ent["time_sec"] - ent["time_sec"].min()
        ent["is_win"], ent["is_top3"] = (ent["finish_rank"] == 1).astype(int), (ent["finish_rank"] <= 3).astype(int)
        nr = ledger.read("new_ml_rows.csv", low_memory=False)
        nr = nr[nr["race_id"].astype(str) != rid] if len(nr) else nr
        ledger.write(pd.concat([nr, ent], ignore_index=True), "new_ml_rows.csv")
        ledger.write(pe[pe["race_id"].astype(str) != rid], "pending_entries.csv")
        print(f"確定データを台帳に追加: {len(ent)}頭 → 次回から既知データとして使われます")
    else:
        print("このレースの出走表(pending_entries)が台帳に無いため、既知データへの追加はスキップしました。")

    # 予想と結果の突き合わせ
    pr = ledger.read("predictions.csv")
    pr = pr[pr["race_id"].astype(str) == rid]
    # オッズの変動の学習: 締切前の最後のオッズと、確定オッズ(払戻)のズレを記録
    try:
        import odds_track
        if len(pr):
            n = odds_track.update_calib(rid, str(pr["date"].iloc[0])[:10], pr["post_time"].iloc[0], pay)
            if n:
                print(f"オッズ変動の学習データを {n}件 追加")
    except Exception as e:
        print("オッズ変動の学習データは追加できませんでした:", e)
    if len(pr):
        m = pr.merge(res[["um", "finish_rank"]], on="um")
        top = m.sort_values("pred_rank").head(3)
        print("予想上位3頭の実着順:", ", ".join(f"{r.name}({int(r.finish_rank) if pd.notna(r.finish_rank) else '-'}着)" for r in top.itertuples()))
    bal, prof = ledger.bankroll()
    hist = ledger.read("bankroll.csv")
    ledger.write(pd.concat([hist, pd.DataFrame([{"race_id": rid, "bankroll": bal, "cum_profit": prof}])], ignore_index=True), "bankroll.csv")
    print("\n【累計】\n" + ledger.summary_text())
    print(f"資金: {bal:,.0f}円")
    (ledger.path("summary.txt")).write_text(ledger.summary_text(), encoding="utf-8")


if __name__ == "__main__":
    main()
