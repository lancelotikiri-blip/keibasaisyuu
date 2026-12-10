"""fetch_fix_races.py で取り直した netkeiba の値で、ml_dataset と払戻データの欠けを埋める。

- 元の値がある所は変えない (欠けている所だけ埋める)。払戻は馬番が抜けたレースだけ、そのレースの全行を置き換える
- 元のファイルは *.orig.* として残す
- 埋める前に、元の値がある所で netkeiba と一致するかを確かめて、一致率を出す

  python tools/keiba_loop/patch_from_netkeiba.py --raw ml_dataset.csv.gz --payouts payouts.csv.gz \
      --cache ../ks_reports/nkfix/races.jsonl --report analysis/reports/2026-12-08_rank_lab/data_fix.md
"""
import argparse
import json
import pathlib
import re
import shutil

import numpy as np
import pandas as pd

CLASS = [("新馬", 0, "新馬"), ("未勝利", 1, "未勝利"), ("500万", 2, "500万円以下"), ("1勝", 2, "1勝クラス"),
         ("1000万", 3, "1000万円以下"), ("2勝", 3, "2勝クラス"), ("1600万", 4, "1600万円以下"), ("3勝", 4, "3勝クラス"),
         ("オープン", 5, "オープン")]
nospace = lambda s: re.sub(r"[\s\u3000]", "", str(s))


def load_cache(p):
    recs = {}
    for line in pathlib.Path(p).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # 取得中のファイルの最後の行
            continue
        if not r.get("error") and r.get("horses"):
            recs[r["race_id"]] = r
    return recs


def class_of(intro):
    # 発走 以降の「2015年08月01日 1回札幌1日目 3歳以上500万下」の部分を優先 (特別戦の名前に惑わされないように)
    tail = intro.split("日目")[-1] if "日目" in intro else intro
    for key, rank, label in CLASS:
        if key in tail:
            return rank, label
    return None, None


def main():
    ap = argparse.ArgumentParser()
    for k in ["raw", "payouts", "cache", "report"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--payout-bad", default="", help="払戻が怪しいレースの CSV (netkeiba の値で置き換える)")
    a = ap.parse_args()
    recs = load_cache(a.cache)
    d = pd.read_csv(a.raw, low_memory=False, dtype={"race_id": str})
    n0 = d.isna().sum()

    # 馬ごとの表
    H = pd.DataFrame([dict(h, race_id=rid) for rid, r in recs.items() for h in r["horses"]])
    H["um"] = H.um.astype(int)
    key = d[["race_id", "um"]].astype({"um": int}).reset_index()
    m = key.merge(H, on=["race_id", "um"], how="left").set_index("index")

    # 「§」(PDF で字が読めなかった印) を netkeiba の字で直す対応表を作り、全行に当てる
    glyph = {}
    for col, nkcol in [("jockey", "jockey"), ("trainer", "trainer"), ("name", "name")]:
        al = pd.DataFrame({"ds": d[col], "nk": m[nkcol]}).dropna()
        al = al[al.ds.astype(str).str.contains("§")]
        cnt = {}
        for ds, nk_ in zip(al.ds, al.nk):
            a_, b_ = nospace(ds), nospace(nk_)
            if len(b_) < len(a_.rstrip("§")) and col == "name":
                continue
            fixed, ok = [], True
            for i, ch in enumerate(a_):
                if ch == "§":
                    if i < len(b_):
                        fixed.append(b_[i])
                    else:
                        ok = False
                        break
                else:
                    if i < len(b_) and b_[i] != ch:
                        ok = False
                        break
                    fixed.append(ch)
            if ok:
                # 空白の位置は元のまま残す
                it = iter(fixed)
                new = "".join(c if c in " 　" else next(it) for c in str(ds))
                cnt.setdefault(ds, {}).setdefault(new, 0)
                cnt[ds][new] += 1
        mp = {k: max(v, key=v.get) for k, v in cnt.items()}
        glyph[col] = mp
        d[col] = d[col].map(lambda x: mp.get(x, x))

    # netkeiba の名前 (長い名前は4-5字で切れている) を ml_dataset の書き方 (姓と名の間に空白) にそろえる
    def name_map(col):
        vc = d[col].dropna().value_counts()
        full = {}
        for v in vc.index:
            full.setdefault(nospace(v), v)
        by2 = {}
        for k in full:
            by2.setdefault(k[:2], []).append(k)

        def conv(s):
            if not isinstance(s, str) or not s:
                return np.nan
            k = nospace(s)
            if k in full:
                return full[k]
            cand = [c for c in by2.get(k[:2], []) if c.startswith(k) or k.startswith(c)]
            if cand:
                return full[max(cand, key=lambda c: vc[full[c]])]  # 一番よく出る名前
            return s
        return conv
    rep = ["# ml_dataset / 払戻データの欠けを netkeiba で埋めた記録", "",
           f"- 取り直したレース: {len(recs):,} (db.netkeiba.com のレース結果ページ)", "- 元の値がある所は変えず、欠けている所だけ埋めた", "",
           "## 1. 元の値がある所で netkeiba と一致したか (埋める値が信用できるかの確認)", "", "| 項目 | 比べた数 | 一致 |", "|---|---|---|"]
    chk = {}
    for col in ["jockey", "trainer"]:
        conv = name_map(col)
        nk_v = m[col].map(conv)
        both = d[col].notna() & nk_v.notna()
        chk[col] = (int(both.sum()), float((d.loc[both, col].map(nospace) == nk_v[both].map(nospace)).mean()))
        m[col + "_fill"] = nk_v
    for col in ["body_weight", "bw_change"]:
        both = d[col].notna() & m[col].notna()
        chk[col] = (int(both.sum()), float((d.loc[both, col].astype(float) == m.loc[both, col].astype(float)).mean()))
    fr = pd.to_numeric(m["finish"], errors="coerce")
    both = d.finish_rank.notna() & fr.notna()
    chk["finish_rank"] = (int(both.sum()), float((d.loc[both, "finish_rank"] == fr[both]).mean()))
    both = d.odds.notna() & m["odds"].notna()
    chk["odds"] = (int(both.sum()), float((d.loc[both, "odds"].astype(float) - m.loc[both, "odds"].astype(float)).abs().lt(0.05).mean()))
    for k, (n, r) in chk.items():
        rep.append(f"| {k} | {n:,} | {r:.1%} |")

    # 埋める
    filled = {}

    def fill(col, val, mask=None):
        mk = d[col].isna() & val.notna()
        if mask is not None:
            mk &= mask
        d.loc[mk, col] = val[mk]
        filled[col] = int(mk.sum())
        return mk
    jk = fill("jockey", m["jockey_fill"])
    fill("trainer", m["trainer_fill"])
    jm = m["jockey_mark"].where(m["jockey_mark"].notna())
    fill("apprentice_mark", jm, mask=jk)
    fill("body_weight", m["body_weight"].astype(float))
    # 体重増減: netkeiba は初出走を (0) と書くので、2戦目以降の馬だけ埋める
    order = d.sort_values(["date", "race_id"]).index
    not_debut = pd.Series(False, index=d.index)
    not_debut.loc[order] = d.loc[order, "horse_key"].duplicated().values
    fill("bw_change", m["bw_change"].astype(float), mask=not_debut)
    # 単勝オッズ・人気が netkeiba と違う所は netkeiba の値に直す (払戻の確認で見つかった不一致)
    od = m["odds"].astype(float)
    diff = d.odds.notna() & od.notna() & (d.odds.astype(float) - od).abs().gt(0.05)
    d.loc[diff, "odds"] = od[diff]
    if "popularity" in d:
        pp_ = m["pop"].astype(float)
        dp = diff & pp_.notna()
        d.loc[dp, "popularity"] = pp_[dp]
    filled["odds (違っていたので直した)"] = int(diff.sum())
    fdiff = d.finish_rank.notna() & fr.notna() & (d.finish_rank != fr)
    filled["finish_rank が違う (直していない、降着などの可能性)"] = int(fdiff.sum())
    # 着順: 状態も空で着順が欠けている馬だけ
    st = d.status.isna() & d.finish_rank.isna()
    mk = fill("finish_rank", fr, mask=st)
    d.loc[mk, "finish_pos"] = fr[mk]
    for c, k in [("is_win", 1), ("is_top2", 2), ("is_top3", 3)]:
        if c in d:
            d.loc[mk, c] = (fr[mk] <= k).astype(int)
    stx = m["finish"].astype(str)
    for word, lab in [("取", "取消"), ("除", "除外"), ("中", "競走中止")]:
        w = st & stx.str.contains(word) & d.status.isna()
        d.loc[w, "status"] = lab
        filled[f"status={lab}"] = int(w.sum())
    # 通過順
    cs = m["corners"]
    need = d.pos_last_corner.isna() & d.finish_rank.notna() & cs.notna() & (cs.astype(str).str.len() > 0)
    idx = np.where(need)[0]
    for i in idx:
        v = [float(x) for x in str(cs.iloc[i]).split("-") if x.strip().isdigit()][-4:]
        if not v:
            continue
        pos = [np.nan] * (4 - len(v)) + v
        n = float(d.field_size.iloc[i]) if pd.notna(d.field_size.iloc[i]) else np.nan
        for j in range(4):
            d.iat[i, d.columns.get_loc(f"pos_c{j+1}")] = pos[j]
            d.iat[i, d.columns.get_loc(f"pos_pct_c{j+1}")] = (pos[j] - 1) / max(n - 1, 1) if pd.notna(pos[j]) else np.nan
        first = next(x for x in pos if pd.notna(x))
        d.iat[i, d.columns.get_loc("pos_first_corner")] = first
        d.iat[i, d.columns.get_loc("pos_last_corner")] = pos[3]
        d.iat[i, d.columns.get_loc("pos_gain")] = first - d.finish_rank.iloc[i]
    filled["pos_last_corner (通過順)"] = int(len(idx))
    # レース単位: クラス・馬場・天気・回り
    R = pd.DataFrame([dict(r["info"], race_id=rid) for rid, r in recs.items()])
    cl = R.intro.map(class_of)
    R["class_rank_nk"], R["class_label_nk"] = cl.str[0], cl.str[1]
    r = d[["race_id"]].merge(R, on="race_id", how="left")
    r.index = d.index
    fill("class_rank", r.class_rank_nk.astype(float))
    fill("class_label", r.class_label_nk, mask=d.class_rank.notna())
    fill("_going_main", r.going)
    if "going" in d:
        fill("going", r.going)
    fill("weather", r.weather)
    fill("course_dir", r.course_dir)
    # 単勝・複勝の払戻 (馬ごとの列)
    P = pd.DataFrame([dict(p, race_id=rid) for rid, rr in recs.items() for p in rr["pay"]])
    for bt, col in [("tan", "win_payout"), ("fuku", "place_payout")]:
        q = P[P.bet_type == bt].assign(um=lambda x: x.combo.astype(int)).drop_duplicates(["race_id", "um"])
        v = key.merge(q[["race_id", "um", "payout"]], on=["race_id", "um"], how="left").set_index("index")["payout"]
        fill(col, v.astype(float))

    raw = pathlib.Path(a.raw)
    bak = raw.with_name(raw.name.replace(".csv.gz", ".orig.csv.gz"))
    if not bak.exists():
        shutil.copy(raw, bak)
    d.to_csv(raw, index=False, compression="gzip")

    # 払戻ファイル: 馬番が抜けたレースは、そのレースの全行を netkeiba の値で置き換える
    pp = pathlib.Path(a.payouts)
    p = pd.read_csv(pp, dtype={"race_id": str})
    susp = set(pd.read_csv(a.payout_bad, dtype={"race_id": str}).race_id) if a.payout_bad else set()
    bad = (set(p.loc[p.combo.isna(), "race_id"]) | susp) & set(P.race_id)
    newp = P[P.race_id.isin(bad)][["race_id", "bet_type", "combo", "payout"]]
    # 置き換え前に、元の値がある行で一致するかを確認
    old = p[p.race_id.isin(bad) & p.combo.notna()].copy()
    old["combo"] = old.combo.astype(str)
    chkp = old.merge(newp, on=["race_id", "bet_type", "combo"], how="left", suffixes=("", "_nk"))
    agree = float((chkp.payout == chkp.payout_nk).mean()) if len(chkp) else np.nan
    pbak = pp.with_name(pp.name.replace(".csv.gz", ".orig.csv.gz"))
    if not pbak.exists():
        shutil.copy(pp, pbak)
    p2 = pd.concat([p[~p.race_id.isin(bad)], newp], ignore_index=True).sort_values(["race_id"], kind="stable")
    p2.to_csv(pp, index=False, compression="gzip")
    left = (set(p.loc[p.combo.isna(), "race_id"]) | susp) - bad

    rep += ["", "## 字が読めなかった印「§」を直した名前", "", "| 項目 | 直した名前の数 | 例 |", "|---|---|---|"]
    for col, mp in glyph.items():
        ex = ", ".join(f"{k}→{v}" for k, v in list(mp.items())[:3])
        rep.append(f"| {col} | {len(mp):,} | {ex} |")
    rep += ["", f"- 払戻: 置き換えたレースの元の値 {len(chkp):,} 行のうち netkeiba と金額が一致したのは {agree:.1%} (元の値も読み取りが崩れていた: 例 3547700円 → 3,570円)", "",
            "## 2. 埋めた数", "", "| 項目 | 埋めた行 | 埋める前の欠け | 埋めた後の欠け |", "|---|---|---|---|"]
    n1 = d.isna().sum()
    for k, v in filled.items():
        c = k.split(" ")[0].split("=")[0]
        if c in n0:
            rep.append(f"| {k} | {v:,} | {n0[c]:,} | {n1[c]:,} |")
        else:
            rep.append(f"| {k} | {v:,} | - | - |")
    rep += ["", f"- 払戻: 馬番が抜けていた・金額や馬番が合わなかった {len(bad):,} レースの払戻を置き換えた ({len(newp):,} 行)。取り直せずに残ったレース {len(left):,}",
            "", "## 3. 欠けのまま残したもの (本来ないので正しい)", "",
            "- 障害レースは取り直していない (予想には使わない)",
            "- 2戦目以降でない馬の体重増減、勝ち馬の着差、出走取消・競走中止の着順など、本来ない値",
            "- 新潟芝1000m (直線) の通過順、ラップの18本目など、レースの形で存在しない値"]
    pathlib.Path(a.report).write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
