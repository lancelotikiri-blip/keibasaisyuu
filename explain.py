"""印の理由: LightGBM(印の3モデルの1つ)の予想を SHAP(LightGBM の pred_contrib)で特徴量ごとに分ける。

特徴量ごとの寄与を、同じレースの出走馬の平均との差にしてから(全馬に共通の条件は打ち消し合うので)、
馬ごとに「その差の分を取り除くと、その馬の勝率(レース内 softmax)が何ポイント変わるか」を出し、
勝率を上げた特徴量と下げた特徴量の上位を返す。ほかの馬の値はそのまま(その馬だけ取り除く)。
"""
import numpy as np

LABELS = {
    "wk": "枠", "um": "馬番", "um_rel": "馬番(頭数に対する位置)", "age": "年齢", "wt_carried": "斤量", "wt_base": "基準の斤量",
    "wt_reduction": "減量", "body_weight": "馬体重", "bw_change": "馬体重の増減", "distance": "距離", "field_size": "頭数",
    "month": "月", "kaisai_day": "開催日目", "race_no": "レース番号", "post_hour": "発走時刻", "class_rank": "クラス",
    "prize_1": "1着賞金", "age_min": "出走できる年齢", "age_up": "以上戦か", "fillies_only": "牝馬限定", "wt_type_handicap": "ハンデ戦",
    "blinker": "ブリンカー", "mark_glyph": "出馬表の記号", "h_n": "出走回数", "h_win_rate": "勝率(通算)", "h_top3_rate": "3着内率(通算)",
    "h_last_fin": "前走の着順", "h_fin3": "直近3走の着順", "h_rest_days": "休み明けの日数", "h_z_last": "前走の速さ",
    "h_z3": "直近3走の速さ", "h_z_all": "通算の速さ", "h_surf_z": "同じ芝ダでの速さ", "h_dist_z": "近い距離での速さ",
    "h_tdiff3": "直近3走の勝ち馬との差", "h_dist_diff": "前走からの距離の変化", "j_win": "騎手の勝率", "j_top3": "騎手の3着内率",
    "t_win": "調教師の勝率", "t_top3": "調教師の3着内率", "cond_time": "条件別の持ち時計", "cond_time_g": "条件別の持ち時計(馬場込み)",
    "day_variant": "その日の馬場の速さ", "h_sf_last": "前走の走破指数", "h_sf3": "直近3走の走破指数", "h_sf_best5": "直近5走の最高の走破指数",
    "h_sf_all": "通算の走破指数", "h_sf3_rel": "走破指数(出走馬の中で)", "h_sf3_rank": "走破指数の順位(出走馬の中で)",
    "h_class_last": "前走のクラス", "class_change": "クラスの上げ下げ", "h_prize_last": "前走の賞金", "bw_vs_avg": "いつもの馬体重との差",
    "bias_wk": "この枠の有利不利(コース別)", "jt_top3": "騎手と調教師の組み合わせ", "h_pos1_3": "最初のコーナーの位置(直近3走)",
    "h_pos4_3": "4コーナーの位置(直近3走)", "h_gain3": "道中で上げた位置(直近3走)", "n_front": "前に行く馬の数",
    "pos1_rank": "先行力の順位(出走馬の中で)", "pos1_rel": "先行力(出走馬の中で)", "agari_rank_p1": "前走の上がり順位",
    "agari_gap_p1": "前走の上がりの差", "late_vs_fin_p1": "前走の末脚と着順の差", "straight_p1": "前走の直線の伸び",
    "start_loss_p1": "前走の出遅れ", "pace_bad_p1": "前走のペースの不利", "race_level_p1": "前走のレースレベル",
    "front_z_p1": "前走の先行の速さ", "late_vs_fin_m3": "末脚と着順の差(直近3走)", "straight_m3": "直線の伸び(直近3走)",
    "start_loss_m3": "出遅れ(直近3走)", "pace_bad_m3": "ペースの不利(直近3走)", "agari_rank_m3": "上がり順位(直近3走)",
    "level_drop": "前走よりメンバーが弱いか", "tdiff_p1": "前走の勝ち馬との差", "unlucky_p1": "前走の不完全燃焼",
    "sex": "性別", "surface": "芝・ダート", "going": "馬場", "weather": "天気", "venue": "競馬場", "course_dir": "右・左回り",
    "course_ring": "内・外回り", "grade": "格", "apprentice_mark": "見習い騎手", "color": "毛色",
    "jockey_freq": "騎手(騎乗数)", "trainer_freq": "調教師(出走数)", "birth_region_freq": "生産地",
}


def label(f):
    return LABELS.get(f, f)


def _soft(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def race_reasons(bundle, xa, k_up=3, k_down=2, min_pt=0.3):
    """bundle: abilitymodel の bundle(version 3)。xa: 1レースの出走馬(add_features 済み)。
    → 馬ごとの list[dict(up=[(名前, ポイント)], down=[...], p=LightGBMの勝率%)](xa の行の順)"""
    wm = bundle["win_models"]["lightgbm"]
    m, temp = wm["model"], float(wm["temp"])
    X = bundle["encoder"].transform(xa, "num")
    bst = getattr(m, "booster_", m)
    C = bst.predict(X, pred_contrib=True)          # 列: 特徴量 … + 最後が定数
    names = bst.feature_name()
    s = C.sum(axis=1)
    C = C[:, :-1] - C[:, :-1].mean(axis=0)            # 出走馬の平均との差(定数の列は除く)
    p = _soft(temp * s)
    out = []
    for i in range(len(s)):
        d = np.empty(len(names))
        for j in range(len(names)):
            s2 = s.copy()
            s2[i] -= C[i, j]
            d[j] = p[i] - _soft(temp * s2)[i]
        o = np.argsort(-d)
        up = [(label(names[j]), round(float(d[j]) * 100, 1)) for j in o[:k_up] if d[j] * 100 >= min_pt]
        dn = [(label(names[j]), round(float(d[j]) * 100, 1)) for j in o[::-1][:k_down] if d[j] * 100 <= -min_pt]
        out.append({"up": up, "down": dn, "p": round(float(p[i]) * 100, 1)})
    return out
