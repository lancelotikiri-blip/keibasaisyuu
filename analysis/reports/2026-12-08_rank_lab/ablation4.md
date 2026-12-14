# 4つの要素に分けた特徴量の比較 (① 基礎能力 / ② 条件適性 / ③ レース内容 / ④ 外部要因)

- モデル: LightGBM の単勝モデル (オッズ・人気は使わない)、設定は hp_tune の CMA-ES
- 2022-2026 を1年ずつ、その年より前の全データで学習して予想。数字は5年通算
- 対数損失は「勝ち馬に付けた勝率 (レース内で合計1)」の −log の平均。小さいほど良い
- 単勝1位の回収率は確定オッズ ×100 で計算 (払戻データの不備があるレースは除外)

## 1. 各要素の列

| 要素 | 列数 | 列 |
|---|---|---|
| ① 基礎能力 | 44 | h_sf_last, h_sf3, h_sf_best5, h_sf_all, h_sf3_rel, h_sf3_rank, h_tdiff3, pi_ewm, pi_last, pi_mean3, pi_best5, pi_field, pi_ewm_rel, pi_ewm_rk, pi_best5_rel, pi_best5_rk, pi_mean3_rel, pi_mean3_rk, pi_vs_field, h_n, h_win_rate, h_top3_rate, h_last_fin, h_fin3, h_z_last, h_z3, h_z_all, h_class_last, h_prize_last, class_change, elo_h, elo_n, elo_h_rel, elo_h_rk, ab_pi_std5, ab_fin_std5, age, sex, color, birth_region, body_weight, bw_change, bw_vs_avg, h_rest_days |
| ② 条件適性 | 16 | h_surf_z, h_dist_z, h_dist_diff, elo_hs, elo_hs_rel, elo_hs_rk, vf_h_venue_fp, vf_h_venue_n, vf_h_course_fp, vf_h_course_n, vf_pi_venue, apt_going, apt_season, apt_distband, apt_surface, apt_venue |
| ③ レース内容 | 15 | h_pos1_3, h_pos4_3, h_gain3, ap_last, ap_mean3, ap_best3, ap_bias_last, ag_last, ag_mean3, op_all, op_beat, op_lost, op_n, rc_pace_last, rc_fastpace_fp |
| ④ 外部要因 | 54 | jockey, j_win, j_top3, elo_j, elo_j_rel, apprentice_mark, trainer, t_win, t_top3, elo_t, elo_jt, jt_top3, vf_j_venue, jc_chose, jc_dumped, jc_kept, jc_up, jc_gap, wk, um, um_rel, bias_wk, vf_draw_bias, n_front, pos1_rank, pos1_rel, vf_style_bias, vf_front_adv, going, weather, day_variant, cond_time, cond_time_g, field_size, distance, surface, venue, course_dir, course_ring, class_rank, prize_1, age_min, age_up, fillies_only, wt_type_handicap, grade, wt_carried, wt_base, wt_reduction, blinker, month, kaisai_day, race_no, post_hour |

## 2. 結果 (5年通算)

| 設定 | 対数損失 | 全部との差 (95% の幅) | 1位が1着 | 1位が3着内 | 勝ち馬の予想順位 | 単勝1位 回収 |
|---|---|---|---|---|---|---|
| 全部 | 2.0544 | – | 30.2% | 61.4% | 3.64 | 83.2% |
| ① 基礎能力 を抜く | 2.1191 | +0.0647 (+0.0592〜+0.0703) | 27.3% | 58.2% | 3.83 | 77.7% |
| ② 条件適性 を抜く | 2.0641 | +0.0097 (+0.0072〜+0.0126) | 29.4% | 60.4% | 3.68 | 80.3% |
| ③ レース内容 を抜く | 2.0618 | +0.0074 (+0.0050〜+0.0103) | 29.7% | 60.9% | 3.67 | 81.5% |
| ④ 外部要因 を抜く | 2.1062 | +0.0518 (+0.0464〜+0.0569) | 28.5% | 58.9% | 3.86 | 81.2% |
| ① 基礎能力 だけ | 2.1308 | +0.0764 (+0.0707〜+0.0830) | 27.3% | 57.9% | 3.92 | 78.2% |
| ② 条件適性 だけ | 2.2568 | +0.2024 (+0.1933〜+0.2108) | 23.0% | 51.3% | 4.51 | 77.4% |
| ③ レース内容 だけ | 2.2557 | +0.2013 (+0.1926〜+0.2101) | 23.0% | 51.5% | 4.48 | 74.8% |
| ④ 外部要因 だけ | 2.2981 | +0.2437 (+0.2339〜+0.2536) | 21.6% | 49.4% | 4.52 | 76.1% |
| ①+② | 2.1156 | +0.0612 (+0.0554〜+0.0671) | 28.1% | 58.7% | 3.88 | 81.1% |
| ①+②+③ | 2.1062 | +0.0518 (+0.0463〜+0.0570) | 28.5% | 58.9% | 3.86 | 81.2% |

## 3. 年ごとの 1位が1着

| 設定 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| 全部 | 31.1% | 28.8% | 31.2% | 29.9% | 29.8% |
| ① 基礎能力 を抜く | 27.4% | 26.3% | 28.6% | 27.6% | 26.9% |
| ② 条件適性 を抜く | 29.4% | 28.3% | 31.1% | 29.5% | 28.5% |
| ③ レース内容 を抜く | 30.9% | 28.1% | 30.4% | 29.5% | 29.5% |
| ④ 外部要因 を抜く | 29.9% | 27.4% | 28.7% | 28.6% | 27.6% |
| ① 基礎能力 だけ | 27.9% | 26.0% | 27.8% | 28.4% | 26.6% |
| ② 条件適性 だけ | 22.2% | 23.0% | 24.4% | 23.2% | 22.6% |
| ③ レース内容 だけ | 23.4% | 23.0% | 23.7% | 22.4% | 22.3% |
| ④ 外部要因 だけ | 21.5% | 21.2% | 23.0% | 22.3% | 20.3% |
| ①+② | 29.1% | 26.4% | 28.6% | 28.7% | 27.9% |
| ①+②+③ | 29.9% | 27.4% | 28.7% | 28.6% | 27.6% |

## 4. 各要素の寄与 (抜いたときに悪くなる分 = その要素にしかない情報、だけのときの良さ = その要素が単独で持つ情報)

| 要素 | 抜くと対数損失が増える分 | 抜くと 1位が1着 が下がる分 | その要素だけの 1位が1着 |
|---|---|---|---|
| ① 基礎能力 | +0.0647 | +2.84pt | 27.3% |
| ② 条件適性 | +0.0097 | +0.81pt | 23.0% |
| ③ レース内容 | +0.0074 | +0.49pt | 23.0% |
| ④ 外部要因 | +0.0518 | +1.72pt | 21.6% |
