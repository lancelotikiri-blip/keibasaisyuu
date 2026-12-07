# -*- coding: utf-8 -*-
"""設定ファイル。ここを書き換えれば挙動を変えられます(コマンドライン引数でも一部上書き可)。"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ml_dataset.csv.gz"      # 1頭×1レースの結合済みデータ
PAYOUT_PATH = BASE_DIR / "data" / "payouts.csv.gz"       # 払戻(回収率の計算に使う。無ければ回収率は出さない)
OUTPUT_DIR = BASE_DIR / "models"

# ---- 分割 ----
SPLIT_DATE = "2026-01-01"   # この日より前=学習用 / この日以降=テスト用 (ランダム分割はしない)。2026年分は daily_job.py backfill で取り込む
VALID_FRAC = 0.20           # 学習用の「後ろ20%(日付順)」を検証用に使う
                            #  = Optunaの評価 / 重み付け平均のR2 / ブレンディングのホールドアウト

SEED = 42
N_JOBS = -1                 # -1: 使えるCPUを全部使う

# ---- Optuna ----
N_TRIALS = {"xgboost": 10, "lightgbm": 10, "catboost": 10}   # 試行回数(まず2〜3にして通し確認するとよい)
EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 2000

# ---- スタッキング ----
STACK_FOLDS = 4             # 学習データを日付順に (STACK_FOLDS+1) 分割し、拡張窓で out-of-fold 予測を作る

# ---- 前処理 ----
EXCLUDE_JUMP = True         # 障害レースを除く(平地と走破タイムの性質が違うため)
USE_HISTORY = True          # 過去レースから作る特徴量(馬の過去成績・騎手調教師成績・同条件の平均タイム)を使う
MAX_TRAIN_ROWS = None       # デバッグ用: 学習データを日付の新しい側からこの行数に絞る

# ---- 総合スコアの重み(合計1になるよう自動で正規化される) ----
# 単勝的中率が最大。RMSE/MAEは小さいほど良いので向きを反転して足す。
SCORE_WEIGHTS = {
    "win": 0.30,         # 単勝的中率
    "place": 0.10,       # 複勝的中率
    "umaren": 0.10,      # 馬連的中率
    "wide": 0.10,        # ワイド的中率
    "sanrenpuku": 0.10,  # 三連複的中率
    "r2": 0.10,
    "rmse": 0.10,        # 小さいほど良い(反転)
    "mae": 0.10,         # 小さいほど良い(反転)
}

# ---- ライブラリが無い環境での動作確認用 ----
# True にすると xgboost / lightgbm / catboost / optuna が無い時に scikit-learn で代用する。
# 代用した結果は「本物のXGBoost等の結果ではない」ので、出力にも明記される。本番は False のまま。
ALLOW_FALLBACK = False

# ---- 特徴量の定義 ----
NUMERIC_FEATURES = [
    "wk", "um", "um_rel", "age", "wt_carried", "wt_base", "wt_reduction", "body_weight", "bw_change",
    "distance", "field_size", "odds", "log_odds", "popularity", "pop_rel", "mkt_prob",
    "month", "kaisai_day", "race_no", "post_hour", "class_rank", "prize_1", "age_min", "age_up",
    "fillies_only", "wt_type_handicap", "blinker", "mark_glyph",
]
HISTORY_FEATURES = [
    "h_n", "h_win_rate", "h_top3_rate", "h_last_fin", "h_fin3", "h_rest_days",
    "h_z_last", "h_z3", "h_z_all", "h_surf_z", "h_dist_z", "h_tdiff3", "h_dist_diff",
    "j_win", "j_top3", "t_win", "t_top3", "cond_time", "cond_time_g",
]
CAT_FEATURES = ["sex", "surface", "going", "weather", "venue", "course_dir", "course_ring", "grade",
                "apprentice_mark", "color", "birth_region", "jockey", "trainer"]
HIGH_CARD = ["jockey", "trainer", "birth_region"]   # XGBoost/LightGBMには出現頻度に変換して渡す

# ---- 未来レースの予想・台帳 ----
LEDGER_DIR = BASE_DIR / "ledger"      # 予想・購入・払戻・確定レースの記録(次回以降の学習/予想に使う)
INITIAL_BANKROLL = 100000             # 資金(円)。台帳に記録が無いときの初期値
EV_THRESHOLD = 1.15                   # 期待値(確率×オッズ)がこれ以上の買い目だけ推奨
KELLY_FRACTION = 0.25                 # ケリー基準の何割を賭けるか
MAX_BET_FRACTION = 0.03               # 1点あたりの上限(資金に対する割合)
RACE_BUDGET_FRACTION = 0.08           # 1レースあたりの総額上限(資金に対する割合)
N_SIM = 40000                         # 勝率・3着内率を出すモンテカルロの回数
MIN_BET = 100
PEDIGREE_WEIGHT = 0.0                 # 血統補正(秒/標準偏差)。検証できていないので既定は0(=補正しない)
REQUEST_INTERVAL = 1.5                # netkeibaへのアクセス間隔(秒)
MARKET_MODEL_WEIGHT = 0.5             # 勝率をモデルと市場(単勝オッズ)で混ぜる比率。1=モデルのみ、0=市場のみ。穴馬の過大評価を抑える
MAX_ODDS_SINGLE = 50                  # 単勝・複勝はこの倍率以下だけ候補にする(穴馬の確率過大評価で期待値が水増しされるため)
MAX_ODDS_COMBO = 200                  # 馬連・ワイド・三連複
CATBOOST_SPEED = 0.1                  # CatBoostの処理量の倍率。0.1=約1/10(最大反復数を2000→200、深さ上限を8、学習率の範囲を上げる)。1.0で通常

# ---- 自動運用 ----
SITE_DIR = BASE_DIR / "docs"          # ホームページ(GitHub Pagesで公開するフォルダ)
PREDICT_DAYS_AHEAD = 3                # 今日から何日先までのレースを予想するか(開催が無い日は自動でスキップ)
REPO = "lancelotikiri-blip/keibasaisyuu"   # ホームページの「今すぐ更新」ボタンの飛び先(GitHubのリポジトリ)。Actions上では自動で上書き

# --- 購入の絞り込み(1日の上限など) ---
BUY_EV_THRESHOLD = 1.3      # 通常のレースを「買う」とする期待値の下限(予想は全レース、購入は期待値が高いレースだけ)
MAX_RACES_PER_DAY = 5       # 1日に買うレース数の上限(重賞も1レースに数える)
DAY_BUDGET = 10000          # 1日の購入金額の上限(円)

# --- 締切直前(最後の15分)の監視 ---
RUSH_WINDOW_MIN = 20        # 発走の何分前から1分おきに監視するか
RUSH_LOOKBACK_MIN = 15      # 「急落」を見る時間(直近の分)
RUSH_DROP = 0.07            # この割合以上オッズが下がったら「急落」とみなす
RUSH_EV = 1.17               # 急落した馬を軸にした馬券を提案する期待値の下限
RUSH_CHECKPOINTS = (15, 8, 4)   # 発走の何分前に、買い目を決め直すか

# --- 1レースの買い目の点数 ---
MAX_POINTS_PER_RACE = 3                # 主軸の1点 + 追加で最大2点(券種の違う候補から。1日5レース・1万円の上限は変わらない)
BET_TYPES = ("tan", "fuku", "umaren", "wide")   # 買い目にする券種(三連複は確率の誤差が大きいので外している。戻すときは "sanrenpuku" を足す)
TRAIN_TIME_MODELS = False              # True: 毎回、従来のタイム回帰モデル(3種+Optuna+アンサンブル)も学習する。勝率モデルが使えないときの代用に残してある
BUY_GRADES = ("S", "A")                  # 買うのは信頼度がこの段階のレースだけ(S 80点〜 / A 60点〜)
GRADE_MULT = {"S": 1.6, "A": 1.0}       # 金額の倍率(Sは大きく)
FLOW_HARD = False                      # True: 展開に向かない買い目は買わない(従来) / False: 展開は優先度の足し引きだけ
RUSH_ACT = True                        # True: 直前の人気急上昇で買い目を変える / False: 記録だけ(効果が確かめられるまで変えない)
WIN_MIX = 1.0                          # 勝率モデルの出力を、市場とどれだけ混ぜるか(1=モデルのみ)。ウォークフォワードで選ばれた値に自動で置き換わる

# --- 血統(父・母父)を使った特徴量 ---
PEDIGREE_FEATURES = [
    "sire_n", "sire_venue_top3", "sire_sd_top3", "sire_age_top3", "sire_style",
    "dsire_sd_top3", "dsire_venue_top3", "dsire_style",
]
EXTRA_FEATURES = [
    "day_variant", "h_sf_last", "h_sf3", "h_sf_best5", "h_sf_all", "h_sf3_rel", "h_sf3_rank",
    "h_class_last", "class_change", "h_prize_last", "bw_vs_avg", "bias_wk", "jt_top3",
    "h_pos1_3", "h_pos4_3", "h_gain3", "n_front", "pos1_rank", "pos1_rel",
]
# 血統特徴量は学習に使わない: ledger/horse_pedigree.csv は「2025年以降に走った馬」だけを取得しているため、
# 過去のレースでは『血統がある = その後も現役を続けた(=強い)馬』という未来情報になる(2023年: 血統あり 勝率/市場=1.25, なし 0.82)。
# 全期間の出走馬の血統がそろったら、PEDIGREE_FEATURES を足して keiba-analysis の leakage_scan (チェックG) で確認してから戻す。
HISTORY_FEATURES = HISTORY_FEATURES + EXTRA_FEATURES

# --- 馬ごとの上がり3F・通過順(ledger/horse_agari.csv)から作る特徴量(preprocess._agari_features)。前走以前の値だけ ---
# 2026-12-08 の walk-forward では学習に入れても市場に対する改善が無かった(2026年の検証ではむしろ悪化)ため、HISTORY_FEATURES には入れていない。
# 結果: analysis/AUDIT_2026-12-07.md の「上がり3F」/ experiments/ledger.md。入れるときは HISTORY_FEATURES = HISTORY_FEATURES + AGARI_FEATURES
AGARI_FEATURES = [
    "a_fld_last", "a_fld3", "a_rk_last", "a_rk3", "a_rk_best5", "a_adj3", "a_adj_best5",
    "a_c1p3", "a_c4p3", "a_gain3", "a_fld3_rank", "a_c1p3_rank", "a_n_front", "a_tenkai",
]

# --- 締切直前に買い目を変えるかどうかの判断 ---
RUSH_MKT_GAIN = 0.05        # 市場評価(複勝オッズから見た3着内確率)が、直近15分でこの割合以上上がっていること
RUSH_MIN_TOP3 = 0.25        # モデル60%+市場40%で見た「3着以内に来る可能性」がこれ以上
RUSH_ORIG_EV = 1.0          # もともとの期待値(モデルの確率×15分前のオッズ)がこれ以上=市場に流されず、モデルも価値を認めている


# --- ウォークフォワード検証で選ばれた設定を自動で反映(ledger/tuned.json。無ければ上の値のまま) ---
def _apply_tuned():
    import json
    f = LEDGER_DIR / "tuned.json"
    if not f.exists():
        return
    try:
        t = json.loads(f.read_text(encoding="utf-8"))
        g = globals()
        if t.get("engine") == "winmodel":
            g["WIN_MIX"] = float(t["market_model_weight"])
        else:
            g["MARKET_MODEL_WEIGHT"] = float(t["market_model_weight"])
        g["MAX_ODDS_SINGLE"] = int(t["max_odds_single"])
        g["EV_THRESHOLD"] = max(float(t["ev_threshold"]), 1.05)
        g["BUY_EV_THRESHOLD"] = max(g["BUY_EV_THRESHOLD"], g["EV_THRESHOLD"] + 0.1)
    except Exception:
        pass


_apply_tuned()
