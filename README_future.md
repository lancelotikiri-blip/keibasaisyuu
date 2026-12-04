# 未来レースの予想 → 購入 → 精算 → 台帳更新

1. 予想:   python predict_future.py --race "<netkeibaの出馬表URL>" [--pedigree]
           取れない項目は --set going=稍重 class_rank=5 ... / --entries-csv / --odds-csv で手入力
2. 購入:   表示された買い目と金額を参考に(購入は自己責任)
3. 精算:   python settle.py --race "<netkeibaの結果URL>"   (払戻・損益・累計を ledger/ に保存)
4. 累計:   python settle.py --summary
次回以降は ledger/new_ml_rows.csv が既知データとして自動で使われます(馬の過去成績・騎手成績などの材料)。
モデル自体の再学習は python train_model.py を再実行します(台帳の確定レースも学習に入ります)。
