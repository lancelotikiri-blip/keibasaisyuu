# 自動運用の始め方(GitHub Actions + GitHub Pages)

毎日18:00(日本時間)に、①結果が出たレースの精算 ②明日以降のレースの予想と買い目 ③ホームページ更新 を自動で行い、
記録(ledger/)とホームページ(docs/)をリポジトリに保存します。確定したレースは次回から既知データとして使われます。

## 1. 準備(1回だけ)
1. GitHubでリポジトリを作る(公開リポジトリなら無料でPagesが使えます。非公開でPagesを使うには有料プランが必要)。
   ※ 公開にすると、購入記録とデータがだれでも見えます。
2. このフォルダの中身をすべてアップロード(`data/ml_dataset.csv.gz` と `data/payouts.csv.gz` も。70MBほどあるのでWeb画面ではなく git / GitHub Desktop で)。
   `.github/workflows/daily.yml` も忘れずに。
3. Settings → Actions → General → Workflow permissions を「Read and write permissions」にする。
4. Settings → Pages → Branch を `main`、フォルダを `/docs` にして保存。公開URLがホームページになる。

## 2. 最初に1回ずつ(Actions タブ → keiba-daily → Run workflow)
1. task=`backfill`, start=`2026-01-01` : 2026年の今日までのレースを取り込む(学習・テスト用。数時間かかることがある)
2. task=`retrain` : 2026年1月1日より前=学習、以降=テストでモデルを作る(config.pyのSPLIT_DATE)
3. task=`daily` : 動作確認。ホームページに予想が出る

以降は自動です(毎日 daily、毎週月曜に retrain)。

## 手動で使うとき(Colab等)
    python daily_job.py backfill --start 2026-01-01
    python daily_job.py daily
    python daily_job.py retrain
    python daily_job.py site        # ホームページだけ作り直す

## 注意
- netkeibaの取得は、実際のページで未確認です。初回の backfill / daily のログを見て、取れていない項目があれば教えてください。
- 取得は1.5秒間隔にしています。サイトの利用規約を確認し、個人利用の範囲で使ってください。
- 買い目は記録用の提案で、実際に購入した金額ではありません。実際の購入を記録したい場合は、別途の仕組みが必要です。
- retrain は数十分〜数時間かかります(config.pyのN_TRIALS)。6時間の上限を超える場合は試行回数を減らしてください。
