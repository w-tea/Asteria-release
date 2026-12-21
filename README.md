# Asteria V1.2.4 Windows Portable

[日本語](#日本語) | [English](#english)

**画像・動画・音楽の生成から、編集、整理、LoRA学習、モデルのMergeまで。Windowsで使うローカルAI制作アプリです。**

**A local AI creation app for Windows: generate images, video and music, then edit, organize, train LoRAs and merge models.**

![Generateで履歴の画像を開いた例。左にプレビューと履歴、右にプロンプトと生成ボタンがあります。](guides/images/generate-dark-ja.jpg)

画面例はDarkモード・日本語表示です。必要な情報は以下の日本語・英語の案内から確認できます。

Screenshots show the Japanese interface in Dark mode. Choose your language below for setup, guides and release details.

## 日本語

### 概要

Asteriaは、Windowsのローカル環境で画像・動画・音楽を作れるAI制作アプリです。**Generate** で作った画像を **Edit** で編集したり、**AI Chat** で画像の描き直しを頼んだりできます。保存した作品は **Media** でまとめて確認・整理できます。

初回起動時に、Asteriaが必要な実行環境を取得します。画像・動画・音楽の生成に使うモデルは、用途に合わせて用意してください。

画面例のテーマと言語は設定から変更できます。起動後の最初の操作は[画面付きクイックスタート](guides/QUICK_START.md)を参照してください。

### まず始める

1. [必要環境](#必要最低限のスペックと動作環境)を確認し、[ZIPの展開と初回セットアップ](#インストール方法)へ進みます。
2. 手持ちのモデルを[追加・共有](#モデルの追加)するか、起動後に任意のスターターパックを選びます。
3. [画面付きクイックスタート](guides/QUICK_START.md)で、一枚の生成、画像の選択、マスク編集を試します。
4. 普段は`Start-Asteria.cmd`で起動し、終了時は`Stop-Asteria.cmd`を使います。[起動・停止・修復の説明](#起動方法)も確認してください。

> 描写位置を指定する配置機能はV1.2.0から利用できません。通常の生成と、ポジティブプロンプトをベース・キャラクター・詳細に分ける項目別入力は引き続き使えます。過去の配置付き設定を再利用すると、文章は対応する欄へ戻ります。位置は引き継がず、元の履歴や画像は変更しません。

### V1.2.4の新機能と改善点

- **生成した画像を履歴と見比べる：** 画面のデザインを一新しました。Generateでは、プロンプトを編集中でも、プレビューの下に並ぶ履歴から前の画像を選べます。「詳細」でその画像の生成条件を確認できます。画像を選んだだけでは、入力中のプロンプトや設定は変わりません。
- **画像を大きく表示して編集する：** Editでは、キャンバスの横にマスクの操作をまとめました。細かいところを塗るときは、キャンバスを最大化できます。
- **プロンプトをつないで並べ替える：** 「詳細スタイル」の名前が「Prompt Chain」に変わりました。人物・衣装・背景などのプロンプトを選び、生成に使う順番を変えられます。[並べ替えの例](guides/CREATIVE_WORKFLOWS.md#prompt-chain)
- **生成の途中でSamplerの配分を変える：** Asteria Hybridでは、例えば、最初はEulerを使い、中盤でDPM++ 2Mの割合を増やして、仕上げにEulerへ戻せます。グラフの点を動かして作ったカーブは、名前を付けて保存できます。[混合カーブの使い方](#asteria-hybridで2つのsamplerを使い分ける)
- **モデルを単体で調整する：** マージの「Adjust」タブでは、別のモデルを混ぜずに、明るさや描き込みなどを調整できます。保存済みのレシピと比べて、14項目のうちどこを変えたかも確認できます。[調整と比較の手順](#マージでモデルを調整し結果を比べる)
- **マージの候補と保存後の画像を見比べる：** 同じ条件で生成した2枚を重ね、境界線を動かして違いを確認できます。Merge XYZで同じ条件の候補が複数あるときは、画像を1枚だけ生成して各候補に表示します。

### V1.2.4の主な不具合修正

- **外部モデルフォルダー：** モデルの所持状況を確認している間に、フォルダーの登録を解除すると失敗することがありました。確認中でも登録を解除できるようにしました。フォルダー内のモデルは削除されません。
- **マージ結果の保存：** 保存処理が途中で中断したときに、元のモデルやレシピを復元できないことがある問題を修正しました。
- **Asteria Hybrid：** 混合割合を0%または100%に固定したときに、同じ条件で各Samplerを単独で使った場合と結果が異なる問題を修正しました。保存したカーブの名前を別の画面で変更すると、一覧にも反映されます。

### V1.2.3の新機能と改善点

- **Hugging Faceでモデルを探して使う：** 「Media」→「モデル」でモデル名やURLを検索し、使うファイルを選べます。同じモデルでも、FP8版とINT8版は別々のファイルとして扱います。「所持済み 1 / 4」は、対象の4ファイルのうち1つが手元にあるという意味です。登録した外部フォルダーに同じファイルがあれば、名前を変えていてもダウンロードし直す必要はありません。[ファイルの選び方](guides/MODEL_LIBRARY.md#hugging-faceで探す)
- **Civitaiでモデルを探して使う：** 「Media」→「モデル」でCivitai.comまたはCivitai Redを選び、Checkpoint・LoRA・Embedding・VAE・ADetailerの検出モデル・ControlNet・アップスケーラーを検索できます。モデルのURLを貼ると検索先は自動で切り替わります。登録した外部フォルダーに同じファイルがあれば、名前を変えていても「所持済み」と表示されます。未所持ならダウンロードして生成に使えます。所持済みなら、モデル本体を取り直さず説明やサムネイルだけを取り込めます。取得にアカウントが必要な場合は、「設定」→「外部連携」に両サイト共通のAPIキーを登録します。[検索から生成まで](guides/QUICK_START.md#civitaiで探して生成に使う)
- **背景を透明にする：** 「Edit」→「入力画像」→「背景を透過」で被写体を切り抜きます。元画像を残して透過PNGを保存するほか、被写体の形を編集用マスクに使えます。[背景透過の手順](guides/QUICK_START.md#背景を透過する)
- **肌や服の細かな色ムラを整える：** 同じ色に塗られた面の細かな色のばらつきをなじませます。生成時は自動適用のオン・オフと弱・中・強を選べます。画像編集では、服だけなどマスクで塗った範囲に適用できます。[生成時の設定](guides/QUICK_START.md#生成後に色ムラを整える)・[部分補正の手順](guides/QUICK_START.md#画像の一部だけ色ムラを整える)

- **生成結果を見比べて調整する：** 服や背景の明暗を変えたいときはFreeU V2、CFGを上げて色が濃くなりすぎたときはAPG、拡大後の細部を描き直したいときはHiWaveを試せます。[人物作例で見る生成オプション6種](guides/GENERATION_ADJUSTMENTS.md)では、SAG・ReGA・SSGも含めて、同じSeedで何が変わったかとモデル別の注意点を紹介します。

- **AI Chatで画像を作る：** 「青い花の水彩画を1枚」のように、PC上のAIやAPIで接続したAIに頼めます。画像の一部を塗って、その部分だけ描き直すように頼むこともできます。保存済みの動画や音楽も会話の中で開けます。
- **ほかの端末から使う：** 同じネットワークにつながっている別のPCやスマートフォン、タブレットから、Asteriaの全機能を使えます。初回はQRコードか登録用URLでブラウザーを登録します。生成などの処理は、Asteriaを起動しているPCで実行します。
- **普段のチャットから操作する：** MCP対応の外部AIクライアントを、自分のPCで起動したAsteriaにつなげます。MCP機能は本体に含まれます。共用サーバーへの登録や、自分でサーバーを開発する作業は不要です。Web版のチャットから使う場合だけ、認証付きの接続を別に用意します。

AI ChatとMCPで頼めるのは、画像の生成・編集、動画・音楽の生成、保存済み作品の確認などです。LoRA学習やモデルマージは、PCまたはLANの通常画面から行います。マージでは、レシピを先に保存しなくても、画面の設定で「マージを実行」できます。

最初の設定とそのまま使える依頼例は、[AI Chat・MCP・LAN接続の使い方](guides/ASSISTANT_MCP_LAN.md)を参照してください。

### V1.2.3の主な不具合修正

- **同じSeedでの画像生成：** SDXLで「Euler a」と「Automatic」を使うと、同じ設定でも初回と2回目以降で画像が変わることがありました。通常の画像生成とMerge XYZで、生成する順番によって各ステップのノイズ量が変わらないように修正しました。モデルを保存し直す必要はありません。
- **Merge XYZの候補画像：** SDXLで同じSeed・同じ設定を使っても、モデルを保存してから生成すると候補画像と違う絵になることがありました。候補の生成時にも、プロンプト内の位置を表すCLIP-Lの重みにマージ結果を反映するよう修正しました。保存済みのモデルはそのまま使えます。更新前の候補を比較し直すには、「XYZ事前確認を生成」をもう一度押してください。
- **Merge XYZの計算と保存：** 旧計算方式で候補を作るときも、モデルの保存時と同じ精度で計算します。SDXLで20個の層別重みを比較軸に指定した候補は、以前の履歴からもモデルとして保存できます。
- **生成履歴・ZIP：** 画像の保存後に履歴への登録だけが失敗した場合は、再起動後に同じ履歴へ戻ります。再生成せずに、元の画像と設定のJSONをZIPに書き出せます。
- **履歴からの設定復元：** 生成済みの画像がなくても、履歴のプロンプト・Seed・サイズを再利用できます。元のモデルが見つからない場合は、別の同名モデルに置き換えず、復元前の選択を保って知らせます。
- **画像編集・ControlNet：** 別々のフォルダーから同じ名前の制御画像やマスクを読み込んでも、取り違えなくなりました。inpaintで元の画像に合成できなかった場合は、未合成の画像を完成品と区別します。
- **Merge Studio：** Merge XYZに現在の生成設定や履歴を使ったときも、FreeU・SAGの指定を引き継ぎます。比較軸を変えると候補名も軸に合わせて変わり、自分で入力した名前はそのまま残ります。
- **Media：** 501件以上をまとめて選んでも、評価やフォルダー移動の対象が途中で切れなくなりました。一部だけ失敗したときは、どこまで反映されたかを確認できます。
- **LoRA学習：** 学習が終わった直後に停止を押しても、完了した履歴が「中止」に変わることはありません。データセットのキャプションを保存しても、編集中の書き出し設定は残ります。
- **動画・音楽：** Libraryの「Videoで使う」で選んだ画像を正しく渡します。音楽を履歴から再生成したときは、手動で選んだモデルや、0に設定した値を引き継ぎます。
- **Discord：** `/generate` で別のモデルを選んでも、公開時の既定モデルが使われる問題を修正しました。添付用のPNGを作る際に、パレット画像の色や透明度が失われる問題も修正しました。

### V1.2.2.2の修正

- 設定の「参照」で、Windows標準の選択画面を開きます。開けなかった場合は設定画面に案内を表示し、Asteria独自の選択画面には切り替えません。
- 起動後にMerge Studioを開いたとき、選んだモデルファミリーに関係のないモデルの検査を待たずに、使用できる候補を表示します。

### V1.2.2.1の修正

- 初回起動時などに、Pythonの警告だけでWindows PowerShellの起動処理が止まる問題を修正しました。実際のエラーは引き続き検出します。
- GTX 1060などの旧世代GPUにはPyTorchのCUDA 12.6版を自動選択します。現在のGPU向けCUDA 12.8版は維持します。
- 旧世代GPU向けの導入は、全モデルや全機能の動作を保証するものではありません。利用できるモデルや解像度は、GPUの世代とメモリ容量によって変わります。

### V1.2.2の変更

- Generateは画像を左、プロンプトと生成操作を右に配置しました。モデル設定と生成設定は必要なときに開けます。適用中のLoRAとPrompt Chainも確認できます。
- 画像の再利用・処理ボタンを「結果情報」にまとめ、Eagleの送信先は一行から開く形にしました。
- 生成設定ではHiresなどの調整を先に表示し、工程画像などの保存設定は「保存・記録」から開けます。履歴は画像とプロンプトの冒頭を表示し、操作・全文・メモを展開して確認できます。
- LoRAを使わないときの表示をコンパクトにし、結果情報には生成時に保存されたモデルと日時を表示します。記録のない値は推測して補いません。
- Editはキャンバスを広く使える配置に変更し、道具と入力画像の切り替えを縦にまとめました。
- Krea 2 TurboとMOSS-Image SFTの通常の画像生成とLoRA適用に対応しました。専用モデルを追加すると、ControlNet欄からKrea 2の深度制御、MOSS-Imageの深度・色領域制御も使えます。[画像制御の手順](guides/NATIVE_IMAGE_CONTROL.md)を参照してください。新モデルでのHires、ADetailer、参照画像編集はV1.2.2時点の対応範囲には含まれていません。
- 管理するComfyUIを固定0.43.0へ更新します。MOSSの軽量構成はINT8生成モデル・W4A8 encoder・small VAEを使います。必要メモリや処理時間は環境によって異なります。
- SDXLのLoRA学習は、Asteriaの再起動後も正常終了を確認できれば、既存ファイルを上書きせずに結果を保存します。終了を確認できない場合や学習を中止した場合は、残っているファイルの場所を学習履歴で確認できます。
- Anima 2.9B／3.8Bでも、対応する一部の層だけを調整するLoRAを変換せずに使えます。実際に世代間の変換が必要な場合は、対応する変換設定を使います。
- プロンプトに書いたLoRAも比較生成で選べます。比較する強度とSeedが、実際の生成に反映されます。
- Krea 2とMOSS-Imageのモデル・テキストエンコーダー・VAEは、対応する構造であれば手持ちのファイルも選べます。アプリから取得するファイルは、引き続きハッシュを照合します。
- SDXLのマージで標準的な20値のMBWを使えます。モデルを切り替えても、元のモデルに戻すと編集中の生成設定を再表示します。

### V1.2.1.4から引き継いだ修正

- SDXLで、プロンプトに書いたLoRAの強度と、LoRA設定で選んだ層ごとの重みを併用できます。例えば、`<lora:名前:0.8>` を書いた場合も、同じLoRAの層設定を保ったまま強度0.8が反映されます。
- プロンプトに書いたLoRAが設定欄にも表示されます。そこで強度や層を変更すると、タグの指定も更新されます。同じLoRAは二重に適用されません。

### V1.2.1.3から引き継いだ修正

- Anima 1.0で、Kohya形式や一部の層だけを調整するLoRAを選ぶと生成が止まる問題を修正しました。対応するLoRAは変換や再取得なしで使えます。
- SDXLで「LoRA tokenを挿入」を使い、`<lora:名前:2.0:0.6>` のように強さが2つ入ったタグをプロンプトに追加すると、LoRAが反映されない問題を修正しました。
- 外部のWebサイトからローカルAPIを操作する要求を拒否し、ダウンロードが許可された保存先の外へ書き込まれないようにしました。

### V1.2.1.2の修正

- VAE内蔵のSDXL Checkpointは、別のVAEファイルを選ばずに生成できます。Anima／Fluxでは必要なVAEを引き続き選んでください。

- Animaを含む各モデルで、強調・弱調などのプロンプト記法を入力できます。Asteriaで処理しない記法は原文のまま生成エンジンへ渡します。入力できることと、狙った効果が得られることは別です。
- Steps、CFG、画像サイズ、batch数などに設けていたAsteria独自の上限を撤去しました。大きな値ほど処理時間やメモリが必要です。生成エンジン側の対応範囲や、実ファイル・入力形式の確認は維持します。
- Anima／FluxのHires専用プロンプト、AnimaのHires専用ネガティブを二段目へ反映します。Animaの別モデルをフォルダー名だけで拒否しません。
- 「マスク部分のみ」をSDXL・Anima・Fluxの既存inpaint経路へ接続し、Hires・タイルとの併用にも対応します。実行できない機能はモデルに応じて非表示にし、切り替え前の非対応設定を送信しません。

### V1.2.1.1の修正

スターターパックや不足モデルの導入後、生成画面のモデル一覧と選択が更新されず、すぐに生成できない場合がある不具合を修正しました。導入完了後は、現在開いているモデルプロファイルの一覧と選択を読み直します。

V1.2.1のAnima派生モデル対応も含みます。新しい生成モデルへの対応や画面の再設計は含みません。

### V1.2.1の修正

Animaの派生モデルを追加しても、モデル一覧に表示されない・選択を反映できない不具合を修正しました。重み名の保存形式が異なるモデルも、対応するAnimaの構造を確認して認識します。モデルファイルの変換や再取得は不要です。更新後にモデル一覧を更新し、使用するモデルを選び直してください。

V1.2.1はこの不具合への修正版です。新しい生成モデルへの対応や画面の再設計は含みません。

### V1.2.0の使いやすさの改善

- GenerateとMergeに「モデルを検索」を追加しました。名前やフォルダー名で候補を絞り込み、選択中のモデルは検索語を変えても保持します。
- Mergeはモデル・計算方式、詳細調整、候補比較、レシピ保存の順に操作できます。PCの通常幅では、右上の実行ボタンは設定や履歴をスクロールしても表示されたままです。
- Prompt ChainのカードをLoRAと同じサイズへそろえ、長い名称は省略表示にしました。保存プロンプトの2カラム選択欄のずれも修正しました。

![マージ画面。中央でモデルと計算方法を選び、右側で保存方法を指定します。](guides/images/merge-dark-ja.jpg)

詳しい操作は[クイックスタート](guides/QUICK_START.md)を参照してください。自動リピートの終了条件は、初期値がすべて`0`（上限なし）です。以前に保存した条件は引き継ぐため、連続生成の前に確認してください。

### 主な機能

やりたいことに合わせて、各機能の操作ガイドを参照してください。

| やりたいこと | 主な機能・操作ガイド |
|---|---|
| 画像を生成・編集する | txt2img、img2img、inpaint、Hires.fix、ControlNet、Detailer、Topaz。[クイックスタート](guides/QUICK_START.md) |
| プロンプトや生成条件を比べる | AIプロンプト作成、保存プロンプト、生成に使ったプロンプト、プロンプトの比較生成、ワイルドカードの部分固定、途中状態からの分岐。[制作支援](guides/CREATIVE_WORKFLOWS.md) |
| 結果を確認・整理する | 画像・動画・音声のMedia、体の部位を検出・選択、再生成条件の比較。[メディア管理](guides/MEDIA_LIBRARY.md)／[完成画像の身体チェック](guides/IMAGE_CHECK.md) |
| 動画や音楽を作る | MiniMax H3の5タスクとSequence、MiniMax-Music3のVocal／Instrumental。[動画](guides/VIDEO_STUDIO.md)／[音楽](guides/MUSIC_STUDIO.md) |
| LoRA学習・モデル合成を行う | 学習素材の確認、LoRAの学習・実用テスト、Merge XYZ、Moment Weave／Log Weave／Dual Residual |
| 自分の制作環境を整える | 外部モデルライブラリ、Discord連携、[拡張機能](guides/EXTENSIONS.md)、Light／Dark／System、Anima 2.9B／3.8B対応 |

<details>
<summary>機能ごとの詳しい説明を開く</summary>

- **画像を作る・整える**: txt2img／img2imgで新規画像を作ったり、元画像を変換したりできます。Hires.fix、ControlNet、Detailer、Topaz Photo AI連携で仕上がりも調整できます。
- **画像・動画・音声を管理する**: マスクや切り抜きで編集した結果をMediaに保存し、画像・動画・音声の再生、比較、評価、タグ付けまで続けて行えます。
- **体の部位を見比べて編集する**: 「体の部位を検出・選択」で、選んだ部位の矩形候補を確認・修正・除外できます。SAMがある場合だけ実マスクを作り、既存の画像編集へ渡せます。複数画像の同じ部位も並べて確認できます。人体異常や人物所属を自動判定する機能ではありません。
- **再生成の条件差を調べる**: 生成設定の復元・比較の「生成時の数値を比較」で、資産、実入力、Seed、記録されたsigmaや初期ノイズの指紋を比較できます。過去に保存していない値は「未記録」と表示します。同Seedでも完成画像の画素一致は保証しません。
- **Video Studioで動画を仕上げる**: MiniMax H3のText、Image、First / Last Frame、Reference / Video Edit、Sequenceを使い分けられます。Sequenceでは各クリップを確認してから続行または連結するため、採用した部分を保ったまま完成させられます。
- **Music Studioで曲を作る**: MiniMax-Music3でVocalまたはInstrumentalを選び、用途に合う新しい曲を生成できます。
- **設定を再利用する**: Prompt Chain、ワイルドカード、Embedding、LoRA、生成プリセットを組み合わせ、PNG／JPEG／WebPからプロンプトや対応する生成設定を読み込んで次の生成に使えます。
- **プロンプトを分けて入力する**: ポジティブプロンプトをベース、キャラクター、詳細の三つに分け、表示名と並び順を用途に合わせて変更できます。生成時は指定した順に一つのプロンプトへまとめ、履歴、生成プリセット、画像のメタデータからも同じ構成を復元できます。
- **プロンプトを整える**: 選択した文字の重みをCtrl＋↑／↓で調整し、記法メニューから強調、弱化、数値指定、候補、段階切り替え、交互切り替え、AND、BREAKを入力できます。AIプロンプト支援では、用途に合わせて標準、Anima、Illustrious、Danbooruタグへ変換を選べます。
- **LoRAを学習する**: 学習画像とキャプションを用意して学習を実行し、完成したモデルをモデル一覧から選べる状態にします。
- **モデルを組み合わせる**: Merge StudioでCheckpointやLoRAの条件を比べ、Weight sum、MBW、Merge XYZから方式を選択できます。Moment Weave、Log Weave、Dual Residualは違いを見ながら合成するためのAsteria独自方式です。
- **作業を追いかける**: Light／Dark／Systemを切り替え、別画面へ移動しても進行状況を確認し、必要なら取消・再試行できます。
- **手持ちのモデルを共有する**: 外部モデルライブラリを登録すれば、Asteria／ComfyUI／Forge系の保管先を移動せずに利用できます。
- **外部から生成する**: Generateで公開した設定だけをDiscordの許可したサーバーやチャンネルから実行できます。
- **機能を拡張する**: Extensionsでカタログ、URL／GitHub、ローカルZIP、拡張機能フォルダーを選び、Asteriaの画面や操作を追加できます。Safe Modeなら起動を妨げる拡張機能を止めて復旧できます。

</details>

### 画面の選び方とPrompt Chain

左メニューから、画像を作るときは **Generate**、画像を編集するときは **Edit**、AIに頼むときは **AI Chat**、保存した作品やモデルを探すときは **Media** を開きます。

**Generate → プロンプト作成ツール → Prompt Chain** では、人物・衣装・背景などのプロンプトを選んでつなぎ、生成に使う順番を変えられます。入力欄に文章を挿入して書き換えたいときは「保存プロンプト」を使います。[並べ替えの例を見る](guides/CREATIVE_WORKFLOWS.md#prompt-chain)

### Asteria Hybridで2つのSamplerを使い分ける

**Generate → 生成設定を開く** で、Samplerに **Asteria Hybrid** を選びます。初期設定はEulerからDPM++ 2Mへ徐々に切り替わるカーブです。Schedulerは別に選べます。

グラフの下の「カーブの詳細を開く」を押すと、点を追加してドラッグできます。横軸は生成の進み具合、縦軸は100%側のSamplerの割合です。山型など、途中で配分が戻るカーブでは、グラフの下に始点・終点ではなく縦軸の0%側と100%側を表示します。

![混合カーブの編集画面。序盤はEulerを使い、中盤からDPM++ 2Mの割合を増やします。](guides/images/hybrid-dark-ja.jpg)

- **始点と終点を入れ替え**：カーブの形を変えずに、EulerとDPM++ 2Mの順番を入れ替えます。初期設定ならDPM++ 2MからEulerへ切り替わります。
- **カーブを上下反転**：Samplerの割り当てはそのままです。例えばDPM++ 2Mの割合が25%だった位置では75%になります。

あとで使うカーブは「名前を付けて保存」で登録します。次の生成に反映するには「適用」を押します。違いを見たいときは、SeedとSchedulerを固定して「XYZプロット」で複数のカーブを比べてみてください。

### マージでモデルを調整し、結果を比べる

- **Adjust**：「マージ」で「Adjust」タブを開きます。別のモデルを混ぜずに、明るさや描き込みなどを調整できます。「保存済みレシピと比較」で14項目の設定の違いを確認できます。
  - 「追加」では光（出力層 3・4）、影（出力層 5）、輪郭（出力層 8）を個別に調整できます。例えば、線をくっきりさせたいときは、同じSeedで「輪郭」だけを0、+1と変えて比べてみてください。+1はその層の重みとバイアスを1%増やす設定です。画像の明るさが1%増すわけではありません。モデルやSeedによっては、色や構図も変わります。
- **層ごとの変化**：前回と今回の計算モードがそれぞれtensorかtensor2なら、前回置き換えた範囲と今回の範囲がどこで重なるかをグラフで確認できます。
- **候補スタジオ**：XYZで条件が重なる候補は、1枚の画像を共有します。候補ごとに生成したいときは「重複も生成する」をオンにします。
- **保存済み出力を比較**：候補の画像と、保存したモデルを使って同じ条件で生成した画像を重ねます。境界線を動かすと、同じ位置の細部を見比べられます。

### 更新履歴

<details>
<summary>V1.2.0と以前のバージョンの変更を開く</summary>

#### V1.2.0

- 描写位置を指定する配置機能を対象から外しました。項目別入力は文章を整理する機能として残り、各欄の文章を指定した順に結合します。欄ごとに描写位置を指定する機能ではありません。
- Video Studioでは、Text、Image、First / Last Frame、Reference / Video Edit、Sequenceの5タスクから目的に合う動画作成を選べます。使用するモデルや構成、Steps、Sampler、Schedulerなどを選び、生成後に結果を確認してからアップスケールできます。Sequenceではクリップをプレビューし、**このクリップを再試行**、**採用して次へ**、**採用して完成**から次の操作を選びます。最後の連結だけ失敗したときは、採用済みクリップを作り直さず再試行できます。
- Music Studioでは、VocalとInstrumentalを別々に下書きし、モデル構成、Steps、Sampler、Scheduler、曲の長さ、Seedなどを選べます。MiniMax-Music3の処理が失敗しても有料APIへ切り替わりません。
- Generateでは、ポジティブプロンプトを「まとめて入力」と「項目別に入力」から選べます。項目別入力では、ベース、キャラクター、詳細の表示名と並び順を変更できます。生成時は項目の間へ区切りを補って一つのプロンプトにまとめ、履歴、生成プリセット、画像のメタデータからも同じ構成を復元できます。
- Generateでは、選択した文字の重みをCtrl＋↑／↓で0.1ずつ調整できます。記法メニューから強調、弱化、数値指定、候補、段階切り替え、交互切り替え、AND、BREAKを入力できます。
- 自動リピートの進行確認を修正しました。進行通知が途切れた場合は同じ生成の状態を確認し直します。履歴の読み込み待ちで次の生成を止めず、生成自体が失敗した場合は理由を表示して停止します。
- 自動生成に最大試行枚数、最大時間、合格枚数の終了条件を追加しました。失敗や不合格も試行枚数に含め、終了時は理由を表示します。
- 生成に使ったプロンプトで、ワイルドカードの展開、重み、記法、実際に使ったモデルへの入力を確認できます。プロンプトの比較生成では一つの変更を同じSeedで比べ、条件名を隠して好みを選べます。ワイルドカードは髪色など一部の選択だけを固定できます。
- 「AIプロンプト作成」で場面の説明からプロンプト案を作れます。「保存プロンプト」ではよく使う文章を保存・追加でき、「AIで矛盾確認」では意味の食い違いの候補を調べられます。提案は確認してから適用し、入力文を勝手に書き換えません。
- HiresやDetailerの前後の画像、生成過程の動画・GIF、生成途中の状態を任意で保存できます。対応する生成では、保存した途中状態から文章や条件を変えて別の候補を作れます。
- Mediaで条件への一致やシリーズ内の変化を確認し、判定を訂正できます。生成設定の復元・比較では、保存した設定と現在のモデルの違いを確認して再利用できます。画像対応AIの判定には見逃しや誤判定があります。
- 体の部位を検出・選択、SAMで作成したマスクの編集転送、2〜32画像の同種部位比較を追加しました。検出とマスク作成は利用者が実行したときだけ動き、モデルは標準セットアップで取得します。
- 通常生成でも、実際に使ったsigma列、初期ノイズと入力latentの指紋、計算先を小さな記録として残します。生成設定の復元・比較で確認でき、未記録の過去値は推測しません。通常の生成計算は変えません。
- LoRA学習用の画像とcaptionを点検し、学習後は服・背景・ポーズを変えた生成で効果を比べられます。AIの注釈候補は確認用であり、勝手にcaptionを変更したり学習を始めたりしません。
- 生成時に語句の参照範囲を記録し、手直しして部分編集へ渡せます。範囲は正確な部位の輪郭ではありません。複数人のポーズは一つの制御画像として編集できますが、AnimaのLLLiteではポーズへの追従を保証しません。
- 完成画像の身体チェックを追加しました。生成・補正を終えた完成画像を、保存前に画像対応AIで一回確認し、不合格画像を保存するか選べます。Settingsでは履歴の画像を選び、設定を保存する前に判定を試せます。AIには見逃しや誤判定があり、独自の人体判定器は現在選べません。[操作と制約](guides/IMAGE_CHECK.md)を確認してください。
- AIプロンプト支援では、用途に合わせて標準、Anima、Illustrious、Danbooruタグへ変換を選べます。OpenAI互換の接続先では、利用できるモデルの一覧を取得して選べます。
- Settingsに「生成時のRAM使用量を抑える」を追加しました。大きな動画や連続生成でRAMが不足する場合に選べます。単発生成は遅くなる場合があり、変更はAsteriaの次回起動時に反映されます。
- Mediaでは画像・動画・音声をまとめて扱えます。動画をVideo Studioへ渡し、音楽は設定だけを引き継いで作り直せます。
- Extensionsではカタログ、URL／GitHub、ローカルZIP、手動フォルダーを選べます。標準拡張はAsteriaが許可した機能だけを利用します。フルアクセス拡張はAsteriaと同じ利用者権限でコードを実行します。更新、元に戻す、無効化、Safe Modeからの復旧は明示操作と再起動で反映されます。
- AsteriaがAnima 2.9B（40ブロック）とAnima 3.8B（52ブロック）を見分け、画像生成とMerge Studioで必要な選択肢を表示します。MBWでは、既存の全プリセットを各ブロック構成に合わせて選べます。
- Anima 2.9B／3.8Bでは、LLLiteが生成結果に作用することを確認しています。ただし、現在の位置や構図の制御は実験段階です。狙った位置や構図を保証するものではないため、強さと範囲を調整しながら結果を確認してください。
- 旧28ブロックAnima向けLoRAは、Anima 2.9Bで使えるように再配置できます。Anima 3.8Bでは結果をまだ確認できないため、自動変換しません。
- AnimaではQwen2D-Anime VAEも選べます。必要な読み込み機能はAsteriaに含まれるため、別の拡張機能を追加する必要はありません。
- Merge StudioではMoment Weave、Log Weave、Dual Residualを、Weight sumでモデルを組み合わせる際の計算方法として選べます。MBWの部位別設定やMerge XYZの比較にも使えます。
- 詳しい操作方法は[制作支援](guides/CREATIVE_WORKFLOWS.md)、[完成画像の身体チェック](guides/IMAGE_CHECK.md)、[Extensions](guides/EXTENSIONS.md)、[Video Studio](guides/VIDEO_STUDIO.md)、[Music Studio](guides/MUSIC_STUDIO.md)、[Media](guides/MEDIA_LIBRARY.md)を参照してください。

#### V1.1.2

- 管理対象ZIPの一時展開パスを、Asteriaの`temp/`内に作る短いフォルダーへ変更しました。従来は配置先より展開中だけパスが長くなる問題があり、ControlNet用コンポーネントなどを導入できない場合がありました。
- 最終的な配置先のパスが長すぎる場合は、`setup_path_too_long`とともに原因と対処方法を表示します。Asteriaを`D:\Asteria`などの短いパスへ移動してから、`Repair-Asteria.cmd`を実行してください。
- Settingsから導入や修復を行った場合も、パスが長すぎる状態と、以前のコンポーネントを復元できない状態を区別して案内します。修復の前に生成環境を停止した場合は、修復に失敗しても再起動を試みます。
- `.cmd`から起動した場合も、配布ファイルのSHA-256を確実に検証します。

#### V1.1.1

- Asteriaの配置先に空白を含むフォルダーを選んだ場合でも、正常に起動できるよう修正しました。

#### V1.1.0

- 長時間の処理は画面を移動しても状態が残り、進行状況の確認、取消、再試行、復旧結果の確認まで行えます。
- ダウンロードが中断しても続きから再開でき、バックアップ／復元や管理対象更新ではデータを保護できます。
- Light／Dark／Systemを選び、どの画面でも共通の処理状況を確認できます。
- 外部モデルライブラリを登録すると、元のモデルファイルを移動せずに安定して参照できます。
- Windows標準のファイル／フォルダー選択で場所を選べます。外部モデルライブラリは構成とモデル数を自動判定するため、初回登録で内部形式や数値優先度を入力する必要がありません。
- Merge StudioではSLERP、NuSLERP、Nearswapも選べます。Weight sum、MBW、Merge XYZで合成結果を比べるときに利用できます。
- Generate設定を明示的に公開すると、許可範囲、進行表示、取消、混雑制御、配送失敗時の復旧案内を備えたDiscord生成を利用できます。
- Settingsの「診断」では、秘匿情報やプロンプト、絶対パス、プロセス詳細を含めずに状況を共有できます。安全に復旧できる実行環境は、同じ画面から再起動できます。
- 診断の警告から次の対応を確認でき、Discord設定では各IDの取得場所と使い方を確認できます。
- Lightテーマのガイド、詳細カード、XYZ、AIプロンプト支援などを読みやすくし、再訪時には読み込み済みデータを再利用します。
- 画像ライブラリへ戻った時は、表示中の一覧を残したまま最新72件だけを確認するようにしました。新しい生成画像をすぐ確認でき、更新に失敗しても現在の一覧は消えません。
- Windows標準の参照画面を開いている間は、アプリ内の参照画面が重ならず、選択操作に集中できます。
- PNG／JPEG／WebPを選び、Asteria、A1111／Forge、一般的なComfyUIのメタデータを確認して再利用できます。画像のプロンプトだけ、現在のSeedを変えずに生成設定、画像入力、Seedだけを個別に適用でき、適用だけでは生成を開始しません。
- 壊れた値や極端に大きい画像メタデータも安全に部分表示でき、同じ画像入力の重複登録を防ぎます。
- 全画面の配色と面の区切りを整理し、通常／実行／選択／削除操作を見分けやすくしました。Light／Dark／Systemのどれでも読みやすく、画面構成と操作順はそのまま使えます。
- 操作できる場所と入力・作業の面を見分けやすく整理し、文字と余白も読みやすくしました。必要な操作や別レイヤーだけに控えめな奥行きを付けています。
- 閉じる操作を×アイコンへ統一し、Libraryのフォルダー列、画像一覧のスクロール境界、狭い画面でのEdit／Library／Mergeの配置を使いやすくしました。
- Asteriaのロゴとテーマ対応のアイコンを整え、小さい表示でも判別しやすくしました。閉じるアイコンを中央に置き、AIプロンプト支援／履歴の余白とMerge履歴列の横スクロールを改善しました。
- 操作できる行やボタンだけが反応するように整理し、閉じる操作や履歴の確認を迷わず行えます。
- 英数字と日本語の書体を整え、日本語ラベルや見出しが不自然に一字だけ折り返されないよう、ボタンや隣接操作を単位として表示します。
- Libraryの前後移動でプレビューが意図せず閉じず、Generateを含むボタン文字も縦に揃います。狭い画面でも履歴や長い文字列を横スクロールせず確認できます。

#### V1.0.4

- 手持ちのCheckpointやVAEを設定している場合に、スターターパック不足の警告が残る問題を修正しました。
- 生成画像とは別に、中間PNGが`outputs/`へ残る問題を修正しました。
- 生成結果と履歴で、画像の生成時間を確認できるようにしました。
- LoRAと同じ名前の画像をサムネイルとして表示できるようにしました。ジャンクションやシンボリックリンクで共有しているLoRAにも対応します。
- SettingsにRuntime Monitorを追加しました。次回起動時に別ウィンドウで生成ログを確認でき、Monitorを閉じてもAsteria本体は終了しません。
- 生成結果や履歴から、選択した画像のSeedだけを現在の生成設定へ適用できるようにしました。

#### V1.0.3以前

- **V1.0.3** — LibraryとEditの長期利用・データ保護、Generate／Merge XYZ、Topaz／Eagle連携、モデル参照と操作UIを強化しました。
- **V1.0.2** — Generateのモデル一覧キャッシュ、Generation Preset、Prompt & Assets、画面を移動したときの更新処理を改善しました。
- **V1.0.1** — Merge XYZ、Windowsのリンク経由モデル、Portable版の初期設定と修復を強化しました。
- **V1.0.0** — Windows Portable初回公開版です。

</details>

### 必要最低限のスペックと動作環境

- 64-bit版Windows 10またはWindows 11
- x64 CPU
- CUDA対応のNVIDIA GPU
- NVIDIAドライバー 570.65以上
- インターネット接続
- 展開先への書き込み権限
- 初回取得、追加するモデル、生成画像を保存できる空き容量

AMD／Intel GPUとCPUのみの実行には対応していません。macOSとLinuxもV1.2.0では未対応です。

必要なGPUメモリとシステムメモリは、モデル、生成解像度、LoRA学習などの作業で変わります。高解像度生成や学習を始める前に、余裕のあるメモリを確保してください。

V1.2.2.1以降は、CUDAが最初に使用するGPUに合わせてPyTorchを導入します。Maxwell・Pascal・Volta世代はCUDA 12.6版、それ以降はCUDA 12.8版を使います。GPUドライバーやCUDA ToolkitをAsteriaが交換するわけではありません。GTX 1060 6GBのようにメモリが少ない環境では、まず一枚ずつ、低い解像度で、HiresやDetailerなどを外して試してください。起動できても、選んだモデルがメモリに収まるとは限りません。

### インストール方法

1. ZIPを完全に展開します。十分な空き容量がある書き込み可能なフォルダーを選び、ZIP内から直接起動しないでください。展開したフォルダーがAsteriaの作業場所になります。
2. 展開先にある`Start-Asteria.cmd`をダブルクリックして、セットアップを始めます。
3. 初回セットアップでは、Python、Node.js、ComfyUI、必要なパッケージ、カスタムノード、機能用データを取得して検証します。CMDウィンドウは、完了またはエラーが表示されるまで閉じないでください。
4. 必須セットアップが完了すると、Asteriaがブラウザーで開きます。
5. 画像生成モデルが必要な場合は、AsteriaのSettingsから「起動準備」を開きます。SDXL、Anima、両方、または「モデルなしで続行」を選んでください。

Windowsへ事前にインストールする必要があるのは、対応するNVIDIAドライバーです。CUDA Toolkit、Python、Node.js、ComfyUIを個別に導入する必要はありません。

初回取得には時間がかかり、機能用データだけでも数十GBになる場合があります。開始前に画面で取得量と空き容量を確認してください。中断しても検証済みのファイルは次回に再利用されます。

SDXL／Animaスターターパックは必須ではありません。CMDで行う必須セットアップには含まれず、Asteria起動後に選択した場合だけ取得されます。両方をスキップした場合は、手持ちのモデルを追加して使用します。Animaスターターパックの取得には、画面に表示される非商用ライセンスへの同意が必要です。

### 起動方法

Asteriaを使い始めるときは、展開先の次のファイルを実行します。

`Start-Asteria.cmd`

起動後はブラウザーで作業できます。2回目以降は取得済みコンポーネントを確認し、変更がなければ再取得しません。ブラウザーのタブを閉じただけでは処理は終了しないため、終了時は必ず停止ファイルを使います。

作業を安全に終えるには、次のファイルを実行します。Asteriaが起動したPython、Node.js、ComfyUIも一緒に終了します。

`Stop-Asteria.cmd`

起動できない、または管理対象ファイルの不足・破損が疑われるときは、Asteriaを停止してから次のファイルを実行します。管理対象の実行環境を作り直し、必要な依存ファイルを確認・再取得します。設定・履歴・生成物と、外部モデルライブラリの原本は保持します。

`Repair-Asteria.cmd`

### モデルの追加

手持ちのモデルを使うには、展開先の`models/`へ追加します。SDXL／Animaスターターパックを後から取得せず、対応するモデルを自分で用意することもできます。

次のフォルダーは初回起動時に自動作成されます。モデルの種類に合う場所へ配置してください。

- Checkpoint: `models/checkpoints/`または`models/diffusion_models/`
- VAE: `models/vae/`
- テキストエンコーダー: `models/text_encoders/`
- LoRA: `models/loras/`
- Embedding: `models/embeddings/`
- ControlNet: `models/controlnet/`
- ADetailer／検出モデル: `models/adetailer/`または`models/bbox/`
- 領域分割モデル: `models/segm/`
- Upscaler: `models/upscalers/`

`sdxl`や`anima`などのサブフォルダーは任意です。配置後にSettingsの「モデルアセット」で一覧を更新すると、選択画面で使えるようになります。

SDXLスターターパックは、Checkpointを`models/checkpoints/sdxl/`、VAEを`models/vae/sdxl/`へ配置します。Animaスターターパックは、モデルを`models/checkpoints/anima/`、テキストエンコーダーを`models/text_encoders/anima/`、VAEを`models/vae/anima/`へ配置します。

#### 別の場所にあるモデルを共有する

モデルを別の場所に置いたまま使うには、Settingsの「外部モデルライブラリ」で共有`models`フォルダや既存のAsteria／ComfyUI／Forge系保管先を登録します。`StableDiffusion`／`Stable-diffusion`、`Lora`、`Embeddings`、`adetailer`、`bbox`、`segm`などを自動判定し、登録先のモデル本体は移動・削除しません。接続できない場所はオフラインになり、再接続後に再スキャンできます。

従来どおり、`models/`内のジャンクションまたはシンボリックリンクで共有することもできます。リンクを作る場合は、まず`Stop-Asteria.cmd`でAsteriaを終了してください。

Windowsで同じモデルを複数の場所から使うには、管理者権限を要求しにくいジャンクションが便利です。Asteriaを停止してから、コマンドプロンプトで次を実行します。

```bat
mklink /J "<Asteriaのモデル種別フォルダー内に作るリンク>" "<既存モデルフォルダー>"
```

たとえば、Checkpointの共有先として`models\checkpoints\my-library`を作成できます。`my-library`の名前は任意です。ディレクトリまたはファイルのシンボリックリンクも読み込めますが、WindowsのDeveloper Modeまたは管理者権限が必要になる場合があります。

リンク作成後にAsteriaを起動し、Settingsの「モデルアセット」で一覧を更新します。リンク先に接続できればモデルを選べます。接続できない場合は利用できず、Asteriaと`Repair-Asteria.cmd`はリンク先のモデルを移動、削除、修復しません。

`models/checkpoints`や`models/vae`など、スターターパックの取得先そのものをリンクにしないでください。モデルの読み込みはできても、安全上の理由からスターターパックの取得や修復が停止する場合があります。

### 主な保存場所

- `models/`: 手持ちのモデル、スターターパック、モデルへのリンク
- `data/`: 設定、生成履歴、プリセット、画像編集用データ、学習やマージの作業データ
- `data/outputs/`: 生成画像・動画・音声、編集結果、補正後の画像。Settingsで別の保存先へ変更できます
- `logs/`: 起動処理、ComfyUI、Asteria本体の診断ログ

既定では、これらはすべて展開フォルダー内に保存されます。作業中に`data/`やSettingsで指定した生成ファイルの保存先を移動すると履歴や結果を見失うため、停止後にだけ整理してください。

### Eagle連携

生成結果をEagleでも整理するには、Eagleを起動し、Settingsの「外部ツール」でURL、送信先フォルダー、「生成完了時にEagleへ自動送信」を保存します。以後、最終生成画像が自動送信されます。

Hires.fixなどの中間画像は自動送信の対象外です。Eagleへの送信に失敗しても画像生成は完了します。接続を直した後、ライブラリの履歴から手動で再送できます。

### Discord生成

Discordから使える生成を限定するには、Settingsの「Discord」でBot接続先と許可範囲を保存し、Generateの「Discordへ公開」で設定を公開します。公開後のGenerate変更は自動反映されないため、変更時は再公開してください。公開を解除するとDiscordから生成できません。

Botトークンは保存後に再表示されません。許可するサーバー、チャンネル、ユーザーを必要最小限にし、不要になった場合は公開を解除してトークンを削除してください。

### 拡張機能

機能を追加したいときは、左メニューのExtensionsでカタログ、URL／GitHub、ローカルZIP、または拡張機能フォルダーを選びます。導入、更新、無効化、元に戻す、削除は明示操作で行い、Asteriaを再起動すると結果が反映されます。更新は自動適用されません。

標準拡張は分離した画面で動き、Asteriaが許可した機能だけを利用します。フルアクセス拡張はAsteriaと同じ利用者権限でコードを実行できるため、確認画面で提供元と要求される権限を確認し、信頼できるものだけを導入してください。起動できない場合はSafe ModeでAsteria本体を起動し、問題の拡張機能を無効化または元に戻せます。

### 診断、バックアップ、復旧

起動や実行に問題があるときは、Settingsの「診断」で準備状況と次の対応を確認します。明示的に出力する診断レポートには、プロンプト、トークン、絶対パス、プロセス情報、生ログを含めません。完了済みの記録を整理し、Asteriaが管理する実行環境も再起動できます。

設定を戻したいときは、Settingsの「メンテナンス」で互換性情報を確認してバックアップを作成します。復元前に内容をプレビューし、明示確認してから実行します。更新や復元に失敗したらAsteriaを停止し、`Repair-Asteria.cmd`で必要なファイルを直します。

### よくある質問（簡易Q&A）

#### Q. `Start-Asteria.cmd`を実行してもブラウザーが開きません。

まずCMDウィンドウの最後のメッセージを確認します。初回セットアップ中なら閉じずに完了まで待ちます。

エラーならNVIDIAドライバー、空き容量、インターネット接続、セキュリティソフトの遮断を順に確認し、`Repair-Asteria.cmd`を実行します。必須セットアップ後の失敗は`logs/launcher/`も確認します。

#### Q. 初回ダウンロードが長い、または途中で止まりました。

CMDの通信エラーを確認し、停止している場合は`Start-Asteria.cmd`をもう一度実行します。検証済みのファイルは再利用され、不足分から続きます。

#### Q. 2回目以降もダウンロードされます。

不足、破損、または配布情報の変更が検出されたものだけを再取得します。同じ項目で止まる場合は、空き容量とセキュリティソフトを確認してから`Repair-Asteria.cmd`を実行します。

#### Q. 追加したモデルが一覧に表示されません。

モデルの種類に合うフォルダーへ置いたか確認し、Settingsの「モデルアセット」で一覧を更新します。リンクなら、リンク先のドライブやネットワークにも接続できることを確認します。

#### Q. `A stale launcher record must be stopped or repaired before starting.`と表示されます。

`Stop-Asteria.cmd`で残った処理を止め、`Start-Asteria.cmd`を再実行します。同じ表示が続く場合は`Repair-Asteria.cmd`で修復します。

#### Q. 展開したフォルダーを移動できますか。

`Stop-Asteria.cmd`でAsteriaを完全に終了し、処理が止まったことを確認してからフォルダー全体を移動します。起動中は移動しないでください。

### バックアップとアンインストール

設定や成果物を残すには、先に`Stop-Asteria.cmd`を実行してから`data/`と`models/`を保存します。Settingsで生成ファイルの保存先を`data/outputs/`以外へ変更している場合は、そのフォルダーも保存してください。問題調査用の記録も必要なら`logs/`を追加します。

ジャンクションやシンボリックリンクを使用している場合、`models/`のバックアップだけではリンク先の実ファイルを保存できないことがあります。外部モデルの保管先も別途バックアップしてください。

削除するには`Stop-Asteria.cmd`で終了し、Asteriaの展開フォルダーを削除します。設定、履歴、モデル、生成画像、ログも一緒に消えるため、必要なデータは先にバックアップしてください。

### ライセンスと第三者コンポーネント

Asteria本体の利用条件は`LICENSE`で確認できます。

取得する実行環境、パッケージ、カスタムノード、モデルの提供元、固定バージョン、ライセンスは、`release-manifest.yaml`、`runtime-dependencies.yaml`、`model-dependencies.yaml`、`notices/THIRD_PARTY_NOTICES.txt`で確認できます。スターターパックを含む第三者モデルには、各配布元の利用条件が適用されます。

### 謝辞

Qwen2D-Anime VAE対応では、Anzhc氏が公開している[anzhc-qwen2d-comfyui](https://github.com/Anzhc/anzhc-qwen2d-comfyui)を参考にしました。

---

## English

### Overview

Asteria is a Windows app for creating images, video and music locally. Create an image in **Generate**, refine it in **Edit**, or ask **AI Chat** to change part of it. Review and organize saved work in **Media**.

On first launch, Asteria downloads the components it needs to run. Choose the image, video or music models you want to use and install them separately.

![Generate in Dark mode: preview and history on the left, prompts and generation actions on the right](guides/images/generate-dark-ja.jpg)

Screenshots show the Japanese interface in Dark mode. Language and theme are selectable in Settings. See the illustrated [Quick start](guides/QUICK_START.md) for your first steps after launch.

### Get started

1. Check the [requirements](#minimum-requirements-and-supported-environment), then follow [installation and first-run setup](#installation).
2. [Add or share your own models](#adding-models), or select an optional starter pack after launch.
3. Use the illustrated [Quick start](guides/QUICK_START.md) to generate one image, select a result and edit a mask.
4. Use `Start-Asteria.cmd` to start and `Stop-Asteria.cmd` to finish. See [starting, stopping and repairing](#starting-asteria) for details.

> Spatial prompt placement is unavailable as of V1.2.0. You can still generate normally and split a positive prompt into base, character and detail sections. Reusing older placement settings restores the text to the corresponding fields, without restoring positions or modifying the original history or images.

### New ways to use Asteria in V1.2.4

- **Compare a new image with earlier results:** Asteria has a new look. In Generate, select a thumbnail below the preview to review an earlier image without replacing your current prompt or settings.
- **Make more room for editing:** Edit keeps mask controls beside the canvas. Maximize the canvas when you need a closer look at fine details.
- **Combine and reorder prompts:** Use Prompt Chain to arrange prompts for a person, clothing and background in the order you want. [Reorder prompts with Prompt Chain](guides/CREATIVE_WORKFLOWS.md#reorder-prompts-with-prompt-chain)
- **Blend two samplers during generation:** With Asteria Hybrid, you can start with Euler, increase the share of DPM++ 2M in the middle, then return to Euler for the final steps. Drag points on the graph and save the curve under a name. [Edit a blend curve](#blend-two-samplers-with-asteria-hybrid)
- **Adjust a single model:** In Merge, open the **Adjust** tab to change brightness, detail and other characteristics without mixing in a second model. Compare 14 settings with a saved recipe to see what changed. [Adjust and compare models](#adjust-and-compare-models-in-merge)
- **Compare a candidate with the saved model:** Overlay images generated with the same settings and drag the divider to inspect differences. Merge XYZ renders identical candidates once and shows the image for each match.

### Notable fixes in V1.2.4

- **External model folders:** Removing a folder from the library could fail while Asteria checked which models you already had. You can now remove it during the check. Files in the folder stay in place.
- **Saving a merge:** Fixed an issue that could prevent Asteria from restoring the original model or recipe if the save was interrupted.
- **Asteria Hybrid:** Holding the blend at 0% or 100% now produces the same result as using the corresponding sampler alone with the same settings. The curve list also reflects changes saved on another screen.

### New ways to use Asteria in V1.2.3

- **Find and use Hugging Face models:** Search by model name or URL in **Media → Models** and choose the file you want. Asteria checks FP8 and INT8 files separately, even for the same model. **Owned 1 / 4** means you have one of four eligible files. You can reuse a matching file in a registered external folder even if you renamed it. [Choose a model file](guides/QUICK_START.md#find-a-hugging-face-model-and-use-it)
- **Find and use Civitai models:** Open **Media → Models** to search Civitai.com or Civitai Red for checkpoints, LoRAs, embeddings, VAEs, ADetailer detectors, ControlNet models and upscalers. Pasting a model URL selects the site automatically. A matching file in a registered external folder shows as **Owned**, even if renamed. Download a missing file and select it for generation, or import just the available description, thumbnail and trigger words for a file you own. For account-required downloads, save one shared API key in **Settings → Integrations**. [From search to generation](guides/QUICK_START.md#find-a-civitai-model-and-use-it)
- **Remove a background:** Open **Edit → Source → Remove background**. Save a transparent PNG without replacing the original, or use the subject as an editing mask. [Cutout steps](guides/QUICK_START.md#remove-a-background)
- **Smooth small color variations:** Even out small shifts in hue across an otherwise uniform area of skin or fabric. Turn on smoothing after generation and choose Weak, Medium or Strong, or paint a mask in Edit to smooth only part of an existing image. [After generation](guides/QUICK_START.md#smooth-color-after-generation) · [Inside a mask](guides/QUICK_START.md#smooth-color-inside-a-mask)

- **Compare the effect on your image:** Try FreeU V2 for the balance of light and detail, APG when high CFG makes colors too intense, or HiWave for detail in an upscale. [Six generation options in portrait examples](guides/GENERATION_ADJUSTMENTS.md#english) also covers SAG, ReGA and SSG, with fixed-seed image pairs and model-specific caveats.

- **Create in a conversation:** Open AI Chat, connect a local AI or an API provider, and ask for one watercolor of blue flowers. Paint part of the resulting image to request an edit, or open saved video and music in the conversation.
- **Use another device:** Register a browser on another PC, phone or tablet on the same network using a QR code or registration URL. You get the full Asteria interface; the host PC runs the jobs.
- **Use your usual chat client:** Connect an external MCP client to your own running copy of Asteria. MCP is built in: there is no shared Asteria account to register and no server to build. An online chat service also needs an authenticated connection back to your PC.

AI Chat and MCP support image generation and editing, video and music generation, and retrieving saved work. Use the ordinary PC or LAN interface for LoRA training and model merging. In Merge, Run merge now uses the settings on screen without requiring you to save a recipe first.

See [AI Chat, MCP and LAN access](guides/ASSISTANT_MCP_LAN.md#english) for setup and sample requests.

### Notable fixes in V1.2.3

- **Generating with the same seed:** With Euler a and Automatic on SDXL, later images could differ from the first even with identical settings. In both regular generation and Merge XYZ, the noise schedule now stays consistent regardless of generation order. You don't need to save your models again.
- **Merge XYZ candidate images:** An SDXL preview could differ from an image generated with the saved model, even with the same seed and settings. Previews now use the merged CLIP-L position weights. You can keep using your saved models. To compare earlier candidates again, select **Generate pre-check XYZ** to generate new previews.
- **Merge XYZ calculations and saving:** Legacy calculations now use the same arithmetic precision for candidates and saved models. You can also save candidates from earlier runs that used 20 SDXL block weights on an axis.
- **Generation history and ZIP export:** If an image is saved but its history entry cannot be finalized, restarting Asteria restores the same entry. You can export the original image and its settings JSON without generating it again.
- **Restoring settings:** You can reuse the prompt, seed and dimensions even if the output image is gone. If the original model is missing, Asteria tells you and keeps your current selection rather than substituting a different model with the same name.
- **Edit and ControlNet:** Control images and masks with the same filename in different folders are no longer mixed up. If inpainting cannot composite the result onto the original image, Asteria distinguishes the uncomposited output from a finished image.
- **Merge Studio:** Merge XYZ keeps FreeU and SAG when using current settings or generation history. Changing a comparison axis updates the default candidate label without replacing a label you typed.
- **Media:** Ratings and folder moves apply to selections of 501 or more items without truncation. If only part of a selection succeeds, the result shows how many items were updated.
- **LoRA Training:** A stop request arriving just after training finishes no longer marks the completed run as cancelled. Saving a dataset caption also leaves your in-progress export settings intact.
- **Video and music:** The Library's “Use in Video” action passes the selected image. Regenerating music from history preserves manually selected models and settings set to zero.
- **Discord:** Choosing a model in `/generate` now overrides the published default. Preparing an attachment no longer loses the colors or transparency of an indexed PNG.

### V1.2.2.2 fixes

- Browse in Settings opens the standard Windows picker. If it cannot open, Settings explains what to do instead of opening Asteria's own picker.
- When Merge Studio opens after startup, it shows available models without waiting for checks unrelated to the selected model family.

### V1.2.2.1 fixes

- Fixed Windows PowerShell startup stopping on a Python warning, including during first launch. Actual failures are still detected.
- Setup automatically selects the CUDA 12.6 build of PyTorch for older GPUs such as the GTX 1060. The CUDA 12.8 build remains the default for newer GPUs.
- The older-GPU setup path does not guarantee support for every model or feature. Available models and resolutions depend on GPU architecture and memory capacity.

### Changes in V1.2.2

- Generate now places the image on the left and prompts and generation actions on the right. Open model and generation settings when needed, and review active LoRAs and the current Prompt Chain in place.
- Image reuse and processing actions are grouped under Result information. The Eagle destination expands from a single line.
- Generation settings show Hires and other adjustments before the optional Saving and recording section. History shows an image and prompt excerpt; expand an entry for actions, the full prompt and notes.
- The empty LoRA summary takes less space. Result information uses the model and date saved with the generation, without guessing values missing from the record.
- Edit provides more canvas space, with tools and input-image switching arranged vertically.
- Added text-to-image generation and LoRA support for Krea 2 Turbo and MOSS-Image SFT. Optional control models enable Krea 2 depth guidance and MOSS-Image depth/color-region guidance through the ControlNet panel. See [image-control instructions](guides/NATIVE_IMAGE_CONTROL.md#english). Hires, ADetailer and reference-image editing for these new models were not part of V1.2.2.
- The managed ComfyUI is pinned to 0.43.0. The lightweight MOSS configuration uses an INT8 diffusion model, W4A8 encoder and small VAE. Memory requirements and processing time depend on the environment.
- After Asteria restarts, SDXL LoRA training saves the result without replacing existing files if it can confirm that training finished successfully. If completion cannot be confirmed or training was stopped, the run shows where to find any remaining files.
- Compatible LoRAs that adjust only some layers also work with Anima 2.9B and 3.8B without conversion. Use the supported conversion settings when mapping between generations is required.
- LoRAs written in the prompt can be selected for comparison generation. The requested strengths and Seeds are used for the comparison.
- Krea 2 and MOSS-Image can use local models, text encoders and VAEs with compatible structures. Managed downloads still undergo file-hash verification.
- SDXL merging accepts standard 20-value MBW lists. Switching back to a model profile restores the generation settings you were editing for it.

### Fixes carried over from V1.2.1.4

- In SDXL, a LoRA strength written in the prompt now works with the layer weights selected in LoRA settings. For example, `<lora:name:0.8>` applies strength 0.8 without discarding the layer settings for that LoRA.
- LoRAs written in the prompt also appear in LoRA settings. Changing the strength or layer weights there updates the tag. A LoRA is not applied twice.

### Fixes carried over from V1.2.1.3

- Fixed Anima 1.0 generation failing with Kohya-format LoRAs and LoRAs that adjust only some layers. Compatible files do not need to be converted or downloaded again.
- Fixed SDXL ignoring a LoRA when the prompt included a tag with two strengths, such as `<lora:name:2.0:0.6>`, added with **Insert LoRA token**.
- Blocked requests from external websites to the local API and prevented downloads from writing outside their permitted destinations.

### V1.2.1.2 fixes

- SDXL checkpoints with an embedded VAE no longer require a separate VAE file. Anima and Flux still require their compatible VAE.

- Prompt notation, including emphasis and de-emphasis, can be entered for Anima and other models. Notation that Asteria does not process is passed to the generation engine unchanged. Acceptance does not guarantee the intended effect.
- Removed Asteria-only ceilings on steps, CFG, image dimensions and batch counts. Large values require more time and memory. Engine constraints, valid input formats and actual asset checks still apply.
- Hires uses its separate positive prompt for Anima and Flux, and its separate negative prompt for Anima. Anima Hires model selection no longer depends on a folder-name prefix.
- Connected Only masked to the existing SDXL, Anima and Flux inpaint paths, including Hires and Tiling. Inapplicable controls are hidden, and old incompatible settings are excluded from new requests after a model switch.

### V1.2.1.1 fix

Fixed stale model lists and selections after installing a starter pack or a missing model, which could prevent generation immediately after setup. On completion, Asteria refreshes the catalog and selections for the currently active model profile.

This release also includes the V1.2.1 Anima fine-tune fix. It does not add new model families or the planned interface redesign.

### V1.2.1 fix

Fixed an issue where added Anima fine-tunes could be missing from the model list or fail to apply. Supported Anima structures are now recognized across common weight-key namespaces. There is no need to convert or download your model again. After updating Asteria, refresh the model list and select the model you want to use.

V1.2.1 is a focused bug-fix release. It does not include new model families or the planned interface redesign.

### Usability improvements in V1.2.0

- Generate and Merge now include Search models. Filter by model or folder name without changing the selected model when you edit the search.
- Merge follows models and method, advanced settings, candidate comparison, then recipe saving. At normal desktop widths, the execution button stays at the top right while settings and history scroll.
- Prompt Chain cards now match LoRA card sizing and shorten long names. Two-column Saved prompts selectors are aligned consistently.

![Merge: choose models and a calculation method in the center, then configure saving on the right.](guides/images/merge-dark-ja.jpg)

See [Quick start](guides/QUICK_START.md) for the workflow. Automatic-repeat limits default to `0` (unlimited). Previously saved limits are retained, so review them before continuous generation.

### Main features

Choose a guide for what you want to do:

| What you want to do | Features and guides |
|---|---|
| Generate and edit images | txt2img, img2img, inpaint, Hires.fix, ControlNet, Detailer and Topaz. [Quick start](guides/QUICK_START.md) |
| Compare prompts and generation settings | AI prompt builder, Saved prompts, Prompts used for generation, Generate a prompt comparison, partial wildcard pinning and intermediate-state branching. [Creative workflows](guides/CREATIVE_WORKFLOWS.md) |
| Review and organize results | Image, video and audio Media, body-part selection and generation-condition comparison. [Media management](guides/MEDIA_LIBRARY.md) / [Completed-image checks](guides/IMAGE_CHECK.md) |
| Create video and music | Five MiniMax H3 tasks and Sequence; MiniMax-Music3 Vocal and Instrumental. [Video](guides/VIDEO_STUDIO.md) / [Music](guides/MUSIC_STUDIO.md) |
| Train LoRAs and merge models | Dataset review, training and practical tests, Merge XYZ, Moment Weave, Log Weave and Dual Residual |
| Set up your studio | External model libraries, Discord, [Extensions](guides/EXTENSIONS.md), Light/Dark/System and Anima 2.9B/3.8B support |

<details>
<summary>Open the full feature descriptions</summary>

- **Generation and enhancement**: Use txt2img, img2img, Hires.fix, ControlNet, Detailer, and Topaz Photo AI integration.
- **Image editing and Media**: Edit with masks and crops; browse and play images, video, and audio; compare images; and organize artifacts with ratings and tags.
- **Detect and select body parts**: Inspect, correct or exclude candidates for the selected parts, and compare the same part across multiple images. With SAM available, create a real mask and send it to the existing editor. This does not judge anatomical correctness or person ownership.
- **Compare recorded generation values**: Restore and compare generation settings compares saved assets, actual inputs, Seed, sigma values and initial-noise hashes. Missing historical values remain **Not recorded**. Matching settings or Seeds do not guarantee identical output pixels.
- **Video Studio**: Use five MiniMax H3 tasks, including a Sequence flow that pauses for review after every clip.
- **Music Studio**: Generate new Vocal or Instrumental music locally with MiniMax-Music3.
- **Reusable prompts and settings**: Reuse Prompt Chain, wildcards, embeddings, LoRAs, generation presets, and compatible prompts or settings found in PNG, JPEG, and WebP images.
- **Sectioned prompt input**: Split the positive prompt into Base, Character, and Details sections, then rename or reorder them for the current workflow. Asteria combines the sections in that order and restores the same structure from history, generation presets, and image metadata.
- **Prompt tools**: Use Ctrl + Up/Down to adjust prompt weight, insert common prompt notation from a menu, and ask AI Prompt Assist for Standard, Anima, Illustrious, or Convert to Danbooru tags output.
- **LoRA training**: Prepare training images and captions, run training from Asteria, and register the result in the model list.
- **Merge Studio**: Compare checkpoint or LoRA settings and use the Asteria-native Moment Weave, Log Weave, and Dual Residual modes with Weight sum, MBW, and Merge XYZ.
- **Themes and operation status**: Select Light, Dark, or System and keep track of running work across workspace navigation, including safe cancel and retry.
- **External model libraries**: Register existing Asteria, ComfyUI, or Forge-style model locations without moving their source files.
- **Extensions**: Add Asteria workspaces and actions from the catalog, a URL or GitHub repository, a local ZIP, or an extension folder.
- **Discord generation**: Use only the Generate settings you explicitly publish from allowed Discord servers or channels.

</details>

### Navigation and Prompt Chain

Use **Generate** to create images, **Edit** to modify them, **AI Chat** to make requests in a conversation, and **Media** to find saved work and models.

Open **Generate → Prompt tools → Prompt Chain** to combine prompts for a person, clothing and background in the order you choose. Use **Saved prompts** instead to insert text into an editable field. [See how to reorder prompts](guides/CREATIVE_WORKFLOWS.md#reorder-prompts-with-prompt-chain)

### Blend two samplers with Asteria Hybrid

In **Generate**, open generation settings and select **Asteria Hybrid** as the sampler. The default curve shifts from Euler to DPM++ 2M. Choose the Scheduler separately.

Select **Open curve details** below the graph. Click to add points and drag them to reshape the curve. The horizontal axis shows progress. The vertical axis shows the share of the sampler labeled 100%. If the curve does not start at 0% and finish at 100%, the labels identify the two ends of the vertical axis, not the starting and ending mix.

![The blend curve starts with Euler and increases the share of DPM++ 2M midway through generation.](guides/images/hybrid-dark-ja.jpg)

- **Swap start and end** switches the samplers without changing the shape. With the default curve, sampling now shifts from DPM++ 2M to Euler.
- **Flip vertically** keeps the sampler assignments. Where the share of DPM++ 2M was 25%, for example, it becomes 75%.

Use **Save as** to keep a curve for later. Choose **Apply** to use it for the next generation. To compare curves in **XYZ Plot**, keep the Seed and Scheduler fixed.

### Adjust and compare models in Merge

- The **Adjust** tab lets you use **Adjust only** to change brightness, detail and other characteristics without mixing in another model. **Compare with a saved recipe** shows differences across 14 settings.
  - Under **Additional**, try **Light** (blocks 3–4), **Shadows** (block 5) or **Outlines** (block 8). For sharper lines, keep the same seed and compare Outlines at 0 and +1. A value of +1 raises the weights and biases of that block by 1%, not the image brightness. Colors and composition can also shift depending on the model and seed.
- **Layer changes** shows where the previous and current replacement ranges overlap. Both merges must use tensor or tensor2.
- **Candidate Studio** shares one image among matching XYZ candidates. Turn on **Render duplicates too** to render each one separately.
- **Compare saved output** overlays a candidate image and an image generated with the saved model using the same settings. Move the divider to inspect the same detail in both images.

### Release history

<details>
<summary>Open changes in V1.2.0 and earlier versions</summary>

#### V1.2.0

- Removed spatial prompt placement from this version. The three-section editor remains a way to organize text and join it in the selected order; it does not assign a drawing position to each section.
- Added MiniMax H3 Video Studio with Text, Image, First / Last Frame, Reference / Video Edit, and Sequence tasks. You can choose the model configuration, Steps, Sampler, Scheduler, and other generation settings, then review the result before upscaling it.
- Added per-clip Sequence review with Retry, Accept and continue, and Accept and finish. If only the final joining step fails, you can retry it without regenerating accepted clips.
- Added MiniMax-Music3 Music Studio for new Vocal and Instrumental generation, with selectable model configuration, Steps, Sampler, Scheduler, duration, and Seed. A failed local run never falls back to a paid API.
- Generate now lets you switch between one positive-prompt field and three editable sections. You can rename and reorder Base, Character, and Details. Asteria inserts prompt separators when combining them in the selected order and restores the section structure from history, generation presets, and image metadata.
- Added Ctrl + Up/Down prompt-weight adjustment and a notation menu for emphasis, de-emphasis, numeric weight, prompt alternatives, scheduled switching, alternating prompts, AND, and BREAK.
- Fixed automatic-repeat progress monitoring. If progress notifications stop, Asteria checks the same job instead of submitting another one. A pending history refresh no longer blocks the next generation; actual generation failures still stop the repeat loop with an error.
- Added automatic-generation limits for attempted images, elapsed time, and accepted images. Failed and rejected images count toward the attempt limit, and Asteria shows why the repeat stopped.
- Added **Prompts used for generation** to inspect wildcard expansion, weights, notation, and actual model input. Use **Generate a prompt comparison** to change one input while sharing the same Seed, with an optional blind preference vote. You can also pin individual wildcard choices, such as hair color, while rerolling the others.
- Added **AI prompt builder** for proposals from a scene description, **Saved prompts** for reusable text, and **AI conflict check** for possible contradictions. Suggestions require an explicit apply action and do not silently rewrite your prompt.
- Added optional before/after images for Hires and Detailer, videos and GIFs of generation progress, and saved intermediate generation states. Supported runs can continue from a saved state with edited text or settings.
- Media includes **Check image conditions with AI** and **Compare appearance with AI**, with editable judgments. **Restore and compare generation settings** compares recorded settings and assets with those currently available. Image-capable AI can miss problems or make incorrect judgments.
- Added Detect and select body parts, real SAM mask handoff to Edit, and same-part comparison across 2–32 images. Detection and masking run only on explicit request with models installed by standard setup.
- Ordinary generation now keeps bounded observations of actual sigma values, initial-noise and input-latent hashes, and compute devices. Restore and compare generation settings can compare these records without inferring missing historical values or changing ordinary generation arithmetic.
- Added LoRA dataset review and practical generation comparisons using different outfits, backgrounds, and poses. AI annotations are review suggestions; they do not automatically change captions or start training.
- You can record word-reference maps during generation, refine them, and send them to inpaint. These maps are not exact anatomical boundaries. Multi-person poses can be edited in one control image; Anima LLLite does not guarantee pose following.
- Added generated-image checking through an image-capable AI once after generation and enhancement, before saving the completed image, with a choice to keep or discard rejected images. Settings can try a saved history image before saving the check configuration. AI judgements may be wrong; an Asteria-native anatomy classifier is not currently available. See the [operation and limits](guides/IMAGE_CHECK.md).
- Added explicit Standard, Anima, Illustrious, or Convert to Danbooru tags output in AI Prompt Assist. OpenAI-compatible connections can load their available model list for selection.
- Added **Reduce RAM use during generation** under Settings. It can help when large video or repeated generation runs exhaust system RAM, may slow single jobs, and applies after restarting Asteria.
- Extended Media to images, video, and audio. The selected video can be sent to Video Studio, while Music regeneration copies settings without using the existing audio as an input.
- Added Standard and Full-access Extensions from the catalog, URL or GitHub, local ZIP, or manual folder. Standard extensions can use only the Asteria features you approve. Full-access extensions can run code with the same user permissions as Asteria. Updates, rollback, disable, and Safe Mode recovery remain explicit actions and take effect after restart.
- Asteria now recognizes Anima 2.9B (40 blocks) and Anima 3.8B (52 blocks) and shows the matching generation and Merge Studio choices. Existing MBW presets are available for both block layouts.
- LLLite has a confirmed effect on outputs from Anima 2.9B and 3.8B. Its current position and composition control remains experimental and does not guarantee the intended layout. Adjust the strength and area while reviewing the results.
- Legacy 28-block Anima LoRAs can be remapped for use with Anima 2.9B. Asteria does not automatically convert them for Anima 3.8B because the result has not yet been confirmed.
- Added Qwen2D-Anime VAE support for Anima without requiring a separate extension.
- Added the Asteria-native Moment Weave, Log Weave, and Dual Residual Calculation Modes for Weight sum, MBW, and Merge XYZ.
- See the guides for [Creative workflows](guides/CREATIVE_WORKFLOWS.md), [Image checks](guides/IMAGE_CHECK.md), [Extensions](guides/EXTENSIONS.md), [Video Studio](guides/VIDEO_STUDIO.md), [Music Studio](guides/MUSIC_STUDIO.md), and [Media](guides/MEDIA_LIBRARY.md).

#### V1.1.2

- Managed ZIP files now use a short temporary extraction path under Asteria's `temp/` directory. This prevents setup paths from becoming longer only during extraction, so components such as ControlNet support can be installed whenever their final destination fits within the Windows path limit.
- If the final destination is still too long, setup explains how to move Asteria to a shorter path such as `D:\Asteria` before running `Repair-Asteria.cmd`.
- Setup and Repair actions in Settings now distinguish an overlong path from an incomplete rollback and show the appropriate recovery steps. If Repair stops a running generation environment, Asteria attempts to restart it even when repair fails.
- Launching from a `.cmd` file no longer relies on PowerShell module auto-loading to verify the SHA-256 of distributed files.

#### V1.1.1

- Fixed Asteria failing to start when the installation path contains spaces.

#### V1.1.0

- Long-running work now keeps its status while you move between screens and can be cancelled, retried, or recovered.
- Interrupted downloads now resume from verified files, while updates, backups, and restores protect existing data.
- Added Light, Dark, and System themes plus shared operation progress across all workspaces.
- Added external model libraries with stable references while leaving source model files in place.
- Added SLERP, NuSLERP, and Nearswap to Merge Studio for Weight sum, MBW, and Merge XYZ workflows.
- Added Discord generation from explicitly published Generate settings, including allowlists, progress, cancellation, queue controls, and actionable delivery/runtime recovery.
- Diagnostics can now be shared without secrets, prompts, absolute paths, or process details, and Asteria-managed execution environments can be restarted from the same screen.
- Added concrete recovery steps to diagnostics warnings and in-place guidance showing where Discord IDs come from and how each one is used.
- Improved Light-theme readability for dynamic guides, detail cards, XYZ, and AI Prompt Assist, and reused loaded workspace data when revisiting screens.
- When returning to the Image Library, Asteria now checks only the latest 72 matching records while keeping the current list visible. New generations appear promptly, and a failed check no longer clears the list.
- Prevented the in-app path browser from appearing behind the native Windows picker.
- Added preview and reuse of Asteria, A1111/Forge, and common ComfyUI metadata from PNG, JPEG, and WebP images. Apply prompts only, compatible generation settings without changing the current Seed, the image input, or the Seed alone; applying settings never starts generation automatically.
- Made metadata preview resilient to malformed or excessively large image metadata and prevented concurrent image-input actions from registering the same image twice.
- Refreshed colors, typography, spacing, and action states across every workspace in Light, Dark, and System themes without changing the established screen structure or operation order.
- Standardized close actions as × icons and improved Library scrolling, narrow Edit, Library, and Merge layouts, the Asteria logo and icons, and spacing around AI Prompt Assist and History.
- Passive History and settings rows no longer react like buttons, making available actions easier to identify.
- Standardized Latin text on Noto Sans and Japanese text on Noto Sans JP. Japanese controls and headings now wrap adjacent actions or whole controls before splitting a label or leaving one character alone on the final line.
- Fixed Library previous/next controls moving and closing the preview when pressed. Button labels, including Generate controls, are vertically centered, and long Merge history and LoRA run text no longer creates unintended horizontal scrolling.

#### V1.0.4

- Fixed the starter-pack warning remaining visible when your own checkpoint or VAE is already selected.
- Fixed intermediate PNG files being left under `outputs/` in addition to the final generated image.
- Added generation-time information to results and history.
- Added LoRA thumbnails from image files with the same name, including LoRAs shared through junctions or symbolic links.
- Added Runtime Monitor under Settings. It can open on the next launch to show generation logs in a separate window, and closing it does not stop Asteria.
- Added an action to apply only the seed from a selected result or history image to the current generation settings.

#### V1.0.3 and earlier

- **V1.0.3** — Strengthened long-term Library and Edit safety, Generate/Merge XYZ, Topaz/Eagle integration, model handling and operation UI.
- **V1.0.2** — Refined Generate model caching, Generation Presets, Prompt & Assets and navigation refresh behavior.
- **V1.0.1** — Added Merge XYZ and strengthened Windows linked-model and Portable bootstrap/repair behavior.
- **V1.0.0** — Initial Windows Portable release.

</details>

### Minimum requirements and supported environment

- 64-bit Windows 10 or Windows 11
- An x64 CPU
- A CUDA-capable NVIDIA GPU
- NVIDIA driver 570.65 or newer
- Internet access
- Write access to the extracted folder
- Enough free space for first-run downloads, added models, and generated images

AMD and Intel GPUs and CPU-only operation are unsupported. macOS and Linux are also unsupported in V1.2.0.

GPU-memory and system-memory requirements depend on the selected model, output resolution, and workloads such as LoRA training. High-resolution generation and training require more memory.

Starting with V1.2.2.1, setup selects PyTorch for the first device visible to CUDA: CUDA 12.6 for Maxwell, Pascal and Volta, and CUDA 12.8 for newer GPUs. Asteria does not replace the system GPU driver or CUDA Toolkit. On low-memory GPUs such as the GTX 1060 6GB, start with one image at a low resolution, without Hires or Detailer. A successful launch does not guarantee that the selected model fits in memory.

### Installation

1. Fully extract the distribution ZIP to a writable folder with enough free space. Do not run Asteria from inside the ZIP.
2. Double-click `Start-Asteria.cmd` in the extracted folder.
3. On the first run, setup downloads and verifies Python, Node.js, ComfyUI, required packages, custom nodes, and functional assets. Keep the CMD window open until it reports completion or an error.
4. Asteria opens in the browser after required setup finishes.
5. If you need a generation model, open **Ready to start** in Settings. Select SDXL, Anima, both, or **Continue without starter models**.

The only prerequisite that must be installed in Windows is a compatible NVIDIA driver. You do not need to install the CUDA Toolkit, Python, Node.js, or ComfyUI separately.

The first download takes time and may require tens of GB for functional assets alone. Setup displays the planned download size. If setup is interrupted, files that already passed verification are reused on the next run.

The SDXL and Anima starter packs are optional. They are not part of the required CMD setup and are downloaded only after you select them in Asteria. You may skip both and add your own models instead. Installing the Anima starter pack requires acceptance of the displayed non-commercial license.

### Starting Asteria

For a normal start, run the following file from the extracted folder.

`Start-Asteria.cmd`

On later starts, Asteria verifies previously acquired components and skips downloads when nothing has changed. Closing the browser tab does not stop Asteria processes.

When you finish using Asteria, run the following file. This also stops the Python, Node.js, and ComfyUI processes started by Asteria.

`Stop-Asteria.cmd`

If the first download failed or a managed component may be missing or corrupt, stop Asteria and run the following file. Repair rebuilds the managed runtime, checks its dependencies, and reacquires required files. Settings, history, generated media, and original files in external model libraries are preserved.

`Repair-Asteria.cmd`

### Adding models

Add your own models under `models/` in the extracted folder. You may skip the SDXL and Anima starter packs and use any compatible models you already have.

The following folders are created automatically on first launch. Place each file in the folder for its model type.

- Checkpoint: `models/checkpoints/` or `models/diffusion_models/`
- VAE: `models/vae/`
- Text encoder: `models/text_encoders/`
- LoRA: `models/loras/`
- Embedding: `models/embeddings/`
- ControlNet: `models/controlnet/`
- ADetailer / detector: `models/adetailer/` or `models/bbox/`
- Segmentation detector: `models/segm/`
- Upscaler: `models/upscalers/`

Additional subfolders such as `sdxl` or `anima` are optional. After adding a model, refresh the model list under **Model Assets** in Settings.

The SDXL starter pack places its checkpoint in `models/checkpoints/sdxl/` and its VAE in `models/vae/sdxl/`. The Anima starter pack places its model in `models/checkpoints/anima/`, its text encoder in `models/text_encoders/anima/`, and its VAE in `models/vae/anima/`.

#### Sharing models stored elsewhere

Register a shared `models` folder or an existing Asteria, ComfyUI, or Forge-style model location under External Model Libraries in Settings. Asteria automatically recognizes folders such as `StableDiffusion` / `Stable-diffusion`, `Lora`, `Embeddings`, `adetailer`, `bbox`, and `segm`. Both `adetailer` and `bbox` are loaded as detector sources, while `segm` is loaded as a segmentation source. Asteria does not move or delete model files at the registered location. Disconnected drives and network locations are shown as offline and can be rescanned after reconnection.

You can still share models through a junction or symbolic link inside `models/`. Stop Asteria with `Stop-Asteria.cmd` before creating a link.

A junction is the usual choice on Windows because it is less likely to require administrator privileges. Run the following command in Command Prompt.

```bat
mklink /J "<link to create inside an Asteria model-type folder>" "<existing model folder>"
```

For example, you can create `models\checkpoints\my-library` for a checkpoint library. The name `my-library` is only an example. Directory and file symbolic links are also supported, but they may require Windows Developer Mode or administrator privileges.

After creating the link, start Asteria and refresh the list under **Model Assets** in Settings. A model becomes unavailable when its link target cannot be reached. Asteria and `Repair-Asteria.cmd` do not move, delete, or repair files at the link target.

Do not replace a managed destination such as `models/checkpoints` or `models/vae` itself with a link. Reading may still work, but starter-pack installation or repair may stop to protect the linked files.

### Main storage locations

- `models/`: Your models, starter packs, and links to model libraries
- `data/`: Settings, generation history, presets, image-editing data, and LoRA or merge working data
- `data/outputs/`: Generated images, video, audio, edited images, and enhanced results. You can choose another location in Settings
- `logs/`: Diagnostic logs for startup, ComfyUI, and the Asteria application

By default, all of these locations are inside the extracted Asteria folder. Do not manually move `data/` or the output location selected in Settings while Asteria is running.

### Eagle integration

Asteria can automatically send the final generated image to Eagle. Start Eagle, then configure its URL, destination folder, and **Automatically send completed generations to Eagle** under **External Tools** in Settings.

Intermediate files such as Hires.fix passes are not sent automatically. A failed Eagle transfer does not fail image generation. After restoring the connection, you can retry the transfer manually from the Library history.

### Discord generation

After saving the Bot connection and allowlists under Discord in Settings, publish the current configuration with **Publish to Discord** in Generate. Editing Generate later does not change the Discord configuration; publish again to apply changes. Discord generation is rejected while no profile is published.

The Bot token is never displayed after it is saved. Keep server, channel, and user allowlists as narrow as practical. Unpublish the profile and remove the token when the integration is no longer needed.

### Extensions

Use Extensions in the left menu to install from the catalog, a URL or GitHub repository, a locally selected ZIP, or an extension folder. Install, update, disable, rollback, and remove are explicit user actions, and changes take effect after restarting Asteria. Updates are never applied automatically.

Standard extensions run in a separate view and can use only the Asteria features you approve. Full-access extensions can run code with the same user permissions as Asteria, so review the provider and requested permissions and install only extensions you trust. If an extension prevents normal startup, launch Asteria in Safe Mode, then disable or roll back the affected extension.

### Diagnostics, backup, and recovery

Diagnostics in Settings shows runtime readiness and actionable recovery. A diagnostics report is created only when you explicitly export it, and excludes prompts, tokens, absolute paths, process details, and raw logs. You can also clean completed records or safely restart a runtime whose Asteria ownership can be verified.

Maintenance in Settings shows compatibility information and creates backups. Restore requires both a preview and explicit confirmation. If an update or restore cannot complete, stop Asteria and run `Repair-Asteria.cmd`.

### Quick Q&A

#### Q. The browser does not open after I run `Start-Asteria.cmd`.

First check the final message in the CMD window. If first-run setup is still in progress, leave it open and wait for completion.

If an error is shown, check the NVIDIA driver, available disk space, internet connection, and security-software blocks. Then run `Repair-Asteria.cmd`. If required setup completed but application startup failed, also check the logs under `logs/launcher/`.

#### Q. The first download takes a long time or was interrupted.

Check the CMD window for a network or other error. If setup was interrupted, run `Start-Asteria.cmd` again. Verified files are reused and setup continues with the missing items.

#### Q. Asteria downloads something again on a later start.

Only missing or corrupt files, or files updated by their provider, are downloaded again. If the same item repeatedly fails, check free disk space and security software, then run `Repair-Asteria.cmd`.

#### Q. A model I added does not appear in the list.

Confirm that the file is in the folder for its model type, then refresh the list under **Model Assets** in Settings. If the model is linked, also confirm that its drive or network location is available.

#### Q. Asteria reports `A stale launcher record must be stopped or repaired before starting.`

Run `Stop-Asteria.cmd`, then run `Start-Asteria.cmd` again. If the message remains, run `Repair-Asteria.cmd`.

#### Q. Can I move the extracted folder?

Run `Stop-Asteria.cmd` and wait until Asteria is fully stopped, then move the entire folder. Do not move it while Asteria is running.

### Backup and uninstall

Before creating a backup, run `Stop-Asteria.cmd`. Save at least `data/` and `models/`. If you selected an output location outside `data/outputs/` in Settings, save that folder as well. Include `logs/` if you want to preserve diagnostic information for troubleshooting.

When junctions or symbolic links are in use, backing up `models/` may not copy the actual files at their targets. Back up external model locations separately.

To uninstall Asteria, stop it with `Stop-Asteria.cmd`, then delete the extracted Asteria folder. This also deletes the settings, history, models, generated images, and logs stored inside that folder, so back up anything you need first.

### License and third-party components

The Asteria license is provided in `LICENSE`.

Provider information, pinned versions, and licenses for downloaded runtimes, packages, custom nodes, and models are recorded in `release-manifest.yaml`, `runtime-dependencies.yaml`, `model-dependencies.yaml`, and `notices/THIRD_PARTY_NOTICES.txt`. Third-party models, including starter packs, remain subject to the terms set by their providers.

### Acknowledgements

Asteria's Qwen2D-Anime VAE support was informed by [anzhc-qwen2d-comfyui](https://github.com/Anzhc/anzhc-qwen2d-comfyui), created by Anzhc.
