# 最初の生成と編集 / Quick start

[日本語](#日本語) | [English](#english) | [README](../README.md)

## 日本語

起動方法や必要なPC環境は[README](../README.md)を参照してください。このガイドは、モデルを用意してAsteriaを起動した後の操作を説明します。画面例はDarkモード・日本語表示です。表示するモデルや画像は環境によって異なります。

### 1. 表示を選ぶ

左の「設定」→「外観」で、ライト・ダーク・システムから選びます。変更はすぐに反映されます。表示言語は上部のEN／日本語から切り替えられます。

![外観設定でシステムを選び、ダークで表示している画面](images/appearance-dark-ja.jpg)

### 2. 一枚生成する

1. 左の「Generate」を開き、モデルプロファイル、Checkpoint、必要なVAEを選びます。「モデルを検索」ではモデル名やフォルダー名で候補を絞り込めます。未導入の場合はモデルを追加するか、「設定」→「起動準備」を確認してください。
2. 描きたい内容とネガティブプロンプトを入力します。「項目別に入力」を選ぶと、ベース・キャラクター・詳細に分けて文章を整理できます。人物の位置を指定する機能ではありません。
3. 「生成設定を開く」→「基本設定」でサイズ、Samplingステップなどを選びます。通常はSeedを`-1`にして、毎回新しい値を使います。
4. 「生成」を押し、完成画像を確認します。中断したいときは「停止」を押します。自動リピートをONにした場合は、終了条件も確認してください。

![Generateで保存済みの画像を開いた例。左にプレビューと履歴、右にプロンプトと生成ボタンがあります](images/generate-dark-ja.jpg)

画面例は、保存済みの生成画像を履歴から読み込んだ状態です。再生成用のSeedや設定は履歴に残りますが、別の実行環境で画素まで同じになる保証はありません。詳しい比較や途中状態の保存は[制作支援ガイド](CREATIVE_WORKFLOWS.md)を参照してください。

#### 生成後に色ムラを整える

「生成設定を開く」→「色ムラ補正」で「生成後に自動適用」をオンにし、弱・中・強から選んで生成します。初期設定はオフです。同じ一枚で違いを見るには、**生成する前に**「補正前後の画像を保存」もオンにしてください。「Media」で完成画像を選ぶと、補正前と比べられます。比較用の保存をオフにしても、補正した完成画像は保存されます。

### 3. Mediaで選ぶ

「Media」で画像・動画・音声を確認します。画像カードを選ぶと、右にプレビューと設定が表示されます。画像の下から拡大表示やEditへの移動ができます。Ctrl＋クリックで複数選択し、整理や比較へ進めます。動画・音声は詳細のプレーヤーから再生します。

![Mediaの画像一覧。選択した画像と生成設定が右側に表示されます。](images/media-library-dark-ja.jpg)

「体の部位を検出・選択」と複数画像の部位比較では、検出候補を自分で確認できます。人体の正常性や部位の所属は判定しません。操作方法は[制作支援ガイド](CREATIVE_WORKFLOWS.md)を確認してください。

#### Hugging Faceでモデルを探して使う

1. 「Media」→「モデル」→「Hugging Faceで探す」を開き、モデル名かURLを入力して「検索」を押します。
2. モデルのカードを開き、「ファイル」から使いたいファイルを選びます。「所持済み 1 / 4」なら、対象の4ファイルのうち1つが手元にあります。FP8版とINT8版は別々に確認できます。
3. 手元にない場合は、保存先を確認して「ダウンロード」を押します。すでに持っているファイルはそのまま使えます。Checkpointなら「txt2imgで使う」、LoRAなら「生成に追加」を押します。

閲覧に許可が必要なモデルについては、[ファイルの選び方とアクセストークンの設定](MODEL_LIBRARY.md#hugging-faceで探す)を参照してください。

#### Civitaiで探して生成に使う

1. 「Media」→「モデル」→「Civitaiで探す」を開きます。モデルの種類を選び、名前・タグで探すときは「検索先」を選びます（初期値はCivitai.com）。Civitai Redも同じキーで使えます。モデルのURLで検索すると、検索先は自動で切り替わります。URLにVerの指定があれば、そのVerが選ばれます。
2. カードを選び、詳細でモデルのVerとファイル名を確認します。「所持済み」は、手元に一致するファイルがある印です。登録した外部フォルダーのファイルは、改名していても対象です。未所持なら表示された保存先を確認し、「ダウンロード」を押します。
3. Checkpointはモデルプロファイルを確認して「txt2imgで使う」、LoRAは「生成に追加」を押します。カードの色枠と「生成で選択中」「適用中」が目印です。ダウンロードや選択だけでは生成は始まりません。
4. Embeddingは「プロンプトへ挿入」か「ネガティブプロンプトへ挿入」を選びます。VAEは「生成に使うVAEを変更」、検出器は検出方法を選んで「ADetailerで使う」を押します。検出器のZIPではモデルだけが取り込まれ、複数あれば「使用するファイル」で選べます。
5. ControlNetは「ControlNetで使う」を押し、生成画面の「生成設定を開く」→「ControlNet」で参照画像を選びます。拡大モデルは「Hires.fixで使う」を押すとHires.fixが有効になります。「生成設定を開く」→「Hires.fix」で倍率を調整できます。

所持済みのファイルに説明・サムネイル・トリガーワードだけを追加したいときは「モデル情報だけ取り込む」を押します。モデル本体は取り直しません。公開モデルの検索にAPIキーは不要です。取得にアカウントが必要な場合は、「設定」→「外部連携」の「Civitai APIキー」で「キーを保存」を押し、「Media」に戻ってダウンロードします。ファイルの詳細からは「Civitaiのキー設定を開く」で同じ設定に移動できます。発行手順はHelpの「CivitaiのAPIキーを設定する」で確認できます。

### 4. 必要な範囲だけ編集する

Mediaで画像を選び、「Editで開く」を押します。描き直したい範囲にマスクを描いてください。「マスク」で「顔」などの部位を選ぶと、その部位だけを検出します。使う候補を選び、「選択部位をマスク化」→「編集マスクに追加」の順に押します。手描きの範囲も残ります。色付きの範囲を確認し、ブラシ・消しゴムで直してから「マスクを保存」で保存し、生成へ送ります。元画像は直接上書きしません。

![Editで左の人物の顔にマスクを追加した例。右側でマスクを保存してから「生成へ送る」を押します。](images/image-edit-mask-dark-ja.jpg)

「マスク修復」を選んだ状態です。「範囲を描き直す」の案内に従って、編集する範囲を確認してください。

#### 背景を透過する

「Edit」で元画像を開き、「入力画像」→「背景を透過」を開きます。初回は利用条件を確認し、「BEN3をダウンロード」を押します。「透過結果をプレビュー」で髪や輪郭を確認してください。細い毛が欠けるなら「輪郭・細毛を残す」、縁に元の背景色が残るなら「縁の背景色を弱める」を選び、もう一度プレビューします。切り抜きは「透過PNGを別名で保存」、編集範囲に使うなら「被写体をマスクに使う」を押します。元画像は変わりません。

#### 画像の一部だけ色ムラを整える

「Edit」の「マスク」で、服など補正したい範囲を塗ります。「入力画像」→「色ムラ補正」で「マスクで塗った部分だけ」と強さを選び、「補正結果をプレビュー」を押します。「元画像に切り替えて比較」で見比べ、「補正済みPNGを別名で保存」を押します。絵全体を補正する場合は「画像全体」を選べば、マスクは不要です。

### 5. 学習やMergeへ進む

LoRA学習では画像とキャプションを用意し、学習内容を確認してから開始します。キャラクター用キャプションは、先頭のトリガーを残し、それに覚えさせたい固定特徴を文章から外してください。AIの点検候補は自動適用されません。

![LoRA学習で選択した画像とキャプションを確認する画面](images/lora-training-dark-ja.jpg)

#### モデルをマージする

「マージ」でモデル名やフォルダー名を検索し、組み合わせるモデルを選びます。

- **保存前にSDXLの配合を比べる：** 「候補スタジオ」の「比較軸」で比べたい項目と値を指定し、「XYZ事前確認を生成」を押します。
- **モデルを保存する：** 計算方式・比率・出力名を確認して「マージを実行」を押します。レシピを先に保存する必要はありません。実行しても元のレシピは変わりません。設定を繰り返し使う場合は、レシピを別途保存してください。

更新前の候補画像は自動では変わりません。保存済みのモデルと比べるときは、プロンプト・Seed・生成設定をそろえて候補画像を作り直してください。モデルを保存し直す必要はありません。

以下は設定画面の例です。マージの結果は実際に生成した画像で確認してください。

![Merge Studioでモデルと計算方法を選ぶ画面](images/merge-dark-ja.jpg)

### 6. 目的に合うガイドを開く

- [プロンプト・生成過程・部位レビュー・再生成](CREATIVE_WORKFLOWS.md)
- [会話で1枚作る・別の端末から開く・外部AIをつなぐ](ASSISTANT_MCP_LAN.md)
- [完成画像のチェックと保存の扱い](IMAGE_CHECK.md)
- [画像・動画・音声の管理](MEDIA_LIBRARY.md)
- [動画の作成](VIDEO_STUDIO.md)
- [曲の作成](MUSIC_STUDIO.md)
- [拡張機能の導入と復旧](EXTENSIONS.md)

画像チェックは任意です。ONの場合は、すべての生成・補正を終えた完成画像を正式保存前に一回確認します。AIの見逃しや誤判定は残ります。終了するときは、ブラウザーを閉じるだけでなく`Stop-Asteria.cmd`を実行してください。

## English

See the [README](../README.md) for installation and hardware requirements. This guide starts after Asteria is running and you have compatible models. Screenshots show the Japanese interface in Dark mode; your models and images will differ.

### 1. Choose your display

Open Settings → Appearance and choose Light, Dark or System. The theme changes immediately. Use EN / 日本語 at the top to switch language.

![Dark appearance with System selected](images/appearance-dark-ja.jpg)

### 2. Generate one image

1. Open Generate and select the model profile, checkpoint and required VAE. Use Search models to filter by model or folder name. Add a compatible model or review Ready to start in Settings if needed.
2. Enter the positive and negative prompts. Sectioned input organizes text; it does not assign people to spatial regions.
3. Choose dimensions and sampling settings in Basic settings. Use Seed `-1` for a fresh value during ordinary generation.
4. Press Generate and inspect the completed image. Stop cancels an ongoing run. Review the stop conditions before enabling automatic repeat.

![A saved result open in Generate, with preview and history on the left and the prompt and Generate button on the right](images/generate-dark-ja.jpg)

The screenshot shows a saved generation restored from history. History retains the Seed and settings, but pixel-identical output across execution environments is not guaranteed. See [Creative workflows](CREATIVE_WORKFLOWS.md) for comparisons and saved intermediate states.

#### Smooth color after generation

Choose **Open generation settings → Color smoothing**, turn on **Apply after generation** (off by default), and select Weak, Medium or Strong. To compare both versions of the same image, enable **Save images before and after enhancement** before generating. Select the finished image in Media to compare. Leave comparison saving off to keep only the finished image.

### 3. Choose media in Media

Open Media to browse images, video and audio. Select an image card to see its preview and settings. Ctrl+click selects multiple items for organization or comparison. Video and audio play from their detail players.

![Media with the selected image and its generation settings on the right](images/media-library-dark-ja.jpg)

Detect and select body parts and same-part comparison show detection candidates for your inspection, not anatomical correctness or ownership judgments. See [Creative workflows](CREATIVE_WORKFLOWS.md) for the controls.

#### Find a Hugging Face model and use it

1. Open **Media → Models → Search Hugging Face**. Enter a model name or paste a repository or file URL, then select **Search**.
2. Open the model card and choose a file. **Owned 1 / 4** means you have one of the four eligible files. Asteria checks FP8 and INT8 files separately.
3. If you don't have the file, check the destination and select **Download**. You can use an existing copy directly. Choose **Use in txt2img** for a checkpoint or **Add LoRA to generation** for a LoRA.

For restricted files, request access from the publisher if needed and save a read token under **Settings → Integrations → Hugging Face access token**.

#### Find a Civitai model and use it

1. Open **Media → Models → Search Civitai** and choose the resource type. For names and tags, choose a **Search site** (Civitai.com by default). Civitai Red uses the same API key. Alternatively, paste a model URL and select **Search** to use the site and version in the link.
2. Select a card, then check the version and file in its details. **Owned** means a matching file is already on your PC, including renamed files in registered external folders. For a file you do not own, check the displayed destination and select **Download**.
3. For a checkpoint, check the model profile and select **Use in txt2img**. For a LoRA, select **Add LoRA to generation**. Look for the colored border and the **Selected for generation** or **Applied** label. Downloading or selecting a file does not start generation.
4. Insert an embedding into the positive or negative prompt, select **Use this VAE**, or choose a detection method and select **Use in ADetailer**. Detector ZIPs install only the model files; if there are several, choose **File to use**.
5. Select **Use in ControlNet**, then choose a reference image under **Open generation settings → ControlNet**. For an upscaler, select **Use in Hires.fix** to enable Hires.fix. Adjust the scale in the **Hires.fix** section before generating.

For an owned file, **Import model info only** retrieves the available thumbnail, description and trigger words without downloading the weights again. Public catalog searches do not require an API key. If a download requires your account, open **Settings → Integrations → Civitai API key**, select **Save key**, then return to **Media** to download. The **Open Civitai key settings** link below Download takes you to the same setting. For help creating a key, see **Set up a Civitai API key** in Help.

### 4. Edit a selected region

Select an image in Media, click Open in Edit, and draw a mask over the area to change. In Mask choose a part such as Face, select a box, create the mask and add it to the editor mask. Existing strokes are preserved. Inspect the colored region, refine it with the brush or eraser, use Save mask, then send it to Generate. The original image is not directly overwritten.

![Edit: a mask on the left face. Save the mask on the right before sending it to Generate.](images/image-edit-mask-dark-ja.jpg)

The screenshot shows **Inpaint mask** selected. Use **Redraw the masked area** to identify the task, then inspect the region before sending it to Generate.

#### Remove a background

Open an image in **Edit → Source → Remove background**. On first use, review the terms and choose **Download BEN3**. Select **Preview cutout** to inspect the edges. If fine strands are missing, try **Preserve outlines and fine hair**; for a fringe of the old background color, try **Reduce background color on edges**. Preview again, then choose **Save transparent PNG** for a separate image or **Use subject as mask** for an editing mask. Neither replaces the source image.

#### Smooth color inside a mask

In Edit, paint the fabric or other area under **Mask**. Open **Source → Color smoothing**, choose **Painted mask only** and a strength, and select **Preview correction**. Use **Show original for comparison**, then **Save corrected PNG as a copy**. Select **Entire image** instead to apply the correction without a mask.

### 5. Continue to training or Merge

Prepare images and captions in LoRA Training, inspect the configuration, then explicitly start training. For character captions, keep the trigger first and omit stable features that the trigger should recall. AI review suggestions do not apply themselves.

![LoRA Training: the selected image and its caption](images/lora-training-dark-ja.jpg)

#### Merge models

In **Merge**, search by model or folder name and select the models to combine.

- **Compare SDXL blends before saving:** In **Candidate Studio → Comparison axes**, choose the setting and values to compare, then select **Generate pre-check XYZ**.
- **Save a model:** Review the method, ratio and output name, then choose **Run merge**. You do not need to save a recipe first. Running a merge leaves the original recipe unchanged. Save the recipe separately to reuse your settings later.

Updating Asteria does not change earlier previews. To compare them with a saved model, generate new previews using the same prompt, seed and generation settings. You don't need to save the model again.

The screenshot shows the settings. Judge the merge by the images you generate.

![Merge Studio model selection and calculation settings](images/merge-dark-ja.jpg)

### 6. Continue with the relevant guide

- [Prompts, generation stages, body parts and regeneration](CREATIVE_WORKFLOWS.md)
- [Generate in a conversation, open Asteria on another device, or connect an external AI](ASSISTANT_MCP_LAN.md#english)
- [Completed-image checks and saving](IMAGE_CHECK.md)
- [Image, video and audio management](MEDIA_LIBRARY.md)
- [Video creation](VIDEO_STUDIO.md)
- [Music creation](MUSIC_STUDIO.md)
- [Extension installation and recovery](EXTENSIONS.md)

Image checking is optional. When enabled, it runs once after all generation and enhancement, before formally saving the completed image. AI can still miss defects or report false positives. Run `Stop-Asteria.cmd` when finished; closing a browser tab alone does not stop Asteria.
