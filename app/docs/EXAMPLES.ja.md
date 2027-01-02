# 計算例と映像

## 計算した画像

![ジュリア集合、反応拡散の模様、すれ違う二つの銀河](test_images.png)

左から、ジュリア集合、反応拡散の模様、すれ違う二つの銀河（星 32 万個）です。
いずれも [gallery.cu](examples/gallery.cu) を、iMac（21.5 インチ、2015 年モデル）の内蔵 GPU（Intel Iris Pro 6200）で計算した画像です。

同じプログラムで、15 秒の映像も作成しました。
映像の作成時は、画像 450 枚（3.7 GB）を擬似VRAM に保存しました。この GPU の VRAM は最大 1.5 GB です。
450 枚の計算時間は 9.6 秒、読み出しと映像の書き出しを含めると 20.7 秒でした。

[15 秒の映像を GitHub で見る](https://github.com/xledx/GohanKuuda/blob/main/docs/test_video.mp4)

## 例題のプログラム

名前を選択すると、内容を表示します。「この文書を保存…」で、好きな場所に保存できます。

| ファイル | 内容 | 動かし方 |
|---|---|---|
| [sample_small.cu](samples/sample_small.cu) | 一つのカーネルを確認する短いプログラム | 「計算ボタン…」の「小さい計算」 |
| [sample_picture.cu](samples/sample_picture.cu) | ジュリア集合の画像を一枚作成する | 「計算ボタン…」の「絵を描く」 |
| [sample_stars.cu](samples/sample_stars.cu) | 8,192 個の星が引き合う力を計算する | 「GohanKuuda を動かす」 |
| [sample_vram.cu](samples/sample_vram.cu) | 擬似VRAM を 1 GB 使用し、値を確認する | 「計算ボタン…」の「擬似VRAM を使う」 |
| [gallery.cu](examples/gallery.cu) | 上の三つの画像と映像を作成する | ターミナル。方法はファイルの先頭に記載 |
| [pseudo_vram_32g.cu](examples/pseudo_vram_32g.cu) | 擬似VRAM 32 GiB を確認する | ターミナル。空き容量が 45 GiB 以上ある外付けディスクが必要。方法はファイルの先頭に記載 |

ターミナルで動かすときの変換の方法は、[仕様書の 2 章](SPECIFICATION.ja.md#2-変換器) に記載しています。

## 実験映像

画像を選択すると、ブラウザーで YouTube を開きます。

### 試験 No.1：光の糸とオーロラ（20 秒）

[![光の糸。暗い背景に、紫、青、橙に光る曲線](demo_no1.jpg)](https://www.youtube.com/watch?v=PjLACGl9nys)

曲は J.S. バッハの「前奏曲 ハ長調 BWV 846」の一部で、録音ではなく、楽譜の音をプログラムで計算したものです。

### 試験 No.2：当時のメガデモ風の映像作品（40 秒）

[![赤と白の市松模様の床が映り込むメタボールと、下を流れる文字](demo_no2.jpg)](https://www.youtube.com/watch?v=Pk28UInG_nE)

光る帯、プラズマ、回転拡大、トンネル、メタボールです。480x270 で描き、4 倍に拡大しました。

### 試験 No.3：ポリゴンとアシッドハウス（92 秒、点滅する場面があります）

[![ポリゴンで作った笑顔のごはん茶碗と、周りを囲む光沢のある結び目と色の付いた柱](demo_no3.jpg)](https://www.youtube.com/watch?v=E1iLCwgvUX0)

ポリゴン、シェーダー、影、映り込み、モーションブラー、20 万個の光の粒です。

### 試験 No.4：工場。リアルタイム演算のメガデモ（2 分 53 秒、点滅する場面があります）

[![セピア色の古い工場。金床の前で槌を振り上げる二人の労働者と、薄く重なる時計、左に流れる機械語](demo_no4.jpg)](https://www.youtube.com/watch?v=rffAoymESNg)

槌、プレス、歯車、労働者が、すべて同じ譜面に合わせて動きます。左に流れる文字は、動いているプログラム自身の機械語です。

四本とも、映像も音楽も、CUDA 形式で書いたプログラムを、同じ iMac の CPU（Intel Core i7-5775R）で計算したものです。GPU と擬似VRAM は使用していません。
これらの映像のプログラムは、このアプリには含まれていません。
