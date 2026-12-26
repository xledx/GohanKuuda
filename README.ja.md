# GohanKuuda（研究用・未完成）

[English](README.md)

**GohanKuuda は、Intel iMac の GPU で CUDA の実験と研究を行うための常駐アプリです。まだ不完全で、擬似VRAM の動作も未完成です。**

CUDA 形式で書かれた計算を、Mac の GPU（Metal）または CPU で実行します。
**NVIDIA の CUDA ではありません。NVIDIA とは関係がなく、NVIDIA の承認を受けたものでもありません。**

> **研究用です。全ての部分が未完成です。**
> 仕組みを調べ、試すために作成しています。完成した製品ではありません。
> 結果の誤り、動作しない場合、途中での停止、今後の仕様変更があり得ます。
> 仕事、医療、安全、金銭など、誤りが問題になる用途には使用しないでください。保証はありません。

## できること
- `.cu` ファイルを Metal 用に変換して実行します。
- メニューバーからファイルを選択して計算できます。
- メニューで設定した時間とメモリーの上限は、実行中の計算にも適用されます（停止の試験は CPU だけで行いました）。
- **擬似VRAM（実験用）:** GPU のメモリーに収まらない分を、選択したディスクに置きます。ディスクを使用するため、本物の VRAM より低速です。

## 計算例

![ジュリア集合、反応拡散の模様、すれ違う二つの銀河](docs/test_images.png)

左から、ジュリア集合、反応拡散の模様、すれ違う二つの銀河（星 32 万個）です。
いずれも [examples/gallery.cu](examples/gallery.cu) を、iMac（21.5 インチ、2015 年モデル）の内蔵 GPU（Intel Iris Pro 6200）で計算した画像です。[映像（15 秒）](docs/test_video.mp4)もあります。
映像の作成時は、画像 450 枚（3.7 GB）を擬似VRAM に保存しました。この GPU の VRAM は最大 1.5 GB です。
映像の速度は再生速度であり、計算速度ではありません。450 枚の計算時間は 9.6 秒、読み出しと映像の書き出しを含めると 20.7 秒でした。

### 実験映像

画像をクリックすると、YouTube で映像を見られます。

**[試験 No.1：光の糸とオーロラ（20 秒）](https://www.youtube.com/watch?v=PjLACGl9nys)**

[![光の糸。暗い背景に、紫、青、橙に光る曲線](docs/demo_no1.jpg)](https://www.youtube.com/watch?v=PjLACGl9nys)

曲は J.S. バッハの「前奏曲 ハ長調 BWV 846」の一部で、録音ではなく、楽譜の音をプログラムで計算したものです。

**[試験 No.2：当時風のメガデモ（40 秒）](https://www.youtube.com/watch?v=Pk28UInG_nE)**

[![赤と白の市松模様の床が映り込むメタボールと、下を流れる文字](docs/demo_no2.jpg)](https://www.youtube.com/watch?v=Pk28UInG_nE)

光る帯、プラズマ、回転拡大、トンネル、メタボールです。480x270 で描き、4 倍に拡大しました。

**[試験 No.3：ポリゴンとアシッドハウス（92 秒、点滅する場面があります）](https://www.youtube.com/watch?v=E1iLCwgvUX0)**

[![ポリゴンで作った笑顔のごはん茶碗と、周りを囲む光沢のある結び目と色の付いた柱](docs/demo_no3.jpg)](https://www.youtube.com/watch?v=E1iLCwgvUX0)

ポリゴン、シェーダー、影、映り込み、モーションブラー、20 万個の光の粒です。

三本とも、映像も音楽も、CUDA 形式で書いたプログラムを、同じ 2015 年モデルの iMac の CPU（Intel Core i7-5775R）で計算したものです。GPU と擬似VRAM は使用していません。
これらの映像のプログラムは、このリポジトリーには含まれていません。リアルタイムで計算した映像ではありません。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | macOS 14 以降（メニューバーのアプリ）。計算部分だけなら macOS 10.15 以降を対象に組み立てますが、古いバージョンでの動作は十分に確認していません |
| 開発ツール | Apple の Command Line Tools または Xcode（`xcode-select --install`）。計算の実行時にも使用します |
| GPU | Metal 対応の GPU。二つ以上ある場合は選択できます。GPU で実行できない計算は CPU で実行します |
| メモリー | 使用可能量は、Mac の空き容量に応じて決まります |
| ディスク | 擬似VRAM を使用する場合は、その量に加えて余裕のある空き容量。外付けディスクも選択できます |

**試験済みの機種**

| 機種 | GPU | 状態 |
|---|---|---|
| iMac（21.5 インチ、2015 年モデル、Intel Core i7、OCLP 上の macOS 15.8.2（24H225）） | Intel Iris Pro 6200 | 試験済み |
| MacBook（Intel） | AMD Radeon R9 M370X | 試験済み |
| Apple シリコン搭載の Mac | — | **未試験** |
| Windows、Linux | — | **対象外** |

OCLP（OpenCore Legacy Patcher）は、Apple のサポートが終了した Mac で新しい macOS を動かすための、第三者が開発したソフトウェアです。
GohanKuuda には含まれていません。Apple がサポートする構成ではないため、他の機種では結果が異なることがあります。

## 動作範囲

**対応しているもの（一部のみの対応を含みます）**
- `.cu` ファイルのカーネル、共有メモリー、スレッドの同期、アトミック操作、テクスチャの基本機能
- 乱数、フーリエ変換、行列の計算、並べ替え、集計（cuRAND、cuFFT、cuBLAS、cuSPARSE、Thrust、CUB の関数の一部を独自に実装したもの）
- `double`（倍精度）：試験した GPU は対応していないため、32 ビット整数の演算の組み合わせ、または CPU で計算します。速度は低下します
- カーネル内からのカーネル起動と、カーネル内のメモリー確保：CPU で実行することがあります

**対応していないもの**
- NVIDIA の GPU 用の機械語や、組み立て済みの CUDA プログラム
- Windows、Linux、Vulkan、Direct3D が必要なもの
- NVIDIA の専用ライブラリー（OptiX、cuDNN、TensorRT など）
- 他のアプリやゲームに、NVIDIA の GPU があるように見せること
- 擬似VRAM を他のアプリの VRAM として使用すること（GohanKuuda で実行する計算でのみ使用できます）

**試験結果（2026年12月、作者の開発版）**
- NVIDIA の公開サンプル 169 本のうち、CPU で 145 本が合格しました。残りの 24 本は未合格です。
- GPU では、サンプル 128 本と小規模な試験 604 本が合格しました。GPU を停止させるおそれがあるサンプルは、GPU では実行していません。
- 開発版には、一部の行列サンプル専用の部品があります。本リポジトリには含まれていないため、結果が異なることがあります。
- 合格とは、その試験の結果が正しかったことを示します。他のプログラムの正常な動作を保証するものではありません。

## 組み立て
```bash
bash build.sh
```

```bash
open dist/GohanKuuda.app
```

メニューバーを使用せず、一つのプログラムだけを実行する場合：
```bash
dist/engine/build/s2cc examples/small.cu -o small && ./small
```

例題のプログラム：

| ファイル | 内容 |
|---|---|
| [examples/small.cu](examples/small.cu) | 一つのカーネルを確認する短いプログラム |
| [examples/gallery.cu](examples/gallery.cu) | 上記の画像と映像を作成するプログラム |
| [examples/pseudo_vram_32g.cu](examples/pseudo_vram_32g.cu) | 擬似VRAM 32 GiB を確認するプログラム。十分な空き容量のあるディスクが必要。実行方法はファイルの先頭に記載 |

## メニューバーからの使い方

`open dist/GohanKuuda.app` を実行すると、メニューバーに GohanKuuda が表示されます。

1. 「ファイルを選択して GPU で実行…」または「ファイルを選択して CPU で実行…」から、`.cu` ファイルを選択します（例：`examples/small.cu`）。ファイルはコピーして使用するため、元のファイルは変更しません。
2. 計算が終わったら、「最後の結果を開く」で結果を確認できます。全ての結果は `dist/outbox` に残ります。
3. 計算を止める場合は、「実行中の計算を停止」を選択します。

表示言語は、日本語に設定した Mac では日本語、それ以外では英語です。「設定」から変更できます。

## 注意事項
- 重要な計算は、別の方法でも結果を確認してください。
- CUDA の全ての機能に対応しているわけではありません。実行できない場合は、理由を表示します。
- NVIDIA のソフトウェアやサンプルは含まれていません。
- 終わらない計算を GPU で実行すると、Mac の画面表示が止まることがあります。

## 仕様書
変換器、対応する関数、擬似VRAM、常駐プログラムの詳細は [仕様書](SPECIFICATION.ja.md)（[英語版](SPECIFICATION.md)） に記載しています。

## 使用条件
Apache License 2.0 です。[LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
参考にした論文は [謝辞](ACKNOWLEDGMENTS.ja.md) に記載しています。

CUDA と NVIDIA は NVIDIA Corporation の商標です。

xledx
