# GohanKuuda（研究用・未完成）

**GohanKuuda は、Intel iMac の GPU での CUDA の実験と研究のための、常駐アプリです。まだ不完全で、擬似VRAM の動作も未完成です。**

CUDA の形で書かれた計算を、Mac の GPU（Metal）か CPU で動かします。
**NVIDIA の CUDA ではありません。NVIDIA とは関係がなく、NVIDIA が認めたものでもありません。**

> **研究用です。すべての部分が未完成です。**
> 仕組みを調べ、試すために作っています。完成した製品ではありません。
> 答えが間違うこと、動かないこと、途中で止まること、あとで作りが変わることがあります。
> 仕事、医療、安全、お金など、間違うと困ることには使わないでください。保証はありません。

## できること
- `.cu` ファイルを Metal の形に書き替えて動かします。
- メニューバーから、ファイルを選んで計算できます。
- **擬似VRAM（実験用）:** GPU のメモリーに入らない分を、選んだディスクに置きます。ディスクなので、本物の VRAM より遅くなります。

## 計算の見本

![ジュリア集合、反応と広がりの模様、すれちがう二つの銀河](docs/test_images.png)

左から、ジュリア集合、反応と広がりの模様、すれちがう二つの銀河（星 32 万個）です。
どれも [examples/gallery.cu](examples/gallery.cu) を、iMac（21.5 インチ、2015 年モデル）の内蔵の GPU（Intel Iris Pro 6200）で計算した絵です。[映像（15 秒）](docs/test_video.mp4)もあります。
映像を作るときは、絵 450 枚（3.7 GB）を擬似VRAM にためました。この GPU の VRAM は最大 1.5 GB です。
映像の速さは再生の速さです。450 枚の計算には 9.6 秒、読み出しと映像の書き出しも入れると 20.7 秒かかりました。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | macOS 14 以降（メニューバーのアプリ）。計算の部分だけなら macOS 10.15 以降向けに組み立てますが、古い版では確かめ切れていません |
| 開発の道具 | Apple の Command Line Tools または Xcode（`xcode-select --install`）。計算を流すときにも使います |
| GPU | Metal が使える GPU。二つ以上あるときは選べます。GPU で動かせない計算は CPU で動かします |
| メモリー | 使える量は、機械の空きに合わせて決まります |
| ディスク | 擬似VRAM を使うときは、その量に加えて余裕のある空き。外づけのディスクも選べます |

**実際に試した機械**

| 機械 | GPU | 状態 |
|---|---|---|
| iMac（21.5 インチ、2015 年モデル、Intel Core i7、OCLP 上の macOS 15.8.2（24H225）） | Intel Iris Pro 6200 | 試した |
| マックブック（Intel） | AMD Radeon R9 M370X | 試した |
| Apple Silicon の Mac | — | **試していない** |
| Windows、Linux | — | **対象外** |

OCLP（OpenCore Legacy Patcher）は、Apple の対応が終わった Mac で新しい macOS を動かすための、別の人たちのソフトです。
GohanKuuda には入っていません。Apple が対応している組み合わせではないので、ほかの機械では結果が違うことがあります。

## 動作範囲

**動くもの（一部だけのものもあります）**
- `.cu` ファイルのカーネル、共有メモリー、スレッドの待ち合わせ、アトミック操作、テクスチャの基本
- 乱数、フーリエ変換、行列の計算、並べ替えや集計（cuRAND、cuFFT、cuBLAS、cuSPARSE、Thrust、CUB の関数の一部を、作り直したもの）
- `double`（倍精度）：試した GPU にはないので、組み合わせの計算か CPU で行います。遅くなります
- カーネルの中からのカーネルの起動や、カーネルの中のメモリーの確保：CPU で行うことがあります

**動かないもの**
- NVIDIA の GPU の機械語や、組み立てずみの CUDA のプログラム
- Windows、Linux、Vulkan、Direct3D が要るもの
- NVIDIA の専用の部品（OptiX、cuDNN、TensorRT など）
- ほかのアプリやゲームに、NVIDIA の GPU があるように見せること
- 擬似VRAM を、ほかのアプリの VRAM として使うこと（GohanKuuda で流す計算だけで使えます）

**試しの結果（2026年12月、作者の開発用の版）**
- NVIDIA の公開の見本 169 本のうち、CPU で 145 本が合格。残りの 24 本は合格にできていません。
- GPU では、見本 128 本と小さな試し 604 本が合格。GPU を止めるおそれのある見本は、GPU では流していません。
- 開発用の版には、行列の見本の数本のための特別な部品があります。この置き場には入っていないので、結果が違うことがあります。
- 合格は、その試しの答えが合ったという意味です。ほかのプログラムが正しく動く保証ではありません。

## 仕様書
変換器、使える関数、擬似VRAM、常駐のくわしい決まりは [仕様書](SPECIFICATION.ja.md) にあります。

## 組み立てる
```bash
bash build.sh
```

```bash
open dist/GohanKuuda.app
```

メニューバーから使わずに、一本だけ動かすとき：
```bash
dist/engine/build/s2cc examples/small.cu -o small && ./small
```

## 気をつけること
- 大切な計算は、別の方法でも答えを確かめてください。
- CUDA のすべてが動くわけではありません。動かせないときは、理由を表示します。
- NVIDIA のソフトや見本は入っていません。
- 終わらない計算を GPU で流すと、Mac の画面が止まることがあります。

## 使用の条件
Apache License 2.0 です。[LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を見てください。
使わせていただいた論文は [謝辞](ACKNOWLEDGMENTS.ja.md) にあります。

CUDA と NVIDIA は NVIDIA Corporation の商標です。

xledx
