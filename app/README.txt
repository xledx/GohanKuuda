GohanKuuda 6.28

「.cu」（CUDA のプログラム）を、Mac の GPU か CPU で動かすアプリです。
研究と実験のための物で、未完成です。計算の結果は、そのまま信用しないでください。

■ 使える Mac
・macOS 10.13 以降
・実物で確かめたのは、macOS 14 と 15 の Intel の Mac だけです。ほかの版の macOS では、まだ確かめていません。
・Metal に対応した GPU がない Mac や、GPU で正しく計算できない Mac では、自動で CPU に切り替えて計算します。
  最初に GPU を使うとき、小さな計算で一度だけ確かめます。
・GPU を使えるのは macOS 10.14 以降です。10.13 では、CPU で計算します。
・Apple シリコンの Mac では、Rosetta（Intel 用のアプリを動かす Apple の仕組み）で動く見込みです。確かめていません。
・古い Mac では、計算に時間がかかります。

■ 開き方
1. GohanKuuda.app をダブルクリックします。
2. 最初の一回だけ、macOS が「開発元を検証できない」などと表示して止めます。
   このアプリに Apple の認証（公証）が付いていないためです。
   入手した場所を確かめ、信用できると思ったときだけ、次のように開いてください。
   ・macOS 15 以降：「完了」を押し、「システム設定」→「プライバシーとセキュリティ」を開き、
     下のほうにある「このまま開く」を押します。
   ・macOS 14 以前：アプリを右クリックして「開く」を選び、もう一度「開く」を押します。
3. 「「アプリケーション」に入れて使いますか？」と出たら、「入れる」を押します。
   ・前の版が入っているときは、「替えますか？」と出るので、「替える」を押します。
     macOS がパスワードを尋ねることがあります。パスワードは、GohanKuuda には渡りません。
   ・「まだ…のままです」と出たら、替わっていません。「もう一度」か「Finder で入れる」を押します。
4. 窓が開き、組み込みの計算（星の動き）が始まります。メニューバーにも表示が出ます。

■ いま何をしているかの見方
・GohanKuuda は常駐して、「.cu」を待っています。NVIDIA の GPU の代わりに、この Mac の GPU か CPU で計算します。
・窓とメニューのいちばん上に、四つの段が並びます。いま動いている段に色が付き、終わった段に印が付きます。
  1 受け取る（.cu ファイル）→ 2 変換する（この Mac 用に）→ 3 計算する（GPU か CPU）→ 4 保存する（結果）
・緑は進んでいるとき（CPU の計算は青）、橙は空きを待っているときと途中で止めたとき、赤は失敗した段です。

■ CUDA が本当に動いているかの見方
・常駐している間は、小さな画面（GohanKuuda の動き）が出ます。「計算ボタン」の窓が開いている間は隠れます。
・グラフに色が付いた所が、CUDA のプログラムが計算していた時間です（緑は GPU、青は CPU）。線は、Mac 全体の GPU 使用率です。
・計算している間は、動いている CUDA の関数の名前が出ます。
・「.cu」を渡していない間は、何も計算していません。「待機中」と出ます。
・「CUDA で 100 万個の計算を試す」を押すと、CUDA のプログラム（sample_small.cu）がすぐに動きます。
  約 100 万個の数を、それぞれ 3 倍して番号を足し、CPU で計算した答えと一つずつ比べて、全部同じかを表示します。
・閉じると、次からは出ません。メニューの「小さな画面で動きを見る」で、また出せます。

■ 説明と資料
・メニューバーの GohanKuuda から「説明と資料…」を選ぶと、使い方、計算例と映像、仕様書、謝辞、使用条件を読めます。
  文書と画像はアプリの中に入っているので、インターネットにつながっていなくても読めます（映像の再生には接続が要ります）。

■ できること
・組み込みの四つの計算は、すぐに動きます。
・擬似VRAM（ディスクの一部を GPU のメモリーとして使う機能）は、一度に 256 MB 以上を確保する計算だけが使います。
  メニューバーの使用量は、使っていない間は 0 です。「擬似VRAM を使う」のボタンで、動くところを見られます。
・自分の「.cu」を動かすには、Apple の開発ツール（Xcode かコマンドラインツール）が要ります。
  古い macOS の古い開発ツールで変換できるかは、確かめていません。
・macOS 10.14 以前では、擬似VRAM の置き場所に選べるのは、外づけのディスクだけです。
・すべての CUDA プログラムが動くわけではありません。
・「.cu」はプログラムです。中身の分からない物や、信用できない物は動かさないでください。

■ 終わり方と、取り除き方
・終わるとき：メニューバーの GohanKuuda から「GohanKuuda を終了」を選びます。
・取り除くとき：メニューバーの GohanKuuda から「GohanKuuda を取り除く…」を選びます。
  アプリ、計算用の部品、ログイン時の起動の設定、キャッシュが、一つのフォルダーにまとまってゴミ箱に入ります。
  計算の結果と設定は残ります。これも要らないときは、確認の表示で印を付けてください。
・アプリをゴミ箱に入れるだけでも取り除けます。20 秒ほどあとに「残りも片づけますか？」と尋ねるので、「片づける」を押します。
  アプリが開いているときは、先に「GohanKuuda を終了」を選んでください。
・このために、小さな見張り（gohankuuda_tidy）を、ログイン時の起動の設定に一つ入れます。
  アプリの場所に変化があったときと、ログインしたときにだけ数秒動き、すぐに終わります。
  macOS が「バックグラウンド項目が追加されました」と知らせることがあります。「システム設定」で切ると、尋ねなくなります。
・手で取り除くときは、ホームフォルダーの次の物もゴミ箱に入れてください。
  ライブラリ / Application Support / GohanKuuda
  ライブラリ / LaunchAgents / 名前が local.imac.gohankuuda.menu で始まる物（あるときだけ）

使用条件：Apache License 2.0（アプリの中の LICENSE、NOTICE、THIRD_PARTY_NOTICES.md）
保証はありません。NVIDIA と Apple の製品ではなく、両社とは関係ありません。

------------------------------------------------------------

GohanKuuda runs .cu files (CUDA programs) on a Mac's GPU or CPU.
It is for research and experiments, and it is unfinished. Do not rely on its results.

* Which Macs
- macOS 10.13 or later.
- Tested only on real Intel Macs with macOS 14 and 15. Not yet tested on other versions of macOS.
- On a Mac without a GPU that supports Metal, or whose GPU computes wrong, it switches to the CPU by itself.
  It checks this once, with a small calculation, when the GPU is used for the first time.
- The GPU is used on macOS 10.14 or later. On 10.13 the CPU computes.
- On a Mac with Apple silicon it should run through Rosetta (Apple's way to run Intel apps). Not tested.
- Calculations take longer on older Macs.

* How to open it
1. Double-click GohanKuuda.app.
2. The first time, macOS stops it, because the app is not notarized by Apple.
   Open it only if you know where you got it and trust it:
   - macOS 15 or later: click Done, open System Settings > Privacy & Security,
     and click Open Anyway near the bottom.
   - macOS 14 or earlier: right-click the app, choose Open, and click Open again.
3. When it offers to install itself in the Applications folder, click Install.
   - If an earlier version is there, it asks whether to replace it. Click Replace.
     macOS may ask for a password. GohanKuuda does not receive it.
   - If it says that the earlier version is still installed, it has not been replaced.
     Click Try Again or Use the Finder.
4. A window opens and a built-in calculation (moving stars) starts. It also appears in the menu bar.

* How to see what it is doing
- GohanKuuda stays ready for .cu files. It computes on this Mac's GPU or CPU instead of an NVIDIA GPU.
- Four steps are shown at the top of the window and of the menu. The step at work is colored, and finished steps have a check mark.
  1 Receive (.cu file) > 2 Convert (for this Mac) > 3 Compute (GPU or CPU) > 4 Save (result)
- Green: working (blue when the CPU computes). Orange: waiting until the Mac is less busy, or stopped by you. Red: the step that failed.

* How to see that CUDA really runs
- While GohanKuuda is there, a small window (GohanKuuda at work) is shown. It hides while the window with buttons is open.
- The colored parts of the graph are the times when a CUDA program computed (green: GPU, blue: CPU). The line is the GPU use of the whole Mac.
- While it computes, the name of the CUDA function at work is shown.
- Without a .cu file nothing is computed, and it says Ready.
- Test CUDA with a Million Numbers runs a CUDA program (sample_small.cu) at once. It multiplies about a million numbers by 3,
  adds the index of each, compares every answer with the one from the CPU, and tells whether all are the same.
- Once closed, it stays closed. Choose Show the small window from the menu to see it again.

* Documents
- Choose Documents... from the GohanKuuda menu in the menu bar to read how to use it, examples, the specification, acknowledgments and the license.
  They are inside the app, so no internet connection is needed (except to play the videos).

* What it can do
- The four built-in calculations run at once.
- Pseudo VRAM (disk space used as GPU memory) is used only by programs that allocate 256 MB or more at once.
  The amount in the menu bar is 0 the rest of the time. Press "Use pseudo VRAM" to see it work.
- Your own .cu files need Apple's developer tools (Xcode or the Command Line Tools).
  Whether the older tools of an older macOS can build them has not been tested.
- On macOS 10.14 or earlier, pseudo VRAM can only be kept on an external disk.
- Not every CUDA program works.
- A .cu file is a program. Do not run one that you do not know or trust.

* How to quit and remove it
- To quit: choose Quit GohanKuuda from its menu in the menu bar.
- To uninstall: choose Uninstall GohanKuuda... from its menu in the menu bar.
  The app, its engine, its login item and its caches go to the Trash in one folder.
  Your results and settings stay. If you do not need them either, check the box when it asks.
- You can also just put the app in the Trash. About 20 seconds later it asks whether to clean up the rest. Click Clean Up.
  If the app is open, choose Quit GohanKuuda first.
- For this, it adds one small helper (gohankuuda_tidy) to your login items.
  It runs for a few seconds when you log in or when the app is moved, and then it ends.
  macOS may tell you that a background item was added. If you turn it off in System Settings, GohanKuuda no longer asks.
- To remove everything by hand, put these in the Trash as well (they are in your home folder):
  Library / Application Support / GohanKuuda
  Library / LaunchAgents / the files whose names start with local.imac.gohankuuda.menu (if there are any)

License: Apache License 2.0 (LICENSE, NOTICE and THIRD_PARTY_NOTICES.md inside the app).
No warranty. Not a product of NVIDIA or Apple, and not connected with them.
