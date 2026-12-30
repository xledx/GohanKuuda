// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// GohanKuuda menu bar app.
// It starts the resident service (gohankuuda_resident, next to the app) as a child process.
// The menu bar chip and the "プログラムの様子" section are the parts of the shared SSD2CUDA Monitor (monitor/Monitor.mm):
// the colored chip (green GPU, blue CPU, red abnormal end, grey idle), the system GPU utilization from IOKit, the task and
// the mode decision, the disk and memory gauges with their details, and the abnormal-end warning. They read the status
// file of the job's own program (SSD2CUDA_STATUS = <job>/ssd2cuda.status, set by the service), through the shared
// monitor/ResourceStatus.h, so the colors and rules are the Monitor's. While no job runs, they show the last job's file.
// Buttons: run a chosen file on the GPU or the CPU, the default device (a switch), the run time limit, open the inbox /
// outbox / last result / logs, pause and resume, start at login (a switch), and quit.
// A setting the service reads (device, time limit) restarts the service, but only between jobs.
#import <Cocoa/Cocoa.h>
#include <IOKit/IOKitLib.h>
#include <signal.h>
#include <errno.h>
#include <string>
#include <map>
#include <fstream>
#include <CommonCrypto/CommonDigest.h>   // v6.7: sha256 for the file check
#include "ResourceStatus.h"   // the shared monitor's rules (copied from monitor/ by build.sh)
#include "Older.h"        // v6.23
#include "DiskPlaces.h"   // v6.10: where the memory kept on disk goes

static NSString* gRoot;   // the folder that holds the app, the service, inbox/, outbox/
// v6.7: gRootRef is a file reference to that folder, taken at launch: it names the folder itself, not its path, so it still
// finds the folder after it was moved or renamed on the same disk. gAppName is the app's own name in it.
static NSURL* gRootRef; static NSString* gAppName;
// v6.8: gAppRef is a file reference to the app itself (MacBook's audit D: the app renamed in its folder is found too).
static NSURL* gAppRef; static NSString* gBundleId;   // gBundleId: this app's bundle identifier, read at launch
static NSString* const kAgentLabel = @"local.imac.gohankuuda.menu";
// Shown in the menu so both Macs can see which version runs. Same as Info.plist.
static NSString* const kVersion = @"v6.28（2026-12-30。CUDA が動いている様子を、小さな画面に表示）";
using KV = std::map<std::string, std::string>;
// v6.18: for work that may open an alert. An alert inside a block of the main queue holds that queue until it is answered, and the
// signals that end the app (applicationDidFinishLaunching) wait on the same queue. A block of the run loop does not hold it.
static void later(void (^b)(void)) { CFRunLoopPerformBlock(CFRunLoopGetMain(), kCFRunLoopDefaultMode, b); CFRunLoopWakeUp(CFRunLoopGetMain()); }
static KV readKV(NSString* path) {
    KV m; std::ifstream f(path.fileSystemRepresentation); std::string line;
    while (std::getline(f, line)) { auto eq = line.find('='); if (eq != std::string::npos) m[line.substr(0, eq)] = line.substr(eq + 1); }
    return m;
}
static NSString* gKit;   // v6.20: the folder in the app with the service and the engine, nil when they lie next to the app
static NSString* ns(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()] ?: @""; }
static NSString* sub(NSString* a) { return [gRoot stringByAppendingPathComponent:a]; }
static NSString* agentPath() { return [NSHomeDirectory() stringByAppendingFormat:@"/Library/LaunchAgents/%@.plist", kAgentLabel]; }

// v6.6 (iMac, 2026-11-15): every text the menu shows goes through T(). With the
// language set to English (the "表示言語 ／ Language" submenu, kept in the defaults as uiLanguage = "en") T() gives the
// English below; otherwise it gives the Japanese text unchanged. The service's own files (status.txt, settings.txt, the
// logs) are not translated: both Macs compare them as they are.
static NSDictionary<NSString*, NSString*>* englishTable() {
    static NSDictionary<NSString*, NSString*>* t; static dispatch_once_t once;
    dispatch_once(&once, ^{ t = @{
        @"不明": @"unknown",
        @"v6.28（2026-12-30。CUDA が動いている様子を、小さな画面に表示）": @"v6.28 (2026-12-30: a small window shows CUDA at work)",
        // v6.28: the small window (Pulse.h) and the menu bar
        @"GohanKuuda の動き（実験用）": @"GohanKuuda at work (experimental)", @"CUDA で 100 万個の計算を試す": @"Test CUDA with a Million Numbers", @"計算ボタン…": @"Run with a Button…", @"CUDA のプログラム（sample_small.cu）を、今すぐ動かします。1,048,576 個の数を、それぞれ 3 倍して番号を足し、CPU で計算した答えと一つずつ比べます": @"Runs a CUDA program (sample_small.cu) now. It multiplies each of 1,048,576 numbers by 3, adds its index, and compares every answer with the one from the CPU", @"試した計算：数を 3 倍して番号を足す（sample_small.cu）": @"Tested: each number × 3 + its index (sample_small.cu)",
        @"最後の計算：%@　%@、%@、%@　%@": @"Last run: %@  %@, %@, %@  %@", @"1 秒未満": @"under 1 s", @"%ld 秒": @"%ld s", @"起動しています…": @"Starting…", @"✓ 完了": @"✓ finished", @"途中で停止": @"stopped", @"! 失敗": @"! failed", @"最後の計算：まだありません": @"Last run: none yet",
        @"CUDA（GPU）": @"CUDA (GPU)", @"CUDA（CPU）": @"CUDA (CPU)", @"線：GPU 使用率（取得できません）": @"Line: GPU use (unavailable)", @"線：GPU 使用率（Mac 全体）%d%%": @"Line: GPU use (whole Mac) %d%%",
        @"待機中です。今は計算していません": @"Ready. Nothing is computing now", @".cu を渡すと計算が始まります。起動してから %d 回": @"Give it a .cu file to compute. Runs since the start: %d", @"%@ で計算しています（%d 秒）": @"Computing on the %@ (%d s)",
        @"CUDA の関数「%@」を実行中（%@）": @"CUDA function “%@” is running (%@)", @"CUDA のプログラム「%@」を実行中": @"CUDA program “%@” is running", @"100 万個を計算して、答えを比べています…": @"Computing a million numbers and comparing the answers…", @"計算が終わりました": @"Finished", @"計算できませんでした": @"It could not be computed",
        @"✓ 1,048,576 個の答えが、すべて正しい（%@、%@）": @"✓ All 1,048,576 answers are right (%@, %@)", @"! 確かめられませんでした（%@）：%@": @"! The check failed (%@): %@", @"答えが違いました": @"some answers are wrong", @"計算が始まりませんでした": @"it did not start",
        @"CUDA方式 GPU計算中": @"CUDA-style: GPU computing", @"CUDA方式 CPU計算中": @"CUDA-style: CPU computing", @"CUDA方式 比較中": @"CUDA-style: comparing", @"CUDA方式 待機中": @"CUDA-style: ready", @"CUDA方式 ✓ 完了": @"CUDA-style: ✓ finished", @"CUDA方式 ! 失敗": @"CUDA-style: ! failed", @"空き待ち": @"Waiting: Mac busy",
        @"　CUDA で 100 万個の計算を試す": @"  Test CUDA with a million numbers", @"　小さな画面で動きを見る": @"  Show the small window",
        @"GohanKuuda の状態です。実験用の CUDA 方式で、NVIDIA の CUDA ではありません": @"The state of GohanKuuda. An experimental CUDA-style mode, not NVIDIA CUDA",
        @"説明と資料…": @"Documents…", @"GohanKuuda：説明と資料": @"GohanKuuda: documents", @"（%@）": @" (%@)", @"はじめに": @"Start", @"計算例と映像": @"Examples", @"仕様書": @"Specification", @"謝辞": @"Thanks", @"使用条件": @"License",
        @"戻る": @"Back", @"この文書を保存…": @"Save This Document…", @"GitHub のページを開く": @"Open the GitHub Page", @"いつものブラウザーで開きます": @"Opens in your usual browser", @"保存できませんでした": @"It could not be saved",
        @"文書が見つかりません。アプリを入れ直してください。": @"The documents are missing. Please install the app again.", @"ヘルプ": @"Help", @"検索…": @"Find…", @"次を検索": @"Find Next",
        @"GohanKuuda がゴミ箱に入りました。残りも片づけますか？": @"GohanKuuda is in the Trash. Clean up the rest too?", @"GohanKuuda が見つかりません。残りを片づけますか？": @"GohanKuuda is gone. Clean up the rest?",
        @"計算用の部品、ログイン時の起動の設定、キャッシュが、この Mac に残っています。「片づける」を押すと、一つのフォルダーにまとめてゴミ箱に入れます。ゴミ箱を空にするまでは、元に戻せます。": @"Its engine, its login item and its caches are still on this Mac. Clean Up puts them in the Trash, in one folder. You can put them back until the Trash is emptied.",
        @"別の版に入れ替えている途中なら、「残しておく」を押してください。": @"If you are about to put in another version, click Keep.",
        @"GPU と CPU": @"GPU and CPU", @"CUDA のプログラム（.cu）を、NVIDIA の GPU の代わりに、この Mac の CPU で計算します（実験用）": @"Runs CUDA programs (.cu) on this Mac's CPU instead of an NVIDIA GPU (experimental)",
        @"CUDA のプログラム（.cu）を、NVIDIA の GPU の代わりに、この Mac の GPU（%@）で計算します（実験用）": @"Runs CUDA programs (.cu) on this Mac's GPU (%@) instead of an NVIDIA GPU (experimental)",
        @"一時停止中です。再開すると、.cu を受け付けます": @"Paused. Resume to accept .cu files", @"常駐が停止しています。.cu は動きません": @"The service has stopped. .cu files do not run", @"%@ は、この Mac の空きを待っています": @"%@ is waiting until this Mac is less busy",
        @"この GPU で正しく計算できるかを確かめています（最初の一回だけ）": @"Checking that this GPU computes correctly (the first time only)", @"%@ を、この Mac で動く形に変換しています": @"Converting %@ into a form that runs on this Mac",
        @"%@ を、%@ で計算しています（%d 秒）": @"Computing %@ on the %@ (%d s)", @"%@ は、最後まで計算できませんでした。理由は結果にあります": @"%@ did not finish. The result says why", @"%@ の計算が終わり、結果を保存しました": @"%@ has finished, and its result is saved", @"%@ を、途中で止めました": @"%@ was stopped before it finished", @"%@ は、計算を始められませんでした。理由は結果にあります": @"%@ could not start. The result says why",
        @"%d 件の .cu を受け取りました": @"Received .cu files: %d", @"受付中です。.cu のファイルを渡すと、すぐに計算します": @"Ready. Give it a .cu file, and it computes at once",
        @"受け取る": @"Receive", @"変換する": @"Convert", @"計算する": @"Compute", @"保存する": @"Save", @".cu ファイル": @".cu file", @"この Mac 用に": @"for this Mac", @"結果": @"result",
        @"片づける": @"Clean Up", @"残しておく": @"Keep", @"残りを片づけました": @"The rest has been cleaned up", @"残りを片づけました。一部は残っています": @"The rest has been cleaned up, except for some items", @"片づけていません": @"Not cleaned up",
        @"計算が終わりません。次のログインのときに、もう一度お尋ねします。": @"A calculation does not end. You will be asked again at the next login.",
        @"GohanKuuda を取り除く…": @"Uninstall GohanKuuda…", @"GohanKuuda を、この Mac から取り除きますか？": @"Uninstall GohanKuuda from this Mac?", @"ゴミ箱に入れる": @"Move to Trash",
        @"アプリ、計算用の部品、ログイン時の起動の設定、キャッシュを、一つのフォルダーにまとめてゴミ箱に入れます。ゴミ箱を空にするまでは、元に戻せます。": @"The app, its engine, its login item and its caches go to the Trash in one folder. They can be put back until you empty the Trash.",
        @"実行中の計算は、止まります。": @"The job that is running will be stopped.", @"計算の結果（%lu 件）と設定も、ゴミ箱に入れる": @"Also move the results (%lu) and the settings to the Trash",
        @"アプリは管理者が入れた物なので、このあと macOS がパスワードを尋ねます。パスワードは macOS だけが受け取り、GohanKuuda には渡りません。": @"An administrator installed the app, so macOS will ask for a password next. Only macOS receives the password; GohanKuuda never sees it.",
        @"GohanKuuda を、この Mac から取り除きます。": @"GohanKuuda wants to uninstall itself from this Mac.", @"取り除いていません": @"GohanKuuda was not uninstalled", @"何も変えていません。\n理由：%@": @"Nothing was changed.\nReason: %@",
        @"計算が終わりません。少し待ってから、もう一度試してください。": @"A job has not ended yet. Please wait a moment and try again.",
        @"GohanKuuda を取り除きました": @"GohanKuuda was uninstalled", @"GohanKuuda を取り除きました。一部は残っています": @"GohanKuuda was uninstalled, but some items are left",
        @"取り除いた物は、ゴミ箱の「取り除いた GohanKuuda」で始まるフォルダーに、まとめてあります。元の場所の一覧も入っています。": @"Everything is in the Trash, in a folder whose name begins with “Uninstalled GohanKuuda”. A list in it says where each item was.",
        @"ゴミ箱に入れられなかったので、次の場所にまとめました。\n%@": @"The items could not be moved to the Trash. They are collected here:\n%@", @"計算の結果と設定は、残してあります。もう一度入れると、続きから使えます。": @"Your results and settings were kept. If you install GohanKuuda again, you can go on from there.",
        @"取り除けなかった物": @"Items that could not be removed", @"ほかの場所にある写しには、触れていません。": @"Copies in other places were not touched.", @"（ほか %lu 個）": @"(and %lu more)", @"アプリのあるフォルダーを変える権限が、このアカウントにありません。管理者のアカウントで取り除いてください。": @"This account may not change the folder that holds the app. Please uninstall GohanKuuda from an administrator account.",
        @"取り除いた GohanKuuda %@": @"Uninstalled GohanKuuda %@", @"ログイン時の起動": @"Login item", @"常駐と計算用の部品": @"Service and engine", @"キャッシュ": @"Caches", @"取り除いた物の一覧.txt": @"List of items.txt",
        @"GohanKuuda が、次の場所から取り除いた物です。\nアプリを「アプリケーション」フォルダーに戻して開くと、部品は自動で作り直されます。\nほかの物は、同じ場所に戻すと元どおりになります。": @"GohanKuuda removed these items from the places below.\nIf you put the app back in the Applications folder and open it, it makes its parts again by itself.\nTo restore anything else, put it back in the same place.",
        @"　GPU（この Mac では使えません。代わりに CPU で計算します）": @"  GPU (cannot be used on this Mac; jobs run on the CPU)", @"　理由：%@": @"  Reason: %@", @"　GPU をもう一度確かめる": @"  Check the GPU again",
        @"Metal に対応した GPU がありません": @"There is no GPU that supports Metal", @"試しの計算の答えが違いました": @"A test calculation gave wrong answers", @"試しの計算が時間内に終わりませんでした": @"A test calculation did not finish in time",
        @"試しの計算が、GPU で動きませんでした": @"A test calculation did not run on the GPU", @"試しの計算の途中で、Mac かアプリが止まりました": @"The Mac or the app stopped during a test calculation",
        @"GPU：この Mac では使えません（%@）。代わりに CPU で計算します": @"GPU: cannot be used on this Mac (%@). Jobs run on the CPU instead", @"この Mac の GPU は使えないので、CPU で計算します。": @"This Mac's GPU cannot be used, so the CPU computes.",
        @"この GPU で正しく計算できるかを確かめています（最初の一回だけ）…": @"Checking that this GPU computes right (only the first time)…",
        @"「アプリケーション」に入れて使いますか？": @"Install GohanKuuda in the Applications folder?", @"入れる": @"Install", @"入れずに使う": @"Use Without Installing",
        @"「アプリケーション」フォルダーに入れると、次からはそこから開けます。展開したファイルは、そのまま残ります。": @"From then on, you can open it from the Applications folder. The unpacked file stays where it is.",
        @"入っている %@ を、新しい %@ に替えますか？": @"Replace version %@ with the new version %@?", @"替える": @"Replace", @"替えずに使う": @"Use Without Replacing",
        @"「アプリケーション」フォルダーの前の版は、ゴミ箱に移します。設定と計算の結果は、そのまま残ります。": @"The earlier version in the Applications folder goes to the Trash. Your settings and results stay as they are.",
        @"前の版は管理者が入れた物なので、このあと macOS がパスワードを尋ねます。パスワードは macOS だけが受け取り、GohanKuuda には渡りません。": @"An administrator installed the earlier version, so macOS will ask for a password next. Only macOS receives the password; GohanKuuda never sees it.",
        @"GohanKuuda の前の版を、新しい版に替えます。": @"GohanKuuda wants to replace its earlier version with the new one.",
        @"パスワードの入力が取り消されました。": @"The password request was cancelled.", @"管理者の許可を受けられませんでした。（%@）": @"Administrator permission was not given. (%@)",
        @"まだ %@ のままです。%@ には替わっていません": @"Version %@ is still installed. It has not been replaced with %@", @"まだ「アプリケーション」に入っていません": @"GohanKuuda is not in the Applications folder yet",
        @"理由：%@\n\n「Finder で入れる」を押すと、必要な窓を開き、手順を出します。": @"Reason: %@\n\nPress \"Use the Finder\" to open the windows you need and see the steps.",
        @"もう一度": @"Try Again", @"Finder で入れる": @"Use the Finder", @"やめる": @"Cancel", @"Finder で「アプリケーション」に入れてください": @"Install GohanKuuda with the Finder",
        @"1. Finder で選ばれている GohanKuuda を、「アプリケーション」の窓まで引っ張って、離します。\n2.「置き換える」と出たら、押します。\n3. パスワードを尋ねられたら、入れます。\n\n入ると、この表示は自動で閉じて、新しい版が開きます。": @"1. Drag GohanKuuda, which is selected in the Finder, to the Applications window and let go.\n2. If you see Replace, click it.\n3. If you are asked for a password, enter it.\n\nWhen the copy is finished, this message closes by itself and the new version opens.",
        @"%@ は、もう「アプリケーション」に入っています": @"Version %@ is already installed", @"もっと新しい %@ が、「アプリケーション」に入っています": @"A newer version, %@, is already installed",
        @"今開いたのは、展開したファイルのほうです。入れ直す必要はありません。": @"You have opened the unpacked file. There is no need to install it again.", @"今開いたのは、古いほうの %@ です。": @"The copy you have opened is the older version, %@.",
        @"（中身が違います）": @" (with other contents)", @"前の版のまま": @"Keep the Earlier Version", @"前の版は、いま動いています。替えるときに終了し、実行中の計算があれば止まります。": @"The earlier version is running now. If you replace it, it quits, and any job that is running stops.",
        @"入っているほうを開く": @"Open Installed Version", @"今開いたほうを使う": @"Use This Copy",
        @"同じ名前の別のアプリが入っています。": @"There is another app with the same name.", @"もっと新しい版が入っています。": @"A newer version is there already.", @"前の版を置き換える権限がありません。": @"You are not allowed to replace the earlier version.",
        @"先に「アプリケーション」へ入れてください": @"Please move it to Applications first", @"今の場所は macOS の一時的な場所なので、次のログインのときに見つけられません。Finder で、GohanKuuda を「アプリケーション」フォルダーへ入れてから、開き直してください。": @"macOS runs it from a temporary place now, which cannot be found at the next login. Drag GohanKuuda to the Applications folder in the Finder, and open it again.",
        @"8,192 個の星": @"8,192 stars", @"窓を開いたら、すぐに動かす": @"Run when this window opens", @"GohanKuuda 実行中": @"GohanKuuda is running", @"GohanKuuda を動かす": @"Run GohanKuuda", @"始めています…": @"Starting…",
        @"8,192 個の星が、たがいに引き合う力を計算します。30 秒で終わります。もう一度押すと、途中で止まります": @"Computes how 8,192 stars pull on each other. It ends after 30 seconds, or when you press again",
        @"毎秒 %@回": @"%@a second", @"計測中": @"measuring", @"まだ計測していません": @"not measured yet", @"8,192 個の星が、たがいに引き合う力を %@ で計算しています。1 コマで %@回（残り %.0f 秒）": @"8,192 stars pull on each other, computed on the %@: %@pulls for each frame (%.0f s left)",
        @"%@ に切り替えて動かすと、速さを比べられます。": @"Run it on the %@ too to compare the speeds.", @"GPU は CPU の %.1f 倍の速さです。": @"The GPU is %.1f times as fast as the CPU.", @"CPU は GPU の %.1f 倍の速さです。": @"The CPU is %.1f times as fast as the GPU.",
        @"初めてなので、プログラムに変換しています（10 秒ほど。次からは、すぐに動きます）": @"Building the program for the first time (about 10 seconds; next time it starts at once)", @"ほかの計算が終わるのを待っています…": @"Waiting for another job to end…", @"%@ が %.0f 秒間に、%@回の引力を計算しました。%@": @"The %@ computed for %.0f seconds: %@pulls. %@",
        @"GohanKuuda について": @"About GohanKuuda", @"GohanKuuda を隠す": @"Hide GohanKuuda", @"GohanKuuda を終了（常駐も終わります）": @"Quit GohanKuuda (ends the service too)", @"ファイル": @"File", @"編集": @"Edit", @"窓を閉じる（常駐は続きます）": @"Close the Window (the service goes on)", @"コピー": @"Copy", @"すべてを選択": @"Select All",
        @"別の場所の GohanKuuda が動いています": @"Another copy of GohanKuuda is running", @"動いている物：%@\n今開いた物：%@\n\n二つを同時に使うことはできません。切り替えると、動いているほうの計算は停止します。": @"Running: %@\nJust opened: %@\n\nThe two cannot be used together. If you switch, a job of the running copy is stopped.", @"こちらに切り替える": @"Switch to This Copy", @"そのまま": @"Leave It",
        @"GohanKuuda を準備できませんでした": @"GohanKuuda could not be prepared", @"もう一方の GohanKuuda が終了しませんでした。": @"The other copy did not end.",
        @"　計算ボタン…": @"  Run with a button…", @"GohanKuuda：計算ボタン（実験用）": @"GohanKuuda: run with a button (experimental)",
        @"小さい計算（約 100 万個）": @"Small computation (a million)", @"絵を描く（1920 × 1080）": @"Draw a picture (1920 × 1080)", @"約 100 万個の答えが、すべて正しいことを確かめました。": @"About a million answers were checked, and all are correct.",
        @"組み込みの計算": @"Built in", @"追加した .cu": @"Added .cu files", @"このボタンを外す": @"Remove this button", @"外す": @"Remove", @".cu を追加…": @"Add a .cu file…", @"停止": @"Stop", @"結果のフォルダーを開く": @"Open the result folder",
        @"ボタンを押すと、ここに結果が出ます。": @"Press a button. The result appears here.", @"順番を待っています…": @"Waiting for its turn…", @"停止しています…": @"Stopping…", @"計算しています…": @"Computing…", @"プログラムへの変換に失敗しました。下の文に理由があります": @"building the program failed; the reason is below",
        @"変換に使う Xcode が、この Mac に見つかりません。組み込みの計算は、Xcode がなくても動きます": @"Xcode, which builds .cu files, was not found on this Mac. The built-in programs run without it",
        @"メモリーの空きが足りないため、実行していません": @"not run: not enough free memory", @"ディスクの空きが足りないため、実行していません": @"not run: not enough free disk space", @"常駐プログラムが終了したため、途中で止まりました": @"interrupted: the service ended", @"プログラムが、終了の番号 %@ で終わりました": @"the program ended with exit value %@", @"ほかのアプリで Mac が混んでいるため、空くのを待っています…（長くて 10 分ほど）": @"This Mac is busy with other apps. Waiting until it is free… (10 minutes at most)",
        @"準備しています…（プログラムへの変換に、10 秒ほどかかります）": @"Preparing… (building the program takes about 10 seconds)", @"計算が取り消されました。": @"The computation was cancelled.",
        @"一時停止中です。メニューの「再開」を選択すると使えます。": @"GohanKuuda is paused. Choose Resume in the menu to use the buttons.", @"常駐プログラムが停止しているため、使えません。": @"The service has stopped, so the buttons cannot be used.",
        @"終わりました（%@、計算 %ld 秒）。%@": @"Finished (%@, %ld s). %@", @"停止しました。": @"Stopped.", @"完了しませんでした（%@）：%@": @"Did not finish (%@): %@",
        @"このボタンは実行できません": @"This button cannot be run", @"「%@」は、追加したあとで中身が変わっています。ボタンを外してから、もう一度追加してください。": @"“%@” has changed since it was added. Remove the button and add the file again.",
        @"「%@」が見つかりません。ボタンを外してから、もう一度追加してください。": @"“%@” was not found. Remove the button and add the file again.",
        @"ボタンにする .cu ファイルを選択してください（元のファイルは変わりません）": @"Choose the .cu files to turn into buttons (the files themselves do not change)",
        @"%@（この名前は使えません）": @"%@ (this name cannot be used)", @"%@（同じ名前のボタンがあります）": @"%@ (there is a button with the same name)", @"%@（ボタンは 100 個までです）": @"%@ (100 buttons at most)",
        @"%@（確認している間に、中身が変わりました）": @"%@ (it changed while the question was open)", @"%@（登録を保存できませんでした）": @"%@ (the list could not be saved)", @"「%@」をボタンに追加しますか？": @"Add “%@” as a button?", @"追加する": @"Add", @"追加できなかったものがあります": @"Some files could not be added",
        @".cu ファイルは、この Mac の上で動くプログラムです。追加すると、次からは確認なしで、ボタンを押すだけで実行します。内容が分からない場合は「キャンセル」を選択してください。": @"A .cu file is a program that runs on this Mac. Once added, a press of its button runs it without asking again. If you do not know what is in it, choose Cancel.",
        @"「%@」のボタンを外しますか？": @"Remove the button “%@”?", @"アプリの中の写しをゴミ箱に入れます。元のファイルと、これまでの結果は残ります。": @"The copy inside the app goes to the Trash. The original file and the results stay.",
        @"「%@」を実行しますか？": @"Run “%@”?", @"%lu 個の .cu ファイルを実行しますか？": @"Run %lu .cu files?",
        @".cu ファイルは、この Mac の上で動くプログラムです。内容が分からない場合は「キャンセル」を選択してください。": @"A .cu file is a program that runs on this Mac. If you do not know what is in it, choose Cancel.",
        @"注意：インターネットなど、ほかの場所から入手した可能性があるファイルです。": @"Caution: this may have come from the internet or from somewhere else.",
        @"一時停止中のため、再開したあとに実行します。": @"GohanKuuda is paused. It will run after you resume.",
        @"GPU で実行": @"Run on the GPU", @"CPU で実行": @"Run on the CPU",
        @"%@（.cu ファイルではありません）": @"%@ (not a .cu file)", @"%@（名前が「.」で始まるファイルは実行できません）": @"%@ (names that start with a dot are not run)",
        @"　自動（空きに合わせて削除。標準）": @"　Automatic (fits the free disk space, default)",
        @"たまっている途中のファイル：%@ ／ 上限 %@": @"Leftover files: %@ of at most %@",
        @"たまっている途中のファイル：%@（空きが少ないため、1 時間より前のものは残しません）": @"Leftover files: %@ (the disk is nearly full: only the last hour's are kept)",
        @"不要なファイルの自動削除": @"Delete unneeded files",
        @"計算の準備で作られた、途中のファイルだけを削除します": @"Deletes only files left over from preparing jobs",
        @"計算の結果と受付フォルダーは削除しません": @"Results and the drop folder are never deleted",
        @"　1 日より前のファイルを削除": @"　Older than 1 day", @"　7 日より前のファイルを削除": @"　Older than 7 days",
        @"　30 日より前のファイルを削除": @"　Older than 30 days", @"　自動では削除しない": @"　Never automatically",
        @"　今すぐ削除（1 時間より前のファイル）": @"　Delete now (older than 1 hour)", @"　計算が終わったあとに削除します…": @"　Will delete when the job is done…",
        @"　削除しています…": @"　Deleting…",
        @"最後の削除：%@、%@ を削除": @"Last cleanup: %@, %@ deleted", @"最後の確認：%@、削除するファイルはありませんでした": @"Last check: %@, nothing to delete",
        @"最後の削除：まだ行っていません": @"Last cleanup: not yet", @"残っている途中のファイル：%@": @"Files still kept: %@",
        @"本体の内蔵ディスク": @"This Mac's internal disk",
        @"内蔵": @"internal", @"外付け": @"external",
        @"%@（%@、安全な最大量 %@）": @"%@ (%@, safe maximum %@)",
        @"擬似VRAM %@ / %@": @"pseudo VRAM %@ / %@", @"擬似VRAM（実験用）：使用量 / 設定量\n一度に 256 MB 以上を確保する計算だけが使います。使っていない間は 0 です": @"Pseudo VRAM (experimental): used / set\nOnly a program that allocates 256 MB or more at once uses it; it is 0 the rest of the time", @"擬似VRAM を使う（1 GB）": @"Use pseudo VRAM (1 GB)", @"　使うのは、一度に 256 MB 以上を確保する計算だけ（ほかは 0 のまま）": @"  Used only by programs that allocate 256 MB or more at once", @"計算": @"Compute", @"　ファイルを選択して GPU で実行…": @"  Run a file on the GPU…", @"　ファイルを選択して CPU で実行…": @"  Run a file on the CPU…",
        @"　最後の結果を開く": @"  Open the last result", @"VRAM と擬似VRAM（実験用）": @"VRAM and pseudo VRAM (experimental)", @"GohanKuuda（実験用）": @"GohanKuuda (experimental)", @"　推奨量に設定": @"  Use the suggested amount",
        @"詳細情報": @"Details", @"記録とフォルダー": @"Logs and folders", @"設定": @"Settings", @"トラブル対応": @"Troubleshooting", @"　保存先": @"  Location",
        @"擬似VRAM：下の「保存先」を選択すると使用できます": @"Pseudo VRAM: choose a location below to use it", @"擬似VRAM：この保存先は、安全に使用できる空き容量が不足しています": @"Pseudo VRAM: not enough free space at this location to use it safely",
        @"擬似VRAM：使用しない（安全な最大量 %@）": @"Pseudo VRAM: not used (safe maximum %@)", @"擬似VRAM：%@（安全な最大量）": @"Pseudo VRAM: %@ (safe maximum)", @"擬似VRAM：%@（安全な最大量 %@）": @"Pseudo VRAM: %@ (safe maximum %@)",
        @"　合計：GPU の情報を取得中です": @"  Total: getting GPU information…", @"　合計 %@ ＝ 本体 %@ ＋ 擬似VRAM %@": @"  Total %@ = real %@ + pseudo VRAM %@", @"　合計 %@（本体のみ）": @"  Total %@ (real only)",
        @"　推奨量に設定（%@）": @"  Use the suggested amount (%@)", @"　全量を使用する計算は約 %@。設定時間を超えるため、途中で停止します": @"  A job using all of it would take about %@ and be stopped at the run limit", @"　全量を使用する計算は約 %@（目安）": @"  A job using all of it would take about %@ (estimate)",
        @"%.0f 秒": @"%.0f s", @"%.0f 分": @"%.0f min",
        @"%@（未接続）": @"%@ (not connected)",
        @"%@（空き容量不足）": @"%@ (not enough free space)",
        @"次の計算から、新しい保存先を使用します": @"The new location is used from the next job",
        @"実行中の計算は、開始時の保存先を使い続けます。計算が終了するまで、そのディスクを取り外さないでください。": @"The running job keeps the location it started with. Do not disconnect that disk until the job has finished.",
        @"保存先を変更できませんでした": @"The location could not be changed",
        @"以前の保存先を維持しています。（%@）": @"The previous location is still in use. (%@)",
        @"GohanKuuda（実験用 CUDA 方式。NVIDIA の CUDA ではありません）": @"GohanKuuda (experimental CUDA-style mode; not NVIDIA CUDA)",
        @"バージョン：%@": @"Version: %@",
        @"プログラムの状態（Monitor と同じ表示）": @"Program status (same view as Monitor)",
        @"メモリーの配置と割り当て": @"Memory location and allocation",
        @"自動": @"Automatic",
        @"ディスクに置く量": @"Amount to keep on disk",
        @"受付フォルダーのファイルを実行する装置": @"Device for files in the inbox folder", @"　GPU（標準）": @"  GPU (default)", @"　CPU（低速。確認用）": @"  CPU (slow; for checking)",
        @"上級者向け（通常は変更不要）": @"Advanced (usually no change needed)", @"計算に使用できる本体メモリー": @"Main memory a job may use",
        @"計算時間の上限": @"Run limit", @"60 秒（標準）": @"60 seconds (default)", @"5 分（長い計算）": @"5 minutes (long jobs)", @"10 分（非常に長い計算）": @"10 minutes (very long jobs)",
        @"受付フォルダーを開く": @"Open the inbox folder",
        @"結果フォルダーを開く": @"Open the results folder",
        @"最後の実行記録を表示": @"Show the log of the last run",
        @"常駐プログラムの記録を表示": @"Show the service log",
        @"一時停止": @"Pause",
        @"ログイン時に起動": @"Start at login",
        @"GohanKuuda を終了": @"Quit GohanKuuda",
        @"一時停止中です（受付フォルダーのファイルは、再開後に実行します）": @"Paused (files in the inbox run after you resume)",
        @"停止中": @"Paused",
        @"以前の常駐プログラムが残っているため、新しく起動できません。以前のもの（gohankuuda_resident）が終了すると、自動で起動し直します": @"A previous service is still running, so a new one cannot start. It will start automatically when the previous one (gohankuuda_resident) ends",
        @"常駐が重複": @"Duplicate service",
        @"常駐プログラムが停止しています": @"The service has stopped",
        @"常駐が停止": @"Service stopped",
        @"組み立て中：%@": @"Building: %@",
        @"組み立て中": @"Building",
        @"実行中：%@": @"Running: %@",
        @"負荷が下がるまで待機中：%@": @"Waiting for the load to go down: %@",
        @"待機中です。受付フォルダーに .cu を入れると実行します": @"Waiting for jobs. Put a .cu file in the inbox to run it",
        @"状態を読み込めません": @"Cannot read the status",
        @"（時間と量の変更は、約 2 秒後にこの計算にも適用されます。使用量より小さくすると停止します）": @" (changes to the time or amounts also apply to this job after about 2 seconds; an amount below what it uses stops it)",
        @"　実行中の計算を停止": @"  Stop the running job", @"　計算を停止しています…": @"  Stopping the job…", @"時間の上限に達したため停止しました": @"stopped at the time limit",
        @"メモリーの割り当て量を超えたため停止しました": @"stopped: over the memory budget", @"擬似VRAM の量を超えたため停止しました": @"stopped: over the pseudo VRAM amount", @"メニューから停止しました": @"stopped from the menu",
        @"GPUとCPUを比較するプログラムが動作中": @"A program comparing GPU and CPU is running",
        @"GPU方式のプログラムが動作中": @"A GPU program is running",
        @"CPU方式のプログラムが動作中": @"A CPU program is running",
        @"待機中": @"Idle",
        @"異常終了：ディスク上のメモリーの読み書きに失敗しました。結果は使用しないでください": @"Abnormal end: reading or writing pseudo VRAM on the disk failed. Do not use the result",
        @"異常終了：プログラムが途中で消失しました。結果は使用しないでください": @"Abnormal end: the program disappeared before finishing. Do not use the result",
        @"異常終了": @"Abnormal end",
        @"途中で停止しました。計算は完了していません": @"Stopped before finishing. The result is incomplete",
        @"処理: なし": @"Task: none",
        @"処理: %@": @"Task: %@",
        @"実験用 CUDA 方式（NVIDIA の CUDA ではありません）": @"experimental CUDA-style mode (not NVIDIA CUDA)",
        @"判断: -": @"Decision: -",
        @"判断: %@": @"Decision: %@",
        @"システムのGPU使用率（GPUごとの最大値・他のアプリを含む）: %d%%": @"System GPU utilization (highest of the GPUs, other apps included): %d%%",
        @"システムのGPU使用率: 取得できません": @"System GPU utilization: not available",
        @"本体のメモリー：全体 %@、現在使用可能 %@（システムの予備 %@）": @"Main memory: total %@, usable now %@ (system reserve %@)",
        @"GPU（%@）：推奨使用量 %@、1 つのバッファーの最大値 %@%@": @"GPU (%@): recommended working set %@, largest single buffer %@%@",
        @"、本体のメモリーと共有": @", shared with main memory",
        @"ディスク（擬似VRAM）：未選択": @"Disk (pseudo VRAM): none chosen",
        @"ディスク（擬似VRAM）：%@、空き %@": @"Disk (pseudo VRAM): %@, free %@",
        @"上限：%@（本体の使用可能量 %@ とディスクの余裕 %@ の小さい方）、GPU 用 %@": @"Limit: %@ (the smaller of usable main memory %@ and disk room %@), GPU share %@",
        @"次の計算への割り当て量：%@、GPU 用 %@": @"Budget for the next job: %@, GPU share %@",
        @"実行中の計算：最大使用量 %@ ／ 割り当て量 %@": @"Current job: peak use %@ / budget %@",
        @"実行中の計算：なし": @"Current job: none",
        @"成功": @"success",
        @"組み立て失敗": @"build failed",
        @"記録なし": @"no record",
        @"失敗：": @"failed: ",
        @"最後の結果：%@（%@、%@）": @"Last result: %@ (%@, %@)",
        @"最後の結果：なし": @"Last result: none yet",
        @"再開": @"Resume",
        @"%@ で実行する .cu ファイル、または .cu を含むフォルダーを選択してください": @"Choose a .cu file, or a folder with .cu files, to run on the %@",
        @"（同じ名前が受付フォルダーにあります）": @" (this name is already in the inbox)",
        @"%@（%@）": @"%@ (%@)",
        @"受付フォルダーに追加できなかったものがあります": @"Some items could not be added to the inbox",
        @"\n\n.cu ファイル、または .cu を含むフォルダーを選択してください。": @"\n\nChoose a .cu file or a folder with .cu files.",
        @"自動（現在は %@ まで）": @"Automatic (now up to %@)",
        @"%@ まで（現在の使用可能量は %@）": @"Up to %@ (available now: %@)",
        @"%@ は上限を超えるため、使用可能な最大量まで": @"%@ is over the limit, so up to the maximum available",
        @"ログイン時に GohanKuuda を起動しますか？": @"Start GohanKuuda at login?",
        @"次のファイルを作成します。解除する場合は、もう一度この項目を選択してください。\n%@": @"The following file will be created. To undo this, choose this item again.\n%@",
        @"起動": @"Start",
        @"キャンセル": @"Cancel",
        @"設定ファイルを作成できませんでした": @"Could not create the settings file",
        @"…": @"…",
        @"閉じる": @"Close",
        @"表示言語 ／ Language": @"Language",
        @"ファイルを検査…": @"Check the files…",
        @"状態と設定を再作成…": @"Rebuild status and settings…",
        @"ファイルの検査：問題はありません": @"File check: no problems found",
        @"ファイルの検査：問題が見つかりました": @"File check: problems found",
        @"一致：%@": @"Match: %@",
        @"見つからない：%@": @"Missing: %@",
        @"不一致（破損、または置き換え）：%@": @"Mismatch (damaged or replaced): %@",
        @"組み立ての記録（BUILD_RECORD.txt）を読み込めません": @"The build record (BUILD_RECORD.txt) cannot be read",
        @"フォルダー：%@": @"Folder: %@",
        @"状態ファイルは %ld 秒前のものです（常駐プログラムが更新していません）": @"The status file is %ld seconds old (the service is not updating it)",
        @"状態ファイルは最新です": @"The status file is up to date",
        @"状態ファイルがありません": @"There is no status file",
        @"状態と設定を再作成しますか？": @"Rebuild the status and settings?",
        @"次の処理を行います。\n・常駐プログラムを停止し、起動し直します（実行中の計算は停止します）。\n・状態ファイルと設定ファイルは削除せず、名前に日時を付けて残します。\n・受付フォルダーと結果フォルダーがない場合は作成します（内容は削除しません）。\n・メモリー、ディスク、使用する装置、時間の上限の設定を、初期値に戻します。": @"This will do the following:\n- Stop and restart the service (a running job is stopped).\n- Keep the status and settings files under new names with the date and time; they are not deleted.\n- Create the inbox and results folders if they are missing (their contents are not deleted).\n- Reset the memory, disk, device and run limit settings to their defaults.",
        @"再作成": @"Rebuild",
        @"再作成しました": @"Rebuilt",
        @"残したファイル：%@": @"Files kept: %@",
        @"（なし）": @"(none)",
        @"GohanKuuda のフォルダーが移動しました": @"The GohanKuuda folder was moved",
        @"以前の場所：%@\n新しい場所：%@\n\n実行中の GohanKuuda は、以前の場所を参照しています。そのため、メニューに「?」を表示し、メモリーなどの表示が「不明」になります。\n新しい場所で開き直すと、正常に動作します。実行中の計算は停止します。": @"Previous location: %@\nNew location: %@\n\nThe running GohanKuuda still refers to the previous location, so the menu shows \"?\" and values such as memory read \"unknown\".\nReopen it from the new location to make it work normally. A running job will be stopped.",
        @"新しい場所で開き直す": @"Reopen from the new location",
        @"後で": @"Later",
        @"GohanKuuda のフォルダーが見つかりません": @"The GohanKuuda folder cannot be found",
        @"以前の場所：%@\n\nフォルダーが移動、名前の変更、または削除されたようです。移動先が分かる場合は、GohanKuuda のアプリがあるフォルダーを選択してください。": @"Previous location: %@\n\nThe folder seems to have been moved, renamed or deleted. If you know where it is, choose the folder that contains the GohanKuuda app.",
        @"フォルダーを選択…": @"Choose a folder…",
        @"GohanKuuda のアプリがあるフォルダーを選択してください": @"Choose the folder that contains the GohanKuuda app",
        @"そのフォルダーに GohanKuuda のアプリがありません": @"That folder does not contain the GohanKuuda app",
        @"フォルダーが移動しました。ここを選択すると、新しい場所で開き直せます…": @"The folder was moved. Choose this to reopen from the new location…",
        @"フォルダーが移動したため、状態を読み込めません": @"The folder was moved, so the status cannot be read",
        @"移動": @"Moved",
    }; });
    return t;
}
// v6.14: until a language is chosen in the menu, a Mac set to Japanese gets Japanese and any other Mac gets English.
static BOOL englishFor(NSString* chosen, NSString* mac) { return chosen.length ? [chosen isEqualToString:@"en"] : mac.length && ![mac hasPrefix:@"ja"]; }
static BOOL english() { return englishFor([[NSUserDefaults standardUserDefaults] stringForKey:@"uiLanguage"], [NSLocale preferredLanguages].firstObject); }
static NSString* T(NSString* ja) { if (!english()) return ja; NSString* e = englishTable()[ja]; return e ?: ja; }
// v6.7: is the folder no longer where it was at launch? (the app itself is looked for, once a second, in refresh)
static BOOL rootGone() { return ![[NSFileManager defaultManager] fileExistsAtPath:[gRoot stringByAppendingPathComponent:gAppName]]; }
// Where the folder is now: by the file reference; nil when it cannot be found (another disk, removed) or holds no app.
// v6.8 (MacBook's audit B): a place in the Trash is not a new place; it is taken as removed.
static BOOL inTrash(NSString* p) { return [p containsString:@"/.Trash/"] || [p containsString:@"/.Trashes/"] || [p hasSuffix:@"/.Trash"]; }
// v6.8 (D): the app in a folder: the one named as at launch, else one with this app's bundle identifier. nil when none.
static NSString* appIn(NSString* folder) {
    NSFileManager* fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:[folder stringByAppendingPathComponent:gAppName]]) return gAppName;
    NSString* me = gBundleId;
    for (NSString* n in [fm contentsOfDirectoryAtPath:folder error:nil] ?: @[]) {
        if (![n.pathExtension isEqualToString:@"app"]) continue;
        NSString* bid = [NSBundle bundleWithPath:[folder stringByAppendingPathComponent:n]].bundleIdentifier;
        if (me.length && [bid isEqualToString:me]) return n;
    }
    return nil;
}
static NSString* gNewAppName;   // v6.8: the app's name in the place rootNow found
static NSString* rootNow() {
    if (!rootGone()) return nil;   // still where it was (gRoot may be written through a link, so the two paths are not compared alone)
    NSString* a = gAppRef.filePathURL.path;   // the app itself: moved with its folder, or renamed
    NSString* p = a.length ? [a stringByDeletingLastPathComponent] : gRootRef.filePathURL.path;
    if (!p.length || inTrash(p) || inTrash(a ?: @"")) return nil;
    if ([p isEqualToString:gRoot] && [a.lastPathComponent isEqualToString:gAppName]) return nil;
    NSString* n = appIn(p); if (!n) return nil;
    gNewAppName = n; return p;
}
// v6.7: the file check. Every "binary PATH SHA256" line of BUILD_RECORD.txt (written when the programs were built) is compared
// with the file as it is now; then the working things are looked at. good says whether nothing was missing or different.
// Only reads. A path of the record that is absolute or holds ".." is not followed.
static NSString* sha256File(NSString* p) {
    NSData* d = [NSData dataWithContentsOfFile:p options:NSDataReadingMappedIfSafe error:nil]; if (!d) return nil;
    unsigned char h[CC_SHA256_DIGEST_LENGTH]; CC_SHA256(d.bytes, (CC_LONG)d.length, h);
    NSMutableString* s = [NSMutableString string]; for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [s appendFormat:@"%02x", h[i]]; return s;
}
static NSString* checkReport(BOOL* good) {
    NSFileManager* fm = [NSFileManager defaultManager]; NSMutableArray<NSString*>* bad = [NSMutableArray array]; NSMutableArray<NSString*>* ok = [NSMutableArray array];
    NSString* rec = [NSString stringWithContentsOfFile:sub(@"BUILD_RECORD.txt") encoding:NSUTF8StringEncoding error:nil]; int n = 0;
    for (NSString* line in [rec componentsSeparatedByString:@"\n"]) {
        NSArray<NSString*>* w = [line componentsSeparatedByString:@" "];
        if (w.count != 3 || ![w[0] isEqualToString:@"binary"] || [w[1] hasPrefix:@"/"] || [w[1] containsString:@".."] || n >= 64) continue;
        n++; NSString* h = sha256File(sub(w[1]));
        if (!h) [bad addObject:[NSString stringWithFormat:T(@"見つからない：%@"), w[1]]];
        else if (![h isEqualToString:w[2]]) [bad addObject:[NSString stringWithFormat:T(@"不一致（破損、または置き換え）：%@"), w[1]]];
        else [ok addObject:[NSString stringWithFormat:T(@"一致：%@"), w[1]]];
    }
    if (!n) [bad addObject:T(@"組み立ての記録（BUILD_RECORD.txt）を読み込めません")];
    for (NSString* rel in @[@"inbox", @"outbox"]) if (![fm fileExistsAtPath:sub(rel)]) [bad addObject:[NSString stringWithFormat:T(@"見つからない：%@"), rel]];
    KV s = readKV(sub(@"status.txt")); NSString* st;
    if (s["time"].empty()) st = T(@"状態ファイルがありません");
    else { long age = long(time(nullptr)) - atol(s["time"].c_str()); st = age < 10 ? T(@"状態ファイルは最新です") : [NSString stringWithFormat:T(@"状態ファイルは %ld 秒前のものです（常駐プログラムが更新していません）"), age]; }
    if (good) *good = bad.count == 0;
    NSMutableArray<NSString*>* all = [NSMutableArray arrayWithObject:[NSString stringWithFormat:T(@"フォルダー：%@"), gRoot]];
    [all addObjectsFromArray:bad]; [all addObject:st]; [all addObjectsFromArray:ok];
    return [all componentsJoinedByString:@"\n"];
}
// The popup's texts: title, explanation, first button, second button. now is nil when the new place is not known.
static NSArray<NSString*>* movedTexts(NSString* now) {
    if (now) return @[T(@"GohanKuuda のフォルダーが移動しました"),
        [NSString stringWithFormat:T(@"以前の場所：%@\n新しい場所：%@\n\n実行中の GohanKuuda は、以前の場所を参照しています。そのため、メニューに「?」を表示し、メモリーなどの表示が「不明」になります。\n新しい場所で開き直すと、正常に動作します。実行中の計算は停止します。"), gRoot, now],
        T(@"新しい場所で開き直す"), T(@"後で")];
    return @[T(@"GohanKuuda のフォルダーが見つかりません"),
        [NSString stringWithFormat:T(@"以前の場所：%@\n\nフォルダーが移動、名前の変更、または削除されたようです。移動先が分かる場合は、GohanKuuda のアプリがあるフォルダーを選択してください。"), gRoot],
        T(@"フォルダーを選択…"), T(@"後で")];
}

// v6.8 (MacBook's audit A): the login item (LaunchAgents plist, made by toggleLogin) names the app by its path. When the app
// it names is no longer there and this app runs from another place, the plist is written again with this place, so that the
// person's choice to start at login keeps working after the folder was moved. A plist naming an app that still exists (another
// copy) is left alone. Only the path in ProgramArguments changes.
// v6.21: when the person chose this copy over another one that was running, the login item follows that choice.
static BOOL gChosen = NO;
static BOOL translocated(NSString* p) { return [p containsString:@"/AppTranslocation/"]; }   // v6.22: see Move.h
static void fixLoginAgentAt(NSString* path, NSString* me) {   // path: the plist; me: this app's path (a test gives its own)
    NSMutableDictionary* pl = [[NSDictionary dictionaryWithContentsOfFile:path] mutableCopy]; if (!pl) return;
    if (translocated(me)) return;   // v6.22: this place is gone after the next start
    NSArray* args = pl[@"ProgramArguments"];
    if (![args isKindOfClass:NSArray.class] || args.count < 2 || ![args[1] isKindOfClass:NSString.class]) return;
    NSString* was = args[1]; NSArray* want = @[args[0], me, @"--args", @"-atLogin", @"YES"];   // v6.20: at login the window stays closed
    if ([args isEqualToArray:want] || (!gChosen && ![was isEqualToString:me] && [[NSFileManager defaultManager] fileExistsAtPath:was])) return;
    pl[@"ProgramArguments"] = want;
    if ([pl writeToURL:[NSURL fileURLWithPath:path] error:nil]) NSLog(@"the login item named %@; it now names %@", was, me);
}
static void fixLoginAgent() { fixLoginAgentAt([NSHomeDirectory() stringByAppendingFormat:@"/Library/LaunchAgents/%@.plist", kAgentLabel], [NSBundle mainBundle].bundlePath); }
// v6.8 (the iMac's F, 2026-11-17 09:42): the engine's Metal module cache (engine/build/.metal-cache, given by s2cc) keeps the
// path it was made in; after the folder is moved, Metal refuses it and every GPU build fails. The cache gets a mark of the
// folder it is made in; when the mark is missing or names another folder, the cache is moved aside (not removed: renamed with
// the date and time). It is only for speed: the next build makes it again. Called before the service starts.
static void asideMetalCache() {
    NSFileManager* fm = [NSFileManager defaultManager]; NSString* c = sub(@"engine/build/.metal-cache"); NSString* mark = [c stringByAppendingPathComponent:@"gohankuuda_made_in.txt"];
    if (![fm fileExistsAtPath:sub(@"engine/build")]) return;
    BOOL dir = NO;
    if ([fm fileExistsAtPath:c isDirectory:&dir]) {
        NSString* was = [NSString stringWithContentsOfFile:mark encoding:NSUTF8StringEncoding error:nil];
        if (dir && [was isEqualToString:gRoot]) return;
        NSDateFormatter* df = [NSDateFormatter new]; df.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; df.dateFormat = @"yyyyMMdd_HHmmss";
        NSString* to = [NSString stringWithFormat:@"%@.old_%@", c, [df stringFromDate:[NSDate date]]];
        if (![fm moveItemAtPath:c toPath:to error:nil]) { NSLog(@"could not move the Metal cache aside: %@", c); return; }
        NSLog(@"the Metal cache was made in %@; moved aside to %@", was ?: @"(no mark)", to);
    }
    if ([fm createDirectoryAtPath:c withIntermediateDirectories:NO attributes:nil error:nil]) [gRoot writeToFile:mark atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

// As in Monitor.mm: a program's status file; a dead writer reads as idle, its ending is kept.
static KV readProgramStatus(NSString* path) {
    KV s = readKV(path);
    if (s.empty()) return s;
    if (s["state"].empty()) s["state"] = "idle";
    int pid = std::atoi(s["pid"].c_str());
    bool dead = pid <= 0 || (kill(pid, 0) != 0 && errno == ESRCH);
    s["ending"] = s2c::monitor::ending(s, dead);
    if (s2c::monitor::stale(s, std::time(nullptr), dead)) { s["stale"] = "1"; if (dead) s["state"] = "idle"; }
    return s;
}
// As in Monitor.mm: the highest GPU utilization (%) across accelerators, or -1.
static int gpuUtilization() {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(MACH_PORT_NULL, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) return -1;
    int best = -1; io_object_t svc;
    while ((svc = IOIteratorNext(it))) {
        CFTypeRef stats = IORegistryEntryCreateCFProperty(svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (stats && CFGetTypeID(stats) == CFDictionaryGetTypeID()) {
            for (CFStringRef key : {CFSTR("Device Utilization %"), CFSTR("Device Utilization % at cur p-state"),
                                    CFSTR("GPU Activity(%)"), CFSTR("Device Unit 0 Utilization %")}) {
                CFTypeRef v = CFDictionaryGetValue((CFDictionaryRef)stats, key); int pct;
                if (v && CFGetTypeID(v) == CFNumberGetTypeID() && CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &pct)) { best = std::max(best, pct); break; }
            }
        }
        if (stats) CFRelease(stats);
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return best;
}
static long cleanDays() { NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; return [d objectForKey:@"cleanDays"] ? [d integerForKey:@"cleanDays"] : -1; }
static NSImage* tinted(NSImage* src, NSColor* color) {
    return [NSImage imageWithSize:src.size flipped:NO drawingHandler:^BOOL(NSRect r) {
        [src drawInRect:r]; [color set]; NSRectFillUsingOperation(r, NSCompositingOperationSourceAtop); return YES;
    }];
}
// A bowl of rice for the menu bar. Black on clear, used as a
// template image like the old "cpu" symbol, so tinted() and the light/dark menu bar work the same way.
static NSImage* riceBowlIcon() {
    NSImage* img = [NSImage imageWithSize:NSMakeSize(18, 18) flipped:NO drawingHandler:^BOOL(NSRect r) {
        [[NSColor blackColor] set];
        NSBezierPath* bowl = [NSBezierPath bezierPath];             // the bowl: lower half of a circle under the rim
        [bowl appendBezierPathWithArcWithCenter:NSMakePoint(9, 8.6) radius:7.6 startAngle:180 endAngle:360];
        [bowl closePath]; [bowl fill];
        NSRectFill(NSMakeRect(6.2, 0.4, 5.6, 1.4));                  // the foot of the bowl
        NSBezierPath* rice = [NSBezierPath bezierPath];             // the rice heaped above the rim, a small gap between
        [rice appendBezierPathWithOvalInRect:NSMakeRect(2.0, 7.6, 5.6, 5.4)];
        [rice appendBezierPathWithOvalInRect:NSMakeRect(10.4, 7.6, 5.6, 5.4)];
        [rice appendBezierPathWithOvalInRect:NSMakeRect(5.0, 8.4, 8.0, 8.0)];
        [rice appendBezierPathWithRect:NSMakeRect(2.6, 9.6, 12.8, 1.6)];
        [rice setWindingRule:NSWindingRuleNonZero]; [rice fill];
        [[NSColor clearColor] set];                                  // the gap between rice and rim
        NSRectFillUsingOperation(NSMakeRect(0, 8.6, 18, 1.0), NSCompositingOperationCopy);
        return YES;
    }];
    img.accessibilityDescription = @"GohanKuuda";
    return img;
}
// Amounts as the slider shows them: under 1 G in M (whole numbers), from 1 G in G (one decimal, ".0" dropped).
static NSString* placeName(const std::string& mount) { return mount == places::kData ? T(@"本体の内蔵ディスク") : ns(mount.substr(mount.rfind('/') + 1)); }
static NSString* memText(double v) {
    if (v < 0) return T(@"不明");
    if (v < 1073741824.0) return [NSString stringWithFormat:@"%.0f M", v / 1048576.0];
    double g = v / 1073741824.0;
    return fabs(g - round(g)) < 0.05 ? [NSString stringWithFormat:@"%.0f G", round(g)] : [NSString stringWithFormat:@"%.1f G", g];
}
static NSColor* cpuColor(BOOL dark) {
    return dark ? [NSColor colorWithSRGBRed:0.45 green:0.70 blue:1.00 alpha:1] : [NSColor colorWithSRGBRed:0.00 green:0.30 blue:0.80 alpha:1];
}
static BOOL isDark(NSAppearance* a) {
    return older::dark(a);
}

// shown(): characters that could hide or fake part of the text (line breaks, control characters, marks that turn the direction).
static NSString* shown(NSString* s, NSUInteger most) {
    NSMutableCharacterSet* c = [NSMutableCharacterSet controlCharacterSet]; [c formUnionWithCharacterSet:NSCharacterSet.newlineCharacterSet]; [c formUnionWithCharacterSet:NSCharacterSet.illegalCharacterSet];
    s = [[s componentsSeparatedByCharactersInSet:c] componentsJoinedByString:@"\uFFFD"]; if (s.length <= most) return s;
    const NSRange a = [s rangeOfComposedCharacterSequencesForRange:NSMakeRange(0, most / 2)], b = [s rangeOfComposedCharacterSequencesForRange:NSMakeRange(s.length - most / 2, most / 2)];
    return [NSString stringWithFormat:@"%@…%@", [s substringWithRange:a], [s substringWithRange:b]];
}
@interface GKTopClip : NSClipView @end
@implementation GKTopClip - (BOOL)isFlipped { return YES; } @end   // a list that starts at the top
// v6.23: the service's word on the GPU (gpuState in gohankuuda_resident.cpp)
static BOOL gpuOff(KV s) { return s["gpu_state"] == "none" || s["gpu_state"] == "bad"; }
static NSString* gpuReason(const std::string& why) {
    return why == "no Metal GPU" ? T(@"Metal に対応した GPU がありません") : why == "wrong answers" ? T(@"試しの計算の答えが違いました") : why == "the check took too long" ? T(@"試しの計算が時間内に終わりませんでした")
         : why == "the check did not end" ? T(@"試しの計算の途中で、Mac かアプリが止まりました") : T(@"試しの計算が、GPU で動きませんでした");
}
#include "Flow.h"         // v6.26
#include "Pulse.h"        // v6.28
#include "RunButtons.h"
#include "Papers.h"       // v6.27
#include "Kit.h"
#include "Move.h"
#include "Remove.h"   // v6.25
@interface App : NSObject <NSApplicationDelegate, NSMenuDelegate, NSWindowDelegate, GKButtonsHost, GKPapersHost, GKMiniHost>
@property(strong) NSStatusItem* item;
@property(strong) NSTask* service;
@property(strong) NSMenuItem *serviceLine, *lastLine, *pauseItem, *stopItem, *gpuItem, *cpuItem, *loginItem, *gpuWhy, *gpuAgain;   // gpuWhy, gpuAgain: v6.23
@property(strong) NSMenuItem *progState, *taskLine, *reasonLine, *gpuLine, *diskLine, *memoryLine, *resourceDetails,
                             *memoryDetails, *memoryOther, *gpuMemoryLine, *diskReason;
@property(strong) NSProgressIndicator *diskBar, *memoryBar;
@property(strong) NSImage *icon, *greenIcon, *blueIcon, *lightBlueIcon, *redIcon;
@property(strong) NSArray<NSMenuItem*>* limitItems;
@property(strong) NSArray<NSMenuItem*>* cleanItems;   // v6.16: how old a leftover file must be (tag: days, 0 = never, -1 = automatic)
@property(strong) NSMenuItem *cleanNowItem, *cleanLine, *cleanLeft;
@property(strong) NSRunningApplication* before;   // v6.24: the earlier version in the Applications folder, while it still runs
@property(strong) NSMutableArray<NSURL*>* openQueue;   // v6.18: .cu files from the Finder that wait for the question
@property BOOL openAsking, openReady;
@property(strong) GKButtons* buttons;   // v6.19
@property(strong) GKPapers* papers;     // v6.27
@property(strong) NSSlider* memSlider;         // the amount for the next job, in steps of 256 M below 1 G, 1 G above
@property(strong) NSTextField* memSliderLabel;
@property(strong) NSArray<NSNumber*>* memSteps;  // MiB for each slider position; the last one is 0 = up to the cap
// The second slider: how much disk-backed storage a job may use on the chosen disk.
@property(strong) NSSlider* diskSlider;
@property(strong) NSTextField* diskSliderLabel;
@property(strong) NSMenu* placeMenu;
@property(strong) NSMenuItem *vramLine, *vramHint, *suggestItem;
@property(strong) NSArray<NSString*>* diskSteps;  // "off", MiB numbers, "max"
@property(strong) NSMenuItem *memPlaceRam, *memPlaceGpu, *memPlaceDisk, *memMaxLine, *memBudgetLine, *memJobLine;
@property(strong) NSProgressIndicator *ramBar, *budgetBar, *jobBar;
@property BOOL paused, restartWhenIdle;
@property(assign) std::string state;
@property int util;
@property NSTimeInterval utilAt;
@end

@interface App ()
- (void)tidyAfter:(NSString*)app trashed:(BOOL)trashed;   // v6.26
@property BOOL serviceClash;     // the service ended with 3: another copy (left by an earlier menu) holds the lock
@property NSTimeInterval clashTried;
@property(strong) NSMutableArray* signalSources;
@property(strong) GKMini* mini; @property(strong) NSMenuItem *miniItem, *proveItem; @property(copy) NSString *lastSeen, *proof; @property(strong) NSSet<NSString*>* proofBefore; @property int runs, proofIdle, flowEnd; @property(copy) NSString *proofJob, *lastWords, *flowLine; @property BOOL proofBad, miniForced, flowBad; @property time_t since;   // v6.28; flowEnd: 1 the job ended well, 2 badly, for the 6 seconds after it
@property(strong) GKFlow* flow; @property(copy) NSString *flowKey, *flowJob, *flowEnded; @property NSTimeInterval flowSince;   // v6.26
@property BOOL leaving;                     // v6.26: it uninstalls itself: the missing files are no news
@property BOOL movedAsked;                  // v6.7: the popup about the moved folder was shown (it is not shown again by itself)
@property(strong) NSMenuItem* movedItem;    // v6.7: shown in the menu while the folder is not where it was
@end
#include "Watch.h"   // v6.26
@implementation App { std::deque<Beat> _beats; }   // v6.28
- (NSMenuItem*)add:(NSMenu*)m title:(NSString*)t action:(SEL)a { NSMenuItem* i = [m addItemWithTitle:t action:a keyEquivalent:@""]; i.target = self; return i; }
- (NSMenuItem*)info:(NSMenu*)m { NSMenuItem* i = [m addItemWithTitle:@"" action:nil keyEquivalent:@""]; i.enabled = NO; return i; }
- (NSProgressIndicator*)gauge:(NSMenu*)m {
    NSMenuItem* g = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSProgressIndicator* bar = [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(12, 4, 320, 12)];
    bar.indeterminate = NO; bar.minValue = 0; bar.maxValue = 1;
    NSView* v = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 344, 20)]; [v addSubview:bar];
    g.view = v; [m addItem:g]; return bar;
}
// v6.6: the whole menu, built at launch and again when the language changes (the sliders are made again from status.txt).
// v6.10: the first level holds what is used every day (run, pseudo VRAM, results);
// the gauges, the settings and the repairs are each one submenu. No item was dropped.
- (NSMenuItem*)head:(NSMenu*)m title:(NSString*)t {
    NSMenuItem* i = [self info:m]; i.attributedTitle = [[NSAttributedString alloc] initWithString:t attributes:@{NSFontAttributeName: [NSFont boldSystemFontOfSize:NSFont.systemFontSize], NSForegroundColorAttributeName: NSColor.labelColor}]; return i;
}
- (NSMenu*)group:(NSMenu*)m title:(NSString*)t { NSMenuItem* i = [m addItemWithTitle:t action:nil keyEquivalent:@""]; NSMenu* g = [NSMenu new]; g.autoenablesItems = NO; i.submenu = g; return g; }
- (void)buildMenu {
    NSMenu* top = [NSMenu new]; top.delegate = self; top.autoenablesItems = NO; NSMenu* m = top;
    [self head:m title:T(@"GohanKuuda（実験用）")];
    self.movedItem = [self add:m title:T(@"フォルダーが移動しました。ここを選択すると、新しい場所で開き直せます…") action:@selector(askMoved)]; self.movedItem.hidden = !rootGone();   // v6.7
    { NSMenuItem* f = [m addItemWithTitle:@"" action:nil keyEquivalent:@""]; GKFlow* v = [[GKFlow alloc] initWithFrame:NSMakeRect(0, 0, 360, 52)]; v.small = YES; v.autoresizingMask = NSViewWidthSizable; f.view = self.flow = v; }   // v6.26
    self.serviceLine = [self info:m]; self.lastLine = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    [self head:m title:T(@"計算")];
    self.miniItem = [self add:m title:T(@"　小さな画面で動きを見る") action:@selector(toggleMini)]; self.proveItem = [self add:m title:T(@"　CUDA で 100 万個の計算を試す") action:@selector(proveFromMenu)];   // v6.28
    [self add:m title:T(@"　計算ボタン…") action:@selector(showButtons)];   // v6.19
    [self add:m title:T(@"　ファイルを選択して GPU で実行…") action:@selector(chooseGpu)];
    [self add:m title:T(@"　ファイルを選択して CPU で実行…") action:@selector(chooseCpu)];
    self.stopItem = [self add:m title:T(@"　実行中の計算を停止") action:@selector(stopJob)];
    [self add:m title:T(@"　最後の結果を開く") action:@selector(openLast)];
    [m addItem:[NSMenuItem separatorItem]];
    [self head:m title:T(@"VRAM と擬似VRAM（実験用）")];
    self.vramLine = [self info:m]; [self info:m].title = T(@"　使うのは、一度に 256 MB 以上を確保する計算だけ（ほかは 0 のまま）");   // v6.22
    NSMenuItem* dsl = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSView* dv = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 344, 52)];
    self.diskSliderLabel = [NSTextField labelWithString:T(@"ディスクに置く量")];
    self.diskSliderLabel.frame = NSMakeRect(14, 30, 320, 18); self.diskSliderLabel.font = [NSFont menuFontOfSize:0];
    self.diskSlider = [NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(diskSliderMoved:)];
    self.diskSlider.frame = NSMakeRect(12, 4, 320, 24); self.diskSlider.continuous = YES; self.diskSlider.allowsTickMarkValuesOnly = YES;
    [dv addSubview:self.diskSliderLabel]; [dv addSubview:self.diskSlider];
    dsl.view = dv; [m addItem:dsl];
    NSMenuItem* place = [m addItemWithTitle:T(@"　保存先") action:nil keyEquivalent:@""];
    self.placeMenu = [NSMenu new]; self.placeMenu.autoenablesItems = NO; self.placeMenu.delegate = self; place.submenu = self.placeMenu;
    self.suggestItem = [self add:m title:T(@"　推奨量に設定") action:@selector(useSuggested)];
    self.vramHint = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    m = [self group:top title:T(@"詳細情報")];
    NSMenuItem* h1 = [self info:m]; h1.title = T(@"プログラムの状態（Monitor と同じ表示）");
    self.progState = [self info:m]; self.taskLine = [self info:m]; self.reasonLine = [self info:m]; self.gpuLine = [self info:m];
    self.diskLine = [self info:m]; self.diskBar = [self gauge:m];
    self.memoryLine = [self info:m]; self.memoryBar = [self gauge:m];
    self.resourceDetails = [self info:m]; self.memoryDetails = [self info:m]; self.memoryOther = [self info:m];
    self.gpuMemoryLine = [self info:m]; self.diskReason = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* h3 = [self info:m]; h3.title = T(@"メモリーの配置と割り当て");
    self.memPlaceRam = [self info:m]; self.ramBar = [self gauge:m];
    self.memPlaceGpu = [self info:m]; self.memPlaceDisk = [self info:m];
    self.memMaxLine = [self info:m];
    self.memBudgetLine = [self info:m]; self.budgetBar = [self gauge:m];
    self.memJobLine = [self info:m]; self.jobBar = [self gauge:m];
    m = [self group:top title:T(@"記録とフォルダー")];
    [self add:m title:T(@"受付フォルダーを開く") action:@selector(openInbox)];
    [self add:m title:T(@"結果フォルダーを開く") action:@selector(openOutbox)];
    [self add:m title:T(@"最後の実行記録を表示") action:@selector(openLastRunLog)];
    [self add:m title:T(@"常駐プログラムの記録を表示") action:@selector(openServiceLog)];
    // v6.11: three everyday settings; what nearly nobody has to
    // change (where dropped files run, how much main memory a job may use) is one level down, and every text says what it does.
    m = [self group:top title:T(@"設定")];
    self.loginItem = [self add:m title:T(@"ログイン時に起動") action:@selector(toggleLogin)];
    NSMenuItem* lim = [m addItemWithTitle:T(@"計算時間の上限") action:nil keyEquivalent:@""];
    NSMenu* lm = [NSMenu new]; lm.autoenablesItems = NO; NSMutableArray* li = [NSMutableArray new];
    for (NSArray* p in @[@[T(@"60 秒（標準）"), @60], @[T(@"5 分（長い計算）"), @300], @[T(@"10 分（非常に長い計算）"), @600]]) {
        NSMenuItem* i = [lm addItemWithTitle:p[0] action:@selector(setLimit:) keyEquivalent:@""]; i.target = self; i.tag = [p[1] integerValue]; [li addObject:i];
    }
    self.limitItems = li; lim.submenu = lm;
    // v6.16: files left over from builds; the service deletes them (Cleanup.h)
    NSMenu* cm = [self group:m title:T(@"不要なファイルの自動削除")]; NSMutableArray* ci = [NSMutableArray new];
    [self info:cm].title = T(@"計算の準備で作られた、途中のファイルだけを削除します"); [self info:cm].title = T(@"計算の結果と受付フォルダーは削除しません");
    for (NSArray* p in @[@[T(@"　自動（空きに合わせて削除。標準）"), @(-1)], @[T(@"　1 日より前のファイルを削除"), @1], @[T(@"　7 日より前のファイルを削除"), @7], @[T(@"　30 日より前のファイルを削除"), @30], @[T(@"　自動では削除しない"), @0]]) {
        NSMenuItem* i = [self add:cm title:p[0] action:@selector(setClean:)]; i.tag = [p[1] integerValue]; [ci addObject:i];
    }
    self.cleanItems = ci; [cm addItem:[NSMenuItem separatorItem]];
    self.cleanNowItem = [self add:cm title:T(@"　今すぐ削除（1 時間より前のファイル）") action:@selector(cleanNow)];
    self.cleanLine = [self info:cm]; self.cleanLeft = [self info:cm];
    // v6.6: the language of every text of the menu (the two names are shown in their own language, so either can be found)
    NSMenuItem* langItem = [m addItemWithTitle:T(@"表示言語 ／ Language") action:nil keyEquivalent:@""];
    NSMenu* lgm = [NSMenu new]; lgm.autoenablesItems = NO;
    for (NSArray* p in @[@[@"日本語", @"ja"], @[@"English", @"en"]]) {
        NSMenuItem* i = [lgm addItemWithTitle:p[0] action:@selector(setLanguage:) keyEquivalent:@""]; i.target = self; i.representedObject = p[1];
        i.state = [p[1] isEqualToString:@"en"] == english() ? NSControlStateValueOn : NSControlStateValueOff;
    }
    langItem.submenu = lgm;
    [m addItem:[NSMenuItem separatorItem]];
    m = [self group:m title:T(@"上級者向け（通常は変更不要）")];
    NSMenuItem* h2 = [self info:m]; h2.title = T(@"受付フォルダーのファイルを実行する装置");
    self.gpuItem = [self add:m title:T(@"　GPU（標準）") action:@selector(setGpu)];
    self.cpuItem = [self add:m title:T(@"　CPU（低速。確認用）") action:@selector(setCpu)];
    self.gpuWhy = [self info:m]; self.gpuAgain = [self add:m title:T(@"　GPU をもう一度確かめる") action:@selector(checkGpuAgain)]; self.gpuWhy.hidden = self.gpuAgain.hidden = YES;   // v6.23
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* h5 = [self info:m]; h5.title = T(@"計算に使用できる本体メモリー");
    // The slider.
    NSMenuItem* sl = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSView* sv = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 344, 52)];
    self.memSliderLabel = [NSTextField labelWithString:T(@"自動")];
    self.memSliderLabel.frame = NSMakeRect(14, 30, 320, 18); self.memSliderLabel.font = [NSFont menuFontOfSize:0];
    self.memSlider = [NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(memSliderMoved:)];
    self.memSlider.frame = NSMakeRect(12, 4, 320, 24); self.memSlider.continuous = YES; self.memSlider.allowsTickMarkValuesOnly = YES;
    [sv addSubview:self.memSliderLabel]; [sv addSubview:self.memSlider];
    sl.view = sv; [m addItem:sl];
    m = [self group:top title:T(@"トラブル対応")];
    [self add:m title:T(@"ファイルを検査…") action:@selector(checkFiles)];   // v6.7
    [self add:m title:T(@"状態と設定を再作成…") action:@selector(remakeState)];   // v6.7
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* hv = [self info:m]; hv.title = [NSString stringWithFormat:T(@"バージョン：%@"), T(kVersion)];
    NSMenuItem* h0 = [self info:m]; h0.title = T(@"GohanKuuda（実験用 CUDA 方式。NVIDIA の CUDA ではありません）");
    m = top;
    [self add:m title:T(@"説明と資料…") action:@selector(showPapers)];   // v6.27
    [m addItem:[NSMenuItem separatorItem]];
    self.pauseItem = [self add:m title:T(@"一時停止") action:@selector(togglePause)];
    if (gKit) [self add:m title:T(@"GohanKuuda を取り除く…") action:@selector(takeOff)];   // v6.25; v6.26: not hidden among the settings
    NSMenuItem* q = [m addItemWithTitle:T(@"GohanKuuda を終了") action:@selector(quit) keyEquivalent:@"q"]; q.target = self;
    self.item.menu = m;
    self.memSteps = nil; self.diskSteps = nil;
    [self rebuildPlaces]; [self rebuildMemSlider]; [self rebuildDiskSlider];
}
- (void)setLanguage:(NSMenuItem*)i {
    NSString* v = [i.representedObject isEqualToString:@"en"] ? @"en" : @"ja";
    [[NSUserDefaults standardUserDefaults] setObject:v forKey:@"uiLanguage"];
    [self buildMenu]; [self buildMainMenu]; [self.buttons rebuild]; [self.papers rebuild]; self.lastSeen = nil; [self.mini rebuild]; [self refresh];
}
// v6.20: with the window open the app has a menu bar of its own (Command-W closes the window, the service goes on)
- (void)buildMainMenu {
    NSMenu *bar = [NSMenu new], *app = [NSMenu new], *file = [[NSMenu alloc] initWithTitle:T(@"ファイル")], *edit = [[NSMenu alloc] initWithTitle:T(@"編集")], *help = [[NSMenu alloc] initWithTitle:T(@"ヘルプ")]; for (NSMenu* m in @[app, file, edit, help]) { NSMenuItem* i = [NSMenuItem new]; i.submenu = m; [bar addItem:i]; }
    [app addItemWithTitle:T(@"GohanKuuda について") action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""]; [app addItem:[NSMenuItem separatorItem]];
    if (gKit) { [app addItemWithTitle:T(@"GohanKuuda を取り除く…") action:@selector(takeOff) keyEquivalent:@""].target = self; [app addItem:[NSMenuItem separatorItem]]; }   // v6.25
    [app addItemWithTitle:T(@"GohanKuuda を隠す") action:@selector(hide:) keyEquivalent:@"h"]; [app addItem:[NSMenuItem separatorItem]];
    [app addItemWithTitle:T(@"GohanKuuda を終了（常駐も終わります）") action:@selector(quit) keyEquivalent:@"q"].target = self; [file addItemWithTitle:T(@"窓を閉じる（常駐は続きます）") action:@selector(performClose:) keyEquivalent:@"w"];
    [edit addItemWithTitle:T(@"コピー") action:@selector(copy:) keyEquivalent:@"c"]; [edit addItemWithTitle:T(@"すべてを選択") action:@selector(selectAll:) keyEquivalent:@"a"];
    [edit addItem:[NSMenuItem separatorItem]]; [edit addItemWithTitle:T(@"検索…") action:@selector(performTextFinderAction:) keyEquivalent:@"f"].tag = NSTextFinderActionShowFindInterface; [edit addItemWithTitle:T(@"次を検索") action:@selector(performTextFinderAction:) keyEquivalent:@"g"].tag = NSTextFinderActionNextMatch;   // v6.27
    [help addItemWithTitle:T(@"説明と資料…") action:@selector(showPapers) keyEquivalent:@"?"].target = self; NSApp.mainMenu = bar;
}
// v6.20: the icon was opened again while the app runs
- (BOOL)applicationShouldHandleReopen:(NSApplication*)a hasVisibleWindows:(BOOL)seen { if (self.openReady) [self showButtons]; return NO; }
/// Only one copy at a time: YES when this one may go on
- (BOOL)alone {
    NSRunningApplication* other = nil; for (NSRunningApplication* r in [NSRunningApplication runningApplicationsWithBundleIdentifier:gBundleId ?: @""]) if (r.processIdentifier != getpid() && !r.terminated) other = r;
    if (!other) return YES;
    NSString *me = [NSBundle mainBundle].bundlePath, *it = other.bundleURL.path ?: @"?"; if ([it isEqualToString:me]) { [other activateWithOptions:0]; return NO; }
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"atLogin"]) return NO;
    if ([self mayAskToMove] && [it isEqualToString:[applicationsFolder() stringByAppendingPathComponent:nameOf(infoOf(me))]]) { self.before = other; return YES; }   // v6.24: wentToApplications asks one question for both
    NSAlert* a = [NSAlert new]; a.messageText = T(@"別の場所の GohanKuuda が動いています"); a.informativeText = [NSString stringWithFormat:T(@"動いている物：%@\n今開いた物：%@\n\n二つを同時に使うことはできません。切り替えると、動いているほうの計算は停止します。"), it, me];
    [a addButtonWithTitle:T(@"こちらに切り替える")]; [a addButtonWithTitle:T(@"そのまま")]; if ([self answer:a] != NSAlertFirstButtonReturn) return NO;
    return [self end:other];
}
- (BOOL)end:(NSRunningApplication*)other {
    [other terminate]; for (int i = 0; i < 200 && !other.terminated; ++i) [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.1]];
    if (other.terminated) { gChosen = YES; return YES; }
    [self placeAlert:T(@"GohanKuuda を準備できませんでした") text:T(@"もう一方の GohanKuuda が終了しませんでした。")]; return NO;
}
- (BOOL)mayAskToMove {
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; NSString* me = [NSBundle mainBundle].bundlePath;
    return !inApplications(me) && ![d boolForKey:@"atLogin"] && !self.openQueue.count && ![[d stringForKey:@"moveAsked"] isEqualToString:infoOf(me)[@"CFBundleVersion"] ?: @"?"];
}
/// v6.22: YES when the copy in the Applications folder takes over, and this one ends.
/// v6.24: the question says which version is there and which
/// one comes; an earlier version of an administrator is replaced too, after macOS has asked for the password; and as long as the new version is not in,
/// the message says so and offers the ways on, instead of opening from here as if all were well.
- (BOOL)wentToApplications {
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; NSString* me = [NSBundle mainBundle].bundlePath; NSDictionary* mine = infoOf(me) ?: @{}; NSString *build = mine[@"CFBundleVersion"] ?: @"?", *now = versionOf(mine);
    if (![self mayAskToMove]) return NO;
    NSString *dir = applicationsFolder(), *at = [dir stringByAppendingPathComponent:nameOf(mine)]; NSDictionary* there = infoOf(at); if (![there[@"CFBundleIdentifier"] isEqual:mine[@"CFBundleIdentifier"]]) there = nil;
    NSString* was = there ? versionOf(there) : nil; const NSInteger newer = there ? [there[@"CFBundleVersion"] integerValue] - build.integerValue : -1; NSAlert* a = [NSAlert new];
    if (there && !newer && !sameApp(me, at)) was = [was stringByAppendingString:T(@"（中身が違います）")];
    else if (there && newer >= 0) {   // the same or a newer version is there: the unpacked file was opened again
        a.messageText = [NSString stringWithFormat:newer ? T(@"もっと新しい %@ が、「アプリケーション」に入っています") : T(@"%@ は、もう「アプリケーション」に入っています"), was];
        a.informativeText = newer ? [NSString stringWithFormat:T(@"今開いたのは、古いほうの %@ です。"), now] : T(@"今開いたのは、展開したファイルのほうです。入れ直す必要はありません。");
        [a addButtonWithTitle:T(@"入っているほうを開く")]; [a addButtonWithTitle:T(@"今開いたほうを使う")];
        if ([self answer:a] == NSAlertFirstButtonReturn) return self.before ? [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:at]] : openAfterMe(at);
        if (self.before && ![self end:self.before]) return YES;
        [d setObject:build forKey:@"moveAsked"]; return NO;
    }
    a.messageText = was ? [NSString stringWithFormat:T(@"入っている %@ を、新しい %@ に替えますか？"), was, now] : T(@"「アプリケーション」に入れて使いますか？");
    a.informativeText = was ? T(@"「アプリケーション」フォルダーの前の版は、ゴミ箱に移します。設定と計算の結果は、そのまま残ります。") : T(@"「アプリケーション」フォルダーに入れると、次からはそこから開けます。展開したファイルは、そのまま残ります。");
    if (was && needsAdmin(at)) a.informativeText = [a.informativeText stringByAppendingFormat:@"\n\n%@", T(@"前の版は管理者が入れた物なので、このあと macOS がパスワードを尋ねます。パスワードは macOS だけが受け取り、GohanKuuda には渡りません。")];
    if (self.before) a.informativeText = [a.informativeText stringByAppendingFormat:@"\n\n%@", T(@"前の版は、いま動いています。替えるときに終了し、実行中の計算があれば止まります。")];
    [a addButtonWithTitle:was ? T(@"替える") : T(@"入れる")]; [a addButtonWithTitle:self.before ? T(@"前の版のまま") : was ? T(@"替えずに使う") : T(@"入れずに使う")];
    const BOOL yes = [self answer:a] == NSAlertFirstButtonReturn; if (self.before && (!yes || ![self end:self.before])) return YES;   // the earlier one goes on, this one ends
    if (!yes) { [d setObject:build forKey:@"moveAsked"]; return NO; }
    for (;;) {
        NSString *why = nil, *to = placeIn(me, dir, &why); if (to) return openAfterMe(to);
        NSAlert* b = [NSAlert new]; b.alertStyle = NSAlertStyleWarning; b.messageText = was ? [NSString stringWithFormat:T(@"まだ %@ のままです。%@ には替わっていません"), was, now] : T(@"まだ「アプリケーション」に入っていません");
        b.informativeText = [NSString stringWithFormat:T(@"理由：%@\n\n「Finder で入れる」を押すと、必要な窓を開き、手順を出します。"), why ?: @"?"];
        [b addButtonWithTitle:T(@"もう一度")]; [b addButtonWithTitle:T(@"Finder で入れる")]; [b addButtonWithTitle:was ? T(@"替えずに使う") : T(@"入れずに使う")];
        const NSModalResponse r = [self answer:b]; if (r == NSAlertFirstButtonReturn) continue;
        if (r != NSAlertSecondButtonReturn) { [d setObject:build forKey:@"moveAsked"]; return NO; }
        if ([self byHand:me into:dir at:at]) return openAfterMe(at);
    }
}
/// v6.24: the person puts it in with the Finder. The steps stay on the screen until the copy is whole (YES) or the person gives up (NO).
- (BOOL)byHand:(NSString*)me into:(NSString*)dir at:(NSString*)at {
    [self showInFinder:me and:dir];
    NSAlert* a = [NSAlert new]; a.messageText = T(@"Finder で「アプリケーション」に入れてください");
    a.informativeText = T(@"1. Finder で選ばれている GohanKuuda を、「アプリケーション」の窓まで引っ張って、離します。\n2.「置き換える」と出たら、押します。\n3. パスワードを尋ねられたら、入れます。\n\n入ると、この表示は自動で閉じて、新しい版が開きます。");
    [a addButtonWithTitle:T(@"やめる")]; a.window.level = NSFloatingWindowLevel;
    __block BOOL in = NO; NSTimer* t = [NSTimer timerWithTimeInterval:1 repeats:YES block:^(NSTimer*) { if (in || !sameApp(me, at)) return; in = YES; [NSApp stopModalWithCode:NSModalResponseStop];
        [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:NO]; }];   // from a timer, the end is only seen after an event
    [[NSRunLoop currentRunLoop] addTimer:t forMode:NSRunLoopCommonModes]; [self answer:a]; [t invalidate]; return in;
}
- (void)showInFinder:(NSString*)me and:(NSString*)dir { NSWorkspace* w = NSWorkspace.sharedWorkspace; [w openURL:[NSURL fileURLWithPath:dir isDirectory:YES]]; [w activateFileViewerSelectingURLs:@[[NSURL fileURLWithPath:me]]]; }
- (void)applicationDidFinishLaunching:(NSNotification*)n {
    if (gKit) {
        if (![self alone]) exit(0);
        if ([self wentToApplications]) exit(0);
        if (NSString* e = prepareKit(gKit, gRoot)) { [self placeAlert:T(@"GohanKuuda を準備できませんでした") text:e]; exit(1); }
    }
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    [d registerDefaults:@{@"device": @"gpu", @"runLimit": @60, @"memFraction": @100, @"memLimitMiB": @0, @"diskLimit": @"off", @"cleanDays": @(-1)}];
    self.item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    [self buildMenu]; [self buildMainMenu];
    NSImage* icon = riceBowlIcon();
    if (icon) {
        self.greenIcon = tinted(icon, NSColor.systemGreenColor); self.blueIcon = tinted(icon, cpuColor(NO));
        self.lightBlueIcon = tinted(icon, cpuColor(YES)); self.redIcon = tinted(icon, NSColor.systemRedColor);
        [icon setTemplate:YES]; self.icon = icon;
        self.item.button.image = icon; self.item.button.imagePosition = NSImageLeft;
    }
    // pkill, logout scripts and the swap procedure end the app with SIGTERM, which does not go through
    // applicationWillTerminate: the service was left running (iMac, 2026-11-11). The signals now
    // take the same way as the quit button. The empty handler (not SIG_IGN) keeps the default for the child programs.
    self.signalSources = [NSMutableArray new];
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction sa = {}; sa.sa_handler = [](int) {}; sigaction(sig, &sa, nullptr);
        dispatch_source_t src = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, sig, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(src, ^{ [self quit]; });
        dispatch_resume(src); [self.signalSources addObject:src];
    }
    fixLoginAgent(); asideMetalCache();   // v6.8 (A, F)
    watch::start();   // v6.26
    [self startService];
    [NSTimer scheduledTimerWithTimeInterval:1 target:self selector:@selector(refresh) userInfo:nil repeats:YES];
    [self refresh];
    const BOOL quiet = [d boolForKey:@"atLogin"] || (n && ![n.userInfo[NSApplicationLaunchIsDefaultLaunchKey] ?: @YES boolValue]);
    later(^{ const BOOL files = self.openQueue.count; self.openReady = YES; [self askFiles:@[]]; if (!files && !quiet) [self showButtons]; });   // files that came with the launch; without them the window opens
}
- (void)startService {
    if (self.service.running) return;
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    [self writeSettings];   // the file is what the service reads; the environment below is only for an older service
    NSTask* t = [NSTask new];
    t.executableURL = [NSURL fileURLWithPath:sub(@"gohankuuda_resident")];
    t.arguments = @[gRoot, sub(@"engine")];
    NSMutableDictionary* env = [[[NSProcessInfo processInfo] environment] mutableCopy];
    env[@"DEFAULT_DEVICE"] = [d stringForKey:@"device"];
    env[@"RUN_LIMIT"] = [NSString stringWithFormat:@"%ld", (long)[d integerForKey:@"runLimit"]];
    env[@"MEM_FRACTION"] = [NSString stringWithFormat:@"%ld", (long)[d integerForKey:@"memFraction"]];
    env[@"MEM_LIMIT_MIB"] = [NSString stringWithFormat:@"%ld", (long)std::max<long>(0, [d integerForKey:@"memLimitMiB"])];
    t.environment = env;
    t.standardOutput = [NSFileHandle fileHandleForWritingAtPath:@"/dev/null"];
    t.standardError = [NSFileHandle fileHandleForWritingAtPath:@"/dev/null"];
    // Exit value 3 is the service's "another copy is already running for this folder": a service left by an earlier
    // menu still holds the lock. Say so in the menu instead of only "stopped", and try again every 5 seconds (refresh).
    t.terminationHandler = ^(NSTask* done) {
        BOOL clash = done.terminationReason == NSTaskTerminationReasonExit && done.terminationStatus == 3;
        dispatch_async(dispatch_get_main_queue(), ^{
            if (done != self.service) return;
            if (clash && !self.serviceClash) NSLog(@"the service could not start: another copy is already running for %@", gRoot);
            self.serviceClash = clash; [self refresh];
        });
    };
    NSError* e = nil;
    if (![t launchAndReturnError:&e]) { NSLog(@"cannot start the service: %@", e); return; }
    self.service = t; self.clashTried = [NSDate timeIntervalSinceReferenceDate];
}
- (void)stopService {
    if (!self.service.running) return;
    kill(self.service.processIdentifier, SIGTERM);
    for (int i = 0; i < 100 && self.service.running; ++i) [NSThread sleepForTimeInterval:0.1];
    if (self.service.running) kill(self.service.processIdentifier, SIGKILL);
}
// Settings go to <root>/settings.txt (temporary file, then rename: never half written). The service reads it when it starts
// a job, and again while the job runs (v6.12): a changed time or amount that stays for 2 seconds holds for that job too
//. It replaces v2's restart-when-idle, which judged
// "idle" from a status file up to 1 s old and could stop a job the service had just taken.
- (void)writeSettings {
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    NSString* device = [[d stringForKey:@"device"] isEqualToString:@"cpu"] ? @"cpu" : @"gpu";
    long runLimit = std::min<long>(86400, std::max<long>(1, [d integerForKey:@"runLimit"]));
    long limitMiB = std::min<long>(1L << 30, std::max<long>(0, [d integerForKey:@"memLimitMiB"]));
    long fraction = std::min<long>(100, std::max<long>(10, [d integerForKey:@"memFraction"]));
    NSString* dl = [d stringForKey:@"diskLimit"] ?: @"off";
    if (!([dl isEqualToString:@"off"] || [dl isEqualToString:@"max"] || (dl.longLongValue >= 1 && dl.longLongValue <= (1LL << 30)))) dl = @"off";
    NSString* text = [NSString stringWithFormat:@"device=%@\nrun_limit=%ld\nmem_limit_mib=%ld\nmem_fraction=%ld\ndisk_limit=%@\nclean_days=%@\n", device, runLimit, limitMiB, fraction, dl,
                      cleanDays() < 0 ? @"auto" : @(std::min<long>(3650, cleanDays()))];
    NSString* dir = [d stringForKey:@"diskDir"];   // v6.10: without it the service uses its own folder at the top of the chosen disk
    if (dir.length && ![dl isEqualToString:@"off"]) places::again(dir.fileSystemRepresentation);
    if (dir.length && strlen(dir.fileSystemRepresentation) < 240) text = [text stringByAppendingFormat:@"disk_dir=%@\n", dir];
    NSString* tmp = sub(@".settings.txt.tmp");
    if ([text writeToFile:tmp atomically:NO encoding:NSUTF8StringEncoding error:nil]) rename(tmp.fileSystemRepresentation, sub(@"settings.txt").fileSystemRepresentation);
}
- (void)settingsChanged { [self writeSettings]; [self refresh]; }
// v6.12: the running job's name goes to <root>/stop_job; the service stops only a job of that name (never the next one).
- (void)stopJob {
    KV s = readKV(sub(@"status.txt")); if (s["job"].empty() || s["state"] == "idle" || s["state"] == "stopped") return;
    NSString* tmp = sub(@".stop_job.tmp");
    if ([ns(s["job"]) writeToFile:tmp atomically:NO encoding:NSUTF8StringEncoding error:nil]) rename(tmp.fileSystemRepresentation, sub(@"stop_job").fileSystemRepresentation);
    [self refresh];
}
// v6.17: clean_days=auto: a day, and the limit that the service works out from the free disk space (Cleanup.h: allowance)
// v6.16: the service sees <root>/clean_now between two jobs, removes it and then the leftover files older than an hour.
- (void)cleanNow { if (self.service.running) close(open(sub(@"clean_now").fileSystemRepresentation, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644)); [self refresh]; }
- (void)setClean:(NSMenuItem*)i { [[NSUserDefaults standardUserDefaults] setInteger:i.tag forKey:@"cleanDays"]; [self settingsChanged]; }
/// v6.26: the four steps, in the menu and in the window. A job that has ended stays lit at the last step for 6 seconds.
- (void)showFlow:(KV)s program:(const std::string&)mode alive:(BOOL)alive {
    const NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate]; NSString *job = ns(s["job"]), *key = [NSString stringWithFormat:@"%s %@", s["state"].c_str(), job]; const BOOL busy = s["state"] == "building" || s["state"] == "running" || s["state"] == "waiting";
    if (busy && job.length) { self.flowJob = job; self.flowEnded = nil; } else if (self.flowJob) { self.flowEnded = self.flowJob; self.flowJob = nil; }
    if (![key isEqualToString:self.flowKey]) { self.flowKey = key; self.flowSince = now; }
    std::string verdict; if (self.flowEnded) { verdict = readKV([[sub(@"outbox") stringByAppendingPathComponent:self.flowEnded] stringByAppendingPathComponent:@"result.txt"])["verdict"]; if (now - self.flowSince > 6 || verdict.empty()) { if (now - self.flowSince > 6) self.flowEnded = nil; verdict.clear(); } }
    int queue = 0; if (!busy) for (NSString* n in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"inbox") error:nil]) queue += ![n hasPrefix:@"."];
    const FlowNow f = flowOf(s, mode, [[[NSUserDefaults standardUserDefaults] stringForKey:@"device"] isEqualToString:@"cpu"], alive, self.paused, queue, verdict.empty() ? nil : self.flowEnded, verdict, int(now - self.flowSince));
    [self.flow put:f]; [self.buttons.flow put:f]; self.flowEnd = f.on && !busy && !verdict.empty() && !f.wait ? f.bad ? 2 : 1 : 0; self.flowLine = f.line; self.flowBad = f.bad;
}
/// v6.28: the small window. The seconds are kept also while it is closed, so it opens with the last two minutes.
- (BOOL)wantsMini { return ![[NSUserDefaults standardUserDefaults] boolForKey:@"miniOff"]; }
- (void)showPulse:(KV)s program:(KV)p last:(NSString*)last alive:(BOOL)alive {
    PulseNow n; const std::string &st = s["state"], &ps = p["state"]; const BOOL run = alive && st == "running", busy = alive && (run || st == "building" || st == "waiting"), can = alive && !self.paused; const time_t now = time(nullptr); if (!self.since) self.since = now;
    n.how = !run ? 0 : ps == "gpu" ? 1 : ps == "cpu" ? 2 : ps == "both" ? 3 : 0; n.util = self.util; addBeat(_beats, now, self.util, n.how);
    if (![last ?: @"" isEqualToString:self.lastSeen]) {   // a new result, or the first look
        const BOOL first = !self.lastSeen; self.lastSeen = last ?: @""; self.lastWords = nil; int runs = 0;
        if (last) { KV r = readKV([[sub(@"outbox") stringByAppendingPathComponent:last] stringByAppendingPathComponent:@"result.txt"]); self.lastWords = lastText(last, r); if (!self.lastWords) self.lastSeen = nil; if (!first && r["run"].size()) markBeats(_beats, resultTime(r["finished"]), atol(r["run_seconds"].c_str()), r["device"] == "cpu" ? 2 : 1); }   // not written yet: look again
        NSDateFormatter* f = [NSDateFormatter new]; f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; f.dateFormat = @"yyyyMMdd_HHmmss"; NSString* from = [f stringFromDate:[NSDate dateWithTimeIntervalSince1970:self.since]];
        for (NSString* d in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"outbox") error:nil]) runs += ![d hasPrefix:@"."] && [d compare:from] != NSOrderedAscending; self.runs = runs;
    }
    if (self.proofBefore) {
        const BOOL there = busy || [[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"inbox") error:nil].count; self.proofIdle = there ? 0 : self.proofIdle + 1;
        for (NSString* d in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"outbox") error:nil]) {
            if ([self.proofBefore containsObject:d] || ![jobName(d) isEqualToString:@"sample_small"]) continue;
            NSString* at = [sub(@"outbox") stringByAppendingPathComponent:d]; KV r = readKV([at stringByAppendingPathComponent:@"result.txt"]); const std::string v = r["verdict"]; if (v.empty()) continue;
            NSString *dev = r["device"] == "cpu" ? @"CPU" : @"GPU", *log = [NSString stringWithContentsOfFile:[at stringByAppendingPathComponent:@"run.log"] encoding:NSUTF8StringEncoding error:nil]; const BOOL right = v == "finished (exit 0)" && [[log componentsSeparatedByString:@"\n"] containsObject:@"small bad=0 err=0"];
            self.proofBefore = nil; self.proofBad = !right; self.proof = right ? [NSString stringWithFormat:T(@"✓ 1,048,576 個の答えが、すべて正しい（%@、%@）"), dev, clockText(resultTime(r["finished"]))] : [NSString stringWithFormat:T(@"! 確かめられませんでした（%@）：%@"), dev, [log containsString:@"small bad="] ? T(@"答えが違いました") : reasonText(v)]; self.proofJob = d; break;
        }
        if (self.proofBefore && (self.proofIdle > 10 || !can)) { self.proofBefore = nil; self.proofBad = YES; self.proof = [NSString stringWithFormat:T(@"! 確かめられませんでした（%@）：%@"), @"—", T(@"計算が始まりませんでした")]; self.proofJob = last; }
    } else if (self.proof && ((busy && ![ns(s["job"]) isEqualToString:self.proofJob]) || (last && self.proofJob && ![last isEqualToString:self.proofJob]))) self.proof = nil;   // the next calculation: its result is shown then
    n.wait = alive && st == "waiting"; n.bad = self.flowBad; n.off = !can; n.beats = _beats; n.last = self.lastWords; n.proof = self.proof; n.proofBad = self.proofBad;
    if (run) {
        NSString *where = n.how == 2 ? @"CPU" : n.how == 3 ? T(@"GPU と CPU") : n.how ? @"GPU" : gpuOff(s) || s["device"] == "cpu" ? @"CPU" : @"GPU", *k = kernelName(p["task"]), *j = shown(jobName(ns(s["job"])), 28);
        n.line = [NSString stringWithFormat:T(@"%@ で計算しています（%d 秒）"), where, int([NSDate timeIntervalSinceReferenceDate] - self.flowSince)]; n.more = k ? [NSString stringWithFormat:T(@"CUDA の関数「%@」を実行中（%@）"), k, j] : [NSString stringWithFormat:T(@"CUDA のプログラム「%@」を実行中"), j];
    } else if (can && st == "idle" && !self.flowEnd && !self.flowBad) { n.line = T(@"待機中です。今は計算していません"); n.more = [NSString stringWithFormat:T(@".cu を渡すと計算が始まります。起動してから %d 回"), self.runs]; }
    else { n.line = self.flowEnd == 1 ? T(@"計算が終わりました") : self.flowEnd == 2 ? T(@"計算できませんでした") : self.flowLine; n.more = self.flowEnd ? self.flowLine : nil; if (self.flowEnd == 1 || (can && st == "building")) n.how = 1; }
    if (!alive && self.service.running && now - self.since < 10) { n.line = T(@"起動しています…"); n.more = nil; n.bad = false; }
    if (self.proof && !self.proofBad && !busy) n.more = T(@"試した計算：数を 3 倍して番号を足す（sample_small.cu）");   // as asked
    const BOOL big = self.buttons.window.visible; if (!big) self.miniForced = NO; const BOOL on = self.openReady && self.wantsMini && (!big || self.miniForced); self.miniItem.state = self.wantsMini ? NSControlStateValueOn : NSControlStateValueOff;   // openReady: not for a moment before the large window opens
    [self showMini:on]; self.proveItem.enabled = self.mini.prove.enabled = can && !busy && !self.proofBefore; if (self.proofBefore) n.proof = T(@"100 万個を計算して、答えを比べています…"), n.proofBad = false; if (on) [self.mini.view put:n];
}
- (void)showMini:(BOOL)on { if (on && !self.mini) { self.mini = [GKMini new]; self.mini.host = self; } [self.mini show:on]; }
- (void)toggleMini { NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; const BOOL on = !self.wantsMini; [d setBool:!on forKey:@"miniOff"]; self.miniForced = on; [self refresh]; }
- (void)miniClosed { if (self.leaving) return; [[NSUserDefaults standardUserDefaults] setBool:YES forKey:@"miniOff"]; self.miniItem.state = NSControlStateValueOff; }
- (void)proveFromMenu { [[NSUserDefaults standardUserDefaults] setBool:NO forKey:@"miniOff"]; self.miniForced = YES; [self proveIt]; }
- (void)proveIt {
    KV s = readKV(sub(@"status.txt")); if (self.proofBefore || self.paused || !self.service.running) { [self refresh]; return; }
    self.proof = nil; self.proofIdle = 0; NSSet* before = [NSSet setWithArray:[[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"outbox") error:nil] ?: @[]]; NSString* at = [self.samplesAt stringByAppendingPathComponent:@"sample_small.cu"];
    const BOOL cpu = gpuOff(s) || [[[NSUserDefaults standardUserDefaults] stringForKey:@"device"] isEqualToString:@"cpu"]; if ([self accept:@[[NSURL fileURLWithPath:at]] device:cpu ? @"cpu" : @"gpu"]) self.proofBefore = before; [self refresh];
}
- (NSString*)lastJob {
    NSArray* all = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"outbox") error:nil] sortedArrayUsingSelector:@selector(compare:)];
    for (NSString* d in all.reverseObjectEnumerator) if (![d hasPrefix:@"."]) return d;
    return nil;
}
- (NSString*)fakeText:(KV)s program:(KV)p {
    NSString* dl = [[NSUserDefaults standardUserDefaults] stringForKey:@"diskLimit"] ?: @"off";
    uint64_t room = strtoull(s["chosen_room"].c_str(), nullptr, 10), used = strtoull(p["disk_used_by_us"].c_str(), nullptr, 10), cap = strtoull(p["disk_cap"].c_str(), nullptr, 10);
    if (!cap) cap = [dl isEqualToString:@"off"] ? 0 : [dl isEqualToString:@"max"] ? room : std::min<uint64_t>(uint64_t(dl.longLongValue) << 20, room);   // a running job keeps the cap it started with
    return cap < safemax::kStep ? nil : [NSString stringWithFormat:T(@"擬似VRAM %@ / %@"), used ? memText(double(used)) : @"0", memText(double(cap))];
}
- (void)refresh {
    if (self.leaving) return;
    // v6.7: the folder was moved while this menu runs: say so once in a popup; the menu item stays until it is settled
    const BOOL gone = rootGone();
    if (gone) { self.movedItem.hidden = NO; if (!self.movedAsked) { self.movedAsked = YES; later(^{ [self askMoved]; }); } }
    else if (self.movedAsked || !self.movedItem.hidden) { self.movedAsked = NO; self.movedItem.hidden = YES; }   // it is back where it was
    KV s = readKV(sub(@"status.txt"));
    self.state = s["state"];
    long age = s["time"].empty() ? 9999 : long(time(nullptr)) - atol(s["time"].c_str());
    BOOL alive = self.service.running;
    NSString* serviceText; NSString* serviceLabel = nil;
    if (self.paused) { serviceText = T(@"一時停止中です（受付フォルダーのファイルは、再開後に実行します）"); serviceLabel = T(@"停止中"); }
    else if (!alive && self.serviceClash) {
        serviceText = T(@"以前の常駐プログラムが残っているため、新しく起動できません。以前のもの（gohankuuda_resident）が終了すると、自動で起動し直します"); serviceLabel = T(@"常駐が重複");
        if ([NSDate timeIntervalSinceReferenceDate] - self.clashTried >= 5) [self startService];
    }
    else if (!alive) { serviceText = T(@"常駐プログラムが停止しています"); serviceLabel = T(@"常駐が停止"); }
    else if (self.state == "building" && s["gpu_state"] == "checking") { serviceText = T(@"この GPU で正しく計算できるかを確かめています（最初の一回だけ）…"); serviceLabel = @"GPU"; }   // v6.23
    else if (self.state == "building") { serviceText = [NSString stringWithFormat:T(@"組み立て中：%@"), ns(s["job"])]; serviceLabel = T(@"組み立て中"); }
    else if (self.state == "running") serviceText = [NSString stringWithFormat:T(@"実行中：%@"), ns(s["job"])];
    else if (self.state == "waiting") { serviceText = [NSString stringWithFormat:T(@"負荷が下がるまで待機中：%@"), ns(s["job"])]; serviceLabel = T(@"空き待ち"); }
    else if (self.state == "idle" && age < 10) serviceText = T(@"待機中です。受付フォルダーに .cu を入れると実行します");
    else { serviceText = T(@"状態を読み込めません"); serviceLabel = @"?"; }
    if (gone) { serviceText = T(@"フォルダーが移動したため、状態を読み込めません"); serviceLabel = T(@"移動"); }   // v6.7: the reason, instead of "?"
    BOOL busyNow = self.state == "building" || self.state == "running" || self.state == "waiting";
    if (busyNow) serviceText = [serviceText stringByAppendingString:T(@"（時間と量の変更は、約 2 秒後にこの計算にも適用されます。使用量より小さくすると停止します）")];
    self.serviceLine.title = serviceText;

    // The program's own status file: the running job's, else the last job's.
    NSString* last = [self lastJob];
    BOOL busy = self.state == "running" || self.state == "building" || self.state == "waiting";
    NSString* progPath = busy && !s["job"].empty() ? [[sub(@"work") stringByAppendingPathComponent:ns(s["job"])] stringByAppendingPathComponent:@"ssd2cuda.status"]
                       : last ? [[sub(@"outbox") stringByAppendingPathComponent:last] stringByAppendingPathComponent:@"ssd2cuda.status"] : nil;
    KV p = progPath ? readProgramStatus(progPath) : KV();
    if (p.empty()) p["state"] = "idle";
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
    if (self.utilAt == 0 || now - self.utilAt >= 0.9) { self.util = gpuUtilization(); self.utilAt = now; }
    int util = self.util;
    const std::string& pst = p["state"];
    BOOL dark = isDark(self.item.button.effectiveAppearance);
    NSString *progText, *label;
    if (pst == "gpu" || pst == "both") { progText = pst == "both" ? T(@"GPUとCPUを比較するプログラムが動作中") : T(@"GPU方式のプログラムが動作中"); label = pst == "both" ? T(@"CUDA方式 比較中") : T(@"CUDA方式 GPU計算中"); }
    else if (pst == "cpu") { progText = T(@"CPU方式のプログラムが動作中"); label = T(@"CUDA方式 CPU計算中"); }
    else { progText = T(@"待機中"); label = self.flowEnd == 1 ? T(@"CUDA方式 ✓ 完了") : self.flowEnd == 2 ? T(@"CUDA方式 ! 失敗") : T(@"CUDA方式 待機中"); }   // v6.28: "GPU 3%" was the whole Mac's number and said nothing about CUDA
    const std::string& ending = p["ending"];
    bool abnormalEnd = s2c::monitor::abnormal(ending);
    if (abnormalEnd) {
        progText = ending == "fault" ? T(@"異常終了：ディスク上のメモリーの読み書きに失敗しました。結果は使用しないでください")
                                     : T(@"異常終了：プログラムが途中で消失しました。結果は使用しないでください");
        label = T(@"異常終了");
    } else if (ending == "signal" && pst == "idle") progText = T(@"途中で停止しました。計算は完了していません");
    if (serviceLabel && !abnormalEnd) label = serviceLabel;

    NSFont* font = [NSFont menuBarFontOfSize:0];
    NSMutableAttributedString* title = [NSMutableAttributedString new];
    if (self.icon) {
        self.item.button.image = abnormalEnd ? self.redIcon : pst == "gpu" || pst == "both" ? self.greenIcon
                               : pst == "cpu" ? (dark ? self.lightBlueIcon : self.blueIcon) : self.icon;
        [title appendAttributedString:[[NSAttributedString alloc] initWithString:@" " attributes:@{NSFontAttributeName: font}]];
    }
    NSString* rest = util >= 0 && !abnormalEnd && !serviceLabel && (pst == "gpu" || pst == "both") ? [NSString stringWithFormat:@"%@ %d%%", label, util] : label;
    // v6.10: used / set, from the running program's own
    // status file; a program that has ended holds nothing. Shown while pseudo VRAM is on.
    NSString* fake = [self fakeText:s program:self.state == "running" ? p : KV()];
    if (fake) rest = [NSString stringWithFormat:@"%@ ｜ %@", rest, fake];
    self.item.button.toolTip = fake ? T(@"擬似VRAM（実験用）：使用量 / 設定量\n一度に 256 MB 以上を確保する計算だけが使います。使っていない間は 0 です") : T(@"GohanKuuda の状態です。実験用の CUDA 方式で、NVIDIA の CUDA ではありません");
    [title appendAttributedString:[[NSAttributedString alloc] initWithString:rest
        attributes:abnormalEnd ? @{NSFontAttributeName: font, NSForegroundColorAttributeName: NSColor.systemRedColor} : @{NSFontAttributeName: font}]];
    self.item.button.attributedTitle = title;

    self.progState.attributedTitle = [[NSAttributedString alloc] initWithString:[NSString stringWithFormat:@"SSD2CUDA: %@", progText]
        attributes:abnormalEnd ? @{NSForegroundColorAttributeName: NSColor.systemRedColor} : @{}];
    self.taskLine.title = p["task"].empty() ? T(@"処理: なし") : [NSString stringWithFormat:T(@"処理: %@"), ns(p["task"])];
    // "cuda" in the runtime's status means this project's experimental CUDA-style mode, not NVIDIA CUDA
    //.
    NSString* modeText = p["mode"] == "cuda" ? T(@"実験用 CUDA 方式（NVIDIA の CUDA ではありません）") : ns(p["mode"]);
    self.reasonLine.title = p["mode"].empty() ? T(@"判断: -") : [NSString stringWithFormat:T(@"判断: %@"), modeText];
    self.gpuLine.title = util >= 0 ? [NSString stringWithFormat:T(@"システムのGPU使用率（GPUごとの最大値・他のアプリを含む）: %d%%"), util] : T(@"システムのGPU使用率: 取得できません");
    std::string health = s2c::monitor::health(p);
    NSColor* resourceColor = health == "grey" ? NSColor.systemGrayColor : health == "yellow" ? NSColor.systemYellowColor : health == "red" ? NSColor.systemRedColor : NSColor.labelColor;
    auto bytes = [&](const char* key) -> NSString* { double v; return s2c::monitor::value(p, key, v) ? [NSString stringWithFormat:@"%.1f MiB", v / 1048576.] : ns(p[key].empty() ? "unknown" : p[key]); };
    double disk = s2c::monitor::diskFraction(p), memory = s2c::monitor::memoryFraction(p);
    self.diskBar.doubleValue = disk < 0 ? 0 : disk; self.memoryBar.doubleValue = memory < 0 ? 0 : memory;
    self.diskBar.hidden = disk < 0; self.memoryBar.hidden = memory < 0;
    NSString* suffix = p["stale"] == "1" ? @" (stale snapshot)" : @"";
    self.diskLine.attributedTitle = [[NSAttributedString alloc] initWithString:[NSString stringWithFormat:@"Disk %@ (%@): %@ | used %@%@",
        ns(p["disk_name"]), ns(p["disk_kind"]), ns(p["disk_state"]), disk < 0 ? @"unknown" : [NSString stringWithFormat:@"%.1f%%", disk * 100], suffix]
        attributes:@{NSForegroundColorAttributeName: resourceColor}];
    std::string mh = s2c::monitor::memoryHealth(p);
    NSColor* memoryColor = mh == "grey" ? NSColor.systemGrayColor : memory < 0 || mh == "yellow" ? NSColor.systemYellowColor : mh == "red" ? NSColor.systemRedColor : NSColor.labelColor;
    self.memoryLine.attributedTitle = [[NSAttributedString alloc] initWithString:[NSString stringWithFormat:@"Memory (active + wired + compressed): %@%@",
        memory < 0 ? @"unknown" : [NSString stringWithFormat:@"%.1f%%", memory * 100], suffix] attributes:@{NSForegroundColorAttributeName: memoryColor}];
    self.resourceDetails.title = [NSString stringWithFormat:@"Scratch %@ | disk free %@ / %@", bytes("disk_used_by_us"), bytes("disk_free"), bytes("disk_size")];
    self.memoryDetails.title = [NSString stringWithFormat:@"Memory total %@ | free %@ | inactive %@", bytes("mem_total"), bytes("mem_free"), bytes("mem_inactive")];
    self.memoryOther.title = [NSString stringWithFormat:@"Active %@ | wired %@ | compressed %@ | pressure %@ | page-outs %@", bytes("mem_active"), bytes("mem_wired"),
        bytes("mem_compressed"), ns(p["mem_pressure"].empty() ? "unknown" : p["mem_pressure"]), ns(p["mem_pageouts"].empty() ? "unknown" : p["mem_pageouts"])];
    self.gpuMemoryLine.title = [NSString stringWithFormat:@"GPU allocated %@ | recommended working set %@", bytes("gpu_allocated"), bytes("gpu_working_set")];
    self.diskReason.title = [NSString stringWithFormat:@"PID %@ | %@", ns(p["pid"]), ns(p["disk_reason"])];
    self.diskBar.alphaValue = self.memoryBar.alphaValue = p["stale"] == "1" ? 0.35 : 1;

    // Memory places, the maximum, the budget, and the running job's footprint (numbers from the service's status.txt).
    auto num = [&](const char* k) -> double { return s[k].empty() ? -1 : atof(s[k].c_str()); };
    auto gb = [](double v) -> NSString* { return v < 0 ? T(@"不明") : [NSString stringWithFormat:@"%.2f GiB", v / 1073741824.0]; };
    double total = num("mem_total"), avail = num("mem_available"), reserve = num("mem_reserve"), usable = num("mem_usable");
    double budget = num("mem_budget"), gws = num("gpu_working_set"), gbuf = num("gpu_max_buffer"), gmax = num("gpu_max"), gbud = num("gpu_budget");
    double jb = num("job_budget"), jp = num("job_peak"), dfree = num("disk_free");
    self.memPlaceRam.title = [NSString stringWithFormat:T(@"本体のメモリー：全体 %@、現在使用可能 %@（システムの予備 %@）"), gb(total), gb(avail), gb(reserve)];
    self.ramBar.doubleValue = total > 0 && avail >= 0 ? 1 - avail / total : 0; self.ramBar.hidden = total <= 0;
    self.memPlaceGpu.title = [NSString stringWithFormat:T(@"GPU（%@）：推奨使用量 %@、1 つのバッファーの最大値 %@%@"), (s["gpu_name"].empty() ? T(@"不明") : ns(s["gpu_name"])),
        gb(gws), gb(gbuf), s["gpu_unified"] == "1" ? T(@"、本体のメモリーと共有") : @""];
    self.memPlaceDisk.title = s["disk_mount"].empty() ? T(@"ディスク（擬似VRAM）：未選択")
        : [NSString stringWithFormat:T(@"ディスク（擬似VRAM）：%@、空き %@"), placeName(s["disk_mount"]), gb(dfree)];
    double cap = num("mem_cap"), room = num("disk_room");
    self.memMaxLine.title = [NSString stringWithFormat:T(@"上限：%@（本体の使用可能量 %@ とディスクの余裕 %@ の小さい方）、GPU 用 %@"),
        memText(cap), memText(usable), memText(room), memText(gmax)];
    self.memBudgetLine.title = [NSString stringWithFormat:T(@"次の計算への割り当て量：%@、GPU 用 %@"), memText(budget), memText(gbud)];
    self.budgetBar.doubleValue = total > 0 && budget >= 0 ? budget / total : 0; self.budgetBar.hidden = total <= 0;
    if (jb > 0) {
        self.memJobLine.title = [NSString stringWithFormat:T(@"実行中の計算：最大使用量 %@ ／ 割り当て量 %@"), gb(jp), gb(jb)];
        self.jobBar.doubleValue = jp > 0 ? std::min(1.0, jp / jb) : 0; self.jobBar.hidden = NO;
    } else { self.memJobLine.title = T(@"実行中の計算：なし"); self.jobBar.hidden = YES; }
    if (!self.memSteps) [self rebuildMemSlider];
    if (!self.diskSteps) [self rebuildDiskSlider];

    if (last) {
        KV r = readKV([[sub(@"outbox") stringByAppendingPathComponent:last] stringByAppendingPathComponent:@"result.txt"]);
        std::string v = r["verdict"];
        NSString* jv = v.rfind("finished (exit 0)", 0) == 0 ? T(@"成功") : v.rfind("build failed", 0) == 0 ? T(@"組み立て失敗")
                     : v == "run ended with over the time limit" ? T(@"時間の上限に達したため停止しました") : v == "run ended with over the memory budget" ? T(@"メモリーの割り当て量を超えたため停止しました")
                     : v == "run ended with over the pseudo VRAM limit" ? T(@"擬似VRAM の量を超えたため停止しました") : v.find("stopped from the menu") != std::string::npos ? T(@"メニューから停止しました")
                     : v.empty() ? T(@"記録なし") : [T(@"失敗：") stringByAppendingString:ns(v)];
        self.lastLine.title = [NSString stringWithFormat:T(@"最後の結果：%@（%@、%@）"), last, jv, r["device"] == "cpu" ? @"CPU" : @"GPU"];
    } else self.lastLine.title = T(@"最後の結果：なし");
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    BOOL cpu = [[d stringForKey:@"device"] isEqualToString:@"cpu"];
    self.gpuItem.state = cpu ? NSControlStateValueOff : NSControlStateValueOn;
    self.cpuItem.state = cpu ? NSControlStateValueOn : NSControlStateValueOff;
    const BOOL off = gpuOff(s); self.gpuItem.title = off ? T(@"　GPU（この Mac では使えません。代わりに CPU で計算します）") : T(@"　GPU（標準）");   // v6.23
    self.gpuWhy.hidden = !off; self.gpuWhy.title = [NSString stringWithFormat:T(@"　理由：%@"), gpuReason(s["gpu_why"])]; self.gpuAgain.hidden = !off || s["gpu_state"] == "none";
    if (off) self.memPlaceGpu.title = [NSString stringWithFormat:T(@"GPU：この Mac では使えません（%@）。代わりに CPU で計算します"), gpuReason(s["gpu_why"])];
    long limit = [d integerForKey:@"runLimit"];
    for (NSMenuItem* i in self.limitItems) i.state = i.tag == limit ? NSControlStateValueOn : NSControlStateValueOff;
    const BOOL jobNow = alive && !s["job"].empty() && s["state"] != "idle" && s["state"] != "stopped", asked = [[NSFileManager defaultManager] fileExistsAtPath:sub(@"stop_job")];
    self.stopItem.enabled = jobNow && !asked; self.stopItem.title = jobNow && asked ? T(@"　計算を停止しています…") : T(@"　実行中の計算を停止");
    for (NSMenuItem* i in self.cleanItems) i.state = i.tag == std::max<long>(-1, cleanDays()) ? NSControlStateValueOn : NSControlStateValueOff;
    const BOOL cleanAsked = alive && [[NSFileManager defaultManager] fileExistsAtPath:sub(@"clean_now")];
    self.cleanNowItem.enabled = alive && !cleanAsked;
    self.cleanNowItem.title = !cleanAsked ? T(@"　今すぐ削除（1 時間より前のファイル）") : jobNow ? T(@"　計算が終わったあとに削除します…") : T(@"　削除しています…");
    KV cl = readKV(sub(@"clean.txt")); const long cleanAt = atol(cl["time"].c_str());
    if (cleanAt > 0) {
        const long lastAt = atol(cl["last_time"].c_str());   // the last time that something was deleted
        NSString* when = [NSDateFormatter localizedStringFromDate:[NSDate dateWithTimeIntervalSince1970:lastAt > 0 ? lastAt : cleanAt] dateStyle:NSDateFormatterShortStyle timeStyle:NSDateFormatterShortStyle];
        self.cleanLine.title = lastAt > 0 ? [NSString stringWithFormat:T(@"最後の削除：%@、%@ を削除"), when, memText(strtod(cl["last_bytes"].c_str(), nullptr))]
                                                             : [NSString stringWithFormat:T(@"最後の確認：%@、削除するファイルはありませんでした"), when];
        NSString* kept = memText(strtod(cl["kept_bytes"].c_str(), nullptr)); const double most = strtod(cl["limit"].c_str(), nullptr);
        self.cleanLeft.title = cl["limit"].empty() || cleanDays() >= 0 ? [NSString stringWithFormat:T(@"残っている途中のファイル：%@"), kept]
                             : most > 0 ? [NSString stringWithFormat:T(@"たまっている途中のファイル：%@ ／ 上限 %@"), kept, memText(most)]
                                        : [NSString stringWithFormat:T(@"たまっている途中のファイル：%@（空きが少ないため、1 時間より前のものは残しません）"), kept];
    } else self.cleanLine.title = T(@"最後の削除：まだ行っていません");
    self.cleanLeft.hidden = cleanAt <= 0;
    self.pauseItem.title = self.paused ? T(@"再開") : T(@"一時停止");
    [self.buttons update:s alive:alive paused:self.paused];
    [self showFlow:s program:busy ? p["state"] : std::string() alive:alive && !gone && (busy || age < 10)];   // v6.26
    [self showPulse:s program:busy ? p : KV() last:last alive:alive && !gone && (busy || age < 10)];   // v6.28
    self.loginItem.state = [[NSFileManager defaultManager] fileExistsAtPath:agentPath()] ? NSControlStateValueOn : NSControlStateValueOff;
}
// v6.18: a .cu file opened from the Finder (a double click, "Open With", dropped on the app). It is a program, so nothing runs until
// the person has seen its name and place and pressed one of the two buttons: the default button is Cancel. One question at a time.
- (NSAlert*)runAlert:(NSArray<NSURL*>*)files {
    NSAlert* a = [NSAlert new]; NSMutableArray* lines = [NSMutableArray new]; BOOL outside = NO;
    for (NSURL* u in files) { id q = nil; [u getResourceValue:&q forKey:NSURLQuarantinePropertiesKey error:nil]; outside |= q != nil; [lines addObject:shown(u.path.stringByAbbreviatingWithTildeInPath, 240)]; }
    a.messageText = files.count == 1 ? [NSString stringWithFormat:T(@"「%@」を実行しますか？"), shown(files[0].lastPathComponent, 80)] : [NSString stringWithFormat:T(@"%lu 個の .cu ファイルを実行しますか？"), (unsigned long)files.count];
    [lines addObject:@""]; if (outside) { a.alertStyle = NSAlertStyleCritical; [lines addObject:T(@"注意：インターネットなど、ほかの場所から入手した可能性があるファイルです。")]; }
    [lines addObject:T(@".cu ファイルは、この Mac の上で動くプログラムです。内容が分からない場合は「キャンセル」を選択してください。")];
    if (self.paused) [lines addObject:T(@"一時停止中のため、再開したあとに実行します。")];
    a.informativeText = [lines componentsJoinedByString:@"\n"];
    [a addButtonWithTitle:T(@"キャンセル")]; [a addButtonWithTitle:T(@"GPU で実行")]; [a addButtonWithTitle:T(@"CPU で実行")];   // the safe answer is the default button
    return a;
}
- (NSModalResponse)answer:(NSAlert*)a { a.window.preventsApplicationTerminationWhenModal = NO; [NSApp activateIgnoringOtherApps:YES]; return [a runModal]; }
- (void)askFiles:(NSArray<NSURL*>*)urls {
    if (!self.openQueue) self.openQueue = [NSMutableArray new];
    for (NSURL* u in urls) if (u.isFileURL && self.openQueue.count < 64) { NSURL* r = u.URLByResolvingSymlinksInPath; if (![self.openQueue containsObject:r]) [self.openQueue addObject:r]; }
    if (self.openAsking || !self.openReady) return;   // the open question, or the end of the launch, goes on with the queue
    self.openAsking = YES;
    while (self.openQueue.count) {
        NSMutableArray<NSURL*>* now = [NSMutableArray new]; NSMutableArray* bad = [NSMutableArray new];
        while (self.openQueue.count && now.count < 8) {   // every name is shown, so not more than fit into one question
            NSURL* u = self.openQueue[0]; [self.openQueue removeObjectAtIndex:0]; NSNumber* file = nil; [u getResourceValue:&file forKey:NSURLIsRegularFileKey error:nil]; NSString* n = u.lastPathComponent;
            if (!file.boolValue || [n.pathExtension caseInsensitiveCompare:@"cu"] != NSOrderedSame) [bad addObject:[NSString stringWithFormat:T(@"%@（.cu ファイルではありません）"), shown(n, 80)]];
            else if ([n hasPrefix:@"."]) [bad addObject:[NSString stringWithFormat:T(@"%@（名前が「.」で始まるファイルは実行できません）"), shown(n, 80)]];
            else [now addObject:u];
        }
        if (bad.count) [self placeAlert:T(@"受付フォルダーに追加できなかったものがあります") text:[bad componentsJoinedByString:@"\n"]];
        if (!now.count) continue;
        const NSModalResponse r = [self answer:[self runAlert:now]];
        if (r == NSAlertSecondButtonReturn || r == NSAlertThirdButtonReturn) [self accept:now device:r == NSAlertSecondButtonReturn ? @"gpu" : @"cpu"];
    }
    self.openAsking = NO;
}
- (NSString*)samplesAt { return [[NSBundle mainBundle].resourcePath stringByAppendingPathComponent:@"samples"]; }
- (void)showButtons {
    if (!self.buttons) { self.buttons = [GKButtons new]; self.buttons.host = self; self.buttons.builtinAt = self.samplesAt; }
    [self.buttons show]; [self refresh];
}
// v6.27: what is published on GitHub, inside the app
- (void)showPapers { if (!self.papers) { self.papers = [GKPapers new]; self.papers.host = self; self.papers.at = [NSBundle mainBundle].resourcePath; } [self.papers show]; }
- (void)openWebPage:(NSURL*)u { if ([u.scheme isEqualToString:@"https"]) [[NSWorkspace sharedWorkspace] openURL:u]; }
/// One of the two windows closes: without the other one the app is only in the menu bar again
- (void)windowGone:(NSWindow*)w { for (NSWindow* x in @[self.buttons.window ?: (id)NSNull.null, self.papers.window ?: (id)NSNull.null]) if ((id)x != NSNull.null && x != w && (x.visible || x.miniaturized)) return; NSApp.activationPolicy = NSApplicationActivationPolicyAccessory; }
- (void)choose:(NSString*)device {
    NSOpenPanel* p = [NSOpenPanel openPanel];
    p.canChooseFiles = YES; p.canChooseDirectories = YES; p.allowsMultipleSelection = YES;
    p.message = [NSString stringWithFormat:T(@"%@ で実行する .cu ファイル、または .cu を含むフォルダーを選択してください"), [device isEqualToString:@"cpu"] ? @"CPU" : @"GPU"];
    [NSApp activateIgnoringOtherApps:YES];
    if ([p runModal] == NSModalResponseOK) [self accept:p.URLs device:device];
}
/// Copies .cu files, or folders with them, into the inbox. YES when all of them were taken.
- (BOOL)accept:(NSArray<NSURL*>*)urls device:(NSString*)device {
    NSFileManager* fm = [NSFileManager defaultManager]; NSMutableArray* bad = [NSMutableArray new];
    for (NSURL* u in urls) {
        BOOL dir = NO; [fm fileExistsAtPath:u.path isDirectory:&dir];
        NSString* name = u.lastPathComponent;
        if (!dir && [name.pathExtension caseInsensitiveCompare:@"cu"] != NSOrderedSame) { [bad addObject:name]; continue; }
        NSString* stem = dir ? name : name.stringByDeletingPathExtension;
        NSString* target = [NSString stringWithFormat:@"%@.%@%@", stem, device, dir ? @"" : @".cu"];
        NSString* tmp = [sub(@"inbox") stringByAppendingPathComponent:[@"." stringByAppendingString:target]];
        NSString* dst = [sub(@"inbox") stringByAppendingPathComponent:target];
        if ([fm fileExistsAtPath:dst]) { [bad addObject:[name stringByAppendingString:T(@"（同じ名前が受付フォルダーにあります）")]]; continue; }
        NSError* e = nil;
        NSString* mark = [sub(@"inbox") stringByAppendingPathComponent:[@".ready." stringByAppendingString:target]]; struct stat st; [fm removeItemAtPath:mark error:nil];
        BOOL ok = [fm copyItemAtPath:u.path toPath:tmp error:&e];   // v6.20: the mark names this very file, so the service takes it at once instead of waiting whether it still grows
        if (ok && !dir && lstat(tmp.fileSystemRepresentation, &st) == 0) [[NSString stringWithFormat:@"%llu %llu\n", (unsigned long long)st.st_ino, (unsigned long long)st.st_size] writeToFile:mark atomically:YES encoding:NSUTF8StringEncoding error:nil];
        if (!ok || ![fm moveItemAtPath:tmp toPath:dst error:&e])
            [bad addObject:[NSString stringWithFormat:T(@"%@（%@）"), name, e.localizedDescription]];
    }
    if (bad.count) {
        [self placeAlert:T(@"受付フォルダーに追加できなかったものがあります") text:[[bad componentsJoinedByString:@"\n"] stringByAppendingString:T(@"\n\n.cu ファイル、または .cu を含むフォルダーを選択してください。")]];
    }
    [self refresh];
    return !bad.count;
}
- (void)chooseGpu { [self choose:@"gpu"]; }
- (void)chooseCpu { [self choose:@"cpu"]; }
- (void)setGpu { [[NSUserDefaults standardUserDefaults] setObject:@"gpu" forKey:@"device"]; [self settingsChanged]; [self refresh]; }
- (void)checkGpuAgain { unlink(sub(@"gpu_check.txt").fileSystemRepresentation); }   // v6.23: the service checks before the next job on the GPU
- (void)setCpu { [[NSUserDefaults standardUserDefaults] setObject:@"cpu" forKey:@"device"]; [self settingsChanged]; [self refresh]; }
// Slider steps up to the cap the service last wrote: 256 M, 512 M, 768 M, then every 1 G (every 2 G above 64 G), and last
// "up to the cap". Rebuilt when the menu opens, never while it is being dragged.
- (void)rebuildMemSlider {
    KV s = readKV(sub(@"status.txt"));
    uint64_t capMiB = s["mem_cap"].empty() ? 0 : strtoull(s["mem_cap"].c_str(), nullptr, 10) >> 20;
    NSMutableArray* st = [NSMutableArray new];
    for (uint64_t v = 256; v < 1024 && v < capMiB; v += 256) [st addObject:@(v)];
    for (uint64_t v = 1024; v < capMiB; v += v < 65536 ? 1024 : 2048) [st addObject:@(v)];
    [st addObject:@0];
    self.memSteps = st;
    self.memSlider.minValue = 0; self.memSlider.maxValue = st.count - 1; self.memSlider.numberOfTickMarks = st.count;
    long want = [[NSUserDefaults standardUserDefaults] integerForKey:@"memLimitMiB"];
    NSUInteger at = st.count - 1;
    for (NSUInteger i = 0; i + 1 < st.count; ++i) if ([st[i] longValue] == want) at = i;
    self.memSlider.integerValue = at;
    [self showMemSlider:capMiB];
}
- (void)showMemSlider:(uint64_t)capMiB {
    long v = [self.memSteps[self.memSlider.integerValue] longValue];
    long want = [[NSUserDefaults standardUserDefaults] integerForKey:@"memLimitMiB"];
    NSString* t = v == 0 ? [NSString stringWithFormat:T(@"自動（現在は %@ まで）"), memText(double(capMiB) * 1048576)]
                         : [NSString stringWithFormat:T(@"%@ まで（現在の使用可能量は %@）"), memText(double(v) * 1048576), memText(double(capMiB) * 1048576)];
    if (want > 0 && uint64_t(want) > capMiB && v == 0) t = [NSString stringWithFormat:T(@"%@ は上限を超えるため、使用可能な最大量まで"), memText(double(want) * 1048576)];
    self.memSliderLabel.stringValue = t;
}
- (void)memSliderMoved:(NSSlider*)sl {
    KV s = readKV(sub(@"status.txt"));
    uint64_t capMiB = s["mem_cap"].empty() ? 0 : strtoull(s["mem_cap"].c_str(), nullptr, 10) >> 20;
    [[NSUserDefaults standardUserDefaults] setInteger:[self.memSteps[sl.integerValue] longValue] forKey:@"memLimitMiB"];
    [self showMemSlider:capMiB];
    // The service is restarted with the new amount once the knob is let go, not on every step of the drag.
    // Writing the settings file is cheap and atomic and restarts nothing, so every step of the drag is saved.
    [self writeSettings];
}
// While a job runs its own blocks lower the free space, so the steps stay as they were when it started.
// Disk slider steps: off, 256 M, 512 M, 768 M, then every 1 G (2 G above 64 G) below the chosen disk's room, and "max".
- (void)rebuildDiskSlider {
    KV s = readKV(sub(@"status.txt"));
    if (self.diskSteps && s["state"] == "running") return;
    uint64_t roomMiB = s["chosen_room"].empty() ? 0 : strtoull(s["chosen_room"].c_str(), nullptr, 10) >> 20;
    NSMutableArray* st = [NSMutableArray arrayWithObject:@"off"];
    if (roomMiB >= 256) {
        for (uint64_t v = 256; v < 1024 && v < roomMiB; v += 256) [st addObject:[NSString stringWithFormat:@"%llu", v]];
        for (uint64_t v = 1024; v < roomMiB; v += v < 65536 ? 1024 : 2048) [st addObject:[NSString stringWithFormat:@"%llu", v]];
        [st addObject:@"max"];
    }
    self.diskSteps = st;
    self.diskSlider.minValue = 0; self.diskSlider.maxValue = MAX(1, st.count - 1); self.diskSlider.numberOfTickMarks = MAX(2, st.count);
    self.diskSlider.enabled = st.count > 1;
    NSString* want = [[NSUserDefaults standardUserDefaults] stringForKey:@"diskLimit"] ?: @"off";
    NSUInteger at = 0;
    for (NSUInteger i = 0; i < st.count; ++i) if ([st[i] isEqualToString:want]) at = i;
    if (at == 0 && want.longLongValue > 0 && st.count > 1) at = st.count - 1;   // more than the room now: up to the room
    self.diskSlider.integerValue = at;
    [self showDiskSlider:roomMiB mount:s["disk_mount"].empty() ? @"" : placeName(s["disk_mount"])];
}
- (void)showDiskSlider:(uint64_t)roomMiB mount:(NSString*)mount {
    NSUInteger i = MIN((NSUInteger)self.diskSlider.integerValue, self.diskSteps.count - 1);
    NSString* v = self.diskSteps[i]; NSString* room = memText(double(roomMiB) * 1048576);
    uint64_t use = roomMiB < 256 || [v isEqualToString:@"off"] ? 0 : [v isEqualToString:@"max"] ? roomMiB : std::min<uint64_t>(uint64_t(v.longLongValue), roomMiB);
    self.diskSliderLabel.stringValue = mount.length == 0 ? T(@"擬似VRAM：下の「保存先」を選択すると使用できます")
        : roomMiB < 256 ? T(@"擬似VRAM：この保存先は、安全に使用できる空き容量が不足しています")
        : use == 0 ? [NSString stringWithFormat:T(@"擬似VRAM：使用しない（安全な最大量 %@）"), room]
        : use == roomMiB ? [NSString stringWithFormat:T(@"擬似VRAM：%@（安全な最大量）"), room]
        : [NSString stringWithFormat:T(@"擬似VRAM：%@（安全な最大量 %@）"), memText(double(use) * 1048576), room];
    KV s = readKV(sub(@"status.txt")); double base = strtod(s["gpu_working_set"].c_str(), nullptr), fake = double(use) * 1048576;
    self.vramLine.title = base <= 0 ? T(@"　合計：GPU の情報を取得中です")
        : use ? [NSString stringWithFormat:T(@"　合計 %@ ＝ 本体 %@ ＋ 擬似VRAM %@"), memText(base + fake), memText(base), memText(fake)] : [NSString stringWithFormat:T(@"　合計 %@（本体のみ）"), memText(base)];
    uint64_t good = safemax::suggest(roomMiB << 20, safemax::ram());
    self.suggestItem.title = [NSString stringWithFormat:T(@"　推奨量に設定（%@）"), memText(double(good))]; self.suggestItem.hidden = mount.length == 0 || good < safemax::kStep; self.suggestItem.enabled = uint64_t(good >> 20) != use;
    double speed = [[NSUserDefaults standardUserDefaults] doubleForKey:@"diskSpeed"], sec = speed > 0 ? fake / speed : 0;
    self.vramHint.hidden = sec <= 0;
    if (sec > 0) self.vramHint.title = [NSString stringWithFormat:sec > [[NSUserDefaults standardUserDefaults] integerForKey:@"runLimit"] ? T(@"　全量を使用する計算は約 %@。設定時間を超えるため、途中で停止します") : T(@"　全量を使用する計算は約 %@（目安）"),
        sec < 90 ? [NSString stringWithFormat:T(@"%.0f 秒"), std::max(1.0, sec)] : [NSString stringWithFormat:T(@"%.0f 分"), sec / 60]];
}
- (void)useSuggested {
    KV s = readKV(sub(@"status.txt")); uint64_t good = safemax::suggest(strtoull(s["chosen_room"].c_str(), nullptr, 10), safemax::ram()) >> 20;
    if (good < 256) return;
    [[NSUserDefaults standardUserDefaults] setObject:[NSString stringWithFormat:@"%llu", good] forKey:@"diskLimit"]; [self settingsChanged];
}
// The speed only helps to show how long a full amount takes. It is measured off the main thread, once per chosen place.
- (void)measureSpeed:(const std::string&)dir {
    std::string d = dir; NSString* key = ns(dir); [[NSUserDefaults standardUserDefaults] removeObjectForKey:@"diskSpeed"];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ double v = places::writeSpeed(d);
        dispatch_async(dispatch_get_main_queue(), ^{ NSUserDefaults* u = [NSUserDefaults standardUserDefaults]; if (v > 0 && [[u stringForKey:@"diskDir"] isEqualToString:key]) [u setDouble:v forKey:@"diskSpeed"]; }); });
}
- (void)diskSliderMoved:(NSSlider*)sl {
    if (!self.diskSteps.count) return;
    NSUInteger i = MIN((NSUInteger)sl.integerValue, self.diskSteps.count - 1);
    [[NSUserDefaults standardUserDefaults] setObject:self.diskSteps[i] forKey:@"diskLimit"];
    KV s = readKV(sub(@"status.txt"));
    [self showDiskSlider:(s["chosen_room"].empty() ? 0 : strtoull(s["chosen_room"].c_str(), nullptr, 10) >> 20) mount:s["disk_mount"].empty() ? @"" : placeName(s["disk_mount"])];
    [self writeSettings];   // atomic; the service waits until the value has stayed for 2 seconds before a running job feels it
}
// The disks connected now, read each time the submenu opens, so an external disk shows up as soon as it is connected.
- (void)rebuildPlaces {
    [self.placeMenu removeAllItems];
    for (const places::Place& p : places::list()) {
        NSString* name = placeName(p.mount); BOOL small = p.room < (256ull << 20);
        NSString* t = !p.present ? [NSString stringWithFormat:T(@"%@（未接続）"), name] : small ? [NSString stringWithFormat:T(@"%@（空き容量不足）"), name]
            : [NSString stringWithFormat:T(@"%@（%@、安全な最大量 %@）"), name, p.kind == "external" ? T(@"外付け") : T(@"内蔵"), memText(double(p.room))];
        NSMenuItem* i = [self.placeMenu addItemWithTitle:t action:@selector(choosePlace:) keyEquivalent:@""];
        i.target = self; i.representedObject = ns(p.mount); i.enabled = p.present && !small; i.state = p.current ? NSControlStateValueOn : NSControlStateValueOff;
    }
}
- (void)placeAlert:(NSString*)title text:(NSString*)text { [NSApp activateIgnoringOtherApps:YES]; NSAlert* a = [NSAlert new]; a.messageText = title; a.informativeText = text; [a runModal]; }
// The place can be changed at any time: a program keeps the disk it started with (s2c_disk.h), and the next one uses the new disk.
- (void)choosePlace:(NSMenuItem*)i {
    std::string why = "missing", dir, before = places::saved("mount", places::support());
    const bool busy = self.service.running && readKV(sub(@"status.txt"))["state"] == "running" && !before.empty() && ![ns(before) isEqualToString:i.representedObject];
    for (const places::Place& p : places::list()) if ([ns(p.mount) isEqualToString:i.representedObject]) { why = places::choose(p); dir = p.dir; }
    if (!why.empty()) { [self placeAlert:T(@"保存先を変更できませんでした") text:[NSString stringWithFormat:T(@"以前の保存先を維持しています。（%@）"), ns(why)]]; return; }
    [[NSUserDefaults standardUserDefaults] setObject:ns(dir) forKey:@"diskDir"];
    [self measureSpeed:dir];
    [self settingsChanged];
    if (busy) [self placeAlert:T(@"次の計算から、新しい保存先を使用します") text:T(@"実行中の計算は、開始時の保存先を使い続けます。計算が終了するまで、そのディスクを取り外さないでください。")];
}
- (void)menuWillOpen:(NSMenu*)menu { if (menu == self.placeMenu) [self rebuildPlaces]; if (menu == self.item.menu) { [self rebuildMemSlider]; [self rebuildDiskSlider]; } }
- (void)setLimit:(NSMenuItem*)i { [[NSUserDefaults standardUserDefaults] setInteger:i.tag forKey:@"runLimit"]; [self settingsChanged]; [self refresh]; }
- (void)openPath:(NSString*)p { [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:p]]; }
- (void)openText:(NSString*)p {
    older::openWith(@[[NSURL fileURLWithPath:p]], older::textEdit());
}
- (void)openInbox { [self openPath:sub(@"inbox")]; }
- (void)openOutbox { [self openPath:sub(@"outbox")]; }
- (void)openLast { NSString* l = [self lastJob]; if (l) [self openPath:[sub(@"outbox") stringByAppendingPathComponent:l]]; }
- (void)openLastRunLog {
    NSString* l = [self lastJob]; if (!l) return;
    NSString* dir = [sub(@"outbox") stringByAppendingPathComponent:l];
    NSString* run = [dir stringByAppendingPathComponent:@"run.log"];
    [self openText:[[NSFileManager defaultManager] fileExistsAtPath:run] ? run : [dir stringByAppendingPathComponent:@"build.log"]];
}
- (void)openServiceLog { [self openText:sub(@"service.log")]; }
- (void)togglePause {
    if (self.paused) { self.paused = NO; [self startService]; }
    else { self.paused = YES; self.serviceClash = NO; [self stopService]; }
    [self refresh];
}
- (void)toggleLogin {
    NSFileManager* fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:agentPath()]) { [fm removeItemAtPath:agentPath() error:nil]; [self refresh]; return; }
    if (translocated([NSBundle mainBundle].bundlePath)) { [self placeAlert:T(@"先に「アプリケーション」へ入れてください") text:T(@"今の場所は macOS の一時的な場所なので、次のログインのときに見つけられません。Finder で、GohanKuuda を「アプリケーション」フォルダーへ入れてから、開き直してください。")]; return; }   // v6.22
    NSAlert* a = [NSAlert new];
    a.messageText = T(@"ログイン時に GohanKuuda を起動しますか？");
    a.informativeText = [NSString stringWithFormat:T(@"次のファイルを作成します。解除する場合は、もう一度この項目を選択してください。\n%@"), agentPath()];
    [a addButtonWithTitle:T(@"起動")]; [a addButtonWithTitle:T(@"キャンセル")];
    [NSApp activateIgnoringOtherApps:YES];
    if ([a runModal] != NSAlertFirstButtonReturn) return;
    NSDictionary* plist = @{@"Label": kAgentLabel, @"ProgramArguments": @[@"/usr/bin/open", [[NSBundle mainBundle] bundlePath], @"--args", @"-atLogin", @"YES"], @"RunAtLoad": @YES};
    [fm createDirectoryAtPath:[agentPath() stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
    if (![plist writeToURL:[NSURL fileURLWithPath:agentPath()] error:nil]) { NSAlert* e = [NSAlert new]; e.messageText = T(@"設定ファイルを作成できませんでした"); [e runModal]; }
    [self refresh];
}
- (void)application:(NSApplication*)app openURLs:(NSArray<NSURL*>*)urls {
    NSMutableArray<NSURL*>* files = [NSMutableArray new]; for (NSURL* u in urls) if (u.isFileURL) [files addObject:u];
    if (files.count) later(^{ [self askFiles:files]; });
}
// v6.7: the popup. With the new place known: explain, and open again there on the first button. Else: let the person choose
// the folder. "Later" leaves everything as it is; the menu item opens this popup again.
- (void)askMoved {
    if (self.leaving || !rootGone()) return;
    NSString* now = rootNow(); NSArray<NSString*>* x = movedTexts(now);
    [NSApp activateIgnoringOtherApps:YES];
    NSAlert* a = [NSAlert new]; a.messageText = x[0]; a.informativeText = x[1]; [a addButtonWithTitle:x[2]]; [a addButtonWithTitle:x[3]];
    if ([a runModal] != NSAlertFirstButtonReturn) return;
    if (!now) {
        NSOpenPanel* p = [NSOpenPanel openPanel]; p.canChooseDirectories = YES; p.canChooseFiles = NO; p.allowsMultipleSelection = NO;
        p.message = T(@"GohanKuuda のアプリがあるフォルダーを選択してください");
        if ([p runModal] != NSModalResponseOK || !p.URL.path.length) return;
        now = p.URL.path; gNewAppName = appIn(now);
        if (!gNewAppName || inTrash(now)) {
            NSAlert* b = [NSAlert new]; b.messageText = T(@"そのフォルダーに GohanKuuda のアプリがありません"); b.informativeText = now; [b runModal]; return;
        }
    }
    [self reopenAt:now];
}
// Ends this menu as the quit button does (the service ends with it), and one second later the app in
// the new place is opened. The path is handed to the shell as an argument ($0), never as part of the command text.
- (void)reopenAt:(NSString*)root {
    NSTask* t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/bin/sh"];
    t.arguments = @[@"-c", @"sleep 1; exec /usr/bin/open -n \"$0\"", [root stringByAppendingPathComponent:gNewAppName ?: gAppName]];
    t.standardOutput = [NSFileHandle fileHandleForWritingAtPath:@"/dev/null"]; t.standardError = [NSFileHandle fileHandleForWritingAtPath:@"/dev/null"];
    NSError* e = nil; if (![t launchAndReturnError:&e]) return;
    [self quit];
}
// v6.7: the file check, shown in a popup
- (void)checkFiles {
    if (rootGone()) { [self askMoved]; return; }   // v6.8 (C): the old place would show every file as missing
    BOOL good = NO; NSString* r = checkReport(&good);
    [NSApp activateIgnoringOtherApps:YES];
    NSAlert* a = [NSAlert new]; a.messageText = good ? T(@"ファイルの検査：問題はありません") : T(@"ファイルの検査：問題が見つかりました");
    a.informativeText = r; if (!good) a.alertStyle = NSAlertStyleWarning; [a runModal];
}
// v6.7: the status and the settings made anew. Nothing is removed: the two files are kept under a dated name.
- (void)remakeState {
    [NSApp activateIgnoringOtherApps:YES];
    NSAlert* a = [NSAlert new]; a.messageText = T(@"状態と設定を再作成しますか？");
    a.informativeText = T(@"次の処理を行います。\n・常駐プログラムを停止し、起動し直します（実行中の計算は停止します）。\n・状態ファイルと設定ファイルは削除せず、名前に日時を付けて残します。\n・受付フォルダーと結果フォルダーがない場合は作成します（内容は削除しません）。\n・メモリー、ディスク、使用する装置、時間の上限の設定を、初期値に戻します。");
    [a addButtonWithTitle:T(@"キャンセル")]; [a addButtonWithTitle:T(@"再作成")];   // the safe answer is the default
    if ([a runModal] != NSAlertSecondButtonReturn) return;
    if (rootGone()) { [self askMoved]; return; }   // the folder is not here: that must be settled first
    [self stopService];
    NSFileManager* fm = [NSFileManager defaultManager]; NSMutableArray<NSString*>* kept = [NSMutableArray array];
    NSDateFormatter* df = [NSDateFormatter new]; df.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; df.dateFormat = @"yyyyMMdd_HHmmss"; NSString* stamp = [df stringFromDate:[NSDate date]];
    for (NSString* name in @[@"status.txt", @"settings.txt"]) {
        NSString* to = [NSString stringWithFormat:@"%@.old_%@", name, stamp];
        if ([fm fileExistsAtPath:sub(name)] && ![fm fileExistsAtPath:sub(to)] && [fm moveItemAtPath:sub(name) toPath:sub(to) error:nil]) [kept addObject:to];
    }
    for (NSString* d in @[@"inbox", @"outbox"]) [fm createDirectoryAtPath:sub(d) withIntermediateDirectories:YES attributes:nil error:nil];
    NSUserDefaults* ud = [NSUserDefaults standardUserDefaults];
    for (NSString* k in @[@"device", @"runLimit", @"memFraction", @"memLimitMiB", @"diskLimit", @"cleanDays"]) [ud removeObjectForKey:k];   // v6.8 (E): back to registerDefaults' values
    asideMetalCache();   // v6.8 (F)
    self.memSteps = nil; self.diskSteps = nil;
    if (!self.paused) [self startService];
    [self refresh];
    NSAlert* b = [NSAlert new]; b.messageText = T(@"再作成しました");
    b.informativeText = [NSString stringWithFormat:T(@"残したファイル：%@"), kept.count ? [kept componentsJoinedByString:@"、"] : T(@"（なし）")]; [b runModal];
}
/// v6.25: the app takes itself off this Mac (Remove.h). The safe answer is the default button; the results stay unless the box is checked.
- (void)takeOff {
    NSArray<NSString*>* go = takeoff::apps(); NSString* job = ns(readKV(sub(@"status.txt"))["job"]); BOOL admin = NO; for (NSString* p in go) admin |= needsAdmin(p); const NSUInteger n = takeoff::results();
    NSAlert* a = [NSAlert new]; a.messageText = T(@"GohanKuuda を、この Mac から取り除きますか？"); NSMutableString* t = [T(@"アプリ、計算用の部品、ログイン時の起動の設定、キャッシュを、一つのフォルダーにまとめてゴミ箱に入れます。ゴミ箱を空にするまでは、元に戻せます。") mutableCopy];
    if (go.count) [t appendFormat:@"\n\n%@", [go componentsJoinedByString:@"\n"]]; if (job.length) [t appendFormat:@"\n\n%@", T(@"実行中の計算は、止まります。")];
    if (admin) [t appendFormat:@"\n\n%@", T(@"アプリは管理者が入れた物なので、このあと macOS がパスワードを尋ねます。パスワードは macOS だけが受け取り、GohanKuuda には渡りません。")];
    a.informativeText = t; a.showsSuppressionButton = YES; a.suppressionButton.title = [NSString stringWithFormat:T(@"計算の結果（%lu 件）と設定も、ゴミ箱に入れる"), (unsigned long)n]; a.suppressionButton.state = NSControlStateValueOff;
    [a addButtonWithTitle:T(@"やめる")]; NSButton* yes = [a addButtonWithTitle:T(@"ゴミ箱に入れる")]; if (GK_SINCE(11.0)) yes.hasDestructiveAction = YES;
    if ([self answer:a] != NSAlertSecondButtonReturn) return;
    const BOOL all = a.suppressionButton.state == NSControlStateValueOn, was = self.paused; auto no = [&](NSString* why) {   // nothing has changed: go on as before
        self.leaving = NO; self.paused = was; if (!was) [self startService]; [self refresh];
        NSAlert* c = [NSAlert new]; c.alertStyle = NSAlertStyleWarning; c.messageText = T(@"取り除いていません"); c.informativeText = [NSString stringWithFormat:T(@"何も変えていません。\n理由：%@"), why]; [c addButtonWithTitle:T(@"閉じる")]; [self answer:c]; };
    for (NSString* p in go) if (access(p.stringByDeletingLastPathComponent.fileSystemRepresentation, W_OK)) { no(T(@"アプリのあるフォルダーを変える権限が、このアカウントにありません。管理者のアカウントで取り除いてください。")); return; }
    for (NSString* p in go) if (needsAdmin(p)) if (NSString* why = takeOver(p, T(@"GohanKuuda を、この Mac から取り除きます。"))) { no(why); return; }
    [NSApp.applicationIconImage TIFFRepresentation]; [self.buttons.window orderOut:nil]; [self.mini show:NO]; self.paused = self.leaving = YES;   // the picture is read before the app moves; paused: nothing starts the service again
    [self stopService]; for (int i = 0; i < 100 && takeoff::inUse(); ++i) [NSThread sleepForTimeInterval:0.2];
    if (takeoff::inUse()) { no(T(@"計算が終わりません。少し待ってから、もう一度試してください。")); return; }
    dispatch_sync(watch::line(), ^{}); const BOOL en = english(); const takeoff::Result r = takeoff::collect(all); if (r.error) { no(r.error); return; }
    watch::off();   // v6.26
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; NSMutableDictionary* v = [[d volatileDomainForName:NSArgumentDomain] mutableCopy] ?: [NSMutableDictionary new]; v[@"uiLanguage"] = en ? @"en" : @"ja"; [d setVolatileDomain:v forName:NSArgumentDomain];   // the settings may be gone: the last message keeps its language
    NSAlert* b = [NSAlert new]; b.messageText = r.failed.count ? T(@"GohanKuuda を取り除きました。一部は残っています") : T(@"GohanKuuda を取り除きました"); NSMutableArray* x = [NSMutableArray new];
    [x addObject:r.where ? [NSString stringWithFormat:T(@"ゴミ箱に入れられなかったので、次の場所にまとめました。\n%@"), r.where] : T(@"取り除いた物は、ゴミ箱の「取り除いた GohanKuuda」で始まるフォルダーに、まとめてあります。元の場所の一覧も入っています。")];
    if (!all) [x addObject:T(@"計算の結果と設定は、残してあります。もう一度入れると、続きから使えます。")];
    if (r.failed.count) [x addObject:[NSString stringWithFormat:@"%@\n%@", T(@"取り除けなかった物"), [r.failed componentsJoinedByString:@"\n"]]];
    if (NSArray<NSString*>* c = takeoff::copies(); c.count) { NSString* l = [[c subarrayWithRange:NSMakeRange(0, MIN(c.count, 3u))] componentsJoinedByString:@"\n"]; if (c.count > 3) l = [l stringByAppendingFormat:@"\n%@", [NSString stringWithFormat:T(@"（ほか %lu 個）"), (unsigned long)c.count - 3]]; [x addObject:[NSString stringWithFormat:@"%@\n%@", T(@"ほかの場所にある写しには、触れていません。"), l]]; }
    b.informativeText = [x componentsJoinedByString:@"\n\n"]; [b addButtonWithTitle:T(@"閉じる")]; [self answer:b];
    if (all) {   // what AppKit has kept since. The menu disappears first
        if (self.item) [[NSStatusBar systemStatusBar] removeStatusItem:self.item]; self.item = nil; [NSApp hide:nil]; [CATransaction flush];
        takeoff::forgetSettings(12);
    }
    [self leave];
}
/// v6.26, in gohankuuda_tidy: the app has been put in the Trash (or is gone), and the rest is still here
- (void)tidyAfter:(NSString*)app trashed:(BOOL)trashed {
    NSAlert* a = [NSAlert new]; a.messageText = trashed ? T(@"GohanKuuda がゴミ箱に入りました。残りも片づけますか？") : T(@"GohanKuuda が見つかりません。残りを片づけますか？");
    NSMutableString* t = [T(@"計算用の部品、ログイン時の起動の設定、キャッシュが、この Mac に残っています。「片づける」を押すと、一つのフォルダーにまとめてゴミ箱に入れます。ゴミ箱を空にするまでは、元に戻せます。") mutableCopy];
    if (takeoff::inUse() && !readKV(sub(@"status.txt"))["job"].empty()) [t appendFormat:@"\n\n%@", T(@"実行中の計算は、止まります。")]; [t appendFormat:@"\n\n%@", T(@"別の版に入れ替えている途中なら、「残しておく」を押してください。")];
    a.informativeText = t; a.showsSuppressionButton = YES; a.suppressionButton.title = [NSString stringWithFormat:T(@"計算の結果（%lu 件）と設定も、ゴミ箱に入れる"), (unsigned long)takeoff::results()]; a.suppressionButton.state = NSControlStateValueOff;
    [a addButtonWithTitle:T(@"片づける")]; [a addButtonWithTitle:T(@"残しておく")]; a.window.level = NSFloatingWindowLevel;
    __block BOOL back = NO; NSTimer* w = [NSTimer timerWithTimeInterval:1 repeats:YES block:^(NSTimer*) { if (back || !watch::isApp(app, gBundleId)) return; back = YES; [NSApp stopModalWithCode:NSModalResponseStop];   // it is there again: nothing to ask
        [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:NO]; }];
    [[NSRunLoop currentRunLoop] addTimer:w forMode:NSRunLoopCommonModes]; const NSModalResponse r = [self answer:a]; [w invalidate]; if (back || watch::isApp(app, gBundleId)) return;
    if (r == NSAlertSecondButtonReturn) { unlink(watch::agent().fileSystemRepresentation); watch::off(); return; }
    if (r != NSAlertFirstButtonReturn) return;
    [a.window orderOut:nil]; const BOOL all = a.suppressionButton.state == NSControlStateValueOn, en = english(); takeoff::Result q; if (!watch::end()) q.error = T(@"計算が終わりません。次のログインのときに、もう一度お尋ねします。"); else q = takeoff::collect(all);
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; NSMutableDictionary* v = [[d volatileDomainForName:NSArgumentDomain] mutableCopy] ?: [NSMutableDictionary new]; v[@"uiLanguage"] = en ? @"en" : @"ja"; [d setVolatileDomain:v forName:NSArgumentDomain];
    NSAlert* b = [NSAlert new]; NSMutableArray* x = [NSMutableArray new]; [b addButtonWithTitle:T(@"閉じる")];
    if (q.error) { b.alertStyle = NSAlertStyleWarning; b.messageText = T(@"片づけていません"); b.informativeText = [NSString stringWithFormat:T(@"何も変えていません。\n理由：%@"), q.error]; [self answer:b]; return; }
    b.messageText = q.failed.count ? T(@"残りを片づけました。一部は残っています") : T(@"残りを片づけました");
    [x addObject:q.where ? [NSString stringWithFormat:T(@"ゴミ箱に入れられなかったので、次の場所にまとめました。\n%@"), q.where] : T(@"取り除いた物は、ゴミ箱の「取り除いた GohanKuuda」で始まるフォルダーに、まとめてあります。元の場所の一覧も入っています。")];
    if (!all) [x addObject:T(@"計算の結果と設定は、残してあります。もう一度入れると、続きから使えます。")];
    if (q.failed.count) [x addObject:[NSString stringWithFormat:@"%@\n%@", T(@"取り除けなかった物"), [q.failed componentsJoinedByString:@"\n"]]];
    b.informativeText = [x componentsJoinedByString:@"\n\n"]; [self answer:b]; if (all) { [NSApp hide:nil]; [CATransaction flush]; takeoff::forgetSettings(12); }
    watch::off();
}
- (void)leave { exit(0); }   // not terminate: that would write settings and files again
- (void)quit {
    [self stopService];
    NSApp.modalWindow.preventsApplicationTerminationWhenModal = NO;   // v6.18: macOS refuses to end an app with an open alert, and the service has ended already
    [NSApp terminate:nil];
}
- (void)applicationWillTerminate:(NSNotification*)n { [self stopService]; }
@end

int main(int argc, const char** argv) {
    @autoreleasepool {
        if ([@(argv[0] ?: "").lastPathComponent isEqualToString:watch::kName]) return watch::run([NSBundle mainBundle].executablePath);   // v6.26
        gRoot = [[[NSBundle mainBundle] bundlePath] stringByDeletingLastPathComponent];
        gAppName = [[[NSBundle mainBundle] bundlePath] lastPathComponent];
        if ((gKit = kitIn([NSBundle mainBundle].resourcePath))) {   // v6.20: one package; its working folder is the person's own, and it is there as long as the service is
            gRoot = kitHome(); gAppName = @"gohankuuda_resident"; [[NSFileManager defaultManager] createDirectoryAtPath:gRoot withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions: @0700} error:nil];
        }
        gRootRef = [[NSURL fileURLWithPath:gRoot isDirectory:YES] fileReferenceURL];   // v6.7
        gAppRef = [[NSBundle mainBundle].bundleURL fileReferenceURL]; gBundleId = [NSBundle mainBundle].bundleIdentifier;   // v6.8
        NSApplication* app = [NSApplication sharedApplication];
        app.activationPolicy = NSApplicationActivationPolicyAccessory;
        App* d = [App new]; app.delegate = d;
        [app run];
    }
    return 0;
}
