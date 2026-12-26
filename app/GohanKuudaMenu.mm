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
#include "DiskPlaces.h"   // v6.10: where the memory kept on disk goes

static NSString* gRoot;   // the folder that holds the app, the service, inbox/, outbox/
// v6.7: gRootRef is a file reference to that folder, taken at launch: it names the folder itself, not its path, so it still
// finds the folder after it was moved or renamed on the same disk. gAppName is the app's own name in it.
static NSURL* gRootRef; static NSString* gAppName;
// v6.8: gAppRef is a file reference to the app itself (MacBook's audit D: the app renamed in its folder is found too).
static NSURL* gAppRef; static NSString* gBundleId;   // gBundleId: this app's bundle identifier, read at launch
static NSString* const kAgentLabel = @"local.imac.gohankuuda.menu";
// Shown in the menu so both Macs can see which version runs. Same as Info.plist.
static NSString* const kVersion = @"v6.12 候補（2026-12-26。決めた量と時間を、動いている計算にもすぐ効かせる）";
using KV = std::map<std::string, std::string>;
static KV readKV(NSString* path) {
    KV m; std::ifstream f(path.fileSystemRepresentation); std::string line;
    while (std::getline(f, line)) { auto eq = line.find('='); if (eq != std::string::npos) m[line.substr(0, eq)] = line.substr(eq + 1); }
    return m;
}
static NSString* ns(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()] ?: @""; }
static NSString* sub(NSString* a) { return [gRoot stringByAppendingPathComponent:a]; }
static NSString* agentPath() { return [NSHomeDirectory() stringByAppendingFormat:@"/Library/LaunchAgents/%@.plist", kAgentLabel]; }

// v6.6 (iMac, 2026-11-15): every text the menu shows goes through T(). With the
// language set to English (the "表示の言葉 ／ Language" submenu, kept in the defaults as uiLanguage = "en") T() gives the
// English below; otherwise it gives the Japanese text unchanged. The service's own files (status.txt, settings.txt, the
// logs) are not translated: both Macs compare them as they are.
static NSDictionary<NSString*, NSString*>* englishTable() {
    static NSDictionary<NSString*, NSString*>* t; static dispatch_once_t once;
    dispatch_once(&once, ^{ t = @{
        @"v6.8 候補（2026-11-17。開き直しの直し：ログインのときの起動、ゴミ箱、アプリの名前、Metal のキャッシュ）": @"v6.8 candidate (2026-11-17: fixes for opening again: start at login, the Trash, the app's name, the Metal cache)",
        @"不明": @"unknown",
        @"v6.12 候補（2026-12-26。決めた量と時間を、動いている計算にもすぐ効かせる）": @"v6.12 candidate (2026-12-26: the limits also hold for the computation that is running)",
        @"擬似VRAM の置き場所": @"Where the memory kept on disk goes",
        @"本体の内蔵ディスク": @"This Mac's internal disk",
        @"内蔵": @"internal", @"外づけ": @"external",
        @"%@（%@、安全な最大 %@）": @"%@ (%@, safe maximum %@)",
        @"擬似VRAM %@ / %@": @"pseudo VRAM %@ / %@", @"擬似VRAM（実験用）：使っている量 / 設定した量": @"Pseudo VRAM (experimental): used / set", @"計算する": @"Compute", @"　ファイルを選んで GPU で動かす…": @"  Choose a file and run it on the GPU…", @"　ファイルを選んで CPU で動かす…": @"  Choose a file and run it on the CPU…",
        @"　最後の結果を開く": @"  Open the last result", @"VRAM と擬似VRAM（実験用）": @"VRAM and pseudo VRAM (experimental)", @"GohanKuuda（実験用）": @"GohanKuuda (experimental)", @"　おすすめの量にする": @"  Use the suggested amount",
        @"くわしい様子": @"Details", @"記録とフォルダー": @"Logs and folders", @"設定": @"Settings", @"困ったとき": @"Troubleshooting", @"　置き場所": @"  Place",
        @"擬似VRAM：下の「置き場所」を選ぶと使えます": @"Pseudo VRAM: choose a Place below to use it", @"擬似VRAM：この置き場所は、安全に使える空きが足りません": @"Pseudo VRAM: this place has too little room to use safely",
        @"擬似VRAM：使わない（安全な最大 %@）": @"Pseudo VRAM: not used (safe maximum %@)", @"擬似VRAM：%@（安全な最大）": @"Pseudo VRAM: %@ (safe maximum)", @"擬似VRAM：%@（安全な最大 %@）": @"Pseudo VRAM: %@ (safe maximum %@)",
        @"　合計：GPU の情報を待っています": @"  Total: waiting for the GPU's facts", @"　合計 %@ ＝ 本体 %@ ＋ 擬似VRAM %@": @"  Total %@ = real %@ + pseudo VRAM %@", @"　合計 %@（本体だけ）": @"  Total %@ (real only)",
        @"　おすすめの量にする（%@）": @"  Use the suggested amount (%@)", @"　全部使う計算は約 %@。設定の時間より長く、途中で止まります": @"  A job using all of it takes about %@, longer than the time set, so it is stopped", @"　全部使う計算は約 %@（めやす）": @"  A job using all of it takes about %@ (rough)",
        @"%.0f 秒": @"%.0f s", @"%.0f 分": @"%.0f min",
        @"%@（つながっていません）": @"%@ (not connected)",
        @"%@（余裕が足りません）": @"%@ (not enough room)",
        @"仕事が動いているあいだは、置き場所を変えられません": @"The place cannot be changed while a job runs",
        @"仕事が終わってから、もう一度選んでください。": @"Choose again after the job ends.",
        @"置き場所を変えられませんでした": @"The place could not be changed",
        @"前の置き場所のままです。（%@）": @"The earlier place is kept. (%@)",
        @"GohanKuuda（実験用 CUDA 方式。NVIDIA の CUDA ではありません）": @"GohanKuuda (experimental CUDA-style mode; not NVIDIA CUDA)",
        @"版：%@": @"Version: %@",
        @"プログラムの様子（Monitor と同じ表示）": @"Program status (same view as Monitor)",
        @"メモリーの場所と割り当て": @"Memory: places and allocation",
        @"おまかせ": @"Automatic",
        @"ディスクに置く量": @"Amount to keep on disk",
        @"ファイルを選んで GPU で動かす…": @"Choose a file and run it on the GPU…",
        @"ファイルを選んで CPU で動かす…": @"Choose a file and run it on the CPU…",
        @"自動（使えるものを順に）": @"Automatic (the first one that works)",
        @"受付のフォルダーに入れたファイルを動かす所": @"Where files put in the inbox folder run", @"　GPU（ふつうはこちら）": @"  GPU (the usual choice)", @"　CPU（遅い。確かめるとき用）": @"  CPU (slow; for checking)",
        @"上級者向け（ふつうは変えません）": @"Advanced (usually left alone)", @"計算に使ってよい本体メモリー": @"Main memory a job may use",
        @"　GPU": @"  GPU",
        @"　CPU": @"  CPU",
        @"計算を途中で止めるまでの時間": @"Stop a job after", @"60 秒（ふつう）": @"60 seconds (usual)", @"5 分（長い計算）": @"5 minutes (long jobs)", @"10 分（とても長い計算）": @"10 minutes (very long jobs)",
        @"60 秒": @"60 seconds",
        @"5 分": @"5 minutes",
        @"10 分": @"10 minutes",
        @"受付のフォルダーを開く": @"Open the inbox folder",
        @"結果のフォルダーを開く": @"Open the outbox folder",
        @"最後の結果のフォルダーを開く": @"Open the folder of the last result",
        @"最後の実行の記録を見る": @"Show the log of the last run",
        @"常駐の記録を見る": @"Show the service log",
        @"一時停止": @"Pause",
        @"ログインのときに起動する": @"Start at login",
        @"GohanKuuda を終了": @"Quit GohanKuuda",
        @"一時停止中です（受付に入れたものは、再開すると動きます）": @"Paused (jobs in the inbox run when you resume)",
        @"停止中": @"Paused",
        @"前の常駐が残っていて、新しい常駐を始められません。前の常駐（gohankuuda_resident）が終わると、自動で始め直します": @"An earlier service is still running, so a new one cannot start. It starts again by itself when the earlier service (gohankuuda_resident) ends",
        @"常駐が重複": @"Service twice",
        @"常駐の仕組みが止まっています": @"The service has stopped",
        @"常駐が停止": @"Service stopped",
        @"組み立て中：%@": @"Building: %@",
        @"組立中": @"Building",
        @"実行中：%@": @"Running: %@",
        @"負荷が下がるのを待っています：%@": @"Waiting for the load to go down: %@",
        @"待機": @"Waiting",
        @"待ち受け中です。受付に .cu を入れると動きます": @"Waiting for jobs. Put a .cu file in the inbox to run it",
        @"状態が読めません": @"Cannot read the status",
        @"（時間と量は、変えて 2 秒ほどでこの計算にも効きます。使っている量より小さくすると止まります）": @" (a changed time or amount counts for this job after about 2 seconds; below what it uses, the job stops)",
        @"　いまの計算を止める": @"  Stop this computation", @"　計算を止めています…": @"  Stopping the computation…", @"時間の上限で止めました": @"stopped at the time limit",
        @"メモリーの割り当てを超えたので止めました": @"stopped: over the memory amount", @"擬似VRAM の量を超えたので止めました": @"stopped: over the pseudo VRAM amount", @"メニューから止めました": @"stopped from the menu",
        @"GPUとCPUで比べるプログラムが動作中": @"A program comparing GPU and CPU is running",
        @"GPU方式のプログラムが動作中": @"A GPU program is running",
        @"GPUとCPUで比較中": @"Comparing GPU and CPU",
        @"GPU計算中": @"GPU computing",
        @"CPU方式のプログラムが動作中": @"A CPU program is running",
        @"CPU計算中": @"CPU computing",
        @"待機中": @"Idle",
        @"異常終了：ディスクに置いたメモリーの読み書きに失敗しました。結果は使わないでください": @"Abnormal end: reading or writing the memory kept on disk failed. Do not use the result",
        @"異常終了：プログラムが途中で消えました。結果は使わないでください": @"Abnormal end: the program vanished midway. Do not use the result",
        @"異常終了": @"Abnormal end",
        @"途中で止められました。結果は最後まで計算されていません": @"Stopped midway. The result was not computed to the end",
        @"処理: なし": @"Task: none",
        @"処理: %@": @"Task: %@",
        @"実験用 CUDA 方式（NVIDIA の CUDA ではありません）": @"experimental CUDA-style mode (not NVIDIA CUDA)",
        @"判断: -": @"Decision: -",
        @"判断: %@": @"Decision: %@",
        @"システムのGPU使用率（GPUごとの最大値・他のアプリを含む）: %d%%": @"System GPU utilization (highest of the GPUs, other apps included): %d%%",
        @"システムのGPU使用率: 取得できません": @"System GPU utilization: not available",
        @"本体のメモリー：全体 %@、いま使える %@（システムの予備 %@）": @"Main memory: total %@, usable now %@ (system reserve %@)",
        @"GPU（%@）：使うよう勧める量 %@、1 つのバッファーの最大 %@%@": @"GPU (%@): recommended working set %@, largest single buffer %@%@",
        @"、本体のメモリーと共有": @", shared with main memory",
        @"ディスク（ディスクに置く機能）：選ばれていません": @"Disk (memory kept on disk): none chosen",
        @"ディスク（ディスクに置く機能）：%@、空き %@": @"Disk (memory kept on disk): %@, free %@",
        @"上限：%@（本体で使える %@、ディスクの余裕 %@ の小さい方）、GPU の分 %@": @"Limit: %@ (the smaller of usable main memory %@ and disk room %@), GPU part %@",
        @"次の仕事に割り当てる量：%@、GPU の分 %@": @"Amount for the next job: %@, GPU part %@",
        @"いまの仕事：使っている量の最大 %@ ／ 割り当て %@": @"Current job: peak use %@ / allocated %@",
        @"いまの仕事：なし": @"Current job: none",
        @"成功": @"success",
        @"組み立ての失敗": @"build failed",
        @"記録なし": @"no record",
        @"失敗：": @"failed: ",
        @"最後の結果：%@（%@、%@）": @"Last result: %@ (%@, %@)",
        @"最後の結果：まだありません": @"Last result: none yet",
        @"再開": @"Resume",
        @"（準備中）": @"(starting)",
        @"%@ で動かす .cu のファイル、または .cu の入ったフォルダーを選んでください": @"Choose a .cu file, or a folder with .cu files, to run on the %@",
        @"（同じ名前が受付にあります）": @" (the inbox already has this name)",
        @"%@（%@）": @"%@ (%@)",
        @"受付に入れられなかったものがあります": @"Some items could not be put in the inbox",
        @"\n\n.cu のファイルか、.cu の入ったフォルダーを選んでください。": @"\n\nChoose a .cu file or a folder with .cu files.",
        @"おまかせ（いまは %@ まで）": @"Automatic (now up to %@)",
        @"%@ まで（いま使える最大は %@）": @"Up to %@ (the most possible now is %@)",
        @"%@ は多すぎるので、使える最大まで": @"%@ is too much, so up to the most possible",
        @"ディスクに置く量：ディスクが選ばれていません": @"Amount on disk: no disk chosen",
        @"ディスクに置く量：%@ の余裕が足りません": @"Amount on disk: not enough room on %@",
        @"ディスクに置く量：使わない（%@ の余裕 %@）": @"Amount on disk: not used (room on %@: %@)",
        @"ディスクに置く量：余裕まで（%@ の余裕 %@）": @"Amount on disk: up to the room (room on %@: %@)",
        @"ディスクに置く量：%@（%@ の余裕 %@）": @"Amount on disk: %@ (room on %@: %@)",
        @"ログインのときに GohanKuuda を起動しますか？": @"Start GohanKuuda at login?",
        @"次のファイルを作ります。外すときは、もう一度この項目を押してください。\n%@": @"This file is made. To undo it, choose this item again.\n%@",
        @"起動する": @"Start",
        @"やめる": @"Cancel",
        @"設定のファイルを作れませんでした": @"Could not make the settings file",
        @"%@ が見つかりません": @"%@ was not found",
        @"GohanKuuda の窓：%@": @"GohanKuuda window: %@",
        @"GohanKuuda の窓：ページが止まりました（もう一度開いてください）": @"GohanKuuda window: the page stopped (open it again)",
        @"開けない住所です": @"This address cannot be opened",
        @"GohanKuuda の窓": @"GohanKuuda window",
        @"このページを %@ で開きますか？": @"Open this page in %@?",
        @"…": @"…",
        @"サイト：%@\n\n住所：%@\n\nほかのページからも、この問い合わせを出せます。覚えのないときは「やめる」を押してください。": @"Site: %@\n\nAddress: %@\n\nOther pages can also send this request. If you did not ask for it, press \"Cancel\".",
        @"開く": @"Open",
        @"写す": @"Copy",
        @"閉じる": @"Close",
        @"住所が正しくありません": @"The address is not right",
        @"表示の言葉 ／ Language": @"Language",
        @"ファイルを確かめる…": @"Check the files…",
        @"状態と設定を作り直す…": @"Make the status and settings anew…",
        @"ファイルの確かめ：問題はありません": @"File check: no problem found",
        @"ファイルの確かめ：問題が見つかりました": @"File check: problems found",
        @"合っている：%@": @"Right: %@",
        @"無い：%@": @"Missing: %@",
        @"値がちがう（壊れたか、入れ替わった）：%@": @"Differs (broken or replaced): %@",
        @"組み立ての記録（BUILD_RECORD.txt）が読めません": @"The build record (BUILD_RECORD.txt) cannot be read",
        @"フォルダー：%@": @"Folder: %@",
        @"状態のファイルは %ld 秒前のものです（常駐が書いていません）": @"The status file is %ld seconds old (the service is not writing it)",
        @"状態のファイルは新しいです": @"The status file is fresh",
        @"状態のファイルがありません": @"There is no status file",
        @"状態と設定を作り直しますか？": @"Make the status and settings anew?",
        @"することは次のとおりです。\n・常駐を止めて、始め直します（動いている仕事は止まります）。\n・状態と設定のファイルは、消さずに、名前に日時を付けて残します。\n・受付と結果のフォルダーが無ければ作ります（中身は消しません）。\n・メモリー、ディスク、動かし先、時間の上限の設定を、はじめの値に戻します。": @"This will be done:\n- The service is stopped and started again (a running job is stopped).\n- The status and settings files are not removed: they are kept under a name with the date and time.\n- The inbox and outbox folders are made if they are missing (what they hold is not removed).\n- The settings for memory, disk, where jobs run and the time limit go back to their first values.",
        @"作り直す": @"Make anew",
        @"作り直しました": @"Made anew",
        @"残したファイル：%@": @"Files kept: %@",
        @"（なし）": @"(none)",
        @"GohanKuuda のフォルダーが移されました": @"The GohanKuuda folder was moved",
        @"前の場所：%@\n新しい場所：%@\n\n動いている GohanKuuda は、前の場所を見たままです。そのため、メニューに「?」が出て、メモリーなどの表示が「不明」になります。\n新しい場所で開き直すと、元どおりに動きます。動いている仕事があれば、止まります。": @"Old place: %@\nNew place: %@\n\nThe running GohanKuuda still looks at the old place. That is why the menu shows \"?\" and memory and other values read \"unknown\".\nOpening it again in the new place makes it work as before. A job that is running will be stopped.",
        @"新しい場所で開き直す": @"Open again in the new place",
        @"あとで": @"Later",
        @"GohanKuuda のフォルダーが見つかりません": @"The GohanKuuda folder cannot be found",
        @"前の場所：%@\n\nフォルダーが移されたか、名前が変わったか、消されたようです。移した先が分かるときは、GohanKuuda のアプリがあるフォルダーを選んでください。": @"Old place: %@\n\nThe folder seems to have been moved, renamed or removed. If you know where it went, choose the folder that holds the GohanKuuda app.",
        @"フォルダーを選ぶ…": @"Choose the folder…",
        @"GohanKuuda のアプリがあるフォルダーを選んでください": @"Choose the folder that holds the GohanKuuda app",
        @"そのフォルダーに GohanKuuda のアプリがありません": @"That folder does not hold the GohanKuuda app",
        @"フォルダーが移されました。ここを選ぶと、新しい場所で開き直せます…": @"The folder was moved. Choose this to open again in the new place…",
        @"フォルダーが移されたため、状態が読めません": @"The folder was moved, so the status cannot be read",
        @"移動": @"Moved",
    }; });
    return t;
}
static BOOL english() { return [[[NSUserDefaults standardUserDefaults] stringForKey:@"uiLanguage"] isEqualToString:@"en"]; }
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
        if (!h) [bad addObject:[NSString stringWithFormat:T(@"無い：%@"), w[1]]];
        else if (![h isEqualToString:w[2]]) [bad addObject:[NSString stringWithFormat:T(@"値がちがう（壊れたか、入れ替わった）：%@"), w[1]]];
        else [ok addObject:[NSString stringWithFormat:T(@"合っている：%@"), w[1]]];
    }
    if (!n) [bad addObject:T(@"組み立ての記録（BUILD_RECORD.txt）が読めません")];
    for (NSString* rel in @[@"inbox", @"outbox"]) if (![fm fileExistsAtPath:sub(rel)]) [bad addObject:[NSString stringWithFormat:T(@"無い：%@"), rel]];
    KV s = readKV(sub(@"status.txt")); NSString* st;
    if (s["time"].empty()) st = T(@"状態のファイルがありません");
    else { long age = long(time(nullptr)) - atol(s["time"].c_str()); st = age < 10 ? T(@"状態のファイルは新しいです") : [NSString stringWithFormat:T(@"状態のファイルは %ld 秒前のものです（常駐が書いていません）"), age]; }
    if (good) *good = bad.count == 0;
    NSMutableArray<NSString*>* all = [NSMutableArray arrayWithObject:[NSString stringWithFormat:T(@"フォルダー：%@"), gRoot]];
    [all addObjectsFromArray:bad]; [all addObject:st]; [all addObjectsFromArray:ok];
    return [all componentsJoinedByString:@"\n"];
}
// The popup's texts: title, explanation, first button, second button. now is nil when the new place is not known.
static NSArray<NSString*>* movedTexts(NSString* now) {
    if (now) return @[T(@"GohanKuuda のフォルダーが移されました"),
        [NSString stringWithFormat:T(@"前の場所：%@\n新しい場所：%@\n\n動いている GohanKuuda は、前の場所を見たままです。そのため、メニューに「?」が出て、メモリーなどの表示が「不明」になります。\n新しい場所で開き直すと、元どおりに動きます。動いている仕事があれば、止まります。"), gRoot, now],
        T(@"新しい場所で開き直す"), T(@"あとで")];
    return @[T(@"GohanKuuda のフォルダーが見つかりません"),
        [NSString stringWithFormat:T(@"前の場所：%@\n\nフォルダーが移されたか、名前が変わったか、消されたようです。移した先が分かるときは、GohanKuuda のアプリがあるフォルダーを選んでください。"), gRoot],
        T(@"フォルダーを選ぶ…"), T(@"あとで")];
}

// v6.8 (MacBook's audit A): the login item (LaunchAgents plist, made by toggleLogin) names the app by its path. When the app
// it names is no longer there and this app runs from another place, the plist is written again with this place, so that the
// person's choice to start at login keeps working after the folder was moved. A plist naming an app that still exists (another
// copy) is left alone. Only the path in ProgramArguments changes.
static void fixLoginAgentAt(NSString* path, NSString* me) {   // path: the plist; me: this app's path (a test gives its own)
    NSMutableDictionary* pl = [[NSDictionary dictionaryWithContentsOfFile:path] mutableCopy]; if (!pl) return;
    NSArray* args = pl[@"ProgramArguments"];
    if (![args isKindOfClass:NSArray.class] || args.count != 2 || ![args[1] isKindOfClass:NSString.class]) return;
    NSString* was = args[1];
    if ([was isEqualToString:me] || [[NSFileManager defaultManager] fileExistsAtPath:was]) return;
    pl[@"ProgramArguments"] = @[args[0], me];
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
    return [[a bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]] isEqualToString:NSAppearanceNameDarkAqua];
}

@interface App : NSObject <NSApplicationDelegate, NSMenuDelegate, NSWindowDelegate>
@property(strong) NSStatusItem* item;
@property(strong) NSTask* service;
@property(strong) NSMenuItem *serviceLine, *lastLine, *pauseItem, *stopItem, *gpuItem, *cpuItem, *loginItem;
@property(strong) NSMenuItem *progState, *taskLine, *reasonLine, *gpuLine, *diskLine, *memoryLine, *resourceDetails,
                             *memoryDetails, *memoryOther, *gpuMemoryLine, *diskReason;
@property(strong) NSProgressIndicator *diskBar, *memoryBar;
@property(strong) NSImage *icon, *greenIcon, *blueIcon, *lightBlueIcon, *redIcon;
@property(strong) NSArray<NSMenuItem*>* limitItems;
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
@property BOOL serviceClash;     // the service ended with 3: another copy (left by an earlier menu) holds the lock
@property NSTimeInterval clashTried;
@property(strong) NSMutableArray* signalSources;
@property BOOL movedAsked;                  // v6.7: the popup about the moved folder was shown (it is not shown again by itself)
@property(strong) NSMenuItem* movedItem;    // v6.7: shown in the menu while the folder is not where it was
@end
@implementation App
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
    self.movedItem = [self add:m title:T(@"フォルダーが移されました。ここを選ぶと、新しい場所で開き直せます…") action:@selector(askMoved)]; self.movedItem.hidden = !rootGone();   // v6.7
    self.serviceLine = [self info:m]; self.lastLine = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    [self head:m title:T(@"計算する")];
    [self add:m title:T(@"　ファイルを選んで GPU で動かす…") action:@selector(chooseGpu)];
    [self add:m title:T(@"　ファイルを選んで CPU で動かす…") action:@selector(chooseCpu)];
    self.stopItem = [self add:m title:T(@"　いまの計算を止める") action:@selector(stopJob)];
    [self add:m title:T(@"　最後の結果を開く") action:@selector(openLast)];
    [m addItem:[NSMenuItem separatorItem]];
    [self head:m title:T(@"VRAM と擬似VRAM（実験用）")];
    self.vramLine = [self info:m];
    NSMenuItem* dsl = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSView* dv = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 344, 52)];
    self.diskSliderLabel = [NSTextField labelWithString:T(@"ディスクに置く量")];
    self.diskSliderLabel.frame = NSMakeRect(14, 30, 320, 18); self.diskSliderLabel.font = [NSFont menuFontOfSize:0];
    self.diskSlider = [NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(diskSliderMoved:)];
    self.diskSlider.frame = NSMakeRect(12, 4, 320, 24); self.diskSlider.continuous = YES; self.diskSlider.allowsTickMarkValuesOnly = YES;
    [dv addSubview:self.diskSliderLabel]; [dv addSubview:self.diskSlider];
    dsl.view = dv; [m addItem:dsl];
    NSMenuItem* place = [m addItemWithTitle:T(@"　置き場所") action:nil keyEquivalent:@""];
    self.placeMenu = [NSMenu new]; self.placeMenu.autoenablesItems = NO; self.placeMenu.delegate = self; place.submenu = self.placeMenu;
    self.suggestItem = [self add:m title:T(@"　おすすめの量にする") action:@selector(useSuggested)];
    self.vramHint = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    m = [self group:top title:T(@"くわしい様子")];
    NSMenuItem* h1 = [self info:m]; h1.title = T(@"プログラムの様子（Monitor と同じ表示）");
    self.progState = [self info:m]; self.taskLine = [self info:m]; self.reasonLine = [self info:m]; self.gpuLine = [self info:m];
    self.diskLine = [self info:m]; self.diskBar = [self gauge:m];
    self.memoryLine = [self info:m]; self.memoryBar = [self gauge:m];
    self.resourceDetails = [self info:m]; self.memoryDetails = [self info:m]; self.memoryOther = [self info:m];
    self.gpuMemoryLine = [self info:m]; self.diskReason = [self info:m];
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* h3 = [self info:m]; h3.title = T(@"メモリーの場所と割り当て");
    self.memPlaceRam = [self info:m]; self.ramBar = [self gauge:m];
    self.memPlaceGpu = [self info:m]; self.memPlaceDisk = [self info:m];
    self.memMaxLine = [self info:m];
    self.memBudgetLine = [self info:m]; self.budgetBar = [self gauge:m];
    self.memJobLine = [self info:m]; self.jobBar = [self gauge:m];
    m = [self group:top title:T(@"記録とフォルダー")];
    [self add:m title:T(@"受付のフォルダーを開く") action:@selector(openInbox)];
    [self add:m title:T(@"結果のフォルダーを開く") action:@selector(openOutbox)];
    [self add:m title:T(@"最後の実行の記録を見る") action:@selector(openLastRunLog)];
    [self add:m title:T(@"常駐の記録を見る") action:@selector(openServiceLog)];
    // v6.11: three everyday settings; what nearly nobody has to
    // change (where dropped files run, how much main memory a job may use) is one level down, and every text says what it does.
    m = [self group:top title:T(@"設定")];
    self.loginItem = [self add:m title:T(@"ログインのときに起動する") action:@selector(toggleLogin)];
    NSMenuItem* lim = [m addItemWithTitle:T(@"計算を途中で止めるまでの時間") action:nil keyEquivalent:@""];
    NSMenu* lm = [NSMenu new]; lm.autoenablesItems = NO; NSMutableArray* li = [NSMutableArray new];
    for (NSArray* p in @[@[T(@"60 秒（ふつう）"), @60], @[T(@"5 分（長い計算）"), @300], @[T(@"10 分（とても長い計算）"), @600]]) {
        NSMenuItem* i = [lm addItemWithTitle:p[0] action:@selector(setLimit:) keyEquivalent:@""]; i.target = self; i.tag = [p[1] integerValue]; [li addObject:i];
    }
    self.limitItems = li; lim.submenu = lm;
    // v6.6: the language of every text of the menu (the two names are shown in their own language, so either can be found)
    NSMenuItem* langItem = [m addItemWithTitle:T(@"表示の言葉 ／ Language") action:nil keyEquivalent:@""];
    NSMenu* lgm = [NSMenu new]; lgm.autoenablesItems = NO;
    for (NSArray* p in @[@[@"日本語", @"ja"], @[@"English", @"en"]]) {
        NSMenuItem* i = [lgm addItemWithTitle:p[0] action:@selector(setLanguage:) keyEquivalent:@""]; i.target = self; i.representedObject = p[1];
        i.state = [p[1] isEqualToString:@"en"] == english() ? NSControlStateValueOn : NSControlStateValueOff;
    }
    langItem.submenu = lgm;
    m = [self group:m title:T(@"上級者向け（ふつうは変えません）")];
    NSMenuItem* h2 = [self info:m]; h2.title = T(@"受付のフォルダーに入れたファイルを動かす所");
    self.gpuItem = [self add:m title:T(@"　GPU（ふつうはこちら）") action:@selector(setGpu)];
    self.cpuItem = [self add:m title:T(@"　CPU（遅い。確かめるとき用）") action:@selector(setCpu)];
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* h5 = [self info:m]; h5.title = T(@"計算に使ってよい本体メモリー");
    // The slider.
    NSMenuItem* sl = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSView* sv = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 344, 52)];
    self.memSliderLabel = [NSTextField labelWithString:T(@"おまかせ")];
    self.memSliderLabel.frame = NSMakeRect(14, 30, 320, 18); self.memSliderLabel.font = [NSFont menuFontOfSize:0];
    self.memSlider = [NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(memSliderMoved:)];
    self.memSlider.frame = NSMakeRect(12, 4, 320, 24); self.memSlider.continuous = YES; self.memSlider.allowsTickMarkValuesOnly = YES;
    [sv addSubview:self.memSliderLabel]; [sv addSubview:self.memSlider];
    sl.view = sv; [m addItem:sl];
    m = [self group:top title:T(@"困ったとき")];
    [self add:m title:T(@"ファイルを確かめる…") action:@selector(checkFiles)];   // v6.7
    [self add:m title:T(@"状態と設定を作り直す…") action:@selector(remakeState)];   // v6.7
    [m addItem:[NSMenuItem separatorItem]];
    NSMenuItem* hv = [self info:m]; hv.title = [NSString stringWithFormat:T(@"版：%@"), T(kVersion)];
    NSMenuItem* h0 = [self info:m]; h0.title = T(@"GohanKuuda（実験用 CUDA 方式。NVIDIA の CUDA ではありません）");
    m = top;
    [m addItem:[NSMenuItem separatorItem]];
    self.pauseItem = [self add:m title:T(@"一時停止") action:@selector(togglePause)];
    NSMenuItem* q = [m addItemWithTitle:T(@"GohanKuuda を終了") action:@selector(quit) keyEquivalent:@"q"]; q.target = self;
    self.item.menu = m;
    self.memSteps = nil; self.diskSteps = nil;
    [self rebuildPlaces]; [self rebuildMemSlider]; [self rebuildDiskSlider];
}
- (void)setLanguage:(NSMenuItem*)i {
    NSString* v = [i.representedObject isEqualToString:@"en"] ? @"en" : @"ja";
    [[NSUserDefaults standardUserDefaults] setObject:v forKey:@"uiLanguage"];
    [self buildMenu]; [self refresh];
}
- (void)applicationDidFinishLaunching:(NSNotification*)n {
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    [d registerDefaults:@{@"device": @"gpu", @"runLimit": @60, @"memFraction": @100, @"memLimitMiB": @0, @"diskLimit": @"off"}];
    self.item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    [self buildMenu];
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
    [self startService];
    [NSTimer scheduledTimerWithTimeInterval:1 target:self selector:@selector(refresh) userInfo:nil repeats:YES];
    [self refresh];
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
    NSString* text = [NSString stringWithFormat:@"device=%@\nrun_limit=%ld\nmem_limit_mib=%ld\nmem_fraction=%ld\ndisk_limit=%@\n", device, runLimit, limitMiB, fraction, dl];
    NSString* dir = [d stringForKey:@"diskDir"];   // v6.10: without it the service uses its own folder at the top of the chosen disk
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
    // v6.7: the folder was moved while this menu runs: say so once in a popup; the menu item stays until it is settled
    const BOOL gone = rootGone();
    if (gone) { self.movedItem.hidden = NO; if (!self.movedAsked) { self.movedAsked = YES; dispatch_async(dispatch_get_main_queue(), ^{ [self askMoved]; }); } }
    else if (self.movedAsked || !self.movedItem.hidden) { self.movedAsked = NO; self.movedItem.hidden = YES; }   // it is back where it was
    KV s = readKV(sub(@"status.txt"));
    self.state = s["state"];
    long age = s["time"].empty() ? 9999 : long(time(nullptr)) - atol(s["time"].c_str());
    BOOL alive = self.service.running;
    NSString* serviceText; NSString* serviceLabel = nil;
    if (self.paused) { serviceText = T(@"一時停止中です（受付に入れたものは、再開すると動きます）"); serviceLabel = T(@"停止中"); }
    else if (!alive && self.serviceClash) {
        serviceText = T(@"前の常駐が残っていて、新しい常駐を始められません。前の常駐（gohankuuda_resident）が終わると、自動で始め直します"); serviceLabel = T(@"常駐が重複");
        if ([NSDate timeIntervalSinceReferenceDate] - self.clashTried >= 5) [self startService];
    }
    else if (!alive) { serviceText = T(@"常駐の仕組みが止まっています"); serviceLabel = T(@"常駐が停止"); }
    else if (self.state == "building") { serviceText = [NSString stringWithFormat:T(@"組み立て中：%@"), ns(s["job"])]; serviceLabel = T(@"組立中"); }
    else if (self.state == "running") serviceText = [NSString stringWithFormat:T(@"実行中：%@"), ns(s["job"])];
    else if (self.state == "waiting") { serviceText = [NSString stringWithFormat:T(@"負荷が下がるのを待っています：%@"), ns(s["job"])]; serviceLabel = T(@"待機"); }
    else if (self.state == "idle" && age < 10) serviceText = T(@"待ち受け中です。受付に .cu を入れると動きます");
    else { serviceText = T(@"状態が読めません"); serviceLabel = @"?"; }
    if (gone) { serviceText = T(@"フォルダーが移されたため、状態が読めません"); serviceLabel = T(@"移動"); }   // v6.7: the reason, instead of "?"
    BOOL busyNow = self.state == "building" || self.state == "running" || self.state == "waiting";
    if (busyNow) serviceText = [serviceText stringByAppendingString:T(@"（時間と量は、変えて 2 秒ほどでこの計算にも効きます。使っている量より小さくすると止まります）")];
    self.serviceLine.title = serviceText;

    // The program's own status file: the running job's, else the last job's.
    NSString* last = [self lastJob];
    BOOL busy = self.state == "running" || self.state == "building" || self.state == "waiting";
    NSString* progPath = busy && !s["job"].empty() ? [[sub(@"work") stringByAppendingPathComponent:ns(s["job"])] stringByAppendingPathComponent:@"ssd2cuda.status"]
                       : last ? [[sub(@"outbox") stringByAppendingPathComponent:last] stringByAppendingPathComponent:@"ssd2cuda.status"] : nil;
    KV p = progPath ? readProgramStatus(progPath) : KV();
    if (p.empty()) p["state"] = "idle";
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
    if (self.utilAt == 0 || now - self.utilAt >= 2) { self.util = gpuUtilization(); self.utilAt = now; }
    int util = self.util;
    const std::string& pst = p["state"];
    BOOL dark = isDark(self.item.button.effectiveAppearance);
    NSString *progText, *label;
    if (pst == "gpu" || pst == "both") { progText = pst == "both" ? T(@"GPUとCPUで比べるプログラムが動作中") : T(@"GPU方式のプログラムが動作中"); label = pst == "both" ? T(@"GPUとCPUで比較中") : T(@"GPU計算中"); }
    else if (pst == "cpu") { progText = T(@"CPU方式のプログラムが動作中"); label = T(@"CPU計算中"); }
    else { progText = T(@"待機中"); label = @"GPU"; }
    const std::string& ending = p["ending"];
    bool abnormalEnd = s2c::monitor::abnormal(ending);
    if (abnormalEnd) {
        progText = ending == "fault" ? T(@"異常終了：ディスクに置いたメモリーの読み書きに失敗しました。結果は使わないでください")
                                     : T(@"異常終了：プログラムが途中で消えました。結果は使わないでください");
        label = T(@"異常終了");
    } else if (ending == "signal" && pst == "idle") progText = T(@"途中で止められました。結果は最後まで計算されていません");
    if (serviceLabel && !abnormalEnd) label = serviceLabel;

    NSFont* font = [NSFont menuBarFontOfSize:0];
    NSMutableAttributedString* title = [NSMutableAttributedString new];
    if (self.icon) {
        self.item.button.image = abnormalEnd ? self.redIcon : pst == "gpu" || pst == "both" ? self.greenIcon
                               : pst == "cpu" ? (dark ? self.lightBlueIcon : self.blueIcon) : self.icon;
        [title appendAttributedString:[[NSAttributedString alloc] initWithString:@" " attributes:@{NSFontAttributeName: font}]];
    }
    NSString* rest = util >= 0 && !abnormalEnd && !serviceLabel ? [NSString stringWithFormat:@"%@ %d%%", label, util] : label;
    // v6.10: used / set, from the running program's own
    // status file; a program that has ended holds nothing. Shown while pseudo VRAM is on.
    NSString* fake = [self fakeText:s program:self.state == "running" ? p : KV()];
    if (fake) rest = [NSString stringWithFormat:@"%@ ｜ %@", rest, fake];
    self.item.button.toolTip = fake ? T(@"擬似VRAM（実験用）：使っている量 / 設定した量") : nil;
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
    self.memPlaceRam.title = [NSString stringWithFormat:T(@"本体のメモリー：全体 %@、いま使える %@（システムの予備 %@）"), gb(total), gb(avail), gb(reserve)];
    self.ramBar.doubleValue = total > 0 && avail >= 0 ? 1 - avail / total : 0; self.ramBar.hidden = total <= 0;
    self.memPlaceGpu.title = [NSString stringWithFormat:T(@"GPU（%@）：使うよう勧める量 %@、1 つのバッファーの最大 %@%@"), (s["gpu_name"].empty() ? T(@"不明") : ns(s["gpu_name"])),
        gb(gws), gb(gbuf), s["gpu_unified"] == "1" ? T(@"、本体のメモリーと共有") : @""];
    self.memPlaceDisk.title = s["disk_mount"].empty() ? T(@"ディスク（ディスクに置く機能）：選ばれていません")
        : [NSString stringWithFormat:T(@"ディスク（ディスクに置く機能）：%@、空き %@"), placeName(s["disk_mount"]), gb(dfree)];
    double cap = num("mem_cap"), room = num("disk_room");
    self.memMaxLine.title = [NSString stringWithFormat:T(@"上限：%@（本体で使える %@、ディスクの余裕 %@ の小さい方）、GPU の分 %@"),
        memText(cap), memText(usable), memText(room), memText(gmax)];
    self.memBudgetLine.title = [NSString stringWithFormat:T(@"次の仕事に割り当てる量：%@、GPU の分 %@"), memText(budget), memText(gbud)];
    self.budgetBar.doubleValue = total > 0 && budget >= 0 ? budget / total : 0; self.budgetBar.hidden = total <= 0;
    if (jb > 0) {
        self.memJobLine.title = [NSString stringWithFormat:T(@"いまの仕事：使っている量の最大 %@ ／ 割り当て %@"), gb(jp), gb(jb)];
        self.jobBar.doubleValue = jp > 0 ? std::min(1.0, jp / jb) : 0; self.jobBar.hidden = NO;
    } else { self.memJobLine.title = T(@"いまの仕事：なし"); self.jobBar.hidden = YES; }
    if (!self.memSteps) [self rebuildMemSlider];
    if (!self.diskSteps) [self rebuildDiskSlider];

    if (last) {
        KV r = readKV([[sub(@"outbox") stringByAppendingPathComponent:last] stringByAppendingPathComponent:@"result.txt"]);
        std::string v = r["verdict"];
        NSString* jv = v.rfind("finished (exit 0)", 0) == 0 ? T(@"成功") : v.rfind("build failed", 0) == 0 ? T(@"組み立ての失敗")
                     : v == "run ended with over the time limit" ? T(@"時間の上限で止めました") : v == "run ended with over the memory budget" ? T(@"メモリーの割り当てを超えたので止めました")
                     : v == "run ended with over the pseudo VRAM limit" ? T(@"擬似VRAM の量を超えたので止めました") : v.find("stopped from the menu") != std::string::npos ? T(@"メニューから止めました")
                     : v.empty() ? T(@"記録なし") : [T(@"失敗：") stringByAppendingString:ns(v)];
        self.lastLine.title = [NSString stringWithFormat:T(@"最後の結果：%@（%@、%@）"), last, jv, r["device"] == "cpu" ? @"CPU" : @"GPU"];
    } else self.lastLine.title = T(@"最後の結果：まだありません");
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults];
    BOOL cpu = [[d stringForKey:@"device"] isEqualToString:@"cpu"];
    self.gpuItem.state = cpu ? NSControlStateValueOff : NSControlStateValueOn;
    self.cpuItem.state = cpu ? NSControlStateValueOn : NSControlStateValueOff;
    long limit = [d integerForKey:@"runLimit"];
    for (NSMenuItem* i in self.limitItems) i.state = i.tag == limit ? NSControlStateValueOn : NSControlStateValueOff;
    const BOOL jobNow = alive && !s["job"].empty() && s["state"] != "idle" && s["state"] != "stopped", asked = [[NSFileManager defaultManager] fileExistsAtPath:sub(@"stop_job")];
    self.stopItem.enabled = jobNow && !asked; self.stopItem.title = jobNow && asked ? T(@"　計算を止めています…") : T(@"　いまの計算を止める");
    self.pauseItem.title = self.paused ? T(@"再開") : T(@"一時停止");
    self.loginItem.state = [[NSFileManager defaultManager] fileExistsAtPath:agentPath()] ? NSControlStateValueOn : NSControlStateValueOff;
}
- (void)choose:(NSString*)device {
    NSOpenPanel* p = [NSOpenPanel openPanel];
    p.canChooseFiles = YES; p.canChooseDirectories = YES; p.allowsMultipleSelection = YES;
    p.message = [NSString stringWithFormat:T(@"%@ で動かす .cu のファイル、または .cu の入ったフォルダーを選んでください"), [device isEqualToString:@"cpu"] ? @"CPU" : @"GPU"];
    [NSApp activateIgnoringOtherApps:YES];
    if ([p runModal] != NSModalResponseOK) return;
    NSFileManager* fm = [NSFileManager defaultManager]; NSMutableArray* bad = [NSMutableArray new];
    for (NSURL* u in p.URLs) {
        BOOL dir = NO; [fm fileExistsAtPath:u.path isDirectory:&dir];
        NSString* name = u.lastPathComponent;
        if (!dir && ![name.pathExtension isEqualToString:@"cu"]) { [bad addObject:name]; continue; }
        NSString* stem = dir ? name : name.stringByDeletingPathExtension;
        NSString* target = [NSString stringWithFormat:@"%@.%@%@", stem, device, dir ? @"" : @".cu"];
        NSString* tmp = [sub(@"inbox") stringByAppendingPathComponent:[@"." stringByAppendingString:target]];
        NSString* dst = [sub(@"inbox") stringByAppendingPathComponent:target];
        if ([fm fileExistsAtPath:dst]) { [bad addObject:[name stringByAppendingString:T(@"（同じ名前が受付にあります）")]]; continue; }
        NSError* e = nil;
        if (![fm copyItemAtPath:u.path toPath:tmp error:&e] || ![fm moveItemAtPath:tmp toPath:dst error:&e])
            [bad addObject:[NSString stringWithFormat:T(@"%@（%@）"), name, e.localizedDescription]];
    }
    if (bad.count) {
        NSAlert* a = [NSAlert new]; a.messageText = T(@"受付に入れられなかったものがあります");
        a.informativeText = [[bad componentsJoinedByString:@"\n"] stringByAppendingString:T(@"\n\n.cu のファイルか、.cu の入ったフォルダーを選んでください。")];
        [a runModal];
    }
    [self refresh];
}
- (void)chooseGpu { [self choose:@"gpu"]; }
- (void)chooseCpu { [self choose:@"cpu"]; }
- (void)setGpu { [[NSUserDefaults standardUserDefaults] setObject:@"gpu" forKey:@"device"]; [self settingsChanged]; [self refresh]; }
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
    NSString* t = v == 0 ? [NSString stringWithFormat:T(@"おまかせ（いまは %@ まで）"), memText(double(capMiB) * 1048576)]
                         : [NSString stringWithFormat:T(@"%@ まで（いま使える最大は %@）"), memText(double(v) * 1048576), memText(double(capMiB) * 1048576)];
    if (want > 0 && uint64_t(want) > capMiB && v == 0) t = [NSString stringWithFormat:T(@"%@ は多すぎるので、使える最大まで"), memText(double(want) * 1048576)];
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
    self.diskSliderLabel.stringValue = mount.length == 0 ? T(@"擬似VRAM：下の「置き場所」を選ぶと使えます")
        : roomMiB < 256 ? T(@"擬似VRAM：この置き場所は、安全に使える空きが足りません")
        : use == 0 ? [NSString stringWithFormat:T(@"擬似VRAM：使わない（安全な最大 %@）"), room]
        : use == roomMiB ? [NSString stringWithFormat:T(@"擬似VRAM：%@（安全な最大）"), room]
        : [NSString stringWithFormat:T(@"擬似VRAM：%@（安全な最大 %@）"), memText(double(use) * 1048576), room];
    KV s = readKV(sub(@"status.txt")); double base = strtod(s["gpu_working_set"].c_str(), nullptr), fake = double(use) * 1048576;
    self.vramLine.title = base <= 0 ? T(@"　合計：GPU の情報を待っています")
        : use ? [NSString stringWithFormat:T(@"　合計 %@ ＝ 本体 %@ ＋ 擬似VRAM %@"), memText(base + fake), memText(base), memText(fake)] : [NSString stringWithFormat:T(@"　合計 %@（本体だけ）"), memText(base)];
    uint64_t good = safemax::suggest(roomMiB << 20, safemax::ram());
    self.suggestItem.title = [NSString stringWithFormat:T(@"　おすすめの量にする（%@）"), memText(double(good))]; self.suggestItem.hidden = mount.length == 0 || good < safemax::kStep; self.suggestItem.enabled = uint64_t(good >> 20) != use;
    double speed = [[NSUserDefaults standardUserDefaults] doubleForKey:@"diskSpeed"], sec = speed > 0 ? fake / speed : 0;
    self.vramHint.hidden = sec <= 0;
    if (sec > 0) self.vramHint.title = [NSString stringWithFormat:sec > [[NSUserDefaults standardUserDefaults] integerForKey:@"runLimit"] ? T(@"　全部使う計算は約 %@。設定の時間より長く、途中で止まります") : T(@"　全部使う計算は約 %@（めやす）"),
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
        NSString* t = !p.present ? [NSString stringWithFormat:T(@"%@（つながっていません）"), name] : small ? [NSString stringWithFormat:T(@"%@（余裕が足りません）"), name]
            : [NSString stringWithFormat:T(@"%@（%@、安全な最大 %@）"), name, p.kind == "external" ? T(@"外づけ") : T(@"内蔵"), memText(double(p.room))];
        NSMenuItem* i = [self.placeMenu addItemWithTitle:t action:@selector(choosePlace:) keyEquivalent:@""];
        i.target = self; i.representedObject = ns(p.mount); i.enabled = p.present && !small; i.state = p.current ? NSControlStateValueOn : NSControlStateValueOff;
    }
}
- (void)placeAlert:(NSString*)title text:(NSString*)text { [NSApp activateIgnoringOtherApps:YES]; NSAlert* a = [NSAlert new]; a.messageText = title; a.informativeText = text; [a runModal]; }
// A program checks the saved record when it first keeps memory on disk, so the record changes only between jobs.
- (void)choosePlace:(NSMenuItem*)i {
    if (self.service.running && readKV(sub(@"status.txt"))["state"] != "idle") { [self placeAlert:T(@"仕事が動いているあいだは、置き場所を変えられません") text:T(@"仕事が終わってから、もう一度選んでください。")]; return; }
    std::string why = "missing", dir;
    for (const places::Place& p : places::list()) if ([ns(p.mount) isEqualToString:i.representedObject]) { why = places::choose(p); dir = p.dir; }
    if (!why.empty()) { [self placeAlert:T(@"置き場所を変えられませんでした") text:[NSString stringWithFormat:T(@"前の置き場所のままです。（%@）"), ns(why)]]; return; }
    [[NSUserDefaults standardUserDefaults] setObject:ns(dir) forKey:@"diskDir"];
    [self measureSpeed:dir];
    [self settingsChanged];
}
- (void)menuWillOpen:(NSMenu*)menu { if (menu == self.placeMenu) [self rebuildPlaces]; if (menu == self.item.menu) { [self rebuildMemSlider]; [self rebuildDiskSlider]; } }
- (void)setLimit:(NSMenuItem*)i { [[NSUserDefaults standardUserDefaults] setInteger:i.tag forKey:@"runLimit"]; [self settingsChanged]; [self refresh]; }
- (void)openPath:(NSString*)p { [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:p]]; }
- (void)openText:(NSString*)p {
    [[NSWorkspace sharedWorkspace] openURLs:@[[NSURL fileURLWithPath:p]] withApplicationAtURL:[NSURL fileURLWithPath:@"/System/Applications/TextEdit.app"]
                              configuration:[NSWorkspaceOpenConfiguration configuration] completionHandler:nil];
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
    NSAlert* a = [NSAlert new];
    a.messageText = T(@"ログインのときに GohanKuuda を起動しますか？");
    a.informativeText = [NSString stringWithFormat:T(@"次のファイルを作ります。外すときは、もう一度この項目を押してください。\n%@"), agentPath()];
    [a addButtonWithTitle:T(@"起動する")]; [a addButtonWithTitle:T(@"やめる")];
    [NSApp activateIgnoringOtherApps:YES];
    if ([a runModal] != NSAlertFirstButtonReturn) return;
    NSDictionary* plist = @{@"Label": kAgentLabel, @"ProgramArguments": @[@"/usr/bin/open", [[NSBundle mainBundle] bundlePath]], @"RunAtLoad": @YES};
    [fm createDirectoryAtPath:[agentPath() stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
    if (![plist writeToURL:[NSURL fileURLWithPath:agentPath()] error:nil]) { NSAlert* e = [NSAlert new]; e.messageText = T(@"設定のファイルを作れませんでした"); [e runModal]; }
    [self refresh];
}
// v6.7: the popup. With the new place known: explain, and open again there on the first button. Else: let the person choose
// the folder. "Later" leaves everything as it is; the menu item opens this popup again.
- (void)askMoved {
    if (!rootGone()) return;
    NSString* now = rootNow(); NSArray<NSString*>* x = movedTexts(now);
    [NSApp activateIgnoringOtherApps:YES];
    NSAlert* a = [NSAlert new]; a.messageText = x[0]; a.informativeText = x[1]; [a addButtonWithTitle:x[2]]; [a addButtonWithTitle:x[3]];
    if ([a runModal] != NSAlertFirstButtonReturn) return;
    if (!now) {
        NSOpenPanel* p = [NSOpenPanel openPanel]; p.canChooseDirectories = YES; p.canChooseFiles = NO; p.allowsMultipleSelection = NO;
        p.message = T(@"GohanKuuda のアプリがあるフォルダーを選んでください");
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
    NSAlert* a = [NSAlert new]; a.messageText = good ? T(@"ファイルの確かめ：問題はありません") : T(@"ファイルの確かめ：問題が見つかりました");
    a.informativeText = r; if (!good) a.alertStyle = NSAlertStyleWarning; [a runModal];
}
// v6.7: the status and the settings made anew. Nothing is removed: the two files are kept under a dated name.
- (void)remakeState {
    [NSApp activateIgnoringOtherApps:YES];
    NSAlert* a = [NSAlert new]; a.messageText = T(@"状態と設定を作り直しますか？");
    a.informativeText = T(@"することは次のとおりです。\n・常駐を止めて、始め直します（動いている仕事は止まります）。\n・状態と設定のファイルは、消さずに、名前に日時を付けて残します。\n・受付と結果のフォルダーが無ければ作ります（中身は消しません）。\n・メモリー、ディスク、動かし先、時間の上限の設定を、はじめの値に戻します。");
    [a addButtonWithTitle:T(@"やめる")]; [a addButtonWithTitle:T(@"作り直す")];   // the safe answer is the default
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
    for (NSString* k in @[@"device", @"runLimit", @"memFraction", @"memLimitMiB", @"diskLimit"]) [ud removeObjectForKey:k];   // v6.8 (E): back to registerDefaults' values
    asideMetalCache();   // v6.8 (F)
    self.memSteps = nil; self.diskSteps = nil;
    if (!self.paused) [self startService];
    [self refresh];
    NSAlert* b = [NSAlert new]; b.messageText = T(@"作り直しました");
    b.informativeText = [NSString stringWithFormat:T(@"残したファイル：%@"), kept.count ? [kept componentsJoinedByString:@"、"] : T(@"（なし）")]; [b runModal];
}
- (void)quit { [self stopService]; [NSApp terminate:nil]; }
- (void)applicationWillTerminate:(NSNotification*)n { [self stopService]; }
@end

int main(int argc, const char** argv) {
    @autoreleasepool {
        gRoot = [[[NSBundle mainBundle] bundlePath] stringByDeletingLastPathComponent];
        gAppName = [[[NSBundle mainBundle] bundlePath] lastPathComponent];
        gRootRef = [[NSURL fileURLWithPath:gRoot isDirectory:YES] fileReferenceURL];   // v6.7
        gAppRef = [[NSBundle mainBundle].bundleURL fileReferenceURL]; gBundleId = [NSBundle mainBundle].bundleIdentifier;   // v6.8
        NSApplication* app = [NSApplication sharedApplication];
        app.activationPolicy = NSApplicationActivationPolicyAccessory;
        App* d = [App new]; app.delegate = d;
        [app run];
    }
}
