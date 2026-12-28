// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Test of the menu: builds the real GohanKuudaMenu.mm for a separate folder, prints its items and moves its controls.
// Its output is in Japanese. "ok" and "BAD" mark each check; the last line is "menu bad=0" when all of them pass.
// Build (in the repository folder):
//   clang++ -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=14.0 -I app -I engine/cuda/runtime tests/menu_test.mm
//     -o menu_test -framework Cocoa -framework IOKit -framework DiskArbitration
// Run with a separate folder, so that your own settings are not touched. The place it chooses is on the internal disk:
//   T=$PWD/dist/test; mkdir -p "$T/home/Library/Application Support/GohanKuuda" "$T/inbox" "$T/outbox"
//   chmod 700 "$T/home/Library/Application Support/GohanKuuda"
//   CFFIXED_USER_HOME="$T/home" ./menu_test "$T" /System/Volumes/Data
// メニューの試験：本物と同じ GohanKuudaMenu.mm を試験用の場所で組み立て、項目を文字で表示し、操作する
#define main app_main
#include "GohanKuudaMenu.mm"
#undef main
static int bad = 0;
static void ck(BOOL ok, const char* what) { printf("%s %s\n", ok ? "ok " : "BAD", what); bad += !ok; }
static void dump(NSMenu* m, int d) { for (NSMenuItem* i in m.itemArray) { if (i.hidden) continue; NSString* t = i.separatorItem ? @"────────" : i.title;
    if (i.view) for (NSView* v in i.view.subviews) { if ([v isKindOfClass:NSTextField.class]) t = [@"[つまみ] " stringByAppendingString:((NSTextField*)v).stringValue]; if ([v isKindOfClass:NSProgressIndicator.class]) t = @"[目盛り]"; }
    printf("%*s%s%s%s%s\n", d * 4, "", i.state == NSControlStateValueOn ? "✓" : "", t.UTF8String, i.submenu ? " ▶" : "", i.enabled || i.separatorItem ? "" : "  (文だけ)"); if (i.submenu) dump(i.submenu, d + 1); } }
static NSString* settings() { return [NSString stringWithContentsOfFile:sub(@"settings.txt") encoding:NSUTF8StringEncoding error:nil]; }
static void state(NSString* st, uint64_t room, NSString* mount) { [[NSString stringWithFormat:@"state=%@\ntime=%ld\ngpu_working_set=1610612736\nmem_total=17179869184\nmem_cap=5000000000\nchosen_room=%llu\ndisk_mount=%@\n", st, time(nullptr), room, mount] writeToFile:sub(@"status.txt") atomically:YES encoding:NSUTF8StringEncoding error:nil]; }
static void spin(double s) { [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:s]]; }
// 知らせの窓を出さずに、文だけを覚える
@interface QuietApp : App @property (strong) NSString* said; @end
@implementation QuietApp
- (void)placeAlert:(NSString*)title text:(NSString*)text { self.said = [NSString stringWithFormat:@"%@／%@", title, text]; }
@end
int main(int c, char** v) { @autoreleasepool {
    gRoot = [NSString stringWithUTF8String:v[1]]; [NSApplication sharedApplication]; NSApp.activationPolicy = NSApplicationActivationPolicyAccessory;
    printf("home %s\n", NSHomeDirectory().UTF8String); if (![NSHomeDirectory() hasPrefix:gRoot]) { printf("試し用の場所でない\n"); return 2; }
    NSUserDefaults* d = [NSUserDefaults standardUserDefaults]; for (NSString* k in @[@"diskLimit", @"diskDir", @"diskSpeed", @"uiLanguage"]) [d removeObjectForKey:k];
    ck(!englishFor(nil, @"ja-JP") && englishFor(nil, @"en-US") && englishFor(nil, @"fr-FR") && !englishFor(nil, nil) && englishFor(@"en", @"ja-JP") && !englishFor(@"ja", @"en-US"), "表示言語：選択した言語を優先し、選択がなければ Mac の設定に従う");
    [d setObject:@"ja" forKey:@"uiLanguage"];
    [d registerDefaults:@{@"device": @"gpu", @"runLimit": @60, @"memFraction": @100, @"memLimitMiB": @0, @"diskLimit": @"off"}];
    QuietApp* a = [QuietApp new]; a.item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength]; const uint64_t G = 1ull << 30;
    state(@"idle", 0, @""); [a buildMenu]; [a menuWillOpen:a.item.menu]; printf("--- 初めて使用する場合\n%s\n%s\n", a.diskSliderLabel.stringValue.UTF8String, a.vramLine.title.UTF8String); ck(!a.diskSlider.enabled && a.suggestItem.hidden, "置き場所を選ぶまでは動かせない");
    state(@"idle", 34 * G, @"/System/Volumes/Data"); [d setObject:@"32768" forKey:@"diskLimit"]; [d setDouble:400e6 forKey:@"diskSpeed"]; [a menuWillOpen:a.item.menu]; [a refresh]; printf("--- iMac と同じ量の場合\n"); dump(a.item.menu, 0);
    ck([a.vramLine.title containsString:@"33.5 G"], "合計は 1.5 と 32 で 33.5"); ck(a.diskSteps.count == 1 + 3 + 33 + 1, "つまみは 34 G で止まる");
    a.diskSlider.integerValue = a.diskSteps.count - 1; [a diskSliderMoved:a.diskSlider]; printf("%s / %s\n", a.diskSliderLabel.stringValue.UTF8String, a.vramLine.title.UTF8String); ck([settings() containsString:@"disk_limit=max\n"], "右の端は最大");
    a.diskSlider.integerValue = 0; [a diskSliderMoved:a.diskSlider]; printf("%s / %s\n", a.diskSliderLabel.stringValue.UTF8String, a.vramLine.title.UTF8String); ck([settings() containsString:@"disk_limit=off\n"], "左の端は使わない");
    [a useSuggested]; [a menuWillOpen:a.item.menu]; printf("%s / %s\n", a.diskSliderLabel.stringValue.UTF8String, a.vramLine.title.UTF8String); ck([settings() containsString:@"disk_limit=16384\n"] && !a.suggestItem.enabled, "おすすめは 16 G");
    [d setObject:@"65536" forKey:@"diskLimit"]; [a menuWillOpen:a.item.menu]; ck([a.vramLine.title containsString:@"35.5 G"], "大きすぎる設定は最大の 34 G と見せる");
    NSUInteger n = a.diskSteps.count; state(@"running", 2 * G, @"/System/Volumes/Data"); [a rebuildDiskSlider]; ck(a.diskSteps.count == n, "仕事中はつまみの幅が変わらない");
    state(@"idle", 34 * G, @"/System/Volumes/Data"); printf("--- 置き場所\n"); [a rebuildPlaces];
    {   // 計算中に保存先を変える：選べて、次の計算からと知らせる
        NSTask* t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/bin/sleep"]; t.arguments = @[@"30"]; [t launchAndReturnError:nil]; a.service = t;
        NSString* rec = ns(places::support() + "/disk_selection"); NSString* other = @"uuid=00000000-0000-0000-0000-000000000000\nmount=/Volumes/試し\nname=試し\nkind=external\n";
        auto pick = [&](NSString* st) { [other writeToFile:rec atomically:NO encoding:NSUTF8StringEncoding error:nil]; chmod(rec.fileSystemRepresentation, 0600); state(st, 34 * G, @"/Volumes/試し"); a.said = nil; [a rebuildPlaces];
            for (NSMenuItem* i in a.placeMenu.itemArray.copy) if ([i.representedObject isEqualToString:ns(v[2])]) [a choosePlace:i]; return places::saved("mount", places::support()) == v[2]; };
        ck(pick(@"running") && [a.said hasPrefix:T(@"次の計算から、新しい保存先を使用します")] && [a.said containsString:@"取り外さないでください"], "計算中でも保存先を選べて、知らせが出る"); printf("%s\n", a.said.UTF8String);
        [a rebuildPlaces]; a.said = nil; for (NSMenuItem* i in a.placeMenu.itemArray.copy) if ([i.representedObject isEqualToString:ns(v[2])]) [a choosePlace:i]; ck(!a.said, "同じ保存先を選び直しても知らせは出ない");
        ck(pick(@"building") && !a.said, "組み立て中は、知らせなしで選べる"); ck(pick(@"idle") && !a.said, "計算していないときは、知らせなしで選べる");
        [t terminate]; a.service = nil; state(@"idle", 34 * G, @"/System/Volumes/Data"); [a rebuildPlaces]; spin(4);
    }
    for (int k = 2; k < c; ++k) for (NSMenuItem* i in a.placeMenu.itemArray.copy) if ([i.representedObject isEqualToString:ns(v[k])]) { [a choosePlace:i]; spin(5); [a rebuildPlaces]; std::string now = places::saved("mount", places::support());
        printf("%s を選ぶ：書く速さ 毎秒 %.0f MB\n", v[k], [d doubleForKey:@"diskSpeed"] / 1e6); ck(now == v[k], "記録が変わる"); ck([settings() containsString:[NSString stringWithFormat:@"disk_dir=%@\n", ns(places::folder(v[k]))]], "設定に場所が入る"); ck([d doubleForKey:@"diskSpeed"] > 0, "速さが測れる"); }
    dump(a.placeMenu, 1);
    printf("--- メニューバー\n"); [d setObject:@"32768" forKey:@"diskLimit"]; auto bar = [&] { [a refresh]; NSString* t = a.item.button.title; printf("%s\n", t.UTF8String); return t; };
    ck([bar() hasSuffix:@"擬似VRAM 0 / 32 G"], "計算がないときは 0");
    NSString* w = [sub(@"work") stringByAppendingPathComponent:@"J1"]; [NSFileManager.defaultManager createDirectoryAtPath:w withIntermediateDirectories:YES attributes:nil error:nil];
    auto prog = [&](uint64_t used) { state(@"running\njob=J1", 2 * G, @"/System/Volumes/Data"); [[NSString stringWithFormat:@"state=gpu\nmode=cuda\npid=%d\ntime=%ld\ndisk_used_by_us=%llu\ndisk_cap=%llu\n", getpid(), time(nullptr), used, 32 * G] writeToFile:[w stringByAppendingPathComponent:@"ssd2cuda.status"] atomically:YES encoding:NSUTF8StringEncoding error:nil]; };
    prog(512ull << 20); ck([bar() hasSuffix:@"擬似VRAM 512 M / 32 G"], "計算中：512 M"); prog(12 * G + G / 2); ck([bar() hasSuffix:@"擬似VRAM 12.5 G / 32 G"], "計算中：12.5 G（空きが減っても設定の量は 32 G）");
    ck([a.item.menu itemWithTitle:@"GohanKuuda（実験用）"] && [a.item.menu itemWithTitle:@"VRAM と擬似VRAM（実験用）"] && [a.vramLine.title containsString:@"＋ 擬似VRAM"], "見出しに実験用と擬似VRAM");
    NSMenu* set = [a.item.menu itemWithTitle:@"設定"].submenu; int seen = 0; for (NSMenuItem* i in set.itemArray) seen += !i.hidden && !i.separatorItem; ck(seen == 5 && set.itemArray.lastObject.submenu.itemArray.count == 6, "設定は四つと上級者向けだけ");
    [a setCpu]; ck([settings() containsString:@"device=cpu\n"] && a.cpuItem.state == NSControlStateValueOn, "CPU を選べる"); [a setGpu]; ck([settings() containsString:@"device=gpu\n"], "GPU に戻せる");
    [a setLimit:a.limitItems[1]]; ck([settings() containsString:@"run_limit=300\n"], "5 分を選べる"); [a setLimit:a.limitItems[0]]; ck([settings() containsString:@"run_limit=60\n"], "60 秒に戻せる");
    a.memSlider.integerValue = 2; [a memSliderMoved:a.memSlider]; printf("%s\n", a.memSliderLabel.stringValue.UTF8String); ck([settings() containsString:@"mem_limit_mib=768\n"], "本体メモリーのつまみ"); a.memSlider.integerValue = a.memSteps.count - 1; [a memSliderMoved:a.memSlider]; printf("%s\n", a.memSliderLabel.stringValue.UTF8String); ck([settings() containsString:@"mem_limit_mib=0\n"], "おまかせに戻せる");
    [d setObject:@"off" forKey:@"diskLimit"]; state(@"idle", 34 * G, @"/System/Volumes/Data"); ck(![bar() containsString:@"擬似"], "使わない設定なら出さない"); [d setObject:@"max" forKey:@"diskLimit"]; ck([bar() hasSuffix:@"擬似VRAM 0 / 34 G"], "最大の設定");
    [d setObject:@"en" forKey:@"uiLanguage"]; [a buildMenu]; [a menuWillOpen:a.item.menu]; [a refresh]; printf("--- 英語（上の段）\n"); for (NSMenuItem* i in a.item.menu.itemArray) if (!i.hidden && !i.separatorItem && !i.view) printf("%s\n", i.title.UTF8String); printf("%s\n", a.diskSliderLabel.stringValue.UTF8String);
    printf("--- 英語（設定）\n"); dump([a.item.menu itemWithTitle:@"Settings"].submenu, 1);
    // v6.16: 「不要なファイルの自動削除」
    {
        [d setObject:@"ja" forKey:@"uiLanguage"]; [d removeObjectForKey:@"cleanDays"]; [a buildMenu]; NSString *cn = sub(@"clean_now"), *ct = sub(@"clean.txt"); for (NSString* p in @[cn, ct]) [NSFileManager.defaultManager removeItemAtPath:p error:nil];
        auto on = [&] { NSInteger t = -9; int k = 0; for (NSMenuItem* i in a.cleanItems) if (i.state == NSControlStateValueOn) { t = i.tag; k++; } return k == 1 ? t : -9; };
        [a writeSettings]; [a refresh]; ck(on() == -1 && a.cleanItems.count == 5 && a.cleanItems[0].state == NSControlStateValueOn && [settings() containsString:@"clean_days=auto\n"], "不要なファイル：標準は自動"); ck([a.cleanLine.title containsString:@"まだ"] && a.cleanLeft.hidden, "まだ行っていないと表示");
        for (NSMenuItem* i in a.cleanItems) { [a setClean:i]; ck(on() == i.tag && [settings() containsString:i.tag < 0 ? @"clean_days=auto\n" : [NSString stringWithFormat:@"clean_days=%ld\n", (long)i.tag]], i.title.UTF8String); }
        [a cleanNow]; ck(![NSFileManager.defaultManager fileExistsAtPath:cn] && !a.cleanNowItem.enabled, "常駐が止まっていれば、今すぐ削除は選べない");
        NSTask* t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/bin/sleep"]; t.arguments = @[@"30"]; [t launchAndReturnError:nil]; a.service = t;
        state(@"idle", 34 * G, @"/System/Volumes/Data"); [a refresh]; ck(a.cleanNowItem.enabled, "動いていれば選べる"); [a cleanNow]; ck([NSFileManager.defaultManager fileExistsAtPath:cn] && !a.cleanNowItem.enabled && [a.cleanNowItem.title containsString:@"削除しています"], "頼むと、待つ表示になる");
        state(@"running\njob=J1", 34 * G, @"/System/Volumes/Data"); [a refresh]; ck([a.cleanNowItem.title containsString:@"計算が終わったあと"], "計算中は、終わったあとと表示"); [NSFileManager.defaultManager removeItemAtPath:cn error:nil];
        auto done = [&](long f, uint64_t b, NSString* more) { [[NSString stringWithFormat:@"time=%ld\nfiles=%ld\nbytes=%llu\nkept=3\nkept_bytes=%llu\n%@", time(nullptr), f, b, 45ull << 20, more] writeToFile:ct atomically:NO encoding:NSUTF8StringEncoding error:nil]; [a refresh]; printf("%s\n%s\n", a.cleanLine.title.UTF8String, a.cleanLeft.title.UTF8String); };
        [a setClean:a.cleanItems[1]]; done(100, 3 * G, [NSString stringWithFormat:@"last_time=%ld\nlast_bytes=%llu\n", time(nullptr), 3 * G]); ck([a.cleanLine.title containsString:@"3 G を削除"] && [a.cleanLeft.title containsString:@"45 M"] && !a.cleanLeft.hidden, "消した量と残った量"); done(0, 0, @""); ck([a.cleanLine.title containsString:@"ありませんでした"], "消す物がなかったとき");
        done(0, 0, [NSString stringWithFormat:@"last_time=%ld\nlast_bytes=%llu\n", time(nullptr) - 86400, 2 * G]); ck([a.cleanLine.title containsString:@"2 G を削除"], "次の確認で何も消えなくても、最後の削除を見せる");
        NSString* lim = @"limit=623902720\ndisk_free=52676055040\n"; done(0, 0, lim); ck(![a.cleanLeft.title containsString:@"上限"], "日数で選んだときは、上限を見せない"); [a setClean:a.cleanItems[0]];
        done(0, 0, lim); ck([a.cleanLeft.title containsString:@"45 M ／ 上限 595 M"], "自動のときは、たまっている量と上限"); done(0, 0, @"limit=0\ndisk_free=9000000000\n"); ck([a.cleanLeft.title containsString:@"空きが少ない"], "空きが少ないとき");
        [t terminate]; a.service = nil; [d removeObjectForKey:@"cleanDays"]; [NSFileManager.defaultManager removeItemAtPath:ct error:nil]; state(@"idle", 34 * G, @"/System/Volumes/Data"); spin(1);
    }
    // v6.12: 「実行中の計算を停止」
    [d setObject:@"ja" forKey:@"uiLanguage"]; [a buildMenu];
    a.service = [NSTask new]; a.service.launchPath = @"/bin/sleep"; a.service.arguments = @[@"30"]; [a.service launch]; NSString* sj = sub(@"stop_job"); [NSFileManager.defaultManager removeItemAtPath:sj error:nil];
    state(@"idle", 34 * G, @"/System/Volumes/Data"); [a refresh]; ck(!a.stopItem.enabled, "計算がないときは止めるを選べない"); [a stopJob]; ck(![NSFileManager.defaultManager fileExistsAtPath:sj], "計算がないときは何も書かない");
    state(@"running\njob=J1", 34 * G, @"/System/Volumes/Data"); [a refresh]; ck(a.stopItem.enabled && [a.stopItem.title containsString:@"実行中の計算を停止"], "計算中は選べる"); ck([a.serviceLine.title containsString:@"約 2 秒"], "設定がすぐ効くと書いてある");
    [a stopJob]; ck([[NSString stringWithContentsOfFile:sj encoding:NSUTF8StringEncoding error:nil] isEqualToString:@"J1"], "計算の名前を渡す"); ck(!a.stopItem.enabled && [a.stopItem.title containsString:@"停止しています"], "押したあとは待つ表示");
    [NSFileManager.defaultManager removeItemAtPath:sj error:nil]; [a.service terminate];
    NSString* od = [sub(@"outbox") stringByAppendingPathComponent:@"29991231_000000_t"]; [NSFileManager.defaultManager createDirectoryAtPath:od withIntermediateDirectories:YES attributes:nil error:nil];
    for (NSArray* p in @[@[@"run ended with over the time limit", @"時間の上限"], @[@"run ended with over the memory budget", @"メモリーの割り当て"], @[@"run ended with over the pseudo VRAM limit", @"擬似VRAM の量"], @[@"run ended with stopped from the menu", @"メニューから"]]) {
        [[NSString stringWithFormat:@"device=cpu\nverdict=%@\n", p[0]] writeToFile:[od stringByAppendingPathComponent:@"result.txt"] atomically:NO encoding:NSUTF8StringEncoding error:nil]; [a refresh]; printf("%s\n", a.lastLine.title.UTF8String); ck([a.lastLine.title containsString:p[1]], "止めたわけを見せる"); }
    [NSUserDefaults.standardUserDefaults removePersistentDomainForName:@"menu_test"]; printf("menu bad=%d\n", bad); return bad != 0; } }
