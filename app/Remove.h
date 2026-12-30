// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.25: GohanKuuda takes itself off this Mac.
// An app in the Trash leaves its engine, its login item and its caches behind. This collects them, with the app, in one folder that goes to the Trash,
// so nothing is deleted here and everything can be put back until the Trash is emptied. A list in the folder says where each thing was.
//   always   the app (this one, and the one in the Applications folder), the service and the engine, the built programs, the login item, the caches
//   chosen   the results, the settings, the added .cu files and everything else in ~/Library/Application Support/GohanKuuda
//   never    copies in other places (they are named at the end), files in our folder that GohanKuuda did not make, and disk folders that are not empty
// Order: the owner of the app is settled first (the only step that may need an administrator), then the service must have ended, then the app moves, then
// the rest. So a refused password, a service that does not end, or an app that cannot be moved leaves everything as it was.
#pragma once
#include <pwd.h>
#include <sys/file.h>
namespace takeoff {
static NSFileManager* fm() { return [NSFileManager defaultManager]; }
static BOOL there(NSString* p) { struct stat s; return p.length && lstat(p.fileSystemRepresentation, &s) == 0; }   // a broken link too
static BOOL realDir(NSString* p) { struct stat s; return p.length && lstat(p.fileSystemRepresentation, &s) == 0 && S_ISDIR(s.st_mode); }
static NSString* library(NSString* n) { return [[NSHomeDirectory() stringByAppendingPathComponent:@"Library"] stringByAppendingPathComponent:n]; }
/// The parts next to the results, by name. A file that is not in this list was not made by GohanKuuda, or is the person's, and stays.
static NSArray<NSString*>* parts() {
    return @[@"gohankuuda_resident", @"gohankuuda_memprobe", @"gohankuuda_gpucheck", @"BUILD_RECORD.txt", @"KIT.txt", @"engine", @"programs", @"work", @"status.txt", @"status.txt.tmp", @".settings.txt.tmp",
             @"service.log", @"memprobe.txt", @"gpu_check.txt", @"gpu_check.log", @"gpu_check.status", @"clean.txt", @"clean.txt.tmp", @"clean_now", @"stop_job", @".stop_job.tmp",
             @"webgl.status.json", @"webgl_server.log", @"browser_chrome_profile", @"browser_firefox_profile", @"browser_firefox_swr_profile", @"handover.log", @".lock",
             @"gohankuuda_tidy", @"tidy.plist", @"tidy.icns"];   // v6.26: Watch.h
}
/// The apps that go: this one, and one in an Applications folder. Not a link, not another app of that name, and not a place that only macOS made.
static NSArray<NSString*>* apps() {
    NSString *me = [NSBundle mainBundle].bundlePath, *name = nameOf(infoOf(me)), *ident = infoOf(me)[@"CFBundleIdentifier"]; NSMutableArray* m = [NSMutableArray new];
    for (NSString* p in @[[applicationsFolder() stringByAppendingPathComponent:name], [[NSHomeDirectory() stringByAppendingPathComponent:@"Applications"] stringByAppendingPathComponent:name], me])
        if (ident && !translocated(p) && realDir(p) && [infoOf(p)[@"CFBundleIdentifier"] isEqual:ident] && ![m containsObject:p]) [m addObject:p];
    return m;
}
/// Copies in other places, which stay (not the ones in a trash).
static NSArray<NSString*>* copies() {
    NSMutableArray* m = [NSMutableArray new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSArray* all = CFBridgingRelease(LSCopyApplicationURLsForBundleIdentifier((__bridge CFStringRef)(gBundleId ?: @"?"), nil));
#pragma clang diagnostic pop
    for (NSURL* u in all) if (there(u.path) && !inTrash(u.path) && !translocated(u.path)) [m addObject:u.path];
    return m;
}
static NSUInteger results() { NSUInteger n = 0; for (NSString* x in [fm() contentsOfDirectoryAtPath:sub(@"outbox") error:nil]) n += ![x hasPrefix:@"."]; return n; }
/// A service, or a program that it started, still works in this folder: it holds .lock as long as it runs.
static BOOL inUse() {
    const int fd = open(sub(@".lock").fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_CLOEXEC); if (fd < 0) return NO;
    const BOOL busy = flock(fd, LOCK_EX | LOCK_NB) != 0; close(fd); return busy;
}
/// The settings go. macOS writes an empty file for them 5 to 9 seconds later. seconds: how long to wait here and remove it (only when it is empty).
static void forgetSettings(int seconds) {
    [[NSUserDefaults standardUserDefaults] removePersistentDomainForName:gBundleId]; CFPreferencesAppSynchronize((__bridge CFStringRef)gBundleId);
    struct passwd* w = getpwuid(getuid()); if (!w || !w->pw_dir) return; NSString* f = [@(w->pw_dir) stringByAppendingFormat:@"/Library/Preferences/%@.plist", gBundleId];
    for (int i = 0; i < seconds * 4; ++i) { [NSThread sleepForTimeInterval:0.25]; NSDictionary* d = [NSDictionary dictionaryWithContentsOfFile:f]; if (d && !d.count) unlink(f.fileSystemRepresentation); }
}
struct Result { NSString* error = nil; NSString* where = nil; NSMutableArray<NSString*> *list = [NSMutableArray new], *failed = [NSMutableArray new]; };   // error: nothing was changed; where: not in the Trash but here
/// The service has ended before this is called. all: the results and the settings too.
static Result collect(BOOL all) {
    Result r; NSString *base = gRoot.stringByDeletingLastPathComponent, *ident = gBundleId; NSArray<NSString*>* mine = apps(); NSMutableArray<NSArray<NSString*>*>* moved = [NSMutableArray new]; NSError* e = nil;
    NSDateFormatter* f = [NSDateFormatter new]; f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; f.dateFormat = @"yyyy-MM-dd HH.mm.ss";
    NSString *name = [NSString stringWithFormat:T(@"取り除いた GohanKuuda %@"), [f stringFromDate:[NSDate date]]], *stage = [base.stringByDeletingLastPathComponent stringByAppendingPathComponent:name];
    if (![fm() createDirectoryAtPath:stage withIntermediateDirectories:NO attributes:@{NSFilePosixPermissions: @0700} error:&e]) { r.error = e.localizedDescription; return r; }
    auto take = [&](NSString* from, NSString* in) {   // in: a folder of the stage, or @""
        if (!there(from)) return YES; NSString *d = [stage stringByAppendingPathComponent:in], *to = [d stringByAppendingPathComponent:from.lastPathComponent]; NSError* x = nil;
        for (int i = 2; there(to); ++i) to = [d stringByAppendingFormat:@"/%d %@", i, from.lastPathComponent];
        [fm() createDirectoryAtPath:d withIntermediateDirectories:YES attributes:nil error:nil];
        if ([fm() moveItemAtPath:from toPath:to error:&x]) { [r.list addObject:from]; [moved addObject:@[from, to]]; return YES; }
        [r.failed addObject:[NSString stringWithFormat:@"%@（%@）", from, x.localizedDescription]]; return NO;
    };
    for (NSString* p in mine) if (!take(p, @"")) {   // an app that cannot go: put back what has moved, and stop
        NSString* why = r.failed.firstObject; BOOL back = YES; for (NSArray<NSString*>* q in moved) back &= [fm() moveItemAtPath:q[1] toPath:q[0] error:nil];
        if (back) rmdir(stage.fileSystemRepresentation); r.error = why; return r;
    }
    // the login item, when it opens one of these apps or one that is no longer there
    if (NSDictionary* d = [NSDictionary dictionaryWithContentsOfFile:agentPath()]) {
        NSArray* a = [d[@"ProgramArguments"] isKindOfClass:NSArray.class] ? d[@"ProgramArguments"] : @[]; NSString* opens = a.count > 1 && [a[1] isKindOfClass:NSString.class] ? a[1] : @"";
        if (!there(opens)) take(agentPath(), T(@"ログイン時の起動"));
    }
    take(library([NSString stringWithFormat:@"LaunchAgents/%@.tidy.plist", ident]), T(@"ログイン時の起動"));   // v6.26
    if (all) {
        NSUserDefaults* u = [NSUserDefaults standardUserDefaults]; NSDictionary* set = [u persistentDomainForName:ident];
        NSMutableSet* places = [NSMutableSet new]; if ([set[@"diskDir"] isKindOfClass:NSString.class]) [places addObject:set[@"diskDir"]];
        for (NSString* n in @[@"disk_selection", @"disk_selection.before"]) for (NSString* line in [[NSString stringWithContentsOfFile:[base stringByAppendingPathComponent:n] encoding:NSUTF8StringEncoding error:nil] componentsSeparatedByString:@"\n"])
            if ([line hasPrefix:@"mount=/Volumes/"]) [places addObject:[[line substringFromIndex:6] stringByAppendingPathComponent:@"gohankuuda_smoke_1107"]];
        for (NSString* p in places) if ([p.lastPathComponent isEqualToString:@"gohankuuda_smoke_1107"] && rmdir(p.fileSystemRepresentation) == 0) [r.list addObject:p];   // rmdir takes only an empty folder
        if (set.count && [[NSPropertyListSerialization dataWithPropertyList:set format:NSPropertyListXMLFormat_v1_0 options:0 error:nil] writeToFile:[stage stringByAppendingPathComponent:[ident stringByAppendingString:@".plist"]] atomically:YES]) {
            forgetSettings(0); [r.list addObject:library([NSString stringWithFormat:@"Preferences/%@.plist", ident])];
        }
        take(base, @""); take(library([@"WebKit/" stringByAppendingString:ident]), T(@"キャッシュ"));
    } else {
        NSString* in = T(@"常駐と計算用の部品"); for (NSString* n in parts()) take(sub(n), in);
        for (NSString* n in [fm() contentsOfDirectoryAtPath:gRoot error:nil]) if ([n hasPrefix:@".new_"] || [n hasPrefix:@".old_"] || [n hasPrefix:@"status.txt.old_"]) take(sub(n), in);
        for (NSString* n in @[@"gohankuuda_scratch", @"chrome_software", @"webgl_ext"]) take([base stringByAppendingPathComponent:n], T(@"キャッシュ"));   // the scratch place on this disk, and what the web part kept
        for (NSString* n in @[@"inbox", @"outbox"]) rmdir(sub(n).fileSystemRepresentation);   // only when empty
        CFPreferencesSetAppValue(CFSTR("moveAsked"), nullptr, (__bridge CFStringRef)ident); CFPreferencesAppSynchronize((__bridge CFStringRef)ident);   // a new installation asks again (v6.26: by name, gohankuuda_tidy comes here too)
    }
    char b[1024]; NSString* cache = T(@"キャッシュ"); if (confstr(_CS_DARWIN_USER_CACHE_DIR, b, sizeof b) > 1) take([@(b) stringByAppendingPathComponent:ident], cache);
    for (NSString* n in @[[@"Caches/" stringByAppendingString:ident], @"Caches/GohanKuuda", [@"HTTPStorages/" stringByAppendingString:ident], [NSString stringWithFormat:@"Saved Application State/%@.savedState", ident]]) take(library(n), [cache stringByAppendingPathComponent:n.stringByDeletingLastPathComponent]);
    NSMutableString* t = [NSMutableString stringWithFormat:@"%@\n\n", T(@"GohanKuuda が、次の場所から取り除いた物です。\nアプリを「アプリケーション」フォルダーに戻して開くと、部品は自動で作り直されます。\nほかの物は、同じ場所に戻すと元どおりになります。")];
    for (NSString* p in r.list) [t appendFormat:@"%@\n", p]; if (r.failed.count) [t appendFormat:@"\n%@\n%@\n", T(@"取り除けなかった物"), [r.failed componentsJoinedByString:@"\n"]];
    [t writeToFile:[stage stringByAppendingPathComponent:T(@"取り除いた物の一覧.txt")] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    if (!toTrash(stage)) { NSString* d = [[NSHomeDirectory() stringByAppendingPathComponent:@"Desktop"] stringByAppendingPathComponent:name]; r.where = [fm() moveItemAtPath:stage toPath:d error:nil] ? d : stage; }
    return r;
}
} // namespace takeoff
