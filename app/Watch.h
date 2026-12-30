// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.26: most people
// put the app in the Trash and expect that to be all. A copy of this program (gohankuuda_tidy) stays next to the results, and launchd starts it at
// login and whenever something happens at the app's place. When the app has been gone for 20 seconds, it asks once whether to clean up the rest too.
//   it does not ask   the app is back (another version was put in), it was moved elsewhere, its disk is not connected, another copy runs, or the app
//                     has uninstalled itself (Remove.h takes the login item of this program along)
//   "Clean Up"        Remove.h: one folder in the Trash; the results and the settings only when the box is checked
//   "Keep"            nothing is moved, and it does not ask again until the app has been opened again
#pragma once
#include <libproc.h>
namespace watch {
static NSString* const kName = @"gohankuuda_tidy";
static NSString* label() { return [gBundleId stringByAppendingString:@".tidy"]; }
static NSString* agent() { return takeoff::library([NSString stringWithFormat:@"LaunchAgents/%@.plist", label()]); }
static dispatch_queue_t line() { static dispatch_queue_t q; static dispatch_once_t once; dispatch_once(&once, ^{ q = dispatch_queue_create("gohankuuda.tidy", nullptr); }); return q; }
static int ctl(NSArray<NSString*>* a) {
    NSTask* t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/bin/launchctl"]; t.arguments = a; t.standardInput = t.standardOutput = t.standardError = [NSFileHandle fileHandleWithNullDevice];
    dispatch_semaphore_t end = dispatch_semaphore_create(0); t.terminationHandler = ^(NSTask*) { dispatch_semaphore_signal(end); };   // not waitUntilExit: that runs the app's timers in the middle of an uninstall, and they ask where the folder is
    if (![t launchAndReturnError:nil] || dispatch_semaphore_wait(end, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) != 0) return -1; return t.terminationStatus;
}
static NSString* domain() { return [NSString stringWithFormat:@"gui/%u", getuid()]; }
static NSString* job() { return [NSString stringWithFormat:@"%@/%@", domain(), label()]; }
static BOOL isApp(NSString* p, NSString* ident) { return p.length && [infoOf(p)[@"CFBundleIdentifier"] isEqual:ident]; }
/// Another home (a test) is not known to launchd, so nothing is set up for it unless it asks.
static NSDictionary* otherHome() { const char *h = getenv("CFFIXED_USER_HOME"), *t = getenv("GOHANKUUDA_TIDY"); return !h ? @{} : t ? @{@"CFFIXED_USER_HOME": @(h), @"HOME": @(h), @"GOHANKUUDA_TIDY": @(t)} : nil; }
/// At each start of the app: the program, the note about the app's place, and the login item. Nothing is written again when it is right.
static void place() {
    NSFileManager* fm = [NSFileManager defaultManager]; NSString *me = [NSBundle mainBundle].bundlePath, *to = sub(kName); NSDictionary* env = otherHome(); if (!gKit || !env || !gBundleId.length || translocated(me)) return;
    auto copy = [&](NSString* from, NSString* n, int mode) {
        if ([fm contentsEqualAtPath:from andPath:sub(n)]) return YES; NSString* x = sub([@".new_" stringByAppendingString:n]); [fm removeItemAtPath:x error:nil];
        if (![fm copyItemAtPath:from toPath:x error:nil]) return NO; withoutQuarantine(x); chmod(x.fileSystemRepresentation, mode); return BOOL(rename(x.fileSystemRepresentation, sub(n).fileSystemRepresentation) == 0);
    };
    if (!copy([NSBundle mainBundle].executablePath, kName, 0700)) return; copy([[NSBundle mainBundle] pathForResource:@"GohanKuuda" ofType:@"icns"] ?: @"", @"tidy.icns", 0600);
    NSMutableDictionary* note = [@{@"app": me, @"ident": gBundleId} mutableCopy]; if (NSData* b = [[NSURL fileURLWithPath:me isDirectory:YES] bookmarkDataWithOptions:0 includingResourceValuesForKeys:nil relativeToURL:nil error:nil]) note[@"bookmark"] = b;   // finds the app after it was moved
    if (![note writeToFile:sub(@"tidy.plist") atomically:YES]) return;
    NSMutableDictionary* want = [@{@"Label": label(), @"ProgramArguments": @[to], @"RunAtLoad": @YES, @"WatchPaths": @[me], @"LimitLoadToSessionType": @"Aqua", @"ProcessType": @"Interactive"} mutableCopy]; if (env.count) want[@"EnvironmentVariables"] = env;
    const BOOL same = [[NSDictionary dictionaryWithContentsOfFile:agent()] isEqual:want]; if (same && ctl(@[@"print", job()]) == 0) return;
    if (!same) { [fm createDirectoryAtPath:agent().stringByDeletingLastPathComponent withIntermediateDirectories:YES attributes:nil error:nil]; if (![want writeToFile:agent() atomically:YES]) return; chmod(agent().fileSystemRepresentation, 0644); ctl(@[@"bootout", job()]); }
    for (int i = 0; i < 20 && ctl(@[@"bootstrap", domain(), agent()]) != 0 && ctl(@[@"print", job()]) != 0; ++i) usleep(250000);   // the old one may still be ending
}
static void start() { dispatch_async(line(), ^{ @autoreleasepool { place(); } }); }
/// launchd forgets the login item at once, not only after the next login. In gohankuuda_tidy this ends the program itself.
static void off() { ctl(@[@"bootout", job()]); }
/// Ends the app when it still runs out of the Trash, and a service that has lost its app. YES when nothing works in the folder any more.
static BOOL end() {
    std::vector<pid_t> apps; for (NSRunningApplication* r in [NSRunningApplication runningApplicationsWithBundleIdentifier:gBundleId]) if (r.processIdentifier > 1 && r.processIdentifier != getpid()) { apps.push_back(r.processIdentifier); kill(r.processIdentifier, SIGTERM); }   // the app takes this as its quit button
    auto open = [&] { for (pid_t p : apps) if (kill(p, 0) == 0) return true; return false; };   // the service ends first, the app a moment later
    for (int i = 0; i < 100 && takeoff::inUse(); ++i) usleep(200000); for (int i = 0; i < 50 && open(); ++i) usleep(100000); if (!takeoff::inUse()) return YES;
    const pid_t p = atoi(readKV(sub(@"status.txt"))["pid"].c_str()); char at[PROC_PIDPATHINFO_MAXSIZE] = "";
    if (p > 1 && proc_pidpath(p, at, sizeof at) > 0 && [@(at).lastPathComponent isEqualToString:@"gohankuuda_resident"] && [[@(at) stringByDeletingLastPathComponent].stringByResolvingSymlinksInPath isEqualToString:gRoot.stringByResolvingSymlinksInPath]) kill(p, SIGTERM);
    for (int i = 0; i < 100 && takeoff::inUse(); ++i) usleep(200000); return !takeoff::inUse();
}
/// The app `app` is not at its place. Is that something to ask about?
static BOOL left(NSString* app, NSData* mark, BOOL* trashed) {
    if ([app hasPrefix:@"/Volumes/"] && app.pathComponents.count > 3 && !takeoff::realDir([NSString pathWithComponents:[app.pathComponents subarrayWithRange:NSMakeRange(0, 3)]])) return NO;   // the disk is not connected
    for (NSString* d in @[@"/Applications", [NSHomeDirectory() stringByAppendingPathComponent:@"Applications"]]) if (isApp([d stringByAppendingPathComponent:app.lastPathComponent], gBundleId)) return NO;
    NSString* now = mark ? [NSURL URLByResolvingBookmarkData:mark options:NSURLBookmarkResolutionWithoutUI | NSURLBookmarkResolutionWithoutMounting relativeToURL:nil bookmarkDataIsStale:nil error:nil].path : nil;
    *trashed = now && inTrash(now); if (now && !*trashed && isApp(now, gBundleId)) return NO;   // moved: it sets itself up again when it is opened there
    for (NSRunningApplication* r in [NSRunningApplication runningApplicationsWithBundleIdentifier:gBundleId]) if (NSString* p = r.bundleURL.path) if (![p isEqualToString:app] && !inTrash(p)) return NO;   // another copy is at work
    return YES;
}
/// The whole run of gohankuuda_tidy
static int run(NSString* exe) {
    gRoot = exe.stringByDeletingLastPathComponent; NSDictionary* note = [NSDictionary dictionaryWithContentsOfFile:sub(@"tidy.plist")]; NSString *app = note[@"app"], *ident = note[@"ident"]; NSData* mark = note[@"bookmark"];
    if (![app isKindOfClass:NSString.class] || ![ident isKindOfClass:NSString.class] || !app.length || !ident.length || ![gRoot.stringByResolvingSymlinksInPath isEqualToString:kitHome().stringByResolvingSymlinksInPath]) return 0;
    if (![mark isKindOfClass:NSData.class]) mark = nil; gBundleId = ident; if (isApp(app, ident)) return 0;
    const char* t = getenv("GOHANKUUDA_TIDY"); const int wait = t && atoi(t) > 0 ? atoi(t) : 20;   // seconds; a test may be quicker
    for (int i = 0; i < wait * 4; ++i) { usleep(250000); if (isApp(app, ident)) return 0; }   // another version may be on its way
    BOOL trashed = NO; if (!takeoff::there(agent()) || !left(app, mark, &trashed)) return 0;
    NSApplication* a = [NSApplication sharedApplication]; a.activationPolicy = NSApplicationActivationPolicyAccessory; [[NSUserDefaults standardUserDefaults] addSuiteNamed:ident];   // the chosen language
    if (NSImage* i = [[NSImage alloc] initWithContentsOfFile:sub(@"tidy.icns")]) a.applicationIconImage = i;
    [a finishLaunching]; [[App new] tidyAfter:app trashed:trashed]; return 0;
}
} // namespace watch
