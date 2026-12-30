// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.22: the app comes as a .zip that anybody can open.
// A downloaded app starts from where it was unpacked, and macOS runs it from a read-only place with a random name until it has been moved
// (/AppTranslocation/), so a login item or the next version could not find it again. So it offers, once for each version, to put itself into the
// Applications folder: /Applications, or the person's own one when this person may not write there. The unpacked file stays where it is.
#pragma once
#include <sys/xattr.h>
static BOOL inApplications(NSString* p) { return [p hasPrefix:@"/Applications/"] || [p hasPrefix:[NSHomeDirectory() stringByAppendingString:@"/Applications/"]]; }
static NSString* scriptText(NSString* s) { return [NSString stringWithFormat:@"\"%@\"", [[s stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"] stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""]]; }
static NSString* shellText(NSString* s) { return [NSString stringWithFormat:@"'%@'", [s stringByReplacingOccurrencesOfString:@"'" withString:@"'\\''"]]; }
static NSString* nameOf(NSDictionary* info) { return [info[@"CFBundleName"] ?: @"GohanKuuda" stringByAppendingPathExtension:@"app"]; }
/// Read from the disk, not from a cache
static NSDictionary* infoOf(NSString* app) { return [NSDictionary dictionaryWithContentsOfFile:[app stringByAppendingPathComponent:@"Contents/Info.plist"]]; }
static NSString* versionOf(NSDictionary* info) { return info[@"CFBundleShortVersionString"] ?: info[@"CFBundleVersion"] ?: @"?"; }
#ifndef MOVE_TEST   // the test uses folders of its own
static NSString* applicationsFolder() {
    if (access("/Applications", W_OK) == 0) return @"/Applications";
    NSString* own = [NSHomeDirectory() stringByAppendingPathComponent:@"Applications"]; [[NSFileManager defaultManager] createDirectoryAtPath:own withIntermediateDirectories:YES attributes:nil error:nil]; return own;
}
/// v6.24: an earlier version that belongs to somebody else (put in by an administrator, from a .pkg or another account) cannot go to the Trash as it is.
static BOOL needsAdmin(NSString* p) { struct stat s; return lstat(p.fileSystemRepresentation, &s) == 0 && s.st_uid != getuid(); }
static NSString* adminScript(NSString* command, NSString* prompt) { return [NSString stringWithFormat:@"do shell script %@ with prompt %@ with administrator privileges", scriptText(command), scriptText(prompt)]; }
static BOOL toTrash(NSString* p) { return [[NSFileManager defaultManager] trashItemAtURL:[NSURL fileURLWithPath:p] resultingItemURL:nil error:nil]; }
#endif
/// Makes this person the owner of the earlier version, so that it can go to the Trash like any other. Only this one step runs with an administrator's
/// rights. macOS asks for the password in a window of its own; this app never gets to see it. Files that have another name somewhere else are left out.
/// nil when done, else why not. `prompt`: what macOS writes above the password.
static NSString* takeOver(NSString* p, NSString* prompt) {
    NSString* c = [NSString stringWithFormat:@"/usr/bin/find -P %@ -xdev '(' -type d -o -links 1 ')' -exec /usr/sbin/chown -h %u:%u '{}' +", shellText(p), getuid(), getgid()]; NSDictionary* e = nil;
    if ([[[NSAppleScript alloc] initWithSource:adminScript(c, prompt)] executeAndReturnError:&e]) return nil;
    if ([e[NSAppleScriptErrorNumber] integerValue] == -128) return T(@"パスワードの入力が取り消されました。");
    return [NSString stringWithFormat:T(@"管理者の許可を受けられませんでした。（%@）"), e[NSAppleScriptErrorMessage] ?: e[NSAppleScriptErrorNumber] ?: @"?"];
}
/// Is `b` a whole copy of the app `a`? (Names and sizes; the Finder may still be writing.)
static BOOL sameApp(NSString* a, NSString* b) {
    if (![infoOf(a) isEqual:infoOf(b)]) return NO;
    for (NSString* n in [[NSFileManager defaultManager] enumeratorAtPath:a]) {
        struct stat x, y; if (lstat([a stringByAppendingPathComponent:n].fileSystemRepresentation, &x) || lstat([b stringByAppendingPathComponent:n].fileSystemRepresentation, &y)) return NO;
        if ((x.st_mode & S_IFMT) != (y.st_mode & S_IFMT) || (S_ISREG(x.st_mode) && x.st_size != y.st_size)) return NO;
    }
    return YES;
}
/// Puts a copy of the app `me` into the folder `dir`; returns its place, or nil and what went wrong. The copy is made under another name first, so a
/// failure leaves an earlier version as it was; the earlier version goes to the trash. An app of another kind or a newer version is not replaced.
static NSString* placeIn(NSString* me, NSString* dir, NSString** why) {
    NSFileManager* fm = [NSFileManager defaultManager]; NSError* e = nil; NSDictionary* mine = infoOf(me); NSString* name = nameOf(mine);
    NSString *to = [dir stringByAppendingPathComponent:name], *fresh = [dir stringByAppendingFormat:@"/.%@.new%d", name, getpid()]; const BOOL had = [fm attributesOfItemAtPath:to error:nil] != nil;
    if (had) {
        NSDictionary* old = infoOf(to);
        if (![old[@"CFBundleIdentifier"] isEqual:mine[@"CFBundleIdentifier"]]) { *why = T(@"同じ名前の別のアプリが入っています。"); return nil; }
        if ([old[@"CFBundleVersion"] integerValue] > [mine[@"CFBundleVersion"] integerValue]) { *why = T(@"もっと新しい版が入っています。"); return nil; }
    }
    if (![fm copyItemAtPath:me toPath:fresh error:&e]) { [fm removeItemAtPath:fresh error:nil]; *why = e.localizedDescription; return nil; }
    withoutQuarantine(fresh);
    if (had && needsAdmin(to)) if (NSString* no = takeOver(to, T(@"GohanKuuda の前の版を、新しい版に替えます。"))) { [fm removeItemAtPath:fresh error:nil]; *why = no; return nil; }   // v6.24
    if (had && !toTrash(to)) { [fm removeItemAtPath:fresh error:nil]; *why = T(@"前の版を置き換える権限がありません。"); return nil; }
    if (![fm moveItemAtPath:fresh toPath:to error:&e]) { [fm removeItemAtPath:fresh error:nil]; *why = e.localizedDescription; return nil; }
    return to;
}
/// Opens the app at `p` as soon as this process has ended (two copies at once would ask which one to use).
static BOOL openAfterMe(NSString* p) {
    NSTask* t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/bin/sh"]; t.arguments = @[@"-c", @"while kill -0 \"$1\" 2> /dev/null; do sleep 0.1; done; exec /usr/bin/open -n \"$0\"", p, [NSString stringWithFormat:@"%d", getpid()]];
    t.standardInput = t.standardOutput = t.standardError = [NSFileHandle fileHandleWithNullDevice]; return [t launchAndReturnError:nil];
}
