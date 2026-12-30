// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.20: the app as one package. Contents/Resources/kit holds everything that used to lie next to the app: the service, the memory probe and the
// engine. At the start they are copied to ~/Library/Application Support/GohanKuuda/app, where the inbox and the results are too, because the engine
// writes while it builds and an app must not change itself. They are copied again only when the package holds other files (KIT.txt).
#pragma once
#include <sys/xattr.h>
static NSString* kitIn(NSString* resources) { NSString* k = [resources stringByAppendingPathComponent:@"kit"]; return [[NSFileManager defaultManager] fileExistsAtPath:[k stringByAppendingPathComponent:@"KIT.txt"]] ? k : nil; }
static NSString* kitHome() { return [NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES).firstObject stringByAppendingPathComponent:@"GohanKuuda/app"]; }
static NSArray<NSString*>* kitParts() { return @[@"gohankuuda_resident", @"gohankuuda_memprobe", @"gohankuuda_gpucheck", @"BUILD_RECORD.txt", @"engine"]; }
/// v6.22: macOS marks every file of a downloaded app, and a copy keeps the mark. Once the person has allowed the app and it runs, its own parts must run
/// too, so the copies it makes of itself do not carry the mark. Only for files this app has just written.
static void withoutQuarantine(NSString* p) {
    removexattr(p.fileSystemRepresentation, "com.apple.quarantine", XATTR_NOFOLLOW); BOOL dir = NO; if (![[NSFileManager defaultManager] fileExistsAtPath:p isDirectory:&dir] || !dir) return;
    for (NSString* n in [[NSFileManager defaultManager] enumeratorAtPath:p]) removexattr([p stringByAppendingPathComponent:n].fileSystemRepresentation, "com.apple.quarantine", XATTR_NOFOLLOW);
}
/// v6.21: the built-in .cu files come with their programs, so they run at once, and on a Mac without Xcode too. A program is put back when the service
/// has thrown it out as one of the least used. One that is there is left alone.
static void placePrograms(NSString* kit, NSString* root) {
    NSFileManager* fm = [NSFileManager defaultManager]; NSString *from = [kit stringByAppendingPathComponent:@"programs"], *to = [root stringByAppendingPathComponent:@"programs"];
    NSArray<NSString*>* all = [fm contentsOfDirectoryAtPath:from error:nil]; if (!all.count) return;
    [fm createDirectoryAtPath:to withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions: @0700} error:nil];
    for (NSString* n in all) {
        if (![n hasSuffix:@".sum"]) continue; NSString* p = n.stringByDeletingPathExtension;   // the program first, then its sum, which makes it count
        if ([fm fileExistsAtPath:[to stringByAppendingPathComponent:n]] && [fm fileExistsAtPath:[to stringByAppendingPathComponent:p]]) continue;
        for (NSString* f in @[p, n]) {
            NSString* d = [to stringByAppendingPathComponent:f]; [fm removeItemAtPath:d error:nil];
            if (![fm copyItemAtPath:[from stringByAppendingPathComponent:f] toPath:d error:nil]) break;
            withoutQuarantine(d);
            [fm setAttributes:@{NSFilePosixPermissions: @0600, NSFileModificationDate: [NSDate date]} ofItemAtPath:d error:nil];
        }
    }
}
/// nil when everything is in place, else what went wrong. A part that is in use is moved aside first, so a failure leaves the old one.
static NSString* prepareKit(NSString* kit, NSString* root) {
    NSFileManager* fm = [NSFileManager defaultManager]; NSError* e = nil; auto in = [&](NSString* n) { return [root stringByAppendingPathComponent:n]; };
    if (![fm createDirectoryAtPath:root withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions: @0700} error:&e]) return e.localizedDescription;
    NSData* want = [NSData dataWithContentsOfFile:[kit stringByAppendingPathComponent:@"KIT.txt"]]; BOOL whole = want.length && [want isEqualToData:[NSData dataWithContentsOfFile:in(@"KIT.txt")] ?: [NSData data]];
    for (NSString* n in [kitParts() arrayByAddingObject:@"engine/build/s2cc"]) whole = whole && [fm fileExistsAtPath:in(n)];
    if (whole) { placePrograms(kit, root); return nil; }
    [fm removeItemAtPath:in(@"KIT.txt") error:nil];   // from here on the copy counts as unfinished
    for (NSString* n in kitParts()) {
        NSString *fresh = in([@".new_" stringByAppendingString:n]), *old = in([@".old_" stringByAppendingString:n]); [fm removeItemAtPath:fresh error:nil]; [fm removeItemAtPath:old error:nil];
        if (![fm copyItemAtPath:[kit stringByAppendingPathComponent:n] toPath:fresh error:&e]) { [fm removeItemAtPath:fresh error:nil]; return e.localizedDescription; }
        withoutQuarantine(fresh);
        const BOOL had = [fm fileExistsAtPath:in(n)]; if (had && ![fm moveItemAtPath:in(n) toPath:old error:&e]) return e.localizedDescription;
        if (![fm moveItemAtPath:fresh toPath:in(n) error:&e]) { if (had) [fm moveItemAtPath:old toPath:in(n) error:nil]; return e.localizedDescription; }
        [fm removeItemAtPath:old error:nil];
    }
    placePrograms(kit, root); return [want writeToFile:in(@"KIT.txt") options:NSDataWritingAtomic error:&e] ? nil : e.localizedDescription;
}
