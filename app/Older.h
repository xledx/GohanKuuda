// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.23: macOS 10.13 to 10.15. What the app uses from newer systems, and what stands in for it on these.
#pragma once
#ifdef GK_PRETEND_OLD   // a test build: the branches for the older systems, on a new Mac
#define GK_SINCE(v) NO
#else
#define GK_SINCE(v) @available(macOS v, *)
#endif
namespace older {
/// The small pictures of the buttons: SF Symbols from macOS 11, drawn here before that
static NSImage* symbol(NSString* name, NSString* says) {
    if (GK_SINCE(11.0)) return [NSImage imageWithSystemSymbolName:name accessibilityDescription:says];
    const BOOL play = [name hasPrefix:@"play"], stop = [name hasPrefix:@"stop"];
    NSImage* i = [NSImage imageWithSize:NSMakeSize(13, 13) flipped:NO drawingHandler:^BOOL(NSRect) {
        NSBezierPath* p = [NSBezierPath bezierPath]; [NSColor.blackColor set];
        if (play) { [p moveToPoint:NSMakePoint(2.5, 1.5)]; [p lineToPoint:NSMakePoint(11.5, 6.5)]; [p lineToPoint:NSMakePoint(2.5, 11.5)]; [p closePath]; [p fill]; }
        else if (stop) NSRectFill(NSMakeRect(2, 2, 9, 9));
        else { p = [NSBezierPath bezierPathWithOvalInRect:NSMakeRect(1, 1, 11, 11)]; p.lineWidth = 1; [p stroke]; NSRectFill(NSMakeRect(3.5, 6, 6, 1)); }
        return YES;
    }];
    [i setTemplate:YES]; i.accessibilityDescription = says; return i;
}
static void large(NSButton* b) { if (GK_SINCE(11.0)) b.controlSize = NSControlSizeLarge; }
/// The start button is taller than a rounded button could be before macOS 11.
static void tall(NSButton* b) { if (GK_SINCE(11.0)) b.controlSize = NSControlSizeLarge; else b.bezelStyle = NSBezelStyleRegularSquare; }
static NSColor* accent() { if (GK_SINCE(10.14)) return NSColor.controlAccentColor; return NSColor.systemBlueColor; }
static NSFont* mono(CGFloat size) { if (GK_SINCE(10.15)) return [NSFont monospacedSystemFontOfSize:size weight:NSFontWeightRegular]; return [NSFont userFixedPitchFontOfSize:size]; }
static BOOL dark(NSAppearance* a) {
    if (GK_SINCE(10.14)) return [[a bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]] isEqualToString:NSAppearanceNameDarkAqua];
    return [a.name containsString:@"Dark"];
}
static NSScrollView* textBox() {
    if (GK_SINCE(10.14)) return [NSTextView scrollableTextView];
    NSScrollView* s = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, 400, 200)]; s.hasVerticalScroller = YES; const NSSize z = s.contentSize;
    NSTextView* t = [[NSTextView alloc] initWithFrame:NSMakeRect(0, 0, z.width, z.height)]; t.minSize = NSMakeSize(0, z.height); t.maxSize = NSMakeSize(CGFLOAT_MAX, CGFLOAT_MAX);
    t.verticallyResizable = YES; t.horizontallyResizable = NO; t.autoresizingMask = NSViewWidthSizable; t.textContainer.containerSize = NSMakeSize(z.width, CGFLOAT_MAX); t.textContainer.widthTracksTextView = YES;
    s.documentView = t; return s;
}
/// The last `most` bytes of an open file; `all` gets its length. nil when it cannot be read.
static NSData* tail(NSFileHandle* h, uint64_t most, unsigned long long& all) {
    all = 0;
    if (GK_SINCE(10.15)) return [h seekToEndReturningOffset:&all error:nil] && [h seekToOffset:all > most ? all - most : 0 error:nil] ? [h readDataUpToLength:most error:nil] : nil;
    @try { all = [h seekToEndOfFile]; [h seekToFileOffset:all > most ? all - most : 0]; return [h readDataOfLength:most]; } @catch (NSException*) { return nil; }
}
static void openWith(NSArray<NSURL*>* what, NSURL* app) {
    NSWorkspace* w = NSWorkspace.sharedWorkspace;
    if (GK_SINCE(10.15)) { [w openURLs:what withApplicationAtURL:app configuration:[NSWorkspaceOpenConfiguration configuration] completionHandler:nil]; return; }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [w openURLs:what withApplicationAtURL:app options:NSWorkspaceLaunchDefault configuration:@{} error:nil];
#pragma clang diagnostic pop
}
static NSURL* textEdit() { NSString* n = @"/System/Applications/TextEdit.app"; return [NSURL fileURLWithPath:[NSFileManager.defaultManager fileExistsAtPath:n] ? n : @"/Applications/TextEdit.app"]; }   // it moved in macOS 10.15
}
