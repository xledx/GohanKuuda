// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.19: the window "Run with a button". The .cu files inside the app, and the ones that the person has added, each have a button: one press
// puts a copy into the inbox, and the output and the picture of the result are shown in the same window. Included by GohanKuudaMenu.mm.
// A file is a program, so adding one asks once (name, place, warning). Its copy is kept in <root>/buttons with its SHA-256 in list.txt;
// a copy that has changed since then is not run.
// v6.20: the first button is "GohanKuuda is running". It is already pressed when the window opens: sample_stars.cu runs, its frames and the measured
// speed are shown, and the speeds of the GPU and the CPU stay for comparison. It ends by itself after 30 seconds, when the button is pressed again,
// and when the window closes.
#pragma once
#include "LiveView.h"
@protocol GKButtonsHost
- (BOOL)accept:(NSArray<NSURL*>*)urls device:(NSString*)device;
- (void)placeAlert:(NSString*)title text:(NSString*)text;
- (NSModalResponse)answer:(NSAlert*)a;
- (void)openPath:(NSString*)p;
- (void)stopJob;
- (void)refresh;
- (void)windowGone:(NSWindow*)w;
- (void)showPapers;
@end
struct RunButton { NSString *stem, *title, *path, *sum, *done; bool live = false; };   // sum: nil for a file inside the app
static NSString* sameForm(NSString* s) { return s.precomposedStringWithCanonicalMapping; }   // the Finder and the disk may spell one name in two ways
static NSString* tailOf(NSString* path, uint64_t most) {
    NSFileHandle* h = [NSFileHandle fileHandleForReadingAtPath:path]; if (!h) return nil;
    unsigned long long n = 0; NSData* d = older::tail(h, most, n); if (!d) return nil;
    for (NSUInteger k = 0; k < 4 && k <= d.length; ++k) if (NSString* s = [[NSString alloc] initWithData:[d subdataWithRange:NSMakeRange(k, d.length - k)] encoding:NSUTF8StringEncoding]) return n > most ? [@"…" stringByAppendingString:s] : s;
    return [[NSString alloc] initWithData:d encoding:NSISOLatin1StringEncoding];
}
// The service's verdict in the person's language (the same words as the menu's line for the last result)
static NSString* reasonText(const std::string& v) {
    auto has = [&](const char* t) { return v.find(t) != std::string::npos; }; const std::string ended = "run ended with exit ";
    return has("over the time limit") ? T(@"時間の上限に達したため停止しました") : has("over the memory budget") ? T(@"メモリーの割り当て量を超えたため停止しました") : has("over the pseudo VRAM limit") ? T(@"擬似VRAM の量を超えたため停止しました")
         : has("stopped from the menu") ? T(@"メニューから停止しました") : has("build failed") ? T(@"プログラムへの変換に失敗しました。下の文に理由があります") : has("insufficient memory") ? T(@"メモリーの空きが足りないため、実行していません")
         : has("insufficient disk room") ? T(@"ディスクの空きが足りないため、実行していません") : has("interrupted") || has("stopped before run") || v == "run ended with stopped" ? T(@"常駐プログラムが終了したため、途中で止まりました")
         : v.compare(0, ended.size(), ended) == 0 ? [NSString stringWithFormat:T(@"プログラムが、終了の番号 %@ で終わりました"), ns(v.substr(ended.size()))] : ns(v);
}
// v6.21: did building fail because this Mac has no Xcode, or only the small command line tools, which have no Metal compiler?
static BOOL lacksXcode(NSString* log) {
    for (NSString* t in @[@"cannot run the C++ compiler", @"xcrun: error", @"xcode-select: ", @"unable to find utility"]) if ([log containsString:t]) return YES;
    return NO;
}
// The first picture that the program wrote into its folder, not larger than the window needs
static NSImage* pictureIn(NSString* dir) {
    NSFileManager* fm = [NSFileManager defaultManager];
    for (NSString* n in [[fm contentsOfDirectoryAtPath:dir error:nil] sortedArrayUsingSelector:@selector(compare:)]) {
        if (![@[@"bmp", @"png", @"jpg", @"jpeg", @"tif", @"tiff"] containsObject:n.pathExtension.lowercaseString]) continue;
        NSString* p = [dir stringByAppendingPathComponent:n]; NSDictionary* a = [fm attributesOfItemAtPath:p error:nil]; if (![a.fileType isEqualToString:NSFileTypeRegular] || a.fileSize > 256u << 20) continue;
        CGImageSourceRef s = CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:p], nullptr); if (!s) continue;
        NSDictionary* z = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(s, 0, nullptr)); const double w = [z[(id)kCGImagePropertyPixelWidth] doubleValue], h = [z[(id)kCGImagePropertyPixelHeight] doubleValue];
        CGImageRef i = w > 0 && h > 0 && w * h <= 2e8 ? CGImageSourceCreateThumbnailAtIndex(s, 0, (__bridge CFDictionaryRef)@{(id)kCGImageSourceCreateThumbnailFromImageAlways: @YES, (id)kCGImageSourceThumbnailMaxPixelSize: @1600}) : nullptr;
        CFRelease(s); if (!i) continue;
        NSImage* r = [[NSImage alloc] initWithCGImage:i size:NSZeroSize]; CGImageRelease(i); return r;
    }
    return nil;
}
@interface GKButtons : NSObject <NSWindowDelegate>
@property (weak) NSObject<GKButtonsHost>* host; @property (copy) NSString* builtinAt;   // the folder with the files inside the app
@property (strong) NSWindow* window; @property (strong) NSStackView* list; @property (strong) NSMutableArray<NSButton*>* runs; @property (strong) NSButton *stop, *folder, *addButton;
@property (strong) NSSegmentedControl* device; @property (strong) NSTextField* status; @property (strong) NSProgressIndicator* spin; @property (strong) NSImageView* image; @property (strong) NSTextView* text; @property (strong) NSScrollView* textBox;
@property (strong) GKFlow* flow;   // v6.26
@property (strong) NSButton *power, *atOpen, *papersButton; @property (strong) NSTextField* speed; @property (strong) GKMeter* meter; @property (strong) GKLive* live; @property (strong) NSTimer* clock;
@property (copy) NSString *waiting, *lastDir; @property (strong) NSSet<NSString*>* before; @property int idle; @property BOOL asking;
@end
@implementation GKButtons { std::vector<RunButton> _all; RunButton _now; NSString* _ready;
    BOOL _off, _sure;   // v6.23: _off: this Mac's GPU cannot be used; _sure: our job runs, so it is known on which device
    BOOL _want, _end, _again; NSString* _liveAt; uint64_t _seq; LiveHead _head; }   // _want: to run as soon as the service is free; _end: to stop as soon as our job is there; _again: then on the other device
- (NSString*)place { return sub(@"buttons"); }
- (std::vector<RunButton>)builtins {
    auto at = [&](NSString* n) { return [[self.builtinAt stringByAppendingPathComponent:n] stringByAppendingPathExtension:@"cu"]; };
    return {{@"sample_small", T(@"小さい計算（約 100 万個）"), at(@"sample_small"), nil, T(@"約 100 万個の答えが、すべて正しいことを確かめました。")},
            {@"sample_picture", T(@"絵を描く（1920 × 1080）"), at(@"sample_picture"), nil, nil}, {@"sample_stars", T(@"8,192 個の星"), at(@"sample_stars"), nil, nil, true},
            {@"sample_vram", T(@"擬似VRAM を使う（1 GB）"), at(@"sample_vram"), nil, nil}};   // v6.22: the others hold 10 MB, so nothing ever went to pseudo VRAM
}
- (std::vector<RunButton>)added {
    std::vector<RunButton> r;
    for (NSString* l in [[NSString stringWithContentsOfFile:[self.place stringByAppendingPathComponent:@"list.txt"] encoding:NSUTF8StringEncoding error:nil] componentsSeparatedByString:@"\n"]) {
        if (l.length < 70 || [l characterAtIndex:64] != ' ') continue;
        NSString *sum = [l substringToIndex:64], *n = [l substringFromIndex:65];
        if ([n containsString:@"/"] || [n hasPrefix:@"."] || [n.pathExtension caseInsensitiveCompare:@"cu"] != NSOrderedSame) continue;
        r.push_back({n.stringByDeletingPathExtension, shown(n, 40), [self.place stringByAppendingPathComponent:n], sum, nil});
    }
    return r;
}
- (BOOL)save:(const std::vector<RunButton>&)v {
    NSMutableString* s = [NSMutableString new]; for (const RunButton& b : v) [s appendFormat:@"%@ %@\n", b.sum, b.path.lastPathComponent];
    return [s writeToFile:[self.place stringByAppendingPathComponent:@"list.txt"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
}
// ---- the window
- (NSTextField*)head:(NSString*)t { NSTextField* l = [NSTextField labelWithString:t]; l.font = [NSFont boldSystemFontOfSize:NSFont.smallSystemFontSize]; l.textColor = NSColor.secondaryLabelColor; return l; }
- (NSButton*)button:(NSString*)t action:(SEL)a { return [NSButton buttonWithTitle:t target:self action:a]; }
- (void)rebuild {
    if (!self.window) return;
    self.window.title = T(@"GohanKuuda：計算ボタン（実験用）"); _all = [self builtins]; const std::vector<RunButton> mine = [self added]; _all.insert(_all.end(), mine.begin(), mine.end());
    for (NSView* v in self.list.arrangedSubviews.copy) { [self.list removeArrangedSubview:v]; [v removeFromSuperview]; }
    self.runs = [NSMutableArray new]; [self.list addArrangedSubview:[self head:T(@"組み込みの計算")]];
    for (size_t k = 0; k < _all.size(); ++k) {
        if (_all[k].live) continue;   // that is the large button
        if (_all[k].sum && (!k || !_all[k - 1].sum)) [self.list addArrangedSubview:[self head:T(@"追加した .cu")]];
        NSButton* b = [self button:_all[k].title action:@selector(press:)]; b.tag = NSInteger(k); older::large(b); b.image = older::symbol(@"play.fill", nil); b.imagePosition = NSImageLeading; b.alignment = NSTextAlignmentLeft; b.lineBreakMode = NSLineBreakByTruncatingMiddle;
        b.toolTip = _all[k].title; [b setContentCompressionResistancePriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal]; [b setContentHuggingPriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal]; [self.runs addObject:b];
        NSStackView* row = [NSStackView stackViewWithViews:@[b]];
        if (_all[k].sum) { NSButton* x = [NSButton buttonWithImage:older::symbol(@"minus.circle", T(@"外す")) target:self action:@selector(takeOff:)]; x.bordered = NO; x.tag = b.tag; x.toolTip = T(@"このボタンを外す"); [row addArrangedSubview:x]; }
        [self.list addArrangedSubview:row]; [row.widthAnchor constraintEqualToAnchor:self.list.widthAnchor].active = YES;
    }
    self.atOpen.title = T(@"窓を開いたら、すぐに動かす"); self.power.toolTip = T(@"8,192 個の星が、たがいに引き合う力を計算します。30 秒で終わります。もう一度押すと、途中で止まります"); [self showPower]; self.addButton.title = T(@".cu を追加…"); self.papersButton.title = T(@"説明と資料…"); self.stop.title = T(@"停止"); self.folder.title = T(@"結果のフォルダーを開く"); _ready = T(@"ボタンを押すと、ここに結果が出ます。"); if (!self.waiting && !self.lastDir) self.status.stringValue = _ready;
}
- (void)show {
    if (!self.window) {
        self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1040, 800) styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable backing:NSBackingStoreBuffered defer:YES];
        self.window.releasedWhenClosed = NO; self.window.minSize = NSMakeSize(760, 640); self.window.delegate = self;
        self.list = [NSStackView new]; self.list.orientation = NSUserInterfaceLayoutOrientationVertical; self.list.alignment = NSLayoutAttributeLeading; self.list.spacing = 8; self.list.translatesAutoresizingMaskIntoConstraints = NO;
        NSScrollView* box = [NSScrollView new]; box.drawsBackground = NO; box.hasVerticalScroller = YES; box.autohidesScrollers = YES; NSClipView* clip = [GKTopClip new]; clip.drawsBackground = NO; box.contentView = clip; box.documentView = self.list;
        [NSLayoutConstraint activateConstraints:@[[self.list.topAnchor constraintEqualToAnchor:clip.topAnchor], [self.list.leadingAnchor constraintEqualToAnchor:clip.leadingAnchor], [self.list.trailingAnchor constraintEqualToAnchor:clip.trailingAnchor]]];
        self.device = [NSSegmentedControl segmentedControlWithLabels:@[@"GPU", @"CPU"] trackingMode:NSSegmentSwitchTrackingSelectOne target:self action:@selector(deviceChosen)];
        self.device.selectedSegment = [[[NSUserDefaults standardUserDefaults] stringForKey:@"device"] isEqualToString:@"cpu"] ? 1 : 0; self.device.segmentDistribution = NSSegmentDistributionFillEqually;
        self.addButton = [self button:@"" action:@selector(add)]; self.papersButton = [self button:@"" action:@selector(showPapers)]; self.stop = [self button:@"" action:@selector(stopIt)]; self.folder = [self button:@"" action:@selector(openFolder)]; self.stop.enabled = self.folder.enabled = NO;
        self.power = [self button:@"" action:@selector(powerPressed)]; [self.power setButtonType:NSButtonTypePushOnPushOff]; older::tall(self.power); self.power.font = [NSFont boldSystemFontOfSize:15]; self.power.imagePosition = NSImageLeading; self.power.bezelColor = older::accent();
        self.atOpen = [NSButton checkboxWithTitle:@"" target:self action:@selector(atOpenChosen)]; self.atOpen.controlSize = NSControlSizeSmall; self.atOpen.font = [NSFont systemFontOfSize:NSFont.smallSystemFontSize]; self.atOpen.state = [self startsItself] ? NSControlStateValueOn : NSControlStateValueOff;
        self.speed = [NSTextField labelWithString:@""]; self.speed.font = [NSFont monospacedDigitSystemFontOfSize:30 weight:NSFontWeightBold]; self.meter = [GKMeter new]; self.live = [GKLive new]; self.speed.hidden = self.meter.hidden = self.live.hidden = YES;
        self.status = [NSTextField wrappingLabelWithString:@""]; self.status.selectable = NO; self.status.maximumNumberOfLines = 4; [self.status setContentCompressionResistancePriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal];
        self.spin = [NSProgressIndicator new]; self.spin.style = NSProgressIndicatorStyleSpinning; self.spin.controlSize = NSControlSizeSmall; self.spin.displayedWhenStopped = NO;
        self.image = [NSImageView new]; self.image.imageScaling = NSImageScaleProportionallyUpOrDown; self.image.hidden = YES; for (NSLayoutConstraintOrientation o : {NSLayoutConstraintOrientationHorizontal, NSLayoutConstraintOrientationVertical}) { [self.image setContentCompressionResistancePriority:1 forOrientation:o]; [self.image setContentHuggingPriority:1 forOrientation:o]; }
        self.textBox = older::textBox(); self.text = self.textBox.documentView; self.text.editable = NO; self.text.font = older::mono(12); self.text.textContainerInset = NSMakeSize(6, 6); self.textBox.borderType = NSLineBorder;
        NSStackView* left = [NSStackView stackViewWithViews:@[self.power, self.device, self.atOpen, box, [NSStackView stackViewWithViews:@[self.addButton, self.papersButton]]]]; left.orientation = NSUserInterfaceLayoutOrientationVertical; left.alignment = NSLayoutAttributeLeading; left.spacing = 12;
        NSStackView* top = [NSStackView stackViewWithViews:@[self.spin, self.status]]; NSStackView* low = [NSStackView stackViewWithViews:@[self.stop, self.folder]];
        NSStackView* right = [NSStackView stackViewWithViews:@[self.speed, top, self.live, self.meter, self.image, self.textBox, low]]; right.orientation = NSUserInterfaceLayoutOrientationVertical; right.alignment = NSLayoutAttributeLeading; right.spacing = 12; right.detachesHiddenViews = YES;
        NSStackView* all = [NSStackView stackViewWithViews:@[left, right]]; all.alignment = NSLayoutAttributeTop; all.spacing = 20; all.edgeInsets = NSEdgeInsetsMake(18, 18, 18, 18); all.translatesAutoresizingMaskIntoConstraints = NO;
        NSView* c = self.window.contentView; [c addSubview:all]; self.flow = [GKFlow new]; self.flow.translatesAutoresizingMaskIntoConstraints = NO; [c addSubview:self.flow]; NSLayoutConstraint* most = [self.image.heightAnchor constraintGreaterThanOrEqualToAnchor:self.textBox.heightAnchor multiplier:3]; most.priority = 700; NSLayoutConstraint* tall = [self.live.heightAnchor constraintEqualToAnchor:right.heightAnchor]; tall.priority = 400;
        [NSLayoutConstraint activateConstraints:@[tall, [self.live.heightAnchor constraintGreaterThanOrEqualToConstant:180], [self.live.widthAnchor constraintEqualToAnchor:right.widthAnchor], [self.meter.widthAnchor constraintEqualToAnchor:right.widthAnchor], [self.power.widthAnchor constraintEqualToAnchor:left.widthAnchor], [self.power.heightAnchor constraintEqualToConstant:44], [self.flow.topAnchor constraintEqualToAnchor:c.topAnchor constant:18], [self.flow.leadingAnchor constraintEqualToAnchor:c.leadingAnchor constant:18], [self.flow.trailingAnchor constraintEqualToAnchor:c.trailingAnchor constant:-18], [self.flow.heightAnchor constraintEqualToConstant:112], [all.topAnchor constraintEqualToAnchor:self.flow.bottomAnchor], [all.bottomAnchor constraintEqualToAnchor:c.bottomAnchor], [all.leadingAnchor constraintEqualToAnchor:c.leadingAnchor], [all.trailingAnchor constraintEqualToAnchor:c.trailingAnchor],
            [left.widthAnchor constraintEqualToConstant:270], [left.heightAnchor constraintEqualToAnchor:all.heightAnchor constant:-36], [right.heightAnchor constraintEqualToAnchor:left.heightAnchor], [right.widthAnchor constraintEqualToAnchor:all.widthAnchor constant:-(270 + 20 + 36)], [box.widthAnchor constraintEqualToAnchor:left.widthAnchor], [self.device.widthAnchor constraintEqualToAnchor:left.widthAnchor],
            [self.image.widthAnchor constraintEqualToAnchor:right.widthAnchor], [self.textBox.widthAnchor constraintEqualToAnchor:right.widthAnchor], [top.widthAnchor constraintEqualToAnchor:right.widthAnchor], [self.textBox.heightAnchor constraintGreaterThanOrEqualToConstant:60], most]];
        [self.window center];
    }
    [self showDevice]; const BOOL seen = self.window.visible; [self rebuild]; NSApp.activationPolicy = NSApplicationActivationPolicyRegular;   // with the window open it is an app like any other, with its icon in the Dock
    [NSApp activateIgnoringOtherApps:YES]; [self.window makeKeyAndOrderFront:nil];
    if (!seen && !self.waiting && [self startsItself]) [self wantLive];
}
- (void)windowWillClose:(NSNotification*)n { _want = _again = NO; if (self.waiting && _now.live) _end = YES; [self endClock]; [self showPower]; [self.host windowGone:self.window]; [self.host refresh]; }
// ---- the large button
- (BOOL)startsItself { return ![[NSUserDefaults standardUserDefaults] boolForKey:@"starsWait"]; }
- (void)atOpenChosen { [[NSUserDefaults standardUserDefaults] setBool:self.atOpen.state != NSControlStateValueOn forKey:@"starsWait"]; }
- (double)rate:(BOOL)cpu { const double v = [[NSUserDefaults standardUserDefaults] doubleForKey:cpu ? @"starsRateCpu" : @"starsRateGpu"]; return std::isfinite(v) && v > 0 && v < 1e15 ? v : 0; }
- (void)showPower {
    const BOOL on = _want || _again || (self.waiting && _now.live && !_end); self.power.state = on ? NSControlStateValueOn : NSControlStateValueOff; self.power.title = on ? T(@"GohanKuuda 実行中") : T(@"GohanKuuda を動かす");
    self.power.image = older::symbol(on ? @"stop.fill" : @"play.fill", nil);
}
- (void)showLive:(BOOL)on { self.speed.hidden = self.meter.hidden = self.live.hidden = !on; self.textBox.hidden = on; if (on) { self.image.image = nil; self.image.hidden = YES; } self.meter.gpu = [self rate:NO]; self.meter.cpu = [self rate:YES]; self.meter.needsDisplay = YES; }
- (void)wantLive { _want = YES; _end = NO; self.lastDir = nil; _ready = T(@"始めています…"); self.status.stringValue = _ready; self.speed.stringValue = @" "; [self.live put:nil]; self.meter.now = 0; [self showLive:YES]; [self showPower]; [self.host refresh]; }
- (void)powerPressed {
    if (self.waiting && !_now.live) { [self showPower]; return; }
    if (_want || _again || (self.waiting && !_end)) { _want = _again = NO; if (self.waiting) _end = YES; else { _ready = T(@"停止しました。"); self.status.stringValue = _ready; } [self showPower]; [self.host refresh]; }
    else if (self.waiting) { _again = YES; [self showPower]; }   // it is still stopping: run again after that
    else [self wantLive];
}
/// v6.23: without a GPU that can be used, only the CPU can be chosen. The person's own choice stays in the settings.
- (void)showDevice {
    [self.device setEnabled:!_off forSegment:0]; self.device.toolTip = _off ? T(@"この Mac の GPU は使えないので、CPU で計算します。") : nil;
    if (_off) self.device.selectedSegment = 1;
}
- (void)deviceChosen { if (self.waiting && _now.live && !_end) { _again = _end = YES; [self showPower]; [self.host refresh]; } }
- (void)endClock { [self.clock invalidate]; self.clock = nil; }
- (void)tick {
    if (!self.waiting || !_now.live) { [self endClock]; return; }
    if (!_sure) return;
    if (!_liveAt) {
        NSString* end = sameForm([@"_" stringByAppendingString:self.waiting]);
        for (NSString* d in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"work") error:nil]) if (sameForm(d).length == 15 + end.length && [sameForm(d) hasSuffix:end]) _liveAt = [NSString stringWithFormat:@"%@/%@/src/live.raw", sub(@"work"), d];
        if (!_liveAt) return;
    }
    id f = liveFrame(_liveAt, _seq, _head); if (!f) return;
    [self.live put:f]; const BOOL cpu = self.meter.now == 2; if (_head.rate > 0) { (cpu ? self.meter.cpu = _head.rate : self.meter.gpu = _head.rate); self.meter.needsDisplay = YES; self.speed.stringValue = [NSString stringWithFormat:T(@"毎秒 %@回"), countText(_head.rate)]; }
    if (!_end) self.status.stringValue = [NSString stringWithFormat:T(@"8,192 個の星が、たがいに引き合う力を %@ で計算しています。1 コマで %@回（残り %.0f 秒）"), cpu ? @"CPU" : @"GPU", countText(double(_head.stars) * _head.stars), std::max(0.0, std::ceil(_head.length - _head.seconds))];
}
- (NSString*)compared {
    const double g = [self rate:NO], c = [self rate:YES]; if (!g || !c) return [NSString stringWithFormat:T(@"%@ に切り替えて動かすと、速さを比べられます。"), g ? @"CPU" : @"GPU"];
    return [NSString stringWithFormat:g >= c ? T(@"GPU は CPU の %.1f 倍の速さです。") : T(@"CPU は GPU の %.1f 倍の速さです。"), g >= c ? g / c : c / g];
}
// ---- the buttons
- (void)press:(NSButton*)b {
    if (self.waiting || b.tag < 0 || size_t(b.tag) >= _all.size()) return;
    _want = _again = NO; [self start:_all[size_t(b.tag)]];
}
- (void)start:(RunButton)r { 
    NSString* now = r.sum ? sha256File(r.path) : nil;
    if (r.sum && ![r.sum isEqualToString:now]) {
        [self.host placeAlert:T(@"このボタンは実行できません") text:[NSString stringWithFormat:now ? T(@"「%@」は、追加したあとで中身が変わっています。ボタンを外してから、もう一度追加してください。") : T(@"「%@」が見つかりません。ボタンを外してから、もう一度追加してください。"), r.title]]; return;
    }
    self.before = [NSSet setWithArray:[[NSFileManager defaultManager] contentsOfDirectoryAtPath:sub(@"outbox") error:nil] ?: @[]];
    if (![self.host accept:@[[NSURL fileURLWithPath:r.path]] device:self.device.selectedSegment == 1 ? @"cpu" : @"gpu"]) { [self showPower]; return; }
    _ready = T(@"ボタンを押すと、ここに結果が出ます。"); _now = r; self.waiting = r.stem; self.lastDir = nil; self.idle = 0; self.image.image = nil; self.image.hidden = YES; self.text.string = @""; self.status.stringValue = T(@"順番を待っています…"); [self.spin startAnimation:nil];
    _sure = NO; _end = _again = NO; _liveAt = nil; _seq = 0; _head = LiveHead{}; [self showLive:r.live]; self.meter.now = !r.live ? 0 : self.device.selectedSegment == 1 ? 2 : 1; [self showPower];
    if (r.live) { [self.live put:nil]; self.speed.stringValue = @" "; [self endClock]; self.clock = [NSTimer timerWithTimeInterval:1.0 / 40 target:self selector:@selector(tick) userInfo:nil repeats:YES]; [[NSRunLoop mainRunLoop] addTimer:self.clock forMode:NSRunLoopCommonModes]; }
    for (NSButton* x in self.runs) x.enabled = NO;
}
- (void)stopIt { [self.host stopJob]; }
- (void)showPapers { [self.host showPapers]; }   // v6.27
- (void)openFolder { if (self.lastDir) [self.host openPath:self.lastDir]; }
/// Called once a second with the service's status
- (void)update:(KV)s alive:(BOOL)alive paused:(BOOL)paused {
    if (const BOOL off = gpuOff(s); off != _off) { _off = off; if (!off && self.window) self.device.selectedSegment = [[[NSUserDefaults standardUserDefaults] stringForKey:@"device"] isEqualToString:@"cpu"] ? 1 : 0; [self showDevice]; }
    if (!self.window) return;
    NSFileManager* fm = [NSFileManager defaultManager]; const std::string state = s["state"]; const BOOL can = alive && !paused; BOOL mine = NO;
    if (self.waiting) {
        NSString* end = sameForm([@"_" stringByAppendingString:self.waiting]); auto ours = [&](NSString* d) { d = sameForm(d); return d.length == 15 + end.length && [d hasSuffix:end]; };
        for (NSString* d in [fm contentsOfDirectoryAtPath:sub(@"outbox") error:nil]) if (ours(d) && ![self.before containsObject:d]) {
            NSString* dir = [sub(@"outbox") stringByAppendingPathComponent:d]; KV r = readKV([dir stringByAppendingPathComponent:@"result.txt"]); if (!r["verdict"].empty()) { [self finish:dir result:r]; break; }
        }
        if (self.waiting) {
            NSString* job = ns(s["job"]); mine = alive && state != "idle" && state != "stopped" && job.length && ours(job);
            if (mine) {
                if (state == "running") { if (_off && _now.live) self.meter.now = 2; _sure = YES; }
                if (_end && ![fm fileExistsAtPath:sub(@"stop_job")]) [self.host stopJob];
                if (!_now.live || _end || !_seq) self.status.stringValue = state == "building" && s["gpu_state"] == "checking" ? T(@"この GPU で正しく計算できるかを確かめています（最初の一回だけ）…") : _now.live && !_end && state == "building" ? T(@"初めてなので、プログラムに変換しています（10 秒ほど。次からは、すぐに動きます）") : [fm fileExistsAtPath:sub(@"stop_job")] ? T(@"停止しています…") : state == "running" ? T(@"計算しています…") : state == "waiting" ? T(@"ほかのアプリで Mac が混んでいるため、空くのを待っています…（長くて 10 分ほど）") : T(@"準備しています…（プログラムへの変換に、10 秒ほどかかります）");
                NSString* t = tailOf([[sub(@"work") stringByAppendingPathComponent:job] stringByAppendingPathComponent:@"run.log"], 32768); if (t.length && ![t isEqualToString:self.text.string]) { self.text.string = t; [self.text scrollToEndOfDocument:nil]; }
            }
            BOOL there = mine || state != "idle"; for (NSString* n in [fm contentsOfDirectoryAtPath:sub(@"inbox") error:nil]) there |= [sameForm(n) hasPrefix:sameForm(self.waiting)];
            self.idle = there ? 0 : self.idle + 1;
            if (self.idle > 10) { self.waiting = nil; [self endClock]; _want = _again; _again = _end = NO; [self showPower]; [self.spin stopAnimation:nil]; _ready = T(@"計算が取り消されました。"); }
        }
    }
    if (paused && _want) { _want = NO; [self showPower]; }
    if (_want && can && !self.waiting) {
        if (state == "idle") { _want = NO; for (const RunButton& r : _all) if (r.live) { [self start:r]; break; } }
        else if (state == "building" || state == "running" || state == "waiting") _ready = T(@"ほかの計算が終わるのを待っています…");
    }
    self.power.enabled = can || _want;
    for (NSButton* b in self.runs) b.enabled = can && !self.waiting;
    self.stop.enabled = mine && ![fm fileExistsAtPath:sub(@"stop_job")]; self.folder.enabled = self.lastDir != nil;
    if (!self.waiting && !self.lastDir) self.status.stringValue = paused ? T(@"一時停止中です。メニューの「再開」を選択すると使えます。") : alive || _want ? _ready : T(@"常駐プログラムが停止しているため、使えません。");
}
- (void)finish:(NSString*)dir result:(KV)r {
    const std::string v = r["verdict"]; const BOOL ok = v == "finished (exit 0)"; NSString* dev = r["device"] == "cpu" ? @"CPU" : @"GPU"; NSString* moved = r["device_asked"] == "gpu" && r["device"] == "cpu" ? T(@"この Mac の GPU は使えないので、CPU で計算します。") : @"";   // v6.23
    self.waiting = nil; self.lastDir = dir; [self.spin stopAnimation:nil];
    if (_now.live) {
        [self endClock]; const BOOL again = _again, stopped = _end || v.find("stopped from the menu") != std::string::npos; _again = _end = NO; self.meter.now = 0; [self showPower]; KV log = readKV([dir stringByAppendingPathComponent:@"run.log"]);
        const double rate = strtod(log["pulls_per_second"].c_str(), nullptr), all = strtod(log["pulls"].c_str(), nullptr), sec = strtod(log["seconds"].c_str(), nullptr);
        if ((ok || stopped) && std::isfinite(rate) && rate > 0 && rate < 1e15 && sec >= 3) [[NSUserDefaults standardUserDefaults] setDouble:rate forKey:[dev isEqualToString:@"CPU"] ? @"starsRateCpu" : @"starsRateGpu"];
        if (again && self.window.visible) { [self wantLive]; return; }
        if (ok || stopped) {
            [self showLive:YES]; if (rate > 0) self.speed.stringValue = [NSString stringWithFormat:T(@"毎秒 %@回"), countText(rate)];
            self.status.stringValue = [NSString stringWithFormat:@"%@%@%@", moved, stopped ? T(@"停止しました。") : @"", all > 0 && sec > 0 ? [NSString stringWithFormat:T(@"%@ が %.0f 秒間に、%@回の引力を計算しました。%@"), dev, sec, countText(all), [self compared]] : @""]; return;
        }
        [self showLive:NO];
    }
    self.status.stringValue = ok ? [moved stringByAppendingFormat:T(@"終わりました（%@、計算 %ld 秒）。%@"), dev, atol(r["run_seconds"].c_str()), _now.done ?: @""]
                            : v.find("stopped from the menu") != std::string::npos ? T(@"停止しました。") : [NSString stringWithFormat:T(@"完了しませんでした（%@）：%@"), dev, reasonText(v)];
    NSString *run = tailOf([dir stringByAppendingPathComponent:@"run.log"], 32768), *build = ok || run.length ? nil : tailOf([dir stringByAppendingPathComponent:@"build.log"], 32768); self.text.string = (ok || run.length ? run : build) ?: @"";
    if (!ok && v.find("build failed") != std::string::npos && lacksXcode(build)) self.status.stringValue = [NSString stringWithFormat:T(@"完了しませんでした（%@）：%@"), dev, T(@"変換に使う Xcode が、この Mac に見つかりません。組み込みの計算は、Xcode がなくても動きます")];
    self.image.image = ok ? pictureIn([dir stringByAppendingPathComponent:@"src"]) : nil; self.image.hidden = !self.image.image;
}
// ---- adding and taking off
- (void)add {
    NSOpenPanel* p = [NSOpenPanel openPanel]; p.allowsMultipleSelection = YES; p.message = T(@"ボタンにする .cu ファイルを選択してください（元のファイルは変わりません）");
    if ([p runModal] == NSModalResponseOK) [self addFiles:p.URLs];
}
- (void)addFiles:(NSArray<NSURL*>*)urls {
    if (self.asking) return;
    self.asking = YES; NSFileManager* fm = [NSFileManager defaultManager]; NSMutableArray* bad = [NSMutableArray new]; std::vector<RunButton> mine = [self added];
    for (NSURL* given in urls) {
        NSURL* u = given.URLByResolvingSymlinksInPath; NSString* n = sameForm(u.lastPathComponent); NSString* name = shown(n, 80); NSNumber* file = nil; [u getResourceValue:&file forKey:NSURLIsRegularFileKey error:nil];
        auto no = [&](NSString* why) { [bad addObject:[NSString stringWithFormat:why, name]]; };
        if (!file.boolValue || [n.pathExtension caseInsensitiveCompare:@"cu"] != NSOrderedSame) { no(T(@"%@（.cu ファイルではありません）")); continue; }
        if ([n hasPrefix:@"."] || ![shown(n, 100000) isEqualToString:n] || [n lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > 200) { no(T(@"%@（この名前は使えません）")); continue; }
        BOOL same = [fm fileExistsAtPath:[self.place stringByAppendingPathComponent:n]]; for (const RunButton& b : [self builtins]) same |= [b.stem caseInsensitiveCompare:n.stringByDeletingPathExtension] == NSOrderedSame; for (const RunButton& b : mine) same |= [b.stem caseInsensitiveCompare:n.stringByDeletingPathExtension] == NSOrderedSame;
        if (same) { no(T(@"%@（同じ名前のボタンがあります）")); continue; }
        if (mine.size() >= 100) { no(T(@"%@（ボタンは 100 個までです）")); continue; }
        id q = nil; [u getResourceValue:&q forKey:NSURLQuarantinePropertiesKey error:nil]; NSString* was = sha256File(u.path);
        NSAlert* a = [NSAlert new]; a.messageText = [NSString stringWithFormat:T(@"「%@」をボタンに追加しますか？"), name]; if (q) a.alertStyle = NSAlertStyleCritical;
        a.informativeText = [NSString stringWithFormat:@"%@\n\n%@%@", shown(u.path.stringByAbbreviatingWithTildeInPath, 240), q ? [T(@"注意：インターネットなど、ほかの場所から入手した可能性があるファイルです。") stringByAppendingString:@"\n"] : @"", T(@".cu ファイルは、この Mac の上で動くプログラムです。追加すると、次からは確認なしで、ボタンを押すだけで実行します。内容が分からない場合は「キャンセル」を選択してください。")];
        [a addButtonWithTitle:T(@"キャンセル")]; [a addButtonWithTitle:T(@"追加する")];   // the safe answer is the default button
        if ([self.host answer:a] != NSAlertSecondButtonReturn) continue;
        NSString* to = [self.place stringByAppendingPathComponent:n]; NSError* e = nil; [fm createDirectoryAtPath:self.place withIntermediateDirectories:NO attributes:@{NSFilePosixPermissions: @0700} error:nil];
        if (![fm copyItemAtPath:u.path toPath:to error:&e]) { [bad addObject:[NSString stringWithFormat:T(@"%@（%@）"), name, e.localizedDescription]]; continue; }
        NSString* sum = sha256File(to); if (!sum || ![sum isEqualToString:was]) { [fm removeItemAtPath:to error:nil]; no(T(@"%@（確認している間に、中身が変わりました）")); continue; }
        mine.push_back({n.stringByDeletingPathExtension, name, to, sum, nil}); if (![self save:mine]) { mine.pop_back(); [fm removeItemAtPath:to error:nil]; no(T(@"%@（登録を保存できませんでした）")); }
    }
    self.asking = NO; if (bad.count) [self.host placeAlert:T(@"追加できなかったものがあります") text:[bad componentsJoinedByString:@"\n"]];
    [self rebuild];
}
- (void)discard:(NSURL*)u { [[NSFileManager defaultManager] trashItemAtURL:u resultingItemURL:nil error:nil]; }
- (void)takeOff:(NSButton*)x {
    if (x.tag < 0 || size_t(x.tag) >= _all.size() || !_all[size_t(x.tag)].sum) return;
    const RunButton r = _all[size_t(x.tag)]; NSAlert* a = [NSAlert new]; a.messageText = [NSString stringWithFormat:T(@"「%@」のボタンを外しますか？"), r.title]; a.informativeText = T(@"アプリの中の写しをゴミ箱に入れます。元のファイルと、これまでの結果は残ります。");
    [a addButtonWithTitle:T(@"キャンセル")]; [a addButtonWithTitle:T(@"外す")]; if ([self.host answer:a] != NSAlertSecondButtonReturn) return;
    std::vector<RunButton> rest; for (const RunButton& b : [self added]) if (![b.path isEqualToString:r.path]) rest.push_back(b);
    if ([self save:rest]) [self discard:[NSURL fileURLWithPath:r.path]];
    [self rebuild];
}
@end
