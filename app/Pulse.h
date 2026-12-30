// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.28: a small window that stays while the service is there. It says whether a CUDA
// program computes now, names the function (kernel) at work, draws the GPU use of the last two minutes with the parts coloured in which a CUDA program
// computed, and keeps the last result. Its button runs sample_small.cu at once and tells whether all of its 1,048,576 answers are right. Every number
// is read from the service's status, the program's own status, the result and IOKit; nothing is drawn that did not happen.
#pragma once
#include <deque>
struct Beat { time_t t; int util; char how; };   // util: -1 unknown; how: 0 no CUDA program, 1 on the GPU, 2 on the CPU, 3 both
struct PulseNow { std::deque<Beat> beats; int how = 0, util = -1; bool wait = false, bad = false, off = false; NSString *line = nil, *more = nil, *last = nil, *proof = nil; bool proofBad = false; };
static const int kBeats = 120;
/// One second more. A second that is there already is not added again; one that was missed (the Mac slept) leaves a gap by its time.
static void addBeat(std::deque<Beat>& b, time_t t, int util, int how) {
    if (!b.empty() && b.back().t > t) b.clear();   // the clock was set back
    if (!b.empty() && b.back().t == t) { b.back().util = std::max(b.back().util, util); if (how) b.back().how = char(how); return; }
    b.push_back({t, util, char(how)}); while (!b.empty() && b.front().t <= t - kBeats) b.pop_front();
}
/// A job can be over between two looks: its result tells when it ran
static void markBeats(std::deque<Beat>& b, time_t end, long seconds, int how) { for (Beat& x : b) if (x.t >= end - std::max<long>(seconds, 1) && x.t <= end && !x.how) x.how = char(how); }
static time_t resultTime(const std::string& s) {   // finished=2026-12-30 01:06:38
    struct tm t = {}; const char* e = strptime(s.c_str(), "%Y-%m-%d %H:%M:%S", &t); if (!e || *e) return 0; t.tm_isdst = -1; const time_t r = mktime(&t); return r < 0 ? 0 : r;
}
/// "program: go" -> go
static NSString* kernelName(const std::string& task) { const size_t p = task.rfind(": "); return p == std::string::npos || p + 2 >= task.size() ? nil : shown(ns(task.substr(p + 2)), 40); }
static NSString* clockText(time_t t) {
    NSDateFormatter* f = [NSDateFormatter new]; f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; NSDate* d = [NSDate dateWithTimeIntervalSince1970:t];
    f.dateFormat = [[NSCalendar currentCalendar] isDateInToday:d] ? @"H:mm:ss" : @"M/d H:mm"; return [f stringFromDate:d];
}
/// The last result in one line
static NSString* lastText(NSString* job, KV r) {
    const std::string v = r["verdict"]; const time_t t = resultTime(r["finished"]); if (!job || v.empty() || !t) return nil; const bool good = v == "finished (exit 0)", halt = v.find("stopped from the menu") != std::string::npos;
    return [NSString stringWithFormat:T(@"最後の計算：%@　%@、%@、%@　%@"), clockText(t), shown(jobName(job), 24), r["device"] == "cpu" ? @"CPU" : @"GPU", atol(r["run_seconds"].c_str()) > 0 ? [NSString stringWithFormat:T(@"%ld 秒"), atol(r["run_seconds"].c_str())] : T(@"1 秒未満"), good ? T(@"✓ 完了") : halt ? T(@"途中で停止") : T(@"! 失敗")];
}
@interface GKPulse : NSView - (void)put:(const PulseNow&)n; @end
@implementation GKPulse { PulseNow _n; }
- (BOOL)isFlipped { return YES; }
- (void)put:(const PulseNow&)n {
    _n = n; self.accessibilityElement = YES; self.accessibilityRole = NSAccessibilityStaticTextRole; NSMutableArray* a = [NSMutableArray new]; for (NSString* s in @[n.line ?: @"", n.more ?: @"", n.proof ?: n.last ?: @""]) if (s.length) [a addObject:s];
    self.accessibilityLabel = [a componentsJoinedByString:@"\n"]; self.toolTip = self.accessibilityLabel; self.needsDisplay = YES;
}
- (void)viewDidChangeEffectiveAppearance { if (GK_SINCE(10.14)) [super viewDidChangeEffectiveAppearance]; self.needsDisplay = YES; }
- (void)drawRect:(NSRect)dirty {
    const CGFloat W = self.bounds.size.width, H = self.bounds.size.height; NSColor *green = NSColor.systemGreenColor, *blue = NSColor.systemBlueColor, *soft = NSColor.secondaryLabelColor;
    NSColor* now = _n.bad ? NSColor.systemRedColor : _n.wait ? NSColor.systemOrangeColor : _n.how == 2 ? blue : _n.how ? green : NSColor.systemGrayColor;
    NSBezierPath* dot = [NSBezierPath bezierPathWithOvalInRect:NSMakeRect(2, 5, 12, 12)]; if (_n.how || _n.wait || _n.bad) { [now setFill]; [dot fill]; } else { dot.lineWidth = 2; [now setStroke]; [dot stroke]; }   // hollow: ready, nothing computes
    flowText(_n.line ?: @"", NSMakeRect(22, 0, W - 22, 22), 15, NSFontWeightSemibold, NSColor.labelColor, NSTextAlignmentLeft); flowText(_n.more ?: @"", NSMakeRect(22, 22, W - 22, 17), 12, NSFontWeightRegular, soft, NSTextAlignmentLeft);
    // the graph: the newest second at the right
    const CGFloat y = 46, h = H - y - 58, step = W / kBeats; const NSRect box = NSMakeRect(0, y, W, h); [[NSColor.labelColor colorWithAlphaComponent:0.06] setFill]; NSBezierPath* round = [NSBezierPath bezierPathWithRoundedRect:box xRadius:6 yRadius:6]; [round fill];
    [NSGraphicsContext saveGraphicsState]; [round addClip]; const time_t end = _n.beats.empty() ? 0 : _n.beats.back().t; auto left = [&](const Beat& b) { return W - CGFloat(end - b.t + 1) * step; };
    for (size_t i = 0; i < _n.beats.size();) { size_t k = i; while (k + 1 < _n.beats.size() && _n.beats[k + 1].how == _n.beats[i].how && _n.beats[k + 1].t - _n.beats[k].t <= 3) ++k; const Beat &b = _n.beats[i], &e = _n.beats[k]; i = k + 1;   // one piece for one stretch
        if (b.how) { [[(b.how == 2 ? blue : green) colorWithAlphaComponent:0.32] setFill]; NSRectFillUsingOperation(NSMakeRect(left(b), y, left(e) + step - left(b), h), NSCompositingOperationSourceOver); } }
    NSBezierPath* line = [NSBezierPath bezierPath]; time_t before = 0; for (const Beat& b : _n.beats) { if (b.util < 0) { before = 0; continue; } const NSPoint p = NSMakePoint(left(b) + step / 2, y + h - 2 - (h - 4) * std::min(100, b.util) / 100); if (before && b.t - before <= 3) [line lineToPoint:p]; else [line moveToPoint:p]; before = b.t; }
    line.lineWidth = 1.5; line.lineJoinStyle = NSLineJoinStyleRound; [NSColor.labelColor setStroke]; [line stroke]; [NSGraphicsContext restoreGraphicsState];
    // what the colours are
    CGFloat x = 2; const CGFloat ly = y + h + 5; for (int k = 0; k < 2; ++k) { [[(k ? blue : green) colorWithAlphaComponent:0.6] setFill]; NSRectFill(NSMakeRect(x, ly + 3, 9, 9)); NSString* t = k ? T(@"CUDA（CPU）") : T(@"CUDA（GPU）"); flowText(t, NSMakeRect(x + 13, ly, 84, 15), 11, NSFontWeightRegular, soft, NSTextAlignmentLeft); x += 98; }
    flowText(_n.util < 0 ? T(@"線：GPU 使用率（取得できません）") : [NSString stringWithFormat:T(@"線：GPU 使用率（Mac 全体）%d%%"), _n.util], NSMakeRect(x, ly, W - x, 15), 11, NSFontWeightRegular, soft, NSTextAlignmentRight);
    NSString* low = _n.proof ?: _n.last ?: T(@"最後の計算：まだありません"); flowText(low, NSMakeRect(2, H - 30, W - 2, 20), 13, NSFontWeightMedium, !_n.proof ? NSColor.labelColor : _n.proofBad ? NSColor.systemRedColor : NSColor.labelColor, NSTextAlignmentLeft);
}
@end
@protocol GKMiniHost - (void)proveIt; - (void)showButtons; - (void)miniClosed; @end
@interface GKMini : NSObject <NSWindowDelegate>
@property (weak) NSObject<GKMiniHost>* host; @property (strong) NSPanel* window; @property (strong) GKPulse* view; @property (strong) NSButton *prove, *more;
@end
@implementation GKMini
- (void)rebuild { self.window.title = T(@"GohanKuuda の動き（実験用）"); self.prove.title = T(@"CUDA で 100 万個の計算を試す"); self.prove.toolTip = T(@"CUDA のプログラム（sample_small.cu）を、今すぐ動かします。1,048,576 個の数を、それぞれ 3 倍して番号を足し、CPU で計算した答えと一つずつ比べます"); self.more.title = T(@"計算ボタン…"); }
- (void)make {
    const CGFloat W = 400, H = 236; self.window = [[NSPanel alloc] initWithContentRect:NSMakeRect(0, 0, W, H) styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskUtilityWindow | NSWindowStyleMaskNonactivatingPanel backing:NSBackingStoreBuffered defer:YES];
    self.window.releasedWhenClosed = NO; self.window.floatingPanel = YES; self.window.hidesOnDeactivate = NO; self.window.becomesKeyOnlyIfNeeded = YES; self.window.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces; self.window.delegate = self;
    NSView* c = self.window.contentView; self.view = [[GKPulse alloc] initWithFrame:NSMakeRect(14, 48, W - 28, H - 48 - 10)]; [c addSubview:self.view];
    self.prove = [NSButton buttonWithTitle:@"" target:self action:@selector(proveNow)]; self.prove.frame = NSMakeRect(8, 9, 236, 32); self.more = [NSButton buttonWithTitle:@"" target:self action:@selector(openMore)]; self.more.frame = NSMakeRect(248, 9, 144, 32); [c addSubview:self.prove]; [c addSubview:self.more]; [self rebuild];
    const NSRect v = NSScreen.mainScreen.visibleFrame; const NSPoint corner = NSMakePoint(NSMaxX(v) - self.window.frame.size.width - 16, NSMaxY(v) - self.window.frame.size.height - 16);
    const BOOL kept = [self.window setFrameUsingName:@"GKMini"]; BOOL seen = NO; for (NSScreen* s in NSScreen.screens) seen |= NSContainsRect(NSInsetRect(s.visibleFrame, -40, -40), self.window.frame);
    if (!kept || !seen) [self.window setFrameOrigin:corner];   // the top right, or where the person has put it, if that is still on a screen
    self.window.frameAutosaveName = @"GKMini";
}
- (void)proveNow { [self.host proveIt]; }
- (void)openMore { [self.host showButtons]; }
/// It never takes the keyboard from the app in front
- (void)show:(BOOL)on { if (on == (self.window && self.window.visible)) return; if (!on) { [self.window orderOut:nil]; return; } if (!self.window) [self make]; [self.window orderFrontRegardless]; }
- (BOOL)windowShouldClose:(NSWindow*)w { [self.host miniClosed]; return YES; }   // only the close button asks this. The end of the app and hiding do not, so the window comes back at the next start
@end
