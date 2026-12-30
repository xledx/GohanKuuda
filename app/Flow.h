// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.26: what the service does right now, in four
// steps: take a .cu file, convert it for this Mac, compute, save the result. The step at work is lit, the ones before it have a check mark. The same
// strip is at the top of the window (with one sentence about now and one about its part: it computes where a CUDA program expects an NVIDIA GPU) and at
// the top of the menu. It shows only what status.txt, the program's own status and the result say.
#pragma once
struct FlowNow { int step = 0; bool cpu = false, wait = false, bad = false, on = false, alone = false; NSString *line = nil, *role = nil, *where = nil; };   // step: 0 nothing works, 1 to 4; on: it is at work, not only ready; bad: it ended at this step; alone: no job, so the steps before have no check mark
static NSString* jobName(NSString* j) {   // 20261229_183837_sample_stars: without the time
    static NSCharacterSet* no; static dispatch_once_t once; dispatch_once(&once, ^{ no = [NSCharacterSet characterSetWithCharactersInString:@"0123456789_"].invertedSet; });
    return j.length > 16 && [j characterAtIndex:8] == '_' && [j characterAtIndex:15] == '_' && [[j substringToIndex:16] rangeOfCharacterFromSet:no].location == NSNotFound ? [j substringFromIndex:16] : j;
}
/// s: status.txt; mode: the state in the program's own status ("gpu", "cpu", "both"); asCpu: the CPU is chosen; queue: files in the inbox; ended, verdict: the job
/// that ended within the last seconds; seconds: how long this state lasts
static FlowNow flowOf(KV s, const std::string& mode, bool asCpu, bool alive, bool paused, int queue, NSString* ended, const std::string& verdict, int seconds) {
    FlowNow f; const std::string& st = s["state"]; NSString* name = shown(jobName(ns(s["job"])), 28); const bool off = gpuOff(s); NSString* gpu = s["gpu_name"].empty() || off ? nil : ns(s["gpu_name"]);
    f.cpu = mode == "cpu" || (mode != "gpu" && mode != "both" && (asCpu || off)); f.where = f.cpu ? @"CPU" : mode == "both" ? T(@"GPU と CPU") : @"GPU";
    f.role = f.cpu || !gpu ? T(@"CUDA のプログラム（.cu）を、NVIDIA の GPU の代わりに、この Mac の CPU で計算します（実験用）")
                           : [NSString stringWithFormat:T(@"CUDA のプログラム（.cu）を、NVIDIA の GPU の代わりに、この Mac の GPU（%@）で計算します（実験用）"), gpu];
    if (paused) { f.line = T(@"一時停止中です。再開すると、.cu を受け付けます"); return f; }
    if (!alive) { f.line = T(@"常駐が停止しています。.cu は動きません"); return f; }
    if (st == "waiting") { f.step = 2; f.on = f.wait = true; f.line = [NSString stringWithFormat:T(@"%@ は、この Mac の空きを待っています"), name]; return f; }
    if (st == "building" && s["gpu_state"] == "checking") { f.step = 3; f.on = f.alone = true; f.line = T(@"この GPU で正しく計算できるかを確かめています（最初の一回だけ）"); return f; }
    if (st == "building") { f.step = 2; f.on = true; f.line = [NSString stringWithFormat:T(@"%@ を、この Mac で動く形に変換しています"), name]; return f; }
    if (st == "running") { f.step = 3; f.on = true; f.line = [NSString stringWithFormat:T(@"%@ を、%@ で計算しています（%d 秒）"), name, f.where, seconds]; return f; }
    if (st != "idle") { f.line = T(@"状態を読み込めません"); return f; }
    if (ended) {
        auto has = [&](const char* w) { return verdict.find(w) != std::string::npos; }; const bool good = verdict == "finished (exit 0)", halt = has("stopped from the menu"); f.on = true; f.bad = !good && !halt; f.wait = halt;
        f.step = good ? 4 : has("no .cu file") ? 1 : has("build failed") || has("before run") || has("insufficient memory") ? 2 : 3;   // where it ended
        f.line = [NSString stringWithFormat:good ? T(@"%@ の計算が終わり、結果を保存しました") : halt ? T(@"%@ を、途中で止めました") : f.step == 2 ? T(@"%@ は、計算を始められませんでした。理由は結果にあります") : T(@"%@ は、最後まで計算できませんでした。理由は結果にあります"), shown(jobName(ended), 28)]; return f;
    }
    f.step = 1; f.on = queue > 0; f.line = queue ? [NSString stringWithFormat:T(@"%d 件の .cu を受け取りました"), queue] : T(@"受付中です。.cu のファイルを渡すと、すぐに計算します"); return f;
}
@interface GKFlow : NSView
@property BOOL small;   // in the menu: the four steps only
- (void)put:(const FlowNow&)f;
@end
@implementation GKFlow { FlowNow _f; }
- (BOOL)isFlipped { return YES; }
- (NSSize)intrinsicContentSize { return NSMakeSize(NSViewNoIntrinsicMetric, self.small ? 52 : 112); }
- (void)put:(const FlowNow&)f { _f = f; self.accessibilityElement = YES; self.accessibilityRole = NSAccessibilityStaticTextRole; self.accessibilityLabel = f.line; self.toolTip = [NSString stringWithFormat:@"%@\n%@", f.line, f.role]; self.needsDisplay = YES; }
- (void)viewDidChangeEffectiveAppearance { if (GK_SINCE(10.14)) [super viewDidChangeEffectiveAppearance]; self.needsDisplay = YES; }
static void flowText(NSString* t, NSRect r, CGFloat size, NSFontWeight w, NSColor* c, NSTextAlignment a) {
    NSMutableParagraphStyle* p = [NSMutableParagraphStyle new]; p.alignment = a; p.lineBreakMode = NSLineBreakByTruncatingTail; CGFloat z = size; NSDictionary* d = nil;
    for (;; z -= 0.5) { d = @{NSFontAttributeName: [NSFont systemFontOfSize:z weight:w], NSForegroundColorAttributeName: c, NSParagraphStyleAttributeName: p}; if (z <= 9 || [t sizeWithAttributes:d].width <= r.size.width) break; }   // smaller rather than cut off
    const CGFloat h = [t sizeWithAttributes:d].height; [t drawInRect:NSMakeRect(r.origin.x, r.origin.y + (r.size.height - h) / 2, r.size.width, h) withAttributes:d];
}
- (void)drawRect:(NSRect)dirty {
    const CGFloat W = self.bounds.size.width, m = self.small ? 14 : 0, gap = self.small ? 14 : 26, w = (W - 2 * m - 3 * gap) / 4, y = self.small ? 4 : 54, h = self.bounds.size.height - y - (self.small ? 4 : 0);
    NSColor* now = _f.bad ? NSColor.systemRedColor : _f.wait ? NSColor.systemOrangeColor : _f.step == 3 && _f.cpu ? NSColor.systemBlueColor : NSColor.systemGreenColor;
    if (!self.small) {
        [(_f.step ? now : NSColor.systemGrayColor) setFill]; [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(1, 6, 11, 11)] fill];
        flowText(_f.line ?: @"", NSMakeRect(20, 0, W - 20, 23), 16, NSFontWeightSemibold, NSColor.labelColor, NSTextAlignmentLeft); flowText(_f.role ?: @"", NSMakeRect(20, 25, W - 20, 18), 12, NSFontWeightRegular, NSColor.secondaryLabelColor, NSTextAlignmentLeft);
    }
    NSArray *big = @[T(@"受け取る"), T(@"変換する"), T(@"計算する"), T(@"保存する")], *low = @[T(@".cu ファイル"), T(@"この Mac 用に"), _f.where ?: @"GPU", T(@"結果")];
    for (int k = 0; k < 4; ++k) {
        const CGFloat x = m + k * (w + gap); const bool lit = _f.step == k + 1, past = _f.on && !_f.alone && _f.step > k + 1; NSBezierPath* b = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(NSMakeRect(x, y, w, h), 1, 1) xRadius:8 yRadius:8];
        [(lit ? [now colorWithAlphaComponent:_f.on ? 0.30 : 0.12] : [NSColor.labelColor colorWithAlphaComponent:past ? 0.09 : 0.04]) setFill]; [b fill]; [(lit ? now : [NSColor.labelColor colorWithAlphaComponent:0.18]) setStroke]; b.lineWidth = lit ? 2 : 1; [b stroke];
        NSString* head = [NSString stringWithFormat:@"%@ %@", lit && _f.bad ? @"!" : past || (lit && k == 3) ? @"✓" : @(k + 1), big[k]]; NSColor* c = lit || past ? NSColor.labelColor : NSColor.secondaryLabelColor;
        flowText(head, NSMakeRect(x + 4, y + (self.small ? 3 : 7), w - 8, self.small ? 20 : 24), self.small ? 12 : 15, lit ? NSFontWeightBold : NSFontWeightMedium, c, NSTextAlignmentCenter); flowText(low[k], NSMakeRect(x + 4, y + (self.small ? 23 : 31), w - 8, 16), self.small ? 10 : 12, NSFontWeightRegular, NSColor.secondaryLabelColor, NSTextAlignmentCenter);
        if (k == 3) break; const CGFloat ax = x + w + gap / 2, ay = y + h / 2, r = self.small ? 3.5 : 6; NSBezierPath* a = [NSBezierPath bezierPath]; [a moveToPoint:NSMakePoint(ax - r / 2, ay - r)]; [a lineToPoint:NSMakePoint(ax + r / 2, ay)]; [a lineToPoint:NSMakePoint(ax - r / 2, ay + r)];
        a.lineWidth = self.small ? 1.5 : 2.5; a.lineCapStyle = NSLineCapStyleRound; [(_f.on && !_f.alone && _f.step == k + 2 ? now : [NSColor.labelColor colorWithAlphaComponent:past ? 0.6 : 0.3]) setStroke]; [a stroke];
    }
}
@end
