// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.20: the moving picture and the speed that sample_stars.cu shows while it runs. The program writes live.raw in its working folder (a header
// of 256 bytes and two pictures in turn); it is only read here, and every number in it is checked before it is used.
#pragma once
#include <cmath>
#import <QuartzCore/QuartzCore.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
struct LiveHead { char magic[8]; uint32_t w, h, slot, stars; uint64_t seq, pulls; double seconds, length, rate, busy; };
static_assert(sizeof(LiveHead) == 72, "the header of live.raw");
/// The newest frame after number seq, or nil. out and seq are set only with a frame.
static id liveFrame(NSString* path, uint64_t& seq, LiveHead& out) {
    const int f = open(path.fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC); if (f < 0) return nil;
    LiveHead a, b; struct stat st; NSMutableData* d = nil; bool ok = fstat(f, &st) == 0 && S_ISREG(st.st_mode) && pread(f, &a, sizeof a, 0) == ssize_t(sizeof a) && !memcmp(a.magic, "GKLIVE01", 8);
    ok = ok && a.w >= 16 && a.w <= 4096 && a.h >= 16 && a.h <= 4096 && a.slot < 2 && a.seq && a.seq != seq; for (double v : {a.seconds, a.length, a.rate, a.busy}) ok = ok && std::isfinite(v) && v >= 0 && v < 1e18;
    if (ok) {
        const size_t size = size_t(a.w) * a.h * 4; d = [NSMutableData dataWithLength:size];
        ok = d && pread(f, d.mutableBytes, size, off_t(256 + a.slot * size)) == ssize_t(size) && pread(f, &b, sizeof b, 0) == ssize_t(sizeof b) && b.seq == a.seq;   // else the program is already writing here again
    }
    close(f); if (!ok) return nil;
    CGDataProviderRef p = CGDataProviderCreateWithCFData((__bridge CFDataRef)d); CGColorSpaceRef c = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGImageRef i = CGImageCreate(a.w, a.h, 8, 32, a.w * 4, c, kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst, p, nullptr, false, kCGRenderingIntentDefault);
    CGColorSpaceRelease(c); CGDataProviderRelease(p); if (!i) return nil;
    seq = a.seq; out = a; return CFBridgingRelease(i);
}
/// 9.8 億, 6,711 万 (or 980 million)
static NSString* countText(double v) {
    auto f = [](NSString* form, double x) { NSNumberFormatter* n = [NSNumberFormatter new]; n.numberStyle = NSNumberFormatterDecimalStyle; n.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; n.usesGroupingSeparator = YES; n.groupingSeparator = @","; n.groupingSize = 3; n.maximumFractionDigits = n.minimumFractionDigits = x < 10 ? 1 : 0; return [NSString stringWithFormat:form, [n stringFromNumber:@(x)]]; };
    if (english()) return v >= 1e12 ? f(@"%@ trillion ", v / 1e12) : v >= 1e9 ? f(@"%@ billion ", v / 1e9) : v >= 1e6 ? f(@"%@ million ", v / 1e6) : [NSString stringWithFormat:@"%.0f ", v];
    return v >= 1e12 ? f(@"%@ 兆", v / 1e12) : v >= 1e8 ? f(@"%@ 億", v / 1e8) : v >= 1e4 ? f(@"%@ 万", v / 1e4) : [NSString stringWithFormat:@"%.0f ", v];
}
@interface GKLive : NSView - (void)put:(id)image; @property (readonly) BOOL filled; @end
@implementation GKLive
- (instancetype)initWithFrame:(NSRect)r { if ((self = [super initWithFrame:r])) { self.layer = [CALayer layer]; self.wantsLayer = YES; self.layer.backgroundColor = CGColorGetConstantColor(kCGColorBlack); self.layer.contentsGravity = kCAGravityResizeAspect; self.layer.cornerRadius = 8; self.layer.masksToBounds = YES; } return self; }
- (void)put:(id)image { [CATransaction begin]; [CATransaction setDisableActions:YES]; self.layer.contents = image; [CATransaction commit]; }
- (BOOL)filled { return self.layer.contents != nil; }
@end
/// The measured speed of the GPU and of the CPU, one above the other
@interface GKMeter : NSView @property double gpu, cpu; @property int now; @end   // now: 1 the GPU runs, 2 the CPU
@implementation GKMeter
- (BOOL)isFlipped { return YES; }
- (NSSize)intrinsicContentSize { return NSMakeSize(NSViewNoIntrinsicMetric, 52); }
- (void)drawRect:(NSRect)dirty {
    const double most = std::max(self.gpu, self.cpu); NSDictionary* a = @{NSFontAttributeName: [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightMedium], NSForegroundColorAttributeName: NSColor.labelColor};
    for (int k = 0; k < 2; ++k) {
        const double v = k ? self.cpu : self.gpu, y = k * 27; const CGFloat room = self.bounds.size.width - 46 - 150; const BOOL on = self.now == k + 1;
        [(k ? @"CPU" : @"GPU") drawAtPoint:NSMakePoint(0, y + 3) withAttributes:a]; [[NSColor.labelColor colorWithAlphaComponent:0.08] setFill]; [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(46, y + 2, room, 20) xRadius:5 yRadius:5] fill];
        if (v > 0 && most > 0) { [[(k ? NSColor.systemBlueColor : NSColor.systemGreenColor) colorWithAlphaComponent:on ? 1 : 0.55] setFill]; [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(46, y + 2, std::max<CGFloat>(6, room * v / most), 20) xRadius:5 yRadius:5] fill]; }
        [(v > 0 ? [NSString stringWithFormat:T(@"毎秒 %@回"), countText(v)] : on ? T(@"計測中") : T(@"まだ計測していません")) drawAtPoint:NSMakePoint(46 + room + 10, y + 3) withAttributes:a];
    }
}
@end
