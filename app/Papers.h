// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.27: the window "Documents". What is published on GitHub (how to use the
// app, examples, specification, acknowledgments, license) is inside the app and is read here, in the language of the menu. Nothing is loaded
// from a network: the pages are Markdown files in Contents/Resources/docs, drawn by the small reader below. A web link opens in the person's
// own browser, and only after a click.
#pragma once
@protocol GKPapersHost
- (void)openWebPage:(NSURL*)u;
- (void)windowGone:(NSWindow*)w;
- (NSModalResponse)answer:(NSAlert*)a;
@end
namespace papers {
struct Page { NSMutableAttributedString* text = [NSMutableAttributedString new]; NSMutableDictionary<NSString*, NSNumber*>* anchors = [NSMutableDictionary new]; NSMutableArray<NSString*>*links = [NSMutableArray new], *lost = [NSMutableArray new]; int pictures = 0; };
/// A file of the app by the name used in a page, or nil. Never one outside the app.
static NSString* find(NSString* at, NSString* name) {
    if (!name.length || [name hasPrefix:@"/"] || [name containsString:@".."]) return nil;
    for (NSString* d in @[[at stringByAppendingPathComponent:@"docs"], at]) { NSString* p = [d stringByAppendingPathComponent:name]; BOOL dir = NO; if ([[NSFileManager defaultManager] fileExistsAtPath:p isDirectory:&dir] && !dir) return p; }
    return nil;
}
/// The name GitHub gives to a heading, so that the same links work here
static NSString* slug(NSString* t) {
    NSMutableString* s = [NSMutableString new]; NSCharacterSet* ok = NSCharacterSet.alphanumericCharacterSet;
    for (NSUInteger i = 0; i < t.length; ++i) { const unichar c = [t characterAtIndex:i]; if (c == ' ') [s appendString:@"-"]; else if (c == '-' || c == '_' || c == 0x30FC || [ok characterIsMember:c]) [s appendFormat:@"%C", c]; }
    return s.lowercaseString;
}
static const CGFloat kSize = 14, kWide = 680;
class Reader {
    Page& p; NSString* at; NSDictionary* body;
    static NSFont* face(CGFloat z, BOOL bold) { return bold ? [NSFont boldSystemFontOfSize:z] : [NSFont systemFontOfSize:z]; }
    static NSMutableParagraphStyle* para(CGFloat before, CGFloat after) { NSMutableParagraphStyle* s = [NSMutableParagraphStyle new]; s.lineSpacing = 4; s.paragraphSpacingBefore = before; s.paragraphSpacing = after; return s; }
    static NSDictionary* with(NSDictionary* a, NSString* k, id v) { NSMutableDictionary* m = [a mutableCopy]; m[k] = v; return m; }
    static NSDictionary* style(NSDictionary* a, NSParagraphStyle* s) { return with(a, NSParagraphStyleAttributeName, s); }
    void put(NSString* s, NSDictionary* a) { if (s.length) [p.text appendAttributedString:[[NSAttributedString alloc] initWithString:s attributes:a]]; }
    static NSUInteger closing(NSString* s, NSUInteger i, unichar open, unichar shut) {   // s[i] is `open`; the place of its partner
        int deep = 0; for (; i < s.length; ++i) { const unichar c = [s characterAtIndex:i]; if (c == '\\') { ++i; continue; } if (c == open) ++deep; else if (c == shut && --deep == 0) return i; }
        return NSNotFound;
    }
    void picture(NSString* alt, NSString* src, NSDictionary* a) {
        NSString* f = find(at, src); NSImage* i = f ? [[NSImage alloc] initWithContentsOfFile:f] : nil; NSImageRep* r = i.representations.firstObject; if (!r || !r.pixelsWide) { [p.lost addObject:src]; put(alt, a); return; }
        const CGFloat w = MIN(CGFloat(r.pixelsWide), a[NSLinkAttributeName] ? 520 : kWide); i.size = NSMakeSize(w, round(w * r.pixelsHigh / r.pixelsWide)); i.accessibilityDescription = alt;
        NSTextAttachment* t = [NSTextAttachment new]; NSTextAttachmentCell* c = [[NSTextAttachmentCell alloc] initImageCell:i]; c.accessibilityLabel = alt; t.attachmentCell = c;
        NSMutableAttributedString* s = [[NSAttributedString attributedStringWithAttachment:t] mutableCopy]; [s addAttributes:a range:NSMakeRange(0, s.length)]; [p.text appendAttributedString:s]; ++p.pictures;
    }
    NSDictionary* link(NSString* to, NSDictionary* a) {
        [p.links addObject:to]; NSMutableDictionary* m = [a mutableCopy]; const BOOL web = [to hasPrefix:@"https://"];
        m[NSLinkAttributeName] = web ? (id)[NSURL URLWithString:to] ?: @"" : [@"gk:" stringByAppendingString:to]; if (web) m[NSToolTipAttributeName] = to; return m;
    }
    void line(NSString* s, NSDictionary* a) {
        NSMutableString* plain = [NSMutableString new]; auto flush = [&] { put(plain.copy, a); [plain setString:@""]; }; const NSUInteger n = s.length; auto at_ = [&](NSUInteger i) -> unichar { return i < n ? [s characterAtIndex:i] : 0; };
        auto to = [&](NSString* mark, NSUInteger from) { return from >= n ? NSNotFound : [s rangeOfString:mark options:0 range:NSMakeRange(from, n - from)].location; };
        for (NSUInteger i = 0; i < n; ++i) {
            const unichar c = at_(i); NSUInteger e;
            if (c == '\\' && i + 1 < n && ispunct(int(MIN(at_(i + 1), 127)))) { [plain appendFormat:@"%C", at_(++i)]; continue; }
            if (c == '`' && (e = to(@"`", i + 1)) != NSNotFound) { flush(); NSFont* f = a[NSFontAttributeName]; put([s substringWithRange:NSMakeRange(i + 1, e - i - 1)], with(with(a, NSFontAttributeName, older::mono(f.pointSize - 1)), NSBackgroundColorAttributeName, NSColor.windowBackgroundColor)); i = e; continue; }
            if (c == '*' && at_(i + 1) == '*' && (e = to(@"**", i + 2)) != NSNotFound) { flush(); line([s substringWithRange:NSMakeRange(i + 2, e - i - 2)], with(a, NSFontAttributeName, face([a[NSFontAttributeName] pointSize], YES))); i = e + 1; continue; }
            if (c == '*' && at_(i + 1) != ' ' && at_(i + 1) != '*' && (e = to(@"*", i + 1)) != NSNotFound) { flush(); line([s substringWithRange:NSMakeRange(i + 1, e - i - 1)], with(a, NSFontAttributeName, [[NSFontManager sharedFontManager] convertFont:a[NSFontAttributeName] toHaveTrait:NSItalicFontMask])); i = e; continue; }
            if (c == '<' && to(@"<https://", i) == i && (e = to(@">", i)) != NSNotFound) { flush(); NSString* u = [s substringWithRange:NSMakeRange(i + 1, e - i - 1)]; put(u, link(u, a)); i = e; continue; }
            const BOOL pic = c == '!' && at_(i + 1) == '[';
            if (pic || c == '[') {
                const NSUInteger b = i + (pic ? 1 : 0), m = closing(s, b, '[', ']'); e = m != NSNotFound && at_(m + 1) == '(' ? closing(s, m + 1, '(', ')') : NSNotFound;
                if (e != NSNotFound) { flush(); NSString *t = [s substringWithRange:NSMakeRange(b + 1, m - b - 1)], *u = [s substringWithRange:NSMakeRange(m + 2, e - m - 2)]; if (pic) picture(t, u, a); else line(t, link(u, a)); i = e; continue; }
            }
            [plain appendFormat:@"%C", c];
        }
        flush();
    }
    static NSString* trim(NSString* s) { return [s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet]; }
    static NSUInteger indent(NSString* s) { NSUInteger i = 0; while (i < s.length && [s characterAtIndex:i] == ' ') ++i; return i; }
    /// The length of "- " or "12. " at the start of a line, else 0
    static NSUInteger marker(NSString* t) { NSUInteger i = 0; if ([t hasPrefix:@"- "]) return 2; while (i < t.length && isdigit(int(MIN([t characterAtIndex:i], 127)))) ++i; return i && i < 4 && [[t substringFromIndex:i] hasPrefix:@". "] ? i + 2 : 0; }
    /// Lines of one paragraph become one text: a space between Latin words, nothing between Japanese ones, a new line after two spaces
    static void join(NSMutableString* s, NSString* raw) {
        NSString* t = trim(raw); if (s.length && t.length) { const unichar a = [s characterAtIndex:s.length - 1], b = [t characterAtIndex:0]; if (a != 0x2028 && a < 0x2E80 && b < 0x2E80) [s appendString:@" "]; }
        [s appendString:t]; if ([raw hasSuffix:@"  "]) [s appendString:@"\u2028"];
    }
    static NSArray<NSString*>* cells(NSString* l) {
        NSMutableArray* m = [NSMutableArray new]; NSMutableString* c = [NSMutableString new]; NSString* t = trim(l); BOOL code = NO;
        for (NSUInteger i = 1; i < t.length; ++i) { const unichar x = [t characterAtIndex:i]; if (x == '`') code = !code; if (x == '\\' && i + 1 < t.length && [t characterAtIndex:i + 1] == '|') { [c appendString:@"|"]; ++i; } else if (x == '|' && !code) { [m addObject:trim(c)]; [c setString:@""]; } else [c appendFormat:@"%C", x]; }
        return m;
    }
    /// A thin empty line: the margins of text blocks are not kept between neighbours, and two boxes in a row would become one
    void gap() { NSMutableParagraphStyle* q = para(0, 0); q.lineSpacing = 0; put(@"\n", style(with(body, NSFontAttributeName, face(8, NO)), q)); }
    void table(NSArray<NSString*>* rows) {
        NSMutableArray<NSArray<NSString*>*>* all = [NSMutableArray new]; for (NSUInteger i = 0; i < rows.count; ++i) if (i != 1) [all addObject:cells(rows[i])]; const NSUInteger n = all[0].count; if (!n) return;
        std::vector<double> w(n, 0); double sum = 0;   // the columns share the width by how much they have to say
        for (NSArray<NSString*>* r in all) for (NSUInteger k = 0; k < MIN(n, r.count); ++k) { double x = 0; for (NSUInteger i = 0; i < r[k].length; ++i) x += [r[k] characterAtIndex:i] >= 0x2E80 ? 2 : 1; w[k] = MAX(w[k], x); }
        for (double& x : w) sum += x = MIN(MAX(x, 14), 64);
        NSTextTable* t = [NSTextTable new]; t.numberOfColumns = n; t.collapsesBorders = YES; t.layoutAlgorithm = NSTextTableFixedLayoutAlgorithm; [t setContentWidth:100 type:NSTextBlockPercentageValueType];
        for (NSUInteger y = 0; y < all.count; ++y) for (NSUInteger k = 0; k < n; ++k) {
            NSTextTableBlock* b = [[NSTextTableBlock alloc] initWithTable:t startingRow:NSInteger(y) rowSpan:1 startingColumn:NSInteger(k) columnSpan:1]; [b setContentWidth:100 * w[k] / sum type:NSTextBlockPercentageValueType];
            [b setWidth:1 type:NSTextBlockAbsoluteValueType forLayer:NSTextBlockBorder]; [b setBorderColor:NSColor.tertiaryLabelColor]; [b setWidth:6 type:NSTextBlockAbsoluteValueType forLayer:NSTextBlockPadding]; if (!y) b.backgroundColor = NSColor.windowBackgroundColor;
            NSMutableParagraphStyle* s = para(0, 0); s.lineSpacing = 2; s.textBlocks = @[b]; NSDictionary* a = style(with(body, NSFontAttributeName, face(kSize - 1, !y)), s); line(k < all[y].count ? all[y][k] : @"", a); put(@"\n", a);
        }
        gap();
    }
public:
    Reader(Page& page, NSString* resources) : p(page), at(resources) { body = @{NSFontAttributeName: face(kSize, NO), NSForegroundColorAttributeName: NSColor.labelColor, NSParagraphStyleAttributeName: para(0, 10)}; }
    void plain(NSString* s) { put(s, @{NSFontAttributeName: older::mono(12), NSForegroundColorAttributeName: NSColor.labelColor}); }
    void markdown(NSString* md) {
        NSArray<NSString*>* l = [md componentsSeparatedByString:@"\n"]; const NSUInteger n = l.count; auto blank = [&](NSUInteger i) { return i >= n || !trim(l[i]).length; };
        auto starts = [&](NSUInteger i) { NSString* t = trim(l[i]); return [t hasPrefix:@"#"] || [t hasPrefix:@"```"] || [t hasPrefix:@"|"] || [t hasPrefix:@"> "] || marker(t); };
        for (NSUInteger i = 0; i < n;) {
            NSString* t = trim(l[i]); if (!t.length) { ++i; continue; }
            if ([t hasPrefix:@"```"]) {
                NSMutableString* c = [NSMutableString new]; for (++i; i < n && ![trim(l[i]) hasPrefix:@"```"]; ++i) [c appendFormat:@"%@%@", c.length ? @"\u2028" : @"", l[i]]; ++i;
                NSTextBlock* b = [NSTextBlock new]; b.backgroundColor = NSColor.windowBackgroundColor; [b setContentWidth:100 type:NSTextBlockPercentageValueType]; [b setWidth:10 type:NSTextBlockAbsoluteValueType forLayer:NSTextBlockPadding];
                NSMutableParagraphStyle* s = para(0, 0); s.textBlocks = @[b]; [c appendString:@"\n"]; put(c, @{NSFontAttributeName: older::mono(12), NSForegroundColorAttributeName: NSColor.labelColor, NSParagraphStyleAttributeName: s}); gap(); continue;
            }
            if ([t hasPrefix:@"#"]) {
                NSUInteger d = 0; while (d < t.length && [t characterAtIndex:d] == '#') ++d; NSString* h = trim([t substringFromIndex:d]); const CGFloat z[] = {26, 20, 16, 14}; const NSUInteger k = MIN(MAX(d, NSUInteger(1)), NSUInteger(4)) - 1;
                p.anchors[slug(h)] = @(p.text.length); NSDictionary* a = style(with(body, NSFontAttributeName, face(z[k], YES)), para(p.text.length ? z[k] : 0, 8)); line(h, a); put(@"\n", a); ++i; continue;
            }
            if ([t hasPrefix:@"|"]) { NSMutableArray* r = [NSMutableArray new]; for (; i < n && [trim(l[i]) hasPrefix:@"|"]; ++i) [r addObject:l[i]]; if (r.count > 1) table(r); continue; }
            NSMutableString* s = [NSMutableString new];
            if ([t hasPrefix:@"> "]) {
                for (; i < n && [trim(l[i]) hasPrefix:@">"]; ++i) join(s, [trim(l[i]) substringFromIndex:1]); NSTextBlock* b = [NSTextBlock new]; [b setContentWidth:100 type:NSTextBlockPercentageValueType]; [b setBorderColor:NSColor.systemOrangeColor]; [b setWidth:4 type:NSTextBlockAbsoluteValueType forLayer:NSTextBlockBorder edge:NSMinXEdge];
                [b setWidth:10 type:NSTextBlockAbsoluteValueType forLayer:NSTextBlockPadding]; NSMutableParagraphStyle* q = para(0, 0); q.textBlocks = @[b]; NSDictionary* a = style(body, q); line(s, a); put(@"\n", a); gap(); continue;
            }
            if (const NSUInteger m = marker(t)) {
                const CGFloat in = 10 + 20 * CGFloat(indent(l[i]) / 2); NSString* mark = [t hasPrefix:@"-"] ? @"•" : [t substringToIndex:m - 1]; join(s, [l[i] substringFromIndex:indent(l[i]) + m]);
                for (++i; !blank(i) && indent(l[i]) >= 2 && !starts(i); ++i) join(s, l[i]);
                NSMutableParagraphStyle* q = para(0, blank(i) ? 12 : 5); const CGFloat text = in + (m > 2 ? 26 : 16); q.firstLineHeadIndent = in; q.headIndent = text; q.tabStops = @[[[NSTextTab alloc] initWithTextAlignment:NSTextAlignmentLeft location:text options:@{}]]; NSDictionary* a = style(body, q); put([mark stringByAppendingString:@"\t"], a); line(s, a); put(@"\n", a); continue;
            }
            for (join(s, l[i]), ++i; !blank(i) && !starts(i); ++i) join(s, l[i]);
            line(s, body); put(@"\n", body);
        }
    }
};
static BOOL isPage(NSString* name) { return [name.pathExtension isEqualToString:@"md"]; }
static BOOL read(NSString* at, NSString* name, Page& p) {
    NSString* f = find(at, name); NSString* s = f ? [NSString stringWithContentsOfFile:f encoding:NSUTF8StringEncoding error:nil] : nil; if (!s) return NO;
    Reader r(p, at); if (isPage(name)) r.markdown(s); else r.plain(s); return YES;
}
/// The five pages of the window, in the language of the menu
static NSArray<NSString*>* names() { NSMutableArray* m = [NSMutableArray new]; for (NSString* n in @[@"START", @"EXAMPLES", @"SPECIFICATION", @"ACKNOWLEDGMENTS", @"TERMS"]) [m addObject:[n stringByAppendingString:english() ? @".md" : @".ja.md"]]; return m; }
}
@interface GKPapers : NSObject <NSWindowDelegate, NSTextViewDelegate>
@property (weak) id<GKPapersHost> host; @property (copy) NSString *at, *now; @property (strong) NSWindow* window; @property (strong) NSSegmentedControl* pick; @property (strong) NSButton *back, *save, *site; @property (strong) NSScrollView* box; @property (strong) NSTextView* text;
@property (strong) NSMutableArray<NSArray*>* past; @property (strong) NSDictionary<NSString*, NSNumber*>* anchors;
@end
@implementation GKPapers
- (void)go:(NSString*)anchor { NSNumber* k = self.anchors[anchor]; if (k) [self scrollTo:[self topOf:k.unsignedIntegerValue]]; }
- (CGFloat)topOf:(NSUInteger)k {
    NSLayoutManager* m = self.text.layoutManager; if (k >= self.text.textStorage.length) return 0; [m ensureLayoutForTextContainer:self.text.textContainer];
    return NSMinY([m boundingRectForGlyphRange:[m glyphRangeForCharacterRange:NSMakeRange(k, 1) actualCharacterRange:nil] inTextContainer:self.text.textContainer]) + self.text.textContainerOrigin.y - 12;
}
- (void)scrollTo:(CGFloat)y { [self.text.layoutManager ensureLayoutForTextContainer:self.text.textContainer]; [self.text sizeToFit]; NSClipView* c = self.box.contentView; [c scrollToPoint:NSMakePoint(0, MAX(0, MIN(y, NSHeight(self.text.frame) - NSHeight(c.bounds))))]; [self.box reflectScrolledClipView:c]; }
/// NO when there is no such file in the app
- (BOOL)open:(NSString*)name anchor:(NSString*)anchor {
    if (![name isEqualToString:self.now]) {
        papers::Page p; if (!papers::read(self.at, name, p)) return NO; self.now = name; self.anchors = p.anchors; [self.text.textStorage setAttributedString:p.text]; [self.text setSelectedRange:NSMakeRange(0, 0)];
    }
    const NSUInteger k = [papers::names() indexOfObject:name]; if (k != NSNotFound) self.pick.selectedSegment = NSInteger(k); else if (![name.pathExtension isEqualToString:@"md"] && [name containsString:@"/"]) self.pick.selectedSegment = 1; else self.pick.selectedSegment = 4;
    self.window.title = [T(@"GohanKuuda：説明と資料") stringByAppendingString:k == NSNotFound ? [NSString stringWithFormat:T(@"（%@）"), name.lastPathComponent] : @""]; self.back.enabled = self.past.count > 0; self.save.enabled = YES;
    if (anchor.length) [self go:anchor]; else [self scrollTo:0];
    return YES;
}
- (void)note { if (self.now) { if (self.past.count > 50) [self.past removeObjectAtIndex:0]; [self.past addObject:@[self.now, @(NSMinY(self.box.contentView.bounds))]]; } }
- (void)picked { NSArray* n = papers::names(); const NSInteger k = self.pick.selectedSegment; if (k < 0 || k >= NSInteger(n.count)) return; if (![n[NSUInteger(k)] isEqualToString:self.now]) [self note]; [self open:n[NSUInteger(k)] anchor:nil]; }
- (void)goBack { NSArray* a = self.past.lastObject; if (!a) return; [self.past removeLastObject]; if ([self open:a[0] anchor:nil]) [self scrollTo:[a[1] doubleValue]]; }
- (void)goSite { [self.host openWebPage:[NSURL URLWithString:@"https://github.com/xledx/GohanKuuda"]]; }
- (BOOL)textView:(NSTextView*)v clickedOnLink:(id)link atIndex:(NSUInteger)i {
    if ([link isKindOfClass:NSURL.class]) { if ([[link scheme] isEqualToString:@"https"]) [self.host openWebPage:link]; return YES; }
    if (![link isKindOfClass:NSString.class] || ![link hasPrefix:@"gk:"]) return YES;
    NSString* to = [link substringFromIndex:3]; const NSRange h = [to rangeOfString:@"#"]; NSString *name = h.length ? [to substringToIndex:h.location] : to, *anchor = h.length ? [to substringFromIndex:NSMaxRange(h)] : nil;
    [self note]; if (![self open:name.length ? name : self.now anchor:anchor]) [self.past removeLastObject]; return YES;
}
/// nil when it was saved, else why not. A file of that name is replaced only after the new one is there.
- (NSString*)saveTo:(NSURL*)u {
    NSError* e = nil; NSString* f = papers::find(self.at, self.now); NSData* d = f ? [NSData dataWithContentsOfFile:f options:0 error:&e] : nil; return d && [d writeToURL:u options:NSDataWritingAtomic error:&e] ? nil : e.localizedDescription ?: @"?";
}
- (void)saveIt {
    NSSavePanel* s = [NSSavePanel savePanel]; s.nameFieldStringValue = self.now.lastPathComponent; s.canCreateDirectories = YES; s.extensionHidden = NO; if ([s runModal] != NSModalResponseOK || !s.URL) return;
    if (NSString* why = [self saveTo:s.URL]) { NSAlert* a = [NSAlert new]; a.messageText = T(@"保存できませんでした"); a.informativeText = why; [self.host answer:a]; }
}
/// After the language was changed: the same page in the other language
- (void)rebuild {
    if (!self.window) return; NSArray* l = @[T(@"はじめに"), T(@"計算例と映像"), T(@"仕様書"), T(@"謝辞"), T(@"使用条件")]; for (NSUInteger k = 0; k < l.count; ++k) [self.pick setLabel:l[k] forSegment:NSInteger(k)];
    self.back.title = T(@"戻る"); self.save.title = T(@"この文書を保存…"); self.site.title = T(@"GitHub のページを開く"); self.site.toolTip = T(@"いつものブラウザーで開きます"); const NSInteger k = MAX(self.pick.selectedSegment, 0);
    if (!self.now || ![papers::names() containsObject:self.now]) { self.past = [NSMutableArray new]; NSString* n = papers::names()[NSUInteger(k)]; if (![self open:n anchor:nil]) { self.text.string = T(@"文書が見つかりません。アプリを入れ直してください。"); self.window.title = T(@"GohanKuuda：説明と資料"); self.back.enabled = self.save.enabled = NO; } }
}
- (void)show {
    if (!self.window) {
        self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 840, 760) styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable backing:NSBackingStoreBuffered defer:YES];
        self.window.releasedWhenClosed = NO; self.window.minSize = NSMakeSize(800, 480); self.window.delegate = self; self.past = [NSMutableArray new];
        self.pick = [NSSegmentedControl segmentedControlWithLabels:@[@"", @"", @"", @"", @""] trackingMode:NSSegmentSwitchTrackingSelectOne target:self action:@selector(picked)]; self.pick.selectedSegment = 0;
        self.back = [NSButton buttonWithTitle:@"" target:self action:@selector(goBack)]; self.save = [NSButton buttonWithTitle:@"" target:self action:@selector(saveIt)]; self.site = [NSButton buttonWithTitle:@"" target:self action:@selector(goSite)];
        self.box = older::textBox(); self.text = self.box.documentView; (void)self.text.layoutManager;   // tables need the older layout; asking for it chooses it
        self.text.editable = NO; self.text.selectable = YES; self.text.richText = YES; self.text.importsGraphics = YES; self.text.textContainerInset = NSMakeSize(28, 22); self.text.delegate = self; self.text.usesFindBar = YES; self.text.incrementalSearchingEnabled = YES; self.text.displaysLinkToolTips = NO; self.text.backgroundColor = NSColor.textBackgroundColor; self.box.borderType = NSLineBorder;
        NSView* c = self.window.contentView; for (NSView* v in @[self.back, self.pick, self.box, self.save, self.site]) { v.translatesAutoresizingMaskIntoConstraints = NO; [c addSubview:v]; }
        [NSLayoutConstraint activateConstraints:@[[self.back.leadingAnchor constraintEqualToAnchor:c.leadingAnchor constant:18], [self.back.centerYAnchor constraintEqualToAnchor:self.pick.centerYAnchor], [self.pick.topAnchor constraintEqualToAnchor:c.topAnchor constant:14], [self.pick.centerXAnchor constraintEqualToAnchor:c.centerXAnchor], [self.pick.leadingAnchor constraintGreaterThanOrEqualToAnchor:self.back.trailingAnchor constant:12],
            [self.box.topAnchor constraintEqualToAnchor:self.pick.bottomAnchor constant:12], [self.box.leadingAnchor constraintEqualToAnchor:c.leadingAnchor constant:18], [self.box.trailingAnchor constraintEqualToAnchor:c.trailingAnchor constant:-18], [self.box.bottomAnchor constraintEqualToAnchor:self.save.topAnchor constant:-12],
            [self.save.leadingAnchor constraintEqualToAnchor:c.leadingAnchor constant:18], [self.save.bottomAnchor constraintEqualToAnchor:c.bottomAnchor constant:-16], [self.site.trailingAnchor constraintEqualToAnchor:c.trailingAnchor constant:-18], [self.site.centerYAnchor constraintEqualToAnchor:self.save.centerYAnchor]]];
        [self.window center]; [c layoutSubtreeIfNeeded];
    }
    [self rebuild]; NSApp.activationPolicy = NSApplicationActivationPolicyRegular; [NSApp activateIgnoringOtherApps:YES]; [self.window makeKeyAndOrderFront:nil];
}
- (void)windowWillClose:(NSNotification*)n { [self.host windowGone:self.window]; }
@end
