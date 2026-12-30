// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Keeps a test program out of the Dock. A test is a single file without a bundle, so the Dock would show a terminal icon for it when it
// becomes a regular app. The real policy stays "accessory"; the one the app asks for is remembered and given back, so tests can check it.
#pragma once
#import <Cocoa/Cocoa.h>
#import <objc/runtime.h>
static void keepOutOfDock() {
    static NSApplicationActivationPolicy said = NSApplicationActivationPolicyAccessory; [NSApplication sharedApplication]; [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    method_setImplementation(class_getInstanceMethod(NSApplication.class, @selector(setActivationPolicy:)), imp_implementationWithBlock(^BOOL(id me, NSApplicationActivationPolicy p) { said = p; return YES; }));
    method_setImplementation(class_getInstanceMethod(NSApplication.class, @selector(activationPolicy)), imp_implementationWithBlock(^NSApplicationActivationPolicy(id me) { return said; }));
}
