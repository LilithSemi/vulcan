//! Calls with more than eight float arguments, executed on qemu-riscv64. lp64d gives a float that
//! finds no free fa register to the integer convention: the next free a-register as its bit
//! pattern, else the next 8-byte stack slot. Each callee folds its parameters in order into one
//! integer, so a parameter read from the wrong place changes the result.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const object = @import("../object.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;

const Kind = enum { f32, f64, i64 };

/// Garbage for the upper half of an f32 in an a-register or stack slot. lp64d leaves those bits
/// undefined, so the callee must ignore them.
const f32_upper_garbage: u64 = 0xdead_beef_0000_0000;

const max_params = 24;

fn paramValue(index: usize) i64 {
    return 100 + 7 * @as(i64, @intCast(index));
}

fn typeOf(func: *Function, kind: Kind) !ir.types.Type {
    return switch (kind) {
        .f32 => func.types.intern(.{ .float = .f32 }),
        .f64 => func.types.intern(.{ .float = .f64 }),
        .i64 => func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
    };
}

/// The result of `buildFold` for parameter values `values`: `acc = acc * 31 + v` in order.
fn expectedFold(values: []const i64) i64 {
    var acc: i64 = 0;
    for (values) |v| acc = acc *% 31 +% v;
    return acc;
}

/// A callee that converts each float parameter to i64 and folds all parameters in order. The
/// backend converts floats only to and from i32, so the conversion goes through i32.
fn buildFold(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try typeOf(&func, .i64);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const block = try func.appendBlock();
    var params: [max_params]Value = undefined;
    for (kinds, 0..) |kind, i| params[i] = try func.appendBlockParam(block, try typeOf(&func, kind));
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, i64_t, .{ .iconst = 0 });
    for (kinds, 0..) |kind, i| {
        const v = if (kind == .i64) params[i] else blk: {
            const word = try func.appendInst(block, i32_t, .{ .convert = .{ .value = params[i] } });
            break :blk try func.appendInst(block, i64_t, .{ .convert = .{ .value = word } });
        };
        const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = v } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

/// A caller with no parameters that passes `paramValue(i)` as argument `i` to `callee`.
fn buildConstCaller(allocator: std.mem.Allocator, kinds: []const Kind, callee: []const u8) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try typeOf(&func, .i64);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const block = try func.appendBlock();
    var args: [max_params]Value = undefined;
    for (kinds, 0..) |kind, i| {
        args[i] = if (kind == .i64)
            try func.appendInst(block, i64_t, .{ .iconst = paramValue(i) })
        else blk: {
            const word = try func.appendInst(block, i32_t, .{ .iconst = paramValue(i) });
            break :blk try func.appendInst(block, try typeOf(&func, kind), .{ .convert = .{ .value = word } });
        };
    }
    const result = try func.appendCall(block, i64_t, callee, args[0..kinds.len]);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

/// A function that takes `kinds` and calls "callee" with its parameters in reverse order, so each
/// argument source sits in another argument's register.
fn buildReverseForwarder(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try typeOf(&func, .i64);
    const block = try func.appendBlock();
    var params: [max_params]Value = undefined;
    for (kinds, 0..) |kind, i| params[i] = try func.appendBlockParam(block, try typeOf(&func, kind));
    var args: [max_params]Value = undefined;
    for (0..kinds.len) |i| args[i] = params[kinds.len - 1 - i];
    const result = try func.appendCall(block, i64_t, "callee", args[0..kinds.len]);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

fn argBits(kind: Kind, value: i64, in_fa: bool) u64 {
    return switch (kind) {
        .f32 => blk: {
            const bits: u64 = @as(u32, @bitCast(@as(f32, @floatFromInt(value))));
            break :blk if (in_fa) bits else bits | f32_upper_garbage;
        },
        .f64 => @bitCast(@as(f64, @floatFromInt(value))),
        .i64 => @bitCast(value),
    };
}

/// A hand-written lp64d caller: place `paramValue(i)` per the psABI, call the function placed right
/// after this code, and return its a0. The jal is at the returned index.
fn buildNativeCaller(allocator: std.mem.Allocator, words: *std.ArrayList(u32), kinds: []const Kind) !usize {
    var stack: [max_params]u64 = undefined;
    var stack_count: usize = 0;
    var fa_count: usize = 0;
    var a_count: usize = 0;
    // Count the stack slots first, to size the frame.
    for (kinds) |kind| {
        if (kind != .i64 and fa_count < 8) {
            fa_count += 1;
        } else if (a_count < 8) {
            a_count += 1;
        } else {
            stack_count += 1;
        }
    }
    const frame: i12 = @intCast(std.mem.alignForward(usize, stack_count * 8 + 8, 16));
    try words.append(allocator, encode.addi(.x2, .x2, -frame));
    try words.append(allocator, encode.sd(.x1, .x2, frame - 8));

    fa_count = 0;
    a_count = 0;
    stack_count = 0;
    for (kinds, 0..) |kind, i| {
        const value = paramValue(i);
        if (kind != .i64 and fa_count < 8) {
            try harness.loadImm64Into(allocator, words, .x5, .x6, argBits(kind, value, true));
            const fa: encode.FReg = @fromBackingInt(@as(u5, @intCast(10 + fa_count)));
            try words.append(allocator, if (kind == .f64) encode.fmv_d_x(fa, .x5) else encode.fmv_w_x(fa, .x5));
            fa_count += 1;
        } else if (a_count < 8) {
            const a: encode.Reg = @fromBackingInt(@as(u5, @intCast(10 + a_count)));
            try harness.loadImm64Into(allocator, words, a, .x5, argBits(kind, value, false));
            a_count += 1;
        } else {
            stack[stack_count] = argBits(kind, value, false);
            try harness.loadImm64Into(allocator, words, .x5, .x6, stack[stack_count]);
            try words.append(allocator, encode.sd(.x5, .x2, @intCast(stack_count * 8)));
            stack_count += 1;
        }
    }
    const call_index = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    try words.append(allocator, encode.ld(.x1, .x2, frame - 8));
    try words.append(allocator, encode.addi(.x2, .x2, frame));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    return call_index;
}

/// Run `native caller -> callee` where `callee` is compiled by Vulcan, and return a0.
fn runNativeCall(allocator: std.mem.Allocator, kinds: []const Kind, callee: *Function) !i64 {
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    const call_index = try buildNativeCaller(allocator, &words, kinds);
    var callee_words = try harness.compileFunc(allocator, callee);
    defer callee_words.deinit(allocator);
    const offset: i21 = @intCast((words.items.len - call_index) * 4);
    words.items[call_index] = encode.jal(.x1, offset);
    try words.appendSlice(allocator, callee_words.items);
    return harness.runCode(std.testing.io, allocator, words.items, &.{}, harness.qemu_user);
}

fn paramValues(buffer: *[max_params]i64, count: usize) []const i64 {
    for (buffer[0..count], 0..) |*v, i| v.* = paramValue(i);
    return buffer[0..count];
}

/// Native caller into a Vulcan callee, then a Vulcan caller into the same callee.
fn checkKinds(kinds: []const Kind) !void {
    const allocator = std.testing.allocator;
    var buffer: [max_params]i64 = undefined;
    const want = expectedFold(paramValues(&buffer, kinds.len));

    var callee = try buildFold(allocator, kinds);
    defer callee.deinit();
    try std.testing.expectEqual(want, try runNativeCall(allocator, kinds, &callee));

    var linked_callee = try buildFold(allocator, kinds);
    defer linked_callee.deinit();
    var caller = try buildConstCaller(allocator, kinds, "callee");
    defer caller.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "caller", &caller);
    try module.addFunction(allocator, "callee", &linked_callee);
    try std.testing.expectEqual(want, try harness.runModule(std.testing.io, allocator, &module, &.{}, harness.qemu_user));
}

/// Native caller into a Vulcan forwarder that calls a Vulcan callee with the arguments reversed.
fn checkReverseForward(kinds: []const Kind) !void {
    const allocator = std.testing.allocator;
    var reversed: [max_params]Kind = undefined;
    var values: [max_params]i64 = undefined;
    for (0..kinds.len) |i| {
        reversed[i] = kinds[kinds.len - 1 - i];
        values[i] = paramValue(kinds.len - 1 - i);
    }
    const want = expectedFold(values[0..kinds.len]);

    var forwarder = try buildReverseForwarder(allocator, kinds);
    defer forwarder.deinit();
    var callee = try buildFold(allocator, reversed[0..kinds.len]);
    defer callee.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "forwarder", &forwarder);
    try module.addFunction(allocator, "callee", &callee);
    var linked = try link.compileModule(allocator, &module);
    defer linked.deinit(allocator);

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    const call_index = try buildNativeCaller(allocator, &words, kinds);
    const offset: i21 = @intCast((words.items.len - call_index) * 4);
    words.items[call_index] = encode.jal(.x1, offset);
    try words.appendSlice(allocator, linked.code);
    try std.testing.expectEqual(want, try harness.runCode(std.testing.io, allocator, words.items, &.{}, harness.qemu_user));
}

/// Where a native probe reads one argument from.
const Probe = union(enum) { fa: u5, a: u5, stack: u8 };

/// Run a Vulcan caller that passes `paramValue(i)` per `kinds` to a hand-written probe, which
/// returns the raw 64 bits found at `probe`.
fn runProbe(allocator: std.mem.Allocator, kinds: []const Kind, probe: Probe) !u64 {
    var caller = try buildConstCaller(allocator, kinds, "probe");
    defer caller.deinit();
    var compiled = try isel.compileFunction(allocator, &caller, .{});
    defer compiled.deinit(allocator);

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    try words.appendSlice(allocator, compiled.code);
    const probe_index = words.items.len;
    try words.append(allocator, switch (probe) {
        .fa => |i| encode.fmv_x_d(.x10, @fromBackingInt(10 + i)),
        .a => |i| encode.addi(.x10, @fromBackingInt(10 + i), 0),
        .stack => |i| encode.ld(.x10, .x2, @as(i12, i) * 8),
    });
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    var patched: usize = 0;
    for (compiled.relocs) |r| {
        if (r.kind != .call) continue;
        try std.testing.expectEqualStrings("probe", r.symbol);
        const offset: i21 = @intCast((@as(i64, @intCast(probe_index)) - @as(i64, @intCast(r.offset))) * 4);
        words.items[r.offset] = encode.jal(.x1, offset);
        patched += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), patched);
    return @bitCast(try harness.runCode(std.testing.io, allocator, words.items, &.{}, harness.qemu_user));
}

/// Check that every argument of a Vulcan call lands where the psABI puts it.
fn checkCallerPlacement(kinds: []const Kind) !void {
    const allocator = std.testing.allocator;
    var fa_count: u5 = 0;
    var a_count: u5 = 0;
    var stack_count: u8 = 0;
    for (kinds, 0..) |kind, i| {
        const probe: Probe = if (kind != .i64 and fa_count < 8) blk: {
            fa_count += 1;
            break :blk .{ .fa = fa_count - 1 };
        } else if (a_count < 8) blk: {
            a_count += 1;
            break :blk .{ .a = a_count - 1 };
        } else blk: {
            stack_count += 1;
            break :blk .{ .stack = stack_count - 1 };
        };
        const got = runProbe(allocator, kinds, probe) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const want = argBits(kind, paramValue(i), true);
        // The upper half of an f32 outside an fa register is undefined, and inside one it is the
        // NaN box.
        if (kind == .f32) {
            try std.testing.expectEqual(@as(u32, @truncate(want)), @as(u32, @truncate(got)));
            if (probe == .fa) try std.testing.expectEqual(@as(u32, 0xffff_ffff), @as(u32, @truncate(got >> 32)));
        } else {
            try std.testing.expectEqual(want, got);
        }
    }
}

fn repeat(comptime kind: Kind, comptime count: usize) [count]Kind {
    return @splat(kind);
}

const ten_f32 = repeat(.f32, 10);
const twelve_f32 = repeat(.f32, 12);
const nine_f64 = repeat(.f64, 9);
const eight_f32 = repeat(.f32, 8);
/// Eight floats fill fa0..fa7, then floats and ints share a0..a7 and the stack in order.
const mixed = [_]Kind{
    .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32,
    .i64, .i64, .i64, .i64, .i64, .i64, .f32, .i64,
    .f32, .i64, .f64, .i64,
};
/// Ints interleaved with exactly eight floats: every float has an fa register.
const eight_interleaved = [_]Kind{ .i64, .f32, .i64, .f32, .f32, .i64, .f32, .f32, .i64, .f32, .f32, .i64, .f32 };
/// Ints interleaved with nine floats: the ninth float takes the next free a-register (a4).
const nine_interleaved = [_]Kind{ .i64, .f32, .i64, .f32, .f32, .i64, .f32, .f32, .i64, .f32, .f32, .f32, .f32, .i64 };
/// Nine floats after eight ints: the ninth float goes on the stack.
const nine_after_ints = [_]Kind{ .i64, .i64, .i64, .i64, .i64, .i64, .i64, .i64, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32 };

test "a callee with 10 f32 params reads the 9th and 10th from a0 and a1" {
    try checkKinds(&ten_f32);
}

test "a callee with 12 f32 params reads the 9th to 12th from a0 to a3" {
    try checkKinds(&twelve_f32);
}

test "a callee with 9 f64 params reads the 9th from a0" {
    try checkKinds(&nine_f64);
}

test "a callee with 8 f32 params and interleaved ints keeps every float in fa" {
    try checkKinds(&eight_f32);
    try checkKinds(&eight_interleaved);
}

test "a callee with 9 f32 params and interleaved ints reads the 9th float from an a-register" {
    try checkKinds(&nine_interleaved);
}

test "a callee reads late floats and ints from a-registers and the stack in argument order" {
    try checkKinds(&nine_after_ints);
    try checkKinds(&mixed);
}

test "a forwarder that reverses 8 f32 args swaps the fa registers in parallel" {
    try checkReverseForward(&eight_f32);
}

test "a forwarder that reverses 12 f32 args passes each to the right place" {
    try checkReverseForward(&twelve_f32);
}

test "a forwarder that reverses 9 floats and interleaved ints passes each to the right place" {
    try checkReverseForward(&nine_interleaved);
}

test "a forwarder that reverses floats and ints from registers and the stack passes each to the right place" {
    try checkReverseForward(&mixed);
}

test "a Vulcan caller places more than 8 float args where the psABI puts them" {
    try checkCallerPlacement(&twelve_f32);
    try checkCallerPlacement(&nine_interleaved);
    try checkCallerPlacement(&nine_after_ints);
    try checkCallerPlacement(&mixed);
}

test "a function with 12 f32 params compiles" {
    const allocator = std.testing.allocator;
    var func = try buildFold(allocator, &twelve_f32);
    defer func.deinit();
    var compiled = try isel.compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);
    try std.testing.expect(compiled.code.len != 0);
}

fn buildVectorReturn(allocator: std.mem.Allocator) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    const v = try func.appendBlockParam(block, v4);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(v) });
    return func;
}

test "a vector return fails the compile without a leak or double free" {
    const allocator = std.testing.allocator;
    var func = try buildVectorReturn(allocator);
    defer func.deinit();
    try std.testing.expectError(error.Unsupported, isel.compileFunction(allocator, &func, .{}));

    var good = try buildFold(allocator, &twelve_f32);
    defer good.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "good", &good);
    try module.addFunction(allocator, "bad", &func);
    try std.testing.expectError(error.Unsupported, link.compileModule(allocator, &module));
    try std.testing.expectError(error.Unsupported, object.writeModule(allocator, &module));
}

test "a vector return fails the compile under allocation failure at every point" {
    var func = try buildVectorReturn(std.testing.allocator);
    defer func.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, compileExpectUnsupported, .{&func});
}

/// A function with one <8 x f32> param. Only a 16-byte vector param has a calling convention here.
fn buildWideVectorParam(allocator: std.mem.Allocator) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } });
    const block = try func.appendBlock();
    _ = try func.appendBlockParam(block, v8);
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });
    return func;
}

test "an unsupported vector param fails the compile under allocation failure at every point" {
    var func = try buildWideVectorParam(std.testing.allocator);
    defer func.deinit();
    try std.testing.expectError(error.Unsupported, isel.compileFunction(std.testing.allocator, &func, .{}));
    try std.testing.checkAllAllocationFailures(std.testing.allocator, compileExpectUnsupported, .{&func});
}

fn compileExpectUnsupported(allocator: std.mem.Allocator, func: *Function) !void {
    if (isel.compileFunction(allocator, func, .{})) |compiled| {
        var owned = compiled;
        owned.deinit(allocator);
        return error.TestUnexpectedResult;
    } else |e| switch (e) {
        error.Unsupported => {},
        error.OutOfMemory => return error.OutOfMemory,
    }
}

test "a function with 12 f32 params compiles under allocation failure at every point" {
    var func = try buildFold(std.testing.allocator, &twelve_f32);
    defer func.deinit();
    try checkEveryFailure(std.testing.allocator, &func);
}

/// Like `std.testing.checkAllAllocationFailures`, and it prints what went wrong.
fn checkEveryFailure(backing: std.mem.Allocator, func: *Function) !void {
    var counting = std.testing.FailingAllocator.init(backing, .{ .resize_fail_index = 0 });
    try compileAndFree(counting.allocator(), func);
    const needed = counting.alloc_index;
    for (0..needed) |fail_index| {
        var failing = std.testing.FailingAllocator.init(backing, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        if (compileAndFree(failing.allocator(), func)) |_| {
            std.debug.print("fail index {d} of {d}: compile succeeded, induced failure {}, allocations {d}\n", .{ fail_index, needed, failing.has_induced_failure, failing.alloc_index });
            return error.UnexpectedSuccess;
        } else |err| {
            if (err != error.OutOfMemory) {
                std.debug.print("fail index {d} of {d}: error {s}\n", .{ fail_index, needed, @errorName(err) });
                return err;
            }
            if (failing.allocated_bytes != failing.freed_bytes) {
                std.debug.print("fail index {d} of {d}: leaked {d} bytes\n", .{ fail_index, needed, failing.allocated_bytes - failing.freed_bytes });
                return error.MemoryLeakDetected;
            }
        }
    }
}

fn compileAndFree(allocator: std.mem.Allocator, func: *Function) !void {
    var compiled = try isel.compileFunction(allocator, func, .{});
    compiled.deinit(allocator);
}

test "linking a module with a 12 f32 param call frees everything under allocation failure" {
    const allocator = std.testing.allocator;
    var callee = try buildFold(allocator, &twelve_f32);
    defer callee.deinit();
    var caller = try buildConstCaller(allocator, &twelve_f32, "callee");
    defer caller.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "caller", &caller);
    try module.addFunction(allocator, "callee", &callee);
    try std.testing.checkAllAllocationFailures(allocator, linkAndFree, .{&module});
}

fn linkAndFree(allocator: std.mem.Allocator, module: *const link.Module) !void {
    var linked = try link.compileModule(allocator, module);
    linked.deinit(allocator);
}
