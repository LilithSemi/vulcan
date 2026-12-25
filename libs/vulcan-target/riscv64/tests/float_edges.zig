//! Float block parameters that cross a control-flow edge in a spill slot, executed on
//! qemu-riscv64. Each function keeps more floats live than the 22 allocatable float registers, so
//! the edge moves store, load and shuffle spilled f32 and f64 values. The values are small integers,
//! so every result is exact and the Zig reference must match bit for bit.

const std = @import("std");
const ir = @import("vulcan-ir");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;

const Kind = enum { f32, f64 };

const max_live = 40;

const all_f32: [32]Kind = @splat(.f32);
const all_f64: [32]Kind = @splat(.f64);
const mixed: [36]Kind = blk: {
    var kinds: [36]Kind = undefined;
    for (&kinds, 0..) |*k, i| k.* = if (i % 3 == 1) .f64 else .f32;
    break :blk kinds;
};

const Types = struct {
    i32_t: ir.types.Type,
    i64_t: ir.types.Type,
    f32_t: ir.types.Type,
    f64_t: ir.types.Type,
    bool_t: ir.types.Type,

    fn init(func: *Function) !Types {
        return .{
            .i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
            .i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
            .f32_t = try func.types.intern(.{ .float = .f32 }),
            .f64_t = try func.types.intern(.{ .float = .f64 }),
            .bool_t = try func.types.intern(.bool),
        };
    }

    fn of(self: Types, kind: Kind) ir.types.Type {
        return switch (kind) {
            .f32 => self.f32_t,
            .f64 => self.f64_t,
        };
    }
};

/// `float(k)` for a small integer `k`.
fn floatConst(func: *Function, block: ir.function.Block, t: Types, kind: Kind, k: i64) !Value {
    const word = try func.appendInst(block, t.i32_t, .{ .iconst = k });
    return func.appendInst(block, t.of(kind), .{ .convert = .{ .value = word } });
}

/// `acc = acc * 31 + i64(i32(v))` over `values` in order, then return `acc`.
fn foldAndReturn(func: *Function, block: ir.function.Block, t: Types, values: []const Value) !void {
    const base = try func.appendInst(block, t.i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, t.i64_t, .{ .iconst = 0 });
    for (values) |v| {
        const word = try func.appendInst(block, t.i32_t, .{ .convert = .{ .value = v } });
        const wide = try func.appendInst(block, t.i64_t, .{ .convert = .{ .value = word } });
        const scaled = try func.appendInst(block, t.i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, t.i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = wide } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
}

fn expectedFold(values: []const i64) i64 {
    var acc: i64 = 0;
    for (values) |v| acc = acc *% 31 +% v;
    return acc;
}

/// `f(n)`: `a[k] = k + 1`, then `n` times `a[k] = a[(k + 1) % len] + i`, then fold `a`. The back
/// edge rotates every float, so the edge moves form one long cycle through registers and slots.
fn buildRotatingLoop(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try Types.init(&func);
    const len = kinds.len;

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t.i64_t);

    var edge: [2 + max_live]Value = undefined;
    edge[0] = try func.appendInst(entry, t.i64_t, .{ .iconst = 0 });
    edge[1] = n;
    for (kinds, 0..) |kind, k| edge[2 + k] = try floatConst(&func, entry, t, kind, @intCast(k + 1));
    try func.setJump(entry, header, edge[0 .. 2 + len]);

    const h_i = try func.appendBlockParam(header, t.i64_t);
    const h_n = try func.appendBlockParam(header, t.i64_t);
    var h_acc: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| h_acc[k] = try func.appendBlockParam(header, t.of(kind));
    const cond = try func.appendInst(header, t.bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_i, .rhs = h_n } });
    var then_args: [2 + max_live]Value = undefined;
    then_args[0] = h_i;
    then_args[1] = h_n;
    @memcpy(then_args[2 .. 2 + len], h_acc[0..len]);
    try func.appendIf(header, cond, .{ .target = body, .args = then_args[0 .. 2 + len] }, .{ .target = exit, .args = h_acc[0..len] });

    const b_i = try func.appendBlockParam(body, t.i64_t);
    const b_n = try func.appendBlockParam(body, t.i64_t);
    var b_acc: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| b_acc[k] = try func.appendBlockParam(body, t.of(kind));
    const i_word = try func.appendInst(body, t.i32_t, .{ .convert = .{ .value = b_i } });
    const i_f32 = try func.appendInst(body, t.f32_t, .{ .convert = .{ .value = i_word } });
    const i_f64 = try func.appendInst(body, t.f64_t, .{ .convert = .{ .value = i_word } });
    edge[0] = try func.appendArithImm(body, t.i64_t, .add, b_i, 1);
    edge[1] = b_n;
    for (kinds, 0..) |kind, k| {
        const src = (k + 1) % len;
        // A source of the other width is converted first, so each edge arg keeps its own type.
        const from = if (kinds[src] == kind) b_acc[src] else try func.appendInst(body, t.of(kind), .{ .convert = .{ .value = b_acc[src] } });
        const step = if (kind == .f32) i_f32 else i_f64;
        edge[2 + k] = try func.appendInst(body, t.of(kind), .{ .arith = .{ .op = .add, .lhs = from, .rhs = step } });
    }
    try func.setJump(body, header, edge[0 .. 2 + len]);

    var e_acc: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| e_acc[k] = try func.appendBlockParam(exit, t.of(kind));
    try foldAndReturn(&func, exit, t, e_acc[0..len]);
    return func;
}

fn rotatingLoopReference(kinds: []const Kind, n: i64) i64 {
    var a: [max_live]f64 = undefined;
    var next: [max_live]f64 = undefined;
    for (kinds, 0..) |kind, k| a[k] = round(kind, @floatFromInt(k + 1));
    var i: i64 = 0;
    while (i < n) : (i += 1) {
        for (kinds, 0..) |kind, k| next[k] = round(kind, a[(k + 1) % kinds.len] + @as(f64, @floatFromInt(i)));
        @memcpy(a[0..kinds.len], next[0..kinds.len]);
    }
    var words: [max_live]i64 = undefined;
    for (0..kinds.len) |k| words[k] = @intFromFloat(a[k]);
    return expectedFold(words[0..kinds.len]);
}

/// Round `x` to `kind`, so the reference follows the f32 path where the function uses f32.
fn round(kind: Kind, x: f64) f64 {
    return switch (kind) {
        .f32 => @as(f32, @floatCast(x)),
        .f64 => x,
    };
}

/// `f(n)`: `v[k] = n + k`. If `n > 5` the merge gets `v[k] + 1` in order, else `v[k] - 2` in
/// reverse order. Both edges carry every float into the merge block.
fn buildDiamond(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try Types.init(&func);
    const len = kinds.len;

    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t.i64_t);
    const n_word = try func.appendInst(entry, t.i32_t, .{ .convert = .{ .value = n } });

    var v: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| {
        const nf = try func.appendInst(entry, t.of(kind), .{ .convert = .{ .value = n_word } });
        const kf = try floatConst(&func, entry, t, kind, @intCast(k));
        v[k] = try func.appendInst(entry, t.of(kind), .{ .arith = .{ .op = .add, .lhs = nf, .rhs = kf } });
    }
    const five = try func.appendInst(entry, t.i64_t, .{ .iconst = 5 });
    const cond = try func.appendInst(entry, t.bool_t, .{ .icmp = .{ .op = .gt, .lhs = n, .rhs = five } });
    try func.appendIf(entry, cond, .{ .target = then_b, .args = v[0..len] }, .{ .target = else_b, .args = v[0..len] });

    var tp: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| tp[k] = try func.appendBlockParam(then_b, t.of(kind));
    var then_args: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| {
        const one = try floatConst(&func, then_b, t, kind, 1);
        then_args[k] = try func.appendInst(then_b, t.of(kind), .{ .arith = .{ .op = .add, .lhs = tp[k], .rhs = one } });
    }
    try func.setJump(then_b, merge, then_args[0..len]);

    var ep: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| ep[k] = try func.appendBlockParam(else_b, t.of(kind));
    var else_args: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| {
        // Merge param k takes else value len-1-k. A source of the other width is converted.
        const src = len - 1 - k;
        const from = if (kinds[src] == kind) ep[src] else try func.appendInst(else_b, t.of(kind), .{ .convert = .{ .value = ep[src] } });
        const two = try floatConst(&func, else_b, t, kind, 2);
        else_args[k] = try func.appendInst(else_b, t.of(kind), .{ .arith = .{ .op = .sub, .lhs = from, .rhs = two } });
    }
    try func.setJump(else_b, merge, else_args[0..len]);

    var m: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| m[k] = try func.appendBlockParam(merge, t.of(kind));
    try foldAndReturn(&func, merge, t, m[0..len]);
    return func;
}

fn diamondReference(kinds: []const Kind, n: i64) i64 {
    var words: [max_live]i64 = undefined;
    const len = kinds.len;
    for (0..len) |k| {
        const src = len - 1 - k;
        words[k] = if (n > 5) n + @as(i64, @intCast(k)) + 1 else n + @as(i64, @intCast(src)) - 2;
    }
    return expectedFold(words[0..len]);
}

/// `f(n)`: a loop whose body is a diamond. Each turn, even `i` adds `i` to every float, odd `i`
/// swaps neighbours and subtracts one. The latch takes every float from both arms.
fn buildLoopDiamond(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try Types.init(&func);
    const len = kinds.len;

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const even = try func.appendBlock();
    const odd = try func.appendBlock();
    const latch = try func.appendBlock();
    const exit = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t.i64_t);

    var args: [2 + max_live]Value = undefined;
    args[0] = try func.appendInst(entry, t.i64_t, .{ .iconst = 0 });
    args[1] = n;
    for (kinds, 0..) |kind, k| args[2 + k] = try floatConst(&func, entry, t, kind, @intCast(3 * k + 1));
    try func.setJump(entry, header, args[0 .. 2 + len]);

    // header, body, even, odd and latch all take (i, n, a[0..len]).
    var params: [5][2 + max_live]Value = undefined;
    for ([_]ir.function.Block{ header, body, even, odd, latch }, 0..) |block, bi| {
        params[bi][0] = try func.appendBlockParam(block, t.i64_t);
        params[bi][1] = try func.appendBlockParam(block, t.i64_t);
        for (kinds, 0..) |kind, k| params[bi][2 + k] = try func.appendBlockParam(block, t.of(kind));
    }
    const h = &params[0];
    const cond = try func.appendInst(header, t.bool_t, .{ .icmp = .{ .op = .lt, .lhs = h[0], .rhs = h[1] } });
    try func.appendIf(header, cond, .{ .target = body, .args = h[0 .. 2 + len] }, .{ .target = exit, .args = h[2 .. 2 + len] });

    const b = &params[1];
    const low = try func.appendArithImm(body, t.i64_t, .bit_and, b[0], 1);
    const zero = try func.appendInst(body, t.i64_t, .{ .iconst = 0 });
    const is_even = try func.appendInst(body, t.bool_t, .{ .icmp = .{ .op = .eq, .lhs = low, .rhs = zero } });
    try func.appendIf(body, is_even, .{ .target = even, .args = b[0 .. 2 + len] }, .{ .target = odd, .args = b[0 .. 2 + len] });

    const e = &params[2];
    const e_word = try func.appendInst(even, t.i32_t, .{ .convert = .{ .value = e[0] } });
    args[0] = e[0];
    args[1] = e[1];
    for (kinds, 0..) |kind, k| {
        const step = try func.appendInst(even, t.of(kind), .{ .convert = .{ .value = e_word } });
        args[2 + k] = try func.appendInst(even, t.of(kind), .{ .arith = .{ .op = .add, .lhs = e[2 + k], .rhs = step } });
    }
    try func.setJump(even, latch, args[0 .. 2 + len]);

    const o = &params[3];
    args[0] = o[0];
    args[1] = o[1];
    for (kinds, 0..) |kind, k| {
        const src = k ^ 1;
        const from = if (src >= len) o[2 + k] else if (kinds[src] == kind) o[2 + src] else try func.appendInst(odd, t.of(kind), .{ .convert = .{ .value = o[2 + src] } });
        const one = try floatConst(&func, odd, t, kind, 1);
        args[2 + k] = try func.appendInst(odd, t.of(kind), .{ .arith = .{ .op = .sub, .lhs = from, .rhs = one } });
    }
    try func.setJump(odd, latch, args[0 .. 2 + len]);

    const l = &params[4];
    args[0] = try func.appendArithImm(latch, t.i64_t, .add, l[0], 1);
    args[1] = l[1];
    @memcpy(args[2 .. 2 + len], l[2 .. 2 + len]);
    try func.setJump(latch, header, args[0 .. 2 + len]);

    var x: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| x[k] = try func.appendBlockParam(exit, t.of(kind));
    try foldAndReturn(&func, exit, t, x[0..len]);
    return func;
}

fn loopDiamondReference(kinds: []const Kind, n: i64) i64 {
    const len = kinds.len;
    var a: [max_live]f64 = undefined;
    var next: [max_live]f64 = undefined;
    for (kinds, 0..) |kind, k| a[k] = round(kind, @floatFromInt(3 * k + 1));
    var i: i64 = 0;
    while (i < n) : (i += 1) {
        for (kinds, 0..) |kind, k| {
            if (i & 1 == 0) {
                next[k] = round(kind, a[k] + @as(f64, @floatFromInt(i)));
            } else {
                const src = k ^ 1;
                next[k] = round(kind, (if (src >= len) a[k] else a[src]) - 1);
            }
        }
        @memcpy(a[0..len], next[0..len]);
    }
    var words: [max_live]i64 = undefined;
    for (0..len) |k| words[k] = @intFromFloat(a[k]);
    return expectedFold(words[0..len]);
}

const Builder = *const fn (std.mem.Allocator, []const Kind) anyerror!Function;
const Reference = *const fn ([]const Kind, i64) i64;

fn check(build: Builder, reference: Reference, kinds: []const Kind, inputs: []const i64) !void {
    const allocator = std.testing.allocator;
    for (inputs) |n| {
        var func = try build(allocator, kinds);
        defer func.deinit();
        const got = try harness.runFunc(std.testing.io, allocator, &func, &.{n}, harness.qemu_user);
        try std.testing.expectEqual(reference(kinds, n), got);
    }
}

test "f32 loop params rotated through spill slots on the back edge" {
    try check(buildRotatingLoop, rotatingLoopReference, &all_f32, &.{ 0, 1, 7, 33 });
}

test "f64 loop params rotated through spill slots on the back edge" {
    try check(buildRotatingLoop, rotatingLoopReference, &all_f64, &.{ 0, 1, 7, 33 });
}

test "mixed f32 and f64 loop params rotated through spill slots on the back edge" {
    try check(buildRotatingLoop, rotatingLoopReference, &mixed, &.{ 0, 2, 9 });
}

test "f32 diamond merge params arrive through spill slots from both arms" {
    try check(buildDiamond, diamondReference, &all_f32, &.{ 3, 11 });
}

test "f64 diamond merge params arrive through spill slots from both arms" {
    try check(buildDiamond, diamondReference, &all_f64, &.{ 3, 11 });
}

test "mixed f32 and f64 diamond merge params arrive through spill slots from both arms" {
    try check(buildDiamond, diamondReference, &mixed, &.{ -4, 6 });
}

test "f32 and f64 params of a loop with a diamond body cross every edge spilled" {
    try check(buildLoopDiamond, loopDiamondReference, &all_f32, &.{ 0, 5, 12 });
    try check(buildLoopDiamond, loopDiamondReference, &all_f64, &.{ 0, 5, 12 });
    try check(buildLoopDiamond, loopDiamondReference, &mixed, &.{ 1, 8 });
}

/// `f(n)`: `v[k] = n + k`, live through both arms of an `if` with no block arguments. The then arm
/// keeps `v` and `2 * v` live together, so the allocator spills some of `v` on the if-edge itself.
/// The merge gets `3 * v[k]` from the then arm and `v[k] - 1` from the else arm.
fn buildLiveThroughDiamond(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try Types.init(&func);
    const len = kinds.len;

    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t.i64_t);
    const n_word = try func.appendInst(entry, t.i32_t, .{ .convert = .{ .value = n } });

    var v: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| {
        const nf = try func.appendInst(entry, t.of(kind), .{ .convert = .{ .value = n_word } });
        const kf = try floatConst(&func, entry, t, kind, @intCast(k));
        v[k] = try func.appendInst(entry, t.of(kind), .{ .arith = .{ .op = .add, .lhs = nf, .rhs = kf } });
    }
    const five = try func.appendInst(entry, t.i64_t, .{ .iconst = 5 });
    const cond = try func.appendInst(entry, t.bool_t, .{ .icmp = .{ .op = .gt, .lhs = n, .rhs = five } });
    try func.appendIf(entry, cond, .{ .target = then_b }, .{ .target = else_b });

    var doubled: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| doubled[k] = try func.appendInst(then_b, t.of(kind), .{ .arith = .{ .op = .add, .lhs = v[k], .rhs = v[k] } });
    var then_args: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| then_args[k] = try func.appendInst(then_b, t.of(kind), .{ .arith = .{ .op = .add, .lhs = doubled[k], .rhs = v[k] } });
    try func.setJump(then_b, merge, then_args[0..len]);

    var else_args: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| {
        const one = try floatConst(&func, else_b, t, kind, 1);
        else_args[k] = try func.appendInst(else_b, t.of(kind), .{ .arith = .{ .op = .sub, .lhs = v[k], .rhs = one } });
    }
    try func.setJump(else_b, merge, else_args[0..len]);

    var m: [max_live]Value = undefined;
    for (kinds, 0..) |kind, k| m[k] = try func.appendBlockParam(merge, t.of(kind));
    try foldAndReturn(&func, merge, t, m[0..len]);
    return func;
}

fn liveThroughDiamondReference(kinds: []const Kind, n: i64) i64 {
    var words: [max_live]i64 = undefined;
    for (0..kinds.len) |k| {
        const x = n + @as(i64, @intCast(k));
        words[k] = if (n > 5) 3 * x else x - 1;
    }
    return expectedFold(words[0..kinds.len]);
}

test "floats live through an if spill on the if-edge with no block arguments" {
    try check(buildLiveThroughDiamond, liveThroughDiamondReference, &all_f32, &.{ 2, 9 });
    try check(buildLiveThroughDiamond, liveThroughDiamondReference, &all_f64, &.{ 2, 9 });
    try check(buildLiveThroughDiamond, liveThroughDiamondReference, &mixed, &.{ -3, 40 });
}
