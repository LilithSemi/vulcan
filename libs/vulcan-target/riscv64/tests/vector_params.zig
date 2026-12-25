//! Entry parameters of type <4 x f32>, executed on qemu-riscv64. The C ABI of Zig and LLVM for
//! lp64d passes a 16-byte vector like a 2xXLEN integer: lanes 0 and 1 in the next a-register,
//! lanes 2 and 3 in the one after it. With one a-register left, the high half goes to the first
//! stack slot. With none left, the vector takes the next 16-byte aligned stack slot. A hand-written
//! caller places the arguments that way, and the callee folds every lane into one integer.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const link = @import("../link.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;

const Kind = enum { vec, int, f32 };

const max_params = 16;

fn laneValue(param: usize, lane: usize) i64 {
    return 10 * @as(i64, @intCast(param)) + @as(i64, @intCast(lane)) - 7;
}

fn intValue(param: usize) i64 {
    return 1000 + 3 * @as(i64, @intCast(param));
}

/// The words the callee folds for `kinds`, in order: four lanes for a vector, one for the rest.
fn expectedFold(kinds: []const Kind, helper: ?i64) i64 {
    var acc: i64 = 0;
    for (kinds, 0..) |kind, i| switch (kind) {
        .vec => for (0..4) |lane| {
            acc = acc *% 31 +% laneValue(i, lane);
        },
        .int, .f32 => acc = acc *% 31 +% intValue(i),
    };
    if (helper) |h| acc = acc *% 31 +% h;
    return acc;
}

const helper_result = 77;

/// A callee that folds all its parameters. With `call_helper`, it calls "helper" first, so every
/// vector stays live across a call and lives in a stack slot.
fn buildCallee(allocator: std.mem.Allocator, kinds: []const Kind, call_helper: bool) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    var params: [max_params]Value = undefined;
    for (kinds, 0..) |kind, i| params[i] = try func.appendBlockParam(block, switch (kind) {
        .vec => v4,
        .int => i64_t,
        .f32 => f32_t,
    });
    const helper = if (call_helper) try func.appendCall(block, i64_t, "helper", &.{}) else null;
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, i64_t, .{ .iconst = 0 });
    var words: [4]Value = undefined;
    for (kinds, 0..) |kind, i| {
        const count: usize = switch (kind) {
            .vec => blk: {
                for (0..4) |lane| {
                    const f = try func.appendInst(block, f32_t, .{ .extract = .{ .aggregate = params[i], .index = @intCast(lane) } });
                    const w = try func.appendInst(block, i32_t, .{ .convert = .{ .value = f } });
                    words[lane] = try func.appendInst(block, i64_t, .{ .convert = .{ .value = w } });
                }
                break :blk 4;
            },
            .int => blk: {
                words[0] = params[i];
                break :blk 1;
            },
            .f32 => blk: {
                const w = try func.appendInst(block, i32_t, .{ .convert = .{ .value = params[i] } });
                words[0] = try func.appendInst(block, i64_t, .{ .convert = .{ .value = w } });
                break :blk 1;
            },
        };
        for (words[0..count]) |w| {
            const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
            acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = w } });
        }
    }
    if (helper) |h| {
        const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = h } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

fn buildHelper(allocator: std.mem.Allocator) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const block = try func.appendBlock();
    const v = try func.appendInst(block, i64_t, .{ .iconst = helper_result });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(v) });
    return func;
}

fn laneBits(param: usize, lane: usize) u64 {
    return @as(u32, @bitCast(@as(f32, @floatFromInt(laneValue(param, lane)))));
}

/// Integer argument slots for `kinds`: index < 8 is a-register k, else stack slot k - 8. Returns
/// the slot count.
fn placeArgs(kinds: []const Kind, slots: *[2 * max_params + 8]?u64) usize {
    @memset(slots, null);
    var next: usize = 0;
    var floats: usize = 0;
    for (kinds, 0..) |kind, i| switch (kind) {
        .vec => {
            const low = if (next >= 8) std.mem.alignForward(usize, next, 2) else next;
            slots[low] = laneBits(i, 0) | laneBits(i, 1) << 32;
            slots[low + 1] = laneBits(i, 2) | laneBits(i, 3) << 32;
            next = low + 2;
        },
        .int => {
            slots[next] = @bitCast(intValue(i));
            next += 1;
        },
        .f32 => {
            // The test keeps to eight floats, so each has an fa register.
            std.debug.assert(floats < 8);
            floats += 1;
        },
    };
    return next;
}

/// A caller that places the arguments, calls the code right after it and returns its a0. Returns
/// the index of the call.
fn buildCaller(allocator: std.mem.Allocator, words: *std.ArrayList(u32), kinds: []const Kind) !usize {
    var slots: [2 * max_params + 8]?u64 = undefined;
    const count = placeArgs(kinds, &slots);
    const stack_bytes = if (count > 8) (count - 8) * 8 else 0;
    const frame: i12 = @intCast(std.mem.alignForward(usize, stack_bytes + 8, 16));
    try words.append(allocator, encode.addi(.x2, .x2, -frame));
    try words.append(allocator, encode.sd(.x1, .x2, frame - 8));
    for (slots[0..count], 0..) |slot, k| {
        // An unused padding slot keeps a marker, so reading it gives a wrong result.
        const bits = slot orelse 0x5a5a_5a5a_5a5a_5a5a;
        if (k < 8) {
            try harness.loadImm64Into(allocator, words, @fromBackingInt(@as(u5, @intCast(10 + k))), .x5, bits);
        } else {
            try harness.loadImm64Into(allocator, words, .x5, .x6, bits);
            try words.append(allocator, encode.sd(.x5, .x2, @intCast((k - 8) * 8)));
        }
    }
    var fa: u5 = 0;
    for (kinds, 0..) |kind, i| {
        if (kind != .f32) continue;
        const bits: u64 = @as(u32, @bitCast(@as(f32, @floatFromInt(intValue(i)))));
        try harness.loadImm64Into(allocator, words, .x5, .x6, bits | 0xffff_ffff_0000_0000);
        try words.append(allocator, encode.fmv_d_x(@fromBackingInt(10 + fa), .x5));
        fa += 1;
    }
    const call_index = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    try words.append(allocator, encode.ld(.x1, .x2, frame - 8));
    try words.append(allocator, encode.addi(.x2, .x2, frame));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    return call_index;
}

fn check(kinds: []const Kind, call_helper: bool) !void {
    const allocator = std.testing.allocator;
    var callee = try buildCallee(allocator, kinds, call_helper);
    defer callee.deinit();
    var helper = try buildHelper(allocator);
    defer helper.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "callee", &callee);
    if (call_helper) try module.addFunction(allocator, "helper", &helper);
    var linked = try link.compileModule(allocator, &module);
    defer linked.deinit(allocator);

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    const call_index = try buildCaller(allocator, &words, kinds);
    words.items[call_index] = encode.jal(.x1, @intCast((words.items.len - call_index) * 4));
    try words.appendSlice(allocator, linked.code);
    const got = try harness.runCode(std.testing.io, allocator, words.items, &.{}, harness.qemu_user);
    try std.testing.expectEqual(expectedFold(kinds, if (call_helper) helper_result else null), got);
}

fn checkBoth(kinds: []const Kind) !void {
    try check(kinds, false);
    try check(kinds, true);
}

test "a vector param arrives in a0 and a1" {
    try checkBoth(&.{.vec});
}

test "a vector param after an int takes the next two a-registers without alignment" {
    try checkBoth(&.{ .int, .vec, .int });
}

test "vector params next to float params use a-registers while the floats use fa" {
    try checkBoth(&.{ .f32, .vec, .f32, .vec, .int });
}

test "a vector param split between a7 and the first stack slot" {
    try checkBoth(&.{ .int, .int, .int, .int, .int, .int, .int, .vec, .int });
    try checkBoth(&.{ .vec, .vec, .vec, .int, .vec, .int });
}

test "a vector param fully on the stack starts at a 16-byte aligned slot" {
    try checkBoth(&.{ .vec, .vec, .vec, .vec, .int, .vec, .int });
    try checkBoth(&.{ .vec, .vec, .vec, .vec, .vec, .int });
}

test "eight vector params then pointers, as a quad fragment shader entry takes them" {
    try checkBoth(&.{ .vec, .vec, .vec, .vec, .vec, .vec, .vec, .vec, .int, .int, .int, .int, .int });
}
