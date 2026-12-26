//! Integer to integer `reinterpret` of the same width, run on qemu-riscv64 and compared with
//! Zig's `@bitCast`. The result is widened to i64 and shifted right by one, so a value held in
//! the wrong extension for its type gives a different answer.

const std = @import("std");
const ir = @import("vulcan-ir");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const testing = std.testing;

/// `main(x: i64) i64`: truncate `x` to `Src`, reinterpret it as `Dst`, then return
/// `widen(r) * 31 + widen(r >> 1)`.
fn build(comptime Src: type, comptime Dst: type) !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const src_t = try intType(&func, Src);
    const dst_t = try intType(&func, Dst);
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, i64_t);
    const s = try func.appendInst(block, src_t, .{ .convert = .{ .value = x } });
    const r = try func.appendInst(block, dst_t, .{ .unary = .{ .op = .reinterpret, .value = s } });
    const half = try func.appendInst(block, dst_t, .{ .arith_imm = .{ .op = .shr, .lhs = r, .imm = 1 } });
    const wide = try func.appendInst(block, i64_t, .{ .convert = .{ .value = r } });
    const wide_half = try func.appendInst(block, i64_t, .{ .convert = .{ .value = half } });
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = wide, .rhs = base } });
    const sum = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = wide_half } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(sum) });
    return func;
}

fn intType(func: *Function, comptime T: type) !ir.types.Type {
    const info = @typeInfo(T).int;
    return func.types.intern(.{ .int = .{ .signedness = if (info.signedness == .signed) .signed else .unsigned, .bits = info.bits } });
}

fn expected(comptime Src: type, comptime Dst: type, x: i64) i64 {
    const bits = @typeInfo(Src).int.bits;
    const U = @Int(.unsigned, bits);
    const s: Src = @bitCast(@as(U, @truncate(@as(u64, @bitCast(x)))));
    const r: Dst = @bitCast(s);
    const wide = widen(Dst, r);
    const wide_half = widen(Dst, r >> 1);
    return wide *% 31 +% wide_half;
}

const edges = [_]i64{
    0,
    1,
    -1,
    2,
    0x7f,
    0x80,
    0xff,
    0x7fff,
    0x8000,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x1234_5678_9abc_def0,
    std.math.maxInt(i64),
    std.math.minInt(i64),
};

fn check(comptime Src: type, comptime Dst: type) !void {
    var func = try build(Src, Dst);
    defer func.deinit();
    for (edges) |x| {
        const got = try harness.runFunc(testing.io, testing.allocator, &func, &.{x}, harness.qemu_user);
        testing.expectEqual(expected(Src, Dst, x), got) catch |err| {
            std.debug.print("{s} to {s}, x = {d}\n", .{ @typeName(Src), @typeName(Dst), x });
            return err;
        };
    }
}

test "int reinterpret: i32 to u32" {
    try check(i32, u32);
}

test "int reinterpret: u32 to i32" {
    try check(u32, i32);
}

test "int reinterpret: i64 to u64" {
    try check(i64, u64);
}

test "int reinterpret: u64 to i64" {
    try check(u64, i64);
}

test "int reinterpret: i16 to u16 and back" {
    try check(i16, u16);
    try check(u16, i16);
}

test "int reinterpret: i8 to u8 and back" {
    try check(i8, u8);
    try check(u8, i8);
}

test "int reinterpret: i32 to i32" {
    try check(i32, i32);
}

/// The IR `convert` to i64: a 64-bit value keeps its bits, a narrower one extends by its sign.
fn widen(comptime T: type, v: T) i64 {
    return if (@bitSizeOf(T) == 64) @bitCast(v) else v;
}
