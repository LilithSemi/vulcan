//! Expected values for the RV32 tests, computed with Zig integers of the same width as the IR type.
//! A value is the signed or unsigned 64 bit number that the type denotes.

const std = @import("std");
const ir = @import("vulcan-ir");
const run = @import("rv32_run.zig");

const BinOp = ir.function.BinOp;
const CmpOp = ir.function.CmpOp;
const Ty = run.Ty;

fn Int(comptime t: Ty) type {
    return switch (t) {
        .i8 => i8,
        .u8 => u8,
        .i16 => i16,
        .u16 => u16,
        .i32 => i32,
        .u32 => u32,
        .bool => u1,
    };
}

fn narrow(comptime T: type, v: i64) T {
    const U = @Int(.unsigned, @bitSizeOf(T));
    return @bitCast(@as(U, @truncate(@as(u64, @bitCast(v)))));
}

fn binT(comptime T: type, op: BinOp, a: T, b: T) ?i64 {
    const bits = @bitSizeOf(T);
    const signed = @typeInfo(T).int.signedness == .signed;
    const U = @Int(.unsigned, bits);
    const W = @Int(@typeInfo(T).int.signedness, bits * 2);
    const amount: U = @bitCast(b);
    return switch (op) {
        .add => a +% b,
        .sub => a -% b,
        .mul => a *% b,
        .bit_and => a & b,
        .bit_or => a | b,
        .bit_xor => a ^ b,
        .div => blk: {
            if (b == 0) break :blk null;
            if (signed and b == -1) break :blk 0 -% a;
            break :blk @divTrunc(a, b);
        },
        .rem => blk: {
            if (b == 0) break :blk null;
            if (signed and b == -1) break :blk 0;
            break :blk @rem(a, b);
        },
        .mulh => @as(T, @bitCast(@as(U, @truncate(@as(@Int(.unsigned, bits * 2), @bitCast((@as(W, a) * @as(W, b)) >> bits)))))),
        .shl => if (amount >= bits) 0 else @as(T, @bitCast(@as(U, @bitCast(a)) << @intCast(amount))),
        .shr => if (amount >= bits) (if (signed and a < 0) -1 else 0) else a >> @intCast(amount),
    };
}

/// `a op b` in type `t`, or null where the IR leaves the result open (a zero divisor).
pub fn bin(t: Ty, op: BinOp, a: i64, b: i64) ?i64 {
    switch (t) {
        inline else => |tt| {
            const T = Int(tt);
            return binT(T, op, narrow(T, a), narrow(T, b));
        },
    }
}

pub fn cmp(t: Ty, op: CmpOp, a: i64, b: i64) bool {
    return if (t.signed()) switch (op) {
        .eq => a == b,
        .ne => a != b,
        .lt => a < b,
        .le => a <= b,
        .gt => a > b,
        .ge => a >= b,
    } else blk: {
        const x: u64 = @bitCast(a);
        const y: u64 = @bitCast(b);
        break :blk switch (op) {
            .eq => x == y,
            .ne => x != y,
            .lt => x < y,
            .le => x <= y,
            .gt => x > y,
            .ge => x >= y,
        };
    };
}

const candidates = [_]i64{ 0, 1, 2, 3, -1, 0x7f, 0x80, 0x7fff, 0x8000, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff };

/// Edge values of type `t`: zero, small numbers and both sides of each width boundary.
pub fn values(t: Ty, out: *[16]i64) []const i64 {
    var n: usize = 0;
    for (candidates) |c| {
        const v = if (t == .bool) c & 1 else t.wrap(c);
        if (std.mem.indexOfScalar(i64, out[0..n], v) == null) {
            out[n] = v;
            n += 1;
        }
    }
    return out[0..n];
}

pub const arith_ops = [_]BinOp{ .add, .sub, .mul, .div, .rem, .bit_and, .bit_or, .bit_xor };
pub const cmp_ops = [_]CmpOp{ .eq, .ne, .lt, .le, .gt, .ge };
