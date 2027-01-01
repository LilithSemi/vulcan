//! The arithmetic of the matrix unit of Blackhole for FP32 sums, bit for bit after the functional
//! model of the instruction set documents.

const std = @import("std");

/// A value of a source register: FP32 cut to 10 bits of mantissa.
const Operand = struct {
    sign: bool,
    exp: u32,
    man: u32,

    fn of(v: f32) Operand {
        const b: u32 = @bitCast(v);
        return .{ .sign = b >> 31 != 0, .exp = b >> 23 & 0xff, .man = b >> 13 & 0x3ff };
    }
};

const Lane = struct { exp: u32 = 0, sum: i64 = 0 };

fn lane(a: *const [8]Operand, b: *const [8]Operand, phase: u2) Lane {
    var exps: [8]u32 = undefined;
    var most: u32 = 0;
    for (&exps, a, b) |*e, x, y| {
        e.* = if (x.exp == 0 or y.exp == 0) 0 else x.exp + y.exp;
        most = @max(most, e.*);
    }
    var sum: i64 = 0;
    for (exps, a, b) |e, x, y| {
        if (e == 0) continue;
        const m = if (phase & 1 != 0) x.man >> 1 & 0x1f else 0x10 | x.man >> 6;
        const n = if (phase & 2 != 0) (y.man & 0xf) << 3 else 0x40 | y.man >> 4;
        const shift = most - e;
        const aligned: i64 = if (shift >= 16) 0 else (((m * n << 1) >> @intCast(shift)) + 1) >> 1;
        sum += if (x.sign != y.sign) -aligned else aligned;
    }
    const less: u32 = 127 + (if (phase & 1 != 0) @as(u32, 5) else 0) + (if (phase & 2 != 0) @as(u32, 7) else 0);
    if (most <= less) return .{};
    return .{ .exp = most - less, .sum = sum };
}

fn shiftRound(x: i64, n: u32) i64 {
    return if (n == 0) x else (x + (@as(i64, 1) << @intCast(n - 1))) >> @intCast(n);
}

/// `sum` plus the products of 16 pairs in one pass over their bits. `a` has five bits a pass and
/// `b` has seven.
fn pass(a: *const [16]Operand, b: *const [16]Operand, sum: u32, phase: u2) u32 {
    const r0 = lane(a[0..8], b[0..8], phase);
    const r1 = lane(a[8..16], b[8..16], phase);
    const old_exp = sum >> 23 & 0xff;
    const exp = @max(@max(r0.exp, r1.exp), old_exp);
    if (exp == 0) return 0;
    const old: i64 = if (old_exp == 0) 0 else shiftRound(0x80_0000 | (sum & 0x7f_ffff), @min(exp - old_exp, 31));
    var acc = shiftRound(r0.sum << 13, @min(exp - r0.exp, 31)) + shiftRound(r1.sum << 13, @min(exp - r1.exp, 31));
    acc += if (sum >> 31 != 0) -old else old;
    if (acc == 0) return 0;
    const top: i32 = 63 - @as(i32, @clz(@abs(acc)));
    var result = @as(i32, @intCast(exp)) + top - 23;
    const normal = @abs(acc) << @intCast(28 - top);
    var rounded = (normal >> 5) + (normal >> 4 & 1);
    if (rounded >> 24 != 0) {
        rounded >>= 1;
        result += 1;
    }
    if (result <= 0) return 0;
    const sign: u32 = if (acc < 0) 0x8000_0000 else 0;
    if (result >= 255) return sign | 0x7f80_0000;
    return sign | @as(u32, @intCast(result)) << 23 | @as(u32, @intCast(rounded & 0x7f_ffff));
}

/// Adds the sum of the products of 32 pairs to `sum`, in four passes.
pub fn dot(a: *const [32]f32, b: *const [32]f32, sum: f32) f32 {
    var x: [32]Operand = undefined;
    var y: [32]Operand = undefined;
    for (&x, &y, a, b) |*p, *q, v, w| {
        p.* = .of(v);
        q.* = .of(w);
    }
    var s: u32 = @bitCast(sum);
    for (0..4) |phase| for (0..2) |half| {
        s = pass(x[16 * half ..][0..16], y[16 * half ..][0..16], s, @intCast(phase));
    };
    return @bitCast(s);
}

test "tensix delta matrix unit gives exact sums of small numbers and small errors of others" {
    var a: [32]f32 = undefined;
    var b: [32]f32 = undefined;
    for (&a, &b, 0..) |*x, *y, i| {
        x.* = @as(f32, @floatFromInt(i)) - 15.5;
        y.* = @as(f32, @floatFromInt(i % 7)) - 3;
    }
    var want: f32 = 2.5;
    for (a, b) |x, y| want += x * y;
    try std.testing.expectEqual(want, dot(&a, &b, 2.5));
    try std.testing.expectEqual(@as(f32, -2.5), dot(&@splat(0), &b, -2.5));
    var rng = std.Random.DefaultPrng.init(5);
    const r = rng.random();
    for (0..200) |_| {
        var exact: f64 = 0;
        var size: f64 = 0;
        for (&a, &b) |*x, *y| {
            x.* = r.floatNorm(f32);
            y.* = r.floatNorm(f32) * 1e-3;
            exact += @as(f64, x.*) * y.*;
            size += @abs(@as(f64, x.*) * y.*);
        }
        try std.testing.expect(@abs(dot(&a, &b, 0) - exact) < size * 0x1p-9);
    }
}
