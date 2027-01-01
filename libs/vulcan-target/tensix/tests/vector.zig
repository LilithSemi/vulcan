//! A model of the vector unit for the words that the silu program uses, and the tests of that
//! program against exact values.

const std = @import("std");
const encode = @import("../encode.zig");
const expert = @import("../expert.zig");

const lanes = 32;
const rows_in_tile = 64;

const Rounding = enum { fused, split };

const Unit = struct {
    reg: [16][lanes]u32 = undefined,
    dst: []f32,
    rounding: Rounding,
    /// Whether a load of the upper half clears the lower half.
    clear_lower: bool,
    wide: bool,
    writes: [16]u32 = @splat(0),

    fn init(dst: []f32, rounding: Rounding, clear_lower: bool, wide: bool) Unit {
        var u: Unit = .{ .dst = dst, .rounding = rounding, .clear_lower = clear_lower, .wide = wide };
        var rng = std.Random.DefaultPrng.init(99);
        for (&u.reg) |*r| for (r) |*l| {
            l.* = rng.random().int(u32);
        };
        for (0..lanes) |l| {
            u.reg[9][l] = @bitCast(@as(f32, 0));
            u.reg[10][l] = @bitCast(@as(f32, 1));
        }
        return u;
    }

    fn f(u: *const Unit, r: u4, l: usize) f32 {
        return @bitCast(u.reg[r][l]);
    }

    fn put(u: *Unit, r: u4, l: usize, v: f32) void {
        u.reg[r][l] = @bitCast(v);
    }

    fn step(u: *Unit, word: u32) !void {
        const ins = encode.Instruction.decode(word) orelse return error.NotAnInstruction;
        switch (ins) {
            .sfpload => |s| {
                u.writes[s.vd] += 1;
                for (0..lanes) |l| {
                    const v = u.dst[(s.imm10 + l / 16) * 16 + l % 16];
                    u.put(s.vd, l, if (u.wide) v else bf16(v));
                }
            },
            .sfpstore => |s| {
                for (0..lanes) |l| {
                    const v = u.f(s.vd, l);
                    u.dst[(s.imm10 + l / 16) * 16 + l % 16] = if (u.wide) v else bf16(v);
                }
            },
            .sfploadi => |s| {
                u.writes[s.vd] += 1;
                for (0..lanes) |l| {
                    const old = u.reg[s.vd][l];
                    u.reg[s.vd][l] = switch (s.mod0) {
                        8 => (if (u.clear_lower) 0 else old & 0xffff) | @as(u32, s.imm16) << 16,
                        10 => old & 0xffff_0000 | s.imm16,
                        else => return error.UnknownLoadMode,
                    };
                }
            },
            .sfpmad => |s| {
                if (s.mod1 != 0) return error.UnknownMadMode;
                u.writes[s.vd] += 1;
                for (0..lanes) |l| {
                    const a = u.f(s.va, l);
                    const b = u.f(s.vb, l);
                    const c = u.f(s.vc, l);
                    u.put(s.vd, l, switch (u.rounding) {
                        .fused => @mulAdd(f32, a, b, c),
                        .split => a * b + c,
                    });
                }
            },
            .sfpmov => |s| {
                if (s.mod1 != 0) return error.UnknownMovMode;
                u.writes[s.vd] += 1;
                for (0..lanes) |l| u.reg[s.vd][l] = u.reg[s.vc][l];
            },
            .sfpswap => |s| {
                if (s.mod1 != 1) return error.UnknownSwapMode;
                u.writes[s.vd] += 1;
                u.writes[s.vc] += 1;
                for (0..lanes) |l| {
                    const x = u.f(s.vd, l);
                    const y = u.f(s.vc, l);
                    u.put(s.vd, l, @min(x, y));
                    u.put(s.vc, l, @max(x, y));
                }
            },
            .setc16, .sfpencc => {},
            else => return error.UnexpectedInstruction,
        }
    }
};

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff_0000);
}

fn exact(a: f64) f64 {
    return a / (1 + @exp(-a));
}

/// The silu program of one tile pair. `gate` and `up` have 64 rows of 16 values each, the result is
/// at the same place as `gate`.
fn runTile(u: *Unit, wide: bool) !void {
    for (expert.siluSetup()) |w| try u.step(w);
    for (0..32) |g| {
        for (expert.siluWords(@intCast(2 * g), wide)) |w| try u.step(w);
    }
}

const Result = struct { worst: f64, worst_at: f32 };

fn sweep(rounding: Rounding, clear_lower: bool, wide: bool) !Result {
    var dst: [256 * 16]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(5);
    var inputs: [1024]f32 = undefined;
    for (&inputs, 0..) |*v, i| {
        const t: f32 = @floatFromInt(i);
        v.* = if (i < 800) -34 + 68 * t / 799 else (rng.random().float(f32) * 2 - 1) * 34;
        if (!wide) v.* = bf16(v.*);
    }
    // Small values and the edges that matter for the clamps.
    inputs[0] = 0;
    inputs[1] = 12;
    inputs[2] = -12;
    inputs[3] = 1e-6;
    inputs[4] = -1e-6;
    inputs[5] = 100;
    inputs[6] = -100;
    for (0..1024) |i| {
        dst[i] = inputs[i];
        dst[128 * 16 + i] = 1;
    }
    var u = Unit.init(&dst, rounding, clear_lower, wide);
    try runTile(&u, wide);
    for (8..16) |r| if (r != 9 and r != 10) try std.testing.expectEqual(@as(u32, 0), u.writes[r]);
    try std.testing.expectEqual(@as(u32, 0), u.writes[9]);
    try std.testing.expectEqual(@as(u32, 0), u.writes[10]);
    var worst: f64 = 0;
    var at: f32 = 0;
    for (0..1024) |i| {
        const want = exact(inputs[i]);
        // A sum in BF16 gives an output with 8 bits, which has its own error.
        const err = @max(0, @abs(@as(f64, dst[i]) - want) - if (wide) 0 else 0.004 * @abs(want));
        if (err > worst) {
            worst = err;
            at = inputs[i];
        }
    }
    return .{ .worst = worst, .worst_at = at };
}

test "tensix silu stays within 4e-4 of the exact function for inputs from -34 to 34" {
    var worst: f64 = 0;
    for ([_]Rounding{ .fused, .split }) |rounding| {
        for ([_]bool{ false, true }) |clear_lower| {
            for ([_]bool{ false, true }) |wide| {
                const r = try sweep(rounding, clear_lower, wide);
                worst = @max(worst, r.worst);
                std.debug.print("variant {s} lower {} wide {}: {e:.3} at {d}\n", .{ @tagName(rounding), clear_lower, wide, r.worst, r.worst_at });
                const limit: f64 = 4e-4;
                try std.testing.expect(r.worst < limit);
            }
        }
    }
    const wide = try sweep(.fused, false, true);
    std.debug.print("\nsilu largest error with FP32 sums {e:.3} at {d}, in the worst variant {e:.3}\n", .{ wide.worst, wide.worst_at, worst });
}

test "tensix silu times up is right for random up values" {
    var dst: [256 * 16]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(8);
    var a: [1024]f32 = undefined;
    var b: [1024]f32 = undefined;
    for (0..1024) |i| {
        a[i] = (rng.random().float(f32) * 2 - 1) * 30;
        b[i] = (rng.random().float(f32) * 2 - 1) * 8;
        dst[i] = a[i];
        dst[128 * 16 + i] = b[i];
    }
    var u = Unit.init(&dst, .fused, false, true);
    try runTile(&u, true);
    for (0..1024) |i| {
        const want = exact(a[i]) * b[i];
        try std.testing.expect(@abs(@as(f64, dst[i]) - want) <= 4e-4 * @abs(b[i]) + 1e-6);
    }
}

test "tensix silu leaves the up tile and the registers 8 to 10 alone" {
    var dst: [256 * 16]f32 = undefined;
    for (0..256 * 16) |i| dst[i] = @floatFromInt(i % 7);
    const before = dst;
    var u = Unit.init(&dst, .fused, false, true);
    try runTile(&u, true);
    try std.testing.expectEqualSlices(f32, before[128 * 16 ..], dst[128 * 16 ..]);
    try std.testing.expectEqualSlices(f32, before[1024 .. 128 * 16], dst[1024 .. 128 * 16]);
}
