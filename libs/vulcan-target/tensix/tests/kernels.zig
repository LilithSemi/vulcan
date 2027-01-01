//! Tests of the word sequences in vector.zig against exact values.

const std = @import("std");
const vector = @import("../vector.zig");
const data = @import("../hyper_data.zig");
const l = @import("lanes.zig");

const expect = std.testing.expect;

const Bench = struct {
    d: l.Dst = .{},
    u: l.Unit = .init(),

    fn init() Bench {
        var b: Bench = .{};
        b.d.clear();
        return b;
    }

    fn send(b: *Bench, words: []const u32) !void {
        for (words) |w| if (w >> 24 != 0xb2) try b.u.step(&b.d, w);
    }

    fn overGroups(b: *Bench, words: vector.Words) !void {
        for (0..vector.groups) |g| {
            b.u.offset = vector.groupRow(@intCast(g));
            try b.send(words.slice());
        }
        b.u.offset = 0;
    }

    /// The value at row `r` and column `c` of the tile that starts at the row `first`.
    fn put(b: *Bench, first: u32, r: usize, c: usize, v: f32) void {
        const at = data.place(r, c);
        b.d.put32(first + @as(u32, @intCast(at / 16)), at % 16, @bitCast(v));
    }

    fn put16(b: *Bench, first: u32, r: usize, c: usize, v: f32) void {
        const at = data.place(r, c);
        b.d.put16(first + @as(u32, @intCast(at / 16)), at % 16, data.toBf16(v));
    }

    fn get(b: *const Bench, first: u32, r: usize, c: usize) f32 {
        const at = data.place(r, c);
        return @bitCast(b.d.get32(first + @as(u32, @intCast(at / 16)), at % 16));
    }
};

fn near(want: f64, got: f32, limit: f64) !void {
    if (@abs(got - want) <= limit) return;
    std.debug.print("want {d}, got {d}\n", .{ want, got });
    return error.TestUnexpectedResult;
}

fn sigmoid(a: f64) f64 {
    return 1 / (1 + @exp(-a));
}

test "tensix kernels sum squares of a row and give one divided by the root" {
    var b: Bench = .init();
    var rng = std.Random.DefaultPrng.init(3);
    var sums: [32][4]f64 = @splat(@splat(0));
    try b.send(&vector.setup());
    try b.overGroups(vector.clearSums());
    const columns = 5;
    for (0..columns) |_| {
        for (0..32) |r| for (0..4) |s| for (0..32) |c| {
            // The rows have very different sizes, and one row is all zeros.
            const v: f32 = if (r == 7) 0 else rng.random().floatNorm(f32) * std.math.pow(f32, 2, @as(f32, @floatFromInt(r)) - 14);
            b.put(@intCast(64 * s), r, c, v);
            sums[r][s] += @as(f64, v) * v;
        };
        for (0..4) |s| try b.overGroups(vector.addSquares(@intCast(s)));
    }
    for (0..4) |s| try b.overGroups(vector.foldSums(@intCast(s)));
    for (0..32) |r| for (0..32) |c| {
        const want = sums[r][data.factorStream(c)];
        try near(want, b.get(vector.factor_row, r, c), 1e-6 * want);
    };
    try b.send(&vector.rootSetup());
    const scale: u32 = @bitCast(@as(f32, 1.0 / (32.0 * columns)));
    const h = vector.scaleSetup();
    try b.send(&.{ h[0] + (scale >> 16), h[1] + (scale & 0xffff) });
    for (0..4) |s| try b.overGroups(vector.rootOf(@intCast(s)));
    for (0..32) |r| for (0..32) |c| {
        const want = 1 / @sqrt(sums[r][data.factorStream(c)] / (32 * columns) + 1e-6);
        try near(want, b.get(vector.factor_row, r, c), 1e-6 * want);
    };
}

test "tensix kernels norm the streams with their factor and their weights" {
    for (0..2) |odd| {
        var b: Bench = .init();
        var rng = std.Random.DefaultPrng.init(4 + odd);
        var x: [4][32][32]f32 = undefined;
        var w: [2][4][32]f32 = undefined;
        var factor: [32][4]f32 = undefined;
        for (0..32) |r| for (0..4) |s| {
            factor[r][s] = 0.1 + rng.random().float(f32);
        };
        for (0..32) |r| for (0..32) |c| {
            b.put(vector.factor_row, r, c, factor[r][data.factorStream(c)]);
            for (0..4) |s| {
                x[s][r][c] = rng.random().floatNorm(f32) * 9;
                b.put(@intCast(64 * s), r, c, x[s][r][c]);
            }
        };
        for (&w) |*t| for (t) |*s| for (s) |*v| {
            v.* = data.fromBf16(data.toBf16(rng.random().floatNorm(f32) * 0.3));
        };
        for (0..32) |r| for (0..32) |c| b.put16(vector.weight_row, r, c, w[r / 16][r % 16 / 4][c]);
        for (0..4) |s| {
            b.u.offset = @intCast(32 * odd);
            try b.send(vector.loadWeights(@intCast(s)).slice());
            try b.overGroups(vector.normalize(@intCast(s)));
        }
        for (0..4) |s| for (0..32) |r| for (0..32) |c| {
            const want = @as(f64, x[s][r][c]) * factor[r][s] * (1 + @as(f64, w[odd][s][c]));
            const got = b.get(@intCast(64 * s), r, c);
            try near(want, got, 0x1p-8 * @abs(want) * 1.001);
            try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got)) & 0xffff);
        };
    }
}

fn activated(b: *Bench, last: u32, inputs: *const [1024]f32) !void {
    for (inputs, 0..) |v, i| b.put(0, i / 32, i % 32, v);
    try b.send(&vector.sigmoidSetup());
    const words = vector.activate();
    for (0..8) |g| for (0..4) |p| {
        b.u.offset = vector.groupRow(@intCast(g)) + vector.placeRow(@intCast(p));
        try b.send(words.slice());
        try b.send(&.{last});
        try b.send(&vector.end_words);
    };
}

test "tensix kernels silu and gain stay near the exact functions over the whole range" {
    var inputs: [1024]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 511.5) / 16;
    inputs[0] = 0;
    inputs[1] = -500;
    inputs[2] = 500;
    inputs[3] = 1e-20;
    var b: Bench = .init();
    try activated(&b, vector.silu_word, &inputs);
    for (inputs, 0..) |a, i| {
        const want = a * sigmoid(a);
        try near(want, b.get(0, i / 32, i % 32), 0x1.02p-8 * @abs(want) + 1e-6 + 6e-5 * @abs(want));
    }
    b = .init();
    try activated(&b, vector.gain_word, &inputs);
    for (inputs, 0..) |a, i| {
        const want = 2 * sigmoid(a);
        // Far below zero the polynomial loses relative accuracy, and the result has no weight.
        const limit = 0x1.02p-8 * want + 1e-4 * want + @as(f64, if (a < -16) 1e-7 else 0);
        try near(want, b.get(0, i / 32, i % 32), limit);
    }
}

test "tensix kernels mean of the gated streams" {
    var b: Bench = .init();
    var rng = std.Random.DefaultPrng.init(8);
    var want: [32][32]f64 = @splat(@splat(0));
    for (0..4) |s| for (0..32) |r| for (0..32) |c| {
        const u = rng.random().floatNorm(f32) * 5;
        const n = data.fromBf16(data.toBf16(rng.random().floatNorm(f32) * 2));
        b.put(@intCast(64 * s), r, c, u);
        b.put16(@intCast(vector.narrow_row + 64 * s), r, c, n);
        want[r][c] += sigmoid(u) * n / 4;
    };
    try b.send(&vector.sigmoidSetup());
    const words = vector.gate();
    for (0..8) |g| for (0..4) |p| {
        const row = vector.groupRow(@intCast(g)) + vector.placeRow(@intCast(p));
        try b.send(&.{vector.start_mean});
        for (0..4) |s| {
            b.u.offset = row + @as(u32, @intCast(64 * s));
            try b.send(words.slice());
        }
        b.u.offset = row;
        try b.send(&vector.end_mean);
    };
    for (0..32) |r| for (0..32) |c| try near(want[r][c], b.get(0, r, c), 0x1p-8 * @abs(want[r][c]) + 2e-4);
}

test "tensix kernels add the output with the gain of each stream in FP32" {
    var b: Bench = .init();
    var rng = std.Random.DefaultPrng.init(9);
    var x: [4][32][32]f32 = undefined;
    var y: [32][32]f32 = undefined;
    var gain: [32][4]f32 = undefined;
    for (&gain) |*r| for (r) |*v| {
        v.* = data.fromBf16(data.toBf16(rng.random().float(f32) * 2));
    };
    for (0..32) |r| for (0..32) |c| {
        y[r][c] = data.fromBf16(data.toBf16(rng.random().floatNorm(f32)));
        b.put16(vector.output_row, r, c, y[r][c]);
        b.put16(vector.gain_row, r, c, gain[r][data.factorStream(c)]);
        for (0..4) |s| {
            x[s][r][c] = rng.random().floatNorm(f32) * 40;
            b.put(@intCast(64 * s), r, c, x[s][r][c]);
        }
    };
    for (0..4) |s| try b.overGroups(vector.update(@intCast(s)));
    for (0..4) |s| for (0..32) |r| for (0..32) |c| {
        const want = @mulAdd(f32, gain[r][s], y[r][c], x[s][r][c]);
        try std.testing.expectEqual(want, b.get(@intCast(64 * s), r, c));
    };
}

test "tensix kernels fit in the replay buffer and take the cycles that the plan counts" {
    const all = [_]struct { words: vector.Words, count: usize }{
        .{ .words = vector.addSquares(3), .count = 10 },
        .{ .words = vector.foldSums(3), .count = 24 },
        .{ .words = vector.rootOf(3), .count = 17 },
        .{ .words = vector.normalize(3), .count = 21 },
        .{ .words = vector.activate(), .count = 24 },
        .{ .words = vector.gate(), .count = 25 },
        .{ .words = vector.update(3), .count = 17 },
    };
    for (all) |a| {
        try std.testing.expectEqual(a.count, a.words.len);
        try expect(a.words.len <= vector.max_words);
    }
}
