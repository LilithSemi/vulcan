//! Made up layers of the delta net and its formulas in f64, for tests and card programs of mixer.zig. The
//! formulas take one row and one head at a time and share nothing with the lists of the tiles.

const std = @import("std");
const hyper_data = @import("hyper_data.zig");
const mixer = @import("mixer.zig");

pub const heads = 48;
pub const key_heads = 16;
pub const head = 128;
pub const channels = 10240;
pub const values = heads * head;

/// A layer with values that the formats of the tiles keep, as numbers and as the bytes of the host.
pub const Layer = struct {
    width: usize,
    in_qkv: Matrix,
    in_z: Matrix,
    in_a: Matrix,
    in_b: Matrix,
    conv: Matrix,
    out: Matrix,
    a_log: []f32,
    dt_bias: []f32,
    norm: []f32,

    pub const Matrix = struct {
        v: []f32,
        bytes: []u8,

        /// Groups of 16 inputs have one exponent and seven bits.
        fn init(arena: std.mem.Allocator, r: std.Random, n: usize, size: f32, grouped: bool) !Matrix {
            const m: Matrix = .{ .v = try arena.alloc(f32, n), .bytes = try arena.alloc(u8, 2 * n) };
            for (m.v) |*x| x.* = hyper_data.fromBf16(hyper_data.toBf16(r.floatNorm(f32) * size));
            if (grouped) for (0..n / 16) |g| {
                var e: u8 = undefined;
                var b: [16]u8 = undefined;
                hyper_data.packGroup(m.v[16 * g ..][0..16], &e, &b);
                for (m.v[16 * g ..][0..16], b) |*x, y| x.* = hyper_data.weightOf(e, y);
            };
            for (m.v, 0..) |x, i| std.mem.writeInt(u16, m.bytes[2 * i ..][0..2], hyper_data.toBf16(x), .little);
            return m;
        }
    };

    pub fn init(arena: std.mem.Allocator, r: std.Random, columns: usize) !Layer {
        const width = 32 * columns;
        const size = 1 / @sqrt(@as(f32, @floatFromInt(width)));
        const l: Layer = .{
            .width = width,
            .in_qkv = try .init(arena, r, channels * width, size, true),
            .in_z = try .init(arena, r, values * width, size, true),
            .in_a = try .init(arena, r, heads * width, size, true),
            .in_b = try .init(arena, r, heads * width, size, true),
            .conv = try .init(arena, r, channels * 4, 0.7, false),
            .out = try .init(arena, r, width * values, 1.0 / 78.0, true),
            .a_log = try arena.alloc(f32, heads),
            .dt_bias = try arena.alloc(f32, heads),
            .norm = try arena.alloc(f32, head),
        };
        for (l.a_log) |*v| v.* = r.floatNorm(f32) * 0.5 - 0.5;
        for (l.dt_bias) |*v| v.* = r.floatNorm(f32) - 3;
        for (l.norm) |*v| v.* = hyper_data.fromBf16(hyper_data.toBf16(0.5 + r.float(f32)));
        return l;
    }

    pub fn weights(l: *const Layer) mixer.Weights {
        return .{ .in_qkv = l.in_qkv.bytes, .in_z = l.in_z.bytes, .in_a = l.in_a.bytes, .in_b = l.in_b.bytes, .conv = l.conv.bytes, .out = l.out.bytes, .a_log = l.a_log, .dt_bias = l.dt_bias, .norm = l.norm };
    }
};

/// What the tiles of a share have between the steps, for the rows that `Exact.step` took.
pub const Trace = struct {
    /// q, k and v after the convolution, a and b, what the queries read, and that after the norm and the
    /// gates.
    pub const Part = enum { queries, keys, values, rates, read, gated };

    parts: [@typeInfo(Part).@"enum".field_names.len][]f64,
    row: usize = 0,

    const row_values = mixer.value_heads * head;

    pub fn init(arena: std.mem.Allocator, rows: usize) !Trace {
        var t: Trace = .{ .parts = undefined };
        for (&t.parts) |*p| {
            p.* = try arena.alloc(f64, rows * row_values);
            @memset(p.*, 0);
        }
        return t;
    }

    fn put(t: *Trace, part: Part, i: usize, v: f64) void {
        t.parts[@backingInt(part)][t.row * row_values + i] = v;
    }

    /// The value in the tiles of the core `core` at a row and a column, or null when nobody uses it.
    pub fn at(t: *const Trace, part: Part, core: usize, row: usize, column: usize) ?f64 {
        const h = core / 4;
        const i = switch (part) {
            .queries, .keys => h / (heads / key_heads) * head + column,
            .rates => if (column % 16 < mixer.value_heads) column else return null,
            else => h * head + 32 * (core % 4) + column,
        };
        return t.parts[@backingInt(part)][row * row_values + i];
    }
};

/// The formulas of the net for the heads of one share.
pub const Exact = struct {
    l: *const Layer,
    share: usize,
    /// The last three rows before the convolution, oldest first.
    history: [3][]f64,
    /// `[head of the share][k][v]`.
    s: []([head][head]f64),
    trace: ?*Trace = null,

    pub fn init(arena: std.mem.Allocator, l: *const Layer, share: usize) !Exact {
        var e: Exact = .{ .l = l, .share = share, .history = undefined, .s = try arena.alloc([head][head]f64, mixer.value_heads) };
        for (&e.history) |*h| {
            h.* = try arena.alloc(f64, channels);
            @memset(h.*, 0);
        }
        @memset(e.s, @splat(@splat(0)));
        return e;
    }

    fn apply(m: Layer.Matrix, x: []const f32, row: usize) f64 {
        const V = @Vector(8, f64);
        var sums: V = @splat(0);
        const w = m.v[row * x.len ..][0..x.len];
        var i: usize = 0;
        while (i < x.len) : (i += 8) {
            const p: V = @as(@Vector(8, f32), w[i..][0..8].*);
            const q: V = @as(@Vector(8, f32), x[i..][0..8].*);
            sums += p * q;
        }
        return @reduce(.Add, sums);
    }

    fn sigmoid(v: f64) f64 {
        return 1 / (1 + @exp(-v));
    }

    /// The convolved value of a channel. The channel of the history moves on.
    fn channel(e: *Exact, x: []const f32, c: usize) f64 {
        const now = apply(e.l.in_qkv, x, c);
        const t = e.l.conv.v[4 * c ..][0..4];
        const sum = t[0] * e.history[0][c] + t[1] * e.history[1][c] + t[2] * e.history[2][c] + t[3] * now;
        e.history[0][c] = e.history[1][c];
        e.history[1][c] = e.history[2][c];
        e.history[2][c] = now;
        return sum * sigmoid(sum);
    }

    fn unit(v: *[head]f64) void {
        var sum: f64 = 1e-6;
        for (v) |x| sum += x * x;
        for (v) |*x| x.* /= @sqrt(sum);
    }

    /// Adds the part of the share to `y`.
    pub fn step(e: *Exact, x: []const f32, y: []f64) void {
        const l = e.l;
        const first_key = e.share * key_heads / mixer.shares;
        for (0..key_heads / mixer.shares) |g| {
            var q: [head]f64 = undefined;
            var k: [head]f64 = undefined;
            for (&q, &k, 0..) |*a, *b, i| {
                a.* = e.channel(x, (first_key + g) * head + i);
                b.* = e.channel(x, (key_heads + first_key + g) * head + i);
                if (e.trace) |t| {
                    t.put(.queries, g * head + i, a.*);
                    t.put(.keys, g * head + i, b.*);
                }
            }
            unit(&q);
            unit(&k);
            for (0..heads / key_heads) |j| {
                const h = 3 * g + j;
                const all = e.share * mixer.value_heads + h;
                const s = &e.s[h];
                const a = apply(l.in_a, x, all);
                const b = apply(l.in_b, x, all);
                const g_log = -@exp(@as(f64, l.a_log[all])) * @log(1 + @exp(a + l.dt_bias[all]));
                const beta = sigmoid(b);
                if (e.trace) |t| {
                    t.put(.rates, h, a);
                    t.put(.rates, 16 + h, b);
                }
                var o: [head]f64 = @splat(0);
                for (0..head) |c| {
                    const v = e.channel(x, 2 * key_heads * head + all * head + c);
                    if (e.trace) |t| t.put(.values, h * head + c, v);
                    var seen: f64 = 0;
                    for (s, k) |*row, y_k| {
                        row[c] *= @exp(g_log);
                        seen += row[c] * y_k;
                    }
                    for (s, k, q) |*row, y_k, y_q| {
                        row[c] += y_k * (v - seen) * beta;
                        o[c] += row[c] * y_q / @sqrt(@as(f64, head));
                    }
                }
                var sum: f64 = 0;
                for (o) |v| sum += v * v;
                const size = 1 / @sqrt(sum / head + 1e-6);
                for (&o, 0..) |*v, c| {
                    if (e.trace) |t| t.put(.read, h * head + c, v.*);
                    v.* *= size * l.norm[c] * sigmoid(apply(l.in_z, x, all * head + c));
                    if (e.trace) |t| t.put(.gated, h * head + c, v.*);
                }
                for (y, 0..) |*to, i| for (o, 0..) |v, c| {
                    to.* += @as(f64, l.out.v[i * values + all * head + c]) * v;
                };
            }
        }
        if (e.trace) |t| t.row += 1;
    }
};
