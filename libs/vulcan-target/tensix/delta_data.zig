//! The host side of the delta net core on one tile: texts for tests, the inputs of a chunk in the
//! form of the tile, and the rule of the net in f64. The rule takes one row at a time and shares
//! nothing with the lists of delta_plan.zig.

const std = @import("std");
const hyper_data = @import("hyper_data.zig");
const plan = @import("delta_plan.zig");

const place = hyper_data.place;
pub const key_columns = 32 * plan.parts;
pub const columns = 32;

/// How the values of a made up text look.
pub const Kind = struct {
    /// The part that all keys and queries share, against a random part of size one.
    same: f32 = 1,
    /// The mean of b, and the spread of a.
    write: f32 = 0,
    spread: f32 = 2,
    bias: ?f32 = null,
};

/// A text for one head and 32 of its value columns.
pub const Text = struct {
    head: plan.Head,
    q: [][key_columns]f32,
    k: [][key_columns]f32,
    v: [][columns]f32,
    a: []f32,
    b: []f32,

    pub fn init(arena: std.mem.Allocator, rows: usize, seed: u64, kind: Kind) !Text {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const t: Text = .{
            .head = .{ .column = @intCast(seed % 12), .bias = kind.bias orelse -3 + r.float(f32), .rate = 0.3 + r.float(f32) },
            .q = try arena.alloc([key_columns]f32, rows),
            .k = try arena.alloc([key_columns]f32, rows),
            .v = try arena.alloc([columns]f32, rows),
            .a = try arena.alloc(f32, rows),
            .b = try arena.alloc(f32, rows),
        };
        // Keys and queries of a head look alike, so the rows of a chunk change each other.
        var common: [key_columns]f32 = undefined;
        for (&common) |*x| x.* = narrowed(r.floatNorm(f32));
        for (0..rows) |i| {
            // Some rows are so small that the 1e-6 under the root counts, and some are zero.
            const size: f32 = switch (i % 37) {
                20 => 1e-4,
                30 => 0,
                else => std.math.pow(f32, 1.5, @as(f32, @floatFromInt(i % 11)) - 5),
            };
            const key_size: f32 = if (size < 1e-3) size else 1 / size;
            for (&t.q[i], &t.k[i], common) |*q, *k, c| {
                q.* = narrowed((c * kind.same + r.floatNorm(f32)) * size);
                k.* = narrowed((c * kind.same + r.floatNorm(f32)) * key_size);
            }
            for (&t.v[i]) |*v| v.* = narrowed(r.floatNorm(f32));
            t.a[i] = narrowed(r.floatNorm(f32) * kind.spread);
            t.b[i] = narrowed(kind.write + r.floatNorm(f32) * 2);
        }
        return t;
    }

    fn narrowed(v: f32) f32 {
        return hyper_data.fromBf16(hyper_data.toBf16(v));
    }

    /// The inputs of the chunk that starts at the row `first`, for `plan.Chunk.at`. The rows without
    /// tokens and the columns of other heads get values that would do harm.
    pub fn chunk(t: *const Text, first: usize, count: u32, out: *[plan.Chunk.input_bytes]u8) void {
        const c: plan.Chunk = .at(0, count);
        for (0..32) |r| for (0..32) |i| {
            const some = r < count;
            for (0..plan.parts) |p| {
                const at = p * plan.narrow + 2 * place(r, i);
                const q: f32 = if (some) t.q[first + r][32 * p + i] else 0.5;
                const k: f32 = if (some) t.k[first + r][32 * p + i] else -0.25;
                std.mem.writeInt(u16, out[c.q + at ..][0..2], hyper_data.toBf16(q), .little);
                std.mem.writeInt(u16, out[c.k + at ..][0..2], hyper_data.toBf16(k), .little);
            }
            put(out, c.v, r, i, if (some) t.v[first + r][i] else 7);
            const ab: f32 = if (!some)
                3
            else if (i == t.head.column)
                t.a[first + r]
            else if (i == t.head.column + plan.Head.b_column)
                t.b[first + r]
            else
                -3;
            put(out, c.ab, r, i, ab);
        };
    }
};

fn put(out: []u8, tile: usize, r: usize, c: usize, v: f32) void {
    std.mem.writeInt(u32, out[tile + 4 * place(r, c) ..][0..4], @bitCast(v), .little);
}

/// The value at row `r` and column `c` of an FP32 tile.
pub fn get(tile: []const u8, r: usize, c: usize) f32 {
    return @bitCast(std.mem.readInt(u32, tile[4 * place(r, c) ..][0..4], .little));
}

/// The sums of a comparison.
pub const Difference = struct {
    off: f64 = 0,
    size: f64 = 0,

    pub fn add(d: *Difference, want: f64, got: f64) void {
        d.off += (got - want) * (got - want);
        d.size += want * want;
    }

    /// The error against the size of the exact values. A value that is no number gives infinity.
    pub fn relative(d: Difference) f64 {
        const e = @sqrt(d.off / @max(d.size, 1e-300));
        return if (e == e) e else std.math.inf(f64);
    }
};

/// The rule of the net, one row after the other.
pub const Exact = struct {
    s: [key_columns][columns]f64 = @splat(@splat(0)),

    fn unit(x: *const [key_columns]f32) [key_columns]f64 {
        var sum: f64 = 1e-6;
        for (x) |v| sum += @as(f64, v) * v;
        var out: [key_columns]f64 = undefined;
        for (&out, x) |*o, v| o.* = v / @sqrt(sum);
        return out;
    }

    /// Takes the row `i` and gives what the query reads after the write.
    pub fn step(e: *Exact, t: *const Text, i: usize) [columns]f64 {
        const q = unit(&t.q[i]);
        const k = unit(&t.k[i]);
        const beta = 1 / (1 + @exp(-@as(f64, t.b[i])));
        const g = -@as(f64, t.head.rate) * @log(1 + @exp(@as(f64, t.a[i]) + t.head.bias));
        var seen: [columns]f64 = @splat(0);
        for (&e.s, k) |*row, x| for (row, &seen) |*s, *m| {
            s.* *= @exp(g);
            m.* += s.* * x;
        };
        var out: [columns]f64 = @splat(0);
        for (&e.s, k, q) |*row, x, y| for (row, seen, t.v[i], &out) |*s, m, v, *o| {
            s.* += x * (v - m) * beta;
            o.* += s.* * y / @sqrt(@as(f64, key_columns));
        };
        return out;
    }

    /// Compares the state with its four tiles, which have the value columns as rows.
    pub fn compare(e: *const Exact, tiles: *const [plan.parts * plan.wide]u8) Difference {
        var d: Difference = .{};
        for (0..key_columns) |k| for (0..columns) |v| d.add(e.s[k][v], get(tiles[k / 32 * plan.wide ..][0..plan.wide], v, k % 32));
        return d;
    }
};
