//! The host side of the hyper connection programs: the forms of the residual, the weights and the
//! results in card memory and in L1, see hyper.zig.

const std = @import("std");
const hyper = @import("hyper.zig");
const shared = @import("shared.zig");

pub const rows = 32;
const streams = hyper.streams;
const values = 1024;

/// The place of row `r` and column `c` in a tile: four faces of 16 x 16 values, row by row.
pub fn place(r: usize, c: usize) usize {
    return (r / 16 * 2 + c / 16) * 256 + r % 16 * 16 + c % 16;
}

/// Where chunk `i` of a stream is: its bank and the offset in the bank.
pub const Spot = struct { bank: u3, offset: u32 };

pub fn spot(address: u32, i: u32, bytes: u32) Spot {
    const offset = address + i / 8 * bytes;
    return .{ .bank = @intCast((i + shared.bankTurn(offset)) % 8), .offset = offset };
}

pub fn toBf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7fff + (b >> 16 & 1)) >> 16);
}

pub fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn put16(out: []u8, at: usize, v: f32) void {
    std.mem.writeInt(u16, out[2 * at ..][0..2], toBf16(v), .little);
}

/// The residual of 32 rows as FP32 tiles. A row of `x` holds the four streams one after the other.
pub fn residualTiles(out: []u8, x: []const f32, columns: usize) void {
    const width = 32 * columns;
    std.debug.assert(x.len == rows * streams * width and out.len == columns * hyper.column_bytes);
    for (0..rows) |r| for (0..streams) |s| for (0..width) |c| {
        const tile = c / 32 * streams + s;
        const v = x[(r * streams + s) * width + c];
        std.mem.writeInt(u32, out[4 * (tile * values + place(r, c % 32)) ..][0..4], @bitCast(v), .little);
    };
}

pub fn residualOf(x: []f32, bytes: []const u8, columns: usize) void {
    const width = 32 * columns;
    std.debug.assert(x.len == rows * streams * width and bytes.len == columns * hyper.column_bytes);
    for (0..rows) |r| for (0..streams) |s| for (0..width) |c| {
        const tile = c / 32 * streams + s;
        x[(r * streams + s) * width + c] = @bitCast(std.mem.readInt(u32, bytes[4 * (tile * values + place(r, c % 32)) ..][0..4], .little));
    };
}

/// 32 rows of `width` values as BF16 tiles.
pub fn narrowTiles(out: []u8, x: []const f32, width: usize) void {
    std.debug.assert(width % 32 == 0 and x.len == rows * width and out.len >= width / 32 * hyper.narrow_tile);
    for (0..rows) |r| for (0..width) |c| put16(out, c / 32 * values + place(r, c % 32), x[r * width + c]);
}

pub fn narrowOf(x: []f32, bytes: []const u8, width: usize) void {
    std.debug.assert(width % 32 == 0 and x.len == rows * width and bytes.len >= width / 32 * hyper.narrow_tile);
    for (0..rows) |r| for (0..width) |c| {
        x[r * width + c] = fromBf16(std.mem.readInt(u16, bytes[2 * (c / 32 * values + place(r, c % 32)) ..][0..2], .little));
    };
}

/// The norm weights of the four streams. One tile has two tile columns: four rows with the weights
/// of each stream for the even column, then the same for the odd column.
pub fn normTiles(out: []u8, w: []const f32, columns: usize) void {
    const width = 32 * columns;
    std.debug.assert(w.len == streams * width and out.len >= (columns + 1) / 2 * hyper.narrow_tile);
    @memset(out, 0);
    for (0..columns) |c| for (0..streams) |s| for (0..4) |r| for (0..32) |i| {
        put16(out, c / 2 * values + place((c % 2 * streams + s) * 4 + r, i), w[s * width + 32 * c + i]);
    };
}

/// The stream whose factor column `c` of a factor tile holds.
pub fn factorStream(c: usize) usize {
    return c / 16 * 2 + c % 2;
}

/// The factors of the four streams of row `r` in a tile of FP32 or BF16 values.
pub fn factorsOf(comptime T: type, bytes: []const u8, r: usize) [streams]f32 {
    var f: [streams]f32 = undefined;
    for (&f, 0..) |*v, s| {
        const at = place(r, s / 2 * 16 + s % 2);
        v.* = if (T == f32)
            @bitCast(std.mem.readInt(u32, bytes[4 * at ..][0..4], .little))
        else
            fromBf16(std.mem.readInt(u16, bytes[2 * at ..][0..2], .little));
    }
    return f;
}

/// 16 values with one exponent and seven bits for each, rounded to the nearest value.
pub fn packGroup(v: *const [16]f32, exponent: *u8, out: *[16]u8) void {
    var top: f32 = 0;
    for (v) |x| top = @max(top, @abs(x));
    if (top < 0x1p-100) {
        exponent.* = 0;
        @memset(out, 0);
        return;
    }
    var e: i32 = std.math.ilogb(top);
    if (@round(std.math.scalbn(top, 6 - e)) > 127) e += 1;
    exponent.* = @intCast(e + 127);
    for (v, out) |x, *o| {
        const m: u8 = @intFromFloat(@round(std.math.scalbn(@abs(x), 6 - e)));
        o.* = if (m == 0) 0 else m | (if (x < 0) @as(u8, 0x80) else 0);
    }
}

/// The weights of one connection, row by row. `down` and `up` have 32 times `Shape.low` outputs and
/// inputs, the wide side of all matrices has the four streams one after the other.
pub const Weights = struct {
    shape: hyper.Shape,
    norm: []const f32,
    down: []const f32,
    inject: []const f32,
    up: []const f32,

    fn width(w: Weights) usize {
        return 32 * w.shape.columns;
    }

    /// The weight of output `o` of a block of four tiles and input `i` of input tile `k`.
    fn downAt(w: Weights, o: usize, k: usize, i: usize) f32 {
        const wide = streams * w.width();
        const in = k % streams * w.width() + k / streams * 32 + i;
        const rank = 32 * w.shape.low;
        if (o < rank) return w.down[o * wide + in] / 4;
        if (o < rank + 32) return w.inject[factorStream(o - rank) * wide + in] / 4;
        return 0;
    }

    fn upAt(w: Weights, block: usize, o: usize, k: usize, i: usize) f32 {
        const out = o / 32 * w.width() + block * 32 + o % 32;
        return w.up[out * 32 * w.shape.low + k * 32 + i];
    }
};

pub const Side = enum { down, up };

pub fn matrixBytes(shape: hyper.Shape, side: Side) usize {
    const n = if (side == .down) shape.downRows() else shape.upRows();
    return @as(usize, hyper.chunksOf(n, shared.chunk_rows)) * shared.chunk_bytes;
}

/// The weight stream of `down` with the gains, or of `up`. A row of four tiles has the exponents
/// of its tiles first and then their values.
pub fn packMatrix(out: []u8, w: Weights, side: Side) void {
    std.debug.assert(out.len == matrixBytes(w.shape, side));
    @memset(out, 0);
    const inner: usize = if (side == .down) streams * w.shape.columns else w.shape.low;
    const blocks: usize = if (side == .down) w.shape.downBlocks() else w.shape.columns;
    for (0..blocks) |b| for (0..inner) |k| {
        const row = out[(b * inner + k) * shared.row_bytes ..][0..shared.row_bytes];
        for (0..128) |o| for (0..2) |half| {
            var v: [16]f32 = undefined;
            for (&v, 0..) |*x, i| x.* = if (side == .down) w.downAt(b * 128 + o, k, half * 16 + i) else w.upAt(b, o, k, half * 16 + i);
            const line = o / 32 * 64 + (o % 32 / 16 * 2 + half) * 16 + o % 16;
            packGroup(&v, &row[line], row[256 + line * 16 ..][0..16]);
        };
    };
}

/// The value of weight `i` of a group.
pub fn weightOf(exponent: u8, byte: u8) f32 {
    const m: f32 = @floatFromInt(byte & 0x7f);
    const v = std.math.scalbn(m, @as(i32, exponent) - 127 - 6);
    return if (byte & 0x80 != 0) -v else v;
}

/// The weights that the streams of `packMatrix` hold, so that the error of the format and the error
/// of the tile can be told apart. The norm weights stay the same.
pub fn roundedWeights(gpa: std.mem.Allocator, w: Weights, down_stream: []const u8, up_stream: []const u8) !Weights {
    const wide = streams * w.width();
    const rank = 32 * w.shape.low;
    const down = try gpa.alloc(f32, rank * wide);
    const inject = try gpa.alloc(f32, streams * wide);
    const up = try gpa.alloc(f32, wide * rank);
    for (0..wide) |c| {
        const k = c % w.width() / 32 * streams + c / w.width();
        const i = c % 32;
        for (0..rank) |o| down[o * wide + c] = 4 * streamWeight(down_stream, streams * w.shape.columns, o, k, i);
        for (0..streams) |s| inject[s * wide + c] = 4 * streamWeight(down_stream, streams * w.shape.columns, rank + s / 2 * 16 + s % 2, k, i);
        const block = c % w.width() / 32;
        for (0..rank) |o| up[c * rank + o] = streamWeight(up_stream, w.shape.low, block * 128 + c / w.width() * 32 + i, o / 32, o % 32);
    }
    return .{ .shape = w.shape, .norm = w.norm, .down = down, .inject = inject, .up = up };
}

fn streamWeight(bytes: []const u8, inner: usize, o: usize, k: usize, i: usize) f32 {
    const row = bytes[(o / 128 * inner + k) * shared.row_bytes ..][0..shared.row_bytes];
    const line = o % 128 / 32 * 64 + (o % 32 / 16 * 2 + i / 16) * 16 + o % 16;
    return weightOf(row[line], row[256 + line * 16 + i % 16]);
}

/// What the host computes in f64 for 32 rows, step by step.
pub const Exact = struct {
    factor: []f64,
    n: []f64,
    low: []f64,
    gain: []f64,
    x: []f64,
    result: []f64,

    pub fn init(gpa: std.mem.Allocator, w: Weights, residual: []const f32, y: []const f32) !Exact {
        const width = w.width();
        const wide = streams * width;
        const rank = 32 * w.shape.low;
        const e: Exact = .{
            .factor = try gpa.alloc(f64, rows * streams),
            .n = try gpa.alloc(f64, rows * wide),
            .low = try gpa.alloc(f64, rows * rank),
            .gain = try gpa.alloc(f64, rows * streams),
            .x = try gpa.alloc(f64, rows * width),
            .result = try gpa.alloc(f64, rows * wide),
        };
        for (0..rows) |r| {
            const in = residual[r * wide ..][0..wide];
            const n = e.n[r * wide ..][0..wide];
            for (0..streams) |s| {
                var sum: f64 = 0;
                for (in[s * width ..][0..width]) |v| sum += @as(f64, v) * v;
                const f = 1 / @sqrt(sum / @as(f64, @floatFromInt(width)) + 1e-6);
                e.factor[r * streams + s] = f;
                for (n[s * width ..][0..width], in[s * width ..][0..width], w.norm[s * width ..][0..width]) |*o, v, g| o.* = v * f * (1 + @as(f64, g));
            }
            const low = e.low[r * rank ..][0..rank];
            for (low, 0..) |*o, i| {
                const a = dot(w.down[i * wide ..][0..wide], n) / 4;
                o.* = a * sigmoid(a);
            }
            const x = e.x[r * width ..][0..width];
            @memset(x, 0);
            for (0..wide) |i| x[i % width] += sigmoid(dot(w.up[i * rank ..][0..rank], low)) * n[i] / 4;
            for (0..streams) |s| {
                const g = 2 * sigmoid(dot(w.inject[s * wide ..][0..wide], n) / 4);
                e.gain[r * streams + s] = g;
                for (0..width) |c| e.result[(r * streams + s) * width + c] = @as(f64, in[s * width + c]) + g * y[r * width + c];
            }
        }
        return e;
    }
};

fn dot(a: []const f32, b: []const f64) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @as(f64, x) * y;
    return sum;
}

fn sigmoid(a: f64) f64 {
    return 1 / (1 + @exp(-a));
}

/// The error of `got`: the length of the difference divided by the length of `want`, the largest
/// difference divided by the root mean square of `want`, and the factor that fits best.
pub const Difference = struct {
    relative: f64,
    largest: f64,
    scale: f64,

    pub fn of(want: []const f64, got: []const f32) Difference {
        var ww: f64 = 0;
        var gw: f64 = 0;
        var dd: f64 = 0;
        var top: f64 = 0;
        for (want, got) |w, g| {
            ww += w * w;
            gw += w * g;
            dd += (g - w) * (g - w);
            top = @max(top, @abs(g - w));
        }
        const mean = @sqrt(ww / @as(f64, @floatFromInt(want.len)));
        return .{ .relative = @sqrt(dd / ww), .largest = top / mean, .scale = gw / ww };
    }
};
