//! The data of the whole card programs, see grid.zig: random weights and residuals, their forms in
//! card memory, and the comparison of what the tiles made with exact math. A `memory` is a card or a
//! model of one. It has `readTile`, `readBank` and `writeBank`.

const std = @import("std");
const grid = @import("grid.zig");
const grid_plan = @import("grid_plan.zig");
const hyper = @import("hyper.zig");
const data = @import("hyper_data.zig");
const shared = @import("shared.zig");

const Allocator = std.mem.Allocator;
const at = grid.at;
const streams = grid.streams;
const blocks = grid.row_blocks;
const rows = data.rows;

/// A stream in card memory with its bytes.
pub const Blob = struct { address: u32, chunk: u32, bytes: []const u8 };

/// One connection: what the host computes from the weights as the card has them.
pub const Connection = struct {
    weights: data.Weights,
    blobs: []const Blob,
    /// y and the exact values of each block of 32 rows.
    y: [blocks][]const f32,
    exact: [blocks]data.Exact,
    /// The residual before the connection.
    before: [blocks][]const f32,
};

pub const Problem = struct {
    shape: hyper.Shape,
    residual: Blob,
    connections: []Connection,

    /// Makes `count` connections one after the other. Each one gets the exact residual of the one
    /// before.
    pub fn init(arena: Allocator, shape: hyper.Shape, card: grid_plan.Card, seed: u64) !Problem {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const width = 32 * shape.columns;
        const wide = streams * width;
        var before: [blocks][]const f32 = undefined;
        for (&before, 0..) |*b, k| {
            const x = try normal(arena, r, rows * wide, 1, false);
            // The size of a stream changes from row to row and from stream to stream.
            for (0..rows * streams) |i| for (x[i * width ..][0..width]) |*v| {
                v.* *= std.math.pow(f32, 1.7, @as(f32, @floatFromInt((i + 5 * k) % 13)) - 5);
            };
            b.* = x;
        }
        const p: Problem = .{
            .shape = shape,
            .residual = .{ .address = card.residual, .chunk = hyper.column_bytes, .bytes = try residualBytes(arena, shape, before) },
            .connections = try arena.alloc(Connection, card.connections.len),
        };
        for (p.connections, card.connections) |*c, to| {
            c.* = try connection(arena, r, shape, to, before);
            for (&before, c.exact) |*b, e| {
                const x = try arena.alloc(f32, e.result.len);
                for (x, e.result) |*o, v| o.* = @floatCast(v);
                b.* = x;
            }
        }
        return p;
    }

    /// Writes the weights, the residual and the outputs of the blocks to card memory.
    pub fn place(p: Problem, memory: anytype) !void {
        try put(memory, p.residual);
        for (p.connections) |c| for (c.blobs) |b| try put(memory, b);
    }
};

fn normal(arena: Allocator, r: std.Random, n: usize, size: f32, narrow: bool) ![]f32 {
    const out = try arena.alloc(f32, n);
    for (out) |*v| {
        v.* = r.floatNorm(f32) * size;
        if (narrow) v.* = data.fromBf16(data.toBf16(v.*));
    }
    return out;
}

fn root(n: usize) f32 {
    return @sqrt(@as(f32, @floatFromInt(n)));
}

fn connection(arena: Allocator, r: std.Random, shape: hyper.Shape, to: grid_plan.Connection, before: [blocks][]const f32) !Connection {
    const width = 32 * shape.columns;
    const wide = streams * width;
    const rank = 32 * shape.low;
    const w: data.Weights = .{
        .shape = shape,
        .norm = try normal(arena, r, wide, 0.2, true),
        .down = try normal(arena, r, rank * wide, 6 / root(wide), false),
        .inject = try normal(arena, r, streams * wide, 6 / root(wide), false),
        .up = try normal(arena, r, wide * rank, 3 / root(rank), false),
    };
    const down = try arena.alloc(u8, data.matrixBytes(shape, .down));
    const up = try arena.alloc(u8, data.matrixBytes(shape, .up));
    data.packMatrix(down, w, .down);
    data.packMatrix(up, w, .up);
    const card = try weightBytes(arena, w, down, up);
    var c: Connection = .{ .weights = try data.roundedWeights(arena, w, down, up), .blobs = undefined, .y = undefined, .exact = undefined, .before = before };
    for (&c.y, &c.exact, before) |*y, *e, x| {
        y.* = try normal(arena, r, rows * width, 0.7, true);
        e.* = try .init(arena, c.weights, x, y.*);
    }
    c.blobs = try arena.dupe(Blob, &.{
        .{ .address = to.norm, .chunk = grid.narrow_tile, .bytes = card.norm },
        .{ .address = to.down, .chunk = grid_plan.weight_chunk, .bytes = card.down },
        .{ .address = to.up, .chunk = grid_plan.weight_chunk, .bytes = card.up },
        .{ .address = to.y, .chunk = blocks * grid.narrow_tile, .bytes = try pairBytes(arena, shape, c.y) },
    });
    return c;
}

/// The three streams of a connection in card memory. The first goes in chunks of
/// `grid.narrow_tile`, the others in chunks of `grid_plan.weight_chunk`.
pub const CardWeights = struct { norm: []const u8, down: []const u8, up: []const u8 };

/// `down` and `up` are the results of `packMatrix` for `w`.
pub fn weightBytes(arena: Allocator, w: data.Weights, down: []const u8, up: []const u8) !CardWeights {
    return .{ .norm = try normBytes(arena, w), .down = try downBytes(arena, w.shape, down), .up = try upBytes(arena, w.shape, up) };
}

/// The tiles of a column follow each other, the first block of rows before the second.
fn residualBytes(arena: Allocator, shape: hyper.Shape, x: [blocks][]const f32) ![]u8 {
    const size = hyper.column_bytes;
    const out = try arena.alloc(u8, shape.columns * blocks * size);
    const tiles = try arena.alloc(u8, shape.columns * size);
    for (x, 0..) |v, b| {
        data.residualTiles(tiles, v, shape.columns);
        for (0..shape.columns) |c| @memcpy(out[(c * blocks + b) * size ..][0..size], tiles[c * size ..][0..size]);
    }
    return out;
}

fn pairBytes(arena: Allocator, shape: hyper.Shape, x: [blocks][]const f32) ![]u8 {
    const size = grid.narrow_tile;
    const out = try arena.alloc(u8, shape.columns * blocks * size);
    const tiles = try arena.alloc(u8, shape.columns * size);
    for (x, 0..) |v, b| {
        data.narrowTiles(tiles, v, 32 * shape.columns);
        for (0..shape.columns) |c| @memcpy(out[(c * blocks + b) * size ..][0..size], tiles[c * size ..][0..size]);
    }
    return out;
}

/// One tile for each column, with the weights of the column in its upper half.
fn normBytes(arena: Allocator, w: data.Weights) ![]u8 {
    const columns = w.shape.columns;
    const out = try arena.alloc(u8, columns * grid.narrow_tile);
    for (0..columns) |c| {
        var own: [streams * 32]f32 = undefined;
        for (0..streams) |s| @memcpy(own[32 * s ..][0..32], w.norm[32 * (s * columns + c) ..][0..32]);
        data.normTiles(out[c * grid.narrow_tile ..][0..grid.narrow_tile], &own, 1);
    }
    return out;
}

/// The rows of `down` that belong to one column follow each other, block by block.
fn downBytes(arena: Allocator, shape: hyper.Shape, matrix: []const u8) ![]u8 {
    const own = shape.downBlocks() * streams;
    return columnRows(arena, shape.columns, own, matrix, struct {
        fn from(columns: usize, c: usize, i: usize) usize {
            return i / streams * streams * columns + c * streams + i % streams;
        }
    }.from);
}

fn upBytes(arena: Allocator, shape: hyper.Shape, matrix: []const u8) ![]u8 {
    const low = shape.low;
    const out = try arena.alloc(u8, chunkBytes(shape.columns, low));
    @memset(out, 0);
    for (0..shape.columns) |c| @memcpy(out[c * chunkBytes(1, low) ..][0 .. low * shared.row_bytes], matrix[c * low * shared.row_bytes ..][0 .. low * shared.row_bytes]);
    return out;
}

fn chunkBytes(columns: usize, count: u32) usize {
    return columns * grid_plan.weightParts(count) * grid_plan.weight_chunk;
}

fn columnRows(arena: Allocator, columns: usize, count: u32, matrix: []const u8, comptime from: fn (usize, usize, usize) usize) ![]u8 {
    const out = try arena.alloc(u8, chunkBytes(columns, count));
    @memset(out, 0);
    for (0..columns) |c| for (0..count) |i| {
        const there = out[c * chunkBytes(1, count) + i * shared.row_bytes ..][0..shared.row_bytes];
        @memcpy(there, matrix[from(columns, c, i) * shared.row_bytes ..][0..shared.row_bytes]);
    };
    return out;
}

pub fn put(memory: anytype, b: Blob) !void {
    var i: u32 = 0;
    while (i * b.chunk < b.bytes.len) : (i += 1) {
        const s = data.spot(b.address, i, b.chunk);
        try memory.writeBank(s.bank, s.offset, b.bytes[i * b.chunk ..][0..@min(b.chunk, b.bytes.len - i * b.chunk)]);
    }
}

pub fn fetch(memory: anytype, address: u32, chunk: u32, out: []u8) !void {
    var i: u32 = 0;
    while (i * chunk < out.len) : (i += 1) {
        const s = data.spot(address, i, chunk);
        try memory.readBank(s.bank, s.offset, out[i * chunk ..][0..@min(chunk, out.len - i * chunk)]);
    }
}

// The comparison.

/// The error of a value over all tiles, and the first tile that is over the limit.
pub const Result = struct {
    name: []const u8,
    limit: f64,
    /// The length of the difference divided by the length of the exact values.
    all: f64,
    /// The factor that fits best. Values that are cut and not rounded are too small.
    scale: f64 = 1,
    worst: f64 = 0,
    worst_tile: usize = 0,
    first_wrong: ?usize = null,
    wrong_tiles: usize = 0,

    pub fn good(r: Result) bool {
        return r.first_wrong == null;
    }
};

const max_bias = 0.001;

/// Collects the values of one kind, tile by tile.
const Meter = struct {
    name: []const u8,
    limit: f64,
    ww: f64 = 0,
    gw: f64 = 0,
    dd: f64 = 0,
    own_w: f64 = 0,
    own_d: f64 = 0,
    out: Result,

    fn init(name: []const u8, limit: f64) Meter {
        return .{ .name = name, .limit = limit, .out = .{ .name = name, .limit = limit, .all = 0 } };
    }

    fn add(m: *Meter, want: f64, got: f32) void {
        const d = got - want;
        m.gw += want * got;
        m.own_w += want * want;
        // A value that is no number is wrong too.
        m.own_d += if (std.math.isFinite(got)) d * d else std.math.inf(f64);
    }

    fn end(m: *Meter, tile: usize) void {
        const relative = if (m.own_w == 0) m.own_d else @sqrt(m.own_d / m.own_w);
        if (relative > m.out.worst) {
            m.out.worst = relative;
            m.out.worst_tile = tile;
        }
        if (relative > m.limit) {
            if (m.out.first_wrong == null) m.out.first_wrong = tile;
            m.out.wrong_tiles += 1;
        }
        m.ww += m.own_w;
        m.dd += m.own_d;
        m.own_w = 0;
        m.own_d = 0;
    }

    fn done(m: *Meter) Result {
        m.out.all = @sqrt(m.dd / m.ww);
        if (m.gw != 0) m.out.scale = m.gw / m.ww;
        if (@abs(m.out.scale - 1) > max_bias and m.out.first_wrong == null) {
            m.out.first_wrong = m.out.worst_tile;
            m.out.wrong_tiles = 1;
        }
        return m.out;
    }
};

fn wideAt(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

fn narrowAt(bytes: []const u8, i: usize) f32 {
    return data.fromBf16(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
}

/// The column of a factor tile that holds stream `s` first.
fn factorColumn(s: usize) usize {
    return s / 2 * 16 + s % 2;
}

pub const Checker = struct {
    arena: Allocator,
    plan: grid_plan.Plan,
    problem: Problem,

    pub const max_results = 3;

    fn width(k: Checker) usize {
        return 32 * k.problem.shape.columns;
    }

    /// The limit of a value that has only the errors of FP32 in the first connection. Later ones
    /// start from the residual of the tiles, which has the errors of the gains.
    fn near(k: Checker, first: f64) f64 {
        return if (k.problem.connections.len == 1) first else 0.003;
    }

    fn columnTiles(k: Checker) []const grid_plan.Tile {
        return k.plan.tiles[0..k.problem.shape.columns];
    }

    /// Compares what the step `step` of the last connection left in the tiles.
    pub fn step(k: Checker, memory: anytype, step_index: usize, out: *[max_results]Result) ![]Result {
        const c = k.problem.connections[k.problem.connections.len - 1];
        switch (step_index) {
            0 => out[0] = try k.squares(memory, c),
            1 => out[0] = try k.factors(memory, c),
            2 => out[0] = try k.norm(memory, c),
            3 => out[0] = try k.partial(memory, c),
            4 => {
                out[0] = try k.low(memory, c);
                out[1] = try k.gains(memory, c);
                return out[0..2];
            },
            5 => {
                out[0] = try k.xHere(memory, c);
                out[1] = try k.xInCard(memory, k.problem.connections.len - 1);
                return out[0..2];
            },
            else => {
                out[0] = try k.residual(memory, c, false);
                out[1] = try k.residual(memory, c, true);
                if (k.problem.connections.len != 1) return out[0..2];
                out[2] = try k.bits(memory, c);
                return out[0..3];
            },
        }
        return out[0..1];
    }

    fn squares(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("squares", k.near(1e-6));
        const w = k.width();
        for (k.columnTiles(), 0..) |_, t| {
            var bytes: [at.factor_bytes]u8 = undefined;
            try memory.readTile(t, at.squares, &bytes);
            for (0..blocks) |b| for (0..rows) |r| for (0..streams) |s| {
                var want: f64 = 0;
                for (c.before[b][(r * streams + s) * w + 32 * t ..][0..32]) |v| want += @as(f64, v) * v;
                var got: f64 = 0;
                for (0..8) |i| got += wideAt(bytes[b * grid.wide_tile ..], data.place(r, factorColumn(s) + 2 * i));
                m.add(want, @floatCast(got));
            };
            m.end(t);
        }
        return m.done();
    }

    /// All eight columns of a place hold the same factor.
    fn factors(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("factors", k.near(1e-5));
        for (k.columnTiles(), 0..) |_, t| {
            var bytes: [at.factor_bytes]u8 = undefined;
            try memory.readTile(t, at.factors, &bytes);
            for (0..blocks) |b| for (0..rows) |r| for (0..32) |i| {
                m.add(c.exact[b].factor[r * streams + data.factorStream(i)], wideAt(bytes[b * grid.wide_tile ..], data.place(r, i)));
            };
            m.end(t);
        }
        return m.done();
    }

    fn norm(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("n", 0.0025);
        const w = k.width();
        for (k.columnTiles(), 0..) |_, t| {
            var bytes: [blocks * streams * grid.narrow_tile]u8 = undefined;
            try memory.readTile(t, at.n, &bytes);
            for (0..blocks) |b| for (0..streams) |s| for (0..rows) |r| for (0..32) |i| {
                m.add(c.exact[b].n[(r * streams + s) * w + 32 * t + i], narrowAt(bytes[(b * streams + s) * grid.narrow_tile ..], data.place(r, i)));
            };
            m.end(t);
        }
        return m.done();
    }

    /// The products of one column only, before the sum over the tiles.
    fn partial(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("partial products", 0.005);
        const w = k.width();
        const shape = k.problem.shape;
        const bytes = try k.arena.alloc(u8, blocks * (shape.low + 1) * grid.narrow_tile);
        for (k.columnTiles(), 0..) |_, t| {
            try memory.readTile(t, at.partial, bytes);
            for (0..blocks) |b| for (0..shape.low + 1) |o| for (0..rows) |r| for (0..32) |i| {
                const line = if (o < shape.low) c.weights.down[(32 * o + i) * streams * w ..] else c.weights.inject[data.factorStream(i) * streams * w ..];
                var want: f64 = 0;
                for (0..streams) |s| {
                    const v = line[s * w + 32 * t ..][0..32];
                    for (v, c.exact[b].n[(r * streams + s) * w + 32 * t ..][0..32]) |x, y| want += x * y;
                }
                m.add(want / 4, narrowAt(bytes[(b * (shape.low + 1) + o) * grid.narrow_tile ..], data.place(r, i)));
            };
            m.end(t);
        }
        return m.done();
    }

    fn low(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("low", 0.006);
        const shape = k.problem.shape;
        const bytes = try k.arena.alloc(u8, blocks * (shape.low + 1) * grid.narrow_tile);
        for (k.columnTiles(), 0..) |_, t| {
            try memory.readTile(t, at.low, bytes);
            for (0..blocks) |b| for (0..shape.low) |o| for (0..rows) |r| for (0..32) |i| {
                m.add(c.exact[b].low[r * 32 * shape.low + 32 * o + i], narrowAt(bytes[(b * (shape.low + 1) + o) * grid.narrow_tile ..], data.place(r, i)));
            };
            m.end(t);
        }
        return m.done();
    }

    fn gains(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("gains", 0.005);
        for (k.columnTiles(), 0..) |_, t| {
            for (0..blocks) |b| {
                const bytes = try k.gainTile(memory, t, b);
                for (0..rows) |r| for (0..32) |i| m.add(c.exact[b].gain[r * streams + data.factorStream(i)], narrowAt(&bytes, data.place(r, i)));
            }
            m.end(t);
        }
        return m.done();
    }

    fn gainTile(k: Checker, memory: anytype, t: usize, b: usize) ![grid.narrow_tile]u8 {
        const shape = k.problem.shape;
        var bytes: [grid.narrow_tile]u8 = undefined;
        try memory.readTile(t, @intCast(at.low + (b * (shape.low + 1) + shape.low) * grid.narrow_tile), &bytes);
        return bytes;
    }

    fn addPair(k: Checker, m: *Meter, exact: [blocks]data.Exact, t: usize, bytes: []const u8) void {
        const w = k.width();
        for (0..blocks) |b| for (0..rows) |r| for (0..32) |i| {
            m.add(exact[b].x[r * w + 32 * t + i], narrowAt(bytes[b * grid.narrow_tile ..], data.place(r, i)));
        };
        m.end(t);
    }

    fn xHere(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("x in the tiles", 0.006);
        for (k.columnTiles(), 0..) |_, t| {
            var bytes: [blocks * grid.narrow_tile]u8 = undefined;
            try memory.readTile(t, at.x, &bytes);
            k.addPair(&m, c.exact, t, &bytes);
        }
        return m.done();
    }

    /// The block input that connection `i` left in card memory.
    pub fn xInCard(k: Checker, memory: anytype, i: usize) !Result {
        var m: Meter = .init("x in card memory", 0.006);
        const pair = blocks * grid.narrow_tile;
        const bytes = try k.arena.alloc(u8, k.problem.shape.columns * pair);
        try fetch(memory, k.plan.card.connections[i].x, pair, bytes);
        for (k.columnTiles(), 0..) |_, t| k.addPair(&m, k.problem.connections[i].exact, t, bytes[t * pair ..][0..pair]);
        return m.done();
    }

    fn residual(k: Checker, memory: anytype, c: Connection, in_card: bool) !Result {
        var m: Meter = .init(if (in_card) "residual in card memory" else "residual in the tiles", 0.001);
        const w = k.width();
        const all = try k.arena.alloc(u8, k.problem.shape.columns * at.residual_bytes);
        if (in_card) try fetch(memory, k.plan.card.result, hyper.column_bytes, all);
        for (k.columnTiles(), 0..) |_, t| {
            const bytes = all[t * at.residual_bytes ..][0..at.residual_bytes];
            if (!in_card) try memory.readTile(t, at.residual, bytes);
            for (0..blocks) |b| for (0..streams) |s| for (0..rows) |r| for (0..32) |i| {
                m.add(c.exact[b].result[(r * streams + s) * w + 32 * t + i], wideAt(bytes[(b * streams + s) * grid.wide_tile ..], data.place(r, i)));
            };
            m.end(t);
        }
        return m.done();
    }

    /// With the gains of the tile, the new residual has all its bits. Counts the values that are more
    /// than one step of FP32 away.
    fn bits(k: Checker, memory: anytype, c: Connection) !Result {
        var m: Meter = .init("residual, values more than one FP32 step off", 0);
        const w = k.width();
        for (k.columnTiles(), 0..) |_, t| {
            var bytes: [at.residual_bytes]u8 = undefined;
            try memory.readTile(t, at.residual, &bytes);
            for (0..blocks) |b| {
                const gain = try k.gainTile(memory, t, b);
                for (0..rows) |r| for (0..streams) |s| for (0..32) |i| {
                    const place = 32 * t + i;
                    const g = narrowAt(&gain, data.place(r, factorColumn(s)));
                    const want: u32 = @bitCast(@mulAdd(f32, g, c.y[b][r * w + place], c.before[b][(r * streams + s) * w + place]));
                    const got: u32 = @bitCast(wideAt(bytes[(b * streams + s) * grid.wide_tile ..], data.place(r, i)));
                    m.add(0, if (@max(got, want) - @min(got, want) > 1) 1 else 0);
                };
            }
            m.end(t);
        }
        m.ww = 1;
        return m.done();
    }
};

/// The hash that a tile makes of its results at the end of a round.
pub fn hash(bytes: []const u8) u32 {
    var h: u32 = 0;
    for (0..bytes.len / 4) |i| h = h *% grid.hash_factor +% std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
    return h;
}
