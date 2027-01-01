//! The host side of grid.zig: which tile owns what, the requests of each tile, and a check of all of
//! them before a start.

const std = @import("std");
const grid = @import("grid.zig");
const hyper = @import("hyper.zig");
const data = @import("hyper_data.zig");
const queue = @import("queue.zig");
const service = @import("service.zig");
const shared = @import("shared.zig");

const Allocator = std.mem.Allocator;
const Args = grid.Args;
const Work = grid.Work;
const at = grid.at;
const blocks = grid.row_blocks;

pub const Coord = struct {
    x: u8,
    y: u8,

    pub fn word(c: Coord) u32 {
        return @as(u32, c.y) << 6 | c.x;
    }

    pub fn eql(a: Coord, b: Coord) bool {
        return a.x == b.x and a.y == b.y;
    }
};

/// The corner tile, outside of all rectangles.
pub const root: Coord = .{ .x = queue.feeder_x, .y = queue.feeder_y };

pub const Size = enum {
    /// Seven tiles of one column with the root, for the first steps on a card.
    eight,
    all,

    pub fn columns(s: Size) u32 {
        return switch (s) {
            .eight => 4,
            .all => 80,
        };
    }

    pub fn rects(s: Size) []const queue.Rect {
        return switch (s) {
            .eight => &.{.{ .x0 = 14, .y0 = 4, .x1 = 14, .y1 = 10 }},
            .all => &queue.rects,
        };
    }

    /// The rectangles that get the results. The last column of the card has only helpers.
    fn castRects(s: Size) usize {
        return if (s == .all) 2 else 1;
    }
};

pub fn isWorker(c: Coord) bool {
    return c.x >= 1 and c.x <= 14 and c.x != 8 and c.x != 9 and c.y >= 2 and c.y <= 11;
}

/// The offsets of a connection in each bank of card memory.
pub const Connection = struct { norm: u32, down: u32, up: u32, y: u32, x: u32 };

pub const Card = struct {
    residual: u32,
    result: u32,
    connections: []const Connection,
    /// All of them are between these.
    first: u32,
    end: u32,
};

pub const steps = 7;
pub const step_names = [steps][]const u8{ "squares", "sums to factors", "norm", "down", "partial products to low and gains", "up", "update" };

pub const Options = struct {
    size: Size = .all,
    low: u32 = 10,
    /// Each write of an exchange takes the next of 1, 2 or 4 virtual channels.
    channels: u32 = 1,
    /// Only the first steps of one connection.
    steps: u32 = steps,
    /// The places in tile memory. With `Map.in_rounds` the plan has one connection, whose weights are
    /// at offsets from the start of a connection, see `layoutRound`.
    map: grid.Map = .{},
    /// The tiles also take the rounds of the delta net, see mixer.zig.
    delta: bool = false,
};

pub const Tile = struct {
    at: Coord,
    column: ?u32 = null,
    args: Args = .{},
    sends: [2][]grid.Request = @splat(&.{}),
    rows: []grid.Row = &.{},
    slab: grid.Slab = .{},
};

pub const Plan = struct {
    options: Options,
    shape: hyper.Shape,
    card: Card,
    /// The column tiles, the helpers, and the root.
    tiles: []Tile,

    pub fn leaves(p: Plan) []Tile {
        return p.tiles[0 .. p.tiles.len - 1];
    }

    pub fn rootTile(p: Plan) *Tile {
        return &p.tiles[p.tiles.len - 1];
    }

    /// Puts the run in the arguments. Tags never repeat as long as `run` does not.
    pub fn arm(p: Plan, run: u32, rounds: u32, limit: u32) void {
        std.debug.assert(rounds > 0 and rounds * p.tiles[0].args.list <= grid.max_records);
        std.debug.assert(rounds == 1 or p.options.steps == steps);
        for (p.tiles) |*t| {
            t.args.tag = run << 12;
            t.args.rounds = rounds;
            t.args.limit = limit;
        }
    }
};

/// The packets of a write or of a multicast.
pub fn packets(bytes: u32) u32 {
    return (bytes + queue.packet_bytes - 1) / queue.packet_bytes;
}

/// The control words for the virtual channels of writes to one tile. The first one is the channel
/// that all other programs use.
pub const channel_words = [4]u32{ service.write_ctrl, service.write_ctrl ^ 1 << 13, service.write_ctrl | 1 << 14, service.write_ctrl ^ 1 << 13 | 1 << 14 };

/// The bytes and the count of the chunks that a column tile reads of each weight matrix.
pub const weight_chunk = shared.chunk_bytes;

pub fn weightParts(rows: u32) u32 {
    return hyper.chunksOf(rows, shared.chunk_rows);
}

fn dram(bank: u32, port: u32) u32 {
    return (12 + 3 * (bank & 3) + port) << 6 | (17 + (bank >> 2));
}

/// The column tiles first, spread over the card. The helpers lie between them.
fn order(arena: Allocator, size: Size) Allocator.Error![]Tile {
    const columns = size.columns();
    var senders: std.ArrayList(Tile) = .empty;
    var others: std.ArrayList(Tile) = .empty;
    for ([_]u8{ 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14 }, 0..) |x, i| for (2..12) |y| {
        var inside = false;
        for (size.rects()) |r| inside = inside or r.contains(x, @intCast(y));
        if (!inside) continue;
        const helps = if (size == .all) x == 14 or (i * 4 + (y - 2) * 3) % 11 < 3 else senders.items.len == columns;
        try (if (helps) &others else &senders).append(arena, .{ .at = .{ .x = x, .y = @intCast(y) } });
    };
    std.debug.assert(senders.items.len == columns);
    for (senders.items, 0..) |*t, c| t.column = @intCast(c);
    try senders.appendSlice(arena, others.items);
    try senders.append(arena, .{ .at = root });
    return senders.toOwnedSlice(arena);
}

pub const Error = error{BadShape} || Allocator.Error;

pub fn make(arena: Allocator, o: Options, card: Card) Error!Plan {
    const m = o.map;
    const columns = o.size.columns();
    const list = card.connections.len;
    if (m.in_rounds and (list != 1 or o.steps != steps)) return error.BadShape;
    if (o.low < 1 or o.low > grid.max_columns_low or list == 0 or list > grid.max_list) return error.BadShape;
    if (o.steps == 0 or o.steps > steps or (o.steps != steps and list != 1)) return error.BadShape;
    if (o.channels != 1 and o.channels != 2 and o.channels != 4) return error.BadShape;
    const tiles = try order(arena, o.size);
    const p: Plan = .{ .options = o, .shape = .{ .columns = columns, .low = o.low }, .card = card, .tiles = tiles };
    const leaves = p.leaves();
    const n: u32 = @intCast(leaves.len);

    // A slice of the squares is some strips of the factor tiles, and its owner is a helper.
    const square_owners = std.math.floorPowerOfTwo(u32, @min(n - columns, 16 * blocks));
    const partial_strips = 16 * blocks * (o.low + 1);
    // A slice of the partial products has only low values or only gains.
    var strips: u32 = 1;
    while (partial_strips / strips > n) strips *= 2;
    if (strips > 16) return error.BadShape;
    const owners = [2]u32{ square_owners, partial_strips / strips };
    const first_owner = [2]u32{ columns, 0 };
    const each = [2]u32{ 16 * blocks / square_owners, strips };
    const sources = [2]u32{ m.squares, m.partial };
    const results = [2]u32{ m.factors, m.low };
    const low_bytes = blocks * (o.low + 1) * grid.narrow_tile;

    for (tiles, 0..) |*t, i| {
        t.args = .{
            .list = @intCast(list),
            .index = @intCast(i),
            .root = root.word(),
            .tiles = o.low + 1,
            .blocks = p.shape.downBlocks(),
            .low = o.low,
            .scale = @bitCast(@as(f32, 1.0 / @as(f32, @floatFromInt(32 * columns)))),
            .slices = @splat(columns),
            .strips = each,
        };
        for (0..2) |k| t.args.fill[k] = @min(columns, grid.strip_room[k] / each[k]);
    }

    for (0..2) |k| {
        const len = each[k] * grid.strip_bytes[k];
        const result_len = each[k] * @as(u32, if (k == 0) 256 else 128);
        for (tiles[0..columns], 0..) |*t, c| {
            t.sends[k] = try arena.alloc(grid.Request, owners[k]);
            for (t.sends[k], 0..) |*q, j| {
                // Senders start at different owners, so that no owner gets all of them at once.
                const slice: u32 = @intCast((c * owners[k] / columns + j) % owners[k]);
                q.* = .{
                    .coord = leaves[first_owner[k] + slice].at.word(),
                    .src = sources[k] + slice * len,
                    .dst = m.received[k] + @as(u32, @intCast(c)) * len,
                    .len = channel_words[j % o.channels] << 16 | len,
                };
            }
        }
        for (0..owners[k]) |slice| {
            const a = &leaves[first_owner[k] + slice].args;
            a.work |= if (k == 0) Work.factor else Work.low;
            if (k == 1 and slice * strips / 16 % (o.low + 1) == o.low) a.work |= Work.gain;
            a.result_at[k] = results[k] + @as(u32, @intCast(slice)) * result_len;
            if (k == 1 and m.gains_first) {
                const tile: u32 = @intCast(slice * strips / 16);
                const block = tile / (o.low + 1);
                const own = tile % (o.low + 1);
                const place = if (own == o.low) block else blocks + block * o.low + own;
                a.result_at[k] = m.low + place * grid.narrow_tile + @as(u32, @intCast(slice * strips % 16)) * 128;
            }
            a.result_len[k] = service.write_ctrl << 16 | result_len;
        }
    }
    for (tiles[0..columns]) |*t| {
        t.args.work |= Work.squares | Work.send_squares | Work.get_factors | Work.norm | Work.down | Work.send_partial | Work.get_low | Work.up | Work.write_x | Work.update | Work.store;
        t.args.sends = .{ owners[0], owners[1] };
        try reads(arena, p, t);
    }
    tiles[n].args.work = Work.root | Work.root_factors | Work.root_low;
    for (tiles) |*t| t.args.work &= allowed(o.steps);
    if (m.in_rounds) for (tiles) |*t| {
        t.args.work |= Work.read;
        if (t.column != null) t.args.work |= Work.load;
        t.args.whole_work = t.args.work;
        if (o.delta) t.args.whole_work |= Work.delta | if (t.column != null) @as(u32, Work.parts) else 0;
    };

    // What arrives in a connection, in the order in which it can arrive.
    const a = &tiles[n].args;
    const rects = o.size.rects();
    for (leaves) |*t| {
        var cast = false;
        for (rects[0..o.size.castRects()]) |r| cast = cast or r.contains(t.at.x, t.at.y);
        const w = t.args.work;
        const r = &t.args.arrive;
        var open: u32 = 0;
        if (w & Work.factor != 0) r[0] = columns;
        if (cast and o.steps >= 2) open += 1;
        if (w & Work.get_factors != 0) r[0] = take(&open);
        if (cast and o.steps >= 5) open += 1;
        if (w & Work.low != 0) {
            open += columns;
            r[1] = take(&open);
        }
        if (cast and o.steps >= 5) open += packets(low_bytes);
        if (w & Work.get_low != 0) r[2] = take(&open);
        t.args.tail = open;
    }
    a.arrive = .{ owners[0], owners[1], 0 };
    a.leaves = n;
    a.quiet = 2000;
    a.factor_bytes = at.factor_bytes;
    a.low_bytes = low_bytes;
    a.start_rects = @intCast(rects.len);
    a.cast_rects = @intCast(o.size.castRects());
    for (rects, 0..) |r, i| {
        a.rects[i] = r.word();
        a.start_tiles += r.tiles();
        if (i < o.size.castRects()) a.cast_tiles += r.tiles();
    }
    return p;
}

fn take(v: *u32) u32 {
    defer v.* = 0;
    return v.*;
}

/// The work that the first `count` steps have.
fn allowed(count: u32) u32 {
    const parts = [steps]u32{
        Work.root | Work.squares,
        Work.send_squares | Work.factor | Work.get_factors | Work.root_factors,
        Work.norm,
        Work.down,
        Work.send_partial | Work.low | Work.gain | Work.get_low | Work.root_low,
        Work.up | Work.write_x,
        Work.update | Work.store,
    };
    var out: u32 = 0;
    for (parts[0..count]) |v| out |= v;
    return out;
}

/// The requests of a column tile to card memory.
fn reads(arena: Allocator, p: Plan, t: *Tile) Error!void {
    const m = p.options.map;
    const c = t.column.?;
    const port = t.args.index % 3;
    const chunk = struct {
        fn read(address: u32, i: u32, bytes: u32, to: u32, len: u32, way: u32) grid.Request {
            const s = data.spot(address, i, bytes);
            return .{ .coord = dram(s.bank, way), .src = s.offset, .dst = to, .len = len };
        }

        fn write(address: u32, i: u32, bytes: u32, from: u32, way: u32) grid.Request {
            const s = data.spot(address, i, bytes);
            return .{ .coord = dram(s.bank, way), .src = from, .dst = s.offset, .len = service.write_ctrl << 16 | bytes };
        }
    };
    const pair = blocks * grid.narrow_tile;
    t.rows = try arena.alloc(grid.Row, p.card.connections.len);
    const weights = [2]struct { u32, u32 }{ .{ p.shape.downBlocks() * grid.streams, m.down }, .{ p.shape.low, m.up } };
    for (t.rows, p.card.connections) |*row, k| {
        row.* = .{};
        row.reads[0][0] = chunk.read(k.norm, c, grid.narrow_tile, m.norm, grid.narrow_tile, port);
        for (weights, [_]u32{ k.down, k.up }, 1..) |w, from, stream| {
            const parts = weightParts(w[0]);
            for (0..parts) |j| {
                const i: u32 = @intCast(j);
                const len = @min(weight_chunk, w[0] * shared.row_bytes - i * weight_chunk);
                row.reads[stream][j] = chunk.read(from, c * parts + i, weight_chunk, w[1] + i * weight_chunk, len, port);
            }
        }
        row.reads[3][0] = chunk.read(k.y, c, pair, m.y, pair, port);
        row.write = chunk.write(k.x, c, pair, m.x, port);
    }
    for (0..blocks) |b| {
        const i: u32 = @intCast(b);
        const there = m.residual + i * hyper.column_bytes;
        t.slab.reads[b] = chunk.read(p.card.residual, c * blocks + i, hyper.column_bytes, there, hyper.column_bytes, port);
        t.slab.writes[b] = chunk.write(p.card.result, c * blocks + i, hyper.column_bytes, there, port);
    }
    t.args.parts = .{ 1, weightParts(weights[0][0]), weightParts(weights[1][0]), 1 };
    t.args.slab_parts = blocks;
}

/// The bytes that a stream of a connection needs in each bank, for `Connection` and `Card`.
pub fn bankBytes(shape: hyper.Shape, what: enum { norm, down, up, pair, residual }) u32 {
    return switch (what) {
        .norm => hyper.bankBytes(shape.columns, grid.narrow_tile),
        .down => hyper.bankBytes(shape.columns * weightParts(shape.downBlocks() * grid.streams), weight_chunk),
        .up => hyper.bankBytes(shape.columns * weightParts(shape.low), weight_chunk),
        .pair => hyper.bankBytes(shape.columns, blocks * grid.narrow_tile),
        .residual => hyper.bankBytes(shape.columns * blocks, hyper.column_bytes),
    };
}

/// Gives each stream its place from `first` on.
pub fn layout(arena: Allocator, shape: hyper.Shape, count: usize, first: u32) Allocator.Error!Card {
    var end = first;
    const next = struct {
        fn next(to: *u32, bytes: u32) u32 {
            const here = to.*;
            to.* = std.mem.alignForward(u32, here + bytes, 0x1000);
            return here;
        }
    }.next;
    const list = try arena.alloc(Connection, count);
    const residual = next(&end, bankBytes(shape, .residual));
    const result = next(&end, bankBytes(shape, .residual));
    for (list) |*k| k.* = .{
        .norm = next(&end, bankBytes(shape, .norm)),
        .down = next(&end, bankBytes(shape, .down)),
        .up = next(&end, bankBytes(shape, .up)),
        .y = next(&end, bankBytes(shape, .pair)),
        .x = next(&end, bankBytes(shape, .pair)),
    };
    return .{ .residual = residual, .result = result, .connections = list, .first = first, .end = end };
}

const max_words = 0x3000;

/// The one connection of a plan with `Map.in_rounds`. Its weights start at zero, and `stride` is the
/// bytes of a connection in each bank, a multiple of `alignment`. The other areas are not used.
pub fn layoutRound(arena: Allocator, shape: hyper.Shape, alignment: u32) Allocator.Error!struct { card: Card, stride: u32 } {
    const down = bankBytes(shape, .norm);
    const up = down + bankBytes(shape, .down);
    const stride = std.mem.alignForward(u32, up + bankBytes(shape, .up), alignment);
    const pair = bankBytes(shape, .pair);
    const list = try arena.dupe(Connection, &.{.{ .norm = 0, .down = down, .up = up, .y = stride, .x = stride + pair }});
    const residual = stride + 2 * pair;
    const result = residual + bankBytes(shape, .residual);
    return .{ .card = .{ .residual = residual, .result = result, .connections = list, .first = 0, .end = result + bankBytes(shape, .residual) }, .stride = stride };
}

/// Writes the lists of all tiles and clears the words of the network. The host does it before a
/// start, while the cores are in reset.
pub fn write(p: Plan, memory: anytype) !void {
    const m = p.options.map;
    const zeros: [max_words]u8 = @splat(0);
    for (p.tiles, 0..) |t, i| {
        const first = if (m.in_rounds) m.records else m.start;
        try memory.writeTile(i, first, zeros[0 .. m.words_end - first]);
        if (p.options.delta) try memory.writeTile(i, m.words_end, zeros[0 .. m.residual - m.words_end]);
        for (t.sends, m.sends) |list, to| if (list.len != 0) try memory.writeTile(i, to, std.mem.sliceAsBytes(list));
        if (t.rows.len == 0) continue;
        try memory.writeTile(i, m.requests, std.mem.sliceAsBytes(t.rows));
        if (!m.in_rounds) try memory.writeTile(i, m.requests + grid.max_list * @sizeOf(grid.Row), std.mem.asBytes(&t.slab));
    }
}

const Area = struct { u32, u32 };

fn within(a: Area, address: u32, len: u32) bool {
    return address >= a[0] and address + len <= a[1];
}

/// Stops a plan with a request outside of its areas, to a strange tile, or with a wrong count.
pub fn check(p: Plan) error{BadPlan}!void {
    const m = p.options.map;
    const tiles = p.tiles;
    if (!p.rootTile().at.eql(root)) return error.BadPlan;
    for (tiles, 0..) |t, i| {
        if (!isWorker(t.at) or t.args.index != i or t.args.root != root.word()) return error.BadPlan;
        for (tiles[0..i]) |o| if (o.at.eql(t.at)) return error.BadPlan;
    }
    const a = p.rootTile().args;
    var tiles_in: [2]u32 = @splat(0);
    if (a.start_rects > 3 or a.cast_rects > a.start_rects) return error.BadPlan;
    for (a.rects[0..a.start_rects], 0..) |word, i| {
        const x1 = word & 63;
        const y1 = word >> 6 & 63;
        const x0 = word >> 12 & 63;
        const y0 = word >> 18 & 63;
        if (x0 > x1 or y0 > y1) return error.BadPlan;
        for (x0..x1 + 1) |x| for (y0..y1 + 1) |y| {
            const c: Coord = .{ .x = @intCast(x), .y = @intCast(y) };
            // The root is outside, and every tile of a rectangle has the program.
            _ = for (p.leaves()) |t| {
                if (t.at.eql(c)) break t;
            } else return error.BadPlan;
            tiles_in[0] += 1;
            if (i < a.cast_rects) tiles_in[1] += 1;
        };
    }
    if (tiles_in[0] != a.leaves or a.leaves != p.leaves().len or tiles_in[0] != a.start_tiles or tiles_in[1] != a.cast_tiles) return error.BadPlan;
    if (a.factor_bytes > at.factor_bytes or a.low_bytes > at.low_bytes or a.low_bytes % 64 != 0) return error.BadPlan;

    const from = [2]Area{ .{ m.squares, m.squares + at.factor_bytes }, .{ m.partial, m.partial + at.low_bytes } };
    const to = [2]Area{ .{ m.received[0], m.received[1] }, .{ m.received[1], m.end } };
    const result = [2]Area{ .{ m.factors, m.factors + a.factor_bytes }, .{ m.low, m.low + a.low_bytes } };
    for (tiles) |t| {
        for (t.sends, from, to, 0..) |list, f, r, k| {
            if (list.len > 128 or list.len != t.args.sends[k]) return error.BadPlan;
            for (list) |q| {
                const len = q.len & 0xffff;
                if (len == 0 or len > queue.packet_bytes or q.src % 64 != q.dst % 64 or !within(f, q.src, len) or !within(r, q.dst, len)) return error.BadPlan;
                if (std.mem.findScalar(u32, &channel_words, q.len >> 16) == null) return error.BadPlan;
                const bit: u32 = if (k == 0) Work.factor else Work.low;
                const owner = for (p.leaves()) |o| {
                    if (o.at.word() == q.coord) break o;
                } else return error.BadPlan;
                if (allowed(p.options.steps) & bit != 0 and owner.args.work & bit == 0) return error.BadPlan;
            }
        }
        for (0..2) |k| {
            if (t.args.result_len[k] == 0) continue;
            if (!within(result[k], t.args.result_at[k], t.args.result_len[k] & 0xffff) or t.args.result_at[k] % 64 != 0) return error.BadPlan;
            if (t.args.strips[k] > 16 or t.args.fill[k] * t.args.strips[k] > grid.strip_room[k] or t.args.fill[k] == 0) return error.BadPlan;
        }
        if (t.rows.len != @as(usize, if (t.column == null) 0 else p.card.connections.len)) return error.BadPlan;
        for (t.rows, 0..) |row, c| {
            const k = p.card.connections[c];
            const starts = [_]u32{ m.norm, m.down, m.up, m.y };
            const ends = [_]u32{ m.norm + grid.narrow_tile, m.down + 12 * shared.row_bytes, m.up + 10 * shared.row_bytes, m.y + blocks * grid.narrow_tile };
            for (row.reads, starts, ends, 0..) |stream, s, e, i| for (stream, 0..) |q, j| {
                if (j >= t.args.parts[i]) continue;
                try cardRequest(p, q.coord, q.src, q.len, .{ p.card.first, p.card.end });
                if (!within(.{ s, e }, q.dst, q.len) or q.dst % 64 != 0) return error.BadPlan;
            };
            const pair = bankBytes(p.shape, .pair);
            try cardWrite(p, row.write, .{ k.x, k.x + pair }, .{ m.x, m.x + blocks * grid.narrow_tile });
        }
        for (t.slab.reads[0..t.args.slab_parts], t.slab.writes[0..t.args.slab_parts]) |r, w| {
            try cardRequest(p, r.coord, r.src, r.len, .{ p.card.residual, p.card.result });
            if (!within(.{ m.residual, m.residual + at.residual_bytes }, r.dst, r.len) or r.dst % 64 != 0) return error.BadPlan;
            try cardWrite(p, w, .{ p.card.result, p.card.result + bankBytes(p.shape, .residual) }, .{ m.residual, m.residual + at.residual_bytes });
        }
    }
}

fn cardRequest(p: Plan, coord: u32, offset: u32, len: u32, area: Area) error{BadPlan}!void {
    const x = coord & 63;
    const y = coord >> 6;
    if (x < 17 or x > 18 or y < 12 or y > 23) return error.BadPlan;
    if (len == 0 or len > queue.packet_bytes or len % 64 != 0 or offset % 64 != 0) return error.BadPlan;
    if (!within(area, offset, len) or !within(.{ p.card.first, p.card.end }, offset, len)) return error.BadPlan;
}

fn cardWrite(p: Plan, q: grid.Request, area: Area, source: Area) error{BadPlan}!void {
    if (q.len >> 16 != service.write_ctrl or !within(source, q.src, q.len & 0xffff) or q.src % 64 != 0) return error.BadPlan;
    try cardRequest(p, q.coord, q.dst, q.len & 0xffff, area);
}
