//! Tests of the delta net on all 120 tiles of a card, see mixer.zig. The model of reading_sim.zig runs
//! the images. The results go against the formulas of the net in f64, one row and one head at a time.

const std = @import("std");
const Difference = @import("../delta_data.zig").Difference;
const delta_moves = @import("../delta_moves.zig");
const grid = @import("../grid.zig");
const grid_plan = @import("../grid_plan.zig");
const hyper_data = @import("../hyper_data.zig");
const mixer = @import("../mixer.zig");
const reading = @import("../reading.zig");
const reading_tests = @import("reading.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");
const sim = @import("reading_sim.zig");

const gpa = std.testing.allocator;
const place = hyper_data.place;

const mixer_data = @import("../mixer_data.zig");
const Layer = mixer_data.Layer;
const Exact = mixer_data.Exact;
const head = mixer_data.head;
const key_heads = mixer_data.key_heads;

/// A card with the pages of some layers.
pub const Card = struct {
    b: *reading_tests.Bench,
    arena: std.mem.Allocator,
    shape: mixer.Shape,
    share: u32,
    shared: u32,
    layers: []u32,
    list: []u32,
    moves: []u32,

    const input_at = sim.host_size;
    const inputs = mixer.max_rows / 32;

    pub fn init(b: *reading_tests.Bench, shape: mixer.Shape, share: u32, layers: []const Layer) !Card {
        const arena = b.arena.allocator();
        const w = b.world;
        var at = std.mem.alignForward(u32, b.load.end, mixer.page_bytes);
        const c: Card = .{ .b = b, .arena = arena, .shape = shape, .share = share, .shared = at, .layers = try arena.alloc(u32, layers.len), .list = try arena.alloc(u32, w.tiles.len), .moves = try arena.alloc(u32, w.tiles.len) };
        for (0..mixer.SharedPage.count_pages) |i| {
            var page: [mixer.page_bytes]u8 = undefined;
            @memset(&page, 0);
            try c.putPage(at, @intCast(i), &page);
        }
        for (0..33) |count| {
            var page: [mixer.page_bytes]u8 = undefined;
            mixer.SharedPage.make(count, &page);
            try c.putPage(at, mixer.SharedPage.at(@intCast(count)), &page);
        }
        at += mixer.Pages.shared_bytes;
        for (layers, c.layers, 0..) |*l, *to, n| {
            to.* = at;
            for (w.coords, 0..) |coord, i| {
                const role: mixer.Role = .of(coord);
                const image = try mixer.image(arena, shape, l.weights(), share, role);
                const pages = mixer.Pages.of(shape, role);
                for (image.segments, pages.segments) |bytes, s| {
                    try std.testing.expect(bytes.len <= s.pages * mixer.page_bytes);
                    var off: usize = 0;
                    while (off < bytes.len) : (off += mixer.page_bytes) {
                        try c.putPage(at, s.first + @as(u32, @intCast(off / mixer.page_bytes)), bytes[off..@min(bytes.len, off + mixer.page_bytes)]);
                    }
                }
                if (n > 0) try std.testing.expectEqual([2]u32{ c.list[i], c.moves[i] }, [2]u32{ image.list, image.moves });
                c.list[i] = image.list;
                c.moves[i] = image.moves;
            }
            at += mixer.Pages.layerBytes(shape);
        }
        try std.testing.expect(at <= w.banks[0].len);
        return c;
    }

    fn putPage(c: Card, base: u32, page: u32, bytes: []const u8) !void {
        const s = delta_moves.pageSpot(base, page);
        try c.b.world.writeBank(s.bank, s.offset, bytes);
    }

    fn partAt(c: Card) usize {
        return input_at + inputs * c.shape.columns * 2048;
    }

    fn statesAt(c: Card) usize {
        return c.partAt() + c.shape.partBytes();
    }

    pub fn states(c: Card) []u8 {
        return c.b.world.host[c.statesAt()..][0 .. mixer.states * mixer.page_bytes];
    }

    /// Runs the rows `x` of a layer. Rows without tokens in the last chunk are zero, because a tile
    /// multiplies them too.
    pub fn round(c: Card, layer: usize, x: []const []const f32, from_host: bool, to_host: bool) !void {
        return c.roundIn(layer, x, .{ .from_host = from_host, .to_host = to_host }, 40_000_000);
    }

    const Way = struct { from_host: bool = false, to_host: bool = false, from: u1 = 0, to: u1 = 0 };

    fn roundIn(c: Card, layer: usize, x: []const []const f32, way: Way, max: u64) !void {
        const w = c.b.world;
        const input = w.host[input_at..][0 .. inputs * c.shape.columns * 2048];
        @memset(input, 0xff);
        @memset(input[0 .. @max(1, (x.len + 31) / 32) * c.shape.columns * 2048], 0);
        for (x, 0..) |row, r| for (row, 0..) |v, i| {
            std.mem.writeInt(u16, input[(r / 32 * c.shape.columns + i / 32) * 2048 + 2 * place(r % 32, i % 32) ..][0..2], hyper_data.toBf16(v), .little);
        };
        @memset(w.host[c.partAt()..][0..c.shape.partBytes()], 0xee);
        var host: mixer.HostPlaces = .{ .inputs = undefined, .output = sim.host_base + c.partAt(), .states = sim.host_base + c.statesAt() };
        for (&host.inputs, 0..) |*to, n| to.* = sim.host_base + input_at + n * c.shape.columns * 2048;
        // The second chunk lies over a line of 2^32 bytes.
        const line = sim.free_at + 0x9000 - 2048;
        @memcpy(w.host[line..][0 .. c.shape.columns * 2048], input[c.shape.columns * 2048 ..][0 .. c.shape.columns * 2048]);
        host.inputs[1] = sim.host_base + line;
        const orders = try c.arena.alloc(delta_moves.Order, w.tiles.len);
        for (orders, w.coords, c.list, c.moves) |*o, coord, list, moves| {
            o.* = mixer.order(mixer.Pages.of(c.shape, .of(coord)), .of(coord), list, moves, .{ .rows = @intCast(x.len), .from_host = way.from_host, .to_host = way.to_host, .from = way.from, .to = way.to, .layer = c.layers[layer], .shared = c.shared }, host);
        }
        if (!try w.listRound(orders, max)) return error.NoFlag;
    }

    pub fn output(c: Card, row: usize, column: usize) f32 {
        const at = c.partAt() + (row / 32 * c.shape.columns + column / 32) * 2048 + 2 * place(row % 32, column % 32);
        return hyper_data.fromBf16(std.mem.readInt(u16, c.b.world.host[at..][0..2], .little));
    }

    /// The error of the output of the last round.
    pub fn compare(c: Card, e: *Exact, x: []const []const f32) !f64 {
        var d: Difference = .{};
        const y = try c.arena.alloc(f64, e.l.width);
        for (x, 0..) |row, r| {
            @memset(y, 0);
            e.step(row, y);
            for (y, 0..) |want, i| d.add(want, c.output(r, i));
        }
        return d.relative();
    }

    /// The errors of the states and of the histories in host memory.
    pub fn compareStates(c: Card, e: *const Exact) [2]f64 {
        var s: Difference = .{};
        var h: Difference = .{};
        for (0..mixer.cores) |core| {
            const page = c.states()[core * mixer.page_bytes ..];
            for (0..head) |k| for (0..32) |v| {
                const got: f32 = @bitCast(std.mem.readInt(u32, page[k / 32 * 4096 + 4 * place(v, k % 32) ..][0..4], .little));
                s.add(e.s[core / 4][k][32 * (core % 4) + v], got);
            };
        }
        for (0..mixer.with_history) |i| for (0..2) |r| {
            if (i >= 16 and r == 1) continue;
            const page = c.states()[(mixer.cores + i) * mixer.page_bytes + r * 4096 ..];
            const first = if (i < 16) r * key_heads * head + (c.share * 4 + i / 4) * head + 32 * (i % 4) else 2 * key_heads * head + (c.share * mixer.value_heads + (i - 16) / 4) * head + 32 * ((i - 16) % 4);
            // The channels are the rows, and the text is in the columns 29 to 31.
            for (0..32) |ch| for (0..3) |t| {
                const got: f32 = @bitCast(std.mem.readInt(u32, page[4 * place(ch, 29 + t) ..][0..4], .little));
                h.add(e.history[t][first + ch], got);
            };
        };
        return .{ s.relative(), h.relative() };
    }
};

fn rowsOf(arena: std.mem.Allocator, r: std.Random, n: usize, width: usize) ![][]f32 {
    const x = try arena.alloc([]f32, n);
    for (x) |*row| {
        row.* = try arena.alloc(f32, width);
        for (row.*) |*v| v.* = hyper_data.fromBf16(hyper_data.toBf16(r.floatNorm(f32)));
    }
    return x;
}

const Parts = reading.Parts;

/// A card with one text of a random layer.
const Case = struct {
    b: *reading_tests.Bench,
    rng: std.Random.DefaultPrng,
    layer: *Layer,
    card: Card,
    exact: Exact,

    /// The model of 120 tiles takes many minutes without optimization, so the tests with it do not run
    /// in debug mode.
    fn init(columns: u32, share: u32, seed: u64, setup: reading_tests.Setup) !Case {
        if (@import("builtin").mode == .debug) return error.SkipZigTest;
        var s = setup;
        s.size = .all;
        s.seed = seed;
        s.delta = true;
        s.delta_bytes = 0x40_0000 + columns * 0x3_0000;
        const b = try reading_tests.Bench.init(s);
        errdefer b.deinit();
        const arena = b.arena.allocator();
        var rng = std.Random.DefaultPrng.init(seed + 100);
        const shape: mixer.Shape = .{ .columns = columns };
        const layer = try arena.create(Layer);
        layer.* = try .init(arena, rng.random(), columns);
        const card: Card = try .init(b, shape, share, layer[0..1]);
        @memset(card.states(), 0);
        return .{ .b = b, .rng = rng, .layer = layer, .card = card, .exact = try .init(arena, layer, share) };
    }

    fn deinit(c: *Case) void {
        c.b.deinit();
    }

    /// Runs the next `n` rows of the text and gives the error of the output.
    fn slab(c: *Case, n: usize, from_host: bool, to_host: bool) !f64 {
        const x = try rowsOf(c.b.arena.allocator(), c.rng.random(), n, c.layer.width);
        c.b.world.poison();
        try c.card.round(0, x, from_host, to_host);
        return c.card.compare(&c.exact, x);
    }

    fn expectStates(c: *Case) !void {
        const s = c.card.compareStates(&c.exact);
        if (s[0] < 0.01 and s[1] < 0.002) return;
        std.debug.print("state {e:.2}, history {e:.2}\n", .{ s[0], s[1] });
        return error.WrongValues;
    }
};

fn below(limit: f64, e: f64) !void {
    if (e < limit) return;
    std.debug.print("error {e:.2}, limit {e:.2}\n", .{ e, limit });
    return error.WrongValues;
}

test "tensix mixer slabs of one text match the formulas, with chunks that end in the middle" {
    var c: Case = try .init(3, 2, 1, .{ .connections = 1 });
    defer c.deinit();
    try below(0.006, try c.slab(70, true, false));
    try below(0.006, try c.slab(33, false, false));
    try below(0.006, try c.slab(2, false, false));
    try below(0.006, try c.slab(32, false, true));
    try c.expectStates();
}

test "tensix mixer all chunks of a slab, and a state that goes to the host and back" {
    var c: Case = try .init(2, 0, 2, .{ .connections = 1 });
    defer c.deinit();
    try below(0.006, try c.slab(256, true, true));
    try c.expectStates();
    // Another text on the card, then the first one goes on from host memory.
    const kept = try c.b.arena.allocator().dupe(u8, c.card.states());
    const exact = c.exact;
    c.exact = try .init(c.b.arena.allocator(), c.layer, 0);
    @memset(c.card.states(), 0);
    try below(0.006, try c.slab(3, true, false));
    c.exact = exact;
    @memcpy(c.card.states(), kept);
    try below(0.006, try c.slab(40, true, true));
    try c.expectStates();
}

/// A copy of the formulas and their state.
fn copyOf(arena: std.mem.Allocator, e: Exact) !Exact {
    var out = e;
    out.s = try arena.dupe([head][head]f64, e.s);
    for (&out.history, e.history) |*to, from| to.* = try arena.dupe(f64, from);
    return out;
}

test "tensix mixer rows that a text takes back leave no trace, and a round without rows only moves the state" {
    var c: Case = try .init(2, 1, 9, .{ .connections = 1 });
    defer c.deinit();
    const arena = c.b.arena.allocator();
    const r = c.rng.random();
    const max = 40_000_000;
    // A state of the host goes to the first copy without rows and comes back the same.
    try below(0.006, try c.slab(40, true, true));
    const kept = try arena.dupe(u8, c.card.states());
    try c.card.roundIn(0, &.{}, .{ .from_host = true }, max);
    @memset(c.card.states(), 0xee);
    try c.card.roundIn(0, &.{}, .{ .to_host = true, .to = 1 }, max);
    try std.testing.expectEqualSlices(u8, kept, c.card.states());

    var base: u1 = 0;
    var waits: [][]const f32 = try arena.alloc([]const f32, 32);
    var held: usize = 0;
    for ([_]usize{ 2, 0, 5, 1, 4, 5 }, 0..) |keep, turn| {
        const n = 5;
        for (waits[held..][0..n], try rowsOf(arena, r, n, c.layer.width)) |*to, row| to.* = row;
        const all = waits[0 .. held + n];
        c.b.world.poison();
        try c.card.roundIn(0, all, .{ .from = base, .to = ~base }, max);
        var after = try copyOf(arena, c.exact);
        try below(0.006, try c.card.compare(&after, all));
        if (keep == n) {
            c.exact = after;
            base = ~base;
            held = 0;
        } else held += keep;
        if (turn == 3) {
            // The rows that wait go into the state alone.
            c.b.world.poison();
            try c.card.roundIn(0, waits[0..held], .{ .from = base, .to = ~base, .to_host = true }, max);
            _ = try c.card.compare(&c.exact, waits[0..held]);
            base = ~base;
            held = 0;
            try c.expectStates();
        }
    }
    try std.testing.expectEqual(@as(usize, 0), held);
    try c.card.roundIn(0, &.{}, .{ .from = base, .to = ~base, .to_host = true }, max);
    try c.expectStates();
}

test "tensix mixer the full width" {
    var c: Case = try .init(80, 3, 3, .{ .connections = 1 });
    defer c.deinit();
    try below(0.006, try c.slab(33, true, true));
    try c.expectStates();
}

/// The bytes that a hyper round with a store has given to the host.
fn stored(b: *reading_tests.Bench) ![]u8 {
    return b.arena.allocator().dupe(u8, b.world.host[b.places().store..][0 .. b.shape.columns * grid.at.residual_bytes]);
}

test "tensix mixer rounds change nothing in rounds of matrices, experts and hyper connections" {
    var c: Case = try .init(2, 1, 4, .{ .connections = 1, .low = 2, .experts = 3 });
    defer c.deinit();
    const b = c.b;
    const w = b.world;
    var before: ?[]u8 = null;
    for (0..3) |turn| {
        // The first turn has no round of the delta net, the last one has y in parts.
        try b.serviceRounds();
        w.poison();
        try b.giveResidual(b.problem.connections[0].before);
        try std.testing.expect(try b.hyperRound(Parts.load | Parts.read, 0));
        if (turn > 0) try below(0.006, try c.slab(40, turn == 1, true));
        try b.serviceRounds();
        w.poison();
        b.giveY(0);
        if (turn == 2) {
            // The whole y as the second part, and zeros in the others.
            const pair = 2 * b.shape.columns * grid.narrow_tile;
            const far = w.host.len - 4 * pair;
            @memset(w.host[far..], 0);
            @memcpy(w.host[far + pair ..][0..pair], w.host[b.places().y..][0..pair]);
            try std.testing.expect(try b.partsRound(Parts.write | Parts.store, 0, sim.host_base + far, @intCast(pair)));
        } else try std.testing.expect(try b.hyperRound(Parts.write | Parts.store, 0));
        try b.checkResidual(0);
        const bytes = try stored(b);
        if (before) |x| try std.testing.expectEqualSlices(u8, x, bytes) else before = bytes;
    }
    try c.expectStates();
    try std.testing.expect(try w.stop(2_000_000));
}

test "tensix mixer the parts of y are added in the write" {
    var c: Case = try .init(1, 0, 5, .{ .connections = 1 });
    defer c.deinit();
    const b = c.b;
    const pair = 2 * b.shape.columns * grid.narrow_tile;
    try b.giveResidual(b.problem.connections[0].before);
    try std.testing.expect(try b.hyperRound(Parts.load | Parts.read, 0));
    b.giveY(0);
    // y as the sum of four parts, each with all bits of BF16 in use.
    const host = b.world.host;
    const far = host.len - 4 * pair;
    for (0..pair / 2) |i| {
        const y = hyper_data.fromBf16(std.mem.readInt(u16, host[b.places().y + 2 * i ..][0..2], .little));
        var rest = y;
        for (0..4) |k| {
            const v = if (k == 3) rest else hyper_data.fromBf16(hyper_data.toBf16(c.rng.random().floatNorm(f32) * 0.5));
            rest -= v;
            std.mem.writeInt(u16, host[far + k * pair + 2 * i ..][0..2], hyper_data.toBf16(v), .little);
        }
    }
    try std.testing.expect(try b.partsRound(Parts.write | Parts.store, 0, sim.host_base + far, @intCast(pair)));
    try b.checkResidual(0);
}

test "tensix mixer a round leaves no register of the coprocessor changed for the service" {
    var c: Case = try .init(2, 0, 6, .{ .connections = 1 });
    defer c.deinit();
    const b = c.b;
    try b.serviceRounds();
    // A tile of each role, and all of them have had both kinds of rounds.
    const picks = [_]usize{ 0, 30, 60, 100, 119 };
    var cfg: [picks.len][]u32 = undefined;
    var threads: [picks.len]@TypeOf(b.world.tiles[0].threads) = undefined;
    for (picks, &cfg, &threads) |p, *x, *t| {
        x.* = try b.arena.allocator().dupe(u32, b.world.tiles[p].cfg);
        t.* = b.world.tiles[p].threads;
    }
    // Two rounds, because the rounds of the service use two input areas in turn.
    for (0..2) |_| _ = try c.slab(33, true, false);
    // The rounds of the service set again what they need.
    try b.serviceRounds();
    var wrong: usize = 0;
    for (picks, cfg, threads) |p, x, t| {
        for (x, b.world.tiles[p].cfg, 0..) |v, now, i| if (v != now) {
            wrong += 1;
            std.debug.print("tile {d}: register {d} was {x} and is {x}\n", .{ p, i, v, now });
        };
        for (t, b.world.tiles[p].threads, 0..) |v, now, n| for (v.cfg, now.cfg, 0..) |old, new, i| if (old != new) {
            wrong += 1;
            std.debug.print("tile {d}: register {d} of thread {d} was {x} and is {x}\n", .{ p, i, n, old, new });
        };
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "tensix mixer slow and fast networks, units and host memory" {
    const timings = [_]sim.Timing{
        .{ .latency = 1, .spread = 0, .card = 1, .host = 1, .busy = 0, .drag = 0, .tile = .{ .unit = 0, .word = 0 } },
        .{ .spread = 30000 },
        .{ .card = 60000, .spread = 20, .host = 1 },
        .{ .host = 60000, .card = 1 },
        .{ .latency = 5, .spread = 10, .tile = .{ .unit = 600 } },
    };
    for (timings, 0..) |t, i| {
        var c: Case = try .init(2, @intCast(i % 4), 20 + i, .{ .timing = t, .connections = 1 });
        defer c.deinit();
        try below(0.006, try c.slab(if (i == 1) 200 else 65, true, false));
        try below(0.006, try c.slab(7, false, true));
        try c.expectStates();
    }
}

test "tensix mixer a lost request or a dead tile ends in a code and gives no flag" {
    const faults = [_]sim.Fault{ .{ .lost = 1 }, .{ .lost = 200 }, .{ .lost = 700 }, .{ .dead = 3 }, .{ .dead = 90 }, .{ .no_brisc = 20 }, .{ .no_brisc = 119 } };
    for (faults) |f| {
        var c: Case = try .init(1, 0, 40, .{ .connections = 1, .limit = 400_000 });
        defer c.deinit();
        const x = try rowsOf(c.b.arena.allocator(), c.rng.random(), 40, c.layer.width);
        c.b.world.fault = f;
        c.b.world.quiet = true;
        if (c.card.roundIn(0, x, .{ .from_host = true }, 2_500_000)) |_| {
            std.debug.print("the round ends with {any}\n", .{f});
            return error.TestUnexpectedResult;
        } else |e| try std.testing.expectEqual(error.NoFlag, e);
        var codes: usize = 0;
        for (c.b.world.tiles, 0..) |_, i| for (c.b.world.args(i).errors) |e| {
            codes += @intFromBool(e != 0);
        };
        try std.testing.expect(codes != 0);
    }
}

test "tensix mixer images fit and have no word that only RV64 has" {
    const o = sim.options;
    var im = try reading.build(gpa, .{ .queue = o.queue, .brisc = o.brisc, .delta = true });
    defer im.deinit(gpa);
    for ([_]@TypeOf(im.brisc){ im.brisc, im.reader, im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len <= 0x8000);
        const list = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(list);
        for (list, 0..) |*x, i| x.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(list);
    }
}

test "tensix mixer every tile has one role and every channel one worker" {
    var seen: [mixer.states]bool = @splat(false);
    var spare: usize = 0;
    for ([_]u8{ 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14 }) |x| for (2..12) |y| {
        const role: mixer.Role = .of(.{ .x = x, .y = @intCast(y) });
        if (role == .spare) spare += 1;
        const i = role.stateIndex() orelse continue;
        try std.testing.expect(!seen[i]);
        seen[i] = true;
    };
    try std.testing.expectEqual(@as(usize, 1), spare);
    try std.testing.expect(std.mem.allEqual(bool, &seen, true));
}

test "tensix mixer no page of a layer belongs to two tiles or to two copies of a state" {
    const shape: mixer.Shape = .{};
    const count = mixer.Pages.layerBytes(shape) / mixer.page_bytes * 8;
    const taken = try gpa.alloc(bool, count);
    defer gpa.free(taken);
    @memset(taken, false);
    for ([_]u8{ 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14 }) |x| for (2..12) |y| {
        const role: mixer.Role = .of(.{ .x = x, .y = @intCast(y) });
        const pages = mixer.Pages.of(shape, role);
        for (pages.segments) |s| for (s.first..s.first + s.pages) |p| {
            try std.testing.expect(!taken[p]);
            taken[p] = true;
        };
        if (role.stateIndex() != null) for ([_]u32{ pages.state.first, pages.second }) |p| {
            try std.testing.expect(!taken[p]);
            taken[p] = true;
        };
    };
    // Only the pages that fill the last turn of the banks are left.
    const used = std.mem.count(bool, taken, &.{true});
    try std.testing.expect(count - used < 8);
}
