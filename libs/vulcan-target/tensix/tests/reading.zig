//! Tests of the images that hold the service and the hyper programs. Rounds of matrices, of experts
//! and of hyper connections follow each other on the model of reading_sim.zig, and all results are
//! compared with exact math.

const std = @import("std");
const data = @import("../hyper_data.zig");
const expert = @import("../expert.zig");
const grid = @import("../grid.zig");
const grid_data = @import("../grid_data.zig");
const grid_plan = @import("../grid_plan.zig");
const hyper = @import("../hyper.zig");
const queue = @import("../queue.zig");
const reading = @import("../reading.zig");
const service = @import("../service.zig");
const shared = @import("../shared.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");
const sim = @import("reading_sim.zig");
const tile = @import("tile.zig");

const gpa = std.testing.allocator;
const World = sim.World;
const Task = World.Task;
const Parts = reading.Parts;
const rows = 32;
const latent = 2560;
const hidden = 640;
const slice = 64;

/// Weights of blocks of 128 outputs: the bytes for card memory and the values that they hold.
const Stream = struct { bytes: []u8, values: []f32, inputs: usize };

fn stream(arena: std.mem.Allocator, r: std.Random, outputs: usize, inputs: usize, format: shared.WeightFormat) !Stream {
    const size: usize = 4 * format.tileBytes();
    const s: Stream = .{ .bytes = try arena.alloc(u8, outputs / 128 * (inputs / 32) * size), .values = try arena.alloc(f32, outputs * inputs), .inputs = inputs };
    @memset(s.bytes, 0);
    const scale = 2 / @sqrt(@as(f32, @floatFromInt(inputs)));
    for (0..outputs) |o| for (0..inputs / 16) |g| {
        const row = s.bytes[(o / 128 * (inputs / 32) + g / 2) * size ..][0..size];
        const line = o % 128 / 32 * 64 + (o % 32 / 16 * 2 + g % 2) * 16 + o % 16;
        const out = s.values[o * inputs + g * 16 ..][0..16];
        var v: [16]f32 = undefined;
        for (&v) |*x| x.* = r.floatNorm(f32) * scale;
        switch (format) {
            .bfp8 => {
                const to = row[256 + line * 16 ..][0..16];
                data.packGroup(&v, &row[line], to);
                for (out, to) |*x, b| x.* = data.weightOf(row[line], b);
            },
            .bfp4 => {
                var top: f32 = 0;
                for (v) |x| top = @max(top, @abs(x));
                const e = std.math.ilogb(top);
                row[line] = @intCast(e + 127);
                for (v, 0..) |x, i| {
                    const q: u8 = @intFromFloat(@min(7, @round(std.math.scalbn(@abs(x), 2 - e))));
                    const nibble = if (x < 0 and q != 0) q | 8 else q;
                    row[256 + line * 8 + i / 2] |= nibble << @intCast(i % 2 * 4);
                    out[i] = tile.Tile.weight4(row[line], nibble);
                }
            },
        }
    };
    return s;
}

/// The matrix and the experts of the rounds between the hyper rounds, and what they must give.
const Load = struct {
    const kinds = 2;
    matrices: [kinds]u32,
    experts: [kinds]u32,
    input: []const u8,
    matrix_want: [kinds][]f64,
    expert_want: [kinds][]f64,
    end: u32,

    /// Puts all weights in card memory from `first` on. An expert job has slice `k` of expert `k`.
    fn init(arena: std.mem.Allocator, w: *World, first: u32, seed: u64) !Load {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const x = try arena.alloc(f32, rows * latent);
        for (x) |*v| v.* = data.fromBf16(data.toBf16(r.floatNorm(f32)));
        const input = try arena.alloc(u8, latent / 32 * grid.narrow_tile);
        data.narrowTiles(input, x, latent);
        var l: Load = .{ .matrices = undefined, .experts = undefined, .input = input, .matrix_want = undefined, .expert_want = undefined, .end = first };
        for (0..kinds) |k| {
            const s = try stream(arena, r, 128, latent, .bfp8);
            l.matrices[k] = try l.place(w, s.bytes, shared.chunk_bytes);
            l.matrix_want[k] = try product(arena, s.values, x, latent);

            const up = try stream(arena, r, hidden * 2, latent, .bfp4);
            const down = try stream(arena, r, latent, hidden, .bfp4);
            l.experts[k] = try l.place(w, try std.mem.concat(arena, u8, &.{ up.bytes, down.bytes }), 2 * 4 * 576);
            const both = try product(arena, up.values[k * 128 * latent ..][0 .. 128 * latent], x, latent);
            const inner = try arena.alloc(f64, rows * slice);
            for (0..rows) |t| for (0..slice) |h| {
                const gate = both[t * 128 + h];
                inner[t * slice + h] = gate / (1 + @exp(-gate)) * both[t * 128 + slice + h];
            };
            l.expert_want[k] = try arena.alloc(f64, rows * latent);
            for (0..rows) |t| for (0..latent) |o| {
                var sum: f64 = 0;
                for (0..slice) |h| sum += down.values[o * hidden + k * slice + h] * inner[t * slice + h];
                l.expert_want[k][t * latent + o] = sum;
            };
        }
        return l;
    }

    fn place(l: *Load, w: *World, bytes: []const u8, chunk: u32) !u32 {
        const at = l.end;
        try grid_data.put(w, .{ .address = at, .chunk = chunk, .bytes = bytes });
        const chunks = std.math.divCeil(usize, bytes.len, chunk) catch unreachable;
        l.end += @intCast((std.math.divCeil(usize, chunks, 8) catch unreachable) * chunk);
        return at;
    }

    fn product(arena: std.mem.Allocator, w: []const f32, x: []const f32, inputs: usize) ![]f64 {
        const outputs = w.len / inputs;
        const out = try arena.alloc(f64, rows * outputs);
        for (0..rows) |t| for (0..outputs) |o| {
            var sum: f64 = 0;
            for (w[o * inputs ..][0..inputs], x[t * inputs ..][0..inputs]) |a, b| sum += @as(f64, a) * b;
            out[t * outputs + o] = sum;
        };
        return out;
    }
};

/// Host memory behind the places of the other rounds, for the tests of mixer.zig.
pub const delta_host_bytes = 0x60_0000;

pub const Setup = struct {
    size: grid_plan.Size = .eight,
    low: u32 = 2,
    connections: usize = 3,
    timing: sim.Timing = .{},
    seed: u64 = 1,
    limit: u32 = 1 << 30,
    /// The tiles that get an expert job. The others have an empty record in that round.
    experts: usize = 2,
    /// The place for the residual that goes to the host comes before the one that comes from it.
    store_first: bool = false,
    /// The images also run the lists of the delta net, and this is their room in each bank.
    delta: bool = false,
    delta_bytes: u32 = 0,
};

pub const Bench = struct {
    arena: std.heap.ArenaAllocator,
    s: Setup,
    shape: hyper.Shape,
    plan: grid_plan.Plan,
    world: *World,
    problem: grid_data.Problem,
    bases: []u32,
    load: Load,
    /// The results of the first rounds of the service.
    first: [2]?[]u8 = @splat(null),

    const max = 40_000_000;

    pub fn init(s: Setup) !*Bench {
        const b = try gpa.create(Bench);
        errdefer gpa.destroy(b);
        b.* = .{ .arena = .init(gpa), .s = s, .shape = .{ .columns = s.size.columns(), .low = s.low }, .plan = undefined, .world = undefined, .problem = undefined, .bases = undefined, .load = undefined };
        errdefer b.arena.deinit();
        const arena = b.arena.allocator();
        const place = try grid_plan.layoutRound(arena, b.shape, reading.weights_align);
        const plan = try grid_plan.make(arena, .{ .size = s.size, .low = s.low, .map = reading.map, .delta = s.delta }, place.card);
        try grid_plan.check(plan);
        const first: u32 = @intCast(s.connections * place.stride);
        b.plan = plan;
        const host = try arena.alloc(u8, sim.host_size + if (s.delta) @as(usize, delta_host_bytes) else 0);
        @memset(host, 0);
        const coords = try arena.alloc(grid_plan.Coord, plan.tiles.len);
        for (coords, plan.tiles) |*to, t| to.* = t.at;
        b.world = try .init(gpa, .{ .coords = coords, .host = host, .host_base = sim.host_base, .bank_bytes = first + 0x40_0000 + s.delta_bytes, .timing = s.timing, .seed = s.seed, .delta = s.delta });
        errdefer b.world.deinit();
        try b.world.begin(plan, s.limit);
        // The connections of the problem have the places of the plan, each from its own base on.
        b.bases = try arena.alloc(u32, s.connections);
        const list = try arena.alloc(grid_plan.Connection, s.connections);
        const rel = place.card.connections[0];
        for (list, b.bases, 0..) |*c, *base, k| {
            base.* = @intCast(k * place.stride);
            c.* = .{ .norm = base.* + rel.norm, .down = base.* + rel.down, .up = base.* + rel.up, .y = 0, .x = 0 };
        }
        b.problem = try .init(arena, b.shape, .{ .residual = 0, .result = 0, .connections = list, .first = 0, .end = 0 }, s.seed);
        for (b.problem.connections) |c| for (c.blobs[0..3]) |blob| try grid_data.put(b.world, blob);
        b.load = try .init(arena, b.world, first, s.seed + 9);
        try std.testing.expect(b.load.end <= b.world.banks[0].len);
        return b;
    }

    pub fn deinit(b: *Bench) void {
        b.world.deinit();
        b.arena.deinit();
        gpa.destroy(b);
    }

    pub fn places(b: *const Bench) struct { y: usize, x: usize, load: usize, store: usize } {
        const pair = b.shape.columns * 2 * grid.narrow_tile;
        const wide = b.shape.columns * grid.at.residual_bytes;
        const far = sim.free_at + 2 * pair;
        const swap = b.s.store_first;
        return .{ .y = sim.free_at, .x = sim.free_at + pair, .load = if (swap) far + wide else far, .store = if (swap) far else far + wide };
    }

    pub fn hyperRound(b: *Bench, work: u32, connection: usize) !bool {
        return b.hyperRoundIn(work, connection, max);
    }

    /// The address of y, and the bytes from one part to the next when y has parts.
    pub fn partsRound(b: *Bench, work: u32, connection: usize, y: u64, stride: u32) !bool {
        const arena = b.arena.allocator();
        const at = b.places();
        const tasks = try arena.alloc(Task, b.world.tiles.len);
        const to: reading.Places = .{ .y = y, .x = sim.host_base + at.x, .load = sim.host_base + at.load, .store = sim.host_base + at.store };
        for (tasks, b.plan.tiles) |*t, p| {
            var o = reading.order(p.column, b.shape.columns, work | grid.Work.parts, b.bases[connection], to);
            o.stride = stride;
            t.* = .{ .order = o };
        }
        return b.world.round(.hyper, tasks, &.{}, max);
    }

    fn hyperRoundIn(b: *Bench, work: u32, connection: usize, limit: u64) !bool {
        const arena = b.arena.allocator();
        const w = b.world;
        const at = b.places();
        const tasks = try arena.alloc(Task, w.tiles.len);
        const to: reading.Places = .{ .y = sim.host_base + at.y, .x = sim.host_base + at.x, .load = sim.host_base + at.load, .store = sim.host_base + at.store };
        for (tasks, b.plan.tiles) |*t, p| t.* = .{ .order = reading.order(p.column, b.shape.columns, work, b.bases[connection], to) };
        return w.round(.hyper, tasks, &.{}, limit);
    }

    /// Puts the residual, or y of a connection, where the tiles look for it.
    pub fn giveResidual(b: *Bench, x: [grid.row_blocks][]const f32) !void {
        const tiles = try b.arena.allocator().alloc(u8, b.shape.columns * hyper.column_bytes);
        for (x, 0..) |v, k| {
            data.residualTiles(tiles, v, b.shape.columns);
            for (0..b.shape.columns) |c| @memcpy(b.world.host[b.places().load + (c * grid.row_blocks + k) * hyper.column_bytes ..][0..hyper.column_bytes], tiles[c * hyper.column_bytes ..][0..hyper.column_bytes]);
        }
    }

    pub fn giveY(b: *Bench, connection: usize) void {
        const size = b.shape.columns * grid.narrow_tile;
        for (b.problem.connections[connection].y, 0..) |y, k| data.narrowTiles(b.world.host[b.places().y + k * size ..][0..size], y, 32 * b.shape.columns);
    }

    fn checkX(b: *Bench, connection: usize) !void {
        const size = b.shape.columns * grid.narrow_tile;
        const got = try b.arena.allocator().alloc(f32, rows * 32 * b.shape.columns);
        for (b.problem.connections[connection].exact, 0..) |e, k| {
            data.narrowOf(got, b.world.host[b.places().x + k * size ..][0..size], 32 * b.shape.columns);
            try close("x", e.x, got, 0.006, 0.001);
        }
    }

    pub fn checkResidual(b: *Bench, connection: usize) !void {
        const arena = b.arena.allocator();
        const tiles = try arena.alloc(u8, b.shape.columns * hyper.column_bytes);
        const got = try arena.alloc(f32, b.problem.connections[0].exact[0].result.len);
        for (b.problem.connections[connection].exact, 0..) |e, k| {
            for (0..b.shape.columns) |c| @memcpy(tiles[c * hyper.column_bytes ..][0..hyper.column_bytes], b.world.host[b.places().store + (c * grid.row_blocks + k) * hyper.column_bytes ..][0..hyper.column_bytes]);
            data.residualOf(got, tiles, b.shape.columns);
            try close("residual", e.result, got, 0.001, 0.0005);
        }
    }

    /// A matrix round with a job on each tile but the last, and an expert round. The results are near
    /// the exact ones, and all later rounds give the bytes of the first.
    pub fn serviceRounds(b: *Bench) !void {
        const arena = b.arena.allocator();
        const w = b.world;
        for ([_]service.Kind{ .matrix, .expert }, &b.first) |kind, *first| {
            const is_matrix = kind == .matrix;
            const outputs: usize = if (is_matrix) 128 else latent;
            const bytes = outputs * rows * 2;
            const count = if (is_matrix) w.tiles.len - 1 else b.s.experts;
            const tasks = try arena.alloc(Task, w.tiles.len);
            @memset(tasks, .{});
            for (tasks[0..count], 0..) |*t, i| {
                const k = i % Load.kinds;
                t.job = if (is_matrix)
                    .{ .x = w.areaOf(), .weights = b.load.matrices[k], .a = latent / 32, .b = 1, .to = sim.free_at + i * bytes }
                else
                    .{ .x = w.areaOf(), .weights = b.load.experts[k], .a = @intCast(k), .b = 1, .to = sim.free_at + i * bytes };
            }
            const out = w.host[sim.free_at..][0 .. count * bytes];
            @memset(out, 0xee);
            if (!try w.round(kind, tasks, b.load.input, max)) return error.NoFlag;
            if (first.*) |old| {
                try std.testing.expectEqualSlices(u8, old, out);
                continue;
            }
            first.* = try arena.dupe(u8, out);
            const got = try arena.alloc(f32, rows * outputs);
            for (0..count) |i| {
                data.narrowOf(got, out[i * bytes ..][0..bytes], outputs);
                try close(@tagName(kind), (if (is_matrix) b.load.matrix_want else b.load.expert_want)[i % Load.kinds], got, 0.01, 0.007);
            }
        }
    }

    /// The rounds of a slab. `between` runs after each hyper round.
    pub fn slab(b: *Bench, between: bool) !void {
        const w = b.world;
        const c = b.problem.connections;
        try b.giveResidual(c[0].before);
        for (c, 0..) |_, k| {
            w.poison();
            const work = Parts.read | if (k == 0) Parts.load else Parts.write;
            if (!try b.hyperRound(work, k)) return error.NoFlag;
            try b.checkX(k);
            if (between) {
                w.poison();
                try b.serviceRounds();
            }
            b.giveY(k);
        }
        w.poison();
        if (!try b.hyperRound(Parts.write | Parts.store, 0)) return error.NoFlag;
        try b.checkResidual(c.len - 1);
    }
};

fn close(name: []const u8, want: []const f64, got: []const f32, limit: f64, bias: f64) !void {
    const d: data.Difference = .of(want, got);
    if (d.relative < limit and @abs(d.scale - 1) < bias) return;
    std.debug.print("{s}: error {e:.2}, factor {d:.5}\n", .{ name, d.relative, d.scale });
    return error.WrongValues;
}

test "tensix reading eight tiles run hyper rounds between rounds of matrices and experts" {
    const b = try Bench.init(.{});
    defer b.deinit();
    try b.serviceRounds();
    try b.slab(true);
    // A second slab starts with another residual on the same tiles.
    try b.slab(false);
    try b.serviceRounds();
    try std.testing.expect(try b.world.stop(1_000_000));
}

test "tensix reading a hyper round leaves no register of the coprocessor changed for the service" {
    const b = try Bench.init(.{ .seed = 80, .connections = 1 });
    defer b.deinit();
    try b.serviceRounds();
    const t = b.world.tiles[0];
    const arena = b.arena.allocator();
    const before = try arena.dupe(u32, t.cfg);
    const threads = t.threads;
    try b.slab(false);
    // A matrix round and an expert round set again what they need.
    try b.serviceRounds();
    var wrong: usize = 0;
    for (before, t.cfg, 0..) |x, y, i| if (x != y) {
        wrong += 1;
        std.debug.print("register {d}: {x} and {x}\n", .{ i, x, y });
    };
    for (threads, t.threads, 0..) |x, y, n| for (x.cfg, y.cfg, 0..) |v, w, i| if (v != w) {
        wrong += 1;
        std.debug.print("register {d} of thread {d}: {x} and {x}\n", .{ i, n, v, w });
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "tensix reading slow and fast networks, units and host memory" {
    const timings = [_]sim.Timing{
        .{ .latency = 1, .spread = 0, .card = 1, .host = 1, .busy = 0, .drag = 0, .tile = .{ .unit = 0, .word = 0 } },
        .{ .spread = 30000 },
        .{ .card = 40000, .spread = 20, .host = 1 },
        .{ .host = 60000, .card = 1 },
        .{ .latency = 5, .spread = 10, .tile = .{ .unit = 900 } },
        .{ .drag = 1, .tile = .{ .unit = 30, .word = 30, .rate = 1 } },
    };
    for (timings, 0..) |t, i| {
        const b = try Bench.init(.{ .timing = t, .seed = 20 + i, .low = @intCast(1 + i % 2), .store_first = i % 2 == 0, .connections = 2 });
        defer b.deinit();
        try b.slab(i < 2);
    }
}

test "tensix reading all 120 tiles at the full size" {
    const b = try Bench.init(.{ .size = .all, .low = 10, .connections = 2, .seed = 40, .experts = 4 });
    defer b.deinit();
    try b.slab(true);
}

test "tensix reading parts of a round alone give the values of one round" {
    const b = try Bench.init(.{ .seed = 50, .connections = 2 });
    defer b.deinit();
    const c = b.problem.connections;
    try b.giveResidual(c[0].before);
    const parts = [_]u32{ Parts.load, 0, Parts.read, 0, Parts.write, Parts.store, Parts.read, Parts.write, Parts.store };
    const connection = [_]usize{ 0, 0, 0, 0, 0, 0, 1, 1, 1 };
    for (parts, connection) |work, k| {
        b.world.poison();
        if (work == Parts.write) b.giveY(k);
        try std.testing.expect(try b.hyperRound(work, k));
        if (work == Parts.read) try b.checkX(k);
        if (work == Parts.store) try b.checkResidual(k);
    }
}

test "tensix reading rows of zeros stay zero and do not change the others" {
    const b = try Bench.init(.{ .seed = 60, .connections = 1 });
    defer b.deinit();
    const arena = b.arena.allocator();
    const c = &b.problem.connections[0];
    const width = 32 * b.shape.columns;
    // The rows from 5 on are missing in the first block, and the second block has no rows.
    var before: [grid.row_blocks][]const f32 = undefined;
    for (&before, c.before, 0..) |*to, from, k| {
        const x = try arena.dupe(f32, from);
        @memset(x[(if (k == 0) @as(usize, 5) else 0) * 4 * width ..], 0);
        const y = try arena.dupe(f32, c.y[k]);
        @memset(y[(if (k == 0) @as(usize, 5) else 0) * width ..], 0);
        c.y[k] = y;
        c.exact[k] = try .init(arena, c.weights, x, y);
        to.* = x;
    }
    try b.giveResidual(before);
    try std.testing.expect(try b.hyperRound(Parts.load | Parts.read, 0));
    b.giveY(0);
    const got = try arena.alloc(f32, rows * width);
    data.narrowOf(got, b.world.host[b.places().x..][0 .. b.shape.columns * grid.narrow_tile], width);
    try close("x", c.exact[0].x, got, 0.006, 0.001);
    try std.testing.expect(std.mem.allEqual(f32, got[5 * width ..], 0));
    try std.testing.expect(try b.hyperRound(Parts.write | Parts.store, 0));
    const tiles = try arena.alloc(u8, b.shape.columns * hyper.column_bytes);
    for (0..b.shape.columns) |t| @memcpy(tiles[t * hyper.column_bytes ..][0..hyper.column_bytes], b.world.host[b.places().store + t * grid.row_blocks * hyper.column_bytes ..][0..hyper.column_bytes]);
    const wide = try arena.alloc(f32, rows * 4 * width);
    data.residualOf(wide, tiles, b.shape.columns);
    try close("residual", c.exact[0].result, wide, 0.001, 0.0005);
    try std.testing.expect(std.mem.allEqual(f32, wide[5 * 4 * width ..], 0));
}

test "tensix reading a lost request or a dead core ends in a code and gives no flag" {
    const faults = [_]sim.Fault{ .{ .lost = 1 }, .{ .lost = 9 }, .{ .lost = 14 }, .{ .lost = 50 }, .{ .dead = 2 }, .{ .dead = 7 }, .{ .no_brisc = 1 }, .{ .no_brisc = 7 } };
    for (faults) |f| {
        const b = try Bench.init(.{ .seed = 70, .connections = 1, .limit = 300_000 });
        defer b.deinit();
        try b.giveResidual(b.problem.connections[0].before);
        b.world.fault = f;
        b.world.quiet = true;
        if (try b.hyperRoundIn(Parts.load | Parts.read, 0, 6_000_000)) {
            std.debug.print("the round ends with {any}\n", .{f});
            return error.TestUnexpectedResult;
        }
        var codes: u32 = 0;
        for (b.world.tiles, 0..) |_, i| for (b.world.args(i).errors) |e| {
            codes += @intFromBool(e != 0);
        };
        // The dead tile has no code. The tiles that wait for it have one. Without the feeder no tile
        // starts the round: the service waits for the number of the input, which has no limit.
        const feeder_dead = f == .dead and f.dead == b.world.tiles.len - 1;
        if (codes == 0 and !feeder_dead) {
            std.debug.print("no code for {any}\n", .{f});
            return error.TestUnexpectedResult;
        }
    }
}

/// True for the words that call a part or a helper at another place.
fn isCall(w: u32) bool {
    const op = w & 0x7f;
    return op == 0x17 or op == 0x6f or op == 0x67;
}

const helper_words = 12;

fn wordsOf(arena: std.mem.Allocator, image: anytype) ![]u32 {
    try std.testing.expectEqual(@as(usize, 1), image.segments.len);
    const bytes = image.segments[0].bytes;
    const out = try arena.alloc(u32, bytes.len / 4);
    for (out, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
    return out;
}

test "tensix reading the rounds of the service have the code of the service images at its places" {
    var state = std.heap.ArenaAllocator.init(gpa);
    defer state.deinit();
    const arena = state.allocator();
    const old = try queue.build(arena, sim.options.queue);
    for ([_]bool{ false, true }) |lists| try samePlaces(arena, old, try reading.build(arena, .{ .queue = sim.options.queue, .brisc = sim.options.brisc, .delta = lists }));
}

fn samePlaces(arena: std.mem.Allocator, old: anytype, new: reading.Images) !void {
    inline for (.{ "reader", "unpack", "math", "pack" }) |name| {
        const a = try wordsOf(arena, @field(old, name));
        const b = try wordsOf(arena, @field(new, name));
        try std.testing.expect(4 * b.len <= 0x8000);
        try rv32_run.checkWords(b);
        // Only the calls of helpers, which are behind the code, and the block of the stop round in
        // `main` differ. The last words of the old image are the helpers.
        var first: usize = a.len;
        var last: usize = 0;
        for (a[0 .. a.len - helper_words], b[0 .. a.len - helper_words], 0..) |x, y, i| {
            if (x == y or (isCall(x) and isCall(y))) continue;
            first = @min(first, i);
            last = i;
        }
        std.testing.expect(first < last and last - first < 64 and last < 400) catch |e| {
            std.debug.print("{s}: words {d} to {d} of {d} differ\n", .{ name, first, last, a.len });
            return e;
        };
    }
    const b = try wordsOf(arena, new.brisc);
    try std.testing.expect(4 * b.len <= 0x8000);
    try rv32_run.checkWords(b);
}
