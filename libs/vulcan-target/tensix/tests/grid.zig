//! Tests of the whole card programs. The model of grid_sim.zig runs all images of all tiles, and
//! every value is compared with exact math.

const std = @import("std");
const grid = @import("../grid.zig");
const grid_plan = @import("../grid_plan.zig");
const grid_data = @import("../grid_data.zig");
const hyper = @import("../hyper.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");
const sim = @import("grid_sim.zig");

const gpa = std.testing.allocator;
const at = grid.at;
const card_first = 0x5000_0000;

const Bench = struct {
    arena: std.heap.ArenaAllocator,
    checker: grid_data.Checker,
    net: *sim.Net,

    fn init(o: grid_plan.Options, list: usize, timing: sim.Timing, seed: u64) !*Bench {
        const b = try gpa.create(Bench);
        errdefer gpa.destroy(b);
        b.arena = .init(gpa);
        errdefer b.arena.deinit();
        const arena = b.arena.allocator();
        const shape: hyper.Shape = .{ .columns = o.size.columns(), .low = o.low };
        const card = try grid_plan.layout(arena, shape, list, card_first);
        const plan = try grid_plan.make(arena, o, card);
        try grid_plan.check(plan);
        b.checker = .{ .arena = arena, .plan = plan, .problem = try .init(arena, shape, card, seed) };
        b.net = try .init(gpa, plan, timing, seed);
        try b.checker.problem.place(b.net);
        try b.net.prepare();
        return b;
    }

    fn deinit(b: *Bench) void {
        b.net.deinit();
        b.arena.deinit();
        gpa.destroy(b);
    }

    fn run(b: *Bench, number: u32, rounds: u32) !void {
        b.checker.plan.arm(number, rounds, 1 << 30);
        try b.net.start();
        if (try b.net.run(20_000_000)) return;
        for (b.net.tiles, 0..) |_, i| if (b.net.done(i) != 1) {
            const a = b.net.args(i);
            std.debug.print("tile {d}: done {d}, phases {any}, codes {any}, saw {d} of {d}\n", .{ i, b.net.done(i), a.phase, a.errors, a.seen, a.want });
        };
        return error.TileFailed;
    }

    /// The values of the first `steps` steps that are wrong.
    fn count(b: *Bench, steps: usize) !usize {
        var wrong: usize = 0;
        for (0..steps) |i| {
            var room: [grid_data.Checker.max_results]grid_data.Result = undefined;
            for (try b.checker.step(b.net, i, &room)) |r| wrong += @intFromBool(!r.good());
        }
        return wrong;
    }

    fn check(b: *Bench, steps: usize) !void {
        for (0..steps) |i| {
            var room: [grid_data.Checker.max_results]grid_data.Result = undefined;
            for (try b.checker.step(b.net, i, &room)) |r| if (!r.good()) {
                std.debug.print("{s}: error {e:.2}, {d} tiles over {e:.1}, first {?d}\n", .{ r.name, r.all, r.wrong_tiles, r.limit, r.first_wrong });
                return error.WrongValues;
            };
        }
        if (steps < 6) return;
        for (b.checker.problem.connections, 0..) |_, i| {
            const r = try b.checker.xInCard(b.net, i);
            if (r.good()) continue;
            std.debug.print("x of connection {d}: error {e:.2}, first tile {?d}\n", .{ i, r.all, r.first_wrong });
            return error.WrongValues;
        }
    }
};

fn good(o: grid_plan.Options, list: usize, rounds: u32, timing: sim.Timing, seed: u64) !void {
    const b = try Bench.init(o, list, timing, seed);
    defer b.deinit();
    try b.run(1, rounds);
    try b.check(grid_plan.steps);
    // All rounds end with the same bytes.
    for (b.checker.plan.tiles[0..o.size.columns()], 0..) |_, i| {
        const l1 = b.net.tiles[i].l1;
        for (0..rounds) |r| {
            const got = std.mem.bytesToValue([2]u32, l1[at.hashes + 8 * r ..][0..8]);
            try std.testing.expectEqual(grid_data.hash(l1[at.residual..][0..at.residual_bytes]), got[0]);
            try std.testing.expectEqual(grid_data.hash(l1[at.x..][0 .. 2 * grid.narrow_tile]), got[1]);
        }
    }
    const want: u16 = switch (o.channels) {
        1 => 1,
        2 => 3,
        else => 15,
    };
    try std.testing.expectEqual(want, b.net.channels);
}

const small: grid_plan.Options = .{ .size = .eight, .low = 2 };

test "tensix grid eight tiles make each step right" {
    for (1..grid_plan.steps + 1) |n| {
        var o = small;
        o.steps = @intCast(n);
        const b = try Bench.init(o, 1, .{}, n);
        defer b.deinit();
        try b.run(1, 1);
        try b.check(n);
    }
}

test "tensix grid eight tiles run lists of connections and rounds" {
    try good(small, 3, 2, .{}, 20);
    try good(.{ .size = .eight, .low = 2, .channels = 4 }, 2, 3, .{}, 21);
    // An odd count of input tiles for up.
    try good(.{ .size = .eight, .low = 1, .channels = 2 }, 2, 1, .{}, 22);
}

test "tensix grid slow and fast networks, units and card memory" {
    const timings = [_]sim.Timing{
        .{ .latency = 1, .spread = 0, .card = 1, .busy = 0, .drag = 0, .tile = .{ .unit = 0, .word = 0 } },
        .{ .spread = 30000 },
        .{ .card = 40000, .spread = 20 },
        .{ .latency = 5, .spread = 10, .tile = .{ .unit = 900 } },
        .{ .drag = 1, .tile = .{ .unit = 30, .word = 30, .rate = 1 } },
    };
    for (timings, 0..) |t, i| try good(small, 2, 2, t, 30 + i);
}

test "tensix grid all 120 tiles at the full size" {
    try good(.{ .channels = 4 }, 2, 1, .{}, 40);
}

test "tensix grid all 120 tiles with a last block of down without padding" {
    try good(.{ .low = 3, .channels = 2 }, 1, 1, .{ .spread = 3000 }, 41);
}

test "tensix grid a second start with other weights on the same tiles" {
    const b = try Bench.init(small, 2, .{}, 50);
    defer b.deinit();
    try b.run(1, 2);
    try b.check(grid_plan.steps);
    b.checker.problem = try .init(b.checker.arena, b.checker.problem.shape, b.checker.plan.card, 51);
    try b.checker.problem.place(b.net);
    try b.run(2, 1);
    try b.check(grid_plan.steps);
}

fn faulty(fault: sim.Fault, limit: u32) !struct { *Bench, bool } {
    const b = try Bench.init(small, 1, .{}, 60);
    errdefer b.deinit();
    b.net.fault = fault;
    b.net.quiet = true;
    b.checker.plan.arm(1, 1, limit);
    try b.net.start();
    return .{ b, try b.net.run(20_000_000) };
}

test "tensix grid a lost packet, acknowledgement or read ends in a code" {
    const faults = [_]sim.Fault{ .{ .lost = 2 }, .{ .lost = 12 }, .{ .no_ack = 3 }, .{ .no_ack = 11 }, .{ .lost_read = 1 }, .{ .lost_read = 9 }, .{ .dead = 2 }, .{ .dead = 6 } };
    for (faults) |f| {
        const b, const ended = try faulty(f, 400_000);
        defer b.deinit();
        try std.testing.expect(!ended);
        var codes: u32 = 0;
        for (b.net.tiles, 0..) |_, i| {
            if (b.net.done(i) > 1) codes |= b.net.args(i).errors[4];
        }
        try std.testing.expect(codes > 1);
        if (f == .dead) try std.testing.expectEqual(@as(u32, 0), b.net.packets);
    }
}

test "tensix grid a wrong bit in a packet gives wrong values" {
    var seen: usize = 0;
    var k: u32 = 1;
    while (k < 60) : (k += 4) {
        const b, const ended = try faulty(.{ .flipped = k }, 1 << 30);
        defer b.deinit();
        try std.testing.expect(ended);
        const hit = b.net.hit orelse continue;
        const right = if (b.count(grid_plan.steps)) |n| n == 0 else |e| return e;
        // A helper gets the multicasts too, but it does not use them.
        const helper = hit >= b.checker.problem.shape.columns and hit != b.net.tiles.len - 1;
        if (right and !helper) {
            std.debug.print("packet {d} to tile {d} is not seen\n", .{ k, hit });
            return error.TestUnexpectedResult;
        }
        seen += @intFromBool(!right);
    }
    try std.testing.expect(seen >= 8);
}

test "tensix grid packets that are very late change nothing" {
    for ([_]u32{ 3, 7, 11 }, 0..) |every, i| {
        const b = try Bench.init(small, 2, .{}, 70 + i);
        defer b.deinit();
        b.net.fault = .{ .late = .{ .every = every, .time = 60_000 } };
        try b.run(1, 2);
        try b.check(grid_plan.steps);
    }
}

test "tensix grid a bad plan is refused" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const shape: hyper.Shape = .{ .columns = 80, .low = 10 };
    const card = try grid_plan.layout(arena, shape, 4, card_first);
    const p = try grid_plan.make(arena, .{}, card);
    try grid_plan.check(p);
    // 88 tiles own a slice of the partial products, 32 helpers one of the squares.
    var owners: [2]u32 = @splat(0);
    for (p.tiles) |t| {
        owners[0] += @intFromBool(t.args.work & grid.Work.factor != 0);
        owners[1] += @intFromBool(t.args.work & grid.Work.low != 0);
    }
    try std.testing.expectEqual([2]u32{ 32, 88 }, owners);
    try std.testing.expectEqual(@as(u32, 512), p.tiles[0].sends[1][0].len & 0xffff);

    const t = &p.tiles[3];
    const Change = struct { word: *u32, value: u32 };
    const changes = [_]Change{
        .{ .word = &t.sends[0][1].coord, .value = 9 | 4 << 6 },
        .{ .word = &t.sends[0][1].dst, .value = at.args },
        .{ .word = &t.sends[1][5].dst, .value = at.end - 64 },
        .{ .word = &t.sends[1][5].len, .value = 512 },
        .{ .word = &t.sends[1][5].src, .value = at.partial + 4 },
        .{ .word = &t.rows[1].write.dst, .value = card.connections[1].up },
        .{ .word = &t.rows[1].write.src, .value = at.y },
        .{ .word = &t.rows[2].reads[1][0].src, .value = card.end },
        .{ .word = &t.rows[2].reads[2][3].dst, .value = at.received[0] },
        .{ .word = &t.rows[0].reads[0][0].coord, .value = 1 | 2 << 6 },
        .{ .word = &t.slab.writes[1].dst, .value = card.residual },
        .{ .word = &t.args.result_at[1], .value = at.squares },
        .{ .word = &p.rootTile().args.rects[2], .value = 14 | 11 << 6 | 14 << 12 | 2 << 18 },
        .{ .word = &p.rootTile().args.cast_tiles, .value = 119 },
        .{ .word = &p.rootTile().args.leaves, .value = 118 },
    };
    for (changes, 0..) |c, i| {
        const old = c.word.*;
        c.word.* = c.value;
        std.testing.expectError(error.BadPlan, grid_plan.check(p)) catch |e| {
            std.debug.print("change {d} is not seen\n", .{i});
            return e;
        };
        c.word.* = old;
    }
    try grid_plan.check(p);
}

test "tensix grid images are small and have no word that only RV64 has" {
    var im = try grid.build(gpa, sim.cores);
    defer im.deinit(gpa);
    for ([_]@TypeOf(im.unpack){ im.brisc, im.ncrisc, im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < 28 * 1024);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}
