//! Tests of the hyper connection programs. The model of tile.zig runs all five images on random
//! weights and compares every step with values in f64.

const std = @import("std");
const hyper = @import("../hyper.zig");
const data = @import("../hyper_data.zig");
const dst = @import("../dst.zig");
const encode = @import("../encode.zig");
const config = @import("../config.zig");
const shared = @import("../shared.zig");
const tile = @import("tile.zig");
const elf = @import("elf.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Tile = tile.Tile;

pub fn options() hyper.Options {
    return .{
        .brisc = .{ .base = 0x1000, .limit = 0x9000, .stack_top = 0xffb0_2000 },
        .ncrisc = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
        .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
        .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
        .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
        .args = 0x29000,
        .done = 0x2a000,
    };
}

const l1_base = 0x2c000;

const Case = struct {
    arena: std.mem.Allocator,
    shape: hyper.Shape,
    weights: data.Weights,
    residual: []f32,
    y: []f32,

    fn init(arena: std.mem.Allocator, shape: hyper.Shape, seed: u64) !Case {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const width = 32 * shape.columns;
        const wide = 4 * width;
        const rank = 32 * shape.low;
        const c: Case = .{
            .arena = arena,
            .shape = shape,
            .weights = .{
                .shape = shape,
                .norm = try normal(arena, r, wide, 0.2, true),
                .down = try normal(arena, r, rank * wide, 6 / @sqrt(@as(f32, @floatFromInt(wide))), false),
                .inject = try normal(arena, r, 4 * wide, 6 / @sqrt(@as(f32, @floatFromInt(wide))), false),
                .up = try normal(arena, r, wide * rank, 3 / @sqrt(@as(f32, @floatFromInt(rank))), false),
            },
            .residual = try normal(arena, r, 32 * wide, 1, false),
            .y = try normal(arena, r, 32 * width, 0.7, true),
        };
        // The size of a stream changes from row to row and from stream to stream.
        for (0..32 * 4) |i| for (c.residual[i * width ..][0..width]) |*v| {
            v.* *= std.math.pow(f32, 1.7, @as(f32, @floatFromInt(i % 13)) - 5);
        };
        return c;
    }

    fn normal(arena: std.mem.Allocator, r: std.Random, n: usize, size: f32, narrow: bool) ![]f32 {
        const out = try arena.alloc(f32, n);
        for (out) |*v| {
            v.* = r.floatNorm(f32) * size;
            if (narrow) v.* = data.fromBf16(data.toBf16(v.*));
        }
        return out;
    }
};

const card: hyper.Card = .{
    .residual = 0x1_0000,
    .result = 0x3_0000,
    .norm = 0x5_0000,
    .down = 0x6_0000,
    .up = 0xc_0000,
    .x = 0x12_0000,
    .y = 0x13_0000,
};
const bank_bytes = 0x14_0000;

fn arguments(ops: []const hyper.Op, port: u32) hyper.Args {
    var a: hyper.Args = .{ .count = @intCast(ops.len), .port = port, .limit = 1 << 30 };
    @memcpy(a.ops[0..ops.len], ops);
    return a;
}

fn place(t: *Tile, c: Case) !void {
    const columns = c.shape.columns;
    const residual = try c.arena.alloc(u8, columns * hyper.column_bytes);
    data.residualTiles(residual, c.residual, columns);
    t.spread(card.residual, residual, hyper.column_bytes);
    const norm = try c.arena.alloc(u8, (columns + 1) / 2 * hyper.narrow_tile);
    data.normTiles(norm, c.weights.norm, columns);
    t.spread(card.norm, norm, hyper.max_chunk);
    for ([_]data.Side{ .down, .up }, [_]u32{ card.down, card.up }) |side, at| {
        const bytes = try c.arena.alloc(u8, data.matrixBytes(c.shape, side));
        data.packMatrix(bytes, c.weights, side);
        t.spread(at, bytes, hyper.weight_chunk);
    }
    const y = try c.arena.alloc(u8, columns * hyper.narrow_tile);
    data.narrowTiles(y, c.y, 32 * columns);
    t.spread(card.y, y, hyper.max_chunk);
}

const Limits = struct { factor: f64 = 1e-6, n: f64 = 0.0035, low: f64 = 0.012, gain: f64 = 0.012, x: f64 = 0.012, result: f64 = 0.012 };

fn check(name: []const u8, want: []const f64, got: []const f32, limit: f64) !void {
    const d = data.Difference.of(want, got);
    if (d.relative <= limit and @abs(d.scale - 1) <= limit) return;
    std.debug.print("{s}: relative {e:.3}, largest {e:.3}, scale {d:.5}\n", .{ name, d.relative, d.largest, d.scale });
    return error.TestUnexpectedResult;
}

/// Compares every step with the exact values of the weights that are in card memory.
fn compare(t: *Tile, c: Case, a: hyper.Areas, limits: Limits) !void {
    const columns = c.shape.columns;
    const width = 32 * columns;
    const down = try c.arena.alloc(u8, data.matrixBytes(c.shape, .down));
    const up = try c.arena.alloc(u8, data.matrixBytes(c.shape, .up));
    data.packMatrix(down, c.weights, .down);
    data.packMatrix(up, c.weights, .up);
    const exact: data.Exact = try .init(c.arena, try data.roundedWeights(c.arena, c.weights, down, up), c.residual, c.y);

    var factor: [32 * 4]f32 = undefined;
    var gain: [32 * 4]f32 = undefined;
    for (0..32) |r| {
        factor[4 * r ..][0..4].* = data.factorsOf(f32, t.l1[a.factor..][0..hyper.wide_tile], r);
        gain[4 * r ..][0..4].* = data.factorsOf(u16, t.l1[a.low + c.shape.low * hyper.narrow_tile ..][0..hyper.narrow_tile], r);
    }
    try check("factor", exact.factor, &factor, limits.factor);
    // n has its four streams tile by tile.
    const n = try c.arena.alloc(f32, 32 * 4 * width);
    const n_tiles = try c.arena.alloc(u8, columns * hyper.column_bytes);
    for (0..n_tiles.len / 4) |i| {
        const v = data.fromBf16(std.mem.readInt(u16, t.l1[a.n + 2 * i ..][0..2], .little));
        std.mem.writeInt(u32, n_tiles[4 * i ..][0..4], @bitCast(v), .little);
    }
    data.residualOf(n, n_tiles, columns);
    try check("n", exact.n, n, limits.n);
    const low = try c.arena.alloc(f32, 32 * 32 * c.shape.low);
    data.narrowOf(low, t.l1[a.low..][0 .. c.shape.low * hyper.narrow_tile], 32 * c.shape.low);
    try check("low", exact.low, low, limits.low);
    try check("gain", exact.gain, &gain, limits.gain);

    const x_tiles = try c.arena.alloc(u8, columns * hyper.narrow_tile);
    t.gather(card.x, x_tiles, hyper.max_chunk);
    const x = try c.arena.alloc(f32, 32 * width);
    data.narrowOf(x, x_tiles, width);
    try check("x", exact.x, x, limits.x);
    const result_tiles = try c.arena.alloc(u8, columns * hyper.column_bytes);
    t.gather(card.result, result_tiles, hyper.column_bytes);
    const result = try c.arena.alloc(f32, 32 * 4 * width);
    data.residualOf(result, result_tiles, columns);
    try check("result", exact.result, result, limits.result);
    // The residual keeps all its bits: the change is the gain of the tile times y, rounded once.
    for (0..32) |r| for (0..4) |s| for (0..width) |i| {
        const at = (4 * r + s) * width + i;
        try std.testing.expectEqual(@mulAdd(f32, gain[4 * r + s], c.y[r * width + i], c.residual[at]), result[at]);
    };
}

fn runCase(shape: hyper.Shape, seed: u64, timing: tile.Timing, port: u32) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const c: Case = try .init(arena_state.allocator(), shape, seed);
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    const t = try Tile.init(gpa, im, options(), bank_bytes, seed, timing);
    defer t.deinit();
    try place(t, c);
    const areas: hyper.Areas = try .of(shape, l1_base);
    try t.run(&arguments(&hyper.connection(shape, areas, card), port), 60_000_000);
    try compare(t, c, areas, .{});
    try std.testing.expectEqual(4 * (shape.downBlocks() * 4 * shape.columns + shape.columns * shape.low), t.products);
}

test "tensix hyper one read and one write match exact values" {
    try runCase(.{ .columns = 4, .low = 2 }, 1, .{}, 0);
}

test "tensix hyper shapes with an odd column count, padding and rings that wrap" {
    try runCase(.{ .columns = 1, .low = 1 }, 2, .{}, 0);
    try runCase(.{ .columns = 3, .low = 3 }, 3, .{}, 1);
    try runCase(.{ .columns = 5, .low = 4 }, 4, .{}, 2);
    try runCase(.{ .columns = 15, .low = 2 }, 5, .{}, 0);
}

test "tensix hyper slow and fast units and card memory" {
    const timings = [_]tile.Timing{
        .{ .read = 0, .write = 0, .unit = 0, .word = 0 },
        .{ .read = 3000, .write = 20, .unit = 5 },
        .{ .read = 20, .write = 4000, .unit = 5 },
        .{ .read = 20, .write = 20, .unit = 900 },
        .{ .read = 200, .write = 200, .unit = 30, .word = 30, .rate = 1 },
    };
    for (timings, 0..) |timing, i| try runCase(.{ .columns = 5, .low = 2 }, 10 + i, timing, 0);
    // The reader fills a slot of the ring as soon as it is free, and the unpackers are far behind.
    try runCase(.{ .columns = 15, .low = 2 }, 20, .{ .read = 0, .write = 0, .unit = 600 }, 0);
}

test "tensix hyper three starts in a row without a reload" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    const t = try Tile.init(gpa, im, options(), bank_bytes, 7, .{});
    defer t.deinit();
    for ([_]hyper.Shape{ .{ .columns = 3, .low = 2 }, .{ .columns = 2, .low = 4 }, .{ .columns = 3, .low = 2 } }, 0..) |shape, i| {
        const c: Case = try .init(arena_state.allocator(), shape, 20 + i);
        try place(t, c);
        const areas: hyper.Areas = try .of(shape, l1_base);
        try t.run(&arguments(&hyper.connection(shape, areas, card), 0), 60_000_000);
        try compare(t, c, areas, .{});
    }
}

test "tensix hyper a part of the list runs alone" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const shape: hyper.Shape = .{ .columns = 3, .low = 2 };
    const c: Case = try .init(arena_state.allocator(), shape, 31);
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    const t = try Tile.init(gpa, im, options(), bank_bytes, 31, .{});
    defer t.deinit();
    try place(t, c);
    const areas: hyper.Areas = try .of(shape, l1_base);
    const ops = hyper.connection(shape, areas, card);
    for (0..ops.len) |i| try t.run(&arguments(ops[i..][0..1], 0), 20_000_000);
    try compare(t, c, areas, .{});
    const h = t.header();
    for (0..hyper.cores) |k| try std.testing.expect(h.times[0][k][1] > h.times[0][k][0]);
}

test "tensix hyper a wait that takes too long stops the core with a code" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const shape: hyper.Shape = .{ .columns = 3, .low = 2 };
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    const t = try Tile.init(gpa, im, options(), bank_bytes, 32, .{ .read = 2_000_000 });
    defer t.deinit();
    t.quiet = true;
    try place(t, try .init(arena_state.allocator(), shape, 32));
    var a = arguments(&hyper.connection(shape, try .of(shape, l1_base), card), 0);
    a.limit = 20_000;
    try std.testing.expectError(error.CheckFailed, t.run(&a, 3_000_000));
    var codes: u32 = 0;
    for (t.header().errors) |e| codes |= e;
    try std.testing.expect(codes != 0);
}

test "tensix hyper a missing wait for a unit is found" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const shape: hyper.Shape = .{ .columns = 3, .low = 2 };
    const c: Case = try .init(arena_state.allocator(), shape, 33);
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    const drops = [_]struct { thread: usize, word: u32 }{
        .{ .thread = 0, .word = @bitCast(encode.Stallwait{ .condition_mask = @backingInt(dst.Unit.unpacker), .block_mask = 0x1ff }) },
        .{ .thread = 2, .word = @bitCast(encode.Stallwait{ .condition_mask = @backingInt(dst.Unit.packer), .block_mask = 0x1ff }) },
    };
    for (drops) |d| {
        const t = try Tile.init(gpa, im, options(), bank_bytes, 33, .{ .unit = 2000 });
        defer t.deinit();
        t.quiet = true;
        t.drop = .{ .thread = d.thread, .word = d.word };
        try place(t, c);
        try std.testing.expectError(error.CheckFailed, t.run(&arguments(&hyper.connection(shape, try .of(shape, l1_base), card), 0), 60_000_000));
    }
}

test "tensix hyper images stay small and have no word that only RV64 has" {
    var im = try hyper.build(gpa, options());
    defer im.deinit(gpa);
    for ([_]@TypeOf(im.unpack){ im.brisc, im.ncrisc, im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < 32 * 1024);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}

test "tensix hyper the full size fits in L1" {
    const shape: hyper.Shape = .{ .columns = 80, .low = 10 };
    const a: hyper.Areas = try .of(shape, l1_base);
    try std.testing.expect(a.end <= 0x18_0000);
    try std.testing.expectEqual(@as(u32, 960), shape.downRows());
    try std.testing.expectEqual(@as(u32, 800), shape.upRows());
    try std.testing.expectError(error.TooLarge, hyper.Areas.of(.{ .columns = 120, .low = 10 }, l1_base));
}
