//! Tests of the programs that add slices. The model of tile.zig runs the three images on whole
//! numbers. The slices have all 24 bits in use and their sum is small, so a lost bit shows.

const std = @import("std");
const hyper = @import("../hyper.zig");
const sums = @import("../sums.zig");
const dst = @import("../dst.zig");
const emit = @import("../emit.zig");
const encode = @import("../encode.zig");
const shared = @import("../shared.zig");
const tile = @import("tile.zig");
const cores = @import("hyper.zig").options;
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Emit = emit.Emit;
const in_at = 0x4_0000;
const out_at = 0x3_0000;

/// Starts all rounds, each one when the sum of the round before is in L1.
fn starter(e: *Emit, _: void) !void {
    const l = try hyper.Loop.begin(e, try e.load(e.arg(), @offsetOf(sums.Args, "count")));
    try e.save(e.arg(), @offsetOf(sums.Args, "produced"), try e.add(l.i, 1));
    try hyper.waitAbove(e, "ready", l.i, .ncrisc, .output);
    try l.end(e);
    try e.ret(1);
}

fn ender(e: *Emit, _: void) !void {
    const l = try hyper.Loop.begin(e, try e.load(e.arg(), @offsetOf(sums.Args, "count")));
    try hyper.waitAbove(e, "ready", l.i, .brisc, .output);
    try hyper.waitAbove(e, "consumed", l.i, .brisc, .input);
    try l.end(e);
    try e.ret(1);
}

fn images() !hyper.Images {
    const o = cores();
    const made = try sums.build(gpa, .{ .unpack = o.unpack, .math = o.math, .pack = o.pack, .args = o.args });
    return .{
        .ncrisc = try shared.image(gpa, void, {}, starter, o.ncrisc, o.args, null),
        .brisc = try shared.image(gpa, void, {}, ender, o.brisc, o.args, o.done),
        .unpack = made.unpack,
        .math = made.math,
        .pack = made.pack,
    };
}

/// Fills the slices and gives the sum of each value.
fn fill(t: *tile.Tile, slices: u32, want: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const bytes = want.len * 4;
    for (want, 0..) |*w, i| {
        const target = r.intRangeAtMost(i32, -255, 255);
        w.* = @floatFromInt(target);
        var left = target;
        for (0..slices) |s| {
            const v = if (s + 1 == slices) left else r.intRangeAtMost(i32, -65535, 65535);
            left -= v;
            const x: f32 = @floatFromInt(v);
            std.mem.writeInt(u32, t.l1[in_at + s * bytes + 4 * i ..][0..4], @bitCast(x), .little);
        }
    }
}

fn arguments(rounds: u32, op: hyper.Op) sums.Args {
    var a: sums.Args = .{ .count = rounds, .limit = 1 << 30 };
    a.ops[0] = op;
    return a;
}

fn runCase(im: hyper.Images, slices: u32, strips: u32, wide: bool, rounds: u32, timing: tile.Timing) !*tile.Tile {
    const t = try tile.Tile.init(gpa, im, cores(), 64, slices * 31 + strips, timing);
    errdefer t.deinit();
    var want: [16 * 64]f32 = undefined;
    const w = want[0 .. 64 * strips];
    fill(t, slices, w, slices + 1000 * strips);
    try t.run(&arguments(rounds, sums.job(slices, strips, in_at, out_at, wide)), 60_000_000);
    for (w, 0..) |v, i| {
        const got: f32 = if (wide)
            @bitCast(std.mem.readInt(u32, t.l1[out_at + 4 * i ..][0..4], .little))
        else
            @bitCast(@as(u32, std.mem.readInt(u16, t.l1[out_at + 2 * i ..][0..2], .little)) << 16);
        try std.testing.expectEqual(v, got);
    }
    return t;
}

test "tensix sums of slices are exact for all shapes" {
    var im = try images();
    defer im.deinit(gpa);
    const shapes = [_][2]u32{ .{ 80, 3 }, .{ 80, 4 }, .{ 80, 9 }, .{ 80, 10 }, .{ 80, 1 }, .{ 80, 2 }, .{ 80, 16 }, .{ 40, 4 }, .{ 1, 1 }, .{ 2, 16 }, .{ 7, 16 }, .{ 8, 16 }, .{ 37, 3 }, .{ 38, 3 }, .{ 113, 1 } };
    for (shapes) |s| for ([_]bool{ false, true }) |wide| (try runCase(im, s[0], s[1], wide, 1, .{})).deinit();
}

test "tensix sums of many rounds with slow and fast units" {
    var im = try images();
    defer im.deinit(gpa);
    const timings = [_]tile.Timing{ .{ .unit = 0, .word = 0 }, .{ .unit = 900 }, .{ .unit = 5, .word = 30, .rate = 1 } };
    for (timings) |timing| {
        const t = try runCase(im, 80, 3, false, 4, timing);
        defer t.deinit();
        try std.testing.expectEqual(@as(u32, 4), t.header().consumed);
    }
}

test "tensix sums round to the nearest BF16 value" {
    var im = try images();
    defer im.deinit(gpa);
    const t = try tile.Tile.init(gpa, im, cores(), 64, 5, .{});
    defer t.deinit();
    for (0..128) |i| {
        const v: f32 = @as(f32, @floatFromInt(i / 64)) * 256 + @as(f32, @floatFromInt(i % 64)) / 8;
        std.mem.writeInt(u32, t.l1[in_at + 4 * i ..][0..4], @bitCast(v), .little);
    }
    try t.run(&arguments(1, sums.job(2, 1, in_at, out_at, false)), 10_000_000);
    for (0..64) |i| {
        const got: f32 = @bitCast(@as(u32, std.mem.readInt(u16, t.l1[out_at + 2 * i ..][0..2], .little)) << 16);
        const sum = 256 + @as(f32, @floatFromInt(i)) / 4;
        try std.testing.expect(@abs(got - sum) <= 1);
    }
}

test "tensix sums a missing wait for a unit is found" {
    var im = try images();
    defer im.deinit(gpa);
    // The packer needs no such test here: a round starts only when the sum before it is in L1.
    const t = try tile.Tile.init(gpa, im, cores(), 64, 9, .{ .unit = 2000 });
    defer t.deinit();
    t.quiet = true;
    t.drop = .{ .thread = 0, .word = @bitCast(encode.Stallwait{ .condition_mask = @backingInt(dst.Unit.unpacker), .block_mask = 0x1ff }) };
    var want: [192]f32 = undefined;
    fill(t, 80, &want, 1);
    try std.testing.expectError(error.CheckFailed, t.run(&arguments(3, sums.job(80, 3, in_at, out_at, false)), 20_000_000));
}

test "tensix sums images are small and have no word that only RV64 has" {
    var im = try images();
    defer im.deinit(gpa);
    for ([_]@TypeOf(im.unpack){ im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < 8 * 1024);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}
