//! Tests of the list programs and of the delta net core. The model of tile.zig runs the images, and
//! the results go against the rule of the net in f64, one row at a time.

const std = @import("std");
const delta = @import("../delta.zig");
const plan = @import("../delta_plan.zig");
const data = @import("../delta_data.zig");
const encode = @import("../encode.zig");
const dst = @import("../dst.zig");
const delta_sim = @import("delta_sim.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");
const matrix_unit = @import("matrix_unit.zig");

const gpa = std.testing.allocator;
const Text = data.Text;
const Bench = delta_sim.Bench;
const options = delta_sim.options;

test {
    _ = matrix_unit;
}

const plan_base = 0x2c000;
const plan_limit = 0x58000;
const scratch = 0x60000;
const made_at = 0x80000;
const inputs_at = 0xa0000;
const state_at = 0xf0000;

const slots = 4;

fn stateOf(b: *Bench) *[plan.parts * plan.wide]u8 {
    return b.t.l1[state_at..][0 .. plan.parts * plan.wide];
}

fn slotAt(i: usize) u32 {
    return @intCast(inputs_at + i * plan.Chunk.bytes);
}

fn putChunk(b: *Bench, t: *const Text, first: usize, i: usize, count: u32) plan.Chunk {
    t.chunk(first, count, b.t.l1[slotAt(i)..][0..plan.Chunk.input_bytes]);
    return .at(slotAt(i), count);
}

const Errors = struct { out: f64, state: f64, largest: f64 };

/// Runs the first `rows` rows of a text in lists of up to `slots` chunks with one state, and compares all rows. The chunks
/// have the rows of `counts` in turn.
fn runText(t: *const Text, rows: usize, timing: delta_sim.Timing, seed: u64, counts: []const u32, report: ?[]Errors) !Errors {
    var b: Bench = undefined;
    try b.init(gpa, timing, seed);
    defer b.deinit();
    @memset(stateOf(&b), 0);
    var exact: data.Exact = .{};
    var last: Errors = .{ .out = 0, .state = 0, .largest = 0 };
    var first: usize = 0;
    var turn: usize = 0;
    var chunk_index: usize = 0;
    while (first < rows) : (turn += 1) {
        var list: plan.Builder = try .init(gpa, t.head, plan_base, plan_limit, scratch);
        defer list.deinit();
        const made: plan.Made = .{ .base = made_at };
        var chunks: [slots]plan.Chunk = undefined;
        var n: usize = 0;
        var at = first;
        while (n < slots and at < rows) : (n += 1) {
            chunks[n] = putChunk(&b, t, at, n, @intCast(@min(counts[chunk_index % counts.len], rows - at)));
            chunk_index += 1;
            try list.stageOne(chunks[n], made);
            try list.stageTwo(chunks[n], made, state_at);
            at += chunks[n].count;
        }
        const from = try list.finish();
        b.put(plan_base, list.data.items);
        try std.testing.expectEqual(@as(u32, 1), try b.run(from, 1 << 30, 1 << 30));

        var d: data.Difference = .{};
        for (chunks[0..n]) |chunk| {
            const out = b.t.l1[chunk.out..][0..plan.wide];
            for (0..chunk.count) |r| for (exact.step(t, first + r), 0..) |want, c| d.add(want, data.get(out, r, c));
            first += chunk.count;
        }
        last.out = d.relative();
        last.state = exact.compare(stateOf(&b)).relative();
        last.largest = @max(last.largest, last.out);
        if (report) |r| if (turn < r.len) {
            r[turn] = last;
        };
    }
    return last;
}

fn expectText(rows: usize, seed: u64, kind: data.Kind, timing: delta_sim.Timing, counts: []const u32, limit: f64) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const t: Text = try .init(arena.allocator(), rows, seed, kind);
    const e = try runText(&t, rows, timing, seed, counts, null);
    if (e.largest <= limit and e.state <= limit) return;
    std.debug.print("rows {d}, seed {d}: out {e:.2} state {e:.2}\n", .{ rows, seed, e.largest, e.state });
    return error.TestUnexpectedResult;
}

test "tensix delta core of 256 rows matches the rule of the net row by row" {
    try expectText(256, 1, .{}, .{}, &.{32}, 0.004);
}

test "tensix delta core stays right when all keys are nearly the same and each row writes in full" {
    // Only a twelfth of a key is its own, so the errors of the cut to 11 bits count twelve times.
    try expectText(128, 2, .{ .same = 12, .write = 7, .bias = -9 }, .{}, &.{32}, 0.01);
}

test "tensix delta core takes decays from nothing to all" {
    try expectText(96, 3, .{ .spread = 9 }, .{}, &.{32}, 0.004);
}

test "tensix delta core a short chunk changes nothing after its rows and the text can go on" {
    try expectText(120, 4, .{}, .{}, &.{ 32, 5, 1, 31, 16, 17 }, 0.004);
}

test "tensix delta core slow and fast units" {
    const timings = [_]delta_sim.Timing{
        .{ .unit = 0, .word = 0 },
        .{ .unit = 900 },
        .{ .unit = 30, .word = 30, .rate = 1 },
    };
    for (timings, 0..) |timing, i| try expectText(40, 5 + i, .{}, timing, &.{32}, 0.005);
}

/// One chunk of stage one and stage two, ready to run. Gives the address of the list.
fn oneChunk(b: *Bench, arena: std.mem.Allocator) !u32 {
    const t: Text = try .init(arena, 32, 9, .{});
    @memset(stateOf(b), 0);
    var list: plan.Builder = try .init(gpa, t.head, plan_base, plan_limit, scratch);
    defer list.deinit();
    const chunk = putChunk(b, &t, 0, 0, 32);
    try list.stageOne(chunk, .{ .base = made_at });
    try list.mark(0);
    try list.stageTwo(chunk, .{ .base = made_at }, state_at);
    try list.mark(1);
    const from = try list.finish();
    b.put(plan_base, list.data.items);
    return from;
}

test "tensix delta marks give the clock after each stage" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var b: Bench = undefined;
    try b.init(gpa, .{}, 6);
    defer b.deinit();
    try std.testing.expectEqual(@as(u32, 1), try b.run(try oneChunk(&b, arena.allocator()), 1 << 30, 1 << 30));
    const a = std.mem.bytesToValue(delta.Args, b.t.l1[options.args..][0..@sizeOf(delta.Args)]);
    try std.testing.expect(a.start < a.times[0] and a.times[0] < a.times[1] and a.times[1] < b.t.ticks);
    try std.testing.expectEqual(@as(u32, 0), a.times[2]);
    try std.testing.expectEqual(@as(u32, 31 + 16), b.t.products);
}

test "tensix delta a turn that never comes ends in a code of BRISC" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    for ([_]struct { usize, dst.Turn }{ .{ 0, .loaded }, .{ 1, .full }, .{ 2, .free } }) |lost| {
        var b: Bench = undefined;
        try b.init(gpa, .{}, 7);
        defer b.deinit();
        b.t.drop = .{ .thread = lost[0], .word = @bitCast(encode.Sempost{ .semaphore_mask = @as(u8, 1) << @backingInt(lost[1]) }) };
        const code = try b.run(try oneChunk(&b, arena.allocator()), 30_000, 1 << 24);
        try std.testing.expect(code >= @backingInt(delta.Code.trisc0) and code <= @backingInt(delta.Code.trisc2));
    }
}

test "tensix delta a missing wait for a unit is found" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const drops = [_]struct { thread: usize, word: u32 }{
        .{ .thread = 0, .word = @bitCast(encode.Stallwait{ .condition_mask = @backingInt(dst.Unit.unpacker), .block_mask = 0x1ff }) },
        .{ .thread = 2, .word = @bitCast(encode.Stallwait{ .condition_mask = @backingInt(dst.Unit.packer), .block_mask = 0x1ff }) },
    };
    for (drops) |d| {
        var b: Bench = undefined;
        try b.init(gpa, .{ .unit = 2000 }, 8);
        defer b.deinit();
        b.t.quiet = true;
        b.t.drop = .{ .thread = d.thread, .word = d.word };
        try std.testing.expectError(error.CheckFailed, b.run(try oneChunk(&b, arena.allocator()), 1 << 30, 1 << 30));
    }
}

test "tensix delta images fit in the room beside the service and have no word that only RV64 has" {
    var im = try delta.build(gpa, options);
    defer im.deinit(gpa);
    // The free bytes of the images of reading.zig.
    for ([_]@TypeOf(im.unpack){ im.unpack, im.math, im.pack, im.brisc }, [_]usize{ 7_700, 10_840, 16_604, 22_376 }) |image, room| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < room);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}

test "tensix delta a list that does not fit is an error" {
    const head: plan.Head = .{ .column = 0, .bias = 0, .rate = 1 };
    try std.testing.expectError(error.TooLarge, plan.Builder.init(gpa, head, plan_base, plan_base + 0x4000, scratch));
}
