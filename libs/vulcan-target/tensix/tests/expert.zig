//! Tests of the expert programs. A model of the four cores, the coprocessor threads and the network
//! interface runs the images, see machine.zig.

const std = @import("std");
const expert = @import("../expert.zig");
const encode = @import("../encode.zig");
const config = @import("../config.zig");
const sim = @import("sim.zig");
const elf = @import("elf.zig");
const machine = @import("machine.zig");
const act = @import("act_words.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Machine = machine.Machine;

pub fn options() expert.Options {
    return .{
        .reader = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
        .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
        .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
        .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
        .args = 0x29000,
        .done = 0x2b000,
        .ring = 0x40000,
        .hidden_at = 0x73000,
    };
}

const Size = struct { latent: u32, hidden: u32 };
const full: Size = .{ .latent = 768, .hidden = 4096 };
const small: Size = .{ .latent = 384, .hidden = 512 };
const tiny: Size = .{ .latent = 128, .hidden = 384 };

fn sized(s: Size) expert.Options {
    var o = options();
    o.latent = s.latent;
    o.hidden = s.hidden;
    return o;
}

/// Jobs behind the hidden layer, one expert for each entry of `experts`.
fn jobsFor(o: expert.Options, experts: []const u32, out: []machine.Job) []machine.Job {
    const tiles = o.latent / 32 * expert.tile_bytes;
    var at = std.mem.alignForward(u32, o.hidden_at + o.hidden / 32 * expert.tile_bytes, 0x1000);
    for (experts, 0..) |e, j| {
        out[j] = .{ .x = at, .y = at + tiles, .e = e };
        at += 2 * tiles;
    }
    return out[0..experts.len];
}

const fixed_orders = [_][]const u8{
    &.{ 0, 1, 2, 3 },
    &.{ 3, 2, 1, 0 },
    &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3 },
    &.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0 },
    &.{ 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 3 },
    &.{ 2, 2, 2, 2, 2, 2, 3, 3, 1, 0 },
};

fn runOne(m: *Machine, order: Machine.Order) !void {
    m.begin();
    try m.run(order, 200_000_000);
}

fn runAll(size: Size, experts: []const u32, random: u32) !void {
    const o = sized(size);
    var buf: [expert.max_jobs]machine.Job = undefined;
    try runJobs(o, jobsFor(o, experts, &buf), random);
}

fn runJobs(o: expert.Options, jobs: []const machine.Job, random: u32) !void {
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    for (fixed_orders, 0..) |order, i| {
        const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = i + 1 }, im);
        defer m.deinit();
        try runOne(m, .{ .fixed = order });
    }
    for (0..random) |i| {
        const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = 100 + i, .timing = .{
            .read_delay = @intCast(10 + 40 * i),
            .unit_delay = @intCast(2 + 10 * i),
            .rate = @intCast(1 + i % 3),
        } }, im);
        defer m.deinit();
        try runOne(m, .{ .random = .{ .seed = 1000 + i, .run = @intCast(1 + 3 * i) } });
    }
}

test "tensix expert one job of a small size runs in every order" {
    try runAll(small, &.{0}, 5);
}

test "tensix expert two jobs that share nothing" {
    try runAll(small, &.{ 0, 1 }, 4);
}

test "tensix expert two jobs of one expert" {
    try runAll(small, &.{ 2, 2 }, 2);
}

test "tensix expert sixteen jobs of a tiny size wrap the ring many times" {
    var experts: [16]u32 = undefined;
    for (&experts, 0..) |*e, i| e.* = @intCast(i % 5);
    try runAll(tiny, &experts, 4);
}

test "tensix expert reads each bank through the port that the host chose" {
    const o = sized(small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{ 0, 1 }, &buf);
    for (0..3) |port| {
        const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = 7, .port = @intCast(port) }, im);
        defer m.deinit();
        try runOne(m, .{ .fixed = fixed_orders[0] });
    }
}

test "tensix expert three starts in a row without a reload" {
    const o = sized(small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{ 0, 1 }, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = 7 }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    try runOne(m, .{ .random = .{ .seed = 5, .run = 9 } });
    try runOne(m, .{ .fixed = fixed_orders[2] });
}

test "tensix expert counts rows, chunks, blocks and tiles at the full size" {
    const o = options();
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{3}, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 4000, .timing = .{ .read_delay = 3000, .lines = 3 } }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    try std.testing.expectEqual(@as(u32, 1536), m.stats.rows_checked);
    try std.testing.expectEqual(@as(u32, 1536), m.stats.rows_unpacked);
    // A chunk that two blocks of w2 share is read twice, four times in an expert.
    try std.testing.expectEqual(@as(u32, 516), m.stats.requests);
    try std.testing.expectEqual(@as(u32, 128 + 24), m.stats.tiles_landed);
    try std.testing.expectEqual(@as(u32, 32 + 6), m.threads[1].blocks);
    try std.testing.expect(m.stats.max_open > 1 and m.stats.max_open <= 8);
    try std.testing.expectEqual(@as(u32, 3 * 516), m.read32(o.args + @offsetOf(expert.Header, "produced")));
}

fn find(words: []const u32, needle: []const u32, from: usize) ?usize {
    return std.mem.indexOfPos(u32, words, from, needle);
}

test "tensix expert the vector words equal those of a program that ran on a card" {
    const o = sized(small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{0}, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 3000 }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    const words = m.math_log.items;
    const setup_at = find(words, &act.setup, 0) orelse return error.TestExpectedEqual;
    const wait_at = find(words, &.{act.wait}, setup_at) orelse return error.TestExpectedEqual;
    for (0..4) |c| {
        const at = wait_at + 1 + c * (1 + act.tile.len);
        try std.testing.expectEqual(@as(u32, 0xb201_0000) + 0x40 * @as(u32, @intCast(c)), words[at]);
        try std.testing.expectEqualSlices(u32, &act.tile, words[at + 1 ..][0..act.tile.len]);
    }
    try std.testing.expectEqualSlices(u32, &expert.vectorSetup(), &act.setup);
    try std.testing.expectEqual(act.wait, expert.activation_wait);
}

test "tensix expert a missing wait for the unpackers lets the reader overwrite a row" {
    const o = sized(small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{0}, &buf);
    const wait: u32 = @bitCast(encode.Stallwait{ .condition_mask = 0x6, .block_mask = 2 });
    var caught: u32 = 0;
    for (0..8) |i| {
        const m = try Machine.init(gpa, .{
            .o = o,
            .jobs = jobs,
            .seed = i + 1,
            .quiet = true,
            .drop_word = wait,
            .timing = .{ .read_delay = 0, .unit_delay = 3000, .lines = 64 },
        }, im);
        defer m.deinit();
        m.begin();
        m.run(.{ .fixed = fixed_orders[0] }, 50_000_000) catch {
            caught += 1;
        };
    }
    try std.testing.expect(caught > 0);
}

fn expectSmall(im: expert.Images) !void {
    for ([_]@FieldType(expert.Images, "reader"){ im.reader, im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < 32 * 1024);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}

test "tensix expert images stay small and have no word that only RV64 has" {
    for ([_]Size{ full, small, tiny }) |s| {
        var im = try expert.build(gpa, sized(s));
        defer im.deinit(gpa);
        try expectSmall(im);
    }
}

test "tensix expert refuses sizes and areas that do not fit" {
    var o = sized(.{ .latent = 100, .hidden = 4096 });
    try std.testing.expectError(error.SizeNotDivisible, expert.build(gpa, o));
    o = sized(.{ .latent = 768, .hidden = 4000 });
    try std.testing.expectError(error.SizeNotDivisible, expert.build(gpa, o));
    o = sized(.{ .latent = 0, .hidden = 4096 });
    try std.testing.expectError(error.SizeNotDivisible, expert.build(gpa, o));
    o = sized(.{ .latent = 128, .hidden = 128 });
    try std.testing.expectError(error.ChunksNotWhole, expert.build(gpa, o));
    o = sized(.{ .latent = 768, .hidden = 128 * 257 });
    try std.testing.expectError(error.SizeOutOfRange, expert.build(gpa, o));
    o = options();
    o.ring += 16;
    try std.testing.expectError(error.RingMisaligned, expert.build(gpa, o));
    o = options();
    o.hidden_at = 0x73008;
    try std.testing.expectError(error.AreaMisaligned, expert.build(gpa, o));
    o = options();
    o.hidden_at = o.ring + 0x1000;
    try std.testing.expectError(error.AreasOverlap, expert.build(gpa, o));
    o = options();
    o.done = o.args + 0x80;
    try std.testing.expectError(error.AreasOverlap, expert.build(gpa, o));
    o = options();
    o.math.base = 0x18000;
    try std.testing.expectError(error.AreasOverlap, expert.build(gpa, o));
    o = options();
    o.ring = 0x29000;
    try std.testing.expectError(error.AreasOverlap, expert.build(gpa, o));
}

test "tensix expert the reader keeps eight requests open and no more" {
    const o = sized(small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = jobsFor(o, &.{ 0, 1 }, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .timing = .{ .read_delay = 30000, .lines = 8 } }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    try std.testing.expectEqual(@as(u32, 8), m.stats.max_open);
    // Each expert has 34 chunks: 16 of w1 and 18 of w2, where 2 are read twice.
    try std.testing.expectEqual(@as(u32, 68), m.stats.requests);
}

test "tensix expert writes the ELF files when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var im = try expert.build(gpa, options());
    defer im.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]@TypeOf(im.reader){ im.reader, im.unpack, im.math, im.pack }) |core, image| {
        var name: [32]u8 = undefined;
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "expert.{s}.elf", .{core}), .data = bytes });
    }
}

const Spec = struct { e: u32, first: u32 = 0, count: u32 = 0 };

fn slicedJobs(o: expert.Options, specs: []const Spec, out: []machine.Job) []machine.Job {
    const tiles = o.latent / 32 * expert.tile_bytes;
    var at = std.mem.alignForward(u32, o.hidden_at + o.hidden / 32 * expert.tile_bytes, 0x1000);
    for (specs, 0..) |s, j| {
        out[j] = .{ .x = at, .y = at + tiles, .e = s.e, .first = s.first, .count = s.count };
        at += 2 * tiles;
    }
    return out[0..specs.len];
}

fn runSliced(size: Size, specs: []const Spec, random: u32) !void {
    const o = sized(size);
    var buf: [expert.max_jobs]machine.Job = undefined;
    try runJobs(o, slicedJobs(o, specs, &buf), random);
}

/// One run of a list of jobs in the first order and one in a random order.
fn runTwice(size: Size, specs: []const Spec) !void {
    const o = sized(size);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = slicedJobs(o, specs, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = 3 }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    try runOne(m, .{ .random = .{ .seed = 11, .run = 7 } });
}

const mid: Size = .{ .latent = 384, .hidden = 256 };

test "tensix expert every slice alone and every run of slices of a small size" {
    try runSliced(small, &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 1, .first = 1, .count = 1 },
        .{ .e = 2, .first = 2, .count = 1 },
        .{ .e = 3, .first = 3, .count = 1 },
        .{ .e = 0, .first = 0, .count = 2 },
        .{ .e = 1, .first = 1, .count = 2 },
        .{ .e = 2, .first = 2, .count = 2 },
        .{ .e = 3, .first = 0, .count = 3 },
        .{ .e = 0, .first = 1, .count = 3 },
        .{ .e = 1, .first = 0, .count = 4 },
    }, 3);
}

test "tensix expert slices of sizes with two slices and with one" {
    try runSliced(mid, &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 0, .first = 1, .count = 1 },
        .{ .e = 1, .first = 0, .count = 2 },
        .{ .e = 2 },
    }, 3);
    try runSliced(tiny, &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 1 },
    }, 3);
}

test "tensix expert a count of zero runs like all slices" {
    for ([_]Size{ small, mid, tiny }) |size| {
        const o = sized(size);
        var im = try expert.build(gpa, o);
        defer im.deinit(gpa);
        const g = try expert.geometry(o);
        var logs: [2][]u32 = undefined;
        var done: usize = 0;
        defer for (logs[0..done]) |l| gpa.free(l);
        for (&logs, [_]u32{ 0, g.slices }) |*log, count| {
            var buf: [1]machine.Job = undefined;
            const jobs = slicedJobs(o, &.{.{ .e = 1, .first = 0, .count = count }}, &buf);
            const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .seed = 5, .math_words = 100_000 }, im);
            defer m.deinit();
            try runOne(m, .{ .fixed = fixed_orders[0] });
            log.* = try gpa.dupe(u32, m.math_log.items);
            done += 1;
        }
        try std.testing.expect(logs[0].len > 1000);
        try std.testing.expectEqualSlices(u32, logs[0], logs[1]);
    }
}

test "tensix expert mixed counts in one round at the full size" {
    try runTwice(full, &.{
        .{ .e = 0 },
        .{ .e = 1, .first = 5, .count = 1 },
        .{ .e = 2, .first = 2, .count = 2 },
        .{ .e = 3, .first = 4, .count = 4 },
        .{ .e = 0, .first = 0, .count = 8 },
        .{ .e = 1, .first = 3, .count = 3 },
        .{ .e = 2, .first = 7, .count = 1 },
    });
}

test "tensix expert a part has its own hidden tiles and sends its own y tiles" {
    const o = options();
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [expert.max_jobs]machine.Job = undefined;
    const jobs = slicedJobs(o, &.{ .{ .e = 0, .first = 6, .count = 2 }, .{ .e = 1 } }, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 4000, .timing = .{ .read_delay = 3000, .lines = 3 } }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    // The part has 2 slices of 16 rows in each block of w2 and 8 blocks of w1.
    try std.testing.expectEqual(@as(u32, 8 * 24 + 6 * 32 + 1536), m.stats.rows_checked);
    try std.testing.expectEqual(@as(u32, 32 + 24 + 128 + 24), m.stats.tiles_landed);
    try std.testing.expectEqual(@as(u32, 8 + 6 + 32 + 6), m.threads[1].blocks);
}

fn emptyImages() expert.Images {
    const empty: @FieldType(expert.Images, "reader") = .{ .entry = 0, .segments = &.{} };
    return .{ .reader = empty, .unpack = empty, .math = empty, .pack = empty };
}

test "tensix expert a job with all slices multiplies the rows in the order of the expert" {
    for ([_]Size{ full, small, mid, tiny }) |size| {
        const o = sized(size);
        var buf: [1]machine.Job = undefined;
        const m = try Machine.init(gpa, .{ .o = o, .jobs = slicedJobs(o, &.{.{ .e = 0 }}, &buf) }, emptyImages());
        defer m.deinit();
        const rows = m.plans[0].rows;
        try std.testing.expectEqual(m.g.chunks * expert.chunk_rows, rows);
        for (0..rows) |n| try std.testing.expectEqual(@as(u32, @intCast(n)), m.rowAt(0, @intCast(n)).layout);
    }
}

test "tensix expert the parts of an expert multiply each row once and read only their own chunks" {
    for ([_]Size{ full, small, mid, tiny }) |size| {
        const o = sized(size);
        const g = try expert.geometry(o);
        var parts: u32 = 1;
        while (parts <= g.slices) : (parts *= 2) {
            const count = g.slices / parts;
            var specs: [expert.max_slices]Spec = undefined;
            for (specs[0..parts], 0..) |*s, p| s.* = .{ .e = 0, .first = @intCast(p * count), .count = count };
            var buf: [expert.max_slices]machine.Job = undefined;
            const m = try Machine.init(gpa, .{ .o = o, .jobs = slicedJobs(o, specs[0..parts], &buf) }, emptyImages());
            defer m.deinit();
            const seen = try gpa.alloc(u8, g.chunks * expert.chunk_rows);
            defer gpa.free(seen);
            @memset(seen, 0);
            for (m.plans, 0..) |p, j| {
                for (0..p.rows) |n| seen[m.rowAt(j, @intCast(n)).layout] += 1;
                // Each chunk that the job asks for holds a row that it multiplies.
                var held: u32 = 0;
                for (0..p.chunks) |k| {
                    const c = m.chunkOf(j, @intCast(k));
                    var any = false;
                    for (0..p.rows) |n| {
                        const row = m.rowAt(j, @intCast(n)).layout;
                        if (row / expert.chunk_rows == c) any = true;
                    }
                    try std.testing.expect(any);
                    held += 1;
                }
                try std.testing.expectEqual(p.chunks, held);
            }
            for (seen) |n| try std.testing.expectEqual(@as(u8, 1), n);
        }
    }
}

test "tensix expert slices of the full size read at most one chunk more than their share for each block of w2" {
    const o = options();
    const g = try expert.geometry(o);
    var counts: [4]u32 = undefined;
    for ([_]u32{ 1, 2, 4, 8 }, &counts) |count, *out| {
        var worst: u32 = 0;
        var first: u32 = 0;
        while (first < g.slices) : (first += count) {
            var buf: [1]machine.Job = undefined;
            const m = try Machine.init(gpa, .{ .o = o, .jobs = slicedJobs(o, &.{.{ .e = 0, .first = first, .count = count }}, &buf) }, emptyImages());
            defer m.deinit();
            worst = @max(worst, m.plans[0].chunks);
        }
        out.* = worst;
        // 64 chunks for each slice, and w2 has 6 blocks.
        try std.testing.expect(worst <= 64 * count + g.blocks2);
    }
    try std.testing.expectEqualSlices(u32, &.{ 68, 132, 260, 516 }, &counts);
}

test "tensix expert the slices of each size" {
    const sizes = [_]Size{ full, small, mid, tiny, .{ .latent = 768, .hidden = 1024 }, .{ .latent = 384, .hidden = 128 * 6 } };
    const want = [_]u32{ 8, 4, 2, 1, 8, 2 };
    for (sizes, want) |s, slices| {
        const g = try expert.geometry(sized(s));
        try std.testing.expectEqual(slices, g.slices);
        try std.testing.expectEqual(g.blocks1, g.slices * g.slice_blocks);
        try std.testing.expectEqual(g.k2, g.slices * g.slice_rows);
        try std.testing.expectEqual(g.slices * g.slice_chunks, g.w1_chunks);
    }
}

// The gated expert: BFP4 weights and silu(gate) * up between the matrices.

fn gatedSized(s: Size) expert.Options {
    var o = sized(s);
    o.weights = .bfp4;
    o.act = .silu_product;
    return o;
}

const gated_full: Size = .{ .latent = 2560, .hidden = 640 };
const gated_small: Size = .{ .latent = 640, .hidden = 256 };
const gated_tiny: Size = .{ .latent = 640, .hidden = 128 };
const gated_mid: Size = .{ .latent = 1280, .hidden = 384 };

fn runGated(o: expert.Options, specs: []const Spec, random: u32) !void {
    var buf: [expert.max_jobs]machine.Job = undefined;
    try runJobs(o, slicedJobs(o, specs, &buf), random);
}

test "tensix gated the geometry of the full size" {
    const g = try expert.geometry(gatedSized(gated_full));
    try std.testing.expectEqual(@as(u32, 80), g.k1);
    try std.testing.expectEqual(@as(u32, 20), g.k2);
    try std.testing.expectEqual(@as(u32, 10), g.blocks1);
    try std.testing.expectEqual(@as(u32, 20), g.blocks2);
    try std.testing.expectEqual(@as(u32, 10), g.slices);
    try std.testing.expectEqual(@as(u32, 1), g.slice_blocks);
    try std.testing.expectEqual(@as(u32, 40), g.slice_chunks);
    try std.testing.expectEqual(@as(u32, 2), g.slice_rows);
    try std.testing.expectEqual(@as(u32, 400), g.w1_chunks);
    try std.testing.expectEqual(@as(u32, 600), g.chunks);
    try std.testing.expectEqual(@as(u32, 2304), g.row_bytes);
    try std.testing.expectEqual(@as(u32, 2), g.chunk_rows);
    try std.testing.expectEqual(@as(u32, 4608), g.chunk_bytes);
    try std.testing.expectEqual(@as(u32, 73728), g.ring_bytes);
    try std.testing.expectEqual(@as(u32, 2), g.block_tiles);
    // A chunk has whole rows and a start that is a multiple of 64.
    try std.testing.expectEqual(@as(u32, 0), g.chunk_bytes % 64);
    // Five chunks of a block of w1 for each bank.
    try std.testing.expectEqual(@as(u32, 5), g.slice_chunks / expert.banks);
}

test "tensix gated the geometry of the Nemo options does not change" {
    const g = try expert.geometry(options());
    try std.testing.expectEqual(@as(u32, 3), g.chunk_rows);
    try std.testing.expectEqual(@as(u32, expert.chunk_bytes), g.chunk_bytes);
    try std.testing.expectEqual(@as(u32, expert.ring_bytes), g.ring_bytes);
    try std.testing.expectEqual(@as(u32, 4), g.block_tiles);
}

test "tensix gated one job of a small size runs in every order" {
    try runGated(gatedSized(gated_small), &.{.{ .e = 0 }}, 5);
}

test "tensix gated two jobs of two experts and two of one expert" {
    try runGated(gatedSized(gated_small), &.{ .{ .e = 0 }, .{ .e = 1 } }, 4);
    try runGated(gatedSized(gated_small), &.{ .{ .e = 2 }, .{ .e = 2 } }, 2);
}

test "tensix gated twelve jobs of a tiny size wrap the ring many times" {
    var specs: [12]Spec = undefined;
    for (&specs, 0..) |*s, i| s.* = .{ .e = @intCast(i % 5) };
    try runGated(gatedSized(gated_tiny), &specs, 4);
}

test "tensix gated every slice alone and every run of slices" {
    try runGated(gatedSized(gated_small), &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 1, .first = 1, .count = 1 },
        .{ .e = 2, .first = 2, .count = 1 },
        .{ .e = 3, .first = 3, .count = 1 },
        .{ .e = 0, .first = 0, .count = 2 },
        .{ .e = 1, .first = 1, .count = 2 },
        .{ .e = 2, .first = 2, .count = 2 },
        .{ .e = 3, .first = 0, .count = 3 },
        .{ .e = 0, .first = 1, .count = 3 },
        .{ .e = 1, .first = 0, .count = 4 },
    }, 3);
    try runGated(gatedSized(gated_mid), &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 1, .first = 5, .count = 1 },
        .{ .e = 2, .first = 1, .count = 2 },
        .{ .e = 3, .first = 3, .count = 3 },
        .{ .e = 0, .first = 0, .count = 6 },
    }, 3);
    try runGated(gatedSized(gated_tiny), &.{
        .{ .e = 0, .first = 0, .count = 1 },
        .{ .e = 1, .first = 1, .count = 1 },
        .{ .e = 2 },
    }, 3);
}

test "tensix gated the parts of an expert multiply each row once" {
    for ([_]Size{ gated_full, gated_small, gated_mid, gated_tiny }) |size| {
        const o = gatedSized(size);
        const g = try expert.geometry(o);
        var count: u32 = 1;
        while (count <= g.slices) : (count += 1) {
            if (g.slices % count != 0) continue;
            var specs: [16]Spec = undefined;
            const parts = g.slices / count;
            for (specs[0..parts], 0..) |*s, p| s.* = .{ .e = 0, .first = @intCast(p * count), .count = count };
            var buf: [16]machine.Job = undefined;
            const m = try Machine.init(gpa, .{ .o = o, .jobs = slicedJobs(o, specs[0..parts], &buf) }, emptyImages());
            defer m.deinit();
            const seen = try gpa.alloc(u8, g.chunks * g.chunk_rows);
            defer gpa.free(seen);
            @memset(seen, 0);
            for (m.plans, 0..) |p, j| {
                for (0..p.rows) |n| seen[m.rowAt(j, @intCast(n)).layout] += 1;
                for (0..p.chunks) |k| {
                    const c = m.chunkOf(j, @intCast(k));
                    var any = false;
                    for (0..p.rows) |n| {
                        if (m.rowAt(j, @intCast(n)).layout / g.chunk_rows == c) any = true;
                    }
                    try std.testing.expect(any);
                }
            }
            for (seen) |n| try std.testing.expectEqual(@as(u8, 1), n);
        }
    }
}

test "tensix gated counts rows, chunks, blocks and tiles at the full size" {
    const o = gatedSized(gated_full);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [1]machine.Job = undefined;
    const jobs = slicedJobs(o, &.{.{ .e = 3 }}, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 4000, .timing = .{ .read_delay = 3000, .lines = 3 } }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    try std.testing.expectEqual(@as(u32, 1200), m.stats.rows_checked);
    try std.testing.expectEqual(@as(u32, 1200), m.stats.rows_unpacked);
    // The blocks of w2 have 20 rows, which are 10 whole chunks, so no chunk is read twice.
    try std.testing.expectEqual(@as(u32, 600), m.stats.requests);
    try std.testing.expectEqual(@as(u32, 20 + 80), m.stats.tiles_landed);
    try std.testing.expectEqual(@as(u32, 10 + 20), m.threads[1].blocks);
    try std.testing.expect(m.stats.max_open > 1 and m.stats.max_open <= 8);
    try std.testing.expectEqual(@as(u32, 2 * 600), m.read32(o.args + @offsetOf(expert.Header, "produced")));
}

test "tensix gated a part has its own hidden tiles and sends its own y tiles" {
    const o = gatedSized(gated_full);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [1]machine.Job = undefined;
    const jobs = slicedJobs(o, &.{.{ .e = 0, .first = 6, .count = 2 }}, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 4000, .timing = .{ .read_delay = 3000, .lines = 3 } }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    // 2 blocks of w1 with 80 rows, and 4 hidden tiles in each of the 20 blocks of w2.
    try std.testing.expectEqual(@as(u32, 2 * 80 + 20 * 4), m.stats.rows_checked);
    try std.testing.expectEqual(@as(u32, 4 + 80), m.stats.tiles_landed);
    try std.testing.expectEqual(@as(u32, 2 + 20), m.threads[1].blocks);
}

test "tensix gated the vector words are the setup and silu for each pair of tiles" {
    const o = gatedSized(gated_small);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [1]machine.Job = undefined;
    const jobs = slicedJobs(o, &.{.{ .e = 0, .first = 0, .count = 1 }}, &buf);
    const m = try Machine.init(gpa, .{ .o = o, .jobs = jobs, .math_words = 100_000 }, im);
    defer m.deinit();
    try runOne(m, .{ .fixed = fixed_orders[0] });
    const words = m.math_log.items;
    const setup = expert.siluSetup();
    const setup_at = find(words, &setup, 0) orelse return error.TestExpectedEqual;
    const wait_at = find(words, &.{expert.activation_wait}, setup_at) orelse return error.TestExpectedEqual;
    var at = wait_at + 1;
    for (0..2) |c| {
        try std.testing.expectEqual(@as(u32, 0xb201_0000) + 0x40 * @as(u32, @intCast(c)), words[at]);
        at += 1;
        for (0..32) |g| {
            const group = expert.siluWords(@intCast(2 * g), o.sums == .fp32);
            try std.testing.expectEqualSlices(u32, &group, words[at..][0..group.len]);
            at += group.len;
        }
    }
    // The next word is not a vector word: the end of the block follows.
    try std.testing.expect(encode.Instruction.decode(words[at]) != null);
    try std.testing.expectEqual(@as(usize, 2 * (1 + 32 * 30)), at - wait_at - 1);
}

test "tensix gated images stay small and have no word that only RV64 has" {
    for ([_]Size{ gated_full, gated_small, gated_tiny }) |s| {
        var im = try expert.build(gpa, gatedSized(s));
        defer im.deinit(gpa);
        try expectSmall(im);
    }
}

test "tensix gated refuses areas that overlap" {
    // Rows of the gated form come in fours, so the chunks of 2 rows are always whole.
    var o = gatedSized(gated_full);
    o.ring = 0x2a000;
    try std.testing.expectError(error.AreasOverlap, expert.build(gpa, o));
}

test "tensix gated the images of the options that are not set equal those with the defaults" {
    var plain = try expert.build(gpa, options());
    defer plain.deinit(gpa);
    var o = options();
    o.weights = .bfp8;
    o.act = .relu_squared;
    var same = try expert.build(gpa, o);
    defer same.deinit(gpa);
    for ([_][2]@TypeOf(plain.reader){ .{ plain.reader, same.reader }, .{ plain.unpack, same.unpack }, .{ plain.math, same.math }, .{ plain.pack, same.pack } }) |pair| {
        try std.testing.expectEqualSlices(u8, pair[0].segments[0].bytes, pair[1].segments[0].bytes);
    }
}

fn writeGatedElf(dir: std.Io.Dir, prefix: []const u8, im: expert.Images) !void {
    const io = std.testing.io;
    for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]@TypeOf(im.reader){ im.reader, im.unpack, im.math, im.pack }) |core, image| {
        var name: [48]u8 = undefined;
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}.{s}.elf", .{ prefix, core }), .data = bytes });
    }
}

test "tensix gated writes the ELF files and the layout when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    const o = gatedSized(gated_full);
    const g = try expert.geometry(o);
    var im = try expert.build(gpa, o);
    defer im.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    try writeGatedElf(dir, "gated", im);
    // The jobs have their x and y tiles one after the other behind the hidden tiles.
    const count = if (std.testing.environ.getPosix("VULCAN_TENSIX_JOBS")) |text| try std.fmt.parseInt(u32, text, 10) else 1;
    const tiles = o.latent / 32 * expert.tile_bytes;
    var at = std.mem.alignForward(u32, o.hidden_at + o.hidden / 32 * expert.tile_bytes, 0x1000);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.print(gpa, "args {x}\ndone {x}\nring {x} bytes {d}\nhidden_at {x}\n", .{ o.args, o.done, o.ring, g.ring_bytes, o.hidden_at });
    try text.print(gpa, "reader {x} {x}\nunpack {x} {x}\nmath {x} {x}\npack {x} {x}\n", .{ o.reader.base, o.reader.limit, o.unpack.base, o.unpack.limit, o.math.base, o.math.limit, o.pack.base, o.pack.limit });
    try text.print(gpa, "chunk_bytes {d}\nchunks_per_expert {d}\nbytes_per_bank_per_expert {d}\nslices {d}\n", .{ g.chunk_bytes, g.chunks, (g.chunks + expert.banks - 1) / expert.banks * g.chunk_bytes, g.slices });
    for (0..count) |j| {
        try text.print(gpa, "job {d} x {x} y {x}\n", .{ j, at, at + tiles });
        at += 2 * tiles;
        if (at > sim.l1_size) return error.JobsDoNotFit;
    }
    try dir.writeFile(io, .{ .sub_path = "gated.layout.txt", .data = text.items });
}

test "tensix gated the unpacker is set for the format of the weights" {
    inline for (.{ .{ .bfp4, 0x17, 36 }, .{ .bfp8, 0x16, 68 } }) |c| {
        var o = options();
        o.latent = small.latent;
        o.hidden = small.hidden;
        o.weights = c[0];
        if (c[0] == .bfp4) {
            o.latent = gated_small.latent;
            o.hidden = gated_small.hidden;
        }
        var im = try expert.build(gpa, o);
        defer im.deinit(gpa);
        var buf: [1]machine.Job = undefined;
        const m = try Machine.init(gpa, .{ .o = o, .jobs = slicedJobs(o, &.{.{ .e = 0 }}, &buf) }, im);
        defer m.deinit();
        try runOne(m, .{ .fixed = fixed_orders[0] });
        try std.testing.expectEqual(@as(u32, c[1]), m.cfg[config.thcon_sec0_reg0_tile_descriptor]);
        try std.testing.expectEqual(@as(u32, c[2]), m.threads[0].gpr[config.gpr_tile_size_a] & 0xffff);
        try std.testing.expectEqual(@as(u32, 128), m.threads[0].gpr[config.gpr_tile_size_b] & 0xffff);
    }
}
