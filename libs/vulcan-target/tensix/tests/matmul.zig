//! Tests of the matrix multiply programs. An interpreter runs each image and logs the accesses to
//! the register windows. The logs are compared with the recordings of the reference library.

const std = @import("std");
const matmul = @import("../matmul.zig");
const encode = @import("../encode.zig");
const config = @import("../config.zig");
const sim_mod = @import("sim.zig");
const elf = @import("elf.zig");
const recordings = @import("recordings.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");
const expert = @import("../expert.zig");
const expert_tests = @import("expert.zig");

const gpa = std.testing.allocator;
const Access = recordings.Access;
const Sim = sim_mod.Sim;

const args_at: u32 = 0x29000;
const done_at: u32 = 0x2a000;
const in0_at: u32 = 0x40000;
const in1_at: u32 = 0x60000;
const out_at: u32 = 0x80000;

fn options(c: u32, k: u32) matmul.Options {
    return .{
        .inner = k,
        .columns = c,
        .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
        .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
        .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
        .args = args_at,
        .done = done_at,
    };
}

const Logs = [3][]Access;

fn freeLogs(l: Logs) void {
    for (l) |x| gpa.free(x);
}

fn setArgs(sim: *Sim, blocks: u32) void {
    sim.write32(args_at + @offsetOf(matmul.Args, "flag"), 0);
    sim.write32(args_at + @offsetOf(matmul.Args, "in0"), in0_at);
    sim.write32(args_at + @offsetOf(matmul.Args, "in1"), in1_at);
    sim.write32(args_at + @offsetOf(matmul.Args, "out"), out_at);
    sim.write32(args_at + @offsetOf(matmul.Args, "blocks"), blocks);
}

fn images(im: matmul.Images) [3]@TypeOf(im.unpack) {
    return .{ im.unpack, im.math, im.pack };
}

/// Runs the three images one after the other on the same memory and keeps the three logs.
fn runCores(sim: *Sim, im: matmul.Images) !Logs {
    var logs: Logs = undefined;
    var n: usize = 0;
    errdefer for (logs[0..n]) |x| gpa.free(x);
    for (images(im)) |image| {
        sim.log.clearRetainingCapacity();
        try sim.run(image);
        logs[n] = try gpa.dupe(Access, sim.log.items);
        n += 1;
    }
    return logs;
}

/// The access with the bits that a mask excludes cleared in a RMWCIB.
fn masked(a: Access) Access {
    switch (a) {
        .push => |w| if (encode.Instruction.decode(w)) |i| switch (i) {
            .rmwcib => |r| {
                var m = r;
                m.new_value &= r.mask;
                return .{ .push = @bitCast(m) };
            },
            else => {},
        },
        else => {},
    }
    return a;
}

/// The accesses without the repeated loads of a poll, and with masked RMWCIB values.
fn normal(list: []const Access) ![]Access {
    var out: std.ArrayList(Access) = .empty;
    errdefer out.deinit(gpa);
    for (list) |a| {
        const last = if (out.items.len > 0) out.items[out.items.len - 1] else null;
        if (a == .load and last != null and last.? == .load and last.?.load == a.load) continue;
        try out.append(gpa, masked(a));
    }
    return out.toOwnedSlice(gpa);
}

fn expectAccesses(want: []const Access, got: []const Access) !void {
    const w = try normal(want);
    defer gpa.free(w);
    const g = try normal(got);
    defer gpa.free(g);
    for (0..@min(w.len, g.len)) |i| {
        if (!std.meta.eql(w[i], g[i])) {
            std.debug.print("access {d}: want {any}, got {any}\n", .{ i, w[i], g[i] });
            return error.TestExpectedEqual;
        }
    }
    try std.testing.expectEqual(w.len, g.len);
}

const zeroed_gprs = blk: {
    var l: [64]Access = undefined;
    for (&l, 0..) |*a, i| a.* = .{ .store = .{ 0xffe0_0000 + 4 * i, 0 } };
    break :blk l;
};

/// What each core does before the recorded part, as the replay program does it.
const unpack_preparation = [_]Access{.{ .store = .{ 0xffb1_2240, 0 } }} ++ zeroed_gprs ++ [_]Access{
    .{ .load = 0xffe0_00fc },
    .{ .push = 0xb200_0000 },
    .{ .push = 0x1018_4000 },
    .{ .push = 0xa310_03fc },
    .{ .store = .{ 0xffe8_0004, 0 } },
    .{ .load = 0xffe8_0004 },
};
const waiting_preparation = [_]Access{.{ .push = 0xb200_0000 }};

fn preparation(core: usize) []const Access {
    return if (core == 0) &unpack_preparation else &waiting_preparation;
}

test "tensix matmul each core does the preparation of the replay program" {
    var im = try matmul.build(gpa, options(1, 1));
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    setArgs(&sim, 1);
    const logs = try runCores(&sim, im);
    defer freeLogs(logs);
    for (logs, 0..) |log, core| {
        const want = preparation(core);
        try std.testing.expect(log.len >= want.len);
        try std.testing.expectEqualSlices(Access, want, log[0..want.len]);
    }
    try std.testing.expectEqual(@as(u32, 1), sim.read32(args_at));
    try std.testing.expectEqual(@as(u32, 1), sim.read32(done_at));
}

fn checkRecording(r: recordings.Recording, busy: u32) !void {
    var o = options(r.columns, r.inner);
    o.fidelity = if (r.hifi2) .hifi2 else .lofi;
    o.flip = r.flip;
    o.sums = if (r.fp32) .fp32 else .bf16;
    var im = try matmul.build(gpa, o);
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    sim.busy = busy;
    setArgs(&sim, r.blocks);
    const logs = try runCores(&sim, im);
    defer freeLogs(logs);
    const want = [3][]const Access{ r.unpack, r.math, r.pack };
    for (logs, want, 0..) |log, w, core| {
        const skip = preparation(core).len;
        expectAccesses(w, log[skip..]) catch |e| {
            std.debug.print("recording {s}, core {d}\n", .{ r.name, core });
            return e;
        };
    }
}

test "tensix matmul accesses after the preparation equal the recordings" {
    for (recordings.recordings) |r| try checkRecording(r, 0);
}

test "tensix matmul polls may read more often than the recordings" {
    for (recordings.recordings) |r| try checkRecording(r, 3);
}

fn pushes(log: []const Access, comptime keep: fn (u32) bool) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    for (log) |a| switch (a) {
        .push => |w| if (keep(w)) try out.append(gpa, w),
        else => {},
    };
    return out.toOwnedSlice(gpa);
}

fn stores(log: []const Access, comptime keep: fn (u32) bool) ![][2]u32 {
    var out: std.ArrayList([2]u32) = .empty;
    errdefer out.deinit(gpa);
    for (log) |a| switch (a) {
        .store => |s| if (keep(s[0])) try out.append(gpa, .{ s[0], s[1] }),
        else => {},
    };
    return out.toOwnedSlice(gpa);
}

fn countLoads(log: []const Access, address: u32) usize {
    var n: usize = 0;
    for (log) |a| n += @intFromBool(a == .load and a.load == address);
    return n;
}

fn isBase(a: u32) bool {
    return a == config.cfgReg(76) or a == config.cfgReg(77) or a == config.cfgReg(124) or a == config.cfgReg(125);
}

fn isContext(w: u32) bool {
    return w >> 16 == 0xb229;
}

fn isMop(w: u32) bool {
    return w >> 24 == 0x01;
}

fn isDstOffset(w: u32) bool {
    return w >> 16 == 0xb201;
}

fn isZeroacc(w: u32) bool {
    return w >> 24 == 0x10;
}

fn isSelect(w: u32) bool {
    return w & 0xff00_ffff == 0xb000_80b4;
}

fn isOutLow(w: u32) bool {
    return w & 0xff00_00ff == 0x4500_0018;
}

fn isSemaphoreStore(a: u32) bool {
    return a == config.semaphore(config.unpack_sync);
}

fn isSetrwc(w: u32) bool {
    return w == 0x3780_000f;
}

fn isSempost(w: u32) bool {
    return w == 0xa400_0008;
}

fn isSemget(w: u32) bool {
    return w == 0xa500_0008;
}

fn isSetadc(w: u32) bool {
    return w & 0xffff_0000 == 0x508c_0000;
}

// C = 4, K = 24 and 3 blocks, so 72 pairs of tiles. The unpack core makes 9 accesses for a pair
// and 68 for the fixed part, which is 86 of the recording of C = 4, K = 2 less its 2 pairs. The
// preparation adds 71, so 71 + 68 + 72 * 9 = 787. The math core makes 9 accesses for each k (4
// address words, 4 MOPs and one SETRWC) and 5 for each block (the wait and 4 at the end), so
// 1 + 56 + 3 * (1 + 24 * 9 + 4) = 720. The pack core makes 9 accesses for each of 4 tiles and 7
// for each block (wait, clear, release and the other half), so 1 + 62 + 3 * 43 = 192.
test "tensix matmul three blocks of C 4 and K 24 move addresses, contexts and halves" {
    var im = try matmul.build(gpa, options(4, 24));
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    setArgs(&sim, 3);
    const logs = try runCores(&sim, im);
    defer freeLogs(logs);
    try std.testing.expectEqual(@as(usize, 787), logs[0].len);
    try std.testing.expectEqual(@as(usize, 720), logs[1].len);
    try std.testing.expectEqual(@as(usize, 192), logs[2].len);

    // Unpack: pair t uses the context t mod 2. IN1 moves by 4 tiles of 68 units for each k and
    // never goes back, IN0 moves by 128 units for each k and goes back at a block.
    const bases = try stores(logs[0], isBase);
    defer gpa.free(bases);
    try std.testing.expectEqual(@as(usize, 144), bases.len);
    for (0..72) |t| {
        const ctx: u32 = @intCast(t % 2);
        try std.testing.expectEqual([2]u32{ config.cfgReg(76 + ctx), 0x5fff + 272 * @as(u32, @intCast(t)) }, bases[2 * t]);
        try std.testing.expectEqual([2]u32{ config.cfgReg(124 + ctx), 0x3fff + 128 * @as(u32, @intCast(t % 24)) }, bases[2 * t + 1]);
    }
    const contexts = try pushes(logs[0], isContext);
    defer gpa.free(contexts);
    try std.testing.expectEqual(@as(usize, 73), contexts.len);
    for (contexts, 0..) |w, i| try std.testing.expectEqual(@as(u32, if (i % 2 == 1) 0xb229_0101 else 0xb229_0000), w);
    const mops = try pushes(logs[0], isMop);
    defer gpa.free(mops);
    try std.testing.expectEqual(@as(usize, 72), mops.len);
    for (mops, 0..) |w, i| try std.testing.expectEqual(@as(u32, if (i % 2 == 1) 0x0103_00ff else 0x0103_0000), w);
    try std.testing.expectEqual(@as(usize, 73), countLoads(logs[0], config.semaphore(config.unpack_sync)));
    const posts = try stores(logs[0], isSemaphoreStore);
    defer gpa.free(posts);
    try std.testing.expectEqual(@as(usize, 72), posts.len);

    // Math: the Dst offset of a tile is the half of the block plus 64 for each column. A block
    // ends with the other half.
    const offsets = try pushes(logs[1], isDstOffset);
    defer gpa.free(offsets);
    try std.testing.expectEqual(@as(usize, 1 + 3 * 97), offsets.len);
    try std.testing.expectEqual(@as(u32, 0xb201_0000), offsets[0]);
    var at: usize = 1;
    for (0..3) |blk| {
        const half: u32 = if (blk % 2 == 1) 0x200 else 0;
        for (0..24) |_| for (0..4) |col| {
            try std.testing.expectEqual(0xb201_0000 + half + 0x40 * @as(u32, @intCast(col)), offsets[at]);
            at += 1;
        };
        try std.testing.expectEqual(@as(u32, 0xb201_0000) + (0x200 - half), offsets[at]);
        at += 1;
    }
    const m = try pushes(logs[1], isMop);
    defer gpa.free(m);
    try std.testing.expectEqual(@as(usize, 288), m.len);
    const rwc = try pushes(logs[1], isSetrwc);
    defer gpa.free(rwc);
    try std.testing.expectEqual(@as(usize, 72), rwc.len);
    const posted = try pushes(logs[1], isSempost);
    defer gpa.free(posted);
    try std.testing.expectEqual(@as(usize, 3), posted.len);

    // Pack: each block writes 4 tiles of 128 units after the last one. A block clears the half
    // that it read and then reads the other half.
    const lows = try pushes(logs[2], isOutLow);
    defer gpa.free(lows);
    try std.testing.expectEqual(@as(usize, 12), lows.len);
    for (lows, 0..) |w, i| try std.testing.expectEqual(@as(u32, 0x4500_0018) + ((0x7fff + 128 * @as(u32, @intCast(i))) << 8), w);
    const clears = try pushes(logs[2], isZeroacc);
    defer gpa.free(clears);
    try std.testing.expectEqualSlices(u32, &.{ 0x1010_4000, 0x1010_4001, 0x1010_4000 }, clears);
    const selects = try pushes(logs[2], isSelect);
    defer gpa.free(selects);
    try std.testing.expectEqualSlices(u32, &.{ 0xb004_80b4, 0xb008_80b4, 0xb004_80b4, 0xb008_80b4 }, selects);
    const columns = try pushes(logs[2], isSetadc);
    defer gpa.free(columns);
    try std.testing.expectEqual(@as(usize, 12), columns.len);
    for (columns, 0..) |w, i| try std.testing.expectEqual(@as(u32, 0x508c_0000) + @as(u32, @intCast(i % 4)), w);
    const released = try pushes(logs[2], isSemget);
    defer gpa.free(released);
    try std.testing.expectEqual(@as(usize, 3), released.len);
}

test "tensix matmul a second run on the same state gives the same accesses" {
    var im = try matmul.build(gpa, options(4, 5));
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    setArgs(&sim, 3);
    const first = try runCores(&sim, im);
    defer freeLogs(first);
    const second = try runCores(&sim, im);
    defer freeLogs(second);
    for (first, second) |a, b| try std.testing.expectEqualSlices(Access, a, b);
    sim.busy = 2;
    const third = try runCores(&sim, im);
    defer freeLogs(third);
    for (first, third) |a, b| try expectAccesses(a, b);
}

test "tensix matmul images stay small and have no word that only RV64 has" {
    for ([_][2]u32{ .{ 1, 1 }, .{ 4, 1024 }, .{ 4, 24 } }) |ck| {
        var im = try matmul.build(gpa, options(ck[0], ck[1]));
        defer im.deinit(gpa);
        for (images(im)) |image| {
            const bytes = image.segments[0].bytes;
            try std.testing.expect(bytes.len < 32 * 1024);
            const words = try gpa.alloc(u32, bytes.len / 4);
            defer gpa.free(words);
            for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            try rv32_run.checkWords(words);
        }
    }
}

test "tensix matmul refuses a K or a C out of range" {
    try std.testing.expectError(error.InnerOutOfRange, matmul.build(gpa, options(1, 0)));
    try std.testing.expectError(error.InnerOutOfRange, matmul.build(gpa, options(1, 1025)));
    try std.testing.expectError(error.ColumnsOutOfRange, matmul.build(gpa, options(0, 1)));
    try std.testing.expectError(error.ColumnsOutOfRange, matmul.build(gpa, options(5, 1)));
    var edge = try matmul.build(gpa, options(4, 1024));
    edge.deinit(gpa);
}

test "tensix matmul writes the ELF files when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var im = try matmul.build(gpa, options(4, 24));
    defer im.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const names = [_][]const u8{ "trisc0.elf", "trisc1.elf", "trisc2.elf" };
    for (names, images(im)) |name, image| {
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
    }
    for ([_][]const u8{ "expert", "precise", "wide" }, 0..) |prefix, variant| {
        var eo = expert_tests.options();
        if (variant == 1) eo.fidelity = .full_in0;
        if (variant > 0) eo.sums = .fp32;
        var ex = try expert.build(gpa, eo);
        defer ex.deinit(gpa);
        for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]@TypeOf(ex.reader){ ex.reader, ex.unpack, ex.math, ex.pack }) |core, image| {
            var name: [32]u8 = undefined;
            const bytes = try elf.elf32(gpa, image);
            defer gpa.free(bytes);
            try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}.{s}.elf", .{ prefix, core }), .data = bytes });
        }
    }
}

test "tensix matmul an odd K keeps the context going over the blocks and a large K only loops" {
    var im = try matmul.build(gpa, options(1, 5));
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    setArgs(&sim, 3);
    const logs = try runCores(&sim, im);
    defer freeLogs(logs);
    const bases = try stores(logs[0], isBase);
    defer gpa.free(bases);
    try std.testing.expectEqual(@as(usize, 30), bases.len);
    for (0..15) |t| try std.testing.expectEqual(config.cfgReg(76 + @as(u32, @intCast(t % 2))), bases[2 * t][0]);

    var big = try matmul.build(gpa, options(4, 1024));
    defer big.deinit(gpa);
    sim.max_steps = 4_000_000;
    setArgs(&sim, 2);
    const long = try runCores(&sim, big);
    defer freeLogs(long);
    // The unpack core makes 9 accesses for each of 2 * 1024 pairs, the math core 9 for each k.
    try std.testing.expectEqual(@as(usize, 71 + 68 + 2 * 1024 * 9), long[0].len);
    try std.testing.expectEqual(@as(usize, 1 + 56 + 2 * (1 + 1024 * 9 + 4)), long[1].len);
}

test "tensix matmul the interpreter stops a core that never sees its start flag" {
    var im = try matmul.build(gpa, options(1, 1));
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    sim.max_steps = 10_000;
    setArgs(&sim, 1);
    try std.testing.expectError(error.EndlessLoop, sim.run(im.math));
}

test "tensix matmul full IN0 fidelity steps over the phase that only refines IN1" {
    var o = options(1, 1);
    o.fidelity = .full_in0;
    var im = try matmul.build(gpa, o);
    defer im.deinit(gpa);
    var sim = try Sim.init(gpa);
    defer sim.deinit();
    setArgs(&sim, 1);
    const logs = try runCores(&sim, im);
    defer freeLogs(logs);
    const hifi2 = for (recordings.recordings) |r| {
        if (std.mem.eql(u8, r.name, "hifi2")) break r.math;
    } else unreachable;
    const got = logs[1][waiting_preparation.len..];
    var differ: usize = 0;
    for (hifi2, got) |w, g| {
        if (std.meta.eql(masked(w), masked(g))) continue;
        differ += 1;
        // The address modifier of the last multiply adds two to the phase.
        try std.testing.expectEqual(Access{ .push = 0xb221_2c00 }, w);
        try std.testing.expectEqual(Access{ .push = 0xb221_4c00 }, g);
    }
    try std.testing.expectEqual(@as(usize, 1), differ);
}
