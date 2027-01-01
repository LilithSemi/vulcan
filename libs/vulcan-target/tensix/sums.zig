//! The three programs of the coprocessor that add slices of partial results in FP32. Many tiles
//! send the same slice of a result to one tile, and the slices follow each other in L1. The sum has
//! the size of one slice. All tiles of a card can own a slice each and work at the same time.
//!
//! The unit of a slice is a strip: 4 rows of 16 values, 256 bytes in FP32. The order of the values
//! in a slice does not matter, so a slice can be any part of a row of tiles.
//!
//! The programs stay running for `Args.count` rounds and take their job from `Args.ops[0]`, see
//! `job`. A round starts when another core counts `produced` up. TRISC0 counts `consumed` when it no
//! longer needs the slices, and TRISC2 counts `ready` when the sum is in L1.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const dst = @import("dst.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const hyper = @import("hyper.zig");
const shared = @import("shared.zig");
const vector = @import("vector.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

pub const Args = hyper.Args;
pub const strip_bytes = 256;
/// The packer writes whole tiles, so one tile can hold a sum of at most 16 strips.
pub const max_strips = 16;

const strip_rows = 4;
const strips_in_tile = 16;
/// The sums stay in the last of the eight FP32 tiles of Dst, the slices use the other seven.
const sum_tile = 7;
const sum_row = sum_tile * vector.wide_rows;
const fill_strips = sum_tile * strips_in_tile;

pub const Options = struct {
    unpack: shared.Core,
    math: shared.Core,
    pack: shared.Core,
    args: u32,
};

pub const Images = struct {
    unpack: firmware.Image,
    math: firmware.Image,
    pack: firmware.Image,

    pub fn deinit(self: *Images, allocator: std.mem.Allocator) void {
        self.unpack.deinit(allocator);
        self.math.deinit(allocator);
        self.pack.deinit(allocator);
    }
};

/// Adds `slices` slices of `strips` strips that start at `in`. `out` gets one tile, 4096 bytes in
/// FP32 or 2048 bytes in BF16 rounded to nearest, and the sum is at its start.
pub fn job(slices: u32, strips: u32, in: u32, out: u32, wide: bool) hyper.Op {
    std.debug.assert(slices > 0 and strips > 0 and strips <= max_strips);
    return .{ .kind = .move, .count = slices, .inner = strips, .low = @intFromBool(wide), .scale = fill_strips / strips, .in0 = in, .out = out };
}

pub fn build(allocator: std.mem.Allocator, o: Options) firmware.Error!Images {
    var unpack = try shared.image(allocator, void, {}, unpackBody, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.image(allocator, void, {}, mathBody, o.math, o.args, null);
    errdefer math.deinit(allocator);
    return .{ .unpack = unpack, .math = math, .pack = try shared.image(allocator, void, {}, packBody, o.pack, o.args, null) };
}

fn args(comptime name: []const u8) i64 {
    return @offsetOf(Args, name);
}

fn field(e: *Emit, comptime name: []const u8) Error!Value {
    return e.load(e.arg(), @offsetOf(Args, "ops") + @offsetOf(hyper.Op, name));
}

fn least(e: *Emit, a: Value, b: Value) Error!Value {
    return e.select(try e.cmp(.lt, a, b), a, b);
}

/// The loop over the parts of a round that fit in Dst. `left` counts the slices from `count` down.
const Fills = struct {
    head: ir.function.Block,
    next: ir.function.Block,
    left: Value,
    /// The slices in this part.
    now: Value,

    fn begin(e: *Emit) Error!Fills {
        const head = try e.newBlock(1);
        const next = try e.newBlock(0);
        try e.jump(head, &.{try field(e, "count")});
        e.b = head;
        const left = e.param(head, 0);
        return .{ .head = head, .next = next, .left = left, .now = try least(e, left, try field(e, "scale")) };
    }

    fn end(f: Fills, e: *Emit) Error!void {
        const rest = try e.op(.sub, f.left, f.now);
        try e.branch(try e.cmp(.ne, rest, try e.c(0)), f.head, &.{rest}, f.next, &.{});
        e.b = f.next;
    }
};

fn unpackBody(e: *Emit, _: void) Error!void {
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, 1, true, .bfp8, .z);
    try dst.enter(e, .fp32);
    const rounds = try hyper.Loop.begin(e, try e.load(e.arg(), args("count")));
    try hyper.waitAbove(e, "produced", rounds.i, .trisc0, .input);
    const f = try Fills.begin(e);
    const slice = try e.opi(.shl, try field(e, "inner"), 8);
    const before = try e.op(.sub, try field(e, "count"), f.left);
    const at = try e.op(.add, try field(e, "in0"), try e.op(.mul, before, slice));
    // A part can start in the middle of a tile. The unpacker takes any address of 16 bytes.
    const tiles = try e.opi(.shr, try e.add(try e.op(.mul, f.now, slice), strips_in_tile * strip_bytes - 1), 12);
    try dst.take(e, .free);
    try dst.load(e, at, 0, 0);
    const each = try hyper.Loop.begin(e, tiles);
    for (0..4) |_| try e.push(dst.face_word);
    try each.end(e);
    try dst.give(e, .loaded, .unpacker);
    try f.end(e);
    try e.drain(config.tensix_sync);
    try e.save(e.arg(), args("consumed"), try e.add(rounds.i, 1));
    try rounds.end(e);
    try e.ret(1);
}

/// The slices of one run of the replay buffer, and the words for each: the even and the odd columns
/// of a strip have their own sum, so no word waits for the add before.
const run_slices = 8;
const slice_words = 4;

fn fp32(comptime Word: type, vd: u4, at: u10) Word {
    return .{ .vd = vd, .mod0 = 3, .addr_mod = 7, .imm10 = at };
}

fn recordRun(e: *Emit) Error!void {
    const step = try e.opi(.shl, try field(e, "inner"), 2);
    try e.push(.{ .replay = .{ .load = true, .count = run_slices * slice_words } });
    for (0..run_slices) |s| {
        const row = try e.op(.mul, step, try e.c(@intCast(s)));
        for (0..2) |odd| {
            const k: u4 = @intCast(odd);
            try e.pushWord(try e.add(row, @as(u32, @bitCast(fp32(encode.Sfpload, 2 + k, 2 * @as(u10, k))))));
            try e.push(.{ .sfpmad = .{ .va = 2 + k, .vb = 10, .vc = k, .vd = k } });
        }
    }
}

fn mathBody(e: *Emit, _: void) Error!void {
    try hyper.waitFlag(e, .trisc1);
    try shared.mathSetup(e, .hifi4, true, true);
    try dst.plainRows(e);
    for (vector.setup()) |w| try e.pushWord(try e.c(w));
    try recordRun(e);
    try dst.give(e, .free, .math);
    const rounds = try hyper.Loop.begin(e, try e.load(e.arg(), args("count")));
    const f = try Fills.begin(e);
    try dst.take(e, .loaded);
    const is_first = try e.cmp(.eq, f.left, try field(e, "count"));
    const is_last = try e.cmp(.eq, f.left, f.now);
    const strips = try hyper.Loop.begin(e, try field(e, "inner"));
    const row = try e.opi(.shl, strips.i, 2);

    const fresh = try e.newBlock(0);
    const again = try e.newBlock(0);
    const add = try e.newBlock(2);
    try e.branch(is_first, fresh, &.{}, again, &.{});
    e.b = fresh;
    for (0..2) |k| try e.push(.{ .sfpmov = .{ .vc = 9, .vd = @intCast(k) } });
    try e.jump(add, &.{ row, f.now });
    e.b = again;
    try dst.offsetValue(e, row);
    for (0..2) |k| try e.push(.{ .sfpload = fp32(encode.Sfpload, @intCast(k), @intCast(sum_row + 2 * k)) });
    try e.jump(add, &.{ row, f.now });

    e.b = add;
    const n = try least(e, e.param(add, 1), try e.c(run_slices));
    try dst.offsetValue(e, e.param(add, 0));
    const words = try e.opi(.shl, n, 2);
    const run: encode.Replay = .{};
    try e.pushWord(try e.add(try e.opi(.shl, words, @bitOffsetOf(encode.Replay, "count")), @as(u32, @bitCast(run))));
    const rest = try e.op(.sub, e.param(add, 1), n);
    const store = try e.newBlock(0);
    const on = try e.op(.add, e.param(add, 0), try e.opi(.shl, try field(e, "inner"), 2 + @ctz(@as(u32, run_slices))));
    try e.branch(try e.cmp(.ne, rest, try e.c(0)), add, &.{ on, rest }, store, &.{});

    e.b = store;
    const round = try e.newBlock(0);
    const keep = try e.newBlock(0);
    const narrow = try e.select(is_last, try e.opi(.bit_xor, try field(e, "low"), 1), try e.c(0));
    try e.branch(try e.cmp(.ne, narrow, try e.c(0)), round, &.{}, keep, &.{});
    e.b = round;
    for (0..2) |k| try e.push(.{ .sfpstochrnd = .{ .vd = @intCast(k), .vc = @intCast(k), .mod1 = 1 } });
    try e.jump(keep, &.{});
    e.b = keep;
    try dst.offsetValue(e, row);
    for (0..2) |k| try e.push(.{ .sfpstore = fp32(encode.Sfpstore, @intCast(k), @intCast(sum_row + 2 * k)) });
    try strips.end(e);

    const full = try e.newBlock(0);
    const free = try e.newBlock(0);
    const given = try e.newBlock(0);
    try e.branch(is_last, full, &.{}, free, &.{});
    e.b = full;
    try dst.give(e, .full, .math);
    try e.jump(given, &.{});
    e.b = free;
    try dst.give(e, .free, .math);
    try e.jump(given, &.{});
    e.b = given;
    try f.end(e);
    try rounds.end(e);
    try e.ret(1);
}

fn packBody(e: *Emit, _: void) Error!void {
    try hyper.waitFlag(e, .trisc2);
    try shared.packSetup(e, true);
    const wide = try e.newBlock(0);
    const start = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, try field(e, "low"), try e.c(0)), wide, &.{}, start, &.{});
    e.b = wide;
    try dst.packWide(e);
    try e.jump(start, &.{});
    e.b = start;
    const rounds = try hyper.Loop.begin(e, try e.load(e.arg(), args("count")));
    try dst.take(e, .full);
    try dst.packTile(e, sum_tile, try field(e, "out"));
    try dst.give(e, .free, .packer);
    try e.drain(config.tensix_sync);
    try e.save(e.arg(), args("ready"), try e.add(rounds.i, 1));
    try rounds.end(e);
    try e.ret(1);
}
