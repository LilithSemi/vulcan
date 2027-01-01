//! A block matrix multiply for one Tensix tile of a Blackhole chip. The three control cores run
//! their own program: TRISC0 unpacks, TRISC1 does the math and TRISC2 packs. The instruction
//! sequences are those of the reference library, built here as Vulcan IR and compiled to images.
//!
//! One block is OUT = IN0 x IN1 with IN0 of 1 x K tiles, IN1 of K x C tiles and OUT of 1 x C
//! tiles, each tile 32 x 32 values. The core reads `Args` at the args address.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const emit = @import("emit.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

/// The arguments in L1 at the args address. The host writes them, sets `flag` to zero and starts
/// the three cores. TRISC0 sets `flag` to one when the tile is ready. A tile has four faces of
/// 16 x 16 values, in the order top left, top right, bottom left, bottom right, each face row by
/// row. IN0 holds K tiles of BF16 (2048 bytes each). IN1 holds K rows of C tiles of BFP8 (1088
/// bytes each: 64 exponent bytes, then 1024 mantissa bytes), row by row. OUT holds C tiles of
/// BF16. Each block moves IN1 and OUT on by their size, IN0 stays. All addresses are multiples
/// of 16.
pub const Args = extern struct {
    flag: u32,
    in0: u32,
    in1: u32,
    out: u32,
    blocks: u32,
};

pub const Core = shared.Core;

pub const Options = struct {
    fidelity: shared.Fidelity = .lofi,
    /// The format of the running sums. A sum in BF16 is rounded after every step.
    sums: enum { bf16, fp32 } = .bf16,
    /// IN1 tiles hold outputs as rows and inputs as columns.
    flip: bool = false,
    /// K, the tiles of one row of IN0, 1 to 1024.
    inner: u32,
    /// C, the tiles of one row of OUT, 1 to 4.
    columns: u32,
    unpack: Core,
    math: Core,
    pack: Core,
    args: u32,
    /// TRISC2 stores one here when the last block is done.
    done: u32,
};

pub const BuildError = error{ InnerOutOfRange, ColumnsOutOfRange } || firmware.Error;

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

const in0_tile_units = shared.in0_tile_units;
const in1_tile_units = shared.in1_tile_units;

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    if (o.inner < 1 or o.inner > 1024) return error.InnerOutOfRange;
    if (o.columns < 1 or o.columns > 4) return error.ColumnsOutOfRange;
    var unpack = try shared.image(allocator, Options, o, buildUnpack, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.image(allocator, Options, o, buildMath, o.math, o.args, null);
    errdefer math.deinit(allocator);
    const pack = try shared.image(allocator, Options, o, buildPack, o.pack, o.args, o.done);
    return .{ .unpack = unpack, .math = math, .pack = pack };
}

fn field(comptime name: []const u8) i64 {
    return @offsetOf(Args, name);
}

fn buildUnpack(e: *Emit, o: Options) Error!void {
    const args = e.arg();
    try shared.prepare(e);
    try shared.unpackSetup(e, o.inner, o.flip);

    const blocks = try e.load(args, field("blocks"));
    const in0 = try shared.unit(e, try e.load(args, field("in0")));
    const in1 = try shared.unit(e, try e.load(args, field("in1")));
    const zero = try e.c(0);

    const per_block = try e.newBlock(3);
    const row = try e.newBlock(4);
    const finish = try e.newBlock(0);
    const blocks_left = [_]Value{ blocks, zero, in1 };
    try e.jump(per_block, &blocks_left);

    e.b = per_block;
    {
        const left = e.param(per_block, 0);
        const ctx = e.param(per_block, 1);
        const b1 = e.param(per_block, 2);
        const more = try e.cmp(.ne, left, try e.c(0));
        const args_row = [_]Value{ zero, ctx, b1, in0 };
        try e.branch(more, row, &args_row, finish, &.{});
    }

    e.b = row;
    {
        const k = e.param(row, 0);
        const b1 = e.param(row, 2);
        const a1 = e.param(row, 3);
        const flipped = try shared.unpackRow(e, e.param(row, 1), b1, a1, o.columns, false, .replay);
        const k1 = try e.add(k, 1);
        const b2 = try e.add(b1, in1_tile_units * o.columns);
        const a2 = try e.add(a1, in0_tile_units);
        const again = try e.cmp(.ne, k1, try e.c(o.inner));
        const args_again = [_]Value{ k1, flipped, b2, a2 };
        const args_next = [_]Value{ try e.add(e.param(per_block, 0), -1), flipped, b2 };
        try e.branch(again, row, &args_again, per_block, &args_next);
    }

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.ret(0);
}

fn buildMath(e: *Emit, o: Options) Error!void {
    const args = e.arg();
    try shared.waitStart(e);
    try shared.mathSetup(e, o.fidelity, o.flip, o.sums == .fp32);

    const blocks = try e.load(args, field("blocks"));
    const zero = try e.c(0);
    const per_block = try e.newBlock(2);
    const start = try e.newBlock(0);
    const tile = try e.newBlock(1);
    const stop = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.jump(per_block, &.{ blocks, zero });

    e.b = per_block;
    const left = e.param(per_block, 0);
    const half = e.param(per_block, 1);
    try e.branch(try e.cmp(.ne, left, zero), start, &.{}, finish, &.{});

    e.b = start;
    try shared.mathStart(e);
    try e.jump(tile, &.{zero});

    e.b = tile;
    {
        const k = e.param(tile, 0);
        try shared.mathTile(e, half, o.columns);
        const k1 = try e.add(k, 1);
        try e.branch(try e.cmp(.ne, k1, try e.c(o.inner)), tile, &.{k1}, stop, &.{});
    }

    e.b = stop;
    const flipped = try shared.mathEnd(e, half);
    try e.jump(per_block, &.{ try e.add(left, -1), flipped });

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.ret(0);
}

fn buildPack(e: *Emit, o: Options) Error!void {
    const args = e.arg();
    try shared.waitStart(e);
    try shared.packSetup(e, o.sums == .fp32);

    const blocks = try e.load(args, field("blocks"));
    const out = try shared.unit(e, try e.load(args, field("out")));
    const zero = try e.c(0);
    const per_block = try e.newBlock(3);
    const start = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.jump(per_block, &.{ blocks, zero, out });

    e.b = per_block;
    const left = e.param(per_block, 0);
    const half = e.param(per_block, 1);
    const at = e.param(per_block, 2);
    try e.branch(try e.cmp(.ne, left, zero), start, &.{}, finish, &.{});

    e.b = start;
    const flipped = try shared.packBlock(e, half, at, o.columns, o.sums == .fp32);
    try e.jump(per_block, &.{ try e.add(left, -1), flipped, try e.add(at, in0_tile_units * o.columns) });

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.ret(1);
}
