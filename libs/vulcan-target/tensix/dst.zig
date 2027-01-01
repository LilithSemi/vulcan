//! Programs that use all of Dst as one buffer of FP32 values: the unpacker writes tiles straight
//! into Dst, the vector unit works on them, the packer writes them to L1 in FP32 or BF16. The three
//! threads take turns with semaphores, so no two units use Dst at the same time.
//!
//! The words of the unpack to Dst and of the FP32 pack follow the reference library.

const std = @import("std");
const ir = @import("vulcan-ir");
const config = @import("config.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

/// The semaphores of the turns. Each one is zero or one.
pub const Turn = enum(u3) {
    /// Dst is empty. The math thread posts it first, later the thread that used Dst last.
    free = 4,
    /// The tiles of the unpacker are in Dst.
    loaded = 3,
    /// The products are in Dst and the unpacker can add its tiles.
    products = 6,
    /// The results are in Dst and the packer can take them.
    full = config.math_pack,
};

/// What a thread waits for before it posts a turn: the bits of STALLWAIT.
pub const Unit = enum(u13) {
    unpacker = 0x6,
    packer = 0x8,
    /// The matrix unit and the vector unit.
    math = 0x810,
    /// The matrix unit alone, for the clear of Dst by the pack thread.
    matrix = 0x10,
};

/// Holds the thread until the turn comes, and takes it.
pub fn take(e: *Emit, turn: Turn) Error!void {
    const mask = @as(u8, 1) << @backingInt(turn);
    try e.push(.{ .semwait = .{ .condition_mask = 1, .semaphore_mask = mask, .block_mask = 0x1ff } });
    try e.push(.{ .semget = .{ .semaphore_mask = mask } });
}

/// Gives the turn away when `unit` has ended its work for this thread.
pub fn give(e: *Emit, turn: Turn, unit: Unit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(unit), .block_mask = 0x1ff } });
    try e.push(.{ .sempost = .{ .semaphore_mask = @as(u8, 1) << @backingInt(turn) } });
}

/// The format of a tile that goes to Dst. A BF16 tile uses rows of the 16 bit view.
pub const Format = enum {
    fp32,
    bf16,

    fn code(self: Format) u32 {
        return switch (self) {
            .fp32 => 0,
            .bf16 => 5,
        };
    }

    /// Bytes of a face in the address counter of the output.
    fn stride(self: Format) u16 {
        return switch (self) {
            .fp32 => 0x400,
            .bf16 => 0x200,
        };
    }
};

const in_format: config.Field = .{ .word = config.thcon_sec0_reg0_tile_descriptor, .shift = 0, .mask = 0xf };
const out_format: config.Field = .{ .word = config.thcon_sec0_reg2, .shift = 0, .mask = 0xf };
const to_dst: config.Field = .{ .word = config.thcon_sec0_reg2 + 1, .shift = 4, .mask = 0x10 };
const dst_address: config.Field = .{ .word = config.thcon_sec0_reg5_dest_cntx_address, .shift = 0, .mask = 0xffff };
const x_dim: config.Field = .{ .word = config.thcon_sec0_reg5_tile_x_dim_cntx, .shift = 0, .mask = 0xffff };

/// A free pair of half registers of the unpack thread.
const gpr_scratch = config.gpr_tmp0;

fn idle(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.unpacker), .block_mask = 0x1ff } });
}

/// Holds the unpackers until the configuration has its new values.
fn settle(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = 0x1000, .block_mask = 0x1ff } });
}

fn setStride(e: *Emit, bytes: u16) Error!void {
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * gpr_scratch, .new_value = bytes } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * gpr_scratch + 1 } });
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.unp0_addr_ctrl_zw_reg_1, .input_reg = gpr_scratch } });
    try e.push(.{ .nop = .{} });
}

/// Changes the format of the tiles that go to Dst.
pub fn format(e: *Emit, f: Format) Error!void {
    try idle(e);
    try e.rmw(in_format, f.code());
    try e.rmw(out_format, f.code());
    try setStride(e, f.stride());
}

/// Turns unpacker 0 from tiles for the matrix unit, see `shared.unpackSetupFormat`, to tiles for
/// Dst. Both contexts must be free.
pub fn enter(e: *Emit, f: Format) Error!void {
    try idle(e);
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_srca_set } });
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_unpack_context_offset } });
    try e.rmw(config.thcon_sec0_reg2_haloize_mode, 0);
    try e.rmw(to_dst, 1);
    try e.rmw(x_dim, 0x100);
    try e.push(.{ .setadcxx = .{ .x1_val = 0xff, .u0 = true } });
    try format(e, f);
}

/// Turns unpacker 0 back to BFP8 tiles for the matrix unit. The next row uses context 0.
pub fn leave(e: *Emit) Error!void {
    try idle(e);
    try e.rmw(in_format, 6);
    try e.rmw(out_format, 6);
    try e.rmw(config.thcon_sec0_reg2_haloize_mode, 1);
    try e.rmw(to_dst, 0);
    try e.rmw(x_dim, 0x400);
    try e.rmw(dst_address, 0x40);
    try setStride(e, 0x100);
    try e.push(.{ .setadcxx = .{ .x1_val = 0x3ff, .u0 = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true } });
    try e.push(.{ .setc16 = .{ .new_value = 4, .cfg_index = config.thread_srca_set } });
    try settle(e);
}

/// Unpacks `tiles` tiles that follow each other in L1 from the address `at` to Dst from the row
/// `row` on. The row counts in the view of the format.
pub fn load(e: *Emit, at: Value, tiles: u32, row: u32) Error!void {
    try idle(e);
    try e.rmw(dst_address, 16 * (4 + row));
    const unit = try shared.unit(e, at);
    try setHalves(e, gpr_scratch, unit);
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg3_base_address, .input_reg = gpr_scratch } });
    try e.push(.{ .nop = .{} });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true } });
    try settle(e);
    for (0..4 * tiles) |_| try e.push(face_word);
}

/// Unpacks the next face of the tiles that `load` has started. A program that counts tiles at run
/// time sends it after a `load` of no tiles.
pub const face_word: encode.Instruction = .{ .unpacr = .{ .multi_context_mode = true, .ch0_zinc = 1, .ch1_zinc = 1 } };

/// Writes the value `v` to the general register `reg` of the thread.
fn setHalves(e: *Emit, reg: u32, v: Value) Error!void {
    const lo: encode.SetdmaregImmediate = .{ .result_half_reg = @intCast(2 * reg) };
    const hi: encode.SetdmaregImmediate = .{ .result_half_reg = @intCast(2 * reg + 1) };
    const low = try e.opi(.shr, try e.opi(.shl, v, 16), 8);
    try e.pushWord(try e.add(low, @as(u32, @bitCast(lo))));
    try e.pushWord(try e.add(try e.opi(.shl, try e.opi(.shr, v, 16), 8), @as(u32, @bitCast(hi))));
}

/// Changes the pack setup of `shared.packSetup` to FP32 tiles of 4096 bytes in L1.
pub fn packWide(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.packer), .block_mask = 0x1ff } });
    try e.drain(config.tensix_sync);
    try e.store(config.cfgReg(config.thcon_sec0_reg1_format), 0x1);
    try e.store(config.gprReg(config.gpr_tile_header), 0x100);
    try e.read(config.gprReg(config.gpr_tile_header));
    try e.push(.{ .stallwait = .{ .condition_mask = 0x400, .block_mask = 0x1ff } });
}

/// Changes the pack setup back from FP32 to BF16 tiles of 2048 bytes.
pub fn packNarrow(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.packer), .block_mask = 0x1ff } });
    try e.drain(config.tensix_sync);
    try e.store(config.cfgReg(config.thcon_sec0_reg1_format), 0x51);
    try e.store(config.gprReg(config.gpr_tile_header), 0x80);
    try e.read(config.gprReg(config.gpr_tile_header));
    try e.push(.{ .stallwait = .{ .condition_mask = 0x400, .block_mask = 0x1ff } });
}

const row_order: config.Field = .{ .word = config.dest_access_cfg_zeroacc_absolute_tile_mode.word, .shift = 0, .mask = 0x3 };
const feature_disable: u32 = config.debug.base + 0x68;

/// Gives the rows of Dst their plain order, which another program can have changed. The tiles of
/// the 16 bit view and of the 32 bit view need it to stay clear of each other.
pub fn plainRows(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.math), .block_mask = 0x1ff } });
    try e.rmw(row_order, 0);
    try e.store(feature_disable, 0);
}

/// Packs the tile `tile` of Dst to the address `at`.
pub fn packTile(e: *Emit, tile: u32, at: Value) Error!void {
    const lo: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * config.gpr_output_addr };
    const hi: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * config.gpr_output_addr + 1 };
    const unit = try shared.unit(e, at);
    const high = try e.opi(.shr, unit, 16);
    try e.push(.{ .setadc = .{ .new_value = @intCast(tile), .xyzw = 3, .pk = true } });
    try e.pushWord(try e.add(try e.opi(.shr, try e.opi(.shl, unit, 16), 8), @as(u32, @bitCast(lo))));
    try e.pushWord(try e.add(try e.opi(.shl, high, 8), @as(u32, @bitCast(hi)) + (0x8000 << 8)));
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg1_l1_dest_addr, .input_reg = config.gpr_output_addr } });
    try e.pushWord(try e.add(try e.opi(.shl, high, 8), @as(u32, @bitCast(hi))));
    try e.push(.{ .dmanop = .{} });
    try e.push(.{ .mop = .{ .template = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .z1 = true, .pk = true } });
}

/// Holds the thread until its packs are in L1.
pub fn landed(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.packer), .block_mask = 0x1ff } });
    try e.push(.{ .nop = .{} });
}

/// Zeros all of Dst for the sums of the matrix unit. Only the pack thread can use it, since it moves
/// the counters of its thread. The vector unit cannot read a row before a unit has written it.
pub fn clear(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(Unit.packer), .block_mask = 0x1ff } });
    try e.push(.{ .zeroacc = .{ .addr_mod = 1, .use_dst32b = true, .mode = 3 } });
}

/// The rows of Dst that the vector unit and the matrix unit add to their addresses.
pub fn offset(e: *Emit, rows: u32) Error!void {
    try e.push(.{ .setc16 = .{ .new_value = @intCast(rows), .cfg_index = config.thread_dest_target_math_offset } });
}

pub fn offsetValue(e: *Emit, rows: Value) Error!void {
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_dest_target_math_offset };
    try e.pushWord(try e.add(rows, @as(u32, @bitCast(setc))));
}

/// Loads `words` into the replay buffer from its first entry on.
pub fn record(e: *Emit, words: []const u32) Error!void {
    try e.push(.{ .replay = .{ .load = true, .count = @intCast(words.len) } });
    for (words) |w| try e.pushWord(try e.c(w));
}

pub fn replay(e: *Emit, count: usize) Error!void {
    try e.push(.{ .replay = .{ .count = @intCast(count) } });
}

/// Holds the vector unit until the matrix unit is idle.
pub fn afterMatrix(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = 0x10, .block_mask = 0x1ff } });
}
