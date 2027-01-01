//! The parts of the control core programs that the block multiply and the expert programs share.
//! The instruction words and their order follow the reference library.

const std = @import("std");
const ir = @import("vulcan-ir");
const config = @import("config.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const mm = @import("vulcan-opt").microarch;
const link = @import("../riscv64/link.zig");
const firmware = @import("../riscv64/firmware.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Error = std.mem.Allocator.Error;

pub const in0_tile_units = 128;
pub const in1_tile_units = 68;

/// The format of the weight tiles in L1. A tile has 64 bytes of exponents, then the mantissas.
pub const WeightFormat = enum {
    bfp8,
    bfp4,

    /// The bytes of one tile.
    pub fn tileBytes(self: WeightFormat) u32 {
        return switch (self) {
            .bfp8 => 1088,
            .bfp4 => 576,
        };
    }

    /// The code of the format in the tile descriptor.
    fn code(self: WeightFormat) u32 {
        return switch (self) {
            .bfp8 => 6,
            .bfp4 => 7,
        };
    }
};

pub const tile_bytes = 2048;
pub const row_bytes = 4 * 1088;
pub const chunk_rows = 3;
pub const chunk_bytes = chunk_rows * row_bytes;
pub const ring_chunks = 16;
pub const ring_rows = ring_chunks * chunk_rows;
pub const ring_bytes = ring_chunks * chunk_bytes;
pub const banks = 8;

/// The turn of the banks for the chunks of the row of chunks that starts at `address` in each bank.
/// Chunk `c` of the row is in bank `(c + bankTurn(address)) % banks`, so the streams of different
/// experts and parts do not all ask the same bank at the same time.
pub fn bankTurn(address: u32) u32 {
    return ((address >> 8) +% (address >> 11)) & (banks - 1);
}

pub fn bankOf(e: *Emit, chunk: Value, address: Value) Error!Value {
    const turn = try e.op(.add, try e.opi(.shr, address, 8), try e.opi(.shr, address, 11));
    return e.opi(.bit_and, try e.op(.add, chunk, turn), banks - 1);
}
pub const max_jobs = 256;
pub const jobs_offset = 0x40;

/// The first words at the args address. The host writes all of them at each start, with every
/// word zero except `jobs` and `port`. Each bank has three network ports, 0 to 2, that show the
/// same memory. Tiles with different ports share the load on the network. TRISC0 sets `flag` when
/// the tile is ready. The reader counts rows into `produced` as their chunks arrive in order.
/// TRISC0 counts rows into `consumed` that the reader may overwrite. In the expert programs
/// TRISC2 counts jobs into `hidden_ready` when their hidden tiles are in L1. The reader, TRISC0
/// and TRISC1 set their word of `ended` at the end of their program.
///
/// The last seven words belong to the programs that stay running, see service.zig. The host writes
/// `kind`, `host_flag` and the tables, and `go` last. NCRISC sets all other words of the header to
/// zero when it sees a new `go`, except `round` and `finished`. Then it counts `round` up and the
/// TRISC cores start. TRISC2 counts jobs into `landed` when their y tiles are in L1, and it sets
/// `finished` to `round` when it ends the round. `host_flag` is the 64 bit host address of the
/// flag word, low half first.
pub const Header = extern struct {
    flag: u32 = 0,
    jobs: u32,
    produced: u32 = 0,
    consumed: u32 = 0,
    hidden_ready: u32 = 0,
    ended: [3]u32 = .{ 0, 0, 0 },
    port: u32 = 0,
    go: u32 = 0,
    kind: u32 = 0,
    round: u32 = 0,
    landed: u32 = 0,
    finished: u32 = 0,
    host_flag: [2]u32 = .{ 0, 0 },
};

/// Where the programs go when they end, and the extra work of the programs that stay running.
/// With the default value a program returns to its start code.
pub const Hook = struct {
    /// The block that gets control when the program ends.
    exit: ?Block = null,
    /// Reader only. A block with the parameters of the loop head that gets control in place of the
    /// head whenever the reader cannot start a read.
    idle: ?Block = null,
    /// Pack only. Count each job in `landed` when its y tiles are in L1.
    landed: bool = false,
    /// Unpack of the matrix program only. The address of a word that counts the jobs whose x tiles
    /// are in L1. Each job waits until the word is above its index.
    ready: ?u32 = null,
};

/// The end of a program: a jump to the exit of the hook or the return value `v`.
pub fn end(e: *Emit, hook: Hook, v: u32) Error!void {
    if (hook.exit) |b| try e.jump(b, &.{}) else try e.ret(v);
}

comptime {
    std.debug.assert(@sizeOf(Header) == jobs_offset);
}

/// The preparation of the tile. Only TRISC0 does it, the other cores wait for its flag.
pub fn prepare(e: *Emit) Error!void {
    const args = e.arg();
    try e.store(config.dest_clock_gate, 0);
    for (0..64) |i| try e.store(config.gprReg(@intCast(i)), 0);
    try e.read(config.gprReg(63));
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_cfg_state_id } });
    try e.push(.{ .zeroacc = .{ .addr_mod = 1, .mode = 3 } });
    try e.push(.{ .seminit = .{ .semaphore_mask = 0xff, .new_max = 1 } });
    try e.drain(config.tensix_sync);
    try e.storeAt(args, try e.c(1));
    try e.fence();
}

pub fn waitStart(e: *Emit) Error!void {
    try e.pollSet(e.arg());
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_cfg_state_id } });
}

/// An address in units of 16 bytes minus one, the form of the address registers.
pub fn unit(e: *Emit, address: Value) Error!Value {
    return e.add(try e.opi(.shr, address, 4), -1);
}

/// The unpack setup up to the registers of the instruction expander. `kt` is the first K.
/// How the unpacker finds the tiles of a row. With `replay` each tile gets its address by a short
/// program of the replay buffer, and a tile has its own exponents. With `z` the four tiles of a row
/// are one buffer: the exponents of the tiles first, then the mantissas, and the Z counter of the
/// unpacker steps from tile to tile.
pub const Stepping = enum { replay, z };

pub fn unpackSetup(e: *Emit, kt: u32, flip: bool) Error!void {
    return unpackSetupFormat(e, kt, flip, .bfp8, .replay);
}

/// The same for weights of the format `weights`.
pub fn unpackSetupFormat(e: *Emit, kt: u32, flip: bool, weights: WeightFormat, stepping: Stepping) Error!void {
    try e.pollBelow(config.semaphore(config.unpack_sync), 1);
    try e.push(.{ .setadcxy = .{ .x0 = true, .y0 = true, .y1 = true, .u0 = true, .u1 = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true, .u1 = true } });
    try e.store(config.cfgReg(config.unp0_addr_ctrl_zw_reg_1), 0x100);
    try e.store(config.cfgReg(config.unp1_addr_ctrl_zw_reg_1), 0x200);
    try e.push(.{ .atgetm = .{} });
    try e.rmw(config.alu_format_spec_reg, 0);
    try e.rmw(config.alu_rounding_srnd_en, 0);
    try e.rmw(config.alu_format_spec_reg0_srca_unsigned, 0);
    try e.rmw(config.alu_format_spec_reg0_srcb_unsigned, 0);
    try e.rmw(config.alu_acc_ctrl_zero_flag_disabled_src, 0);
    try e.rmw(config.thcon_sec0_reg1_unp_lf8_4b_exp, 0);
    try e.rmw(config.thcon_sec1_reg1_unp_lf8_4b_exp, 0);
    try e.push(.{ .atrelm = .{} });
    try e.store(config.cfgReg(config.thcon_sec0_reg0_tile_descriptor), 0x10 | weights.code());
    try e.store(config.cfgReg(config.thcon_sec0_reg0_tile_descriptor + 1), 0x40001);
    try e.store(config.cfgReg(config.thcon_sec1_reg0_tile_descriptor), 0x1000015);
    try e.store(config.cfgReg(config.thcon_sec1_reg0_tile_descriptor + 1), 0x40001);
    try e.store(config.cfgReg(config.thcon_sec0_reg2), 0x26);
    try e.store(config.cfgReg(config.thcon_sec0_reg2 + 1), 0xf000f);
    try e.store(config.cfgReg(config.thcon_sec1_reg2), 0x25);
    try e.store(config.cfgReg(config.thcon_sec1_reg2 + 1), 0xf000f);
    try e.push(.{ .setadcxx = .{ .x1_val = 0xff, .u0 = true } });
    try e.push(.{ .setadcxx = .{ .x1_val = 0xff, .u1 = true } });
    try e.store(config.cfgReg(config.thcon_sec0_reg5_dest_cntx_address), 0x400040);
    try e.store(config.cfgReg(config.thcon_sec0_reg5_tile_x_dim_cntx), if (stepping == .z) 0x4000400 else 0x1000100);
    try e.store(config.gprReg(config.gpr_face_dim[0]), 0x1000100);
    try e.store(config.gprReg(config.gpr_face_dim[1]), 0x800080);
    try e.store(config.gprReg(config.gpr_face_dim[2]), 0x400040);
    try e.store(config.gprReg(config.gpr_face_dim[3]), 0x200020);
    try e.store(config.gprReg(config.gpr_face_dim[4]), 0x100010);
    try e.read(config.gprReg(config.gpr_face_dim[4]));
    try e.push(.{ .setc16 = .{ .new_value = 4, .cfg_index = config.thread_srca_set } });
    try e.store(config.cfgReg(config.unp0_forced_shared_exp), 0x100);
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_unpack_context_offset } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * config.gpr_tile_size_a, .new_value = @intCast(weights.tileBytes() / 16) } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * config.gpr_tile_size_b, .new_value = in0_tile_units } });
    try e.rmw(config.thcon_sec0_reg2_haloize_mode, @intFromBool(flip));
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true, .u1 = true } });
    const weight_end: u10 = if (e.probe.faces == 0) 0x3ff else @intCast(@as(u32, e.probe.faces) * 256 - 1);
    try e.push(.{ .setadcxx = .{ .x1_val = weight_end, .u0 = true } });
    try e.push(.{ .setadcxx = .{ .x1_val = 0x3ff, .u1 = true } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * config.gpr_kt_dim, .new_value = @intCast(kt) } });
    if (stepping == .replay) {
        try e.push(.{ .replay = .{ .load = true, .count = 12 } });
        for (0..2) |ctx| {
            const word: u8 = @intCast(config.thcon_sec0_reg3_base_address + ctx);
            try e.push(.{ .unpacr = .{ .flip_src = true, .multi_context_mode = true } });
            try e.push(.{ .rdcfg = .{ .cfg_index = word, .result_reg = config.gpr_tmp0 } });
            try e.push(.{ .adddmareg = .{ .left_reg = config.gpr_tile_size_a, .right_reg = config.gpr_tmp0, .result_reg = config.gpr_tmp0 } });
            try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
            try e.push(.{ .wrcfg = .{ .cfg_index = word, .input_reg = config.gpr_tmp0 } });
            try e.push(.{ .nop = .{} });
        }
    }
    try e.drain(config.mop_sync);
    const tile: encode.Instruction = if (stepping == .z)
        .{ .unpacr = .{ .flip_src = true, .multi_context_mode = true, .ch0_zinc = 1 } }
    else
        .{ .replay = .{ .count = 6 } };
    const second: encode.Instruction = if (stepping == .z) tile else .{ .replay = .{ .count = 6, .index = 6 } };
    try e.store(config.mopReg(1), 0);
    try e.store(config.mopReg(2), 0);
    try e.storeInstr(config.mopReg(3), tile);
    try e.store(config.mopReg(4), 0);
    try e.store(config.mopReg(5), 0);
    try e.store(config.mopReg(6), 0);
    try e.storeInstr(config.mopReg(7), second);
    try e.store(config.mopReg(8), 0);
}

/// The extra work of a timing run after a row of unpack.
fn rowProbe(e: *Emit) Error!void {
    for (0..e.probe.loads) |_| _ = try e.load(e.arg(), 0);
    for (0..e.probe.fences) |_| try e.fence();
    for (0..e.probe.pushes) |_| try e.push(.{ .dmanop = .{} });
}

/// One row of unpack: IN1 from the unit address `b1` and IN0 from `a1` in the context `ctx`.
/// With `release_wait` the context is free only when both unpackers have read their L1 input. Returns
/// the context of the next row.
pub fn unpackRow(e: *Emit, ctx: Value, b1: Value, a1: Value, columns: u32, release_wait: bool, stepping: Stepping) Error!Value {
    try e.pollBelow(config.semaphore(config.unpack_sync), config.unpack_context_limit);
    const step = try e.opi(.shl, ctx, 2);
    const sec0 = try e.index(try e.at(config.cfgReg(config.thcon_sec0_reg3_base_address)), step);
    const sec1 = try e.index(try e.at(config.cfgReg(config.thcon_sec1_reg3_base_address)), step);
    try e.storeAt(sec0, b1);
    try e.storeAt(sec1, a1);
    try e.store(config.semaphore(config.unpack_sync), 0);
    try e.push(.{ .stallwait = .{ .condition_mask = 0x400, .block_mask = 8 } });
    try e.push(.{ .unpacr = .{ .flip_src = true, .multi_context_mode = true, .which_unpacker = true } });
    const mop: encode.Mop = .{ .count1 = @intCast(columns - 1) };
    if (stepping == .z) {
        try e.push(.{ .mop = mop });
        try e.push(.{ .setadczw = .{ .z0 = true, .u0 = true } });
    } else try e.pushWord(try e.add(try e.op(.sub, try e.opi(.shl, ctx, 8), ctx), @as(u32, @bitCast(mop))));
    if (release_wait) try e.push(.{ .stallwait = .{ .condition_mask = 0x6, .block_mask = 2 } });
    try e.push(.{ .semget = .{ .semaphore_mask = 1 << config.unpack_sync } });
    const flipped = try e.opi(.bit_xor, ctx, 1);
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_unpack_context_offset };
    try e.pushWord(try e.add(try e.op(.add, try e.opi(.shl, flipped, 8), flipped), @as(u32, @bitCast(setc))));
    try rowProbe(e);
    return flipped;
}

const AddrMods = struct { section: u8, ab: u16, dst: u16 };

/// The math setup up to the first tile.
/// The matrix unit multiplies 5 bits of an IN1 mantissa with 7 bits of an IN0 mantissa in one pass.
pub const Fidelity = enum {
    lofi,
    /// A second pass with the next bits of IN1.
    hifi2,
    /// A second pass with the last bits of IN0. IN1 has at most 5 bits then, which MXFP4 values keep.
    full_in0,
    /// Four passes with the bits of both. An IN1 of 7 bits and an IN0 of 8 bits lose nothing.
    hifi4,

    fn phaseStep(self: Fidelity) u16 {
        return switch (self) {
            .lofi => 0,
            .hifi2, .hifi4 => 1,
            .full_in0 => 2,
        };
    }

    fn passes(self: Fidelity) u32 {
        return switch (self) {
            .lofi => 1,
            .hifi2, .full_in0 => 2,
            .hifi4 => 4,
        };
    }
};

/// Loads the multiply sequence of a tile into the entries 16 to 31 of the replay buffer.
pub fn mvmulReplay(e: *Emit, two_passes: bool) Error!void {
    try e.push(.{ .replay = .{ .load = true, .count = 16, .index = 16 } });
    const steps = [_]u3{ 1, 2, 1, 4, 1, 2, 1, 5 };
    for (steps) |s| {
        try e.push(.{ .mvmul = .{} });
        try e.push(.{ .mvmul = .{ .addr_mod = s, .flip_srca = s == 5 and !two_passes } });
    }
}

pub fn mathSetup(e: *Emit, fidelity: Fidelity, flip: bool, wide: bool) Error!void {
    const two_passes = fidelity != .lofi;
    const mods = [_]AddrMods{
        .{ .section = 0, .ab = 0x800, .dst = 0x8 },
        .{ .section = 5, .ab = 0xc0c0, .dst = 0xc00 | fidelity.phaseStep() << 13 },
        .{ .section = 1, .ab = if (flip) 0x4020 else 0x4010, .dst = 0x8 },
        .{ .section = 2, .ab = 0x6040, .dst = 0x8 },
        .{ .section = 4, .ab = if (flip) 0x7050 else 0x7060, .dst = 0x400 },
    };
    for (mods) |m| {
        try e.push(.{ .setc16 = .{ .new_value = m.ab, .cfg_index = config.addrModAb(m.section) } });
        try e.push(.{ .setc16 = .{ .new_value = m.dst, .cfg_index = config.addrModDst(m.section) } });
        try e.push(.{ .setc16 = .{ .cfg_index = config.addrModBias(m.section) } });
    }
    try mvmulReplay(e, two_passes);
    const nop: encode.Instruction = .{ .nop = .{} };
    const replay: encode.Instruction = .{ .replay = .{ .count = 16, .index = 16 } };
    try e.drain(config.mop_sync);
    try e.store(config.mopReg(0), 1);
    try e.store(config.mopReg(1), fidelity.passes());
    try e.storeInstr(config.mopReg(2), nop);
    try e.storeInstr(config.mopReg(3), if (two_passes) .{ .setrwc = .{ .srca = true, .srcb = true, .dst = true, .fidelity = true, .flip_srca = true } } else nop);
    try e.storeInstr(config.mopReg(4), nop);
    try e.storeInstr(config.mopReg(5), replay);
    try e.storeInstr(config.mopReg(6), nop);
    try e.storeInstr(config.mopReg(7), replay);
    try e.storeInstr(config.mopReg(8), replay);
    const rwc: encode.Setrwc = .{ .srca = true, .srcb = true, .dst = true, .fidelity = true };
    try e.push(.{ .setrwc = rwc });
    try e.drain(config.tensix_sync);
    try e.pollBelow(config.semaphore(config.math_pack), 1);
    try e.push(.{ .seminit = .{ .semaphore_mask = 1 << config.math_pack, .new_max = 2 } });
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_dest_target_math_offset } });
    try e.rmw(config.dest_access_cfg_zeroacc_absolute_tile_mode, 0);
    try e.push(.{ .stallwait = .{ .condition_mask = 0x10, .block_mask = 0x80 } });
    try e.rmw(config.alu_acc_ctrl_int8_math_enabled, 0);
    try e.rmw(config.alu_acc_ctrl_fp32_enabled, @intFromBool(wide));
    try e.rmw(config.alu_acc_ctrl_sfpu_fp32_enabled, @intFromBool(wide));
}

/// The wait for a free half of Dst at the start of a block.
pub fn mathStart(e: *Emit) Error!void {
    try e.push(.{ .semwait = .{ .condition_mask = 2, .semaphore_mask = 1 << config.math_pack, .block_mask = 0x142 } });
}

/// One tile of math: a multiply for each column in the half `half` of Dst.
pub fn mathTile(e: *Emit, half: Value, columns: u32) Error!void {
    const base = try e.opi(.mul, half, 0x200);
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_dest_target_math_offset };
    for (0..columns) |col| {
        try e.pushWord(try e.add(base, @as(u32, @bitCast(setc)) + 0x40 * col));
        if (e.probe.no_math) try e.push(.{ .mvmul = .{ .flip_srca = true } }) else try e.push(.{ .mop = .{ .template = true } });
    }
    try e.push(.{ .setrwc = .{ .srca = true, .srcb = true, .dst = true, .fidelity = true, .flip_srcb = true } });
    for (0..e.probe.math_nops) |_| try e.push(.{ .nop = .{} });
}

/// The end of a block of math. Returns the other half.
pub fn mathEnd(e: *Emit, half: Value) Error!Value {
    try e.push(.{ .stallwait = .{ .condition_mask = 0x810, .block_mask = 2 } });
    try e.push(.{ .sempost = .{ .semaphore_mask = 1 << config.math_pack } });
    try e.push(.{ .stallwait = .{ .condition_mask = 0x810, .block_mask = 0x80 } });
    const flipped = try e.opi(.bit_xor, half, 1);
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_dest_target_math_offset };
    try e.pushWord(try e.add(try e.opi(.mul, flipped, 0x200), @as(u32, @bitCast(setc))));
    return flipped;
}

/// The pack setup up to the first block.
pub fn packSetup(e: *Emit, wide: bool) Error!void {
    // The strides of Dst are in bytes.
    const width: u16 = if (wide) 4 else 2;
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 0x38 } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 0x39, .new_value = 0x10 * width } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 0x3a, .new_value = 0x100 * width } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 0x3b, .new_value = 0x400 * width } });
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.addrModAb(0), .input_reg = 28 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.addrModAb(1), .input_reg = 29 } });
    try e.push(.{ .nop = .{} });
    try e.push(.{ .nop = .{} });
    try e.push(.{ .atgetm = .{} });
    try e.rmw(config.thcon_sec0_reg1_pac_lf8_4b_exp, 0);
    try e.rmw(config.alu_format_spec_reg2_dstacc, if (wide) 0 else 5);
    try e.rmw(config.stacc_relu, 0);
    try e.push(.{ .atrelm = .{} });
    try e.rmw(config.thcon_sec0_reg1_exp_threshold_en, 0);
    try e.rmw(config.thcon_sec0_reg1_exp_threshold, 0);
    try e.store(config.cfgReg(config.thcon_sec0_reg1_row_start_section_size), 0x40000);
    try e.store(config.cfgReg(config.thcon_sec0_reg1_format), if (wide) 0x51 else 0x551);
    try e.push(.{ .stallwait = .{ .condition_mask = 8, .block_mask = 0x80 } });
    try e.rmw(config.thcon_sec0_reg1_disable_pack_zero_flags, 0);
    try e.rmw(config.thcon_sec0_reg1_pack_l1_acc, 0);
    try e.store(config.cfgReg(config.pck_dest_rd_ctrl), @intFromBool(wide));
    try e.store(config.gprReg(config.gpr_exp_section_size), 0x40000);
    try e.read(config.gprReg(config.gpr_exp_section_size));
    try e.store(config.cfgReg(config.pack_counters_sec0), 0x1000);
    try e.store(config.cfgReg(config.pck_edge_offset_sec0_mask), 0xffff);
    try e.store(config.cfgReg(config.tile_row_set_mapping_0), 0);
    try e.store(config.gprReg(config.gpr_tile_header), 0x80);
    try e.store(config.gprReg(config.gpr_tile_header + 1), 0);
    try e.store(config.gprReg(config.gpr_tile_header + 2), 0);
    try e.store(config.gprReg(config.gpr_tile_header + 3), 0);
    try e.read(config.gprReg(config.gpr_tile_header + 3));
    try e.push(.{ .setadcxx = .{ .x1_val = 0xf, .pk = true } });
    try e.push(.{ .setc16 = .{ .new_value = 0x104, .cfg_index = config.addrModPack(0) } });
    try e.push(.{ .setc16 = .{ .new_value = 0x2820, .cfg_index = config.addrModPack(1) } });
    try e.push(.{ .setc16 = .{ .new_value = 0x1120, .cfg_index = config.addrModPack(2) } });
    try e.drain(config.mop_sync);
    const nop: encode.Instruction = .{ .nop = .{} };
    try e.store(config.mopReg(0), 4);
    try e.store(config.mopReg(1), 4);
    try e.storeInstr(config.mopReg(2), nop);
    try e.storeInstr(config.mopReg(3), nop);
    try e.storeInstr(config.mopReg(4), nop);
    try e.storeInstr(config.mopReg(5), .{ .pacr = .{} });
    try e.storeInstr(config.mopReg(6), nop);
    try e.storeInstr(config.mopReg(7), .{ .pacr = .{ .last = true, .addr_mod = 1 } });
    try e.storeInstr(config.mopReg(8), .{ .pacr = .{ .addr_mod = 2 } });
    try e.drain(config.tensix_sync);
    try e.push(.{ .stallwait = .{ .condition_mask = 8, .block_mask = 0x21 } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * config.gpr_dest_offset_lo } });
    try e.push(.{ .setdmareg_immediate = .{ .result_half_reg = 2 * config.gpr_dest_offset_hi, .new_value = 0x200 } });
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
    const select: encode.Wrcfg = .{ .cfg_index = config.dest_target_pack_sec0, .is128_bit = true };
    try e.push(.{ .wrcfg = .{ .cfg_index = select.cfg_index, .is128_bit = true, .input_reg = config.gpr_dest_offset_lo } });
    try e.push(.{ .dmanop = .{} });
    try e.push(.{ .dmanop = .{} });
    try e.push(.{ .setadcxy = .{ .x0 = true, .y0 = true, .y1 = true, .pk = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .pk = true } });
}

/// One block of pack: `columns` tiles from the half `half` of Dst to the unit address `at`.
/// Returns the other half.
pub fn packBlock(e: *Emit, half: Value, at: Value, columns: u32, wide: bool) Error!Value {
    try e.push(.{ .semwait = .{ .condition_mask = 1, .semaphore_mask = 1 << config.math_pack, .block_mask = 1 } });
    const lo: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * config.gpr_output_addr };
    const hi: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * config.gpr_output_addr + 1 };
    const written = if (e.probe.pack_cols == 0) columns else @min(columns, @as(u32, e.probe.pack_cols));
    for (0..written) |col| {
        const dest = try e.add(at, in0_tile_units * col);
        try e.push(.{ .setadc = .{ .new_value = @intCast(col), .xyzw = 3, .pk = true } });
        const low = try e.opi(.shl, try e.opi(.bit_and, dest, 0xffff), 8);
        const high = try e.opi(.shr, dest, 16);
        try e.pushWord(try e.add(low, @as(u32, @bitCast(lo))));
        try e.pushWord(try e.add(try e.opi(.shl, try e.opi(.bit_or, high, 0x8000), 8), @as(u32, @bitCast(hi))));
        try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x80 } });
        try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg1_l1_dest_addr, .input_reg = config.gpr_output_addr } });
        try e.pushWord(try e.add(try e.opi(.shl, high, 8), @as(u32, @bitCast(hi))));
        try e.push(.{ .dmanop = .{} });
        try e.push(.{ .mop = .{ .template = true } });
        try e.push(.{ .setadczw = .{ .z0 = true, .z1 = true, .pk = true } });
    }
    try e.push(.{ .stallwait = .{ .condition_mask = 8, .block_mask = 0x40 } });
    const zero_half: encode.Zeroacc = .{ .addr_mod = 1, .use_dst32b = wide, .mode = 2 };
    try e.pushWord(try e.add(half, @as(u32, @bitCast(zero_half))));
    try e.push(.{ .semget = .{ .semaphore_mask = 1 << config.math_pack } });
    const flipped = try e.opi(.bit_xor, half, 1);
    const select: encode.Wrcfg = .{ .cfg_index = config.dest_target_pack_sec0, .is128_bit = true };
    const reg = try e.opi(.shl, try e.opi(.mul, try e.add(flipped, 1), 4), 16);
    try e.pushWord(try e.add(reg, @as(u32, @bitCast(select))));
    try e.push(.{ .dmanop = .{} });
    try e.push(.{ .dmanop = .{} });
    for (0..e.probe.pack_nops) |_| try e.push(.{ .nop = .{} });
    return flipped;
}

pub const Core = struct {
    base: u32,
    limit: u32,
    stack_top: u32,
};

/// Builds the program `body` of one core as a function and compiles it to an image.
pub fn image(
    allocator: std.mem.Allocator,
    comptime O: type,
    o: O,
    comptime body: fn (*Emit, O) Error!void,
    core: Core,
    args: u32,
    done: ?u32,
) firmware.Error!firmware.Image {
    return imageParts(allocator, O, o, &.{.{ .name = "main", .body = body }}, core, args, done);
}

pub fn Part(comptime O: type) type {
    return struct { name: []const u8, body: *const fn (*Emit, O) Error!void };
}

/// Builds one function for each part and compiles them to one image. The first part is the
/// entry. A part calls another one by its name with the pointer to the arguments. A function
/// that is longer than 4 KiB gets wrong call sites from the compiler, so each part stays below it.
pub fn imageParts(
    allocator: std.mem.Allocator,
    comptime O: type,
    o: O,
    parts: []const Part(O),
    core: Core,
    args: u32,
    done: ?u32,
) firmware.Error!firmware.Image {
    const funcs = try allocator.alloc(ir.function.Function, parts.len);
    defer allocator.free(funcs);
    var made: usize = 0;
    defer for (funcs[0..made]) |*f| f.deinit();
    var module: link.Module = .{ .model = mm.modelFor(.@"tt-blackhole") };
    defer module.deinit(allocator);
    for (parts, funcs) |part, *f| {
        f.* = ir.function.Function.init(allocator);
        made += 1;
        var e = try Emit.init(f);
        try part.body(&e, o);
        try module.addFunction(allocator, part.name, f);
    }
    return firmware.build(allocator, &module, parts[0].name, .{
        .base = core.base,
        .limit = core.limit,
        .stack_top = core.stack_top,
        .args = args,
        .done = done,
    });
}

/// Returns when the packers have written the tiles of the thread to L1.
pub fn packLanded(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = 8, .block_mask = 2 } });
    try e.push(.{ .sempost = .{ .semaphore_mask = 1 << config.pack_landed } });
    try e.pollSet(try e.at(config.semaphore(config.pack_landed)));
    try e.store(config.semaphore(config.pack_landed), 1);
}

/// A block that jumps to `target` with `args`. A branch that must carry values goes through it.
pub fn hop(e: *Emit, target: Block, args: []const Value) Error!Block {
    const via = try e.newBlock(0);
    const here = e.b;
    e.b = via;
    try e.jump(target, args);
    e.b = here;
    return via;
}
