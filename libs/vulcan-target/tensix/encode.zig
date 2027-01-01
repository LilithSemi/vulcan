//! The instruction words of the Tensix coprocessor in a Tenstorrent Blackhole tile.
//!
//! Each type is one 32 bit word with its fields at their hardware positions, so a value is the
//! encoding: `@bitCast` gives the word. A control core sends a word with a store to `push_address`.
//! Field positions come from the encoding diagrams of tt-isa-documentation.

const std = @import("std");

/// A store of a word to this address sends it to the core's own Tensix thread.
pub const push_address: u32 = 0xffe4_0000;

pub const Mop = packed struct(u32) {
    mask_lo: u16 = 0,
    count1: u7 = 0,
    template: bool = false,
    opcode: enum(u8) { mop = 0x01 } = .mop,
};

pub const MopCfg = packed struct(u32) {
    mask_hi: u16 = 0,
    _16: u8 = 0,
    opcode: enum(u8) { mop_cfg = 0x03 } = .mop_cfg,
};

pub const Nop = packed struct(u32) {
    _0: u24 = 0,
    opcode: enum(u8) { nop = 0x02 } = .nop,
};

pub const Dmanop = packed struct(u32) {
    _0: u24 = 0,
    opcode: enum(u8) { dmanop = 0x60 } = .dmanop,
};

pub const Replay = packed struct(u32) {
    load: bool = false,
    exec: bool = false,
    _2: u2 = 0,
    count: u6 = 0,
    _10: u4 = 0,
    index: u5 = 0,
    _19: u5 = 0,
    opcode: enum(u8) { replay = 0x04 } = .replay,
};

pub const Mvmul = packed struct(u32) {
    dst_row: u10 = 0,
    _10: u4 = 0,
    addr_mod: u3 = 0,
    _17: u2 = 0,
    broadcast_srcb_row: bool = false,
    _20: u2 = 0,
    flip_srca: bool = false,
    flip_srcb: bool = false,
    opcode: enum(u8) { mvmul = 0x26 } = .mvmul,
};

pub const Setrwc = packed struct(u32) {
    srca: bool = false,
    srcb: bool = false,
    dst: bool = false,
    fidelity: bool = false,
    _4: u2 = 0,
    srca_val: u4 = 0,
    srcb_val: u4 = 0,
    dst_val: u4 = 0,
    srca_cr: bool = false,
    srcb_cr: bool = false,
    dst_cr: bool = false,
    dst_c_to_cr: bool = false,
    flip_srca: bool = false,
    flip_srcb: bool = false,
    opcode: enum(u8) { setrwc = 0x37 } = .setrwc,
};

pub const Stallwait = packed struct(u32) {
    condition_mask: u13 = 0,
    _13: u2 = 0,
    block_mask: u9 = 0,
    opcode: enum(u8) { stallwait = 0xa2 } = .stallwait,
};

pub const Seminit = packed struct(u32) {
    _0: u2 = 0,
    semaphore_mask: u8 = 0,
    _10: u6 = 0,
    new_value: u4 = 0,
    new_max: u4 = 0,
    opcode: enum(u8) { seminit = 0xa3 } = .seminit,
};

pub const Sempost = packed struct(u32) {
    _0: u2 = 0,
    semaphore_mask: u8 = 0,
    _10: u14 = 0,
    opcode: enum(u8) { sempost = 0xa4 } = .sempost,
};

pub const Semget = packed struct(u32) {
    _0: u2 = 0,
    semaphore_mask: u8 = 0,
    _10: u14 = 0,
    opcode: enum(u8) { semget = 0xa5 } = .semget,
};

pub const Semwait = packed struct(u32) {
    condition_mask: u2 = 0,
    semaphore_mask: u8 = 0,
    _10: u5 = 0,
    block_mask: u9 = 0,
    opcode: enum(u8) { semwait = 0xa6 } = .semwait,
};

pub const Setc16 = packed struct(u32) {
    new_value: u16 = 0,
    cfg_index: u8 = 0,
    opcode: enum(u8) { setc16 = 0xb2 } = .setc16,
};

pub const Wrcfg = packed struct(u32) {
    cfg_index: u11 = 0,
    _11: u4 = 0,
    is128_bit: bool = false,
    input_reg: u6 = 0,
    _22: u2 = 0,
    opcode: enum(u8) { wrcfg = 0xb0 } = .wrcfg,
};

pub const Rdcfg = packed struct(u32) {
    cfg_index: u11 = 0,
    _11: u5 = 0,
    result_reg: u6 = 0,
    _22: u2 = 0,
    opcode: enum(u8) { rdcfg = 0xb1 } = .rdcfg,
};

pub const Rmwcib = packed struct(u32) {
    index4: u8 = 0,
    new_value: u8 = 0,
    mask: u8 = 0,
    /// 0xb3 to 0xb6 select byte 0 to 3 of the register.
    opcode: enum(u8) { byte0 = 0xb3, byte1 = 0xb4, byte2 = 0xb5, byte3 = 0xb6 } = .byte0,
};

pub const SetdmaregImmediate = packed struct(u32) {
    result_half_reg: u7 = 0,
    _7: u1 = 0,
    new_value: u16 = 0,
    opcode: enum(u8) { setdmareg = 0x45 } = .setdmareg,
};

pub const SetdmaregSpecial = packed struct(u32) {
    result_half_reg: u7 = 0,
    _7: u1 = 1,
    input_half_reg: u3 = 0,
    input_source: u4 = 0,
    which_packers: u4 = 0,
    _19: u3 = 0,
    result_size: u2 = 0,
    opcode: enum(u8) { setdmareg = 0x45 } = .setdmareg,
};

pub const Adddmareg = packed struct(u32) {
    left_reg: u6 = 0,
    right_reg: u6 = 0,
    result_reg: u6 = 0,
    _18: u5 = 0,
    _23: u1 = 0,
    opcode: enum(u8) { adddmareg = 0x58 } = .adddmareg,
};

pub const Setadc = packed struct(u32) {
    new_value: u18 = 0,
    xyzw: u2 = 0,
    channel: bool = false,
    u0: bool = false,
    u1: bool = false,
    pk: bool = false,
    opcode: enum(u8) { setadc = 0x50 } = .setadc,
};

pub const Setadcxx = packed struct(u32) {
    x0_val: u10 = 0,
    x1_val: u10 = 0,
    _20: u1 = 0,
    u0: bool = false,
    u1: bool = false,
    pk: bool = false,
    opcode: enum(u8) { setadcxx = 0x5e } = .setadcxx,
};

pub const Setadcxy = packed struct(u32) {
    x0: bool = false,
    y0: bool = false,
    x1: bool = false,
    y1: bool = false,
    _4: u2 = 0,
    x0_val: u3 = 0,
    y0_val: u3 = 0,
    x1_val: u3 = 0,
    y1_val: u3 = 0,
    thread_override: u2 = 0,
    _20: u1 = 0,
    u0: bool = false,
    u1: bool = false,
    pk: bool = false,
    opcode: enum(u8) { setadcxy = 0x51 } = .setadcxy,
};

pub const Setadczw = packed struct(u32) {
    z0: bool = false,
    w0: bool = false,
    z1: bool = false,
    w1: bool = false,
    _4: u2 = 0,
    z0_val: u3 = 0,
    w0_val: u3 = 0,
    z1_val: u3 = 0,
    w1_val: u3 = 0,
    thread_override: u2 = 0,
    _20: u1 = 0,
    u0: bool = false,
    u1: bool = false,
    pk: bool = false,
    opcode: enum(u8) { setadczw = 0x54 } = .setadczw,
};

pub const Unpacr = packed struct(u32) {
    _0: u1 = 1,
    _1: u1 = 0,
    row_search: bool = false,
    use_context_counter: bool = false,
    all_datums_are_zero: bool = false,
    _5: u1 = 0,
    flip_src: bool = false,
    multi_context_mode: bool = false,
    context_adc: u2 = 0,
    context_number: u3 = 0,
    _13: u1 = 0,
    _14: u1 = 0,
    ch0_zinc: u2 = 0,
    ch0_yinc: u2 = 0,
    ch1_zinc: u2 = 0,
    ch1_yinc: u2 = 0,
    which_unpacker: bool = false,
    opcode: enum(u8) { unpacr = 0x42 } = .unpacr,
};

pub const Pacr = packed struct(u32) {
    last: bool = false,
    flush: bool = false,
    ctxt_ctrl: u2 = 0,
    concat: bool = false,
    _5: u2 = 0,
    ovrd_thread_id: bool = false,
    read_intf_sel: u4 = 0,
    zero_write: bool = false,
    addr_cnt_context: u2 = 0,
    addr_mod: u2 = 0,
    dst_access_mode: bool = false,
    row_pad_zero: u3 = 0,
    cfg_context: u2 = 0,
    _23: u1 = 0,
    opcode: enum(u8) { pacr = 0x41 } = .pacr,
};

pub const Zeroacc = packed struct(u32) {
    imm10: u10 = 0,
    _10: u4 = 0,
    addr_mod: u3 = 0,
    revert: bool = false,
    use_dst32b: bool = false,
    mode: u3 = 0,
    _22: u2 = 0,
    opcode: enum(u8) { zeroacc = 0x10 } = .zeroacc,
};

pub const Atgetm = packed struct(u32) {
    index: u16 = 0,
    _16: u8 = 0,
    opcode: enum(u8) { atgetm = 0xa0 } = .atgetm,
};

pub const Atrelm = packed struct(u32) {
    index: u16 = 0,
    _16: u8 = 0,
    opcode: enum(u8) { atrelm = 0xa1 } = .atrelm,
};

pub const Sfpload = packed struct(u32) {
    imm10: u10 = 0,
    _10: u3 = 0,
    addr_mod: u3 = 0,
    mod0: u4 = 0,
    vd: u4 = 0,
    opcode: enum(u8) { sfpload = 0x70 } = .sfpload,
};

pub const Sfploadi = packed struct(u32) {
    imm16: u16 = 0,
    mod0: u4 = 0,
    vd: u4 = 0,
    opcode: enum(u8) { sfploadi = 0x71 } = .sfploadi,
};

pub const Sfpstore = packed struct(u32) {
    imm10: u10 = 0,
    _10: u3 = 0,
    addr_mod: u3 = 0,
    mod0: u4 = 0,
    vd: u4 = 0,
    opcode: enum(u8) { sfpstore = 0x72 } = .sfpstore,
};

pub const Sfpmad = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    vb: u4 = 0,
    va: u4 = 0,
    _20: u4 = 0,
    opcode: enum(u8) { sfpmad = 0x84 } = .sfpmad,
};

pub const Sfpsetcc = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    imm1: bool = false,
    _13: u11 = 0,
    opcode: enum(u8) { sfpsetcc = 0x7b } = .sfpsetcc,
};

pub const Sfpencc = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    _8: u4 = 0,
    imm2: u2 = 0,
    _14: u10 = 0,
    opcode: enum(u8) { sfpencc = 0x8a } = .sfpencc,
};

pub const Sfpmov = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    _12: u12 = 0,
    opcode: enum(u8) { sfpmov = 0x7c } = .sfpmov,
};

pub const Sfpswap = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    _12: u12 = 0,
    opcode: enum(u8) { sfpswap = 0x92 } = .sfpswap,
};

pub const Sfpnop = packed struct(u32) {
    _0: u24 = 0,
    opcode: enum(u8) { sfpnop = 0x8f } = .sfpnop,
};

pub const Sfpshft = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    imm12: i12 = 0,
    opcode: enum(u8) { sfpshft = 0x7a } = .sfpshft,
};

pub const Sfpiadd = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    imm12: i12 = 0,
    opcode: enum(u8) { sfpiadd = 0x79 } = .sfpiadd,
};

pub const Sfpshft2 = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    vb: u4 = 0,
    _16: u8 = 0,
    opcode: enum(u8) { sfpshft2 = 0x94 } = .sfpshft2,
};

pub const Sfpstochrnd = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    vb: u4 = 0,
    imm5: u5 = 0,
    rounding: enum(u2) { nearest, stochastic, zero, _ } = .nearest,
    _23: u1 = 0,
    opcode: enum(u8) { sfpstochrnd = 0x8e } = .sfpstochrnd,
};

pub const Sfparecip = packed struct(u32) {
    mod1: u4 = 0,
    vd: u4 = 0,
    vc: u4 = 0,
    vb: u4 = 0,
    _16: u8 = 0,
    opcode: enum(u8) { sfparecip = 0x99 } = .sfparecip,
};

/// One decoded word.
pub const Instruction = union(enum) {
    mop: Mop,
    mop_cfg: MopCfg,
    nop: Nop,
    dmanop: Dmanop,
    replay: Replay,
    mvmul: Mvmul,
    setrwc: Setrwc,
    stallwait: Stallwait,
    seminit: Seminit,
    sempost: Sempost,
    semget: Semget,
    semwait: Semwait,
    setc16: Setc16,
    wrcfg: Wrcfg,
    rdcfg: Rdcfg,
    rmwcib: Rmwcib,
    setdmareg_immediate: SetdmaregImmediate,
    setdmareg_special: SetdmaregSpecial,
    adddmareg: Adddmareg,
    setadc: Setadc,
    setadcxx: Setadcxx,
    setadcxy: Setadcxy,
    setadczw: Setadczw,
    unpacr: Unpacr,
    pacr: Pacr,
    zeroacc: Zeroacc,
    atgetm: Atgetm,
    atrelm: Atrelm,
    sfpload: Sfpload,
    sfploadi: Sfploadi,
    sfpstore: Sfpstore,
    sfpmad: Sfpmad,
    sfpsetcc: Sfpsetcc,
    sfpencc: Sfpencc,
    sfpmov: Sfpmov,
    sfpswap: Sfpswap,
    sfpnop: Sfpnop,
    sfpshft: Sfpshft,
    sfpiadd: Sfpiadd,
    sfpshft2: Sfpshft2,
    sfpstochrnd: Sfpstochrnd,
    sfparecip: Sfparecip,

    pub fn word(self: Instruction) u32 {
        return switch (self) {
            inline else => |i| @bitCast(i),
        };
    }

    /// Null for a word that no type here describes, or one with a reserved bit set.
    pub fn decode(w: u32) ?Instruction {
        const info = @typeInfo(Instruction).@"union";
        inline for (info.field_names, info.field_types) |name, T| {
            if (matches(T, w)) return @unionInit(Instruction, name, @bitCast(w));
        }
        return null;
    }
};

/// The opcode belongs to the type and every reserved bit has its fixed value.
fn matches(comptime T: type, w: u32) bool {
    if (std.enums.fromInt(@FieldType(T, "opcode"), w >> 24) == null) return false;
    const fixed: u32 = @bitCast(T{});
    return (w ^ fixed) & (comptime reservedMask(T)) == 0;
}

fn reservedMask(comptime T: type) u32 {
    const info = @typeInfo(T).@"struct";
    var mask: u32 = 0;
    for (info.field_names, info.field_types) |name, F| {
        if (name[0] == '_') mask |= ((1 << @bitSizeOf(F)) - 1) << @bitOffsetOf(T, name);
    }
    return mask;
}

fn expectWord(want: u32, instruction: anytype) !void {
    try std.testing.expectEqual(want, @as(u32, @bitCast(instruction)));
    const decoded = Instruction.decode(want) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(want, decoded.word());
    const info = @typeInfo(Instruction).@"union";
    inline for (info.field_names, info.field_types) |name, T| {
        if (T == @TypeOf(instruction)) try std.testing.expectEqualStrings(name, @tagName(decoded));
    }
}

test "each field sits at its documented position with its documented width" {
    try expectWord(0x01000000, Mop{});
    try expectWord(0x0100ffff, Mop{ .mask_lo = 65535 });
    try expectWord(0x017f0000, Mop{ .count1 = 127 });
    try expectWord(0x01800000, Mop{ .template = true });
    try expectWord(0x03000000, MopCfg{});
    try expectWord(0x0300ffff, MopCfg{ .mask_hi = 65535 });
    try expectWord(0x02000000, Nop{});
    try expectWord(0x60000000, Dmanop{});
    try expectWord(0x04000000, Replay{});
    try expectWord(0x04000001, Replay{ .load = true });
    try expectWord(0x04000002, Replay{ .exec = true });
    try expectWord(0x040003f0, Replay{ .count = 63 });
    try expectWord(0x0407c000, Replay{ .index = 31 });
    try expectWord(0x26000000, Mvmul{});
    try expectWord(0x260003ff, Mvmul{ .dst_row = 1023 });
    try expectWord(0x2601c000, Mvmul{ .addr_mod = 7 });
    try expectWord(0x26080000, Mvmul{ .broadcast_srcb_row = true });
    try expectWord(0x26400000, Mvmul{ .flip_srca = true });
    try expectWord(0x26800000, Mvmul{ .flip_srcb = true });
    try expectWord(0x37000000, Setrwc{});
    try expectWord(0x37000001, Setrwc{ .srca = true });
    try expectWord(0x37000002, Setrwc{ .srcb = true });
    try expectWord(0x37000004, Setrwc{ .dst = true });
    try expectWord(0x37000008, Setrwc{ .fidelity = true });
    try expectWord(0x370003c0, Setrwc{ .srca_val = 15 });
    try expectWord(0x37003c00, Setrwc{ .srcb_val = 15 });
    try expectWord(0x3703c000, Setrwc{ .dst_val = 15 });
    try expectWord(0x37040000, Setrwc{ .srca_cr = true });
    try expectWord(0x37080000, Setrwc{ .srcb_cr = true });
    try expectWord(0x37100000, Setrwc{ .dst_cr = true });
    try expectWord(0x37200000, Setrwc{ .dst_c_to_cr = true });
    try expectWord(0x37400000, Setrwc{ .flip_srca = true });
    try expectWord(0x37800000, Setrwc{ .flip_srcb = true });
    try expectWord(0xa2000000, Stallwait{});
    try expectWord(0xa2001fff, Stallwait{ .condition_mask = 8191 });
    try expectWord(0xa2ff8000, Stallwait{ .block_mask = 511 });
    try expectWord(0xa3000000, Seminit{});
    try expectWord(0xa30003fc, Seminit{ .semaphore_mask = 255 });
    try expectWord(0xa30f0000, Seminit{ .new_value = 15 });
    try expectWord(0xa3f00000, Seminit{ .new_max = 15 });
    try expectWord(0xa4000000, Sempost{});
    try expectWord(0xa40003fc, Sempost{ .semaphore_mask = 255 });
    try expectWord(0xa5000000, Semget{});
    try expectWord(0xa50003fc, Semget{ .semaphore_mask = 255 });
    try expectWord(0xa6000000, Semwait{});
    try expectWord(0xa6000003, Semwait{ .condition_mask = 3 });
    try expectWord(0xa60003fc, Semwait{ .semaphore_mask = 255 });
    try expectWord(0xa6ff8000, Semwait{ .block_mask = 511 });
    try expectWord(0xb2000000, Setc16{});
    try expectWord(0xb200ffff, Setc16{ .new_value = 65535 });
    try expectWord(0xb2ff0000, Setc16{ .cfg_index = 255 });
    try expectWord(0xb0000000, Wrcfg{});
    try expectWord(0xb00007ff, Wrcfg{ .cfg_index = 2047 });
    try expectWord(0xb0008000, Wrcfg{ .is128_bit = true });
    try expectWord(0xb03f0000, Wrcfg{ .input_reg = 63 });
    try expectWord(0xb1000000, Rdcfg{});
    try expectWord(0xb10007ff, Rdcfg{ .cfg_index = 2047 });
    try expectWord(0xb13f0000, Rdcfg{ .result_reg = 63 });
    try expectWord(0xb3000000, Rmwcib{});
    try expectWord(0xb30000ff, Rmwcib{ .index4 = 255 });
    try expectWord(0xb300ff00, Rmwcib{ .new_value = 255 });
    try expectWord(0xb3ff0000, Rmwcib{ .mask = 255 });
    try expectWord(0x45000000, SetdmaregImmediate{});
    try expectWord(0x4500007f, SetdmaregImmediate{ .result_half_reg = 127 });
    try expectWord(0x45ffff00, SetdmaregImmediate{ .new_value = 65535 });
    try expectWord(0x45000080, SetdmaregSpecial{});
    try expectWord(0x450000ff, SetdmaregSpecial{ .result_half_reg = 127 });
    try expectWord(0x45000780, SetdmaregSpecial{ .input_half_reg = 7 });
    try expectWord(0x45007880, SetdmaregSpecial{ .input_source = 15 });
    try expectWord(0x45078080, SetdmaregSpecial{ .which_packers = 15 });
    try expectWord(0x45c00080, SetdmaregSpecial{ .result_size = 3 });
    try expectWord(0x58000000, Adddmareg{});
    try expectWord(0x5800003f, Adddmareg{ .left_reg = 63 });
    try expectWord(0x58000fc0, Adddmareg{ .right_reg = 63 });
    try expectWord(0x5803f000, Adddmareg{ .result_reg = 63 });
    try expectWord(0x50000000, Setadc{});
    try expectWord(0x5003ffff, Setadc{ .new_value = 262143 });
    try expectWord(0x500c0000, Setadc{ .xyzw = 3 });
    try expectWord(0x50100000, Setadc{ .channel = true });
    try expectWord(0x50200000, Setadc{ .u0 = true });
    try expectWord(0x50400000, Setadc{ .u1 = true });
    try expectWord(0x50800000, Setadc{ .pk = true });
    try expectWord(0x5e000000, Setadcxx{});
    try expectWord(0x5e0003ff, Setadcxx{ .x0_val = 1023 });
    try expectWord(0x5e0ffc00, Setadcxx{ .x1_val = 1023 });
    try expectWord(0x5e200000, Setadcxx{ .u0 = true });
    try expectWord(0x5e400000, Setadcxx{ .u1 = true });
    try expectWord(0x5e800000, Setadcxx{ .pk = true });
    try expectWord(0x51000000, Setadcxy{});
    try expectWord(0x51000001, Setadcxy{ .x0 = true });
    try expectWord(0x51000002, Setadcxy{ .y0 = true });
    try expectWord(0x51000004, Setadcxy{ .x1 = true });
    try expectWord(0x51000008, Setadcxy{ .y1 = true });
    try expectWord(0x510001c0, Setadcxy{ .x0_val = 7 });
    try expectWord(0x51000e00, Setadcxy{ .y0_val = 7 });
    try expectWord(0x51007000, Setadcxy{ .x1_val = 7 });
    try expectWord(0x51038000, Setadcxy{ .y1_val = 7 });
    try expectWord(0x510c0000, Setadcxy{ .thread_override = 3 });
    try expectWord(0x51200000, Setadcxy{ .u0 = true });
    try expectWord(0x51400000, Setadcxy{ .u1 = true });
    try expectWord(0x51800000, Setadcxy{ .pk = true });
    try expectWord(0x54000000, Setadczw{});
    try expectWord(0x54000001, Setadczw{ .z0 = true });
    try expectWord(0x54000002, Setadczw{ .w0 = true });
    try expectWord(0x54000004, Setadczw{ .z1 = true });
    try expectWord(0x54000008, Setadczw{ .w1 = true });
    try expectWord(0x540001c0, Setadczw{ .z0_val = 7 });
    try expectWord(0x54000e00, Setadczw{ .w0_val = 7 });
    try expectWord(0x54007000, Setadczw{ .z1_val = 7 });
    try expectWord(0x54038000, Setadczw{ .w1_val = 7 });
    try expectWord(0x540c0000, Setadczw{ .thread_override = 3 });
    try expectWord(0x54200000, Setadczw{ .u0 = true });
    try expectWord(0x54400000, Setadczw{ .u1 = true });
    try expectWord(0x54800000, Setadczw{ .pk = true });
    try expectWord(0x42000001, Unpacr{});
    try expectWord(0x42000005, Unpacr{ .row_search = true });
    try expectWord(0x42000009, Unpacr{ .use_context_counter = true });
    try expectWord(0x42000011, Unpacr{ .all_datums_are_zero = true });
    try expectWord(0x42000041, Unpacr{ .flip_src = true });
    try expectWord(0x42000081, Unpacr{ .multi_context_mode = true });
    try expectWord(0x42000301, Unpacr{ .context_adc = 3 });
    try expectWord(0x42001c01, Unpacr{ .context_number = 7 });
    try expectWord(0x42018001, Unpacr{ .ch0_zinc = 3 });
    try expectWord(0x42060001, Unpacr{ .ch0_yinc = 3 });
    try expectWord(0x42180001, Unpacr{ .ch1_zinc = 3 });
    try expectWord(0x42600001, Unpacr{ .ch1_yinc = 3 });
    try expectWord(0x42800001, Unpacr{ .which_unpacker = true });
    try expectWord(0x41000000, Pacr{});
    try expectWord(0x41000001, Pacr{ .last = true });
    try expectWord(0x41000002, Pacr{ .flush = true });
    try expectWord(0x4100000c, Pacr{ .ctxt_ctrl = 3 });
    try expectWord(0x41000010, Pacr{ .concat = true });
    try expectWord(0x41000080, Pacr{ .ovrd_thread_id = true });
    try expectWord(0x41000f00, Pacr{ .read_intf_sel = 15 });
    try expectWord(0x41001000, Pacr{ .zero_write = true });
    try expectWord(0x41006000, Pacr{ .addr_cnt_context = 3 });
    try expectWord(0x41018000, Pacr{ .addr_mod = 3 });
    try expectWord(0x41020000, Pacr{ .dst_access_mode = true });
    try expectWord(0x411c0000, Pacr{ .row_pad_zero = 7 });
    try expectWord(0x41600000, Pacr{ .cfg_context = 3 });
    try expectWord(0x10000000, Zeroacc{});
    try expectWord(0x100003ff, Zeroacc{ .imm10 = 1023 });
    try expectWord(0x1001c000, Zeroacc{ .addr_mod = 7 });
    try expectWord(0x10020000, Zeroacc{ .revert = true });
    try expectWord(0x10040000, Zeroacc{ .use_dst32b = true });
    try expectWord(0x10380000, Zeroacc{ .mode = 7 });
    try expectWord(0xa0000000, Atgetm{});
    try expectWord(0xa000ffff, Atgetm{ .index = 65535 });
    try expectWord(0xa1000000, Atrelm{});
    try expectWord(0xa100ffff, Atrelm{ .index = 65535 });
    try expectWord(0x70000000, Sfpload{});
    try expectWord(0x700003ff, Sfpload{ .imm10 = 1023 });
    try expectWord(0x7000e000, Sfpload{ .addr_mod = 7 });
    try expectWord(0x700f0000, Sfpload{ .mod0 = 15 });
    try expectWord(0x70f00000, Sfpload{ .vd = 15 });
    try expectWord(0x71000000, Sfploadi{});
    try expectWord(0x7100ffff, Sfploadi{ .imm16 = 65535 });
    try expectWord(0x710f0000, Sfploadi{ .mod0 = 15 });
    try expectWord(0x71f00000, Sfploadi{ .vd = 15 });
    try expectWord(0x72000000, Sfpstore{});
    try expectWord(0x720003ff, Sfpstore{ .imm10 = 1023 });
    try expectWord(0x7200e000, Sfpstore{ .addr_mod = 7 });
    try expectWord(0x720f0000, Sfpstore{ .mod0 = 15 });
    try expectWord(0x72f00000, Sfpstore{ .vd = 15 });
    try expectWord(0x84000000, Sfpmad{});
    try expectWord(0x8400000f, Sfpmad{ .mod1 = 15 });
    try expectWord(0x840000f0, Sfpmad{ .vd = 15 });
    try expectWord(0x84000f00, Sfpmad{ .vc = 15 });
    try expectWord(0x8400f000, Sfpmad{ .vb = 15 });
    try expectWord(0x840f0000, Sfpmad{ .va = 15 });
    try expectWord(0x7b000000, Sfpsetcc{});
    try expectWord(0x7b00000f, Sfpsetcc{ .mod1 = 15 });
    try expectWord(0x7b0000f0, Sfpsetcc{ .vd = 15 });
    try expectWord(0x7b000f00, Sfpsetcc{ .vc = 15 });
    try expectWord(0x7b001000, Sfpsetcc{ .imm1 = true });
    try expectWord(0x8a000000, Sfpencc{});
    try expectWord(0x8a00000f, Sfpencc{ .mod1 = 15 });
    try expectWord(0x8a0000f0, Sfpencc{ .vd = 15 });
    try expectWord(0x8a003000, Sfpencc{ .imm2 = 3 });
    try expectWord(0x7c000000, Sfpmov{});
    try expectWord(0x7c00000f, Sfpmov{ .mod1 = 15 });
    try expectWord(0x7c0000f0, Sfpmov{ .vd = 15 });
    try expectWord(0x7c000f00, Sfpmov{ .vc = 15 });
    try expectWord(0x92000000, Sfpswap{});
    try expectWord(0x9200000f, Sfpswap{ .mod1 = 15 });
    try expectWord(0x920000f0, Sfpswap{ .vd = 15 });
    try expectWord(0x92000f00, Sfpswap{ .vc = 15 });
    try expectWord(0x8f000000, Sfpnop{});
    try expectWord(0x7a000000, Sfpshft{});
    try expectWord(0x7afff000, Sfpshft{ .imm12 = -1 });
    try expectWord(0x7a000fff, Sfpshft{ .mod1 = 15, .vd = 15, .vc = 15 });
    try expectWord(0x79000000, Sfpiadd{});
    try expectWord(0x79fff000, Sfpiadd{ .imm12 = -1 });
    try expectWord(0x79000fff, Sfpiadd{ .mod1 = 15, .vd = 15, .vc = 15 });
    try expectWord(0x94000000, Sfpshft2{});
    try expectWord(0x9400ffff, Sfpshft2{ .mod1 = 15, .vd = 15, .vc = 15, .vb = 15 });
    try expectWord(0x8e000000, Sfpstochrnd{});
    try expectWord(0x8e00ffff, Sfpstochrnd{ .mod1 = 15, .vd = 15, .vc = 15, .vb = 15 });
    try expectWord(0x8e1f0000, Sfpstochrnd{ .imm5 = 31 });
    try expectWord(0x8e400000, Sfpstochrnd{ .rounding = .zero });
    try expectWord(0x99000000, Sfparecip{});
    try expectWord(0x9900ffff, Sfparecip{ .mod1 = 15, .vd = 15, .vc = 15, .vb = 15 });
}

test "words of a recorded matrix multiply decode and encode again" {
    const words = [_]u32{
        0x01000000,
        0x010000ff,
        0x01030000,
        0x010300ff,
        0x01800000,
        0x02000000,
        0x04000060,
        0x040000c1,
        0x04018060,
        0x04040100,
        0x04040101,
        0x10104000,
        0x26000000,
        0x26004000,
        0x26008000,
        0x26010000,
        0x26014000,
        0x26414000,
        0x3700000f,
        0x3740000f,
        0x3780000f,
        0x41000000,
        0x41008001,
        0x41010000,
        0x420000c1,
        0x428000c1,
        0x45000008,
        0x45000019,
        0x45000038,
        0x4500014c,
        0x4500024c,
        0x45002039,
        0x45004448,
        0x4500804a,
        0x45020010,
        0x4502003a,
        0x4508003b,
        0x457fff18,
        0x45800019,
        0x45807f18,
        0x4580ff18,
        0x45817f18,
        0x508c0000,
        0x508c0001,
        0x508c0002,
        0x508c0003,
        0x5160000b,
        0x5180000b,
        0x5460000f,
        0x54800005,
        0x5480000f,
        0x5800c324,
        0x5e23fc00,
        0x5e2ffc00,
        0x5e43fc00,
        0x5e4ffc00,
        0x5e803c00,
        0x60000000,
        0x7002e000,
        0x7002e002,
        0x7002e004,
        0x7002e006,
        0x7002e008,
        0x7002e00a,
        0x7002e00c,
        0x7002e00e,
        0x7002e010,
        0x7002e012,
        0x7002e014,
        0x7002e016,
        0x7002e018,
        0x7002e01a,
        0x7002e01c,
        0x7002e01e,
        0x7002e020,
        0x7002e022,
        0x7002e024,
        0x7002e026,
        0x7002e028,
        0x7002e02a,
        0x7002e02c,
        0x7002e02e,
        0x7002e030,
        0x7002e032,
        0x7002e034,
        0x7002e036,
        0x7002e038,
        0x7002e03a,
        0x7002e03c,
        0x7002e03e,
        0x7148b1a9,
        0x714a74a9,
        0x715836a3,
        0x715a077c,
        0x7168bb27,
        0x716acebc,
        0x71784180,
        0x717a0000,
        0x7222e000,
        0x7222e002,
        0x7222e004,
        0x7222e006,
        0x7222e008,
        0x7222e00a,
        0x7222e00c,
        0x7222e00e,
        0x7222e010,
        0x7222e012,
        0x7222e014,
        0x7222e016,
        0x7222e018,
        0x7222e01a,
        0x7222e01c,
        0x7222e01e,
        0x7222e020,
        0x7222e022,
        0x7222e024,
        0x7222e026,
        0x7222e028,
        0x7222e02a,
        0x7222e02c,
        0x7222e02e,
        0x7222e030,
        0x7222e032,
        0x7222e034,
        0x7222e036,
        0x7222e038,
        0x7222e03a,
        0x7222e03c,
        0x7222e03e,
        0x7b000000,
        0x7c000730,
        0x7c000900,
        0x84000910,
        0x84021620,
        0x84021920,
        0x84021a20,
        0x84041520,
        0x8a00300a,
        0x92000301,
        0xa0000000,
        0xa1000000,
        0xa2010810,
        0xa2040400,
        0xa2108008,
        0xa2200008,
        0xa2400001,
        0xa2400008,
        0xa2400010,
        0xa2400810,
        0xa2800010,
        0xa3200008,
        0xa4000008,
        0xa5000008,
        0xa5000080,
        0xa6008009,
        0xa6a1000a,
        0xb00480b4,
        0xb00880b4,
        0xb00c0045,
        0xb00c004c,
        0xb00c004d,
        0xb01c000c,
        0xb01d000d,
        0xb10c004c,
        0xb10c004d,
        0xb2010000,
        0xb2010040,
        0xb2010080,
        0xb20100c0,
        0xb2010200,
        0xb2050004,
        0xb20c0800,
        0xb20d4010,
        0xb20d4020,
        0xb20e6040,
        0xb2107050,
        0xb2107060,
        0xb211c0c0,
        0xb2130000,
        0xb21c0008,
        0xb21d0008,
        0xb21e0008,
        0xb2200400,
        0xb2210c00,
        0xb2212c00,
        0xb2230000,
        0xb2250104,
        0xb2262820,
        0xb2271120,
        0xb2290000,
        0xb2290101,
        0xb22f0000,
        0xb2300000,
        0xb2310000,
        0xb2330000,
        0xb2340000,
        0xb2360000,
        0xb3010002,
        0xb3040046,
        0xb3070001,
        0xb30800dc,
        0xb3fc0002,
        0xb3ff0000,
        0xb4010048,
        0xb4010148,
        0xb47f0000,
        0xb4800001,
        0xb4ff0002,
        0xb5010001,
        0xb5080047,
        0xb5100047,
        0xb53f0002,
        0xb53f4002,
        0xb53f8002,
        0xb53fc002,
        0xb5400047,
        0xb5400077,
        0xb5800047,
        0xb61e0a01,
        0xb6200001,
        0xb6400001,
        0xb6800001,
        0xb6ff0047,
    };
    for (words) |w| {
        const decoded = Instruction.decode(w) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(w, decoded.word());
    }
}

test "a reserved bit, an unknown opcode and an empty word do not decode" {
    try std.testing.expectEqual(null, Instruction.decode(0));
    try std.testing.expectEqual(null, Instruction.decode(0x0200_0001));
    try std.testing.expectEqual(null, Instruction.decode(0x2600_0400));
    try std.testing.expectEqual(null, Instruction.decode(0xff00_0000));
    // Neighbours of the four RMWCIB opcodes.
    try std.testing.expectEqualStrings("setc16", @tagName(Instruction.decode(0xb200_0000).?));
    try std.testing.expectEqual(null, Instruction.decode(0xb700_0000));
}
