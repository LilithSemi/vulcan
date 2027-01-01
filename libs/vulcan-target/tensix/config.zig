//! Register windows, words and fields of a Blackhole Tensix tile that the matrix multiply uses.
//! Names and positions come from the tile's configuration register list. A field has the index of
//! its 32 bit word, its first bit and its mask already shifted.

pub const Field = struct { word: u8, shift: u5, mask: u32 };

pub const Window = struct {
    base: u32,
    size: u32,

    pub fn contains(w: Window, address: u32) bool {
        return address -% w.base < w.size;
    }
};

pub const push: Window = .{ .base = 0xffe4_0000, .size = 0x1000 };
pub const mop: Window = .{ .base = 0xffb8_0000, .size = 0x1000 };
pub const gpr: Window = .{ .base = 0xffe0_0000, .size = 0x1000 };
pub const pcbuf: Window = .{ .base = 0xffe8_0000, .size = 0x1000 };
pub const cfg: Window = .{ .base = 0xffef_0000, .size = 0x10000 };
pub const debug: Window = .{ .base = 0xffb1_2000, .size = 0x1000 };
pub const windows = [_]Window{ push, mop, gpr, pcbuf, cfg, debug };

pub fn mopReg(i: u32) u32 {
    return mop.base + 4 * i;
}

pub fn gprReg(i: u32) u32 {
    return gpr.base + 4 * i;
}

pub fn cfgReg(i: u32) u32 {
    return cfg.base + 4 * i;
}

/// Clock gating control of Dst.
pub const dest_clock_gate: u32 = debug.base + 0x240;

/// A store of zero waits for every Tensix instruction of the thread, a load returns when they end.
pub const tensix_sync: u32 = pcbuf.base + 4;
/// The same for the instruction expander.
pub const mop_sync: u32 = pcbuf.base + 8;

pub const unpack_sync: u32 = 5;
pub const math_pack: u32 = 1;

/// A load reads the semaphore, a store of zero posts and a store of one gets.
pub fn semaphore(i: u32) u32 {
    return pcbuf.base + 0x20 + 4 * i;
}

pub const unpack_context_limit: u32 = 2;

/// TRISC2 posts this semaphore when its packers have written their tiles to L1.
pub const pack_landed: u32 = 2;

/// Words of the general registers of the thread.
pub const gpr_face_dim = [_]u32{ 40, 41, 42, 43, 44 };
pub const gpr_tile_header: u32 = 16;
pub const gpr_exp_section_size: u32 = 52;
pub const gpr_dest_offset_lo: u32 = 4;
pub const gpr_dest_offset_hi: u32 = 8;
pub const gpr_output_addr: u32 = 12;

/// Words of the configuration registers that a core stores whole.
pub const unp0_addr_ctrl_zw_reg_1: u32 = 57;
pub const unp1_addr_ctrl_zw_reg_1: u32 = 59;
pub const unp0_forced_shared_exp: u32 = 50;
pub const thcon_sec0_reg0_tile_descriptor: u32 = 64;
pub const thcon_sec1_reg0_tile_descriptor: u32 = 112;
pub const thcon_sec0_reg2: u32 = 72;
pub const thcon_sec1_reg2: u32 = 120;
pub const thcon_sec0_reg5_dest_cntx_address: u32 = 84;
pub const thcon_sec0_reg5_tile_x_dim_cntx: u32 = 86;
pub const thcon_sec0_reg3_base_address: u32 = 76;
pub const thcon_sec1_reg3_base_address: u32 = 124;
pub const thcon_sec0_reg1_row_start_section_size: u32 = 68;
pub const thcon_sec0_reg1_format: u32 = 70;
pub const pck_dest_rd_ctrl: u32 = 18;
pub const tile_row_set_mapping_0: u32 = 20;
pub const pck_edge_offset_sec0_mask: u32 = 24;
pub const pack_counters_sec0: u32 = 28;

/// Words that SETC16 writes in the thread configuration.
pub const thread_srca_set: u8 = 5;
pub const thread_dest_target_math_offset: u8 = 1;
pub const thread_cfg_state_id: u8 = 0;
pub const thread_unpack_context_offset: u8 = 41;

pub fn addrModAb(section: u8) u8 {
    return 12 + section;
}

pub fn addrModDst(section: u8) u8 {
    return 28 + section;
}

pub fn addrModBias(section: u8) u8 {
    return 47 + section;
}

pub fn addrModPack(section: u8) u8 {
    return 37 + section;
}

/// The packer source in Dst starts at this word of the global configuration.
pub const dest_target_pack_sec0: u16 = 180;

/// Fields that a read modify write changes.
pub const alu_format_spec_reg: Field = .{ .word = 0, .shift = 0, .mask = 0x7fff };
pub const alu_rounding_srnd_en: Field = .{ .word = 1, .shift = 0, .mask = 0x7 };
pub const alu_format_spec_reg0_srca_unsigned: Field = .{ .word = 1, .shift = 15, .mask = 0x8000 };
pub const alu_format_spec_reg0_srcb_unsigned: Field = .{ .word = 1, .shift = 16, .mask = 0x1_0000 };
pub const alu_format_spec_reg2_dstacc: Field = .{ .word = 1, .shift = 25, .mask = 0x1e00_0000 };
pub const alu_acc_ctrl_fp32_enabled: Field = .{ .word = 1, .shift = 29, .mask = 0x2000_0000 };
pub const alu_acc_ctrl_sfpu_fp32_enabled: Field = .{ .word = 1, .shift = 30, .mask = 0x4000_0000 };
pub const alu_acc_ctrl_int8_math_enabled: Field = .{ .word = 1, .shift = 31, .mask = 0x8000_0000 };
pub const alu_acc_ctrl_zero_flag_disabled_src: Field = .{ .word = 2, .shift = 0, .mask = 0x1 };
pub const stacc_relu: Field = .{ .word = 2, .shift = 2, .mask = 0x3f_fffc };
pub const thcon_sec0_reg1_disable_pack_zero_flags: Field = .{ .word = 70, .shift = 2, .mask = 0x4 };
pub const thcon_sec0_reg1_pack_l1_acc: Field = .{ .word = 71, .shift = 19, .mask = 0x8_0000 };
pub const thcon_sec0_reg1_exp_threshold_en: Field = .{ .word = 71, .shift = 20, .mask = 0x10_0000 };
pub const thcon_sec0_reg1_unp_lf8_4b_exp: Field = .{ .word = 71, .shift = 22, .mask = 0x40_0000 };
pub const thcon_sec1_reg1_unp_lf8_4b_exp: Field = .{ .word = 119, .shift = 22, .mask = 0x40_0000 };
pub const thcon_sec0_reg1_pac_lf8_4b_exp: Field = .{ .word = 71, .shift = 23, .mask = 0x80_0000 };
pub const thcon_sec0_reg1_exp_threshold: Field = .{ .word = 71, .shift = 24, .mask = 0xff00_0000 };
pub const thcon_sec0_reg2_haloize_mode: Field = .{ .word = 72, .shift = 8, .mask = 0x100 };
pub const dest_access_cfg_zeroacc_absolute_tile_mode: Field = .{ .word = 220, .shift = 3, .mask = 0x8 };

pub const gpr_tile_size_a: u32 = 36;
pub const gpr_tile_size_b: u32 = 37;
pub const gpr_kt_dim: u32 = 38;
pub const gpr_tmp0: u32 = 12;
pub const thcon_sec0_reg1_l1_dest_addr: u16 = 69;
