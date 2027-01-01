//! AArch64 (A64) instruction encoders. The host is aarch64, so these are validated
//! by native execution (see tests/native.zig), not just by encoding tables.

const std = @import("std");

/// A general register x0..x30. Index 31 is the zero register (wzr/xzr).
pub const Reg = enum(u5) {
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    x8,
    x9,
    x10,
    x11,
    x12,
    x13,
    x14,
    x15,
    x16,
    x17,
    x18,
    x19,
    x20,
    x21,
    x22,
    x23,
    x24,
    x25,
    x26,
    x27,
    x28,
    x29,
    x30,
    zr,
};

fn n(reg: Reg) u32 {
    return @backingInt(reg);
}

/// `ret` (return to the address in x30, the link register).
pub fn ret() u32 {
    return 0xD65F0000 | (30 << 5);
}

/// `nop` (no-operation, used to pad a loop header up to the fetch-alignment boundary).
pub fn nop() u32 {
    return 0xD503201F;
}

/// `svc #imm16` (supervisor call, a Linux syscall, the call number in x8).
pub fn svc(imm: u16) u32 {
    return 0xD4000001 | (@as(u32, imm) << 5);
}

/// `add wd, wn, wm` (32-bit register add).
pub fn add(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x0B000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `sub wd, wn, wm` (32-bit register subtract).
pub fn sub(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4B000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `mul wd, wn, wm` (32-bit), i.e. `madd wd, wn, wm, wzr`.
pub fn mul(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1B000000 | (n(rm) << 16) | (31 << 10) | (n(rn) << 5) | n(rd);
}

/// `madd wd, wn, wm, wa` and its 64-bit counterpart.
pub fn madd(rd: Reg, rn: Reg, rm: Reg, ra: Reg, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) |
        0x1B000000 | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

/// `msub wd, wn, wm, wa` computes `wa - wn * wm`.
pub fn msubInt(rd: Reg, rn: Reg, rm: Reg, ra: Reg, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) |
        0x1B008000 | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

/// `smulh xd, xn, xm` (high 64 bits of the signed 64x64 product). Ra (bits 14:10) is 31.
pub fn smulh(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x9B407C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `umulh xd, xn, xm` (high 64 bits of the unsigned 64x64 product). Ra (bits 14:10) is 31.
pub fn umulh(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x9BC07C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `smull xd, wn, wm`, the `smaddl` alias with XZR as the addend.
pub fn smull(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x9B207C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `umull xd, wn, wm`, the `umaddl` alias with XZR as the addend.
pub fn umull(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x9BA07C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `sbfm xd, xn, #immr, #imms` (64-bit signed bitfield move). `sxtb`/`sxth`/`sxtw` are the aliases
/// `sbfm xd, xn, #0, #{7,15,31}`, used here to sign-extend a narrower value held in an x register.
pub fn sbfm(rd: Reg, rn: Reg, immr: u6, imms: u6) u32 {
    return 0x93400000 | (@as(u32, immr) << 16) | (@as(u32, imms) << 10) | (n(rn) << 5) | n(rd);
}

/// `ubfm xd, xn, #immr, #imms` (64-bit unsigned bitfield move). `ubfm xd, xn, #0, #k` zero-extends
/// the low `k+1` bits, the zero-extend counterpart of `sbfm`.
pub fn ubfm(rd: Reg, rn: Reg, immr: u6, imms: u6) u32 {
    return 0xD3400000 | (@as(u32, immr) << 16) | (@as(u32, imms) << 10) | (n(rn) << 5) | n(rd);
}

/// Unsigned bitfield extract: `rd = (rn >> lsb) & ((1 << width) - 1)`.
pub fn ubfx(rd: Reg, rn: Reg, lsb: u6, width: u6, wide: bool) u32 {
    std.debug.assert(width > 0);
    const imms: u6 = @intCast(@as(u7, lsb) + @as(u7, width) - 1);
    const base: u32 = if (wide) 0xD3400000 else 0x53000000;
    return base | (@as(u32, lsb) << 16) | (@as(u32, imms) << 10) | (n(rn) << 5) | n(rd);
}

/// `and wd, wn, wm` (32-bit register bitwise and).
pub fn andr(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x0A000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `orr wd, wn, wm` (32-bit register bitwise or).
pub fn orr(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x2A000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `eor wd, wn, wm` (32-bit register bitwise exclusive-or).
pub fn eor(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4A000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn andrShifted(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) | andr(rd, rn, rm) | (@as(u32, @backingInt(shift_type)) << 22) | (@as(u32, shift) << 10);
}

pub fn orrShifted(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) | orr(rd, rn, rm) | (@as(u32, @backingInt(shift_type)) << 22) | (@as(u32, shift) << 10);
}

pub fn eorShifted(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) | eor(rd, rn, rm) | (@as(u32, @backingInt(shift_type)) << 22) | (@as(u32, shift) << 10);
}

pub fn addVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA08400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn subVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6EA08400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn mulVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA09C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `mla Vd.4S, Vn.4S, Vm.4S`: Vd = Vd + Vn * Vm.
pub fn mlaVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA09400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// Per-lane shift by signed counts. Positive counts shift left, matching scalar `shl`.
pub fn ushlVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6EA04400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn sshlVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA04400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `shl vd.4s, vn.4s, #shift`: shift every i32 lane left by an immediate count.
pub fn shlVecI32Imm(rd: Reg, rn: Reg, shift: u5) u32 {
    const imm7 = @as(u32, 32) + shift;
    return 0x4F005400 | (imm7 << 16) | (n(rn) << 5) | n(rd);
}

pub fn andVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E201C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn orrVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA01C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn eorVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E201C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `add vd.16b, vn.16b, vm.16b`: wrapping add of sixteen byte lanes.
pub fn addVecI8(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E208400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `sshr vd.16b, vn.16b, #shift`: arithmetic right shift of every byte lane by 1 to 8.
pub fn sshrBytes(rd: Reg, rn: Reg, bits: u4) u32 {
    std.debug.assert(bits >= 1 and bits <= 8);
    return 0x4F000400 | ((@as(u32, 16) - bits) << 16) | (n(rn) << 5) | n(rd);
}

/// `sshr vd.4s, vn.4s, #shift`: arithmetic right shift of every i32 lane by 1 to 32.
pub fn sshrWords(rd: Reg, rn: Reg, bits: u6) u32 {
    std.debug.assert(bits >= 1 and bits <= 32);
    return 0x4F000400 | ((@as(u32, 64) - bits) << 16) | (n(rn) << 5) | n(rd);
}

/// `ucvtf vd.4s, vn.4s`: unsigned i32 lanes to f32 lanes.
pub fn ucvtfVecI32(rd: Reg, rn: Reg) u32 {
    return 0x6E21D800 | (n(rn) << 5) | n(rd);
}

/// `fcvtzs vd.4s, vn.4s`: f32 lanes to signed i32 lanes, rounding toward zero.
pub fn fcvtzsVecF32(rd: Reg, rn: Reg) u32 {
    return 0x4EA1B800 | (n(rn) << 5) | n(rd);
}

/// `fcvtzu vd.4s, vn.4s`: f32 lanes to unsigned i32 lanes, rounding toward zero.
pub fn fcvtzuVecF32(rd: Reg, rn: Reg) u32 {
    return 0x6EA1B800 | (n(rn) << 5) | n(rd);
}

/// `ext Vd.16B, Vn.16B, Vm.16B, #index`: concatenate `Vn:Vm` and select sixteen bytes starting
/// at `index`. The horizontal XOR reduction uses offsets 8 and 4 to fold four i32 lanes in half.
pub fn extVec(rd: Reg, rn: Reg, rm: Reg, index: u4) u32 {
    return 0x6E000000 | (n(rm) << 16) | (@as(u32, index) << 11) | (n(rn) << 5) | n(rd);
}

const LogicalImmediate = struct { n: u1, immr: u6, imms: u6 };

fn rotateRight(value: u64, amount: u6, width: u7) u64 {
    const mask: u64 = if (width == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(width)) - 1;
    const shift: u6 = @intCast(amount % width);
    if (shift == 0) return value & mask;
    return ((value >> shift) | (value << @intCast(width - shift))) & mask;
}

/// Encode an A64 logical immediate. Such an immediate is a rotated, non-empty run of ones in a
/// power-of-two element, replicated across the 32- or 64-bit operand. Brute-forcing the at most
/// 63 run lengths and 64 rotations keeps this small and is compile-time work in instruction
/// selection, not generated code.
fn logicalImmediate(value: u64, wide: bool) ?LogicalImmediate {
    const width: u7 = if (wide) 64 else 32;
    const width_mask: u64 = if (wide) std.math.maxInt(u64) else std.math.maxInt(u32);
    const wanted = value & width_mask;
    if (wanted == 0 or wanted == width_mask) return null;

    var element_width: u8 = 2;
    while (element_width <= width) : (element_width *= 2) {
        const element_mask: u64 = if (element_width == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(element_width)) - 1;
        const element = wanted & element_mask;
        var replicated: u64 = 0;
        var offset: u8 = 0;
        while (offset < width) : (offset += element_width) replicated |= element << @intCast(offset);
        if (replicated != wanted or element == 0 or element == element_mask) continue;

        var ones: u7 = 1;
        while (ones < element_width) : (ones += 1) {
            const run = (@as(u64, 1) << @intCast(ones)) - 1;
            var rotation: u7 = 0;
            while (rotation < element_width) : (rotation += 1) {
                if (rotateRight(run, @intCast(rotation), @intCast(element_width)) != element) continue;
                const prefix = ~(@as(u64, element_width) * 2 - 1) & 0x3f;
                return .{
                    .n = if (element_width == 64) 1 else 0,
                    .immr = @intCast(rotation),
                    .imms = @intCast(prefix | (ones - 1)),
                };
            }
        }
    }
    return null;
}

fn logicalImm(opc: u2, rd: Reg, rn: Reg, value: u64, wide: bool) ?u32 {
    const imm = logicalImmediate(value, wide) orelse return null;
    return (if (wide) @as(u32, 1) << 31 else 0) |
        (@as(u32, opc) << 29) |
        0x12000000 |
        (@as(u32, imm.n) << 22) |
        (@as(u32, imm.immr) << 16) |
        (@as(u32, imm.imms) << 10) |
        (n(rn) << 5) |
        n(rd);
}

pub fn andImm(rd: Reg, rn: Reg, value: u64, wide: bool) ?u32 {
    return logicalImm(0, rd, rn, value, wide);
}

pub fn andsImm(rd: Reg, rn: Reg, value: u64, wide: bool) ?u32 {
    return logicalImm(3, rd, rn, value, wide);
}

pub fn orrImm(rd: Reg, rn: Reg, value: u64, wide: bool) ?u32 {
    return logicalImm(1, rd, rn, value, wide);
}

pub fn eorImm(rd: Reg, rn: Reg, value: u64, wide: bool) ?u32 {
    return logicalImm(2, rd, rn, value, wide);
}

/// `mov xd, xm` (64-bit register move), i.e. `orr xd, xzr, xm`. Always copies the
/// full register. 32-bit values carry zero in their high half (w-form ops
/// zero-extend), so this is also correct for them, and it preserves 64-bit values
/// (a 32-bit move would truncate i64/pointers passing through param setup, block-edge
/// moves, and returns).
pub fn mov(rd: Reg, rm: Reg) u32 {
    return sf64 | orr(rd, .zr, rm);
}

/// `movz wd, #imm16, lsl #(16*shift)` (move a 16-bit immediate, zeroing the rest).
pub fn movz(rd: Reg, imm: u16, shift: u2) u32 {
    return 0x52800000 | (@as(u32, shift) << 21) | (@as(u32, imm) << 5) | n(rd);
}

/// `movk wd, #imm16, lsl #(16*shift)` (move a 16-bit immediate, keeping the rest).
pub fn movk(rd: Reg, imm: u16, shift: u2) u32 {
    return 0x72800000 | (@as(u32, shift) << 21) | (@as(u32, imm) << 5) | n(rd);
}

/// `movz xd, #imm16, lsl #(16*shift)` (64-bit: zero the other 48 bits).
pub fn movz64(rd: Reg, imm: u16, shift: u2) u32 {
    return 0xD2800000 | (@as(u32, shift) << 21) | (@as(u32, imm) << 5) | n(rd);
}

/// `movk xd, #imm16, lsl #(16*shift)` (64-bit: keep the other bits).
pub fn movk64(rd: Reg, imm: u16, shift: u2) u32 {
    return 0xF2800000 | (@as(u32, shift) << 21) | (@as(u32, imm) << 5) | n(rd);
}

/// `add wd, wn, #imm12` (32-bit add of an unsigned 12-bit immediate).
pub fn addImm(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x11000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `sub wd, wn, #imm12` (32-bit subtract of an unsigned 12-bit immediate).
pub fn subImm(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x51000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// AArch64 condition codes (the subset codegen emits).
pub const Cond = enum(u4) {
    eq = 0,
    ne = 1,
    hs = 2, // unsigned >=
    lo = 3, // unsigned <
    mi = 4, // negative (used for float <)
    pl = 5, // non-negative (the inverse of `mi`, bit 0 toggles `mi`)
    hi = 8, // unsigned >
    ls = 9, // unsigned <=
    ge = 10, // signed >=
    lt = 11, // signed <
    gt = 12, // signed >
    le = 13, // signed <=
};

/// The logical inverse of a condition. In the AArch64 4-bit condition encoding bit 0 toggles the
/// sense, so the inverse is the paired code: eq<->ne, hs<->lo, mi<->pl, hi<->ls, ge<->lt, gt<->le.
/// Used to fall through the ELSE edge of an `if` by branching to the else label on the inverted
/// predicate. Exhaustive over `Cond` so a newly added condition forces a matching inverse here.
pub fn invertCond(cond: Cond) Cond {
    return switch (cond) {
        .eq => .ne,
        .ne => .eq,
        .hs => .lo,
        .lo => .hs,
        .mi => .pl,
        .pl => .mi,
        .hi => .ls,
        .ls => .hi,
        .ge => .lt,
        .lt => .ge,
        .gt => .le,
        .le => .gt,
    };
}

/// `cmp wn, wm` (32-bit compare, i.e. `subs wzr, wn, wm`): sets the flags.
pub fn cmp(rn: Reg, rm: Reg) u32 {
    return 0x6B00001F | (n(rm) << 16) | (n(rn) << 5);
}

/// `cmp xn, xm` (64-bit compare, i.e. `subs xzr, xn, xm`): sets the flags from the full 64-bit
/// difference. The 64-bit counterpart of `cmp`, used for i64 and pointer icmp operands (a 32-bit
/// `cmp` would only test the low 32 bits, mismeasuring values whose high 32 bits differ).
pub fn cmp64(rn: Reg, rm: Reg) u32 {
    return sf64 | cmp(rn, rm);
}

test "cmp64 encoding (64-bit icmp compare)" {
    // cmp x0, x1 == 0xEB00001F | (1 << 16) == 0xEB01001F
    try std.testing.expectEqual(@as(u32, 0xEB01001F), cmp64(.x0, .x1));
    // cmp64 is subs64 into the zero register, matching how cmp is subs into wzr
    try std.testing.expectEqual(cmp64(.x3, .x9), subs64(.zr, .x3, .x9));
}

/// `subs wd, wn, wm` (32-bit subtract, setting NZCV). Like `cmp` but writes a real Rd, so
/// the Z flag reads (wn - wm == 0) while the difference lands in `rd` (the arith-branch fold
/// uses this to fuse a `sub; icmp ==0; if` into one flag-setting subtract plus `b.cc`).
pub fn subs(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6B000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `subs xd, xn, xm` (64-bit register subtract, setting NZCV).
pub fn subs64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | subs(rd, rn, rm);
}

/// `adds wd, wn, wm` (32-bit register add, setting NZCV).
pub fn adds(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x2B000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `adds xd, xn, xm` (64-bit register add, setting NZCV).
pub fn adds64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | adds(rd, rn, rm);
}

/// `ands wd, wn, wm` (32-bit register bitwise and, setting NZCV). The Z flag reads
/// (wn & wm == 0), exactly the eq/ne-against-0 relation the arith-branch fold folds away.
pub fn ands(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6A000000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `ands xd, xn, xm` (64-bit register bitwise and, setting NZCV).
pub fn ands64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | ands(rd, rn, rm);
}

/// `subs wd, wn, #imm12` (32-bit subtract of an unsigned 12-bit immediate, setting NZCV).
/// imm12 sits at bits [21:10].
pub fn subsImm(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x71000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `subs xd, xn, #imm12` (64-bit subtract immediate, setting NZCV).
pub fn subsImm64(rd: Reg, rn: Reg, imm: u12) u32 {
    return sf64 | subsImm(rd, rn, imm);
}

/// `adds wd, wn, #imm12` (32-bit add of an unsigned 12-bit immediate, setting NZCV).
pub fn addsImm(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x31000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `adds xd, xn, #imm12` (64-bit add immediate, setting NZCV).
pub fn addsImm64(rd: Reg, rn: Reg, imm: u12) u32 {
    return sf64 | addsImm(rd, rn, imm);
}

/// `cset wd, cond` (32-bit): wd = 1 if `cond` holds, else 0. Encoded as
/// `csinc wd, wzr, wzr, invert(cond)`.
pub fn cset(rd: Reg, cond: Cond) u32 {
    const inv: u32 = @as(u4, @backingInt(cond)) ^ 1; // invert toggles the low bit
    return 0x1A800400 | (31 << 16) | (inv << 12) | (31 << 5) | n(rd);
}

/// `cbnz wt, label` (32-bit): branch if `wt` is non-zero. `off` is the signed
/// byte displacement from this instruction (a multiple of 4).
pub fn cbnz(rt: Reg, off: i21) u32 {
    const imm19: u32 = @as(u32, @bitCast(@as(i32, off) >> 2)) & 0x7FFFF;
    return 0x35000000 | (imm19 << 5) | n(rt);
}

/// `cbz wt, label` (32-bit): branch if `wt` is zero. Same encoding as `cbnz` with bit 24 cleared
/// (base `0x34000000` vs cbnz's `0x35000000`). `off` is the signed byte displacement (a multiple
/// of 4). Used to fall through the ELSE edge when the boolean condition is false.
pub fn cbz(rt: Reg, off: i21) u32 {
    const imm19: u32 = @as(u32, @bitCast(@as(i32, off) >> 2)) & 0x7FFFF;
    return 0x34000000 | (imm19 << 5) | n(rt);
}

/// Test the full W or X register for zero and branch without writing NZCV.
pub fn compareBranch(rt: Reg, off: i21, nonzero: bool, wide: bool) u32 {
    const word = if (nonzero) cbnz(rt, off) else cbz(rt, off);
    return word | (if (wide) @as(u32, 1) << 31 else 0);
}

/// `b.cond label` (conditional branch): branch if `cond` holds. `off` is the signed
/// byte displacement from this instruction (a multiple of 4), the same convention as
/// `cbnz`/`b` (patched later). Bit layout: [31:24]=0x54, [23:5]=imm19 (the offset in
/// words), [4]=0, [3:0]=cond.
pub fn bcc(cond: Cond, off: i21) u32 {
    const imm19: u32 = @as(u32, @bitCast(@as(i32, off) >> 2)) & 0x7FFFF;
    return 0x54000000 | (imm19 << 5) | @as(u32, @backingInt(cond));
}

/// `b label` (unconditional branch). `off` is the signed byte displacement.
pub fn b(off: i28) u32 {
    const imm26: u32 = @as(u32, @bitCast(@as(i32, off) >> 2)) & 0x3FFFFFF;
    return 0x14000000 | imm26;
}

/// `bl label` (branch with link: call, sets x30). Signed byte displacement.
pub fn bl(off: i28) u32 {
    const imm26: u32 = @as(u32, @bitCast(@as(i32, off) >> 2)) & 0x3FFFFFF;
    return 0x94000000 | imm26;
}

/// `blr xn` (indirect branch with link: call through a register).
pub fn blr(rn: Reg) u32 {
    return 0xD63F0000 | (n(rn) << 5);
}

/// `stp xt1, xt2, [sp, #imm]!` (64-bit, pre-index): save a register pair and move
/// sp by `imm` bytes (a multiple of 8). Use `.zr` for the sp base.
pub fn stpPre(rt1: Reg, rt2: Reg, rn: Reg, imm: i10) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 3)) & 0x7F;
    return 0xA9800000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `ldp xt1, xt2, [sp], #imm` (64-bit, post-index): restore a pair, then move sp.
pub fn ldpPost(rt1: Reg, rt2: Reg, rn: Reg, imm: i10) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 3)) & 0x7F;
    return 0xA8C00000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `ldp rt1, rt2, [rn, #imm]` (64-bit x-regs, signed offset, no writeback). `imm` is a byte offset, a
/// multiple of 8 in the range [-512, 504] (imm7 = imm/8 in [-64, 63]).
pub fn ldpOffX(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 3)) & 0x7F;
    return 0xA9400000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `stp rt1, rt2, [rn, #imm]` (64-bit x-regs, signed offset, no writeback). Same imm range as `ldpOffX`.
pub fn stpOffX(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 3)) & 0x7F;
    return 0xA9000000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `ldp rt1, rt2, [rn, #imm]` (32-bit w-regs, signed offset, no writeback). `imm` a multiple of 4 in
/// [-256, 252] (imm7 = imm/4).
pub fn ldpOffW(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 2)) & 0x7F;
    return 0x29400000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// Load two signed 32-bit words into 64-bit registers, without writeback.
pub fn ldpsw(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    return ldpOffW(rt1, rt2, rn, imm) | 0x40000000;
}

/// `stp rt1, rt2, [rn, #imm]` (32-bit w-regs, signed offset, no writeback). Same imm range as `ldpOffW`.
pub fn stpOffW(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 2)) & 0x7F;
    return 0x29000000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `ldp qt1, qt2, [rn, #imm]` (128-bit SIMD registers, signed offset, no writeback). `imm` is a
/// multiple of 16 in the range [-1024, 1008].
pub fn ldpOffQ(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 4)) & 0x7F;
    return 0xAD400000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `ldp qt1, qt2, [rn], #imm` (128-bit SIMD registers, signed post-index). `imm` is a multiple of
/// 16 in the range [-1024, 1008].
pub fn ldpPostQ(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 4)) & 0x7F;
    return 0xACC00000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `stp qt1, qt2, [rn], #imm` (128-bit SIMD registers, signed post-index). `imm` is a multiple of
/// 16 in the range [-1024, 1008].
pub fn stpPostQ(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 4)) & 0x7F;
    return 0xAC800000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `stp qt1, qt2, [rn, #imm]` (128-bit SIMD registers, signed offset, no writeback).
pub fn stpOffQ(rt1: Reg, rt2: Reg, rn: Reg, imm: i16) u32 {
    const imm7: u32 = @as(u32, @bitCast(@as(i32, imm) >> 4)) & 0x7F;
    return 0xAD000000 | (imm7 << 15) | (n(rt2) << 10) | (n(rn) << 5) | n(rt1);
}

/// `str xt, [xn, #off]` (64-bit unsigned offset, `off` a multiple of 8).
pub fn strOff(rt: Reg, rn: Reg, off: u15) u32 {
    return 0xF9000000 | ((@as(u32, off) >> 3) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr xt, [xn, #off]` (64-bit unsigned offset).
pub fn ldrOff(rt: Reg, rn: Reg, off: u15) u32 {
    return 0xF9400000 | ((@as(u32, off) >> 3) << 10) | (n(rn) << 5) | n(rt);
}

/// `prfm pldl1keep, [xn]` (prefetch hint, no architectural effect on results,
/// only a microarchitectural hint to bring `[xn]` into L1). prfop = PLDL1KEEP
/// (0b00000), imm12 = 0 (no offset): bits [31:22]=0b1111100110, [21:10]=imm12,
/// [9:5]=Rn, [4:0]=Rt(=prfop).
pub fn prfm(rn: Reg) u32 {
    return prfmOff(rn, 0);
}

/// PRFM PLDL1KEEP with an unsigned byte displacement scaled by eight.
pub fn prfmOff(rn: Reg, off: u15) u32 {
    std.debug.assert(off % 8 == 0);
    return 0xF9800000 | ((@as(u32, off) >> 3) << 10) | (n(rn) << 5);
}

/// `add xd, xn, #imm12` (64-bit add immediate). With `xn`/`xd` = `.zr` the base
/// is the stack pointer (Rn/Rd 31 means SP in the add/sub-immediate form).
pub fn addImm64(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x91000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `sub xd, xn, #imm12` (64-bit subtract immediate). Used to open a stack frame
/// (`sub sp, sp, #frame`).
pub fn subImm64(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0xD1000000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `add xd, xn, #imm12, LSL #12` (the shifted add-immediate form, sh=1). The
/// imm12 is scaled by 4096, so this reaches stack frames wider than 12 bits when
/// paired with the unshifted form. Rn/Rd 31 still means SP here (add/sub-immediate),
/// which the shifted-register form would instead read as XZR.
pub fn addImm64Shift(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0x91400000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `sub xd, xn, #imm12, LSL #12` (the shifted sub-immediate form, sh=1).
pub fn subImm64Shift(rd: Reg, rn: Reg, imm: u12) u32 {
    return 0xD1400000 | (@as(u32, imm) << 10) | (n(rn) << 5) | n(rd);
}

/// `adrp xd, #imm` (the page address of a PC-relative symbol; `imm` is the already
/// page-shifted 21-bit delta `(target_page - PC_page) >> 12`, split into a 2-bit low
/// part (bits [30:29]) and a 19-bit high part (bits [23:5]) per the ADR/ADRP encoding,
/// op=1 selecting the page (vs byte) form. A `global_addr`'s page component is emitted
/// with `imm = 0` plus a relocation; a later task patches these bits once the symbol's
/// runtime address is known.
pub fn adrp(rd: Reg, imm: i21) u32 {
    const u: u21 = @bitCast(imm);
    const immlo: u32 = u & 0x3;
    const immhi: u32 = u >> 2;
    return 0x90000000 | (immlo << 29) | (immhi << 5) | n(rd);
}

/// `adr xd, label`: form a PC-relative address within +/-1 MiB.
pub fn adr(rd: Reg, imm: i21) u32 {
    const bits: u21 = @bitCast(imm);
    const immlo = @as(u32, bits & 0x3) << 29;
    const immhi = @as(u32, bits >> 2) << 5;
    return 0x10000000 | immlo | immhi | @as(u32, @backingInt(rd));
}

/// `br xn`: branch to the address held in a register.
pub fn br(rn: Reg) u32 {
    return 0xD61F0000 | (@as(u32, @backingInt(rn)) << 5);
}

/// `str wt, [xn, #off]` (32-bit store, `off` a multiple of 4).
pub fn strW(rt: Reg, rn: Reg, off: u14) u32 {
    return 0xB9000000 | ((@as(u32, off) >> 2) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr wt, [xn, #off]` (32-bit load).
pub fn ldrW(rt: Reg, rn: Reg, off: u14) u32 {
    return 0xB9400000 | ((@as(u32, off) >> 2) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr wt, [xn, xm, lsl #2]` (32-bit load with a scaled register offset).
pub fn ldrWReg(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0xB8607800 | (n(rm) << 16) | (n(rn) << 5) | n(rt);
}

/// `ldr wt, [xn, wm, uxtw #2]` (unsigned word index scaled by four).
pub fn ldrWRegUxtw(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0xB8605800 | (n(rm) << 16) | (n(rn) << 5) | n(rt);
}

/// `ldr wt, [xn, xm]` (word load with an unscaled byte offset).
pub fn ldrWRegUnscaled(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0xB8606800 | (n(rm) << 16) | (n(rn) << 5) | n(rt);
}

/// `ldrb wt, [xn, xm]` (byte load with an unscaled register offset).
pub fn ldrbReg(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0x38606800 | (n(rm) << 16) | (n(rn) << 5) | n(rt);
}

/// `ldrsb wt, [xn, xm]` (signed byte, extended to the 32-bit register).
pub fn ldrsbReg(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0x38E06800 | (n(rm) << 16) | (n(rn) << 5) | n(rt);
}

/// `ldrsw xt, [xn, #off]` (load a 32-bit word, sign-extended into the 64-bit register). `off`
/// is a byte offset, scaled by 4 (a multiple of 4). Used to read a signed `va_list` field
/// (`__gr_offs`/`__vr_offs`) whole into an X register so the negative value adds to a pointer.
pub fn ldrsw(rt: Reg, rn: Reg, off: u14) u32 {
    return 0xB9800000 | ((@as(u32, off) >> 2) << 10) | (n(rn) << 5) | n(rt);
}

/// `strb wt, [xn]` (store the low byte).
pub fn strb(rt: Reg, rn: Reg) u32 {
    return 0x39000000 | (n(rn) << 5) | n(rt);
}

/// `ldrsb wt, [xn]` (load a byte, sign-extended into the 32-bit register).
pub fn ldrsb(rt: Reg, rn: Reg) u32 {
    return 0x39C00000 | (n(rn) << 5) | n(rt);
}

/// `ldrb wt, [xn]` (load a byte, zero-extended).
pub fn ldrb(rt: Reg, rn: Reg) u32 {
    return 0x39400000 | (n(rn) << 5) | n(rt);
}

/// `strh wt, [xn]` (store the low halfword).
pub fn strh(rt: Reg, rn: Reg) u32 {
    return 0x79000000 | (n(rn) << 5) | n(rt);
}

/// `ldrh wt, [xn]` (load a halfword, zero-extended).
pub fn ldrh(rt: Reg, rn: Reg) u32 {
    return 0x79400000 | (n(rn) << 5) | n(rt);
}

/// `ldrsh wt, [xn]` (load a halfword, sign-extended into the 32-bit register).
pub fn ldrsh(rt: Reg, rn: Reg) u32 {
    return 0x79C00000 | (n(rn) << 5) | n(rt);
}

/// `strb wt, [xn, #off]` (store low byte, unsigned byte offset 0..4095, unscaled).
pub fn strbOff(rt: Reg, rn: Reg, off: u12) u32 {
    return 0x39000000 | (@as(u32, off) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldrb wt, [xn, #off]` (load byte, zero-extended, unscaled offset).
pub fn ldrbOff(rt: Reg, rn: Reg, off: u12) u32 {
    return 0x39400000 | (@as(u32, off) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldrsb wt, [xn, #off]` (load byte, sign-extended into the 32-bit register, unscaled offset).
pub fn ldrsbOff(rt: Reg, rn: Reg, off: u12) u32 {
    return 0x39C00000 | (@as(u32, off) << 10) | (n(rn) << 5) | n(rt);
}

/// `strh wt, [xn, #off]` (store low halfword, off a multiple of 2, scaled by 2).
pub fn strhOff(rt: Reg, rn: Reg, off: u13) u32 {
    return 0x79000000 | ((@as(u32, off) >> 1) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldrh wt, [xn, #off]` (load halfword, zero-extended, scaled by 2).
pub fn ldrhOff(rt: Reg, rn: Reg, off: u13) u32 {
    return 0x79400000 | ((@as(u32, off) >> 1) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldrsh wt, [xn, #off]` (load halfword, sign-extended into the 32-bit register, scaled by 2).
pub fn ldrshOff(rt: Reg, rn: Reg, off: u13) u32 {
    return 0x79C00000 | ((@as(u32, off) >> 1) << 10) | (n(rn) << 5) | n(rt);
}

/// `sdiv wd, wn, wm` (32-bit signed divide).
pub fn sdiv(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1AC00C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `udiv wd, wn, wm` (32-bit unsigned divide).
pub fn udiv(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1AC00800 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `msub wd, wn, wm, wa` (32-bit): wd = wa - wn*wm. Used to form a remainder.
pub fn msub(rd: Reg, rn: Reg, rm: Reg, ra: Reg) u32 {
    return 0x1B008000 | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

/// `lsl wd, wn, wm` (32-bit logical shift left by a register).
pub fn lslv(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1AC02000 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `lsr wd, wn, wm` (32-bit logical shift right by a register).
pub fn lsrv(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1AC02400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `asr wd, wn, wm` (32-bit arithmetic shift right by a register).
pub fn asrv(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x1AC02800 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn lslImm(rd: Reg, rn: Reg, shift: u6, wide: bool) u32 {
    const mask: u32 = if (wide) 63 else 31;
    const amount: u32 = shift;
    const immr = (mask + 1 - amount) & mask;
    const imms = mask - amount;
    const base: u32 = if (wide) 0xD3400000 else 0x53000000;
    return base | (immr << 16) | (imms << 10) | (n(rn) << 5) | n(rd);
}

pub fn lsrImm(rd: Reg, rn: Reg, shift: u6, wide: bool) u32 {
    const imms: u32 = if (wide) 63 else 31;
    const base: u32 = if (wide) 0xD3400000 else 0x53000000;
    return base | (@as(u32, shift) << 16) | (imms << 10) | (n(rn) << 5) | n(rd);
}

pub fn asrImm(rd: Reg, rn: Reg, shift: u6, wide: bool) u32 {
    const imms: u32 = if (wide) 63 else 31;
    const base: u32 = if (wide) 0x93400000 else 0x13000000;
    return base | (@as(u32, shift) << 16) | (imms << 10) | (n(rn) << 5) | n(rd);
}

// 64-bit (x-register) data processing. The `sf` bit (bit 31) widens the operation
// to 64 bits. These are needed for pointer/address arithmetic, which is 64-bit.
const sf64: u32 = 1 << 31;

pub const ShiftType = enum(u2) { lsl, lsr, asr, ror };

/// `add xd, xn, xm` (64-bit register add).
pub fn add64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | add(rd, rn, rm);
}

/// `sub xd, xn, xm` (64-bit register subtract).
pub fn sub64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | sub(rd, rn, rm);
}

/// `add wd, wn, wm, lsl #shift` (32-bit register add with a logical-left shift on the second
/// operand, shift in 0..63). imm6 sits at bits [15:10].
pub fn addShifted(rd: Reg, rn: Reg, rm: Reg, shift: u6) u32 {
    return addShiftedType(rd, rn, rm, shift, .lsl);
}

pub fn addShiftedType(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType) u32 {
    return add(rd, rn, rm) | (@as(u32, @backingInt(shift_type)) << 22) | (@as(u32, shift) << 10);
}

/// `add xd, xn, xm, lsl #shift` (64-bit).
pub fn addShifted64(rd: Reg, rn: Reg, rm: Reg, shift: u6) u32 {
    return sf64 | addShifted(rd, rn, rm, shift);
}

pub fn addShiftedType64(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType) u32 {
    return sf64 | addShiftedType(rd, rn, rm, shift, shift_type);
}

/// `sub wd, wn, wm, lsl #shift` (32-bit).
pub fn subShifted(rd: Reg, rn: Reg, rm: Reg, shift: u6) u32 {
    return subShiftedType(rd, rn, rm, shift, .lsl);
}

pub fn subShiftedType(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType) u32 {
    return sub(rd, rn, rm) | (@as(u32, @backingInt(shift_type)) << 22) | (@as(u32, shift) << 10);
}

/// `sub xd, xn, xm, lsl #shift` (64-bit).
pub fn subShifted64(rd: Reg, rn: Reg, rm: Reg, shift: u6) u32 {
    return sf64 | subShifted(rd, rn, rm, shift);
}

pub fn subShiftedType64(rd: Reg, rn: Reg, rm: Reg, shift: u6, shift_type: ShiftType) u32 {
    return sf64 | subShiftedType(rd, rn, rm, shift, shift_type);
}

/// `mul xd, xn, xm` (64-bit), i.e. `madd xd, xn, xm, xzr`.
pub fn mul64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | mul(rd, rn, rm);
}

/// `lsl xd, xn, xm` (64-bit logical shift left by a register).
pub fn lslv64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | lslv(rd, rn, rm);
}

/// `lsr xd, xn, xm` (64-bit logical shift right by a register).
pub fn lsrv64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | lsrv(rd, rn, rm);
}

/// `asr xd, xn, xm` (64-bit arithmetic shift right by a register).
pub fn asrv64(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sf64 | asrv(rd, rn, rm);
}

/// `csel wd, wn, wm, cond` (32-bit): wd = cond ? wn : wm.
pub fn csel(rd: Reg, rn: Reg, rm: Reg, cond: Cond) u32 {
    return 0x1A800000 | (n(rm) << 16) | (@as(u32, @backingInt(cond)) << 12) | (n(rn) << 5) | n(rd);
}

/// `csel xd, xn, xm, cond` (64-bit).
pub fn csel64(rd: Reg, rn: Reg, rm: Reg, cond: Cond) u32 {
    return sf64 | csel(rd, rn, rm, cond);
}

/// `csinc wd, wn, wm, cond`: select `wn` when cond is true, otherwise `wm + 1`.
pub fn csinc(rd: Reg, rn: Reg, rm: Reg, cond: Cond, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) |
        0x1A800400 |
        (n(rm) << 16) |
        (@as(u32, @backingInt(cond)) << 12) |
        (n(rn) << 5) |
        n(rd);
}

/// `cneg wd, wn, cond`, an alias of `csneg wd, wn, wn, invert(cond)`.
pub fn cneg(rd: Reg, rn: Reg, cond: Cond, wide: bool) u32 {
    return (if (wide) @as(u32, 1) << 31 else 0) |
        0x5A800400 |
        (n(rn) << 16) |
        (@as(u32, @backingInt(invertCond(cond))) << 12) |
        (n(rn) << 5) |
        n(rd);
}

// FP register operands are also indices 0..31, naming v0..v31 (s/d/h views). The scalar
// FP encodings carry a 2-bit `ftype` field at bits [23:22] selecting the operand precision.

/// The scalar-FP `ftype` selector (bits [23:22]). `single`/`double` are the base-ISA S/D
/// forms; `half` is the FEAT_FP16 H form for NATIVE 16-bit arithmetic. Callers that only ever
/// deal with f32/f64 (the pre-f16 world) pass `.single`/`.double`, whose bits are byte-identical
/// to the old `fpType(false)`/`fpType(true)`, so those encodings do not change. Only the native
/// f16 path (gated on the model's FEAT_FP16) passes `.half`.
pub const FKind = enum { single, double, half };

fn ftype(kind: FKind) u32 {
    return switch (kind) {
        .single => 0, // ftype = 00
        .double => @as(u32, 1) << 22, // ftype = 01
        .half => @as(u32, 3) << 22, // ftype = 11 (FEAT_FP16). H-form words confirmed with `as` on-host.
    };
}

/// `fadd`/`fsub`/`fmul`/`fdiv` (scalar single/double/half).
pub fn fadd(rd: Reg, rn: Reg, rm: Reg, kind: FKind) u32 {
    return 0x1E202800 | ftype(kind) | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fsub(rd: Reg, rn: Reg, rm: Reg, kind: FKind) u32 {
    return 0x1E203800 | ftype(kind) | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fmul(rd: Reg, rn: Reg, rm: Reg, kind: FKind) u32 {
    return 0x1E200800 | ftype(kind) | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fdiv(rd: Reg, rn: Reg, rm: Reg, kind: FKind) u32 {
    return 0x1E201800 | ftype(kind) | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

// Floating-point data-processing (3-source), base 0x1F000000: Rd = op(Rn*Rm, Ra), fused
// into a single instruction so the product is never separately rounded (one rounding
// instead of two). Layout: ftype (23:22) selects single/double as above, o1 (21) and o0
// (15) pick the variant, Rm (20:16), Ra (14:10, the accumulator), Rn (9:5), Rd (4:0).
// Confirmed against the running aarch64 host: assembled with `as`, disassembled with
// `objdump`, and executed to check the arithmetic (fmadd = Ra+Rn*Rm, fmsub = Ra-Rn*Rm,
// fnmsub = Rn*Rm-Ra), not just the bit layout copied from the ARM ARM.

// The fused 3-source ops are only ever emitted for f32/f64 (f16 fusion is disabled in isel, so
// the intermediate multiply still rounds to half per-op), so they keep a plain `dbl` selector.

/// `fmadd sd/dd, sn, sm, sa`: Rd = Ra + Rn*Rm (o1=0, o0=0).
pub fn fmadd(rd: Reg, rn: Reg, rm: Reg, ra: Reg, dbl: bool) u32 {
    return 0x1F000000 | ftype(if (dbl) .double else .single) | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

/// `fmsub sd/dd, sn, sm, sa`: Rd = Ra - Rn*Rm (o1=0, o0=1).
pub fn fmsub(rd: Reg, rn: Reg, rm: Reg, ra: Reg, dbl: bool) u32 {
    return 0x1F008000 | ftype(if (dbl) .double else .single) | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

/// `fnmsub sd/dd, sn, sm, sa`: Rd = Rn*Rm - Ra (o1=1, o0=1).
pub fn fnmsub(rd: Reg, rn: Reg, rm: Reg, ra: Reg, dbl: bool) u32 {
    return 0x1F208000 | ftype(if (dbl) .double else .single) | (n(rm) << 16) | (n(ra) << 10) | (n(rn) << 5) | n(rd);
}

// NEON: 128-bit vectors (the v0..v31 registers, Q view).

/// `ldr qt, [xn, #off]` / `str qt, [xn, #off]`: a 128-bit SIMD&FP load/store. `off` is a
/// byte offset, scaled by 16 (so it must be 16-aligned), 0 for the common `[xn]` case.
pub fn ldrQ(rt: Reg, rn: Reg, off: u16) u32 {
    return 0x3DC00000 | ((@as(u32, off) >> 4) << 10) | (n(rn) << 5) | n(rt);
}
pub fn strQ(rt: Reg, rn: Reg, off: u16) u32 {
    return 0x3D800000 | ((@as(u32, off) >> 4) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr qt, [xn], #imm` / `str qt, [xn], #imm`: post-indexed 128-bit SIMD&FP memory access.
/// `imm` is an unscaled signed 9-bit byte offset.
pub fn ldrQPost(rt: Reg, rn: Reg, imm: i16) u32 {
    const imm9: u32 = @as(u32, @bitCast(@as(i32, imm))) & 0x1FF;
    return 0x3CC00400 | (imm9 << 12) | (n(rn) << 5) | n(rt);
}
pub fn strQPost(rt: Reg, rn: Reg, imm: i16) u32 {
    const imm9: u32 = @as(u32, @bitCast(@as(i32, imm))) & 0x1FF;
    return 0x3C800400 | (imm9 << 12) | (n(rn) << 5) | n(rt);
}

/// `ld4 {vt.4s-v(t+3).4s}, [xn]` / `st4 ...`: deinterleave or interleave four streams of
/// 32-bit lanes. The four vector registers are consecutive modulo 32, as required by A64.
pub fn ld4S4(rt: Reg, rn: Reg) u32 {
    return 0x4C400800 | (n(rn) << 5) | n(rt);
}
pub fn st4S4(rt: Reg, rn: Reg) u32 {
    return 0x4C000800 | (n(rn) << 5) | n(rt);
}

/// `st4 {vt.4s-v(t+3).4s}, [xn], #64`: interleave four streams and advance the base by one
/// complete 4x128-bit structure group.
pub fn st4S4Post(rt: Reg, rn: Reg) u32 {
    return 0x4C9F0800 | (n(rn) << 5) | n(rt);
}

/// NEON `fadd`/`fsub`/`fmul`/`fdiv` Vd.4S, Vn.4S, Vm.4S: lane-wise over 4 single-precision
/// floats packed in a 128-bit register.
pub fn faddVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E20D400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fsubVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA0D400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fmulVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E20DC00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn fdivVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E20FC00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `fmla Vd.4S, Vn.4S, Vm.4S`: Vd = Vd + Vn*Vm (ACCUMULATES into Vd, like sdot/udot,
/// so the caller must place the running value in `rd` before this executes). Confirmed
/// against this aarch64 host: assembled with `as`, disassembled with `objdump` for the bit
/// layout, and executed (lanes [2,3,4,5]*[10,10,10,10]+[1,1,1,1] -> [21,31,41,51]) to check
/// the arithmetic, not just copied from the ARM ARM.
pub fn fmlaVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E20CC00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `fmls Vd.4S, Vn.4S, Vm.4S`: Vd = Vd - Vn*Vm (ACCUMULATES into Vd). Bit 23 set over
/// `fmlaVec`. Confirmed the same way (lanes [100]*4 - [2,3,4,5]*[10,10,10,10] -> [80,70,60,50]).
pub fn fmlsVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA0CC00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `fneg Vd.4S, Vn.4S`: lane-wise floating-point negate over 4 single floats.
pub fn fnegVec(rd: Reg, rn: Reg) u32 {
    return 0x6EA0F800 | (n(rn) << 5) | n(rd);
}

/// NEON `fsqrt Vd.4S, Vn.4S`: lane-wise floating-point square root over 4 single floats.
pub fn fsqrtVec(rd: Reg, rn: Reg) u32 {
    return 0x6EA1F800 | (n(rn) << 5) | n(rd);
}

/// NEON `fmin Vd.4S, Vn.4S, Vm.4S`: lane-wise minimum (IEEE min) over 4 single floats.
pub fn fminVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4EA0F400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `fmax Vd.4S, Vn.4S, Vm.4S`: lane-wise maximum (IEEE max) over 4 single floats.
pub fn fmaxVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E20F400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

// NEON lane-wise floating-point compares produce a per-lane MASK (all-ones 0xFFFFFFFF
// when the relation holds, all-zeros otherwise) - exactly what `bsl` consumes for a
// branch-free masked blend. `fcmeq`/`fcmgt`/`fcmge` are the >, >=, == primitives.
// <, <=, != are formed by swapping operands or by `mvn`-ing an `fcmeq`.

/// NEON `fcmeq Vd.4S, Vn.4S, Vm.4S`: per-lane equal mask.
pub fn fcmeqVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E20E400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `cmeq vd.4s, vn.4s, vm.4s`: integer equality masks.
pub fn cmeqVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6EA08C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn cmeqVecI8(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E208C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}
pub fn dupByteFromGpr(rd: Reg, rn: Reg) u32 {
    return 0x4E010C00 | (n(rn) << 5) | n(rd);
}
pub fn addv16B(rd: Reg, rn: Reg) u32 {
    return 0x4E31B800 | (n(rn) << 5) | n(rd);
}

/// Widen the low byte or halfword lanes with SSHLL/USHLL #0.
pub fn extendVec(rd: Reg, rn: Reg, from_bits: u16, signed: bool) u32 {
    std.debug.assert(from_bits == 8 or from_bits == 16);
    return (if (signed) @as(u32, 0x0F00A400) else 0x2F00A400) |
        (@as(u32, from_bits) << 16) | (n(rn) << 5) | n(rd);
}

test "integer lane equality and widening encodings" {
    try std.testing.expectEqual(@as(u32, 0x6EA28C20), cmeqVecI32(.x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x2F08A420), extendVec(.x0, .x1, 8, false));
    try std.testing.expectEqual(@as(u32, 0x0F08A462), extendVec(.x2, .x3, 8, true));
    try std.testing.expectEqual(@as(u32, 0x2F10A4A4), extendVec(.x4, .x5, 16, false));
    try std.testing.expectEqual(@as(u32, 0x0F10A4E6), extendVec(.x6, .x7, 16, true));
}

/// NEON `fcmgt Vd.4S, Vn.4S, Vm.4S`: per-lane greater-than mask (Vn > Vm).
pub fn fcmgtVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6EA0E400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `fcmge Vd.4S, Vn.4S, Vm.4S`: per-lane greater-or-equal mask (Vn >= Vm).
pub fn fcmgeVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E20E400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `mvn Vd.16B, Vn.16B` (alias of `not`): bitwise complement of a whole 128-bit
/// register. Turns an `fcmeq` mask into a `!=` mask, or inverts any lane mask.
pub fn mvnVec(rd: Reg, rn: Reg) u32 {
    return 0x6E205800 | (n(rn) << 5) | n(rd);
}

/// NEON `bsl Vd.16B, Vn.16B, Vm.16B`: per-bit select - Vd = (Vn & Vd) | (Vm & ~Vd).
/// With Vd holding a lane mask, this picks Vn's lane where the mask is set, Vm's where
/// clear: the branch-free masked blend for a vectorized OpSelect / if-then-else.
pub fn bslVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E601C00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `dup Vd.4S, Wn`: splat a 32-bit general register into all 4 lanes of a vector.
/// Materializes a scalar (an interpolated varying, a constant) as a 4-lane vector.
pub fn dupFromGpr(rd: Reg, rn: Reg) u32 {
    return 0x4E040C00 | (n(rn) << 5) | n(rd);
}

/// NEON `dup Vd.4S, Vn.s[index]`: splat single-precision lane `index` across all 4 lanes.
pub fn dupVecLane(rd: Reg, rn: Reg, index: u2) u32 {
    const imm5: u32 = (@as(u32, index) << 3) | 0b100; // S element: index in bits[4:3]
    return 0x4E000400 | (imm5 << 16) | (n(rn) << 5) | n(rd);
}

/// `dup sd, vn.s[index]`: copy single-precision lane `index` of a vector to a scalar
/// register (the FP register file's S view). The standard way to extract a NEON lane.
pub fn dupLane(rd: Reg, rn: Reg, index: u2) u32 {
    const imm5: u32 = (@as(u32, index) << 3) | 0b100; // S element: index in bits[4:3]
    return 0x5E000400 | (imm5 << 16) | (n(rn) << 5) | n(rd);
}

/// `ins vd.s[lane], vn.s[0]`: insert single-precision lane 0 of `vn` into lane `lane` of
/// `vd`. The standard way to build a NEON vector from scalar registers a lane at a time.
pub fn insLane(rd: Reg, lane: u2, rn: Reg) u32 {
    const imm5: u32 = (@as(u32, lane) << 3) | 0b100; // destination S element
    return 0x6E000400 | (imm5 << 16) | (n(rn) << 5) | n(rd); // imm4 = 0 -> source lane 0
}

/// `umov wd, vn.s[index]`: move 32-bit lane `index` of a vector into a general register.
/// The GPR counterpart of `dupLane`, for extracting an integer lane instead of a float one.
/// One instruction covers both signed and unsigned 32-bit elements: the element already
/// fills the whole destination width, so there is no sign bit left to extend and the
/// signed `smov` form is never needed at this width.
pub fn umovLane(rd: Reg, rn: Reg, index: u2) u32 {
    const imm5: u32 = (@as(u32, index) << 3) | 0b100; // S element: index in bits[4:3]
    return 0x0E003C00 | (imm5 << 16) | (n(rn) << 5) | n(rd);
}

/// `ins vd.s[lane], wn`: insert a general register into lane `lane` of a vector. The GPR
/// counterpart of `insLane`, for building an integer vector lane by lane.
pub fn insLaneFromGpr(rd: Reg, lane: u2, rn: Reg) u32 {
    const imm5: u32 = (@as(u32, lane) << 3) | 0b100; // destination S element
    return 0x4E001C00 | (imm5 << 16) | (n(rn) << 5) | n(rd);
}

/// `addv sd, vn.4s` (Advanced SIMD across lanes, integer ADDV, 32-bit): sum all 4 lanes of an
/// integer vector into a scalar. The sum lands in an S register, not a general register, so a
/// caller after an i32 result still needs `umovLane` to cross into the GPR file. Golden word
/// obtained by assembling `addv s0, v1.4s` with `as` and disassembling with `objdump` on this
/// aarch64 host: 0x4EB1B820, with `n(rn) << 5` (0x20) subtracted for the zero-register base.
pub fn addv(rd: Reg, rn: Reg) u32 {
    return 0x4EB1B800 | (n(rn) << 5) | n(rd);
}

/// `cnt vd.8b, vn.8b`: count set bits in each byte of the low 64 bits.
pub fn cnt8B(rd: Reg, rn: Reg) u32 {
    return 0x0E205800 | (n(rn) << 5) | n(rd);
}

/// `addv bd, vn.8b`: sum the eight byte lanes into the low byte.
pub fn addv8B(rd: Reg, rn: Reg) u32 {
    return 0x0E31B800 | (n(rn) << 5) | n(rd);
}

test "byte population-count and horizontal-sum encodings" {
    try std.testing.expectEqual(@as(u32, 0x0E205820), cnt8B(.x0, .x1));
    try std.testing.expectEqual(@as(u32, 0x0E205B18), cnt8B(.x24, .x24));
    try std.testing.expectEqual(@as(u32, 0x0E31B820), addv8B(.x0, .x1));
    try std.testing.expectEqual(@as(u32, 0x0E31BB18), addv8B(.x24, .x24));
}

/// `faddp vd.4s, vn.4s, vm.4s`: pairwise-add lanes across the two operands. With `vn` and `vm`
/// the same register, `Vd = [n0+n1, n2+n3, n0+n1, n2+n3]`, the first half of a 4-lane horizontal
/// float sum (there is no 4S-wide `faddv`). `faddpScalar` finishes the reduction. Golden word from
/// assembling `faddp v0.4s, v1.4s, v2.4s` with `as` and disassembling with `objdump`: 0x6E22D420,
/// with `n(rm) << 16` and `n(rn) << 5` subtracted for the zero-register base.
pub fn faddpVec(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E20D400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// `faddp sd, vn.2s`: pairwise-add the low two lanes of `vn` into a scalar. Paired with
/// `faddpVec(t, v, v)`, `faddpScalar(d, t)` computes `(n0+n1)+(n2+n3)`, the full 4-lane sum in the
/// same pairwise order `expandVectorLanes`'s tree uses. Golden word from assembling
/// `faddp s0, v1.2s` with `as` and disassembling with `objdump`: 0x7E30D820, with `n(rn) << 5`
/// subtracted for the zero-register base.
pub fn faddpScalar(rd: Reg, rn: Reg) u32 {
    return 0x7E30D800 | (n(rn) << 5) | n(rd);
}

/// `mov vd.16b, vn.16b` (an alias for `orr vd.16b, vn.16b, vn.16b`): copy a whole 128-bit
/// vector register. Use this for vector register moves. `fmovReg` only copies 64 bits.
pub fn movVec(rd: Reg, rn: Reg) u32 {
    return 0x4EA01C00 | (n(rn) << 16) | (n(rn) << 5) | n(rd);
}

/// `ins vd.d[1], xn` (INS general): write the high 64-bit lane of a vector register from a GPR.
/// With `fmov d, x` (which sets the low lane and zeroes the high) it assembles a 128-bit value
/// from two 64-bit halves, the way a binary128 (`f128`) constant is built (low half first).
pub fn insD1FromGpr(rd: Reg, rn: Reg) u32 {
    return 0x4E181C00 | (n(rn) << 5) | n(rd);
}

/// NEON `sdot Vd.4S, Vn.16B, Vm.16B` (Altra: `features.aarch64.dotprod`): the 4-way
/// signed INT8 dot-product-accumulate. For each 32-bit lane d in 0..3, Vd[d] +=
/// sum over k in 0..3 of sext(Vn.b[4d+k]) * sext(Vm.b[4d+k]). ACCUMULATES into Vd,
/// so the caller must place the running sum in `rd` before this executes.
pub fn sdot(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4E809400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// NEON `udot Vd.4S, Vn.16B, Vm.16B`: the unsigned form of `sdot` (zero-extends each
/// int8 lane instead of sign-extending). Bit 29 (U) is the only difference from `sdot`.
pub fn udot(rd: Reg, rn: Reg, rm: Reg) u32 {
    return sdot(rd, rn, rm) | (1 << 29);
}

/// `fcmp sn, sm` / `fcmp dn, dm` / `fcmp hn, hm`: set the flags from a floating-point compare.
pub fn fcmp(rn: Reg, rm: Reg, kind: FKind) u32 {
    return 0x1E202000 | ftype(kind) | (n(rm) << 16) | (n(rn) << 5);
}

/// `fcsel dd, dn, dm, cond` (and single/half forms): dd = cond ? dn : dm.
pub fn fcsel(rd: Reg, rn: Reg, rm: Reg, cond: Cond, kind: FKind) u32 {
    return 0x1E200C00 | ftype(kind) | (n(rm) << 16) | (@as(u32, @backingInt(cond)) << 12) | (n(rn) << 5) | n(rd);
}

/// `fmov dd, dn` (a 64-bit FP register move, copies the low 64 bits, which covers
/// both the single and double views).
pub fn fmovReg(rd: Reg, rn: Reg) u32 {
    return 0x1E604000 | (n(rn) << 5) | n(rd);
}

/// `fmov sd, wn` / `fmov dd, xn`: move general-register bits into an FP register.
pub fn fmovFromGpr(rd: Reg, rn: Reg, dbl: bool) u32 {
    return if (dbl) 0x9E670000 | (n(rn) << 5) | n(rd) else 0x1E270000 | (n(rn) << 5) | n(rd);
}

/// `fmov wd/xd, sn/dn`: move FP-register bits into a general register (reinterpret).
pub fn fmovToGpr(rd: Reg, rn: Reg, dbl: bool) u32 {
    return if (dbl) 0x9E660000 | (n(rn) << 5) | n(rd) else 0x1E260000 | (n(rn) << 5) | n(rd);
}

/// `fmov hd, wn` (FEAT_FP16): move the low 16 bits of a general register into the H view,
/// materializing a NATIVE half from its raw IEEE bit pattern. ftype=11, sf=0, opcode=111.
/// Confirmed: fmov h0,w1 -> 0x1EE70020 (`as`/`objdump` on this aarch64 host).
pub fn fmovHfromGpr(rd: Reg, rn: Reg) u32 {
    return 0x1EE70000 | (n(rn) << 5) | n(rd);
}

/// `fsqrt sd/dd, sn/dn`.
pub fn fsqrt(rd: Reg, rn: Reg, dbl: bool) u32 {
    return (if (dbl) @as(u32, 0x1E61C000) else 0x1E21C000) | (n(rn) << 5) | n(rd);
}

/// `frint<mode> sd/dd, sn/dn`: round to integral float. `base` selects the mode
/// (frintn nearest-even, frintp +inf, frintm -inf, frintz toward-zero).
fn frint(base: u32, rd: Reg, rn: Reg, dbl: bool) u32 {
    return (if (dbl) base | 0x00400000 else base) | (n(rn) << 5) | n(rd);
}
pub fn frintn(rd: Reg, rn: Reg, dbl: bool) u32 {
    return frint(0x1E244000, rd, rn, dbl);
}
pub fn frintp(rd: Reg, rn: Reg, dbl: bool) u32 {
    return frint(0x1E24C000, rd, rn, dbl);
}
pub fn frintm(rd: Reg, rn: Reg, dbl: bool) u32 {
    return frint(0x1E254000, rd, rn, dbl);
}
pub fn frintz(rd: Reg, rn: Reg, dbl: bool) u32 {
    return frint(0x1E25C000, rd, rn, dbl);
}

/// `scvtf`/`ucvtf` sd/dd/hd, wn: convert a 32-bit integer to floating point. `kind` selects the
/// destination precision (`.half` is the native FEAT_FP16 `scvtf hd, wn`, confirmed on-host).
pub fn cvtIntToFloat(rd: Reg, rn: Reg, kind: FKind, signed: bool) u32 {
    const base: u32 = if (signed) 0x1E220000 else 0x1E230000;
    return base | ftype(kind) | (n(rn) << 5) | n(rd);
}

/// `fcvtzs`/`fcvtzu` wd, sn/dn/hn: convert floating point to a 32-bit integer (round toward
/// zero). `kind` selects the SOURCE precision (`.half` is the native FEAT_FP16 `fcvtzs wd, hn`).
pub fn cvtFloatToInt(rd: Reg, rn: Reg, kind: FKind, signed: bool) u32 {
    const base: u32 = if (signed) 0x1E380000 else 0x1E390000;
    return base | ftype(kind) | (n(rn) << 5) | n(rd);
}

/// `fcvt`: single<->double precision conversion. `to_double` widens s->d, else d->s.
pub fn fcvt(rd: Reg, rn: Reg, to_double: bool) u32 {
    return if (to_double) 0x1E22C000 | (n(rn) << 5) | n(rd) else 0x1E624000 | (n(rn) << 5) | n(rd);
}

// Half-precision FCVT (float<->float). These are BASE-ISA (Armv8.0-A): only half-precision
// *arithmetic* needs FEAT_FP16, the precision conversions do not. The f16 emulation holds a
// half value as its f32 widening in an S register, so `fcvtSfromH` recovers that widening at
// an f16 memory boundary and `fcvtHfromS`/`fcvtHfromD` perform the round-to-nearest-even to
// half that every f16 result / narrowing convert must do. FCVT layout: ftype (23:22) = source
// precision (00 single, 01 double, 11 half), opc (16:15) = destination precision (00 single,
// 01 double, 11 half). Golden words confirmed with `as`/`objdump` on this aarch64 host.

/// `fcvt sd, hn` (widen an IEEE half in the H view to single, exact). ftype=11 (half source),
/// opc=00 (single dest). Confirmed: fcvt s0,h0 -> 0x1EE24000.
pub fn fcvtSfromH(rd: Reg, rn: Reg) u32 {
    return 0x1EE24000 | (n(rn) << 5) | n(rd);
}

/// `fcvt hd, sn` (narrow a single to an IEEE half, round-to-nearest-even). ftype=00 (single
/// source), opc=11 (half dest). Confirmed: fcvt h0,s0 -> 0x1E23C000.
pub fn fcvtHfromS(rd: Reg, rn: Reg) u32 {
    return 0x1E23C000 | (n(rn) << 5) | n(rd);
}

/// `fcvt hd, dn` (narrow a double directly to an IEEE half, single round-to-nearest-even).
/// Used for f64->f16 so the result rounds ONCE (matching Zig's `@as(f16, d)`), rather than
/// double-rounding through single. ftype=01 (double source), opc=11 (half dest). Confirmed:
/// fcvt h0,d0 -> 0x1E63C000.
pub fn fcvtHfromD(rd: Reg, rn: Reg) u32 {
    return 0x1E63C000 | (n(rn) << 5) | n(rd);
}

/// `fcvt dd, hn` (widen a native IEEE half in the H view directly to double, exact - a half is
/// exactly representable in double). Used only by the native f16 path for f16->f64; the emulation
/// path widens the S-held f32 form with the base `fcvt d,s` instead. ftype=11 (half source),
/// opc=01 (double dest). Confirmed: fcvt d0,h1 -> 0x1EE2C020 (`as`/`objdump` on-host).
pub fn fcvtDfromH(rd: Reg, rn: Reg) u32 {
    return 0x1EE2C000 | (n(rn) << 5) | n(rd);
}

/// `str st/dt, [xn, #off]` (FP store).
pub fn strFp(rt: Reg, rn: Reg, off: u15, dbl: bool) u32 {
    return if (dbl)
        0xFD000000 | ((@as(u32, off) >> 3) << 10) | (n(rn) << 5) | n(rt)
    else
        0xBD000000 | ((@as(u32, off) >> 2) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr st/dt, [xn, #off]` (FP load).
pub fn ldrFp(rt: Reg, rn: Reg, off: u15, dbl: bool) u32 {
    return if (dbl)
        0xFD400000 | ((@as(u32, off) >> 3) << 10) | (n(rn) << 5) | n(rt)
    else
        0xBD400000 | ((@as(u32, off) >> 2) << 10) | (n(rn) << 5) | n(rt);
}

/// `ldr ht, [xn, #off]` (16-bit SIMD&FP load, size=01; `off` a multiple of 2). Reads a
/// 16-bit IEEE-half memory object into the H view. This is the SIMD&FP form (target is an
/// h-register), distinct from the GPR `ldrh` above (target is a w-register). Confirmed:
/// ldr h0,[x0] -> 0x7D400000, ldr h1,[x2,#8] -> 0x7D401041.
pub fn ldrHfp(rt: Reg, rn: Reg, off: u13) u32 {
    // The immediate is scaled by the 2-byte access size, so a byte offset must be halfword
    // aligned; an odd offset would silently lose its low bit here. Callers only pass 0 today.
    std.debug.assert(off % 2 == 0);
    return 0x7D400000 | ((@as(u32, off) >> 1) << 10) | (n(rn) << 5) | n(rt);
}

/// `str ht, [xn, #off]` (16-bit SIMD&FP store; `off` a multiple of 2). Writes the H view of
/// an already-half value to a 16-bit IEEE-half memory object. Confirmed: str h0,[x0] ->
/// 0x7D000000.
pub fn strHfp(rt: Reg, rn: Reg, off: u13) u32 {
    std.debug.assert(off % 2 == 0); // halfword-aligned; see ldrHfp
    return 0x7D000000 | ((@as(u32, off) >> 1) << 10) | (n(rn) << 5) | n(rt);
}

test "known A64 encodings" {
    // Confirmed by native JIT execution: `add w0, w0, #42` and `ret`.
    try std.testing.expectEqual(@as(u32, 0x1100A800), addImm(.x0, .x0, 42));
    try std.testing.expectEqual(@as(u32, 0xD65F03C0), ret());
    // `movz w0, #42` (used as a JIT smoke-test instruction).
    try std.testing.expectEqual(@as(u32, 0x52800540), movz(.x0, 42, 0));
}

test "smulh / umulh encoding (high half of a 64x64 product)" {
    try std.testing.expectEqual(@as(u32, 0x9b4a7d28), smulh(.x8, .x9, .x10));
    try std.testing.expectEqual(@as(u32, 0x9bca7d28), umulh(.x8, .x9, .x10));
}

test "smull / umull encoding (widening 32-bit product)" {
    try std.testing.expectEqual(@as(u32, 0x9B297CEC), smull(.x12, .x7, .x9));
    try std.testing.expectEqual(@as(u32, 0x9BA97CEC), umull(.x12, .x7, .x9));
}

test "sbfm / ubfm encoding (sign/zero-extend a narrower value)" {
    // sbfm x8, x9, #0, #31 is the `sxtw x8, w9` alias (sign-extend a word); ubfm the zero-extend.
    try std.testing.expectEqual(@as(u32, 0x93407d28), sbfm(.x8, .x9, 0, 31));
    try std.testing.expectEqual(@as(u32, 0xd3407d28), ubfm(.x8, .x9, 0, 31));
    try std.testing.expectEqual(@as(u32, 0x93401d28), sbfm(.x8, .x9, 0, 7)); // sxtb
    try std.testing.expectEqual(@as(u32, 0x530b5528), ubfx(.x8, .x9, 11, 11, false));
}

test "immediate shift encoding" {
    try std.testing.expectEqual(@as(u32, 0x531a642a), lslImm(.x10, .x1, 6, false));
    try std.testing.expectEqual(@as(u32, 0xd360fd6c), lsrImm(.x12, .x11, 32, true));
    try std.testing.expectEqual(@as(u32, 0x13037c20), asrImm(.x0, .x1, 3, false));
}

test "nop encoding" {
    try std.testing.expectEqual(@as(u32, 0xD503201F), nop());
}

test "prfm encoding" {
    // prfm pldl1keep, [x0]  ->  0xF9800000 | (0 << 5) = 0xF9800000
    try std.testing.expectEqual(@as(u32, 0xF9800000), prfm(.x0));
    // prfm pldl1keep, [x5]  ->  0xF9800000 | (5 << 5) = 0xF98000A0
    try std.testing.expectEqual(@as(u32, 0xF98000A0), prfm(.x5));
    try std.testing.expectEqual(@as(u32, 0xF98300A0), prfmOff(.x5, 1536));
    try std.testing.expectEqual(@as(u32, 0xF9BFFC00), prfmOff(.x0, 32760));
}

test "B.cond conditional-branch encoding" {
    // Hand-computed from the bit layout: 0x54000000 | (imm19<<5) | cond, imm19 = off/4.
    // b.lt .+0  -> imm19=0, cond=lt(11) -> 0x5400000B
    try std.testing.expectEqual(@as(u32, 0x5400000B), bcc(.lt, 0));
    // b.eq .+8  -> imm19=2, cond=eq(0)  -> 0x54000000 | (2<<5) = 0x54000040
    try std.testing.expectEqual(@as(u32, 0x54000040), bcc(.eq, 8));
    // b.gt .+12 -> imm19=3, cond=gt(12) -> 0x54000060 | 0x0C = 0x5400006C
    try std.testing.expectEqual(@as(u32, 0x5400006C), bcc(.gt, 12));
    // b.ge .-4  -> imm19=-1 (0x7FFFF), cond=ge(10) -> 0x54FFFFE0 | 0x0A = 0x54FFFFEA
    try std.testing.expectEqual(@as(u32, 0x54FFFFEA), bcc(.ge, -4));
    // bit[4] is always 0 (distinguishes B.cond from the consistent-conditional forms).
    try std.testing.expectEqual(@as(u32, 0), bcc(.hi, 20) & 0x10);
}

test "NEON vector op encodings" {
    // Cross-checked against the ARM A64 reference encodings (.4S form, v0/v1/v2).
    try std.testing.expectEqual(@as(u32, 0x6EA0F800), fnegVec(.x0, .x0)); // fneg v0.4s, v0.4s
    try std.testing.expectEqual(@as(u32, 0x6EA1F800), fsqrtVec(.x0, .x0)); // fsqrt v0.4s, v0.4s
    try std.testing.expectEqual(@as(u32, 0x4EA2F400), fminVec(.x0, .x0, .x2)); // fmin v0.4s,v0.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x4E22F420), fmaxVec(.x0, .x1, .x2)); // fmax v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x4E22E420), fcmeqVec(.x0, .x1, .x2)); // fcmeq v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x6EA2E420), fcmgtVec(.x0, .x1, .x2)); // fcmgt v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x6E22E420), fcmgeVec(.x0, .x1, .x2)); // fcmge v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x6E621C20), bslVec(.x0, .x1, .x2)); // bsl v0.16b,v1.16b,v2.16b
    try std.testing.expectEqual(@as(u32, 0x6E024020), extVec(.x0, .x1, .x2, 8)); // ext v0.16b,v1.16b,v2.16b,#8
    try std.testing.expectEqual(@as(u32, 0x4E040C20), dupFromGpr(.x0, .x1)); // dup v0.4s, w1
    try std.testing.expectEqual(@as(u32, 0x4E140420), dupVecLane(.x0, .x1, 2)); // dup v0.4s, v1.s[2]
    try std.testing.expectEqual(@as(u32, 0x6E205820), mvnVec(.x0, .x1)); // mvn v0.16b, v1.16b
    // INS general (`ins vd.d[1], xn`): the high-lane insert that builds the top 64 bits of an
    // f128 constant. rd bits[4:0], rn bits[9:5]; the base 0x4E181C00 has every register field 0.
    try std.testing.expectEqual(@as(u32, 0x4E181C20), insD1FromGpr(.x0, .x1)); // ins v0.d[1], x1
    try std.testing.expectEqual(@as(u32, 0x4E181D34), insD1FromGpr(.x20, .x9)); // ins v20.d[1], x9
    try std.testing.expectEqual(@as(u32, 0x0E043C00), umovLane(.x0, .x0, 0)); // umov w0, v0.s[0]
    try std.testing.expectEqual(@as(u32, 0x0E1C3C61), umovLane(.x1, .x3, 3)); // umov w1, v3.s[3]
    try std.testing.expectEqual(@as(u32, 0x4E041C00), insLaneFromGpr(.x0, 0, .x0)); // ins v0.s[0], w0
    try std.testing.expectEqual(@as(u32, 0x4E1C1C61), insLaneFromGpr(.x1, 3, .x3)); // ins v1.s[3], w3
}

test "addv/faddp horizontal-reduce encodings" {
    // Golden words obtained by assembling with `as` and disassembling with `objdump` on this
    // aarch64 host (see the doc comments in encode.zig for the derivation).
    try std.testing.expectEqual(@as(u32, 0x4EB1B820), addv(.x0, .x1)); // addv s0, v1.4s
    try std.testing.expectEqual(@as(u32, 0x4EB1B862), addv(.x2, .x3)); // addv s2, v3.4s
    try std.testing.expectEqual(@as(u32, 0x6E22D420), faddpVec(.x0, .x1, .x2)); // faddp v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x6E25D4A4), faddpVec(.x4, .x5, .x5)); // faddp v4.4s,v5.4s,v5.4s
    try std.testing.expectEqual(@as(u32, 0x7E30D820), faddpScalar(.x0, .x1)); // faddp s0, v1.2s
    try std.testing.expectEqual(@as(u32, 0x7E30D883), faddpScalar(.x3, .x4)); // faddp s3, v4.2s
}

test "FMLA/FMLS vector encodings (NEON accumulate-into-Vd)" {
    // Golden words obtained by assembling `fmla/fmls v{0,1}.4s, v{1,2}.4s, v{2,3}.4s` with
    // `as` and disassembling with `objdump` on this aarch64 host.
    try std.testing.expectEqual(@as(u32, 0x4E22CC20), fmlaVec(.x0, .x1, .x2)); // fmla v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x4E23CC41), fmlaVec(.x1, .x2, .x3)); // fmla v1.4s,v2.4s,v3.4s
    try std.testing.expectEqual(@as(u32, 0x4EA2CC20), fmlsVec(.x0, .x1, .x2)); // fmls v0.4s,v1.4s,v2.4s
    try std.testing.expectEqual(@as(u32, 0x4EA3CC41), fmlsVec(.x1, .x2, .x3)); // fmls v1.4s,v2.4s,v3.4s
}

test "SDOT/UDOT encodings (Altra INT8 dot-product)" {
    // Cross-checked against the ARM A64 reference encoding (Vd.4S, Vn.16B, Vm.16B):
    // sdot v0.4s, v0.4s, v0.4s -> 0x4E809400, the fixed base with every register field zero.
    try std.testing.expectEqual(@as(u32, 0x4E809400), sdot(.x0, .x0, .x0));
    // udot is sdot with bit 29 (U) set.
    try std.testing.expectEqual(@as(u32, 0x6E809400), udot(.x0, .x0, .x0));
    // Distinct rd/rn/rm pins the field positions: rd bits[4:0], rn bits[9:5], rm bits[20:16].
    // sdot v1.4s, v2.4s, v3.4s -> 0x4E809400 | (3<<16) | (2<<5) | 1 = 0x4E839441
    try std.testing.expectEqual(@as(u32, 0x4E839441), sdot(.x1, .x2, .x3));
    // udot v1.4s, v2.4s, v3.4s -> the same fields, U set: 0x6E839441
    try std.testing.expectEqual(@as(u32, 0x6E839441), udot(.x1, .x2, .x3));
}

test "fused multiply-add/sub encodings (fmadd/fmsub/fnmsub)" {
    // Golden words obtained by assembling `fmadd/fmsub/fnmsub {s,d}0, {s,d}1, {s,d}2, {s,d}3`
    // with `as` and disassembling with `objdump` on this aarch64 host, then confirmed to
    // compute the right value by executing each variant (fmadd = Ra+Rn*Rm, fmsub = Ra-Rn*Rm,
    // fnmsub = Rn*Rm-Ra) - not just copied from the ARM ARM bit layout.
    try std.testing.expectEqual(@as(u32, 0x1f020c20), fmadd(.x0, .x1, .x2, .x3, false)); // fmadd s0,s1,s2,s3
    try std.testing.expectEqual(@as(u32, 0x1f420c20), fmadd(.x0, .x1, .x2, .x3, true)); // fmadd d0,d1,d2,d3
    try std.testing.expectEqual(@as(u32, 0x1f028c20), fmsub(.x0, .x1, .x2, .x3, false)); // fmsub s0,s1,s2,s3
    try std.testing.expectEqual(@as(u32, 0x1f428c20), fmsub(.x0, .x1, .x2, .x3, true)); // fmsub d0,d1,d2,d3
    try std.testing.expectEqual(@as(u32, 0x1f228c20), fnmsub(.x0, .x1, .x2, .x3, false)); // fnmsub s0,s1,s2,s3
    try std.testing.expectEqual(@as(u32, 0x1f628c20), fnmsub(.x0, .x1, .x2, .x3, true)); // fnmsub d0,d1,d2,d3
}

test "half-precision FCVT encodings (base-ISA widen/narrow for the f16 emulation)" {
    // Golden words obtained by assembling each `fcvt` with `as` and disassembling with
    // `objdump` on this aarch64 host, then confirmed to widen/narrow correctly by executing
    // the f16 differentials in tests/native.zig, not just copied from the ARM ARM bit layout.
    try std.testing.expectEqual(@as(u32, 0x1EE24000), fcvtSfromH(.x0, .x0)); // fcvt s0, h0
    try std.testing.expectEqual(@as(u32, 0x1EE240E5), fcvtSfromH(.x5, .x7)); // fcvt s5, h7
    try std.testing.expectEqual(@as(u32, 0x1E23C000), fcvtHfromS(.x0, .x0)); // fcvt h0, s0
    try std.testing.expectEqual(@as(u32, 0x1E23C0E5), fcvtHfromS(.x5, .x7)); // fcvt h5, s7
    try std.testing.expectEqual(@as(u32, 0x1E63C000), fcvtHfromD(.x0, .x0)); // fcvt h0, d0
    try std.testing.expectEqual(@as(u32, 0x1E63C0E5), fcvtHfromD(.x5, .x7)); // fcvt h5, d7
}

test "native half-precision (FEAT_FP16) H-form encodings" {
    // Golden words assembled with `as -march=armv8.2-a+fp16` and disassembled with `objdump`
    // on this aarch64 host (which has FEAT_FP16), not copied from the ARM ARM bit layout.
    try std.testing.expectEqual(@as(u32, 0x1EE22820), fadd(.x0, .x1, .x2, .half)); // fadd h0, h1, h2
    try std.testing.expectEqual(@as(u32, 0x1EE23820), fsub(.x0, .x1, .x2, .half)); // fsub h0, h1, h2
    try std.testing.expectEqual(@as(u32, 0x1EE20820), fmul(.x0, .x1, .x2, .half)); // fmul h0, h1, h2
    try std.testing.expectEqual(@as(u32, 0x1EE21820), fdiv(.x0, .x1, .x2, .half)); // fdiv h0, h1, h2
    try std.testing.expectEqual(@as(u32, 0x1EE22020), fcmp(.x1, .x2, .half)); // fcmp h1, h2
    try std.testing.expectEqual(@as(u32, 0x1EE21C20), fcsel(.x0, .x1, .x2, .ne, .half)); // fcsel h0, h1, h2, ne
    try std.testing.expectEqual(@as(u32, 0x1EE20020), cvtIntToFloat(.x0, .x1, .half, true)); // scvtf h0, w1
    try std.testing.expectEqual(@as(u32, 0x1EE30020), cvtIntToFloat(.x0, .x1, .half, false)); // ucvtf h0, w1
    try std.testing.expectEqual(@as(u32, 0x1EF80020), cvtFloatToInt(.x0, .x1, .half, true)); // fcvtzs w0, h1
    try std.testing.expectEqual(@as(u32, 0x1EF90020), cvtFloatToInt(.x0, .x1, .half, false)); // fcvtzu w0, h1
    try std.testing.expectEqual(@as(u32, 0x1EE70020), fmovHfromGpr(.x0, .x1)); // fmov h0, w1
    try std.testing.expectEqual(@as(u32, 0x1EE2C020), fcvtDfromH(.x0, .x1)); // fcvt d0, h1
    // The `.single`/`.double` selectors are byte-identical to the old `fpType(false)`/`(true)`,
    // so the base-ISA f32/f64 forms do not change (the guardrail for the emulation path).
    try std.testing.expectEqual(@as(u32, 0x1E222820), fadd(.x0, .x1, .x2, .single)); // fadd s0, s1, s2
    try std.testing.expectEqual(@as(u32, 0x1E622820), fadd(.x0, .x1, .x2, .double)); // fadd d0, d1, d2
}

test "half-precision FP load/store encodings (SIMD&FP h-form, not the GPR ldrh/strh)" {
    // Golden words from `as`/`objdump` on this aarch64 host.
    try std.testing.expectEqual(@as(u32, 0x7D400000), ldrHfp(.x0, .x0, 0)); // ldr h0, [x0]
    try std.testing.expectEqual(@as(u32, 0x7D400065), ldrHfp(.x5, .x3, 0)); // ldr h5, [x3]
    try std.testing.expectEqual(@as(u32, 0x7D000000), strHfp(.x0, .x0, 0)); // str h0, [x0]
    try std.testing.expectEqual(@as(u32, 0x7D000065), strHfp(.x5, .x3, 0)); // str h5, [x3]
    // The 12-bit immediate offset is scaled by 2 (a halfword): #8 -> field 4.
    try std.testing.expectEqual(@as(u32, 0x7D401041), ldrHfp(.x1, .x2, 8)); // ldr h1, [x2, #8]
    try std.testing.expectEqual(@as(u32, 0x7D002082), strHfp(.x2, .x4, 16)); // str h2, [x4, #16]
    // The h-form is distinct from the GPR halfword ops (different opcode, FP target).
    try std.testing.expect(ldrHfp(.x0, .x0, 0) != ldrh(.x0, .x0));
    try std.testing.expect(strHfp(.x0, .x0, 0) != strh(.x0, .x0));
}

test "64-bit ALU sets the sf bit (bit 31) over the 32-bit form" {
    // The 64-bit forms are exactly the 32-bit ones with sf (bit 31) set.
    try std.testing.expectEqual(add(.x0, .x1, .x2) | (@as(u32, 1) << 31), add64(.x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x8B020020), add64(.x0, .x1, .x2)); // add x0, x1, x2
    try std.testing.expectEqual(@as(u32, 0xCB020020), sub64(.x0, .x1, .x2)); // sub x0, x1, x2
    try std.testing.expectEqual(@as(u32, 0x9AC22020), lslv64(.x0, .x1, .x2)); // lsl x0, x1, x2
}

test "aarch64 shifted-register add/sub encoders match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    // add x0, x1, x2, lsl #3: add64 base 0x8B020020 with imm6=3 at bits[15:10] (3 << 10 = 0xC00).
    try std.testing.expectEqual(@as(u32, 0x8B020C20), addShifted64(.x0, .x1, .x2, 3));
    const s1 = try disasm.one(a, addShifted64(.x0, .x1, .x2, 3));
    defer a.free(s1);
    try std.testing.expectEqualStrings("add x0, x1, x2, lsl #3", s1);

    // sub x5, x6, x7, lsl #1.
    const s2 = try disasm.one(a, subShifted64(.x5, .x6, .x7, 1));
    defer a.free(s2);
    try std.testing.expectEqualStrings("sub x5, x6, x7, lsl #1", s2);

    try std.testing.expectEqual(@as(u32, 0x0B4B0D6B), addShiftedType(.x11, .x11, .x11, 3, .lsr));
    const right = try disasm.one(a, addShiftedType(.x11, .x11, .x11, 3, .lsr));
    defer a.free(right);
    try std.testing.expectEqualStrings("add w11, w11, w11, lsr #3", right);

    const logical = try disasm.one(a, eorShifted(.x14, .x14, .x14, 7, .lsl, false));
    defer a.free(logical);
    try std.testing.expectEqualStrings("eor w14, w14, w14, lsl #7", logical);

    // A shift of 0 has no lsl suffix, it just reads as the plain 32-bit register form.
    const s3 = try disasm.one(a, addShifted(.x0, .x1, .x2, 0));
    defer a.free(s3);
    try std.testing.expectEqualStrings("add w0, w1, w2", s3);

    // Shift 0 is byte-identical to the existing unshifted encoders (the fold's identity case).
    try std.testing.expectEqual(add64(.x0, .x1, .x2), addShifted64(.x0, .x1, .x2, 0));
    try std.testing.expectEqual(sub64(.x0, .x1, .x2), subShifted64(.x0, .x1, .x2, 0));
    try std.testing.expectEqual(add(.x0, .x1, .x2), addShifted(.x0, .x1, .x2, 0));
    try std.testing.expectEqual(sub(.x0, .x1, .x2), subShifted(.x0, .x1, .x2, 0));
}

test "shifted add/sub immediate (LSL #12) for large stack frames" {
    // The sh=1 form scales imm12 by 4096, so a frame wider than 12 bits opens in
    // two instructions. Rn/Rd 31 stays SP here (add/sub-immediate form).
    // sub sp, sp, #1, LSL #12  (== sub sp, sp, #4096)
    try std.testing.expectEqual(@as(u32, 0xD14007FF), subImm64Shift(.zr, .zr, 1));
    // add sp, sp, #1, LSL #12
    try std.testing.expectEqual(@as(u32, 0x914007FF), addImm64Shift(.zr, .zr, 1));
    // The shifted form is the unshifted opcode with sh (bit 22) set.
    try std.testing.expectEqual(subImm64(.x0, .x1, 5) | (@as(u32, 1) << 22), subImm64Shift(.x0, .x1, 5));
    try std.testing.expectEqual(addImm64(.x0, .x1, 5) | (@as(u32, 1) << 22), addImm64Shift(.x0, .x1, 5));
    // A 5000-byte frame splits as hi=1 (×4096) + lo=904, reconstructing exactly.
    const frame: usize = 5000;
    try std.testing.expectEqual(@as(usize, 4096 * (frame >> 12) + (frame & 0xFFF)), frame);
}

test "flag-setting S-form encoders (subs/adds/ands + immediate) match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    // The register forms are the plain add/sub/and opcodes with the setflags bit set (bit 29
    // for add/sub, bit 29 for the logical family), writing a real Rd (unlike `cmp`, which
    // targets XZR). The exact words below match objdump and the existing disasm expectations.
    try std.testing.expectEqual(@as(u32, 0x6B090108), subs(.x8, .x8, .x9)); // subs w8, w8, w9
    try std.testing.expectEqual(@as(u32, 0xEB090108), subs64(.x8, .x8, .x9)); // subs x8, x8, x9
    try std.testing.expectEqual(@as(u32, 0xAB090108), adds64(.x8, .x8, .x9)); // adds x8, x8, x9
    try std.testing.expectEqual(@as(u32, 0x71000508), subsImm(.x8, .x8, 1)); // subs w8, w8, #1
    try std.testing.expectEqual(@as(u32, 0xF1000508), subsImm64(.x8, .x8, 1)); // subs x8, x8, #1
    try std.testing.expectEqual(@as(u32, 0xB1000508), addsImm64(.x8, .x8, 1)); // adds x8, x8, #1

    // The S-forms are the base op with the setflags opcode bit set (bit 29 toggles the family).
    try std.testing.expectEqual(add(.x0, .x1, .x2) | (@as(u32, 1) << 29), adds(.x0, .x1, .x2));
    try std.testing.expectEqual(sub(.x0, .x1, .x2) | (@as(u32, 1) << 29), subs(.x0, .x1, .x2));
    try std.testing.expectEqual(andr(.x0, .x1, .x2) | (@as(u32, 3) << 29), ands(.x0, .x1, .x2));

    // Round-trip through the disassembler so a wrong operand field is caught, not just the word.
    const d1 = try disasm.one(a, subs(.x0, .x1, .x2));
    defer a.free(d1);
    try std.testing.expectEqualStrings("subs w0, w1, w2", d1);
    const d2 = try disasm.one(a, adds64(.x3, .x4, .x5));
    defer a.free(d2);
    try std.testing.expectEqualStrings("adds x3, x4, x5", d2);
    const d3 = try disasm.one(a, ands64(.x0, .x1, .x2));
    defer a.free(d3);
    try std.testing.expectEqualStrings("ands x0, x1, x2", d3);
    const d4 = try disasm.one(a, subsImm(.x0, .x1, 1));
    defer a.free(d4);
    try std.testing.expectEqualStrings("subs w0, w1, #1", d4);
    const d5 = try disasm.one(a, addsImm64(.x8, .x8, 1));
    defer a.free(d5);
    try std.testing.expectEqualStrings("adds x8, x8, #1", d5);
}

test "logical immediate encoders match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    const and_word = andImm(.x0, .x1, 0xff00ff00, false).?;
    const and_text = try disasm.one(a, and_word);
    defer a.free(and_text);
    try std.testing.expectEqualStrings("and w0, w1, #0xff00ff00", and_text);

    const orr_word = orrImm(.x2, .x3, 0x00ff00ff00ff00ff, true).?;
    const orr_text = try disasm.one(a, orr_word);
    defer a.free(orr_text);
    try std.testing.expectEqualStrings("orr x2, x3, #0xff00ff00ff00ff", orr_text);

    const eor_word = eorImm(.x4, .x5, 0x80000001, false).?;
    const eor_text = try disasm.one(a, eor_word);
    defer a.free(eor_text);
    try std.testing.expectEqualStrings("eor w4, w5, #0x80000001", eor_text);

    try std.testing.expect(andImm(.x0, .x1, 0, false) == null);
    try std.testing.expect(andImm(.x0, .x1, std.math.maxInt(u64), true) == null);
    try std.testing.expect(orrImm(.x0, .x1, 0x01234567, false) == null);
}

test "integer multiply-add encoders match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    const add_text = try disasm.one(a, madd(.x0, .x1, .x2, .x3, false));
    defer a.free(add_text);
    try std.testing.expectEqualStrings("madd w0, w1, w2, w3", add_text);

    const sub_text = try disasm.one(a, msubInt(.x4, .x5, .x6, .x7, true));
    defer a.free(sub_text);
    try std.testing.expectEqualStrings("msub x4, x5, x6, x7", sub_text);
}

test "integer vector arithmetic encoders match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 0x4EA697E2), mlaVecI32(.x2, .zr, .x6));
    const cases = .{
        .{ addVecI32(.x0, .x1, .x2), "add v0.4s, v1.4s, v2.4s" },
        .{ subVecI32(.x3, .x4, .x5), "sub v3.4s, v4.4s, v5.4s" },
        .{ mulVecI32(.x6, .x7, .x8), "mul v6.4s, v7.4s, v8.4s" },
        .{ mlaVecI32(.x2, .zr, .x6), "mla v2.4s, v31.4s, v6.4s" },
        .{ ushlVecI32(.x9, .x10, .x11), "ushl v9.4s, v10.4s, v11.4s" },
        .{ sshlVecI32(.x12, .x13, .x14), "sshl v12.4s, v13.4s, v14.4s" },
        .{ shlVecI32Imm(.x3, .x1, 1), "shl v3.4s, v1.4s, #1" },
        .{ andVec(.x15, .x16, .x17), "and v15.16b, v16.16b, v17.16b" },
        .{ orrVec(.x18, .x19, .x20), "orr v18.16b, v19.16b, v20.16b" },
        .{ eorVec(.x21, .x22, .x23), "eor v21.16b, v22.16b, v23.16b" },
    };
    inline for (cases) |case| {
        const text = try disasm.one(a, case[0]);
        defer a.free(text);
        try std.testing.expectEqualStrings(case[1], text);
    }
}

fn vreg(index: u5) Reg {
    return @fromBackingInt(@intCast(index));
}

// Each word below comes from assembling the quoted text with GNU as and reading it back with
// objdump -d, so the encoders are checked against a second implementation.
test "byte lane and shift-immediate encoders match GNU as" {
    const cases = .{
        .{ addVecI8(vreg(0), vreg(1), vreg(2)), 0x4e228420, "add v0.16b, v1.16b, v2.16b" },
        .{ subVecI8(vreg(3), vreg(4), vreg(5)), 0x6e258483, "sub v3.16b, v4.16b, v5.16b" },
        .{ andVec(vreg(6), vreg(7), vreg(8)), 0x4e281ce6, "and v6.16b, v7.16b, v8.16b" },
        .{ orrVec(vreg(9), vreg(10), vreg(11)), 0x4eab1d49, "orr v9.16b, v10.16b, v11.16b" },
        .{ eorVec(vreg(12), vreg(13), vreg(14)), 0x6e2e1dac, "eor v12.16b, v13.16b, v14.16b" },
        .{ shlBytes(vreg(15), vreg(16), 0), 0x4f08560f, "shl v15.16b, v16.16b, #0" },
        .{ shlBytes(vreg(17), vreg(18), 3), 0x4f0b5651, "shl v17.16b, v18.16b, #3" },
        .{ shlBytes(vreg(19), vreg(20), 7), 0x4f0f5693, "shl v19.16b, v20.16b, #7" },
        .{ ushrBytes(vreg(21), vreg(22), 1), 0x6f0f06d5, "ushr v21.16b, v22.16b, #1" },
        .{ ushrBytes(vreg(23), vreg(24), 4), 0x6f0c0717, "ushr v23.16b, v24.16b, #4" },
        .{ ushrBytes(vreg(25), vreg(26), 8), 0x6f080759, "ushr v25.16b, v26.16b, #8" },
        .{ sshrBytes(vreg(27), vreg(28), 1), 0x4f0f079b, "sshr v27.16b, v28.16b, #1" },
        .{ sshrBytes(vreg(29), vreg(30), 5), 0x4f0b07dd, "sshr v29.16b, v30.16b, #5" },
        .{ sshrBytes(vreg(31), vreg(0), 8), 0x4f08041f, "sshr v31.16b, v0.16b, #8" },
        .{ ushrWords(vreg(1), vreg(2), 1), 0x6f3f0441, "ushr v1.4s, v2.4s, #1" },
        .{ ushrWords(vreg(3), vreg(4), 16), 0x6f300483, "ushr v3.4s, v4.4s, #16" },
        .{ ushrWords(vreg(5), vreg(6), 32), 0x6f2004c5, "ushr v5.4s, v6.4s, #32" },
        .{ sshrWords(vreg(7), vreg(8), 1), 0x4f3f0507, "sshr v7.4s, v8.4s, #1" },
        .{ sshrWords(vreg(9), vreg(10), 17), 0x4f2f0549, "sshr v9.4s, v10.4s, #17" },
        .{ sshrWords(vreg(11), vreg(12), 32), 0x4f20058b, "sshr v11.4s, v12.4s, #32" },
        .{ scvtfVecI32(vreg(13), vreg(14)), 0x4e21d9cd, "scvtf v13.4s, v14.4s" },
        .{ ucvtfVecI32(vreg(15), vreg(16)), 0x6e21da0f, "ucvtf v15.4s, v16.4s" },
        .{ fcvtzsVecF32(vreg(17), vreg(18)), 0x4ea1ba51, "fcvtzs v17.4s, v18.4s" },
        .{ fcvtzuVecF32(vreg(19), vreg(20)), 0x6ea1ba93, "fcvtzu v19.4s, v20.4s" },
    };
    inline for (cases) |case| try std.testing.expectEqual(@as(u32, case[1]), case[0]);
}

test "four-way interleaved vector memory encoders match the disassembler" {
    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u32, 0x4C4008BC), ld4S4(@fromBackingInt(28), .x5));
    try std.testing.expectEqual(@as(u32, 0x4C0008BC), st4S4(@fromBackingInt(28), .x5));
    try std.testing.expectEqual(@as(u32, 0x4C9F08BC), st4S4Post(@fromBackingInt(28), .x5));
    try std.testing.expectEqual(@as(u32, 0x3CC104E3), ldrQPost(.x3, .x7, 16));
    try std.testing.expectEqual(@as(u32, 0x3C810524), strQPost(.x4, .x9, 16));

    const load = try disasm.one(a, ld4S4(@fromBackingInt(28), .x5));
    defer a.free(load);
    try std.testing.expectEqualStrings("ld4 {v28.4s-v31.4s}, [x5]", load);

    const store = try disasm.one(a, st4S4(@fromBackingInt(28), .x5));
    defer a.free(store);
    try std.testing.expectEqualStrings("st4 {v28.4s-v31.4s}, [x5]", store);
}

test "ldp/stp offset-form encoders match known bytes" {
    // Hand-computed from the field layout (imm7 in bits[21:15], rt2 in [14:10],
    // rn in [9:5], rt1 in [4:0]), then cross-checked below against the disassembler.
    try std.testing.expectEqual(@as(u32, 0xA9000440), stpOffX(.x0, .x1, .x2, 0));
    try std.testing.expectEqual(@as(u32, 0xA9410440), ldpOffX(.x0, .x1, .x2, 16));
    try std.testing.expectEqual(@as(u32, 0x29010440), stpOffW(.x0, .x1, .x2, 8));
    try std.testing.expectEqual(@as(u32, 0x297F10A3), ldpOffW(.x3, .x4, .x5, -8));
    try std.testing.expectEqual(@as(u32, 0xAD410440), ldpOffQ(.x0, .x1, .x2, 32));
    try std.testing.expectEqual(@as(u32, 0xACC10440), ldpPostQ(.x0, .x1, .x2, 32));
    try std.testing.expectEqual(@as(u32, 0xAC810440), stpPostQ(.x0, .x1, .x2, 32));

    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    const s1 = try disasm.one(a, stpOffX(.x0, .x1, .x2, 0));
    defer a.free(s1);
    try std.testing.expectEqualStrings("stp x0, x1, [x2]", s1);

    const s2 = try disasm.one(a, ldpOffX(.x0, .x1, .x2, 16));
    defer a.free(s2);
    try std.testing.expectEqualStrings("ldp x0, x1, [x2, #16]", s2);

    const s3 = try disasm.one(a, stpOffW(.x0, .x1, .x2, 8));
    defer a.free(s3);
    try std.testing.expectEqualStrings("stp w0, w1, [x2, #8]", s3);

    const s4 = try disasm.one(a, ldpOffW(.x3, .x4, .x5, -8));
    defer a.free(s4);
    try std.testing.expectEqualStrings("ldp w3, w4, [x5, #-8]", s4);

    const s5 = try disasm.one(a, ldpOffQ(.x0, .x1, .x2, 32));
    defer a.free(s5);
    try std.testing.expectEqualStrings("ldp q0, q1, [x2, #32]", s5);
}

test "scaled register-offset word load encoding" {
    try std.testing.expectEqual(@as(u32, 0xB8747A11), ldrWReg(.x17, .x16, .x20));
    try std.testing.expectEqual(@as(u32, 0xB8746A11), ldrWRegUnscaled(.x17, .x16, .x20));
    try std.testing.expectEqual(@as(u32, 0xB8745A11), ldrWRegUxtw(.x17, .x16, .x20));
    try std.testing.expectEqual(@as(u32, 0x38746811), ldrbReg(.x17, .x0, .x20));
    try std.testing.expectEqual(@as(u32, 0x38F46811), ldrsbReg(.x17, .x0, .x20));
}

test "conditional negate encoding" {
    try std.testing.expectEqual(@as(u32, 0x5A89A529), cneg(.x9, .x9, .lt, false));
    try std.testing.expectEqual(@as(u32, 0xDA83B462), cneg(.x2, .x3, .ge, true));
}

test "parity select encodings" {
    try std.testing.expectEqual(@as(u32, 0x7200013F), andsImm(.zr, .x9, 1, false).?);
    try std.testing.expectEqual(@as(u32, 0x1A890589), csinc(.x9, .x12, .x9, .eq, false));
    try std.testing.expectEqual(@as(u32, 0x9A821027), csel64(.x7, .x1, .x2, .ne));
}

test "aarch64 byte and halfword offset-form load/store encoders match the disassembler" {
    // Hand-computed from the field layout (imm12 in bits[21:10], rn in [9:5], rt in [4:0]).
    // Byte forms are unscaled. Halfword forms are scaled by 2 (imm12 = off / 2).
    try std.testing.expectEqual(@as(u32, 0x39000C20), strbOff(.x0, .x1, 3));
    try std.testing.expectEqual(@as(u32, 0x39401C20), ldrbOff(.x0, .x1, 7));
    try std.testing.expectEqual(@as(u32, 0x39C00420), ldrsbOff(.x0, .x1, 1));
    try std.testing.expectEqual(@as(u32, 0x79000C20), strhOff(.x0, .x1, 6));
    try std.testing.expectEqual(@as(u32, 0x79401420), ldrhOff(.x0, .x1, 10));
    try std.testing.expectEqual(@as(u32, 0x79C00862), ldrshOff(.x2, .x3, 4));

    const disasm = @import("disasm.zig");
    const a = std.testing.allocator;

    const s1 = try disasm.one(a, strbOff(.x0, .x1, 3));
    defer a.free(s1);
    try std.testing.expectEqualStrings("strb w0, [x1, #3]", s1);

    const s2 = try disasm.one(a, ldrbOff(.x0, .x1, 7));
    defer a.free(s2);
    try std.testing.expectEqualStrings("ldrb w0, [x1, #7]", s2);

    const s3 = try disasm.one(a, ldrsbOff(.x0, .x1, 1));
    defer a.free(s3);
    try std.testing.expectEqualStrings("ldrsb w0, [x1, #1]", s3);

    const s5 = try disasm.one(a, strhOff(.x0, .x1, 6));
    defer a.free(s5);
    try std.testing.expectEqualStrings("strh w0, [x1, #6]", s5);

    const s6 = try disasm.one(a, ldrhOff(.x0, .x1, 10));
    defer a.free(s6);
    try std.testing.expectEqualStrings("ldrh w0, [x1, #10]", s6);

    const s7 = try disasm.one(a, ldrshOff(.x2, .x3, 4));
    defer a.free(s7);
    try std.testing.expectEqualStrings("ldrsh w2, [x3, #4]", s7);

    // Folding at offset 0 must be byte-identical to the existing offset-0 encoders.
    try std.testing.expectEqual(strb(.x0, .x1), strbOff(.x0, .x1, 0));
    try std.testing.expectEqual(ldrb(.x0, .x1), ldrbOff(.x0, .x1, 0));
    try std.testing.expectEqual(ldrsb(.x0, .x1), ldrsbOff(.x0, .x1, 0));
    try std.testing.expectEqual(strh(.x0, .x1), strhOff(.x0, .x1, 0));
    try std.testing.expectEqual(ldrh(.x0, .x1), ldrhOff(.x0, .x1, 0));
    try std.testing.expectEqual(ldrsh(.x0, .x1), ldrshOff(.x0, .x1, 0));
}

test "byte comparison broadcast and reduction encodings" {
    try std.testing.expectEqual(@as(u32, 0x6E228C20), cmeqVecI8(.x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x4E010C20), dupByteFromGpr(.x0, .x1));
    try std.testing.expectEqual(@as(u32, 0x4E31B820), addv16B(.x0, .x1));
}

test "andImm rejects a value with no bitmask encoding" {
    try std.testing.expectEqual(@as(?u32, null), andImm(.x0, .x1, 5, false));
    try std.testing.expectEqual(@as(?u32, null), andImm(.x0, .x1, 5, true));
}

/// SDOT Vd.4S, Vn.16B, Vm.4B[index].
pub fn sdotLane(rd: Reg, rn: Reg, rm: Reg, index: u2) u32 {
    return 0x4f80e000 | (n(rm) << 16) | (n(rn) << 5) | n(rd) |
        (@as(u32, index & 1) << 21) | (@as(u32, index >> 1) << 11);
}

pub fn shlBytes(rd: Reg, rn: Reg, bits: u3) u32 {
    return 0x4f085400 | (@as(u32, bits) << 16) | (n(rn) << 5) | n(rd);
}

pub fn ushrBytes(rd: Reg, rn: Reg, bits: u4) u32 {
    std.debug.assert(bits >= 1 and bits <= 8);
    return 0x6f000400 | ((16 - @as(u32, bits)) << 16) | (n(rn) << 5) | n(rd);
}

pub fn ushrWords(rd: Reg, rn: Reg, bits: u6) u32 {
    std.debug.assert(bits >= 1 and bits <= 32);
    return 0x6f000400 | ((64 - @as(u32, bits)) << 16) | (n(rn) << 5) | n(rd);
}

pub fn fcvtlHalf(rd: Reg, rn: Reg) u32 {
    return 0x0e217800 | (n(rn) << 5) | n(rd);
}

pub fn scvtfVecI32(rd: Reg, rn: Reg) u32 {
    return 0x4e21d800 | (n(rn) << 5) | n(rd);
}

pub fn scvtfFixedI32(rd: Reg, rn: Reg, fractional_bits: u6) u32 {
    std.debug.assert(fractional_bits >= 1 and fractional_bits <= 32);
    return 0x4f00e400 | ((64 - @as(u32, fractional_bits)) << 16) | (n(rn) << 5) | n(rd);
}

test "byte shift and fixed point vector conversion" {
    try std.testing.expectEqual(@as(u32, 0x4f0c5619), shlBytes(.x25, .x16, 4));
    try std.testing.expectEqual(@as(u32, 0x4f3de694), scvtfFixedI32(.x20, .x20, 3));
}

pub fn tblBytes(rd: Reg, table: Reg, indices: Reg) u32 {
    return 0x4e000000 | (n(indices) << 16) | (n(table) << 5) | n(rd);
}

pub fn addpVecI32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4ea0bc00 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

pub fn extendHighVec(rd: Reg, rn: Reg, from_bits: u16, signed: bool) u32 {
    return extendVec(rd, rn, from_bits, signed) | (1 << 30);
}

pub fn subVecI8(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x6E208400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// FMUL Vd.4S, Vn.4S, Vm.S[index].
pub fn fmulLaneF32(rd: Reg, rn: Reg, rm: Reg, index: u2) u32 {
    return 0x4f809000 | (n(rm) << 16) | (n(rn) << 5) | n(rd) |
        (@as(u32, index & 1) << 21) | (@as(u32, index >> 1) << 11);
}

/// LD1R {Vt.4S}, [Xn], #4.
pub fn ld1rPostWord(rt: Reg, rn: Reg) u32 {
    return 0x4ddfc800 | (n(rn) << 5) | n(rt);
}

/// LD1 {Vt.H}[lane], [Xn], #2.
pub fn ld1PostHalfLane(rt: Reg, rn: Reg, lane: u3) u32 {
    return 0x0ddf4000 | (@as(u32, lane >> 2) << 30) |
        (@as(u32, lane & 3) << 11) | (n(rn) << 5) | n(rt);
}

test "post-index halfword lane load" {
    try std.testing.expectEqual(@as(u32, 0x0ddf40b1), ld1PostHalfLane(.x17, .x5, 0));
    try std.testing.expectEqual(@as(u32, 0x0ddf5911), ld1PostHalfLane(.x17, .x8, 3));
    try std.testing.expectEqual(@as(u32, 0x4ddf5800), ld1PostHalfLane(.x0, .x0, 7));
}

test "indexed single precision multiply and post-index word broadcast" {
    try std.testing.expectEqual(@as(u32, 0x4f9792d6), fmulLaneF32(.x22, .x22, .x23, 0));
    try std.testing.expectEqual(@as(u32, 0x4fbb9adb), fmulLaneF32(.x27, .x22, .x27, 3));
    try std.testing.expectEqual(@as(u32, 0x4ddfc878), ld1rPostWord(.x24, .x3));
    try std.testing.expectEqual(@as(u32, 0x4ddfc97c), ld1rPostWord(.x28, .x11));
}

/// FABS Vd.4S, Vn.4S
pub fn fabsVecF32(rd: Reg, rn: Reg) u32 {
    return 0x4ea0f800 | (n(rn) << 5) | n(rd);
}

/// FMAXNM Vd.4S, Vn.4S, Vm.4S
pub fn fmaxnmVecF32(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4e20c400 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// FMAXNMV Sd, Vn.4S
pub fn fmaxnmvF32(rd: Reg, rn: Reg) u32 {
    return 0x6e30c800 | (n(rn) << 5) | n(rd);
}

/// FCVTAS Vd.4S, Vn.4S rounds ties away from zero.
pub fn fcvtasVecI32(rd: Reg, rn: Reg) u32 {
    return 0x4e21c800 | (n(rn) << 5) | n(rd);
}

/// UZP1 Vd.8H, Vn.8H, Vm.8H
pub fn uzp1Halfwords(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4e401800 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

/// UZP1 Vd.16B, Vn.16B, Vm.16B
pub fn uzp1Bytes(rd: Reg, rn: Reg, rm: Reg) u32 {
    return 0x4e001800 | (n(rm) << 16) | (n(rn) << 5) | n(rd);
}

test "NEON float reductions, rounding and narrowing" {
    const expect = std.testing.expectEqual;
    try expect(@as(u32, 0x4ea0f820), fabsVecF32(.x0, .x1));
    try expect(@as(u32, 0x4e22c420), fmaxnmVecF32(.x0, .x1, .x2));
    try expect(@as(u32, 0x6e30c820), fmaxnmvF32(.x0, .x1));
    try expect(@as(u32, 0x4e21c820), fcvtasVecI32(.x0, .x1));
    try expect(@as(u32, 0x4e421820), uzp1Halfwords(.x0, .x1, .x2));
    try expect(@as(u32, 0x4e021820), uzp1Bytes(.x0, .x1, .x2));
}
