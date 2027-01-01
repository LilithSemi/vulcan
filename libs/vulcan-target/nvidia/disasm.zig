//! NVIDIA SASS disassembler for sm_120 (Blackwell). This is the strict INVERSE of
//! `encode.zig`: it decodes exactly the instructions the encoder produces, dumps a
//! readable per-instruction listing with destination/source register numbers, the
//! guard predicate, and the scheduling control bits (stall, write/read barrier,
//! wait mask, operand reuse). It is the oracle for the register-allocation /
//! liveness hunt - so a human (or a diff) can SEE which physical register each
//! value landed in and which scoreboards gate it.
//!
//! It does NOT aim to cover the full SASS ISA - only the subset `encode.zig` emits.
//! An unknown 12-bit opcode is printed as `??.<hex>` with the raw dwords so nothing
//! is silently mis-decoded. Field offsets mirror encode.zig bit-for-bit (the same
//! `setBits(lo,width)` positions). The decode reads them back with `getBits`.
//!
//! Usage: `disasm.format(allocator, code)` returns an owned string. `disasm.decode`
//! returns a slice of structured `Inst` for programmatic diffing (the two-of-three
//! register-collision diff the bring-up needs).

const std = @import("std");
const encode = @import("encode.zig");

const RZ = encode.RZ;
const PT = encode.PT;
const URZ = encode.URZ;

/// Read `width` bits at bit offset `lo` from a 128-bit instruction (four LE dwords).
/// Mirrors encode.setBits exactly, handling fields that span a 32-bit word boundary.
fn getBits(w: encode.Inst, lo: usize, width: usize) u64 {
    var v: u64 = 0;
    var i: usize = 0;
    while (i < width) : (i += 1) {
        const bit = lo + i;
        const off: u5 = @intCast(bit % 32);
        const b: u64 = (w[bit / 32] >> off) & 1;
        v |= b << @intCast(i);
    }
    return v;
}

/// The scheduling control + guard a decoded instruction carries (the inverse of
/// encode.base): the stall, the scoreboard a variable-latency op sets, the read
/// barrier, the wait mask its consumers carry, and the operand-reuse bits.
pub const Sched = struct {
    pred: u8,
    pred_neg: bool,
    stall: u4,
    wr_barrier: u3,
    rd_barrier: u3,
    wait_mask: u6,
    reuse_mask: u4,
};

fn decodeSched(w: encode.Inst) Sched {
    return .{
        .pred = @intCast(getBits(w, 12, 3)),
        .pred_neg = getBits(w, 15, 1) != 0,
        .stall = @intCast(getBits(w, 105, 4)),
        .wr_barrier = @intCast(getBits(w, 110, 3)),
        .rd_barrier = @intCast(getBits(w, 113, 3)),
        .wait_mask = @intCast(getBits(w, 116, 6)),
        .reuse_mask = @intCast(getBits(w, 122, 4)),
    };
}

/// A decoded instruction: the mnemonic, its destination register (if it writes a
/// GPR or a predicate), the source registers it reads, and the schedule/guard. The
/// caller diffs `dst` / `srcs` / `sched.wait_mask` across compiled variants.
pub const Inst = struct {
    /// The 12-bit opcode (low bits), for opcode-level diffing.
    opcode: u12,
    mnemonic: []const u8,
    /// Destination GPR (255 = none/RZ/not a GPR-writer).
    dst: u8 = RZ,
    /// Destination predicate register (7 = none).
    dst_pred: u8 = PT,
    dst_ureg: u8 = URZ,
    /// Source GPRs this instruction reads (RZ entries are placeholders to keep the
    /// positions stable for diffing). Up to four (srcA@24, srcB@32, srcC@64, + a
    /// derived address-pair high half).
    srcs: [4]u8 = .{ RZ, RZ, RZ, RZ },
    scale_srcs: [2]u8 = .{ RZ, RZ },
    src_ureg: u8 = URZ,
    /// An immediate / offset operand the instruction carries (MOV.imm value, LDC
    /// CB offset, ALD/AST attribute byte address). `has_imm` gates printing.
    imm: u32 = 0,
    has_imm: bool = false,
    /// Constant bank index (LDC only).
    bank: u5 = 0,
    sched: Sched,
    /// The four raw dwords (for an unknown opcode or a byte-exact cross-check).
    raw: encode.Inst,
};

/// Decode one 128-bit instruction. Recognises exactly the opcodes encode.zig emits.
pub fn decodeOne(w: encode.Inst) Inst {
    const op: u12 = @intCast(getBits(w, 0, 12));
    const sched = decodeSched(w);
    var d = Inst{ .opcode = op, .mnemonic = "??", .sched = sched, .raw = w };

    const dst: u8 = @intCast(getBits(w, 16, 8));
    const srcA: u8 = @intCast(getBits(w, 24, 8));
    const srcB: u8 = @intCast(getBits(w, 32, 8));
    const srcC: u8 = @intCast(getBits(w, 64, 8));
    const form = getBits(w, 9, 3);

    // The ALU source FORM in bits 9..11 decides what bits 32..63 hold. Form 1 puts a
    // REGISTER srcB at bit 32. Forms 2 and 4 put a 32-BIT IMMEDIATE across 32..63, so
    // bits 32..39 are the low byte of that immediate and NOT a register number.
    // Reading them as a register names a register the instruction never touches, which
    // is how a constant such as 0.25 becomes a phantom source in the listing. Only the
    // ALU family carries this field, so the non-ALU decoders keep reading `srcB`.
    const alu_imm_form = form == 2 or form == 4;
    const aluB: u8 = if (alu_imm_form or form == 6) RZ else srcB;

    // ALU-family ops carry the source FORM in bits 9..11, so their full low-12-bit
    // value is `base | form << 9` (e.g. MOV.imm = 0x002 | 4<<9 = 0x802, IADD3.reg =
    // 0x010 | 1<<9 = 0x210, MUFU = 0x108 | 1<<9 = 0x308). The non-ALU ops below set
    // all 12 bits directly. Dispatch on the 9-bit base for the ALU family, and on the
    // full value for the special ops (whose 9-bit bases do not collide with any ALU
    // base the encoder emits).
    const base9: u9 = @intCast(op & 0x1ff);
    switch (op) {
        encode.LDSM_OPCODE => {
            const index = getBits(w, 72, 2);
            if (index < 3 and getBits(w, 78, 2) < 2) {
                const names = [2][3][]const u8{ .{ "LDSM.16.M88.1", "LDSM.16.M88.2", "LDSM.16.M88.4" }, .{ "LDSM.16.MT88.1", "LDSM.16.MT88.2", "LDSM.16.MT88.4" } };
                d.mnemonic = names[getBits(w, 78, 1)][index];
                d.dst = dst;
                d.srcs[0] = srcA;
            }
        },
        encode.HMMA_OPCODE => {
            if (w[2] & 0xffffff00 == 0x41800 or w[2] & 0xffffff00 == 0x1800) {
                d.mnemonic = if (w[2] & 0x40000 != 0) "HMMA.16816.F32.BF16" else "HMMA.16816.F32";
                d.dst = dst;
                d.srcs = .{ srcA, srcB, srcC, RZ };
            }
        },
        encode.IMMA_OPCODE => {
            if (w[2] & 0xffffff00 == 0x00405c00 or w[2] & 0xffffff00 == 0x00400c00) {
                d.mnemonic = if (w[2] & 0x1000 != 0) "IMMA.16832.S8.S8" else "IMMA.16832.U8.U8";
                d.dst = dst;
                d.srcs = .{ srcA, srcB, srcC, RZ };
            }
        },
        encode.OMMA_OPCODE => {
            if ((w[2] & 0xffff_ff00 == 0x0004_3e00 or w[2] & 0xffff_ff00 == 0x0008_3e00) and w[1] & 0xf00f_0000 == 0x7000_0000) {
                d.mnemonic = if (w[2] & 0x80000 != 0) "OMMA.SF.16864.F32.E2M1.E2M1.E8" else "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X";
                d.dst = dst;
                d.srcs = .{ srcA, srcB, srcC, RZ };
                d.scale_srcs = .{ @intCast(getBits(w, 40, 8)), @intCast(getBits(w, 52, 8)) };
            }
        },
        0x230 => {
            if (w[2] == 0x4100 and srcA == RZ and getBits(w, 61, 1) == 1) {
                d.mnemonic = if (getBits(w, 60, 1) == 0) "HADD2.F32.H0_H0" else "HADD2.F32.H1_H1";
                d.dst = dst;
                d.srcs[0] = srcB;
            }
        },
        encode.NVFP4_OPCODE => switch (w[2]) {
            0x0420_70ff => {
                d.mnemonic = "F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C";
                d.dst = dst;
                d.srcs = .{ srcA, srcB, srcC, RZ };
            },
            0x0204_02ff => {
                d.mnemonic = "F2FP.F16.E2M1.UNPACK_B";
                d.dst = dst;
                d.srcs[0] = srcB;
            },
            else => {},
        },
        0xb82 => { // LDC
            d.mnemonic = "LDC";
            d.dst = dst;
            // dynamic offset reg at 24 (RZ = static), not a real data dependency.
            d.imm = @intCast(getBits(w, 38, 16)); // 16-bit static CB offset
            d.bank = @intCast(getBits(w, 54, 5));
            d.has_imm = true;
        },
        0x7ac => { // LDCU
            d.mnemonic = "LDCU";
            d.dst_ureg = dst;
            d.imm = @intCast(getBits(w, 38, 16) * 2);
            d.bank = @intCast(getBits(w, 54, 5));
            d.has_imm = true;
        },
        0x981 => { // LDG.E (64-bit addr pair at bit 24)
            d.mnemonic = "LDG";
            d.dst = dst;
            d.srcs = .{ srcA, RZ, RZ, srcA +% 1 }; // addr lo + addr hi
        },
        0x986 => { // STG.E
            d.mnemonic = "STG";
            d.srcs = .{ srcA, srcB, RZ, srcA +% 1 }; // addr lo, data, addr hi
        },
        0x984 => { // LDS (shared load: ONE address register, no pair)
            // A shared address is a 32-bit byte offset into the CTA window, so
            // there is no second address register to report. See `encode.lds`.
            d.mnemonic = "LDS";
            d.dst = dst;
            d.srcs = .{ srcA, RZ, RZ, RZ }; // window offset @24
        },
        0x988 => { // STS (shared store: ONE address register, no pair)
            d.mnemonic = "STS";
            d.srcs = .{ srcA, srcB, RZ, RZ }; // window offset @24, data @32
        },
        0x983 => { // LDL (local load: ONE address register)
            d.mnemonic = "LDL";
            d.dst = dst;
            d.srcs = .{ srcA, RZ, RZ, RZ };
        },
        0x987 => { // STL (local store: ONE address register)
            d.mnemonic = "STL";
            d.srcs = .{ srcA, srcB, RZ, RZ };
        },
        0xb1d => { // BAR.SYNC (the workgroup barrier)
            // The bare opcode plus the guard predicate, and nothing else. It
            // reads and writes no register. See `encode.barSync`.
            d.mnemonic = "BAR.SYNC";
        },
        0x919 => { // S2R
            d.mnemonic = "S2R";
            d.dst = dst;
        },
        0x947 => { // BRA
            d.mnemonic = "BRA";
        },
        0x94d => { // EXIT
            d.mnemonic = "EXIT";
        },
        0x355 => { // BCLEAR (convergence barrier init)
            d.mnemonic = "BCLEAR";
            d.dst = @intCast(getBits(w, 24, 4)); // barrier reg @24..28
        },
        0x945 => { // BSSY (set convergence barrier at a reconvergence target)
            d.mnemonic = "BSSY";
            d.dst = @intCast(getBits(w, 16, 4)); // barrier-dst reg @16..20
        },
        0x941 => { // BSYNC (reconverge at a barrier)
            d.mnemonic = "BSYNC";
            d.srcs = .{ @intCast(getBits(w, 16, 4)), RZ, RZ, RZ }; // barrier-src reg @16..20
        },
        0x321 => { // ALD (vertex attribute load)
            d.mnemonic = "ALD";
            d.dst = dst;
            d.imm = @intCast(getBits(w, 40, 10)); // attribute byte address
            d.has_imm = true;
        },
        0x322 => { // AST (output attribute store)
            d.mnemonic = "AST";
            d.srcs = .{ srcB, RZ, RZ, RZ }; // data at bit 32
            d.imm = @intCast(getBits(w, 40, 10)); // output attribute byte address
            d.has_imm = true;
        },
        0x326 => { // IPA (fragment varying interpolate)
            d.mnemonic = "IPA";
            d.dst = dst;
            d.imm = @intCast(@as(u32, @intCast(getBits(w, 64, 8))) << 2); // attr byte addr
            d.has_imm = true;
        },
        0xf89 => { // SHFL.BFLY (all-immediate quad form)
            d.mnemonic = "SHFL.BFLY";
            d.dst = dst;
            d.srcs = .{ srcA, RZ, RZ, RZ }; // src at bit 24
        },
        0x822 => { // FSWZADD
            d.mnemonic = "FSWZADD";
            d.dst = dst;
            d.srcs = .{ srcA, srcC, RZ, RZ }; // src0@24 (shuffled), src1@64 (self)
        },
        encode.TEX_OPCODE => { // TEX (bindless 2D)
            d.mnemonic = "TEX";
            d.dst = dst; // dst[0] = R,G and dst+2 (bit 64) = B,A
            d.srcs = .{ srcA, srcB, RZ, RZ }; // coord pair @24, handle @32
        },
        else => {
            // Every arm below is ALU family, so the immediate form applies here and
            // nowhere else. A non-ALU opcode sets all 12 bits directly, and its bits
            // 9..11 are part of the opcode rather than a form (LDG 0x981 reads as
            // form 4), so this must NOT be tested outside this branch.
            switch (base9) {
                // ALU MOV: form 4 = immediate, form 1 = register copy.
                0x002 => {
                    d.dst = dst;
                    if (form == 4) {
                        d.mnemonic = "MOV.imm";
                        d.imm = @intCast(getBits(w, 32, 32)); // 32-bit immediate value
                        d.has_imm = true;
                    } else {
                        d.mnemonic = "MOV";
                        d.srcs[0] = srcB; // movReg sources at bit 32
                    }
                },
                0x010 => { // IADD3 (and ISUB / carry variants)
                    d.mnemonic = if (getBits(w, 63, 1) != 0) "IADD3.sub" else "IADD3";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x012 => { // LOP3.LUT
                    d.mnemonic = "LOP3";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x00c => { // ISETP -> predicate
                    d.mnemonic = "ISETP";
                    d.dst_pred = @intCast(getBits(w, 81, 3));
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                    if (form == 6) d.src_ureg = srcB;
                },
                0x00b => { // FSETP (float set-predicate) -> predicate
                    d.mnemonic = "FSETP";
                    d.dst_pred = @intCast(getBits(w, 81, 3));
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x007 => { // SEL
                    d.mnemonic = "SEL";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x019 => { // SHF
                    d.mnemonic = if (getBits(w, 76, 1) != 0) "SHF.R" else "SHF.L";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, srcC, RZ };
                },
                0x021 => {
                    d.mnemonic = if (getBits(w, 63, 1) != 0) "FADD.sub" else "FADD";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x020 => {
                    d.mnemonic = "FMUL";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, RZ, RZ };
                },
                0x023 => {
                    d.mnemonic = "FFMA";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, srcC, RZ };
                },
                0x024 => {
                    d.mnemonic = "IMAD";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, srcC, RZ };
                    if (form == 6) d.src_ureg = srcB;
                },
                0x026 => {
                    d.mnemonic = "IDP.4A";
                    d.dst = dst;
                    d.srcs = .{ srcA, aluB, srcC, RZ };
                },
                0x106 => {
                    d.mnemonic = "I2F";
                    d.dst = dst;
                    d.srcs = .{ aluB, RZ, RZ, RZ }; // i2f sources at bit 32
                },
                0x105 => {
                    d.mnemonic = "F2I";
                    d.dst = dst;
                    d.srcs = .{ aluB, RZ, RZ, RZ };
                },
                0x108 => { // MUFU (encode emits the register form -> full op 0x308)
                    d.mnemonic = "MUFU";
                    d.dst = dst;
                    d.srcs = .{ aluB, RZ, RZ, RZ };
                },
                else => {
                    d.mnemonic = "??";
                },
            }
            // The operand those 32..63 bits actually hold. `aluB` has already kept it
            // out of `srcs`; this reports the value itself. MOV.imm sets it already.
            if (alu_imm_form and !d.has_imm) {
                d.imm = @intCast(getBits(w, 32, 32));
                d.has_imm = true;
            }
        },
    }
    return d;
}

/// Decode an entire compiled code stream (`[]u32`, four dwords per instruction).
/// The caller owns the returned slice.
pub fn decode(allocator: std.mem.Allocator, code: []const u32) ![]Inst {
    std.debug.assert(code.len % 4 == 0);
    const n = code.len / 4;
    const out = try allocator.alloc(Inst, n);
    for (0..n) |i| {
        const w: encode.Inst = .{ code[i * 4], code[i * 4 + 1], code[i * 4 + 2], code[i * 4 + 3] };
        out[i] = decodeOne(w);
    }
    return out;
}

fn regName(buf: []u8, r: u8) []const u8 {
    if (r == RZ) return "RZ";
    // r is a u8, so the longest output is "R255" (4 bytes); callers pass a buffer
    // that fits. A failure here is a buffer-sizing bug in our code, not input.
    return std.fmt.bufPrint(buf, "R{d}", .{r}) catch unreachable;
}

/// Format a compiled code stream as a readable per-instruction listing. The caller
/// owns the returned string. Each line:
///   `NNN: [@PRED] MNEMONIC dst <- srcs   {stall, wb=N, wait=0xMM, reuse=0xR}`
pub fn format(allocator: std.mem.Allocator, code: []const u32) ![]u8 {
    const insts = try decode(allocator, code);
    defer allocator.free(insts);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var ba: [8]u8 = undefined;
    var bb: [8]u8 = undefined;

    for (insts, 0..) |it, i| {
        try out.print(allocator, "{d:>4}: ", .{i});
        // Guard predicate.
        if (it.sched.pred != PT or it.sched.pred_neg) {
            try out.print(allocator, "@{s}P{d} ", .{ if (it.sched.pred_neg) "!" else "", it.sched.pred });
        }
        try out.print(allocator, "{s}", .{it.mnemonic});
        var d_print_skip_dst = false;
        if (it.opcode == 0x947) { // BRA: print the taken condition + the word-unit delta
            // The condition lives at bits 87..89 (+ negate 90), the offset is SPLIT
            // (low 8 @16..24, high 48 @34..82), a 56-bit signed value.
            const cond: u8 = @intCast(getBits(it.raw, 87, 3));
            const cneg = getBits(it.raw, 90, 1) != 0;
            const lo: u64 = getBits(it.raw, 16, 8);
            const hi: u64 = getBits(it.raw, 34, 48);
            const raw56: u64 = lo | (hi << 8);
            const delta: i64 = (@as(i64, @bitCast(raw56 << 8))) >> 8; // sign-extend 56-bit
            if (cond != PT) try out.print(allocator, " @{s}P{d}", .{ if (cneg) "!" else "", cond });
            try out.print(allocator, " {d}", .{delta});
        }
        if (it.opcode == 0x945) { // BSSY: print B<n> + the byte delta to the reconvergence target
            const raw30: u32 = @intCast(getBits(it.raw, 34, 30));
            const delta: i32 = (@as(i32, @bitCast(raw30 << 2))) >> 2; // sign-extend the 30-bit field
            try out.print(allocator, " B{d}, {d}", .{ it.dst, delta });
            d_print_skip_dst = true;
        }
        if (it.opcode == 0x355) { // BCLEAR: print B<n>
            try out.print(allocator, " B{d}", .{it.dst});
            d_print_skip_dst = true;
        }
        if (it.opcode == 0x941) { // BSYNC: print B<n>
            try out.print(allocator, " B{d}", .{it.srcs[0]});
            d_print_skip_dst = true;
        }
        // Destination.
        if (d_print_skip_dst) {
            // barrier op: dst/srcs already printed as B<n>
        } else if (it.dst_pred != PT) {
            try out.print(allocator, " P{d}", .{it.dst_pred});
        } else if (it.dst_ureg != URZ) {
            try out.print(allocator, " UR{d}", .{it.dst_ureg});
        } else if (it.dst != RZ) {
            try out.print(allocator, " {s}", .{regName(&ba, it.dst)});
            // TEX writes a split RGBA block: dst..dst+1 here, dst[1] = bit64.
            if (it.opcode == encode.TEX_OPCODE) {
                const hi: u8 = @intCast(getBits(it.raw, 64, 8));
                try out.print(allocator, "..{s}|{s}..", .{ regName(&ba, it.dst + 1), regName(&bb, hi) });
            }
        }
        // Sources.
        var first = true;
        if (!d_print_skip_dst) {
            for (it.srcs ++ it.scale_srcs) |s| {
                if (s == RZ) continue;
                try out.print(allocator, "{s}{s}", .{ if (first) " <- " else ", ", regName(&ba, s) });
                first = false;
            }
            if (it.src_ureg != URZ) {
                try out.print(allocator, "{s}UR{d}", .{ if (first) " <- " else ", ", it.src_ureg });
                first = false;
            }
        }
        // Immediate / memory offset operand (MOV.imm value, LDC c[bank][off],
        // ALD/AST attribute byte address).
        if (it.has_imm) {
            if (it.opcode == 0xb82 or it.opcode == 0x7ac) {
                try out.print(allocator, ", c[{d}][0x{x}]", .{ it.bank, it.imm });
            } else if (it.opcode == 0x321 or it.opcode == 0x322) {
                try out.print(allocator, " @0x{x}", .{it.imm});
            } else {
                try out.print(allocator, ", 0x{x}", .{it.imm});
            }
        }
        // Scheduling control.
        try out.print(allocator, "   {{stall={d}", .{it.sched.stall});
        if (it.sched.wr_barrier != 7) try out.print(allocator, ", wb={d}", .{it.sched.wr_barrier});
        if (it.sched.rd_barrier != 7) try out.print(allocator, ", rb={d}", .{it.sched.rd_barrier});
        if (it.sched.wait_mask != 0) try out.print(allocator, ", wait=0x{x}", .{it.sched.wait_mask});
        if (it.sched.reuse_mask != 0) try out.print(allocator, ", reuse=0x{x}", .{it.sched.reuse_mask});
        try out.print(allocator, "}}", .{});
        if (it.opcode != 0x947 and it.opcode != 0x94d and it.mnemonic[0] == '?') {
            try out.print(allocator, "  [raw {x:0>8} {x:0>8} {x:0>8} {x:0>8}]", .{ it.raw[0], it.raw[1], it.raw[2], it.raw[3] });
        }
        try out.print(allocator, "\n", .{});
    }
    return out.toOwnedSlice(allocator);
}

// Tests: the disassembler is the strict inverse of the encoder.

test "decodes the hardware-verified MOV/STG/EXIT round-trip" {
    const mov = decodeOne(encode.movImm(2, 0xcafe, .{}));
    try std.testing.expectEqual(@as(u12, 0x802), mov.opcode); // MOV imm = base 0x002 | form 4<<9
    try std.testing.expectEqualStrings("MOV.imm", mov.mnemonic);
    try std.testing.expectEqual(@as(u8, 2), mov.dst);

    const movr = decodeOne(encode.movReg(5, 7, .{}));
    try std.testing.expectEqualStrings("MOV", movr.mnemonic);
    try std.testing.expectEqual(@as(u8, 5), movr.dst);
    try std.testing.expectEqual(@as(u8, 7), movr.srcs[0]);

    const stg = decodeOne(encode.stgU32(0, 2, .{}));
    try std.testing.expectEqualStrings("STG", stg.mnemonic);
    try std.testing.expectEqual(@as(u8, 0), stg.srcs[0]); // addr lo
    try std.testing.expectEqual(@as(u8, 2), stg.srcs[1]); // data
    try std.testing.expectEqual(@as(u8, 1), stg.srcs[3]); // addr hi (lo+1)

    const ex = decodeOne(encode.exit(.{ .stall = 1 }));
    try std.testing.expectEqualStrings("EXIT", ex.mnemonic);
    try std.testing.expectEqual(@as(u4, 1), ex.sched.stall);
}

test "decodes uniform parameter loads and mixed ALU sources" {
    const load = decodeOne(encode.ldcu(4, 0, 8, .{}));
    try std.testing.expectEqualStrings("LDCU", load.mnemonic);
    try std.testing.expectEqual(@as(u8, 4), load.dst_ureg);
    try std.testing.expectEqual(RZ, load.dst);
    try std.testing.expectEqual(@as(u32, 8), load.imm);

    const mul = decodeOne(encode.imadUreg(6, 7, 4, RZ, .{}));
    try std.testing.expectEqualStrings("IMAD", mul.mnemonic);
    try std.testing.expectEqual(@as(u8, 7), mul.srcs[0]);
    try std.testing.expectEqual(@as(u8, 4), mul.src_ureg);
    try std.testing.expectEqual(RZ, mul.srcs[1]);
}

test "decodes the shared-memory and barrier ops this backend emits" {
    // These three came out of `compileKernel` as `??` while the encoder was
    // already emitting them, so a listing of a kernel that used shared memory
    // hid three instructions from every reader of it.
    const lds = decodeOne(encode.ldsU32(6, 4, .{}));
    try std.testing.expectEqual(@as(u12, 0x984), lds.opcode);
    try std.testing.expectEqualStrings("LDS", lds.mnemonic);
    try std.testing.expectEqual(@as(u8, 6), lds.dst);
    try std.testing.expectEqual(@as(u8, 4), lds.srcs[0]); // ONE address register
    try std.testing.expectEqual(RZ, lds.srcs[3]); // and no pair high half

    const sts = decodeOne(encode.stsU32(4, 6, .{}));
    try std.testing.expectEqual(@as(u12, 0x988), sts.opcode);
    try std.testing.expectEqualStrings("STS", sts.mnemonic);
    try std.testing.expectEqual(@as(u8, 4), sts.srcs[0]); // window offset
    try std.testing.expectEqual(@as(u8, 6), sts.srcs[1]); // data
    try std.testing.expectEqual(RZ, sts.srcs[3]);

    const bar = decodeOne(encode.barSync(.{ .stall = 5 }));
    try std.testing.expectEqual(@as(u12, 0xb1d), bar.opcode);
    try std.testing.expectEqualStrings("BAR.SYNC", bar.mnemonic);
    try std.testing.expectEqual(RZ, bar.dst); // reads and writes nothing
    try std.testing.expectEqual(PT, bar.dst_pred);
    try std.testing.expectEqual(@as(u4, 5), bar.sched.stall);

    // A guarded barrier keeps its predicate, which is how a barrier inside a
    // divergent region is expressed without a branch.
    const guarded = decodeOne(encode.barSync(.{ .pred = 2 }));
    try std.testing.expectEqualStrings("BAR.SYNC", guarded.mnemonic);
    try std.testing.expectEqual(@as(u8, 2), guarded.sched.pred);
}

test "decodes the scheduling control (barriers + wait mask + guard)" {
    const w = encode.iadd3(3, 1, 2, .{ .pred = 0, .pred_neg = true, .stall = 2, .wait_mask = 0b10, .wr_barrier = 4 });
    const d = decodeOne(w);
    try std.testing.expectEqualStrings("IADD3", d.mnemonic);
    try std.testing.expectEqual(@as(u8, 3), d.dst);
    try std.testing.expectEqual(@as(u8, 1), d.srcs[0]);
    try std.testing.expectEqual(@as(u8, 2), d.srcs[1]);
    try std.testing.expectEqual(@as(u8, 0), d.sched.pred);
    try std.testing.expect(d.sched.pred_neg);
    try std.testing.expectEqual(@as(u4, 2), d.sched.stall);
    try std.testing.expectEqual(@as(u3, 4), d.sched.wr_barrier);
    try std.testing.expectEqual(@as(u6, 0b10), d.sched.wait_mask);
}

test "decodes the derivative + texture ops the wall hunt needs" {
    const shfl = decodeOne(encode.shflBflyQuad(5, 4, 1, .{}));
    try std.testing.expectEqualStrings("SHFL.BFLY", shfl.mnemonic);
    try std.testing.expectEqual(@as(u8, 5), shfl.dst);
    try std.testing.expectEqual(@as(u8, 4), shfl.srcs[0]);

    const fswz = decodeOne(encode.fswzadd(6, 5, 4, .{ .sub_left, .sub_right, .sub_left, .sub_right }, .{}));
    try std.testing.expectEqualStrings("FSWZADD", fswz.mnemonic);
    try std.testing.expectEqual(@as(u8, 6), fswz.dst);
    try std.testing.expectEqual(@as(u8, 5), fswz.srcs[0]); // shuffled
    try std.testing.expectEqual(@as(u8, 4), fswz.srcs[1]); // self

    const tex = decodeOne(encode.tex2d(20, 24, 26, .{}));
    try std.testing.expectEqualStrings("TEX", tex.mnemonic);
    try std.testing.expectEqual(@as(u8, 20), tex.dst); // R,G
    try std.testing.expectEqual(@as(u8, 24), tex.srcs[0]); // coord pair
    try std.testing.expectEqual(@as(u8, 26), tex.srcs[1]); // handle

    const ipa = decodeOne(encode.ipa(7, encode.ATTR_GENERIC0, .{}));
    try std.testing.expectEqualStrings("IPA", ipa.mnemonic);
    try std.testing.expectEqual(@as(u8, 7), ipa.dst);

    const mufu = decodeOne(encode.mufu(8, 9, .rcp, .{}));
    try std.testing.expectEqualStrings("MUFU", mufu.mnemonic);
    try std.testing.expectEqual(@as(u8, 8), mufu.dst);
    try std.testing.expectEqual(@as(u8, 9), mufu.srcs[0]);
}

test "format produces a readable listing with registers and barriers" {
    const insts = [_]encode.Inst{
        encode.s2r(4, encode.SR_TID_X, .{ .wr_barrier = 0 }),
        encode.imad(5, 4, 6, RZ, .{ .wait_mask = 1 }),
        encode.exit(.{ .stall = 1 }),
    };
    // Flatten to the [code]u32 stream the disassembler consumes (4 dwords/inst).
    var code: [insts.len * 4]u32 = undefined;
    for (insts, 0..) |w, i| {
        code[i * 4 + 0] = w[0];
        code[i * 4 + 1] = w[1];
        code[i * 4 + 2] = w[2];
        code[i * 4 + 3] = w[3];
    }
    const txt = try format(std.testing.allocator, &code);
    defer std.testing.allocator.free(txt);
    // The listing must name the S2R's destination register and its write barrier,
    // and the IMAD's wait mask - the exact fields the register/scoreboard diff reads.
    try std.testing.expect(std.mem.indexOf(u8, txt, "S2R R4") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "wb=0") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "IMAD R5") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "wait=0x1") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "EXIT") != null);
}

test "an immediate ALU operand is not decoded as a source register" {
    // Bits 32..63 of an immediate-form ALU instruction hold the operand. Before this
    // was form-aware, the decoder read bits 32..39 as a register, so the low byte of
    // the constant became a phantom source. The immediate here is chosen so that low
    // byte is a PLAUSIBLE register number: 0x00000011 would read as R17. A test whose
    // immediate had a zero low byte would pass against the broken decoder too.
    const imm: u32 = 0x00000011;

    const add = decodeOne(encode.faddImm(6, 4, imm, .{}));
    try std.testing.expectEqualStrings("FADD", add.mnemonic);
    try std.testing.expectEqual(@as(u8, 6), add.dst);
    try std.testing.expectEqual(@as(u8, 4), add.srcs[0]); // the real register source
    try std.testing.expectEqual(RZ, add.srcs[1]); // NOT R17
    try std.testing.expect(add.has_imm);
    try std.testing.expectEqual(imm, add.imm);

    const mul = decodeOne(encode.fmulImm(7, 5, imm, .{}));
    try std.testing.expectEqual(RZ, mul.srcs[1]);
    try std.testing.expectEqual(imm, mul.imm);

    const iadd = decodeOne(encode.iadd3Imm(8, 9, imm, .{}));
    try std.testing.expectEqual(@as(u8, 9), iadd.srcs[0]);
    try std.testing.expectEqual(RZ, iadd.srcs[1]);
    try std.testing.expectEqual(imm, iadd.imm);

    // The REGISTER form must still report its register. A decoder that simply stopped
    // reading bits 32..39 would pass every assertion above and break every one here,
    // so this is the guard in the other direction.
    const add_reg = decodeOne(encode.fadd(6, 4, 17, .{}));
    try std.testing.expectEqual(@as(u8, 4), add_reg.srcs[0]);
    try std.testing.expectEqual(@as(u8, 17), add_reg.srcs[1]);
    try std.testing.expect(!add_reg.has_imm);

    const imad_reg = decodeOne(encode.imad(5, 4, 6, 7, .{}));
    try std.testing.expectEqual(@as(u8, 6), imad_reg.srcs[1]);
    try std.testing.expectEqual(@as(u8, 7), imad_reg.srcs[2]);
    try std.testing.expect(!imad_reg.has_imm);

    // A NON-ALU opcode must be untouched. LDG is 0x981, whose bits 9..11 read as 4,
    // the same value form 4 uses. Testing the form outside the ALU branch would give
    // it a phantom immediate.
    const ldg = decodeOne(encode.ldgU32(4, 6, .{}));
    try std.testing.expectEqualStrings("LDG", ldg.mnemonic);
    try std.testing.expect(!ldg.has_imm);
}

test "an FFMA with an immediate ADDEND decodes in the form-2 operand order" {
    // Form 2 keeps the multiplier REGISTER at bits 64..71 and puts the addend IMMEDIATE
    // at bits 32..63, so the printed order must be dst, srcA, multiplier, imm. The
    // immediate-aware `aluB` already keeps bits 32..39 out of `srcs` for BOTH immediate
    // forms, and the multiplier at 64 lands in `srcs[2]`, so the listing names it in the
    // right place. `nvdisasm -b SM120 -c` prints this exact word as
    // `FFMA R6, R4, R9, 0.05`.
    const five_hundredths: u32 = @bitCast(@as(f32, 0.05));
    const w = encode.ffmaAddendImm(6, 4, 9, five_hundredths, .{});
    const d = decodeOne(w);
    try std.testing.expectEqual(@as(u12, 0x423), d.opcode); // 0x023 with form 2
    try std.testing.expectEqualStrings("FFMA", d.mnemonic);
    try std.testing.expectEqual(@as(u8, 6), d.dst);
    try std.testing.expectEqual(@as(u8, 4), d.srcs[0]); // srcA, the value scaled
    try std.testing.expectEqual(RZ, d.srcs[1]); // the immediate is NOT a source register
    try std.testing.expectEqual(@as(u8, 9), d.srcs[2]); // the multiplier register at 64
    try std.testing.expect(d.has_imm);
    try std.testing.expectEqual(five_hundredths, d.imm);
    // The form-4 immediate FFMA keeps its own operand order: the multiplier is the
    // immediate at 32..63 and the ADDEND is the register at 64.
    const quarter: u32 = @bitCast(@as(f32, 0.25));
    const f4 = decodeOne(encode.ffmaImm(6, 4, quarter, 9, .{}));
    try std.testing.expectEqual(@as(u12, 0x823), f4.opcode);
    try std.testing.expectEqual(@as(u8, 4), f4.srcs[0]);
    try std.testing.expectEqual(@as(u8, 9), f4.srcs[2]); // the addend register at 64
    try std.testing.expectEqual(quarter, f4.imm);
}

test "the operand-reuse bits survive an encode/decode round trip" {
    // Bit 122 marks the operand at bits 24..31, bit 123 the second source, and bit 124
    // the third. A form-2 FFMA carries its multiplier register as the SECOND source, so
    // a chain-reader marking that register sets bit 123 only, exactly as ptxas does on
    // the `FFMA Rd, Ra, R9.reuse, 0.05` chain it emits for this shape.
    const five_hundredths: u32 = @bitCast(@as(f32, 0.05));
    const chain = encode.ffmaAddendImm(6, 4, 9, five_hundredths, .{ .reuse_mask = 0b0010 });
    const d = decodeOne(chain);
    try std.testing.expectEqual(@as(u4, 0b0010), d.sched.reuse_mask);
    try std.testing.expectEqual(@as(u4, 0), decodeOne(encode.ffmaAddendImm(6, 4, 9, five_hundredths, .{})).sched.reuse_mask);
    // A form-1 FFMA marks all three register slots with the low three bits.
    const reg = encode.ffma(6, 4, 7, 8, .{ .reuse_mask = 0b0101 });
    const rd = decodeOne(reg);
    try std.testing.expectEqual(@as(u4, 0b0101), rd.sched.reuse_mask);
    try std.testing.expectEqual(@as(u8, 4), rd.srcs[0]); // bit 122 marks this one
    try std.testing.expectEqual(@as(u8, 7), rd.srcs[1]); // bit 123 this one
    try std.testing.expectEqual(@as(u8, 8), rd.srcs[2]); // bit 124 this one
    // The reuse bits share dword 3 with the stall and the wait mask, and decode apart
    // from both.
    const both = decodeOne(encode.ffma(6, 4, 7, 8, .{ .stall = 3, .wait_mask = 0x21, .reuse_mask = 0b1000 }));
    try std.testing.expectEqual(@as(u4, 3), both.sched.stall);
    try std.testing.expectEqual(@as(u6, 0x21), both.sched.wait_mask);
    try std.testing.expectEqual(@as(u4, 0b1000), both.sched.reuse_mask);
}

test "native NVFP4 SM120 conversion words and register order" {
    const pack = encode.packNvFp4(@fromBackingInt(5), 5, 0, .{});
    const unpack = encode.unpackNvFp4(7, @fromBackingInt(4), .{});
    const high = encode.widenHalf(4, 0, 1, .{});
    try std.testing.expectEqualSlices(u32, &.{ 0x0005723e, 5, 0x042070ff }, pack[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 0xff07723e, 4, 0x020402ff }, unpack[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 0xff047230, 0x30000000, 0x4100 }, high[0..3]);
    const p = decodeOne(pack);
    try std.testing.expectEqualStrings("F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C", p.mnemonic);
    try std.testing.expectEqualSlices(u8, &.{ 0, 5, RZ, RZ }, &p.srcs);
    const u = decodeOne(unpack);
    try std.testing.expectEqualStrings("F2FP.F16.E2M1.UNPACK_B", u.mnemonic);
    try std.testing.expectEqualSlices(u8, &.{ 4, RZ, RZ, RZ }, &u.srcs);
    try std.testing.expectEqualStrings("HADD2.F32.H1_H1", decodeOne(high).mnemonic);
}

test "NVFP4 OMMA SM120 register fields include both scale words" {
    const inst = encode.ommaNvFp4(12, 4, 8, 12, 10, 11, .{});
    try std.testing.expectEqualSlices(u32, &.{ 0x040c747f, 0x70b00a08, 0x00043e0c }, inst[0..3]);
    const d = decodeOne(inst);
    try std.testing.expectEqualStrings("OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", d.mnemonic);
    try std.testing.expectEqualSlices(u8, &.{ 4, 8, 12, RZ }, &d.srcs);
    try std.testing.expectEqualSlices(u8, &.{ 10, 11 }, &d.scale_srcs);
}

test "SM120 warp products decode all operand groups" {
    const kinds = [_][]const u8{ "IMMA.16832.S8.S8", "IMMA.16832.U8.U8", "HMMA.16816.F32", "HMMA.16816.F32.BF16", "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "OMMA.SF.16864.F32.E2M1.E2M1.E8" };
    for (kinds, [_]u32{ 0x405c0c, 0x400c0c, 0x180c, 0x4180c, 0x43e0c, 0x83e0c }, 0..) |name, mode, i| {
        const d = decodeOne(.{ ([_]u32{ 0x04047237, 0x04047237, 0x0404723c, 0x0404723c, 0x0404747f, 0x0404747f })[i], if (i >= 4) 0x70b00a08 else 8, mode, 0x004fde00 });
        try std.testing.expectEqualStrings(name, d.mnemonic);
        try std.testing.expectEqual(4, d.dst);
        try std.testing.expectEqualSlices(u8, &.{ 4, 8, 12 }, d.srcs[0..3]);
    }
}
