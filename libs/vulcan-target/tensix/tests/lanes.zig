//! Dst and the vector unit of a Blackhole tile with the true place of each value: a load takes four
//! rows and every second column. The arithmetic follows the functional models of the instruction
//! set documents. A read of a row that nothing has written since the last clear fails.

const std = @import("std");
const encode = @import("../encode.zig");

pub const lanes = 32;

pub const Dst = struct {
    bits: [1024][16]u16 = @splat(@splat(0)),
    valid: [1024]bool = @splat(false),

    /// The row of the upper half of a row of 32 bit values. The lower half is eight rows on.
    fn wide(r: u32) u32 {
        return (r & 0x1f8) << 1 | (r & 0x207);
    }

    pub fn clear(d: *Dst) void {
        d.valid = @splat(false);
        for (&d.bits) |*r| r.* = @splat(0xdead);
    }

    pub fn clearHalf(d: *Dst, half: u32) void {
        const from = 512 * half;
        @memset(d.valid[from..][0..512], false);
        for (d.bits[from..][0..512]) |*r| r.* = @splat(0xdead);
    }

    pub fn put32(d: *Dst, r: u32, c: usize, v: u32) void {
        const at = wide(r);
        d.bits[at][c] = @intCast(v >> 16);
        d.bits[at + 8][c] = @truncate(v);
        d.valid[at] = true;
    }

    /// The matrix unit writes whole rows, so a row without data starts with zeros.
    pub fn open(d: *Dst, r: u32) void {
        const at = wide(r);
        if (d.valid[at]) return;
        d.bits[at] = @splat(0);
        d.bits[at + 8] = @splat(0);
        d.valid[at] = true;
    }

    pub fn put16(d: *Dst, r: u32, c: usize, v: u16) void {
        d.bits[r][c] = v;
        d.valid[r] = true;
    }

    pub fn written32(d: *const Dst, r: u32) bool {
        return d.valid[wide(r)];
    }

    /// The matrix unit and the packer read a row without data as zeros.
    pub fn get32(d: *const Dst, r: u32, c: usize) u32 {
        const at = wide(r);
        return if (d.valid[at]) @as(u32, d.bits[at][c]) << 16 | d.bits[at + 8][c] else 0;
    }
};

pub const Error = error{ NotAnInstruction, UnknownMode, UnexpectedInstruction, NoData, NeedsNop, LateRead, ReadOnly };

pub const Unit = struct {
    reg: [16][lanes]u32 = undefined,
    offset: u32 = 0,
    /// The register that the word before wrote a cycle late, and whether that word was a rotation.
    late: ?u4 = null,
    rotated: bool = false,
    /// Words, and the cycles they take with the stalls for late results.
    words: u64 = 0,
    cycles: u64 = 0,

    pub fn init() Unit {
        var u: Unit = .{};
        for (&u.reg) |*r| r.* = @splat(0x7fc0_1234);
        u.reg[8] = @splat(@bitCast(@as(f32, 0.8373)));
        u.reg[9] = @splat(0);
        u.reg[10] = @splat(@bitCast(@as(f32, 1)));
        return u;
    }

    fn f(u: *const Unit, r: u4, l: usize) f32 {
        const v: f32 = @bitCast(u.reg[r][l]);
        return if (std.math.isNormal(v) or v != v or std.math.isInf(v)) v else 0;
    }

    fn row(u: *const Unit, imm: u10) struct { u32, u32 } {
        const at = (@as(u32, imm) + u.offset) & 0x3ff;
        return .{ at & ~@as(u32, 3), at >> 1 & 1 };
    }

    fn reads(ins: encode.Instruction) [3]?u4 {
        return switch (ins) {
            .sfpmad => |s| .{ s.va, s.vb, s.vc },
            .sfpmov => |s| .{ s.vc, null, null },
            .sfpstore => |s| .{ s.vd, null, null },
            .sfpswap => |s| .{ s.vc, s.vd, null },
            .sfpshft => |s| .{ s.vc, null, null },
            .sfpiadd => |s| .{ s.vc, s.vd, null },
            .sfpshft2 => |s| .{ s.vc, null, null },
            .sfpstochrnd => |s| .{ s.vc, null, null },
            .sfparecip => |s| .{ s.vc, null, null },
            else => .{ null, null, null },
        };
    }

    /// The hardware does not see these reads of a late result, so the program must keep away.
    fn hidden(ins: encode.Instruction, r: u4) bool {
        return switch (ins) {
            .sfpswap => |s| s.vc == r or s.vd == r,
            .sfpiadd => |s| s.vd == r,
            .sfpshft2 => |s| s.vc == r,
            else => false,
        };
    }

    pub fn step(u: *Unit, d: *Dst, word: u32) Error!void {
        const ins = encode.Instruction.decode(word) orelse return error.NotAnInstruction;
        if (u.rotated and ins != .sfpnop) return error.NeedsNop;
        u.words += 1;
        u.cycles += if (ins == .sfpswap) 2 else 1;
        if (u.late) |r| {
            if (hidden(ins, r)) return error.LateRead;
            for (reads(ins)) |x| if (x == r) {
                u.cycles += 1;
                break;
            };
        }
        u.late = null;
        u.rotated = false;
        switch (ins) {
            .sfpnop, .sfpencc => {},
            .sfpload => |s| {
                try writable(s.vd);
                const at, const odd = u.row(s.imm10);
                for (0..lanes) |l| {
                    const r = at + @as(u32, @intCast(l / 8));
                    const c = l % 8 * 2 + odd;
                    u.reg[s.vd][l] = switch (s.mod0) {
                        3 => if (d.written32(r)) d.get32(r, c) else return error.NoData,
                        2 => if (d.valid[r]) @as(u32, d.bits[r][c]) << 16 else return error.NoData,
                        else => return error.UnknownMode,
                    };
                }
            },
            .sfpstore => |s| {
                if (s.mod0 != 3) return error.UnknownMode;
                const at, const odd = u.row(s.imm10);
                for (0..lanes) |l| d.put32(at + @as(u32, @intCast(l / 8)), l % 8 * 2 + odd, u.reg[s.vd][l]);
            },
            .sfploadi => |s| {
                try writable(s.vd);
                for (&u.reg[s.vd]) |*l| l.* = switch (s.mod0) {
                    0 => @as(u32, s.imm16) << 16,
                    8 => @as(u32, s.imm16) << 16 | (l.* & 0xffff),
                    10 => l.* & 0xffff_0000 | s.imm16,
                    else => return error.UnknownMode,
                };
            },
            .sfpmad => |s| {
                if (s.mod1 > 1) return error.UnknownMode;
                try writable(s.vd);
                var out: [lanes]u32 = undefined;
                for (&out, 0..) |*o, l| {
                    const a = if (s.mod1 == 1) -u.f(s.va, l) else u.f(s.va, l);
                    o.* = @bitCast(@mulAdd(f32, a, u.f(s.vb, l), u.f(s.vc, l)));
                }
                u.reg[s.vd] = out;
                u.late = s.vd;
            },
            .sfpmov => |s| {
                if (s.mod1 != 0) return error.UnknownMode;
                try writable(s.vd);
                u.reg[s.vd] = u.reg[s.vc];
            },
            .sfpswap => |s| {
                if (s.mod1 != 1) return error.UnknownMode;
                try writable(s.vd);
                try writable(s.vc);
                for (0..lanes) |l| {
                    const x = u.f(s.vd, l);
                    const y = u.f(s.vc, l);
                    u.reg[s.vd][l] = @bitCast(@min(x, y));
                    u.reg[s.vc][l] = @bitCast(@max(x, y));
                }
            },
            .sfpshft => |s| {
                if (s.mod1 != 5 or s.imm12 >= 0) return error.UnknownMode;
                try writable(s.vd);
                for (0..lanes) |l| u.reg[s.vd][l] = u.reg[s.vc][l] >> @intCast(-s.imm12);
            },
            .sfpiadd => |s| {
                if (s.mod1 != 6) return error.UnknownMode;
                try writable(s.vd);
                for (0..lanes) |l| u.reg[s.vd][l] = u.reg[s.vc][l] -% u.reg[s.vd][l];
            },
            .sfpshft2 => |s| {
                if (s.mod1 != 3) return error.UnknownMode;
                try writable(s.vd);
                const v = u.reg[s.vc];
                for (0..lanes) |l| u.reg[s.vd][l] = if (l & 7 != 0) v[l - 1] else v[l + 7];
                u.rotated = true;
            },
            .sfpstochrnd => |s| {
                if (s.mod1 != 1 or s.rounding != .nearest or s.imm5 != 0) return error.UnknownMode;
                try writable(s.vd);
                for (0..lanes) |l| {
                    const x = u.reg[s.vc][l];
                    const cut = x & 0xffff;
                    u.reg[s.vd][l] = if (x >> 23 & 0xff == 0) 0 else x - cut + if (cut >= 0x8000) @as(u32, 0x1_0000) else 0;
                }
            },
            .sfparecip => |s| {
                if (s.mod1 != 0) return error.UnknownMode;
                try writable(s.vd);
                for (0..lanes) |l| u.reg[s.vd][l] = reciprocal(u.reg[s.vc][l]);
            },
            else => return error.UnexpectedInstruction,
        }
    }

    fn writable(r: u4) Error!void {
        if (r > 7) return error.ReadOnly;
    }
};

/// The estimate of the hardware has seven bits of the mantissa. Here they come from the middle of
/// the interval, which has the same error of about half a percent.
fn reciprocal(x: u32) u32 {
    const sign = x & 0x8000_0000;
    const a = x - sign;
    if (a < 0x0080_0000) return sign | 0x7f80_0000;
    if (a >= 0x7e80_0000) return sign;
    const middle: f32 = @bitCast(a & 0xffff_0000 | 0x8000);
    const r: u32 = @bitCast(1 / middle);
    return sign | (r +% 0x8000) & 0xffff_0000;
}
