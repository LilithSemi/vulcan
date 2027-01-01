//! Word sequences for the vector unit of a Blackhole tile, for values in FP32. The vector unit
//! works on 32 values at a time: four rows of Dst and every second column of one face. A tile of
//! 32 x 32 values has eight groups of four rows, and a group has four places: the even and the odd
//! columns of the left face, then those of the right face.
//!
//! A factor for each row is a tile where every place holds one factor, the same value in all eight
//! columns. So one tile keeps the factors of four streams for 32 rows, stream `s` at place `s`.

const std = @import("std");
const encode = @import("encode.zig");
const config = @import("config.zig");

pub const groups = 8;
pub const places = 4;
pub const streams = 4;

/// The first row of the group `g` of a tile.
pub fn groupRow(g: u32) u32 {
    return if (g < 4) 4 * g else 16 + 4 * g;
}

/// The part of the address of a load that selects the place `p` of a group.
pub fn placeRow(p: u32) u32 {
    return (p >> 1) * 16 + (p & 1) * 2;
}

/// The rows of Dst that the kernels use. A tile in FP32 has 64 rows of the 32 bit view, a tile in
/// BF16 has 64 rows of the 16 bit view. The rows of the 16 bit view from 512 on are the same memory
/// as those of the 32 bit view from 256 on.
pub const wide_rows = 64;
/// The tile of the sums and of the factors, in the 32 bit view.
pub const factor_row = 4 * wide_rows;
/// Four BF16 tiles, one for each stream.
pub const narrow_row = 512;
/// The BF16 tile of the block output.
pub const output_row = narrow_row;
/// The BF16 tile of the write gains.
pub const gain_row = narrow_row + 64;
/// The BF16 tile of the norm weights. Clear of the factor tile.
pub const weight_row = narrow_row + 128;

pub const max_words = 32;

/// A sequence that fits in the replay buffer.
pub const Words = struct {
    items: [max_words]u32 = undefined,
    len: usize = 0,

    fn put(self: *Words, i: anytype) void {
        self.items[self.len] = @bitCast(i);
        self.len += 1;
    }

    pub fn slice(self: *const Words) []const u32 {
        return self.items[0..self.len];
    }

    fn load(self: *Words, vd: u4, format: Format, at: u32) void {
        self.put(encode.Sfpload{ .vd = vd, .mod0 = @backingInt(format), .addr_mod = 7, .imm10 = @intCast(at) });
    }

    fn store(self: *Words, vd: u4, at: u32) void {
        self.put(encode.Sfpstore{ .vd = vd, .mod0 = @backingInt(Format.fp32), .addr_mod = 7, .imm10 = @intCast(at) });
    }

    /// `vd = va * vb + vc`.
    fn mad(self: *Words, va: u4, vb: u4, vc: u4, vd: u4) void {
        self.put(encode.Sfpmad{ .va = va, .vb = vb, .vc = vc, .vd = vd });
    }

    fn mov(self: *Words, vc: u4, vd: u4) void {
        self.put(encode.Sfpmov{ .vc = vc, .vd = vd });
    }

    /// A constant that a BF16 value holds without loss.
    fn set(self: *Words, vd: u4, v: f32) void {
        self.put(constant(vd, v));
    }

    fn nop(self: *Words) void {
        self.put(encode.Sfpnop{});
    }

    /// The register `v` becomes the nearest BF16 value, so the packer cuts only zero bits.
    fn round(self: *Words, v: u4) void {
        self.put(roundWord(v));
    }
};

const Format = enum(u4) { bf16 = 2, fp32 = 3 };

const zero = 9;
const one = 10;

fn constant(vd: u4, v: f32) encode.Sfploadi {
    const bits: u32 = @bitCast(v);
    std.debug.assert(bits & 0xffff == 0);
    return .{ .vd = vd, .mod0 = 0, .imm16 = @intCast(bits >> 16) };
}

fn roundWord(v: u4) encode.Sfpstochrnd {
    return .{ .vd = v, .vc = v, .mod1 = 1 };
}

/// The two halves of the FP32 constant `v`, upper half first.
fn halves(vd: u4, v: f32) [2]u32 {
    const bits: u32 = @bitCast(v);
    return .{
        @bitCast(encode.Sfploadi{ .vd = vd, .mod0 = 8, .imm16 = @intCast(bits >> 16) }),
        @bitCast(encode.Sfploadi{ .vd = vd, .mod0 = 10, .imm16 = @truncate(bits) }),
    };
}

/// Sets address modifier 7 to zero and turns all lanes on. Every program sends it once.
pub fn setup() [4]u32 {
    return .{
        @bitCast(encode.Setc16{ .cfg_index = config.addrModAb(7) }),
        @bitCast(encode.Setc16{ .cfg_index = config.addrModDst(7) }),
        @bitCast(encode.Setc16{ .cfg_index = config.addrModBias(7) }),
        @bitCast(encode.Sfpencc{ .imm2 = 3, .mod1 = 0xa }),
    };
}

/// Zeros in the four places of a group of the factor tile.
pub fn clearSums() Words {
    var w: Words = .{};
    w.mov(zero, 0);
    for (0..places) |p| w.store(0, factor_row + placeRow(@intCast(p)));
    return w;
}

/// Adds the squares of a group of tile `s` to place `s` of the group in the factor tile. Each of
/// the eight columns keeps its own sum.
pub fn addSquares(s: u32) Words {
    var w: Words = .{};
    w.load(0, .fp32, factor_row + placeRow(s));
    for (0..places) |p| {
        w.load(1, .fp32, wide_rows * s + placeRow(@intCast(p)));
        w.mad(1, 1, 0, 0);
    }
    w.store(0, factor_row + placeRow(s));
    return w;
}

/// Adds the eight columns of place `s`. All of them hold the sum of the row afterwards.
pub fn foldSums(s: u32) Words {
    var w: Words = .{};
    w.load(0, .fp32, factor_row + placeRow(s));
    w.mov(0, 1);
    for (0..7) |_| {
        // The unit takes only a word without effect after a rotation.
        w.put(encode.Sfpshft2{ .vc = 1, .vd = 1, .mod1 = 3 });
        w.nop();
        w.mad(1, one, 0, 0);
    }
    w.store(0, factor_row + placeRow(s));
    return w;
}

pub const eps: f32 = 1e-6;

/// The constants of `rootOf` that stay the same, in the registers 3, 4, 5 and 7.
pub fn rootSetup() [6]u32 {
    const e = halves(4, eps);
    const m = halves(5, @bitCast(@as(u32, 0x5f37_59df)));
    return .{ @bitCast(constant(3, -0.5)), e[0], e[1], m[0], m[1], @bitCast(constant(7, 1.5)) };
}

/// The words without the constant that set register 6 to one divided by the count of values. The
/// caller adds the upper and the lower half of the FP32 value.
pub fn scaleSetup() [2]u32 {
    return halves(6, 0);
}

/// Turns the sum of place `s` into 1 / sqrt(sum * scale + eps), with an integer estimate and three
/// Newton steps.
pub fn rootOf(s: u32) Words {
    var w: Words = .{};
    w.load(0, .fp32, factor_row + placeRow(s));
    w.mad(0, 6, 4, 0);
    w.nop();
    w.put(encode.Sfpshft{ .vc = 0, .vd = 1, .imm12 = -1, .mod1 = 5 });
    w.nop();
    w.put(encode.Sfpiadd{ .vc = 5, .vd = 1, .mod1 = 6 });
    w.mad(0, 3, zero, 0);
    for (0..3) |_| {
        w.mad(1, 1, zero, 2);
        w.mad(2, 0, 7, 2);
        w.mad(1, 2, zero, 1);
    }
    w.store(1, factor_row + placeRow(s));
    return w;
}

/// The norm weights of stream `s` for the registers 4 to 7. The group `s` of the weight tile has
/// the 32 weights of the tile column in each of its rows.
pub fn loadWeights(s: u32) Words {
    var w: Words = .{};
    for (0..places) |p| w.load(@intCast(4 + p), .bf16, weight_row + 4 * s + placeRow(@intCast(p)));
    return w;
}

/// n = x * factor * (1 + weight) for a group of tile `s`, rounded to BF16.
pub fn normalize(s: u32) Words {
    var w: Words = .{};
    w.load(1, .fp32, factor_row + placeRow(s));
    for (0..places) |p| {
        const at = wide_rows * s + placeRow(@intCast(p));
        w.load(0, .fp32, at);
        w.mad(0, 1, zero, 0);
        w.mad(0, @intCast(4 + p), 0, 0);
        w.round(0);
        w.store(0, at);
    }
    return w;
}

/// The constants of the sigmoid in the registers 4 to 7. e^x is a polynomial of x / 64 to the
/// 64th power.
pub fn sigmoidSetup() [4]u32 {
    return .{
        @bitCast(constant(4, -1.0 / 64.0)),
        @bitCast(constant(5, 0.041748046875)),
        @bitCast(constant(6, 0.1669921875)),
        @bitCast(constant(7, 0.5)),
    };
}

/// Register 3 becomes 1 / (1 + e^-a) for a in register 1. Register 2 is lost, register 0 stays.
fn sigmoid(w: *Words) void {
    // An input outside -32 to 32 has a result of 0 or 1.
    w.set(2, -32);
    w.put(encode.Sfpswap{ .vc = 1, .vd = 2, .mod1 = 1 });
    w.nop();
    w.set(2, 32);
    w.put(encode.Sfpswap{ .vc = 2, .vd = 1, .mod1 = 1 });
    w.nop();
    w.mad(1, 4, zero, 1);
    w.mad(1, 5, 6, 2);
    w.mad(2, 1, 7, 2);
    w.mad(2, 1, one, 2);
    w.mad(2, 1, one, 2);
    for (0..6) |_| w.mad(2, 2, zero, 2);
    w.mad(2, one, one, 2);
    w.nop();
    w.put(encode.Sfparecip{ .vc = 2, .vd = 3 });
    // One Newton step for the reciprocal.
    w.put(encode.Sfpmad{ .va = 2, .vb = 3, .vc = one, .vd = 1, .mod1 = 1 });
    w.mad(3, 1, 3, 3);
}

/// Loads a into register 0 and its sigmoid into register 3. The end is `silu_word` or `gain_word`,
/// then `end_words`.
pub fn activate() Words {
    var w: Words = .{};
    w.load(0, .fp32, 0);
    w.mov(0, 1);
    sigmoid(&w);
    return w;
}

/// a * sigmoid(a).
pub const silu_word: u32 = @bitCast(encode.Sfpmad{ .va = 3, .vb = 0, .vc = zero, .vd = 3 });
/// 2 * sigmoid(a).
pub const gain_word: u32 = @bitCast(encode.Sfpmad{ .va = 3, .vb = one, .vc = 3, .vd = 3 });

/// Rounds register 3 and stores it where `activate` had its input.
pub const end_words: [2]u32 = .{
    @bitCast(roundWord(3)),
    @bitCast(encode.Sfpstore{ .vd = 3, .mod0 = @backingInt(Format.fp32), .addr_mod = 7 }),
};

/// Rounds the four places of a group to BF16.
pub fn roundGroup() Words {
    var w: Words = .{};
    for (0..places) |p| {
        w.load(0, .fp32, placeRow(@intCast(p)));
        w.round(0);
        w.store(0, placeRow(@intCast(p)));
    }
    return w;
}

/// Sets register 0, the sum of the streams, to zero.
pub const start_mean: u32 = @bitCast(encode.Sfpmov{ .vc = zero, .vd = 0 });

/// Adds sigmoid(u) * n to register 0, for u at the row of the offset and n in the BF16 tile of the
/// same stream.
pub fn gate() Words {
    var w: Words = .{};
    w.load(1, .fp32, 0);
    sigmoid(&w);
    w.load(2, .bf16, narrow_row);
    w.mad(3, 2, 0, 0);
    return w;
}

/// The mean of the four streams, rounded and stored at the row of the offset.
pub const end_mean: [4]u32 = .{
    @bitCast(constant(1, 0.25)),
    @bitCast(encode.Sfpmad{ .va = 0, .vb = 1, .vc = zero, .vd = 0 }),
    @bitCast(roundWord(0)),
    @bitCast(encode.Sfpstore{ .vd = 0, .mod0 = @backingInt(Format.fp32), .addr_mod = 7 }),
};

/// Adds gain * y to a group of tile `s`, in FP32.
pub fn update(s: u32) Words {
    var w: Words = .{};
    w.load(1, .bf16, gain_row + placeRow(s));
    for (0..places) |p| {
        const place = placeRow(@intCast(p));
        w.load(0, .fp32, wide_rows * s + place);
        w.load(2, .bf16, output_row + place);
        w.mad(1, 2, 0, 0);
        w.store(0, wide_rows * s + place);
    }
    return w;
}
