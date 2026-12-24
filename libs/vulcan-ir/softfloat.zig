//! Integer-only IR routines for IEEE 754 binary32 arithmetic, for targets with no
//! floating-point unit. An f32 travels as its bit pattern in an `i32` and an f64 as its
//! bit pattern in an `i64`. Every routine rounds to nearest even. A NaN result is the
//! canonical quiet NaN, as on RISC-V hardware.
//!
//! The names follow libgcc with a `__vulcan_` prefix. A compare returns an `i32` status
//! that the caller tests against zero with the same relation, as libgcc does.

const std = @import("std");
const function = @import("function.zig");
const types = @import("types.zig");

const Function = function.Function;
const Block = function.Block;
const Value = function.Value;
const BinOp = function.BinOp;
const CmpOp = function.CmpOp;
const Type = types.Type;
const Error = std.mem.Allocator.Error;

const sign_bit: u64 = 0x8000_0000;
const abs_mask: u64 = 0x7FFF_FFFF;
const man_mask: u64 = 0x007F_FFFF;
const hidden_bit: u64 = 0x0080_0000;
const inf_bits: u64 = 0x7F80_0000;
const qnan_bits: u64 = 0x7FC0_0000;

pub const Routine = enum {
    /// `(a: i32, b: i32) i32`
    addsf3,
    /// `(a: i32, b: i32) i32`
    subsf3,
    /// `(a: i32, b: i32) i32`
    mulsf3,
    /// `(a: i32, b: i32) i32`
    divsf3,
    /// `(a: i32, b: i32) i32`, zero when equal, 1 when unordered.
    eqsf2,
    /// `(a: i32, b: i32) i32`, nonzero when not equal or unordered.
    nesf2,
    /// `(a: i32, b: i32) i32`, below zero when less, 1 when unordered.
    ltsf2,
    /// `(a: i32, b: i32) i32`, zero or below when less or equal, 1 when unordered.
    lesf2,
    /// `(a: i32, b: i32) i32`, above zero when greater, -1 when unordered.
    gtsf2,
    /// `(a: i32, b: i32) i32`, zero or above when greater or equal, -1 when unordered.
    gesf2,
    /// `(x: i32) i32`
    floatsisf,
    /// `(x: u32) i32`
    floatunsisf,
    /// `(x: i64) i32`
    floatdisf,
    /// `(x: u64) i32`
    floatundisf,
    /// `(a: i32) i32`, truncates. Out of range saturates and NaN gives the maximum.
    fixsfsi,
    /// `(a: i32) u32`, truncates. Out of range saturates and NaN gives the maximum.
    fixunssfsi,
    /// `(a: i32) i64`, truncates. Out of range saturates and NaN gives the maximum.
    fixsfdi,
    /// `(a: i32) u64`, truncates. Out of range saturates and NaN gives the maximum.
    fixunssfdi,
    /// `(a: i32) i64`, f32 bits to f64 bits.
    extendsfdf2,
    /// `(a: i64) i32`, f64 bits to f32 bits.
    truncdfsf2,
    /// `(a: i32) i32`
    sqrtsf2,

    /// The symbol name. The slice has static lifetime.
    pub fn symbol(self: Routine) []const u8 {
        return switch (self) {
            inline else => |r| "__vulcan_" ++ @tagName(r),
        };
    }

    pub fn fromSymbol(name: []const u8) ?Routine {
        for (std.enums.values(Routine)) |r| {
            if (std.mem.eql(u8, r.symbol(), name)) return r;
        }
        return null;
    }

    /// The routines this routine calls directly.
    pub fn callees(self: Routine) []const Routine {
        return switch (self) {
            .subsf3 => &.{.addsf3},
            .floatsisf => &.{.floatdisf},
            .floatunsisf, .floatdisf => &.{.floatundisf},
            .fixsfsi => &.{.fixsfdi},
            .fixunssfsi => &.{.fixunssfdi},
            .addsf3,
            .mulsf3,
            .divsf3,
            .eqsf2,
            .nesf2,
            .ltsf2,
            .lesf2,
            .gtsf2,
            .gesf2,
            .floatundisf,
            .fixsfdi,
            .fixunssfdi,
            .extendsfdf2,
            .truncdfsf2,
            .sqrtsf2,
            => &.{},
        };
    }
};

pub const Set = std.EnumSet(Routine);

/// `roots` plus every routine they reach through calls. A module that holds
/// all of them links with no undefined `__vulcan_` symbol.
pub fn closure(roots: Set) Set {
    var set = roots;
    for (0..std.enums.values(Routine).len) |_| {
        const before = set;
        var it = before.iterator();
        while (it.next()) |r| {
            for (r.callees()) |c| set.insert(c);
        }
        if (set.eql(before)) break;
    }
    return set;
}

/// Build the IR function for `routine`. The caller owns the result and must `deinit` it.
pub fn build(allocator: std.mem.Allocator, routine: Routine) Error!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    var g = try Gen.init(&func);
    switch (routine) {
        .addsf3 => try genAdd(&g),
        .subsf3 => try genSub(&g),
        .mulsf3 => try genMul(&g),
        .divsf3 => try genDiv(&g),
        .eqsf2, .nesf2, .ltsf2, .lesf2 => try genCompare(&g, 1),
        .gtsf2, .gesf2 => try genCompare(&g, -1),
        .floatsisf => try genFloatSi(&g),
        .floatunsisf => try genFloatUnSi(&g),
        .floatdisf => try genFloatDi(&g),
        .floatundisf => try genFloatUnDi(&g),
        .fixsfsi => try genFixSi(&g),
        .fixunssfsi => try genFixUnSi(&g),
        .fixsfdi => try genFixDi(&g),
        .fixunssfdi => try genFixUnDi(&g),
        .extendsfdf2 => try genExtend(&g),
        .truncdfsf2 => try genTrunc(&g),
        .sqrtsf2 => try genSqrt(&g),
    }
    return func;
}

/// Emits into one function and tracks the current block. Most work happens in `u64`,
/// exponents in `i64`. Conditions combine as 0 or 1 integers, not as `bool` logic.
const Gen = struct {
    func: *Function,
    block: Block,
    ret_t: Type = undefined,
    u64_t: Type,
    i64_t: Type,
    u32_t: Type,
    i32_t: Type,
    bool_t: Type,

    fn init(func: *Function) Error!Gen {
        return .{
            .func = func,
            .block = try func.appendBlock(),
            .u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } }),
            .i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
            .u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } }),
            .i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
            .bool_t = try func.types.intern(.bool),
        };
    }

    fn param(g: *Gen, ty: Type) Error!Value {
        return g.func.appendBlockParam(g.block, ty);
    }

    fn constant(g: *Gen, ty: Type, v: i64) Error!Value {
        return g.func.appendInst(g.block, ty, .{ .iconst = v });
    }

    fn k(g: *Gen, v: u64) Error!Value {
        return g.constant(g.u64_t, @bitCast(v));
    }

    fn ks(g: *Gen, v: i64) Error!Value {
        return g.constant(g.i64_t, v);
    }

    fn op(g: *Gen, o: BinOp, a: Value, b: Value) Error!Value {
        return g.func.appendInst(g.block, g.func.valueType(a), .{ .arith = .{ .op = o, .lhs = a, .rhs = b } });
    }

    /// `a <o> imm`, with `imm` in the type of `a`.
    fn opk(g: *Gen, o: BinOp, a: Value, imm: u64) Error!Value {
        return g.op(o, a, try g.constant(g.func.valueType(a), @bitCast(imm)));
    }

    fn cmp(g: *Gen, o: CmpOp, a: Value, b: Value) Error!Value {
        return g.func.appendInst(g.block, g.bool_t, .{ .icmp = .{ .op = o, .lhs = a, .rhs = b } });
    }

    fn cmpk(g: *Gen, o: CmpOp, a: Value, imm: u64) Error!Value {
        return g.cmp(o, a, try g.constant(g.func.valueType(a), @bitCast(imm)));
    }

    fn sel(g: *Gen, cond: Value, a: Value, b: Value) Error!Value {
        return g.func.appendInst(g.block, g.func.valueType(a), .{ .select = .{ .cond = cond, .then = a, .@"else" = b } });
    }

    fn cvt(g: *Gen, ty: Type, v: Value) Error!Value {
        return g.func.appendInst(g.block, ty, .{ .convert = .{ .value = v } });
    }

    fn call(g: *Gen, ty: Type, routine: Routine, args: []const Value) Error!Value {
        return g.func.appendCall(g.block, ty, routine.symbol(), args);
    }

    /// 1 when `cond` holds, else 0, as a `u64`.
    fn flag(g: *Gen, cond: Value) Error!Value {
        return g.sel(cond, try g.k(1), try g.k(0));
    }

    fn both(g: *Gen, a: Value, b: Value) Error!Value {
        return g.cmpk(.ne, try g.op(.bit_and, try g.flag(a), try g.flag(b)), 0);
    }

    fn either(g: *Gen, a: Value, b: Value) Error!Value {
        return g.cmpk(.ne, try g.op(.bit_or, try g.flag(a), try g.flag(b)), 0);
    }

    fn asRet(g: *Gen, v: Value) Error!Value {
        if (g.func.valueType(v) == g.ret_t) return v;
        return g.cvt(g.ret_t, v);
    }

    fn ret(g: *Gen, v: Value) Error!void {
        const r = try g.asRet(v);
        g.func.setTerminator(g.block, .{ .ret = function.Ret.one(r) });
    }

    /// Return `v` when `cond` holds, else continue in a new block.
    fn retIf(g: *Gen, cond: Value, v: Value) Error!void {
        const r = try g.asRet(v);
        const done = try g.func.appendBlock();
        const rest = try g.func.appendBlock();
        try g.func.appendIf(g.block, cond, .{ .target = done }, .{ .target = rest });
        g.func.setTerminator(done, .{ .ret = function.Ret.one(r) });
        g.block = rest;
    }

    /// The low 32 bits of `v`, zero extended to `u64`. A caller may leave the
    /// upper register bits of a 32-bit argument undefined, so mask them.
    fn bits32(g: *Gen, v: Value) Error!Value {
        return g.opk(.bit_and, try g.cvt(g.u64_t, v), 0xFFFF_FFFF);
    }

    /// `x >> sh` with every lost bit ORed into bit 0. `sh` must be at most 63.
    fn jam(g: *Gen, x: Value, sh: Value) Error!Value {
        const kept = try g.op(.shr, x, sh);
        const mask = try g.opk(.sub, try g.op(.shl, try g.k(1), sh), 1);
        const lost = try g.op(.bit_and, x, mask);
        return g.op(.bit_or, kept, try g.flag(try g.cmpk(.ne, lost, 0)));
    }

    fn min63(g: *Gen, sh: Value) Error!Value {
        return g.sel(try g.cmpk(.gt, sh, 63), try g.k(63), sh);
    }

    fn isNan(g: *Gen, x: Value) Error!Value {
        return g.cmpk(.gt, try g.opk(.bit_and, x, abs_mask), inf_bits);
    }
};

/// A finite nonzero f32 as `man * 2^(exp - 150)`. A normal has the hidden bit set,
/// a subnormal has `exp == 1`.
const Unpacked = struct { sign: Value, exp: Value, man: Value };

fn unpack(g: *Gen, x: Value) Error!Unpacked {
    const ef = try g.opk(.bit_and, try g.opk(.shr, x, 23), 0xFF);
    const mf = try g.opk(.bit_and, x, man_mask);
    const sub = try g.cmpk(.eq, ef, 0);
    return .{
        .sign = try g.opk(.bit_and, x, sign_bit),
        .exp = try g.cvt(g.i64_t, try g.sel(sub, try g.k(1), ef)),
        .man = try g.sel(sub, mf, try g.opk(.bit_or, mf, hidden_bit)),
    };
}

/// Shift a subnormal mantissa up until the hidden bit is set. `u.man` must be nonzero.
fn normalize(g: *Gen, u: *Unpacked) Error!void {
    inline for (.{ 16, 8, 4, 2, 1 }) |step| {
        const short = try g.cmpk(.lt, u.man, @as(u64, 1) << (24 - step));
        u.man = try g.sel(short, try g.opk(.shl, u.man, step), u.man);
        u.exp = try g.sel(short, try g.opk(.sub, u.exp, step), u.exp);
    }
}

/// Round and encode `sign | sig * 2^(exp - 153)`. `sig` holds 3 bits below the
/// result's last bit, with bit 0 sticky. Either `sig` is in [2^26, 2^27) or
/// `exp == 1`. Underflow and overflow follow round to nearest even.
fn roundPack(g: *Gen, sign: Value, exp: Value, sig: Value) Error!Value {
    const tiny = try g.cmpk(.lt, exp, 1);
    const sh_wide = try g.op(.sub, try g.ks(1), exp);
    const sh_signed = try g.sel(tiny, try g.sel(try g.cmpk(.gt, sh_wide, 63), try g.ks(63), sh_wide), try g.ks(0));
    const sig_tiny = try g.jam(sig, try g.cvt(g.u64_t, sh_signed));
    const exp_tiny = try g.sel(tiny, try g.ks(1), exp);

    const lsb = try g.opk(.bit_and, try g.opk(.shr, sig_tiny, 3), 1);
    const rounded = try g.opk(.shr, try g.op(.add, try g.opk(.add, sig_tiny, 3), lsb), 3);
    // A carry out of the mantissa moves into the exponent field by itself.
    const field = try g.opk(.shl, try g.cvt(g.u64_t, try g.opk(.sub, exp_tiny, 1)), 23);
    const bits = try g.op(.add, field, rounded);
    const over = try g.cmpk(.ge, bits, inf_bits);
    return g.op(.bit_or, try g.sel(over, try g.k(inf_bits), bits), sign);
}

fn genAdd(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const a = try g.bits32(try g.param(g.i32_t));
    const b = try g.bits32(try g.param(g.i32_t));
    const aa = try g.opk(.bit_and, a, abs_mask);
    const ab = try g.opk(.bit_and, b, abs_mask);
    const a_inf = try g.cmpk(.eq, aa, inf_bits);
    const b_inf = try g.cmpk(.eq, ab, inf_bits);
    const signs_differ = try g.cmpk(.ge, try g.op(.bit_xor, a, b), sign_bit);

    try g.retIf(try g.either(try g.isNan(a), try g.isNan(b)), try g.k(qnan_bits));
    try g.retIf(try g.both(try g.both(a_inf, b_inf), signs_differ), try g.k(qnan_bits));
    try g.retIf(a_inf, a);
    try g.retIf(b_inf, b);
    try g.retIf(try g.cmpk(.eq, try g.op(.bit_or, aa, ab), 0), try g.op(.bit_and, a, b));
    try g.retIf(try g.cmpk(.eq, aa, 0), b);
    try g.retIf(try g.cmpk(.eq, ab, 0), a);

    const swap = try g.cmp(.lt, aa, ab);
    const ux = try unpack(g, try g.sel(swap, b, a));
    const uy = try unpack(g, try g.sel(swap, a, b));
    const mx = try g.opk(.shl, ux.man, 3);
    const gap = try g.min63(try g.cvt(g.u64_t, try g.op(.sub, ux.exp, uy.exp)));
    const my = try g.jam(try g.opk(.shl, uy.man, 3), gap);

    const sum = try g.op(.add, mx, my);
    const carry = try g.cmpk(.ge, sum, 1 << 27);
    const sum_sig = try g.sel(carry, try g.op(.bit_or, try g.opk(.shr, sum, 1), try g.opk(.bit_and, sum, 1)), sum);
    const sum_exp = try g.sel(carry, try g.opk(.add, ux.exp, 1), ux.exp);

    // |x| >= |y|, so the difference is never negative.
    var diff = try g.op(.sub, mx, my);
    try g.retIf(try g.both(signs_differ, try g.cmpk(.eq, diff, 0)), try g.k(0));
    var diff_exp = ux.exp;
    inline for (.{ 16, 8, 4, 2, 1 }) |step| {
        const short = try g.cmpk(.lt, diff, @as(u64, 1) << (27 - step));
        const room = try g.cmpk(.gt, diff_exp, step);
        const take = try g.both(short, room);
        diff = try g.sel(take, try g.opk(.shl, diff, step), diff);
        diff_exp = try g.sel(take, try g.opk(.sub, diff_exp, step), diff_exp);
    }

    const sig = try g.sel(signs_differ, diff, sum_sig);
    const exp = try g.sel(signs_differ, diff_exp, sum_exp);
    try g.ret(try roundPack(g, ux.sign, exp, sig));
}

fn genSub(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const a = try g.param(g.i32_t);
    const b = try g.bits32(try g.param(g.i32_t));
    const neg_b = try g.cvt(g.i32_t, try g.opk(.bit_xor, b, sign_bit));
    try g.ret(try g.call(g.i32_t, .addsf3, &.{ a, neg_b }));
}

fn genMul(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const a = try g.bits32(try g.param(g.i32_t));
    const b = try g.bits32(try g.param(g.i32_t));
    const aa = try g.opk(.bit_and, a, abs_mask);
    const ab = try g.opk(.bit_and, b, abs_mask);
    const a_inf = try g.cmpk(.eq, aa, inf_bits);
    const b_inf = try g.cmpk(.eq, ab, inf_bits);
    const a_zero = try g.cmpk(.eq, aa, 0);
    const b_zero = try g.cmpk(.eq, ab, 0);
    const sign = try g.opk(.bit_and, try g.op(.bit_xor, a, b), sign_bit);

    try g.retIf(try g.either(try g.isNan(a), try g.isNan(b)), try g.k(qnan_bits));
    try g.retIf(try g.either(try g.both(a_inf, b_zero), try g.both(b_inf, a_zero)), try g.k(qnan_bits));
    try g.retIf(try g.either(a_inf, b_inf), try g.opk(.bit_or, sign, inf_bits));
    try g.retIf(try g.either(a_zero, b_zero), sign);

    var ua = try unpack(g, a);
    var ub = try unpack(g, b);
    try normalize(g, &ua);
    try normalize(g, &ub);
    // Both mantissas are in [2^23, 2^24), so the product is in [2^46, 2^48).
    const product = try g.op(.mul, ua.man, ub.man);
    const high = try g.cmpk(.ge, product, 1 << 47);
    const sig = try g.jam(product, try g.sel(high, try g.k(21), try g.k(20)));
    const exp_base = try g.opk(.sub, try g.op(.add, ua.exp, ub.exp), 127);
    const exp = try g.sel(high, try g.opk(.add, exp_base, 1), exp_base);
    try g.ret(try roundPack(g, sign, exp, sig));
}

fn genDiv(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const a = try g.bits32(try g.param(g.i32_t));
    const b = try g.bits32(try g.param(g.i32_t));
    const aa = try g.opk(.bit_and, a, abs_mask);
    const ab = try g.opk(.bit_and, b, abs_mask);
    const a_inf = try g.cmpk(.eq, aa, inf_bits);
    const b_inf = try g.cmpk(.eq, ab, inf_bits);
    const a_zero = try g.cmpk(.eq, aa, 0);
    const b_zero = try g.cmpk(.eq, ab, 0);
    const sign = try g.opk(.bit_and, try g.op(.bit_xor, a, b), sign_bit);
    const sign_inf = try g.opk(.bit_or, sign, inf_bits);

    try g.retIf(try g.either(try g.isNan(a), try g.isNan(b)), try g.k(qnan_bits));
    try g.retIf(try g.either(try g.both(a_inf, b_inf), try g.both(a_zero, b_zero)), try g.k(qnan_bits));
    try g.retIf(try g.either(a_inf, b_zero), sign_inf);
    try g.retIf(try g.either(b_inf, a_zero), sign);

    var ua = try unpack(g, a);
    var ub = try unpack(g, b);
    try normalize(g, &ua);
    try normalize(g, &ub);
    // Scale the dividend so the quotient lands in [2^26, 2^27).
    const small = try g.cmp(.lt, ua.man, ub.man);
    const dividend = try g.opk(.shl, try g.sel(small, try g.opk(.shl, ua.man, 1), ua.man), 26);
    const exp_base = try g.opk(.add, try g.op(.sub, ua.exp, ub.exp), 127);
    const exp = try g.sel(small, try g.opk(.sub, exp_base, 1), exp_base);
    const quotient = try g.op(.div, dividend, ub.man);
    const remainder = try g.op(.sub, dividend, try g.op(.mul, quotient, ub.man));
    const sig = try g.op(.bit_or, quotient, try g.flag(try g.cmpk(.ne, remainder, 0)));
    try g.ret(try roundPack(g, sign, exp, sig));
}

/// Return -1, 0 or 1 for less, equal or greater, and `unordered` when either side is NaN.
fn genCompare(g: *Gen, unordered: i64) Error!void {
    g.ret_t = g.i32_t;
    const a = try g.bits32(try g.param(g.i32_t));
    const b = try g.bits32(try g.param(g.i32_t));
    try g.retIf(try g.either(try g.isNan(a), try g.isNan(b)), try g.ks(unordered));
    // Sign and magnitude to two's complement. Both zeros map to 0.
    const ka = try orderKey(g, a);
    const kb = try orderKey(g, b);
    const greater = try g.sel(try g.cmp(.gt, ka, kb), try g.ks(1), try g.ks(0));
    try g.ret(try g.sel(try g.cmp(.lt, ka, kb), try g.ks(-1), greater));
}

fn orderKey(g: *Gen, x: Value) Error!Value {
    const mag = try g.cvt(g.i64_t, try g.opk(.bit_and, x, abs_mask));
    const neg = try g.cmpk(.ge, x, sign_bit);
    return g.sel(neg, try g.op(.sub, try g.ks(0), mag), mag);
}

fn genFloatUnDi(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    var x = try g.param(g.u64_t);
    try g.retIf(try g.cmpk(.eq, x, 0), try g.k(0));
    var shift = try g.k(0);
    inline for (.{ 32, 16, 8, 4, 2, 1 }) |step| {
        const short = try g.cmpk(.lt, x, @as(u64, 1) << (64 - step));
        x = try g.sel(short, try g.opk(.shl, x, step), x);
        shift = try g.sel(short, try g.opk(.add, shift, step), shift);
    }
    // The top bit is now bit 63. Keep 27 bits and 2^63 scales to exponent 190.
    const sig = try g.jam(x, try g.k(37));
    const exp = try g.op(.sub, try g.ks(190), try g.cvt(g.i64_t, shift));
    try g.ret(try roundPack(g, try g.k(0), exp, sig));
}

fn genFloatDi(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const x = try g.param(g.i64_t);
    const neg = try g.cmpk(.lt, x, 0);
    const u = try g.cvt(g.u64_t, x);
    // Round to nearest even is symmetric, so round the magnitude and add the sign.
    const mag = try g.sel(neg, try g.op(.sub, try g.k(0), u), u);
    const bits = try g.bits32(try g.call(g.i32_t, .floatundisf, &.{mag}));
    try g.ret(try g.op(.bit_or, bits, try g.sel(neg, try g.k(sign_bit), try g.k(0))));
}

fn genFloatSi(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const x = try g.cvt(g.i64_t, try g.param(g.i32_t));
    // Sign extend from bit 31 whatever the upper register bits hold.
    const wide = try g.opk(.shr, try g.opk(.shl, x, 32), 32);
    try g.ret(try g.call(g.i32_t, .floatdisf, &.{wide}));
}

fn genFloatUnSi(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const x = try g.bits32(try g.param(g.u32_t));
    try g.ret(try g.call(g.i32_t, .floatundisf, &.{x}));
}

/// The integer part of a finite f32 with biased exponent in [127, 127 + 63].
fn truncMagnitude(g: *Gen, x: Value, ef: Value) Error!Value {
    const man = try g.opk(.bit_or, try g.opk(.bit_and, x, man_mask), hidden_bit);
    const e = try g.opk(.sub, ef, 127);
    const big = try g.cmpk(.ge, e, 23);
    const left = try g.sel(big, try g.opk(.sub, e, 23), try g.k(0));
    const right = try g.sel(big, try g.k(0), try g.op(.sub, try g.k(23), e));
    return g.op(.shr, try g.op(.shl, man, left), right);
}

fn genFixDi(g: *Gen) Error!void {
    g.ret_t = g.i64_t;
    const x = try g.bits32(try g.param(g.i32_t));
    const max = try g.ks(std.math.maxInt(i64));
    try g.retIf(try g.isNan(x), max);
    const ef = try g.opk(.bit_and, try g.opk(.shr, x, 23), 0xFF);
    try g.retIf(try g.cmpk(.lt, ef, 127), try g.ks(0));
    const neg = try g.cmpk(.ge, x, sign_bit);
    try g.retIf(try g.cmpk(.ge, ef, 127 + 63), try g.sel(neg, try g.ks(std.math.minInt(i64)), max));
    const mag = try truncMagnitude(g, x, ef);
    try g.ret(try g.sel(neg, try g.op(.sub, try g.k(0), mag), mag));
}

fn genFixUnDi(g: *Gen) Error!void {
    g.ret_t = g.u64_t;
    const x = try g.bits32(try g.param(g.i32_t));
    const max = try g.k(std.math.maxInt(u64));
    try g.retIf(try g.isNan(x), max);
    try g.retIf(try g.cmpk(.ge, x, sign_bit), try g.k(0));
    const ef = try g.opk(.shr, x, 23);
    try g.retIf(try g.cmpk(.lt, ef, 127), try g.k(0));
    try g.retIf(try g.cmpk(.ge, ef, 127 + 64), max);
    try g.ret(try truncMagnitude(g, x, ef));
}

fn genFixSi(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const wide = try g.call(g.i64_t, .fixsfdi, &.{try g.param(g.i32_t)});
    const max = try g.ks(std.math.maxInt(i32));
    const min = try g.ks(std.math.minInt(i32));
    const upper = try g.sel(try g.cmp(.gt, wide, max), max, wide);
    try g.ret(try g.sel(try g.cmp(.lt, upper, min), min, upper));
}

fn genFixUnSi(g: *Gen) Error!void {
    g.ret_t = g.u32_t;
    const wide = try g.call(g.u64_t, .fixunssfdi, &.{try g.param(g.i32_t)});
    const max = try g.k(std.math.maxInt(u32));
    try g.ret(try g.sel(try g.cmp(.gt, wide, max), max, wide));
}

fn genExtend(g: *Gen) Error!void {
    g.ret_t = g.i64_t;
    const x = try g.bits32(try g.param(g.i32_t));
    const ax = try g.opk(.bit_and, x, abs_mask);
    const sign = try g.opk(.shl, try g.opk(.bit_and, x, sign_bit), 32);
    try g.retIf(try g.cmpk(.gt, ax, inf_bits), try g.k(0x7FF8_0000_0000_0000));
    try g.retIf(try g.cmpk(.eq, ax, inf_bits), try g.opk(.bit_or, sign, 0x7FF0_0000_0000_0000));
    try g.retIf(try g.cmpk(.eq, ax, 0), sign);
    var u = try unpack(g, x);
    try normalize(g, &u);
    const field = try g.opk(.shl, try g.cvt(g.u64_t, try g.opk(.add, u.exp, 1023 - 127)), 52);
    const frac = try g.opk(.shl, try g.opk(.bit_and, u.man, man_mask), 29);
    try g.ret(try g.op(.bit_or, try g.op(.bit_or, sign, field), frac));
}

fn genTrunc(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const x = try g.cvt(g.u64_t, try g.param(g.i64_t));
    const ax = try g.opk(.bit_and, x, 0x7FFF_FFFF_FFFF_FFFF);
    const sign = try g.opk(.bit_and, try g.opk(.shr, x, 32), sign_bit);
    try g.retIf(try g.cmpk(.gt, ax, 0x7FF0_0000_0000_0000), try g.k(qnan_bits));
    try g.retIf(try g.cmpk(.eq, ax, 0x7FF0_0000_0000_0000), try g.opk(.bit_or, sign, inf_bits));
    const ef = try g.opk(.shr, ax, 52);
    // An f64 subnormal is far below half the smallest f32 subnormal.
    try g.retIf(try g.cmpk(.eq, ef, 0), sign);
    const man = try g.opk(.bit_or, try g.opk(.bit_and, x, 0x000F_FFFF_FFFF_FFFF), 1 << 52);
    const sig = try g.jam(man, try g.k(26));
    const exp = try g.opk(.sub, try g.cvt(g.i64_t, ef), 1023 - 127);
    try g.ret(try roundPack(g, sign, exp, sig));
}

fn genSqrt(g: *Gen) Error!void {
    g.ret_t = g.i32_t;
    const x = try g.bits32(try g.param(g.i32_t));
    const ax = try g.opk(.bit_and, x, abs_mask);
    try g.retIf(try g.cmpk(.gt, ax, inf_bits), try g.k(qnan_bits));
    try g.retIf(try g.cmpk(.eq, ax, 0), x);
    try g.retIf(try g.cmpk(.ge, x, sign_bit), try g.k(qnan_bits));
    try g.retIf(try g.cmpk(.eq, x, inf_bits), x);

    var u = try unpack(g, x);
    try normalize(g, &u);
    // With E the unbiased exponent, the radicand is the mantissa times 2^52, or
    // times 2^53 when E is odd. Its root is in [2^26, 2^27).
    const e = try g.opk(.sub, u.exp, 127);
    const odd = try g.cmpk(.ne, try g.opk(.bit_and, e, 1), 0);
    const radicand = try g.sel(odd, try g.opk(.shl, u.man, 30), try g.opk(.shl, u.man, 29));
    const exp = try g.opk(.add, try g.opk(.shr, e, 1), 127);

    const head = try g.func.appendBlock();
    const body = try g.func.appendBlock();
    const exit = try g.func.appendBlock();
    // The radicand is below 2^54, so the root needs 28 steps from bit 2^54.
    try g.func.setJump(g.block, head, &.{ radicand, try g.k(0), try g.k(1 << 54) });

    g.block = head;
    const rest = try g.param(g.u64_t);
    const root = try g.param(g.u64_t);
    const bit = try g.param(g.u64_t);
    try g.func.appendIf(head, try g.cmpk(.ne, bit, 0), .{ .target = body }, .{ .target = exit });

    g.block = body;
    const trial = try g.op(.add, root, bit);
    const fits = try g.cmp(.ge, rest, trial);
    const half = try g.opk(.shr, root, 1);
    const next_rest = try g.sel(fits, try g.op(.sub, rest, trial), rest);
    const next_root = try g.sel(fits, try g.op(.add, half, bit), half);
    try g.func.setJump(body, head, &.{ next_rest, next_root, try g.opk(.shr, bit, 2) });

    g.block = exit;
    const sig = try g.op(.bit_or, root, try g.flag(try g.cmpk(.ne, rest, 0)));
    try g.ret(try roundPack(g, try g.k(0), exp, sig));
}

const testing = std.testing;
const verify = @import("verify.zig");

test "every routine builds integer-only IR that verifies clean" {
    for (std.enums.values(Routine)) |r| {
        var func = try build(testing.allocator, r);
        defer func.deinit();
        var diags = try verify.verify(testing.allocator, &func, .low);
        defer diags.deinit();
        try testing.expect(diags.ok());
        for (0..func.valueCount()) |i| {
            const kind = func.types.type_kind(func.valueType(@fromBackingInt(@intCast(i))));
            try testing.expect(kind == .int or kind == .bool);
        }
    }
}

test "every call in a routine names one of its listed callees" {
    for (std.enums.values(Routine)) |r| {
        var func = try build(testing.allocator, r);
        defer func.deinit();
        try testing.expectEqual(r.callees().len, func.symbolCount());
        for (0..func.symbolCount()) |i| {
            const callee = Routine.fromSymbol(func.symbolName(@intCast(i))).?;
            try testing.expect(std.mem.indexOfScalar(Routine, r.callees(), callee) != null);
        }
    }
}

test "symbol names carry the prefix and map back to their routine" {
    try testing.expectEqualStrings("__vulcan_addsf3", Routine.addsf3.symbol());
    try testing.expectEqualStrings("__vulcan_truncdfsf2", Routine.truncdfsf2.symbol());
    for (std.enums.values(Routine)) |r| try testing.expectEqual(r, Routine.fromSymbol(r.symbol()).?);
    try testing.expectEqual(@as(?Routine, null), Routine.fromSymbol("__addsf3"));
}

test "closure follows calls through every level" {
    const set = closure(Set.initOne(.floatsisf));
    try testing.expectEqual(@as(usize, 3), set.count());
    try testing.expect(set.contains(.floatdisf) and set.contains(.floatundisf));
    try testing.expectEqual(@as(usize, 1), closure(Set.initOne(.mulsf3)).count());
    try testing.expect(closure(Set.initOne(.subsf3)).contains(.addsf3));
}
