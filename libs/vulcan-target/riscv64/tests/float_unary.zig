//! Hard-float f32 and f64 math, conversions and selects, executed on qemu-riscv64 and compared
//! with Zig's own results over edge values. A NaN result is checked for NaN-ness only.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Type = ir.types.Type;
const UnaryOp = ir.function.UnaryOp;
const testing = std.testing;

fn Bits(comptime T: type) type {
    return @Int(.unsigned, @bitSizeOf(T));
}

fn edgeValues(comptime T: type) []const T {
    const mantissa_bits = std.math.floatMantissaBits(T);
    const integral: T = comptime std.math.pow(T, 2.0, mantissa_bits);
    const values = comptime [_]T{
        0.0,                      -0.0,
        std.math.floatTrueMin(T), -std.math.floatTrueMin(T),
        std.math.floatMin(T),     0.25,
        0.5,                      -0.5,
        0.75,                     1.5,
        -1.5,                     2.5,
        -2.5,                     3.5,
        -7.25,                    1e30,
        -1e30,                    std.math.floatMax(T),
        integral - 0.5,           -(integral - 0.5),
        integral,                 -integral,
        integral + 1.0,           std.math.inf(T),
        -std.math.inf(T),         std.math.nan(T),
    };
    return &values;
}

fn roundEven(comptime T: type, x: T) T {
    if (@abs(x - @trunc(x)) == 0.5) return 2.0 * @round(x / 2.0);
    return @round(x);
}

fn reference(comptime T: type, op: UnaryOp, x: T) T {
    return switch (op) {
        .sqrt => @sqrt(x),
        .floor => @floor(x),
        .ceil => @ceil(x),
        .trunc => @trunc(x),
        .nearest => roundEven(T, x),
        .reinterpret => unreachable,
    };
}

fn expectFloat(comptime T: type, expected: T, got_bits: u64, input: T) !void {
    const got: T = @bitCast(@as(Bits(T), @truncate(got_bits)));
    if (std.math.isNan(expected)) {
        if (std.math.isNan(got)) return;
    } else if (@as(Bits(T), @bitCast(expected)) == @as(Bits(T), @bitCast(got))) return;
    std.debug.print("input {e}: expected {e}, got {e} (0x{x})\n", .{ input, expected, got, got_bits });
    return error.TestUnexpectedResult;
}

fn floatType(func: *Function, comptime T: type) !Type {
    return func.types.intern(.{ .float = if (T == f64) .f64 else .f32 });
}

/// `.alone` returns `op(x)` so the result can share the source register. `.keep` returns
/// `op(x) - x`, which keeps `x` live past the op.
const Shape = enum { alone, keep };

fn checkUnary(comptime T: type, op: UnaryOp, shape: Shape) !void {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const ty = try floatType(&func, T);
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, ty);
    const y = try func.appendInst(block, ty, .{ .unary = .{ .op = op, .value = x } });
    const r = switch (shape) {
        .alone => y,
        .keep => try func.appendInst(block, ty, .{ .arith = .{ .op = .sub, .lhs = y, .rhs = x } }),
    };
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(r) });

    var code = try harness.compileFunc(testing.allocator, &func);
    defer code.deinit(testing.allocator);
    for (edgeValues(T)) |v| {
        const bits: u64 = @as(Bits(T), @bitCast(v));
        const got = try harness.runCompiledFloat(testing.io, testing.allocator, code.items, T == f64, &.{bits}, harness.qemu_user);
        const want = reference(T, op, v);
        try expectFloat(T, switch (shape) {
            .alone => want,
            .keep => want - v,
        }, got, v);
    }
}

fn checkUnaryAll(op: UnaryOp) !void {
    inline for (.{ f32, f64 }) |T| {
        try checkUnary(T, op, .alone);
        try checkUnary(T, op, .keep);
    }
}

test "riscv64 hard float: sqrt matches Zig for f32 and f64 edge values" {
    try checkUnaryAll(.sqrt);
}

test "riscv64 hard float: floor matches Zig for f32 and f64 edge values" {
    try checkUnaryAll(.floor);
}

test "riscv64 hard float: ceil keeps the sign of a negative zero result" {
    try checkUnaryAll(.ceil);
}

test "riscv64 hard float: trunc matches Zig for f32 and f64 edge values" {
    try checkUnaryAll(.trunc);
}

test "riscv64 hard float: nearest rounds ties to even" {
    try checkUnaryAll(.nearest);
}

test "riscv64 hard float: rounding in place into the source register keeps the sign" {
    // The allocator does not reliably give the result the source register, so build the sequence
    // directly with `rd == rs`.
    const modes = .{ .{ UnaryOp.floor, encode.RoundingMode.rdn }, .{ UnaryOp.ceil, encode.RoundingMode.rup }, .{ UnaryOp.trunc, encode.RoundingMode.rtz }, .{ UnaryOp.nearest, encode.RoundingMode.rne } };
    inline for (.{ f32, f64 }) |T| {
        inline for (modes) |mode| {
            var code: std.ArrayList(u32) = .empty;
            defer code.deinit(testing.allocator);
            try isel.emitRoundToIntegral(testing.allocator, &code, .f10, .f10, .f31, .x6, T == f64, mode[1]);
            try code.append(testing.allocator, encode.jalr(.x0, .x1, 0));
            for (edgeValues(T)) |v| {
                const bits: u64 = @as(Bits(T), @bitCast(v));
                const got = try harness.runCompiledFloat(testing.io, testing.allocator, code.items, T == f64, &.{bits}, harness.qemu_user);
                try expectFloat(T, reference(T, mode[0], v), got, v);
            }
        }
    }
}

test "riscv64 hard float: f64 to f32 to f64 matches Zig's rounding" {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f32_t = try floatType(&func, f32);
    const f64_t = try floatType(&func, f64);
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, f64_t);
    const narrow = try func.appendInst(block, f32_t, .{ .convert = .{ .value = x } });
    const wide = try func.appendInst(block, f64_t, .{ .convert = .{ .value = narrow } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(wide) });

    var code = try harness.compileFunc(testing.allocator, &func);
    defer code.deinit(testing.allocator);
    const extra = [_]f64{ 1.0 + 0x1p-24, 1.0 + 0x1p-23 + 0x1p-24, 3.4028235677973366e38, 1e-45, 1e300 };
    inline for (.{ edgeValues(f64), &extra }) |values| {
        for (values) |v| {
            const got = try harness.runCompiledFloat(testing.io, testing.allocator, code.items, true, &.{@bitCast(v)}, harness.qemu_user);
            try expectFloat(f64, @as(f64, @as(f32, @floatCast(v))), got, v);
        }
    }
}

test "riscv64 hard float: f32 widens to f64 for f64 math and narrows back" {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f32_t = try floatType(&func, f32);
    const f64_t = try floatType(&func, f64);
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, f32_t);
    const wide = try func.appendInst(block, f64_t, .{ .convert = .{ .value = x } });
    const scale = try func.appendInst(block, f64_t, .{ .fconst = 0x1p-30 });
    const sum = try func.appendInst(block, f64_t, .{ .arith = .{ .op = .add, .lhs = wide, .rhs = scale } });
    const narrow = try func.appendInst(block, f32_t, .{ .convert = .{ .value = sum } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(narrow) });

    var code = try harness.compileFunc(testing.allocator, &func);
    defer code.deinit(testing.allocator);
    for (edgeValues(f32)) |v| {
        const bits: u64 = @as(u32, @bitCast(v));
        const got = try harness.runCompiledFloat(testing.io, testing.allocator, code.items, false, &.{bits}, harness.qemu_user);
        const want: f32 = @floatCast(@as(f64, v) + 0x1p-30);
        try expectFloat(f32, want, got, v);
    }
}

fn intType(func: *Function, comptime I: type) !Type {
    const info = @typeInfo(I).int;
    return func.types.intern(.{ .int = .{ .signedness = info.signedness, .bits = info.bits } });
}

/// `() Bits(F)`: convert the constant `value` of type `I` to `F` and return its bits.
fn checkIntToFloat(comptime I: type, comptime F: type, value: I) !void {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const int_t = try intType(&func, I);
    const float_t = try floatType(&func, F);
    const bits_t = try intType(&func, Bits(F));
    const block = try func.appendBlock();
    const c = try func.appendInst(block, int_t, .{ .iconst = @truncate(@as(i128, value)) });
    const f = try func.appendInst(block, float_t, .{ .convert = .{ .value = c } });
    const bits = try func.appendInst(block, bits_t, .{ .unary = .{ .op = .reinterpret, .value = f } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(bits) });

    const got = try harness.runFunc(testing.io, testing.allocator, &func, &.{}, harness.qemu_user);
    const want: F = @floatFromInt(value);
    try expectFloat(F, want, @bitCast(got), want);
}

fn intEdgeValues(comptime I: type) []const I {
    const values = comptime [_]I{
        0,                      1,
        std.math.maxInt(I),     std.math.minInt(I),
        std.math.maxInt(I) - 1, (1 << 24) + 1,
        (1 << 24) + 3,          std.math.maxInt(I) / 3,
    };
    return &values;
}

test "riscv64 hard float: every 32 and 64 bit integer converts to f32 and f64" {
    inline for (.{ i32, u32, i64, u64 }) |I| {
        inline for (.{ f32, f64 }) |F| {
            for (intEdgeValues(I)) |v| try checkIntToFloat(I, F, v);
            if (@typeInfo(I).int.signedness == .signed) {
                try checkIntToFloat(I, F, -1);
                try checkIntToFloat(I, F, -((1 << 24) + 1));
            }
        }
    }
}

/// RISC-V `fcvt` with round toward zero: NaN and a too-large value give the maximum, a
/// too-small value the minimum.
fn fcvtReference(comptime I: type, comptime F: type, x: F) I {
    if (std.math.isNan(x)) return std.math.maxInt(I);
    const t = @trunc(x);
    if (t >= @as(F, @floatFromInt(std.math.maxInt(I)))) return std.math.maxInt(I);
    if (t <= @as(F, @floatFromInt(std.math.minInt(I)))) return std.math.minInt(I);
    return @intFromFloat(t);
}

/// `() i64` or `() u64`: convert the constant `value` to `I`, then widen it to 64 bits.
fn checkFloatToInt(comptime F: type, comptime I: type, value: F) !void {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const float_t = try floatType(&func, F);
    const int_t = try intType(&func, I);
    const wide_t = try intType(&func, if (@typeInfo(I).int.signedness == .signed) i64 else u64);
    const block = try func.appendBlock();
    const c = try func.appendInst(block, float_t, .{ .fconst = value });
    const i = try func.appendInst(block, int_t, .{ .convert = .{ .value = c } });
    const wide = if (int_t == wide_t) i else try func.appendInst(block, wide_t, .{ .convert = .{ .value = i } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(wide) });

    const got = try harness.runFunc(testing.io, testing.allocator, &func, &.{}, harness.qemu_user);
    const want = fcvtReference(I, F, value);
    if (@as(i128, want) == @as(i128, if (@typeInfo(I).int.signedness == .signed) got else @as(u64, @bitCast(got)))) return;
    std.debug.print("{s} {e} -> {s}: expected {d}, got {d}\n", .{ @typeName(F), value, @typeName(I), want, got });
    return error.TestUnexpectedResult;
}

test "riscv64 hard float: f32 and f64 convert to every 32 and 64 bit integer with saturation" {
    inline for (.{ f32, f64 }) |F| {
        const values = [_]F{ 0.0, -0.0, 0.5, 1.5, -1.5, 2.5, -2.5, 123456.75, 3e9, -3e9, 2147483520.0, -2147483648.0, 4294967040.0, 9e18, 1.8e19, 1e30, -1e30, std.math.inf(F), -std.math.inf(F), std.math.nan(F) };
        inline for (.{ i32, u32, i64, u64 }) |I| {
            for (values) |v| try checkFloatToInt(F, I, v);
        }
    }
}

fn checkSelect(comptime T: type) !void {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const ty = try floatType(&func, T);
    const bool_t = try func.types.intern(.bool);
    const block = try func.appendBlock();
    const a = try func.appendBlockParam(block, ty);
    const b = try func.appendBlockParam(block, ty);
    const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
    const max = try func.appendInst(block, ty, .{ .select = .{ .cond = lt, .then = b, .@"else" = a } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(max) });

    var code = try harness.compileFunc(testing.allocator, &func);
    defer code.deinit(testing.allocator);
    const values = edgeValues(T);
    for (values, 0..) |x, i| {
        const y = values[(i * 7 + 3) % values.len];
        const args = [_]u64{ @as(Bits(T), @bitCast(x)), @as(Bits(T), @bitCast(y)) };
        const got = try harness.runCompiledFloat(testing.io, testing.allocator, code.items, T == f64, &args, harness.qemu_user);
        // A select moves bits unchanged, so even a NaN must come back exact.
        const want: Bits(T) = @bitCast(if (x < y) y else x);
        try testing.expectEqual(@as(u64, want), got);
    }
}

test "riscv64 hard float: f32 and f64 select moves the chosen bits" {
    try checkSelect(f32);
    try checkSelect(f64);
}

test "riscv64 hard float: an f64-typed integer constant keeps its bits" {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f64_t = try floatType(&func, f64);
    const block = try func.appendBlock();
    const pi_bits: u64 = @bitCast(@as(f64, std.math.pi));
    const c = try func.appendInst(block, f64_t, .{ .iconst = @bitCast(pi_bits) });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(c) });
    const got = try harness.runFuncFloat(testing.io, testing.allocator, &func, true, &.{}, harness.qemu_user);
    try testing.expectEqual(pi_bits, got);
}

test "riscv64 soft float: math the routines do not cover stays Unsupported" {
    inline for (.{ UnaryOp.floor, UnaryOp.ceil, UnaryOp.trunc, UnaryOp.nearest }) |op| {
        var func = Function.init(testing.allocator);
        defer func.deinit();
        const f32_t = try floatType(&func, f32);
        const block = try func.appendBlock();
        const x = try func.appendBlockParam(block, f32_t);
        const y = try func.appendInst(block, f32_t, .{ .unary = .{ .op = op, .value = x } });
        func.setTerminator(block, .{ .ret = ir.function.Ret.one(y) });
        try testing.expectError(error.Unsupported, harness.compileFuncWithCaps(testing.allocator, &func, .{ .floats = .soft }));
    }
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f64_t = try floatType(&func, f64);
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, f64_t);
    const y = try func.appendInst(block, f64_t, .{ .unary = .{ .op = .sqrt, .value = x } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(y) });
    try testing.expectError(error.Unsupported, harness.compileFuncWithCaps(testing.allocator, &func, .{ .floats = .soft }));
}
