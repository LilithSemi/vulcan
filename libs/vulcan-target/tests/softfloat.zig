//! Execution tests for `vulcan-ir.softfloat`. Each test links one routine and the
//! routines it calls into a host JIT module, runs it over edge cases and fixed-seed
//! random bit patterns, and compares the result bit for bit with the host FPU. A NaN
//! result only has to be a NaN.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("vulcan-ir");
const target = @import("vulcan-target");

const softfloat = ir.softfloat;
const Routine = softfloat.Routine;
const Function = ir.function.Function;
const testing = std.testing;

const random_count = 4000;

fn hasJit() bool {
    return switch (builtin.cpu.arch) {
        .aarch64, .x86_64, .x86, .riscv64 => true,
        else => false,
    };
}

fn jitRoutine(routine: Routine) !target.native.JittedModule {
    const allocator = testing.allocator;
    const set = softfloat.closure(softfloat.Set.initOne(routine));
    var funcs: [std.enums.values(Routine).len]Function = undefined;
    var entries: [std.enums.values(Routine).len]target.native.ModuleFunction = undefined;
    var count: usize = 0;
    defer for (funcs[0..count]) |*f| f.deinit();
    var it = set.iterator();
    while (it.next()) |member| {
        funcs[count] = try softfloat.build(allocator, member);
        count += 1;
        entries[count - 1] = .{ .name = member.symbol(), .func = &funcs[count - 1] };
    }
    return target.native.jitModule(allocator, entries[0..count]);
}

fn entryOf(module: *const target.native.JittedModule, comptime F: type, routine: Routine) F {
    return module.entry(F, routine.symbol()).?;
}

const edges32 = [_]u32{
    0x0000_0000, 0x8000_0000, // zeros
    0x0000_0001, 0x8000_0001, 0x0000_0003, 0x0040_0000, // subnormals
    0x007F_FFFF, 0x807F_FFFF, // largest subnormal
    0x0080_0000, 0x8080_0000, 0x0080_0001, // smallest normal
    0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F00_0000, // largest normal, 2^127
    0x7F80_0000, 0xFF80_0000, // infinities
    0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0x7FFF_FFFF, // NaNs
    0x3F80_0000, 0xBF80_0000, 0x3F80_0001, 0x3F7F_FFFF, // around 1
    0x3F00_0000, 0xBF00_0000, 0x3EFF_FFFF, 0x3FC0_0000, // 0.5, 1.5
    0x4000_0000, 0x4040_0000, 0x40A0_0000, 0xC040_0000, // 2, 3, 5
    0x3380_0000, 0x3400_0000, 0x3380_0001, // 2^-24, 2^-23
    0x4B00_0000, 0x4B80_0000, 0x4B7F_FFFF, // 2^23, 2^24
    0x4F00_0000, 0xCF00_0000, 0x4EFF_FFFF, 0x4F80_0000, // 2^31, 2^32
    0x5F00_0000, 0xDF00_0000, 0x5EFF_FFFF, 0x5F80_0000, // 2^63, 2^64
    0x0C00_0000, 0x7300_0000, 0x2F80_0000, 0x1F80_0000,
    0x5F7F_FFFF,
};

fn isNan32(bits: u32) bool {
    return bits & 0x7FFF_FFFF > 0x7F80_0000;
}

fn f32Of(bits: u32) f32 {
    return @bitCast(bits);
}

/// A random f32: any bit pattern, or one with a moderate exponent so that
/// results stay finite and normal more often.
fn randomF32(rng: std.Random) u32 {
    const bits = rng.int(u32);
    if (rng.boolean()) return bits;
    const exp = rng.intRangeAtMost(u32, 97, 157);
    return (bits & 0x807F_FFFF) | (exp << 23);
}

/// A random pair. One kind in three puts `b` close to `a`, often with the
/// opposite sign, to cover cancellation and rounding ties.
fn randomPair(rng: std.Random) [2]u32 {
    const a = randomF32(rng);
    if (rng.uintLessThan(u32, 3) != 0) return .{ a, randomF32(rng) };
    const delta = rng.int(u32) >> rng.uintLessThan(u5, 31);
    const near = if (rng.boolean()) a +% delta else a -% delta;
    const sign: u32 = if (rng.boolean()) 0x8000_0000 else 0;
    return .{ a, near ^ sign };
}

fn expectF32(expected: f32, got: u32, input: [2]u32) !void {
    const want: u32 = @bitCast(expected);
    if (isNan32(want) and isNan32(got)) return;
    if (want == got) return;
    std.log.err("inputs {x:0>8} {x:0>8}: want {x:0>8}, got {x:0>8}", .{ input[0], input[1], want, got });
    return error.TestExpectedEqual;
}

const Binary = *const fn (u32, u32) callconv(.c) u32;

fn reference(routine: Routine, a: f32, b: f32) f32 {
    return switch (routine) {
        .addsf3 => a + b,
        .subsf3 => a - b,
        .mulsf3 => a * b,
        .divsf3 => a / b,
        else => unreachable,
    };
}

fn checkBinary(routine: Routine) !void {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(routine);
    defer module.deinit();
    const f = entryOf(&module, Binary, routine);
    for (edges32) |a| for (edges32) |b| {
        try expectF32(reference(routine, f32Of(a), f32Of(b)), f(a, b), .{ a, b });
    };
    var prng: std.Random.DefaultPrng = .init(0x5EED_0000 + @as(u64, @backingInt(routine)));
    for (0..random_count) |_| {
        const p = randomPair(prng.random());
        try expectF32(reference(routine, f32Of(p[0]), f32Of(p[1])), f(p[0], p[1]), p);
    }
}

test "addsf3 matches host f32 addition" {
    try checkBinary(.addsf3);
}

test "subsf3 matches host f32 subtraction" {
    try checkBinary(.subsf3);
}

test "mulsf3 matches host f32 multiplication" {
    try checkBinary(.mulsf3);
}

test "divsf3 matches host f32 division" {
    try checkBinary(.divsf3);
}

test "ties, overflow, underflow and cancellation round as IEEE 754 says" {
    if (!hasJit()) return error.SkipZigTest;
    var add = try jitRoutine(.addsf3);
    defer add.deinit();
    var mul = try jitRoutine(.mulsf3);
    defer mul.deinit();
    const fadd = entryOf(&add, Binary, .addsf3);
    const fmul = entryOf(&mul, Binary, .mulsf3);
    // 1 + 2^-24 is a tie and stays at the even 1. 1 + 2^-23 + 2^-24 rounds up.
    try testing.expectEqual(@as(u32, 0x3F80_0000), fadd(0x3F80_0000, 0x3380_0000));
    try testing.expectEqual(@as(u32, 0x3F80_0002), fadd(0x3F80_0001, 0x3380_0000));
    try testing.expectEqual(@as(u32, 0x7F80_0000), fadd(0x7F7F_FFFF, 0x7F7F_FFFF));
    try testing.expectEqual(@as(u32, 0x0000_0000), fadd(0x3F80_0000, 0xBF80_0000));
    try testing.expectEqual(@as(u32, 0x8000_0000), fadd(0x8000_0000, 0x8000_0000));
    try testing.expectEqual(@as(u32, 0x0000_0000), fadd(0x8000_0000, 0x0000_0000));
    try testing.expectEqual(@as(u32, 0x0000_0000), fadd(0x0080_0000, 0x8080_0000));
    // Two smallest normals minus a step give a subnormal difference.
    try testing.expectEqual(@as(u32, 0x0000_0001), fadd(0x0080_0001, 0x8080_0000));
    try testing.expectEqual(@as(u32, 0x0040_0000), fmul(0x0080_0000, 0x3F00_0000));
    // 2^-149 * 0.5 ties to 0, and 3 * 2^-149 * 0.5 ties to the even 2 * 2^-149.
    try testing.expectEqual(@as(u32, 0x0000_0000), fmul(0x0000_0001, 0x3F00_0000));
    try testing.expectEqual(@as(u32, 0x0000_0002), fmul(0x0000_0003, 0x3F00_0000));
    try testing.expectEqual(@as(u32, 0xFF80_0000), fmul(0xFF7F_FFFF, 0x4000_0000));
    try testing.expectEqual(@as(u32, 0x8000_0000), fmul(0x8000_0001, 0x0000_0001));
}

const Compare = *const fn (u32, u32) callconv(.c) i32;

fn checkCompare(routine: Routine) !void {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(routine);
    defer module.deinit();
    const f = entryOf(&module, Compare, routine);
    var prng: std.Random.DefaultPrng = .init(0xC0DE_0000 + @as(u64, @backingInt(routine)));
    var count: usize = 0;
    while (count < edges32.len * edges32.len + random_count) : (count += 1) {
        const p: [2]u32 = if (count < edges32.len * edges32.len)
            .{ edges32[count / edges32.len], edges32[count % edges32.len] }
        else
            randomPair(prng.random());
        const a = f32Of(p[0]);
        const b = f32Of(p[1]);
        const status = f(p[0], p[1]);
        try testing.expect(status >= -1 and status <= 1);
        const got, const want = switch (routine) {
            .eqsf2 => .{ status == 0, a == b },
            .nesf2 => .{ status != 0, a != b },
            .ltsf2 => .{ status < 0, a < b },
            .lesf2 => .{ status <= 0, a <= b },
            .gtsf2 => .{ status > 0, a > b },
            .gesf2 => .{ status >= 0, a >= b },
            else => unreachable,
        };
        if (got != want) {
            std.log.err("{t} {x:0>8} {x:0>8}: status {d}", .{ routine, p[0], p[1], status });
            return error.TestExpectedEqual;
        }
    }
}

test "eqsf2 is false on NaN and equates both zeros" {
    try checkCompare(.eqsf2);
}

test "nesf2 is true on NaN" {
    try checkCompare(.nesf2);
}

test "ltsf2 is false on NaN" {
    try checkCompare(.ltsf2);
}

test "lesf2 is false on NaN" {
    try checkCompare(.lesf2);
}

test "gtsf2 is false on NaN" {
    try checkCompare(.gtsf2);
}

test "gesf2 is false on NaN" {
    try checkCompare(.gesf2);
}

/// A random integer of a random width, so small and large magnitudes both show up.
fn randomInt(comptime T: type, rng: std.Random) T {
    const Bits = @Int(.unsigned, @bitSizeOf(T));
    const shift: std.math.Log2Int(Bits) = @intCast(rng.uintLessThan(u32, @bitSizeOf(T)));
    return @bitCast(rng.int(Bits) >> shift);
}

fn checkFromInt(comptime T: type, routine: Routine, edges: []const T) !void {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(routine);
    defer module.deinit();
    const f = entryOf(&module, *const fn (T) callconv(.c) u32, routine);
    var prng: std.Random.DefaultPrng = .init(0xF10A_0000 + @as(u64, @backingInt(routine)));
    for (edges) |x| try expectF32(@floatFromInt(x), f(x), halves(x));
    for (0..random_count) |_| {
        const x = randomInt(T, prng.random());
        try expectF32(@floatFromInt(x), f(x), halves(x));
    }
}

fn halves(x: anytype) [2]u32 {
    const U = @Int(.unsigned, @bitSizeOf(@TypeOf(x)));
    const wide: u64 = @as(U, @bitCast(x));
    return .{ @truncate(wide >> 32), @truncate(wide) };
}

test "floatsisf matches host i32 to f32" {
    try checkFromInt(i32, .floatsisf, &.{ 0, 1, -1, 16777216, 16777217, 16777219, -16777217, 0x7FFF_FFFF, -0x8000_0000, 0x7FFF_FFBF, 0x7FFF_FFC0 });
}

test "floatunsisf matches host u32 to f32" {
    try checkFromInt(u32, .floatunsisf, &.{ 0, 1, 16777217, 0xFFFF_FFFF, 0x8000_0000, 0xFFFF_FF7F, 0xFFFF_FF80, 0x8000_0080, 0x8000_0180 });
}

test "floatdisf matches host i64 to f32" {
    try checkFromInt(i64, .floatdisf, &.{ 0, 1, -1, std.math.maxInt(i64), std.math.minInt(i64), 0x0000_0001_0000_0081, -0x0000_0001_0000_0080, 0x7FFF_FF7F_FFFF_FFFF, 0x7FFF_FF80_0000_0000 });
}

test "floatundisf matches host u64 to f32" {
    try checkFromInt(u64, .floatundisf, &.{ 0, 1, std.math.maxInt(u64), 0x8000_0000_0000_0000, 0xFFFF_FF7F_FFFF_FFFF, 0xFFFF_FF80_0000_0000, 0x8000_0080_0000_0000, 0x8000_0080_0000_0001, 0x8000_0180_0000_0000 });
}

/// What a truncating conversion gives: the host result in range, else saturation,
/// with NaN taking the maximum as RISC-V `fcvt` does.
fn expectedFix(comptime T: type, bits: u32) T {
    if (isNan32(bits)) return std.math.maxInt(T);
    const t = @trunc(f32Of(bits));
    const low: f32 = @floatFromInt(std.math.minInt(T));
    // The maximum rounds up to a power of two in f32.
    const high: f32 = @floatFromInt(std.math.maxInt(T));
    if (t < low) return std.math.minInt(T);
    if (t >= high) return std.math.maxInt(T);
    return @intFromFloat(t);
}

fn checkToInt(comptime T: type, routine: Routine) !void {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(routine);
    defer module.deinit();
    const f = entryOf(&module, *const fn (u32) callconv(.c) T, routine);
    var prng: std.Random.DefaultPrng = .init(0xF1C5_0000 + @as(u64, @backingInt(routine)));
    var count: usize = 0;
    while (count < edges32.len + random_count) : (count += 1) {
        const bits = if (count < edges32.len) edges32[count] else randomF32(prng.random());
        const want = expectedFix(T, bits);
        const got = f(bits);
        if (got != want) {
            std.log.err("{t} {x:0>8}: want {d}, got {d}", .{ routine, bits, want, got });
            return error.TestExpectedEqual;
        }
    }
}

test "fixsfsi truncates toward zero and saturates" {
    try checkToInt(i32, .fixsfsi);
}

test "fixunssfsi truncates toward zero and saturates" {
    try checkToInt(u32, .fixunssfsi);
}

test "fixsfdi truncates toward zero and saturates" {
    try checkToInt(i64, .fixsfdi);
}

test "fixunssfdi truncates toward zero and saturates" {
    try checkToInt(u64, .fixunssfdi);
}

test "extendsfdf2 matches host f32 to f64" {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(.extendsfdf2);
    defer module.deinit();
    const f = entryOf(&module, *const fn (u32) callconv(.c) u64, .extendsfdf2);
    var prng: std.Random.DefaultPrng = .init(0xE7E0);
    var count: usize = 0;
    while (count < edges32.len + random_count) : (count += 1) {
        const bits = if (count < edges32.len) edges32[count] else randomF32(prng.random());
        const want: f64 = f32Of(bits);
        const got = f(bits);
        if (std.math.isNan(want) and std.math.isNan(@as(f64, @bitCast(got)))) continue;
        try testing.expectEqual(@as(u64, @bitCast(want)), got);
    }
}

test "truncdfsf2 matches host f64 to f32" {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(.truncdfsf2);
    defer module.deinit();
    const f = entryOf(&module, *const fn (u64) callconv(.c) u32, .truncdfsf2);
    const edges = [_]u64{
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x0000_0000_0000_0001, 0x800F_FFFF_FFFF_FFFF,
        0x7FEF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000, 0x7FF8_0000_0000_0000,
        0x7FF0_0000_0000_0001, 0x3FF0_0000_0000_0000, 0x3FF0_0000_1000_0000, 0x3FF0_0000_1000_0001,
        0x3FF0_0000_3000_0000, 0x3FF0_0000_2FFF_FFFF, 0x47EF_FFFF_E000_0000, 0x47EF_FFFF_F000_0000,
        0x47EF_FFFF_EFFF_FFFF, 0x47F0_0000_0000_0000, 0x36A0_0000_0000_0000, 0x3690_0000_0000_0000,
        0x3690_0000_0000_0001, 0x36A8_0000_0000_0000, 0x3810_0000_0000_0000, 0x380F_FFFF_FFFF_FFFF,
        0x380F_FFFF_F000_0000, 0x3680_0000_0000_0000, 0xB690_0000_0000_0001,
    };
    var prng: std.Random.DefaultPrng = .init(0x7D0C);
    var count: usize = 0;
    while (count < edges.len + random_count) : (count += 1) {
        const bits = if (count < edges.len) edges[count] else blk: {
            const rng = prng.random();
            const raw = rng.int(u64);
            if (rng.boolean()) break :blk raw;
            const exp = rng.intRangeAtMost(u64, 1023 - 160, 1023 + 130);
            break :blk (raw & 0x800F_FFFF_FFFF_FFFF) | (exp << 52);
        };
        const want: f32 = @floatCast(@as(f64, @bitCast(bits)));
        try expectF32(want, f(bits), .{ @truncate(bits >> 32), @truncate(bits) });
    }
}

test "sqrtsf2 matches host f32 square root" {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(.sqrtsf2);
    defer module.deinit();
    const f = entryOf(&module, *const fn (u32) callconv(.c) u32, .sqrtsf2);
    var prng: std.Random.DefaultPrng = .init(0x5007);
    var count: usize = 0;
    while (count < edges32.len + random_count) : (count += 1) {
        const bits = if (count < edges32.len) edges32[count] else randomF32(prng.random());
        try expectF32(@sqrt(f32Of(bits)), f(bits), .{ bits, 0 });
    }
    // Perfect squares come out exact.
    try testing.expectEqual(@as(u32, 0x4040_0000), f(0x4110_0000));
    try testing.expectEqual(@as(u32, 0x2000_0000), f(0x0080_0000));
}

/// Round half to even. Only an exact tie differs from `@round`.
fn roundEven(x: f32) f32 {
    const r = @round(x);
    if (@abs(r - x) != 0.5) return r;
    return 2.0 * @round(x * 0.5);
}

const round_edges = [_]f32{
    0.5,     -0.5,     1.5,     -1.5,     2.5,     -2.5,     3.5,        0.49999997,
    -0.4999, 0.50001,  0.99999, -0.99999, 1.0,     -1.0,     8388607.5,  -8388607.5,
    8388608, 16777215, 1e30,    -1e30,    1e-30,   -1e-30,   4194303.75, -4194304.25,
    1e-45,   -1e-45,   65536.5, -65537.5, 123.456, -123.456, 0.75,       -0.25,
};

fn checkRound(routine: Routine, comptime reference_fn: fn (f32) f32) !void {
    if (!hasJit()) return error.SkipZigTest;
    var module = try jitRoutine(routine);
    defer module.deinit();
    const f = entryOf(&module, *const fn (u32) callconv(.c) u32, routine);
    for (round_edges) |x| {
        const bits: u32 = @bitCast(x);
        try expectF32(reference_fn(x), f(bits), .{ bits, 0 });
    }
    var prng: std.Random.DefaultPrng = .init(0x7041);
    var count: usize = 0;
    while (count < edges32.len + random_count) : (count += 1) {
        const bits = if (count < edges32.len) edges32[count] else randomF32(prng.random());
        try expectF32(reference_fn(f32Of(bits)), f(bits), .{ bits, 0 });
    }
}

fn floorRef(x: f32) f32 {
    return @floor(x);
}

fn ceilRef(x: f32) f32 {
    return @ceil(x);
}

fn truncRef(x: f32) f32 {
    return @trunc(x);
}

test "floorf matches host f32 floor" {
    try checkRound(.floorf, floorRef);
}

test "ceilf matches host f32 ceil" {
    try checkRound(.ceilf, ceilRef);
}

test "truncf matches host f32 trunc" {
    try checkRound(.truncf, truncRef);
}

test "roundevenf rounds ties to even" {
    try checkRound(.roundevenf, roundEven);
}
