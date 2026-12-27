//! `ModelCaps.floats = .soft`: every float lives in an integer register as its bit pattern and
//! the arithmetic calls the `ir.softfloat` routines that `link.compileModule` adds. The tests
//! check that the code has no F, D or V instruction and run it on qemu-riscv64 with a CPU that
//! has none of those extensions, against the host's f32 arithmetic.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const decode = @import("../decode.zig");
const disasm = @import("../disasm.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const object = @import("../object.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Type = ir.types.Type;
const BinOp = ir.function.BinOp;
const CmpOp = ir.function.CmpOp;
const testing = std.testing;

fn noFpuArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,f=false,d=false,v=false,zfa=false,zfh=false,zfhmin=false", elf_path });
}

/// rv64imac: an F, D or V instruction raises an illegal-instruction trap.
const qemu_no_fpu = harness.Backend{ .name = "qemu-riscv64 rv64imac", .user_mode = true, .buildArgv = noFpuArgv };

const canonical_nan: u32 = 0x7FC0_0000;

/// The index of the first word in the LOAD-FP, STORE-FP, fused multiply add, OP-FP or OP-V
/// opcode space, or that touches a float or vector CSR, or names a float register.
fn firstFloatWord(code: []const u32) ?usize {
    for (code, 0..) |word, i| {
        const major = word & 0x7F;
        const float_major = switch (major) {
            0x07, 0x27, 0x43, 0x47, 0x4B, 0x4F, 0x53, 0x57 => true,
            else => false,
        };
        const csr = word >> 20;
        const float_csr = major == 0x73 and (word >> 12) & 7 != 0 and
            (csr <= 0x00F or (csr >= 0xC20 and csr <= 0xC22));
        const op = (decode.decode(std.mem.asBytes(&word)) catch unreachable).op;
        const files = decode.files(op);
        const float_file = op != .unknown and
            (files.rd == .float or files.rs1 == .float or files.rs2 == .float);
        if (float_major or float_csr or float_file) return i;
    }
    return null;
}

fn expectIntegerOnly(code: []const u32) !void {
    const i = firstFloatWord(code) orelse return;
    const text = try disasm.one(testing.allocator, code[i]);
    defer testing.allocator.free(text);
    std.debug.print("word {d}: 0x{x:0>8} {s}\n", .{ i, code[i], text });
    return error.TestUnexpectedResult;
}

fn softModule(funcs: []const struct { []const u8, *const Function }) !link.Module {
    var module: link.Module = .{ .floats = .soft };
    errdefer module.deinit(testing.allocator);
    for (funcs) |f| try module.addFunction(testing.allocator, f[0], f[1]);
    return module;
}

fn linkSoft(funcs: []const struct { []const u8, *const Function }) !link.Linked {
    var module = try softModule(funcs);
    defer module.deinit(testing.allocator);
    return link.compileModule(testing.allocator, &module);
}

const Builder = struct {
    func: Function,
    block: ir.function.Block,
    f32_t: Type,
    f64_t: Type,
    i32_t: Type,
    u32_t: Type,
    i64_t: Type,
    bool_t: Type,
    ptr_t: Type,

    fn init() !Builder {
        var func = Function.init(testing.allocator);
        errdefer func.deinit();
        return .{
            .block = try func.appendBlock(),
            .f32_t = try func.types.intern(.{ .float = .f32 }),
            .f64_t = try func.types.intern(.{ .float = .f64 }),
            .i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
            .u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } }),
            .i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
            .bool_t = try func.types.intern(.bool),
            .ptr_t = try func.types.ptrGlobal(),
            .func = func,
        };
    }

    fn param(b: *Builder, ty: Type) !Value {
        return b.func.appendBlockParam(b.block, ty);
    }

    fn params(b: *Builder, out: []Value) !void {
        for (out) |*p| p.* = try b.param(b.f32_t);
    }

    fn inst(b: *Builder, ty: Type, op: ir.function.Opcode) !Value {
        return b.func.appendInst(b.block, ty, op);
    }

    fn arith(b: *Builder, op: BinOp, lhs: Value, rhs: Value) !Value {
        return b.inst(b.func.valueType(lhs), .{ .arith = .{ .op = op, .lhs = lhs, .rhs = rhs } });
    }

    fn cmp(b: *Builder, op: CmpOp, lhs: Value, rhs: Value) !Value {
        return b.inst(b.bool_t, .{ .icmp = .{ .op = op, .lhs = lhs, .rhs = rhs } });
    }

    fn select(b: *Builder, cond: Value, then: Value, other: Value) !Value {
        return b.inst(b.func.valueType(then), .{ .select = .{ .cond = cond, .then = then, .@"else" = other } });
    }

    fn fconst(b: *Builder, v: f32) !Value {
        return b.inst(b.f32_t, .{ .fconst = v });
    }

    fn convert(b: *Builder, ty: Type, v: Value) !Value {
        return b.inst(ty, .{ .convert = .{ .value = v } });
    }

    fn ret(b: *Builder, v: Value) void {
        b.func.setTerminator(b.block, .{ .ret = ir.function.Ret.one(v) });
    }
};

const Shape = enum { add, sub, mul, div, dot3, div_chain, sqrt, floor, ceil, trunc, nearest, fract, neg, abs, max, compares, int_trip, f64_trip, from_u32, to_u32, memory, call, sum12 };

fn arity(shape: Shape) usize {
    return switch (shape) {
        .add, .sub, .mul, .div, .max, .compares, .call => 2,
        .dot3 => 6,
        .div_chain => 4,
        .sqrt, .floor, .ceil, .trunc, .nearest, .fract, .neg, .abs, .int_trip, .f64_trip, .from_u32, .to_u32, .memory => 1,
        .sum12 => 12,
    };
}

/// The host result bits of `shape`, with RISC-V NaN and float-to-int rules.
fn reference(shape: Shape, a: []const f32) u32 {
    const r: f32 = switch (shape) {
        .add => a[0] + a[1],
        .sub => a[0] - a[1],
        .mul => a[0] * a[1],
        .div => a[0] / a[1],
        .dot3 => a[0] * a[3] + a[1] * a[4] + a[2] * a[5],
        .div_chain => a[0] / a[1] / a[2] / a[3],
        .sqrt => @sqrt(a[0]),
        .floor => @floor(a[0]),
        .ceil => @ceil(a[0]),
        .trunc => @trunc(a[0]),
        .nearest => roundEven(a[0]),
        .fract => a[0] - @floor(a[0]),
        .neg => 0.0 - a[0],
        // A select moves its operand bits unchanged, a NaN payload included.
        .abs => return if (a[0] < 0.0) reference(.neg, a) else @bitCast(a[0]),
        .max => return @bitCast(if (a[0] < a[1]) a[1] else a[0]),
        .compares => {
            var mask: u32 = 0;
            const bits = [_]bool{ a[0] == a[1], a[0] != a[1], a[0] < a[1], a[0] <= a[1], a[0] > a[1], a[0] >= a[1] };
            for (bits, 0..) |bit, i| mask |= @as(u32, @intFromBool(bit)) << @intCast(i);
            return mask;
        },
        .int_trip => @floatFromInt(fcvtW(a[0])),
        .f64_trip => @floatCast(@as(f64, a[0]) * 1.0),
        .from_u32 => @floatFromInt(@as(u32, @bitCast(a[0]))),
        .to_u32 => return fcvtWu(a[0]),
        .memory => a[0] * 1.5,
        .call => a[0] * a[1] - a[0] + 1.0,
        .sum12 => blk: {
            var acc: f32 = 0.0;
            for (a, 0..) |v, i| acc = acc + v * @as(f32, @floatFromInt(i + 1));
            break :blk acc;
        },
    };
    return if (std.math.isNan(r)) canonical_nan else @bitCast(r);
}

/// Round half to even. Only an exact tie differs from `@round`.
fn roundEven(x: f32) f32 {
    const r = @round(x);
    if (@abs(r - x) != 0.5) return r;
    return 2.0 * @round(x * 0.5);
}

fn fcvtW(x: f32) i32 {
    if (std.math.isNan(x) or x >= 2147483648.0) return std.math.maxInt(i32);
    if (x < -2147483648.0) return std.math.minInt(i32);
    return @intFromFloat(x);
}

fn fcvtWu(x: f32) u32 {
    if (std.math.isNan(x) or x >= 4294967296.0) return std.math.maxInt(u32);
    if (x <= -1.0) return 0;
    return @intFromFloat(@max(x, 0.0));
}

/// The function under test, named "f". `memory` takes pointers, so its test calls it through
/// `buildMemoryWrapper`.
fn buildShape(shape: Shape) !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    var p: [12]Value = undefined;
    switch (shape) {
        .memory => {
            const in = try b.param(b.ptr_t);
            const out = try b.param(b.ptr_t);
            const v = try b.inst(b.f32_t, .{ .load = .{ .ptr = in } });
            try b.func.appendStore(b.block, try b.arith(.mul, v, try b.fconst(1.5)), out);
            b.func.setTerminator(b.block, .{ .ret = ir.function.Ret.none() });
            return b;
        },
        .from_u32 => p[0] = try b.param(b.u32_t),
        else => try b.params(p[0..arity(shape)]),
    }
    const r = switch (shape) {
        .add => try b.arith(.add, p[0], p[1]),
        .sub => try b.arith(.sub, p[0], p[1]),
        .mul => try b.arith(.mul, p[0], p[1]),
        .div => try b.arith(.div, p[0], p[1]),
        .dot3 => blk: {
            const x = try b.arith(.mul, p[0], p[3]);
            const y = try b.arith(.mul, p[1], p[4]);
            const z = try b.arith(.mul, p[2], p[5]);
            break :blk try b.arith(.add, try b.arith(.add, x, y), z);
        },
        .div_chain => try b.arith(.div, try b.arith(.div, try b.arith(.div, p[0], p[1]), p[2]), p[3]),
        .sqrt => try b.inst(b.f32_t, .{ .unary = .{ .op = .sqrt, .value = p[0] } }),
        .floor => try b.inst(b.f32_t, .{ .unary = .{ .op = .floor, .value = p[0] } }),
        .ceil => try b.inst(b.f32_t, .{ .unary = .{ .op = .ceil, .value = p[0] } }),
        .trunc => try b.inst(b.f32_t, .{ .unary = .{ .op = .trunc, .value = p[0] } }),
        .nearest => try b.inst(b.f32_t, .{ .unary = .{ .op = .nearest, .value = p[0] } }),
        .fract => try b.arith(.sub, p[0], try b.inst(b.f32_t, .{ .unary = .{ .op = .floor, .value = p[0] } })),
        .neg => try b.arith(.sub, try b.fconst(0.0), p[0]),
        .abs => blk: {
            const zero = try b.fconst(0.0);
            const neg = try b.arith(.sub, zero, p[0]);
            break :blk try b.select(try b.cmp(.lt, p[0], zero), neg, p[0]);
        },
        .max => try b.select(try b.cmp(.lt, p[0], p[1]), p[1], p[0]),
        .compares => blk: {
            var mask = try b.inst(b.i32_t, .{ .iconst = 0 });
            const ops = [_]CmpOp{ .eq, .ne, .lt, .le, .gt, .ge };
            for (ops, 0..) |op, i| {
                const one = try b.inst(b.i32_t, .{ .iconst = @as(i64, 1) << @intCast(i) });
                const zero = try b.inst(b.i32_t, .{ .iconst = 0 });
                const bit = try b.select(try b.cmp(op, p[0], p[1]), one, zero);
                mask = try b.arith(.bit_or, mask, bit);
            }
            break :blk mask;
        },
        .int_trip => try b.convert(b.f32_t, try b.convert(b.i32_t, p[0])),
        .f64_trip => blk: {
            const wide = try b.convert(b.f64_t, p[0]);
            break :blk try b.convert(b.f32_t, wide);
        },
        .from_u32 => try b.convert(b.f32_t, p[0]),
        .to_u32 => try b.convert(b.u32_t, p[0]),
        .call => blk: {
            const product = try b.func.appendCall(b.block, b.f32_t, "g", &.{ p[0], p[1] });
            break :blk try b.arith(.add, product, try b.fconst(1.0));
        },
        .sum12 => blk: {
            var acc = try b.fconst(0.0);
            for (p, 0..) |v, i| {
                const w = try b.fconst(@floatFromInt(i + 1));
                acc = try b.arith(.add, acc, try b.arith(.mul, v, w));
            }
            break :blk acc;
        },
        .memory => unreachable,
    };
    b.ret(r);
    return b;
}

/// `g(a, b) = a * b - a`, the callee of `Shape.call`.
fn buildCallee() !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    const x = try b.param(b.f32_t);
    const y = try b.param(b.f32_t);
    b.ret(try b.arith(.sub, try b.arith(.mul, x, y), x));
    return b;
}

/// `main()`: call "f" once per tuple in `inputs` and fold the result bits as
/// `acc = acc * 31 + bits`.
fn buildDriver(shape: Shape, inputs: []const []const u32) !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    var acc = try b.inst(b.i64_t, .{ .iconst = 0 });
    const k31 = try b.inst(b.i64_t, .{ .iconst = 31 });
    for (inputs) |tuple| {
        var args: [12]Value = undefined;
        for (tuple, 0..) |bits, i| {
            const word = try b.inst(b.u32_t, .{ .iconst = bits });
            args[i] = if (shape == .from_u32) word else try b.inst(b.f32_t, .{ .unary = .{ .op = .reinterpret, .value = word } });
        }
        const bits: Value = switch (shape) {
            .compares, .to_u32 => blk: {
                const ty = if (shape == .compares) b.i32_t else b.u32_t;
                break :blk try b.func.appendCall(b.block, ty, "f", args[0..tuple.len]);
            },
            .memory => blk: {
                const slot_t = try b.func.types.intern(.{ .array = .{ .len = 2, .elem = b.i64_t } });
                const in = try b.inst(b.ptr_t, .{ .alloca = .{ .elem = slot_t } });
                const out = try b.inst(b.ptr_t, .{ .alloca = .{ .elem = slot_t } });
                try b.func.appendStore(b.block, args[0], in);
                try b.func.appendVoidCall(b.block, "f", &.{ in, out });
                break :blk try b.inst(b.u32_t, .{ .load = .{ .ptr = out } });
            },
            else => blk: {
                const r = try b.func.appendCall(b.block, b.f32_t, "f", args[0..tuple.len]);
                break :blk try b.inst(b.u32_t, .{ .unary = .{ .op = .reinterpret, .value = r } });
            },
        };
        const u32_bits = if (b.func.valueType(bits) == b.u32_t) bits else try b.convert(b.u32_t, bits);
        const wide = try b.convert(b.i64_t, u32_bits);
        acc = try b.arith(.add, try b.arith(.mul, acc, k31), wide);
    }
    b.ret(acc);
    return b;
}

const samples = [_]f32{
    0.0,   -0.0,   1.0,     -1.5,              3.25,               0.1,     7.0,   -2.5e-3,
    1e-40, 3.4e38, -3.0e38, std.math.inf(f32), -std.math.inf(f32), 65536.5, -1e10, 2.5,
    -0.5,
};

fn sampleBits(i: usize) u32 {
    if (i == samples.len) return 0x7FC0_1234;
    return @bitCast(samples[i % samples.len]);
}

/// Up to `max_tuples` argument tuples drawn from `samples` plus one NaN.
const max_tuples = 48;
const Tuples = struct {
    storage: [max_tuples][12]u32 = undefined,
    slices: [max_tuples][]const u32 = undefined,
    count: usize = 0,

    fn fill(t: *Tuples, n: usize) void {
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const random = prng.random();
        for (0..max_tuples) |i| {
            for (0..n) |j| {
                // The first tuples walk every sample in each position, the rest are random.
                const pick = if (i <= samples.len) (i + j * 3) % (samples.len + 1) else random.uintLessThan(usize, samples.len + 1);
                t.storage[i][j] = sampleBits(pick);
            }
            t.slices[i] = t.storage[i][0..n];
        }
        t.count = max_tuples;
    }
};

fn expectedHash(shape: Shape, tuples: []const []const u32) i64 {
    var acc: i64 = 0;
    for (tuples) |tuple| {
        var a: [12]f32 = undefined;
        for (tuple, 0..) |bits, i| a[i] = @bitCast(bits);
        const bits = reference(shape, a[0..tuple.len]);
        acc = acc *% 31 +% @as(i64, bits);
    }
    return acc;
}

fn runShape(shape: Shape) !void {
    var tuples: Tuples = .{};
    tuples.fill(arity(shape));
    const inputs = tuples.slices[0..tuples.count];

    var driver = try buildDriver(shape, inputs);
    defer driver.func.deinit();
    var f = try buildShape(shape);
    defer f.func.deinit();
    var g = try buildCallee();
    defer g.func.deinit();
    var module = try softModule(&.{ .{ "main", &driver.func }, .{ "f", &f.func }, .{ "g", &g.func } });
    defer module.deinit(testing.allocator);

    var linked = try link.compileModule(testing.allocator, &module);
    defer linked.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), linked.relocs.len);
    try expectIntegerOnly(linked.code);

    const got = try harness.runModule(testing.io, testing.allocator, &module, &.{}, qemu_no_fpu);
    try testing.expectEqual(expectedHash(shape, inputs), got);
}

test "soft floats: the no-FPU qemu CPU traps on an F instruction" {
    // A control for the runs below. `fadd.s` must not complete on this CPU.
    const code = [_]u32{ encode.fadd_s(.f0, .f0, .f0), encode.addi(.x10, .x0, 7), encode.jalr(.x0, .x1, 0) };
    if (harness.runCode(testing.io, testing.allocator, &code, &.{}, qemu_no_fpu)) |_| return error.TestUnexpectedResult else |err| if (err != error.BackendFailed) return err;
    const plain = [_]u32{ encode.addi(.x10, .x0, 7), encode.jalr(.x0, .x1, 0) };
    try testing.expectEqual(@as(i64, 7), try harness.runCode(testing.io, testing.allocator, &plain, &.{}, qemu_no_fpu));
}

test "soft floats: add" {
    try runShape(.add);
}

test "soft floats: sub" {
    try runShape(.sub);
}

test "soft floats: mul" {
    try runShape(.mul);
}

test "soft floats: div" {
    try runShape(.div);
}

test "soft floats: dot product" {
    try runShape(.dot3);
}

test "soft floats: division chain" {
    try runShape(.div_chain);
}

test "soft floats: sqrt" {
    try runShape(.sqrt);
}

test "soft floats: floor" {
    try runShape(.floor);
}

test "soft floats: ceil" {
    try runShape(.ceil);
}

test "soft floats: trunc" {
    try runShape(.trunc);
}

test "soft floats: round to nearest even" {
    try runShape(.nearest);
}

test "soft floats: fract as x - floor(x)" {
    try runShape(.fract);
}

test "soft floats: negate as 0 - x" {
    try runShape(.neg);
}

test "soft floats: abs as compare and select" {
    try runShape(.abs);
}

test "soft floats: max as compare and select" {
    try runShape(.max);
}

test "soft floats: every compare relation, NaN included" {
    try runShape(.compares);
}

test "soft floats: f32 to i32 and back" {
    try runShape(.int_trip);
}

test "soft floats: f32 to f64 and back" {
    try runShape(.f64_trip);
}

test "soft floats: u32 to f32" {
    try runShape(.from_u32);
}

test "soft floats: f32 to u32 saturates" {
    try runShape(.to_u32);
}

test "soft floats: load, constant multiply and store" {
    try runShape(.memory);
}

test "soft floats: a call passes and returns f32 in integer registers" {
    try runShape(.call);
}

test "soft floats: twelve f32 parameters, four on the stack" {
    try runShape(.sum12);
}

/// A hand-written lp64 caller: `args` in a0..a7 as bit patterns with garbage upper halves,
/// the rest in 8-byte stack slots, then a call to the code placed right after it.
fn nativeCaller(words: *std.ArrayList(u32), args: []const u32) !usize {
    const allocator = testing.allocator;
    const stack_count = args.len -| 8;
    const frame: i12 = @intCast(std.mem.alignForward(usize, stack_count * 8 + 8, 16));
    try words.append(allocator, encode.addi(.x2, .x2, -frame));
    try words.append(allocator, encode.sd(.x1, .x2, frame - 8));
    for (args, 0..) |bits, i| {
        const value: u64 = 0xdead_beef_0000_0000 | @as(u64, bits);
        if (i < 8) {
            try harness.loadImm64Into(allocator, words, @fromBackingInt(@as(u5, @intCast(10 + i))), .x5, value);
        } else {
            try harness.loadImm64Into(allocator, words, .x5, .x6, value);
            try words.append(allocator, encode.sd(.x5, .x2, @intCast((i - 8) * 8)));
        }
    }
    const call_index = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    // Zero-extend the f32 result so the harness reads exactly its bits.
    try words.append(allocator, encode.slli(.x10, .x10, 32));
    try words.append(allocator, encode.srli(.x10, .x10, 32));
    try words.append(allocator, encode.ld(.x1, .x2, frame - 8));
    try words.append(allocator, encode.addi(.x2, .x2, frame));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    return call_index;
}

test "soft floats: a native lp64 caller passes twelve f32 bit patterns" {
    var f = try buildShape(.sum12);
    defer f.func.deinit();
    var linked = try linkSoft(&.{.{ "f", &f.func }});
    defer linked.deinit(testing.allocator);
    try expectIntegerOnly(linked.code);

    var args: [12]u32 = undefined;
    var values: [12]f32 = undefined;
    for (&args, &values, 0..) |*bits, *v, i| {
        v.* = 0.75 * @as(f32, @floatFromInt(i)) - 2.0;
        bits.* = @bitCast(v.*);
    }
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(testing.allocator);
    const call_index = try nativeCaller(&words, &args);
    words.items[call_index] = encode.jal(.x1, @intCast((words.items.len - call_index) * 4));
    try words.appendSlice(testing.allocator, linked.code);
    const got = try harness.runCode(testing.io, testing.allocator, words.items, &.{}, qemu_no_fpu);
    try testing.expectEqual(@as(i64, reference(.sum12, &values)), got);
}

/// A diffuse light shader: `shade(out, nx, ny, nz, lx, ly, lz, r, g, b, ambient)` writes
/// `rgb * k` and `k` quantized to 255 steps to `out[0..4]`, where
/// `k = ambient + max(dot(n, l) / |n|, 0) * (1 - ambient)`.
fn buildShader() !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    const out = try b.param(b.ptr_t);
    var p: [10]Value = undefined;
    try b.params(&p);
    const n2 = try b.arith(.add, try b.arith(.add, try b.arith(.mul, p[0], p[0]), try b.arith(.mul, p[1], p[1])), try b.arith(.mul, p[2], p[2]));
    const len = try b.inst(b.f32_t, .{ .unary = .{ .op = .sqrt, .value = n2 } });
    const dot = try b.arith(.add, try b.arith(.add, try b.arith(.mul, p[0], p[3]), try b.arith(.mul, p[1], p[4])), try b.arith(.mul, p[2], p[5]));
    const cos = try b.arith(.div, dot, len);
    const zero = try b.fconst(0.0);
    const lit = try b.select(try b.cmp(.lt, cos, zero), zero, cos);
    const k = try b.arith(.add, p[9], try b.arith(.mul, lit, try b.arith(.sub, try b.fconst(1.0), p[9])));
    const channels = [_]Value{
        try b.arith(.mul, p[6], k),
        try b.arith(.mul, p[7], k),
        try b.arith(.mul, p[8], k),
        try b.convert(b.f32_t, try b.convert(b.i32_t, try b.arith(.mul, k, try b.fconst(255.0)))),
    };
    for (channels, 0..) |c, i| {
        const at = if (i == 0) out else try b.inst(b.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = out, .imm = @intCast(i * 4) } });
        try b.func.appendStore(b.block, c, at);
    }
    b.func.setTerminator(b.block, .{ .ret = ir.function.Ret.none() });
    return b;
}

fn shadeReference(a: [10]f32) [4]u32 {
    const len = @sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    const cos = (a[0] * a[3] + a[1] * a[4] + a[2] * a[5]) / len;
    const lit = if (cos < 0.0) 0.0 else cos;
    const k = a[9] + lit * (1.0 - a[9]);
    const q: f32 = @floatFromInt(fcvtW(k * 255.0));
    return .{ @bitCast(a[6] * k), @bitCast(a[7] * k), @bitCast(a[8] * k), @bitCast(q) };
}

test "soft floats: a shader with ten f32 inputs and an output buffer" {
    const pixels = [_][10]f32{
        .{ 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.25, 0.1 },
        .{ 0.3, -0.4, 0.866, 0.577, 0.577, 0.577, 0.9, 0.8, 0.7, 0.05 },
        .{ 1.0, 2.0, 3.0, -0.2, 0.1, -0.97, 0.2, 0.4, 0.6, 0.2 },
        .{ -0.7071, 0.7071, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0 },
    };
    var shader = try buildShader();
    defer shader.func.deinit();

    // main(): shade every pixel into one buffer and fold the 16 result words.
    var main = try Builder.init();
    defer main.func.deinit();
    const slot_t = try main.func.types.intern(.{ .array = .{ .len = 2, .elem = main.i64_t } });
    const buf = try main.inst(main.ptr_t, .{ .alloca = .{ .elem = slot_t } });
    var acc = try main.inst(main.i64_t, .{ .iconst = 0 });
    const k31 = try main.inst(main.i64_t, .{ .iconst = 31 });
    var want: i64 = 0;
    for (pixels) |pixel| {
        var args: [11]Value = undefined;
        args[0] = buf;
        for (pixel, 1..) |v, i| args[i] = try main.fconst(v);
        try main.func.appendVoidCall(main.block, "shade", &args);
        for (0..4) |i| {
            const at = if (i == 0) buf else try main.inst(main.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = buf, .imm = @intCast(i * 4) } });
            const word = try main.inst(main.u32_t, .{ .load = .{ .ptr = at } });
            acc = try main.arith(.add, try main.arith(.mul, acc, k31), try main.convert(main.i64_t, word));
        }
        for (shadeReference(pixel)) |bits| want = want *% 31 +% @as(i64, bits);
    }
    main.ret(acc);

    var module = try softModule(&.{ .{ "main", &main.func }, .{ "shade", &shader.func } });
    defer module.deinit(testing.allocator);
    var linked = try link.compileModule(testing.allocator, &module);
    defer linked.deinit(testing.allocator);
    try expectIntegerOnly(linked.code);
    try testing.expectEqual(want, try harness.runModule(testing.io, testing.allocator, &module, &.{}, qemu_no_fpu));
}

/// `transform(in, out)`: load a column-major mat4 `m` from `in[0..16]` and a vec4 `v` from
/// `in[16..20]`, then write `m * v` to `out[0..4]` and the sum of all of `m` to `out[4]`.
/// All 20 loads come first, so under soft floats most loaded values spill.
fn buildTransform() !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    const in = try b.param(b.ptr_t);
    const out = try b.param(b.ptr_t);
    var x: [20]Value = undefined;
    for (&x, 0..) |*v, i| {
        const at = if (i == 0) in else try b.inst(b.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = in, .imm = @intCast(i * 4) } });
        v.* = try b.inst(b.f32_t, .{ .load = .{ .ptr = at } });
    }
    var results: [5]Value = undefined;
    for (0..4) |row| {
        // All products come before the sums, so no multiply is next to its add and none can
        // contract to an fmadd, which rounds once and would not match the reference.
        var products: [4]Value = undefined;
        for (&products, 0..) |*p, col| p.* = try b.arith(.mul, x[col * 4 + row], x[16 + col]);
        var acc = products[0];
        for (products[1..]) |p| acc = try b.arith(.add, acc, p);
        results[row] = acc;
    }
    results[4] = x[0];
    for (x[1..16]) |v| results[4] = try b.arith(.add, results[4], v);
    for (results, 0..) |r, i| {
        const at = if (i == 0) out else try b.inst(b.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = out, .imm = @intCast(i * 4) } });
        try b.func.appendStore(b.block, r, at);
    }
    b.func.setTerminator(b.block, .{ .ret = ir.function.Ret.none() });
    return b;
}

fn transformReference(in: [20]f32) [5]u32 {
    var out: [5]u32 = undefined;
    for (0..4) |row| {
        var acc = in[row] * in[16];
        for (1..4) |col| acc = acc + in[col * 4 + row] * in[16 + col];
        out[row] = @bitCast(acc);
    }
    var sum = in[0];
    for (in[1..16]) |v| sum = sum + v;
    out[4] = @bitCast(sum);
    return out;
}

/// `main()`: store `in` to a buffer, call "transform", and fold the 5 result words.
fn runTransform(floats: ir.softfloat.Floats, backend: harness.Backend) !void {
    var in: [20]f32 = undefined;
    for (&in, 0..) |*v, i| v.* = 0.375 * @as(f32, @floatFromInt(i)) - 1.25 + @as(f32, @floatFromInt(i % 3)) * 1e-3;
    in[5] = 1e30;
    in[18] = -0.0;

    var f = try buildTransform();
    defer f.func.deinit();
    var main = try Builder.init();
    defer main.func.deinit();
    const slot_t = try main.func.types.intern(.{ .array = .{ .len = 10, .elem = main.i64_t } });
    const in_buf = try main.inst(main.ptr_t, .{ .alloca = .{ .elem = slot_t } });
    const out_buf = try main.inst(main.ptr_t, .{ .alloca = .{ .elem = slot_t } });
    for (in, 0..) |v, i| {
        const at = if (i == 0) in_buf else try main.inst(main.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = in_buf, .imm = @intCast(i * 4) } });
        const word = try main.inst(main.u32_t, .{ .iconst = @as(u32, @bitCast(v)) });
        try main.func.appendStore(main.block, word, at);
    }
    try main.func.appendVoidCall(main.block, "transform", &.{ in_buf, out_buf });
    var acc = try main.inst(main.i64_t, .{ .iconst = 0 });
    const k31 = try main.inst(main.i64_t, .{ .iconst = 31 });
    var want: i64 = 0;
    for (transformReference(in), 0..) |bits, i| {
        const at = if (i == 0) out_buf else try main.inst(main.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = out_buf, .imm = @intCast(i * 4) } });
        const word = try main.inst(main.u32_t, .{ .load = .{ .ptr = at } });
        acc = try main.arith(.add, try main.arith(.mul, acc, k31), try main.convert(main.i64_t, word));
        want = want *% 31 +% @as(i64, bits);
    }
    main.ret(acc);

    var module: link.Module = .{ .floats = floats };
    defer module.deinit(testing.allocator);
    try module.addFunction(testing.allocator, "main", &main.func);
    try module.addFunction(testing.allocator, "transform", &f.func);
    if (floats == .soft) {
        var linked = try link.compileModule(testing.allocator, &module);
        defer linked.deinit(testing.allocator);
        try expectIntegerOnly(linked.code);
    }
    try testing.expectEqual(want, try harness.runModule(testing.io, testing.allocator, &module, &.{}, backend));
}

test "soft floats: a mat4 times vec4 with 20 loaded f32 values that spill" {
    try runTransform(.soft, qemu_no_fpu);
}

test "soft floats: the mat4 times vec4 gives the same result with hard floats" {
    try runTransform(.hard, harness.qemu_user);
}

test "soft floats: a call takes twelve f32 values that were live across other calls" {
    // main(): v[i] = in[i] * 1.5 for 14 inputs, then f(v[0..12]) + v[12] + v[13]. Each multiply
    // is a call, so the live values outrun the callee-saved registers.
    var in: [14]f32 = undefined;
    for (&in, 0..) |*v, i| v.* = 0.625 * @as(f32, @floatFromInt(i)) - 3.0;
    var f = try buildShape(.sum12);
    defer f.func.deinit();
    var main = try Builder.init();
    defer main.func.deinit();
    var v: [14]Value = undefined;
    const scale = try main.fconst(1.5);
    for (&v, in) |*value, x| value.* = try main.arith(.mul, try main.fconst(x), scale);
    const sum = try main.func.appendCall(main.block, main.f32_t, "f", v[0..12]);
    const r = try main.arith(.add, try main.arith(.add, sum, v[12]), v[13]);
    const bits = try main.inst(main.u32_t, .{ .unary = .{ .op = .reinterpret, .value = r } });
    main.ret(try main.convert(main.i64_t, bits));

    var scaled: [14]f32 = undefined;
    for (&scaled, in) |*s, x| s.* = x * 1.5;
    const want: u32 = @bitCast(@as(f32, @bitCast(reference(.sum12, scaled[0..12]))) + scaled[12] + scaled[13]);

    var module = try softModule(&.{ .{ "main", &main.func }, .{ "f", &f.func } });
    defer module.deinit(testing.allocator);
    var linked = try link.compileModule(testing.allocator, &module);
    defer linked.deinit(testing.allocator);
    try expectIntegerOnly(linked.code);
    try testing.expectEqual(@as(i64, want), try harness.runModule(testing.io, testing.allocator, &module, &.{}, qemu_no_fpu));
}

test "soft floats: stack variables whose addresses spill" {
    // main(): 16 stack variables, then p[i] = in[i] * 1.5, then the sum of every p[i] in
    // order. The multiplies are calls, so most of the 16 addresses spill where they are made.
    const count = 16;
    var in: [count]f32 = undefined;
    for (&in, 0..) |*v, i| v.* = 0.75 * @as(f32, @floatFromInt(i)) - 4.5;
    var main = try Builder.init();
    defer main.func.deinit();
    const slot_t = try main.func.types.intern(.{ .array = .{ .len = 1, .elem = main.i64_t } });
    var p: [count]Value = undefined;
    for (&p) |*ptr| ptr.* = try main.inst(main.ptr_t, .{ .alloca = .{ .elem = slot_t } });
    const scale = try main.fconst(1.5);
    for (p, in) |ptr, x| try main.func.appendStore(main.block, try main.arith(.mul, try main.fconst(x), scale), ptr);
    var acc = try main.fconst(0.0);
    for (p) |ptr| acc = try main.arith(.add, acc, try main.inst(main.f32_t, .{ .load = .{ .ptr = ptr } }));
    const bits = try main.inst(main.u32_t, .{ .unary = .{ .op = .reinterpret, .value = acc } });
    main.ret(try main.convert(main.i64_t, bits));

    var want: f32 = 0.0;
    for (in) |x| want = want + x * 1.5;
    var module = try softModule(&.{.{ "main", &main.func }});
    defer module.deinit(testing.allocator);
    try testing.expectEqual(@as(i64, @as(u32, @bitCast(want))), try harness.runModule(testing.io, testing.allocator, &module, &.{}, qemu_no_fpu));
}

test "soft floats: the module holds exactly the routines its code reaches" {
    var f = try buildShape(.sub);
    defer f.func.deinit();
    var linked = try linkSoft(&.{.{ "f", &f.func }});
    defer linked.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 3), linked.symbols.len);
    try testing.expectEqualStrings("f", linked.symbols[0].name);
    try testing.expect(linked.symbolOffset("__vulcan_subsf3") != null);
    try testing.expect(linked.symbolOffset("__vulcan_addsf3") != null);
    try testing.expectEqual(@as(usize, 0), linked.relocs.len);
}

test "soft floats: every routine compiles to integer-only code" {
    const roots: ir.softfloat.Set = .full;
    var funcs: [std.enums.values(ir.softfloat.Routine).len]Function = undefined;
    var count: usize = 0;
    defer for (funcs[0..count]) |*func| func.deinit();
    var module: link.Module = .{ .floats = .soft };
    defer module.deinit(testing.allocator);
    var it = roots.iterator();
    while (it.next()) |routine| {
        funcs[count] = try ir.softfloat.build(testing.allocator, routine);
        count += 1;
        try module.addFunction(testing.allocator, routine.symbol(), &funcs[count - 1]);
    }
    var linked = try link.compileModule(testing.allocator, &module);
    defer linked.deinit(testing.allocator);
    try testing.expectEqual(count, linked.symbols.len);
    try testing.expectEqual(@as(usize, 0), linked.relocs.len);
    try expectIntegerOnly(linked.code);
}

test "soft floats: hard is the default and gives the same words as before" {
    var hard_compiled: usize = 0;
    for (std.enums.values(Shape)) |shape| {
        var f = try buildShape(shape);
        defer f.func.deinit();
        var soft = try isel.compileFunction(testing.allocator, &f.func, .{ .floats = .soft });
        defer soft.deinit(testing.allocator);
        try expectIntegerOnly(soft.code);

        // The hard backend has no f32 select, sqrt, f64 conversion or u32 conversion yet.
        var default = isel.compileFunction(testing.allocator, &f.func, .{}) catch |err| {
            try testing.expectError(err, isel.compileFunction(testing.allocator, &f.func, .{ .floats = .hard }));
            continue;
        };
        defer default.deinit(testing.allocator);
        var hard = try isel.compileFunction(testing.allocator, &f.func, .{ .floats = .hard });
        defer hard.deinit(testing.allocator);
        try testing.expectEqualSlices(u32, default.code, hard.code);
        try testing.expect(!std.mem.eql(u32, default.code, soft.code));
        hard_compiled += 1;
    }
    try testing.expect(hard_compiled >= 10);

    var f = try buildShape(.call);
    defer f.func.deinit();
    var g = try buildCallee();
    defer g.func.deinit();
    var default_module: link.Module = .{};
    defer default_module.deinit(testing.allocator);
    var hard_module: link.Module = .{ .floats = .hard };
    defer hard_module.deinit(testing.allocator);
    for ([_]*link.Module{ &default_module, &hard_module }) |m| {
        try m.addFunction(testing.allocator, "f", &f.func);
        try m.addFunction(testing.allocator, "g", &g.func);
    }
    var default_linked = try link.compileModule(testing.allocator, &default_module);
    defer default_linked.deinit(testing.allocator);
    var hard_linked = try link.compileModule(testing.allocator, &hard_module);
    defer hard_linked.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, default_linked.code, hard_linked.code);
    try testing.expectEqual(@as(usize, 2), hard_linked.symbols.len);
}

test "soft floats: the hard compile of a float function does use F instructions" {
    // Without this the integer-only checks above could pass on a broken checker.
    var f = try buildShape(.add);
    defer f.func.deinit();
    var hard = try isel.compileFunction(testing.allocator, &f.func, .{});
    defer hard.deinit(testing.allocator);
    try testing.expect(firstFloatWord(hard.code) != null);
}

test "soft floats: unsupported float work fails the whole compile" {
    // f64 arithmetic: the routines cover f32 only.
    {
        var b = try Builder.init();
        defer b.func.deinit();
        const x = try b.param(b.f64_t);
        b.ret(try b.arith(.mul, x, x));
        try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &b.func, .{ .floats = .soft }));
    }
    // An f128 conversion from f32 would call __extendsftf2, which needs hardware floats.
    {
        var b = try Builder.init();
        defer b.func.deinit();
        const x = try b.param(b.f32_t);
        const q = try b.convert(try b.func.types.intern(.{ .float = .f128 }), x);
        b.ret(q);
        try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &b.func, .{ .floats = .soft }));
    }
    // A vector of f32.
    {
        var b = try Builder.init();
        defer b.func.deinit();
        const v4 = try b.func.types.intern(.{ .vector = .{ .len = 4, .elem = b.f32_t } });
        const x = try b.param(b.ptr_t);
        b.ret(try b.inst(v4, .{ .load = .{ .ptr = x } }));
        try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &b.func, .{ .floats = .soft }));
    }
    // A soft module has no object form yet.
    {
        var f = try buildShape(.add);
        defer f.func.deinit();
        var module = try softModule(&.{.{ "f", &f.func }});
        defer module.deinit(testing.allocator);
        try testing.expectError(error.Unsupported, object.writeModule(testing.allocator, &module));
    }
}
