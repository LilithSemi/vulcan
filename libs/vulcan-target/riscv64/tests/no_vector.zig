//! `ModelCaps.vectors = false`, for a host with no V extension. A function with a vector value
//! returns `error.Unsupported`, and a scalar function compiles as before and runs on a
//! qemu-riscv64 CPU with V off. With `vectors = true` the same vector functions run on a CPU with V.

const std = @import("std");
const ir = @import("vulcan-ir");
const mm = @import("vulcan-opt").microarch;
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Type = ir.types.Type;
const testing = std.testing;

fn noVectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=false", elf_path });
}

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true", elf_path });
}

/// rv64gc: an RVV instruction raises an illegal-instruction trap.
const qemu_no_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=false", .user_mode = true, .buildArgv = noVectorArgv };
const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true", .user_mode = true, .buildArgv = vectorArgv };

/// Whether `word` is in the OP-V space (vsetvli and vector arithmetic) or is a vector load or
/// store (LOAD-FP or STORE-FP with a vector width).
fn isRvvWord(word: u32) bool {
    const major = word & 0x7F;
    if (major == 0x57) return true;
    if (major != 0x07 and major != 0x27) return false;
    return switch ((word >> 12) & 7) {
        0, 5, 6, 7 => true,
        else => false,
    };
}

fn countRvv(code: []const u32) usize {
    var n: usize = 0;
    for (code) |word| n += @intFromBool(isRvvWord(word));
    return n;
}

const Builder = struct {
    func: Function,
    block: ir.function.Block,
    f32_t: Type,
    i32_t: Type,
    i64_t: Type,
    bool_t: Type,
    ptr_t: Type,
    v4: Type,

    fn init() !Builder {
        var func = Function.init(testing.allocator);
        errdefer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        return .{
            .block = try func.appendBlock(),
            .f32_t = f32_t,
            .i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
            .i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
            .bool_t = try func.types.intern(.bool),
            .ptr_t = try func.types.ptrGlobal(),
            .v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } }),
            .func = func,
        };
    }

    fn inst(b: *Builder, ty: Type, op: ir.function.Opcode) !Value {
        return b.func.appendInst(b.block, ty, op);
    }

    fn iconst(b: *Builder, v: i64) !Value {
        return b.inst(b.i64_t, .{ .iconst = v });
    }

    fn vector(b: *Builder, lanes: [4]f32) !Value {
        var fields: [4]Value = undefined;
        for (&fields, lanes) |*f, lane| f.* = try b.inst(b.f32_t, .{ .fconst = lane });
        return b.inst(b.v4, .{ .struct_new = .{ .fields = try b.func.internValueList(&fields) } });
    }

    fn add(b: *Builder, lhs: Value, rhs: Value) !Value {
        return b.inst(b.func.valueType(lhs), .{ .arith = .{ .op = .add, .lhs = lhs, .rhs = rhs } });
    }

    /// `acc * 31 + word`.
    fn fold(b: *Builder, acc: Value, word: Value) !Value {
        const scaled = try b.inst(b.i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = try b.iconst(31) } });
        return b.add(scaled, word);
    }

    /// Fold the four lanes of `v` into `acc`, each lane converted to an integer.
    fn foldLanes(b: *Builder, acc: Value, v: Value) !Value {
        var out = acc;
        for (0..4) |lane| {
            const f = try b.inst(b.f32_t, .{ .extract = .{ .aggregate = v, .index = @intCast(lane) } });
            const w = try b.inst(b.i32_t, .{ .convert = .{ .value = f } });
            out = try b.fold(out, try b.inst(b.i64_t, .{ .convert = .{ .value = w } }));
        }
        return out;
    }

    fn ret(b: *Builder, v: Value) void {
        b.func.setTerminator(b.block, .{ .ret = ir.function.Ret.one(v) });
    }
};

fn foldWords(words: []const i64) i64 {
    var acc: i64 = 0;
    for (words) |w| acc = acc *% 31 +% w;
    return acc;
}

const helper_result = 77;

const Shape = enum { scalar, add, splat, memory, spill, edge, select };

/// `main()` for `shape`, returning a fold of its results.
fn buildShape(shape: Shape) !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    const zero = try b.iconst(0);
    const result = switch (shape) {
        .scalar => blk: {
            const x = try b.inst(b.f32_t, .{ .fconst = 2.5 });
            const y = try b.inst(b.f32_t, .{ .fconst = 4.5 });
            const w = try b.inst(b.i32_t, .{ .convert = .{ .value = try b.add(x, y) } });
            break :blk try b.fold(zero, try b.inst(b.i64_t, .{ .convert = .{ .value = w } }));
        },
        .add => try b.foldLanes(zero, try b.add(try b.vector(.{ 1, 2, 3, 4 }), try b.vector(.{ 10, 20, 30, 40 }))),
        .splat => blk: {
            const s = try b.inst(b.f32_t, .{ .fconst = 5 });
            const v = try b.inst(b.v4, .{ .splat = .{ .scalar = s } });
            break :blk try b.foldLanes(zero, try b.add(v, try b.vector(.{ 1, 2, 3, 4 })));
        },
        .memory => blk: {
            const slot_t = try b.func.types.intern(.{ .array = .{ .len = 2, .elem = b.i64_t } });
            const in = try b.inst(b.ptr_t, .{ .alloca = .{ .elem = slot_t } });
            const out = try b.inst(b.ptr_t, .{ .alloca = .{ .elem = slot_t } });
            try b.func.appendStore(b.block, try b.vector(.{ 1, 2, 3, 4 }), in);
            const loaded = try b.inst(b.v4, .{ .load = .{ .ptr = in } });
            try b.func.appendStore(b.block, try b.add(loaded, loaded), out);
            const high = try b.inst(b.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = out, .imm = 8 } });
            const lo = try b.inst(b.i64_t, .{ .load = .{ .ptr = out } });
            const hi = try b.inst(b.i64_t, .{ .load = .{ .ptr = high } });
            break :blk try b.fold(try b.fold(zero, lo), hi);
        },
        .spill => blk: {
            const v = try b.vector(.{ 1, 2, 3, 4 });
            const h = try b.func.appendCall(b.block, b.i64_t, "helper", &.{});
            break :blk try b.fold(try b.foldLanes(zero, try b.add(v, v)), h);
        },
        .edge => blk: {
            const va = try b.vector(.{ 1, 2, 3, 4 });
            const vb = try b.vector(.{ 10, 20, 30, 40 });
            const next = try b.func.appendBlock();
            try b.func.setJump(b.block, next, &.{ vb, va });
            b.block = next;
            const x = try b.func.appendBlockParam(next, b.v4);
            const y = try b.func.appendBlockParam(next, b.v4);
            const acc = try b.foldLanes(try b.iconst(0), x);
            break :blk try b.foldLanes(acc, y);
        },
        .select => blk: {
            const cond = try b.inst(b.bool_t, .{ .icmp = .{ .op = .lt, .lhs = zero, .rhs = try b.iconst(1) } });
            const va = try b.vector(.{ 1, 2, 3, 4 });
            const vb = try b.vector(.{ 10, 20, 30, 40 });
            const v = try b.inst(b.v4, .{ .select = .{ .cond = cond, .then = va, .@"else" = vb } });
            break :blk try b.foldLanes(zero, v);
        },
    };
    b.ret(result);
    return b;
}

fn expected(shape: Shape) i64 {
    return switch (shape) {
        .scalar => foldWords(&.{7}),
        .add => foldWords(&.{ 11, 22, 33, 44 }),
        .splat => foldWords(&.{ 6, 7, 8, 9 }),
        .memory => blk: {
            const lanes = [4]f32{ 2, 4, 6, 8 };
            const bits: [4]u64 = .{ @as(u32, @bitCast(lanes[0])), @as(u32, @bitCast(lanes[1])), @as(u32, @bitCast(lanes[2])), @as(u32, @bitCast(lanes[3])) };
            break :blk foldWords(&.{ @bitCast(bits[0] | bits[1] << 32), @bitCast(bits[2] | bits[3] << 32) });
        },
        .spill => foldWords(&.{ 2, 4, 6, 8, helper_result }),
        .edge => foldWords(&.{ 10, 20, 30, 40, 1, 2, 3, 4 }),
        .select => foldWords(&.{ 1, 2, 3, 4 }),
    };
}

fn buildHelper() !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const block = try func.appendBlock();
    const v = try func.appendInst(block, i64_t, .{ .iconst = helper_result });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(v) });
    return func;
}

const Built = struct {
    main: Builder,
    helper: Function,
    module: link.Module,

    fn deinit(self: *Built) void {
        self.module.deinit(testing.allocator);
        self.helper.deinit();
        self.main.func.deinit();
    }
};

/// Fills `out` in place, because the module borrows the functions.
fn build(out: *Built, shape: Shape, vectors: bool) !void {
    out.main = try buildShape(shape);
    errdefer out.main.func.deinit();
    out.helper = try buildHelper();
    errdefer out.helper.deinit();
    out.module = .{ .vectors = vectors };
    errdefer out.module.deinit(testing.allocator);
    try out.module.addFunction(testing.allocator, "main", &out.main.func);
    if (shape == .spill) try out.module.addFunction(testing.allocator, "helper", &out.helper);
}

fn expectRejected(shape: Shape) !void {
    var built: Built = undefined;
    try build(&built, shape, false);
    defer built.deinit();
    try testing.expectError(error.Unsupported, link.compileModule(testing.allocator, &built.module));
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &built.main.func, .{ .vectors = false }));
}

fn expectRuns(shape: Shape, vectors: bool, backend: harness.Backend) !void {
    var built: Built = undefined;
    try build(&built, shape, vectors);
    defer built.deinit();
    try testing.expectEqual(expected(shape), try harness.runModule(testing.io, testing.allocator, &built.module, &.{}, backend));
}

fn checkVectorShape(shape: Shape) !void {
    try expectRejected(shape);
    try expectRuns(shape, true, qemu_vector);
}

test "no vector: the qemu CPU without V traps on an RVV instruction" {
    const code = [_]u32{ encode.vsetivli(.x0, 4, 0xD0), encode.addi(.x10, .x0, 7), encode.jalr(.x0, .x1, 0) };
    if (harness.runCode(testing.io, testing.allocator, &code, &.{}, qemu_no_vector)) |_| return error.TestUnexpectedResult else |err| if (err != error.BackendFailed) return err;
    try testing.expectEqual(@as(i64, 7), try harness.runCode(testing.io, testing.allocator, &code, &.{}, qemu_vector));
}

test "no vector: a scalar f32 function compiles and runs with vectors off" {
    try expectRuns(.scalar, false, qemu_no_vector);
}

test "no vector: a scalar function gives the same words with vectors on and off" {
    var b = try buildShape(.scalar);
    defer b.func.deinit();
    var on = try isel.compileFunction(testing.allocator, &b.func, .{});
    defer on.deinit(testing.allocator);
    var off = try isel.compileFunction(testing.allocator, &b.func, .{ .vectors = false });
    defer off.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, on.code, off.code);
    try testing.expectEqual(@as(usize, 0), countRvv(off.code));
}

test "no vector: a <4 x f32> add" {
    try checkVectorShape(.add);
}

test "no vector: a splat" {
    try checkVectorShape(.splat);
}

test "no vector: a vector load and store" {
    try checkVectorShape(.memory);
}

test "no vector: a vector live across a call" {
    try checkVectorShape(.spill);
}

test "no vector: vector block params on a jump edge" {
    try checkVectorShape(.edge);
}

test "no vector: a vector select" {
    try checkVectorShape(.select);
}

test "no vector: vectors on emits RVV words for a vector function" {
    var b = try buildShape(.add);
    defer b.func.deinit();
    var on = try isel.compileFunction(testing.allocator, &b.func, .{});
    defer on.deinit(testing.allocator);
    try testing.expect(countRvv(on.code) > 0);
}

test "no vector: the vpu path ignores vectors" {
    // The VPU has 8 lanes.
    var b = try Builder.init();
    defer b.func.deinit();
    const v8 = try b.func.types.intern(.{ .vector = .{ .len = 8, .elem = b.f32_t } });
    var fields: [8]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try b.inst(b.f32_t, .{ .fconst = @floatFromInt(i) });
    const v = try b.inst(v8, .{ .struct_new = .{ .fields = try b.func.internValueList(&fields) } });
    const sum = try b.add(v, v);
    const lane = try b.inst(b.f32_t, .{ .extract = .{ .aggregate = sum, .index = 3 } });
    const w = try b.inst(b.i32_t, .{ .convert = .{ .value = lane } });
    b.ret(try b.inst(b.i64_t, .{ .convert = .{ .value = w } }));
    var on = try isel.compileFunction(testing.allocator, &b.func, .{ .vpu = true });
    defer on.deinit(testing.allocator);
    var off = try isel.compileFunction(testing.allocator, &b.func, .{ .vpu = true, .vectors = false });
    defer off.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, on.code, off.code);
}

test "no vector: a model takes vectors from its V feature" {
    try testing.expect(!isel.capsForModel(mm.modelFor(.@"river-rc1.f")).vectors);
    try testing.expect(!isel.capsForModel(mm.modelFor(.@"et-soc")).vectors);
    try testing.expect(isel.capsForModel(mm.modelFor(.@"et-soc")).vpu);
}

// A vector entry param, placed by a hand-written caller as `vector_params.zig` does.
fn buildParamCallee() !Builder {
    var b = try Builder.init();
    errdefer b.func.deinit();
    const v = try b.func.appendBlockParam(b.block, b.v4);
    b.ret(try b.foldLanes(try b.iconst(0), v));
    return b;
}

fn laneBits(lane: usize) u64 {
    return @as(u32, @bitCast(@as(f32, @floatFromInt(lane + 3))));
}

test "no vector: a vector entry param" {
    var b = try buildParamCallee();
    defer b.func.deinit();
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &b.func, .{ .vectors = false }));
    var module: link.Module = .{ .vectors = false };
    defer module.deinit(testing.allocator);
    try module.addFunction(testing.allocator, "callee", &b.func);
    try testing.expectError(error.Unsupported, link.compileModule(testing.allocator, &module));

    module.vectors = true;
    var linked = try link.compileModule(testing.allocator, &module);
    defer linked.deinit(testing.allocator);
    const a = testing.allocator;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    try words.append(a, encode.addi(.x2, .x2, -16));
    try words.append(a, encode.sd(.x1, .x2, 8));
    try harness.loadImm64Into(a, &words, .x10, .x5, laneBits(0) | laneBits(1) << 32);
    try harness.loadImm64Into(a, &words, .x11, .x5, laneBits(2) | laneBits(3) << 32);
    const call_index = words.items.len;
    try words.append(a, encode.jal(.x1, 0));
    try words.append(a, encode.ld(.x1, .x2, 8));
    try words.append(a, encode.addi(.x2, .x2, 16));
    try words.append(a, encode.jalr(.x0, .x1, 0));
    words.items[call_index] = encode.jal(.x1, @intCast((words.items.len - call_index) * 4));
    try words.appendSlice(a, linked.code);
    const got = try harness.runCode(testing.io, a, words.items, &.{}, qemu_vector);
    try testing.expectEqual(foldWords(&.{ 3, 4, 5, 6 }), got);
}
