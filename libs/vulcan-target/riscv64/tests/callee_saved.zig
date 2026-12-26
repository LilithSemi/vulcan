//! The JIT keeps the callee-saved x8 (s0). A hand-written caller puts a sentinel in s0, calls a
//! Vulcan function that uses x8 as scratch, and returns `clobbered` when s0 changed. This runs on
//! qemu-riscv64.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Type = ir.types.Type;
const testing = std.testing;

const sentinel: u64 = 0x5eed_0000_c0ff_ee08;
const clobbered: i64 = -1;
const leaf_result = 77;
const max_params = 24;

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", elf_path });
}

const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true,vlen=128", .user_mode = true, .buildArgv = vectorArgv };

const Kind = enum { f32, f64, i64, ptr };

fn paramValue(index: usize) i64 {
    return 100 + 7 * @as(i64, @intCast(index));
}

fn foldWords(words: []const i64) i64 {
    var acc: i64 = 0;
    for (words) |w| acc = acc *% 31 +% w;
    return acc;
}

/// The caller, then `li a0, leaf_result; ret` as an indirect call target, then `callee`. A `.ptr`
/// argument is the address of that leaf, every other argument is `paramValue(i)`.
fn buildImage(allocator: std.mem.Allocator, kinds: []const Kind, callee: []const u32) ![]u32 {
    var words: std.ArrayList(u32) = .empty;
    errdefer words.deinit(allocator);
    var stack_count: usize = 0;
    var fa_count: usize = 0;
    var a_count: usize = 0;
    for (kinds) |kind| {
        if ((kind == .f32 or kind == .f64) and fa_count < 8) {
            fa_count += 1;
        } else if (a_count < 8) {
            a_count += 1;
        } else {
            stack_count += 1;
        }
    }
    const frame: i12 = @intCast(std.mem.alignForward(usize, stack_count * 8 + 16, 16));
    try words.append(allocator, encode.addi(.x2, .x2, -frame));
    try words.append(allocator, encode.sd(.x1, .x2, frame - 8));
    try words.append(allocator, encode.sd(.x8, .x2, frame - 16));
    try harness.loadImm64Into(allocator, &words, .x8, .x5, sentinel);
    const leaf_auipc = words.items.len;
    try words.append(allocator, encode.auipc(.x7, 0));
    try words.append(allocator, encode.addi(.x7, .x7, 0));

    fa_count = 0;
    a_count = 0;
    stack_count = 0;
    for (kinds, 0..) |kind, i| {
        const value = paramValue(i);
        const bits: u64 = switch (kind) {
            .f32 => @as(u32, @bitCast(@as(f32, @floatFromInt(value)))),
            .f64 => @bitCast(@as(f64, @floatFromInt(value))),
            .i64, .ptr => @bitCast(value),
        };
        if ((kind == .f32 or kind == .f64) and fa_count < 8) {
            try harness.loadImm64Into(allocator, &words, .x5, .x6, bits);
            const fa: encode.FReg = @fromBackingInt(@as(u5, @intCast(10 + fa_count)));
            try words.append(allocator, if (kind == .f64) encode.fmv_d_x(fa, .x5) else encode.fmv_w_x(fa, .x5));
            fa_count += 1;
        } else if (a_count < 8) {
            const a: encode.Reg = @fromBackingInt(@as(u5, @intCast(10 + a_count)));
            if (kind == .ptr) {
                try words.append(allocator, encode.addi(a, .x7, 0));
            } else {
                try harness.loadImm64Into(allocator, &words, a, .x5, bits);
            }
            a_count += 1;
        } else {
            if (kind == .ptr) {
                try words.append(allocator, encode.sd(.x7, .x2, @intCast(stack_count * 8)));
            } else {
                try harness.loadImm64Into(allocator, &words, .x5, .x6, bits);
                try words.append(allocator, encode.sd(.x5, .x2, @intCast(stack_count * 8)));
            }
            stack_count += 1;
        }
    }
    const call_index = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    try harness.loadImm64Into(allocator, &words, .x5, .x6, sentinel);
    try words.append(allocator, encode.xor_(.x6, .x8, .x5));
    try words.append(allocator, encode.beq(.x6, .x0, 8));
    try words.append(allocator, encode.addi(.x10, .x0, clobbered));
    try words.append(allocator, encode.ld(.x8, .x2, frame - 16));
    try words.append(allocator, encode.ld(.x1, .x2, frame - 8));
    try words.append(allocator, encode.addi(.x2, .x2, frame));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));

    const leaf_index = words.items.len;
    try words.append(allocator, encode.addi(.x10, .x0, leaf_result));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    words.items[leaf_auipc + 1] = encode.addi(.x7, .x7, @intCast((leaf_index - leaf_auipc) * 4));
    words.items[call_index] = encode.jal(.x1, @intCast((words.items.len - call_index) * 4));
    try words.appendSlice(allocator, callee);
    return words.toOwnedSlice(allocator);
}

fn typeOf(func: *Function, kind: Kind) !Type {
    return switch (kind) {
        .f32 => func.types.intern(.{ .float = .f32 }),
        .f64 => func.types.intern(.{ .float = .f64 }),
        .i64 => func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
        .ptr => func.types.ptrGlobal(),
    };
}

/// Calls the `.ptr` parameter with no arguments, then folds the other parameters in order and
/// the call result last.
fn buildIndirect(allocator: std.mem.Allocator, kinds: []const Kind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try typeOf(&func, .i64);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const block = try func.appendBlock();
    var params: [max_params]Value = undefined;
    var target: ?Value = null;
    for (kinds, 0..) |kind, i| {
        params[i] = try func.appendBlockParam(block, try typeOf(&func, kind));
        if (kind == .ptr) target = params[i];
    }
    const h = try func.appendCallIndirect(block, i64_t, target.?, &.{});
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, i64_t, .{ .iconst = 0 });
    for (kinds, 0..) |kind, i| {
        const v = switch (kind) {
            .ptr => continue,
            .i64 => params[i],
            .f32, .f64 => blk: {
                const word = try func.appendInst(block, i32_t, .{ .convert = .{ .value = params[i] } });
                break :blk try func.appendInst(block, i64_t, .{ .convert = .{ .value = word } });
            },
        };
        const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = v } });
    }
    const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
    acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = h } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

fn expectedIndirect(kinds: []const Kind) i64 {
    var values: [max_params + 1]i64 = undefined;
    var n: usize = 0;
    for (kinds, 0..) |kind, i| {
        if (kind == .ptr) continue;
        values[n] = paramValue(i);
        n += 1;
    }
    values[n] = leaf_result;
    return foldWords(values[0 .. n + 1]);
}

fn run(allocator: std.mem.Allocator, kinds: []const Kind, callee: []const u32, backend: harness.Backend) !i64 {
    const image = try buildImage(allocator, kinds, callee);
    defer allocator.free(image);
    return harness.runCode(testing.io, allocator, image, &.{}, backend);
}

fn checkIndirect(kinds: []const Kind) !void {
    const allocator = testing.allocator;
    var func = try buildIndirect(allocator, kinds);
    defer func.deinit();
    var compiled = try isel.compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);
    try testing.expectEqual(expectedIndirect(kinds), try run(allocator, kinds, compiled.code, harness.qemu_user));
}

test "callee saved: an indirect call keeps s0" {
    try checkIndirect(&.{.ptr});
}

test "callee saved: an indirect call with float stack args keeps s0" {
    const kinds = [_]Kind{
        .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32,
        .i64, .i64, .i64, .i64, .i64, .i64, .f32, .i64,
        .f32, .i64, .f64, .i64, .ptr,
    };
    try checkIndirect(&kinds);
}

test "callee saved: an indirect call with 12 f32 params keeps s0" {
    const kinds = @as([12]Kind, @splat(.f32)) ++ [_]Kind{.ptr};
    try checkIndirect(&kinds);
}

/// `main` keeps a vector live across a call to `helper`, so the vector goes to a stack slot whose
/// address is formed in x8.
fn buildVectorSpill(allocator: std.mem.Allocator) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, f32_t, .{ .fconst = @floatFromInt(i + 1) });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const h = try func.appendCall(block, i64_t, "helper", &.{});
    const sum = try func.appendInst(block, v4, .{ .arith = .{ .op = .add, .lhs = v, .rhs = v } });
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, i64_t, .{ .iconst = 0 });
    for (0..4) |lane| {
        const f = try func.appendInst(block, f32_t, .{ .extract = .{ .aggregate = sum, .index = @intCast(lane) } });
        const w = try func.appendInst(block, i32_t, .{ .convert = .{ .value = f } });
        const x = try func.appendInst(block, i64_t, .{ .convert = .{ .value = w } });
        const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = x } });
    }
    const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
    acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = h } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

fn buildHelper(allocator: std.mem.Allocator) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const block = try func.appendBlock();
    const v = try func.appendInst(block, i64_t, .{ .iconst = leaf_result });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(v) });
    return func;
}

test "callee saved: a vector spill keeps s0" {
    const allocator = testing.allocator;
    var main = try buildVectorSpill(allocator);
    defer main.deinit();
    var helper = try buildHelper(allocator);
    defer helper.deinit();
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "main", &main);
    try module.addFunction(allocator, "helper", &helper);
    var linked = try link.compileModule(allocator, &module);
    defer linked.deinit(allocator);
    try testing.expectEqual(foldWords(&.{ 2, 4, 6, 8, leaf_result }), try run(allocator, &.{}, linked.code, qemu_vector));
}

test "callee saved: a function without x8 has no s0 save" {
    const allocator = testing.allocator;
    var helper = try buildHelper(allocator);
    defer helper.deinit();
    var compiled = try isel.compileFunction(allocator, &helper, .{});
    defer compiled.deinit(allocator);
    for (compiled.code) |word| {
        const store = word & 0x7F == 0x23;
        try testing.expect(!(store and (word >> 20) & 0x1F == 8));
    }
}
