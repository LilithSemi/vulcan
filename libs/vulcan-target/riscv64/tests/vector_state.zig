//! A callee can change vtype and vl, so a vector function sets them again after each call. A
//! hand-written callee runs `vsetivli x0, 16, e8, m1` before it returns, and the Vulcan caller
//! then uses a vector that lived across the call. This runs on qemu-riscv64 with V.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const testing = std.testing;

const helper_result = 77;

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", elf_path });
}

const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true,vlen=128", .user_mode = true, .buildArgv = vectorArgv };

const Call = enum { direct, indirect };

/// `main(p: ptr) i64`: a vector lives across a call to `helper` (or to `p`), then its doubled
/// lanes and the call result are folded.
fn buildMain(call: Call) !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    const p = try func.appendBlockParam(block, try func.types.ptrGlobal());
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, f32_t, .{ .fconst = @floatFromInt(i + 1) });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const h = switch (call) {
        .direct => try func.appendCall(block, i64_t, "helper", &.{}),
        .indirect => try func.appendCallIndirect(block, i64_t, p, &.{}),
    };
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

fn expected() i64 {
    var acc: i64 = 0;
    for ([_]i64{ 2, 4, 6, 8, helper_result }) |w| acc = acc *% 31 +% w;
    return acc;
}

/// A caller that passes the helper address in a0, the helper, then `main`.
fn run(call: Call) !i64 {
    const allocator = testing.allocator;
    var func = try buildMain(call);
    defer func.deinit();
    var compiled = try isel.compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    try words.append(allocator, encode.addi(.x2, .x2, -16));
    try words.append(allocator, encode.sd(.x1, .x2, 8));
    const auipc_at = words.items.len;
    try words.append(allocator, encode.auipc(.x10, 0));
    try words.append(allocator, encode.addi(.x10, .x10, 0));
    const call_at = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    try words.append(allocator, encode.ld(.x1, .x2, 8));
    try words.append(allocator, encode.addi(.x2, .x2, 16));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    const helper_at = words.items.len;
    // e8, m1, ta, ma.
    try words.append(allocator, encode.vsetivli(.x0, 16, 0xC0));
    try words.append(allocator, encode.addi(.x10, .x0, helper_result));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    const main_at = words.items.len;
    try words.appendSlice(allocator, compiled.code);

    words.items[auipc_at + 1] = encode.addi(.x10, .x10, @intCast((helper_at - auipc_at) * 4));
    words.items[call_at] = encode.jal(.x1, @intCast((main_at - call_at) * 4));
    for (compiled.relocs) |r| {
        try testing.expectEqualStrings("helper", r.symbol);
        const at = main_at + r.offset;
        words.items[at] = encode.jal(.x1, @intCast((@as(i64, @intCast(helper_at)) - @as(i64, @intCast(at))) * 4));
    }
    return harness.runCode(testing.io, allocator, words.items, &.{}, qemu_vector);
}

test "vector state: a direct call that changes vtype" {
    try testing.expectEqual(expected(), try run(.direct));
}

test "vector state: an indirect call that changes vtype" {
    try testing.expectEqual(expected(), try run(.indirect));
}

test "vector state: a scalar function sets no vtype after a call" {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const block = try func.appendBlock();
    const h = try func.appendCall(block, i64_t, "helper", &.{});
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(h) });
    var compiled = try isel.compileFunction(testing.allocator, &func, .{});
    defer compiled.deinit(testing.allocator);
    for (compiled.code) |word| try testing.expect(word & 0x7F != 0x57);
}
