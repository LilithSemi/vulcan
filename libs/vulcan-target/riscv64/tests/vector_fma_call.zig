//! A `<4 x f32>` multiply and the subtract that reads it, after a call. All vector values spill
//! over the call, so the allocator reloads the factor at the multiply and the subtrahend at the
//! subtract. The subtrahend reload can take the register of the factor, which dies at the
//! multiply. A fused `vfmsac` at the subtract then reads the wrong factor. This runs on
//! qemu-riscv64 with V.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const testing = std.testing;

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", elf_path });
}

const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true,vlen=128", .user_mode = true, .buildArgv = vectorArgv };

const factor: f32 = 1.5;
const subtrahend: f32 = 0.25;
const lanes = [4]f32{ 1, 2, 3, 4 };

fn splat(func: *Function, block: ir.function.Block, ty: ir.types.Type, elem: ir.types.Type, x: f32) !Value {
    const f = try func.appendInst(block, elem, .{ .fconst = x });
    return func.appendInst(block, ty, .{ .struct_new = .{ .fields = try func.internValueList(&.{ f, f, f, f }) } });
}

/// `main() i64`: `factor * lanes - subtrahend` after a call to `helper`, with the lane bits folded.
fn buildMain() !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    const a = try splat(&func, block, v4, f32_t, factor);
    const c = try splat(&func, block, v4, f32_t, subtrahend);
    _ = try func.appendCall(block, i64_t, "helper", &.{});
    var fields: [4]Value = undefined;
    for (&fields, lanes) |*f, x| f.* = try func.appendInst(block, f32_t, .{ .fconst = x });
    const b = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const m = try func.appendInst(block, v4, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    const r = try func.appendInst(block, v4, .{ .arith = .{ .op = .sub, .lhs = m, .rhs = c } });
    const base = try func.appendInst(block, i64_t, .{ .iconst = 31 });
    var acc = try func.appendInst(block, i64_t, .{ .iconst = 0 });
    for (0..4) |lane| {
        const f = try func.appendInst(block, f32_t, .{ .extract = .{ .aggregate = r, .index = @intCast(lane) } });
        const bits = try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = f } });
        const x = try func.appendInst(block, i64_t, .{ .convert = .{ .value = bits } });
        const scaled = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = base } });
        acc = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = x } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

fn expected() i64 {
    var acc: i64 = 0;
    for (lanes) |x| {
        const bits: u32 = @bitCast(factor * x - subtrahend);
        acc = acc *% 31 +% bits;
    }
    return acc;
}

test "vector fma: a product after a call reads its own factor" {
    const allocator = testing.allocator;
    var func = try buildMain();
    defer func.deinit();
    var compiled = try isel.compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    try words.append(allocator, encode.addi(.x2, .x2, -16));
    try words.append(allocator, encode.sd(.x1, .x2, 8));
    const call_at = words.items.len;
    try words.append(allocator, encode.jal(.x1, 0));
    try words.append(allocator, encode.ld(.x1, .x2, 8));
    try words.append(allocator, encode.addi(.x2, .x2, 16));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    const helper_at = words.items.len;
    try words.append(allocator, encode.addi(.x10, .x0, 0));
    try words.append(allocator, encode.jalr(.x0, .x1, 0));
    const main_at = words.items.len;
    try words.appendSlice(allocator, compiled.code);

    words.items[call_at] = encode.jal(.x1, @intCast((main_at - call_at) * 4));
    for (compiled.relocs) |r| {
        try testing.expectEqualStrings("helper", r.symbol);
        const at = main_at + r.offset;
        words.items[at] = encode.jal(.x1, @intCast((@as(i64, @intCast(helper_at)) - @as(i64, @intCast(at))) * 4));
    }
    try testing.expectEqual(expected(), try harness.runCode(testing.io, allocator, words.items, &.{}, qemu_vector));
}
