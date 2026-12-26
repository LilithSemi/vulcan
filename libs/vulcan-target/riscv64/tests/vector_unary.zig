//! `sqrt`, `floor`, `ceil`, `trunc` and `nearest` on a `<4 x f32>`, run on qemu-riscv64 with V
//! and compared lane by lane with Zig. A NaN lane only has to be a NaN.

const std = @import("std");
const ir = @import("vulcan-ir");
const isel = @import("../isel.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const UnaryOp = ir.function.UnaryOp;
const testing = std.testing;

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", elf_path });
}

const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true,vlen=128", .user_mode = true, .buildArgv = vectorArgv };

/// `main() i64`: `op` on a vector of `lanes`, then the bits of lanes `first` and `first + 1`, the
/// second in the upper half.
fn build(op: UnaryOp, lanes: [4]f32, first: u32) !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const block = try func.appendBlock();
    var fields: [4]Value = undefined;
    for (&fields, lanes) |*f, lane| f.* = try func.appendInst(block, f32_t, .{ .fconst = lane });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const r = try func.appendInst(block, v4, .{ .unary = .{ .op = op, .value = v } });
    var words: [2]Value = undefined;
    for (&words, 0..) |*w, i| {
        const f = try func.appendInst(block, f32_t, .{ .extract = .{ .aggregate = r, .index = first + @as(u32, @intCast(i)) } });
        const bits = try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = f } });
        w.* = try func.appendInst(block, i64_t, .{ .convert = .{ .value = bits } });
    }
    const high = try func.appendInst(block, i64_t, .{ .arith_imm = .{ .op = .shl, .lhs = words[1], .imm = 32 } });
    const both = try func.appendInst(block, i64_t, .{ .arith = .{ .op = .bit_or, .lhs = words[0], .rhs = high } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(both) });
    return func;
}

/// Round to nearest, ties to even, which is what the default float mode does to `|x| + 2^23`.
fn nearestEven(x: f32) f32 {
    const big: f32 = 8388608.0;
    if (!(@abs(x) < big)) return x;
    return std.math.copysign((@abs(x) + big) - big, x);
}

fn reference(op: UnaryOp, x: f32) f32 {
    return switch (op) {
        .sqrt => @sqrt(x),
        .floor => @floor(x),
        .ceil => @ceil(x),
        .trunc => @trunc(x),
        .nearest => nearestEven(x),
        .reinterpret => unreachable,
    };
}

const edges = [_]f32{
    0.0,                    -0.0,              std.math.floatTrueMin(f32), -std.math.floatTrueMin(f32),
    std.math.floatMin(f32), 0.5,               -0.5,                       1.5,
    2.5,                    -2.5,              -1.5,                       0.49999997,
    8388608.0,              8388607.5,         -8388607.5,                 1e30,
    -1e30,                  std.math.inf(f32), -std.math.inf(f32),         std.math.nan(f32),
    4.0,                    2.0,               -1.0,                       16777215.0,
};

fn check(op: UnaryOp) !void {
    var chunk: usize = 0;
    while (chunk < edges.len) : (chunk += 4) {
        const lanes = edges[chunk..][0..4].*;
        for ([_]u32{ 0, 2 }) |first| {
            var func = try build(op, lanes, first);
            defer func.deinit();
            const got: u64 = @bitCast(try harness.runFunc(testing.io, testing.allocator, &func, &.{}, qemu_vector));
            for (0..2) |i| {
                const x = lanes[first + i];
                const want = reference(op, x);
                const bits: u32 = @truncate(got >> @intCast(32 * i));
                const have: f32 = @bitCast(bits);
                if (std.math.isNan(want) and std.math.isNan(have)) continue;
                testing.expectEqual(@as(u32, @bitCast(want)), bits) catch |err| {
                    std.debug.print("{s}({e}) = {e}, want {e}\n", .{ @tagName(op), x, have, want });
                    return err;
                };
            }
        }
    }
}

test "vector unary: sqrt" {
    try check(.sqrt);
}

test "vector unary: floor" {
    try check(.floor);
}

test "vector unary: ceil" {
    try check(.ceil);
}

test "vector unary: trunc" {
    try check(.trunc);
}

test "vector unary: nearest" {
    try check(.nearest);
}

test "vector unary: the vpu path and a vector reinterpret return Unsupported" {
    var b = try build(.sqrt, .{ 1, 2, 3, 4 }, 0);
    defer b.deinit();
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &b, .{ .vpu = true }));

    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const vi4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const block = try func.appendBlock();
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, f32_t, .{ .fconst = @floatFromInt(i) });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const r = try func.appendInst(block, vi4, .{ .unary = .{ .op = .reinterpret, .value = v } });
    const lane = try func.appendInst(block, i32_t, .{ .extract = .{ .aggregate = r, .index = 0 } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(lane) });
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &func, .{}));
}
