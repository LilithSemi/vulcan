//! `icmp` on `<4 x f32>` and `<4 x i32>` operands and `select` on vectors, run on qemu-riscv64
//! with V and compared lane by lane with Zig. A compare gives all-ones or all-zeros per lane, and
//! a select takes `then` where that lane is set. A shape the RVV path does not lower returns
//! `error.Unsupported`.

const std = @import("std");
const ir = @import("vulcan-ir");
const isel = @import("../isel.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Type = ir.types.Type;
const CmpOp = ir.function.CmpOp;
const testing = std.testing;

fn vectorArgv(allocator: std.mem.Allocator, elf_path: []const u8) std.mem.Allocator.Error![]const []const u8 {
    return allocator.dupe([]const u8, &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", elf_path });
}

const qemu_vector = harness.Backend{ .name = "qemu-riscv64 rv64,v=true,vlen=128", .user_mode = true, .buildArgv = vectorArgv };

const Lane = enum { f32, i32, u32 };
const Output = enum { mask, select };

fn laneType(func: *Function, lane: Lane) !Type {
    return switch (lane) {
        .f32 => func.types.intern(.{ .float = .f32 }),
        .i32 => func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
        .u32 => func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } }),
    };
}

/// `main() i64`: load `a` and `b` as vectors, `icmp op a b`, then either the mask or
/// `select mask, a, b`, stored to memory. Returns the bits of lanes `first` and `first + 1`, the
/// second in the upper half. The lanes go through memory because the RVV path packs and extracts
/// only float lanes.
fn build(lane: Lane, op: CmpOp, a: [4]u32, b: [4]u32, output: Output, first: u32) !Function {
    var func = Function.init(testing.allocator);
    errdefer func.deinit();
    const elem = try laneType(&func, lane);
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const slot_t = try func.types.intern(.{ .array = .{ .len = 2, .elem = i64_t } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = elem } });
    const block = try func.appendBlock();
    var vectors: [2]Value = undefined;
    for (&vectors, [2][4]u32{ a, b }) |*v, lanes| {
        const slot = try func.appendInst(block, ptr_t, .{ .alloca = .{ .elem = slot_t } });
        const words: [2]u64 = @bitCast(lanes);
        for (words, 0..) |word, i| {
            const at = try func.appendInst(block, ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = slot, .imm = @intCast(8 * i) } });
            try func.appendStore(block, try func.appendInst(block, i64_t, .{ .iconst = @bitCast(word) }), at);
        }
        v.* = try func.appendInst(block, v4, .{ .load = .{ .ptr = slot } });
    }
    const mask = try func.appendInst(block, v4, .{ .icmp = .{ .op = op, .lhs = vectors[0], .rhs = vectors[1] } });
    const r = switch (output) {
        .mask => mask,
        .select => try func.appendInst(block, v4, .{ .select = .{ .cond = mask, .then = vectors[0], .@"else" = vectors[1] } }),
    };
    const out = try func.appendInst(block, ptr_t, .{ .alloca = .{ .elem = slot_t } });
    try func.appendStore(block, r, out);
    const at = try func.appendInst(block, ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = out, .imm = 4 * first } });
    const word = try func.appendInst(block, i64_t, .{ .load = .{ .ptr = at } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(word) });
    return func;
}

fn holds(comptime T: type, op: CmpOp, x: T, y: T) bool {
    return switch (op) {
        .eq => x == y,
        .ne => x != y,
        .lt => x < y,
        .le => x <= y,
        .gt => x > y,
        .ge => x >= y,
    };
}

fn laneHolds(lane: Lane, op: CmpOp, x: u32, y: u32) bool {
    return switch (lane) {
        .f32 => holds(f32, op, @bitCast(x), @bitCast(y)),
        .i32 => holds(i32, op, @bitCast(x), @bitCast(y)),
        .u32 => holds(u32, op, x, y),
    };
}

fn check(lane: Lane, a: [4]u32, b: [4]u32) !void {
    for ([_]CmpOp{ .eq, .ne, .lt, .le, .gt, .ge }) |op| {
        for ([_]Output{ .mask, .select }) |output| {
            for ([_]u32{ 0, 2 }) |first| {
                var func = try build(lane, op, a, b, output, first);
                defer func.deinit();
                const got: u64 = @bitCast(try harness.runFunc(testing.io, testing.allocator, &func, &.{}, qemu_vector));
                for (0..2) |i| {
                    const at = first + i;
                    const set = laneHolds(lane, op, a[at], b[at]);
                    const want: u32 = switch (output) {
                        .mask => if (set) 0xffff_ffff else 0,
                        .select => if (set) a[at] else b[at],
                    };
                    const have: u32 = @truncate(got >> @intCast(32 * i));
                    testing.expectEqual(want, have) catch |err| {
                        std.debug.print("{s} {s} {s} lane {d}\n", .{ @tagName(lane), @tagName(op), @tagName(output), at });
                        return err;
                    };
                }
            }
        }
    }
}

fn floatBits(lanes: [4]f32) [4]u32 {
    return @bitCast(lanes);
}

fn intBits(lanes: [4]i32) [4]u32 {
    return @bitCast(lanes);
}

test "vector compare: f32 lanes" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    try check(.f32, floatBits(.{ 1, 2, 3, -1 }), floatBits(.{ 2, 2, 1, -0.5 }));
    try check(.f32, floatBits(.{ nan, -0.0, inf, -inf }), floatBits(.{ 1, 0, inf, 1e30 }));
    try check(.f32, floatBits(.{ 1, nan, std.math.floatTrueMin(f32), -2.5 }), floatBits(.{ nan, nan, 0, -2.5 }));
}

test "vector compare: i32 lanes" {
    try check(.i32, intBits(.{ -1, 1, 0, std.math.minInt(i32) }), intBits(.{ 1, -1, 0, std.math.maxInt(i32) }));
}

test "vector compare: u32 lanes" {
    try check(.u32, intBits(.{ -1, 1, 0, std.math.minInt(i32) }), intBits(.{ 1, -1, 0, std.math.maxInt(i32) }));
}

test "vector compare: a scalar condition selects a whole vector" {
    for ([_]i64{ 0, 1 }) |c| {
        var func = Function.init(testing.allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const u32_t = try laneType(&func, .u32);
        const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
        const bool_t = try func.types.intern(.bool);
        const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
        const block = try func.appendBlock();
        const x = try func.appendBlockParam(block, i64_t);
        const zero = try func.appendInst(block, i64_t, .{ .iconst = 0 });
        const cond = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .ne, .lhs = x, .rhs = zero } });
        var vectors: [2]Value = undefined;
        for (&vectors, [2]f32{ 1.5, -3 }) |*v, base| {
            var fields: [4]Value = undefined;
            for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, f32_t, .{ .fconst = base + @as(f32, @floatFromInt(i)) });
            v.* = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
        }
        const r = try func.appendInst(block, v4, .{ .select = .{ .cond = cond, .then = vectors[0], .@"else" = vectors[1] } });
        const lane = try func.appendInst(block, f32_t, .{ .extract = .{ .aggregate = r, .index = 3 } });
        const bits = try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = lane } });
        func.setTerminator(block, .{ .ret = ir.function.Ret.one(try func.appendInst(block, i64_t, .{ .convert = .{ .value = bits } })) });
        const want: f32 = if (c != 0) 4.5 else 0;
        try testing.expectEqual(@as(i64, @as(u32, @bitCast(want))), try harness.runFunc(testing.io, testing.allocator, &func, &.{c}, qemu_vector));
    }
}

test "vector compare: shapes without an RVV lowering return Unsupported" {
    // The VPU path.
    var vpu = try build(.f32, .lt, floatBits(.{ 1, 2, 3, 4 }), floatBits(.{ 4, 3, 2, 1 }), .select, 0);
    defer vpu.deinit();
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &vpu, .{ .vpu = true }));

    // A <4 x f64> compare and select.
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const f64_t = try func.types.intern(.{ .float = .f64 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f64_t } });
    const block = try func.appendBlock();
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, f64_t, .{ .fconst = @floatFromInt(i) });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const mask = try func.appendInst(block, v4, .{ .icmp = .{ .op = .lt, .lhs = v, .rhs = v } });
    const r = try func.appendInst(block, v4, .{ .select = .{ .cond = mask, .then = v, .@"else" = v } });
    const lane = try func.appendInst(block, f64_t, .{ .extract = .{ .aggregate = r, .index = 0 } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(lane) });
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &func, .{}));
}

test "vector compare: an i32 lane pack and extract return Unsupported" {
    var func = Function.init(testing.allocator);
    defer func.deinit();
    const i32_t = try laneType(&func, .i32);
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const block = try func.appendBlock();
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*f, i| f.* = try func.appendInst(block, i32_t, .{ .iconst = @intCast(i) });
    const v = try func.appendInst(block, v4, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    const lane = try func.appendInst(block, i32_t, .{ .extract = .{ .aggregate = v, .index = 1 } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(lane) });
    try testing.expectError(error.Unsupported, isel.compileFunction(testing.allocator, &func, .{}));
}
