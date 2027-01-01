//! Native execution tests for NEON byte-lane arithmetic, immediate vector shifts, vector
//! int/float converts and vector reinterprets. Each test builds a tiny function, runs the
//! generated code on the host and compares every lane with a plain Zig loop. Each test also
//! looks for the expected instruction in the output, so a silent fall back to other code
//! cannot pass.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("vulcan-ir");
const isel = @import("../isel.zig");
const jit = @import("../jit.zig");
const encode = @import("../encode.zig");

const Function = ir.function.Function;

const Lane = enum { u8, i8, u32, i32, f32 };

fn laneType(func: *Function, lane: Lane) !ir.types.Type {
    return switch (lane) {
        .u8 => func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } }),
        .i8 => func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } }),
        .u32 => func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } }),
        .i32 => func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
        .f32 => func.types.intern(.{ .float = .f32 }),
    };
}

fn vectorType(func: *Function, lane: Lane) !ir.types.Type {
    const len: u32 = switch (lane) {
        .u8, .i8 => 16,
        else => 4,
    };
    return func.types.intern(.{ .vector = .{ .len = len, .elem = try laneType(func, lane) } });
}

/// `out = a op b` on whole vectors loaded from memory.
fn binaryFunc(allocator: std.mem.Allocator, lane: Lane, op: ir.function.BinOp) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const vec_t = try vectorType(&func, lane);
    const entry = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const a_ptr = try func.appendBlockParam(entry, ptr_t);
    const b_ptr = try func.appendBlockParam(entry, ptr_t);
    const a = try func.appendInst(entry, vec_t, .{ .load = .{ .ptr = a_ptr } });
    const b = try func.appendInst(entry, vec_t, .{ .load = .{ .ptr = b_ptr } });
    const r = try func.appendInst(entry, vec_t, .{ .arith = .{ .op = op, .lhs = a, .rhs = b } });
    try func.appendStore(entry, r, out);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });
    return func;
}

/// `out = a op splat(amount)` where `amount` is a constant.
fn shiftFunc(allocator: std.mem.Allocator, lane: Lane, op: ir.function.BinOp, amount: i64) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const vec_t = try vectorType(&func, lane);
    const entry = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const a_ptr = try func.appendBlockParam(entry, ptr_t);
    const a = try func.appendInst(entry, vec_t, .{ .load = .{ .ptr = a_ptr } });
    const count = try func.appendInst(entry, try laneType(&func, lane), .{ .iconst = amount });
    const splat = try func.appendSplat(entry, vec_t, count);
    const r = try func.appendInst(entry, vec_t, .{ .arith = .{ .op = op, .lhs = a, .rhs = splat } });
    try func.appendStore(entry, r, out);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });
    return func;
}

/// `out = convert(a)` from one vector lane type to another.
fn convertFunc(allocator: std.mem.Allocator, from: Lane, to: Lane) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const from_t = try vectorType(&func, from);
    const to_t = try vectorType(&func, to);
    const entry = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const a_ptr = try func.appendBlockParam(entry, ptr_t);
    const a = try func.appendInst(entry, from_t, .{ .load = .{ .ptr = a_ptr } });
    const r = try func.appendInst(entry, to_t, .{ .convert = .{ .value = a } });
    try func.appendStore(entry, r, out);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });
    return func;
}

fn hasWord(code: []const u32, word: u32, mask: u32) bool {
    for (code) |w| if (w & mask == word & mask) return true;
    return false;
}

const three_reg_mask: u32 = ~@as(u32, 0x001F03FF);
const two_reg_mask: u32 = ~@as(u32, 0x000003FF);
const x0: encode.Reg = .x0;

fn run3(code: []const u32, out: *[16]u8, a: *const [16]u8, b: *const [16]u8) !void {
    var buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(code));
    defer buf.deinit();
    const f: *const fn (*[16]u8, *const [16]u8, *const [16]u8) callconv(.c) void = @ptrCast(buf.memory.ptr);
    f(out, a, b);
}

fn run2(code: []const u32, out: *[16]u8, a: *const [16]u8) !void {
    var buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(code));
    defer buf.deinit();
    const f: *const fn (*[16]u8, *const [16]u8) callconv(.c) void = @ptrCast(buf.memory.ptr);
    f(out, a);
}

const edge_bytes = [_]u8{ 0x00, 0x01, 0x7f, 0x80, 0x81, 0xfe, 0xff, 0x55, 0xaa, 0x0f, 0xf0, 0x10, 0x20, 0x40, 0x03, 0xc0 };

/// Inputs that cover every byte lane with edge values, rotated so each lane sees each edge.
fn byteInputs(rand: std.Random, round: usize) [16]u8 {
    var v: [16]u8 align(16) = undefined;
    if (round < edge_bytes.len) {
        for (&v, 0..) |*b, lane| b.* = edge_bytes[(lane + round) % edge_bytes.len];
    } else rand.bytes(&v);
    return v;
}

test "neon bytes: add, sub, and, or, xor act on all sixteen lanes of u8 and i8 vectors" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xb17e);
    const rand = prng.random();
    inline for (.{ Lane.u8, Lane.i8 }) |lane| {
        inline for (.{ ir.function.BinOp.add, .sub, .bit_and, .bit_or, .bit_xor }) |op| {
            var func = try binaryFunc(allocator, lane, op);
            defer func.deinit();
            const code = try isel.selectFunction(allocator, &func);
            defer allocator.free(code);
            const want_word = switch (op) {
                .add => encode.addVecI8(x0, x0, x0),
                .sub => encode.subVecI8(x0, x0, x0),
                .bit_and => encode.andVec(x0, x0, x0),
                .bit_or => encode.orrVec(x0, x0, x0),
                else => encode.eorVec(x0, x0, x0),
            };
            try std.testing.expect(hasWord(code, want_word, three_reg_mask));

            for (0..64) |round| {
                const a: [16]u8 align(16) = byteInputs(rand, round);
                const b: [16]u8 align(16) = byteInputs(rand, round / 3 + 5);
                var got: [16]u8 align(16) = undefined;
                try run3(code, &got, &a, &b);
                for (0..16) |i| {
                    const want: u8 = switch (op) {
                        .add => a[i] +% b[i],
                        .sub => a[i] -% b[i],
                        .bit_and => a[i] & b[i],
                        .bit_or => a[i] | b[i],
                        else => a[i] ^ b[i],
                    };
                    try std.testing.expectEqual(want, got[i]);
                }
            }
        }
    }
}

test "neon bytes: byte add wraps and byte sub borrows without touching a neighbour lane" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var add = try binaryFunc(allocator, .u8, .add);
    defer add.deinit();
    const add_code = try isel.selectFunction(allocator, &add);
    defer allocator.free(add_code);
    var sub = try binaryFunc(allocator, .u8, .sub);
    defer sub.deinit();
    const sub_code = try isel.selectFunction(allocator, &sub);
    defer allocator.free(sub_code);

    const ff: [16]u8 align(16) = @splat(0xff);
    const one: [16]u8 align(16) = @splat(1);
    const zero: [16]u8 align(16) = @splat(0);
    var got: [16]u8 align(16) = undefined;
    try run3(add_code, &got, &ff, &one);
    try std.testing.expectEqualSlices(u8, &zero, &got);
    try run3(sub_code, &got, &zero, &one);
    try std.testing.expectEqualSlices(u8, &ff, &got);
}

test "neon bytes: shl, ushr and sshr by every legal immediate match the lane reference" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5417);
    const rand = prng.random();
    inline for (.{ Lane.u8, Lane.i8 }) |lane| {
        inline for (.{ ir.function.BinOp.shl, .shr }) |op| {
            for (0..8) |amount| {
                var func = try shiftFunc(allocator, lane, op, @intCast(amount));
                defer func.deinit();
                const code = try isel.selectFunction(allocator, &func);
                defer allocator.free(code);
                const shift: u3 = @intCast(amount);
                if (op == .shl) {
                    try std.testing.expect(hasWord(code, encode.shlBytes(x0, x0, shift), two_reg_mask));
                } else if (amount != 0) {
                    const word = if (lane == .i8) encode.sshrBytes(x0, x0, shift) else encode.ushrBytes(x0, x0, shift);
                    try std.testing.expect(hasWord(code, word, two_reg_mask));
                }

                for (0..48) |round| {
                    const a: [16]u8 align(16) = byteInputs(rand, round);
                    var got: [16]u8 align(16) = undefined;
                    try run2(code, &got, &a);
                    for (0..16) |i| {
                        const want: u8 = switch (op) {
                            .shl => a[i] << shift,
                            else => if (lane == .i8)
                                @bitCast(@as(i8, @bitCast(a[i])) >> shift)
                            else
                                a[i] >> shift,
                        };
                        try std.testing.expectEqual(want, got[i]);
                    }
                }
            }
        }
    }
}

test "neon i32: shr by every legal immediate matches the lane reference" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x3232);
    const rand = prng.random();
    inline for (.{ Lane.u32, Lane.i32 }) |lane| {
        for (0..32) |amount| {
            var func = try shiftFunc(allocator, lane, .shr, @intCast(amount));
            defer func.deinit();
            const code = try isel.selectFunction(allocator, &func);
            defer allocator.free(code);
            if (amount != 0) {
                const shift: u6 = @intCast(amount);
                const word = if (lane == .i32) encode.sshrWords(x0, x0, shift) else encode.ushrWords(x0, x0, shift);
                try std.testing.expect(hasWord(code, word, two_reg_mask));
            }
            const shift: u5 = @intCast(amount);
            for (0..32) |_| {
                var a: [4]u32 align(16) = undefined;
                for (&a) |*v| v.* = rand.int(u32);
                a[0] = 0x8000_0001;
                a[1] = 0xffff_ffff;
                var got: [4]u32 align(16) = undefined;
                try run2(code, @ptrCast(&got), @ptrCast(&a));
                for (0..4) |i| {
                    const want: u32 = if (lane == .i32)
                        @bitCast(@as(i32, @bitCast(a[i])) >> shift)
                    else
                        a[i] >> shift;
                    try std.testing.expectEqual(want, got[i]);
                }
            }
        }
    }
}

test "neon i32: shl by every legal immediate still matches the lane reference" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    for (0..32) |amount| {
        var func = try shiftFunc(allocator, .u32, .shl, @intCast(amount));
        defer func.deinit();
        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        try std.testing.expect(hasWord(code, encode.shlVecI32Imm(x0, x0, @intCast(amount)), two_reg_mask));
        const a: [4]u32 align(16) = .{ 0x8000_0001, 0xffff_ffff, 1, 0x1234_5678 };
        var got: [4]u32 align(16) = undefined;
        try run2(code, @ptrCast(&got), @ptrCast(&a));
        for (0..4) |i| try std.testing.expectEqual(a[i] << @as(u5, @intCast(amount)), got[i]);
    }
}

test "neon bytes: a shift by the lane width is refused, not miscompiled" {
    const allocator = std.testing.allocator;
    inline for (.{ ir.function.BinOp.shl, .shr }) |op| {
        var func = try shiftFunc(allocator, .u8, op, 8);
        defer func.deinit();
        try std.testing.expectError(error.Unsupported, isel.selectFunction(allocator, &func));
    }
    var func = try shiftFunc(allocator, .u32, .shr, 32);
    defer func.deinit();
    try std.testing.expectError(error.Unsupported, isel.selectFunction(allocator, &func));
}

test "neon convert: i32 lanes to f32 and back match the scalar conversion" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;

    const ints = [_][4]i32{
        .{ 0, 1, -1, 123456 },
        .{ std.math.maxInt(i32), std.math.minInt(i32), 16777217, -16777217 },
        .{ 1000, -1000, 7, -8 },
    };
    {
        var func = try convertFunc(allocator, .i32, .f32);
        defer func.deinit();
        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        try std.testing.expect(hasWord(code, encode.scvtfVecI32(x0, x0), two_reg_mask));
        for (ints) |in| {
            const a: [4]i32 align(16) = in;
            var got: [4]f32 align(16) = undefined;
            try run2(code, @ptrCast(&got), @ptrCast(&a));
            for (0..4) |i| try std.testing.expectEqual(@as(f32, @floatFromInt(in[i])), got[i]);
        }
    }
    {
        var func = try convertFunc(allocator, .u32, .f32);
        defer func.deinit();
        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        try std.testing.expect(hasWord(code, encode.ucvtfVecI32(x0, x0), two_reg_mask));
        const a: [4]u32 align(16) = .{ 0, 0xffff_ffff, 0x8000_0000, 16777217 };
        var got: [4]f32 align(16) = undefined;
        try run2(code, @ptrCast(&got), @ptrCast(&a));
        for (0..4) |i| try std.testing.expectEqual(@as(f32, @floatFromInt(a[i])), got[i]);
    }
    const floats = [_][4]f32{
        .{ 0.0, 1.5, -1.5, 2.9 },
        .{ -2.9, 123456.75, -123456.75, 0.999 },
    };
    {
        var func = try convertFunc(allocator, .f32, .i32);
        defer func.deinit();
        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        try std.testing.expect(hasWord(code, encode.fcvtzsVecF32(x0, x0), two_reg_mask));
        for (floats) |in| {
            const a: [4]f32 align(16) = in;
            var got: [4]i32 align(16) = undefined;
            try run2(code, @ptrCast(&got), @ptrCast(&a));
            for (0..4) |i| try std.testing.expectEqual(@as(i32, @intFromFloat(in[i])), got[i]);
        }
    }
    {
        var func = try convertFunc(allocator, .f32, .u32);
        defer func.deinit();
        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        try std.testing.expect(hasWord(code, encode.fcvtzuVecF32(x0, x0), two_reg_mask));
        const a: [4]f32 align(16) = .{ 0.0, 1.5, 4000000000.0, 2.9 };
        var got: [4]u32 align(16) = undefined;
        try run2(code, @ptrCast(&got), @ptrCast(&a));
        for (0..4) |i| try std.testing.expectEqual(@as(u32, @intFromFloat(a[i])), got[i]);
    }
}

test "neon reinterpret: v4 i32 to v16 u8 and back stays in a register" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const words_t = try vectorType(&func, .u32);
    const bytes_t = try vectorType(&func, .u8);
    const u8_t = try laneType(&func, .u8);
    const entry = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const a_ptr = try func.appendBlockParam(entry, ptr_t);
    const a = try func.appendInst(entry, words_t, .{ .load = .{ .ptr = a_ptr } });
    const as_bytes = try func.appendInst(entry, bytes_t, .{ .unary = .{ .op = .reinterpret, .value = a } });
    const one = try func.appendSplat(entry, bytes_t, try func.appendInst(entry, u8_t, .{ .iconst = 1 }));
    const bumped = try func.appendInst(entry, bytes_t, .{ .arith = .{ .op = .add, .lhs = as_bytes, .rhs = one } });
    const back = try func.appendInst(entry, words_t, .{ .unary = .{ .op = .reinterpret, .value = bumped } });
    try func.appendStore(entry, back, out);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const code = try isel.selectFunction(allocator, &func);
    defer allocator.free(code);
    // One `str q` for the result and no stack round trip for the casts.
    var q_stores: usize = 0;
    for (code) |w| {
        if (w & 0xffc00000 == 0x3d800000) q_stores += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), q_stores);
    // The casts coalesce with their sources, so no vector register copy remains.
    for (code) |w| {
        const is_orr = w & 0xffe0fc00 == 0x4ea01c00;
        try std.testing.expect(!(is_orr and (w >> 16) & 31 == (w >> 5) & 31));
    }

    const a_bytes: [16]u8 align(16) = .{ 0, 1, 2, 3, 0x7f, 0x80, 0xfe, 0xff, 9, 8, 7, 6, 5, 4, 3, 255 };
    var got: [16]u8 align(16) = undefined;
    try run2(code, &got, &a_bytes);
    for (0..16) |i| try std.testing.expectEqual(a_bytes[i] +% 1, got[i]);
}

/// `return convert(load i8 [ptr])` to an integer of `bits` bits.
fn signedByteWidenFunc(allocator: std.mem.Allocator, bits: u16) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const i8_t = try laneType(&func, .i8);
    const wide_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = bits } });
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const byte = try func.appendInst(entry, i8_t, .{ .load = .{ .ptr = p } });
    const wide = try func.appendInst(entry, wide_t, .{ .convert = .{ .value = byte } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(wide) });
    return func;
}

fn countSignExtends(code: []const u32) usize {
    var count: usize = 0;
    // `sxtb` is `sbfm` with immr 0 and imms 7, in the 32 or 64 bit form.
    for (code) |w| if (w & 0x7fbffc00 == 0x13001c00) {
        count += 1;
    };
    return count;
}

test "signed byte load: widening to i32 reuses the load, widening to i64 still extends" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const bytes = [_]i8{ -1, 0, 5, 127, -128, -77 };

    var narrow = try signedByteWidenFunc(allocator, 32);
    defer narrow.deinit();
    const narrow_code = try isel.selectFunction(allocator, &narrow);
    defer allocator.free(narrow_code);
    try std.testing.expectEqual(@as(usize, 0), countSignExtends(narrow_code));
    var narrow_buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(narrow_code));
    defer narrow_buf.deinit();
    const call32: *const fn (*const i8) callconv(.c) i32 = @ptrCast(narrow_buf.memory.ptr);
    for (&bytes) |*b| try std.testing.expectEqual(@as(i32, b.*), call32(b));

    var wide = try signedByteWidenFunc(allocator, 64);
    defer wide.deinit();
    const wide_code = try isel.selectFunction(allocator, &wide);
    defer allocator.free(wide_code);
    try std.testing.expectEqual(@as(usize, 1), countSignExtends(wide_code));
    var wide_buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(wide_code));
    defer wide_buf.deinit();
    const call64: *const fn (*const i8) callconv(.c) i64 = @ptrCast(wide_buf.memory.ptr);
    for (&bytes) |*b| try std.testing.expectEqual(@as(i64, b.*), call64(b));
}

test "lookup16 selects one TBL and zeroes every index outside the table" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var f = Function.init(a);
    defer f.deinit();
    const bb = try f.appendBlock();
    const ptr = try f.types.ptrGlobal();
    const out = try f.appendBlockParam(bb, ptr);
    const grid = try f.appendBlockParam(bb, ptr);
    const keys = try f.appendBlockParam(bb, ptr);
    const table = try f.appendInst(bb, try vectorType(&f, .i8), .{ .load = .{ .ptr = grid } });
    const idx = try f.appendInst(bb, try vectorType(&f, .u8), .{ .load = .{ .ptr = keys } });
    try f.appendStore(bb, try f.appendLookup16(bb, table, idx), out);
    f.setTerminator(bb, .{ .ret = ir.function.Ret.none() });
    const code = try isel.selectFunction(a, &f);
    defer a.free(code);
    var tables: usize = 0;
    for (code) |word| if (word & three_reg_mask == encode.tblBytes(x0, x0, x0) & three_reg_mask) {
        tables += 1;
    };
    try std.testing.expectEqual(1, tables);
    const values = [_]u8{ 255, 2, 3, 4, 5, 6, 7, 8, 9, 128, 11, 12, 13, 14, 15, 16 };
    for (0..16) |k| {
        var indices: [16]u8 = undefined;
        var result: [16]u8 = undefined;
        for (&indices, 0..) |*v, i| v.* = @intCast(16 * k + 15 - i);
        try run3(code, &result, &values, &indices);
        for (result, indices) |v, i| try std.testing.expectEqual(if (i < 16) values[i] else @as(u8, 0), v);
    }
}

test "neon bytes round away and narrow in input order" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var f = Function.init(a);
    defer f.deinit();
    const bb = try f.appendBlock();
    const ptr = try f.types.ptrGlobal();
    const out = try f.appendBlockParam(bb, ptr);
    const src = try f.appendBlockParam(bb, ptr);
    const scale = try f.appendBlockParam(bb, ptr);
    const floats = try vectorType(&f, .f32);
    const words = try vectorType(&f, .i32);
    const halves = try f.types.intern(.{ .vector = .{ .len = 8, .elem = try f.types.intern(.{ .int = .{ .bits = 16, .signedness = .signed } }) } });
    const x = try f.appendInst(bb, floats, .{ .load = .{ .ptr = src } });
    const mag = try f.appendLaneOp(bb, floats, .abs, &.{x});
    const peak = try f.appendLaneOp(bb, floats, .max, &.{ x, mag });
    try f.appendStore(bb, try f.appendLaneOp(bb, try laneType(&f, .f32), .reduce_max, &.{peak}), scale);
    const u = try f.appendLaneOp(bb, words, .round_away, &.{x});
    const v = try f.appendLaneOp(bb, words, .round_away, &.{mag});
    const lo = try f.appendLaneOp(bb, halves, .narrow, &.{ u, v });
    const hi = try f.appendLaneOp(bb, halves, .narrow, &.{ v, u });
    try f.appendStore(bb, try f.appendLaneOp(bb, try vectorType(&f, .i8), .narrow, &.{ lo, hi }), out);
    f.setTerminator(bb, .{ .ret = ir.function.Ret.none() });
    const code = try isel.selectFunction(a, &f);
    defer a.free(code);
    for ([_]u32{ encode.fabsVecF32(x0, x0), encode.fmaxnmvF32(x0, x0), encode.fcvtasVecI32(x0, x0) }) |word| try std.testing.expect(hasWord(code, word, two_reg_mask));
    for ([_]u32{ encode.fmaxnmVecF32(x0, x0, x0), encode.uzp1Bytes(x0, x0, x0), encode.uzp1Halfwords(x0, x0, x0) }) |word| try std.testing.expect(hasWord(code, word, three_reg_mask));
    var buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(code));
    defer buf.deinit();
    const call: *const fn (*[16]i8, *const [4]f32, *f32) callconv(.c) void = @ptrCast(buf.memory.ptr);
    var result: [16]i8 = undefined;
    var max: f32 = undefined;
    call(&result, &.{ -126.5, 0x1.fffffep-2, 1.5, -0.5 }, &max);
    try std.testing.expectEqual(126.5, max);
    try std.testing.expectEqualSlices(i8, &.{ -127, 0, 2, -1, 127, 0, 2, 1, 127, 0, 2, 1, -127, 0, 2, -1 }, &result);
}

test "neon bytes indexed signed dot broadcasts each four-byte group" {
    if (builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = std.testing.allocator;
    for (0..4) |lane| {
        var f = Function.init(a);
        defer f.deinit();
        const bb = try f.appendBlock();
        const ptr = try f.types.ptrGlobal();
        const dest = try f.appendBlockParam(bb, ptr);
        const lhs = try f.appendBlockParam(bb, ptr);
        const rhs = try f.appendBlockParam(bb, ptr);
        const bytes = try vectorType(&f, .i8);
        const acc = try f.appendInst(bb, try vectorType(&f, .i32), .{ .load = .{ .ptr = dest } });
        const x = try f.appendInst(bb, bytes, .{ .load = .{ .ptr = lhs } });
        const y = try f.appendInst(bb, bytes, .{ .load = .{ .ptr = rhs } });
        try f.appendStore(bb, try f.appendDotLane(bb, acc, x, y, @intCast(lane)), dest);
        f.setTerminator(bb, .{ .ret = ir.function.Ret.none() });
        const code = try isel.selectFunction(a, &f);
        defer a.free(code);
        try std.testing.expect(hasWord(code, encode.sdotLane(x0, x0, x0, @intCast(lane)), three_reg_mask));
        // The loaded accumulator dies at SDOT, so no vector copy is needed.
        try std.testing.expect(!hasWord(code, encode.movVec(x0, x0), three_reg_mask));
        var buf = try jit.CodeBuffer.map(std.mem.sliceAsBytes(code));
        defer buf.deinit();
        const call: *const fn (*[4]i32, *const [16]i8, *const [16]i8) callconv(.c) void = @ptrCast(buf.memory.ptr);
        const w = [_]i8{ -128, 3, 0, 127, 42, -5, 17, 52, 1, 2, 3, 4, -1, -2, -3, -4 };
        const q = [_]i8{ -7, 5, 1, 0, 0, -128, 11, 7, 111, 127, -1, 4, 6, -8, -9, 0 };
        var actual = [_]i32{ 1, -34, 55, 89 };
        var expected = actual;
        for (&expected, 0..) |*v, i| {
            for (0..4) |k| v.* += @as(i32, w[4 * i + k]) * q[4 * lane + k];
        }
        call(&actual, &w, &q);
        try std.testing.expectEqual(expected, actual);
    }
}
