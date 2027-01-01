//! RV32IM execution tests in `qemu-riscv32`. Each test compiles many small functions, makes many
//! calls in one qemu run and compares every result with the host value from `rv32_host.zig`.
//! Skips when qemu-riscv32 is not on PATH.

const std = @import("std");
const ir = @import("vulcan-ir");
const mm = @import("vulcan-opt").microarch;
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const run = @import("rv32_run.zig");
const host = @import("rv32_host.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const BinOp = ir.function.BinOp;
const CmpOp = ir.function.CmpOp;
const Ty = run.Ty;
const Batch = run.Batch;

const gpa = std.testing.allocator;

/// How the left operand gets bits above its type: none, or the result of an add or a mul with the
/// right operand, which can leave a value outside the range of its type in the register.
const Dirt = enum { none, add, mul };

fn dirty(f: *Function, e: ir.function.Block, ty: ir.types.Type, dirt: Dirt, x: Value, y: Value) !Value {
    return switch (dirt) {
        .none => x,
        .add => f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } }),
        .mul => f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } }),
    };
}

fn dirtHost(t: Ty, dirt: Dirt, x: i64, y: i64) i64 {
    return switch (dirt) {
        .none => x,
        .add => host.bin(t, .add, x, y).?,
        .mul => host.bin(t, .mul, x, y).?,
    };
}

fn buildBin(f: *Function, t: Ty, op: BinOp, dirt: Dirt) !void {
    const ty = try t.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    const y = try f.appendBlockParam(e, ty);
    const l = try dirty(f, e, ty, dirt, x, y);
    const r = try f.appendInst(e, ty, .{ .arith = .{ .op = op, .lhs = l, .rhs = y } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

fn binCases(b: *Batch, ops: []const BinOp, ys: ?[]const i64) !void {
    for (Ty.ints) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for (ops) |op| for (std.enums.values(Dirt)) |dirt| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildBin(&f, t, op, dirt);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} {s} {s}", .{ @tagName(t), @tagName(op), @tagName(dirt) });
            for (vals) |x| for (ys orelse vals) |y| {
                const l = dirtHost(t, dirt, x, y);
                const want = host.bin(t, op, l, y) orelse continue;
                try b.expect(entry, &.{ t.reg(x), t.reg(y) }, t.reg(want), tag);
            };
        };
    }
}

test "rv32 add, sub, mul, div, rem, and, or and xor on 8, 16 and 32 bit types" {
    var b = Batch.init(gpa);
    defer b.deinit();
    try binCases(&b, &host.arith_ops, null);
    try b.runChecked(std.testing.io);
}

test "rv32 mulh signed and unsigned on 8, 16 and 32 bit types" {
    var b = Batch.init(gpa);
    defer b.deinit();
    try binCases(&b, &.{.mulh}, null);
    try b.runChecked(std.testing.io);
}

test "rv32 shifts by a variable amount, with dirty upper bits" {
    var b = Batch.init(gpa);
    defer b.deinit();
    try binCases(&b, &.{ .shl, .shr }, &.{ 0, 1, 2, 7, 8, 15, 16, 30, 31 });
    try b.runChecked(std.testing.io);
}

fn buildShiftImm(f: *Function, t: Ty, op: BinOp, imm: i64, self_add: bool) !void {
    const ty = try t.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    const l = if (self_add) try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } }) else x;
    const amount = try f.appendInst(e, ty, .{ .iconst = imm });
    const r = try f.appendInst(e, ty, .{ .arith = .{ .op = op, .lhs = l, .rhs = amount } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 shifts by 0, 1 and 31 with an immediate, with dirty upper bits" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for (Ty.ints) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for ([_]BinOp{ .shl, .shr }) |op| for ([_]i64{ 0, 1, 31 }) |imm| for ([_]bool{ false, true }) |self_add| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildShiftImm(&f, t, op, imm, self_add);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} {s} by {d} self_add {}", .{ @tagName(t), @tagName(op), imm, self_add });
            for (vals) |x| {
                const l = if (self_add) host.bin(t, .add, x, x).? else x;
                try b.expect(entry, &.{t.reg(x)}, t.reg(host.bin(t, op, l, imm).?), tag);
            }
        };
    }
    try b.runChecked(std.testing.io);
}

const Branch = enum { value, branch };

fn buildCmp(f: *Function, t: Ty, op: CmpOp, dirt: Dirt, how: Branch) !void {
    const ty = try t.ir(f);
    const bool_t = try f.types.intern(.bool);
    const u32_t = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    const y = try f.appendBlockParam(e, ty);
    const l = try dirty(f, e, ty, dirt, x, y);
    const c = try f.appendInst(e, bool_t, .{ .icmp = .{ .op = op, .lhs = l, .rhs = y } });
    switch (how) {
        .value => f.setTerminator(e, .{ .ret = ir.function.Ret.one(c) }),
        .branch => {
            const yes = try f.appendBlock();
            const no = try f.appendBlock();
            try f.appendIf(e, c, .{ .target = yes }, .{ .target = no });
            f.setTerminator(yes, .{ .ret = ir.function.Ret.one(try f.appendInst(yes, u32_t, .{ .iconst = 7 })) });
            f.setTerminator(no, .{ .ret = ir.function.Ret.one(try f.appendInst(no, u32_t, .{ .iconst = 9 })) });
        },
    }
}

test "rv32 every compare, signed and unsigned, as a value and as a branch" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for (Ty.all) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for (host.cmp_ops) |op| for (std.enums.values(Dirt)) |dirt| for (std.enums.values(Branch)) |how| {
            if (t == .bool and dirt != .none) continue;
            var f = Function.init(gpa);
            defer f.deinit();
            try buildCmp(&f, t, op, dirt, how);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} {s} {s} {s}", .{ @tagName(t), @tagName(op), @tagName(dirt), @tagName(how) });
            for (vals) |x| for (vals) |y| {
                const l = dirtHost(t, dirt, x, y);
                const yes = host.cmp(t, op, l, y);
                const want: u32 = switch (how) {
                    .value => @intFromBool(yes),
                    .branch => if (yes) 7 else 9,
                };
                try b.expect(entry, &.{ t.reg(x), t.reg(y) }, want, tag);
            };
        };
    }
    try b.runChecked(std.testing.io);
}

const constants = [_]i64{
    0,           1,           -1,          2047,        2048,         -2048,        -2049,
    0x7FFF_FFFF, 0x8000_0000, 0xFFFF_F800, 0xFFFF_FFFF, 0x1234_5FFF,  0x7FFF_F7FF,  0x7FFF_F800,
    0x800,       0xFFF,       0x1000,      0x1001,      -0x8000_0000, -0x7FFF_FFFF,
};

const ConstUse = enum { ret, add, xor, mul, eq };

fn buildConst(f: *Function, t: Ty, k: i64, use: ConstUse) !void {
    const ty = try t.ir(f);
    const bool_t = try f.types.intern(.bool);
    const e = try f.appendBlock();
    const x = if (use == .ret) null else try f.appendBlockParam(e, ty);
    const c = try f.appendInst(e, ty, .{ .iconst = k });
    const r = switch (use) {
        .ret => c,
        .add => try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = x.?, .rhs = c } }),
        .xor => try f.appendInst(e, ty, .{ .arith = .{ .op = .bit_xor, .lhs = x.?, .rhs = c } }),
        .mul => try f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = x.?, .rhs = c } }),
        .eq => try f.appendInst(e, bool_t, .{ .icmp = .{ .op = .eq, .lhs = x.?, .rhs = c } }),
    };
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 constants around 2048 and 0x80000000 as 32 bit values and in arithmetic" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for ([_]Ty{ .i32, .u32, .i16, .u8 }) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for (constants) |k| for (std.enums.values(ConstUse)) |use| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildConst(&f, t, k, use);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} {s} 0x{x}", .{ @tagName(t), @tagName(use), k });
            const kw = t.wrap(k);
            if (use == .ret) {
                try b.expect(entry, &.{}, t.reg(kw), tag);
                continue;
            }
            for (vals) |x| {
                const want: u32 = switch (use) {
                    .ret => unreachable,
                    .add => t.reg(host.bin(t, .add, x, kw).?),
                    .xor => t.reg(host.bin(t, .bit_xor, x, kw).?),
                    .mul => t.reg(host.bin(t, .mul, x, kw).?),
                    .eq => @intFromBool(x == kw),
                };
                try b.expect(entry, &.{t.reg(x)}, want, tag);
            }
        };
    }
    try b.runChecked(std.testing.io);
}

fn buildConvert(f: *Function, src: Ty, dst: Ty, dirt: bool) !void {
    const from = try src.ir(f);
    const to = try dst.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, from);
    const v = if (dirt) try f.appendInst(e, from, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } }) else x;
    const r = try f.appendInst(e, to, .{ .convert = .{ .value = v } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 convert between all pairs of 8, 16 and 32 bit types and bool" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for (Ty.all) |src| for (Ty.all) |dst| for ([_]bool{ false, true }) |dirt| {
        if (dirt and (src == .bool or dst == .bool)) continue;
        var f = Function.init(gpa);
        defer f.deinit();
        try buildConvert(&f, src, dst, dirt);
        const entry = try b.addFunc(&f);
        const tag = try b.tagf("{s} to {s} dirty {}", .{ @tagName(src), @tagName(dst), dirt });
        var buf: [16]i64 = undefined;
        // A value other than 0 and 1 has no single meaning as a bool.
        const vals = if (dst == .bool) &[_]i64{ 0, 1 } else host.values(src, &buf);
        for (vals) |x| {
            const v = if (dirt) host.bin(src, .add, x, x).? else x;
            try b.expect(entry, &.{src.reg(x)}, dst.reg(v), tag);
        }
    };
    try b.runChecked(std.testing.io);
}

fn offsets(t: Ty) []const i64 {
    const word = [_]i64{ 0, 4, -4, 2044, -2048, 2048, -2052, 4096, -4096, 0x7ff0, -0x7ff0, 0x1234 };
    const byte = word ++ [_]i64{ 1, 3, -1, 2047, -2049 };
    return switch (t) {
        .i8, .u8, .bool => &byte,
        .i16, .u16 => &(word ++ [_]i64{ 2, -2, 2046 }),
        .i32, .u32 => &word,
    };
}

/// Stores `v` at `p + off` and loads it back from `p + o`, one with an immediate and one with a register.
fn buildRoundTrip(f: *Function, t: Ty, off: i64, store_imm: bool) !void {
    const ty = try t.ir(f);
    const ptr_t = try f.types.ptrGlobal();
    const u32_t = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    const v = try f.appendBlockParam(e, ty);
    const o = try f.appendBlockParam(e, u32_t);
    const imm = try f.appendArithImm(e, ptr_t, .add, p, off);
    const reg = try f.appendInst(e, ptr_t, .{ .arith = .{ .op = .add, .lhs = p, .rhs = o } });
    try f.appendStore(e, v, if (store_imm) imm else reg);
    const r = try f.appendInst(e, ty, .{ .load = .{ .ptr = if (store_imm) reg else imm } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 loads and stores of 8, 16 and 32 bit values with small, negative and large offsets" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for (Ty.ints) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for (offsets(t)) |off| for ([_]bool{ true, false }) |store_imm| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildRoundTrip(&f, t, off, store_imm);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} offset {d} store_imm {}", .{ @tagName(t), off, store_imm });
            for (vals) |v| try b.expect(entry, &.{ run.buffer, t.reg(v), @bitCast(@as(i32, @intCast(off))) }, t.reg(v), tag);
        };
    }
    try b.runChecked(std.testing.io);
}

/// Stores the pointer `q` in memory, loads it back as a pointer and accesses memory through it.
fn buildPointerInMemory(f: *Function, t: Ty, off: i64) !void {
    const ty = try t.ir(f);
    const ptr_t = try f.types.ptrGlobal();
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    const q = try f.appendBlockParam(e, ptr_t);
    const v = try f.appendBlockParam(e, ty);
    try f.appendStore(e, q, p);
    const held = try f.appendInst(e, ptr_t, .{ .load = .{ .ptr = p } });
    const at = try f.appendArithImm(e, ptr_t, .add, held, off);
    try f.appendStore(e, v, at);
    const back = try f.appendArithImm(e, ptr_t, .add, q, off);
    const r = try f.appendInst(e, ty, .{ .load = .{ .ptr = back } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 a pointer held in memory is stored and loaded as 4 bytes" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for (Ty.ints) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for (offsets(t)) |off| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildPointerInMemory(&f, t, off);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} offset {d}", .{ @tagName(t), off });
            for (vals) |v| try b.expect(entry, &.{ run.buffer - 0x400, run.buffer, t.reg(v) }, t.reg(v), tag);
        }
    }
    try b.runChecked(std.testing.io);
}

/// Stores a u32 and loads a narrower value from byte `k` of it.
fn buildNarrowLoad(f: *Function, t: Ty, k: i64) !void {
    const ty = try t.ir(f);
    const ptr_t = try f.types.ptrGlobal();
    const u32_t = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    const v = try f.appendBlockParam(e, u32_t);
    try f.appendStore(e, v, p);
    const at = try f.appendArithImm(e, ptr_t, .add, p, k);
    const r = try f.appendInst(e, ty, .{ .load = .{ .ptr = at } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

test "rv32 a narrow load extends by the signedness of its type" {
    var b = Batch.init(gpa);
    defer b.deinit();
    const words = [_]u32{ 0, 0x8070_6050, 0xff80_7f01, 0x0000_8000, 0x7fff_ffff, 0xffff_ffff, 0x1234_5678 };
    for ([_]Ty{ .i8, .u8, .i16, .u16 }) |t| {
        const size: i64 = t.bits() / 8;
        var k: i64 = 0;
        while (k < 4) : (k += size) {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildNarrowLoad(&f, t, k);
            const entry = try b.addFunc(&f);
            const tag = try b.tagf("{s} at byte {d}", .{ @tagName(t), k });
            for (words) |w| {
                const raw: i64 = @intCast((w >> @intCast(k * 8)) & ((@as(u64, 1) << t.bits()) - 1));
                try b.expect(entry, &.{ run.buffer, w }, t.reg(t.wrap(raw)), tag);
            }
        }
    }
    try b.runChecked(std.testing.io);
}

fn mixTerm(f: *Function, e: ir.function.Block, ty: ir.types.Type, i: usize, acc: Value, p: Value) !Value {
    const k = try f.appendInst(e, ty, .{ .iconst = @intCast(i * 2 + 1) });
    const t = try f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = p, .rhs = k } });
    return f.appendInst(e, ty, .{ .arith = .{ .op = switch (i % 4) {
        0 => .add,
        1 => .bit_xor,
        2 => .sub,
        else => .add,
    }, .lhs = acc, .rhs = t } });
}

fn mixHost(args: []const u32) u32 {
    var acc = args[0];
    for (args[1..], 1..) |p, i| {
        const t = p *% @as(u32, @intCast(i * 2 + 1));
        acc = switch (i % 4) {
            0 => acc +% t,
            1 => acc ^ t,
            2 => acc -% t,
            else => acc +% t,
        };
    }
    return acc;
}

fn buildMix(f: *Function, n: usize) !void {
    const ty = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    var params: [20]Value = undefined;
    for (params[0..n]) |*p| p.* = try f.appendBlockParam(e, ty);
    var acc = params[0];
    for (params[1..n], 1..) |p, i| acc = try mixTerm(f, e, ty, i, acc, p);
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(acc) });
}

/// Calls `mix` with `x + 0`, `x + 1` and so on, then adds one to its result.
fn buildMixCaller(f: *Function, n: usize) !void {
    const ty = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    var args: [20]Value = undefined;
    for (args[0..n], 0..) |*a, i| a.* = try f.appendArithImm(e, ty, .add, x, @intCast(i * 3));
    const r = try f.appendCall(e, ty, "mix", args[0..n]);
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, ty, .add, r, 1)) });
}

test "rv32 a function with 9, 10, 12 and 16 arguments and a caller of it in the same module" {
    var b = Batch.init(gpa);
    defer b.deinit();
    const model = mm.modelFor(.@"tt-blackhole");
    const seeds = [_]u32{ 0, 1, 0xffff_ffff, 0x8000_0000, 0x1234_5678, 0xdead_beef };
    for ([_]usize{ 9, 10, 12, 16 }) |n| {
        var mix = Function.init(gpa);
        defer mix.deinit();
        try buildMix(&mix, n);
        var caller = Function.init(gpa);
        defer caller.deinit();
        try buildMixCaller(&caller, n);
        var module: link.Module = .{ .model = model };
        defer module.deinit(gpa);
        try module.addFunction(gpa, "mix", &mix);
        try module.addFunction(gpa, "caller", &caller);
        const mix_at = try b.addModule(&module, "mix");
        const caller_at = try b.addModule(&module, "caller");
        const tag = try b.tagf("{d} arguments", .{n});
        for (seeds) |s| {
            var args: [20]u32 = undefined;
            for (args[0..n], 0..) |*a, i| a.* = s +% @as(u32, @intCast(i * 3));
            try b.expect(mix_at, args[0..n], mixHost(args[0..n]), tag);
            try b.expect(caller_at, &.{s}, mixHost(args[0..n]) +% 1, tag);
        }
        // A mix of unrelated arguments too, so that no argument is mistaken for its neighbour.
        var rng = std.Random.DefaultPrng.init(n);
        for (0..8) |_| {
            var args: [20]u32 = undefined;
            for (args[0..n]) |*a| a.* = rng.random().int(u32);
            try b.expect(mix_at, args[0..n], mixHost(args[0..n]), tag);
        }
    }
    try b.runChecked(std.testing.io);
}

fn buildPressure(f: *Function, t: Ty, n: usize, with_call: bool) !void {
    const ty = try t.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    var live: [64]Value = undefined;
    for (live[0..n], 0..) |*slot, i| {
        const k = try f.appendInst(e, ty, .{ .iconst = @intCast(i * 2 + 3) });
        const m = try f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = k } });
        slot.* = try f.appendArithImm(e, ty, .add, m, @intCast(i * 7 + 1));
    }
    var acc = if (with_call) try f.appendCall(e, ty, "helper", &.{x}) else x;
    for (live[0..n], 0..) |v, i| {
        const op: BinOp = switch (i % 3) {
            0 => .bit_xor,
            1 => .add,
            else => .sub,
        };
        acc = try f.appendInst(e, ty, .{ .arith = .{ .op = op, .lhs = acc, .rhs = v } });
    }
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(acc) });
}

fn buildHelper(f: *Function, t: Ty) !void {
    const ty = try t.ir(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    const m = try f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = try f.appendInst(e, ty, .{ .iconst = 3 }) } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, ty, .add, m, 1)) });
}

fn pressureHost(t: Ty, n: usize, with_call: bool, x: i64) i64 {
    var acc = if (with_call) t.wrap(x *% 3 +% 1) else x;
    for (0..n) |i| {
        const v = t.wrap(t.wrap(x *% @as(i64, @intCast(i * 2 + 3))) +% @as(i64, @intCast(i * 7 + 1)));
        acc = switch (i % 3) {
            0 => t.wrap(acc ^ v),
            1 => t.wrap(acc +% v),
            else => t.wrap(acc -% v),
        };
    }
    return acc;
}

/// The number of stack stores and loads in `words`: a store or load with the stack pointer as base.
fn stackAccesses(words: []const u32) usize {
    var n: usize = 0;
    for (words) |w| {
        const base = (w >> 15) & 31;
        if (((w & 0x7f) == 0x23 or (w & 0x7f) == 0x03) and base == 2) n += 1;
    }
    return n;
}

test "rv32 more than 40 live values, with and without a call, keep their results and the saved registers" {
    var b = Batch.init(gpa);
    defer b.deinit();
    const model = mm.modelFor(.@"tt-blackhole");
    for ([_]Ty{ .u32, .i32, .u8, .i16 }) |t| {
        var buf: [16]i64 = undefined;
        const vals = host.values(t, &buf);
        for ([_]usize{ 24, 45, 60 }) |n| for ([_]bool{ false, true }) |with_call| {
            var f = Function.init(gpa);
            defer f.deinit();
            try buildPressure(&f, t, n, with_call);
            var helper = Function.init(gpa);
            defer helper.deinit();
            try buildHelper(&helper, t);
            var module: link.Module = .{ .model = model };
            defer module.deinit(gpa);
            try module.addFunction(gpa, "f", &f);
            try module.addFunction(gpa, "helper", &helper);
            var probe = try isel.compileFunction(gpa, &f, run.caps);
            defer probe.deinit(gpa);
            // Past the registers a value lives in a stack slot, and a call forces saves of the callee-saved ones.
            if (n >= 45) try std.testing.expect(stackAccesses(probe.code) > @as(usize, if (with_call) 12 else 4));
            const entry = try b.addModule(&module, "f");
            const tag = try b.tagf("{s} {d} live values, call {}", .{ @tagName(t), n, with_call });
            for (vals) |x| try b.expect(entry, &.{t.reg(x)}, t.reg(pressureHost(t, n, with_call, x)), tag);
        };
    }
    try b.runChecked(std.testing.io);
}

/// Two nested loops whose block parameters swap on every step of the inner one.
fn buildLoops(f: *Function, t: Ty) !void {
    const ty = try t.ir(f);
    const bool_t = try f.types.intern(.bool);
    const entry = try f.appendBlock();
    const n = try f.appendBlockParam(entry, ty);
    const m = try f.appendBlockParam(entry, ty);
    const outer = try f.appendBlock();
    const outer_i = try f.appendBlockParam(outer, ty);
    const outer_a = try f.appendBlockParam(outer, ty);
    const outer_b = try f.appendBlockParam(outer, ty);
    const start = try f.appendBlock();
    const start_i = try f.appendBlockParam(start, ty);
    const start_a = try f.appendBlockParam(start, ty);
    const start_b = try f.appendBlockParam(start, ty);
    const inner = try f.appendBlock();
    const j = try f.appendBlockParam(inner, ty);
    const a = try f.appendBlockParam(inner, ty);
    const b = try f.appendBlockParam(inner, ty);
    const i = try f.appendBlockParam(inner, ty);
    const body = try f.appendBlock();
    const body_j = try f.appendBlockParam(body, ty);
    const body_a = try f.appendBlockParam(body, ty);
    const body_b = try f.appendBlockParam(body, ty);
    const body_i = try f.appendBlockParam(body, ty);
    const after = try f.appendBlock();
    const after_a = try f.appendBlockParam(after, ty);
    const after_b = try f.appendBlockParam(after, ty);
    const after_i = try f.appendBlockParam(after, ty);
    const done = try f.appendBlock();
    const done_a = try f.appendBlockParam(done, ty);
    const done_b = try f.appendBlockParam(done, ty);

    const zero = try f.appendInst(entry, ty, .{ .iconst = 0 });
    const one = try f.appendInst(entry, ty, .{ .iconst = 1 });
    const two = try f.appendInst(entry, ty, .{ .iconst = 2 });
    try f.setJump(entry, outer, &.{ zero, one, two });

    const c_outer = try f.appendInst(outer, bool_t, .{ .icmp = .{ .op = .lt, .lhs = outer_i, .rhs = n } });
    try f.appendIf(outer, c_outer, .{ .target = start, .args = &.{ outer_i, outer_a, outer_b } }, .{ .target = done, .args = &.{ outer_a, outer_b } });

    const j0 = try f.appendInst(start, ty, .{ .iconst = 0 });
    try f.setJump(start, inner, &.{ j0, start_a, start_b, start_i });

    const c_inner = try f.appendInst(inner, bool_t, .{ .icmp = .{ .op = .lt, .lhs = j, .rhs = m } });
    try f.appendIf(inner, c_inner, .{ .target = body, .args = &.{ j, a, b, i } }, .{ .target = after, .args = &.{ a, b, i } });

    const sum = try f.appendInst(body, ty, .{ .arith = .{ .op = .add, .lhs = body_a, .rhs = body_j } });
    const next_b = try f.appendInst(body, ty, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = body_i } });
    const next_j = try f.appendArithImm(body, ty, .add, body_j, 1);
    try f.setJump(body, inner, &.{ next_j, body_b, next_b, body_i });

    const next_i = try f.appendArithImm(after, ty, .add, after_i, 1);
    try f.setJump(after, outer, &.{ next_i, after_a, after_b });

    const scaled = try f.appendInst(done, ty, .{ .arith = .{ .op = .mul, .lhs = done_a, .rhs = try f.appendInst(done, ty, .{ .iconst = 31 }) } });
    const r = try f.appendInst(done, ty, .{ .arith = .{ .op = .bit_xor, .lhs = scaled, .rhs = done_b } });
    f.setTerminator(done, .{ .ret = ir.function.Ret.one(r) });
}

fn loopsHost(t: Ty, n: i64, m: i64) i64 {
    var a: i64 = 1;
    var b: i64 = 2;
    var i: i64 = 0;
    while (host.cmp(t, .lt, i, n)) : (i = t.wrap(i + 1)) {
        var j: i64 = 0;
        while (host.cmp(t, .lt, j, m)) : (j = t.wrap(j + 1)) {
            const next_a = b;
            b = t.wrap(t.wrap(a + j) + i);
            a = next_a;
        }
    }
    return t.wrap(t.wrap(a * 31) ^ b);
}

test "rv32 nested loops with block parameters that swap" {
    var b = Batch.init(gpa);
    defer b.deinit();
    for ([_]Ty{ .u32, .i32, .i8, .u16 }) |t| {
        var f = Function.init(gpa);
        defer f.deinit();
        try buildLoops(&f, t);
        const entry = try b.addFunc(&f);
        const tag = try b.tagf("{s} loops", .{@tagName(t)});
        const counts = [_]i64{ 0, 1, 2, 3, 5, 9, 20 };
        for (counts) |n| for (counts) |m| try b.expect(entry, &.{ t.reg(n), t.reg(m) }, t.reg(loopsHost(t, n, m)), tag);
    }
    try b.runChecked(std.testing.io);
}

/// A word access of the program, not counting the saves of the stack frame.
const Access = struct { store: bool, offset: i32 };

fn accessList(words: []const u32, out: *[16]Access) []const Access {
    var n: usize = 0;
    for (words) |w| {
        const sw = (w & 0x7f) == 0x23 and (w >> 12) & 7 == 2;
        const lw = (w & 0x7f) == 0x03 and (w >> 12) & 7 == 2;
        if ((!sw and !lw) or (w >> 15) & 31 == 2) continue;
        const raw: u32 = if (sw) ((w >> 25) << 5) | ((w >> 7) & 31) else w >> 20;
        out[n] = .{ .store = sw, .offset = @as(i12, @bitCast(@as(u12, @truncate(raw)))) };
        n += 1;
    }
    return out[0..n];
}

fn buildVolatile(f: *Function) !void {
    const ptr_t = try f.types.ptrGlobal();
    const u32_t = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    const x = try f.appendBlockParam(e, u32_t);
    const y = try f.appendBlockParam(e, u32_t);
    const p4 = try f.appendArithImm(e, ptr_t, .add, p, 4);
    const p8 = try f.appendArithImm(e, ptr_t, .add, p, 8);
    try f.appendStoreVol(e, x, p8, true);
    const l0 = try f.appendInst(e, u32_t, .{ .load = .{ .ptr = p, .@"volatile" = true } });
    try f.appendStoreVol(e, y, p4, true);
    try f.appendStoreVol(e, x, p8, true);
    const l1 = try f.appendInst(e, u32_t, .{ .load = .{ .ptr = p8, .@"volatile" = true } });
    const l2 = try f.appendInst(e, u32_t, .{ .load = .{ .ptr = p8, .@"volatile" = true } });
    const s = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .add, .lhs = l0, .rhs = l1 } });
    try f.appendStoreVol(e, s, p, true);
    const r = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .add, .lhs = l1, .rhs = l2 } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
}

fn buildPeek(f: *Function) !void {
    const ptr_t = try f.types.ptrGlobal();
    const u32_t = try Ty.u32.ir(f);
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    var acc = try f.appendInst(e, u32_t, .{ .load = .{ .ptr = p } });
    for ([_]i64{ 4, 8 }) |off| {
        const v = try f.appendInst(e, u32_t, .{ .load = .{ .ptr = try f.appendArithImm(e, ptr_t, .add, p, off) } });
        const w = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .mul, .lhs = v, .rhs = try f.appendInst(e, u32_t, .{ .iconst = @intCast(off + 1) }) } });
        acc = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = w } });
    }
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(acc) });
}

test "rv32 volatile stores and loads keep their count and order" {
    var b = Batch.init(gpa);
    defer b.deinit();
    var f = Function.init(gpa);
    defer f.deinit();
    try buildVolatile(&f);
    const code = try b.compile(&f);
    defer gpa.free(code);
    var list: [16]Access = undefined;
    const want = [_]Access{
        .{ .store = true, .offset = 8 },
        .{ .store = false, .offset = 0 },
        .{ .store = true, .offset = 4 },
        .{ .store = true, .offset = 8 },
        .{ .store = false, .offset = 8 },
        .{ .store = false, .offset = 8 },
        .{ .store = true, .offset = 0 },
    };
    try std.testing.expectEqualSlices(Access, &want, accessList(code, &list));

    var peek = Function.init(gpa);
    defer peek.deinit();
    try buildPeek(&peek);
    const vol_at = try b.addWords(code);
    const peek_at = try b.addFunc(&peek);
    const xs = [_][2]u32{ .{ 5, 7 }, .{ 0xffff_ffff, 0x8000_0000 }, .{ 0, 0 }, .{ 0x1234_5678, 1 } };
    for (xs, 0..) |xy, k| {
        const p: u32 = run.buffer + @as(u32, @intCast(k)) * 64;
        try b.expect(vol_at, &.{ p, xy[0], xy[1] }, xy[0] +% xy[0], "volatile result");
        try b.expect(peek_at, &.{p}, xy[0] +% xy[1] *% 5 +% xy[0] *% 9, "volatile memory");
    }
    try b.runChecked(std.testing.io);
}

test "rv32 a shift by an immediate above 31 is refused, one of 31 is not" {
    for ([_]BinOp{ .shl, .shr }) |op| for ([_]i64{ 31, 32, 63 }) |imm| {
        var f = Function.init(gpa);
        defer f.deinit();
        const ty = try Ty.u32.ir(&f);
        const e = try f.appendBlock();
        const x = try f.appendBlockParam(e, ty);
        f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, ty, op, x, imm)) });
        if (imm == 31) {
            var compiled = try isel.compileFunction(gpa, &f, run.caps);
            compiled.deinit(gpa);
        } else {
            try std.testing.expectError(error.Unsupported, isel.compileFunction(gpa, &f, run.caps));
        }
    };
}
