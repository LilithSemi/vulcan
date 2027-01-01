//! A conditional branch that must cross more than 4 KiB becomes an inverted branch and a `jal`.
//! The code after it moves by one word. These tests check that the call relocations, the
//! address relocations and the line table move with it, by decoding the code and by running it.

const std = @import("std");
const ir = @import("vulcan-ir");
const mm = @import("vulcan-opt").microarch;
const decode = @import("../decode.zig");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const run = @import("rv32_run.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const gpa = std.testing.allocator;

/// Words of straight code in each region a branch must cross. 4 KiB is 1024 words.
const fill_words = 1100;
const helper_count = 5;
const helper_names = [helper_count][]const u8{ "h0", "h1", "h2", "h3", "h4" };

fn helperHost(k: u32, v: u32) u32 {
    return v *% (2 * k + 3) +% k;
}

fn fillHost(acc: u32, n: u32) u32 {
    var a = acc;
    for (0..n) |i| a +%= @as(u32, @intCast(i % 1000 + 1));
    return a;
}

/// What `far` returns for `x`. A region runs only when `x` is at least its bound.
fn farHost(x: u32) u32 {
    var slot: [helper_count]u32 = @splat(0);
    slot[0] = helperHost(0, x);
    if (x >= 100) {
        const a = helperHost(1, fillHost(x, fill_words / 2));
        slot[1] = fillHost(a, fill_words / 2);
    }
    slot[2] = helperHost(2, x);
    if (x >= 50) {
        const a = helperHost(3, fillHost(x, fill_words / 2));
        slot[3] = fillHost(a, fill_words / 2);
    }
    slot[4] = helperHost(4, x);
    var total: u32 = 0;
    for (slot) |s| total = total *% 3 +% s;
    return total;
}

fn buildHelper(f: *Function, k: u32) !void {
    const u32_t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const e = try f.appendBlock();
    const v = try f.appendBlockParam(e, u32_t);
    const m = try mulConst(f, e, v, 2 * k + 3);
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, u32_t, .add, m, k)) });
}

fn buildFill(f: *Function, e: Block, acc_in: Value, n: usize) !Value {
    const u32_t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    var acc = acc_in;
    for (0..n) |i| acc = try f.appendArithImm(e, u32_t, .add, acc, @intCast(i % 1000 + 1));
    return acc;
}

/// Stores `v` in slot `k` of `out`. The store carries source line `100 + k`.
fn storeSlot(f: *Function, e: Block, out: Value, k: u32, v: Value, with_line: bool) !void {
    const ptr_t = try f.types.ptrGlobal();
    const at = try f.appendArithImm(e, ptr_t, .add, out, k * 4);
    try f.appendStore(e, v, at);
    if (!with_line) return;
    const insts = f.blockInsts(e);
    try f.addAttr(.{ .inst = insts[insts.len - 1] }, .{ .custom = .{
        .namespace = "debug",
        .key = "line",
        .value = .{ .int = 100 + k },
    } });
}

/// `far(x, out)`: five calls, three before, inside and after two regions that a branch must skip.
/// Each call result goes to a slot of `out`. The function returns a mix of the slots.
fn buildFar(f: *Function, with_global: bool) !void {
    const u32_t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_t = try f.types.intern(.bool);
    const ptr_t = try f.types.ptrGlobal();
    const entry = try f.appendBlock();
    const mid1 = try f.appendBlock();
    const end1 = try f.appendBlock();
    const mid2 = try f.appendBlock();
    const fin = try f.appendBlock();
    const x = try f.appendBlockParam(entry, u32_t);
    const out = try f.appendBlockParam(entry, ptr_t);

    const zero = try f.appendInst(entry, u32_t, .{ .iconst = 0 });
    for (0..helper_count) |k| {
        const at = try f.appendArithImm(entry, ptr_t, .add, out, @intCast(k * 4));
        try f.appendStore(entry, zero, at);
    }
    const r0 = try f.appendCall(entry, u32_t, "h0", &.{x});
    try storeSlot(f, entry, out, 0, r0, true);
    const b100 = try f.appendInst(entry, u32_t, .{ .iconst = 100 });
    const lt100 = try f.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = b100 } });
    try f.appendIf(entry, lt100, .{ .target = end1 }, .{ .target = mid1 });

    const half = fill_words / 2;
    const a1 = try buildFill(f, mid1, x, half);
    const c1 = try f.appendCall(mid1, u32_t, "h1", &.{a1});
    const a1b = try buildFill(f, mid1, c1, half);
    try storeSlot(f, mid1, out, 1, a1b, true);
    try f.setJump(mid1, end1, &.{});

    const r2 = try f.appendCall(end1, u32_t, "h2", &.{x});
    try storeSlot(f, end1, out, 2, r2, true);
    const b50 = try f.appendInst(end1, u32_t, .{ .iconst = 50 });
    const lt50 = try f.appendInst(end1, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = b50 } });
    try f.appendIf(end1, lt50, .{ .target = fin }, .{ .target = mid2 });

    const a2 = try buildFill(f, mid2, x, half);
    const c2 = try f.appendCall(mid2, u32_t, "h3", &.{a2});
    const a2b = try buildFill(f, mid2, c2, half);
    try storeSlot(f, mid2, out, 3, a2b, true);
    try f.setJump(mid2, fin, &.{});

    const r4 = try f.appendCall(fin, u32_t, "h4", &.{x});
    try storeSlot(f, fin, out, 4, r4, true);
    if (with_global) {
        const g = try f.appendGlobalAddr(fin, ptr_t, "tbl");
        const gv = try f.appendInst(fin, u32_t, .{ .load = .{ .ptr = g } });
        try f.appendStore(fin, gv, out);
    }
    var total = try f.appendInst(fin, u32_t, .{ .iconst = 0 });
    for (0..helper_count) |k| {
        const at = try f.appendArithImm(fin, ptr_t, .add, out, @intCast(k * 4));
        const l = try f.appendInst(fin, u32_t, .{ .load = .{ .ptr = at } });
        const t3 = try mulConst(f, fin, total, 3);
        total = try f.appendInst(fin, u32_t, .{ .arith = .{ .op = .add, .lhs = t3, .rhs = l } });
    }
    f.setTerminator(fin, .{ .ret = ir.function.Ret.one(total) });
}

fn wordOp(word: u32) !decode.Decoded {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, word, .little);
    return decode.decode(&bytes);
}

/// Every word of `code` that is `jal ra, 0` is a call relocation site, in the order of the calls.
fn checkRelocs(compiled: isel.Compiled) !void {
    var calls: usize = 0;
    for (compiled.relocs) |r| {
        if (r.kind != .call) continue;
        try std.testing.expectEqual(encode.jal(.x1, 0), compiled.code[r.offset]);
        try std.testing.expectEqualStrings(helper_names[calls], r.symbol);
        calls += 1;
    }
    try std.testing.expectEqual(@as(usize, helper_count), calls);
    var sites: usize = 0;
    for (compiled.code) |w| {
        if (w == encode.jal(.x1, 0)) sites += 1;
    }
    try std.testing.expectEqual(@as(usize, helper_count), sites);
}

/// Each line row starts at a store, because the line is set on a store.
fn checkLines(compiled: isel.Compiled) !void {
    try std.testing.expectEqual(@as(usize, helper_count), compiled.lines.len);
    for (compiled.lines, 0..) |row, k| {
        try std.testing.expectEqual(@as(u32, @intCast(100 + k)), row.line);
        const d = try wordOp(compiled.code[row.offset / 4]);
        try std.testing.expectEqual(decode.Op.sw, d.op);
    }
}

fn compileFar(f: *Function, caps: isel.ModelCaps, with_global: bool) !isel.Compiled {
    try buildFar(f, with_global);
    return isel.compileFunction(gpa, f, caps);
}

test "riscv64 relaxfar: call relocations follow a relaxed branch" {
    var f = Function.init(gpa);
    defer f.deinit();
    var compiled = try compileFar(&f, .{}, false);
    defer compiled.deinit(gpa);
    try checkRelocs(compiled);
}

test "riscv64 relaxfar: line rows follow a relaxed branch" {
    var f = Function.init(gpa);
    defer f.deinit();
    var compiled = try compileFar(&f, .{}, false);
    defer compiled.deinit(gpa);
    try checkLines(compiled);
}

test "rv32 relaxfar: call relocations follow a relaxed branch" {
    var f = Function.init(gpa);
    defer f.deinit();
    var compiled = try compileFar(&f, .{ .xlen = 32 }, false);
    defer compiled.deinit(gpa);
    try checkRelocs(compiled);
}

test "rv32 relaxfar: line rows follow a relaxed branch" {
    var f = Function.init(gpa);
    defer f.deinit();
    var compiled = try compileFar(&f, .{ .xlen = 32 }, false);
    defer compiled.deinit(gpa);
    try checkLines(compiled);
}

test "riscv64 relaxfar: an auipc and addi pair follows a relaxed branch" {
    var f = Function.init(gpa);
    defer f.deinit();
    var compiled = try compileFar(&f, .{}, true);
    defer compiled.deinit(gpa);
    var hi: ?isel.Reloc = null;
    var lo: ?isel.Reloc = null;
    for (compiled.relocs) |r| switch (r.kind) {
        .pcrel_hi20 => hi = r,
        .pcrel_lo12 => lo = r,
        else => {},
    };
    try std.testing.expectEqual(decode.Op.auipc, (try wordOp(compiled.code[hi.?.offset])).op);
    try std.testing.expectEqual(decode.Op.addi, (try wordOp(compiled.code[lo.?.offset])).op);
    try std.testing.expectEqual(hi.?.offset, lo.?.pair);
    try std.testing.expectEqual(hi.?.offset + 1, lo.?.offset);
}

/// Every `jal ra` in the linked `far` must land on the helper it calls, in order.
fn checkLinked(linked: link.Linked) !void {
    const far_at = linked.symbolOffset("far").?;
    var calls: usize = 0;
    for (linked.code[far_at..], far_at..) |w, at| {
        const d = try wordOp(w);
        if (d.op != .jal or d.rd != 1) continue;
        const target: i64 = @as(i64, @intCast(at)) + @divExact(d.imm, 4);
        try std.testing.expect(calls < helper_count);
        try std.testing.expectEqual(@as(i64, @intCast(linked.symbolOffset(helper_names[calls]).?)), target);
        calls += 1;
    }
    try std.testing.expectEqual(@as(usize, helper_count), calls);
}

test "riscv64 relaxfar: a linked module calls every helper" {
    var helpers: [helper_count]Function = undefined;
    var made: usize = 0;
    defer for (helpers[0..made]) |*h| h.deinit();
    var far = Function.init(gpa);
    defer far.deinit();
    try buildFar(&far, false);
    var module: link.Module = .{};
    defer module.deinit(gpa);
    for (&helpers, 0..) |*h, k| {
        h.* = Function.init(gpa);
        made += 1;
        try buildHelper(h, @intCast(k));
        try module.addFunction(gpa, helper_names[k], h);
    }
    try module.addFunction(gpa, "far", &far);
    var linked = try link.compileModule(gpa, &module);
    defer linked.deinit(gpa);
    try checkLinked(linked);
}

test "rv32 relaxfar: the linked tt-blackhole module runs and returns the host value" {
    var helpers: [helper_count]Function = undefined;
    var made: usize = 0;
    defer for (helpers[0..made]) |*h| h.deinit();
    var far = Function.init(gpa);
    defer far.deinit();
    try buildFar(&far, false);
    var module: link.Module = .{ .model = mm.modelFor(.@"tt-blackhole") };
    defer module.deinit(gpa);
    for (&helpers, 0..) |*h, k| {
        h.* = Function.init(gpa);
        made += 1;
        try buildHelper(h, @intCast(k));
        try module.addFunction(gpa, helper_names[k], h);
    }
    try module.addFunction(gpa, "far", &far);
    {
        var linked = try link.compileModule(gpa, &module);
        defer linked.deinit(gpa);
        try checkLinked(linked);
    }
    var b = run.Batch.init(gpa);
    defer b.deinit();
    const at = try b.addModule(&module, "far");
    for ([_]u32{ 0, 5, 49, 50, 70, 99, 100, 1000, 0xffff_ffff }) |x| {
        try b.expect(at, &.{ x, run.buffer }, farHost(x), try b.tagf("x = {d}", .{x}));
    }
    try b.runChecked(std.testing.io);
}

fn mulConst(f: *Function, e: Block, v: Value, c: i64) !Value {
    const u32_t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const k = try f.appendInst(e, u32_t, .{ .iconst = c });
    return f.appendInst(e, u32_t, .{ .arith = .{ .op = .mul, .lhs = v, .rhs = k } });
}
