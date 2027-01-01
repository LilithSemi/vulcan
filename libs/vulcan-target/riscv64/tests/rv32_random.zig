//! Random straight line RV32 functions over the integer operations. A generator with a fixed seed
//! builds each function and computes its value for several inputs with Zig integers while it builds.
//! Every value feeds the result through a hash, so one wrong operation changes the answer.

const std = @import("std");
const ir = @import("vulcan-ir");
const run = @import("rv32_run.zig");
const host = @import("rv32_host.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const BinOp = ir.function.BinOp;
const Ty = run.Ty;

const gpa = std.testing.allocator;
const inputs = 5;
const function_count = 500;

const Entry = struct { v: Value, t: Ty, h: [inputs]i64, konst: bool = false };

const Gen = struct {
    f: *Function,
    e: ir.function.Block,
    rng: std.Random,
    pool: std.ArrayList(Entry) = .empty,

    fn deinit(g: *Gen) void {
        g.pool.deinit(gpa);
    }

    fn pick(g: *Gen) Entry {
        return g.pool.items[g.rng.uintLessThan(usize, g.pool.items.len)];
    }

    fn pickOf(g: *Gen, t: Ty) ?Entry {
        var n: usize = 0;
        for (g.pool.items) |p| n += @intFromBool(p.t == t);
        if (n == 0) return null;
        var k = g.rng.uintLessThan(usize, n);
        for (g.pool.items) |p| {
            if (p.t != t) continue;
            if (k == 0) return p;
            k -= 1;
        }
        unreachable;
    }

    fn add(g: *Gen, v: Value, t: Ty, h: [inputs]i64) !Entry {
        const entry: Entry = .{ .v = v, .t = t, .h = h };
        try g.pool.append(gpa, entry);
        return entry;
    }

    fn constant(g: *Gen, t: Ty) !Entry {
        const edge = [_]i64{ 0, 1, 2, -1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 2047, 2048, -2048, -2049 };
        const k: i64 = if (g.rng.boolean()) edge[g.rng.uintLessThan(usize, edge.len)] else g.rng.int(i32);
        const v = try g.f.appendInst(g.e, try t.ir(g.f), .{ .iconst = k });
        var entry = try g.add(v, t, @splat(t.wrap(k)));
        entry.konst = true;
        g.pool.items[g.pool.items.len - 1].konst = true;
        return entry;
    }

    fn operand(g: *Gen, t: Ty) !Entry {
        return g.pickOf(t) orelse g.constant(t);
    }

    /// A value of type `t` that is not a constant, made by converting a random one that is not.
    fn fresh(g: *Gen, t: Ty) !Entry {
        var x = g.pick();
        while (x.konst) x = g.pick();
        const v = try g.f.appendInst(g.e, try t.ir(g.f), .{ .convert = .{ .value = x.v } });
        var h: [inputs]i64 = undefined;
        for (&h, x.h) |*o, a| o.* = t.wrap(a);
        return g.add(v, t, h);
    }

    /// Two constant operands are avoided, since legalization folds them without wrapping to the type.
    fn binary(g: *Gen, op: BinOp, t: Ty, l_in: Entry, r: Entry) !Entry {
        const l = if (l_in.konst and r.konst) try g.fresh(t) else l_in;
        const ty = try t.ir(g.f);
        const v = try g.f.appendInst(g.e, ty, .{ .arith = .{ .op = op, .lhs = l.v, .rhs = r.v } });
        var h: [inputs]i64 = undefined;
        for (&h, l.h, r.h) |*x, a, b| x.* = host.bin(t, op, a, b).?;
        return g.add(v, t, h);
    }

    fn step(g: *Gen) !void {
        const t = Ty.ints[g.rng.uintLessThan(usize, Ty.ints.len)];
        const ty = try t.ir(g.f);
        switch (g.rng.uintLessThan(u8, 10)) {
            0, 1, 2, 3 => {
                const ops = [_]BinOp{ .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .mulh };
                const op = ops[g.rng.uintLessThan(usize, ops.len)];
                _ = try g.binary(op, t, try g.operand(t), try g.operand(t));
            },
            4 => {
                // The divisor has its low bit set, so it is never zero.
                const one = try g.f.appendInst(g.e, ty, .{ .iconst = 1 });
                const d = try g.operand(t);
                var one_entry = try g.add(one, t, @splat(1));
                one_entry.konst = true;
                const odd = try g.binary(.bit_or, t, d, one_entry);
                _ = try g.binary(if (g.rng.boolean()) .div else .rem, t, try g.operand(t), odd);
            },
            5 => {
                // A shift by a variable amount in 0 to 31.
                const x = try g.operand(t);
                const src = try g.operand(t);
                const amount = try g.f.appendArithImm(g.e, ty, .bit_and, src.v, 31);
                var h: [inputs]i64 = undefined;
                for (&h, src.h) |*o, a| o.* = host.bin(t, .bit_and, a, 31).?;
                const amount_entry = try g.add(amount, t, h);
                _ = try g.binary(if (g.rng.boolean()) .shl else .shr, t, x, amount_entry);
            },
            6 => {
                const x = try g.operand(t);
                const ops = [_]BinOp{ .add, .sub, .bit_and, .bit_or, .bit_xor, .shl, .shr };
                const op = ops[g.rng.uintLessThan(usize, ops.len)];
                const imm: i64 = switch (op) {
                    .shl, .shr => g.rng.uintLessThan(u8, 32),
                    else => g.rng.intRangeAtMost(i64, -2047, 2047),
                };
                const v = try g.f.appendArithImm(g.e, ty, op, x.v, imm);
                var h: [inputs]i64 = undefined;
                for (&h, x.h) |*o, a| o.* = host.bin(t, op, a, imm).?;
                _ = try g.add(v, t, h);
            },
            7 => {
                const ops = host.cmp_ops;
                const op = ops[g.rng.uintLessThan(usize, ops.len)];
                const l = try g.operand(t);
                const r = try g.operand(t);
                const bool_t = try g.f.types.intern(.bool);
                const v = try g.f.appendInst(g.e, bool_t, .{ .icmp = .{ .op = op, .lhs = l.v, .rhs = r.v } });
                var h: [inputs]i64 = undefined;
                for (&h, l.h, r.h) |*o, a, b| o.* = @intFromBool(host.cmp(t, op, a, b));
                _ = try g.add(v, .bool, h);
            },
            8 => {
                const c = g.pickOf(.bool) orelse return;
                const a = try g.operand(t);
                const b = try g.operand(t);
                const v = try g.f.appendInst(g.e, ty, .{ .select = .{ .cond = c.v, .then = a.v, .@"else" = b.v } });
                var h: [inputs]i64 = undefined;
                for (&h, c.h, a.h, b.h) |*o, k, x, y| o.* = if (k != 0) x else y;
                _ = try g.add(v, t, h);
            },
            else => {
                const x = g.pick();
                const v = try g.f.appendInst(g.e, ty, .{ .convert = .{ .value = x.v } });
                var h: [inputs]i64 = undefined;
                for (&h, x.h) |*o, a| o.* = t.wrap(a);
                _ = try g.add(v, t, h);
            },
        }
    }
};

test "rv32 random straight line functions agree with Zig integer arithmetic" {
    var b = run.Batch.init(gpa);
    defer b.deinit();
    var prng = std.Random.DefaultPrng.init(0x7b32_c0de);
    const rng = prng.random();
    var calls: usize = 0;
    for (0..function_count) |n| {
        var f = Function.init(gpa);
        defer f.deinit();
        const e = try f.appendBlock();
        var g: Gen = .{ .f = &f, .e = e, .rng = rng };
        defer g.deinit();

        const param_count = rng.intRangeAtMost(usize, 1, 4);
        var args: [inputs][4]u32 = undefined;
        for (0..param_count) |_| {
            const t = Ty.ints[rng.uintLessThan(usize, Ty.ints.len)];
            const v = try f.appendBlockParam(e, try t.ir(&f));
            var h: [inputs]i64 = undefined;
            for (&h, 0..) |*o, k| {
                const edge = [_]i64{ 0, 1, -1, t.wrap(0x8000_0000), 0x7f };
                o.* = t.wrap(if (rng.uintLessThan(u8, 3) == 0) edge[k] else rng.int(i32));
                args[k][g.pool.items.len] = t.reg(o.*);
            }
            _ = try g.add(v, t, h);
        }
        const steps = rng.intRangeAtMost(usize, 4, 28);
        for (0..steps) |_| try g.step();

        // The result hashes every value: acc = acc * 31 + value, in u32.
        const u32_t = try Ty.u32.ir(&f);
        var acc = try f.appendInst(e, u32_t, .{ .iconst = 17 });
        var want: [inputs]u32 = @splat(17);
        for (g.pool.items) |p| {
            const c = try f.appendInst(e, u32_t, .{ .convert = .{ .value = p.v } });
            const m = try f.appendArithImm(e, u32_t, .bit_xor, acc, 0x5a5);
            const mm = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .mul, .lhs = m, .rhs = try f.appendInst(e, u32_t, .{ .iconst = 31 }) } });
            acc = try f.appendInst(e, u32_t, .{ .arith = .{ .op = .add, .lhs = mm, .rhs = c } });
            for (&want, p.h) |*w, h| w.* = ((w.* ^ 0x5a5) *% 31) +% Ty.u32.reg(h);
        }
        f.setTerminator(e, .{ .ret = ir.function.Ret.one(acc) });

        const entry = try b.addFunc(&f);
        const tag = try b.tagf("function {d}", .{n});
        for (0..inputs) |k| {
            try b.expect(entry, args[k][0..param_count], want[k], tag);
            calls += 1;
        }
    }
    try std.testing.expect(calls >= 500 * inputs);
    try b.runChecked(std.testing.io);
}
