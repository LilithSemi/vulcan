//! A matrix product for the ET-SoC-1: `y[r][o] = sum over k of W[o][k] * x[r][k]`.
//!
//! `W` is bf16 and is widened to f32 on load. `x` and `y` are f32. Every hart owns whole
//! panels of 16 output rows, so no two harts write the same result and no hart sums over
//! another. The kernel uses the 8 lane vector unit only.
//!
//! W layout (`packWeights`): panels of 16 output rows. A panel holds one block of 512 bytes
//! for each 16 input columns. A block holds 16 output rows of 8 words. Word `i` of a row
//! holds column `i` in its low half and column `i + 8` in its high half. One vector load
//! then gives eight words, and a shift and a mask give two f32 vectors that pair with two
//! plain loads of `x`.

const std = @import("std");
const ir = @import("vulcan-ir");
const isel = @import("isel.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;

/// Rows of `x` one launch takes at most.
pub const max_rows: i64 = 32;
/// Output rows in one panel. One panel row of `y` is one cache line.
pub const panel: usize = 16;
/// Bytes of one block: 16 output rows of 32 bytes.
pub const block_bytes: usize = 512;

/// What a hart returns. A negative value is an error to the firmware.
pub const Status = struct {
    pub const ok: i64 = 0;
    pub const shape: i64 = -1;
    pub const stride: i64 = -2;
    pub const alignment: i64 = -3;
    pub const geometry: i64 = -4;
};

/// The argument structure. The kernel takes its address as the only parameter, and the
/// launch shape words follow that address in the parameter block.
pub const Args = extern struct {
    w: u64,
    x: u64,
    y: u64,
    outs: u64,
    ins: u64,
    rows: u64,
    /// Low 32 bits: elements between two rows of `x`. High 32 bits: elements between two
    /// rows of `y`, a multiple of 16.
    strides: u64,
    /// Low 32 bits: minions of a shire that work, 1 to 32. High 32 bits: harts of a minion
    /// that work, 1 or 2.
    geometry: u64,
    /// Address of the timing records, 64 bytes for each hart, when the kernel was built with
    /// `Config.timing`. Hart `h` of shire `s` writes record `s * 64 + h`.
    timing: u64,
};

/// Words of a timing record, in order: the cycle counter at entry, after the plan, at the end,
/// the panels of the hart, the end of row group 0 and of row group 1 of the first panel, and
/// `timing_done` when the hart reached its end. The counter is `hpmcounter3`.
pub const timing_done: u64 = 0x7a7a;

pub fn packPair(low: u32, high: u32) u64 {
    return @as(u64, high) << 32 | low;
}

pub const Config = struct {
    /// Output rows that share one pass over `x`. Divides 16.
    out_tile: u32 = 2,
    /// Rows of `x` that share one pass over `W`.
    row_tile: u32 = 2,
    /// Lay the panel out as one stream for each group of `out_tile` rows, see
    /// `packWeightsStream`.
    stream: bool = false,
    /// Cache level for a prefetch of the next 16 blocks of the stream, or a negative value
    /// for none. Needs `stream`.
    prefetch_level: i32 = -1,
    /// Write a timing record for each hart.
    timing: bool = false,
};

pub fn panelCount(outs: usize) usize {
    return (outs + panel - 1) / panel;
}

pub fn blockCount(ins: usize) usize {
    return (ins + 15) / 16;
}

pub fn packedBytes(outs: usize, ins: usize) usize {
    return panelCount(outs) * blockCount(ins) * block_bytes;
}

/// Writes `w` (`outs` rows of `ins` bf16 values) in the kernel layout. `dst` is zero filled
/// first, so padding columns and rows are zero.
pub fn packWeights(dst: []u8, w: []const u16, outs: usize, ins: usize) void {
    std.debug.assert(dst.len == packedBytes(outs, ins));
    std.debug.assert(w.len == outs * ins);
    @memset(dst, 0);
    const blocks = blockCount(ins);
    for (0..outs) |o| {
        const p = o / panel;
        for (0..ins) |k| {
            const kb = k / 16;
            const c = k % 16;
            const at = ((p * blocks + kb) * 16 + o % panel) * 32 + (c % 8) * 4 + (c / 8) * 2;
            std.mem.writeInt(u16, dst[at..][0..2], w[o * ins + k], .little);
        }
    }
}

/// Like `packWeights`, but a panel holds one stream for each group of `out_tile` rows: for
/// each block of 16 columns, the 32 byte rows of the group follow each other. A hart that
/// works on one group then reads lines in address order.
pub fn packWeightsStream(dst: []u8, w: []const u16, outs: usize, ins: usize, out_tile: usize) void {
    std.debug.assert(dst.len == packedBytes(outs, ins));
    std.debug.assert(w.len == outs * ins);
    std.debug.assert(out_tile >= 1 and panel % out_tile == 0);
    @memset(dst, 0);
    const blocks = blockCount(ins);
    for (0..outs) |o| {
        const p = o / panel;
        const row = o % panel;
        for (0..ins) |k| {
            const kb = k / 16;
            const c = k % 16;
            const at = p * blocks * block_bytes + ((row / out_tile) * blocks + kb) * out_tile * 32 + (row % out_tile) * 32 + (c % 8) * 4 + (c / 8) * 2;
            std.mem.writeInt(u16, dst[at..][0..2], w[o * ins + k], .little);
        }
    }
}

const Gen = struct {
    f: *Function,
    i64_t: ir.types.Type,
    i32_t: ir.types.Type,
    u16_t: ir.types.Type,
    f32_t: ir.types.Type,
    v8f: ir.types.Type,
    v8i: ir.types.Type,
    ptr_t: ir.types.Type,
    bool_t: ir.types.Type,

    fn init(f: *Function) !Gen {
        const f32_t = try f.types.intern(.{ .float = .f32 });
        const i32_t = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        return .{
            .f = f,
            .i64_t = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }),
            .i32_t = i32_t,
            .u16_t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 16 } }),
            .f32_t = f32_t,
            .v8f = try f.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } }),
            .v8i = try f.types.intern(.{ .vector = .{ .len = 8, .elem = i32_t } }),
            .ptr_t = try f.types.ptrGlobal(),
            .bool_t = try f.types.intern(.bool),
        };
    }

    fn k(g: Gen, b: Block, v: i64) !Value {
        return g.f.appendInst(b, g.i64_t, .{ .iconst = v });
    }
    fn add(g: Gen, b: Block, l: Value, r: Value) !Value {
        return g.f.appendInst(b, g.i64_t, .{ .arith = .{ .op = .add, .lhs = l, .rhs = r } });
    }
    fn sub(g: Gen, b: Block, l: Value, r: Value) !Value {
        return g.f.appendInst(b, g.i64_t, .{ .arith = .{ .op = .sub, .lhs = l, .rhs = r } });
    }
    fn mul(g: Gen, b: Block, l: Value, r: Value) !Value {
        return g.f.appendInst(b, g.i64_t, .{ .arith = .{ .op = .mul, .lhs = l, .rhs = r } });
    }
    fn imm(g: Gen, b: Block, op: ir.function.BinOp, l: Value, v: i64) !Value {
        return g.f.appendArithImm(b, g.i64_t, op, l, v);
    }
    fn cmp(g: Gen, b: Block, op: ir.function.CmpOp, l: Value, r: Value) !Value {
        return g.f.appendInst(b, g.bool_t, .{ .icmp = .{ .op = op, .lhs = l, .rhs = r } });
    }
    fn sel(g: Gen, b: Block, ty: ir.types.Type, c: Value, t: Value, e: Value) !Value {
        return g.f.appendInst(b, ty, .{ .select = .{ .cond = c, .then = t, .@"else" = e } });
    }
    fn min(g: Gen, b: Block, l: Value, r: Value) !Value {
        return g.sel(b, g.i64_t, try g.cmp(b, .lt, l, r), l, r);
    }
    /// 1 when `c`, else 0.
    fn flag(g: Gen, b: Block, c: Value) !Value {
        return g.sel(b, g.i64_t, c, try g.k(b, 1), try g.k(b, 0));
    }
    fn ptrAdd(g: Gen, b: Block, p: Value, off: Value) !Value {
        return g.f.appendInst(b, g.ptr_t, .{ .arith = .{ .op = .add, .lhs = p, .rhs = off } });
    }
    fn ptrImm(g: Gen, b: Block, p: Value, off: i64) !Value {
        return g.f.appendArithImm(b, g.ptr_t, .add, p, off);
    }
    fn splat(g: Gen, b: Block, ty: ir.types.Type, s: Value) !Value {
        const lanes: [8]Value = @splat(s);
        return g.f.appendInst(b, ty, .{ .struct_new = .{ .fields = try g.f.internValueList(&lanes) } });
    }
    fn load(g: Gen, b: Block, ty: ir.types.Type, p: Value) !Value {
        return g.f.appendInst(b, ty, .{ .load = .{ .ptr = p } });
    }
    /// `acc + l * r`, the multiply right before the add so the two fuse.
    fn fma(g: Gen, b: Block, ty: ir.types.Type, l: Value, r: Value, acc: Value) !Value {
        const p = try g.f.appendInst(b, ty, .{ .arith = .{ .op = .mul, .lhs = l, .rhs = r } });
        return g.f.appendInst(b, ty, .{ .arith = .{ .op = .add, .lhs = p, .rhs = acc } });
    }
};

/// Builds the program into `func`. It returns a `Status` value.
pub fn build(func: *Function, cfg: Config) !void {
    const O: usize = cfg.out_tile;
    const R: usize = cfg.row_tile;
    std.debug.assert(O >= 1 and O <= 8 and 16 % O == 0);
    std.debug.assert(R >= 1 and R <= 8);
    const g = try Gen.init(func);

    const entry = try func.appendBlock();
    const args = try func.appendBlockParam(entry, g.ptr_t);
    const tid = try func.appendBlockParam(entry, g.i64_t);
    const sid = try func.appendBlockParam(entry, g.i64_t);
    const gx = try func.appendBlockParam(entry, g.i64_t);
    const w = try g.load(entry, g.ptr_t, args);
    const x = try g.load(entry, g.ptr_t, try g.ptrImm(entry, args, 8));
    const y = try g.load(entry, g.ptr_t, try g.ptrImm(entry, args, 16));
    const outs = try g.load(entry, g.i64_t, try g.ptrImm(entry, args, 24));
    const ins = try g.load(entry, g.i64_t, try g.ptrImm(entry, args, 32));
    const rows = try g.load(entry, g.i64_t, try g.ptrImm(entry, args, 40));
    const strides = try g.load(entry, g.i64_t, try g.ptrImm(entry, args, 48));
    const geometry = try g.load(entry, g.i64_t, try g.ptrImm(entry, args, 56));
    const timing = try g.load(entry, g.ptr_t, try g.ptrImm(entry, args, 64));
    const t0: ?Value = if (cfg.timing) try func.appendCall(entry, g.i64_t, isel.et_cycle_counter, &.{}) else null;
    const xs = try g.imm(entry, .shr, try g.imm(entry, .shl, strides, 32), 32);
    const ys = try g.imm(entry, .shr, strides, 32);
    const mins = try g.imm(entry, .shr, try g.imm(entry, .shl, geometry, 32), 32);
    const thr = try g.imm(entry, .shr, geometry, 32);
    const gpu = @import("vulcan-gpu");
    try gpu.attrs.setBuiltin(func, tid, .thread_id_x);
    try gpu.attrs.setBuiltin(func, sid, .block_id_x);
    try gpu.attrs.setBuiltin(func, gx, .grid_dim_x);
    try gpu.attrs.setLocalSize(func, .{ 64, 1, 1 });

    const zero = try g.k(entry, 0);
    const dummy = try func.appendInst(entry, g.ptr_t, .{ .alloca = .{ .elem = g.f32_t } });
    const dummy8 = try func.appendInst(entry, g.ptr_t, .{ .alloca = .{ .elem = g.i64_t } });

    // Argument checks. The first error in this order wins.
    const wi = try func.appendInst(entry, g.i64_t, .{ .unary = .{ .op = .reinterpret, .value = w } });
    const xi = try func.appendInst(entry, g.i64_t, .{ .unary = .{ .op = .reinterpret, .value = x } });
    const yi = try func.appendInst(entry, g.i64_t, .{ .unary = .{ .op = .reinterpret, .value = y } });
    const one = try g.k(entry, 1);
    var shape = try g.flag(entry, try g.cmp(entry, .lt, outs, one));
    shape = try g.add(entry, shape, try g.flag(entry, try g.cmp(entry, .lt, ins, one)));
    shape = try g.add(entry, shape, try g.flag(entry, try g.cmp(entry, .lt, rows, one)));
    shape = try g.add(entry, shape, try g.flag(entry, try g.cmp(entry, .gt, rows, try g.k(entry, max_rows))));
    var stride = try g.flag(entry, try g.cmp(entry, .lt, xs, ins));
    stride = try g.add(entry, stride, try g.flag(entry, try g.cmp(entry, .lt, ys, outs)));
    var align_bad = try g.flag(entry, try g.cmp(entry, .ne, try g.imm(entry, .bit_and, wi, 63), zero));
    align_bad = try g.add(entry, align_bad, try g.flag(entry, try g.cmp(entry, .ne, try g.imm(entry, .bit_and, yi, 63), zero)));
    align_bad = try g.add(entry, align_bad, try g.flag(entry, try g.cmp(entry, .ne, try g.imm(entry, .bit_and, xi, 3), zero)));
    align_bad = try g.add(entry, align_bad, try g.flag(entry, try g.cmp(entry, .ne, try g.imm(entry, .bit_and, ys, 15), zero)));
    var geom = try g.flag(entry, try g.cmp(entry, .lt, gx, one));
    geom = try g.add(entry, geom, try g.flag(entry, try g.cmp(entry, .gt, gx, try g.k(entry, 32))));
    geom = try g.add(entry, geom, try g.flag(entry, try g.cmp(entry, .lt, mins, one)));
    geom = try g.add(entry, geom, try g.flag(entry, try g.cmp(entry, .gt, mins, try g.k(entry, 32))));
    geom = try g.add(entry, geom, try g.flag(entry, try g.cmp(entry, .lt, thr, one)));
    geom = try g.add(entry, geom, try g.flag(entry, try g.cmp(entry, .gt, thr, try g.k(entry, 2))));
    var code = zero;
    code = try g.sel(entry, g.i64_t, try g.cmp(entry, .ne, geom, zero), try g.k(entry, Status.geometry), code);
    code = try g.sel(entry, g.i64_t, try g.cmp(entry, .ne, align_bad, zero), try g.k(entry, Status.alignment), code);
    code = try g.sel(entry, g.i64_t, try g.cmp(entry, .ne, stride, zero), try g.k(entry, Status.stride), code);
    code = try g.sel(entry, g.i64_t, try g.cmp(entry, .ne, shape, zero), try g.k(entry, Status.shape), code);

    const b_fail = try func.appendBlock();
    const b_zero = try func.appendBlock();
    const b_act = try func.appendBlock();
    try func.appendIf(entry, try g.cmp(entry, .ne, code, zero), .{ .target = b_fail }, .{ .target = b_act });
    func.setTerminator(b_fail, .{ .ret = ir.function.Ret.one(code) });
    func.setTerminator(b_zero, .{ .ret = ir.function.Ret.one(try g.k(b_zero, 0)) });

    // Which panels this hart owns.
    const mn = try g.imm(b_act, .shr, tid, 1);
    const ht = try g.imm(b_act, .bit_and, tid, 1);
    const on = try g.cmp(b_act, .lt, mn, mins);
    const ot = try g.cmp(b_act, .lt, ht, thr);
    const act = try g.add(b_act, try g.flag(b_act, on), try g.flag(b_act, ot));
    const b_plan = try func.appendBlock();
    try func.appendIf(b_act, try g.cmp(b_act, .eq, act, try g.k(b_act, 2)), .{ .target = b_plan }, .{ .target = b_zero });

    const wk = try g.add(b_plan, try g.mul(b_plan, try g.add(b_plan, try g.mul(b_plan, sid, mins), mn), thr), ht);
    const nw = try g.mul(b_plan, try g.mul(b_plan, gx, mins), thr);
    const panels = try g.imm(b_plan, .shr, try g.imm(b_plan, .add, outs, 15), 4);
    const base = try func.appendInst(b_plan, g.i64_t, .{ .arith = .{ .op = .div, .lhs = panels, .rhs = nw } });
    const rem = try func.appendInst(b_plan, g.i64_t, .{ .arith = .{ .op = .rem, .lhs = panels, .rhs = nw } });
    const lo = try g.add(b_plan, try g.mul(b_plan, wk, base), try g.min(b_plan, wk, rem));
    const cnt = try g.add(b_plan, base, try g.flag(b_plan, try g.cmp(b_plan, .lt, wk, rem)));
    const hi = try g.add(b_plan, lo, cnt);
    const kfull = try g.imm(b_plan, .shr, ins, 4);
    const tail = try g.imm(b_plan, .bit_and, ins, 15);
    const blocks = try g.imm(b_plan, .shr, try g.imm(b_plan, .add, ins, 15), 4);
    const panel_bytes = try g.imm(b_plan, .shl, blocks, 9);
    const xs4 = try g.imm(b_plan, .shl, xs, 2);
    const ys4 = try g.imm(b_plan, .shl, ys, 2);
    const lastrow = try g.sub(b_plan, rows, one);
    const b_phdr = try func.appendBlock();
    const b_done = try func.appendBlock();
    var rec: Value = undefined;
    if (cfg.timing) {
        const hid = try g.add(b_plan, try g.imm(b_plan, .shl, sid, 6), tid);
        rec = try g.ptrAdd(b_plan, timing, try g.imm(b_plan, .shl, hid, 6));
        const tp = try func.appendCall(b_plan, g.i64_t, isel.et_cycle_counter, &.{});
        try func.appendStore(b_plan, t0.?, rec);
        try func.appendStore(b_plan, tp, try g.ptrImm(b_plan, rec, 8));
        try func.appendStore(b_plan, cnt, try g.ptrImm(b_plan, rec, 24));
    }
    try func.appendIf(b_plan, try g.cmp(b_plan, .gt, cnt, zero), .{ .target = b_phdr, .args = &.{lo} }, .{ .target = b_zero });

    // Panel loop.
    const p = try func.appendBlockParam(b_phdr, g.i64_t);
    const b_pbody = try func.appendBlock();
    try func.appendIf(b_phdr, try g.cmp(b_phdr, .lt, p, hi), .{ .target = b_pbody }, .{ .target = b_done });
    if (cfg.timing) {
        const te = try func.appendCall(b_done, g.i64_t, isel.et_cycle_counter, &.{});
        try func.appendStore(b_done, te, try g.ptrImm(b_done, rec, 16));
        try func.appendStore(b_done, try g.k(b_done, @intCast(timing_done)), try g.ptrImm(b_done, rec, 48));
    }
    try func.setJump(b_done, b_zero, &.{});
    const p16 = try g.imm(b_pbody, .shl, p, 4);
    const o_cnt = try g.min(b_pbody, try g.k(b_pbody, 16), try g.sub(b_pbody, outs, p16));
    const wpan = try g.ptrAdd(b_pbody, w, try g.mul(b_pbody, p, panel_bytes));
    const b_rhdr = try func.appendBlock();
    try func.setJump(b_pbody, b_rhdr, &.{try g.k(b_pbody, 0)});
    const b_pnext = try func.appendBlock();
    try func.setJump(b_pnext, b_phdr, &.{try g.imm(b_pnext, .add, p, 1)});

    // Row group loop.
    const r0 = try func.appendBlockParam(b_rhdr, g.i64_t);
    const b_rbody = try func.appendBlock();
    try func.appendIf(b_rhdr, try g.cmp(b_rhdr, .lt, r0, rows), .{ .target = b_rbody }, .{ .target = b_pnext });
    var xrow: [8]Value = undefined;
    for (0..R) |ri| {
        const rr = try g.min(b_rbody, try g.imm(b_rbody, .add, r0, @intCast(ri)), lastrow);
        xrow[ri] = try g.ptrAdd(b_rbody, x, try g.mul(b_rbody, rr, xs4));
    }
    const b_ohdr = try func.appendBlock();
    try func.setJump(b_rbody, b_ohdr, &.{try g.k(b_rbody, 0)});
    const b_rnext = try func.appendBlock();
    if (cfg.timing) {
        const tq = try func.appendCall(b_rnext, g.i64_t, isel.et_cycle_counter, &.{});
        const first = try g.cmp(b_rnext, .eq, p, lo);
        const at0 = try g.sel(b_rnext, g.ptr_t, try g.cmp(b_rnext, .eq, try g.add(b_rnext, try g.flag(b_rnext, first), try g.flag(b_rnext, try g.cmp(b_rnext, .eq, r0, zero))), try g.k(b_rnext, 2)), try g.ptrImm(b_rnext, rec, 32), dummy8);
        try func.appendStore(b_rnext, tq, at0);
        const at1 = try g.sel(b_rnext, g.ptr_t, try g.cmp(b_rnext, .eq, try g.add(b_rnext, try g.flag(b_rnext, first), try g.flag(b_rnext, try g.cmp(b_rnext, .eq, r0, try g.k(b_rnext, @intCast(R))))), try g.k(b_rnext, 2)), try g.ptrImm(b_rnext, rec, 40), dummy8);
        try func.appendStore(b_rnext, tq, at1);
    }
    try func.setJump(b_rnext, b_rhdr, &.{try g.imm(b_rnext, .add, r0, @intCast(R))});

    // Output row group loop.
    const o0 = try func.appendBlockParam(b_ohdr, g.i64_t);
    const b_obody = try func.appendBlock();
    try func.appendIf(b_ohdr, try g.cmp(b_ohdr, .lt, o0, o_cnt), .{ .target = b_obody }, .{ .target = b_rnext });

    const fz = try func.appendInst(b_obody, g.f32_t, .{ .fconst = 0.0 });
    const vzero = try g.splat(b_obody, g.v8f, fz);
    var wp0: [8]Value = undefined;
    for (0..O) |oi| {
        if (cfg.stream) {
            const group = try g.imm(b_obody, .shl, try g.mul(b_obody, o0, blocks), 5);
            wp0[oi] = try g.ptrAdd(b_obody, wpan, try g.imm(b_obody, .add, group, @intCast(oi * 32)));
        } else {
            const orow = try g.imm(b_obody, .add, o0, @intCast(oi));
            wp0[oi] = try g.ptrAdd(b_obody, wpan, try g.imm(b_obody, .shl, orow, 5));
        }
    }

    // Vector loop over full blocks of 16 columns.
    const b_khdr = try func.appendBlock();
    var kargs: std.ArrayList(Value) = .empty;
    defer kargs.deinit(func.allocator);
    try kargs.append(func.allocator, try g.k(b_obody, 0));
    for (0..O) |oi| try kargs.append(func.allocator, wp0[oi]);
    for (0..R) |ri| try kargs.append(func.allocator, xrow[ri]);
    for (0..O * R) |_| try kargs.append(func.allocator, vzero);
    try func.setJump(b_obody, b_khdr, kargs.items);

    const kb = try func.appendBlockParam(b_khdr, g.i64_t);
    var wp: [8]Value = undefined;
    var xp: [8]Value = undefined;
    var acc: [64]Value = undefined;
    for (0..O) |oi| wp[oi] = try func.appendBlockParam(b_khdr, g.ptr_t);
    for (0..R) |ri| xp[ri] = try func.appendBlockParam(b_khdr, g.ptr_t);
    for (0..O * R) |i| acc[i] = try func.appendBlockParam(b_khdr, g.v8f);
    const b_kbody = try func.appendBlock();
    const b_thdr0 = try func.appendBlock();
    try func.appendIf(b_khdr, try g.cmp(b_khdr, .lt, kb, kfull), .{ .target = b_kbody }, .{ .target = b_thdr0 });

    // Loop body. With a prefetch, the first block of every 16 asks for the next 16.
    const step_bytes: usize = if (cfg.stream) O * 32 else block_bytes;
    const b_kcore = try func.appendBlock();
    if (cfg.prefetch_level >= 0) {
        std.debug.assert(cfg.stream and O <= 2);
        const b_pf = try func.appendBlock();
        const at_chunk = try g.cmp(b_kbody, .eq, try g.imm(b_kbody, .bit_and, kb, 15), zero);
        try func.appendIf(b_kbody, at_chunk, .{ .target = b_pf }, .{ .target = b_kcore });
        const next = try func.appendInst(b_pf, g.i64_t, .{ .unary = .{ .op = .reinterpret, .value = try g.ptrImm(b_pf, wp[0], @intCast(16 * step_bytes)) } });
        const line = try g.imm(b_pf, .shl, try g.imm(b_pf, .shr, next, 6), 6);
        const lines: i64 = @intCast(16 * step_bytes / 64);
        const enc = try g.add(b_pf, line, try g.k(b_pf, (@as(i64, cfg.prefetch_level) << 58) + lines - 1));
        _ = try func.appendCall(b_pf, g.i64_t, isel.et_prefetch, &.{ enc, try g.k(b_pf, 64) });
        try func.setJump(b_pf, b_kcore, &.{});
    } else {
        try func.setJump(b_kbody, b_kcore, &.{});
    }
    // Loop body.
    const c16 = try g.splat(b_obody, g.v8i, try func.appendInst(b_obody, g.i32_t, .{ .iconst = 16 }));
    const cmask = try g.splat(b_obody, g.v8i, try func.appendInst(b_obody, g.i32_t, .{ .iconst = -65536 }));
    var xa: [8]Value = undefined;
    var xb: [8]Value = undefined;
    for (0..R) |ri| {
        xa[ri] = try g.load(b_kcore, g.v8f, xp[ri]);
        xb[ri] = try g.load(b_kcore, g.v8f, try g.ptrImm(b_kcore, xp[ri], 32));
    }
    var nacc: [64]Value = undefined;
    for (0..O) |oi| {
        const wv = try g.load(b_kcore, g.v8i, wp[oi]);
        const lo_i = try func.appendInst(b_kcore, g.v8i, .{ .arith = .{ .op = .shl, .lhs = wv, .rhs = c16 } });
        const hi_i = try func.appendInst(b_kcore, g.v8i, .{ .arith = .{ .op = .bit_and, .lhs = wv, .rhs = cmask } });
        const lo_f = try func.appendInst(b_kcore, g.v8f, .{ .unary = .{ .op = .reinterpret, .value = lo_i } });
        const hi_f = try func.appendInst(b_kcore, g.v8f, .{ .unary = .{ .op = .reinterpret, .value = hi_i } });
        for (0..R) |ri| {
            const a1 = try g.fma(b_kcore, g.v8f, lo_f, xa[ri], acc[oi * R + ri]);
            nacc[oi * R + ri] = try g.fma(b_kcore, g.v8f, hi_f, xb[ri], a1);
        }
    }
    var nargs: std.ArrayList(Value) = .empty;
    defer nargs.deinit(func.allocator);
    try nargs.append(func.allocator, try g.imm(b_kcore, .add, kb, 1));
    for (0..O) |oi| try nargs.append(func.allocator, try g.ptrImm(b_kcore, wp[oi], @intCast(step_bytes)));
    for (0..R) |ri| try nargs.append(func.allocator, try g.ptrImm(b_kcore, xp[ri], 64));
    for (0..O * R) |i| try nargs.append(func.allocator, nacc[i]);
    try func.setJump(b_kcore, b_khdr, nargs.items);

    // Scalar loop over the last columns.
    const fz2 = try func.appendInst(b_thdr0, g.f32_t, .{ .fconst = 0.0 });
    const b_thdr = try func.appendBlock();
    var targs: std.ArrayList(Value) = .empty;
    defer targs.deinit(func.allocator);
    try targs.append(func.allocator, try g.k(b_thdr0, 0));
    for (0..O * R) |_| try targs.append(func.allocator, fz2);
    try func.setJump(b_thdr0, b_thdr, targs.items);

    const kk = try func.appendBlockParam(b_thdr, g.i64_t);
    var sc: [64]Value = undefined;
    for (0..O * R) |i| sc[i] = try func.appendBlockParam(b_thdr, g.f32_t);
    const b_tbody = try func.appendBlock();
    const b_fin = try func.appendBlock();
    try func.appendIf(b_thdr, try g.cmp(b_thdr, .lt, kk, tail), .{ .target = b_tbody }, .{ .target = b_fin });

    const wordoff = try g.imm(b_tbody, .shl, try g.imm(b_tbody, .bit_and, kk, 7), 2);
    const halfoff = try g.imm(b_tbody, .shl, try g.imm(b_tbody, .shr, kk, 3), 1);
    const eoff = try g.add(b_tbody, wordoff, halfoff);
    const kk4 = try g.imm(b_tbody, .shl, kk, 2);
    var wf: [8]Value = undefined;
    for (0..O) |oi| {
        const h = try g.load(b_tbody, g.u16_t, try g.ptrAdd(b_tbody, wp[oi], eoff));
        const h32 = try func.appendInst(b_tbody, g.i32_t, .{ .convert = .{ .value = h } });
        const sh = try func.appendArithImm(b_tbody, g.i32_t, .shl, h32, 16);
        wf[oi] = try func.appendInst(b_tbody, g.f32_t, .{ .unary = .{ .op = .reinterpret, .value = sh } });
    }
    var xf: [8]Value = undefined;
    for (0..R) |ri| xf[ri] = try g.load(b_tbody, g.f32_t, try g.ptrAdd(b_tbody, xp[ri], kk4));
    var targs2: std.ArrayList(Value) = .empty;
    defer targs2.deinit(func.allocator);
    try targs2.append(func.allocator, try g.imm(b_tbody, .add, kk, 1));
    for (0..O) |oi| for (0..R) |ri| {
        const pr = try func.appendInst(b_tbody, g.f32_t, .{ .arith = .{ .op = .mul, .lhs = wf[oi], .rhs = xf[ri] } });
        const s = try func.appendInst(b_tbody, g.f32_t, .{ .arith = .{ .op = .add, .lhs = sc[oi * R + ri], .rhs = pr } });
        try targs2.append(func.allocator, s);
    };
    try func.setJump(b_tbody, b_thdr, targs2.items);

    // Results. A result past `rows` or `o_cnt` goes to a stack slot.
    for (0..O) |oi| for (0..R) |ri| {
        const v = try func.appendInst(b_fin, g.f32_t, .{ .reduce = .{ .vector = acc[oi * R + ri], .op = .add } });
        const total = try func.appendInst(b_fin, g.f32_t, .{ .arith = .{ .op = .add, .lhs = v, .rhs = sc[oi * R + ri] } });
        const yr = try g.imm(b_fin, .add, r0, @intCast(ri));
        const o = try g.imm(b_fin, .add, o0, @intCast(oi));
        const idx = try g.add(b_fin, try g.add(b_fin, try g.mul(b_fin, yr, ys4), try g.imm(b_fin, .shl, try g.add(b_fin, p16, o), 2)), zero);
        const real = try g.ptrAdd(b_fin, y, idx);
        const s1 = try g.sel(b_fin, g.ptr_t, try g.cmp(b_fin, .lt, yr, rows), real, dummy);
        const s2 = try g.sel(b_fin, g.ptr_t, try g.cmp(b_fin, .lt, o, o_cnt), s1, dummy);
        try func.appendStore(b_fin, total, s2);
    };
    try func.setJump(b_fin, b_ohdr, &.{try g.imm(b_fin, .add, o0, @intCast(O))});
}
