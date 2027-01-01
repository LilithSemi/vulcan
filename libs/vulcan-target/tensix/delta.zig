//! Programs for one Tensix tile that run a list of small steps on tiles of 32 x 32 values: loads to
//! Dst, products, sequences of the vector unit and packs. The list, the sequences and the constants
//! are data in L1, so the images stay the same for all math. delta_plan.zig makes the lists for the
//! gated delta net of Qwen.
//!
//! A pass of a list has this order, and the three threads take turns with the semaphores of dst.zig:
//!
//! 1. `begin`: the unpack thread waits until Dst is free. All packs of the pass before are in L1.
//! 2. `load`s: tiles go from L1 to Dst.
//! 3. `loaded`: the math thread starts. From here on the unpack thread feeds the products.
//! 4. `mul`s and `vec`s in the order of the list.
//! 5. `full`: the pack thread starts. After its `pack`s it gives Dst away with `done`.
//!
//! A product is A x B^T and its sums are FP32. In a plain pass both tiles are FP32 in L1 and the
//! unpackers cut the values to 11 bits. In a pass with `Op.weights` A is BF16 and B is BFP8, a tile
//! of 1088 bytes. A `load` takes FP32 or BF16 tiles, and a `pack` writes the format of the last
//! `packing`.
//!
//! A list can also wait for words that other cores write, see `Args.tag`, and it can branch on the
//! number of chunks. The moves between tiles are lists too, see delta_moves.zig.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const dst = @import("dst.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const hyper = @import("hyper.zig");
const shared = @import("shared.zig");
const vector = @import("vector.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;
const Loop = hyper.Loop;
const Part = shared.Part(void);

pub const wide_tile = hyper.wide_tile;
pub const narrow_tile = hyper.narrow_tile;

pub const Kind = enum(u8) { end, begin, load, loaded, mul, vec, direct, full, pack, done, mark, packing, wait, signal, branch };

/// One step. `tile` counts tiles of 64 rows of Dst, for a load of BF16 in the 16 bit view.
pub const Op = extern struct {
    kind: Kind,
    tile: u8 = 0,
    /// Tiles, products, or places of a sequence.
    count: u8 = 0,
    flag: u8 = 0,
    /// The L1 address of the first tile, of input A, or of the words of a sequence. For `mark` the
    /// index of the time, for `wait` and `signal` the word, and for `branch` the step to go to when the
    /// text has `count` chunks.
    a: u32 = 0,
    /// Input B of a product, the list of rows of a sequence, or the number for `wait` and `signal`.
    b: u32 = 0,
    /// Products: how far A and B move on, in units of 64 bytes, and the result in tiles. Packs: the
    /// bytes of a tile in units of 64. Sequences:
    /// the words that run once at row 0, then those that run at each place.
    step: [4]u8 = @splat(0),

    /// Bits of `flag` of `begin` and `loaded`: the pass has loads, its products take weights, and the
    /// pass before was of the other sort.
    pub const loads = 1;
    pub const weights = 2;
    pub const change = 4;
    /// `flag` of `load` and `packing`: the tiles are BF16.
    pub const narrow = 1;
    /// `flag` of `done`: Dst is zero for the next pass.
    pub const clear = 1;
};

pub const max_marks = 40;
pub const Who = enum(u32) { trisc0, trisc1, trisc2 };

/// The host or NCRISC writes `limit`, `list`, `moves`, `tag` and `chunks` before a start, and zero in
/// all other words. Each other word has one core that writes it.
pub const Args = extern struct {
    /// TRISC0 sets it when the coprocessor is ready.
    flag: u32 = 0,
    /// The most clock cycles that a wait takes. BRISC waits that long for the end of the list.
    limit: u32,
    /// The address of the first `Op`, and of the first step of BRISC, see delta_moves.zig.
    list: u32,
    moves: u32 = 0,
    ended: [3]u32 = @splat(0),
    chunks: u32 = 0,
    /// The address of the step that a core works on, BRISC last. The coprocessor can be behind it.
    at: [4]u32 = @splat(0),
    /// The word that a core waited for in vain.
    late: [4]u32 = @splat(0),
    /// The clock of the tile at the start of the list.
    start: u32 = 0,
    /// A number `n` that one core tells another one is the word `tag + n`. The tag grows from run to
    /// run, so an old word is never enough and nobody has to clear it.
    tag: u32 = 0,
    _: [2]u32 = @splat(0),
    /// The clock when all packs before a `mark` are in L1.
    times: [max_marks]u32 = @splat(0),
};

/// The values of the done word. One means a good end.
pub const Code = enum(u32) { ok = 1, trisc0, trisc1, trisc2 };

comptime {
    std.debug.assert(@sizeOf(Op) == 16);
    std.debug.assert(@sizeOf(Args) <= 256);
}

pub const Options = struct {
    unpack: shared.Core,
    math: shared.Core,
    pack: shared.Core,
    brisc: shared.Core,
    args: u32,
    done: u32,
};

pub const Images = struct {
    unpack: firmware.Image,
    math: firmware.Image,
    pack: firmware.Image,
    brisc: firmware.Image,

    pub fn deinit(self: *Images, allocator: std.mem.Allocator) void {
        self.unpack.deinit(allocator);
        self.math.deinit(allocator);
        self.pack.deinit(allocator);
        self.brisc.deinit(allocator);
    }
};

pub fn build(allocator: std.mem.Allocator, o: Options) firmware.Error!Images {
    var unpack = try shared.imageParts(allocator, void, {}, &.{
        Part{ .name = "main", .body = unpackMain },
        Part{ .name = "setup", .body = unpackSetup },
        Part{ .name = "steps", .body = unpackSteps },
    }, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.imageParts(allocator, void, {}, &.{
        Part{ .name = "main", .body = mathMain },
        Part{ .name = "setup", .body = mathSetup },
        Part{ .name = "steps", .body = mathSteps },
    }, o.math, o.args, null);
    errdefer math.deinit(allocator);
    var pack = try shared.imageParts(allocator, void, {}, &.{
        Part{ .name = "main", .body = packMain },
        Part{ .name = "setup", .body = packSetup },
        Part{ .name = "steps", .body = packSteps },
    }, o.pack, o.args, null);
    errdefer pack.deinit(allocator);
    const brisc = try shared.imageParts(allocator, void, {}, &.{Part{ .name = "main", .body = watch }}, o.brisc, o.args, o.done);
    return .{ .unpack = unpack, .math = math, .pack = pack, .brisc = brisc };
}

pub const wall: u32 = config.debug.base - 0x1000 + 0x11f0;

fn mine(comptime name: []const u8, who: Who) i64 {
    return @offsetOf(Args, name) + 4 * @as(i64, @backingInt(who));
}

// BRISC.

/// Waits for the end of the three cores. The done word gets the first core that is late.
fn watch(e: *Emit, _: void) Error!void {
    const since = try e.get(wall);
    for ([_]Who{ .trisc0, .trisc1, .trisc2 }, [_]Code{ .trisc0, .trisc1, .trisc2 }) |who, code| {
        const head = try e.newBlock(0);
        const again = try e.newBlock(0);
        const late = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.jump(head, &.{});
        e.b = head;
        try e.fence();
        try e.branch(try e.cmp(.ne, try e.load(e.arg(), mine("ended", who)), try e.c(0)), next, &.{}, again, &.{});
        e.b = again;
        const spent = try e.op(.sub, try e.get(wall), since);
        try e.branch(try e.cmp(.lt, spent, try e.load(e.arg(), @offsetOf(Args, "limit"))), head, &.{}, late, &.{});
        e.b = late;
        try e.ret(@backingInt(code));
        e.b = next;
    }
    try e.ret(@backingInt(Code.ok));
}

// The loop over the steps.

/// One step of the list, with the first word taken apart when a part needs it.
const Step = struct {
    p: Value,
    word: Value,

    fn byte(s: Step, e: *Emit, i: u5) Error!Value {
        return e.opi(.bit_and, if (i == 0) s.word else try e.opi(.shr, s.word, 8 * @as(u32, i)), 0xff);
    }

    fn a(s: Step, e: *Emit) Error!Value {
        return e.load(s.p, @offsetOf(Op, "a"));
    }

    fn b(s: Step, e: *Emit) Error!Value {
        return e.load(s.p, @offsetOf(Op, "b"));
    }

    fn step(s: Step, e: *Emit, i: u32) Error!Value {
        return e.opi(.bit_and, try e.opi(.shr, try e.load(s.p, @offsetOf(Op, "step")), 8 * i), 0xff);
    }

    /// The first row of the tile of the step.
    fn row(s: Step, e: *Emit) Error!Value {
        return e.opi(.shl, try s.byte(e, 1), 6);
    }
};

const Case = struct { Kind, *const fn (*Emit, Step) Error!void };

fn runSteps(e: *Emit, who: Who, comptime cases: []const Case) Error!void {
    const head = try e.newBlock(1);
    const last = try e.newBlock(0);
    const next = try e.newBlock(0);
    try e.jump(head, &.{try e.load(e.arg(), @offsetOf(Args, "list"))});
    e.b = head;
    const address = e.param(head, 0);
    const p = try e.ptrOf(address);
    const s: Step = .{ .p = p, .word = try e.load(p, 0) };
    const kind = try s.byte(e, 0);
    const some = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, kind, try e.c(@backingInt(Kind.end))), some, &.{}, last, &.{});
    e.b = some;
    try e.save(e.arg(), mine("at", who), address);
    for (cases) |case| {
        const run = try e.newBlock(0);
        const skip = try e.newBlock(0);
        try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(case[0]))), run, &.{}, skip, &.{});
        e.b = run;
        try case[1](e, s);
        try e.jump(next, &.{});
        e.b = skip;
    }
    const fork = try e.newBlock(0);
    try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(Kind.branch))), fork, &.{}, next, &.{});
    e.b = fork;
    const here = try e.cmp(.eq, try s.byte(e, 2), try e.load(e.arg(), @offsetOf(Args, "chunks")));
    try e.jump(head, &.{try e.select(here, try s.a(e), try e.add(address, @sizeOf(Op)))});
    e.b = next;
    try e.jump(head, &.{try e.add(address, @sizeOf(Op))});

    e.b = last;
    try e.drain(config.tensix_sync);
    try e.save(e.arg(), mine("ended", who), try e.c(1));
    try e.fence();
    try e.ret(1);
}

const If = struct {
    no: ir.function.Block,

    fn flag(e: *Emit, s: Step, bit: u32) Error!If {
        return when(e, try e.cmp(.ne, try e.opi(.bit_and, try s.byte(e, 3), bit), try e.c(0)));
    }

    fn when(e: *Emit, cond: Value) Error!If {
        const yes = try e.newBlock(0);
        const no = try e.newBlock(0);
        try e.branch(cond, yes, &.{}, no, &.{});
        e.b = yes;
        return .{ .no = no };
    }

    /// Ends the first part and goes on in the part for the other case.
    fn other(i: If, e: *Emit) Error!If {
        const next = try e.newBlock(0);
        try e.jump(next, &.{});
        e.b = i.no;
        return .{ .no = next };
    }

    fn end(i: If, e: *Emit) Error!void {
        try e.jump(i.no, &.{});
        e.b = i.no;
    }
};

/// A word with a value in the field that starts at bit `shift`.
fn pushField(e: *Emit, word: u32, v: Value, shift: u5) Error!void {
    try e.pushWord(try e.add(if (shift == 0) v else try e.opi(.shl, v, shift), word));
}

// Unpack.

fn unpackMain(e: *Emit, _: void) Error!void {
    try e.fence();
    try e.storeAt(try e.index(e.arg(), try e.c(@offsetOf(Args, "start"))), try e.get(wall));
    try e.part("setup");
    try e.part("steps");
    try e.ret(1);
}

const tf32 = 4;
/// The formats of the two inputs of a product in L1 and in the source registers, and the strides of
/// the unpackers.
const Sort = struct { b: u32, b_source: u32, a: u32, a_source: u32, b_stride: u16, a_stride: u16 };
const plain: Sort = .{ .b = 0, .b_source = tf32, .a = 0, .a_source = tf32, .b_stride = 0x400, .a_stride = 0x400 };
const with_weights: Sort = .{ .b = 6, .b_source = 6, .a = 5, .a_source = 5, .b_stride = 0x100, .a_stride = 0x200 };
const in_format: config.Field = .{ .word = config.thcon_sec0_reg0_tile_descriptor, .shift = 0, .mask = 0xf };
const out_format: config.Field = .{ .word = config.thcon_sec0_reg2, .shift = 0, .mask = 0xf };
const a_in_format: config.Field = .{ .word = config.thcon_sec1_reg0_tile_descriptor, .shift = 0, .mask = 0xf };
const a_out_format: config.Field = .{ .word = config.thcon_sec1_reg2, .shift = 0, .mask = 0xf };
const to_dst: config.Field = .{ .word = config.thcon_sec0_reg2 + 1, .shift = 4, .mask = 0x10 };

/// The registers of both unpackers for FP32 tiles that go to the matrix unit, as the reference
/// library sets them.
fn unpackSetup(e: *Emit, _: void) Error!void {
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, 1, true, .bfp8, .z);
    try unpackEnter(e, {});
}

/// The part of the setup after `shared.unpackSetupFormat` with the steps `z`.
pub fn unpackEnter(e: *Emit, _: void) Error!void {
    try e.drain(config.tensix_sync);
    try e.store(config.cfgReg(config.unp0_addr_ctrl_zw_reg_1), 0x400);
    try e.store(config.cfgReg(config.unp1_addr_ctrl_zw_reg_1), 0x400);
    try e.store(config.cfgReg(config.thcon_sec0_reg0_tile_descriptor), 0x10);
    try e.store(config.cfgReg(config.thcon_sec1_reg0_tile_descriptor), 0x1000010);
    try e.store(config.cfgReg(config.thcon_sec0_reg2), 0x124);
    try e.store(config.cfgReg(config.thcon_sec1_reg2), 0x24);
    try e.store(config.cfgReg(config.thcon_sec0_reg5_tile_x_dim_cntx), 0x1000100);
    try e.read(config.cfgReg(config.thcon_sec0_reg5_tile_x_dim_cntx));
    try e.push(.{ .stallwait = .{ .condition_mask = 0x400, .block_mask = 0x1ff } });
    try e.ret(0);
}

/// Gives the registers of `unpackEnter` the values that they had before.
pub fn unpackLeave(e: *Emit, _: void) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(dst.Unit.unpacker), .block_mask = 0x1ff } });
    try e.drain(config.tensix_sync);
    try e.store(config.cfgReg(config.unp0_addr_ctrl_zw_reg_1), 0x100);
    try e.store(config.cfgReg(config.unp1_addr_ctrl_zw_reg_1), 0x200);
    try e.store(config.cfgReg(config.thcon_sec0_reg0_tile_descriptor), 0x16);
    try e.store(config.cfgReg(config.thcon_sec1_reg0_tile_descriptor), 0x1000015);
    try e.store(config.cfgReg(config.thcon_sec0_reg2), 0x126);
    try e.store(config.cfgReg(config.thcon_sec1_reg2), 0x25);
    try e.store(config.cfgReg(config.thcon_sec0_reg5_tile_x_dim_cntx), 0x4000400);
    try e.read(config.cfgReg(config.thcon_sec0_reg5_tile_x_dim_cntx));
    try e.ret(0);
}

pub fn unpackSteps(e: *Emit, _: void) Error!void {
    try runSteps(e, .trisc0, &.{
        .{ .mul, feed },
        .{ .load, loadTiles },
        .{ .begin, unpackBegin },
        .{ .loaded, unpackLoaded },
        .{ .wait, waitWord },
    });
}

fn unpackBegin(e: *Emit, s: Step) Error!void {
    try dst.take(e, .free);
    const loads = try If.flag(e, s, Op.loads);
    try dst.enter(e, .fp32);
    try loads.end(e);
}

fn unpackLoaded(e: *Emit, s: Step) Error!void {
    try dst.give(e, .loaded, .unpacker);
    const loads = try If.flag(e, s, Op.loads | Op.change);
    const weights = try If.flag(e, s, Op.weights);
    try setSort(e, with_weights);
    const other = try weights.other(e);
    try setSort(e, plain);
    try other.end(e);
    try e.rmw(config.thcon_sec0_reg2_haloize_mode, 1);
    try e.rmw(to_dst, 0);
    try e.rmw(.{ .word = config.thcon_sec0_reg5_dest_cntx_address, .shift = 0, .mask = 0xffff }, 0x40);
    try e.push(.{ .setadcxx = .{ .x1_val = 0x3ff, .u0 = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true } });
    try e.push(.{ .setc16 = .{ .new_value = 4, .cfg_index = config.thread_srca_set } });
    try loads.end(e);
}

/// Sets the formats of the products. Both unpackers must be idle.
fn setSort(e: *Emit, sort: Sort) Error!void {
    try e.rmw(in_format, sort.b);
    try e.rmw(out_format, sort.b_source);
    try e.rmw(a_in_format, sort.a);
    try e.rmw(a_out_format, sort.a_source);
    for ([_]u32{ config.unp0_addr_ctrl_zw_reg_1, config.unp1_addr_ctrl_zw_reg_1 }, [_]u16{ sort.b_stride, sort.a_stride }) |word, stride| {
        try setHalves(e, config.gpr_tmp0, try e.c(stride));
        try afterScalar(e);
        try e.push(.{ .wrcfg = .{ .cfg_index = @intCast(word), .input_reg = config.gpr_tmp0 } });
        try e.push(.{ .nop = .{} });
    }
}

/// Holds the core until a word has reached the number of the step.
fn waitWord(e: *Emit, s: Step) Error!void {
    try waitFor(e, 0, try e.ptrOf(try s.a(e)), try e.op(.add, try s.b(e), try e.load(e.arg(), @offsetOf(Args, "tag"))));
}

/// Loops until the word at `p` has reached `want`. When the time is over the core `who` stops here,
/// and `Args.late` tells the word.
pub fn waitFor(e: *Emit, who: u32, p: Value, want: Value) Error!void {
    const since = try e.get(wall);
    const head = try e.newBlock(0);
    const again = try e.newBlock(0);
    const late = try e.newBlock(0);
    const next = try e.newBlock(0);
    const stop = try e.newBlock(0);
    try e.jump(head, &.{});
    e.b = head;
    try e.fence();
    try e.branch(try e.cmp(.lt, try e.op(.sub, try e.load(p, 0), want), try e.c(0x8000_0000)), next, &.{}, again, &.{});
    e.b = again;
    const spent = try e.op(.sub, try e.get(wall), since);
    try e.branch(try e.cmp(.lt, spent, try e.load(e.arg(), @offsetOf(Args, "limit"))), head, &.{}, late, &.{});
    e.b = late;
    try e.save(e.arg(), @offsetOf(Args, "late") + 4 * @as(i64, who), p);
    try e.jump(stop, &.{});
    e.b = stop;
    try e.fence();
    try e.jump(stop, &.{});
    e.b = next;
}

/// Holds the thread until its scalar unit has written the general registers.
fn afterScalar(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = 1, .block_mask = 0x1ff } });
}

/// Writes the value `v` to the general register `reg` of the thread.
fn setHalves(e: *Emit, reg: u32, v: Value) Error!void {
    const lo: encode.SetdmaregImmediate = .{ .result_half_reg = @intCast(2 * reg) };
    const hi: encode.SetdmaregImmediate = .{ .result_half_reg = @intCast(2 * reg + 1) };
    try pushField(e, @bitCast(lo), try e.opi(.shr, try e.opi(.shl, v, 16), 16), @bitOffsetOf(encode.SetdmaregImmediate, "new_value"));
    try pushField(e, @bitCast(hi), try e.opi(.shr, v, 16), @bitOffsetOf(encode.SetdmaregImmediate, "new_value"));
}

fn loadTiles(e: *Emit, s: Step) Error!void {
    const narrow = try If.flag(e, s, Op.narrow);
    try dst.format(e, .bf16);
    const wide = try narrow.other(e);
    try dst.format(e, .fp32);
    try wide.end(e);
    // The output address counts rows of 16 bytes, and row 0 of Dst is at 4.
    const row = try e.opi(.shl, try e.add(try s.row(e), 4), 4);
    for (0..2) |byte| {
        const word: encode.Rmwcib = .{
            .index4 = config.thcon_sec0_reg5_dest_cntx_address,
            .mask = 0xff,
            .opcode = @fromBackingInt(@intCast(0xb3 + byte)),
        };
        const part = if (byte == 0) try e.opi(.bit_and, row, 0xff) else try e.opi(.shr, row, 8);
        try pushField(e, @bitCast(word), part, @bitOffsetOf(encode.Rmwcib, "new_value"));
    }
    try setHalves(e, config.gpr_tmp0, try shared.unit(e, try s.a(e)));
    try afterScalar(e);
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg3_base_address, .input_reg = config.gpr_tmp0 } });
    try e.push(.{ .nop = .{} });
    try e.push(.{ .setadczw = .{ .z0 = true, .w0 = true, .z1 = true, .w1 = true, .u0 = true } });
    try settle(e);
    const tiles = try Loop.begin(e, try s.byte(e, 2));
    for (0..4) |_| try e.push(dst.face_word);
    try tiles.end(e);
}

/// Holds the thread until the configuration has its new values.
fn settle(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = 0x1000, .block_mask = 0x1ff } });
}

/// Sends the two tiles of each product to the matrix unit.
fn feed(e: *Emit, s: Step) Error!void {
    const l = try Loop.begin(e, try s.byte(e, 2));
    const a = try e.op(.add, try s.a(e), try e.op(.mul, l.i, try e.opi(.shl, try s.step(e, 0), 6)));
    const b = try e.op(.add, try s.b(e), try e.op(.mul, l.i, try e.opi(.shl, try s.step(e, 1), 6)));
    try setHalves(e, config.gpr_tmp0, try shared.unit(e, b));
    try setHalves(e, config.gpr_tmp0 + 1, try shared.unit(e, a));
    // The unpackers must have read the tiles before, which use the same address registers.
    try e.push(.{ .stallwait = .{ .condition_mask = 1 | @backingInt(dst.Unit.unpacker), .block_mask = 0x1ff } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg3_base_address, .input_reg = config.gpr_tmp0 } });
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec1_reg3_base_address, .input_reg = config.gpr_tmp0 + 1 } });
    try e.push(.{ .nop = .{} });
    try settle(e);
    try e.push(.{ .unpacr = .{ .flip_src = true, .multi_context_mode = true, .which_unpacker = true } });
    try e.push(.{ .unpacr = .{ .flip_src = true, .multi_context_mode = true } });
    try l.end(e);
}

// Math.

fn waitFlag(e: *Emit) Error!void {
    try e.pollSet(e.arg());
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_cfg_state_id } });
}

fn mathMain(e: *Emit, _: void) Error!void {
    try e.part("setup");
    try e.part("steps");
    try e.ret(1);
}

fn mathSetup(e: *Emit, _: void) Error!void {
    try waitFlag(e);
    try shared.mathSetup(e, .hifi4, true, true);
    try dst.plainRows(e);
    for (vector.setup()) |w| try e.pushWord(try e.c(w));
    try dst.give(e, .free, .math);
    try e.ret(0);
}

pub fn mathSteps(e: *Emit, _: void) Error!void {
    try runSteps(e, .trisc1, &.{
        .{ .vec, sequence },
        .{ .mul, multiply },
        .{ .begin, mathBegin },
        .{ .full, mathFull },
        .{ .direct, sequenceDirect },
    });
}

fn mathBegin(e: *Emit, _: Step) Error!void {
    try dst.take(e, .loaded);
}

fn mathFull(e: *Emit, _: Step) Error!void {
    try dst.give(e, .full, .math);
}

/// Holds the thread until the matrix unit and the vector unit are idle.
fn afterMath(e: *Emit) Error!void {
    try e.push(.{ .stallwait = .{ .condition_mask = @backingInt(dst.Unit.math), .block_mask = 0x1ff } });
}

fn multiply(e: *Emit, s: Step) Error!void {
    try afterMath(e);
    const l = try Loop.begin(e, try s.byte(e, 2));
    const row = try e.op(.add, try s.row(e), try e.op(.mul, l.i, try e.opi(.shl, try s.step(e, 2), 6)));
    try dst.offsetValue(e, row);
    try e.push(.{ .mop = .{ .template = true } });
    try e.push(.{ .setrwc = .{ .srca = true, .srcb = true, .dst = true, .fidelity = true, .flip_srcb = true } });
    try l.end(e);
}

/// Sends `count` words from `from` on. Returns the address after them.
fn sendWords(e: *Emit, from: Value, count: Value) Error!Value {
    const fours = try e.newBlock(1);
    const four = try e.newBlock(0);
    const ones = try e.newBlock(1);
    const single = try e.newBlock(0);
    const next = try e.newBlock(0);
    const end = try e.op(.add, from, try e.opi(.shl, count, 2));
    const end4 = try e.op(.add, from, try e.opi(.shl, try e.opi(.shr, count, 2), 4));
    try e.jump(fours, &.{from});
    e.b = fours;
    const at = e.param(fours, 0);
    const on = try shared.hop(e, ones, &.{at});
    try e.branch(try e.cmp(.ne, at, end4), four, &.{}, on, &.{});
    e.b = four;
    {
        const p = try e.ptrOf(at);
        var w: [4]Value = undefined;
        for (&w, 0..) |*v, i| v.* = try e.load(p, 4 * @as(i64, @intCast(i)));
        for (w) |v| try e.pushWord(v);
        try e.jump(fours, &.{try e.add(at, 16)});
    }
    e.b = ones;
    const rest = e.param(ones, 0);
    try e.branch(try e.cmp(.ne, rest, end), single, &.{}, next, &.{});
    e.b = single;
    try e.pushWord(try e.load(try e.ptrOf(rest), 0));
    try e.jump(ones, &.{try e.add(rest, 4)});
    e.b = next;
    return end;
}

const replay_count = @bitOffsetOf(encode.Replay, "count");

fn sequence(e: *Emit, s: Step) Error!void {
    try sequenceOf(e, s, true);
}

/// A sequence that is too long for the replay buffer. The core sends its words for each place.
fn sequenceDirect(e: *Emit, s: Step) Error!void {
    try sequenceOf(e, s, false);
}

fn sequenceOf(e: *Emit, s: Step, comptime record: bool) Error!void {
    try afterMath(e);
    try dst.offset(e, 0);
    const words = try sendWords(e, try s.a(e), try s.step(e, 0));
    const count = try s.step(e, 1);
    if (record) {
        try pushField(e, @bitCast(encode.Replay{ .load = true }), count, replay_count);
        _ = try sendWords(e, words, count);
    }
    const rows = try s.b(e);
    const first = try s.row(e);
    const l = try Loop.begin(e, try s.byte(e, 2));
    const row = try e.load(try e.ptrOf(try e.op(.add, rows, try e.opi(.shl, l.i, 2))), 0);
    try dst.offsetValue(e, try e.op(.add, first, row));
    if (record) try pushField(e, @bitCast(encode.Replay{}), count, replay_count) else _ = try sendWords(e, words, count);
    try l.end(e);
    if (!record) return;
    // A long sequence has taken the place of the words of the multiply.
    const long = try e.newBlock(0);
    const next = try e.newBlock(0);
    try e.branch(try e.cmp(.lt, try e.c(16), count), long, &.{}, next, &.{});
    e.b = long;
    try shared.mvmulReplay(e, true);
    try e.jump(next, &.{});
    e.b = next;
}

// Pack.

fn packMain(e: *Emit, _: void) Error!void {
    try e.part("setup");
    try e.part("steps");
    try e.ret(1);
}

fn packSetup(e: *Emit, _: void) Error!void {
    try waitFlag(e);
    try shared.packSetup(e, true);
    try dst.packWide(e);
    try e.ret(0);
}

pub fn packSteps(e: *Emit, _: void) Error!void {
    try runSteps(e, .trisc2, &.{
        .{ .pack, packTiles },
        .{ .begin, packBegin },
        .{ .done, packDone },
        .{ .mark, mark },
        .{ .packing, packing },
        .{ .signal, signal },
    });
}

fn packBegin(e: *Emit, _: Step) Error!void {
    try dst.take(e, .full);
}

fn packTiles(e: *Emit, s: Step) Error!void {
    const l = try Loop.begin(e, try s.byte(e, 2));
    const to = try shared.unit(e, try e.op(.add, try s.a(e), try e.op(.mul, l.i, try e.opi(.shl, try s.step(e, 0), 6))));
    const tile = try e.op(.add, try s.byte(e, 1), l.i);
    try pushField(e, @bitCast(encode.Setadc{ .xyzw = 3, .pk = true }), tile, @bitOffsetOf(encode.Setadc, "new_value"));
    try packTo(e, to);
    try l.end(e);
}

/// Packs the tile that the counters select to the address `to`, see `dst.packTile`.
fn packTo(e: *Emit, to: Value) Error!void {
    const reg = config.gpr_output_addr;
    const high: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * reg + 1 };
    const upper = try e.opi(.shr, to, 16);
    const at = @bitOffsetOf(encode.SetdmaregImmediate, "new_value");
    try setHalves(e, reg, try e.op(.bit_or, to, try e.c(0x8000_0000)));
    try afterScalar(e);
    try e.push(.{ .wrcfg = .{ .cfg_index = config.thcon_sec0_reg1_l1_dest_addr, .input_reg = reg } });
    try pushField(e, @bitCast(high), upper, at);
    try e.push(.{ .dmanop = .{} });
    try e.push(.{ .mop = .{ .template = true } });
    try e.push(.{ .setadczw = .{ .z0 = true, .z1 = true, .pk = true } });
}

fn packDone(e: *Emit, s: Step) Error!void {
    const clears = try If.flag(e, s, Op.clear);
    try dst.clear(e);
    try dst.give(e, .free, .matrix);
    const keeps = try clears.other(e);
    try dst.give(e, .free, .packer);
    try keeps.end(e);
}

fn mark(e: *Emit, s: Step) Error!void {
    try e.drain(config.tensix_sync);
    const at = try e.index(e.arg(), try e.opi(.shl, try s.a(e), 2));
    try e.save(at, @offsetOf(Args, "times"), try e.get(wall));
}

fn packing(e: *Emit, s: Step) Error!void {
    const narrow = try If.flag(e, s, Op.narrow);
    try dst.packNarrow(e);
    const wide = try narrow.other(e);
    try dst.packWide(e);
    try wide.end(e);
}

/// Tells another core that all packs before are in L1.
fn signal(e: *Emit, s: Step) Error!void {
    try e.drain(config.tensix_sync);
    try e.save(try e.ptrOf(try s.a(e)), 0, try e.op(.add, try s.b(e), try e.load(e.arg(), @offsetOf(Args, "tag"))));
    try e.fence();
}
