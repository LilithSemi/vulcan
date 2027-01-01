//! The four control core programs that compute y = W x for a list of jobs on one Tensix tile of a
//! Blackhole chip, with up to 32 tokens in the rows of x. The sizes of a job come from the job
//! table at run time, so one build serves every matrix.
//!
//! NCRISC reads the weights from the eight banks of card memory into a ring in L1. TRISC0
//! unpacks, TRISC1 does the math and TRISC2 packs. The weights of a job are one stream of BFP8
//! tiles. A block has four output tiles of 32 outputs each. A row of a block has the four tiles of
//! one input tile, and three rows make one chunk. Chunk `i` of a job is in bank `i % 8` at
//! `weights + (i / 8) * chunk_bytes`. A job starts at its chunk 0. When the rows of a job do not
//! fill the last chunk, the reader still reads it and TRISC0 steps over the rows that are left.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Error = std.mem.Allocator.Error;

pub const Core = shared.Core;
pub const Header = shared.Header;

pub const tile_bytes = shared.tile_bytes;
pub const row_bytes = shared.row_bytes;
pub const chunk_rows = shared.chunk_rows;
pub const chunk_bytes = shared.chunk_bytes;
pub const ring_chunks = shared.ring_chunks;
pub const ring_rows = shared.ring_rows;
pub const ring_bytes = shared.ring_bytes;
pub const banks = shared.banks;
pub const max_jobs = shared.max_jobs;
pub const jobs_offset = shared.jobs_offset;

pub const max_inner = 384;
pub const max_blocks = 1024;

/// One job, at `jobs_offset + 20 * index` from the args address. `x` has `inner` tiles of BF16
/// (2048 bytes each) and `y` has `4 * blocks` tiles. `weights` is the offset of the job in each
/// bank. `inner` is the number of input tiles (inputs / 32), `blocks` the number of blocks of four
/// output tiles. Jobs can share `x`.
pub const Job = extern struct {
    x: u32,
    y: u32,
    weights: u32,
    inner: u32,
    blocks: u32,

    /// The rows of the weight stream, without the padding of the last chunk.
    pub fn rows(job: Job) u32 {
        return job.inner * job.blocks;
    }

    /// The chunks of the weight stream.
    pub fn chunks(job: Job) u32 {
        return (job.rows() + chunk_rows - 1) / chunk_rows;
    }
};

comptime {
    std.debug.assert(@sizeOf(Header) == jobs_offset);
    std.debug.assert(@sizeOf(Job) == 20);
}

pub const Options = struct {
    /// Weights have 7 bits and x has 8 bits, which needs four phases.
    fidelity: shared.Fidelity = .hifi4,
    /// Extra work for timing runs.
    probe: emit.Probe = .{},
    reader: Core,
    unpack: Core,
    math: Core,
    pack: Core,
    args: u32,
    /// TRISC2 stores one here when everything is done.
    done: u32,
    /// The ring of chunks, `ring_bytes` long.
    ring: u32,
};

pub const Plan = struct { o: Options, hook: shared.Hook = .{} };

pub const BuildError = error{
    RingMisaligned,
    AreaMisaligned,
    AreasOverlap,
} || firmware.Error;

pub const JobError = error{
    InnerOutOfRange,
    BlocksOutOfRange,
    AddressMisaligned,
};

pub const Images = struct {
    reader: firmware.Image,
    unpack: firmware.Image,
    math: firmware.Image,
    pack: firmware.Image,

    pub fn deinit(self: *Images, allocator: std.mem.Allocator) void {
        self.reader.deinit(allocator);
        self.unpack.deinit(allocator);
        self.math.deinit(allocator);
        self.pack.deinit(allocator);
    }
};

/// Returns an error when the programs cannot run the job. The programs do not check the table.
pub fn check(job: Job) JobError!void {
    if (job.inner < 1 or job.inner > max_inner) return error.InnerOutOfRange;
    if (job.blocks < 1 or job.blocks > max_blocks) return error.BlocksOutOfRange;
    if (job.x % 16 != 0 or job.y % 16 != 0 or job.weights % 64 != 0) return error.AddressMisaligned;
}

const Range = struct { lo: u32, hi: u32 };

fn checkAreas(o: Options) BuildError!void {
    if (o.ring % 64 != 0) return error.RingMisaligned;
    if (o.args % 16 != 0) return error.AreaMisaligned;
    const areas = [_]Range{
        .{ .lo = o.reader.base, .hi = o.reader.limit },
        .{ .lo = o.unpack.base, .hi = o.unpack.limit },
        .{ .lo = o.math.base, .hi = o.math.limit },
        .{ .lo = o.pack.base, .hi = o.pack.limit },
        .{ .lo = o.args, .hi = o.args + jobs_offset + max_jobs * @sizeOf(Job) },
        .{ .lo = o.done, .hi = o.done + 4 },
        .{ .lo = o.ring, .hi = o.ring + ring_bytes },
    };
    for (areas, 0..) |a, i| {
        for (areas[i + 1 ..]) |b| if (a.lo < b.hi and b.lo < a.hi) return error.AreasOverlap;
    }
}

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    try checkAreas(o);
    const plan: Plan = .{ .o = o };
    var reader = try shared.image(allocator, Plan, plan, buildReader, o.reader, o.args, null);
    errdefer reader.deinit(allocator);
    var unpack = try shared.image(allocator, Plan, plan, buildUnpack, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.image(allocator, Plan, plan, buildMath, o.math, o.args, null);
    errdefer math.deinit(allocator);
    const pack = try shared.image(allocator, Plan, plan, buildPack, o.pack, o.args, o.done);
    return .{ .reader = reader, .unpack = unpack, .math = math, .pack = pack };
}

fn header(comptime name: []const u8) i64 {
    return @offsetOf(Header, name);
}

fn field(comptime name: []const u8) i64 {
    return jobs_offset + @offsetOf(Job, name);
}

/// The address of job `j` in the table, 20 * j bytes behind `args`.
fn jobPtr(e: *Emit, args: Value, j: Value) Error!Value {
    return e.index(args, try e.op(.add, try e.opi(.shl, j, 4), try e.opi(.shl, j, 2)));
}

/// The rows of job `j`, `inner * blocks`.
fn rowsOf(e: *Emit, args: Value, j: Value) Error!Value {
    const p = try jobPtr(e, args, j);
    return e.op(.mul, try e.load(p, field("inner")), try e.load(p, field("blocks")));
}

const niu: u32 = 0xffb2_0000;
const columns = 4;

fn buildReader(e: *Emit, p: Plan) Error!void {
    _ = try emitReader(e, p);
}

/// The reader program. Returns the head of its loop.
pub fn emitReader(e: *Emit, p: Plan) Error!Block {
    const args = e.arg();
    e.probe = p.o.probe;
    try e.store(niu + 0x60, 0xff);
    try e.store(niu + 0x04, 0);
    try e.store(niu + 0x10, 0);
    try e.storeValue(niu + 0x14, try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff));
    try e.store(niu + 0x1c, 0x10);
    try e.store(niu + 0x20, chunk_bytes);
    try e.store(niu + 0x24, 0);

    const head = try e.newBlock(7);
    const credit = try e.newBlock(0);
    const take = try e.newBlock(0);
    const gate = try e.newBlock(0);
    const drained = try e.newBlock(0);
    const space = try e.newBlock(0);
    const room = try e.newBlock(0);
    const ready = try e.newBlock(0);
    const issue = try e.newBlock(0);
    const finish = try e.newBlock(0);
    const first = try e.load(args, field("weights"));
    const first_y = try e.add(try e.load(args, header("port")), 12);
    const first_rows = try rowsOf(e, args, try e.c(0));
    try e.jump(head, &.{ try e.c(0), try e.c(0), try e.c(0), first, try e.c(0), try e.c(p.o.ring), first_rows });

    // The loop state: chunks issued and credited, the chunk in its job, its offset in the bank,
    // its job, its slot in the ring and the rows of its job.
    const i = e.param(head, 0);
    const d = e.param(head, 1);
    const ci = e.param(head, 2);
    const off = e.param(head, 3);
    const jj = e.param(head, 4);
    const ret = e.param(head, 5);
    const rows = e.param(head, 6);
    const again = [_]Value{ i, d, ci, off, jj, ret, rows };
    const waiting = if (p.hook.idle) |idle| try shared.hop(e, idle, &again) else head;
    const waiting_args: []const Value = if (p.hook.idle != null) &.{} else &again;

    e.b = head;
    try e.fence();
    try e.branch(try e.cmp(.ne, d, i), credit, &.{}, gate, &.{});

    e.b = credit;
    {
        const id = try e.opi(.bit_and, d, banks - 1);
        const counter = try e.index(try e.at(niu + 0x240), try e.opi(.shl, id, 2));
        const left = try e.opi(.bit_and, try e.load(counter, 0), 0xff);
        try e.branch(try e.cmp(.eq, left, try e.c(0)), take, &.{}, gate, &.{});
    }

    e.b = take;
    {
        const d1 = try e.add(d, 1);
        try e.save(args, header("produced"), try e.op(.add, try e.opi(.shl, d1, 1), d1));
        try e.jump(head, &.{ i, d1, ci, off, jj, ret, rows });
    }

    e.b = gate;
    try e.branch(try e.cmp(.ne, jj, try e.load(args, header("jobs"))), space, &.{}, drained, &.{});

    e.b = drained;
    try e.branch(try e.cmp(.eq, d, i), finish, &.{}, waiting, waiting_args);

    e.b = space;
    try e.branch(try e.cmp(.lt, try e.op(.sub, i, d), try e.c(banks)), room, &.{}, waiting, waiting_args);

    e.b = room;
    {
        const next = try e.add(i, 1);
        const need = try e.op(.add, try e.opi(.shl, next, 1), next);
        const allowed = try e.add(try e.load(args, header("consumed")), ring_rows);
        try e.branch(try e.cmp(.le, need, allowed), ready, &.{}, waiting, waiting_args);
    }

    e.b = ready;
    {
        const busy = try e.opi(.bit_and, try e.get(niu + 0x40), 1);
        try e.branch(try e.cmp(.eq, busy, try e.c(0)), issue, &.{}, waiting, waiting_args);
    }

    e.b = issue;
    {
        const bank = try shared.bankOf(e, ci, off);
        const t = try e.opi(.bit_and, bank, 3);
        const y = try e.op(.add, try e.op(.add, t, try e.opi(.shl, t, 1)), first_y);
        const x = try e.add(try e.opi(.shr, bank, 2), 17);
        const coord = try e.op(.bit_or, try e.opi(.shl, y, 6), x);
        try e.storeValue(niu + 0x00, off);
        try e.storeValue(niu + 0x08, coord);
        try e.storeValue(niu + 0x0c, ret);
        try e.storeValue(niu + 0x18, try e.opi(.shl, try e.opi(.bit_and, i, banks - 1), 10));
        try e.store(niu + 0x40, 1);

        const ci1 = try e.add(ci, 1);
        const covered = try e.op(.add, try e.opi(.shl, ci1, 1), ci1);
        const wrap = try e.cmp(.ge, covered, rows);
        const step = try e.select(try e.cmp(.eq, try e.opi(.bit_and, ci1, banks - 1), try e.c(0)), try e.c(chunk_bytes), try e.c(0));
        const jj1 = try e.add(jj, 1);
        const following = try e.load(try jobPtr(e, args, jj1), field("weights"));
        const following_rows = try rowsOf(e, args, jj1);
        const slot = try e.add(ret, chunk_bytes);
        const slot_wrap = try e.cmp(.eq, slot, try e.c(p.o.ring + ring_bytes));
        try e.jump(head, &.{
            try e.add(i, 1),
            d,
            try e.select(wrap, try e.c(0), ci1),
            try e.select(wrap, following, try e.op(.add, off, step)),
            try e.select(wrap, jj1, jj),
            try e.select(slot_wrap, try e.c(p.o.ring), slot),
            try e.select(wrap, following_rows, rows),
        });
    }

    e.b = finish;
    try e.save(args, header("ended") + 0, try e.c(1));
    try shared.end(e, p.hook, 0);
    return head;
}

pub fn buildUnpack(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    const ring_unit = (p.o.ring >> 4) - 1;
    const ring_end = ring_unit + ring_rows * (row_bytes / 16);
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, 0, true, .bfp8, .z);

    const jobs = try e.newBlock(5);
    const begin = try e.newBlock(8);
    const blocks = try e.newBlock(8);
    const row = try e.newBlock(5);
    const wait = try e.newBlock(5);
    const body = try e.newBlock(5);
    const padding = try e.newBlock(0);
    const skip = try e.newBlock(3);
    const finish = try e.newBlock(0);
    try e.jump(jobs, &.{ try e.c(0), try e.c(0), try e.c(ring_unit), try e.c(0), try e.c(0) });

    // The state of the loop: the job, the context, the unit address of the next row in the ring,
    // the rows that the ring has had and the end of the last real row. The two differ by the
    // rows that were left in a chunk.
    e.b = jobs;
    {
        const j = e.param(jobs, 0);
        const jp = try jobPtr(e, args, j);
        const inner = try e.load(jp, field("inner"));
        const x = try shared.unit(e, try e.load(jp, field("x")));
        const more = try e.cmp(.ne, j, try e.load(args, header("jobs")));
        const first = [_]Value{ try e.load(jp, field("blocks")), e.param(jobs, 1), e.param(jobs, 2), e.param(jobs, 3), e.param(jobs, 4), j, inner, x };
        try e.branch(more, begin, &first, finish, &.{});
    }

    e.b = begin;
    {
        if (p.hook.ready) |at| try e.pollAbove(try e.at(at), 0, e.param(begin, 5));
        const kt: encode.SetdmaregImmediate = .{ .result_half_reg = 2 * config.gpr_kt_dim };
        try e.pushWord(try e.add(try e.opi(.shl, e.param(begin, 6), 8), @as(u32, @bitCast(kt))));
        try e.jump(blocks, e.f.blockParams(begin));
    }

    e.b = blocks;
    try e.branch(
        try e.cmp(.ne, e.param(blocks, 0), try e.c(0)),
        row,
        &.{ try e.c(0), e.param(blocks, 1), e.param(blocks, 2), e.param(blocks, 3), e.param(blocks, 4) },
        padding,
        &.{},
    );

    e.b = padding;
    {
        const j = e.param(blocks, 5);
        const rem = try e.op(.rem, e.param(blocks, 3), try e.c(chunk_rows));
        const pad = [_]Value{ e.param(blocks, 2), e.param(blocks, 3), try e.op(.sub, try e.c(chunk_rows), rem) };
        const next = [_]Value{ try e.add(j, 1), e.param(blocks, 1), e.param(blocks, 2), e.param(blocks, 3), e.param(blocks, 4) };
        try e.branch(try e.cmp(.ne, rem, try e.c(0)), skip, &pad, jobs, &next);
    }

    e.b = row;
    {
        const same = [_]Value{ e.param(row, 0), e.param(row, 1), e.param(row, 2), e.param(row, 3), e.param(row, 4) };
        const have = try e.load(args, header("produced"));
        try e.branch(try e.cmp(.le, have, e.param(row, 3)), try shared.hop(e, wait, &same), &.{}, try shared.hop(e, body, &same), &.{});
    }

    e.b = wait;
    {
        const same = [_]Value{ e.param(wait, 0), e.param(wait, 1), e.param(wait, 2), e.param(wait, 3), e.param(wait, 4) };
        try e.fence();
        const have = try e.load(args, header("produced"));
        try e.branch(try e.cmp(.le, have, e.param(wait, 3)), try shared.hop(e, wait, &same), &.{}, try shared.hop(e, body, &same), &.{});
    }

    e.b = body;
    {
        const k = e.param(body, 0);
        const b1 = e.param(body, 2);
        const r = e.param(body, 3);
        const s = e.param(body, 4);
        const left = e.param(blocks, 0);
        const j = e.param(blocks, 5);
        const inner = e.param(blocks, 6);
        const base = e.param(blocks, 7);
        const a1 = try e.op(.add, base, try e.opi(.shl, k, 7));
        const flipped = try shared.unpackRow(e, e.param(body, 1), b1, a1, columns, true, .z);
        const used = try e.select(try e.cmp(.eq, s, try e.c(0)), try e.c(0), try e.add(s, -1));
        try e.save(args, header("consumed"), used);
        const b2 = try e.add(b1, row_bytes / 16);
        const b3 = try e.select(try e.cmp(.eq, b2, try e.c(ring_end)), try e.c(ring_unit), b2);
        const r2 = try e.add(r, 1);
        const k1 = try e.add(k, 1);
        try e.branch(
            try e.cmp(.ne, k1, inner),
            row,
            &.{ k1, flipped, b3, r2, r2 },
            blocks,
            &.{ try e.add(left, -1), flipped, b3, r2, r2, j, inner, base },
        );
    }

    // The rows of the last chunk that the job does not use.
    e.b = skip;
    {
        const b1 = e.param(skip, 0);
        const r = e.param(skip, 1);
        const n = e.param(skip, 2);
        const j = e.param(blocks, 5);
        const b2 = try e.add(b1, row_bytes / 16);
        const b3 = try e.select(try e.cmp(.eq, b2, try e.c(ring_end)), try e.c(ring_unit), b2);
        const n1 = try e.add(n, -1);
        const r2 = try e.add(r, 1);
        const done = [_]Value{ try e.add(j, 1), e.param(blocks, 1), b3, r2, e.param(blocks, 4) };
        try e.branch(try e.cmp(.ne, n1, try e.c(0)), skip, &.{ b3, r2, n1 }, jobs, &done);
    }

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.save(args, header("ended") + 4, try e.c(1));
    try shared.end(e, p.hook, 0);
}

pub fn buildMath(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    try shared.waitStart(e);
    try shared.mathSetup(e, p.o.fidelity, true, true);

    const jobs = try e.newBlock(2);
    const blocks = try e.newBlock(4);
    const start = try e.newBlock(0);
    const tile = try e.newBlock(1);
    const stop = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.jump(jobs, &.{ try e.c(0), try e.c(0) });

    e.b = jobs;
    {
        const j = e.param(jobs, 0);
        const jp = try jobPtr(e, args, j);
        const more = try e.cmp(.ne, j, try e.load(args, header("jobs")));
        const first = [_]Value{ try e.load(jp, field("blocks")), e.param(jobs, 1), try e.load(jp, field("inner")), j };
        try e.branch(more, blocks, &first, finish, &.{});
    }

    e.b = blocks;
    {
        const left = e.param(blocks, 0);
        const half = e.param(blocks, 1);
        const j = e.param(blocks, 3);
        try e.branch(try e.cmp(.ne, left, try e.c(0)), start, &.{}, jobs, &.{ try e.add(j, 1), half });
    }

    e.b = start;
    try shared.mathStart(e);
    try e.jump(tile, &.{try e.c(0)});

    e.b = tile;
    {
        const k = e.param(tile, 0);
        try shared.mathTile(e, e.param(blocks, 1), columns);
        const k1 = try e.add(k, 1);
        try e.branch(try e.cmp(.ne, k1, e.param(blocks, 2)), tile, &.{k1}, stop, &.{});
    }

    e.b = stop;
    {
        const flipped = try shared.mathEnd(e, e.param(blocks, 1));
        try e.jump(blocks, &.{ try e.add(e.param(blocks, 0), -1), flipped, e.param(blocks, 2), e.param(blocks, 3) });
    }

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.save(args, header("ended") + 8, try e.c(1));
    try shared.end(e, p.hook, 0);
}

pub fn buildPack(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    try shared.waitStart(e);
    try shared.packSetup(e, true);

    const jobs = try e.newBlock(2);
    const blocks = try e.newBlock(4);
    const body = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.jump(jobs, &.{ try e.c(0), try e.c(0) });

    e.b = jobs;
    {
        const j = e.param(jobs, 0);
        const jp = try jobPtr(e, args, j);
        const more = try e.cmp(.ne, j, try e.load(args, header("jobs")));
        const y = try shared.unit(e, try e.load(jp, field("y")));
        const first = [_]Value{ try e.load(jp, field("blocks")), e.param(jobs, 1), y, j };
        try e.branch(more, blocks, &first, finish, &.{});
    }

    e.b = blocks;
    {
        const left = e.param(blocks, 0);
        const half = e.param(blocks, 1);
        const j = e.param(blocks, 3);
        if (p.hook.landed) {
            const counted = try e.newBlock(0);
            try e.branch(try e.cmp(.ne, left, try e.c(0)), body, &.{}, counted, &.{});
            e.b = counted;
            try shared.packLanded(e);
            try e.save(args, header("landed"), try e.add(j, 1));
            try e.jump(jobs, &.{ try e.add(j, 1), half });
        } else try e.branch(try e.cmp(.ne, left, try e.c(0)), body, &.{}, jobs, &.{ try e.add(j, 1), half });
    }

    e.b = body;
    {
        const at = e.param(blocks, 2);
        const flipped = try shared.packBlock(e, e.param(blocks, 1), at, columns, true);
        try e.jump(blocks, &.{
            try e.add(e.param(blocks, 0), -1),
            flipped,
            try e.add(at, shared.in0_tile_units * columns),
            e.param(blocks, 3),
        });
    }

    e.b = finish;
    try shared.packLanded(e);
    for (0..3) |n| try e.pollSet(try e.f.appendArithImm(e.b, e.ptr, .add, args, header("ended") + 4 * @as(i64, @intCast(n))));
    try shared.end(e, p.hook, 1);
}
