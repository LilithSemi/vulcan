//! The four control core programs that compute whole mixture experts on one Tensix tile of a
//! Blackhole chip. For each job the tile computes y = w2 act(w1 x) for up to 32 tokens, with
//! act(a) = (16 tanh(a / 16))^2 for a > 0 and 0 otherwise.
//!
//! NCRISC reads the weights from the eight banks of card memory into a ring in L1. TRISC0
//! unpacks, TRISC1 does the math and the activation, TRISC2 packs. The weights of one expert are
//! one stream of BFP8 tiles: first the blocks of w1, then the blocks of w2. A block has four
//! output tiles. A row of a block has the four tiles of one input tile, and three rows make one
//! chunk. Chunk `i` of an expert is in bank `i % 8` at `weights + (i / 8) * chunk_bytes`.
//!
//! The hidden values are in slices of equal size, see `Geometry.slices`. A job computes the slices
//! `first` to `first + count - 1` and gives the part of y that they make. The parts of all slices
//! add up to y. A slice is `slice_blocks` blocks of w1, which are whole chunks, and `slice_rows`
//! rows in each block of w2. In one block of w2 the rows of the slices of a job follow each other.
//! The reader takes the chunks that hold them, one block after the other, and the rows at the two
//! ends of such a run that belong to other slices are in the ring. TRISC0 steps over them. The
//! hidden tiles of a job are at the start of the hidden area.
//!
//! Two options change the program. With `weights = .bfp4` a tile has 576 bytes, a row of four tiles
//! has 2304 bytes and a chunk has five rows. With `act = .silu_product` a block of the first
//! matrix has the tiles gate 0, gate 1, up 0 and up 1 of 64 outputs each, the vector unit makes
//! silu(gate) * up of them in the two gate tiles, and only these two are packed. A slice is one
//! such block. Both options are off for the programs that use relu squared.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Block = ir.function.Block;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

pub const Core = shared.Core;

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
pub const Header = shared.Header;

/// One job, at `jobs_offset + 20 * index` from the args address. `x` and `y` are L1 addresses of
/// tiles of BF16 (2048 bytes each), 24 tiles for the default size. `weights` is the offset of the
/// expert in each bank. The job has `count` slices from slice `first` on. A `count` of zero means
/// all slices, and `first` has no use then.
pub const Job = extern struct {
    x: u32,
    y: u32,
    weights: u32,
    first: u32 = 0,
    count: u32 = 0,
};

/// The most slices of a hidden layer.
pub const max_slices = 8;

comptime {
    std.debug.assert(@sizeOf(Header) == jobs_offset);
    std.debug.assert(@sizeOf(Job) == 20);
}

/// The function between the two matrices. `relu_squared` is (16 tanh(a / 16))^2 for a > 0, 0
/// otherwise. `silu_product` is silu(gate) * up with silu(a) = a / (1 + e^-a).
pub const Act = enum { relu_squared, silu_product };

pub const Options = struct {
    fidelity: shared.Fidelity = .lofi,
    /// Extra work for timing runs.
    probe: emit.Probe = .{},
    /// The format of the running sums. A sum in BF16 is rounded after every step.
    sums: enum { bf16, fp32 } = .bf16,
    reader: Core,
    unpack: Core,
    math: Core,
    pack: Core,
    args: u32,
    /// TRISC2 stores one here when everything is done.
    done: u32,
    /// The ring of chunks, `ring_bytes` long.
    ring: u32,
    /// The hidden tiles, 2048 bytes for each 32 values of `hidden`.
    hidden_at: u32,
    /// Values in a row of x and y, a multiple of 128.
    latent: u32 = 768,
    /// Values in a row of the hidden layer, a multiple of 128.
    hidden: u32 = 4096,
    /// The format of the weights of both matrices.
    weights: shared.WeightFormat = .bfp8,
    act: Act = .relu_squared,
};

pub const BuildError = error{
    SizeNotDivisible,
    SizeOutOfRange,
    ChunksNotWhole,
    RingMisaligned,
    AreaMisaligned,
    AreasOverlap,
} || firmware.Error;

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

/// The block counts and row counts that follow from the sizes.
pub const Geometry = struct {
    /// Rows in a block of w1 and w2, blocks in w1 and w2.
    k1: u32,
    k2: u32,
    blocks1: u32,
    blocks2: u32,
    /// Chunks in one expert.
    chunks: u32,
    hidden_tiles: u32,
    /// The slices of the hidden layer: 8, or fewer when the number of blocks of w1 is not a
    /// multiple of 8.
    slices: u32,
    /// The blocks and the chunks of w1 in one slice, and its rows in each block of w2.
    slice_blocks: u32,
    slice_chunks: u32,
    slice_rows: u32,
    /// The chunks of w1. The chunks of w2 follow them.
    w1_chunks: u32,
    /// The bytes of a row of four weight tiles, the rows in a chunk and its bytes.
    row_bytes: u32,
    chunk_rows: u32,
    chunk_bytes: u32,
    /// The chunks and the rows of the ring and its bytes.
    ring_chunks: u32,
    ring_rows: u32,
    ring_bytes: u32,
    /// The hidden tiles that one block of w1 makes.
    block_tiles: u32,

    pub fn rows(g: Geometry) u32 {
        return g.chunks * g.chunk_rows;
    }
};

pub fn geometry(o: Options) BuildError!Geometry {
    if (o.latent == 0 or o.hidden == 0 or o.latent % 128 != 0 or o.hidden % 128 != 0) return error.SizeNotDivisible;
    if (o.latent / 32 > 1024 or o.hidden / 32 > 1024) return error.SizeOutOfRange;
    const gated = o.act == .silu_product;
    const rows_in_chunk: u32 = switch (o.weights) {
        .bfp8 => chunk_rows,
        .bfp4 => 2,
    };
    const row_size = columns * o.weights.tileBytes();
    const g: Geometry = .{
        .k1 = o.latent / 32,
        .k2 = o.hidden / 32,
        .blocks1 = if (gated) o.hidden / 64 else o.hidden / 128,
        .blocks2 = o.latent / 128,
        .chunks = 0,
        .hidden_tiles = o.hidden / 32,
        .slices = 0,
        .slice_blocks = 0,
        .slice_chunks = 0,
        .slice_rows = 0,
        .w1_chunks = 0,
        .row_bytes = row_size,
        .chunk_rows = rows_in_chunk,
        .chunk_bytes = rows_in_chunk * row_size,
        .ring_chunks = ring_chunks,
        .ring_rows = ring_chunks * rows_in_chunk,
        .ring_bytes = ring_chunks * rows_in_chunk * row_size,
        .block_tiles = if (gated) columns / 2 else columns,
    };
    const rows = g.blocks1 * g.k1 + g.blocks2 * g.k2;
    if (rows % g.chunk_rows != 0 or g.blocks1 * g.k1 % g.chunk_rows != 0) return error.ChunksNotWhole;
    var r = g;
    r.chunks = rows / g.chunk_rows;
    r.slices = if (gated) g.blocks1 else max_slices;
    while (g.blocks1 % r.slices != 0) r.slices /= 2;
    r.slice_blocks = g.blocks1 / r.slices;
    r.slice_chunks = r.slice_blocks * g.k1 / g.chunk_rows;
    r.slice_rows = g.k2 / r.slices;
    r.w1_chunks = g.blocks1 * g.k1 / g.chunk_rows;
    return r;
}

const Range = struct { lo: u32, hi: u32 };

fn checkAreas(o: Options, g: Geometry) BuildError!void {
    if (o.ring % 64 != 0) return error.RingMisaligned;
    if (o.hidden_at % 16 != 0 or o.args % 16 != 0) return error.AreaMisaligned;
    const areas = [_]Range{
        .{ .lo = o.reader.base, .hi = o.reader.limit },
        .{ .lo = o.unpack.base, .hi = o.unpack.limit },
        .{ .lo = o.math.base, .hi = o.math.limit },
        .{ .lo = o.pack.base, .hi = o.pack.limit },
        .{ .lo = o.args, .hi = o.args + jobs_offset + max_jobs * @sizeOf(Job) },
        .{ .lo = o.done, .hi = o.done + 4 },
        .{ .lo = o.ring, .hi = o.ring + g.ring_bytes },
        .{ .lo = o.hidden_at, .hi = o.hidden_at + g.hidden_tiles * tile_bytes },
    };
    for (areas, 0..) |a, i| {
        for (areas[i + 1 ..]) |b| if (a.lo < b.hi and b.lo < a.hi) return error.AreasOverlap;
    }
}

pub const Plan = struct { o: Options, g: Geometry, hook: shared.Hook = .{} };

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    const g = try geometry(o);
    try checkAreas(o, g);
    const plan: Plan = .{ .o = o, .g = g };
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

fn job(comptime name: []const u8) i64 {
    return jobs_offset + @offsetOf(Job, name);
}

/// The byte offset of job `j` in the table, 20 * j.
fn jobAt(e: *Emit, j: Value) Error!Value {
    return e.op(.add, try e.opi(.shl, j, 4), try e.opi(.shl, j, 2));
}

const niu: u32 = 0xffb2_0000;
const columns = 4;

const Slices = struct { first: Value, count: Value };

/// The slices of job `j`. A count of zero in the table means all slices.
fn slicesOf(e: *Emit, p: Plan, j: Value) Error!Slices {
    const jp = try e.index(e.arg(), try jobAt(e, j));
    const count = try e.load(jp, job("count"));
    const first = try e.load(jp, job("first"));
    const all = try e.cmp(.eq, count, try e.c(0));
    return .{ .first = try e.select(all, try e.c(0), first), .count = try e.select(all, try e.c(p.g.slices), count) };
}

const First = struct { chunk: Value, chunks: Value };

/// The chunks of w1 that the slices of job `j` have. They follow each other.
fn firstRun(e: *Emit, p: Plan, j: Value) Error!First {
    const s = try slicesOf(e, p, j);
    return .{ .chunk = try e.opi(.mul, s.first, p.g.slice_chunks), .chunks = try e.opi(.mul, s.count, p.g.slice_chunks) };
}

/// The rows of the slices of a job in one block of w2. They are the chunks `chunk` to
/// `chunk + chunks - 1` of the expert, with `lead` rows at the start and `trail` rows at the end
/// that belong to other slices.
const Run = struct { chunk: Value, chunks: Value, lead: Value, trail: Value, rows: Value };

fn blockRun(e: *Emit, p: Plan, s: Slices, q: Value) Error!Run {
    const g = p.g;
    const three = try e.c(g.chunk_rows);
    const at = try e.op(.add, try e.opi(.mul, q, g.k2), try e.opi(.mul, s.first, g.slice_rows));
    const rows = try e.opi(.mul, s.count, g.slice_rows);
    const lead = try e.op(.rem, at, three);
    const end = try e.op(.add, lead, rows);
    const chunks = try e.op(.div, try e.add(end, g.chunk_rows - 1), three);
    return .{
        .chunk = try e.add(try e.op(.div, at, three), g.w1_chunks),
        .chunks = chunks,
        .lead = lead,
        .trail = try e.op(.sub, try e.op(.mul, chunks, three), end),
        .rows = rows,
    };
}

fn buildReader(e: *Emit, p: Plan) Error!void {
    _ = try emitReader(e, p);
}

/// The reader program. Returns the head of its loop.
pub fn emitReader(e: *Emit, p: Plan) Error!Block {
    const args = e.arg();
    e.probe = p.o.probe;
    const chunk_len = p.g.chunk_bytes;
    const rows_per = p.g.chunk_rows;
    try e.store(niu + 0x60, 0xff);
    try e.store(niu + 0x04, 0);
    try e.store(niu + 0x10, 0);
    try e.storeValue(niu + 0x14, try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff));
    try e.store(niu + 0x1c, 0x10);
    try e.store(niu + 0x20, chunk_len);
    try e.store(niu + 0x24, 0);

    const head = try e.newBlock(6);
    const credit = try e.newBlock(0);
    const take = try e.newBlock(0);
    const gate = try e.newBlock(0);
    const drained = try e.newBlock(0);
    const space = try e.newBlock(0);
    const room = try e.newBlock(0);
    const ready = try e.newBlock(0);
    const issue = try e.newBlock(0);
    const run_end = try e.newBlock(0);
    const next_block = try e.newBlock(0);
    const next_job = try e.newBlock(0);
    const finish = try e.newBlock(0);
    const first_y = try e.add(try e.load(args, header("port")), 12);
    const start = try firstRun(e, p, try e.c(0));
    try e.jump(head, &.{ try e.c(0), try e.c(0), try e.c(0), start.chunk, start.chunks, try e.c(0) });

    // The loop state: chunks issued and credited, the job, the chunk in its expert, the chunks left
    // in its run and the runs of the job that are done. The first run is the w1 chunks of the
    // slices. Each block of w2 is one more run.
    const i = e.param(head, 0);
    const d = e.param(head, 1);
    const jj = e.param(head, 2);
    const ci = e.param(head, 3);
    const left = e.param(head, 4);
    const q = e.param(head, 5);
    const again = [_]Value{ i, d, jj, ci, left, q };
    const waiting = if (p.hook.idle) |idle| try shared.hop(e, idle, &again) else head;
    const waiting_args: []const Value = if (p.hook.idle != null) &.{} else &again;

    e.b = head;
    try e.fence();
    try e.branch(try e.cmp(.ne, d, i), credit, &.{}, gate, &.{});

    e.b = credit;
    {
        const id = try e.opi(.bit_and, d, banks - 1);
        const counter = try e.index(try e.at(niu + 0x240), try e.opi(.shl, id, 2));
        const open = try e.opi(.bit_and, try e.load(counter, 0), 0xff);
        try e.branch(try e.cmp(.eq, open, try e.c(0)), take, &.{}, gate, &.{});
    }

    e.b = take;
    {
        const d1 = try e.add(d, 1);
        try e.save(args, header("produced"), if (rows_per == 3) try e.op(.add, try e.opi(.shl, d1, 1), d1) else try e.opi(.mul, d1, rows_per));
        try e.jump(head, &.{ i, d1, jj, ci, left, q });
    }

    e.b = gate;
    try e.branch(try e.cmp(.ne, jj, try e.load(args, header("jobs"))), space, &.{}, drained, &.{});

    e.b = drained;
    try e.branch(try e.cmp(.eq, d, i), finish, &.{}, waiting, waiting_args);

    e.b = space;
    try e.branch(try e.cmp(.lt, try e.op(.sub, i, d), try e.c(if (e.probe.window == 0) banks else e.probe.window)), room, &.{}, waiting, waiting_args);

    e.b = room;
    {
        const next = try e.add(i, 1);
        const need = if (rows_per == 3) try e.op(.add, try e.opi(.shl, next, 1), next) else try e.opi(.mul, next, rows_per);
        const allowed = try e.add(try e.load(args, header("consumed")), p.g.ring_rows);
        try e.branch(try e.cmp(.le, need, allowed), ready, &.{}, waiting, waiting_args);
    }

    e.b = ready;
    {
        const busy = try e.opi(.bit_and, try e.get(niu + 0x40), 1);
        try e.branch(try e.cmp(.eq, busy, try e.c(0)), issue, &.{}, waiting, waiting_args);
    }

    e.b = issue;
    {
        const weights = try e.load(try e.index(args, try jobAt(e, jj)), job("weights"));
        const off = try e.op(.add, weights, try e.opi(.mul, try e.opi(.shr, ci, 3), chunk_len));
        const bank = try shared.bankOf(e, ci, off);
        const t = try e.opi(.bit_and, bank, 3);
        const y = try e.op(.add, try e.op(.add, t, try e.opi(.shl, t, 1)), first_y);
        const x = try e.add(try e.opi(.shr, bank, 2), 17);
        const coord = try e.op(.bit_or, try e.opi(.shl, y, 6), x);
        const slot = try e.op(.add, try e.c(p.o.ring), try e.opi(.mul, try e.opi(.bit_and, i, ring_chunks - 1), chunk_len));
        try e.storeValue(niu + 0x00, off);
        try e.storeValue(niu + 0x08, coord);
        try e.storeValue(niu + 0x0c, slot);
        try e.storeValue(niu + 0x18, try e.opi(.shl, try e.opi(.bit_and, i, banks - 1), 10));
        if (!e.probe.no_reads) try e.store(niu + 0x40, 1);

        const left1 = try e.add(left, -1);
        try e.branch(try e.cmp(.ne, left1, try e.c(0)), head, &.{ try e.add(i, 1), d, jj, try e.add(ci, 1), left1, q }, run_end, &.{});
    }

    // The run is done. The next one is the next block of w2, or the w1 chunks of the next job.
    e.b = run_end;
    try e.branch(try e.cmp(.ne, try e.add(q, 1), try e.c(p.g.blocks2 + 1)), next_block, &.{}, next_job, &.{});

    e.b = next_block;
    {
        const run = try blockRun(e, p, try slicesOf(e, p, jj), q);
        try e.jump(head, &.{ try e.add(i, 1), d, jj, run.chunk, run.chunks, try e.add(q, 1) });
    }

    e.b = next_job;
    {
        const jj1 = try e.add(jj, 1);
        const run = try firstRun(e, p, jj1);
        try e.jump(head, &.{ try e.add(i, 1), d, jj1, run.chunk, run.chunks, try e.c(0) });
    }

    e.b = finish;
    try e.save(args, header("ended") + 0, try e.c(1));
    try shared.end(e, p.hook, 0);
    return head;
}

/// A phase of TRISC0, w1 or w2. The block it returns takes the blocks left, the context, the
/// ring unit address, the number of rows that the ring has had, the job and the number of rows
/// up to the end of the last row that TRISC0 unpacked. The last two differ by the rows that it
/// stepped over. When no block is left it jumps to `exit` with the job, the context, the ring
/// unit address and the two row counts. A block of w2 starts and ends with rows of other slices.
fn unpackPhase(e: *Emit, p: Plan, w2: bool, exit: Block) Error!Block {
    const args = e.arg();
    const ring_unit = (p.o.ring >> 4) - 1;
    const ring_end = ring_unit + p.g.ring_rows * (p.g.row_bytes / 16);
    const blocks = try e.newBlock(6);
    const begin = try e.newBlock(0);
    const row = try e.newBlock(5);
    const wait = try e.newBlock(5);
    const body = try e.newBlock(5);
    const left = e.param(blocks, 0);
    const ctx = e.param(blocks, 1);
    const j = e.param(blocks, 4);
    const used_to = e.param(blocks, 5);

    e.b = blocks;
    try e.branch(try e.cmp(.ne, left, try e.c(0)), begin, &.{}, exit, &.{ j, ctx, e.param(blocks, 2), e.param(blocks, 3), used_to });

    e.b = begin;
    var rows = try e.c(p.g.k1);
    var trail = try e.c(0);
    if (w2) {
        const run = try blockRun(e, p, try slicesOf(e, p, j), try e.op(.sub, try e.c(p.g.blocks2), left));
        rows = run.rows;
        trail = run.trail;
        const lead = try e.newBlock(3);
        try e.branch(
            try e.cmp(.ne, run.lead, try e.c(0)),
            lead,
            &.{ e.param(blocks, 2), e.param(blocks, 3), run.lead },
            row,
            &.{ try e.c(0), ctx, e.param(blocks, 2), e.param(blocks, 3), used_to },
        );
        e.b = lead;
        const stepped = try stepRow(e, e.param(lead, 0), e.param(lead, 1), ring_unit, ring_end, p.g.row_bytes / 16);
        const n1 = try e.add(e.param(lead, 2), -1);
        try e.branch(try e.cmp(.ne, n1, try e.c(0)), lead, &.{ stepped.b1, stepped.r, n1 }, row, &.{ try e.c(0), ctx, stepped.b1, stepped.r, used_to });
    } else try e.jump(row, &.{ try e.c(0), ctx, e.param(blocks, 2), e.param(blocks, 3), used_to });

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
        const base = if (w2)
            try e.c(((p.o.hidden_at >> 4) -% 1))
        else
            try shared.unit(e, try e.load(try e.index(args, try jobAt(e, j)), job("x")));
        const a1 = try e.op(.add, base, try e.opi(.shl, k, 7));
        const flipped = try shared.unpackRow(e, e.param(body, 1), b1, a1, columns, true, .z);
        const s = e.param(body, 4);
        const used = try e.select(try e.cmp(.eq, s, try e.c(0)), try e.c(0), try e.add(s, -1));
        try e.save(args, header("consumed"), used);
        const stepped = try stepRow(e, b1, r, ring_unit, ring_end, p.g.row_bytes / 16);
        const k1 = try e.add(k, 1);
        const more = try e.cmp(.ne, k1, rows);
        if (w2) {
            const tail = try e.newBlock(3);
            try e.branch(more, row, &.{ k1, flipped, stepped.b1, stepped.r, stepped.r }, tail, &.{ flipped, stepped.b1, stepped.r });
            e.b = tail;
            const skip = try e.newBlock(4);
            const done = [_]Value{ try e.add(left, -1), e.param(tail, 0), e.param(tail, 1), e.param(tail, 2), j, e.param(tail, 2) };
            try e.branch(try e.cmp(.ne, trail, try e.c(0)), skip, &.{ e.param(tail, 1), e.param(tail, 2), trail, e.param(tail, 0) }, blocks, &done);
            e.b = skip;
            const over = try stepRow(e, e.param(skip, 0), e.param(skip, 1), ring_unit, ring_end, p.g.row_bytes / 16);
            const n1 = try e.add(e.param(skip, 2), -1);
            const after = [_]Value{ try e.add(left, -1), e.param(skip, 3), over.b1, over.r, j, e.param(tail, 2) };
            try e.branch(try e.cmp(.ne, n1, try e.c(0)), skip, &.{ over.b1, over.r, n1, e.param(skip, 3) }, blocks, &after);
        } else {
            try e.branch(more, row, &.{ k1, flipped, stepped.b1, stepped.r, stepped.r }, blocks, &.{ try e.add(left, -1), flipped, stepped.b1, stepped.r, j, stepped.r });
        }
    }
    return blocks;
}

/// The ring unit address and the row count after one row of the ring.
fn stepRow(e: *Emit, b1: Value, r: Value, ring_unit: u32, ring_end: u32, row_units: u32) Error!struct { b1: Value, r: Value } {
    const b2 = try e.add(b1, row_units);
    return .{ .b1 = try e.select(try e.cmp(.eq, b2, try e.c(ring_end)), try e.c(ring_unit), b2), .r = try e.add(r, 1) };
}

pub fn buildUnpack(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, p.g.k1, true, p.o.weights, .z);

    const jobs = try e.newBlock(5);
    const mid = try e.newBlock(5);
    const next = try e.newBlock(5);
    const finish = try e.newBlock(0);
    const entry = e.b;
    const w1 = try unpackPhase(e, p, false, mid);
    const w2 = try unpackPhase(e, p, true, next);
    const kt = encode.SetdmaregImmediate{ .result_half_reg = 2 * config.gpr_kt_dim };
    e.b = entry;
    try e.jump(jobs, &.{ try e.c(0), try e.c(0), try e.c((p.o.ring >> 4) -% 1), try e.c(0), try e.c(0) });

    e.b = jobs;
    {
        const j = e.param(jobs, 0);
        var word = kt;
        word.new_value = @intCast(p.g.k1);
        try e.push(.{ .setdmareg_immediate = word });
        const more = try e.cmp(.ne, j, try e.load(args, header("jobs")));
        const blocks = try e.opi(.mul, (try slicesOf(e, p, j)).count, p.g.slice_blocks);
        const first = [_]Value{ blocks, e.param(jobs, 1), e.param(jobs, 2), e.param(jobs, 3), j, e.param(jobs, 4) };
        try e.branch(more, w1, &first, finish, &.{});
    }

    e.b = mid;
    {
        const j = e.param(mid, 0);
        const rows = try e.opi(.mul, (try slicesOf(e, p, j)).count, p.g.slice_rows);
        try e.pushWord(try e.add(try e.opi(.shl, rows, 8), @as(u32, @bitCast(kt))));
        try e.pollAbove(args, header("hidden_ready"), j);
        try e.jump(w2, &.{ try e.c(p.g.blocks2), e.param(mid, 1), e.param(mid, 2), e.param(mid, 3), j, e.param(mid, 4) });
    }

    e.b = next;
    try e.jump(jobs, &.{ try e.add(e.param(next, 0), 1), e.param(next, 1), e.param(next, 2), e.param(next, 3), e.param(next, 4) });

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.save(args, header("ended") + 4, try e.c(1));
    try shared.end(e, p.hook, 0);
}

const vector_constants = [_]f32{ -4.93181e-09, 4.85865e-06, -0.00256054, 16.0 };

/// The words of the activation of one group of two rows of Dst at `imm`.
pub fn activationWords(imm: u10, wide: bool) [12]u32 {
    const format: u4 = if (wide) 3 else 2;
    const mad = struct {
        fn w(va: u4, vb: u4, vc: u4, vd: u4) u32 {
            return @bitCast(encode.Sfpmad{ .va = va, .vb = vb, .vc = vc, .vd = vd });
        }
    }.w;
    const load: encode.Sfpload = .{ .vd = 0, .mod0 = format, .addr_mod = 7, .imm10 = imm };
    const store: encode.Sfpstore = .{ .vd = 2, .mod0 = format, .addr_mod = 7, .imm10 = imm };
    const all: encode.Sfpencc = .{ .imm2 = 3, .mod1 = 0xa };
    return .{
        @bitCast(load),
        @bitCast(encode.Sfpsetcc{}),
        @bitCast(encode.Sfpmov{ .vc = 9, .vd = 0 }),
        @bitCast(all),
        @bitCast(encode.Sfpmov{ .vc = 7, .vd = 3 }),
        @bitCast(encode.Sfpswap{ .vc = 3, .vd = 0, .mod1 = 1 }),
        mad(0, 0, 9, 1),
        mad(4, 1, 5, 2),
        mad(2, 1, 6, 2),
        mad(2, 1, 10, 2),
        mad(2, 1, 9, 2),
        @bitCast(store),
    };
}

/// The words that set up the vector unit once: address modifier 7 to zero, all lanes on and the
/// four constants.
pub fn vectorSetup() [12]u32 {
    var w: [12]u32 = undefined;
    w[0] = @bitCast(encode.Setc16{ .cfg_index = config.addrModAb(7) });
    w[1] = @bitCast(encode.Setc16{ .cfg_index = config.addrModDst(7) });
    w[2] = @bitCast(encode.Setc16{ .cfg_index = config.addrModBias(7) });
    w[3] = @bitCast(encode.Sfpencc{ .imm2 = 3, .mod1 = 0xa });
    for (vector_constants, 0..) |v, r| {
        const bits: u32 = @bitCast(v);
        w[4 + 2 * r] = @bitCast(encode.Sfploadi{ .vd = @intCast(4 + r), .mod0 = 8, .imm16 = @intCast(bits >> 16) });
        w[5 + 2 * r] = @bitCast(encode.Sfploadi{ .vd = @intCast(4 + r), .mod0 = 10, .imm16 = @truncate(bits) });
    }
    return w;
}

/// The constants of silu, as the upper 16 bits of an FP32 value. They are in the registers 6 and 7,
/// which keep their lower 16 bits at zero.
const silu_constants = struct {
    const minus_one: u16 = 0xbf80;
    const clamp: u16 = 0xc140;
    /// The coefficients of 1, x, x^2 and x^3 of a polynomial of exp(x / 16).
    const exp_c1: u16 = 0x3d80;
    const exp_c2: u16 = 0x3b00;
    const exp_c3: u16 = 0x381b;
    /// The coefficients of w, w^2 and w^3 of a polynomial of 1 / (1 + w).
    const rec_d0: u16 = 0xbf78;
    const rec_d1: u16 = 0x3f3e;
    const rec_d2: u16 = 0xbe90;
};

/// The words of silu(gate) * up for one group of two rows of Dst. The gate is at `imm`, up is at
/// `imm + 128` and the result goes to `imm`. With t = |gate| and w = e^-t, silu(gate) is
/// max(gate, 0) - t w / (1 + w). Here t is at most 12, e^x is the 16th power of a polynomial of
/// e^(x / 16) and 1 / (1 + w) is a polynomial. The error is below 4e-4 for gate from -34 to 34.
pub const silu_group_words = 30;

pub fn siluWords(imm: u10, wide: bool) [silu_group_words]u32 {
    const format: u4 = if (wide) 3 else 2;
    const k = silu_constants;
    const mad = struct {
        fn w(va: u4, vb: u4, vc: u4, vd: u4) u32 {
            return @bitCast(encode.Sfpmad{ .va = va, .vb = vb, .vc = vc, .vd = vd });
        }
    }.w;
    const mov = struct {
        fn w(vc: u4, vd: u4) u32 {
            return @bitCast(encode.Sfpmov{ .vc = vc, .vd = vd });
        }
    }.w;
    const swap = struct {
        fn w(vc: u4, vd: u4) u32 {
            return @bitCast(encode.Sfpswap{ .vc = vc, .vd = vd, .mod1 = 1 });
        }
    }.w;
    const load = struct {
        fn w(vd: u4, f: u4, at: u10) u32 {
            return @bitCast(encode.Sfpload{ .vd = vd, .mod0 = f, .addr_mod = 7, .imm10 = at });
        }
    }.w;
    const set = struct {
        fn w(vd: u4, v: u16) u32 {
            return @bitCast(encode.Sfploadi{ .vd = vd, .mod0 = 8, .imm16 = v });
        }
    }.w;
    return .{
        load(0, format, imm),
        load(1, format, imm + 128),
        mov(0, 2),
        mov(9, 3),
        swap(3, 2),
        set(7, k.minus_one),
        mad(3, 7, 2, 2),
        set(7, k.clamp),
        mov(7, 4),
        swap(2, 4),
        set(7, k.exp_c3),
        set(6, k.exp_c2),
        mad(7, 2, 6, 5),
        set(7, k.exp_c1),
        mad(5, 2, 7, 5),
        mad(5, 2, 10, 5),
        mad(5, 5, 9, 5),
        mad(5, 5, 9, 5),
        mad(5, 5, 9, 5),
        mad(5, 5, 9, 5),
        set(7, k.rec_d2),
        set(6, k.rec_d1),
        mad(7, 5, 6, 0),
        set(7, k.rec_d0),
        mad(0, 5, 7, 0),
        mad(0, 5, 10, 0),
        mad(0, 5, 9, 0),
        mad(0, 2, 3, 0),
        mad(0, 1, 9, 0),
        @bitCast(encode.Sfpstore{ .vd = 0, .mod0 = format, .addr_mod = 7, .imm10 = imm }),
    };
}

/// The words that set up the vector unit for silu once: the same as `vectorSetup` up to the
/// constants, and the lower halves of the registers 6 and 7 at zero.
pub fn siluSetup() [6]u32 {
    return .{
        @bitCast(encode.Setc16{ .cfg_index = config.addrModAb(7) }),
        @bitCast(encode.Setc16{ .cfg_index = config.addrModDst(7) }),
        @bitCast(encode.Setc16{ .cfg_index = config.addrModBias(7) }),
        @bitCast(encode.Sfpencc{ .imm2 = 3, .mod1 = 0xa }),
        @bitCast(encode.Sfploadi{ .vd = 6, .mod0 = 10, .imm16 = 0 }),
        @bitCast(encode.Sfploadi{ .vd = 7, .mod0 = 10, .imm16 = 0 }),
    };
}

/// The wait for the matrix unit that comes before the activation of a block.
pub const activation_wait: u32 = @bitCast(encode.Stallwait{ .condition_mask = 0x10, .block_mask = 0x100 });

/// Loads `words` into the replay buffer from the entry `index`.
fn loadReplay(e: *Emit, index: u5, words: []const u32) Error!void {
    try e.push(.{ .replay = .{ .load = true, .count = @intCast(words.len), .index = index } });
    for (words) |w| try e.pushWord(try e.c(w));
}

/// The activation of the four output tiles of the half `half` of Dst, from 32 groups of two
/// rows for each tile. The current block ends in a new block after it.
fn activation(e: *Emit, half: Value, wide: bool) Error!void {
    try e.pushWord(try e.c(activation_wait));
    const tile = try e.newBlock(1);
    const group = try e.newBlock(1);
    const done = try e.newBlock(0);
    try e.jump(tile, &.{try e.c(0)});

    e.b = tile;
    const c = e.param(tile, 0);
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_dest_target_math_offset };
    const base = try e.op(.add, try e.opi(.mul, half, 0x200), try e.opi(.shl, c, 6));
    try e.pushWord(try e.add(base, @as(u32, @bitCast(setc))));
    try e.jump(group, &.{try e.c(0)});

    e.b = group;
    const g = e.param(group, 0);
    const imm = try e.opi(.shl, g, 1);
    const words = activationWords(0, wide);
    try e.pushWord(try e.add(imm, words[0]));
    try e.push(.{ .replay = .{ .count = @intCast(words.len - 2), .index = 0 } });
    try e.pushWord(try e.add(imm, words[words.len - 1]));
    const g1 = try e.add(g, 1);
    const c1 = try e.add(c, 1);
    const last = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, g1, try e.c(32)), group, &.{g1}, last, &.{});
    e.b = last;
    try e.branch(try e.cmp(.ne, c1, try e.c(columns)), tile, &.{c1}, done, &.{});
    e.b = done;
}

/// The silu product of the two gate tiles and the two up tiles of the half `half` of Dst. The
/// result is in the gate tiles. The current block ends in a new block after it.
fn siluActivation(e: *Emit, half: Value, wide: bool, two_passes: bool) Error!void {
    try e.pushWord(try e.c(activation_wait));
    const fixed = siluWords(0, wide);
    try loadReplay(e, 0, fixed[2 .. fixed.len - 1]);
    const tile = try e.newBlock(1);
    const group = try e.newBlock(1);
    const done = try e.newBlock(0);
    try e.jump(tile, &.{try e.c(0)});

    e.b = tile;
    const c = e.param(tile, 0);
    const setc: encode.Setc16 = .{ .cfg_index = config.thread_dest_target_math_offset };
    const base = try e.op(.add, try e.opi(.mul, half, 0x200), try e.opi(.shl, c, 6));
    try e.pushWord(try e.add(base, @as(u32, @bitCast(setc))));
    try e.jump(group, &.{try e.c(0)});

    e.b = group;
    const g = e.param(group, 0);
    const imm = try e.opi(.shl, g, 1);
    const words = siluWords(0, wide);
    try e.pushWord(try e.add(imm, words[0]));
    try e.pushWord(try e.add(imm, words[1]));
    try e.push(.{ .replay = .{ .count = @intCast(words.len - 3), .index = 0 } });
    try e.pushWord(try e.add(imm, words[words.len - 1]));
    const g1 = try e.add(g, 1);
    const c1 = try e.add(c, 1);
    const last = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, g1, try e.c(32)), group, &.{g1}, last, &.{});
    e.b = last;
    try e.branch(try e.cmp(.ne, c1, try e.c(columns / 2)), tile, &.{c1}, done, &.{});
    e.b = done;
    try shared.mvmulReplay(e, two_passes);
}

/// A phase of TRISC1. The block it returns takes the blocks left, the half of Dst, the rows of a
/// block and the job. When no block is left it jumps to `exit` with the half and the job.
fn mathPhase(e: *Emit, p: Plan, w2: bool, exit: Block) Error!Block {
    const blocks = try e.newBlock(4);
    const start = try e.newBlock(0);
    const tile = try e.newBlock(1);
    const stop = try e.newBlock(0);
    const left = e.param(blocks, 0);
    const half = e.param(blocks, 1);
    const rows = e.param(blocks, 2);
    const j = e.param(blocks, 3);

    e.b = blocks;
    try e.branch(try e.cmp(.ne, left, try e.c(0)), start, &.{}, exit, &.{ half, j });

    e.b = start;
    try shared.mathStart(e);
    try e.jump(tile, &.{try e.c(0)});

    e.b = tile;
    {
        const k = e.param(tile, 0);
        try shared.mathTile(e, half, columns);
        const k1 = try e.add(k, 1);
        try e.branch(try e.cmp(.ne, k1, rows), tile, &.{k1}, stop, &.{});
    }

    e.b = stop;
    if (!w2) switch (p.o.act) {
        .relu_squared => try activation(e, half, p.o.sums == .fp32),
        .silu_product => try siluActivation(e, half, p.o.sums == .fp32, p.o.fidelity != .lofi),
    };
    const flipped = try shared.mathEnd(e, half);
    try e.jump(blocks, &.{ try e.add(left, -1), flipped, rows, j });
    return blocks;
}

pub fn buildMath(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    try shared.waitStart(e);
    try shared.mathSetup(e, p.o.fidelity, true, p.o.sums == .fp32);
    switch (p.o.act) {
        .relu_squared => {
            for (vectorSetup()) |w| try e.pushWord(try e.c(w));
            const fixed = activationWords(0, p.o.sums == .fp32);
            try loadReplay(e, 0, fixed[1 .. fixed.len - 1]);
        },
        .silu_product => for (siluSetup()) |w| try e.pushWord(try e.c(w)),
    }

    const jobs = try e.newBlock(3);
    const mid = try e.newBlock(2);
    const next = try e.newBlock(2);
    const finish = try e.newBlock(0);
    const entry = e.b;
    const w1 = try mathPhase(e, p, false, mid);
    const w2 = try mathPhase(e, p, true, next);
    e.b = entry;
    try e.jump(jobs, &.{ try e.load(args, header("jobs")), try e.c(0), try e.c(0) });

    e.b = jobs;
    {
        const blocks = try e.opi(.mul, (try slicesOf(e, p, e.param(jobs, 2))).count, p.g.slice_blocks);
        const first = [_]Value{ blocks, e.param(jobs, 1), try e.c(p.g.k1), e.param(jobs, 2) };
        try e.branch(try e.cmp(.ne, e.param(jobs, 0), try e.c(0)), w1, &first, finish, &.{});
    }

    e.b = mid;
    {
        const j = e.param(mid, 1);
        const rows = try e.opi(.mul, (try slicesOf(e, p, j)).count, p.g.slice_rows);
        try e.jump(w2, &.{ try e.c(p.g.blocks2), e.param(mid, 0), rows, j });
    }

    e.b = next;
    try e.jump(jobs, &.{ try e.add(e.param(jobs, 0), -1), e.param(next, 0), try e.add(e.param(next, 1), 1) });

    e.b = finish;
    try e.drain(config.tensix_sync);
    try e.save(args, header("ended") + 8, try e.c(1));
    try shared.end(e, p.hook, 0);
}

/// A phase of TRISC2. The block it returns takes the blocks left, the half of Dst and the unit
/// address of the output. When no block is left it jumps to `exit` with the half.
fn packPhase(e: *Emit, exit: Block, wide: bool, tiles: u32) Error!Block {
    const blocks = try e.newBlock(3);
    const body = try e.newBlock(0);
    const left = e.param(blocks, 0);
    const half = e.param(blocks, 1);
    const at = e.param(blocks, 2);

    e.b = blocks;
    try e.branch(try e.cmp(.ne, left, try e.c(0)), body, &.{}, exit, &.{half});

    e.b = body;
    const flipped = try shared.packBlock(e, half, at, tiles, wide);
    try e.jump(blocks, &.{ try e.add(left, -1), flipped, try e.add(at, shared.in0_tile_units * tiles) });
    return blocks;
}

pub fn buildPack(e: *Emit, p: Plan) Error!void {
    const args = e.arg();
    e.probe = p.o.probe;
    try shared.waitStart(e);
    try shared.packSetup(e, p.o.sums == .fp32);

    const jobs = try e.newBlock(2);
    const hid = try e.newBlock(1);
    const next = try e.newBlock(1);
    const finish = try e.newBlock(0);
    const entry = e.b;
    const w1 = try packPhase(e, hid, p.o.sums == .fp32, p.g.block_tiles);
    const w2 = try packPhase(e, next, p.o.sums == .fp32, columns);
    e.b = entry;
    try e.jump(jobs, &.{ try e.c(0), try e.c(0) });

    e.b = jobs;
    {
        const j = e.param(jobs, 0);
        const more = try e.cmp(.ne, j, try e.load(args, header("jobs")));
        const blocks = try e.opi(.mul, (try slicesOf(e, p, j)).count, p.g.slice_blocks);
        try e.branch(more, w1, &.{ blocks, e.param(jobs, 1), try e.c((p.o.hidden_at >> 4) -% 1) }, finish, &.{});
    }

    e.b = hid;
    {
        const j = e.param(jobs, 0);
        try shared.packLanded(e);
        try e.save(args, header("hidden_ready"), try e.add(j, 1));
        const y = try shared.unit(e, try e.load(try e.index(args, try jobAt(e, j)), job("y")));
        try e.jump(w2, &.{ try e.c(p.g.blocks2), e.param(hid, 0), y });
    }

    e.b = next;
    if (p.hook.landed) {
        try shared.packLanded(e);
        try e.save(args, header("landed"), try e.add(e.param(jobs, 0), 1));
    }
    try e.jump(jobs, &.{ try e.add(e.param(jobs, 0), 1), e.param(next, 0) });

    e.b = finish;
    try shared.packLanded(e);
    for (0..3) |n| try e.pollSet(try e.f.appendArithImm(e.b, e.ptr, .add, args, header("ended") + 4 * @as(i64, @intCast(n))));
    try shared.end(e, p.hook, 1);
}
