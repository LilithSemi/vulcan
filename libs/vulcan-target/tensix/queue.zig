//! The four control core programs of a Tensix tile that take their rounds from a ring in host
//! memory. The rounds, their jobs and the pieces of work are the ones of service.zig. The host
//! does not write the job tables of the tile. It writes the round into a slot of the ring, then
//! counts the doorbell word of each tile up. The tile reads its own record of the round with
//! acknowledged reads, and it keeps the record of the next round ready while a round runs.
//!
//! One tile has the role feeder. For each round it reads the shared input from host memory into
//! its own input area, copies it to the same address of every other tile with acknowledged
//! multicast writes, waits for all acknowledgements, and then multicasts the number of the
//! round. A tile starts the math of a round only when this number has arrived. The feeder has no
//! jobs, so the acknowledgements that it counts are the ones of its own multicasts.
//!
//! A job of a matrix round can bring its own input. The record then has a word for the job in
//! the own table. The tile reads the input from host memory into the `x` area of the job with
//! acknowledged reads, in batches and in the order of the jobs, and only when the reader cannot
//! start a read of weights. TRISC0 starts a job when its input is in L1. The shared input of a
//! round can be empty.
//!
//! A round can send its input as rows: `RecordHeader.tile_bytes` is not zero, and the input is
//! `RecordHeader.rows` rows of BF16 values for each input tile. The bytes of a tile are the rows of
//! face 0, of face 1, of face 2 and of face 3, with 32 bytes for each row, and the tiles follow each
//! other. A word of the own table is then `rowWord`. Before the round starts, the reader moves the
//! pieces of each tile into the x tiles of each job with a word. Rows that the round lacks keep
//! their values.
//!
//! The host program, for each tile, once before the start:
//!
//! 1. Set the whole args area and the block to zero. Write `Header.port` and `Header.host_flag`, the host
//!    address of the flag word of the tile. Write `Config` into the block.
//! 2. Start the four cores.
//!
//! For each round `n`, counted from 1:
//!
//! 1. Wait until every tile has its flag word at `n - 2` or above. The host has at most two
//!    rounds open. Then input area `(n - 1) % 2` is free in all tiles, the host input buffer and
//!    the slot of the round are free, and the result buffer of round `n - 2` has been taken.
//! 2. Write the input of the round to its host buffer. Write the record of each tile into slot
//!    `(n - 1) % slots`, then make the writes visible with a store fence.
//! 3. Write `n` to the doorbell word of each tile.
//!
//! A job with its own input has the word `ownWord` in the own table of the record. The first
//! `RecordHeader.own_jobs` jobs have a word, and the word of a job with the shared input is zero.
//! The input is at `RecordHeader.own` plus the offset of the word. `x` of the job is a place that
//! no other job of the round uses. The host does not change the input before the flag of the round.
//!
//! A tile that has finished round `n` writes `n` to its flag word in host memory, after all its
//! result rows are acknowledged. The flag of the feeder follows the multicast of the input, so
//! when all flags of round `n` are in, the host input buffer is free. Round `n` has kind stop
//! in the last round. Then the tile ends all four programs and no flag follows.

const std = @import("std");
const ir = @import("vulcan-ir");
const emit = @import("emit.zig");
const expert = @import("expert.zig");
const matrix = @import("matrix.zig");
const service = @import("service.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

pub const Kind = service.Kind;
pub const Images = service.Images;
pub const BuildError = service.BuildError;

/// The words that the host writes once for each tile. Addresses of the host have the bits that
/// the driver gives, and the bits 58 and 59 are zero.
pub const Config = extern struct {
    /// The host address of slot 0 of the ring, low half first.
    ring: [2]u32,
    /// The bytes from one slot to the next, and the bytes of one record. A slot holds the records
    /// of all tiles, the record of tile `i` is at `i * record_bytes` in it.
    slot_stride: u32,
    record_bytes: u32,
    /// The number of slots, a power of two.
    slots: u32,
    /// The index of the tile.
    tile: u32,
    /// One for the feeder, zero for the other tiles.
    feeder: u32,
    /// The number of jobs that a record has room for, see `Layout`.
    record_jobs: u32,
    /// The bytes of one input area.
    area_bytes: u32,
    /// Feeder only: the rectangles of the multicast as `NOC_RET_ADDR_HI` words, see `Rect`, and
    /// the number of tiles that receive in each.
    rects: [3]u32,
    receivers: [3]u32,
    /// The number of words of the own table that a record has room for.
    own_room: u32 = 0,
    spare: [16]u32 = @splat(0),
};

/// The words that the program keeps for itself.
pub const State = extern struct {
    /// The number of the last round that started.
    ran: u32 = 0,
    /// The number of the last record that a read was sent for.
    fetched: u32 = 0,
    /// The number of the record in the landing buffer, zero when the buffer is free.
    landed: u32 = 0,
    /// One while the read of the record is open.
    reading: u32 = 0,
    /// The jobs below this number have their x tiles in L1. TRISC0 reads it.
    own_ready: u32 = 0,
    /// The next word of the own table, the words that the round has, the reads that are open and
    /// their bytes.
    own_next: u32 = 0,
    own_count: u32 = 0,
    own_open: u32 = 0,
    own_bytes: u32 = 0,
    /// The host address of the own inputs of the round.
    own_base: [2]u32 = @splat(0),
    /// Where the program of NCRISC is in a move, see `service.setPhase`. The host reads it.
    phase: u32 = 0,
    /// The own word and the face of the spread, while the core copies the pieces.
    walk: [2]u32 = @splat(0),
    spare: [2]u32 = @splat(0),
};

/// The memory of the tile that belongs to the queue. The doorbell and the number of the input
/// each have a line of 64 bytes, and the network writes them.
pub const Block = extern struct {
    config: Config,
    /// The number of the last round that the host has put in the ring.
    doorbell: [16]u32 = @splat(0),
    /// The number of the last input that is complete in the input area of its round.
    input: [16]u32 = @splat(0),
    state: State = .{},
    /// The own table of the running round, copied from the record.
    own: [shared.max_jobs]u32 = @splat(0),
};

/// The head of a record, 64 bytes. The jobs follow it in the form of the table of service.zig,
/// then one word for each job that is the count of ranges, then the own table, then the ranges. See
/// `Layout`.
pub const RecordHeader = extern struct {
    /// The number of the round.
    seq: u32,
    kind: u32,
    jobs: u32,
    entries: u32,
    /// The host address of the input and its bytes. All tiles have the same values.
    input: [2]u32,
    input_bytes: u32,
    /// The host address that the offsets of the own table count from, and the number of words
    /// that the round has in the table.
    own: [2]u32 = @splat(0),
    own_jobs: u32 = 0,
    /// The bytes of one input tile of the rows (64 for each row) and the number of rows, or zero for
    /// both when the input is tiles. See `spread`.
    tile_bytes: u32 = 0,
    rows: u32 = 0,
    /// One when the tile reads the blocks of rows of its only job from host memory before the round.
    /// `own` is their address, `tile_bytes` and `rows` give their form and the one word of the own
    /// table is `rowWord(0, tiles)`.
    gather: u32 = 0,
    spare: [3]u32 = @splat(0),
};

/// The places in a record that has room for `jobs` jobs and `entries` ranges.
pub const Layout = struct {
    jobs: u32,
    entries: u32,
    /// The words of the own table. A record without own inputs has none.
    own: u32 = 0,

    pub const jobs_at = @sizeOf(RecordHeader);

    pub fn countsAt(l: Layout) u32 {
        return jobs_at + l.jobs * service.job_bytes;
    }

    pub fn ownAt(l: Layout) u32 {
        return l.countsAt() + 4 * l.jobs;
    }

    pub fn entriesAt(l: Layout) u32 {
        return l.ownAt() + 4 * l.own;
    }

    pub fn bytes(l: Layout) u32 {
        return std.mem.alignForward(u32, l.entriesAt() + l.entries * @sizeOf(service.Entry), 64);
    }
};

/// A rectangle of tiles for a multicast on the first network, in the coordinates that the tiles
/// use for each other.
pub const Rect = struct {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,

    /// The value of `NOC_RET_ADDR_HI` of a broadcast: end x, end y, start x and start y. On the
    /// first network the start is not above the end.
    pub fn word(r: Rect) u32 {
        return r.x1 | r.y1 << 6 | r.x0 << 12 | r.y0 << 18;
    }

    pub fn contains(r: Rect, x: u32, y: u32) bool {
        return x >= r.x0 and x <= r.x1 and y >= r.y0 and y <= r.y1;
    }

    pub fn tiles(r: Rect) u32 {
        return (r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1);
    }
};

/// The tile of the feeder of a chip with 120 tiles, the corner of the grid. A rectangle may not
/// hold the tile that sends. The rectangles hold the 119 other tiles and no tile of the columns
/// 8 and 9.
pub const feeder_x: u32 = 14;
pub const feeder_y: u32 = 11;
pub const rects = [3]Rect{
    .{ .x0 = 1, .y0 = 2, .x1 = 7, .y1 = 11 },
    .{ .x0 = 10, .y0 = 2, .x1 = 13, .y1 = 11 },
    .{ .x0 = 14, .y0 = 2, .x1 = 14, .y1 = 10 },
};

/// The most bytes of one packet of the network. A longer write is split by the hardware.
pub const packet_bytes = 16384;

/// The word of the own table for a job: the offset from `RecordHeader.own` and the bytes, both in
/// tiles of 2048 bytes. A word with no tiles means that the job uses the shared input.
pub fn ownWord(offset: u32, tiles: u32) u32 {
    std.debug.assert(offset < 1 << 24 and tiles < 1 << 8);
    return tiles << 24 | offset;
}

/// The word of the own table of a round with rows: the first input tile and the number
/// of tiles, the same form as `ownWord`. A word with no tiles means that the job uses the x of an
/// earlier job.
pub fn rowWord(first: u32, tiles: u32) u32 {
    return ownWord(first, tiles);
}

/// A new read of an own input starts only while the open reads have fewer bytes than this.
pub const own_batch_bytes = 65536;

comptime {
    std.debug.assert(@sizeOf(Config) == 128);
    std.debug.assert(@sizeOf(State) == 64);
    std.debug.assert(@sizeOf(RecordHeader) == 64);
    std.debug.assert(@sizeOf(Block) == 320 + 4 * shared.max_jobs);
}

pub const niu = service.niu;
/// The third request initiator reads host memory and the fourth sends the multicasts. The first
/// reads the weights and the second writes the results.
pub const niu_read: u32 = niu + 0x1000;
pub const niu_cast: u32 = niu + 0x1800;
/// Transaction IDs. The weights use 0 to 7 and the results 8.
pub const record_id: u32 = 9;
pub const input_id: u32 = 10;
pub const cast_id: u32 = 11;
pub const own_id: u32 = 12;
/// A write to many tiles that gets an acknowledgement from each, on the static virtual channel
/// with class 0b10 and buddy bit 1. The sending tile is not in the rectangle.
pub const cast_ctrl: u32 = 2 | 1 << 4 | 1 << 5 | 1 << 7 | 1 << 13 | 0b10 << 14;
/// The counter of the transactions that are not finished, for a transaction ID.
const outstanding: u32 = niu + 0x240;
const clear_outstanding: u32 = niu + 0x60;

pub const Options = struct {
    service: service.Options,
    /// The `Block`.
    block: u32,
    /// The buffer for the record of the next round, `landing_bytes` long.
    landing: u32,
    landing_bytes: u32,
    /// Two input areas, each `area_bytes` long. Round `n` uses area `(n - 1) % 2`.
    input: u32,
    area_bytes: u32,
};

pub const Plan = struct { s: service.Plan, q: Options };

pub fn plan(o: Options) BuildError!Plan {
    const s = o.service;
    const g = try expert.geometry(service.expertOptions(s));
    const ready = o.block + @as(u32, @intCast(state("own_ready")));
    return .{ .s = .{ .o = s, .g = g, .ready = ready, .moves = !s.probe.cpu_output, .phase_at = o.block + @as(u32, @intCast(state("phase"))) }, .q = o };
}

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    const s = o.service;
    const g = try expert.geometry(service.expertOptions(s));
    if (o.block % 64 != 0 or o.landing % 64 != 0 or o.input % 64 != 0 or o.area_bytes % 64 != 0) return error.AreaMisaligned;
    try service.checkAreas(s, g, &.{
        .{ .lo = o.block, .hi = o.block + @sizeOf(Block) },
        .{ .lo = o.landing, .hi = o.landing + o.landing_bytes },
        .{ .lo = o.input, .hi = o.input + 2 * o.area_bytes },
    });
    const p = try plan(o);
    var reader = try shared.imageParts(allocator, Plan, p, &reader_parts, s.reader, s.args, null);
    errdefer reader.deinit(allocator);
    var unpack = try shared.imageParts(allocator, service.Plan, p.s, &service.unpack_parts, s.unpack, s.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.imageParts(allocator, service.Plan, p.s, &service.math_parts, s.math, s.args, null);
    errdefer math.deinit(allocator);
    const pack = try shared.imageParts(allocator, service.Plan, p.s, &service.pack_parts, s.pack, s.args, s.done);
    return .{ .reader = reader, .unpack = unpack, .math = math, .pack = pack };
}

pub const reader_parts = [_]shared.Part(Plan){
    .{ .name = "main", .body = buildReader },
    .{ .name = "expert_round", .body = readerExpert },
    .{ .name = "matrix_round", .body = readerMatrix },
    .{ .name = "own_step", .body = buildOwn },
};

fn readerExpert(e: *Emit, qp: Plan) Error!void {
    var p = qp.s;
    p.step = .{ .ctx = &qp, .run = prefetch };
    try service.readerExpert(e, p);
}

fn readerMatrix(e: *Emit, qp: Plan) Error!void {
    var p = qp.s;
    p.step = .{ .ctx = &qp, .run = prefetchMatrix };
    try service.readerMatrix(e, p);
}

fn config(comptime name: []const u8) i64 {
    return @offsetOf(Block, "config") + @offsetOf(Config, name);
}

fn state(comptime name: []const u8) i64 {
    return @offsetOf(Block, "state") + @offsetOf(State, name);
}

fn block(comptime name: []const u8) i64 {
    return @offsetOf(Block, name);
}

fn record(comptime name: []const u8) i64 {
    return @offsetOf(RecordHeader, name);
}

/// A number that has reached `than` or passed it, with the counts taken modulo 2^32.
fn reached(e: *Emit, number: Value, than: Value) Error!Value {
    return e.cmp(.lt, try e.op(.sub, number, than), try e.c(0x8000_0000));
}

/// The count of own coordinates, the form that the requests use.
fn ownNode(e: *Emit) Error!Value {
    return e.opi(.bit_and, try e.get(niu + 0x148), 0xfff);
}

fn waitFree(e: *Emit, initiator: u32) Error!void {
    const wait = try e.newBlock(0);
    const go = try e.newBlock(0);
    try e.jump(wait, &.{});
    e.b = wait;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(initiator + 0x40), 1), try e.c(0)), go, &.{}, wait, &.{});
    e.b = go;
}

/// Starts the request that the fields of an initiator describe. The core reads the start register
/// back, so that the counters hold the request when it reads them.
fn start(e: *Emit, initiator: u32) Error!void {
    try e.store(initiator + 0x40, 1);
    _ = try e.get(initiator + 0x40);
}

/// Loops until the transaction counter of `id` is zero. The counter does not hold a request that
/// is still in the initiator, so wait for that first.
fn waitCounter(e: *Emit, id: u32) Error!void {
    const wait = try e.newBlock(0);
    const done = try e.newBlock(0);
    try e.jump(wait, &.{});
    e.b = wait;
    const left = try e.opi(.bit_and, try e.get(outstanding + 4 * id), 0xff);
    try e.branch(try e.cmp(.eq, left, try e.c(0)), done, &.{}, wait, &.{});
    e.b = done;
    try e.fence();
}

/// The step of the reader when it waits: the read of the record of the next round. It sends the
/// read when the doorbell has the round and the landing buffer is free, and it sees when the read
/// has ended. It does at most one thing and does not wait.
fn prefetch(ctx: *const anyopaque, e: *Emit) Error!void {
    const p: *const Plan = @ptrCast(@alignCast(ctx));
    const q = p.q;
    const qb = try e.at(q.block);
    const check = try e.newBlock(0);
    const finish = try e.newBlock(0);
    const maybe = try e.newBlock(0);
    const free = try e.newBlock(0);
    const idle = try e.newBlock(0);
    const fire = try e.newBlock(0);
    const out = try e.newBlock(0);

    try e.branch(try e.cmp(.ne, try e.load(qb, state("reading")), try e.c(0)), check, &.{}, maybe, &.{});

    e.b = check;
    {
        // The counter is also zero while the initiator still holds the request, so look at both.
        const held = try e.opi(.bit_and, try e.get(niu_read + 0x40), 1);
        const left = try e.opi(.bit_and, try e.get(outstanding + 4 * record_id), 0xff);
        try e.branch(try e.cmp(.eq, try e.op(.bit_or, held, left), try e.c(0)), finish, &.{}, out, &.{});
    }

    e.b = finish;
    try e.fence();
    try e.save(qb, state("landed"), try e.load(qb, state("fetched")));
    try e.save(qb, state("reading"), try e.c(0));
    try e.jump(out, &.{});

    e.b = maybe;
    try e.branch(try e.cmp(.eq, try e.load(qb, state("landed")), try e.c(0)), free, &.{}, out, &.{});

    e.b = free;
    const next = blk: {
        try e.fence();
        const next = try e.add(try e.load(qb, state("fetched")), 1);
        try e.branch(try reached(e, try e.load(qb, block("doorbell")), next), idle, &.{}, out, &.{});
        break :blk next;
    };

    e.b = idle;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_read + 0x40), 1), try e.c(0)), fire, &.{}, out, &.{});

    e.b = fire;
    {
        const mask = try e.op(.sub, try e.load(qb, config("slots")), try e.c(1));
        const off = try e.op(.add, try e.op(.mul, try e.op(.bit_and, try e.add(next, -1), mask), try e.load(qb, config("slot_stride"))), try e.op(.mul, try e.load(qb, config("tile")), try e.load(qb, config("record_bytes"))));
        const ring_lo = try e.load(qb, config("ring"));
        const lo = try e.op(.add, ring_lo, off);
        const carry = try e.select(try e.cmp(.lt, lo, ring_lo), try e.c(1), try e.c(0));
        try e.storeValue(niu_read + 0x00, lo);
        try e.storeValue(niu_read + 0x04, try e.op(.add, try e.load(qb, config("ring") + 4), carry));
        try e.store(niu_read + 0x0c, q.landing);
        try e.store(niu_read + 0x18, record_id << 10);
        try e.storeValue(niu_read + 0x20, try e.load(qb, config("record_bytes")));
        try start(e, niu_read);
        try e.save(qb, state("fetched"), next);
        try e.save(qb, state("reading"), try e.c(1));
        try e.jump(out, &.{});
    }
    e.b = out;
}

/// The step of the reader of a matrix round: the record and then the own inputs.
fn prefetchMatrix(ctx: *const anyopaque, e: *Emit) Error!void {
    try prefetch(ctx, e);
    try e.part("own_step");
}

/// One step of the reads of own inputs. It does at most one thing and does not wait. A batch of
/// reads grows while it has fewer bytes than `own_batch_bytes`. It ends when the initiator has
/// given the last request away and the counter of the transaction ID is zero. Then all jobs below
/// the next word are ready. A word of zero is a job with the shared input. Each block loads the
/// words that it needs, so that no value stays live over a branch.
fn buildOwn(e: *Emit, p: Plan) Error!void {
    const q = p.q;
    const args = p.s.o.args;
    const check = try e.newBlock(0);
    const more = try e.newBlock(0);
    const ended = try e.newBlock(0);
    const look = try e.newBlock(0);
    const skip = try e.newBlock(0);
    const send = try e.newBlock(0);
    const issue = try e.newBlock(0);
    const settle = try e.newBlock(0);
    const finish = try e.newBlock(0);
    const all = try e.newBlock(0);
    const out = try e.newBlock(0);

    {
        const qb = try e.at(q.block);
        const jobs = try e.load(try e.at(args), service.header("jobs"));
        try e.branch(try e.cmp(.eq, try e.load(qb, state("own_ready")), jobs), out, &.{}, check, &.{});
    }

    e.b = check;
    {
        const qb = try e.at(q.block);
        try e.branch(try e.cmp(.lt, try e.load(qb, state("own_next")), try e.load(qb, state("own_count"))), more, &.{}, ended, &.{});
    }

    e.b = more;
    {
        const qb = try e.at(q.block);
        try e.branch(try e.cmp(.lt, try e.load(qb, state("own_bytes")), try e.c(own_batch_bytes)), look, &.{}, settle, &.{});
    }

    // Every word is read. Without open reads the jobs after the table use the shared input.
    e.b = ended;
    {
        const qb = try e.at(q.block);
        try e.branch(try e.cmp(.ne, try e.load(qb, state("own_open")), try e.c(0)), settle, &.{}, all, &.{});
    }

    e.b = all;
    {
        const qb = try e.at(q.block);
        try e.save(qb, state("own_ready"), try e.load(try e.at(args), service.header("jobs")));
        try e.jump(out, &.{});
    }

    e.b = look;
    {
        const qb = try e.at(q.block);
        const word = try e.load(try e.index(qb, try e.opi(.shl, try e.load(qb, state("own_next")), 2)), block("own"));
        try e.branch(try e.cmp(.lt, word, try e.c(1 << 24)), skip, &.{}, send, &.{});
    }

    e.b = skip;
    {
        const qb = try e.at(q.block);
        const next = try e.load(qb, state("own_next"));
        const open = try e.load(qb, state("own_open"));
        try e.save(qb, state("own_next"), try e.add(next, 1));
        try e.save(qb, state("own_ready"), try e.select(try e.cmp(.eq, open, try e.c(0)), try e.add(next, 1), try e.load(qb, state("own_ready"))));
        try e.jump(out, &.{});
    }

    e.b = send;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_read + 0x40), 1), try e.c(0)), issue, &.{}, out, &.{});

    e.b = issue;
    {
        const qb = try e.at(q.block);
        const next = try e.load(qb, state("own_next"));
        const word = try e.load(try e.index(qb, try e.opi(.shl, next, 2)), block("own"));
        const offset = try e.opi(.bit_and, word, 0xff_ffff);
        const base_lo = try e.load(qb, state("own_base"));
        const lo = try e.op(.add, base_lo, try e.opi(.shl, offset, 11));
        const carry = try e.select(try e.cmp(.lt, lo, base_lo), try e.c(1), try e.c(0));
        const hi = try e.op(.add, try e.op(.add, try e.load(qb, state("own_base") + 4), try e.opi(.shr, offset, 21)), carry);
        const len = try e.opi(.shl, try e.opi(.shr, word, 24), 11);
        const job = try e.index(try e.at(args), try e.op(.add, try e.opi(.shl, next, 4), try e.opi(.shl, next, 2)));
        try e.storeValue(niu_read + 0x00, lo);
        try e.storeValue(niu_read + 0x04, hi);
        try e.storeValue(niu_read + 0x0c, try e.load(job, service.jobs_offset + @offsetOf(matrix.Job, "x")));
        try e.store(niu_read + 0x18, own_id << 10);
        try e.storeValue(niu_read + 0x20, len);
        try start(e, niu_read);
        try e.save(qb, state("own_next"), try e.add(next, 1));
        try e.save(qb, state("own_open"), try e.c(1));
        try e.save(qb, state("own_bytes"), try e.op(.add, try e.load(qb, state("own_bytes")), len));
        try e.jump(out, &.{});
    }

    // The batch is complete when nothing is in the initiator and the counter is zero.
    e.b = settle;
    {
        const held = try e.opi(.bit_and, try e.get(niu_read + 0x40), 1);
        const left = try e.opi(.bit_and, try e.get(outstanding + 4 * own_id), 0xff);
        try e.branch(try e.cmp(.eq, try e.op(.bit_or, held, left), try e.c(0)), finish, &.{}, out, &.{});
    }

    e.b = finish;
    {
        const qb = try e.at(q.block);
        try e.fence();
        const next = try e.load(qb, state("own_next"));
        const whole = try e.cmp(.eq, next, try e.load(qb, state("own_count")));
        try e.save(qb, state("own_ready"), try e.select(whole, try e.load(try e.at(args), service.header("jobs")), next));
        try e.save(qb, state("own_open"), try e.c(0));
        try e.save(qb, state("own_bytes"), try e.c(0));
        try e.jump(out, &.{});
    }

    e.b = out;
    try e.ret(0);
}

/// Sends `len` bytes at `at` to the same address in all tiles of rectangle `index`.
fn cast(e: *Emit, qb: Value, index: usize, at: Value, len: Value) Error!void {
    try waitFree(e, niu_cast);
    try e.storeValue(niu_cast + 0x00, at);
    try e.storeValue(niu_cast + 0x0c, at);
    try e.storeValue(niu_cast + 0x14, try e.load(qb, config("rects") + 4 * @as(i64, @intCast(index))));
    try e.storeValue(niu_cast + 0x20, len);
    try start(e, niu_cast);
}

fn castAll(e: *Emit, qb: Value, at: Value, len: Value) Error!void {
    for (0..3) |i| try cast(e, qb, i, at, len);
}

/// Loops until `count` acknowledgements have come since `base`, then clears the counter of the
/// transaction ID of the multicasts, which does not return to zero by itself.
fn waitAcks(e: *Emit, base: Value, count: Value) Error!void {
    const wait = try e.newBlock(0);
    const done = try e.newBlock(0);
    try e.jump(wait, &.{});
    e.b = wait;
    try e.branch(try e.cmp(.eq, try e.op(.sub, try e.get(service.acks_counter), base), count), done, &.{}, wait, &.{});
    e.b = done;
    try e.store(clear_outstanding, 1 << cast_id);
}

/// Copies `words` words from `src` to `dst`, which are addresses. Leaves `e.b` after the copy.
fn copyWords(e: *Emit, dst: Value, src: Value, words: Value) Error!void {
    const wide = try e.newBlock(3);
    const wide_body = try e.newBlock(0);
    const narrow = try e.newBlock(3);
    const narrow_body = try e.newBlock(0);
    const after = try e.newBlock(0);
    try e.jump(wide, &.{ dst, src, words });

    e.b = wide;
    const again = [_]Value{ e.param(wide, 0), e.param(wide, 1), e.param(wide, 2) };
    try e.branch(try e.cmp(.ge, again[2], try e.c(4)), wide_body, &.{}, narrow, &again);

    e.b = wide_body;
    {
        const sp = try e.ptrOf(again[1]);
        const dp = try e.ptrOf(again[0]);
        var v: [4]Value = undefined;
        for (&v, 0..) |*x, w| x.* = try e.load(sp, 4 * @as(i64, @intCast(w)));
        for (v, 0..) |x, w| try e.save(dp, 4 * @as(i64, @intCast(w)), x);
        try e.jump(wide, &.{ try e.add(again[0], 16), try e.add(again[1], 16), try e.add(again[2], -4) });
    }

    e.b = narrow;
    const rest = [_]Value{ e.param(narrow, 0), e.param(narrow, 1), e.param(narrow, 2) };
    try e.branch(try e.cmp(.ne, rest[2], try e.c(0)), narrow_body, &.{}, after, &.{});

    e.b = narrow_body;
    try e.save(try e.ptrOf(rest[0]), 0, try e.load(try e.ptrOf(rest[1]), 0));
    try e.jump(narrow, &.{ try e.add(rest[0], 4), try e.add(rest[1], 4), try e.add(rest[2], -1) });

    e.b = after;
}

/// The static fields of the second, the third and the fourth request initiator. `qb` points to the
/// block.
pub fn setupInitiators(e: *Emit, qb: Value) Error!void {
    try service.setupWrites(e);
    try e.store(niu_read + 0x08, service.host_tile);
    try e.store(niu_read + 0x10, 0);
    try e.storeValue(niu_read + 0x14, try ownNode(e));
    try e.store(niu_read + 0x1c, 0);
    try e.store(niu_read + 0x24, 0);
    try e.store(niu_cast + 0x04, 0);
    try e.storeValue(niu_cast + 0x08, try ownNode(e));
    try e.store(niu_cast + 0x10, 0);
    {
        // The feeder multicasts with the fourth initiator. The other tiles use it for moves.
        const feeder = try e.cmp(.ne, try e.load(qb, config("feeder")), try e.c(0));
        try e.storeValue(niu_cast + 0x14, try ownNode(e));
        try e.storeValue(niu_cast + 0x18, try e.select(feeder, try e.c(cast_id << 10), try e.c(service.move_id << 10)));
        try e.storeValue(niu_cast + 0x1c, try e.select(feeder, try e.c(cast_ctrl), try e.c(service.write_ctrl)));
    }
    try e.store(niu_cast + 0x24, 0);
    try e.store(niu_cast + 0x2c, 0);
}

fn buildReader(e: *Emit, p: Plan) Error!void {
    const q = p.q;
    e.probe = q.service.probe;
    const args = e.arg();
    const qb = try e.at(q.block);
    try setupInitiators(e, qb);

    const top = try e.newBlock(0);
    const got = try e.newBlock(0);
    const choose = try e.newBlock(0);
    const feed = try e.newBlock(0);
    const input = try e.newBlock(0);
    const copy = try e.newBlock(0);
    var r = try service.newRounds(e);
    r.other = p.s.other;
    try e.jump(top, &.{});

    e.b = top;
    try prefetch(&p, e);
    try e.fence();
    const next = try e.add(try e.load(qb, state("ran")), 1);
    try e.branch(try e.cmp(.eq, try e.load(qb, state("landed")), next), got, &.{}, top, &.{});

    // The record is in the landing buffer. A stop round has no input.
    e.b = got;
    const rec = try e.at(q.landing);
    try e.fence();
    const kind = try e.load(rec, record("kind"));
    try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(Kind.stop))), copy, &.{}, choose, &.{});

    e.b = choose;
    try e.branch(try e.cmp(.ne, try e.load(qb, config("feeder")), try e.c(0)), feed, &.{}, input, &.{});

    // A tile that is not the feeder waits for the number of the input.
    e.b = input;
    {
        try e.fence();
        try e.branch(try reached(e, try e.load(qb, block("input")), next), copy, &.{}, input, &.{});
    }

    e.b = feed;
    {
        const bytes = try e.load(rec, record("input_bytes"));
        const area = try e.op(.add, try e.c(q.input), try e.op(.mul, try e.opi(.bit_and, try e.add(next, -1), 1), try e.load(qb, config("area_bytes"))));
        const base = try e.get(service.acks_counter);
        const receivers = try e.op(.add, try e.op(.add, try e.load(qb, config("receivers")), try e.load(qb, config("receivers") + 4)), try e.load(qb, config("receivers") + 8));
        const packets = try e.opi(.shr, try e.add(bytes, packet_bytes - 1), 14);
        const read = try e.newBlock(0);
        const publish = try e.newBlock(0);
        try e.branch(try e.cmp(.ne, bytes, try e.c(0)), read, &.{}, publish, &.{});

        e.b = read;
        try waitFree(e, niu_read);
        try e.storeValue(niu_read + 0x00, try e.load(rec, record("input")));
        try e.storeValue(niu_read + 0x04, try e.load(rec, record("input") + 4));
        try e.storeValue(niu_read + 0x0c, area);
        try e.store(niu_read + 0x18, input_id << 10);
        try e.storeValue(niu_read + 0x20, bytes);
        try start(e, niu_read);
        try waitFree(e, niu_read);
        try waitCounter(e, input_id);
        try castAll(e, qb, area, bytes);
        try waitAcks(e, base, try e.op(.mul, packets, receivers));
        try e.jump(publish, &.{});

        // The number goes out only after the data is acknowledged by every tile.
        e.b = publish;
        const at = try e.c(q.block + @as(u32, @intCast(block("input"))));
        try e.save(qb, block("input"), next);
        try e.readFrom(try e.ptrOf(at));
        try e.fence();
        try castAll(e, qb, at, try e.c(4));
        try waitAcks(e, base, try e.op(.add, try e.op(.mul, packets, receivers), receivers));
        try e.jump(copy, &.{});
    }

    // The record goes into the header and the tables of the args area. Each step loads again what
    // it needs, so that few values stay live over the loops of the copies.
    e.b = copy;
    {
        const jobs = try e.load(rec, record("jobs"));
        try e.save(args, service.header("kind"), kind);
        try e.save(args, service.header("jobs"), jobs);
        try e.save(args, service.header("go"), next);
        const o = q.service;
        try copyWords(e, try e.c(o.args + service.jobs_offset), try e.c(q.landing + Layout.jobs_at), try e.opi(.mul, jobs, service.job_bytes / 4));
        try copyWords(e, try e.c(o.args + service.counts_offset), try e.add(try countsAt(e, p), Layout.jobs_at), try e.load(try e.at(q.landing), record("jobs")));
        try copyWords(e, try e.c(q.block + @as(u32, @intCast(block("own")))), try e.add(try ownAt(e, p), Layout.jobs_at), try e.load(try e.at(q.landing), record("own_jobs")));
        try copyWords(e, try e.c(o.args + service.entries_offset), try e.add(try entriesAt(e, p), Layout.jobs_at), try e.opi(.shl, try e.load(try e.at(q.landing), record("entries")), 2));
        const rec2 = try e.at(q.landing);
        const qb2 = try e.at(q.block);
        const own_jobs = try e.load(rec2, record("own_jobs"));
        const tile_bytes = try e.load(rec2, record("tile_bytes"));
        const rowform = try e.cmp(.ne, tile_bytes, try e.c(0));
        const none = try e.select(try e.cmp(.eq, own_jobs, try e.c(0)), try e.load(rec2, record("jobs")), try e.c(0));
        try e.save(qb2, state("own_ready"), try e.select(rowform, try e.load(rec2, record("jobs")), none));
        try e.save(qb2, state("own_next"), try e.c(0));
        try e.save(qb2, state("own_count"), try e.select(rowform, try e.c(0), own_jobs));
        try e.save(qb2, state("own_open"), try e.c(0));
        try e.save(qb2, state("own_bytes"), try e.c(0));
        try e.save(qb2, state("own_base"), try e.load(rec2, record("own")));
        try e.save(qb2, state("own_base") + 4, try e.load(rec2, record("own") + 4));
        const spreading = try e.newBlock(0);
        const settled = try e.newBlock(0);
        if (e.probe.no_spread) try e.jump(settled, &.{}) else try e.branch(rowform, spreading, &.{}, settled, &.{});
        e.b = spreading;
        const blocks = try e.newBlock(0);
        const lines = try e.newBlock(0);
        const fetch = try e.newBlock(0);
        const pick = try e.newBlock(0);
        try e.branch(try e.cmp(.ne, try e.load(try e.at(q.landing), record("gather")), try e.c(0)), fetch, &.{}, pick, &.{});
        e.b = fetch;
        try gatherRead(e, p);
        try e.jump(blocks, &.{});
        e.b = pick;
        try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(Kind.matrix))), blocks, &.{}, lines, &.{});
        e.b = blocks;
        try spread(e, p, settled);
        e.b = lines;
        try spreadRows(e, p, settled);
        e.b = settled;
        const qb3 = try e.at(q.block);
        try e.save(qb3, state("landed"), try e.c(0));
        try e.save(qb3, state("ran"), next);
        try e.jump(r.begin, &.{});
    }

    try service.emitRounds(e, r, next, top);
}

/// Reads the blocks of rows of the only job from host memory into its y tiles and waits for them.
/// The word of the own table has the count of tiles. `spread` then moves them to the x tiles.
fn gatherRead(e: *Emit, p: Plan) Error!void {
    const q = p.q;
    const args = e.arg();
    const rec = try e.at(q.landing);
    const tiles = try e.opi(.shr, try e.load(try e.at(q.block), block("own")), 24);
    try waitFree(e, niu_read);
    try e.storeValue(niu_read + 0x00, try e.load(rec, record("own")));
    try e.storeValue(niu_read + 0x04, try e.load(rec, record("own") + 4));
    try e.storeValue(niu_read + 0x0c, try e.load(args, service.jobs_offset + @offsetOf(matrix.Job, "y")));
    try e.store(niu_read + 0x18, own_id << 10);
    try e.storeValue(niu_read + 0x20, try e.op(.mul, try e.load(rec, record("tile_bytes")), tiles));
    try start(e, niu_read);
    try waitFree(e, niu_read);
    try waitCounter(e, own_id);
}

/// Writes the x tiles of the jobs from the rows of the input of the round. The rows are at the
/// start of the input area. For each word of the own table with tiles, tile `t` of `x` of the job
/// gets the pieces of input tile `first + t`. A face of a tile has one piece for the rows of the
/// round that it holds, so a tile is two moves for up to 16 rows and four moves for more. The
/// pieces of one face of all the tiles of a word go one after the other. Rows that the round does
/// not have keep their values. The code jumps to `after` when the last piece is written.
fn spread(e: *Emit, p: Plan, after: ir.function.Block) Error!void {
    const q = p.q;
    const args = e.arg();
    const moves = !e.probe.cpu_input;
    if (moves) try service.setPhase(e, p.s.phase_at, 1);
    const top = try e.newBlock(1);
    const faces = try e.newBlock(2);
    const face = try e.newBlock(0);
    const piece = try e.newBlock(0);
    const flush = try e.newBlock(0);
    try e.jump(top, &.{try e.c(0)});

    e.b = top;
    {
        const w = e.param(top, 0);
        const own_jobs = try e.load(try e.at(q.landing), record("own_jobs"));
        const word = try e.load(try e.index(try e.at(q.block), try e.opi(.shl, w, 2)), block("own"));
        const more = try e.newBlock(0);
        const skip = try e.newBlock(0);
        try e.branch(try e.cmp(.lt, w, own_jobs), more, &.{}, flush, &.{});
        e.b = more;
        const enter = try e.newBlock(0);
        try e.branch(try e.cmp(.lt, word, try e.c(1 << 24)), skip, &.{}, enter, &.{});
        e.b = enter;
        try e.jump(faces, &.{ w, try e.c(0) });
        e.b = skip;
        try e.jump(top, &.{try e.add(w, 1)});
    }

    e.b = faces;
    const w = e.param(faces, 0);
    const f = e.param(faces, 1);
    {
        const next = try e.newBlock(0);
        try e.branch(try e.cmp(.eq, f, try e.c(4)), next, &.{}, face, &.{});
        e.b = next;
        try e.jump(top, &.{try e.add(w, 1)});
    }

    e.b = face;
    {
        const rows = try e.load(try e.at(q.landing), record("rows"));
        const pc = try service.pieceOf(e, f, try e.c(0), try service.split(e, try e.c(0), rows));
        const empty = try e.newBlock(0);
        try e.branch(try e.cmp(.ne, pc.len, try e.c(0)), piece, &.{}, empty, &.{});
        e.b = empty;
        try e.jump(faces, &.{ w, try e.add(f, 1) });
    }

    e.b = piece;
    {
        const rows = try e.load(try e.at(q.landing), record("rows"));
        const pc = try service.pieceOf(e, f, try e.c(0), try service.split(e, try e.c(0), rows));
        const word = try e.load(try e.index(try e.at(q.block), try e.opi(.shl, w, 2)), block("own"));
        const tile_bytes = try e.load(try e.at(q.landing), record("tile_bytes"));
        const area = try e.op(.add, try e.c(q.input), try e.op(.mul, try e.opi(.bit_and, try e.add(try e.load(args, service.header("go")), -1), 1), try e.load(try e.at(q.block), config("area_bytes"))));
        const job = try e.index(args, try e.op(.add, try e.opi(.shl, w, 4), try e.opi(.shl, w, 2)));
        // A tile that gathered its rows has them in the y tiles of its job.
        const gathered = try e.cmp(.ne, try e.load(try e.at(q.landing), record("gather")), try e.c(0));
        const from = try e.select(gathered, try e.load(job, service.jobs_offset + @offsetOf(matrix.Job, "y")), area);
        const src = try e.op(.add, try e.op(.add, from, try e.op(.mul, try e.opi(.bit_and, word, 0xff_ffff), tile_bytes)), pc.block);
        const dst = try e.op(.add, try e.load(job, service.jobs_offset + @offsetOf(matrix.Job, "x")), pc.tile);
        if (!moves) {
            const keep = try e.at(q.block);
            try e.save(keep, state("walk"), w);
            try e.save(keep, state("walk") + 4, f);
        }
        try service.pieces(e, moves, src, dst, pc.len, try e.opi(.shr, word, 24), tile_bytes, try e.c(shared.tile_bytes));
        if (moves) {
            try e.jump(faces, &.{ w, try e.add(f, 1) });
        } else {
            const keep = try e.at(q.block);
            try e.jump(faces, &.{ try e.load(keep, state("walk")), try e.add(try e.load(keep, state("walk") + 4), 1) });
        }
    }

    e.b = flush;
    if (moves) {
        try service.setPhase(e, p.s.phase_at, 2);
        try service.moved(e);
        try service.setPhase(e, p.s.phase_at, 3);
    }
    try e.jump(after, &.{});
}

/// Writes the x tiles of the expert jobs from the rows of the input of the round. The rows are at
/// the start of the input area, `tile_bytes` of the header is the bytes of a row. For each word of
/// the own table with tiles, tile `t` of `x` of the job gets the values of input tile `first + t` of
/// each row. A face row of a tile is 16 values, so a row of a tile is two copies of 8 words. Rows
/// that the round does not have keep their values. The code jumps to `after` when the last tile is
/// written.
fn spreadRows(e: *Emit, p: Plan, after: ir.function.Block) Error!void {
    const q = p.q;
    const args = e.arg();
    const top = try e.newBlock(1);
    const rows = try e.newBlock(2);
    const begin = try e.newBlock(2);
    const tiles = try e.newBlock(4);
    try e.jump(top, &.{try e.c(0)});

    e.b = top;
    {
        const w = e.param(top, 0);
        const own_jobs = try e.load(try e.at(q.landing), record("own_jobs"));
        const word = try e.load(try e.index(try e.at(q.block), try e.opi(.shl, w, 2)), block("own"));
        const more = try e.newBlock(0);
        const skip = try e.newBlock(0);
        try e.branch(try e.cmp(.lt, w, own_jobs), more, &.{}, after, &.{});
        e.b = more;
        const enter = try e.newBlock(0);
        try e.branch(try e.cmp(.lt, word, try e.c(1 << 24)), skip, &.{}, enter, &.{});
        e.b = enter;
        try e.jump(rows, &.{ w, try e.c(0) });
        e.b = skip;
        try e.jump(top, &.{try e.add(w, 1)});
    }

    e.b = rows;
    {
        const w = e.param(rows, 0);
        const r = e.param(rows, 1);
        const n = try e.load(try e.at(q.landing), record("rows"));
        const finished = try e.newBlock(0);
        const go = try e.newBlock(0);
        try e.branch(try e.cmp(.ge, r, n), finished, &.{}, go, &.{});
        e.b = go;
        try e.jump(begin, &.{ w, r });
        e.b = finished;
        try e.jump(top, &.{try e.add(w, 1)});
    }

    // The source and the destination of the first tile of row `r`.
    e.b = begin;
    {
        const w = e.param(begin, 0);
        const r = e.param(begin, 1);
        const word = try e.load(try e.index(try e.at(q.block), try e.opi(.shl, w, 2)), block("own"));
        const first = try e.opi(.bit_and, word, 0xff_ffff);
        const row_bytes = try e.load(try e.at(q.landing), record("tile_bytes"));
        const area = try e.op(.add, try e.c(q.input), try e.op(.mul, try e.opi(.bit_and, try e.add(try e.load(args, service.header("go")), -1), 1), try e.load(try e.at(q.block), config("area_bytes"))));
        const src = try e.op(.add, try e.op(.add, area, try e.op(.mul, r, row_bytes)), try e.opi(.shl, first, 6));
        const job = try e.index(args, try e.op(.add, try e.opi(.shl, w, 4), try e.opi(.shl, w, 2)));
        const x = try e.load(job, service.jobs_offset + @offsetOf(matrix.Job, "x"));
        const face = try e.op(.add, try e.opi(.shl, try e.opi(.shr, r, 4), 10), try e.opi(.shl, try e.opi(.bit_and, r, 15), 5));
        try e.jump(tiles, &.{ src, try e.op(.add, x, face), try e.opi(.shr, word, 24), try e.op(.add, try e.opi(.shl, w, 16), r) });
    }

    e.b = tiles;
    {
        const src = e.param(tiles, 0);
        const dst = e.param(tiles, 1);
        const left = e.param(tiles, 2);
        const wr = e.param(tiles, 3);
        const sp = try e.ptrOf(src);
        const dp = try e.ptrOf(dst);
        for (0..2) |half| {
            var v: [8]Value = undefined;
            for (&v, 0..) |*item, i| item.* = try e.load(sp, @intCast(32 * half + 4 * i));
            for (v, 0..) |item, i| try e.save(dp, @intCast(512 * half + 4 * i), item);
        }
        const again = try e.newBlock(0);
        const row_done = try e.newBlock(0);
        const left_next = try e.add(left, -1);
        try e.branch(try e.cmp(.ne, left_next, try e.c(0)), again, &.{}, row_done, &.{});
        e.b = again;
        try e.jump(tiles, &.{ try e.add(src, 64), try e.add(dst, 2048), left_next, wr });
        e.b = row_done;
        try e.jump(rows, &.{ try e.opi(.shr, wr, 16), try e.add(try e.opi(.bit_and, wr, 0xffff), 1) });
    }
}

/// The places in the landing buffer, from the sizes in the block.
fn countsAt(e: *Emit, p: Plan) Error!Value {
    const room = try e.load(try e.at(p.q.block), config("record_jobs"));
    return e.op(.add, try e.c(p.q.landing), try e.op(.mul, room, try e.c(service.job_bytes)));
}

fn ownAt(e: *Emit, p: Plan) Error!Value {
    const room = try e.load(try e.at(p.q.block), config("record_jobs"));
    return e.op(.add, try countsAt(e, p), try e.opi(.shl, room, 2));
}

fn entriesAt(e: *Emit, p: Plan) Error!Value {
    const room = try e.load(try e.at(p.q.block), config("own_room"));
    return e.op(.add, try ownAt(e, p), try e.opi(.shl, room, 2));
}
