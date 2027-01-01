//! The four control core programs that stay running on one Tensix tile of a Blackhole chip and do
//! one round of work after another. Each image holds the expert program and the matrix program,
//! see expert.zig and matrix.zig, and picks one by the `kind` of the round.
//!
//! The host writes the job table, the row lists and the other header words, and `go` last. NCRISC
//! sees a `go` that differs from the last one. It waits until the TRISC cores have ended the round
//! before, sets the counters to zero and counts `round` up. The TRISC cores wait for `round`, so
//! no core starts a round with a counter of the round before. A host write of `go` changes nothing
//! else.
//!
//! The y tiles of a job hold BF16 faces. A job returns one range of rows, see `Entry`. NCRISC puts
//! the pieces of the faces that hold the range together in a buffer, tile after tile, and writes
//! the buffer to the host with acknowledgements. When all writes are acknowledged, and the TRISC
//! cores have ended the round, it writes `go` to the flag address of the host. The host program
//! does this for each round:
//!
//! 1. Wait until the flag word has the number of the round before.
//! 2. Write the job table, `counts`, `entries`, `jobs`, `kind`, `port` and `host_flag`.
//! 3. Write `go` last, with a number that differs from the last one. The first number is not zero.
//!
//! A stop round has `kind` stop and no jobs. All four programs end, and TRISC2 sets the done word.
//! The host sets the args area to zero before it starts the cores.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const emit = @import("emit.zig");
const expert = @import("expert.zig");
const matrix = @import("matrix.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Block = ir.function.Block;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;

pub const Core = shared.Core;
pub const Header = shared.Header;
pub const jobs_offset = shared.jobs_offset;
pub const max_jobs = shared.max_jobs;

/// A `hyper` round is only for the images of reading.zig. The others take it as a stop round.
pub const Kind = enum(u32) { expert = 1, matrix = 2, stop = 3, hyper = 4 };

/// The bytes of one job in the table, the size of a matrix job and of an expert job.
pub const job_bytes = @sizeOf(matrix.Job);
/// One word for each job, the count of ranges that the job returns: zero or one.
pub const counts_offset = jobs_offset + max_jobs * job_bytes;
/// The ranges of all jobs in the order of the jobs.
pub const entries_offset = counts_offset + 4 * max_jobs;
pub const max_entries = 1024;
pub const state_offset = entries_offset + max_entries * @sizeOf(Entry);
/// The bytes from the args address that the host sets to zero and the programs use.
pub const args_bytes = state_offset + @sizeOf(Private);

/// The rows that a job returns: the first row of the tiles, 0 to 31, and the 64 bit host address
/// of the first byte, low half first. The host address has the bits that the driver gives, and the
/// bits 58 and 59 are zero. The bytes are, for each tile of the job, the rows of the range in face
/// 0, face 1, face 2 and face 3. A face holds the rows of the range that it has, 32 bytes for
/// each row. Faces 0 and 1 hold the rows below 16 and faces 2 and 3 the others.
pub const Entry = extern struct {
    first: u32,
    address: [2]u32,
    /// The count of rows in bits 0 to 7 and the tiles that one buffer holds in bits 8 to 15, see
    /// `entryShape`.
    shape: u32 = 0,
};

/// The `shape` word of a range of `count` rows, 1 to 32. A buffer holds whole tiles of the range.
pub fn entryShape(count: u32) u32 {
    std.debug.assert(count >= 1 and count <= 32);
    return count | slot_bytes / (64 * count) << 8;
}

/// The words that NCRISC keeps for itself.
pub const Writer = extern struct {
    /// The last `go` that it started.
    go: u32 = 0,
    /// The job and the entry that it writes next, the entries of the job that are left, and the
    /// tiles of the entry that are written.
    job: u32 = 0,
    entry: u32 = 0,
    left: u32 = 0,
    tile: u32 = 0,
    /// Is one when `left` is valid.
    started: u32 = 0,
    /// The writes of data that it sent in this round, and the acknowledgement counter at the start.
    sent: u32 = 0,
    ack_base: u32 = 0,
    /// Is one when the flag write is sent.
    flagged: u32 = 0,
    spare: [7]u32 = @splat(0),
};

/// The words of the programs for themselves. Each has a line of 64 bytes.
pub const Private = extern struct {
    writer: Writer = .{},
    /// The source of the flag write, a copy of `go`.
    flag: [16]u32 = @splat(0),
    /// The last round that each TRISC core started.
    rounds: [3][16]u32 = @splat(@splat(0)),
};

pub const slot_bytes = 2048;
pub const slots = 4;
pub const staging_bytes = slot_bytes * slots;

comptime {
    std.debug.assert(@sizeOf(Entry) == 16);
    std.debug.assert(@sizeOf(Writer) == 64);
    std.debug.assert(@sizeOf(Private) == 5 * 64);
    std.debug.assert(@sizeOf(Header) == jobs_offset);
    std.debug.assert(@sizeOf(expert.Job) == job_bytes);
}

/// The tile of the PCIe controller, with the translated coordinates x = 19 and y = 24.
pub const host_tile: u32 = 19 | 24 << 6;
/// The write requests of this program use this transaction ID. The reads of the weights use 0 to 7.
pub const write_id: u32 = 8;
/// A write request that gets an acknowledgement, on the static virtual channel with class 0 and
/// buddy bit 1.
pub const write_ctrl: u32 = 2 | 1 << 4 | 1 << 7 | 1 << 13;

pub const Options = struct {
    reader: Core,
    unpack: Core,
    math: Core,
    pack: Core,
    args: u32,
    /// TRISC2 stores one here when the stop round ends.
    done: u32,
    /// The ring of chunks, `ring_bytes` long.
    ring: u32,
    /// The hidden tiles of the expert, 2048 bytes for each 32 values of `hidden`.
    hidden_at: u32,
    /// The buffer for rows on their way to the host, `staging_bytes` long.
    staging: u32,
    latent: u32 = 768,
    hidden: u32 = 4096,
    /// The format of the weights and the function between the matrices of the expert program.
    weights: shared.WeightFormat = .bfp8,
    act: expert.Act = .relu_squared,
    sums: @FieldType(expert.Options, "sums") = .fp32,
    expert_fidelity: shared.Fidelity = .full_in0,
    matrix_fidelity: shared.Fidelity = .hifi4,
    /// Extra work for timing runs.
    probe: emit.Probe = .{},
};

pub const BuildError = error{StagingMisaligned} || expert.BuildError;

pub const Images = expert.Images;

/// A piece of code that the reader runs in each pass of its wait loops. `run` emits the code at
/// `e.b` and leaves `e.b` at the block where the loop goes on.
pub const Step = struct {
    ctx: *const anyopaque,
    run: *const fn (ctx: *const anyopaque, e: *Emit) Error!void,
};

pub const Plan = struct {
    o: Options,
    g: expert.Geometry,
    step: ?Step = null,
    /// Move the rows of the results and of the input with the network interface of the tile.
    moves: bool = false,
    /// The address of the phase word, see `setPhase`.
    phase_at: ?u32 = null,
    /// The word that holds the jobs whose x tiles are in L1, see `shared.Hook`.
    ready: ?u32 = null,
    other: ?Other = null,
};

/// A program in the same image that takes the rounds of all other kinds, also the stop round. The
/// part `other_round` gets the address `args`. It returns after a round, and at the stop it ends the
/// core itself. `pad` loads come after the call, so that the code of the
/// service stays at its places.
pub const Other = struct { args: u32, pad: u32 = 0 };

pub fn expertOptions(o: Options) expert.Options {
    return .{
        .fidelity = o.expert_fidelity,
        .sums = o.sums,
        .reader = o.reader,
        .unpack = o.unpack,
        .math = o.math,
        .pack = o.pack,
        .args = o.args,
        .done = o.done,
        .ring = o.ring,
        .hidden_at = o.hidden_at,
        .latent = o.latent,
        .hidden = o.hidden,
        .weights = o.weights,
        .act = o.act,
        .probe = o.probe,
    };
}

fn expertPlan(p: Plan, hook: shared.Hook) expert.Plan {
    return .{ .o = expertOptions(p.o), .g = p.g, .hook = hook };
}

fn matrixPlan(p: Plan, hook: shared.Hook) matrix.Plan {
    const o = p.o;
    return .{ .o = .{
        .fidelity = o.matrix_fidelity,
        .reader = o.reader,
        .unpack = o.unpack,
        .math = o.math,
        .pack = o.pack,
        .args = o.args,
        .done = o.done,
        .ring = o.ring,
        .probe = o.probe,
    }, .hook = hook };
}

pub const Range = struct { lo: u32, hi: u32 };

/// Refuses misaligned areas and areas that overlap. `extra` lists the areas of a program that
/// builds on this one.
pub fn checkAreas(o: Options, g: expert.Geometry, extra: []const Range) BuildError!void {
    if (o.ring % 64 != 0) return error.RingMisaligned;
    if (o.staging % 64 != 0) return error.StagingMisaligned;
    if (o.hidden_at % 16 != 0 or o.args % 16 != 0) return error.AreaMisaligned;
    const own = [_]Range{
        .{ .lo = o.reader.base, .hi = o.reader.limit },
        .{ .lo = o.unpack.base, .hi = o.unpack.limit },
        .{ .lo = o.math.base, .hi = o.math.limit },
        .{ .lo = o.pack.base, .hi = o.pack.limit },
        .{ .lo = o.args, .hi = o.args + args_bytes },
        .{ .lo = o.done, .hi = o.done + 4 },
        .{ .lo = o.ring, .hi = o.ring + shared.ring_bytes },
        .{ .lo = o.hidden_at, .hi = o.hidden_at + g.hidden_tiles * shared.tile_bytes },
        .{ .lo = o.staging, .hi = o.staging + staging_bytes },
    };
    var areas: [16]Range = undefined;
    @memcpy(areas[0..own.len], &own);
    @memcpy(areas[own.len..][0..extra.len], extra);
    const list = areas[0 .. own.len + extra.len];
    for (list, 0..) |a, i| {
        for (list[i + 1 ..]) |b| if (a.lo < b.hi and b.lo < a.hi) return error.AreasOverlap;
    }
}

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    const g = try expert.geometry(expertOptions(o));
    try checkAreas(o, g, &.{});
    const plan: Plan = .{ .o = o, .g = g };
    var reader = try shared.imageParts(allocator, Plan, plan, &reader_parts, o.reader, o.args, null);
    errdefer reader.deinit(allocator);
    var unpack = try shared.imageParts(allocator, Plan, plan, &unpack_parts, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.imageParts(allocator, Plan, plan, &math_parts, o.math, o.args, null);
    errdefer math.deinit(allocator);
    const pack = try shared.imageParts(allocator, Plan, plan, &pack_parts, o.pack, o.args, o.done);
    return .{ .reader = reader, .unpack = unpack, .math = math, .pack = pack };
}

pub const reader_parts = [_]shared.Part(Plan){
    .{ .name = "main", .body = buildReader },
    .{ .name = "expert_round", .body = readerExpert },
    .{ .name = "matrix_round", .body = readerMatrix },
};
pub const unpack_parts = [_]shared.Part(Plan){
    .{ .name = "main", .body = buildUnpack },
    .{ .name = "expert_round", .body = unpackExpert },
    .{ .name = "matrix_round", .body = unpackMatrix },
};
pub const math_parts = [_]shared.Part(Plan){
    .{ .name = "main", .body = buildMath },
    .{ .name = "expert_round", .body = mathExpert },
    .{ .name = "matrix_round", .body = mathMatrix },
};
pub const pack_parts = [_]shared.Part(Plan){
    .{ .name = "main", .body = buildPack },
    .{ .name = "expert_round", .body = packExpert },
    .{ .name = "matrix_round", .body = packMatrix },
};

pub fn header(comptime name: []const u8) i64 {
    return @offsetOf(Header, name);
}

pub fn writer(comptime name: []const u8) i64 {
    return state_offset + @offsetOf(Writer, name);
}

pub const flag_offset = state_offset + @offsetOf(Private, "flag");

fn private(which: usize) i64 {
    return state_offset + @offsetOf(Private, "rounds") + 64 * @as(i64, @intCast(which));
}

pub const niu: u32 = 0xffb2_0000;
/// The second request initiator of the network interface. The reader of the weights uses the first.
pub const niu_results: u32 = niu + 0x800;
/// The fourth request initiator and its transaction ID. A tile that does not multicast uses it for
/// writes of 32 bytes from its own memory to its own memory.
pub const niu_move: u32 = niu + 0x1800;
pub const move_id: u32 = 13;

/// Starts a move of 32 bytes. The core waits only when the initiator still holds the move before.
/// Stores `v` in the phase word, which the host reads when a round does not end. The input is in
/// bits 0 to 3 (1 started, 2 issued, 3 in memory), the results in bits 4 to 7 (1 started, 2 issued,
/// 3 in memory, 4 sent to the host).
pub fn setPhase(e: *Emit, at: ?u32, v: u32) Error!void {
    if (at) |address| try e.store(address, v);
}

pub fn move(e: *Emit, src: Value, dst: Value) Error!void {
    const wait = try e.newBlock(0);
    const go = try e.newBlock(0);
    try e.jump(wait, &.{});
    e.b = wait;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_move + 0x40), 1), try e.c(0)), go, &.{}, wait, &.{});
    e.b = go;
    try e.storeValue(niu_move + 0x00, src);
    try e.storeValue(niu_move + 0x0c, dst);
    try e.store(niu_move + 0x40, 1);
}

/// Sets the bytes of the next moves. The length stays until the next call.
pub fn moveLen(e: *Emit, len: Value) Error!void {
    const wait = try e.newBlock(0);
    const go = try e.newBlock(0);
    try e.jump(wait, &.{});
    e.b = wait;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_move + 0x40), 1), try e.c(0)), go, &.{}, wait, &.{});
    e.b = go;
    try e.storeValue(niu_move + 0x20, len);
}

/// The rows of a range that are in the faces 0 and 1 (`a`) and in the faces 2 and 3 (`b`).
pub const Split = struct { a: Value, b: Value };

pub fn split(e: *Emit, first: Value, count: Value) Error!Split {
    const end = try e.op(.add, first, count);
    const top = try e.select(try e.cmp(.lt, end, try e.c(16)), end, try e.c(16));
    const a = try e.select(try e.cmp(.lt, first, try e.c(16)), try e.op(.sub, top, first), try e.c(0));
    return .{ .a = a, .b = try e.op(.sub, count, a) };
}

/// One of the four pieces of a tile that a range has: face `q` of the rows of `Split`. `len` is its
/// bytes, `tile` its offset in a tile of 2048 bytes, and `block` its offset in the bytes of a tile
/// of the range, which are the pieces of the faces 0 to 3 one after the other.
pub const Piece = struct { len: Value, tile: Value, block: Value };

pub fn pieceOf(e: *Emit, q: Value, first: Value, s: Split) Error!Piece {
    const upper = try e.cmp(.lt, q, try e.c(2));
    const odd = try e.opi(.bit_and, q, 1);
    const len = try e.opi(.shl, try e.select(upper, s.a, s.b), 5);
    const row_at = try e.select(upper, try e.opi(.shl, first, 5), try e.add(try e.opi(.shl, try e.op(.add, first, s.a), 5), 512));
    const up_at = try e.op(.mul, odd, try e.opi(.shl, s.a, 5));
    const down_at = try e.op(.add, try e.opi(.shl, s.a, 6), try e.op(.mul, odd, try e.opi(.shl, s.b, 5)));
    return .{
        .len = len,
        .tile = try e.op(.add, try e.opi(.shl, odd, 9), row_at),
        .block = try e.select(upper, up_at, down_at),
    };
}

/// Copies `count` pieces of `len` bytes, a multiple of 32. Piece `i` goes from `src + i * src_step`
/// to `dst + i * dst_step`. With `moves` the network interface of the tile copies, and the caller
/// waits with `moved`. Else the core copies and reads back each word that it stored, so that the
/// data is in L1 when the network reads it. The code goes on in `e.b` after the copy.
pub fn pieces(e: *Emit, moves: bool, src: Value, dst: Value, len: Value, count: Value, src_step: Value, dst_step: Value) Error!void {
    const loop = try e.newBlock(if (moves) 3 else 4);
    const body = try e.newBlock(0);
    const after = try e.newBlock(0);
    if (moves) try moveLen(e, len);
    // For the core: the words of a piece, and the steps from the end of a piece to the next one.
    var words: Value = undefined;
    var src_gap: Value = undefined;
    var dst_gap: Value = undefined;
    if (moves) {
        try e.jump(loop, &.{ src, dst, count });
    } else {
        words = try e.opi(.shr, len, 2);
        src_gap = try e.op(.sub, src_step, len);
        dst_gap = try e.op(.sub, dst_step, len);
        try e.jump(loop, &.{ src, dst, words, count });
    }

    e.b = loop;
    const s = e.param(loop, 0);
    const d = e.param(loop, 1);
    const left = e.param(loop, if (moves) 2 else 3);
    try e.branch(try e.cmp(.ne, left, try e.c(0)), body, &.{}, after, &.{});

    e.b = body;
    if (moves) {
        try move(e, s, d);
        try e.jump(loop, &.{ try e.op(.add, s, src_step), try e.op(.add, d, dst_step), try e.add(left, -1) });
    } else {
        // One word at a time. At the end of a piece both addresses go to the next piece.
        const j = e.param(loop, 2);
        const dp = try e.ptrOf(d);
        try e.storeAt(dp, try e.load(try e.ptrOf(s), 0));
        try e.readFrom(dp);
        const edge = try e.cmp(.eq, j, try e.c(1));
        const none = try e.c(0);
        const next_s = try e.op(.add, try e.add(s, 4), try e.select(edge, src_gap, none));
        const next_d = try e.op(.add, try e.add(d, 4), try e.select(edge, dst_gap, none));
        const next_j = try e.select(edge, words, try e.add(j, -1));
        try e.jump(loop, &.{ next_s, next_d, next_j, try e.select(edge, try e.add(left, -1), left) });
    }
    e.b = after;
}

/// Loops until all moves are in memory. The counter does not hold a move that the initiator still has.
pub fn moved(e: *Emit) Error!void {
    const wait = try e.newBlock(0);
    const done = try e.newBlock(0);
    _ = try e.get(niu_move + 0x40);
    try e.jump(wait, &.{});
    e.b = wait;
    const open = try e.op(.bit_or, try e.opi(.bit_and, try e.get(niu_move + 0x40), 1), try e.opi(.bit_and, try e.get(niu + 0x240 + 4 * move_id), 0xff));
    try e.branch(try e.cmp(.eq, open, try e.c(0)), done, &.{}, wait, &.{});
    e.b = done;
}

/// The count of write acknowledgements that came back, for all transaction IDs.
pub const acks_counter: u32 = niu + 0x204;

/// The offset of job `j` in the table of expert jobs.
fn expertJob(e: *Emit, j: Value) Error!Value {
    return matrixJob(e, j);
}

/// The offset of job `j` in the table of matrix jobs.
fn matrixJob(e: *Emit, j: Value) Error!Value {
    return e.op(.add, try e.opi(.shl, j, 4), try e.opi(.shl, j, 2));
}

/// The number of acknowledgements since the start of the round.
fn acknowledged(e: *Emit) Error!Value {
    const args = e.arg();
    return e.op(.sub, try e.get(acks_counter), try e.load(args, writer("ack_base")));
}

fn dispatch(e: *Emit, k: Value, expert_at: Block, matrix_at: Block, stop_at: Block) Error!void {
    const not_expert = try e.newBlock(0);
    try e.branch(try e.cmp(.eq, k, try e.c(@backingInt(Kind.expert))), expert_at, &.{}, not_expert, &.{});
    e.b = not_expert;
    try e.branch(try e.cmp(.eq, k, try e.c(@backingInt(Kind.matrix))), matrix_at, &.{}, stop_at, &.{});
}

/// The static fields of the second request initiator, which sends the results to the host.
pub fn setupWrites(e: *Emit) Error!void {
    try e.store(niu_results + 0x04, 0);
    try e.storeValue(niu_results + 0x08, try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff));
    try e.store(niu_results + 0x14, host_tile);
    try e.store(niu_results + 0x18, write_id << 10);
    try e.store(niu_results + 0x1c, write_ctrl);
    try e.store(niu_results + 0x24, 0);
}

/// The blocks that start a round, in the order that `newRounds` makes them.
pub const Rounds = struct {
    begin: Block,
    settle: Block,
    start: Block,
    is_expert: Block,
    is_matrix: Block,
    is_stop: Block,
    other: ?Other = null,
};

pub fn newRounds(e: *Emit) Error!Rounds {
    return .{
        .begin = try e.newBlock(0),
        .settle = try e.newBlock(0),
        .start = try e.newBlock(0),
        .is_expert = try e.newBlock(0),
        .is_matrix = try e.newBlock(0),
        .is_stop = try e.newBlock(0),
    };
}

/// The code of the blocks of `r`. The block `r.begin` gets control when the header holds the
/// round, with `go` its number. The round parts jump to `again` when they end.
pub fn emitRounds(e: *Emit, r: Rounds, go: Value, again: Block) Error!void {
    const args = e.arg();
    e.b = r.begin;
    const round = try e.load(args, header("round"));
    try e.branch(try e.cmp(.ne, round, try e.c(0)), r.settle, &.{}, r.start, &.{});

    // The TRISC cores of the round before must have ended it.
    e.b = r.settle;
    {
        try e.fence();
        const done_math = try e.select(try e.cmp(.ne, try e.load(args, header("ended") + 8), try e.c(0)), try e.c(1), try e.c(0));
        const done_unpack = try e.select(try e.cmp(.ne, try e.load(args, header("ended") + 4), try e.c(0)), done_math, try e.c(0));
        const done_pack = try e.select(try e.cmp(.eq, try e.load(args, header("finished")), round), done_unpack, try e.c(0));
        try e.branch(try e.cmp(.ne, done_pack, try e.c(0)), r.start, &.{}, r.settle, &.{});
    }

    e.b = r.start;
    {
        try e.save(args, header("flag"), try e.c(0));
        try e.save(args, header("produced"), try e.c(0));
        try e.save(args, header("consumed"), try e.c(0));
        try e.save(args, header("hidden_ready"), try e.c(0));
        for (0..3) |n| try e.save(args, header("ended") + 4 * @as(i64, @intCast(n)), try e.c(0));
        try e.save(args, header("landed"), try e.c(0));
        try e.save(args, writer("job"), try e.c(0));
        try e.save(args, writer("entry"), try e.c(0));
        try e.save(args, writer("left"), try e.c(0));
        try e.save(args, writer("tile"), try e.c(0));
        try e.save(args, writer("started"), try e.c(0));
        try e.save(args, writer("sent"), try e.c(0));
        try e.save(args, writer("flagged"), try e.c(0));
        try e.save(args, writer("ack_base"), try e.get(acks_counter));
        try e.save(args, writer("go"), go);
        try e.fence();
        const k = try e.load(args, header("kind"));
        try e.save(args, header("round"), try e.add(round, 1));
        try dispatch(e, k, r.is_expert, r.is_matrix, r.is_stop);
    }

    e.b = r.is_expert;
    try e.part("expert_round");
    try e.jump(again, &.{});

    e.b = r.is_matrix;
    try e.part("matrix_round");
    try e.jump(again, &.{});

    e.b = r.is_stop;
    if (r.other) |o| {
        return otherRound(e, o, again);
    }
    try e.save(args, header("ended") + 0, try e.c(1));
    try e.ret(0);
}

fn otherRound(e: *Emit, o: Other, again: Block) Error!void {
    try e.partAt("other_round", o.args);
    for (0..o.pad) |_| _ = try e.load(e.arg(), 0);
    try e.jump(again, &.{});
    // No jump goes here. The entry of an image must have a return.
    e.b = try e.newBlock(0);
    try e.ret(0);
}

fn buildReader(e: *Emit, p: Plan) Error!void {
    e.probe = p.o.probe;
    const args = e.arg();
    try setupWrites(e);

    const wait = try e.newBlock(0);
    const r = try newRounds(e);
    try e.jump(wait, &.{});

    e.b = wait;
    const go = blk: {
        try e.fence();
        const g = try e.load(args, header("go"));
        try e.branch(try e.cmp(.eq, g, try e.load(args, writer("go"))), wait, &.{}, r.begin, &.{});
        break :blk g;
    };

    try emitRounds(e, r, go, wait);
}

/// One step of the work for the results, in the block `e.b`. Each way out of the step jumps to
/// `again` with `carry`. The step does at most one write to the host. In the tail, `done` is
/// the block that gets control when the round has ended.
fn engine(e: *Emit, p: Plan, kind: Kind, again: Block, carry: []const Value, done: ?Block) Error!void {
    const args = e.arg();
    const writing = try e.newBlock(0);
    const finishing = try e.newBlock(0);
    const out = try shared.hop(e, again, carry);
    if (done) |top| {
        const flag_wait = try e.newBlock(0);
        const live = try e.newBlock(0);
        try e.fence();
        try e.branch(try e.cmp(.ne, try e.load(args, writer("flagged")), try e.c(0)), flag_wait, &.{}, live, &.{});
        e.b = flag_wait;
        try e.branch(try e.cmp(.eq, try acknowledged(e), try e.add(try e.load(args, writer("sent")), 1)), top, &.{}, out, &.{});
        e.b = live;
    }
    try e.fence();
    const rj = try e.load(args, writer("job"));
    try e.branch(try e.cmp(.ne, rj, try e.load(args, header("jobs"))), writing, &.{}, finishing, &.{});

    e.b = finishing;
    if (done != null) try closing(e, p, again) else try e.jump(again, carry);

    e.b = writing;
    const open = try e.newBlock(0);
    try e.branch(try e.cmp(.gt, try e.load(args, header("landed")), rj), open, &.{}, out, &.{});

    e.b = open;
    const fresh = try e.newBlock(0);
    const known = try e.newBlock(0);
    const ready = try e.newBlock(1);
    try e.branch(try e.cmp(.eq, try e.load(args, writer("started")), try e.c(0)), fresh, &.{}, known, &.{});

    e.b = fresh;
    {
        const count = try e.load(try e.index(args, try e.opi(.shl, rj, 2)), counts_offset);
        try e.save(args, writer("left"), count);
        try e.save(args, writer("started"), try e.c(1));
        try e.jump(ready, &.{count});
    }

    e.b = known;
    try e.jump(ready, &.{try e.load(args, writer("left"))});

    e.b = ready;
    const left = e.param(ready, 0);
    const more = try e.newBlock(0);
    const next_job = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, left, try e.c(0)), more, &.{}, next_job, &.{});

    e.b = next_job;
    try e.save(args, writer("job"), try e.add(rj, 1));
    try e.save(args, writer("started"), try e.c(0));
    try e.jump(again, carry);

    // A write goes only when the initiator is free. After a full batch of buffers, all writes of
    // the round must be acknowledged, so that a buffer is free.
    e.b = more;
    const room = try e.newBlock(0);
    const batch = try e.newBlock(0);
    const fill = try e.newBlock(0);
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_results + 0x40), 1), try e.c(0)), room, &.{}, out, &.{});

    e.b = room;
    const sent = try e.load(args, writer("sent"));
    const slot = try e.opi(.bit_and, sent, slots - 1);
    const edge = try e.select(try e.cmp(.eq, slot, try e.c(0)), try e.select(try e.cmp(.ne, sent, try e.c(0)), try e.c(1), try e.c(0)), try e.c(0));
    try e.branch(try e.cmp(.ne, edge, try e.c(0)), batch, &.{}, fill, &.{});

    e.b = batch;
    try e.branch(try e.cmp(.eq, try acknowledged(e), sent), fill, &.{}, out, &.{});

    // An expert job returns the asked rows one by one, a row of up to 32 tiles for each write. The
    // core copies, since one row gives only two pieces of 32 bytes for each tile.
    e.b = fill;
    // An entry with a shape is a range of rows, which the code after this one writes for all kinds.
    const range = try e.newBlock(0);
    if (kind == .expert) {
        const copy = try e.newBlock(4);
        const body = try e.newBlock(0);
        const issue = try e.newBlock(0);
        const single = try e.newBlock(0);
        const first_entry = try e.load(args, writer("entry"));
        const shape = try e.load(try e.index(args, try e.opi(.shl, first_entry, 4)), entries_offset + @offsetOf(Entry, "shape"));
        try e.branch(try e.cmp(.ne, shape, try e.c(0)), range, &.{}, single, &.{});
        e.b = single;
        {
            const sent_now = try e.load(args, writer("sent"));
            const slot_now = try e.opi(.bit_and, sent_now, slots - 1);
            const ent = try e.load(args, writer("entry"));
            const t = try e.load(args, writer("tile"));
            const row = try e.load(try e.index(args, try e.opi(.shl, ent, 4)), entries_offset);
            const size = try sizes(e, p, kind, rj);
            const rem = try e.op(.sub, size.tiles, t);
            const n = try e.select(try e.cmp(.lt, rem, try e.c(slot_bytes / 64)), rem, try e.c(slot_bytes / 64));
            const dst0 = try e.op(.add, try e.c(p.o.staging), try e.opi(.mul, slot_now, slot_bytes));
            const face = try e.op(.add, try e.opi(.mul, try e.opi(.shr, row, 4), 1024), try e.opi(.shl, try e.opi(.bit_and, row, 15), 5));
            const src0 = try e.op(.add, try e.op(.add, size.y, try e.opi(.mul, t, shared.tile_bytes)), face);
            try e.jump(copy, &.{ try e.c(0), src0, dst0, n });
        }

        // Each tile gives two pieces of 32 bytes, the left and the right face of the row.
        e.b = copy;
        try e.branch(try e.cmp(.ne, e.param(copy, 0), e.param(copy, 3)), body, &.{}, issue, &.{});

        e.b = body;
        {
            const sp = try e.ptrOf(e.param(copy, 1));
            const dp = try e.ptrOf(e.param(copy, 2));
            if (!e.probe.skip_copy) {
                for (0..2) |half| {
                    var v: [8]Value = undefined;
                    for (&v, 0..) |*item, i| item.* = try e.load(sp, @intCast(512 * half + 4 * i));
                    for (v, 0..) |item, i| try e.save(dp, @intCast(32 * half + 4 * i), item);
                }
            }
            try e.jump(copy, &.{ try e.add(e.param(copy, 0), 1), try e.add(e.param(copy, 1), shared.tile_bytes), try e.add(e.param(copy, 2), 64), e.param(copy, 3) });
        }

        // The core reads back the last word that it stored, so the data is in L1 when the network reads it.
        e.b = issue;
        {
            const n = e.param(copy, 3);
            const bytes = try e.opi(.shl, n, 6);
            const dst = try e.op(.sub, e.param(copy, 2), bytes);
            try e.readFrom(try e.ptrOf(try e.add(e.param(copy, 2), -4)));
            try e.fence();
            const ent = try e.load(args, writer("entry"));
            const t = try e.load(args, writer("tile"));
            const entry = try e.index(args, try e.opi(.shl, ent, 4));
            const lo = try e.load(entry, entries_offset + @offsetOf(Entry, "address"));
            const lo2 = try e.op(.add, lo, try e.opi(.shl, t, 6));
            const carry_in = try e.select(try e.cmp(.lt, lo2, lo), try e.c(1), try e.c(0));
            try e.storeValue(niu_results + 0x00, dst);
            try e.storeValue(niu_results + 0x0c, lo2);
            try e.storeValue(niu_results + 0x10, try e.op(.add, try e.load(entry, entries_offset + @offsetOf(Entry, "address") + 4), carry_in));
            try e.storeValue(niu_results + 0x20, bytes);
            try e.store(niu_results + 0x40, 1);
            try e.save(args, writer("sent"), try e.add(try e.load(args, writer("sent")), 1));
            const t2 = try e.op(.add, t, n);
            const row_done = try e.cmp(.eq, t2, (try sizes(e, p, kind, rj)).tiles);
            const left_now = try e.load(args, writer("left"));
            try e.save(args, writer("tile"), try e.select(row_done, try e.c(0), t2));
            try e.save(args, writer("entry"), try e.select(row_done, try e.add(ent, 1), ent));
            try e.save(args, writer("left"), try e.select(row_done, try e.add(left_now, -1), left_now));
            try e.jump(again, carry);
        }
    } else try e.jump(range, &.{});
    e.b = range;

    // The buffer takes as many tiles of the range as it holds. For each of the four faces the pieces
    // of the tiles go together into the buffer.
    const faces = try e.newBlock(2);
    const face = try e.newBlock(0);
    const piece = try e.newBlock(0);
    const issue = try e.newBlock(0);
    {
        const ent = try e.load(args, writer("entry"));
        const t = try e.load(args, writer("tile"));
        const shape = try e.load(try e.index(args, try e.opi(.shl, ent, 4)), entries_offset + @offsetOf(Entry, "shape"));
        const per = try e.opi(.bit_and, try e.opi(.shr, shape, 8), 0xff);
        const rem = try e.op(.sub, (try sizes(e, p, kind, try e.load(args, writer("job")))).tiles, t);
        const n = try e.select(try e.cmp(.lt, rem, per), rem, per);
        if (p.moves) try setPhase(e, p.phase_at, 0x10);
        try e.jump(faces, &.{ try e.c(0), n });
    }

    e.b = faces;
    const q = e.param(faces, 0);
    const n = e.param(faces, 1);
    try e.branch(try e.cmp(.eq, q, try e.c(4)), issue, &.{}, face, &.{});

    e.b = face;
    {
        const ent = try e.load(args, writer("entry"));
        const entry = try e.index(args, try e.opi(.shl, ent, 4));
        const first = try e.load(entry, entries_offset + @offsetOf(Entry, "first"));
        const count = try e.opi(.bit_and, try e.load(entry, entries_offset + @offsetOf(Entry, "shape")), 0xff);
        const pc = try pieceOf(e, q, first, try split(e, first, count));
        const empty = try e.newBlock(0);
        try e.branch(try e.cmp(.ne, pc.len, try e.c(0)), piece, &.{}, empty, &.{});
        e.b = empty;
        try e.jump(faces, &.{ try e.add(q, 1), n });
        e.b = piece;
        const t = try e.load(args, writer("tile"));
        const slot_now = try e.opi(.bit_and, try e.load(args, writer("sent")), slots - 1);
        const src = try e.op(.add, try e.op(.add, (try sizes(e, p, kind, try e.load(args, writer("job")))).y, try e.opi(.mul, t, shared.tile_bytes)), pc.tile);
        const dst = try e.op(.add, try e.op(.add, try e.c(p.o.staging), try e.opi(.mul, slot_now, slot_bytes)), pc.block);
        if (!e.probe.skip_copy) {
            try pieces(e, p.moves, src, dst, pc.len, n, try e.c(shared.tile_bytes), try e.opi(.shl, count, 6));
        }
        try e.jump(faces, &.{ try e.add(q, 1), n });
    }

    // The core reads back the last word that it stored, so the data is in L1 when the network reads it.
    e.b = issue;
    {
        const ent = try e.load(args, writer("entry"));
        const t = try e.load(args, writer("tile"));
        const entry = try e.index(args, try e.opi(.shl, ent, 4));
        const first = try e.load(entry, entries_offset + @offsetOf(Entry, "first"));
        const count = try e.opi(.bit_and, try e.load(entry, entries_offset + @offsetOf(Entry, "shape")), 0xff);
        const step = try e.opi(.shl, count, 6);
        const bytes = try e.op(.mul, n, step);
        const dst = try e.op(.add, try e.c(p.o.staging), try e.opi(.mul, try e.opi(.bit_and, try e.load(args, writer("sent")), slots - 1), slot_bytes));
        if (p.moves) {
            try setPhase(e, p.phase_at, 0x20);
            try moved(e);
            try setPhase(e, p.phase_at, 0x30);
            if (!e.probe.skip_copy) {
                const s = try split(e, first, count);
                const per_tile = try e.op(.add, try e.select(try e.cmp(.ne, s.a, try e.c(0)), try e.c(2), try e.c(0)), try e.select(try e.cmp(.ne, s.b, try e.c(0)), try e.c(2), try e.c(0)));
                try e.save(args, writer("ack_base"), try e.op(.add, try e.load(args, writer("ack_base")), try e.op(.mul, n, per_tile)));
            }
        }
        try e.fence();
        const lo = try e.load(entry, entries_offset + @offsetOf(Entry, "address"));
        const lo2 = try e.op(.add, lo, try e.op(.mul, t, step));
        const carry_in = try e.select(try e.cmp(.lt, lo2, lo), try e.c(1), try e.c(0));
        try e.storeValue(niu_results + 0x00, dst);
        try e.storeValue(niu_results + 0x0c, lo2);
        try e.storeValue(niu_results + 0x10, try e.op(.add, try e.load(entry, entries_offset + @offsetOf(Entry, "address") + 4), carry_in));
        try e.storeValue(niu_results + 0x20, bytes);
        try e.store(niu_results + 0x40, 1);
        if (p.moves) try setPhase(e, p.phase_at, 0x40);
        try e.save(args, writer("sent"), try e.add(try e.load(args, writer("sent")), 1));
        const t2 = try e.op(.add, t, n);
        const row_done = try e.cmp(.eq, t2, (try sizes(e, p, kind, try e.load(args, writer("job")))).tiles);
        const left_now = try e.load(args, writer("left"));
        try e.save(args, writer("tile"), try e.select(row_done, try e.c(0), t2));
        try e.save(args, writer("entry"), try e.select(row_done, try e.add(ent, 1), ent));
        try e.save(args, writer("left"), try e.select(row_done, try e.add(left_now, -1), left_now));
        try e.jump(again, carry);
    }
}

const Size = struct { tiles: Value, y: Value };

/// The number of tiles in a row of job `j` and the address of its y tiles.
fn sizes(e: *Emit, p: Plan, kind: Kind, j: Value) Error!Size {
    const args = e.arg();
    switch (kind) {
        .expert => return .{
            .tiles = try e.c(p.g.k1),
            .y = try e.load(try e.index(args, try expertJob(e, j)), jobs_offset + @offsetOf(expert.Job, "y")),
        },
        else => {
            const jp = try e.index(args, try matrixJob(e, j));
            return .{
                .tiles = try e.opi(.shl, try e.load(jp, jobs_offset + @offsetOf(matrix.Job, "blocks")), 2),
                .y = try e.load(jp, jobs_offset + @offsetOf(matrix.Job, "y")),
            };
        },
    }
}

/// The step of the plan, when it has one, at the place where the reader waits.
fn waitStep(e: *Emit, p: Plan) Error!void {
    if (p.step) |s| try s.run(s.ctx, e);
}

/// The part of the reader for a round of expert jobs. It returns when the flag is acknowledged.
pub fn readerExpert(e: *Emit, p: Plan) Error!void {
    const tail = try e.newBlock(0);
    const idle = try e.newBlock(6);
    const leave = try e.newBlock(0);
    const head = try expert.emitReader(e, expertPlan(p, .{ .exit = tail, .idle = idle }));
    e.b = idle;
    const back = try park(e, idle, head, 6);
    try waitStep(e, p);
    try engine(e, p, .expert, back, &.{}, null);
    e.b = tail;
    try waitStep(e, p);
    try engine(e, p, .expert, tail, &.{}, leave);
    e.b = leave;
    try e.ret(0);
}

/// The same for a round of matrix jobs.
pub fn readerMatrix(e: *Emit, p: Plan) Error!void {
    const tail = try e.newBlock(0);
    const idle = try e.newBlock(7);
    const leave = try e.newBlock(0);
    const head = try matrix.emitReader(e, matrixPlan(p, .{ .exit = tail, .idle = idle }));
    e.b = idle;
    const back = try park(e, idle, head, 7);
    try waitStep(e, p);
    try engine(e, p, .matrix, back, &.{}, null);
    e.b = tail;
    try waitStep(e, p);
    try engine(e, p, .matrix, tail, &.{}, leave);
    e.b = leave;
    try e.ret(0);
}

/// The end of the round, in the block `e.b`: the flag write when everything is acknowledged and
/// the TRISC cores have ended.
fn closing(e: *Emit, p: Plan, again: Block) Error!void {
    const args = e.arg();
    const room = try e.newBlock(0);
    const quiet = try e.newBlock(0);
    const ended = try e.newBlock(0);
    try e.jump(room, &.{});

    e.b = room;
    try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.get(niu_results + 0x40), 1), try e.c(0)), quiet, &.{}, again, &.{});

    e.b = quiet;
    try e.branch(try e.cmp(.eq, try acknowledged(e), try e.load(args, writer("sent"))), ended, &.{}, again, &.{});

    e.b = ended;
    const send = try e.newBlock(0);
    {
        const done_math = try e.select(try e.cmp(.ne, try e.load(args, header("ended") + 8), try e.c(0)), try e.c(1), try e.c(0));
        const done_unpack = try e.select(try e.cmp(.ne, try e.load(args, header("ended") + 4), try e.c(0)), done_math, try e.c(0));
        const done_pack = try e.select(try e.cmp(.eq, try e.load(args, header("finished")), try e.load(args, header("round"))), done_unpack, try e.c(0));
        try e.branch(try e.cmp(.ne, done_pack, try e.c(0)), send, &.{}, again, &.{});
    }

    e.b = send;
    const source = try e.index(args, try e.c(flag_offset));
    try e.save(args, flag_offset, try e.load(args, header("go")));
    try e.readFrom(source);
    try e.fence();
    try e.storeValue(niu_results + 0x00, try e.c(p.o.args + flag_offset));
    try e.storeValue(niu_results + 0x0c, try e.load(args, header("host_flag")));
    try e.storeValue(niu_results + 0x10, try e.load(args, header("host_flag") + 4));
    try e.store(niu_results + 0x20, 4);
    try e.store(niu_results + 0x40, 1);
    try e.save(args, writer("flagged"), try e.c(1));
    try e.jump(again, &.{});
}

const Which = enum { unpack, math, pack };

fn buildUnpack(e: *Emit, p: Plan) Error!void {
    try buildTrisc(e, p, .unpack);
}

fn buildMath(e: *Emit, p: Plan) Error!void {
    try buildTrisc(e, p, .math);
}

fn buildPack(e: *Emit, p: Plan) Error!void {
    try buildTrisc(e, p, .pack);
}

/// A TRISC core waits for `round` to change, runs the program of the kind of the round and
/// waits again.
fn buildTrisc(e: *Emit, p: Plan, which: Which) Error!void {
    const args = e.arg();
    const wait = try e.newBlock(0);
    const begin = try e.newBlock(0);
    const is_expert = try e.newBlock(0);
    const is_matrix = try e.newBlock(0);
    const is_stop = try e.newBlock(0);
    const leave = if (which == .pack) try e.newBlock(0) else wait;
    try e.jump(wait, &.{});

    e.b = wait;
    const r = blk: {
        try e.fence();
        const r = try e.load(args, header("round"));
        try e.branch(try e.cmp(.eq, r, try e.load(args, private(@backingInt(which)))), wait, &.{}, begin, &.{});
        break :blk r;
    };

    e.b = begin;
    try e.save(args, private(@backingInt(which)), r);
    try e.fence();
    try dispatch(e, try e.load(args, header("kind")), is_expert, is_matrix, is_stop);

    e.b = is_expert;
    try e.part("expert_round");
    try e.jump(leave, &.{});

    e.b = is_matrix;
    try e.part("matrix_round");
    try e.jump(leave, &.{});

    e.b = is_stop;
    if (p.other) |o| {
        try otherRound(e, o, leave);
    } else switch (which) {
        .unpack => {
            try e.save(args, header("ended") + 4, try e.c(1));
            try e.ret(0);
        },
        .math => {
            try e.save(args, header("ended") + 8, try e.c(1));
            try e.ret(0);
        },
        .pack => {
            for (0..3) |n| try e.pollSet(try e.f.appendArithImm(e.b, e.ptr, .add, args, header("ended") + 4 * @as(i64, @intCast(n))));
            try e.ret(1);
        },
    }

    if (which == .pack) {
        e.b = leave;
        try e.save(args, header("finished"), try e.load(args, header("round")));
        try e.jump(wait, &.{});
    }
}

fn unpackExpert(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try expert.buildUnpack(e, expertPlan(p, .{ .exit = leave, .landed = true }));
    e.b = leave;
    try e.ret(0);
}

fn mathExpert(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try expert.buildMath(e, expertPlan(p, .{ .exit = leave, .landed = true }));
    e.b = leave;
    try e.ret(0);
}

fn packExpert(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try expert.buildPack(e, expertPlan(p, .{ .exit = leave, .landed = true }));
    e.b = leave;
    try e.ret(0);
}

fn unpackMatrix(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try matrix.buildUnpack(e, matrixPlan(p, .{ .exit = leave, .landed = true, .ready = p.ready }));
    e.b = leave;
    try e.ret(0);
}

fn mathMatrix(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try matrix.buildMath(e, matrixPlan(p, .{ .exit = leave, .landed = true }));
    e.b = leave;
    try e.ret(0);
}

fn packMatrix(e: *Emit, p: Plan) Error!void {
    const leave = try e.newBlock(0);
    try matrix.buildPack(e, matrixPlan(p, .{ .exit = leave, .landed = true }));
    e.b = leave;
    try e.ret(0);
}

/// The state of the reader leaves the registers while the results are sent. The block that
/// this gives back loads the state again and goes on in `head`. `e.b` is `idle` after the call.
fn park(e: *Emit, idle: Block, head: Block, n: usize) Error!Block {
    const args = e.arg();
    const back = try e.newBlock(0);
    e.b = idle;
    for (0..n) |i| try e.save(args, writer("spare") + 4 * @as(i64, @intCast(i)), e.param(idle, i));
    e.b = back;
    var values: [7]Value = undefined;
    for (0..n) |i| values[i] = try e.load(args, writer("spare") + 4 * @as(i64, @intCast(i)));
    try e.jump(head, values[0..n]);
    e.b = idle;
    return back;
}
