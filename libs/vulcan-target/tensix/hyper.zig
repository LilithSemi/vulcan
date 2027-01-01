//! The five control core programs for the hyper connections of a model with four residual streams,
//! for 32 rows of tokens on one Tensix tile of a Blackhole chip. The programs run a list of
//! operations, see `Op`. `connection` makes the list for one read and one write:
//!
//!   n = x * (1 + w) / sqrt(mean(x^2) + eps)       for each stream
//!   low = silu(down n), gain = 2 sigmoid(inject n)
//!   out = mean over the streams of sigmoid(up low) * n
//!   x = x + gain * y                               for each stream
//!
//! The factor 1/4 before silu and before the sigmoid of the gain is a part of `down` and `inject`,
//! the host puts it there. The residual x stays in FP32 and only the vector unit adds to it.
//!
//! NCRISC reads card memory into L1, BRISC writes L1 to card memory. TRISC0 unpacks, TRISC1 does the
//! math and TRISC2 packs. All cores meet between two operations. A wait of a core for another core
//! or for card memory has a time limit. When it ends, the core stores a code in `errors` and stops.
//! It starts no more requests, so the host can put the tile in reset.
//!
//! The columns of one stream are cut in tiles of 32 columns. Tile column `c` has a tile for each
//! stream, and these four follow each other in all areas: x, n and the up weights.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const dst = @import("dst.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const shared = @import("shared.zig");
const vector = @import("vector.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Error = std.mem.Allocator.Error;

pub const Core = shared.Core;
pub const streams = vector.streams;

pub const wide_tile = 4096;
pub const narrow_tile = 2048;
/// The four FP32 tiles of one tile column. One request of the network moves them.
pub const column_bytes = streams * wide_tile;
/// The most bytes of one request.
pub const max_chunk = 16384;
pub const weight_chunk = shared.chunk_bytes;
pub const weight_ring = shared.ring_chunks;

pub const Kind = enum(u32) {
    /// Only card memory moves.
    move,
    /// x in the read ring. `out` gets one FP32 tile with 1 / sqrt(mean + eps) for each stream.
    root,
    /// x in the read ring, the factors at `in0`, the norm weights at `in1`. `out` gets n.
    norm,
    /// down and inject in the read ring, n at `in0`. `out` gets `4 * blocks` BF16 tiles: `low`
    /// tiles of silu, then the tile of the gains.
    down,
    /// up in the read ring, low at `in0`, n at `in1`. `out` gets one BF16 tile for each column.
    up,
    /// x in the read ring, y at `in0`, the gains at `in1`. The new x goes to the write ring.
    update,
};

/// Chunk `i` of a stream of card memory is in bank `(i + turn) % 8` at `address + (i / 8) * bytes`,
/// see `shared.bankTurn`. In L1 it is at `ring + (i % slots) * bytes`.
pub const Stream = extern struct {
    address: u32 = 0,
    chunks: u32 = 0,
    bytes: u32 = 0,
    ring: u32 = 0,
    slots: u32 = 0,
};

pub const Op = extern struct {
    kind: Kind,
    /// Tile columns, or blocks of four output tiles for `down`.
    count: u32 = 0,
    /// Input tiles of one block of `down` or `up`.
    inner: u32 = 0,
    /// Tiles of silu in the result of `down`.
    low: u32 = 0,
    /// The bits of the FP32 value 1 / columns for `root`.
    scale: u32 = 0,
    in0: u32 = 0,
    in1: u32 = 0,
    out: u32 = 0,
    read: Stream = .{},
    write: Stream = .{},
    _: [2]u32 = @splat(0),
};

pub const cores = 5;
pub const max_ops = 16;

/// The index of a core in the arrays of `Args`.
pub const Who = enum(u32) { ncrisc, trisc0, trisc1, trisc2, brisc };

/// The host writes `count`, `port`, `limit` and the list, and zero in all other words. Each word
/// that changes has one core that writes it.
pub const Args = extern struct {
    /// TRISC0 sets it when the coprocessor is ready for an operation.
    flag: u32 = 0,
    count: u32,
    port: u32 = 0,
    /// The most clock cycles that a wait can take without progress.
    limit: u32,
    /// Chunks of the read stream in L1, and those that TRISC0 no longer needs.
    produced: u32 = 0,
    consumed: u32 = 0,
    /// Chunks of the write stream in L1, and those that are in card memory.
    ready: u32 = 0,
    written: u32 = 0,
    /// The meeting that a core has reached. There are two in each operation.
    meet: [cores]u32 = @splat(0),
    errors: [cores]u32 = @splat(0),
    /// The operation that a core runs.
    at: [cores]u32 = @splat(0),
    _: [1]u32 = @splat(0),
    /// The clock of the tile at the start and at the end of an operation.
    times: [max_ops][cores][2]u32 = @splat(@splat(@splat(0))),
    ops: [max_ops]Op = @splat(.{ .kind = .move }),
};

comptime {
    std.debug.assert(@sizeOf(Op) == 80);
    std.debug.assert(@offsetOf(Args, "times") == 96);
    std.debug.assert(@sizeOf(Args) <= 4096);
}

/// The codes of `Args.errors`.
pub const Code = enum(u32) { ok, meeting, read, write, input, output, start };

pub const Options = struct {
    ncrisc: Core,
    unpack: Core,
    math: Core,
    pack: Core,
    brisc: Core,
    args: u32,
    /// BRISC stores one here at the end of the list.
    done: u32,
    fidelity: shared.Fidelity = .hifi4,
};

pub const Images = struct {
    ncrisc: firmware.Image,
    unpack: firmware.Image,
    math: firmware.Image,
    pack: firmware.Image,
    brisc: firmware.Image,

    pub fn deinit(self: *Images, allocator: std.mem.Allocator) void {
        self.ncrisc.deinit(allocator);
        self.unpack.deinit(allocator);
        self.math.deinit(allocator);
        self.pack.deinit(allocator);
        self.brisc.deinit(allocator);
    }
};

pub fn build(allocator: std.mem.Allocator, o: Options) firmware.Error!Images {
    const Part = shared.Part(Options);
    var ncrisc = try shared.imageParts(allocator, Options, o, &.{
        Part{ .name = "main", .body = readerMain },
        Part{ .name = "stream", .body = readStream },
    }, o.ncrisc, o.args, null);
    errdefer ncrisc.deinit(allocator);
    var unpack = try shared.imageParts(allocator, Options, o, &.{
        Part{ .name = "main", .body = unpackMain },
        Part{ .name = "root", .body = unpackRoot },
        Part{ .name = "norm", .body = unpackNorm },
        Part{ .name = "down", .body = unpackDown },
        Part{ .name = "up", .body = unpackUp },
        Part{ .name = "update", .body = unpackUpdate },
        Part{ .name = "begin", .body = unpackBegin },
    }, o.unpack, o.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.imageParts(allocator, Options, o, &.{
        Part{ .name = "main", .body = mathMain },
        Part{ .name = "root", .body = mathRoot },
        Part{ .name = "norm", .body = mathNorm },
        Part{ .name = "down", .body = mathDown },
        Part{ .name = "up", .body = mathUp },
        Part{ .name = "update", .body = mathUpdate },
        Part{ .name = "begin", .body = mathBegin },
        Part{ .name = "roots", .body = mathRoots },
    }, o.math, o.args, null);
    errdefer math.deinit(allocator);
    var pack = try shared.imageParts(allocator, Options, o, &.{
        Part{ .name = "main", .body = packMain },
        Part{ .name = "root", .body = packRoot },
        Part{ .name = "norm", .body = packNorm },
        Part{ .name = "down", .body = packDown },
        Part{ .name = "up", .body = packUp },
        Part{ .name = "update", .body = packUpdate },
        Part{ .name = "begin", .body = packBegin },
    }, o.pack, o.args, null);
    errdefer pack.deinit(allocator);
    const brisc = try shared.imageParts(allocator, Options, o, &.{
        Part{ .name = "main", .body = writerMain },
        Part{ .name = "stream", .body = writeStream },
    }, o.brisc, o.args, o.done);
    return .{ .ncrisc = ncrisc, .unpack = unpack, .math = math, .pack = pack, .brisc = brisc };
}

// Parts that all cores share.

const wall: u32 = config.debug.base - 0x1000 + 0x11f0;

fn args(comptime name: []const u8) i64 {
    return @offsetOf(Args, name);
}

fn mine(comptime name: []const u8, who: Who) i64 {
    return @offsetOf(Args, name) + 4 * @as(i64, @backingInt(who));
}

fn field(comptime name: []const u8) i64 {
    return @offsetOf(Args, "ops") + @offsetOf(Op, name);
}

/// The pointer that `field` counts from, for the operation that the core runs.
fn opPtr(e: *Emit, who: Who) Error!Value {
    const i = try e.load(e.arg(), mine("at", who));
    return e.index(e.arg(), try e.op(.add, try e.opi(.shl, i, 6), try e.opi(.shl, i, 4)));
}

/// Stores the code of an error and stops the core.
fn fail(e: *Emit, who: Who, code: Code) Error!void {
    try e.save(e.arg(), mine("errors", who), try e.c(@backingInt(code)));
    const stop = try e.newBlock(0);
    try e.jump(stop, &.{});
    e.b = stop;
    try e.fence();
    try e.jump(stop, &.{});
}

/// A loop that ends when its condition holds or its time is over.
const Wait = struct {
    since: Value,
    head: Block,
    next: Block,

    fn begin(e: *Emit) Error!Wait {
        const since = try e.get(wall);
        const head = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.jump(head, &.{});
        e.b = head;
        try e.fence();
        return .{ .since = since, .head = head, .next = next };
    }

    fn until(w: Wait, e: *Emit, ready: Value, who: Who, code: Code) Error!void {
        const again = try e.newBlock(0);
        const late = try e.newBlock(0);
        try e.branch(ready, w.next, &.{}, again, &.{});
        e.b = again;
        try e.branch(try inTime(e, w.since), w.head, &.{}, late, &.{});
        e.b = late;
        try fail(e, who, code);
        e.b = w.next;
    }
};

fn inTime(e: *Emit, since: Value) Error!Value {
    return e.cmp(.lt, try e.op(.sub, try e.get(wall), since), try e.load(e.arg(), args("limit")));
}

/// Waits until the word `name` is above `v`.
pub fn waitAbove(e: *Emit, comptime name: []const u8, v: Value, who: Who, code: Code) Error!void {
    const w = try Wait.begin(e);
    try w.until(e, try e.cmp(.lt, v, try e.load(e.arg(), args(name))), who, code);
}

/// Waits until all cores have reached the meeting `number`.
fn meet(e: *Emit, number: Value, who: Who) Error!void {
    try e.save(e.arg(), mine("meet", who), number);
    for (0..cores) |i| {
        const w = try Wait.begin(e);
        const other = try e.load(e.arg(), args("meet") + 4 * @as(i64, @intCast(i)));
        try w.until(e, try e.cmp(.le, number, other), who, .meeting);
    }
}

fn stamp(e: *Emit, i: Value, end: bool, who: Who) Error!void {
    const at = try e.index(e.arg(), try e.op(.add, try e.opi(.shl, i, 5), try e.opi(.shl, i, 3)));
    const slot: i64 = 8 * @as(i64, @backingInt(who)) + 4 * @as(i64, @intFromBool(end));
    try e.save(at, args("times") + slot, try e.get(wall));
}

const Main = struct { who: Who, counters: []const i64, begin: bool, parts: []const Named };
const Named = struct { kind: Kind, name: []const u8 };

/// The loop over the operations. At the first meeting of an operation no core uses the counters, so
/// each core sets its own ones to zero before the second.
fn runOps(e: *Emit, m: Main) Error!void {
    const head = try e.newBlock(1);
    const body = try e.newBlock(0);
    const end = try e.newBlock(0);
    const last = try e.newBlock(0);
    try e.jump(head, &.{try e.c(0)});

    e.b = head;
    const i = e.param(head, 0);
    try e.branch(try e.cmp(.ne, i, try e.load(e.arg(), args("count"))), body, &.{}, last, &.{});

    e.b = body;
    const number = try e.opi(.shl, i, 1);
    try meet(e, try e.add(number, 1), m.who);
    for (m.counters) |at| try e.save(e.arg(), at, try e.c(0));
    try e.save(e.arg(), mine("at", m.who), i);
    try e.fence();
    try meet(e, try e.add(number, 2), m.who);
    try stamp(e, i, false, m.who);
    if (m.begin) {
        const kind = try e.load(try opPtr(e, m.who), field("kind"));
        const work = try e.newBlock(0);
        try e.branch(try e.cmp(.ne, kind, try e.c(@backingInt(Kind.move))), work, &.{}, end, &.{});
        e.b = work;
        try e.part("begin");
        for (m.parts) |p| {
            const run = try e.newBlock(0);
            const skip = try e.newBlock(0);
            try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(p.kind))), run, &.{}, skip, &.{});
            e.b = run;
            try e.part(p.name);
            try e.drain(config.tensix_sync);
            try e.jump(end, &.{});
            e.b = skip;
        }
    } else try e.part("stream");
    try e.jump(end, &.{});

    e.b = end;
    try stamp(e, i, true, m.who);
    try e.jump(head, &.{try e.add(i, 1)});

    e.b = last;
    try meet(e, try e.add(try e.opi(.shl, i, 1), 1), m.who);
    try e.ret(1);
}

const all_parts = [_]Named{
    .{ .kind = .root, .name = "root" },
    .{ .kind = .norm, .name = "norm" },
    .{ .kind = .down, .name = "down" },
    .{ .kind = .up, .name = "up" },
    .{ .kind = .update, .name = "update" },
};

/// A loop over the values 0 to `count` - 1.
pub const Loop = struct {
    head: Block,
    next: Block,
    i: Value,

    pub fn begin(e: *Emit, count: Value) Error!Loop {
        const head = try e.newBlock(1);
        const body = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.jump(head, &.{try e.c(0)});
        e.b = head;
        const i = e.param(head, 0);
        try e.branch(try e.cmp(.ne, i, count), body, &.{}, next, &.{});
        e.b = body;
        return .{ .head = head, .next = next, .i = i };
    }

    pub fn end(l: Loop, e: *Emit) Error!void {
        try e.jump(l.head, &.{try e.add(l.i, 1)});
        e.b = l.next;
    }
};

// Card memory.

const niu: u32 = 0xffb2_0000;
const Way = enum { read, write };

/// The first request initiator reads with the transaction IDs 0 to 7, the second writes with 8
/// to 11.
fn initiator(way: Way) u32 {
    return if (way == .read) niu else niu + 0x800;
}

fn readerMain(e: *Emit, o: Options) Error!void {
    _ = o;
    const own = try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff);
    try e.store(niu + 0x60, 0xff);
    try e.store(niu + 0x04, 0);
    try e.store(niu + 0x10, 0);
    try e.storeValue(niu + 0x14, own);
    try e.store(niu + 0x1c, 0x10);
    try e.store(niu + 0x24, 0);
    try runOps(e, .{ .who = .ncrisc, .counters = &.{args("produced")}, .begin = false, .parts = &.{} });
}

fn writerMain(e: *Emit, o: Options) Error!void {
    _ = o;
    const own = try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff);
    const w = initiator(.write);
    try e.store(w + 0x04, 0);
    try e.storeValue(w + 0x08, own);
    try e.store(w + 0x10, 0);
    try e.store(w + 0x1c, @import("service.zig").write_ctrl);
    try e.store(w + 0x24, 0);
    try runOps(e, .{ .who = .brisc, .counters = &.{args("written")}, .begin = false, .parts = &.{} });
}

fn readStream(e: *Emit, o: Options) Error!void {
    _ = o;
    try moveStream(e, .read);
}

fn writeStream(e: *Emit, o: Options) Error!void {
    _ = o;
    try moveStream(e, .write);
}

/// Moves the chunks of the read or of the write stream of an operation. A write stream of `move`
/// starts at once, the other ones wait for `ready`.
fn moveStream(e: *Emit, comptime way: Way) Error!void {
    const who: Who = if (way == .read) .ncrisc else .brisc;
    const name = if (way == .read) "read" else "write";
    const window: u32 = if (way == .read) 8 else 4;
    const first_id: u32 = if (way == .read) 0 else 8;
    const unit = initiator(way);
    const p = try opPtr(e, who);
    const chunks = try e.load(p, field(name) + @offsetOf(Stream, "chunks"));

    const setup = try e.newBlock(0);
    const head = try e.newBlock(4);
    const credit = try e.newBlock(0);
    const took = try e.newBlock(0);
    const gate = try e.newBlock(0);
    const space = try e.newBlock(0);
    const drained = try e.newBlock(0);
    const room = try e.newBlock(0);
    const idle = try e.newBlock(0);
    const issue = try e.newBlock(0);
    const late = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, chunks, try e.c(0)), setup, &.{}, finish, &.{});
    e.b = setup;
    try e.storeValue(unit + 0x20, try e.load(p, field(name) + @offsetOf(Stream, "bytes")));
    try e.jump(head, &.{ try e.c(0), try e.c(0), try e.c(0), try e.get(wall) });

    // Chunks issued and ended, the slot of the next one and the time of the last progress.
    const i = e.param(head, 0);
    const d = e.param(head, 1);
    const slot = e.param(head, 2);
    const since = e.param(head, 3);

    e.b = head;
    try e.fence();
    const busy = try e.opi(.bit_and, try e.get(unit + 0x40), 1);
    try e.branch(try e.cmp(.ne, d, i), credit, &.{}, gate, &.{});

    e.b = credit;
    {
        const id = try e.add(try e.opi(.bit_and, d, window - 1), first_id);
        const counter = try e.index(try e.at(niu + 0x240), try e.opi(.shl, id, 2));
        const open = try e.op(.bit_or, busy, try e.opi(.bit_and, try e.load(counter, 0), 0xff));
        try e.branch(try e.cmp(.eq, open, try e.c(0)), took, &.{}, gate, &.{});
    }

    e.b = took;
    {
        const d1 = try e.add(d, 1);
        try e.save(e.arg(), if (way == .read) args("produced") else args("written"), d1);
        try e.jump(head, &.{ i, d1, slot, try e.get(wall) });
    }

    e.b = gate;
    try e.branch(try e.cmp(.ne, i, chunks), space, &.{}, drained, &.{});

    e.b = drained;
    try e.branch(try e.cmp(.eq, d, i), finish, &.{}, idle, &.{});

    e.b = space;
    try e.branch(try e.cmp(.lt, try e.op(.sub, i, d), try e.c(window)), room, &.{}, idle, &.{});

    e.b = room;
    {
        const allowed = if (way == .read)
            try e.op(.add, try e.load(e.arg(), args("consumed")), try e.load(p, field(name) + @offsetOf(Stream, "slots")))
        else
            try e.select(try e.cmp(.eq, try e.load(p, field("kind")), try e.c(@backingInt(Kind.move))), chunks, try e.load(e.arg(), args("ready")));
        const fits = try e.select(try e.cmp(.lt, i, allowed), try e.opi(.bit_xor, busy, 1), try e.c(0));
        try e.branch(try e.cmp(.ne, fits, try e.c(0)), issue, &.{}, idle, &.{});
    }

    e.b = idle;
    try e.branch(try inTime(e, since), head, &.{ i, d, slot, since }, late, &.{});

    e.b = late;
    try fail(e, who, if (way == .read) .read else .write);

    e.b = issue;
    {
        // The values come from the list each time, since the core has few registers.
        const bytes = try e.load(p, field(name) + @offsetOf(Stream, "bytes"));
        const first = try e.load(p, field(name) + @offsetOf(Stream, "address"));
        const off = try e.op(.add, first, try e.op(.mul, try e.opi(.shr, i, 3), bytes));
        const bank = try shared.bankOf(e, i, off);
        const t = try e.opi(.bit_and, bank, 3);
        const first_y = try e.add(try e.load(e.arg(), args("port")), 12);
        const y = try e.op(.add, try e.op(.add, t, try e.opi(.shl, t, 1)), first_y);
        const coord = try e.op(.bit_or, try e.opi(.shl, y, 6), try e.add(try e.opi(.shr, bank, 2), 17));
        const ring = try e.load(p, field(name) + @offsetOf(Stream, "ring"));
        const at = try e.op(.add, ring, try e.op(.mul, slot, bytes));
        const id = try e.add(try e.opi(.bit_and, i, window - 1), first_id);
        try e.storeValue(unit + 0x00, if (way == .read) off else at);
        try e.storeValue(unit + 0x0c, if (way == .read) at else off);
        try e.storeValue(unit + (if (way == .read) @as(u32, 0x08) else 0x14), coord);
        try e.storeValue(unit + 0x18, try e.opi(.shl, id, 10));
        try e.store(unit + 0x40, 1);
        _ = try e.get(unit + 0x40);
        const slots = try e.load(p, field(name) + @offsetOf(Stream, "slots"));
        const slot1 = try e.add(slot, 1);
        const wrapped = try e.select(try e.cmp(.eq, slot1, slots), try e.c(0), slot1);
        try e.jump(head, &.{ try e.add(i, 1), d, wrapped, try e.get(wall) });
    }

    e.b = finish;
    try e.ret(0);
}

// Unpack.

/// The step from a slot of a ring to the next one.
fn nextSlot(e: *Emit, at: Value, bytes: Value, ring: Value, slots: Value) Error!Value {
    const end = try e.op(.add, ring, try e.op(.mul, slots, bytes));
    const after = try e.op(.add, at, bytes);
    return e.select(try e.cmp(.eq, after, end), ring, after);
}

/// The slot of chunk `i` in the ring of the stream `name`.
fn slotOf(e: *Emit, p: Value, comptime name: []const u8, i: Value) Error!Value {
    const slot = try e.op(.rem, i, try e.load(p, field(name) + @offsetOf(Stream, "slots")));
    const bytes = try e.load(p, field(name) + @offsetOf(Stream, "bytes"));
    return e.op(.add, try e.load(p, field(name) + @offsetOf(Stream, "ring")), try e.op(.mul, slot, bytes));
}

fn unpackMain(e: *Emit, o: Options) Error!void {
    _ = o;
    try runOps(e, .{ .who = .trisc0, .counters = &.{ args("consumed"), args("flag") }, .begin = true, .parts = &all_parts });
}

fn unpackBegin(e: *Emit, o: Options) Error!void {
    _ = o;
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, 1, true, .bfp8, .z);
    try e.drain(config.tensix_sync);
    try e.ret(0);
}

/// Unpacks the four x tiles of column `c` from the ring to the first rows of Dst.
fn loadColumn(e: *Emit, p: Value, c: Value) Error!void {
    try waitAbove(e, "produced", c, .trisc0, .input);
    try dst.load(e, try slotOf(e, p, "read", c), streams, 0);
}

/// Ends the unpack of a column. The ring slot is free when the unpacker has read it.
fn endColumn(e: *Emit, c: Value) Error!void {
    try dst.give(e, .loaded, .unpacker);
    try e.drain(config.tensix_sync);
    try e.save(e.arg(), args("consumed"), try e.add(c, 1));
}

fn unpackRoot(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc0);
    try dst.enter(e, .fp32);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .free);
    try loadColumn(e, p, l.i);
    try endColumn(e, l.i);
    try l.end(e);
    try e.ret(0);
}

fn unpackNorm(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc0);
    try dst.enter(e, .fp32);
    try dst.take(e, .free);
    try dst.load(e, try e.load(p, field("in0")), 1, vector.factor_row);
    try dst.give(e, .free, .unpacker);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .free);
    try loadColumn(e, p, l.i);
    try dst.format(e, .bf16);
    const tile = try e.opi(.shl, try e.opi(.shr, l.i, 1), 11);
    try dst.load(e, try e.op(.add, try e.load(p, field("in1")), tile), 1, vector.weight_row);
    try dst.format(e, .fp32);
    try endColumn(e, l.i);
    try l.end(e);
    try e.ret(0);
}

/// The rows of the weights that the unpackers have read when row `r` is on its way, in chunks. A
/// context is free only when its row is out of L1, and there are two.
fn freeRows(e: *Emit, r: Value) Error!void {
    const read = try e.select(try e.cmp(.eq, r, try e.c(0)), r, try e.add(r, -1));
    try e.save(e.arg(), args("consumed"), try e.opi(.shr, try e.op(.mul, read, try e.c(43691)), 17));
}

const Rows = struct { ctx: Value, at: Value, r: Value };

/// One row of four weight tiles from the ring, with the input tile at `x`.
fn weightRow(e: *Emit, s: Rows, x: Value, p: Value) Error!Rows {
    const chunk = try e.opi(.shr, try e.op(.mul, s.r, try e.c(43691)), 17);
    try waitAbove(e, "produced", chunk, .trisc0, .input);
    const ctx = try shared.unpackRow(e, s.ctx, try shared.unit(e, s.at), try shared.unit(e, x), 4, true, .z);
    try freeRows(e, s.r);
    const ring = try e.load(p, field("read") + @offsetOf(Stream, "ring"));
    const end = try e.op(.add, ring, try e.c(shared.ring_bytes));
    const after = try e.op(.add, s.at, try e.c(shared.row_bytes));
    return .{ .ctx = ctx, .at = try e.select(try e.cmp(.eq, after, end), ring, after), .r = try e.add(s.r, 1) };
}

/// The rows of one block. Goes on in a new block with the state after them.
fn weightBlock(e: *Emit, s: Rows, x: Value, p: Value) Error!Rows {
    const row = try e.newBlock(4);
    const next = try e.newBlock(3);
    try e.jump(row, &.{ s.ctx, s.at, s.r, try e.c(0) });
    e.b = row;
    const k = e.param(row, 3);
    const tile = try e.op(.add, x, try e.opi(.shl, k, 11));
    const after = try weightRow(e, .{ .ctx = e.param(row, 0), .at = e.param(row, 1), .r = e.param(row, 2) }, tile, p);
    const k1 = try e.add(k, 1);
    try e.branch(
        try e.cmp(.ne, k1, try e.load(p, field("inner"))),
        row,
        &.{ after.ctx, after.at, after.r, k1 },
        next,
        &.{ after.ctx, after.at, after.r },
    );
    e.b = next;
    return .{ .ctx = e.param(next, 0), .at = e.param(next, 1), .r = e.param(next, 2) };
}

/// The loop over the blocks of a matrix. `after` gets the block and gives the context of the next.
fn weightBlocks(e: *Emit, p: Value, comptime after: ?fn (*Emit, Value, Value) Error!Value) Error!void {
    const head = try e.newBlock(4);
    const body = try e.newBlock(0);
    const finish = try e.newBlock(0);
    try e.jump(head, &.{ try e.c(0), try e.load(p, field("read") + @offsetOf(Stream, "ring")), try e.c(0), try e.c(0) });
    e.b = head;
    const b = e.param(head, 3);
    try e.branch(try e.cmp(.ne, b, try e.load(p, field("count"))), body, &.{}, finish, &.{});
    e.b = body;
    const s = try weightBlock(e, .{ .ctx = e.param(head, 0), .at = e.param(head, 1), .r = e.param(head, 2) }, try e.load(p, field("in0")), p);
    const ctx = if (after) |f| try f(e, p, b) else s.ctx;
    try e.jump(head, &.{ ctx, s.at, s.r, try e.add(b, 1) });
    e.b = finish;
    try e.ret(0);
}

fn unpackDown(e: *Emit, o: Options) Error!void {
    _ = o;
    try weightBlocks(e, try opPtr(e, .trisc0), null);
}

fn unpackUp(e: *Emit, o: Options) Error!void {
    _ = o;
    try weightBlocks(e, try opPtr(e, .trisc0), loadStreams);
}

/// Unpacks the four n tiles of column `c` next to the products.
fn loadStreams(e: *Emit, p: Value, c: Value) Error!Value {
    // The core has written addresses of rows, which the threads must have used.
    try e.drain(config.tensix_sync);
    try dst.take(e, .products);
    try dst.enter(e, .bf16);
    const at = try e.op(.add, try e.load(p, field("in1")), try e.opi(.shl, c, 13));
    try dst.load(e, at, streams, vector.narrow_row);
    try dst.give(e, .loaded, .unpacker);
    try dst.leave(e);
    try e.drain(config.tensix_sync);
    return e.c(0);
}

fn unpackUpdate(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc0);
    try dst.enter(e, .bf16);
    try dst.take(e, .free);
    try dst.load(e, try e.load(p, field("in1")), 1, vector.gain_row);
    try dst.give(e, .free, .unpacker);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .free);
    try dst.format(e, .fp32);
    try loadColumn(e, p, l.i);
    try dst.format(e, .bf16);
    const y = try e.op(.add, try e.load(p, field("in0")), try e.opi(.shl, l.i, 11));
    try dst.load(e, y, 1, vector.output_row);
    try endColumn(e, l.i);
    try l.end(e);
    try e.ret(0);
}

// Math.

fn mathMain(e: *Emit, o: Options) Error!void {
    _ = o;
    try runOps(e, .{ .who = .trisc1, .counters = &.{}, .begin = true, .parts = &all_parts });
}

pub fn waitFlag(e: *Emit, who: Who) Error!void {
    try waitAbove(e, "flag", try e.c(0), who, .start);
    try e.push(.{ .setc16 = .{ .cfg_index = config.thread_cfg_state_id } });
}

fn mathBegin(e: *Emit, o: Options) Error!void {
    try waitFlag(e, .trisc1);
    try shared.mathSetup(e, o.fidelity, true, true);
    try dst.plainRows(e);
    for (vector.setup()) |w| try e.pushWord(try e.c(w));
    try e.ret(0);
}

/// Runs a sequence for all groups of a tile. The rows of the sequence are those of group 0.
pub fn overGroups(e: *Emit, words: vector.Words) Error!void {
    try dst.record(e, words.slice());
    for (0..vector.groups) |g| {
        try dst.offset(e, vector.groupRow(@intCast(g)));
        try dst.replay(e, words.len);
    }
}

fn send(e: *Emit, words: []const u32) Error!void {
    for (words) |w| try e.pushWord(try e.c(w));
}

fn mathRoot(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc1);
    try overGroups(e, vector.clearSums());
    try dst.give(e, .free, .math);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .loaded);
    for (0..streams) |s| try overGroups(e, vector.addSquares(@intCast(s)));
    try dst.give(e, .free, .math);
    try l.end(e);
    // The unpacker has ended when it took the last free turn, and no column is left for it.
    try e.part("roots");
    try e.ret(0);
}

/// The second half of `mathRoot`: from the sums of the columns to the factors.
fn mathRoots(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc1);
    for (0..streams) |s| try overGroups(e, vector.foldSums(@intCast(s)));
    try send(e, &vector.rootSetup());
    const scale = try e.load(p, field("scale"));
    const halves = vector.scaleSetup();
    try e.pushWord(try e.add(try e.opi(.shr, scale, 16), halves[0]));
    try e.pushWord(try e.add(try e.opi(.shr, try e.opi(.shl, scale, 16), 16), halves[1]));
    for (0..streams) |s| try overGroups(e, vector.rootOf(@intCast(s)));
    try dst.give(e, .full, .math);
    try e.ret(0);
}

fn mathNorm(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc1);
    try dst.give(e, .free, .math);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .loaded);
    for (0..streams) |s| {
        // An odd column has its weights in the lower half of the weight tile.
        try dst.offsetValue(e, try e.opi(.shl, try e.opi(.bit_and, l.i, 1), 5));
        try send(e, vector.loadWeights(@intCast(s)).slice());
        try overGroups(e, vector.normalize(@intCast(s)));
    }
    try dst.give(e, .full, .math);
    try l.end(e);
    try e.ret(0);
}

fn products(e: *Emit, p: Value) Error!void {
    const l = try Loop.begin(e, try e.load(p, field("inner")));
    try shared.mathTile(e, try e.c(0), 4);
    try l.end(e);
}

/// The offset of group `g` in a tile, for a group that the core counts.
fn groupRowOf(e: *Emit, g: Value) Error!Value {
    const lower = try e.opi(.shl, try e.opi(.shr, g, 2), 4);
    return e.op(.add, lower, try e.opi(.shl, g, 2));
}

fn placeRowOf(e: *Emit, k: Value) Error!Value {
    const right = try e.opi(.shl, try e.opi(.bit_and, try e.opi(.shr, k, 1), 1), 4);
    return e.op(.add, right, try e.opi(.shl, try e.opi(.bit_and, k, 1), 1));
}

/// The offset of the part `k` of a tile, 0 to 31: the four places of group 0, then of group 1.
fn partRow(e: *Emit, k: Value) Error!Value {
    return e.op(.add, try groupRowOf(e, try e.opi(.shr, k, 2)), try placeRowOf(e, k));
}

const parts_in_tile = vector.groups * vector.places;

fn mathDown(e: *Emit, o: Options) Error!void {
    const p = try opPtr(e, .trisc1);
    try send(e, &vector.sigmoidSetup());
    try dst.give(e, .free, .math);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .free);
    try products(e, p);
    try dst.afterMatrix(e);
    const words = vector.activate();
    try dst.record(e, words.slice());
    const low = try e.load(p, field("low"));
    for (0..4) |t| {
        const tile = try e.add(try e.opi(.shl, l.i, 2), t);
        const work = try e.newBlock(0);
        const next = try e.newBlock(0);
        // The tiles after the gains are padding.
        try e.branch(try e.cmp(.le, tile, low), work, &.{}, next, &.{});
        e.b = work;
        const last = try e.select(try e.cmp(.eq, tile, low), try e.c(vector.gain_word), try e.c(vector.silu_word));
        const parts = try Loop.begin(e, try e.c(parts_in_tile));
        try dst.offsetValue(e, try e.add(try partRow(e, parts.i), vector.wide_rows * t));
        try dst.replay(e, words.len);
        try e.pushWord(last);
        try send(e, &vector.end_words);
        try parts.end(e);
        try e.jump(next, &.{});
        e.b = next;
    }
    try dst.give(e, .full, .math);
    try shared.mvmulReplay(e, o.fidelity != .lofi);
    try l.end(e);
    try e.ret(0);
}

fn mathUp(e: *Emit, o: Options) Error!void {
    const p = try opPtr(e, .trisc1);
    try send(e, &vector.sigmoidSetup());
    try dst.give(e, .free, .math);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .free);
    try products(e, p);
    try dst.give(e, .products, .math);
    try dst.take(e, .loaded);
    try gateTile(e);
    try dst.give(e, .full, .math);
    try shared.mvmulReplay(e, o.fidelity != .lofi);
    try l.end(e);
    try e.ret(0);
}

/// The gates of one tile column and the mean of its streams. Records over the words of the multiply.
pub fn gateTile(e: *Emit) Error!void {
    const words = vector.gate();
    try dst.record(e, words.slice());
    const parts = try Loop.begin(e, try e.c(parts_in_tile));
    const row = try partRow(e, parts.i);
    try e.pushWord(try e.c(vector.start_mean));
    for (0..streams) |s| {
        try dst.offsetValue(e, try e.add(row, vector.wide_rows * s));
        try dst.replay(e, words.len);
    }
    try dst.offsetValue(e, row);
    try send(e, &vector.end_mean);
    try parts.end(e);
}

fn mathUpdate(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc1);
    try dst.give(e, .free, .math);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    try dst.take(e, .loaded);
    for (0..streams) |s| try overGroups(e, vector.update(@intCast(s)));
    try dst.give(e, .full, .math);
    try l.end(e);
    try e.ret(0);
}

// Pack.

fn packMain(e: *Emit, o: Options) Error!void {
    _ = o;
    try runOps(e, .{ .who = .trisc2, .counters = &.{args("ready")}, .begin = true, .parts = &all_parts });
}

fn packBegin(e: *Emit, o: Options) Error!void {
    _ = o;
    try waitFlag(e, .trisc2);
    try shared.packSetup(e, true);
    try e.ret(0);
}

fn packRoot(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc2);
    try dst.packWide(e);
    try dst.take(e, .full);
    try dst.packTile(e, streams, try e.load(p, field("out")));
    // The math thread has given the turn away before, so only the end of the pack is left.
    try dst.landed(e);
    try e.ret(0);
}

/// Packs the first `tiles` tiles of Dst for each value of `count`, in BF16.
fn packNarrow(e: *Emit, tiles: u32, zeros: bool) Error!void {
    const p = try opPtr(e, .trisc2);
    const l = try Loop.begin(e, try e.load(p, field("count")));
    const at = try e.op(.add, try e.load(p, field("out")), try e.op(.mul, l.i, try e.c(tiles * narrow_tile)));
    try dst.take(e, .full);
    for (0..tiles) |t| try dst.packTile(e, @intCast(t), try e.add(at, t * narrow_tile));
    if (zeros) {
        try dst.clear(e);
        try dst.give(e, .free, .matrix);
    } else try dst.give(e, .free, .packer);
    try l.end(e);
    try e.ret(0);
}

fn packNorm(e: *Emit, o: Options) Error!void {
    _ = o;
    try packNarrow(e, streams, false);
}

fn packDown(e: *Emit, o: Options) Error!void {
    _ = o;
    try packNarrow(e, 4, true);
}

fn packUp(e: *Emit, o: Options) Error!void {
    _ = o;
    try packNarrow(e, 1, true);
}

fn packUpdate(e: *Emit, o: Options) Error!void {
    _ = o;
    const p = try opPtr(e, .trisc2);
    try dst.packWide(e);
    const slots = try e.load(p, field("write") + @offsetOf(Stream, "slots"));
    const l = try Loop.begin(e, try e.load(p, field("count")));
    const w = try Wait.begin(e);
    const limit = try e.op(.add, try e.load(e.arg(), args("written")), slots);
    try w.until(e, try e.cmp(.lt, l.i, limit), .trisc2, .output);
    const at = try slotOf(e, p, "write", l.i);
    try dst.take(e, .full);
    for (0..streams) |t| try dst.packTile(e, @intCast(t), try e.add(at, t * wide_tile));
    try dst.give(e, .free, .packer);
    try e.drain(config.tensix_sync);
    try e.save(e.arg(), args("ready"), try e.add(l.i, 1));
    try l.end(e);
    try e.ret(0);
}

// The list of one connection.

/// Where the parts of a connection are in card memory, as the offset in each bank. The streams
/// cannot share memory, except `residual` and `result`.
pub const Card = struct {
    /// Tiles of FP32, column by column.
    residual: u32,
    result: u32,
    /// The norm weights, see `hyper_data.normTiles`.
    norm: u32,
    /// down and inject, then up, see `hyper_data.packMatrix`.
    down: u32,
    up: u32,
    /// The block input that the read makes, and the block output for the write.
    x: u32,
    y: u32,
};

pub const Shape = struct {
    /// The columns of one stream, and the outputs of `down`, each in tiles of 32.
    columns: u32,
    low: u32,

    /// The weight blocks of down with the gains.
    pub fn downBlocks(s: Shape) u32 {
        return (s.low + 1 + 3) / 4;
    }

    pub fn downRows(s: Shape) u32 {
        return s.downBlocks() * streams * s.columns;
    }

    pub fn upRows(s: Shape) u32 {
        return s.columns * s.low;
    }
};

/// The areas of a connection in L1.
pub const Areas = struct {
    ring: u32,
    n: u32,
    low: u32,
    factor: u32,
    norm: u32,
    x: u32,
    y: u32,
    out_ring: u32,
    end: u32,

    pub const out_slots = 4;

    pub fn of(s: Shape, base: u32) error{TooLarge}!Areas {
        var a: Areas = undefined;
        a.ring = std.mem.alignForward(u32, base, 64);
        a.n = std.mem.alignForward(u32, a.ring + @max(shared.ring_bytes, read_slots * column_bytes), 64);
        a.low = a.n + s.columns * streams * narrow_tile;
        a.factor = a.low + 4 * s.downBlocks() * narrow_tile;
        a.norm = a.factor + wide_tile;
        a.x = a.norm + chunksOf((s.columns + 1) / 2 * narrow_tile, max_chunk) * max_chunk;
        a.y = a.x + chunksOf(s.columns * narrow_tile, max_chunk) * max_chunk;
        a.out_ring = a.y + chunksOf(s.columns * narrow_tile, max_chunk) * max_chunk;
        a.end = a.out_ring + out_slots * column_bytes;
        if (a.end > 0x18_0000) return error.TooLarge;
        return a;
    }
};

pub const read_slots = 12;

pub fn chunksOf(bytes: u32, chunk: u32) u32 {
    return (bytes + chunk - 1) / chunk;
}

/// The bytes that `chunks` chunks need in each bank.
pub fn bankBytes(chunks: u32, chunk: u32) u32 {
    return (chunks + 7) / 8 * chunk;
}

pub const steps = 7;
pub const step_names = [steps][]const u8{ "norm weights to L1", "root", "norm", "down", "up", "x out, y in", "update" };

/// The operations of one read and one write, in the order of `step_names`.
pub fn connection(s: Shape, a: Areas, card: Card) [steps]Op {
    const whole = struct {
        fn stream(address: u32, bytes: u32, at: u32) Stream {
            const chunks = chunksOf(bytes, max_chunk);
            return .{ .address = address, .chunks = chunks, .bytes = max_chunk, .ring = at, .slots = chunks };
        }
    }.stream;
    const residual: Stream = .{ .address = card.residual, .chunks = s.columns, .bytes = column_bytes, .ring = a.ring, .slots = read_slots };
    const weights = struct {
        fn stream(address: u32, rows: u32, at: u32) Stream {
            return .{ .address = address, .chunks = chunksOf(rows, shared.chunk_rows), .bytes = weight_chunk, .ring = at, .slots = weight_ring };
        }
    }.stream;
    const scale: f32 = 1.0 / @as(f32, @floatFromInt(32 * s.columns));
    return .{
        .{ .kind = .move, .read = whole(card.norm, (s.columns + 1) / 2 * narrow_tile, a.norm) },
        .{ .kind = .root, .count = s.columns, .scale = @bitCast(scale), .out = a.factor, .read = residual },
        .{ .kind = .norm, .count = s.columns, .in0 = a.factor, .in1 = a.norm, .out = a.n, .read = residual },
        .{ .kind = .down, .count = s.downBlocks(), .inner = streams * s.columns, .low = s.low, .in0 = a.n, .out = a.low, .read = weights(card.down, s.downRows(), a.ring) },
        .{ .kind = .up, .count = s.columns, .inner = s.low, .in0 = a.low, .in1 = a.n, .out = a.x, .read = weights(card.up, s.upRows(), a.ring) },
        .{ .kind = .move, .read = whole(card.y, s.columns * narrow_tile, a.y), .write = whole(card.x, s.columns * narrow_tile, a.x) },
        .{
            .kind = .update,
            .count = s.columns,
            .in0 = a.y,
            .in1 = a.low + s.low * narrow_tile,
            .read = residual,
            .write = .{ .address = card.result, .chunks = s.columns, .bytes = column_bytes, .ring = a.out_ring, .slots = Areas.out_slots },
        },
    };
}
