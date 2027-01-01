//! The five control core programs for the hyper connections of 64 rows on all tiles of one card,
//! see hyper.zig for the math. The programs run a list of connections without the host.
//!
//! A column tile owns 32 columns of all four streams and keeps its part of the residual in L1. The
//! helper tiles add. One root tile collects the results of all adds and sends them to all tiles
//! with a multicast. Two sums cross the tiles in each connection: the squares of the streams, and
//! the partial products of `down` and `inject`. Each sum is cut in slices, and a slice has one owner
//! that adds it.
//!
//! NCRISC reads card memory as soon as a buffer is free. BRISC sends to other tiles, waits for what
//! they send, and writes to card memory. The three TRISC cores do the steps of `Step` in order.
//! `Args.work` says which of the parts a tile does, and grid_plan.zig makes the arguments.
//!
//! A tile counts the writes that its network interface has finished. That is safe because no packet
//! can come before the ones that the tile waits for first: partial products leave only after the go
//! word, and the root sends that when all tiles have the first multicast.
//!
//! Every wait of a core for another core, a tile or card memory has a time limit. When it ends, the
//! core stores a code in `Args.errors` and starts no more requests. BRISC also ends the program with
//! the code.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const dst = @import("dst.zig");
const emit = @import("emit.zig");
const encode = @import("encode.zig");
const hyper = @import("hyper.zig");
const queue = @import("queue.zig");
const service = @import("service.zig");
const shared = @import("shared.zig");
const vector = @import("vector.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Error = std.mem.Allocator.Error;
const Loop = hyper.Loop;

pub const streams = hyper.streams;
/// The blocks of 32 rows on a card.
pub const row_blocks = 2;
pub const wide_tile = hyper.wide_tile;
pub const narrow_tile = hyper.narrow_tile;

pub const max_list = 16;
pub const max_records = 128;
pub const max_columns_low = 10;

/// The memory of a tile. Every tile has the same map, and each part has its bytes here.
pub const at = struct {
    pub const args: u32 = 0x29000;
    pub const done: u32 = 0x2a000;
    /// The requests to card memory: `max_list` rows of `Row`, then the row of the residual.
    pub const requests: u32 = 0x2c000;
    /// The writes of the two exchanges.
    pub const sends = [2]u32{ 0x2d600, 0x2d800 };
    pub const records: u32 = 0x2e000;
    pub const hashes: u32 = 0x32000;
    /// Words that the network writes: start and end of a round, the go word of a connection, and in
    /// the root a line for each tile that is ready.
    pub const start: u32 = 0x33000;
    pub const go: u32 = 0x33040;
    pub const over: u32 = 0x33080;
    /// The source of the ready word.
    pub const own: u32 = 0x330c0;
    pub const ready: u32 = 0x34000;
    pub const words_end: u32 = 0x36000;
    /// The factors and the low values with the gains of all row blocks, the same in all tiles.
    pub const factors: u32 = 0x36000;
    pub const low: u32 = 0x38000;
    pub const squares: u32 = 0x44000;
    pub const results = [2]u32{ 0x46000, 0x47000 };
    pub const residual: u32 = 0x48000;
    pub const n: u32 = 0x50000;
    pub const partial: u32 = 0x54000;
    pub const x: u32 = 0x60000;
    pub const y: u32 = 0x61000;
    pub const norm: u32 = 0x62000;
    pub const down: u32 = 0x64000;
    pub const up: u32 = 0x71000;
    /// The slices of other tiles, one place for each sender.
    pub const received = [2]u32{ 0x80000, 0x88000 };
    pub const end: u32 = 0x9c000;

    pub const factor_bytes = row_blocks * wide_tile;
    pub const low_bytes = row_blocks * (max_columns_low + 1) * narrow_tile;
    pub const residual_bytes = row_blocks * hyper.column_bytes;
};

comptime {
    std.debug.assert(at.requests + (max_list + 1) * @sizeOf(Row) <= at.sends[0]);
    std.debug.assert(at.sends[0] + 32 * @sizeOf(Request) <= at.sends[1]);
    std.debug.assert(at.sends[1] + 128 * @sizeOf(Request) <= at.records);
    std.debug.assert(at.records + max_records * @sizeOf(Record) <= at.hashes);
    std.debug.assert(at.ready + 119 * 64 <= at.words_end);
    std.debug.assert(at.low + at.low_bytes <= at.squares and at.squares + at.factor_bytes <= at.results[0]);
    std.debug.assert(at.residual + at.residual_bytes <= at.n);
    std.debug.assert(at.partial + at.low_bytes <= at.x and at.x + row_blocks * narrow_tile <= at.y);
    std.debug.assert(at.down + 12 * shared.row_bytes <= at.up and at.up + 10 * shared.row_bytes <= at.received[0]);
}

/// A read of card memory, or a write to card memory or to a tile. `len` has the bytes in its lower
/// half, and for a write the control word of the request in its upper half.
pub const Request = extern struct { coord: u32 = 0, src: u32 = 0, dst: u32 = 0, len: u32 = 0 };

/// The streams that NCRISC reads, in this order for each connection.
pub const Stream = enum(u32) { norm, down, up, y };
pub const stream_count = 4;
/// The most requests of one stream.
pub const max_parts = 4;

pub const Row = extern struct {
    reads: [stream_count][max_parts]Request = @splat(@splat(.{})),
    write: Request = .{},
    _: [3]Request = @splat(.{}),
};

/// The row after the last connection: how the residual comes and goes.
pub const Slab = extern struct {
    reads: [max_parts]Request = @splat(.{}),
    writes: [max_parts]Request = @splat(.{}),
};

/// The steps of the TRISC cores. `factor` and `low` are the adds of an owner.
pub const Step = enum(u32) { squares, factor, norm, down, low, up, update };
pub const step_count = 7;

/// The bits of `Args.work`.
pub const Work = struct {
    pub const squares = 1 << 0;
    pub const send_squares = 1 << 1;
    pub const factor = 1 << 2;
    /// The tile waits for the factors of the root.
    pub const get_factors = 1 << 3;
    pub const norm = 1 << 4;
    pub const down = 1 << 5;
    pub const send_partial = 1 << 6;
    pub const low = 1 << 7;
    /// The slice of `low` has gains.
    pub const gain = 1 << 8;
    pub const get_low = 1 << 9;
    pub const up = 1 << 10;
    pub const write_x = 1 << 11;
    pub const update = 1 << 12;
    pub const store = 1 << 13;
    pub const root = 1 << 14;
    pub const root_factors = 1 << 15;
    pub const root_low = 1 << 16;
    /// The parts of a round, see reading.zig: the residual comes from the host, and all work of a read.
    pub const load = 1 << 17;
    pub const read = 1 << 18;
    /// The round runs the lists of the delta net, see mixer.zig.
    pub const delta = 1 << 19;
    /// With `update`: y is the sum of parts, see `reading.Order.stride`.
    pub const parts = 1 << 20;
};

pub const cores = hyper.cores;
pub const Who = hyper.Who;

/// The host writes the first part and zero in all other words. Each word that changes has one core
/// that writes it.
pub const Args = extern struct {
    /// TRISC0 sets it when the coprocessor is ready.
    flag: u32 = 0,
    /// The most clock cycles that a wait can take.
    limit: u32 = 0,
    rounds: u32 = 0,
    /// The connections of a round.
    list: u32 = 0,
    work: u32 = 0,
    /// The words of the network have the tag plus a number above zero.
    tag: u32 = 0,
    index: u32 = 0,
    root: u32 = 0,
    /// Tiles of `down` for a block of rows with the gains, and the blocks of four.
    tiles: u32 = 0,
    blocks: u32 = 0,
    low: u32 = 0,
    /// The bits of the FP32 value 1 / columns.
    scale: u32 = 0,
    /// The two exchanges: writes, slices that come, strips of a slice, slices that fit in Dst, the
    /// place of the result in the root, and the bytes of the result with the control word.
    sends: [2]u32 = @splat(0),
    slices: [2]u32 = @splat(0),
    strips: [2]u32 = @splat(0),
    fill: [2]u32 = @splat(0),
    result_at: [2]u32 = @splat(0),
    result_len: [2]u32 = @splat(0),
    /// Packets that arrive before each wait of a connection, and those after the last wait.
    arrive: [3]u32 = @splat(0),
    tail: u32 = 0,
    /// Requests of each stream, and those of the residual.
    parts: [stream_count]u32 = @splat(0),
    slab_parts: u32 = 0,
    /// The fields of the root.
    leaves: u32 = 0,
    quiet: u32 = 0,
    rects: [3]u32 = @splat(0),
    start_rects: u32 = 0,
    cast_rects: u32 = 0,
    start_tiles: u32 = 0,
    cast_tiles: u32 = 0,
    factor_bytes: u32 = 0,
    low_bytes: u32 = 0,
    /// For programs that do one connection in each round: all bits that `work` can have in a round,
    /// and the number of the round.
    whole_work: u32 = 0,
    turn: u32 = 0,

    // BRISC writes these. A count is one more than the index of the last connection.
    begun: u32 = 0,
    have: [3]u32 = @splat(0),
    base: u32 = 0,
    expected: u32 = 0,
    acks: u32 = 0,
    seen: u32 = 0,
    want: u32 = 0,
    round: u32 = 0,
    // NCRISC.
    here_residual: u32 = 0,
    here: [stream_count]u32 = @splat(0),
    // TRISC0.
    used: [stream_count]u32 = @splat(0),
    // TRISC2.
    packed_: [step_count]u32 = @splat(0),
    // The connection of each core, its phase, its code, and one at its end.
    now: [cores]u32 = @splat(0),
    phase: [cores]u32 = @splat(0),
    errors: [cores]u32 = @splat(0),
    ended: [cores]u32 = @splat(0),
};

/// Clock values of one connection on the clock of the tile. A part that the tile does not do has
/// zero.
pub const Record = extern struct {
    /// The start word of the round, or the end of the connection before.
    start: u32 = 0,
    /// The writes of the squares have left, the factors or the slices are here, the result has left.
    sent1: u32 = 0,
    got1: u32 = 0,
    told1: u32 = 0,
    sent2: u32 = 0,
    got2: u32 = 0,
    told2: u32 = 0,
    got3: u32 = 0,
    /// x is on its way to card memory, and the end of the connection.
    out: u32 = 0,
    end: u32 = 0,
    /// Each stream of card memory is in L1.
    here: [stream_count]u32 = @splat(0),
    /// TRISC0 has the input of a step, and TRISC2 has the result in L1.
    begins: [step_count]u32 = @splat(0),
    ends: [step_count]u32 = @splat(0),
    /// Only in a round, see reading.zig: NCRISC has the record of the round.
    begin: u32 = 0,
    _: [3]u32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(Request) == 16 and @sizeOf(Row) == 320 and @sizeOf(Slab) <= @sizeOf(Row));
    std.debug.assert(@sizeOf(Record) == 128);
    std.debug.assert(@sizeOf(Args) <= 2048);
}

/// The codes of `Args.errors` and of the done word. One means a good end.
pub const Code = enum(u32) { none, ok, start_flag, initiator, card_read, card_write, start_word, go_word, arrivals, acks, cast_acks, ready_words, over_word, input, pack, cores, node, host_read, host_write, turn, _ };

/// What a core does, for the report after an error.
pub const Phase = enum(u32) { none, setup, ready, start, squares, sums, factor, norm, down, partial, low, up, write_x, update, store, over, hash, end, card, idle, restore, _ };

pub const Options = struct {
    ncrisc: shared.Core,
    unpack: shared.Core,
    math: shared.Core,
    pack: shared.Core,
    brisc: shared.Core,
};

pub const Images = hyper.Images;

/// The places of a program in tile memory. The default is `at`.
pub const Map = struct {
    args: u32 = at.args,
    done: u32 = at.done,
    requests: u32 = at.requests,
    records: u32 = at.records,
    hashes: u32 = at.hashes,
    start: u32 = at.start,
    go: u32 = at.go,
    over: u32 = at.over,
    own: u32 = at.own,
    ready: u32 = at.ready,
    words_end: u32 = at.words_end,
    factors: u32 = at.factors,
    low: u32 = at.low,
    squares: u32 = at.squares,
    residual: u32 = at.residual,
    n: u32 = at.n,
    partial: u32 = at.partial,
    x: u32 = at.x,
    y: u32 = at.y,
    norm: u32 = at.norm,
    down: u32 = at.down,
    up: u32 = at.up,
    end: u32 = at.end,
    sends: [2]u32 = at.sends,
    results: [2]u32 = at.results,
    received: [2]u32 = at.received,
    /// The gains of all row blocks come first in `low`, then the low values. Without it the gains of
    /// a block follow its low values.
    gains_first: bool = false,
    /// The program does one connection in each round of the service, see reading.zig.
    in_rounds: bool = false,
};

pub const hash_factor: u32 = 31;
/// The clock of a tile.
pub const wall: u32 = config.debug.base - 0x1000 + 0x11f0;

const plain = Program(.{});
pub const build = plain.build;
pub const strip_bytes = plain.strip_bytes;
pub const strip_room = plain.strip_room;

/// The programs for the places `m`.
pub fn Program(comptime m: Map) type {
    return struct {
        const Part = shared.Part(void);
        /// The parts of the steps of the unpack program, with the names of `Step`.
        pub const unpack_steps = [_]Part{
            Part{ .name = "squares", .body = unpackSquares },
            Part{ .name = "factor", .body = unpackFactor },
            Part{ .name = "norm", .body = unpackNorm },
            Part{ .name = "down", .body = unpackDown },
            Part{ .name = "low", .body = unpackLow },
            Part{ .name = "up", .body = unpackUp },
            Part{ .name = "update", .body = unpackUpdate },
        };
        /// The parts of the steps of the math program, with the names of `Step`.
        pub const math_steps = [_]Part{
            Part{ .name = "squares", .body = mathSquares },
            Part{ .name = "factor", .body = mathFactor },
            Part{ .name = "norm", .body = mathNorm },
            Part{ .name = "down", .body = mathDown },
            Part{ .name = "low", .body = mathLow },
            Part{ .name = "up", .body = mathUp },
            Part{ .name = "update", .body = mathUpdate },
        };
        /// The parts of the steps of the pack program, with the names of `Step`.
        pub const pack_steps = [_]Part{
            Part{ .name = "squares", .body = packSquares },
            Part{ .name = "factor", .body = packFactor },
            Part{ .name = "norm", .body = packNorm },
            Part{ .name = "down", .body = packDown },
            Part{ .name = "low", .body = packLow },
            Part{ .name = "up", .body = packUp },
            Part{ .name = "update", .body = packUpdate },
        };

        pub fn build(allocator: std.mem.Allocator, o: Options) firmware.Error!Images {
            var ncrisc = try shared.imageParts(allocator, void, {}, &.{
                Part{ .name = "main", .body = readerMain },
                Part{ .name = "stream", .body = readStream },
                Part{ .name = "slab", .body = readSlab },
            }, o.ncrisc, m.args, null);
            errdefer ncrisc.deinit(allocator);
            var unpack = try shared.imageParts(allocator, void, {}, &(.{
                Part{ .name = "main", .body = unpackMain },
            } ++ unpack_steps), o.unpack, m.args, null);
            errdefer unpack.deinit(allocator);
            var math = try shared.imageParts(allocator, void, {}, &(.{
                Part{ .name = "main", .body = mathMain },
                Part{ .name = "begin", .body = mathBegin },
            } ++ math_steps), o.math, m.args, null);
            errdefer math.deinit(allocator);
            var pack = try shared.imageParts(allocator, void, {}, &(.{
                Part{ .name = "main", .body = packMain },
                Part{ .name = "begin", .body = packBegin },
            } ++ pack_steps), o.pack, m.args, null);
            errdefer pack.deinit(allocator);
            const brisc = try shared.imageParts(allocator, void, {}, &.{
                Part{ .name = "main", .body = writerMain },
                Part{ .name = "setup", .body = writerSetup },
                Part{ .name = "begin", .body = leafBegin },
                Part{ .name = "sums", .body = leafSums },
                Part{ .name = "partial", .body = leafPartial },
                Part{ .name = "rest", .body = leafRest },
                Part{ .name = "finish", .body = leafFinish },
                Part{ .name = "root_begin", .body = rootBegin },
                Part{ .name = "root_factors", .body = rootFactors },
                Part{ .name = "root_low", .body = rootLow },
                Part{ .name = "root_finish", .body = rootFinish },
                Part{ .name = "end", .body = writerEnd },
            }, o.brisc, m.args, m.done);
            return .{ .ncrisc = ncrisc, .unpack = unpack, .math = math, .pack = pack, .brisc = brisc };
        }

        // Parts that all cores share.

        pub fn args(comptime name: []const u8) i64 {
            return @offsetOf(Args, name);
        }

        pub fn get(e: *Emit, comptime name: []const u8) Error!Value {
            return e.load(e.arg(), args(name));
        }

        pub fn item(e: *Emit, comptime name: []const u8, i: u32) Error!Value {
            return e.load(e.arg(), args(name) + 4 * @as(i64, i));
        }

        pub fn set(e: *Emit, comptime name: []const u8, v: Value) Error!void {
            try e.save(e.arg(), args(name), v);
        }

        pub fn setItem(e: *Emit, comptime name: []const u8, i: u32, v: Value) Error!void {
            try e.save(e.arg(), args(name) + 4 * @as(i64, i), v);
        }

        /// The connection that the core works on, counted over all rounds.
        pub fn now(e: *Emit, who: Who) Error!Value {
            return item(e, "now", @backingInt(who));
        }

        pub fn setPhase(e: *Emit, who: Who, p: Phase) Error!void {
            try setItem(e, "phase", @backingInt(who), try e.c(@backingInt(p)));
        }

        /// Stores the code of an error and stops the core. For BRISC the host sees it at once.
        pub fn fail(e: *Emit, who: Who, code: Code) Error!void {
            const v = try e.c(@backingInt(code));
            try setItem(e, "errors", @backingInt(who), v);
            if (who == .brisc) try e.storeValue(m.done, v);
            const stop = try e.newBlock(0);
            try e.jump(stop, &.{});
            e.b = stop;
            try e.fence();
            try e.jump(stop, &.{});
        }

        /// A loop that ends when its condition holds or its time is over.
        pub const Wait = struct {
            since: Value,
            head: Block,

            pub fn begin(e: *Emit) Error!Wait {
                const since = try e.get(wall);
                const head = try e.newBlock(0);
                try e.jump(head, &.{});
                e.b = head;
                try e.fence();
                return .{ .since = since, .head = head };
            }

            pub fn until(w: Wait, e: *Emit, good: Value, seen: Value, want: Value, who: Who, code: Code) Error!void {
                const next = try e.newBlock(0);
                const again = try e.newBlock(0);
                const late = try e.newBlock(0);
                try e.branch(good, next, &.{}, again, &.{});
                e.b = again;
                const spent = try e.op(.sub, try e.get(wall), w.since);
                try e.branch(try e.cmp(.lt, spent, try get(e, "limit")), w.head, &.{}, late, &.{});
                e.b = late;
                if (who == .brisc) {
                    try set(e, "seen", seen);
                    try set(e, "want", want);
                }
                try fail(e, who, code);
                e.b = next;
            }
        };

        /// Waits until a count of `Args` is above `v`.
        pub fn waitAbove(e: *Emit, comptime name: []const u8, i: u32, v: Value, who: Who, code: Code) Error!void {
            const w = try Wait.begin(e);
            const seen = try item(e, name, i);
            try w.until(e, try e.cmp(.lt, v, seen), seen, v, who, code);
        }

        pub const If = struct {
            no: Block,

            /// Goes on in a block that runs only when a bit of `Args.work` is set.
            pub fn begin(e: *Emit, bit: u32) Error!If {
                return when(e, try e.cmp(.ne, try e.op(.bit_and, try get(e, "work"), try e.c(bit)), try e.c(0)));
            }

            pub fn when(e: *Emit, cond: Value) Error!If {
                const yes = try e.newBlock(0);
                const no = try e.newBlock(0);
                try e.branch(cond, yes, &.{}, no, &.{});
                e.b = yes;
                return .{ .no = no };
            }

            pub fn end(i: If, e: *Emit) Error!void {
                try e.jump(i.no, &.{});
                e.b = i.no;
            }
        };

        pub fn stamp(e: *Emit, who: Who, comptime name: []const u8, i: u32) Error!void {
            const record = try e.index(try e.at(m.records), try e.opi(.shl, try now(e, who), 7));
            try e.save(record, @offsetOf(Record, name) + 4 * @as(i64, i), try e.get(wall));
        }

        /// The loop of a TRISC core over all connections. Calls the part of each step that the tile does.
        fn runSteps(e: *Emit, who: Who) Error!void {
            const l = try Loop.begin(e, try e.op(.mul, try get(e, "rounds"), try get(e, "list")));
            try setItem(e, "now", @backingInt(who), l.i);
            const parts = [step_count]struct { u32, Phase }{
                .{ Work.squares, .squares }, .{ Work.factor, .factor }, .{ Work.norm, .norm },     .{ Work.down, .down },
                .{ Work.low, .low },         .{ Work.up, .up },         .{ Work.update, .update },
            };
            for (parts, std.enums.values(Step)) |p, step| {
                const i = try If.begin(e, p[0]);
                try setPhase(e, who, p[1]);
                try e.part(@tagName(step));
                try i.end(e);
            }
            try l.end(e);
            try setPhase(e, who, .end);
            try setItem(e, "ended", @backingInt(who), try e.c(1));
            try e.ret(1);
        }

        // NCRISC: card memory to L1. The transaction ID of a request is the number of its stream.

        const niu: u32 = 0xffb2_0000;
        /// The first request initiator reads, the second writes to one tile, the fourth sends multicasts.
        const one: u32 = niu + 0x800;
        const many: u32 = niu + 0x1800;
        const node: u32 = niu + 0x148;
        const outstanding: u32 = niu + 0x240;
        const clear_outstanding: u32 = niu + 0x60;
        const acks_counter: u32 = niu + 0x204;
        /// Writes with an acknowledgement that are complete in the memory of this tile.
        const arrivals_counter: u32 = niu + 0x200 + 4 * 49;

        const send_id = service.write_id;
        const card_id = send_id + 1;
        const residual_id = stream_count;

        fn readerMain(e: *Emit, _: void) Error!void {
            try e.fence();
            const own = try e.opi(.bit_and, try e.get(node), 0xfff);
            try e.store(clear_outstanding, 0x1f);
            try e.store(niu + 0x04, 0);
            try e.store(niu + 0x10, 0);
            try e.storeValue(niu + 0x14, own);
            try e.store(niu + 0x1c, 0x10);
            try e.store(niu + 0x24, 0);
            try setPhase(e, .ncrisc, .card);
            const rounds = try Loop.begin(e, try get(e, "rounds"));
            try waitAbove(e, "begun", 0, rounds.i, .ncrisc, .start_word);
            try e.part("slab");
            const list = try Loop.begin(e, try get(e, "list"));
            try setItem(e, "now", @backingInt(Who.ncrisc), try e.op(.add, try e.op(.mul, rounds.i, try get(e, "list")), list.i));
            try e.part("stream");
            try list.end(e);
            try rounds.end(e);
            try setPhase(e, .ncrisc, .end);
            try setItem(e, "ended", @backingInt(Who.ncrisc), try e.c(1));
            try e.ret(1);
        }

        pub fn waitFree(e: *Emit, initiator: u32, who: Who) Error!void {
            const w = try Wait.begin(e);
            const busy = try e.opi(.bit_and, try e.get(initiator + 0x40), 1);
            const zero = try e.c(0);
            try w.until(e, try e.cmp(.eq, busy, zero), busy, zero, who, .initiator);
        }

        /// Waits until no request with the ID is open. The first load puts the last request in the counter.
        pub fn waitClosed(e: *Emit, initiator: u32, id: u32, who: Who, code: Code) Error!void {
            try waitFree(e, initiator, who);
            const w = try Wait.begin(e);
            const open = try e.opi(.bit_and, try e.get(outstanding + 4 * id), 0xff);
            const zero = try e.c(0);
            try w.until(e, try e.cmp(.eq, open, zero), open, zero, who, code);
        }

        /// Starts the `count` reads of a list.
        pub fn readAll(e: *Emit, list: Value, count: Value, id: u32) Error!void {
            const l = try Loop.begin(e, count);
            const q = try e.index(list, try e.opi(.shl, l.i, 4));
            try waitFree(e, niu, .ncrisc);
            try e.storeValue(niu + 0x00, try e.load(q, @offsetOf(Request, "src")));
            try e.storeValue(niu + 0x0c, try e.load(q, @offsetOf(Request, "dst")));
            try e.storeValue(niu + 0x08, try e.load(q, @offsetOf(Request, "coord")));
            try e.storeValue(niu + 0x20, try e.load(q, @offsetOf(Request, "len")));
            try e.store(niu + 0x18, id << 10);
            try e.store(niu + 0x40, 1);
            try l.end(e);
        }

        fn readSlab(e: *Emit, _: void) Error!void {
            const slab = try e.at(m.requests + max_list * @sizeOf(Row) + @offsetOf(Slab, "reads"));
            try readAll(e, slab, try get(e, "slab_parts"), residual_id);
            try waitClosed(e, niu, residual_id, .ncrisc, .card_read);
            // It is good for all connections of the round.
            const list = try get(e, "list");
            try set(e, "here_residual", try e.op(.mul, try get(e, "begun"), list));
            try e.fence();
            try e.ret(0);
        }

        /// The address of the row of the connection that the core works on.
        fn rowOf(e: *Emit, who: Who) Error!Value {
            const c = try e.op(.rem, try now(e, who), try get(e, "list"));
            return e.index(try e.at(m.requests), try e.op(.add, try e.opi(.shl, c, 8), try e.opi(.shl, c, 6)));
        }

        fn readStream(e: *Emit, _: void) Error!void {
            for (0..stream_count) |i| {
                const k: u32 = @intCast(i);
                const some = try If.when(e, try e.cmp(.ne, try item(e, "parts", k), try e.c(0)));
                // The buffer is free when the connection before has used it.
                const w = try Wait.begin(e);
                const n = try now(e, .ncrisc);
                const used = try item(e, "used", k);
                try w.until(e, try e.cmp(.le, n, used), used, n, .ncrisc, .input);
                const row = try rowOf(e, .ncrisc);
                const list = try e.index(row, try e.c(k * max_parts * @sizeOf(Request)));
                try readAll(e, list, try item(e, "parts", k), k);
                try waitClosed(e, niu, k, .ncrisc, .card_read);
                try setItem(e, "here", k, try e.add(try now(e, .ncrisc), 1));
                try stamp(e, .ncrisc, "here", k);
                try e.fence();
                try some.end(e);
            }
            try e.ret(0);
        }

        // BRISC: the exchange between the tiles, and L1 to card memory.

        fn writerMain(e: *Emit, _: void) Error!void {
            try e.fence();
            try setPhase(e, .brisc, .setup);
            try e.part("setup");
            const root = try e.newBlock(0);
            const leaf = try e.newBlock(0);
            const last = try e.newBlock(0);
            const is_root = try e.op(.bit_and, try get(e, "work"), try e.c(Work.root));
            try e.branch(try e.cmp(.ne, is_root, try e.c(0)), root, &.{}, leaf, &.{});
            const names = [2][3][]const u8{ .{ "root_begin", "root_factors", "root_low" }, .{ "begin", "sums", "partial" } };
            const ends = [2][]const u8{ "root_finish", "finish" };
            for ([_]Block{ root, leaf }, names, ends, 0..) |b, name, end, k| {
                e.b = b;
                const rounds = try Loop.begin(e, try get(e, "rounds"));
                try set(e, "round", rounds.i);
                const first = try e.op(.mul, rounds.i, try get(e, "list"));
                try setItem(e, "now", @backingInt(Who.brisc), first);
                try e.part(name[0]);
                const list = try Loop.begin(e, try get(e, "list"));
                const n = try e.op(.add, try e.op(.mul, try get(e, "round"), try get(e, "list")), list.i);
                try setItem(e, "now", @backingInt(Who.brisc), n);
                // The first connection has its start from the start word.
                const later = try If.when(e, try e.cmp(.ne, list.i, try e.c(0)));
                try stamp(e, .brisc, "start", 0);
                try later.end(e);
                try e.part(name[1]);
                try e.part(name[2]);
                if (k == 1) try e.part("rest");
                try list.end(e);
                try e.part(end);
                try rounds.end(e);
                try e.jump(last, &.{});
            }
            e.b = last;
            try setPhase(e, .brisc, .end);
            try e.part("end");
            try e.ret(@backingInt(Code.ok));
        }

        pub fn writerSetup(e: *Emit, _: void) Error!void {
            const own = try e.opi(.bit_and, try e.get(node), 0xfff);
            try e.store(clear_outstanding, 1 << send_id | 1 << card_id);
            for ([_]u32{ one, many }) |w| {
                try e.store(w + 0x04, 0);
                try e.storeValue(w + 0x08, own);
                try e.store(w + 0x10, 0);
                try e.store(w + 0x24, 0);
            }
            try e.store(many + 0x18, queue.cast_id << 10);
            try e.store(many + 0x1c, queue.cast_ctrl);
            try e.store(many + 0x2c, 0);
            try set(e, "acks", try e.get(acks_counter));
            try e.ret(0);
        }

        /// One write. `len` has the control word in its upper half.
        pub fn send(e: *Emit, id: u32, src: Value, coord: Value, to: Value, len: Value) Error!void {
            try waitFree(e, one, .brisc);
            try e.storeValue(one + 0x00, src);
            try e.storeValue(one + 0x0c, to);
            try e.storeValue(one + 0x14, coord);
            try e.store(one + 0x18, id << 10);
            try e.storeValue(one + 0x1c, try e.opi(.shr, len, 16));
            try e.storeValue(one + 0x20, try e.opi(.shr, try e.opi(.shl, len, 16), 16));
            try e.store(one + 0x40, 1);
        }

        fn sendRequest(e: *Emit, id: u32, q: Value) Error!void {
            try send(e, id, try e.load(q, @offsetOf(Request, "src")), try e.load(q, @offsetOf(Request, "coord")), try e.load(q, @offsetOf(Request, "dst")), try e.load(q, @offsetOf(Request, "len")));
        }

        /// The loop over a list of writes to tiles. It looks at the clock only when the initiator is busy.
        fn sendAll(e: *Emit, list: u32, count: Value) Error!void {
            try waitFree(e, one, .brisc);
            try e.store(one + 0x18, send_id << 10);
            const first = try e.c(list);
            const end = try e.op(.add, first, try e.opi(.shl, count, 4));
            const w = try e.at(one);
            const head = try e.newBlock(1);
            const body = try e.newBlock(0);
            const slow = try e.newBlock(0);
            const go = try e.newBlock(0);
            const next = try e.newBlock(0);
            try e.jump(head, &.{first});

            e.b = head;
            const from = e.param(head, 0);
            try e.branch(try e.cmp(.ne, from, end), body, &.{}, next, &.{});

            e.b = body;
            const q = try e.ptrOf(from);
            var v: [4]Value = undefined;
            for (&v, 0..) |*x, k| x.* = try e.load(q, 4 * @as(i64, @intCast(k)));
            try e.branch(try e.cmp(.eq, try e.opi(.bit_and, try e.load(w, 0x40), 1), try e.c(0)), go, &.{}, slow, &.{});

            e.b = slow;
            try waitFree(e, one, .brisc);
            try e.jump(go, &.{});

            e.b = go;
            try e.save(w, 0x00, v[1]);
            try e.save(w, 0x0c, v[2]);
            try e.save(w, 0x14, v[0]);
            try e.save(w, 0x1c, try e.opi(.shr, v[3], 16));
            try e.save(w, 0x20, try e.opi(.shr, try e.opi(.shl, v[3], 16), 16));
            try e.save(w, 0x40, try e.c(1));
            try e.jump(head, &.{try e.add(from, 16)});
            e.b = next;
        }

        /// The tag of the round or of the connection `number`.
        pub fn tag(e: *Emit, number: Value) Error!Value {
            return e.add(try e.op(.add, try get(e, "tag"), number), 1);
        }

        /// Stores a word that the network reads next, and holds the core until it is in L1.
        fn storeWord(e: *Emit, address: u32, v: Value) Error!void {
            const p = try e.at(address);
            try e.save(p, 0, v);
            try e.readFrom(p);
            try e.fence();
        }

        pub fn waitWord(e: *Emit, address: Value, want: Value, code: Code) Error!void {
            const w = try Wait.begin(e);
            const seen = try e.load(address, 0);
            try w.until(e, try e.cmp(.eq, seen, want), seen, want, .brisc, code);
        }

        /// Adds `more` to the packets that this tile must have, and waits for all of them.
        fn waitArrivals(e: *Emit, more: Value) Error!void {
            try set(e, "expected", try e.op(.add, try get(e, "expected"), more));
            const w = try Wait.begin(e);
            const seen = try e.op(.sub, try e.get(arrivals_counter), try get(e, "base"));
            const want = try get(e, "expected");
            try w.until(e, try e.cmp(.le, want, seen), seen, want, .brisc, .arrivals);
        }

        /// Tells the root that the tile is ready and waits for the start word. The count of the network is
        /// taken before, since data can come before the tile sees the start word.
        pub fn leafBegin(e: *Emit, _: void) Error!void {
            try setPhase(e, .brisc, .ready);
            try set(e, "base", try e.get(arrivals_counter));
            // The start word is the first packet.
            try set(e, "expected", try e.c(1));
            try storeWord(e, m.own, try tag(e, try get(e, "round")));
            const line = try e.op(.add, try e.c(m.ready), try e.opi(.shl, try get(e, "index"), 6));
            try send(e, send_id, try e.c(m.own), try get(e, "root"), line, try e.c(service.write_ctrl << 16 | 4));
            try waitClosed(e, one, send_id, .brisc, .acks);
            try setPhase(e, .brisc, .start);
            try waitWord(e, try e.at(m.start), try tag(e, try get(e, "round")), .start_word);
            try stamp(e, .brisc, "start", 0);
            try set(e, "begun", try e.add(try get(e, "round"), 1));
            try e.fence();
            try e.ret(0);
        }

        pub fn arrived(e: *Emit, i: u32) Error!void {
            try waitArrivals(e, try item(e, "arrive", i));
            try setItem(e, "have", i, try e.add(try now(e, .brisc), 1));
            try e.fence();
        }

        fn sendResult(e: *Emit, i: u32) Error!void {
            try send(e, send_id, try e.c(m.results[i]), try get(e, "root"), try item(e, "result_at", i), try item(e, "result_len", i));
        }

        pub fn waitPacked(e: *Emit, step: Step) Error!void {
            try waitAbove(e, "packed_", @backingInt(step), try now(e, .brisc), .brisc, .pack);
        }

        pub fn leafSums(e: *Emit, _: void) Error!void {
            try setPhase(e, .brisc, .sums);
            const sends = try If.begin(e, Work.send_squares);
            try waitPacked(e, .squares);
            try sendAll(e, m.sends[0], try item(e, "sends", 0));
            try stamp(e, .brisc, "sent1", 0);
            try sends.end(e);
            const gets = try If.begin(e, Work.factor | Work.get_factors);
            try arrived(e, 0);
            try stamp(e, .brisc, "got1", 0);
            try gets.end(e);
            const adds = try If.begin(e, Work.factor);
            try waitPacked(e, .factor);
            try sendResult(e, 0);
            try stamp(e, .brisc, "told1", 0);
            try adds.end(e);
            try e.ret(0);
        }

        pub fn leafPartial(e: *Emit, _: void) Error!void {
            try setPhase(e, .brisc, .partial);
            const sends = try If.begin(e, Work.send_partial);
            try waitPacked(e, .down);
            try waitWord(e, try e.at(m.go), try tag(e, try now(e, .brisc)), .go_word);
            try sendAll(e, m.sends[1], try item(e, "sends", 1));
            try stamp(e, .brisc, "sent2", 0);
            try sends.end(e);
            const adds = try If.begin(e, Work.low);
            try arrived(e, 1);
            try stamp(e, .brisc, "got2", 0);
            try waitPacked(e, .low);
            try sendResult(e, 1);
            try stamp(e, .brisc, "told2", 0);
            try adds.end(e);
            try e.ret(0);
        }

        fn leafRest(e: *Emit, _: void) Error!void {
            const gets = try If.begin(e, Work.get_low);
            try setPhase(e, .brisc, .up);
            try arrived(e, 2);
            try stamp(e, .brisc, "got3", 0);
            try gets.end(e);
            const writes = try If.begin(e, Work.write_x);
            try waitPacked(e, .up);
            try setPhase(e, .brisc, .write_x);
            try sendRequest(e, card_id, try e.index(try rowOf(e, .brisc), try e.c(@offsetOf(Row, "write"))));
            try stamp(e, .brisc, "out", 0);
            try writes.end(e);
            const updates = try If.begin(e, Work.update);
            try setPhase(e, .brisc, .update);
            try waitPacked(e, .update);
            try updates.end(e);
            // Nothing of this connection may be on its way when the next one fills the buffers.
            try waitClosed(e, one, send_id, .brisc, .acks);
            try waitClosed(e, one, card_id, .brisc, .card_write);
            try set(e, "expected", try e.op(.add, try get(e, "expected"), try get(e, "tail")));
            try stamp(e, .brisc, "end", 0);
            try e.ret(0);
        }

        /// The hash of `bytes` bytes, a multiple of 16.
        fn hash(e: *Emit, address: u32, bytes: u32) Error!Value {
            const head = try e.newBlock(2);
            const body = try e.newBlock(0);
            const next = try e.newBlock(0);
            try e.jump(head, &.{ try e.c(address), try e.c(0) });
            e.b = head;
            const from = e.param(head, 0);
            try e.branch(try e.cmp(.ne, from, try e.c(address + bytes)), body, &.{}, next, &.{});
            e.b = body;
            const p = try e.ptrOf(from);
            var h = e.param(head, 1);
            for (0..4) |i| h = try e.op(.add, try e.op(.sub, try e.opi(.shl, h, 5), h), try e.load(p, 4 * @as(i64, @intCast(i))));
            try e.jump(head, &.{ try e.add(from, 16), h });
            e.b = next;
            return e.param(head, 1);
        }

        /// Writes the residual, waits for the end of the round, and makes the hashes of the results.
        fn leafFinish(e: *Emit, _: void) Error!void {
            try setPhase(e, .brisc, .store);
            const stores = try If.begin(e, Work.store);
            const l = try Loop.begin(e, try get(e, "slab_parts"));
            const slab = try e.at(m.requests + max_list * @sizeOf(Row) + @offsetOf(Slab, "writes"));
            try sendRequest(e, card_id, try e.index(slab, try e.opi(.shl, l.i, 4)));
            try l.end(e);
            try waitClosed(e, one, card_id, .brisc, .card_write);
            try stores.end(e);
            try setPhase(e, .brisc, .over);
            try waitArrivals(e, try e.c(1));
            try waitWord(e, try e.at(m.over), try tag(e, try get(e, "round")), .over_word);
            try setPhase(e, .brisc, .hash);
            try e.fence();
            const hashes = try If.begin(e, Work.store);
            const areas = [2][2]u32{ .{ m.residual, at.residual_bytes }, .{ m.x, row_blocks * narrow_tile } };
            for (areas, 0..) |a, i| {
                const h = try hash(e, a[0], a[1]);
                try e.save(try e.index(try e.at(m.hashes), try e.opi(.shl, try get(e, "round"), 3)), 4 * @as(i64, @intCast(i)), h);
            }
            try hashes.end(e);
            try e.ret(0);
        }

        /// Sends `len` bytes at `from` to the same address in all tiles of the first `count` rectangles.
        fn cast(e: *Emit, from: Value, len: Value, count: Value) Error!void {
            const l = try Loop.begin(e, count);
            try waitFree(e, many, .brisc);
            try e.storeValue(many + 0x00, from);
            try e.storeValue(many + 0x0c, from);
            try e.storeValue(many + 0x14, try e.load(try e.index(e.arg(), try e.opi(.shl, l.i, 2)), args("rects")));
            try e.storeValue(many + 0x20, len);
            try e.store(many + 0x40, 1);
            try l.end(e);
        }

        /// Adds `count` to the acknowledgements that the root must get.
        fn moreAcks(e: *Emit, count: Value) Error!void {
            try set(e, "acks", try e.op(.add, try get(e, "acks"), count));
        }

        pub fn waitCastAcks(e: *Emit) Error!void {
            const w = try Wait.begin(e);
            const seen = try e.get(acks_counter);
            const want = try get(e, "acks");
            try w.until(e, try e.cmp(.eq, seen, want), seen, want, .brisc, .cast_acks);
        }

        fn castWord(e: *Emit, address: u32, v: Value, rects: Value, tiles: Value) Error!void {
            try storeWord(e, address, v);
            try cast(e, try e.c(address), try e.c(4), rects);
            try moreAcks(e, tiles);
        }

        pub fn rootBegin(e: *Emit, _: void) Error!void {
            try setPhase(e, .brisc, .ready);
            const l = try Loop.begin(e, try get(e, "leaves"));
            try waitWord(e, try e.ptrOf(try e.op(.add, try e.c(m.ready), try e.opi(.shl, l.i, 6))), try tag(e, try get(e, "round")), .ready_words);
            try l.end(e);
            // The count of the network settles.
            const since = try e.get(wall);
            const spin = try e.newBlock(0);
            const go = try e.newBlock(0);
            try e.jump(spin, &.{});
            e.b = spin;
            try e.branch(try e.cmp(.lt, try e.op(.sub, try e.get(wall), since), try get(e, "quiet")), spin, &.{}, go, &.{});
            e.b = go;
            try set(e, "base", try e.get(arrivals_counter));
            try set(e, "expected", try e.c(0));
            try stamp(e, .brisc, "start", 0);
            try castWord(e, m.start, try tag(e, try get(e, "round")), try get(e, "start_rects"), try get(e, "start_tiles"));
            try e.ret(0);
        }

        pub fn rootFactors(e: *Emit, _: void) Error!void {
            const work = try If.begin(e, Work.root_factors);
            try setPhase(e, .brisc, .sums);
            try waitArrivals(e, try item(e, "arrive", 0));
            try stamp(e, .brisc, "got1", 0);
            try cast(e, try e.c(m.factors), try get(e, "factor_bytes"), try get(e, "cast_rects"));
            try moreAcks(e, try get(e, "cast_tiles"));
            try waitCastAcks(e);
            try stamp(e, .brisc, "told1", 0);
            try work.end(e);
            try e.ret(0);
        }

        pub fn rootLow(e: *Emit, _: void) Error!void {
            const work = try If.begin(e, Work.root_low);
            try setPhase(e, .brisc, .partial);
            try castWord(e, m.go, try tag(e, try now(e, .brisc)), try get(e, "cast_rects"), try get(e, "cast_tiles"));
            try waitArrivals(e, try item(e, "arrive", 1));
            try stamp(e, .brisc, "got2", 0);
            // One packet for each request, since NCRISC can start requests at the same time.
            const head = try e.newBlock(1);
            const body = try e.newBlock(0);
            const next = try e.newBlock(0);
            try e.jump(head, &.{try e.c(0)});
            e.b = head;
            const off = e.param(head, 0);
            const bytes = try get(e, "low_bytes");
            try e.branch(try e.cmp(.lt, off, bytes), body, &.{}, next, &.{});
            e.b = body;
            const left = try e.op(.sub, bytes, off);
            const most = try e.c(queue.packet_bytes);
            const len = try e.select(try e.cmp(.lt, left, most), left, most);
            try cast(e, try e.op(.add, try e.c(m.low), off), len, try get(e, "cast_rects"));
            try moreAcks(e, try get(e, "cast_tiles"));
            try e.jump(head, &.{try e.op(.add, off, most)});
            e.b = next;
            try stamp(e, .brisc, "told2", 0);
            try waitCastAcks(e);
            try stamp(e, .brisc, "end", 0);
            try work.end(e);
            try e.ret(0);
        }

        fn rootFinish(e: *Emit, _: void) Error!void {
            try waitCastAcks(e);
            try setPhase(e, .brisc, .over);
            try castWord(e, m.over, try tag(e, try get(e, "round")), try get(e, "start_rects"), try get(e, "start_tiles"));
            try waitCastAcks(e);
            try e.store(clear_outstanding, 1 << queue.cast_id);
            try set(e, "begun", try e.add(try get(e, "round"), 1));
            try e.fence();
            try e.ret(0);
        }

        /// Waits until the other cores have ended, so that the host can stop the tile.
        fn writerEnd(e: *Emit, _: void) Error!void {
            for ([_]Who{ .ncrisc, .trisc0, .trisc1, .trisc2 }) |who| {
                try waitAbove(e, "ended", @backingInt(who), try e.c(0), .brisc, .cores);
            }
            try e.ret(0);
        }

        // The adds of an owner. A strip has 4 rows of 16 values, see sums.zig.

        const strip_rows = 4;
        const strips_in_tile = 16;
        const run_slices = 8;
        /// The sums stay in the last of the eight FP32 tiles of Dst. The slices use the memory before it.
        const sum_row = 7 * vector.wide_rows;

        const Slices = enum {
            /// FP32 slices of the squares.
            factor,
            /// BF16 slices of the partial products.
            low,

            fn index(s: Slices) u32 {
                return @backingInt(s);
            }

            fn stripBytes(s: Slices) u32 {
                return if (s == .factor) 256 else 128;
            }

            fn format(s: Slices) dst.Format {
                return if (s == .factor) .fp32 else .bf16;
            }

            /// The strips of the slices that fit in Dst beside the sums.
            pub fn room(s: Slices) u32 {
                return strips_in_tile * @as(u32, if (s == .factor) 7 else 14);
            }
        };

        pub const strip_bytes = [2]u32{ Slices.factor.stripBytes(), Slices.low.stripBytes() };
        pub const strip_room = [2]u32{ Slices.factor.room(), Slices.low.room() };

        fn least(e: *Emit, a: Value, b: Value) Error!Value {
            return e.select(try e.cmp(.lt, a, b), a, b);
        }

        /// The loop over the parts of the slices that fit in Dst.
        const Fills = struct {
            head: Block,
            next: Block,
            left: Value,
            now: Value,

            fn begin(e: *Emit, s: Slices) Error!Fills {
                const head = try e.newBlock(1);
                const next = try e.newBlock(0);
                try e.jump(head, &.{try item(e, "slices", s.index())});
                e.b = head;
                const left = e.param(head, 0);
                return .{ .head = head, .next = next, .left = left, .now = try least(e, left, try item(e, "fill", s.index())) };
            }

            fn end(f: Fills, e: *Emit) Error!void {
                const rest = try e.op(.sub, f.left, f.now);
                try e.branch(try e.cmp(.ne, rest, try e.c(0)), f.head, &.{rest}, f.next, &.{});
                e.b = f.next;
            }
        };

        // Unpack.

        fn unpackMain(e: *Emit, _: void) Error!void {
            try e.fence();
            try shared.prepare(e);
            try shared.unpackSetupFormat(e, 1, true, .bfp8, .z);
            try e.drain(config.tensix_sync);
            try runSteps(e, .trisc0);
        }

        pub fn waitInput(e: *Emit, comptime name: []const u8, i: u32) Error!void {
            try waitAbove(e, name, i, try now(e, .trisc0), .trisc0, .input);
        }

        pub fn beginStep(e: *Emit, step: Step) Error!void {
            try stamp(e, .trisc0, "begins", @backingInt(step));
        }

        /// Tells NCRISC that the unpackers have read the buffer of a stream.
        pub fn release(e: *Emit, s: Stream) Error!void {
            try e.drain(config.tensix_sync);
            try setItem(e, "used", @backingInt(s), try e.add(try now(e, .trisc0), 1));
        }

        /// The address `base + i * bytes`, for bytes that are a power of two.
        fn place(e: *Emit, base: u32, i: Value, bytes: u32) Error!Value {
            return e.op(.add, try e.c(base), try e.opi(.shl, i, std.math.log2_int(u32, bytes)));
        }

        pub fn loadResidual(e: *Emit, b: u32) Error!void {
            try dst.load(e, try e.c(m.residual + b * hyper.column_bytes), streams, 0);
        }

        fn unpackSquares(e: *Emit, _: void) Error!void {
            try waitInput(e, "here_residual", 0);
            // The connection before has written its result.
            const w = try Wait.begin(e);
            const n = try now(e, .trisc0);
            const done = try item(e, "packed_", @backingInt(Step.update));
            try w.until(e, try e.cmp(.le, n, done), done, n, .trisc0, .input);
            if (m.in_rounds) {
                // The write of this round comes before its read.
                const writes = try If.begin(e, Work.update);
                try waitInput(e, "packed_", @backingInt(Step.update));
                try writes.end(e);
            }
            try beginStep(e, .squares);
            try dst.enter(e, .fp32);
            for (0..row_blocks) |b| {
                try dst.take(e, .free);
                try loadResidual(e, @intCast(b));
                try dst.give(e, .loaded, .unpacker);
            }
            try dst.leave(e);
            try e.drain(config.tensix_sync);
            try e.ret(0);
        }

        fn unpackNorm(e: *Emit, _: void) Error!void {
            try waitInput(e, "have", 0);
            try waitInput(e, "here", @backingInt(Stream.norm));
            try beginStep(e, .norm);
            try dst.enter(e, .fp32);
            for (0..row_blocks) |b| {
                try dst.take(e, .free);
                try dst.load(e, try e.c(@intCast(m.factors + b * wide_tile)), 1, vector.factor_row);
                try loadResidual(e, @intCast(b));
                try dst.format(e, .bf16);
                try dst.load(e, try e.c(m.norm), 1, vector.weight_row);
                try dst.format(e, .fp32);
                try dst.give(e, .loaded, .unpacker);
            }
            try dst.leave(e);
            try release(e, .norm);
            try e.ret(0);
        }

        /// Unpacks `count` rows of four weight tiles from `weights` on, each with its input tile.
        fn weightRows(e: *Emit, weights: u32, inputs: Value, count: Value, wrap: ?u32) Error!void {
            const l = try Loop.begin(e, count);
            const from = try e.op(.add, try e.c(weights), try e.op(.mul, l.i, try e.c(shared.row_bytes)));
            const k = if (wrap) |w| try e.opi(.bit_and, l.i, w - 1) else l.i;
            const input = try e.op(.add, inputs, try e.opi(.shl, k, 11));
            _ = try shared.unpackRow(e, try e.opi(.bit_and, l.i, 1), try shared.unit(e, from), try shared.unit(e, input), 4, true, .z);
            try l.end(e);
        }

        fn unpackDown(e: *Emit, _: void) Error!void {
            try waitInput(e, "here", @backingInt(Stream.down));
            try waitInput(e, "packed_", @backingInt(Step.norm));
            try beginStep(e, .down);
            for (0..row_blocks) |b| {
                const inputs = try e.c(@intCast(m.n + b * streams * narrow_tile));
                try weightRows(e, m.down, inputs, try e.opi(.shl, try get(e, "blocks"), 2), streams);
            }
            try release(e, .down);
            try e.ret(0);
        }

        /// The first tile of the low values of the row block `b`, or with `tile` its tile of the gains.
        pub fn lowTile(e: *Emit, b: usize, tile: ?Value) Error!Value {
            if (m.gains_first) {
                if (tile != null) return e.c(@intCast(m.low + b * narrow_tile));
                return place(e, m.low + row_blocks * narrow_tile, if (b == 0) try e.c(0) else try get(e, "low"), narrow_tile);
            }
            const first = if (b == 0) try e.c(0) else try get(e, "tiles");
            return place(e, m.low, if (tile) |t| try e.op(.add, first, t) else first, narrow_tile);
        }

        fn unpackUp(e: *Emit, _: void) Error!void {
            try waitInput(e, "have", 2);
            try waitInput(e, "here", @backingInt(Stream.up));
            try beginStep(e, .up);
            for (0..row_blocks) |b| {
                try weightRows(e, m.up, try lowTile(e, b, null), try get(e, "low"), null);
                try e.drain(config.tensix_sync);
                try dst.take(e, .products);
                try dst.enter(e, .bf16);
                try dst.load(e, try e.c(@intCast(m.n + b * streams * narrow_tile)), streams, vector.narrow_row);
                try dst.give(e, .loaded, .unpacker);
                try dst.leave(e);
                try e.drain(config.tensix_sync);
            }
            try release(e, .up);
            try e.ret(0);
        }

        fn unpackUpdate(e: *Emit, _: void) Error!void {
            try waitInput(e, "here", @backingInt(Stream.y));
            try beginStep(e, .update);
            try dst.enter(e, .fp32);
            for (0..row_blocks) |b| {
                try dst.take(e, .free);
                try loadResidual(e, @intCast(b));
                try dst.format(e, .bf16);
                try dst.load(e, try lowTile(e, b, try get(e, "low")), 1, vector.gain_row);
                try dst.load(e, try e.c(@intCast(m.y + b * narrow_tile)), 1, vector.output_row);
                try dst.format(e, .fp32);
                try dst.give(e, .loaded, .unpacker);
            }
            try dst.leave(e);
            try release(e, .y);
            try e.ret(0);
        }

        fn unpackFactor(e: *Emit, _: void) Error!void {
            try unpackSlices(e, .factor);
        }

        fn unpackLow(e: *Emit, _: void) Error!void {
            try unpackSlices(e, .low);
        }

        fn unpackSlices(e: *Emit, s: Slices) Error!void {
            try waitInput(e, "have", s.index());
            try beginStep(e, if (s == .factor) .factor else .low);
            try dst.enter(e, s.format());
            const f = try Fills.begin(e, s);
            const slice = try e.opi(.shl, try item(e, "strips", s.index()), std.math.log2_int(u32, s.stripBytes()));
            const before = try e.op(.sub, try item(e, "slices", s.index()), f.left);
            const from = try e.op(.add, try e.c(m.received[s.index()]), try e.op(.mul, before, slice));
            const tile_bytes = strips_in_tile * s.stripBytes();
            const tiles = try e.opi(.shr, try e.add(try e.op(.mul, f.now, slice), tile_bytes - 1), std.math.log2_int(u32, tile_bytes));
            try dst.take(e, .free);
            try dst.load(e, from, 0, 0);
            const each = try Loop.begin(e, tiles);
            for (0..4) |_| try e.push(dst.face_word);
            try each.end(e);
            try dst.give(e, .loaded, .unpacker);
            try f.end(e);
            try dst.leave(e);
            try e.drain(config.tensix_sync);
            try e.ret(0);
        }

        // Math.

        fn mathMain(e: *Emit, _: void) Error!void {
            try e.part("begin");
            try runSteps(e, .trisc1);
        }

        fn waitFlag(e: *Emit, who: Who) Error!void {
            try waitAbove(e, "flag", 0, try e.c(0), who, .start_flag);
            try e.push(.{ .setc16 = .{ .cfg_index = config.thread_cfg_state_id } });
        }

        pub fn mathBegin(e: *Emit, _: void) Error!void {
            try waitFlag(e, .trisc1);
            try shared.mathSetup(e, .hifi4, true, true);
            try dst.plainRows(e);
            try sendWords(e, &vector.setup());
            try dst.give(e, .free, .math);
            try e.ret(0);
        }

        fn sendWords(e: *Emit, words: []const u32) Error!void {
            for (words) |w| try e.pushWord(try e.c(w));
        }

        fn mathSquares(e: *Emit, _: void) Error!void {
            for (0..row_blocks) |_| {
                try dst.take(e, .loaded);
                try hyper.overGroups(e, vector.clearSums());
                for (0..streams) |s| try hyper.overGroups(e, vector.addSquares(@intCast(s)));
                try dst.give(e, .full, .math);
            }
            try e.ret(0);
        }

        fn mathNorm(e: *Emit, _: void) Error!void {
            const l = try Loop.begin(e, try e.c(row_blocks));
            try dst.take(e, .loaded);
            for (0..streams) |s| {
                try dst.offset(e, 0);
                try sendWords(e, vector.loadWeights(@intCast(s)).slice());
                try hyper.overGroups(e, vector.normalize(@intCast(s)));
            }
            try dst.give(e, .full, .math);
            try l.end(e);
            try e.ret(0);
        }

        fn mathDown(e: *Emit, _: void) Error!void {
            try shared.mvmulReplay(e, true);
            const words = vector.roundGroup();
            // The words of the multiply stay behind these in the replay buffer.
            std.debug.assert(words.len <= 16);
            try dst.record(e, words.slice());
            const rows = try Loop.begin(e, try e.c(row_blocks));
            const blocks = try Loop.begin(e, try get(e, "blocks"));
            try dst.take(e, .free);
            const products = try Loop.begin(e, try e.c(streams));
            try shared.mathTile(e, try e.c(0), 4);
            try products.end(e);
            try dst.afterMatrix(e);
            const tiles = try Loop.begin(e, try tilesOf(e, blocks.i));
            const first = try e.opi(.shl, tiles.i, 6);
            for (0..vector.groups) |g| {
                try dst.offsetValue(e, try e.add(first, vector.groupRow(@intCast(g))));
                try dst.replay(e, words.len);
            }
            try tiles.end(e);
            try dst.give(e, .full, .math);
            try blocks.end(e);
            try rows.end(e);
            try e.ret(0);
        }

        /// The tiles of the block `i` of `down` that hold values. The last block can have padding.
        fn tilesOf(e: *Emit, i: Value) Error!Value {
            const left = try e.op(.sub, try get(e, "tiles"), try e.opi(.shl, i, 2));
            return least(e, left, try e.c(4));
        }

        fn mathUp(e: *Emit, _: void) Error!void {
            try sendWords(e, &vector.sigmoidSetup());
            const rows = try Loop.begin(e, try e.c(row_blocks));
            try shared.mvmulReplay(e, true);
            try dst.take(e, .free);
            const products = try Loop.begin(e, try get(e, "low"));
            try shared.mathTile(e, try e.c(0), 4);
            try products.end(e);
            try dst.give(e, .products, .math);
            try dst.take(e, .loaded);
            try hyper.gateTile(e);
            try dst.give(e, .full, .math);
            try rows.end(e);
            try e.ret(0);
        }

        fn mathUpdate(e: *Emit, _: void) Error!void {
            const l = try Loop.begin(e, try e.c(row_blocks));
            try dst.take(e, .loaded);
            for (0..streams) |s| try hyper.overGroups(e, vector.update(@intCast(s)));
            try dst.give(e, .full, .math);
            try l.end(e);
            try e.ret(0);
        }

        fn loadWord(s: Slices, vd: u4, row: u10) encode.Sfpload {
            return .{ .vd = vd, .mod0 = if (s == .factor) 3 else 2, .addr_mod = 7, .imm10 = row };
        }

        /// Records the adds of `run_slices` slices. The even and the odd columns have their own sums.
        fn recordRun(e: *Emit, s: Slices) Error!void {
            const step = try e.opi(.shl, try item(e, "strips", s.index()), 2);
            try e.push(.{ .replay = .{ .load = true, .count = 4 * run_slices } });
            for (0..run_slices) |k| {
                const row = try e.op(.mul, step, try e.c(@intCast(k)));
                for (0..2) |odd| {
                    const half: u4 = @intCast(odd);
                    try e.pushWord(try e.add(row, @as(u32, @bitCast(loadWord(s, 2 + half, 2 * @as(u10, half))))));
                    try e.push(.{ .sfpmad = .{ .va = 2 + half, .vb = 10, .vc = half, .vd = half } });
                }
            }
        }

        /// Adds all slices. The sums are at `sum_row` afterwards, in FP32.
        fn addSlices(e: *Emit, s: Slices) Error!void {
            try recordRun(e, s);
            const f = try Fills.begin(e, s);
            try dst.take(e, .loaded);
            const is_first = try e.cmp(.eq, f.left, try item(e, "slices", s.index()));
            const strips = try Loop.begin(e, try item(e, "strips", s.index()));
            const row = try e.opi(.shl, strips.i, 2);
            const fresh = try e.newBlock(0);
            const again = try e.newBlock(0);
            const add = try e.newBlock(2);
            try e.branch(is_first, fresh, &.{}, again, &.{});
            e.b = fresh;
            for (0..2) |k| try e.push(.{ .sfpmov = .{ .vc = 9, .vd = @intCast(k) } });
            try e.jump(add, &.{ row, f.now });
            e.b = again;
            try dst.offsetValue(e, row);
            for (0..2) |k| try e.push(.{ .sfpload = loadWord(.factor, @intCast(k), @intCast(sum_row + 2 * k)) });
            try e.jump(add, &.{ row, f.now });

            e.b = add;
            const n = try least(e, e.param(add, 1), try e.c(run_slices));
            try dst.offsetValue(e, e.param(add, 0));
            const run: encode.Replay = .{};
            try e.pushWord(try e.add(try e.opi(.shl, try e.opi(.shl, n, 2), @bitOffsetOf(encode.Replay, "count")), @as(u32, @bitCast(run))));
            const rest = try e.op(.sub, e.param(add, 1), n);
            const on = try e.op(.add, e.param(add, 0), try e.opi(.shl, try item(e, "strips", s.index()), 2 + @ctz(@as(u32, run_slices))));
            const store = try e.newBlock(0);
            try e.branch(try e.cmp(.ne, rest, try e.c(0)), add, &.{ on, rest }, store, &.{});

            e.b = store;
            try dst.offsetValue(e, row);
            for (0..2) |k| try e.push(.{ .sfpstore = .{ .vd = @intCast(k), .mod0 = 3, .addr_mod = 7, .imm10 = @intCast(sum_row + 2 * k) } });
            try strips.end(e);
            // The last part keeps its turn.
            const more = try If.when(e, try e.cmp(.ne, f.left, f.now));
            try dst.give(e, .free, .math);
            try more.end(e);
            try f.end(e);
        }

        /// From the sums of the squares to the factors. Each of the eight columns of a place has a part of
        /// the sum, and gets the factor.
        fn mathFactor(e: *Emit, _: void) Error!void {
            try addSlices(e, .factor);
            try sendWords(e, &vector.rootSetup());
            const scale = try get(e, "scale");
            const halves = vector.scaleSetup();
            try e.pushWord(try e.add(try e.opi(.shr, scale, 16), halves[0]));
            try e.pushWord(try e.add(try e.opi(.shr, try e.opi(.shl, scale, 16), 16), halves[1]));
            const l = try Loop.begin(e, try item(e, "strips", 0));
            try dst.offsetValue(e, try e.add(try e.opi(.shl, l.i, 2), sum_row - vector.factor_row));
            for (0..2) |s| {
                try sendWords(e, vector.foldSums(@intCast(s)).slice());
                try sendWords(e, vector.rootOf(@intCast(s)).slice());
            }
            try l.end(e);
            try dst.give(e, .full, .math);
            try e.ret(0);
        }

        /// From the sums of the partial products to silu, or to the gains.
        fn mathLow(e: *Emit, _: void) Error!void {
            try addSlices(e, .low);
            try sendWords(e, &vector.sigmoidSetup());
            const words = vector.activate();
            try dst.record(e, words.slice());
            const is_gain = try e.op(.bit_and, try get(e, "work"), try e.c(Work.gain));
            const last = try e.select(try e.cmp(.ne, is_gain, try e.c(0)), try e.c(vector.gain_word), try e.c(vector.silu_word));
            const l = try Loop.begin(e, try e.opi(.shl, try item(e, "strips", 1), 1));
            const row = try e.op(.add, try e.opi(.shl, try e.opi(.shr, l.i, 1), 2), try e.opi(.shl, try e.opi(.bit_and, l.i, 1), 1));
            try dst.offsetValue(e, try e.add(row, sum_row));
            try dst.replay(e, words.len);
            try e.pushWord(last);
            try sendWords(e, &vector.end_words);
            try l.end(e);
            try dst.give(e, .full, .math);
            try e.ret(0);
        }

        // Pack.

        fn packMain(e: *Emit, _: void) Error!void {
            try e.part("begin");
            try runSteps(e, .trisc2);
        }

        pub fn packBegin(e: *Emit, _: void) Error!void {
            try waitFlag(e, .trisc2);
            try shared.packSetup(e, true);
            try e.ret(0);
        }

        /// Ends the turn of the packer. Dst is zero for the next user.
        fn emptied(e: *Emit) Error!void {
            try dst.clear(e);
            try dst.give(e, .free, .matrix);
        }

        /// The results of a step are in L1.
        fn endStep(e: *Emit, step: Step) Error!void {
            try e.drain(config.tensix_sync);
            try setItem(e, "packed_", @backingInt(step), try e.add(try now(e, .trisc2), 1));
            try stamp(e, .trisc2, "ends", @backingInt(step));
            try e.ret(0);
        }

        /// Packs `tiles` tiles of Dst from the tile `first` on, for each block of rows.
        fn packRows(e: *Emit, step: Step, first: u32, tiles: u32, to: u32, wide: bool) Error!void {
            if (wide) try dst.packWide(e) else try dst.packNarrow(e);
            const bytes: u32 = if (wide) wide_tile else narrow_tile;
            for (0..row_blocks) |b| {
                try dst.take(e, .full);
                for (0..tiles) |t| try dst.packTile(e, @intCast(first + t), try e.c(@intCast(to + (b * tiles + t) * bytes)));
                try emptied(e);
            }
            try endStep(e, step);
        }

        fn packSquares(e: *Emit, _: void) Error!void {
            try packRows(e, .squares, vector.factor_row / vector.wide_rows, 1, m.squares, true);
        }

        fn packNorm(e: *Emit, _: void) Error!void {
            try packRows(e, .norm, 0, streams, m.n, false);
        }

        fn packUp(e: *Emit, _: void) Error!void {
            try packRows(e, .up, 0, 1, m.x, false);
        }

        fn packUpdate(e: *Emit, _: void) Error!void {
            try packRows(e, .update, 0, streams, m.residual, true);
        }

        fn packDown(e: *Emit, _: void) Error!void {
            try dst.packNarrow(e);
            for (0..row_blocks) |b| {
                const blocks = try Loop.begin(e, try get(e, "blocks"));
                try dst.take(e, .full);
                const first = try e.opi(.shl, blocks.i, 2);
                const base = if (b == 0) first else try e.op(.add, first, try get(e, "tiles"));
                const count = try tilesOf(e, blocks.i);
                for (0..4) |t| {
                    const some = try If.when(e, try e.cmp(.lt, try e.c(@intCast(t)), count));
                    try dst.packTile(e, @intCast(t), try place(e, m.partial, try e.add(base, t), narrow_tile));
                    try some.end(e);
                }
                try emptied(e);
                try blocks.end(e);
            }
            try endStep(e, .down);
        }

        fn packFactor(e: *Emit, _: void) Error!void {
            try packResult(e, .factor);
        }

        fn packLow(e: *Emit, _: void) Error!void {
            try packResult(e, .low);
        }

        fn packResult(e: *Emit, s: Slices) Error!void {
            if (s == .factor) try dst.packWide(e) else try dst.packNarrow(e);
            try dst.take(e, .full);
            try dst.packTile(e, sum_row / vector.wide_rows, try e.c(m.results[s.index()]));
            try emptied(e);
            try endStep(e, if (s == .factor) .factor else .low);
        }
    };
}
