//! The five control core programs of a tile that take rounds of experts, of matrices and of hyper
//! connections from one ring, see queue.zig and grid.zig. The residual of 64 rows and the gains of
//! the last read stay in tile memory between the rounds. Rounds of the other kinds can come between
//! two hyper rounds.
//!
//! A hyper round has no jobs. Behind the header of its record is an `Order`. Its `work` picks the
//! parts of the round, which run in this order:
//!
//! 1. `load`: the residual comes from host memory.
//! 2. `write`: y comes from host memory, and the residual gets gain * y with the gains of the last read.
//! 3. `store`: the residual goes to host memory.
//! 4. `read`: the block input x and the gains of the next connection. x goes to host memory.
//!
//! With `Options.delta` the images also run the lists of the delta net, see delta.zig and mixer.zig. Such
//! a round has the work `grid.Work.delta` alone and the order of delta_moves.zig. The y of a `write` can
//! then be the sum of the parts that the four cards made, see `Order.stride`.
//!
//! A round with `load` has no `write`. NCRISC sets the words of the round, asks for all data at once
//! and then sets `Args.turn`, which starts the other four cores. At the end it waits for them, gives
//! the network interface back to the service and writes the flag. BRISC runs only hyper rounds.

const std = @import("std");
const ir = @import("vulcan-ir");
const firmware = @import("../riscv64/firmware.zig");
const config = @import("config.zig");
const delta = @import("delta.zig");
const delta_moves = @import("delta_moves.zig");
const delta_plan = @import("delta_plan.zig");
const dst = @import("dst.zig");
const emit = @import("emit.zig");
const grid = @import("grid.zig");
const hyper = @import("hyper.zig");
const queue = @import("queue.zig");
const service = @import("service.zig");
const shared = @import("shared.zig");
const vector = @import("vector.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;
const Loop = hyper.Loop;
const Part = shared.Part(void);
const Work = grid.Work;
const Who = grid.Who;
const Args = grid.Args;

/// The words, the residual and the gains are between the queue block and the weight ring of the
/// service, so they stay. The rest is in memory that each round of the service fills again: the
/// weight ring, and the input areas or the results, for all sizes of experts.
pub const map: grid.Map = .{
    .args = 0x33000,
    .requests = 0x33800,
    .sends = .{ 0x33a00, 0x33c00 },
    .records = 0x34400,
    .done = 0x344c0,
    .start = 0x34500,
    .go = 0x34540,
    .own = 0x34580,
    .ready = 0x34600,
    .words_end = 0x36400,
    .residual = 0x37000,
    .low = 0x3f000,
    .factors = first_free,
    .squares = first_free + 0x2000,
    .results = .{ first_free + 0x4000, first_free + 0x5000 },
    .n = first_free + 0x6000,
    .x = first_free + 0xa000,
    .y = first_free + 0xb000,
    .norm = first_free + 0xc000,
    .partial = first_free + 0xd000,
    .down = first_free + 0x18000,
    .up = first_free + 0x25000,
    .received = .{ first_free + 0x30000, first_free + 0x38000 },
    .end = first_free + 0x4c000,
    .gains_first = true,
    .in_rounds = true,
};

/// The landing buffer of the queue must end before this.
pub const first_free = 0x12_0000;

comptime {
    const m = map;
    std.debug.assert(m.args + @sizeOf(Args) <= m.requests);
    std.debug.assert(m.requests + @sizeOf(grid.Row) <= m.sends[0]);
    std.debug.assert(m.sends[0] + 32 * @sizeOf(grid.Request) <= m.sends[1]);
    std.debug.assert(m.sends[1] + 128 * @sizeOf(grid.Request) <= m.records);
    std.debug.assert(m.records + @sizeOf(grid.Record) <= m.done);
    std.debug.assert(m.ready + 119 * 64 <= m.words_end and m.words_end <= m.residual);
    std.debug.assert(m.residual + grid.at.residual_bytes <= m.low);
    std.debug.assert(m.low + grid.row_blocks * grid.narrow_tile == 0x4_0000);
    std.debug.assert(m.partial + grid.at.low_bytes <= m.down);
    std.debug.assert(m.down + 12 * shared.row_bytes <= m.up and m.up + 10 * shared.row_bytes <= m.received[0]);
    std.debug.assert(m.received[0] + 80 * 256 <= m.received[1] and m.received[1] + 80 * 1024 <= m.end);
    std.debug.assert(m.end <= 0x18_0000);
}

/// The parts of y that a tile adds, and where they go: four BF16 tiles for each block of rows.
pub const y_parts = 4;
pub const y_parts_at = map.end;

/// The words of a delta round in tile memory. They are behind the words of the hyper program and stay
/// between the rounds. The host sets them to zero once.
pub const delta_words = struct {
    pub const args = map.words_end;
    /// The source of the words for other tiles.
    pub const word = args + 0x100;
    /// The words that other tiles write, 16 bytes from one to the next.
    pub const lines = word + 0x40;
    pub const line_count = 118;
    /// The words that the cores of a tile write for each other. The first one counts the segments that
    /// came after the start.
    pub const own = lines + 16 * line_count + 0x20;
    pub const own_count = 16;
    pub const end = map.residual;
};

comptime {
    std.debug.assert(@sizeOf(delta.Args) <= delta_words.word - delta_words.args);
    std.debug.assert(delta_words.own % 64 == 0 and delta_words.own + 16 * delta_words.own_count <= delta_words.end);
    std.debug.assert(y_parts_at + 2 * y_parts * grid.narrow_tile <= 0x18_0000);
}

/// The parts of a round, the values of `Order.work`.
pub const Parts = struct {
    pub const load: u32 = Work.load;
    pub const write: u32 = Work.update;
    pub const store: u32 = Work.store;
    pub const read: u32 = Work.read | Work.squares | Work.send_squares | Work.factor | Work.get_factors | Work.norm |
        Work.down | Work.send_partial | Work.low | Work.gain | Work.get_low | Work.up | Work.write_x |
        Work.root_factors | Work.root_low;
    pub const all: u32 = load | write | store | read;
};

/// The weights of a connection start at a multiple of this in each bank, see `shared.bankTurn`.
pub const weights_align = 0x4000;
/// The bytes of one request of the residual, from host memory and to it. The host address of the
/// residual is a multiple of it, so that no request crosses a line of 2^32.
pub const host_chunk = 4096;

/// What a tile does in a hyper round. The addresses are those of the host, low half first, one for
/// each block of 32 rows. A tile without columns does not use them.
pub const Order = extern struct {
    /// Bits of `Parts`.
    work: u32,
    /// The offset of the connection to read in each bank.
    weights: u32 = 0,
    /// With `grid.Work.parts`: `y` is the address of the first part, and this is the bytes from one part
    /// to the next.
    stride: u32 = 0,
    _: u32 = 0,
    /// One BF16 tile of y, and the place for one of x.
    y: [grid.row_blocks][2]u32 = @splat(@splat(0)),
    x: [grid.row_blocks][2]u32 = @splat(@splat(0)),
    /// The four FP32 tiles of the residual that come and that go.
    load: [grid.row_blocks][2]u32 = @splat(@splat(0)),
    store: [grid.row_blocks][2]u32 = @splat(@splat(0)),
};

/// The place of the order in a record.
pub const order_at = queue.Layout.jobs_at;

/// Where the data of a card is in host memory, as its tiles see it. x and y are BF16 tiles: the tiles
/// of all columns for the first 32 rows, then those for the next. The residual has 32 KiB for each
/// column: the four FP32 tiles of the first block of rows, then those of the second.
pub const Places = struct { y: u64, x: u64, load: u64, store: u64 };

/// The order for the tile that owns `column`, or for a tile without columns.
pub fn order(column: ?u32, columns: u32, work: u32, weights: u32, at: Places) Order {
    var o: Order = .{ .work = work, .weights = weights };
    const c = column orelse return o;
    for (0..grid.row_blocks) |b| {
        const tile = (b * columns + c) * grid.narrow_tile;
        const wide = (c * grid.row_blocks + b) * hyper.column_bytes;
        o.y[b] = halves(at.y + tile);
        o.x[b] = halves(at.x + tile);
        o.load[b] = halves(at.load + wide);
        o.store[b] = halves(at.store + wide);
    }
    return o;
}

fn halves(address: u64) [2]u32 {
    return .{ @truncate(address), @truncate(address >> 32) };
}

/// The value of `Args.turn` that ends BRISC.
const stop_turn: u32 = 0xffff_ffff;

comptime {
    std.debug.assert(@sizeOf(Order) == 80);
}

pub const Options = struct {
    queue: queue.Options,
    brisc: shared.Core,
    delta: bool = false,
};

pub const Images = struct {
    reader: firmware.Image,
    unpack: firmware.Image,
    math: firmware.Image,
    pack: firmware.Image,
    brisc: firmware.Image,

    pub fn deinit(self: *Images, allocator: std.mem.Allocator) void {
        self.reader.deinit(allocator);
        self.unpack.deinit(allocator);
        self.math.deinit(allocator);
        self.pack.deinit(allocator);
        self.brisc.deinit(allocator);
    }
};

pub const BuildError = queue.BuildError;

const g = grid.Program(map);

const Moves = delta_moves.Program(.{ .word = delta_words.word });

pub fn build(allocator: std.mem.Allocator, o: Options) BuildError!Images {
    return if (o.delta) buildWith(true, allocator, o) else buildWith(false, allocator, o);
}

fn buildWith(comptime with_delta: bool, allocator: std.mem.Allocator, o: Options) BuildError!Images {
    const s = o.queue.service;
    const p = try queue.plan(o.queue);
    // The words that the stop rounds of the service have more than a call, for the reader and the
    // three TRISC cores. A test compares the images.
    const pads = [_]u32{ 13, 4, 4, 22 };
    var plans: [4]queue.Plan = @splat(p);
    for (&plans, pads) |*one, pad| one.s.other = .{ .args = map.args, .pad = pad };
    try checkAreas(o);
    // The parts of the service come first, in the order that they have without the hyper parts.
    var reader = try shared.imageParts(allocator, queue.Plan, plans[0], &(queue.reader_parts ++ .{
        shared.Part(queue.Plan){ .name = "other_round", .body = if (with_delta) readerRoundDelta else readerRound },
        shared.Part(queue.Plan){ .name = "hyper_begin", .body = readerBegin },
        shared.Part(queue.Plan){ .name = "from_host", .body = if (with_delta) readHostParts else readHost },
        shared.Part(queue.Plan){ .name = "from_card", .body = readCard },
        shared.Part(queue.Plan){ .name = "take", .body = takeAll },
        shared.Part(queue.Plan){ .name = "hyper_end", .body = readerEnd },
    } ++ (if (with_delta) [_]shared.Part(queue.Plan){
        .{ .name = "delta_load", .body = deltaLoad },
        .{ .name = "delta_rest", .body = deltaRest },
        .{ .name = "y_parts", .body = readParts },
    } else [_]shared.Part(queue.Plan){})), s.reader, s.args, null);
    errdefer reader.deinit(allocator);
    var unpack = try shared.imageParts(allocator, service.Plan, plans[1].s, &(service.unpack_parts ++ .{
        shared.Part(service.Plan){ .name = "other_round", .body = if (with_delta) unpackRoundDelta else unpackRound },
    } ++ lifted(service.Plan, &g.unpack_steps) ++ lifted(service.Plan, if (with_delta) &.{
        .{ .name = "update_parts", .body = unpackParts },
        .{ .name = "delta_enter", .body = deltaEnter },
        .{ .name = "delta_steps", .body = delta.unpackSteps },
        .{ .name = "delta_leave", .body = delta.unpackLeave },
    } else &.{})), s.unpack, s.args, null);
    errdefer unpack.deinit(allocator);
    var math = try shared.imageParts(allocator, service.Plan, plans[2].s, &(service.math_parts ++ .{
        shared.Part(service.Plan){ .name = "other_round", .body = if (with_delta) mathRoundDelta else mathRound },
    } ++ lifted(service.Plan, &.{.{ .name = "begin", .body = g.mathBegin }}) ++ lifted(service.Plan, &g.math_steps) ++ lifted(service.Plan, if (with_delta) &.{
        .{ .name = "update_parts", .body = mathParts },
        .{ .name = "delta_steps", .body = delta.mathSteps },
    } else &.{})), s.math, s.args, null);
    errdefer math.deinit(allocator);
    var pack = try shared.imageParts(allocator, service.Plan, plans[3].s, &(service.pack_parts ++ .{
        shared.Part(service.Plan){ .name = "other_round", .body = if (with_delta) packRoundDelta else packRound },
    } ++ lifted(service.Plan, &.{.{ .name = "begin", .body = g.packBegin }}) ++ lifted(service.Plan, &g.pack_steps) ++ lifted(service.Plan, if (with_delta) &.{
        .{ .name = "delta_steps", .body = delta.packSteps },
    } else &.{})), s.pack, s.args, s.done);
    errdefer pack.deinit(allocator);
    const brisc = try shared.imageParts(allocator, queue.Plan, p, &(lifted(queue.Plan, &.{
        .{ .name = "main", .body = if (with_delta) writerMainDelta else writerMain },
        .{ .name = "setup", .body = g.writerSetup },
        .{ .name = "begin", .body = g.leafBegin },
        .{ .name = "sums", .body = g.leafSums },
        .{ .name = "partial", .body = g.leafPartial },
        .{ .name = "low_here", .body = leafLow },
        .{ .name = "root_begin", .body = g.rootBegin },
        .{ .name = "root_factors", .body = g.rootFactors },
        .{ .name = "root_low", .body = g.rootLow },
    }) ++ .{shared.Part(queue.Plan){ .name = "to_host", .body = leafToHost }} ++ lifted(queue.Plan, if (with_delta) &.{
        .{ .name = "delta_moves", .body = Moves.parts[0].body },
        .{ .name = "delta_quiet", .body = Moves.parts[1].body },
    } else &.{})), o.brisc, map.args, map.done);
    return .{ .reader = reader, .unpack = unpack, .math = math, .pack = pack, .brisc = brisc };
}

/// Parts without options as parts of an image that has some.
fn lifted(comptime O: type, comptime parts: []const Part) [parts.len]shared.Part(O) {
    var out: [parts.len]shared.Part(O) = undefined;
    inline for (parts, &out) |p, *to| to.* = .{ .name = p.name, .body = Lifted(O, p.body).body };
    return out;
}

fn Lifted(comptime O: type, comptime inner: *const fn (*Emit, void) Error!void) type {
    return struct {
        fn body(e: *Emit, _: O) Error!void {
            return inner(e, {});
        }
    };
}

/// The areas that stay between the rounds may touch nothing of the service, and the landing buffer
/// holds the order.
fn checkAreas(o: Options) BuildError!void {
    const s = o.queue.service;
    const geometry = try @import("expert.zig").geometry(service.expertOptions(s));
    try service.checkAreas(s, geometry, &.{
        .{ .lo = o.queue.block, .hi = o.queue.block + @sizeOf(queue.Block) },
        .{ .lo = o.queue.landing, .hi = o.queue.landing + o.queue.landing_bytes },
        .{ .lo = o.queue.input, .hi = o.queue.input + 2 * o.queue.area_bytes },
        .{ .lo = o.brisc.base, .hi = o.brisc.limit },
        .{ .lo = map.args, .hi = map.low + grid.row_blocks * grid.narrow_tile },
    });
    const low = service.Range{ .lo = map.low, .hi = map.low + grid.at.low_bytes };
    const others = [_]service.Range{ low, .{ .lo = first_free, .hi = map.end } };
    for (others) |a| if (a.lo < o.queue.landing + o.queue.landing_bytes and o.queue.landing < a.hi) return error.AreasOverlap;
}

// NCRISC.

const niu = service.niu;
/// The first initiator reads card memory, the second writes, and the third reads host memory.
const niu_write = service.niu_results;
/// The transaction ID of the writes of x and of the residual.
pub const host_id = service.write_id + 1;

/// The rest of the part runs only in a hyper round. In a stop round the core stores one at `ended`, or
/// waits for the others and stores one at `done`. Then it stays in a jump to itself.
fn endOther(e: *Emit, args: u32, ended: ?i64, done: u32) Error!void {
    const run = try e.newBlock(0);
    const stop = try e.newBlock(0);
    const header = try e.at(args);
    try e.branch(try e.cmp(.eq, try e.load(header, service.header("kind")), try e.c(@backingInt(queue.Kind.hyper))), run, &.{}, stop, &.{});
    e.b = stop;
    if (ended) |at| {
        try e.save(header, at, try e.c(1));
    } else for (0..3) |n| {
        try e.pollSet(try e.at(args + @as(u32, @intCast(service.header("ended"))) + 4 * @as(u32, @intCast(n))));
    }
    if (ended == null) try e.store(done, 1);
    try e.fence();
    const last = try e.newBlock(0);
    try e.jump(last, &.{});
    e.b = last;
    try e.jump(last, &.{});
    e.b = run;
}

fn readerRound(e: *Emit, p: queue.Plan) Error!void {
    try readerRoundOf(false, e, p);
}

fn readerRoundDelta(e: *Emit, p: queue.Plan) Error!void {
    try readerRoundOf(true, e, p);
}

fn readerRoundOf(comptime with_delta: bool, e: *Emit, p: queue.Plan) Error!void {
    {
        // BRISC has no word of the service, so the reader ends it.
        const kind = try e.load(try e.at(p.s.o.args), service.header("kind"));
        const stops = try g.If.when(e, try e.cmp(.eq, kind, try e.c(@backingInt(queue.Kind.stop))));
        try g.set(e, "turn", try e.c(stop_turn));
        try stops.end(e);
    }
    try endOther(e, p.s.o.args, service.header("ended"), p.s.o.done);
    if (with_delta) {
        const work = try e.load(try e.at(p.q.landing), order_at);
        const lists = try g.If.when(e, try e.cmp(.eq, work, try e.c(Work.delta)));
        try e.part("delta_load");
        try lists.end(e);
    }
    try e.part("hyper_begin");
    try e.part("from_host");
    try e.part("from_card");
    try e.part("take");
    if (with_delta) {
        const lists = try g.If.begin(e, Work.delta);
        try e.part("delta_rest");
        try lists.end(e);
    }
    try e.part("hyper_end");
    try e.ret(0);
}

/// Sets the words of the round and starts the other cores.
fn readerBegin(e: *Emit, p: queue.Plan) Error!void {
    const landing = try e.at(p.q.landing);
    const first = @offsetOf(Args, "begun") / 4;
    const zero = try e.c(0);
    try g.set(e, "flag", zero);
    const words = try Loop.begin(e, try e.c(@sizeOf(Args) / 4 - first));
    try e.save(try e.index(e.arg(), try e.opi(.shl, words.i, 2)), 4 * first, try e.c(0));
    try words.end(e);
    const work = try e.op(.bit_and, try g.get(e, "whole_work"), try e.load(landing, order_at + @offsetOf(Order, "work")));
    try g.set(e, "work", work);
    const turn = try e.load(try e.at(p.s.o.args), service.header("go"));
    try g.set(e, "tag", try e.opi(.shl, turn, 4));
    // Without a load the residual of the round before is good.
    const loads = try g.If.when(e, try e.cmp(.eq, try e.op(.bit_and, work, try e.c(Work.load)), zero));
    try g.set(e, "here_residual", try e.c(1));
    try loads.end(e);
    try e.fence();
    try g.set(e, "turn", turn);
    try e.fence();
    try g.setPhase(e, .ncrisc, .card);
    try g.stamp(e, .ncrisc, "begin", 0);
    try e.ret(0);
}

const Host = struct { lo: Value, hi: Value };

/// The host address in a field of the order, for the row block `b`, and `skip` bytes behind it.
fn hostAddress(e: *Emit, p: queue.Plan, comptime name: []const u8, b: usize, skip: u32) Error!Host {
    const words = try e.at(p.q.landing + order_at + @offsetOf(Order, name) + 8 * @as(u32, @intCast(b)));
    const first: Host = .{ .lo = try e.load(words, 0), .hi = try e.load(words, 4) };
    if (skip == 0) return first;
    const lo = try e.add(first.lo, skip);
    const carry = try e.select(try e.cmp(.lt, lo, first.lo), try e.c(1), try e.c(0));
    return .{ .lo = lo, .hi = try e.op(.add, first.hi, carry) };
}

/// Reads `len` bytes of host memory.
fn fromHost(e: *Emit, from: Host, to: u32, len: u32, id: u32) Error!void {
    try g.waitFree(e, queue.niu_read, .ncrisc);
    try e.storeValue(queue.niu_read + 0x00, from.lo);
    try e.storeValue(queue.niu_read + 0x04, from.hi);
    try e.store(queue.niu_read + 0x0c, to);
    try e.store(queue.niu_read + 0x18, id << 10);
    try e.store(queue.niu_read + 0x20, len);
    try e.store(queue.niu_read + 0x40, 1);
}

/// Asks for the residual or for y.
fn readHost(e: *Emit, p: queue.Plan) Error!void {
    const loads = try g.If.begin(e, Work.load);
    for (0..grid.row_blocks) |b| for (0..hyper.column_bytes / host_chunk) |i| {
        const skip: u32 = @intCast(i * host_chunk);
        const to: u32 = @intCast(map.residual + b * hyper.column_bytes);
        try fromHost(e, try hostAddress(e, p, "load", b, skip), to + skip, host_chunk, queue.own_id);
    };
    try loads.end(e);
    const writes = try g.If.begin(e, Work.update);
    for (0..grid.row_blocks) |b| {
        try fromHost(e, try hostAddress(e, p, "y", b, 0), @intCast(map.y + b * grid.narrow_tile), grid.narrow_tile, queue.input_id);
    }
    try writes.end(e);
    try e.ret(0);
}

/// As `readHost`, and y can be the sum of parts.
fn readHostParts(e: *Emit, p: queue.Plan) Error!void {
    const parts = try g.If.begin(e, Work.parts);
    try e.part("y_parts");
    try e.ret(0);
    e.b = parts.no;
    try readHost(e, p);
}

fn readParts(e: *Emit, p: queue.Plan) Error!void {
    for (0..grid.row_blocks) |b| {
        const l = try Loop.begin(e, try e.c(y_parts));
        const words = try e.at(p.q.landing + order_at);
        const first = try hostAddress(e, p, "y", b, 0);
        const lo = try e.op(.add, first.lo, try e.op(.mul, l.i, try e.load(words, @offsetOf(Order, "stride"))));
        const carry = try e.select(try e.cmp(.lt, lo, first.lo), try e.c(1), try e.c(0));
        const to = try e.add(try e.opi(.shl, l.i, 11), y_parts_at + @as(u32, @intCast(b)) * y_parts * grid.narrow_tile);
        try g.waitFree(e, queue.niu_read, .ncrisc);
        try e.storeValue(queue.niu_read + 0x00, lo);
        try e.storeValue(queue.niu_read + 0x04, try e.op(.add, first.hi, carry));
        try e.storeValue(queue.niu_read + 0x0c, to);
        try e.store(queue.niu_read + 0x18, queue.input_id << 10);
        try e.store(queue.niu_read + 0x20, grid.narrow_tile);
        try e.store(queue.niu_read + 0x40, 1);
        try l.end(e);
    }
    try e.ret(0);
}

const DeltaOrder = delta_moves.Order;
const Segment = DeltaOrder.Segment;

fn inOrder(comptime name: []const u8) i64 {
    return order_at + @offsetOf(DeltaOrder, name);
}

/// Reads the pages of the segment at `segment` of the record, for a layer that starts at the word at
/// `base`. The caller waits for them.
fn readPages(e: *Emit, p: queue.Plan, segment: i64, base: i64) Error!void {
    const l = try Loop.begin(e, try e.load(try e.at(p.q.landing), segment + @offsetOf(Segment, "pages")));
    const words = try e.at(p.q.landing);
    const page = try e.op(.add, try e.load(words, segment + @offsetOf(Segment, "first")), l.i);
    const port = try e.load(try e.at(p.s.o.args), service.header("port"));
    const spot = try delta_moves.cardSpot(e, try e.load(words, base), page, port);
    const to = try e.op(.add, try e.load(try e.at(p.q.landing), segment + @offsetOf(Segment, "at")), try e.opi(.shl, l.i, 14));
    try g.waitFree(e, niu, .ncrisc);
    try e.storeValue(niu + 0x00, spot.offset);
    try e.storeValue(niu + 0x08, spot.coord);
    try e.storeValue(niu + 0x0c, to);
    try e.store(niu + 0x18, 0);
    try e.store(niu + 0x20, delta_moves.page_bytes);
    try e.store(niu + 0x40, 1);
    try l.end(e);
}

/// Sets the words of a delta round and brings what the cores need at their start: the lists, the page
/// for the count of rows, and the state.
fn deltaLoad(e: *Emit, p: queue.Plan) Error!void {
    const clear = try Loop.begin(e, try e.c(@sizeOf(delta.Args) / 4));
    try e.save(try e.index(try e.at(delta_words.args), try e.opi(.shl, clear.i, 2)), 0, try e.c(0));
    try clear.end(e);
    const words = try e.at(delta_words.args);
    const landing = try e.at(p.q.landing);
    try e.save(words, @offsetOf(delta.Args, "limit"), try g.get(e, "limit"));
    try e.save(words, @offsetOf(delta.Args, "list"), try e.load(landing, inOrder("list")));
    try e.save(words, @offsetOf(delta.Args, "moves"), try e.load(landing, inOrder("moves")));
    try e.save(words, @offsetOf(delta.Args, "chunks"), try e.load(landing, inOrder("chunks")));
    const turn = try e.load(try e.at(p.s.o.args), service.header("go"));
    try e.save(words, @offsetOf(delta.Args, "tag"), try e.opi(.shl, turn, 5));
    try e.save(words, @offsetOf(delta.Args, "_") + 4, try e.c(p.q.landing + order_at));
    try e.store(niu + 0x60, 1);
    try e.store(niu + 0x04, 0);
    try e.store(niu + 0x10, 0);
    try e.storeValue(niu + 0x14, try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff));
    try e.store(niu + 0x1c, 0x10);
    try e.store(niu + 0x24, 0);
    try readPages(e, p, inOrder("segments"), inOrder("base"));
    try readPages(e, p, inOrder("last"), inOrder("last_base"));
    const flags = try e.load(try e.at(p.q.landing), inOrder("flags"));
    const some = try e.op(.mul, try e.opi(.bit_and, flags, DeltaOrder.from_host), try e.load(try e.at(p.q.landing), inOrder("state") + @offsetOf(Segment, "pages")));
    const there = try e.newBlock(0);
    const here_block = try e.newBlock(0);
    const next = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, some, try e.c(0)), there, &.{}, here_block, &.{});
    e.b = here_block;
    try readPages(e, p, inOrder("state"), inOrder("base"));
    try e.jump(next, &.{});
    e.b = there;
    {
        const l = try Loop.begin(e, try e.c(delta_moves.page_bytes / host_chunk));
        const skip = try e.opi(.mul, l.i, host_chunk);
        const from = try e.at(p.q.landing);
        const first = try e.load(from, inOrder("kept"));
        const lo = try e.op(.add, first, skip);
        const carry = try e.select(try e.cmp(.lt, lo, first), try e.c(1), try e.c(0));
        try g.waitFree(e, queue.niu_read, .ncrisc);
        try e.storeValue(queue.niu_read + 0x00, lo);
        try e.storeValue(queue.niu_read + 0x04, try e.op(.add, try e.load(from, inOrder("kept") + 4), carry));
        try e.storeValue(queue.niu_read + 0x0c, try e.op(.add, try e.load(from, inOrder("state")), skip));
        try e.store(queue.niu_read + 0x18, queue.own_id << 10);
        try e.store(queue.niu_read + 0x20, host_chunk);
        try e.store(queue.niu_read + 0x40, 1);
        try l.end(e);
    }
    try g.waitClosed(e, queue.niu_read, queue.own_id, .ncrisc, .host_read);
    try e.jump(next, &.{});
    e.b = next;
    try g.waitClosed(e, niu, 0, .ncrisc, .card_read);
    try e.fence();
    try e.ret(0);
}

/// Brings the other segments while the cores work, and counts them in the first own word.
fn deltaRest(e: *Emit, p: queue.Plan) Error!void {
    for (1..3) |i| {
        try readPages(e, p, inOrder("segments") + @as(i64, @intCast(i * @sizeOf(Segment))), inOrder("base"));
        try g.waitClosed(e, niu, 0, .ncrisc, .card_read);
        const tag = try e.load(try e.at(delta_words.args), @offsetOf(delta.Args, "tag"));
        try e.storeValue(delta_words.own, try e.add(tag, @as(u32, @intCast(i))));
        try e.fence();
    }
    try e.ret(0);
}

const streams = [_]grid.Stream{ .norm, .down, .up };

/// Asks for the weights of the connection. The transaction ID of a request is the number of its
/// stream.
fn readCard(e: *Emit, p: queue.Plan) Error!void {
    const reads = try g.If.begin(e, Work.norm);
    try e.store(niu + 0x60, 0x1f);
    try e.store(niu + 0x04, 0);
    try e.store(niu + 0x10, 0);
    try e.storeValue(niu + 0x14, try e.opi(.bit_and, try e.get(niu + 0x148), 0xfff));
    try e.store(niu + 0x1c, 0x10);
    try e.store(niu + 0x24, 0);
    for (streams) |s| {
        const k = @backingInt(s);
        const l = try Loop.begin(e, try g.item(e, "parts", k));
        const q = try e.index(try e.at(map.requests + k * grid.max_parts * @sizeOf(grid.Request)), try e.opi(.shl, l.i, 4));
        const weights = try e.load(try e.at(p.q.landing + order_at), @offsetOf(Order, "weights"));
        try g.waitFree(e, niu, .ncrisc);
        try e.storeValue(niu + 0x00, try e.op(.add, weights, try e.load(q, @offsetOf(grid.Request, "src"))));
        try e.storeValue(niu + 0x0c, try e.load(q, @offsetOf(grid.Request, "dst")));
        try e.storeValue(niu + 0x08, try e.load(q, @offsetOf(grid.Request, "coord")));
        try e.storeValue(niu + 0x20, try e.load(q, @offsetOf(grid.Request, "len")));
        try e.store(niu + 0x18, k << 10);
        try e.store(niu + 0x40, 1);
        try l.end(e);
    }
    try reads.end(e);
    try e.ret(0);
}

fn here(e: *Emit, s: grid.Stream) Error!void {
    try g.setItem(e, "here", @backingInt(s), try e.c(1));
    try g.stamp(e, .ncrisc, "here", @backingInt(s));
    try e.fence();
}

/// Waits for the data in the order in which the math needs it.
fn takeAll(e: *Emit, _: queue.Plan) Error!void {
    const loads = try g.If.begin(e, Work.load);
    try g.waitClosed(e, queue.niu_read, queue.own_id, .ncrisc, .host_read);
    try g.set(e, "here_residual", try e.c(1));
    try e.fence();
    try loads.end(e);
    const writes = try g.If.begin(e, Work.update);
    try g.waitClosed(e, queue.niu_read, queue.input_id, .ncrisc, .host_read);
    try here(e, .y);
    try writes.end(e);
    const reads = try g.If.begin(e, Work.norm);
    for (streams) |s| {
        try g.waitClosed(e, niu, @backingInt(s), .ncrisc, .card_read);
        try here(e, s);
    }
    try reads.end(e);
    try e.ret(0);
}

/// Waits for the other cores, gives the network interface back and writes the flag of the round.
fn readerEnd(e: *Emit, p: queue.Plan) Error!void {
    try g.setPhase(e, .ncrisc, .end);
    for ([_]Who{ .trisc0, .trisc1, .trisc2, .brisc }) |who| {
        try g.waitAbove(e, "ended", @backingInt(who), try e.c(0), .ncrisc, .cores);
    }
    try g.setPhase(e, .ncrisc, .restore);
    try g.waitFree(e, niu_write, .ncrisc);
    try g.waitFree(e, queue.niu_cast, .ncrisc);
    try queue.setupInitiators(e, try e.at(p.q.block));
    const args = p.s.o.args;
    const header = try e.at(args);
    const flag = args + service.flag_offset;
    try e.storeValue(flag, try e.load(header, service.header("go")));
    try e.readFrom(try e.at(flag));
    try e.fence();
    try e.store(niu_write + 0x00, flag);
    try e.storeValue(niu_write + 0x0c, try e.load(header, service.header("host_flag")));
    try e.storeValue(niu_write + 0x10, try e.load(header, service.header("host_flag") + 4));
    try e.store(niu_write + 0x20, 4);
    try e.store(niu_write + 0x40, 1);
    try g.waitClosed(e, niu_write, service.write_id, .ncrisc, .host_write);
    try g.setItem(e, "ended", @backingInt(Who.ncrisc), try e.c(1));
    try e.save(header, service.header("ended"), try e.c(1));
    try e.ret(0);
}

// The TRISC cores.

/// Waits until NCRISC has set the words of the round that the service counts now.
fn waitTurn(e: *Emit, who: Who, header: Value) Error!void {
    const w = try g.Wait.begin(e);
    const seen = try g.get(e, "turn");
    const want = try e.load(header, service.header("go"));
    try w.until(e, try e.cmp(.eq, seen, want), seen, want, who, .turn);
}

/// The steps of a round. The write comes first, since the next read needs its result.
fn runRoundOf(comptime with_delta: bool, e: *Emit, who: Who, args: u32) Error!void {
    if (with_delta) {
        const lists = try g.If.begin(e, Work.delta);
        if (who == .trisc0) try e.partAt("delta_enter", delta_words.args);
        try e.partAt("delta_steps", delta_words.args);
        if (who == .trisc0) try e.partAt("delta_leave", delta_words.args);
        try lists.end(e);
    }
    const steps = [_]struct { u32, grid.Step, grid.Phase }{
        .{ Work.update, .update, .update }, .{ Work.squares, .squares, .squares }, .{ Work.factor, .factor, .factor },
        .{ Work.norm, .norm, .norm },       .{ Work.down, .down, .down },          .{ Work.low, .low, .low },
        .{ Work.up, .up, .up },
    };
    for (steps) |s| {
        const i = try g.If.begin(e, s[0]);
        try g.setPhase(e, who, s[2]);
        if (with_delta and s[1] == .update and who != .trisc2) {
            const parts = try g.If.begin(e, Work.parts);
            try e.part("update_parts");
            const over = try e.newBlock(0);
            try e.jump(over, &.{});
            e.b = parts.no;
            try e.part("update");
            try e.jump(over, &.{});
            e.b = over;
        } else try e.part(@tagName(s[1]));
        try i.end(e);
    }
    try g.setPhase(e, who, .end);
    try g.setItem(e, "ended", @backingInt(who), try e.c(1));
    // The pack program of the service counts the round itself.
    if (who != .trisc2) try e.save(try e.at(args), service.header("ended") + 4 * @as(i64, @backingInt(who)), try e.c(1));
    try e.fence();
    try e.ret(0);
}

fn deltaEnter(e: *Emit, _: void) Error!void {
    // NCRISC has set the words of the round.
    try e.fence();
    try e.save(e.arg(), @offsetOf(delta.Args, "start"), try e.get(grid.wall));
    try delta.unpackEnter(e, {});
}

/// The rows of Dst for y in parts: BF16 tiles behind the residual, and their sum in FP32.
const part_row = vector.gain_row + 64;
const sum_row = 7 * vector.wide_rows;

comptime {
    std.debug.assert(part_row / 2 + 2 * vector.wide_rows <= sum_row);
}

fn unpackParts(e: *Emit, _: void) Error!void {
    try g.waitInput(e, "here", @backingInt(grid.Stream.y));
    try g.beginStep(e, .update);
    try dst.enter(e, .fp32);
    for (0..grid.row_blocks) |b| {
        try dst.take(e, .free);
        try g.loadResidual(e, @intCast(b));
        try dst.format(e, .bf16);
        try dst.load(e, try g.lowTile(e, b, try g.get(e, "low")), 1, vector.gain_row);
        try dst.load(e, try e.c(@intCast(y_parts_at + b * y_parts * grid.narrow_tile)), y_parts, part_row);
        try dst.format(e, .fp32);
        try dst.give(e, .loaded, .unpacker);
    }
    try dst.leave(e);
    try g.release(e, .y);
    try e.ret(0);
}

/// The sum of the parts, then the words of `vector.update` with it as y.
fn mathParts(e: *Emit, _: void) Error!void {
    const l = try Loop.begin(e, try e.c(grid.row_blocks));
    try dst.take(e, .loaded);
    for (0..vector.places) |place| {
        var s: delta_plan.Sequence = .{};
        const at = vector.placeRow(@intCast(place));
        s.loadNarrow(0, part_row + at);
        for (1..y_parts) |k| {
            s.loadNarrow(1, part_row + 64 * @as(u32, @intCast(k)) + at);
            s.mad(1, 10, 0, 0);
        }
        s.store(0, sum_row + at);
        try hyper.overGroups(e, wordsOf(s));
    }
    for (0..grid.streams) |stream| {
        var s: delta_plan.Sequence = .{};
        s.loadNarrow(1, vector.gain_row + vector.placeRow(@intCast(stream)));
        for (0..vector.places) |place| {
            const at = vector.placeRow(@intCast(place));
            const x = vector.wide_rows * @as(u32, @intCast(stream)) + at;
            s.load(0, x);
            s.load(2, sum_row + at);
            s.mad(1, 2, 0, 0);
            s.store(0, x);
        }
        try hyper.overGroups(e, wordsOf(s));
    }
    try dst.give(e, .full, .math);
    try l.end(e);
    try e.ret(0);
}

fn wordsOf(s: delta_plan.Sequence) vector.Words {
    var w: vector.Words = .{ .len = s.len };
    @memcpy(w.items[0..s.len], s.items[0..s.len]);
    return w;
}

fn unpackRound(e: *Emit, p: service.Plan) Error!void {
    try unpackRoundOf(false, e, p);
}

fn unpackRoundDelta(e: *Emit, p: service.Plan) Error!void {
    try unpackRoundOf(true, e, p);
}

fn unpackRoundOf(comptime with_delta: bool, e: *Emit, p: service.Plan) Error!void {
    try endOther(e, p.o.args, service.header("ended") + 4, p.o.done);
    try waitTurn(e, .trisc0, try e.at(p.o.args));
    try shared.prepare(e);
    try shared.unpackSetupFormat(e, 1, true, .bfp8, .z);
    try e.drain(config.tensix_sync);
    try runRoundOf(with_delta, e, .trisc0, p.o.args);
}

fn mathRound(e: *Emit, p: service.Plan) Error!void {
    try mathRoundOf(false, e, p);
}

fn mathRoundDelta(e: *Emit, p: service.Plan) Error!void {
    try mathRoundOf(true, e, p);
}

fn mathRoundOf(comptime with_delta: bool, e: *Emit, p: service.Plan) Error!void {
    try endOther(e, p.o.args, service.header("ended") + 8, p.o.done);
    try waitTurn(e, .trisc1, try e.at(p.o.args));
    try e.part("begin");
    try runRoundOf(with_delta, e, .trisc1, p.o.args);
}

fn packRound(e: *Emit, p: service.Plan) Error!void {
    try packRoundOf(false, e, p);
}

fn packRoundDelta(e: *Emit, p: service.Plan) Error!void {
    try packRoundOf(true, e, p);
}

fn packRoundOf(comptime with_delta: bool, e: *Emit, p: service.Plan) Error!void {
    try endOther(e, p.o.args, null, p.o.done);
    try waitTurn(e, .trisc2, try e.at(p.o.args));
    try e.part("begin");
    try runRoundOf(with_delta, e, .trisc2, p.o.args);
}

// BRISC.

/// Clock cycles between two looks for a round. A look reads tile memory, which a round of the
/// service needs for itself.
const idle_cycles = 256;

fn writerMain(e: *Emit, _: void) Error!void {
    try writerMainOf(false, e);
}

fn writerMainDelta(e: *Emit, _: void) Error!void {
    try writerMainOf(true, e);
}

fn writerMainOf(comptime with_delta: bool, e: *Emit) Error!void {
    const idle = try e.newBlock(1);
    const spin = try e.newBlock(0);
    const look = try e.newBlock(0);
    const changed = try e.newBlock(0);
    const work = try e.newBlock(0);
    const last = try e.newBlock(0);
    try e.jump(idle, &.{try e.c(0)});

    e.b = idle;
    const done = e.param(idle, 0);
    const since = try e.get(grid.wall);
    try e.jump(spin, &.{});
    e.b = spin;
    try e.branch(try e.cmp(.lt, try e.op(.sub, try e.get(grid.wall), since), try e.c(idle_cycles)), spin, &.{}, look, &.{});
    e.b = look;
    try e.fence();
    const turn = try g.get(e, "turn");
    const again = try shared.hop(e, idle, &.{done});
    try e.branch(try e.cmp(.eq, turn, done), again, &.{}, changed, &.{});
    e.b = changed;
    try e.branch(try e.cmp(.eq, turn, try e.c(stop_turn)), last, &.{}, work, &.{});

    e.b = work;
    try g.setPhase(e, .brisc, .setup);
    try e.part("setup");
    const reads = try g.If.begin(e, Work.read);
    const root = try e.newBlock(0);
    const leaf = try e.newBlock(0);
    const over = try e.newBlock(0);
    try e.branch(try e.cmp(.ne, try e.op(.bit_and, try g.get(e, "work"), try e.c(Work.root_low)), try e.c(0)), root, &.{}, leaf, &.{});
    e.b = root;
    for ([_][]const u8{ "root_begin", "root_factors", "root_low" }) |name| try e.part(name);
    try e.store(niu + 0x60, 1 << queue.cast_id);
    try e.jump(over, &.{});
    e.b = leaf;
    for ([_][]const u8{ "begin", "sums", "partial", "low_here" }) |name| try e.part(name);
    try e.jump(over, &.{});
    e.b = over;
    try reads.end(e);
    if (with_delta) {
        const lists = try g.If.begin(e, Work.delta);
        try e.partAt("delta_moves", delta_words.args);
        try lists.end(e);
    }
    try e.part("to_host");
    try g.setPhase(e, .brisc, .idle);
    try g.setItem(e, "ended", @backingInt(Who.brisc), try e.c(1));
    try e.fence();
    try e.jump(idle, &.{turn});

    e.b = last;
    try g.setPhase(e, .brisc, .end);
    try e.ret(@backingInt(grid.Code.ok));
}

fn leafLow(e: *Emit, _: void) Error!void {
    const gets = try g.If.begin(e, Work.get_low);
    try g.setPhase(e, .brisc, .up);
    try g.arrived(e, 2);
    try g.stamp(e, .brisc, "got3", 0);
    try gets.end(e);
    try e.ret(0);
}

fn toHost(e: *Emit, from: u32, to: Host, len: u32) Error!void {
    try g.waitFree(e, niu_write, .brisc);
    try e.store(niu_write + 0x00, from);
    try e.storeValue(niu_write + 0x0c, to.lo);
    try e.storeValue(niu_write + 0x10, to.hi);
    try e.store(niu_write + 0x20, len);
    try e.store(niu_write + 0x40, 1);
}

/// x and the residual go to the host.
fn leafToHost(e: *Emit, p: queue.Plan) Error!void {
    try g.waitClosed(e, niu_write, service.write_id, .brisc, .acks);
    try e.store(niu_write + 0x14, service.host_tile);
    try e.store(niu_write + 0x18, host_id << 10);
    try e.store(niu_write + 0x1c, service.write_ctrl);
    const stores = try g.If.begin(e, Work.store);
    try g.setPhase(e, .brisc, .store);
    const writes = try g.If.begin(e, Work.update);
    try g.waitPacked(e, .update);
    try writes.end(e);
    for (0..grid.row_blocks) |b| for (0..hyper.column_bytes / host_chunk) |i| {
        const skip: u32 = @intCast(i * host_chunk);
        const from: u32 = @intCast(map.residual + b * hyper.column_bytes);
        try toHost(e, from + skip, try hostAddress(e, p, "store", b, skip), host_chunk);
    };
    try stores.end(e);
    const outs = try g.If.begin(e, Work.write_x);
    try g.waitPacked(e, .up);
    try g.setPhase(e, .brisc, .write_x);
    for (0..grid.row_blocks) |b| {
        try toHost(e, @intCast(map.x + b * grid.narrow_tile), try hostAddress(e, p, "x", b, 0), grid.narrow_tile);
    }
    try g.stamp(e, .brisc, "out", 0);
    try outs.end(e);
    try g.waitClosed(e, niu_write, host_id, .brisc, .host_write);
    try g.stamp(e, .brisc, "end", 0);
    try e.ret(0);
}
