//! Tests of the programs that take their rounds from a ring in host memory, see queue.zig. A
//! world holds the host memory, the network and several tiles. Each tile has the four cores of
//! the images and the models of the weights and the coprocessor threads of machine.zig and
//! matrix.zig. The host of the test follows the rules of the head of queue.zig. Every check fails
//! the run. The first tile is the feeder, it has no jobs.

const std = @import("std");
const queue = @import("../queue.zig");
const service = @import("../service.zig");
const expert = @import("../expert.zig");
const matrix = @import("../matrix.zig");
const sim = @import("sim.zig");
const elf = @import("elf.zig");
const machine = @import("machine.zig");
const mt = @import("matrix.zig");
const svc = @import("service.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Sim = sim.Sim;
const Error = sim.Error;
const Allocator = std.mem.Allocator;
const Header = service.Header;
const Kind = service.Kind;
const Order = machine.Machine.Order;
const Sched = svc.Harness.Sched;
const firmware_image = @import("../../riscv64/firmware.zig").Image;

const Size = struct { latent: u32, hidden: u32 };
const full: Size = .{ .latent = 768, .hidden = 4096 };
const mid: Size = .{ .latent = 768, .hidden = 512 };
const small: Size = .{ .latent = 384, .hidden = 512 };
const tiny: Size = .{ .latent = 128, .hidden = 384 };

const area_max: u32 = 0x2_0000;
const landing_max: u32 = 0x4000;

fn qoptions(size: Size) queue.Options {
    const s = svc.options(.{ .latent = size.latent, .hidden = size.hidden });
    const hidden_end = s.hidden_at + size.hidden / 32 * 2048;
    const landing = std.mem.alignForward(u32, hidden_end, 0x1000);
    return .{
        .service = s,
        .block = 0x32000,
        .landing = landing,
        .landing_bytes = landing_max,
        .input = landing + landing_max,
        .area_bytes = area_max,
    };
}

fn resultsAt(o: queue.Options) u32 {
    return o.input + 2 * o.area_bytes;
}

// Host memory: the ring, two input buffers, two result buffers and the flag lines. The first
// result row of the first worker sits just before the line of 2^32 bytes.
const host_base: u64 = 0x3_ffe0_0000;
const host_size: u32 = 0xd9_0000;
const ring_off: u32 = 0;
const input_off: u32 = 0x4_0000;
const input_stride: u32 = 0x7_8000;
const result_off: u32 = 0x20_0000 - 0x400 - 0x8_0000;
const result_stride: u32 = 0x40_0000;
const result_tile: u32 = 0x8_0000;
const flags_off: u32 = 0x98_0000;
// The own inputs of a round, one buffer for each parity of the round number.
const own_off: u32 = 0x99_0000;
const own_stride: u32 = 0x20_0000;
const poison: u8 = 0xaa;
const bit60: u32 = 0x1000_0000;

const coords4 = [_][2]u32{ .{ 14, 11 }, .{ 3, 4 }, .{ 12, 7 }, .{ 14, 2 } };
const coords7 = [_][2]u32{ .{ 14, 11 }, .{ 3, 4 }, .{ 12, 7 }, .{ 14, 2 }, .{ 7, 11 }, .{ 10, 2 }, .{ 14, 10 } };

const Config = struct {
    size: Size,
    coords: []const [2]u32 = &coords4,
    seed: u64 = 1,
    timing: machine.Timing = .{},
    net: svc.Net = .{},
    slots: u32 = 4,
    /// The most rounds that the host has open.
    open: u32 = 2,
    /// The most steps before the doorbell of a tile has the value.
    bell: u32 = 60,
    /// The chance in 1000 steps that the host puts the next round in the ring.
    gap: u32 = 200,
    /// More steps for the reads of records, for the read of the input and for the multicasts.
    slow_record: u32 = 0,
    slow_input: u32 = 0,
    slow_cast: u32 = 0,
    slow_own: u32 = 0,
    /// The most steps before a read of an own input starts to write L1. The default is the time of the other reads.
    own_delay: ?u32 = null,
    /// BFP4 weights and silu(gate) * up in the expert program.
    gated: bool = false,
    quiet: bool = false,
    hide_loads: bool = false,
    /// How fast each tile runs, in percent of the steps, and how many steps it waits at the start.
    pace: []const u32 = &.{},
    late: []const u64 = &.{},
    /// The cores of each tile that do not run until `thaw` steps.
    frozen: []const u8 = &.{},
    thaw: u64 = 0,
    layout: queue.Layout = .{ .jobs = 4, .entries = 128 },
    limit: u64 = 400_000_000,
    /// The host does not wait for the flags of the round before. This breaks the rule for the
    /// credit of the input areas.
    ignore_credit: bool = false,
};

const Active = enum { none, expert, matrix, stop };
const Phase = enum { idle, resetting, running };

const Expected = struct {
    address: u64,
    tiles: u32,
    job: u32,
    first: u32,
    count: u32,
    /// The bytes that the host must hold.
    bytes: []const u8,
    /// For each 64 bytes: zero, sent, landed, acknowledged.
    units: []u8,
};

const Write = struct {
    live: bool = false,
    flag: bool = false,
    src: u32 = 0,
    len: u32 = 0,
    address: u64 = 0,
    expect: u32 = 0,
    unit: u32 = 0,
    stage: enum { queued, read, landed } = .queued,
    wait: u32 = 0,
    data: [service.slot_bytes]u8 = undefined,
};

const ReadOp = struct {
    live: bool = false,
    id: u32 = 0,
    address: u64 = 0,
    dest: u32 = 0,
    len: u32 = 0,
    done: u32 = 0,
    wait: u32 = 0,
    seq: u32 = 0,
};

const CastOp = struct {
    live: bool = false,
    rect: u32 = 0,
    src: u32 = 0,
    dest: u32 = 0,
    len: u32 = 0,
    wait: u32 = 0,
    seq: u32 = 0,
    word: bool = false,
};

const MoveOp = struct {
    live: bool = false,
    src: u32 = 0,
    dst: u32 = 0,
    len: u32 = 0,
    wait: u32 = 0,
};

const Delivery = struct {
    from: u32,
    to: u32,
    dest: u32,
    data: []u8,
    done: u32 = 0,
    landed: bool = false,
    wait: u32,
    seq: u32,
    word: bool,
};

const Bell = struct { tile: u32, value: u32, due: u64 };

/// What the host knows about the work of one tile in one round.
const OwnJob = struct {
    /// Zero for a job with the shared input.
    tiles: u32 = 0,
    /// The place in the own buffer of the round, in tiles.
    offset: u32 = 0,
    xid: u32 = 0,
};

/// A place that the tile fills with x tiles from the rows of the input.
const SpreadBlock = struct { x: u32, tiles: u32, xid: u32, first: u32 };

/// What the host knows about the row form of one tile and one round. `seen` marks the words of the
/// blocks that the tile has written, 512 for each tile.
const FormPrep = struct {
    tile_bytes: u32,
    rows: u32,
    blocks: []SpreadBlock,
    seen: []bool,
    filled: bool = false,
};

/// The rows of an input and the places of the x tiles in them, for each name of x. `tiles` is the
/// count of input tiles.
const FormInfo = struct {
    rows: u32,
    tiles: u32,
    /// The bytes of a row of the input of expert jobs, which have the rows one after the other.
    row_bytes: u32 = 0,
    first: [16]u32,
    size: [16]u32,
};

/// The input as rows. `rows` is the number of rows. The x tiles of the name `xid` are the input
/// tiles from `first[xid]` on. The host stores each input tile as the rows of its four faces.
const Form = struct {
    rows: u32,
    first: [16]u32 = @splat(0),
};

const TilePrep = struct {
    kind: Kind,
    jobs: u32,
    entries: u32,
    record: []u8,
    job_words: []u32,
    count_words: []u32,
    entry_words: []u32,
    experts: []machine.Job,
    matrices: []mt.Job,
    rows: []Expected,
    own: []const OwnJob,
    own_words: []const u32,
    own_data: []const u8,
    own_base: u64,
    form: ?*FormPrep = null,
};

const RoundPrep = struct {
    kind: Kind,
    input: []u8,
    own_data: []u8,
    tiles: []TilePrep,
};

/// The work of one tile in one round, for the expert kind a list of experts, for the matrix kind
/// a list of specs, and the rows that each job returns.
const TileRound = struct {
    experts: []const u32 = &.{},
    specs: []const mt.Spec = &.{},
    rows: []const u32 = &.{},
    /// For each spec, whether the job brings its own input. Jobs without an entry use the shared input.
    own: []const bool = &.{},

    fn isOwn(w: TileRound, j: usize) bool {
        return j < w.own.len and w.own[j];
    }
};

/// One round. Every tile after the feeder gets the same work.
const Round = struct {
    kind: Kind,
    work: TileRound = .{},
    form: ?Form = null,
    /// Expert jobs whose tile reads the blocks of rows of its only job from host memory. `form`
    /// gives the count of rows, and `work.rows` of the job is the same count.
    gather: bool = false,
};

fn gatherRound(experts: []const u32, rows: []const u32) Round {
    return .{ .kind = .expert, .work = .{ .experts = experts, .rows = rows }, .form = .{ .rows = rows[0] }, .gather = true };
}

fn exRound(experts: []const u32, rows: []const u32) Round {
    return .{ .kind = .expert, .work = .{ .experts = experts, .rows = rows } };
}

fn mxRound(specs: []const mt.Spec, rows: []const u32) Round {
    return .{ .kind = .matrix, .work = .{ .specs = specs, .rows = rows } };
}

fn rowRound(r: Round, form: Form) Round {
    var out = r;
    out.form = form;
    return out;
}

fn mxOwn(specs: []const mt.Spec, own: []const bool, rows: []const u32) Round {
    return .{ .kind = .matrix, .work = .{ .specs = specs, .rows = rows, .own = own } };
}

const one_expert = [4][1]u32{ .{0}, .{1}, .{2}, .{3} };
const one_row = [1]u32{1};
const row_pairs = [5][2]u32{ .{ 0, 4 }, .{ 1, 3 }, .{ 2, 2 }, .{ 3, 1 }, .{ 4, 0 } };

fn inArea(address: u32, lo: u32, size: u32) bool {
    return address -% lo < size;
}

const Stats = struct {
    ticks: u64 = 0,
    rounds: u32 = 0,
    data_writes: u32 = 0,
    flag_writes: u32 = 0,
    overlapped: u32 = 0,
    casts: u32 = 0,
    record_reads: u32 = 0,
    input_reads: u32 = 0,
    /// Doorbell values that went to a tile that was two rounds behind.
    jumps: u32 = 0,
    /// Rounds that started with the next round already in the landing buffer.
    prefetched: u32 = 0,
    own_reads: u32 = 0,
    /// Own inputs that landed when all weights of their job were in L1, and while some were not.
    own_after_weights: u32 = 0,
    own_before_weights: u32 = 0,
    /// Rounds of tiles that started with their x tiles written from rows.
    spread_rounds: u32 = 0,
    spread_words: u32 = 0,
    /// The moves of the network interface of the tiles.
    moves: u32 = 0,
    /// Rounds that the host posted while the round before was still open.
    two_open: u32 = 0,
};

/// The row of a tile that holds word `n`: a face has 16 rows of 8 words, and two faces make a
/// band of 16 rows.
fn rowOf(n: u32) u32 {
    return n / 128 / 2 * 16 + n % 128 / 8;
}

const Tile = struct {
    w: *World,
    index: u32,
    x: u32,
    y: u32,
    node: u32,
    port: u32,
    o: queue.Options,
    l1: []u8,
    sims: [4]Sim,
    cpus: [4]sim.Cpu,
    ex: *machine.Machine,
    mx: *mt.Model,
    sched: Sched,
    pace: u32 = 100,
    late: u64 = 0,
    frozen: u8 = 0,
    active: Active = .none,
    phase: Phase = .idle,
    /// The initiators 1 to 3: the results to the host, the reads from the host, the multicasts.
    regs: [4][12]u32 = @splat(@splat(0)),
    busy: [4]u32 = @splat(0),
    wr_acks: u32 = 0,
    outstanding: [16]u32 = @splat(0),
    writes: [16]Write = @splat(.{}),
    reads: [4]ReadOp = @splat(.{}),
    casts: [4]CastOp = @splat(.{}),
    moves: [64]MoveOp = @splat(.{}),
    /// The last word that the core stored for the network to read and did not read back.
    dirty: ?u32 = null,
    round: u32 = 0,
    prep: ?*TilePrep = null,
    last_landed: u32 = 0,
    sent_data: u32 = 0,
    ended_seen: [3]bool = @splat(false),
    done_writes: u32 = 0,
    /// The acknowledgements that the multicasts of the tile still wait for, and the data casts
    /// that it started for the input that it feeds.
    acks_open: u32 = 0,
    /// The part of `acks_open` that belongs to the multicasts of the input data.
    data_open: u32 = 0,
    data_casts: u32 = 0,
    feed_seq: u32 = 0,
    record_reads: u32 = 0,
    /// The own inputs of the running round that were started and that landed, the bytes of the
    /// reads since the last time that every open read had landed, and the jobs that are ready.
    own_started: [service.max_jobs]bool = @splat(false),
    own_landed: [service.max_jobs]bool = @splat(false),
    own_open_bytes: u32 = 0,
    own_ready: u32 = 0,

    fn create(w: *World, index: u32, x: u32, y: u32) !*Tile {
        const allocator = w.allocator;
        const t = try allocator.create(Tile);
        errdefer allocator.destroy(t);
        const o = w.o;
        const l1 = try allocator.alloc(u8, sim.l1_size);
        errdefer allocator.free(l1);
        @memset(l1, 0);
        const empty: firmware_image = .{ .entry = 0, .segments = &.{} };
        const node = x | y << 6;
        const port = index % 3;
        const ex = try machine.Machine.init(allocator, .{
            .o = service.expertOptions(o.service),
            .jobs = &.{},
            .port = port,
            .seed = w.c.seed + index,
            .timing = w.c.timing,
            .quiet = w.c.quiet,
            .l1 = l1,
            .node = node,
        }, .{ .reader = empty, .unpack = empty, .math = empty, .pack = empty });
        errdefer ex.deinit();
        const mx = try mt.Model.init(allocator, .{
            .o = matrixOptions(o.service),
            .port = port,
            .seed = w.c.seed + index,
            .timing = w.c.timing,
            .quiet = w.c.quiet,
            .l1 = l1,
            .node = node,
        }, .{ .reader = empty, .unpack = empty, .math = empty, .pack = empty });
        errdefer mx.deinit();
        t.* = .{
            .w = w,
            .index = index,
            .x = x,
            .y = y,
            .node = node,
            .port = port,
            .o = o,
            .l1 = l1,
            .sims = undefined,
            .cpus = undefined,
            .ex = ex,
            .mx = mx,
            .sched = Sched.init(.{ .random = .{ .seed = w.c.seed * 31 + index, .run = 1 + (index * 7 + 3) % 17 } }),
        };
        mx.gate = .{ .ctx = t, .check = gateCheck };
        if (index < w.c.pace.len) t.pace = w.c.pace[index];
        if (index < w.c.late.len) t.late = w.c.late[index];
        if (index < w.c.frozen.len) t.frozen = w.c.frozen[index];
        var n: usize = 0;
        errdefer for (t.sims[0..n]) |*s| s.deinit();
        for (&t.sims, 0..) |*s, i| {
            s.* = try Sim.initShared(allocator, l1);
            s.max_steps = std.math.maxInt(u64);
            s.bus = .{ .ctx = t, .id = @intCast(i), .load = busLoad, .store = busStore, .watch = busWatch, .watch_load = watchLoad };
            n += 1;
        }
        const images = [_]firmware_image{ w.images.reader, w.images.unpack, w.images.math, w.images.pack };
        for (images, 0..) |image, i| {
            for (image.segments) |seg| @memcpy(l1[seg.address..][0..seg.bytes.len], seg.bytes);
            t.cpus[i] = .{ .pc = image.entry };
        }
        return t;
    }

    fn deinit(t: *Tile) void {
        const allocator = t.w.allocator;
        for (&t.sims) |*s| s.deinit();
        t.ex.deinit();
        t.mx.deinit();
        allocator.free(t.l1);
        allocator.destroy(t);
    }

    fn isFeeder(t: *const Tile) bool {
        return t.index == 0;
    }

    fn fail(t: *const Tile, comptime fmt: []const u8, args: anytype) Error {
        return t.w.fail("tile {d}: " ++ fmt, .{t.index} ++ args);
    }

    fn write32(t: *Tile, address: u32, v: u32) void {
        std.mem.writeInt(u32, t.l1[address..][0..4], v, .little);
    }

    fn read32(t: *const Tile, address: u32) u32 {
        return std.mem.readInt(u32, t.l1[address..][0..4], .little);
    }

    fn head(t: *const Tile, comptime name: []const u8) u32 {
        return t.read32(t.o.service.args + @offsetOf(Header, name));
    }

    fn blockWord(t: *const Tile, comptime name: []const u8) u32 {
        return t.read32(t.o.block + @offsetOf(queue.Block, name));
    }

    fn stateWord(t: *const Tile, comptime name: []const u8) u32 {
        return t.read32(t.o.block + @offsetOf(queue.Block, "state") + @offsetOf(queue.State, name));
    }

    fn areaAt(t: *const Tile, seq: u32) u32 {
        return t.o.input + ((seq - 1) & 1) * t.o.area_bytes;
    }

    fn rand(t: *Tile, max: u32) u32 {
        return t.w.rand(max);
    }

    fn flagAddress(t: *const Tile) u64 {
        return host_base + flags_off + 64 * @as(u64, t.index);
    }

    fn advanceMachine(t: *Tile) !void {
        switch (t.active) {
            .expert => try t.ex.advance(),
            .matrix => try t.mx.advance(),
            else => {},
        }
    }

    fn step(t: *Tile, core: u8) !void {
        const w = t.w;
        t.ex.stats.ticks = w.stats.ticks;
        t.mx.stats.ticks = w.stats.ticks;
        try t.sims[core].tick(&t.cpus[core]);
        for (0..w.c.timing.rate) |_| try t.advanceMachine();
    }

    fn allDone(t: *const Tile) bool {
        for (t.cpus) |c| if (!c.done) return false;
        return true;
    }

    // The bus of a core.

    fn self(ctx: *anyopaque) *Tile {
        return @ptrCast(@alignCast(ctx));
    }

    fn busLoad(ctx: *anyopaque, id: u8, address: u32) Error!u32 {
        const t = self(ctx);
        if (id != 0 and t.phase != .running) return t.fail("core {d} reads {x} outside a round", .{ id, address });
        if (sim.niu_window.contains(address)) {
            if (id != 0) return t.fail("core {d} reads the network interface", .{id});
            const off = address - sim.niu_window.base;
            if (off == 0x148) return t.node | 0xab_c000;
            if (off == 0x204) return t.wr_acks;
            if (off >= 0x240 and off < 0x280 and off % 4 == 0 and (off - 0x240) / 4 >= 8) return t.outstanding[(off - 0x240) / 4];
            if (off >= 0x800 and off < 0x2000 and off % 0x800 < 0x100) return t.niuLoad(off / 0x800, off % 0x800);
        }
        return switch (t.active) {
            .expert => machine.Machine.busLoad(t.ex, id, address),
            .matrix => mt.Model.busLoad(t.mx, id, address),
            else => t.fail("core {d} reads {x} outside a round", .{ id, address }),
        };
    }

    fn busStore(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const t = self(ctx);
        if (id != 0 and t.phase != .running) return t.fail("core {d} writes {x} outside a round", .{ id, address });
        if (sim.niu_window.contains(address)) {
            if (id != 0) return t.fail("core {d} writes the network interface", .{id});
            const off = address - sim.niu_window.base;
            if (off >= 0x800 and off < 0x2000 and off % 0x800 < 0x100) return t.niuStore(off / 0x800, off % 0x800, v);
            if (off == 0x60 and v >> 8 != 0) {
                for (8..16) |i| if (v >> @intCast(i) & 1 != 0) {
                    if (i == queue.cast_id and t.acks_open != 0) return t.fail("counters cleared with open requests", .{});
                    t.outstanding[i] = 0;
                };
                if (v & 0xff == 0) return;
                return switch (t.active) {
                    .expert => machine.Machine.busStore(t.ex, id, address, v & 0xff),
                    .matrix => mt.Model.busStore(t.mx, id, address, v & 0xff),
                    else => t.fail("core {d} clears counters outside a round", .{id}),
                };
            }
        }
        return switch (t.active) {
            .expert => machine.Machine.busStore(t.ex, id, address, v),
            .matrix => mt.Model.busStore(t.mx, id, address, v),
            else => t.fail("core {d} writes {x} outside a round", .{ id, address }),
        };
    }

    fn watchLoad(ctx: *anyopaque, id: u8, address: u32) Error!void {
        const t = self(ctx);
        if (t.w.c.hide_loads) return;
        if (id == 0 and t.dirty == address) t.dirty = null;
    }

    fn busWatch(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const t = self(ctx);
        if (address >= sim.local_base) return;
        const o = t.o;
        const s = o.service;
        if (inArea(address, s.staging, service.staging_bytes)) {
            if (id != 0) return t.fail("core {d} stores into the buffer at {x}", .{ id, address });
            t.dirty = address;
            return;
        }
        if (inArea(address, o.block, @sizeOf(queue.Block))) return t.watchBlock(id, address - o.block, v);
        if (id == 0 and t.phase == .idle and try t.spreadStore(address, v)) return;
        if (inArea(address, o.landing, o.landing_bytes) or inArea(address, o.input, 2 * o.area_bytes)) {
            return t.fail("core {d} stores into the landing buffer or an input area at {x}", .{ id, address });
        }
        if (address == s.done) {
            if (id != 3 or v != 1 or t.active != .stop) return t.fail("done written by core {d} with {d}", .{ id, v });
            t.done_writes += 1;
            for (t.ended_seen) |e| if (!e) return t.fail("done before every core is at its end", .{});
            return;
        }
        const rel = address -% s.args;
        if (rel < service.args_bytes) {
            if (try t.watchArgs(id, rel, v)) return;
        }
        return switch (t.active) {
            .expert => machine.Machine.busWatch(t.ex, id, address, v),
            .matrix => mt.Model.busWatch(t.mx, id, address, v),
            else => t.fail("core {d} stores at {x} outside a round", .{ id, address }),
        };
    }

    /// A store of the reader between two rounds. When it goes to an x tile of the next round with
    /// rows, it must give the value that the tile form has, and no row that the round lacks.
    fn spreadStore(t: *Tile, address: u32, v: u32) Error!bool {
        if (t.round >= t.w.preps.len) return false;
        const p = &t.w.preps[t.round].tiles[t.index];
        const f = p.form orelse return false;
        var base: usize = 0;
        for (f.blocks) |b| {
            defer base += b.tiles * 512;
            if (address < b.x or address >= b.x + b.tiles * 2048) continue;
            const rel = (address - b.x) / 4;
            if (address % 4 != 0) return t.fail("the store at {x} is not aligned", .{address});
            const k = rel / 512;
            const n = rel % 512;
            if (rowOf(n) >= f.rows) return t.fail("the store at {x} is in row {d} and the round has {d} rows", .{ address, rowOf(n), f.rows });
            const want = machine.tileWord(1, b.xid, k, n);
            if (v != want) return t.fail("x tile {d} of name {d} gets {x} at word {d}, not {x}", .{ k, b.xid, v, n, want });
            if (f.seen[base + rel]) return t.fail("the word {x} is written twice", .{address});
            f.seen[base + rel] = true;
            t.w.stats.spread_words += 1;
            return true;
        }
        return false;
    }

    /// The unpackers are about to read tile `k` of the x tiles of job `j`.
    fn gateCheck(ctx: *anyopaque, j: u32, k: u32) Error!void {
        const t = self(ctx);
        const p = t.prep.?;
        if (j < p.own.len and p.own[j].tiles != 0 and !t.own_landed[j]) return t.fail("tile {d} of job {d} is unpacked before its own input has landed", .{ k, j });
    }

    fn watchBlock(t: *Tile, id: u8, rel: u32, v: u32) Error!void {
        if (id != 0) return t.fail("core {d} stores into the queue block", .{id});
        const B = queue.Block;
        const st = @offsetOf(B, "state");
        if (rel >= @offsetOf(B, "own")) {
            const n = (rel - @offsetOf(B, "own")) / 4;
            const p = try t.upcoming(id, rel);
            if (n >= p.own_words.len) return t.fail("the own table gets a word {d}, the round has {d}", .{ n, p.own_words.len });
            if (v != p.own_words[n]) return t.fail("own table word {d} is {x}, not {x}", .{ n, v, p.own_words[n] });
            return;
        }
        if (rel >= st) {
            const word = rel - st;
            if (word >= @offsetOf(queue.State, "own_ready") and word < @offsetOf(queue.State, "phase")) return t.watchOwn(word, v);
            if (word == @offsetOf(queue.State, "ran") and v != t.round + 1) return t.fail("ran is {d} in round {d}", .{ v, t.round });
            if ((word == @offsetOf(queue.State, "landed") and v != 0) or word == @offsetOf(queue.State, "fetched")) {
                if (v != t.record_reads) return t.fail("a state word gets {d} and the tile has started {d} reads of records", .{ v, t.record_reads });
            }
            return;
        }
        if (rel == @offsetOf(B, "input") and t.isFeeder()) {
            const seq = t.round + 1;
            if (v != seq) return t.fail("the number of the input is {d}, the feeder is at round {d}", .{ v, seq });
            const bytes = t.w.preps[seq - 1].input.len;
            if (bytes != 0 and (t.data_casts != 3 or t.data_open != 0 or t.feed_seq != seq)) return t.fail("the number of the input is stored before the data is acknowledged by every tile", .{});
            t.dirty = t.o.block + rel;
            return;
        }
        return t.fail("the core stores into the queue block at {d}", .{rel});
    }

    /// A store of one of the words of the own inputs in the state of the queue. At the copy of a
    /// record they get the values of the next round. During a round they follow the reads.
    fn watchOwn(t: *Tile, word: u32, v: u32) Error!void {
        const S = queue.State;
        if (t.phase == .idle) {
            const p = try t.upcoming(0, word);
            const want: u32 = switch (word) {
                @offsetOf(S, "own_ready") => if (p.own_words.len == 0 or p.form != null) p.jobs else 0,
                @offsetOf(S, "own_count") => if (p.form != null) 0 else @intCast(p.own_words.len),
                @offsetOf(S, "own_base") => @truncate(p.own_base),
                @offsetOf(S, "own_base") + 4 => bit60 | @as(u32, @intCast(p.own_base >> 32)),
                else => 0,
            };
            if (v != want) return t.fail("the own word {d} gets {d} at the copy of the record, not {d}", .{ word, v, want });
            return;
        }
        const p = t.prep.?;
        if (word == @offsetOf(S, "own_ready")) {
            if (v < t.own_ready or v > p.jobs) return t.fail("own_ready goes from {d} to {d} for {d} jobs", .{ t.own_ready, v, p.jobs });
            for (p.own[0..@min(v, p.own.len)], 0..) |o, j| {
                if (o.tiles != 0 and !t.own_landed[j]) return t.fail("own_ready is {d} and the input of job {d} has not landed", .{ v, j });
            }
            if (v >= p.jobs) for (p.own, 0..) |o, j| if (o.tiles != 0 and !t.own_landed[j]) return t.fail("own_ready is {d} and the input of job {d} is not read", .{ v, j });
            t.own_ready = v;
            t.own_open_bytes = 0;
        }
    }

    /// Checks a store into the args area. Returns true when the store is not for the models of
    /// the programs.
    fn watchArgs(t: *Tile, id: u8, rel: u32, v: u32) Error!bool {
        const H = Header;
        const s = t.o.service;
        if (rel < service.jobs_offset) {
            const resets = [_]u32{
                @offsetOf(H, "flag"),
                @offsetOf(H, "produced"),
                @offsetOf(H, "consumed"),
                @offsetOf(H, "hidden_ready"),
                @offsetOf(H, "ended"),
                @offsetOf(H, "ended") + 4,
                @offsetOf(H, "ended") + 8,
                @offsetOf(H, "landed"),
            };
            if (rel == @offsetOf(H, "round")) {
                if (id != 0) return t.fail("round written by core {d}", .{id});
                if (t.phase != .resetting) return t.fail("round written in phase {s}", .{@tagName(t.phase)});
                if (v != t.round + 1) return t.fail("round goes from {d} to {d}", .{ t.round, v });
                for (resets) |r| if (t.read32(s.args + r) != 0) return t.fail("round starts with the counter at {d} not zero", .{r});
                try t.startRound(v);
                return true;
            }
            if (rel == @offsetOf(H, "landed") and t.phase == .running) {
                if (id != 3) return t.fail("landed written by core {d}", .{id});
                if (v != t.last_landed + 1) return t.fail("landed goes from {d} to {d}", .{ t.last_landed, v });
                const have: u32 = switch (t.active) {
                    .expert => t.ex.y_landed,
                    else => t.mx.stats.tiles_landed,
                };
                const need: u32 = switch (t.active) {
                    .expert => s.latent / 32 * v,
                    else => t.mx.p.tiles[v],
                };
                if (have < need) return t.fail("landed {d} with {d} of {d} tiles in L1", .{ v, have, need });
                t.last_landed = v;
                return true;
            }
            if (rel == @offsetOf(H, "finished")) {
                if (id != 3 or t.phase != .running) return t.fail("finished written by core {d} in phase {s}", .{ id, @tagName(t.phase) });
                if (v != t.round) return t.fail("finished is {d} in round {d}", .{ v, t.round });
                for (0..3) |i| if (t.read32(s.args + @offsetOf(H, "ended") + 4 * @as(u32, @intCast(i))) == 0) return t.fail("finished before core {d} ended", .{i});
                return true;
            }
            for (resets) |r| if (rel == r) {
                if (t.phase != .running) {
                    if (id != 0 or v != 0) return t.fail("core {d} stores {d} in a counter before the round starts", .{ id, v });
                    if (t.phase == .idle) try t.firstReset();
                    t.phase = .resetting;
                    return true;
                }
                if (t.active == .stop and rel >= @offsetOf(H, "ended") and rel < @offsetOf(H, "ended") + 12) {
                    const i = (rel - @offsetOf(H, "ended")) / 4;
                    if (id != i or v != 1 or t.ended_seen[i]) return t.fail("ended {d} written by core {d}", .{ i, id });
                    t.ended_seen[i] = true;
                    return true;
                }
                return false;
            };
            if (rel == @offsetOf(H, "kind") or rel == @offsetOf(H, "jobs") or rel == @offsetOf(H, "go")) {
                const p = try t.upcoming(id, rel);
                const want: u32 = if (rel == @offsetOf(H, "kind")) @backingInt(p.kind) else if (rel == @offsetOf(H, "jobs")) p.jobs else t.round + 1;
                if (v != want) return t.fail("header word {d} gets {d}, not {d}", .{ rel, v, want });
                return true;
            }
            return t.fail("core {d} stores into the header word {d} of the host", .{ id, rel });
        }
        if (rel < service.state_offset) {
            const p = try t.upcoming(id, rel);
            const words: []const u32, const base: u32 = if (rel >= service.entries_offset)
                .{ p.entry_words, service.entries_offset }
            else if (rel >= service.counts_offset)
                .{ p.count_words, service.counts_offset }
            else
                .{ p.job_words, service.jobs_offset };
            const n = (rel - base) / 4;
            if (n >= words.len) return t.fail("core stores at {d} of a table that has {d} words", .{ rel, words.len });
            if (v != words[n]) return t.fail("table word {d} at {d} is {x}, not {x}", .{ n, base, v, words[n] });
            return true;
        }
        const off = rel - service.state_offset;
        if (off < @sizeOf(service.Writer)) {
            if (id != 0) return t.fail("core {d} stores into the words of NCRISC", .{id});
            if (off == @offsetOf(service.Writer, "sent")) {
                if (v != 0 and v != t.sent_data) return t.fail("sent is {d} and the host saw {d} writes", .{ v, t.sent_data });
            }
            return true;
        }
        if (off >= @offsetOf(service.Private, "flag") and off < @offsetOf(service.Private, "rounds")) {
            if (id != 0) return t.fail("core {d} stores the flag word", .{id});
            if (v != t.round) return t.fail("the flag word gets {d}, not {d}", .{ v, t.round });
            t.dirty = s.args + rel;
            return true;
        }
        const which = (off - @offsetOf(service.Private, "rounds")) / 64;
        if (id != which + 1) return t.fail("core {d} stores into the private words of core {d}", .{ id, which + 1 });
        if (v != t.round) return t.fail("a TRISC core takes round {d} in round {d}", .{ v, t.round });
        return true;
    }

    /// The work of the round that the tile is about to start, when a core copies its record.
    fn upcoming(t: *Tile, id: u8, rel: u32) Error!*TilePrep {
        if (id != 0) return t.fail("core {d} stores into the tables at {d}", .{ id, rel });
        if (t.phase != .idle) return t.fail("the record is copied in phase {s}", .{@tagName(t.phase)});
        const w = t.w;
        if (t.round >= w.preps.len) return t.fail("the tile starts round {d} and the host made {d}", .{ t.round + 1, w.preps.len });
        const p = &w.preps[t.round].tiles[t.index];
        const seq = t.round + 1;
        if (t.blockWord("doorbell") -% seq >= 0x8000_0000 and t.blockWord("doorbell") != seq) return t.fail("the record of round {d} is copied before the doorbell has it", .{seq});
        if (t.stateWord("landed") != seq or t.record_reads < seq) return t.fail("the record of round {d} is copied before it has landed", .{seq});
        if (!std.mem.eql(u8, t.l1[t.o.landing..][0..p.record.len], p.record)) return t.fail("the landing buffer does not hold the record of round {d}", .{seq});
        if (p.form) |f| if (!f.filled) {
            f.filled = true;
            for (f.blocks) |b| for (0..b.tiles) |k| for (0..512) |n| {
                const word = if (rowOf(@intCast(n)) < f.rows) 0xa5a5_a5a5 else machine.tileWord(1, b.xid, @intCast(k), @intCast(n));
                t.write32(b.x + @as(u32, @intCast(k)) * 2048 + 4 * @as(u32, @intCast(n)), word);
            };
        };
        return p;
    }

    /// The first store of the counters. The cores of the round before must have ended it.
    fn firstReset(t: *Tile) !void {
        if (t.round == 0) return;
        for (1..3) |i| if (t.read32(t.o.service.args + @offsetOf(Header, "ended") + 4 * @as(u32, @intCast(i))) == 0) return t.fail("the counters are reset before core {d} ended the round", .{i});
        if (t.head("finished") != t.round) return t.fail("the counters are reset before TRISC2 ended the round", .{});
    }

    /// The write of `round`: the math may start. The input of the round must be complete.
    fn startRound(t: *Tile, v: u32) !void {
        const w = t.w;
        const p = &w.preps[v - 1].tiles[t.index];
        t.prep = p;
        if (t.head("kind") != @backingInt(p.kind) or t.head("go") != v or t.head("jobs") != p.jobs) return t.fail("round starts with a wrong kind, go or jobs", .{});
        if (p.kind != .stop) {
            if (t.blockWord("input") -% v >= 0x8000_0000 and t.blockWord("input") != v) return t.fail("round {d} starts before the number of its input has arrived", .{v});
            try w.checkInput(t, v);
        }
        if (t.stateWord("landed") != 0) w.stats.prefetched += 1;
        if (p.form) |f| {
            for (f.seen) |s| if (!s) return t.fail("the round starts and an x tile is not complete", .{});
            w.stats.spread_rounds += 1;
        }
        t.own_started = @splat(false);
        t.own_landed = @splat(false);
        t.own_open_bytes = 0;
        t.own_ready = 0;
        for (p.own, p.matrices) |o, j| if (o.tiles != 0) @memset(t.l1[j.x..][0 .. o.tiles * 2048], 0xa5);
        t.last_landed = 0;
        t.sent_data = 0;
        t.ended_seen = @splat(false);
        t.phase = .running;
        switch (p.kind) {
            .expert => {
                try t.ex.setJobs(p.experts);
                t.ex.resetState();
                t.active = .expert;
            },
            .matrix => {
                try t.mx.setJobs(p.matrices);
                t.mx.resetState();
                t.active = .matrix;
            },
            .stop, .hyper => t.active = .stop,
        }
        t.round = v;
    }

    /// The flag of the round is in host memory. The models must be at their end.
    fn endRound(t: *Tile) !void {
        const w = t.w;
        const p = t.prep.?;
        for (0..300) |_| try t.advanceMachine();
        switch (t.active) {
            .expert => try t.ex.finalChecks(false),
            .matrix => try t.mx.finalChecks(false),
            else => return t.fail("a round without a kind", .{}),
        }
        for (p.own, 0..) |o, j| if (o.tiles != 0 and !t.own_landed[j]) return t.fail("the round ends and the own input of job {d} has not landed", .{j});
        if (t.head("landed") != p.jobs) return t.fail("landed is {d} for {d} jobs", .{ t.head("landed"), p.jobs });
        if (t.head("finished") != t.round) return t.fail("finished is {d} in round {d}", .{ t.head("finished"), t.round });
        const writer = t.o.service.args + service.state_offset;
        if (t.read32(writer + @offsetOf(service.Writer, "sent")) != t.sent_data) return t.fail("the program counts {d} writes, the host saw {d}", .{ t.read32(writer + @offsetOf(service.Writer, "sent")), t.sent_data });
        if (t.wr_acks -% t.read32(writer + @offsetOf(service.Writer, "ack_base")) != t.sent_data) return t.fail("{d} acknowledgements for {d} writes", .{ t.wr_acks -% t.read32(writer + @offsetOf(service.Writer, "ack_base")), t.sent_data });
        if (t.isFeeder()) {
            if (w.preps[t.round - 1].input.len != 0 and t.data_casts != 3) return t.fail("the flag lands before the feeder sent the input", .{});
            for (w.tiles) |o| {
                if (o.blockWord("input") -% t.round >= 0x8000_0000 and o.blockWord("input") != t.round) return t.fail("the flag of the feeder lands and tile {d} has not the number of the input", .{o.index});
                try w.checkInput(o, t.round);
            }
        }
        t.active = .none;
        t.phase = .idle;
    }

    // The network interface: the initiators 1 to 3.

    fn niuLoad(t: *Tile, initiator: u32, off: u32) Error!u32 {
        if (off == 0x40) return @intFromBool(t.busy[initiator] > 0);
        return t.fail("the program reads the field {x} of initiator {d}", .{ off, initiator });
    }

    fn niuStore(t: *Tile, initiator: u32, off: u32, v: u32) Error!void {
        if (off <= 0x2c and off % 4 == 0) {
            if (t.busy[initiator] > 0) return t.fail("field {x} written while the start register is busy", .{off});
            t.regs[initiator][off / 4] = v;
        } else if (off == 0x40) {
            if (t.busy[initiator] > 0) return t.fail("start while the start register is busy", .{});
            if (v != 1) return t.fail("start register written with {d}", .{v});
            switch (initiator) {
                1 => try t.startWrite(),
                2 => try t.startRead(),
                else => try t.startCast(),
            }
        } else return t.fail("the program writes the network interface at {x}", .{off});
    }

    fn startWrite(t: *Tile) Error!void {
        const r = t.regs[1];
        const s = t.o.service;
        if (t.phase != .running) return t.fail("a write starts in phase {s}", .{@tagName(t.phase)});
        if (r[7] != service.write_ctrl) return t.fail("write control {x}", .{r[7]});
        if (r[6] != service.write_id << 10) return t.fail("write tag {x}", .{r[6]});
        if (r[5] != service.host_tile) return t.fail("a write goes to the coordinates {x}, not to {x}", .{ r[5], service.host_tile });
        if (r[2] != t.node) return t.fail("the acknowledgement goes to {x}", .{r[2]});
        if (r[1] != 0 or r[9] != 0) return t.fail("target high word {x}, length high {x}", .{ r[1], r[9] });
        if (r[4] & 0xfc00_0000 != bit60) return t.fail("host address bits {x} are not the ones that the driver gives", .{r[4]});
        const address = (@as(u64, r[4] & 0x03ff_ffff) << 32) | r[3];
        var free: ?usize = null;
        for (t.writes, 0..) |q, i| {
            if (!q.live and free == null) free = i;
        }
        if (free == null) return t.fail("more than 16 writes are open", .{});
        if (t.dirty != null) return t.fail("the word {x} was stored and not read back before the send", .{t.dirty.?});
        var q: Write = .{ .live = true, .src = r[0], .len = r[8], .address = address, .wait = t.rand(t.w.c.net.read) };
        const p = t.prep.?;
        if (r[8] == 4 and r[0] == s.args + service.state_offset + @offsetOf(service.Private, "flag")) {
            q.flag = true;
            if (address != t.flagAddress()) return t.fail("the flag goes to {x}, not to {x}", .{ address, t.flagAddress() });
            for (p.rows) |e| for (e.units) |u| if (u != 3) return t.fail("the flag is sent before job {d} rows from {d} are acknowledged", .{ e.job, e.first });
            for (t.writes) |o| if (o.live) return t.fail("the flag is sent with a write open", .{});
            if (t.acks_open != 0) return t.fail("the flag is sent with multicast acknowledgements open", .{});
            t.w.stats.flag_writes += 1;
        } else {
            if (inArea(r[0], s.staging, service.staging_bytes) == false or r[0] % 64 != 0) return t.fail("a write reads {x}, which is not a buffer", .{r[0]});
            if (r[8] == 0 or r[8] % 64 != 0 or r[8] > service.slot_bytes) return t.fail("a write of {d} bytes", .{r[8]});
            if ((r[0] - s.staging) / service.slot_bytes != (r[0] + r[8] - 1 - s.staging) / service.slot_bytes) return t.fail("a write crosses a buffer", .{});
            var found: ?u32 = null;
            for (p.rows, 0..) |e, i| {
                if (address >= e.address and address + r[8] <= e.address + e.bytes.len) found = @intCast(i);
            }
            const i = found orelse return t.fail("a write of {d} bytes goes to {x}, which no row owns", .{ r[8], address });
            const e = p.rows[i];
            if ((address - e.address) % (64 * e.count) != 0 or r[8] % (64 * e.count) != 0) return t.fail("a write starts or ends inside a tile of the range", .{});
            q.expect = i;
            q.unit = @intCast((address - e.address) / 64);
            for (0..r[8] / 64) |u| {
                if (e.units[q.unit + u] != 0) return t.fail("job {d} rows from {d} are written twice", .{ e.job, e.first });
                e.units[q.unit + u] = 1;
            }
            t.sent_data += 1;
            t.w.stats.data_writes += 1;
            const reading = switch (t.active) {
                .expert => t.ex.issued < t.ex.chunk_done.len,
                .matrix => t.mx.issued < t.mx.chunk_done.len,
                else => false,
            };
            if (reading) t.w.stats.overlapped += 1;
        }
        t.writes[free.?] = q;
        t.busy[1] = 1 + t.rand(t.w.c.timing.busy);
    }

    fn startRead(t: *Tile) Error!void {
        const r = t.regs[2];
        const w = t.w;
        if (r[2] != service.host_tile) return t.fail("a read goes to the coordinates {x}", .{r[2]});
        if (r[4] != 0 or r[9] != 0 or r[7] != 0) return t.fail("read fields: return middle {x}, control {x}", .{ r[4], r[7] });
        if (r[5] & 0xfff != t.node) return t.fail("a read returns to {x}", .{r[5]});
        if (r[1] & 0xfc00_0000 != bit60) return t.fail("host address bits {x} are not the ones that the driver gives", .{r[1]});
        const address = (@as(u64, r[1] & 0x03ff_ffff) << 32) | r[0];
        var free: ?usize = null;
        for (t.reads, 0..) |q, i| {
            if (!q.live and free == null) free = i;
        }
        if (free == null) return t.fail("more than 4 reads are open", .{});
        var op: ReadOp = .{ .live = true, .address = address, .dest = r[3], .len = r[8], .wait = t.rand(w.c.timing.read_delay) };
        if (r[6] == queue.record_id << 10) {
            op.id = queue.record_id;
            const seq = t.record_reads + 1;
            op.seq = seq;
            op.wait += t.rand(w.c.slow_record);
            if (seq > w.preps.len) return t.fail("the tile reads the record of round {d}", .{seq});
            if (t.blockWord("doorbell") -% seq >= 0x8000_0000 and t.blockWord("doorbell") != seq) return t.fail("the record of round {d} is read before the doorbell has it", .{seq});
            const lay = w.c.layout;
            const slot = (seq - 1) % w.c.slots;
            const want = host_base + ring_off + @as(u64, slot) * w.slotStride() + @as(u64, t.index) * lay.bytes();
            if (address != want) return t.fail("the record of round {d} is read from {x}, not from {x}", .{ seq, address, want });
            if (r[3] != t.o.landing or r[8] != lay.bytes()) return t.fail("the record goes to {x} with {d} bytes", .{ r[3], r[8] });
            if (t.stateWord("landed") != 0) return t.fail("the landing buffer is read while it holds a record", .{});
            for (t.reads) |q| if (q.live and q.id == queue.record_id) return t.fail("two reads of records are open", .{});
            if (t.dirty != null) return t.fail("the word {x} was stored and not read back", .{t.dirty.?});
            t.record_reads += 1;
            w.stats.record_reads += 1;
        } else if (r[6] == queue.input_id << 10) {
            op.id = queue.input_id;
            if (!t.isFeeder()) return t.fail("a tile that is not the feeder reads the input", .{});
            const seq = t.round + 1;
            op.seq = seq;
            op.wait += t.rand(w.c.slow_input);
            if (seq > w.preps.len) return t.fail("the feeder reads the input of round {d}", .{seq});
            if (t.blockWord("doorbell") -% seq >= 0x8000_0000 and t.blockWord("doorbell") != seq) return t.fail("the input of round {d} is read before the doorbell has it", .{seq});
            const prep = w.preps[seq - 1];
            const want = host_base + input_off + @as(u64, (seq - 1) % 2) * input_stride;
            if (address != want) return t.fail("the input of round {d} is read from {x}, not from {x}", .{ seq, address, want });
            if (r[3] != t.areaAt(seq) or r[8] != prep.input.len) return t.fail("the input goes to {x} with {d} bytes", .{ r[3], r[8] });
            if (t.acks_open != 0) return t.fail("the input is read while multicasts are open", .{});
            t.feed_seq = seq;
            t.data_casts = 0;
            w.stats.input_reads += 1;
        } else if (r[6] == queue.own_id << 10 and t.phase == .idle) {
            // A tile that gathers reads the blocks of rows of its only job before the round starts.
            op.id = queue.own_id;
            op.wait += t.rand(w.c.slow_own);
            if (t.round >= w.preps.len or t.stateWord("landed") != t.round + 1) return t.fail("an own read outside a round has no record", .{});
            const p = &w.preps[t.round].tiles[t.index];
            const f = p.form orelse return t.fail("an own read outside a round and the round has no rows", .{});
            if (p.kind != .expert or p.experts.len != 1 or p.own_words.len != 1) return t.fail("a gather read for {d} jobs of kind {s}", .{ p.experts.len, @tagName(p.kind) });
            if (address != p.own_base or r[3] != p.experts[0].y or r[8] != f.tile_bytes * (p.own_words[0] >> 24)) return t.fail("the gather read is from {x} to {x} with {d} bytes", .{ address, r[3], r[8] });
            op.seq = std.math.maxInt(u32);
            w.stats.own_reads += 1;
        } else if (r[6] == queue.own_id << 10) {
            op.id = queue.own_id;
            if (w.c.own_delay) |d| op.wait = t.rand(d);
            op.wait += t.rand(w.c.slow_own);
            if (t.phase != .running or t.active != .matrix) return t.fail("an own input is read outside a matrix round", .{});
            const p = t.prep.?;
            var found: ?u32 = null;
            for (p.own, p.matrices, 0..) |oj, mj, n| {
                if (oj.tiles != 0 and mj.x == r[3]) found = @intCast(n);
            }
            const i = found orelse return t.fail("an own read goes to {x}, which is the x of no job with an own input", .{r[3]});
            if (t.own_started[i]) return t.fail("the own input of job {d} is read twice", .{i});
            for (p.own[0..i], 0..) |oj, j| if (oj.tiles != 0 and !t.own_started[j]) return t.fail("the own input of job {d} is read before the one of job {d}", .{ i, j });
            const own = p.own[i];
            const want = p.own_base + @as(u64, own.offset) * 2048;
            if (address != want or r[8] != own.tiles * 2048) return t.fail("the own input of job {d} is read from {x} with {d} bytes, not from {x} with {d}", .{ i, address, r[8], want, own.tiles * 2048 });
            if (t.own_open_bytes >= queue.own_batch_bytes) return t.fail("a read of an own input starts with {d} bytes open", .{t.own_open_bytes});
            t.own_open_bytes += r[8];
            t.own_started[i] = true;
            op.seq = i;
            w.stats.own_reads += 1;
        } else return t.fail("a read has the tag {x}", .{r[6]});
        if (r[8] == 0) return t.fail("a read of no bytes", .{});
        if (address < host_base or address + r[8] > host_base + host_size) return t.fail("a read from {x} is outside the memory of the host", .{address});
        t.outstanding[op.id] += (r[8] + queue.packet_bytes - 1) / queue.packet_bytes;
        t.reads[free.?] = op;
        t.busy[2] = 1 + t.rand(w.c.timing.busy);
    }

    fn startCast(t: *Tile) Error!void {
        const r = t.regs[3];
        const w = t.w;
        if (r[7] == service.write_ctrl) return t.startMove();
        if (!t.isFeeder()) return t.fail("a tile that is not the feeder sends a multicast", .{});
        if (r[7] != queue.cast_ctrl) return t.fail("multicast control {x}", .{r[7]});
        if (r[6] != queue.cast_id << 10) return t.fail("multicast tag {x}", .{r[6]});
        if (r[2] != t.node) return t.fail("the acknowledgements go to {x}", .{r[2]});
        if (r[1] != 0 or r[4] != 0 or r[9] != 0 or r[11] != 0) return t.fail("multicast fields {x} {x} {x} {x}", .{ r[1], r[4], r[9], r[11] });
        if (r[0] != r[3]) return t.fail("the multicast reads {x} and writes {x}", .{ r[0], r[3] });
        if (r[8] == 0) return t.fail("a multicast of no bytes", .{});
        if (r[8] > queue.packet_bytes and r[0] % 64 != 0) return t.fail("a split multicast at {x}", .{r[0]});
        if (t.dirty != null) return t.fail("the word {x} was stored and not read back before the send", .{t.dirty.?});
        const rect = r[5];
        if (rect >> 24 != 0) return t.fail("the multicast rectangle {x} has bits above 24", .{rect});
        const ex = rect & 0x3f;
        const ey = rect >> 6 & 0x3f;
        const sx = rect >> 12 & 0x3f;
        const sy = rect >> 18 & 0x3f;
        if (sx > ex or sy > ey) return t.fail("the multicast rectangle has its start above its end", .{});
        if (t.x >= sx and t.x <= ex and t.y >= sy and t.y <= ey) return t.fail("the multicast rectangle holds the tile that sends", .{});
        if (sx <= 9 and ex >= 8) return t.fail("the multicast rectangle holds the columns 8 and 9", .{});
        const seq = t.round + 1;
        if (seq > w.preps.len) return t.fail("the feeder sends for round {d}", .{seq});
        const prep = w.preps[seq - 1];
        var op: CastOp = .{ .live = true, .rect = rect, .src = r[0], .dest = r[3], .len = r[8], .seq = seq, .wait = t.rand(w.c.net.read) };
        var free: ?usize = null;
        for (t.casts, 0..) |q, i| {
            if (!q.live and free == null) free = i;
        }
        if (free == null) return t.fail("more than 4 multicasts are open", .{});
        if (r[8] == 4 and r[3] == t.o.block + @offsetOf(queue.Block, "input")) {
            op.word = true;
            if (prep.input.len != 0 and (t.data_casts != 3 or t.data_open != 0)) return t.fail("the number of the input goes out before the data is acknowledged", .{});
        } else {
            if (r[3] != t.areaAt(seq) or r[8] != prep.input.len) return t.fail("the data multicast goes to {x} with {d} bytes", .{ r[3], r[8] });
            if (t.feed_seq != seq) return t.fail("data goes out before the input is read", .{});
            t.data_casts += 1;
        }
        var n: u32 = 0;
        for (w.tiles) |o| {
            if (o != t and o.x >= sx and o.x <= ex and o.y >= sy and o.y <= ey) n += 1;
        }
        const packets = (r[8] + queue.packet_bytes - 1) / queue.packet_bytes;
        t.acks_open += packets * n;
        if (!op.word) t.data_open += packets * n;
        t.outstanding[queue.cast_id] +%= packets;
        t.casts[free.?] = op;
        t.busy[3] = 1 + t.rand(w.c.timing.busy);
        w.stats.casts += 1;
    }

    fn advance(t: *Tile) Error!void {
        for (&t.busy) |*b| if (b.* > 0) {
            b.* -= 1;
        };
        try t.advanceWrites();
        try t.advanceReads();
        try t.advanceCasts();
        try t.advanceMoves();
    }

    fn advanceWrites(t: *Tile) Error!void {
        const w = t.w;
        for (&t.writes) |*q| {
            if (!q.live) continue;
            if (q.wait > 0) {
                q.wait -= 1;
                continue;
            }
            const p = t.prep.?;
            switch (q.stage) {
                .queued => {
                    @memcpy(q.data[0..q.len], t.l1[q.src..][0..q.len]);
                    if (q.flag) {
                        if (std.mem.readInt(u32, q.data[0..4], .little) != t.round) return t.fail("the flag write reads {d}, not {d}", .{ std.mem.readInt(u32, q.data[0..4], .little), t.round });
                    } else {
                        const e = p.rows[q.expect];
                        for (0..q.len) |i| {
                            const want = e.bytes[q.unit * 64 + i];
                            if (q.data[i] != want) return t.fail("job {d} rows from {d} byte {d} is {x} when the network reads it, not {x}", .{ e.job, e.first, q.unit * 64 + i, q.data[i], want });
                        }
                    }
                    q.stage = .read;
                    q.wait = t.rand(w.c.net.land);
                },
                .read => {
                    if (q.address < host_base or q.address + q.len > host_base + host_size) return t.fail("a write goes to {x}, outside the memory of the host", .{q.address});
                    @memcpy(w.host[@intCast(q.address - host_base)..][0..q.len], q.data[0..q.len]);
                    if (!q.flag) for (0..q.len / 64) |u| {
                        p.rows[q.expect].units[q.unit + u] = 2;
                    };
                    q.stage = .landed;
                    q.wait = t.rand(w.c.net.ack);
                    if (q.flag) try t.endRound();
                },
                .landed => {
                    t.wr_acks +%= 1;
                    if (!q.flag) for (0..q.len / 64) |u| {
                        p.rows[q.expect].units[q.unit + u] = 3;
                    };
                    q.live = false;
                },
            }
        }
    }

    fn advanceReads(t: *Tile) Error!void {
        const w = t.w;
        for (&t.reads) |*q| {
            if (!q.live) continue;
            if (q.wait > 0) {
                q.wait -= 1;
                continue;
            }
            const n = @min(q.len - q.done, (1 + t.rand(w.c.timing.lines - 1)) * 64);
            const at: u32 = @intCast(q.address - host_base + q.done);
            @memcpy(t.l1[q.dest + q.done ..][0..n], w.host[at..][0..n]);
            const before = q.done / queue.packet_bytes;
            q.done += n;
            const after = if (q.done == q.len) (q.len + queue.packet_bytes - 1) / queue.packet_bytes else q.done / queue.packet_bytes;
            t.outstanding[q.id] -%= after - before;
            if (q.done != q.len) continue;
            q.live = false;
            if (q.id == queue.record_id) {
                const p = &w.preps[q.seq - 1].tiles[t.index];
                if (!std.mem.eql(u8, t.l1[t.o.landing..][0..p.record.len], p.record)) return t.fail("the record of round {d} that the read brought is wrong", .{q.seq});
            } else if (q.id == queue.own_id and q.seq == std.math.maxInt(u32)) {
                const p = &w.preps[t.round].tiles[t.index];
                if (!std.mem.eql(u8, t.l1[q.dest..][0..q.len], p.own_data[0..q.len])) return t.fail("the blocks of rows that the gather read brought are wrong", .{});
            } else if (q.id == queue.own_id) {
                const p = t.prep.?;
                const o = p.own[q.seq];
                if (!std.mem.eql(u8, t.l1[q.dest..][0 .. o.tiles * 2048], p.own_data[o.offset * 2048 ..][0 .. o.tiles * 2048])) return t.fail("the own input of job {d} that the read brought is wrong", .{q.seq});
                t.own_landed[q.seq] = true;
                var weights_in = true;
                for (t.mx.chunk_done[t.mx.p.chunks[q.seq]..t.mx.p.chunks[q.seq + 1]]) |d| weights_in = weights_in and d;
                if (weights_in) w.stats.own_after_weights += 1 else w.stats.own_before_weights += 1;
            } else {
                const input = w.preps[q.seq - 1].input;
                if (!std.mem.eql(u8, t.l1[q.dest..][0..input.len], input)) return t.fail("the input of round {d} that the read brought is wrong", .{q.seq});
            }
        }
    }

    fn startMove(t: *Tile) Error!void {
        const r = t.regs[3];
        if (t.isFeeder()) return t.fail("the feeder moves data", .{});
        if (r[6] != service.move_id << 10) return t.fail("move tag {x}", .{r[6]});
        if (r[5] != t.node or r[2] != t.node) return t.fail("a move goes to {x} and its acknowledgement to {x}", .{ r[5], r[2] });
        if (r[1] != 0 or r[4] != 0 or r[9] != 0 or r[11] != 0) return t.fail("move fields {x} {x} {x} {x}", .{ r[1], r[4], r[9], r[11] });
        if (r[8] == 0 or r[8] % 32 != 0 or r[8] > 512) return t.fail("a move of {d} bytes", .{r[8]});
        if (r[0] % 16 != 0 or r[3] % 16 != 0) return t.fail("a move from {x} to {x} is not aligned to 16 bytes", .{ r[0], r[3] });
        if (r[0] + r[8] > sim.l1_size or r[3] + r[8] > sim.l1_size) return t.fail("a move from {x} to {x} leaves the memory", .{ r[0], r[3] });
        if (r[0] < r[3] + r[8] and r[3] < r[0] + r[8]) return t.fail("a move from {x} to {x} of {d} bytes overlaps itself", .{ r[0], r[3], r[8] });
        if (t.dirty != null) return t.fail("the word {x} was stored and not read back before the move", .{t.dirty.?});
        for (&t.moves) |*q| {
            if (q.live) continue;
            q.* = .{ .live = true, .src = r[0], .dst = r[3], .len = r[8], .wait = t.rand(t.w.c.net.read) };
            t.w.stats.moves += 1;
            t.outstanding[service.move_id] +%= 1;
            t.busy[3] = 1 + t.rand(t.w.c.timing.busy);
            return;
        }
        return t.fail("more than 64 moves are open", .{});
    }

    fn advanceMoves(t: *Tile) Error!void {
        for (&t.moves) |*q| {
            if (!q.live) continue;
            if (q.wait > 0) {
                q.wait -= 1;
                continue;
            }
            @memcpy(t.l1[q.dst..][0..q.len], t.l1[q.src..][0..q.len]);
            if (t.phase == .idle) for (0..q.len / 4) |i| {
                const word = std.mem.readInt(u32, t.l1[q.dst + 4 * i ..][0..4], .little);
                _ = try t.spreadStore(q.dst + 4 * @as(u32, @intCast(i)), word);
            };
            q.live = false;
            t.outstanding[service.move_id] -%= 1;
            t.wr_acks +%= 1;
        }
    }

    fn advanceCasts(t: *Tile) Error!void {
        const w = t.w;
        for (&t.casts) |*q| {
            if (!q.live) continue;
            if (q.wait > 0) {
                q.wait -= 1;
                continue;
            }
            q.live = false;
            const prep = w.preps[q.seq - 1];
            const sx = q.rect >> 12 & 0x3f;
            const sy = q.rect >> 18 & 0x3f;
            const ex = q.rect & 0x3f;
            const ey = q.rect >> 6 & 0x3f;
            const packets = (q.len + queue.packet_bytes - 1) / queue.packet_bytes;
            for (0..packets) |pk| {
                const from: u32 = @intCast(pk * queue.packet_bytes);
                const len: u32 = @min(q.len - from, queue.packet_bytes);
                const data = try w.arena.allocator().alloc(u8, len);
                @memcpy(data, t.l1[q.src + from ..][0..len]);
                if (q.word) {
                    if (std.mem.readInt(u32, data[0..4], .little) != q.seq) return t.fail("the multicast of the number reads {d}, not {d}", .{ std.mem.readInt(u32, data[0..4], .little), q.seq });
                } else if (!std.mem.eql(u8, data, prep.input[from..][0..len])) {
                    return t.fail("the multicast of the input reads wrong bytes in the packet {d}", .{pk});
                }
                for (w.tiles) |o| {
                    if (o == t or o.x < sx or o.x > ex or o.y < sy or o.y > ey) continue;
                    try w.deliveries.append(w.allocator, .{
                        .from = t.index,
                        .to = o.index,
                        .dest = q.dest + from,
                        .data = data,
                        .wait = w.rand(w.c.net.land) + w.rand(w.c.slow_cast),
                        .seq = q.seq,
                        .word = q.word,
                    });
                }
            }
        }
    }
};

fn matrixOptions(o: service.Options) matrix.Options {
    return .{
        .fidelity = o.matrix_fidelity,
        .reader = o.reader,
        .unpack = o.unpack,
        .math = o.math,
        .pack = o.pack,
        .args = o.args,
        .done = o.done,
        .ring = o.ring,
    };
}

/// The name of the contents of the own input of job `j` in round `m`. The shared inputs use the
/// names 0 to 15. Two rounds never give the same job the same name.
fn ownId(m: u32, j: u32) u32 {
    return 16 + (m * 5 + j) % 47;
}

const World = struct {
    allocator: Allocator,
    c: Config,
    rng: std.Random.DefaultPrng,
    arena: std.heap.ArenaAllocator,
    host: []u8,
    tiles: []*Tile,
    images: queue.Images,
    preps: []RoundPrep = &.{},
    deliveries: std.ArrayList(Delivery) = .empty,
    bells: std.ArrayList(Bell) = .empty,
    last_bell: []u64,
    stats: Stats = .{},
    /// The number of rounds in the ring and the number that the host has checked and released.
    posted: u32 = 0,
    checked: u32 = 0,
    o: queue.Options,

    fn init(allocator: Allocator, c: Config) !*World {
        const w = try allocator.create(World);
        errdefer allocator.destroy(w);
        var o = qoptions(c.size);
        if (c.gated) {
            o.service.weights = .bfp4;
            o.service.act = .silu_product;
        }
        var images = try queue.build(allocator, o);
        errdefer images.deinit(allocator);
        const host = try allocator.alloc(u8, host_size);
        errdefer allocator.free(host);
        @memset(host, poison);
        @memset(host[flags_off..own_off], 0);
        const tiles = try allocator.alloc(*Tile, c.coords.len);
        errdefer allocator.free(tiles);
        const bells = try allocator.alloc(u64, c.coords.len);
        errdefer allocator.free(bells);
        @memset(bells, 0);
        w.* = .{
            .allocator = allocator,
            .c = c,
            .rng = std.Random.DefaultPrng.init(c.seed +% 77),
            .arena = std.heap.ArenaAllocator.init(allocator),
            .host = host,
            .tiles = tiles,
            .images = images,
            .last_bell = bells,
            .o = o,
        };
        var made: usize = 0;
        errdefer for (tiles[0..made]) |t| t.deinit();
        for (c.coords, 0..) |xy, i| {
            tiles[i] = try Tile.create(w, @intCast(i), xy[0], xy[1]);
            made += 1;
        }
        for (tiles) |t| w.configure(t);
        return w;
    }

    fn deinit(w: *World) void {
        const allocator = w.allocator;
        for (w.tiles) |t| t.deinit();
        allocator.free(w.tiles);
        allocator.free(w.last_bell);
        w.deliveries.deinit(allocator);
        w.bells.deinit(allocator);
        w.arena.deinit();
        w.images.deinit(allocator);
        allocator.free(w.host);
        allocator.destroy(w);
    }

    fn fail(w: *const World, comptime fmt: []const u8, args: anytype) Error {
        if (!w.c.quiet) std.debug.print("queue model, step {d}: " ++ fmt ++ "\n", .{w.stats.ticks} ++ args);
        return error.CheckFailed;
    }

    fn rand(w: *World, max: u32) u32 {
        if (max == 0) return 0;
        return w.rng.random().intRangeAtMost(u32, 0, max);
    }

    fn slotStride(w: *const World) u32 {
        return @intCast(w.tiles.len * w.c.layout.bytes());
    }

    /// The host writes the block of each tile once and the header words that belong to it.
    fn configure(w: *World, t: *Tile) void {
        const o = w.o;
        const lay = w.c.layout;
        var receivers: [3]u32 = @splat(0);
        for (queue.rects, 0..) |r, i| {
            for (w.tiles) |other| if (r.contains(other.x, other.y)) {
                receivers[i] += 1;
            };
        }
        const ring = host_base + ring_off;
        const cfg: queue.Config = .{
            .ring = .{ @truncate(ring), bit60 | @as(u32, @intCast(ring >> 32)) },
            .slot_stride = w.slotStride(),
            .record_bytes = lay.bytes(),
            .slots = w.c.slots,
            .tile = t.index,
            .feeder = @intFromBool(t.isFeeder()),
            .record_jobs = lay.jobs,
            .own_room = lay.own,
            .area_bytes = o.area_bytes,
            .rects = .{ queue.rects[0].word(), queue.rects[1].word(), queue.rects[2].word() },
            .receivers = receivers,
        };
        @memcpy(t.l1[o.block..][0..@sizeOf(queue.Config)], std.mem.asBytes(&cfg));
        const flag = t.flagAddress();
        t.write32(o.service.args + @offsetOf(Header, "port"), t.port);
        t.write32(o.service.args + @offsetOf(Header, "host_flag"), @truncate(flag));
        t.write32(o.service.args + @offsetOf(Header, "host_flag") + 4, bit60 | @as(u32, @intCast(flag >> 32)));
    }

    // What the host prepares.

    const Xs = struct { off: [16]u32 = @splat(0), size: [16]u32 = @splat(0) };

    fn prepare(w: *World, m: u32, r: Round) !RoundPrep {
        const a = w.arena.allocator();
        const o = w.o;
        const area = o.input + ((m - 1) & 1) * o.area_bytes;
        const parity = (m - 1) & 1;
        const n_tiles = w.tiles.len;
        const tiles = try a.alloc(TilePrep, n_tiles);
        const latent = o.service.latent;
        const x_bytes = latent / 32 * expert.tile_bytes;
        var input: []u8 = &.{};
        var own: []OwnJob = &.{};
        var own_data: []u8 = &.{};
        var xs: Xs = .{};
        var fi: ?FormInfo = null;
        if (r.form) |f| {
            var info: FormInfo = .{ .rows = f.rows, .tiles = 0, .first = f.first, .size = @splat(0) };
            switch (r.kind) {
                .expert => info.size[0] = latent / 32,
                .matrix => for (r.work.specs) |s| {
                    info.size[s.xid] = @max(info.size[s.xid], s.inner);
                },
                .stop, .hyper => {},
            }
            for (0..16) |x| {
                if (info.size[x] != 0) info.tiles = @max(info.tiles, info.first[x] + info.size[x]);
            }
            for (0..16) |x| for (x + 1..16) |y| {
                if (info.size[x] != 0 and info.size[y] != 0 and info.first[x] < info.first[y] + info.size[y] and info.first[y] < info.first[x] + info.size[x]) return error.OutOfMemory;
            };
            info.row_bytes = info.tiles * 64;
            input = try a.alloc(u8, info.tiles * 64 * info.rows);
            @memset(input, 0);
            // The block form holds, for each tile, the rows of the faces 0 to 3 that the round has. The
            // values are those of the tiles of the tile form.
            const upper: u32 = @min(info.rows, 16);
            const starts = [4]u32{ 0, 32 * upper, 64 * upper, 64 * upper + 32 * (info.rows - upper) };
            for (0..16) |x| for (0..info.size[x]) |k| for (0..512) |n| {
                const face = n / 128;
                const row = face / 2 * 16 + n % 128 / 8;
                if (row >= info.rows) continue;
                const at = if (r.kind == .expert and !r.gather)
                    row * info.row_bytes + ((info.first[x] + k) * 32 + face % 2 * 16 + n % 8 * 2) * 2
                else
                    (info.first[x] + k) * 64 * info.rows + starts[face] + row % 16 * 32 + n % 8 * 4;
                std.mem.writeInt(u32, input[at..][0..4], machine.tileWord(1, @intCast(x), @intCast(k), @intCast(n)), .little);
            };
            own = try a.alloc(OwnJob, r.work.specs.len);
            for (own) |*slot| slot.* = .{};
            fi = info;
            // The blocks of a gathering tile are in the own area of the host and the round has no input.
            if (r.gather) {
                own_data = input;
                input = &.{};
            }
        } else switch (r.kind) {
            .expert => {
                const most: u32 = @intCast(r.work.experts.len);
                input = try a.alloc(u8, most * x_bytes);
                for (0..most) |j| for (0..latent / 32) |k| for (0..expert.tile_bytes / 4) |n| {
                    std.mem.writeInt(u32, input[j * x_bytes + k * expert.tile_bytes + 4 * n ..][0..4], machine.tileWord(1, @intCast(j), @intCast(k), @intCast(n)), .little);
                };
            },
            .matrix => {
                for (r.work.specs, 0..) |s, j| {
                    if (!r.work.isOwn(j)) xs.size[s.xid] = @max(xs.size[s.xid], s.inner * matrix.tile_bytes);
                }
                own = try a.alloc(OwnJob, r.work.specs.len);
                var bytes: u32 = 0;
                for (r.work.specs, own, 0..) |s, *slot, j| {
                    slot.* = .{};
                    if (!r.work.isOwn(j)) continue;
                    slot.* = .{ .tiles = s.inner, .offset = bytes / 2048, .xid = ownId(m, @intCast(j)) };
                    bytes += s.inner * 2048;
                }
                if (bytes > own_stride) return error.OutOfMemory;
                own_data = try a.alloc(u8, bytes);
                for (own) |slot| for (0..slot.tiles) |k| for (0..matrix.tile_bytes / 4) |n| {
                    std.mem.writeInt(u32, own_data[(slot.offset + k) * 2048 + 4 * n ..][0..4], machine.tileWord(1, slot.xid, @intCast(k), @intCast(n)), .little);
                };
                var at: u32 = 0;
                for (0..16) |x| {
                    xs.off[x] = at;
                    at += std.mem.alignForward(u32, xs.size[x], 0x1000);
                }
                input = try a.alloc(u8, at);
                @memset(input, 0);
                for (0..16) |x| for (0..xs.size[x] / matrix.tile_bytes) |k| for (0..matrix.tile_bytes / 4) |n| {
                    std.mem.writeInt(u32, input[xs.off[x] + k * matrix.tile_bytes + 4 * n ..][0..4], machine.tileWord(1, @intCast(x), @intCast(k), @intCast(n)), .little);
                };
            },
            .stop, .hyper => {},
        }
        if (input.len > o.area_bytes or input.len > input_stride) return error.OutOfMemory;
        for (tiles, 0..) |*tp, i| {
            const work: TileRound = if (i == 0) .{} else r.work;
            tp.* = try w.prepareTile(m, r.kind, @intCast(i), work, area, parity, input, xs, own, own_data, fi, r.gather);
        }
        return .{ .kind = r.kind, .input = input, .own_data = own_data, .tiles = tiles };
    }

    fn prepareTile(w: *World, m: u32, kind: Kind, i: u32, work: TileRound, area: u32, parity: u32, input: []const u8, xs: Xs, all_own: []const OwnJob, own_data: []const u8, fi: ?FormInfo, gather: bool) !TilePrep {
        const a = w.arena.allocator();
        const o = w.o;
        const t = w.tiles[i];
        const lay = w.c.layout;
        const latent = o.service.latent;
        const x_bytes = latent / 32 * expert.tile_bytes;
        const n: u32 = switch (kind) {
            .expert => @intCast(work.experts.len),
            .matrix => @intCast(work.specs.len),
            .stop, .hyper => 0,
        };
        if (n > lay.jobs) return error.OutOfMemory;
        const own = all_own[0..@min(n, all_own.len)];
        const job_words = try a.alloc(u32, n * (service.job_bytes / 4));
        var xat: [16]u32 = @splat(0);
        var blocks: std.ArrayList(SpreadBlock) = .empty;
        var form_words: std.ArrayList(u32) = .empty;
        if (fi) |f| {
            var at = area + std.mem.alignForward(u32, @intCast(input.len), 0x800);
            for (0..n) |k| {
                const xid: u32 = if (kind == .expert) 0 else work.specs[k].xid;
                if (xat[xid] != 0) {
                    try form_words.append(a, 0);
                    continue;
                }
                xat[xid] = at;
                at += std.mem.alignForward(u32, f.size[xid] * 2048, 0x800);
                try blocks.append(a, .{ .x = xat[xid], .tiles = f.size[xid], .xid = xid, .first = f.first[xid] });
                try form_words.append(a, queue.rowWord(f.first[xid], f.size[xid]));
            }
            if (at > area + o.area_bytes) return error.OutOfMemory;
        }
        var experts: []machine.Job = &.{};
        var matrices: []mt.Job = &.{};
        switch (kind) {
            .expert => {
                experts = try a.alloc(machine.Job, n);
                for (experts, work.experts, 0..) |*j, e, k| {
                    j.* = .{ .x = if (fi != null) xat[0] else area + @as(u32, @intCast(k)) * x_bytes, .y = resultsAt(o) + @as(u32, @intCast(k)) * x_bytes, .e = e, .xid = if (fi != null) 0 else null };
                    const words = [_]u32{ j.x, j.y, t.ex.weights(e), j.first, j.count };
                    @memcpy(job_words[5 * k ..][0..5], &words);
                }
            },
            .matrix => {
                matrices = try a.alloc(mt.Job, n);
                var w_at: [16]u32 = @splat(0);
                var w_next: u32 = machine.bank_base;
                var y_next = resultsAt(o);
                for (matrices, work.specs, 0..) |*j, s, k| {
                    const mine = own[k].tiles != 0;
                    j.* = .{ .x = if (fi != null) xat[s.xid] else if (mine) 0 else area + xs.off[s.xid], .y = 0, .weights = 0, .inner = s.inner, .blocks = s.blocks, .xid = if (mine) own[k].xid else s.xid, .wid = s.wid };
                    if (w_at[s.wid] == 0) {
                        w_at[s.wid] = w_next;
                        const chunks = (j.inner * j.blocks + matrix.chunk_rows - 1) / matrix.chunk_rows;
                        w_next += std.mem.alignForward(u32, (chunks + matrix.banks - 1) / matrix.banks * matrix.chunk_bytes, 0x1000);
                    }
                    j.weights = w_at[s.wid];
                    j.y = y_next;
                    y_next += 4 * j.blocks * matrix.tile_bytes;
                    if (y_next > sim.l1_size) return error.OutOfMemory;
                }
                // The x tiles of the own inputs are behind the y tiles.
                var own_at = std.mem.alignForward(u32, y_next, 0x1000);
                for (matrices, 0..) |*j, k| {
                    if (own[k].tiles != 0) {
                        j.x = own_at;
                        own_at += std.mem.alignForward(u32, own[k].tiles * 2048, 0x1000);
                        if (own_at > sim.l1_size) return error.OutOfMemory;
                    }
                    const words = [_]u32{ j.x, j.y, j.weights, j.inner, j.blocks };
                    @memcpy(job_words[5 * k ..][0..5], &words);
                }
            },
            .stop, .hyper => {},
        }
        // The rows that each job returns.
        const counts = try a.alloc(u32, n);
        var rows: std.ArrayList(Expected) = .empty;
        var entry_words: std.ArrayList(u32) = .empty;
        var cursor: u32 = result_off + parity * result_stride + i * result_tile;
        const end = cursor + result_tile;
        for (0..n) |j| {
            const count: u32 = if (j < work.rows.len) work.rows[j] else 0;
            counts[j] = if (kind == .expert and !gather) count else @intFromBool(count != 0);
            const tiles: u32 = switch (kind) {
                .expert => latent / 32,
                else => 4 * matrices[j].blocks,
            };
            if (kind == .expert and !gather) {
                // Expert jobs return each asked row on its own.
                for (0..count) |k| {
                    const row: u32 = @intCast((k * 7 + j) % 32);
                    const address = host_base + cursor;
                    const units = try a.alloc(u8, tiles);
                    @memset(units, 0);
                    const bytes = try svc.expectedRange(a, @intCast(j), tiles, row, 1);
                    try rows.append(a, .{ .address = address, .tiles = tiles, .job = @intCast(j), .first = row, .count = 1, .bytes = bytes, .units = units });
                    try entry_words.appendSlice(a, &.{ row, @truncate(address), bit60 | @as(u32, @intCast(address >> 32)), 0 });
                    cursor += std.mem.alignForward(u32, tiles * 64, 64);
                }
            } else if (count != 0) {
                const first = if (gather) 0 else svc.rangeFirst(@intCast(j), count);
                const address = host_base + cursor;
                const units = try a.alloc(u8, tiles * count);
                @memset(units, 0);
                const bytes = try svc.expectedRange(a, @intCast(j), tiles, first, count);
                try rows.append(a, .{ .address = address, .tiles = tiles, .job = @intCast(j), .first = first, .count = count, .bytes = bytes, .units = units });
                try entry_words.appendSlice(a, &.{ first, @truncate(address), bit60 | @as(u32, @intCast(address >> 32)), service.entryShape(count) });
                cursor += std.mem.alignForward(u32, tiles * count * 64, 64);
            }
        }
        if (cursor > end or rows.items.len > lay.entries) return error.OutOfMemory;
        // The record.
        const record = try a.alloc(u8, lay.bytes());
        @memset(record, 0);
        const input_at = host_base + input_off + parity * input_stride;
        const own_base = host_base + own_off + @as(u64, parity) * own_stride;
        const own_words = try a.alloc(u32, if (fi != null) form_words.items.len else if (own.len == 0) 0 else last: {
            var last: usize = 0;
            for (own, 0..) |slot, j| {
                if (slot.tiles != 0) last = j + 1;
            }
            break :last last;
        });
        if (own_words.len > lay.own) return error.OutOfMemory;
        if (fi != null) {
            @memcpy(own_words, form_words.items);
        } else for (own_words, own[0..own_words.len]) |*word, slot| word.* = queue.ownWord(slot.offset, slot.tiles);
        const form: ?*FormPrep = if (fi != null) try a.create(FormPrep) else null;
        if (form) |fp| {
            var total: usize = 0;
            for (blocks.items) |b| total += b.tiles * 512;
            const seen = try a.alloc(bool, total);
            @memset(seen, false);
            var at: usize = 0;
            for (blocks.items) |b| for (0..b.tiles) |_| for (0..512) |word| {
                if (rowOf(@intCast(word)) >= fi.?.rows) seen[at] = true;
                at += 1;
            };
            fp.* = .{ .tile_bytes = if (kind == .expert and !gather) fi.?.row_bytes else 64 * fi.?.rows, .rows = fi.?.rows, .blocks = blocks.items, .seen = seen };
        }
        const head: queue.RecordHeader = .{
            .seq = m,
            .kind = @backingInt(kind),
            .jobs = n,
            .entries = @intCast(rows.items.len),
            .input = .{ @truncate(input_at), bit60 | @as(u32, @intCast(input_at >> 32)) },
            .input_bytes = @intCast(input.len),
            .own = .{ @truncate(own_base), bit60 | @as(u32, @intCast(own_base >> 32)) },
            .own_jobs = @intCast(own_words.len),
            .tile_bytes = if (fi) |f| (if (kind == .expert and !gather) f.row_bytes else 64 * f.rows) else 0,
            .rows = if (fi) |f| f.rows else 0,
            .gather = @intFromBool(gather and n != 0),
        };
        @memcpy(record[0..@sizeOf(queue.RecordHeader)], std.mem.asBytes(&head));
        @memcpy(record[queue.Layout.jobs_at..][0 .. 4 * job_words.len], std.mem.sliceAsBytes(job_words));
        @memcpy(record[lay.countsAt()..][0 .. 4 * n], std.mem.sliceAsBytes(counts));
        @memcpy(record[lay.ownAt()..][0 .. 4 * own_words.len], std.mem.sliceAsBytes(own_words));
        @memcpy(record[lay.entriesAt()..][0 .. 4 * entry_words.items.len], std.mem.sliceAsBytes(entry_words.items));
        return .{
            .kind = kind,
            .jobs = n,
            .entries = @intCast(rows.items.len),
            .record = record,
            .job_words = job_words,
            .count_words = counts,
            .entry_words = entry_words.items,
            .experts = experts,
            .matrices = matrices,
            .rows = rows.items,
            .own = own,
            .own_words = own_words,
            .own_data = own_data,
            .own_base = own_base,
            .form = form,
        };
    }

    // What the host does while the tiles run.

    fn flagOf(w: *const World, t: *const Tile) u32 {
        return std.mem.readInt(u32, w.host[flags_off + 64 * t.index ..][0..4], .little);
    }

    /// The number of the last round for which every tile has written its flag.
    fn finished(w: *const World) u32 {
        var low: u32 = std.math.maxInt(u32);
        for (w.tiles) |t| low = @min(low, w.flagOf(t));
        return low;
    }

    fn post(w: *World, m: u32) !void {
        const prep = w.preps[m - 1];
        const parity = (m - 1) & 1;
        const lay = w.c.layout;
        const input_at = input_off + parity * input_stride;
        @memcpy(w.host[input_at..][0..prep.input.len], prep.input);
        @memcpy(w.host[own_off + parity * own_stride ..][0..prep.own_data.len], prep.own_data);
        const slot = (m - 1) % w.c.slots;
        for (w.tiles, 0..) |t, i| {
            const at = ring_off + slot * w.slotStride() + @as(u32, @intCast(i)) * lay.bytes();
            @memcpy(w.host[at..][0..lay.bytes()], prep.tiles[i].record);
            const base = result_off + parity * result_stride + t.index * result_tile;
            @memset(w.host[base..][0..result_tile], poison);
        }
        w.posted = m;
        if (m > w.finished() + 1) w.stats.two_open += 1;
        for (w.tiles, 0..) |_, i| {
            const due = @max(w.last_bell[i], w.stats.ticks) + 1 + w.rand(w.c.bell);
            w.last_bell[i] = due;
            try w.bells.append(w.allocator, .{ .tile = @intCast(i), .value = m, .due = due });
        }
    }

    /// The host sees that every flag of round `m` is in. It checks the results and frees what the
    /// round used.
    fn release(w: *World, m: u32) !void {
        const prep = w.preps[m - 1];
        const parity = (m - 1) & 1;
        for (w.tiles, 0..) |t, i| {
            const tp = prep.tiles[i];
            for (tp.rows) |e| {
                const at: u32 = @intCast(e.address - host_base);
                for (e.bytes, 0..) |want, k| {
                    if (w.host[at + k] != want) return w.fail("tile {d} round {d} job {d} rows from {d} have {x} at byte {d} in the host, not {x}", .{ t.index, m, e.job, e.first, w.host[at + k], k, want });
                }
                for (e.units) |u| if (u != 3) return w.fail("tile {d} round {d} job {d} rows from {d} are not complete", .{ t.index, m, e.job, e.first });
                @memset(w.host[at..][0..e.bytes.len], poison);
            }
            const base = result_off + parity * result_stride + t.index * result_tile;
            for (w.host[base..][0..result_tile], 0..) |b, k| if (b != poison) return w.fail("tile {d} round {d} wrote the byte {d} that no range owns", .{ t.index, m, k });
        }
        const input_at = input_off + parity * input_stride;
        @memset(w.host[input_at..][0..prep.input.len], poison);
        @memset(w.host[own_off + parity * own_stride ..][0..prep.own_data.len], poison);
        const slot = (m - 1) % w.c.slots;
        @memset(w.host[ring_off + slot * w.slotStride() ..][0..w.slotStride()], poison);
        w.stats.rounds += 1;
        w.checked = m;
    }

    /// The input area of round `m` in the tile holds all bytes of the input.
    fn checkInput(w: *World, t: *Tile, m: u32) !void {
        const input = w.preps[m - 1].input;
        if (!std.mem.eql(u8, t.l1[t.areaAt(m)..][0..input.len], input)) return w.fail("tile {d} has not all bytes of the input of round {d}", .{ t.index, m });
    }

    // Time.

    fn advanceNet(w: *World) Error!void {
        for (w.tiles) |t| try t.advance();
        var i: usize = 0;
        while (i < w.deliveries.items.len) {
            const d = &w.deliveries.items[i];
            if (d.wait > 0) {
                d.wait -= 1;
                i += 1;
                continue;
            }
            const t = w.tiles[d.to];
            const from = w.tiles[d.from];
            if (!d.landed) {
                const n: u32 = if (d.word) 4 else @min(@as(u32, @intCast(d.data.len)) - d.done, (1 + w.rand(w.c.timing.lines - 1)) * 64);
                if (d.word) {
                    try w.checkInput(t, d.seq);
                } else {
                    if (d.seq > 2 and t.head("finished") < d.seq - 2) return t.fail("the input of round {d} lands in the area of round {d}, which the tile has not finished", .{ d.seq, d.seq - 2 });
                    if (!inArea(d.dest + d.done, t.areaAt(d.seq), t.o.area_bytes)) return t.fail("input bytes land at {x}, outside the area of round {d}", .{ d.dest + d.done, d.seq });
                }
                @memcpy(t.l1[d.dest + d.done ..][0..n], d.data[d.done..][0..n]);
                d.done += n;
                if (d.done == d.data.len) {
                    d.landed = true;
                    d.wait = w.rand(w.c.net.ack) + w.rand(w.c.slow_cast);
                }
                i += 1;
                continue;
            }
            from.wr_acks +%= 1;
            from.acks_open -= 1;
            if (!d.word) from.data_open -= 1;
            from.outstanding[queue.cast_id] -%= 1;
            _ = w.deliveries.swapRemove(i);
        }
        var b: usize = 0;
        while (b < w.bells.items.len) {
            const bell = w.bells.items[b];
            if (bell.due > w.stats.ticks) {
                b += 1;
                continue;
            }
            const t = w.tiles[bell.tile];
            if (t.blockWord("doorbell") > bell.value) return w.fail("the doorbell of tile {d} goes back", .{t.index});
            if (bell.value >= t.round + 2 and bell.value > 1) w.stats.jumps += 1;
            t.write32(w.o.block + @offsetOf(queue.Block, "doorbell"), bell.value);
            _ = w.bells.orderedRemove(b);
        }
    }

    fn pick(w: *World) ?*Tile {
        const t = w.tiles[w.rand(@intCast(w.tiles.len - 1))];
        if (w.stats.ticks < t.late) return null;
        if (t.pace < 100 and w.rand(99) >= t.pace) return null;
        if (t.allDone()) return null;
        return t;
    }

    fn tick(w: *World) !void {
        w.stats.ticks += 1;
        if (w.pick()) |t| {
            const frozen: u8 = if (w.stats.ticks < w.c.thaw) t.frozen else 0;
            try t.step(t.sched.next(frozen));
        }
        try w.advanceNet();
    }

    fn stuck(w: *World) Error {
        if (!w.c.quiet) {
            std.debug.print("stuck: posted {d}, checked {d}, flags", .{ w.posted, w.checked });
            for (w.tiles) |t| std.debug.print(" {d}", .{w.flagOf(t)});
            for (w.tiles) |t| std.debug.print(" | tile {d} round {d} phase {s} pcs {x} {x} {x} {x} ran {d} landed {d} reading {d} acks {d} open {d}", .{
                t.index,
                t.round,
                @tagName(t.phase),
                t.cpus[0].pc,
                t.cpus[1].pc,
                t.cpus[2].pc,
                t.cpus[3].pc,
                t.stateWord("ran"),
                t.stateWord("landed"),
                t.stateWord("reading"),
                t.wr_acks,
                t.acks_open,
            });
            std.debug.print("\n", .{});
        }
        return error.CheckFailed;
    }

    /// Runs the rounds and then a stop round. The host follows the rules of the head of queue.zig.
    fn run(w: *World, rounds: []const Round) !void {
        const total: u32 = @intCast(rounds.len + 1);
        w.preps = try w.arena.allocator().alloc(RoundPrep, total);
        for (rounds, 0..) |r, i| w.preps[i] = try w.prepare(@intCast(i + 1), r);
        w.preps[total - 1] = try w.prepare(total, .{ .kind = .stop });
        const until = w.stats.ticks + w.c.limit;
        while (true) {
            const f = w.finished();
            while (w.checked < f) try w.release(w.checked + 1);
            if (w.posted < total and (w.posted < f + w.c.open or w.c.ignore_credit) and w.rand(999) < w.c.gap) try w.post(w.posted + 1);
            var all = true;
            for (w.tiles) |t| all = all and t.allDone();
            if (all and w.checked == total - 1) break;
            if (w.stats.ticks >= until) return w.stuck();
            try w.tick();
        }
        for (0..300) |_| try w.advanceNet();
        for (w.tiles) |t| {
            if (t.done_writes != 1 or t.read32(t.o.service.done) != 1) return t.fail("done written {d} times", .{t.done_writes});
            for (t.ended_seen) |s| if (!s) return t.fail("a core did not end in the stop round", .{});
            for (t.writes) |q| if (q.live) return t.fail("a write is open after the stop", .{});
            if (t.round != total) return t.fail("the tile ran {d} of {d} rounds", .{ t.round, total });
            if (t.record_reads != total) return t.fail("the tile read {d} records for {d} rounds", .{ t.record_reads, total });
        }
        if (w.deliveries.items.len != 0) return w.fail("multicasts are open after the stop", .{});
    }
};

fn runWorld(c: Config, rounds: []const Round) !*World {
    const w = try World.init(gpa, c);
    errdefer w.deinit();
    try w.run(rounds);
    return w;
}

fn check(c: Config, rounds: []const Round) !void {
    const w = try runWorld(c, rounds);
    w.deinit();
}

test "tensix queue builds, the sizes stay small" {
    for ([_]Size{ full, small }) |s| {
        var images = try queue.build(gpa, qoptions(s));
        defer images.deinit(gpa);
        for ([_]firmware_image{ images.reader, images.unpack, images.math, images.pack }) |image| {
            const bytes = image.segments[0].bytes;
            try std.testing.expect(bytes.len < 32 * 1024);
            const words = try gpa.alloc(u32, bytes.len / 4);
            defer gpa.free(words);
            for (words, 0..) |*word, i| word.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            try rv32_run.checkWords(words);
            for (words) |word| try std.testing.expect(word != 0xef);
        }
    }
}

test "tensix queue builds with the probes that move rows with the core" {
    const probes = [_]@import("../emit.zig").Probe{ .{ .cpu_input = true }, .{ .cpu_output = true }, .{ .skip_copy = true }, .{ .no_spread = true } };
    for (probes) |probe| {
        var o = qoptions(small);
        o.service.probe = probe;
        var images = try queue.build(gpa, o);
        images.deinit(gpa);
    }
}

test "tensix queue stop in the ring ends all programs" {
    try check(.{ .size = small, .seed = 3 }, &.{});
}

test "tensix queue expert rounds with each row count" {
    var rounds: [5]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&.{ 1, 2 }, &row_pairs[i]);
    try check(.{ .size = small, .seed = 5 }, &rounds);
}

test "tensix queue matrix rounds" {
    const specs = [_]mt.Spec{ mt.spec(3, 2, 0, 0), mt.spec(2, 1, 1, 1) };
    var rounds: [3]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = mxRound(&specs, &row_pairs[i + 1]);
    try check(.{ .size = small, .seed = 6 }, &rounds);
}

test "tensix queue rounds without jobs and mixed kinds" {
    const specs = [_]mt.Spec{mt.spec(2, 1, 0, 0)};
    const rounds = [_]Round{
        .{ .kind = .expert },
        exRound(&.{3}, &.{2}),
        mxRound(&specs, &.{3}),
        .{ .kind = .matrix },
        exRound(&.{ 0, 1, 2 }, &.{ 1, 1, 1 }),
    };
    try check(.{ .size = small, .seed = 7 }, &rounds);
}

test "tensix queue ring empty, full and wrapping" {
    var rounds: [24]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&one_expert[i % 4], &one_row);
    try check(.{ .size = small, .seed = 8, .slots = 2, .gap = 900, .bell = 5 }, &rounds);
    try check(.{ .size = small, .seed = 9, .slots = 2, .gap = 5, .bell = 200 }, &rounds);
    try check(.{ .size = small, .seed = 10, .slots = 4, .open = 2 }, &rounds);
}

test "tensix queue doorbell jumps by several rounds" {
    var rounds: [12]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&one_expert[i % 3], &one_row);
    const w = try runWorld(.{ .size = small, .seed = 11, .pace = &.{ 100, 4, 100, 100 }, .bell = 5, .gap = 800 }, &rounds);
    defer w.deinit();
    try std.testing.expect(w.stats.jumps > 0);
}

test "tensix queue late tiles, slow records, slow input, slow acks" {
    const rounds = [_]Round{ exRound(&.{ 0, 1 }, &.{ 2, 1 }), exRound(&.{2}, &.{3}), exRound(&.{1}, &.{1}) };
    try check(.{ .size = small, .seed = 12, .late = &.{ 0, 3000, 0, 9000 } }, &rounds);
    try check(.{ .size = small, .seed = 13, .slow_record = 3000 }, &rounds);
    try check(.{ .size = small, .seed = 14, .slow_input = 3000 }, &rounds);
    try check(.{ .size = small, .seed = 15, .slow_cast = 3000, .net = .{ .read = 400, .land = 400, .ack = 400 } }, &rounds);
}

test "tensix queue casts hit each rectangle and never the sender" {
    var tiles: [3]u32 = @splat(0);
    for (queue.rects, 0..) |r, i| {
        try std.testing.expect(!r.contains(queue.feeder_x, queue.feeder_y));
        for (0..16) |x| for (0..13) |y| {
            if (r.contains(@intCast(x), @intCast(y))) {
                tiles[i] += 1;
                try std.testing.expect(x != 8 and x != 9);
            }
        };
    }
    try std.testing.expectEqualSlices(u32, &.{ 70, 40, 9 }, &tiles);
    const w = try runWorld(.{ .size = small, .seed = 16, .coords = &coords7 }, &.{exRound(&.{ 0, 1 }, &.{1})});
    defer w.deinit();
    try std.testing.expect(w.stats.casts >= 4);
}

test "tensix queue several tiles with random delays" {
    const specs = [_]mt.Spec{mt.spec(2, 1, 0, 0)};
    const rounds = [_]Round{
        exRound(&.{ 0, 1 }, &.{ 2, 1 }),
        mxRound(&specs, &.{2}),
        exRound(&.{3}, &.{1}),
        exRound(&.{ 1, 2, 3 }, &.{ 1, 1, 2 }),
        exRound(&.{0}, &.{3}),
        .{ .kind = .expert },
    };
    for (1..5) |seed| {
        try check(.{
            .size = small,
            .seed = seed * 101,
            .coords = &coords7,
            .pace = &.{ 100, 60, 30, 100, 80, 20, 100 },
            .late = &.{ 0, 500, 0, 2000, 100, 0, 900 },
            .bell = 300,
            .net = .{ .read = 80, .land = 80, .ack = 80 },
        }, &rounds);
    }
}

test "tensix queue input area is not reused while a tile reads it" {
    var rounds: [10]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&one_expert[i % 4], &one_row);
    try check(.{ .size = small, .seed = 17, .pace = &.{ 100, 100, 6, 100 }, .gap = 900 }, &rounds);
}

test "tensix queue rows cross the 4 GiB line" {
    try check(.{ .size = small, .seed = 18 }, &.{exRound(&.{0}, &.{3})});
}

test "tensix queue hidden loads are caught" {
    const rounds = [_]Round{exRound(&.{0}, &.{2})};
    try std.testing.expectError(error.CheckFailed, check(.{ .size = small, .seed = 19, .hide_loads = true, .quiet = true }, &rounds));
}

test "tensix queue refuses overlapping or misaligned areas" {
    var o = qoptions(small);
    o.input += 32;
    try std.testing.expect(std.meta.isError(queue.build(gpa, o)));
    o = qoptions(small);
    o.block = o.service.args;
    try std.testing.expect(std.meta.isError(queue.build(gpa, o)));
}

test "tensix queue writes the ELF files when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var images = try queue.build(gpa, qoptions(full));
    defer images.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]firmware_image{ images.reader, images.unpack, images.math, images.pack }) |core, image| {
        var name: [32]u8 = undefined;
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "queue.{s}.elf", .{core}), .data = bytes });
    }
}

test "tensix queue a host that skips the credit overwrites an input area" {
    var rounds: [8]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&one_expert[i % 4], &one_row);
    try std.testing.expectError(error.CheckFailed, check(.{
        .size = small,
        .seed = 21,
        .slots = 16,
        .gap = 990,
        .bell = 3,
        .ignore_credit = true,
        .pace = &.{ 100, 100, 3, 100 },
        .quiet = true,
    }, &rounds));
}

const own_layout: queue.Layout = .{ .jobs = 8, .entries = 128, .own = 8 };

fn ones(comptime n: usize) [n]u32 {
    return @splat(1);
}

test "tensix queue own inputs mixed with shared inputs in one round" {
    const specs = [_]mt.Spec{ mt.spec(2, 1, 0, 0), mt.spec(3, 2, 1, 0), mt.spec(4, 1, 2, 1), mt.spec(2, 1, 3, 2), mt.spec(5, 2, 4, 3), mt.spec(3, 1, 5, 0) };
    const own = [_]bool{ true, false, true, false, true };
    const all = [_]bool{ true, true, true, true, true, true };
    const rows = ones(6);
    const rounds = [_]Round{
        mxOwn(&specs, &own, &rows),
        mxRound(&specs, &rows),
        mxOwn(&specs, &all, &rows),
        mxOwn(&specs, &.{ false, false, false, true }, &rows),
        mxOwn(&specs, &.{ true, false, false, false, false, false }, &rows),
    };
    for (1..4) |seed| {
        const w = try runWorld(.{ .size = small, .seed = seed * 7, .layout = own_layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 3 + 0 + 6 + 1 + 1) * 3, w.stats.own_reads);
    }
}

test "tensix queue own inputs from 2 KB to 256 KB" {
    const sizes = [_]u32{ 1, 4, 32, 128 };
    var specs: [4]mt.Spec = undefined;
    for (&specs, sizes, 0..) |*s, inner, i| s.* = mt.spec(inner, 1, @intCast(i), 0);
    const rows = ones(4);
    const rounds = [_]Round{
        mxOwn(specs[0..1], &.{true}, rows[0..1]),
        mxOwn(specs[3..4], &.{true}, rows[0..1]),
        mxOwn(specs[0..3], &.{ true, true, true }, rows[0..3]),
        mxOwn(specs[2..4], &.{ true, true }, rows[0..2]),
        mxOwn(specs[0..4], &.{ true, false, true, true }, &rows),
    };
    const layout: queue.Layout = .{ .jobs = 4, .entries = 16, .own = 4 };
    for (1..3) |seed| {
        const w = try runWorld(.{ .size = small, .seed = seed * 13, .layout = layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 1 + 1 + 3 + 2 + 3) * 3, w.stats.own_reads);
    }
}

test "tensix queue own inputs read in batches" {
    var specs: [40]mt.Spec = undefined;
    for (&specs) |*s| s.* = mt.spec(1, 1, 0, 0);
    const own: [40]bool = @splat(true);
    const rows = ones(40);
    var some: [40]bool = @splat(false);
    for (0..40) |i| some[i] = i % 3 != 1;
    const rounds = [_]Round{ mxOwn(&specs, &own, &rows), mxOwn(&specs, &some, &rows), mxOwn(&specs, &own, &rows) };
    const layout: queue.Layout = .{ .jobs = 40, .entries = 64, .own = 40 };
    const w = try runWorld(.{ .size = small, .seed = 21, .layout = layout }, &rounds);
    defer w.deinit();
    try std.testing.expectEqual(@as(u32, 40 + 27 + 40) * 3, w.stats.own_reads);
}

test "tensix queue own inputs with slow and with fast reads of the host" {
    const specs = [_]mt.Spec{ mt.spec(3, 2, 0, 0), mt.spec(2, 1, 1, 0), mt.spec(6, 1, 2, 1), mt.spec(4, 2, 3, 2) };
    const own = [_]bool{ true, false, true, true };
    const rows = ones(4);
    const rounds = [_]Round{ mxOwn(&specs, &own, &rows), mxOwn(&specs, &.{ true, true, true, true }, &rows), mxRound(&specs, &rows), mxOwn(&specs, &own, &rows) };
    try check(.{ .size = small, .seed = 31, .layout = own_layout, .timing = .{ .read_delay = 2, .lines = 24 } }, &rounds);
    try check(.{ .size = small, .seed = 32, .layout = own_layout, .slow_own = 3000 }, &rounds);
    try check(.{ .size = small, .seed = 33, .layout = own_layout, .slow_own = 200, .slow_input = 500, .slow_record = 500 }, &rounds);
    try check(.{ .size = small, .seed = 34, .layout = own_layout, .timing = .{ .read_delay = 3, .lines = 2 }, .net = .{ .read = 300, .land = 300, .ack = 300 } }, &rounds);
}

test "tensix queue an own input that lands after its weights and one that lands before" {
    // The weights of the small jobs fit in the ring, the weights of the big job do not.
    const small_jobs = [_]mt.Spec{ mt.spec(8, 4, 0, 0), mt.spec(2, 2, 1, 0) };
    const big_jobs = [_]mt.Spec{ mt.spec(16, 16, 0, 0), mt.spec(2, 2, 1, 0) };
    const rows = ones(2);
    const rounds = [_]Round{ mxOwn(&small_jobs, &.{ true, true }, &rows), mxOwn(&small_jobs, &.{ true, true }, &rows) };
    const big = [_]Round{ mxOwn(&big_jobs, &.{ true, true }, &rows), mxOwn(&big_jobs, &.{ true, true }, &rows) };
    const layout: queue.Layout = .{ .jobs = 2, .entries = 8, .own = 2 };
    const slow_own = try runWorld(.{ .size = small, .seed = 41, .layout = layout, .slow_own = 4000, .timing = .{ .read_delay = 3 } }, &rounds);
    defer slow_own.deinit();
    try std.testing.expect(slow_own.stats.own_after_weights > 0);
    const fast_own = try runWorld(.{ .size = small, .seed = 42, .layout = layout, .own_delay = 0 }, &big);
    defer fast_own.deinit();
    try std.testing.expect(fast_own.stats.own_before_weights > 0);
}

test "tensix queue own inputs with a ring that wraps" {
    const specs = [_]mt.Spec{ mt.spec(2, 1, 0, 0), mt.spec(1, 1, 1, 1) };
    const rows = ones(2);
    var rounds: [24]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = switch (i % 3) {
        0 => mxOwn(&specs, &.{ true, true }, &rows),
        1 => mxOwn(&specs, &.{ false, true }, &rows),
        else => mxRound(&specs, &rows),
    };
    const layout: queue.Layout = .{ .jobs = 2, .entries = 8, .own = 2 };
    try check(.{ .size = small, .seed = 51, .layout = layout, .slots = 2, .gap = 900, .bell = 5 }, &rounds);
    try check(.{ .size = small, .seed = 52, .layout = layout, .slots = 2, .gap = 5, .bell = 200 }, &rounds);
}

test "tensix queue two rounds with own inputs are open at one time" {
    const specs = [_]mt.Spec{ mt.spec(3, 1, 0, 0), mt.spec(2, 2, 1, 0), mt.spec(4, 1, 2, 1) };
    const rows = ones(3);
    var rounds: [8]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = mxOwn(&specs, if (i % 2 == 0) &.{ true, false, true } else &.{ true, true, true }, &rows);
    const w = try runWorld(.{
        .size = small,
        .seed = 61,
        .layout = .{ .jobs = 3, .entries = 16, .own = 3 },
        .gap = 900,
        .bell = 5,
        .pace = &.{ 100, 100, 8, 100 },
        .slow_own = 300,
    }, &rounds);
    defer w.deinit();
    try std.testing.expect(w.stats.two_open > 0);
}

const row_layout: queue.Layout = .{ .jobs = 8, .entries = 128, .own = 8 };

fn rows_of(n: u32) Form {
    return .{ .rows = n };
}

test "tensix queue rows give the x tiles of the tile form for each count of rows" {
    const specs = [_]mt.Spec{ mt.spec(4, 1, 0, 0), mt.spec(3, 2, 1, 1) };
    const jobs = ones(2);
    var first: [16]u32 = @splat(0);
    first[1] = 6;
    for ([_]u32{ 1, 3, 16, 17, 32 }) |n| {
        const rounds = [_]Round{rowRound(mxRound(&specs, &jobs), .{ .rows = n, .first = first })};
        const w = try runWorld(.{ .size = small, .seed = 50 + n, .layout = row_layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 4), w.stats.spread_rounds);
        // Each of the three working tiles writes 4 + 3 tiles of 512 words, less the rows that are not there.
        try std.testing.expect(w.stats.spread_words > 0);
    }
}

test "tensix queue rows with a first tile that is not zero and jobs that share x" {
    const specs = [_]mt.Spec{ mt.spec(2, 1, 0, 0), mt.spec(3, 1, 1, 0), mt.spec(1, 2, 2, 1), mt.spec(3, 1, 3, 0), mt.spec(1, 1, 4, 1) };
    const jobs = ones(5);
    var first: [16]u32 = @splat(0);
    first[0] = 9;
    first[1] = 2;
    const rounds = [_]Round{
        rowRound(mxRound(&specs, &jobs), .{ .rows = 5, .first = first }),
        rowRound(mxRound(specs[1..4], jobs[0..3]), .{ .rows = 32, .first = first }),
    };
    for (1..4) |seed| {
        const w = try runWorld(.{ .size = small, .seed = seed * 3, .layout = row_layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 8), w.stats.spread_rounds);
    }
}

test "tensix queue expert jobs take their x tiles from rows" {
    const rows = [_]u32{ 2, 1, 3 };
    for ([_]u32{ 1, 2, 17, 32 }) |n| {
        var first: [16]u32 = @splat(0);
        first[0] = n % 3;
        const rounds = [_]Round{
            rowRound(exRound(&.{ 0, 1, 2 }, &rows), .{ .rows = n, .first = first }),
            rowRound(exRound(&.{3}, rows[0..1]), .{ .rows = n }),
        };
        const w = try runWorld(.{ .size = small, .seed = 60 + n, .layout = row_layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 8), w.stats.spread_rounds);
    }
}

test "tensix queue rounds with rows between rounds with tiles" {
    const specs = [_]mt.Spec{ mt.spec(3, 1, 0, 0), mt.spec(2, 2, 1, 1) };
    const jobs = ones(2);
    const rows = [_]u32{ 1, 2 };
    var first: [16]u32 = @splat(0);
    first[1] = 3;
    const rounds = [_]Round{
        mxRound(&specs, &jobs),
        rowRound(mxRound(&specs, &jobs), .{ .rows = 4, .first = first }),
        exRound(&.{ 1, 2 }, &rows),
        rowRound(exRound(&.{ 1, 2 }, &rows), rows_of(9)),
        rowRound(mxRound(&specs, &jobs), .{ .rows = 32, .first = first }),
        mxRound(&specs, &jobs),
        exRound(&.{0}, rows[0..1]),
    };
    try check(.{ .size = small, .seed = 71, .layout = row_layout }, &rounds);
    try check(.{ .size = small, .seed = 72, .layout = row_layout, .timing = .{ .read_delay = 2, .lines = 24 } }, &rounds);
    try check(.{ .size = small, .seed = 73, .layout = row_layout, .slow_input = 500, .slow_record = 500, .slow_cast = 300 }, &rounds);
    try check(.{ .size = small, .seed = 74, .layout = row_layout, .timing = .{ .read_delay = 3, .lines = 2 }, .net = .{ .read = 300, .land = 300, .ack = 300 } }, &rounds);
}

test "tensix queue rows for one input of 24 tiles and one row" {
    const specs = [_]mt.Spec{ mt.spec(24, 1, 0, 0), mt.spec(24, 1, 1, 0), mt.spec(24, 1, 2, 0) };
    const jobs = ones(3);
    const one = rowRound(mxRound(&specs, &jobs), rows_of(1));
    const rounds = [_]Round{ one, one, one, one };
    const w = try runWorld(.{ .size = small, .seed = 81, .layout = row_layout }, &rounds);
    defer w.deinit();
    // The three jobs of a tile share one x, 24 tiles of 512 words, and only row 0 is written: 16 words
    // of each tile.
    try std.testing.expectEqual(@as(u32, 4 * 3 * 24 * 16), w.stats.spread_words);
}

const gated_small: Size = .{ .latent = 640, .hidden = 256 };

test "tensix queue gated expert rounds with each row count" {
    var rounds: [5]Round = undefined;
    for (&rounds, 0..) |*r, i| r.* = exRound(&.{ 1, 2 }, &row_pairs[i]);
    try check(.{ .size = gated_small, .seed = 5, .gated = true }, &rounds);
}

test "tensix queue gated expert jobs take their x tiles from rows" {
    const rows = [_]u32{ 2, 1, 3 };
    for ([_]u32{ 1, 3, 17, 32 }) |n| {
        var first: [16]u32 = @splat(0);
        first[0] = n % 3;
        const rounds = [_]Round{
            rowRound(exRound(&.{ 0, 1, 2 }, &rows), .{ .rows = n, .first = first }),
            rowRound(exRound(&.{3}, rows[0..1]), .{ .rows = n }),
        };
        const w = try runWorld(.{ .size = gated_small, .seed = 70 + n, .layout = row_layout, .gated = true }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 8), w.stats.spread_rounds);
    }
}

test "tensix queue expert tiles gather their rows and return them as one range" {
    const normal = [_]u32{ 2, 1, 3 };
    for ([_]u32{ 1, 5, 16, 17, 32 }) |n| {
        const rows = [_]u32{n};
        const rounds = [_]Round{
            gatherRound(&.{1}, &rows),
            exRound(&.{ 0, 1, 2 }, &normal),
            gatherRound(&.{3}, &rows),
        };
        const w = try runWorld(.{ .size = small, .seed = 80 + n, .layout = row_layout }, &rounds);
        defer w.deinit();
        try std.testing.expectEqual(@as(u32, 8), w.stats.spread_rounds);
        try std.testing.expectEqual(@as(u32, 6), w.stats.own_reads);
    }
}

test "tensix queue gathering tiles with slow reads and several tiles" {
    for (1..4) |seed| {
        const rounds = [_]Round{ gatherRound(&.{0}, &.{3}), gatherRound(&.{2}, &.{32}), gatherRound(&.{1}, &.{17}) };
        try check(.{ .size = small, .seed = seed * 11, .layout = row_layout, .slow_own = 400, .gap = 600, .bell = 200 }, &rounds);
    }
}
