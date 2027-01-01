//! Tests of the programs that stay running. One model holds the four cores, which run the images
//! of service.zig without a restart. For the weights, the threads and the first request initiator,
//! the models of the expert programs and of the matrix programs check every round, see machine.zig
//! and matrix.zig. This model adds the host: the second request initiator, the writes to the PCIe
//! tile with their acknowledgements, the host memory and the rules of the round. Every check fails
//! the run.

const std = @import("std");
const service = @import("../service.zig");
const expert = @import("../expert.zig");
const matrix = @import("../matrix.zig");
const shared = @import("../shared.zig");
const sim = @import("sim.zig");
const elf = @import("elf.zig");
const machine = @import("machine.zig");
const mt = @import("matrix.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Sim = sim.Sim;
const Error = sim.Error;
const Allocator = std.mem.Allocator;
const Header = service.Header;

const Size = struct { latent: u32, hidden: u32 };
const full: Size = .{ .latent = 768, .hidden = 4096 };
const mid: Size = .{ .latent = 768, .hidden = 512 };
const small: Size = .{ .latent = 384, .hidden = 512 };
const tiny: Size = .{ .latent = 128, .hidden = 384 };

pub fn options(size: Size) service.Options {
    return .{
        .reader = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
        .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
        .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
        .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
        .args = 0x29000,
        .staging = 0x2f000,
        .done = 0x31000,
        .ring = 0x40000,
        .hidden_at = 0x73000,
        .latent = size.latent,
        .hidden = size.hidden,
    };
}

/// Where the data of a round goes in the memory of the host. The range crosses the line of
/// 2^32 bytes, so that the write of a long row has a carry in its address.
const host_base: u64 = 0x3_ffe0_0000;
const host_size: u32 = 0x40_0000;
const first_row_at: u32 = 0x20_0000 - 0x400;
const flag_at: u32 = 0x30_0000;
const poison: u8 = 0xaa;
const bit60: u32 = 0x1000_0000;

pub const Net = struct {
    /// The most steps before a write reads its data, before it lands and before its acknowledgement.
    read: u32 = 20,
    land: u32 = 30,
    ack: u32 = 30,
};

pub const Config = struct {
    size: Size,
    seed: u64 = 1,
    timing: machine.Timing = .{},
    net: Net = .{},
    quiet: bool = false,
    /// Hides the loads of the core from the check that wants a word read back before the send.
    hide_loads: bool = false,
    /// BFP4 weights and silu(gate) * up in the expert program.
    gated: bool = false,
};

const Active = enum { none, expert, matrix, stop };
const Phase = enum { idle, go, resetting, running };

/// The range of rows that a job returns, and the bytes that the host must hold for it.
const Expected = struct {
    address: u64,
    tiles: u32,
    job: u32,
    first: u32,
    count: u32,
    bytes: []const u8,
    /// For each 64 bytes: zero, sent, landed, acknowledged.
    units: []u8,
};

/// The first row of the range that job `j` returns when it has `count` rows. The ranges have all
/// positions, and some cross the line between the faces 0, 1 and the faces 2, 3.
pub fn rangeFirst(j: u32, count: u32) u32 {
    return (j * 11 + count * 5) % (33 - count);
}

/// The bytes of a range as the host must have them: for each tile the rows of the range in face 0,
/// face 1, face 2 and face 3. The faces hold the rows that belong to them, 32 bytes each.
pub fn expectedRange(a: Allocator, job: u32, tiles: u32, first: u32, count: u32) Allocator.Error![]u8 {
    const out = try a.alloc(u8, tiles * count * 64);
    var at: usize = 0;
    for (0..tiles) |t| for (0..4) |face| for (first..first + count) |row| {
        if (row / 16 != face / 2) continue;
        for (0..32) |k| {
            const word = machine.tileWord(3, job, @intCast(t), @intCast((face * 512 + row % 16 * 32 + k) / 4));
            out[at] = @truncate(word >> @intCast(8 * (k % 4)));
            at += 1;
        }
    };
    std.debug.assert(at == out.len);
    return out;
}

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

pub const Stats = struct {
    ticks: u64 = 0,
    data_writes: u32 = 0,
    flag_writes: u32 = 0,
    /// Writes that went while the reader still had weights to read.
    overlapped: u32 = 0,
    rounds: u32 = 0,
};

const Order = machine.Machine.Order;

pub const Harness = struct {
    allocator: Allocator,
    c: Config,
    o: service.Options,
    l1: []u8,
    sims: [4]Sim,
    cpus: [4]sim.Cpu,
    images: service.Images,
    rng: std.Random.DefaultPrng,
    ex: *machine.Machine,
    mx: *mt.Model,
    active: Active = .none,
    phase: Phase = .idle,
    stats: Stats = .{},
    arena: std.heap.ArenaAllocator,
    host: []u8,

    // The second request initiator.
    regs1: [10]u32 = @splat(0),
    busy1: u32 = 0,
    writes: [16]Write = @splat(.{}),
    wr_acks: u32 = 0,
    /// The last word of the buffer or of the flag that the core stored and did not read back.
    dirty: ?u32 = null,

    // The round that the host started.
    kind: service.Kind = .stop,
    go: u32 = 0,
    round: u32 = 0,
    jobs: u32 = 0,
    expected: []Expected = &.{},
    flag_address: u64 = 0,
    sent_data: u32 = 0,
    last_landed: u32 = 0,
    reset_seen: u32 = 0,
    done_writes: u32 = 0,
    ended_seen: [3]bool = @splat(false),
    experts: []const machine.Job = &.{},
    matrices: []const mt.Job = &.{},

    pub fn init(allocator: Allocator, c: Config) !*Harness {
        const h = try allocator.create(Harness);
        errdefer allocator.destroy(h);
        var o = options(c.size);
        if (c.gated) {
            o.weights = .bfp4;
            o.act = .silu_product;
        }
        var images = try service.build(allocator, o);
        errdefer images.deinit(allocator);
        const l1 = try allocator.alloc(u8, sim.l1_size);
        errdefer allocator.free(l1);
        @memset(l1, 0);
        const host = try allocator.alloc(u8, host_size);
        errdefer allocator.free(host);
        @memset(host, poison);
        const empty: firmware_image = .{ .entry = 0, .segments = &.{} };
        const ex = try machine.Machine.init(allocator, .{
            .o = expertOptions(o),
            .jobs = &.{},
            .seed = c.seed,
            .timing = c.timing,
            .quiet = c.quiet,
            .l1 = l1,
        }, .{ .reader = empty, .unpack = empty, .math = empty, .pack = empty });
        errdefer ex.deinit();
        const mx = try mt.Model.init(allocator, .{
            .o = matrixOptions(o),
            .seed = c.seed,
            .timing = c.timing,
            .quiet = c.quiet,
            .l1 = l1,
        }, .{ .reader = empty, .unpack = empty, .math = empty, .pack = empty });
        errdefer mx.deinit();
        h.* = .{
            .allocator = allocator,
            .c = c,
            .o = o,
            .l1 = l1,
            .sims = undefined,
            .cpus = undefined,
            .images = images,
            .rng = std.Random.DefaultPrng.init(c.seed +% 77),
            .ex = ex,
            .mx = mx,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .host = host,
        };
        var n: usize = 0;
        errdefer for (h.sims[0..n]) |*s| s.deinit();
        for (&h.sims, 0..) |*s, i| {
            s.* = try Sim.initShared(allocator, l1);
            s.max_steps = std.math.maxInt(u64);
            s.bus = .{ .ctx = h, .id = @intCast(i), .load = busLoad, .store = busStore, .watch = busWatch, .watch_load = watchLoad };
            n += 1;
        }
        for ([_]firmware_image{ images.reader, images.unpack, images.math, images.pack }, 0..) |image, i| {
            for (image.segments) |seg| @memcpy(l1[seg.address..][0..seg.bytes.len], seg.bytes);
            h.cpus[i] = .{ .pc = image.entry };
        }
        return h;
    }

    pub fn deinit(h: *Harness) void {
        const allocator = h.allocator;
        for (&h.sims) |*s| s.deinit();
        h.ex.deinit();
        h.mx.deinit();
        h.arena.deinit();
        h.images.deinit(allocator);
        allocator.free(h.l1);
        allocator.free(h.host);
        allocator.destroy(h);
    }

    fn fail(h: *const Harness, comptime fmt: []const u8, args: anytype) Error {
        if (!h.c.quiet) std.debug.print("service model, step {d}: " ++ fmt ++ "\n", .{h.stats.ticks} ++ args);
        return error.CheckFailed;
    }

    fn rand(h: *Harness, max: u32) u32 {
        if (max == 0) return 0;
        return h.rng.random().intRangeAtMost(u32, 0, max);
    }

    fn write32(h: *Harness, address: u32, v: u32) void {
        std.mem.writeInt(u32, h.l1[address..][0..4], v, .little);
    }

    fn read32(h: *const Harness, address: u32) u32 {
        return std.mem.readInt(u32, h.l1[address..][0..4], .little);
    }

    fn head(h: *const Harness, comptime name: []const u8) u32 {
        return h.read32(h.o.args + @offsetOf(Header, name));
    }

    fn tilesOf(h: *const Harness, job: u32) u32 {
        return switch (h.kind) {
            .expert => h.o.latent / 32,
            else => 4 * h.matrices[job].blocks,
        };
    }

    // What the host does.

    pub const Round = struct {
        kind: service.Kind,
        go: u32,
        /// One expert for each job of an expert round.
        experts: []const u32 = &.{},
        /// The sizes of the jobs of a matrix round.
        specs: []const mt.Spec = &.{},
        /// The rows that each job returns.
        rows: []const u32 = &.{},
    };

    /// Writes a round to the memory of the tile like the host does, with `go` last.
    pub fn start(h: *Harness, r: Round) !void {
        if (h.phase != .idle) return h.fail("a round starts before the last one ended", .{});
        _ = h.arena.reset(.retain_capacity);
        const a = h.arena.allocator();
        h.kind = r.kind;
        h.active = .none;
        h.dirty = null;
        @memset(h.host, poison);
        const n: u32 = switch (r.kind) {
            .expert => @intCast(r.experts.len),
            .matrix => @intCast(r.specs.len),
            .stop, .hyper => 0,
        };
        h.jobs = n;
        switch (r.kind) {
            .expert => {
                const o = h.o;
                const tiles = o.latent / 32 * expert.tile_bytes;
                const jobs = try a.alloc(machine.Job, n);
                var at: u32 = 0x80000;
                for (jobs, r.experts) |*j, e| {
                    j.* = .{ .x = at, .y = at + tiles, .e = e };
                    at += 2 * tiles;
                }
                h.experts = jobs;
                try h.ex.setJobs(jobs);
                h.ex.writeJobs();
                h.ex.resetState();
            },
            .matrix => {
                const buf = try a.alloc(mt.Job, matrix.max_jobs);
                const jobs = try mt.layout(r.specs, buf);
                h.matrices = jobs;
                try h.mx.setJobs(jobs);
                h.mx.writeJobs();
                h.mx.resetState();
            },
            .stop, .hyper => {},
        }
        try h.writeRows(a, r);
        h.write32(h.o.args + @offsetOf(Header, "kind"), @backingInt(r.kind));
        h.write32(h.o.args + @offsetOf(Header, "jobs"), n);
        h.flag_address = host_base + flag_at;
        h.write32(h.o.args + @offsetOf(Header, "host_flag"), @truncate(h.flag_address));
        h.write32(h.o.args + @offsetOf(Header, "host_flag") + 4, bit60 | @as(u32, @intCast(h.flag_address >> 32)));
        h.sent_data = 0;
        h.last_landed = 0;
        h.reset_seen = 0;
        h.ended_seen = @splat(false);
        h.go = r.go;
        h.write32(h.o.args + @offsetOf(Header, "go"), r.go);
        h.phase = .go;
    }

    /// Writes the ranges of rows. The first range sits just before the line of 2^32 bytes.
    fn writeRows(h: *Harness, a: Allocator, r: Round) !void {
        const args = h.o.args;
        var list: std.ArrayList(Expected) = .empty;
        var cursor: u32 = first_row_at;
        var entry: u32 = 0;
        for (0..h.jobs) |j| {
            const count: u32 = if (j < r.rows.len) r.rows[j] else 0;
            const experts = h.kind == .expert;
            h.write32(args + service.counts_offset + 4 * @as(u32, @intCast(j)), if (experts) count else @intFromBool(count != 0));
            if (experts) {
                // Expert jobs return each asked row on its own.
                for (0..count) |k| {
                    const row: u32 = @intCast((k * 7 + j) % 32);
                    const tiles = h.tilesOf(@intCast(j));
                    const address = host_base + cursor;
                    const at = args + service.entries_offset + entry * @sizeOf(service.Entry);
                    h.write32(at, row);
                    h.write32(at + 4, @truncate(address));
                    h.write32(at + 8, bit60 | @as(u32, @intCast(address >> 32)));
                    h.write32(at + 12, 0);
                    const units = try a.alloc(u8, tiles);
                    @memset(units, 0);
                    const bytes = try expectedRange(a, @intCast(j), tiles, row, 1);
                    try list.append(a, .{ .address = address, .tiles = tiles, .job = @intCast(j), .first = row, .count = 1, .bytes = bytes, .units = units });
                    cursor += std.mem.alignForward(u32, tiles * 64, 0x1000);
                    entry += 1;
                }
            } else if (count != 0) {
                const first = rangeFirst(@intCast(j), count);
                const tiles = h.tilesOf(@intCast(j));
                const address = host_base + cursor;
                const at = args + service.entries_offset + entry * @sizeOf(service.Entry);
                h.write32(at, first);
                h.write32(at + 4, @truncate(address));
                h.write32(at + 8, bit60 | @as(u32, @intCast(address >> 32)));
                h.write32(at + 12, service.entryShape(count));
                const units = try a.alloc(u8, tiles * count);
                @memset(units, 0);
                const bytes = try expectedRange(a, @intCast(j), tiles, first, count);
                try list.append(a, .{ .address = address, .tiles = tiles, .job = @intCast(j), .first = first, .count = count, .bytes = bytes, .units = units });
                cursor += std.mem.alignForward(u32, tiles * count * 64, 0x1000);
                entry += 1;
            }
        }
        if (cursor > flag_at) return h.fail("the rows do not fit in the memory of the host", .{});
        h.expected = list.items;
    }

    fn hostFlag(h: *const Harness) u32 {
        return std.mem.readInt(u32, h.host[flag_at..][0..4], .little);
    }

    // Running the cores.

    pub const Sched = struct {
        order: Order,
        at: usize = 0,
        left: u32 = 0,
        core: u8 = 0,
        rr: std.Random.DefaultPrng,

        pub fn init(order: Order) Sched {
            return .{ .order = order, .rr = std.Random.DefaultPrng.init(switch (order) {
                .random => |r| r.seed,
                else => 0,
            }) };
        }

        pub fn next(s: *Sched, frozen: u8) u8 {
            while (true) {
                switch (s.order) {
                    .fixed => |seq| {
                        s.core = seq[s.at % seq.len];
                        s.at += 1;
                    },
                    .random => |r| {
                        if (s.left == 0) {
                            s.core = s.rr.random().intRangeAtMost(u8, 0, 3);
                            s.left = s.rr.random().intRangeAtMost(u32, 1, r.run);
                        }
                        s.left -= 1;
                    },
                }
                if (frozen >> @intCast(s.core) & 1 == 0) return s.core;
            }
        }
    };

    fn step(h: *Harness, core: u8) !void {
        h.stats.ticks += 1;
        h.ex.stats.ticks = h.stats.ticks;
        h.mx.stats.ticks = h.stats.ticks;
        try h.sims[core].tick(&h.cpus[core]);
        for (0..h.c.timing.rate) |_| try h.advance();
    }

    fn advance(h: *Harness) !void {
        switch (h.active) {
            .expert => try h.ex.advance(),
            .matrix => try h.mx.advance(),
            else => {},
        }
        try h.advanceNet();
    }

    /// Runs the cores, those whose bit is set in `frozen` do not run, until the host sees the flag
    /// of the round. Then checks the round. `limit` is the most steps.
    pub fn finish(h: *Harness, sched: *Sched, frozen: u8, limit: u64) !void {
        const until = h.stats.ticks + limit;
        while (h.hostFlag() != h.go) {
            if (h.stats.ticks >= until) return h.stuck();
            try h.step(sched.next(frozen));
        }
        for (0..300) |_| try h.advance();
        try h.checkRound();
    }

    /// Runs the cores that are not frozen for `steps` steps.
    pub fn spin(h: *Harness, sched: *Sched, frozen: u8, steps: u32) !void {
        for (0..steps) |_| try h.step(sched.next(frozen));
    }

    /// Runs a round: starts it, runs the cores and checks it.
    pub fn run(h: *Harness, r: Round, order: Order) !void {
        try h.start(r);
        var sched = Sched.init(order);
        try h.finish(&sched, 0, 400_000_000);
    }

    /// Runs the stop round. All four programs end and TRISC2 sets the done word.
    pub fn stop(h: *Harness, go: u32, order: Order) !void {
        try h.start(.{ .kind = .stop, .go = go });
        var sched = Sched.init(order);
        var spent: u64 = 0;
        while (true) {
            var all = true;
            for (h.cpus) |c| all = all and c.done;
            if (all) break;
            if (spent >= 100_000_000) return h.stuck();
            spent += 1;
            try h.step(sched.next(0));
        }
        for (0..300) |_| try h.advance();
        if (h.done_writes != 1 or h.read32(h.o.done) != 1) return h.fail("done written {d} times", .{h.done_writes});
        for (h.ended_seen) |s| if (!s) return h.fail("a core did not end in the stop round", .{});
        for (h.writes) |w| if (w.live) return h.fail("a write is open after the stop", .{});
    }

    fn stuck(h: *Harness) Error {
        if (!h.c.quiet) std.debug.print("stuck: pcs {x} {x} {x} {x}, phase {s}, sent {d}, acks {d}, landed {d}, round {d}\n", .{
            h.cpus[0].pc,
            h.cpus[1].pc,
            h.cpus[2].pc,
            h.cpus[3].pc,
            @tagName(h.phase),
            h.sent_data,
            h.wr_acks,
            h.head("landed"),
            h.round,
        });
        return error.CheckFailed;
    }

    fn checkRound(h: *Harness) !void {
        if (h.phase != .running) return h.fail("the host sees the flag in phase {s}", .{@tagName(h.phase)});
        switch (h.active) {
            .expert => try h.ex.finalChecks(false),
            .matrix => try h.mx.finalChecks(false),
            else => return h.fail("a round without a kind", .{}),
        }
        var flag_open: u32 = 0;
        for (h.writes) |w| if (w.live) {
            if (!w.flag) return h.fail("a write of data is still open when the host sees the flag", .{});
            flag_open += 1;
        };
        for (h.expected) |e| for (e.units) |u| if (u != 3) return h.fail("job {d} rows from {d} are not complete", .{ e.job, e.first });
        if (h.head("landed") != h.jobs) return h.fail("landed is {d} for {d} jobs", .{ h.head("landed"), h.jobs });
        if (h.head("finished") != h.round) return h.fail("finished is {d} in round {d}", .{ h.head("finished"), h.round });
        const w = h.o.args + service.state_offset;
        if (h.read32(w + @offsetOf(service.Writer, "sent")) != h.sent_data) return h.fail("the program counts {d} writes, the host saw {d}", .{ h.read32(w + @offsetOf(service.Writer, "sent")), h.sent_data });
        if (h.wr_acks -% h.read32(w + @offsetOf(service.Writer, "ack_base")) + flag_open != h.sent_data + 1) return h.fail("{d} acknowledgements for {d} writes", .{ h.wr_acks -% h.read32(w + @offsetOf(service.Writer, "ack_base")), h.sent_data + 1 });
        // Every byte of the host memory is poison or what the row has.
        var covered: u32 = 0;
        for (h.expected) |e| {
            const at: u32 = @intCast(e.address - host_base);
            for (e.bytes, 0..) |want, i| {
                if (h.host[at + i] != want) return h.fail("host byte {d} of job {d} rows from {d} is {x}, not {x}", .{ i, e.job, e.first, h.host[at + i], want });
            }
            covered += @intCast(e.bytes.len);
        }
        var other: u32 = 0;
        for (h.host, 0..) |b, i| if (b != poison and !(i >= flag_at and i < flag_at + 4)) {
            other += 1;
        };
        // A row that is poison by chance would show here as missing, which the loop above has caught.
        if (other > covered) return h.fail("the host memory has {d} bytes that no row owns", .{other - covered});
        h.stats.rounds += 1;
        h.phase = .idle;
    }

    // The bus of a core.

    fn self(ctx: *anyopaque) *Harness {
        return @ptrCast(@alignCast(ctx));
    }

    fn inArea(address: u32, lo: u32, size: u32) bool {
        return address -% lo < size;
    }

    fn busLoad(ctx: *anyopaque, id: u8, address: u32) Error!u32 {
        const h = self(ctx);
        if (id != 0 and (h.phase == .go or h.phase == .resetting)) return h.fail("core {d} reads {x} before the round starts", .{ id, address });
        if (sim.niu_window.contains(address)) {
            if (id != 0) return h.fail("core {d} reads the network interface", .{id});
            const off = address - sim.niu_window.base;
            if (off == 0x148) return machine.own_node | 0xab_c000;
            if (off == 0x204) return h.wr_acks;
            if (off >= 0x800 and off < 0x900) return h.niu1Load(off - 0x800);
        }
        return switch (h.active) {
            .expert => machine.Machine.busLoad(h.ex, id, address),
            .matrix => mt.Model.busLoad(h.mx, id, address),
            else => h.fail("core {d} reads {x} outside a round", .{ id, address }),
        };
    }

    fn busStore(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const h = self(ctx);
        if (id != 0 and (h.phase == .go or h.phase == .resetting)) return h.fail("core {d} writes {x} before the round starts", .{ id, address });
        if (sim.niu_window.contains(address)) {
            if (id != 0) return h.fail("core {d} writes the network interface", .{id});
            const off = address - sim.niu_window.base;
            if (off >= 0x800 and off < 0x900) return h.niu1Store(off - 0x800, v);
        }
        return switch (h.active) {
            .expert => machine.Machine.busStore(h.ex, id, address, v),
            .matrix => mt.Model.busStore(h.mx, id, address, v),
            else => h.fail("core {d} writes {x} outside a round", .{ id, address }),
        };
    }

    fn watchLoad(ctx: *anyopaque, id: u8, address: u32) Error!void {
        const h = self(ctx);
        if (h.c.hide_loads) return;
        if (id == 0 and h.dirty == address) h.dirty = null;
    }

    fn busWatch(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const h = self(ctx);
        if (address >= sim.local_base) return;
        const o = h.o;
        if (inArea(address, o.staging, service.staging_bytes)) {
            if (id != 0) return h.fail("core {d} stores into the buffer at {x}", .{ id, address });
            h.dirty = address;
            return;
        }
        if (address == o.done) {
            if (id != 3 or v != 1 or h.active != .stop) return h.fail("done written by core {d} with {d}", .{ id, v });
            h.done_writes += 1;
            for (h.ended_seen) |s| if (!s) return h.fail("done before every core is at its end", .{});
            return;
        }
        const rel = address -% o.args;
        if (rel < service.args_bytes) {
            if (try h.watchArgs(id, rel, v)) return;
        }
        return switch (h.active) {
            .expert => machine.Machine.busWatch(h.ex, id, address, v),
            .matrix => mt.Model.busWatch(h.mx, id, address, v),
            else => h.fail("core {d} stores at {x} outside a round", .{ id, address }),
        };
    }

    /// Checks a store into the args area. Returns true when the store is not for the models of
    /// the programs.
    fn watchArgs(h: *Harness, id: u8, rel: u32, v: u32) Error!bool {
        const H = Header;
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
                if (id != 0) return h.fail("round written by core {d}", .{id});
                if (h.phase != .resetting and !(h.phase == .go)) return h.fail("round written in phase {s}", .{@tagName(h.phase)});
                if (v != h.round + 1) return h.fail("round goes from {d} to {d}", .{ h.round, v });
                for (resets) |r| if (h.read32(h.o.args + r) != 0) return h.fail("round starts with the counter at {d} not zero", .{r});
                if (h.head("kind") != @backingInt(h.kind) or h.head("go") != h.go) return h.fail("round starts with a wrong kind or go", .{});
                h.round = v;
                h.phase = .running;
                h.active = switch (h.kind) {
                    .expert => .expert,
                    .matrix => .matrix,
                    .stop, .hyper => .stop,
                };
                return true;
            }
            if (rel == @offsetOf(H, "landed") and h.phase == .running) {
                if (id != 3) return h.fail("landed written by core {d}", .{id});
                if (v != h.last_landed + 1) return h.fail("landed goes from {d} to {d}", .{ h.last_landed, v });
                const have: u32 = switch (h.active) {
                    .expert => h.ex.y_landed,
                    else => h.mx.stats.tiles_landed,
                };
                const need: u32 = switch (h.active) {
                    .expert => h.o.latent / 32 * v,
                    else => h.mx.p.tiles[v],
                };
                if (have < need) return h.fail("landed {d} with {d} of {d} tiles in L1", .{ v, have, need });
                h.last_landed = v;
                return true;
            }
            if (rel == @offsetOf(H, "finished")) {
                if (id != 3 or h.phase != .running) return h.fail("finished written by core {d} in phase {s}", .{ id, @tagName(h.phase) });
                if (v != h.round) return h.fail("finished is {d} in round {d}", .{ v, h.round });
                for (0..3) |i| if (h.read32(h.o.args + @offsetOf(H, "ended") + 4 * @as(u32, @intCast(i))) == 0) return h.fail("finished before core {d} ended", .{i});
                return true;
            }
            for (resets) |r| if (rel == r) {
                if (h.phase == .go or h.phase == .resetting) {
                    if (id != 0 or v != 0) return h.fail("core {d} stores {d} in a counter before the round starts", .{ id, v });
                    if (h.phase == .go) try h.firstReset();
                    h.phase = .resetting;
                    return true;
                }
                if (h.phase == .running and h.active == .stop and rel >= @offsetOf(H, "ended") and rel < @offsetOf(H, "ended") + 12) {
                    const i = (rel - @offsetOf(H, "ended")) / 4;
                    if (id != i or v != 1 or h.ended_seen[i]) return h.fail("ended {d} written by core {d}", .{ i, id });
                    h.ended_seen[i] = true;
                    return true;
                }
                if (h.phase == .idle) return h.fail("core {d} stores in the header outside a round", .{id});
                return false;
            };
            if (rel == @offsetOf(H, "go") or rel == @offsetOf(H, "kind") or rel == @offsetOf(H, "jobs") or rel == @offsetOf(H, "port") or rel >= @offsetOf(H, "host_flag")) {
                return h.fail("core {d} stores into the header word {d} of the host", .{ id, rel });
            }
            return false;
        }
        if (rel < service.state_offset) return h.fail("core {d} stores into the tables of the host at {d}", .{ id, rel });
        const off = rel - service.state_offset;
        if (off < @sizeOf(service.Writer)) {
            if (id != 0) return h.fail("core {d} stores into the words of NCRISC", .{id});
            if (off == @offsetOf(service.Writer, "sent")) {
                if (v != 0 and v != h.sent_data) return h.fail("sent is {d} and the host saw {d} writes", .{ v, h.sent_data });
            }
            return true;
        }
        if (off >= @offsetOf(service.Private, "flag") and off < @offsetOf(service.Private, "rounds")) {
            if (id != 0) return h.fail("core {d} stores the flag word", .{id});
            if (v != h.go) return h.fail("the flag word gets {d}, not {d}", .{ v, h.go });
            h.dirty = h.o.args + rel;
            return true;
        }
        const which = (off - @offsetOf(service.Private, "rounds")) / 64;
        if (id != which + 1) return h.fail("core {d} stores into the private words of core {d}", .{ id, which + 1 });
        if (v != h.round and v != h.round + 0) return h.fail("a TRISC core takes round {d} in round {d}", .{ v, h.round });
        return true;
    }

    /// The first store of the counters. The cores of the round before must have ended it.
    fn firstReset(h: *Harness) !void {
        if (h.round == 0) return;
        for (1..3) |i| if (h.read32(h.o.args + @offsetOf(Header, "ended") + 4 * @as(u32, @intCast(i))) == 0) return h.fail("the counters are reset before core {d} ended the round", .{i});
        if (h.head("finished") != h.round) return h.fail("the counters are reset before TRISC2 ended the round", .{});
    }

    // The second request initiator.

    fn niu1Load(h: *Harness, off: u32) Error!u32 {
        if (off == 0x40) return @intFromBool(h.busy1 > 0);
        return h.fail("the program reads the field {x} of the second initiator", .{off});
    }

    fn niu1Store(h: *Harness, off: u32, v: u32) Error!void {
        if (off <= 0x24 and off % 4 == 0) {
            if (h.busy1 > 0) return h.fail("field {x} written while the start register is busy", .{off});
            h.regs1[off / 4] = v;
        } else if (off == 0x40) {
            if (h.busy1 > 0) return h.fail("start while the start register is busy", .{});
            if (v != 1) return h.fail("start register written with {d}", .{v});
            try h.startWrite();
        } else return h.fail("the program writes the network interface at {x}", .{off + 0x800});
    }

    fn startWrite(h: *Harness) Error!void {
        const r = h.regs1;
        const o = h.o;
        if (h.phase != .running) return h.fail("a write starts in phase {s}", .{@tagName(h.phase)});
        if (r[7] != service.write_ctrl) return h.fail("write control {x}", .{r[7]});
        if (r[6] != service.write_id << 10) return h.fail("write tag {x}", .{r[6]});
        if (r[5] != service.host_tile) return h.fail("a write goes to the coordinates {x}, not to {x}", .{ r[5], service.host_tile });
        if (r[2] != machine.own_node) return h.fail("the acknowledgement goes to {x}", .{r[2]});
        if (r[1] != 0 or r[9] != 0) return h.fail("target high word {x}, length high {x}", .{ r[1], r[9] });
        if (r[4] & 0xfc00_0000 != bit60) return h.fail("host address bits {x} are not the ones that the driver gives", .{r[4]});
        const address = (@as(u64, r[4] & 0x03ff_ffff) << 32) | r[3];
        var open: u32 = 0;
        var free: ?usize = null;
        for (h.writes, 0..) |w, i| {
            if (w.live) open += 1 else if (free == null) free = i;
        }
        if (free == null) return h.fail("more than 16 writes are open", .{});
        if (h.dirty != null) return h.fail("the word {x} was stored and not read back before the send", .{h.dirty.?});
        var w: Write = .{ .live = true, .src = r[0], .len = r[8], .address = address, .wait = h.rand(h.c.net.read) };
        if (r[8] == 4 and r[0] == o.args + service.state_offset + @offsetOf(service.Private, "flag")) {
            w.flag = true;
            if (address != h.flag_address) return h.fail("the flag goes to {x}, not to {x}", .{ address, h.flag_address });
            for (h.expected) |e| for (e.units) |u| if (u != 3) return h.fail("the flag is sent before job {d} rows from {d} are acknowledged", .{ e.job, e.first });
            for (h.writes) |q| if (q.live) return h.fail("the flag is sent with a write open", .{});
            h.stats.flag_writes += 1;
        } else {
            if (inArea(r[0], o.staging, service.staging_bytes) == false or r[0] % 64 != 0) return h.fail("a write reads {x}, which is not a buffer", .{r[0]});
            if (r[8] == 0 or r[8] % 64 != 0 or r[8] > service.slot_bytes) return h.fail("a write of {d} bytes", .{r[8]});
            if ((r[0] - o.staging) / service.slot_bytes != (r[0] + r[8] - 1 - o.staging) / service.slot_bytes) return h.fail("a write crosses a buffer", .{});
            var found: ?u32 = null;
            for (h.expected, 0..) |e, i| {
                if (address >= e.address and address + r[8] <= e.address + e.bytes.len) found = @intCast(i);
            }
            const i = found orelse return h.fail("a write of {d} bytes goes to {x}, which no row owns", .{ r[8], address });
            const e = h.expected[i];
            if ((address - e.address) % (64 * e.count) != 0 or r[8] % (64 * e.count) != 0) return h.fail("a write starts or ends inside a tile of the range", .{});
            w.expect = i;
            w.unit = @intCast((address - e.address) / 64);
            for (0..r[8] / 64) |u| {
                if (e.units[w.unit + u] != 0) return h.fail("job {d} rows from {d} are written twice", .{ e.job, e.first });
                e.units[w.unit + u] = 1;
            }
            h.sent_data += 1;
            h.stats.data_writes += 1;
            const reading = switch (h.active) {
                .expert => h.ex.issued < h.ex.chunk_done.len,
                .matrix => h.mx.issued < h.mx.chunk_done.len,
                else => false,
            };
            if (reading) h.stats.overlapped += 1;
        }
        h.writes[free.?] = w;
        h.busy1 = 1 + h.rand(h.c.timing.busy);
    }

    fn advanceNet(h: *Harness) Error!void {
        if (h.busy1 > 0) h.busy1 -= 1;
        for (&h.writes) |*w| {
            if (!w.live) continue;
            if (w.wait > 0) {
                w.wait -= 1;
                continue;
            }
            switch (w.stage) {
                .queued => {
                    @memcpy(w.data[0..w.len], h.l1[w.src..][0..w.len]);
                    if (w.flag) {
                        if (std.mem.readInt(u32, w.data[0..4], .little) != h.go) return h.fail("the flag write reads {d}, not {d}", .{ std.mem.readInt(u32, w.data[0..4], .little), h.go });
                    } else {
                        const e = h.expected[w.expect];
                        for (0..w.len) |i| {
                            const want = e.bytes[w.unit * 64 + i];
                            if (w.data[i] != want) return h.fail("job {d} rows from {d} byte {d} is {x} when the network reads it, not {x}", .{ e.job, e.first, w.unit * 64 + i, w.data[i], want });
                        }
                    }
                    w.stage = .read;
                    w.wait = h.rand(h.c.net.land);
                },
                .read => {
                    if (w.address < host_base or w.address + w.len > host_base + host_size) return h.fail("a write goes to {x}, outside the memory of the host", .{w.address});
                    @memcpy(h.host[@intCast(w.address - host_base)..][0..w.len], w.data[0..w.len]);
                    if (!w.flag) for (0..w.len / 64) |u| {
                        h.expected[w.expect].units[w.unit + u] = 2;
                    };
                    w.stage = .landed;
                    w.wait = h.rand(h.c.net.ack);
                },
                .landed => {
                    h.wr_acks +%= 1;
                    if (!w.flag) for (0..w.len / 64) |u| {
                        h.expected[w.expect].units[w.unit + u] = 3;
                    };
                    w.live = false;
                },
            }
        }
    }
};

const firmware_image = @import("../../riscv64/firmware.zig").Image;

fn expertOptions(o: service.Options) expert.Options {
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
    };
}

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

const fixed_orders = [_][]const u8{
    &.{ 0, 1, 2, 3 },
    &.{ 3, 2, 1, 0 },
    &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3 },
    &.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0 },
    &.{ 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 3 },
    &.{ 2, 2, 2, 2, 2, 2, 3, 3, 1, 0 },
};

fn exRound(experts: []const u32, rows: []const u32, go: u32) Harness.Round {
    return .{ .kind = .expert, .go = go, .experts = experts, .rows = rows };
}

fn mxRound(specs: []const mt.Spec, rows: []const u32, go: u32) Harness.Round {
    return .{ .kind = .matrix, .go = go, .specs = specs, .rows = rows };
}

test "tensix service the stop round ends all four programs at once" {
    for (fixed_orders, 0..) |order, i| {
        const h = try Harness.init(gpa, .{ .size = small, .seed = i + 1 });
        defer h.deinit();
        try h.stop(7, .{ .fixed = order });
    }
}

const row_counts = [_][]const u32{
    &.{0},
    &.{1},
    &.{16},
    &.{32},
    &.{ 3, 0, 32 },
    &.{ 0, 0 },
};

test "tensix service expert rounds with every count of rows" {
    for (row_counts, 0..) |rows, i| {
        const h = try Harness.init(gpa, .{ .size = small, .seed = i + 1 });
        defer h.deinit();
        const experts = [_]u32{ 0, 1, 0 };
        try h.run(exRound(experts[0..rows.len], rows, 1), .{ .fixed = fixed_orders[i % fixed_orders.len] });
        try h.stop(2, .{ .fixed = &.{ 0, 1, 2, 3 } });
    }
}

test "tensix service matrix rounds with every count of rows" {
    const specs = [_]mt.Spec{ mt.spec(2, 8, 0, 0), mt.spec(3, 9, 1, 1), mt.spec(1, 8, 2, 0) };
    for (row_counts, 0..) |rows, i| {
        const h = try Harness.init(gpa, .{ .size = small, .seed = i + 1 });
        defer h.deinit();
        try h.run(mxRound(specs[0..rows.len], rows, 1), .{ .fixed = fixed_orders[i % fixed_orders.len] });
        try h.stop(2, .{ .fixed = &.{ 0, 1, 2, 3 } });
    }
}

test "tensix service a round without jobs" {
    const h = try Harness.init(gpa, .{ .size = tiny });
    defer h.deinit();
    try h.run(exRound(&.{}, &.{}, 1), .{ .fixed = &.{ 0, 1, 2, 3 } });
    try h.run(mxRound(&.{}, &.{}, 2), .{ .fixed = &.{ 0, 1, 2, 3 } });
    try h.run(exRound(&.{0}, &.{2}, 3), .{ .fixed = &.{ 0, 1, 2, 3 } });
    try h.stop(4, .{ .fixed = &.{ 0, 1, 2, 3 } });
}

test "tensix service rounds of both kinds in a mixed order" {
    for (0..6) |s| {
        const h = try Harness.init(gpa, .{ .size = tiny, .seed = s + 11 });
        defer h.deinit();
        var rng = std.Random.DefaultPrng.init(s + 100);
        const r = rng.random();
        var go: u32 = 1;
        for (0..24) |_| {
            var experts: [4]u32 = undefined;
            var specs: [4]mt.Spec = undefined;
            var rows: [4]u32 = undefined;
            const n = r.intRangeAtMost(u32, 0, 4);
            for (0..4) |i| {
                experts[i] = r.intRangeAtMost(u32, 0, 3);
                const w = r.intRangeAtMost(u32, 0, 2);
                specs[i] = mt.spec(1 + w, 8 + (w & 1), w, r.intRangeAtMost(u32, 0, 2));
                rows[i] = if (r.intRangeAtMost(u32, 0, 3) == 0) 0 else r.intRangeAtMost(u32, 0, 32);
            }
            const order: Order = .{ .random = .{ .seed = r.int(u64), .run = r.intRangeAtMost(u32, 1, 40) } };
            if (r.boolean()) {
                try h.run(exRound(experts[0..n], rows[0..n], go), order);
            } else {
                try h.run(mxRound(specs[0..n], rows[0..n], go), order);
            }
            go += 1 + r.intRangeAtMost(u32, 0, 3);
        }
        try h.stop(go, .{ .random = .{ .seed = s, .run = 7 } });
    }
}

test "tensix service rows of a long expert cross the line of 4 GiB" {
    const h = try Harness.init(gpa, .{ .size = mid, .seed = 5 });
    defer h.deinit();
    try h.run(exRound(&.{ 0, 1 }, &.{ 4, 4 }, 1), .{ .random = .{ .seed = 3, .run = 9 } });
    try h.stop(2, .{ .fixed = &.{ 0, 1, 2, 3 } });
}

test "tensix service the network may be fast or slow" {
    const nets = [_]Net{
        .{ .read = 0, .land = 0, .ack = 0 },
        .{ .read = 400, .land = 400, .ack = 400 },
        .{ .read = 0, .land = 0, .ack = 600 },
        .{ .read = 600, .land = 0, .ack = 0 },
    };
    for (nets, 0..) |net, i| {
        const h = try Harness.init(gpa, .{ .size = tiny, .seed = i + 1, .net = net });
        defer h.deinit();
        try h.run(exRound(&.{ 0, 1, 2 }, &.{ 9, 32, 5 }, 1), .{ .random = .{ .seed = i, .run = 11 } });
        try h.run(mxRound(&.{ mt.spec(2, 9, 0, 0), mt.spec(1, 8, 1, 1) }, &.{ 20, 7 }, 2), .{ .random = .{ .seed = i, .run = 11 } });
        try h.stop(3, .{ .fixed = &.{ 0, 1, 2, 3 } });
    }
}

test "tensix service writes go while the weights are still read" {
    const h = try Harness.init(gpa, .{ .size = small, .seed = 2 });
    defer h.deinit();
    try h.run(exRound(&.{ 0, 1, 2, 3 }, &.{ 32, 32, 32, 32 }, 1), .{ .random = .{ .seed = 4, .run = 13 } });
    try std.testing.expect(h.stats.overlapped > 0);
    try std.testing.expectEqual(@as(u32, 1), h.stats.flag_writes);
}

test "tensix service a TRISC core that is late still takes the next round" {
    for ([_]u8{ 0b0010, 0b0100, 0b1000, 0b1110 }) |late| {
        const h = try Harness.init(gpa, .{ .size = tiny, .seed = late });
        defer h.deinit();
        try h.run(exRound(&.{ 0, 1 }, &.{ 4, 4 }, 1), .{ .fixed = &.{ 0, 1, 2, 3 } });
        try h.start(mxRound(&.{mt.spec(2, 8, 0, 0)}, &.{3}, 2));
        var sched = Harness.Sched.init(.{ .fixed = &.{ 0, 1, 2, 3 } });
        try h.spin(&sched, late, 30_000);
        try h.finish(&sched, 0, 100_000_000);
        try h.stop(3, .{ .fixed = &.{ 3, 2, 1, 0 } });
    }
}

test "tensix service a flag write needs every row acknowledged" {
    const h = try Harness.init(gpa, .{ .size = tiny, .net = .{ .read = 50, .land = 50, .ack = 900 } });
    defer h.deinit();
    try h.run(exRound(&.{ 0, 1 }, &.{ 6, 6 }, 1), .{ .fixed = &.{ 0, 0, 0, 0, 0, 0, 1, 2, 3 } });
}

test "tensix service refuses a word that the network could read before it is stored" {
    const h = try Harness.init(gpa, .{ .size = tiny, .hide_loads = true, .quiet = true });
    defer h.deinit();
    try std.testing.expectError(error.CheckFailed, h.run(exRound(&.{0}, &.{1}, 1), .{ .fixed = &.{ 0, 1, 2, 3 } }));
}

test "tensix service images stay small and have no call without a target" {
    for ([_]Size{ full, small }) |s| {
        var images = try service.build(gpa, options(s));
        defer images.deinit(gpa);
        for ([_]firmware_image{ images.reader, images.unpack, images.math, images.pack }) |image| {
            const bytes = image.segments[0].bytes;
            try std.testing.expect(bytes.len < 32 * 1024);
            const words = try gpa.alloc(u32, bytes.len / 4);
            defer gpa.free(words);
            for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            try rv32_run.checkWords(words);
            for (words) |w| try std.testing.expect(w != 0xef);
        }
    }
}

test "tensix service refuses areas that overlap and buffers that are not aligned" {
    var o = options(small);
    o.staging = o.args + 0x100;
    try std.testing.expectError(error.AreasOverlap, service.build(gpa, o));
    o = options(small);
    o.done = o.args;
    try std.testing.expectError(error.AreasOverlap, service.build(gpa, o));
    o = options(small);
    o.staging += 32;
    try std.testing.expectError(error.StagingMisaligned, service.build(gpa, o));
    o = options(small);
    o.ring += 32;
    try std.testing.expectError(error.RingMisaligned, service.build(gpa, o));
}

test "tensix service writes the ELF files when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var images = try service.build(gpa, options(full));
    defer images.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]firmware_image{ images.reader, images.unpack, images.math, images.pack }) |core, image| {
        var name: [32]u8 = undefined;
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "service.{s}.elf", .{core}), .data = bytes });
    }
}

const gated_small: Size = .{ .latent = 640, .hidden = 256 };
const gated_tiny: Size = .{ .latent = 640, .hidden = 128 };

test "tensix service gated expert rounds with every count of rows" {
    for (row_counts, 0..) |rows, i| {
        const h = try Harness.init(gpa, .{ .size = gated_small, .seed = i + 1, .gated = true });
        defer h.deinit();
        const experts = [_]u32{ 0, 1, 0 };
        try h.run(exRound(experts[0..rows.len], rows, 1), .{ .fixed = fixed_orders[i % fixed_orders.len] });
        try h.stop(2, .{ .fixed = &.{ 0, 1, 2, 3 } });
    }
}

test "tensix service gated and matrix rounds in a mixed order" {
    const specs = [_]mt.Spec{ mt.spec(2, 8, 0, 0), mt.spec(3, 9, 1, 1) };
    for (0..4) |s| {
        const h = try Harness.init(gpa, .{ .size = gated_tiny, .seed = s + 3, .gated = true });
        defer h.deinit();
        var go: u32 = 1;
        for (0..6) |k| {
            const order: Order = .{ .random = .{ .seed = s * 10 + k, .run = @intCast(5 + k) } };
            if (k % 2 == 0) {
                try h.run(exRound(&.{ 0, 1 }, &.{ 4, 32 }, go), order);
            } else {
                try h.run(mxRound(&specs, &.{ 8, 16 }, go), order);
            }
            go += 1;
        }
        try h.stop(go, .{ .fixed = &.{ 0, 1, 2, 3 } });
    }
}
