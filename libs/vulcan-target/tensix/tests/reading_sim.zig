//! A model of all tiles of a card that run the images of reading.zig, with host memory, a ring of
//! records and card memory. It is grid_sim.zig with the network requests of the service: reads and
//! writes of host memory, moves inside of a tile and the multicast of the input. The values are real
//! in all kinds of rounds.
//!
//! The model stops when a round of the service touches the memory that hyper rounds keep, when a
//! hyper round writes outside of its areas, and when two cores use one request initiator.

const std = @import("std");
const delta_moves = @import("../delta_moves.zig");
const grid = @import("../grid.zig");
const grid_plan = @import("../grid_plan.zig");
const hyper = @import("../hyper.zig");
const queue = @import("../queue.zig");
const reading = @import("../reading.zig");
const service = @import("../service.zig");
const sim = @import("sim.zig");
const tile = @import("tile.zig");

const Error = sim.Error;
const Allocator = std.mem.Allocator;
const m = reading.map;

/// The places and sizes of the reading engine for the experts of the gated form.
pub const options: reading.Options = .{
    .brisc = .{ .base = 0x1000, .limit = 0x9000, .stack_top = 0xffb0_2000 },
    .queue = .{
        .service = .{
            .reader = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
            .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
            .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
            .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
            .args = 0x29000,
            .staging = 0x2f000,
            .done = 0x31000,
            .ring = 0x40000,
            .hidden_at = 0x73000,
            .latent = 2560,
            .hidden = 640,
            .weights = .bfp4,
            .act = .silu_product,
        },
        .block = 0x32000,
        .landing = 0x7d000,
        .landing_bytes = 0x4000,
        .input = 0x81000,
        .area_bytes = 0x40000,
    },
};
const q = options.queue;
const args_at = q.service.args;
pub const results_at = q.input + 2 * q.area_bytes;

pub const layout: queue.Layout = .{ .jobs = 6, .entries = 32, .own = 6 };
const record_bytes = layout.bytes();
const slots = 2;

/// A line of 2^32 bytes is 36 KiB behind `free_at`, so that some addresses have a carry.
pub const host_base: u64 = 0x4_0000_0000 - free_at - 0x9000;
pub const host_size = 0x90_0000;
const ring_at = 0;
const flags_at = 0x8_0000;
/// The places for the data of the tests.
pub const input_at = 0xa_0000;
pub const free_at = 0x18_0000;

const Kind = enum { land, ack, card_read, card_write, host_read, host_write, bell };
const Event = struct { when: u64, order: u64 = 0, kind: Kind, tile: usize, from: usize = 0, id: u32 = 0, src: u32 = 0, dst: u32 = 0, len: u32 = 0, bank: u32 = 0, host: usize = 0, value: u32 = 0, last: bool = true };

fn sooner(_: void, a: Event, b: Event) std.math.Order {
    const o = std.math.order(a.when, b.when);
    return if (o == .eq) std.math.order(a.order, b.order) else o;
}

const Unit = struct {
    regs: [4][18]u32 = @splat(@splat(0)),
    busy_until: [4]u64 = @splat(0),
    open: [16]u8 = @splat(0),
    acks: u32 = 0,
    arrivals: u32 = 0,
};

pub const Timing = struct { latency: u32 = 60, spread: u32 = 200, card: u32 = 600, host: u32 = 900, busy: u32 = 3, tile: tile.Timing = .{}, drag: u32 = 4 };

pub const Fault = union(enum) {
    none,
    /// The n-th request of a hyper round to host memory or card memory never ends.
    lost: u32,
    /// The cores of a tile stop.
    dead: usize,
    /// BRISC of a tile stops.
    no_brisc: usize,
};

/// What a world is made of. The last tile is the feeder and the root.
pub const Config = struct {
    coords: []const grid_plan.Coord,
    /// Host memory of the caller, and the address of its first byte for the tiles.
    host: []u8,
    host_base: u64,
    /// The banks of card memory hold `bank_bytes` bytes from `bank_first` on.
    bank_first: u32 = 0,
    bank_bytes: usize,
    timing: Timing = .{},
    seed: u64 = 1,
    /// The images run the lists of the delta net too.
    delta: bool = false,
};

pub const World = struct {
    gpa: Allocator,
    coords: []grid_plan.Coord,
    host_base: u64,
    bank_first: u32,
    images: reading.Images,
    tiles: []*tile.Tile,
    units: []Unit,
    host: []u8,
    banks: [8][]u8,
    events: std.PriorityQueue(Event, void, sooner) = .empty,
    count: u64 = 0,
    requests: u32 = 0,
    now: u64 = 0,
    turn: u32 = 0,
    /// The kind of the last round, and whether it runs the lists of the delta net.
    kind: service.Kind = .stop,
    lists: bool = false,
    rng: std.Random.DefaultPrng,
    timing: Timing,
    fault: Fault = .none,
    quiet: bool = false,

    /// The images are in the tiles and no core runs.
    pub fn init(gpa: Allocator, c: Config) !*World {
        const w = try gpa.create(World);
        const n = c.coords.len;
        w.* = .{
            .gpa = gpa,
            .coords = try gpa.dupe(grid_plan.Coord, c.coords),
            .host_base = c.host_base,
            .bank_first = c.bank_first,
            .images = try reading.build(gpa, .{ .queue = options.queue, .brisc = options.brisc, .delta = c.delta }),
            .tiles = try gpa.alloc(*tile.Tile, n),
            .units = try gpa.alloc(Unit, n),
            .host = c.host,
            .banks = undefined,
            .rng = .init(c.seed),
            .timing = c.timing,
        };
        @memset(w.units, .{});
        for (&w.banks) |*b| {
            b.* = try gpa.alloc(u8, c.bank_bytes);
            @memset(b.*, 0x5a);
        }
        const s = q.service;
        const o: hyper.Options = .{ .ncrisc = s.reader, .unpack = s.unpack, .math = s.math, .pack = s.pack, .brisc = options.brisc, .args = m.args, .done = m.done };
        const im: hyper.Images = .{ .ncrisc = w.images.reader, .unpack = w.images.unpack, .math = w.images.math, .pack = w.images.pack, .brisc = w.images.brisc };
        for (w.tiles, 0..) |*t, i| {
            t.* = try .init(gpa, im, o, 0, c.seed *% 131 +% i, c.timing.tile);
            t.*.outer = .{ .ctx = w, .tile = i, .load = load, .store = store, .watch = watch, .pack = packed_to };
            t.*.kind_at = args_at + @offsetOf(service.Header, "kind");
            t.*.fine = true;
        }
        return w;
    }

    /// Starts the cores of all tiles.
    pub fn release(w: *World) void {
        for (w.tiles) |t| for (&t.cpus, t.images) |*c, image| {
            c.* = .{ .pc = image.entry };
        };
    }

    pub fn deinit(w: *World) void {
        const gpa = w.gpa;
        for (w.tiles) |t| t.deinit();
        for (w.banks) |b| gpa.free(b);
        w.images.deinit(gpa);
        w.events.deinit(gpa);
        gpa.free(w.coords);
        gpa.free(w.tiles);
        gpa.free(w.units);
        gpa.destroy(w);
    }

    fn fail(w: *const World, comptime fmt: []const u8, a: anytype) Error {
        if (!w.quiet) std.debug.print("reading model, round {d}, time {d}: " ++ fmt ++ "\n", .{ w.turn, w.now } ++ a);
        return error.CheckFailed;
    }

    // What the host does.

    pub fn writeTile(w: *World, t: usize, address: u32, bytes: []const u8) Error!void {
        @memcpy(w.tiles[t].l1[address..][0..bytes.len], bytes);
    }

    pub fn writeBank(w: *World, bank: u3, offset: u32, bytes: []const u8) Error!void {
        @memcpy(w.banks[bank][offset - w.bank_first ..][0..bytes.len], bytes);
    }

    pub fn readTile(w: *const World, t: usize, address: u32, out: []u8) Error!void {
        @memcpy(out, w.tiles[t].l1[address..][0..out.len]);
    }

    /// Writes what each tile of a plan needs once, for the ring of `round`, and starts the cores.
    pub fn begin(w: *World, plan: grid_plan.Plan, limit: u32) !void {
        try grid_plan.write(plan, w);
        const n = w.tiles.len;
        const rects = splitRects(plan.options.size);
        for (w.tiles, plan.tiles, 0..) |t, *p, i| {
            p.args.limit = limit;
            try w.writeTile(i, m.args, std.mem.asBytes(&p.args));
            @memset(t.l1[args_at..][0..service.args_bytes], 0);
            const header: *align(1) service.Header = @ptrCast(t.l1[args_at..]);
            header.port = @intCast(i % 3);
            const flag_to = w.host_base + flags_at + i * 64;
            header.host_flag = .{ @truncate(flag_to), @truncate(flag_to >> 32) };
            var block: queue.Block = .{ .config = .{
                .ring = .{ @truncate(w.host_base + ring_at), @truncate((w.host_base + ring_at) >> 32) },
                .slot_stride = @intCast(n * record_bytes),
                .record_bytes = record_bytes,
                .slots = slots,
                .tile = @intCast(i),
                .feeder = @intFromBool(i + 1 == n),
                .record_jobs = layout.jobs,
                .own_room = layout.own,
                .area_bytes = q.area_bytes,
                .rects = @splat(0),
                .receivers = @splat(0),
            } };
            if (i + 1 == n) for (rects, &block.config.rects, &block.config.receivers) |r, *rect, *count| {
                rect.* = r.word();
                count.* = r.tiles();
            };
            try w.writeTile(i, q.block, std.mem.asBytes(&block));
        }
        w.release();
    }

    pub const Job = struct { x: u32, weights: u32, a: u32, b: u32, y: u32 = results_at, rows: u32 = 32, to: usize };
    /// The work of a tile. `job` has the words of a matrix job (inner, blocks) or of an expert job
    /// (first, count) in `a` and `b`.
    pub const Task = struct { job: ?Job = null, order: ?reading.Order = null };

    /// Runs a round until all flags are in. False when the time of the model or of a tile is over.
    pub fn round(w: *World, kind: service.Kind, tasks: []const Task, input: []const u8, max: u64) !bool {
        w.turn += 1;
        const slot = (w.turn - 1) % slots;
        @memcpy(w.host[input_at..][0..input.len], input);
        const from = w.host_base + input_at;
        for (tasks, 0..) |task, i| {
            const record = w.host[ring_at + (slot * w.tiles.len + i) * record_bytes ..][0..record_bytes];
            @memset(record, 0);
            const head: *align(1) queue.RecordHeader = @ptrCast(record);
            head.* = .{ .seq = w.turn, .kind = @backingInt(kind), .jobs = @intFromBool(task.job != null), .entries = @intFromBool(task.job != null), .input = .{ @truncate(from), @truncate(from >> 32) }, .input_bytes = @intCast(input.len) };
            if (task.order) |o| @memcpy(record[reading.order_at..][0..@sizeOf(reading.Order)], std.mem.asBytes(&o));
            const job = task.job orelse continue;
            const words = [5]u32{ job.x, job.y, job.weights, job.a, job.b };
            @memcpy(record[queue.Layout.jobs_at..][0..20], std.mem.asBytes(&words));
            std.mem.writeInt(u32, record[layout.countsAt()..][0..4], 1, .little);
            const to = w.host_base + job.to;
            const entry: service.Entry = .{ .first = 0, .address = .{ @truncate(to), @truncate(to >> 32) }, .shape = service.entryShape(job.rows) };
            @memcpy(record[layout.entriesAt()..][0..16], std.mem.asBytes(&entry));
        }
        return w.ringBell(w.turn, max);
    }

    /// Runs a round with lists until all flags are in, one order for each tile.
    pub fn listRound(w: *World, orders: []const delta_moves.Order, max: u64) !bool {
        w.turn += 1;
        const slot = (w.turn - 1) % slots;
        for (orders, 0..) |o, i| {
            const record = w.host[ring_at + (slot * w.tiles.len + i) * record_bytes ..][0..record_bytes];
            @memset(record, 0);
            const head: *align(1) queue.RecordHeader = @ptrCast(record);
            head.* = .{ .seq = w.turn, .kind = @backingInt(service.Kind.hyper), .jobs = 0, .entries = 0, .input = .{ 0, 0 }, .input_bytes = 0 };
            @memcpy(record[reading.order_at..][0..@sizeOf(delta_moves.Order)], std.mem.asBytes(&o));
        }
        return w.ringBell(w.turn, max);
    }

    /// Runs the round `turn` that the host has put in its ring.
    pub fn ringBell(w: *World, turn: u32, max: u64) !bool {
        w.turn = turn;
        const c: *align(1) const queue.Config = @ptrCast(w.tiles[0].l1[q.block..]);
        const record = (@as(u64, c.ring[1]) << 32 | c.ring[0]) - w.host_base + (turn - 1) % c.slots * c.slot_stride;
        const head: *align(1) const queue.RecordHeader = @ptrCast(w.host[@intCast(record)..]);
        if (head.seq != turn) return w.fail("the ring has round {d}", .{head.seq});
        w.kind = @fromBackingInt(head.kind);
        const work = std.mem.readInt(u32, w.host[@intCast(record + reading.order_at)..][0..4], .little);
        w.lists = w.kind == .hyper and work == grid.Work.delta;
        for (w.tiles, 0..) |_, i| try w.push(.{ .when = w.now + 1 + w.rand(300), .kind = .bell, .tile = i, .value = turn });
        return w.run(max);
    }

    /// The input area that the next round uses.
    pub fn areaOf(w: *const World) u32 {
        return q.input + w.turn % 2 * q.area_bytes;
    }

    /// Fills the memory that no program may keep between two rounds with bytes that are no numbers.
    pub fn poison(w: *World) void {
        for (w.tiles) |t| for ([_][2]u32{ .{ q.service.ring, q.landing }, .{ q.input, sim.l1_size } }) |a| @memset(t.l1[a[0]..a[1]], 0xff);
    }

    pub fn args(w: *const World, t: usize) grid.Args {
        return std.mem.bytesToValue(grid.Args, w.tiles[t].l1[m.args..][0..@sizeOf(grid.Args)]);
    }

    fn flag(w: *const World, t: usize) u32 {
        const header: *align(1) const service.Header = @ptrCast(w.tiles[t].l1[args_at..]);
        const at = (@as(u64, header.host_flag[1]) << 32 | header.host_flag[0]) - w.host_base;
        return std.mem.readInt(u32, w.host[@intCast(at)..][0..4], .little);
    }

    fn run(w: *World, max: u64) !bool {
        const last = w.now + max;
        while (true) {
            w.now += 1;
            if (w.now > last) return false;
            while (w.events.peek()) |e| {
                if (e.when > w.now) break;
                w.finish(w.events.pop().?);
            }
            var left = false;
            for (w.tiles, 0..) |t, i| {
                if (w.flag(i) != w.turn) left = true;
                if (w.fault == .dead and w.fault.dead == i) continue;
                if (w.timing.drag != 0 and w.rand(w.timing.drag + @as(u32, @intCast(i % 5))) == 0) continue;
                t.quiet = w.quiet;
                if (w.fault == .no_brisc and w.fault.no_brisc == i) t.cpus[4].done = true;
                try t.burst();
            }
            if (!left) break;
        }
        // The pack core ends the round after the flag.
        for (0..4000) |_| for (w.tiles) |t| try t.burst();
        w.now += 1;
        while (w.events.pop()) |e| w.finish(e);
        for (w.tiles, w.units, 0..) |t, u, i| {
            try t.settled();
            for (u.open, 0..) |c, id| if (c != 0 and id != queue.cast_id) return w.fail("tile {d} has requests with ID {d} open", .{ i, id });
        }
        return true;
    }

    /// A stop round. True when all cores have ended.
    pub fn stop(w: *World, max: u64) !bool {
        w.turn += 1;
        w.kind = .stop;
        w.lists = false;
        const slot = (w.turn - 1) % slots;
        for (w.tiles, 0..) |_, i| {
            const head: *align(1) queue.RecordHeader = @ptrCast(w.host[ring_at + (slot * w.tiles.len + i) * record_bytes ..]);
            head.* = .{ .seq = w.turn, .kind = @backingInt(service.Kind.stop), .jobs = 0, .entries = 0, .input = .{ 0, 0 }, .input_bytes = 0 };
            try w.push(.{ .when = w.now + 1, .kind = .bell, .tile = i, .value = w.turn });
        }
        const last = w.now + max;
        while (w.now < last) {
            w.now += 1;
            while (w.events.peek()) |e| {
                if (e.when > w.now) break;
                w.finish(w.events.pop().?);
            }
            var left = false;
            for (w.tiles) |t| {
                for (t.cpus) |c| left = left or !c.done;
                try t.burst();
            }
            if (!left) return true;
        }
        return false;
    }

    fn rand(w: *World, most: u32) u32 {
        return w.rng.random().uintAtMost(u32, most);
    }

    fn push(w: *World, e: Event) Error!void {
        w.count += 1;
        var x = e;
        x.order = w.count;
        try w.events.push(w.gpa, x);
    }

    fn later(w: *World, spread: u32) u64 {
        return w.now + w.timing.latency + w.rand(spread);
    }

    fn finish(w: *World, e: Event) void {
        const l1 = w.tiles[e.tile].l1;
        const u = &w.units[e.tile];
        switch (e.kind) {
            .land => {
                @memmove(l1[e.dst..][0..e.len], w.tiles[e.from].l1[e.src..][0..e.len]);
                u.arrivals +%= 1;
            },
            .ack => {
                u.acks +%= 1;
                if (e.last) u.open[e.id] -%= 1;
            },
            .card_read => {
                @memcpy(l1[e.dst..][0..e.len], w.banks[e.bank][e.src - w.bank_first ..][0..e.len]);
                u.open[e.id] -%= 1;
            },
            .card_write => {
                @memcpy(w.banks[e.bank][e.dst - w.bank_first ..][0..e.len], l1[e.src..][0..e.len]);
                u.acks +%= 1;
                u.open[e.id] -%= 1;
            },
            .host_read => {
                @memcpy(l1[e.dst..][0..e.len], w.host[e.host..][0..e.len]);
                u.open[e.id] -%= 1;
            },
            .host_write => {
                @memcpy(w.host[e.host..][0..e.len], l1[e.src..][0..e.len]);
                u.acks +%= 1;
                u.open[e.id] -%= 1;
            },
            .bell => {
                std.mem.writeInt(u32, l1[q.block + @offsetOf(queue.Block, "doorbell") ..][0..4], e.value, .little);
                u.arrivals +%= 1;
            },
        }
    }

    // The registers of the network interface.

    fn self(ctx: *anyopaque) *World {
        return @ptrCast(@alignCast(ctx));
    }

    const ncrisc = 0;
    const brisc = 4;

    fn word(w: *const World, i: usize, address: u32) u32 {
        return std.mem.readInt(u32, w.tiles[i].l1[address..][0..4], .little);
    }

    /// True while BRISC of the tile runs a round.
    fn briscWorks(w: *const World, i: usize) bool {
        const a = w.args(i);
        return w.kind == .hyper and a.turn != 0 and a.turn == w.word(i, args_at + @offsetOf(service.Header, "go")) and a.ended[brisc] == 0;
    }

    fn load(ctx: *anyopaque, i: usize, core: u8, off: u32) Error!u32 {
        const w = self(ctx);
        const u = &w.units[i];
        if (core != ncrisc and core != brisc) return w.fail("core {d} reads the network interface", .{core});
        if (off == 0x148) return w.coords[i].word() | 0xab_c000;
        if (off == 0x204) return u.acks;
        if (off == 0x200 + 4 * 49) return u.arrivals;
        if (off >= 0x240 and off < 0x280) return u.open[(off - 0x240) / 4];
        if (off & 0x7ff == 0x40 and off < 0x2000) return @intFromBool(u.busy_until[off >> 11] > w.now);
        return w.fail("load of network register {x}", .{off});
    }

    fn store(ctx: *anyopaque, i: usize, core: u8, off: u32, v: u32) Error!void {
        const w = self(ctx);
        const u = &w.units[i];
        if (off == 0x60) {
            for (&u.open, 0..) |*c, id| if (v >> @intCast(id) & 1 != 0) {
                c.* = 0;
            };
            return;
        }
        const buf = off >> 11;
        const reg = off & 0x7ff;
        // The root of a round with lists reads the input with BRISC.
        const shared = buf == 1 or buf == 3 or (buf == 2 and w.lists and i == w.tiles.len - 1);
        const right = if (core == brisc) shared and w.briscWorks(i) else core == ncrisc and (!shared or !w.briscWorks(i));
        if (!right or buf > 3 or reg > 0x40 or reg % 4 != 0) return w.fail("core {d} of tile {d} stores to network register {x}", .{ core, i, off });
        if (u.busy_until[buf] > w.now) return w.fail("network register {x} written while a request leaves", .{off});
        if (reg != 0x40) {
            u.regs[buf][reg / 4] = v;
            return;
        }
        if (v != 1) return w.fail("command {x}", .{v});
        try w.issue(i, buf);
        u.busy_until[buf] = w.now + w.rand(w.timing.busy);
    }

    const Area = struct { u32, u32 };

    fn inside(areas: []const Area, address: u32, len: u32) bool {
        for (areas) |a| if (address >= a[0] and address + len <= a[1]) return true;
        return false;
    }

    const kept: Area = .{ m.args, m.low + grid.row_blocks * grid.narrow_tile };
    const input_word = q.block + @offsetOf(queue.Block, "input");
    /// Where packets, reads and packs of a hyper round can land.
    const landing = [_]Area{
        .{ m.start, m.start + 4 },                   .{ m.go, m.go + 4 },
        .{ m.ready, m.words_end },                   .{ m.factors, m.factors + grid.at.factor_bytes },
        .{ m.low, m.low + grid.at.low_bytes },       .{ m.received[0], m.received[1] },
        .{ m.received[1], m.end },                   .{ input_word, input_word + 4 },
        .{ q.landing, q.landing + q.landing_bytes },
    };
    const coming = [_]Area{ .{ m.residual, m.residual + grid.at.residual_bytes }, .{ m.y, m.y + 0x1000 }, .{ m.norm, m.norm + 0x800 }, .{ m.down, m.up }, .{ m.up, m.received[0] }, .{ reading.y_parts_at, reading.y_parts_at + 8 * grid.narrow_tile }, .{ q.landing, q.landing + q.landing_bytes } };
    /// The memory of a round with lists: all that a hyper round does not keep.
    const lists_free = [_]Area{ .{ m.low + grid.row_blocks * grid.narrow_tile, q.landing }, .{ q.landing + q.landing_bytes, sim.l1_size } };
    const lists_words = [_]Area{ .{ reading.delta_words.lines, reading.delta_words.own }, .{ input_word, input_word + 4 }, .{ q.landing, q.landing + q.landing_bytes } };
    const packing = [_]Area{
        .{ m.squares, m.squares + grid.at.factor_bytes },     .{ m.results[0], m.results[1] + grid.narrow_tile },
        .{ m.residual, m.residual + grid.at.residual_bytes }, .{ m.n, m.n + 0x4000 },
        .{ m.partial, m.partial + grid.at.low_bytes },        .{ m.x, m.x + 0x1000 },
    };

    /// Checks a write to tile memory against the kind of the round.
    fn allowed(w: *const World, areas: []const Area, address: u32, len: u32) bool {
        if (address + len > sim.l1_size) return false;
        if (w.lists) return inside(&(if (areas.ptr == &packing) lists_free else lists_free ++ lists_words), address, len);
        if (w.kind == .hyper) return inside(areas, address, len);
        return address >= kept[1] or address + len <= kept[0];
    }

    fn issue(w: *World, i: usize, buf: usize) Error!void {
        const u = &w.units[i];
        const r = u.regs[buf];
        const own = w.coords[i].word();
        const len = r[8];
        const id = r[6] >> 10;
        if (r[9] != 0 or len == 0) return w.fail("bad request {any}", .{r});
        if (w.kind == .hyper and (buf == 0 or buf == 2 or (buf == 1 and r[5] == service.host_tile))) {
            w.requests += 1;
            if (w.fault == .lost and w.fault.lost == w.requests) {
                u.open[id] +%= 1;
                return;
            }
        }
        switch (buf) {
            0 => {
                if (r[1] != 0 or r[4] != 0 or r[7] != 0x10 or r[5] != own or id > 7 or len > queue.packet_bytes or len % 64 != 0 or r[0] % 64 != 0) return w.fail("bad read of card memory {any}", .{r});
                const x = r[2] & 63;
                const y = r[2] >> 6;
                if (x < 17 or x > 18 or y < 12 or y > 23) return w.fail("card memory at {d},{d}", .{ x, y });
                const bank = (x - 17) * 4 + (y - 12) / 3;
                if (r[0] < w.bank_first or r[0] - w.bank_first + len > w.banks[bank].len) return w.fail("card memory at {x}", .{r[0]});
                if (!w.allowed(&coming, r[3], len)) return w.fail("read of card memory to {x}", .{r[3]});
                u.open[id] +%= 1;
                return w.push(.{ .when = w.later(w.timing.card), .kind = .card_read, .tile = i, .id = id, .src = r[0], .dst = r[3], .len = len, .bank = bank });
            },
            2 => {
                if (r[2] != service.host_tile or r[4] != 0 or r[5] != own or r[7] != 0 or id < 9) return w.fail("bad read of host memory {any}", .{r});
                const at = try w.hostAt(r[0], r[1], len);
                if (!w.allowed(&coming, r[3], len)) return w.fail("read of host memory to {x}", .{r[3]});
                u.open[id] +%= 1;
                return w.push(.{ .when = w.later(w.timing.host), .kind = .host_read, .tile = i, .id = id, .host = at, .dst = r[3], .len = len });
            },
            1 => {
                if (r[1] != 0 or r[2] != own or r[7] != service.write_ctrl) return w.fail("bad write {any}", .{r});
                u.open[id] +%= 1;
                if (r[5] == service.host_tile) {
                    if (len == 4 and u.open[reading.host_id] != 0) return w.fail("the flag of tile {d} leaves before its data is in host memory", .{i});
                    if (len > 4096) return w.fail("a write of {d} bytes to the host", .{len});
                    const at = try w.hostAt(r[3], r[4], len);
                    return w.push(.{ .when = w.later(w.timing.host), .kind = .host_write, .tile = i, .id = id, .host = at, .src = r[0], .len = len });
                }
                if (r[4] == 0 and r[5] & 63 >= 17 and w.lists) {
                    const bank = ((r[5] & 63) - 17) * 4 + ((r[5] >> 6) - 12) / 3;
                    if (id != reading.host_id or len > queue.packet_bytes or len % 64 != 0 or r[0] % 64 != 0 or r[3] % 64 != 0 or r[3] - w.bank_first + len > w.banks[bank].len) return w.fail("bad write of card memory {any}", .{r});
                    return w.push(.{ .when = w.later(w.timing.card), .kind = .card_write, .tile = i, .id = id, .src = r[0], .dst = r[3], .len = len, .bank = bank });
                }
                if (r[4] != 0 or id != 8) return w.fail("bad write to a tile {any}", .{r});
                const to = w.find(r[5]) orelse return w.fail("write to the strange tile {x}", .{r[5]});
                return w.packet(i, to, id, r[0], r[3], len, true);
            },
            else => {
                if (r[1] != 0 or r[2] != own or r[4] != 0 or r[11] != 0) return w.fail("bad request {any}", .{r});
                if (r[7] == service.write_ctrl) {
                    if (r[5] != own or id != service.move_id) return w.fail("bad move {any}", .{r});
                    u.open[id] +%= 1;
                    return w.packet(i, i, id, r[0], r[3], len, true);
                }
                if (i != w.tiles.len - 1 or r[7] != queue.cast_ctrl or id != queue.cast_id) return w.fail("bad multicast {any}", .{r});
                u.open[id] +%= 1;
                const x1 = r[5] & 63;
                const y1 = r[5] >> 6 & 63;
                for (r[5] >> 12 & 63..x1 + 1) |x| for (r[5] >> 18 & 63..y1 + 1) |y| {
                    const to = w.find(@intCast(y << 6 | x)) orelse return w.fail("multicast to the strange tile {d},{d}", .{ x, y });
                    if (to == i) return w.fail("the root is in its own rectangle", .{});
                    var off: u32 = 0;
                    while (off < len) : (off += queue.packet_bytes) try w.packet(i, to, id, r[0] + off, r[3] + off, @min(queue.packet_bytes, len - off), false);
                };
            },
        }
    }

    fn hostAt(w: *const World, lo: u32, hi: u32, len: u32) Error!usize {
        const address = @as(u64, hi) << 32 | lo;
        if (address < w.host_base or address + len > w.host_base + w.host.len) return w.fail("host memory at {x}", .{address});
        if (lo > lo +% (len - 1)) return w.fail("a request over a line of 2^32 at {x}", .{address});
        return @intCast(address - w.host_base);
    }

    fn packet(w: *World, from: usize, to: usize, id: u32, src: u32, dst: u32, len: u32, last: bool) Error!void {
        if (!w.allowed(&landing, dst, len)) return w.fail("tile {d} writes to {x} of tile {d}", .{ from, dst, to });
        const when = w.later(w.timing.spread);
        try w.push(.{ .when = when, .kind = .land, .tile = to, .from = from, .src = src, .dst = dst, .len = len });
        try w.push(.{ .when = when + w.timing.latency + w.rand(w.timing.spread), .kind = .ack, .tile = from, .id = id, .last = last });
    }

    fn find(w: *const World, coord: u32) ?usize {
        for (w.coords, 0..) |c, i| if (c.word() == coord) return i;
        return null;
    }

    fn watch(ctx: *anyopaque, _: usize, core: u8, address: u32) Error!void {
        const w = self(ctx);
        const hyper_words = [_]Area{ .{ m.args, m.args + @sizeOf(grid.Args) }, .{ m.records, m.done + 4 }, .{ m.start, m.ready }, if (w.lists) .{ reading.delta_words.args, reading.delta_words.end } else .{ 0, 0 } };
        const own = inside(&hyper_words, address, 4);
        if (core == brisc and !own) return w.fail("BRISC stores to {x}", .{address});
        if (w.kind == .hyper) {
            if (!own and !inside(&.{.{ args_at, q.block + @sizeOf(queue.Block) }}, address, 4)) return w.fail("core {d} stores to {x} in a hyper round", .{ core, address });
        } else if (w.kind == .stop) {
            return;
        } else if (core != brisc and address >= kept[0] and address < kept[1]) return w.fail("core {d} stores to {x}, which a hyper round keeps", .{ core, address });
    }

    fn packed_to(ctx: *anyopaque, i: usize, address: u32, len: u32) Error!void {
        const w = self(ctx);
        if (!w.allowed(&packing, address, len)) return w.fail("tile {d} packs to {x}", .{ i, address });
    }
};

/// The three rectangles of the feeder.
pub fn splitRects(size: grid_plan.Size) [3]queue.Rect {
    return switch (size) {
        .all => queue.rects,
        .eight => .{ .{ .x0 = 14, .y0 = 4, .x1 = 14, .y1 = 6 }, .{ .x0 = 14, .y0 = 7, .x1 = 14, .y1 = 8 }, .{ .x0 = 14, .y0 = 9, .x1 = 14, .y1 = 10 } },
    };
}
