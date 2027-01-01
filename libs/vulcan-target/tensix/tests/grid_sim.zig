//! A model of all tiles of a card that run the programs of grid.zig: a tile of tile.zig for each,
//! the network between them, and eight banks of card memory. All five images of every tile run, and
//! the values are real. Packets take random times and land in any order. A write reads its source
//! only when it lands, so a buffer that a tile fills again too soon gives wrong values.
//!
//! The model stops on a write outside of the areas of `grid.at`, on a request to a tile without the
//! program, on a rectangle with the sender in it, on a register that the programs do not own, and on
//! a word of the arguments that two cores write.

const std = @import("std");
const grid = @import("../grid.zig");
const grid_plan = @import("../grid_plan.zig");
const hyper = @import("../hyper.zig");
const queue = @import("../queue.zig");
const service = @import("../service.zig");
const sim = @import("sim.zig");
const tile = @import("tile.zig");

const at = grid.at;
const Error = sim.Error;
const Allocator = std.mem.Allocator;

pub const cores: grid.Options = .{
    .brisc = .{ .base = 0x1000, .limit = 0x9000, .stack_top = 0xffb0_2000 },
    .ncrisc = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
    .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
    .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
    .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
};

const Kind = enum { land, ack, read, stored };
const Event = struct { when: u64, order: u64 = 0, kind: Kind, tile: usize, from: usize, id: u32, src: u32, dst: u32, len: u32, bank: u32 = 0, cast: bool = false, wrong: bool = false };

fn sooner(_: void, a: Event, b: Event) std.math.Order {
    const o = std.math.order(a.when, b.when);
    return if (o == .eq) std.math.order(a.order, b.order) else o;
}

const Unit = struct {
    regs: [4][18]u32 = @splat(@splat(0)),
    busy_until: [4]u64 = @splat(0),
    open: [16]u8 = @splat(0),
    acks: u32 = 0,
    done: u32 = 0,
};

pub const Timing = struct {
    latency: u32 = 60,
    spread: u32 = 200,
    /// The longest time of an access to card memory.
    card: u32 = 600,
    busy: u32 = 3,
    tile: tile.Timing = .{},
    /// One of so many turns of a tile is lost, more for some tiles, so the tiles are not in step.
    drag: u32 = 4,
};

/// One thing that goes wrong. The number counts the packets to `grid.at.factors` and above.
pub const Fault = union(enum) {
    none,
    no_ack: u32,
    lost: u32,
    flipped: u32,
    /// The n-th read of card memory never comes back.
    lost_read: u32,
    /// The tile never starts.
    dead: usize,
    /// Every n-th packet takes this much longer.
    late: struct { every: u32, time: u32 },
};

pub const Net = struct {
    gpa: Allocator,
    plan: grid_plan.Plan,
    images: grid.Images,
    tiles: []*tile.Tile,
    units: []Unit,
    banks: [8][]u8,
    owners: [][@sizeOf(grid.Args) / 4]?u8,
    dead: ?usize = null,
    now: u64 = 0,
    events: std.PriorityQueue(Event, void, sooner) = .empty,
    count: u64 = 0,
    packets: u32 = 0,
    reads: u32 = 0,
    rng: std.Random.DefaultPrng,
    timing: Timing,
    fault: Fault = .none,
    quiet: bool = false,
    channels: u16 = 0,
    /// The tile that got the wrong bit.
    hit: ?usize = null,

    pub fn init(gpa: Allocator, plan: grid_plan.Plan, timing: Timing, seed: u64) !*Net {
        const n = try gpa.create(Net);
        const count = plan.tiles.len;
        n.* = .{
            .gpa = gpa,
            .plan = plan,
            .images = try grid.build(gpa, cores),
            .tiles = try gpa.alloc(*tile.Tile, count),
            .units = try gpa.alloc(Unit, count),
            .banks = undefined,
            .owners = try gpa.alloc([@sizeOf(grid.Args) / 4]?u8, count),
            .rng = .init(seed),
            .timing = timing,
        };
        @memset(n.units, .{});
        for (&n.banks) |*b| {
            b.* = try gpa.alloc(u8, plan.card.end - plan.card.first);
            @memset(b.*, 0x5a);
        }
        const o: hyper.Options = .{ .ncrisc = cores.ncrisc, .unpack = cores.unpack, .math = cores.math, .pack = cores.pack, .brisc = cores.brisc, .args = at.args, .done = at.done };
        for (n.tiles, 0..) |*t, i| {
            t.* = try .init(gpa, n.images, o, 0, seed *% 131 +% i, timing.tile);
            t.*.outer = .{ .ctx = n, .tile = i, .load = load, .store = store, .watch = watch, .pack = pack };
        }
        return n;
    }

    pub fn deinit(n: *Net) void {
        const gpa = n.gpa;
        for (n.tiles) |t| t.deinit();
        for (n.banks) |b| gpa.free(b);
        n.images.deinit(gpa);
        n.events.deinit(gpa);
        gpa.free(n.tiles);
        gpa.free(n.units);
        gpa.free(n.owners);
        gpa.destroy(n);
    }

    fn fail(n: *const Net, comptime fmt: []const u8, a: anytype) Error {
        if (!n.quiet) std.debug.print("grid model, time {d}: " ++ fmt ++ "\n", .{n.now} ++ a);
        return error.CheckFailed;
    }

    // What the host does.

    pub fn readTile(n: *const Net, t: usize, address: u32, out: []u8) Error!void {
        @memcpy(out, n.tiles[t].l1[address..][0..out.len]);
    }

    pub fn writeTile(n: *Net, t: usize, address: u32, bytes: []const u8) Error!void {
        @memcpy(n.tiles[t].l1[address..][0..bytes.len], bytes);
    }

    pub fn readBank(n: *const Net, bank: u3, offset: u32, out: []u8) Error!void {
        @memcpy(out, n.banks[bank][offset - n.plan.card.first ..][0..out.len]);
    }

    pub fn writeBank(n: *Net, bank: u3, offset: u32, bytes: []const u8) Error!void {
        @memcpy(n.banks[bank][offset - n.plan.card.first ..][0..bytes.len], bytes);
    }

    pub fn prepare(n: *Net) !void {
        try grid_plan.write(n.plan, n);
    }

    /// Starts the programs with the arguments of the plan. The host has written the lists.
    pub fn start(n: *Net) Error!void {
        for (n.tiles, n.plan.tiles, 0..) |t, p, i| {
            @memcpy(t.l1[at.args..][0..@sizeOf(grid.Args)], std.mem.asBytes(&p.args));
            std.mem.writeInt(u32, t.l1[at.done..][0..4], 0, .little);
            for (&t.cpus, t.images) |*c, image| c.* = .{ .pc = image.entry };
            t.quiet = n.quiet;
            n.owners[i] = @splat(null);
        }
        if (n.fault == .dead) n.dead = n.fault.dead;
    }

    pub fn args(n: *const Net, t: usize) grid.Args {
        return std.mem.bytesToValue(grid.Args, n.tiles[t].l1[at.args..][0..@sizeOf(grid.Args)]);
    }

    pub fn done(n: *const Net, t: usize) u32 {
        return std.mem.readInt(u32, n.tiles[t].l1[at.done..][0..4], .little);
    }

    /// Runs until all tiles have ended. As on a card, the first error code stops the run.
    pub fn run(n: *Net, max: u64) Error!bool {
        const last = n.now + max;
        while (true) {
            n.now += 1;
            if (n.now > last) return n.fail("no end", .{});
            while (n.events.peek()) |e| {
                if (e.when > n.now) break;
                n.finish(n.events.pop().?);
            }
            var left = false;
            for (n.tiles, 0..) |t, i| {
                if (n.dead == i) {
                    left = true;
                    continue;
                }
                if (n.done(i) == 1 and t.cpus[4].done) continue;
                left = true;
                if (n.done(i) > 1) return false;
                if (n.timing.drag != 0 and n.rand(n.timing.drag + @as(u32, @intCast(i % 5))) == 0) continue;
                try t.burst();
            }
            if (!left) break;
        }
        if (n.events.count() != 0) return n.fail("a packet is on its way at the end", .{});
        for (n.tiles, n.units, 0..) |t, u, i| {
            for (n.args(i).ended[0..4]) |e| if (e != 1) return n.fail("a core of tile {d} still runs", .{i});
            for (t.cpus) |c| if (!c.done) {
                // Between the word that says so and the last instruction.
                for (0..2000) |_| try t.burst();
                break;
            };
            try t.settled();
            for (u.open[0..10], 0..) |c, id| if (c != 0) return n.fail("tile {d} has requests with ID {d} open", .{ i, id });
        }
        return true;
    }

    fn rand(n: *Net, most: u32) u32 {
        return n.rng.random().uintAtMost(u32, most);
    }

    fn push(n: *Net, e: Event) Error!void {
        n.count += 1;
        var x = e;
        x.order = n.count;
        try n.events.push(n.gpa, x);
    }

    fn delay(n: *Net) u64 {
        return n.now + n.timing.latency + n.rand(n.timing.spread);
    }

    fn finish(n: *Net, e: Event) void {
        const l1 = n.tiles[e.tile].l1;
        const u = &n.units[e.tile];
        switch (e.kind) {
            .land => {
                @memcpy(l1[e.dst..][0..e.len], n.tiles[e.from].l1[e.src..][0..e.len]);
                if (e.wrong) l1[e.dst + e.len / 2 + 3] ^= 0x40;
                u.done +%= 1;
            },
            .ack => {
                u.acks +%= 1;
                u.open[e.id] -%= 1;
            },
            .read => {
                @memcpy(l1[e.dst..][0..e.len], n.banks[e.bank][e.src - n.plan.card.first ..][0..e.len]);
                u.open[e.id] -%= 1;
            },
            .stored => {
                @memcpy(n.banks[e.bank][e.dst - n.plan.card.first ..][0..e.len], l1[e.src..][0..e.len]);
                u.acks +%= 1;
                u.open[e.id] -%= 1;
            },
        }
    }

    // The registers of the network interface.

    fn self(ctx: *anyopaque) *Net {
        return @ptrCast(@alignCast(ctx));
    }

    const ncrisc = 0;
    const brisc = 4;

    fn load(ctx: *anyopaque, i: usize, core: u8, off: u32) Error!u32 {
        const n = self(ctx);
        const u = &n.units[i];
        if (core != ncrisc and core != brisc) return n.fail("core {d} reads the network interface", .{core});
        if (off == 0x148) return n.plan.tiles[i].at.word() | 0xab_c000;
        if (off == 0x204) return u.acks;
        if (off == 0x200 + 4 * 49) return u.done;
        if (off >= 0x240 and off < 0x280) return u.open[(off - 0x240) / 4];
        if (off & 0x7ff == 0x40 and off < 0x2000) return @intFromBool(u.busy_until[off >> 11] > n.now);
        return n.fail("load of network register {x}", .{off});
    }

    fn store(ctx: *anyopaque, i: usize, core: u8, off: u32, v: u32) Error!void {
        const n = self(ctx);
        const u = &n.units[i];
        if (off == 0x60) {
            const own: u32 = if (core == ncrisc) 0x1f else 1 << 8 | 1 << 9 | 1 << queue.cast_id;
            if (v & ~own != 0) return n.fail("core {d} clears the counters {x}", .{ core, v });
            for (&u.open, 0..) |*c, id| if (v >> @intCast(id) & 1 != 0) {
                c.* = 0;
            };
            return;
        }
        const buf = off >> 11;
        const reg = off & 0x7ff;
        const right = if (core == ncrisc) buf == 0 else core == brisc and (buf == 1 or buf == 3);
        if (!right or reg > 0x40 or reg % 4 != 0) return n.fail("core {d} stores to network register {x}", .{ core, off });
        if (u.busy_until[buf] > n.now) return n.fail("network register {x} written while a request leaves", .{off});
        if (reg != 0x40) {
            u.regs[buf][reg / 4] = v;
            return;
        }
        if (v != 1) return n.fail("command {x}", .{v});
        try n.issue(i, buf);
        u.busy_until[buf] = n.now + n.rand(n.timing.busy);
    }

    const Area = struct { u32, u32 };

    fn inside(areas: []const Area, address: u32, len: u32) bool {
        for (areas) |a| if (address >= a[0] and address + len <= a[1]) return true;
        return false;
    }

    /// Where packets of other tiles can land.
    const landing = [_]Area{
        .{ at.start, at.start + 4 },         .{ at.go, at.go + 4 },
        .{ at.over, at.over + 4 },           .{ at.ready, at.words_end },
        .{ at.factors, at.low },             .{ at.low, at.low + at.low_bytes },
        .{ at.received[0], at.received[1] }, .{ at.received[1], at.end },
    };
    /// Where data of card memory can land.
    const reading = [_]Area{ .{ at.residual, at.n }, .{ at.y, at.received[0] } };

    fn issue(n: *Net, i: usize, buf: usize) Error!void {
        const u = &n.units[i];
        const r = u.regs[buf];
        const own = n.plan.tiles[i].at.word();
        const len = r[8];
        const src = r[0];
        const dst = r[3];
        const id = r[6] >> 10;
        if (r[1] != 0 or r[4] != 0 or r[9] != 0 or len == 0 or len > queue.packet_bytes) return n.fail("bad request {any}", .{r});
        if (buf == 0) {
            if (r[7] != 0x10 or r[5] != own or id > 4) return n.fail("bad read {any}", .{r});
            const bank = try n.bankOf(r[2], src, len);
            if (!inside(&reading, dst, len)) return n.fail("read to {x}", .{dst});
            u.open[id] +%= 1;
            n.reads += 1;
            if (n.fault == .lost_read and n.fault.lost_read == n.reads) return;
            return n.push(.{ .when = n.now + n.timing.latency + n.rand(n.timing.card), .kind = .read, .tile = i, .from = i, .id = id, .src = src, .dst = dst, .len = len, .bank = bank });
        }
        if (r[2] != own) return n.fail("acknowledgement to a strange tile {any}", .{r});
        if (buf == 1 and (r[5] & 63) >= 17) {
            if (r[7] != service.write_ctrl or id != 9) return n.fail("bad write to card memory {any}", .{r});
            const bank = try n.bankOf(r[5], dst, len);
            u.open[id] +%= 1;
            return n.push(.{ .when = n.now + n.timing.latency + n.rand(n.timing.card), .kind = .stored, .tile = i, .from = i, .id = id, .src = src, .dst = dst, .len = len, .bank = bank });
        }
        if (!inside(&landing, dst, len) or src % 64 != dst % 64 and len != 4) return n.fail("write to {x}", .{dst});
        if (buf == 1) {
            const channel = std.mem.findScalar(u32, &grid_plan.channel_words, r[7]) orelse return n.fail("control word {x}", .{r[7]});
            n.channels |= @as(u16, 1) << @intCast(channel);
            if (id != 8) return n.fail("write with ID {d}", .{id});
            const to = n.find(r[5]) orelse return n.fail("write to the strange tile {x}", .{r[5]});
            u.open[id] +%= 1;
            return n.packet(i, to, id, src, dst, len, false);
        }
        // The root is the only tile that sends to many.
        if (i != n.tiles.len - 1 or r[7] != queue.cast_ctrl or id != queue.cast_id or r[11] != 0) return n.fail("bad multicast {any}", .{r});
        const x1 = r[5] & 63;
        const y1 = r[5] >> 6 & 63;
        const x0 = r[5] >> 12 & 63;
        const y0 = r[5] >> 18 & 63;
        if (x0 > x1 or y0 > y1) return n.fail("rectangle {x}", .{r[5]});
        u.open[id] +%= 1;
        for (x0..x1 + 1) |x| for (y0..y1 + 1) |y| {
            const to = n.find(@intCast(y << 6 | x)) orelse return n.fail("multicast to the strange tile {d},{d}", .{ x, y });
            if (to == i) return n.fail("the root is in its own rectangle", .{});
            try n.packet(i, to, id, src, dst, len, true);
        };
    }

    fn packet(n: *Net, from: usize, to: usize, id: u32, src: u32, dst: u32, len: u32, is_cast: bool) Error!void {
        const is_data = dst >= at.factors;
        if (is_data) n.packets += 1;
        var when = n.delay();
        var wrong = false;
        var acked = true;
        if (is_data) switch (n.fault) {
            .lost => |k| if (n.packets == k) return,
            .no_ack => |k| acked = n.packets != k,
            .flipped => |k| if (n.packets == k) {
                wrong = true;
                n.hit = to;
            },
            .late => |l| if (n.packets % l.every == 0) {
                when += l.time;
            },
            else => {},
        };
        try n.push(.{ .when = when, .kind = .land, .tile = to, .from = from, .id = id, .src = src, .dst = dst, .len = len, .cast = is_cast, .wrong = wrong });
        if (acked) try n.push(.{ .when = when + n.delay() - n.now, .kind = .ack, .tile = from, .from = to, .id = id, .src = 0, .dst = 0, .len = 0 });
    }

    fn bankOf(n: *const Net, coord: u32, offset: u32, len: u32) Error!u32 {
        const x = coord & 63;
        const y = coord >> 6;
        const card = n.plan.card;
        if (x < 17 or x > 18 or y < 12 or y > 23) return n.fail("card memory at {d},{d}", .{ x, y });
        if (offset < card.first or offset + len > card.end or offset % 64 != 0 or len % 64 != 0) return n.fail("card memory at {x}", .{offset});
        return (x - 17) * 4 + (y - 12) / 3;
    }

    fn find(n: *const Net, coord: u32) ?usize {
        for (n.plan.tiles, 0..) |t, i| if (t.at.word() == coord) return i;
        return null;
    }

    /// The areas that the cores store to.
    const storing = [_]Area{ .{ at.done, at.done + 4 }, .{ at.records, at.hashes + 8 * grid.max_records }, .{ at.start, at.start + 4 }, .{ at.go, at.go + 4 }, .{ at.over, at.over + 4 }, .{ at.own, at.own + 4 } };

    fn watch(ctx: *anyopaque, i: usize, core: u8, address: u32) Error!void {
        const n = self(ctx);
        const word = (address -% at.args) / 4;
        const first = @offsetOf(grid.Args, "begun") / 4;
        if (word < @sizeOf(grid.Args) / 4) {
            if (word != 0 and word < first) return n.fail("core {d} changes argument {d}", .{ core, word });
            if (n.owners[i][word]) |o| if (o != core) return n.fail("word {d} written by the cores {d} and {d}", .{ word, o, core });
            n.owners[i][word] = core;
            return;
        }
        if (!inside(&storing, address, 4) or (core != brisc and !inside(storing[1..2], address, 4))) return n.fail("core {d} stores to {x}", .{ core, address });
    }

    const packing = [_]Area{ .{ at.squares, at.squares + at.factor_bytes }, .{ at.results[0], at.results[1] + grid.narrow_tile }, .{ at.residual, at.n }, .{ at.n, at.partial }, .{ at.partial, at.partial + at.low_bytes }, .{ at.x, at.y } };

    fn pack(ctx: *anyopaque, i: usize, address: u32, len: u32) Error!void {
        const n = self(ctx);
        if (!inside(&packing, address, len)) return n.fail("tile {d} packs to {x}", .{ i, address });
    }
};
