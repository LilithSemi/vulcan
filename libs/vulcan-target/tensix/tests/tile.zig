//! A model of one Blackhole tile that computes with real numbers: the five control cores run their
//! images, the three threads of the coprocessor run the words, and the network interface moves
//! bytes between L1 and eight banks of card memory. Units end their work after random delays, so a
//! missing wait gives wrong numbers. Two units that use Dst at the same time are an error.
//!
//! The matrix unit is not modeled word by word: one run of its instruction expander multiplies one
//! tile. The tests of matmul.zig compare those words with a recording.

const std = @import("std");
const sim = @import("sim.zig");
const lanes = @import("lanes.zig");
const machine = @import("machine.zig");
const config = @import("../config.zig");
const encode = @import("../encode.zig");
const data = @import("../hyper_data.zig");
const hyper = @import("../hyper.zig");
const matrix_unit = @import("matrix_unit.zig");

const Error = sim.Error;
const Allocator = std.mem.Allocator;
const Fifo = machine.Fifo;

pub const cores = 5;
const own_node = machine.own_node;

const Adc = struct { x: [2]u32 = .{ 0, 0 }, y: [2]u32 = .{ 0, 0 }, z: [2]u32 = .{ 0, 0 }, w: [2]u32 = .{ 0, 0 } };

/// The work of an unpacker, with the configuration at the time of its word.
const Unpack = struct {
    unit: u1,
    delay: u32,
    base: u32,
    format: u32,
    first: u32,
    count: u32,
    exponents: u32,
    to_dst: bool,
    row: u32,
};

/// `row` is the first row of the half of Dst that the packer reads.
const Pack = struct { delay: u32, address: u32, tile: u32, wide: bool, row: u32 };

const Bank = [1024]f32;

const Thread = struct {
    words: Fifo(u32, 16) = .{},
    /// Words of the instruction expander and of the replay buffer that wait.
    more: Fifo(u32, 80) = .{},
    latch: ?machine.Latch = null,
    wait: u32 = 0,
    skip: u32 = 0,
    load_at: u32 = 0,
    replay: [32]u32 = @splat(0),
    gpr: [64]u32 = @splat(0),
    cfg: [256]u32 = @splat(0),
    mop: [9]u32 = @splat(0),

    fn quiet(t: *const Thread) bool {
        return t.words.len == 0 and t.more.len == 0 and t.latch == null;
    }
};

/// The bits of a wait that hold the word `w`.
fn blockBits(w: u32) u9 {
    return switch (w >> 24) {
        0x50, 0x51, 0x54, 0x5e => 0x001,
        0xa0, 0xa1, 0xa3, 0xa4, 0xa5 => 0x002,
        0x41 => 0x005,
        0x42 => 0x009,
        0x45, 0x58, 0x60 => 0x021,
        0x10, 0x26, 0x37 => 0x040,
        0xb0...0xb6 => 0x080,
        0x70...0x9f => 0x100,
        0xa2, 0xa6 => 0x1ff,
        // The expander runs before the wait. Its words are held one by one, but one run of the
        // matrix unit or of the packer is a single step here.
        0x01 => 0x045,
        else => 0,
    };
}

const Request = struct { active: bool = false, write: bool = false, id: u32 = 0, bank: u32 = 0, off: u32 = 0, at: u32 = 0, len: u32 = 0, delay: u32 = 0 };

/// What a model of many tiles puts in place of the network interface, see grid_sim.zig. The offsets
/// count from the first register of the interface.
pub const Outer = struct {
    ctx: *anyopaque,
    tile: usize,
    load: *const fn (ctx: *anyopaque, tile: usize, core: u8, off: u32) Error!u32,
    store: *const fn (ctx: *anyopaque, tile: usize, core: u8, off: u32, v: u32) Error!void,
    /// A store of a core to L1, and the bytes that the packer writes.
    watch: *const fn (ctx: *anyopaque, tile: usize, core: u8, address: u32) Error!void,
    pack: *const fn (ctx: *anyopaque, tile: usize, address: u32, len: u32) Error!void,
};

pub const Timing = struct { read: u32 = 300, write: u32 = 300, unit: u32 = 60, word: u32 = 2, rate: u32 = 2 };

pub const Tile = struct {
    gpa: Allocator,
    l1: []u8,
    banks: [8][]u8,
    images: [cores]@import("../../riscv64/firmware.zig").Image,
    sims: [cores]sim.Sim,
    cpus: [cores]sim.Cpu,
    rng: std.Random.DefaultPrng,
    timing: Timing,
    args: u32,
    done: u32,
    quiet: bool = false,
    /// Drops this word of a thread, to see that a test fails without it.
    drop: ?struct { thread: usize, word: u32 } = null,

    threads: [3]Thread = @splat(.{}),
    adc: [3]Adc = @splat(.{}),
    sems: [8]struct { v: u8 = 0, max: u8 = 15 } = @splat(.{}),
    cfg: []u32,
    dst: lanes.Dst = .{},
    unit: lanes.Unit = .init(),
    unpacks: Fifo(Unpack, 24) = .{},
    packs: Fifo(Pack, 8) = .{},
    src_a: Fifo(Bank, 2) = .{},
    src_b: Fifo(Bank, 2) = .{},
    ticks: u32 = 0,
    owners: [1024]?u8 = @splat(null),

    regs: [2][16]u32 = @splat(@splat(0)),
    busy: [2]u32 = .{ 0, 0 },
    counters: [16]u32 = @splat(0),
    requests: [12]Request = @splat(.{}),
    products: u32 = 0,
    outer: ?Outer = null,
    /// The address of the kind word of a program that also has rounds of experts and matrices. They
    /// use the two halves of Dst in turn, while one unit works on one half.
    kind_at: ?u32 = null,
    /// The matrix unit also takes FP32 tiles on both sides. Then it has the exact arithmetic of the
    /// hardware.
    fine: bool = false,

    pub fn init(gpa: Allocator, im: hyper.Images, o: hyper.Options, bank_bytes: usize, seed: u64, timing: Timing) !*Tile {
        const t = try gpa.create(Tile);
        const l1 = try gpa.alloc(u8, sim.l1_size);
        // Old bytes in L1 and in card memory must not matter.
        @memset(l1, 0xa5);
        t.* = .{
            .gpa = gpa,
            .l1 = l1,
            .banks = undefined,
            .images = .{ im.ncrisc, im.unpack, im.math, im.pack, im.brisc },
            .sims = undefined,
            .cpus = undefined,
            .rng = .init(seed),
            .timing = timing,
            .args = o.args,
            .done = o.done,
            .cfg = try gpa.alloc(u32, 0x4000),
        };
        @memset(t.cfg, 0);
        for (&t.banks) |*b| {
            b.* = try gpa.alloc(u8, bank_bytes);
            @memset(b.*, 0x5a);
        }
        for (&t.sims, 0..) |*s, i| {
            s.* = try sim.Sim.initShared(gpa, l1);
            s.max_steps = std.math.maxInt(u64);
            s.bus = .{ .ctx = t, .id = @intCast(i), .load = busLoad, .store = busStore, .watch = busWatch };
        }
        for (t.images) |image| for (image.segments) |seg| @memcpy(l1[seg.address..][0..seg.bytes.len], seg.bytes);
        return t;
    }

    pub fn deinit(t: *Tile) void {
        const gpa = t.gpa;
        for (&t.sims) |*s| s.deinit();
        for (t.banks) |b| gpa.free(b);
        gpa.free(t.cfg);
        gpa.free(t.l1);
        gpa.destroy(t);
    }

    fn fail(t: *const Tile, comptime fmt: []const u8, a: anytype) Error {
        if (!t.quiet) std.debug.print("tile model, step {d}: " ++ fmt ++ "\n", .{t.ticks} ++ a);
        return error.CheckFailed;
    }

    fn rand(t: *Tile, max: u32) u32 {
        return if (max == 0) 0 else t.rng.random().intRangeAtMost(u32, 0, max);
    }

    /// Writes a stream to the banks in the way that the host does.
    pub fn spread(t: *Tile, address: u32, bytes: []const u8, chunk: u32) void {
        var i: u32 = 0;
        while (i * chunk < bytes.len) : (i += 1) {
            const s = data.spot(address, i, chunk);
            const part = bytes[i * chunk ..][0..@min(chunk, bytes.len - i * chunk)];
            @memcpy(t.banks[s.bank][s.offset..][0..part.len], part);
        }
    }

    pub fn gather(t: *const Tile, address: u32, out: []u8, chunk: u32) void {
        var i: u32 = 0;
        while (i * chunk < out.len) : (i += 1) {
            const s = data.spot(address, i, chunk);
            const part = out[i * chunk ..][0..@min(chunk, out.len - i * chunk)];
            @memcpy(part, t.banks[s.bank][s.offset..][0..part.len]);
        }
    }

    pub fn run(t: *Tile, list: *const hyper.Args, max_ticks: u32) !void {
        @memcpy(t.l1[t.args..][0..@sizeOf(hyper.Args)], std.mem.asBytes(list));
        std.mem.writeInt(u32, t.l1[t.done..][0..4], 0, .little);
        for (&t.cpus, t.images) |*c, image| c.* = .{ .pc = image.entry };
        const end = t.ticks + max_ticks;
        while (true) {
            var ended = true;
            for (t.cpus) |c| ended = ended and c.done;
            if (ended) break;
            if (t.ticks >= end) {
                const a = t.header();
                return t.fail("stuck: pcs {any}, meet {any}, at {any}, produced {d} consumed {d} ready {d} written {d}, errors {any}", .{ [5]u32{ t.cpus[0].pc, t.cpus[1].pc, t.cpus[2].pc, t.cpus[3].pc, t.cpus[4].pc }, a.meet, a.at, a.produced, a.consumed, a.ready, a.written, a.errors });
            }
            try t.burst();
            for (t.header().errors, 0..) |code, i| if (code != 0) return t.fail("core {d} stopped with code {d}", .{ i, code });
        }
        if (std.mem.readInt(u32, t.l1[t.done..][0..4], .little) != 1) return t.fail("no done word", .{});
        try t.settled();
        for (t.requests) |r| if (r.active) return t.fail("a request is open at the end", .{});
    }

    /// A few instructions of one core, with the units beside it.
    pub fn burst(t: *Tile) Error!void {
        const core = t.rng.random().uintLessThan(usize, cores);
        for (0..1 + t.rand(6)) |_| {
            t.ticks += 1;
            try t.sims[core].tick(&t.cpus[core]);
            for (0..t.timing.rate) |_| try t.advance();
        }
    }

    /// Fails when a word or a unit has work left after the end of the programs.
    pub fn settled(t: *const Tile) Error!void {
        for (t.threads, 0..) |th, i| if (!th.quiet()) return t.fail("thread {d} has words left", .{i});
        if (t.unpacks.len + t.packs.len + t.src_a.len + t.src_b.len != 0) return t.fail("a unit has work left", .{});
    }

    pub fn header(t: *const Tile) hyper.Args {
        return std.mem.bytesToValue(hyper.Args, t.l1[t.args..][0..@sizeOf(hyper.Args)]);
    }

    // The bus of the cores: 0 NCRISC, 1 to 3 TRISC, 4 BRISC.

    fn self(ctx: *anyopaque) *Tile {
        return @ptrCast(@alignCast(ctx));
    }

    fn busLoad(ctx: *anyopaque, id: u8, a: u32) Error!u32 {
        const t = self(ctx);
        if (a == 0xffb1_21f0) return t.ticks;
        if (sim.niu_window.contains(a)) {
            if (t.outer) |o| return o.load(o.ctx, o.tile, id, a - sim.niu_window.base);
            if (id != 0 and id != 4) return t.fail("core {d} reads the network interface", .{id});
            const off = a - sim.niu_window.base;
            if (off == 0x148) return own_node | 0xab_c000;
            if (off == 0x40 or off == 0x840) return @intFromBool(t.busy[off >> 11] > 0);
            if (off >= 0x240 and off < 0x280) return t.counters[(off - 0x240) / 4];
            return t.fail("load of network register {x}", .{off});
        }
        if (id == 0 or id == 4) return t.fail("core {d} loads {x}", .{ id, a });
        const th = &t.threads[id - 1];
        if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) return 0;
            if (off >= 0x20 and off < 0x40) return t.sems[(off - 0x20) / 4].v;
        }
        if (config.cfg.contains(a)) return t.cfg[(a - config.cfg.base) / 4];
        if (config.gpr.contains(a) and a - config.gpr.base < 256) return th.gpr[(a - config.gpr.base) / 4];
        if (config.debug.contains(a)) return 0;
        return t.fail("core {d} loads {x}", .{ id, a });
    }

    fn busStore(ctx: *anyopaque, id: u8, a: u32, v: u32) Error!void {
        const t = self(ctx);
        if (sim.niu_window.contains(a)) {
            const off = a - sim.niu_window.base;
            if (t.outer) |o| return o.store(o.ctx, o.tile, id, off, v);
            const way: usize = if (id == 0) 0 else if (id == 4) 1 else return t.fail("core {d} writes the network interface", .{id});
            if (off == 0x60) return;
            if (off >> 11 != way) return t.fail("core {d} writes network register {x}", .{ id, off });
            if (t.busy[way] > 0) return t.fail("network register {x} written while a request leaves", .{off});
            const reg = off & 0x7ff;
            if (reg == 0x40) return t.issue(way);
            if (reg > 0x24) return t.fail("store to network register {x}", .{off});
            t.regs[way][reg / 4] = v;
            return;
        }
        if (id == 0 or id == 4) return t.fail("core {d} stores to {x}", .{ id, a });
        const n = id - 1;
        const th = &t.threads[n];
        if (config.push.contains(a)) {
            if (t.drop) |d| if (d.thread == n and d.word == v) return;
            if (th.words.full()) return error.Stall;
            th.words.push(v);
        } else if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) {
                if (!th.quiet() or th.wait > 0 or t.unitsBusy(n)) return error.Stall;
            } else if (off >= 0x20 and off < 0x40) {
                const s = &t.sems[(off - 0x20) / 4];
                if (v == 0) s.v += 1 else s.v -= 1;
            } else return t.fail("store to {x}", .{a});
        } else if (config.cfg.contains(a)) {
            t.cfg[(a - config.cfg.base) / 4] = v;
        } else if (config.gpr.contains(a) and a - config.gpr.base < 256) {
            th.gpr[(a - config.gpr.base) / 4] = v;
        } else if (config.mop.contains(a)) {
            th.mop[(a - config.mop.base) / 4] = v;
        } else if (!config.debug.contains(a)) return t.fail("core {d} stores to {x}", .{ id, a });
    }

    fn unitsBusy(t: *const Tile, thread: usize) bool {
        return (thread == 0 and t.unpacks.len != 0) or (thread == 2 and t.packs.len != 0);
    }

    /// A core writes only to its words of the arguments, and a word has one core that writes it.
    fn busWatch(ctx: *anyopaque, id: u8, a: u32, v: u32) Error!void {
        const t = self(ctx);
        if (a >= sim.local_base) return;
        if (t.outer) |o| return o.watch(o.ctx, o.tile, id, a);
        if (a == t.done) {
            if (id != 4 or v != 1) return t.fail("done written by core {d}", .{id});
            return;
        }
        if (a -% t.args >= @offsetOf(hyper.Args, "ops")) return t.fail("core {d} stores at {x}", .{ id, a });
        const w = (a - t.args) / 4;
        if (t.owners[w]) |o| if (o != id) return t.fail("word {d} written by the cores {d} and {d}", .{ w, o, id });
        t.owners[w] = id;
    }

    // Network interface.

    fn issue(t: *Tile, way: usize) Error!void {
        const r = t.regs[way];
        const write = way == 1;
        const ctrl: u32 = if (write) 2 | 1 << 4 | 1 << 7 | 1 << 13 else 0x10;
        const far: u32 = if (write) r[5] else r[2];
        const near: u32 = if (write) r[2] else r[5];
        const off = if (write) r[3] else r[0];
        const at = if (write) r[0] else r[3];
        const id = r[6] >> 10;
        if (r[7] != ctrl or r[1] != 0 or r[4] != 0 or r[9] != 0 or near != own_node) return t.fail("bad request {any}", .{r});
        if (r[8] == 0 or r[8] > 16384 or r[8] % 64 != 0 or off % 64 != 0 or at % 64 != 0) return t.fail("bad size or place {any}", .{r});
        if (id >= 16 or (id >= 8) != write or t.counters[id] != 0) return t.fail("transaction {d} is open", .{id});
        const x = far & 63;
        const y = far >> 6;
        if ((x != 17 and x != 18) or y < 12 or y > 23) return t.fail("request to {d}, {d}", .{ x, y });
        const bank = (x - 17) * 4 + (y - 12) / 3;
        if (off + r[8] > t.banks[bank].len) return t.fail("request behind the end of bank {d}", .{bank});
        for (&t.requests) |*q| if (!q.active) {
            q.* = .{ .active = true, .write = write, .id = id, .bank = bank, .off = off, .at = at, .len = r[8], .delay = t.rand(if (write) t.timing.write else t.timing.read) };
            t.counters[id] += 1;
            t.busy[way] = 1 + t.rand(5);
            return;
        };
        return t.fail("too many requests", .{});
    }

    fn advanceNetwork(t: *Tile) void {
        for (&t.busy) |*b| b.* -|= 1;
        for (&t.requests) |*q| {
            if (!q.active) continue;
            if (q.delay > 0) {
                q.delay -= 1;
                continue;
            }
            const far = t.banks[q.bank][q.off..][0..q.len];
            const near = t.l1[q.at..][0..q.len];
            if (q.write) @memcpy(far, near) else @memcpy(near, far);
            t.counters[q.id] -= 1;
            q.active = false;
        }
    }

    // Threads.

    fn advance(t: *Tile) Error!void {
        t.advanceNetwork();
        try t.advanceUnpack();
        if (t.packs.len != 0) {
            if (t.packs.items[0].delay > 0) t.packs.items[0].delay -= 1 else try t.pack(t.packs.pop());
        }
        for (0..3) |n| try t.advanceThread(n);
    }

    fn released(t: *const Tile, l: machine.Latch) bool {
        for (0..8) |i| {
            if (l.sems >> @intCast(i) & 1 == 0) continue;
            if (l.sem_cond & 1 != 0 and t.sems[i].v == 0) return false;
            if (l.sem_cond & 2 != 0 and t.sems[i].v >= t.sems[i].max) return false;
        }
        for (t.unpacks.items[0..t.unpacks.len]) |u| if (l.cond >> (1 + @as(u4, u.unit)) & 1 != 0) return false;
        return l.cond & 8 == 0 or t.packs.len == 0;
    }

    fn advanceThread(t: *Tile, n: usize) Error!void {
        const th = &t.threads[n];
        if (th.wait > 0) {
            th.wait -= 1;
            return;
        }
        if (th.latch) |l| {
            if (!t.released(l)) {
                const w = if (th.more.len > 0) th.more.items[0] else if (th.words.len > 0) th.words.items[0] else return;
                if (th.skip == 0 and l.block & blockBits(w) != 0) return;
            } else th.latch = null;
        }
        th.wait = t.rand(t.timing.word);
        if (th.more.len > 0) {
            if (try t.exec(n, th.more.items[0])) _ = th.more.pop();
            return;
        }
        if (th.words.len == 0) return;
        const w = th.words.items[0];
        if (th.skip > 0) {
            th.replay[th.load_at] = w;
            th.load_at += 1;
            th.skip -= 1;
        } else if (!try t.exec(n, w)) return;
        _ = th.words.pop();
    }

    fn setCounters(t: *Tile, first: bool, second: bool, pk: bool, comptime name: []const u8, values: [2]?u32) void {
        for (&t.adc, [_]bool{ first, second, pk }) |*a, on| {
            if (!on) continue;
            for (values, 0..) |v, i| if (v) |x| {
                @field(a, name)[i] = x;
            };
        }
    }

    /// Runs one word. Returns false when it must wait.
    fn exec(t: *Tile, n: usize, w: u32) Error!bool {
        const th = &t.threads[n];
        const ins = encode.Instruction.decode(w) orelse return t.fail("thread {d} gets {x}", .{ n, w });
        switch (ins) {
            .nop, .dmanop, .atgetm, .atrelm => {},
            .stallwait => |s| th.latch = .{ .block = s.block_mask, .cond = s.condition_mask },
            .semwait => |s| th.latch = .{ .block = s.block_mask, .sems = s.semaphore_mask, .sem_cond = s.condition_mask },
            .seminit => |s| for (0..8) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                t.sems[i] = .{ .v = s.new_value, .max = s.new_max };
            },
            .semget => |s| for (0..8) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                if (t.sems[i].v == 0) return t.fail("thread {d} gets semaphore {d} at zero", .{ n, i });
                t.sems[i].v -= 1;
            },
            .sempost => |s| for (0..8) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                // A turn that nobody took is a missing wait.
                if (t.sems[i].v != 0 and (i == 3 or i == 4 or i == 6)) return t.fail("thread {d} gives turn {d} twice", .{ n, i });
                t.sems[i].v += 1;
            },
            .setc16 => |s| th.cfg[s.cfg_index] = s.new_value,
            .setdmareg_immediate => |s| {
                const shift: u5 = @intCast(16 * (s.result_half_reg & 1));
                const g = &th.gpr[s.result_half_reg >> 1];
                g.* = g.* & ~(@as(u32, 0xffff) << shift) | @as(u32, s.new_value) << shift;
            },
            .wrcfg => |s| for (0..if (s.is128_bit) 4 else 1) |i| {
                t.cfg[s.cfg_index + i] = th.gpr[s.input_reg + i];
            },
            .rmwcib => |s| {
                const shift: u5 = @intCast(8 * (@backingInt(s.opcode) - 0xb3));
                const c = &t.cfg[s.index4];
                c.* = c.* & ~(@as(u32, s.mask) << shift) | @as(u32, s.new_value & s.mask) << shift;
            },
            .setadcxx => |s| t.setCounters(s.u0, s.u1, s.pk, "x", .{ s.x0_val, s.x1_val }),
            .setadcxy => |s| {
                t.setCounters(s.u0, s.u1, s.pk, "x", .{ if (s.x0) s.x0_val else null, if (s.x1) s.x1_val else null });
                t.setCounters(s.u0, s.u1, s.pk, "y", .{ if (s.y0) s.y0_val else null, if (s.y1) s.y1_val else null });
            },
            .setadczw => |s| {
                t.setCounters(s.u0, s.u1, s.pk, "z", .{ if (s.z0) s.z0_val else null, if (s.z1) s.z1_val else null });
                t.setCounters(s.u0, s.u1, s.pk, "w", .{ if (s.w0) s.w0_val else null, if (s.w1) s.w1_val else null });
            },
            .setadc => |s| {
                if (s.xyzw != 3 or s.channel) return t.fail("counter word {x}", .{w});
                t.setCounters(s.u0, s.u1, s.pk, "w", .{ s.new_value, null });
            },
            .unpacr => |u| return t.unpackWord(n, u),
            .replay => |r| if (r.load) {
                th.skip = r.count;
                th.load_at = r.index;
            } else for (th.replay[r.index..][0..r.count]) |x| th.more.push(x),
            .mop => |m| switch (n) {
                0 => {
                    if (m.template) return t.fail("unexpected expander word", .{});
                    // One word does not count, since the word itself leaves after the expansion.
                    if (th.more.len != 0) return false;
                    for (0..@as(u32, m.count1) + 1) |_| th.more.push(th.mop[3]);
                },
                1 => return t.multiply(),
                else => {
                    if (t.packs.full()) return false;
                    const wide = switch (t.cfg[config.thcon_sec0_reg1_format]) {
                        0x51 => false,
                        0x01 => true,
                        else => |v| return t.fail("pack format {x}", .{v}),
                    };
                    if (wide) try t.recorded(&.{ .{ 68, 0x40000 }, .{ 18, 1 }, .{ 28, 0x1000 }, .{ 24, 0xffff }, .{ 20, 0 } }, th.gpr[16], 0x100);
                    if (th.gpr[28] != 0x40_0000 or th.gpr[29] != 0x1000_0400) return t.fail("strides {x} {x}", .{ th.gpr[28], th.gpr[29] });
                    const at = t.cfg[config.thcon_sec0_reg1_l1_dest_addr] & 0x7fff_ffff;
                    const row = t.cfg[config.dest_target_pack_sec0] & 0xffff;
                    if (row != 0 and (!t.halves() or row != half_rows)) return t.fail("the packer starts at row {x}", .{row});
                    t.packs.push(.{ .delay = t.rand(t.timing.unit), .address = (at + 1) * 16, .tile = t.adc[2].w[0], .wide = wide, .row = row });
                },
            },
            .setrwc => |s| if (s.flip_srcb) {
                _ = t.src_b.pop();
            },
            .zeroacc => |z| {
                if (z.mode == 2 and t.halves()) {
                    const row = half_rows * (z.imm10 & 1);
                    try t.alone(n, "clear", row);
                    t.dst.clearHalf(z.imm10 & 1);
                } else {
                    if (z.mode != 3) return t.fail("clear of a part of Dst", .{});
                    try t.alone(n, "clear", null);
                    t.dst.clear();
                }
            },
            else => {
                if (n != 1) return t.fail("thread {d} runs {s}", .{ n, @tagName(ins) });
                t.unit.offset = th.cfg[config.thread_dest_target_math_offset];
                if (ins == .sfpload or ins == .sfpstore) try t.alone(n, "vector unit", t.unit.offset & half_rows);
                t.unit.step(&t.dst, w) catch |e| return t.fail("vector unit: {s} at {s}", .{ @errorName(e), @tagName(ins) });
            },
        }
        return true;
    }

    /// Compares registers with their values in a recording of the reference library: a tile in FP32
    /// from L1 to Dst, or from Dst to L1.
    fn recorded(t: *const Tile, regs: []const [2]u32, word: u32, want: u32) Error!void {
        for (regs) |r| if (t.cfg[r[0]] != r[1]) return t.fail("register {d} is {x}, the recording has {x}", .{ r[0], t.cfg[r[0]], r[1] });
        if (word != want) return t.fail("word {x}, the recording has {x}", .{ word, want });
    }

    const half_rows = 0x200;

    /// True in a round that uses the halves of Dst in turn.
    fn halves(t: *const Tile) bool {
        const kind = std.mem.readInt(u32, t.l1[(t.kind_at orelse return false)..][0..4], .little);
        return kind == 1 or kind == 2;
    }

    /// Fails when another unit still uses Dst, or its half that starts at `row`.
    fn alone(t: *const Tile, thread: usize, what: []const u8, row: ?u32) Error!void {
        for (t.unpacks.items[0..t.unpacks.len]) |u| if (u.to_dst) return t.fail("{s} of thread {d} while the unpacker writes Dst", .{ what, thread });
        for (t.packs.items[0..t.packs.len]) |p| if (row == null or !t.halves() or p.row == row.?) return t.fail("{s} of thread {d} while the packer reads Dst", .{ what, thread });
    }

    // Units.

    fn unpackWord(t: *Tile, n: usize, u: encode.Unpacr) Error!bool {
        if (n != 0) return t.fail("thread {d} unpacks", .{n});
        if (t.unpacks.full()) return false;
        const th = &t.threads[0];
        const unit: u1 = @intFromBool(u.which_unpacker);
        const sec: usize = if (unit == 0) 0 else 48;
        const ctx = th.cfg[config.thread_unpack_context_offset] >> (8 * @as(u5, unit)) & 1;
        const half: u5 = @intCast(16 * ctx);
        const a = &t.adc[unit];
        const x_dim = if (unit == 0) t.cfg[86] >> half & 0xffff else t.cfg[64 + sec] >> 16;
        const z_dim = t.cfg[65 + sec] >> 16;
        const format = t.cfg[64 + sec] & 0xf;
        const to_dst = unit == 0 and t.cfg[73] >> @intCast(4 + ctx) & 1 != 0;
        const flip = t.cfg[72 + sec] & 0x100 != 0;
        // Weights of 4 bits go to the source register in the form of 8 bits.
        const fine = t.fine and !to_dst and format == 0;
        if (fine) {
            // The registers of the reference library for FP32 in L1 and TF32 in the source registers.
            const want = [_][2]u32{ .{ 57 + 2 * @as(u32, unit), 0x400 }, .{ 64 + 48 * @as(u32, unit), if (unit == 0) 0x10 else 0x100_0010 }, .{ 72 + 48 * @as(u32, unit), if (unit == 0) 0x124 else 0x24 } };
            for (want) |w| if (t.cfg[w[0]] != w[1]) return t.fail("register {d} is {x}, the recording has {x}", .{ w[0], t.cfg[w[0]], w[1] });
        } else if (format != t.cfg[72 + sec] & 0xf and !(format == 7 and t.cfg[72 + sec] & 0xf == 6)) return t.fail("unpack from format {d} to {d}", .{ format, t.cfg[72 + sec] & 0xf });
        const first = (a.w[0] * z_dim + a.z[0]) * x_dim + a.x[0];
        var job: Unpack = .{
            .unit = unit,
            .delay = t.rand(t.timing.unit),
            .base = ((t.cfg[76 + sec + ctx] +% 1) *% 16),
            .format = format,
            .first = first,
            .count = a.x[1] + 1 - a.x[0],
            .exponents = if (format >= 6) (x_dim * z_dim + 255) / 256 * 16 else 0,
            .to_dst = to_dst,
            .row = 0,
        };
        if (to_dst) {
            if (flip or u.flip_src or th.cfg[config.thread_srca_set] != 0) return t.fail("bad setup of the unpack to Dst", .{});
            if (format == 0) try t.recorded(&.{ .{ 57, 0x400 }, .{ 64, 0x10 }, .{ 65, 0x40001 }, .{ 72, 0x20 }, .{ 73, 0xf001f } }, @bitCast(u), 0x42088081);
            if (x_dim != 0x100 or job.count != 256) return t.fail("a face of {d} values", .{job.count});
            const step = (t.cfg[57] & 0xffff) * a.z[1] >> @intCast(if (format == 0) @as(u5, 2) else 1);
            job.row = (step + (t.cfg[84] >> half & 0xffff)) / 16 - 4;
        } else {
            if (!u.flip_src or job.count != 1024 or first % 1024 != 0) return t.fail("a part of a tile for the matrix unit", .{});
            if (unit == 0 and (!flip or (!fine and format != 6 and format != 7) or th.cfg[config.thread_srca_set] != 4 or t.cfg[84] >> half & 0xffff != 0x40)) return t.fail("bad setup of the weights", .{});
            if (unit == 1 and !fine and format != 5) return t.fail("bad format of the input", .{});
        }
        if (unit == 0) for (t.unpacks.items[0..t.unpacks.len]) |q| if (q.unit == 0 and q.to_dst != to_dst) {
            return t.fail("unpacks to Dst and to a source follow each other without a wait", .{});
        };
        t.unpacks.push(job);
        a.z[0] += u.ch0_zinc;
        a.z[1] += u.ch1_zinc;
        return true;
    }

    fn advanceUnpack(t: *Tile) Error!void {
        // Each unpacker works in order, and the two do not wait for each other.
        for (0..2) |unit| {
            const i = for (t.unpacks.items[0..t.unpacks.len], 0..) |u, i| {
                if (u.unit == unit) break i;
            } else continue;
            const u = &t.unpacks.items[i];
            if (u.delay > 0) {
                u.delay -= 1;
                continue;
            }
            const queue = if (unit == 0) &t.src_a else &t.src_b;
            if (queue.full()) continue;
            if (u.to_dst) try t.toDst(u.*) else queue.push(t.source(u.*));
            std.mem.copyForwards(Unpack, t.unpacks.items[i .. t.unpacks.len - 1], t.unpacks.items[i + 1 .. t.unpacks.len]);
            t.unpacks.len -= 1;
        }
    }

    fn source(t: *const Tile, u: Unpack) Bank {
        var out: Bank = undefined;
        for (&out, u.first..) |*v, i| v.* = if (u.format == 6)
            data.weightOf(t.l1[u.base + i / 16], t.l1[u.base + u.exponents + i])
        else if (u.format == 7)
            weight4(t.l1[u.base + i / 16], t.l1[u.base + u.exponents + i / 2] >> @intCast(i % 2 * 4) & 15)
        else if (u.format == 0)
            @bitCast(std.mem.readInt(u32, t.l1[u.base + 4 * i ..][0..4], .little))
        else
            data.fromBf16(std.mem.readInt(u16, t.l1[u.base + 2 * i ..][0..2], .little));
        return out;
    }

    /// A value of a BFP4 tile: a sign and three bits.
    pub fn weight4(exponent: u8, nibble: u8) f32 {
        const v = std.math.scalbn(@as(f32, @floatFromInt(nibble & 7)), @as(i32, exponent) - 127 - 2);
        return if (nibble & 8 != 0) -v else v;
    }

    fn toDst(t: *Tile, u: Unpack) Error!void {
        if (t.packs.len != 0) return t.fail("the unpacker writes Dst while the packer reads it", .{});
        for (0..u.count) |k| {
            const row = u.row + @as(u32, @intCast(k / 16));
            const i = u.first + k;
            if (u.format == 0) {
                t.dst.put32(row, k % 16, std.mem.readInt(u32, t.l1[u.base + 4 * i ..][0..4], .little));
            } else if (u.format == 5) {
                t.dst.put16(row, k % 16, std.mem.readInt(u16, t.l1[u.base + 2 * i ..][0..2], .little));
            } else return t.fail("format {d} to Dst", .{u.format});
        }
    }

    /// Adds the product of the input tile and the next weight tile to a tile of Dst.
    fn multiply(t: *Tile) Error!bool {
        const th = &t.threads[1];
        if (th.replay[16] != @as(u32, @bitCast(encode.Mvmul{}))) return t.fail("a multiply without its words in the replay buffer", .{});
        if (t.src_a.len == 0 or t.src_b.len == 0) return false;
        const first = th.cfg[config.thread_dest_target_math_offset];
        try t.alone(1, "matrix unit", first & half_rows);
        const w = t.src_a.pop();
        const x = &t.src_b.items[0];
        for (0..64) |r| t.dst.open(first + @as(u32, @intCast(r)));
        if (t.fine and t.cfg[config.thcon_sec0_reg0_tile_descriptor] & 0xf == 0) {
            t.multiplyFine(&w, x, first);
            t.products += 1;
            return true;
        }
        for (0..32) |r| for (0..32) |o| {
            var sum: f32 = 0;
            for (0..2) |h| {
                const a: @Vector(16, f32) = x[data.place(r, 16 * h)..][0..16].*;
                const b: @Vector(16, f32) = w[data.place(o, 16 * h)..][0..16].*;
                sum += @reduce(.Add, a * b);
            }
            const at = data.place(r, o);
            const row = first + @as(u32, @intCast(at / 16));
            const old: f32 = @bitCast(t.dst.get32(row, at % 16));
            t.dst.put32(row, at % 16, @bitCast(old + sum));
        };
        t.products += 1;
        return true;
    }

    fn multiplyFine(t: *Tile, w: *const Bank, x: *const Bank, first: u32) void {
        for (0..32) |r| for (0..32) |o| {
            var a: [32]f32 = undefined;
            var b: [32]f32 = undefined;
            for (&a, &b, 0..) |*p, *q, k| {
                p.* = w[data.place(o, k)];
                q.* = x[data.place(r, k)];
            }
            const at = data.place(r, o);
            const row = first + @as(u32, @intCast(at / 16));
            t.dst.put32(row, at % 16, @bitCast(matrix_unit.dot(&a, &b, @bitCast(t.dst.get32(row, at % 16)))));
        };
    }

    fn pack(t: *Tile, p: Pack) Error!void {
        for (t.unpacks.items[0..t.unpacks.len]) |u| if (u.to_dst) return t.fail("the packer reads Dst while the unpacker writes it", .{});
        if (t.outer) |o| try o.pack(o.ctx, o.tile, p.address, if (p.wide) 4096 else 2048);
        for (0..64) |row| for (0..16) |c| {
            const v = t.dst.get32(@intCast(p.row + 64 * p.tile + row), c);
            const i = row * 16 + c;
            if (p.wide) {
                std.mem.writeInt(u32, t.l1[p.address + 4 * i ..][0..4], v, .little);
            } else std.mem.writeInt(u16, t.l1[p.address + 2 * i ..][0..2], @intCast(v >> 16), .little);
        };
    }
};
