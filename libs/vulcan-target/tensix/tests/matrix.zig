//! Tests of the matrix programs. A model of the four cores, the coprocessor threads and the network
//! interface runs the images, see machine.zig for the model of the expert programs. The sizes of
//! the jobs change from run to run, so the model works out its expected values from the job list.

const std = @import("std");
const matrix = @import("../matrix.zig");
const shared = @import("../shared.zig");
const encode = @import("../encode.zig");
const config = @import("../config.zig");
const sim = @import("sim.zig");
const elf = @import("elf.zig");
const machine = @import("machine.zig");
const rv32_run = @import("../../riscv64/tests/rv32_run.zig");

const gpa = std.testing.allocator;
const Sim = sim.Sim;
const Error = sim.Error;
const Allocator = std.mem.Allocator;
const Thread = machine.Thread;
const Order = machine.Machine.Order;

pub fn options() matrix.Options {
    return .{
        .reader = .{ .base = 0x9000, .limit = 0x11000, .stack_top = 0xffb0_2000 },
        .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
        .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
        .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
        .args = 0x29000,
        .done = 0x2b000,
        .ring = 0x40000,
    };
}

/// A job as the model knows it. `xid` and `wid` name the contents of the x tiles and of the
/// weights, jobs with the same name must have the same address and size.
pub const Job = struct {
    x: u32,
    y: u32,
    weights: u32,
    inner: u32,
    blocks: u32,
    xid: u32,
    wid: u32,

    fn rows(j: Job) u32 {
        return j.inner * j.blocks;
    }

    fn chunks(j: Job) u32 {
        return (j.rows() + matrix.chunk_rows - 1) / matrix.chunk_rows;
    }

    fn stride(j: Job) u32 {
        return (j.chunks() + matrix.banks - 1) / matrix.banks * matrix.chunk_bytes;
    }
};

pub const Config = struct {
    o: matrix.Options,
    port: u32 = 0,
    seed: u64 = 1,
    timing: machine.Timing = .{},
    /// Drops this word when TRISC0 sends it.
    drop_word: ?u32 = null,
    /// Prints nothing when a check fails.
    quiet: bool = false,
    /// The memory of the tile, when other cores of a test share it with the model.
    l1: ?[]u8 = null,
    /// The coordinates of the tile in the form of the logical identifier.
    node: u32 = machine.own_node,
};

const Request = machine.Request;

pub const Stats = struct {
    ticks: u64 = 0,
    requests: u32 = 0,
    max_open: u32 = 0,
    rows_unpacked: u32 = 0,
    rows_checked: u32 = 0,
    tiles_landed: u32 = 0,
    done_writes: u32 = 0,
};

/// Sums of the sizes of the jobs before each job. The last entry is the total.
const Prefix = struct {
    /// Rows of the ring, with the rows that fill the last chunk of a job.
    ring: [matrix.max_jobs + 1]u32 = @splat(0),
    real: [matrix.max_jobs + 1]u32 = @splat(0),
    chunks: [matrix.max_jobs + 1]u32 = @splat(0),
    blocks: [matrix.max_jobs + 1]u32 = @splat(0),
    tiles: [matrix.max_jobs + 1]u32 = @splat(0),

    fn of(jobs: []const Job) Prefix {
        var p: Prefix = .{};
        for (jobs, 0..) |j, i| {
            p.ring[i + 1] = p.ring[i] + j.chunks() * matrix.chunk_rows;
            p.real[i + 1] = p.real[i] + j.rows();
            p.chunks[i + 1] = p.chunks[i] + j.chunks();
            p.blocks[i + 1] = p.blocks[i] + j.blocks;
            p.tiles[i + 1] = p.tiles[i] + 4 * j.blocks;
        }
        return p;
    }

    /// The job that holds entry `n` of a list of sums.
    fn find(list: *const [matrix.max_jobs + 1]u32, jobs: usize, n: u32) u32 {
        var j: u32 = 0;
        while (j + 1 < jobs and list[j + 1] <= n) j += 1;
        return j;
    }
};

/// A check that runs when the unpackers are about to read tile `tile` of the x tiles of job `job`.
pub const Gate = struct {
    ctx: *anyopaque,
    check: *const fn (ctx: *anyopaque, job: u32, tile: u32) Error!void,
};

pub const Model = struct {
    allocator: Allocator,
    c: Config,
    jobs: []const Job = &.{},
    p: Prefix = .{},
    gate: ?Gate = null,
    l1: []u8,
    owns_l1: bool = true,
    sims: [4]Sim,
    cpus: [4]sim.Cpu,
    images: [4]@import("../../riscv64/firmware.zig").Image,
    rng: std.Random.DefaultPrng,
    threads: [3]Thread = @splat(.{}),
    sems: [machine.sem_count]struct { v: u8 = 0, max: u8 = 15 } = @splat(.{}),
    cfg: []u32,
    stats: Stats = .{},

    // Network interface.
    regs: [16]u32 = @splat(0),
    busy: u32 = 0,
    counters: [16]u32 = @splat(0),
    reqs: [8]Request = @splat(.{}),
    issued: u32 = 0,
    chunk_done: []bool,
    credited: u32 = 0,

    // Progress.
    in1_issued: u32 = 0,
    in1_read: u32 = 0,
    rows_released: u32 = 0,
    in0_read: u32 = 0,
    math_mops: u32 = 0,
    last_produced: u32 = 0,
    last_consumed: u32 = 0,
    ended: [3]bool = @splat(false),

    pub fn init(allocator: Allocator, c: Config, im: matrix.Images) !*Model {
        const m = try allocator.create(Model);
        errdefer allocator.destroy(m);
        const l1 = c.l1 orelse try allocator.alloc(u8, sim.l1_size);
        errdefer if (c.l1 == null) allocator.free(l1);
        if (c.l1 == null) @memset(l1, 0);
        const cfg = try allocator.alloc(u32, 0x4000);
        errdefer allocator.free(cfg);
        @memset(cfg, 0);
        m.* = .{
            .allocator = allocator,
            .c = c,
            .l1 = l1,
            .owns_l1 = c.l1 == null,
            .sims = undefined,
            .cpus = undefined,
            .images = .{ im.reader, im.unpack, im.math, im.pack },
            .rng = std.Random.DefaultPrng.init(c.seed),
            .cfg = cfg,
            .chunk_done = try allocator.alloc(bool, 0),
        };
        var n: usize = 0;
        errdefer for (m.sims[0..n]) |*s| s.deinit();
        for (&m.sims, 0..) |*s, i| {
            s.* = try Sim.initShared(allocator, l1);
            s.max_steps = std.math.maxInt(u64);
            s.bus = .{ .ctx = m, .id = @intCast(i), .load = busLoad, .store = busStore, .watch = busWatch };
            n += 1;
        }
        for (m.images) |image| for (image.segments) |seg| @memcpy(l1[seg.address..][0..seg.bytes.len], seg.bytes);
        return m;
    }

    pub fn deinit(m: *Model) void {
        const allocator = m.allocator;
        for (&m.sims) |*s| s.deinit();
        if (m.owns_l1) allocator.free(m.l1);
        allocator.free(m.cfg);
        allocator.free(m.chunk_done);
        allocator.destroy(m);
    }

    pub fn fail(m: *const Model, comptime fmt: []const u8, args: anytype) Error {
        if (!m.c.quiet) std.debug.print("matrix model, step {d}: " ++ fmt ++ "\n", .{m.stats.ticks} ++ args);
        return error.CheckFailed;
    }

    fn rand(m: *Model, max: u32) u32 {
        if (max == 0) return 0;
        return m.rng.random().intRangeAtMost(u32, 0, max);
    }

    pub fn write32(m: *Model, address: u32, v: u32) void {
        std.mem.writeInt(u32, m.l1[address..][0..4], v, .little);
    }

    pub fn read32(m: *const Model, address: u32) u32 {
        return std.mem.readInt(u32, m.l1[address..][0..4], .little);
    }

    fn totalChunks(m: *const Model) u32 {
        return m.p.chunks[m.jobs.len];
    }

    fn totalReal(m: *const Model) u32 {
        return m.p.real[m.jobs.len];
    }

    fn totalRing(m: *const Model) u32 {
        return m.p.ring[m.jobs.len];
    }

    fn jobAt(m: *const Model, list: *const [matrix.max_jobs + 1]u32, n: u32) u32 {
        return Prefix.find(list, m.jobs.len, n);
    }

    /// The row of the ring that holds real row `n`, counted over all jobs.
    fn ringIndex(m: *const Model, n: u32) u32 {
        const j = m.jobAt(&m.p.real, n);
        return m.p.ring[j] + (n - m.p.real[j]);
    }

    fn ringRowAt(m: *const Model, n: u32) u32 {
        return m.c.o.ring + m.ringIndex(n) % matrix.ring_rows * matrix.row_bytes;
    }

    /// What the host does before each start: writes the arguments, the x tiles and the jobs, and
    /// puts the cores at their entry. The images and the contents of the ring stay as they are.
    fn begin(m: *Model, jobs: []const Job) !void {
        try m.setJobs(jobs);
        const a = m.c.o.args;
        @memset(m.l1[a..][0 .. matrix.jobs_offset + matrix.max_jobs * @sizeOf(matrix.Job)], 0);
        m.writeJobs();
        m.write32(m.c.o.done, 0);
        for (&m.cpus, m.images) |*cpu, image| cpu.* = .{ .pc = image.entry };
        m.resetState();
    }

    /// Replaces the jobs of the model for the next round.
    pub fn setJobs(m: *Model, jobs: []const Job) !void {
        m.jobs = jobs;
        m.p = Prefix.of(jobs);
        m.allocator.free(m.chunk_done);
        m.chunk_done = try m.allocator.alloc(bool, m.totalChunks());
        @memset(m.chunk_done, false);
    }

    /// What the host writes for the jobs: the counts, the job table and the x tiles, and zero in the y tiles.
    pub fn writeJobs(m: *Model) void {
        const a = m.c.o.args;
        const jobs = m.jobs;
        m.write32(a + @offsetOf(matrix.Header, "jobs"), @intCast(jobs.len));
        m.write32(a + @offsetOf(matrix.Header, "port"), m.c.port);
        for (jobs, 0..) |job, j| {
            const at = a + matrix.jobs_offset + @as(u32, @intCast(j)) * @sizeOf(matrix.Job);
            m.write32(at + @offsetOf(matrix.Job, "x"), job.x);
            m.write32(at + @offsetOf(matrix.Job, "y"), job.y);
            m.write32(at + @offsetOf(matrix.Job, "weights"), job.weights);
            m.write32(at + @offsetOf(matrix.Job, "inner"), job.inner);
            m.write32(at + @offsetOf(matrix.Job, "blocks"), job.blocks);
            for (0..job.inner) |k| {
                const tile = m.l1[job.x + k * matrix.tile_bytes ..][0..matrix.tile_bytes];
                for (0..matrix.tile_bytes / 4) |n| std.mem.writeInt(u32, tile[4 * n ..][0..4], machine.tileWord(1, job.xid, @intCast(k), @intCast(n)), .little);
            }
            @memset(m.l1[job.y..][0 .. 4 * job.blocks * matrix.tile_bytes], 0);
        }
    }

    /// Forgets the progress of the last start.
    pub fn resetState(m: *Model) void {
        for (&m.sims) |*s| s.last_load = null;
        m.regs = @splat(0);
        m.busy = 0;
        @memset(&m.counters, 0);
        m.reqs = @splat(.{});
        m.issued = 0;
        m.credited = 0;
        m.in1_issued = 0;
        m.in1_read = 0;
        m.rows_released = 0;
        m.in0_read = 0;
        m.math_mops = 0;
        m.last_produced = 0;
        m.last_consumed = 0;
        m.ended = @splat(false);
        m.stats = .{};
        for (&m.threads) |*t| {
            t.mops = 0;
            t.vector = 0;
            t.blocks = 0;
        }
    }

    fn run(m: *Model, order: Order, max_ticks: u64) Error!void {
        var rr = std.Random.DefaultPrng.init(switch (order) {
            .random => |r| r.seed,
            else => 0,
        });
        var at: usize = 0;
        var left: u32 = 0;
        var core: u8 = 0;
        while (true) {
            var finished = true;
            for (m.cpus) |c| finished = finished and c.done;
            if (finished) break;
            if (m.stats.ticks >= max_ticks) return m.stuck();
            switch (order) {
                .fixed => |seq| {
                    core = seq[at % seq.len];
                    at += 1;
                },
                .random => |r| {
                    if (left == 0) {
                        core = rr.random().intRangeAtMost(u8, 0, 3);
                        left = rr.random().intRangeAtMost(u32, 1, r.run);
                    }
                    left -= 1;
                },
            }
            m.stats.ticks += 1;
            try m.sims[core].tick(&m.cpus[core]);
            for (0..m.c.timing.rate) |_| try m.advance();
        }
        var spin: u32 = 0;
        while (spin < 2000) : (spin += 1) try m.advance();
        try m.finalChecks(true);
    }

    fn stuck(m: *Model) Error {
        const h = m.c.o.args;
        if (!m.c.quiet) std.debug.print("stuck: pcs {x} {x} {x} {x}, produced {d} consumed {d}, requests {d}, rows read {d}, landed {d}\n", .{
            m.cpus[0].pc,
            m.cpus[1].pc,
            m.cpus[2].pc,
            m.cpus[3].pc,
            m.read32(h + @offsetOf(matrix.Header, "produced")),
            m.read32(h + @offsetOf(matrix.Header, "consumed")),
            m.issued,
            m.in1_read,
            m.stats.tiles_landed,
        });
        return error.CheckFailed;
    }

    pub fn finalChecks(m: *Model, with_done: bool) Error!void {
        const o = m.c.o;
        const h = o.args;
        const total = m.totalChunks();
        if (m.issued != total) return m.fail("{d} requests for {d} chunks", .{ m.issued, total });
        if (m.read32(h + @offsetOf(matrix.Header, "produced")) != 3 * total) return m.fail("produced is wrong at the end", .{});
        if (m.read32(h + @offsetOf(matrix.Header, "hidden_ready")) != 0) return m.fail("hidden_ready is not zero", .{});
        if (with_done and (m.stats.done_writes != 1 or m.read32(o.done) != 1)) return m.fail("done written {d} times", .{m.stats.done_writes});
        if (m.in1_read != m.totalReal() or m.in0_read != m.in1_read) return m.fail("rows read: {d} and {d}", .{ m.in1_read, m.in0_read });
        if (m.stats.tiles_landed != m.p.tiles[m.jobs.len]) return m.fail("{d} tiles landed", .{m.stats.tiles_landed});
        for (m.counters) |n| if (n != 0) return m.fail("a transaction counter is not zero", .{});
        for (m.threads) |t| if (!t.idle()) return m.fail("a thread has work left", .{});
        for ([_]u32{ config.unpack_sync, config.math_pack, config.pack_landed }) |s| {
            if (m.sems[s].v != 0) return m.fail("semaphore {d} is {d} at the end", .{ s, m.sems[s].v });
        }
        if (m.threads[1].blocks != m.p.blocks[m.jobs.len]) return m.fail("{d} blocks of math", .{m.threads[1].blocks});
        for (m.jobs, 0..) |job, j| {
            for (0..4 * job.blocks) |i| {
                const bytes = m.l1[job.y + i * matrix.tile_bytes ..][0..matrix.tile_bytes];
                for (0..matrix.tile_bytes / 4) |n| {
                    const got = std.mem.readInt(u32, bytes[4 * n ..][0..4], .little);
                    if (got != machine.tileWord(3, @intCast(j), @intCast(i), @intCast(n))) return m.fail("y tile {d} of job {d} is wrong at word {d}", .{ i, j, n });
                }
            }
        }
    }

    // Memory behind the banks.

    fn bankWord(m: *const Model, bank: u32, off: u32) u32 {
        for (m.jobs) |job| {
            if (off < job.weights or off - job.weights >= job.stride()) continue;
            const local = off - job.weights;
            const in_chunk = local % matrix.chunk_bytes;
            const turn = shared.bankTurn(off - in_chunk);
            const ci = local / matrix.chunk_bytes * matrix.banks + (bank +% matrix.banks -% turn) % matrix.banks;
            if (ci >= job.chunks()) return 0xdead_beef;
            const row = ci * matrix.chunk_rows + in_chunk / matrix.row_bytes;
            const word = in_chunk % matrix.row_bytes / 4;
            if (row >= job.rows()) return 0xbad0_0000 | word;
            return machine.weightWord(job.wid, row, word);
        }
        return 0xdead_beef;
    }

    // The bus of a core.

    fn self(ctx: *anyopaque) *Model {
        return @ptrCast(@alignCast(ctx));
    }

    pub fn busLoad(ctx: *anyopaque, id: u8, address: u32) Error!u32 {
        const m = self(ctx);
        if (sim.niu_window.contains(address)) {
            if (id != 0) return m.fail("core {d} reads the network interface", .{id});
            return m.niuLoad(address - sim.niu_window.base);
        }
        if (id == 0) return m.fail("the reader reads {x}", .{address});
        return m.threadLoad(id - 1, address);
    }

    pub fn busStore(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const m = self(ctx);
        if (sim.niu_window.contains(address)) {
            if (id != 0) return m.fail("core {d} writes the network interface", .{id});
            return m.niuStore(address - sim.niu_window.base, v);
        }
        if (id == 0) return m.fail("the reader writes {x}", .{address});
        return m.threadStore(id - 1, address, v);
    }

    fn inArea(address: u32, lo: u32, size: u32) bool {
        return address -% lo < size;
    }

    pub fn busWatch(ctx: *anyopaque, id: u8, address: u32, v: u32) Error!void {
        const m = self(ctx);
        if (address >= sim.local_base) return;
        const o = m.c.o;
        if (inArea(address, o.ring, matrix.ring_bytes)) return m.fail("core {d} stores into the ring at {x}", .{ id, address });
        for (m.jobs) |job| {
            if (inArea(address, job.x, job.inner * matrix.tile_bytes) or inArea(address, job.y, 4 * job.blocks * matrix.tile_bytes)) {
                return m.fail("core {d} stores into a tile at {x}", .{ id, address });
            }
        }
        for ([_]matrix.Core{ o.reader, o.unpack, o.math, o.pack }) |core| {
            if (inArea(address, core.base, core.limit - core.base)) return m.fail("core {d} stores into code at {x}", .{ id, address });
        }
        if (address == o.done) {
            if (id != 3 or v != 1) return m.fail("done written by core {d} with {d}", .{ id, v });
            m.stats.done_writes += 1;
            if (m.stats.done_writes > 1) return m.fail("done written twice", .{});
            if (!(m.ended[0] and m.ended[1] and m.ended[2])) return m.fail("done before every core is at its end", .{});
            if (m.stats.tiles_landed != m.p.tiles[m.jobs.len]) return m.fail("done before the tiles are in L1", .{});
            return;
        }
        if (address -% o.args >= matrix.jobs_offset + matrix.max_jobs * @sizeOf(matrix.Job)) return m.fail("core {d} stores at {x}", .{ id, address });
        if (address - o.args >= matrix.jobs_offset) return m.fail("core {d} stores into a job", .{id});
        try m.checkHeader(id, address - o.args, v);
    }

    /// The rows of the ring below this are free: the padding rows and the real rows that the
    /// unpackers have read.
    fn freeLimit(m: *const Model) u32 {
        if (m.rows_released >= m.totalReal()) return m.totalRing();
        return m.ringIndex(m.rows_released);
    }

    fn checkHeader(m: *Model, writer: u8, off: u32, v: u32) Error!void {
        const H = matrix.Header;
        if (off == @offsetOf(H, "flag")) {
            if (writer != 1 or v != 1) return m.fail("flag written by core {d} with {d}", .{ writer, v });
        } else if (off == @offsetOf(H, "produced")) {
            if (writer != 0) return m.fail("produced written by core {d}", .{writer});
            if (v != m.last_produced + 3) return m.fail("produced goes from {d} to {d}", .{ m.last_produced, v });
            const chunk = v / 3 - 1;
            if (chunk >= m.chunk_done.len) return m.fail("produced counts chunk {d} that does not exist", .{chunk});
            for (m.chunk_done[0 .. chunk + 1]) |d| if (!d) return m.fail("produced counts a chunk that has not arrived", .{});
            m.last_produced = v;
        } else if (off == @offsetOf(H, "consumed")) {
            if (writer != 1) return m.fail("consumed written by core {d}", .{writer});
            if (v < m.last_consumed) return m.fail("consumed goes back from {d} to {d}", .{ m.last_consumed, v });
            if (v > m.freeLimit()) return m.fail("consumed {d} is ahead of the {d} rows that are free", .{ v, m.freeLimit() });
            m.last_consumed = v;
        } else if (off >= @offsetOf(H, "ended") and off < @offsetOf(H, "ended") + 12) {
            const i = (off - @offsetOf(H, "ended")) / 4;
            if (writer != i or v != 1 or m.ended[i]) return m.fail("ended {d} written by core {d}", .{ i, writer });
            m.ended[i] = true;
            if (i == 0 and m.last_produced != 3 * m.chunk_done.len) return m.fail("the reader ends before the last chunk", .{});
        } else return m.fail("store to header offset {d} by core {d}", .{ off, writer });
    }

    // Registers of the threads.

    fn threadLoad(m: *Model, t: u8, a: u32) Error!u32 {
        const th = &m.threads[t];
        if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) return 0;
            if (off >= 0x20 and off < 0x20 + 4 * machine.sem_count and off % 4 == 0) return m.sems[(off - 0x20) / 4].v;
        } else if (config.cfg.contains(a)) {
            return m.cfg[(a - config.cfg.base) / 4];
        } else if (config.gpr.contains(a)) {
            const i = (a - config.gpr.base) / 4;
            if (i < 64) return th.gpr[i];
        } else if (config.debug.contains(a)) return 0;
        return m.fail("thread {d} reads {x}", .{ t, a });
    }

    fn threadStore(m: *Model, t: u8, a: u32, v: u32) Error!void {
        const th = &m.threads[t];
        if (config.push.contains(a)) {
            if (a != config.push.base) return m.fail("push at {x}", .{a});
            if (t == 0 and m.c.drop_word == v) return;
            if (th.words.full()) return error.Stall;
            th.words.push(v);
        } else if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) {
                if (!th.idle() or th.wait > 0) return error.Stall;
            } else if (off >= 0x20 and off < 0x20 + 4 * machine.sem_count and off % 4 == 0) {
                const s = &m.sems[(off - 0x20) / 4];
                if (v == 0) {
                    if (s.v < 15) s.v += 1;
                } else if (v == 1) {
                    if (s.v == 0) return m.fail("thread {d} gets semaphore {d} at zero", .{ t, (off - 0x20) / 4 });
                    s.v -= 1;
                } else return m.fail("semaphore store of {d}", .{v});
            } else return m.fail("thread {d} writes pcbuf {x}", .{ t, off });
        } else if (config.cfg.contains(a)) {
            m.cfg[(a - config.cfg.base) / 4] = v;
        } else if (config.gpr.contains(a)) {
            const i = (a - config.gpr.base) / 4;
            if (i >= 64) return m.fail("gpr {d}", .{i});
            th.gpr[i] = v;
        } else if (config.mop.contains(a) or config.debug.contains(a)) {
            return;
        } else return m.fail("thread {d} writes {x}", .{ t, a });
    }

    // Coprocessor threads.

    fn blockBits(ins: encode.Instruction) u9 {
        return switch (ins) {
            .setadc, .setadcxx, .setadcxy, .setadczw => 0x001,
            .atgetm, .atrelm, .semget, .seminit, .sempost => 0x002,
            .pacr => 0x005,
            .unpacr => 0x009,
            .dmanop, .setdmareg_immediate, .setdmareg_special, .adddmareg => 0x021,
            .mvmul, .setrwc, .zeroacc => 0x040,
            .rdcfg, .rmwcib, .setc16, .wrcfg => 0x080,
            .sfpload, .sfploadi, .sfpstore, .sfpmad, .sfpsetcc, .sfpencc, .sfpmov, .sfpswap => 0x100,
            .semwait, .stallwait => 0x1ff,
            .nop => 0,
            else => 0,
        };
    }

    fn released(m: *Model, t: u8, l: machine.Latch) bool {
        const th = &m.threads[t];
        if (l.sems != 0) {
            for (0..machine.sem_count) |i| {
                if (l.sems >> @intCast(i) & 1 == 0) continue;
                const s = m.sems[i];
                if (l.sem_cond & 1 != 0 and s.v == 0) return false;
                if (l.sem_cond & 2 != 0 and s.v >= s.max) return false;
            }
            return true;
        }
        if (l.cond & 0x2 != 0 and th.in1.len != 0) return false;
        if (l.cond & 0x4 != 0 and th.in0.len != 0) return false;
        if (l.cond & 0x8 != 0 and th.packs.len != 0) return false;
        return true;
    }

    fn advanceThread(m: *Model, t: u8) Error!void {
        const th = &m.threads[t];
        try m.advanceUnits(t);
        if (th.latch) |l| if (m.released(t, l)) {
            th.latch = null;
            return;
        };
        if (th.wait > 0) {
            th.wait -= 1;
            return;
        }
        if (th.words.len == 0) return;
        const w = th.words.items[0];
        if (th.skip > 0) {
            th.skip -= 1;
            _ = th.words.pop();
            return;
        }
        const ins = encode.Instruction.decode(w) orelse return m.fail("thread {d} gets word {x} that is no instruction", .{ t, w });
        if (th.latch) |l| if (l.block & blockBits(ins) != 0) return;
        if (!try m.exec(t, ins)) return;
        _ = th.words.pop();
        th.wait = m.rand(m.c.timing.word_delay);
    }

    fn exec(m: *Model, t: u8, ins: encode.Instruction) Error!bool {
        const th = &m.threads[t];
        const unit = m.c.timing.unit_delay;
        switch (ins) {
            .replay => |r| if (r.load) {
                th.skip = r.count;
            },
            .stallwait => |s| th.latch = .{ .block = s.block_mask, .cond = s.condition_mask },
            .semwait => |s| th.latch = .{ .block = s.block_mask, .sems = s.semaphore_mask, .sem_cond = s.condition_mask },
            .seminit => |s| for (0..machine.sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                m.sems[i] = .{ .v = s.new_value, .max = s.new_max };
            },
            .semget => |s| for (0..machine.sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                if (m.sems[i].v == 0) return m.fail("thread {d} gets semaphore {d} at zero", .{ t, i });
                m.sems[i].v -= 1;
                if (t == 0 and i == config.unpack_sync) m.rows_released += 1;
            },
            .sempost => |s| {
                for (0..machine.sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                    if (m.sems[i].v < 15) m.sems[i].v += 1;
                };
                if (t == 1 and s.semaphore_mask == 1 << config.math_pack) try m.endMathBlock();
            },
            .setc16 => |s| if (t == 0 and s.cfg_index == config.thread_unpack_context_offset) {
                th.ctx = s.new_value & 1;
            },
            .setdmareg_immediate => |s| {
                const i = s.result_half_reg >> 1;
                const shift: u5 = @intCast(16 * (s.result_half_reg & 1));
                th.gpr[i] = th.gpr[i] & ~(@as(u32, 0xffff) << shift) | @as(u32, s.new_value) << shift;
            },
            .wrcfg => |s| if (!s.is128_bit) {
                m.cfg[s.cfg_index] = th.gpr[s.input_reg];
            },
            .unpacr => |u| {
                if (t != 0 or !u.which_unpacker) return m.fail("unexpected unpack word on thread {d}", .{t});
                if (th.in0.full()) return false;
                const base = m.cfg[config.thcon_sec1_reg3_base_address + th.ctx];
                th.in0.push(.{ .addr = (base +% 1) *% 16, .tiles = 1, .delay = m.rand(unit) });
            },
            .mop => |p| switch (t) {
                0 => {
                    if (th.in1.full()) return false;
                    const base = m.cfg[config.thcon_sec0_reg3_base_address + th.ctx];
                    th.in1.push(.{ .addr = (base +% 1) *% 16, .tiles = @as(u32, p.count1) + 1, .delay = m.rand(unit) });
                    m.in1_issued += 1;
                    m.stats.rows_unpacked += 1;
                },
                1 => {
                    // The matrix unit waits for the unpackers to have filled its source registers.
                    const row = m.math_mops / 4;
                    if (m.in1_read <= row or m.in0_read <= row) return false;
                    m.math_mops += 1;
                    th.mops += 1;
                },
                else => {
                    if (th.packs.full()) return false;
                    const v = m.cfg[config.thcon_sec0_reg1_l1_dest_addr] & 0x7fff_ffff;
                    th.packs.push(.{ .addr = (v +% 1) *% 16, .delay = m.rand(unit) });
                },
            },
            .sfpload => if (t == 1) return m.fail("the math thread runs a vector instruction", .{}),
            else => {},
        }
        return true;
    }

    fn endMathBlock(m: *Model) Error!void {
        const th = &m.threads[1];
        const j = m.jobAt(&m.p.blocks, th.blocks);
        const mops = m.jobs[j].inner * 4;
        if (th.mops != mops) return m.fail("block {d} has {d} multiplies, not {d}", .{ th.blocks, th.mops, mops });
        th.mops = 0;
        th.vector = 0;
        th.blocks += 1;
    }

    fn advanceUnits(m: *Model, t: u8) Error!void {
        const th = &m.threads[t];
        if (th.in1.len > 0) {
            if (th.in1.items[0].delay > 0) th.in1.items[0].delay -= 1 else try m.readWeights(th.in1.pop());
        }
        if (th.in0.len > 0) {
            if (th.in0.items[0].delay > 0) th.in0.items[0].delay -= 1 else try m.readTile(th.in0.pop());
        }
        if (th.packs.len > 0) {
            if (th.packs.items[0].delay > 0) th.packs.items[0].delay -= 1 else try m.land(th.packs.pop());
        }
    }

    fn readWeights(m: *Model, r: machine.Read) Error!void {
        const n = m.in1_read;
        const j = m.jobAt(&m.p.real, n);
        const job = m.jobs[j];
        const row = n - m.p.real[j];
        const at = m.ringRowAt(n);
        if (r.addr != at or r.tiles != 4) return m.fail("row {d} is read from {x} with {d} tiles, not from {x}", .{ n, r.addr, r.tiles, at });
        const kt = m.threads[0].gpr[config.gpr_kt_dim] & 0xffff;
        if (kt != job.inner) return m.fail("row {d} of job {d} is read with an inner size of {d}, not {d}", .{ row, j, kt, job.inner });
        const bytes = m.l1[r.addr..][0..matrix.row_bytes];
        for (0..matrix.row_bytes / 4) |i| {
            const got = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            const want = machine.weightWord(job.wid, row, @intCast(i));
            if (got != want) return m.fail("row {d} word {d} is {x}, not {x}", .{ n, i, got, want });
        }
        m.in1_read += 1;
        m.stats.rows_checked += 1;
    }

    fn readTile(m: *Model, r: machine.Read) Error!void {
        const n = m.in0_read;
        const j = m.jobAt(&m.p.real, n);
        const job = m.jobs[j];
        const k = (n - m.p.real[j]) % job.inner;
        const at = job.x + k * matrix.tile_bytes;
        if (r.addr != at) return m.fail("tile row {d} is read from {x}, not from {x}", .{ n, r.addr, at });
        if (m.gate) |g| try g.check(g.ctx, j, k);
        const bytes = m.l1[at..][0..matrix.tile_bytes];
        for (0..matrix.tile_bytes / 4) |i| {
            const got = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            if (got != machine.tileWord(1, job.xid, k, @intCast(i))) return m.fail("tile {d} of job {d} has {x} at word {d}", .{ k, j, got, i });
        }
        m.in0_read += 1;
    }

    fn land(m: *Model, l: machine.Land) Error!void {
        const n = m.stats.tiles_landed;
        if (n >= m.p.tiles[m.jobs.len]) return m.fail("a tile lands after the last", .{});
        const j = m.jobAt(&m.p.tiles, n);
        const job = m.jobs[j];
        const i = n - m.p.tiles[j];
        const block = i / 4;
        const at = job.y + i * matrix.tile_bytes;
        if (l.addr != at) return m.fail("y tile {d} of job {d} goes to {x}, not to {x}", .{ i, j, l.addr, at });
        if (m.in0_read < m.p.real[j] + (block + 1) * job.inner) return m.fail("y tile {d} of job {d} lands before its rows are read", .{ i, j });
        if (m.threads[1].blocks <= m.p.blocks[j] + block) return m.fail("y tile {d} of job {d} lands before its block is done", .{ i, j });
        const bytes = m.l1[at..][0..matrix.tile_bytes];
        for (0..matrix.tile_bytes / 4) |w| std.mem.writeInt(u32, bytes[4 * w ..][0..4], machine.tileWord(3, j, i, @intCast(w)), .little);
        m.stats.tiles_landed += 1;
    }

    pub fn advance(m: *Model) Error!void {
        try m.advanceNiu();
        for (0..3) |t| try m.advanceThread(@intCast(t));
    }

    // Network interface.

    fn niuLoad(m: *Model, off: u32) Error!u32 {
        if (off == 0x40) return @intFromBool(m.busy > 0);
        if (off == 0x148) return m.c.node | 0xab_c000;
        if (off >= 0x240 and off < 0x240 + 4 * 16 and off % 4 == 0) return m.counters[(off - 0x240) / 4];
        if (off < 0x300 and off % 4 == 0) return 0;
        return m.fail("the reader reads network interface {x}", .{off});
    }

    fn niuStore(m: *Model, off: u32, v: u32) Error!void {
        if (off <= 0x24 and off % 4 == 0) {
            if (m.busy > 0) return m.fail("field {x} written while the start register is busy", .{off});
            m.regs[off / 4] = v;
        } else if (off == 0x40) {
            if (m.busy > 0) return m.fail("start while the start register is busy", .{});
            if (v != 1) return m.fail("start register written with {d}", .{v});
            try m.issue();
        } else if (off == 0x60) {
            for (m.reqs) |r| if (r.active) return m.fail("counters cleared with open requests", .{});
            for (0..16) |i| if (v >> @intCast(i) & 1 != 0) {
                m.counters[i] = 0;
            };
        } else return m.fail("the reader writes network interface {x}", .{off});
    }

    fn issue(m: *Model) Error!void {
        const o = m.c.o;
        const n = m.issued;
        if (n >= m.chunk_done.len) return m.fail("a request after the last chunk", .{});
        const j = m.jobAt(&m.p.chunks, n);
        const job = m.jobs[j];
        const ci = n - m.p.chunks[j];
        const r = m.regs;
        const off = job.weights + ci / matrix.banks * matrix.chunk_bytes;
        const bank = (ci + shared.bankTurn(off)) % matrix.banks;
        const slot = o.ring + n % matrix.ring_chunks * matrix.chunk_bytes;
        const id = n % 8;
        const coord = ((12 + 3 * (bank % 4) + m.c.port) << 6) | (17 + bank / 4);
        if (r[8] % 64 != 0 or r[0] % 64 != 0 or r[3] % 64 != 0) return m.fail("a request is not aligned to 64 bytes", .{});
        if (r[3] < o.ring or r[3] + r[8] > o.ring + matrix.ring_bytes) return m.fail("a request writes {x} outside the ring", .{r[3]});
        if (r[7] != 0x10 or r[8] != matrix.chunk_bytes or r[9] != 0 or r[1] != 0 or r[4] != 0) return m.fail("request fields: ctrl {x} length {d}", .{ r[7], r[8] });
        if (r[5] & 0xfff != m.c.node) return m.fail("return coordinate {x}", .{r[5]});
        if (r[2] != coord) return m.fail("chunk {d} asks coordinate {x}, not {x}", .{ n, r[2], coord });
        if (r[0] != off) return m.fail("chunk {d} asks offset {x}, not {x}", .{ n, r[0], off });
        if (r[3] != slot) return m.fail("chunk {d} goes to {x}, not to {x}", .{ n, r[3], slot });
        if (r[6] != id << 10) return m.fail("chunk {d} has tag {x}", .{ n, r[6] });
        if (m.counters[id] != 0) return m.fail("transaction id {d} is used again while it is open", .{id});
        var open: u32 = 0;
        var free: ?usize = null;
        for (m.reqs, 0..) |q, i| {
            if (q.active) open += 1 else if (free == null) free = i;
        }
        if (free == null) return m.fail("more than 8 requests are open", .{});
        m.reqs[free.?] = .{ .active = true, .id = id, .bank = bank, .off = off, .ret = slot, .n = n, .delay = m.rand(m.c.timing.read_delay) };
        m.counters[id] += 1;
        m.issued += 1;
        m.busy = 1 + m.rand(m.c.timing.busy);
        m.stats.requests += 1;
        m.stats.max_open = @max(m.stats.max_open, open + 1);
    }

    fn advanceNiu(m: *Model) Error!void {
        if (m.busy > 0) m.busy -= 1;
        for (&m.reqs) |*q| {
            if (!q.active) continue;
            if (q.delay > 0) {
                q.delay -= 1;
                continue;
            }
            const left = matrix.chunk_bytes - q.done;
            const bytes = @min(left, (1 + m.rand(m.c.timing.lines - 1)) * 64);
            const at = q.ret + q.done;
            for (m.rows_released..m.in1_issued) |row| {
                const lo = m.ringRowAt(@intCast(row));
                if (at < lo + matrix.row_bytes and lo < at + bytes) {
                    return m.fail("chunk {d} overwrites row {d} that is not released", .{ q.n, row });
                }
            }
            for (0..bytes / 4) |i| {
                const w = m.bankWord(q.bank, q.off + q.done + @as(u32, @intCast(4 * i)));
                std.mem.writeInt(u32, m.l1[at + 4 * i ..][0..4], w, .little);
            }
            q.done += bytes;
            if (q.done == matrix.chunk_bytes) {
                m.counters[q.id] -= 1;
                m.chunk_done[q.n] = true;
                q.active = false;
            }
        }
    }
};

pub const Spec = struct { inner: u32, blocks: u32, wid: u32, xid: u32 };

pub fn spec(inner: u32, blocks: u32, wid: u32, xid: u32) Spec {
    return .{ .inner = inner, .blocks = blocks, .wid = wid, .xid = xid };
}

pub const x_area: u32 = 0x80000;

/// Gives each job its addresses. Jobs with the same `xid` share x and jobs with the same `wid`
/// share their weights. The y tiles of every job are behind the x tiles.
pub fn layout(specs: []const Spec, out: []Job) ![]Job {
    var x_at: [16]u32 = @splat(0);
    var x_tiles: [16]u32 = @splat(0);
    var w_at: [16]u32 = @splat(0);
    var x_next: u32 = x_area;
    var w_next: u32 = machine.bank_base;
    for (specs) |s| x_tiles[s.xid] = @max(x_tiles[s.xid], s.inner);
    for (specs, 0..) |s, i| {
        out[i] = .{ .x = 0, .y = 0, .weights = 0, .inner = s.inner, .blocks = s.blocks, .xid = s.xid, .wid = s.wid };
        if (x_at[s.xid] == 0) {
            x_at[s.xid] = x_next;
            x_next += std.mem.alignForward(u32, x_tiles[s.xid] * matrix.tile_bytes, 0x1000);
        }
        out[i].x = x_at[s.xid];
        if (w_at[s.wid] == 0) {
            w_at[s.wid] = w_next;
            w_next += std.mem.alignForward(u32, out[i].stride(), 0x1000);
        }
        out[i].weights = w_at[s.wid];
    }
    var y_next = x_next;
    for (out[0..specs.len]) |*j| {
        j.y = y_next;
        y_next += 4 * j.blocks * matrix.tile_bytes;
    }
    if (y_next > sim.l1_size) return error.OutOfMemory;
    return out[0..specs.len];
}

const fixed_orders = [_][]const u8{
    &.{ 0, 1, 2, 3 },
    &.{ 3, 2, 1, 0 },
    &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3 },
    &.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0 },
    &.{ 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 3 },
    &.{ 2, 2, 2, 2, 2, 2, 3, 3, 1, 0 },
};

fn runOne(m: *Model, jobs: []const Job, order: Order) !void {
    try m.begin(jobs);
    try m.run(order, 400_000_000);
}

fn runAll(specs: []const Spec, orders: usize, random: u32) !void {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(specs, &buf);
    for (fixed_orders[0..orders], 0..) |order, i| {
        const m = try Model.init(gpa, .{ .o = o, .seed = i + 1 }, im);
        defer m.deinit();
        try runOne(m, jobs, .{ .fixed = order });
    }
    for (0..random) |i| {
        const m = try Model.init(gpa, .{ .o = o, .seed = 100 + i, .timing = .{
            .read_delay = @intCast(10 + 40 * i),
            .unit_delay = @intCast(2 + 10 * i),
            .rate = @intCast(1 + i % 3),
        } }, im);
        defer m.deinit();
        try runOne(m, jobs, .{ .random = .{ .seed = 1000 + i, .run = @intCast(1 + 3 * i) } });
    }
}

test "tensix matrix one job runs in every order" {
    try runAll(&.{spec(24, 2, 0, 0)}, 6, 5);
}

test "tensix matrix a job of one input tile with padding of two, one and no rows" {
    try runAll(&.{ spec(1, 1, 0, 0), spec(1, 2, 1, 1), spec(1, 3, 2, 2) }, 6, 4);
}

test "tensix matrix padding after jobs that end inside a chunk" {
    try runAll(&.{ spec(2, 1, 0, 0), spec(5, 1, 1, 0), spec(7, 3, 2, 1), spec(1, 4, 3, 1), spec(4, 5, 4, 2) }, 6, 4);
}

test "tensix matrix the last row of a job is still read when the padding is stepped over" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(&.{ spec(1, 1, 0, 0), spec(2, 1, 1, 0), spec(1, 2, 2, 0), spec(4, 5, 3, 1), spec(1, 1, 4, 0) }, &buf);
    for (0..6) |i| {
        const m = try Model.init(gpa, .{ .o = o, .seed = i + 1, .timing = .{
            .read_delay = 0,
            .unit_delay = @intCast(100 + 400 * i),
            .word_delay = 0,
        } }, im);
        defer m.deinit();
        try runOne(m, jobs, .{ .fixed = fixed_orders[i % fixed_orders.len] });
    }
}

test "tensix matrix jobs with different inner sizes after each other" {
    try runAll(&.{ spec(48, 1, 0, 0), spec(96, 1, 1, 1), spec(24, 3, 2, 2), spec(128, 1, 3, 3), spec(1, 1, 4, 0) }, 3, 2);
}

test "tensix matrix the largest inner size" {
    try runAll(&.{ spec(384, 1, 0, 0), spec(1, 1, 1, 1) }, 2, 1);
}

test "tensix matrix many small jobs wrap the ring many times" {
    var specs: [24]Spec = undefined;
    for (&specs, 0..) |*s, i| {
        const wid: u32 = @intCast(i % 7);
        s.* = spec(1 + wid % 4, 1 + wid % 5, wid, @intCast(i % 3));
    }
    try runAll(&specs, 4, 3);
}

test "tensix matrix jobs that share x or their weights" {
    try runAll(&.{ spec(8, 2, 0, 0), spec(8, 2, 0, 1), spec(8, 3, 1, 0), spec(8, 3, 1, 0) }, 3, 3);
}

test "tensix matrix reads each bank through the port that the host chose" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(&.{ spec(5, 2, 0, 0), spec(3, 1, 1, 1) }, &buf);
    for (0..3) |port| {
        const m = try Model.init(gpa, .{ .o = o, .seed = 7, .port = @intCast(port) }, im);
        defer m.deinit();
        try runOne(m, jobs, .{ .fixed = fixed_orders[0] });
    }
}

test "tensix matrix three starts in a row without a reload" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    var other: [matrix.max_jobs]Job = undefined;
    const first = try layout(&.{ spec(7, 3, 0, 0), spec(2, 1, 1, 1) }, &buf);
    const second = try layout(&.{ spec(1, 1, 0, 0), spec(9, 4, 1, 1), spec(3, 3, 2, 1) }, &other);
    const m = try Model.init(gpa, .{ .o = o, .seed = 7 }, im);
    defer m.deinit();
    try runOne(m, first, .{ .fixed = fixed_orders[0] });
    try runOne(m, second, .{ .random = .{ .seed = 5, .run = 9 } });
    try runOne(m, first, .{ .fixed = fixed_orders[2] });
}

test "tensix matrix counts rows, chunks, blocks and tiles" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(&.{ spec(96, 2, 0, 0), spec(5, 1, 1, 1) }, &buf);
    const m = try Model.init(gpa, .{ .o = o, .timing = .{ .read_delay = 3000, .lines = 3 } }, im);
    defer m.deinit();
    try runOne(m, jobs, .{ .fixed = fixed_orders[0] });
    try std.testing.expectEqual(@as(u32, 197), m.stats.rows_checked);
    try std.testing.expectEqual(@as(u32, 197), m.stats.rows_unpacked);
    try std.testing.expectEqual(@as(u32, 64 + 2), m.stats.requests);
    try std.testing.expectEqual(@as(u32, 12), m.stats.tiles_landed);
    try std.testing.expectEqual(@as(u32, 3), m.threads[1].blocks);
    try std.testing.expect(m.stats.max_open > 1 and m.stats.max_open <= 8);
    try std.testing.expectEqual(@as(u32, 198), m.read32(o.args + @offsetOf(matrix.Header, "produced")));
}

test "tensix matrix a missing wait for the unpackers lets the reader overwrite a row" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(&.{spec(24, 6, 0, 0)}, &buf);
    const wait: u32 = @bitCast(encode.Stallwait{ .condition_mask = 0x6, .block_mask = 2 });
    var caught: u32 = 0;
    for (0..8) |i| {
        const m = try Model.init(gpa, .{
            .o = o,
            .seed = i + 1,
            .quiet = true,
            .drop_word = wait,
            .timing = .{ .read_delay = 0, .unit_delay = 3000, .lines = 64 },
        }, im);
        defer m.deinit();
        try m.begin(jobs);
        m.run(.{ .fixed = fixed_orders[0] }, 50_000_000) catch {
            caught += 1;
        };
    }
    try std.testing.expect(caught > 0);
}

fn expectSmall(im: matrix.Images) !void {
    for ([_]@FieldType(matrix.Images, "reader"){ im.reader, im.unpack, im.math, im.pack }) |image| {
        const bytes = image.segments[0].bytes;
        try std.testing.expect(bytes.len < 32 * 1024);
        const words = try gpa.alloc(u32, bytes.len / 4);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        try rv32_run.checkWords(words);
    }
}

test "tensix matrix images stay small and have no word that only RV64 has" {
    for ([_]shared.Fidelity{ .lofi, .hifi2, .full_in0, .hifi4 }) |f| {
        var o = options();
        o.fidelity = f;
        var im = try matrix.build(gpa, o);
        defer im.deinit(gpa);
        try expectSmall(im);
    }
}

test "tensix matrix refuses areas that do not fit and jobs out of range" {
    var o = options();
    o.ring += 16;
    try std.testing.expectError(error.RingMisaligned, matrix.build(gpa, o));
    o = options();
    o.args = 0x29008;
    try std.testing.expectError(error.AreaMisaligned, matrix.build(gpa, o));
    o = options();
    o.done = o.args + 0x80;
    try std.testing.expectError(error.AreasOverlap, matrix.build(gpa, o));
    o = options();
    o.math.base = 0x18000;
    try std.testing.expectError(error.AreasOverlap, matrix.build(gpa, o));
    o = options();
    o.ring = 0x29000;
    try std.testing.expectError(error.AreasOverlap, matrix.build(gpa, o));
    o = options();
    o.args = o.ring + 0x1000;
    try std.testing.expectError(error.AreasOverlap, matrix.build(gpa, o));

    const ok: matrix.Job = .{ .x = 0x80000, .y = 0x90000, .weights = 0x100000, .inner = 384, .blocks = 1024 };
    try matrix.check(ok);
    var j = ok;
    j.inner = 0;
    try std.testing.expectError(error.InnerOutOfRange, matrix.check(j));
    j.inner = 385;
    try std.testing.expectError(error.InnerOutOfRange, matrix.check(j));
    j = ok;
    j.blocks = 0;
    try std.testing.expectError(error.BlocksOutOfRange, matrix.check(j));
    j.blocks = 1025;
    try std.testing.expectError(error.BlocksOutOfRange, matrix.check(j));
    j = ok;
    j.x += 8;
    try std.testing.expectError(error.AddressMisaligned, matrix.check(j));
    j = ok;
    j.weights += 16;
    try std.testing.expectError(error.AddressMisaligned, matrix.check(j));
}

test "tensix matrix the reader keeps eight requests open and no more" {
    const o = options();
    var im = try matrix.build(gpa, o);
    defer im.deinit(gpa);
    var buf: [matrix.max_jobs]Job = undefined;
    const jobs = try layout(&.{ spec(24, 2, 0, 0), spec(16, 3, 1, 1) }, &buf);
    const m = try Model.init(gpa, .{ .o = o, .timing = .{ .read_delay = 30000, .lines = 8 } }, im);
    defer m.deinit();
    try runOne(m, jobs, .{ .fixed = fixed_orders[0] });
    try std.testing.expectEqual(@as(u32, 8), m.stats.max_open);
}

fn mathLog(allocator: Allocator, fidelity: shared.Fidelity) ![]sim.Access {
    var o = options();
    o.fidelity = fidelity;
    var im = try matrix.build(allocator, o);
    defer im.deinit(allocator);
    var s = try Sim.init(allocator);
    defer s.deinit();
    s.write32(o.args + @offsetOf(matrix.Header, "flag"), 1);
    try s.run(im.math);
    return allocator.dupe(sim.Access, s.log.items);
}

test "tensix matrix four phases differ from two phases in the pass count only" {
    const two = try mathLog(gpa, .hifi2);
    defer gpa.free(two);
    const four = try mathLog(gpa, .hifi4);
    defer gpa.free(four);
    try std.testing.expectEqual(two.len, four.len);
    var differ: usize = 0;
    for (two, four) |a, b| {
        if (std.meta.eql(a, b)) continue;
        differ += 1;
        try std.testing.expectEqual(sim.Access{ .store = .{ config.mopReg(1), 2 } }, a);
        try std.testing.expectEqual(sim.Access{ .store = .{ config.mopReg(1), 4 } }, b);
    }
    try std.testing.expectEqual(@as(usize, 1), differ);
}

test "tensix matrix writes the ELF files when VULCAN_TENSIX_OUT names a directory" {
    const dir_path = std.testing.environ.getPosix("VULCAN_TENSIX_OUT") orelse return error.SkipZigTest;
    const io = std.testing.io;
    var im = try matrix.build(gpa, options());
    defer im.deinit(gpa);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    for ([_][]const u8{ "ncrisc", "trisc0", "trisc1", "trisc2" }, [_]@TypeOf(im.reader){ im.reader, im.unpack, im.math, im.pack }) |core, image| {
        var name: [32]u8 = undefined;
        const bytes = try elf.elf32(gpa, image);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "matrix.{s}.elf", .{core}), .data = bytes });
    }
}
