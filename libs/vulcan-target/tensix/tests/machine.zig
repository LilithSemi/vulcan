//! The four control cores of one tile that run the expert programs, with a model of the three
//! coprocessor threads and of the network interface of the reader. The cores run one instruction
//! at a time in an order that the test chooses. After each instruction the model moves on: the
//! threads run their words, the unpackers read L1 and the packers write it after random delays, and
//! requests to card memory copy their bytes into L1 in random pieces. Every check fails the run.

const std = @import("std");
const sim = @import("sim.zig");
const config = @import("../config.zig");
const encode = @import("../encode.zig");
const expert = @import("../expert.zig");
const shared = @import("../shared.zig");

const Sim = sim.Sim;
const Error = sim.Error;
const Allocator = std.mem.Allocator;

/// A job of expert `e`. A `count` of zero means all slices.
/// `xid` names the contents of the x tiles. Jobs without it use their own number.
pub const Job = struct { x: u32, y: u32, e: u32, first: u32 = 0, count: u32 = 0, xid: ?u32 = null };

/// The counts of one job in the counts of the whole run: the chunks that the reader asks for and
/// the rows that TRISC0 unpacks, before the job and in it. The rows are those that a job multiplies.
pub const Plan = struct { first: u32, count: u32, chunk_base: u32, chunks: u32, row_base: u32, rows: u32 };

/// The place of a row of the weight stream of a job: in the stream of rows that the ring takes, with
/// the rows that other slices own, and in the rows of the whole expert.
pub const RowAt = struct { stream: u32, layout: u32 };

/// The first row of the run of the slices of a job in block `q` of w2, counted from the start of w2.
fn runRow(g: expert.Geometry, first: u32, q: u32) u32 {
    return q * g.k2 + first * g.slice_rows;
}

/// The chunks that hold the run.
fn runChunks(g: expert.Geometry, first: u32, count: u32, q: u32) u32 {
    const at = runRow(g, first, q);
    return (at + count * g.slice_rows + g.chunk_rows - 1) / g.chunk_rows - at / g.chunk_rows;
}

fn w1Rows(g: expert.Geometry, count: u32) u32 {
    return count * g.slice_blocks * g.k1;
}

fn hiddenTiles(g: expert.Geometry, count: u32) u32 {
    return count * g.slice_rows;
}

/// The chunks of a job: the chunks of w1 of its slices and the chunks of its runs in w2.
fn jobChunks(g: expert.Geometry, first: u32, count: u32) u32 {
    var n = count * g.slice_chunks;
    for (0..g.blocks2) |q| n += runChunks(g, first, count, @intCast(q));
    return n;
}

fn makePlans(allocator: Allocator, g: expert.Geometry, jobs: []const Job) ![]Plan {
    const plans = try allocator.alloc(Plan, jobs.len);
    var chunks: u32 = 0;
    var rows: u32 = 0;
    for (jobs, plans) |job, *p| {
        const count = if (job.count == 0) g.slices else job.count;
        const first = if (job.count == 0) 0 else job.first;
        std.debug.assert(first + count <= g.slices);
        const n = jobChunks(g, first, count);
        const r = w1Rows(g, count) + g.blocks2 * hiddenTiles(g, count);
        p.* = .{ .first = first, .count = count, .chunk_base = chunks, .chunks = n, .row_base = rows, .rows = r };
        chunks += n;
        rows += r;
    }
    return plans;
}

fn totalChunks(plans: []const Plan) u32 {
    return if (plans.len == 0) 0 else plans[plans.len - 1].chunk_base + plans[plans.len - 1].chunks;
}

fn totalRows(plans: []const Plan) u32 {
    return if (plans.len == 0) 0 else plans[plans.len - 1].row_base + plans[plans.len - 1].rows;
}

pub const Timing = struct {
    /// The most steps before a read request starts to write L1.
    read_delay: u32 = 200,
    /// The most lines of 64 bytes that a request writes in one step.
    lines: u32 = 24,
    /// The most steps between two words of a thread.
    word_delay: u32 = 4,
    /// The most steps before an unpacker reads or a packer writes.
    unit_delay: u32 = 40,
    /// The most steps that a request start stays busy.
    busy: u32 = 6,
    /// Steps of the model for each instruction of a core.
    rate: u32 = 1,
};

pub const Config = struct {
    o: expert.Options,
    jobs: []const Job,
    port: u32 = 0,
    seed: u64 = 1,
    timing: Timing = .{},
    /// Drops this word when TRISC0 sends it.
    drop_word: ?u32 = null,
    drop_thread: u8 = 0,
    /// Prints nothing when a check fails.
    quiet: bool = false,
    /// Keeps the first words that TRISC1 sends.
    math_words: u32 = 0,
    /// The memory of the tile, when other cores of a test share it with the model.
    l1: ?[]u8 = null,
    /// The coordinates of the tile in the form of the logical identifier.
    node: u32 = own_node,
};

pub const bank_base: u32 = 0x10_0000;
pub const own_node: u32 = (3 << 6) | 2;
pub const sem_count = 8;

pub fn weightWord(e: u32, row: u32, n: u32) u32 {
    return e << 24 | row << 12 | n;
}

pub fn tileWord(kind: u32, j: u32, k: u32, n: u32) u32 {
    return kind << 28 | j << 22 | k << 10 | n;
}

pub const Read = struct { addr: u32, tiles: u32, delay: u32 };
pub const Land = struct { addr: u32, delay: u32 };

pub fn Fifo(comptime T: type, comptime n: usize) type {
    return struct {
        items: [n]T = undefined,
        len: usize = 0,

        pub fn full(f: @This()) bool {
            return f.len == n;
        }

        pub fn push(f: *@This(), v: T) void {
            f.items[f.len] = v;
            f.len += 1;
        }

        pub fn pop(f: *@This()) T {
            const v = f.items[0];
            std.mem.copyForwards(T, f.items[0 .. f.len - 1], f.items[1..f.len]);
            f.len -= 1;
            return v;
        }
    };
}

pub const Latch = struct {
    block: u9,
    /// A stall wait has conditions and a semaphore wait has semaphores.
    cond: u13 = 0,
    sems: u8 = 0,
    sem_cond: u2 = 0,
};

pub const Thread = struct {
    words: Fifo(u32, 16) = .{},
    wait: u32 = 0,
    latch: ?Latch = null,
    skip: u32 = 0,
    /// The replay buffer, where the next loaded word goes, and the entries that a replay still runs.
    rbuf: [32]u32 = @splat(0),
    load_at: u32 = 0,
    expand_at: u32 = 0,
    expand_left: u32 = 0,
    gpr: [64]u32 = @splat(0),
    ctx: u32 = 0,
    in1: Fifo(Read, 6) = .{},
    in0: Fifo(Read, 6) = .{},
    packs: Fifo(Land, 6) = .{},
    // Math thread counters of the block that it runs.
    mops: u32 = 0,
    vector: u32 = 0,
    blocks: u32 = 0,

    pub fn idle(t: Thread) bool {
        return t.expand_left == 0 and t.words.len == 0 and t.latch == null and t.in1.len == 0 and t.in0.len == 0 and t.packs.len == 0;
    }
};

pub const Request = struct {
    active: bool = false,
    id: u32 = 0,
    bank: u32 = 0,
    off: u32 = 0,
    ret: u32 = 0,
    n: u32 = 0,
    delay: u32 = 0,
    done: u32 = 0,
};

pub const Stats = struct {
    ticks: u64 = 0,
    requests: u32 = 0,
    max_open: u32 = 0,
    rows_unpacked: u32 = 0,
    rows_checked: u32 = 0,
    tiles_landed: u32 = 0,
    done_writes: u32 = 0,
    blocks: [2]u32 = .{ 0, 0 },
};

pub const Machine = struct {
    allocator: Allocator,
    c: Config,
    g: expert.Geometry,
    l1: []u8,
    owns_l1: bool = true,
    sims: [4]Sim,
    cpus: [4]sim.Cpu,
    images: [4]@import("../../riscv64/firmware.zig").Image,
    rng: std.Random.DefaultPrng,
    threads: [3]Thread = @splat(.{}),
    sems: [sem_count]struct { v: u8 = 0, max: u8 = 15 } = @splat(.{}),
    cfg: []u32,
    stride: u32,
    stats: Stats = .{},
    math_log: std.ArrayList(u32) = .empty,

    // Network interface.
    regs: [16]u32 = @splat(0),
    busy: u32 = 0,
    counters: [16]u32 = @splat(0),
    reqs: [8]Request = @splat(.{}),
    issued: u32 = 0,
    chunk_done: []bool,
    plans: []Plan,
    credited: u32 = 0,

    // Progress.
    in1_issued: u32 = 0,
    in1_read: u32 = 0,
    rows_released: u32 = 0,
    in0_issued: u32 = 0,
    in0_read: u32 = 0,
    math_mops: u32 = 0,
    packs_issued: u32 = 0,
    hidden_landed: [expert.max_jobs]u32 = @splat(0),
    y_landed: u32 = 0,
    last_produced: u32 = 0,
    last_consumed: u32 = 0,
    last_hidden_ready: u32 = 0,
    ended: [3]bool = @splat(false),
    flagged: bool = false,

    pub fn init(allocator: Allocator, c: Config, images: expert.Images) !*Machine {
        const m = try allocator.create(Machine);
        errdefer allocator.destroy(m);
        const g = try expert.geometry(c.o);
        const l1 = c.l1 orelse try allocator.alloc(u8, sim.l1_size);
        errdefer if (c.l1 == null) allocator.free(l1);
        if (c.l1 == null) @memset(l1, 0);
        const cfg = try allocator.alloc(u32, 0x4000);
        errdefer allocator.free(cfg);
        @memset(cfg, 0);
        const plans = try makePlans(allocator, g, c.jobs);
        errdefer allocator.free(plans);
        const chunk_done = try allocator.alloc(bool, totalChunks(plans));
        errdefer allocator.free(chunk_done);
        m.* = .{
            .allocator = allocator,
            .c = c,
            .g = g,
            .l1 = l1,
            .owns_l1 = c.l1 == null,
            .sims = undefined,
            .cpus = undefined,
            .images = .{ images.reader, images.unpack, images.math, images.pack },
            .rng = std.Random.DefaultPrng.init(c.seed),
            .cfg = cfg,
            .stride = (g.chunks + expert.banks - 1) / expert.banks * g.chunk_bytes,
            .chunk_done = chunk_done,
            .plans = plans,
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

    pub fn deinit(m: *Machine) void {
        const allocator = m.allocator;
        for (&m.sims) |*s| s.deinit();
        if (m.owns_l1) allocator.free(m.l1);
        allocator.free(m.cfg);
        allocator.free(m.chunk_done);
        allocator.free(m.plans);
        m.math_log.deinit(allocator);
        allocator.destroy(m);
    }

    pub fn fail(m: *const Machine, comptime fmt: []const u8, args: anytype) Error {
        if (!m.c.quiet) std.debug.print("expert model, step {d}: " ++ fmt ++ "\n", .{m.stats.ticks} ++ args);
        return error.CheckFailed;
    }

    fn rand(m: *Machine, max: u32) u32 {
        if (max == 0) return 0;
        return m.rng.random().intRangeAtMost(u32, 0, max);
    }

    pub fn weights(m: *const Machine, e: u32) u32 {
        return bank_base + e * m.stride;
    }

    fn hiddenBytes(m: *const Machine) u32 {
        return m.g.hidden_tiles * expert.tile_bytes;
    }

    /// The job whose chunks include chunk `n` of the whole run.
    fn jobOfChunk(m: *const Machine, n: u32) usize {
        for (m.plans, 0..) |p, j| if (n < p.chunk_base + p.chunks) return j;
        unreachable;
    }

    /// The job that multiplies row `n` of the whole run.
    fn jobOfRow(m: *const Machine, n: u32) usize {
        for (m.plans, 0..) |p, j| if (n < p.row_base + p.rows) return j;
        unreachable;
    }

    /// The chunk of the expert that the reader must ask for as chunk `k` of job `j`.
    pub fn chunkOf(m: *const Machine, j: usize, k: u32) u32 {
        const p = m.plans[j];
        const w1 = p.count * m.g.slice_chunks;
        if (k < w1) return p.first * m.g.slice_chunks + k;
        var left = k - w1;
        for (0..m.g.blocks2) |q| {
            const n = runChunks(m.g, p.first, p.count, @intCast(q));
            if (left < n) return m.g.w1_chunks + runRow(m.g, p.first, @intCast(q)) / m.g.chunk_rows + left;
            left -= n;
        }
        unreachable;
    }

    /// The place of row `n` of job `j` that the job multiplies.
    pub fn rowAt(m: *const Machine, j: usize, n: u32) RowAt {
        const p = m.plans[j];
        const g = m.g;
        const w1 = w1Rows(g, p.count);
        if (n < w1) return .{ .stream = n, .layout = p.first * g.slice_blocks * g.k1 + n };
        const len = hiddenTiles(g, p.count);
        const q = (n - w1) / len;
        const r = (n - w1) % len;
        var stream = p.count * g.slice_chunks * g.chunk_rows;
        for (0..q) |b| stream += g.chunk_rows * runChunks(g, p.first, p.count, @intCast(b));
        const at = runRow(g, p.first, q);
        return .{ .stream = stream + at % g.chunk_rows + r, .layout = g.blocks1 * g.k1 + at + r };
    }

    /// The row of the stream of the whole run where real row `n` is, or the end of the stream.
    fn streamOf(m: *const Machine, n: u32) u32 {
        if (n >= totalRows(m.plans)) return m.g.chunk_rows * totalChunks(m.plans);
        const j = m.jobOfRow(n);
        return m.g.chunk_rows * m.plans[j].chunk_base + m.rowAt(j, n - m.plans[j].row_base).stream;
    }

    pub fn write32(m: *Machine, address: u32, v: u32) void {
        std.mem.writeInt(u32, m.l1[address..][0..4], v, .little);
    }

    pub fn read32(m: *const Machine, address: u32) u32 {
        return std.mem.readInt(u32, m.l1[address..][0..4], .little);
    }

    /// What the host does before each start: writes the arguments, the x tiles and the jobs, and
    /// puts the cores at their entry. The images and the contents of the ring stay as they are.
    pub fn begin(m: *Machine) void {
        const a = m.c.o.args;
        @memset(m.l1[a..][0 .. expert.jobs_offset + expert.max_jobs * @sizeOf(expert.Job)], 0);
        m.writeJobs();
        m.write32(m.c.o.done, 0);
        for (&m.cpus, m.images) |*cpu, image| cpu.* = .{ .pc = image.entry };
        m.resetState();
    }

    /// What the host writes for the jobs: the counts, the job table and the x tiles, and zero in the y tiles.
    pub fn writeJobs(m: *Machine) void {
        const a = m.c.o.args;
        m.write32(a + @offsetOf(expert.Header, "jobs"), @intCast(m.c.jobs.len));
        m.write32(a + @offsetOf(expert.Header, "port"), m.c.port);
        for (m.c.jobs, 0..) |job, j| {
            const at = a + expert.jobs_offset + @as(u32, @intCast(j)) * @sizeOf(expert.Job);
            m.write32(at + @offsetOf(expert.Job, "x"), job.x);
            m.write32(at + @offsetOf(expert.Job, "y"), job.y);
            m.write32(at + @offsetOf(expert.Job, "weights"), m.weights(job.e));
            m.write32(at + @offsetOf(expert.Job, "first"), job.first);
            m.write32(at + @offsetOf(expert.Job, "count"), job.count);
            for (0..m.c.o.latent / 32) |k| {
                const tile = m.l1[job.x + k * expert.tile_bytes ..][0..expert.tile_bytes];
                for (0..expert.tile_bytes / 4) |n| std.mem.writeInt(u32, tile[4 * n ..][0..4], tileWord(1, @intCast(j), @intCast(k), @intCast(n)), .little);
            }
            @memset(m.l1[job.y..][0 .. m.c.o.latent / 32 * expert.tile_bytes], 0);
        }
    }

    /// Replaces the jobs of the model for the next round.
    pub fn setJobs(m: *Machine, jobs: []const Job) !void {
        m.c.jobs = jobs;
        m.allocator.free(m.chunk_done);
        m.allocator.free(m.plans);
        m.plans = try makePlans(m.allocator, m.g, jobs);
        m.chunk_done = try m.allocator.alloc(bool, totalChunks(m.plans));
    }

    /// Forgets the progress of the last start.
    pub fn resetState(m: *Machine) void {
        for (&m.sims) |*s| s.last_load = null;
        m.regs = @splat(0);
        m.busy = 0;
        @memset(&m.counters, 0);
        m.reqs = @splat(.{});
        m.issued = 0;
        @memset(m.chunk_done, false);
        m.credited = 0;
        m.in1_issued = 0;
        m.in1_read = 0;
        m.rows_released = 0;
        m.in0_issued = 0;
        m.in0_read = 0;
        m.math_mops = 0;
        m.packs_issued = 0;
        m.hidden_landed = @splat(0);
        m.y_landed = 0;
        m.last_produced = 0;
        m.last_consumed = 0;
        m.last_hidden_ready = 0;
        m.ended = @splat(false);
        m.flagged = false;
        m.stats = .{};
        for (&m.threads) |*t| {
            t.mops = 0;
            t.vector = 0;
            t.blocks = 0;
        }
    }

    pub const Order = union(enum) {
        /// The cores in turn, as the bytes of the slice say, and again from the start.
        fixed: []const u8,
        /// Random cores, in runs of up to `run` instructions.
        random: struct { seed: u64, run: u32 },
    };

    pub fn run(m: *Machine, order: Order, max_ticks: u64) Error!void {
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

    fn stuck(m: *Machine) Error {
        const o = m.c.o;
        const h = o.args;
        if (!m.c.quiet) std.debug.print("stuck: pcs {x} {x} {x} {x}, produced {d} consumed {d} hidden_ready {d}, requests {d}, rows read {d}, landed {d}\n", .{
            m.cpus[0].pc,
            m.cpus[1].pc,
            m.cpus[2].pc,
            m.cpus[3].pc,
            m.read32(h + @offsetOf(expert.Header, "produced")),
            m.read32(h + @offsetOf(expert.Header, "consumed")),
            m.read32(h + @offsetOf(expert.Header, "hidden_ready")),
            m.issued,
            m.in1_read,
            m.stats.tiles_landed,
        });
        return error.CheckFailed;
    }

    pub fn finalChecks(m: *Machine, with_done: bool) Error!void {
        const o = m.c.o;
        const jobs: u32 = @intCast(m.c.jobs.len);
        const h = o.args;
        const total = totalChunks(m.plans);
        if (m.issued != total) return m.fail("{d} requests for {d} chunks", .{ m.issued, total });
        if (m.read32(h + @offsetOf(expert.Header, "produced")) != m.g.chunk_rows * total) return m.fail("produced is wrong at the end", .{});
        if (m.read32(h + @offsetOf(expert.Header, "hidden_ready")) != jobs) return m.fail("hidden_ready is wrong at the end", .{});
        if (with_done and (m.stats.done_writes != 1 or m.read32(o.done) != 1)) return m.fail("done written {d} times", .{m.stats.done_writes});
        if (m.in1_read != totalRows(m.plans) or m.in0_read != m.in1_read) return m.fail("rows read: {d} and {d}", .{ m.in1_read, m.in0_read });
        var tiles: u32 = 0;
        var blocks: u32 = 0;
        for (m.plans) |p| {
            tiles += hiddenTiles(m.g, p.count) + o.latent / 32;
            blocks += p.count * m.g.slice_blocks + m.g.blocks2;
        }
        if (m.stats.tiles_landed != tiles) return m.fail("{d} tiles landed", .{m.stats.tiles_landed});
        for (m.counters) |n| if (n != 0) return m.fail("a transaction counter is not zero", .{});
        for (m.threads) |t| if (!t.idle()) return m.fail("a thread has work left", .{});
        for ([_]u32{ config.unpack_sync, config.math_pack, config.pack_landed }) |s| {
            if (m.sems[s].v != 0) return m.fail("semaphore {d} is {d} at the end", .{ s, m.sems[s].v });
        }
        for (m.threads[1..2]) |t| if (t.blocks != blocks) return m.fail("{d} blocks of math", .{t.blocks});
    }

    // Memory behind the banks.

    fn bankWord(m: *const Machine, bank: u32, off: u32) u32 {
        const rel = off - bank_base;
        const e = rel / m.stride;
        const local = rel % m.stride;
        const in_chunk = local % m.g.chunk_bytes;
        const turn = shared.bankTurn(off - in_chunk);
        const ci = local / m.g.chunk_bytes * expert.banks + (bank +% expert.banks -% turn) % expert.banks;
        if (ci >= m.g.chunks) return 0xdead_beef;
        const row = ci * m.g.chunk_rows + in_chunk / m.g.row_bytes;
        return weightWord(e, row, in_chunk % m.g.row_bytes / 4);
    }

    // The bus of a core.

    fn self(ctx: *anyopaque) *Machine {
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
        if (inArea(address, o.ring, m.g.ring_bytes) or inArea(address, o.hidden_at, m.hiddenBytes())) {
            return m.fail("core {d} stores into a data area at {x}", .{ id, address });
        }
        const tiles = o.latent / 32 * expert.tile_bytes;
        for (m.c.jobs) |job| {
            if (inArea(address, job.x, tiles) or inArea(address, job.y, tiles)) {
                return m.fail("core {d} stores into a tile at {x}", .{ id, address });
            }
        }
        for ([_]expert.Core{ o.reader, o.unpack, o.math, o.pack }) |core| {
            if (inArea(address, core.base, core.limit - core.base)) return m.fail("core {d} stores into code at {x}", .{ id, address });
        }
        if (address == o.done) {
            if (id != 3 or v != 1) return m.fail("done written by core {d} with {d}", .{ id, v });
            m.stats.done_writes += 1;
            if (m.stats.done_writes > 1) return m.fail("done written twice", .{});
            if (!(m.ended[0] and m.ended[1] and m.ended[2])) return m.fail("done before every core is at its end", .{});
            var landed: u32 = 0;
            for (m.plans) |p| landed += hiddenTiles(m.g, p.count) + o.latent / 32;
            if (m.stats.tiles_landed != landed) return m.fail("done before the tiles are in L1", .{});
            return;
        }
        if (address -% o.args >= expert.jobs_offset + expert.max_jobs * @sizeOf(expert.Job)) return m.fail("core {d} stores at {x}", .{ id, address });
        if (address - o.args >= expert.jobs_offset) return m.fail("core {d} stores into a job", .{id});
        try m.checkHeader(id, address - o.args, v);
    }

    fn checkHeader(m: *Machine, writer: u8, off: u32, v: u32) Error!void {
        const H = expert.Header;
        if (off == @offsetOf(H, "flag")) {
            if (writer != 1 or v != 1) return m.fail("flag written by core {d} with {d}", .{ writer, v });
            m.flagged = true;
        } else if (off == @offsetOf(H, "produced")) {
            if (writer != 0) return m.fail("produced written by core {d}", .{writer});
            if (v != m.last_produced + m.g.chunk_rows) return m.fail("produced goes from {d} to {d}", .{ m.last_produced, v });
            const chunk = v / m.g.chunk_rows - 1;
            if (chunk >= m.chunk_done.len) return m.fail("produced counts chunk {d} that does not exist", .{chunk});
            for (m.chunk_done[0 .. chunk + 1]) |d| if (!d) return m.fail("produced counts a chunk that has not arrived", .{});
            m.last_produced = v;
        } else if (off == @offsetOf(H, "consumed")) {
            if (writer != 1) return m.fail("consumed written by core {d}", .{writer});
            if (v < m.last_consumed) return m.fail("consumed goes back from {d} to {d}", .{ m.last_consumed, v });
            const done = m.streamOf(@min(m.in1_read, m.rows_released));
            if (v > done) return m.fail("consumed {d} is ahead of the {d} rows that are read and the {d} that are released", .{ v, m.in1_read, m.rows_released });
            m.last_consumed = v;
        } else if (off == @offsetOf(H, "hidden_ready")) {
            if (writer != 3) return m.fail("hidden_ready written by core {d}", .{writer});
            if (v != m.last_hidden_ready + 1) return m.fail("hidden_ready goes from {d} to {d}", .{ m.last_hidden_ready, v });
            if (m.hidden_landed[v - 1] != hiddenTiles(m.g, m.plans[v - 1].count)) return m.fail("hidden_ready {d} with {d} tiles in L1", .{ v, m.hidden_landed[v - 1] });
            m.last_hidden_ready = v;
        } else if (off >= @offsetOf(H, "ended") and off < @offsetOf(H, "ended") + 12) {
            const i = (off - @offsetOf(H, "ended")) / 4;
            if (writer != i or v != 1 or m.ended[i]) return m.fail("ended {d} written by core {d}", .{ i, writer });
            m.ended[i] = true;
            if (i == 0 and m.last_produced != m.g.chunk_rows * m.chunk_done.len) return m.fail("the reader ends before the last chunk", .{});
        } else return m.fail("store to header offset {d} by core {d}", .{ off, writer });
    }

    // Registers of the threads.

    fn threadLoad(m: *Machine, t: u8, a: u32) Error!u32 {
        const th = &m.threads[t];
        if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) return 0;
            if (off >= 0x20 and off < 0x20 + 4 * sem_count and off % 4 == 0) return m.sems[(off - 0x20) / 4].v;
        } else if (config.cfg.contains(a)) {
            return m.cfg[(a - config.cfg.base) / 4];
        } else if (config.gpr.contains(a)) {
            const i = (a - config.gpr.base) / 4;
            if (i < 64) return th.gpr[i];
        } else if (config.debug.contains(a)) return 0;
        return m.fail("thread {d} reads {x}", .{ t, a });
    }

    fn threadStore(m: *Machine, t: u8, a: u32, v: u32) Error!void {
        const th = &m.threads[t];
        if (config.push.contains(a)) {
            if (a != config.push.base) return m.fail("push at {x}", .{a});
            if (t == m.c.drop_thread and m.c.drop_word == v) return;
            if (th.words.full()) return error.Stall;
            th.words.push(v);
        } else if (config.pcbuf.contains(a)) {
            const off = a - config.pcbuf.base;
            if (off == 4 or off == 8) {
                if (!th.idle() or th.wait > 0) return error.Stall;
            } else if (off >= 0x20 and off < 0x20 + 4 * sem_count and off % 4 == 0) {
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

    fn released(m: *Machine, t: u8, l: Latch) bool {
        const th = &m.threads[t];
        if (l.sems != 0) {
            for (0..sem_count) |i| {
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

    fn advanceThread(m: *Machine, t: u8) Error!void {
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
        if (th.expand_left > 0) {
            const ins = encode.Instruction.decode(th.rbuf[th.expand_at]) orelse return m.fail("thread {d} replays {x} that is no instruction", .{ t, th.rbuf[th.expand_at] });
            if (th.latch) |l| if (l.block & blockBits(ins) != 0) return;
            if (!try m.exec(t, ins)) return;
            try m.logWord(t, ins, th.rbuf[th.expand_at]);
            th.expand_at += 1;
            th.expand_left -= 1;
            th.wait = m.rand(m.c.timing.word_delay);
            return;
        }
        if (th.words.len == 0) return;
        const w = th.words.items[0];
        if (th.skip > 0) {
            th.rbuf[th.load_at] = w;
            th.load_at += 1;
            th.skip -= 1;
            _ = th.words.pop();
            return;
        }
        const ins = encode.Instruction.decode(w) orelse return m.fail("thread {d} gets word {x} that is no instruction", .{ t, w });
        if (th.latch) |l| if (l.block & blockBits(ins) != 0) return;
        if (!try m.exec(t, ins)) return;
        try m.logWord(t, ins, w);
        _ = th.words.pop();
        th.wait = m.rand(m.c.timing.word_delay);
    }

    /// The words that the math thread runs, in order, without the replays and the words they load.
    fn logWord(m: *Machine, t: u8, ins: encode.Instruction, w: u32) Error!void {
        if (t != 1 or ins == .replay or m.math_log.items.len >= m.c.math_words) return;
        try m.math_log.append(m.allocator, w);
    }

    fn exec(m: *Machine, t: u8, ins: encode.Instruction) Error!bool {
        const th = &m.threads[t];
        const unit = m.c.timing.unit_delay;
        switch (ins) {
            .replay => |r| if (r.load) {
                th.skip = r.count;
                th.load_at = r.index;
            } else {
                th.expand_at = r.index;
                th.expand_left = r.count;
            },
            .stallwait => |s| th.latch = .{ .block = s.block_mask, .cond = s.condition_mask },
            .semwait => |s| th.latch = .{ .block = s.block_mask, .sems = s.semaphore_mask, .sem_cond = s.condition_mask },
            .seminit => |s| for (0..sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                m.sems[i] = .{ .v = s.new_value, .max = s.new_max };
            },
            .semget => |s| for (0..sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
                if (m.sems[i].v == 0) return m.fail("thread {d} gets semaphore {d} at zero", .{ t, i });
                m.sems[i].v -= 1;
                if (t == 0 and i == config.unpack_sync) m.rows_released += 1;
            },
            .sempost => |s| {
                for (0..sem_count) |i| if (s.semaphore_mask >> @intCast(i) & 1 != 0) {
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
                    const first: encode.Instruction = .{ .mvmul = .{} };
                    if (th.rbuf[16] != first.word()) return m.fail("a multiply runs with {x} in the replay buffer", .{th.rbuf[16]});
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
            .sfpload => if (t == 1) {
                const need = m.g.k1 * 4;
                if (th.mops != need) return m.fail("the activation starts after {d} of {d} multiplies", .{ th.mops, need });
                th.vector += 1;
            },
            else => {},
        }
        return true;
    }

    fn endMathBlock(m: *Machine) Error!void {
        const th = &m.threads[1];
        var rest = th.blocks;
        var j: usize = 0;
        while (j < m.plans.len and rest >= m.plans[j].count * m.g.slice_blocks + m.g.blocks2) : (j += 1) {
            rest -= m.plans[j].count * m.g.slice_blocks + m.g.blocks2;
        }
        if (j == m.plans.len) return m.fail("block {d} is after the last job", .{th.blocks});
        const w1 = rest < m.plans[j].count * m.g.slice_blocks;
        const mops = (if (w1) m.g.k1 else hiddenTiles(m.g, m.plans[j].count)) * 4;
        if (th.mops != mops) return m.fail("block {d} has {d} multiplies, not {d}", .{ th.blocks, th.mops, mops });
        const loads: u32 = if (w1) 128 else 0;
        if (th.vector != loads) return m.fail("block {d} has {d} vector loads, not {d}", .{ th.blocks, th.vector, loads });
        th.mops = 0;
        th.vector = 0;
        th.blocks += 1;
    }

    fn advanceUnits(m: *Machine, t: u8) Error!void {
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

    fn readWeights(m: *Machine, r: Read) Error!void {
        const o = m.c.o;
        const n = m.in1_read;
        if (n >= totalRows(m.plans)) return m.fail("a row after the last one", .{});
        const j = m.jobOfRow(n);
        const place = m.rowAt(j, n - m.plans[j].row_base);
        const at = o.ring + (m.g.chunk_rows * m.plans[j].chunk_base + place.stream) % m.g.ring_rows * m.g.row_bytes;
        if (r.addr != at or r.tiles != 4) return m.fail("row {d} is read from {x} with {d} tiles, not from {x}", .{ n, r.addr, r.tiles, at });
        const e = m.c.jobs[j].e;
        const bytes = m.l1[r.addr..][0..m.g.row_bytes];
        for (0..m.g.row_bytes / 4) |i| {
            const got = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            const want = weightWord(e, place.layout, @intCast(i));
            if (got != want) return m.fail("row {d} word {d} is {x}, not {x}", .{ n, i, got, want });
        }
        m.in1_read += 1;
        m.stats.rows_checked += 1;
    }

    fn readTile(m: *Machine, r: Read) Error!void {
        const o = m.c.o;
        const n = m.in0_read;
        if (n >= totalRows(m.plans)) return m.fail("a tile row after the last one", .{});
        const j: u32 = @intCast(m.jobOfRow(n));
        const row = n - m.plans[j].row_base;
        const hidden = hiddenTiles(m.g, m.plans[j].count);
        const w1_rows = w1Rows(m.g, m.plans[j].count);
        var at: u32 = undefined;
        var kind: u32 = undefined;
        var k: u32 = undefined;
        if (row < w1_rows) {
            k = row % m.g.k1;
            at = m.c.jobs[j].x + k * expert.tile_bytes;
            kind = 1;
        } else {
            k = (row - w1_rows) % hidden;
            at = o.hidden_at + k * expert.tile_bytes;
            kind = 2;
            if (m.last_hidden_ready < j + 1) return m.fail("the second matrix of job {d} starts before hidden_ready", .{j});
            if (m.hidden_landed[j] != hidden) return m.fail("the hidden tiles of job {d} are not all in L1", .{j});
        }
        if (r.addr != at) return m.fail("tile row {d} is read from {x}, not from {x}", .{ n, r.addr, at });
        const bytes = m.l1[at..][0..expert.tile_bytes];
        for (0..expert.tile_bytes / 4) |i| {
            const got = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            const name = if (kind == 1) m.c.jobs[j].xid orelse j else j;
            if (got != tileWord(kind, name, k, @intCast(i))) return m.fail("tile {d} of kind {d} in job {d} has {x} at word {d}", .{ k, kind, j, got, i });
        }
        m.in0_read += 1;
    }

    fn land(m: *Machine, l: Land) Error!void {
        const o = m.c.o;
        const lat = o.latent / 32;
        var j: u32 = 0;
        var i = m.stats.tiles_landed;
        while (j < m.plans.len and i >= hiddenTiles(m.g, m.plans[j].count) + lat) : (j += 1) i -= hiddenTiles(m.g, m.plans[j].count) + lat;
        if (j == m.plans.len) return m.fail("a tile lands after the last job", .{});
        const hidden = hiddenTiles(m.g, m.plans[j].count);
        if (i < hidden) {
            const at = o.hidden_at + i * expert.tile_bytes;
            if (l.addr != at) return m.fail("hidden tile {d} of job {d} goes to {x}, not to {x}", .{ i, j, l.addr, at });
            if (m.in0_read < m.plans[j].row_base) return m.fail("hidden tile {d} of job {d} overwrites tiles that are not read", .{ i, j });
            fillTile(m.l1[at..][0..expert.tile_bytes], 2, j, i);
            m.hidden_landed[j] += 1;
        } else {
            const at = m.c.jobs[j].y + (i - hidden) * expert.tile_bytes;
            if (l.addr != at) return m.fail("y tile {d} of job {d} goes to {x}, not to {x}", .{ i - hidden, j, l.addr, at });
            fillTile(m.l1[at..][0..expert.tile_bytes], 3, j, i - hidden);
            m.y_landed += 1;
        }
        m.stats.tiles_landed += 1;
    }

    fn fillTile(bytes: []u8, kind: u32, j: u32, k: u32) void {
        for (0..expert.tile_bytes / 4) |i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], tileWord(kind, j, k, @intCast(i)), .little);
    }

    pub fn advance(m: *Machine) Error!void {
        try m.advanceNiu();
        for (0..3) |t| try m.advanceThread(@intCast(t));
    }

    // Network interface.

    fn niuLoad(m: *Machine, off: u32) Error!u32 {
        if (off == 0x40) return @intFromBool(m.busy > 0);
        if (off == 0x148) return m.c.node | 0xab_c000;
        if (off >= 0x240 and off < 0x240 + 4 * 16 and off % 4 == 0) return m.counters[(off - 0x240) / 4];
        if (off < 0x300 and off % 4 == 0) return 0;
        return m.fail("the reader reads network interface {x}", .{off});
    }

    fn niuStore(m: *Machine, off: u32, v: u32) Error!void {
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

    fn issue(m: *Machine) Error!void {
        const o = m.c.o;
        const n = m.issued;
        if (n >= m.chunk_done.len) return m.fail("a request after the last chunk", .{});
        const job = m.jobOfChunk(n);
        const ci = m.chunkOf(job, n - m.plans[job].chunk_base);
        const r = m.regs;
        const off = m.weights(m.c.jobs[job].e) + ci / expert.banks * m.g.chunk_bytes;
        const bank = (ci + shared.bankTurn(off)) % expert.banks;
        const slot = o.ring + n % m.g.ring_chunks * m.g.chunk_bytes;
        const id = n % 8;
        const coord = ((12 + 3 * (bank % 4) + m.c.port) << 6) | (17 + bank / 4);
        if (r[8] % 64 != 0 or r[0] % 64 != 0 or r[3] % 64 != 0) return m.fail("a request is not aligned to 64 bytes", .{});
        if (r[3] < o.ring or r[3] + r[8] > o.ring + m.g.ring_bytes) return m.fail("a request writes {x} outside the ring", .{r[3]});
        if (r[7] != 0x10 or r[8] != m.g.chunk_bytes or r[9] != 0 or r[1] != 0 or r[4] != 0) return m.fail("request fields: ctrl {x} length {d}", .{ r[7], r[8] });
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

    fn advanceNiu(m: *Machine) Error!void {
        if (m.busy > 0) m.busy -= 1;
        for (&m.reqs) |*q| {
            if (!q.active) continue;
            if (q.delay > 0) {
                q.delay -= 1;
                continue;
            }
            const left = m.g.chunk_bytes - q.done;
            const bytes = @min(left, (1 + m.rand(m.c.timing.lines - 1)) * 64);
            const at = q.ret + q.done;
            for (m.rows_released..m.in1_issued) |row| {
                const lo = m.c.o.ring + m.streamOf(@intCast(row)) % m.g.ring_rows * m.g.row_bytes;
                if (at < lo + m.g.row_bytes and lo < at + bytes) {
                    return m.fail("chunk {d} overwrites row {d} that is not released", .{ q.n, row });
                }
            }
            for (0..bytes / 4) |i| {
                const w = m.bankWord(q.bank, q.off + q.done + @as(u32, @intCast(4 * i)));
                std.mem.writeInt(u32, m.l1[at + 4 * i ..][0..4], w, .little);
            }
            q.done += bytes;
            if (q.done == m.g.chunk_bytes) {
                m.counters[q.id] -= 1;
                m.chunk_done[q.n] = true;
                q.active = false;
            }
        }
    }
};
