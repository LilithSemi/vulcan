//! The gated delta net of Qwen for up to 256 rows as one round of the images of reading.zig. A card has
//! a share of the value heads for all rows, and it makes a part of the output that the next hyper round
//! adds to the parts of the other cards.
//!
//! The tiles of a card have three roles:
//!
//! - The root reads the input from host memory, 32 rows at a time, and sends it to all workers. Later
//!   it collects the outputs of the cores and sends them to the workers.
//! - 70 workers make the projections. The first ones also have the convolution and its history. A
//!   worker sends its results to the cores that need them. After the last chunk of the input each worker
//!   makes one or two columns of the output from what the cores give.
//! - 48 cores have one head and 32 of its value columns each, with the lists of delta_plan.zig. The
//!   four cores of a head tell each other their squares for the norm.
//!
//! The marks of a list are for timing programs: `n` for the results of chunk `n` in a worker or a core,
//! and `max_chunks + n` for the columns of the output.
//!
//! All of it is data: this file makes the lists of delta.zig and delta_moves.zig, the constants and the
//! weights of each tile as pages of card memory.

const std = @import("std");
const delta = @import("delta.zig");
const delta_moves = @import("delta_moves.zig");
const encode = @import("encode.zig");
const grid = @import("grid.zig");
const grid_plan = @import("grid_plan.zig");
const hyper_data = @import("hyper_data.zig");
const plan = @import("delta_plan.zig");
const queue = @import("queue.zig");
const reading = @import("reading.zig");
const vector = @import("vector.zig");

const Allocator = std.mem.Allocator;
const Builder = plan.Builder;
const Move = delta_moves.Move;
const Order = delta_moves.Order;
const words = reading.delta_words;
pub const Coord = grid_plan.Coord;
pub const page_bytes = delta_moves.page_bytes;
const wide = plan.wide;
const narrow = plan.narrow;
const weight_tile = plan.weight_tile;

/// The shares of the heads. Card `c` has the share `c`.
pub const shares = reading.y_parts;
pub const max_chunks = 8;
pub const max_rows = 32 * max_chunks;
/// The heads of a share, and the tiles of a head.
pub const value_heads = 12;
pub const key_heads = 4;
const parts = plan.parts;
pub const cores = value_heads * parts;
pub const workers = 70;
/// The channels of a head, of all q or k, and of all v.
const head_width = 32 * parts;
const keys_width = shares * key_heads * head_width;
const values_width = shares * value_heads * head_width;

pub const Shape = struct {
    /// The input and the output in tiles of 32 values.
    columns: u32 = 80,

    pub fn valid(s: Shape) bool {
        return s.columns >= 1 and s.columns <= 2 * workers and s.columns <= grid_plan.Size.all.columns();
    }

    fn width(s: Shape) usize {
        return 32 * @as(usize, s.columns);
    }

    /// The host bytes of the output part of a card: the tiles of all columns for the first 32 rows, then
    /// those for the next. All chunks have their place, also in a short slab.
    pub fn partBytes(s: Shape) usize {
        return @as(usize, s.columns) * max_chunks * narrow;
    }
};

/// The tensors of a layer. The matrices are rows of little endian BF16 values, one row for each output.
/// The channels are all q heads, then all k heads, then all v heads.
pub const Weights = struct {
    in_qkv: []const u8,
    in_z: []const u8,
    in_a: []const u8,
    in_b: []const u8,
    /// Four taps for each channel, the oldest row first.
    conv: []const u8,
    out: []const u8,
    /// One value for each value head.
    a_log: []const f32,
    dt_bias: []const f32,
    norm: []const f32,

    pub fn valid(w: Weights, shape: Shape) bool {
        const heads = shares * value_heads;
        const channels = 2 * keys_width + values_width;
        const width = shape.width();
        return w.in_qkv.len == 2 * channels * width and w.in_z.len == 2 * values_width * width and
            w.in_a.len == 2 * heads * width and w.in_b.len == w.in_a.len and w.conv.len == 8 * channels and
            w.out.len == 2 * width * values_width and w.a_log.len == heads and w.dt_bias.len == heads and w.norm.len == head_width;
    }
};

fn value(bytes: []const u8, i: usize) f32 {
    return hyper_data.fromBf16(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
}

pub const Role = union(enum) {
    root,
    worker: u32,
    core: u32,
    /// The tile that has no work.
    spare,

    /// Every worker is in the first rectangle of the multicasts.
    pub fn of(c: Coord) Role {
        if (c.eql(grid_plan.root)) return .root;
        if (queue.rects[0].contains(c.x, c.y)) return .{ .worker = (c.x - 1) * 10 + (c.y - 2) };
        const i: u32 = (@as(u32, c.x) - 10) * 10 + (c.y - 2);
        return if (i < cores) .{ .core = i } else .spare;
    }

    fn coord(r: Role) Coord {
        return switch (r) {
            .worker => |i| .{ .x = @intCast(1 + i / 10), .y = @intCast(2 + i % 10) },
            .core => |i| .{ .x = @intCast(10 + i / 10), .y = @intCast(2 + i % 10) },
            else => grid_plan.root,
        };
    }

    /// The number of the tile among those with a state.
    pub fn stateIndex(r: Role) ?u32 {
        return switch (r) {
            .core => |i| i,
            .worker => |i| if (i < with_history) cores + i else null,
            else => null,
        };
    }
};

/// The projections of a worker.
const Task = union(enum) {
    /// Part `part` of the queries and of the keys of a head.
    keys: struct { head: u32, part: u32 },
    /// The values and the gates of a core.
    values: u32,
    /// a and b of all heads.
    rates,
    none,

    fn of(worker: u32) Task {
        if (worker < key_heads * parts) return .{ .keys = .{ .head = worker / parts, .part = worker % parts } };
        if (worker < key_heads * parts + cores) return .{ .values = worker - key_heads * parts };
        return if (worker == key_heads * parts + cores) .rates else .none;
    }
};

pub const with_history = key_heads * parts + cores;
/// The tiles that have a state, with one page each.
pub const states = cores + with_history;

/// The columns of the output that a worker makes.
fn outputsOf(shape: Shape, worker: u32) struct { [2]u32, usize } {
    var list: [2]u32 = undefined;
    var n: usize = 0;
    if (worker < shape.columns) {
        list[n] = worker;
        n += 1;
    }
    // The workers without a convolution are the last ones, so they get a second column first.
    const second = workers + (workers - 1 - worker);
    if (second < shape.columns) {
        list[n] = second;
        n += 1;
    }
    return .{ list, n };
}

// Tile memory. 0x40000 to 0x7d000 and 0x81000 to the end are free in a hyper round, between them is the
// record of the round.

const low_first = 0x4_0000;
const low_end = 0x7_d000;
const high_first = 0x8_1000;
const high_end = 0x18_0000;
const in_slots = 4;
const out_slots = 6;
const block_bytes = cores * narrow;

const core_at = struct {
    const lists = low_first;
    const list_pages = 5;
    const state = lists + list_pages * page_bytes;
    const scratch = state + page_bytes;
    /// Two sets of the squares of a head.
    const squares = scratch + Builder.scratch_tiles * wide;
    const result = squares + 2 * parts * wide;
    const end = result + 2 * narrow;
    const inputs = high_first;
    /// A chunk of delta_plan.zig, then its gates.
    const input_bytes = plan.Chunk.bytes + wide;
    const made = inputs + max_chunks * input_bytes;
};

const worker_at = struct {
    const lists = low_first;
    const list_pages = 4;
    const weights = lists + list_pages * page_bytes;
    /// The input chunks, later the outputs of the cores.
    const inputs = high_first;
    const input_bytes = 80 * narrow;
    const outputs = inputs + in_slots * input_bytes;
    /// The turned rows before the convolution, two tiles for each chunk. The first two are the history.
    const turned = outputs + 7 * page_bytes;
    /// The page for the count of rows in the last chunk.
    const last = turned + (max_chunks + 1) * 2 * wide;
    const history = last + page_bytes;
    const raw = history + page_bytes;
    /// Two sets of two results, for the cores and for the host.
    const results = raw + 2 * wide;
    const columns = results + 4 * wide;
    const end = columns + 4 * narrow;
};

const root_at = struct {
    const staging = low_first;
    const lists = staging + 80 * narrow;
    /// The outputs of the cores for all chunks.
    const collected = high_first;
};

comptime {
    std.debug.assert(core_at.end <= low_end and core_at.made + plan.Made.tiles * wide <= high_end);
    std.debug.assert(core_at.state % page_bytes == 0 and core_at.input_bytes % wide == 0);
    std.debug.assert(worker_at.weights + 11 * page_bytes <= low_end and 2 * 80 * weight_tile <= 11 * page_bytes);
    std.debug.assert(2 * cores * weight_tile <= 7 * page_bytes);
    std.debug.assert(out_slots * block_bytes <= in_slots * worker_at.input_bytes);
    std.debug.assert(worker_at.end <= high_end and root_at.lists + page_bytes <= low_end);
    std.debug.assert(root_at.collected + max_chunks * block_bytes <= high_end);
    std.debug.assert(workers + cores <= words.line_count);
    std.debug.assert(workers == 7 * 10);
}

fn line(i: usize) u32 {
    return @intCast(words.lines + 16 * i);
}

/// The words that the cores of a tile write for each other.
const Own = enum(u32) { segments, first, second, column_first, column_second, sent, sent_columns, kept };

fn own(w: Own) u32 {
    return words.own + 16 * @backingInt(w);
}

/// The lines of a worker, and those of a core.
const from_root = struct {
    const input = 0;
    const output = 1;
};
const to_core = struct {
    /// One for each part of the queries and keys.
    const keys = 0;
    const values = parts;
    const rates = parts + 1;
    const squares = parts + 2;
    const count = parts + 2;
};
/// The number that a worker tells the root when it has used all of the input.
const all_used = max_chunks;

/// The copies of the state of a layer in card memory. A round can read one and write the other, so the
/// state before its rows stays.
pub const copies = 2;

/// The pages of a layer and the shared pages, the same for all layers.
pub const Pages = struct {
    /// The first page of each segment of a tile, and the count. `state` is the first copy, and `second`
    /// is the page of the other one. The second copies follow the pages of all tiles.
    pub const Tile = struct { segments: [3]Order.Segment = @splat(.{}), state: Order.Segment = .{}, second: u32 = 0 };

    pub fn of(shape: Shape, r: Role) Tile {
        var t: Tile = .{};
        const first = firstPage(shape, r);
        switch (r) {
            .core => {
                t.segments[0] = .{ .at = core_at.lists, .first = first, .pages = core_at.list_pages };
                t.state = .{ .at = core_at.state, .first = first + core_at.list_pages, .pages = 1 };
            },
            .worker => |i| {
                const used = pagesFor(rowsOf(i) * shape.columns * weight_tile);
                const outs = pagesFor(@as(u32, @intCast(outputsOf(shape, i)[1])) * cores * weight_tile);
                t.segments[0] = .{ .at = worker_at.lists, .first = first, .pages = worker_at.list_pages };
                t.segments[1] = .{ .at = worker_at.weights, .first = first + worker_at.list_pages, .pages = used };
                t.segments[2] = .{ .at = worker_at.outputs, .first = first + worker_at.list_pages + used, .pages = outs };
                if (i < with_history) t.state = .{ .at = worker_at.turned, .first = first + worker_at.list_pages + used + outs, .pages = 1 };
            },
            .root => t.segments[0] = .{ .at = root_at.lists, .first = first, .pages = 1 },
            .spare => {},
        }
        if (r.stateIndex()) |i| t.second = firstPage(shape, .root) + 1 + i;
        return t;
    }

    fn count(shape: Shape, r: Role) u32 {
        return switch (r) {
            .core => core_at.list_pages + 1,
            .worker => |i| worker_at.list_pages + pagesFor(rowsOf(i) * shape.columns * weight_tile) +
                pagesFor(@as(u32, @intCast(outputsOf(shape, i)[1])) * cores * weight_tile) + @intFromBool(i < with_history),
            .root => 1,
            .spare => 0,
        };
    }

    fn firstPage(shape: Shape, r: Role) u32 {
        const before: struct { cores: u32, workers: u32 } = switch (r) {
            .core => |i| .{ .cores = i, .workers = 0 },
            .worker => |i| .{ .cores = cores, .workers = i },
            else => .{ .cores = cores, .workers = workers },
        };
        var sum = before.cores * count(shape, .{ .core = 0 });
        for (0..before.workers) |i| sum += count(shape, .{ .worker = @intCast(i) });
        return sum;
    }

    /// The bytes of a layer in each bank.
    pub fn layerBytes(shape: Shape) u32 {
        return bankBytes(firstPage(shape, .root) + 1 + states);
    }

    /// The bytes in each bank of the pages that all layers share, see `SharedPage.at`.
    pub const shared_bytes = bankBytes(SharedPage.count_pages);

    fn bankBytes(pages: u32) u32 {
        return (pages + 7) / 8 * page_bytes;
    }
};

fn pagesFor(bytes: usize) u32 {
    return @intCast((bytes + page_bytes - 1) / page_bytes);
}

/// The tile rows of weights that a worker has for the input.
fn rowsOf(worker: u32) u32 {
    return switch (Task.of(worker)) {
        .keys, .values => 2,
        .rates => 1,
        .none => 0,
    };
}

/// The bytes of a tile for each of its segments, and where its lists start.
pub const Image = struct {
    segments: [3][]const u8 = @splat(&.{}),
    list: u32,
    moves: u32,
};

pub const Error = plan.PlanError;

/// A list of moves whose branches go to later moves.
const Moves = struct {
    arena: Allocator,
    items: std.ArrayList(Move) = .empty,

    fn put(m: *Moves, move: Move) Error!void {
        try m.items.append(m.arena, move);
    }

    fn wait(m: *Moves, at: u32, n: usize) Error!void {
        try m.put(.{ .kind = .wait, .a = at, .value = @intCast(n) });
    }

    fn send(m: *Moves, from: u32, to: u32, tile: Role, bytes: u32) Error!void {
        try m.put(.{ .kind = .send, .a = from, .b = to, .c = tile.coord().word() << 16 | Move.size(bytes) });
    }

    fn settle(m: *Moves) Error!void {
        try m.put(.{ .kind = .settle });
    }

    fn tell(m: *Moves, tile: Role, at: usize, n: usize) Error!void {
        try m.put(.{ .kind = .tell, .value = @intCast(n), .b = line(at), .c = tile.coord().word() << 16 });
    }

    fn branch(m: *Moves, count: usize) Error!usize {
        try m.put(.{ .kind = .branch, .count = @intCast(count) });
        return m.items.items.len - 1;
    }

    fn aim(m: *Moves, from: usize) void {
        m.items.items[from].a = @intCast(m.items.items.len * @sizeOf(Move));
    }

    /// Puts the list in the data of `b` and gives its address.
    fn finish(m: *Moves, b: *Builder) Error!u32 {
        try m.put(.{ .kind = .end });
        const at = try b.add(&.{});
        for (m.items.items) |*move| if (move.kind == .branch) {
            move.a += at;
        };
        const put_at = try b.add(std.mem.sliceAsBytes(m.items.items));
        std.debug.assert(put_at == at);
        return put_at;
    }
};

fn done(b: *Builder, m: *Moves, pages: u32) Error!Image {
    const moves = try m.finish(b);
    const list = try b.finish();
    if (b.data.items.len > pages * page_bytes) return error.TooLarge;
    return .{ .segments = .{ b.data.items, &.{}, &.{} }, .list = list, .moves = moves };
}

/// The pages of the tile `r` of the share `share`. All memory is from `arena`.
pub fn image(arena: Allocator, shape: Shape, w: Weights, share: u32, r: Role) Error!Image {
    std.debug.assert(shape.valid() and w.valid(shape) and share < shares);
    return switch (r) {
        .core => |i| coreImage(arena, w, share, i),
        .worker => |i| workerImage(arena, shape, w, share, i),
        .root => rootImage(arena, shape),
        .spare => .{ .list = low_first, .moves = low_first },
    };
}

fn coreImage(arena: Allocator, w: Weights, share: u32, core: u32) Error!Image {
    const head = core / parts;
    const part = core % parts;
    const global = share * value_heads + head;
    const limit = core_at.lists + core_at.list_pages * page_bytes;
    var b: Builder = try .init(arena, .{ .column = head, .bias = w.dt_bias[global], .rate = @exp(w.a_log[global]) }, core_at.lists, limit, core_at.scratch);
    var m: Moves = .{ .arena = arena };
    var ends: [max_chunks]usize = undefined;
    var move_ends: [max_chunks]usize = undefined;
    const made: plan.Made = .{ .base = core_at.made };
    for (0..max_chunks) |n| {
        const chunk: plan.Chunk = .at(coreInput(n), 32);
        const squares: u32 = @intCast(core_at.squares + n % 2 * parts * wide);
        const mine = squares + part * wide;
        const result: u32 = @intCast(core_at.result + n % 2 * narrow);
        for (0..to_core.count) |i| try b.wait(line(i), @intCast(n + 1));
        try b.stageOne(chunk, made);
        try b.stageTwoWith(chunk, made, core_at.state, mine);
        try b.signal(own(.first), @intCast(n + 1));
        for (0..parts) |k| if (k != part) try b.wait(line(to_core.squares + k), @intCast(n + 1));
        try b.normGate(chunk, squares, coreInput(n) + plan.Chunk.bytes, result);
        try b.signal(own(.second), @intCast(n + 1));
        try b.mark(@intCast(n));
        ends[n] = try b.branch(n + 1);

        try m.wait(own(.first), n + 1);
        for (0..parts) |k| if (k != part) try m.send(mine, mine, .{ .core = @intCast(head * parts + k) }, wide);
        try m.settle();
        for (0..parts) |k| if (k != part) try m.tell(.{ .core = @intCast(head * parts + k) }, to_core.squares + part, n + 1);
        try m.settle();
        try m.wait(own(.second), n + 1);
        try m.send(result, @intCast(root_at.collected + n * block_bytes + core * narrow), .root, narrow);
        try m.settle();
        try m.tell(.root, workers + core, n + 1);
        try m.settle();
        move_ends[n] = try m.branch(n + 1);
    }
    for (ends) |e| b.aim(e);
    try b.signal(own(.kept), 1);
    for (move_ends) |e| m.aim(e);
    try m.wait(own(.kept), 1);
    try m.put(.{ .kind = .keep, .a = core_at.state });
    try m.put(.{ .kind = .settle_out });
    return done(&b, &m, core_at.list_pages);
}

fn coreInput(n: usize) u32 {
    return @intCast(core_at.inputs + n * core_at.input_bytes);
}

/// Where a core has a part of the chunk `n`, for programs that look at a tile after a round.
pub const View = struct { at: u32, tiles: u32, narrow: bool };

pub fn coreView(part: @import("mixer_data.zig").Trace.Part, n: usize) View {
    const c: plan.Chunk = .at(coreInput(n), 32);
    return switch (part) {
        .queries => .{ .at = c.q, .tiles = parts, .narrow = true },
        .keys => .{ .at = c.k, .tiles = parts, .narrow = true },
        .values => .{ .at = c.v, .tiles = 1, .narrow = false },
        .rates => .{ .at = c.ab, .tiles = 1, .narrow = false },
        .read => .{ .at = c.out, .tiles = 1, .narrow = false },
        .gated => .{ .at = @intCast(core_at.result + n % 2 * narrow), .tiles = 1, .narrow = true },
    };
}

/// One tile of BFP8 weights: outputs as rows and inputs as columns.
fn weightTile(out: *[weight_tile]u8, matrix: []const u8, inputs: usize, output: usize, input: usize) void {
    for (0..32) |o| weightRow(out, matrix, inputs, output + o, input, o);
}

fn weightRow(out: *[weight_tile]u8, matrix: []const u8, inputs: usize, output: usize, input: usize, r: usize) void {
    for (0..2) |half| {
        var v: [16]f32 = undefined;
        for (&v, 0..) |*x, i| x.* = value(matrix, output * inputs + input + 16 * half + i);
        const at = hyper_data.place(r, 16 * half);
        hyper_data.packGroup(&v, &out[at / 16], out[64 + at ..][0..16]);
    }
}

/// A tile with ones where `rule` is true.
fn pattern(rule: anytype, args: anytype) [wide]u8 {
    var t: [wide]u8 = undefined;
    for (0..32) |r| for (0..32) |c| {
        const v: f32 = if (@call(.auto, rule, .{ r, c } ++ args)) 1 else 0;
        std.mem.writeInt(u32, t[4 * hyper_data.place(r, c) ..][0..4], @bitCast(v), .little);
    };
    return t;
}

fn isUnit(r: usize, c: usize) bool {
    return r == c;
}

/// Row `r` takes the row `r - by` of the same chunk, or of the chunk before with `earlier`.
fn isShift(r: usize, c: usize, by: usize, earlier: bool) bool {
    return c + by == (if (earlier) r + 32 else r);
}

/// The rows 29 to 31 of the result are the last three rows of a text whose last chunk has `count` rows.
fn isLast(r: usize, c: usize, count: usize, earlier: bool) bool {
    return if (earlier) c == r + count else c + 32 == r + count;
}

const Convolution = struct {
    unit: u32,
    /// For the shifts by one, two and three rows: the chunk itself and the chunk before.
    shifts: [3][2]u32,
    sum: Builder.Address,
    silu: Builder.Address,

    /// The tiles of Dst: the row itself in 0 and its shifts behind it, the taps as the BF16 tiles 8 to
    /// 11, and the sum in 6.
    const taps = 8;
    const sum_tile = 6;

    fn init(b: *Builder) Error!Convolution {
        var c: Convolution = undefined;
        c.unit = try b.add(&pattern(isUnit, .{}));
        for (&c.shifts, 1..) |*pair, by| for (pair, 0..) |*at, earlier| {
            at.* = try b.add(&pattern(isShift, .{ by, earlier == 1 }));
        };
        var s: plan.Sequence = .{};
        for (0..4) |shift| {
            s.load(1, plan.row(@intCast(shift)));
            s.loadNarrow(2, plan.row(@intCast(taps + 3 - shift)));
            if (shift == 0) s.mad(1, 2, 9, 0) else s.mad(1, 2, 0, 0);
        }
        s.store(0, plan.row(sum_tile));
        c.sum = try b.keep(s, .all);
        s = .{};
        s.all(&vector.sigmoidSetup());
        s.setup();
        s.all(vector.activate().slice());
        s.put(@as(encode.Sfpmad, @bitCast(vector.silu_word)));
        s.all(&vector.end_words);
        c.silu = try b.keep(s, .all);
        return c;
    }
};

fn workerImage(arena: Allocator, shape: Shape, w: Weights, share: u32, worker: u32) Error!Image {
    const task: Task = .of(worker);
    const width = shape.width();
    const limit = worker_at.lists + worker_at.list_pages * page_bytes;
    var b: Builder = try .empty(arena, worker_at.lists, limit);
    var m: Moves = .{ .arena = arena };
    const rows = rowsOf(worker);
    const weights = try arena.alloc([weight_tile]u8, rows * shape.columns);
    // The first channel of each row of the convolution, for the taps.
    var channels: [2]usize = undefined;
    var convolved: usize = 0;
    switch (task) {
        .keys => |k| {
            const first = (share * key_heads + k.head) * head_width + 32 * k.part;
            channels = .{ first, keys_width + first };
            convolved = 2;
            for (channels, 0..) |c, r| for (0..shape.columns) |i| weightTile(&weights[r * shape.columns + i], w.in_qkv, width, c, 32 * i);
        },
        .values => |core| {
            const first = (share * value_heads + core / parts) * head_width + 32 * (core % parts);
            channels[0] = 2 * keys_width + first;
            convolved = 1;
            for (0..shape.columns) |i| {
                weightTile(&weights[i], w.in_qkv, width, channels[0], 32 * i);
                weightTile(&weights[shape.columns + i], w.in_z, width, first, 32 * i);
            }
        },
        .rates => for (0..shape.columns) |i| {
            @memset(&weights[i], 0);
            for (0..value_heads) |h| {
                weightRow(&weights[i], w.in_a, width, share * value_heads + h, 32 * i, h);
                weightRow(&weights[i], w.in_b, width, share * value_heads + h, 32 * i, plan.Head.b_column + h);
            }
        },
        .none => {},
    }

    const conv: ?Convolution = if (convolved != 0) try .init(&b) else null;
    var taps: [2]u32 = undefined;
    for (channels[0..convolved], taps[0..convolved]) |first, *at| {
        var t: [4 * narrow]u8 = undefined;
        for (0..4) |k| for (0..32) |r| for (0..32) |c| {
            t[k * narrow + 2 * hyper_data.place(r, c) ..][0..2].* = w.conv[2 * (4 * (first + c) + k) ..][0..2].*;
        };
        at.* = try b.add(&t);
    }
    var gate: Builder.Address = undefined;
    var gate_weights: u32 = undefined;
    if (task == .values) {
        var t: [narrow]u8 = undefined;
        for (0..32) |r| for (0..32) |c| {
            std.mem.writeInt(u16, t[2 * hyper_data.place(r, c) ..][0..2], hyper_data.toBf16(w.norm[32 * (task.values % parts) + c]), .little);
        };
        gate_weights = try b.add(&t);
        var s: plan.Sequence = .{};
        s.all(&vector.sigmoidSetup());
        s.setup();
        s.all(vector.activate().slice());
        s.loadNarrow(2, plan.row(8));
        s.mad(3, 2, 9, 3);
        s.all(&vector.end_words);
        gate = try b.keep(s, .all);
    }
    var idle: Builder.Address = undefined;
    if (task == .rates) {
        var s: plan.Sequence = .{};
        s.load(0, 0);
        s.loadNarrow(1, plan.row(8));
        s.mad(1, 10, 0, 0);
        s.store(0, 0);
        idle = try b.keep(s, .all);
    }

    var of_task: Worker = .{ .b = &b, .m = &m, .shape = shape, .worker = worker, .task = task, .rows = rows, .convolved = convolved, .conv = conv, .taps = taps, .gate = gate, .gate_weights = gate_weights, .idle = idle };
    try of_task.lists();
    var made = try done(&b, &m, worker_at.list_pages);
    made.segments[1] = std.mem.sliceAsBytes(weights);
    const outs = outputsOf(shape, worker);
    const out_weights = try arena.alloc([weight_tile]u8, outs[1] * cores);
    for (outs[0][0..outs[1]], 0..) |column, j| for (0..cores) |core| {
        const first = (share * value_heads + core / parts) * head_width + 32 * (core % parts);
        weightTile(&out_weights[j * cores + core], w.out, values_width, 32 * column, first);
    };
    made.segments[2] = std.mem.sliceAsBytes(out_weights);
    return made;
}

fn turnedAt(slot: usize, r: usize) u32 {
    return @intCast(worker_at.turned + (2 * slot + r) * wide);
}

/// The lists of a worker.
const Worker = struct {
    b: *Builder,
    m: *Moves,
    shape: Shape,
    worker: u32,
    task: Task,
    rows: u32,
    convolved: usize,
    conv: ?Convolution,
    taps: [2]u32,
    gate: Builder.Address,
    gate_weights: u32,
    idle: Builder.Address,

    fn lists(s: *Worker) Error!void {
        const b = s.b;
        const m = s.m;
        var ends: [max_chunks]usize = undefined;
        var move_ends: [max_chunks]usize = undefined;
        if (s.rows != 0) {
            try b.wait(own(.segments), 1);
            for (0..max_chunks) |n| {
                try b.wait(line(from_root.input), @intCast(n + 1));
                if (n >= 2) try b.wait(own(.sent), @intCast(n - 1));
                if (s.task == .rates) {
                    // The last chunk has its own steps.
                    ends[n] = try b.branch(n + 1);
                    try s.rates(n, false);
                } else {
                    for (0..s.rows) |r| if (r < s.convolved) try s.convolve(n, r) else try s.gates(n);
                }
                try b.signal(own(.first), @intCast(n + 1));
                try b.mark(@intCast(n));
                if (s.task != .rates) ends[n] = try b.branch(n + 1);

                try m.wait(own(.first), n + 1);
                try s.sendResults(n);
                try m.put(.{ .kind = .note, .a = own(.sent), .value = @intCast(n + 1) });
                move_ends[n] = try m.branch(n + 1);
                try m.tell(.root, s.worker, n + 1);
                try m.settle();
            }
            var joins: [max_chunks]usize = undefined;
            for (ends, 0..) |e, n| {
                b.aim(e);
                b.forget();
                if (s.task == .rates) {
                    try s.rates(n, true);
                    try b.signal(own(.first), @intCast(n + 1));
                    try b.mark(@intCast(n));
                } else try s.keepHistory(n);
                joins[n] = try b.branch(n + 1);
            }
            for (joins) |j| b.aim(j);
            for (move_ends) |e| m.aim(e);
        }
        b.forget();
        try m.tell(.root, s.worker, all_used);
        try m.settle();
        if (s.convolved != 0) {
            try m.wait(own(.kept), 1);
            try m.put(.{ .kind = .keep, .a = worker_at.history });
        }
        try s.outputs();
        try m.put(.{ .kind = .settle_out });
    }

    fn input(n: usize) u32 {
        return @intCast(worker_at.inputs + n % in_slots * worker_at.input_bytes);
    }

    fn result(n: usize, r: usize) u32 {
        return @intCast(worker_at.results + (n % 2 * 2 + r) * wide);
    }

    /// The product of the input with the row `r` of the weights goes to the first tile of Dst.
    fn project(s: *Worker, n: usize, r: usize) Error!void {
        const from: u32 = @intCast(worker_at.weights + r * s.shape.columns * weight_tile);
        try s.b.mul(0, input(n), from, @intCast(s.shape.columns), .{ .a = 1, .b = 1 });
    }

    /// The projection, then the convolution with the rows of the chunk before, and silu.
    fn convolve(s: *Worker, n: usize, r: usize) Error!void {
        const b = s.b;
        const conv = s.conv.?;
        const raw: u32 = @intCast(worker_at.raw + r * wide);
        const now = turnedAt(n + 1, r);
        try b.beginWith(&.{}, true);
        try s.project(n, r);
        try b.end(&.{.{ .tile = 0, .at = raw }}, false);
        try b.begin(&.{});
        try b.mul(7, conv.unit, raw, 1, .{});
        try b.end(&.{.{ .tile = 7, .at = now }}, false);
        try b.begin(&.{.{ .tile = Convolution.taps, .at = s.taps[r], .count = 4, .narrow = true }});
        for (conv.shifts, 1..) |pair, t| {
            try b.mul(@intCast(t), pair[0], now, 1, .{});
            try b.mul(@intCast(t), pair[1], turnedAt(n, r), 1, .{});
        }
        try b.vec(conv.sum, 0);
        try b.vec(conv.silu, Convolution.sum_tile);
        // The cores multiply the values, so these go there in FP32.
        try b.end(&.{.{ .tile = Convolution.sum_tile, .at = result(n, r), .narrow = s.task == .keys }}, true);
    }

    /// The gates of the output: sigmoid, times the weights of the norm.
    fn gates(s: *Worker, n: usize) Error!void {
        try s.b.beginWith(&.{.{ .tile = 8, .at = s.gate_weights, .narrow = true }}, true);
        try s.project(n, 1);
        try s.b.vec(s.gate, 0);
        try s.b.end(&.{.{ .tile = 0, .at = result(n, 1), .narrow = true }}, true);
    }

    /// a and b. In the last chunk the rows without tokens get a large negative number added, so they
    /// change nothing in the cores.
    fn rates(s: *Worker, n: usize, last: bool) Error!void {
        const loads = [_]Builder.Load{.{ .tile = 8, .at = worker_at.last + SharedPage.idle, .narrow = true }};
        try s.b.beginWith(loads[0..@intFromBool(last)], true);
        try s.project(n, 0);
        if (last) try s.b.vec(s.idle, 0);
        try s.b.end(&.{.{ .tile = 0, .at = result(n, 0) }}, true);
    }

    fn keepHistory(s: *Worker, n: usize) Error!void {
        const b = s.b;
        for (0..s.convolved) |r| {
            const raw: u32 = @intCast(worker_at.raw + r * wide);
            try b.begin(&.{});
            try b.mul(0, worker_at.last + SharedPage.now, turnedAt(n + 1, r), 1, .{});
            try b.mul(0, worker_at.last + SharedPage.before, turnedAt(n, r), 1, .{});
            try b.end(&.{.{ .tile = 0, .at = raw }}, true);
            try b.begin(&.{});
            try b.mul(0, s.conv.?.unit, raw, 1, .{});
            try b.end(&.{.{ .tile = 0, .at = @intCast(worker_at.history + r * wide) }}, true);
        }
        try b.signal(own(.kept), 1);
    }

    fn sendResults(s: *Worker, n: usize) Error!void {
        const m = s.m;
        const chunk: plan.Chunk = .at(coreInput(n), 32);
        const first = result(n, 0);
        const second = result(n, 1);
        switch (s.task) {
            .keys => |k| {
                const each = value_heads / key_heads * parts;
                const at = k.part * narrow;
                for (k.head * each..(k.head + 1) * each) |i| {
                    const core: Role = .{ .core = @intCast(i) };
                    try m.send(first, chunk.q + at, core, narrow);
                    try m.send(second, chunk.k + at, core, narrow);
                }
                try m.settle();
                for (k.head * each..(k.head + 1) * each) |i| try m.tell(.{ .core = @intCast(i) }, to_core.keys + k.part, n + 1);
            },
            .values => |i| {
                try m.send(first, chunk.v, .{ .core = i }, wide);
                try m.send(second, coreInput(n) + plan.Chunk.bytes, .{ .core = i }, narrow);
                try m.settle();
                try m.tell(.{ .core = i }, to_core.values, n + 1);
            },
            .rates => {
                for (0..cores) |i| try m.send(first, chunk.ab, .{ .core = @intCast(i) }, wide);
                try m.settle();
                for (0..cores) |i| try m.tell(.{ .core = @intCast(i) }, to_core.rates, n + 1);
            },
            .none => {},
        }
        try m.settle();
    }

    /// The columns of the output, 32 rows at a time.
    fn outputs(s: *Worker) Error!void {
        const b = s.b;
        const m = s.m;
        const list = outputsOf(s.shape, s.worker);
        const columns = list[0][0..list[1]];
        var round: plan.Sequence = .{};
        round.all(vector.roundGroup().slice());
        const rounded = try b.keep(round, .groups);
        var ends: [max_chunks]usize = undefined;
        var move_ends: [max_chunks]usize = undefined;
        if (columns.len != 0) try b.wait(own(.segments), 2);
        for (0..max_chunks) |n| {
            const from: u32 = @intCast(worker_at.inputs + n % out_slots * block_bytes);
            try b.wait(line(from_root.output), @intCast(n + 1));
            if (n >= 2) try b.wait(own(.sent_columns), @intCast(n - 1));
            for (columns, 0..) |_, j| {
                try b.beginWith(&.{}, true);
                try b.mul(0, from, @intCast(worker_at.outputs + j * cores * weight_tile), cores, .{ .a = 1, .b = 1 });
                try b.vec(rounded, 0);
                try b.end(&.{.{ .tile = 0, .at = column(n, j), .narrow = true }}, true);
            }
            try b.signal(own(.column_first), @intCast(n + 1));
            try b.mark(@intCast(max_chunks + n));
            ends[n] = try b.branch(n + 1);

            try m.wait(own(.column_first), n + 1);
            for (columns, 0..) |c, j| try m.put(.{ .kind = .out, .a = column(n, j), .b = @intCast((n * s.shape.columns + c) * narrow), .c = Move.size(narrow) });
            try m.put(.{ .kind = .settle_out });
            try m.put(.{ .kind = .note, .a = own(.sent_columns), .value = @intCast(n + 1) });
            try m.tell(.root, s.worker, all_used + n + 1);
            try m.settle();
            move_ends[n] = try m.branch(n + 1);
        }
        for (ends) |e| b.aim(e);
        for (move_ends) |e| m.aim(e);
    }

    fn column(n: usize, j: usize) u32 {
        return @intCast(worker_at.columns + (n % 2 * 2 + j) * narrow);
    }
};

fn rootImage(arena: Allocator, shape: Shape) Error!Image {
    var b: Builder = try .empty(arena, root_at.lists, root_at.lists + page_bytes);
    var m: Moves = .{ .arena = arena };
    var ends: [max_chunks]usize = undefined;
    for (0..max_chunks) |n| {
        // The slot is free when all workers have used the chunk that was there.
        if (n >= in_slots) try m.put(.{ .kind = .wait_all, .count = workers, .value = @intCast(n + 1 - in_slots), .a = line(0) });
        const bytes = Move.size(shape.columns * narrow);
        try m.put(.{ .kind = .fetch, .value = @intCast(n), .a = root_at.staging, .c = bytes });
        try m.put(.{ .kind = .cast, .a = root_at.staging, .b = Worker.input(n), .c = workers << 16 | bytes });
        try m.put(.{ .kind = .cast_word, .value = @intCast(n + 1), .b = line(from_root.input), .c = workers << 16 });
        ends[n] = try m.branch(n + 1);
    }
    for (ends) |e| m.aim(e);
    // The outputs take the memory of the inputs.
    try m.put(.{ .kind = .wait_all, .count = workers, .value = all_used, .a = line(0) });
    for (0..max_chunks) |n| {
        if (n >= out_slots) try m.put(.{ .kind = .wait_all, .count = workers, .value = @intCast(all_used + n + 1 - out_slots), .a = line(0) });
        try m.put(.{ .kind = .wait_all, .count = cores, .value = @intCast(n + 1), .a = line(workers) });
        try m.put(.{ .kind = .cast, .a = @intCast(root_at.collected + n * block_bytes), .b = @intCast(worker_at.inputs + n % out_slots * block_bytes), .c = workers << 16 | Move.size(block_bytes) });
        try m.put(.{ .kind = .cast_word, .value = @intCast(n + 1), .b = line(from_root.output), .c = workers << 16 });
        ends[n] = try m.branch(n + 1);
    }
    for (ends) |e| m.aim(e);
    return done(&b, &m, 1);
}

/// A page that depends only on the count of rows in the last chunk. Without rows the state and the
/// history stay as they are.
pub const SharedPage = struct {
    /// The rows of the history that come from the last chunk, and those from the chunk before.
    const now = 0;
    const before = wide;
    /// BF16: zero in the rows with tokens, and a number far below zero in the others.
    const idle = 2 * wide;

    /// The shared page for `count` rows, 0 to 32.
    pub fn at(count: u32) u32 {
        return if (count == 0) spare_page + 1 else count - 1;
    }

    pub fn make(count: usize, out: *[page_bytes]u8) void {
        @memset(out, 0);
        out[now..][0..wide].* = pattern(isLast, .{ count, false });
        out[before..][0..wide].* = pattern(isLast, .{ count, true });
        for (count..32) |r| for (0..32) |c| {
            std.mem.writeInt(u16, out[idle + 2 * hyper_data.place(r, c) ..][0..2], hyper_data.toBf16(-1000), .little);
        };
    }

    /// The page of zeros with the empty lists of the spare tile.
    pub const spare_page = 32;
    pub const count_pages = 34;
};

/// Where the data of a card is in host memory, as its tiles see it.
pub const HostPlaces = struct {
    /// The input of each chunk: one BF16 tile for each column.
    inputs: [max_chunks]u64,
    /// The part of the output, `Shape.partBytes` long.
    output: u64,
    /// A page for each tile with a state.
    states: u64,
};

pub const Round = struct {
    /// Without rows the round only moves the state. The input has one chunk then too, with any finite
    /// values.
    rows: u32,
    /// The state comes from host memory, or from card memory where the round before left it.
    from_host: bool = false,
    to_host: bool = false,
    /// The copy of the state in card memory that the round reads, and the one that it writes.
    from: u1 = 0,
    to: u1 = 0,
    /// The offsets of the layer and of the shared pages in each bank.
    layer: u32,
    shared: u32,
};

/// The order of the tile `r` with its `pages`. `list` and `moves` are those of its image.
pub fn order(pages: Pages.Tile, r: Role, list: u32, moves: u32, round: Round, host: HostPlaces) Order {
    std.debug.assert(round.rows <= max_rows);
    const last = SharedPage.at(if (round.rows == 0) 0 else (round.rows - 1) % 32 + 1);
    var o: Order = .{
        .work = grid.Work.delta,
        .base = round.layer,
        .chunks = @max(1, (round.rows + 31) / 32),
        .flags = @as(u32, if (round.from_host) Order.from_host else 0) | @as(u32, if (round.to_host) Order.to_host else 0),
        .segments = pages.segments,
        .last_base = round.shared,
        .state = pages.state,
        .list = list,
        .moves = moves,
        .out = halves(host.output),
    };
    switch (r) {
        .worker => o.last = .{ .at = worker_at.last, .first = last, .pages = 1 },
        .spare => o.last = .{ .at = low_first, .first = SharedPage.spare_page, .pages = 1 },
        .root => for (&o.in, host.inputs) |*to, from| {
            to.* = halves(from);
        },
        .core => {},
    }
    if (r.stateIndex()) |i| {
        o.kept = halves(host.states + i * page_bytes);
        const at = [copies]u32{ pages.state.first, pages.second };
        o.state.first = at[round.from];
        o.keep = at[round.to];
    }
    return o;
}

fn halves(address: u64) [2]u32 {
    return .{ @truncate(address), @truncate(address >> 32) };
}
