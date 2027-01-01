//! The lists for the core of the gated delta net on one tile, for the programs of delta.zig. A tile
//! has one value head and 32 of its value columns. It takes the text in chunks of 32 rows.
//!
//! Row i of a chunk decays the state S with exp(g[i]), moves the value that the key k[i] reads
//! towards v[i], and reads the result with the query q[i]. With W[i][j] = exp(g[j + 1] + .. + g[i])
//! and D the rows that the state gets, a chunk is:
//!
//!     D  = (I + b W K K^T below the diagonal)^-1 (b V - b W0 K S)
//!     O  = W0 Q S + (W Q K^T up to the diagonal) D
//!     S' = exp(all g) S + K^T Wn D
//!
//! b, W0 and Wn scale rows. Stage one makes all that needs no state and no values, so it is the same
//! for all value columns of a head. Stage two takes the chunks in order.

const std = @import("std");
const delta = @import("delta.zig");
const encode = @import("encode.zig");
const vector = @import("vector.zig");
const hyper_data = @import("hyper_data.zig");

const Op = delta.Op;
const Kind = delta.Kind;
const Allocator = std.mem.Allocator;

pub const rows = 32;
pub const wide = delta.wide_tile;
pub const narrow = delta.narrow_tile;
/// A BFP8 tile: 64 exponents, then the values.
pub const weight_tile = 1088;
/// Tiles of the key columns of a head.
pub const parts = 4;
const levels = 5;
const zero = 9;
const one = 10;

/// What a head has of its own.
pub const Head = struct {
    /// Its column in the tile of a and b. The column of b is `b_column` more.
    column: u32,
    /// `dt_bias`, and e^`A_log`.
    bias: f32,
    rate: f32,

    pub const b_column = 16;
};

/// The inputs and the output of a chunk in L1.
pub const Chunk = struct {
    /// Four BF16 tiles each, after the convolution and silu.
    q: u32,
    k: u32,
    /// An FP32 tile with the values of this tile's columns.
    v: u32,
    /// An FP32 tile: a of each head in its column, then b.
    ab: u32,
    /// The rows that hold tokens. The others change nothing.
    count: u32 = rows,
    out: u32,

    pub const input_bytes = 2 * parts * narrow + 2 * wide;
    /// The inputs and the output.
    pub const bytes = input_bytes + wide;

    /// A chunk whose tiles follow each other from `base` on.
    pub fn at(base: u32, count: u32) Chunk {
        const v = base + 2 * parts * narrow;
        return .{ .q = base, .k = base + parts * narrow, .v = v, .ab = v + wide, .out = v + 2 * wide, .count = count };
    }
};

/// The results of stage one for a chunk, FP32 tiles that follow each other.
pub const Made = struct {
    base: u32,

    pub const tiles = 17;
    const Item = enum(u32) { keys = 0, queries = 4, turned = 8, mix = 12, inverse = 13, last = 14, beta = 15, decay = 16 };

    fn at(m: Made, item: Item) u32 {
        return m.base + @backingInt(item) * wide;
    }
};

/// A sequence of the vector unit: words that run once, words for each place, and the places.
pub const Sequence = struct {
    items: [128]u32 = undefined,
    len: usize = 0,
    once: usize = 0,

    pub fn put(s: *Sequence, i: anytype) void {
        s.items[s.len] = @bitCast(i);
        s.len += 1;
    }

    pub fn all(s: *Sequence, words: []const u32) void {
        for (words) |w| s.put(w);
    }

    /// The words so far run once.
    pub fn setup(s: *Sequence) void {
        s.once = s.len;
    }

    pub fn load(s: *Sequence, vd: u4, at: u32) void {
        s.put(encode.Sfpload{ .vd = vd, .mod0 = 3, .addr_mod = 7, .imm10 = @intCast(at) });
    }

    pub fn loadNarrow(s: *Sequence, vd: u4, at: u32) void {
        s.put(encode.Sfpload{ .vd = vd, .mod0 = 2, .addr_mod = 7, .imm10 = @intCast(at) });
    }

    pub fn store(s: *Sequence, vd: u4, at: u32) void {
        s.put(encode.Sfpstore{ .vd = vd, .mod0 = 3, .addr_mod = 7, .imm10 = @intCast(at) });
    }

    /// `vd = va * vb + vc`.
    pub fn mad(s: *Sequence, va: u4, vb: u4, vc: u4, vd: u4) void {
        s.put(encode.Sfpmad{ .va = va, .vb = vb, .vc = vc, .vd = vd });
    }

    /// `vd = -va * vb`.
    fn negative(s: *Sequence, va: u4, vb: u4, vd: u4) void {
        s.put(encode.Sfpmad{ .va = va, .vb = vb, .vc = zero, .vd = vd, .mod1 = 1 });
    }

    pub fn mov(s: *Sequence, vc: u4, vd: u4) void {
        s.put(encode.Sfpmov{ .vc = vc, .vd = vd });
    }

    pub fn set(s: *Sequence, vd: u4, v: f32) void {
        const bits: u32 = @bitCast(v);
        if (bits & 0xffff == 0) return s.put(encode.Sfploadi{ .vd = vd, .mod0 = 0, .imm16 = @intCast(bits >> 16) });
        s.setBoth(vd, v);
    }

    /// `set` with the same count of words for all values, so that the lists of all heads have the same
    /// places.
    fn setBoth(s: *Sequence, vd: u4, v: f32) void {
        const bits: u32 = @bitCast(v);
        s.put(encode.Sfploadi{ .vd = vd, .mod0 = 8, .imm16 = @intCast(bits >> 16) });
        s.put(encode.Sfploadi{ .vd = vd, .mod0 = 10, .imm16 = @truncate(bits) });
    }

    /// The smaller value goes to `low`, the larger one to `high`. The unit does not see that this
    /// word reads the result of the word before.
    fn order(s: *Sequence, low: u4, high: u4) void {
        s.put(encode.Sfpnop{});
        s.put(encode.Sfpswap{ .vc = high, .vd = low, .mod1 = 1 });
        s.put(encode.Sfpnop{});
    }

    /// Register 0 becomes the sum of its eight columns, in all of them. Register 1 is lost.
    fn foldEight(s: *Sequence) void {
        s.mov(0, 1);
        for (0..7) |_| {
            s.put(encode.Sfpshft2{ .vc = 1, .vd = 1, .mod1 = 3 });
            s.put(encode.Sfpnop{});
            s.mad(1, one, 0, 0);
        }
    }

    /// The register becomes the nearest BF16 value, so the packer cuts only zero bits.
    pub fn round(s: *Sequence, v: u4) void {
        s.put(encode.Sfpstochrnd{ .vd = v, .vc = v, .mod1 = 1 });
    }

    /// Register 1 becomes e^x for x in register 0, which is not above zero and is lost. The caller
    /// sets the registers 4 to 7 with `powerSetup`.
    fn power(s: *Sequence) void {
        s.set(1, -32);
        s.put(encode.Sfpswap{ .vc = 0, .vd = 1, .mod1 = 1 });
        s.put(encode.Sfpnop{});
        s.mad(0, 4, zero, 0);
        s.mad(0, 5, 6, 1);
        s.mad(1, 0, 7, 1);
        s.mad(1, 0, one, 1);
        s.mad(1, 0, one, 1);
        for (0..6) |_| s.mad(1, 1, zero, 1);
    }

    fn powerSetup(s: *Sequence) void {
        const words = vector.sigmoidSetup();
        s.set(4, 1.0 / 64.0);
        s.all(words[1..]);
    }
};

/// The rows of the places that a sequence runs at, from the first row of its tile.
pub const Places = enum {
    /// All 32 places of a tile.
    all,
    /// The first place of each group of four rows. The words reach the other places.
    groups,
    /// The four places of the first group.
    first,
    /// The groups of four tiles and of two tiles.
    groups4,
    groups2,

    const longest = 32;

    fn list(p: Places, out: *[longest]u32) []const u32 {
        var n: usize = 0;
        const tiles: u32 = switch (p) {
            .groups4 => 4,
            .groups2 => 2,
            else => 1,
        };
        const inner: u32 = if (p == .all or p == .first) vector.places else 1;
        for (0..tiles) |t| for (0..if (p == .first) 1 else vector.groups) |g| for (0..inner) |k| {
            out[n] = @as(u32, @intCast(t)) * 64 + vector.groupRow(@intCast(g)) + vector.placeRow(@intCast(k));
            n += 1;
        };
        return out[0..n];
    }
};

pub fn row(tile: u32) u32 {
    return 64 * tile;
}

pub fn spot(tile: u32, p: usize) u32 {
    return row(tile) + vector.placeRow(@intCast(p));
}

pub const PlanError = Allocator.Error || error{TooLarge};

/// Builds a list with its words and constants. The bytes of `data` go to L1 at `base`.
pub const Builder = struct {
    gpa: Allocator,
    base: u32,
    limit: u32,
    data: std.ArrayList(u8) = .empty,
    ops: std.ArrayList(Op) = .empty,
    head: Head,
    /// Tiles that one chunk of stage one or stage two needs for itself.
    scratch: u32,
    constants: Constants = undefined,
    places: [std.enums.values(Places).len]u32 = undefined,
    /// The masks for each count of rows that a chunk had so far.
    masks: [rows]?u32 = @splat(null),
    /// What the passes so far have set: products with weights, and packs in BF16. Null is not known.
    weights: ?bool = false,
    narrow: ?bool = null,

    pub const scratch_tiles = 24;

    const Constants = struct {
        unit: u32,
        lower: u32,
        upper: u32,
        ones: u32,
        select_a: u32,
        select_b: u32,
        /// BF16: the parts of the lower triangle of the levels 1 to 4 and 0, then the unit matrix.
        levels: u32,
        norm: [2][6]Address,
        powers: Address,
        softplus: Address,
        beta: [2]Address,
        cut: Address,
        mix: Address,
        links: Address,
        keys: [2]Address,
        queries: [2]Address,
        split: Address,
        last: Address,
        values: Address,
        decay: Address,
        clear: Address,
        squares: Address,
        norm_sum: Address,
        norm_root: Address,
        norm_gate: Address,
    };

    pub const Address = struct { at: u32, once: u8, each: u8, places: Places, direct: bool };

    pub fn init(gpa: Allocator, head: Head, base: u32, limit: u32, scratch: u32) PlanError!Builder {
        std.debug.assert(scratch % 64 == 0 and head.column < Head.b_column);
        var b: Builder = try .empty(gpa, base, limit);
        errdefer b.deinit();
        b.head = head;
        b.scratch = scratch;
        try b.makeTiles();
        try b.makeSequences();
        return b;
    }

    /// A builder without the constants of the core, for other lists.
    pub fn empty(gpa: Allocator, base: u32, limit: u32) PlanError!Builder {
        std.debug.assert(base % 64 == 0);
        var b: Builder = .{ .gpa = gpa, .base = base, .limit = limit, .head = undefined, .scratch = 0 };
        errdefer b.deinit();
        for (std.enums.values(Places), &b.places) |p, *at| {
            var room: [Places.longest]u32 = undefined;
            at.* = try b.add(std.mem.sliceAsBytes(p.list(&room)));
        }
        return b;
    }

    pub fn deinit(b: *Builder) void {
        b.data.deinit(b.gpa);
        b.ops.deinit(b.gpa);
    }

    pub fn add(b: *Builder, bytes: []const u8) PlanError!u32 {
        while (b.data.items.len % 64 != 0) try b.data.append(b.gpa, 0);
        const at = b.base + @as(u32, @intCast(b.data.items.len));
        if (at + bytes.len > b.limit) return error.TooLarge;
        try b.data.appendSlice(b.gpa, bytes);
        return at;
    }

    /// The address of the finished list, which is behind the constants.
    pub fn finish(b: *Builder) PlanError!u32 {
        try b.ops.append(b.gpa, .{ .kind = .end });
        while (b.data.items.len % 64 != 0) try b.data.append(b.gpa, 0);
        for (b.ops.items) |*op| if (op.kind == .branch) {
            op.a += b.base + @as(u32, @intCast(b.data.items.len));
        };
        return b.add(std.mem.sliceAsBytes(b.ops.items));
    }

    const Rule = enum { unit, lower, upper, ones, select_a, select_b };

    fn makeTiles(b: *Builder) PlanError!void {
        for (std.enums.values(Rule)) |rule| {
            var t: [wide]u8 = undefined;
            for (0..rows) |r| for (0..rows) |c| {
                const yes = switch (rule) {
                    .unit => r == c,
                    .lower => c <= r,
                    .upper => c > r,
                    .ones => true,
                    .select_a => c == b.head.column,
                    .select_b => c == b.head.column + Head.b_column,
                };
                std.mem.writeInt(u32, t[4 * hyper_data.place(r, c) ..][0..4], if (yes) @bitCast(@as(f32, 1)) else 0, .little);
            };
            const at = try b.add(&t);
            switch (rule) {
                inline else => |r| @field(b.constants, @tagName(r)) = at,
            }
        }
        var masks: [(levels + 1) * narrow]u8 = undefined;
        for (0..levels + 1) |i| for (0..rows) |r| for (0..rows) |c| {
            // The level of a pair is the highest bit in which its rows differ.
            const level = (i + 1) % levels;
            const yes = if (i == levels) r == c else c < r and std.math.log2_int(usize, r ^ c) == level;
            std.mem.writeInt(u16, masks[i * narrow + 2 * hyper_data.place(r, c) ..][0..2], if (yes) 0x3f80 else 0, .little);
        };
        b.constants.levels = try b.add(&masks);
    }

    /// Two BF16 tiles for a chunk with `count` rows: ones in its rows, and ones in its columns.
    fn rowMasks(b: *Builder, count: u32) PlanError!u32 {
        const known = &b.masks[count - 1];
        if (known.*) |at| return at;
        var t: [2 * narrow]u8 = undefined;
        for (0..rows) |r| for (0..rows) |c| for (0..2) |i| {
            const yes = (if (i == 0) r else c) < count;
            std.mem.writeInt(u16, t[i * narrow + 2 * hyper_data.place(r, c) ..][0..2], if (yes) 0x3f80 else 0, .little);
        };
        known.* = try b.add(&t);
        return known.*.?;
    }

    pub fn keep(b: *Builder, s: Sequence, places: Places) PlanError!Address {
        const each = s.len - s.once;
        return .{
            .at = try b.add(std.mem.sliceAsBytes(s.items[0..s.len])),
            .once = @intCast(s.once),
            .each = @intCast(each),
            .places = places,
            .direct = each > vector.max_words,
        };
    }

    // The tiles of Dst that the passes use. BF16 tiles from 8 on are the memory of the FP32 tiles
    // from 4 on, two in each.
    const raw = 8;
    const factor = 6;

    fn makeSequences(b: *Builder) PlanError!void {
        const c = &b.constants;
        for (&c.norm, 0..) |*norm, i| {
            // The queries have 1 / sqrt(128) as a factor.
            const scale: f32 = if (i == 0) 1 else 128;
            for (0..2) |half| {
                var s: Sequence = .{};
                if (half == 0) s.mov(zero, 0) else s.load(0, row(factor));
                for (0..2) |t| for (0..vector.places) |p| {
                    s.loadNarrow(1, spot(@intCast(raw + 2 * half + t), p));
                    s.mad(1, 1, 0, 0);
                };
                s.store(0, row(factor));
                norm[half] = try b.keep(s, .groups);
            }
            var fold: Sequence = .{};
            fold.load(0, row(factor));
            fold.foldEight();
            fold.store(0, row(factor));
            norm[2] = try b.keep(fold, .groups);
            var root: Sequence = .{};
            root.all(&vector.rootSetup());
            root.set(4, 1e-6 * scale);
            root.set(6, scale);
            root.setup();
            // The words of `vector.rootOf` with another tile.
            const words = vector.rootOf(0);
            root.load(0, row(factor));
            root.all(words.slice()[1 .. words.len - 1]);
            root.store(1, row(factor));
            norm[3] = try b.keep(root, .groups);
            for (0..2) |half| {
                var s: Sequence = .{};
                s.load(1, row(factor));
                for (0..2) |k| for (0..vector.places) |p| {
                    const t: u32 = @intCast(2 * half + k);
                    s.loadNarrow(0, spot(raw + t, p));
                    s.mad(0, 1, zero, 0);
                    s.store(0, spot(t, p));
                };
                norm[4 + half] = try b.keep(s, .groups);
            }
        }
        {
            var s: Sequence = .{};
            s.powerSetup();
            s.setup();
            s.load(0, 0);
            s.power();
            s.store(1, 0);
            c.powers = try b.keep(s, .all);
        }
        c.softplus = try b.keep(b.softplusWords(), .first);
        for (&c.beta, 0..) |*to, i| {
            // The result by columns, then the one by rows.
            var s: Sequence = .{};
            s.all(&vector.sigmoidSetup());
            s.setup();
            s.all(vector.activate().slice());
            s.loadNarrow(2, row(if (i == 0) mask_columns else mask_rows) - row(@intCast(1 + i)));
            s.mad(3, 2, zero, 3);
            s.store(3, 0);
            to.* = try b.keep(s, if (i == 0) .first else .groups);
        }
        {
            var s: Sequence = .{};
            s.load(0, row(0));
            s.load(1, row(3));
            s.mad(0, 1, zero, 0);
            s.store(0, row(4));
            c.cut = try b.keep(s, .all);
        }
        {
            var s: Sequence = .{};
            s.load(0, row(4));
            s.load(1, row(6));
            s.mad(0, 1, zero, 1);
            s.load(2, row(7));
            s.mad(1, 2, zero, 1);
            s.store(1, row(6));
            c.mix = try b.keep(s, .all);
        }
        {
            var s: Sequence = .{};
            s.load(7, row(1));
            for (0..vector.places) |p| {
                s.load(0, spot(4, p));
                s.load(1, spot(0, p));
                s.mad(0, 1, zero, 0);
                s.negative(0, 7, 0);
                s.store(0, spot(0, p));
            }
            c.links = try b.keep(s, .groups);
        }
        for (0..2) |half| {
            for ([_]*Address{ &c.keys[half], &c.queries[half] }, 0..) |to, i| {
                var s: Sequence = .{};
                s.load(1, row(4));
                if (i == 0) {
                    s.load(2, row(5));
                    s.negative(1, 2, 1);
                }
                for (0..2) |k| for (0..vector.places) |p| {
                    const at = spot(@intCast(2 * half + k), p);
                    s.load(0, at);
                    s.mad(0, 1, zero, 0);
                    s.store(0, at);
                };
                to.* = try b.keep(s, .groups);
            }
        }
        {
            var s: Sequence = .{};
            s.load(1, row(0));
            for (0..levels - 1) |i| {
                s.loadNarrow(2, row(@intCast(raw + i)));
                s.mad(1, 2, zero, 3);
                s.store(3, row(link_tiles[i]));
            }
            s.loadNarrow(2, row(raw + levels - 1));
            s.loadNarrow(3, row(raw + levels));
            s.mad(1, 2, 3, 0);
            s.store(0, row(0));
            c.split = try b.keep(s, .all);
        }
        {
            var s: Sequence = .{};
            s.load(1, row(7));
            for (0..vector.places) |p| {
                s.load(0, spot(0, p));
                s.mad(0, 1, zero, 0);
                s.store(0, spot(6, p));
            }
            c.last = try b.keep(s, .groups);
        }
        {
            var s: Sequence = .{};
            for (0..vector.places) |p| s.load(@intCast(4 + p), spot(2, p));
            s.setup();
            for (0..vector.places) |p| {
                s.load(0, spot(0, p));
                s.mad(0, @intCast(4 + p), zero, 0);
                s.store(0, spot(0, p));
            }
            c.values = try b.keep(s, .groups);
        }
        {
            var s: Sequence = .{};
            s.load(4, row(3));
            s.setup();
            for (0..vector.places) |p| {
                s.load(0, spot(0, p));
                s.mad(0, 4, zero, 0);
                s.store(0, spot(0, p));
            }
            c.decay = try b.keep(s, .groups4);
        }
        {
            var s: Sequence = .{};
            s.mov(zero, 0);
            s.setup();
            for (0..vector.places) |p| s.store(0, spot(0, p));
            c.clear = try b.keep(s, .groups2);
        }
        {
            var s: Sequence = .{};
            s.mov(zero, 0);
            for (0..vector.places) |p| {
                s.load(1, spot(1, p));
                s.mad(1, 1, 0, 0);
            }
            s.store(0, row(2));
            c.squares = try b.keep(s, .groups);
        }
        {
            // The squares of the four tiles of a head are in the tiles 0 to 3.
            var s: Sequence = .{};
            s.load(0, row(0));
            for (1..4) |t| {
                s.load(1, row(@intCast(t)));
                s.mad(1, one, 0, 0);
            }
            s.put(encode.Sfpnop{});
            s.foldEight();
            s.store(0, row(0));
            c.norm_sum = try b.keep(s, .groups);
        }
        {
            var s: Sequence = .{};
            s.all(&vector.rootSetup());
            s.set(4, 1e-6);
            s.set(6, 1.0 / @as(f32, 32 * parts));
            s.setup();
            const words = vector.rootOf(0);
            s.load(0, row(0));
            s.all(words.slice()[1 .. words.len - 1]);
            s.store(1, row(0));
            c.norm_root = try b.keep(s, .groups);
        }
        {
            // The output is in tile 4, the gates are the BF16 tile 10.
            var s: Sequence = .{};
            s.load(1, row(0));
            for (0..vector.places) |p| {
                s.load(0, spot(4, p));
                s.mad(0, 1, zero, 0);
                s.loadNarrow(2, spot(10, p));
                s.mad(0, 2, zero, 0);
                s.round(0);
                s.store(0, spot(4, p));
            }
            c.norm_gate = try b.keep(s, .groups);
        }
    }

    const mask_rows = 12;
    const mask_columns = 13;
    /// The tiles of Dst for the levels 1 to 4 of the links.
    const link_tiles = [levels - 1]u32{ 1, 2, 3, 7 };

    /// ln(1 + e) / e for e from 0 to 1, lowest power first. The largest relative error is 2.3e-7.
    const log_terms = [_]f32{ 0.9999998211860657, -0.4999740421772003, 0.3327547609806061, -0.2449544221162796, 0.17745184898376465, -0.10768089443445206, 0.04408904165029526, -0.008539041504263878 };

    /// g = -rate * softplus(x) with x = a + bias, and softplus(x) = max(x, 0) + ln(1 + e^-|x|). The
    /// rows of the tile are equal, so the four places of one group give the values of all groups.
    fn softplusWords(b: *const Builder) Sequence {
        var s: Sequence = .{};
        s.load(0, 0);
        s.setBoth(1, b.head.bias);
        s.mad(0, one, 1, 0);
        s.mov(0, 2);
        s.negative(0, one, 1);
        s.order(1, 2);
        s.mad(0, one, 2, 2);
        s.set(3, 0.5);
        s.mad(2, 3, zero, 2);
        s.mov(1, 0);
        s.powerSetup();
        s.power();
        s.set(4, log_terms[log_terms.len - 1]);
        for (1..log_terms.len) |i| {
            s.set(5, log_terms[log_terms.len - 1 - i]);
            s.mad(4, 1, 5, 4);
        }
        s.mad(4, 1, 2, 4);
        s.setBoth(5, -b.head.rate);
        s.mad(4, 5, zero, 4);
        s.loadNarrow(5, row(mask_columns));
        s.mad(4, 5, zero, 4);
        for (0..vector.groups) |g| s.store(4, vector.groupRow(@intCast(g)));
        return s;
    }

    // Steps.

    pub fn step(b: *Builder, op: Op) PlanError!void {
        try b.ops.append(b.gpa, op);
    }

    pub const Load = struct { tile: u8, at: u32, count: u8 = 1, narrow: bool = false };

    /// The start of a pass with its loads.
    pub fn begin(b: *Builder, loads: []const Load) PlanError!void {
        try b.beginWith(loads, false);
    }

    /// `begin` for a pass whose products take weights when `weights` is set.
    pub fn beginWith(b: *Builder, loads: []const Load, weights: bool) PlanError!void {
        var some: u8 = if (loads.len != 0) Op.loads else 0;
        if (weights) some |= Op.weights;
        if (weights != b.weights) some |= Op.change;
        b.weights = weights;
        try b.step(.{ .kind = .begin, .flag = some });
        for (loads) |l| try b.step(.{ .kind = .load, .tile = l.tile, .count = l.count, .flag = if (l.narrow) Op.narrow else 0, .a = l.at });
        try b.step(.{ .kind = .loaded, .flag = some });
    }

    /// How many tiles the inputs and the result move on.
    pub const Moves = struct { a: u8 = 0, b: u8 = 0, to: u8 = 0 };

    pub fn mul(b: *Builder, tile: u8, x: u32, y: u32, count: u8, moves: Moves) PlanError!void {
        const a_step: u8 = if (b.weights.?) narrow / 64 else wide / 64;
        const b_step: u8 = if (b.weights.?) weight_tile / 64 else wide / 64;
        try b.step(.{ .kind = .mul, .tile = tile, .count = count, .a = x, .b = y, .step = .{ moves.a * a_step, moves.b * b_step, moves.to, 0 } });
    }

    pub fn vec(b: *Builder, s: Address, tile: u8) PlanError!void {
        var room: [Places.longest]u32 = undefined;
        try b.step(.{
            .kind = if (s.direct) .direct else .vec,
            .tile = tile,
            .count = @intCast(s.places.list(&room).len),
            .a = s.at,
            .b = b.places[@backingInt(s.places)],
            .step = .{ s.once, s.each, 0, 0 },
        });
    }

    pub const Pack = struct { tile: u8, at: u32, count: u8 = 1, narrow: bool = false };

    /// The end of a pass with its packs. Without `clears` the tiles of Dst stay for the next pass.
    pub fn end(b: *Builder, packs: []const Pack, clears: bool) PlanError!void {
        try b.step(.{ .kind = .full });
        for (packs) |p| {
            if (b.narrow != p.narrow) try b.step(.{ .kind = .packing, .flag = if (p.narrow) Op.narrow else 0 });
            b.narrow = p.narrow;
            const size: u8 = if (p.narrow) narrow / 64 else wide / 64;
            try b.step(.{ .kind = .pack, .tile = p.tile, .count = p.count, .a = p.at, .step = .{ size, 0, 0, 0 } });
        }
        try b.step(.{ .kind = .done, .flag = if (clears) Op.clear else 0 });
    }

    /// Stores the clock at `index` of the times when all steps before are done.
    pub fn mark(b: *Builder, index: u32) PlanError!void {
        std.debug.assert(index < delta.max_marks);
        try b.step(.{ .kind = .mark, .a = index });
    }

    /// The unpack core waits until the word at `at` has the number `n`.
    pub fn wait(b: *Builder, at: u32, n: u32) PlanError!void {
        try b.step(.{ .kind = .wait, .a = at, .b = n });
    }

    /// Sets the word at `at` to `n` when all packs before are in L1.
    pub fn signal(b: *Builder, at: u32, n: u32) PlanError!void {
        try b.step(.{ .kind = .signal, .a = at, .b = n });
    }

    /// Goes to a later step when the text has `count` chunks. `aim` sets the step.
    pub fn branch(b: *Builder, count: usize) PlanError!usize {
        try b.step(.{ .kind = .branch, .count = @intCast(count) });
        return b.ops.items.len - 1;
    }

    /// The next pass sets the formats again, because steps with other ones can come before it.
    pub fn forget(b: *Builder) void {
        b.weights = null;
        b.narrow = null;
    }

    /// Lets the branch `from` go to the next step.
    pub fn aim(b: *Builder, from: usize) void {
        b.ops.items[from].a = @intCast(b.ops.items.len * @sizeOf(Op));
    }

    fn own(b: *const Builder, tile: u32) u32 {
        std.debug.assert(tile < scratch_tiles);
        return b.scratch + tile * wide;
    }

    /// All that a chunk needs beside the state and the values.
    pub fn stageOne(b: *Builder, chunk: Chunk, made: Made) PlanError!void {
        std.debug.assert(chunk.count >= 1 and chunk.count <= rows);
        const c = &b.constants;
        const keys = b.own(0);
        const queries = b.own(4);
        const products = b.own(8);
        const logs = b.own(10);
        const logs_cut = b.own(11);
        const beta = b.own(12);
        const links = b.own(13);
        const start = b.own(14);
        const after = b.own(15);
        const link = b.own(16);
        const x = b.own(20);
        const y = b.own(21);
        const turned = b.own(22);

        for ([_]u32{ chunk.k, chunk.q }, [_]u32{ keys, queries }, c.norm) |from, to, norm| {
            try b.begin(&.{.{ .tile = raw, .at = from, .count = parts, .narrow = true }});
            for (norm) |s| try b.vec(s, 0);
            try b.end(&.{.{ .tile = 0, .at = to, .count = parts }}, true);
        }

        try b.begin(&.{});
        try b.mul(0, keys, keys, parts, .{ .a = 1, .b = 1 });
        try b.mul(1, queries, keys, parts, .{ .a = 1, .b = 1 });
        try b.mul(4, c.unit, keys, parts, .{ .b = 1, .to = 1 });
        try b.end(&.{ .{ .tile = 0, .at = products, .count = 2 }, .{ .tile = 4, .at = made.at(.turned), .count = parts } }, true);

        try b.begin(&.{ .{ .tile = mask_rows, .at = try b.rowMasks(chunk.count), .count = 2, .narrow = true }, .{ .tile = 3, .at = c.upper } });
        try b.mul(0, c.select_a, chunk.ab, 1, .{});
        try b.mul(1, c.select_b, chunk.ab, 1, .{});
        try b.mul(2, chunk.ab, c.select_b, 1, .{});
        try b.vec(c.softplus, 0);
        try b.vec(c.beta[0], 1);
        try b.vec(c.beta[1], 2);
        try b.vec(c.cut, 0);
        try b.end(&.{
            .{ .tile = 0, .at = logs },
            .{ .tile = 4, .at = logs_cut },
            .{ .tile = 1, .at = made.at(.beta) },
            .{ .tile = 2, .at = beta },
        }, true);

        try b.begin(&.{ .{ .tile = 0, .at = products }, .{ .tile = 1, .at = beta }, .{ .tile = 6, .at = products + wide }, .{ .tile = 7, .at = c.lower } });
        try b.mul(2, c.lower, logs, 1, .{});
        try b.mul(3, c.upper, logs, 1, .{});
        try b.mul(4, c.lower, logs_cut, 1, .{});
        try b.mul(5, c.ones, logs, 1, .{});
        var rows_only = c.powers;
        rows_only.places = .groups;
        for ([_]u8{ 2, 3, 5 }) |t| try b.vec(rows_only, t);
        try b.vec(c.powers, 4);
        try b.vec(c.mix, 0);
        try b.vec(c.links, 0);
        try b.end(&.{
            .{ .tile = 0, .at = links },
            .{ .tile = 2, .at = start },
            .{ .tile = 3, .at = after },
            .{ .tile = 5, .at = made.at(.decay) },
            .{ .tile = 6, .at = made.at(.mix) },
        }, true);

        try b.begin(&.{ .{ .tile = 0, .at = keys, .count = parts }, .{ .tile = 4, .at = start }, .{ .tile = 5, .at = beta } });
        for (c.keys) |s| try b.vec(s, 0);
        try b.end(&.{.{ .tile = 0, .at = made.at(.keys), .count = parts }}, true);
        try b.begin(&.{ .{ .tile = 0, .at = queries, .count = parts }, .{ .tile = 4, .at = start } });
        for (c.queries) |s| try b.vec(s, 0);
        try b.end(&.{.{ .tile = 0, .at = made.at(.queries), .count = parts }}, true);

        // The inverse grows from blocks of two rows to one of 32. X is the inverse so far, `turned` is
        // X^T, and L the links between the halves of the next blocks: X' = X + X L X.
        try b.begin(&.{ .{ .tile = 0, .at = links }, .{ .tile = raw, .at = c.levels, .count = levels + 1, .narrow = true } });
        try b.vec(c.split, 0);
        try b.end(&.{ .{ .tile = 0, .at = x }, .{ .tile = 1, .at = link, .count = 3 }, .{ .tile = 7, .at = link + 3 * wide } }, true);
        try b.begin(&.{ .{ .tile = 0, .at = x }, .{ .tile = 7, .at = after } });
        try b.mul(1, c.unit, x, 1, .{});
        try b.end(&.{.{ .tile = 1, .at = turned }}, false);
        for (1..levels) |level| {
            const from = link + @as(u32, @intCast(level - 1)) * wide;
            const t: u8 = @intCast(1 + level);
            try b.begin(&.{});
            try b.mul(t, turned, from, 1, .{});
            try b.end(&.{.{ .tile = t, .at = y }}, false);
            try b.begin(&.{});
            try b.mul(0, x, y, 1, .{});
            if (level + 1 < levels) {
                try b.mul(1, y, x, 1, .{});
                try b.end(&.{ .{ .tile = 0, .at = x }, .{ .tile = 1, .at = turned } }, false);
            } else {
                try b.vec(c.last, 0);
                try b.end(&.{ .{ .tile = 0, .at = made.at(.inverse) }, .{ .tile = 6, .at = made.at(.last) } }, true);
            }
        }
    }

    /// The norm over the four tiles of a head and the gates, for the output that `stageTwoWith` made.
    /// `squares` has their four tiles of squares, `gates` is a BF16 tile, and so is the result `to`.
    pub fn normGate(b: *Builder, chunk: Chunk, squares: u32, gates: u32, to: u32) PlanError!void {
        const c = &b.constants;
        try b.begin(&.{ .{ .tile = 0, .at = squares, .count = parts }, .{ .tile = 4, .at = chunk.out }, .{ .tile = 10, .at = gates, .narrow = true } });
        for ([_]Address{ c.norm_sum, c.norm_root, c.norm_gate }) |s| try b.vec(s, 0);
        try b.end(&.{.{ .tile = 4, .at = to, .narrow = true }}, true);
    }

    /// Takes one chunk with the state at `state`: four FP32 tiles, one for each 32 key columns, with
    /// the value columns as rows.
    pub fn stageTwo(b: *Builder, chunk: Chunk, made: Made, state: u32) PlanError!void {
        try b.stageTwoWith(chunk, made, state, null);
    }

    /// With `squares` the tile there gets the squares of the output: the first place of a group has the
    /// sum over the four places of a row of this tile, in eight parts.
    pub fn stageTwoWith(b: *Builder, chunk: Chunk, made: Made, state: u32, squares: ?u32) PlanError!void {
        const c = &b.constants;
        const rest = b.own(0);
        const change = b.own(1);
        const change_last = b.own(2);

        try b.begin(&.{ .{ .tile = 4, .at = state, .count = parts }, .{ .tile = 2, .at = made.at(.beta), .count = 2 } });
        try b.mul(0, c.unit, chunk.v, 1, .{});
        try b.vec(c.values, 0);
        try b.vec(c.decay, 4);
        try b.vec(c.clear, 2);
        try b.mul(0, state, made.at(.keys), parts, .{ .a = 1, .b = 1 });
        try b.mul(1, made.at(.queries), state, parts, .{ .a = 1, .b = 1 });
        try b.end(&.{.{ .tile = 0, .at = rest }}, false);

        try b.begin(&.{});
        try b.mul(2, rest, made.at(.inverse), 2, .{ .b = 1, .to = 1 });
        try b.end(&.{.{ .tile = 2, .at = change, .count = 2 }}, false);

        try b.begin(&.{});
        try b.mul(1, made.at(.mix), change, 1, .{});
        try b.mul(4, change_last, made.at(.turned), parts, .{ .b = 1, .to = 1 });
        const packs = [_]Pack{ .{ .tile = 1, .at = chunk.out }, .{ .tile = 4, .at = state, .count = parts }, .{ .tile = 2, .at = squares orelse 0 } };
        if (squares != null) try b.vec(c.squares, 0);
        try b.end(packs[0..if (squares != null) 3 else 2], true);
    }
};
