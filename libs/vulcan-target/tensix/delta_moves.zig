//! The part of BRISC in a round of the delta net, see delta.zig and mixer.zig. It runs a list of
//! moves: tile memory to other tiles, to host memory and to card memory. One tile, the root, also
//! reads host memory and sends to many tiles.
//!
//! Data and the word that tells of it are two writes. The word leaves only after `settle`, when the
//! data is in the memory of the other tile.

const std = @import("std");
const ir = @import("vulcan-ir");
const delta = @import("delta.zig");
const emit = @import("emit.zig");
const hyper = @import("hyper.zig");
const queue = @import("queue.zig");
const service = @import("service.zig");
const shared = @import("shared.zig");

const Emit = emit.Emit;
const Value = ir.function.Value;
const Error = std.mem.Allocator.Error;
const Args = delta.Args;
const Loop = hyper.Loop;

pub const Kind = enum(u8) {
    end,
    /// Waits until the word at `a` has the number `value`.
    wait,
    /// The same for `count` words from `a` on, 16 bytes from one to the next.
    wait_all,
    /// Sets the word at `a` of this tile to `value`.
    note,
    /// Sends `c` from `a` to `b` in the tile `to`.
    send,
    /// Waits until all sends are in the memory of their tiles.
    settle,
    /// Sets the word at `b` in the tile `to` to `value`. All words between two `settle`s are equal.
    tell,
    /// Reads `c` from the part `value` of the input in host memory to `a`.
    fetch,
    /// Sends `c` from `a` to `b` in all tiles of the rectangle `to`, then waits for all of them.
    cast,
    /// Sets the word at `b` in all tiles of the rectangle to `value`.
    cast_word,
    /// Writes `c` from `a` to host memory, `b` bytes behind the start of the output.
    out,
    /// Writes a page of the state from `a` to card memory, and to host memory when the round asks for
    /// it.
    keep,
    /// Waits until the writes to host memory and card memory have ended.
    settle_out,
    /// Goes to the step `a` when the text has `count` chunks.
    branch,
};

pub const Move = extern struct {
    kind: Kind,
    count: u8 = 0,
    value: u8 = 0,
    _: u8 = 0,
    a: u32 = 0,
    b: u32 = 0,
    /// The bytes divided by 16 in the lower half. The tile, or the count of tiles of a rectangle, in
    /// the upper half.
    c: u32 = 0,

    pub fn size(bytes: u32) u32 {
        std.debug.assert(bytes % 16 == 0 and bytes / 16 <= 0xffff);
        return bytes / 16;
    }
};

comptime {
    std.debug.assert(@sizeOf(Move) == 16);
}

pub const max_parts = 8;

/// What the host tells a tile for a round, behind the header of its record. The first two words are
/// those of `reading.Order`.
pub const Order = extern struct {
    /// `grid.Work.delta`.
    work: u32,
    /// The offset of the layer in each bank.
    base: u32,
    chunks: u32,
    /// Bits of `Order.from_host` and `Order.to_host`.
    flags: u32 = 0,
    /// The pages of this tile: the lists and constants, and what comes after the start.
    segments: [3]Segment = @splat(.{}),
    /// The page for the count of rows in the last chunk. It is the same for all layers.
    last: Segment = .{},
    last_base: u32 = 0,
    /// One page with the state of this tile, or none.
    state: Segment = .{},
    list: u32,
    moves: u32,
    /// The host address of the output, and the one of the state page.
    out: [2]u32 = @splat(0),
    kept: [2]u32 = @splat(0),
    /// The host address of the input of each chunk.
    in: [max_parts][2]u32 = @splat(@splat(0)),
    /// The page of the layer that gets the state at the end.
    keep: u32 = 0,

    /// `pages` pages of card memory from the page `first` of the layer on go to `at`.
    pub const Segment = extern struct { at: u32 = 0, first: u32 = 0, pages: u32 = 0 };
    pub const from_host = 1;
    pub const to_host = 2;
};

pub const page_bytes = 0x4000;
/// The most bytes of one request to host memory.
pub const host_chunk = 4096;

/// The places of the program in tile memory. The address of the `Order` is in `Args._[1]`.
pub const Places = struct {
    /// The source of the words that go to other tiles.
    word: u32,
};

const niu = service.niu;
const one: u32 = niu + 0x800;
const outside: u32 = niu + 0x1000;
const many: u32 = niu + 0x1800;
const outstanding: u32 = niu + 0x240;
/// The transaction ID of writes to host memory and to card memory.
const out_id = service.write_id + 1;

/// The programs of BRISC for the places `m`. The parts take a pointer to the delta `Args`.
pub fn Program(comptime m: Places) type {
    return struct {
        pub const parts = [_]shared.Part(void){
            .{ .name = "delta_moves", .body = runMoves },
            .{ .name = "delta_quiet", .body = waitQuiet },
        };

        fn field(e: *Emit, comptime name: []const u8) Error!Value {
            return e.load(e.arg(), @offsetOf(Args, name));
        }

        fn orderOf(e: *Emit) Error!Value {
            return e.ptrOf(try e.load(e.arg(), @offsetOf(Args, "_") + 4));
        }

        fn number(e: *Emit, s: Step) Error!Value {
            return e.op(.add, try s.byte(e, 2), try field(e, "tag"));
        }

        const Step = struct {
            p: Value,
            word: Value,

            fn byte(s: Step, e: *Emit, i: u32) Error!Value {
                return e.opi(.bit_and, if (i == 0) s.word else try e.opi(.shr, s.word, 8 * i), 0xff);
            }

            fn get(s: Step, e: *Emit, comptime name: []const u8) Error!Value {
                return e.load(s.p, @offsetOf(Move, name));
            }

            fn bytes(s: Step, e: *Emit) Error!Value {
                return e.opi(.shr, try e.opi(.shl, try s.get(e, "c"), 16), 12);
            }

            fn tile(s: Step, e: *Emit) Error!Value {
                return e.opi(.shr, try s.get(e, "c"), 16);
            }
        };

        /// Stops the core at a register that does not change in time.
        fn waitRegister(e: *Emit, address: u32, mask: u32, want: Value) Error!void {
            const since = try e.get(delta.wall);
            const head = try e.newBlock(0);
            const again = try e.newBlock(0);
            const late = try e.newBlock(0);
            const next = try e.newBlock(0);
            const stop = try e.newBlock(0);
            try e.jump(head, &.{});
            e.b = head;
            const seen = try e.get(address);
            try e.branch(try e.cmp(.eq, if (mask == 0xffff_ffff) seen else try e.opi(.bit_and, seen, mask), want), next, &.{}, again, &.{});
            e.b = again;
            const spent = try e.op(.sub, try e.get(delta.wall), since);
            try e.branch(try e.cmp(.lt, spent, try field(e, "limit")), head, &.{}, late, &.{});
            e.b = late;
            try e.save(e.arg(), @offsetOf(Args, "late") + 12, try e.c(address));
            try e.jump(stop, &.{});
            e.b = stop;
            try e.fence();
            try e.jump(stop, &.{});
            e.b = next;
        }

        fn free(e: *Emit, initiator: u32) Error!void {
            try waitRegister(e, initiator + 0x40, 1, try e.c(0));
        }

        fn closed(e: *Emit, initiator: u32, id: u32) Error!void {
            try free(e, initiator);
            try waitRegister(e, outstanding + 4 * id, 0xff, try e.c(0));
        }

        /// Waits for the acknowledgements of the multicasts so far, whose count is in `Args._[0]`.
        fn waitQuiet(e: *Emit, _: void) Error!void {
            try waitRegister(e, service.acks_counter, 0xffff_ffff, try e.load(e.arg(), @offsetOf(Args, "_")));
            try e.ret(0);
        }

        const Case = struct { Kind, *const fn (*Emit, Step) Error!void };
        const cases = [_]Case{
            .{ .send, send }, .{ .tell, tell },          .{ .wait, wait },        .{ .settle, settle },
            .{ .out, out },   .{ .note, note },          .{ .wait_all, waitAll }, .{ .fetch, fetch },
            .{ .cast, cast }, .{ .cast_word, castWord }, .{ .keep, keep },        .{ .settle_out, settleOut },
        };

        fn runMoves(e: *Emit, _: void) Error!void {
            try e.save(e.arg(), @offsetOf(Args, "_"), try e.get(service.acks_counter));
            const head = try e.newBlock(1);
            const some = try e.newBlock(0);
            const next = try e.newBlock(0);
            const last = try e.newBlock(0);
            try e.jump(head, &.{try field(e, "moves")});
            e.b = head;
            const address = e.param(head, 0);
            const p = try e.ptrOf(address);
            const s: Step = .{ .p = p, .word = try e.load(p, 0) };
            try e.save(e.arg(), @offsetOf(Args, "at") + 12, address);
            const kind = try s.byte(e, 0);
            try e.branch(try e.cmp(.ne, kind, try e.c(@backingInt(Kind.end))), some, &.{}, last, &.{});
            e.b = some;
            for (cases) |case| {
                const run = try e.newBlock(0);
                const skip = try e.newBlock(0);
                try e.branch(try e.cmp(.eq, kind, try e.c(@backingInt(case[0]))), run, &.{}, skip, &.{});
                e.b = run;
                try case[1](e, s);
                try e.jump(next, &.{});
                e.b = skip;
            }
            // Only a branch is left.
            const here = try e.cmp(.eq, try s.byte(e, 1), try field(e, "chunks"));
            try e.jump(head, &.{try e.select(here, try s.get(e, "a"), try e.add(address, @sizeOf(Move)))});
            e.b = next;
            try e.jump(head, &.{try e.add(address, @sizeOf(Move))});
            e.b = last;
            try e.ret(0);
        }

        fn wait(e: *Emit, s: Step) Error!void {
            try delta.waitFor(e, 3, try e.ptrOf(try s.get(e, "a")), try number(e, s));
        }

        fn waitAll(e: *Emit, s: Step) Error!void {
            const l = try Loop.begin(e, try s.byte(e, 1));
            const p = try e.ptrOf(try e.op(.add, try s.get(e, "a"), try e.opi(.shl, l.i, 4)));
            try delta.waitFor(e, 3, p, try number(e, s));
            try l.end(e);
        }

        fn note(e: *Emit, s: Step) Error!void {
            try e.save(try e.ptrOf(try s.get(e, "a")), 0, try number(e, s));
            try e.fence();
        }

        /// One write to a tile with the static fields of the initiator from `grid.Program.writerSetup`.
        fn write(e: *Emit, from: Value, to: Value, coord: Value, len: Value) Error!void {
            try free(e, one);
            try e.storeValue(one + 0x00, from);
            try e.storeValue(one + 0x0c, to);
            try e.store(one + 0x10, 0);
            try e.storeValue(one + 0x14, coord);
            try e.store(one + 0x18, service.write_id << 10);
            try e.store(one + 0x1c, service.write_ctrl);
            try e.storeValue(one + 0x20, len);
            try e.store(one + 0x40, 1);
        }

        fn send(e: *Emit, s: Step) Error!void {
            try write(e, try s.get(e, "a"), try s.get(e, "b"), try s.tile(e), try s.bytes(e));
        }

        fn settle(e: *Emit, _: Step) Error!void {
            try closed(e, one, service.write_id);
        }

        /// Stores a number where the network reads it next, and holds the core until it is in L1.
        fn setWord(e: *Emit, v: Value) Error!void {
            const p = try e.at(m.word);
            try e.save(p, 0, v);
            try e.readFrom(p);
            try e.fence();
        }

        fn tell(e: *Emit, s: Step) Error!void {
            try setWord(e, try number(e, s));
            try write(e, try e.c(m.word), try s.get(e, "b"), try s.tile(e), try e.c(4));
        }

        const Far = struct { lo: Value, hi: Value };

        /// The host address at the pointer `p`, and `skip` bytes behind it.
        fn far(e: *Emit, p: Value, off: i64, skip: Value) Error!Far {
            const first = try e.load(p, off);
            const lo = try e.op(.add, first, skip);
            const carry = try e.select(try e.cmp(.lt, lo, first), try e.c(1), try e.c(0));
            return .{ .lo = lo, .hi = try e.op(.add, try e.load(p, off + 4), carry) };
        }

        fn fetch(e: *Emit, s: Step) Error!void {
            const p = try e.index(try orderOf(e), try e.opi(.shl, try s.byte(e, 2), 3));
            const lo = try e.load(p, @offsetOf(Order, "in"));
            const len = try s.bytes(e);
            // No request may cross a line of 2^32 bytes, so the second one starts there.
            const before = try e.op(.sub, try e.c(0), lo);
            const crosses = try e.cmp(.lt, try e.add(before, -1), try e.add(len, -1));
            const first = try e.select(crosses, before, len);
            try fetchPart(e, lo, try e.load(p, @offsetOf(Order, "in") + 4), try s.get(e, "a"), first);
            const more = try e.newBlock(0);
            const last = try e.newBlock(0);
            try e.branch(crosses, more, &.{}, last, &.{});
            e.b = more;
            const hi = try e.add(try e.load(p, @offsetOf(Order, "in") + 4), 1);
            try fetchPart(e, try e.c(0), hi, try e.op(.add, try s.get(e, "a"), first), try e.op(.sub, len, first));
            try e.jump(last, &.{});
            e.b = last;
            try closed(e, outside, queue.input_id);
            try e.fence();
        }

        fn fetchPart(e: *Emit, lo: Value, hi: Value, to: Value, len: Value) Error!void {
            try free(e, outside);
            try e.storeValue(outside + 0x00, lo);
            try e.storeValue(outside + 0x04, hi);
            try e.storeValue(outside + 0x0c, to);
            try e.store(outside + 0x18, queue.input_id << 10);
            try e.storeValue(outside + 0x20, len);
            try e.store(outside + 0x40, 1);
        }

        fn castBytes(e: *Emit, from: Value, to: Value, len: Value, tiles: Value) Error!void {
            try free(e, many);
            try e.storeValue(many + 0x00, from);
            try e.storeValue(many + 0x0c, to);
            try e.store(many + 0x14, queue.rects[0].word());
            try e.storeValue(many + 0x20, len);
            try e.store(many + 0x40, 1);
            const packets = try e.opi(.shr, try e.add(len, queue.packet_bytes - 1), 14);
            const at: i64 = @offsetOf(Args, "_");
            try e.save(e.arg(), at, try e.op(.add, try e.load(e.arg(), at), try e.op(.mul, packets, tiles)));
            try e.part("delta_quiet");
        }

        fn cast(e: *Emit, s: Step) Error!void {
            try castBytes(e, try s.get(e, "a"), try s.get(e, "b"), try s.bytes(e), try s.tile(e));
        }

        fn castWord(e: *Emit, s: Step) Error!void {
            try setWord(e, try number(e, s));
            try castBytes(e, try e.c(m.word), try s.get(e, "b"), try e.c(4), try s.tile(e));
        }

        fn toHost(e: *Emit, from: Value, to: Far, len: Value) Error!void {
            try free(e, one);
            try e.storeValue(one + 0x00, from);
            try e.storeValue(one + 0x0c, to.lo);
            try e.storeValue(one + 0x10, to.hi);
            try e.store(one + 0x14, service.host_tile);
            try e.store(one + 0x18, out_id << 10);
            try e.store(one + 0x1c, service.write_ctrl);
            try e.storeValue(one + 0x20, len);
            try e.store(one + 0x40, 1);
        }

        fn out(e: *Emit, s: Step) Error!void {
            const to = try far(e, try orderOf(e), @offsetOf(Order, "out"), try s.get(e, "b"));
            try toHost(e, try s.get(e, "a"), to, try s.bytes(e));
        }

        fn keep(e: *Emit, s: Step) Error!void {
            const order = try orderOf(e);
            const page = try e.load(order, @offsetOf(Order, "keep"));
            const spot = try cardSpot(e, try e.load(order, @offsetOf(Order, "base")), page, try e.c(0));
            try free(e, one);
            try e.storeValue(one + 0x00, try s.get(e, "a"));
            try e.storeValue(one + 0x0c, spot.offset);
            try e.store(one + 0x10, 0);
            try e.storeValue(one + 0x14, spot.coord);
            try e.store(one + 0x18, out_id << 10);
            try e.store(one + 0x1c, service.write_ctrl);
            try e.store(one + 0x20, page_bytes);
            try e.store(one + 0x40, 1);
            const yes = try e.newBlock(0);
            const no = try e.newBlock(0);
            const flags = try e.load(order, @offsetOf(Order, "flags"));
            try e.branch(try e.cmp(.ne, try e.opi(.bit_and, flags, Order.to_host), try e.c(0)), yes, &.{}, no, &.{});
            e.b = yes;
            const l = try Loop.begin(e, try e.c(page_bytes / host_chunk));
            const skip = try e.opi(.mul, l.i, host_chunk);
            const to = try far(e, try orderOf(e), @offsetOf(Order, "kept"), skip);
            try toHost(e, try e.op(.add, try s.get(e, "a"), skip), to, try e.c(host_chunk));
            try l.end(e);
            try e.jump(no, &.{});
            e.b = no;
        }

        fn settleOut(e: *Emit, _: Step) Error!void {
            try closed(e, one, out_id);
        }
    };
}

pub const Spot = struct { offset: Value, coord: Value };

/// Where the page `page` of a layer is: the pages go to the eight banks in turn. `port` is one of the
/// three network ports of a bank.
pub fn cardSpot(e: *Emit, base: Value, page: Value, port: Value) Error!Spot {
    const bank = try e.opi(.bit_and, page, 7);
    const line = try e.opi(.bit_and, bank, 3);
    const y = try e.op(.add, try e.op(.add, try e.add(line, 12), try e.opi(.shl, line, 1)), port);
    return .{
        .offset = try e.op(.add, base, try e.opi(.shl, try e.opi(.shr, page, 3), 14)),
        .coord = try e.op(.bit_or, try e.opi(.shl, y, 6), try e.add(try e.opi(.shr, bank, 2), 17)),
    };
}

/// Where the host puts a page.
pub fn pageSpot(base: u32, page: u32) struct { bank: u3, offset: u32 } {
    return .{ .bank = @intCast(page % 8), .offset = base + page / 8 * page_bytes };
}
