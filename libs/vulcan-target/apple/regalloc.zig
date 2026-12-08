//! Register allocation support for the AGX compiler: live ranges, the register pool, the
//! schedule that frees a register after its last use, and the choice of values to
//! rematerialise when the pool runs out.
//!
//! The allocator is a linear scan over the instruction order. A value holds a register from
//! its definition to its last use. When a scan runs out of registers, the values whose next
//! use is farthest away give up their register and are re-created at each use. Only constants
//! and loads that need no other register can be re-created, so the scan never spills to memory.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("encode.zig");

const F = ir.function;
const Function = F.Function;
const Value = F.Value;
const Inst = F.Inst;

pub const register_count = encode.register_count;
pub const first_free_register = encode.first_free_register;

/// The pool has no register, or no run of adjacent registers, left.
pub const OutOfRegisters = error{OutOfRegisters};

/// Marks registers that no value owns: they hold no live value.
pub const free_tag: u32 = 0;
/// Marks the registers of a texture result.
pub const texture_tag: u32 = 1;

/// The tag a value's registers carry in the pool.
pub fn tagOf(value: Value) u32 {
    return @as(u32, @intCast(@backingInt(value))) + 2;
}

/// The free registers above the fixed scratch registers. Each busy register carries the tag
/// of its owner, so a lookup can check that a register still holds the value it names.
pub const Pool = struct {
    owner: [register_count]u32 = @splat(free_tag),
    /// One above the highest register ever allocated.
    high: u32 = first_free_register,

    pub fn alloc(self: *Pool, tag: u32) OutOfRegisters!u32 {
        return self.allocRun(1, tag);
    }

    /// Allocate `count` adjacent registers and return the first.
    pub fn allocRun(self: *Pool, count: u32, tag: u32) OutOfRegisters!u32 {
        std.debug.assert(count > 0 and tag != free_tag);
        var base: u32 = first_free_register;
        while (base + count <= register_count) : (base += 1) {
            const run = self.owner[base..][0..count];
            if (std.mem.indexOfNone(u32, run, &.{free_tag}) != null) continue;
            @memset(run, tag);
            self.high = @max(self.high, base + count);
            return base;
        }
        return error.OutOfRegisters;
    }

    pub fn release(self: *Pool, reg: u32) void {
        std.debug.assert(self.owner[reg] != free_tag);
        self.owner[reg] = free_tag;
    }

    pub fn inUse(self: *const Pool) u32 {
        return @intCast(self.owner.len - std.mem.count(u32, &self.owner, &.{free_tag}));
    }
};

/// Every use of every value in one block, in instruction order. Position `insts.len` stands
/// for the output stores that run after the last instruction.
pub const Liveness = struct {
    /// One more than the position of the last use, or zero when the value has no use. Values
    /// that live to the end of the shader hold `insts.len + 1`.
    last: []usize,
    use_start: []u32,
    use_position: []u32,

    pub fn deinit(self: *Liveness, gpa: std.mem.Allocator) void {
        gpa.free(self.last);
        gpa.free(self.use_start);
        gpa.free(self.use_position);
        self.* = undefined;
    }

    /// The first use of `value` after instruction `position`.
    pub fn nextUse(self: *const Liveness, value: Value, position: usize) ?usize {
        const i = @backingInt(value);
        for (self.use_position[self.use_start[i]..self.use_start[i + 1]]) |use| {
            if (use > position) return use;
        }
        return null;
    }
};

const Counter = struct {
    counts: []u32,
    last: []usize,
    positions: ?[]u32 = null,
    cursor: []u32 = &.{},

    fn mark(self: *Counter, value: Value, position: usize) void {
        const i = @backingInt(value);
        self.last[i] = position + 1;
        if (self.positions) |positions| {
            positions[self.cursor[i]] = @intCast(position);
            self.cursor[i] += 1;
        } else self.counts[i] += 1;
    }
};

fn visit(func: *const Function, value: anytype, counter: *Counter, position: usize) void {
    const T = @TypeOf(value);
    if (T == Value) {
        counter.mark(value, position);
    } else if (T == F.ValueList) {
        for (func.valueList(value)) |v| counter.mark(v, position);
    } else switch (@typeInfo(T)) {
        .@"struct" => inline for (@typeInfo(T).@"struct".field_names) |name| visit(func, @field(value, name), counter, position),
        .@"union" => switch (value) {
            inline else => |payload| visit(func, payload, counter, position),
        },
        .optional => if (value) |v| visit(func, v, counter, position),
        else => {},
    }
}

/// Collect the uses in `insts`. `held_to_end` lists values that must keep their register
/// until the output stores: store operands are added here and the caller names the rest.
pub fn analyze(gpa: std.mem.Allocator, func: *const Function, insts: []const Inst, held_to_end: []const Value) std.mem.Allocator.Error!Liveness {
    const count = func.valueCount();
    const last = try gpa.alloc(usize, count);
    errdefer gpa.free(last);
    @memset(last, 0);
    const counts = try gpa.alloc(u32, count);
    defer gpa.free(counts);
    @memset(counts, 0);
    var counter: Counter = .{ .counts = counts, .last = last };
    for (insts, 0..) |inst, i| visit(func, func.opcode(inst), &counter, i);
    for (insts) |inst| switch (func.opcode(inst)) {
        .store => |st| counter.mark(st.value, insts.len),
        else => {},
    };
    for (held_to_end) |value| counter.mark(value, insts.len);

    const use_start = try gpa.alloc(u32, count + 1);
    errdefer gpa.free(use_start);
    var total: u32 = 0;
    for (counts, 0..) |n, i| {
        use_start[i] = total;
        total += n;
    }
    use_start[count] = total;
    const use_position = try gpa.alloc(u32, total);
    errdefer gpa.free(use_position);
    const cursor = try gpa.alloc(u32, count);
    defer gpa.free(cursor);
    @memcpy(cursor, use_start[0..count]);
    counter.positions = use_position;
    counter.cursor = cursor;
    for (insts, 0..) |inst, i| visit(func, func.opcode(inst), &counter, i);
    for (insts) |inst| switch (func.opcode(inst)) {
        .store => |st| counter.mark(st.value, insts.len),
        else => {},
    };
    for (held_to_end) |value| counter.mark(value, insts.len);
    return .{ .last = last, .use_start = use_start, .use_position = use_position };
}

/// Values grouped by the instruction at whose start their register becomes free.
pub const Expiry = struct {
    head: []u32,
    next: []u32,

    const none = std.math.maxInt(u32);

    pub fn init(gpa: std.mem.Allocator, positions: usize, values: usize) std.mem.Allocator.Error!Expiry {
        const head = try gpa.alloc(u32, positions + 1);
        errdefer gpa.free(head);
        const next = try gpa.alloc(u32, values);
        @memset(head, none);
        @memset(next, none);
        return .{ .head = head, .next = next };
    }

    pub fn deinit(self: *Expiry, gpa: std.mem.Allocator) void {
        gpa.free(self.head);
        gpa.free(self.next);
        self.* = undefined;
    }

    pub fn reset(self: *Expiry) void {
        @memset(self.head, none);
    }

    /// Free the register of `value` at the start of instruction `position`. A position past
    /// the last instruction keeps the register to the end.
    pub fn schedule(self: *Expiry, value: Value, position: usize) void {
        if (position >= self.head.len - 1) return;
        const i: u32 = @intCast(@backingInt(value));
        self.next[i] = self.head[position];
        self.head[position] = i;
    }

    pub fn first(self: *const Expiry, position: usize) ?u32 {
        const i = self.head[position];
        return if (i == none) null else i;
    }

    pub fn following(self: *const Expiry, value: u32) ?u32 {
        const i = self.next[value];
        return if (i == none) null else i;
    }
};

/// A value that holds a register and could be re-created from `Candidate`'s data.
pub const Victim = struct { value: Value, next_use: usize };

/// Pick up to `out.len` values to rematerialise, farthest next use first. `candidates` are
/// live, re-creatable values. Values with no later use cannot free a register in time and
/// are never picked. Returns the count written to `out`.
pub fn pickVictims(live: *const Liveness, candidates: []const Value, position: usize, out: []Victim) usize {
    var count: usize = 0;
    for (candidates) |value| {
        const next = live.nextUse(value, position) orelse continue;
        var slot = count;
        if (count < out.len) {
            count += 1;
        } else if (next <= out[count - 1].next_use) continue else slot = count - 1;
        while (slot > 0 and out[slot - 1].next_use < next) : (slot -= 1) out[slot] = out[slot - 1];
        out[slot] = .{ .value = value, .next_use = next };
    }
    return count;
}

test "pool hands out the lowest free register first" {
    var pool: Pool = .{};
    try std.testing.expectEqual(@as(u32, 8), try pool.alloc(texture_tag));
    try std.testing.expectEqual(@as(u32, 9), try pool.alloc(texture_tag));
    pool.release(8);
    try std.testing.expectEqual(@as(u32, 8), try pool.alloc(texture_tag));
    try std.testing.expectEqual(@as(u32, 10), pool.high);
}

test "pool run skips a gap that is too small" {
    var pool: Pool = .{};
    for (0..6) |_| _ = try pool.alloc(texture_tag);
    pool.release(10);
    pool.release(8);
    const run = try pool.allocRun(4, texture_tag);
    try std.testing.expectEqual(@as(u32, 14), run);
}

test "pool reports exhaustion at the top of the register file" {
    var pool: Pool = .{};
    for (first_free_register..register_count) |_| _ = try pool.alloc(texture_tag);
    try std.testing.expectError(error.OutOfRegisters, pool.alloc(texture_tag));
    try std.testing.expectError(error.OutOfRegisters, pool.allocRun(4, texture_tag));
    try std.testing.expectEqual(@as(u32, register_count), pool.high);
}

test "pool run does not cross the end of the register file" {
    var pool: Pool = .{};
    for (first_free_register..register_count - 2) |_| _ = try pool.alloc(texture_tag);
    try std.testing.expectError(error.OutOfRegisters, pool.allocRun(4, texture_tag));
    try std.testing.expectEqual(@as(u32, register_count - 2), try pool.allocRun(2, texture_tag));
}

test "victims are the values with the farthest next use" {
    var last = [_]usize{ 0, 0, 0, 0 };
    var starts = [_]u32{ 0, 2, 3, 5, 6 };
    var uses = [_]u32{ 1, 9, 4, 0, 30, 7 };
    const live: Liveness = .{ .last = &last, .use_start = &starts, .use_position = &uses };
    const values = [_]Value{
        @fromBackingInt(@intCast(0)),
        @fromBackingInt(@intCast(1)),
        @fromBackingInt(@intCast(2)),
        @fromBackingInt(@intCast(3)),
    };
    var out: [2]Victim = undefined;
    // After position 1 the next uses are 9, 4, 30 and 7.
    const count = pickVictims(&live, &values, 1, &out);
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expectEqual(@as(usize, 30), out[0].next_use);
    try std.testing.expectEqual(@as(usize, 9), out[1].next_use);
}

test "a value with no later use is not a victim" {
    var last = [_]usize{0};
    var starts = [_]u32{ 0, 1 };
    var uses = [_]u32{3};
    const live: Liveness = .{ .last = &last, .use_start = &starts, .use_position = &uses };
    const values = [_]Value{@fromBackingInt(@intCast(0))};
    var out: [4]Victim = undefined;
    try std.testing.expectEqual(@as(usize, 0), pickVictims(&live, &values, 3, &out));
}

test "expiry lists values by the instruction that frees them" {
    const gpa = std.testing.allocator;
    var expiry = try Expiry.init(gpa, 4, 3);
    defer expiry.deinit(gpa);
    const a: Value = @fromBackingInt(@intCast(0));
    const b: Value = @fromBackingInt(@intCast(2));
    expiry.schedule(a, 2);
    expiry.schedule(b, 2);
    expiry.schedule(a, 9);
    try std.testing.expectEqual(@as(?u32, 2), expiry.first(2));
    try std.testing.expectEqual(@as(?u32, 0), expiry.following(2));
    try std.testing.expectEqual(@as(?u32, null), expiry.following(0));
    try std.testing.expectEqual(@as(?u32, null), expiry.first(3));
}

test "pool remembers which tag owns a register" {
    var pool: Pool = .{};
    const value: Value = @fromBackingInt(@intCast(5));
    const reg = try pool.alloc(tagOf(value));
    try std.testing.expectEqual(tagOf(value), pool.owner[reg]);
    try std.testing.expectEqual(@as(u32, 1), pool.inUse());
    pool.release(reg);
    try std.testing.expectEqual(free_tag, pool.owner[reg]);
    try std.testing.expectEqual(@as(u32, 0), pool.inUse());
}
