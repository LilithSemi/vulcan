//! A small RV32IM interpreter for the images of a control core. L1 and the local stack are plain
//! memory. A load or store in a register window is logged in order and does nothing else. A
//! load from a semaphore answers busy for the first `busy` reads of a poll and then zero.

const std = @import("std");
const firmware = @import("../../riscv64/firmware.zig");
const config = @import("../config.zig");
const recordings = @import("recordings.zig");

pub const Access = recordings.Access;

pub const l1_size: u32 = 0x18_0000;
pub const local_base: u32 = 0xffb0_0000;
pub const local_size: u32 = 0x2000;

pub const Error = error{
    UnknownInstruction,
    Unaligned,
    BadAddress,
    EndlessLoop,
    BadRegisterAccess,
    /// A check of a test failed.
    CheckFailed,
    /// The core must try the same instruction again later.
    Stall,
} || std.mem.Allocator.Error;

/// Receives the accesses of a core that share the tile with other cores. A load or a store in a
/// register window or in the window of the network interface goes to the bus and is not logged.
pub const Bus = struct {
    ctx: *anyopaque,
    id: u8,
    load: *const fn (ctx: *anyopaque, id: u8, address: u32) Error!u32,
    store: *const fn (ctx: *anyopaque, id: u8, address: u32, value: u32) Error!void,
    /// Called after a store to memory.
    watch: *const fn (ctx: *anyopaque, id: u8, address: u32, value: u32) Error!void,
    /// Called after a load from memory.
    watch_load: ?*const fn (ctx: *anyopaque, id: u8, address: u32) Error!void = null,
};

pub const niu_window: config.Window = .{ .base = 0xffb2_0000, .size = 0x1_0000 };

pub const Cpu = struct {
    x: [32]u32 = @splat(0),
    pc: u32,
    done: bool = false,
};

pub const Sim = struct {
    allocator: std.mem.Allocator,
    l1: []u8,
    local: []u8,
    log: std.ArrayList(Access) = .empty,
    /// Reads of one semaphore that answer one before it answers zero.
    busy: u32 = 0,
    max_steps: u64 = 2_000_000,
    steps: u64 = 0,
    last_load: ?u32 = null,
    repeat: u32 = 0,
    bus: ?Bus = null,
    owns_l1: bool = true,

    pub fn init(allocator: std.mem.Allocator) Error!Sim {
        const l1 = try allocator.alloc(u8, l1_size);
        errdefer allocator.free(l1);
        const local = try allocator.alloc(u8, local_size);
        @memset(l1, 0);
        @memset(local, 0);
        return .{ .allocator = allocator, .l1 = l1, .local = local };
    }

    /// A core on memory that other cores share.
    pub fn initShared(allocator: std.mem.Allocator, l1: []u8) Error!Sim {
        const local = try allocator.alloc(u8, local_size);
        @memset(local, 0);
        return .{ .allocator = allocator, .l1 = l1, .local = local, .owns_l1 = false };
    }

    pub fn deinit(s: *Sim) void {
        if (s.owns_l1) s.allocator.free(s.l1);
        s.allocator.free(s.local);
        s.log.deinit(s.allocator);
    }

    pub fn write32(s: *Sim, address: u32, v: u32) void {
        std.mem.writeInt(u32, s.l1[address..][0..4], v, .little);
    }

    pub fn read32(s: *Sim, address: u32) u32 {
        return std.mem.readInt(u32, s.l1[address..][0..4], .little);
    }

    fn memory(s: *Sim, address: u32, size: u32) Error![]u8 {
        if (address % size != 0) return error.Unaligned;
        if (address < l1_size and size <= l1_size - address) return s.l1[address..][0..size];
        const off = address -% local_base;
        if (off < local_size and size <= local_size - off) return s.local[off..][0..size];
        return error.BadAddress;
    }

    fn inWindow(s: *const Sim, address: u32) bool {
        for (config.windows) |w| if (w.contains(address)) return true;
        return s.bus != null and niu_window.contains(address);
    }

    fn registerStore(s: *Sim, address: u32, v: u32) Error!void {
        s.last_load = null;
        if (s.bus) |b| return b.store(b.ctx, b.id, address, v);
        if (config.push.contains(address)) {
            if (address != config.push.base) return error.BadRegisterAccess;
            return s.log.append(s.allocator, .{ .push = v });
        }
        try s.log.append(s.allocator, .{ .store = .{ address, v } });
    }

    fn registerLoad(s: *Sim, address: u32) Error!u32 {
        if (s.bus) |b| return b.load(b.ctx, b.id, address);
        if (config.push.contains(address)) return error.BadRegisterAccess;
        try s.log.append(s.allocator, .{ .load = address });
        if (s.last_load == address) s.repeat += 1 else s.repeat = 0;
        s.last_load = address;
        const semaphore = config.pcbuf.contains(address) and address - config.pcbuf.base >= 0x20;
        return if (semaphore and s.repeat < s.busy) 1 else 0;
    }

    fn load(s: *Sim, address: u32, size: u32) Error!u32 {
        if (s.inWindow(address)) {
            if (size != 4 or address % 4 != 0) return error.Unaligned;
            return s.registerLoad(address);
        }
        s.last_load = null;
        const m = try s.memory(address, size);
        if (s.bus) |b| if (b.watch_load) |w| try w(b.ctx, b.id, address);
        return switch (size) {
            1 => m[0],
            2 => std.mem.readInt(u16, m[0..2], .little),
            else => std.mem.readInt(u32, m[0..4], .little),
        };
    }

    fn store(s: *Sim, address: u32, size: u32, v: u32) Error!void {
        if (s.inWindow(address)) {
            if (size != 4 or address % 4 != 0) return error.Unaligned;
            return s.registerStore(address, v);
        }
        s.last_load = null;
        const m = try s.memory(address, size);
        switch (size) {
            1 => m[0] = @truncate(v),
            2 => std.mem.writeInt(u16, m[0..2], @truncate(v), .little),
            else => std.mem.writeInt(u32, m[0..4], v, .little),
        }
        if (s.bus) |b| try b.watch(b.ctx, b.id, address, v);
    }

    /// Loads an image and returns a core that starts at its entry.
    pub fn start(s: *Sim, image: firmware.Image) Cpu {
        for (image.segments) |seg| @memcpy(s.l1[seg.address..][0..seg.bytes.len], seg.bytes);
        return .{ .pc = image.entry };
    }

    /// Runs one instruction of a core, or none when it has to wait.
    pub fn tick(s: *Sim, cpu: *Cpu) Error!void {
        if (cpu.done) return;
        if (cpu.pc % 4 != 0) return error.Unaligned;
        const w = std.mem.readInt(u32, (try s.memory(cpu.pc, 4))[0..4], .little);
        if (w == 0x0000_006f) {
            cpu.done = true;
            return;
        }
        cpu.pc = s.step(&cpu.x, cpu.pc, w) catch |e| switch (e) {
            error.Stall => return,
            else => return e,
        };
    }

    /// Runs an image from its entry until it reaches the endless loop of its start code.
    pub fn run(s: *Sim, image: firmware.Image) Error!void {
        for (image.segments) |seg| @memcpy(s.l1[seg.address..][0..seg.bytes.len], seg.bytes);
        var x: [32]u32 = @splat(0);
        var pc = image.entry;
        s.steps = 0;
        s.last_load = null;
        while (true) {
            s.steps += 1;
            if (s.steps > s.max_steps) return error.EndlessLoop;
            if (pc % 4 != 0) return error.Unaligned;
            const w = std.mem.readInt(u32, (try s.memory(pc, 4))[0..4], .little);
            if (w == 0x0000_006f) return;
            pc = try s.step(&x, pc, w);
        }
    }

    fn step(s: *Sim, x: *[32]u32, pc: u32, w: u32) Error!u32 {
        if (w & 3 != 3) return error.UnknownInstruction;
        const rd: u5 = @truncate(w >> 7);
        const f3: u3 = @truncate(w >> 12);
        const rs1: u5 = @truncate(w >> 15);
        const rs2: u5 = @truncate(w >> 20);
        const f7: u7 = @truncate(w >> 25);
        const a = x[rs1];
        const b = x[rs2];
        const ii: u32 = @bitCast(@as(i32, @bitCast(w)) >> 20);
        var next = pc +% 4;
        var result: ?u32 = null;
        switch (@as(u7, @truncate(w))) {
            0x37 => result = w & 0xffff_f000,
            0x17 => result = pc +% (w & 0xffff_f000),
            0x6f => {
                const imm = (w >> 31) << 20 | ((w >> 12) & 0xff) << 12 | ((w >> 20) & 1) << 11 | ((w >> 21) & 0x3ff) << 1;
                result = next;
                next = pc +% signExtend(imm, 21);
            },
            0x67 => {
                if (f3 != 0) return error.UnknownInstruction;
                result = next;
                next = (a +% ii) & ~@as(u32, 1);
            },
            0x63 => {
                const imm = (w >> 31) << 12 | ((w >> 7) & 1) << 11 | ((w >> 25) & 0x3f) << 5 | ((w >> 8) & 0xf) << 1;
                const sa: i32 = @bitCast(a);
                const sb: i32 = @bitCast(b);
                const taken = switch (f3) {
                    0 => a == b,
                    1 => a != b,
                    4 => sa < sb,
                    5 => sa >= sb,
                    6 => a < b,
                    7 => a >= b,
                    else => return error.UnknownInstruction,
                };
                if (taken) next = pc +% signExtend(imm, 13);
            },
            0x03 => {
                const address = a +% ii;
                result = switch (f3) {
                    0 => signExtend(try s.load(address, 1), 8),
                    1 => signExtend(try s.load(address, 2), 16),
                    2 => try s.load(address, 4),
                    4 => try s.load(address, 1),
                    5 => try s.load(address, 2),
                    else => return error.UnknownInstruction,
                };
            },
            0x23 => {
                const imm = signExtend(((w >> 25) << 5) | ((w >> 7) & 0x1f), 12);
                const size: u32 = switch (f3) {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    else => return error.UnknownInstruction,
                };
                try s.store(a +% imm, size, b);
            },
            0x13 => result = try opImm(w, f3, f7, a, ii),
            0x33 => result = try op(f3, f7, rs2, a, b),
            0x0f => {},
            else => return error.UnknownInstruction,
        }
        if (result) |r| if (rd != 0) {
            x[rd] = r;
        };
        return next;
    }
};

fn signExtend(v: u32, bits: u6) u32 {
    const shift: u5 = @intCast(32 - @as(u32, bits));
    return @bitCast(@as(i32, @bitCast(v << shift)) >> shift);
}

fn opImm(w: u32, f3: u3, f7: u7, a: u32, imm: u32) Error!u32 {
    const sa: i32 = @bitCast(a);
    const shamt: u5 = @truncate(w >> 20);
    return switch (f3) {
        0 => a +% imm,
        1 => switch (f7) {
            0 => a << shamt,
            0x30 => switch (shamt) {
                0 => @clz(a),
                1 => @ctz(a),
                2 => @popCount(a),
                4 => signExtend(a, 8),
                5 => signExtend(a, 16),
                else => error.UnknownInstruction,
            },
            else => error.UnknownInstruction,
        },
        2 => @intFromBool(sa < @as(i32, @bitCast(imm))),
        3 => @intFromBool(a < imm),
        4 => a ^ imm,
        5 => switch (f7) {
            0 => a >> shamt,
            0x20 => @bitCast(sa >> shamt),
            0x30 => std.math.rotr(u32, a, shamt),
            else => error.UnknownInstruction,
        },
        6 => a | imm,
        7 => a & imm,
    };
}

fn op(f3: u3, f7: u7, rs2: u5, a: u32, b: u32) Error!u32 {
    const sa: i32 = @bitCast(a);
    const sb: i32 = @bitCast(b);
    const sh: u5 = @truncate(b);
    return switch (f7) {
        0 => switch (f3) {
            0 => a +% b,
            1 => a << sh,
            2 => @intFromBool(sa < sb),
            3 => @intFromBool(a < b),
            4 => a ^ b,
            5 => a >> sh,
            6 => a | b,
            7 => a & b,
        },
        0x20 => switch (f3) {
            0 => a -% b,
            4 => ~(a ^ b),
            5 => @bitCast(sa >> sh),
            6 => a | ~b,
            7 => a & ~b,
            else => error.UnknownInstruction,
        },
        1 => switch (f3) {
            0 => a *% b,
            1 => @truncate(@as(u64, @bitCast(@as(i64, sa) * @as(i64, sb))) >> 32),
            2 => @truncate(@as(u64, @bitCast(@as(i64, sa) * @as(i64, b))) >> 32),
            3 => @truncate((@as(u64, a) * @as(u64, b)) >> 32),
            4 => if (b == 0) 0xffff_ffff else if (sa == std.math.minInt(i32) and sb == -1) a else @bitCast(@divTrunc(sa, sb)),
            5 => if (b == 0) 0xffff_ffff else a / b,
            6 => if (b == 0) a else if (sa == std.math.minInt(i32) and sb == -1) 0 else @bitCast(@rem(sa, sb)),
            7 => if (b == 0) a else a % b,
        },
        0x10 => switch (f3) {
            2 => (a << 1) +% b,
            4 => (a << 2) +% b,
            6 => (a << 3) +% b,
            else => error.UnknownInstruction,
        },
        5 => switch (f3) {
            4 => @bitCast(@min(sa, sb)),
            5 => @min(a, b),
            6 => @bitCast(@max(sa, sb)),
            7 => @max(a, b),
            else => error.UnknownInstruction,
        },
        4 => if (f3 == 4 and rs2 == 0) a & 0xffff else error.UnknownInstruction,
        0x30 => switch (f3) {
            1 => std.math.rotl(u32, a, sh),
            5 => std.math.rotr(u32, a, sh),
            else => error.UnknownInstruction,
        },
        else => error.UnknownInstruction,
    };
}
