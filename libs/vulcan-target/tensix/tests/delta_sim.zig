//! One tile that runs the lists of delta.zig in the model of tile.zig, with the exact arithmetic of the
//! matrix unit.

const std = @import("std");
const delta = @import("../delta.zig");
const hyper = @import("../hyper.zig");
const sim = @import("sim.zig");
const tile = @import("tile.zig");

pub const Timing = tile.Timing;

pub const options: delta.Options = .{
    .brisc = .{ .base = 0x1000, .limit = 0x9000, .stack_top = 0xffb0_2000 },
    .unpack = .{ .base = 0x11000, .limit = 0x19000, .stack_top = 0xffb0_1000 },
    .math = .{ .base = 0x19000, .limit = 0x21000, .stack_top = 0xffb0_1000 },
    .pack = .{ .base = 0x21000, .limit = 0x29000, .stack_top = 0xffb0_1000 },
    .args = 0x29000,
    .done = 0x2a000,
};

/// No program may pack below this.
const data_base = 0x2c000;

pub const Bench = struct {
    gpa: std.mem.Allocator,
    images: delta.Images,
    t: *tile.Tile,

    pub fn init(b: *Bench, gpa: std.mem.Allocator, timing: tile.Timing, seed: u64) !void {
        b.* = .{ .gpa = gpa, .images = try delta.build(gpa, options), .t = undefined };
        const im = b.images;
        // NCRISC has no program. Its place in the model gets the image of BRISC and never starts.
        const all: hyper.Images = .{ .ncrisc = im.brisc, .unpack = im.unpack, .math = im.math, .pack = im.pack, .brisc = im.brisc };
        const o: hyper.Options = .{ .ncrisc = options.brisc, .unpack = options.unpack, .math = options.math, .pack = options.pack, .brisc = options.brisc, .args = options.args, .done = options.done };
        b.t = try .init(gpa, all, o, 0, seed, timing);
        b.t.fine = true;
        b.t.outer = .{ .ctx = b, .tile = 0, .load = noLoad, .store = noStore, .watch = watch, .pack = landed };
    }

    pub fn deinit(b: *Bench) void {
        b.t.deinit();
        b.images.deinit(b.gpa);
    }

    fn noLoad(_: *anyopaque, _: usize, _: u8, _: u32) sim.Error!u32 {
        return error.CheckFailed;
    }

    fn noStore(_: *anyopaque, _: usize, _: u8, _: u32, _: u32) sim.Error!void {
        return error.CheckFailed;
    }

    fn watch(_: *anyopaque, _: usize, _: u8, address: u32) sim.Error!void {
        if (address >= options.args + @sizeOf(delta.Args) and address != options.done) return error.CheckFailed;
    }

    fn landed(_: *anyopaque, _: usize, address: u32, len: u32) sim.Error!void {
        if (address < data_base or address + len > sim.l1_size or address % 16 != 0) return error.CheckFailed;
    }

    /// Runs a list and gives the done word.
    pub fn run(b: *Bench, list: u32, limit: u32, max: u32) !u32 {
        const args: delta.Args = .{ .limit = limit, .list = list };
        @memcpy(b.t.l1[options.args..][0..@sizeOf(delta.Args)], std.mem.asBytes(&args));
        std.mem.writeInt(u32, b.t.l1[options.done..][0..4], 0, .little);
        for (&b.t.cpus, b.t.images, 0..) |*c, image, i| c.* = .{ .pc = image.entry, .done = i == 0 };
        const last = b.t.ticks + max;
        while (true) {
            const done = std.mem.readInt(u32, b.t.l1[options.done..][0..4], .little);
            if (done > 1) return done;
            var left = false;
            for (b.t.cpus) |c| left = left or !c.done;
            if (!left) break;
            if (b.t.ticks > last) return error.CheckFailed;
            try b.t.burst();
        }
        try b.t.settled();
        return std.mem.readInt(u32, b.t.l1[options.done..][0..4], .little);
    }

    pub fn put(b: *Bench, address: u32, bytes: []const u8) void {
        @memcpy(b.t.l1[address..][0..bytes.len], bytes);
    }
};
