//! Writes the ET-SoC-1 product kernels and three cases for a run on a card: one ELF for each
//! variant, the packed weights for each layout, the inputs, the expected results, and a text
//! file with the launch facts.
//! Usage: etsoc-product-package <output directory>

const std = @import("std");
const target = @import("vulcan-target");
const ir = @import("vulcan-ir");

const rv = target.riscv64;
const product = rv.et_product;

const Spec = struct { name: []const u8, outs: usize, ins: usize, rows: usize, shires: u32 };
const specs = [_]Spec{
    .{ .name = "case_32x32_1row_1shire", .outs = 32, .ins = 32, .rows = 1, .shires = 1 },
    .{ .name = "case_384x3072_5rows_32shires", .outs = 384, .ins = 3072, .rows = 5, .shires = 32 },
    .{ .name = "case_3072x384_32rows_32shires", .outs = 3072, .ins = 384, .rows = 32, .shires = 32 },
};

/// Layout 0 is the block layout, layouts 1 and 2 the stream layout for 1 and 2 rows a group.
const Variant = struct { name: []const u8, cfg: product.Config, layout: u2 };
const variants = [_]Variant{
    .{ .name = "base", .cfg = .{ .timing = true }, .layout = 0 },
    .{ .name = "s2r2", .cfg = .{ .timing = true, .stream = true }, .layout = 2 },
    .{ .name = "s2r4", .cfg = .{ .timing = true, .stream = true, .row_tile = 4 }, .layout = 2 },
    .{ .name = "s1r8", .cfg = .{ .timing = true, .stream = true, .out_tile = 1, .row_tile = 8 }, .layout = 1 },
    .{ .name = "s2r2p1", .cfg = .{ .timing = true, .stream = true, .prefetch_level = 1 }, .layout = 2 },
    .{ .name = "s2r4p0", .cfg = .{ .timing = true, .stream = true, .row_tile = 4, .prefetch_level = 0 }, .layout = 2 },
};
const layout_files = [_][]const u8{ "w_block.bin", "w_stream1.bin", "w_stream2.bin" };

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const out_path = args.next() orelse return error.MissingOutputDirectory;
    try std.Io.Dir.cwd().createDirPath(io, out_path);
    var root = try std.Io.Dir.cwd().openDir(io, out_path, .{});
    defer root.close(io);

    const base: u64 = 0x8005801000;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (variants) |v| {
        var func = ir.function.Function.init(a);
        defer func.deinit();
        try product.build(&func, v.cfg);
        var kernel = try rv.kernel.compileProgram(a, &func, rv.kernel.etsoc_abi);
        defer kernel.deinit(a);
        const elf = try rv.etsoc_elf.write(a, std.mem.sliceAsBytes(kernel.code), base, base);
        defer a.free(elf);
        const file = try std.fmt.allocPrint(a, "product_{s}.elf", .{v.name});
        defer a.free(file);
        try root.writeFile(io, .{ .sub_path = file, .data = elf });
        const listing = try rv.disasm.format(a, kernel.code);
        defer a.free(listing);
        const lfile = try std.fmt.allocPrint(a, "product_{s}.disasm.txt", .{v.name});
        defer a.free(lfile);
        try root.writeFile(io, .{ .sub_path = lfile, .data = listing });
        try put(a, &text, "{s}: {s}, {d} bytes, {d} words, weights {s}, out_tile {d}, row_tile {d}, prefetch level {d}\n", .{ v.name, file, elf.len, kernel.code.len, layout_files[v.layout], v.cfg.out_tile, v.cfg.row_tile, v.cfg.prefetch_level });
    }
    try put(a, &text, "{s}", .{
        \\entry 0x8005801000, one PT_LOAD. Every variant takes a launch block of 16 bytes: the address of
        \\the argument structure (u64), then the grid words (u32 x = number of shires, 1, 1).
        \\argument structure, 72 bytes, 8 byte aligned, little endian u64 fields:
        \\  0 w (device address of packed weights)
        \\  8 x (device address, f32 rows)
        \\ 16 y (device address, f32 rows)
        \\ 24 outs
        \\ 32 ins
        \\ 40 rows
        \\ 48 strides: low 32 bits x_stride, high 32 bits y_stride (elements, multiple of 16)
        \\ 56 geometry: low 32 bits minions (1..32), high 32 bits threads (1..2)
        \\ 64 timing: device address of 64 bytes for each hart, zero filled before the launch, 4096 bytes for each shire
        \\launch: shire mask = (1 << shires) - 1. Every hart of every shire runs the kernel.
        \\returns: 0 ok, -1 shape, -2 stride, -3 alignment, -4 geometry.
        \\writes: y[r * y_stride + o] for r < rows, o < outs, and the timing records. Nothing else.
        \\alignment: w, y and timing 64 bytes, x 4 bytes, y_stride a multiple of 16.
        \\timing record of hart h in shire s at timing + (s * 64 + h) * 64, u64 words, counter hpmcounter3:
        \\  0 entry, 1 after the plan, 2 end of the panels, 3 panels of the hart (0 is idle and the record is empty),
        \\  4 end of row group 0 of the first panel, 5 end of row group 1 of the first panel, 6 done marker 0x7a7a
        \\
    });
    try root.writeFile(io, .{ .sub_path = "product.txt", .data = text.items });

    for (specs) |s| {
        try root.createDirPath(io, s.name);
        var dir = try root.openDir(io, s.name, .{});
        defer dir.close(io);
        var prng = std.Random.DefaultPrng.init(7);
        const rnd = prng.random();
        const wp = try a.alloc(u16, s.outs * s.ins);
        defer a.free(wp);
        for (wp) |*v| {
            const f: f32 = (rnd.float(f32) * 2 - 1) * 4;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const xs = s.ins;
        const x = try a.alloc(f32, s.rows * xs);
        defer a.free(x);
        for (x) |*v| v.* = (rnd.float(f32) * 2 - 1) * 3;
        const packed_w = try a.alloc(u8, product.packedBytes(s.outs, s.ins));
        defer a.free(packed_w);
        product.packWeights(packed_w, wp, s.outs, s.ins);
        try dir.writeFile(io, .{ .sub_path = layout_files[0], .data = packed_w });
        product.packWeightsStream(packed_w, wp, s.outs, s.ins, 1);
        try dir.writeFile(io, .{ .sub_path = layout_files[1], .data = packed_w });
        product.packWeightsStream(packed_w, wp, s.outs, s.ins, 2);
        try dir.writeFile(io, .{ .sub_path = layout_files[2], .data = packed_w });
        const ys = std.mem.alignForward(usize, s.outs, 16);
        const want = try a.alloc(f32, s.rows * ys);
        defer a.free(want);
        const mag = try a.alloc(f64, s.rows * ys);
        defer a.free(mag);
        @memset(want, 0);
        @memset(mag, 0);
        for (0..s.rows) |r| for (0..s.outs) |o| {
            var sum: f64 = 0;
            var m: f64 = 0;
            for (0..s.ins) |k| {
                const wf: f32 = @bitCast(@as(u32, wp[o * s.ins + k]) << 16);
                const p = @as(f64, wf) * @as(f64, x[r * xs + k]);
                sum += p;
                m += @abs(p);
            }
            want[r * ys + o] = @floatCast(sum);
            mag[r * ys + o] = m;
        };
        try dir.writeFile(io, .{ .sub_path = "x.bin", .data = std.mem.sliceAsBytes(x) });
        try dir.writeFile(io, .{ .sub_path = "y_expected.bin", .data = std.mem.sliceAsBytes(want) });
        try dir.writeFile(io, .{ .sub_path = "y_abs_products.f64", .data = std.mem.sliceAsBytes(mag) });
        var d: std.ArrayList(u8) = .empty;
        defer d.deinit(a);
        try put(a, &d, "outs {d}\nins {d}\nrows {d}\nx_stride {d}\ny_stride {d}\nstrides_word 0x{x}\ngeometry_word 0x{x}\nshires {d}\nshire_mask 0x{x}\n", .{ s.outs, s.ins, s.rows, xs, ys, product.packPair(@intCast(xs), @intCast(ys)), product.packPair(32, 2), s.shires, (@as(u64, 1) << @intCast(s.shires)) - 1 });
        try put(a, &d, "w_block.bin, w_stream1.bin, w_stream2.bin: {d} bytes each, the same weights in three layouts, 64 byte aligned on the card\n", .{packed_w.len});
        try put(a, &d, "x.bin {d} bytes, 4 byte aligned\n", .{s.rows * xs * 4});
        try put(a, &d, "y: {d} bytes, 64 byte aligned, fill with 0xA5, the kernel writes the first {d} floats of each of {d} rows of {d} floats\n", .{ s.rows * ys * 4, s.outs, s.rows, ys });
        try put(a, &d, "timing: {d} bytes zero filled\n", .{s.shires * 4096});
        try put(a, &d, "check: |y - y_expected| <= 1e-5 * y_abs_products, per result\n", .{});
        try dir.writeFile(io, .{ .sub_path = "case.txt", .data = d.items });
    }
}

fn put(a: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const s = try std.fmt.allocPrint(a, fmt, args);
    defer a.free(s);
    try list.appendSlice(a, s);
}
