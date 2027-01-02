//! The ET-SoC-1 matrix product (`et_product.zig`) on the sw-sysemu emulator, against plain f64
//! math on the host.
//!
//! The launch image is the same ELF file the driver loads, at the driver base address. A
//! small boot image starts each hart the way the firmware does: stack of 4160 bytes a hart,
//! `a0` at the argument block, vector mask on. It catches the final `ecall` and writes the
//! return value of each hart to a table. The tests skip when `sys_emu` is not on `PATH`.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const kernel_mod = @import("../kernel.zig");
const product = @import("../et_product.zig");
const etsoc_elf = @import("../etsoc_elf.zig");

const Function = ir.function.Function;

pub const kernel_base: u64 = 0x8005801000;
const boot_base: u64 = 0x8000800000;
const data_base: u64 = 0x8006000000;
const stack_bytes: u64 = 4160;
const status_bytes: usize = 2048 * 16;
const guard: usize = 4096;
const sentinel: u8 = 0xA5;
const pending: u64 = 0x5A5A5A5A5A5A5A5A;

fn pcRel(w: *std.ArrayList(u32), a: std.mem.Allocator, rd: encode.Reg, target: usize) !void {
    const at = w.items.len * 4;
    const delta: i64 = @as(i64, @intCast(target)) - @as(i64, @intCast(at));
    const d: u32 = @bitCast(@as(i32, @intCast(delta)));
    const hi: u20 = @truncate((d +% 0x800) >> 12);
    const lo: i12 = @bitCast(@as(u12, @truncate(d)));
    try w.append(a, encode.auipc(rd, hi));
    try w.append(a, encode.addi(rd, rd, lo));
}

/// The boot image. Word 1100 onward is a table of four 64 bit values: stack top, argument
/// block, entry, status table.
fn bootImage(a: std.mem.Allocator, stack_top: u64, args: u64, entry: u64, status: u64) ![]u8 {
    const table_off: usize = 4400;
    var w: std.ArrayList(u32) = .empty;
    defer w.deinit(a);
    try w.append(a, encode.lui(.x6, 6));
    try w.append(a, encode.csrrs(.x0, 0x300, .x6));
    try pcRel(&w, a, .x5, 0x1000);
    try w.append(a, encode.csrrw(.x0, 0x305, .x5));
    try w.append(a, encode.mov_m_x(0, .x0, 0xFF));
    // Counter 3 counts cycles, as the card firmware sets it up.
    try w.append(a, encode.addi(.x6, .x0, 1));
    try w.append(a, encode.csrw(0x323, .x6));
    try w.append(a, encode.csrw(0xb03, .x0));
    try w.append(a, encode.csrrs(.x8, 0xcd0, .x0));
    try pcRel(&w, a, .x7, table_off);
    try w.append(a, encode.ld(.x2, .x7, 0));
    try w.append(a, encode.ld(.x10, .x7, 8));
    try w.append(a, encode.ld(.x5, .x7, 16));
    try w.append(a, encode.lui(.x6, 1));
    try w.append(a, encode.addi(.x6, .x6, 64));
    try w.append(a, encode.mul(.x6, .x6, .x8));
    try w.append(a, encode.sub(.x2, .x2, .x6));
    try w.append(a, encode.jalr(.x0, .x5, 0));
    while (w.items.len < 1024) try w.append(a, 0);
    // Trap handler, 4 KiB into the image.
    try w.append(a, encode.csrrs(.x8, 0xcd0, .x0));
    try w.append(a, encode.csrrs(.x5, 0x342, .x0));
    try w.append(a, encode.addi(.x6, .x5, -11));
    const bne1 = w.items.len;
    try w.append(a, 0);
    try w.append(a, encode.addi(.x6, .x10, -8));
    const bne2 = w.items.len;
    try w.append(a, 0);
    try pcRel(&w, a, .x28, table_off);
    try w.append(a, encode.ld(.x7, .x28, 24));
    try w.append(a, encode.slli(.x6, .x8, 4));
    try w.append(a, encode.add(.x7, .x7, .x6));
    try w.append(a, encode.sd(.x11, .x7, 8));
    try w.append(a, encode.addi(.x6, .x0, 1));
    try w.append(a, encode.sd(.x6, .x7, 0));
    const jmp = w.items.len;
    try w.append(a, 0);
    const fault = w.items.len;
    try pcRel(&w, a, .x28, table_off);
    try w.append(a, encode.ld(.x7, .x28, 24));
    try w.append(a, encode.slli(.x6, .x8, 4));
    try w.append(a, encode.add(.x7, .x7, .x6));
    try w.append(a, encode.csrrs(.x29, 0x341, .x0));
    try w.append(a, encode.slli(.x29, .x29, 8));
    try w.append(a, encode.add(.x5, .x5, .x29));
    try w.append(a, encode.sd(.x5, .x7, 8));
    try w.append(a, encode.addi(.x6, .x0, 2));
    try w.append(a, encode.sd(.x6, .x7, 0));
    const stop = w.items.len;
    try w.append(a, 0x10500073); // wfi
    try w.append(a, encode.jal(.x0, -4));
    w.items[bne1] = encode.bne(.x6, .x0, @intCast((fault - bne1) * 4));
    w.items[bne2] = encode.bne(.x6, .x0, @intCast((fault - bne2) * 4));
    w.items[jmp] = encode.jal(.x0, @intCast((stop - jmp) * 4));

    const bytes = try a.alloc(u8, table_off + 32);
    @memset(bytes, 0);
    for (w.items, 0..) |word, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], word, .little);
    std.mem.writeInt(u64, bytes[table_off..][0..8], stack_top, .little);
    std.mem.writeInt(u64, bytes[table_off + 8 ..][0..8], args, .little);
    std.mem.writeInt(u64, bytes[table_off + 16 ..][0..8], entry, .little);
    std.mem.writeInt(u64, bytes[table_off + 24 ..][0..8], status, .little);
    return bytes;
}

pub const Case = struct {
    outs: usize,
    ins: usize,
    rows: usize,
    shires: u32,
    minions: u32 = 32,
    threads: u32 = 2,
    /// Minions the emulator enables in each shire.
    emu_minions: u32 = 0xFFFF_FFFF,
    /// Extra elements between two rows of `x`.
    x_pad: usize = 0,
    /// Extra columns between two rows of `y`, after rounding to 16.
    y_pad: usize = 0,
    cfg: product.Config = .{},
    seed: u64 = 1,
    tweak: Tweak = .none,
};

pub const Tweak = enum { none, rows_zero, rows_many, x_stride_short, y_stride_odd, w_unaligned, y_unaligned, shires_zero, shires_many, minions_many, threads_three };

pub const Result = struct {
    /// Bytes of `y` including the padding between rows.
    y: []u8,
    /// Reference rows, f64.
    ref: []f64,
    /// Sum of absolute products for each result.
    mag: []f64,
    /// Return value of each hart, in hart order. `null` when a hart did not return.
    returned: []?i64,
    /// Whether the 4 KiB before and after each buffer kept its fill byte.
    guards_intact: bool,
    y_stride: usize,
    /// Instructions the emulator counted for hart 0, when it printed them.
    log: []u8,
    /// The timing records, 8 words for each hart.
    timing: []u64,

    pub fn deinit(r: Result, a: std.mem.Allocator) void {
        a.free(r.timing);
        a.free(r.y);
        a.free(r.ref);
        a.free(r.mag);
        a.free(r.returned);
        a.free(r.log);
    }
};

fn bf16ToF64(b: u16) f64 {
    const f: f32 = @bitCast(@as(u32, b) << 16);
    return f;
}

fn up(x: usize, n: usize) usize {
    return std.mem.alignForward(usize, x, n);
}

/// Returns `error.SkipZigTest` when `sys_emu` is missing.
pub fn run(io: std.Io, a: std.mem.Allocator, c: Case) !Result {
    var func = Function.init(a);
    defer func.deinit();
    try product.build(&func, c.cfg);
    var kernel = try kernel_mod.compileProgram(a, &func, kernel_mod.etsoc_abi);
    defer kernel.deinit(a);
    return runKernel(io, a, kernel, c);
}

pub fn runKernel(io: std.Io, a: std.mem.Allocator, kernel: kernel_mod.Kernel, c: Case) !Result {
    var prng = std.Random.DefaultPrng.init(c.seed);
    const rnd = prng.random();

    const wplain = try a.alloc(u16, c.outs * c.ins);
    defer a.free(wplain);
    for (wplain) |*v| {
        const f: f32 = (rnd.float(f32) * 2 - 1) * 4;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const xs = c.ins + c.x_pad;
    const ys = up(c.outs, 16) + c.y_pad;
    const xf = try a.alloc(f32, c.rows * xs);
    defer a.free(xf);
    for (xf) |*v| v.* = (rnd.float(f32) * 2 - 1) * 3;

    // Reference.
    const ref = try a.alloc(f64, c.rows * c.outs);
    errdefer a.free(ref);
    const mag = try a.alloc(f64, c.rows * c.outs);
    errdefer a.free(mag);
    for (0..c.rows) |r| for (0..c.outs) |o| {
        var s: f64 = 0;
        var m: f64 = 0;
        for (0..c.ins) |k| {
            const p = bf16ToF64(wplain[o * c.ins + k]) * @as(f64, xf[r * xs + k]);
            s += p;
            m += @abs(p);
        }
        ref[r * c.outs + o] = s;
        mag[r * c.outs + o] = m;
    };

    const wbytes = try a.alloc(u8, product.packedBytes(c.outs, c.ins));
    defer a.free(wbytes);
    if (c.cfg.stream) {
        product.packWeightsStream(wbytes, wplain, c.outs, c.ins, c.cfg.out_tile);
    } else {
        product.packWeights(wbytes, wplain, c.outs, c.ins);
    }

    // Data image: status table, arguments, then three buffers each between two guards.
    const status_off = 0;
    const args_off = status_bytes;
    const w_guard = args_off + 256;
    const w_off = w_guard + guard;
    const x_guard = up(w_off + wbytes.len, 4096) + guard;
    const x_off = x_guard + guard;
    const xbytes = c.rows * xs * 4;
    const y_guard = up(x_off + xbytes, 4096) + guard;
    const y_off = y_guard + guard;
    const ybytes = c.rows * ys * 4;
    const end = up(y_off + ybytes, 4096) + guard;
    const timing_off = end;
    const total = end + 2048 * 64;
    const data = try a.alloc(u8, total);
    defer a.free(data);
    @memset(data[0..end], sentinel);
    @memset(data[end..], 0);
    for (0..2048) |h| {
        std.mem.writeInt(u64, data[status_off + h * 16 ..][0..8], 0, .little);
        std.mem.writeInt(u64, data[status_off + h * 16 + 8 ..][0..8], pending, .little);
    }
    @memset(data[args_off..][0..256], 0);
    @memcpy(data[w_off..][0..wbytes.len], wbytes);
    @memcpy(data[x_off..][0..xbytes], std.mem.sliceAsBytes(xf));

    var args: product.Args = .{
        .w = data_base + w_off + (if (c.tweak == .w_unaligned) @as(u64, 4) else 0),
        .x = data_base + x_off,
        .y = data_base + y_off + (if (c.tweak == .y_unaligned) @as(u64, 4) else 0),
        .outs = c.outs,
        .ins = c.ins,
        .rows = c.rows,
        .strides = product.packPair(@intCast(xs), @intCast(ys)),
        .geometry = product.packPair(c.minions, c.threads),
        .timing = data_base + timing_off,
    };
    var grid: u32 = c.shires;
    switch (c.tweak) {
        .rows_zero => args.rows = 0,
        .rows_many => args.rows = 33,
        .x_stride_short => args.strides = product.packPair(@intCast(c.ins - 1), @intCast(ys)),
        .y_stride_odd => args.strides = product.packPair(@intCast(xs), @intCast(ys + 1)),
        .shires_zero => grid = 0,
        .shires_many => grid = 33,
        .minions_many => args.geometry = product.packPair(33, c.threads),
        .threads_three => args.geometry = product.packPair(c.minions, 3),
        else => {},
    }
    const ab = data[args_off..][0..256];
    const l = kernel.launch;
    const fields = [_]u64{ args.w, args.x, args.y, args.outs, args.ins, args.rows, args.strides, args.geometry, args.timing };
    std.debug.assert(l.params.len == 1);
    std.mem.writeInt(u64, ab[l.params[0].offset..][0..8], data_base + args_off + 128, .little);
    for (fields, 0..) |v, i| std.mem.writeInt(u64, ab[128 + i * 8 ..][0..8], v, .little);
    if (l.launch_shape) |shape| {
        std.mem.writeInt(u32, ab[shape.axisOffset(0)..][0..4], grid, .little);
        std.mem.writeInt(u32, ab[shape.axisOffset(1)..][0..4], 1, .little);
        std.mem.writeInt(u32, ab[shape.axisOffset(2)..][0..4], 1, .little);
    }

    // The y buffer and its guards start as sentinel bytes. The status table starts as "not
    // returned".
    const harts: u64 = @as(u64, @min(@max(grid, 1), 32)) * 64;
    const stack_top = data_base + total + harts * stack_bytes;
    const boot = try bootImage(a, stack_top, data_base + args_off, kernel_base, data_base + status_off);
    defer a.free(boot);
    const boot_elf = try etsoc_elf.write(a, boot, boot_base, boot_base);
    defer a.free(boot_elf);
    const data_elf = try etsoc_elf.write(a, data, data_base, data_base);
    defer a.free(data_elf);
    const kbytes = std.mem.sliceAsBytes(kernel.code);
    const kernel_elf = try etsoc_elf.write(a, kbytes, kernel_base, kernel_base);
    defer a.free(kernel_elf);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "boot.elf", .data = boot_elf });
    try tmp.dir.writeFile(io, .{ .sub_path = "data.elf", .data = data_elf });
    try tmp.dir.writeFile(io, .{ .sub_path = "kernel.elf", .data = kernel_elf });

    const shire_mask: u64 = if (grid >= 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(@max(grid, 1))) - 1;
    const sh = try std.fmt.allocPrint(a, "0x{x}", .{shire_mask});
    defer a.free(sh);
    const mn = try std.fmt.allocPrint(a, "0x{x}", .{c.emu_minions});
    defer a.free(mn);
    const reset = try std.fmt.allocPrint(a, "0x{x}", .{boot_base});
    defer a.free(reset);
    const dump_addr = try std.fmt.allocPrint(a, "0x{x}", .{data_base});
    defer a.free(dump_addr);
    const dump_size = try std.fmt.allocPrint(a, "{d}", .{total});
    defer a.free(dump_size);
    const argv = [_][]const u8{
        "sys_emu",    "-reset_pc", reset,        "-minions",    mn,
        "-shires",    sh,          "-elf_load",  "boot.elf",    "-elf_load",
        "data.elf",   "-elf_load", "kernel.elf", "-max_cycles", "2000000000",
        "-dump_addr", dump_addr,   "-dump_size", dump_size,     "-dump_file",
        "out.bin",
    };
    const result = std.process.run(a, io, .{ .argv = &argv, .cwd = .{ .dir = tmp.dir } }) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    a.free(result.stderr);
    const log = result.stdout;
    errdefer a.free(log);

    const dump = try tmp.dir.readFileAlloc(io, "out.bin", a, .limited(total + 1));
    defer a.free(dump);
    if (dump.len < total) return error.BackendFailed;

    const returned = try a.alloc(?i64, harts);
    errdefer a.free(returned);
    for (returned, 0..) |*r, h| {
        const flag = std.mem.readInt(u64, dump[status_off + h * 16 ..][0..8], .little);
        const v = std.mem.readInt(i64, dump[status_off + h * 16 + 8 ..][0..8], .little);
        r.* = if (flag == 1) v else null;
    }

    var intact = true;
    for ([_]usize{ w_guard, x_guard, y_guard }) |g0| {
        for (dump[g0..][0..guard]) |b| intact = intact and b == sentinel;
    }
    const w_end = w_off + wbytes.len;
    for (dump[w_end..][0 .. x_guard - w_end]) |b| intact = intact and b == sentinel;
    for (dump[end - guard ..][0..guard]) |b| intact = intact and b == sentinel;
    // The bytes of `x` and `w` themselves must stay as written.
    intact = intact and std.mem.eql(u8, dump[w_off..][0..wbytes.len], wbytes);
    intact = intact and std.mem.eql(u8, dump[x_off..][0..xbytes], std.mem.sliceAsBytes(xf));

    const y = try a.dupe(u8, dump[y_off..][0..ybytes]);
    const timing = try a.alloc(u64, 2048 * 8);
    errdefer a.free(timing);
    for (timing, 0..) |*t, i| t.* = std.mem.readInt(u64, dump[timing_off + i * 8 ..][0..8], .little);
    return .{ .timing = timing, .y = y, .ref = ref, .mag = mag, .returned = returned, .guards_intact = intact, .y_stride = ys, .log = log };
}

pub const tolerance: f64 = 1e-5;

/// Checks every result against the reference, and that the padding columns of `y` are
/// untouched. `outs` is the real width.
pub fn expectMatches(r: Result, rows: usize, outs: usize) !void {
    for (0..rows) |i| for (0..r.y_stride) |o| {
        const v: f32 = @bitCast(std.mem.readInt(u32, r.y[(i * r.y_stride + o) * 4 ..][0..4], .little));
        if (o < outs) {
            const want = r.ref[i * outs + o];
            const err = @abs(@as(f64, v) - want);
            if (!(err <= tolerance * r.mag[i * outs + o])) {
                std.debug.print("row {d} out {d}: got {d} want {d} err {e} mag {e}\n", .{ i, o, v, want, err, r.mag[i * outs + o] });
                return error.ResultMismatch;
            }
        } else {
            const bits = std.mem.readInt(u32, r.y[(i * r.y_stride + o) * 4 ..][0..4], .little);
            if (bits != 0xA5A5A5A5) return error.PaddingWritten;
        }
    };
}

fn allReturned(r: Result, active_harts: usize) !void {
    // Harts of enabled shires: every one of them has to have ended.
    var ended: usize = 0;
    for (r.returned) |h| {
        if (h != null) ended += 1;
    }
    try std.testing.expect(ended >= active_harts);
}

test "et-soc product: 32x32, 1 row, 1 shire" {
    const a = std.testing.allocator;
    const r = run(std.testing.io, a, .{ .outs = 32, .ins = 32, .rows = 1, .shires = 1 }) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    defer r.deinit(a);
    try expectMatches(r, 1, 32);
    try std.testing.expect(r.guards_intact);
    try allReturned(r, 64);
}

fn check(c: Case, active_harts: usize) !void {
    const a = std.testing.allocator;
    const r = run(std.testing.io, a, c) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    defer r.deinit(a);
    try expectMatches(r, c.rows, c.outs);
    try std.testing.expect(r.guards_intact);
    try allReturned(r, active_harts);
    for (r.returned) |h| if (h) |v| try std.testing.expectEqual(@as(i64, 0), v);
}

test "et-soc product: odd sizes 100x70 with 1 and 5 rows on two shires" {
    try check(.{ .outs = 100, .ins = 70, .rows = 1, .shires = 2, .x_pad = 3 }, 128);
    try check(.{ .outs = 100, .ins = 70, .rows = 5, .shires = 2, .x_pad = 3, .y_pad = 16 }, 128);
}

test "et-soc product: 384x3072 with 32 rows on 4 shires" {
    try check(.{ .outs = 384, .ins = 3072, .rows = 32, .shires = 4 }, 256);
}

test "et-soc product: 3072x384 with 5 rows on 8 shires" {
    try check(.{ .outs = 3072, .ins = 384, .rows = 5, .shires = 8, .threads = 1 }, 512);
}

test "et-soc product: one shire, one hart, 32 rows" {
    try check(.{ .outs = 48, .ins = 100, .rows = 32, .shires = 1, .minions = 1, .threads = 1, .emu_minions = 1 }, 1);
}

test "et-soc product: other tiles give the same answers" {
    try check(.{ .outs = 100, .ins = 70, .rows = 5, .shires = 1, .cfg = .{ .out_tile = 4, .row_tile = 1 } }, 64);
    try check(.{ .outs = 37, .ins = 21, .rows = 7, .shires = 1, .cfg = .{ .out_tile = 1, .row_tile = 4 } }, 64);
}

test "et-soc product: more harts than panels leaves the extra harts idle" {
    try check(.{ .outs = 16, .ins = 16, .rows = 3, .shires = 2 }, 128);
}

fn expectError(t: Tweak, code: i64) !void {
    const a = std.testing.allocator;
    const r = run(std.testing.io, a, .{ .outs = 32, .ins = 40, .rows = 2, .shires = 1, .tweak = t }) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    defer r.deinit(a);
    // Every hart of the shire ended, with the code, and no result byte changed.
    var n: usize = 0;
    for (r.returned[0..64]) |h| {
        try std.testing.expect(h != null);
        if (h.? == code) n += 1 else try std.testing.expectEqual(@as(i64, 0), h.?);
    }
    try std.testing.expect(n > 0);
    try std.testing.expect(r.guards_intact);
    for (r.y) |b| try std.testing.expectEqual(sentinel, b);
}

test "et-soc product: a wrong argument ends with an error code and writes nothing" {
    try expectError(.rows_zero, product.Status.shape);
    try expectError(.rows_many, product.Status.shape);
    try expectError(.x_stride_short, product.Status.stride);
    try expectError(.y_stride_odd, product.Status.alignment);
    try expectError(.w_unaligned, product.Status.alignment);
    try expectError(.y_unaligned, product.Status.alignment);
    try expectError(.shires_many, product.Status.geometry);
    try expectError(.minions_many, product.Status.geometry);
    try expectError(.threads_three, product.Status.geometry);
}

const sysemu = @import("etsoc_sysemu.zig");
const isel = @import("../isel.zig");
const mm = @import("vulcan-opt").microarch;

/// `out = reinterpret<v8f32>(load<v8i32>(a) + load<v8i32>(b))`, stored as f32 lanes.
fn buildReinterpretKernel(func: *Function) !void {
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v8i = try func.types.intern(.{ .vector = .{ .len = 8, .elem = i32_t } });
    const v8f = try func.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const pa = try func.appendBlockParam(b, ptr_t);
    const pb = try func.appendBlockParam(b, ptr_t);
    const po = try func.appendBlockParam(b, ptr_t);
    const va = try func.appendInst(b, v8i, .{ .load = .{ .ptr = pa } });
    const vb = try func.appendInst(b, v8i, .{ .load = .{ .ptr = pb } });
    const sum = try func.appendInst(b, v8i, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const f = try func.appendInst(b, v8f, .{ .unary = .{ .op = .reinterpret, .value = sum } });
    try func.appendStore(b, f, po);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
}

test "et-soc product: a vector reinterpret is a packed move and keeps the bits" {
    const a = std.testing.allocator;
    var func = Function.init(a);
    defer func.deinit();
    try buildReinterpretKernel(&func);
    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"et-soc"));
    defer a.free(code);
    const mask: u32 = 0xFE00707F;
    const want = encode.for_pi(.f0, .f0, .f0) & mask;
    var moves: usize = 0;
    for (code) |w| {
        if (w & mask == want) moves += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), moves);

    const av = [8]u32{ 1, 2, 0x7f800000, 0xffffffff, 5, 6, 0x3f800000, 0x80000000 };
    const bv = [8]u32{ 10, 20, 1, 1, 50, 60, 0x10000, 0x80000000 };
    const out = sysemu.runVpuKernelInt(std.testing.io, a, code, av, bv) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    for (0..8) |i| try std.testing.expectEqual(@as(i32, @bitCast(av[i] +% bv[i])), out[i]);
}

/// The emulator rounds of a run: the number in front of its last log line.
fn rounds(log: []const u8) !u64 {
    const end = std.mem.findLast(u8, log, ": INFO EMU: [SYS-EMU] Finishing emulation") orelse return error.NoRounds;
    var start = end;
    while (start > 0 and std.ascii.isDigit(log[start - 1])) start -= 1;
    return std.fmt.parseInt(u64, log[start..end], 10);
}

fn roundsOf(c: Case) !u64 {
    const a = std.testing.allocator;
    const r = run(std.testing.io, a, c) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    defer r.deinit(a);
    return rounds(r.log);
}

test "et-soc product: one hart spends about 25 instructions per output row and 16 columns" {
    const one: Case = .{ .outs = 16, .ins = 1600, .rows = 2, .shires = 1, .minions = 1, .threads = 1, .emu_minions = 1 };
    var longer = one;
    longer.ins = 3200;
    const short = try roundsOf(one);
    const long = try roundsOf(longer);
    // 100 more blocks of 16 columns for 16 output rows and 2 rows of x.
    const per_block = @as(f64, @floatFromInt(long - short)) / 100.0;
    try std.testing.expect(per_block > 300 and per_block < 500);
}

test "et-soc product: an odd number of outputs in the last panel writes no padding" {
    try check(.{ .outs = 37, .ins = 21, .rows = 3, .shires = 1 }, 64);
}

fn checkVariant(cfg: product.Config) !void {
    try check(.{ .outs = 100, .ins = 70, .rows = 5, .shires = 2, .cfg = cfg }, 128);
    try check(.{ .outs = 37, .ins = 21, .rows = 3, .shires = 1, .cfg = cfg }, 64);
    try check(.{ .outs = 64, .ins = 512, .rows = 32, .shires = 1, .cfg = cfg }, 64);
}

test "et-soc product: the stream layout gives the same answers" {
    try checkVariant(.{ .stream = true });
    try checkVariant(.{ .stream = true, .out_tile = 2, .row_tile = 4 });
    try checkVariant(.{ .stream = true, .out_tile = 1, .row_tile = 8 });
}

test "et-soc product: a prefetch of the next blocks changes no result" {
    try checkVariant(.{ .stream = true, .prefetch_level = 1 });
    try checkVariant(.{ .stream = true, .row_tile = 4, .prefetch_level = 0 });
}

test "et-soc product: timing records show every working hart from start to end" {
    const a = std.testing.allocator;
    const r = run(std.testing.io, a, .{ .outs = 100, .ins = 70, .rows = 5, .shires = 2, .cfg = .{ .timing = true } }) catch |e| switch (e) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return e,
    };
    defer r.deinit(a);
    try expectMatches(r, 5, 100);
    try std.testing.expect(r.guards_intact);
    var panels: u64 = 0;
    for (0..2 * 64) |h| {
        const rec = r.timing[h * 8 ..][0..8];
        panels += rec[3];
        if (rec[3] == 0) continue;
        try std.testing.expectEqual(product.timing_done, rec[6]);
        try std.testing.expect(rec[0] <= rec[1] and rec[1] < rec[2]);
        try std.testing.expect(rec[4] > rec[1] and rec[4] <= rec[2]);
        try std.testing.expect(rec[5] > rec[4] and rec[5] <= rec[2]);
    }
    try std.testing.expectEqual(@as(u64, 7), panels);
}

test "et-soc product: the counter read and the prefetch are instructions on this model" {
    const a = std.testing.allocator;
    var func = Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const out = try func.appendBlockParam(b, ptr_t);
    const t = try func.appendCall(b, i64_t, isel.et_cycle_counter, &.{});
    const n = try func.appendInst(b, i64_t, .{ .iconst = 0x1000 });
    const s = try func.appendInst(b, i64_t, .{ .iconst = 64 });
    _ = try func.appendCall(b, i64_t, isel.et_prefetch, &.{ n, s });
    try func.appendStore(b, t, out);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"et-soc"));
    defer a.free(code);
    var counter: usize = 0;
    var prefetch: usize = 0;
    var calls: usize = 0;
    for (code) |w| {
        if (w == encode.csrrs(.x10, 0xC03, .x0)) counter += 1;
        if (w == encode.csrw(0x81F, .x10)) prefetch += 1;
        if (w & 0xFFF == 0x0EF) calls += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), counter);
    try std.testing.expectEqual(@as(usize, 1), prefetch);
    try std.testing.expectEqual(@as(usize, 0), calls);
}
