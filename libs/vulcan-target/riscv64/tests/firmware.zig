//! Tests for `firmware.zig`: golden words, execution of images in `qemu-riscv32` at two bases and
//! every error. A test skips when qemu-riscv32 is not on PATH.

const std = @import("std");
const ir = @import("vulcan-ir");
const mm = @import("vulcan-opt").microarch;
const encode = @import("../encode.zig");
const link = @import("../link.zig");
const firmware = @import("../firmware.zig");
const run = @import("rv32_run.zig");

const Function = ir.function.Function;
const gpa = std.testing.allocator;

const blackhole = mm.modelFor(.@"tt-blackhole");

fn u32Type(f: *Function) !ir.types.Type {
    return f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
}

/// `fn (x) -> x * 3 + 1`.
fn buildStep(f: *Function) !void {
    const ty = try u32Type(f);
    const e = try f.appendBlock();
    const x = try f.appendBlockParam(e, ty);
    const m = try f.appendInst(e, ty, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = try f.appendInst(e, ty, .{ .iconst = 3 }) } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, ty, .add, m, 1)) });
}

/// `fn (p) -> p[0] + p[1]` over u32 words.
fn buildPair(f: *Function) !void {
    const ty = try u32Type(f);
    const ptr_t = try f.types.ptrGlobal();
    const e = try f.appendBlock();
    const p = try f.appendBlockParam(e, ptr_t);
    const l0 = try f.appendInst(e, ty, .{ .load = .{ .ptr = p } });
    const l1 = try f.appendInst(e, ty, .{ .load = .{ .ptr = try f.appendArithImm(e, ptr_t, .add, p, 4) } });
    f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = l0, .rhs = l1 } })) });
}

const pad = [_]u8{0x7b};
const tab4 = [_]u8{ 0x11, 0x22, 0x33, 0x84 };
const tab8 = [_]u8{ 0x01, 0x02, 0x03, 0x04, 0xf5, 0xe6, 0xd7, 0xc8 };
const ptrs = [_]u8{ 0, 0, 0, 0 };

/// Three functions in the order step, main, pair, so that main calls one backward and one forward,
/// and four data objects of alignment 1, 4, 4 and 8.
const Prog = struct {
    step: Function,
    main: Function,
    pair: Function,
    module: link.Module,

    fn init(self: *Prog) !void {
        self.step = Function.init(gpa);
        self.main = Function.init(gpa);
        self.pair = Function.init(gpa);
        self.module = .{ .model = blackhole };
        try buildStep(&self.step);
        try buildPair(&self.pair);
        const f = &self.main;
        const ty = try u32Type(f);
        const ptr_t = try f.types.ptrGlobal();
        const e = try f.appendBlock();
        const x = try f.appendBlockParam(e, ty);
        const a = try f.appendCall(e, ty, "step", &.{x});
        const b = try f.appendCall(e, ty, "pair", &.{try f.appendGlobalAddr(e, ptr_t, "tab8")});
        const x1 = try f.appendInst(e, ty, .{ .arith = .{ .op = .bit_xor, .lhs = a, .rhs = b } });
        const c = try f.appendInst(e, ty, .{ .load = .{ .ptr = try f.appendGlobalAddr(e, ptr_t, "tab4") } });
        const x2 = try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = x1, .rhs = c } });
        const q = try f.appendInst(e, ptr_t, .{ .load = .{ .ptr = try f.appendGlobalAddr(e, ptr_t, "ptrs") } });
        const d = try f.appendInst(e, ty, .{ .load = .{ .ptr = q } });
        f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = x2, .rhs = d } })) });
        try self.module.addFunction(gpa, "step", &self.step);
        try self.module.addFunction(gpa, "main", &self.main);
        try self.module.addFunction(gpa, "pair", &self.pair);
        try self.module.addData(gpa, "pad", &pad);
        try self.module.addData(gpa, "tab4", &tab4);
        try self.module.addDataRelocs(gpa, "ptrs", &ptrs, &.{.{ .off = 0, .symbol = "tab8" }});
        try self.module.addData(gpa, "tab8", &tab8);
    }

    fn deinit(self: *Prog) void {
        self.module.deinit(gpa);
        self.step.deinit();
        self.main.deinit();
        self.pair.deinit();
    }

    fn host(x: u32) u32 {
        const a = x *% 3 +% 1;
        const b = std.mem.readInt(u32, tab8[0..4], .little) +% std.mem.readInt(u32, tab8[4..8], .little);
        const c = std.mem.readInt(u32, &tab4, .little);
        const d = std.mem.readInt(u32, tab8[0..4], .little);
        return ((a ^ b) +% c) +% d;
    }
};

const arg_value: u32 = 0x1234_5670;

/// The options for an image at `base` whose scratch memory starts at `base + 0x10000`.
fn optionsAt(base: u32) firmware.Options {
    const s = base + 0x10000;
    return .{ .base = base, .limit = s, .stack_top = s + 0x2000, .args = arg_value, .done = s + 0x104 };
}

fn hi20(v: u32) u20 {
    return @truncate((v +% 0x800) >> 12);
}

fn lo12(v: u32) i12 {
    return @bitCast(@as(u12, @truncate(v)));
}

fn li(out: []u32, rd: encode.Reg, v: u32) void {
    out[0] = encode.lui(rd, hi20(v));
    out[1] = encode.addi(rd, rd, lo12(v));
}

const Seg = struct { addr: u32, bytes: []const u8, mem: usize };

/// A static ELF32 RISC-V executable with one RWX segment for each of `segs`.
fn elf32(allocator: std.mem.Allocator, segs: []const Seg, entry: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendNTimes(allocator, 0, 52 + 32 * segs.len);
    const offsets = try allocator.alloc(usize, segs.len);
    defer allocator.free(offsets);
    for (segs, offsets) |s, *off| {
        off.* = std.mem.alignForward(usize, out.items.len, 0x1000) + s.addr % 0x1000;
        try out.appendNTimes(allocator, 0, off.* + s.bytes.len - out.items.len);
        @memcpy(out.items[off.*..][0..s.bytes.len], s.bytes);
    }
    const le = std.mem.writeInt;
    const h = out.items;
    @memcpy(h[0..7], &[_]u8{ 0x7f, 'E', 'L', 'F', 1, 1, 1 });
    le(u16, h[16..18], 2, .little);
    le(u16, h[18..20], 243, .little);
    le(u32, h[20..24], 1, .little);
    le(u32, h[24..28], entry, .little);
    le(u32, h[28..32], 52, .little);
    le(u16, h[40..42], 52, .little);
    le(u16, h[42..44], 32, .little);
    le(u16, h[44..46], @intCast(segs.len), .little);
    for (segs, offsets, 0..) |s, off, i| {
        const ph = h[52 + 32 * i ..][0..32];
        le(u32, ph[0..4], 1, .little);
        le(u32, ph[4..8], @intCast(off), .little);
        le(u32, ph[8..12], s.addr, .little);
        le(u32, ph[12..16], s.addr, .little);
        le(u32, ph[16..20], @intCast(s.bytes.len), .little);
        le(u32, ph[20..24], @intCast(s.mem), .little);
        le(u32, ph[24..28], 7, .little);
        le(u32, ph[28..32], 0x1000, .little);
    }
    return out.toOwnedSlice(allocator);
}

/// Runs a copy of `image` in qemu and returns the word it stored at its done address. The endless
/// loop of the copy jumps to a stub that writes the done word to stdout and exits.
fn runImage(image: firmware.Image, options: firmware.Options) !u32 {
    const io = std.testing.io;
    const seg = image.segments[0];
    const scratch = options.limit;
    const bytes = try gpa.dupe(u8, seg.bytes);
    defer gpa.free(bytes);
    const loop = encode.jal(.x0, 0);
    const at = for (0..16) |i| {
        if (std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little) == loop) break i * 4;
    } else return error.NoLoop;
    const exit_at = scratch + 0x20;
    const jump = encode.jal(.x0, @intCast(@as(i64, exit_at) - @as(i64, seg.address) - @as(i64, @intCast(at))));
    std.mem.writeInt(u32, bytes[at..][0..4], jump, .little);

    var stub: [17]u32 = @splat(encode.addi(.x0, .x0, 0));
    li(stub[0..2], .x5, seg.address);
    stub[2] = encode.jalr(.x0, .x5, 0);
    li(stub[8..10], .x11, options.done.?);
    stub[10..17].* = .{
        encode.addi(.x10, .x0, 1),
        encode.addi(.x12, .x0, 4),
        encode.addi(.x17, .x0, 64),
        encode.ecall(),
        encode.addi(.x10, .x0, 0),
        encode.addi(.x17, .x0, 93),
        encode.ecall(),
    };
    var stub_bytes: [17 * 4]u8 = undefined;
    for (stub, 0..) |w, i| std.mem.writeInt(u32, stub_bytes[i * 4 ..][0..4], w, .little);

    const elf = try elf32(gpa, &.{
        .{ .addr = seg.address, .bytes = bytes, .mem = bytes.len },
        .{ .addr = scratch, .bytes = &stub_bytes, .mem = 0x2000 },
    }, scratch);
    defer gpa.free(elf);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "p.elf", .data = elf, .flags = .{ .permissions = .executable_file } });
    const result = std.process.run(gpa, io, .{
        .argv = &.{ "qemu-riscv32", "-cpu", run.cpu, "p.elf" },
        .cwd = .{ .dir = tmp.dir },
    }) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(result.stdout);
    defer gpa.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0 or result.stdout.len != 4) {
        std.debug.print("qemu-riscv32 failed: {any}\n{s}\n", .{ result.term, result.stderr });
        return error.BackendFailed;
    }
    return std.mem.readInt(u32, result.stdout[0..4], .little);
}

fn words(bytes: []const u8, out: []u32) void {
    for (out, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
}

test "firmware golden words for a function that returns 1" {
    var f = Function.init(gpa);
    defer f.deinit();
    {
        const ty = try u32Type(&f);
        const e = try f.appendBlock();
        _ = try f.appendBlockParam(e, ty);
        f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .iconst = 1 })) });
    }
    var module: link.Module = .{ .model = blackhole };
    defer module.deinit(gpa);
    try module.addFunction(gpa, "one", &f);
    const o: firmware.Options = .{ .base = 0x1000, .limit = 0x2000, .stack_top = 0x8000_1000, .args = 0x8000_0ff8, .done = 0x8000_0ffc };
    var image = try firmware.build(gpa, &module, "one", o);
    defer image.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0x1000), image.entry);
    try std.testing.expectEqual(@as(usize, 1), image.segments.len);
    try std.testing.expectEqual(@as(u32, 0x1000), image.segments[0].address);
    const want = [_]u32{
        0x80001137, // lui sp, 0x80001
        0x00010113, // addi sp, sp, 0
        0x80001537, // lui a0, 0x80001
        0xff850513, // addi a0, a0, -8
        0x00000097, // auipc ra, 0
        0x01c080e7, // jalr ra, 28(ra)
        0x0ff0000f, // fence iorw, iorw
        0x800012b7, // lui t0, 0x80001
        0xfea2ae23, // sw a0, -4(t0)
        0x0ff0000f, // fence iorw, iorw
        0x0000006f, // jal zero, 0
        0x00100293, // addi t0, zero, 1
        0x00028513, // addi a0, t0, 0
        0x00008067, // jalr zero, 0(ra)
    };
    var got: [want.len]u32 = undefined;
    try std.testing.expectEqual(want.len * 4, image.segments[0].bytes.len);
    words(image.segments[0].bytes, &got);
    try std.testing.expectEqualSlices(u32, &want, &got);

    var no_done = o;
    no_done.done = null;
    var short = try firmware.build(gpa, &module, "one", no_done);
    defer short.deinit(gpa);
    var got_short: [12]u32 = undefined;
    words(short.segments[0].bytes, &got_short);
    // The entry is two words closer, so only the call offset changes.
    var want_short = want[0..7].* ++ want[9..].*;
    want_short[5] = 0x014080e7; // jalr ra, 20(ra)
    try std.testing.expectEqualSlices(u32, &want_short, &got_short);
}

fn programAt(base: u32) !u32 {
    var p: Prog = undefined;
    try p.init();
    defer p.deinit();
    const o = optionsAt(base);
    var image = try firmware.build(gpa, &p.module, "main", o);
    defer image.deinit(gpa);
    const got = try runImage(image, o);
    try std.testing.expectEqual(Prog.host(arg_value), got);
    return got;
}

test "firmware image of three functions and data runs at a low and a high base" {
    _ = try programAt(0x40000);
    _ = try programAt(0x8000_0000);
}

test "firmware image keeps its code at both bases and moves only absolute words" {
    var p: Prog = undefined;
    try p.init();
    defer p.deinit();
    const bases = [_]u32{ 0x40000, 0x8000_0000 };
    var images: [2]firmware.Image = undefined;
    for (bases, &images) |b, *im| im.* = try firmware.build(gpa, &p.module, "main", optionsAt(b));
    defer for (&images) |*im| im.deinit(gpa);
    const a = images[0].segments[0].bytes;
    const b = images[1].segments[0].bytes;
    try std.testing.expectEqual(a.len, b.len);
    const start = 11 * 4;
    try std.testing.expect(!std.mem.eql(u8, a[0..start], b[0..start]));
    const ptr_at = a.len - 16;
    try std.testing.expectEqualSlices(u8, a[start..ptr_at], b[start..ptr_at]);
    try std.testing.expectEqualSlices(u8, a[ptr_at + 4 ..], b[ptr_at + 4 ..]);
    for (bases, images) |base, im| {
        const target = std.mem.readInt(u32, im.segments[0].bytes[ptr_at..][0..4], .little);
        try std.testing.expectEqual(base + @as(u32, @intCast(a.len)) - 8, target);
        try std.testing.expectEqual(@as(u32, 0), target % 8);
    }
}

/// `fen` ignores the result of `rv_fence`, `fen2` returns it plus the argument and `back` returns
/// the word `rv_read_back` loads from `tab4` plus the argument.
const Helpers = struct {
    fen: Function,
    fen2: Function,
    back: Function,
    own: Function,
    module: link.Module,

    fn init(self: *Helpers, with_own: bool) !void {
        self.fen = Function.init(gpa);
        self.fen2 = Function.init(gpa);
        self.back = Function.init(gpa);
        self.own = Function.init(gpa);
        self.module = .{ .model = blackhole };
        {
            const f = &self.fen;
            const ty = try u32Type(f);
            const e = try f.appendBlock();
            const x = try f.appendBlockParam(e, ty);
            _ = try f.appendCall(e, ty, "rv_fence", &.{});
            f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendArithImm(e, ty, .add, x, 5)) });
        }
        {
            const f = &self.fen2;
            const ty = try u32Type(f);
            const e = try f.appendBlock();
            const x = try f.appendBlockParam(e, ty);
            const r = try f.appendCall(e, ty, "rv_fence", &.{});
            f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = r, .rhs = x } })) });
        }
        {
            const f = &self.back;
            const ty = try u32Type(f);
            const ptr_t = try f.types.ptrGlobal();
            const e = try f.appendBlock();
            const x = try f.appendBlockParam(e, ty);
            const r = try f.appendCall(e, ty, "rv_read_back", &.{try f.appendGlobalAddr(e, ptr_t, "tab4")});
            f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .arith = .{ .op = .add, .lhs = r, .rhs = x } })) });
        }
        {
            const f = &self.own;
            const ty = try u32Type(f);
            const e = try f.appendBlock();
            f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendInst(e, ty, .{ .iconst = 0x77 })) });
        }
        try self.module.addFunction(gpa, "fen", &self.fen);
        try self.module.addFunction(gpa, "fen2", &self.fen2);
        try self.module.addFunction(gpa, "back", &self.back);
        if (with_own) try self.module.addFunction(gpa, "rv_fence", &self.own);
        try self.module.addData(gpa, "tab4", &tab4);
    }

    fn deinit(self: *Helpers) void {
        self.module.deinit(gpa);
        self.fen.deinit();
        self.fen2.deinit();
        self.back.deinit();
        self.own.deinit();
    }
};

fn helperResult(h: *Helpers, entry: []const u8) !u32 {
    const o = optionsAt(0x40000);
    var image = try firmware.build(gpa, &h.module, entry, o);
    defer image.deinit(gpa);
    return runImage(image, o);
}

fn countPair(bytes: []const u8, a: u32, b: u32) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i + 8 <= bytes.len) : (i += 4) {
        if (std.mem.readInt(u32, bytes[i..][0..4], .little) == a and std.mem.readInt(u32, bytes[i + 4 ..][0..4], .little) == b) n += 1;
    }
    return n;
}

const fence_ret = [2]u32{ encode.fence(), encode.jalr(.x0, .x1, 0) };
const read_back = [2]u32{ encode.lw(.x10, .x10, 0), encode.and_(.x0, .x0, .x10) };

test "firmware helpers rv_fence and rv_read_back run" {
    var h: Helpers = undefined;
    try h.init(false);
    defer h.deinit();
    var image = try firmware.build(gpa, &h.module, "back", optionsAt(0x40000));
    defer image.deinit(gpa);
    const bytes = image.segments[0].bytes;
    try std.testing.expectEqual(@as(usize, 1), countPair(bytes, fence_ret[0], fence_ret[1]));
    try std.testing.expectEqual(@as(usize, 1), countPair(bytes, read_back[0], read_back[1]));
    try std.testing.expectEqual(std.mem.readInt(u32, &tab4, .little) +% arg_value, try helperResult(&h, "back"));
    try std.testing.expectEqual(arg_value +% 5, try helperResult(&h, "fen"));
}

test "firmware keeps a rv_fence that the module defines" {
    var h: Helpers = undefined;
    try h.init(true);
    defer h.deinit();
    try std.testing.expectEqual(0x77 +% arg_value, try helperResult(&h, "fen2"));
    var image = try firmware.build(gpa, &h.module, "fen", optionsAt(0x40000));
    defer image.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), countPair(image.segments[0].bytes, fence_ret[0], fence_ret[1]));
}

test "firmware image has no word that only RV64 has" {
    var h: Helpers = undefined;
    try h.init(false);
    defer h.deinit();
    var image = try firmware.build(gpa, &h.module, "back", optionsAt(0x40000));
    defer image.deinit(gpa);
    const bytes = image.segments[0].bytes;
    // The last 4 bytes hold the data object.
    const all = try gpa.alloc(u32, (bytes.len - 4) / 4);
    defer gpa.free(all);
    words(bytes, all);
    try run.checkWords(all);
}

fn expectBuild(want: anyerror, module: *const link.Module, entry: []const u8, o: firmware.Options) !void {
    if (firmware.build(gpa, module, entry, o)) |image| {
        var im = image;
        im.deinit(gpa);
        return error.NoError;
    } else |e| try std.testing.expectEqual(want, e);
}

const good: firmware.Options = .{ .base = 0x1000, .limit = 0x2000, .stack_top = 0x1800, .args = 0x1900, .done = 0x1904 };

fn buildRet(f: *Function, params: usize, bits: u8, results: u8) !void {
    const ty = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = bits } });
    const e = try f.appendBlock();
    var x: ?ir.function.Value = null;
    for (0..params) |_| x = try f.appendBlockParam(e, ty);
    const one = try f.appendInst(e, ty, .{ .iconst = 1 });
    f.setTerminator(e, .{ .ret = if (results == 0) ir.function.Ret.none() else ir.function.Ret.one(x orelse one) });
}

test "firmware refuses a module without a model and a 64 bit model" {
    var f = Function.init(gpa);
    defer f.deinit();
    try buildRet(&f, 1, 32, 1);
    var module: link.Module = .{};
    defer module.deinit(gpa);
    try module.addFunction(gpa, "f", &f);
    try expectBuild(error.NoModel, &module, "f", good);
    module.model = mm.modelFor(.@"river-rc1.ma");
    try expectBuild(error.Rv64Model, &module, "f", good);
}

test "firmware refuses an entry that is missing or has a wrong signature" {
    var ok = Function.init(gpa);
    defer ok.deinit();
    try buildRet(&ok, 1, 32, 1);
    var two = Function.init(gpa);
    defer two.deinit();
    try buildRet(&two, 2, 32, 1);
    var none = Function.init(gpa);
    defer none.deinit();
    try buildRet(&none, 0, 32, 1);
    var wide = Function.init(gpa);
    defer wide.deinit();
    try buildRet(&wide, 1, 64, 1);
    var small = Function.init(gpa);
    defer small.deinit();
    try buildRet(&small, 1, 8, 1);
    var void_ret = Function.init(gpa);
    defer void_ret.deinit();
    try buildRet(&void_ret, 1, 32, 0);
    var module: link.Module = .{ .model = blackhole };
    defer module.deinit(gpa);
    try module.addFunction(gpa, "ok", &ok);
    try module.addFunction(gpa, "two", &two);
    try module.addFunction(gpa, "none", &none);
    try module.addFunction(gpa, "wide", &wide);
    try module.addFunction(gpa, "small", &small);
    try module.addFunction(gpa, "void", &void_ret);
    try expectBuild(error.EntryNotFound, &module, "missing", good);
    for ([_][]const u8{ "two", "none", "wide", "small", "void" }) |name| try expectBuild(error.BadEntrySignature, &module, name, good);
}

test "firmware refuses an unresolved name and writable data" {
    var f = Function.init(gpa);
    defer f.deinit();
    {
        const ty = try u32Type(&f);
        const e = try f.appendBlock();
        const x = try f.appendBlockParam(e, ty);
        f.setTerminator(e, .{ .ret = ir.function.Ret.one(try f.appendCall(e, ty, "missing", &.{x})) });
    }
    var g = Function.init(gpa);
    defer g.deinit();
    try buildRet(&g, 1, 32, 1);
    var module: link.Module = .{ .model = blackhole };
    defer module.deinit(gpa);
    try module.addFunction(gpa, "f", &f);
    try expectBuild(error.UnresolvedSymbol, &module, "f", good);

    const cases = [_]struct { err: anyerror, kind: enum { data, zero_data, bss } }{
        .{ .err = error.WritableData, .kind = .data },
        .{ .err = error.ZeroedData, .kind = .zero_data },
        .{ .err = error.ZeroedData, .kind = .bss },
    };
    for (cases) |c| {
        var m: link.Module = .{ .model = blackhole };
        defer m.deinit(gpa);
        try m.addFunction(gpa, "g", &g);
        switch (c.kind) {
            .data => try m.addWritable(gpa, "w", &.{ 1, 0, 0, 0 }),
            .zero_data => try m.addWritable(gpa, "w", &.{ 0, 0, 0, 0 }),
            .bss => try m.addBss(gpa, "w", 16),
        }
        try expectBuild(c.err, &m, "g", good);
    }
}

test "firmware refuses a large image and bad addresses" {
    var f = Function.init(gpa);
    defer f.deinit();
    try buildRet(&f, 1, 32, 1);
    var module: link.Module = .{ .model = blackhole };
    defer module.deinit(gpa);
    try module.addFunction(gpa, "f", &f);
    var o = good;
    var fitted = try firmware.build(gpa, &module, "f", o);
    const size: u32 = @intCast(fitted.segments[0].bytes.len);
    fitted.deinit(gpa);
    o.limit = o.base + size - 1;
    try expectBuild(error.ImageTooLarge, &module, "f", o);
    o.limit = o.base + size;
    var image = try firmware.build(gpa, &module, "f", o);
    image.deinit(gpa);

    o = good;
    o.base = 0x1002;
    try expectBuild(error.MisalignedBase, &module, "f", o);
    o = good;
    o.stack_top = 0x1808;
    try expectBuild(error.MisalignedStack, &module, "f", o);
    o = good;
    o.args = 0x1902;
    try expectBuild(error.MisalignedArgs, &module, "f", o);
    o = good;
    o.done = 0x1906;
    try expectBuild(error.MisalignedDone, &module, "f", o);
    o = good;
    o.base = 0x1c;
    try expectBuild(error.ReservedAddress, &module, "f", o);
    o.base = 0;
    try expectBuild(error.ReservedAddress, &module, "f", o);
    o.base = 0x20;
    var at_edge = try firmware.build(gpa, &module, "f", o);
    at_edge.deinit(gpa);
}
