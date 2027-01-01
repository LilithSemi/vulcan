//! Runs RV32IM code for the ilp32 ABI in `qemu-riscv32`, with a CPU that has only M, Zba and Zbb.
//! A batch holds many functions and many calls. One entry stub makes every call, stores each a0 in
//! a result table and writes the table to stdout. A test skips when qemu-riscv32 is not on PATH.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("../encode.zig");
const isel = @import("../isel.zig");
const link = @import("../link.zig");
const schedule = @import("../schedule.zig");

const Function = ir.function.Function;
const Reg = encode.Reg;

pub const caps: isel.ModelCaps = .{ .xlen = 32 };

const base: u32 = 0x10000;
const data: u32 = 0x200000;
/// The middle of a 64 KiB buffer that a test may read and write with offsets of either sign.
pub const buffer: u32 = data + 0x18000;
const header_size = 84;
const callee_saved = [_]Reg{ .x9, .x18, .x19, .x20, .x21, .x22, .x23, .x24, .x25, .x26, .x27 };

pub const cpu = "rv32i,m=true,zba=true,zbb=true";

pub const Ty = enum {
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    bool,

    pub const ints = [_]Ty{ .i8, .u8, .i16, .u16, .i32, .u32 };
    pub const all = ints ++ [_]Ty{.bool};

    pub fn bits(t: Ty) u6 {
        return switch (t) {
            .bool => 1,
            .i8, .u8 => 8,
            .i16, .u16 => 16,
            .i32, .u32 => 32,
        };
    }

    pub fn signed(t: Ty) bool {
        return switch (t) {
            .i8, .i16, .i32 => true,
            else => false,
        };
    }

    pub fn ir(t: Ty, func: *Function) !@import("vulcan-ir").types.Type {
        if (t == .bool) return func.types.intern(.bool);
        return func.types.intern(.{ .int = .{ .signedness = if (t.signed()) .signed else .unsigned, .bits = t.bits() } });
    }

    /// The value `v` wrapped to this type, as the signed or unsigned 64 bit number it denotes.
    pub fn wrap(t: Ty, v: i64) i64 {
        const b: u6 = t.bits();
        const low: u64 = @as(u64, @bitCast(v)) & ((@as(u64, 1) << b) - 1);
        if (!t.signed()) return @intCast(low);
        const sign: u64 = @as(u64, 1) << (b - 1);
        return @bitCast(if (low & sign != 0) low | ~((@as(u64, 1) << b) - 1) else low);
    }

    /// The register image of a value of this type, as ilp32 passes and returns it.
    pub fn reg(t: Ty, v: i64) u32 {
        return @truncate(@as(u64, @bitCast(t.wrap(v))));
    }
};

/// The reason an RV32IM function must not hold this word, or null when it may.
pub fn forbidden(word: u32) ?[]const u8 {
    if (word & 3 != 3) return "compressed";
    const funct3 = (word >> 12) & 7;
    return switch (word & 0x7f) {
        0x37, 0x17, 0x6f, 0x33, 0x0f => null,
        0x67 => if (funct3 == 0) null else "jalr",
        0x63 => if (funct3 == 2 or funct3 == 3) "branch" else null,
        0x03 => switch (funct3) {
            0, 1, 2, 4, 5 => null,
            3 => "ld",
            6 => "lwu",
            else => "load",
        },
        0x23 => switch (funct3) {
            0, 1, 2 => null,
            3 => "sd",
            else => "store",
        },
        0x13 => if ((funct3 == 1 or funct3 == 5) and (word >> 25) & 1 != 0) "shift above 31" else null,
        0x1b => "op-imm-32",
        0x3b => "op-32",
        else => "opcode",
    };
}

pub fn checkWords(words: []const u32) error{Rv64Instruction}!void {
    for (words) |w| if (forbidden(w)) |why| {
        std.debug.print("word 0x{x:0>8}: {s}\n", .{ w, why });
        return error.Rv64Instruction;
    };
}

/// Wraps `code` as a static ELF32 executable for RISC-V, one RWX segment. The segment is larger
/// than the file so that the result table and the scratch buffer sit in zeroed memory.
pub fn elf32(allocator: std.mem.Allocator, code: []const u8, entry: u32, mem_size: u32) std.mem.Allocator.Error![]u8 {
    const out = try allocator.alloc(u8, header_size + code.len);
    @memset(out[0..header_size], 0);
    const le = std.mem.writeInt;
    @memcpy(out[0..7], &[_]u8{ 0x7f, 'E', 'L', 'F', 1, 1, 1 });
    le(u16, out[16..18], 2, .little); // ET_EXEC
    le(u16, out[18..20], 243, .little); // EM_RISCV
    le(u32, out[20..24], 1, .little);
    le(u32, out[24..28], entry, .little);
    le(u32, out[28..32], 52, .little); // program header offset
    le(u32, out[36..40], 0, .little); // flags
    le(u16, out[40..42], 52, .little);
    le(u16, out[42..44], 32, .little);
    le(u16, out[44..46], 1, .little);
    const ph = out[52..84];
    le(u32, ph[0..4], 1, .little); // PT_LOAD
    le(u32, ph[4..8], 0, .little);
    le(u32, ph[8..12], base, .little);
    le(u32, ph[12..16], base, .little);
    le(u32, ph[16..20], @intCast(out.len), .little);
    le(u32, ph[20..24], mem_size, .little);
    le(u32, ph[24..28], 7, .little);
    le(u32, ph[28..32], 0x1000, .little);
    @memcpy(out[header_size..], code);
    return out;
}

fn li(w: *std.ArrayList(u32), allocator: std.mem.Allocator, rd: Reg, v: u32) !void {
    const s: i32 = @bitCast(v);
    if (s >= -2048 and s <= 2047) return w.append(allocator, encode.addi(rd, .x0, @intCast(s)));
    try w.append(allocator, encode.lui(rd, @truncate((v +% 0x800) >> 12)));
    const lo: i12 = @bitCast(@as(u12, @truncate(v)));
    if (lo != 0) try w.append(allocator, encode.addi(rd, rd, lo));
}

fn sentinel(i: usize) u32 {
    return 0x5a5a_0001 *% @as(u32, @intCast(i + 3));
}

fn argReg(i: usize) Reg {
    return @fromBackingInt(@intCast(@as(u5, @intCast(10 + i))));
}

pub const Batch = struct {
    allocator: std.mem.Allocator,
    words: std.ArrayList(u32) = .empty,
    calls: std.ArrayList(Call) = .empty,
    args: std.ArrayList(u32) = .empty,
    wants: std.ArrayList(Want) = .empty,
    arena: std.heap.ArenaAllocator,

    const Call = struct { entry: usize, at: usize, len: usize };
    const Want = struct { call: usize, value: u32, tag: []const u8 };

    pub fn init(allocator: std.mem.Allocator) Batch {
        return .{ .allocator = allocator, .arena = .init(allocator) };
    }

    pub fn deinit(self: *Batch) void {
        self.words.deinit(self.allocator);
        self.calls.deinit(self.allocator);
        self.args.deinit(self.allocator);
        self.wants.deinit(self.allocator);
        self.arena.deinit();
    }

    /// Compiles `func` for RV32 with the same passes the RV64 tests use. The caller owns the words.
    pub fn compile(self: *Batch, func: *Function) ![]u32 {
        try ir.legalize.legalize(self.allocator, func);
        try isel.splitCriticalEdges(self.allocator, func);
        try schedule.scheduleFunction(self.allocator, func);
        var compiled = try isel.compileFunction(self.allocator, func, caps);
        defer compiled.deinit(self.allocator);
        std.debug.assert(compiled.relocs.len == 0);
        return self.allocator.dupe(u32, compiled.code);
    }

    /// Compiles `func` and adds it. The result is the word index to call.
    pub fn addFunc(self: *Batch, func: *Function) !usize {
        const code = try self.compile(func);
        defer self.allocator.free(code);
        return self.addWords(code);
    }

    /// A name for failure messages, kept until the batch ends.
    pub fn tagf(self: *Batch, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(self.arena.allocator(), fmt, args);
    }

    /// Queues a call whose result must be `want`. `tag` names the case in the failure message.
    pub fn expect(self: *Batch, entry: usize, args: []const u32, want: u32, tag: []const u8) !void {
        const at = try self.call(entry, args);
        try self.wants.append(self.allocator, .{ .call = at, .value = want, .tag = tag });
    }

    /// Runs the batch and compares every result queued by `expect`.
    pub fn runChecked(self: *Batch, io: std.Io) !void {
        const got = try self.run(io);
        defer self.allocator.free(got);
        var bad: usize = 0;
        for (self.wants.items) |w| {
            if (got[w.call] == w.value) continue;
            const c = self.calls.items[w.call];
            std.debug.print("{s}: args {any}: want 0x{x:0>8}, got 0x{x:0>8}\n", .{ w.tag, self.args.items[c.at..][0..c.len], w.value, got[w.call] });
            bad += 1;
            if (bad == 20) break;
        }
        if (bad != 0) return error.WrongResult;
    }

    pub fn addWords(self: *Batch, code: []const u32) !usize {
        try checkWords(code);
        const at = self.words.items.len;
        try self.words.appendSlice(self.allocator, code);
        return at;
    }

    /// Links `module` and adds it. The result is the word index of the function `name`.
    pub fn addModule(self: *Batch, module: *const link.Module, name: []const u8) !usize {
        var linked = try link.compileModule(self.allocator, module);
        defer linked.deinit(self.allocator);
        std.debug.assert(linked.relocs.len == 0);
        return (try self.addWords(linked.code)) + linked.symbolOffset(name).?;
    }

    /// Queues a call. The result is the index of its result in `run`.
    pub fn call(self: *Batch, entry: usize, args: []const u32) !usize {
        try self.calls.append(self.allocator, .{ .entry = entry, .at = self.args.items.len, .len = args.len });
        try self.args.appendSlice(self.allocator, args);
        return self.calls.items.len - 1;
    }

    fn stub(self: *Batch) !std.ArrayList(u32) {
        const a = self.allocator;
        var w: std.ArrayList(u32) = .empty;
        errdefer w.deinit(a);
        try li(&w, a, .x3, data);
        try w.append(a, encode.addi(.x4, .x2, 0));
        for (callee_saved, 0..) |r, i| try li(&w, a, r, sentinel(i));
        const jals = try a.alloc(usize, self.calls.items.len);
        defer a.free(jals);
        for (self.calls.items, 0..) |c, i| {
            const args = self.args.items[c.at..][0..c.len];
            for (args[0..@min(args.len, 8)], 0..) |v, k| try li(&w, a, argReg(k), v);
            const stack: usize = if (args.len > 8) args.len - 8 else 0;
            const area: i12 = @intCast((stack * 4 + 15) / 16 * 16);
            if (area != 0) {
                try w.append(a, encode.addi(.x2, .x2, -area));
                for (args[8..], 0..) |v, k| {
                    try li(&w, a, .x5, v);
                    try w.append(a, encode.sw(.x5, .x2, @intCast(k * 4)));
                }
            }
            jals[i] = w.items.len;
            try w.append(a, encode.jal(.x1, 0));
            if (area != 0) try w.append(a, encode.addi(.x2, .x2, area));
            try w.append(a, encode.sw(.x10, .x3, @intCast(i % 256 * 4)));
            if (i % 256 == 255) try w.append(a, encode.addi(.x3, .x3, 1024));
        }
        // The last result is zero when every callee-saved register and sp came back unchanged.
        const n = self.calls.items.len;
        try w.append(a, encode.sub(.x7, .x2, .x4));
        for (callee_saved, 0..) |r, i| {
            try li(&w, a, .x5, sentinel(i));
            try w.append(a, encode.xor_(.x5, r, .x5));
            try w.append(a, encode.or_(.x7, .x7, .x5));
        }
        try w.append(a, encode.sw(.x7, .x3, @intCast(n % 256 * 4)));
        try li(&w, a, .x10, 1);
        try li(&w, a, .x11, data);
        try li(&w, a, .x12, @intCast((n + 1) * 4));
        try li(&w, a, .x17, 64);
        try w.append(a, encode.ecall());
        try li(&w, a, .x10, 0);
        try li(&w, a, .x17, 93);
        try w.append(a, encode.ecall());
        for (self.calls.items, jals) |c, at| {
            const off: i21 = @intCast((@as(i64, @intCast(w.items.len + c.entry)) - @as(i64, @intCast(at))) * 4);
            w.items[at] = encode.jal(.x1, off);
        }
        return w;
    }

    /// Runs every call and returns the a0 of each. The caller owns the slice.
    pub fn run(self: *Batch, io: std.Io) ![]u32 {
        const a = self.allocator;
        var program = try self.stub();
        defer program.deinit(a);
        const entry = base + header_size;
        const code_bytes = try a.alloc(u8, (program.items.len + self.words.items.len) * 4);
        defer a.free(code_bytes);
        for (program.items, 0..) |word, i| std.mem.writeInt(u32, code_bytes[i * 4 ..][0..4], word, .little);
        for (self.words.items, program.items.len..) |word, i| std.mem.writeInt(u32, code_bytes[i * 4 ..][0..4], word, .little);
        const elf = try elf32(a, code_bytes, entry, data + 0x20000 - base);
        defer a.free(elf);

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "p.elf", .data = elf, .flags = .{ .permissions = .executable_file } });
        const result = std.process.run(a, io, .{
            .argv = &.{ "qemu-riscv32", "-cpu", cpu, "p.elf" },
            .cwd = .{ .dir = tmp.dir },
        }) catch |e| switch (e) {
            error.FileNotFound => return error.SkipZigTest,
            else => return e,
        };
        defer a.free(result.stdout);
        defer a.free(result.stderr);
        const n = self.calls.items.len;
        if (result.term != .exited or result.term.exited != 0 or result.stdout.len != (n + 1) * 4) {
            std.debug.print("qemu-riscv32 failed: {any}\n{s}\n", .{ result.term, result.stderr });
            return error.BackendFailed;
        }
        const out = try a.alloc(u32, n);
        errdefer a.free(out);
        for (out, 0..) |*r, i| r.* = std.mem.readInt(u32, result.stdout[i * 4 ..][0..4], .little);
        if (std.mem.readInt(u32, result.stdout[n * 4 ..][0..4], .little) != 0) return error.SavedRegisterClobbered;
        return out;
    }
};

/// Runs a program made of raw words and returns the exit status, or null when the process died on a
/// signal. The program calls nothing and ends with exit(0) on its own.
pub fn runRaw(io: std.Io, allocator: std.mem.Allocator, words: []const u32) !?u8 {
    const bytes = try allocator.alloc(u8, words.len * 4);
    defer allocator.free(bytes);
    for (words, 0..) |word, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], word, .little);
    const elf = try elf32(allocator, bytes, base + header_size, 0x10000);
    defer allocator.free(elf);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "p.elf", .data = elf, .flags = .{ .permissions = .executable_file } });
    const result = std.process.run(allocator, io, .{
        .argv = &.{ "qemu-riscv32", "-cpu", cpu, "p.elf" },
        .cwd = .{ .dir = tmp.dir },
    }) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer allocator.free(result.stdout);
    defer allocator.free(result.stderr);
    return switch (result.term) {
        .exited => |code| code,
        else => null,
    };
}

test "rv32 checker names every instruction that only RV64 has" {
    const bad = [_]u32{
        encode.ld(.x5, .x6, 0),
        encode.sd(.x5, .x6, 0),
        encode.lwu(.x5, .x6, 0),
        0x0013051b, // addiw a0, t1, 1
        encode.sextw(.x5, .x6),
        encode.mulw(.x5, .x6, .x7),
        encode.srliw(.x5, .x6, 3),
        encode.sraiw(.x5, .x6, 3),
        encode.slli(.x5, .x6, 32),
        encode.srli(.x5, .x6, 40),
        encode.srai(.x5, .x6, 63),
        encode.fld(.f1, .x6, 0),
        encode.fadd_s(.f1, .f2, .f3),
        0x0001, // c.nop
    };
    for (bad) |w| try std.testing.expect(forbidden(w) != null);
    const good = [_]u32{
        encode.lw(.x5, .x6, 0),
        encode.sw(.x5, .x6, 0),
        encode.lbu(.x5, .x6, 0),
        encode.slli(.x5, .x6, 31),
        encode.srai(.x5, .x6, 31),
        encode.mul(.x5, .x6, .x7),
        encode.mulhu(.x5, .x6, .x7),
        encode.sh2add(.x5, .x6, .x7),
        encode.jalr(.x0, .x1, 0),
    };
    for (good) |w| try std.testing.expectEqual(@as(?[]const u8, null), forbidden(w));
}

/// `andn a0, t1, t0` (Zbb).
const andn_a0_t1_t0: u32 = 0x4000_0000 | (5 << 20) | (6 << 15) | (7 << 12) | (10 << 7) | 0x33;
const exit_words = [_]u32{ encode.addi(.x17, .x0, 93), encode.ecall() };

test "rv32 cpu runs M, Zba and Zbb and stops on RV64 only instructions" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    // 7 * 7 = 49, sh1add gives 49 * 2 + 7 = 105, 105 ^ 56 = 81, 81 - 56 = 25.
    const m_zba = [_]u32{
        encode.addi(.x5, .x0, 7),
        encode.mul(.x6, .x5, .x5),
        encode.sh1add(.x7, .x6, .x5),
        encode.xori(.x10, .x7, 56),
        encode.addi(.x10, .x10, -56),
    } ++ exit_words;
    try std.testing.expectEqual(@as(?u8, 25), try runRaw(io, a, &m_zba));
    const zbb = [_]u32{
        encode.addi(.x5, .x0, 0x0f),
        encode.addi(.x6, .x0, 0x3c),
        andn_a0_t1_t0,
    } ++ exit_words;
    try std.testing.expectEqual(@as(?u8, 0x30), try runRaw(io, a, &zbb));
    const illegal = [_][]const u32{
        &([_]u32{encode.ld(.x10, .x2, 0)} ++ exit_words),
        &([_]u32{0x0010051b} ++ exit_words),
        &([_]u32{encode.fadd_s(.f1, .f2, .f3)} ++ exit_words),
        &([_]u32{ 0x0001, 0x0001 } ++ exit_words),
    };
    for (illegal) |program| try std.testing.expectEqual(@as(?u8, null), try runRaw(io, a, program));
}
