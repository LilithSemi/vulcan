//! Turns a module compiled for an RV32 model into one image at a fixed address for a bare metal
//! control core. The image holds start code, the functions and the read-only data. No relocation
//! is left.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("encode.zig");
const link = @import("link.zig");

pub const Segment = struct { address: u32, bytes: []const u8 };

pub const Image = struct {
    entry: u32,
    segments: []const Segment,

    pub fn deinit(self: *Image, allocator: std.mem.Allocator) void {
        for (self.segments) |s| allocator.free(s.bytes);
        allocator.free(self.segments);
    }
};

pub const Options = struct {
    /// First address of the image and the first address after the space it may use.
    base: u32,
    limit: u32,
    /// Initial stack pointer, 16 byte aligned.
    stack_top: u32,
    /// Passed to the entry function as its only argument.
    args: u32,
    /// Receives the entry function's return value. Null when another core reports.
    done: ?u32,
};

pub const Error = error{
    NoModel,
    Rv64Model,
    EntryNotFound,
    BadEntrySignature,
    UnresolvedSymbol,
    WritableData,
    ZeroedData,
    ImageTooLarge,
    MisalignedBase,
    MisalignedStack,
    MisalignedArgs,
    MisalignedDone,
    ReservedAddress,
    CallTooFar,
} || link.Error || std.mem.Allocator.Error;

/// Addresses below this value hold the first jump and the firmware words of the target.
const reserved: u32 = 0x20;

const helper_names = [_][]const u8{ "rv_fence", "rv_read_back" };
const helper_code = [_][]const u32{
    &.{ encode.fence(), encode.jalr(.x0, .x1, 0) },
    &.{ encode.lw(.x10, .x10, 0), encode.and_(.x0, .x0, .x10), encode.jalr(.x0, .x1, 0) },
};

fn hi20(v: u32) u20 {
    return @truncate((v +% 0x800) >> 12);
}

fn lo12(v: u32) i12 {
    return @bitCast(@as(u12, @truncate(v)));
}

fn is32(f: *const ir.function.Function, v: ir.function.Value) bool {
    return switch (f.types.type_kind(f.valueType(v))) {
        .int => |i| i.bits == 32,
        .ptr => true,
        else => false,
    };
}

fn entrySignatureOk(f: *const ir.function.Function) bool {
    const params = f.blockParams(@fromBackingInt(@intCast(0)));
    if (params.len != 1 or !is32(f, params[0])) return false;
    var rets: usize = 0;
    for (0..f.blockCount()) |i| {
        const t = f.terminator(@fromBackingInt(@intCast(i))) orelse continue;
        switch (t) {
            .ret => |r| {
                if (r.count != 1 or !is32(f, r.values[0])) return false;
                rets += 1;
            },
            .jump => {},
        }
    }
    return rets != 0;
}

const Place = struct {
    linked: *const link.Linked,
    code_at: u32,
    rodata_at: u32,
    helper_at: [helper_names.len]?u32,

    fn addr(p: Place, name: []const u8) ?u32 {
        for (p.linked.symbols) |s| if (std.mem.eql(u8, s.name, name)) return p.code_at + @as(u32, @intCast(s.offset)) * 4;
        for (p.linked.data) |d| if (std.mem.eql(u8, d.name, name)) return p.rodata_at + @as(u32, @intCast(d.off));
        for (helper_names, p.helper_at) |h, at| if (std.mem.eql(u8, h, name)) return at;
        return null;
    }
};

pub fn build(allocator: std.mem.Allocator, module: *const link.Module, entry: []const u8, options: Options) Error!Image {
    const o = options;
    if (o.base % 4 != 0) return error.MisalignedBase;
    if (o.stack_top % 16 != 0) return error.MisalignedStack;
    if (o.args % 4 != 0) return error.MisalignedArgs;
    if (o.done) |d| if (d % 4 != 0) return error.MisalignedDone;
    if (o.base < reserved) return error.ReservedAddress;
    const model = module.model orelse return error.NoModel;
    if (model.arch != .riscv64) return error.NoModel;
    if (model.features.riscv64.rv64) return error.Rv64Model;

    for (module.entries.items) |e| {
        if (!std.mem.eql(u8, e.name, entry)) continue;
        if (!entrySignatureOk(e.func)) return error.BadEntrySignature;
        break;
    } else return error.EntryNotFound;

    for (module.data.items) |d| switch (d.kind) {
        .rodata => {},
        .bss => return error.ZeroedData,
        .data => {
            if (d.relocs.len != 0) return error.WritableData;
            for (d.bytes) |b| if (b != 0) return error.WritableData;
            return error.ZeroedData;
        },
    };

    var linked = try link.compileModule(allocator, module);
    defer linked.deinit(allocator);

    var need: [helper_names.len]bool = @splat(false);
    for (linked.relocs) |r| switch (r.kind) {
        .call => {
            const i = for (helper_names, 0..) |h, i| {
                if (std.mem.eql(u8, h, r.symbol)) break i;
            } else return error.UnresolvedSymbol;
            need[i] = true;
        },
        .pcrel_hi20 => {
            const known = for (linked.symbols) |s| {
                if (std.mem.eql(u8, s.name, r.symbol)) break true;
            } else for (linked.data) |d| {
                if (std.mem.eql(u8, d.name, r.symbol)) break true;
            } else false;
            if (!known) return error.UnresolvedSymbol;
        },
        .pcrel_lo12 => {},
        .got_hi20 => return error.UnresolvedSymbol,
    };

    const start_words: u32 = if (o.done == null) 9 else 11;
    const code_at = o.base + start_words * 4;
    var helper_at: [helper_names.len]?u32 = @splat(null);
    var end = code_at + @as(u32, @intCast(linked.code.len)) * 4;
    for (need, 0..) |n, i| if (n) {
        helper_at[i] = end;
        end += @as(u32, @intCast(helper_code[i].len)) * 4;
    };

    var rodata_align: usize = 4;
    var rodata_size: usize = 0;
    for (module.data.items, linked.data) |d, s| {
        rodata_align = @max(rodata_align, link.alignOfData(d));
        rodata_size = @max(rodata_size, s.off + s.size);
    }
    const rodata_at: u32 = @intCast(std.mem.alignForward(usize, end, rodata_align));
    const image_end: u64 = @as(u64, rodata_at) + rodata_size;
    if (image_end > o.limit) return error.ImageTooLarge;
    const place: Place = .{ .linked = &linked, .code_at = code_at, .rodata_at = rodata_at, .helper_at = helper_at };

    const bytes = try allocator.alloc(u8, @intCast(image_end - o.base));
    errdefer allocator.free(bytes);
    @memset(bytes, 0);
    const words = try allocator.alloc(u32, (end - o.base) / 4);
    defer allocator.free(words);

    const main = place.addr(entry).?;
    const call_delta: u32 = main -% (o.base + 16);
    var w: usize = 0;
    const start = [_]u32{
        encode.lui(.x2, hi20(o.stack_top)),
        encode.addi(.x2, .x2, lo12(o.stack_top)),
        encode.lui(.x10, hi20(o.args)),
        encode.addi(.x10, .x10, lo12(o.args)),
        encode.auipc(.x1, hi20(call_delta)),
        encode.jalr(.x1, .x1, lo12(call_delta)),
        encode.fence(),
    };
    @memcpy(words[0..start.len], &start);
    w = start.len;
    if (o.done) |d| {
        words[w] = encode.lui(.x5, hi20(d));
        words[w + 1] = encode.sw(.x10, .x5, lo12(d));
        w += 2;
    }
    words[w] = encode.fence();
    words[w + 1] = encode.jal(.x0, 0);
    w += 2;
    std.debug.assert(w == start_words);

    const code = words[start_words..];
    @memcpy(code[0..linked.code.len], linked.code);
    var at = linked.code.len;
    for (need, helper_code) |n, h| if (n) {
        @memcpy(code[at..][0..h.len], h);
        at += h.len;
    };

    for (linked.relocs) |r| {
        const site = code_at + @as(u32, @intCast(r.offset)) * 4;
        switch (r.kind) {
            .call => {
                const delta: i64 = @as(i64, place.addr(r.symbol).?) - site;
                if (delta < -(1 << 20) or delta >= (1 << 20)) return error.CallTooFar;
                code[r.offset] = encode.jal(.x1, @intCast(delta));
            },
            .pcrel_hi20 => {
                const delta = place.addr(r.symbol).? -% site;
                code[r.offset] = (code[r.offset] & 0xfff) | @as(u32, hi20(delta)) << 12;
            },
            .pcrel_lo12 => {
                const hi = linked.relocs[
                    for (linked.relocs, 0..) |h, i| {
                        if (h.kind == .pcrel_hi20 and h.offset == r.pair) break i;
                    } else unreachable
                ];
                const delta = place.addr(hi.symbol).? -% (code_at + @as(u32, @intCast(hi.offset)) * 4);
                code[r.offset] = (code[r.offset] & 0xf_ffff) | @as(u32, @as(u12, @bitCast(lo12(delta)))) << 20;
            },
            .got_hi20 => unreachable,
        }
    }

    for (words, 0..) |word, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], word, .little);
    for (linked.data) |d| {
        const off = rodata_at - o.base + d.off;
        @memcpy(bytes[off..][0..d.bytes.len], d.bytes);
        for (d.relocs) |r| {
            const target = place.addr(r.symbol) orelse return error.UnresolvedSymbol;
            std.mem.writeInt(u32, bytes[off + r.off ..][0..4], target, .little);
        }
    }

    const segments = try allocator.alloc(Segment, 1);
    segments[0] = .{ .address = o.base, .bytes = bytes };
    return .{ .entry = o.base, .segments = segments };
}
