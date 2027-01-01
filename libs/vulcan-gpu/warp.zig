//! A full warp owns one row-major A, column-major B product. Each lane
//! supplies packed words and four accumulators in architectural order.
const std = @import("std");
const ir = @import("vulcan-ir");
const V = ir.function.Value;
const F = ir.function.Function;
pub const Kind = enum { s8, u8, half, bf16, nvfp4, mxfp4 };
pub const Shape = struct { m: u8 = 16, n: u8 = 8, k: u8 = 32 };
pub const Target = enum { sm120, other };
pub const Fragment = struct { a: [4]V, b: [2]V, c: [4]V, scales: ?[2]V = null };
pub const Error = error{ UnsupportedWarpTarget, InvalidWarpShape, InvalidFragment };
pub fn check(kind: Kind, shape: Shape, target: Target) Error!void {
    if (target != .sm120) return error.UnsupportedWarpTarget;
    if (shape.m != 16 or shape.n != 8 or shape.k != depth(kind)) return error.InvalidWarpShape;
}
pub fn depth(k: Kind) u8 {
    return switch (k) {
        .s8, .u8 => 32,
        .half, .bf16 => 16,
        .nvfp4, .mxfp4 => 64,
    };
}
pub fn symbol(comptime kind: Kind, comptime part: usize) []const u8 {
    return std.fmt.comptimePrint("vulcan.gpu.warp.{s}.{d}", .{ @tagName(kind), part });
}
pub const Part = struct { kind: Kind, index: usize };
pub fn parse(name: []const u8) ?Part {
    if (!std.mem.startsWith(u8, name, "vulcan.gpu.warp.")) return null;
    inline for (std.enums.values(Kind)) |k| inline for (0..4) |i| {
        if (std.mem.eql(u8, name, symbol(k, i))) return .{ .kind = k, .index = i };
    };
    return null;
}
pub fn word(f: *const F, v: V) bool {
    const t = f.types.type_kind(f.valueType(v));
    return t == .int and t.int.bits == 32 and t.int.signedness == .unsigned;
}
pub fn result(f: *const F, v: V, kind: Kind) bool {
    const t = f.types.type_kind(f.valueType(v));
    if (depth(kind) != 32) return t == .float and t.float == .f32;
    return t == .int and t.int.bits == 32 and t.int.signedness == .signed;
}
pub fn valid(f: *const F, args: []const V, kind: Kind) bool {
    if (args.len != (if (depth(kind) == 64) @as(usize, 12) else 10)) return false;
    for (args[10..]) |v| if (!word(f, v)) return false;
    for (args[0..6]) |v| if (!word(f, v)) return false;
    for (args[6..10]) |v| if (!result(f, v, kind)) return false;
    return true;
}
/// The four adjacent projections form one instruction. Keep inputs live
/// through the last projection so scalar allocation cannot clobber them.
pub fn mma(f: *F, block: ir.function.Block, comptime kind: Kind, frag: Fragment) ![4]V {
    if ((depth(kind) == 64) != (frag.scales != null)) return error.InvalidFragment;
    const args = frag.a ++ frag.b ++ frag.c ++ (if (comptime depth(kind) == 64) frag.scales.? else [0]V{});
    if (!valid(f, &args, kind)) return error.InvalidFragment;
    var out: [4]V = undefined;
    inline for (0..4) |i| out[i] = try f.appendCall(block, f.valueType(frag.c[0]), symbol(kind, i), &args);
    return out;
}
pub const Lane = struct { a: [4]u32, b: [2]u32, c: [4]u32, sa: u32 = 0, sb: u32 = 0 };
fn byte(w: u32, k: usize, kind: Kind) i32 {
    const x: u8 = @truncate(w >> @intCast(8 * (k % 4)));
    return if (kind == .s8) @as(i8, @bitCast(x)) else x;
}
/// Independent warp reference. Each output lane owns two adjacent
/// columns of row lane/4 and the same columns eight rows below.
pub fn evaluate(kind: Kind, lanes: *const [32]Lane, out: *[32][4]u32) void {
    for (out, 0..) |*dst, l| for (dst, 0..) |*v, p| {
        if (depth(kind) != 32) {
            v.* = floatDot(kind, lanes, l, p);
            continue;
        }
        var acc = lanes[l].c[p];
        for (0..32) |k| {
            const a = lanes[l / 4 * 4 + k % 16 / 4].a[p / 2 + 2 * (k / 16)];
            const b = lanes[(l % 4 * 2 + p % 2) * 4 + k % 16 / 4].b[k / 16];
            acc +%= @bitCast(byte(a, k, kind) * byte(b, k, kind));
        }
        v.* = acc;
    };
}
test "warp shape and signedness" {
    try std.testing.expectError(error.InvalidWarpShape, check(.s8, .{ .k = 16 }, .sm120));
    try std.testing.expectError(error.UnsupportedWarpTarget, check(.u8, .{}, .other));
    const lanes: [32]Lane = @splat(.{ .a = @splat(0xffffffff), .b = @splat(0x01010101), .c = @splat(33) });
    var out: [32][4]u32 = undefined;
    evaluate(.s8, &lanes, &out);
    try std.testing.expectEqual(1, out[31][3]);
    evaluate(.u8, &lanes, &out);
    try std.testing.expectEqual(8193, out[0][0]);
}
fn halfValue(kind: Kind, w: u32, k: usize) f32 {
    const h: u16 = @truncate(w >> @intCast(16 * (k % 2)));
    return if (kind == .half) @as(f16, @bitCast(h)) else @bitCast(@as(u32, h) << 16);
}
fn floatDot(kind: Kind, lanes: *const [32]Lane, l: usize, p: usize) u32 {
    var sum: f32 = @bitCast(lanes[l].c[p]);
    const row = l / 4;
    const col = l % 4 * 2 + p % 2;
    if (depth(kind) == 64) {
        const sa = lanes[row * 4 + p / 2].sa;
        const sb = lanes[col * 4].sb;
        for (0..64) |k| {
            const a = lanes[row * 4 + k % 32 / 8].a[p / 2 + 2 * (k / 32)];
            const b = lanes[col * 4 + k % 32 / 8].b[k / 32];
            sum += scaled(kind, a, sa, k) * scaled(kind, b, sb, k);
        }
        return @bitCast(sum);
    }
    for (0..16) |k| {
        const a = lanes[row * 4 + k % 8 / 2].a[p / 2 + 2 * (k / 8)];
        const b = lanes[col * 4 + k % 8 / 2].b[k / 8];
        sum += halfValue(kind, a, k) * halfValue(kind, b, k);
    }
    return @bitCast(sum);
}
test "floating point warp fragments" {
    inline for (.{ Kind.half, Kind.bf16 }) |kind| {
        const one: u32 = if (kind == .half) 0x3c003c00 else 0x3f803f80;
        const lanes: [32]Lane = @splat(.{ .a = @splat(one), .b = @splat(one), .c = @splat(0x40000000) });
        var out: [32][4]u32 = undefined;
        evaluate(kind, &lanes, &out);
        for (out) |lane| for (lane) |v| try std.testing.expectEqual(@as(f32, 18), @as(f32, @bitCast(v)));
    }
}
fn scaled(kind: Kind, w: u32, scales: u32, k: usize) f32 {
    const nibble: u8 = @truncate((w >> @intCast(4 * (k % 8))) & 15);
    const e: u8 = @truncate(scales >> @intCast(8 * (if (kind == .nvfp4) k / 16 else k / 32)));
    if (kind == .nvfp4) return ir.nvfp4.dequantize(nibble, e, 1, .multiply, .multiply);
    const scale: f32 = switch (e) {
        0 => @bitCast(@as(u32, 1 << 22)),
        255 => std.math.nan(f32),
        else => @bitCast(@as(u32, e) << 23),
    };
    return scale * ir.nvfp4.decodeE2M1(nibble);
}
test "warp FP4 scales follow row and column selectors" {
    inline for (.{ Kind.nvfp4, Kind.mxfp4 }) |kind| {
        const one: u32 = if (kind == .nvfp4) 0x38383838 else 0x7f7f;
        var lanes: [32]Lane = @splat(.{ .a = @splat(0x22222222), .b = @splat(0x22222222), .c = @splat(0), .sa = one, .sb = one });
        lanes[1].sa = if (kind == .nvfp4) 0x40383838 else 0x807f;
        lanes[4].sb = if (kind == .nvfp4) 0x38383840 else 0x7f80;
        var out: [32][4]u32 = undefined;
        evaluate(kind, &lanes, &out);
        const extra: f32 = if (kind == .nvfp4) 16 else 32;
        try std.testing.expectEqual(@as(f32, 64), @as(f32, @bitCast(out[0][0])));
        try std.testing.expectEqual(64 + extra, @as(f32, @bitCast(out[0][2])));
        try std.testing.expectEqual(64 + 2 * extra, @as(f32, @bitCast(out[0][3])));
    }
}

pub const Tile = struct {
    count: usize,
    transpose: bool,
    index: usize,
};
fn tileName(comptime count: usize, comptime transpose: bool, comptime i: usize) []const u8 {
    return std.fmt.comptimePrint("vulcan.gpu.tile.{d}.{s}.{d}", .{ count, if (transpose) "trans" else "normal", i });
}
pub fn parseTile(name: []const u8) ?Tile {
    if (!std.mem.startsWith(u8, name, "vulcan.gpu.tile.")) return null;
    inline for (.{ 1, 2, 4 }) |count| inline for (.{ false, true }) |trans| inline for (0..count) |i| {
        if (std.mem.eql(u8, name, tileName(count, trans, i))) return .{ .count = count, .transpose = trans, .index = i };
    };
    return null;
}
/// The first 8 * count lanes supply aligned shared row addresses.
/// All threads in the workgroup must enter this barrier together.
pub fn loadTile(f: *F, b: ir.function.Block, addr: V, comptime count: usize, comptime transpose: bool) ![count]V {
    if (count != 1 and count != 2 and count != 4) return error.InvalidWarpShape;
    const ty = f.types.type_kind(f.valueType(addr));
    if (ty != .ptr or ty.ptr != .shared) return error.InvalidFragment;
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    try f.appendBarrier(b, .workgroup);
    var out: [count]V = undefined;
    inline for (0..count) |i| out[i] = try f.appendCall(b, u, tileName(count, transpose, i), &.{addr});
    try f.appendBarrier(b, .workgroup);
    return out;
}
pub fn evaluateTile(rows: *const [32][8]u16, comptime count: usize, transpose: bool) [32][count]u32 {
    var out: [32][count]u32 = undefined;
    for (&out, 0..) |*lane, l| for (lane, 0..) |*v, i| {
        v.* = 0;
        for (0..2) |h| {
            const r = l / 4;
            const c = l % 4 * 2 + h;
            const x = if (transpose) rows[8 * i + c][r] else rows[8 * i + r][c];
            v.* |= @as(u32, x) << @intCast(16 * h);
        }
    };
    return out;
}
test "shared tile layout and transpose" {
    var rows: [32][8]u16 = undefined;
    for (&rows, 0..) |*r, i| for (r, 0..) |*v, j| {
        v.* = @intCast(i * 8 + j);
    };
    try std.testing.expectEqual(0xc700c6, evaluateTile(&rows, 4, false)[3][3]);
    try std.testing.expectEqual(0x780070, evaluateTile(&rows, 2, true)[3][1]);
}

/// Validate a requested form before inserting any IR. The result is
/// always four S32 or F32 values per lane. Scale selectors are zero.
pub fn emit(f: *F, b: ir.function.Block, target: Target, shape: Shape, comptime kind: Kind, frag: Fragment) ![4]V {
    try check(kind, shape, target);
    return mma(f, b, kind, frag);
}
test "warp matrix builder rejects wrong fragment types before emission" {
    var f = F.init(std.testing.allocator);
    defer f.deinit();
    const b = try f.appendBlock();
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const x = try f.appendBlockParam(b, u);
    const bad = Fragment{ .a = @splat(x), .b = @splat(x), .c = @splat(x) };
    try std.testing.expectError(error.InvalidFragment, emit(&f, b, .sm120, .{}, .s8, bad));
    try std.testing.expectError(error.InvalidFragment, emit(&f, b, .sm120, .{ .k = 64 }, .mxfp4, bad));
    try std.testing.expectError(error.InvalidFragment, loadTile(&f, b, x, 2, false));
    try std.testing.expectEqual(0, f.blockInsts(b).len);
}
