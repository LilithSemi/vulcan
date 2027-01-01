//! Writes an image of a control core as a static ELF32 file for RISC-V.

const std = @import("std");
const firmware = @import("../../riscv64/firmware.zig");

pub fn elf32(allocator: std.mem.Allocator, image: firmware.Image) std.mem.Allocator.Error![]u8 {
    const n = image.segments.len;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendNTimes(allocator, 0, 52 + 32 * n);
    for (image.segments, 0..) |seg, i| {
        try out.appendNTimes(allocator, 0, (16 - out.items.len % 16) % 16);
        const header = out.items[52 + 32 * i ..][0..32];
        const fields = [8]u32{ 1, @intCast(out.items.len), seg.address, seg.address, @intCast(seg.bytes.len), @intCast(seg.bytes.len), 7, 16 };
        for (fields, 0..) |v, j| std.mem.writeInt(u32, header[4 * j ..][0..4], v, .little);
        try out.appendSlice(allocator, seg.bytes);
    }
    const h = out.items;
    @memcpy(h[0..7], &[_]u8{ 0x7f, 'E', 'L', 'F', 1, 1, 1 });
    std.mem.writeInt(u16, h[16..18], 2, .little);
    std.mem.writeInt(u16, h[18..20], 243, .little);
    std.mem.writeInt(u32, h[20..24], 1, .little);
    std.mem.writeInt(u32, h[24..28], image.entry, .little);
    std.mem.writeInt(u32, h[28..32], 52, .little);
    std.mem.writeInt(u16, h[40..42], 52, .little);
    std.mem.writeInt(u16, h[42..44], 32, .little);
    std.mem.writeInt(u16, h[44..46], @intCast(n), .little);
    std.mem.writeInt(u16, h[46..48], 40, .little);
    return out.toOwnedSlice(allocator);
}
