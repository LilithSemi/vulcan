//! The ELF file a launch image travels in: one loadable segment and one `.text` section that
//! spans it. The driver reads the segment. The sw-sysemu loader reads the section. Both
//! read the same file.

const std = @import("std");

const header_size = 64;
const phdr_size = 56;
const shdr_size = 64;
const image_offset: usize = 0x1000;
const strtab = "\x00.text\x00.shstrtab\x00";

/// Returns the file for `image` loaded at `base` and started at `entry`. The caller owns it.
pub fn write(allocator: std.mem.Allocator, image: []const u8, base: u64, entry: u64) std.mem.Allocator.Error![]u8 {
    const strtab_off = image_offset + image.len;
    const shoff = std.mem.alignForward(usize, strtab_off + strtab.len, 8);
    const buf = try allocator.alloc(u8, shoff + 3 * shdr_size);
    @memset(buf, 0);
    const w = std.mem.writeInt;
    @memcpy(buf[0..6], "\x7fELF\x02\x01");
    buf[6] = 1;
    w(u16, buf[16..18], 2, .little); // ET_EXEC
    w(u16, buf[18..20], 243, .little); // EM_RISCV
    w(u32, buf[20..24], 1, .little);
    w(u64, buf[24..32], entry, .little);
    w(u64, buf[32..40], header_size, .little);
    w(u64, buf[40..48], shoff, .little);
    w(u16, buf[52..54], header_size, .little);
    w(u16, buf[54..56], phdr_size, .little);
    w(u16, buf[56..58], 1, .little);
    w(u16, buf[58..60], shdr_size, .little);
    w(u16, buf[60..62], 3, .little);
    w(u16, buf[62..64], 2, .little);

    const ph = buf[header_size..];
    w(u32, ph[0..4], 1, .little); // PT_LOAD
    w(u32, ph[4..8], 7, .little); // R W X
    w(u64, ph[8..16], image_offset, .little);
    w(u64, ph[16..24], base, .little);
    w(u64, ph[24..32], base, .little);
    w(u64, ph[32..40], image.len, .little);
    w(u64, ph[40..48], image.len, .little);
    w(u64, ph[48..56], 0x1000, .little);

    @memcpy(buf[image_offset..][0..image.len], image);
    @memcpy(buf[strtab_off..][0..strtab.len], strtab);

    const sh = buf[shoff..];
    w(u32, sh[shdr_size + 0 ..][0..4], 1, .little);
    w(u32, sh[shdr_size + 4 ..][0..4], 1, .little); // SHT_PROGBITS
    w(u64, sh[shdr_size + 8 ..][0..8], 7, .little); // WRITE ALLOC EXEC
    w(u64, sh[shdr_size + 16 ..][0..8], base, .little);
    w(u64, sh[shdr_size + 24 ..][0..8], image_offset, .little);
    w(u64, sh[shdr_size + 32 ..][0..8], image.len, .little);
    w(u64, sh[shdr_size + 48 ..][0..8], 4, .little);
    w(u32, sh[2 * shdr_size + 0 ..][0..4], 7, .little);
    w(u32, sh[2 * shdr_size + 4 ..][0..4], 3, .little); // SHT_STRTAB
    w(u64, sh[2 * shdr_size + 24 ..][0..8], strtab_off, .little);
    w(u64, sh[2 * shdr_size + 32 ..][0..8], strtab.len, .little);
    w(u64, sh[2 * shdr_size + 48 ..][0..8], 1, .little);
    return buf;
}

test "the file has one loadable segment that holds the entry" {
    const a = std.testing.allocator;
    const file = try write(a, &.{ 1, 2, 3, 4 }, 0x8005801000, 0x8005801000);
    defer a.free(file);
    try std.testing.expectEqual(@as(u64, 0x8005801000), std.mem.readInt(u64, file[24..32], .little));
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, file[image_offset..][0..4]);
}
