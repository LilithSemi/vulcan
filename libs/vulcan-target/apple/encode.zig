//! AGX instruction encoder and the compiled `Program`. ISA fields follow Mesa's
//! src/asahi/compiler/agx_pack.c and dougallj/applegpu.

const std = @import("std");
const api = @import("api.zig");

const Error = api.Error;

/// Each fixed-register helper below uses r0 to r4 as scratch. The register pool starts
/// above them.
pub const first_free_register = 8;
/// The register file holds 128 registers of 32 bits.
pub const register_count = 128;

pub const Program = struct {
    bytes: [16384]u8 = @splat(0),
    len: usize = 0,
    registers: u32 = 16, // number of 16-bit halves, including hardware preloads
    inputs: [32]u32 = @splat(0),
    input_count: u32 = 0,
    // Generic scalar slot -> packed UVS index. Position occupies UVS 0..3.
    outputs: [32]?u32 = @splat(null),
    varying_count: u32 = 0,
    texture_mask: u8 = 0,
    uniform_patches: [256]struct { offset: u32, binding: u32, byte_offset: u32 } = undefined,
    uniform_patch_count: u32 = 0,

    pub fn patchUniforms(self: *Program, bases: []const u64) Error!void {
        for (self.uniform_patches[0..self.uniform_patch_count]) |patch| {
            if (patch.binding >= bases.len or bases[patch.binding] == 0) return error.InvalidArgument;
            const va = bases[patch.binding];
            std.mem.writeInt(u32, self.bytes[patch.offset + 2 ..][0..4], @truncate(va), .little);
            std.mem.writeInt(u32, self.bytes[patch.offset + 10 ..][0..4], @truncate(va >> 32), .little);
        }
    }

    pub fn uniformLoad(self: *Program, dst: u32, binding: u32, byte_offset: u32, dynamic: ?u32) Error!void {
        if (byte_offset % 4 != 0 or self.uniform_patch_count == self.uniform_patches.len) return error.Unsupported;
        self.uniform_patches[self.uniform_patch_count] = .{ .offset = @intCast(self.len), .binding = binding, .byte_offset = byte_offset };
        self.uniform_patch_count += 1;
        try self.mov(0, 0);
        try self.mov(1, 0);
        if (dynamic) |offset| {
            try self.shiftRight(4, offset, 2);
            if (byte_offset != 0) {
                try self.mov(2, byte_offset / 4);
                try self.mov(3, 1);
                try self.imad(4, 4, 3, 2);
            }
        } else try self.mov(4, byte_offset / 4);
        const reg: u64 = @as(u64, dst) * 2;
        try self.emit(0x05 | (2 << 7) | ((reg & 63) << 10) | (8 << 20) |
            (1 << 25) | (1 << 26) | ((reg >> 6) << 40) |
            (4 << 44) | (1 << 47) | (1 << 49) | (1 << 52), 8);
        try self.emit(0x38, 2);
    }

    pub fn emit(self: *Program, raw: u64, size: usize) Error!void {
        if (self.len + size > self.bytes.len) return error.Unsupported;
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, raw, .little);
        @memcpy(self.bytes[self.len..][0..size], bytes[0..size]);
        self.len += size;
    }

    pub fn dest(reg: u32) u64 {
        return (@as(u64, reg) * 8) | 2;
    }
    pub fn source(reg: u32) u64 {
        const halves: u64 = @as(u64, reg) * 2;
        return (halves & 63) | 0x240 | ((halves >> 6) << 10);
    }
    pub fn mov(self: *Program, reg: u32, bits: u32) Error!void {
        const d = dest(reg);
        try self.emit(0x62 | ((d & 255) << 7) | (1 << 15) | (@as(u64, bits) << 16) | ((d >> 8) << 60), 8);
    }
    pub fn binary(self: *Program, opcode: u8, dst: u32, a: u32, b: u32, negate: bool) Error!void {
        const d = dest(dst);
        const sa = source(a);
        const sb = source(b);
        try self.emit(opcode | ((d & 255) << 7) | (1 << 15) |
            ((sa & 1023) << 16) | ((sb & 1023) << 28) |
            (@as(u64, @intFromBool(negate)) << 39) |
            ((d >> 8) << 44) | ((sa >> 10) << 42) | ((sb >> 10) << 40), 6);
    }
    pub fn unary(self: *Program, opcode: u32, dst: u32, src: u32) Error!void {
        const d = dest(dst);
        const s = source(src);
        try self.emit(0x0a | (@as(u64, opcode) << 28) | ((d & 255) << 7) |
            (1 << 15) | ((s & 1023) << 16) | ((d >> 8) << 44) | ((s >> 10) << 42), 6);
    }
    pub fn floatToHalf(self: *Program, dst: u32, src: u32) Error!void {
        // FADD with a 16-bit destination rounds to binary16. Texture LODs use
        // a half register even when the shader's scalar arithmetic is f32.
        const d: u64 = @as(u64, dst) * 8;
        const a = source(src);
        const b = source(4);
        try self.emit(0x2a | ((d & 255) << 7) | (1 << 15) |
            ((a & 1023) << 16) | ((b & 1023) << 28) |
            ((d >> 8) << 44) | ((a >> 10) << 42) | ((b >> 10) << 40), 6);
    }
    pub fn convert(self: *Program, dst: u32, src: u32, operation: u32, half: bool) Error!void {
        const d = dest(dst);
        const s = if (half) (@as(u64, src) * 2 & 63) | 0x40 | ((@as(u64, src) * 2 >> 6) << 10) else source(src);
        try self.emit(0x803e | ((d & 255) << 7) | (@as(u64, operation) << 16) |
            (if (operation == 6 or operation == 7 or operation == 10 or operation == 11) @as(u64, 1 << 26) else 0) |
            ((s & 1023) << 28) | ((d >> 8) << 44) | ((s >> 10) << 40), 6);
    }
    pub fn fragmentCoordinate(self: *Program, dst: u32, component: u32) Error!void {
        const sr: u64 = 80 + component;
        // Pixel coordinates are unsigned 16-bit integers in sr80/sr81.
        try self.emit(0x72 | (34 << 7) | ((sr & 63) << 16) | ((sr >> 6) << 26), 4);
        try self.convert(dst, 4, 10, false);
        try self.mov(4, @bitCast(@as(f32, 0.5)));
        try self.binary(0x2a, dst, dst, 4, false);
    }
    pub fn cmpsel(self: *Program, float: bool, condition: u32, dst: u32, a: u32, b: u32, yes: u32, no: u32) Error!void {
        const d = dest(dst);
        const sources = [_]u64{ source(a), source(b), ((@as(u64, yes) * 2) & 63) | 0x40 | (((@as(u64, yes) * 2) >> 6) << 10), ((@as(u64, no) * 2) & 63) | 0x40 | (((@as(u64, no) * 2) >> 6) << 10) };
        var raw: u64 = @as(u64, if (float) @as(u32, 0x02) else 0x12) | ((d & 255) << 7) | (1 << 15) | (@as(u64, condition) << 61);
        var extend: u64 = (d >> 8) << 12;
        for (sources, 0..) |s, i| {
            raw |= (s & 1023) << @intCast(16 + i * 12);
            extend |= (s >> 10) << @intCast(10 - i * 2);
        }
        try self.emit(raw, 8);
        try self.emit(extend, 2);
    }
    pub fn shiftRight(self: *Program, dst: u32, src: u32, shift: u32) Error!void {
        try self.mov(2, shift);
        const d = dest(dst);
        const a = source(src);
        const b = source(2);
        try self.emit(0x0400802e | ((d & 255) << 7) | ((a & 1023) << 16) |
            ((b & 1023) << 28) | ((d >> 8) << 60) | ((a >> 10) << 58) | ((b >> 10) << 56), 8);
    }
    pub fn imad(self: *Program, dst: u32, a: u32, b: u32, c: u32) Error!void {
        const d = dest(dst);
        const sa = source(a);
        const sb = source(b);
        const sc = source(c);
        try self.emit(0x1e | ((d & 255) << 7) | ((sa & 1023) << 16) |
            ((sb & 1023) << 28) | ((sc & 1023) << 40) |
            ((d >> 8) << 60) | ((sa >> 10) << 58) | ((sb >> 10) << 56) | ((sc >> 10) << 54), 8);
    }
    pub fn fetch(self: *Program, dst: u32, offset: u32) Error!void {
        // r0_r1 = buffer base, r5 = vertex index, r3 = stride in words.
        try self.mov(2, offset / 4);
        try self.imad(4, 5, 3, 2);
        const reg: u64 = @as(u64, dst) * 2;
        const offset_reg: u64 = 8; // r4 in half-register units
        try self.emit(0x05 | (2 << 7) | ((reg & 63) << 10) | ((offset_reg & 15) << 20) |
            (1 << 25) | (1 << 26) | ((offset_reg >> 4) << 32) |
            ((reg >> 6) << 40) | (4 << 44) | (1 << 47) | (1 << 49) | (1 << 52), 8);
        try self.emit(0x38, 2); // scoreboard wait before consuming the load
    }
    pub fn interpolate(self: *Program, dst: u32, cf: u32) Error!void {
        const d = dest(dst);
        // iterproj at pixel center, cf0 supplies 1/W, one scalar channel.
        try self.emit(0x61 | ((d & 255) << 7) | (1 << 15) |
            (@as(u64, cf & 63) << 16) | ((d >> 8) << 56) | (@as(u64, cf >> 6) << 58), 8);
    }
    pub fn storeVarying(self: *Program, reg: u32, slot: u32, last: bool) Error!void {
        const halves: u64 = @as(u64, reg) * 2;
        try self.emit(0x80000011 | (@as(u64, @intFromBool(last)) << 7) |
            ((halves & 63) << 9) | (@as(u64, slot & 63) << 16) |
            (1 << 23) | ((halves >> 6) << 24) | (@as(u64, slot >> 6) << 26), 4);
    }
    pub fn blendFactor(self: *Program, dst: u32, factor: api.BlendFactor, channel: u32, constant: [4]f32, format: api.ColorFormat) Error!void {
        const logical = if (format == .bgra8_unorm and (channel == 0 or channel == 2)) 2 - channel else channel;
        switch (factor) {
            .zero => try self.mov(dst, 0),
            .one => try self.mov(dst, @bitCast(@as(f32, 1))),
            .constant_color, .one_minus_constant_color => try self.mov(dst, @bitCast(if (factor == .constant_color) constant[logical] else 1 - constant[logical])),
            .constant_alpha, .one_minus_constant_alpha => try self.mov(dst, @bitCast(if (factor == .constant_alpha) constant[3] else 1 - constant[3])),
            .src_alpha_saturate => {
                if (channel == 3) return self.mov(dst, @bitCast(@as(f32, 1)));
                try self.mov(15, @bitCast(@as(f32, 1)));
                try self.binary(0x2a, 14, 15, 7, true);
                try self.cmpsel(true, 1, dst, 3, 14, 3, 14);
            },
            else => {
                const reg: u32 = switch (factor) {
                    .src_color, .one_minus_src_color => channel,
                    .src_alpha, .one_minus_src_alpha => 3,
                    .dst_color, .one_minus_dst_color => channel + 4,
                    .dst_alpha, .one_minus_dst_alpha => 7,
                    else => unreachable,
                };
                const inverse = factor == .one_minus_src_color or factor == .one_minus_src_alpha or factor == .one_minus_dst_color or factor == .one_minus_dst_alpha;
                try self.mov(15, @bitCast(@as(f32, if (inverse) 1 else 0)));
                if (inverse) try self.binary(0x2a, dst, 15, reg, true) else try self.binary(0x2a, dst, reg, 15, false);
            },
        }
    }

    pub fn blendColor(self: *Program, state: api.BlendState, format: api.ColorFormat) Error!void {
        // Read the on-chip destination only after earlier fragments finish.
        try self.emit(0x00000c48, 4);
        const d = dest(4);
        try self.emit(0x49 | (((d >> 1) & 127) << 8) | (4 << 24) | (1 << 35) |
            (15 << 36) | (63 << 42) | (3 << 56) | ((d >> 8) << 60), 8);
        for (0..4) |index_| {
            const c: u32 = @intCast(index_);
            const logical = if (format == .bgra8_unorm and (c == 0 or c == 2)) 2 - c else c;
            if (!state.write_mask[logical]) {
                try self.mov(15, 0);
                try self.binary(0x2a, c + 8, c + 4, 15, false);
                continue;
            }
            if (!state.enable) {
                try self.mov(15, 0);
                try self.binary(0x2a, c + 8, c, 15, false);
                continue;
            }
            const equation = if (c == 3) state.alpha_op else state.color_op;
            if (equation == .min or equation == .max) {
                try self.cmpsel(true, if (equation == .min) 1 else 2, c + 8, c, c + 4, c, c + 4);
            } else {
                try self.blendFactor(12, if (c == 3) state.src_alpha else state.src_color, c, state.constant, format);
                try self.blendFactor(13, if (c == 3) state.dst_alpha else state.dst_color, c, state.constant, format);
                try self.binary(0x1a, 12, c, 12, false);
                try self.binary(0x1a, 13, c + 4, 13, false);
                if (equation == .reverse_subtract) try self.binary(0x2a, c + 8, 13, 12, true) else try self.binary(0x2a, c + 8, 12, 13, equation == .subtract);
            }
        }
        try self.mov(15, 0);
        for (0..4) |c| try self.binary(0x2a, @intCast(c), @intCast(c + 8), 15, false);
    }
    pub fn patchVertexBase(self: *Program, va: u64) void {
        // The first two long mov_imm instructions materialize the 64-bit VA.
        std.mem.writeInt(u32, self.bytes[2..6], @truncate(va), .little);
        std.mem.writeInt(u32, self.bytes[10..14], @truncate(va >> 32), .little);
    }

    pub fn backgroundLoad() Program {
        var p: Program = .{};
        // Pixel coordinates are packed as two u16 values for a non-MSAA txf.
        p.mov(4, 0) catch unreachable;
        for ([_]u32{ 80, 81 }, 0..) |sr, component| {
            const half: u64 = 8 + component;
            const d = half << 2;
            p.emit(0x72 | ((d & 255) << 7) | (@as(u64, sr & 63) << 16) | (@as(u64, sr >> 6) << 26), 4) catch unreachable;
        }
        // texture_load r0..r3, packed coords r4, texture 0, reserved txf sampler.
        p.emit(0x71 | (1 << 8) | (8 << 16) | (2 << 40) | (12 << 43) | (1 << 47) | (15 << 48), 8) catch unreachable;
        p.emit(0x38, 2) catch unreachable;
        p.emit(0x00000c48, 4) catch unreachable;
        p.emit(0x0300fcf004000109, 8) catch unreachable;
        p.emit(0x88, 2) catch unreachable;
        for (0..8) |_| p.emit(0x08, 2) catch unreachable;
        return p;
    }
};
