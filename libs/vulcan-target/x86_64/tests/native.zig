//! Native runner: execute the shared cases.zig in-process by mapping the compiled code
//! into W^X memory and calling it directly. Valid only when the host is x86-64. On any
//! other host every case skips, since x86 machine code cannot run natively there. On an
//! x86-64 host this also exercises the JIT (coherent_jit) path.

const std = @import("std");
const builtin = @import("builtin");
const cases = @import("cases.zig");
const harness = @import("harness.zig");
const ir = @import("vulcan-ir");
const isel = @import("../isel.zig");
const disasm = @import("../disasm.zig");
const link = @import("../link.zig");
const mm = @import("vulcan-opt").microarch;
const jit = @import("../../coherent_jit.zig");

fn lowFloatWrapper(allocator: std.mem.Allocator, format: ir.low_float.Format, decode: bool) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const payload_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = format.payloadBits() } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const input = try func.appendBlockParam(block, if (decode) payload_t else u32_t);
    const result = if (decode) blk: {
        const value = try func.appendInst(block, f32_t, .{ .decode_low_float = .{ .format = format, .value = input } });
        break :blk try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = value } });
    } else blk: {
        const value = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = input } });
        const payload = try func.appendInst(block, payload_t, .{ .encode_low_float = .{ .format = format, .value = value } });
        break :blk try func.appendInst(block, u32_t, .{ .convert = .{ .value = payload } });
    };
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

const LowFloatCode = struct {
    buffer: jit.CodeBuffer,

    fn init(allocator: std.mem.Allocator, func: *const ir.function.Function) !LowFloatCode {
        if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
        const code = try isel.selectFunction(allocator, func);
        defer allocator.free(code);
        return .{ .buffer = try jit.CodeBuffer.map(code) };
    }

    fn deinit(self: *LowFloatCode) void {
        self.buffer.deinit();
    }

    fn call(self: *const LowFloatCode, input: u32) u32 {
        return self.buffer.entry(*const fn (u32) callconv(.c) u32, 0)(input);
    }
};

test "x86_64 native low float decode is exhaustive and caller IR stays unchanged" {
    const allocator = std.testing.allocator;
    var distinguished_decode: [3][2]u32 = undefined;
    for (std.enums.values(ir.low_float.Format)) |format| {
        var func = try lowFloatWrapper(allocator, format, true);
        defer func.deinit();
        try func.addAttr(.func, .{ .custom = .{ .namespace = "test", .key = "preserve", .value = .{ .int = 41 } } });
        const text_before = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_before);
        const bits_before = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_before);
        var code = try LowFloatCode.init(allocator, &func);
        defer code.deinit();
        const text_after = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_after);
        const bits_after = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_after);
        try std.testing.expectEqualStrings(text_before, text_after);
        try std.testing.expectEqualSlices(u8, bits_before, bits_after);

        const limit: usize = if (format == .bf16) 65536 else 256;
        for (0..limit) |raw| {
            const payload: u16 = @intCast(raw);
            const expected: u32 = @bitCast(try ir.low_float.decode(format, payload));
            try std.testing.expectEqual(expected, code.call(payload));
        }
        distinguished_decode[@backingInt(format)] = .{ code.call(0x7c), code.call(0x7e) };
    }
    try std.testing.expect(distinguished_decode[@backingInt(ir.low_float.Format.f8_e4m3)][0] != distinguished_decode[@backingInt(ir.low_float.Format.f8_e5m2)][0]);
    try std.testing.expect(distinguished_decode[@backingInt(ir.low_float.Format.f8_e4m3)][1] != distinguished_decode[@backingInt(ir.low_float.Format.f8_e5m2)][1]);
}

test "x86_64 native low float encode matches structured and boundary corpora" {
    const allocator = std.testing.allocator;
    const mantissas = [_]u32{
        0,           1,           0x003f_ffff, 0x0040_0000, 0x0040_0001, 0x007f_7fff,
        0x007f_8000, 0x007f_8001, 0x007f_ffff, 0x0000_7fff, 0x0000_8000, 0x0000_8001,
    };
    const boundaries = [_]u32{
        0x0000_0000, 0x8000_0000, 0x3f80_0000, 0x3f80_7fff, 0x3f80_8000,
        0x3f80_8001, 0x3f81_8000, 0x3a7f_ffff, 0x3a80_0000, 0x3a80_0001,
        0x3b3f_ffff, 0x3b40_0000, 0x3b40_0001, 0x36ff_ffff, 0x3700_0000,
        0x3700_0001, 0x37bf_ffff, 0x37c0_0000, 0x37c0_0001, 0x7f7f_ffff,
        0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffa0_0001,
        0x7fc0_0000, 0xffc0_0000,
    };

    for (std.enums.values(ir.low_float.Format)) |format| {
        var func = try lowFloatWrapper(allocator, format, false);
        defer func.deinit();
        var code = try LowFloatCode.init(allocator, &func);
        defer code.deinit();
        for (boundaries) |bits| {
            try std.testing.expectEqual(@as(u32, ir.low_float.encode(format, @bitCast(bits))), code.call(bits));
        }
        switch (format) {
            .bf16 => for (ir.low_float.bf16_encode_boundary_cases) |case| {
                try std.testing.expectEqual(@as(u32, case.expected), code.call(case.source));
            },
            .f8_e4m3 => for (ir.low_float.e4_encode_boundary_cases) |case| {
                try std.testing.expectEqual(@as(u32, case.expected), code.call(case.source));
                try std.testing.expectEqual(@as(u32, case.expected | 0x80), code.call(case.source | 0x8000_0000));
            },
            .f8_e5m2 => for (ir.low_float.e5_encode_boundary_cases) |case| {
                try std.testing.expectEqual(@as(u32, case.expected), code.call(case.source));
                try std.testing.expectEqual(@as(u32, case.expected | 0x80), code.call(case.source | 0x8000_0000));
            },
        }
        if (format != .bf16) for (ir.low_float.fp8_encode_special_cases) |case| {
            const expected = if (format == .f8_e4m3) case.e4 else case.e5;
            try std.testing.expectEqual(@as(u32, expected), code.call(case.source));
        };
        for (0..256) |exponent| {
            for ([_]u32{ 0, 0x8000_0000 }) |sign| {
                for (mantissas) |mantissa| {
                    const bits = sign | (@as(u32, @intCast(exponent)) << 23) | mantissa;
                    try std.testing.expectEqual(@as(u32, ir.low_float.encode(format, @bitCast(bits))), code.call(bits));
                }
            }
        }
    }
}

test "x86_64 native low float decode then encode follows reference NaN quieting" {
    const allocator = std.testing.allocator;
    for (std.enums.values(ir.low_float.Format)) |format| {
        var decode_func = try lowFloatWrapper(allocator, format, true);
        defer decode_func.deinit();
        var encode_func = try lowFloatWrapper(allocator, format, false);
        defer encode_func.deinit();
        var decode_code = try LowFloatCode.init(allocator, &decode_func);
        defer decode_code.deinit();
        var encode_code = try LowFloatCode.init(allocator, &encode_func);
        defer encode_code.deinit();
        const limit: usize = if (format == .bf16) 65536 else 256;
        for (0..limit) |raw| {
            const payload: u16 = @intCast(raw);
            const expected = ir.low_float.encode(format, try ir.low_float.decode(format, payload));
            try std.testing.expectEqual(@as(u32, expected), encode_code.call(decode_code.call(payload)));
        }
    }
}

test "x86_64 native low float memory path supports payload and f32 buffers" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const element_count = 5;
    const payload_values = [_]u16{ 0x00, 0x01, 0x3d, 0x7c, 0xff };
    const source_bits = [_]u32{ 0x0000_0000, 0x8000_0000, 0x3f88_0001, 0x7f80_0001, 0xff7f_ffff };
    for (std.enums.values(ir.low_float.Format)) |format| {
        var func = ir.function.Function.init(allocator);
        defer func.deinit();
        const ptr_t = try func.types.ptrGlobal();
        const payload_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = format.payloadBits() } });
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const block = try func.appendBlock();
        const decode_ptr = try func.appendBlockParam(block, ptr_t);
        const float_out_ptr = try func.appendBlockParam(block, ptr_t);
        const float_in_ptr = try func.appendBlockParam(block, ptr_t);
        const encode_ptr = try func.appendBlockParam(block, ptr_t);
        const payload_bytes: usize = format.payloadBits() / 8;
        for (0..element_count) |index| {
            const payload_offset: i64 = @intCast(index * payload_bytes);
            const float_offset: i64 = @intCast(index * @sizeOf(u32));
            const payload_at = if (index == 0) decode_ptr else try func.appendArithImm(block, ptr_t, .add, decode_ptr, payload_offset);
            const float_out_at = if (index == 0) float_out_ptr else try func.appendArithImm(block, ptr_t, .add, float_out_ptr, float_offset);
            const float_in_at = if (index == 0) float_in_ptr else try func.appendArithImm(block, ptr_t, .add, float_in_ptr, float_offset);
            const encode_at = if (index == 0) encode_ptr else try func.appendArithImm(block, ptr_t, .add, encode_ptr, payload_offset);
            const payload = try func.appendInst(block, payload_t, .{ .load = .{ .ptr = payload_at } });
            const decoded = try func.appendInst(block, f32_t, .{ .decode_low_float = .{ .format = format, .value = payload } });
            try func.appendStore(block, decoded, float_out_at);
            const source = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = float_in_at } });
            const encoded = try func.appendInst(block, payload_t, .{ .encode_low_float = .{ .format = format, .value = source } });
            try func.appendStore(block, encoded, encode_at);
        }
        func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

        const code = try isel.selectFunction(allocator, &func);
        defer allocator.free(code);
        var buffer = try jit.CodeBuffer.map(code);
        defer buffer.deinit();
        const run = buffer.entry(*const fn (*const u8, *u32, *const u32, *u8) callconv(.c) void, 0);
        var input_storage = [_]u8{0xaa} ++ @as([element_count * 2]u8, @splat(0));
        var decoded_bits: [element_count]u32 = @splat(0);
        var output_storage: [(element_count * 2)]u8 = @splat(0);
        for (payload_values, 0..) |payload_value, index| {
            input_storage[1 + index * payload_bytes] = @truncate(payload_value);
            if (format == .bf16) input_storage[2 + index * payload_bytes] = @truncate(payload_value >> 8);
        }
        run(&input_storage[1], &decoded_bits[0], &source_bits[0], &output_storage[0]);
        for (payload_values, source_bits, 0..) |payload_value, source, index| {
            try std.testing.expectEqual(@as(u32, @bitCast(try ir.low_float.decode(format, payload_value))), decoded_bits[index]);
            const expected = ir.low_float.encode(format, @bitCast(source));
            try std.testing.expectEqual(@as(u8, @truncate(expected)), output_storage[index * payload_bytes]);
            if (format == .bf16) try std.testing.expectEqual(@as(u8, @truncate(expected >> 8)), output_storage[index * payload_bytes + 1]);
        }
    }
}

test "x86_64 native low float expansion survives integer spill pressure" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var func = ir.function.Function.init(allocator);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const input = try func.appendBlockParam(block, u32_t);
    var values: [24]ir.function.Value = undefined;
    for (&values, 0..) |*slot, index| {
        const salt = try func.appendInst(block, u32_t, .{ .iconst = @as(i64, @intCast(index * 0x10203)) });
        const bits = try func.appendInst(block, u32_t, .{ .arith = .{ .op = .bit_xor, .lhs = input, .rhs = salt } });
        const source = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = bits } });
        const format: ir.low_float.Format = @fromBackingInt(@intCast(index % 3));
        const payload_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = format.payloadBits() } });
        const encoded = try func.appendInst(block, payload_t, .{ .encode_low_float = .{ .format = format, .value = source } });
        slot.* = try func.appendInst(block, u32_t, .{ .convert = .{ .value = encoded } });
    }
    var result = values[0];
    for (values[1..]) |value| {
        result = try func.appendInst(block, u32_t, .{ .arith = .{ .op = .bit_xor, .lhs = result, .rhs = value } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });

    var code = try LowFloatCode.init(allocator, &func);
    defer code.deinit();
    const inputs = [_]u32{ 0, 0x3f80_8001, 0x7f80_0001, 0xff7f_ffff };
    for (inputs) |input_bits| {
        var expected: u32 = 0;
        for (0..values.len) |index| {
            const format: ir.low_float.Format = @fromBackingInt(@intCast(index % 3));
            const bits = input_bits ^ @as(u32, @intCast(index * 0x10203));
            expected ^= ir.low_float.encode(format, @bitCast(bits));
        }
        try std.testing.expectEqual(expected, code.call(input_bits));
    }
}

test "x86_64 native NVFP4 packed memory crosses a scale block and preserves its tail sibling" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const element_count = 19;
    const packed_count = (element_count + 1) / 2;
    var func = ir.function.Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const packed_input = try func.appendBlockParam(block, ptr_t);
    const scales = try func.appendBlockParam(block, ptr_t);
    const global_bits = try func.appendBlockParam(block, u32_t);
    const decoded_output = try func.appendBlockParam(block, ptr_t);
    const float_input = try func.appendBlockParam(block, ptr_t);
    const packed_output = try func.appendBlockParam(block, ptr_t);
    const global_scale_value = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = global_bits } });
    for (0..element_count) |index| {
        const packed_at = if (index < 2) packed_input else try func.appendArithImm(block, ptr_t, .add, packed_input, @intCast(index / 2));
        const scale_at = if (index < 16) scales else try func.appendArithImm(block, ptr_t, .add, scales, @intCast(index / 16));
        const packed_byte = try func.appendInst(block, u8_t, .{ .load = .{ .ptr = packed_at } });
        const packed_wide = try func.appendInst(block, u32_t, .{ .convert = .{ .value = packed_byte } });
        const positioned = if (index & 1 == 0)
            packed_wide
        else
            try func.appendArithImm(block, u32_t, .shr, packed_wide, 4);
        const nibble_wide = try func.appendArithImm(block, u32_t, .bit_and, positioned, 0x0f);
        const nibble = try func.appendInst(block, u8_t, .{ .convert = .{ .value = nibble_wide } });
        const block_scale = try func.appendInst(block, u8_t, .{ .load = .{ .ptr = scale_at } });
        const decoded = try func.appendInst(block, f32_t, .{ .dequantize_nvfp4 = .{
            .value = nibble,
            .block_scale = block_scale,
            .global_scale = global_scale_value,
            .block_application = .multiply,
            .global_application = .divide,
        } });
        const decoded_at = if (index == 0) decoded_output else try func.appendArithImm(block, ptr_t, .add, decoded_output, @intCast(index * 4));
        try func.appendStore(block, decoded, decoded_at);

        const float_at = if (index == 0) float_input else try func.appendArithImm(block, ptr_t, .add, float_input, @intCast(index * 4));
        const source = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = float_at } });
        const encoded = try func.appendInst(block, u8_t, .{ .quantize_nvfp4 = .{
            .value = source,
            .block_scale = block_scale,
            .global_scale = global_scale_value,
            .block_application = .divide,
            .global_application = .multiply,
        } });
        const encoded_wide = try func.appendInst(block, u32_t, .{ .convert = .{ .value = encoded } });
        const output_at = if (index < 2) packed_output else try func.appendArithImm(block, ptr_t, .add, packed_output, @intCast(index / 2));
        const old_byte = try func.appendInst(block, u8_t, .{ .load = .{ .ptr = output_at } });
        const old_wide = try func.appendInst(block, u32_t, .{ .convert = .{ .value = old_byte } });
        const preserved = try func.appendArithImm(block, u32_t, .bit_and, old_wide, if (index & 1 == 0) 0xf0 else 0x0f);
        const placed = if (index & 1 == 0)
            encoded_wide
        else
            try func.appendArithImm(block, u32_t, .shl, encoded_wide, 4);
        const combined = try func.appendInst(block, u32_t, .{ .arith = .{ .op = .bit_or, .lhs = preserved, .rhs = placed } });
        const output_byte = try func.appendInst(block, u8_t, .{ .convert = .{ .value = combined } });
        try func.appendStore(block, output_byte, output_at);
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

    const code = try isel.selectFunction(allocator, &func);
    defer allocator.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const run = buffer.entry(*const fn (*const u8, *const u8, u32, *u32, *const u32, *u8) callconv(.c) void, 0);
    const packed_values = [_]u8{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x21, 0x43 };
    const scale_values = [_]u8{ 0x39, 0xb8 };
    const global_scale_bits: u32 = 0x3f40_0000;
    const source_bits = [_]u32{
        0x0000_0000, 0x8000_0000, 0x3e80_0000, 0x3e80_0001, 0x3f40_0000,
        0x3f40_0001, 0x3fa0_0000, 0x3fa0_0001, 0x3fe0_0000, 0x4020_0000,
        0x4060_0000, 0x40a0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000,
        0xff80_0000, 0x7f80_0001, 0xff80_0001, 0x7fc0_1234,
    };
    var decoded_bits: [element_count]u32 = @splat(0);
    var output: [packed_count]u8 = @splat(0xa5);
    var expected_output = output;
    run(&packed_values[0], &scale_values[0], global_scale_bits, &decoded_bits[0], &source_bits[0], &output[0]);
    const global_scale: f32 = @bitCast(global_scale_bits);
    for (0..element_count) |index| {
        const payload = if (index & 1 == 0) packed_values[index / 2] & 0x0f else packed_values[index / 2] >> 4;
        const scale = scale_values[index / 16];
        const expected_decoded = ir.nvfp4.dequantize(payload, scale, global_scale, .multiply, .divide);
        if (std.math.isNan(expected_decoded)) {
            try std.testing.expect(std.math.isNan(@as(f32, @bitCast(decoded_bits[index]))));
        } else {
            try std.testing.expectEqual(@as(u32, @bitCast(expected_decoded)), decoded_bits[index]);
        }
        const encoded = ir.nvfp4.quantize(@bitCast(source_bits[index]), scale, global_scale, .divide, .multiply);
        if (index & 1 == 0) {
            expected_output[index / 2] = (expected_output[index / 2] & 0xf0) | encoded;
        } else {
            expected_output[index / 2] = (expected_output[index / 2] & 0x0f) | (encoded << 4);
        }
    }
    try std.testing.expectEqualSlices(u8, &expected_output, &output);
    try std.testing.expectEqual(@as(u8, 0xa0), output[packed_count - 1] & 0xf0);
}

test "x86_64 native NVFP4 expansion survives integer and float spill pressure" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const lane_count = 24;
    const block_scales = [_]u8{ 0x38, 0x39, 0xb8, 0x40 };
    var func = ir.function.Function.init(allocator);
    defer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const input = try func.appendBlockParam(block, u32_t);
    const global_bits = try func.appendInst(block, u32_t, .{ .iconst = 0x3fc0_0000 });
    const global_scale = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = global_bits } });

    // Define every carrier before conversion so the source bank exceeds the GPR
    // set. Keep every decoded result alive until the second loop so the f32 bank
    // independently exceeds the XMM set. Wimmer starts fresh definitions in
    // registers; the allocator hook therefore observes later spill segments.
    var carriers: [lane_count]ir.function.Value = undefined;
    var scales: [lane_count]ir.function.Value = undefined;
    for (0..lane_count) |index| {
        const salt = try func.appendInst(block, u32_t, .{ .iconst = @as(i64, @intCast(index * 0x10203)) });
        const mixed = try func.appendInst(block, u32_t, .{ .arith = .{ .op = .bit_xor, .lhs = input, .rhs = salt } });
        carriers[index] = try func.appendInst(block, u8_t, .{ .convert = .{ .value = mixed } });
        scales[index] = try func.appendInst(block, u8_t, .{ .iconst = block_scales[index % block_scales.len] });
    }

    var decoded: [lane_count]ir.function.Value = undefined;
    for (0..lane_count) |index| {
        const block_application: ir.nvfp4.ScaleApplication = if (index & 1 == 0) .multiply else .divide;
        const global_application: ir.nvfp4.ScaleApplication = if (index & 2 == 0) .multiply else .divide;
        decoded[index] = try func.appendInst(block, f32_t, .{ .dequantize_nvfp4 = .{
            .value = carriers[index],
            .block_scale = scales[index],
            .global_scale = global_scale,
            .block_application = block_application,
            .global_application = global_application,
        } });
    }

    var encoded: [lane_count]ir.function.Value = undefined;
    for (0..lane_count) |index| {
        const block_application: ir.nvfp4.ScaleApplication = if (index & 1 == 0) .multiply else .divide;
        const global_application: ir.nvfp4.ScaleApplication = if (index & 2 == 0) .multiply else .divide;
        const payload = try func.appendInst(block, u8_t, .{ .quantize_nvfp4 = .{
            .value = decoded[index],
            .block_scale = scales[index],
            .global_scale = global_scale,
            .block_application = block_application,
            .global_application = global_application,
        } });
        encoded[index] = try func.appendInst(block, u32_t, .{ .convert = .{ .value = payload } });
    }
    var digest = encoded[0];
    for (encoded[1..]) |payload| {
        digest = try func.appendInst(block, u32_t, .{ .arith = .{ .op = .bit_xor, .lhs = digest, .rhs = payload } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(digest) });

    const spills = try isel.nvFp4SpillCountsForTest(allocator, &func);
    try std.testing.expect(spills.integer > 0);
    try std.testing.expect(spills.float > 0);
    var code = try LowFloatCode.init(allocator, &func);
    defer code.deinit();
    const inputs = [_]u32{ 0, 0x1234_5678, 0xffff_ffff };
    for (inputs) |input_bits| {
        var expected: u32 = 0;
        for (0..lane_count) |index| {
            const carrier: u8 = @truncate(input_bits ^ @as(u32, @intCast(index * 0x10203)));
            const block_scale = block_scales[index % block_scales.len];
            const block_application: ir.nvfp4.ScaleApplication = if (index & 1 == 0) .multiply else .divide;
            const global_application: ir.nvfp4.ScaleApplication = if (index & 2 == 0) .multiply else .divide;
            const value = ir.nvfp4.dequantize(carrier, block_scale, @bitCast(@as(u32, 0x3fc0_0000)), block_application, global_application);
            expected ^= ir.nvfp4.quantize(value, block_scale, @bitCast(@as(u32, 0x3fc0_0000)), block_application, global_application);
        }
        try std.testing.expectEqual(expected, code.call(input_bits));
    }
}

test "module disasm: linked functions get labels and a resolved, named call" {
    const a = std.testing.allocator;
    const i32k = ir.types.TypeKind{ .int = .{ .signedness = .signed, .bits = 32 } };

    var g = ir.function.Function.init(a);
    defer g.deinit();
    const gi = try g.types.intern(i32k);
    const gb = try g.appendBlock();
    const gx = try g.appendBlockParam(gb, gi);
    const gm = try g.appendArithImm(gb, gi, .mul, gx, 3);
    g.setTerminator(gb, .{ .ret = ir.function.Ret.one(gm) });

    var f = ir.function.Function.init(a);
    defer f.deinit();
    const fi = try f.types.intern(i32k);
    const fb = try f.appendBlock();
    const fa = try f.appendBlockParam(fb, fi);
    const fbp = try f.appendBlockParam(fb, fi);
    const called = try f.appendCall(fb, fi, "helper", &.{fa});
    const fsum = try f.appendInst(fb, fi, .{ .arith = .{ .op = .add, .lhs = called, .rhs = fbp } });
    f.setTerminator(fb, .{ .ret = ir.function.Ret.one(fsum) });

    var module = link.Module{};
    defer module.deinit(a);
    try module.addFunction(a, "helper", &g);
    try module.addFunction(a, "main", &f);
    var linked = try link.compileModule(a, &module);
    defer linked.deinit(a);

    const syms = try a.alloc(disasm.Sym, linked.symbols.len);
    defer a.free(syms);
    for (linked.symbols, 0..) |s, i| syms[i] = .{ .name = s.name, .offset = s.offset };
    const text = try disasm.formatModule(a, linked.code, syms);
    defer a.free(text);

    try std.testing.expect(std.mem.indexOf(u8, text, "helper:\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "main:\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "  <helper>") != null); // resolved call
}

test "x86_64 copy coalescing: max + accumulate stay bit-exact on qemu-x86_64" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const i32_t_kind = ir.types.TypeKind{ .int = .{ .signedness = .signed, .bits = 32 } };

    // max(x,y): the exact if/else block-param shape whose codegen coalescing changed.
    {
        const inputs = [_][2]i64{ .{ 5, 3 }, .{ 3, 5 }, .{ -7, -2 }, .{ 0, 0 }, .{ 100, -100 }, .{ -100, 100 }, .{ 1, 1 } };
        for (inputs) |in| {
            var func = ir.function.Function.init(a);
            defer func.deinit();
            const i32_t = try func.types.intern(i32_t_kind);
            const bool_t = try func.types.intern(.bool);
            const e = try func.appendBlock();
            const x = try func.appendBlockParam(e, i32_t);
            const y = try func.appendBlockParam(e, i32_t);
            const m = try func.appendBlock();
            const r = try func.appendBlockParam(m, i32_t);
            const c = try func.appendInst(e, bool_t, .{ .icmp = .{ .op = .gt, .lhs = x, .rhs = y } });
            try func.appendIf(e, c, .{ .target = m, .args = &.{x} }, .{ .target = m, .args = &.{y} });
            func.setTerminator(m, .{ .ret = ir.function.Ret.one(r) });
            const want: i64 = @max(in[0], in[1]);
            try harness.expectRunFull(io, a, &func, &in, want, harness.qemu);
        }
    }

    // Accumulate: s=0; for i in 0..n: s += (b>i) ; a loop-carried block-param + bool convert.
    {
        const params = [_][2]i64{ .{ 3, 5 }, .{ 5, 2 }, .{ 0, 9 }, .{ 6, 3 }, .{ 4, 4 } };
        for (params) |p| {
            const n = p[0];
            const b = p[1];
            var func = ir.function.Function.init(a);
            defer func.deinit();
            const i32_t = try func.types.intern(i32_t_kind);
            const bool_t = try func.types.intern(.bool);
            const entry = try func.appendBlock();
            const na = try func.appendBlockParam(entry, i32_t);
            const nb = try func.appendBlockParam(entry, i32_t);
            const head = try func.appendBlock();
            const hi = try func.appendBlockParam(head, i32_t); // i
            const hs = try func.appendBlockParam(head, i32_t); // s
            const body = try func.appendBlock();
            const exit = try func.appendBlock();
            const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
            try func.setJump(entry, head, &.{ zero, zero });
            const cond = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hi, .rhs = na } });
            try func.appendIf(head, cond, .{ .target = body, .args = &.{} }, .{ .target = exit, .args = &.{} });
            const gt = try func.appendInst(body, bool_t, .{ .icmp = .{ .op = .gt, .lhs = nb, .rhs = hi } });
            const gti = try func.appendInst(body, i32_t, .{ .convert = .{ .value = gt } });
            const ns = try func.appendInst(body, i32_t, .{ .arith = .{ .op = .add, .lhs = hs, .rhs = gti } });
            const one = try func.appendInst(body, i32_t, .{ .iconst = 1 });
            const ni = try func.appendInst(body, i32_t, .{ .arith = .{ .op = .add, .lhs = hi, .rhs = one } });
            try func.setJump(body, head, &.{ ni, ns });
            func.setTerminator(exit, .{ .ret = ir.function.Ret.one(hs) });
            var want: i64 = 0;
            var i: i64 = 0;
            while (i < n) : (i += 1) {
                if (b > i) want += 1;
            }
            try harness.expectRunFull(io, a, &func, &.{ n, b }, want, harness.qemu);
        }
    }
}

test "x86-64 cases run natively in-process (skips off x86-64)" {
    try cases.runAll(std.testing.io, std.testing.allocator, harness.native);
}

test "a rodata global read via global_addr runs in-process through native.jitModuleData (skips off x86-64)" {
    // Same module as the qemu test in qemu.zig, run through `harness.runModuleData`'s
    // native path (real only on an x86-64 host). `native.jitModuleData` maps code and
    // rodata for real, and patches the `.pcrel_lea` reloc through the x86-64
    // `applyGlobalReloc`. This exercises the exact in-process JIT path that production
    // callers use, as opposed to qemu.zig's static, harness-only reloc resolution.
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const i32k = ir.types.TypeKind{ .int = .{ .signedness = .signed, .bits = 32 } };

    var main_f = ir.function.Function.init(allocator);
    defer main_f.deinit();
    {
        const t = try main_f.types.intern(i32k);
        const ptr_t = try main_f.types.ptrGlobal();
        const b = try main_f.appendBlock();
        const g = try main_f.appendGlobalAddr(b, ptr_t, "K");
        const v = try main_f.appendInst(b, t, .{ .load = .{ .ptr = g } });
        main_f.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });
    }
    const k_bytes = [_]u8{ 42, 0, 0, 0 };
    var module: link.Module = .{};
    defer module.deinit(allocator);
    try module.addFunction(allocator, "main", &main_f);
    try module.addData(allocator, "K", &k_bytes);

    try std.testing.expectEqual(@as(u8, 42), try harness.runModuleData(io, allocator, &module, &.{}, harness.native));
}

test "codegen+disasm round-trip: integer add" {
    // Compile x86-64 and assert the disassembled listing: checks instruction selection and
    // register allocation at the instruction level, and runs on any host (no execution).
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    const y = try func.appendBlockParam(e, i32_t);
    const s = try func.appendInst(e, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    func.setTerminator(e, .{ .ret = ir.function.Ret.one(s) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    // The add result reuses the dying `x` register (two-address `x += y`), and one move
    // carries it to rax for the return.
    try std.testing.expectEqualStrings(
        \\0000: add edi, esi
        \\0002: mov rax, rdi
        \\0005: ret
        \\
    , text);
}

test "codegen+disasm round-trip: control flow (max via if/else)" {
    // Exercises the disassembler on real setcc/movzx/test and a short jcc.
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    const y = try func.appendBlockParam(e, i32_t);
    const m = try func.appendBlock();
    const r = try func.appendBlockParam(m, i32_t);
    const c = try func.appendInst(e, bool_t, .{ .icmp = .{ .op = .gt, .lhs = x, .rhs = y } });
    try func.appendIf(e, c, .{ .target = m, .args = &.{x} }, .{ .target = m, .args = &.{y} });
    func.setTerminator(m, .{ .ret = ir.function.Ret.one(r) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    // The shared Wimmer allocator SPLITS the two critical edges e->m. With block-param
    // coalescing on, the join parameter `r` lands on `rdi` (the first arm's incoming value
    // `x`, already in rdi), so the `x` forwarding block is empty and emits no code. The `y`
    // arm carries its value with a single `mov rdi, rsi` and falls into the join.
    try std.testing.expectEqualStrings(
        \\0000: cmp edi, esi
        \\0002: setg al
        \\0006: movzx rax, al
        \\000a: test rax, rax
        \\000d: jne .+3
        \\000f: mov rdi, rsi
        \\0012: mov rax, rdi
        \\0015: ret
        \\
    , text);
}

test "x86_64 selectFunctionForModel with an inert-fusion model is byte-identical to selectFunction" {
    // Reuses the icmp/if builder above: it is exactly the shape the cmp_branch fold targets.
    // Now that the fold reads `caps.fuse_cmp_branch` (see the cmp_branch fold tests below),
    // cascadelake-sp's real fusion table (cmp_branch on) DIVERGES from plain `selectFunction`
    // on this shape. That divergence is covered by the fold's own tests. This test keeps the
    // narrower guard that still matters: a model whose fusion table is EMPTY (caps all read
    // false) must stay byte-identical to plain, covering the off end of `capsForModel`.
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    const y = try func.appendBlockParam(e, i32_t);
    const m = try func.appendBlock();
    const r = try func.appendBlockParam(m, i32_t);
    const c = try func.appendInst(e, bool_t, .{ .icmp = .{ .op = .gt, .lhs = x, .rhs = y } });
    try func.appendIf(e, c, .{ .target = m, .args = &.{x} }, .{ .target = m, .args = &.{y} });
    func.setTerminator(m, .{ .ret = ir.function.Ret.one(r) });

    const plain = try isel.selectFunction(a, &func);
    defer a.free(plain);

    var inert = mm.modelFor(.@"cascadelake-sp").*; // a shallow copy: same model, empty fusion table
    inert.fusion = &.{};
    const tuned_inert = try isel.selectFunctionForModel(a, &func, &inert);
    defer a.free(tuned_inert);
    try std.testing.expectEqualSlices(u8, plain, tuned_inert);
}

// --- cmp_branch fold (fuse `cmp; setcc; ...; test; jcc` into `cmp; jcc`) -------------------------

const CmpOp = ir.function.CmpOp;

/// Build `f(a, b) -> i64 { if (a <op> b) return 100 else return 200 }`, with `a`/`b` typed at
/// `bits` width and `signed` signedness. This is exactly the shape `fusesIntoNextIf` targets (a
/// single-use icmp immediately followed by the `if` that tests it), so compiling the SAME
/// function plain vs cascadelake-sp-tuned exercises the unfused vs fused path on one IR.
fn buildCmpBranchIf(allocator: std.mem.Allocator, op: CmpOp, signed: bool, bits: u16) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = if (signed) .signed else .unsigned, .bits = bits } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const a = try func.appendBlockParam(entry, t);
    const b = try func.appendBlockParam(entry, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = op, .lhs = a, .rhs = b } });
    try func.appendIf(entry, c, .{ .target = then_b }, .{ .target = else_b });
    const yes = try func.appendInst(then_b, i64_t, .{ .iconst = 100 });
    func.setTerminator(then_b, .{ .ret = ir.function.Ret.one(yes) });
    const no = try func.appendInst(else_b, i64_t, .{ .iconst = 200 });
    func.setTerminator(else_b, .{ .ret = ir.function.Ret.one(no) });
    return func;
}

/// The golden model for `a <op> b` at `bits`/`signed`, independent of any codegen: truncates both
/// operands to `bits` (masking away anything a narrower IR type would never see) and interprets
/// them per `signed` before applying `op`. Backs the differential test's expected value so a bug
/// that made BOTH the plain and the fused path agreeably wrong would still be caught (a plain
/// fused-vs-plain comparison alone could not).
fn evalCmp(op: CmpOp, signed: bool, bits: u16, a: i64, b: i64) bool {
    const mask: u64 = if (bits >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(bits)) - 1;
    const au: u64 = @as(u64, @bitCast(a)) & mask;
    const bu: u64 = @as(u64, @bitCast(b)) & mask;
    if (!signed) return cmpGeneric(u64, op, au, bu);
    // Sign-extend the masked `bits`-wide value back to a full i64 for a signed comparison.
    if (bits >= 64) return cmpGeneric(i64, op, a, b);
    const shift: u6 = @intCast(64 - bits);
    const ai: i64 = @as(i64, @bitCast(au << shift)) >> shift;
    const bi: i64 = @as(i64, @bitCast(bu << shift)) >> shift;
    return cmpGeneric(i64, op, ai, bi);
}

fn cmpGeneric(comptime T: type, op: CmpOp, a: T, b: T) bool {
    return switch (op) {
        .eq => a == b,
        .ne => a != b,
        .lt => a < b,
        .le => a <= b,
        .gt => a > b,
        .ge => a >= b,
    };
}

/// Run `code` on `backend`, returning its result byte, or null when that backend is unavailable
/// (native off an x86-64 host, or qemu not on PATH).
fn runCmpBranchOn(io: std.Io, allocator: std.mem.Allocator, code: []const u8, args: []const i64, backend: harness.Backend) !?u8 {
    return harness.runCodeInt(io, allocator, code, args, backend) catch |e| switch (e) {
        error.SkipZigTest => null,
        else => return e,
    };
}

/// Like `runCmpBranchOn`, but returns the FULL i64 result (no mod-256 truncation): used by the
/// reduction-loop differential, whose sums grow past 255.
fn runCmpBranchOnFull(io: std.Io, allocator: std.mem.Allocator, code: []const u8, args: []const i64, backend: harness.Backend) !?i64 {
    return harness.runCodeIntFull(io, allocator, code, args, backend) catch |e| switch (e) {
        error.SkipZigTest => null,
        else => return e,
    };
}

/// Compile `func` PLAIN and tuned to cascadelake-sp (cmp_branch on), then run BOTH builds with
/// `args` under every available backend (native in-process on an x86-64 host, qemu-x86_64
/// elsewhere), asserting both equal `want` (a 100/200 low byte, per `buildCmpBranchIf`). Comparing
/// each build against the independently-computed `want` (not just against each other) also catches
/// a shared miscompile that happened to agree. Skips only if neither backend is available.
fn expectCmpBranchFused(io: std.Io, allocator: std.mem.Allocator, func: *const ir.function.Function, args: []const i64, want: u8) !void {
    const plain = try isel.selectFunction(allocator, func);
    defer allocator.free(plain);
    const tuned = try isel.selectFunctionForModel(allocator, func, mm.modelFor(.@"cascadelake-sp"));
    defer allocator.free(tuned);

    var ran = false;
    for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
        const p = try runCmpBranchOn(io, allocator, plain, args, backend);
        const t = try runCmpBranchOn(io, allocator, tuned, args, backend);
        if (p) |pv| {
            try std.testing.expectEqual(want, pv);
            ran = true;
        }
        if (t) |tv| {
            try std.testing.expectEqual(want, tv);
            ran = true;
        }
    }
    if (!ran) return error.SkipZigTest;
}

test "x86_64 cmp_branch fold: if(icmp) is execution-equivalent to plain across ops/signs/widths" {
    const a = std.testing.allocator;
    const ops = [_]CmpOp{ .lt, .le, .gt, .ge, .eq, .ne };
    // Equal, ordinary less/greater, negative-signed, and an unsigned-wraparound pair (-1 reads as
    // all-ones: huge unsigned, -1 signed).
    const pairs = [_][2]i64{
        .{ 3, 7 },
        .{ 7, 3 },
        .{ 5, 5 },
        .{ -5, 2 },
        .{ 2, -5 },
        .{ -1, 1 },
    };
    for (ops) |op| {
        for ([_]bool{ true, false }) |signed| {
            for ([_]u16{ 32, 64 }) |bits| {
                var func = try buildCmpBranchIf(a, op, signed, bits);
                defer func.deinit();
                for (pairs) |p| {
                    const want: u8 = if (evalCmp(op, signed, bits, p[0], p[1])) 100 else 200;
                    try expectCmpBranchFused(std.testing.io, a, &func, &.{ p[0], p[1] }, want);
                }
                if (bits == 64) {
                    // High-bit i64 pair: a 32-bit `cmp` (mismeasuring only the low 32 bits) would
                    // see 0 vs 1 and get this backwards. Only a width-aware 64-bit compare is
                    // correct here, on both the fused and unfused paths.
                    const hi_a: i64 = 0x1_0000_0000;
                    const want: u8 = if (evalCmp(op, signed, bits, hi_a, 1)) 100 else 200;
                    try expectCmpBranchFused(std.testing.io, a, &func, &.{ hi_a, 1 }, want);
                }
            }
        }
    }
}

test "x86_64 cmp_branch fold: tuned build emits cmp+jcc with no setcc, plain keeps setcc+test" {
    // The fail-first signal: without the fold reading `caps.fuse_cmp_branch`, a tuned build of
    // this exact shape stays byte-identical to plain (still setcc+test+jne), so this structural
    // check is what actually distinguishes "fold implemented" from "fold absent" (the execution
    // differential above passes trivially either way, since both paths compute the same result).
    const a = std.testing.allocator;
    var func = try buildCmpBranchIf(a, .gt, true, 32);
    defer func.deinit();

    const plain = try isel.selectFunction(a, &func);
    defer a.free(plain);
    const plain_text = try disasm.format(a, plain);
    defer a.free(plain_text);
    try std.testing.expect(std.mem.indexOf(u8, plain_text, "setg") != null); // baseline: boolean materialized
    try std.testing.expect(std.mem.indexOf(u8, plain_text, "test") != null); // baseline: boolean re-tested

    const tuned = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned);
    const tuned_text = try disasm.format(a, tuned);
    defer a.free(tuned_text);
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "cmp ") != null); // the compare survives
    // Fused conditional branch on signed gt, or its inverse when the else edge falls through.
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "jg ") != null or std.mem.indexOf(u8, tuned_text, "jle ") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "setg") == null); // no boolean materialized
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "movzx") == null); // no zero-extend of a boolean
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "test") == null); // no re-test of a boolean
}

test "x86_64 cmp_branch fold: a multi-use icmp does NOT fuse (boolean still materialized, correct result)" {
    // The icmp result feeds BOTH a select and the if condition, so it is not single-use: fusion
    // must be declined (the select would otherwise read a boolean that was never produced).
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const tb = try func.appendBlock();
    const eb = try func.appendBlock();
    const av = try func.appendBlockParam(entry, t);
    const bv = try func.appendBlockParam(entry, t);
    const xtb = try func.appendBlockParam(tb, t);
    const xeb = try func.appendBlockParam(eb, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = av, .rhs = bv } });
    const m = try func.appendInst(entry, t, .{ .select = .{ .cond = c, .then = av, .@"else" = bv } }); // min, uses c
    try func.appendIf(entry, c, .{ .target = tb, .args = &.{m} }, .{ .target = eb, .args = &.{m} });
    const inc = try func.appendArithImm(tb, t, .add, xtb, 1);
    func.setTerminator(tb, .{ .ret = ir.function.Ret.one(inc) });
    func.setTerminator(eb, .{ .ret = ir.function.Ret.one(xeb) });

    const tuned = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned);
    const text = try disasm.format(a, tuned);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "setl") != null); // multi-use: fusion declined

    try harness.expectRun(std.testing.io, a, &func, &.{ 3, 7 }, 4, harness.qemu); // c true: m=min=3, tb -> 3+1
    try harness.expectRun(std.testing.io, a, &func, &.{ 7, 3 }, 3, harness.qemu); // c false: m=min=3, eb -> 3
}

test "x86_64 cmp_branch fold: an icmp not immediately before the if does NOT fuse" {
    // An instruction sits between the icmp and the if, so the icmp is not the immediately
    // preceding instruction: fusion is declined and the standard setcc;test path runs.
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const tb = try func.appendBlock();
    const eb = try func.appendBlock();
    const av = try func.appendBlockParam(entry, t);
    const bv = try func.appendBlockParam(entry, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = av, .rhs = bv } });
    const sum = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = av, .rhs = bv } }); // intervening
    try func.appendIf(entry, c, .{ .target = tb, .args = &.{sum} }, .{ .target = eb, .args = &.{sum} });
    const xtb = try func.appendBlockParam(tb, t);
    const xeb = try func.appendBlockParam(eb, t);
    func.setTerminator(tb, .{ .ret = ir.function.Ret.one(xtb) });
    func.setTerminator(eb, .{ .ret = ir.function.Ret.one(xeb) });

    const tuned = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned);
    const text = try disasm.format(a, tuned);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "setg") != null); // not immediately preceding -> no fusion

    try harness.expectRun(std.testing.io, a, &func, &.{ 7, 3 }, 10, harness.qemu); // both edges return a+b here
    try harness.expectRun(std.testing.io, a, &func, &.{ 3, 7 }, 10, harness.qemu);
}

// --- arith_branch fold (fuse a flag-setting `add`/`sub`/`bit_and` into its consumer branch,
// eliding the `cmp` that the cmp_branch fold would otherwise still emit) -------------------------

const ArithOp = ir.function.BinOp;

/// Build `f(a, b) -> i64 { s = a <op> b; if (s <cmp> 0) return 100 else return 200 }`, register-
/// form arith at i64 width. This is exactly the shape `fusesArithIntoBranch` targets: an arith
/// immediately followed by the single-use icmp-against-0 that `fusesIntoNextIf` already fuses,
/// immediately followed by the if that tests it.
fn buildArithBranchIfReg(allocator: std.mem.Allocator, op: ArithOp, cmp: CmpOp) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const av = try func.appendBlockParam(entry, i64_t);
    const bv = try func.appendBlockParam(entry, i64_t);
    // `zero` is created BEFORE the arith so the arith sits immediately before the icmp
    // (adjacency is what `fusesArithIntoBranch` requires). The icmp's rhs may reference an
    // `iconst` defined anywhere earlier in the block.
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const s = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = op, .lhs = av, .rhs = bv } });
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = cmp, .lhs = s, .rhs = zero } });
    try func.appendIf(entry, c, .{ .target = then_b }, .{ .target = else_b });
    const yes = try func.appendInst(then_b, i64_t, .{ .iconst = 100 });
    func.setTerminator(then_b, .{ .ret = ir.function.Ret.one(yes) });
    const no = try func.appendInst(else_b, i64_t, .{ .iconst = 200 });
    func.setTerminator(else_b, .{ .ret = ir.function.Ret.one(no) });
    return func;
}

/// Build `f(n) -> i64 { s = n <op> imm; if (s <cmp> 0) return 100 else return 200 }`, immediate-
/// form (`arith_imm`) arith at i64 width. `op` is `add` or `sub` only, per `fusesArithIntoBranch`'s
/// immediate scope (a `bit_and` immediate stays on the plain path).
fn buildArithBranchIfImm(allocator: std.mem.Allocator, op: ArithOp, imm: i64, cmp: CmpOp) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const n = try func.appendBlockParam(entry, i64_t);
    // `zero` is created BEFORE the arith, for the same adjacency reason as `buildArithBranchIfReg`.
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const s = try func.appendArithImm(entry, i64_t, op, n, imm);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = cmp, .lhs = s, .rhs = zero } });
    try func.appendIf(entry, c, .{ .target = then_b }, .{ .target = else_b });
    const yes = try func.appendInst(then_b, i64_t, .{ .iconst = 100 });
    func.setTerminator(then_b, .{ .ret = ir.function.Ret.one(yes) });
    const no = try func.appendInst(else_b, i64_t, .{ .iconst = 200 });
    func.setTerminator(else_b, .{ .ret = ir.function.Ret.one(no) });
    return func;
}

/// The golden model for `a <op> b <cmp> 0`, independent of any codegen: wrapping i64 arithmetic
/// (matching two's-complement hardware semantics, since Zig's plain `+`/`-` trap on overflow)
/// then an eq/ne test against 0. Backs the differential tests' expected value so a bug that made
/// BOTH the plain and the fused path agreeably wrong would still be caught.
fn evalArithBranch(op: ArithOp, cmp: CmpOp, a: i64, b: i64) bool {
    const s: i64 = switch (op) {
        .add => a +% b,
        .sub => a -% b,
        .bit_and => a & b,
        else => unreachable, // fusesArithIntoBranch admits only add/sub/bit_and
    };
    return switch (cmp) {
        .eq => s == 0,
        .ne => s != 0,
        else => unreachable, // fusesArithIntoBranch admits only eq/ne
    };
}

/// Compile `func` PLAIN and tuned to cascadelake-sp (cmp_branch AND arith_branch on), then run
/// BOTH builds with `args` under every available backend, asserting both equal `want` (a 100/200
/// low byte, per `buildArithBranchIfReg`/`buildArithBranchIfImm`). Comparing each build against
/// the independently-computed `want` (not just against each other) catches a shared miscompile
/// that happened to agree.
fn expectArithBranchFused(io: std.Io, allocator: std.mem.Allocator, func: *const ir.function.Function, args: []const i64, want: u8) !void {
    const plain = try isel.selectFunction(allocator, func);
    defer allocator.free(plain);
    const tuned = try isel.selectFunctionForModel(allocator, func, mm.modelFor(.@"cascadelake-sp"));
    defer allocator.free(tuned);

    var ran = false;
    for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
        const p = try runCmpBranchOn(io, allocator, plain, args, backend);
        const t = try runCmpBranchOn(io, allocator, tuned, args, backend);
        if (p) |pv| {
            try std.testing.expectEqual(want, pv);
            ran = true;
        }
        if (t) |tv| {
            try std.testing.expectEqual(want, tv);
            ran = true;
        }
    }
    if (!ran) return error.SkipZigTest;
}

test "x86_64 arith_branch fold: decrement-and-branch (n-1 != 0) is execution-equivalent to plain across a sweep" {
    const a = std.testing.allocator;
    var func = try buildArithBranchIfImm(a, .sub, 1, .ne);
    defer func.deinit();
    // n=1 -> 200 (s=0, ne false), n=5 -> 100 (s=4), n=0 -> 100 (s=-1), and an n whose decrement's
    // LOW 32 bits are zero but whose full 64-bit value is not (s = 0x1_0000_0000): only a width-
    // aware flag test gets this right, on both the fused and unfused paths.
    const ns = [_]i64{ 1, 5, 0, 0x1_0000_0001 };
    for (ns) |n| {
        const want: u8 = if (evalArithBranch(.sub, .ne, n, 1)) 100 else 200;
        try expectArithBranchFused(std.testing.io, a, &func, &.{n}, want);
    }
}

test "x86_64 arith_branch fold: add register (== 0) is execution-equivalent to plain across a sweep" {
    const a = std.testing.allocator;
    var func = try buildArithBranchIfReg(a, .add, .eq);
    defer func.deinit();
    const pairs = [_][2]i64{
        .{ 3, -3 }, // sum 0 -> eq true
        .{ 3, 4 }, // sum 7 -> eq false
        .{ 0x1_0000_0000, -0x1_0000_0000 }, // sum 0 at 64-bit width -> eq true
        .{ 0x1_0000_0000, 0 }, // sum 0x1_0000_0000: low 32 bits zero, but nonzero at 64-bit -> eq false
    };
    for (pairs) |p| {
        const want: u8 = if (evalArithBranch(.add, .eq, p[0], p[1])) 100 else 200;
        try expectArithBranchFused(std.testing.io, a, &func, &.{ p[0], p[1] }, want);
    }
}

test "x86_64 arith_branch fold: bit_and register (!= 0) is execution-equivalent to plain across a sweep" {
    const a = std.testing.allocator;
    var func = try buildArithBranchIfReg(a, .bit_and, .ne);
    defer func.deinit();
    const pairs = [_][2]i64{
        .{ 0xFF, 0xFF00 }, // and 0 -> ne false
        .{ 0xFF, 0x0F }, // and 0x0F -> ne true
        .{ 0x1_0000_0000, 0x1_0000_0000 }, // and = 0x1_0000_0000: zero at 32-bit, nonzero at 64-bit -> ne true
    };
    for (pairs) |p| {
        const want: u8 = if (evalArithBranch(.bit_and, .ne, p[0], p[1])) 100 else 200;
        try expectArithBranchFused(std.testing.io, a, &func, &.{ p[0], p[1] }, want);
    }
}

/// Whether `text` (a `disasm.format` listing) has a line containing `first` immediately followed
/// by a line containing `second` (adjacency, not just co-occurrence). Backs the structural checks
/// below: the arith_branch fold's whole point is that NOTHING (no `cmp`, no reload) sits between
/// the arith and the `jcc`.
fn hasAdjacentLines(text: []const u8, first: []const u8, second: []const u8) bool {
    var it = std.mem.splitScalar(u8, text, '\n');
    var prev: ?[]const u8 = null;
    while (it.next()) |line| {
        if (prev) |p| {
            if (std.mem.indexOf(u8, p, first) != null and std.mem.indexOf(u8, line, second) != null) return true;
        }
        prev = line;
    }
    return false;
}

test "x86_64 arith_branch fold: tuned build emits sub immediately followed by jne, no cmp at all" {
    // The fail-first signal: cmp_branch alone still emits a separate `cmp` before the `jne`
    // (it only elides the icmp's own setcc/test, not the compare itself). This structural check
    // is what actually distinguishes "arith_branch implemented" from "cmp_branch only" (the
    // execution differentials above pass trivially either way, since both paths compute the same
    // result).
    const a = std.testing.allocator;
    var func = try buildArithBranchIfImm(a, .sub, 1, .ne);
    defer func.deinit();

    const plain = try isel.selectFunction(a, &func);
    defer a.free(plain);
    const plain_text = try disasm.format(a, plain);
    defer a.free(plain_text);
    try std.testing.expect(std.mem.indexOf(u8, plain_text, "cmp ") != null or std.mem.indexOf(u8, plain_text, "test ") != null); // baseline: separate compare survives

    const tuned = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned);
    const tuned_text = try disasm.format(a, tuned);
    defer a.free(tuned_text);
    try std.testing.expect(std.mem.indexOf(u8, tuned_text, "cmp ") == null and std.mem.indexOf(u8, tuned_text, "test ") == null); // no separate compare anywhere
    // sub immediately followed by the branch on its flags, in either polarity
    try std.testing.expect(hasAdjacentLines(tuned_text, "sub ", "jne ") or hasAdjacentLines(tuned_text, "sub ", "je "));
}

test "x86_64 arith_branch fold: a multi-use arith result fuses, and its other readers still see it" {
    // The sub result feeds both the icmp and the edge args. The arith still runs as a plain
    // flag-setting sub, so the branch reads its flags and the edges read its register.
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const tb = try func.appendBlock();
    const eb = try func.appendBlock();
    const n = try func.appendBlockParam(entry, i64_t);
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const s = try func.appendArithImm(entry, i64_t, .sub, n, 1); // arith immediately before the icmp
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .ne, .lhs = s, .rhs = zero } });
    try func.appendIf(entry, c, .{ .target = tb, .args = &.{s} }, .{ .target = eb, .args = &.{s} }); // s used again
    const xtb = try func.appendBlockParam(tb, i64_t);
    const xeb = try func.appendBlockParam(eb, i64_t);
    func.setTerminator(tb, .{ .ret = ir.function.Ret.one(xtb) });
    func.setTerminator(eb, .{ .ret = ir.function.Ret.one(xeb) });

    const tuned = try isel.selectFunctionForModel(a, &func, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned);
    const text = try disasm.format(a, tuned);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "cmp ") == null);

    try harness.expectRun(std.testing.io, a, &func, &.{1}, 0, harness.qemu); // s=0, else edge carries s=0
    try harness.expectRun(std.testing.io, a, &func, &.{5}, 4, harness.qemu); // s=4, then edge carries s=4
}

test "x86_64 edge-arg spill: a loop nest with more carried ints than registers spills across the back-edge (qemu)" {
    // 20 accumulators plus i and n travel the loop as edge arguments, exceeding the 12 allocatable
    // gpr registers. An edge argument is `should_have_register`, so the parallel-move resolver spills
    // the excess to slots and reloads at the successor rather than over-demanding registers at the
    // single back-edge position. The result must still be exact, proving the slot-sourced edge move
    // is emitted correctly on this backend. a[k] = k+1, each incremented by i over i in 0..n, summed.
    const a = std.testing.allocator;
    const n_acc = 20;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const n = try func.appendBlockParam(entry, t);
    const iv0 = try func.appendInst(entry, t, .{ .iconst = 0 });
    var edge: [2 + n_acc]ir.function.Value = undefined;
    edge[0] = iv0;
    edge[1] = n;
    for (0..n_acc) |k| edge[2 + k] = try func.appendInst(entry, t, .{ .iconst = @intCast(k + 1) });
    try func.setJump(entry, header, &edge);

    const h_i = try func.appendBlockParam(header, t);
    const h_n = try func.appendBlockParam(header, t);
    var h_acc: [n_acc]ir.function.Value = undefined;
    for (0..n_acc) |k| h_acc[k] = try func.appendBlockParam(header, t);
    const cond = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_i, .rhs = h_n } });
    var then_args: [2 + n_acc]ir.function.Value = undefined;
    then_args[0] = h_i;
    then_args[1] = h_n;
    for (0..n_acc) |k| then_args[2 + k] = h_acc[k];
    var else_args: [n_acc]ir.function.Value = undefined;
    for (0..n_acc) |k| else_args[k] = h_acc[k];
    try func.appendIf(header, cond, .{ .target = body, .args = &then_args }, .{ .target = exit, .args = &else_args });

    const b_i = try func.appendBlockParam(body, t);
    const b_n = try func.appendBlockParam(body, t);
    var b_acc: [n_acc]ir.function.Value = undefined;
    for (0..n_acc) |k| b_acc[k] = try func.appendBlockParam(body, t);
    var next_edge: [2 + n_acc]ir.function.Value = undefined;
    next_edge[0] = try func.appendArithImm(body, t, .add, b_i, 1);
    next_edge[1] = b_n;
    for (0..n_acc) |k| next_edge[2 + k] = try func.appendInst(body, t, .{ .arith = .{ .op = .add, .lhs = b_acc[k], .rhs = b_i } });
    try func.setJump(body, header, &next_edge);

    var e_acc: [n_acc]ir.function.Value = undefined;
    for (0..n_acc) |k| e_acc[k] = try func.appendBlockParam(exit, t);
    var sum = e_acc[0];
    for (1..n_acc) |k| sum = try func.appendInst(exit, t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = e_acc[k] } });
    func.setTerminator(exit, .{ .ret = ir.function.Ret.one(sum) });

    for ([_]i64{ 0, 1, 5, 10, 37 }) |nv| {
        const got = harness.runFuncFull(std.testing.io, a, &func, &.{nv}, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const want: i64 = n_acc * (n_acc + 1) / 2 + @divTrunc(@as(i64, n_acc) * (nv * (nv - 1)), 2);
        try std.testing.expectEqual(want, got);
    }
}

// ---------------------------------------------------------------------------
// Full-width runners: `...Full` carries the WHOLE result via stdout (no mod-256 limit),
// unlike the plain runners above whose result is only the exit code's low byte.
// ---------------------------------------------------------------------------

test "x86_64 expectRunFull asserts the full 64-bit result, not just the low byte" {
    const a = std.testing.allocator;
    var f = ir.function.Function.init(a);
    defer f.deinit();
    const i64_t = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const b = try f.appendBlock();
    const c = try f.appendInst(b, i64_t, .{ .iconst = 0x1_0000_0100 });
    f.setTerminator(b, .{ .ret = ir.function.Ret.one(c) });

    // 0x1_0000_0100 and 0x0000_0100 share the low byte (0x00) but are very different i64
    // values: the OLD low-byte runner cannot tell them apart, the Full runner must.
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u64, @bitCast(@as(i64, 0x1_0000_0100))))));
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u64, @bitCast(@as(i64, 0x0000_0100))))));

    var ran = false;
    for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
        const byte = harness.runFunc(std.testing.io, a, &f, &.{}, backend) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        try std.testing.expectEqual(@as(u8, 0x00), byte); // the old runner's low byte is ambiguous
        try harness.expectRunFull(std.testing.io, a, &f, &.{}, 0x1_0000_0100, backend); // the Full runner is not
        ran = true;
    }
    if (!ran) return error.SkipZigTest; // no execution backend available (for example, qemu absent), nothing to assert
}

test "x86_64 expectRunFloatFull asserts the exact f32 bits, not just the low byte" {
    const a = std.testing.allocator;
    // 0x3F80_0100 and 0x0000_0100 (as f32 bit patterns) share the low byte (0x00) but are very
    // different f32 values.
    const full: f32 = @bitCast(@as(u32, 0x3F80_0100));
    const collide: f32 = @bitCast(@as(u32, 0x0000_0100));
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u32, @bitCast(full)))));
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u32, @bitCast(collide)))));
    try std.testing.expect(full != collide);

    var f = ir.function.Function.init(a);
    defer f.deinit();
    const t = try f.types.intern(.{ .float = .f32 });
    const b = try f.appendBlock();
    const x = try f.appendBlockParam(b, t);
    f.setTerminator(b, .{ .ret = ir.function.Ret.one(x) });

    // The OLD low-byte runner cannot tell `full` from `collide`: both truncate to 0x00.
    try std.testing.expectEqual(@as(u8, 0x00), try harness.runFloatFunc(std.testing.io, a, &f, &.{full}, harness.qemu));
    // The new Full runner asserts the exact bits.
    try harness.expectRunFloatFull(std.testing.io, a, &f, &.{full}, full, harness.qemu);
}

test "x86_64 expectRunDoubleFull asserts the exact f64 bits, not just the low byte" {
    const a = std.testing.allocator;
    // 0x3FF0_0000_0000_0100 and 0x0000_0000_0000_0100 (as f64 bit patterns) share the low byte
    // (0x00) but are very different f64 values.
    const full: f64 = @bitCast(@as(u64, 0x3FF0_0000_0000_0100));
    const collide: f64 = @bitCast(@as(u64, 0x0000_0000_0000_0100));
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u64, @bitCast(full)))));
    try std.testing.expectEqual(@as(u8, 0x00), @as(u8, @truncate(@as(u64, @bitCast(collide)))));
    try std.testing.expect(full != collide);

    var f = ir.function.Function.init(a);
    defer f.deinit();
    const t = try f.types.intern(.{ .float = .f64 });
    const b = try f.appendBlock();
    const x = try f.appendBlockParam(b, t);
    f.setTerminator(b, .{ .ret = ir.function.Ret.one(x) });

    // The OLD low-byte runner cannot tell `full` from `collide`: both truncate to 0x00.
    try std.testing.expectEqual(@as(u8, 0x00), try harness.runDoubleFunc(std.testing.io, a, &f, &.{full}, harness.qemu));
    // The new Full runner asserts the exact bits.
    try harness.expectRunDoubleFull(std.testing.io, a, &f, &.{full}, full, harness.qemu);
}

// ---------------------------------------------------------------------------
// Whole-pipeline differential: optimize(cascadelake-sp) -> x86_64 isel vs. the plain compile.
// ---------------------------------------------------------------------------

/// Build `f(n) -> i64 { s = 0; i = 0; while (i < n) { s += i * 3; i += 1 } ret s }`: a scalar
/// counted reduction loop (entry -> header(i,s) -> body -> back-edge to header, exit carries s).
/// Integer-only (no floats/vectors), so the vectorizer (arch-gated off for x86 anyway) has nothing
/// to do and `mm.optimize` exercises only the scalar passes (splitunroll/unroll/schedule). This is
/// exactly the canonical shape `splitunroll.recognize` requires: a single-block straight-line body
/// that is the loop's only latch, a header test `i < n` against a loop-invariant bound (`n` stays an
/// entry-scope value, never threaded through the header params, so it is never "defined in loop"),
/// a constant positive induction step, and a single accumulator (`s`) used only by its own update.
fn buildReductionLoop(allocator: std.mem.Allocator) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const n = try func.appendBlockParam(entry, i64_t);
    const iv0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const sv0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    try func.setJump(entry, header, &.{ iv0, sv0 });

    const h_i = try func.appendBlockParam(header, i64_t);
    const h_s = try func.appendBlockParam(header, i64_t);
    const cond = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_i, .rhs = n } });
    try func.appendIf(header, cond, .{ .target = body, .args = &.{ h_i, h_s } }, .{ .target = exit, .args = &.{h_s} });

    const b_i = try func.appendBlockParam(body, i64_t);
    const b_s = try func.appendBlockParam(body, i64_t);
    const three = try func.appendInst(body, i64_t, .{ .iconst = 3 });
    const t = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .mul, .lhs = b_i, .rhs = three } });
    const next_s = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = b_s, .rhs = t } });
    const next_i = try func.appendArithImm(body, i64_t, .add, b_i, 1);
    try func.setJump(body, header, &.{ next_i, next_s });

    const e_s = try func.appendBlockParam(exit, i64_t);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.one(e_s) });
    return func;
}

/// The golden model for `buildReductionLoop`, independent of any codegen: wrapping i64 arithmetic
/// (matching two's-complement hardware semantics), since Zig's plain `+`/`*` trap on overflow.
fn expectedReductionSum(n: i64) i64 {
    var s: i64 = 0;
    var i: i64 = 0;
    while (i < n) : (i += 1) s +%= i *% 3;
    return s;
}

test "x86_64: optimize(cascadelake) then selectFunctionForModel is execution-equivalent to plain across a counted reduction-loop sweep" {
    const a = std.testing.allocator;
    var orig = try buildReductionLoop(a);
    defer orig.deinit();
    var tuned = try buildReductionLoop(a);
    defer tuned.deinit();

    // The tuned copy actually gets rewritten: a 4-issue OoO model with a 4-inst body gives
    // splitunroll factor (4*3)/4 = 3 (>= 2), so this is not a no-op run of `optimize`.
    const changed = try mm.optimize(a, &tuned, mm.modelFor(.@"cascadelake-sp"));
    try std.testing.expect(changed);

    var diags = try ir.verify.verify(a, &tuned, .low);
    defer diags.deinit();
    try std.testing.expect(diags.ok());

    // Compile PLAIN (untouched original) and TUNED (optimized IR, model-aware isel), then run both
    // under every available backend across the sweep, each checked EXACTLY (via the Full runner,
    // not mod 256: the sums grow past 255) against the independently computed golden sum (not
    // just against each other), so a shared miscompile is still caught.
    const plain = try isel.selectFunction(a, &orig);
    defer a.free(plain);
    const tuned_code = try isel.selectFunctionForModel(a, &tuned, mm.modelFor(.@"cascadelake-sp"));
    defer a.free(tuned_code);

    const ns = [_]i64{ 0, 1, 5, 17, 64, 100 };
    for (ns) |n| {
        const want = expectedReductionSum(n);
        var ran = false;
        for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
            const p = try runCmpBranchOnFull(std.testing.io, a, plain, &.{n}, backend);
            const t = try runCmpBranchOnFull(std.testing.io, a, tuned_code, &.{n}, backend);
            if (p) |pv| {
                try std.testing.expectEqual(want, pv);
                ran = true;
            }
            if (t) |tv| {
                try std.testing.expectEqual(want, tv);
                ran = true;
            }
        }
        if (!ran) return error.SkipZigTest;
    }
}

const switch_cases: i64 = 40;

/// Build the balanced tree of `le` splits and `eq` leaves the C frontend emits for a dense
/// `switch` over 0..hi, each case block returning `key * 7 + 3`.
fn buildSwitchNode(func: *ir.function.Function, block: ir.function.Block, key: ir.function.Value, lo: i64, hi: i64, default: ir.function.Block) !void {
    const bool_t = try func.types.intern(.bool);
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    if (lo == hi) {
        const label = try func.appendInst(block, i64_t, .{ .iconst = lo });
        const cond = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .eq, .lhs = key, .rhs = label } });
        const case = try func.appendBlock();
        const value = try func.appendInst(case, i64_t, .{ .iconst = lo * 7 + 3 });
        func.setTerminator(case, .{ .ret = ir.function.Ret.one(value) });
        const miss = try func.appendBlock();
        try func.setJump(miss, default, &.{});
        try func.appendIf(block, cond, .{ .target = case }, .{ .target = miss });
        return;
    }
    const mid = lo + @divTrunc(hi - lo, 2);
    const split = try func.appendInst(block, i64_t, .{ .iconst = mid });
    const cond = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .le, .lhs = key, .rhs = split } });
    const left = try func.appendBlock();
    const right = try func.appendBlock();
    try func.appendIf(block, cond, .{ .target = left }, .{ .target = right });
    try buildSwitchNode(func, left, key, lo, mid, default);
    try buildSwitchNode(func, right, key, mid + 1, hi, default);
}

test "x86_64 dense switch lowers to a jump table and keeps every case and the default" {
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const key = try func.appendBlockParam(entry, i64_t);
    const default = try func.appendBlock();
    const minus_one = try func.appendInst(default, i64_t, .{ .iconst = -1 });
    func.setTerminator(default, .{ .ret = ir.function.Ret.one(minus_one) });
    try buildSwitchNode(&func, entry, key, 0, switch_cases - 1, default);

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    // The indirect `jmp r10` through the table.
    try std.testing.expect(std.mem.indexOf(u8, code, &.{ 0x41, 0xFF, 0xE2 }) != null);

    const keys = [_]i64{ -5, -1, 0, 1, 7, 19, 20, 38, 39, 40, 41, 1000, std.math.minInt(i32) };
    var ran = false;
    for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
        for (keys) |k| {
            const got = try runCmpBranchOnFull(std.testing.io, a, code, &.{k}, backend) orelse break;
            const want: i64 = if (k >= 0 and k < switch_cases) k * 7 + 3 else -1;
            try std.testing.expectEqual(want, got);
            ran = true;
        }
    }
    if (!ran) return error.SkipZigTest;
}

/// Run a frontend-shaped switch over `key & mask` with labels 0..mask-1 and check every input.
fn expectMaskedSwitch(mask: i64, want_table: bool) !void {
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const raw = try func.appendBlockParam(entry, i64_t);
    const key = try func.appendArithImm(entry, i64_t, .bit_and, raw, mask);
    const default = try func.appendBlock();
    const minus_one = try func.appendInst(default, i64_t, .{ .iconst = -1 });
    func.setTerminator(default, .{ .ret = ir.function.Ret.one(minus_one) });
    try buildSwitchNode(&func, entry, key, 0, mask - 1, default);

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    try std.testing.expectEqual(want_table, std.mem.indexOf(u8, code, &.{ 0x41, 0xFF, 0xE2 }) != null);
    // A table needs no `ja` to the default.
    if (want_table) try std.testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x87 }) == null);

    var ran = false;
    for ([_]harness.Backend{ harness.native, harness.qemu }) |backend| {
        var k: i64 = -20;
        while (k < 100) : (k += 1) {
            const got = try runCmpBranchOnFull(std.testing.io, a, code, &.{k}, backend) orelse break;
            const masked = k & mask;
            const want: i64 = if (masked < mask) masked * 7 + 3 else -1;
            try std.testing.expectEqual(want, got);
            ran = true;
        }
    }
    if (!ran) return error.SkipZigTest;
}

test "x86_64 masked switch selector drops the jump table bounds check" {
    try expectMaskedSwitch(63, true);
}

test "x86_64 masked switch tree skips the leaf compares its range proves" {
    try expectMaskedSwitch(15, false);
}

test "x86_64 folds single-use loads into add, sub, xor, and mul memory operands" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const x = try func.appendBlockParam(entry, i32_t);
    // (((x + p[0]) - p[1]) ^ p[2]) * p[3], each load right before its only use.
    const v0 = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p } });
    const sum = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = v0 } });
    const p1 = try func.appendArithImm(entry, ptr_t, .add, p, 4);
    const v1 = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p1 } });
    const diff = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .sub, .lhs = sum, .rhs = v1 } });
    const p2 = try func.appendArithImm(entry, ptr_t, .add, p, 8);
    const v2 = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p2 } });
    const mixed = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .bit_xor, .lhs = v2, .rhs = diff } });
    const p3 = try func.appendArithImm(entry, ptr_t, .add, p, 12);
    const v3 = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p3 } });
    const scaled = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = v3, .rhs = mixed } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(scaled) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn ([*]const i32, i32) callconv(.c) i32, 0);
    const inputs = [_][5]i32{ .{ 1, 2, 3, 10, 7 }, .{ -5, 100, 0x7fffffff, -1, -3 }, .{ std.math.minInt(i32), 1, -1, 7, 65537 } };
    for (inputs) |c| {
        const mem = [_]i32{ c[0], c[1], c[2], c[4] };
        const want = (((c[3] +% c[0]) -% c[1]) ^ c[2]) *% c[4];
        try std.testing.expectEqual(want, f(&mem, c[3]));
    }
}

test "x86_64 arith_imm with a constant wider than imm32 keeps every bit" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    const ops = [_]ir.function.BinOp{ .add, .sub, .bit_and, .bit_or, .bit_xor, .mul, .div, .rem };
    const wide: i64 = @bitCast(@as(u64, 0x9e3779b97f4a7c15));
    const inputs = [_]u64{ 0, 1, 0x123456789abcdef1, 0xffffffffffffffff, 0x8000000000000000 };
    for (ops) |op| {
        var func = ir.function.Function.init(a);
        defer func.deinit();
        const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const entry = try func.appendBlock();
        const x = try func.appendBlockParam(entry, u64_t);
        const r = try func.appendArithImm(entry, u64_t, op, x, wide);
        func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });
        const code = try isel.selectFunction(a, &func);
        defer a.free(code);
        var buffer = try jit.CodeBuffer.map(code);
        defer buffer.deinit();
        const f = buffer.entry(*const fn (u64) callconv(.c) u64, 0);
        const k: u64 = @bitCast(wide);
        for (inputs) |v| {
            const want: u64 = switch (op) {
                .add => v +% k,
                .sub => v -% k,
                .bit_and => v & k,
                .bit_or => v | k,
                .bit_xor => v ^ k,
                .mul => v *% k,
                .div => v / k,
                .rem => v % k,
                else => unreachable,
            };
            try std.testing.expectEqual(want, f(v));
        }
    }

    // A 32-bit op reads only the low 32 bits of a constant above i32 max.
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, u32_t);
    const r = try func.appendArithImm(entry, u32_t, .add, x, 0x9e3779b9);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });
    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (u32) callconv(.c) u32, 0);
    try std.testing.expectEqual(@as(u32, 5) +% 0x9e3779b9, f(5));
}

test "x86_64 indexed loads and stores address base plus scaled index" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const words = try func.appendBlockParam(entry, ptr_t);
    const longs = try func.appendBlockParam(entry, ptr_t);
    const bytes = try func.appendBlockParam(entry, ptr_t);
    const i = try func.appendBlockParam(entry, i64_t);
    // words[i + 1] = words[i] * 3, then return words[i + 1] + longs[i] + bytes[i].
    const w_off = try func.appendArithImm(entry, i64_t, .shl, i, 2);
    const w_addr = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = words, .rhs = w_off } });
    const w = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = w_addr } });
    const tripled = try func.appendArithImm(entry, i32_t, .mul, w, 3);
    const next = try func.appendArithImm(entry, i64_t, .add, i, 1);
    const n_off = try func.appendArithImm(entry, i64_t, .shl, next, 2);
    const n_addr = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = words, .rhs = n_off } });
    try func.appendStore(entry, tripled, n_addr);
    const l_off = try func.appendArithImm(entry, i64_t, .shl, i, 3);
    const l_addr = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = l_off, .rhs = longs } });
    const l = try func.appendInst(entry, i64_t, .{ .load = .{ .ptr = l_addr } });
    const b_addr = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = bytes, .rhs = i } });
    const b = try func.appendInst(entry, u8_t, .{ .load = .{ .ptr = b_addr } });
    const b_wide = try func.appendInst(entry, i64_t, .{ .convert = .{ .value = b } });
    const t_wide = try func.appendInst(entry, i64_t, .{ .convert = .{ .value = tripled } });
    const s1 = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = t_wide, .rhs = l } });
    const s2 = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = s1, .rhs = b_wide } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s2) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn ([*]i32, [*]const i64, [*]const u8, i64) callconv(.c) i64, 0);
    var word_mem = [_]i32{ 5, -7, 11, 13, 17 };
    const long_mem = [_]i64{ 1 << 40, -3, 9, 1000, 77 };
    const byte_mem = [_]u8{ 200, 1, 255, 3, 4 };
    for (0..4) |k| {
        const want = @as(i64, word_mem[k] *% 3) + long_mem[k] + byte_mem[k];
        const got = f(&word_mem, &long_mem, &byte_mem, @intCast(k));
        try std.testing.expectEqual(want, got);
        try std.testing.expectEqual(word_mem[k] *% 3, word_mem[k + 1]);
    }
}

test "x86_64 a widening convert of a narrow load reuses the load's extension" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const i16_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 16 } });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const q = try func.appendBlockParam(entry, ptr_t);
    const byte = try func.appendInst(entry, u8_t, .{ .load = .{ .ptr = p } });
    const half = try func.appendInst(entry, i16_t, .{ .load = .{ .ptr = q } });
    const wide_byte = try func.appendInst(entry, u64_t, .{ .convert = .{ .value = byte } });
    const wide_half = try func.appendInst(entry, i32_t, .{ .convert = .{ .value = half } });
    const half64 = try func.appendInst(entry, u64_t, .{ .convert = .{ .value = wide_half } });
    const sum = try func.appendInst(entry, u64_t, .{ .arith = .{ .op = .add, .lhs = wide_byte, .rhs = half64 } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    // No register-to-register movzx/movsx of a byte or word remains.
    for (0..code.len -| 2) |k| {
        if (code[k] == 0x0F and (code[k + 1] == 0xB6 or code[k + 1] == 0xBF) and code[k + 2] >= 0xC0) return error.TestUnexpectedResult;
    }
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (*const u8, *const i16) callconv(.c) u64, 0);
    const b: u8 = 200;
    const h: i16 = -5;
    const want: u64 = 200 +% @as(u64, @bitCast(@as(i64, @as(i32, h))));
    try std.testing.expectEqual(want, f(&b, &h));
}

/// `count(p, n, needle)`: the frontend's `for (i = 0; i < n; ++i) found += p[i] == needle;`
/// loop, with a separate latch and the byte compared after a widening to i32.
fn buildByteCount(allocator: std.mem.Allocator) !ir.function.Function {
    var func = ir.function.Function.init(allocator);
    errdefer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const latch = try func.appendBlock();
    const done = try func.appendBlock();
    const bytes = try func.appendBlockParam(entry, ptr_t);
    const count = try func.appendBlockParam(entry, u32_t);
    const needle = try func.appendBlockParam(entry, u8_t);
    const zero = try func.appendInst(entry, u32_t, .{ .iconst = 0 });
    const wide_needle = try func.appendInst(entry, i32_t, .{ .convert = .{ .value = needle } });
    try func.setJump(entry, header, &.{ zero, zero });
    const i = try func.appendBlockParam(header, u32_t);
    const found = try func.appendBlockParam(header, u32_t);
    const more = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = count } });
    try func.appendIf(header, more, .{ .target = body }, .{ .target = done });
    const offset = try func.appendInst(body, i64_t, .{ .convert = .{ .value = i } });
    const address = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = bytes, .rhs = offset } });
    const byte = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = address } });
    const wide_byte = try func.appendInst(body, i32_t, .{ .convert = .{ .value = byte } });
    const same = try func.appendInst(body, bool_t, .{ .icmp = .{ .op = .eq, .lhs = wide_byte, .rhs = wide_needle } });
    const as_int = try func.appendInst(body, i32_t, .{ .convert = .{ .value = same } });
    const as_count = try func.appendInst(body, u32_t, .{ .convert = .{ .value = as_int } });
    const next_found = try func.appendInst(body, u32_t, .{ .arith = .{ .op = .add, .lhs = found, .rhs = as_count } });
    try func.setJump(body, latch, &.{});
    const next_i = try func.appendArithImm(latch, u32_t, .add, i, 1);
    try func.setJump(latch, header, &.{ next_i, next_found });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(found) });
    return func;
}

test "x86_64 native widened byte count agrees with a scalar count for every tail length" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var func = try buildByteCount(allocator);
    defer func.deinit();
    const model = mm.modelFor(.zen4);
    try std.testing.expect(try mm.loopvec.run(allocator, &func, model));
    var diags = try ir.verify.verify(allocator, &func, .low);
    defer diags.deinit();
    try std.testing.expect(diags.ok());
    const code = try isel.selectFunctionForModel(allocator, &func, model);
    defer allocator.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const run = buffer.entry(*const fn ([*]const u8, u32, u8) callconv(.c) u32, 0);

    // Bytes above 0x7f catch a sign extension where a zero extension belongs.
    var bytes: [45]u8 = undefined;
    for (&bytes, 0..) |*byte, index| byte.* = @truncate(index * 37 % 7 * 0x2b);
    for (0..bytes.len + 1) |n| {
        for ([_]u8{ 0, 0x2b, 0xd7, 0xff }) |needle| {
            var want: u32 = 0;
            for (bytes[0..n]) |byte| want += @intFromBool(byte == needle);
            try std.testing.expectEqual(want, run(&bytes, @intCast(n), needle));
        }
    }
}

test "x86_64 a back edge repeats a header that loads before its test" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const values = try func.appendBlockParam(entry, ptr_t);
    const pivot = try func.appendBlockParam(entry, i32_t);
    const start = try func.appendBlockParam(entry, i32_t);
    try func.setJump(entry, header, &.{start});
    // while (values[i] < pivot) ++i; return i;
    const i = try func.appendBlockParam(header, i32_t);
    const wide = try func.appendInst(header, i64_t, .{ .convert = .{ .value = i } });
    const offset = try func.appendArithImm(header, i64_t, .shl, wide, 2);
    const address = try func.appendInst(header, ptr_t, .{ .arith = .{ .op = .add, .lhs = values, .rhs = offset } });
    const value = try func.appendInst(header, i32_t, .{ .load = .{ .ptr = address } });
    const below = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = value, .rhs = pivot } });
    try func.appendIf(header, below, .{ .target = body }, .{ .target = done });
    func.setTerminator(header, .{ .ret = ir.function.Ret.none() });
    const next = try func.appendArithImm(body, i32_t, .add, i, 1);
    try func.setJump(body, header, &.{next});
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(i) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    // The header load runs once on entry and once more at the bottom of each iteration.
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "["));
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn ([*]const i32, i32, i32) callconv(.c) i32, 0);
    const data = [_]i32{ -9, -3, 0, 4, 4, 8, 15, std.math.maxInt(i32) };
    for ([_]i32{ -9, -2, 4, 5, 16 }) |p| for ([_]i32{ 0, 2 }) |s| {
        var want = s;
        while (data[@intCast(want)] < p) want += 1;
        try std.testing.expectEqual(want, f(&data, p, s));
    };
}

test "x86_64 a commutative op writes over its dying right operand" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, u64_t);
    // (x ^ (x >> 30)) + x: `x` lives past the xor, and the shifted value dies at it.
    const shifted = try func.appendArithImm(entry, u64_t, .shr, x, 30);
    const mixed = try func.appendInst(entry, u64_t, .{ .arith = .{ .op = .bit_xor, .lhs = x, .rhs = shifted } });
    const sum = try func.appendInst(entry, u64_t, .{ .arith = .{ .op = .add, .lhs = mixed, .rhs = x } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    try std.testing.expectEqualStrings(
        \\0000: mov rax, rdi
        \\0003: shr rax, 30
        \\0007: xor rax, rdi
        \\000a: add rax, rdi
        \\000d: ret
        \\
    , text);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (u64) callconv(.c) u64, 0);
    for ([_]u64{ 0, 1, 0x9e3779b97f4a7c15, std.math.maxInt(u64) }) |v| {
        try std.testing.expectEqual((v ^ (v >> 30)) +% v, f(v));
    }
}

test "x86_64 a masked 32-bit slot indexes memory without a separate zero extension" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const table = try func.appendBlockParam(entry, ptr_t);
    const key = try func.appendBlockParam(entry, u32_t);
    // table[key & 7]: the 32-bit `and` already cleared the upper half of its register.
    const slot = try func.appendArithImm(entry, u32_t, .bit_and, key, 7);
    const wide = try func.appendInst(entry, i64_t, .{ .convert = .{ .value = slot } });
    const offset = try func.appendArithImm(entry, i64_t, .shl, wide, 2);
    const address = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = table, .rhs = offset } });
    const value = try func.appendInst(entry, u32_t, .{ .load = .{ .ptr = address } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(value) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "and "));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "mov"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "["));
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn ([*]const u32, u32) callconv(.c) u32, 0);
    const data = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    for ([_]u32{ 0, 5, 7, 8, 0xffffffff, 0x80000003 }) |k| try std.testing.expectEqual(data[k & 7], f(&data, k));
}

test "x86_64 a list walk loads the next node into the register of the current one" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const first = try func.appendBlockParam(entry, ptr_t);
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const null_ptr = try func.appendInst(entry, ptr_t, .{ .iconst = 0 });
    try func.setJump(entry, header, &.{ first, zero });
    // while (node) { sum += node->value; node = node->next; } with next at 0 and value at 8.
    const node = try func.appendBlockParam(header, ptr_t);
    const sum = try func.appendBlockParam(header, i64_t);
    const more = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .ne, .lhs = node, .rhs = null_ptr } });
    try func.appendIf(header, more, .{ .target = body }, .{ .target = done });
    const value_at = try func.appendArithImm(body, ptr_t, .add, node, 8);
    const value = try func.appendInst(body, i64_t, .{ .load = .{ .ptr = value_at } });
    const next_sum = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = value } });
    const next = try func.appendInst(body, ptr_t, .{ .load = .{ .ptr = node } });
    try func.setJump(body, header, &.{ next, next_sum });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(sum) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    var chases = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const at = std.mem.indexOf(u8, line, "mov ") orelse continue;
        const operands = line[at + 4 ..];
        const comma = std.mem.indexOfScalar(u8, operands, ',') orelse continue;
        const dst = operands[0..comma];
        const bracket = std.mem.indexOfScalar(u8, operands, '[') orelse continue;
        if (std.mem.startsWith(u8, operands[bracket + 1 ..], dst)) chases = true;
    }
    try std.testing.expect(chases);

    const Node = extern struct { next: ?*const @This(), value: i64 };
    const third = Node{ .next = null, .value = -4 };
    const second = Node{ .next = &third, .value = 100 };
    const head = Node{ .next = &second, .value = 7 };
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (?*const Node) callconv(.c) i64, 0);
    try std.testing.expectEqual(@as(i64, 103), f(&head));
    try std.testing.expectEqual(@as(i64, 0), f(null));
}

test "x86_64 a load, op and store to one address become one memory update" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const counts = try func.appendBlockParam(entry, ptr_t);
    const slot = try func.appendBlockParam(entry, u64_t);
    const mix = try func.appendBlockParam(entry, u32_t);
    // counts[slot] += 5; counts[1] ^= mix;
    const offset = try func.appendArithImm(entry, u64_t, .shl, slot, 2);
    const at = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = counts, .rhs = offset } });
    const old = try func.appendInst(entry, u32_t, .{ .load = .{ .ptr = at } });
    const bumped = try func.appendArithImm(entry, u32_t, .add, old, 5);
    try func.appendStore(entry, bumped, at);
    const second = try func.appendArithImm(entry, ptr_t, .add, counts, 4);
    const prev = try func.appendInst(entry, u32_t, .{ .load = .{ .ptr = second } });
    const mixed = try func.appendInst(entry, u32_t, .{ .arith = .{ .op = .bit_xor, .lhs = prev, .rhs = mix } });
    try func.appendStore(entry, mixed, second);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "["));
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn ([*]u32, u64, u32) callconv(.c) void, 0);
    var data = [_]u32{ 1, 2, 3, 0xffffffff };
    f(&data, 3, 0x0f0f);
    f(&data, 0, 0xff00);
    try std.testing.expectEqualSlices(u32, &.{ 6, 2 ^ 0x0f0f ^ 0xff00, 3, 4 }, &data);
}

test "x86_64 a constant mask bit test is one bt and gives the right member for every byte" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const in_range = try func.appendBlock();
    const yes = try func.appendBlock();
    const no = try func.appendBlock();
    // The shape the `bitset` pass builds for c == ' ' || c == '\t' || c == '\n'.
    const c = try func.appendBlockParam(entry, u32_t);
    const offset = try func.appendArithImm(entry, u32_t, .sub, c, 9);
    const width = try func.appendInst(entry, u32_t, .{ .iconst = 23 });
    const inside = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .le, .lhs = offset, .rhs = width } });
    try func.appendIf(entry, inside, .{ .target = in_range }, .{ .target = no });
    const wide = try func.appendInst(in_range, u64_t, .{ .convert = .{ .value = offset } });
    const mask = try func.appendInst(in_range, u64_t, .{ .iconst = 0x800003 });
    const shifted = try func.appendInst(in_range, u64_t, .{ .arith = .{ .op = .shr, .lhs = mask, .rhs = wide } });
    const bit = try func.appendArithImm(in_range, u64_t, .bit_and, shifted, 1);
    const zero = try func.appendInst(in_range, u64_t, .{ .iconst = 0 });
    const hit = try func.appendInst(in_range, bool_t, .{ .icmp = .{ .op = .ne, .lhs = bit, .rhs = zero } });
    try func.appendIf(in_range, hit, .{ .target = yes }, .{ .target = no });
    const one = try func.appendInst(yes, u32_t, .{ .iconst = 1 });
    func.setTerminator(yes, .{ .ret = ir.function.Ret.one(one) });
    const none = try func.appendInst(no, u32_t, .{ .iconst = 0 });
    func.setTerminator(no, .{ .ret = ir.function.Ret.one(none) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    try std.testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0xA3 }) != null); // bt
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (u32) callconv(.c) u32, 0);
    for (0..256) |byte| {
        const want: u32 = @intFromBool(byte == ' ' or byte == '\t' or byte == '\n');
        try std.testing.expectEqual(want, f(@intCast(byte)));
    }
}

test "x86_64 an edge that passes a value on and loads its successor needs no swap" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const first = try func.appendBlockParam(entry, ptr_t);
    const null_ptr = try func.appendInst(entry, ptr_t, .{ .iconst = 0 });
    try func.setJump(entry, header, &.{ null_ptr, first });
    // while (node) { last = node; node = node->next; } return last;
    const last = try func.appendBlockParam(header, ptr_t);
    const node = try func.appendBlockParam(header, ptr_t);
    const more = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .ne, .lhs = node, .rhs = null_ptr } });
    try func.appendIf(header, more, .{ .target = body }, .{ .target = done });
    const next = try func.appendInst(body, ptr_t, .{ .load = .{ .ptr = node } });
    try func.setJump(body, header, &.{ node, next });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(last) });

    const code = try isel.selectFunctionForModel(a, &func, mm.modelFor(.zen4));
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    var copies: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const at = std.mem.indexOf(u8, line, "mov ") orelse continue;
        const comma = std.mem.indexOf(u8, line[at..], ", ") orelse continue;
        const source = line[at + comma + 2 ..];
        if (source.len != 0 and source[0] == 'r') copies += 1;
    }
    try std.testing.expect(copies <= 2);

    const Node = extern struct { next: ?*const @This() };
    const third = Node{ .next = null };
    const second = Node{ .next = &third };
    const head = Node{ .next = &second };
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (?*const Node) callconv(.c) ?*const Node, 0);
    try std.testing.expectEqual(@as(?*const Node, &third), f(&head));
    try std.testing.expectEqual(@as(?*const Node, null), f(null));
}

test "x86_64 a near branch takes the two-byte form and a far one keeps rel32" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const a = std.testing.allocator;
    var func = ir.function.Function.init(a);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const small = try func.appendBlock();
    const big = try func.appendBlock();
    const join = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i64_t);
    const flag = try func.appendBlockParam(entry, i64_t);
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .ne, .lhs = flag, .rhs = zero } });
    try func.appendIf(entry, c, .{ .target = small }, .{ .target = big });
    const plus = try func.appendArithImm(small, i64_t, .add, x, 1);
    try func.setJump(small, join, &.{plus});
    // Enough wide immediates that the jump from `small` to `join` cannot reach in a byte.
    var y = x;
    for (0..32) |i| y = try func.appendArithImm(big, i64_t, .bit_xor, y, 0x10000 + @as(i64, @intCast(i)));
    try func.setJump(big, join, &.{y});
    const result = try func.appendBlockParam(join, i64_t);
    func.setTerminator(join, .{ .ret = ir.function.Ret.one(result) });

    const code = try isel.selectFunction(a, &func);
    defer a.free(code);
    const text = try disasm.format(a, code);
    defer a.free(text);
    var short = false;
    var long = false;
    var previous: ?struct { at: usize, branch: bool } = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len < 6) continue;
        const at = try std.fmt.parseInt(usize, line[0..4], 16);
        if (previous) |p| if (p.branch) {
            if (at - p.at == 2) short = true;
            if (at - p.at >= 5) long = true;
        };
        previous = .{ .at = at, .branch = line[6] == 'j' };
    }
    try std.testing.expect(short and long);

    var expected = @as(i64, 5);
    for (0..32) |i| expected ^= 0x10000 + @as(i64, @intCast(i));
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const f = buffer.entry(*const fn (i64, i64) callconv(.c) i64, 0);
    try std.testing.expectEqual(@as(i64, 6), f(5, 1));
    try std.testing.expectEqual(expected, f(5, 0));
}

test "an update through one base keeps a load and a store with different offsets apart" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var func = ir.function.Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const u64_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const block = try func.appendBlock();
    const base = try func.appendBlockParam(block, ptr_t);
    const first_at = try func.appendArithImm(block, ptr_t, .add, base, 8);
    const second_at = try func.appendArithImm(block, ptr_t, .add, base, 16);
    const out_at = try func.appendArithImm(block, ptr_t, .add, base, 24);
    const first = try func.appendInst(block, u64_t, .{ .load = .{ .ptr = first_at } });
    const second = try func.appendInst(block, u64_t, .{ .load = .{ .ptr = second_at } });
    const mixed = try func.appendInst(block, u64_t, .{ .arith = .{ .op = .bit_xor, .lhs = first, .rhs = second } });
    try func.appendStore(block, mixed, out_at);
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

    const code = try isel.selectFunction(allocator, &func);
    defer allocator.free(code);
    var buffer = try jit.CodeBuffer.map(code);
    defer buffer.deinit();
    const run = buffer.entry(*const fn (*[4]u64) callconv(.c) void, 0);
    var words = [_]u64{ 1, 0x0f, 0x3c, 0x1000 };
    run(&words);
    try std.testing.expectEqualSlices(u64, &.{ 1, 0x0f, 0x3c, 0x33 }, &words);
}
