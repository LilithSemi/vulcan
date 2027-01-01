//! Explicit SM120 E2M1 pair operations. A payload occupies a byte in
//! memory and the low byte of a GPR. Apply the block and tensor scales
//! separately, in the order required by the model.
const ir = @import("vulcan-ir");
const Function = ir.function.Function;
const Block = ir.function.Block;
const Value = ir.function.Value;

pub const pack_symbol = "vulcan.nvidia.sm120.nvfp4.pack";
pub const unpack_symbol = "vulcan.nvidia.sm120.nvfp4.unpack";

/// Two NVFP4 elements in increasing memory order.
pub const Pair = struct {
    payload: Value,

    pub fn load(f: *Function, b: Block, ptr: Value) !Pair {
        const byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
        return .{ .payload = try f.appendInst(b, byte, .{ .load = .{ .ptr = ptr } }) };
    }

    pub fn store(self: Pair, f: *Function, b: Block, ptr: Value) !void {
        try f.appendStore(b, self.payload, ptr);
    }

    /// Round to nearest even, saturating to the finite E2M1 range.
    pub fn pack(f: *Function, b: Block, lo: Value, hi: Value) !Pair {
        const byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
        return .{ .payload = try f.appendCall(b, byte, pack_symbol, &.{ lo, hi }) };
    }

    /// Return two binary16 bit patterns in one 32-bit register.
    pub fn unpack(self: Pair, f: *Function, b: Block) !Value {
        const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        return f.appendCall(b, word, unpack_symbol, &.{self.payload});
    }
};

pub const widen_symbols = [_][]const u8{ "vulcan.nvidia.sm120.f16x2.lo", "vulcan.nvidia.sm120.f16x2.hi" };

/// One NVFP4 scaling context shared by eight payload pairs (16 elements).
/// Decode the E4M3 scale once and reuse it for every pair in the block.
pub const Scale = struct {
    block: Value,
    global: Value,
    block_application: ir.nvfp4.ScaleApplication,
    global_application: ir.nvfp4.ScaleApplication,

    pub fn init(f: *Function, b: Block, e4m3: Value, global: Value, block_op: ir.nvfp4.ScaleApplication, global_op: ir.nvfp4.ScaleApplication) !Scale {
        const float = try f.types.intern(.{ .float = .f32 });
        return .{
            .block = try f.appendInst(b, float, .{ .decode_low_float = .{ .value = e4m3, .format = .f8_e4m3 } }),
            .global = global,
            .block_application = block_op,
            .global_application = global_op,
        };
    }

    fn apply(f: *Function, b: Block, x: Value, scale: Value, op: ir.nvfp4.ScaleApplication, inverse: bool) !Value {
        const float = try f.types.intern(.{ .float = .f32 });
        return f.appendInst(b, float, .{ .arith = .{ .op = if ((op == .multiply) != inverse) .mul else .div, .lhs = x, .rhs = scale } });
    }

    pub fn quantize(self: Scale, f: *Function, b: Block, values: [2]Value) !Pair {
        var raw: [2]Value = undefined;
        for (values, 0..) |x, i| {
            const local = try apply(f, b, x, self.global, self.global_application, true);
            raw[i] = try apply(f, b, local, self.block, self.block_application, true);
        }
        return Pair.pack(f, b, raw[0], raw[1]);
    }

    pub fn dequantize(self: Scale, f: *Function, b: Block, pair: Pair) ![2]Value {
        const halves = try pair.unpack(f, b);
        const float = try f.types.intern(.{ .float = .f32 });
        var out: [2]Value = undefined;
        for (widen_symbols, 0..) |name, i| {
            const raw = try f.appendCall(b, float, name, &.{halves});
            const local = try apply(f, b, raw, self.block, self.block_application, false);
            out[i] = try apply(f, b, local, self.global, self.global_application, false);
        }
        return out;
    }
};

pub const mma_symbol = "vulcan.nvidia.sm120.nvfp4.m16n8k64";

/// A warp computes D = A * B + C. Each lane supplies its own fragment
/// pointers in SM120 register order. A, C and D require 16-byte alignment,
/// B requires 8. Scale words contain four unsigned E4M3 scales each.
/// Apply tensor-wide scales separately. All 32 lanes must participate.
pub const Mma = struct {
    dst: Value,
    a: Value,
    b: Value,
    acc: Value,
    scale_a: Value,
    scale_b: Value,

    pub fn emit(self: Mma, f: *Function, block: Block) !void {
        try f.appendVoidCall(block, mma_symbol, &.{ self.dst, self.a, self.b, self.acc, self.scale_a, self.scale_b });
    }
};

pub const gemv_symbol = "vulcan.nvidia.sm120.nvfp4.gemv";
pub const gemv_pair_symbol = "vulcan.nvidia.sm120.nvfp4.gemv_pair";

/// One warp consumes a sequence of m16k64 weight tiles. Each lane's A
/// points to its 16-byte fragment, SA to its row scale word. The tile
/// stride is 576 bytes (512 payload + 64 scales). B and SB address a
/// single broadcast vector packed in 40-byte groups (32 payload + 4 scales + padding).
/// The first lane of each quad writes two FP32 rows, eight floats apart.
pub const Gemv = struct {
    dst: Value,
    a: Value,
    b: Value,
    scale_a: Value,
    scale_b: Value,
    tiles: u16,
    /// Alternate B columns by quad and store the first two columns interleaved.
    paired: bool = false,

    pub fn emit(self: Gemv, f: *Function, block: Block) !void {
        const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const n = try f.appendInst(block, word, .{ .iconst = self.tiles });
        try f.appendVoidCall(block, if (self.paired) gemv_pair_symbol else gemv_symbol, &.{ self.dst, self.a, self.b, self.scale_a, self.scale_b, n });
    }
};
