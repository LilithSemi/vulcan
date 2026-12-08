//! Marks every implicit-LOD sample so the AGX compiler can emit a hardware auto-LOD
//! texture operation. The scalar IR keeps a sample as a sampler call. The mark is an
//! explicit LOD operand that holds a sentinel constant.

const std = @import("std");
const spirv = @import("vulcan-spirv");

const op = spirv.opcodes;

/// The LOD constant that stands for automatic LOD selection.
pub const implicit_lod: f32 = -1.0e30;

pub const Error = error{ InvalidSpirv, Unsupported } || std.mem.Allocator.Error;

/// Rewrite each `ImageSampleImplicitLod` as an `ImageSampleExplicitLod` that reads the
/// sentinel LOD. A module with no implicit sample is copied unchanged. The caller owns
/// the result.
pub fn markImplicitLod(gpa: std.mem.Allocator, words: []const u32) Error![]u32 {
    var reader = spirv.binary.Reader.init(words) catch return error.InvalidSpirv;
    var float_type: ?u32 = null;
    var implicit = false;
    while (reader.next() catch return error.InvalidSpirv) |inst| {
        if (inst.opcode == op.TypeFloat and inst.operands.len == 2 and inst.operands[1] == 32)
            float_type = inst.operands[0];
        if (inst.opcode == op.ImageSampleImplicitLod) implicit = true;
    }
    if (!implicit) return gpa.dupe(u32, words);
    const f32_id = float_type orelse return error.InvalidSpirv;
    const lod_id = reader.header.id_bound;
    if (lod_id == std.math.maxInt(u32)) return error.InvalidSpirv;
    var out = try spirv.binary.Builder.init(gpa, lod_id + 1);
    errdefer out.deinit(gpa);
    @memcpy(out.words.items[0..5], words[0..5]);
    out.words.items[3] = lod_id + 1;
    reader.pos = 5;
    var declared = false;
    while (reader.next() catch return error.InvalidSpirv) |inst| {
        if (!declared and inst.opcode == op.Function) {
            try out.emit(gpa, op.Constant, &.{ f32_id, lod_id, @bitCast(implicit_lod) });
            declared = true;
        }
        if (inst.opcode != op.ImageSampleImplicitLod) {
            try out.emit(gpa, inst.opcode, inst.operands);
            continue;
        }
        if (inst.operands.len < 4) return error.InvalidSpirv;
        const mask = if (inst.operands.len > 4) inst.operands[4] else 0;
        // A Bias operand needs a native LOD bias mode and is not an explicit LOD.
        if (mask & 1 != 0) return error.Unsupported;
        const extra = if (inst.operands.len > 4) inst.operands[5..] else &.{};
        if (extra.len > std.math.maxInt(u16) - 7) return error.InvalidSpirv;
        const args = try gpa.alloc(u32, 6 + extra.len);
        defer gpa.free(args);
        @memcpy(args[0..4], inst.operands[0..4]);
        args[4] = mask | 2; // ImageOperands.Lod
        args[5] = lod_id;
        @memcpy(args[6..], extra);
        try out.emit(gpa, op.ImageSampleExplicitLod, args);
    }
    if (!declared) return error.InvalidSpirv;
    return out.words.toOwnedSlice(gpa);
}
