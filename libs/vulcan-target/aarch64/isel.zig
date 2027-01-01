//! AArch64 instruction selection. It lowers an IR function to A64 machine words.
//! It covers integer and float arithmetic (including divide, remainder, and shifts),
//! comparisons, select, the high-IR `if`, jumps with block-param edge moves,
//! return and call, NEON vectors, and stack memory.
//!
//! It uses linear-scan register allocation with spilling. Live intervals (from the
//! definition to the last use) are scanned in start order from a register pool. A
//! non-leaf function draws from the callee-saved x19 to x28 plus the caller-saved
//! temporaries x9 to x12. A leaf function draws from the caller-saved x9 to x12 and
//! its unused argument registers first, then, only under high pressure, from the same
//! callee-saved x19 to x28. When the pool runs out, a result spills to a stack slot.
//! Block parameters are never spilled. This keeps edge moves simple. A function opens
//! a frame when it makes a call (to save lr) or uses any callee-saved register (to
//! save it). Alloca and spill slots live above them.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("encode.zig");
const peephole = @import("peephole.zig");
const addrfold = @import("../addrfold.zig");
const wimmer = @import("../wimmer.zig");
const loops = @import("vulcan-opt").loops;
const mm = @import("vulcan-opt").microarch;

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Reg = encode.Reg;
const RegMap = std.AutoHashMapUnmanaged(Value, Reg);

pub const Error = std.mem.Allocator.Error || error{Unsupported};

const sp: Reg = .zr; // register 31 is the stack pointer in load/store/frame context

/// The largest sp-relative byte offset a 64-bit or 128-bit load or store reaches with its
/// 15-bit scaled immediate and a 16-byte aligned base.
const max_frame_offset: usize = 32752;

/// Narrow a frame offset to the immediate of a load or store. A frame that puts an access
/// out of reach fails the compile.
fn frameOffset(off: usize) Error!u15 {
    if (off > max_frame_offset) return error.Unsupported;
    return @intCast(off);
}

/// A shared no-fold analysis for the paths that must stay fold-agnostic (a Wimmer differential
/// compile, the debug/liveness hooks): its `baseOf`/`offOf`/`isDeadAdd` behave as if nothing folded,
/// so those paths emit byte-identical code to before address folding existed.
const empty_fold: addrfold.Analysis = addrfold.Analysis.empty;

/// The byte-scaled access granule of `v`'s memory form, matching EXACTLY the encoder bucket that
/// `emitLoad`/`emitStore` select for it. A folded displacement must be a whole multiple of this
/// granule (the base+offset encoders scale the immediate by it), so `aarch64FoldOffset` uses it for
/// both the divisibility and the range check. Vector is a 4/8/16-byte S/D/Q access, an fp half a 2-byte H,
/// fp single/double a 4/8-byte S/D, and an integer its 1/2/4/8-byte bucket.
fn aarch64AccessScale(func: *const Function, v: Value) usize {
    if (isQuad(func, v)) return 16;
    if (isVector(func, v)) return switch (typeSize(func, func.valueType(v))) {
        4 => 4,
        8 => 8,
        else => 16, // other widths are rejected by memory emission
    };
    if (regClass(func, v) == .fpr) {
        if (isHalf(func, v)) return 2;
        return if (isDouble(func, v)) 8 else 4;
    }
    const sz = typeSize(func, func.valueType(v));
    if (sz <= 1) return 1;
    if (sz <= 2) return 2;
    if (sz <= 4) return 4;
    return 8;
}

/// The aarch64 fold predicate for `addrfold.analyze`: fold a load/store whose pointer is an
/// `arith_imm.add(base, imm)` when `imm` fits the u12 scaled unsigned-offset addressing form for the
/// op's access granule (imm >= 0, imm a multiple of the granule, imm / granule <= 4095). Returns the
/// byte offset (equal to the add's imm) when in range, else null. `analyze` calls this only after
/// confirming the pointer is an `arith_imm.add`, so the unwraps below are guaranteed, still asserted.
fn aarch64FoldOffset(_: void, func: *const Function, mem_inst: ir.function.Inst) ?i64 {
    const val = switch (func.opcode(mem_inst)) {
        .load => func.instResult(mem_inst).?, // the loaded value decides the access size
        .store => |st| st.value, // the stored value decides the access size
        else => unreachable, // analyze only hands foldOffset a load or store
    };
    const ptr = switch (func.opcode(mem_inst)) {
        .load => |l| l.ptr,
        .store => |st| st.ptr,
        else => unreachable,
    };
    const def = func.definingInst(ptr).?; // analyze confirmed ptr is defined by an arith_imm.add
    const add = switch (func.opcode(def)) {
        .arith_imm => |a| a,
        else => unreachable,
    };
    std.debug.assert(add.op == .add);
    const scale: i64 = @intCast(aarch64AccessScale(func, val));
    if (add.imm < 0) return null;
    if (@rem(add.imm, scale) != 0) return null;
    if (@divExact(add.imm, scale) > 4095) return null;
    return add.imm;
}

/// Emit `rd = rn -/+ amount` via the add/sub-immediate form, splitting amounts
/// wider than the 12-bit immediate across the unshifted and `LSL #12` forms (up to
/// ~16MB in two instructions). The immediate form is required for SP operands
/// (Rn/Rd 31 means SP), so the register form can not be used to adjust the frame.
fn emitFrameImm(allocator: std.mem.Allocator, code: *std.ArrayList(u32), is_sub: bool, rd: Reg, rn: Reg, amount: usize) !void {
    const lo: u12 = @intCast(amount & 0xFFF);
    const hi: u12 = @intCast(amount >> 12); // shader frames are far below the 16MB ceiling
    var src = rn;
    if (hi != 0) {
        try code.append(allocator, if (is_sub) encode.subImm64Shift(rd, src, hi) else encode.addImm64Shift(rd, src, hi));
        src = rd;
    }
    if (lo != 0 or hi == 0) {
        try code.append(allocator, if (is_sub) encode.subImm64(rd, src, lo) else encode.addImm64(rd, src, lo));
    }
}
const spill_op = [_]Reg{ .x13, .x14 }; // GPR scratch for reloading operands
const spill_res: Reg = .x15; // GPR scratch for a spilled result
const scratch_imm: Reg = .x16; // arith-immediate constant / remainder quotient / fp bits
const scratch_move: Reg = .x17; // GPR parallel-move cycle breaking
// FP scratch (same index space names v-registers, v24..v27 are caller-saved and
// outside every FP pool).
const fp_spill_op = [_]Reg{ @as(Reg, @fromBackingInt(@intCast(24))), @as(Reg, @fromBackingInt(@intCast(25))) };
const fp_spill_res: Reg = @fromBackingInt(@intCast(26));
const fp_move: Reg = @fromBackingInt(@intCast(27));
const fp_interleave_base: Reg = @fromBackingInt(@intCast(28));

/// A value lives in either the general-register file (gpr) or the FP/SIMD file
/// (fpr), decided by its type. The same numeric register index names x_n or v_n.
const Class = enum { gpr, fpr };

fn regClass(func: *const Function, v: Value) Class {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float, .vector => .fpr, // a SIMD vector lives in the v registers (Q view)
        else => .gpr,
    };
}

/// Whether `v` is a SIMD vector (lowered with NEON `.4S`-style instructions rather
/// than the scalar single/double forms).
fn isVector(func: *const Function, v: Value) bool {
    return func.types.type_kind(func.valueType(v)) == .vector;
}

/// A SIMD lane's element kind: which register file a scalar extracted from, or packed
/// into, a vector lives in. Only 32-bit elements are supported, matching the `.4s`-only
/// lane encoders below; anything else (f64, f16, i64, i8, ...) is `null`.
const LaneKind = enum { f32, i32 };

fn laneKind(func: *const Function, vector_value: Value) ?LaneKind {
    const vec = switch (func.types.type_kind(func.valueType(vector_value))) {
        .vector => |vt| vt,
        else => return null,
    };
    if (vec.len != 4) return null;
    return switch (func.types.type_kind(vec.elem)) {
        .float => |f| if (f == .f32) .f32 else null,
        .int => |i| if (i.bits == 32) .i32 else null,
        else => null,
    };
}

/// Whether this backend's isel lowers `inst` (a `reduce` or `splat`) directly, so
/// `expandVectorLanesExcept` must leave it alone. Add-reduce and every splat are native for the
/// element kinds `laneKind` supports; integer XOR reduction is native too. Other reduce ops, and
/// any unsupported element kind, still need expansion (its `extract`/`struct_new` output goes
/// through this same `laneKind` gate further down, so it is rejected there instead, not here).
fn isByteVector(func: *const Function, value: Value) bool {
    const ty = func.types.type_kind(func.valueType(value));
    return ty == .vector and ty.vector.len == 16 and func.types.type_kind(ty.vector.elem) == .int and func.types.type_kind(ty.vector.elem).int.bits == 8;
}

/// Whether the lanes of a vector value are signed integers, which picks `sshr` over `ushr`.
fn signedLanes(func: *const Function, value: Value) bool {
    const vec = func.types.type_kind(func.valueType(value)).vector;
    return switch (func.types.type_kind(vec.elem)) {
        .int => |i| i.signedness == .signed,
        else => false,
    };
}

fn hasNativeVectorLaneOp(func: *const Function, inst: ir.function.Inst) bool {
    return switch (func.opcode(inst)) {
        .reduce => |red| switch (red.op) {
            .add => laneKind(func, red.vector) != null or isByteVector(func, red.vector),
            .bit_xor => laneKind(func, red.vector) == .i32,
            else => false,
        },
        .splat => laneKind(func, func.instResult(inst).?) != null or isByteVector(func, func.instResult(inst).?),
        else => false,
    };
}

fn isDouble(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f64,
        else => false,
    };
}

/// Whether `v` is an f16 (half). f16 is emulated: it lives in an S register as its f32
/// widening (so `isDouble(f16)` is false and every in-register op uses the S-form naturally),
/// and the boundaries widen/narrow with `fcvt`. `isHalf` marks the sites that must add that
/// widening/narrowing: memory load/store, narrowing converts, and arithmetic results.
fn isHalf(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f16,
        else => false,
    };
}

/// Whether `v` is a binary128 (`f128`) scalar float. On AAPCS64 it occupies a whole 128-bit
/// Q register (16 bytes), passed by value in v0..v7 and returned in v0, so its constant,
/// register move, spill/reload, memory load and store, and call placement all use the 128-bit
/// vector forms (`movVec`/`ldrQ`/`strQ`) an f32 or f64 does NOT, exactly like a SIMD vector.
/// Its arithmetic, compares, conversions, and sqrt have no aarch64 instruction and lower to
/// soft-fp libcalls before isel (see the shared `softfp` pass), so no f128 value reaches the
/// scalar-arithmetic path here.
fn isQuad(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f128,
        else => false,
    };
}

/// Whether `func` passes or returns an `f128`, which the Apple ABI cannot express the way this
/// backend emits it.
///
/// AAPCS64 passes an `f128` by value in v0..v7 and returns it in v0, which is the Q register
/// traffic the rest of this file emits. Zig targeting aarch64-macos passes the same signature in
/// INTEGER REGISTER PAIRS: a function returning its second argument becomes `mov x1, x3` then
/// `mov x0, x2`, so the arguments live in x0:x1 and x2:x3 and the result is read from x0:x1. The
/// same source for aarch64-linux is `mov v0.16b, v1.16b`.
///
/// Emitting the Q register form under that ABI is a silent wrong answer: the caller reads a result
/// out of registers the callee never wrote. A function that merely returns its argument untouched
/// is correct under either convention, so the simplest case hides it. Refusing until the
/// integer-pair convention is implemented is how this file already treats every quad operation it
/// has no instruction for.
fn usesQuadAbi(func: *const Function) bool {
    for (func.blockParams(@fromBackingInt(0))) |p| {
        if (isQuad(func, p)) return true;
    }
    for (0..func.blockCount()) |bi| {
        const term = func.terminator(@fromBackingInt(@as(u32, @intCast(bi)))) orelse continue;
        switch (term) {
            .ret => |r| for (r.values[0..r.count]) |v| {
                if (isQuad(func, v)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// The scalar-FP `ftype` selector for `v`'s register view. Under `fp16` (native FEAT_FP16), an
/// f16 lives in an H register and selects `.half`. Otherwise (the emulation, where an f16 lives
/// as its exact f32 widening in an S register) an f16 selects `.single` exactly as f32 does, so
/// the encoding is byte-identical to the pre-FEAT_FP16 output. f64 always selects `.double`.
fn fkindOf(func: *const Function, v: Value, fp16: bool) encode.FKind {
    if (fp16 and isHalf(func, v)) return .half;
    return if (isDouble(func, v)) .double else .single;
}

/// Round the f16 value held in the S view of `reg` to nearest-even half and re-widen it, in
/// place. This is the per-op IEEE rounding of the f16 emulation: an f16 arithmetic result or
/// f32->f16 convert is first computed in f32, then this narrows it to half and widens back so
/// the S register again holds an exact half value. Skipping it would keep f32 precision, which
/// is WRONG for f16 semantics (each op must round to nearest-even half).
fn roundToHalf(allocator: std.mem.Allocator, code: *std.ArrayList(u32), reg: Reg) Error!void {
    try code.append(allocator, encode.fcvtHfromS(reg, reg));
    try code.append(allocator, encode.fcvtSfromH(reg, reg));
}

/// Where an argument or parameter is passed: which file, and its index within that
/// file (registers x0-x7 / v0-v7, or a stack slot when the index is 8 or more). `sret_ptr` marks
/// the AAPCS64 hidden result pointer. It travels in the indirect-result register
/// `x8`, outside the x0-x7 argument pool. It consumes no ordinary argument register, so its
/// `idx`/`class` are not read for register placement.
const ArgLoc = struct {
    class: Class,
    idx: usize,
    sret_ptr: bool = false,
    /// Apple arm64 passes every unnamed variadic argument on the stack, even while
    /// argument registers remain. This flag represents that independently of `idx`.
    on_stack: bool = false,
};

/// Assign each of `values` its ABI argument location. When `sret` is true, the FIRST
/// value is the hidden result pointer. It is marked `sret_ptr` (it rides in `x8`, not the x0-x7
/// pool), and the remaining values fill x0-x7 / v0-v7 from the start as if it were absent. With
/// `sret` false this is the plain positional assignment.
fn computeArgLocs(func: *const Function, values: []const Value, out: []ArgLoc, sret: bool) void {
    var gi: usize = 0;
    var fi: usize = 0;
    for (values, 0..) |v, k| {
        if (sret and k == 0) {
            out[k] = .{ .class = .gpr, .idx = 0, .sret_ptr = true };
            continue;
        }
        if (regClass(func, v) == .fpr) {
            out[k] = .{ .class = .fpr, .idx = fi };
            fi += 1;
        } else {
            out[k] = .{ .class = .gpr, .idx = gi };
            gi += 1;
        }
    }
}

fn computeCallArgLocs(func: *const Function, values: []const Value, out: []ArgLoc, sret: bool, abi: Abi, is_variadic: bool, num_fixed: u32) void {
    computeArgLocs(func, values, out, sret);
    if (abi != .apple or !is_variadic) return;
    const hidden: usize = @intFromBool(sret);
    const first_vararg = hidden + @min(@as(usize, num_fixed), values.len -| hidden);
    for (out[first_vararg..]) |*loc| loc.on_stack = true;
}

fn argOnStack(loc: ArgLoc) bool {
    return !loc.sret_ptr and (loc.on_stack or loc.idx >= 8);
}

/// The stack footprint (byte size and alignment) of an argument of `p`'s type under the Apple arm64
/// ABI, which packs a stack argument at its natural size and alignment rather than padding it to an
/// 8-byte slot: in particular, spilled i8/i16/i32 values occupy 1/2/4 bytes. AAPCS64 always uses 8.
fn appleStackFootprint(func: *const Function, p: Value) struct { size: u15, alignment: u15 } {
    return switch (func.types.type_kind(func.valueType(p))) {
        .bool => .{ .size = 1, .alignment = 1 },
        .int => |i| if (i.bits <= 8)
            .{ .size = 1, .alignment = 1 }
        else if (i.bits <= 16)
            .{ .size = 2, .alignment = 2 }
        else if (i.bits <= 32)
            .{ .size = 4, .alignment = 4 }
        else
            .{ .size = 8, .alignment = 8 },
        .float => |f| switch (f) {
            .f64 => .{ .size = 8, .alignment = 8 },
            .f128 => .{ .size = 16, .alignment = 16 },
            else => .{ .size = 4, .alignment = 4 }, // f32, and an f16 held as its f32 widening
        },
        .vector => .{ .size = 16, .alignment = 16 },
        .ptr => .{ .size = 8, .alignment = 8 },
        else => .{ .size = 8, .alignment = 8 },
    };
}

/// Fill `out` with each stack argument's byte offset and return the unrounded size of the Apple
/// outgoing/incoming argument area. Register arguments do not consume stack space. The arguments
/// that overflow the independent x/v register banks nevertheless share ONE stack area, in source
/// order; keeping separate gpr/fpr cursors makes a mixed signature alias two arguments at offset 0.
fn computeAppleStackOffsets(func: *const Function, values: []const Value, locs: []const ArgLoc, out: []u15, is_variadic: bool, num_fixed: u32, sret: bool) usize {
    std.debug.assert(values.len == locs.len and values.len == out.len);
    var run: u15 = 0;
    const first_vararg = @as(usize, @intFromBool(sret)) + @as(usize, num_fixed);
    for (values, locs, 0..) |v, l, i| {
        if (!argOnStack(l)) continue;
        const fp = appleStackFootprint(func, v);
        const variadic = is_variadic and i >= first_vararg;
        const alignment: u15 = if (variadic) @max(8, fp.alignment) else fp.alignment;
        run = std.mem.alignForward(u15, run, alignment);
        out[i] = run;
        run += if (variadic) std.mem.alignForward(u15, fp.size, 8) else fp.size;
    }
    return run;
}

/// The byte offset, from the incoming argument-area base, of a stack-passed parameter `p` at ABI
/// location `l` (whose `idx` is 8 or more). AAPCS64 gives every stack argument an 8-byte slot. The
/// Apple ABI packs them at their natural sizes, so those offsets are precomputed into `apple_off`.
fn incomingStackByteOff(caps: ModelCaps, apple_off: *const std.AutoHashMapUnmanaged(Value, u15), p: Value, l: ArgLoc) usize {
    return switch (caps.abi) {
        .aapcs64 => 8 * (l.idx - 8),
        .apple => apple_off.get(p).?,
    };
}

/// Load a stack-passed gpr parameter `p` from `[sp + off]` into `dst`. Under the Apple ABI a narrow
/// integer consumes only its natural 1/2/4 bytes, so a 64-bit `ldr` would pull in adjacent arguments;
/// load exactly that width, sign- or zero-extended by the value's signedness. AAPCS64 keeps the plain
/// 64-bit load (its 8-byte slot holds the value in the low bytes), so it stays byte-identical.
fn emitGprStackLoad(allocator: std.mem.Allocator, code: *std.ArrayList(u32), dst: Reg, off: usize, caps: ModelCaps, func: *const Function, p: Value) Error!void {
    if (off > max_frame_offset) return error.Unsupported;
    if (caps.abi != .apple) return code.append(allocator, encode.ldrOff(dst, sp, @intCast(off)));
    switch (func.types.type_kind(func.valueType(p))) {
        .bool => try code.append(allocator, encode.ldrbOff(dst, sp, @intCast(off))),
        .int => |i| if (i.bits <= 8)
            try code.append(allocator, if (i.signedness == .signed) encode.ldrsbOff(dst, sp, @intCast(off)) else encode.ldrbOff(dst, sp, @intCast(off)))
        else if (i.bits <= 16)
            try code.append(allocator, if (i.signedness == .signed) encode.ldrshOff(dst, sp, @intCast(off)) else encode.ldrhOff(dst, sp, @intCast(off)))
        else if (i.bits <= 32)
            try code.append(allocator, if (i.signedness == .signed) encode.ldrsw(dst, sp, @intCast(off)) else encode.ldrW(dst, sp, @intCast(off)))
        else
            try code.append(allocator, encode.ldrOff(dst, sp, @intCast(off))),
        else => try code.append(allocator, encode.ldrOff(dst, sp, @intCast(off))),
    }
}

fn emitAppleGprStackStore(allocator: std.mem.Allocator, code: *std.ArrayList(u32), src: Reg, off: u15, func: *const Function, arg: Value) Error!void {
    switch (func.types.type_kind(func.valueType(arg))) {
        .bool => try code.append(allocator, encode.strbOff(src, sp, @intCast(off))),
        .int => |i| if (i.bits <= 8)
            try code.append(allocator, encode.strbOff(src, sp, @intCast(off)))
        else if (i.bits <= 16)
            try code.append(allocator, encode.strhOff(src, sp, @intCast(off)))
        else if (i.bits <= 32)
            try code.append(allocator, encode.strW(src, sp, @intCast(off)))
        else
            try code.append(allocator, encode.strOff(src, sp, off)),
        else => try code.append(allocator, encode.strOff(src, sp, off)),
    }
}

const Move = struct { src: Reg, dst: Reg };
pub const Fixup = struct {
    at: usize,
    target: u32,
    cond: ?encode.Cond = null,
    test_reg: ?struct { reg: Reg, nonzero: bool, wide: bool = false } = null,
    /// Word index named by an `adr` placeholder. Unlike a branch fixup, this names emitted code
    /// directly instead of an IR block.
    adr_target: ?usize = null,
    /// Local branch label, remapped alongside code when peepholes shrink it.
    word_target: ?usize = null,
    /// Word index used as the base of a dense-switch offset table. Null identifies an ordinary
    /// branch fixup. A table row stores `(target - table_base)` in instruction words.
    table_base: ?usize = null,
    /// Byte lane within a packed dense-switch table word. Null selects one full word per row.
    table_byte_shift: ?u5 = null,
};

const DenseSwitch = struct {
    value: Value,
    targets: []Block,
    dispatch: []Block,
    default_target: Block,
    needs_bounds_check: bool,
};

const HoistedDenseSwitch = struct {
    dispatch: usize,
    entry: usize,
};

fn loopHasCall(func: *const Function, natural_loop: *const loops.Loop) bool {
    for (0..func.blockCount()) |bi| {
        if (!natural_loop.contains(bi)) continue;
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .call, .call_indirect => if (!isInlineCall(func, inst)) return true,
            else => {},
        };
    }
    return false;
}

fn uniquePredecessor(func: *const Function, target: usize) ?usize {
    var predecessor: ?usize = null;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        var reaches_target = false;
        for (func.blockInsts(block)) |inst| switch (func.opcode(inst)) {
            .@"if" => |cf| {
                reaches_target = @backingInt(cf.then.target) == target or @backingInt(cf.@"else".target) == target;
            },
            else => {},
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |jump| reaches_target = reaches_target or @backingInt(jump.target) == target,
            .ret => {},
        };
        if (!reaches_target) continue;
        if (predecessor != null) return null;
        predecessor = bi;
    }
    return predecessor;
}

fn visibleLoopEntry(func: *const Function, alloc: *const Allocation, start: usize) ?usize {
    var entry = start;
    for (0..func.blockCount()) |_| {
        const block: Block = @fromBackingInt(@intCast(entry));
        if (transparentForwardTarget(func, alloc, block) == null) return entry;
        entry = uniquePredecessor(func, entry) orelse return null;
    }
    return null;
}

/// Select one loop-resident dense switch whose table base can live in the otherwise-unused x15.
/// The smallest containing natural loop wins, which keeps the base live over the shortest region.
/// An ADR is safe to speculate at a guarded entry even when that entry can also bypass the loop.
fn findHoistedDenseSwitch(
    func: *const Function,
    plans: []const ?DenseSwitch,
    skip_dispatch: []const bool,
    loop_info: *const loops.LoopInfo,
    alloc: *const Allocation,
    compact_switch_tables: bool,
    model: peephole.MachineModel,
) ?HoistedDenseSwitch {
    if (alloc.spill_count != 0) return null;

    var best: ?HoistedDenseSwitch = null;
    var best_size: usize = std.math.maxInt(usize);
    var best_header: u32 = std.math.maxInt(u32);
    for (plans, 0..) |maybe_plan, dispatch| {
        if (maybe_plan == null) continue;
        const baseline = [_]u32{
            encode.adr(scratch_imm, 0),
            if (compact_switch_tables)
                encode.ldrbReg(scratch_move, scratch_imm, .x0)
            else
                encode.ldrWReg(scratch_move, scratch_imm, .x0),
            encode.addShifted64(scratch_move, scratch_imm, scratch_move, 2),
            encode.br(scratch_move),
        };
        const candidate = [_]u32{
            if (compact_switch_tables)
                encode.ldrbReg(scratch_move, spill_res, .x0)
            else
                encode.ldrWReg(scratch_move, spill_res, .x0),
            encode.addShifted64(scratch_move, spill_res, scratch_move, 2),
            encode.br(scratch_move),
        };
        if (!peephole.scoreWords(&candidate, model).accepts(peephole.scoreWords(&baseline, model))) continue;

        for (loop_info.loops) |*natural_loop| {
            const split_entry = natural_loop.entry orelse continue;
            const entry = visibleLoopEntry(func, alloc, split_entry) orelse continue;
            if (!natural_loop.contains(dispatch) or skip_dispatch[entry] or loopHasCall(func, natural_loop)) continue;
            var size: usize = 0;
            for (natural_loop.body) |inside| size += @intFromBool(inside);
            if (size > best_size or (size == best_size and natural_loop.header >= best_header)) continue;
            best = .{ .dispatch = dispatch, .entry = entry };
            best_size = size;
            best_header = natural_loop.header;
        }
    }
    return best;
}

/// Return the non-negative upper bound proved by `value = x & constant`. Bitwise AND cannot set a
/// bit absent from a non-negative constant, so the numeric result is at most that constant. This is
/// deliberately a local machine-selection proof: it only removes a switch bounds check when the
/// defining instruction and literal are both still explicit in the final IR.
fn maskedUpperBound(func: *const Function, value: Value) ?u64 {
    const inst = func.definingInst(value) orelse return null;
    const arith = switch (func.opcode(inst)) {
        .arith => |a| if (a.op == .bit_and) a else return null,
        else => return null,
    };
    for ([_]Value{ arith.lhs, arith.rhs }) |operand| {
        const constant_inst = func.definingInst(operand) orelse continue;
        const constant = switch (func.opcode(constant_inst)) {
            .iconst => |c| c,
            else => continue,
        };
        if (constant >= 0) return @intCast(constant);
    }
    return null;
}

fn forwardedTarget(func: *const Function, start: Block) Block {
    var block = start;
    for (0..func.blockCount()) |_| {
        if (func.blockInsts(block).len != 0 or func.blockParams(block).len != 0) return block;
        const term = func.terminator(block) orelse return block;
        if (term != .jump or func.blockArgs(term.jump).len != 0) return block;
        block = term.jump.target;
    }
    return start;
}

fn collectDenseSwitch(
    allocator: std.mem.Allocator,
    func: *const Function,
    block: Block,
    value: *?Value,
    default_target: *?Block,
    labels: *std.ArrayList(i64),
    targets: *std.ArrayList(Block),
    dispatch: *std.ArrayList(Block),
) !bool {
    const insts = func.blockInsts(block);
    if (insts.len < 2) return false;
    const if_op = func.opcode(insts[insts.len - 1]);
    if (if_op != .@"if") return false;
    const cmp_op = func.opcode(insts[insts.len - 2]);
    if (cmp_op != .icmp or func.instResult(insts[insts.len - 2]) != if_op.@"if".cond) return false;
    const cmp = cmp_op.icmp;
    const constant_inst = func.definingInst(cmp.rhs) orelse return false;
    const constant_op = func.opcode(constant_inst);
    if (constant_op != .iconst) return false;
    if (func.blockArgs(if_op.@"if".then).len != 0 or func.blockArgs(if_op.@"if".@"else").len != 0) return false;
    if (value.*) |seen| {
        if (seen != cmp.lhs) return false;
    } else value.* = cmp.lhs;
    try dispatch.append(allocator, block);

    if (cmp.op == .eq) {
        const fallback = forwardedTarget(func, if_op.@"if".@"else".target);
        if (default_target.*) |seen| {
            if (seen != fallback) return false;
        } else default_target.* = fallback;
        try labels.append(allocator, constant_op.iconst);
        try targets.append(allocator, if_op.@"if".then.target);
        return true;
    }
    if (cmp.op != .le) return false;
    return try collectDenseSwitch(allocator, func, if_op.@"if".then.target, value, default_target, labels, targets, dispatch) and
        try collectDenseSwitch(allocator, func, if_op.@"if".@"else".target, value, default_target, labels, targets, dispatch);
}

fn findDenseSwitches(allocator: std.mem.Allocator, func: *const Function, skip: []bool) ![]?DenseSwitch {
    const plans = try allocator.alloc(?DenseSwitch, func.blockCount());
    errdefer allocator.free(plans);
    @memset(plans, null);
    for (0..func.blockCount()) |bi| {
        if (skip[bi]) continue;
        var labels: std.ArrayList(i64) = .empty;
        defer labels.deinit(allocator);
        var targets: std.ArrayList(Block) = .empty;
        defer targets.deinit(allocator);
        var dispatch: std.ArrayList(Block) = .empty;
        defer dispatch.deinit(allocator);
        var value: ?Value = null;
        var default_target: ?Block = null;
        const root: Block = @fromBackingInt(@intCast(bi));
        if (!try collectDenseSwitch(allocator, func, root, &value, &default_target, &labels, &targets, &dispatch)) continue;
        if (labels.items.len < 8 or labels.items[0] != 0 or labels.items.len > 4096) continue;
        var dense = true;
        for (labels.items, 0..) |label, i| if (label != @as(i64, @intCast(i))) {
            dense = false;
            break;
        };
        if (!dense) continue;
        var needs_bounds_check = true;
        // The ordinary plan has entries 0..N-1 and branches out for every index >= N. When the
        // selector is masked to at most N, append the default as entry N: all possible values are
        // now represented and the hot dispatch needs no compare/conditional branch.
        if (maskedUpperBound(func, value.?) == @as(?u64, @intCast(labels.items.len))) {
            try targets.append(allocator, default_target.?);
            needs_bounds_check = false;
        }
        const owned_targets = try allocator.dupe(Block, targets.items);
        errdefer allocator.free(owned_targets);
        const owned_dispatch = try allocator.dupe(Block, dispatch.items);
        errdefer allocator.free(owned_dispatch);
        plans[bi] = .{
            .value = value.?,
            .targets = owned_targets,
            .dispatch = owned_dispatch,
            .default_target = default_target.?,
            .needs_bounds_check = needs_bounds_check,
        };
        for (dispatch.items[1..]) |child| skip[@backingInt(child)] = true;
    }
    return plans;
}

/// What an emitted relocation patches: a `bl`'s call target (the default), one
/// half of a direct `global_addr`'s `adrp`+`add` pair (the page delta / the page-offset
/// lo12, resolved together once the symbol's runtime address is known), or one half of a
/// GOT-indirect `global_addr`'s `adrp`+`ldr` pair (`.got_pg` patches the adrp to the GOT
/// entry's page, `.got_lo12` patches the ldr's imm12 to the GOT entry's lo12>>3).
pub const Kind = enum { call, adrp_pg, add_pgoff, got_pg, got_lo12 };

/// A relocation: the word index of an instruction whose immediate names a symbol,
/// patched once the symbol's address is known (a later task for `.adrp_pg`/`.add_pgoff`).
/// Today only `.call`, a `bl`, is actually resolved by `link.zig`.
pub const Reloc = struct { offset: usize, symbol: []const u8, kind: Kind = .call };

/// Machine words plus the call relocations for the linker to resolve.
/// One row of the source-line table: the byte offset (from the function start) where a new
/// source line's code begins, and that line. Built from the `debug.line` IR attributes.
pub const LineEntry = struct { offset: u32, line: u32 };

pub const Compiled = struct {
    code: []u32,
    relocs: []Reloc,
    lines: []LineEntry = &.{},

    pub fn deinit(self: *Compiled, allocator: std.mem.Allocator) void {
        allocator.free(self.code);
        allocator.free(self.relocs);
        allocator.free(self.lines);
    }
};

/// Where a value lives at a given program point: a register or a stack spill slot. A whole-life
/// value has one location for its entire range (today's `reg`/`spill`). A split value has several,
/// selected by position through `segments`.
const Location = union(enum) { reg: Reg, slot: u32 };

/// One piece of a split value's life: the value lives in `loc` from position `from` until the next
/// segment (or, for the last one, to the end of its range). `segments[0].from` is the value's def
/// position, so a lookup at any position at or after the def resolves to some segment.
const Segment = struct { from: u32, loc: Location };

/// One precomputed control-flow-edge move, translated from a `wimmer.Move`. It shuffles `src`
/// into `dst`, where `class` (0 gpr, 1 fpr) selects the move/load/store width. The shared allocator
/// already ORDERED these into a valid parallel-move sequence (every source read before it is
/// overwritten, cycles broken and slot-to-slot shuffles routed through the class scratch), so the
/// emitter replays them op-by-op with no reordering.
const EdgeMove = struct {
    src: Location,
    dst: Location,
    class: u16,
    coalesce_result: bool = false,
    source_dead: bool = false,
    destination_free_other_edges: bool = false,
};

/// The ordered move list on one control-flow edge `pred -> succ` (translated from `wimmer.EdgeMoves`
/// into this backend's `Location` space). Keyed by the block pair so emission can find
/// the moves for the edge it is currently lowering (the block being emitted plus the jump target,
/// including the forwarding blocks `splitCriticalEdges` inserted).
const EdgeMoveSet = struct {
    pred: Block,
    succ: Block,
    moves: []EdgeMove,
    consumed: bool = false,
};

const MatchingEdgeMoves = struct { lhs: *EdgeMoveSet, rhs: *EdgeMoveSet };

/// A store or reload the emitter must insert at a split boundary. `at` is the instruction position
/// the action lands before (the position at which the pool was exhausted for a tail split). `store`
/// writes the victim's register to its new slot before the taker overwrites the register at `at`.
/// `reload` brings a value back into a register. `value` selects the ldr/str form
/// (vector vs fp vs gpr). `slot_to_slot` re-homes a spilled value from one
/// slot to another WITHOUT ever holding it in a value register. `emitSplitAction` expands it into a
/// reload-then-store pair through the class scratch. `reg`/`move_from` stay at their defaults and
/// are never read for this kind, since the scratch register is implied by `value`'s class, not
/// carried in the action.
const SplitAction = struct {
    at: u32,
    kind: enum { store, reload, move, slot_to_slot },
    value: Value,
    reg: Reg,
    slot: u32 = 0,
    /// The SOURCE register of a `.move` (a register-to-register re-home at a split point). `reg` is
    /// the destination. Only the shared Wimmer translation produces `.move`. The native `allocate`
    /// never does, so it leaves this at its default and the native drain never reads it.
    move_from: Reg = .zr,
    /// The SOURCE slot of a `.slot_to_slot` re-home. `slot` is the destination. Only the shared
    /// Wimmer translation produces `.slot_to_slot`. The native `allocate` never does.
    move_from_slot: u32 = 0,
};

/// The result of register allocation.
const Allocation = struct {
    reg: RegMap = .empty, // value -> register (index, class implied by the value type)
    spill: std.AutoHashMapUnmanaged(Value, u32) = .empty, // value -> spill slot index
    // Split values only: value -> ascending-by-`from` segment list. Empty means no value was split,
    // so `locationAt` falls back to `reg`/`spill` and emission is byte-identical to before splitting.
    segments: std.AutoHashMapUnmanaged(Value, []Segment) = .empty,
    // Stores/reloads to emit at split boundaries, appended in monotonically-ascending `at` order.
    // Empty means no value was split, so emission is byte-identical to before splitting.
    actions: std.ArrayList(SplitAction) = .empty,
    // Precomputed, ordered control-flow-edge moves (the shared Wimmer path only). `edge_move_driven`
    // marks this as an edge-move-authoritative allocation: emission then replays these per edge and
    // never derives block-param moves itself. Empty + false is the DEFAULT `compileFunction` path,
    // whose edge lowering stays byte-identical (it keeps deriving block-param moves).
    edge_moves: []EdgeMoveSet = &.{},
    edge_move_driven: bool = false,
    def_pos: []u32 = &.{}, // per value: its definition position (copied from Liveness, and the emission assert reads it)
    saved_gpr: std.ArrayList(Reg) = .empty, // callee-saved x-registers the allocation used
    saved_fpr: std.ArrayList(Reg) = .empty, // callee-saved v-registers the allocation used
    spill_count: u32 = 0,

    fn deinit(self: *Allocation, allocator: std.mem.Allocator) void {
        self.reg.deinit(allocator);
        self.spill.deinit(allocator);
        var seg_it = self.segments.valueIterator();
        while (seg_it.next()) |segs| allocator.free(segs.*);
        self.segments.deinit(allocator);
        self.actions.deinit(allocator);
        for (self.edge_moves) |em| allocator.free(em.moves);
        allocator.free(self.edge_moves);
        // `def_pos` is always a heap-owned dupe (the `&.{}` sentinel is a zero-length slice with no
        // backing allocation, and freeing that is a no-op), so an unconditional free is safe.
        allocator.free(self.def_pos);
        self.saved_gpr.deinit(allocator);
        self.saved_fpr.deinit(allocator);
    }
};

/// Capabilities a model-aware call site threads into `compileFunction`. Grouped into one struct
/// (rather than growing `compileFunction`'s parameter list one flag per model feature) so adding
/// the next capability never touches every existing call site. `.{}` is exactly today's behavior
/// for every non-model caller (`selectFunction`, `selectFunctionWithLines`, and the direct
/// `compileFunction` callers in `link.zig`/`object.zig`): no loop-header alignment padding, the
/// base-ISA f16 EMULATION (an f16 held as its f32 widening in an S register, rounded per-op with
/// `fcvt`), and the `fuse_*` flags at their base-ISA-available defaults. `fuse_cmp_branch` gates
/// the compare-into-branch fold (see `fusesIntoNextIf`). The rest are foundation only. No fold
/// reads them yet, so they are inert either way.
/// The aarch64 calling convention. `aapcs64` is the standard ARM64 ABI (ELF/Linux): every
/// stack-passed argument gets an 8-byte slot. `apple` is Apple's ARM64 ABI (macOS/iOS): a
/// stack-passed argument is packed at its natural size and alignment (a 4-byte `int` or `float`
/// occupies 4 stack bytes, not 8), so the on-stack layout differs once arguments spill past the
/// registers. Register passing (x0-x7 / v0-v7) is identical between the two. The object/ELF path
/// always uses `aapcs64`; the in-process JIT selects the HOST convention (see `native.zig`), so a
/// function JIT-executed on a Darwin host must read and write its stack arguments Apple-packed.
pub const Abi = enum { aapcs64, apple };

pub const ModelCaps = struct {
    /// The calling convention for argument passing. Defaults to `aapcs64` (every non-JIT caller and
    /// the object path). The JIT path passes the host's convention.
    abi: Abi = .aapcs64,
    /// Loop-header alignment in bytes (0 disables it). See `compileFunction`'s doc comment.
    fetch_align: u16 = 0,
    /// Use NATIVE half-precision arithmetic (H-form ops, an f16 held in an H register, single-
    /// rounded, no per-op widen/narrow) instead of the emulation. Set only when the target model's
    /// `features.aarch64.fp16` (FEAT_FP16) is true (see `selectFunctionForModel`). When false the
    /// f16 lowering is byte-identical to the pre-FEAT_FP16 emulation.
    fp16: bool = false,
    machine_model: peephole.MachineModel = .{},
    /// Let move-free edges fall through outside loops too. Emission retries
    /// with the conservative layout if a direct conditional is out of range.
    direct_fallthrough: bool = true,
    /// Fuse a compare into its consumer branch (CMP+Bcc becomes a single conditional branch on flags).
    /// Base-ISA on every aarch64 core, so true by default. Gates `fusesIntoNextIf` (see its doc
    /// comment). When false, it falls back to materializing the boolean with `cset` then testing it with
    /// `cbnz`, exactly as if the icmp/if pair were never eligible to fuse.
    fuse_cmp_branch: bool = true,
    sign_extend_loads: bool = false,
    wide_zero_branch: bool = false,
    /// Fuse an arithmetic op's flag-setting form into its consumer branch (e.g. ADDS+Bcc). Base-
    /// ISA on every aarch64 core, so true by default. Gates `Ctx.fuse_arith_branch`, which the
    /// arith-branch fold (`fusesArithIntoBranch`) reads at both the arith-skip site and the S-form
    /// emit site. When false, it falls back to materializing the arith plainly and keeping the separate
    /// `cmp` in the fused compare-and-branch path, exactly as if the arith/icmp/if triple were
    /// never eligible to fold.
    fuse_arith_branch: bool = true,
    /// Fuse a shift into a following add (ADD Xd, Xn, Xm, LSL #imm). Base-ISA on every aarch64
    /// core, so true by default. No fold reads this yet.
    fuse_shift_add: bool = true,
    /// Fuse a high/low address-pair computation (ADRP+ADD) into one microarch-recognized macro-op.
    /// Microarch-specific (not every core's front end recognizes the pair), so off unless the
    /// model declares it. No fold reads this yet.
    fuse_addr_hi_lo: bool = false,
};

/// Select A64 words for `func`, discarding relocations. The caller owns the slice.
pub fn selectFunction(allocator: std.mem.Allocator, func: *const Function) Error![]u32 {
    const compiled = try compileFunction(allocator, func, .{});
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// Like `selectFunction`, but pads loop-header blocks with nops so they land on a
/// `fetch_align`-byte boundary (a performance hint from the microarch model, 0
/// disables it). Never changes the function's result, only where headers fall.
pub fn selectFunctionAligned(allocator: std.mem.Allocator, func: *const Function, fetch_align: u16) Error![]u32 {
    const compiled = try compileFunction(allocator, func, .{ .fetch_align = fetch_align });
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// Compile `func` tuned to `model`: the machine-level hooks read the model's `fetch_align`
/// (loop-header alignment), `features.aarch64.fp16` (whether to use native FEAT_FP16 half
/// arithmetic instead of the emulation), and `fuse_cmp_branch` (whether the compare-into-branch
/// fold runs). An inert model (fetch_align 0, fp16 false, fuse_cmp_branch true, the base-ISA
/// default) makes this byte-identical to `selectFunction`. Builds the full `ModelCaps` and calls
/// `compileFunction` directly rather than through `selectFunctionAligned`, since that narrower
/// entry point only ever carries `fetch_align`.
pub fn selectFunctionForModel(allocator: std.mem.Allocator, func: *const Function, model: *const mm.Model) Error![]u32 {
    // Passing a foreign-arch model here is a caller bug, not a runtime fault.
    std.debug.assert(model.arch == .aarch64);
    const compiled = try compileFunction(allocator, func, capsForModel(model));
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// The `ModelCaps` `selectFunctionForModel` builds for `model`. Split out so the model-to-caps
/// mapping is unit-testable without compiling a whole function. Asserts `model.arch == .aarch64`,
/// same as the caller above.
pub fn capsForModel(model: *const mm.Model) ModelCaps {
    std.debug.assert(model.arch == .aarch64);
    return .{
        .fetch_align = model.fetch_align,
        .fp16 = model.arch == .aarch64 and model.features.aarch64.fp16,
        .machine_model = machineModelFor(model),
        // On A53, consume the comparison directly to avoid materializing a boolean.
        .fuse_cmp_branch = model.fuses(.cmp_branch) or model.tag == .@"cortex-a53",
        .sign_extend_loads = model.tag == .@"cortex-a53",
        .wide_zero_branch = model.tag == .@"cortex-a53",
        .fuse_arith_branch = model.fuses(.arith_branch),
        .fuse_shift_add = model.fuses(.shift_add),
        .fuse_addr_hi_lo = model.fuses(.addr_hi_lo),
    };
}

fn machineModelFor(model: *const mm.Model) peephole.MachineModel {
    const lhs: Value = undefined;
    const rhs: Value = undefined;
    const add: ir.function.Opcode = .{ .arith = .{ .op = .add, .lhs = lhs, .rhs = rhs } };
    const mul: ir.function.Opcode = .{ .arith = .{ .op = .mul, .lhs = lhs, .rhs = rhs } };
    const div: ir.function.Opcode = .{ .arith = .{ .op = .div, .lhs = lhs, .rhs = rhs } };
    const load: ir.function.Opcode = .{ .load = .{ .ptr = lhs } };
    const branch: ir.function.Opcode = .{ .@"if" = .{ .cond = lhs, .then = undefined, .@"else" = undefined } };
    return .{
        .issue_width = model.issue_width,
        .units = model.units,
        .latency = .{
            .alu = @intCast(model.latency(add)),
            .mul = @intCast(model.latency(mul)),
            .div = @intCast(model.latency(div)),
            .mem = @intCast(model.latency(load)),
            .branch = @intCast(model.latency(branch)),
            .fpsimd = @intCast(model.latency(mul)),
        },
        .throughput = .{
            .alu = @intCast(model.throughput(add, false)),
            .mul = @intCast(model.throughput(mul, false)),
            .div = @intCast(model.throughput(div, false)),
            .mem = @intCast(model.throughput(load, false)),
            .branch = @intCast(model.throughput(branch, false)),
            .fpsimd = @intCast(model.throughput(mul, true)),
        },
    };
}

test "capsForModel reads ampere-altra's fusion table: cmp/arith/shift on, addr_hi_lo off" {
    const caps = capsForModel(mm.modelFor(.@"ampere-altra"));
    try std.testing.expect(caps.fuse_cmp_branch);
    try std.testing.expect(caps.fuse_arith_branch);
    try std.testing.expect(caps.fuse_shift_add);
    try std.testing.expect(!caps.fuse_addr_hi_lo);
}

test "cortex-a53 lowers compare and branch directly without a hardware fusion rule" {
    const model = mm.modelFor(.@"cortex-a53");
    try std.testing.expect(!model.fuses(.cmp_branch));
    try std.testing.expect(capsForModel(model).fuse_cmp_branch);
}

test "wide zero branches check bits above the low word" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const word = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const boolean = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const zero_block = try func.appendBlock();
    const nonzero_block = try func.appendBlock();
    const input = try func.appendBlockParam(entry, word);
    const zero = try func.appendInst(entry, word, .{ .iconst = 0 });
    const condition = try func.appendInst(entry, boolean, .{ .icmp = .{ .op = .eq, .lhs = input, .rhs = zero } });
    try func.appendIf(entry, condition, .{ .target = zero_block }, .{ .target = nonzero_block });
    const one = try func.appendInst(nonzero_block, word, .{ .iconst = 1 });
    func.setTerminator(zero_block, .{ .ret = ir.function.Ret.one(zero) });
    func.setTerminator(nonzero_block, .{ .ret = ir.function.Ret.one(one) });
    var compiled = try compileFunction(allocator, &func, .{ .wide_zero_branch = true });
    defer compiled.deinit(allocator);
    var found = false;
    for (compiled.code) |word_bits| found = found or word_bits & 0xfe000000 == 0xb4000000;
    try std.testing.expect(found);
    if (@import("builtin").cpu.arch == .aarch64) {
        var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
        defer code.deinit();
        const call = code.entry(*const fn (u64) callconv(.c) u64, 0);
        try std.testing.expectEqual(@as(u64, 0), call(0));
        try std.testing.expectEqual(@as(u64, 1), call(1 << 32));
    }
}

/// Compiled code plus its source-line table (from the `debug.line` IR attributes).
pub const CodeWithLines = struct { code: []u32, lines: []LineEntry };

/// Like `selectFunction`, but also returns the source-line table for DWARF `.debug_line`.
/// Caller owns both slices.
pub fn selectFunctionWithLines(allocator: std.mem.Allocator, func: *const Function) Error!CodeWithLines {
    const compiled = try compileFunction(allocator, func, .{});
    allocator.free(compiled.relocs);
    return .{ .code = compiled.code, .lines = compiled.lines };
}

/// The `debug.line` source line attached to an IR instruction, if any.
fn lineOf(func: *const Function, inst: ir.function.Inst) ?u32 {
    var it = func.attributesOf(.{ .inst = inst });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "debug") and std.mem.eql(u8, c.key, "line")) {
            if (c.value == .int) return @intCast(c.value.int);
        },
        else => {},
    };
    return null;
}

/// Lane number of a backend-private four-way interleaved memory group. The loop vectorizer emits
/// four adjacent ordinary vector loads/stores with this tag; keeping the operands as ordinary IR
/// lets the shared allocator see every use while isel can collapse the group to one `ld4`/`st4`.
fn interleaveLane(func: *const Function, inst: ir.function.Inst) ?u2 {
    var it = func.attributesOf(.{ .inst = inst });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "interleave4")) {
            if (c.value == .int and c.value.int >= 0 and c.value.int < 4) return @intCast(c.value.int);
        },
        else => {},
    };
    return null;
}

fn interleaveScratch(lane: u2) Reg {
    return @fromBackingInt(@backingInt(fp_interleave_base) + @as(u5, lane));
}

fn interleaveResultLane(func: *const Function, value: Value) ?u2 {
    const inst = func.definingInst(value) orelse return null;
    var it = func.attributesOf(.{ .inst = inst });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "interleave4_result")) {
            if (c.value == .int and c.value.int >= 0 and c.value.int < 4) return @intCast(c.value.int);
        },
        else => {},
    };
    return null;
}

fn validInterleaveRun(func: *const Function, insts: []const ir.function.Inst, index: usize, load: bool) bool {
    const lane = interleaveLane(func, insts[index]) orelse return false;
    if (index < lane) return false;
    const start = index - lane;
    if (start + 4 > insts.len) return false;
    var ptr: ?Value = null;
    for (insts[start .. start + 4], 0..) |candidate, expected| {
        if (interleaveLane(func, candidate) != @as(u2, @intCast(expected))) return false;
        const candidate_ptr = if (load) switch (func.opcode(candidate)) {
            .load => |mem| blk: {
                if (mem.@"volatile" or mem.mask != null) return false;
                const result = func.instResult(candidate) orelse return false;
                if (laneKind(func, result) == null) return false;
                break :blk mem.ptr;
            },
            else => return false,
        } else switch (func.opcode(candidate)) {
            .store => |mem| blk: {
                if (mem.@"volatile" or mem.mask != null or laneKind(func, mem.value) == null) return false;
                break :blk mem.ptr;
            },
            else => return false,
        };
        if (ptr) |first| {
            if (candidate_ptr != first) return false;
        } else ptr = candidate_ptr;
    }
    return true;
}

fn isInlineCall(func: *const Function, inst: ir.function.Inst) bool {
    return func.isLookup16(inst) or func.laneOp(inst) != null or func.dotLane(inst) != null;
}

fn isLeaf(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if ((func.opcode(inst) == .call or func.opcode(inst) == .call_indirect) and !isInlineCall(func, inst)) return false;
        }
    }
    return true;
}

/// The largest argument count of any call (so the frame can reserve outgoing
/// stack-argument space). Zero if the function makes no calls.
fn maxCallArgs(func: *const Function) usize {
    var max: usize = 0;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            switch (func.opcode(inst)) {
                .call => |c| max = @max(max, func.valueList(c.args).len),
                .call_indirect => |c| max = @max(max, func.valueList(c.args).len),
                else => {},
            }
        }
    }
    return max;
}

/// Exact Apple stack-argument requirement of the largest call. Unlike AAPCS64's historical
/// fixed-slot calculation, Apple packs natural-width arguments and a vector/quad may consume 16
/// bytes, so argument count alone can under-reserve the caller's outgoing area.
fn maxAppleCallBytes(func: *const Function) usize {
    const Call = struct { args: []const Value, sret: bool, is_variadic: bool, num_fixed: u32 };
    var max: usize = 0;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const call: Call = switch (func.opcode(inst)) {
                .call => |c| .{ .args = func.valueList(c.args), .sret = c.sret, .is_variadic = c.is_variadic, .num_fixed = c.num_fixed },
                .call_indirect => |c| .{ .args = func.valueList(c.args), .sret = c.sret, .is_variadic = c.is_variadic, .num_fixed = c.num_fixed },
                else => continue,
            };
            var gi: usize = 0;
            var fi: usize = 0;
            var run: u15 = 0;
            for (call.args, 0..) |arg, i| {
                if (call.sret and i == 0) continue;
                const idx = if (regClass(func, arg) == .fpr) blk: {
                    defer fi += 1;
                    break :blk fi;
                } else blk: {
                    defer gi += 1;
                    break :blk gi;
                };
                const hidden: usize = @intFromBool(call.sret);
                const variadic = call.is_variadic and i >= hidden + call.num_fixed;
                if (!variadic and idx < 8) continue;
                const fp = appleStackFootprint(func, arg);
                run = std.mem.alignForward(u15, run, if (variadic) @max(8, fp.alignment) else fp.alignment);
                run += if (variadic) std.mem.alignForward(u15, fp.size, 8) else fp.size;
            }
            max = @max(max, run);
        }
    }
    return max;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

/// Number of nop words to insert so a block starting at `words` (current code length in
/// 4-byte words) lands on a `fetch_align`-byte boundary. Zero when fetch_align is at most
/// one word (already aligned) or the block is already on a boundary.
fn alignPadWords(words: usize, fetch_align: u16) usize {
    if (fetch_align <= 4) return 0;
    const per: usize = fetch_align / 4; // words per alignment boundary
    const rem = words % per;
    return if (rem == 0) 0 else per - rem;
}

fn restoreLoopAlignment(
    allocator: std.mem.Allocator,
    words: *std.ArrayList(u32),
    block_start: []usize,
    fixups: []Fixup,
    relocs: []Reloc,
    lines: []LineEntry,
    aligned_headers: []const bool,
    fetch_align: u16,
) std.mem.Allocator.Error!void {
    if (fetch_align <= 4) return;
    const old_len = words.items.len;
    const padding = try allocator.alloc(usize, old_len + 1);
    defer allocator.free(padding);
    @memset(padding, 0);

    var inserted: usize = 0;
    for (block_start, aligned_headers) |start, aligned| {
        if (!aligned or start >= old_len) continue;
        const count = alignPadWords(start + inserted, fetch_align);
        padding[start] += count;
        inserted += count;
    }
    if (inserted == 0) return;

    const added = try allocator.alloc(usize, old_len + 1);
    defer allocator.free(added);
    var running: usize = 0;
    for (padding, 0..) |count, index| {
        running += count;
        added[index] = running;
    }

    var realigned: std.ArrayList(u32) = .empty;
    errdefer realigned.deinit(allocator);
    try realigned.ensureTotalCapacity(allocator, old_len + inserted);
    for (words.items, 0..) |word, index| {
        for (0..padding[index]) |_| realigned.appendAssumeCapacity(encode.nop());
        realigned.appendAssumeCapacity(word);
    }
    for (0..padding[old_len]) |_| realigned.appendAssumeCapacity(encode.nop());

    for (block_start) |*start| start.* += added[start.*];
    for (fixups) |*fixup| {
        fixup.at += added[fixup.at];
        if (fixup.table_base) |base| fixup.table_base = base + added[base];
        if (fixup.adr_target) |target| fixup.adr_target = target + added[target];
        if (fixup.word_target) |target| fixup.word_target = target + added[target];
    }
    for (relocs) |*reloc| reloc.offset += added[reloc.offset];
    for (lines) |*line| {
        const word = line.offset / 4;
        line.offset = @intCast((word + added[word]) * 4);
    }
    words.deinit(allocator);
    words.* = realigned;
}

/// Rewrite `work` in place so address folding is SOUND under the fold-agnostic Wimmer allocator.
/// The shared allocator sees only the actual IR operands, so for a foldable
/// `p = arith_imm.add(base, imm); load(p)` it keeps `p` live to the load and lets `base` die at the
/// add, then reuses base's register. Emitting the fold (`[base, #imm]`, add dropped) would then read a
/// stale register. This rewrite makes the fold visible to the allocator INSTEAD of hiding it:
///   1. Repoint every folded load/store's `ptr` operand directly to its fold BASE, so the shared
///      `buildIntervals` sees `base` used AT the load/store position and keeps its live range correct.
///   2. Drop every now-dead address-add (its result had no use left once the folded ptr uses moved to
///      the base), so the allocator wastes no register on it.
/// `fold` stays consistent for emission: `folds` is keyed by the SURVIVING mem inst and holds the
/// base+off, so `baseOf` returns the (now raw) ptr = base and `offOf` the displacement. Only dead
/// adds are removed, never a mem inst, so the offsets survive. Runs on the CLONE, after critical-edge
/// splitting and BEFORE `wimmer.allocate`. Sound cross-block: base dominated the add and the add
/// dominated the load, so base dominates the load.
fn applyFoldRewrite(func: *Function, fold: *const addrfold.Analysis) Error!void {
    var it = fold.folds.iterator();
    while (it.next()) |entry| {
        const mem_inst = entry.key_ptr.*;
        const base = entry.value_ptr.base;
        // The displacement lives in the fold side table after ptr is rewritten.
        // Do not let a second indexed-address match discard that displacement.
        if (entry.value_ptr.off != 0) try func.addAttr(.{ .inst = mem_inst }, .{ .custom = .{ .namespace = "vulcan.aarch64", .key = "immediate-address", .value = .flag } });
        const op = func.opcodeMut(mem_inst);
        switch (op.*) {
            .load => |*l| l.ptr = base,
            .store => |*st| st.ptr = base,
            else => unreachable, // folds only ever holds a load or store
        }
    }
    // Drop the dead adds. A dead add's every use was a folded ptr use now repointed to the base, so its
    // result is unused. Assert that (a surviving use would mean dropping a live def = a miscompile)
    // before removing it. Removal order is irrelevant: no dead add's result feeds another instruction.
    for (0..func.blockCount()) |bi| {
        const list = func.blockInstsMut(@fromBackingInt(@intCast(bi)));
        var kept: usize = 0;
        for (list.items) |inst| {
            if (fold.isDeadAdd(inst)) {
                const result = func.instResult(inst).?; // an arith_imm always defines a result
                std.debug.assert(countUses(func, result) == 0);
                continue;
            }
            list.items[kept] = inst;
            kept += 1;
        }
        list.shrinkRetainingCapacity(kept);
    }
}

/// Compile `func` to A64 words and call relocations. The caller owns the result.
/// `fetch_align` is the microarch model's fetch granularity in bytes (0 disables loop-header
/// alignment, the behavior of every existing caller). When greater than one instruction word,
/// each loop-header block is padded with nops up to a `fetch_align` boundary before its code is
/// emitted, so a hot loop's fetch groups pack efficiently. This is purely a placement hint: the
/// padding falls straight through into the header and every branch fixup is patched from
/// `block_start` (recorded after padding), so it can never change what the function computes.
///
/// The register allocator is the SHARED Wimmer-Franz linear-scan-on-SSA allocator. The scan runs
/// on the SPLIT CFG, its target-independent `Allocation`
/// is translated into this backend's own representation by `translateAllocation`, and the
/// battle-tested `emitFromAllocation` turns it into machine code. There is NO fallback to the
/// retired native linear scan.
pub fn compileFunction(backing: std.mem.Allocator, func: *const Function, caps: ModelCaps) Error!Compiled {
    // aarch64 is the reference f16 backend. By default f16 is EMULATED: an
    // f16 value lives in an S register as its f32 WIDENING (a value exactly representable in
    // half). The boundaries do the rounding via base-ISA `fcvt` (no FEAT_FP16): a memory
    // load is `ldr h; fcvt s,h`, a store is `fcvt h,s; str h`, every arithmetic result and
    // narrowing convert rounds to nearest-even half with `fcvt h,s; fcvt s,h`. Under `fp16` the
    // Native path holds the f16 in an H register and uses the single-rounded H-form ops directly
    // (no widen/narrow). The other backends still reject f16 via `functionUsesF16` (kept for
    // them). Aarch64 no longer does.
    // Only SCALAR f16 is handled. f16 nested in a vector or aggregate would fall through to the
    // raw-vector path and miscompile the half lanes, so reject that composite case cleanly.
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;
    if (caps.abi == .apple and usesQuadAbi(func)) return error.Unsupported;

    // The Wimmer resolver needs a block on every critical edge to place its shuffle moves, so split
    // them FIRST, before any numbering is built. `splitCriticalEdges` MUTATES the function (it appends
    // forwarding blocks and retargets `if` edges), but the public entry points are `*const Function`
    // and a caller may reuse or SHARE its function across backends (the wasm-vs-aarch64 differential
    // does exactly this), so we must not touch the input. We split on an independently-owned deep
    // `clone` and compile that. The caller's function is left byte-for-byte pristine. This keeps every
    // public *const signature (`selectFunction`, `selectFunctionForModel`, link/object) unchanged.
    // Every pass below makes many small allocations and frees them together at the end. One arena
    // takes them all, so the caller's allocator sees only the finished code.
    var arena: std.heap.ArenaAllocator = .init(backing);
    defer arena.deinit();
    const allocator = arena.allocator();

    var work = try func.clone(allocator);
    defer work.deinit();
    try lowerPopcounts(allocator, &work);
    try lowerWideningShifts(allocator, &work);

    _ = try ir.expand.expandNvFp4(allocator, &work);
    _ = try ir.expand.expandLowFloat(allocator, &work);
    // Add/XOR reductions and splats are lowered natively below (the `.reduce`/`.splat` isel arms),
    // so keep those out of the expansion and only rewrite reduce ops with no matching instruction
    // (`mul`, `bit_and`, `bit_or`) or an unsupported element type.
    _ = try ir.expand.expandVectorLanesExcept(allocator, &work, hasNativeVectorLaneOp);

    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls before any
    // numbering is built, so the call clobbers and the f128 argument placement are visible to the
    // register allocator. f128 DATA MOVEMENT (constant, move, spill, memory load and store, call
    // placement) stays native 128-bit Q traffic and is emitted below, untouched by this pass.
    _ = try ir.softfp.lower(allocator, &work);

    try ir.critical_edge.splitCriticalEdges(allocator, &work);

    // Neutralize every block unreachable from the entry BEFORE any numbering is built. A pass that
    // raised a loop nest into one op could orphan its blocks (the IR has no block-delete), leaving
    // instructions that USE values defined in reachable blocks, and the shared `buildIntervals` walks
    // ALL blocks, so such a value would get a live range built entirely from the dead region and trip
    // the allocator's SSA def-in-range assert. Emptying every unreachable block's params, instructions,
    // and terminator removes those spurious uses. This backend emits EVERY block, so it does NOT consume
    // the returned reachable set: `emitFromAllocation` detects a neutralized block by its emptied shape
    // (no instructions AND a null terminator) and emits nothing for it. A NO-OP for a function whose
    // blocks are all reachable (nothing is emptied), so output stays byte-identical for every existing
    // caller.
    const reachable = try ir.reachable.neutralizeUnreachable(allocator, &work);
    allocator.free(reachable);

    // Address-mode folding is a PRE-ALLOCATION IR REWRITE so it is SOUND under the fold-agnostic
    // shared Wimmer allocator (which sees only the actual IR operands and keeps a frozen `wimmer.zig`).
    // `analyze` recognizes each foldable `p = arith_imm.add(base, imm); load/store(p)` and which adds
    // die once folded. `applyFoldRewrite` then repoints each folded mem op's `ptr` to `base` and drops
    // the dead adds IN THE CLONE. After that the allocator sees `base` used at the load/store and keeps
    // its live range correct, so emitting `[base, #off]` reads the right register. The SAME analysis is
    // threaded to `emitFromAllocation`: `folds` is keyed by the surviving mem inst, so `baseOf` returns
    // the (now raw) ptr = base and `offOf` the displacement, staying consistent with the rewritten IR.
    var fold = try addrfold.analyze(allocator, &work, {}, aarch64FoldOffset);
    defer fold.deinit(allocator);
    try applyFoldRewrite(&work, &fold);
    if (caps.sign_extend_loads) try lowerSignedWordLoads(allocator, &work, &fold);

    var use_scope = try UseScope.enter(allocator, &work);
    defer use_scope.exit(allocator);

    var desc = try aarch64RegDescription(allocator, &work);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);

    var alloc = try translateAllocation(allocator, &work, &walloc);
    defer alloc.deinit(allocator);

    // The MODEL caps (loop-header alignment, macro-op fusion, native f16) are allocation-agnostic
    // emission seams and ARE threaded: the differential corpus proved the fusions execution-equivalent
    // under the Wimmer allocation, and alignment/f16 only change placement/encoding of an already-
    // correct allocation.
    const emitted = try emitBestFromAllocation(allocator, &work, caps, &alloc, &fold);
    var compiled = try copyCompiled(backing, emitted);
    errdefer compiled.deinit(backing);

    // Every `Reloc.symbol` is a BORROWED slice into the emitting function's symbol storage. The
    // contract is that those names outlive `Compiled` (the caller's function does). Emission borrowed
    // them from the CLONE, whose storage `work.deinit` frees on return, so re-point each name to the
    // original `func`'s identical, longer-lived symbol string (the clone re-interned symbols 1:1, so
    // the same name exists there). This keeps the borrowed-name contract intact without making the
    // whole `Compiled` own its names.
    for (compiled.relocs) |*r| r.symbol = rebindSymbolName(func, r.symbol);
    return compiled;
}

fn copyCompiled(allocator: std.mem.Allocator, from: Compiled) Error!Compiled {
    const code = try allocator.dupe(u32, from.code);
    errdefer allocator.free(code);
    const relocs = try allocator.dupe(Reloc, from.relocs);
    errdefer allocator.free(relocs);
    const lines = try allocator.dupe(LineEntry, from.lines);
    return .{ .code = code, .relocs = relocs, .lines = lines };
}

/// The longer-lived symbol string equal to `name`. Most relocations name a callee the function
/// itself interned (a `call`'s `symbol` indexes `func.symbols`), so the match is `func`'s own copy.
/// A soft-fp libcall symbol (`__addtf3`, ...) is added to the CLONE by `softfp.lower`, not the
/// caller's function, so it has no match there; it is one of the pass's static string literals,
/// which outlive every `Compiled`, so the code re-points it to that literal. Any other miss is a
/// codegen bug, not a runtime condition.
fn rebindSymbolName(func: *const Function, name: []const u8) []const u8 {
    var i: u32 = 0;
    while (i < func.symbolCount()) : (i += 1) {
        const s = func.symbolName(i);
        if (std.mem.eql(u8, s, name)) return s;
    }
    return ir.softfp.staticName(name) orelse unreachable;
}

/// Emit one split-boundary action's machine code: a `store` writes `reg` to its slot, a `reload`
/// brings a slot back into `reg`, a `move` copies `move_from` into `reg` (register re-home), and a
/// `slot_to_slot` re-homes a spilled value from `move_from_slot` to `slot` without ever giving it a
/// value register (Wimmer bridge gap #7). The store/reload width follows the value type (a SIMD
/// vector round-trips all 128 bits, a scalar FP the low 64, a GPR the low 64), exactly as
/// `loadOp`/`storeResult` do, so a stored value always reloads whole. Shared by the per-instruction
/// and terminator drains in `emitFromAllocation`. The native `allocate` only ever produces
/// `store`/`reload`, so those two arms are byte-identical to before this extraction. `move` and
/// `slot_to_slot` are reachable only through the shared Wimmer translation.
fn emitSplitAction(allocator: std.mem.Allocator, code: *std.ArrayList(u32), func: *const Function, spill_base: usize, act: SplitAction) Error!void {
    switch (act.kind) {
        .store => {
            const off: u15 = @intCast(spill_base + act.slot * 16);
            if (isVector(func, act.value) or isQuad(func, act.value)) {
                try code.append(allocator, encode.strQ(act.reg, sp, off));
            } else if (regClass(func, act.value) == .fpr) {
                try code.append(allocator, encode.strFp(act.reg, sp, off, true));
            } else {
                try code.append(allocator, encode.strOff(act.reg, sp, off));
            }
        },
        .reload => {
            const off: u15 = @intCast(spill_base + act.slot * 16);
            if (isVector(func, act.value) or isQuad(func, act.value)) {
                try code.append(allocator, encode.ldrQ(act.reg, sp, off));
            } else if (regClass(func, act.value) == .fpr) {
                try code.append(allocator, encode.ldrFp(act.reg, sp, off, true));
            } else {
                try code.append(allocator, encode.ldrOff(act.reg, sp, off));
            }
        },
        .move => {
            // A register-to-register re-home (Wimmer path only): copy `move_from` into `reg`. Same
            // value, so the copy width follows the value type. An identity move emits nothing.
            if (act.move_from == act.reg) return;
            if (isVector(func, act.value) or isQuad(func, act.value)) {
                try code.append(allocator, encode.movVec(act.reg, act.move_from));
            } else if (regClass(func, act.value) == .fpr) {
                try code.append(allocator, encode.fmovReg(act.reg, act.move_from));
            } else {
                try code.append(allocator, encode.mov(act.reg, act.move_from));
            }
        },
        .slot_to_slot => {
            // A spill-to-spill re-home: reload `move_from_slot` into the class scratch (the SAME
            // reserved register `aarch64RegDescription` keeps out of every pool: `scratch_move`/x17
            // for gpr, `fp_move`/v27 for fpr, so it never collides with a live value), then store the
            // scratch straight back out to `slot`. The shared allocator now expands slot->slot moves
            // through the class scratch itself (`orderMoves`), so the Wimmer path no longer produces
            // this kind. The arm stays for defensive completeness (the native `allocate` never emits
            // it either). The scratch is reserved, so this touch can never conflict with a live value.
            const off_src: u15 = @intCast(spill_base + act.move_from_slot * 16);
            const off_dst: u15 = @intCast(spill_base + act.slot * 16);
            if (isVector(func, act.value) or isQuad(func, act.value)) {
                try code.append(allocator, encode.ldrQ(fp_move, sp, off_src));
                try code.append(allocator, encode.strQ(fp_move, sp, off_dst));
            } else if (regClass(func, act.value) == .fpr) {
                try code.append(allocator, encode.ldrFp(fp_move, sp, off_src, true));
                try code.append(allocator, encode.strFp(fp_move, sp, off_dst, true));
            } else {
                try code.append(allocator, encode.ldrOff(scratch_move, sp, off_src));
                try code.append(allocator, encode.strOff(scratch_move, sp, off_dst));
            }
        },
    }
}

/// Store a struct-BY-VALUE `.registers` return's register set into the
/// dest slot whose frame ADDRESS is already in `base`. Each `pieces[0..count]` entry is one return
/// eightbyte. An integer piece stores the next GPR (x0, x1) as a full 8-byte `str`. A float piece
/// stores the next FPR (v0..v3) at its own width (`strFp` double for 8 bytes, single for 4). The
/// two banks count independently, matching the ret-placement order. A pure-integer return keeps
/// the same behavior byte-for-byte (each `str x{gp}, [base + i*8]`).
fn emitStructRetStore(allocator: std.mem.Allocator, code: *std.ArrayList(u32), pieces: [4]ir.function.RetPiece, count: u8, base: Reg) Error!void {
    const gpr_ret = [_]Reg{ .x0, .x1 };
    const fpr_ret = [4]Reg{ @fromBackingInt(@intCast(0)), @fromBackingInt(@intCast(1)), @fromBackingInt(@intCast(2)), @fromBackingInt(@intCast(3)) };
    var gp_i: usize = 0;
    var fp_i: usize = 0;
    for (0..count) |i| {
        const p = pieces[i];
        if (p.fp) {
            try code.append(allocator, encode.strFp(fpr_ret[fp_i], base, @intCast(p.offset), p.bytes == 8));
            fp_i += 1;
        } else {
            try code.append(allocator, encode.strOff(gpr_ret[gp_i], base, @intCast(p.offset)));
            gp_i += 1;
        }
    }
}

/// Emit A64 machine code from a finished `Allocation` (the second half of `compileFunction`, split
/// out so the shared Wimmer allocator can drive the SAME battle-tested emission through
/// `compileFunctionWimmer`). This is a PURE extraction of everything after `allocate`: prologue and
/// frame, the per-block/instruction loop reading each value's location through `Ctx.locationAt`, the
/// split-boundary action drain, block-edge moves, and the epilogue. `caps` carries the model seams
/// (`fetch_align`, `fp16`). An inert `.{}` reproduces `selectFunction`'s output exactly. `nblocks`
/// and `leaf` are recomputed from `func` (identical to the values `compileFunction` passed to
/// `allocate`), so the extraction is byte-identical for every existing caller.
const EmitError = Error || error{ CompactTableOverflow, ConditionalBranchOverflow };

/// Prefer packed dense-switch tables, then repeat emission with full-width rows if final block
/// placement needs an offset larger than one byte. Allocation is unchanged by either attempt.
fn emitBestFromAllocation(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, alloc: *Allocation, fold: *const addrfold.Analysis) Error!Compiled {
    var attempt = caps;
    var compact = true;
    while (true) {
        return emitFromAllocation(allocator, func, attempt, alloc, fold, compact) catch |err| switch (err) {
            error.CompactTableOverflow => {
                if (!compact) return error.Unsupported;
                compact = false;
                continue;
            },
            error.ConditionalBranchOverflow => {
                if (!attempt.direct_fallthrough) return error.Unsupported;
                attempt.direct_fallthrough = false;
                continue;
            },
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported => return error.Unsupported,
        };
    }
}

fn emitFromAllocation(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, alloc: *Allocation, fold: *const addrfold.Analysis, compact_switch_tables: bool) EmitError!Compiled {
    var use_scope = try UseScope.enter(allocator, func);
    defer use_scope.exit(allocator);
    // Emission can retry table widths or branch layout with the same allocation.
    for (alloc.edge_moves) |*set| set.consumed = false;
    const fetch_align = caps.fetch_align;
    // Native half arithmetic (FEAT_FP16) vs the base-ISA emulation, gated on the model feature.
    // `fp16 == false` (every non-model caller) keeps the emulation, byte-identical to before this
    // capability existed. Only `selectFunctionForModel` under a FEAT_FP16 model sets it true.
    const fp16 = caps.fp16;
    const nblocks = func.blockCount();
    const leaf = isLeaf(func);

    // Split-boundary actions must drain in ascending `at` with each same-position cluster in a
    // hazard-free order. The edge-move-driven (shared Wimmer) allocation ALREADY delivers exactly
    // that: `wimmer.allocate` orders every same-position cluster as a parallel move and the bridge
    // appends the clusters in ascending `at`, so re-sorting here (an unstable sort) would only risk
    // scrambling that resolution. Leave it untouched. The native `allocate` appends in monotonic `at`
    // order too but does NOT parallel-move-order a cluster, so it keeps the defensive sort whose
    // comparator breaks `at` ties on kind (a `.reload` before a `.store`: a value reloaded slot->reg
    // and immediately re-spilled reg->slot at one use position must reload first, or the store saves a
    // stale register).
    if (!alloc.edge_move_driven) {
        std.mem.sort(SplitAction, alloc.actions.items, {}, struct {
            fn order(k: @TypeOf(@as(SplitAction, undefined).kind)) u8 {
                return switch (k) {
                    .reload => 0,
                    .move => 1,
                    .store => 2,
                    // Touches only the class scratch (never a value register or a slot any other action
                    // targets, since every spilled interval owns a distinct slot index), so its position
                    // relative to reload/move/store at the same `at` is a don't-care for correctness.
                    .slot_to_slot => 3,
                };
            }
            fn f(_: void, a: SplitAction, b: SplitAction) bool {
                if (a.at != b.at) return a.at < b.at;
                return order(a.kind) < order(b.kind);
            }
        }.f);
    }

    // Frame, from sp upward: [outgoing stack args][saved lr][callee-saved x-regs]
    // [callee-saved v-regs][alloca slots][spill slots]. The outgoing-arg area sits at
    // the bottom, exactly where a callee reads its incoming stack arguments. lr is
    // saved like a callee-saved register (x29 is never used).
    var alloca_off: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    defer alloca_off.deinit(allocator);
    const alloca_bytes = try computeAllocaSlots(allocator, func, &alloca_off);
    const outgoing_bytes = alignUp(if (caps.abi == .apple) maxAppleCallBytes(func) else 8 * (maxCallArgs(func) -| 8), 16);
    const lr_bytes: usize = if (leaf) 0 else 8;
    const gpr_saved_base = outgoing_bytes + lr_bytes;
    const fpr_saved_base = gpr_saved_base + 8 * alloc.saved_gpr.items.len;
    const alloca_base = fpr_saved_base + 8 * alloc.saved_fpr.items.len;
    // Spill slots are a uniform 16 bytes so a 128-bit SIMD vector spills/reloads
    // whole (a scalar wastes the upper 8 bytes). The base is 16-aligned for `ldr q`.
    const spill_base = alignUp(alloca_base + alloca_bytes, 16);
    const spill_bytes = alloc.spill_count * 16;
    // AAPCS64 variadic register save area (ONLY for a variadic definition): a 64-byte GP block
    // (x0..x7) then a 128-byte VR block (q0..q7), reserved ABOVE the spill slots at a 16-byte
    // aligned offset (the `str q` block is naturally 16-aligned). `va_start` makes `__gr_top`/
    // `__vr_top` point at the END of each block. A non-variadic function reserves nothing here,
    // so `va_end` collapses to `spill_base + spill_bytes` and its frame is byte-identical.
    const va_reg_base = if (func.is_variadic) alignUp(spill_base + spill_bytes, 16) else 0;
    const gr_save_off = va_reg_base; // x0..x7 -> [sp + gr_save_off ..], end (top) at +64
    const vr_save_off = va_reg_base + 64; // q0..q7 -> [sp + vr_save_off ..], end (top) at +128
    const va_end = if (func.is_variadic) va_reg_base + 192 else spill_base + spill_bytes;
    if (va_end > max_frame_offset) return error.Unsupported;
    const frame: usize = if (!leaf)
        alignUp(@max(va_end, lr_bytes), 16)
    else if (va_end > 0)
        alignUp(va_end, 16)
    else
        0;
    const lr_off = outgoing_bytes;

    var code: std.ArrayList(u32) = .empty;
    errdefer code.deinit(allocator);
    var relocs: std.ArrayList(Reloc) = .empty;
    errdefer relocs.deinit(allocator);
    var lines: std.ArrayList(LineEntry) = .empty;
    errdefer lines.deinit(allocator);
    var last_line: u32 = 0; // suppress duplicate rows for consecutive same-line instructions
    var fixups: std.ArrayList(Fixup) = .empty;
    defer fixups.deinit(allocator);
    var block_start = try allocator.alloc(usize, nblocks);
    defer allocator.free(block_start);
    const skip_dispatch = try allocator.alloc(bool, nblocks);
    defer allocator.free(skip_dispatch);
    @memset(skip_dispatch, false);
    const dense_switches = try findDenseSwitches(allocator, func, skip_dispatch);
    defer {
        for (dense_switches) |plan| if (plan) |p| {
            allocator.free(p.targets);
            allocator.free(p.dispatch);
        };
        allocator.free(dense_switches);
    }

    // A skipped dispatch block must not carry a register-allocation transition. The table jumps
    // directly to the case body, so omitting such a transition would make that body read the old
    // location. Keep the ordinary branch tree whenever Wimmer placed one on any bypassed block.
    for (0..nblocks) |bi| {
        if (dense_switches[bi]) |plan| {
            var safe = true;
            for (plan.dispatch[1..]) |dispatch_block| {
                var pos_start: u32 = 0;
                for (0..@backingInt(dispatch_block)) |prior| pos_start += @as(u32, @intCast(func.blockInsts(@fromBackingInt(@intCast(prior))).len)) + 2;
                const pos_end = pos_start + @as(u32, @intCast(func.blockInsts(dispatch_block).len)) + 1;
                for (alloc.actions.items) |action| if (action.at >= pos_start and action.at <= pos_end) {
                    safe = false;
                    break;
                };
                if (!safe) break;
            }
            if (!safe) {
                for (plan.dispatch[1..]) |child| skip_dispatch[@backingInt(child)] = false;
                allocator.free(plan.targets);
                allocator.free(plan.dispatch);
                dense_switches[bi] = null;
            }
        }
    }

    // Loop-header alignment (a placement hint only, see the doc comment above): computed once,
    // up front, so the per-block loop below just checks a bit per block.
    var is_loop_header = try allocator.alloc(bool, nblocks);
    defer allocator.free(is_loop_header);
    @memset(is_loop_header, false);
    var aligned_loop_header = try allocator.alloc(bool, nblocks);
    defer allocator.free(aligned_loop_header);
    @memset(aligned_loop_header, false);
    var li = try loops.analyze(allocator, func);
    defer li.deinit(allocator);
    for (li.loops) |l| is_loop_header[l.header] = true;
    const hoisted_dense_switch = findHoistedDenseSwitch(
        func,
        dense_switches,
        skip_dispatch,
        &li,
        alloc,
        compact_switch_tables,
        caps.machine_model,
    );
    var hoisted_dense_switch_adr: ?usize = null;
    var hoisted_dense_switch_table: ?usize = null;

    if (frame > 0) try emitFrameImm(allocator, &code, true, sp, sp, frame);
    // Only a non-leaf saves lr: a leaf makes no call, so lr stays untouched over its body. The
    // callee-saved register saves, in contrast, run for ANY function that used one. Both loops are
    // empty for a leaf that reached for no callee-saved register, so an ordinary leaf prologue is
    // byte-identical.
    if (!leaf) try code.append(allocator, encode.strOff(.x30, sp, @intCast(lr_off)));
    for (alloc.saved_gpr.items, 0..) |r, i| try code.append(allocator, encode.strOff(r, sp, @intCast(gpr_saved_base + 8 * i)));
    for (alloc.saved_fpr.items, 0..) |r, i| try code.append(allocator, encode.strFp(r, sp, @intCast(fpr_saved_base + 8 * i), true));
    // AAPCS64 variadic register save: spill EVERY incoming argument register into its save area
    // BEFORE the argument-homing moves below (which may overwrite x0..x7), and before the body
    // (a leaf may reuse x1..x7 as scratch). Both blocks are filled unconditionally (AAPCS64 has
    // no AL-style vector-count gate). Only a variadic definition reaches here, so a normal
    // prologue is byte-identical.
    if (func.is_variadic) {
        var gi: u5 = 0;
        while (gi < 8) : (gi += 1) {
            try code.append(allocator, encode.strOff(@fromBackingInt(@intCast(gi)), sp, @intCast(gr_save_off + @as(usize, gi) * 8)));
        }
        var vi: u5 = 0;
        while (vi < 8) : (vi += 1) {
            try code.append(allocator, encode.strQ(@fromBackingInt(@intCast(vi)), sp, @intCast(vr_save_off + @as(usize, vi) * 16)));
        }
    }
    // Move register arguments into their parameter registers (a leaf keeps them
    // pinned, so no move), and load stack parameters (the 9th onward) from the
    // caller's outgoing-argument area.
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const plocs = try allocator.alloc(ArgLoc, eparams.len);
    defer allocator.free(plocs);
    computeArgLocs(func, eparams, plocs, func.sret);
    // Under the Apple ABI, precompute each stack-passed parameter's packed byte offset in the
    // incoming argument area (a per-file, alignment-respecting running sum of natural sizes). AAPCS64
    // uses fixed 8-byte slots instead, computed inline at the read sites, so this map stays empty and
    // unused there (byte-identical). The gpr-overflow and fpr-overflow args keep separate running
    // offsets, matching the per-file `idx` the read sites already use.
    var apple_stack_off: std.AutoHashMapUnmanaged(Value, u15) = .empty;
    defer apple_stack_off.deinit(allocator);
    if (caps.abi == .apple) {
        var run: u15 = 0;
        for (eparams, plocs) |p, l| {
            if (l.sret_ptr or l.idx < 8) continue;
            const fp = appleStackFootprint(func, p);
            run = std.mem.alignForward(u15, run, fp.alignment);
            try apple_stack_off.put(allocator, p, run);
            run += fp.size;
        }
    }
    for (eparams, plocs) |p, l| {
        // The hidden result pointer arrives in `x8` (the AAPCS64 indirect-result
        // register), NOT an x0-x7 argument register. Home it into wherever the allocator placed
        // this value, unconditionally (unlike an ordinary leaf param, its value does NOT already
        // sit in its allocated register). The pointer is always a gpr, so only gpr forms are
        // needed. It can be split, whole-life spilled, or whole-life in a register.
        if (l.sret_ptr) {
            if (alloc.segments.get(p)) |segs| {
                switch (segs[0].loc) {
                    .reg => |first_reg| if (first_reg != .x8) try code.append(allocator, encode.mov(first_reg, .x8)),
                    .slot => |slot| try code.append(allocator, encode.strOff(.x8, sp, @intCast(spill_base + slot * 16))),
                }
            } else if (alloc.reg.get(p) == null) {
                try code.append(allocator, encode.strOff(.x8, sp, @intCast(spill_base + alloc.spill.get(p).? * 16)));
            } else {
                const pr = alloc.reg.get(p).?;
                if (pr != .x8) try code.append(allocator, encode.mov(pr, .x8));
            }
            continue;
        }
        // A SPLIT entry param (Wimmer bridge gap #4): under pressure the shared allocator can
        // re-home a param's interval one or more times, leaving its first home in `segments`
        // instead of `alloc.reg`/`alloc.spill` (see `translateAllocation`, which builds the
        // per-transition drain actions for every segment boundary from `segments[0]` onward,
        // exactly like any other split value). Nothing establishes `segments[0]` itself though:
        // unlike a computed value (whose defining instruction writes straight into its first
        // segment), a param's "definition" is the ABI calling convention, so establish it here
        // from the incoming argument into its first home: a register (mov/fmov) or a stack slot
        // (str). This runs regardless of `leaf`: a genuinely split param is not the "hint always
        // honored" shape the whole-life LEAF check below assumes, so it needs the same move a
        // non-leaf whole-life re-home gets. Now that the shared Wimmer allocator is the production
        // allocator, this branch IS reachable from the default `compileFunction` path (a param whose
        // interval is evicted under pressure), not just the differential path.
        if (alloc.segments.get(p)) |segs| {
            // `regClass` maps BOTH scalar float and 128-bit vectors to `.fpr`, so every fpr sub-branch
            // must pick its op width by `isVector`: a vector needs the 128-bit form (`movVec`/`ldrQ`/
            // `strQ`) or lanes 2-3 are dropped, a scalar float the 64-bit form (`fmovReg`/`ldrFp`/
            // `strFp`). This mirrors the whole-life-spilled-param branch below and `emitSplitAction`'s
            // `.move` arm exactly. An f128 uses the SAME 128-bit Q form (it fills a whole Q register).
            // The gpr paths are width-agnostic (`mov`/`ldrOff`/`strOff`).
            const vec = isVector(func, p) or isQuad(func, p);
            switch (segs[0].loc) {
                .reg => |first_reg| {
                    if (l.idx < 8) {
                        const incoming: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(l.idx))));
                        if (first_reg != incoming) {
                            try code.append(allocator, if (l.class == .fpr)
                                (if (vec) encode.movVec(first_reg, incoming) else encode.fmovReg(first_reg, incoming))
                            else
                                encode.mov(first_reg, incoming));
                        }
                    } else if (l.class == .fpr) {
                        try code.append(allocator, if (vec) encode.ldrQ(first_reg, sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l))) else encode.ldrFp(first_reg, sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l)), false));
                    } else {
                        try emitGprStackLoad(allocator, &code, first_reg, frame + incomingStackByteOff(caps, &apple_stack_off, p, l), caps, func, p);
                    }
                },
                .slot => |slot| {
                    const slot_off: u15 = @intCast(spill_base + slot * 16);
                    if (l.idx < 8) {
                        const incoming: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(l.idx))));
                        if (l.class == .fpr) {
                            try code.append(allocator, if (vec) encode.strQ(incoming, sp, slot_off) else encode.strFp(incoming, sp, slot_off, true));
                        } else {
                            try code.append(allocator, encode.strOff(incoming, sp, slot_off));
                        }
                    } else if (l.class == .fpr) {
                        if (vec) {
                            try code.append(allocator, encode.ldrQ(fp_spill_op[0], sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l))));
                            try code.append(allocator, encode.strQ(fp_spill_op[0], sp, slot_off));
                        } else {
                            try code.append(allocator, encode.ldrFp(fp_spill_op[0], sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l)), false));
                            try code.append(allocator, encode.strFp(fp_spill_op[0], sp, slot_off, true));
                        }
                    } else {
                        try emitGprStackLoad(allocator, &code, spill_op[0], frame + incomingStackByteOff(caps, &apple_stack_off, p, l), caps, func, p);
                        try code.append(allocator, encode.strOff(spill_op[0], sp, slot_off));
                    }
                },
            }
            continue;
        }
        // A spilled parameter (for example a vector input that crosses a call, where the
        // callee-saved FP registers only preserve the low 64 bits, so a lane vector must live
        // on the stack): store its incoming argument (register or caller stack slot) into its spill slot.
        if (alloc.reg.get(p) == null) {
            const slot_off: u15 = @intCast(spill_base + alloc.spill.get(p).? * 16);
            if (l.idx < 8) {
                const incoming: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(l.idx))));
                if (l.class == .fpr) {
                    try code.append(allocator, if (isVector(func, p) or isQuad(func, p)) encode.strQ(incoming, sp, slot_off) else encode.strFp(incoming, sp, slot_off, true));
                } else {
                    try code.append(allocator, encode.strOff(incoming, sp, slot_off));
                }
            } else {
                // An incoming stack parameter that is also spilled: load from the caller's
                // outgoing area into a scratch, then store to our spill slot.
                if (l.class == .fpr) {
                    try code.append(allocator, encode.ldrFp(fp_spill_op[0], sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l)), false));
                    try code.append(allocator, encode.strFp(fp_spill_op[0], sp, slot_off, true));
                } else {
                    try emitGprStackLoad(allocator, &code, spill_op[0], frame + incomingStackByteOff(caps, &apple_stack_off, p, l), caps, func, p);
                    try code.append(allocator, encode.strOff(spill_op[0], sp, slot_off));
                }
            }
            continue;
        }
        const pr = alloc.reg.get(p).?;
        if (l.idx < 8) {
            // Home the incoming argument register into the parameter's assigned register. A non-leaf
            // always emits the move (unchanged). A leaf normally keeps a register parameter in its
            // own ABI register, so `pr` equals `incoming` and no move is needed. But a high-pressure
            // leaf can now relocate a parameter into a callee-saved register (`pr != incoming`), and
            // that move MUST be emitted, or the parameter never reaches its register.
            const incoming: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(l.idx))));
            if (!leaf or pr != incoming) {
                try code.append(allocator, if (l.class == .fpr) encode.fmovReg(pr, incoming) else encode.mov(pr, incoming));
            }
        } else if (l.class == .fpr) {
            // A floating-point stack parameter (the 9th+ FP arg): the caller placed it in
            // its outgoing-argument area, now just below our frame. Load it into the
            // parameter's FP register. (A graphics shader with many scalarized varyings +
            // synthesized derivative gradient inputs can exceed the 8 FP arg registers.)
            try code.append(allocator, encode.ldrFp(pr, sp, try frameOffset(frame + incomingStackByteOff(caps, &apple_stack_off, p, l)), false));
        } else {
            try emitGprStackLoad(allocator, &code, pr, frame + incomingStackByteOff(caps, &apple_stack_off, p, l), caps, func, p);
        }
    }

    var coalescable_edge_moves: std.ArrayList(usize) = .empty;
    defer coalescable_edge_moves.deinit(allocator);
    var dead_source_edge_moves: std.ArrayList(usize) = .empty;
    defer dead_source_edge_moves.deinit(allocator);
    var ctx = Ctx{
        .func = func,
        .alloc = alloc,
        .spill_base = spill_base,
        .alloca_base = alloca_base,
        .alloca_off = &alloca_off,
        .frame = frame,
        .gr_save_off = gr_save_off,
        .vr_save_off = vr_save_off,
        .abi = caps.abi,
        .fp16 = fp16,
        .fuse_cmp_branch = caps.fuse_cmp_branch,
        .wide_zero_branch = caps.wide_zero_branch,
        .fuse_arith_branch = caps.fuse_arith_branch,
        .coalescable_edge_moves = &coalescable_edge_moves,
        .dead_source_edge_moves = &dead_source_edge_moves,
        .pos = 0,
    };

    // `pos` mirrors `linearize`'s position counter EXACTLY so `ctx.pos` (set per instruction below)
    // matches the position each value's location was computed for. Per block: the block-parameter row
    // occupies one position, then each instruction one position, and the terminator shares the
    // block-end position (`block_end[bi]`), after which one final increment lands on the next block.
    var pos: u32 = 0;
    var action_cursor: usize = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        ctx.block = block; // the predecessor for any edge this block terminates in (edge-move keying)
        if (skip_dispatch[bi]) {
            block_start[bi] = code.items.len;
            const skipped_end = pos + 1 + @as(u32, @intCast(func.blockInsts(block).len));
            while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= skipped_end) {
                action_cursor += 1;
            }
            pos = skipped_end + 1;
            continue;
        }
        // A neutralized (unreachable) block: `neutralizeUnreachable` emptied its params, instructions,
        // and terminator so downstream passes see only the reachable CFG. It carries no code and no
        // reachable branch targets it (valid SSA), so emit NOTHING. The shared Wimmer allocator still
        // NUMBERS it (param row + 0 insts + terminator slot = 2 positions), so advance `pos` over that
        // span and discard any split actions the allocator recorded inside a block that is never entered
        // (those moves have no runtime effect). When every block is reachable this branch is never taken,
        // so output is byte-identical for every normal function. The detector (no instructions AND a
        // null terminator) is unambiguous: a block ending in a structured `if` has instructions, and a
        // forwarding block has a non-null jump terminator, so only a neutralized block matches both.
        if (func.blockInsts(block).len == 0 and func.terminator(block) == null) {
            block_start[bi] = code.items.len;
            const dead_end = pos + 1; // last position this empty block owns (param row, terminator slot)
            while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= dead_end) {
                action_cursor += 1;
            }
            pos += 2;
            continue;
        }
        if (fetch_align > 4 and is_loop_header[bi]) {
            var pad = alignPadWords(code.items.len, fetch_align);
            while (pad > 0) : (pad -= 1) try code.append(allocator, encode.nop());
            aligned_loop_header[bi] = true;
        }
        block_start[bi] = code.items.len;
        var terminated = false;

        pos += 1; // the block-parameter row. `pos` is now the first instruction's position
        const insts = func.blockInsts(block);
        for (insts, 0..) |inst, inst_idx| {
            // Set the current position from the block base plus the instruction index (robust to the
            // `continue`s below, which a trailing increment would skip). This equals what `linearize`
            // numbered this instruction, so the assert below pins the two numberings together.
            ctx.pos = pos + @as(u32, @intCast(inst_idx));
            // Record a source-line row when this instruction begins a new line (its
            // `debug.line` attribute differs from the previous instruction's).
            if (lineOf(func, inst)) |line| {
                if (line != last_line) {
                    try lines.append(allocator, .{ .offset = @intCast(code.items.len * 4), .line = line });
                    last_line = line;
                }
            }
            // The pos coupling is otherwise unobservable while `segments` is empty, so assert it now:
            // an instruction with a result must be emitted at exactly that result's def position.
            if (func.instResult(inst)) |r| std.debug.assert(ctx.pos == alloc.def_pos[@backingInt(r)]);
            // Drain split-boundary actions landing at this position BEFORE emitting the instruction.
            // A tail-split store writes the victim's register to its slot before the taker `iv` (the
            // instruction defined at `p`) computes its result into that same register. The victim's
            // value is still in the register here (its last prefix use is before `p`, and nothing
            // reused the register before `p`), so the store captures the correct bits.
            while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= ctx.pos) {
                const act = alloc.actions.items[action_cursor];
                std.debug.assert(act.at == ctx.pos); // actions land on instruction positions only
                try emitSplitAction(allocator, &code, func, spill_base, act);
                action_cursor += 1;
            }
            switch (func.opcode(inst)) {
                .iconst => |c| {
                    const result = func.instResult(inst).?;
                    // A small constant used only as a compare's right operand, or as an add/sub's
                    // folded immediate operand, is emitted inline at that instruction, so skip
                    // materializing it into a register here.
                    if (foldsAsCmpImm(func, insts, inst_idx)) continue;
                    if (foldsAsAddSubImm(func, insts, inst_idx)) continue;
                    if (foldsAsLogicalImm(func, insts, inst_idx)) continue;
                    if (foldsAsShiftImm(func, insts, inst_idx)) continue;
                    if (foldsAsVectorShiftImmScalar(func, result)) continue;
                    if (cnegZeroForLaterSelect(func, insts, result, caps.machine_model)) continue;
                    if (parityConstantForLaterSelect(func, insts, result, caps.machine_model)) continue;
                    const rd = ctx.resultReg(result);
                    if (regClass(func, result) == .fpr) {
                        // A float-typed integer constant (the frontend zero-inits float
                        // locals this way). The result lives in an fp register, so the
                        // bits must go there via a GPR scratch, never a plain integer
                        // move into the fp register's number.
                        const d = isDouble(func, result);
                        if (d) {
                            try loadConst64(allocator, &code, scratch_imm, @bitCast(c));
                        } else {
                            const bits: u32 = @truncate(@as(u64, @bitCast(c)));
                            try loadConst(allocator, &code, scratch_imm, @intCast(bits));
                        }
                        try code.append(allocator, encode.fmovFromGpr(rd, scratch_imm, d));
                    } else if (isWide(func, result)) {
                        try loadConst64(allocator, &code, rd, @bitCast(c)); // full 64 bits (i64/ptr)
                    } else {
                        try loadConst(allocator, &code, rd, c);
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .fconst => |val| {
                    const result = func.instResult(inst).?;
                    const rd = ctx.resultReg(result);
                    const d = isDouble(func, result);
                    if (fp16 and isHalf(func, result)) {
                        // Native (fp16): materialize the raw 16-bit IEEE-half pattern of the
                        // half-rounded value in a GPR, then `fmov h, w` into the H register. The
                        // half lives natively (no f32 widening), so no `fcvt` is needed.
                        const h: f16 = @floatCast(val);
                        const bits: u16 = @bitCast(h);
                        try loadConst(allocator, &code, scratch_imm, @intCast(bits));
                        try code.append(allocator, encode.fmovHfromGpr(rd, scratch_imm));
                    } else {
                        if (d) {
                            try loadConst64(allocator, &code, scratch_imm, @bitCast(val));
                        } else {
                            // In the emulation path an f16 constant is materialized as its f32 widening (round
                            // the value to half first, `@as(f32, @as(f16, val))`), keeping the
                            // invariant that an f16 in a register is its exact-half f32 form. f32
                            // keeps full value.
                            const rounded: f32 = if (isHalf(func, result)) @as(f16, @floatCast(val)) else @floatCast(val);
                            const bits: u32 = @bitCast(rounded);
                            try loadConst(allocator, &code, scratch_imm, @intCast(bits));
                        }
                        try code.append(allocator, encode.fmovFromGpr(rd, scratch_imm, d));
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .fconst128 => |val| {
                    // A binary128 constant is 16 bytes, too wide for one gpr and with no aarch64
                    // 128-bit immediate. Build the Q register from its two 64-bit halves: load the
                    // low half in a gpr scratch and `fmov d, x` it into rd (this sets rd.D[0] and
                    // ZEROES rd.D[1]), then load the high half in a second gpr scratch and `ins
                    // rd.D[1], x` it into the high lane. Result: rd = [lo, hi], the low 64 bits
                    // first. No parallel move is in flight during a constant, so `scratch_move`
                    // (x17) is free as the second gpr scratch alongside `scratch_imm` (x16).
                    const result = func.instResult(inst).?;
                    const rd = ctx.resultReg(result);
                    const lo: u64 = @truncate(val);
                    const hi: u64 = @truncate(val >> 64);
                    try loadConst64(allocator, &code, scratch_imm, lo);
                    try code.append(allocator, encode.fmovFromGpr(rd, scratch_imm, true)); // rd.D[0]=lo, rd.D[1]=0
                    try loadConst64(allocator, &code, scratch_move, hi);
                    try code.append(allocator, encode.insD1FromGpr(rd, scratch_move)); // rd.D[1]=hi
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .arith => |a| {
                    // f128 arithmetic has no aarch64 instruction; the softfp pass rewrites it to a
                    // libcall (`__addtf3`, ...) before isel, so a real f128 arith never reaches this
                    // scalar path. Reject one defensively rather than emit a wrong-width scalar op if
                    // the pass was skipped.
                    if (isQuad(func, func.instResult(inst).?)) return error.Unsupported;
                    // Fused multiply-add/sub: when this is a float `mul` that is the
                    // single-use, immediately-preceding operand of the next add/sub, skip
                    // its materialization entirely. `emitFusedArith` re-checks the SAME
                    // predicate and emits the fused fmadd/fmsub/fnmsub on these operands,
                    // so the multiply is emitted exactly once (mirrors the icmp/if fusion
                    // above).
                    if (a.op == .mul and (fusesIntoNextArith(func, insts, inst_idx) or fusesIntegerMulIntoNextImmAdd(func, insts, inst_idx))) continue;
                    if ((a.op == .shl or a.op == .shr) and fusesIntoNextShiftAdd(func, insts, inst_idx, caps.fuse_shift_add)) continue;
                    const result = func.instResult(inst).?;
                    if (a.op == .add and isIndexedIntegerAddress(func, result)) continue;
                    if (a.op == .sub and cnegProducerForLaterSelect(func, insts, inst_idx, caps.machine_model)) continue;
                    if ((a.op == .add or a.op == .bit_and) and parityForLaterSelect(func, insts, result, caps.machine_model)) continue;
                    if ((a.op == .shl or a.op == .shr) and foldsAsBitfieldExtractSource(func, result)) continue;
                    if ((a.op == .add or a.op == .sub) and inst_idx >= 1 and fusesIntoNextArith(func, insts, inst_idx - 1)) {
                        const mul = func.opcode(insts[inst_idx - 1]).arith;
                        const mul_result = func.instResult(insts[inst_idx - 1]).?;
                        try ctx.emitFusedArith(allocator, &code, result, a.op, a.lhs, a.rhs, mul, mul_result);
                        continue;
                    }
                    // Fold an adjacent, single-use constant shift into this add/sub's shifted
                    // register operand. The producer arm uses the same eligibility predicate.
                    if ((a.op == .add or a.op == .sub or a.op == .bit_and or a.op == .bit_or or a.op == .bit_xor) and inst_idx >= 1 and fusesIntoNextShiftAdd(func, insts, inst_idx - 1, caps.fuse_shift_add)) {
                        const shift = constantShift(func, insts[inst_idx - 1]).?;
                        const shift_result = func.instResult(insts[inst_idx - 1]).?;
                        try ctx.emitShiftAdd(allocator, &code, result, a.op, a.lhs, a.rhs, shift, shift_result);
                        continue;
                    }
                    // Arith-branch fold: this add/sub/and is the single-use operand of an
                    // immediately-following icmp eq/ne 0 that feeds the next if. Skip its
                    // materialization here. `emitIf` re-checks the SAME `fusesArithIntoBranch`
                    // predicate and emits the flag-setting S-form (adds/subs/ands) whose Z flag is
                    // (result == 0) plus the `b.cc`, so the arith is emitted exactly once. Checked
                    // after the fma/shift consumer folds (an integer add is never an fma consumer,
                    // and a shift_add consumer is rejected by the predicate, so this never doubles).
                    if (isArithBranchProducer(func, insts, inst_idx, caps.fuse_arith_branch and caps.fuse_cmp_branch)) continue;
                    // Immediate-form add/sub: a small constant operand folds into `add/sub #imm`
                    // instead of being materialized in a register. The constant's own `iconst` is
                    // skipped below when it is single-use.
                    if (addSubImmFold(func, a)) |f| {
                        const rl = try ctx.loadOp(allocator, &code, f.base, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        std.debug.assert(try tryAddSubImm(allocator, &code, a.op, rd, rl, f.imm, isWide(func, result)));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (bitfieldExtractFold(func, a, result)) |f| {
                        const rl = try ctx.loadOp(allocator, &code, f.base, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.ubfx(rd, rl, f.lsb, f.width, f.wide));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (logicalImmFold(func, a, result)) |f| {
                        const rl = try ctx.loadOp(allocator, &code, f.base, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        std.debug.assert(try tryLogicalImm(allocator, &code, a.op, rd, rl, f.imm, isWide(func, result)));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (vectorShiftImmFold(func, a, result)) |f| {
                        const rl = try ctx.loadOp(allocator, &code, f.base, fp_spill_op[0]);
                        const rd = ctx.resultReg(result);
                        const signed = signedLanes(func, result);
                        if (a.op == .shl) {
                            try code.append(allocator, if (f.byte) encode.shlBytes(rd, rl, @intCast(f.imm)) else encode.shlVecI32Imm(rd, rl, @intCast(f.imm)));
                        } else if (f.imm == 0) {
                            if (rd != rl) try code.append(allocator, encode.movVec(rd, rl));
                        } else if (f.byte) {
                            try code.append(allocator, if (signed) encode.sshrBytes(rd, rl, @intCast(f.imm)) else encode.ushrBytes(rd, rl, @intCast(f.imm)));
                        } else {
                            try code.append(allocator, if (signed) encode.sshrWords(rd, rl, @intCast(f.imm)) else encode.ushrWords(rd, rl, @intCast(f.imm)));
                        }
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (shiftImmFold(func, a, result)) |f| {
                        const rl = try ctx.loadOp(allocator, &code, f.base, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        std.debug.assert(try tryShiftImm(allocator, &code, a.op, rd, rl, f.imm, f.signed, f.wide));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    try ctx.binary(allocator, &code, result, a.op, a.lhs, a.rhs);
                },
                .arith_imm => |a| {
                    // A folded address-add is dead: every use of its result was rerouted to the base
                    // by the fold, so it claims no register and emits nothing (mirrors the mul/icmp
                    // fusion skips). `ctx.pos` still advances from `inst_idx`, so numbering holds.
                    if (fold.isDeadAdd(inst)) continue;
                    if (func.instResult(inst)) |result| if (foldsAsBitfieldExtractSource(func, result)) continue;
                    // The consumer emits a constant shift folded into its shifted-register form.
                    if ((a.op == .shl or a.op == .shr) and fusesIntoNextShiftAdd(func, insts, inst_idx, caps.fuse_shift_add)) continue;
                    // Arith-branch fold (immediate form): this add/sub of a u12 immediate is the
                    // single-use operand of an icmp eq/ne 0 feeding the next if. Skip it. `emitIf`
                    // emits the flag-setting `addsImm`/`subsImm` + `b.cc` under the SAME predicate.
                    if (isArithBranchProducer(func, insts, inst_idx, caps.fuse_arith_branch and caps.fuse_cmp_branch)) continue;
                    const result = func.instResult(inst).?;
                    if ((a.op == .add or a.op == .bit_and) and parityForLaterSelect(func, insts, result, caps.machine_model)) continue;
                    if (inst_idx >= 1 and fusesIntegerMulIntoNextImmAdd(func, insts, inst_idx - 1)) {
                        const mul = func.opcode(insts[inst_idx - 1]).arith;
                        const rn = try ctx.loadOp(allocator, &code, mul.lhs, spill_op[0]);
                        const rm = try ctx.loadOp(allocator, &code, mul.rhs, spill_op[1]);
                        if (isWide(func, result))
                            try loadConst64(allocator, &code, scratch_imm, @bitCast(a.imm))
                        else
                            try loadConst(allocator, &code, scratch_imm, a.imm);
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.madd(rd, rn, rm, scratch_imm, isWide(func, result)));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    const rl = try ctx.loadOp(allocator, &code, a.lhs, spill_op[0]);
                    const rd = ctx.resultReg(result);
                    const wide = isWide(func, result);
                    // Prefer the add/sub immediate form for a small constant; only fall back to
                    // materializing the constant in a scratch register and a register op otherwise.
                    if (!try tryShiftImm(allocator, &code, a.op, rd, rl, a.imm, isSignedInt(func, a.lhs), wide) and
                        !try tryAddSubImm(allocator, &code, a.op, rd, rl, a.imm, wide) and
                        !try tryLogicalImm(allocator, &code, a.op, rd, rl, a.imm, wide))
                    {
                        // A sixty four bit operation takes the whole immediate. `loadConst` keeps the low
                        // word only, which is right for a `w` register and silently wrong here: a mask of
                        // a bit above the low word came out as zero, and a negative immediate came out
                        // short by four thousand million.
                        if (wide)
                            try loadConst64(allocator, &code, spill_op[1], @bitCast(a.imm))
                        else
                            try loadConst(allocator, &code, spill_op[1], a.imm); // imm in x14, x16 stays free for rem
                        try emitBinary(allocator, &code, a.op, rd, rl, spill_op[1], isSignedInt(func, a.lhs), wide);
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .icmp => |cmp| {
                    // Fused compare-and-branch: when this integer icmp is the single-use
                    // condition of the immediately-following if, skip its `cmp; cset`
                    // materialization entirely. `emitIf` re-checks the SAME predicate and
                    // emits the fused `cmp; b.cc` on these operands, so the compare is
                    // emitted exactly once.
                    if (caps.fuse_cmp_branch and fusesIntoNextIf(func, insts, inst_idx)) continue;
                    // Compare-to-select fusion keeps the flags produced here live for the
                    // immediately-following csel/fcsel and avoids materializing then re-testing a
                    // one-use boolean. Emit the compare at its original position so allocator
                    // transition moves before the select cannot clobber its operands.
                    if (cmpFeedsLaterSelect(func, insts, inst_idx)) {
                        if (parityForCmp(func, insts, inst_idx)) |parity| {
                            if (machinePrefersParity(caps.machine_model, isWide(func, parity.value))) {
                                const value = try ctx.loadOp(allocator, &code, parity.value, spill_op[0]);
                                try code.append(allocator, encode.andsImm(.zr, value, 1, isWide(func, parity.value)).?);
                                continue;
                            }
                        }
                        const rl = try ctx.loadOp(allocator, &code, cmp.lhs, spill_op[0]);
                        const wide = isWide(func, cmp.lhs);
                        if (cmpFoldImm(func, cmp.rhs)) |imm| {
                            try code.append(allocator, if (wide) encode.subsImm64(.zr, rl, imm) else encode.subsImm(.zr, rl, imm));
                        } else {
                            const rr = try ctx.loadOp(allocator, &code, cmp.rhs, spill_op[1]);
                            try code.append(allocator, if (wide) encode.cmp64(rl, rr) else encode.cmp(rl, rr));
                        }
                        continue;
                    }
                    const result = func.instResult(inst).?;
                    if (isByteVector(func, cmp.lhs)) {
                        if (cmp.op != .eq and cmp.op != .ne) return error.Unsupported;
                        const lhs = try ctx.loadOp(allocator, &code, cmp.lhs, fp_spill_op[0]);
                        const rhs = try ctx.loadOp(allocator, &code, cmp.rhs, fp_spill_op[1]);
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.cmeqVecI8(rd, lhs, rhs));
                        if (cmp.op == .ne) try code.append(allocator, encode.mvnVec(rd, rd));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (isVector(func, cmp.lhs)) {
                        // Vectorized compare (widened FS): produce a per-lane MASK
                        // (all-ones where the relation holds, else all-zeros) in a
                        // <4 x f32>-typed result. <, <= are >, >= with operands swapped.
                        // != is the bitwise complement of ==.
                        const rl = try ctx.loadOp(allocator, &code, cmp.lhs, fp_spill_op[0]);
                        const rr = try ctx.loadOp(allocator, &code, cmp.rhs, fp_spill_op[1]);
                        const rd = ctx.resultReg(result);
                        if (laneKind(func, cmp.lhs) == .i32) {
                            if (cmp.op != .eq and cmp.op != .ne) return error.Unsupported;
                            try code.append(allocator, encode.cmeqVecI32(rd, rl, rr));
                            if (cmp.op == .ne) try code.append(allocator, encode.mvnVec(rd, rd));
                            try storeResult(allocator, &code, ctx, result, rd);
                            continue;
                        }
                        if (laneKind(func, cmp.lhs) != .f32) return error.Unsupported;
                        switch (cmp.op) {
                            .eq => try code.append(allocator, encode.fcmeqVec(rd, rl, rr)),
                            .ne => {
                                try code.append(allocator, encode.fcmeqVec(rd, rl, rr));
                                try code.append(allocator, encode.mvnVec(rd, rd));
                            },
                            .gt => try code.append(allocator, encode.fcmgtVec(rd, rl, rr)),
                            .ge => try code.append(allocator, encode.fcmgeVec(rd, rl, rr)),
                            .lt => try code.append(allocator, encode.fcmgtVec(rd, rr, rl)), // rl < rr  ==  rr > rl
                            .le => try code.append(allocator, encode.fcmgeVec(rd, rr, rl)), // rl <= rr ==  rr >= rl
                        }
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (regClass(func, cmp.lhs) == .fpr) {
                        // f128 has no `fcmp`; the softfp pass rewrites an f128 compare to a libcall
                        // (`__eqtf2` and friends) plus a signed integer compare of its status result
                        // before isel, so a real one never reaches here. Reject defensively.
                        if (isQuad(func, cmp.lhs)) return error.Unsupported;
                        const rl = try ctx.loadOp(allocator, &code, cmp.lhs, fp_spill_op[0]);
                        const rr = try ctx.loadOp(allocator, &code, cmp.rhs, fp_spill_op[1]);
                        const rd = ctx.resultReg(result);
                        // Native f16 (fp16) compares in the H form. Emulation compares the S-held
                        // f32 widening (fkindOf yields `.single`, byte-identical to before).
                        try code.append(allocator, encode.fcmp(rl, rr, fkindOf(func, cmp.lhs, fp16)));
                        try code.append(allocator, encode.cset(rd, condForFloat(cmp.op)));
                        try storeResult(allocator, &code, ctx, result, rd);
                    } else {
                        const rl = try ctx.loadOp(allocator, &code, cmp.lhs, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        // Compare at the operand width: a 32-bit cmp on an i64/ptr operand would
                        // only test the low 32 bits, mismeasuring values whose high bits differ.
                        const wide = isWide(func, cmp.lhs);
                        if (cmpFoldImm(func, cmp.rhs)) |imm| {
                            // A small constant right operand folds into the compare immediate, so it
                            // is never loaded into a register (its materialization is skipped).
                            try code.append(allocator, if (wide) encode.subsImm64(.zr, rl, imm) else encode.subsImm(.zr, rl, imm));
                        } else {
                            const rr = try ctx.loadOp(allocator, &code, cmp.rhs, spill_op[1]);
                            try code.append(allocator, if (wide) encode.cmp64(rl, rr) else encode.cmp(rl, rr));
                        }
                        try code.append(allocator, encode.cset(rd, condFor(cmp.op, isSignedInt(func, cmp.lhs))));
                        try storeResult(allocator, &code, ctx, result, rd);
                    }
                },
                .select => |s| {
                    const result = func.instResult(inst).?;
                    if (isVector(func, result)) {
                        // Vectorized masked blend (widened FS): cond is a per-lane mask
                        // (<4 x f32>, all-ones/all-zeros), then/else are <4 x f32>. NEON
                        // `bsl` selects then's lane where the mask is set, else's where
                        // clear. bsl reads+writes its destination (the mask), so copy the
                        // mask into the result register first, then bsl with then/else.
                        const cm = try ctx.loadOp(allocator, &code, s.cond, fp_spill_op[0]);
                        const tr = try ctx.loadOp(allocator, &code, s.then, fp_spill_op[1]);
                        const el = try ctx.loadOp(allocator, &code, s.@"else", fp_spill_res);
                        // Accumulate the blend into a fixed scratch (fp_move = v27, outside
                        // every allocation pool) so it never aliases then/else/the result.
                        try code.append(allocator, encode.movVec(fp_move, cm));
                        try code.append(allocator, encode.bslVec(fp_move, tr, el));
                        const rd = ctx.resultReg(result);
                        if (@backingInt(rd) != @backingInt(fp_move)) try code.append(allocator, encode.movVec(rd, fp_move));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    const fused_cmp = fusedCmpForSelect(func, insts, inst_idx);
                    const c = if (fused_cmp == null)
                        try ctx.loadOp(allocator, &code, s.cond, spill_op[0]) // cond is a gpr bool
                    else
                        undefined;
                    const cc = if (fused_cmp) |cmp| condFor(cmp.op, isSignedInt(func, cmp.lhs)) else .ne;
                    if (regClass(func, result) == .fpr) {
                        // `fcsel` selects in the S/D view (32/64-bit); it has no 128-bit form, so it
                        // would narrow an f128 to its low 64 bits. The softfp pass does not lower a
                        // select (it is a conditional data move, not an arithmetic libcall), so reject
                        // an f128 select rather than miscompile it. A 128-bit conditional select
                        // (mask + `bsl`, like the vector arm) is a later addition.
                        if (isQuad(func, result)) return error.Unsupported;
                        const tr = try ctx.loadOp(allocator, &code, s.then, fp_spill_op[0]);
                        const el = try ctx.loadOp(allocator, &code, s.@"else", fp_spill_op[1]);
                        const rd = ctx.resultReg(result);
                        if (fused_cmp == null) try code.append(allocator, encode.cmp(c, .zr));
                        // Native f16 (fp16) selects in the H form. Emulation selects the S-held
                        // f32 widening (fkindOf yields `.single`, byte-identical to before).
                        try code.append(allocator, encode.fcsel(rd, tr, el, cc, fkindOf(func, result, fp16)));
                        try storeResult(allocator, &code, ctx, result, rd);
                    } else {
                        if (fused_cmp) |cmp| if (paritySelect(func, s, cmp)) |parity| {
                            if (machinePrefersParity(caps.machine_model, isWide(func, result))) {
                                const decrement = try ctx.loadOp(allocator, &code, parity.decrement, spill_op[0]);
                                const value = try ctx.loadOp(allocator, &code, parity.value, spill_op[1]);
                                const rd = ctx.resultReg(result);
                                try code.append(allocator, encode.csinc(rd, decrement, value, encode.invertCond(cc), isWide(func, result)));
                                try storeResult(allocator, &code, ctx, result, rd);
                                continue;
                            }
                        };
                        if (fused_cmp) |cmp| if (cnegSelectValue(func, s, cmp)) |value| {
                            if (machinePrefersCneg(caps.machine_model, isWide(func, result))) {
                                const src = try ctx.loadOp(allocator, &code, value, spill_op[0]);
                                const rd = ctx.resultReg(result);
                                try code.append(allocator, encode.cneg(rd, src, cc, isWide(func, result)));
                                try storeResult(allocator, &code, ctx, result, rd);
                                continue;
                            }
                        };
                        const tr = try ctx.loadOp(allocator, &code, s.then, spill_op[1]);
                        const el = try ctx.loadOp(allocator, &code, s.@"else", scratch_imm);
                        const rd = ctx.resultReg(result);
                        if (fused_cmp == null) try code.append(allocator, encode.cmp(c, .zr));
                        try code.append(allocator, if (isWide(func, result)) encode.csel64(rd, tr, el, cc) else encode.csel(rd, tr, el, cc));
                        try storeResult(allocator, &code, ctx, result, rd);
                    }
                },
                .decode_low_float, .encode_low_float => return error.Unsupported,
                .dequantize_nvfp4, .quantize_nvfp4 => return error.Unsupported,
                .convert => |cv| {
                    const result = func.instResult(inst).?;
                    // Any conversion touching f128 has no aarch64 form; the softfp pass rewrites it
                    // to an `__extend*`/`__trunc*`/`__float*`/`__fix*` libcall before isel, so a real
                    // f128 convert never reaches here. Reject defensively rather than emit a wrong
                    // convert of a scalar view of the value.
                    if (isQuad(func, cv.value) or isQuad(func, result)) return error.Unsupported;
                    const sc = regClass(func, cv.value);
                    const dc = regClass(func, result);
                    const src = try ctx.loadOp(allocator, &code, cv.value, if (sc == .fpr) fp_spill_op[0] else spill_op[0]);
                    const rd = ctx.resultReg(result);
                    if (isVector(func, cv.value) or isVector(func, result)) {
                        if (!isVector(func, cv.value) or !isVector(func, result)) return error.Unsupported;
                        const sv = func.types.type_kind(func.valueType(cv.value)).vector;
                        const dv = func.types.type_kind(func.valueType(result)).vector;
                        if (sv.len != dv.len) return error.Unsupported;
                        const sk = func.types.type_kind(sv.elem);
                        const dk = func.types.type_kind(dv.elem);
                        if (sv.elem == dv.elem or (sk == .int and dk == .int and sk.int.bits == dk.int.bits)) {
                            if (rd != src) try code.append(allocator, encode.movVec(rd, src));
                        } else if (sv.len == 4 and sk == .int and sk.int.bits == 32 and dk == .float and dk.float == .f32) {
                            try code.append(allocator, if (sk.int.signedness == .signed) encode.scvtfVecI32(rd, src) else encode.ucvtfVecI32(rd, src));
                        } else if (sv.len == 4 and sk == .float and sk.float == .f32 and dk == .int and dk.int.bits == 32) {
                            try code.append(allocator, if (dk.int.signedness == .signed) encode.fcvtzsVecF32(rd, src) else encode.fcvtzuVecF32(rd, src));
                        } else if (sv.len == 4 and sk == .int and dk == .int and dk.int.bits == 32 and (sk.int.bits == 8 or sk.int.bits == 16)) {
                            const signed = sk.int.signedness == .signed;
                            try code.append(allocator, encode.extendVec(rd, src, sk.int.bits, signed));
                            if (sk.int.bits == 8) try code.append(allocator, encode.extendVec(rd, rd, 16, signed));
                        } else return error.Unsupported;
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (sc == .gpr and dc == .fpr) {
                        // int -> float: scvtf/ucvtf. NATIVE (fp16) converts straight into the H
                        // view (single-rounded, no fixup). EMULATION lands an int->f16 in the S
                        // view first (isDouble(f16) is false), then rounds to nearest-even half so
                        // the S reg holds an exact half. fkindOf yields `.single` there, keeping
                        // the emulation encoding byte-identical.
                        try code.append(allocator, encode.cvtIntToFloat(rd, src, fkindOf(func, result, fp16), isSignedInt(func, cv.value)));
                        if (isHalf(func, result) and !fp16) try roundToHalf(allocator, &code, rd);
                    } else if (sc == .fpr and dc == .gpr) {
                        // float -> int: fcvtzs/fcvtzu (round toward zero). NATIVE (fp16) reads the
                        // f16 straight from the H view. EMULATION reads the exact f32 widening in
                        // the S view (fkindOf yields `.single`, byte-identical to before).
                        try code.append(allocator, encode.cvtFloatToInt(rd, src, fkindOf(func, cv.value, fp16), isSignedInt(func, result)));
                    } else if (sc == .fpr and dc == .fpr) {
                        const src_half = isHalf(func, cv.value);
                        const dst_half = isHalf(func, result);
                        const src_d = isDouble(func, cv.value);
                        const dst_d = isDouble(func, result);
                        if (fp16 and (src_half or dst_half)) {
                            // In the native path an f16 lives in an H register (not an S-held f32 widening),
                            // so convert directly between the H view and s/d with a SINGLE fcvt
                            // (or a plain copy for f16 -> f16), never re-materializing an S form.
                            if (dst_half and src_half) {
                                try code.append(allocator, encode.fmovReg(rd, src)); // f16 -> f16: copy the H view
                            } else if (dst_half) {
                                // f32/f64 -> f16: one round to native half (fcvt h,d rounds once
                                // directly from double, avoiding a double-rounding d->s->h path).
                                try code.append(allocator, if (src_d) encode.fcvtHfromD(rd, src) else encode.fcvtHfromS(rd, src));
                            } else if (dst_d) {
                                try code.append(allocator, encode.fcvtDfromH(rd, src)); // f16 -> f64 (exact widen)
                            } else {
                                try code.append(allocator, encode.fcvtSfromH(rd, src)); // f16 -> f32 (exact widen)
                            }
                        } else if (isHalf(func, result)) {
                            // Emulation -> f16. The old 2-way isDouble split (`sd == dd -> fmov`)
                            // is WRONG for f16: f32->f16 has isDouble false on both sides and would
                            // emit a bare `fmov` with no rounding. Narrow to nearest-even half (a
                            // single round from the source width) then widen back to the S-held
                            // representation. fcvt h,d rounds once directly from double.
                            try code.append(allocator, if (src_d) encode.fcvtHfromD(rd, src) else encode.fcvtHfromS(rd, src));
                            try code.append(allocator, encode.fcvtSfromH(rd, rd));
                        } else if (src_d == dst_d) {
                            // Same register view, dest not half: a plain copy. Covers f32->f32,
                            // f64->f64, and (emulation) f16->f32 (the S reg already holds the exact
                            // half value as its f32 widening, so widening to f32 is the identity).
                            // A coalesced result (`rd == src`) makes the copy a no-op, so elide it.
                            if (rd != src) try code.append(allocator, encode.fmovReg(rd, src));
                        } else {
                            // Different views, dest not half: the base single<->double convert,
                            // byte-identical to the pre-f16 behavior for f32<->f64, and also the
                            // exact (emulation) f16->f64 widen (the S-held half widens to double).
                            // dst_d picks the direction.
                            try code.append(allocator, encode.fcvt(rd, src, dst_d));
                        }
                    } else {
                        // int <-> int. Widening sign/zero-extends by the SOURCE signedness (sbfm for a
                        // signed source, ubfm for unsigned). Same-width or narrowing keeps the low
                        // bits, byte-identical to the previous unconditional mov for those cases.
                        const src_bits = intBitsOf(func, cv.value);
                        const dst_bits = intBitsOf(func, result);
                        if (dst_bits > src_bits and src_bits < 64 and !integerAlreadyZeroExtended(func, cv.value, 6) and !signedLoadFillsWord(func, cv.value, dst_bits)) {
                            const imms: u6 = @intCast(src_bits - 1);
                            try code.append(allocator, if (isSignedInt(func, cv.value))
                                encode.sbfm(rd, src, 0, imms)
                            else
                                encode.ubfm(rd, src, 0, imms));
                        } else if (rd != src) {
                            // Same width or narrowing: a full-register copy. When the allocator
                            // coalesced the result onto the source register (`rd == src`), the move
                            // is a no-op, so it is elided.
                            try code.append(allocator, encode.mov(rd, src));
                        }
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .unary => |u| if (isVector(func, func.instResult(inst).?)) {
                    // Vectorized unary (a widened FS lane-op over <4 x f32>): NEON sqrt. A
                    // reinterpret between two vectors of one size keeps the bits in the register.
                    const result = func.instResult(inst).?;
                    const src = try ctx.loadOp(allocator, &code, u.value, fp_spill_op[0]);
                    const rd = ctx.resultReg(result);
                    switch (u.op) {
                        .sqrt => try code.append(allocator, encode.fsqrtVec(rd, src)),
                        .reinterpret => {
                            if (!isVector(func, u.value) or typeSize(func, func.valueType(u.value)) != typeSize(func, func.valueType(result))) return error.Unsupported;
                            if (rd != src) try code.append(allocator, encode.movVec(rd, src));
                        },
                        else => return error.Unsupported,
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                } else {
                    const result = func.instResult(inst).?;
                    // An f128 unary (sqrt) has no aarch64 instruction; the softfp pass rewrites it to
                    // `__sqrttf2` before isel. A reinterpret to/from f128 would also need a 128-bit
                    // move, not the scalar `fmov`. Reject any f128 operand or result defensively.
                    if (isQuad(func, result) or isQuad(func, u.value)) return error.Unsupported;
                    if (wideningShiftAmount(func, inst) != null and isFoldedIndexedScale(func, result)) continue;
                    const sc = regClass(func, u.value);
                    const dc = regClass(func, result);
                    const src = try ctx.loadOp(allocator, &code, u.value, if (sc == .fpr) fp_spill_op[0] else spill_op[0]);
                    const rd = ctx.resultReg(result);
                    if (isPopcount(func, inst)) {
                        const tmp = fp_spill_op[0];
                        try code.append(allocator, encode.fmovFromGpr(tmp, src, isWide(func, u.value)));
                        try code.append(allocator, encode.cnt8B(tmp, tmp));
                        try code.append(allocator, encode.addv8B(tmp, tmp));
                        try code.append(allocator, encode.fmovToGpr(rd, tmp, false));
                    } else if (wideningShiftAmount(func, inst)) |amount| {
                        try code.append(allocator, encode.ubfm(rd, src, @intCast(@as(u7, 64) - amount), @intCast(intBitsOf(func, u.value) - 1)));
                    } else if (u.op == .reinterpret) {
                        if (sc == .gpr and dc == .fpr) {
                            try code.append(allocator, encode.fmovFromGpr(rd, src, isDouble(func, result)));
                        } else if (sc == .fpr and dc == .gpr) {
                            try code.append(allocator, encode.fmovToGpr(rd, src, isDouble(func, u.value)));
                        } else {
                            try code.append(allocator, encode.mov(rd, src));
                        }
                    } else {
                        // f16 float-math unary (sqrt/ceil/floor/trunc/nearest) is not lowered on
                        // either f16 path: the emulation holds f16 as an f32 (an fsqrt.s would leave
                        // an un-narrowed f32), and the native path holds it in an H register (an
                        // fsqrt.s would mis-read the low 32 bits). No front-end emits it today. Reject
                        // cleanly rather than silently miscompile (mirrors the wasm backend).
                        if (isHalf(func, result)) return error.Unsupported;
                        const d = isDouble(func, result);
                        try code.append(allocator, switch (u.op) {
                            .sqrt => encode.fsqrt(rd, src, d),
                            .ceil => encode.frintp(rd, src, d),
                            .floor => encode.frintm(rd, src, d),
                            .trunc => encode.frintz(rd, src, d),
                            .nearest => encode.frintn(rd, src, d),
                            .reinterpret => unreachable,
                        });
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .alloca => {
                    const result = func.instResult(inst).?;
                    const off = alloca_base + alloca_off.get(result).?;
                    const rd = ctx.resultReg(result);
                    try emitFrameImm(allocator, &code, false, rd, sp, off);
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .global_addr => |ga| {
                    const result = func.instResult(inst).?;
                    const rd = ctx.resultReg(result);
                    const name = func.symbolName(ga.symbol);
                    if (ga.via_got) {
                        // GOT-indirect symbol address (a data import): `adrp rd, got(sym)@PAGE`
                        // then `ldr rd, [rd, #got(sym)@LO12]`, loading the symbol's address FROM
                        // the GOT entry. Both immediates are zero placeholders. `.got_pg` patches
                        // the adrp's page delta and `.got_lo12` patches the ldr's imm12 (the GOT
                        // entry's lo12>>3) once the entry's runtime address is known.
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = name, .kind = .got_pg });
                        try code.append(allocator, encode.adrp(rd, 0));
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = name, .kind = .got_lo12 });
                        try code.append(allocator, encode.ldrOff(rd, rd, 0));
                    } else {
                        // PC-relative symbol address: `adrp rd, sym@PAGE` then
                        // `add rd, rd, sym@PAGEOFF`. Both immediates are zero here (a
                        // later task patches the two relocations once the symbol's
                        // runtime address is known).
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = name, .kind = .adrp_pg });
                        try code.append(allocator, encode.adrp(rd, 0));
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = name, .kind = .add_pgoff });
                        try code.append(allocator, encode.addImm64(rd, rd, 0));
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .load => {
                    // A masked load is per-lane predication (see `Load.mask`), which this backend
                    // has no form for. Reading every lane is a wrong answer, so refuse.
                    if (func.opcode(inst).load.mask != null) return error.Unsupported;
                    if (interleaveLane(func, inst)) |lane| {
                        if (!validInterleaveRun(func, insts, inst_idx, true)) return error.Unsupported;
                        const mem = func.opcode(inst).load;
                        if (lane == 0) {
                            const base = try ctx.loadOp(allocator, &code, mem.ptr, spill_op[0]);
                            try code.append(allocator, encode.ld4S4(fp_interleave_base, base));
                        }
                        continue;
                    }
                    // A folded load addresses `[base, #off]` directly: `baseOf` yields the fold base
                    // (the add's lhs) and `offOf` the displacement. Both are the raw ptr and 0 when
                    // unfolded, so the non-folding case is byte-identical.
                    const result = func.instResult(inst).?;
                    if (indexedIntegerLoad(func, inst)) |address| {
                        const base = try ctx.loadOp(allocator, &code, address.base, spill_op[0]);
                        const index = try ctx.loadOp(allocator, &code, address.index, spill_op[1]);
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, if (address.scaled_u32) encode.ldrWRegUxtw(rd, base, index) else if (intBitsOf(func, result) == 32) encode.ldrWRegUnscaled(rd, base, index) else if (isSignedInt(func, result)) encode.ldrsbReg(rd, base, index) else encode.ldrbReg(rd, base, index));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    const base = try ctx.loadOp(allocator, &code, fold.baseOf(func, inst), spill_op[0]); // ptr is a gpr
                    const rd = ctx.resultReg(result);
                    if (isSignedWordLoad(func, inst)) {
                        try code.append(allocator, encode.ldrsw(rd, base, @intCast(fold.offOf(inst))));
                    } else {
                        try emitLoad(allocator, &code, func, result, rd, base, @intCast(fold.offOf(inst)), fp16);
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .store => |st| {
                    // A masked store is per-lane predication (see `Store.mask`), which this backend
                    // has no form for. Writing every lane is a wrong answer, so refuse.
                    if (st.mask != null) return error.Unsupported;
                    if (interleaveLane(func, inst)) |lane| {
                        if (!validInterleaveRun(func, insts, inst_idx, false)) return error.Unsupported;
                        if (lane != 0) continue;
                        var direct: [4]Reg = undefined;
                        var consecutive = true;
                        for (insts[inst_idx .. inst_idx + 4], 0..) |member, member_lane| {
                            const value = func.opcode(member).store.value;
                            direct[member_lane] = if (interleaveResultLane(func, value)) |result_lane|
                                interleaveScratch(result_lane)
                            else switch (ctx.locationAt(value)) {
                                .reg => |reg| reg,
                                .slot => blk: {
                                    consecutive = false;
                                    break :blk fp_spill_op[0];
                                },
                            };
                            if (member_lane != 0 and @backingInt(direct[member_lane]) != @backingInt(direct[0]) + member_lane)
                                consecutive = false;
                        }
                        const base = try ctx.loadOp(allocator, &code, st.ptr, spill_op[1]);
                        if (consecutive) {
                            try code.append(allocator, encode.st4S4(direct[0], base));
                        } else {
                            for (insts[inst_idx .. inst_idx + 4], 0..) |member, member_lane| {
                                const value = func.opcode(member).store.value;
                                const src = try ctx.loadOp(allocator, &code, value, fp_spill_op[0]);
                                try code.append(allocator, encode.movVec(interleaveScratch(@intCast(member_lane)), src));
                            }
                            try code.append(allocator, encode.st4S4(fp_interleave_base, base));
                        }
                        continue;
                    }
                    const val = try ctx.loadOp(allocator, &code, st.value, if (regClass(func, st.value) == .fpr) fp_spill_op[0] else spill_op[0]);
                    const base = try ctx.loadOp(allocator, &code, fold.baseOf(func, inst), spill_op[1]);
                    try emitStore(allocator, &code, func, st.value, val, base, @intCast(fold.offOf(inst)), fp16);
                },
                .prefetch => |pf| {
                    // A software prefetch hint: bring [ptr] into L1, no result, no
                    // observable effect on the function.
                    const base = try ctx.loadOp(allocator, &code, pf.ptr, spill_op[0]);
                    try code.append(allocator, encode.prfm(base));
                },
                .extract => |e| {
                    // Extract a SIMD lane to a scalar (the vectorizer's unpack): one instruction,
                    // pure, so dead extracts fall to DCE. The source vector is always a V register,
                    // but the element kind decides which register file the RESULT lands in: a
                    // float lane stays in the V file (`dup`), an integer lane crosses into the
                    // general-register file (`umov`), and `resultReg` already placed `rd` there
                    // because it reads the result's own (non-vector) type.
                    if (!isVector(func, e.aggregate)) return error.Unsupported;
                    const elem = laneKind(func, e.aggregate) orelse return error.Unsupported;
                    const result = func.instResult(inst).?;
                    const src = try ctx.loadOp(allocator, &code, e.aggregate, fp_spill_op[0]);
                    const rd = ctx.resultReg(result);
                    switch (elem) {
                        .f32 => try code.append(allocator, encode.dupLane(rd, src, @intCast(e.index))),
                        .i32 => try code.append(allocator, encode.umovLane(rd, src, @intCast(e.index))),
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .struct_new => |sn| {
                    // Build a SIMD vector from scalar lanes (the vectorizer's pack): one instruction
                    // per lane, lane 0 last so a field the allocator placed in the result register
                    // keeps its value (in lane 0) until its own insert reads it. The element kind
                    // decides which register file each FIELD is read from: a float field is a V
                    // register lane (`dup`/`ins ..., vn.s[0]`), an integer field is a general
                    // register (`dup`/`ins ..., wn`).
                    const result = func.instResult(inst).?;
                    if (!isVector(func, result)) return error.Unsupported;
                    const elem = laneKind(func, result) orelse return error.Unsupported;
                    const fields = func.valueList(sn.fields);
                    if (fields.len != 4) return error.Unsupported; // <4 x T> only for now
                    const rd = ctx.resultReg(result);
                    const scratch: Reg = if (elem == .f32) fp_spill_op[0] else spill_op[0];
                    // A splat (every lane the same scalar) is one `dup` from that scalar, not four
                    // inserts. This is what makes the vectorizer's invariant operand (e.g. the
                    // SAXPY multiplier) cheap enough to fuse on a wide core.
                    const splat = for (fields[1..]) |f| {
                        if (f != fields[0]) break false;
                    } else true;
                    if (splat) {
                        const fr = try ctx.loadOp(allocator, &code, fields[0], scratch);
                        switch (elem) {
                            .f32 => try code.append(allocator, encode.dupVecLane(rd, fr, 0)),
                            .i32 => try code.append(allocator, encode.dupFromGpr(rd, fr)),
                        }
                    } else {
                        for ([_]u2{ 1, 2, 3, 0 }) |lane| {
                            const fr = try ctx.loadOp(allocator, &code, fields[lane], scratch);
                            switch (elem) {
                                .f32 => try code.append(allocator, encode.insLane(rd, lane, fr)),
                                .i32 => try code.append(allocator, encode.insLaneFromGpr(rd, lane, fr)),
                            }
                        }
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .reduce => |red| {
                    // A horizontal reduce over a SIMD vector. Add and integer XOR have native paths:
                    // integer add is one `addv` (all 4 lanes into a scalar S register), float add
                    // is `faddp` twice (there is no 4S-wide `faddv`). `mul`/`bit_and`/`bit_or`/
                    // `bit_xor` have no matching instruction on this core, so `expandVectorLanes`
                    // still rewrites those into extracts and a tree of scalar ops before isel runs,
                    // and this arm never sees them.
                    if (!isVector(func, red.vector)) return error.Unsupported;
                    if (isByteVector(func, red.vector) and red.op == .add) {
                        const src = try ctx.loadOp(allocator, &code, red.vector, fp_spill_op[0]);
                        const result = func.instResult(inst).?;
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.addv16B(fp_spill_op[1], src));
                        try code.append(allocator, encode.fmovToGpr(rd, fp_spill_op[1], false));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    const elem = laneKind(func, red.vector) orelse return error.Unsupported;
                    const result = func.instResult(inst).?;
                    const src = try ctx.loadOp(allocator, &code, red.vector, fp_spill_op[0]);
                    const rd = ctx.resultReg(result);
                    if (red.op == .bit_xor) {
                        if (elem != .i32) return error.Unsupported;
                        // Pair lanes 0^2 and 1^3, then XOR those pairs. Keeping both folds in
                        // NEON needs only one final vector-to-GPR crossing.
                        try code.append(allocator, encode.extVec(fp_spill_op[1], src, src, 8));
                        try code.append(allocator, encode.eorVec(fp_spill_op[1], src, fp_spill_op[1]));
                        try code.append(allocator, encode.extVec(fp_spill_op[0], fp_spill_op[1], fp_spill_op[1], 4));
                        try code.append(allocator, encode.eorVec(fp_spill_op[1], fp_spill_op[1], fp_spill_op[0]));
                        try code.append(allocator, encode.umovLane(rd, fp_spill_op[1], 0));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (red.op != .add) return error.Unsupported;
                    switch (elem) {
                        .i32 => {
                            // `addv` leaves the sum in an S register (lane 0 of a V register), but
                            // an i32 result lives in the general-register file, so `umov` moves it
                            // across, the same crossing `extract` uses for an integer lane.
                            try code.append(allocator, encode.addv(fp_spill_op[1], src));
                            try code.append(allocator, encode.umovLane(rd, fp_spill_op[1], 0));
                        },
                        .f32 => {
                            // `faddp v, v, v` (self-operand) folds lanes [0,1,2,3] into
                            // [0+1, 2+3, 0+1, 2+3]; a second `faddp s, v.2s` adds the low two of
                            // those, giving (0+1)+(2+3), the same pairwise order the expansion's
                            // tree builds.
                            try code.append(allocator, encode.faddpVec(fp_spill_op[1], src, src));
                            try code.append(allocator, encode.faddpScalar(rd, fp_spill_op[1]));
                        },
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .splat => |spv| {
                    // Broadcast a scalar into every lane: one instruction, the same `dup` the
                    // `struct_new` arm above already uses for an all-same-field vector.
                    const result = func.instResult(inst).?;
                    if (foldsAsVectorShiftImmSplat(func, result)) continue;
                    if (isByteVector(func, result)) {
                        const src = try ctx.loadOp(allocator, &code, spv.scalar, spill_op[0]);
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.dupByteFromGpr(rd, src));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (!isVector(func, result)) return error.Unsupported;
                    const elem = laneKind(func, result) orelse return error.Unsupported;
                    const rd = ctx.resultReg(result);
                    const scratch: Reg = if (elem == .f32) fp_spill_op[0] else spill_op[0];
                    const fr = try ctx.loadOp(allocator, &code, spv.scalar, scratch);
                    switch (elem) {
                        .f32 => try code.append(allocator, encode.dupVecLane(rd, fr, 0)),
                        .i32 => try code.append(allocator, encode.dupFromGpr(rd, fr)),
                    }
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                .call => |c| {
                    if (func.dotLane(inst)) |lane| {
                        const args = func.valueList(c.args);
                        const acc = try ctx.loadOp(allocator, &code, args[0], fp_spill_op[0]);
                        const a = try ctx.loadOp(allocator, &code, args[1], fp_spill_op[1]);
                        const b = try ctx.loadOp(allocator, &code, args[2], fp_spill_res);
                        const result = func.instResult(inst).?;
                        const rd = ctx.resultReg(result);
                        // Seed a scratch accumulator when the output aliases a source.
                        const dst = if (rd != acc and (rd == a or rd == b)) fp_move else rd;
                        if (dst != acc) try code.append(allocator, encode.movVec(dst, acc));
                        try code.append(allocator, encode.sdotLane(dst, a, b, lane));
                        if (dst != rd) try code.append(allocator, encode.movVec(rd, dst));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (func.laneOp(inst)) |op| {
                        const args = func.valueList(c.args);
                        const x = try ctx.loadOp(allocator, &code, args[0], fp_spill_op[0]);
                        const y = if (args.len == 2) try ctx.loadOp(allocator, &code, args[1], fp_spill_op[1]) else x;
                        const result = func.instResult(inst).?;
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, switch (op) {
                            .abs => encode.fabsVecF32(rd, x),
                            .max => encode.fmaxnmVecF32(rd, x, y),
                            .reduce_max => encode.fmaxnmvF32(rd, x),
                            .round_away => encode.fcvtasVecI32(rd, x),
                            .narrow => if (isByteVector(func, result)) encode.uzp1Bytes(rd, x, y) else encode.uzp1Halfwords(rd, x, y),
                        });
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    if (func.isLookup16(inst)) {
                        const args = func.valueList(c.args);
                        const table = try ctx.loadOp(allocator, &code, args[0], fp_spill_op[0]);
                        const indices = try ctx.loadOp(allocator, &code, args[1], fp_spill_op[1]);
                        const result = func.instResult(inst).?;
                        const rd = ctx.resultReg(result);
                        try code.append(allocator, encode.tblBytes(rd, table, indices));
                        try storeResult(allocator, &code, ctx, result, rd);
                        continue;
                    }
                    try ctx.emitCallArgs(allocator, &code, func.valueList(c.args), c.sret, c.is_variadic, c.num_fixed);
                    try relocs.append(allocator, .{ .offset = code.items.len, .symbol = func.symbolName(c.symbol) });
                    try code.append(allocator, encode.bl(0));
                    if (func.instResult(inst)) |result| {
                        const rd = ctx.resultReg(result);
                        // An f128 result comes back in the whole 128-bit v0 (a soft-fp `__*tf*` call
                        // returns its quad in v0), so capture it with the 128-bit `movVec`, not the
                        // 64-bit `fmovReg` an f32/f64 uses.
                        try code.append(allocator, if (regClass(func, result) == .fpr)
                            (if (isQuad(func, result)) encode.movVec(rd, @fromBackingInt(@intCast(0))) else encode.fmovReg(rd, @fromBackingInt(@intCast(0))))
                        else
                            encode.mov(rd, .x0));
                        try storeResult(allocator, &code, ctx, result, rd);
                    }
                    if (c.ret_dest) |dest| {
                        // A struct returned in registers. The callee left
                        // each eightbyte in the next return register of its bank (integer x0/x1,
                        // float v0..v3). REMATERIALIZE the dest's frame address (an alloca, available
                        // after the call, never a value clobbered by it) into a scratch that is not
                        // a return register, then store each return register into `[dest + offset]`.
                        const doff = alloca_base + alloca_off.get(dest).?;
                        try emitFrameImm(allocator, &code, false, spill_op[0], sp, doff);
                        try emitStructRetStore(allocator, &code, c.ret_pieces, c.ret_regs, spill_op[0]);
                    }
                },
                .call_indirect => |c| {
                    // Stage the target address into a scratch register that survives the
                    // argument moves (x0..x7), then `blr`.
                    const tsrc = try ctx.loadOp(allocator, &code, c.target, spill_op[0]);
                    try code.append(allocator, encode.mov(scratch_imm, tsrc));
                    try ctx.emitCallArgs(allocator, &code, func.valueList(c.args), c.sret, c.is_variadic, c.num_fixed);
                    try code.append(allocator, encode.blr(scratch_imm));
                    if (func.instResult(inst)) |result| {
                        const rd = ctx.resultReg(result);
                        // An f128 result comes back in the whole 128-bit v0, so capture it with the
                        // 128-bit `movVec`, not the 64-bit `fmovReg` an f32/f64 uses.
                        try code.append(allocator, if (regClass(func, result) == .fpr)
                            (if (isQuad(func, result)) encode.movVec(rd, @fromBackingInt(@intCast(0))) else encode.fmovReg(rd, @fromBackingInt(@intCast(0))))
                        else
                            encode.mov(rd, .x0));
                        try storeResult(allocator, &code, ctx, result, rd);
                    }
                    if (c.ret_dest) |dest| {
                        // Store the register-return eightbytes into the
                        // dest slot, rematerializing its frame address. See the direct `.call` arm.
                        const doff = alloca_base + alloca_off.get(dest).?;
                        try emitFrameImm(allocator, &code, false, spill_op[0], sp, doff);
                        try emitStructRetStore(allocator, &code, c.ret_pieces, c.ret_regs, spill_op[0]);
                    }
                },
                .@"if" => |cf| {
                    if (hoisted_dense_switch) |hoisted| {
                        if (hoisted.entry == bi) {
                            std.debug.assert(hoisted_dense_switch_adr == null);
                            hoisted_dense_switch_adr = code.items.len;
                            try code.append(allocator, encode.adr(spill_res, 0));
                        }
                    }
                    // The block emitted immediately after this one, in array order. An `if` edge to it
                    // can fall through (elide its branch) instead of jumping around one instruction.
                    const next_block: ?Block = if (bi + 1 < nblocks) @fromBackingInt(@intCast(bi + 1)) else null;
                    if (dense_switches[bi]) |plan| {
                        const index = try ctx.loadOp(allocator, &code, plan.value, spill_op[0]);
                        if (plan.needs_bounds_check) {
                            try code.append(allocator, encode.subsImm(.zr, index, @intCast(plan.targets.len - 1)));
                            try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(plan.default_target), .cond = .hi });
                            try code.append(allocator, encode.bcc(.hi, 0));
                        }
                        const hoisted = if (hoisted_dense_switch) |choice| choice.dispatch == bi else false;
                        const table_base = if (hoisted) spill_res else scratch_imm;
                        const adr_at = code.items.len;
                        if (!hoisted) try code.append(allocator, encode.adr(table_base, 0));
                        try code.append(allocator, if (compact_switch_tables)
                            encode.ldrbReg(scratch_move, table_base, index)
                        else
                            encode.ldrWReg(scratch_move, table_base, index));
                        try code.append(allocator, encode.addShifted64(scratch_move, table_base, scratch_move, 2));
                        try code.append(allocator, encode.br(scratch_move));
                        const table_at = code.items.len;
                        if (hoisted) {
                            hoisted_dense_switch_table = table_at;
                        } else {
                            code.items[adr_at] = encode.adr(table_base, @intCast((@as(i64, @intCast(table_at)) - @as(i64, @intCast(adr_at))) * 4));
                        }
                        for (plan.targets, 0..) |target, target_index| {
                            const row_at = if (compact_switch_tables) table_at + target_index / 4 else code.items.len;
                            try fixups.append(allocator, .{
                                .at = row_at,
                                .target = @backingInt(target),
                                .table_base = table_at,
                                .table_byte_shift = if (compact_switch_tables) @intCast((target_index % 4) * 8) else null,
                            });
                            if (!compact_switch_tables or target_index % 4 == 0) try code.append(allocator, 0);
                        }
                    } else try ctx.emitIf(
                        allocator,
                        &code,
                        &fixups,
                        cf,
                        insts,
                        inst_idx,
                        next_block,
                        caps.direct_fallthrough,
                    );
                    terminated = true;
                },
                .dot => |d| {
                    // SDOT/UDOT ACCUMULATE into Vd, so `acc` must be resident in the
                    // destination before the dot executes. Mirrors the vectorized
                    // select's blend below: accumulate into the fixed scratch `fp_move`
                    // (v27, outside every allocation pool) first, so it never aliases
                    // the acc/a/b operand registers (a naive `movVec(rd, acc)` would
                    // clobber `a` or `b` if the allocator reused either's register as
                    // `rd`), then move into the result register only if they differ.
                    const result = func.instResult(inst).?;
                    const racc = try ctx.loadOp(allocator, &code, d.acc, fp_spill_op[0]);
                    const ra = try ctx.loadOp(allocator, &code, d.a, fp_spill_op[1]);
                    const rb = try ctx.loadOp(allocator, &code, d.b, fp_spill_res);
                    try code.append(allocator, encode.movVec(fp_move, racc));
                    try code.append(allocator, if (dotSigned(func, d.a)) encode.sdot(fp_move, ra, rb) else encode.udot(fp_move, ra, rb));
                    const rd = ctx.resultReg(result);
                    if (@backingInt(rd) != @backingInt(fp_move)) try code.append(allocator, encode.movVec(rd, fp_move));
                    try storeResult(allocator, &code, ctx, result, rd);
                },
                // AAPCS64 variadic define side. `va_start` seeds the `va_list`, `va_arg`
                // fetches the next unnamed argument (register save area or overflow stack), and
                // `va_end` is a no-op (the `va_list` owns no resource).
                .va_start => |vs| try ctx.emitVaStart(allocator, &code, vs.list),
                .va_arg => |va| try ctx.emitVaArg(allocator, &code, va.list, func.instResult(inst).?),
                .va_end => {},
                else => return error.Unsupported,
            }
        }

        // After the instruction loop `pos` is the block-end (terminator) position, exactly where
        // `linearize` numbers a jump/ret terminator's operands. An `if` terminator is one of the
        // instructions above (it set `terminated`), so this only positions ret/jump.
        pos += @intCast(insts.len);
        ctx.pos = pos;
        // Drain any split-boundary actions recorded AT the terminator position BEFORE emitting the
        // terminator. The shared allocator can re-home a value used only by `ret` (a non-edge-arg
        // operand) at its next use, which is the terminator position (`block_end`), recording
        // a `.reload` there. The per-instruction drain above only reaches `term_pos - 1`, so without
        // this drain the reload is never emitted and `ret` reads a register that was never loaded. When
        // no action lands on a terminator (the normal case) this drains nothing and is byte-identical.
        while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= ctx.pos) {
            const act = alloc.actions.items[action_cursor];
            std.debug.assert(act.at == ctx.pos); // only terminator-position actions remain here
            try emitSplitAction(allocator, &code, func, spill_base, act);
            action_cursor += 1;
        }
        if (!terminated) {
            if (hoisted_dense_switch) |hoisted| {
                if (hoisted.entry == bi) {
                    std.debug.assert(hoisted_dense_switch_adr == null);
                    hoisted_dense_switch_adr = code.items.len;
                    try code.append(allocator, encode.adr(spill_res, 0));
                }
            }
        }
        if (!terminated) {
            switch (func.terminator(block) orelse Terminator{ .ret = ir.function.Ret.none() }) {
                .ret => |ret_vals| {
                    switch (ret_vals.count) {
                        0 => {},
                        1 => {
                            const value = ret_vals.values[0];
                            // The return value is a non-param value, so its location is read through
                            // `locationAt` at the terminator position (ctx.pos == block_end here). With no
                            // splits this is byte-identical to today's direct `reg`/`spill` reads.
                            if (regClass(func, value) == .fpr) {
                                // An f128 return fills the whole 128-bit v0, so move/reload it with
                                // the Q form exactly like a SIMD vector, not the 64-bit scalar form.
                                const vec = isVector(func, value) or isQuad(func, value);
                                switch (ctx.locationAt(value)) {
                                    .slot => |slot| {
                                        const off: u15 = @intCast(spill_base + slot * 16);
                                        try code.append(allocator, if (vec) encode.ldrQ(@fromBackingInt(@intCast(0)), sp, off) else encode.ldrFp(@fromBackingInt(@intCast(0)), sp, off, true));
                                    },
                                    .reg => |src| if (@backingInt(src) != 0) try code.append(allocator, if (vec) encode.movVec(@fromBackingInt(@intCast(0)), src) else encode.fmovReg(@fromBackingInt(@intCast(0)), src)),
                                }
                            } else switch (ctx.locationAt(value)) {
                                .slot => |slot| try code.append(allocator, encode.ldrOff(.x0, sp, @intCast(spill_base + slot * 16))),
                                .reg => |src| if (src != .x0 and
                                    (isWide(func, value) or !canRetargetReturnValue(func, value) or !retargetLastGprResult(&code, src)))
                                {
                                    try code.append(allocator, encode.mov(.x0, src));
                                },
                            }
                        },
                        else => {
                            // A small struct returned BY VALUE across two
                            // register banks. Each value is one eightbyte, routed by its OWN type to
                            // the next return register of its bank: an integer eightbyte into x0/x1,
                            // a float eightbyte (an HFA member) into v0..v3. The two banks count
                            // independently. aarch64 returns at most 2 integer eightbytes or a
                            // 4-member HFA, so the count never exceeds 4 (a bigger struct is `.sret`).
                            if (ret_vals.count > 4) return error.Unsupported;
                            // Stage each eightbyte into a dedicated scratch of its bank first (GPR
                            // x13/x14, FPR v24..v27, none a return register), so placing one eightbyte
                            // into a return register cannot clobber another that still lives in one
                            // (the source registers can overlap the return set in any permutation).
                            const gpr_ret = [_]Reg{ .x0, .x1 };
                            const fpr_ret = [4]Reg{ @fromBackingInt(@intCast(0)), @fromBackingInt(@intCast(1)), @fromBackingInt(@intCast(2)), @fromBackingInt(@intCast(3)) };
                            const fpr_scratch = [4]Reg{ @fromBackingInt(@intCast(24)), @fromBackingInt(@intCast(25)), @fromBackingInt(@intCast(26)), @fromBackingInt(@intCast(27)) };
                            var dst: [4]Reg = undefined;
                            var staged: [4]Reg = undefined;
                            var is_fp: [4]bool = undefined;
                            var gp_i: usize = 0;
                            var fp_i: usize = 0;
                            for (ret_vals.slice(), 0..) |value, i| {
                                if (regClass(func, value) == .fpr) {
                                    if (isVector(func, value)) return error.Unsupported; // HFA members are scalar
                                    const scr = fpr_scratch[fp_i];
                                    const src = try ctx.loadOp(allocator, &code, value, scr);
                                    if (src != scr) try code.append(allocator, encode.fmovReg(scr, src));
                                    staged[i] = scr;
                                    dst[i] = fpr_ret[fp_i];
                                    is_fp[i] = true;
                                    fp_i += 1;
                                } else {
                                    const scr = spill_op[gp_i];
                                    const src = try ctx.loadOp(allocator, &code, value, scr);
                                    if (src != scr) try code.append(allocator, encode.mov(scr, src));
                                    staged[i] = scr;
                                    dst[i] = gpr_ret[gp_i];
                                    is_fp[i] = false;
                                    gp_i += 1;
                                }
                            }
                            for (0..ret_vals.count) |i| try code.append(allocator, if (is_fp[i]) encode.fmovReg(dst[i], staged[i]) else encode.mov(dst[i], staged[i]));
                        },
                    }
                    // Mirror of the prologue: restore every used callee-saved register (both loops
                    // empty for an ordinary leaf, so byte-identical), and reload lr only for a
                    // non-leaf.
                    for (alloc.saved_gpr.items, 0..) |r, i| try code.append(allocator, encode.ldrOff(r, sp, @intCast(gpr_saved_base + 8 * i)));
                    for (alloc.saved_fpr.items, 0..) |r, i| try code.append(allocator, encode.ldrFp(r, sp, @intCast(fpr_saved_base + 8 * i), true));
                    if (!leaf) try code.append(allocator, encode.ldrOff(.x30, sp, @intCast(lr_off)));
                    if (frame > 0) try emitFrameImm(allocator, &code, false, sp, sp, frame);
                    try code.append(allocator, encode.ret());
                },
                .jump => |j| {
                    // The block emitted immediately after this one, in array order. A jump to it needs
                    // no branch (fall through), which `emitJump` elides.
                    const next_block: ?Block = if (bi + 1 < nblocks) @fromBackingInt(@intCast(bi + 1)) else null;
                    try ctx.emitJump(allocator, &code, &fixups, j, next_block);
                },
            }
        }
        pos += 1; // the terminator's own position slot (mirrors linearize's per-block final increment)
    }

    // Every recorded split-boundary action must have been drained by a per-instruction or the
    // terminator-position drain above. A leftover action means an `at` no emission position reached: a
    // numbering bug that would silently drop a store/reload. Fail loudly instead of miscompiling.
    std.debug.assert(action_cursor == alloc.actions.items.len);

    if (hoisted_dense_switch != null) {
        try fixups.append(allocator, .{
            .at = hoisted_dense_switch_adr.?,
            .target = 0,
            .adr_target = hoisted_dense_switch_table.?,
        });
    }

    // Fuse adjacent ldr/str pairs into ldp/stp and remap the side tables to the shrunk layout
    // BEFORE resolving fixups, so the branch-displacement loop below computes correct offsets
    // against the paired `code` and remapped `block_start`/`fixups`. A function with no fusable
    // pair is left byte-identical.
    try peephole.pairMemoryForModelWithMoveProofs(
        allocator,
        &code,
        block_start,
        fixups.items,
        relocs.items,
        lines.items,
        coalescable_edge_moves.items,
        dead_source_edge_moves.items,
        caps.machine_model,
    );
    try restoreLoopAlignment(
        allocator,
        &code,
        block_start,
        fixups.items,
        relocs.items,
        lines.items,
        aligned_loop_header,
        fetch_align,
    );

    for (fixups.items) |f| {
        if (f.adr_target) |adr_target| {
            const off = (@as(i64, @intCast(adr_target)) - @as(i64, @intCast(f.at))) * 4;
            code.items[f.at] = encode.adr(spill_res, @intCast(off));
            continue;
        }
        var target = f.target;
        for (0..nblocks) |_| {
            const block: Block = @fromBackingInt(@intCast(target));
            const forwarded = transparentForwardTarget(func, alloc, block) orelse break;
            target = @backingInt(forwarded);
        }
        if (f.table_base) |table_base| {
            std.debug.assert(block_start[target] >= table_base);
            const word_delta = block_start[target] - table_base;
            if (f.table_byte_shift) |shift| {
                if (word_delta > std.math.maxInt(u8)) return error.CompactTableOverflow;
                code.items[f.at] |= @as(u32, @intCast(word_delta)) << shift;
            } else {
                if (word_delta > std.math.maxInt(u32)) return error.Unsupported;
                code.items[f.at] = @intCast(word_delta);
            }
            continue;
        }
        const off = std.math.cast(i28, (@as(i64, @intCast(f.word_target orelse block_start[target])) - @as(i64, @intCast(f.at))) * 4) orelse return error.Unsupported;
        if (f.cond != null or f.test_reg != null) {
            const short = std.math.cast(i21, off) orelse return error.ConditionalBranchOverflow;
            code.items[f.at] = if (f.cond) |cond|
                encode.bcc(cond, short)
            else
                encode.compareBranch(f.test_reg.?.reg, short, f.test_reg.?.nonzero, f.test_reg.?.wide);
        } else code.items[f.at] = encode.b(off);
    }

    return .{
        .code = try code.toOwnedSlice(allocator),
        .relocs = try relocs.toOwnedSlice(allocator),
        .lines = try lines.toOwnedSlice(allocator),
    };
}

/// Return the destination of a split critical-edge block whose forwarding jump emits no code.
/// Incoming branch fixups can target the destination directly while the dead forwarding branch
/// stays in the code stream for any fall-through predecessor.
fn transparentForwardTarget(func: *const Function, alloc: *const Allocation, block: Block) ?Block {
    if (!alloc.edge_move_driven or func.blockParams(block).len != 0 or func.blockInsts(block).len != 0) return null;
    const jump = switch (func.terminator(block) orelse return null) {
        .jump => |jump| jump,
        .ret => return null,
    };
    for (alloc.edge_moves) |set| {
        if (set.pred == block and set.succ == jump.target and !set.consumed and set.moves.len != 0) return null;
    }

    var first_pos: u32 = 0;
    for (0..@backingInt(block)) |bi| {
        first_pos += @as(u32, @intCast(func.blockInsts(@fromBackingInt(@intCast(bi))).len)) + 2;
    }
    for (alloc.actions.items) |action| {
        if (action.at >= first_pos and action.at <= first_pos + 1) return null;
    }
    return jump.target;
}

fn resolveTransparentTarget(func: *const Function, alloc: *const Allocation, start: Block) Block {
    var target = start;
    for (0..func.blockCount()) |_| target = transparentForwardTarget(func, alloc, target) orelse return target;
    return target;
}

const Terminator = ir.function.Terminator;

/// Per-function lowering context. Gives the spill-aware operand/result helpers
/// access to the allocation and frame offsets.
const Ctx = struct {
    func: *const Function,
    alloc: *Allocation,
    spill_base: usize,
    alloca_base: usize,
    alloca_off: *std.AutoHashMapUnmanaged(Value, u32),
    /// AAPCS64 variadic define side. It is meaningful only when `func.is_variadic` is true. It is 0
    /// otherwise, since no `va_*` op is ever emitted then. `frame` is the total `sub sp` amount, so
    /// `va_start` can address the first incoming STACK arg (`sp + frame`). `gr_save_off`/`vr_save_off`
    /// are the sp offsets of the prologue's GP (64B) / VR (128B) register save areas. `va_start` sets
    /// `__gr_top`/`__vr_top` to their ENDS (`+64` / `+128`).
    frame: usize = 0,
    gr_save_off: usize = 0,
    vr_save_off: usize = 0,
    /// Host-call ABI. Call argument emission needs the same packed-stack rule as the prologue.
    abi: Abi = .aapcs64,
    /// Whether to lower f16 with NATIVE FEAT_FP16 H-form ops instead of the emulation. Threaded
    /// from `compileFunction`'s `caps.fp16`. It is false for every non-model caller (byte-identical).
    fp16: bool = false,
    /// Whether to fuse a compare into its consumer branch (`cmp; b.cc` instead of `cmp; cset` then
    /// a separate test-and-branch). Threaded from `compileFunction`'s `caps.fuse_cmp_branch`. It is true
    /// for every non-model caller (byte-identical to before this capability existed). Must agree
    /// with the icmp-skip site's `caps.fuse_cmp_branch` check in `emitFromAllocation` (the dual-check
    /// pair around `fusesIntoNextIf`), so the two never disagree on whether a given icmp/if fuses.
    fuse_cmp_branch: bool = true,
    wide_zero_branch: bool = false,
    /// Whether to fold a flag-setting arithmetic op into its consumer branch (the arith-branch
    /// fold: `arith; icmp ==/!= 0; if` -> one S-form `adds`/`subs`/`ands` plus `b.cc`). Threaded
    /// from `compileFunction`'s `caps.fuse_arith_branch`. It is true for every non-model caller. This
    /// fold lives INSIDE the fused compare-and-branch path, so it also requires `fuse_cmp_branch`.
    /// Must agree with the arith-skip site's `caps.fuse_arith_branch and caps.fuse_cmp_branch`
    /// check in `emitFromAllocation` (both gate `fusesArithIntoBranch`), so the two never disagree
    /// on whether a given arith/icmp/if triple folds (else a dangling or doubled arith).
    fuse_arith_branch: bool = true,
    /// Word indices of proven edge-result moves. The machine peephole may forward the immediately
    /// preceding ALU result into these destinations because the allocator proved the SSA source dies
    /// on this edge.
    coalescable_edge_moves: *std.ArrayList(usize),
    /// Edge moves whose source dies at the successor. The machine pass adds adjacency and entry
    /// proofs before it retargets a producer that IR forwarding separated from its result move.
    dead_source_edge_moves: *std.ArrayList(usize),
    /// The current instruction position, mirrored from the allocator's `linearize` numbering and
    /// advanced by the emission loop. `locationAt` reads it to pick a split value's active segment.
    pos: u32 = 0,
    /// The block currently being emitted (the PREDECESSOR of any edge this block terminates in).
    /// `emitMoves` reads it with the jump target to key into the precomputed `edge_moves`. Defaults
    /// to the entry block. The emission loop sets it per block.
    block: Block = @fromBackingInt(@intCast(0)),

    /// The location of `v` at the current instruction position (`self.pos`): its active segment if
    /// `v` was split, otherwise its whole-life register or spill slot. With no splits (segments
    /// empty) this is exactly today's `reg`/`spill` lookup.
    fn locationAt(self: Ctx, v: Value) Location {
        if (self.alloc.segments.get(v)) |segs| {
            // `segs` is non-empty and ascending by `from`, with `segs[0].from` == v's def position,
            // so the last segment whose `from` is at or before `pos` is the active one.
            var chosen = segs[0];
            for (segs) |s| {
                if (s.from <= self.pos) chosen = s else break;
            }
            return chosen.loc;
        }
        if (self.alloc.reg.get(v)) |r| return .{ .reg = r };
        return .{ .slot = self.alloc.spill.get(v).? };
    }

    /// The register holding `v` at the current position: its assigned register, or reload a
    /// spilled value into `scratch` (a register of `v`'s class). A SIMD vector reloads all 128 bits.
    fn loadOp(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), v: Value, scratch: Reg) Error!Reg {
        if (interleaveResultLane(self.func, v)) |lane| return interleaveScratch(lane);
        if (self.func.definingInst(v)) |inst| if (interleaveLane(self.func, inst)) |lane| {
            if (self.func.opcode(inst) == .load) return interleaveScratch(lane);
        };
        switch (self.locationAt(v)) {
            .reg => |r| return r,
            .slot => |slot| {
                const off: u15 = @intCast(self.spill_base + slot * 16);
                if (isVector(self.func, v) or isQuad(self.func, v)) {
                    try code.append(allocator, encode.ldrQ(scratch, sp, off)); // f128 reloads all 128 bits
                } else if (regClass(self.func, v) == .fpr) {
                    try code.append(allocator, encode.ldrFp(scratch, sp, off, true));
                } else {
                    try code.append(allocator, encode.ldrOff(scratch, sp, off));
                }
                return scratch;
            },
        }
    }

    /// The register to compute `result` into at its def position: its assigned register, or the
    /// class spill scratch when it is (wholly) spilled there (the caller then stores it with
    /// `storeResult`). At a def position a split value's first segment is always `.reg`, so `.slot`
    /// here means a wholly-spilled value, identical to today's behavior.
    fn resultReg(self: Ctx, result: Value) Reg {
        if (interleaveResultLane(self.func, result)) |lane| return interleaveScratch(lane);
        return switch (self.locationAt(result)) {
            .reg => |r| r,
            .slot => if (regClass(self.func, result) == .fpr) fp_spill_res else spill_res,
        };
    }

    /// Expand `va_start(list)` (AAPCS64): write the five `va_list` fields at `[list]` (`list` is the
    /// object's ADDRESS): `void* __stack @0`, `void* __gr_top @8`, `void* __vr_top @16`,
    /// `i32 __gr_offs @24`, `i32 __vr_offs @28`. `__stack` points at the first incoming STACK arg
    /// (`sp + frame`). `__gr_top`/`__vr_top` point at the ENDS of the prologue's GP/VR save areas. The
    /// negative offsets start past the named register args, so the first `va_arg` reads the first
    /// UNNAMED argument. `scratch_imm` (x16) is the only value scratch (the list base stays read-only
    /// in its own register or `spill_op[0]`), so no allocated value is clobbered.
    fn emitVaStart(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), list: Value) Error!void {
        const counts = namedRegCounts(self.func);
        const lp = try self.loadOp(allocator, code, list, spill_op[0]); // base ptr (own reg or x13), read-only
        // __stack = &(first incoming stack arg) = sp + frame.
        try emitFrameImm(allocator, code, false, scratch_imm, sp, self.frame);
        try code.append(allocator, encode.strOff(scratch_imm, lp, 0));
        // __gr_top = &(end of GP save area) = sp + gr_save_off + 64.
        try emitFrameImm(allocator, code, false, scratch_imm, sp, self.gr_save_off + 64);
        try code.append(allocator, encode.strOff(scratch_imm, lp, 8));
        // __vr_top = &(end of VR save area) = sp + vr_save_off + 128.
        try emitFrameImm(allocator, code, false, scratch_imm, sp, self.vr_save_off + 128);
        try code.append(allocator, encode.strOff(scratch_imm, lp, 16));
        // __gr_offs = -(8 * (8 - num_named_gp)), a negative i32 (0 once every GP slot is consumed).
        const gr_offs: i32 = -@as(i32, @intCast(8 * (8 - counts.gp)));
        try loadConst(allocator, code, scratch_imm, gr_offs);
        try code.append(allocator, encode.strW(scratch_imm, lp, 24));
        // __vr_offs = -(16 * (8 - num_named_fp)).
        const vr_offs: i32 = -@as(i32, @intCast(16 * (8 - counts.fp)));
        try loadConst(allocator, code, scratch_imm, vr_offs);
        try code.append(allocator, encode.strW(scratch_imm, lp, 28));
    }

    /// Expand `va_arg(list, result-type)` (AAPCS64): fetch the next variadic argument and advance the
    /// `va_list` at `[list]`. Two shapes by result class:
    ///   INT/pointer: `if __gr_offs < 0 { p = __gr_top + __gr_offs; __gr_offs += 8 } else
    ///     { p = __stack; __stack += 8 }`; `result = *p`.
    ///   DOUBLE/float: the same over `__vr_offs`/`__vr_top` with save-area stride 16 (the stack
    ///     stride stays 8).
    /// The list base stays read-only in its own register (or x13 via `loadOp`). `scratch_imm` (x16)
    /// holds the signed offset, `scratch_move` (x17) the argument pointer (it survives to the load),
    /// and `spill_op[1]` (x14) a transient. The compare + b.ge/b are local branches backpatched within
    /// this instruction (never crossing a block, so no `fixups` entry).
    fn emitVaArg(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), list: Value, result: Value) Error!void {
        const func = self.func;
        const is_fp = regClass(func, result) == .fpr;
        const off_field: u14 = if (is_fp) 28 else 24; // __vr_offs @28 / __gr_offs @24
        const top_field: u15 = if (is_fp) 16 else 8; // __vr_top @16 / __gr_top @8
        const save_stride: u12 = if (is_fp) 16 else 8; // VR slot 16 bytes / GP slot 8 bytes
        const w = scratch_imm; // x16: the signed __*_offs (sign-extended to 64 bits)
        const p = scratch_move; // x17: the argument pointer, live until the load
        const tmp = spill_op[1]; // x14: transient (the top / the bumped value)

        const lp = try self.loadOp(allocator, code, list, spill_op[0]); // base ptr (read-only)
        try code.append(allocator, encode.ldrsw(w, lp, off_field)); // w = (i64)(i32)__*_offs
        try code.append(allocator, encode.cmp64(w, .zr)); // compare w with 0 (signed)
        const br_to_stack = code.items.len;
        try code.append(allocator, encode.bcc(.ge, 0)); // w >= 0 -> overflow (stack) path

        // Register path: p = __*_top + w ; __*_offs += stride ; write the offset back.
        try code.append(allocator, encode.ldrOff(tmp, lp, top_field)); // tmp = __*_top
        try code.append(allocator, encode.add64(p, tmp, w)); // p = top + w (w is negative)
        try code.append(allocator, encode.addImm64(w, w, save_stride)); // w += stride
        try code.append(allocator, encode.strW(w, lp, off_field)); // store the low 32 bits back
        const br_to_load = code.items.len;
        try code.append(allocator, encode.b(0)); // jump to the shared load

        // Overflow path: p = __stack ; __stack += 8 ; write it back.
        const stack_target = code.items.len;
        try code.append(allocator, encode.ldrOff(p, lp, 0)); // p = __stack
        try code.append(allocator, encode.addImm64(tmp, p, 8)); // tmp = p + 8
        try code.append(allocator, encode.strOff(tmp, lp, 0)); // __stack = tmp

        // Shared load: result = *p (per the result's type/width).
        const load_target = code.items.len;
        const rd = self.resultReg(result);
        try emitLoad(allocator, code, func, result, rd, p, 0, self.fp16);
        try storeResult(allocator, code, self, result, rd);

        // Backpatch the two local branches (signed byte displacement = word delta * 4).
        code.items[br_to_stack] = encode.bcc(.ge, @intCast((@as(i64, @intCast(stack_target)) - @as(i64, @intCast(br_to_stack))) * 4));
        code.items[br_to_load] = encode.b(@intCast((@as(i64, @intCast(load_target)) - @as(i64, @intCast(br_to_load))) * 4));
    }

    /// Emit the fused multiply-add/sub for a float `add`/`sub` (`op`, `lhs`, `rhs`) whose
    /// single-use, immediately-preceding operand is the float `mul` (`mul`, defining
    /// `mul_result`). See `fusesIntoNextArith` for the shared eligibility check. Loads the
    /// mul's own operands directly (its materialization was skipped by the caller) plus the
    /// add/sub's OTHER operand (the accumulator).
    ///
    /// Scalar picks the A64 3-source variant whose hardware semantics matches the IR shape
    /// (confirmed against @mulAdd and by executing each variant on this aarch64 host, not
    /// assumed from the ARM ARM alone):
    ///   add(mul(a,b), c) = a*b+c  -> fmadd:  Rd = Ra + Rn*Rm
    ///   sub(mul(a,b), c) = a*b-c  -> fnmsub: Rd = Rn*Rm - Ra
    ///   sub(c, mul(a,b)) = c-a*b  -> fmsub:  Rd = Ra - Rn*Rm
    ///
    /// Vector NEON FMLA/FMLS ACCUMULATE into their destination register (Vd = Vd (+/-)
    /// Vn*Vm), so `c` must be resident in the destination before either executes. Use
    /// the result register when it already holds c or cannot overwrite a multiplicand;
    /// otherwise use the reserved scratch and copy the result back.
    ///   add(mul(a,b), c) = a*b+c -> fmla: Vd = Vd + Vn*Vm, Vd preloaded with c
    ///   sub(c, mul(a,b)) = c-a*b -> fmls: Vd = Vd - Vn*Vm, Vd preloaded with c
    /// (`fusesIntoNextArith` never fuses the third vector shape, sub(mul,c) = a*b-c, since
    /// no single NEON instruction expresses it. That shape stays on the separate
    /// fmul+fsub path in `binary`.)
    ///
    /// Nothing runs between the (skipped) mul and this add/sub, so the mul's operand
    /// registers still hold their values here exactly as `fusesIntoNextIf` relies on for
    /// the fused compare-and-branch.
    fn emitFusedArith(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        result: Value,
        op: ir.function.BinOp,
        lhs: Value,
        rhs: Value,
        mul: ir.function.Arith,
        mul_result: Value,
    ) Error!void {
        const ra_val = if (lhs == mul_result) rhs else lhs; // the add/sub's non-mul operand
        if (!isVector(self.func, result) and regClass(self.func, result) == .gpr) {
            const a = try self.loadOp(allocator, code, mul.lhs, spill_op[0]);
            const b = try self.loadOp(allocator, code, mul.rhs, spill_op[1]);
            const c = try self.loadOp(allocator, code, ra_val, scratch_imm);
            const rd = self.resultReg(result);
            const wide = isWide(self.func, result);
            try code.append(allocator, if (op == .add) encode.madd(rd, a, b, c, wide) else encode.msubInt(rd, a, b, c, wide));
            try storeResult(allocator, code, self, result, rd);
            return;
        }
        const a = try self.loadOp(allocator, code, mul.lhs, fp_spill_op[0]);
        const b = try self.loadOp(allocator, code, mul.rhs, fp_spill_op[1]);
        const c = try self.loadOp(allocator, code, ra_val, fp_spill_res);
        const rd = self.resultReg(result);
        if (isVector(self.func, result)) {
            if (laneKind(self.func, result) == .i32) {
                std.debug.assert(op == .add);
                if (@backingInt(rd) == @backingInt(c)) {
                    try code.append(allocator, encode.mlaVecI32(rd, a, b));
                } else {
                    // Allocation normally coalesces the destructive add result with its lhs
                    // accumulator. If pressure prevents that, preserve the exact unfused shape
                    // instead of relying on an assertion or adding scratch-register moves.
                    try code.append(allocator, encode.mulVecI32(rd, a, b));
                    try code.append(allocator, encode.addVecI32(rd, rd, c));
                }
                try storeResult(allocator, code, self, result, rd);
                return;
            }
            // `op == .sub` here only ever means `sub(c, mul)` (`fusesIntoNextArith` rejects
            // `sub(mul, c)` for a vector), so fmls's `Vd - Vn*Vm` is always the right shape.
            const accumulator = if (rd == c or (rd != a and rd != b)) rd else fp_move;
            if (accumulator != c) try code.append(allocator, encode.movVec(accumulator, c));
            try code.append(allocator, switch (op) {
                .add => encode.fmlaVec(accumulator, a, b),
                .sub => encode.fmlsVec(accumulator, a, b),
                else => unreachable, // the caller only routes .add/.sub here (see the switch above)
            });
            if (rd != accumulator) try code.append(allocator, encode.movVec(rd, accumulator));
            try storeResult(allocator, code, self, result, rd);
            return;
        }
        const d = isDouble(self.func, result);
        try code.append(allocator, switch (op) {
            .add => encode.fmadd(rd, a, b, c, d),
            .sub => if (lhs == mul_result) encode.fnmsub(rd, a, b, c, d) else encode.fmsub(rd, a, b, c, d),
            else => unreachable, // the caller only routes .add/.sub here (see the switch above)
        });
        try storeResult(allocator, code, self, result, rd);
    }

    /// Emit a fused shifted-register arithmetic operation. `fusesIntoNextShiftAdd` guarantees that the
    /// immediately preceding shift is single-use and its amount fits this instruction form.
    fn emitShiftAdd(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        result: Value,
        op: ir.function.BinOp,
        lhs: Value,
        rhs: Value,
        shift: ConstantShift,
        shift_result: Value,
    ) Error!void {
        const rn_val = if (lhs == shift_result) rhs else lhs;
        const rn = try self.loadOp(allocator, code, rn_val, spill_op[0]);
        const rm = try self.loadOp(allocator, code, shift.lhs, spill_op[1]);
        const rd = self.resultReg(result);
        const k: u6 = @intCast(shift.imm);
        const wide = isWide(self.func, result);
        const shift_type: encode.ShiftType = switch (shift.op) {
            .shl => .lsl,
            .shr => if (isSignedInt(self.func, shift.lhs)) .asr else .lsr,
            else => unreachable,
        };
        try code.append(allocator, switch (op) {
            .add => if (wide) encode.addShiftedType64(rd, rn, rm, k, shift_type) else encode.addShiftedType(rd, rn, rm, k, shift_type),
            .sub => if (wide) encode.subShiftedType64(rd, rn, rm, k, shift_type) else encode.subShiftedType(rd, rn, rm, k, shift_type),
            .bit_and => encode.andrShifted(rd, rn, rm, k, shift_type, wide),
            .bit_or => encode.orrShifted(rd, rn, rm, k, shift_type, wide),
            .bit_xor => encode.eorShifted(rd, rn, rm, k, shift_type, wide),
            else => unreachable,
        });
        try storeResult(allocator, code, self, result, rd);
    }

    fn binary(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        result: Value,
        op: ir.function.BinOp,
        lhs: Value,
        rhs: Value,
    ) Error!void {
        if (isVector(self.func, result)) {
            const rl = try self.loadOp(allocator, code, lhs, fp_spill_op[0]);
            const rr = try self.loadOp(allocator, code, rhs, fp_spill_op[1]);
            const rd = self.resultReg(result);
            if (isByteVector(self.func, result)) {
                try code.append(allocator, switch (op) {
                    .add => encode.addVecI8(rd, rl, rr),
                    .sub => encode.subVecI8(rd, rl, rr),
                    .bit_and => encode.andVec(rd, rl, rr),
                    .bit_or => encode.orrVec(rd, rl, rr),
                    .bit_xor => encode.eorVec(rd, rl, rr),
                    else => return error.Unsupported,
                });
                try storeResult(allocator, code, self, result, rd);
                return;
            }
            try code.append(allocator, switch (laneKind(self.func, result) orelse return error.Unsupported) {
                .f32 => switch (op) {
                    .add => encode.faddVec(rd, rl, rr),
                    .sub => encode.fsubVec(rd, rl, rr),
                    .mul => encode.fmulVec(rd, rl, rr),
                    .div => encode.fdivVec(rd, rl, rr),
                    else => return error.Unsupported,
                },
                .i32 => switch (op) {
                    .add => encode.addVecI32(rd, rl, rr),
                    .sub => encode.subVecI32(rd, rl, rr),
                    .mul => encode.mulVecI32(rd, rl, rr),
                    .bit_and => encode.andVec(rd, rl, rr),
                    .bit_or => encode.orrVec(rd, rl, rr),
                    .bit_xor => encode.eorVec(rd, rl, rr),
                    .shl => encode.ushlVecI32(rd, rl, rr),
                    else => return error.Unsupported,
                },
            });
            try storeResult(allocator, code, self, result, rd);
            return;
        }
        if (regClass(self.func, result) == .fpr) {
            const rl = try self.loadOp(allocator, code, lhs, fp_spill_op[0]);
            const rr = try self.loadOp(allocator, code, rhs, fp_spill_op[1]);
            const rd = self.resultReg(result);
            const kind = fkindOf(self.func, result, self.fp16);
            try code.append(allocator, switch (op) {
                .add => encode.fadd(rd, rl, rr, kind),
                .sub => encode.fsub(rd, rl, rr, kind),
                .mul => encode.fmul(rd, rl, rr, kind),
                .div => encode.fdiv(rd, rl, rr, kind),
                else => return error.Unsupported,
            });
            // In the emulation path an f16 op is done in the S (f32) form, then its result is rounded to
            // nearest-even half so the S register again holds an exact half value (correct per-op
            // IEEE f16 semantics, since the operands were already exact halves). fp mul/add fusion is
            // disabled for f16 in `fusesIntoNextArith`, so this rounds every op individually.
            // Native (fp16): the H-form op is already single-rounded to half, so no re-rounding.
            if (isHalf(self.func, result) and !self.fp16) try roundToHalf(allocator, code, rd);
            try storeResult(allocator, code, self, result, rd);
        } else {
            const rl = try self.loadOp(allocator, code, lhs, spill_op[0]);
            const rr = try self.loadOp(allocator, code, rhs, spill_op[1]);
            const rd = self.resultReg(result);
            try emitBinary(allocator, code, op, rd, rl, rr, isSignedInt(self.func, lhs), isWide(self.func, result));
            try storeResult(allocator, code, self, result, rd);
        }
    }

    /// Emit the flag-setting S-form of the arith at `if_idx-2` for the fused arith-branch (the
    /// caller has confirmed `fusesArithIntoBranch` at `if_idx`). Writes the arith's own result
    /// register (`resultReg`), so the Z flag it sets equals (result == 0), which the eq/ne `b.cc`
    /// the caller emits next tests. The register form emits `adds`/`subs`/`ands` (or their 64-bit
    /// `adds64`/`subs64`/`ands64` counterparts), the immediate form `addsImm`/`subsImm` (or
    /// `addsImm64`/`subsImm64`), imm gated to u12 by the predicate. The S-form width is selected by
    /// `isWide(self.func, result)`: a wide result emits the 64-bit S-form, whose Z flag is (result
    /// == 0) over all 64 bits, matching the surrounding icmp lowering's width-selected
    /// `encode.cmp`/`encode.cmp64`, so the two stay in agreement at every width. The operands are
    /// loaded fresh here: the arith's own materialization was skipped and nothing runs between it
    /// and this if, so they still hold their values, exactly as the fused compare-and-branch relies
    /// on. The S-form reads both operands before writing Rd, so Rd aliasing an operand (the natural
    /// in-place update) is correct.
    fn emitArithBranch(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        insts: []const ir.function.Inst,
        if_idx: usize,
    ) Error!void {
        const arith_inst = insts[if_idx - 2];
        const result = self.func.instResult(arith_inst).?;
        const rd = self.resultReg(result);
        const wide = isWide(self.func, result);
        switch (self.func.opcode(arith_inst)) {
            .arith => |a| {
                // A constant the allocator treats as an immediate has no register, so it must
                // take the same immediate form here. Preserve both add/sub and logical immediate
                // folds when the arithmetic operation is fused into this branch.
                if (addSubImmFold(self.func, a)) |f| {
                    const rl = try self.loadOp(allocator, code, f.base, spill_op[0]);
                    const add = (a.op == .add) == (f.imm >= 0);
                    const encoded = addSubImmediate(f.imm).?;
                    const imm = encoded.value;
                    const word = if (add)
                        (if (wide) encode.addsImm64(rd, rl, imm) else encode.addsImm(rd, rl, imm))
                    else
                        (if (wide) encode.subsImm64(rd, rl, imm) else encode.subsImm(rd, rl, imm));
                    try code.append(allocator, word | encoded.shift);
                    return;
                }
                if (logicalImmFold(self.func, a, result)) |f| {
                    const rl = try self.loadOp(allocator, code, f.base, spill_op[0]);
                    try code.append(allocator, encode.andsImm(rd, rl, @bitCast(f.imm), wide).?);
                    return;
                }
                const rl = try self.loadOp(allocator, code, a.lhs, spill_op[0]);
                const rr = try self.loadOp(allocator, code, a.rhs, spill_op[1]);
                try code.append(allocator, switch (a.op) {
                    .add => if (wide) encode.adds64(rd, rl, rr) else encode.adds(rd, rl, rr),
                    .sub => if (wide) encode.subs64(rd, rl, rr) else encode.subs(rd, rl, rr),
                    .bit_and => if (wide) encode.ands64(rd, rl, rr) else encode.ands(rd, rl, rr),
                    // fusesArithIntoBranch admits only add/sub/bit_and in the register form.
                    else => unreachable,
                });
            },
            .arith_imm => |a| {
                const rl = try self.loadOp(allocator, code, a.lhs, spill_op[0]);
                const imm: u12 = @intCast(a.imm); // gated to [0, 0xFFF] by fusesArithIntoBranch
                try code.append(allocator, switch (a.op) {
                    .add => if (wide) encode.addsImm64(rd, rl, imm) else encode.addsImm(rd, rl, imm),
                    .sub => if (wide) encode.subsImm64(rd, rl, imm) else encode.subsImm(rd, rl, imm),
                    // fusesArithIntoBranch admits only add/sub in the immediate form.
                    else => unreachable,
                });
            },
            // fusesArithIntoBranch requires an arith / arith_imm at if_idx-2.
            else => unreachable,
        }
    }

    /// The conditional branch an `if` reduces to after its SETUP has emitted the flag-setting compare
    /// (or arith S-form) or materialized the boolean. `cc` branches on a `Cond` (the fused
    /// compare-and-branch path), `reg` branches on a boolean register being non-zero (the plain path).
    /// The two layouts below emit either the not-inverted form (branch to THEN) or the inverted form
    /// (branch to ELSE) from this single descriptor.
    const IfBranch = union(enum) {
        cc: encode.Cond,
        reg: Reg, // take the THEN edge when the register is NON-zero (`cbnz`)
        reg_eqz: Reg, // take the THEN edge when the register is ZERO (`cbz`)
    };

    /// Emit a plain integer compare of `cmp`'s operands (`cmp rl, rr`, or `cmp rl, #imm` when the
    /// right operand folds to an immediate), setting the flags for a following `b.cc`.
    fn plainCompare(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), cmp: anytype) Error!void {
        const rl = try self.loadOp(allocator, code, cmp.lhs, spill_op[0]);
        // Compare at the operand width: a 32-bit cmp on an i64/ptr operand would only test the low 32
        // bits, mismeasuring values whose high bits differ.
        const wide = isWide(self.func, cmp.lhs);
        if (cmpFoldImm(self.func, cmp.rhs)) |imm| {
            try code.append(allocator, if (wide) encode.subsImm64(.zr, rl, imm) else encode.subsImm(.zr, rl, imm));
        } else {
            const rr = try self.loadOp(allocator, code, cmp.rhs, spill_op[1]);
            try code.append(allocator, if (wide) encode.cmp64(rl, rr) else encode.cmp(rl, rr));
        }
    }

    fn emitIf(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        fixups: *std.ArrayList(Fixup),
        cf: ir.function.If,
        insts: []const ir.function.Inst,
        if_idx: usize,
        next_block: ?Block,
        direct_fallthrough: bool,
    ) Error!void {
        // SETUP (shared by both layouts): emit the test that decides the branch and yield the branch
        // descriptor. Fused compare-and-branch: when the immediately-preceding instruction is a
        // single-use integer icmp that is exactly this if's condition (the SAME predicate the icmp case
        // used to skip its materialization), load the icmp's operands, set the flags with `cmp`, and
        // branch on the icmp's condition instead of materializing a boolean and re-testing it with
        // `cbnz`. condFor here mirrors the icmp lowering's cset condition, so the branch takes the
        // then-edge under exactly the same condition.
        var branch: IfBranch = undefined;
        var branch_wide = false;
        if (if_idx >= 1 and self.fuse_cmp_branch and fusesIntoNextIf(self.func, insts, if_idx - 1)) {
            const cmp = self.func.opcode(insts[if_idx - 1]).icmp;
            const cond = condFor(cmp.op, isSignedInt(self.func, cmp.lhs));
            // Arith-branch fold: when the arith at if_idx-2 is a single-use add/sub/and whose
            // result the icmp compares eq/ne against 0, emit its flag-setting S-form (which sets
            // Z = (result == 0)) instead of loading the icmp operands and doing a `cmp #0`. The
            // eq/ne `b.cc` below then branches on that Z flag. The SAME predicate skipped the
            // arith's own materialization, so it is emitted exactly once. Otherwise fall back to
            // the plain compare-and-branch (load the icmp operands, `cmp`).
            // An eq/ne comparison against constant 0 branches with `cbz`/`cbnz` on the tested
            // register directly, saving the `cmp #0`. The register width must
            // match the comparison, including pointer null tests.
            const eqz_op: ?Value = if (cmp.op == .eq or cmp.op == .ne) blk: {
                if (isConstZero(self.func, cmp.rhs)) break :blk cmp.lhs;
                if (isConstZero(self.func, cmp.lhs)) break :blk cmp.rhs;
                break :blk null;
            } else null;
            if (fusesArithIntoBranch(self.func, insts, if_idx, self.fuse_arith_branch and self.fuse_cmp_branch)) {
                // Arith-branch fold: when the arith at if_idx-2 is a single-use add/sub/and whose
                // result the icmp compares eq/ne against 0, emit its flag-setting S-form (which sets
                // Z = (result == 0)) instead of loading the icmp operands and doing a `cmp #0`. The
                // eq/ne `b.cc` below then branches on that Z flag. The SAME predicate skipped the
                // arith's own materialization, so it is emitted exactly once.
                try self.emitArithBranch(allocator, code, insts, if_idx);
                branch = .{ .cc = cond };
            } else if (eqz_op) |v| if (self.wide_zero_branch or !isWide(self.func, v)) {
                branch_wide = isWide(self.func, v);
                const r = try self.loadOp(allocator, code, v, spill_op[0]);
                branch = if (cmp.op == .ne) .{ .reg = r } else .{ .reg_eqz = r };
            } else {
                try self.plainCompare(allocator, code, cmp);
                branch = .{ .cc = cond };
            } else {
                try self.plainCompare(allocator, code, cmp);
                branch = .{ .cc = cond };
            }
        } else {
            const cond = try self.loadOp(allocator, code, cf.cond, spill_op[0]);
            branch = .{ .reg = cond };
        }

        // Layout selection. THEN and ELSE are the two successor blocks. NEXT is the block emitted right
        // after this one (or null at the last block). Whichever edge targets NEXT can fall through, so
        // its branch is elided. THEN is checked first, so a degenerate `if` with THEN == ELSE == NEXT
        // takes the THEN-fall-through layout (elides one branch, both edges still reach the same block).
        const then_target = cf.then.target;
        const else_target = cf.@"else".target;
        // Execute identical edge moves once if they preserve the branch condition.
        // Moves and spill traffic preserve NZCV. Register branches also require
        // the tested register to survive the shuffle.
        const matching_moves = switch (branch) {
            .cc => self.matchingEdgeMoves(cf.then, cf.@"else"),
            .reg, .reg_eqz => |reg| sets: {
                if (!branch_wide) break :sets null;
                const sets = self.matchingEdgeMoves(cf.then, cf.@"else") orelse break :sets null;
                break :sets if (edgeMovesPreserveReg(sets.lhs, reg)) sets else null;
            },
        };
        if (matching_moves) |sets| {
            try self.emitEdgeMoves(allocator, code, sets.lhs.pred, sets.lhs.succ);
            sets.lhs.consumed = true;
            sets.rhs.consumed = true;
        }
        const common_moves = matching_moves != null;
        const then_next = next_block != null and resolveTransparentTarget(self.func, self.alloc, then_target) == next_block.?;
        const else_next = next_block != null and resolveTransparentTarget(self.func, self.alloc, else_target) == next_block.?;

        if (then_next) {
            // A move on the taken edge may execute before a flag-based branch when allocation
            // proved its destination unused on the fallthrough edge. This turns a loop-edge
            // move block into one direct backedge without clobbering either outcome.
            if (direct_fallthrough and !common_moves and self.edgeMovesEmpty(cf.then)) if (self.speculatableEdgeMoves(cf.@"else")) |set| switch (branch) {
                .cc => |cond| {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .cond = encode.invertCond(cond) });
                    try code.append(allocator, encode.bcc(encode.invertCond(cond), 0));
                    return;
                },
                .reg => |reg| if (edgeMovesPreserveReg(set, reg)) {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, false, branch_wide));
                    return;
                },
                .reg_eqz => |reg| if (edgeMovesPreserveReg(set, reg)) {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, true, branch_wide));
                    return;
                },
            };
            // With no moves on the cold ELSE edge, branch there directly and let THEN fall through.
            // This removes the local label plus unconditional branch from the hot loop-header shape.
            if (direct_fallthrough and (common_moves or self.edgeMovesEmpty(cf.@"else"))) switch (branch) {
                .cc => |cond| {
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(else_target), .cond = encode.invertCond(cond) });
                    try code.append(allocator, encode.bcc(encode.invertCond(cond), 0));
                    if (!common_moves) try self.emitMoves(allocator, code, cf.then);
                    return;
                },
                .reg, .reg_eqz => |reg| {
                    const nonzero = branch == .reg_eqz;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(else_target), .test_reg = .{ .reg = reg, .nonzero = nonzero, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, nonzero, branch_wide));
                    if (!common_moves) try self.emitMoves(allocator, code, cf.then);
                    return;
                },
            };
            // THEN falls through. Keep the not-inverted branch to the then-label, emit the ELSE-moves +
            // `b ELSE` inline, then the THEN-moves last and FALL THROUGH to THEN (elide the trailing
            // `b THEN`). The conditional's forward displacement targets the then-label as before.
            const bcc_at = code.items.len;
            try code.append(allocator, switch (branch) {
                .cc => |cond| encode.bcc(cond, 0),
                .reg => |reg| encode.compareBranch(reg, 0, true, branch_wide),
                .reg_eqz => |reg| encode.compareBranch(reg, 0, false, branch_wide),
            });
            if (!common_moves) try self.emitMoves(allocator, code, cf.@"else"); // ELSE-moves on the else path
            try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(else_target) });
            try code.append(allocator, encode.b(0));
            const then_at = code.items.len;
            try fixups.append(allocator, switch (branch) {
                .cc => |cond| .{ .at = bcc_at, .target = 0, .word_target = then_at, .cond = cond },
                .reg => |reg| .{ .at = bcc_at, .target = 0, .word_target = then_at, .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } },
                .reg_eqz => |reg| .{ .at = bcc_at, .target = 0, .word_target = then_at, .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } },
            });
            if (!common_moves) try self.emitMoves(allocator, code, cf.then); // THEN-moves, then fall through to THEN
            return;
        }

        if (else_next) {
            if (direct_fallthrough and !common_moves and self.edgeMovesEmpty(cf.@"else")) if (self.speculatableEdgeMoves(cf.then)) |set| switch (branch) {
                .cc => |cond| {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .cond = cond });
                    try code.append(allocator, encode.bcc(cond, 0));
                    return;
                },
                .reg => |reg| if (edgeMovesPreserveReg(set, reg)) {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, true, branch_wide));
                    return;
                },
                .reg_eqz => |reg| if (edgeMovesPreserveReg(set, reg)) {
                    try self.emitSpeculatedEdgeMoves(allocator, code, set.pred, set.succ);
                    set.consumed = true;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(set.succ), .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, false, branch_wide));
                    return;
                },
            };
            // Symmetric move-free fast path: branch directly to THEN and let ELSE fall through.
            if (direct_fallthrough and (common_moves or self.edgeMovesEmpty(cf.then))) switch (branch) {
                .cc => |cond| {
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(then_target), .cond = cond });
                    try code.append(allocator, encode.bcc(cond, 0));
                    if (!common_moves) try self.emitMoves(allocator, code, cf.@"else");
                    return;
                },
                .reg, .reg_eqz => |reg| {
                    const nonzero = branch == .reg;
                    try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(then_target), .test_reg = .{ .reg = reg, .nonzero = nonzero, .wide = branch_wide } });
                    try code.append(allocator, encode.compareBranch(reg, 0, nonzero, branch_wide));
                    if (!common_moves) try self.emitMoves(allocator, code, cf.@"else");
                    return;
                },
            };
            // ELSE falls through. INVERT the branch so it targets the else-label when the ELSE edge is
            // taken (bcc on invertCond, or `cbz` for the boolean path), emit the THEN-moves + `b THEN`
            // inline (the not-taken path), then the ELSE-moves last and FALL THROUGH to ELSE. The
            // conditional's forward displacement targets the else-label.
            const bcc_at = code.items.len;
            try code.append(allocator, switch (branch) {
                .cc => |cond| encode.bcc(encode.invertCond(cond), 0),
                .reg => |reg| encode.compareBranch(reg, 0, false, branch_wide),
                .reg_eqz => |reg| encode.compareBranch(reg, 0, true, branch_wide),
            });
            if (!common_moves) try self.emitMoves(allocator, code, cf.then); // THEN-moves on the then (not-taken) path
            try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(then_target) });
            try code.append(allocator, encode.b(0));
            const else_at = code.items.len;
            try fixups.append(allocator, switch (branch) {
                .cc => |cond| .{ .at = bcc_at, .target = 0, .word_target = else_at, .cond = encode.invertCond(cond) },
                .reg => |reg| .{ .at = bcc_at, .target = 0, .word_target = else_at, .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } },
                .reg_eqz => |reg| .{ .at = bcc_at, .target = 0, .word_target = else_at, .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } },
            });
            if (!common_moves) try self.emitMoves(allocator, code, cf.@"else"); // ELSE-moves, then fall through to ELSE
            return;
        }

        // Neither edge is NEXT (or this is the last block): emit both branches as before.
        // Neither successor is physically next. A move-free taken edge can
        // still branch directly, avoiding a local conditional plus another B.
        if (direct_fallthrough and (common_moves or self.edgeMovesEmpty(cf.then))) {
            try fixups.append(allocator, switch (branch) {
                .cc => |cond| .{ .at = code.items.len, .target = @backingInt(then_target), .cond = cond },
                .reg => |reg| .{ .at = code.items.len, .target = @backingInt(then_target), .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } },
                .reg_eqz => |reg| .{ .at = code.items.len, .target = @backingInt(then_target), .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } },
            });
            try code.append(allocator, switch (branch) {
                .cc => |cond| encode.bcc(cond, 0),
                .reg => |reg| encode.compareBranch(reg, 0, true, branch_wide),
                .reg_eqz => |reg| encode.compareBranch(reg, 0, false, branch_wide),
            });
            if (!common_moves) try self.emitMoves(allocator, code, cf.@"else");
            try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(else_target) });
            try code.append(allocator, encode.b(0));
            return;
        }
        const bcc_at = code.items.len;
        try code.append(allocator, switch (branch) {
            .cc => |cond| encode.bcc(cond, 0),
            .reg => |reg| encode.compareBranch(reg, 0, true, branch_wide),
            .reg_eqz => |reg| encode.compareBranch(reg, 0, false, branch_wide),
        });
        if (!common_moves) try self.emitMoves(allocator, code, cf.@"else");
        try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(else_target) });
        try code.append(allocator, encode.b(0));
        const then_at = code.items.len;
        try fixups.append(allocator, switch (branch) {
            .cc => |cond| .{ .at = bcc_at, .target = 0, .word_target = then_at, .cond = cond },
            .reg => |reg| .{ .at = bcc_at, .target = 0, .word_target = then_at, .test_reg = .{ .reg = reg, .nonzero = true, .wide = branch_wide } },
            .reg_eqz => |reg| .{ .at = bcc_at, .target = 0, .word_target = then_at, .test_reg = .{ .reg = reg, .nonzero = false, .wide = branch_wide } },
        });
        if (!common_moves) try self.emitMoves(allocator, code, cf.then);
        try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(then_target) });
        try code.append(allocator, encode.b(0));
    }

    fn emitJump(
        self: Ctx,
        allocator: std.mem.Allocator,
        code: *std.ArrayList(u32),
        fixups: *std.ArrayList(Fixup),
        jump: ir.function.Jump,
        next_block: ?Block,
    ) Error!void {
        try self.emitMoves(allocator, code, jump);
        // A jump to the block emitted immediately after this one falls through: the edge-moves above
        // still run, but the `b` (and its fixup) is elided.
        if (next_block != null and jump.target == next_block.?) return;
        try fixups.append(allocator, .{ .at = code.items.len, .target = @backingInt(jump.target) });
        try code.append(allocator, encode.b(0));
    }

    /// Edge moves into the target's parameters (which are always in registers).
    /// GPR and FP register-resident arguments go through separate parallel moves.
    /// spilled arguments are reloaded straight into their parameter register.
    ///
    /// Two paths: an edge-move-driven allocation (the shared Wimmer path) replays the precomputed,
    /// already-ordered `edge_moves` for the current edge `self.block -> jump.target` op-by-op and
    /// derives nothing (the shared allocator resolved parameters AND live-through values, spills, and
    /// cycles). The DEFAULT path (`edge_move_driven == false`) keeps deriving block-parameter moves
    /// exactly as before, so its output is byte-identical when no allocation sets `edge_moves`.
    fn emitMoves(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), jump: ir.function.Jump) Error!void {
        if (self.alloc.edge_move_driven) {
            try self.emitEdgeMoves(allocator, code, self.block, jump.target);
            return;
        }
        const args = self.func.blockArgs(jump);
        const params = self.func.blockParams(jump.target);
        if (args.len != params.len) return error.Unsupported;

        var gpr_moves: std.ArrayList(Move) = .empty;
        defer gpr_moves.deinit(allocator);
        var fpr_moves: std.ArrayList(Move) = .empty;
        defer fpr_moves.deinit(allocator);
        for (args, params) |arg, param| {
            const dst = self.alloc.reg.get(param).?; // params are never split, so a whole-life register
            // A register-resident edge argument moves. A spilled one is reloaded below. The argument's
            // location is read at the current (terminator) position so a split argument uses its active
            // segment. With no splits this is exactly today's `reg`/`spill` reads.
            switch (self.locationAt(arg)) {
                .reg => |src| {
                    const m = Move{ .src = src, .dst = dst };
                    if (regClass(self.func, param) == .fpr) try fpr_moves.append(allocator, m) else try gpr_moves.append(allocator, m);
                },
                .slot => {}, // reloaded straight into its parameter register below
            }
        }
        try parallelMove(allocator, code, gpr_moves.items, encode.mov, scratch_move);
        // `movVec` copies the whole 128-bit register: correct for vector block
        // parameters, harmless (a few extra bits) for scalar floats.
        try parallelMove(allocator, code, fpr_moves.items, encode.movVec, fp_move);
        for (args, params) |arg, param| {
            switch (self.locationAt(arg)) {
                .slot => |slot| {
                    const pr = self.alloc.reg.get(param).?;
                    const off: u15 = @intCast(self.spill_base + slot * 16);
                    if (isVector(self.func, param)) {
                        try code.append(allocator, encode.ldrQ(pr, sp, off));
                    } else if (regClass(self.func, param) == .fpr) {
                        try code.append(allocator, encode.ldrFp(pr, sp, off, true));
                    } else {
                        try code.append(allocator, encode.ldrOff(pr, sp, off));
                    }
                },
                .reg => {}, // already handled by the parallel move above
            }
        }
    }

    fn edgeMovesEmpty(self: Ctx, jump: ir.function.Jump) bool {
        if (!self.alloc.edge_move_driven) return false;
        const set = self.findEdgeMoves(self.block, jump.target) orelse return true;
        return set.consumed or set.moves.len == 0;
    }

    fn speculatableEdgeMoves(self: Ctx, jump: ir.function.Jump) ?*EdgeMoveSet {
        const set = self.edgeOrForwardMoves(jump) orelse return null;
        if (set.consumed or set.moves.len == 0) return null;
        for (set.moves) |move| {
            if (!move.destination_free_other_edges or move.src != .reg or move.dst != .reg) return null;
        }
        return set;
    }

    fn edgeMovesPreserveReg(set: *const EdgeMoveSet, reg: Reg) bool {
        for (set.moves) |move| switch (move.dst) {
            .reg => |destination| if (destination == reg) return false,
            .slot => unreachable,
        };
        return true;
    }

    fn matchingEdgeMoves(self: Ctx, lhs: ir.function.Jump, rhs: ir.function.Jump) ?MatchingEdgeMoves {
        if (!self.alloc.edge_move_driven) return null;
        const lhs_set = self.edgeOrForwardMoves(lhs) orelse return null;
        const rhs_set = self.edgeOrForwardMoves(rhs) orelse return null;
        if (lhs_set.consumed or rhs_set.consumed or lhs_set.moves.len == 0 or lhs_set.moves.len != rhs_set.moves.len) return null;
        for (lhs_set.moves, rhs_set.moves) |a, b| {
            if (!std.meta.eql(a, b)) return null;
        }
        return .{ .lhs = lhs_set, .rhs = rhs_set };
    }

    /// Find moves on an edge or on the empty forwarding block inserted to split that edge.
    fn edgeOrForwardMoves(self: Ctx, jump: ir.function.Jump) ?*EdgeMoveSet {
        if (self.findEdgeMoves(self.block, jump.target)) |set| {
            if (set.moves.len != 0) return set;
        }
        if (self.func.blockParams(jump.target).len != 0 or self.func.blockInsts(jump.target).len != 0) return null;
        const forwarding = switch (self.func.terminator(jump.target) orelse return null) {
            .jump => |forwarding| forwarding,
            .ret => return null,
        };
        return self.findEdgeMoves(jump.target, forwarding.target);
    }

    /// Replay the precomputed, already-ordered edge moves for `pred -> succ` op-by-op. The shared
    /// allocator resolved the parallel move (sources read before overwrite, cycles broken and
    /// slot->slot shuffles routed through the class scratch), so each op is a primitive reg->reg
    /// (move), reg->slot (store), or slot->reg (load). An edge with no shuffle has no entry, so
    /// nothing is emitted for it. No reordering here would break that resolution.
    fn emitEdgeMoves(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), pred: Block, succ: Block) Error!void {
        const set = self.findEdgeMoves(pred, succ) orelse return;
        if (set.consumed) return;
        const edge_start = code.items.len;
        const all_gpr_sources_dead = allGprSourcesDead(set.moves);
        for (set.moves) |m| {
            const move_at = code.items.len;
            try self.emitEdgeMove(allocator, code, m);
            if (m.coalesce_result and m.class == 0 and move_at == edge_start and code.items.len == move_at + 1 and
                m.src == .reg and m.dst == .reg)
            {
                try self.coalescable_edge_moves.append(allocator, move_at);
            }
            if (all_gpr_sources_dead and m.source_dead and m.class == 0 and code.items.len == move_at + 1 and m.src == .reg and m.dst == .reg) {
                try self.dead_source_edge_moves.append(allocator, move_at);
            }
        }
    }

    /// Emit an edge's moves ahead of the branch that picks the edge. Their sources stay live on the
    /// other edge, so no producer may write the destination in place of its source.
    fn emitSpeculatedEdgeMoves(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), pred: Block, succ: Block) Error!void {
        const coalescable = self.coalescable_edge_moves.items.len;
        const dead_source = self.dead_source_edge_moves.items.len;
        try self.emitEdgeMoves(allocator, code, pred, succ);
        self.coalescable_edge_moves.shrinkRetainingCapacity(coalescable);
        self.dead_source_edge_moves.shrinkRetainingCapacity(dead_source);
    }

    /// The precomputed move set for the edge `pred -> succ`, or null when the edge needs no shuffle.
    fn findEdgeMoves(self: Ctx, pred: Block, succ: Block) ?*EdgeMoveSet {
        for (self.alloc.edge_moves) |*set| {
            if (set.pred == pred and set.succ == succ) return set;
        }
        return null;
    }

    /// Emit one ordered edge move as A64. The move width follows its class: a gpr move is a 64-bit
    /// `mov`/`ldr`/`str`, an fpr move copies the whole 128-bit register (`movVec`) and loads/stores
    /// the whole 16-byte slot (`ldrQ`/`strQ`) so both scalar floats and lane vectors round-trip
    /// intact. Slot offsets mirror the action/reload math (`spill_base + slot * 16`). A slot->slot op
    /// never appears (the shared ordering already expanded it through the class scratch), so it is a
    /// programmer error here.
    fn emitEdgeMove(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), m: EdgeMove) Error!void {
        std.debug.assert(m.class == 0 or m.class == 1);
        const fpr = m.class == 1;
        switch (m.src) {
            .reg => |sr| switch (m.dst) {
                .reg => |dr| {
                    if (@backingInt(sr) == @backingInt(dr)) return; // identity move
                    try code.append(allocator, if (fpr) encode.movVec(dr, sr) else encode.mov(dr, sr));
                },
                .slot => |ds| {
                    const off: u15 = @intCast(self.spill_base + ds * 16);
                    try code.append(allocator, if (fpr) encode.strQ(sr, sp, off) else encode.strOff(sr, sp, off));
                },
            },
            .slot => |ss| switch (m.dst) {
                .reg => |dr| {
                    const off: u15 = @intCast(self.spill_base + ss * 16);
                    try code.append(allocator, if (fpr) encode.ldrQ(dr, sp, off) else encode.ldrOff(dr, sp, off));
                },
                .slot => unreachable, // the shared ordering expands slot->slot through the class scratch
            },
        }
    }

    /// Move a call's arguments into their ABI locations (x0..x7 / v0..v7, or the outgoing stack area
    /// for the 9th+). Shared by `.call` and `.call_indirect`.
    ///
    /// Two paths. The DEFAULT (`edge_move_driven == false`, the native `allocate`) keeps the exact
    /// sequential per-argument emission, byte-identical to before this extraction: the native
    /// allocator never places one argument's source in another argument's destination ABI register, so
    /// a straight `mov x_idx, src` in argument order is safe. The edge-move-driven (shared Wimmer)
    /// path CANNOT assume that: the shared allocator's register choices can make an earlier argument's
    /// destination ABI register alias a later argument's still-unread source (a real permutation, e.g.
    /// a 3-cycle rotation), so the sequential moves would clobber. It emits the setup as a parallel
    /// move instead: (1) stack-passed stores first, while every source register is still intact.
    /// (2) The register-resident register arguments as a `parallelMove` into their ABI registers,
    /// breaking cycles through the reserved scratch (`scratch_move`/`fp_move`). (3) The slot-resident
    /// register arguments reloaded straight into their ABI register, after the permutation has read
    /// every source. A slot-sourced argument holds its value in memory, so it is never clobbered by an
    /// earlier move and is safe to reload last.
    fn emitCallArgs(self: Ctx, allocator: std.mem.Allocator, code: *std.ArrayList(u32), args: []const Value, sret: bool, is_variadic: bool, num_fixed: u32) Error!void {
        const locs = try allocator.alloc(ArgLoc, args.len);
        defer allocator.free(locs);
        computeCallArgLocs(self.func, args, locs, sret, self.abi, is_variadic, num_fixed);
        const apple_off = try allocator.alloc(u15, args.len);
        defer allocator.free(apple_off);
        if (self.abi == .apple) _ = computeAppleStackOffsets(self.func, args, locs, apple_off, is_variadic, num_fixed, sret);

        if (!self.alloc.edge_move_driven) {
            for (args, locs, 0..) |arg, loc, i| {
                // The hidden result pointer goes to `x8`, outside the x0-x7 pool.
                // Read its source (still intact, this runs before any x0-x7 move) and move it in.
                if (loc.sret_ptr) {
                    const src = try self.loadOp(allocator, code, arg, spill_op[0]);
                    try code.append(allocator, encode.mov(.x8, src));
                    continue;
                }
                const target: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(loc.idx))));
                if (loc.class == .fpr) {
                    const src = try self.loadOp(allocator, code, arg, fp_spill_op[0]);
                    if (argOnStack(loc)) {
                        if (self.abi != .apple) return error.Unsupported;
                        const off = apple_off[i];
                        if (isVector(self.func, arg) or isQuad(self.func, arg))
                            try code.append(allocator, encode.strQ(src, sp, off))
                        else
                            try code.append(allocator, encode.strFp(src, sp, off, isDouble(self.func, arg)));
                        continue;
                    }
                    // Copy the whole 128-bit register (`movVec`), so an f128 argument reaches the
                    // callee's v-register with all 16 bytes; a scalar float's unused high lane is
                    // harmless. Mirrors the block-edge fpr move, which is `movVec` for the same reason.
                    try code.append(allocator, encode.movVec(target, src));
                } else {
                    const src = try self.loadOp(allocator, code, arg, spill_op[0]);
                    if (!argOnStack(loc)) {
                        try code.append(allocator, encode.mov(target, src));
                    } else {
                        const off: u15 = if (self.abi == .apple) apple_off[i] else @intCast(8 * (loc.idx - 8));
                        if (self.abi == .apple)
                            try emitAppleGprStackStore(allocator, code, src, off, self.func, arg)
                        else
                            try code.append(allocator, encode.strOff(src, sp, off));
                    }
                }
            }
            return;
        }

        // Phase 1: the hidden result pointer to `x8` and stack-passed arguments
        // (idx >= 8) store first, both BEFORE the register permutation overwrites any ABI register
        // a store or the `x8` move still needs to read. `x8` is not an allocatable register, so no
        // value lives there and no later parallel move reads it as a source.
        for (args, locs, 0..) |arg, loc, i| {
            if (loc.sret_ptr) {
                const src = try self.loadOp(allocator, code, arg, spill_op[0]);
                try code.append(allocator, encode.mov(.x8, src));
                continue;
            }
            if (!argOnStack(loc)) continue;
            const off: u15 = if (self.abi == .apple) apple_off[i] else @intCast(8 * (loc.idx - 8));
            if (loc.class == .fpr) {
                if (self.abi != .apple) return error.Unsupported;
                const src = try self.loadOp(allocator, code, arg, fp_spill_op[0]);
                if (isVector(self.func, arg) or isQuad(self.func, arg))
                    try code.append(allocator, encode.strQ(src, sp, off))
                else
                    try code.append(allocator, encode.strFp(src, sp, off, isDouble(self.func, arg)));
            } else {
                const src = try self.loadOp(allocator, code, arg, spill_op[0]);
                if (self.abi == .apple)
                    try emitAppleGprStackStore(allocator, code, src, off, self.func, arg)
                else
                    try code.append(allocator, encode.strOff(src, sp, off));
            }
        }

        // Phase 2a: register-resident register arguments as a parallel move into their ABI registers.
        var gpr_moves: std.ArrayList(Move) = .empty;
        defer gpr_moves.deinit(allocator);
        var fpr_moves: std.ArrayList(Move) = .empty;
        defer fpr_moves.deinit(allocator);
        for (args, locs) |arg, loc| {
            if (loc.sret_ptr) continue; // already moved to x8 in phase 1
            if (argOnStack(loc)) continue;
            const target: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(loc.idx))));
            switch (self.locationAt(arg)) {
                .reg => |src| {
                    const m = Move{ .src = src, .dst = target };
                    if (loc.class == .fpr) try fpr_moves.append(allocator, m) else try gpr_moves.append(allocator, m);
                },
                .slot => {}, // reloaded in phase 2b
            }
        }
        try parallelMove(allocator, code, gpr_moves.items, encode.mov, scratch_move);
        // `movVec` copies the whole 128-bit register, matching the native sequential path so a float
        // argument round-trips identically whichever allocator placed it, and carrying an f128
        // argument's full 16 bytes (a scalar float's unused high lane is harmless). This mirrors the
        // block-edge fpr parallel move, which is `movVec` for exactly the same reason.
        try parallelMove(allocator, code, fpr_moves.items, encode.movVec, fp_move);

        // Phase 2b: slot-resident register arguments reload into their ABI register (the permutation
        // above has already read every source register, so overwriting one now is safe).
        for (args, locs) |arg, loc| {
            if (loc.sret_ptr) continue; // already moved to x8 in phase 1
            if (argOnStack(loc)) continue;
            const target: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(loc.idx))));
            switch (self.locationAt(arg)) {
                .slot => |slot| {
                    const off: u15 = @intCast(self.spill_base + slot * 16);
                    if (isVector(self.func, arg) or isQuad(self.func, arg)) {
                        try code.append(allocator, encode.ldrQ(target, sp, off)); // f128 reloads all 128 bits
                    } else if (loc.class == .fpr) {
                        try code.append(allocator, encode.ldrFp(target, sp, off, true));
                    } else {
                        try code.append(allocator, encode.ldrOff(target, sp, off));
                    }
                },
                .reg => {}, // handled by the parallel move above
            }
        }
    }
};

fn allGprSourcesDead(moves: []const EdgeMove) bool {
    for (moves) |move| {
        if (move.class == 0 and move.src == .reg and move.dst == .reg and !move.source_dead) return false;
    }
    return true;
}

/// Store `result` (held in `reg`) to its spill slot iff its location at its def position is a
/// slot. A value that stays in a register at its def emits nothing (a later split, if any, would
/// store at the split point). With no splits this is exactly today's spill-if-spilled behavior.
/// The AAPCS64 count of this variadic function's FIXED parameters that landed in argument registers:
/// integer/pointer params consume x-registers (cap 8), float/double params consume v-registers (cap
/// 8). `va_start` seeds `__gr_offs`/`__vr_offs` from these so the first `va_arg` reads the first
/// UNNAMED argument. The classification (`regClass`) is exactly the prologue's param-homing split.
const NamedRegCounts = struct { gp: u32, fp: u32 };
fn namedRegCounts(func: *const Function) NamedRegCounts {
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const n_fixed = @min(func.num_fixed_params, @as(u32, @intCast(eparams.len)));
    var gp: u32 = 0;
    var fp: u32 = 0;
    for (eparams[0..n_fixed]) |p| {
        if (regClass(func, p) == .fpr) fp += 1 else gp += 1;
    }
    return .{ .gp = @min(gp, 8), .fp = @min(fp, 8) };
}

fn storeResult(allocator: std.mem.Allocator, code: *std.ArrayList(u32), ctx: Ctx, result: Value, reg: Reg) Error!void {
    switch (ctx.locationAt(result)) {
        .reg => {},
        .slot => |slot| {
            const off: u15 = @intCast(ctx.spill_base + slot * 16);
            if (isVector(ctx.func, result) or isQuad(ctx.func, result)) {
                try code.append(allocator, encode.strQ(reg, sp, off)); // f128 stores all 128 bits
            } else if (regClass(ctx.func, result) == .fpr) {
                try code.append(allocator, encode.strFp(reg, sp, off, true));
            } else {
                try code.append(allocator, encode.strOff(reg, sp, off));
            }
        },
    }
}

/// Append `seg` to `value`'s segment list (growing the owned slice). Segments must be appended in
/// ascending `from` order by the caller, so a re-spill after a re-home lands at or after the re-home
/// position (asserted). Creates a single-element list if the value has none yet.
fn appendSegment(allocator: std.mem.Allocator, alloc: *Allocation, value: Value, seg: Segment) Error!void {
    const gop = try alloc.segments.getOrPut(allocator, value);
    if (!gop.found_existing) {
        const s = try allocator.alloc(Segment, 1);
        s[0] = seg;
        gop.value_ptr.* = s;
        return;
    }
    const old = gop.value_ptr.*;
    // Ascending-`from` is the representation invariant `locationAt` relies on (it scans until the
    // first segment past `pos`). A caller that appends out of order is a programmer error and would
    // silently miscompile, so assert it rather than trust it.
    std.debug.assert(seg.from >= old[old.len - 1].from);
    const grown = try allocator.alloc(Segment, old.len + 1);
    @memcpy(grown[0..old.len], old);
    grown[old.len] = seg;
    allocator.free(old);
    gop.value_ptr.* = grown;
}

/// The linearization of a function: positions, per-value liveness, and the extra split-liveness
/// data a live-range splitter needs. `use_positions` and `is_intra` are computed here but do not
/// yet influence any allocation decision (they are consumed by later splitting work).
const Liveness = struct {
    def_pos: []u32, // per value: position of its definition
    last_use: []u32, // per value: position of its last use (after extendLiveRanges)
    is_param: []bool, // per value: is a block parameter
    block_end: []u32, // per block: terminator position
    call_positions: std.ArrayList(u32),
    use_positions: [][]u32, // per value: ascending positions where the value is an OPERAND use
    //   (includes edge-argument uses, at the terminator position)
    is_intra: []bool, // per value: true iff the value can be split within one block:
    //   NOT a param, NEVER used as an edge argument, and every use is in its def block

    fn deinit(self: *Liveness, allocator: std.mem.Allocator) void {
        allocator.free(self.def_pos);
        allocator.free(self.last_use);
        allocator.free(self.is_param);
        allocator.free(self.block_end);
        self.call_positions.deinit(allocator);
        for (self.use_positions) |u| allocator.free(u);
        allocator.free(self.use_positions);
        allocator.free(self.is_intra);
    }
};

/// Assign each parameter/instruction/terminator a monotonically increasing position and record,
/// per value: its def position, its last use, whether it is a block parameter, the ascending list
/// of positions where it is used as an operand (including edge arguments at the terminator
/// position), and whether it is intra-block-splittable. Also records each block's terminator
/// position and every call position, then extends live ranges. This is exactly the linearization
/// `allocate` used to do inline, plus the split-liveness data (`use_positions`, `is_intra`).
fn linearize(allocator: std.mem.Allocator, func: *const Function, fold: *const addrfold.Analysis) Error!Liveness {
    const nval = func.valueCount();
    const nblocks = func.blockCount();

    const def_pos = try allocator.alloc(u32, nval);
    errdefer allocator.free(def_pos);
    const last_use = try allocator.alloc(u32, nval);
    errdefer allocator.free(last_use);
    const is_param = try allocator.alloc(bool, nval);
    errdefer allocator.free(is_param);
    const block_end = try allocator.alloc(u32, nblocks);
    errdefer allocator.free(block_end);
    const is_intra = try allocator.alloc(bool, nval);
    errdefer allocator.free(is_intra);

    // def_block is a scratch row (which block defined each value), used only to decide is_intra.
    const def_block = try allocator.alloc(u32, nval);
    defer allocator.free(def_block);

    @memset(def_pos, 0);
    @memset(is_param, false);
    for (last_use) |*l| l.* = 0;
    @memset(def_block, 0);
    // A value starts intra-splittable iff it is not a parameter. The walk below clears it on any
    // edge-argument use or any use outside its def block.
    for (is_intra, 0..) |*flag, i| flag.* = !is_param[i];

    // Positions at which a call clobbers caller-saved registers. AAPCS only preserves the
    // LOW 64 bits of the callee-saved FP registers v8..v15 across a call, so a 128-bit SIMD
    // `<4 x f32>` held in one of them would lose its upper two lanes over a `bl`/`blr`. We
    // record every call position and force-spill any VECTOR interval that spans a call to the
    // stack (16-byte slots are fully preserved), keeping the widened (quad) FS correct when it
    // gathers through a sampler_fn / math_fn call.
    var call_positions = std.ArrayList(u32).empty;
    errdefer call_positions.deinit(allocator);

    // Per-value operand-use positions are gathered into temporary lists, then transferred into the
    // owned `use_positions` slices below.
    const use_lists = try allocator.alloc(std.ArrayList(u32), nval);
    defer allocator.free(use_lists);
    for (use_lists) |*u| u.* = .empty;
    errdefer for (use_lists) |*u| u.deinit(allocator);

    const Collector = struct {
        is_intra: []bool,
        def_block: []const u32,
        use_lists: []std.ArrayList(u32),
        allocator: std.mem.Allocator,
        last_use: []u32,
        pos: u32,
        bi: u32,
        err: ?Error = null,

        fn visit(self: *@This(), v: Value, is_edge_arg: bool) void {
            const vi = @backingInt(v);
            markUse(self.last_use, v, self.pos);
            if (is_edge_arg) {
                self.is_intra[vi] = false;
            } else if (self.def_block[vi] != self.bi) {
                self.is_intra[vi] = false;
            }
            self.use_lists[vi].append(self.allocator, self.pos) catch |e| {
                self.err = e;
            };
        }
    };

    var pos: u32 = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockParams(block)) |p| {
            def_pos[@backingInt(p)] = pos;
            last_use[@backingInt(p)] = pos;
            is_param[@backingInt(p)] = true;
            is_intra[@backingInt(p)] = false;
            def_block[@backingInt(p)] = @intCast(bi);
        }
        pos += 1;
        for (func.blockInsts(block)) |inst| {
            var col = Collector{
                .is_intra = is_intra,
                .def_block = def_block,
                .use_lists = use_lists,
                .allocator = allocator,
                .last_use = last_use,
                .pos = pos,
                .bi = @intCast(bi),
            };
            forEachOperand(func, inst, fold, &col, Collector.visit);
            if (col.err) |e| return e;
            if (func.instResult(inst)) |r| {
                def_pos[@backingInt(r)] = pos;
                def_block[@backingInt(r)] = @intCast(bi);
            }
            switch (func.opcode(inst)) {
                .call, .call_indirect => if (!isInlineCall(func, inst)) try call_positions.append(allocator, pos),
                else => {},
            }
            pos += 1;
        }
        block_end[bi] = pos;
        if (func.terminator(block)) |term| {
            var col = Collector{
                .is_intra = is_intra,
                .def_block = def_block,
                .use_lists = use_lists,
                .allocator = allocator,
                .last_use = last_use,
                .pos = pos,
                .bi = @intCast(bi),
            };
            forEachTermOperand(func, term, &col, Collector.visit);
            if (col.err) |e| return e;
        }
        pos += 1;
    }

    // Liveness: a value live-out of a block stays live to that block's end. A loop back-edge makes
    // the header's live-in flow into the body's live-out, extending loop-carried values across the
    // body so their registers are not reused inside it.
    try extendLiveRanges(allocator, func, last_use, block_end, fold);

    // Transfer the temporary use lists into owned slices. Blocks were walked in order with
    // increasing positions, so each list is already ascending.
    const use_positions = try allocator.alloc([]u32, nval);
    errdefer allocator.free(use_positions);
    var converted: usize = 0;
    errdefer for (use_positions[0..converted]) |u| allocator.free(u);
    for (use_lists, 0..) |*u, idx| {
        use_positions[idx] = try u.toOwnedSlice(allocator);
        converted = idx + 1;
    }

    return .{
        .def_pos = def_pos,
        .last_use = last_use,
        .is_param = is_param,
        .block_end = block_end,
        .call_positions = call_positions,
        .use_positions = use_positions,
        .is_intra = is_intra,
    };
}

/// Return the first element of ascending `uses` that is strictly greater than `p`, else null.
fn nextUseAfter(uses: []const u32, p: u32) ?u32 {
    var lo: usize = 0;
    var hi: usize = uses.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (uses[mid] <= p) lo = mid + 1 else hi = mid;
    }
    return if (lo < uses.len) uses[lo] else null;
}

/// Linear-scan register allocation with spilling. Block parameters are pinned to
/// registers. Instruction results spill when the pool is exhausted.
// The backend context the shared Wimmer-Franz allocator threads through `classOf`/`useKind`. aarch64
// needs no extra state (its class/use decisions read only the function, passed separately), so this
// is a zero-field singleton whose address is a stable, non-owned `ctx` pointer.
const AArch64RegCtx = struct {};
const aarch64_reg_ctx: AArch64RegCtx = .{};

/// `RegDescription.classOf` for aarch64: a value lives in the gpr class (0) or the fpr class (1),
/// exactly as `regClass` decides (float/vector -> fpr, everything else -> gpr).
fn aarch64ClassOf(ctx: *const anyopaque, func: *const Function, v: Value) u16 {
    _ = ctx;
    return @backingInt(regClass(func, v));
}

/// `RegDescription.isNarrow` for aarch64: a value survives a clobber of a `narrow_preserved` register
/// (v8..v15) iff it is a SCALAR float. AAPCS64 preserves the low 64 bits of v8..v15 across a call, so
/// an f16/f32/f64 there is intact afterward and may stay register-resident across the call. A 128-bit
/// SIMD vector reports `.fpr` too but loses its upper half, so it is NOT narrow. A GPR value is not in
/// the fpr class at all, so it never meets a `narrow_preserved` register; report false for it.
fn aarch64IsNarrow(ctx: *const anyopaque, func: *const Function, v: Value) bool {
    _ = ctx;
    return regClass(func, v) == .fpr and !isVector(func, v);
}

/// `RegDescription.useKind` for aarch64: every operand needs a register (aarch64 cannot fold a spill
/// slot into an arithmetic operand). This is the conservative default. A backend that can read memory
/// operands relaxes specific opcodes. Unused parameters are the generic hook shape.
fn aarch64UseKind(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) wimmer.UseKind {
    _ = ctx;
    _ = func;
    _ = inst;
    _ = operand;
    return .must_have_register;
}

/// `RegDescription.copySource` for aarch64: report the source value when `v`'s defining instruction
/// is a PURE register copy of it, one the backend lowers to a bare `mov`/`fmov` that changes no bits.
/// The shared allocator uses this to place a copy destination on its source's register, which turns
/// the copy into a no-op the emission then elides. Only the EXACT plain-copy cases are safe:
///   - int -> int convert that is same width or narrowing. Its `mov` copies the whole 64-bit
///     register, so the destination keeps the source bits. A WIDENING int convert emits `sbfm`/
///     `ubfm`, which sign or zero extends, so it changes bits and is NOT a copy.
///   - float -> float convert between the SAME register view (f32 -> f32 or f64 -> f64) with neither
///     side an f16. Those emit a bare `fmov`. A convert that touches f16, or changes the single/
///     double view, emits `fcvt` (a real conversion). The f16 cases stay out under BOTH the native
///     and the emulated f16 mode, so this needs no `fp16` flag.
/// Every other case (a cross-class int <-> float convert, or any non-convert) returns null. The
/// unused `ctx` is the generic hook shape.
const PopcountFold = struct {
    source: Value,
};

fn popArith(func: *const Function, value: Value, op: ir.function.BinOp) ?ir.function.Arith {
    const inst = func.definingInst(value) orelse return null;
    const a = switch (func.opcode(inst)) {
        .arith => |a| a,
        else => return null,
    };
    return if (a.op == op) a else null;
}
fn popConst(func: *const Function, value: Value, k: i64) bool {
    const inst = func.definingInst(value) orelse return false;
    return func.opcode(inst) == .iconst and func.opcode(inst).iconst == k;
}
fn popImmediate(func: *const Function, value: Value, op: ir.function.BinOp, k: i64) ?Value {
    const a = popArith(func, value, op) orelse return null;
    if (popConst(func, a.rhs, k)) return a.lhs;
    if ((op == .mul or op == .bit_and) and popConst(func, a.lhs, k)) return a.rhs;
    return null;
}

/// Recognize the complete unsigned SWAR population-count expression. Dead-code
/// elimination preserves intermediates that also have independent users.
fn popcountFold(func: *const Function, result: Value) ?PopcountFold {
    const kind = func.types.type_kind(func.valueType(result));
    if (kind != .int or kind.int.signedness != .unsigned or (kind.int.bits != 32 and kind.int.bits != 64)) return null;
    const wide = kind.int.bits == 64;
    const product = popImmediate(func, result, .shr, if (wide) 56 else 24) orelse return null;
    const bytes = popImmediate(func, product, .mul, if (wide) 0x0101010101010101 else 0x01010101) orelse return null;
    const sum4 = popImmediate(func, bytes, .bit_and, if (wide) 0x0f0f0f0f0f0f0f0f else 0x0f0f0f0f) orelse return null;
    const a4 = popArith(func, sum4, .add) orelse return null;
    const pair4: [2]Value = if (popImmediate(func, a4.rhs, .shr, 4) == a4.lhs)
        .{ a4.lhs, a4.rhs }
    else if (popImmediate(func, a4.lhs, .shr, 4) == a4.rhs)
        .{ a4.rhs, a4.lhs }
    else
        return null;
    const sum2 = pair4[0];
    const a2 = popArith(func, sum2, .add) orelse return null;
    const left = popImmediate(func, a2.lhs, .bit_and, if (wide) 0x3333333333333333 else 0x33333333) orelse return null;
    const right = popImmediate(func, a2.rhs, .bit_and, if (wide) 0x3333333333333333 else 0x33333333) orelse return null;
    const pair2: [2]Value = if (popImmediate(func, right, .shr, 2) == left)
        .{ left, right }
    else if (popImmediate(func, left, .shr, 2) == right)
        .{ right, left }
    else
        return null;
    const difference = pair2[0];
    const sub = popArith(func, difference, .sub) orelse return null;
    const shift1 = popImmediate(func, sub.rhs, .bit_and, if (wide) 0x5555555555555555 else 0x55555555) orelse return null;
    if (popImmediate(func, shift1, .shr, 1) != sub.lhs) return null;
    const nodes = [12]Value{ result, product, bytes, sum4, pair4[1], sum2, a2.lhs, a2.rhs, pair2[1], difference, sub.rhs, shift1 };
    if (func.valueType(sub.lhs) != func.valueType(result)) return null;
    for (nodes) |node| if (func.valueType(node) != func.valueType(result)) return null;
    return .{ .source = sub.lhs };
}

const IndexedIntegerLoad = struct { base: Value, index: Value, scaled_u32: bool = false };

fn indexedIntegerAddress(func: *const Function, base: Value, index: Value, bits: u16) IndexedIntegerLoad {
    if (bits == 32) if (func.definingInst(index)) |inst| {
        if (wideningShiftAmount(func, inst) == 2 and func.opcode(inst) == .unary) {
            const source = func.opcode(inst).unary.value;
            if (intBitsOf(func, source) == 32) return .{ .base = base, .index = source, .scaled_u32 = true };
        }
    };
    return .{ .base = base, .index = index };
}

/// Omit the scaled value only if every use is an address folded into a load.
/// Independent uses keep its materialization, while each load still folds it.
fn isFoldedIndexedScale(func: *const Function, value: Value) bool {
    const uses = countUses(func, value);
    if (uses == 0) return false;
    var folded: usize = 0;
    for (0..func.blockCount()) |bi| for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
        const address = indexedIntegerLoad(func, inst) orelse continue;
        if (!address.scaled_u32) continue;
        const ptr = func.opcode(inst).load.ptr;
        const add = func.opcode(func.definingInst(ptr).?).arith;
        if (add.lhs == value or add.rhs == value) folded += 1;
    };
    return uses == folded;
}

/// Read an address sum directly in an integer load. Only a single-use address can disappear;
/// both original inputs are reported to allocation at the load itself.
fn hasImmediateAddress(func: *const Function, inst: ir.function.Inst) bool {
    var attrs = func.attributesOf(.{ .inst = inst });
    while (attrs.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "immediate-address")) return true,
        else => {},
    };
    return false;
}

fn indexedIntegerLoad(func: *const Function, inst: ir.function.Inst) ?IndexedIntegerLoad {
    const load = switch (func.opcode(inst)) {
        .load => |l| l,
        else => return null,
    };
    if (load.mask != null) return null;
    const result = func.instResult(inst) orelse return null;
    const ty = func.types.type_kind(func.valueType(result));
    if (ty != .int or !(ty.int.bits == 32 or ty.int.bits == 8)) return null;
    const producer = func.definingInst(load.ptr) orelse return null;
    const add = switch (func.opcode(producer)) {
        .arith => |a| a,
        else => return null,
    };
    if (add.op != .add or countUses(func, load.ptr) != 1 or addSubImmFold(func, add) != null) return null;
    // Existing shift/multiply fusion may omit an input of the address add.
    // Leave those combined arithmetic forms to their current producer rules.
    for ([_]Value{ add.lhs, add.rhs }) |operand| if (func.definingInst(operand)) |def| {
        if (constantShift(func, def) != null) return null;
        if (func.opcode(def) == .arith and func.opcode(def).arith.op == .mul) return null;
    };
    // The attribute list is the longest scan here, so it runs after the cheap checks.
    if (hasImmediateAddress(func, inst)) return null;
    if (func.types.type_kind(func.valueType(add.lhs)) == .ptr and func.types.type_kind(func.valueType(add.rhs)) == .int and intBitsOf(func, add.rhs) == 64)
        return indexedIntegerAddress(func, add.lhs, add.rhs, ty.int.bits);
    if (func.types.type_kind(func.valueType(add.rhs)) == .ptr and func.types.type_kind(func.valueType(add.lhs)) == .int and intBitsOf(func, add.lhs) == 64)
        return indexedIntegerAddress(func, add.rhs, add.lhs, ty.int.bits);
    return null;
}

fn isIndexedIntegerAddress(func: *const Function, value: Value) bool {
    if (func.types.type_kind(func.valueType(value)) != .ptr) return false;
    // `indexedIntegerLoad` accepts only an address read once, so the one reader must be the load.
    if (countUses(func, value) != 1) return false;
    const inst = soleUser(func, value) orelse return false;
    return func.opcode(inst) == .load and func.opcode(inst).load.ptr == value and indexedIntegerLoad(func, inst) != null;
}

fn wideningShiftAmount(func: *const Function, inst: ir.function.Inst) ?u6 {
    var attrs = func.attributesOf(.{ .inst = inst });
    while (attrs.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "widening-shift")) {
            return switch (c.value) {
                .int => |n| @intCast(n),
                else => null,
            };
        },
        else => {},
    };
    return null;
}

/// UBFIZ performs an unsigned widening conversion and constant left shift in
/// one instruction. Expose its original narrow operand before allocation, so
/// its lifetime and any independent users of the conversion remain correct.
fn lowerWideningShifts(allocator: std.mem.Allocator, func: *Function) Error!void {
    var changed = false;
    for (0..func.blockCount()) |bi| for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
        const shift = constantShift(func, inst) orelse continue;
        if (shift.op != .shl or shift.imm < 1 or shift.imm > 63) continue;
        const result = func.instResult(inst) orelse continue;
        const result_ty = func.types.type_kind(func.valueType(result));
        if (result_ty != .int or result_ty.int.bits != 64) continue;
        const cv_inst = func.definingInst(shift.lhs) orelse continue;
        const cv = switch (func.opcode(cv_inst)) {
            .convert => |c| c,
            else => continue,
        };
        const source_ty = func.types.type_kind(func.valueType(cv.value));
        if (source_ty != .int or source_ty.int.signedness != .unsigned) continue;
        const bits = source_ty.int.bits;
        if ((bits != 8 and bits != 16 and bits != 32) or bits + shift.imm > 64) continue;
        if (intBitsOf(func, shift.lhs) != 64) continue;
        func.opcodeMut(inst).* = .{ .unary = .{ .op = .reinterpret, .value = cv.value } };
        try func.addAttr(.{ .inst = inst }, .{ .custom = .{ .namespace = "vulcan.aarch64", .key = "widening-shift", .value = .{ .int = shift.imm } } });
        changed = true;
    };
    if (changed) _ = try @import("vulcan-opt").pass.run(allocator, func, &.{@import("vulcan-opt").dce.pass_def});
}

fn isPopcount(func: *const Function, inst: ir.function.Inst) bool {
    var attrs = func.attributesOf(.{ .inst = inst });
    while (attrs.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "popcount")) return true,
        else => {},
    };
    return false;
}

/// Lower the whole expression before allocation, so the source stays live to
/// CNT and dead software intermediates and mask constants consume no registers.
/// The tagged unary is private to this selector, like its structure-load tags.
fn lowerPopcounts(allocator: std.mem.Allocator, func: *Function) Error!void {
    var changed = false;
    for (0..func.blockCount()) |bi| for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
        const result = func.instResult(inst) orelse continue;
        const fold = popcountFold(func, result) orelse continue;
        func.opcodeMut(inst).* = .{ .unary = .{ .op = .reinterpret, .value = fold.source } };
        try func.addAttr(.{ .inst = inst }, .{ .custom = .{ .namespace = "vulcan.aarch64", .key = "popcount", .value = .{ .int = 1 } } });
        changed = true;
    };
    if (changed) _ = try @import("vulcan-opt").pass.run(allocator, func, &.{@import("vulcan-opt").dce.pass_def});
}

fn isSignedWordLoad(func: *const Function, inst: ir.function.Inst) bool {
    var attrs = func.attributesOf(.{ .inst = inst });
    while (attrs.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.aarch64") and std.mem.eql(u8, c.key, "sign-extend-word-load")) return true,
        else => {},
    };
    return false;
}

/// Give the allocator the widened result at the original memory operation.
/// The private load attribute preserves the original four-byte access width.
fn lowerSignedWordLoads(allocator: std.mem.Allocator, func: *Function, fold: *const addrfold.Analysis) Error!void {
    const opt = @import("vulcan-opt");
    const uses = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(uses);
    opt.dce.countUses(func, uses);
    var changed = false;
    for (0..func.blockCount()) |bi| for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
        const cv = switch (func.opcode(inst)) {
            .convert => |cv| cv,
            else => continue,
        };
        if (uses[@backingInt(cv.value)] != 1) continue;
        const result = func.instResult(inst).?;
        const src_type = func.types.type_kind(func.valueType(cv.value));
        const dst_type = func.types.type_kind(func.valueType(result));
        if (src_type != .int or src_type.int.bits != 32 or src_type.int.signedness != .signed or
            dst_type != .int or dst_type.int.bits != 64) continue;
        const load = func.definingInst(cv.value) orelse continue;
        const op = func.opcode(load);
        if (op != .load or op.load.@"volatile" or op.load.mask != null or func.isByteOrderTagged(load)) continue;
        const offset = fold.offOf(load);
        if (offset < 0 or offset > 16380 or @rem(offset, 4) != 0 or indexedIntegerLoad(func, load) != null) continue;
        try func.addAttr(.{ .inst = load }, .{ .custom = .{ .namespace = "vulcan.aarch64", .key = "sign-extend-word-load", .value = .{ .int = 1 } } });
        func.setValueType(cv.value, func.valueType(result));
        func.replaceAllUses(result, cv.value);
        changed = true;
    };
    if (changed) _ = try opt.pass.run(allocator, func, &.{opt.dce.pass_def});
}

/// Unsigned byte/halfword loads zero-extend to W, which also clears the upper
/// half of X. Unsigned word loads do the same. Widening can reuse that value.
/// Parameters and arithmetic results have no such narrow-width guarantee.
fn loadAlreadyExtended(func: *const Function, value: Value) bool {
    const inst = func.definingInst(value) orelse return false;
    if (func.opcode(inst) != .load) return false;
    const kind = func.types.type_kind(func.valueType(value));
    if (kind != .int or kind.int.signedness != .unsigned) return false;
    return switch (kind.int.bits) {
        8, 16, 32 => true,
        else => false,
    };
}

/// A signed byte or halfword load (`ldrsb`/`ldrsh` into a W register) already holds the value
/// sign extended to 32 bits, so widening it to at most 32 bits needs no extend instruction.
fn signedLoadFillsWord(func: *const Function, value: Value, dst_bits: u16) bool {
    if (dst_bits > 32) return false;
    const inst = func.definingInst(value) orelse return false;
    if (func.opcode(inst) != .load) return false;
    const kind = func.types.type_kind(func.valueType(value));
    return kind == .int and kind.int.signedness == .signed and (kind.int.bits == 8 or kind.int.bits == 16);
}

/// W-register arithmetic clears the upper half. Propagate that fact through block
/// parameters only when every incoming edge proves it; bounded recursion makes
/// cyclic forwarding and externally supplied parameters conservatively unknown.
fn integerAlreadyZeroExtended(func: *const Function, value: Value, depth: u8) bool {
    if (loadAlreadyExtended(func, value)) return true;
    if (depth == 0) return false;
    const ty = func.types.type_kind(func.valueType(value));
    if (ty != .int or ty.int.bits != 32 or ty.int.signedness != .unsigned) return false;
    if (func.definingInst(value)) |inst| return switch (func.opcode(inst)) {
        .iconst => true,
        .arith => |a| a.op != .mulh,
        .arith_imm => |a| a.op != .mulh,
        else => false,
    };
    const param = switch (func.values.items[@backingInt(value)].def) {
        .block_param => |p| p,
        else => return false,
    };
    if (@backingInt(param.block) == 0) return false;
    var incoming: usize = 0;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| switch (func.opcode(inst)) {
            .@"if" => |c| for ([_]ir.function.Jump{ c.then, c.@"else" }) |edge| {
                if (edge.target != param.block) continue;
                incoming += 1;
                const args = func.valueList(edge.args);
                if (param.index >= args.len or !integerAlreadyZeroExtended(func, args[param.index], depth - 1)) return false;
            },
            else => {},
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |edge| if (edge.target == param.block) {
                incoming += 1;
                const args = func.valueList(edge.args);
                if (param.index >= args.len or !integerAlreadyZeroExtended(func, args[param.index], depth - 1)) return false;
            },
            else => {},
        };
    }
    return incoming != 0;
}

fn aarch64CopySource(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    _ = ctx;
    const inst = func.definingInst(v) orelse return null;
    const cv = switch (func.opcode(inst)) {
        .convert => |c| c,
        .unary => |u| {
            // A reinterpret between two vectors of one size keeps the bits in their register.
            if (u.op != .reinterpret or !isVector(func, v) or !isVector(func, u.value)) return null;
            return if (typeSize(func, func.valueType(v)) == typeSize(func, func.valueType(u.value))) u.value else null;
        },
        else => return null,
    };
    const sc = regClass(func, cv.value);
    const dc = regClass(func, v);
    if (sc == .gpr and dc == .gpr) {
        // Same width or narrowing lowers to a full-register copy. Widening is
        // also a copy when the unsigned load has already cleared the high bits.
        const src_bits = intBitsOf(func, cv.value);
        const dst_bits = intBitsOf(func, v);
        if (dst_bits > src_bits and src_bits < 64 and !integerAlreadyZeroExtended(func, cv.value, 6) and !signedLoadFillsWord(func, cv.value, dst_bits)) return null;
        return cv.value;
    }
    if (sc == .fpr and dc == .fpr) {
        // The vector conversion emitter copies all 128 bits when lane widths
        // agree. Signedness-only conversions can therefore share a register.
        if (isVector(func, cv.value) and isVector(func, v)) {
            const source = func.types.type_kind(func.valueType(cv.value)).vector;
            const dest = func.types.type_kind(func.valueType(v)).vector;
            if (source.len != dest.len) return null;
            const sk = func.types.type_kind(source.elem);
            const dk = func.types.type_kind(dest.elem);
            if (source.elem == dest.elem or (sk == .int and dk == .int and sk.int.bits == dk.int.bits)) return cv.value;
            return null;
        }
        // Only a same-view SCALAR float copy (f32 -> f32 or f64 -> f64, no f16) is a bare `fmov`. Any
        // f16, or a single/double view change, is a real `fcvt` that changes bits. A 128-bit SIMD
        // vector also reports `.fpr`, and `fmov` would copy only its low 64 bits, so a vector operand
        // is never a whole-value copy here.
        if (isVector(func, cv.value) or isVector(func, v)) return null;
        if (isHalf(func, cv.value) or isHalf(func, v)) return null;
        if (isDouble(func, cv.value) != isDouble(func, v)) return null;
        return cv.value;
    }
    return null;
}

/// AArch64 scalar integer and NEON ALU instructions permit Rd to alias Rn. If the left operand dies
/// at the instruction, reusing its register keeps recurrence chains in place and avoids edge moves.
fn aarch64DestructiveSource(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    _ = ctx;
    const inst = func.definingInst(v) orelse return null;
    if (isVector(func, v)) {
        // Indexed SDOT updates its accumulator in place when the input dies here.
        if (func.dotLane(inst) != null) return func.valueList(func.opcode(inst).call.args)[0];
        const arith = switch (func.opcode(inst)) {
            .arith => |a| a,
            else => return null,
        };
        if (arith.op == .add and laneKind(func, v) == .f32) {
            if (func.definingInst(arith.lhs)) |producer| {
                if (func.opcode(producer) == .arith and func.opcode(producer).arith.op == .mul) return arith.rhs;
            }
        }
        return switch (laneKind(func, v) orelse return null) {
            .f32 => switch (arith.op) {
                .add, .sub, .mul, .div => arith.lhs,
                else => null,
            },
            .i32 => switch (arith.op) {
                .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl => arith.lhs,
                else => null,
            },
        };
    }
    if (regClass(func, v) == .fpr) {
        const a = switch (func.opcode(inst)) {
            .arith => |a| a,
            else => return null,
        };
        // Scalar FP instructions can overwrite a dead input just as NEON can.
        // Prefer the accumulator over the product of a potentially fused FMA,
        // avoiding a register copy on a loop-carried floating-point sum.
        if (a.op == .add or a.op == .sub) {
            if (func.definingInst(a.lhs)) |producer| {
                if (func.opcode(producer) == .arith and func.opcode(producer).arith.op == .mul)
                    return a.rhs;
            }
        }
        return switch (a.op) {
            .add, .sub, .mul, .div => a.lhs,
            else => null,
        };
    }
    if (regClass(func, v) != .gpr) return null;
    return switch (func.opcode(inst)) {
        .arith => |a| switch (a.op) {
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr => a.lhs,
            else => null,
        },
        .arith_imm => |a| switch (a.op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor, .shl, .shr => a.lhs,
            else => null,
        },
        else => null,
    };
}

/// Report the operands read by an instruction after AArch64 immediate folding. This keeps folded
/// constants out of live ranges, matching emission where they occupy instruction bits instead of a
/// register.
/// A multiply or shift that fuses into the next add or sub is emitted at that add or sub, so its
/// operands are read there. Keeping them live that one position longer is always safe, so a
/// shift is treated as fused even when the model leaves shift-add fusion off.
fn aarch64LateRead(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) bool {
    _ = ctx;
    _ = operand;
    const op = switch (func.opcode(inst)) {
        .arith => |a| a.op,
        else => return false,
    };
    if (op != .mul and op != .shl and op != .shr) return false;
    for (0..func.blockCount()) |bi| {
        const insts = func.blockInsts(@fromBackingInt(@intCast(bi)));
        const idx = std.mem.indexOfScalar(ir.function.Inst, insts, inst) orelse continue;
        return switch (op) {
            .mul => fusesIntoNextArith(func, insts, idx) or fusesIntegerMulIntoNextImmAdd(func, insts, idx),
            else => fusesIntoNextShiftAdd(func, insts, idx, true),
        };
    }
    return false;
}

fn aarch64FusedOperands(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, out: *[wimmer.max_fused_operands]Value) ?u8 {
    _ = ctx;
    switch (func.opcode(inst)) {
        .load => if (indexedIntegerLoad(func, inst)) |address| {
            out[0] = address.base;
            out[1] = address.index;
            return 2;
        },
        .arith => |arith| {
            const result = func.instResult(inst) orelse return null;
            if (isIndexedIntegerAddress(func, result)) return 0;
            if (addSubImmFold(func, arith)) |fold| {
                out[0] = fold.base;
                return 1;
            }
            if (bitfieldExtractFold(func, arith, result)) |fold| {
                out[0] = fold.base;
                return 1;
            }
            if (logicalImmFold(func, arith, result)) |fold| {
                out[0] = fold.base;
                return 1;
            }
            if (vectorShiftImmFold(func, arith, result)) |fold| {
                out[0] = fold.base;
                return 1;
            }
            if (shiftImmFold(func, arith, result)) |fold| {
                out[0] = fold.base;
                return 1;
            }
        },
        .icmp => |cmp| {
            if (cmpFoldImm(func, cmp.rhs) != null) {
                out[0] = cmp.lhs;
                return 1;
            }
        },
        .splat => {
            const result = func.instResult(inst) orelse return null;
            if (foldsAsVectorShiftImmSplat(func, result)) return 0;
        },
        else => {},
    }
    return null;
}

test "aarch64 allocation omits folded immediate operands" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const vec_t = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const bool_t = try func.types.intern(.bool);
    const block = try func.appendBlock();
    const value = try func.appendBlockParam(block, i32_t);
    const vector = try func.appendBlockParam(block, vec_t);
    const add_imm = try func.appendInst(block, i32_t, .{ .iconst = 12 });
    const added = try func.appendInst(block, i32_t, .{ .arith = .{ .op = .add, .lhs = value, .rhs = add_imm } });
    const mask = try func.appendInst(block, i32_t, .{ .iconst = 255 });
    const masked = try func.appendInst(block, i32_t, .{ .arith = .{ .op = .bit_and, .lhs = value, .rhs = mask } });
    const shift_imm = try func.appendInst(block, i32_t, .{ .iconst = 3 });
    const shifted = try func.appendInst(block, i32_t, .{ .arith = .{ .op = .shl, .lhs = value, .rhs = shift_imm } });
    const cmp_imm = try func.appendInst(block, i32_t, .{ .iconst = 17 });
    const compared = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = value, .rhs = cmp_imm } });
    const product = try func.appendInst(block, i32_t, .{ .arith = .{ .op = .mul, .lhs = added, .rhs = masked } });
    const vector_shift_imm = try func.appendInst(block, i32_t, .{ .iconst = 3 });
    const vector_count = try func.appendInst(block, vec_t, .{ .splat = .{ .scalar = vector_shift_imm } });
    const vector_shifted = try func.appendInst(block, vec_t, .{ .arith = .{ .op = .shl, .lhs = vector, .rhs = vector_count } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(product) });

    var operands: [wimmer.max_fused_operands]Value = undefined;
    for ([_]Value{ added, masked, shifted, compared }) |result| {
        const count = aarch64FusedOperands(&aarch64_reg_ctx, &func, func.definingInst(result).?, &operands).?;
        try std.testing.expectEqual(@as(u8, 1), count);
        try std.testing.expectEqual(value, operands[0]);
    }
    try std.testing.expect(aarch64FusedOperands(&aarch64_reg_ctx, &func, func.definingInst(product).?, &operands) == null);
    const vector_count_ops = aarch64FusedOperands(&aarch64_reg_ctx, &func, func.definingInst(vector_count).?, &operands).?;
    try std.testing.expectEqual(@as(u8, 0), vector_count_ops);
    const vector_shift_ops = aarch64FusedOperands(&aarch64_reg_ctx, &func, func.definingInst(vector_shifted).?, &operands).?;
    try std.testing.expectEqual(@as(u8, 1), vector_shift_ops);
    try std.testing.expectEqual(vector, operands[0]);
    try std.testing.expectEqual(vector, aarch64DestructiveSource(&aarch64_reg_ctx, &func, vector_shifted).?);
}

/// Build the per-function aarch64 `RegDescription` the shared Wimmer-Franz allocator consumes. The
/// physical-register INDEX numbering is the register's own enum integer value: gpr class index n
/// names x_n (x0..x30), fpr class index n names v_n (v0..v31), the two classes disambiguating the
/// shared 0..31 index space. This MIRRORS the existing `allocate`: the leaf/non-leaf pools match its
/// pool-building loop, entry params pin the ABI arg registers via `computeArgLocs`, and call sites
/// use `linearize`'s call positions so the numbering matches emission. This function builds only the
/// description. No allocation runs here. The caller owns the result and must `deinit` it.
///
/// Call-clobber approximation: class 1's per-call clobber lists ALL fp registers v0..v31, i.e. the
/// caller-saved fp regs PLUS the callee-saved v8..v15. The extra v8..v15 encodes the vector quirk
/// (a 128-bit vector in a callee-saved fp reg loses its upper half across a call, since AAPCS only
/// preserves the low 64 bits) without type info at description-build time. It over-clobbers scalar
/// floats slightly (a scalar float is also forced out of v8..v15 across a call). A later interval
/// builder may refine it to vector-only. Entry stack params (arg index >= 8) are NOT pre-colored
/// here (they arrive on the stack). The interval builder handles them.
pub fn aarch64RegDescription(allocator: std.mem.Allocator, func: *const Function) Error!wimmer.RegDescription {
    const leaf = isLeaf(func);

    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const plocs = try allocator.alloc(ArgLoc, eparams.len);
    defer allocator.free(plocs);
    computeArgLocs(func, eparams, plocs, func.sret);
    var n_gpr: usize = 0;
    var n_fpr: usize = 0;
    for (plocs) |l| {
        // The hidden result pointer rides in `x8`, not an x0-x7 argument register,
        // so it must NOT count against the used-argument-register tally that decides which unused
        // arg registers a leaf may add to its allocatable pool.
        if (l.sret_ptr) continue;
        if (l.class == .gpr) n_gpr += 1 else n_fpr += 1;
    }

    // Allocatable pools, mirroring `allocate`'s pool-building loop EXACTLY. GPR: caller-saved
    // temporaries and unused integer argument registers plus callee-saved x19..x28.
    // FPR: caller-saved v16..v23 + unused FP arg registers (leaf) or callee-saved v8..v15 (non-leaf).
    var gpr_alloc: std.ArrayList(u16) = .empty;
    errdefer gpr_alloc.deinit(allocator);
    var fpr_alloc: std.ArrayList(u16) = .empty;
    errdefer fpr_alloc.deinit(allocator);
    if (leaf) {
        for (9..13) |r| try gpr_alloc.append(allocator, @intCast(r));
        for (@min(n_gpr, 8)..8) |r| try gpr_alloc.append(allocator, @intCast(r));
        // ALSO offer the callee-saved registers x19..x28 to a leaf. A high-pressure leaf, for
        // example a loop that carries more live integer values than the caller-saved pool holds,
        // needs them (a loop back-edge makes every carried value a must-have-register edge move at
        // one position, so the class must have a register for each). The register pick breaks a tie
        // toward the LOWEST register number, so a low-pressure leaf still fills x9..x12 and the
        // unused argument registers first and never reaches x19..x28. It stays frame-free. Only a
        // leaf that actually uses one opens a frame and saves it (see the prologue/epilogue below).
        for (19..29) |r| try gpr_alloc.append(allocator, @intCast(r));
        for (16..24) |r| try fpr_alloc.append(allocator, @intCast(r));
        for (@min(n_fpr, 8)..8) |r| try fpr_alloc.append(allocator, @intCast(r));
    } else {
        // Offer caller-saved x0..x7 and x9..x12 to a non-leaf function. Fixed intervals reserve
        // live entry parameters and every call-clobber interval prevents a value from surviving a
        // call in these registers, so values that die before a call can use the whole caller-saved
        // bank safely. This is important after LICM hoists constants across a hot loop but not across
        // its trailing call. x13..x17 stay out:
        // they are the isel's fixed reload/immediate/move scratch (see their `const` definitions).
        for (0..8) |r| try gpr_alloc.append(allocator, @intCast(r)); // argument/result regs x0..x7
        for (9..13) |r| try gpr_alloc.append(allocator, @intCast(r)); // caller-saved temps x9..x12
        for (19..29) |r| try gpr_alloc.append(allocator, @intCast(r)); // callee-saved x19..x28
        for (8..16) |r| try fpr_alloc.append(allocator, @intCast(r)); // callee-saved v8..v15
        // ALSO offer the caller-saved temporaries v16..v23 to a non-leaf function, mirroring the
        // GPR widening above. Every call clobbers them, so the allocator can only place a value
        // there when it does NOT live across a call, same as x9..x12. Without them a non-leaf
        // function had only 8 FPRs versus 14 GPRs, and every aarch64 FPR operand is
        // `must_have_register` (no spill-slot folding), so a shader with several simultaneously
        // live float/vector temporaries at one program point (e.g. a loop header or merge point)
        // could exceed the pool and hit `spillCurrent`'s "too many live params" bail-out even
        // though the value class had headroom on real hardware. v24..v31 stay out: v26/v27 are the
        // isel's fixed scratch registers, and v24/v25/v28..v31 are simply not offered here.
        for (16..24) |r| try fpr_alloc.append(allocator, @intCast(r)); // caller-saved temps v16..v23
    }

    // Callee-saved sets: x19..x28 (gpr), v8..v15 (fpr).
    const gpr_cs = try allocator.alloc(u16, 10);
    errdefer allocator.free(gpr_cs);
    for (0..10) |i| gpr_cs[i] = @intCast(19 + i);
    const fpr_cs = try allocator.alloc(u16, 8);
    errdefer allocator.free(fpr_cs);
    for (0..8) |i| fpr_cs[i] = @intCast(8 + i);

    // Narrow-preserved fpr set: v8..v15. AAPCS64 preserves their low 64 bits across a call, so a
    // SCALAR float placed there survives (see `aarch64IsNarrow`). This lets the shared allocator keep
    // a scalar float register-resident across calls instead of forcing every call-crossing scalar out
    // of v8..v15, which had no legal home in the fpr class (nothing else survives a call) and drove
    // `spillCurrent` into its must-have-at-start bail-out. A 128-bit vector is not narrow and is still
    // clobbered, since a call destroys its upper half.
    const fpr_narrow = try allocator.alloc(u16, 8);
    errdefer allocator.free(fpr_narrow);
    for (0..8) |i| fpr_narrow[i] = @intCast(8 + i);

    const gpr_alloc_owned = try gpr_alloc.toOwnedSlice(allocator);
    errdefer allocator.free(gpr_alloc_owned);
    const fpr_alloc_owned = try fpr_alloc.toOwnedSlice(allocator);
    errdefer allocator.free(fpr_alloc_owned);

    const classes = try allocator.alloc(wimmer.RegClass, 2);
    errdefer allocator.free(classes);
    // aarch64 uses uniform 16-byte spill slots for both classes (see the existing spill/frame code).
    classes[0] = .{ .name = "gpr", .allocatable = gpr_alloc_owned, .callee_saved = gpr_cs, .slot_bytes = 16 };
    classes[1] = .{ .name = "fpr", .allocatable = fpr_alloc_owned, .callee_saved = fpr_cs, .slot_bytes = 16, .narrow_preserved = fpr_narrow };

    // Entry params: the first 8 gpr params pin x0..x7, the first 8 fp params pin v0..v7. Params with
    // arg index >= 8 arrive on the stack and are left for the interval builder.
    var ef: std.ArrayList(wimmer.FixedAssign) = .empty;
    errdefer ef.deinit(allocator);
    for (eparams, plocs) |p, l| {
        // The hidden result pointer arrives in `x8`, which is NOT allocatable, so it
        // gets no fixed assign. It is treated like a stack parameter (left for the interval builder,
        // homed from `x8` by the prologue), so the allocator is free to place it anywhere.
        if (l.sret_ptr) continue;
        if (l.idx < 8) {
            const class: u16 = if (l.class == .fpr) 1 else 0;
            try ef.append(allocator, .{ .value = p, .class = class, .reg = @intCast(l.idx) });
        }
    }
    const entry_fixed = try ef.toOwnedSlice(allocator);
    errdefer allocator.free(entry_fixed);

    // Call sites: one per call position, using `linearize`'s numbering so it matches emission. The
    // Wimmer path is fold-agnostic, so linearize under the empty analysis (no rerouting).
    var lin = try linearize(allocator, func, &empty_fold);
    defer lin.deinit(allocator);
    const call_sites = try allocator.alloc(wimmer.CallSite, lin.call_positions.items.len);
    var built: usize = 0;
    errdefer {
        for (call_sites[0..built]) |cs| {
            for (cs.clobbered) |cr| allocator.free(cr.regs);
            allocator.free(cs.clobbered);
        }
        allocator.free(call_sites);
    }
    for (lin.call_positions.items, 0..) |cpos, i| {
        // Class 0: the caller-saved gpr set x0..x17 (x18 is the reserved platform register, excluded).
        const gpr_clob = try allocator.alloc(u16, 18);
        errdefer allocator.free(gpr_clob);
        for (0..18) |j| gpr_clob[j] = @intCast(j);
        // Class 1: all fp registers v0..v31 (caller-saved fp regs plus the v8..v15 vector quirk).
        const fpr_clob = try allocator.alloc(u16, 32);
        errdefer allocator.free(fpr_clob);
        for (0..32) |j| fpr_clob[j] = @intCast(j);
        const clob = try allocator.alloc(wimmer.ClassRegs, 2);
        clob[0] = .{ .class = 0, .regs = gpr_clob };
        clob[1] = .{ .class = 1, .regs = fpr_clob };
        call_sites[i] = .{ .pos = cpos, .clobbered = clob };
        built = i + 1;
    }

    // Scratch registers reserved for parallel-move cycle breaking, indexed by class: gpr uses
    // `scratch_move` (x17), fpr uses `fp_move` (v27). These are the same regs the backend already
    // reserves for parallel moves, kept out of every pool.
    const scratch = try allocator.alloc(u16, 2);
    errdefer allocator.free(scratch);
    scratch[0] = @intCast(@backingInt(scratch_move));
    scratch[1] = @intCast(@backingInt(fp_move));

    // Second per-class scratch for breaking a parallel-move cycle that involves a spill slot (so
    // spill-slot coalescing commits on high-pressure functions instead of reverting). Reuses regs the
    // backend ALREADY reserves outside every pool and that carry no live value across an edge move:
    // `scratch_imm`/x16 for gpr, `fp_spill_res`/v26 for fpr. Distinct from the slot->slot scratch
    // (x17/v27), so a held cycle never blocks a slot-to-slot memory move. Reusing reserved regs keeps
    // every allocatable pool unchanged, so no existing codegen shifts.
    const scratch2 = try allocator.alloc(u16, 2);
    errdefer allocator.free(scratch2);
    scratch2[0] = @intCast(@backingInt(scratch_imm));
    scratch2[1] = @intCast(@backingInt(fp_spill_res));

    return .{
        .classes = classes,
        .classOf = aarch64ClassOf,
        .useKind = aarch64UseKind,
        .copySource = aarch64CopySource,
        .destructiveSource = aarch64DestructiveSource,
        .isNarrow = aarch64IsNarrow,
        .fusedOperands = aarch64FusedOperands,
        .lateRead = aarch64LateRead,
        .coalesce_block_params = true,
        .coalesce_spill_slots = true,
        .entry_fixed = entry_fixed,
        .call_sites = call_sites,
        .scratch = scratch,
        .scratch2 = scratch2,
        .ctx = &aarch64_reg_ctx,
    };
}

/// TEST-ONLY: the differential-harness entry into the SHARED Wimmer-Franz allocator. It runs the
/// same pipeline as the production `compileFunction` (split critical edges, `wimmer.allocate`,
/// `translateAllocation`, `emitFromAllocation`), but takes `func` by MUTABLE pointer and splits its
/// edges IN PLACE (no clone) with INERT `.{}` caps and no address folding, so a test can build two
/// identical functions and compare this against the production path. `compileFunction` is now the
/// SAME allocator, so there is no longer a separate native `allocate` to
/// differ from. This entry survives as the mutable-in-place, inert-caps compile the harness drives.
///
/// Scope: LEAF functions, including CROSS-BLOCK ones (loops, diamonds,
/// lifetime holes, critical edges), AND NON-LEAF functions too (the leaf-only gate is open):
/// `aarch64RegDescription`/`wimmer.allocate` are already non-leaf-capable (per-call clobber lists,
/// callee-saved pools), and `translateAllocation`'s remaining bridge gaps still bail
/// `error.Unsupported` for the non-leaf shapes they cannot yet express FAITHFULLY (never a silent
/// miscompile): a same-position intra-block action register hazard (gap #6), and the sequential
/// call-argument clobber (no parallel-move resolution at a call site yet). A whole-life entry
/// parameter placed off its ABI arg register (gap #5, the callee-saved param-across-a-call case)
/// IS now handled: the existing non-leaf prologue already emits `mov allocated_reg,
/// incoming_abi_reg`, so the bridge only needs to record the allocated register. A split or
/// slot-resident entry param (gap #4) IS now handled too: a whole-life spilled param is recorded
/// in `alloc.spill` like any other whole-spilled value, and a genuinely split param's first
/// segment is established from the incoming ABI argument by the emission param-setup loop.
///
/// Critical edges are split up front so the shared allocator's edge-move resolution has a block to
/// place its shuffle on, and the translated `edge_moves` drive emission.
///
/// Takes `func` by mutable pointer because `splitCriticalEdges` inserts forwarding blocks in place.
/// All downstream numbering (the RegDescription, the scan, and emission) runs on the SPLIT CFG. A
/// differential caller that must keep an unmutated reference builds two identical functions and
/// compiles one each way (see the cross-block tests).
pub fn compileFunctionWimmer(allocator: std.mem.Allocator, func: *Function) Error!Compiled {
    return compileFunctionWimmerAbi(allocator, func, .{});
}

/// Like `compileFunctionWimmer`, but with an explicit `caps` (only its `abi` field matters here).
/// A native-execution test that JIT-runs the result on the host passes the HOST calling convention,
/// so the compiled function reads its stack arguments the way the host caller passed them. The
/// default `.{}` is AAPCS64, which the differential (byte-comparison) callers use unchanged.
pub fn compileFunctionWimmerAbi(allocator: std.mem.Allocator, func: *Function, caps: ModelCaps) Error!Compiled {
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;
    if (caps.abi == .apple and usesQuadAbi(func)) return error.Unsupported;

    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls in place,
    // before any numbering is built, so the call clobbers and f128 argument placement are visible to
    // the register allocator. f128 DATA MOVEMENT stays native 128-bit Q traffic (an f128 fills a
    // whole Q register), emitted below unchanged; any f128 arith/compare/convert that slips through
    // is rejected per-op rather than miscompiled.
    _ = try ir.softfp.lower(allocator, func);
    try lowerPopcounts(allocator, func);
    try lowerWideningShifts(allocator, func);

    // Split critical edges FIRST (mutating `func`), before any numbering is built, so the resolver's
    // no-critical-edge precondition holds and the RegDescription/scan/emission all see one CFG.
    try ir.critical_edge.splitCriticalEdges(allocator, func);

    var use_scope = try UseScope.enter(allocator, func);
    defer use_scope.exit(allocator);

    var desc = try aarch64RegDescription(allocator, func);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, func, &desc);
    defer walloc.deinit(allocator);

    var alloc = try translateAllocation(allocator, func, &walloc);
    defer alloc.deinit(allocator);
    // The Wimmer differential path never folds addresses, so it emits through the empty analysis and
    // stays byte-identical to the pre-fold emission. `caps` carries only the calling convention (the
    // differential callers pass the default AAPCS64; a native-execution caller passes the host ABI).
    return emitBestFromAllocation(allocator, func, caps, &alloc, &empty_fold);
}

/// The aarch64 (uniform 16-byte) spill-slot index for a Wimmer per-class slot: GPR (class 0) slots
/// take `[0, gpr_slots)`, FPR (class 1) slots take `[gpr_slots, gpr_slots + fpr_slots)`. This keeps
/// every spilled value on a distinct slot, which is all the frame offset math needs.
fn aarch64Slot(class: u16, wimmer_slot: u32, gpr_slots: u32) u32 {
    return switch (class) {
        0 => wimmer_slot,
        1 => gpr_slots + wimmer_slot,
        else => unreachable,
    };
}

/// Translate a finished shared `wimmer.Allocation` into this backend's own `Allocation` so the
/// existing emission can consume it. A whole-life value (one segment) lands in the `reg`/`spill`
/// maps (so the prologue's direct `reg` reads and the callee-saved collection from
/// `walloc.used_callee_saved` see it directly). A genuinely split value lands in `segments`, which
/// `locationAt` resolves per position. Each intra-block segment transition becomes a drain action
/// (store / reload / register move). Entry params are required to be whole-life: a LEAF param must
/// stay in its ABI arg register (the leaf hint, since a leaf's prologue emits no param move). A
/// NON-LEAF param may land in any register (the non-leaf prologue always emits
/// `mov allocated_reg, incoming_abi_reg`, so an off-ABI whole-life placement, for example a value live
/// across a call parked in a callee-saved register, is realized by that move, Wimmer bridge gap
/// #5). A split or slot-resident entry param (gap #4) lands in `alloc.spill` (whole-life,
/// immediately spilled: the existing spilled-param prologue code already stores the incoming
/// argument straight into the slot, no param-specific handling needed) or `alloc.segments`
/// (genuinely split: the emission param-setup loop establishes `segments[0]` from the incoming
/// argument, then this function's normal per-transition drain actions realize every later re-home).
fn translateAllocation(allocator: std.mem.Allocator, func: *const Function, walloc: *const wimmer.Allocation) Error!Allocation {
    var alloc = Allocation{};
    errdefer alloc.deinit(allocator);
    const leaf = isLeaf(func);

    // The emission's pos-coupling assert reads `alloc.def_pos[value]`. Reuse the backend's own
    // `linearize` numbering, which is identical to the shared allocator's, so every def position
    // matches the `ctx.pos` the emission advances through. This path is fold-agnostic (empty analysis).
    var lin = try linearize(allocator, func, &empty_fold);
    defer lin.deinit(allocator);
    alloc.def_pos = try allocator.dupe(u32, lin.def_pos);

    std.debug.assert(walloc.slot_count_per_class.len == 2);
    const gpr_slots = walloc.slot_count_per_class[0];
    const fpr_slots = walloc.slot_count_per_class[1];
    alloc.spill_count = gpr_slots + fpr_slots;

    // Entry params of a leaf: each is pinned by the hint to its ABI arg register, so the prologue
    // needs no move. Collect them (and their ABI arg locations) to require exactly that shape below.
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const plocs = try allocator.alloc(ArgLoc, eparams.len);
    defer allocator.free(plocs);
    computeArgLocs(func, eparams, plocs, func.sret);

    var it = walloc.segments.iterator();
    while (it.next()) |e| {
        const value = e.key_ptr.*;
        const wsegs = e.value_ptr.*;
        std.debug.assert(wsegs.len > 0);
        const class: u16 = @backingInt(regClass(func, value)); // 0 gpr, 1 fpr, matching desc classes
        const param_loc = entryParamArgLoc(eparams, plocs, value);

        if (wsegs.len == 1) {
            switch (wsegs[0].loc) {
                .reg => |ri| {
                    // A LEAF entry param passed in an ABI arg register (idx < 8) gets NO prologue
                    // move: the incoming value already sits in its ABI register. The Wimmer register
                    // hint is only a PREFERENCE, so if the allocator placed a leaf's param anywhere
                    // other than its ABI arg register the prologue would leave the wrong value there.
                    // Guard it (this is a JIT path with release safety off, so bail rather than
                    // assert). A NON-LEAF param has no such requirement: `emitFromAllocation`'s
                    // entry-param loop always emits `mov allocated_reg, incoming_abi_reg` for a
                    // non-leaf (isel.zig ~676-681), so an off-ABI whole-life placement (gap #5, e.g.
                    // a value live across a call parked in a callee-saved register) is realized by
                    // that move. Just record the allocated register below.
                    // The hidden result pointer arrives in `x8` and the prologue
                    // ALWAYS moves it into its allocated register, so it may sit anywhere and the
                    // ABI-register guard below does not apply to it.
                    if (leaf) {
                        if (param_loc) |pl| {
                            if (!pl.sret_ptr and pl.idx < 8 and @as(usize, ri) != pl.idx) return error.Unsupported;
                        }
                    }
                    try alloc.reg.put(allocator, value, @fromBackingInt(@intCast(@as(u5, @intCast(ri)))));
                },
                // A whole-life, immediately-spilled entry param (gap #4, e.g. a param whose whole
                // range the allocator decided to keep in memory under pressure): the emission
                // param-setup loop's spilled-param branch already stores the incoming argument
                // (register or caller stack slot) straight into this slot for ANY value recorded
                // in `alloc.spill`, param or not, so recording it here is all this needs.
                .slot => |s| try alloc.spill.put(allocator, value, aarch64Slot(class, s, gpr_slots)),
            }
            continue;
        }

        // A genuinely split value: build the aarch64 segment list AND the per-transition actions.
        // Applies uniformly whether `value` is a param or not (gap #4): a split entry param's
        // `segments[0]` still needs establishing from the incoming ABI argument, but that is
        // emission's job (the per-instruction position it runs at does not exist yet here), so
        // `emitFromAllocation`'s param-setup loop does it by consulting `alloc.segments` directly.
        // Nothing between this `alloc` and the `put` can error (the fill loop and `translateLoc` are
        // infallible), so there is NO errdefer freeing `segs` here: on a `put` failure the explicit
        // catch below frees it, and after `put` succeeds `alloc.segments` OWNS it, so any later error
        // (an `actions.append` OOM. `translateTransition` itself is infallible) is freed exactly once
        // by the function-level `errdefer alloc.deinit`. An errdefer here would double-free that
        // owned slice.
        const segs = try allocator.alloc(Segment, wsegs.len);
        for (wsegs, 0..) |ws, i| {
            segs[i] = .{ .from = ws.from, .loc = translateLoc(ws.loc, class, gpr_slots) };
        }
        alloc.segments.put(allocator, value, segs) catch |err| {
            allocator.free(segs);
            return err;
        };
        // The intra-block re-home actions for these transitions are NOT derived here: the shared
        // allocator already emitted them into `walloc.actions`, ORDERED per same-position cluster into
        // a hazard-free parallel-move sequence. Consuming that list below (rather than
        // re-deriving raw per-transition actions and policing them) is what makes the same-position
        // drain always safe and lets the ad-hoc hazard detector retire.
    }

    // Consume the shared allocator's already-ordered intra-block actions. Each is one primitive
    // transfer at its position (`src -> dst` in the shared per-class `Location` space). Map both sides
    // into this backend's uniform-slot `Location` and turn it into the matching `SplitAction`. The
    // list is ascending by `at` with each same-position cluster in hazard-free order, so appending it
    // verbatim and draining in order never clobbers a live value (the retired `hasSamePosRegHazard`).
    // A cross-block location change is NOT here (it is an edge move, translated below). Only genuine
    // mid-block re-homes appear.
    for (walloc.actions) |wa| {
        std.debug.assert(wa.class == 0 or wa.class == 1);
        const src = translateLoc(wa.src, wa.class, gpr_slots);
        const dst = translateLoc(wa.dst, wa.class, gpr_slots);
        try alloc.actions.append(allocator, try translateTransition(wa.value, src, dst, wa.at));
    }

    // The same-position drain hazard (gap #6) and the call-argument clobber are both handled properly
    // now, so neither ad-hoc detector remains: the intra-block actions consumed above are already
    // parallel-move ordered by the shared allocator, and `emitFromAllocation`'s edge-move-driven call
    // lowering emits the argument setup as a parallel move (stack stores first, then a register
    // permutation through the reserved scratch, then slot reloads).

    // Callee-saved registers the shared allocation used, so the prologue saves them. This is empty
    // for a low-pressure leaf (which fills its caller-saved pool first and never reaches the
    // callee-saved registers) but populated for a high-pressure leaf that did use one, or any
    // non-leaf.
    for (walloc.used_callee_saved) |us| {
        const reg: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(us.reg))));
        if (us.class == 0) try alloc.saved_gpr.append(allocator, reg) else try alloc.saved_fpr.append(allocator, reg);
    }
    std.mem.sort(Reg, alloc.saved_gpr.items, {}, regLessThan);
    std.mem.sort(Reg, alloc.saved_fpr.items, {}, regLessThan);

    // Control-flow-edge moves: the shared allocator already ordered each edge's
    // moves into a valid parallel-move sequence, so translate each `wimmer.Location` into this
    // backend's `Location` (per-class slot -> uniform 16-byte slot) keyed by the (pred, succ) block
    // pair and hand the ordered list to emission verbatim. `edge_move_driven` makes emission replay
    // these instead of deriving block-param moves, so a Wimmer function whose values change location
    // across a block (or whose params spill) no longer bails.
    var edge_sets: std.ArrayList(EdgeMoveSet) = .empty;
    errdefer {
        for (edge_sets.items) |es| allocator.free(es.moves);
        edge_sets.deinit(allocator);
    }
    for (walloc.edge_moves) |wem| {
        const moves = try allocator.alloc(EdgeMove, wem.moves.len);
        errdefer allocator.free(moves);
        for (wem.moves, 0..) |wm, i| {
            std.debug.assert(wm.class == 0 or wm.class == 1);
            // `translateLoc` maps a per-class slot through `aarch64Slot` (gpr base 0, fpr base
            // `gpr_slots`), matching the segment/action translation, so both sides key the same frame.
            moves[i] = .{
                .src = translateLoc(wm.src, wm.class, gpr_slots),
                .dst = translateLoc(wm.dst, wm.class, gpr_slots),
                .class = wm.class,
                .coalesce_result = wm.coalesce_result,
                .source_dead = wm.source_dead,
                .destination_free_other_edges = wm.destination_free_other_edges,
            };
        }
        try edge_sets.append(allocator, .{ .pred = wem.pred, .succ = wem.succ, .moves = moves });
    }
    alloc.edge_moves = try edge_sets.toOwnedSlice(allocator);
    alloc.edge_move_driven = true;

    return alloc;
}

fn regLessThan(_: void, a: Reg, b: Reg) bool {
    return @backingInt(a) < @backingInt(b);
}

/// The ABI argument location of `v` if it is one of the entry block's parameters, else null.
/// `plocs` is `computeArgLocs(eparams)`, so `plocs[k]` describes `eparams[k]`.
fn entryParamArgLoc(eparams: []const Value, plocs: []const ArgLoc, v: Value) ?ArgLoc {
    for (eparams, plocs) |p, l| if (p == v) return l;
    return null;
}

/// Map a shared `wimmer.Location` to this backend's `Location`: a register index `n` names `x_n`
/// (gpr) or `v_n` (fpr) via the shared enum, and a per-class slot maps through `aarch64Slot`.
fn translateLoc(loc: wimmer.Location, class: u16, gpr_slots: u32) Location {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u5, @intCast(ri)))) },
        .slot => |s| .{ .slot = aarch64Slot(class, s, gpr_slots) },
    };
}

/// Build the drain action realizing `src -> dst` for `value` at `at`: register->slot is a `store`,
/// slot->register a `reload`, register->register a `move`, and slot->slot a `slot_to_slot` (Wimmer
/// bridge gap #7: `emitSplitAction` expands it into a reload-then-store pair through the class
/// scratch, so it never needs a value register of its own). Infallible, but kept `Error!` for symmetry
/// with the rest of the translation pipeline (every arm here always succeeds).
fn translateTransition(value: Value, src: Location, dst: Location, at: u32) Error!SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| SplitAction{ .at = at, .kind = .move, .value = value, .reg = dr, .move_from = sr },
            .slot => |ds| SplitAction{ .at = at, .kind = .store, .value = value, .reg = sr, .slot = ds },
        },
        .slot => |ss| switch (dst) {
            .reg => |dr| SplitAction{ .at = at, .kind = .reload, .value = value, .reg = dr, .slot = ss },
            .slot => |ds| SplitAction{ .at = at, .kind = .slot_to_slot, .value = value, .reg = .zr, .slot = ds, .move_from_slot = ss },
        },
    };
}

fn markUse(last_use: []u32, v: Value, pos: u32) void {
    if (pos > last_use[@backingInt(v)]) last_use[@backingInt(v)] = pos;
}

/// Visit every operand VALUE used by `inst`, calling `f(ctx, value, is_edge_arg)`. `is_edge_arg` is
/// true for values passed to a successor block (the `.@"if"` branch args), false for ordinary
/// operands. This is the single source of truth for "what does this instruction read".
fn forEachOperand(
    func: *const Function,
    inst: ir.function.Inst,
    fold: *const addrfold.Analysis,
    ctx: anytype,
    comptime f: fn (@TypeOf(ctx), Value, bool) void,
) void {
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            f(ctx, a.ptr, false);
            f(ctx, a.value, false);
            if (a.compare) |c| f(ctx, c, false);
        },
        // A barrier reads no Value operand.
        .iconst, .fconst, .fconst128, .alloca, .global_addr, .barrier => {},
        .arith => |a| {
            f(ctx, a.lhs, false);
            f(ctx, a.rhs, false);
        },
        .arith_imm => |a| f(ctx, a.lhs, false),
        .icmp => |c| {
            f(ctx, c.lhs, false);
            f(ctx, c.rhs, false);
        },
        .select => |s| {
            f(ctx, s.cond, false);
            f(ctx, s.then, false);
            f(ctx, s.@"else", false);
        },
        .extract => |e| f(ctx, e.aggregate, false),
        .convert => |cv| f(ctx, cv.value, false),
        .decode_low_float, .encode_low_float => |cv| f(ctx, cv.value, false),
        .dequantize_nvfp4, .quantize_nvfp4 => |cv| {
            f(ctx, cv.value, false);
            f(ctx, cv.block_scale, false);
            f(ctx, cv.global_scale, false);
        },
        .unary => |u| f(ctx, u.value, false),
        // A folded load/store attributes its POINTER use to the fold BASE (the add's lhs), not the
        // raw ptr, so the base's live range reaches the mem op (including cross-block) and the dead
        // add's own result gets no use. `baseOf` returns the raw ptr when unfolded, so the
        // non-folding case is byte-identical.
        .load => if (indexedIntegerLoad(func, inst)) |address| {
            f(ctx, address.base, false);
            f(ctx, address.index, false);
        } else f(ctx, fold.baseOf(func, inst), false),
        .store => |st| {
            f(ctx, st.value, false);
            f(ctx, fold.baseOf(func, inst), false);
        },
        .prefetch => |pf| f(ctx, pf.ptr, false),
        // Not yet expanded by this backend, but still visited here so
        // regalloc sees `list` as a use ahead of that.
        .va_start => |vs| f(ctx, vs.list, false),
        .va_arg => |va| f(ctx, va.list, false),
        .va_end => |ve| f(ctx, ve.list, false),
        .dot => |d| {
            f(ctx, d.acc, false);
            f(ctx, d.a, false);
            f(ctx, d.b, false);
        },
        // A native add/XOR reduction or splat reaches the allocator as `.reduce`/`.splat` (see the
        // isel arms below), so this walk is load-bearing for them, matching `dot`'s walk above. The
        // other reduce ops are still expanded away before isel runs and never reach here.
        .reduce => |red| f(ctx, red.vector, false),
        .splat => |spv| f(ctx, spv.scalar, false),
        .matmul => |mmv| {
            f(ctx, mmv.a, false);
            f(ctx, mmv.b, false);
            f(ctx, mmv.c, false);
        },
        .struct_new => |sn| for (func.valueList(sn.fields)) |fld| f(ctx, fld, false),
        .call => |c| {
            for (func.valueList(c.args)) |a| f(ctx, a, false);
            if (c.ret_dest) |rd| f(ctx, rd, false); // the register-return dest, read post-call
        },
        .call_indirect => |c| {
            f(ctx, c.target, false);
            for (func.valueList(c.args)) |a| f(ctx, a, false);
            if (c.ret_dest) |rd| f(ctx, rd, false); // the register-return dest, read post-call
        },
        .@"if" => |cf| {
            f(ctx, cf.cond, false);
            for (func.blockArgs(cf.then)) |a| f(ctx, a, true);
            for (func.blockArgs(cf.@"else")) |a| f(ctx, a, true);
        },
    }
}

/// Visit every operand VALUE used by a terminator, calling `f(ctx, value, is_edge_arg)`. The
/// `.jump` arguments are edge args. The `.ret` value is an ordinary operand. Terminator analogue of
/// `forEachOperand`.
fn forEachTermOperand(
    func: *const Function,
    term: Terminator,
    ctx: anytype,
    comptime f: fn (@TypeOf(ctx), Value, bool) void,
) void {
    switch (term) {
        .ret => |r| for (r.slice()) |vv| f(ctx, vv, false),
        .jump => |j| for (func.blockArgs(j)) |a| f(ctx, a, true),
    }
}

const MarkCtx = struct { last_use: []u32, pos: u32 };

fn markOperand(ctx: MarkCtx, v: Value, is_edge_arg: bool) void {
    _ = is_edge_arg;
    markUse(ctx.last_use, v, ctx.pos);
}

/// Thin wrapper over `forEachOperand` that only extends `last_use`. Kept so callers that need
/// nothing but the last-use marking read clearly.
fn forEachUse(func: *const Function, inst: ir.function.Inst, fold: *const addrfold.Analysis, last_use: []u32, pos: u32) void {
    forEachOperand(func, inst, fold, MarkCtx{ .last_use = last_use, .pos = pos }, markOperand);
}

fn forEachTermUse(func: *const Function, term: Terminator, last_use: []u32, pos: u32) void {
    forEachTermOperand(func, term, MarkCtx{ .last_use = last_use, .pos = pos }, markOperand);
}

/// Whether the integer `icmp` at `insts[idx]` fuses into an immediately-following
/// `@"if"` whose condition it is and whose only use it is. When it fuses, the icmp
/// materialization (`cmp; cset`) is skipped and the if emits a fused `cmp; b.cc` on
/// the icmp's operands (see `emitIf`). This is the ONE eligibility predicate shared by
/// the icmp-skip and the fused emitIf, so they never disagree (no dangling or doubled
/// compare). It is gated to integer operands (the gpr compare path). Float and vector
/// compares keep the current materialize-then-test path. The immediately-preceding +
/// single-use conditions make skipping the boolean register-safe: nothing runs between
/// the icmp and the if, so the icmp's operand registers still hold their values at the
/// if, and no other reader needs the boolean.
///
/// This predicate itself carries no model gate. Both call sites (the icmp-skip in
/// `emitFromAllocation` and the fused branch in `Ctx.emitIf`) additionally require
/// `caps.fuse_cmp_branch` (threaded onto `Ctx` as `fuse_cmp_branch`) before honoring it, so a
/// model with the fold disabled falls back to the materialize-then-test path.
fn fusesIntoNextIf(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const cmp = switch (func.opcode(insts[idx])) {
        .icmp => |c| c,
        else => return false,
    };
    // Integer operands only (the else branch of the icmp lowering). isVector and the
    // fpr class both route float/vector compares elsewhere, so require the gpr path.
    if (isVector(func, cmp.lhs) or regClass(func, cmp.lhs) != .gpr) return false;
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the if
    const cf = switch (func.opcode(insts[idx + 1])) {
        .@"if" => |c| c,
        else => return false,
    };
    const result = func.instResult(insts[idx]) orelse return false;
    if (cf.cond != result) return false; // the if must test exactly this icmp's result
    // Single-use: the boolean is read only by this if's condition. Since the icmp
    // immediately precedes the if and equals cf.cond, a total use-count of exactly 1
    // means the if's cond is the sole use, so skipping the boolean harms nothing.
    return countUses(func, result) == 1;
}

/// The integer compare whose flags an ensuing scalar select can consume. Plain arithmetic between
/// them preserves NZCV on AArch64, so an abs-shaped `icmp; sub; select` needs no boolean round trip.
fn fusedCmpForSelect(func: *const Function, insts: []const ir.function.Inst, select_idx: usize) ?ir.function.Compare {
    const select = switch (func.opcode(insts[select_idx])) {
        .select => |value| value,
        else => return null,
    };
    if (isVector(func, select.then)) return null;
    const cmp_inst = func.definingInst(select.cond) orelse return null;
    var idx = select_idx;
    while (idx > 0) {
        idx -= 1;
        if (insts[idx] == cmp_inst) break;
        switch (func.opcode(insts[idx])) {
            .iconst, .arith, .arith_imm, .convert => {},
            else => return null,
        }
    } else return null;
    const cmp = switch (func.opcode(cmp_inst)) {
        .icmp => |value| value,
        else => return null,
    };
    if (isVector(func, cmp.lhs) or regClass(func, cmp.lhs) != .gpr) return null;
    if (countUses(func, select.cond) != 1) return null;
    return cmp;
}

/// Match `x < 0 ? 0 - x : x`. The compare flags can feed CNEG directly, so the separate negate
/// result is not needed when it has no other use.
fn cnegSelectValue(func: *const Function, select: ir.function.Select, cmp: ir.function.Compare) ?Value {
    if (cmp.op != .lt or !isSignedInt(func, cmp.lhs) or !isConstZero(func, cmp.rhs)) return null;
    if (select.@"else" != cmp.lhs) return null;
    const neg_inst = func.definingInst(select.then) orelse return null;
    const neg = switch (func.opcode(neg_inst)) {
        .arith => |arith| arith,
        else => return null,
    };
    if (neg.op != .sub or !isConstZero(func, neg.lhs) or neg.rhs != cmp.lhs) return null;
    if (countUses(func, select.then) != 1) return null;
    return cmp.lhs;
}

fn machinePrefersCneg(model: peephole.MachineModel, wide: bool) bool {
    const baseline = [_]u32{
        if (wide) encode.sub64(.x1, .zr, .x0) else encode.sub(.x1, .zr, .x0),
        encode.csel(.x2, .x1, .x0, .lt) | (if (wide) @as(u32, 1) << 31 else 0),
    };
    const candidate = [_]u32{encode.cneg(.x2, .x0, .lt, wide)};
    return peephole.scoreWords(&candidate, model).accepts(peephole.scoreWords(&baseline, model));
}

fn cnegProducerForLaterSelect(func: *const Function, insts: []const ir.function.Inst, producer_idx: usize, model: peephole.MachineModel) bool {
    const result = func.instResult(insts[producer_idx]) orelse return false;
    var idx = producer_idx + 1;
    while (idx < insts.len) : (idx += 1) {
        switch (func.opcode(insts[idx])) {
            .arith, .arith_imm, .icmp => continue,
            .select => |select| {
                if (select.then != result) return false;
                const cmp = fusedCmpForSelect(func, insts, idx) orelse return false;
                return cnegSelectValue(func, select, cmp) != null and machinePrefersCneg(model, isWide(func, result));
            },
            else => return false,
        }
    }
    return false;
}

fn cnegZeroForLaterSelect(func: *const Function, insts: []const ir.function.Inst, zero: Value, model: peephole.MachineModel) bool {
    if (!isConstZero(func, zero)) return false;
    for (insts, 0..) |inst, idx| {
        const select = switch (func.opcode(inst)) {
            .select => |value| value,
            else => continue,
        };
        const cmp = fusedCmpForSelect(func, insts, idx) orelse continue;
        const value = cnegSelectValue(func, select, cmp) orelse continue;
        const neg_inst = func.definingInst(select.then).?;
        const neg = func.opcode(neg_inst).arith;
        const compare_use = cmp.rhs == zero;
        const negate_use = neg.lhs == zero;
        const expected_uses = @as(u32, @intFromBool(compare_use)) + @as(u32, @intFromBool(negate_use));
        if (expected_uses != 0 and countUses(func, zero) == expected_uses)
            return machinePrefersCneg(model, isWide(func, value));
    }
    return false;
}

const ParitySelect = struct {
    value: Value,
    increment: Value,
    decrement: Value,
    masked: Value,
};

/// Match `(x & 1) != 0 ? x + 1 : x - 1`. TST supplies the condition flags and CSINC selects the
/// decrement for even values or increments x for odd values.
fn paritySelect(func: *const Function, select: ir.function.Select, cmp: ir.function.Compare) ?ParitySelect {
    if (cmp.op != .ne or !isConstZero(func, cmp.rhs)) return null;
    const value = parityMaskValue(func, cmp.lhs) orelse return null;
    if (countUses(func, cmp.lhs) != 1) return null;

    if (!parityIncrementOf(func, select.then, value) or !parityDecrementOf(func, select.@"else", value)) return null;
    if (countUses(func, select.then) != 1 or countUses(func, select.@"else") != 1) return null;
    return .{ .value = value, .increment = select.then, .decrement = select.@"else", .masked = cmp.lhs };
}

fn parityMaskValue(func: *const Function, result: Value) ?Value {
    const inst = func.definingInst(result) orelse return null;
    return switch (func.opcode(inst)) {
        .arith => |arith| if (arith.op == .bit_and)
            (if (isConstOne(func, arith.rhs)) arith.lhs else if (isConstOne(func, arith.lhs)) arith.rhs else null)
        else
            null,
        .arith_imm => |arith| if (arith.op == .bit_and and arith.imm == 1) arith.lhs else null,
        else => null,
    };
}

fn parityIncrementOf(func: *const Function, result: Value, value: Value) bool {
    const inst = func.definingInst(result) orelse return false;
    return switch (func.opcode(inst)) {
        .arith => |arith| arith.op == .add and ((arith.lhs == value and isConstOne(func, arith.rhs)) or (arith.rhs == value and isConstOne(func, arith.lhs))),
        .arith_imm => |arith| arith.op == .add and arith.lhs == value and arith.imm == 1,
        else => false,
    };
}

fn parityDecrementOf(func: *const Function, result: Value, value: Value) bool {
    const inst = func.definingInst(result) orelse return false;
    return switch (func.opcode(inst)) {
        .arith => |arith| arith.op == .sub and arith.lhs == value and isConstOne(func, arith.rhs),
        .arith_imm => |arith| arith.op == .sub and arith.lhs == value and arith.imm == 1,
        else => false,
    };
}

fn isConstOne(func: *const Function, value: Value) bool {
    const inst = func.definingInst(value) orelse return false;
    return func.opcode(inst) == .iconst and func.opcode(inst).iconst == 1;
}

fn machinePrefersParity(model: peephole.MachineModel, wide: bool) bool {
    const baseline = [_]u32{
        if (wide) encode.addImm64(.x1, .x0, 1) else encode.addImm(.x1, .x0, 1),
        encode.andImm(.x2, .x0, 1, wide).?,
        if (wide) encode.subsImm64(.zr, .x2, 0) else encode.subsImm(.zr, .x2, 0),
        if (wide) encode.subImm64(.x3, .x0, 1) else encode.subImm(.x3, .x0, 1),
        encode.csel(.x4, .x1, .x3, .ne) | (if (wide) @as(u32, 1) << 31 else 0),
    };
    const candidate = [_]u32{
        encode.andsImm(.zr, .x0, 1, wide).?,
        if (wide) encode.subImm64(.x3, .x0, 1) else encode.subImm(.x3, .x0, 1),
        encode.csinc(.x4, .x3, .x0, .eq, wide),
    };
    return peephole.scoreWords(&candidate, model).accepts(peephole.scoreWords(&baseline, model));
}

fn parityForLaterSelect(func: *const Function, insts: []const ir.function.Inst, result: Value, model: peephole.MachineModel) bool {
    // Both roles in a parity select need a value read once. The one reader is either the select
    // itself or the compare that feeds it, so only that select needs a look.
    if (countUses(func, result) != 1) return false;
    const reader = soleUser(func, result) orelse return false;
    const select_inst = switch (func.opcode(reader)) {
        .select => reader,
        .icmp => blk: {
            const flag = func.instResult(reader) orelse return false;
            if (countUses(func, flag) != 1) return false;
            break :blk soleUser(func, flag) orelse return false;
        },
        else => return false,
    };
    const select = switch (func.opcode(select_inst)) {
        .select => |value| value,
        else => return false,
    };
    const idx = std.mem.indexOfScalar(ir.function.Inst, insts, select_inst) orelse return false;
    const cmp = fusedCmpForSelect(func, insts, idx) orelse return false;
    const parity = paritySelect(func, select, cmp) orelse return false;
    return (parity.increment == result or parity.masked == result) and machinePrefersParity(model, isWide(func, parity.value));
}

fn parityForCmp(func: *const Function, insts: []const ir.function.Inst, cmp_idx: usize) ?ParitySelect {
    const condition = func.instResult(insts[cmp_idx]) orelse return null;
    var idx = cmp_idx + 1;
    while (idx < insts.len) : (idx += 1) {
        switch (func.opcode(insts[idx])) {
            .iconst, .arith, .arith_imm, .convert => continue,
            .select => |select| {
                if (select.cond != condition) return null;
                const cmp = fusedCmpForSelect(func, insts, idx) orelse return null;
                return paritySelect(func, select, cmp);
            },
            else => return null,
        }
    }
    return null;
}

fn parityConstantForLaterSelect(func: *const Function, insts: []const ir.function.Inst, constant: Value, model: peephole.MachineModel) bool {
    if (!isConstOne(func, constant)) return false;
    for (insts, 0..) |inst, idx| {
        const select = switch (func.opcode(inst)) {
            .select => |value| value,
            else => continue,
        };
        const cmp = fusedCmpForSelect(func, insts, idx) orelse continue;
        const parity = paritySelect(func, select, cmp) orelse continue;
        const used = arithmeticUses(func, parity.masked, constant) or
            arithmeticUses(func, parity.increment, constant) or
            arithmeticUses(func, parity.decrement, constant);
        if (used and machinePrefersParity(model, isWide(func, parity.value))) return true;
    }
    return false;
}

fn arithmeticUses(func: *const Function, result: Value, value: Value) bool {
    const inst = func.definingInst(result) orelse return false;
    return switch (func.opcode(inst)) {
        .arith => |arith| arith.lhs == value or arith.rhs == value,
        .arith_imm => |arith| arith.lhs == value,
        else => false,
    };
}

fn cmpFeedsLaterSelect(func: *const Function, insts: []const ir.function.Inst, cmp_idx: usize) bool {
    const result = func.instResult(insts[cmp_idx]) orelse return false;
    var idx = cmp_idx + 1;
    while (idx < insts.len) : (idx += 1) {
        switch (func.opcode(insts[idx])) {
            .iconst, .arith, .arith_imm, .convert => continue,
            .select => {
                const select = func.opcode(insts[idx]).select;
                return select.cond == result and fusedCmpForSelect(func, insts, idx) != null;
            },
            else => return false,
        }
    }
    return false;
}

/// Whether the `if` at `insts[if_idx]` folds a flag-setting arithmetic op into its branch: the
/// arith at `if_idx-2` is a single-use `add`/`sub`/`bit_and` (register form) or `add`/`sub`
/// (u12-immediate form) whose result is compared eq/ne against a literal `0` by the icmp at
/// `if_idx-1`, which is itself the single-use condition of this if (i.e. the compare-and-branch
/// fold already applies). When it holds, the arith emits its flag-setting S-form
/// (`adds`/`subs`/`ands`, or `addsImm`/`subsImm`) whose Z flag is exactly (result == 0), and the
/// fused `b.cc` branches on eq/ne, eliding the separate `cmp #0`. This is the ONE eligibility
/// predicate shared by BOTH the arith-skip (in the `.arith`/`.arith_imm` arms, via
/// `isArithBranchProducer`) and the S-form emit (in `Ctx.emitIf`), so the two never disagree (no
/// dangling or doubled arith, no stale-flags branch). It mirrors `fusesIntoNextIf`/`fusesIntoNextArith`.
///
/// `enabled` carries `caps.fuse_arith_branch and caps.fuse_cmp_branch` (the fold requires both:
/// it lives inside the compare-and-branch path, so a model without either falls back to the plain
/// arith + cmp + branch at both sites and stays byte-identical).
///
/// Scope (bounded for correctness): eq/ne ONLY (the S-form's Z flag is exactly (result == 0), the
/// eq/ne-against-0 relation. lt/le/gt/ge need N/V reasoning and stay on the plain cmp path). The
/// icmp RHS must be a literal `iconst 0`. Register `add`/`sub`/`bit_and`, or `add`/`sub` with an
/// immediate that fits u12 (a `bit_and` immediate would need a bitmask-encoded `ands` immediate,
/// too complex, so it falls back). Integer / GPR only, all three adjacent in one block, and the
/// arith result single-use (only the icmp reads it, so overwriting its register via the S-form
/// harms nothing).
fn fusesArithIntoBranch(func: *const Function, insts: []const ir.function.Inst, if_idx: usize, enabled: bool) bool {
    if (!enabled) return false;
    if (if_idx < 2) return false; // need the arith at if_idx-2 and the icmp at if_idx-1
    // The compare-and-branch fold must already apply: the icmp at if_idx-1 is a single-use,
    // integer/GPR icmp that is exactly this if's condition (see `fusesIntoNextIf`).
    if (!fusesIntoNextIf(func, insts, if_idx - 1)) return false;
    const cmp = func.opcode(insts[if_idx - 1]).icmp; // an icmp, per fusesIntoNextIf
    // eq/ne only: the S-form's Z flag equals (result == 0), exactly these two relations.
    if (cmp.op != .eq and cmp.op != .ne) return false;
    // The icmp RHS must be a literal 0 (its defining instruction is `iconst 0`).
    const rhs_def = func.definingInst(cmp.rhs) orelse return false;
    switch (func.opcode(rhs_def)) {
        .iconst => |c| if (c != 0) return false,
        else => return false,
    }
    // The icmp LHS must be the result of the arith at if_idx-2.
    const arith_inst = insts[if_idx - 2];
    const arith_result = func.instResult(arith_inst) orelse return false;
    if (cmp.lhs != arith_result) return false;
    // Integer / GPR only (the S-forms are GPR ALU ops. A float/vector arith routes elsewhere).
    if (isVector(func, arith_result) or regClass(func, arith_result) != .gpr) return false;
    // Wide (64-bit or ptr) results are admitted too: `Ctx.emitArithBranch` width-selects the
    // S-form (64-bit `subs64`/`adds64`/`ands64` when the result is wide, the 32-bit forms
    // otherwise), and the surrounding icmp lowering now width-selects `encode.cmp`/`encode.cmp64`
    // by operand width as well, so the S-form's Z flag (result == 0 over the result's full width)
    // agrees with the compare path at every width. No width gate is needed here.
    // Single-use: the arith result is read only by the icmp. Since the arith immediately precedes
    // the icmp and is its LHS, a total use-count of exactly 1 means the icmp is the sole reader, so
    // the S-form overwriting the arith's result register (nothing else reads it) is safe.
    if (countUses(func, arith_result) != 1) return false;
    switch (func.opcode(arith_inst)) {
        .arith => |a| {
            // A shift that fuses into this add/sub (shift_add) is skipped and folded into a
            // shifted-register add, so its shifted operand is never materialized in a register.
            // Reject the arith-branch fold there so the S-form never reads an unmaterialized
            // operand (the two folds are mutually exclusive. Fall back to plain arith + cmp +
            // branch). Checked with shift_add enabled unconditionally since it is on by default:
            // when it is off the shl IS materialized and this is merely conservative, and both
            // fold sites share this predicate so they still agree.
            if (if_idx >= 3 and fusesIntoNextShiftAdd(func, insts, if_idx - 3, true)) return false;
            // A bitfield extract runs as `ubfx`, which sets no flags.
            if (bitfieldExtractFold(func, a, arith_result) != null) return false;
            return a.op == .add or a.op == .sub or a.op == .bit_and;
        },
        .arith_imm => |a| {
            // Only add/sub in the immediate form: `bit_and` immediate would need a bitmask-
            // encoded `ands` immediate (complex), so it falls back to the plain path.
            if (a.op != .add and a.op != .sub) return false;
            // The immediate must fit the 12-bit arith-immediate field (else addsImm/subsImm
            // cannot express it). A negative immediate has no unsigned-12 form here either.
            return a.imm >= 0 and a.imm <= 0xFFF;
        },
        else => return false,
    }
}

/// Whether the arith at `insts[inst_idx]` is the producer of an arith-branch fold, i.e. the `if`
/// two instructions later folds it (with the icmp between). The arith-skip sites in the
/// `.arith`/`.arith_imm` arms call this to `continue` past the arith's materialization. The S-form
/// is then emitted by `Ctx.emitIf` under the SAME `fusesArithIntoBranch` predicate, so the arith
/// is emitted exactly once. `enabled` carries `caps.fuse_arith_branch and caps.fuse_cmp_branch`.
fn isArithBranchProducer(func: *const Function, insts: []const ir.function.Inst, inst_idx: usize, enabled: bool) bool {
    if (inst_idx + 2 >= insts.len) return false; // need the icmp at +1 and the if at +2
    return fusesArithIntoBranch(func, insts, inst_idx + 2, enabled);
}

/// Whether `v`'s type is a vector over a float element (the only vector shape arith
/// fusion ever sees today, `<4 x f32>` per `binary`'s vector path). `dot` is a separate
/// IR op over int8 vectors and never reaches here.
fn isFloatVector(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .vector => |vec| func.types.type_kind(vec.elem) == .float,
        else => false,
    };
}

/// Whether the `mul` at `insts[idx]` fuses into an immediately-following `add`/`sub`
/// that consumes its result as a fused multiply-add/subtract. Float contraction is legal because
/// Vulcan permits it; integer-vector contraction is exact wrapping arithmetic. When it fuses, the mul's
/// materialization is skipped and the add/sub emits fmadd/fmsub/fnmsub (scalar) or
/// fmla/fmls (vector) on the mul's own operands (see `Ctx.emitFusedArith`). This is the ONE
/// eligibility predicate shared by the mul-skip and the fused add/sub emission, so they
/// never disagree (no dangling or doubled multiply). It mirrors `fusesIntoNextIf`. Gated to
/// float operands (scalar or vector), scalar integers, and i32 vectors that select MLA. For a float
/// vector mul, only the two shapes a single NEON instruction can
/// express are allowed: `add(mul,c)` = a*b+c -> FMLA, and `sub(c,mul)` = c-a*b -> FMLS.
/// `sub(mul,c)` = a*b-c has no matching NEON op (FMLA/FMLS only ever add or subtract the
/// product, never negate the whole result), so that shape is rejected here and falls
/// through to the separate fmul+fsub path in both the mul-skip and the add/sub emission,
/// since both call this same function. The immediately-preceding + single-use conditions
/// make skipping the product register-safe: nothing runs between the mul and the add/sub,
/// so the mul's operand registers still hold their values there, and no other reader needs
/// the standalone product.
fn fusesIntoNextArith(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const mul = switch (func.opcode(insts[idx])) {
        .arith => |a| a,
        else => return false,
    };
    if (mul.op != .mul) return false;
    const vector = isVector(func, mul.lhs);
    const integer_vector = vector and !isFloatVector(func, mul.lhs);
    // Callers that depend on the rounded product can explicitly disable
    // contraction without affecting exact integer multiply-add selection.
    if ((vector and !integer_vector) or (!vector and regClass(func, mul.lhs) == .fpr)) {
        var attrs = func.attributesOf(.func);
        while (attrs.next()) |attr| switch (attr) {
            .custom => |a| if (std.mem.eql(u8, a.namespace, "vulcan") and std.mem.eql(u8, a.key, "no_contract") and a.value == .flag) return false,
            else => {},
        };
    }
    // Scalar integer contraction is exact wrapping arithmetic. Scalar half
    // floats retain their per-operation rounding; vector support is narrower.
    if (vector) {
        if (integer_vector and laneKind(func, mul.lhs) != .i32) return false;
    } else if (regClass(func, mul.lhs) != .fpr) {
        if (regClass(func, mul.lhs) != .gpr) return false;
    } else if (isHalf(func, mul.lhs)) {
        // f16 arithmetic must round to nearest-even half after EACH op (the emulation holds a
        // half as its f32 widening). A fused fmadd rounds the product-sum only once, at f32
        // precision, skipping the intermediate half-rounding of the multiply, so it is not
        // valid per-op f16 semantics. Both fusion call sites share this predicate, so they
        // agree and fall back to a rounded fmul followed by a rounded fadd/fsub.
        return false;
    }
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the add/sub
    const addsub = switch (func.opcode(insts[idx + 1])) {
        .arith => |a| a,
        else => return false,
    };
    if (addsub.op != .add and addsub.op != .sub) return false;
    const result = func.instResult(insts[idx]) orelse return false;
    if (addsub.lhs != result and addsub.rhs != result) return false; // must consume this mul's result
    if (!vector and regClass(func, mul.lhs) == .gpr) {
        if (addsub.op == .sub and addsub.lhs == result) return false;
        // Immediate and flag-setting consumers have their own producer-skip
        // rules. Keep those paths in agreement with the ordinary emission.
        if (addSubImmFold(func, addsub) != null) return false;
        if (isArithBranchProducer(func, insts, idx + 1, true)) return false;
        if (addsub.op == .sub and isConstZero(func, addsub.lhs)) return false;
    }
    if (integer_vector) {
        if (addsub.op != .add) return false;
    }
    // Vector sub(mul, c) = a*b-c has no single-instruction NEON form: reject it here so
    // both call sites (the mul-skip and the fused emit) agree and fall back to fmul+fsub.
    if (vector and addsub.op == .sub and addsub.lhs == result) return false;
    // Single-use: the product is read only by this add/sub. Since the mul immediately
    // precedes it and is one of its operands, a total use-count of exactly 1 means this is
    // the sole use, so skipping the materialization harms nothing.
    return countUses(func, result) == 1;
}

/// Whether a scalar integer multiply folds into the immediately following large-immediate add.
/// The immediate must be outside ADD-immediate's range: the unfused form then already materializes
/// it and emits MUL+ADD, while the fused form materializes it before one MADD and is strictly one
/// machine instruction smaller. The product must be single-use so skipping it is exact.
fn fusesIntegerMulIntoNextImmAdd(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const mul = switch (func.opcode(insts[idx])) {
        .arith => |a| a,
        else => return false,
    };
    if (mul.op != .mul or isVector(func, mul.lhs) or regClass(func, mul.lhs) != .gpr) return false;
    if (idx + 1 >= insts.len) return false;
    const add = switch (func.opcode(insts[idx + 1])) {
        .arith_imm => |a| a,
        else => return false,
    };
    if (add.op != .add or (add.imm >= -4095 and add.imm <= 4095)) return false;
    const product = func.instResult(insts[idx]) orelse return false;
    return add.lhs == product and countUses(func, product) == 1;
}

const ConstantShift = struct { op: ir.function.BinOp, lhs: Value, imm: i64 };

fn constantShift(func: *const Function, inst: ir.function.Inst) ?ConstantShift {
    return switch (func.opcode(inst)) {
        .arith_imm => |a| if (a.op == .shl or a.op == .shr) .{ .op = a.op, .lhs = a.lhs, .imm = a.imm } else null,
        .arith => |a| blk: {
            if (a.op != .shl and a.op != .shr) break :blk null;
            const rhs = func.definingInst(a.rhs) orelse break :blk null;
            if (func.opcode(rhs) != .iconst) break :blk null;
            break :blk .{ .op = a.op, .lhs = a.lhs, .imm = func.opcode(rhs).iconst };
        },
        else => null,
    };
}

/// Whether a constant shift at `insts[idx]` can become the shifted operand of the adjacent
/// arithmetic operation. Both the producer skip and consumer emission share this predicate.
fn fusesIntoNextShiftAdd(func: *const Function, insts: []const ir.function.Inst, idx: usize, enabled: bool) bool {
    if (!enabled) return false;
    const shift = constantShift(func, insts[idx]) orelse return false;
    if (isVector(func, shift.lhs) or regClass(func, shift.lhs) != .gpr) return false;
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the add/sub
    const addsub = switch (func.opcode(insts[idx + 1])) {
        .arith => |a| a,
        else => return false,
    };
    if (addsub.op != .add and addsub.op != .sub and addsub.op != .bit_and and addsub.op != .bit_or and addsub.op != .bit_xor) return false;
    const result = func.instResult(insts[idx]) orelse return false;
    if (addsub.lhs != result and addsub.rhs != result) return false; // must consume the shl's result
    const consumer_result = func.instResult(insts[idx + 1]) orelse return false;
    // Immediate forms take priority. Their iconst producer is deliberately not materialized,
    // so a shifted-register form must not attempt to load that constant from a register.
    if ((addsub.op == .add or addsub.op == .sub) and addSubImmFold(func, addsub) != null) return false;
    if ((addsub.op == .bit_and or addsub.op == .bit_or or addsub.op == .bit_xor) and logicalImmFold(func, addsub, consumer_result) != null) return false;
    if (addsub.op == .sub and addsub.lhs == result) return false;
    const max_shift: i64 = if (isWide(func, result)) 63 else 31;
    if (shift.imm < 1 or shift.imm > max_shift) return false;
    return countUses(func, result) == 1;
}

/// Total operand uses of `v` across the whole function (instruction operands, if/jump
/// edge args, and terminators). Used by the fusion eligibility's single-use check.
/// The u12 compare immediate `v` provides, or null. A `cmp rn, #imm` (the `subs wzr, rn, #imm`
/// form) accepts an unsigned 12-bit immediate, so an integer constant in `0..4095` folds straight
/// into the compare and never needs its own register. A negative or wider constant must be
/// materialized, so it does not fold. A float compare's operand is an `fconst`, not an `iconst`, so
/// it never matches here.
/// Whether `v` is the integer constant 0. A compare of a value against 0 can branch with `cbz`/
/// `cbnz` (test the register directly) instead of `cmp #0; b.cc`.
fn isConstZero(func: *const Function, v: Value) bool {
    const def = func.definingInst(v) orelse return false;
    return func.opcode(def) == .iconst and func.opcode(def).iconst == 0;
}

/// The integer constant `v` provides if it fits the add/sub immediate (a magnitude the unsigned
/// 12-bit immediate can hold, negatives handled by flipping add<->sub in `tryAddSubImm`), else null.
fn addSubImmConst(func: *const Function, v: Value) ?i64 {
    const def = func.definingInst(v) orelse return null;
    if (func.opcode(def) != .iconst) return null;
    const c = func.opcode(def).iconst;
    if (addSubImmediate(c) == null) return null;
    return c;
}

/// A64 add/sub immediates optionally shift their unsigned twelve bits by twelve.
fn addSubImmediate(imm: i64) ?struct { value: u12, shift: u32 } {
    const magnitude = @abs(imm);
    if (magnitude <= 4095) return .{ .value = @intCast(magnitude), .shift = 0 };
    if (magnitude & 4095 == 0 and magnitude >> 12 <= 4095)
        return .{ .value = @intCast(magnitude >> 12), .shift = 1 << 22 };
    return null;
}

/// For an `add`/`sub` with one constant operand that fits the immediate, the OTHER operand (the
/// register base) and the constant, else null. For `sub` only a RIGHT constant folds (`x - c`); for
/// commutative `add` a constant on either side folds.
fn addSubImmFold(func: *const Function, a: ir.function.Arith) ?struct { base: Value, imm: i64 } {
    if (a.op != .add and a.op != .sub) return null;
    if (addSubImmConst(func, a.rhs)) |c| return .{ .base = a.lhs, .imm = c };
    if (a.op == .add) if (addSubImmConst(func, a.lhs)) |c| return .{ .base = a.rhs, .imm = c };
    return null;
}

const LogicalImmFold = struct { base: Value, immediate: Value, imm: i64 };
const ShiftImmFold = struct { base: Value, immediate: Value, imm: i64, signed: bool, wide: bool };
const BitfieldExtractFold = struct { base: Value, shifted: Value, lsb: u6, width: u6, wide: bool };

fn logicalImmWord(op: ir.function.BinOp, imm: i64, wide: bool) ?u32 {
    const bits: u64 = @bitCast(imm);
    return switch (op) {
        .bit_and => encode.andImm(.x0, .x0, bits, wide),
        .bit_or => encode.orrImm(.x0, .x0, bits, wide),
        .bit_xor => encode.eorImm(.x0, .x0, bits, wide),
        else => null,
    };
}

fn logicalImmConst(func: *const Function, value: Value, op: ir.function.BinOp, wide: bool) ?i64 {
    const def = func.definingInst(value) orelse return null;
    if (func.opcode(def) != .iconst) return null;
    const imm = func.opcode(def).iconst;
    return if (logicalImmWord(op, imm, wide) != null) imm else null;
}

/// A commutative and/or/xor whose constant operand is an encodable A64 bitmask immediate.
fn logicalImmFold(func: *const Function, a: ir.function.Arith, result: Value) ?LogicalImmFold {
    if (a.op != .bit_and and a.op != .bit_or and a.op != .bit_xor) return null;
    const wide = isWide(func, result);
    if (logicalImmConst(func, a.rhs, a.op, wide)) |imm| return .{ .base = a.lhs, .immediate = a.rhs, .imm = imm };
    if (logicalImmConst(func, a.lhs, a.op, wide)) |imm| return .{ .base = a.rhs, .immediate = a.lhs, .imm = imm };
    return null;
}

fn lowMaskWidth(mask: i64, bits: u7) ?u6 {
    if (mask <= 0) return null;
    const value: u64 = @bitCast(mask);
    const limit: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    if (value > limit or value == limit) return null;
    const next = value + 1;
    if (!std.math.isPowerOfTwo(next)) return null;
    return @intCast(@ctz(next));
}

/// Fold `(unsigned_value >> lsb) & low_mask` into one UBFM/UBFX instruction.
fn bitfieldExtractFold(func: *const Function, a: ir.function.Arith, result: Value) ?BitfieldExtractFold {
    if (a.op != .bit_and or isSignedInt(func, result)) return null;
    const wide = isWide(func, result);
    const bits: u7 = if (wide) 64 else 32;
    const candidates = [_]struct { shifted: Value, mask: Value }{
        .{ .shifted = a.lhs, .mask = a.rhs },
        .{ .shifted = a.rhs, .mask = a.lhs },
    };
    for (candidates) |candidate| {
        const mask_inst = func.definingInst(candidate.mask) orelse continue;
        const mask = switch (func.opcode(mask_inst)) {
            .iconst => |constant| constant,
            else => continue,
        };
        const width = lowMaskWidth(mask, bits) orelse continue;
        const shift_inst = func.definingInst(candidate.shifted) orelse continue;
        const shift = constantShift(func, shift_inst) orelse continue;
        if (shift.op != .shr or isSignedInt(func, shift.lhs)) continue;
        if (shift.imm < 0 or shift.imm >= bits or @as(u7, @intCast(shift.imm)) + width > bits) continue;
        if (countUses(func, candidate.shifted) != 1) continue;
        return .{
            .base = shift.lhs,
            .shifted = candidate.shifted,
            .lsb = @intCast(shift.imm),
            .width = width,
            .wide = wide,
        };
    }
    return null;
}

fn foldsAsBitfieldExtractSource(func: *const Function, value: Value) bool {
    if (countUses(func, value) != 1) return false;
    // The fold names an operand of the masking `and`, so with one reader that reader is the `and`.
    const inst = soleUser(func, value) orelse return false;
    const arith = switch (func.opcode(inst)) {
        .arith => |candidate| candidate,
        else => return false,
    };
    const result = func.instResult(inst) orelse return false;
    const fold = bitfieldExtractFold(func, arith, result) orelse return false;
    return fold.shifted == value;
}

fn shiftImmFold(func: *const Function, a: ir.function.Arith, result: Value) ?ShiftImmFold {
    if (a.op != .shl and a.op != .shr) return null;
    const def = func.definingInst(a.rhs) orelse return null;
    if (func.opcode(def) != .iconst) return null;
    const imm = func.opcode(def).iconst;
    const wide = isWide(func, result);
    const limit: i64 = if (wide) 64 else 32;
    if (imm < 0 or imm >= limit) return null;
    return .{
        .base = a.lhs,
        .immediate = a.rhs,
        .imm = imm,
        .signed = isSignedInt(func, a.lhs),
        .wide = wide,
    };
}

const VectorShiftImmFold = struct { base: Value, splat: Value, scalar: Value, imm: i64, byte: bool };

/// A vector shift whose count is a splatted constant below the lane width, so NEON `shl`, `ushr`
/// or `sshr` with an immediate does it. The lanes are four i32 or sixteen bytes.
fn vectorShiftImmFold(func: *const Function, a: ir.function.Arith, result: Value) ?VectorShiftImmFold {
    if ((a.op != .shl and a.op != .shr) or !isVector(func, result)) return null;
    const byte = isByteVector(func, result);
    if (!byte and laneKind(func, result) != .i32) return null;
    const splat_inst = func.definingInst(a.rhs) orelse return null;
    const splat = switch (func.opcode(splat_inst)) {
        .splat => |value| value,
        else => return null,
    };
    const scalar_inst = func.definingInst(splat.scalar) orelse return null;
    const imm = switch (func.opcode(scalar_inst)) {
        .iconst => |value| value,
        else => return null,
    };
    if (imm < 0 or imm >= (if (byte) @as(i64, 8) else 32)) return null;
    return .{ .base = a.lhs, .splat = a.rhs, .scalar = splat.scalar, .imm = imm, .byte = byte };
}

fn foldsAsVectorShiftImmSplat(func: *const Function, value: Value) bool {
    if (countUses(func, value) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const arith = switch (func.opcode(inst)) {
                .arith => |candidate| candidate,
                else => continue,
            };
            const result = func.instResult(inst) orelse continue;
            const fold = vectorShiftImmFold(func, arith, result) orelse continue;
            if (fold.splat == value) return true;
        }
    }
    return false;
}

fn foldsAsVectorShiftImmScalar(func: *const Function, value: Value) bool {
    if (countUses(func, value) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const result = func.instResult(inst) orelse continue;
            const splat = switch (func.opcode(inst)) {
                .splat => |candidate| candidate,
                else => continue,
            };
            if (splat.scalar == value and foldsAsVectorShiftImmSplat(func, result)) return true;
        }
    }
    return false;
}

/// Whether the `iconst` at `insts[inst_idx]` is consumed ONLY as the folded immediate of an add/sub,
/// so its register materialization can be skipped. Requires it to fit the add/sub
/// immediate, to have exactly one use, and that use to be a foldable operand (a `sub` LEFT operand is
/// `c - x`, which does not fold).
fn foldsAsAddSubImm(func: *const Function, insts: []const ir.function.Inst, inst_idx: usize) bool {
    const inst = insts[inst_idx];
    if (func.opcode(inst) != .iconst) return false;
    const result = func.instResult(inst) orelse return false;
    if (addSubImmConst(func, result) == null) return false;
    if (countUses(func, result) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |other| {
            const oa = switch (func.opcode(other)) {
                .arith => |x| x,
                else => continue,
            };
            if (oa.op != .add and oa.op != .sub) continue;
            // The RIGHT operand is always the immediate candidate (`addSubImmFold` checks it first).
            // The LEFT operand only becomes the immediate for a commutative `add`, and only when the
            // RIGHT operand is NOT itself a constant (otherwise the right is the immediate and this
            // left is the base register, which must stay materialized).
            if (oa.rhs == result) return true;
            if (oa.lhs == result) return oa.op == .add and addSubImmConst(func, oa.rhs) == null;
        }
    }
    return false;
}

/// Whether an integer constant has one use and that use emits it in an A64 logical-immediate
/// instruction, allowing the constant's register materialization to disappear.
fn foldsAsLogicalImm(func: *const Function, insts: []const ir.function.Inst, inst_idx: usize) bool {
    const inst = insts[inst_idx];
    if (func.opcode(inst) != .iconst) return false;
    const result = func.instResult(inst) orelse return false;
    if (countUses(func, result) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |other| {
            const a = switch (func.opcode(other)) {
                .arith => |arith| arith,
                else => continue,
            };
            const other_result = func.instResult(other) orelse continue;
            const fold = logicalImmFold(func, a, other_result) orelse continue;
            if (fold.immediate == result) return true;
        }
    }
    return false;
}

fn foldsAsShiftImm(func: *const Function, insts: []const ir.function.Inst, inst_idx: usize) bool {
    const inst = insts[inst_idx];
    if (func.opcode(inst) != .iconst) return false;
    const result = func.instResult(inst) orelse return false;
    if (countUses(func, result) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |other| {
            const a = switch (func.opcode(other)) {
                .arith => |arith| arith,
                else => continue,
            };
            const other_result = func.instResult(other) orelse continue;
            const fold = shiftImmFold(func, a, other_result) orelse continue;
            if (fold.immediate == result) return true;
        }
    }
    return false;
}

fn cmpFoldImm(func: *const Function, v: Value) ?u12 {
    const def = func.definingInst(v) orelse return null;
    if (func.opcode(def) != .iconst) return null;
    const c = func.opcode(def).iconst;
    if (c < 0 or c > 4095) return null;
    return @intCast(c);
}

/// Whether the `iconst` at `insts[inst_idx]` is consumed ONLY as the folded immediate right-hand
/// operand of a compare, so its register materialization can be skipped: the
/// compare emits it inline through `cmpFoldImm`. Requires the constant to fit the compare immediate
/// and to have exactly one use, and that use to read it as the compare's `rhs` (a `lhs` constant is
/// not folded, since the immediate compare form fixes the immediate on the right).
fn foldsAsCmpImm(func: *const Function, insts: []const ir.function.Inst, inst_idx: usize) bool {
    const inst = insts[inst_idx];
    if (func.opcode(inst) != .iconst) return false;
    const result = func.instResult(inst) orelse return false;
    if (cmpFoldImm(func, result) == null) return false;
    if (countUses(func, result) != 1) return false;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |other| {
            if (func.opcode(other) != .icmp) continue;
            const cmp = func.opcode(other).icmp;
            if (cmp.lhs == result) return false; // read as the left operand: not folded
            if (cmp.rhs == result) return true;
        }
    }
    return false;
}

test "cross-block compare immediate skips constant materialization" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_ty = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const body = try func.appendBlock();
    const x = try func.appendBlockParam(entry, ty);
    const bound = try func.appendInst(entry, ty, .{ .iconst = 64 });
    try func.setJump(entry, body, &.{x});
    const bx = try func.appendBlockParam(body, ty);
    const cmp = try func.appendInst(body, bool_ty, .{ .icmp = .{ .op = .lt, .lhs = bx, .rhs = bound } });
    func.setTerminator(body, .{ .ret = ir.function.Ret.one(cmp) });

    const insts = func.blockInsts(entry);
    try std.testing.expectEqual(@as(usize, 1), insts.len);
    try std.testing.expect(foldsAsCmpImm(&func, insts, 0));
}

test "cross-block logical immediate skips constant materialization" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });

    const entry = try func.appendBlock();
    const mask = try func.appendInst(entry, ty, .{ .iconst = 0xff00ff00 });
    const arbitrary = try func.appendInst(entry, ty, .{ .iconst = 0x12345678 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const body = try func.appendBlock();
    const x = try func.appendBlockParam(body, ty);
    const masked = try func.appendInst(body, ty, .{ .arith = .{ .op = .bit_and, .lhs = x, .rhs = mask } });
    _ = try func.appendInst(body, ty, .{ .arith = .{ .op = .bit_xor, .lhs = x, .rhs = arbitrary } });
    func.setTerminator(body, .{ .ret = ir.function.Ret.one(masked) });

    const entry_insts = func.blockInsts(entry);
    try std.testing.expect(foldsAsLogicalImm(&func, entry_insts, 0));
    try std.testing.expect(!foldsAsLogicalImm(&func, entry_insts, 1));
    const fold = logicalImmFold(&func, func.opcode(func.definingInst(masked).?).arith, masked).?;
    try std.testing.expectEqual(x, fold.base);
    try std.testing.expectEqual(@as(i64, 0xff00ff00), fold.imm);
}

test "cross-block shift immediate skips constant materialization" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const entry = try func.appendBlock();
    const amount = try func.appendInst(entry, ty, .{ .iconst = 7 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const body = try func.appendBlock();
    const x = try func.appendBlockParam(body, ty);
    const shifted = try func.appendInst(body, ty, .{ .arith = .{ .op = .shl, .lhs = x, .rhs = amount } });
    func.setTerminator(body, .{ .ret = ir.function.Ret.one(shifted) });

    const insts = func.blockInsts(entry);
    try std.testing.expect(foldsAsShiftImm(&func, insts, 0));
    const fold = shiftImmFold(&func, func.opcode(func.definingInst(shifted).?).arith, shifted).?;
    try std.testing.expectEqual(x, fold.base);
    try std.testing.expectEqual(@as(i64, 7), fold.imm);
}

/// How many times each value is read in the function being compiled, or null outside a compile.
/// Many selection checks ask `countUses` once per instruction, so the table turns a whole-function
/// scan into one lookup. It lives for one compile on one thread.
threadlocal var use_table: ?UseTable = null;

const UseTable = struct {
    func: *const Function,
    counts: []u32,
    /// The last instruction that read each value, null for a terminator. For a value read once this
    /// is its only reader.
    users: []?ir.function.Inst,
};

fn countUses(func: *const Function, v: Value) usize {
    if (use_table) |table| {
        if (table.func == func) return table.counts[@backingInt(v)];
    }
    var counter: UseCounter = .{ .target = v };
    forEachFunctionUse(func, &counter, UseCounter.visit);
    return counter.count;
}

/// The instruction that reads `v`, for a value `countUses` reports as read once. Null when a
/// terminator reads it.
fn soleUser(func: *const Function, v: Value) ?ir.function.Inst {
    if (use_table) |table| {
        if (table.func == func) return table.users[@backingInt(v)];
    }
    var counter: UseCounter = .{ .target = v };
    forEachFunctionUse(func, &counter, UseCounter.visit);
    return counter.user;
}

/// Installs the use table for one function. A scope that finds the table already installed for the
/// same function owns nothing and leaves it in place.
const UseScope = struct {
    owned: ?UseTable,

    fn enter(allocator: std.mem.Allocator, func: *const Function) Error!UseScope {
        if (use_table) |table| {
            if (table.func == func) return .{ .owned = null };
        }
        const counts = try allocator.alloc(u32, func.valueCount());
        errdefer allocator.free(counts);
        const users = try allocator.alloc(?ir.function.Inst, func.valueCount());
        errdefer allocator.free(users);
        @memset(counts, 0);
        @memset(users, null);
        var tally: UseTally = .{ .counts = counts, .users = users };
        forEachFunctionUse(func, &tally, UseTally.visit);
        const table: UseTable = .{ .func = func, .counts = counts, .users = users };
        use_table = table;
        return .{ .owned = table };
    }

    fn exit(self: UseScope, allocator: std.mem.Allocator) void {
        const table = self.owned orelse return;
        use_table = null;
        allocator.free(table.counts);
        allocator.free(table.users);
    }
};

const UseCounter = struct {
    target: Value,
    count: usize = 0,
    user: ?ir.function.Inst = null,
    at: ?ir.function.Inst = null,

    fn visit(self: *UseCounter, v: Value) void {
        if (v != self.target) return;
        self.count += 1;
        self.user = self.at;
    }
};

const UseTally = struct {
    counts: []u32,
    users: []?ir.function.Inst,
    at: ?ir.function.Inst = null,

    fn visit(self: *UseTally, v: Value) void {
        self.counts[@backingInt(v)] += 1;
        self.users[@backingInt(v)] = self.at;
    }
};

/// Calls `emit` for every value read by the function. `ctx.at` names the reading instruction, or
/// is null while a terminator is read.
fn forEachFunctionUse(func: *const Function, ctx: anytype, comptime emit: fn (@TypeOf(ctx), Value) void) void {
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            ctx.at = inst;
            forEachUseOperand(func, inst, ctx, emit);
        }
        ctx.at = null;
        if (func.terminator(block)) |term| forEachUseOperandTerm(func, term, ctx, emit);
    }
}

fn forEachUseOperand(func: *const Function, inst: ir.function.Inst, ctx: anytype, comptime emit: fn (@TypeOf(ctx), Value) void) void {
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            emit(ctx, a.ptr);
            emit(ctx, a.value);
            if (a.compare) |cv| {
                emit(ctx, cv);
            }
        },
        // A barrier reads no Value operand.
        .iconst, .fconst, .fconst128, .alloca, .global_addr, .barrier => {},
        .arith => |a| {
            emit(ctx, a.lhs);
            emit(ctx, a.rhs);
        },
        .arith_imm => |a| {
            emit(ctx, a.lhs);
        },
        .icmp => |cc| {
            emit(ctx, cc.lhs);
            emit(ctx, cc.rhs);
        },
        .select => |s| {
            emit(ctx, s.cond);
            emit(ctx, s.then);
            emit(ctx, s.@"else");
        },
        .extract => |e| {
            emit(ctx, e.aggregate);
        },
        .convert => |cv| {
            emit(ctx, cv.value);
        },
        .decode_low_float, .encode_low_float => |cv| {
            emit(ctx, cv.value);
        },
        .dequantize_nvfp4, .quantize_nvfp4 => |cv| {
            emit(ctx, cv.value);
            emit(ctx, cv.block_scale);
            emit(ctx, cv.global_scale);
        },
        .unary => |u| {
            emit(ctx, u.value);
        },
        .load => |l| {
            emit(ctx, l.ptr);
        },
        .store => |st| {
            emit(ctx, st.value);
            emit(ctx, st.ptr);
        },
        .prefetch => |pf| {
            emit(ctx, pf.ptr);
        },
        .va_start => |vs| {
            emit(ctx, vs.list);
        },
        .va_arg => |va| {
            emit(ctx, va.list);
        },
        .va_end => |ve| {
            emit(ctx, ve.list);
        },
        .dot => |d| {
            emit(ctx, d.acc);
            emit(ctx, d.a);
            emit(ctx, d.b);
        },
        .reduce => |red| {
            emit(ctx, red.vector);
        },
        .splat => |spv| {
            emit(ctx, spv.scalar);
        },
        .matmul => |mmv| {
            emit(ctx, mmv.a);
            emit(ctx, mmv.b);
            emit(ctx, mmv.c);
        },
        .struct_new => |sn| for (func.valueList(sn.fields)) |f| {
            emit(ctx, f);
        },
        .call => |cl| for (func.valueList(cl.args)) |a| {
            emit(ctx, a);
        },
        .call_indirect => |cl| {
            emit(ctx, cl.target);
            for (func.valueList(cl.args)) |a| {
                emit(ctx, a);
            }
        },
        .@"if" => |cf| {
            emit(ctx, cf.cond);
            for (func.blockArgs(cf.then)) |a| {
                emit(ctx, a);
            }
            for (func.blockArgs(cf.@"else")) |a| {
                emit(ctx, a);
            }
        },
    }
}

fn forEachUseOperandTerm(func: *const Function, term: Terminator, ctx: anytype, comptime emit: fn (@TypeOf(ctx), Value) void) void {
    switch (term) {
        .ret => |r| for (r.slice()) |xx| {
            emit(ctx, xx);
        },
        .jump => |j| for (func.blockArgs(j)) |a| {
            emit(ctx, a);
        },
    }
}

fn setUsed(row: []bool, v: Value) void {
    row[@backingInt(v)] = true;
}

fn markUsedBitset(func: *const Function, inst: ir.function.Inst, fold: *const addrfold.Analysis, row: []bool) void {
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            setUsed(row, a.ptr);
            setUsed(row, a.value);
            if (a.compare) |c| setUsed(row, c);
        },
        // A barrier reads no Value operand.
        .iconst, .fconst, .fconst128, .alloca, .global_addr, .barrier => {},
        .arith => |a| {
            setUsed(row, a.lhs);
            setUsed(row, a.rhs);
        },
        .arith_imm => |a| setUsed(row, a.lhs),
        .icmp => |c| {
            setUsed(row, c.lhs);
            setUsed(row, c.rhs);
        },
        .select => |s| {
            setUsed(row, s.cond);
            setUsed(row, s.then);
            setUsed(row, s.@"else");
        },
        .extract => |e| setUsed(row, e.aggregate),
        .convert => |cv| setUsed(row, cv.value),
        .decode_low_float, .encode_low_float => |cv| setUsed(row, cv.value),
        .dequantize_nvfp4, .quantize_nvfp4 => |cv| {
            setUsed(row, cv.value);
            setUsed(row, cv.block_scale);
            setUsed(row, cv.global_scale);
        },
        .unary => |u| setUsed(row, u.value),
        // Same fold reroute as `forEachOperand`: a folded mem op's pointer use is the fold base, so
        // the base's cross-block liveness reaches the mem op. `baseOf` is the raw ptr when unfolded.
        .load => if (indexedIntegerLoad(func, inst)) |address| {
            setUsed(row, address.base);
            setUsed(row, address.index);
        } else setUsed(row, fold.baseOf(func, inst)),
        .store => |st| {
            setUsed(row, st.value);
            setUsed(row, fold.baseOf(func, inst));
        },
        .prefetch => |pf| setUsed(row, pf.ptr),
        .va_start => |vs| setUsed(row, vs.list),
        .va_arg => |va| setUsed(row, va.list),
        .va_end => |ve| setUsed(row, ve.list),
        .dot => |d| {
            setUsed(row, d.acc);
            setUsed(row, d.a);
            setUsed(row, d.b);
        },
        .reduce => |red| setUsed(row, red.vector),
        .splat => |spv| setUsed(row, spv.scalar),
        .matmul => |mmv| {
            setUsed(row, mmv.a);
            setUsed(row, mmv.b);
            setUsed(row, mmv.c);
        },
        .struct_new => |sn| for (func.valueList(sn.fields)) |f| setUsed(row, f),
        .call => |c| for (func.valueList(c.args)) |a| setUsed(row, a),
        .call_indirect => |c| {
            setUsed(row, c.target);
            for (func.valueList(c.args)) |a| setUsed(row, a);
        },
        .@"if" => |cf| {
            setUsed(row, cf.cond);
            for (func.blockArgs(cf.then)) |a| setUsed(row, a);
            for (func.blockArgs(cf.@"else")) |a| setUsed(row, a);
        },
    }
}

fn markUsedTermBitset(func: *const Function, term: Terminator, row: []bool) void {
    switch (term) {
        .ret => |r| for (r.slice()) |vv| setUsed(row, vv),
        .jump => |j| for (func.blockArgs(j)) |a| setUsed(row, a),
    }
}

/// Backward liveness dataflow. Extends `last_use[v]` to the end position of every
/// block where `v` is live-out, so a value live across a loop keeps its register.
fn extendLiveRanges(allocator: std.mem.Allocator, func: *const Function, last_use: []u32, block_end: []const u32, fold: *const addrfold.Analysis) Error!void {
    const nblocks = func.blockCount();
    const nval = func.valueCount();
    if (nblocks == 0 or nval == 0) return;

    var succ = try allocator.alloc(std.ArrayList(u32), nblocks);
    defer {
        for (succ) |*s| s.deinit(allocator);
        allocator.free(succ);
    }
    for (succ) |*s| s.* = .empty;
    const defined = try allocator.alloc(bool, nblocks * nval);
    defer allocator.free(defined);
    const used = try allocator.alloc(bool, nblocks * nval);
    defer allocator.free(used);
    @memset(defined, false);
    @memset(used, false);

    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        const row = used[bi * nval ..][0..nval];
        for (func.blockParams(block)) |p| defined[bi * nval + @backingInt(p)] = true;
        for (func.blockInsts(block)) |inst| {
            markUsedBitset(func, inst, fold, row);
            if (func.instResult(inst)) |r| defined[bi * nval + @backingInt(r)] = true;
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                try succ[bi].append(allocator, @backingInt(cf.then.target));
                try succ[bi].append(allocator, @backingInt(cf.@"else".target));
            }
        }
        if (func.terminator(block)) |term| {
            markUsedTermBitset(func, term, row);
            if (term == .jump) try succ[bi].append(allocator, @backingInt(term.jump.target));
        }
    }

    const live_in = try allocator.alloc(bool, nblocks * nval);
    defer allocator.free(live_in);
    const live_out = try allocator.alloc(bool, nblocks * nval);
    defer allocator.free(live_out);
    @memset(live_in, false);
    @memset(live_out, false);

    var changed = true;
    while (changed) {
        changed = false;
        var b: usize = nblocks;
        while (b > 0) {
            b -= 1;
            for (succ[b].items) |s| {
                for (0..nval) |v| {
                    if (live_in[@as(usize, s) * nval + v] and !live_out[b * nval + v]) {
                        live_out[b * nval + v] = true;
                        changed = true;
                    }
                }
            }
            for (0..nval) |v| {
                const new_in = (used[b * nval + v] or live_out[b * nval + v]) and !defined[b * nval + v];
                if (new_in and !live_in[b * nval + v]) {
                    live_in[b * nval + v] = true;
                    changed = true;
                }
            }
        }
    }

    for (0..nblocks) |b| {
        for (0..nval) |v| {
            if (live_out[b * nval + v] and block_end[b] > last_use[v]) last_use[v] = block_end[b];
        }
    }
}

/// Sequence a set of parallel register moves (within one register class), using
/// `movFn` to emit a move and `scratch` to break cycles.
fn parallelMove(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    moves_in: []const Move,
    movFn: *const fn (Reg, Reg) u32,
    scratch: Reg,
) Error!void {
    var list: std.ArrayList(Move) = .empty;
    defer list.deinit(allocator);
    for (moves_in) |m| if (m.src != m.dst) try list.append(allocator, m);

    var guard: usize = moves_in.len * 2 + 4;
    while (list.items.len > 0 and guard > 0) : (guard -= 1) {
        var emitted = false;
        for (list.items, 0..) |m, i| {
            var blocked = false;
            for (list.items) |o| if (o.src == m.dst) {
                blocked = true;
                break;
            };
            if (!blocked) {
                try code.append(allocator, movFn(m.dst, m.src));
                _ = list.orderedRemove(i);
                emitted = true;
                break;
            }
        }
        if (!emitted) {
            const c = list.items[0];
            try code.append(allocator, movFn(scratch, c.src));
            for (list.items) |*m| if (m.src == c.src) {
                m.src = scratch;
            };
        }
    }
    // The guard bound (2n+4) is provably sufficient to drain every move (each iteration either emits
    // one move or breaks one cycle), so an empty list on exit is an invariant. Assert it: this routine
    // is now load-bearing for call-arg setup, and a silently-undrained move would be a lost register
    // write, not a visible failure.
    std.debug.assert(list.items.len == 0);
}

fn typeSize(func: *const Function, ty: ir.types.Type) usize {
    return switch (func.types.type_kind(ty)) {
        .bool => 1,
        .int => |i| (@as(usize, i.bits) + 7) / 8,
        .ptr => 8,
        // The MEMORY size of a float. f16 is a 2-byte IEEE half in memory (its in-register
        // spill form is separate: an f16 spills as its f32 widening via the uniform 16-byte
        // scalar-fpr spill slot, so this 2 never sizes a spill, only alloca/struct layout).
        .float => |f| switch (f) {
            .f16 => 2,
            .f32 => 4,
            .f64 => 8,
            // An f128 is a 16-byte IEEE quad in memory. aarch64 has no f128 codegen
            // yet; this sizes alloca/struct layout only.
            .f128 => 16,
        },
        .array => |a| @as(usize, @intCast(a.len)) * typeSize(func, a.elem),
        .vector => |v| @as(usize, v.len) * typeSize(func, v.elem),
        else => 8,
    };
}

/// The natural alignment of a type's storage (for stack-slot placement).
fn typeAlign(func: *const Function, ty: ir.types.Type) usize {
    const sz = switch (func.types.type_kind(ty)) {
        .array => |a| typeSize(func, a.elem), // align an array to its element
        else => typeSize(func, ty),
    };
    return if (sz <= 1) 1 else if (sz <= 2) 2 else if (sz <= 4) 4 else 8;
}

fn computeAllocaSlots(allocator: std.mem.Allocator, func: *const Function, map: *std.AutoHashMapUnmanaged(Value, u32)) Error!usize {
    var cur: usize = 0;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            switch (func.opcode(inst)) {
                .alloca => |al| {
                    const sz = typeSize(func, al.elem);
                    cur = alignUp(cur, typeAlign(func, al.elem));
                    try map.put(allocator, func.instResult(inst).?, @intCast(cur));
                    cur += sz;
                },
                else => {},
            }
        }
    }
    return alignUp(cur, 16);
}

fn emitLoad(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    func: *const Function,
    result: Value,
    rd: Reg,
    base: Reg,
    off: u32,
    fp16: bool,
) Error!void {
    // A folded load addresses `[base, #off]`. A non-folded load passes off = 0, which every encoder
    // below reproduces byte-identically to its old zero-displacement form. `aarch64FoldOffset`
    // guarantees off fits the per-size scaled range, so the `@intCast`es cannot truncate.
    if (isVector(func, result)) {
        // A four-byte lane group must not read sixteen bytes past its guard.
        switch (typeSize(func, func.valueType(result))) {
            4 => try code.append(allocator, encode.ldrFp(rd, base, @intCast(off), false)),
            8 => try code.append(allocator, encode.ldrFp(rd, base, @intCast(off), true)),
            16 => try code.append(allocator, encode.ldrQ(rd, base, @intCast(off))),
            else => return error.Unsupported,
        }
        return;
    }
    if (isQuad(func, result)) {
        try code.append(allocator, encode.ldrQ(rd, base, @intCast(off))); // 128-bit NEON / f128 load
        return;
    }
    if (regClass(func, result) == .fpr) {
        if (isHalf(func, result)) {
            // Load a 16-bit IEEE-half memory object. NOT `ldr s`, which would read 32 bits from a
            // 2-byte object. NATIVE (fp16): `ldr h` leaves the value in the H view ready to use.
            // In the emulation path, also widen it to the S-held f32 form with `fcvt s,h`.
            try code.append(allocator, encode.ldrHfp(rd, base, @intCast(off)));
            if (!fp16) try code.append(allocator, encode.fcvtSfromH(rd, rd));
            return;
        }
        try code.append(allocator, encode.ldrFp(rd, base, @intCast(off), isDouble(func, result)));
        return;
    }
    const sz = typeSize(func, func.valueType(result));
    const signed = isSignedInt(func, result);
    if (sz <= 1) {
        try code.append(allocator, if (signed) encode.ldrsbOff(rd, base, @intCast(off)) else encode.ldrbOff(rd, base, @intCast(off)));
    } else if (sz <= 2) {
        try code.append(allocator, if (signed) encode.ldrshOff(rd, base, @intCast(off)) else encode.ldrhOff(rd, base, @intCast(off)));
    } else if (sz <= 4) {
        try code.append(allocator, encode.ldrW(rd, base, @intCast(off)));
    } else {
        try code.append(allocator, encode.ldrOff(rd, base, @intCast(off)));
    }
}

fn emitStore(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    func: *const Function,
    value: Value,
    val: Reg,
    base: Reg,
    off: u32,
    fp16: bool,
) Error!void {
    // A folded store addresses `[base, #off]`. A non-folded store passes off = 0, which every encoder
    // below reproduces byte-identically to its old zero-displacement form. `aarch64FoldOffset`
    // guarantees off fits the per-size scaled range, so the `@intCast`es cannot truncate.
    if (isVector(func, value)) {
        switch (typeSize(func, func.valueType(value))) {
            4 => try code.append(allocator, encode.strFp(val, base, @intCast(off), false)),
            8 => try code.append(allocator, encode.strFp(val, base, @intCast(off), true)),
            16 => try code.append(allocator, encode.strQ(val, base, @intCast(off))),
            else => return error.Unsupported,
        }
        return;
    }
    if (isQuad(func, value)) {
        try code.append(allocator, encode.strQ(val, base, @intCast(off))); // 128-bit NEON / f128 store
        return;
    }
    if (regClass(func, value) == .fpr) {
        if (isHalf(func, value)) {
            // Store a 16-bit IEEE-half memory object. NATIVE (fp16): the value is already a native
            // half in the H view, so `str h` writes it directly. EMULATION: the value is an S-held
            // f32 widening, so narrow it first (`fcvt h,s`) into a fixed scratch (fp_move, v27,
            // outside every allocation pool) so `val`, which may still be live, is never clobbered
            // (fcvt h zeroes the upper bits of its destination register). The narrow is lossless
            // since the S value is already an exact half.
            if (fp16) {
                try code.append(allocator, encode.strHfp(val, base, @intCast(off)));
            } else {
                try code.append(allocator, encode.fcvtHfromS(fp_move, val));
                try code.append(allocator, encode.strHfp(fp_move, base, @intCast(off)));
            }
            return;
        }
        try code.append(allocator, encode.strFp(val, base, @intCast(off), isDouble(func, value)));
        return;
    }
    const sz = typeSize(func, func.valueType(value));
    if (sz <= 1) {
        try code.append(allocator, encode.strbOff(val, base, @intCast(off)));
    } else if (sz <= 2) {
        try code.append(allocator, encode.strhOff(val, base, @intCast(off)));
    } else if (sz <= 4) {
        try code.append(allocator, encode.strW(val, base, @intCast(off)));
    } else {
        try code.append(allocator, encode.strOff(val, base, @intCast(off)));
    }
}

fn isSignedInt(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |x| x.signedness == .signed,
        else => true,
    };
}

/// Element signedness of a `dot` data operand (`a`/`b`, always `<16 x i8>` or
/// `<16 x u8>` per verify.zig): signed picks SDOT, unsigned picks UDOT.
fn dotSigned(func: *const Function, v: Value) bool {
    const elem = func.types.type_kind(func.valueType(v)).vector.elem;
    return switch (func.types.type_kind(elem)) {
        .int => |x| x.signedness == .signed,
        else => unreachable, // verify.zig requires an int8 element
    };
}

fn condFor(op: ir.function.CmpOp, signed: bool) encode.Cond {
    return switch (op) {
        .eq => .eq,
        .ne => .ne,
        .lt => if (signed) .lt else .lo,
        .le => if (signed) .le else .ls,
        .gt => if (signed) .gt else .hi,
        .ge => if (signed) .ge else .hs,
    };
}

/// Condition codes for an ordered floating-point compare (after `fcmp`). Less-than
/// uses `mi` and less-or-equal uses `ls`, which read the flags `fcmp` sets.
fn condForFloat(op: ir.function.CmpOp) encode.Cond {
    return switch (op) {
        .eq => .eq,
        .ne => .ne,
        .lt => .mi,
        .le => .ls,
        .gt => .gt,
        .ge => .ge,
    };
}

/// Emit a binary op into `rd` from `rn`, `rm`. Division/remainder/shift-right pick
/// signed or unsigned forms from `signed`. A remainder is a divide plus `msub`
/// through a quotient scratch. `wide` selects the 64-bit (x-register) form for
/// pointer/address arithmetic. The `sf` bit (31) is uniform across these A64
/// data-processing encodings, so it composes with the 32-bit base.
fn tryShiftImm(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    op: ir.function.BinOp,
    rd: Reg,
    rn: Reg,
    imm: i64,
    signed: bool,
    wide: bool,
) Error!bool {
    if (op != .shl and op != .shr) return false;
    const limit: i64 = if (wide) 64 else 32;
    if (imm < 0 or imm >= limit) return false;
    const shift: u6 = @intCast(imm);
    const word = switch (op) {
        .shl => encode.lslImm(rd, rn, shift, wide),
        .shr => if (signed) encode.asrImm(rd, rn, shift, wide) else encode.lsrImm(rd, rn, shift, wide),
        else => unreachable,
    };
    try code.append(allocator, word);
    return true;
}

/// Emit an add/sub of a small constant in its IMMEDIATE form (`add rd, rn, #imm`), avoiding the
/// materialize-then-register-add the general `arith_imm` path uses. Returns whether it emitted: only
/// an add or sub whose constant fits the unsigned 12-bit immediate (after turning a negative constant
/// into the opposite op) is handled here; anything else falls back to the materialized register form.
fn tryAddSubImm(allocator: std.mem.Allocator, code: *std.ArrayList(u32), op: ir.function.BinOp, rd: Reg, rn: Reg, imm: i64, wide: bool) Error!bool {
    if (op != .add and op != .sub) return false;
    const encoded = addSubImmediate(imm) orelse return false;
    // `add rn, #-k` is `sub rn, #k`, and vice versa, so a negative constant flips the op.
    const o: ir.function.BinOp = if (imm < 0) (if (op == .add) .sub else .add) else op;
    const u = encoded.value;
    const word = switch (o) {
        .add => if (wide) encode.addImm64(rd, rn, u) else encode.addImm(rd, rn, u),
        .sub => if (wide) encode.subImm64(rd, rn, u) else encode.subImm(rd, rn, u),
        else => unreachable,
    };
    try code.append(allocator, word | encoded.shift);
    return true;
}

fn tryLogicalImm(allocator: std.mem.Allocator, code: *std.ArrayList(u32), op: ir.function.BinOp, rd: Reg, rn: Reg, imm: i64, wide: bool) Error!bool {
    const bits: u64 = @bitCast(imm);
    const word = switch (op) {
        .bit_and => encode.andImm(rd, rn, bits, wide),
        .bit_or => encode.orrImm(rd, rn, bits, wide),
        .bit_xor => encode.eorImm(rd, rn, bits, wide),
        else => null,
    } orelse return false;
    try code.append(allocator, word);
    return true;
}

fn emitBinary(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    op: ir.function.BinOp,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    signed: bool,
    wide: bool,
) Error!void {
    const sf: u32 = if (wide) @as(u32, 1) << 31 else 0;
    const word = switch (op) {
        .add => encode.add(rd, rn, rm),
        .sub => encode.sub(rd, rn, rm),
        .mul => encode.mul(rd, rn, rm),
        // High half of a 64x64 product. Only the magic-number divide emits this, always on 64-bit
        // operands, so the x-register smulh/umulh (which read the full 64 bits) is exactly right.
        .mulh => if (signed) encode.smulh(rd, rn, rm) else encode.umulh(rd, rn, rm),
        .bit_and => encode.andr(rd, rn, rm),
        .bit_or => encode.orr(rd, rn, rm),
        .bit_xor => encode.eor(rd, rn, rm),
        .div => if (signed) encode.sdiv(rd, rn, rm) else encode.udiv(rd, rn, rm),
        .shl => encode.lslv(rd, rn, rm),
        .shr => if (signed) encode.asrv(rd, rn, rm) else encode.lsrv(rd, rn, rm),
        .rem => {
            // rd = rn - (rn / rm) * rm.
            try code.append(allocator, sf | (if (signed) encode.sdiv(scratch_imm, rn, rm) else encode.udiv(scratch_imm, rn, rm)));
            try code.append(allocator, sf | encode.msub(rd, scratch_imm, rm, rn));
            return;
        },
    };
    try code.append(allocator, sf | word);
}

/// The bit width of an integer value (its type is assumed to be an int, as at an int<->int convert).
fn intBitsOf(func: *const Function, v: Value) u16 {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |x| x.bits,
        else => 64,
    };
}

/// Whether a value occupies a full 64-bit register (a pointer or a 64-bit int),
/// so arithmetic on it must use the 64-bit ALU form.
fn isWide(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .ptr => true,
        .int => |x| x.bits > 32,
        else => false,
    };
}

fn loadConst(allocator: std.mem.Allocator, code: *std.ArrayList(u32), rd: Reg, c: i64) Error!void {
    const bits: u32 = @truncate(@as(u64, @bitCast(c)));
    const lo: u16 = @truncate(bits);
    const hi: u16 = @truncate(bits >> 16);
    try code.append(allocator, encode.movz(rd, lo, 0));
    if (hi != 0) try code.append(allocator, encode.movk(rd, hi, 1));
}

/// Materialize a full 64-bit constant (for f64 bit patterns) with movz + movk.
fn loadConst64(allocator: std.mem.Allocator, code: *std.ArrayList(u32), rd: Reg, bits: u64) Error!void {
    try code.append(allocator, encode.movz64(rd, @truncate(bits), 0));
    inline for (1..4) |i| {
        const part: u16 = @truncate(bits >> (16 * i));
        if (part != 0) try code.append(allocator, encode.movk64(rd, part, i));
    }
}

/// Retarget a single 32-bit ALU/select result immediately preceding a return into w0. Every matched
/// encoding writes Rd in bits 4:0 and permits it to alias its inputs. The returned SSA producer is
/// checked separately so a multi-instruction constant cannot retarget only its final movk.
fn retargetLastGprResult(code: *std.ArrayList(u32), src: Reg) bool {
    if (code.items.len == 0 or src == .zr) return false;
    const word = code.items[code.items.len - 1];
    if ((word & 0x1F) != @as(u32, @backingInt(src))) return false;
    const top: u8 = @truncate(word >> 24);
    const supported = switch (top) {
        // add/sub register, logical register, add/sub immediate, logical immediate, bitfield,
        // conditional select, and multiply-add families. Only 32-bit forms are listed.
        0x0A,
        0x0B,
        0x11,
        0x12,
        0x13,
        0x1A,
        0x1B,
        0x2A,
        0x32,
        0x4A,
        0x4B,
        0x51,
        0x52,
        0x53,
        0x5A,
        0x6A,
        0x72,
        => true,
        else => false,
    };
    if (!supported) return false;
    code.items[code.items.len - 1] = word & ~@as(u32, 0x1F);
    return true;
}

fn canRetargetReturnValue(func: *const Function, value: Value) bool {
    const inst = func.definingInst(value) orelse return false;
    return switch (func.opcode(inst)) {
        .arith => |arith| switch (arith.op) {
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr => true,
            .div, .rem, .mulh => false,
        },
        .arith_imm, .select, .icmp => true,
        else => false,
    };
}

/// Test/measurement hook only: runs the linearization on `func` and returns its `Liveness` so a
/// test can inspect the computed split-liveness data (`use_positions`, `is_intra`). The caller owns
/// the returned `Liveness` and must `deinit` it. Exists so tests can assert the liveness data
/// without threading it through the allocator's public API.
pub fn debugLiveness(allocator: std.mem.Allocator, func: *const Function) Error!Liveness {
    return linearize(allocator, func, &empty_fold);
}

test "selects a straight-line arithmetic function" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const prod = try func.appendInst(b, t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
    const sum = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = prod, .rhs = x } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    // The post-allocation peephole combines the adjacent product-plus-x into one madd. Its
    // destination remains allocator-selected, so compare every field except Rd.
    const rd_mask = ~@as(u32, 0x1f);
    try std.testing.expectEqual(encode.madd(.x0, .x0, .x1, .x0, false) & rd_mask, code[0] & rd_mask);
    try std.testing.expectEqual(encode.ret(), code[code.len - 1]);
}

test "selects signed absolute value with conditional negate" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const compare_zero = try func.appendInst(b, t, .{ .iconst = 0 });
    const negate_zero = try func.appendInst(b, t, .{ .iconst = 0 });
    const negative = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = compare_zero } });
    const negated = try func.appendInst(b, t, .{ .arith = .{ .op = .sub, .lhs = negate_zero, .rhs = x } });
    const absolute = try func.appendInst(b, t, .{ .select = .{ .cond = negative, .then = negated, .@"else" = x } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(absolute) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var cneg_count: usize = 0;
    var zero_move_count: usize = 0;
    for (code) |word| {
        if (word & 0x7FE00C00 == 0x5A800400) cneg_count += 1;
        if (word & 0xFFFFFFE0 == 0x52800000) zero_move_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), cneg_count);
    try std.testing.expectEqual(@as(usize, 0), zero_move_count);
}

test "selects odd increment and even decrement with test and csinc" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const increment = try func.appendInst(b, t, .{ .arith_imm = .{ .op = .add, .lhs = x, .imm = 1 } });
    const masked = try func.appendInst(b, t, .{ .arith_imm = .{ .op = .bit_and, .lhs = x, .imm = 1 } });
    const zero = try func.appendInst(b, t, .{ .iconst = 0 });
    const odd = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .ne, .lhs = masked, .rhs = zero } });
    const decrement = try func.appendInst(b, t, .{ .arith_imm = .{ .op = .sub, .lhs = x, .imm = 1 } });
    const adjusted = try func.appendInst(b, t, .{ .select = .{ .cond = odd, .then = increment, .@"else" = decrement } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(adjusted) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var test_count: usize = 0;
    var csinc_count: usize = 0;
    for (code) |word| {
        if (word & 0x7F800000 == 0x72000000) test_count += 1;
        if (word & 0x7FE00C00 == 0x1A800400) csinc_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), test_count);
    try std.testing.expectEqual(@as(usize, 1), csinc_count);
}

test "masked switch index proves its upper bound" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const fifteen = try func.appendInst(b, t, .{ .iconst = 15 });
    const masked = try func.appendInst(b, t, .{ .arith = .{ .op = .bit_and, .lhs = x, .rhs = fifteen } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(masked) });

    try std.testing.expectEqual(@as(?u64, 15), maskedUpperBound(&func, masked));
    try std.testing.expectEqual(@as(?u64, null), maskedUpperBound(&func, x));
}

test "fuses a multiply with a large immediate add into madd" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const product = try func.appendInst(b, t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
    const sum = try func.appendInst(b, t, .{ .arith_imm = .{ .op = .add, .lhs = product, .imm = 1013904223 } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    // movz + movk materialize the accumulator before one MADD; no standalone MUL/ADD remains.
    const operand_mask: u32 = ~(@as(u32, 0x1f) | (@as(u32, 0x1f) << 5) | (@as(u32, 0x1f) << 10) | (@as(u32, 0x1f) << 16));
    try std.testing.expectEqual(encode.madd(.x0, .x1, .x2, .x3, false) & operand_mask, code[2] & operand_mask);
    try std.testing.expectEqual(encode.ret(), code[code.len - 1]);
}

test "folds a constant shift into a logical operand" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const seven = try func.appendInst(b, t, .{ .iconst = 7 });
    const shifted = try func.appendInst(b, t, .{ .arith = .{ .op = .shl, .lhs = x, .rhs = seven } });
    const mixed = try func.appendInst(b, t, .{ .arith = .{ .op = .bit_xor, .lhs = x, .rhs = shifted } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(mixed) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    try std.testing.expectEqual(@as(usize, 2), code.len);
    try std.testing.expectEqual(encode.eorShifted(.x0, .x0, .x0, 7, .lsl, false), code[0]);
    try std.testing.expectEqual(encode.ret(), code[1]);
}

test "folds a shifted low mask into ubfx" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const eleven = try func.appendInst(b, t, .{ .iconst = 11 });
    const shifted = try func.appendInst(b, t, .{ .arith = .{ .op = .shr, .lhs = x, .rhs = eleven } });
    const mask = try func.appendInst(b, t, .{ .iconst = 0x7ff });
    const extracted = try func.appendInst(b, t, .{ .arith = .{ .op = .bit_and, .lhs = shifted, .rhs = mask } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(extracted) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    try std.testing.expectEqual(@as(usize, 2), code.len);
    try std.testing.expectEqual(encode.ubfx(.x0, .x0, 11, 11, false), code[0]);
    try std.testing.expectEqual(encode.ret(), code[1]);
}

test "single-use integer compare preserves flags through pure integer setup" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const b = try func.appendBlock();
    const lhs = try func.appendBlockParam(b, t);
    const rhs = try func.appendBlockParam(b, t);
    const then_value = try func.appendBlockParam(b, t);
    const else_value = try func.appendBlockParam(b, t);
    const cond = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .lt, .lhs = lhs, .rhs = rhs } });
    const adjusted = try func.appendInst(b, t, .{ .arith = .{ .op = .sub, .lhs = then_value, .rhs = else_value } });
    const unsigned = try func.appendInst(b, u32_t, .{ .convert = .{ .value = adjusted } });
    const signed = try func.appendInst(b, t, .{ .convert = .{ .value = unsigned } });
    const one = try func.appendInst(b, t, .{ .iconst = 1 });
    const incremented = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = signed, .rhs = one } });
    const selected = try func.appendInst(b, t, .{ .select = .{ .cond = cond, .then = incremented, .@"else" = else_value } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(selected) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var csets: usize = 0;
    var csels: usize = 0;
    for (code) |word| {
        if (word & 0x7FFF0FE0 == 0x1A9F07E0) csets += 1;
        if (word & 0x7FE00C00 == 0x1A800000) {
            csels += 1;
            try std.testing.expectEqual(@as(u4, @backingInt(encode.Cond.lt)), @as(u4, @truncate(word >> 12)));
        }
    }
    try std.testing.expectEqual(@as(usize, 0), csets);
    try std.testing.expectEqual(@as(usize, 1), csels);
}

test "retargets a select through an empty return block" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const done = try func.appendBlock();
    const value = try func.appendBlockParam(entry, t);
    const limit = try func.appendBlockParam(entry, t);
    const then_value = try func.appendInst(entry, t, .{ .iconst = 41 });
    const else_value = try func.appendInst(entry, t, .{ .iconst = 43 });
    const cond = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .le, .lhs = value, .rhs = limit } });
    const selected = try func.appendInst(entry, t, .{ .select = .{ .cond = cond, .then = then_value, .@"else" = else_value } });
    try func.setJump(entry, done, &.{});
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(selected) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    try std.testing.expect(code.len >= 2);
    try std.testing.expectEqual(encode.ret(), code[code.len - 1]);
    try std.testing.expectEqual(@as(u32, 0), code[code.len - 2] & 0x1f);
    try std.testing.expectEqual(@as(u32, 0x1A800000), code[code.len - 2] & 0x7FE00C00);
}

test "i32 vector XOR reduction stays native through instruction selection" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const vec_t = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const block = try func.appendBlock();
    const vector = try func.appendBlockParam(block, vec_t);
    const result = try func.appendReduce(block, .bit_xor, vector);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var ext_count: usize = 0;
    var eor_count: usize = 0;
    var umov_count: usize = 0;
    for (code) |word| {
        if (word & 0xFFE08400 == 0x6E000000) ext_count += 1;
        if (word & 0xFFE0FC00 == 0x6E201C00) eor_count += 1;
        if (word & 0xFFE0FC00 == 0x0E003C00) umov_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), ext_count);
    try std.testing.expectEqual(@as(usize, 2), eor_count);
    try std.testing.expectEqual(@as(usize, 1), umov_count);
}

test "tagged four-way vector memory groups lower to one ld4 and st4" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const vec_t = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const ptr_t = try func.types.ptrGlobal();
    const block = try func.appendBlock();
    const ptr = try func.appendBlockParam(block, ptr_t);
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*field, lane| {
        field.* = try func.appendInst(block, vec_t, .{ .load = .{ .ptr = ptr } });
        try func.addAttr(.{ .inst = func.definingInst(field.*).? }, .{ .custom = .{
            .namespace = "vulcan.aarch64",
            .key = "interleave4",
            .value = .{ .int = @intCast(lane) },
        } });
    }
    for (fields, 0..) |field, lane| {
        const store = try func.appendStmtRaw(block, .{ .store = .{ .value = field, .ptr = ptr } });
        try func.addAttr(.{ .inst = store }, .{ .custom = .{
            .namespace = "vulcan.aarch64",
            .key = "interleave4",
            .value = .{ .int = @intCast(lane) },
        } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var loads: usize = 0;
    var stores: usize = 0;
    for (code) |word| {
        if (word & 0xFFFFFC00 == 0x4C400800) loads += 1;
        if (word & 0xFFFFFC00 == 0x4C000800) stores += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), loads);
    try std.testing.expectEqual(@as(usize, 1), stores);
}

test "interleaved store results fuse integer vector multiply-adds" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const vec_t = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const ptr_t = try func.types.ptrGlobal();
    const block = try func.appendBlock();
    const ptr = try func.appendBlockParam(block, ptr_t);
    const multiplier = try func.appendBlockParam(block, vec_t);
    var fields: [4]Value = undefined;
    for (&fields, 0..) |*field, lane| {
        field.* = try func.appendInst(block, vec_t, .{ .load = .{ .ptr = ptr } });
        try func.addAttr(.{ .inst = func.definingInst(field.*).? }, .{ .custom = .{
            .namespace = "vulcan.aarch64",
            .key = "interleave4",
            .value = .{ .int = @intCast(lane) },
        } });
    }
    var results: [4]Value = undefined;
    for (&results, fields, 0..) |*result, field, lane| {
        const product = try func.appendInst(block, vec_t, .{ .arith = .{ .op = .mul, .lhs = field, .rhs = multiplier } });
        result.* = try func.appendInst(block, vec_t, .{ .arith = .{ .op = .add, .lhs = field, .rhs = product } });
        try func.addAttr(.{ .inst = func.definingInst(result.*).? }, .{ .custom = .{
            .namespace = "vulcan.aarch64",
            .key = "interleave4_result",
            .value = .{ .int = @intCast(lane) },
        } });
    }
    for (results, 0..) |result, lane| {
        const store = try func.appendStmtRaw(block, .{ .store = .{ .value = result, .ptr = ptr } });
        try func.addAttr(.{ .inst = store }, .{ .custom = .{
            .namespace = "vulcan.aarch64",
            .key = "interleave4",
            .value = .{ .int = @intCast(lane) },
        } });
    }
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var multiply_adds: usize = 0;
    var multiplies: usize = 0;
    for (code) |word| {
        if (word & 0xFFE0FC00 == 0x4EA09400) multiply_adds += 1;
        if (word & 0xFFE0FC00 == 0x4EA09C00) multiplies += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), multiply_adds);
    try std.testing.expectEqual(@as(usize, 0), multiplies);
}

test "ordinary integer vector accumulators are mla eligible with a safe fallback" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const vec_t = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });
    const block = try func.appendBlock();
    const accumulator = try func.appendBlockParam(block, vec_t);
    const lhs = try func.appendBlockParam(block, vec_t);
    const rhs = try func.appendBlockParam(block, vec_t);
    const product = try func.appendInst(block, vec_t, .{ .arith = .{ .op = .mul, .lhs = lhs, .rhs = rhs } });
    const result = try func.appendInst(block, vec_t, .{ .arith = .{ .op = .add, .lhs = accumulator, .rhs = product } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });

    try std.testing.expect(fusesIntoNextArith(&func, func.blockInsts(block), 0));

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var multiply_adds: usize = 0;
    var multiplies: usize = 0;
    for (code) |word| {
        if (word & 0xFFE0FC00 == 0x4EA09400) multiply_adds += 1;
        if (word & 0xFFE0FC00 == 0x4EA09C00) multiplies += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), multiply_adds + multiplies);
}

test "via_got global_addr lowers to adrp+ldr with got_pg/got_lo12 relocs (GOT-indirect)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const g = try func.appendGlobalAddrGot(b, ptr_t, "G");
    const v = try func.appendInst(b, i32t, .{ .load = .{ .ptr = g } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var compiled = try compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);

    // The GOT relocs must be present and name the direct halves absent.
    var got_pg: ?usize = null;
    var got_lo12: ?usize = null;
    for (compiled.relocs) |r| {
        try std.testing.expect(r.kind != .adrp_pg and r.kind != .add_pgoff);
        if (r.kind == .got_pg) got_pg = r.offset;
        if (r.kind == .got_lo12) got_lo12 = r.offset;
    }
    try std.testing.expect(got_pg != null);
    try std.testing.expect(got_lo12 != null);
    // The got_lo12 reloc's word directly follows the got_pg's word: adrp then ldr.
    try std.testing.expectEqual(got_pg.? + 1, got_lo12.?);
    // The page word is an adrp (op=1, bits[28:24]=10000) and the lo12 word is a
    // 64-bit unsigned-offset ldr (0xF9400000 family), NOT an add-immediate.
    try std.testing.expectEqual(@as(u32, 0x90000000), compiled.code[got_pg.?] & 0x9F000000);
    try std.testing.expectEqual(@as(u32, 0xF9400000), compiled.code[got_lo12.?] & 0xFFC00000);
    // Its base register is the adrp's destination (rn == rt of the ldr, offset 0).
    const ldr_word = compiled.code[got_lo12.?];
    try std.testing.expectEqual((ldr_word >> 5) & 0x1f, ldr_word & 0x1f);
}

test "direct global_addr stays adrp+add with adrp_pg/add_pgoff relocs (control, byte-identical)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const g = try func.appendGlobalAddr(b, ptr_t, "G");
    const v = try func.appendInst(b, i32t, .{ .load = .{ .ptr = g } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var compiled = try compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);

    var adrp_pg: ?usize = null;
    var add_pgoff: ?usize = null;
    for (compiled.relocs) |r| {
        try std.testing.expect(r.kind != .got_pg and r.kind != .got_lo12);
        if (r.kind == .adrp_pg) adrp_pg = r.offset;
        if (r.kind == .add_pgoff) add_pgoff = r.offset;
    }
    try std.testing.expect(adrp_pg != null);
    try std.testing.expect(add_pgoff != null);
    try std.testing.expectEqual(@as(u32, 0x90000000), compiled.code[adrp_pg.?] & 0x9F000000);
    // An add-immediate (0x91000000 family), NOT a load.
    try std.testing.expectEqual(@as(u32, 0x91000000), compiled.code[add_pgoff.?] & 0xFF800000);
}

test "an f16 function now compiles on aarch64 (the reference f16 backend, no reject gate)" {
    // Real f16 lowering replaced the old rejection gate. A function that adds
    // two f16 values must now compile (it emits the S-form fadd plus the round-to-half
    // narrow/widen). The executable differentials in tests/native.zig prove correctness.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, f16_t);
    const y = try func.appendBlockParam(b, f16_t);
    const sum = try func.appendInst(b, f16_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    // The S-form fadd is followed by the round-to-half pair (fcvt h,s; fcvt s,h): the emitted
    // stream must contain both narrow and widen opcodes (register fields masked off).
    const rd_mask = ~@as(u32, 0x1f);
    var saw_narrow = false;
    var saw_widen = false;
    for (code) |w| {
        if (w & 0xFFFFFC00 == encode.fcvtHfromS(.x0, .x0) & rd_mask) saw_narrow = true;
        if (w & 0xFFFFFC00 == encode.fcvtSfromH(.x0, .x0) & rd_mask) saw_widen = true;
    }
    try std.testing.expect(saw_narrow);
    try std.testing.expect(saw_widen);
}

test "alignPadWords computes the nop count to reach a fetch-align boundary" {
    // 3 words in, 32-byte (8-word) alignment: 8 - 3 = 5 words of padding.
    try std.testing.expectEqual(@as(usize, 5), alignPadWords(3, 32));
    // Already on an 8-word boundary: no padding needed.
    try std.testing.expectEqual(@as(usize, 0), alignPadWords(8, 32));
    // fetch_align <= 4 (one word or less, or disabled): always a no-op.
    try std.testing.expectEqual(@as(usize, 0), alignPadWords(3, 4));
    try std.testing.expectEqual(@as(usize, 0), alignPadWords(3, 0));
}

test "machine shrinking cannot invalidate loop header alignment" {
    const allocator = std.testing.allocator;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(allocator);
    try words.appendSlice(allocator, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    var starts = [_]usize{ 0, 7 };
    var fixups = [_]Fixup{ .{ .at = 7, .target = 1, .adr_target = 7 }, .{ .at = 0, .target = 0, .word_target = 7, .cond = .eq } };
    var relocs = [_]Reloc{.{ .offset = 7, .symbol = "callee" }};
    var lines = [_]LineEntry{.{ .offset = 28, .line = 9 }};

    try restoreLoopAlignment(allocator, &words, &starts, &fixups, &relocs, &lines, &.{ false, true }, 32);

    try std.testing.expectEqual(@as(usize, 9), words.items.len);
    try std.testing.expectEqual(encode.nop(), words.items[7]);
    try std.testing.expectEqual(@as(u32, 8), words.items[8]);
    try std.testing.expectEqual(@as(usize, 8), starts[1]);
    try std.testing.expectEqual(@as(usize, 8), fixups[0].at);
    try std.testing.expectEqual(@as(?usize, 8), fixups[0].adr_target);
    try std.testing.expectEqual(@as(?usize, 8), fixups[1].word_target);
    try std.testing.expectEqual(@as(usize, 8), relocs[0].offset);
    try std.testing.expectEqual(@as(u32, 32), lines[0].offset);
}

test "intra-block predicate and use positions" {
    // V is defined and used ONLY in its def block (intra-splittable). W is defined in the entry
    // block and passed as an edge argument to a successor (not intra). X is defined in the entry
    // block but used by a normal instruction in a DIFFERENT block (not intra). This exercises the
    // liveness data the splitter needs, without changing any allocation decision.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const b0 = try func.appendBlock();
    const b1 = try func.appendBlock();
    const a = try func.appendBlockParam(b0, t);
    const bp = try func.appendBlockParam(b0, t);
    const p = try func.appendBlockParam(b1, t);

    const v = try func.appendInst(b0, t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = bp } });
    // V's sole use, in its own def block.
    _ = try func.appendInst(b0, t, .{ .arith = .{ .op = .add, .lhs = v, .rhs = bp } });
    const w = try func.appendInst(b0, t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = bp } });
    const x = try func.appendInst(b0, t, .{ .arith = .{ .op = .mul, .lhs = bp, .rhs = bp } });
    const cond = try func.appendInst(b0, bool_t, .{ .icmp = .{ .op = .le, .lhs = a, .rhs = bp } });
    // W flows to the successor as an edge argument on both branches.
    try func.appendIf(b0, cond, .{ .target = b1, .args = &.{w} }, .{ .target = b1, .args = &.{w} });

    // X is used by a normal instruction in b1, a different block than its def.
    const xuse = try func.appendInst(b1, t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = p } });
    func.setTerminator(b1, .{ .ret = ir.function.Ret.one(xuse) });

    var lin = try debugLiveness(allocator, &func);
    defer lin.deinit(allocator);

    try std.testing.expect(lin.is_intra[@backingInt(v)]);
    try std.testing.expect(!lin.is_intra[@backingInt(w)]);
    try std.testing.expect(!lin.is_intra[@backingInt(x)]);
    // Params are never intra-splittable.
    try std.testing.expect(!lin.is_intra[@backingInt(a)]);
    try std.testing.expect(!lin.is_intra[@backingInt(bp)]);
    try std.testing.expect(!lin.is_intra[@backingInt(p)]);

    // V's use positions are non-empty and strictly ascending.
    const vuses = lin.use_positions[@backingInt(v)];
    try std.testing.expect(vuses.len > 0);
    var i: usize = 1;
    while (i < vuses.len) : (i += 1) try std.testing.expect(vuses[i] > vuses[i - 1]);
}

test "nextUseAfter finds the first strictly-greater use" {
    try std.testing.expectEqual(@as(?u32, 9), nextUseAfter(&.{ 2, 5, 9 }, 5));
    try std.testing.expectEqual(@as(?u32, 5), nextUseAfter(&.{ 2, 5, 9 }, 2));
    try std.testing.expectEqual(@as(?u32, 2), nextUseAfter(&.{ 2, 5, 9 }, 0));
    try std.testing.expectEqual(@as(?u32, null), nextUseAfter(&.{ 2, 5, 9 }, 9));
    try std.testing.expectEqual(@as(?u32, null), nextUseAfter(&.{}, 0));
}

// ===========================================================================
// Wimmer bridge gap #7: a live-range split whose two adjacent segments are BOTH spill slots.
// `translateTransition` now builds a `.slot_to_slot` action instead of bailing `error.Unsupported`,
// and `emitSplitAction` expands it into reload-then-store through the class scratch.
//
// A NATURAL Wimmer allocation can never reach this shape on aarch64: `aarch64UseKind` makes EVERY
// operand use (including edge arguments) `must_have_register`, and `spillCurrent`'s only two call
// sites in `wimmer.zig`'s `allocateBlockedReg` either (a) split at a value's OWN next must-have use,
// which its next pop is then PROVEN to resolve into a register rather than a second self-spill
// (`current.firstUseAfter(current.start()) == current.start()` can never exceed any candidate's
// `next_use`, which is always `>= current.start()` too, so the "current is cheaper to spill" branch
// can never fire there), or (b) the "no evictable register" branch, which is only safe when
// `current.start()` is NOT itself a use (otherwise `spillCurrent`'s own
// `assert(u > current.start())` fires first, a separate PRE-EXISTING wimmer.zig limitation on
// same-position over-subscription, unrelated to this bridge gap). Empirically confirmed against two
// differential candidates (an asymmetric-use-gap pressure kernel, and a many-block-param loop
// header): the former always resolves reg -> slot -> reg, never slot -> slot, and the latter crashes
// the pre-existing over-subscription assert before ever reaching `translateAllocation`. So these tests
// exercise the exact mechanism (`emitSplitAction`'s `.slot_to_slot` arm) directly with a hand-built
// `SplitAction`, the same way the file's other low-level tests check exact encoded words rather than
// routing through a full differential compile.
// ===========================================================================

test "emitSplitAction .slot_to_slot expands to reload+store through the gpr scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .reg = .zr, .slot = 5, .move_from_slot = 2 };
    try emitSplitAction(allocator, &code, &func, 0, act);

    try std.testing.expectEqual(@as(usize, 2), code.items.len);
    try std.testing.expectEqual(encode.ldrOff(scratch_move, sp, 2 * 16), code.items[0]);
    try std.testing.expectEqual(encode.strOff(scratch_move, sp, 5 * 16), code.items[1]);
}

test "emitSplitAction .slot_to_slot expands to reload+store through the fpr scratch for a scalar float" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f64 });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    // A non-zero `spill_base` (as a real frame would have) proves the offset math threads through.
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .reg = .zr, .slot = 1, .move_from_slot = 3 };
    try emitSplitAction(allocator, &code, &func, 4, act);

    try std.testing.expectEqual(@as(usize, 2), code.items.len);
    try std.testing.expectEqual(encode.ldrFp(fp_move, sp, 4 + 3 * 16, true), code.items[0]);
    try std.testing.expectEqual(encode.strFp(fp_move, sp, 4 + 1 * 16, true), code.items[1]);
}

test "emitSplitAction .slot_to_slot round-trips a full 128-bit vector through the fpr scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, v4);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .reg = .zr, .slot = 7, .move_from_slot = 0 };
    try emitSplitAction(allocator, &code, &func, 0, act);

    try std.testing.expectEqual(@as(usize, 2), code.items.len);
    try std.testing.expectEqual(encode.ldrQ(fp_move, sp, 0 * 16), code.items[0]);
    try std.testing.expectEqual(encode.strQ(fp_move, sp, 7 * 16), code.items[1]);
}

test "matching edge moves cross critical-edge forwarding blocks" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const bool_t = try func.types.intern(.bool);
    const pred = try func.appendBlock();
    const left = try func.appendBlock();
    const right = try func.appendBlock();
    const left_target = try func.appendBlock();
    const right_target = try func.appendBlock();
    const cond = try func.appendBlockParam(pred, bool_t);
    try func.appendIf(pred, cond, .{ .target = left }, .{ .target = right });
    try func.setJump(left, left_target, &.{});
    try func.setJump(right, right_target, &.{});
    func.setTerminator(left_target, .{ .ret = ir.function.Ret.one(cond) });
    func.setTerminator(right_target, .{ .ret = ir.function.Ret.one(cond) });

    var left_moves = [_]EdgeMove{.{ .src = .{ .reg = .x1 }, .dst = .{ .reg = .x2 }, .class = 0 }};
    var right_moves = left_moves;
    var sets = [_]EdgeMoveSet{
        .{ .pred = left, .succ = left_target, .moves = &left_moves },
        .{ .pred = right, .succ = right_target, .moves = &right_moves },
    };
    var allocation = Allocation{ .edge_moves = &sets, .edge_move_driven = true };
    var alloca_off: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    var coalescable: std.ArrayList(usize) = .empty;
    var dead_source: std.ArrayList(usize) = .empty;
    const ctx = Ctx{
        .func = &func,
        .alloc = &allocation,
        .spill_base = 0,
        .alloca_base = 0,
        .alloca_off = &alloca_off,
        .coalescable_edge_moves = &coalescable,
        .dead_source_edge_moves = &dead_source,
        .block = pred,
    };
    const branch = func.opcode(func.blockInsts(pred)[0]).@"if";
    const matching = ctx.matchingEdgeMoves(branch.then, branch.@"else").?;
    try std.testing.expect(matching.lhs == &sets[0]);
    try std.testing.expect(matching.rhs == &sets[1]);
    matching.lhs.consumed = true;
    try std.testing.expectEqual(left_target, resolveTransparentTarget(&func, &allocation, left));
}

test "speculatable edge moves cross a forwarding block only with allocation proof" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const bool_t = try func.types.intern(.bool);
    const pred = try func.appendBlock();
    const forward = try func.appendBlock();
    const done = try func.appendBlock();
    const target = try func.appendBlock();
    const cond = try func.appendBlockParam(pred, bool_t);
    try func.appendIf(pred, cond, .{ .target = forward }, .{ .target = done });
    try func.setJump(forward, target, &.{});
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(cond) });
    func.setTerminator(target, .{ .ret = ir.function.Ret.one(cond) });

    var moves = [_]EdgeMove{.{
        .src = .{ .reg = .x1 },
        .dst = .{ .reg = .x2 },
        .class = 0,
        .destination_free_other_edges = true,
    }};
    var sets = [_]EdgeMoveSet{.{ .pred = forward, .succ = target, .moves = &moves }};
    var allocation = Allocation{ .edge_moves = &sets, .edge_move_driven = true };
    var alloca_off: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    var coalescable: std.ArrayList(usize) = .empty;
    var dead_source: std.ArrayList(usize) = .empty;
    const ctx = Ctx{
        .func = &func,
        .alloc = &allocation,
        .spill_base = 0,
        .alloca_base = 0,
        .alloca_off = &alloca_off,
        .coalescable_edge_moves = &coalescable,
        .dead_source_edge_moves = &dead_source,
        .block = pred,
    };
    const branch = func.opcode(func.blockInsts(pred)[0]).@"if";
    try std.testing.expect(ctx.speculatableEdgeMoves(branch.then) == &sets[0]);
    try std.testing.expect(Ctx.edgeMovesPreserveReg(&sets[0], .x1));
    try std.testing.expect(!Ctx.edgeMovesPreserveReg(&sets[0], .x2));
    moves[0].destination_free_other_edges = false;
    try std.testing.expect(ctx.speculatableEdgeMoves(branch.then) == null);
}

test "a hoisted loop value is placed before a transparent split entry" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const bool_t = try func.types.intern(.bool);
    const pred = try func.appendBlock();
    const done = try func.appendBlock();
    const header = try func.appendBlock();
    const split_entry = try func.appendBlock();
    const cond = try func.appendBlockParam(pred, bool_t);
    try func.appendIf(pred, cond, .{ .target = split_entry }, .{ .target = done });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(cond) });
    func.setTerminator(header, .{ .ret = ir.function.Ret.one(cond) });
    try func.setJump(split_entry, header, &.{});

    const allocation = Allocation{ .edge_move_driven = true };
    try std.testing.expectEqual(@as(?usize, @backingInt(pred)), visibleLoopEntry(&func, &allocation, @backingInt(split_entry)));
}

test "a scratch-routed edge cycle suppresses dead-source proofs" {
    const safe = [_]EdgeMove{
        .{ .src = .{ .reg = .x1 }, .dst = .{ .reg = .x2 }, .class = 0, .source_dead = true },
        .{ .src = .{ .reg = .x11 }, .dst = .{ .reg = .x1 }, .class = 0, .source_dead = true },
    };
    try std.testing.expect(allGprSourcesDead(&safe));

    const cycled = [_]EdgeMove{
        .{ .src = .{ .reg = .x2 }, .dst = .{ .reg = .x15 }, .class = 0 },
        .{ .src = .{ .reg = .x3 }, .dst = .{ .reg = .x2 }, .class = 0, .source_dead = true },
        .{ .src = .{ .reg = .x15 }, .dst = .{ .reg = .x3 }, .class = 0, .source_dead = true },
    };
    try std.testing.expect(!allGprSourcesDead(&cycled));
}

test "a barrier is rejected, not dropped like a prefetch" {
    // This backend compiles one thread of a scalar loop nest. There is nothing to
    // synchronize, so there is no honest lowering. A prefetch is a hint and is dropped; a
    // barrier is a memory-ordering requirement and is refused.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    try func.appendBarrier(e, .workgroup);
    func.setTerminator(e, .{ .ret = ir.function.Ret.one(x) });

    try std.testing.expectError(error.Unsupported, selectFunction(allocator, &func));
}

test "all low float formats and directions compile without mutating caller IR" {
    const allocator = std.testing.allocator;
    inline for ([_]ir.low_float.Format{ .bf16, .f8_e4m3, .f8_e5m2 }) |format| {
        inline for (.{ true, false }) |decode_direction| {
            var func = Function.init(allocator);
            defer func.deinit();
            const payload_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = format.payloadBits() } });
            const f32_t = try func.types.intern(.{ .float = .f32 });
            const block = try func.appendBlock();
            const source = try func.appendBlockParam(block, if (decode_direction) payload_t else f32_t);
            const conversion: ir.function.LowFloatConvert = .{ .value = source, .format = format };
            const result = try func.appendInst(block, if (decode_direction) f32_t else payload_t, if (decode_direction) .{ .decode_low_float = conversion } else .{ .encode_low_float = conversion });
            try func.addAttr(.{ .value = result }, .{ .custom = .{ .namespace = "test", .key = "preserve", .value = .flag } });
            func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
            const before = try std.fmt.allocPrint(allocator, "{f}", .{func});
            defer allocator.free(before);
            const bits_before = try ir.bitcode.encode(allocator, &func);
            defer allocator.free(bits_before);
            const code = try selectFunction(allocator, &func);
            allocator.free(code);
            const after = try std.fmt.allocPrint(allocator, "{f}", .{func});
            defer allocator.free(after);
            const bits_after = try ir.bitcode.encode(allocator, &func);
            defer allocator.free(bits_after);
            try std.testing.expectEqualStrings(before, after);
            try std.testing.expectEqualSlices(u8, bits_before, bits_after);
        }
    }
}

test "an atomic is rejected, not dropped like a prefetch" {
    // This backend has no LSE or load-exclusive lowering, so there is no honest form. Both
    // IR forms are refused, and refusing must not be a panic: the reduction form has no
    // result, so a bare `.?` on the way to the lowering switch would trap instead.
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |reading| {
        var func = Function.init(allocator);
        defer func.deinit();
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const ptr_t = try func.types.ptrGlobal();
        const e = try func.appendBlock();
        const p = try func.appendBlockParam(e, ptr_t);
        const x = try func.appendBlockParam(e, i32_t);
        const rmw: ir.function.AtomicRmw = .{ .op = .add, .ptr = p, .value = x, .ordering = .relaxed, .scope = .device };
        if (reading) {
            _ = try func.appendAtomicRmw(e, rmw);
        } else {
            try func.appendAtomicRmwStmt(e, rmw);
        }
        func.setTerminator(e, .{ .ret = ir.function.Ret.one(x) });

        try std.testing.expectError(error.Unsupported, selectFunction(allocator, &func));
    }
}

test "a multiply fused into the next add keeps its operands live to the add" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f64_t = try func.types.intern(.{ .float = .f64 });
    const block = try func.appendBlock();
    const x = try func.appendBlockParam(block, f64_t);
    const y = try func.appendBlockParam(block, f64_t);
    const c = try func.appendBlockParam(block, f64_t);
    const product = try func.appendInst(block, f64_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
    const sum = try func.appendInst(block, f64_t, .{ .arith = .{ .op = .sub, .lhs = product, .rhs = c } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(sum) });

    try std.testing.expect(aarch64LateRead(&aarch64_reg_ctx, &func, func.definingInst(product).?, x));
    try std.testing.expect(!aarch64LateRead(&aarch64_reg_ctx, &func, func.definingInst(sum).?, c));
}

test "Apple ABI gives mixed overflow arguments one packed stack area" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const f64_t = try func.types.intern(.{ .float = .f64 });
    const block = try func.appendBlock();
    var values: [19]Value = undefined;
    for (values[0..8]) |*value| value.* = try func.appendBlockParam(block, i32_t);
    for (values[8..16]) |*value| value.* = try func.appendBlockParam(block, f64_t);
    values[16] = try func.appendBlockParam(block, i8_t); // first gpr overflow: +0, size 1
    values[17] = try func.appendBlockParam(block, i8_t); // second gpr overflow: +1, size 1
    values[18] = try func.appendBlockParam(block, f64_t); // first fpr overflow: +8, size 8
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(values[18]) });

    var locs: [values.len]ArgLoc = undefined;
    var offsets: [values.len]u15 = undefined;
    computeArgLocs(&func, &values, &locs, false);
    try std.testing.expectEqual(@as(usize, 16), computeAppleStackOffsets(&func, &values, &locs, &offsets, false, 0, false));
    try std.testing.expectEqual(@as(u15, 0), offsets[16]);
    try std.testing.expectEqual(@as(u15, 1), offsets[17]);
    try std.testing.expectEqual(@as(u15, 8), offsets[18]);
}

test "Apple ABI emits and reserves a packed ninth floating call argument" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const target = try func.appendBlockParam(block, ptr_t);
    var args: [9]Value = undefined;
    for (&args, 0..) |*arg, i| arg.* = try func.appendInst(block, f32_t, .{ .fconst = @floatFromInt(i + 1) });
    const result = try func.appendCallIndirect(block, f32_t, target, &args);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });

    try std.testing.expectEqual(@as(usize, 4), maxAppleCallBytes(&func));
    var compiled = try compileFunction(allocator, &func, .{ .abi = .apple });
    defer compiled.deinit(allocator);
    try std.testing.expect(compiled.code.len > 0);
}

test "SWAR population count selects NEON and preserves independent users" {
    const testing = std.testing;
    const allocator = testing.allocator;
    for ([_]u16{ 32, 64 }) |bits| {
        var f = Function.init(allocator);
        defer f.deinit();
        const t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = bits } });
        const b = try f.appendBlock();
        const input = try f.appendBlockParam(b, t);
        const h = struct {
            fn imm(func: *Function, block: Block, ty: ir.types.Type, op: ir.function.BinOp, x: Value, k: i64) !Value {
                const c = try func.appendInst(block, ty, .{ .iconst = k });
                return func.appendInst(block, ty, .{ .arith = .{ .op = op, .lhs = x, .rhs = c } });
            }
            fn bin(func: *Function, block: Block, ty: ir.types.Type, op: ir.function.BinOp, x: Value, y: Value) !Value {
                return func.appendInst(block, ty, .{ .arith = .{ .op = op, .lhs = x, .rhs = y } });
            }
        };
        const wide = bits == 64;
        const shift1 = try h.imm(&f, b, t, .shr, input, 1);
        const masked = try h.imm(&f, b, t, .bit_and, shift1, if (wide) 0x5555555555555555 else 0x55555555);
        var x = try h.bin(&f, b, t, .sub, input, masked);
        const lo = try h.imm(&f, b, t, .bit_and, x, if (wide) 0x3333333333333333 else 0x33333333);
        const hi = try h.imm(&f, b, t, .bit_and, try h.imm(&f, b, t, .shr, x, 2), if (wide) 0x3333333333333333 else 0x33333333);
        x = try h.bin(&f, b, t, .add, lo, hi);
        x = try h.bin(&f, b, t, .add, x, try h.imm(&f, b, t, .shr, x, 4));
        x = try h.imm(&f, b, t, .bit_and, x, if (wide) 0x0f0f0f0f0f0f0f0f else 0x0f0f0f0f);
        x = try h.imm(&f, b, t, .mul, x, if (wide) 0x0101010101010101 else 0x01010101);
        const pop = try h.imm(&f, b, t, .shr, x, if (wide) 56 else 24);
        // The source remains live too, and a software intermediate has a
        // separate user. Lowering must retain both dependencies.
        const total = try h.bin(&f, b, t, .add, pop, shift1);
        const result = try h.bin(&f, b, t, .bit_xor, total, input);
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(result) });
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        try testing.expect(std.mem.indexOfScalar(u32, compiled.code, encode.cnt8B(fp_spill_op[0], fp_spill_op[0])) != null);
        if (@import("builtin").cpu.arch == .aarch64) {
            var buffer = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer buffer.deinit();
            const Fn = *const fn (u64) callconv(.c) u64;
            const call = buffer.entry(Fn, 0);
            const mask: u64 = if (wide) std.math.maxInt(u64) else std.math.maxInt(u32);
            var rng: u64 = 1;
            for (0..10000) |i| {
                rng = rng *% 6364136223846793005 +% 1;
                const n = (if (i == 0) 0 else if (i == 1) mask else rng) & mask;
                const expected = ((@as(u64, @popCount(n)) +% (n >> 1)) ^ n) & mask;
                try testing.expectEqual(expected, call(n));
            }
        }
    }
}

test "integer multiply-add and multiply-subtract preserve scalar operands" {
    const allocator = std.testing.allocator;
    for ([_]u16{ 32, 64 }) |bits| {
        for ([_]ir.function.BinOp{ .add, .sub }) |op| {
            var f = Function.init(allocator);
            defer f.deinit();
            const t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = bits } });
            const b = try f.appendBlock();
            const x = try f.appendBlockParam(b, t);
            const y = try f.appendBlockParam(b, t);
            const c = try f.appendBlockParam(b, t);
            const product = try f.appendInst(b, t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
            const result = try f.appendInst(b, t, .{ .arith = .{ .op = op, .lhs = c, .rhs = product } });
            f.setTerminator(b, .{ .ret = ir.function.Ret.one(result) });
            try std.testing.expect(fusesIntoNextArith(&f, f.blockInsts(b), 0));
            var compiled = try compileFunction(allocator, &f, .{});
            defer compiled.deinit(allocator);
            if (@import("builtin").cpu.arch == .aarch64) {
                var buffer = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
                defer buffer.deinit();
                const Fn = *const fn (u64, u64, u64) callconv(.c) u64;
                const call = buffer.entry(Fn, 0);
                const mask: u64 = if (bits == 64) std.math.maxInt(u64) else std.math.maxInt(u32);
                var rng: u64 = 1;
                for (0..1000) |_| {
                    rng = rng *% 6364136223846793005 +% 1;
                    const a = rng & mask;
                    const d = (rng >> 17) & mask;
                    const acc = (rng *% 17) & mask;
                    const expected = (if (op == .add) acc +% (a *% d) else acc -% (a *% d)) & mask;
                    try std.testing.expectEqual(expected, call(a, d, acc));
                }
            }
        }
    }
}

test "move-free non-loop conditionals fall through for flags and boolean branches" {
    const allocator = std.testing.allocator;
    for (0..4) |mode| {
        var f = Function.init(allocator);
        defer f.deinit();
        const i32t = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const bt = try f.types.intern(.bool);
        const entry = try f.appendBlock();
        const yes = try f.appendBlock();
        const no = try f.appendBlock();
        const predicate = try f.appendBlockParam(entry, if (mode == 1) bt else i32t);
        const value = try f.appendBlockParam(entry, i32t);
        const condition = if (mode == 1) predicate else cmp: {
            const zero = try f.appendInst(entry, i32t, .{ .iconst = 0 });
            break :cmp try f.appendInst(entry, bt, .{ .icmp = .{ .op = if (mode == 0) .lt else if (mode == 2) .eq else .ne, .lhs = predicate, .rhs = zero } });
        };
        try f.appendIf(entry, condition, .{ .target = yes }, .{ .target = no });
        const plus = try f.appendArithImm(yes, i32t, .add, value, 5);
        const minus = try f.appendArithImm(no, i32t, .sub, value, 7);
        f.setTerminator(yes, .{ .ret = ir.function.Ret.one(plus) });
        f.setTerminator(no, .{ .ret = ir.function.Ret.one(minus) });
        var direct = try compileFunction(allocator, &f, .{});
        defer direct.deinit(allocator);
        var conservative = try compileFunction(allocator, &f, .{ .direct_fallthrough = false });
        defer conservative.deinit(allocator);
        try std.testing.expect(direct.code.len < conservative.code.len);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(direct.code));
            defer code.deinit();
            const Fn = *const fn (u32, i32) callconv(.c) i32;
            const call = code.entry(Fn, 0);
            for ([_]u32{ 0, 1, 0xffffffff }) |pred| {
                if (mode == 1 and pred > 1) continue;
                const taken = if (mode == 0) @as(i32, @bitCast(pred)) < 0 else if (mode == 2) pred == 0 else pred != 0;
                for ([_]i32{ -100, 0, 100 }) |input| {
                    try std.testing.expectEqual(if (taken) input + 5 else input - 7, call(pred, input));
                }
            }
        }
    }
}

test "loads widen to 64 bits with the original signedness and access width" {
    const allocator = std.testing.allocator;
    for ([_]u16{ 8, 16, 32 }) |bits| for ([_]bool{ false, true }) |signed| {
        var f = Function.init(allocator);
        defer f.deinit();
        const small = try f.types.intern(.{ .int = .{ .signedness = if (signed) .signed else .unsigned, .bits = bits } });
        const wide = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
        const ptr = try f.types.ptrGlobal();
        const b = try f.appendBlock();
        const address = try f.appendBlockParam(b, ptr);
        const loaded = try f.appendInst(b, small, .{ .load = .{ .ptr = address } });
        const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = loaded } });
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(extended) });
        try std.testing.expectEqual(!signed, loadAlreadyExtended(&f, loaded));
        var compiled = try compileFunction(allocator, &f, .{ .sign_extend_loads = true });
        defer compiled.deinit(allocator);
        if (!signed or bits == 32) {
            // No bitfield extension remains after the already-extending load.
            for (compiled.code) |word| try std.testing.expect(word & 0x1f800000 != 0x13000000);
        }
        if (signed and bits == 32) {
            var found = false;
            for (compiled.code) |word| found = found or word & 0xffc00000 == 0xb9800000;
            try std.testing.expect(found);
        }
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn (*const u64) callconv(.c) i64, 0);
            for ([_]u64{ 0, 1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff, 0xffffffffffffffff }) |input| {
                const shift: u6 = @intCast(64 - bits);
                const expected = if (signed) @as(i64, @bitCast(input << shift)) >> shift else @as(i64, @intCast(input & ((@as(u64, 1) << @intCast(bits)) - 1)));
                try std.testing.expectEqual(expected, call(&input));
            }
        }
    };
}

test "zero extension through block parameters requires every incoming edge" {
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |raw_edge| {
        var f = Function.init(allocator);
        defer f.deinit();
        const u32t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const u64t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const bt = try f.types.intern(.bool);
        const entry = try f.appendBlock();
        const yes = try f.appendBlock();
        const no = try f.appendBlock();
        const join = try f.appendBlock();
        const seed = try f.appendBlockParam(entry, u32t);
        const flag = try f.appendBlockParam(entry, bt);
        try f.appendIf(entry, flag, .{ .target = yes }, .{ .target = no });
        const first = try f.appendArithImm(yes, u32t, .bit_and, seed, 65535);
        const second = try f.appendArithImm(no, u32t, .bit_and, seed, 255);
        try f.setJump(yes, join, &.{first});
        try f.setJump(no, join, &.{if (raw_edge) seed else second});
        const merged = try f.appendBlockParam(join, u32t);
        const extended = try f.appendInst(join, u64t, .{ .convert = .{ .value = merged } });
        f.setTerminator(join, .{ .ret = ir.function.Ret.one(extended) });
        try std.testing.expectEqual(!raw_edge, integerAlreadyZeroExtended(&f, merged, 6));
        try std.testing.expect(!integerAlreadyZeroExtended(&f, seed, 6));
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            // Deliberately poison the ABI parameter's upper bits. They are not
            // part of the u32 value and must never leak into the widened result.
            const call = code.entry(*const fn (u64, u64) callconv(.c) u64, 0);
            for ([_]u64{ 0, 0x12345678, 0x80000000, 0xffffffffffffffff }) |input| for ([_]u64{ 0, 1 }) |flag_value| {
                const mask: u64 = if (flag_value != 0) 65535 else if (raw_edge) 0xffffffff else 255;
                try std.testing.expectEqual(input & mask, call(input, flag_value));
            };
        }
    }
}

test "widening shifts ignore poisoned upper bits and preserve independent converts" {
    const allocator = std.testing.allocator;
    for ([_]u16{ 8, 16, 32 }) |bits| for ([_]bool{ false, true }) |signed| for ([_]u6{ 1, 2, 8, 31, 32, 55, 63 }) |amount| for ([_]bool{ false, true }) |independent| {
        var f = Function.init(allocator);
        defer f.deinit();
        const small = try f.types.intern(.{ .int = .{ .signedness = if (signed) .signed else .unsigned, .bits = bits } });
        const wide = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const b = try f.appendBlock();
        const input = try f.appendBlockParam(b, small);
        const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = input } });
        const shifted = if (independent) try f.appendArithImm(b, wide, .shl, extended, amount) else blk: {
            const count = try f.appendInst(b, wide, .{ .iconst = amount });
            break :blk try f.appendInst(b, wide, .{ .arith = .{ .op = .shl, .lhs = extended, .rhs = count } });
        };
        const result = if (independent) try f.appendInst(b, wide, .{ .arith = .{ .op = .add, .lhs = shifted, .rhs = extended } }) else shifted;
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(result) });
        var lowered = try f.clone(allocator);
        defer lowered.deinit();
        try lowerWideningShifts(allocator, &lowered);
        try std.testing.expectEqual(!signed and @as(u16, amount) + bits <= 64, wideningShiftAmount(&lowered, lowered.definingInst(shifted).?) != null);
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn (u64) callconv(.c) u64, 0);
            for ([_]u64{ 0, 1, 0x80, 0xffff, 0x80000000, 0xffffffff, 0xdeadbeef12345678, 0xffffffffffffffff }) |value| {
                const distance: u6 = @intCast(64 - bits);
                const ext = if (signed) @as(u64, @bitCast(@as(i64, @bitCast(value << distance)) >> distance)) else value & ((@as(u64, 1) << @intCast(bits)) - 1);
                const expected = (ext << amount) +% (if (independent) ext else 0);
                try std.testing.expectEqual(expected, call(value));
            }
        }
    };
}

test "indexed byte loads keep both inputs live and preserve shared addresses" {
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |shared| for ([_]bool{ false, true }) |reverse| {
        var f = Function.init(allocator);
        defer f.deinit();
        const ptr = try f.types.ptrGlobal();
        const u8t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
        const u64t = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const b = try f.appendBlock();
        const base = try f.appendBlockParam(b, ptr);
        const index = try f.appendBlockParam(b, u64t);
        const address = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = if (reverse) index else base, .rhs = if (reverse) base else index } });
        const loaded = try f.appendInst(b, u8t, .{ .load = .{ .ptr = address } });
        const extended = try f.appendInst(b, u64t, .{ .convert = .{ .value = loaded } });
        const result = if (shared) blk: {
            const second = try f.appendInst(b, u8t, .{ .load = .{ .ptr = address } });
            const second_wide = try f.appendInst(b, u64t, .{ .convert = .{ .value = second } });
            break :blk try f.appendInst(b, u64t, .{ .arith = .{ .op = .add, .lhs = extended, .rhs = second_wide } });
        } else extended;
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(result) });
        try std.testing.expectEqual(!shared, indexedIntegerLoad(&f, f.definingInst(loaded).?) != null);
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        var indexed: usize = 0;
        for (compiled.code) |word| if (word & 0xffe0fc00 == 0x38606800) {
            indexed += 1;
        };
        try std.testing.expectEqual(@as(usize, if (shared) 0 else 1), indexed);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn ([*]const u8, u64) callconv(.c) u64, 0);
            var data: [256]u8 = undefined;
            for (&data, 0..) |*byte, i| byte.* = @truncate(i * 71 + 129);
            for (0..data.len) |i| try std.testing.expectEqual(@as(u64, data[i]) * (if (shared) @as(u64, 2) else 1), call(&data, i));
        }
    };
}

test "indexed word loads preserve signed and unsigned widening" {
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |signed| {
        var f = Function.init(allocator);
        defer f.deinit();
        const ptr = try f.types.ptrGlobal();
        const word = try f.types.intern(.{ .int = .{ .signedness = if (signed) .signed else .unsigned, .bits = 32 } });
        const wide = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const b = try f.appendBlock();
        const base = try f.appendBlockParam(b, ptr);
        const index = try f.appendBlockParam(b, wide);
        const address = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = index } });
        const loaded = try f.appendInst(b, word, .{ .load = .{ .ptr = address } });
        const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = loaded } });
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(extended) });
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        var indexed: usize = 0;
        for (compiled.code) |instruction| if (instruction & 0xffe0fc00 == 0xb8606800) {
            indexed += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), indexed);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn ([*]const u32, u64) callconv(.c) u64, 0);
            const data = [_]u32{ 0, 1, 0x12345678, 0x7fffffff, 0x80000000, 0xffffffff };
            for (data, 0..) |value, i| {
                const expected = if (signed) @as(u64, @bitCast(@as(i64, @as(i32, @bitCast(value))))) else @as(u64, value);
                try std.testing.expectEqual(expected, call(&data, i * 4));
            }
        }
    }
}

test "unsigned word arithmetic widening ignores poisoned upper input bits" {
    const allocator = std.testing.allocator;
    for ([_]ir.function.BinOp{ .add, .sub, .mul, .div, .rem, .bit_and, .bit_or, .bit_xor, .shl, .shr }) |op| for ([_]bool{ false, true }) |immediate| {
        var f = Function.init(allocator);
        defer f.deinit();
        const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const wide = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const b = try f.appendBlock();
        const a = try f.appendBlockParam(b, word);
        const rhs = try f.appendBlockParam(b, word);
        const result = if (immediate) try f.appendArithImm(b, word, op, a, 7) else try f.appendInst(b, word, .{ .arith = .{ .op = op, .lhs = a, .rhs = rhs } });
        const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = result } });
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(extended) });
        try std.testing.expect(integerAlreadyZeroExtended(&f, result, 6));
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn (u64, u64) callconv(.c) u64, 0);
            for ([_]u64{ 0, 1, 0x80000000, 0xffffffff, 0xdeadbeef12345678, 0xffffffffffffffff }) |input| {
                const x: u32 = @truncate(input);
                const shift: u5 = 7;
                const expected: u32 = switch (op) {
                    .add => x +% 7,
                    .sub => x -% 7,
                    .mul => x *% 7,
                    .div => x / 7,
                    .rem => x % 7,
                    .bit_and => x & 7,
                    .bit_or => x | 7,
                    .bit_xor => x ^ 7,
                    .shl => x << shift,
                    .shr => x >> shift,
                    else => unreachable,
                };
                try std.testing.expectEqual(@as(u64, expected), call(input, 0xdeadbeef00000007));
            }
        }
    };
}

test "scaled word loads ignore upper index bits and retain independent scaled uses" {
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |independent| {
        var f = Function.init(allocator);
        defer f.deinit();
        const ptr = try f.types.ptrGlobal();
        const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const wide = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
        const b = try f.appendBlock();
        const base = try f.appendBlockParam(b, ptr);
        const index = try f.appendBlockParam(b, word);
        const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = index } });
        const scaled = try f.appendArithImm(b, wide, .shl, extended, 2);
        const address = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = scaled } });
        const loaded = try f.appendInst(b, word, .{ .load = .{ .ptr = address } });
        const loaded_wide = try f.appendInst(b, wide, .{ .convert = .{ .value = loaded } });
        const result = if (independent) try f.appendInst(b, wide, .{ .arith = .{ .op = .add, .lhs = loaded_wide, .rhs = scaled } }) else loaded_wide;
        f.setTerminator(b, .{ .ret = ir.function.Ret.one(result) });
        var compiled = try compileFunction(allocator, &f, .{});
        defer compiled.deinit(allocator);
        var indexed: usize = 0;
        for (compiled.code) |instruction| if (instruction & 0xffe0fc00 == 0xb8605800) {
            indexed += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), indexed);
        if (@import("builtin").cpu.arch == .aarch64) {
            var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
            defer code.deinit();
            const call = code.entry(*const fn ([*]const u32, u64) callconv(.c) u64, 0);
            const data = [_]u32{ 0, 1, 0x12345678, 0x7fffffff, 0x80000000, 0xffffffff };
            for (data, 0..) |value, i| try std.testing.expectEqual(@as(u64, value) + (if (independent) i * 4 else 0), call(&data, 0xdeadbeef00000000 | i));
        }
    }
}

test "indexed folding preserves an existing folded immediate displacement" {
    const allocator = std.testing.allocator;
    var f = Function.init(allocator);
    defer f.deinit();
    const ptr = try f.types.ptrGlobal();
    const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const wide = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } });
    const b = try f.appendBlock();
    const base = try f.appendBlockParam(b, ptr);
    const index = try f.appendBlockParam(b, wide);
    const sum = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = index } });
    const address = try f.appendArithImm(b, ptr, .add, sum, 8);
    const loaded = try f.appendInst(b, word, .{ .load = .{ .ptr = address } });
    f.setTerminator(b, .{ .ret = ir.function.Ret.one(loaded) });
    var compiled = try compileFunction(allocator, &f, .{});
    defer compiled.deinit(allocator);
    if (@import("builtin").cpu.arch == .aarch64) {
        var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
        defer code.deinit();
        const call = code.entry(*const fn ([*]const u32, u64) callconv(.c) u32, 0);
        const data = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
        for (0..6) |i| try std.testing.expectEqual(data[i + 2], call(&data, i * 4));
    }
}

test "signed indexed bytes preserve negative values across widening" {
    const allocator = std.testing.allocator;
    var f = Function.init(allocator);
    defer f.deinit();
    const ptr = try f.types.ptrGlobal();
    const byte = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const wide = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const b = try f.appendBlock();
    const base = try f.appendBlockParam(b, ptr);
    const index = try f.appendBlockParam(b, wide);
    const address = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = index } });
    const loaded = try f.appendInst(b, byte, .{ .load = .{ .ptr = address } });
    const extended = try f.appendInst(b, wide, .{ .convert = .{ .value = loaded } });
    f.setTerminator(b, .{ .ret = ir.function.Ret.one(extended) });
    var compiled = try compileFunction(allocator, &f, .{});
    defer compiled.deinit(allocator);
    var indexed: usize = 0;
    for (compiled.code) |instruction| if (instruction & 0xffe0fc00 == 0x38e06800) {
        indexed += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), indexed);
    if (@import("builtin").cpu.arch == .aarch64) {
        var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(compiled.code));
        defer code.deinit();
        const call = code.entry(*const fn ([*]const i8, i64) callconv(.c) i64, 0);
        var data: [256]i8 = undefined;
        for (&data, 0..) |*v, i| v.* = @bitCast(@as(u8, @intCast(i)));
        for (data, 0..) |value, i| try std.testing.expectEqual(@as(i64, value), call(&data, @intCast(i)));
    }
}

test "move-free taken edges branch directly when neither successor is next" {
    const allocator = std.testing.allocator;
    var f = Function.init(allocator);
    defer f.deinit();
    const t = try f.types.intern(.{ .int = .{ .bits = 32, .signedness = .signed } });
    const bt = try f.types.intern(.bool);
    const entry = try f.appendBlock();
    const tail = try f.appendBlock();
    const yes = try f.appendBlock();
    const no = try f.appendBlock();
    const value = try f.appendBlockParam(entry, t);
    const flag = try f.appendBlockParam(entry, bt);
    try f.appendIf(entry, flag, .{ .target = yes }, .{ .target = no });
    const minus = try f.appendArithImm(tail, t, .sub, value, 7);
    f.setTerminator(tail, .{ .ret = ir.function.Ret.one(minus) });
    const plus = try f.appendArithImm(yes, t, .add, value, 5);
    f.setTerminator(yes, .{ .ret = ir.function.Ret.one(plus) });
    try f.setJump(no, tail, &.{});
    var direct = try compileFunction(allocator, &f, .{});
    defer direct.deinit(allocator);
    var conservative = try compileFunction(allocator, &f, .{ .direct_fallthrough = false });
    defer conservative.deinit(allocator);
    try std.testing.expect(direct.code.len < conservative.code.len);
    if (@import("builtin").cpu.arch == .aarch64) {
        var code = try @import("jit.zig").CodeBuffer.map(std.mem.sliceAsBytes(direct.code));
        defer code.deinit();
        const call = code.entry(*const fn (i32, u32) callconv(.c) i32, 0);
        for ([_]i32{ -100, 0, 100 }) |input| for ([_]u32{ 0, 1 }) |condition| {
            try std.testing.expectEqual(if (condition != 0) input + 5 else input - 7, call(input, condition));
        };
    }
}
