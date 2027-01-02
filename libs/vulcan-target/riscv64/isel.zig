//! RISC-V instruction selection and register allocation. This module lowers a
//! low-profile Vulcan function to machine words. It handles integer, float,
//! and RVV-vector arithmetic, control flow, calls, and memory access. It uses
//! a liveness-based linear-scan allocator and stack spilling.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("encode.zig");
const emit = @import("emit.zig");
const schedule = @import("schedule.zig");
const layout = @import("vulcan-opt").layout;
const loops = @import("vulcan-opt").loops;
const dce = @import("vulcan-opt").dce;
const pass = @import("vulcan-opt").pass;
const dominators = @import("vulcan-opt").dominators;
const mm = @import("vulcan-opt").microarch;
const wimmer = @import("../wimmer.zig");
const addrfold = @import("../addrfold.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const BinOp = ir.function.BinOp;
const Reg = encode.Reg;
const FReg = encode.FReg;

/// Where an integer value lives at a given program point: a register or a stack spill slot. A
/// whole-life value has one location for its entire range (today's `int`/`int_spill`). A split
/// value has several locations, selected by position through `segments`.
const IntLoc = union(enum) { reg: Reg, slot: u32 };

/// Where a scalar-float value lives at a given program point: a float register or a stack spill slot.
/// This is the float-class analogue of `IntLoc`. The default riscv64 allocator never splits a float
/// value (only int splitting exists), so `floatLocationAt` always falls back to `float`/`float_spill`.
/// This type stays unused on the default path. Only the shared Wimmer translation produces a split
/// float value (a `float_segments` list).
const FloatLoc = union(enum) { reg: FReg, slot: u32 };

/// Where an RVV vector value lives at a given program point: a vector register or a 16-byte stack
/// spill slot. This is the vector-class analogue of `IntLoc`/`FloatLoc`. The default riscv64 allocator
/// never splits a vector value, so `vectorLocationAt` always falls back to `vector`/`vector_spill` and
/// this type stays unused on the default path. Only the shared Wimmer translation produces a split
/// vector value (a `vector_segments` list). This is how a vector live across a call gets spilled and
/// reloaded.
const VectorLoc = union(enum) { reg: VReg, slot: u32 };

/// Where an et-soc VPU vector value lives at a given program point: a VPU vector register (an FReg in
/// the f16..f27 partition) or a 32-byte stack spill slot. This is the VPU-class analogue of
/// `VectorLoc`. The default riscv64 allocator never splits a VPU value, so `vpuLocationAt` always
/// falls back to `vpu_vector`/`vpu_vector_spill` and this type stays unused on the default path. Only
/// the shared Wimmer translation produces a split VPU value (a `vpu_segments` list). This is how a VPU
/// value live across a call gets spilled and reloaded (every f16..f27 register is caller-saved).
const VpuLoc = union(enum) { reg: FReg, slot: u32 };

/// One piece of a split integer value's life: the value lives in `loc` from position `from` until
/// the next segment (or, for the last one, to the end of its range). `segments[0].from` is the
/// value's def position, so a lookup at any position at or after the def resolves to some segment.
const Segment = struct { from: usize, loc: IntLoc };

/// One piece of a split scalar-float value's life. The float-class analogue of `Segment`, held in
/// `float_segments` and resolved by `floatLocationAt`. Only the shared Wimmer translation produces
/// these (the native allocator never splits a float).
const FloatSegment = struct { from: usize, loc: FloatLoc };

/// One piece of a split RVV vector value's life. The vector-class analogue of `Segment`, held in
/// `vector_segments` and resolved by `vectorLocationAt`. Only the shared Wimmer translation produces
/// these (the native allocator never splits a vector). A vector live across a call is expressed as a
/// register segment, then a spill-slot segment over the call, then a register segment again.
const VectorSegment = struct { from: usize, loc: VectorLoc };

/// One piece of a split et-soc VPU vector value's life. The VPU-class analogue of `VectorSegment`,
/// held in `vpu_segments` and resolved by `vpuLocationAt`. Only the shared Wimmer translation produces
/// these (the native allocator never splits a VPU value). A VPU value live across a call is expressed
/// as a register segment, then a spill-slot segment over the call, then a register segment again.
const VpuSegment = struct { from: usize, loc: VpuLoc };

/// A store, reload, or register move to emit at position `at`. The allocator produces this when it
/// splits a value's live range. `class` selects the register file: 0 = integer (sd/ld/mv on
/// `spill_base`), 1 = scalar float (fsd|fsw / fld|flw / fmv on `float_spill_base`), 2 = RVV vector
/// (vse32/vle32/vmv.v.v on `vspill_base`, address computed into `spill_scratch1`), 3 = et-soc VPU
/// vector (fsw.ps/flw.ps on `vpu_vspill_base`, a reg-to-reg move routed through the `vpu_pack_base`
/// scratch, since the VPU has no packed register move).
/// A `.store` writes the value's register to its slot at a split boundary.
/// A `.reload` brings the slot back into a register (the second-chance re-home).
/// A `.move` copies one register into another (a register-to-register re-home). Only the shared
/// Wimmer translation produces a `.move`.
/// A `.slot_to_slot` re-homes a spilled value from `move_from_slot` to `slot`, without ever giving it
/// a value register. This mirrors the aarch64 and x86_64 backends. `emitSplitAction` expands it into
/// a reload-then-store pair through the class scratch (int `spill_scratch0`, float `float_scratch` or
/// `float_spill_scratch0_vpu`, RVV `vector_scratch`, VPU `float_scratch`). So `reg`/`freg`/`vreg` stay
/// at their defaults and this kind never reads them.
/// The native `allocateRegisters` function only ever produces class-0 `.store`/`.reload` actions. It
/// leaves every added field at its default, so emission stays byte-identical.
/// `.move`, class 1, class 2, class 3, and `.slot_to_slot` are reachable only through the shared
/// Wimmer translation. Per the shared `wimmer.zig` invariant, `orderMoves` expands every
/// slot-to-slot shuffle through the class scratch before it ever becomes an `Action`. So
/// `.slot_to_slot` never actually reaches this backend through `walloc.actions` today. The arm stays
/// for defensive completeness, and a unit test covers one case per class.
/// The emission loop drains these actions in `at` order (see `emitSplitAction`).
const SplitAction = struct {
    at: usize,
    kind: enum { store, reload, move, slot_to_slot },
    /// 0 = integer file (`reg`/`from_reg`), 1 = scalar-float file (`freg`/`from_freg`), 2 = RVV vector
    /// (`vreg`/`from_vreg`), 3 = et-soc VPU vector (`freg`/`from_freg`, the FReg partition f16..f27).
    class: u8 = 0,
    value: Value,
    /// Integer store source / reload or move destination (class 0).
    reg: Reg = .x0,
    /// Float store source / reload or move destination (class 1 scalar float, and class 3 VPU vector:
    /// both ride the FReg file, disambiguated by `class`, never by index).
    freg: FReg = .f0,
    /// Vector store source / reload or move destination (class 2).
    vreg: VReg = .v0,
    /// Move source register. `reg`/`freg`/`vreg` is the destination. Class picks which is read.
    from_reg: Reg = .x0,
    from_freg: FReg = .f0,
    from_vreg: VReg = .v0,
    slot: u32 = 0,
    /// The source slot of a `.slot_to_slot` re-home. `slot` is the destination. Produced only by the
    /// shared Wimmer translation.
    move_from_slot: u32 = 0,
};

/// One precomputed control-flow-edge move (the shared Wimmer path only), translated from a
/// `wimmer.Move`. It shuffles `src` into `dst` within `class` (0 int, 1 scalar float, 2 RVV vector, 3
/// et-soc VPU vector). The register index is stored raw and decoded to a `Reg`/`FReg`/`VReg` per class
/// at emission. The shared allocator already orders these into a valid parallel-move sequence: it
/// reads every source before it is overwritten, breaks cycles, and routes any slot-to-slot shuffle
/// through the class scratch. So the emitter replays them op-by-op with no reordering. `d64` gives
/// the slot width of a class-1 move: true for f64, false for f32 and f16 (held in 32 bits).
const EdgeLoc = union(enum) { reg: u16, slot: u32 };
const EdgeMove = struct { class: u8, src: EdgeLoc, dst: EdgeLoc, d64: bool = false };

/// The ordered move list on one control-flow edge `pred -> succ` (translated from `wimmer.EdgeMoves`).
/// Keyed by the block pair so the `.jump` emission can find the moves for the edge it lowers.
const EdgeMoveSet = struct { pred: Block, succ: Block, moves: []EdgeMove };

/// Register-file assignment. A value lives in an int, float, or vector register,
/// or (when the file is exhausted) spills to a numbered stack slot.
const Allocation = struct {
    int: std.AutoHashMapUnmanaged(Value, Reg),
    float: std.AutoHashMapUnmanaged(Value, FReg),
    /// SIMD vector values, mapped to an RVV vector register (v1..v27). Empty in vpu mode.
    vector: std.AutoHashMapUnmanaged(Value, VReg),
    /// Spilled vector values, mapped to a 16-byte spill-slot index (0-based). Empty in vpu mode.
    vector_spill: std.AutoHashMapUnmanaged(Value, u32),
    vector_spill_count: u32,
    /// et-soc VPU vector values, mapped to an FReg in the disjoint f16..f27 pool. Empty unless
    /// this function was allocated in vpu mode.
    vpu_vector: std.AutoHashMapUnmanaged(Value, FReg),
    /// Spilled VPU vector values, mapped to a 32-byte spill-slot index (0-based). Empty unless
    /// this function was allocated in vpu mode.
    vpu_vector_spill: std.AutoHashMapUnmanaged(Value, u32),
    vpu_vector_spill_count: u32,
    /// Spilled integer values, mapped to their spill-slot index (0-based). The
    /// frame layout turns the index into an `sp` offset.
    int_spill: std.AutoHashMapUnmanaged(Value, u32),
    spill_count: u32,
    /// Spilled scalar-float values, mapped to their spill-slot index (0-based). Mirrors
    /// `int_spill`: the frame layout turns the index into an `sp` offset (8-byte slots, an f32
    /// occupies the low 4 bytes). Populated when the scalar float file is exhausted.
    float_spill: std.AutoHashMapUnmanaged(Value, u32),
    float_spill_count: u32,
    /// Spilled f128 (binary128) values, mapped to their 16-byte spill-slot index (0-based). f128 is
    /// register class 4 with an empty pool, so EVERY f128 value is spill-resident and lands here (never
    /// in a register map and never split). The frame layout turns the index into an `sp` offset via
    /// `quad_spill_base`, and the two 64-bit halves sit at `+0` (low) and `+8` (high).
    quad_spill: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    quad_spill_count: u32 = 0,
    /// Entry integer parameters beyond the 8 argument registers: each maps to its
    /// incoming stack-argument index (0 = the 9th arg). The selector loads it from
    /// the caller's frame at function entry.
    incoming_stack: std.AutoHashMapUnmanaged(Value, u32),
    /// Entry vector parameters, each mapped to the integer argument index of its low half (see
    /// `pairVectorArgIndex`). An index of 8 or more is a stack-argument index plus 8.
    vector_args: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    /// Split integer values only. Maps each value to its segment list, ascending by `from`. Empty
    /// means no value was split, so `intLocationAt` falls back to `int`/`int_spill` and emission
    /// stays byte-identical to before splitting.
    segments: std.AutoHashMapUnmanaged(Value, []Segment) = .empty,
    /// Split scalar-float values only (the shared Wimmer path). Maps each value to its float segment
    /// list, ascending by `from`. Empty on the default path, since the native allocator never splits
    /// a float value. Then `floatLocationAt` falls back to `float`/`float_spill` and emission stays
    /// byte-identical.
    float_segments: std.AutoHashMapUnmanaged(Value, []FloatSegment) = .empty,
    /// Split RVV vector values only (the shared Wimmer path). Maps each value to its vector segment
    /// list, ascending by `from`. Empty on the default path, since the native allocator never splits
    /// a vector value. Then `vectorLocationAt` falls back to `vector`/`vector_spill` and emission is
    /// byte-identical. A vector live across a call lands here: register, then slot over the call,
    /// then register.
    vector_segments: std.AutoHashMapUnmanaged(Value, []VectorSegment) = .empty,
    /// Split et-soc VPU vector values only (the shared Wimmer path). Maps each value to its VPU
    /// segment list, ascending by `from`. Empty on the default path, since the native allocator never
    /// splits a VPU value. Then `vpuLocationAt` falls back to `vpu_vector`/`vpu_vector_spill` and
    /// emission is byte-identical. A VPU value live across a call lands here: register, then 32-byte
    /// slot over the call, then register.
    vpu_segments: std.AutoHashMapUnmanaged(Value, []VpuSegment) = .empty,
    /// Precomputed, ordered control-flow-edge moves (the shared Wimmer path only). When
    /// `edge_move_driven` is set, the `.jump` emission replays these per edge and derives no
    /// block-param moves itself. Empty plus false is the default path, whose edge lowering stays
    /// byte-identical.
    edge_moves: []EdgeMoveSet = &.{},
    edge_move_driven: bool = false,
    /// Register width in bits, copied from the model caps. Spill slots stay 8 bytes wide at both widths.
    xlen: u7 = 64,
    /// Per value, its definition position, in the same linear numbering as the liveness pass. The
    /// emission position-coupling assert reads it. This is always a heap-owned dupe (see `deinit`),
    /// so the `&.{}` sentinel is a zero-length slice with no backing allocation, and freeing it is a
    /// no-op.
    def_pos: []usize = &.{},
    /// Store/reload actions to drain during emission, one per split boundary, appended in ascending
    /// `at` order. Empty when no value was split, so emission is byte-identical to before splitting.
    actions: std.ArrayList(SplitAction) = .empty,

    fn deinit(self: *Allocation, allocator: std.mem.Allocator) void {
        self.int.deinit(allocator);
        self.float.deinit(allocator);
        self.vector.deinit(allocator);
        self.vector_spill.deinit(allocator);
        self.vpu_vector.deinit(allocator);
        self.vpu_vector_spill.deinit(allocator);
        self.int_spill.deinit(allocator);
        self.float_spill.deinit(allocator);
        self.quad_spill.deinit(allocator);
        self.incoming_stack.deinit(allocator);
        self.vector_args.deinit(allocator);
        var seg_it = self.segments.valueIterator();
        while (seg_it.next()) |segs| allocator.free(segs.*);
        self.segments.deinit(allocator);
        var fseg_it = self.float_segments.valueIterator();
        while (fseg_it.next()) |segs| allocator.free(segs.*);
        self.float_segments.deinit(allocator);
        var vseg_it = self.vector_segments.valueIterator();
        while (vseg_it.next()) |segs| allocator.free(segs.*);
        self.vector_segments.deinit(allocator);
        var pseg_it = self.vpu_segments.valueIterator();
        while (pseg_it.next()) |segs| allocator.free(segs.*);
        self.vpu_segments.deinit(allocator);
        for (self.edge_moves) |em| allocator.free(em.moves);
        allocator.free(self.edge_moves);
        allocator.free(self.def_pos);
        self.actions.deinit(allocator);
    }
};

const VReg = encode.VReg;
// v0 is the RVV mask register. The top four vector registers are reserved scratch.
// v28 and v29 reload spilled left and right operands. v30 holds a spilled result. v31 is
// the slide-based pack and extract scratch. v1..v27 is the allocatable pool.
const vec_op0: VReg = .v28;
const vec_op1: VReg = .v29;
const vec_work: VReg = .v30;
const vector_scratch: VReg = .v31;

/// Scratch registers for reloading and storing spilled integer values. x6 is the
/// general scratch. x8 (fp, which Vulcan does not use) is the second, so a binary
/// op with two spilled operands can reload both.
const spill_scratch0: Reg = .x6;
const spill_scratch1: Reg = .x8;

/// Caller-saved float temporaries (ft0-ft7, ft8-ft9). ft10 (f30) and ft11 (f31) are reserved as
/// the two float spill scratch registers (`float_spill_scratch0`/`1` below) instead of allocated,
/// so they stay out of this pool.
const float_temp_regs = [_]FReg{ .f0, .f1, .f2, .f3, .f4, .f5, .f6, .f7, .f28, .f29 };

/// Scratch registers for reloading and storing spilled scalar-float values. It needs two, so a
/// binary float op with both operands spilled can reload both. In non-vpu mode these are f30/f31,
/// both caller-saved (ft10/ft11, so they need no callee-save slot) and both kept out of the
/// allocatable float pool. f31 doubles as the parallel-move `float_scratch`. This is safe because
/// operand-spill reloads happen mid-block during instruction emit, while float edge moves happen
/// only at a block terminator, so the two uses of f31 are never live at the same time. In vpu mode
/// the scratches are f8/f9 instead (see `float_spill_scratch0_vpu`), since f30/f31 sit inside the
/// vpu vector partition (f16..f31).
const float_spill_scratch0: FReg = .f30;
const float_spill_scratch1: FReg = .f31;
/// vpu-mode float spill scratch: f8/f9 (fs0/fs1), reserved out of the vpu scalar pool (which is then
/// just f0..f7) and disjoint from the vpu vector partition (f16..f31). They are callee-saved, so a
/// vpu function that actually spills a scalar float preserves them in its frame (see the frame
/// layout). f31 (the parallel-move `float_scratch`) stays valid in vpu mode too. It is reserved
/// headroom in the vpu vector partition that nothing in this lowering draws on, so it never aliases
/// a real value during a scalar-float edge move.
const float_spill_scratch0_vpu: FReg = .f8;
const float_spill_scratch1_vpu: FReg = .f9;

/// Reserved float scratch for cycle-breaking parallel moves across a jump edge (f31, the RVV/float
/// analogue of `vector_scratch`). It is kept out of `float_temp_regs`, so it is never an allocatable
/// float register in non-vpu mode, and it is already reserved headroom in vpu mode (outside every
/// vpu pool). So it is safe as a scratch in both modes: it is never a move source or destination.
const float_scratch: FReg = .f31;

/// Callee-saved float registers (fs0-fs11). Drawn after the caller-saved float
/// temporaries. Each used is preserved in the frame with fsd/fld.
const float_saved_regs = [_]FReg{ .f8, .f9, .f18, .f19, .f20, .f21, .f22, .f23, .f24, .f25, .f26, .f27 };

/// Allocatable RVV vector registers (v1..v27, where v0 is the mask register and v28..v31 are reserved
/// scratch). All vector registers are caller-saved.
const vector_regs = [_]VReg{
    .v1,  .v2,  .v3,  .v4,  .v5,  .v6,  .v7,  .v8,  .v9,  .v10,
    .v11, .v12, .v13, .v14, .v15, .v16, .v17, .v18, .v19, .v20,
    .v21, .v22, .v23, .v24, .v25, .v26, .v27,
};

// --- et-soc VPU (CORE-ET Erbium packed-single) mode ---
//
// The VPU has no separate vector register file. Its 8-lane f32 registers are f0..f31, the same
// file scalar floats use. No emulator decodes these custom opcodes (see encode.zig), so there is
// zero execution feedback. Unifying the scalar and vector allocators is too risky to prove correct
// here. So `vpu` mode instead partitions the file in half at comptime: scalar floats only ever draw
// from f0..f9, VPU vectors only ever draw from f16..f31. The two halves can never alias, by
// construction, with zero runtime check needed. fa0..fa5 (f10..f15) still carry the first six ABI
// float arguments directly. A 7th or later float argument would land in fa6/fa7 (f16/f17), inside
// the vector half, so `allocateRegisters` rejects that case instead (see the vpu bound check there).

/// VPU vector pool: f16..f27 (12 registers), disjoint from the vpu-mode scalar pool below.
/// f28..f31 are reserved VPU scratch, mirroring the RVV vec_op0/op1/work/vector_scratch scheme.
const vpu_vector_regs = [_]FReg{
    .f16, .f17, .f18, .f19, .f20, .f21, .f22, .f23, .f24, .f25, .f26, .f27,
};
const vpu_vec_op0: FReg = .f28;
const vpu_vec_op1: FReg = .f29;
const vpu_vec_work: FReg = .f30;
// f31 is reserved headroom in the VPU vector partition (kept out of `vpu_vector_regs` and every
// allocatable pool above). It mirrors the RVV vec_op0/op1/work/vector_scratch scheme, but nothing
// in this file's lowering (struct_new/extract included) currently draws on it. Those use
// vpu_vec_work/vpu_vec_op0 above instead.

/// vpu-mode scalar float temporaries: f0..f7 (the subset of `float_temp_regs` that stays clear of
/// the vpu vector partition, f16..f31).
const float_temp_regs_vpu = [_]FReg{ .f0, .f1, .f2, .f3, .f4, .f5, .f6, .f7 };
/// vpu-mode scalar float callee-saved registers: empty. f8/f9 (fs0/fs1), the only callee-saved
/// float pair clear of the vpu vector partition, are reserved as `float_spill_scratch0/1_vpu`
/// rather than allocated, so the vpu scalar float pool is exactly f0..f7.
const float_saved_regs_vpu = [_]FReg{};

fn isFloatSavedReg(reg: FReg) bool {
    for (float_saved_regs) |s| {
        if (s == reg) return true;
    }
    return false;
}

fn isFloatSavedRegVpu(reg: FReg) bool {
    for (float_saved_regs_vpu) |s| {
        if (s == reg) return true;
    }
    return false;
}

/// Whether `ty` is an 8-lane VPU vector type (the only width the VPU path lowers). A vector of any
/// other width in vpu mode is a shape this path cannot serve.
fn isVpuWidth(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| v.len == 8,
        else => false,
    };
}

/// Whether `ty` is a 4-lane RVV vector type (the only width the RVV path below lowers: it hardcodes
/// VL=4 in the `vsetivli` preamble).
fn isRvvWidth(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| v.len == 4,
        else => false,
    };
}

/// Whether `ty` is a vector of eight 32 bit lanes, integer or float.
fn isVpu32x8(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| v.len == 8 and switch (func.types.type_kind(v.elem)) {
            .int => |i| i.bits == 32,
            .float => |f| f == .f32,
            else => false,
        },
        else => false,
    };
}

fn isF32x4(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| v.len == 4 and func.types.type_kind(v.elem) == .float and func.types.type_kind(v.elem).float == .f32,
        else => false,
    };
}

/// Whether `ty` is a 4-lane vector of 32-bit lanes, f32 or a 32-bit integer.
fn isLane32x4(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| v.len == 4 and switch (func.types.type_kind(v.elem)) {
            .float => |k| k == .f32,
            .int => |i| i.bits == 32,
            else => false,
        },
        else => false,
    };
}

/// The RVV compare that writes `lhs op rhs` into the mask in v0. The vector-vector forms have no
/// greater-than, so `gt` and `ge` swap the operands.
fn vectorCompare(op: ir.function.CmpOp, float_lanes: bool, unsigned: bool, lhs: VReg, rhs: VReg) u32 {
    const a, const b = switch (op) {
        .gt, .ge => .{ rhs, lhs },
        else => .{ lhs, rhs },
    };
    if (float_lanes) return switch (op) {
        .eq => encode.vmfeq_vv(.v0, a, b),
        .ne => encode.vmfne_vv(.v0, a, b),
        .lt, .gt => encode.vmflt_vv(.v0, a, b),
        .le, .ge => encode.vmfle_vv(.v0, a, b),
    };
    return switch (op) {
        .eq => encode.vmseq_vv(.v0, a, b),
        .ne => encode.vmsne_vv(.v0, a, b),
        .lt, .gt => if (unsigned) encode.vmsltu_vv(.v0, a, b) else encode.vmslt_vv(.v0, a, b),
        .le, .ge => if (unsigned) encode.vmsleu_vv(.v0, a, b) else encode.vmsle_vv(.v0, a, b),
    };
}

/// Float argument register `i`: fa0 = f10, fa1 = f11, ...
fn fargReg(i: usize) FReg {
    return @fromBackingInt(@intCast(@as(u5, @intCast(10 + i))));
}

/// The sp offset at entry of stack argument `index`, in a frame of `frame_size` bytes. lp64d gives
/// a float argument with no free fa register to the integer convention: the next free a-register,
/// else the next 8-byte stack slot. An f32 there has undefined upper bits, so it moves with
/// `fmv.w.x`/`fmv.x.w` or a 4-byte `flw`/`fsw` at the slot base.
fn incomingStackOffset(frame_size: i12, index: u32) Error!i12 {
    const off = @as(i32, frame_size) + @as(i32, @intCast(index)) * 8;
    if (off > std.math.maxInt(i12)) return error.Unsupported;
    return @intCast(off);
}

/// Whether `ty` is a vector that an entry parameter can have: four 32-bit lanes, 16 bytes. The C
/// ABI of Zig and LLVM for lp64d passes it as a 2xXLEN integer, lanes 0 and 1 in the low half.
fn isPairVector(func: *const Function, ty: ir.types.Type) bool {
    const v = switch (func.types.type_kind(ty)) {
        .vector => |v| v,
        else => return false,
    };
    if (v.len != 4) return false;
    return switch (func.types.type_kind(v.elem)) {
        .float => |f| f == .f32,
        .int => |i| i.bits == 32,
        else => false,
    };
}

/// The integer argument index of the low half of a 2xXLEN argument, given the next free index.
/// The halves take two a-registers, or a7 and the first stack slot. An argument fully on the stack
/// starts at a 16-byte aligned slot.
fn pairVectorArgIndex(next: usize) usize {
    return if (next >= 8) std.mem.alignForward(usize, next, 2) else next;
}

fn isFloat(func: *const Function, ty: ir.types.Type) bool {
    return func.types.type_kind(ty) == .float;
}

fn isVector(func: *const Function, ty: ir.types.Type) bool {
    return func.types.type_kind(ty) == .vector;
}

/// Whether `ty` is a vector whose scalar element is an integer. Under the VPU (`vpu`) this selects
/// the CORE-ET packed-integer (`pi`) lowering. A float-element vector selects the packed-single
/// (`ps`) lowering instead. The lane scalars of a `<N x i32>` are plain i32 that live in (and spill
/// from) the INT register file, so packing/unpacking them costs no scalar-float-pool pressure.
fn isIntVector(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| func.types.type_kind(v.elem) == .int,
        else => false,
    };
}

/// Whether the scalar element of the vector type `ty` is an unsigned integer. It is a programmer
/// error if `ty` is not an integer-element vector (callers gate with `isIntVector`). This function
/// drives the choice between a logical and an arithmetic packed-integer right shift.
fn isUnsignedIntVector(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .vector => |v| switch (func.types.type_kind(v.elem)) {
            .int => |i| i.signedness == .unsigned,
            else => unreachable, // callers gate with isIntVector
        },
        else => unreachable, // callers gate with isIntVector
    };
}

fn is64Float(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .float => |f| f == .f64,
        else => false,
    };
}

/// Whether `ty` is a binary128 (`f128`). On lp64d an f128 is 16 bytes wide (2xXLEN) and wider than
/// ABI_FLEN, so it is never held in one register: it is passed and returned by the INTEGER convention
/// in a pair of a-registers (low half in the lower-numbered register), and modeled here as a
/// memory-resident value (register class 4, empty pool) that always lives in a 16-byte stack slot and
/// materializes into the a-register pair only at ABI boundaries. Every f128 arithmetic, compare, and
/// conversion is rewritten to a soft-fp libcall before isel by the shared `softfp` pass (see
/// `ir.softfp.lower`), so only f128 DATA MOVEMENT (a `.fconst128`, a `.load`/`.store`, a param, a
/// `.call` argument or result, a `.ret`) reaches this backend. NOTE `isFloat` also matches f128, so
/// every scalar-float site must test `isQuad` FIRST.
fn isQuad(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .float => |f| f == .f128,
        else => false,
    };
}

fn isFloatTempReg(reg: FReg) bool {
    for (float_temp_regs) |t| {
        if (t == reg) return true;
    }
    return false;
}

/// A shared no-fold analysis for the paths that must stay fold-agnostic (the shared Wimmer
/// differential compile). Its `baseOf`, `offOf`, and `isDeadAdd` behave as if nothing folded, so
/// those paths emit byte-identical code to before address folding existed.
const empty_fold: addrfold.Analysis = addrfold.Analysis.empty;

/// The riscv64 fold predicate for `addrfold.analyze`. It folds a load/store whose pointer is an
/// `arith_imm.add(base, imm)` when `imm` fits the signed 12-bit displacement of the base+offset
/// load/store forms (`ld`/`lw`/`flw`/`fld`/... and their stores), that is, imm in [-2048, 2047].
/// It returns the byte offset (equal to the add's imm) when in range, else null. `analyze` calls
/// this only after confirming the pointer is an `arith_imm.add`, so the unwraps below are
/// guaranteed, though still asserted.
///
/// This function never folds a vector load/store, neither RVV nor VPU. RVV `vle32`/`vse32` have no
/// immediate operand, so a folded displacement would be impossible to encode. Refusing the VPU
/// `flw.ps`/`fsw.ps` too (they do carry an imm12) keeps the RVV constraint impossible to violate,
/// and costs only a marginal, here-unexecuted VPU win. So only scalar int and scalar float loads
/// and stores ever fold.
fn riscv64FoldOffset(_: void, func: *const Function, mem_inst: ir.function.Inst) ?i64 {
    const val = switch (func.opcode(mem_inst)) {
        .load => func.instResult(mem_inst).?, // the loaded value decides the access class
        .store => |st| st.value, // the stored value decides the access class
        else => unreachable, // analyze only hands foldOffset a load or store
    };
    // Refuse every vector load/store unconditionally (see the doc comment).
    if (isVector(func, func.valueType(val))) return null;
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
    if (add.imm < -2048 or add.imm > 2047) return null;
    return add.imm;
}

/// Rewrite `func` in place so address folding is sound under the fold-agnostic shared Wimmer
/// allocator. The shared allocator (`wimmer.zig`) reads only the raw IR operands. So for a foldable
/// `p = arith_imm.add(base, imm); load(p)`, it sees `base` used only at the add, lets `base` die
/// there, and reuses its register after it. Emitting the fold (`imm(base)`, add dropped) would then
/// read a stale register. This rewrite makes the fold visible to the allocator instead of hiding it:
///   1. It repoints every folded load/store's `ptr` operand directly to its fold base, so `wimmer`'s
///      interval build sees `base` used at the load/store position and keeps its live range correct.
///   2. It drops every now-dead address-add (its result had no use left once the folded ptr uses
///      moved to the base), so the allocator wastes no register on it.
/// `fold` stays consistent for emission: `folds` is keyed by the surviving mem inst and holds the
/// base and offset, so `baseOf` returns the (now raw) ptr as base, and `offOf` returns the
/// displacement. Only dead adds are removed, never a mem inst, so the offsets survive. This runs on
/// the caller's function (a Wimmer caller passes a throwaway copy), after critical-edge splitting
/// and before `wimmer.allocate`. It is sound cross-block: base dominated the add, and the add
/// dominated the load, so base dominates the load.
fn applyFoldRewriteRiscv(func: *Function, fold: *const addrfold.Analysis) void {
    var it = fold.folds.iterator();
    while (it.next()) |entry| {
        const mem_inst = entry.key_ptr.*;
        const base = entry.value_ptr.base;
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
        var i: usize = 0;
        while (i < list.items.len) {
            const inst = list.items[i];
            if (!fold.isDeadAdd(inst)) {
                i += 1;
                continue;
            }
            const result = func.instResult(inst).?; // an arith_imm always defines a result
            std.debug.assert(countUses(func, result) == 0);
            _ = list.orderedRemove(i); // the next inst slides into i, so do not advance
        }
    }
}

const ConstKey = struct { ty: ir.types.Type, float: bool, bits: u64 };
const ConstCopy = struct { value: Value, pos: usize };

fn floatConstKey(func: *const Function, inst: ir.function.Inst) ?ConstKey {
    const result = func.instResult(inst) orelse return null;
    const ty = func.valueType(result);
    if (!isFloat(func, ty) or isQuad(func, ty)) return null;
    return switch (func.opcode(inst)) {
        .fconst => |val| .{ .ty = ty, .float = true, .bits = @bitCast(val) },
        .iconst => |c| .{ .ty = ty, .float = false, .bits = @bitCast(c) },
        else => null,
    };
}

/// Give each block its own copy of each scalar float constant that it uses, before the first use.
/// Equal constants in a block share one copy. A constant costs one to three instructions to make,
/// so this is cheaper than a register held across the function or a spill and reload. A block in
/// a loop that does not contain the definition keeps the original value.
fn rematerializeFloatConstants(allocator: std.mem.Allocator, func: *Function, reachable: []const bool) Error!void {
    var consts: std.ArrayList(Value) = .empty;
    defer consts.deinit(allocator);
    const def_block = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(def_block);
    for (0..func.blockCount()) |bi| {
        if (!reachable[bi]) continue;
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (floatConstKey(func, inst) == null) continue;
            const v = func.instResult(inst).?;
            def_block[@backingInt(v)] = @intCast(bi);
            try consts.append(allocator, v);
        }
    }
    if (consts.items.len == 0) return;

    var li = try loops.analyze(allocator, func);
    defer li.deinit(allocator);

    // Use counts accumulate block by block, so a block's count is the change across it.
    const uses = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(uses);
    @memset(uses, 0);
    const before = try allocator.alloc(u32, consts.items.len);
    defer allocator.free(before);

    var copies: std.AutoArrayHashMapUnmanaged(ConstKey, ConstCopy) = .empty;
    defer copies.deinit(allocator);
    var rebuilt: std.ArrayList(ir.function.Inst) = .empty;
    defer rebuilt.deinit(allocator);

    for (0..func.blockCount()) |bi| {
        if (!reachable[bi]) continue;
        const block: Block = @fromBackingInt(@intCast(bi));
        for (consts.items, 0..) |c, i| before[i] = uses[@backingInt(c)];
        dce.countBlockUses(func, block, uses);
        copies.clearRetainingCapacity();
        for (consts.items, 0..) |c, i| {
            if (uses[@backingInt(c)] == before[i]) continue;
            if (inForeignLoop(&li, bi, def_block[@backingInt(c)])) continue;
            const insts = func.blockInsts(block);
            var first: usize = insts.len;
            for (insts, 0..) |inst, idx| {
                if (usesInInst(func, inst, c) != 0) {
                    first = idx;
                    break;
                }
            }
            first = fusionStart(func, block, first);
            const key = floatConstKey(func, func.definingInst(c).?).?;
            const entry = try copies.getOrPut(allocator, key);
            if (entry.found_existing) {
                entry.value_ptr.pos = @min(entry.value_ptr.pos, first);
            } else {
                const copy = try func.createInst(key.ty, func.opcode(func.definingInst(c).?));
                entry.value_ptr.* = .{ .value = copy, .pos = first };
            }
            func.replaceUsesIn(block, c, entry.value_ptr.value);
        }
        if (copies.count() == 0) continue;
        rebuilt.clearRetainingCapacity();
        const insts = func.blockInsts(block);
        for (0..insts.len + 1) |idx| {
            for (copies.values()) |copy| {
                if (copy.pos == idx) try rebuilt.append(allocator, func.definingInst(copy.value).?);
            }
            if (idx < insts.len) try rebuilt.append(allocator, insts[idx]);
        }
        try func.setBlockInsts(block, rebuilt.items);
    }

    // An original with no use left is dead.
    const left = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(left);
    dce.countUses(func, left);
    for (consts.items) |c| {
        if (left[@backingInt(c)] != 0) continue;
        const list = func.blockInstsMut(@fromBackingInt(def_block[@backingInt(c)]));
        const at = std.mem.indexOfScalar(ir.function.Inst, list.items, func.definingInst(c).?).?;
        _ = list.orderedRemove(at);
    }
}

/// Remove each pure instruction and each stack slot load that nothing reads, such as an index that
/// an address fold replaced or a vector lane that a frontend loads and never uses.
fn dropDeadCode(allocator: std.mem.Allocator, func: *Function) Error!void {
    const uses = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(uses);
    dce.countUses(func, uses);
    for (0..func.blockCount()) |bi| {
        const list = func.blockInstsMut(@fromBackingInt(@intCast(bi)));
        var w: usize = 0;
        for (list.items) |inst| {
            const dead = switch (func.opcode(inst)) {
                .load => |l| !l.@"volatile" and l.mask == null and
                    uses[@backingInt(func.instResult(inst).?)] == 0 and isStackAddress(func, l.ptr),
                else => false,
            };
            if (dead) continue;
            list.items[w] = inst;
            w += 1;
        }
        list.shrinkRetainingCapacity(w);
    }
    _ = try pass.run(allocator, func, &.{dce.pass_def});
}

/// Whether `ptr` is an `alloca` slot plus offsets.
fn isStackAddress(func: *const Function, ptr: Value) bool {
    var v = ptr;
    for (0..8) |_| {
        const def = func.definingInst(v) orelse return false;
        switch (func.opcode(def)) {
            .alloca => return true,
            .arith_imm => |a| {
                if (a.op != .add) return false;
                v = a.lhs;
            },
            .arith => |a| {
                if (a.op != .add) return false;
                v = if (func.types.type_kind(func.valueType(a.lhs)) == .ptr) a.lhs else a.rhs;
            },
            else => return false,
        }
    }
    return false;
}

fn inForeignLoop(li: *const loops.LoopInfo, block: usize, def: u32) bool {
    for (li.loops) |l| {
        if (l.contains(block) and !l.contains(def)) return true;
    }
    return false;
}

/// Move an insert point before `pos` back over each instruction whose result the next one reads,
/// so a copy never splits a pair that isel fuses.
fn fusionStart(func: *const Function, block: Block, pos: usize) usize {
    const insts = func.blockInsts(block);
    var p = pos;
    while (p > 0) {
        const result = func.instResult(insts[p - 1]) orelse break;
        const read = if (p < insts.len) usesInInst(func, insts[p], result) else usesInTerm(func, block, result);
        if (read == 0) break;
        p -= 1;
    }
    return p;
}

fn isFloatTempRegVpu(reg: FReg) bool {
    for (float_temp_regs_vpu) |t| {
        if (t == reg) return true;
    }
    return false;
}

pub const Error = std.mem.Allocator.Error || error{Unsupported};

/// Which B-type branch a fused compare-and-branch uses. Chosen from the icmp's
/// CmpOp and operand signedness (see `branchFor`). `emit` re-encodes it at patch
/// time once the offset is known.
const BranchKind = enum {
    beq,
    bne,
    blt,
    bge,
    bltu,
    bgeu,

    fn emit(self: BranchKind, rs1: Reg, rs2: Reg, off: i13) u32 {
        return switch (self) {
            .beq => encode.beq(rs1, rs2, off),
            .bne => encode.bne(rs1, rs2, off),
            .blt => encode.blt(rs1, rs2, off),
            .bge => encode.bge(rs1, rs2, off),
            .bltu => encode.bltu(rs1, rs2, off),
            .bgeu => encode.bgeu(rs1, rs2, off),
        };
    }

    /// The logically-negated branch: taken exactly when `self` is not-taken. Used by
    /// branch relaxation to build an inverted short branch that skips over a `jal`
    /// carrying the far target (beq<->bne, blt<->bge, bltu<->bgeu).
    fn invert(self: BranchKind) BranchKind {
        return switch (self) {
            .beq => .bne,
            .bne => .beq,
            .blt => .bge,
            .bge => .blt,
            .bltu => .bgeu,
            .bgeu => .bltu,
        };
    }
};

/// A branch/jump whose target offset is patched once block positions are known.
const Fixup = struct {
    index: usize,
    target: Block,
    kind: union(enum) {
        /// The plain materialize-then-test path: `bne cond, x0, off`.
        branch: Reg,
        /// A fused compare-and-branch on two real operands (the boolean is skipped):
        /// re-encodes `b<cc> rs1, rs2, off` with the chosen B-type branch.
        cbranch: struct { kind: BranchKind, rs1: Reg, rs2: Reg },
        jal,
    },
};

/// The signed 13-bit B-type branch reach, in bytes: offsets outside `[-4096, 4094]`
/// (bit 0 is always 0, so 4095 is unrepresentable) cannot be encoded and force
/// relaxation to the long form.
const b_type_min: i64 = -4096;
const b_type_max: i64 = 4094;
/// The signed 21-bit J-type `jal` reach, in bytes: ±1MiB. A jump farther than this
/// (a genuinely huge function) is rejected cleanly rather than wrapped/panicked.
const j_type_min: i64 = -1048576;
const j_type_max: i64 = 1048574;

/// Count how many conditional-branch fixups marked `long` sit strictly before word
/// index `idx` in the original layout. Each long branch expands from one word (the
/// short branch) to two (inverted short branch plus far `jal`). So this count is exactly the
/// number of extra words relaxation inserts before `idx`. `long[i]` is only ever set
/// for `.branch`/`.cbranch` fixups, so no other kind is counted.
fn extraBeforeWord(fixups: []const Fixup, long: []const bool, idx: usize) usize {
    var n: usize = 0;
    for (fixups, 0..) |fx, i| {
        if (long[i] and fx.index < idx) n += 1;
    }
    return n;
}

/// The fused branch (encoder + operand order) that takes the then-edge under exactly
/// the condition the icmp's boolean would be true. Mirrors the slt/sltu selection in
/// the icmp lowering: gt/le swap operands to reuse the lt/ge forms, unsigned operands
/// use the u-forms. `unsigned` comes from the icmp operand type.
fn branchFor(op: ir.function.CmpOp, unsigned: bool) struct { kind: BranchKind, swap: bool } {
    return switch (op) {
        .eq => .{ .kind = .beq, .swap = false },
        .ne => .{ .kind = .bne, .swap = false },
        .lt => .{ .kind = if (unsigned) .bltu else .blt, .swap = false },
        .gt => .{ .kind = if (unsigned) .bltu else .blt, .swap = true },
        .ge => .{ .kind = if (unsigned) .bgeu else .bge, .swap = false },
        .le => .{ .kind = if (unsigned) .bgeu else .bge, .swap = true },
    };
}

/// The temporary registers used for instruction results. x6 is reserved as a
/// scratch register for helper sequences (for example materializing float constants).
const temp_regs = [_]Reg{ .x5, .x7, .x28, .x29, .x30, .x31 };
const scratch_reg: Reg = .x6;

/// The allocatable integer temp pool when the function uses f16. riscv64 has no hardware f16
/// (no Zfh), so every f16 boundary emits an inline software convert (see `emitHalfToFloat` /
/// `emitFloatToHalf`) that needs several dedicated scratch GPRs. x28..x31 (t3..t6) are reserved
/// out of the allocatable pool for exactly that when f16 is present, leaving x5/x7 as the only
/// caller-saved temps. The eleven callee-saved registers still back the rest. A non-f16 function
/// keeps the full `temp_regs` and is byte-identical to before, so nothing else regresses.
const temp_regs_f16 = [_]Reg{ .x5, .x7 };

/// The four dedicated f16 software-convert scratch GPRs (t3..t6), reserved out of the allocatable
/// pool whenever the function uses f16. Together with `scratch_reg` (x6) and `spill_scratch1` (x8),
/// both already reserved out of every pool, they give the convert routines six free GPRs. This is
/// exactly what the round-to-nearest-even float-to-half truncate needs. None can ever alias a
/// value-carrying register (a base pointer, an operand), so the sequences never clobber live state.
const f16_scratch_a: Reg = .x28;
const f16_scratch_b: Reg = .x29;
const f16_scratch_c: Reg = .x30;
const f16_scratch_d: Reg = .x31;

/// The integer ABI argument registers a0..a7 (x10..x17). On RISC-V these are caller-saved, so a call
/// clobbers every one. The generic pool excludes them, while the C906 leaf pool
/// can allocate them after the incoming values die. An entry parameter is pinned
/// to its arg register by the Wimmer hint. A param the
/// allocator leaves in its arg register across a call would be silently clobbered, unless the
/// per-call clobber list names these. Omitting them causes a miscompile (see
/// `riscv64RegDescription`'s call-site loop). This mirrors aarch64 clobbering x0..x17 and x86_64
/// clobbering its arg registers.
const int_arg_regs = [_]Reg{ .x10, .x11, .x12, .x13, .x14, .x15, .x16, .x17 };

/// The float ABI argument registers fa0..fa7 (f10..f17). Caller-saved, same clobber reasoning as
/// `int_arg_regs`.
const float_arg_regs = [_]FReg{ .f10, .f11, .f12, .f13, .f14, .f15, .f16, .f17 };

/// The vpu-mode float ABI argument registers: fa0..fa5 (f10..f15) only. fa6/fa7 (f16/f17) sit inside
/// the VPU vector partition (f16..f31), and `allocateRegisters` rejects a 7th or later float argument
/// in vpu mode, so no scalar-float (class 1) param ever occupies them. Clobbering just the six
/// registers a class-1 value can actually sit in keeps the class-1 clobber set within the
/// scalar-float half of the file.
const float_arg_regs_vpu = [_]FReg{ .f10, .f11, .f12, .f13, .f14, .f15 };

/// Callee-saved integer registers (s1, s2-s11). Drawn only after the caller-saved
/// temporaries are exhausted. Each one actually used is saved/restored in the
/// frame. x8 (s0/fp) is left reserved.
const saved_regs = [_]Reg{ .x9, .x18, .x19, .x20, .x21, .x22, .x23, .x24, .x25, .x26, .x27 };

fn isSavedReg(reg: Reg) bool {
    for (saved_regs) |s| {
        if (s == reg) return true;
    }
    return false;
}

/// Resolve an integer operand to a register. If `v` lives in a register, this returns
/// it. If it was spilled, this reloads it from its stack slot into `scratch` and returns
/// `scratch`. A spilled value occupies a full 8-byte slot.
/// The location of integer value `v` at position `pos`: its active segment if `v` was split,
/// otherwise its whole-life register or spill slot. With no splits (segments empty), this is exactly
/// the int/int_spill lookup.
fn intLocationAt(alloc: *const Allocation, v: Value, pos: usize) IntLoc {
    if (alloc.segments.get(v)) |segs| {
        var chosen = segs[0]; // non-empty, ascending by `from`
        for (segs) |s| {
            if (s.from <= pos) chosen = s else break;
        }
        return chosen.loc;
    }
    if (alloc.int.get(v)) |r| return .{ .reg = r };
    return .{ .slot = alloc.int_spill.get(v).? };
}

fn reloadInt(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, spill_base: u32, v: Value, pos: usize, scratch: Reg) std.mem.Allocator.Error!Reg {
    switch (intLocationAt(alloc, v, pos)) {
        .reg => |r| return r,
        .slot => |slot| {
            const off: i12 = @intCast(spill_base + slot * 8);
            try code.append(allocator, ldx(alloc.xlen, scratch, .x2, off));
            return scratch;
        },
    }
}

/// Store `rd` to the slot of a spilled integer result. A result in a register needs nothing.
fn storeIntResult(allocator: std.mem.Allocator, code: *std.ArrayList(u32), spill_base: u32, loc: IntLoc, rd: Reg) std.mem.Allocator.Error!void {
    switch (loc) {
        .reg => {},
        .slot => |slot| try code.append(allocator, encode.sd(rd, .x2, @intCast(spill_base + slot * 8))),
    }
}

fn isLiteralZero(func: *const Function, value: Value) bool {
    const def = func.definingInst(value) orelse return false;
    const op = func.opcode(def);
    return op == .iconst and op.iconst == 0;
}

/// The location of RVV vector value `v` at position `pos`: its active segment if `v` was split,
/// otherwise its whole-life register or spill slot. The vector-class analogue of `intLocationAt`/
/// `floatLocationAt`. With no splits (`vector_segments` empty, every default-path function) this is
/// exactly the old `vector`/`vector_spill` lookup, so callers threaded through it stay byte-identical.
fn vectorLocationAt(alloc: *const Allocation, v: Value, pos: usize) VectorLoc {
    if (alloc.vector_segments.get(v)) |segs| {
        var chosen = segs[0]; // non-empty, ascending by `from`
        for (segs) |s| {
            if (s.from <= pos) chosen = s else break;
        }
        return chosen.loc;
    }
    if (alloc.vector.get(v)) |r| return .{ .reg = r };
    return .{ .slot = alloc.vector_spill.get(v).? };
}

/// Reload a vector `v` into `scratch` if it lives in a slot at `pos` (vle32 from its 16-byte slot,
/// whose address is computed into `addr`), else return the vector register it lives in there. `pos`
/// selects a split value's active segment. With no splits it is unobservable (whole-life fallback),
/// so the default path is byte-identical.
fn reloadVector(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, vspill_base: u32, v: Value, pos: usize, scratch: VReg, addr: Reg) std.mem.Allocator.Error!VReg {
    switch (vectorLocationAt(alloc, v, pos)) {
        .reg => |vr| return vr,
        .slot => |slot| {
            const off: i12 = @intCast(vspill_base + slot * 16);
            try code.append(allocator, encode.addi(addr, .x2, off));
            try code.append(allocator, encode.vle32(scratch, addr));
            return scratch;
        },
    }
}
/// The vector register to compute `v` into at `pos`: its assigned register, or `scratch` if it lives
/// in a slot there. At a def position a split value's first segment is `.reg`, so `.slot` means a
/// wholly-spilled value, identical to the old `vector.get orelse scratch`.
fn dstVector(alloc: *const Allocation, v: Value, pos: usize, scratch: VReg) VReg {
    return switch (vectorLocationAt(alloc, v, pos)) {
        .reg => |r| r,
        .slot => scratch,
    };
}
/// Store a freshly-computed vector `v` (in `vr`) back to its spill slot, if it lives in a slot at
/// `pos` (vse32 to its 16-byte slot, whose address is computed into `addr`).
fn storeVector(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, vspill_base: u32, v: Value, pos: usize, vr: VReg, addr: Reg) std.mem.Allocator.Error!void {
    switch (vectorLocationAt(alloc, v, pos)) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(vspill_base + slot * 16);
            try code.append(allocator, encode.addi(addr, .x2, off));
            try code.append(allocator, encode.vse32(vr, addr));
        },
    }
}

/// The location of et-soc VPU vector value `v` at position `pos`: its active segment if `v` was
/// split, otherwise its whole-life FReg or spill slot. The VPU-class analogue of `vectorLocationAt`.
/// With no splits (`vpu_segments` empty, every default-path vpu function) this is exactly the old
/// `vpu_vector`/`vpu_vector_spill` lookup, so callers threaded through it stay byte-identical.
fn vpuLocationAt(alloc: *const Allocation, v: Value, pos: usize) VpuLoc {
    if (alloc.vpu_segments.get(v)) |segs| {
        var chosen = segs[0]; // non-empty, ascending by `from`
        for (segs) |s| {
            if (s.from <= pos) chosen = s else break;
        }
        return chosen.loc;
    }
    if (alloc.vpu_vector.get(v)) |fr| return .{ .reg = fr };
    return .{ .slot = alloc.vpu_vector_spill.get(v).? };
}

/// Reload a vpu-mode vector `v` into `scratch` if it lives in a slot at `pos` (`flw.ps` from its
/// 32-byte slot on `sp`), else return the FReg it lives in there. Unlike `reloadVector`, this needs
/// no address register: `flw.ps` (like scalar `flw`) carries its own 12-bit displacement. `pos`
/// selects a split value's active segment. With no splits it is unobservable (whole-life fallback),
/// so the default path is byte-identical.
fn reloadVpuVector(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, vpu_vspill_base: u32, v: Value, pos: usize, scratch: FReg) std.mem.Allocator.Error!FReg {
    switch (vpuLocationAt(alloc, v, pos)) {
        .reg => |fr| return fr,
        .slot => |slot| {
            const off: i12 = @intCast(vpu_vspill_base + slot * 32);
            try code.append(allocator, encode.flw_ps(scratch, .x2, off));
            return scratch;
        },
    }
}
/// The FReg to compute vpu-mode vector `v` into at `pos`: its assigned register, or `scratch` if it
/// lives in a slot there. At a def position a split value's first segment is `.reg`, so `.slot` means a
/// wholly-spilled value, identical to the old `vpu_vector.get orelse scratch`.
fn dstVpuVector(alloc: *const Allocation, v: Value, pos: usize, scratch: FReg) FReg {
    return switch (vpuLocationAt(alloc, v, pos)) {
        .reg => |fr| fr,
        .slot => scratch,
    };
}
/// Store a freshly-computed vpu-mode vector `v` (in `fr`) back to its spill slot, if it lives in a
/// slot at `pos` (`fsw.ps` to its 32-byte slot on `sp`).
fn storeVpuVector(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, vpu_vspill_base: u32, v: Value, pos: usize, fr: FReg) std.mem.Allocator.Error!void {
    switch (vpuLocationAt(alloc, v, pos)) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(vpu_vspill_base + slot * 32);
            try code.append(allocator, encode.fsw_ps(fr, .x2, off));
        },
    }
}

/// The location of scalar-float value `v` at position `pos`: its active segment if `v` was split,
/// otherwise its whole-life register or spill slot. The float-class analogue of `intLocationAt`. With
/// no splits (`float_segments` empty, every default-path function) this is exactly the old
/// `float`/`float_spill` lookup, so callers threaded through it stay byte-identical.
fn floatLocationAt(alloc: *const Allocation, v: Value, pos: usize) FloatLoc {
    if (alloc.float_segments.get(v)) |segs| {
        var chosen = segs[0]; // non-empty, ascending by `from`
        for (segs) |s| {
            if (s.from <= pos) chosen = s else break;
        }
        return chosen.loc;
    }
    if (alloc.float.get(v)) |r| return .{ .reg = r };
    return .{ .slot = alloc.float_spill.get(v).? };
}

/// Resolve a scalar-float operand to a register. If `v` lives in a float register at `pos`, this
/// returns it. If it lives in a slot, this reloads it from there into `scratch` and returns
/// `scratch`. `d64` picks the load width (fld for f64, flw for f32). A spilled value occupies a full
/// 8-byte slot regardless (an f32 uses the low 4 bytes), mirroring `reloadInt`. `pos` selects a split
/// value's active segment. With no splits it is unobservable (whole-life fallback), so the default
/// path is byte-identical.
fn reloadFloat(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, float_spill_base: u32, v: Value, pos: usize, d64: bool, scratch: FReg) std.mem.Allocator.Error!FReg {
    switch (floatLocationAt(alloc, v, pos)) {
        .reg => |r| return r,
        .slot => |slot| {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fld(scratch, .x2, off) else encode.flw(scratch, .x2, off));
            return scratch;
        },
    }
}
/// The float register to compute `v` into at `pos`: its assigned register, or `scratch` if it lives
/// in a slot there. At a def position a split value's first segment is `.reg`, so `.slot` means a
/// wholly-spilled value, identical to the old `float.get orelse scratch`.
fn dstFloat(alloc: *const Allocation, v: Value, pos: usize, scratch: FReg) FReg {
    return switch (floatLocationAt(alloc, v, pos)) {
        .reg => |r| r,
        .slot => scratch,
    };
}
/// Store a freshly-computed scalar-float `v` (in `fr`) back to its spill slot, if it lives in a slot
/// at `pos`. `d64` picks the store width (fsd for f64, fsw for f32).
fn storeFloat(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, float_spill_base: u32, v: Value, pos: usize, d64: bool, fr: FReg) std.mem.Allocator.Error!void {
    switch (floatLocationAt(alloc, v, pos)) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fsd(fr, .x2, off) else encode.fsw(fr, .x2, off));
        },
    }
}

/// The integer side of an `fcvt` for `ty`, or null when no `fcvt` reads or writes it. A value of
/// 32 bits or fewer lives sign- or zero-extended by its signedness, so the word forms cover it.
fn convertIntFormat(func: *const Function, ty: ir.types.Type) ?encode.IntFormat {
    return switch (func.types.type_kind(ty)) {
        .bool => .wu,
        .int => |i| if (i.bits <= 32)
            (if (i.signedness == .unsigned) .wu else .w)
        else if (i.bits == 64)
            (if (i.signedness == .unsigned) .lu else .l)
        else
            null,
        else => null,
    };
}

/// Whether a reinterpret between `float_ty` and `int_ty` is the 64-bit form, or null when the pair
/// is not f32 with a 32-bit integer or f64 with a 64-bit integer.
fn reinterpretIsDouble(func: *const Function, float_ty: ir.types.Type, int_ty: ir.types.Type) ?bool {
    const bits = switch (func.types.type_kind(int_ty)) {
        .int => |i| i.bits,
        else => return null,
    };
    return switch (func.types.type_kind(float_ty)) {
        .float => |f| switch (f) {
            .f32 => if (bits == 32) false else null,
            .f64 => if (bits == 64) true else null,
            else => null,
        },
        else => null,
    };
}

/// Emit an exact integer-to-float bit reinterpret for already-resolved allocator locations. `d64`
/// picks the 64-bit form (`fmv.d.x`, `fsd`), else the 32-bit one. Integer and float spill slots use
/// their established eight-byte frame strides. Keeping this helper location-driven makes every
/// resident/spilled combination explicit and independently testable.
fn emitIntToFloatReinterpret(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    float_spill_base: u32,
    src: IntLoc,
    dst: FloatLoc,
    d64: bool,
    float_tmp: FReg,
) std.mem.Allocator.Error!void {
    const rs = switch (src) {
        .reg => |r| r,
        .slot => |slot| blk: {
            try code.append(allocator, encode.ld(spill_scratch0, .x2, @intCast(spill_base + slot * 8)));
            break :blk spill_scratch0;
        },
    };
    const rd = switch (dst) {
        .reg => |r| r,
        .slot => float_tmp,
    };
    try code.append(allocator, if (d64) encode.fmv_d_x(rd, rs) else encode.fmv_w_x(rd, rs));
    switch (dst) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fsd(rd, .x2, off) else encode.fsw(rd, .x2, off));
        },
    }
}

/// Emit an exact float-to-integer bit reinterpret for already-resolved allocator locations. `fmv.x.w`
/// sign-extends bit 31 to XLEN on RV64, which is the register form of an i32. For a u32,
/// `zero_extend` adds a shift pair that clears the upper 32 bits before the value can participate
/// in unsigned arithmetic, widening, spilling, or an integer return.
fn emitFloatToIntReinterpret(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    float_spill_base: u32,
    src: FloatLoc,
    dst: IntLoc,
    d64: bool,
    zero_extend: bool,
    float_tmp: FReg,
) std.mem.Allocator.Error!void {
    std.debug.assert(!(d64 and zero_extend));
    const rs = switch (src) {
        .reg => |r| r,
        .slot => |slot| blk: {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fld(float_tmp, .x2, off) else encode.flw(float_tmp, .x2, off));
            break :blk float_tmp;
        },
    };
    const rd = switch (dst) {
        .reg => |r| r,
        .slot => spill_scratch0,
    };
    try code.append(allocator, if (d64) encode.fmv_x_d(rd, rs) else encode.fmv_x_w(rd, rs));
    if (zero_extend) {
        try code.append(allocator, encode.slli(rd, rd, 32));
        try code.append(allocator, encode.srli(rd, rd, 32));
    }
    switch (dst) {
        .reg => {},
        .slot => |slot| try code.append(allocator, encode.sd(rd, .x2, @intCast(spill_base + slot * 8))),
    }
}

fn isScalarIntLike(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .int, .bool, .ptr => true,
        else => false,
    };
}

/// Emit an integer to integer bit reinterpret. A value narrower than 64 bits is held extended to
/// XLEN by its signedness, so the copy is extended again for the destination type: an i32 to u32
/// clears the upper 32 bits, a u32 to i32 copies bit 31 into them.
fn emitIntReinterpret(
    xlen: u7,
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    src: IntLoc,
    dst: IntLoc,
    bits: u16,
    signed: bool,
) std.mem.Allocator.Error!void {
    const rs = switch (src) {
        .reg => |r| r,
        .slot => |slot| blk: {
            try code.append(allocator, ldx(xlen, spill_scratch0, .x2, @intCast(spill_base + slot * 8)));
            break :blk spill_scratch0;
        },
    };
    const rd = switch (dst) {
        .reg => |r| r,
        .slot => spill_scratch0,
    };
    if (bits >= xlen) {
        if (rd != rs) try code.append(allocator, encode.addi(rd, rs, 0));
    } else {
        const shift: u6 = @intCast(xlen - bits);
        try code.append(allocator, encode.slli(rd, rs, shift));
        try code.append(allocator, if (signed) encode.srai(rd, rd, shift) else encode.srli(rd, rd, shift));
    }
    switch (dst) {
        .reg => {},
        .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
    }
}

fn emitIntSelectArm(
    xlen: u7,
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    src: IntLoc,
    dst: IntLoc,
) std.mem.Allocator.Error!void {
    const rs = switch (src) {
        .reg => |r| r,
        .slot => |slot| blk: {
            try code.append(allocator, ldx(xlen, spill_scratch1, .x2, @intCast(spill_base + slot * 8)));
            break :blk spill_scratch1;
        },
    };
    const rd = switch (dst) {
        .reg => |r| r,
        .slot => spill_scratch0,
    };
    if (rd != rs) try code.append(allocator, encode.addi(rd, rs, 0));
    switch (dst) {
        .reg => {},
        .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
    }
}

/// Emit a scalar integer select without requiring any operand or result to remain resident. Only
/// the chosen arm is reloaded, so the condition and two alternatives never need three spill
/// scratches simultaneously. The local branch distances are patched immediately and stay within a
/// handful of instructions.
fn emitSpillSafeIntSelect(
    xlen: u7,
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    cond_loc: IntLoc,
    then_loc: IntLoc,
    else_loc: IntLoc,
    dst_loc: IntLoc,
) std.mem.Allocator.Error!void {
    const cond = switch (cond_loc) {
        .reg => |r| r,
        .slot => |slot| blk: {
            try code.append(allocator, ldx(xlen, spill_scratch0, .x2, @intCast(spill_base + slot * 8)));
            break :blk spill_scratch0;
        },
    };
    const branch_at = code.items.len;
    try code.append(allocator, encode.beq(cond, .x0, 0));
    try emitIntSelectArm(xlen, allocator, code, spill_base, then_loc, dst_loc);
    const jump_at = code.items.len;
    try code.append(allocator, encode.jal(.x0, 0));
    const else_at = code.items.len;
    try emitIntSelectArm(xlen, allocator, code, spill_base, else_loc, dst_loc);
    const end_at = code.items.len;

    code.items[branch_at] = encode.beq(cond, .x0, @intCast((else_at - branch_at) * 4));
    code.items[jump_at] = encode.jal(.x0, @intCast((end_at - jump_at) * 4));
}

fn emitFloatSelectArm(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    float_spill_base: u32,
    src: FloatLoc,
    dst: FloatLoc,
    d64: bool,
    src_tmp: FReg,
    dst_tmp: FReg,
) std.mem.Allocator.Error!void {
    const rs = switch (src) {
        .reg => |r| r,
        .slot => |slot| blk: {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fld(src_tmp, .x2, off) else encode.flw(src_tmp, .x2, off));
            break :blk src_tmp;
        },
    };
    const rd = switch (dst) {
        .reg => |r| r,
        .slot => dst_tmp,
    };
    if (rd != rs) try code.append(allocator, if (d64) encode.fmv_d(rd, rs) else encode.fmv_s(rd, rs));
    switch (dst) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (d64) encode.fsd(rd, .x2, off) else encode.fsw(rd, .x2, off));
        },
    }
}

/// Emit a scalar float select with an integer condition. Like `emitSpillSafeIntSelect`, only the
/// chosen arm is reloaded, so no operand or result has to stay resident.
fn emitSpillSafeFloatSelect(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    spill_base: u32,
    float_spill_base: u32,
    cond_loc: IntLoc,
    then_loc: FloatLoc,
    else_loc: FloatLoc,
    dst_loc: FloatLoc,
    d64: bool,
    src_tmp: FReg,
    dst_tmp: FReg,
) std.mem.Allocator.Error!void {
    const cond = switch (cond_loc) {
        .reg => |r| r,
        .slot => |slot| blk: {
            try code.append(allocator, encode.ld(spill_scratch0, .x2, @intCast(spill_base + slot * 8)));
            break :blk spill_scratch0;
        },
    };
    const branch_at = code.items.len;
    try code.append(allocator, encode.beq(cond, .x0, 0));
    try emitFloatSelectArm(allocator, code, float_spill_base, then_loc, dst_loc, d64, src_tmp, dst_tmp);
    const jump_at = code.items.len;
    try code.append(allocator, encode.jal(.x0, 0));
    const else_at = code.items.len;
    try emitFloatSelectArm(allocator, code, float_spill_base, else_loc, dst_loc, d64, src_tmp, dst_tmp);
    const end_at = code.items.len;

    code.items[branch_at] = encode.beq(cond, .x0, @intCast((else_at - branch_at) * 4));
    code.items[jump_at] = encode.jal(.x0, @intCast((end_at - jump_at) * 4));
}

/// Round `rs` to an integral float with rounding mode `rm` into `rd`. A magnitude at or above
/// 2^23 (f32) or 2^52 (f64) is already integral, and NaN and infinity have the top exponent, so
/// those skip the convert and copy through. The convert result goes into `tmp` when `rd` is `rs`,
/// because `fsgnj` reads the source sign after the convert. That keeps a negative zero result,
/// for example ceil(-0.5). `scratch` is an integer register the sequence clobbers.
pub fn emitRoundToIntegral(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    rd: FReg,
    rs: FReg,
    tmp: FReg,
    scratch: Reg,
    d64: bool,
    rm: encode.RoundingMode,
) std.mem.Allocator.Error!void {
    std.debug.assert(tmp != rs);
    if (d64) {
        try code.append(allocator, encode.fmv_x_d(scratch, rs));
        try code.append(allocator, encode.slli(scratch, scratch, 1));
        try code.append(allocator, encode.srli(scratch, scratch, 53));
        try code.append(allocator, encode.sltiu(scratch, scratch, 1023 + 52));
    } else {
        // `fmv.x.w` sign-extends, so the shift pair drops bit 31 and the copies above it.
        try code.append(allocator, encode.fmv_x_w(scratch, rs));
        try code.append(allocator, encode.slli(scratch, scratch, 33));
        try code.append(allocator, encode.srli(scratch, scratch, 56));
        try code.append(allocator, encode.sltiu(scratch, scratch, 127 + 23));
    }
    if (rd != rs) try code.append(allocator, if (d64) encode.fmv_d(rd, rs) else encode.fmv_s(rd, rs));
    const branch_at = code.items.len;
    try code.append(allocator, encode.beq(scratch, .x0, 0));
    const work = if (rd == rs) tmp else rd;
    if (d64) {
        try code.append(allocator, encode.fcvt_int_d(scratch, rs, .l, rm));
        try code.append(allocator, encode.fcvt_d_int(work, scratch, .l));
        try code.append(allocator, encode.fsgnj_d(work, work, rs));
    } else {
        try code.append(allocator, encode.fcvt_int_s(scratch, rs, .l, rm));
        try code.append(allocator, encode.fcvt_s_int(work, scratch, .l));
        try code.append(allocator, encode.fsgnj_s(work, work, rs));
    }
    if (work != rd) try code.append(allocator, if (d64) encode.fmv_d(rd, work) else encode.fmv_s(rd, work));
    code.items[branch_at] = encode.beq(scratch, .x0, @intCast((code.items.len - branch_at) * 4));
}

/// The vector form of `emitRoundToIntegral` for a `<4 x f32>`. A lane whose exponent is below
/// 127 + 23 converts to an integer and back under the mask in v0, then takes the source sign
/// again. Other lanes (NaN, infinity and large magnitudes) copy through. The compare is on the bits
/// and the converts are masked, so a copied lane raises no flag. `vector_scratch`, v0 and `scratch`
/// are clobbered.
fn emitVectorRoundToIntegral(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    vd: VReg,
    vs: VReg,
    scratch: Reg,
    rm: encode.RoundingMode,
) std.mem.Allocator.Error!void {
    std.debug.assert(vs != vector_scratch and vd != vector_scratch);
    const work = vector_scratch;
    try code.append(allocator, encode.vsll_vi(work, vs, 1));
    try loadImm32(allocator, code, scratch, (127 + 23) << 24);
    try code.append(allocator, encode.vmsltu_vx(.v0, work, scratch));
    if (rm == .rtz) {
        try code.append(allocator, encode.masked(encode.vfcvt_rtz_x_f_v(work, vs)));
    } else {
        try code.append(allocator, encode.fsrmi(scratch, rm));
        try code.append(allocator, encode.masked(encode.vfcvt_x_f_v(work, vs)));
        try code.append(allocator, encode.fsrm(scratch));
    }
    try code.append(allocator, encode.masked(encode.vfcvt_f_x_v(work, work)));
    try code.append(allocator, encode.masked(encode.vfsgnj_vv(work, work, vs)));
    try code.append(allocator, encode.vmerge_vvm(vd, vs, work));
}

/// The sp-relative byte offset of f128 value `v`'s LOW 64-bit half in its 16-byte class-4 slot (the
/// HIGH half sits at `+8`). Every f128 value is spill-resident (its register pool is empty), so it
/// always has a `quad_spill` entry. A missing one is a codegen bug, not a runtime condition.
fn quadSlotOff(alloc: *const Allocation, quad_spill_base: u32, v: Value) i12 {
    return @intCast(quad_spill_base + alloc.quad_spill.get(v).? * 16);
}

/// Emit one split-boundary action (see `SplitAction`). Class 0 is the integer file (sd/ld to
/// `spill_base`, `mv` for a re-home). Class 1 is the scalar-float file (fsd|fsw / fld|flw to
/// `float_spill_base`, `fmv` for a re-home, with the width taken from the value's type). The native
/// `allocateRegisters` only ever produces class-0 `.store`/`.reload` actions, so those arms are
/// byte-identical to the inline drain they replace. `.move`, class 1, class 2, class 3, and
/// `.slot_to_slot` are reachable only through the Wimmer path. Class 3 (et-soc VPU) stores and
/// reloads a 32-byte packed slot with `fsw.ps`/`flw.ps` on `vpu_vspill_base`. Its reg-to-reg re-home
/// has no packed move instruction, so it round-trips through the reserved 32-byte `vpu_pack_base`
/// scratch slot (`fsw.ps` then `flw.ps`).
/// `.slot_to_slot` re-homes a spilled value from `move_from_slot` to `slot` without ever giving it a
/// value register. It reloads the source slot into the class scratch, the same register
/// `riscv64RegDescription` reserves out of every pool for that class (int `spill_scratch0`/x6, float
/// `float_scratch`/f31, or `float_spill_scratch0_vpu`/f8 in vpu mode, since f31 stays reserved
/// vpu-vector headroom, RVV `vector_scratch`/v31, VPU `float_scratch`/f31). Then it stores the
/// scratch straight back out to `slot`, at the same width the store/reload arms use. `vpu` selects
/// the class-1 scratch, the same selection `riscv64RegDescription` makes. It is otherwise unused.
fn emitSplitAction(xlen: u7, allocator: std.mem.Allocator, code: *std.ArrayList(u32), func: *const Function, spill_base: u32, float_spill_base: u32, vspill_base: u32, vpu_vspill_base: u32, vpu_pack_base: u32, vpu: bool, act: SplitAction) std.mem.Allocator.Error!void {
    switch (act.class) {
        0 => switch (act.kind) {
            .store => try code.append(allocator, sdx(xlen, act.reg, .x2, @intCast(spill_base + act.slot * 8))),
            .reload => try code.append(allocator, ldx(xlen, act.reg, .x2, @intCast(spill_base + act.slot * 8))),
            .move => if (act.reg != act.from_reg) try code.append(allocator, encode.addi(act.reg, act.from_reg, 0)),
            .slot_to_slot => {
                const off_src: i12 = @intCast(spill_base + act.move_from_slot * 8);
                const off_dst: i12 = @intCast(spill_base + act.slot * 8);
                try code.append(allocator, ldx(xlen, spill_scratch0, .x2, off_src));
                try code.append(allocator, sdx(xlen, spill_scratch0, .x2, off_dst));
            },
        },
        1 => {
            const off: i12 = @intCast(float_spill_base + act.slot * 8);
            const d64 = is64Float(func, func.valueType(act.value));
            switch (act.kind) {
                .store => try code.append(allocator, if (d64) encode.fsd(act.freg, .x2, off) else encode.fsw(act.freg, .x2, off)),
                .reload => try code.append(allocator, if (d64) encode.fld(act.freg, .x2, off) else encode.flw(act.freg, .x2, off)),
                .move => if (act.freg != act.from_freg) try code.append(allocator, if (d64) encode.fmv_d(act.freg, act.from_freg) else encode.fmv_s(act.freg, act.from_freg)),
                .slot_to_slot => {
                    const scratch: FReg = if (vpu) float_spill_scratch0_vpu else float_scratch;
                    const off_src: i12 = @intCast(float_spill_base + act.move_from_slot * 8);
                    try code.append(allocator, if (d64) encode.fld(scratch, .x2, off_src) else encode.flw(scratch, .x2, off_src));
                    try code.append(allocator, if (d64) encode.fsd(scratch, .x2, off) else encode.fsw(scratch, .x2, off));
                },
            }
        },
        2 => {
            // RVV vector: a 16-byte <4 x f32> slot. vse32/vle32 need the slot address in a GPR, so
            // compute it into `spill_scratch1` (x8, reserved out of every pool). A reg-to-reg re-home is
            // a whole-register `vmv.v.v`. This is the class a vector live across a call spills through.
            const off: i12 = @intCast(vspill_base + act.slot * 16);
            switch (act.kind) {
                .store => {
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, off));
                    try code.append(allocator, encode.vse32(act.vreg, spill_scratch1));
                },
                .reload => {
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, off));
                    try code.append(allocator, encode.vle32(act.vreg, spill_scratch1));
                },
                .move => if (act.vreg != act.from_vreg) try code.append(allocator, encode.vmv_v_v(act.vreg, act.from_vreg)),
                .slot_to_slot => {
                    const off_src: i12 = @intCast(vspill_base + act.move_from_slot * 16);
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, off_src));
                    try code.append(allocator, encode.vle32(vector_scratch, spill_scratch1));
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, off));
                    try code.append(allocator, encode.vse32(vector_scratch, spill_scratch1));
                },
            }
        },
        3 => {
            // et-soc VPU vector: a 32-byte (8 x f32) slot addressed by `fsw.ps`/`flw.ps`'s own 12-bit
            // displacement off `sp` (no address register needed). A reg-to-reg re-home has no packed VPU
            // move instruction, so it round-trips through the reserved 32-byte `vpu_pack_base` scratch
            // slot: `fsw.ps` the source, then `flw.ps` into the destination (each move is atomic, so a
            // shared scratch slot is safe even inside a parallel-move cycle). This is the class a VPU
            // value live across a call spills through (every f16..f27 register is caller-saved).
            const off: i12 = @intCast(vpu_vspill_base + act.slot * 32);
            switch (act.kind) {
                .store => try code.append(allocator, encode.fsw_ps(act.freg, .x2, off)),
                .reload => try code.append(allocator, encode.flw_ps(act.freg, .x2, off)),
                .move => if (act.freg != act.from_freg) {
                    try code.append(allocator, encode.fsw_ps(act.from_freg, .x2, @intCast(vpu_pack_base)));
                    try code.append(allocator, encode.flw_ps(act.freg, .x2, @intCast(vpu_pack_base)));
                },
                .slot_to_slot => {
                    const off_src: i12 = @intCast(vpu_vspill_base + act.move_from_slot * 32);
                    try code.append(allocator, encode.flw_ps(float_scratch, .x2, off_src));
                    try code.append(allocator, encode.fsw_ps(float_scratch, .x2, off));
                },
            }
        },
        else => unreachable,
    }
}

/// Loads a full register: `lw` on a 32 bit target, `ld` on a 64 bit target.
fn ldx(xlen: u7, rd: Reg, rs1: Reg, imm: i12) u32 {
    return if (xlen == 32) encode.lw(rd, rs1, imm) else encode.ld(rd, rs1, imm);
}

/// Stores a full register: `sw` on a 32 bit target, `sd` on a 64 bit target.
fn sdx(xlen: u7, rs2: Reg, rs1: Reg, imm: i12) u32 {
    return if (xlen == 32) encode.sw(rs2, rs1, imm) else encode.sd(rs2, rs1, imm);
}

/// Materialize a 32-bit value into integer register `rd`. When `bits` does not fit a 12-bit
/// signed immediate, this emits `lui rd, hi` immediately followed by `addi rd, rd, lo`. The pair
/// is adjacent by construction (the same hi/lo address-pair shape `caps.fuse_addr_hi_lo` guards for
/// `.global_addr`), but this helper is a free function called from about 25 sites with no `ModelCaps`
/// in scope. So it carries no adjacency assert of its own. Threading `caps` through every call
/// site just for an assert is not worth it, and the invariant holds unconditionally regardless.
/// The integer register that holds `bits` for a move into a float register. Zero is x0.
fn floatBitsReg(allocator: std.mem.Allocator, code: *std.ArrayList(u32), bits: u64, wide: bool) std.mem.Allocator.Error!Reg {
    if (bits == 0) return .x0;
    if (wide) try loadImm64(allocator, code, scratch_reg, bits) else try loadImm32(allocator, code, scratch_reg, @truncate(bits));
    return scratch_reg;
}

fn loadImm32(allocator: std.mem.Allocator, code: *std.ArrayList(u32), rd: Reg, bits: u32) std.mem.Allocator.Error!void {
    const signed: i32 = @bitCast(bits);
    if (signed >= -2048 and signed <= 2047) {
        try code.append(allocator, encode.addi(rd, .x0, @intCast(signed)));
    } else {
        const hi: u20 = @truncate((bits +% 0x800) >> 12);
        const lo: i12 = @bitCast(@as(u12, @truncate(bits)));
        try code.append(allocator, encode.lui(rd, hi));
        if (lo != 0) try code.append(allocator, encode.addi(rd, rd, lo));
        // Rounding the upper bits can make LUI sign-extend a positive constant.
        if (signed > 0 and hi == 0x80000) {
            try code.append(allocator, encode.slli(rd, rd, 32));
            try code.append(allocator, encode.srli(rd, rd, 32));
        }
    }
}

/// Materialize a full 64-bit value into integer register `rd`. Small values fold to a single
/// `addi`. Signed-32-bit values use `loadImm32`. Wider values peel off a signed
/// 12-bit digit, then combine adjacent zero digits into the same left shift.
fn loadImm64(allocator: std.mem.Allocator, code: *std.ArrayList(u32), rd: Reg, value: u64) std.mem.Allocator.Error!void {
    const signed: i64 = @bitCast(value);
    if (signed >= -2048 and signed <= 2047) {
        try code.append(allocator, encode.addi(rd, .x0, @intCast(signed)));
        return;
    }
    if (signed >= std.math.minInt(i32) and signed <= std.math.maxInt(i32)) {
        try loadImm32(allocator, code, rd, @truncate(value));
        return;
    }
    const low: i12 = @truncate(signed);
    const upper = (signed >> 12) + @as(i64, @intFromBool(low < 0));
    const zeros: u6 = @intCast(@ctz(@as(u64, @bitCast(upper))));
    try loadImm64(allocator, code, rd, @bitCast(upper >> zeros));
    try code.append(allocator, encode.slli(rd, rd, zeros + 12));
    if (low != 0) try code.append(allocator, encode.addi(rd, rd, low));
}

/// Materialize `value` cut to the register width `xlen`. A 32 bit target never emits a shift pair.
fn loadImm(allocator: std.mem.Allocator, code: *std.ArrayList(u32), xlen: u7, rd: Reg, value: u64) std.mem.Allocator.Error!void {
    if (xlen == 64) return loadImm64(allocator, code, rd, value);
    const bits: u32 = @truncate(value);
    const signed: i32 = @bitCast(bits);
    if (signed >= -2048 and signed <= 2047) {
        try code.append(allocator, encode.addi(rd, .x0, @intCast(signed)));
        return;
    }
    const lo: i12 = @bitCast(@as(u12, @truncate(bits)));
    try code.append(allocator, encode.lui(rd, @truncate((bits +% 0x800) >> 12)));
    if (lo != 0) try code.append(allocator, encode.addi(rd, rd, lo));
}

// A shift sees the whole register. Optimized narrow arithmetic can leave bits above the IR type's
// width, so extend from the source width first. A value that fills the register is returned as is.
fn extend(allocator: std.mem.Allocator, code: *std.ArrayList(u32), xlen: u7, dst: Reg, source: Reg, bits: u32, unsigned: bool) std.mem.Allocator.Error!Reg {
    if (bits >= xlen) return source;
    const shift: u6 = @intCast(xlen - bits);
    try code.append(allocator, encode.slli(dst, source, shift));
    try code.append(allocator, if (unsigned)
        encode.srli(dst, dst, shift)
    else
        encode.srai(dst, dst, shift));
    return dst;
}

fn wordShiftImmediate(func: *const Function, ty: ir.types.Type, amount: i64, dst: Reg, src: Reg) ?u32 {
    // A positive logical shift clears bit 31, so SRLIW's sign extension also
    // gives the canonical unsigned result. Shift zero needs the normal path.
    if (intBits(func, ty, 64) != 32 or amount <= 0 or amount >= 32) return null;
    const shift: u5 = @intCast(amount);
    return if (isUnsignedInt(func, ty)) encode.srliw(dst, src, shift) else encode.sraiw(dst, src, shift);
}

/// Round `x` up to a multiple of `a` (a power of two).
fn alignUp(x: u32, a: u32) u32 {
    return (x + a - 1) & ~(a - 1);
}

/// True if `func` contains any `matmul` op (used to reserve the et-soc tensor staging scratch in
/// the frame). Cheap: matmul is rare and functions are small, so a full scan is fine.
fn functionHasMatmul(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (func.opcode(inst) == .matmul) return true;
        }
    }
    return false;
}

/// True if `func` contains any `embedded` matmul, that is, one that is not the whole reachable
/// function and so needs the self-contained save/restore lowering (which draws a stack save-area from
/// the frame). Reserving that area is gated on this, so a function with only whole-function or
/// standalone matmuls (every matmul built today) keeps its frame, and therefore its emitted bytes,
/// unchanged.
fn functionHasEmbeddedMatmul(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            switch (func.opcode(inst)) {
                .matmul => |mmv| if (mmv.embedded) return true,
                else => {},
            }
        }
    }
    return false;
}

/// True when the function holds any value the embedded matmul's per-float 32-bit save cannot preserve
/// across it: an f64 (64-bit), or a vector (RVV/VPU, wider than 32 bits) that lives in a float
/// register. The embedded save/restore stores each clobbered float register as a 32-bit `fsw` (the
/// et-soc fp32 case, the only float width sw-sysemu implements). A live f64 or vector crossing an
/// embedded matmul would lose its high bits, so this function rejects that case cleanly instead of
/// silently miscompiling it. fp32-scalar surroundings (the recognizer's target) are unaffected.
fn functionHasWideFloatValue(func: *const Function) bool {
    var i: usize = 0;
    while (i < func.valueCount()) : (i += 1) {
        const v: Value = @fromBackingInt(@intCast(@as(u32, @intCast(i))));
        switch (func.types.type_kind(func.valueType(v))) {
            .float => |f| if (f == .f64) return true,
            .vector => return true,
            else => {},
        }
    }
    return false;
}

/// Registers holding a/b/c for the duration of an embedded matmul lowering, so the base pointers are
/// stable regardless of where the allocator placed a/b/c (they may land in the op's scratch set in an
/// embedded context). x29/x30 are caller-saved temps the matmul body never otherwise uses. x9 is a
/// callee-saved temp used as the third holder. All three are saved on entry and restored on exit, so
/// any live-across value the allocator put in them survives.
const matmul_holder_a: Reg = .x29;
const matmul_holder_b: Reg = .x30;
const matmul_holder_c: Reg = .x9;

/// The embedded-matmul stack save-area layout. Ten int slots (8 bytes each): the 4 clobbered scratch
/// temps, the 3 holder registers' incoming values, and 3 a/b/c pointer transfer slots. Then up to 32
/// float slots (4 bytes each) for the worst-case TenC clobber f0..f31. See `matmul_save_base`. The
/// float saves are 32-bit `fsw`/`flw` (not 64-bit `fsd`/`fld`): the et-soc tensor unit holds fp32
/// accumulators and every et-soc scalar float is fp32, so the low 32 bits are the whole value, and
/// the sw-sysemu oracle implements the 32-bit scalar float load/store but not the 64-bit doubleword
/// forms. (A live f64 or 256-bit VPU vector across an embedded matmul would need a wider save, so
/// `functionHasWideFloatValue` rejects that combination up front rather than truncating it.)
const matmul_save_int_slots: u32 = 10;
const matmul_save_int_bytes: u32 = matmul_save_int_slots * 8; // 80
const matmul_save_float_bytes: u32 = 32 * 4; // 128, worst case f0..f31 saved as fp32 each

/// Materialize `base_reg + offset` (a compile-time byte offset) into `dst`, or return `base_reg`
/// unchanged (emitting nothing) when `offset` is zero. Used by the matmul lowering to form
/// sub-tile pointers from a runtime a/b/c pointer plus a compile-time tile offset.
fn emitPtrPlusOffset(allocator: std.mem.Allocator, code: *std.ArrayList(u32), dst: Reg, base_reg: Reg, offset: u64) std.mem.Allocator.Error!Reg {
    if (offset == 0) return base_reg;
    try loadImm64(allocator, code, dst, offset);
    try code.append(allocator, encode.add(dst, base_reg, dst));
    return dst;
}

/// Load a `num_rows` x `width` (element size `elem_bytes`, 1/2/4) sub-tile of a real row-major
/// matrix into consecutive L1 scratchpad lines `dst_scp .. dst_scp+num_rows-1`, then
/// `tensor_wait` on `id`. `tensor_fma` reads one row-major matrix row per SCP line (the low
/// `width` elements of each 64-byte line are the valid data), so every row must land on its own
/// line. This is the A-operand layout for every dtype, and also the B-operand layout for fp32 only
/// (fp16/int8 B needs the K-interleaved transpose-pack `emitMatmulLoadBPacked`, since the tensor
/// unit reads those B lines as `factor` consecutive-K elements per column, not one row per line).
///
/// The et-soc `tensor_load` can only address 64-byte-aligned lines with a 64-byte-granular stride.
/// Hardware masks both the descriptor address and the x31 stride with `~0x3f` (sw-sysemu
/// tensors.cpp `tensor_load_start`: `addr = control & 0xFFFFFFFFFFC0`, `stride = X31 &
/// 0xFFFFFFFFFFC0`). A real row-major sub-tile has rows `row_pitch` bytes apart (k*4 for A, n*4 for
/// B). That pitch is a multiple of 64 only when the matrix's inner dimension is a multiple of 16.
/// So:
///   - `row_pitch % 64 == 0`: load the rows directly with one strided `tensor_load`.
///   - otherwise: stage the rows into `stage_ptr` (a 64-byte-aligned scratch with 64-byte row
///     pitch) via scalar word copies, then one stride-64 `tensor_load` from the staging buffer.
/// The sub-tile base (`base_reg + tile_off`) is always 64-byte aligned (both `tile_off`, a
/// multiple of 64, and the caller's 64-aligned base), so the descriptor's address mask drops nothing.
/// Emit a scalar load of `elem_bytes` (1/2/4) from `imm(rs1)` into `rd`. Widths select
/// `lb`/`lh`/`lw`. The matmul staging only ever copies (never interprets) the bytes, so the
/// sign of the load is irrelevant (the paired store writes back the same width). Programmer
/// error for any other width.
fn emitScalarLoad(allocator: std.mem.Allocator, code: *std.ArrayList(u32), elem_bytes: u32, rd: Reg, rs1: Reg, imm: i12) std.mem.Allocator.Error!void {
    try code.append(allocator, switch (elem_bytes) {
        1 => encode.lb(rd, rs1, imm),
        2 => encode.lh(rd, rs1, imm),
        4 => encode.lw(rd, rs1, imm),
        else => unreachable, // matmul dtypes are int8/fp16/fp32, so only 1, 2, or 4 bytes
    });
}

/// Emit a scalar store of `elem_bytes` (1/2/4) of `rs2` to `imm(rs1)`. Sibling of
/// `emitScalarLoad`. `sb`/`sh`/`sw` write only the low `elem_bytes` of `rs2`. Programmer error
/// for any other width.
fn emitScalarStore(allocator: std.mem.Allocator, code: *std.ArrayList(u32), elem_bytes: u32, rs2: Reg, rs1: Reg, imm: i12) std.mem.Allocator.Error!void {
    try code.append(allocator, switch (elem_bytes) {
        1 => encode.sb(rs2, rs1, imm),
        2 => encode.sh(rs2, rs1, imm),
        4 => encode.sw(rs2, rs1, imm),
        else => unreachable, // matmul dtypes are int8/fp16/fp32, so only 1, 2, or 4 bytes
    });
}

fn emitMatmulLoadSubtile(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    base_reg: Reg,
    tile_off: u64,
    row_pitch: u64,
    num_rows: u16,
    width: u16,
    elem_bytes: u32,
    dst_scp: u6,
    id: u1,
    stage_ptr: Reg,
    addr_scratch: Reg,
    copy_tmp: Reg,
    desc: Reg,
    stride_reg: Reg,
) std.mem.Allocator.Error!void {
    // Static descriptor bits: dst_start (SCP line) in [58:53], (num_rows-1) in [3:0], addr 0. The
    // 64-aligned base is OR'd in below (its low 6 bits are zero, so num_rows-1 never collides).
    const load_static = encode.packTensorLoad(dst_scp, @intCast(num_rows), 0, false, false, false);
    if (row_pitch % 64 == 0) {
        // Direct strided load: x31 = stride|id, descriptor = static | (base + tile_off).
        try loadImm64(allocator, code, stride_reg, encode.tensorLoadX31(row_pitch, id));
        const addr_reg = try emitPtrPlusOffset(allocator, code, addr_scratch, base_reg, tile_off);
        try loadImm64(allocator, code, desc, load_static);
        try code.append(allocator, encode.or_(desc, desc, addr_reg));
        try code.append(allocator, encode.csrw(encode.CSR_TENSOR_LOAD, desc));
    } else {
        // Stage each row's `width` elements (of `elem_bytes` each) into stage_ptr[i*64 ..] with
        // scalar copies (element granular, so no 64-byte source alignment is needed), then load
        // stride-64 from the stage. The staged line is row-major packed (element c at byte
        // c*elem_bytes), exactly how tensor_fma reads an A row from an SCP line (A[i][k] =
        // SCP[astart+i].{u8/f16/f32}[k], tensors.cpp fma execute functions). Offsets stay tiny:
        // i*64 (i<16) + c*elem_bytes (c*4 <= 60 worst case) <= 1020, all fit the imm12.
        var i: u16 = 0;
        while (i < num_rows) : (i += 1) {
            const row_off = tile_off + @as(u64, i) * row_pitch;
            const src = try emitPtrPlusOffset(allocator, code, addr_scratch, base_reg, row_off);
            var c: u16 = 0;
            while (c < width) : (c += 1) {
                try emitScalarLoad(allocator, code, elem_bytes, copy_tmp, src, @intCast(@as(u32, c) * elem_bytes));
                try emitScalarStore(allocator, code, elem_bytes, copy_tmp, stage_ptr, @intCast(@as(u32, i) * 64 + @as(u32, c) * elem_bytes));
            }
        }
        try loadImm64(allocator, code, stride_reg, encode.tensorLoadX31(64, id));
        try loadImm64(allocator, code, desc, load_static);
        try code.append(allocator, encode.or_(desc, desc, stage_ptr));
        try code.append(allocator, encode.csrw(encode.CSR_TENSOR_LOAD, desc));
    }
    // tensor_wait on this load's event id (0 or 1). The load already executed synchronously under
    // sw-sysemu (non-coop), but the wait is required on real hardware before the fma reads the SCP.
    try loadImm32(allocator, code, desc, id);
    try code.append(allocator, encode.csrw(encode.CSR_TENSOR_WAIT, desc));
}

/// Load and K-interleave-transpose-pack a `kslice` x `cols` sub-tile of a real row-major
/// fp16/int8 B matrix into `kslice/factor` L1 scratchpad lines starting at `dst_scp`, then
/// `tensor_wait` on `id`. This applies only for `factor > 1` (fp16 factor=2, int8 factor=4). fp32 B
/// uses the plain row-per-line `emitMatmulLoadSubtile`.
///
/// Reason for the transpose-pack: for the multi-element-per-K dtypes, the tensor unit does not read
/// B as one row per SCP line. Instead it reads `factor` consecutive-K elements packed into a fixed
/// 4-byte slot per output column. From sw-sysemu `tensor_fma16a32_execute` (tensors.cpp:1322) and
/// `tensor_ima8a32_execute` (:1424): for contraction index `k`, B lives in line `bstart + k/factor`,
/// and element B[k+x][j] is read from that line as `f16[2*j + x]` (fp16) or `u8[j*4 + x]` (int8),
/// that is, byte `j*4 + x*elem_bytes` (x in 0..factor). So SCP line p holds, for each column j, the
/// `factor` elements B[factor*p + 0..factor-1][j] in a 4-byte group (`factor * elem_bytes == 4`).
/// The source B is plain row-major (`B[kk][j]` at byte `kk*n_pitch + j*elem_bytes`), so this is a
/// (factor x cols) to (cols x factor) transpose done with scalar copies. `kslice` is a multiple of
/// `factor` (the caller rejects `k % factor != 0`), so every line is fully populated.
fn emitMatmulLoadBPacked(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    base_reg: Reg,
    tile_off: u64,
    n_pitch: u64,
    elem_bytes: u32,
    factor: u32,
    kslice: u16,
    cols: u16,
    dst_scp: u6,
    id: u1,
    stage_ptr: Reg,
    addr_scratch: Reg,
    copy_tmp: Reg,
    desc: Reg,
    stride_reg: Reg,
) std.mem.Allocator.Error!void {
    std.debug.assert(@as(u32, factor) * elem_bytes == 4); // fp16: 2*2, int8: 4*1 (one 4-byte column slot)
    std.debug.assert(kslice % factor == 0); // caller guarantees k (and thus every slice) is factor-aligned
    const lines: u16 = @intCast(kslice / factor);
    // Stage into `stage_ptr`: line p (SCP line dst_scp+p), column j, sub-K x -> byte
    // p*64 + j*4 + x*elem_bytes, sourced from B[factor*p + x][j]. Offsets: p*64 (p<16) + j*4 (<=60)
    // + x*elem_bytes (<=3) <= 1023, and the source column offset j*elem_bytes (<=30) both fit imm12.
    var p: u16 = 0;
    while (p < lines) : (p += 1) {
        var x: u32 = 0;
        while (x < factor) : (x += 1) {
            const row_k = @as(u64, p) * factor + x; // K index of this staged sub-row
            const src = try emitPtrPlusOffset(allocator, code, addr_scratch, base_reg, tile_off + row_k * n_pitch);
            var j: u16 = 0;
            while (j < cols) : (j += 1) {
                try emitScalarLoad(allocator, code, elem_bytes, copy_tmp, src, @intCast(@as(u32, j) * elem_bytes));
                try emitScalarStore(allocator, code, elem_bytes, copy_tmp, stage_ptr, @intCast(@as(u32, p) * 64 + @as(u32, j) * 4 + x * elem_bytes));
            }
        }
    }
    // One stride-64 tensor_load of `lines` lines from the staging buffer into SCP dst_scp..
    try loadImm64(allocator, code, stride_reg, encode.tensorLoadX31(64, id));
    const load_static = encode.packTensorLoad(dst_scp, @intCast(lines), 0, false, false, false);
    try loadImm64(allocator, code, desc, load_static);
    try code.append(allocator, encode.or_(desc, desc, stage_ptr));
    try code.append(allocator, encode.csrw(encode.CSR_TENSOR_LOAD, desc));
    // tensor_wait (required on hardware before the fma reads the SCP. A no-op under sw-sysemu).
    try loadImm32(allocator, code, desc, id);
    try code.append(allocator, encode.csrw(encode.CSR_TENSOR_WAIT, desc));
}

/// Load the 64-byte-aligned staging line at `stage_ptr` (already populated by the caller with this
/// line's 16 or `cols` fp32/int32 words) into SCP line `scp_line`, then tensor_wait it. Shared by
/// every matmul-quant SCP-line load (bias, scale, zero-point): each is a distinct 4-byte-per-column
/// vector that lands on its own consecutive SCP line, staged and loaded the same way. Mirrors the
/// direct-load sequence the non-quant A/B path uses (`emitMatmulLoadSubtile`), just without the
/// per-row stage loop since the caller already wrote the whole line.
fn emitQuantScpLineLoad(allocator: std.mem.Allocator, code: *std.ArrayList(u32), scp_line: u6, stage_ptr: Reg, desc: Reg, stride_reg: Reg) std.mem.Allocator.Error!void {
    const static = encode.packTensorLoad(scp_line, 1, 0, false, false, false);
    try loadImm64(allocator, code, stride_reg, encode.tensorLoadX31(64, 0));
    try loadImm64(allocator, code, desc, static);
    try code.append(allocator, encode.or_(desc, desc, stage_ptr));
    try code.append(allocator, encode.csrw(encode.CSR_TENSOR_LOAD, desc));
    try loadImm32(allocator, code, desc, @intCast(encode.TENSOR_WAIT_LOAD_0));
    try code.append(allocator, encode.csrw(encode.CSR_TENSOR_WAIT, desc));
}

/// Size in bytes of a stack slot for `ty`. Aggregates are not yet supported.
fn typeSize(func: *const Function, ty: ir.types.Type, xlen: u7) Error!u32 {
    return switch (func.types.type_kind(ty)) {
        .bool => 1,
        .int => |i| (@as(u32, i.bits) + 7) / 8,
        .float => |f| switch (f) {
            .f32 => 4,
            .f64 => 8,
            // Size only, not lowering: riscv64 has no f16 codegen yet.
            .f16 => 2,
            // Size only, not lowering: riscv64 has no f128 codegen yet.
            .f128 => 16,
        },
        .ptr => xlen / 8,
        // A blob-typed alloca, sized for its stack slot only (element count times element size,
        // like aarch64). The frontend stores an aggregate local as an array-of-64-bit-words blob
        // (a struct local, a by-value struct return destination slot, or an aggregate `va_list`),
        // so a function with any of those needs to size it. This was once gated on `is_variadic`,
        // which rejected a struct local on riscv64. A function with no aggregate
        // alloca never reaches this arm, so its frame stays byte-identical.
        .array => |a| @as(u32, @intCast(a.len)) * try typeSize(func, a.elem, xlen),
        .vector => |v| v.len * try typeSize(func, v.elem, xlen),
        else => error.Unsupported,
    };
}

test "typeSize reports 2 bytes for f16, unlike 4 for f32 and 8 for f64" {
    // f16 has no riscv64 codegen yet (a later task), but the size switch itself
    // must already know f16 is a 2-byte scalar so it stays exhaustive.
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f16_t = try func.types.intern(.{ .float = .f16 });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f64_t = try func.types.intern(.{ .float = .f64 });

    try std.testing.expectEqual(@as(u32, 2), try typeSize(&func, f16_t, 64));
    try std.testing.expectEqual(@as(u32, 4), try typeSize(&func, f32_t, 64));
    try std.testing.expectEqual(@as(u32, 8), try typeSize(&func, f64_t, 64));
}

/// A register-to-register move within one register class.
fn Move(comptime R: type) type {
    return struct { src: R, dst: R };
}

/// A register-to-register integer move, used for shuffling call arguments and integer block-edge
/// arguments into place.
const RegMove = Move(Reg);

/// Emit `moves_in` (dst-from-src copies within one register class) as a parallel copy: every dst ends
/// holding its src's original value. Non-conflicting moves (a dst that is no other move's source) go
/// first. The remainder form permutation cycles (for example, swapping two registers), broken by
/// staging one value through `scratch`. `emit(allocator, code, dst, src)` appends the class's move
/// instruction.
///
/// `scratch` must be a register reserved out of the allocatable pool for that class, so it is never
/// itself a move source or destination. A single scratch suffices even with several disjoint cycles:
/// after a cycle is broken, its redirected (scratch-reading) move is emittable in the very next inner
/// pass, so the scratch is always consumed before a later cycle-break reuses it.
fn parallelMove(
    comptime R: type,
    allocator: std.mem.Allocator,
    code: *std.ArrayList(u32),
    moves_in: []const Move(R),
    scratch: R,
    comptime emitMove: fn (std.mem.Allocator, *std.ArrayList(u32), R, R) std.mem.Allocator.Error!void,
) std.mem.Allocator.Error!void {
    var moves: std.ArrayList(Move(R)) = .empty;
    defer moves.deinit(allocator);
    for (moves_in) |m| if (m.src != m.dst) try moves.append(allocator, m);

    while (moves.items.len > 0) {
        var emitted = false;
        var i: usize = 0;
        while (i < moves.items.len) {
            const m = moves.items[i];
            var is_src = false;
            for (moves.items, 0..) |o, j| {
                if (j != i and o.src == m.dst) {
                    is_src = true;
                    break;
                }
            }
            if (is_src) {
                i += 1;
            } else {
                try emitMove(allocator, code, m.dst, m.src); // mv dst, src
                _ = moves.swapRemove(i);
                emitted = true;
            }
        }
        if (!emitted) {
            // Remaining moves form one or more cycles. Break by saving a
            // destination into the scratch and redirecting reads of it.
            const m = moves.items[0];
            try emitMove(allocator, code, scratch, m.dst); // save dst
            for (moves.items) |*o| {
                if (o.src == m.dst) o.src = scratch;
            }
            try emitMove(allocator, code, m.dst, m.src); // mv dst, src
            _ = moves.orderedRemove(0);
        }
    }
}

/// Append `mv dst, src` (an `addi dst, src, 0`).
fn emitIntMove(allocator: std.mem.Allocator, code: *std.ArrayList(u32), dst: Reg, src: Reg) std.mem.Allocator.Error!void {
    try code.append(allocator, encode.addi(dst, src, 0));
}

/// A call to this name reads the cycle counter of the hart on the et-soc model.
pub const et_cycle_counter = "et.hpmcounter3";
/// A call to this name, with one integer argument, writes that argument to the prefetch CSR.
/// Bits 63:62 are unused, bits 59:58 the cache level, bits 47:6 the address, bits 3:0 the line
/// count. The stride register is set to zero.
pub const et_prefetch = "et.prefetch_va";
const et_csr_hpmcounter3: u12 = 0xC03;
const et_csr_prefetch_va: u12 = 0x81F;

/// Append `fmv.d dst, src`. A full 64-bit register copy: it relocates the exact bits (an f32 value's
/// NaN-boxed low half included), so it correctly moves f32 and f64 values alike across an edge.
fn emitFloatMove(allocator: std.mem.Allocator, code: *std.ArrayList(u32), dst: FReg, src: FReg) std.mem.Allocator.Error!void {
    try code.append(allocator, encode.fmv_d(dst, src));
}

/// Append `vmv.v.v dst, src` (whole-vector register copy).
fn emitVectorMove(allocator: std.mem.Allocator, code: *std.ArrayList(u32), dst: VReg, src: VReg) std.mem.Allocator.Error!void {
    try code.append(allocator, encode.vmv_v_v(dst, src));
}

/// One outgoing stack argument: an integer register source, or a float value in the integer
/// convention.
const StackArg = union(enum) {
    int: Reg,
    float: struct { value: Value, d64: bool },
};

/// A float argument move into its fa register.
const FloatArgMove = struct { value: Value, dst: FReg, d64: bool };

/// Move the float arguments into their fa registers. When no move overwrites a register that a
/// later move reads, the moves go in order. Otherwise the register moves go through a parallel
/// move, and each slot source then loads straight into its fa register.
fn emitFloatArgMoves(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, float_spill_base: u32, pos: usize, scratch: FReg, moves: []const FloatArgMove) std.mem.Allocator.Error!void {
    var in_order = true;
    for (moves, 0..) |earlier, i| {
        for (moves[i + 1 ..]) |later| switch (floatLocationAt(alloc, later.value, pos)) {
            .reg => |r| if (r == earlier.dst) {
                in_order = false;
            },
            .slot => {},
        };
    }
    if (in_order) {
        for (moves) |m| {
            const src = try reloadFloat(allocator, code, alloc, float_spill_base, m.value, pos, m.d64, scratch);
            if (src != m.dst) try code.append(allocator, if (m.d64) encode.fmv_d(m.dst, src) else encode.fmv_s(m.dst, src));
        }
        return;
    }
    var reg_moves: std.ArrayList(Move(FReg)) = .empty;
    defer reg_moves.deinit(allocator);
    for (moves) |m| switch (floatLocationAt(alloc, m.value, pos)) {
        .reg => |r| try reg_moves.append(allocator, .{ .src = r, .dst = m.dst }),
        .slot => {},
    };
    try parallelMoveFloat(allocator, code, reg_moves.items, float_scratch);
    for (moves) |m| switch (floatLocationAt(alloc, m.value, pos)) {
        .reg => {},
        .slot => |slot| {
            const off: i12 = @intCast(float_spill_base + slot * 8);
            try code.append(allocator, if (m.d64) encode.fld(m.dst, .x2, off) else encode.flw(m.dst, .x2, off));
        },
    };
}

/// The number of call arguments that use the float convention. An anonymous variadic float and an
/// f128 use the integer convention, so they do not count.
fn callFloatArgCount(func: *const Function, args: []const Value, is_variadic: bool, num_fixed: u32) usize {
    var count: usize = 0;
    for (args, 0..) |arg, i| {
        const ty = func.valueType(arg);
        if (!isFloat(func, ty) or isQuad(func, ty)) continue;
        if (is_variadic and i >= num_fixed) continue;
        count += 1;
    }
    return count;
}

fn hasFloatStackArg(args: []const StackArg) bool {
    for (args) |arg| if (arg == .float) return true;
    return false;
}

/// The float spill base after the call drops sp by `stack_area`. `used` is true when a float
/// reload happens after the drop, and then every shifted slot offset must fit in 12 bits.
fn shiftedFloatSpillBase(base: u32, frame_size: i12, stack_area: i12, used: bool) Error!u32 {
    if (used and @as(i32, frame_size) + stack_area > std.math.maxInt(i12)) return error.Unsupported;
    return base + @as(u32, @intCast(stack_area));
}

/// Store the outgoing stack arguments one register width apart above the dropped sp. A float source in a slot
/// reloads into `scratch` from `float_spill_base`, which already includes the sp drop.
fn storeStackArgs(xlen: u7, allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, float_spill_base: u32, pos: usize, scratch: FReg, args: []const StackArg) std.mem.Allocator.Error!void {
    for (args, 0..) |arg, j| {
        const off: i12 = @intCast(j * (xlen / 8));
        switch (arg) {
            .int => |src| try code.append(allocator, sdx(xlen, src, .x2, off)),
            .float => |f| {
                const src = try reloadFloat(allocator, code, alloc, float_spill_base, f.value, pos, f.d64, scratch);
                try code.append(allocator, if (f.d64) encode.fsd(src, .x2, off) else encode.fsw(src, .x2, off));
            },
        }
    }
}

/// Emit integer register moves as a parallel copy, breaking cycles with `scratch`. This is needed so
/// swapping two argument registers, for example, is correct.
fn parallelMoveInt(allocator: std.mem.Allocator, code: *std.ArrayList(u32), moves_in: []const RegMove, scratch: Reg) std.mem.Allocator.Error!void {
    try parallelMove(Reg, allocator, code, moves_in, scratch, emitIntMove);
}

/// Emit float register moves as a parallel copy, breaking cycles with `scratch` (a reserved float
/// register, `float_scratch`). Needed so a block edge that permutes its float loop-carried values
/// (for example a swap) is correct.
fn parallelMoveFloat(allocator: std.mem.Allocator, code: *std.ArrayList(u32), moves_in: []const Move(FReg), scratch: FReg) std.mem.Allocator.Error!void {
    try parallelMove(FReg, allocator, code, moves_in, scratch, emitFloatMove);
}

/// Emit vector register moves as a parallel copy, breaking cycles with `scratch` (a reserved vector
/// register, `vector_scratch`). Needed so a block edge that permutes its vector loop-carried values
/// is correct.
fn parallelMoveVector(allocator: std.mem.Allocator, code: *std.ArrayList(u32), moves_in: []const Move(VReg), scratch: VReg) std.mem.Allocator.Error!void {
    try parallelMove(VReg, allocator, code, moves_in, scratch, emitVectorMove);
}

/// Integer argument register `i`: a0 = x10, a1 = x11, ...
fn argReg(i: usize) Reg {
    return @fromBackingInt(@intCast(@as(u5, @intCast(10 + i))));
}

/// Floating argument/return register `i`: fa0 = f10, fa1 = f11, ... (fa0/fa1 also serve
/// as the FP struct-return registers, the same registers lp64d passes float arguments in).
fn floatArgReg(i: usize) FReg {
    return @fromBackingInt(@intCast(@as(u5, @intCast(10 + i))));
}

/// Store a struct-by-value `.registers` return's register set into the
/// dest slot at sp-relative displacement `doff`. Each `pieces[0..count]` entry is one return
/// eightbyte. An integer piece stores the next a-register (a0, a1) with a full 8-byte `sd`. A
/// float piece stores the next fa-register (fa0, fa1) at its own width (`fsd` for 8 bytes, `fsw`
/// for 4). The two banks count independently, matching the ret-placement order. A pure-integer
/// return keeps the same byte-for-byte behavior (`sd a{gp}, off(sp)`).
fn emitStructRetStoreRV(allocator: std.mem.Allocator, code: *std.ArrayList(u32), pieces: [4]ir.function.RetPiece, count: u8, doff: i12) std.mem.Allocator.Error!void {
    var gp_i: usize = 0;
    var fp_i: usize = 0;
    for (0..count) |i| {
        const p = pieces[i];
        const off: i12 = @intCast(@as(i32, doff) + @as(i32, p.offset));
        if (p.fp) {
            try code.append(allocator, if (p.bytes == 8) encode.fsd(floatArgReg(fp_i), .x2, off) else encode.fsw(floatArgReg(fp_i), .x2, off));
            fp_i += 1;
        } else {
            try code.append(allocator, encode.sd(argReg(gp_i), .x2, off));
            gp_i += 1;
        }
    }
}

/// Split critical edges: for each `if` edge that carries arguments, insert a
/// landing block that jumps to the original target with those arguments, and
/// point the `if` edge at the (now arg-free) landing block. This reuses the
/// jump-edge block-argument lowering instead of needing per-edge moves.
pub fn splitCriticalEdges(allocator: std.mem.Allocator, func: *Function) std.mem.Allocator.Error!void {
    const original = func.blockCount();
    for (0..original) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        const insts = try allocator.dupe(ir.function.Inst, func.blockInsts(block));
        defer allocator.free(insts);

        for (insts) |inst| {
            switch (func.opcode(inst)) {
                .@"if" => {
                    try splitEdge(allocator, func, inst, .then);
                    try splitEdge(allocator, func, inst, .@"else");
                },
                else => {},
            }
        }
    }
}

const Side = enum { then, @"else" };

fn splitEdge(allocator: std.mem.Allocator, func: *Function, inst: ir.function.Inst, side: Side) std.mem.Allocator.Error!void {
    const edge = switch (side) {
        .then => func.opcode(inst).@"if".then,
        .@"else" => func.opcode(inst).@"if".@"else",
    };
    const edge_args = func.blockArgs(edge);
    if (edge_args.len == 0) return;

    const args = try allocator.dupe(Value, edge_args);
    defer allocator.free(args);

    const landing = try func.appendBlock();
    try func.setJump(landing, edge.target, args);

    const empty = try func.internValueList(&.{});
    const op = func.opcodeMut(inst);
    switch (side) {
        .then => op.@"if".then = .{ .target = landing, .args = empty },
        .@"else" => op.@"if".@"else" = .{ .target = landing, .args = empty },
    }
}

/// Whether a type is an unsigned integer (so comparisons use `sltu`).
fn isUnsignedInt(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .int => |i| i.signedness == .unsigned,
        else => false,
    };
}

/// Whether a type loads/stores in 32 bits or fewer (vs a 64-bit doubleword).
fn isWord(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .int => |i| i.bits <= 32,
        .bool => true,
        else => false,
    };
}

fn isSignedInt(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .int => |i| i.signedness == .signed,
        else => false,
    };
}

/// Whether `ty` is the half-precision float `f16`. riscv64 has no hardware f16 (no Zfh), so an f16
/// SSA value lives in a float register as its f32 widening (a value exactly representable in half),
/// mirroring the aarch64 emulation model. `is64Float(f16)` is false, so every in-register op picks
/// the single-precision (f32) form naturally. The emulation work is only at the boundaries (load,
/// store, arithmetic rounding, and cross-type convert), which round via the software routines below.
fn isHalf(func: *const Function, ty: ir.types.Type) bool {
    return switch (func.types.type_kind(ty)) {
        .float => |f| f == .f16,
        else => false,
    };
}

/// Software extend f16 to f32 (exact, no rounding). Reads the 16-bit half pattern in `in` (zero-
/// extended, for example straight from an `lhu`) and writes the f32 bit pattern of the same value
/// into `out`. This is branchless via the Fabian Giesen magic-multiply half-to-float algorithm: it
/// shifts the exponent and mantissa into an f32 whose exponent is biased low, multiplies by a pure
/// power of two (2^112, exact regardless of rounding mode) to rebias, then patches the inf/NaN
/// exponent and ORs in the sign. Every finite and subnormal half comes out exact, because the
/// multiply renormalizes subnormals for free. `in` is left untouched. `out`, `f16_scratch_a`,
/// `f16_scratch_b`, and the two float scratch registers `f0`/`f1` are clobbered. `out` must differ
/// from `in`.
fn emitHalfToFloat(allocator: std.mem.Allocator, code: *std.ArrayList(u32), out: Reg, in: Reg, f0: FReg, f1: FReg) std.mem.Allocator.Error!void {
    const s0 = f16_scratch_a;
    const s1 = f16_scratch_b;
    // out = (h & 0x7fff) << 13: place the 15 exponent+mantissa bits at f32 bit 13. slli 49 drops
    // the sign bit (bit 15) off the top of the 64-bit register, srli 36 brings the rest back down.
    try code.append(allocator, encode.slli(out, in, 49));
    try code.append(allocator, encode.srli(out, out, 36));
    try code.append(allocator, encode.fmv_w_x(f0, out)); // f0 = o.f (exponent biased low)
    // Multiply by the magic 2^112 (0x77800000) to rebias the exponent into f32 range. A pure power
    // of two, so the product is exact and independent of the rounding mode. It also renormalizes a
    // subnormal half into a normal f32.
    try loadImm32(allocator, code, s0, 0x77800000);
    try code.append(allocator, encode.fmv_w_x(f1, s0));
    try code.append(allocator, encode.fmul_s(f0, f0, f1));
    // inf/NaN fix: a half with exponent 31 lands at exactly (or above) 2^16 = 0x47800000 after the
    // multiply, so set the f32 all-ones exponent (0x7f800000) whenever o.f >= that boundary. The
    // shifted value is never itself a NaN/inf f32 (its exponent maxes at 31), so `fle.s` is exact.
    try loadImm32(allocator, code, s0, 0x47800000);
    try code.append(allocator, encode.fmv_w_x(f1, s0));
    try code.append(allocator, encode.fle_s(s0, f1, f0)); // s0 = (0x47800000 <= o.f) ? 1 : 0
    try code.append(allocator, encode.fmv_x_w(out, f0)); // o.u = bits(o.f)
    try code.append(allocator, encode.sub(s0, .x0, s0)); // s0 = 0 or ~0 (mask)
    try loadImm32(allocator, code, s1, 0x7F800000); // f32 all-ones exponent
    try code.append(allocator, encode.and_(s0, s0, s1));
    try code.append(allocator, encode.or_(out, out, s0));
    // sign: bit 15 of the half maps to bit 31 of the f32.
    try code.append(allocator, encode.srli(s1, in, 15));
    try code.append(allocator, encode.slli(s1, s1, 31));
    try code.append(allocator, encode.or_(out, out, s1));
}

/// Software truncate f32 to f16 with round-to-nearest-even. Reads the f32 bit pattern in `in` and
/// writes the 16-bit half pattern into the low 16 bits of `out`. Note: the upper bits of `out` are
/// not guaranteed clear (a negative input, sign-extended by the caller's `fmv.x.w`, leaves bits
/// 16..47 set after the final sign OR). The only consumers are `sh` (takes the low 16) and
/// `emitHalfToFloat` (re-masks bit 15 down), so this is fine. But a consumer that reads the whole
/// register (for example `sw` or a full-width compare) must mask to 16 bits first. This is
/// branchless: it computes the normal, subnormal, and inf/NaN candidate results and blends them
/// with masks derived from the input's exponent range, mirroring Fabian Giesen's
/// `float_to_half_fast3_rtne` but with the three branches turned into masked selects, so no basic
/// block is split mid-emit. It handles round-to-nearest-even ties in both directions (the mant-odd
/// bias), overflow to inf, gradual underflow into f16 subnormals or signed zero, and NaN (mapped to
/// a quiet NaN with nonzero mantissa). `in` is left untouched. `out` and the four `f16_scratch_*`
/// registers plus float scratch `f0`/`f1` are clobbered. `in` and `out` must differ from each of the
/// four scratch GPRs.
fn emitFloatToHalf(allocator: std.mem.Allocator, code: *std.ArrayList(u32), out: Reg, in: Reg, f0: FReg, f1: FReg) std.mem.Allocator.Error!void {
    const abs = f16_scratch_a; // |f| bits (kept live for the whole routine)
    const s1 = f16_scratch_b;
    const s2 = f16_scratch_c;
    const s3 = f16_scratch_d;
    // abs = in & 0x7fffffff (strip the sign. slli 33 / srli 33 keeps the low 31 bits).
    try code.append(allocator, encode.slli(abs, in, 33));
    try code.append(allocator, encode.srli(abs, abs, 33));

    // --- NORMAL candidate into `out` ---
    // mant_odd = (abs >> 13) & 1: the low bit of the retained 10-bit mantissa, for the RNE bias.
    try code.append(allocator, encode.srli(s1, abs, 13));
    try code.append(allocator, encode.andi(s1, s1, 1));
    // out = abs + ((15 - 127) << 23) + 0xfff  (exponent rebias + rounding bias part 1), then + mant_odd.
    try loadImm32(allocator, code, s2, 0xC8000FFF);
    try code.append(allocator, encode.add(out, abs, s2));
    try code.append(allocator, encode.add(out, out, s1));
    // o_normal = (low 32 bits of the sum) >> 13. slli 32 clears the sign-extension carried in from
    // the negative addend above, srli 45 (= 32 + 13) both re-aligns and applies the >> 13.
    try code.append(allocator, encode.slli(out, out, 32));
    try code.append(allocator, encode.srli(out, out, 45));

    // --- SUBNORMAL candidate, selected when abs < (113 << 23) ---
    // o_sub = bits(abs_as_f32 + 0.5) - 0x3f000000. Adding the magic 0.5 aligns the 10 mantissa bits
    // at the bottom of the float under RNE. The integer subtract of the bias yields the half.
    try code.append(allocator, encode.fmv_w_x(f0, abs));
    try loadImm32(allocator, code, s1, 0x3F000000); // 0.5f
    try code.append(allocator, encode.fmv_w_x(f1, s1));
    try code.append(allocator, encode.fadd_s(f0, f0, f1));
    try code.append(allocator, encode.fmv_x_w(s2, f0));
    try code.append(allocator, encode.sub(s2, s2, s1)); // s2 = o_sub
    try loadImm32(allocator, code, s1, 0x38800000); // 113 << 23
    try code.append(allocator, encode.sltu(s1, abs, s1)); // s1 = (abs < 0x38800000) ? 1 : 0
    // out = flag_sub ? o_sub : o_normal, via xor-select (mask = -flag).
    try code.append(allocator, encode.sub(s1, .x0, s1));
    try code.append(allocator, encode.xor_(s3, out, s2));
    try code.append(allocator, encode.and_(s3, s3, s1));
    try code.append(allocator, encode.xor_(out, out, s3));

    // --- INF/NaN candidate, selected when abs >= (143 << 23) = f16max ---
    // o_inf = 0x7c00 | (abs > 0x7f800000 ? 0x200 : 0): Inf stays Inf, any NaN becomes a quiet NaN.
    try loadImm32(allocator, code, s1, 0x7F800000);
    try code.append(allocator, encode.sltu(s1, s1, abs)); // s1 = (0x7f800000 < abs) ? 1 : 0  (NaN)
    try code.append(allocator, encode.slli(s2, s1, 9)); // 0x200 or 0
    try code.append(allocator, encode.addi(s1, .x0, 0x1F));
    try code.append(allocator, encode.slli(s1, s1, 10)); // 0x7c00
    try code.append(allocator, encode.or_(s2, s2, s1)); // s2 = o_inf
    try loadImm32(allocator, code, s1, 0x47800000); // f16max = 143 << 23
    try code.append(allocator, encode.sltu(s1, abs, s1)); // s1 = (abs < f16max) ? 1 : 0
    try code.append(allocator, encode.xori(s1, s1, 1)); // flag_inf = !(abs < f16max)
    try code.append(allocator, encode.sub(s1, .x0, s1)); // mask
    try code.append(allocator, encode.xor_(s3, out, s2));
    try code.append(allocator, encode.and_(s3, s3, s1));
    try code.append(allocator, encode.xor_(out, out, s3));

    // Mask to 16 bits, then OR in the sign (bit 31 of the input maps to bit 15 of the half).
    try code.append(allocator, encode.slli(out, out, 48));
    try code.append(allocator, encode.srli(out, out, 48));
    try code.append(allocator, encode.srli(s1, in, 31));
    try code.append(allocator, encode.slli(s1, s1, 15));
    try code.append(allocator, encode.or_(out, out, s1));
}

/// Round the f32-widening f16 value held in float register `fr` to nearest-even half and re-widen
/// it back into `fr`, preserving the held-as-f32 invariant. This is the per-op rounding an f16
/// arithmetic result (or an f32/f64 -> f16 convert) needs: truncate to half then extend back, both
/// in software. Uses the always-reserved `scratch_reg` (x6) and `spill_scratch1` (x8) to shuttle
/// the bit pattern between the float register and the convert routines, whose own scratch is the
/// four `f16_scratch_*` GPRs and the two float spill scratches `fspill0`/`fspill1`.
fn emitRoundToHalf(allocator: std.mem.Allocator, code: *std.ArrayList(u32), fr: FReg, fspill0: FReg, fspill1: FReg) std.mem.Allocator.Error!void {
    try code.append(allocator, encode.fmv_x_w(scratch_reg, fr)); // f32 bits into x6
    try emitFloatToHalf(allocator, code, spill_scratch1, scratch_reg, fspill0, fspill1); // half into x8
    try emitHalfToFloat(allocator, code, scratch_reg, spill_scratch1, fspill0, fspill1); // f32 into x6
    try code.append(allocator, encode.fmv_w_x(fr, scratch_reg)); // back into the float register
}

/// Bit width of an integer-like type for choosing a load/store width.
fn intBits(func: *const Function, ty: ir.types.Type, xlen: u7) u16 {
    return switch (func.types.type_kind(ty)) {
        .int => |i| i.bits,
        .bool => 1,
        else => xlen, // ptr and the like
    };
}

/// The load instruction for an integer-like value of `ty`: byte/halfword loads
/// sign- or zero-extend by signedness. Word and doubleword as usual.
fn intLoadInsn(func: *const Function, ty: ir.types.Type, xlen: u7, rd: Reg, base: Reg, off: i12) u32 {
    const signed = isSignedInt(func, ty);
    const bits = intBits(func, ty, xlen);
    if (bits <= 8) return if (signed) encode.lb(rd, base, off) else encode.lbu(rd, base, off);
    if (bits <= 16) return if (signed) encode.lh(rd, base, off) else encode.lhu(rd, base, off);
    if (bits <= 32) return if (signed or xlen == 32) encode.lw(rd, base, off) else encode.lwu(rd, base, off);
    return encode.ld(rd, base, off);
}

fn isSignedWordLoad(func: *const Function, value: Value) bool {
    const ty = func.valueType(value);
    if (intBits(func, ty, 64) != 32 or !isSignedInt(func, ty)) return false;
    const def = func.definingInst(value) orelse return false;
    return func.opcode(def) == .load;
}

/// The LP64D count of this variadic function's fixed parameters that consumed an integer argument
/// register (a0..a7). A fixed float/double parameter takes an fa-register instead and is not counted.
/// `va_start` uses this to find the first variadic slot (`va_save_base + 8*count`). The count is
/// uncapped, so the caller can reject a case with more than 8. Those extra fixed params spill to the
/// stack, so the first variadic slot is no longer at the a-reg block, an edge this backend does not
/// model.
fn fixedIntParamCount(func: *const Function) u32 {
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const n_fixed = @min(func.num_fixed_params, @as(u32, @intCast(eparams.len)));
    var gp: u32 = 0;
    var fp: u32 = 0;
    for (eparams[0..n_fixed]) |p| {
        if (!isFloat(func, func.valueType(p))) {
            gp += 1;
        } else {
            // A float after the 8th takes an integer slot.
            if (fp >= 8) gp += 1;
            fp += 1;
        }
    }
    return gp;
}

/// The store instruction for an integer-like value of `ty` (width only).
fn intStoreInsn(func: *const Function, ty: ir.types.Type, xlen: u7, vr: Reg, base: Reg, off: i12) u32 {
    const bits = intBits(func, ty, xlen);
    if (bits <= 8) return encode.sb(vr, base, off);
    if (bits <= 16) return encode.sh(vr, base, off);
    if (bits <= 32) return encode.sw(vr, base, off);
    return encode.sd(vr, base, off);
}

/// True when `target` carries an `endian(big)` attribute. RISC-V is little-endian,
/// so a big-endian access needs a byte-swap to reach native order.
fn endianBig(func: *const Function, target: ir.function.AttrTarget) bool {
    var it = func.attributesOf(target);
    while (it.next()) |attr| switch (attr) {
        .endian => |e| return e == .big,
        else => {},
    };
    return false;
}

fn arithWord(op: BinOp, rd: Reg, rs1: Reg, rs2: Reg) u32 {
    return switch (op) {
        .add => encode.add(rd, rs1, rs2),
        .sub => encode.sub(rd, rs1, rs2),
        .mul => encode.mul(rd, rs1, rs2),
        .mulh => encode.mulh(rd, rs1, rs2), // signed high multiply, unsigned takes mulhu in the caller
        .div => encode.div(rd, rs1, rs2),
        .rem => encode.rem(rd, rs1, rs2),
        .bit_and => encode.and_(rd, rs1, rs2),
        .bit_or => encode.or_(rd, rs1, rs2),
        .bit_xor => encode.xor_(rd, rs1, rs2),
        .shl => encode.sll(rd, rs1, rs2),
        .shr => encode.sra(rd, rs1, rs2), // arithmetic (signed) by default
    };
}

fn isTempReg(reg: Reg) bool {
    for (temp_regs) |t| {
        if (t == reg) return true;
    }
    return false;
}

/// Whether the integer `icmp` at `insts[idx]` fuses into an immediately-following
/// `@"if"` whose condition it is and whose only use it is. When it fuses, the icmp's
/// slt/sltu materialization is skipped and the if emits a native compare-and-branch on
/// the icmp's two operands (see the `.icmp` and `.@"if"` cases). This is the one
/// eligibility predicate shared by the icmp-skip and the fused if, so they never
/// disagree (no dangling or doubled compare). It is gated to integer operands (the
/// slt/sltu path). Float compares keep the materialize-then-test path. Being
/// immediately-preceding and single-use makes skipping the boolean register-safe: nothing
/// runs between the icmp and the if, so the operand registers still hold their values at
/// the if, and no other reader needs the boolean.
///
/// This predicate itself carries no model gate. Both call sites in `emitFromAllocation` (the
/// icmp-skip and the fused `.@"if"`) additionally require the local `fuse_cmp_branch` (threaded
/// from `caps.fuse_cmp_branch`) before honoring it, so a model without the fusion falls back to
/// the materialize-then-test path unchanged.
fn fusesIntoNextIf(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const cmp = switch (func.opcode(insts[idx])) {
        .icmp => |c| c,
        else => return false,
    };
    // Integer operands only. Float compares route through the flt/feq path, which
    // produces the boolean in an integer register a fused GPR branch cannot consume.
    if (isFloat(func, func.valueType(cmp.lhs))) return false;
    if (isVector(func, func.valueType(cmp.lhs))) return false;
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the if
    const cf = switch (func.opcode(insts[idx + 1])) {
        .@"if" => |c| c,
        else => return false,
    };
    // Fused edges must be arg-free, the same restriction the plain if path enforces.
    if (func.blockArgs(cf.then).len != 0 or func.blockArgs(cf.@"else").len != 0) return false;
    const result = func.instResult(insts[idx]) orelse return false;
    if (cf.cond != result) return false; // the if must test exactly this icmp's result
    // Single-use: the boolean is read only by this if's condition. Since the icmp
    // immediately precedes the if and equals cf.cond, a total use-count of exactly 1
    // means the if's cond is the sole use, so skipping the boolean harms nothing.
    return countUses(func, result) == 1;
}

/// Whether the float `mul` at `insts[idx]` (scalar or RVV vector) fuses into an immediately
/// following float `add`/`sub` that consumes its result as a fused multiply-add/subtract (one
/// rounding instead of two, legal because Vulcan permits fp-contraction). When it fuses, the
/// mul's materialization is skipped and the add/sub emits the matching fused instruction on the
/// mul's own operands (see the `.arith` case below): `fmadd`/`fmsub`/`fnmsub` for a scalar,
/// `vfmacc`/`vfmsac`/`vfnmsac` for an RVV vector. This is the one eligibility predicate shared
/// by the mul-skip and the fused add/sub emission, so they never disagree (no dangling or
/// doubled multiply). It mirrors `fusesIntoNextIf`. It is gated to float operands, scalar or
/// vector. An integer `add(mul,c)` has no rounding to fuse away and is never an fma. Unlike
/// aarch64's NEON FMLA/FMLS (which can only ever add or subtract the product, never negate the
/// whole result, so `sub(mul,c) = a*b-c` has no matching instruction there), RVV's OPFVV fused
/// family covers all three shapes, `vfmacc`/`vfmsac`/`vfnmsac`, so no shape needs rejecting here
/// for a vector mul. et-soc VPU (`vpu`, the same flag `selectFunction` threads through the whole
/// lowering pass) fuses only the float add shape. The CORE-ET ISA has just `fmadd.ps` (a*b+c),
/// with no packed subtract-fma (`fmsub.ps`/`fnmsub.ps`) and no packed-integer fma sibling of the
/// `pi` ops. So a `vpu` integer vector mul is rejected outright here, and a `vpu` float vector
/// mul is accepted but only into an `add` (the `addsub.op != .add` guard below drops the sub
/// shapes). The VPU add emission (see `.arith` below) re-checks this same predicate, so the two
/// sites never disagree. Without agreement a skipped-but-unfused product would be reloaded but
/// never materialized. Being immediately-preceding and single-use makes skipping the product
/// register-safe: nothing runs between the mul and the add/sub, so the mul's operand registers
/// still hold their values there (floats never spill in this allocator, see `alloc.float`, and
/// a vector operand not yet spilled is unaffected by anything emitted in between, since nothing
/// is), and no other reader needs the standalone product.
fn fusesIntoNextArith(func: *const Function, insts: []const ir.function.Inst, idx: usize, vpu: bool) bool {
    const mul = switch (func.opcode(insts[idx])) {
        .arith => |a| a,
        else => return false,
    };
    if (mul.op != .mul) return false;
    const lhs_ty = func.valueType(mul.lhs);
    // A vector mul is assumed float (this backend's RVV arithmetic path, the `isVector` case
    // in `.arith` below, only ever lowers float lanes, so there is no integer RVV path to guard
    // against). A scalar mul must be float too: !isFloat means an integer mul, with no rounding to
    // fuse away. A vector mul under `vpu` fuses only when float, since there is no packed-integer fma.
    // So a `vpu` integer vector mul is rejected (see the doc comment above), and a float one falls
    // through to the add-shape check below.
    const vector = isVector(func, lhs_ty);
    if (vector) {
        if (vpu and isIntVector(func, lhs_ty)) return false;
    } else if (!isFloat(func, lhs_ty)) {
        return false;
    } else if (isHalf(func, lhs_ty)) {
        // f16 is emulated as f32 with per-op rounding to half. A fused fmadd would round the
        // product-sum only once at f32 precision, skipping the multiply's intermediate half
        // rounding, which is not valid f16 semantics. Fall back to a rounded fmul then a rounded
        // fadd/fsub. Both the mul-skip and the fma-emit sites gate on this predicate, so they agree.
        return false;
    }
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the add/sub
    const addsub = switch (func.opcode(insts[idx + 1])) {
        .arith => |a| a,
        else => return false,
    };
    if (addsub.op != .add and addsub.op != .sub) return false;
    // et-soc VPU has only `fmadd.ps` (a*b+c). There is no `fmsub.ps`/`fnmsub.ps`, so a `vpu`
    // float vector mul fuses only into an `add`. The sub shapes keep their separate fmul.ps plus
    // fsub.ps. The RVV vector path (vpu == false) still fuses both add and sub via its OPFVV
    // family, and the scalar path is unaffected.
    if (vector and vpu and addsub.op != .add) return false;
    const result = func.instResult(insts[idx]) orelse return false;
    if (addsub.lhs != result and addsub.rhs != result) return false; // must consume this mul's result
    // Single-use: the product is read only by this add/sub. Since the mul immediately
    // precedes it and is one of its operands, a total use-count of exactly 1 means this is
    // the sole use, so skipping the materialization harms nothing.
    return countUses(func, result) == 1;
}

/// `fusesIntoNextArith` for an allocated function. A split action at the add or sub runs after the
/// skipped mul, and it can write the register of a mul operand that dies at the mul.
fn fusesArith(func: *const Function, alloc: *const Allocation, insts: []const ir.function.Inst, idx: usize, vpu: bool) bool {
    if (!fusesIntoNextArith(func, insts, idx, vpu)) return false;
    const at = alloc.def_pos[@backingInt(func.instResult(insts[idx]).?)] + 1;
    for (alloc.actions.items) |act| {
        if (act.at == at) return false;
    }
    return true;
}

/// Whether the scalar-float fused multiply-add at mul index `idx` may actually be emitted as a
/// single R4-type `fmadd`/`fmsub`/`fnmsub`. This requires the shared `fusesIntoNextArith`
/// eligibility, and that all four float values it involves (the mul's two operands, the
/// accumulator, and the add/sub result) are register-resident. The R4 form reads three source
/// registers at once, one more than the two float spill scratch registers can reload, so under
/// float register pressure the pass must fall back to a separate mul plus add (each within the
/// two-scratch budget). Both the mul-skip and the fused-emission sites gate on this same
/// predicate, so they never disagree. With no float spill (the common case) every operand is
/// resident, so this is always true, and the fused instruction is emitted exactly as before this
/// spill support existed, byte-identical.
/// This is only meaningful for a scalar-float mul. The RVV vector fused path has three vector
/// scratch registers and keeps its own spill handling, so it does not consult this.
fn fusesScalarFloatArith(func: *const Function, alloc: *const Allocation, insts: []const ir.function.Inst, idx: usize, vpu: bool) bool {
    if (!fusesArith(func, alloc, insts, idx, vpu)) return false;
    const mul = func.opcode(insts[idx]).arith;
    if (isVector(func, func.valueType(mul.lhs))) return false; // scalar-float only
    const mul_result = func.instResult(insts[idx]).?;
    const addsub = func.opcode(insts[idx + 1]).arith;
    const acc = if (addsub.lhs == mul_result) addsub.rhs else addsub.lhs; // the accumulator, c
    const res = func.instResult(insts[idx + 1]).?;
    return alloc.float.get(mul.lhs) != null and alloc.float.get(mul.rhs) != null and
        alloc.float.get(acc) != null and alloc.float.get(res) != null;
}

/// A destructive integer MAC can replace an adjacent, single-use product and
/// sum when the allocated sum reuses its accumulator register.
fn integerMac(func: *const Function, alloc: *const Allocation, mul_inst: ir.function.Inst, next: ir.function.Inst, mul_pos: usize, word_only: bool) ?u32 {
    if (alloc.actions.items.len != 0) return null;
    const product = func.instResult(mul_inst).?;
    const ty = func.types.type_kind(func.valueType(product));
    if (ty != .int or ty.int.bits > 64) return null;
    const sum = switch (func.opcode(next)) {
        .arith => |a| if (a.op == .add) a else return null,
        else => return null,
    };
    const accumulator = if (sum.lhs == product) sum.rhs else if (sum.rhs == product) sum.lhs else return null;
    if (countUses(func, product) != 1) return null;
    const acc = intLocationAt(alloc, accumulator, mul_pos + 1);
    const dst = intLocationAt(alloc, func.instResult(next).?, mul_pos + 1);
    if (acc != .reg or dst != .reg or acc.reg != dst.reg) return null;
    const mul = func.opcode(mul_inst).arith;
    const lhs = intLocationAt(alloc, mul.lhs, mul_pos);
    const rhs = intLocationAt(alloc, mul.rhs, mul_pos);
    if (lhs != .reg or rhs != .reg) return null;
    return if (word_only and ty.int.bits == 32)
        encode.th_mulaw(dst.reg, lhs.reg, rhs.reg)
    else
        encode.th_mula(dst.reg, lhs.reg, rhs.reg);
}

fn isWordInteger(func: *const Function, value: Value) bool {
    const ty = func.types.type_kind(func.valueType(value));
    return ty == .int and ty.int.bits <= 32;
}

fn observesOnlyLowBits(op: ir.function.BinOp) bool {
    return switch (op) {
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => true,
        else => false,
    };
}

/// Prove that every consumer of a narrow integer ignores the upper register
/// bits. The function-wide check also covers loop-carried values.
fn wordOnlyIntegerUses(allocator: std.mem.Allocator, func: *const Function) std.mem.Allocator.Error!bool {
    var operands: std.ArrayList(Value) = .empty;
    defer operands.deinit(allocator);
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            switch (func.opcode(inst)) {
                .arith => |a| if (observesOnlyLowBits(a.op) and isWordInteger(func, func.instResult(inst).?)) continue,
                .arith_imm => |a| if (observesOnlyLowBits(a.op) and isWordInteger(func, func.instResult(inst).?)) continue,
                .convert => {
                    // Widening into an integer or pointer explicitly extends
                    // the source width. Narrow casts remain covered here.
                    const dst = func.types.type_kind(func.valueType(func.instResult(inst).?));
                    if (dst == .int or dst == .ptr) continue;
                },
                .store => |s| {
                    if (!isWordInteger(func, s.ptr) and (s.mask == null or !isWordInteger(func, s.mask.?))) continue;
                },
                .@"if" => |branch| {
                    // Edge arguments retain their types at the destination.
                    if (!isWordInteger(func, branch.cond)) continue;
                },
                else => {},
            }
            try mm.schedule.collectOperands(allocator, func, inst, &operands);
            for (operands.items) |value| if (isWordInteger(func, value)) return false;
        }
        if (func.terminator(block)) |term| switch (term) {
            .ret => |ret| {
                for (ret.slice()) |value| {
                    if (!isWordInteger(func, value)) continue;
                    // The C906 single-value return explicitly emits sext.w.
                    if (ret.count != 1 or intBits(func, func.valueType(value), 64) != 32) return false;
                }
            },
            .jump => {},
        };
    }
    return true;
}

/// Whether the `arith_imm{.shl, b, k}` at index `idx` fuses with the next `arith{.add}` into one
/// Zba `sh{k}add rd, b, x` or XTheadBa `th.addsl rd, x, b, k`.
/// Both compute x + (b << k), and the skip and emission paths share this check.
///
/// Conditions: `sh{k}add` exists only for k in {1, 2, 3}, so the shift amount must be one of those.
/// The result is 64-bit (`sh{k}add` produces a full 64-bit sum, since a 32-bit add would need
/// `sh{k}add.uw`, deferred). Only `.add` folds (there is no sh-sub form), and it is commutative, so
/// the shl result may be either add operand. Integer and GPR operands only (a float or vector shl
/// routes elsewhere). The shl result is single-use (its only reader is this add, so skipping the
/// standalone shifted value is safe). The shl must immediately precede the add, so nothing runs
/// between them and `b` still holds its value at the add (loaded fresh there), exactly as
/// `fusesIntoNextArith` relies on for the fused product's operands.
fn fusesIntoNextShiftAdd(func: *const Function, insts: []const ir.function.Inst, idx: usize, enabled: bool, xlen: u7) bool {
    if (!enabled) return false;
    const shl = switch (func.opcode(insts[idx])) {
        .arith_imm => |a| a,
        else => return false,
    };
    if (shl.op != .shl) return false;
    // sh{k}add supports only k in {1, 2, 3}. Any other shift amount stays on the plain path.
    if (shl.imm < 1 or shl.imm > 3) return false;
    // Integer and GPR operands only: sh-add is a GPR ALU form. A float or vector shl is served elsewhere.
    if (isVector(func, func.valueType(shl.lhs)) or isFloat(func, func.valueType(shl.lhs))) return false;
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the add
    const add = switch (func.opcode(insts[idx + 1])) {
        .arith => |a| a,
        else => return false,
    };
    if (add.op != .add) return false; // only `.add` folds (no sh-sub form)
    const result = func.instResult(insts[idx]) orelse return false;
    if (add.lhs != result and add.rhs != result) return false; // must consume the shl's result
    if (intBits(func, func.valueType(result), xlen) != xlen) return false;
    // 64-bit result only: sh{k}add is a full 64-bit add. A 32-bit result would need sh{k}add.uw.
    if (intBits(func, func.valueType(func.instResult(insts[idx + 1]) orelse return false), xlen) != xlen) return false;
    // Single-use: the shifted value is read only by this add. Since the shl immediately precedes it
    // and is one of its operands, a total use-count of exactly 1 means this is the sole use, so
    // skipping the materialization harms nothing.
    return countUses(func, result) == 1;
}

/// Total operand uses of `v` across the whole function (instruction operands, if/jump
/// edge args, and terminators). Backs the fusion eligibility's single-use check.
fn countUses(func: *const Function, v: Value) usize {
    var count: usize = 0;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| count += usesInInst(func, inst, v);
        count += usesInTerm(func, block, v);
    }
    return count;
}

fn usesInInst(func: *const Function, inst: ir.function.Inst, v: Value) usize {
    var c: usize = 0;
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            if (a.ptr == v) c += 1;
            if (a.value == v) c += 1;
            if (a.compare) |cv| {
                if (cv == v) c += 1;
            }
        },
        // A barrier reads no Value operand.
        .iconst, .fconst, .fconst128, .alloca, .global_addr, .barrier => {},
        .arith => |a| {
            if (a.lhs == v) c += 1;
            if (a.rhs == v) c += 1;
        },
        .arith_imm => |a| {
            if (a.lhs == v) c += 1;
        },
        .icmp => |cc| {
            if (cc.lhs == v) c += 1;
            if (cc.rhs == v) c += 1;
        },
        .select => |s| {
            if (s.cond == v) c += 1;
            if (s.then == v) c += 1;
            if (s.@"else" == v) c += 1;
        },
        .decode_low_float, .encode_low_float => |cv| {
            if (cv.value == v) c += 1;
        },
        .dequantize_nvfp4, .quantize_nvfp4 => |cv| {
            if (cv.value == v) c += 1;
            if (cv.block_scale == v) c += 1;
            if (cv.global_scale == v) c += 1;
        },
        .load => |l| {
            if (l.ptr == v) c += 1;
        },
        .store => |st| {
            if (st.value == v) c += 1;
            if (st.ptr == v) c += 1;
        },
        .prefetch => |pf| {
            if (pf.ptr == v) c += 1;
        },
        .va_start => |vs| {
            if (vs.list == v) c += 1;
        },
        .va_arg => |va| {
            if (va.list == v) c += 1;
        },
        .va_end => |ve| {
            if (ve.list == v) c += 1;
        },
        .dot => |d| {
            if (d.acc == v) c += 1;
            if (d.a == v) c += 1;
            if (d.b == v) c += 1;
        },
        .reduce => |red| {
            if (red.vector == v) c += 1;
        },
        .splat => |sp| {
            if (sp.scalar == v) c += 1;
        },
        .matmul => |mmv| {
            if (mmv.a == v) c += 1;
            if (mmv.b == v) c += 1;
            if (mmv.c == v) c += 1;
        },
        .struct_new => |sn| for (func.valueList(sn.fields)) |f| {
            if (f == v) c += 1;
        },
        .call => |cl| {
            for (func.valueList(cl.args)) |a| {
                if (a == v) c += 1;
            }
            if (cl.ret_dest) |rd| if (rd == v) {
                c += 1; // the register-return dest, read post-call
            };
        },
        .call_indirect => |cl| {
            if (cl.target == v) c += 1;
            for (func.valueList(cl.args)) |a| {
                if (a == v) c += 1;
            }
            if (cl.ret_dest) |rd| if (rd == v) {
                c += 1; // the register-return dest, read post-call
            };
        },
        .extract => |e| {
            if (e.aggregate == v) c += 1;
        },
        .convert => |cv| {
            if (cv.value == v) c += 1;
        },
        .unary => |u| {
            if (u.value == v) c += 1;
        },
        .@"if" => |cf| {
            if (cf.cond == v) c += 1;
            for (func.blockArgs(cf.then)) |a| {
                if (a == v) c += 1;
            }
            for (func.blockArgs(cf.@"else")) |a| {
                if (a == v) c += 1;
            }
        },
    }
    return c;
}

fn usesInTerm(func: *const Function, block: Block, v: Value) usize {
    var c: usize = 0;
    if (func.terminator(block)) |term| switch (term) {
        .ret => |r| for (r.slice()) |xx| {
            if (xx == v) c += 1;
        },
        .jump => |j| for (func.blockArgs(j)) |a| {
            if (a == v) c += 1;
        },
    };
    return c;
}

// ===========================================================================
// riscv64 RegDescription for the shared Wimmer-Franz allocator (wimmer.zig).
//
// riscv64 has four register classes, versus aarch64's two:
//   class 0 "int"        (Reg,  8-byte slot)  index = @intFromEnum(Reg)  x0..x31
//   class 1 "float"      (FReg, 8-byte slot)  index = @intFromEnum(FReg) f0..f31
//   class 2 "vector"     (VReg, 16-byte slot) index = @intFromEnum(VReg) v0..v31  (RVV)
//   class 3 "vpu_vector" (FReg, 32-byte slot) index = @intFromEnum(FReg) f0..f31  (et-soc VPU)
//
// A per-function `vpu` bool (from caps.vpu) picks one of the two vector classes: RVV (class 2) when
// false, et-soc VPU (class 3) when true. So exactly one of class 2 or class 3 has a non-empty pool.
// vpu mode also narrows the scalar-float pool (class 1) to f0..f7, because the VPU has no separate
// vector file and instead partitions the shared FReg file (see the vpu note above `vpu_vector_regs`).
//
// Index-space overlap: class 1 and class 3 both index the FReg enum, so their register indices
// collide numerically (for example index 16 is f16 for either). They stay disjoint by pool, never by
// index. Class 1 draws from f0..f7 (vpu) or f0..f9/f18..f29 (non-vpu), class 3 draws from f16..f27, and
// the two are never both active in one function. The (class, index) pair is what disambiguates them, and
// the eventual translation maps a (class, index) back to the right FReg/VReg. This is only
// the description. No allocation runs here.
//
// This mirrors `aarch64RegDescription`'s shape and builds its content from the same pools/ABI/call
// logic the retired native linear scan used, now the sole allocation description for riscv64.

/// Backend context threaded through `classOf`/`useKind`. Unlike aarch64 (whose class decision needs
/// no state), riscv64's class for a vector value depends on the per-function `vpu` mode, so the ctx
/// carries it. Two file-scope singletons give a stable, non-owned `ctx` pointer per mode with no
/// per-call allocation (the shared `RegDescription.deinit` does not free `ctx`).
const Riscv64RegCtx = struct { vpu: bool };
const riscv64_reg_ctx_scalar: Riscv64RegCtx = .{ .vpu = false };
const riscv64_reg_ctx_vpu: Riscv64RegCtx = .{ .vpu = true };

/// `RegDescription.classOf` for riscv64: an integer value is class 0, a scalar float is class 1, and
/// a vector is class 2 (RVV) or class 3 (VPU) depending on the ctx's `vpu` mode.
fn riscv64ClassOf(ctx: *const anyopaque, func: *const Function, v: Value) u16 {
    const rc: *const Riscv64RegCtx = @ptrCast(@alignCast(ctx));
    const ty = func.valueType(v);
    // f128 is class 4 (a memory-resident value with an empty register pool). Test it BEFORE `isFloat`,
    // which also matches f128.
    if (isQuad(func, ty)) return 4;
    if (isVector(func, ty)) return if (rc.vpu) 3 else 2;
    if (isFloat(func, ty)) return 1;
    return 0;
}

/// `RegDescription.useKind` for riscv64. Most operands need a register because riscv64 has no memory
/// operands and some sites, such as fused compare-and-branch, cannot reload a spilled operand. Scalar
/// select and same-width reinterpret are the exceptions: their emitters explicitly handle slot operands.
fn riscv64UseKind(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) wimmer.UseKind {
    _ = ctx;
    // An f128 operand (class 4) has no register to occupy: its class pool is empty, so it is always
    // read from its 16-byte slot. Forcing `must_have_register` would make the allocator try to place it
    // in a register the class does not have. It must be `should_have_register` (the shared allocator
    // then leaves it in its slot, which the f128 isel sites read directly).
    if (isQuad(func, func.valueType(operand))) return .should_have_register;
    // These two scalar forms explicitly reload every operand through the reserved class scratches.
    // Letting Wimmer leave an operand in its slot is what makes their spill-safe emission reachable
    // under real low-float expansion pressure instead of only through direct helper tests.
    switch (func.insts.items[@backingInt(inst)].op) {
        .select => return .should_have_register,
        .unary => |u| if (u.op == .reinterpret) return .should_have_register,
        else => {},
    }
    return .must_have_register;
}

/// Allocate a `[]u16` of the class-relative indices (`@intFromEnum`) of `regs`. The caller owns it.
fn regIndexSlice(allocator: std.mem.Allocator, comptime RegT: type, regs: []const RegT) std.mem.Allocator.Error![]u16 {
    const out = try allocator.alloc(u16, regs.len);
    for (regs, 0..) |r, i| out[i] = @backingInt(r);
    return out;
}

/// Allocate a `[]u16` of the class-relative indices of `a` followed by `b`. The caller owns it. This
/// is used to build a per-call clobber set from the allocatable caller-saved temp slice plus the ABI
/// argument registers (both caller-saved, both clobbered by a call).
fn regIndexSliceCat(allocator: std.mem.Allocator, comptime RegT: type, a: []const RegT, b: []const RegT) std.mem.Allocator.Error![]u16 {
    const out = try allocator.alloc(u16, a.len + b.len);
    for (a, 0..) |r, i| out[i] = @backingInt(r);
    for (b, 0..) |r, i| out[a.len + i] = @backingInt(r);
    return out;
}

/// Build the per-function riscv64 `RegDescription` the shared Wimmer-Franz allocator consumes,
/// mirroring `aarch64RegDescription`. The four classes, entry-param pinning, per-call clobbers, and
/// scratch registers come from `allocateRegisters`'s pools/ABI/call logic. `vpu` selects the et-soc
/// VPU register model (class 3 active, narrowed float pool) over the RVV one (class 2 active). This
/// function builds only the description. No allocation runs here. The caller owns the result and
/// must `deinit` it.
///
/// Call-clobber mechanism: every call site clobbers, per class, that class's caller-saved registers,
/// and also every register of the active vector class (v1..v27 for RVV, f16..f27 for VPU), since
/// every vector register is caller-saved. A vector value therefore cannot survive a call in a
/// register, so the shared allocator spills or splits it across the call. This generalizes the old
/// riscv64 path, which bailed `error.Unsupported` on a vector live across a call.
///
/// `uses_f16` shrinks class 0's caller-saved temp slice from `temp_regs` (x5/x7/
/// x28..x31) to `temp_regs_f16` (x5/x7 only), mirroring the old `compileFunction`'s
/// `reserve_f16_scratch` gate (`uses_f16 and !zfh`, computed by the caller). x28..x31 are the
/// dedicated software-f16 convert scratch (`emitHalfToFloat`/`emitFloatToHalf`, see `f16_scratch_a`
/// et al.). Every f16 load/convert/store boundary clobbers them unconditionally at emission time,
/// regardless of what the allocator does, so a function that uses software f16 must keep the shared
/// allocator from ever placing a live value in one of them. This applies both as an allocatable
/// register (so nothing is ever assigned there) and as a per-call clobber (so nothing is ever forced
/// to treat it as caller-saved-but-alive-across-a-call there either). It is harmless either way since
/// nothing is ever assigned there, but keeping the two lists in sync avoids a stray fixed interval
/// for a register nothing can occupy. `false` (every non-f16 caller, and any Zfh-native caller once
/// one exists) is byte-identical to before this parameter existed: class 0 uses the full `temp_regs`.
pub fn riscv64RegDescription(allocator: std.mem.Allocator, func: *const Function, vpu: bool, uses_f16: bool) Error!wimmer.RegDescription {
    return regDescription(allocator, func, vpu, uses_f16, false, false);
}

fn regDescription(allocator: std.mem.Allocator, func: *const Function, vpu: bool, uses_f16: bool, reuse_args: bool, float_args: bool) Error!wimmer.RegDescription {
    // --- Class 0 (int): caller-saved temps x5/x7[/x28..x31 unless f16 shrinks them] + callee-saved
    // x9/x18..x27. ---
    const int_temps: []const Reg = if (uses_f16) &temp_regs_f16 else &temp_regs;
    const args: []const Reg = if (reuse_args) &int_arg_regs else &.{};
    const int_alloc = try allocator.alloc(u16, args.len + int_temps.len + saved_regs.len);
    errdefer allocator.free(int_alloc);
    for (args, 0..) |r, i| int_alloc[i] = @backingInt(r);
    for (int_temps, 0..) |r, i| int_alloc[args.len + i] = @backingInt(r);
    for (saved_regs, 0..) |r, i| int_alloc[args.len + int_temps.len + i] = @backingInt(r);
    const int_cs = try regIndexSlice(allocator, Reg, &saved_regs);
    errdefer allocator.free(int_cs);

    // --- Class 1 (float): vpu narrows to f0..f7 (no callee-saved). Non-vpu is the full temp +
    // callee-saved float pool. ---
    const float_alloc = if (vpu)
        try regIndexSlice(allocator, FReg, &float_temp_regs_vpu)
    else blk: {
        // A leaf function can also use the float argument registers, before any callee-saved one.
        const fargs: []const FReg = if (float_args) &float_arg_regs else &.{};
        const out = try allocator.alloc(u16, float_temp_regs.len + fargs.len + float_saved_regs.len);
        for (float_temp_regs, 0..) |r, i| out[i] = @backingInt(r);
        for (fargs, 0..) |r, i| out[float_temp_regs.len + i] = @backingInt(r);
        for (float_saved_regs, 0..) |r, i| out[float_temp_regs.len + fargs.len + i] = @backingInt(r);
        break :blk out;
    };
    errdefer allocator.free(float_alloc);
    const float_cs = if (vpu)
        try allocator.alloc(u16, 0)
    else
        try regIndexSlice(allocator, FReg, &float_saved_regs);
    errdefer allocator.free(float_cs);

    // --- Class 2 (RVV vector): v1..v27, all caller-saved. Empty under vpu (no RVV). ---
    const vec_alloc = if (vpu)
        try allocator.alloc(u16, 0)
    else
        try regIndexSlice(allocator, VReg, &vector_regs);
    errdefer allocator.free(vec_alloc);
    const vec_cs = try allocator.alloc(u16, 0);
    errdefer allocator.free(vec_cs);

    // --- Class 3 (VPU vector): f16..f27, all caller-saved. Empty in non-vpu. ---
    const vpu_alloc = if (vpu)
        try regIndexSlice(allocator, FReg, &vpu_vector_regs)
    else
        try allocator.alloc(u16, 0);
    errdefer allocator.free(vpu_alloc);
    const vpu_cs = try allocator.alloc(u16, 0);
    errdefer allocator.free(vpu_cs);

    // --- Class 4 (f128): an EMPTY register pool. Every f128 value therefore spills to a 16-byte slot
    // (a 2xXLEN scalar the lp64d integer convention passes in a GPR pair, not a register). The empty
    // pool makes `tryAllocateFreeReg`/`allocateBlockedReg` fall straight to a clean spill. ---
    const quad_alloc = try allocator.alloc(u16, 0);
    errdefer allocator.free(quad_alloc);
    const quad_cs = try allocator.alloc(u16, 0);
    errdefer allocator.free(quad_cs);

    const classes = try allocator.alloc(wimmer.RegClass, 5);
    errdefer allocator.free(classes);
    classes[0] = .{ .name = "int", .allocatable = int_alloc, .callee_saved = int_cs, .slot_bytes = 8 };
    classes[1] = .{ .name = "float", .allocatable = float_alloc, .callee_saved = float_cs, .slot_bytes = 8, .prefer_caller_saved = true };
    classes[2] = .{ .name = "vector", .allocatable = vec_alloc, .callee_saved = vec_cs, .slot_bytes = 16 };
    classes[3] = .{ .name = "vpu_vector", .allocatable = vpu_alloc, .callee_saved = vpu_cs, .slot_bytes = 32 };
    classes[4] = .{ .name = "quad", .allocatable = quad_alloc, .callee_saved = quad_cs, .slot_bytes = 16 };

    // --- Entry params: the first 8 int params pin a0..a7 (x10..x17), the first 8 float params pin
    // fa0..fa7 (f10..f17). A vector entry param arrives in two integer argument slots (see
    // `isPairVector`), so it is not pre-colored. A float param after the 8th uses the integer convention (see
    // `incomingStackOffset`): a float in an a-register pins that register in class 0, so no int
    // value takes it at entry. Stack params are left to the translation. ---
    var ef: std.ArrayList(wimmer.FixedAssign) = .empty;
    errdefer ef.deinit(allocator);
    if (func.blockCount() != 0) {
        var int_idx: usize = 0;
        var float_idx: usize = 0;
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            const ty = func.valueType(p);
            if (isVector(func, ty)) {
                int_idx = pairVectorArgIndex(int_idx) + 2;
                continue;
            }
            // An f128 param arrives in an INTEGER a-register PAIR (2xXLEN), not one register and not an
            // FP register, so it is not pre-colored (class 4 has no register). It still consumes two
            // integer arg registers, so advance `int_idx` by two to keep a following int param's ABI
            // register correct. Test before `isFloat`, which also matches f128.
            if (isQuad(func, ty)) {
                if (int_idx & 1 != 0) int_idx += 1; // lp64d: a 2xXLEN arg uses an even-aligned register pair
                int_idx += 2;
                continue;
            }
            if (isFloat(func, ty)) {
                // In vpu mode fa6/fa7 (f16/f17) sit inside the VPU vector partition (class 3), so
                // pinning a 7th/8th float param there as a class-1 hint could land a scalar-float
                // value on top of a live VPU vector (a silent alias). Reject that shape, matching the
                // native `allocateRegisters` reject (`if (vpu and float_arg >= 6)` below) so both paths
                // decline the same feature-limit rather than one miscompiling it. Non-vpu keeps fa0..fa7.
                if (vpu and float_idx >= 6) return error.Unsupported;
                if (float_idx < 8) {
                    try ef.append(allocator, .{ .value = p, .class = 1, .reg = @backingInt(fargReg(float_idx)) });
                } else {
                    if (int_idx < 8) try ef.append(allocator, .{ .value = p, .class = 0, .reg = @backingInt(argReg(int_idx)) });
                    int_idx += 1;
                }
                float_idx += 1;
            } else {
                if (int_idx < 8) try ef.append(allocator, .{ .value = p, .class = 0, .reg = @backingInt(argReg(int_idx)) });
                int_idx += 1;
            }
        }
    }
    const entry_fixed = try ef.toOwnedSlice(allocator);
    errdefer allocator.free(entry_fixed);

    // --- Call sites: one per `.call` position, in the same single-step numbering `buildIntervals`
    // uses (block-param row, one position per instruction, one terminator slot, over every block), so
    // the positions line up with the intervals. ---
    var call_positions: std.ArrayList(u32) = .empty;
    defer call_positions.deinit(allocator);
    {
        var p: u32 = 0;
        for (0..func.blockCount()) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            p += 1; // block-parameter row
            for (func.blockInsts(block)) |inst| {
                switch (func.opcode(inst)) {
                    .call, .call_indirect => try call_positions.append(allocator, p),
                    else => {},
                }
                p += 1;
            }
            p += 1; // terminator slot
        }
    }

    const call_sites = try allocator.alloc(wimmer.CallSite, call_positions.items.len);
    var built: usize = 0;
    errdefer {
        for (call_sites[0..built]) |cs| {
            for (cs.clobbered) |cr| allocator.free(cr.regs);
            allocator.free(cs.clobbered);
        }
        allocator.free(call_sites);
    }
    for (call_positions.items, 0..) |cpos, i| {
        // Class 0: the caller-saved int registers a value can occupy across a call: the allocatable
        // temps (`int_temps`: t0/t2[/t3..t6]) plus the ABI argument registers a0..a7. The arg
        // registers are caller-saved and must be clobbered. An entry param the hint left in its arg
        // register would otherwise be wrongly treated as surviving the call (a miscompile, since the
        // callee overwrites it), which is exactly why the off-ABI param eviction never fired before
        // this fix. The callee-saved x9/x18..x27 correctly survive and stay out of the list. `int_temps`
        // also drops x28..x31 when f16 shrinks the pool (nothing is ever allocated there).
        const int_clob = try regIndexSliceCat(allocator, Reg, int_temps, &int_arg_regs);
        errdefer allocator.free(int_clob);
        // Class 1: the caller-saved float temps (vpu: f0..f7, non-vpu: f0..f7/f28/f29) plus the ABI
        // float argument registers (fa0..fa7 non-vpu, fa0..fa5 in vpu, where fa6/fa7 lie in the VPU
        // vector partition and no class-1 param ever sits). Same arg-register clobber reasoning as
        // class 0.
        const float_clob = if (vpu)
            try regIndexSliceCat(allocator, FReg, &float_temp_regs_vpu, &float_arg_regs_vpu)
        else
            try regIndexSliceCat(allocator, FReg, &float_temp_regs, &float_arg_regs);
        errdefer allocator.free(float_clob);
        // Class 2: all of v1..v27 (every RVV register is caller-saved). Empty under vpu.
        const vec_clob = if (vpu)
            try allocator.alloc(u16, 0)
        else
            try regIndexSlice(allocator, VReg, &vector_regs);
        errdefer allocator.free(vec_clob);
        // Class 3: all of f16..f27 (every VPU vector register is caller-saved). Empty in non-vpu.
        const vpu_clob = if (vpu)
            try regIndexSlice(allocator, FReg, &vpu_vector_regs)
        else
            try allocator.alloc(u16, 0);
        errdefer allocator.free(vpu_clob);
        // Class 4 (f128): no register exists, so a call clobbers none. An empty set.
        const quad_clob = try allocator.alloc(u16, 0);
        errdefer allocator.free(quad_clob);
        const clob = try allocator.alloc(wimmer.ClassRegs, 5);
        clob[0] = .{ .class = 0, .regs = int_clob };
        clob[1] = .{ .class = 1, .regs = float_clob };
        clob[2] = .{ .class = 2, .regs = vec_clob };
        clob[3] = .{ .class = 3, .regs = vpu_clob };
        clob[4] = .{ .class = 4, .regs = quad_clob };
        call_sites[i] = .{ .pos = cpos, .clobbered = clob };
        built = i + 1;
    }

    // --- Scratch, indexed by class: the reserved registers the backend already keeps out of every
    // pool for parallel-move cycle breaking / spill reload. Int x6, float f31 (f8 in vpu, where f31
    // sits inside the VPU partition), RVV v31, VPU f31 (reserved partition headroom). ---
    const scratch = try allocator.alloc(u16, 5);
    errdefer allocator.free(scratch);
    scratch[0] = @backingInt(spill_scratch0);
    scratch[1] = if (vpu) @backingInt(float_spill_scratch0_vpu) else @backingInt(float_scratch);
    scratch[2] = @backingInt(vector_scratch);
    scratch[3] = @backingInt(float_scratch);
    // Class 4 (f128) never realizes a register move (it lives only in a slot, and the f128 isel sites
    // move it half-by-half through the int scratch), so this class scratch is never read. Any index in
    // range is fine; reuse the int spill scratch.
    scratch[4] = @backingInt(spill_scratch0);

    return .{
        .classes = classes,
        .classOf = riscv64ClassOf,
        .useKind = riscv64UseKind,
        .coalesce_spill_slots = true,
        .entry_fixed = entry_fixed,
        .call_sites = call_sites,
        .scratch = scratch,
        .ctx = if (vpu) &riscv64_reg_ctx_vpu else &riscv64_reg_ctx_scalar,
    };
}

// ===========================================================================
// Shared Wimmer-Franz integration: translate a finished
// `wimmer.Allocation` into this backend's own `Allocation` and drive the existing
// `emitFromAllocation`. It covers all four classes: int, scalar-float, RVV vector (0/1/2) and the
// et-soc VPU vector class (3). Anything not faithfully translatable (an f16 function, a
// wrong-width vector, a split/spilled entry param, a same-position action hazard, an if-edge move it cannot host)
// bails with `error.Unsupported`, never a silent miscompile. The default `compileFunction` path is
// untouched.
// ===========================================================================

/// The register class of `v` for the shared allocator: 0 int, 1 scalar float, 2 RVV vector, 3 VPU
/// vector (the last two selected by `vpu`). Mirrors `riscv64ClassOf` without the type-erased ctx.
fn wimmerClassOf(func: *const Function, v: Value, vpu: bool) u16 {
    const ty = func.valueType(v);
    if (isQuad(func, ty)) return 4; // f128: memory-resident class, empty pool (test before isFloat)
    if (isVector(func, ty)) return if (vpu) 3 else 2;
    if (isFloat(func, ty)) return 1;
    return 0;
}

fn intLocFromWimmer(loc: wimmer.Location) IntLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u5, @intCast(ri)))) },
        .slot => |s| .{ .slot = s },
    };
}

fn floatLocFromWimmer(loc: wimmer.Location) FloatLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u5, @intCast(ri)))) },
        .slot => |s| .{ .slot = s },
    };
}

fn vectorLocFromWimmer(loc: wimmer.Location) VectorLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u5, @intCast(ri)))) },
        .slot => |s| .{ .slot = s },
    };
}

fn vpuLocFromWimmer(loc: wimmer.Location) VpuLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u5, @intCast(ri)))) },
        .slot => |s| .{ .slot = s },
    };
}

fn edgeLocFromWimmer(loc: wimmer.Location) EdgeLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = ri },
        .slot => |s| .{ .slot = s },
    };
}

/// Build the drain action realizing a move from `src` to `dst` for an int `value` at `at`: register
/// to slot is a `.store`, slot to register is a `.reload`, register to register is a `.move`, and
/// slot to slot is a `.slot_to_slot` (`emitSplitAction` expands it into a reload-then-store pair
/// through the int class scratch, so it never needs a value register of its own). This is infallible,
/// but kept `Error!` for symmetry with the rest of the translation pipeline (every arm here always
/// succeeds. Per the shared `wimmer.zig` invariant this arm is unreachable through `walloc.actions`
/// today, see `SplitAction`'s doc comment).
fn transitionIntAction(value: Value, src: IntLoc, dst: IntLoc, at: usize) Error!SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .move, .class = 0, .value = value, .reg = dr, .from_reg = sr },
            .slot => |ds| .{ .at = at, .kind = .store, .class = 0, .value = value, .reg = sr, .slot = ds },
        },
        .slot => |ss| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .reload, .class = 0, .value = value, .reg = dr, .slot = ss },
            .slot => |ds| .{ .at = at, .kind = .slot_to_slot, .class = 0, .value = value, .slot = ds, .move_from_slot = ss },
        },
    };
}

/// The scalar-float analogue of `transitionIntAction` (class 1, `freg`/`from_freg`). `.slot_to_slot`
/// expands through the class-1 scratch (`float_scratch`, or `float_spill_scratch0_vpu` in vpu mode).
fn transitionFloatAction(value: Value, src: FloatLoc, dst: FloatLoc, at: usize) Error!SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .move, .class = 1, .value = value, .freg = dr, .from_freg = sr },
            .slot => |ds| .{ .at = at, .kind = .store, .class = 1, .value = value, .freg = sr, .slot = ds },
        },
        .slot => |ss| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .reload, .class = 1, .value = value, .freg = dr, .slot = ss },
            .slot => |ds| .{ .at = at, .kind = .slot_to_slot, .class = 1, .value = value, .slot = ds, .move_from_slot = ss },
        },
    };
}

/// The RVV vector analogue of `transitionIntAction`/`transitionFloatAction` (class 2, `vreg`/
/// `from_vreg`): register to slot is a `.store` (vse32), slot to register is a `.reload` (vle32),
/// register to register is a `.move` (vmv.v.v), and slot to slot is a `.slot_to_slot` expanding
/// through the class-2 scratch (`vector_scratch`).
fn transitionVectorAction(value: Value, src: VectorLoc, dst: VectorLoc, at: usize) Error!SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .move, .class = 2, .value = value, .vreg = dr, .from_vreg = sr },
            .slot => |ds| .{ .at = at, .kind = .store, .class = 2, .value = value, .vreg = sr, .slot = ds },
        },
        .slot => |ss| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .reload, .class = 2, .value = value, .vreg = dr, .slot = ss },
            .slot => |ds| .{ .at = at, .kind = .slot_to_slot, .class = 2, .value = value, .slot = ds, .move_from_slot = ss },
        },
    };
}

/// The et-soc VPU vector analogue of `transitionVectorAction` (class 3, `freg`/`from_freg` on the
/// f16..f27 partition): register to slot is a `.store` (fsw.ps), slot to register is a `.reload`
/// (flw.ps), register to register is a `.move` (a `vpu_pack_base` round trip, see the class-3
/// `emitSplitAction`), and slot to slot is a `.slot_to_slot` expanding through the class-3 scratch
/// (`float_scratch`).
fn transitionVpuAction(value: Value, src: VpuLoc, dst: VpuLoc, at: usize) Error!SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .move, .class = 3, .value = value, .freg = dr, .from_freg = sr },
            .slot => |ds| .{ .at = at, .kind = .store, .class = 3, .value = value, .freg = sr, .slot = ds },
        },
        .slot => |ss| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .reload, .class = 3, .value = value, .freg = dr, .slot = ss },
            .slot => |ds| .{ .at = at, .kind = .slot_to_slot, .class = 3, .value = value, .slot = ds, .move_from_slot = ss },
        },
    };
}

/// Whether block `block` ends in an `if` (a multi-successor terminator the riscv64 emission lowers as
/// a bare branch, with no place to realize an edge move). Used to reject an edge move on an if-edge.
fn blockHasIf(func: *const Function, block: Block) bool {
    for (func.blockInsts(block)) |inst| {
        if (func.opcode(inst) == .@"if") return true;
    }
    return false;
}

/// Whether an edge move sits on an if-edge that the emission cannot host. The `.@"if"` emission only
/// branches, so `emitFromAllocation` puts the moves of an if-edge at the head of its successor. That
/// is correct only when the edge is the one way into the successor and the successor is not the
/// entry block. An edge with block arguments always lands on a jump (see `splitCriticalEdges`), so
/// only resolution moves of live-through values get here.
fn edgeMoveOnIfEdge(func: *const Function, alloc: *const Allocation) bool {
    for (alloc.edge_moves) |set| {
        if (set.moves.len == 0 or !blockHasIf(func, set.pred)) continue;
        if (@backingInt(set.succ) == 0 or incomingEdgeCount(func, set.succ) != 1) return true;
    }
    return false;
}

/// The number of control-flow edges into `block`, from `if` instructions and jump terminators.
fn incomingEdgeCount(func: *const Function, block: Block) usize {
    var count: usize = 0;
    for (0..func.blockCount()) |bi| {
        const pred: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(pred)) |inst| switch (func.opcode(inst)) {
            .@"if" => |cf| {
                if (cf.then.target == block) count += 1;
                if (cf.@"else".target == block) count += 1;
            },
            else => {},
        };
        if (func.terminator(pred)) |term| switch (term) {
            .jump => |j| if (j.target == block) {
                count += 1;
            },
            .ret => {},
        };
    }
    return count;
}

/// Translate a finished shared `wimmer.Allocation` into this backend's `Allocation` so the existing
/// `emitFromAllocation` can consume it. A whole-life value (one segment) lands in the class `int`/
/// `float` (register) or `int_spill`/`float_spill` (slot) maps exactly as the native allocator would
/// leave it. A genuinely split value lands in `segments`/`float_segments`/`vector_segments`/
/// `vpu_segments`. The intra-block re-home actions for split values are not derived per-value here.
/// The shared allocator already emitted them into `walloc.actions`, ordered per same-position cluster
/// into a hazard-free parallel-move sequence (`orderIntraActions`). A single loop after every
/// value's segments and maps are populated consumes that list verbatim (this backend's own
/// same-position hazard detector is retired, no longer needed). An RVV vector (class 2) lands in
/// `vector`/`vector_spill`/`vector_segments`. An et-soc VPU value (class 3) lands in `vpu_vector`/
/// `vpu_vector_spill`/`vpu_segments`, with a VPU value live across a call spilling to a 32-byte slot.
///
/// The entry-param ABI hint (mirroring aarch64's own gaps here): an int or float entry
/// param (class 0/1 only, since a vector param has no ABI register and is rejected upstream) is no
/// longer required to sit whole-life in its ABI arg register. A whole-life placement off the ABI
/// register (for example a param live across a call, parked in a callee-saved register) is realized
/// by `emitFromAllocation`'s entry-param setup loop, which emits `if (home != arg) mv home, arg`
/// unconditionally for every int or float param. riscv64 has no leaf-only fast path that skips this
/// move (unlike aarch64), so there is no leaf-vs-non-leaf distinction to make here. A whole-life param
/// spilled straight to a slot, or a genuinely split param, is realized the same way: the entry-param
/// setup loop stores or moves the incoming ABI argument into the param's first segment or slot, then
/// this function's normal per-transition drain actions (or `walloc.edge_moves`) realize every later
/// re-home.
fn translateAllocation(allocator: std.mem.Allocator, func: *const Function, vpu: bool, walloc: *const wimmer.Allocation) Error!Allocation {
    var alloc: Allocation = .{
        .int = .empty,
        .float = .empty,
        .vector = .empty,
        .vector_spill = .empty,
        .vector_spill_count = 0,
        .vpu_vector = .empty,
        .vpu_vector_spill = .empty,
        .vpu_vector_spill_count = 0,
        .int_spill = .empty,
        .spill_count = 0,
        .float_spill = .empty,
        .float_spill_count = 0,
        .incoming_stack = .empty,
    };
    errdefer alloc.deinit(allocator);

    std.debug.assert(walloc.slot_count_per_class.len == 5);
    alloc.spill_count = walloc.slot_count_per_class[0];
    alloc.float_spill_count = walloc.slot_count_per_class[1];
    // Class 2 (RVV vector) 16-byte slots and class 3 (et-soc VPU vector) 32-byte slots. Exactly one of
    // the two is ever non-zero (RVV xor VPU, per the per-function `vpu` mode).
    alloc.vector_spill_count = walloc.slot_count_per_class[2];
    alloc.vpu_vector_spill_count = walloc.slot_count_per_class[3];
    // Class 4 (f128) 16-byte slots. Every f128 value spills (empty pool), so this counts all of them.
    alloc.quad_spill_count = walloc.slot_count_per_class[4];

    // def_pos in the same single-step numbering the shared allocator and `emitFromAllocation` use
    // (block-param row, one position per instruction, one terminator slot, over every block). Every
    // block reaching here is either reachable or neutralized-empty, so each contributes a consistent
    // param-row + insts + terminator span, matching buildIntervals and emitFromAllocation.
    const nval = func.valueCount();
    const def_pos = try allocator.alloc(usize, nval);
    errdefer allocator.free(def_pos);
    @memset(def_pos, 0);
    {
        var pos: usize = 0;
        for (0..func.blockCount()) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            for (func.blockParams(block)) |p| def_pos[@backingInt(p)] = pos;
            pos += 1;
            for (func.blockInsts(block)) |inst| {
                if (func.instResult(inst)) |r| def_pos[@backingInt(r)] = pos;
                pos += 1;
            }
            pos += 1; // terminator slot
        }
    }

    // riscv64 has no ABI vector register. A 16-byte RVV vector param arrives as a 2xXLEN integer
    // (see `isPairVector`) and the entry-param setup loads it. Any other vector param, a VPU vector
    // param and a vector param of a variadic function are rejected. A 9th+ int param arrives on the stack (the
    // caller's outgoing-argument area) and is modeled: it is recorded in `incoming_stack` below and
    // `emitFromAllocation`'s entry-param loop loads it from that area, restoring the native path's
    // stack-parameter support. A 9th or later float param takes the next a-register or stack slot
    // (see `incomingStackOffset`) and the entry-param loop moves or loads it from there. A param
    // placed off its ABI arg register (a value live across a call, parked in a callee-saved register)
    // and a genuinely split param are both handled by the class-0/1 arms below and the entry-param
    // setup loop.
    if (func.blockCount() != 0) {
        var float_idx: usize = 0;
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            const ty = func.valueType(p);
            if (isVector(func, ty)) {
                if (vpu or func.is_variadic or !isPairVector(func, ty)) return error.Unsupported;
                continue;
            }
            if (isQuad(func, ty) or !isFloat(func, ty)) continue;
            // Match the entry-param pin in `riscv64RegDescription`: in vpu mode fa6/fa7 (f16/f17)
            // lie in the VPU vector partition, so a 7th/8th float param there would alias a class-3
            // vector. Reject it.
            if (vpu and float_idx >= 6) return error.Unsupported;
            // An f16 is held as its f32 widening, which is not its lp64d integer-convention form.
            if (float_idx >= 8 and isHalf(func, ty)) return error.Unsupported;
            float_idx += 1;
        }
    }

    var it = walloc.segments.iterator();
    while (it.next()) |e| {
        const value = e.key_ptr.*;
        const wsegs = e.value_ptr.*;
        std.debug.assert(wsegs.len > 0);
        const class = wimmerClassOf(func, value, vpu);
        // The RVV lowering hardcodes VL=4 in its `vsetivli` preamble, so a vector of any other width
        // would be miscompiled. Reject it (mirrors the native path's `isRvvWidth` gate).
        if (class == 2 and !isRvvWidth(func, func.valueType(value))) return error.Unsupported;
        // The et-soc VPU is a fixed 8-lane machine. Any other width would be miscompiled. Reject it
        // (mirrors the native path's `isVpuWidth` gate).
        if (class == 3 and !isVpuWidth(func, func.valueType(value))) return error.Unsupported;

        if (class == 4) {
            // class 4: f128. Its pool is empty, so the shared allocator always leaves it whole-life in a
            // 16-byte slot (one segment, a `.slot`). A register or split placement is impossible for an
            // empty-pool class, so reject it defensively rather than mis-emit.
            if (wsegs.len != 1) return error.Unsupported;
            switch (wsegs[0].loc) {
                .slot => |s| try alloc.quad_spill.put(allocator, value, s),
                .reg => return error.Unsupported,
            }
        } else if (class == 0) {
            if (wsegs.len == 1) {
                switch (wsegs[0].loc) {
                    .reg => |ri| {
                        // Gap A: an entry param placed off its ABI arg register (for example live across a
                        // call, parked in a callee-saved register) is not rejected: `emitFromAllocation`'s
                        // entry-param setup loop unconditionally emits `if (home != arg) mv home, arg`
                        // for every int param (riscv64 has no leaf-only fast path that skips this move,
                        // unlike aarch64), so recording the allocated register here is all this needs.
                        try alloc.int.put(allocator, value, @fromBackingInt(@intCast(@as(u5, @intCast(ri)))));
                    },
                    // Gap A: a whole-life entry param the allocator spilled straight to a slot (the old
                    // native path never produces this shape for an int param - it bails under pressure
                    // instead - but the shared allocator can). `emitFromAllocation`'s entry-param setup
                    // loop stores the incoming ABI argument straight into this slot for any param not
                    // found in `alloc.int`.
                    .slot => |s| try alloc.int_spill.put(allocator, value, s),
                }
            } else {
                // Gap A: a genuinely split value, param or not. A split entry param's `segments[0]`
                // still needs establishing from the incoming ABI argument, but that is
                // `emitFromAllocation`'s job (the per-instruction position it runs at does not exist
                // yet here): its entry-param setup loop consults `alloc.segments` directly and emits a
                // move (first segment a register) or a store (first segment a slot).
                const segs = try allocator.alloc(Segment, wsegs.len);
                for (wsegs, 0..) |ws, i| segs[i] = .{ .from = ws.from, .loc = intLocFromWimmer(ws.loc) };
                alloc.segments.put(allocator, value, segs) catch |err| {
                    allocator.free(segs);
                    return err;
                };
                // The intra-block re-home actions for these transitions are not derived here: the
                // shared allocator already emitted them into `walloc.actions`, ordered per same-position
                // cluster into a hazard-free parallel-move sequence (`orderIntraActions`). The loop below
                // (after every value's segments/maps are populated) consumes that list verbatim.
            }
        } else if (class == 1) {
            // class 1: scalar float. Gap A applies identically (off-ABI whole-life placement and a
            // split first segment are both handled by `emitFromAllocation`'s float param-setup, see
            // the class-0 comments above).
            if (wsegs.len == 1) {
                switch (wsegs[0].loc) {
                    .reg => |ri| try alloc.float.put(allocator, value, @fromBackingInt(@intCast(@as(u5, @intCast(ri))))),
                    .slot => |s| try alloc.float_spill.put(allocator, value, s),
                }
            } else {
                const segs = try allocator.alloc(FloatSegment, wsegs.len);
                for (wsegs, 0..) |ws, i| segs[i] = .{ .from = ws.from, .loc = floatLocFromWimmer(ws.loc) };
                alloc.float_segments.put(allocator, value, segs) catch |err| {
                    allocator.free(segs);
                    return err;
                };
                // See the class-0 branch above: actions come from `walloc.actions`, not here.
            }
        } else if (class == 2) {
            // class 2: RVV vector. A vector entry param is rejected above (no ABI vector register), so
            // no ABI-register check is needed here. A whole-life vector lands in `vector` (register) or
            // `vector_spill` (16-byte slot). A split vector - the shape a vector live across a call
            // takes, since every vector register is caller-saved - lands in `vector_segments` plus one
            // store/reload/move action per boundary, drained by the class-2 arm of `emitSplitAction`.
            if (wsegs.len == 1) {
                switch (wsegs[0].loc) {
                    .reg => |ri| try alloc.vector.put(allocator, value, @fromBackingInt(@intCast(@as(u5, @intCast(ri))))),
                    .slot => |s| try alloc.vector_spill.put(allocator, value, s),
                }
            } else {
                const segs = try allocator.alloc(VectorSegment, wsegs.len);
                for (wsegs, 0..) |ws, i| segs[i] = .{ .from = ws.from, .loc = vectorLocFromWimmer(ws.loc) };
                alloc.vector_segments.put(allocator, value, segs) catch |err| {
                    allocator.free(segs);
                    return err;
                };
                // See the class-0 branch above: actions come from `walloc.actions`, not here.
            }
        } else {
            // class 3: et-soc VPU vector (FReg partition f16..f27, 32-byte slots). A VPU vector entry
            // param is rejected above (a vector entry param has no ABI register), so no ABI check is
            // needed. A whole-life value lands in `vpu_vector` (register) or `vpu_vector_spill` (32-byte
            // slot). A split value, the shape a VPU value live across a call takes, since every f16..f27
            // is caller-saved, lands in `vpu_segments` plus one store/reload/move action per boundary,
            // drained by the class-3 arm of `emitSplitAction`. This replaces the old class-3 stub, which
            // used to bail instead.
            std.debug.assert(class == 3);
            if (wsegs.len == 1) {
                switch (wsegs[0].loc) {
                    .reg => |ri| try alloc.vpu_vector.put(allocator, value, @fromBackingInt(@intCast(@as(u5, @intCast(ri))))),
                    .slot => |s| try alloc.vpu_vector_spill.put(allocator, value, s),
                }
            } else {
                const segs = try allocator.alloc(VpuSegment, wsegs.len);
                for (wsegs, 0..) |ws, i| segs[i] = .{ .from = ws.from, .loc = vpuLocFromWimmer(ws.loc) };
                alloc.vpu_segments.put(allocator, value, segs) catch |err| {
                    allocator.free(segs);
                    return err;
                };
                // See the class-0 branch above: actions come from `walloc.actions`, not here.
            }
        }
    }

    // Consume the shared allocator's already-ordered intra-block actions. Each is one primitive
    // transfer at its position (`src -> dst` in the shared per-class `Location` space). Map both sides
    // into this backend's per-class `Loc` and turn it into the matching `SplitAction` via the same
    // `transition{Int,Float,Vector,Vpu}Action` helpers the per-value walk above used to call inline.
    // `walloc.actions` is ascending by `at` with each same-position cluster already in hazard-free
    // order (`orderIntraActions`), so appending it verbatim and draining in order never clobbers a live
    // value. This retires the backend's own `hasSamePosRegHazard` detector (deleted, no longer needed).
    for (walloc.actions) |wa| {
        const at: usize = wa.at;
        const act = switch (wa.class) {
            0 => try transitionIntAction(wa.value, intLocFromWimmer(wa.src), intLocFromWimmer(wa.dst), at),
            1 => try transitionFloatAction(wa.value, floatLocFromWimmer(wa.src), floatLocFromWimmer(wa.dst), at),
            2 => try transitionVectorAction(wa.value, vectorLocFromWimmer(wa.src), vectorLocFromWimmer(wa.dst), at),
            3 => try transitionVpuAction(wa.value, vpuLocFromWimmer(wa.src), vpuLocFromWimmer(wa.dst), at),
            // Class 4 (f128) is always slot-resident, so the allocator never re-homes it (no register
            // transition). A class-4 action would mean an unexpected split, so reject it defensively.
            else => return error.Unsupported,
        };
        try alloc.actions.append(allocator, act);
    }

    // Control-flow-edge moves: translate each ordered `wimmer.Move` into this backend's `EdgeMove`,
    // keyed by (pred, succ). A scalar-float move that touches a slot uses the width of the value it
    // carries, the same width the spill and reload actions use for that value. So an f32 slot holds
    // four bytes and `flw` gives back a NaN-boxed value. A class-2 (RVV vector) or class-3
    // (et-soc VPU vector) edge move IS supported, slots included: every such vector this path allows is
    // a fixed width (16-byte <4 x f32> gated by `isRvvWidth`, 32-byte <8 x f32> gated by `isVpuWidth`),
    // so a load/store round trip through its slot always moves exactly the whole vector, no ambiguity.
    var edge_sets: std.ArrayList(EdgeMoveSet) = .empty;
    errdefer {
        for (edge_sets.items) |es| allocator.free(es.moves);
        edge_sets.deinit(allocator);
    }
    for (walloc.edge_moves) |wem| {
        const moves = try allocator.alloc(EdgeMove, wem.moves.len);
        errdefer allocator.free(moves);
        for (wem.moves, 0..) |wm, i| {
            // A class-4 (f128) edge move would be a 16-byte block-param shuffle (an f128 block param on
            // a control-flow edge). `emitOneEdgeMove` has no class-4 arm, so reject it rather than mis-
            // emit. softfp never produces an f128 block param, so this is defensive.
            if (wm.class == 4) return error.Unsupported;
            moves[i] = .{
                .class = @intCast(wm.class),
                .src = edgeLocFromWimmer(wm.src),
                .dst = edgeLocFromWimmer(wm.dst),
                .d64 = wm.class == 1 and is64Float(func, func.valueType(wm.value)),
            };
        }
        try edge_sets.append(allocator, .{ .pred = wem.pred, .succ = wem.succ, .moves = moves });
    }
    alloc.edge_moves = try edge_sets.toOwnedSlice(allocator);
    alloc.edge_move_driven = true;

    // Record the stack index of every 9th+ int entry param, so `emitFromAllocation`'s entry-param loop
    // loads it from the caller's outgoing-argument area (`frame_size + idx*8`) rather than an ABI arg
    // register (there is none for the 9th onward). This restores the native path's stack-parameter
    // support (a 10-argument callee, `tests/cases.zig`). The load handles every placement: a register
    // home, a split, or a spill slot. A float stack param is recorded too. A float after the 8th takes
    // an integer slot, so it advances `int_idx`. A vector param records the index of its low half in
    // `vector_args`.
    if (func.blockCount() != 0) {
        var int_idx: usize = 0;
        var float_idx: usize = 0;
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            const ty = func.valueType(p);
            // An f128 param takes an integer a-register PAIR, so advance the counter by two. Test before
            // the `isFloat` arm below (which also matches f128).
            if (isQuad(func, ty)) {
                if (int_idx & 1 != 0) int_idx += 1; // lp64d: a 2xXLEN arg uses an even-aligned register pair
                int_idx += 2;
                continue;
            }
            if (isVector(func, ty)) {
                const low = pairVectorArgIndex(int_idx);
                try alloc.vector_args.put(allocator, p, @intCast(low));
                int_idx = low + 2;
                continue;
            }
            if (isFloat(func, ty)) {
                float_idx += 1;
                if (float_idx <= 8) continue;
                if (int_idx >= 8) try alloc.incoming_stack.put(allocator, p, @intCast(int_idx - 8));
                int_idx += 1;
                continue;
            }
            if (int_idx >= 8) try alloc.incoming_stack.put(allocator, p, @intCast(int_idx - 8));
            int_idx += 1;
        }
    }

    alloc.def_pos = def_pos;
    return alloc;
}

/// The precomputed edge-move set for `pred -> succ`, or null when the edge needs no shuffle.
fn findEdgeMoves(alloc: *const Allocation, pred: Block, succ: Block) ?*const EdgeMoveSet {
    for (alloc.edge_moves) |*set| {
        if (set.pred == pred and set.succ == succ) return set;
    }
    return null;
}

// A critical-edge block may become a bare jump after register coalescing.
// Branch directly to its successor when both edges require no shuffles.
fn threadBranchTarget(func: *const Function, alloc: *const Allocation, pred: Block, target: Block) Block {
    if (func.blockInsts(target).len != 0 or func.blockParams(target).len != 0) return target;
    const term = func.terminator(target) orelse return target;
    if (term != .jump) return target;
    if (findEdgeMoves(alloc, pred, target)) |set| if (set.moves.len != 0) return target;
    if (findEdgeMoves(alloc, target, term.jump.target)) |set| if (set.moves.len != 0) return target;
    return term.jump.target;
}

// Both edges of a rotated loop can have the same register shuffle. Do that
// shuffle before the branch and skip the forwarding blocks when it preserves
// the branch operands.
fn threadSharedMoves(allocator: std.mem.Allocator, code: *std.ArrayList(u32), func: *const Function, alloc: *const Allocation, pred: Block, targets: *[2]Block, rs1: Reg, rs2: Reg) std.mem.Allocator.Error!void {
    var sets: [2]*const EdgeMoveSet = undefined;
    for (targets, &sets) |target, *set| {
        if (func.blockInsts(target).len != 0 or func.blockParams(target).len != 0) return;
        const term = func.terminator(target) orelse return;
        if (term != .jump) return;
        if (findEdgeMoves(alloc, pred, target)) |incoming| if (incoming.moves.len != 0) return;
        set.* = findEdgeMoves(alloc, target, term.jump.target) orelse return;
    }
    const moves = sets[0].moves;
    if (moves.len == 0 or moves.len != sets[1].moves.len) return;
    for (moves, sets[1].moves) |mv, other| {
        if (mv.class != 0 or mv.src != .reg or mv.dst != .reg or !std.meta.eql(mv, other)) return;
        if (mv.dst.reg == @backingInt(rs1) or mv.dst.reg == @backingInt(rs2)) return;
    }
    for (moves) |mv| {
        const dst: Reg = @fromBackingInt(@as(u5, @intCast(mv.dst.reg)));
        const src: Reg = @fromBackingInt(@as(u5, @intCast(mv.src.reg)));
        try code.append(allocator, encode.addi(dst, src, 0));
    }
    targets.* = .{ sets[0].succ, sets[1].succ };
}

test "shared edge copies preserve the registers used by the branch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const start = try func.appendBlock();
    const left = try func.appendBlock();
    const right = try func.appendBlock();
    const again = try func.appendBlock();
    const done = try func.appendBlock();
    try func.setJump(left, again, &.{});
    try func.setJump(right, done, &.{});

    var moves = [_]EdgeMove{.{ .class = 0, .src = .{ .reg = 11 }, .dst = .{ .reg = 12 } }};
    var edges = [_]EdgeMoveSet{
        .{ .pred = left, .succ = again, .moves = &moves },
        .{ .pred = right, .succ = done, .moves = &moves },
    };
    const alloc = Allocation{
        .int = .empty,
        .float = .empty,
        .vector = .empty,
        .vector_spill = .empty,
        .vector_spill_count = 0,
        .vpu_vector = .empty,
        .vpu_vector_spill = .empty,
        .vpu_vector_spill_count = 0,
        .int_spill = .empty,
        .spill_count = 0,
        .float_spill = .empty,
        .float_spill_count = 0,
        .incoming_stack = .empty,
        .edge_moves = &edges,
    };
    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    var targets = [2]Block{ left, right };
    try threadSharedMoves(allocator, &code, &func, &alloc, start, &targets, .x12, .x0);
    try std.testing.expectEqual([2]Block{ left, right }, targets);
    try std.testing.expectEqual(@as(usize, 0), code.items.len);

    try threadSharedMoves(allocator, &code, &func, &alloc, start, &targets, .x11, .x0);
    try std.testing.expectEqual([2]Block{ again, done }, targets);
    try std.testing.expectEqualSlices(u32, &.{encode.addi(.x12, .x11, 0)}, code.items);
}

/// Replay the precomputed, already-ordered edge moves for `pred -> succ` op-by-op (the Wimmer path).
/// The shared allocator resolved the parallel move (sources read before overwrite, cycles broken and
/// any slot<->slot shuffle routed through the class scratch), so each move is a primitive reg/slot op.
fn emitEdgeMoves(allocator: std.mem.Allocator, code: *std.ArrayList(u32), alloc: *const Allocation, spill_base: u32, float_spill_base: u32, vspill_base: u32, vpu_vspill_base: u32, vpu_pack_base: u32, pred: Block, succ: Block) std.mem.Allocator.Error!void {
    const set = findEdgeMoves(alloc, pred, succ) orelse return;
    for (set.moves) |m| try emitOneEdgeMove(alloc.xlen, allocator, code, spill_base, float_spill_base, vspill_base, vpu_vspill_base, vpu_pack_base, m);
}

/// Emit one ordered edge move. Class 0 (int): reg->reg `mv`, reg->slot `sd`, slot->reg `ld` (8-byte
/// slots). Class 1 (float): reg->reg `fmv.d` (a whole 64-bit copy, correct for both f32 NaN-box and
/// f64), reg->slot `fsw`/`fsd` and slot->reg `flw`/`fld` by `m.d64` (8-byte slots). Class 2 (RVV
/// vector): reg->reg `vmv.v.v`, reg->slot `vse32`, slot->reg `vle32` (16-byte slots, the fixed
/// <4 x f32> width), the slot address computed into `spill_scratch1`. Class 3 (et-soc VPU vector):
/// reg->reg a `vpu_pack_base` round trip (no packed move op), reg->slot `fsw.ps`, slot->reg `flw.ps`
/// (32-byte slots, the fixed <8 x f32> width, addressed by the op's own displacement off `sp`). A
/// slot->slot op never appears (the shared ordering expanded it through the class scratch), so it is
/// unreachable.
fn emitOneEdgeMove(xlen: u7, allocator: std.mem.Allocator, code: *std.ArrayList(u32), spill_base: u32, float_spill_base: u32, vspill_base: u32, vpu_vspill_base: u32, vpu_pack_base: u32, m: EdgeMove) std.mem.Allocator.Error!void {
    switch (m.class) {
        0 => switch (m.src) {
            .reg => |si| {
                const sr: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dr: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                        if (sr != dr) try code.append(allocator, encode.addi(dr, sr, 0));
                    },
                    .slot => |ds| try code.append(allocator, sdx(xlen, sr, .x2, @intCast(spill_base + ds * 8))),
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| {
                    const dr: Reg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                    try code.append(allocator, ldx(xlen, dr, .x2, @intCast(spill_base + ss * 8)));
                },
                .slot => unreachable, // slot->slot was expanded through the class scratch
            },
        },
        1 => switch (m.src) {
            .reg => |si| {
                const sr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                        if (sr != dr) try code.append(allocator, encode.fmv_d(dr, sr));
                    },
                    .slot => |ds| {
                        const off: i12 = @intCast(float_spill_base + ds * 8);
                        try code.append(allocator, if (m.d64) encode.fsd(sr, .x2, off) else encode.fsw(sr, .x2, off));
                    },
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| {
                    const dr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                    const off: i12 = @intCast(float_spill_base + ss * 8);
                    try code.append(allocator, if (m.d64) encode.fld(dr, .x2, off) else encode.flw(dr, .x2, off));
                },
                .slot => unreachable, // slot->slot was expanded through the class scratch
            },
        },
        2 => switch (m.src) {
            .reg => |si| {
                const sr: VReg = @fromBackingInt(@intCast(@as(u5, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dr: VReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                        if (sr != dr) try code.append(allocator, encode.vmv_v_v(dr, sr));
                    },
                    .slot => |ds| {
                        try code.append(allocator, encode.addi(spill_scratch1, .x2, @intCast(vspill_base + ds * 16)));
                        try code.append(allocator, encode.vse32(sr, spill_scratch1));
                    },
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| {
                    const dr: VReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, @intCast(vspill_base + ss * 16)));
                    try code.append(allocator, encode.vle32(dr, spill_scratch1));
                },
                .slot => unreachable, // slot->slot was expanded through the class scratch
            },
        },
        3 => switch (m.src) {
            .reg => |si| {
                const sr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                        // No packed VPU register move: round-trip through the reserved 32-byte pack slot.
                        if (sr != dr) {
                            try code.append(allocator, encode.fsw_ps(sr, .x2, @intCast(vpu_pack_base)));
                            try code.append(allocator, encode.flw_ps(dr, .x2, @intCast(vpu_pack_base)));
                        }
                    },
                    .slot => |ds| try code.append(allocator, encode.fsw_ps(sr, .x2, @intCast(vpu_vspill_base + ds * 32))),
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| {
                    const dr: FReg = @fromBackingInt(@intCast(@as(u5, @intCast(di))));
                    try code.append(allocator, encode.flw_ps(dr, .x2, @intCast(vpu_vspill_base + ss * 32)));
                },
                .slot => unreachable, // slot->slot was expanded through the class scratch
            },
        },
        else => unreachable,
    }
}

/// Test-only: compile `func` through the shared Wimmer-Franz allocator instead of the backend's own
/// `allocateRegisters`, then emit through the same battle-tested `emitFromAllocation`. It covers all
/// four classes: int, scalar-float, RVV vector, and (when `vpu`) the et-soc VPU vector class. A
/// vector live across a call now spills or splits (every RVV register, and every f16..f27 VPU
/// register, is caller-saved) instead of bailing. Software f16 is now handled too:
/// `riscv64RegDescription`'s f16 scratch-shrunk pool keeps x28..x31 out of both class 0's allocatable
/// set and its per-call clobber list, so the software convert routines' unconditional clobber of those
/// four registers can never collide with a live value. A vector of a width other than the fixed
/// 4-lane RVV group or 8-lane VPU width, a VPU or non-16-byte vector entry param, a
/// same-position action hazard, an unreachable block, or an if-edge move with no single-entry successor all bail `error.Unsupported`
/// (never a silent miscompile). `vpu` selects the et-soc VPU register model (class 3, narrowed
/// scalar-float pool) over the RVV one (class 2). Splits critical edges up front (mutating `func`, so
/// a differential caller keeps a separate reference), then runs the shared scan and translates its
/// target-independent `Allocation` into this backend's. The default `compileFunction` is untouched.
pub fn compileFunctionWimmerRiscv(allocator: std.mem.Allocator, func: *Function, vpu: bool) Error!Compiled {
    if (func.blockCount() == 0) return error.Unsupported;
    // Only scalar f16 is handled (mirrors `compileFunction`'s own composite-f16 gate). f16 nested in a
    // vector/aggregate would fall through to the raw-vector path and miscompile the half lanes.
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls before any
    // numbering or edge splitting, so the call clobbers and the f128 argument placement are visible to
    // the allocator. f128 DATA MOVEMENT (const, load, store, param, call arg/result, ret) stays native
    // GPR-pair traffic and is emitted below, untouched by this pass. This entry mutates `func` in place
    // (like its critical-edge split below), so a differential caller keeps a separate reference.
    _ = try ir.softfp.lower(allocator, func);
    // Software f16 (no Zfh, this entry has no model capability input, so it is always the software
    // emulation path, exactly like `compileFunction`'s default `.{}` caps). The convert routines need
    // x28..x31 as dedicated scratch, so this shrinks class 0's pool the same way `compileFunction` does
    // (see `riscv64RegDescription` and `ModelCaps.zfh`'s doc comment). A non-f16 function computes
    // `false` here and gets the byte-identical full pool.
    const uses_f16 = ir.function.functionUsesF16(func);

    // Split edges first (mutating `func`), before any numbering is built, so the resolver's
    // no-critical-edge precondition holds and the description/scan/emission all see one control-flow graph. Two
    // passes: `ir.critical_edge` splits every genuinely critical edge (giving the resolver a block for
    // its shuffle), then this backend's own `splitCriticalEdges` splits every remaining if-edge that
    // still carries args into a jump landing block. The riscv64 `.@"if"` emission only branches (it
    // cannot host an edge move, unlike aarch64's `emitIf`), so every block-param move must land on a
    // jump edge. The second pass guarantees that, exactly as the native riscv64 path already does.
    try ir.critical_edge.splitCriticalEdges(allocator, func);
    try splitCriticalEdges(allocator, func);

    // The shared numbering covers every block, but `emitFromAllocation` skips unreachable ones without
    // advancing its position counter. To keep the two numberings in lockstep, require all-reachable.
    var doms = try dominators.compute(allocator, func);
    defer doms.deinit(allocator);
    for (doms.reachable) |r| {
        if (!r) return error.Unsupported;
    }

    var desc = try riscv64RegDescription(allocator, func, vpu, uses_f16);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, func, &desc);
    defer walloc.deinit(allocator);

    var alloc = try translateAllocation(allocator, func, vpu, &walloc);
    defer alloc.deinit(allocator);

    // The moves of an if-edge go at the head of its successor. Reject an edge where that is wrong.
    if (edgeMoveOnIfEdge(func, &alloc)) return error.Unsupported;

    const caps: ModelCaps = .{ .vpu = vpu };
    // The Wimmer path does not fold addresses. The shared `wimmer.zig` liveness is fold-unaware, so
    // feeding a real analysis would desync its intervals from emission. This passes the no-fold analysis
    // so `baseOf`/`offOf`/`isDeadAdd` behave exactly as before folding existed (byte-identical). Note
    // `compileFunctionWimmerRiscv` never calls `allocateRegisters` (it uses the shared allocator via
    // `wimmer.allocate` + `translateAllocation`), so no fold reaches allocation here either.
    return emitFromAllocation(allocator, func, caps, uses_f16, doms.reachable, &alloc, &empty_fold);
}

/// Like `compileFunctionWimmerRiscv`, but with address-mode folding on: this is the exact pipeline
/// production compilation uses. It analyzes the folds, then `applyFoldRewriteRiscv` repoints each
/// folded mem op's `ptr` to its base and removes the dead adds in place, so the fold is visible to the
/// fold-blind shared allocator (which reads only raw operands) and `base` stays live to the load/store.
/// The same analysis threads into both allocation and emission: `folds` is keyed by the surviving mem
/// inst, so `baseOf` returns the (now raw) ptr as base, and `offOf` the displacement, consistent with
/// the rewritten IR (the mem inst survives, only the add is removed, so the offset side-table stays
/// valid). This is test-only here (the fold-under-pressure differential exercises the rewrite). The
/// flip wires this pipeline into the production entry. It takes `func` by mutable pointer:
/// `splitCriticalEdges` and `applyFoldRewriteRiscv` mutate it in place, so a differential caller builds
/// two identical functions and compiles one each way.
pub fn compileFunctionWimmerRiscvFold(allocator: std.mem.Allocator, func: *Function, vpu: bool) Error!Compiled {
    if (func.blockCount() == 0) return error.Unsupported;
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls before any
    // numbering, exactly as `compileFunctionWimmerRiscv` does. f128 data movement stays native
    // GPR-pair traffic. This entry mutates `func` in place (like its critical-edge split below).
    _ = try ir.softfp.lower(allocator, func);
    const uses_f16 = ir.function.functionUsesF16(func);

    // Split edges first (mutating `func`), matching `compileFunctionWimmerRiscv` (both passes).
    try ir.critical_edge.splitCriticalEdges(allocator, func);
    try splitCriticalEdges(allocator, func);

    var doms = try dominators.compute(allocator, func);
    defer doms.deinit(allocator);
    for (doms.reachable) |r| {
        if (!r) return error.Unsupported;
    }

    // Analyze BEFORE the rewrite (it reads the `arith_imm.add` each fold rests on), then rewrite the IR
    // so the fold is visible to the fold-blind shared allocator. `analyze` yields an empty analysis when
    // nothing folds, so this path degrades to `compileFunctionWimmerRiscv`'s behavior on such a function.
    var fold = try addrfold.analyze(allocator, func, {}, riscv64FoldOffset);
    defer fold.deinit(allocator);
    applyFoldRewriteRiscv(func, &fold);

    var desc = try riscv64RegDescription(allocator, func, vpu, uses_f16);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, func, &desc);
    defer walloc.deinit(allocator);

    var alloc = try translateAllocation(allocator, func, vpu, &walloc);
    defer alloc.deinit(allocator);

    if (edgeMoveOnIfEdge(func, &alloc)) return error.Unsupported;

    const caps: ModelCaps = .{ .vpu = vpu };
    // Thread the real fold into emission: `baseOf`/`offOf` are keyed by the surviving mem inst, so the
    // base+offset form is emitted and the (already removed) dead add contributes nothing.
    return emitFromAllocation(allocator, func, caps, uses_f16, doms.reachable, &alloc, &fold);
}

/// How a relocation patches its instruction word.
pub const RelocKind = enum {
    /// A `jal`'s call target (the default).
    call,
    /// An `auipc`'s high 20 bits of a PC-relative symbol address.
    pcrel_hi20,
    /// An `addi`'s low 12 bits, paired with the `auipc` at `pair`.
    pcrel_lo12,
    /// An `auipc`'s high 20 bits of the PC-relative address of a symbol's GOT entry (the high
    /// half of a GOT-indirect `auipc`/`ld` data-import pair). The paired `ld` reuses
    /// `pcrel_lo12` (its target is the local `auipc` label). Only emitted for a `via_got`
    /// `global_addr`. The dynamic linker synthesizes the GOT slot.
    got_hi20,
};

pub const Reloc = struct {
    /// Word index of the instruction to patch in the emitted code.
    offset: usize,
    /// Target symbol name, borrowed from the function (valid while it lives).
    /// Empty for `pcrel_lo12` (its target is the local `auipc` at `pair`).
    symbol: []const u8,
    kind: RelocKind = .call,
    /// For `pcrel_lo12`: the word index of the paired `auipc`/`pcrel_hi20`.
    pair: usize = 0,
};

/// A compiled function: machine words plus the relocations its calls need.
/// One source-line-table row: the byte offset where a new source line's code begins.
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

/// Capabilities a model-aware call site threads into `compileFunction`. Grouped into one struct
/// (rather than growing `compileFunction`'s parameter list one flag per model feature) so adding
/// the next capability never touches every existing call site. Every field defaults off (except
/// `fuse_cmp_branch`, always available with no extension), so `.{}` is exactly today's behavior
/// for every non-model caller (`selectFunction`, `selectFunctionWithLines`, and the direct
/// `compileFunction` callers in `link.zig`/`object.zig`): no loop-header alignment padding, RVV
/// (not VPU) vector lowering, a dropped `.prefetch` hint, and the `fuse_*` flags at their
/// no-extension-required defaults. `fuse_cmp_branch` gates the compare-into-branch fold (see
/// `fusesIntoNextIf`). The rest are foundation only (no fold reads them yet, so they are inert
/// either way).
pub const ModelCaps = struct {
    /// Enable measured loop and instruction-selection tuning for the T-Head C906.
    tune_c906: bool = false,
    xtheadba: bool = false,
    xtheadmac: bool = false,
    /// Loop-header alignment in bytes (0 disables it). See `compileFunction`'s doc comment.
    fetch_align: u16 = 0,
    /// Lower vectorized f32 arithmetic to the et-soc CORE-ET VPU instead of RVV.
    vpu: bool = false,
    /// Lower the IR `.prefetch` hint to a real Zicbop `prefetch.r` instead of dropping it.
    /// Set only when the target model's `features.riscv64.zicbop` is true (see
    /// `selectFunctionForModel`). `Model.prefetches()` gates whether the insertion pass ever
    /// produces a hint to lower in the first place.
    zicbop: bool = false,
    /// Lower f16 natively via the Zfh half-precision instructions (an f16 held natively in a float
    /// register) instead of the default software emulation (an f16 held as its f32 widening with a
    /// per-boundary inline convert). Set only when the target model's `features.riscv64.zfh` is
    /// true (see `selectFunctionForModel`). Every non-model caller passes `.{}` (zfh = false), so
    /// the emulation path is unchanged and byte-identical.
    zfh: bool = false,
    /// Fuse a compare into its consumer branch. riscv64's `beq`/`bne`/`blt`/... already compare-
    /// and-branch in one instruction with no extension, so true by default. Gates
    /// `fusesIntoNextIf` (see its doc comment). False falls back to materializing the boolean
    /// with `slt`/`sltu` then testing it with `bne`, exactly as if the icmp/if pair were never
    /// eligible to fuse.
    fuse_cmp_branch: bool = true,
    /// Fuse an arithmetic op's result-setting form into its consumer branch. riscv64 has no
    /// flags register (unlike aarch64), so this fold has no riscv64 instruction to target: off
    /// unconditionally, even if a model mistakenly declared it.
    fuse_arith_branch: bool = false,
    /// Fuse a shift into a following add using Zba or XTheadBa.
    fuse_shift_add: bool = false,
    /// Fuse a high/low address-pair computation (auipc+addi) into one microarch-recognized
    /// macro-op. Microarch-specific, so off unless the model declares it. The `.global_addr` arm
    /// already emits the `auipc`/`addi` pair back-to-back by construction (there is no separate
    /// transform to gate), so this flag's only reader is an adjacency `std.debug.assert` in that
    /// arm: a forward regression guard proving the invariant the macro-op fusion depends on holds,
    /// not a byte-changing fold. False (or true) never changes emission.
    fuse_addr_hi_lo: bool = false,
    /// `.soft` keeps every float as integer bits and calls the `ir.softfloat` routines, so the
    /// code has no F, D or V instruction and passes floats in integer registers (lp64). The
    /// caller links the routines in, as `link.compileModule` does.
    floats: ir.softfloat.Floats = .hard,
    /// Lower vector values to RVV. When false, a function with a vector value returns
    /// `error.Unsupported`, so the code has no V instruction. `vpu` puts vectors on the VPU
    /// instead, so this flag has no effect when `vpu` is set.
    vectors: bool = true,
    /// Register width in bits, 64 or 32. At 32 the code is RV32IM for the ilp32 ABI, integers only,
    /// and `compileFunction` refuses what `refuseRv32` lists.
    xlen: u7 = 64,
    /// The target has multiply and divide. Models with `rv64` keep it true, whatever their `m` bit says.
    mul: bool = true,
    /// The instruction stream may carry Tenstorrent words.
    ttinsn: bool = false,
};

// RV64 adds can write over a dying source. For an FMA, prefer the addend
// over the product so a loop can preserve the accumulator's register.
fn loopUpdateSource(_: *const anyopaque, func: *const Function, value: Value) ?Value {
    const def = func.definingInst(value) orelse return null;
    switch (func.opcode(def)) {
        .load => |load| return if (func.types.type_kind(func.valueType(value)) == .ptr) load.ptr else null,
        .convert => |cv| {
            const ty = func.types.type_kind(func.valueType(value));
            return if (ty == .int and ty.int.bits > 32 and isSignedWordLoad(func, cv.value)) cv.value else null;
        },
        .arith_imm => |a| return if (a.op == .add) a.lhs else null,
        .arith => |a| {
            const ty = func.types.type_kind(func.valueType(value));
            if (ty == .int and (a.op == .add or a.op == .bit_xor)) {
                // Prefer integer accumulators in dot products and add/XOR
                // reductions, where reusing the register removes a latch copy.
                const accumulator = if (func.definingInst(a.lhs) == null) a.lhs else a.rhs;
                if (func.definingInst(accumulator) != null) {
                    if (a.op == .add and ty.int.bits == 32) {
                        const lhs = func.opcode(func.definingInst(a.lhs).?);
                        const rhs = func.opcode(func.definingInst(a.rhs).?);
                        if (lhs == .load and rhs == .arith and rhs.arith.op == .mul) return a.lhs;
                        if (rhs == .load and lhs == .arith and lhs.arith.op == .mul) return a.rhs;
                    }
                    // Overwrite the last bitwise intermediate when the
                    // accumulator's old register has already been reused.
                    const bitwise: @TypeOf(a.op) = if (a.op == .bit_xor) .bit_or else .bit_and;
                    for ([_]Value{ a.lhs, a.rhs }) |operand| {
                        const def_inst = func.definingInst(operand) orelse continue;
                        switch (func.opcode(def_inst)) {
                            .arith => |producer| if (producer.op == bitwise) return operand,
                            else => {},
                        }
                    }
                    return null;
                }
                const input = if (accumulator == a.lhs) a.rhs else a.lhs;
                const input_def = func.definingInst(input) orelse return null;
                const input_op = func.opcode(input_def);
                if (a.op == .add and input_op == .arith and input_op.arith.op == .add) return input;
                const expected: @TypeOf(a.op) = if (a.op == .add) .mul else .add;
                return if (input_op == .arith and
                    (input_op.arith.op == expected or (a.op == .add and input_op.arith.op == .sub)))
                    accumulator
                else
                    null;
            }
            if (a.op != .add or ty != .float or (ty.float != .f32 and ty.float != .f64)) return null;
            const lhs_def = func.definingInst(a.lhs) orelse return a.lhs;
            const lhs = func.opcode(lhs_def);
            return if (lhs == .arith and lhs.arith.op == .mul) a.rhs else a.lhs;
        },
        else => return null,
    }
}

/// Run the shared Wimmer allocation for `func` (on a throwaway clone, so the caller's function is
/// untouched) and hand its per-value segment lists to `f`. The Wimmer allocation is the production
/// allocator, so the split/re-home test gates measure the same allocator `compileFunction`
/// uses. It runs the two edge splits `compileFunction` runs (the shared numbering assumes them) but
/// skips the address-fold rewrite. That only matters for functions with foldable addresses. The
/// split/re-home test inputs are fold-free single-block arithmetic, and `desc` is built vpu-off,
/// software-f16-off, matching those inputs). A value's `[]wimmer.Segment` is ascending by `from`, and
/// each segment's `loc` is a register (`.reg`) or a spill slot (`.slot`).
fn forEachWimmerSegments(allocator: std.mem.Allocator, func: *const Function, comptime f: fn ([]const wimmer.Segment, *usize) void) Error!usize {
    var work = try func.clone(allocator);
    defer work.deinit();
    try ir.critical_edge.splitCriticalEdges(allocator, &work);
    try splitCriticalEdges(allocator, &work);
    var desc = try riscv64RegDescription(allocator, &work, false, false);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);
    var count: usize = 0;
    var it = walloc.segments.iterator();
    while (it.next()) |e| f(e.value_ptr.*, &count);
    return count;
}

/// Test hook: report how many values the shared Wimmer allocator split (their life spans more than
/// one segment, for example a register prefix plus a spill tail). Zero means no split occurred. The int-spill
/// tests call this to assert a case actually exercises the splitter before checking its results (the
/// production allocator is now Wimmer, so this measures the real path).
pub fn splitCountForTest(allocator: std.mem.Allocator, func: *const Function) Error!usize {
    const count = struct {
        fn f(segs: []const wimmer.Segment, c: *usize) void {
            if (segs.len > 1) c.* += 1;
        }
    };
    return forEachWimmerSegments(allocator, func, count.f);
}

/// Test hook: report how many values the shared Wimmer allocator re-homed, a value whose segment list
/// holds a register (`.reg`) segment after a spill (`.slot`) segment (spilled, then brought back into a
/// register for its remaining tail uses). A plain tail-split produces `.reg` then `.slot`, so only a
/// re-home puts a `.reg` after a `.slot`. Exists so an execution test can prove a reload-into-register
/// actually fired, not merely that a value was spilled.
pub fn debugReHomeCount(allocator: std.mem.Allocator, func: *const Function) Error!u32 {
    const count = struct {
        fn f(segs: []const wimmer.Segment, c: *usize) void {
            var saw_slot = false;
            for (segs) |s| switch (s.loc) {
                .slot => saw_slot = true,
                .reg => if (saw_slot) {
                    c.* += 1;
                },
            };
        }
    };
    return @intCast(try forEachWimmerSegments(allocator, func, count.f));
}

/// Select RISC-V machine words for a function (wrapper over `compileFunction`
/// that drops the relocations). The caller owns the returned slice.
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
/// (loop-header alignment), `vpu()` (whether to lower vectorized f32 arithmetic to the CORE-ET
/// VPU packed-single unit instead of RVV, only et-soc sets this), and `features.riscv64.zicbop`
/// (whether to lower the IR `.prefetch` hint to a real Zicbop `prefetch.r` instead of dropping
/// it, only river-rc1.f/.ma set this, see registry.zig), and `fuse_cmp_branch` (whether the
/// compare-into-branch fold runs). An inert model (fetch_align 0, vpu false, zicbop false,
/// fuse_cmp_branch true - the no-extension-required default) makes this byte-identical to
/// `selectFunction`. Builds the full `ModelCaps` and calls `compileFunction` directly rather than
/// through `selectFunctionAligned`, since that narrower entry point only ever carries
/// `fetch_align`.
pub fn selectFunctionForModel(allocator: std.mem.Allocator, func: *const Function, model: *const mm.Model) Error![]u32 {
    // Passing a foreign-arch model here is a caller bug, not a runtime fault.
    std.debug.assert(model.arch == .riscv64);
    const compiled = try compileFunction(allocator, func, capsForModel(model));
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// The `ModelCaps` `selectFunctionForModel` builds for `model`. Split out so the model-to-caps
/// mapping is unit-testable without compiling a whole function. Asserts `model.arch == .riscv64`,
/// same as the caller above.
pub fn capsForModel(model: *const mm.Model) ModelCaps {
    std.debug.assert(model.arch == .riscv64);
    return .{
        .tune_c906 = model.tag == .@"thead-c906",
        .xtheadba = model.features.riscv64.xtheadba,
        .xtheadmac = model.features.riscv64.xtheadmac,
        .fetch_align = model.fetch_align,
        .vpu = model.vpu(),
        .zicbop = model.arch == .riscv64 and model.features.riscv64.zicbop,
        .zfh = model.arch == .riscv64 and model.features.riscv64.zfh,
        .fuse_cmp_branch = model.fuses(.cmp_branch),
        // riscv64 has no flags register, so no fold will ever target a fused arith-branch here:
        // keep this false unconditionally even if a model wrongly declared the fusion.
        .fuse_arith_branch = false,
        // Belt-and-suspenders with model.zig's validate rule: shift_add needs Zba or XTheadBa.
        .fuse_shift_add = model.fuses(.shift_add) and (model.features.riscv64.zba or model.features.riscv64.xtheadba),
        .fuse_addr_hi_lo = model.fuses(.addr_hi_lo),
        .vectors = model.features.riscv64.v,
        .xlen = if (model.features.riscv64.rv64) 64 else 32,
        .mul = model.features.riscv64.rv64 or model.features.riscv64.m,
        .ttinsn = model.features.riscv64.ttinsn,
    };
}

fn fitsWord(c: i64) bool {
    return c >= std.math.minInt(i32) and c <= std.math.maxInt(u32);
}

fn mulClass(op: ir.function.BinOp) bool {
    return switch (op) {
        .mul, .div, .rem, .mulh => true,
        .add, .sub, .bit_and, .bit_or, .bit_xor, .shl, .shr => false,
    };
}

/// Refuses what a 32 bit target cannot lower. Every opcode has its own arm.
fn refuseRv32(func: *const Function, caps: ModelCaps) Error!void {
    if (func.is_variadic or func.sret) return error.Unsupported;
    if (caps.tune_c906 or caps.xtheadba or caps.xtheadmac or caps.vpu or caps.zfh) return error.Unsupported;
    for (0..func.valueCount()) |i| {
        const value: ir.function.Value = @fromBackingInt(@intCast(i));
        switch (func.types.type_kind(func.valueType(value))) {
            .bool, .ptr => {},
            .int => |int| if (int.bits > 32) return error.Unsupported,
            .float, .vector, .@"struct", .array, .slice => return error.Unsupported,
        }
    }
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .iconst => |c| if (!fitsWord(c)) return error.Unsupported,
            .arith => |a| if (!caps.mul and mulClass(a.op)) return error.Unsupported,
            .arith_imm => |a| if ((!caps.mul and mulClass(a.op)) or !fitsWord(a.imm)) return error.Unsupported,
            .call => |c| if (c.is_variadic or c.sret or c.ret_regs != 0) return error.Unsupported,
            .call_indirect => |c| if (c.is_variadic or c.sret or c.ret_regs != 0) return error.Unsupported,
            .icmp, .select, .convert, .unary, .alloca, .global_addr, .load, .store, .prefetch, .@"if" => {},
            .fconst,
            .fconst128,
            .struct_new,
            .extract,
            .decode_low_float,
            .encode_low_float,
            .dequantize_nvfp4,
            .quantize_nvfp4,
            .va_start,
            .va_arg,
            .va_end,
            .dot,
            .reduce,
            .splat,
            .matmul,
            .barrier,
            .atomic_rmw,
            => return error.Unsupported,
        };
    }
}

test "capsForModel reads river-rc1.ma's fusion table: cmp/shift/addr_hi_lo on, arith off" {
    const caps = capsForModel(mm.modelFor(.@"river-rc1.ma"));
    try std.testing.expect(caps.fuse_cmp_branch);
    try std.testing.expect(!caps.fuse_arith_branch);
    try std.testing.expect(caps.fuse_shift_add);
    try std.testing.expect(caps.fuse_addr_hi_lo);
}

test "capsForModel withholds shift_add for et-soc: cmp on, shift/addr off (no Zba)" {
    const caps = capsForModel(mm.modelFor(.@"et-soc"));
    try std.testing.expect(caps.fuse_cmp_branch);
    try std.testing.expect(!caps.fuse_arith_branch);
    try std.testing.expect(!caps.fuse_shift_add);
    try std.testing.expect(!caps.fuse_addr_hi_lo);
}

/// Compiled code plus its source-line table (from the `debug.line` IR attributes), for DWARF.
pub const CodeWithLines = struct { code: []u32, lines: []LineEntry };

/// Like `selectFunction`, but also returns the source-line table. Caller owns both slices.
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

/// Number of nop words to insert so a block starting at `words` (current code length in
/// 4-byte words) lands on a `fetch_align`-byte boundary. Zero when fetch_align is at most
/// one word (already aligned) or the block is already on a boundary.
fn alignPadWords(words: usize, fetch_align: u16) usize {
    if (fetch_align <= 4) return 0;
    const per: usize = fetch_align / 4; // words per alignment boundary
    const rem = words % per;
    return if (rem == 0) 0 else per - rem;
}

/// Compile a function to machine words and call relocations. `fetch_align` is the microarch
/// model's fetch granularity in bytes (0 disables loop-header alignment, the behavior of every
/// existing caller). When greater than one instruction word, each loop-header block is padded
/// with nops up to a `fetch_align` boundary before its code is emitted, so a hot loop's fetch
/// groups pack efficiently. This is purely a placement hint: the padding falls straight through
/// into the header and every branch fixup is patched from `block_start` (recorded after padding),
/// so it can never change what the function computes. Note: the riscv64 pipeline may later
/// compress instructions (RVC), which shifts byte offsets and makes this alignment approximate
/// rather than exact, but still never incorrect.
///
/// `caps.vpu` selects the et-soc CORE-ET packed-single VPU lowering for vectorized f32 arithmetic
/// (8-lane, `f16..f31` disjoint from the vpu-mode scalar float pool) instead of the default RVV
/// lowering (4-lane, `v1..v27`). False (the RVV path, the behavior of every existing caller) is
/// byte-identical to before this parameter existed. Only a caller that explicitly asks for `vpu`
/// (today, only `selectFunctionForModel` under an et-soc model) reaches the new path. The VPU
/// path is encoding-validated against the CORE-ET RTL masks (see encode.zig) and IR-verified, but
/// unlike RVV it is never executed here: no emulator decodes these custom opcodes.
///
/// `caps.zicbop` lowers the IR `.prefetch` hint to a real Zicbop `prefetch.r` instead of dropping
/// it (see the `.prefetch` case below). False (drop the hint, the behavior of every existing
/// caller) is byte-identical to before this capability existed. Only `selectFunctionForModel`
/// under a model with `features.riscv64.zicbop` set reaches the new path. `prefetch.r` is
/// ORI-shaped (see encode.zig), so unlike the VPU path this one is execution-validated: it
/// decodes as a harmless no-op on any qemu-riscv64 host, Zicbop or not.
fn reloadedAt(alloc: *const Allocation, value: Value, pos: usize) bool {
    for (alloc.actions.items) |action| {
        if (action.at == pos and action.value == value and action.kind == .reload) return true;
    }
    return false;
}

fn intHasSlot(alloc: *const Allocation, value: Value) bool {
    if (alloc.int_spill.contains(value)) return true;
    if (alloc.segments.get(value)) |segments| for (segments) |segment| switch (segment.loc) {
        .slot => return true,
        .reg => {},
    };
    return false;
}

fn floatHasSlot(alloc: *const Allocation, value: Value) bool {
    if (alloc.float_spill.contains(value)) return true;
    if (alloc.float_segments.get(value)) |segments| for (segments) |segment| switch (segment.loc) {
        .slot => return true,
        .reg => {},
    };
    return false;
}

fn intSpilledAtUse(alloc: *const Allocation, value: Value, pos: usize) bool {
    return switch (intLocationAt(alloc, value, pos)) {
        .slot => true,
        .reg => reloadedAt(alloc, value, pos),
    };
}

fn floatSpilledAtUse(alloc: *const Allocation, value: Value, pos: usize) bool {
    return switch (floatLocationAt(alloc, value, pos)) {
        .slot => true,
        .reg => reloadedAt(alloc, value, pos),
    };
}

fn collectLowFloatSpillEvidence(func: *const Function, alloc: *const Allocation, evidence: *LowFloatSpillEvidence) void {
    evidence.int_spill_count = alloc.spill_count;
    evidence.float_spill_count = alloc.float_spill_count;
    evidence.split_action_count = @intCast(alloc.actions.items.len);
    var select_cond_spilled = false;
    var select_then_spilled = false;
    var select_else_spilled = false;
    var select_result_spilled = false;
    var pos: usize = 0;
    for (0..func.blockCount()) |bi| {
        const insts = func.blockInsts(@fromBackingInt(@intCast(bi)));
        for (insts, 0..) |inst, index| {
            const inst_pos = pos + 1 + index;
            const result = func.instResult(inst);
            switch (func.opcode(inst)) {
                .select => |select| if (result) |value| {
                    select_cond_spilled = select_cond_spilled or intSpilledAtUse(alloc, select.cond, inst_pos);
                    select_then_spilled = select_then_spilled or intSpilledAtUse(alloc, select.then, inst_pos);
                    select_else_spilled = select_else_spilled or intSpilledAtUse(alloc, select.@"else", inst_pos);
                    select_result_spilled = select_result_spilled or intHasSlot(alloc, value);
                },
                .unary => |unary| if (unary.op == .reinterpret) if (result) |value| {
                    const source_float = isFloat(func, func.valueType(unary.value));
                    const result_float = isFloat(func, func.valueType(value));
                    if (!source_float and result_float and
                        intSpilledAtUse(alloc, unary.value, inst_pos) and floatHasSlot(alloc, value)) evidence.u32_to_f32_source_and_result = true;
                    if (source_float and !result_float and
                        floatSpilledAtUse(alloc, unary.value, inst_pos) and intHasSlot(alloc, value)) evidence.f32_to_u32_source_and_result = true;
                },
                else => {},
            }
        }
        pos += insts.len + 2;
    }
    // A fresh SSA definition receives a register at its defining position; a "spilled result" is
    // therefore evidenced by the subsequent slot segment/store action, while operands are proved
    // spilled at the use itself (direct slot or a same-position reload action).
    evidence.select_condition_spilled_at_use = select_cond_spilled;
    evidence.select_then_spilled_at_use = select_then_spilled;
    evidence.select_else_spilled_at_use = select_else_spilled;
    evidence.select_result_has_slot = select_result_spilled;
    evidence.select_operands_and_result = select_cond_spilled and select_then_spilled and select_else_spilled and select_result_spilled;
}

pub const LowFloatSpillEvidence = struct {
    select_operands_and_result: bool = false,
    select_condition_spilled_at_use: bool = false,
    select_then_spilled_at_use: bool = false,
    select_else_spilled_at_use: bool = false,
    select_result_has_slot: bool = false,
    u32_to_f32_source_and_result: bool = false,
    f32_to_u32_source_and_result: bool = false,
    int_spill_count: u32 = 0,
    float_spill_count: u32 = 0,
    split_action_count: u32 = 0,
};

pub fn compileFunctionWithLowFloatSpillEvidence(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, evidence: *LowFloatSpillEvidence) Error!Compiled {
    evidence.* = .{};
    return compileFunctionInternal(allocator, func, caps, evidence);
}

pub fn compileFunction(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps) Error!Compiled {
    return compileFunctionInternal(allocator, func, caps, null);
}

fn hasCalls(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .call, .call_indirect => return true,
            else => {},
        };
    }
    return false;
}

/// Whether a call argument, a call result or a returned value of `func` is a vector. This backend
/// does not lower the lp64d convention for those, so the compile fails closed.
fn movesVectorThroughCallOrRet(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            const args = switch (func.opcode(inst)) {
                .call => |cl| func.valueList(cl.args),
                .call_indirect => |cl| func.valueList(cl.args),
                else => continue,
            };
            for (args) |a| if (isVector(func, func.valueType(a))) return true;
            if (func.instResult(inst)) |r| if (isVector(func, func.valueType(r))) return true;
        }
        if (func.terminator(block)) |term| switch (term) {
            .ret => |rv| for (rv.values[0..rv.count]) |v| {
                if (isVector(func, func.valueType(v))) return true;
            },
            else => {},
        };
    }
    return false;
}

fn usesVector(func: *const Function) bool {
    for (0..func.valueCount()) |i| {
        const value: Value = @fromBackingInt(@intCast(i));
        if (isVector(func, func.valueType(value))) return true;
    }
    return false;
}

fn compileFunctionInternal(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, spill_evidence: ?*LowFloatSpillEvidence) Error!Compiled {
    if (caps.xlen == 32) try refuseRv32(func, caps);
    // f16 lowering has two modes (see `ModelCaps.zfh`). Software emulation (no Zfh, the default):
    // an f16 is held as its f32 widening in a float register and every boundary rounds via the
    // inline convert routines (`emitHalfToFloat`/`emitFloatToHalf`). Those routines need dedicated
    // scratch GPRs, so the allocator reserves x28..x31 out of the integer temp pool (see
    // `temp_regs_f16`). Native (Zfh): an f16 is held natively in a float register and every op is a
    // real half instruction, so no integer scratch is needed and the reservation is skipped, keeping
    // native allocation closer to a normal function. Only the software path drives the reservation,
    // so `reserve_f16_scratch` gates on `!zfh`. A non-f16 function (or a native one) keeps the full
    // integer pool, byte-identical to before f16 support.
    const uses_f16 = ir.function.functionUsesF16(func);
    const reserve_f16_scratch = uses_f16 and !caps.zfh;
    // No f128 codegen: riscv64 has no 128-bit float instruction.
    // Only scalar f16 is handled. f16 nested in a vector/aggregate would fall through to the
    // raw-vector path and miscompile the half lanes, so reject that composite case cleanly.
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;
    if (movesVectorThroughCallOrRet(func)) return error.Unsupported;

    // Production register allocator: the shared Wimmer-Franz linear-scan-on-SSA allocator. There is
    // no fallback to the retired native linear scan
    // (`allocateRegisters`, removed). This is exactly `compileFunctionWimmerRiscvFold`'s pipeline
    // (splitCriticalEdges twice, then addrfold.analyze, applyFoldRewriteRiscv, riscv64RegDescription,
    // wimmer.allocate, translateAllocation, emitFromAllocation), but run on an independently owned
    // deep `clone` so the public `*const Function` entry points never touch a caller's function (a
    // caller may reuse or share its function across backends). The real `caps` and the real `fold`
    // analysis thread to emission (unlike the differential entries' inert-caps, empty-fold compile).
    //
    // The Wimmer pipeline mutates the function (both split passes append forwarding blocks and retarget
    // if-edges, and `applyFoldRewriteRiscv` repoints folded pointers and drops the dead adds), so this
    // works on the clone and leaves the caller's function byte-for-byte pristine. This keeps every public
    // `*const` signature unchanged.
    var work = try func.clone(allocator);
    defer work.deinit();

    _ = try ir.expand.expandNvFp4(allocator, &work);
    _ = try ir.expand.expandLowFloat(allocator, &work);
    // riscv64 lowers `dot` and `extract`/`struct_new` natively (the V/VPU vector paths above),
    // but not `reduce`/`splat` themselves: only aarch64 gets a native lowering for those, so
    // every other backend runs this shared expansion before isel.
    _ = try ir.expand.expandVectorLanes(allocator, &work);

    // Soft floats leave no float value, so the f128 pass below then finds nothing.
    switch (caps.floats) {
        .hard => {},
        .soft => {
            if (caps.vpu or caps.zfh) return error.Unsupported;
            try ir.softfloat.lower(allocator, &work);
        },
    }

    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls on the clone,
    // before any numbering or edge splitting, so the call clobbers and the f128 GPR-pair argument
    // placement are visible to the allocator. f128 data movement stays native and is emitted below.
    // `rebindSymbolName` re-points the soft-fp reloc names (added to the clone, whose storage frees on
    // return) to `ir.softfp.staticName`'s static literals.
    _ = try ir.softfp.lower(allocator, &work);

    // Every RVV instruction comes from a class 2 value, so no vector value means no RVV.
    if (!caps.vectors and !caps.vpu and usesVector(&work)) return error.Unsupported;

    // Split edges first, before any numbering is built. Two passes, exactly as the differential entries
    // do: `ir.critical_edge` splits every genuinely critical edge (giving the resolver a block for its
    // shuffle), then this backend's own `splitCriticalEdges` splits every remaining if-edge that still
    // carries args into a jump landing block (the riscv64 `.@"if"` emission only branches, it cannot
    // host an edge move, so every block-param move must land on a jump edge).
    try ir.critical_edge.splitCriticalEdges(allocator, &work);
    try splitCriticalEdges(allocator, &work);
    // Edge splitting appends jump blocks. Lay them out before numbering so
    // the emitter can fold their jumps into the hot path's fall-throughs.
    if (caps.tune_c906) _ = try layout(allocator, &work, null);

    // Reachability from the entry (block 0), and neutralization of every unreachable block, both now live
    // in the shared `ir.reachable.neutralizeUnreachable`. An orphaned unreachable nest (for example a
    // matmul-recognized loop the IR cannot delete) still holds instructions that use values defined in
    // reachable blocks, and `buildIntervals` (wimmer.zig) walks all blocks, so such a value would get a
    // first live range built entirely from the dead nest, one that does not contain its def in the
    // reachable entry, tripping the allocator's SSA "def lies in the earliest range" assert. Emptying
    // every unreachable block's params, instructions, and terminator removes the spurious uses, turning
    // that value into a harmless dead def ([def, def+1)) instead of a cross-region range. Each dead block
    // is kept physically present (its index and enum handle stay stable) so branch and reloc targets,
    // which reference blocks by handle, are undisturbed. The matmul op itself lives in a reachable block,
    // so it is never neutralized.
    //
    // `emitFromAllocation` still skips these now-empty blocks in emission while accounting for their
    // positions, so the all-block Wimmer numbering stays in lockstep with the post-neutralize `work` (see
    // the dead-block arm there). This does not require all-reachable, unlike the differential entries, so
    // the reachability-aware isel path (the matmul enabler) keeps working.
    const reachable = try ir.reachable.neutralizeUnreachable(allocator, &work);
    defer allocator.free(reachable);
    if (caps.floats == .hard and !caps.vpu) try rematerializeFloatConstants(allocator, &work, reachable);

    // Address-mode folding is a pre-allocation IR rewrite, so it is sound under the fold-agnostic shared
    // Wimmer allocator (which reads only the actual IR operands). `analyze` recognizes each foldable
    // `p = arith_imm.add(base, imm)` followed by `load/store(p)`. `applyFoldRewriteRiscv` then repoints
    // each folded mem op's `ptr` to `base` and drops the dead adds in the clone, so the allocator keeps
    // `base` live to the load/store. The same analysis threads into emission via `fold`: `folds` is
    // keyed by the surviving mem inst, so `baseOf`/`offOf` stay consistent with the rewritten IR. A
    // function with nothing foldable yields an empty analysis, keeping its output byte-identical.
    var fold = try addrfold.analyze(allocator, &work, {}, riscv64FoldOffset);
    defer fold.deinit(allocator);
    applyFoldRewriteRiscv(&work, &fold);
    try dropDeadCode(allocator, &work);

    // Leaf functions can reuse the incoming argument registers after their
    // values die. Prefer them for compressed operations and fewer saves.
    const leaf = !hasCalls(&work);
    const reuse_args = caps.tune_c906 and leaf;
    const float_args = leaf and !caps.vpu and !functionHasMatmul(&work);
    var desc = try regDescription(allocator, &work, caps.vpu, reserve_f16_scratch, reuse_args, float_args);
    defer desc.deinit(allocator);
    desc.coalesce_block_params = caps.tune_c906;
    desc.destructive_holes = caps.tune_c906;
    if (caps.tune_c906) desc.destructiveSource = loopUpdateSource;
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);

    var alloc = try translateAllocation(allocator, &work, caps.vpu, &walloc);
    alloc.xlen = caps.xlen;
    defer alloc.deinit(allocator);

    if (spill_evidence) |evidence| collectLowFloatSpillEvidence(&work, &alloc, evidence);

    // The moves of an if-edge go at the head of its successor. Reject an edge where that is wrong.
    if (edgeMoveOnIfEdge(&work, &alloc)) return error.Unsupported;

    var compiled = try emitFromAllocation(allocator, &work, caps, uses_f16, reachable, &alloc, &fold);
    errdefer compiled.deinit(allocator);

    // Every `Reloc.symbol` is a borrowed slice into the emitting function's symbol storage, and the
    // contract is that those names outlive `Compiled` (the caller's function does). Emission borrowed
    // them from the clone, whose storage `work.deinit` frees on return, so this re-points each name to
    // the original `func`'s identical, longer-lived symbol string (the clone re-interned symbols 1:1, so
    // the same name exists there). A `pcrel_lo12` reloc borrows nothing (its `symbol` is the empty
    // sentinel, its target is the local `auipc` at `pair`), so it is skipped.
    for (compiled.relocs) |*r| {
        if (r.symbol.len == 0) continue;
        r.symbol = rebindSymbolName(func, r.symbol);
    }
    return compiled;
}

/// The `func`-owned symbol string equal to `name`. Every emitted relocation names a callee or global
/// the function interned (a `call`/`global_addr`'s `symbol` indexes `func`'s symbol table), so a match
/// normally exists there. A soft-fp libcall symbol (`__addtf3`, ...) or a soft-float routine symbol
/// (`__vulcan_addsf3`, ...) is added to the CLONE by `softfp.lower` or `softfloat.lower`, not the
/// caller's `func`, so it has no match here: it is one of the static string literals, which outlive
/// every `Compiled`, so fall back to that literal. Any other miss is a codegen bug, not a runtime
/// condition.
fn rebindSymbolName(func: *const Function, name: []const u8) []const u8 {
    var i: u32 = 0;
    while (i < func.symbolCount()) : (i += 1) {
        const s = func.symbolName(i);
        if (std.mem.eql(u8, s, name)) return s;
    }
    return ir.softfp.staticName(name) orelse unreachable;
}

/// Emit machine code from a finished `Allocation` (the second half of `compileFunction`, split out
/// so the shared Wimmer allocator can drive the same battle-tested emission through
/// `compileFunctionWimmerRiscv`). This is a pure extraction of everything after `allocateRegisters`:
/// the frame layout, prologue, the per-block/instruction loop reading each value's location through
/// `intLocationAt`/`floatLocationAt`, the split-boundary action drain, block-edge moves, branch
/// relaxation, and the epilogue. `caps` carries the model seams (`fetch_align`/`vpu`/`zicbop`/`zfh`).
/// `uses_f16` and `reachable` are what `compileFunction` computed. `alloc` is consumed read-only
/// except for the defensive sort of its action list. Byte-identical for every existing caller (the
/// full riscv64 suite proves it).
fn emitFromAllocation(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, uses_f16: bool, reachable: []const bool, alloc: *Allocation, fold: *const addrfold.Analysis) Error!Compiled {
    // x8 (s0) is callee-saved, but the spill and call scratch use it. A function that writes it
    // is emitted again with x8 saved in the frame and restored in the epilogue.
    var compiled = try emitFrame(allocator, func, caps, uses_f16, reachable, alloc, fold, false);
    if (!writesX8(compiled.code)) return compiled;
    compiled.deinit(allocator);
    return emitFrame(allocator, func, caps, uses_f16, reachable, alloc, fold, true);
}

/// Whether a word of `code` can write x8. A word whose kind is not known counts as a write.
fn writesX8(code: []const u32) bool {
    for (code) |word| {
        if ((word >> 7) & 0x1F != 8) continue;
        const funct3 = (word >> 12) & 7;
        switch (word & 0x7F) {
            // Stores, branches, float loads and fused float ops have no integer rd. A fence writes nothing.
            0x23, 0x27, 0x63, 0x07, 0x43, 0x47, 0x4B, 0x4F, 0x0F => {},
            // OP-FP writes an integer rd only for compares, float to int converts, fmv.x and fclass.
            0x53 => switch (word >> 27) {
                0b10100, 0b11000, 0b11100 => return true,
                else => {},
            },
            // OP-V writes an integer rd only for vsetvli and the OPMVV group with funct6 010000.
            0x57 => if (funct3 == 7 or (funct3 == 2 and word >> 26 == 0b010000)) return true,
            else => return true,
        }
    }
    return false;
}

fn emitFrame(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps, uses_f16: bool, reachable: []const bool, alloc: *Allocation, fold: *const addrfold.Analysis, save_x8: bool) Error!Compiled {
    const xlen = caps.xlen;
    const xbytes: usize = xlen / 8;
    const word_only = caps.tune_c906 and try wordOnlyIntegerUses(allocator, func);
    const fetch_align = caps.fetch_align;
    const vpu = caps.vpu;
    const zicbop = caps.zicbop;
    const zfh = caps.zfh;
    // Whether the compare-into-branch fold runs (see `fusesIntoNextIf`). Threaded to both the
    // icmp-skip site and the fused `.@"if"` site below so they agree (the dual-check pair): a
    // model without the fusion falls back to the slt/sltu-then-branch path unchanged.
    const fuse_cmp_branch = caps.fuse_cmp_branch;
    // Whether the Zba sh-add fold runs (see `fusesIntoNextShiftAdd`). Threaded to both the shl-skip
    // site (the `.arith_imm` arm) and the fused emit site (the `.arith` add arm) below so they agree:
    // false by default (no Zba), so both fall back to the plain slli-then-add path unchanged.
    const fuse_shift_add = caps.fuse_shift_add and alloc.actions.items.len == 0;
    // Whether the `.global_addr` arm's adjacency assert runs (see its site below). The auipc+addi
    // pair is emitted back-to-back unconditionally, so this never changes emission either way, it
    // only gates whether the invariant is asserted.
    const fuse_addr_hi_lo = caps.fuse_addr_hi_lo;

    // Split-boundary actions must drain in ascending `at` with each same-position cluster in a
    // hazard-free order. The edge-move-driven (shared Wimmer) allocation already delivers exactly that:
    // `wimmer.allocate` orders every same-position cluster as a parallel move and `translateAllocation`
    // appends the clusters in ascending `at`, so re-sorting here (an unstable sort) would only risk
    // scrambling that resolution. Leave it untouched. The native `allocateRegisters` appends in
    // monotonic `at` order too but does not parallel-move-order a cluster, so it keeps the defensive
    // sort whose comparator breaks `at` ties on kind (a `.reload` before a `.store`: a value reloaded
    // slot->reg and immediately re-spilled reg->slot at one use position must reload first, or the
    // store saves a stale register).
    if (!alloc.edge_move_driven) {
        std.mem.sort(SplitAction, alloc.actions.items, {}, struct {
            fn order(k: @TypeOf(@as(SplitAction, undefined).kind)) u8 {
                return switch (k) {
                    .reload => 0,
                    .move => 1,
                    .store => 2,
                    // The native allocator never produces this kind (Wimmer-only), so its tiebreak
                    // position is a don't-care. Kept last for exhaustiveness.
                    .slot_to_slot => 3,
                };
            }
            fn f(_: void, a: SplitAction, b: SplitAction) bool {
                if (a.at != b.at) return a.at < b.at;
                return order(a.kind) < order(b.kind);
            }
        }.f);
    }

    // The two scalar-float spill scratch registers, chosen per mode (see `float_spill_scratch0`).
    const fspill0: FReg = if (vpu) float_spill_scratch0_vpu else float_spill_scratch0;
    const fspill1: FReg = if (vpu) float_spill_scratch1_vpu else float_spill_scratch1;

    var code: std.ArrayList(u32) = .empty;
    errdefer code.deinit(allocator);
    var relocs: std.ArrayList(Reloc) = .empty;
    errdefer relocs.deinit(allocator);
    var lines: std.ArrayList(LineEntry) = .empty;
    errdefer lines.deinit(allocator);
    var last_line: u32 = 0;

    // Stack frame: lay out an offset for every `alloca` slot. The whole frame is
    // rounded to the 16-byte ABI alignment below.
    var slot_offset: std.AutoHashMapUnmanaged(Value, i12) = .empty;
    defer slot_offset.deinit(allocator);
    var frame: u32 = 0;
    for (0..func.blockCount()) |bi| {
        // An `alloca` reachable only from dead code reserves no frame slot (it is never emitted).
        if (!reachable[bi]) continue;
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            switch (func.opcode(inst)) {
                .alloca => |al| {
                    const size = try typeSize(func, al.elem, xlen);
                    frame = alignUp(frame, size); // natural alignment
                    if (frame > 2047) return error.Unsupported; // large frames: later
                    try slot_offset.put(allocator, func.instResult(inst).?, @intCast(frame));
                    frame += size;
                },
                else => {},
            }
        }
    }
    // Reserve a frame slot for each callee-saved register the allocation used.
    var used_saved: std.ArrayList(struct { reg: Reg, off: i12 }) = .empty;
    defer used_saved.deinit(allocator);
    for (saved_regs) |s| {
        var used = false;
        var it = alloc.int.valueIterator();
        while (it.next()) |r| if (r.* == s) {
            used = true;
            break;
        };
        // A split value is removed from `alloc.int`, its register handed to the taker (usually still
        // seen above). But a callee-saved register held only by a split prefix segment must still be
        // preserved, so scan the segments too when the direct scan came up empty.
        if (!used) {
            var sit = alloc.segments.valueIterator();
            outer: while (sit.next()) |segs| {
                for (segs.*) |seg| switch (seg.loc) {
                    .reg => |rr| if (rr == s) {
                        used = true;
                        break :outer;
                    },
                    .slot => {},
                };
            }
        }
        if (used) {
            frame = alignUp(frame, 8);
            if (frame > 2047) return error.Unsupported;
            try used_saved.append(allocator, .{ .reg = s, .off = @intCast(frame) });
            frame += 8;
        }
    }
    if (save_x8) {
        frame = alignUp(frame, 8);
        if (frame > 2047) return error.Unsupported;
        try used_saved.append(allocator, .{ .reg = .x8, .off = @intCast(frame) });
        frame += 8;
    }

    // ...and a slot for each callee-saved float register used.
    var used_float_saved: std.ArrayList(struct { reg: FReg, off: i12 }) = .empty;
    defer used_float_saved.deinit(allocator);
    for (float_saved_regs) |s| {
        var used = false;
        var it = alloc.float.valueIterator();
        while (it.next()) |r| if (r.* == s) {
            used = true;
            break;
        };
        // A split float value is not in `alloc.float`. A callee-saved float register held only by a
        // split prefix segment must still be preserved, so scan `float_segments` too (empty on the
        // default path, so this loop finds nothing and the frame is byte-identical there).
        if (!used) {
            var sit = alloc.float_segments.valueIterator();
            outer: while (sit.next()) |segs| {
                for (segs.*) |seg| switch (seg.loc) {
                    .reg => |rr| if (rr == s) {
                        used = true;
                        break :outer;
                    },
                    .slot => {},
                };
            }
        }
        if (used) {
            frame = alignUp(frame, 8);
            if (frame > 2047) return error.Unsupported;
            try used_float_saved.append(allocator, .{ .reg = s, .off = @intCast(frame) });
            frame += 8;
        }
    }
    // vpu mode borrows f8/f9 (fs0/fs1, callee-saved) as the float spill scratch registers. A vpu
    // function that actually spills a scalar float clobbers them, so preserve the pair in the frame
    // exactly like any other used callee-saved float. Non-vpu mode uses caller-saved f30/f31 as
    // scratch, so it needs no such slot.
    if (vpu and alloc.float_spill_count != 0) {
        for ([_]FReg{ float_spill_scratch0_vpu, float_spill_scratch1_vpu }) |s| {
            frame = alignUp(frame, 8);
            if (frame > 2047) return error.Unsupported;
            try used_float_saved.append(allocator, .{ .reg = s, .off = @intCast(frame) });
            frame += 8;
        }
    }

    // A non-leaf function (one that makes a call) must preserve ra across the
    // call, which clobbers it, so this reserves a frame slot for ra. An indirect
    // `call_indirect` clobbers ra via `jalr` exactly like a direct `call`'s `jal` does, so it
    // must force the same save/restore. This scan once checked only `func.opcode(inst) == .call`,
    // which silently left a `call_indirect`-only (no direct `call` at all) function
    // leaf-classified, clobbering its own caller's return address with no save/restore at all.
    var non_leaf = false;
    for (0..func.blockCount()) |bi| {
        // A `call`/`call_indirect` that lives only in dead code is never emitted, so it never
        // clobbers ra and does not force a save slot. (With all blocks reachable this is
        // exactly the old scan.)
        if (!reachable[bi]) continue;
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (func.opcode(inst) == .call or func.opcode(inst) == .call_indirect) {
                non_leaf = true;
                break;
            }
        }
        if (non_leaf) break;
    }
    var ra_off: i12 = 0;
    if (non_leaf) {
        frame = alignUp(frame, 8);
        if (frame > 2047) return error.Unsupported;
        ra_off = @intCast(frame);
        frame += 8;
    }

    // Spill slots: one 8-byte doubleword per spilled integer value.
    frame = alignUp(frame, 8);
    const spill_base: u32 = frame;
    frame += alloc.spill_count * 8;
    // Float spill slots: one 8-byte doubleword per spilled scalar float (an f32 uses the low 4
    // bytes, an f64 the whole slot), 8-aligned. `alloc.float_spill_count` is 0 for any function that
    // never runs out of float registers, so this reserves nothing (and adds no alignment padding)
    // in the common case: byte-identical to before this field existed.
    frame = alignUp(frame, 8);
    const float_spill_base: u32 = frame;
    frame += alloc.float_spill_count * 8;
    // f128 (class 4) spill slots: one 16-byte slot per f128 value, 16-aligned. An f128 has an empty
    // register pool, so every f128 value is spill-resident and gets a slot here. The low 64 bits sit at
    // `+0`, the high 64 at `+8`. `alloc.quad_spill_count` is 0 for any function with no f128 value, so
    // this reserves nothing (and adds no alignment padding) there: byte-identical to before f128.
    frame = alignUp(frame, 16);
    const quad_spill_base: u32 = frame;
    frame += alloc.quad_spill_count * 16;
    // Vector spill slots: one 16-byte (a <4 x f32>) slot per spilled vector, 16-aligned.
    frame = alignUp(frame, 16);
    const vspill_base: u32 = frame;
    frame += alloc.vector_spill_count * 16;
    // VPU vector spill slots: one 32-byte (8 x f32) slot per spilled VPU vector, 32-aligned.
    // `alloc.vpu_vector_spill_count` is always 0 outside vpu mode, so this reserves nothing
    // (and touches no alignment padding) for every non-vpu caller: byte-identical to before
    // this field existed.
    const vpu_vspill_base: u32 = blk: {
        if (alloc.vpu_vector_spill_count == 0) break :blk frame;
        frame = alignUp(frame, 32);
        const base = frame;
        frame += alloc.vpu_vector_spill_count * 32;
        break :blk base;
    };
    // et-soc VPU pack scratch: `struct_new` has no lane-insert VPU instruction (`fbcx.ps`
    // broadcasts one scalar to every lane, it does not insert into one), so packing a vector
    // from distinct scalars goes through this reserved 32-byte slot: 8 scalar `fsw`s at
    // consecutive 4-byte offsets, then one `flw.ps` loads all 8 lanes at once. Reserved
    // unconditionally in vpu mode (a few bytes in a vpu function that happens not to pack is a
    // fair price for a fixed, easy-to-verify offset). Never reserved outside vpu mode.
    var vpu_pack_base: u32 = 0;
    if (vpu) {
        frame = alignUp(frame, 32);
        vpu_pack_base = frame;
        frame += 32;
    }
    // et-soc matmul staging scratch: a real row-major sub-tile whose row pitch (k*4 for A, n*4 for
    // B) is not a multiple of 64 cannot be `tensor_load`ed directly (the load addr/stride are
    // 64-byte granular), so the matmul lowering stages such rows through a 64-byte-aligned buffer
    // with a 64-byte row pitch. Reserve one full 16-line sub-tile (16*64) plus 63 bytes of slack,
    // since sp is only 16-aligned and the stage base is rounded up to 64 at runtime. Reserved only
    // for vpu functions that actually contain a matmul (nothing for every other caller).
    var matmul_stage_base: u32 = 0;
    if (vpu and functionHasMatmul(func)) {
        matmul_stage_base = frame;
        frame += 16 * 64 + 63;
    }
    // et-soc embedded matmul save-area: an embedded matmul is lowered self-contained (it saves every
    // register it clobbers on entry and restores on exit), so it needs a fixed stack area to save
    // into. Layout (all 8-byte slots, see the `.matmul` lowering): the 4 clobbered int scratch temps
    // (x5/x7/x28/x31), the 3 a/b/c holder registers' incoming values (x29/x30/x9), 3 a/b/c pointer
    // transfer slots, then 32 float slots for the worst-case TenC clobber (f0..f31, one f64 slot
    // each). Base is 8-aligned so every `sd`/`fsd` offset is naturally aligned. Reserved only for a
    // function that actually contains an embedded matmul, so every other function is byte-identical.
    var matmul_save_base: u32 = 0;
    if (vpu and functionHasEmbeddedMatmul(func)) {
        matmul_save_base = alignUp(frame, 8);
        frame = matmul_save_base + matmul_save_int_bytes + matmul_save_float_bytes;
    }
    // LP64D variadic register save area (only for a variadic definition): reserve a 64-byte block
    // for a0..a7 (x10..x17) at the top of the frame, immediately below the incoming stack-argument
    // area at sp + frame_size. 64 is 16-aligned, so it does not disturb the alignUp below and the
    // block ends exactly at frame_size. The 8 saved a-reg slots are then contiguous with the incoming
    // stack args above them, so all varargs (register-passed then stack-passed) form one contiguous
    // run of 8-byte slots. A non-variadic function reserves nothing here, so its frame is byte-identical.
    if (func.is_variadic) frame += 64;
    if (frame > 2047) return error.Unsupported;

    const frame_size: i12 = @intCast(alignUp(frame, 16));
    // Base (sp offset) of the variadic a-reg save block: the top 64 bytes of the frame. Zero (and
    // unused) for a non-variadic function.
    const va_save_base: u32 = if (func.is_variadic) @as(u32, @intCast(frame_size)) - 64 else 0;
    // Prologue: open the frame, then preserve ra and the callee-saved registers.
    if (frame_size != 0) try code.append(allocator, encode.addi(.x2, .x2, -frame_size));
    if (non_leaf) try code.append(allocator, sdx(xlen, .x1, .x2, ra_off)); // save ra
    for (used_saved.items) |sv| try code.append(allocator, sdx(xlen, sv.reg, .x2, sv.off));
    // In vpu (et-soc) mode every scalar float is fp32 and the sw-sysemu oracle implements only the
    // 32-bit fsw/flw scalar forms (not the 64-bit fsd/fld doubleword forms, which trap as illegal),
    // so save the callee-saved float pair (f8/f9, the vpu float spill scratch) with fsw. Outside vpu
    // mode a callee-saved float may hold an f64, so the 64-bit fsd is required.
    for (used_float_saved.items) |sv| try code.append(allocator, if (vpu) encode.fsw(sv.reg, .x2, sv.off) else encode.fsd(sv.reg, .x2, sv.off));

    // LP64D variadic register save: spill every integer argument register a0..a7 (x10..x17) into the
    // 64-byte save block BEFORE the argument-homing moves below (which may overwrite a0..a7) and
    // before the body. Anonymous varargs (INCLUDING doubles) arrive in a0..a7 per the LP64D
    // variadic-in-GPR rule, so only the integer registers are spilled (never fa0..fa7). Only a
    // variadic definition reaches here, so a normal prologue is byte-identical.
    if (func.is_variadic) {
        var gi: usize = 0;
        while (gi < 8) : (gi += 1) {
            try code.append(allocator, encode.sd(argReg(gi), .x2, @intCast(va_save_base + gi * 8)));
        }
    }

    // Vector params first: they read a-registers that the moves below can write. The two halves go
    // straight into a 16-byte slot, or into a vector register with SEW=64 (the preamble below sets
    // the 4-lane f32 group again).
    var vector_param_sew64 = false;
    if (func.blockCount() != 0) {
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            const low = alloc.vector_args.get(p) orelse continue;
            const first: VectorLoc = if (alloc.vector_segments.get(p)) |segs|
                segs[0].loc
            else if (alloc.vector.get(p)) |r|
                .{ .reg = r }
            else if (alloc.vector_spill.get(p)) |s|
                .{ .slot = s }
            else
                continue;
            var halves: [2]Reg = undefined;
            for (&halves, [2]Reg{ spill_scratch0, spill_scratch1 }, 0..) |*half, scratch, h| {
                const idx = low + h;
                if (idx < 8) {
                    half.* = argReg(idx);
                } else {
                    try code.append(allocator, encode.ld(scratch, .x2, try incomingStackOffset(frame_size, @intCast(idx - 8))));
                    half.* = scratch;
                }
            }
            switch (first) {
                .reg => |r| {
                    if (!vector_param_sew64) try code.append(allocator, encode.vsetivli(.x0, 2, 0xD8));
                    vector_param_sew64 = true;
                    try code.append(allocator, encode.vmv_v_x(r, halves[0]));
                    try code.append(allocator, encode.vslide1down_vx(r, r, halves[1]));
                },
                .slot => |s| {
                    try code.append(allocator, encode.sd(halves[0], .x2, @intCast(vspill_base + s * 16)));
                    try code.append(allocator, encode.sd(halves[1], .x2, @intCast(vspill_base + s * 16 + 8)));
                },
            }
        }
    }

    // Move any entry parameter homed to a non-argument register (because it
    // outlives a call) out of its incoming argument register. Load stack
    // parameters from the caller's outgoing-argument area.
    //
    // This mirrors a similar gap fixed in the aarch64 backend: a genuinely split entry param's
    // `segments[0]`/`float_segments[0]` is established here from the incoming ABI argument (a register
    // move if the first segment is a register, a store if it is a slot). Nothing else ever establishes
    // it, since (unlike a computed value, whose defining instruction writes straight into its first
    // segment) a param's "definition" is the ABI calling convention. This is checked before
    // `alloc.int`/`alloc.float` (mutually exclusive: `translateAllocation` puts a value in exactly one
    // of segments/reg/slot maps).
    // A whole-life param the allocator spilled straight to a slot (the native
    // path never produces this for an int param, but the shared allocator can) stores the incoming
    // argument straight into it, exactly as the float arm already did for its own whole-spill case.
    if (func.blockCount() != 0) {
        var ia: usize = 0;
        var fa: usize = 0;
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            if (alloc.vector_args.get(p)) |low| {
                ia = low + 2;
                continue;
            }
            if (isQuad(func, func.valueType(p))) {
                // An f128 param arrives in an integer a-register PAIR (2xXLEN): the low 64 bits in
                // argReg(ia), the high 64 in argReg(ia+1). Store both into the param's 16-byte class-4
                // slot, then advance the integer ABI counter by two. The one-register split (ia == 7:
                // low in a7, high on the incoming stack) and the all-stack case (ia >= 8) are not
                // modeled, so fail closed rather than read a nonexistent a-register.
                if (ia & 1 != 0) ia += 1; // lp64d: a 2xXLEN arg uses an even-aligned register pair
                if (ia + 1 >= 8) return error.Unsupported;
                const off_lo = quadSlotOff(alloc, quad_spill_base, p);
                const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                try code.append(allocator, encode.sd(argReg(ia), .x2, off_lo));
                try code.append(allocator, encode.sd(argReg(ia + 1), .x2, off_hi));
                ia += 2;
                continue;
            }
            if (isFloat(func, func.valueType(p)) and fa >= 8) {
                // The integer convention: the bit pattern in an a-register, or a stack slot.
                const d64 = is64Float(func, func.valueType(p));
                const home: ?FReg = if (alloc.float_segments.get(p)) |segs| switch (segs[0].loc) {
                    .reg => |r| r,
                    .slot => null,
                } else alloc.float.get(p);
                const slot_reg = if (ia < 8) argReg(ia) else null;
                if (home) |r| {
                    if (slot_reg) |gpr| {
                        try code.append(allocator, if (d64) encode.fmv_d_x(r, gpr) else encode.fmv_w_x(r, gpr));
                    } else {
                        const off = try incomingStackOffset(frame_size, alloc.incoming_stack.get(p).?);
                        try code.append(allocator, if (d64) encode.fld(r, .x2, off) else encode.flw(r, .x2, off));
                    }
                } else {
                    const slot = if (alloc.float_segments.get(p)) |segs| segs[0].loc.slot else alloc.float_spill.get(p).?;
                    const dst_off: i12 = @intCast(float_spill_base + slot * 8);
                    if (slot_reg) |gpr| {
                        try code.append(allocator, if (d64) encode.sd(gpr, .x2, dst_off) else encode.sw(gpr, .x2, dst_off));
                    } else {
                        const off = try incomingStackOffset(frame_size, alloc.incoming_stack.get(p).?);
                        try code.append(allocator, if (d64) encode.fld(fspill0, .x2, off) else encode.flw(fspill0, .x2, off));
                        try code.append(allocator, if (d64) encode.fsd(fspill0, .x2, dst_off) else encode.fsw(fspill0, .x2, dst_off));
                    }
                }
                ia += 1;
                fa += 1;
            } else if (isFloat(func, func.valueType(p))) {
                const arg = fargReg(fa);
                const d64 = is64Float(func, func.valueType(p));
                if (alloc.float_segments.get(p)) |segs| {
                    switch (segs[0].loc) {
                        .reg => |first_reg| {
                            if (first_reg != arg) try code.append(allocator, if (d64) encode.fmv_d(first_reg, arg) else encode.fmv_s(first_reg, arg));
                        },
                        .slot => |slot| {
                            const off: i12 = @intCast(float_spill_base + slot * 8);
                            try code.append(allocator, if (d64) encode.fsd(arg, .x2, off) else encode.fsw(arg, .x2, off));
                        },
                    }
                } else if (alloc.float.get(p)) |home| {
                    if (home != arg) try code.append(allocator, if (d64) encode.fmv_d(home, arg) else encode.fmv_s(home, arg));
                } else {
                    // Entry float param spilled (it outlives a call but no callee-saved float reg
                    // was free): store the incoming argument register into its stack slot.
                    try storeFloat(allocator, &code, alloc, float_spill_base, p, 0, d64, arg);
                }
                fa += 1;
            } else if (ia >= 8 and alloc.int.get(p) == null) {
                // A 9th or later int param that the allocator split or spilled: load it from the
                // caller's outgoing argument area into its first location.
                const off = try incomingStackOffset(frame_size, alloc.incoming_stack.get(p).?);
                const first: union(enum) { reg: Reg, slot: u32 } = if (alloc.segments.get(p)) |segs| switch (segs[0].loc) {
                    .reg => |r| .{ .reg = r },
                    .slot => |s| .{ .slot = s },
                } else .{ .slot = alloc.int_spill.get(p).? };
                switch (first) {
                    .reg => |r| try code.append(allocator, encode.ld(r, .x2, off)),
                    .slot => |slot| {
                        try code.append(allocator, encode.ld(spill_scratch0, .x2, off));
                        try code.append(allocator, encode.sd(spill_scratch0, .x2, @intCast(spill_base + slot * 8)));
                    },
                }
                ia += 1;
            } else {
                const arg = argReg(ia);
                if (alloc.segments.get(p)) |segs| {
                    switch (segs[0].loc) {
                        .reg => |first_reg| {
                            if (first_reg != arg) try code.append(allocator, encode.addi(first_reg, arg, 0));
                        },
                        .slot => |slot| {
                            const off: i12 = @intCast(spill_base + slot * 8);
                            try code.append(allocator, sdx(xlen, arg, .x2, off));
                        },
                    }
                } else if (alloc.int.get(p)) |home| {
                    if (alloc.incoming_stack.get(p)) |idx| {
                        // Above this frame, in the caller's outgoing argument area.
                        const off: i12 = @intCast(@as(i32, frame_size) + @as(i32, @intCast(idx)) * @as(i32, @intCast(xbytes)));
                        try code.append(allocator, ldx(xlen, home, .x2, off));
                    } else {
                        if (home != arg) try code.append(allocator, encode.addi(home, arg, 0));
                    }
                } else {
                    // Entry int param spilled straight to a slot (Wimmer-only shape. The native
                    // allocator never spills an int entry param, it bails under pressure instead - see
                    // `allocateRegisters`'s entry-param arm): store the incoming argument into it.
                    const slot = alloc.int_spill.get(p).?;
                    const off: i12 = @intCast(spill_base + slot * 8);
                    try code.append(allocator, sdx(xlen, arg, .x2, off));
                }
                ia += 1;
            }
        }
    }

    // Configure the RVV unit for the fixed 4-lane f32 group. VL and SEW persist as CPU state. A callee
    // can change them, so each call in a vector function sets them again (see `vector_state`).
    // The default path fires this exactly as before (`alloc.vector.count() != 0`, byte-identical). The
    // shared Wimmer path additionally spills/splits vectors (a vector live across a call), so it can
    // hold vectors only in slots or split segments with `vector.count()` zero, yet still emit vle32/
    // vse32 that need VL set - so fire the preamble on those signals too, gated on `edge_move_driven`
    // (the Wimmer-only flag, always false on the default path) to keep default emission byte-identical.
    const vector_state = !vpu and (alloc.vector.count() != 0 or vector_param_sew64 or
        (alloc.edge_move_driven and (alloc.vector_spill_count != 0 or alloc.vector_segments.count() != 0)));
    if (vector_state) try code.append(allocator, encode.vsetivli(.x0, 4, 0xD0));
    // et-soc VPU mask preamble: VPU arithmetic is predicated by an M0..M7 mask register bank
    // rather than a vector length (there is no vtype/VL to configure), so a full-width 8-lane
    // op needs every mask bit set. Write M0 = 0xFF once, up front, analogous to the RVV
    // vsetivli hint above (both persist as CPU/register state for the rest of the function).
    if (vpu and (alloc.vpu_vector.count() != 0 or alloc.vpu_vector_spill_count != 0 or
        (alloc.edge_move_driven and alloc.vpu_segments.count() != 0)))
        try code.append(allocator, encode.mov_m_x(0, .x0, 0xFF));

    const block_start = try allocator.alloc(usize, func.blockCount());
    defer allocator.free(block_start);
    var fixups: std.ArrayList(Fixup) = .empty;
    defer fixups.deinit(allocator);

    // Loop-header alignment (a placement hint only, see the doc comment above): computed once,
    // up front, so the per-block loop below just checks a bit per block.
    var is_loop_header = try allocator.alloc(bool, func.blockCount());
    defer allocator.free(is_loop_header);
    @memset(is_loop_header, false);
    if (fetch_align > 4) {
        var li = try loops.analyze(allocator, func);
        defer li.deinit(allocator);
        for (li.loops) |l| is_loop_header[l.header] = true;
    }

    // `pos` mirrors the allocator's liveness numbering exactly so the location each integer read is
    // resolved at matches the position its allocation was computed for. Per reachable block: the
    // block-parameter row occupies one position, then each instruction one position, then the
    // terminator one position. An unreachable block is skipped without advancing `pos`, matching the
    // allocator. With no splits (segments empty) `pos` is otherwise unobservable, so the per-result
    // assert below is how a threading bug is caught now instead of in a later splitting task.
    var pos: usize = 0;
    var action_cursor: usize = 0;
    for (0..func.blockCount()) |bi| {
        // Emit only reachable blocks, so a dead block produces no code (and no header padding). Its
        // `block_start[bi]` entry is left as-is and is never read: no reachable branch fixup targets
        // an unreachable block (valid SSA), and the relaxation loops below skip it in lockstep.
        //
        // The shared Wimmer allocator (`wimmer.allocate` + `translateAllocation`) numbers every block
        // (`def_pos`/`.at` count params + insts + terminator over all blocks, reachable or not), so to
        // keep emission's `pos` and `action_cursor` in lockstep with that all-block numbering we must
        // still account for a dead block here: advance `pos` over its position span and discard any
        // split actions the allocator recorded inside it (a dead block is never entered, so those
        // moves are pure liveness bookkeeping with no runtime effect). This is what lets a function
        // with an orphaned unreachable nest (for example a matmul-recognized loop the IR cannot delete) lower
        // through this production path: block 0 stays byte-identical, and the dead tail never desyncs a
        // later reachable block. When every block is reachable this branch is never taken, so the two
        // Wimmer differential entries (which require all-reachable) stay byte-identical.
        if (!reachable[bi]) {
            const dead_span = func.blockInsts(@fromBackingInt(@intCast(bi))).len + 2; // param row + insts + terminator
            const dead_end = pos + dead_span - 1;
            while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= dead_end) {
                action_cursor += 1;
            }
            pos += dead_span;
            continue;
        }
        const block: Block = @fromBackingInt(@intCast(bi));
        // The block emitted immediately after this one falls through, so a branch or jump to it can be
        // elided. Blocks emit in index order and only reachable ones emit, so the next emitted block is
        // `bi + 1` exactly when that index exists and is reachable. A terminator only ever targets a
        // reachable block, so when `bi + 1` is unreachable no edge names it and no elision is missed.
        const next_block: ?Block = if (bi + 1 < func.blockCount() and reachable[bi + 1]) @fromBackingInt(@intCast(bi + 1)) else null;
        if (fetch_align > 4 and is_loop_header[bi]) {
            var pad = alignPadWords(code.items.len, fetch_align);
            while (pad > 0) : (pad -= 1) try code.append(allocator, encode.nop());
        }
        block_start[bi] = code.items.len;

        // The moves of the one if-edge into this block (see `edgeMoveOnIfEdge`).
        if (alloc.edge_move_driven) for (alloc.edge_moves) |set| {
            if (set.succ != block or !blockHasIf(func, set.pred)) continue;
            for (set.moves) |m| try emitOneEdgeMove(xlen, allocator, &code, spill_base, float_spill_base, vspill_base, vpu_vspill_base, vpu_pack_base, m);
        };

        // A structured `if` is the block's exit. The trailing terminator is dead.
        var exited = false;
        const block_insts = func.blockInsts(block);
        // The block-parameter row occupies `pos`. The first instruction is the next position. Compute
        // each instruction's position from this base plus its index (robust to the `continue`/`break`
        // paths in the switch, which a trailing increment would desync).
        const first_inst_pos = pos + 1;
        var skip_mac_add = false;
        for (block_insts, 0..) |inst, inst_idx| {
            const inst_pos = first_inst_pos + inst_idx;
            // Record a source-line row when this instruction starts a new line.
            if (lineOf(func, inst)) |line| {
                if (line != last_line) {
                    try lines.append(allocator, .{ .offset = @intCast(code.items.len * 4), .line = line });
                    last_line = line;
                }
            }
            // The pos coupling is otherwise unobservable while `segments` is empty, so assert it now:
            // an instruction with a result must be emitted at exactly that result's def position.
            if (func.instResult(inst)) |r| std.debug.assert(inst_pos == alloc.def_pos[@backingInt(r)]);
            // Drain split-boundary actions landing at this position BEFORE emitting the instruction. A
            // tail-split store writes the victim's register to its slot before the taker (the value
            // defined here) computes its result into that same register. The victim's value is still
            // in the register at this point (its last prefix use precedes this position and nothing
            // reused the register before it), so the store captures the correct bits.
            while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= inst_pos) {
                const act = alloc.actions.items[action_cursor];
                std.debug.assert(act.at == inst_pos); // actions land on instruction positions only
                // A `.store` writes the victim's register to its slot. A `.reload` is the second-chance
                // re-home that loads the slot back into `act.reg` just before its next use,
                // after which the value's `.reg` re-home segment makes `intLocationAt` read the register
                // directly. A reload must drain before a store at the same position (the sort tiebreak
                // guarantees it), so a reload-then-respill at one use loads live bits before re-saving.
                // The Wimmer path also produces class-1 (float) and `.move` actions. `emitSplitAction`
                // dispatches on class/kind and is byte-identical for the native class-0 store/reload.
                try emitSplitAction(xlen, allocator, &code, func, spill_base, float_spill_base, vspill_base, vpu_vspill_base, vpu_pack_base, vpu, act);
                action_cursor += 1;
            }
            switch (func.opcode(inst)) {
                .decode_low_float, .encode_low_float => return error.Unsupported,
                .dequantize_nvfp4, .quantize_nvfp4 => return error.Unsupported,
                .arith => |a| {
                    if (skip_mac_add) {
                        skip_mac_add = false;
                        continue;
                    }
                    if (caps.xtheadmac and a.op == .mul and inst_idx + 1 < block_insts.len) {
                        if (integerMac(func, alloc, inst, block_insts[inst_idx + 1], inst_pos, word_only)) |word| {
                            try code.append(allocator, word);
                            skip_mac_add = true;
                            continue;
                        }
                    }
                    // Fused multiply-add/sub: when this is a scalar float `mul` that is the
                    // single-use, immediately-preceding operand of the next add/sub, skip its
                    // materialization entirely. The `.arith` add/sub branch below re-checks the
                    // same predicate and emits the fused fmadd/fmsub/fnmsub on these operands,
                    // so the multiply is emitted exactly once (mirrors the icmp/if fusion above).
                    if (a.op == .mul and fusesArith(func, alloc, block_insts, inst_idx, vpu)) {
                        // A vector mul always fuses (the RVV fused path below has three vector
                        // scratch registers). A scalar-float mul fuses only when every operand and
                        // result is register-resident (the R4-type fma needs three live source
                        // registers, one more than the two float spill scratches): otherwise it
                        // falls through and materializes as a standalone mul, and the add/sub below
                        // gates on the same predicate so it likewise does not fuse.
                        if (isVector(func, func.valueType(a.lhs)) or fusesScalarFloatArith(func, alloc, block_insts, inst_idx, vpu)) continue;
                    }
                    if (isVector(func, func.valueType(a.lhs))) {
                        const result = func.instResult(inst).?;
                        if (vpu and a.op == .add and inst_idx >= 1 and
                            fusesArith(func, alloc, block_insts, inst_idx - 1, vpu))
                        {
                            // Fused et-soc VPU multiply-add (only the float add shape a*b+c fuses:
                            // the CORE-ET ISA has just `fmadd.ps`, no fmsub.ps/fnmsub.ps and no
                            // packed-integer fma, so the sub shapes and `<8 x i32>` mul+add keep
                            // their separate ps/pi lowering below). The mul at inst_idx-1 already
                            // had its materialization skipped by the `.mul` branch above via the
                            // same `fusesIntoNextArith` gate, so emit `fmadd.ps rd = a*b + c` here.
                            // fmadd.ps is a 3-source form (fd separate from all of fs1/fs2/fs3), so
                            // unlike the RVV accumulate-into-vd path no copy of c is needed and no
                            // source aliasing can corrupt a live c. Register safety: the vpu scratch
                            // f28/f29/f30 (op0/op1/work) are disjoint from the allocatable vpu pool
                            // f16..f27, so a register-resident rd never aliases va/vb/vc. When
                            // `result` spills, rd == vpu_vec_work == vc's reg (f30). `fmadd.ps
                            // f30,f28,f29,f30` reads f30 as fs3 before writing fd = f30, which is
                            // correct (all sources are read before fd is written), and f28/f29
                            // (va/vb) are always distinct from f30 so a*b is read intact.
                            const mul = func.opcode(block_insts[inst_idx - 1]).arith;
                            const mul_result = func.instResult(block_insts[inst_idx - 1]).?;
                            const c_val = if (a.lhs == mul_result) a.rhs else a.lhs; // the accumulator addend, c
                            const va = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, mul.lhs, inst_pos, vpu_vec_op0);
                            const vb = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, mul.rhs, inst_pos, vpu_vec_op1);
                            const vc = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, c_val, inst_pos, vpu_vec_work);
                            const rd = dstVpuVector(alloc, result, inst_pos, vpu_vec_work);
                            try code.append(allocator, encode.fmadd_ps(rd, va, vb, vc));
                            try storeVpuVector(allocator, &code, alloc, vpu_vspill_base, result, inst_pos, rd);
                        } else if (vpu) {
                            // et-soc VPU packed-single arithmetic (8-lane f32, the disjoint
                            // f16..f31 partition). Spilled operands reload into
                            // vpu_vec_op0/op1, a spilled result computes in vpu_vec_work.
                            // Execution-validated against the CORE-ET RTL masks (see encode.zig)
                            // via the sw-sysemu ETSOC-1 emulator, not just encoding-checked: see
                            // riscv64/tests/etsoc_sysemu.zig, which runs this path's compiled
                            // output on sw-sysemu and checks the result bit-for-bit against a
                            // scalar reference. That emulator is not present in CI, so those
                            // tests skip there rather than fail. They run wherever sw-sysemu is
                            // on PATH.
                            const lhs = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, a.lhs, inst_pos, vpu_vec_op0);
                            const rhs = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, a.rhs, inst_pos, vpu_vec_op1);
                            const rd = dstVpuVector(alloc, result, inst_pos, vpu_vec_work);
                            // The vector partition holds both `<8 x f32>` and `<8 x i32>` (isVector
                            // routes either here). The element type selects the op family: an
                            // integer element lowers to the packed-integer `pi` ops (the sibling of
                            // the packed-single `ps` ops), operating on the same vpu vector
                            // registers. The reload/dst/store above are identical for both.
                            const word = if (isIntVector(func, func.valueType(a.lhs))) blk: {
                                // Packed-integer arithmetic (8-lane i32). A right shift picks
                                // logical (`fsrl.pi`) for an unsigned element and arithmetic
                                // (`fsra.pi`) for a signed one, matching the scalar srl/sra split.
                                // `div`/`rem` have no `pi` op, so they cannot be served here.
                                const unsigned = isUnsignedIntVector(func, func.valueType(a.lhs));
                                break :blk switch (a.op) {
                                    .add => encode.fadd_pi(rd, lhs, rhs),
                                    .sub => encode.fsub_pi(rd, lhs, rhs),
                                    .mul => encode.fmul_pi(rd, lhs, rhs),
                                    .bit_and => encode.fand_pi(rd, lhs, rhs),
                                    .bit_or => encode.for_pi(rd, lhs, rhs),
                                    .bit_xor => encode.fxor_pi(rd, lhs, rhs),
                                    .shl => encode.fsll_pi(rd, lhs, rhs),
                                    .shr => if (unsigned) encode.fsrl_pi(rd, lhs, rhs) else encode.fsra_pi(rd, lhs, rhs),
                                    .div, .rem, .mulh => return error.Unsupported, // no packed-integer divide/remainder/high-multiply op
                                };
                            } else switch (a.op) {
                                .add => encode.fadd_ps(rd, lhs, rhs),
                                .sub => encode.fsub_ps(rd, lhs, rhs),
                                .mul => encode.fmul_ps(rd, lhs, rhs),
                                .div => encode.fdiv_ps(rd, lhs, rhs),
                                else => return error.Unsupported, // bitwise/shift/rem on float vectors
                            };
                            try code.append(allocator, word);
                            try storeVpuVector(allocator, &code, alloc, vpu_vspill_base, result, inst_pos, rd);
                        } else if ((a.op == .add or a.op == .sub) and inst_idx >= 1 and
                            fusesArith(func, alloc, block_insts, inst_idx - 1, vpu))
                        {
                            // Fused RVV multiply-add/sub, the add/sub side (mirrors the scalar
                            // fused case below, and aarch64's vector FMLA/FMLS): the mul at
                            // inst_idx-1 already had its materialization skipped by the `.mul`
                            // branch above via the same `fusesIntoNextArith` check. Resolve its
                            // own operands (a, b) plus this add/sub's other operand (the
                            // accumulator, c). vfmacc/vfmsac/vfnmsac accumulate into vd (vd is
                            // also a source), so c must be resident in vd before the op runs.
                            // Move it into the fixed scratch `vector_scratch` (v31, outside
                            // every allocation pool, so it never aliases a/b) first - a naive
                            // "vfmacc straight into c's own register" would corrupt c for any
                            // other reader if c's register differs from the result register but
                            // is read again later - then move the scratch into the result
                            // register only if they differ:
                            //   add(mul(a,b), c) = a*b+c -> vfmacc: vd = vs1*vs2 + vd, vd preloaded with c
                            //   sub(mul(a,b), c) = a*b-c -> vfmsac: vd = vs1*vs2 - vd, vd preloaded with c
                            //   sub(c, mul(a,b)) = c-a*b -> vfnmsac: vd = vd - vs1*vs2, vd preloaded with c
                            const mul = func.opcode(block_insts[inst_idx - 1]).arith;
                            const mul_result = func.instResult(block_insts[inst_idx - 1]).?;
                            const ra_val = if (a.lhs == mul_result) a.rhs else a.lhs; // the accumulator, c
                            const vm1 = try reloadVector(allocator, &code, alloc, vspill_base, mul.lhs, inst_pos, vec_op0, spill_scratch1);
                            const vm2 = try reloadVector(allocator, &code, alloc, vspill_base, mul.rhs, inst_pos, vec_op1, spill_scratch1);
                            const vc = try reloadVector(allocator, &code, alloc, vspill_base, ra_val, inst_pos, vector_scratch, spill_scratch1);
                            if (vc != vector_scratch) try code.append(allocator, encode.vmv_v_v(vector_scratch, vc));
                            try code.append(allocator, switch (a.op) {
                                .add => encode.vfmacc_vv(vector_scratch, vm1, vm2),
                                .sub => if (a.lhs == mul_result)
                                    encode.vfmsac_vv(vector_scratch, vm1, vm2) // a*b - c
                                else
                                    encode.vfnmsac_vv(vector_scratch, vm1, vm2), // c - a*b
                                else => unreachable, // fusesIntoNextArith only accepts .add/.sub
                            });
                            const rd = dstVector(alloc, result, inst_pos, vec_work);
                            if (rd != vector_scratch) try code.append(allocator, encode.vmv_v_v(rd, vector_scratch));
                            try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                        } else {
                            // RVV vector arithmetic. Spilled operands reload into
                            // vec_op0/op1, a spilled result computes in vec_work.
                            // spill_scratch1 holds the slot address.
                            const lhs = try reloadVector(allocator, &code, alloc, vspill_base, a.lhs, inst_pos, vec_op0, spill_scratch1);
                            const rhs = try reloadVector(allocator, &code, alloc, vspill_base, a.rhs, inst_pos, vec_op1, spill_scratch1);
                            const rd = dstVector(alloc, result, inst_pos, vec_work);
                            try code.append(allocator, switch (a.op) {
                                .add => encode.vfadd_vv(rd, lhs, rhs),
                                .sub => encode.vfsub_vv(rd, lhs, rhs),
                                .mul => encode.vfmul_vv(rd, lhs, rhs),
                                .div => encode.vfdiv_vv(rd, lhs, rhs),
                                else => return error.Unsupported,
                            });
                            try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                        }
                    } else if (isFloat(func, func.valueType(a.lhs))) {
                        // f128 arithmetic has no riscv64 instruction: the softfp pass rewrites it to a
                        // libcall (`__addtf3`, ...) before isel, so a real f128 arith never reaches this
                        // scalar-float path. Reject defensively rather than emit a wrong-width `_s` op if
                        // the pass was skipped.
                        if (isQuad(func, func.valueType(a.lhs))) return error.Unsupported;
                        // Fused multiply-add/sub, the add/sub side: when the immediately-
                        // preceding instruction is a single-use float mul that is exactly one
                        // of this add/sub's operands (the same predicate the mul case above used
                        // to skip its materialization), load the mul's own operands (never
                        // materialized) plus the add/sub's other operand (the accumulator, `c`),
                        // and emit the one R4-type instruction whose hardware semantics matches
                        // the IR shape. RISC-V's variant mapping differs from aarch64's (RISC-V
                        // FMSUB is rs1*rs2-rs3, not aarch64's fnmsub-shaped subtract):
                        //   add(mul(a,b), c) = a*b+c -> fmadd:  rd = rs1*rs2 + rs3
                        //   sub(mul(a,b), c) = a*b-c -> fmsub:  rd = rs1*rs2 - rs3
                        //   sub(c, mul(a,b)) = c-a*b -> fnmsub: rd = rs3 - rs1*rs2
                        if ((a.op == .add or a.op == .sub) and inst_idx >= 1 and fusesScalarFloatArith(func, alloc, block_insts, inst_idx - 1, vpu)) {
                            // fusesScalarFloatArith guarantees every operand and the result is
                            // register-resident here, so the R4-type fma reads/writes real registers
                            // with no reload or spill store (byte-identical to the pre-spill path).
                            const mul = func.opcode(block_insts[inst_idx - 1]).arith;
                            const mul_result = func.instResult(block_insts[inst_idx - 1]).?;
                            const ra_val = if (a.lhs == mul_result) a.rhs else a.lhs; // the accumulator, `c`
                            const rm1 = alloc.float.get(mul.lhs).?;
                            const rm2 = alloc.float.get(mul.rhs).?;
                            const ra = alloc.float.get(ra_val).?;
                            const rd = alloc.float.get(func.instResult(inst).?).?;
                            const d = is64Float(func, func.valueType(mul.lhs));
                            const word = switch (a.op) {
                                .add => if (d) encode.fmadd_d(rd, rm1, rm2, ra) else encode.fmadd_s(rd, rm1, rm2, ra),
                                .sub => if (a.lhs == mul_result)
                                    (if (d) encode.fmsub_d(rd, rm1, rm2, ra) else encode.fmsub_s(rd, rm1, rm2, ra)) // a*b - c
                                else
                                    (if (d) encode.fnmsub_d(rd, rm1, rm2, ra) else encode.fnmsub_s(rd, rm1, rm2, ra)), // c - a*b
                                else => unreachable, // fusesIntoNextArith only accepts .add/.sub
                            };
                            try code.append(allocator, word);
                            continue;
                        }
                        const result = func.instResult(inst).?;
                        const d = is64Float(func, func.valueType(a.lhs));
                        // Reload spilled operands into the two float spill scratches (distinct, so a
                        // both-operands-spilled binary op keeps both live), compute into the result's
                        // register or `fspill0` if it too spilled, then store it back.
                        const rs1 = try reloadFloat(allocator, &code, alloc, float_spill_base, a.lhs, inst_pos, d, fspill0);
                        const rs2 = try reloadFloat(allocator, &code, alloc, float_spill_base, a.rhs, inst_pos, d, fspill1);
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        // Native f16 (Zfh): the operands are held as native halves (`is64Float(f16)`
                        // is false, so `d` is false and the reload used `flw`, which preserves the
                        // 32-bit NaN-boxed half), so emit the half op directly. It rounds once to
                        // nearest half, so no software re-round follows.
                        const half_native = zfh and isHalf(func, func.valueType(a.lhs));
                        const word = if (half_native) switch (a.op) {
                            .add => encode.fadd_h(rd, rs1, rs2),
                            .sub => encode.fsub_h(rd, rs1, rs2),
                            .mul => encode.fmul_h(rd, rs1, rs2),
                            .div => encode.fdiv_h(rd, rs1, rs2),
                            else => return error.Unsupported, // bitwise/shift/rem on floats
                        } else switch (a.op) {
                            .add => if (d) encode.fadd_d(rd, rs1, rs2) else encode.fadd_s(rd, rs1, rs2),
                            .sub => if (d) encode.fsub_d(rd, rs1, rs2) else encode.fsub_s(rd, rs1, rs2),
                            .mul => if (d) encode.fmul_d(rd, rs1, rs2) else encode.fmul_s(rd, rs1, rs2),
                            .div => if (d) encode.fdiv_d(rd, rs1, rs2) else encode.fdiv_s(rd, rs1, rs2),
                            else => return error.Unsupported, // bitwise/shift/rem on floats
                        };
                        try code.append(allocator, word);
                        // Software f16: arithmetic is done in f32 (the held-as-f32 widening) and then
                        // rounded back to half per op (fusion into an fma is disabled for f16 above,
                        // so this is the only place an f16 result is produced). After `fmv.x.w rd`
                        // the value lives in x6, so both float spill scratches are free for the round
                        // routine. The native path already rounded in-instruction, so it skips this.
                        if (isHalf(func, func.valueType(result)) and !zfh) try emitRoundToHalf(allocator, &code, rd, fspill0, fspill1);
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                    } else {
                        const result = func.instResult(inst).?;
                        // Zba sh-add fold, the add side: when the immediately-preceding instruction is
                        // a single-use `shl` by 1/2/3 whose result is one of this 64-bit add's operands
                        // (the same predicate the `.arith_imm` shl-skip below uses), emit one
                        // `sh{k}add rd, b, x` (rd = x + (b << k)) instead of a separate slli then add.
                        // The shl was skipped, so load `b` (the shifted operand) and `x` (the addend)
                        // directly here (both still resident, nothing ran between them and this add).
                        if (a.op == .add and inst_idx >= 1 and fusesIntoNextShiftAdd(func, block_insts, inst_idx - 1, fuse_shift_add, xlen)) {
                            const shl = func.opcode(block_insts[inst_idx - 1]).arith_imm;
                            const shl_result = func.instResult(block_insts[inst_idx - 1]).?;
                            const x_val = if (a.lhs == shl_result) a.rhs else a.lhs; // the add's non-shl operand, x
                            const rs1 = try reloadInt(allocator, &code, alloc, spill_base, shl.lhs, inst_pos, spill_scratch0); // b, the shifted operand
                            const rs2 = try reloadInt(allocator, &code, alloc, spill_base, x_val, inst_pos, spill_scratch1); // x, the addend
                            const rd_loc = intLocationAt(alloc, result, inst_pos);
                            const rd = switch (rd_loc) {
                                .reg => |r| r,
                                .slot => spill_scratch0,
                            };
                            const word = if (caps.xtheadba) encode.th_addsl(rd, rs2, rs1, @intCast(shl.imm)) else switch (shl.imm) {
                                1 => encode.sh1add(rd, rs1, rs2),
                                2 => encode.sh2add(rd, rs1, rs2),
                                3 => encode.sh3add(rd, rs1, rs2),
                                else => unreachable, // fusesIntoNextShiftAdd only accepts k in 1..3
                            };
                            try code.append(allocator, word);
                            switch (rd_loc) {
                                .reg => {},
                                .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                            }
                            continue;
                        }
                        const rs1 = try reloadInt(allocator, &code, alloc, spill_base, a.lhs, inst_pos, spill_scratch0);
                        const rs2 = try reloadInt(allocator, &code, alloc, spill_base, a.rhs, inst_pos, spill_scratch1);
                        const rd_loc = intLocationAt(alloc, result, inst_pos);
                        const rd = switch (rd_loc) {
                            .reg => |r| r,
                            .slot => spill_scratch0,
                        };
                        const lhs_type = func.valueType(a.lhs);
                        const unsigned = isUnsignedInt(func, lhs_type);
                        const immediate = if (a.op == .shr and caps.tune_c906)
                            if (func.definingInst(a.rhs)) |rhs_inst| switch (func.opcode(rhs_inst)) {
                                .iconst => |amount| wordShiftImmediate(func, lhs_type, amount, rd, rs1),
                                else => null,
                            } else null
                        else
                            null;
                        const bits = intBits(func, lhs_type, xlen);
                        const shift_source = if (a.op == .shr and immediate == null)
                            try extend(allocator, &code, xlen, spill_scratch0, rs1, bits, unsigned)
                        else
                            rs1;
                        // A narrow operand on a 32 bit target is extended before an operation that reads the whole register.
                        const reads_all = xlen == 32 and bits < 32 and (a.op == .div or a.op == .rem or a.op == .mulh);
                        const lhs = if (reads_all) try extend(allocator, &code, xlen, spill_scratch0, rs1, bits, unsigned) else rs1;
                        const rhs = if (reads_all) try extend(allocator, &code, xlen, spill_scratch1, rs2, bits, unsigned) else rs2;
                        const word = immediate orelse if (word_only and a.op == .mul and bits == 32)
                            encode.mulw(rd, rs1, rs2)
                        else if (unsigned and a.op == .div)
                            encode.divu(rd, lhs, rhs)
                        else if (unsigned and a.op == .rem)
                            encode.remu(rd, lhs, rhs)
                        else if (unsigned and a.op == .shr)
                            encode.srl(rd, shift_source, rs2) // logical right shift
                        else if (reads_all and a.op == .mulh) narrow_high: {
                            try code.append(allocator, encode.mul(rd, lhs, rhs));
                            break :narrow_high if (unsigned) encode.srli(rd, rd, @intCast(bits)) else encode.srai(rd, rd, @intCast(bits));
                        } else if (unsigned and a.op == .mulh)
                            encode.mulhu(rd, rs1, rs2) // unsigned high multiply
                        else
                            arithWord(a.op, rd, if (a.op == .shr) shift_source else lhs, rhs);
                        try code.append(allocator, word);
                        switch (rd_loc) {
                            .reg => {},
                            .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                        }
                    }
                },
                .arith_imm => |a| {
                    // A folded address-add is dead: every use of its result was rerouted to the fold
                    // base, so it claims no register and emits nothing (mirrors the mul/icmp fusion
                    // skips above). `inst_pos` still advanced from `inst_idx`, so numbering holds.
                    if (fold.isDeadAdd(inst)) continue;
                    // Zba sh-add fold, the shl side: when this `shl` by 1/2/3 is the single-use,
                    // immediately-preceding operand of the next 64-bit add, skip its materialization.
                    // The `.arith` add arm re-checks the same `fusesIntoNextShiftAdd` gate and emits
                    // the fused `sh{k}add`, so the shift is emitted exactly once (mirrors the mul/fma
                    // skip above). `inst_pos` still advanced from `inst_idx`, so numbering holds.
                    if (a.op == .shl and fusesIntoNextShiftAdd(func, block_insts, inst_idx, fuse_shift_add, xlen)) continue;
                    if (isFloat(func, func.valueType(a.lhs))) return error.Unsupported;
                    const result = func.instResult(inst).?;
                    const rs1 = try reloadInt(allocator, &code, alloc, spill_base, a.lhs, inst_pos, spill_scratch1);
                    const rd_loc = intLocationAt(alloc, result, inst_pos);
                    const rd = switch (rd_loc) {
                        .reg => |r| r,
                        .slot => spill_scratch0,
                    };
                    const lhs_type = func.valueType(a.lhs);
                    const unsigned = isUnsignedInt(func, lhs_type);
                    const fits12 = a.imm >= -2048 and a.imm <= 2047;
                    const word = switch (a.op) {
                        .add => if (fits12) encode.addi(rd, rs1, @intCast(a.imm)) else wide_add: {
                            // The IR folds constants wider than RV64's signed 12-bit ADDI.
                            try loadImm(allocator, &code, xlen, spill_scratch0, @bitCast(a.imm));
                            break :wide_add encode.add(rd, rs1, spill_scratch0);
                        },
                        .sub => if (a.imm >= -2047 and a.imm <= 2048) encode.addi(rd, rs1, @intCast(-a.imm)) else return error.Unsupported,
                        .bit_and => if (fits12) encode.andi(rd, rs1, @intCast(a.imm)) else return error.Unsupported,
                        .bit_or => if (fits12) encode.ori(rd, rs1, @intCast(a.imm)) else return error.Unsupported,
                        .bit_xor => if (fits12) encode.xori(rd, rs1, @intCast(a.imm)) else return error.Unsupported,
                        .shl => if (a.imm >= 0 and a.imm < xlen) encode.slli(rd, rs1, @intCast(a.imm)) else return error.Unsupported,
                        .shr => shift_right: {
                            if (a.imm < 0 or a.imm >= xlen) return error.Unsupported;
                            if (caps.tune_c906) {
                                if (wordShiftImmediate(func, lhs_type, a.imm, rd, rs1)) |word| break :shift_right word;
                            }
                            const source = try extend(allocator, &code, xlen, spill_scratch0, rs1, intBits(func, lhs_type, xlen), unsigned);
                            break :shift_right if (unsigned)
                                encode.srli(rd, source, @intCast(a.imm))
                            else
                                encode.srai(rd, source, @intCast(a.imm));
                        },
                        .mul, .mulh, .div, .rem => return error.Unsupported, // no immediate form
                    };
                    try code.append(allocator, word);
                    switch (rd_loc) {
                        .reg => {},
                        .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                    }
                },
                .iconst => |c| {
                    const res = func.instResult(inst).?;
                    if (isFloat(func, func.valueType(res))) {
                        // A float-typed integer constant (a zero-init). Materialize the
                        // bits and move them into the float register, never an integer
                        // register the value was never assigned.
                        const fr = dstFloat(alloc, res, inst_pos, fspill0);
                        if (is64Float(func, func.valueType(res))) {
                            const src = try floatBitsReg(allocator, &code, @bitCast(c), true);
                            try code.append(allocator, encode.fmv_d_x(fr, src));
                            try storeFloat(allocator, &code, alloc, float_spill_base, res, inst_pos, true, fr);
                            continue;
                        }
                        // Native f16 (Zfh): a float-typed integer constant is a zero-init, so move
                        // its low 16 bits into the float register NaN-boxed (`fmv.h.x`). Moving the
                        // f32-widening bits with `fmv.w.x` would leave an invalid NaN-box that the
                        // half ops read as NaN. SOFTWARE f16 / f32: the f32-widening bits go in via
                        // `fmv.w.x` unchanged.
                        if (zfh and isHalf(func, func.valueType(res))) {
                            const half_bits: u32 = @as(u16, @truncate(@as(u64, @bitCast(c))));
                            try loadImm32(allocator, &code, scratch_reg, half_bits);
                            try code.append(allocator, encode.fmv_h_x(fr, scratch_reg));
                        } else {
                            const bits: u32 = @truncate(@as(u64, @bitCast(c)));
                            const src = try floatBitsReg(allocator, &code, bits, false);
                            try code.append(allocator, encode.fmv_w_x(fr, src));
                        }
                        try storeFloat(allocator, &code, alloc, float_spill_base, res, inst_pos, false, fr);
                        continue;
                    }
                    // A spilled integer constant materializes into the scratch, then stores to its
                    // slot (mirrors the `arith`/`arith_imm` result-spill tail). Resident in every
                    // currently-compiling case, so this is byte-identical there.
                    const rd_loc = intLocationAt(alloc, res, inst_pos);
                    const rd = switch (rd_loc) {
                        .reg => |r| r,
                        .slot => spill_scratch0,
                    };

                    try loadImm(allocator, &code, xlen, rd, @bitCast(c));
                    switch (rd_loc) {
                        .reg => {},
                        .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                    }
                },
                .fconst => |val| {
                    const result = func.instResult(inst).?;
                    if (is64Float(func, func.valueType(result))) {
                        // f64 const (lp64d): build the 64-bit pattern in the int scratch, then move
                        // it into the float register with `fmv.d.x`. Needed for a `double` argument
                        // to a variadic call such as `printf("%.1f", 3.5)`.
                        const fr = dstFloat(alloc, result, inst_pos, fspill0);
                        const src = try floatBitsReg(allocator, &code, @bitCast(val), true);
                        try code.append(allocator, encode.fmv_d_x(fr, src));
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, true, fr);
                        continue;
                    }
                    const fr = dstFloat(alloc, result, inst_pos, fspill0);
                    // Native f16 (Zfh): materialize the 16-bit half pattern and move it into the
                    // float register NaN-boxed with `fmv.h.x`, giving a native half.
                    if (zfh and isHalf(func, func.valueType(result))) {
                        const half_bits: u32 = @as(u16, @bitCast(@as(f16, @floatCast(val))));
                        try loadImm32(allocator, &code, scratch_reg, half_bits);
                        try code.append(allocator, encode.fmv_h_x(fr, scratch_reg));
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, false, fr);
                        continue;
                    }
                    // Software f16 / f32: load the 32-bit pattern, then move it into the float
                    // register. An f16 constant is pre-rounded to half (`@as(f16, val)`) before
                    // widening back to f32, so the materialized value already satisfies the
                    // held-as-f32-widening invariant.
                    const bits: u32 = if (isHalf(func, func.valueType(result)))
                        @bitCast(@as(f32, @as(f16, @floatCast(val))))
                    else
                        @bitCast(@as(f32, @floatCast(val)));
                    const src = try floatBitsReg(allocator, &code, bits, false);
                    try code.append(allocator, encode.fmv_w_x(fr, src));
                    try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, false, fr);
                },
                .fconst128 => |val| {
                    // A binary128 constant is 16 bytes: materialize each 64-bit half in the int scratch
                    // and store both into the result's 16-byte class-4 slot (low half at `+0`, high at
                    // `+8`). The f128 stays memory-resident, so no register move follows.
                    const result = func.instResult(inst).?;
                    const off_lo = quadSlotOff(alloc, quad_spill_base, result);
                    const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                    const lo: u64 = @truncate(val);
                    const hi: u64 = @truncate(val >> 64);
                    try loadImm64(allocator, &code, scratch_reg, lo);
                    try code.append(allocator, encode.sd(scratch_reg, .x2, off_lo));
                    try loadImm64(allocator, &code, scratch_reg, hi);
                    try code.append(allocator, encode.sd(scratch_reg, .x2, off_hi));
                },
                .alloca => {
                    // The slot address is `sp + offset` into the frame.
                    const result = func.instResult(inst).?;
                    const rd_loc = intLocationAt(alloc, result, inst_pos);
                    const rd = switch (rd_loc) {
                        .reg => |r| r,
                        .slot => spill_scratch0,
                    };
                    const off = slot_offset.get(result).?;
                    try code.append(allocator, encode.addi(rd, .x2, off));
                    try storeIntResult(allocator, &code, spill_base, rd_loc, rd);
                },
                .global_addr => |ga| {
                    const rd = switch (intLocationAt(alloc, func.instResult(inst).?, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const name = func.symbolName(ga.symbol);
                    const hi = code.items.len;
                    if (ga.via_got) {
                        // GOT-indirect data import: `auipc rd, %got_pcrel_hi(sym)` then
                        // `ld rd, %pcrel_lo(.Lhi)(rd)`. The `auipc` gets the high 20 bits of the
                        // PC-relative address of the symbol's GOT slot. The `ld` loads the
                        // symbol's runtime address out of that slot (vs the direct `addi`, which
                        // adds the lo12 to compute the address). The dynamic linker synthesizes
                        // the GOT slot + `R_RISCV_64` and patches both to the slot.
                        try relocs.append(allocator, .{ .offset = hi, .symbol = name, .kind = .got_hi20 });
                        try code.append(allocator, encode.auipc(rd, 0));
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = "", .kind = .pcrel_lo12, .pair = hi });
                        try code.append(allocator, ldx(xlen, rd, rd, 0));
                    } else {
                        // PC-relative symbol address: `auipc rd, %pcrel_hi(sym)` then
                        // `addi rd, rd, %pcrel_lo(.Lhi)`. The two relocations resolve together.
                        try relocs.append(allocator, .{ .offset = hi, .symbol = name, .kind = .pcrel_hi20 });
                        try code.append(allocator, encode.auipc(rd, 0));
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = "", .kind = .pcrel_lo12, .pair = hi });
                        try code.append(allocator, encode.addi(rd, rd, 0));
                    }
                    // The addr_hi_lo macro-op fusion (`caps.fuse_addr_hi_lo`) relies on the second
                    // instruction (the direct `addi` or the GOT `ld`) landing exactly one word
                    // after its auipc. The two `code.append`s above guarantee that unconditionally,
                    // so this only asserts the invariant a fusing microarch depends on.
                    if (fuse_addr_hi_lo) std.debug.assert(code.items.len == hi + 2);
                },
                .select => |sel| {
                    const sel_ty = func.valueType(sel.then);
                    if (isVector(func, sel_ty)) {
                        // A vector condition is a compare result, all-ones or all-zeros per lane.
                        // A scalar condition picks the whole vector.
                        if (vpu or !isLane32x4(func, sel_ty)) return error.Unsupported;
                        const cond_ty = func.valueType(sel.cond);
                        if (isVector(func, cond_ty)) {
                            if (!isLane32x4(func, cond_ty)) return error.Unsupported;
                            const c = try reloadVector(allocator, &code, alloc, vspill_base, sel.cond, inst_pos, vector_scratch, spill_scratch1);
                            try code.append(allocator, encode.vmsne_vx(.v0, c, .x0));
                        } else {
                            const c = try reloadInt(allocator, &code, alloc, spill_base, sel.cond, inst_pos, spill_scratch0);
                            try code.append(allocator, encode.vmv_v_x(vector_scratch, c));
                            try code.append(allocator, encode.vmsne_vx(.v0, vector_scratch, .x0));
                        }
                        const then = try reloadVector(allocator, &code, alloc, vspill_base, sel.then, inst_pos, vec_op0, spill_scratch1);
                        const @"else" = try reloadVector(allocator, &code, alloc, vspill_base, sel.@"else", inst_pos, vec_op1, spill_scratch1);
                        const result = func.instResult(inst).?;
                        const rd = dstVector(alloc, result, inst_pos, vec_work);
                        try code.append(allocator, encode.vmerge_vvm(rd, @"else", then));
                        try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                        continue;
                    }
                    if (isFloat(func, sel_ty)) {
                        if (isQuad(func, sel_ty) or isHalf(func, sel_ty)) return error.Unsupported;
                        try emitSpillSafeFloatSelect(
                            allocator,
                            &code,
                            spill_base,
                            float_spill_base,
                            intLocationAt(alloc, sel.cond, inst_pos),
                            floatLocationAt(alloc, sel.then, inst_pos),
                            floatLocationAt(alloc, sel.@"else", inst_pos),
                            floatLocationAt(alloc, func.instResult(inst).?, inst_pos),
                            is64Float(func, sel_ty),
                            fspill1,
                            fspill0,
                        );
                        continue;
                    }
                    try emitSpillSafeIntSelect(
                        xlen,
                        allocator,
                        &code,
                        spill_base,
                        intLocationAt(alloc, sel.cond, inst_pos),
                        intLocationAt(alloc, sel.then, inst_pos),
                        intLocationAt(alloc, sel.@"else", inst_pos),
                        intLocationAt(alloc, func.instResult(inst).?, inst_pos),
                    );
                },
                .unary => |u| {
                    const result = func.instResult(inst).?;
                    const src_ty = func.valueType(u.value);
                    const dst_ty = func.valueType(result);
                    if (vpu and u.op == .reinterpret and isVector(func, src_ty) and isVector(func, dst_ty)) {
                        // An 8 lane vector of 32 bit lanes keeps the same bits in the same
                        // register, so a reinterpret is a copy. `for.pi` with one source twice
                        // is the packed move.
                        if (!isVpu32x8(func, src_ty) or !isVpu32x8(func, dst_ty)) return error.Unsupported;
                        const vs = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, u.value, inst_pos, vpu_vec_op0);
                        const vd = dstVpuVector(alloc, result, inst_pos, vpu_vec_work);
                        try code.append(allocator, encode.for_pi(vd, vs, vs));
                        try storeVpuVector(allocator, &code, alloc, vpu_vspill_base, result, inst_pos, vd);
                        continue;
                    }
                    if (isVector(func, src_ty) or isVector(func, dst_ty)) {
                        if (vpu or u.op == .reinterpret or !isF32x4(func, dst_ty)) return error.Unsupported;
                        const vs = try reloadVector(allocator, &code, alloc, vspill_base, u.value, inst_pos, vec_op0, spill_scratch1);
                        const vd = dstVector(alloc, result, inst_pos, vec_work);
                        switch (u.op) {
                            .sqrt => try code.append(allocator, encode.vfsqrt_v(vd, vs)),
                            .floor => try emitVectorRoundToIntegral(allocator, &code, vd, vs, scratch_reg, .rdn),
                            .ceil => try emitVectorRoundToIntegral(allocator, &code, vd, vs, scratch_reg, .rup),
                            .trunc => try emitVectorRoundToIntegral(allocator, &code, vd, vs, scratch_reg, .rtz),
                            .nearest => try emitVectorRoundToIntegral(allocator, &code, vd, vs, scratch_reg, .rne),
                            .reinterpret => unreachable,
                        }
                        try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, vd, spill_scratch1);
                        continue;
                    }
                    if (u.op != .reinterpret) {
                        // f16 and f128 math has no lowering here, as on aarch64.
                        const d = switch (func.types.type_kind(dst_ty)) {
                            .float => |f| switch (f) {
                                .f32 => false,
                                .f64 => true,
                                else => return error.Unsupported,
                            },
                            else => return error.Unsupported,
                        };
                        const rs = try reloadFloat(allocator, &code, alloc, float_spill_base, u.value, inst_pos, d, fspill0);
                        const rd = dstFloat(alloc, result, inst_pos, fspill1);
                        switch (u.op) {
                            .sqrt => try code.append(allocator, if (d) encode.fsqrt_d(rd, rs) else encode.fsqrt_s(rd, rs)),
                            .floor => try emitRoundToIntegral(allocator, &code, rd, rs, fspill1, scratch_reg, d, .rdn),
                            .ceil => try emitRoundToIntegral(allocator, &code, rd, rs, fspill1, scratch_reg, d, .rup),
                            .trunc => try emitRoundToIntegral(allocator, &code, rd, rs, fspill1, scratch_reg, d, .rtz),
                            .nearest => try emitRoundToIntegral(allocator, &code, rd, rs, fspill1, scratch_reg, d, .rne),
                            .reinterpret => unreachable,
                        }
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                        continue;
                    }
                    const src_float = isFloat(func, src_ty);
                    const dst_float = isFloat(func, dst_ty);
                    if (!src_float and !dst_float) {
                        if (!isScalarIntLike(func, src_ty) or !isScalarIntLike(func, dst_ty)) return error.Unsupported;
                        try emitIntReinterpret(
                            xlen,
                            allocator,
                            &code,
                            spill_base,
                            intLocationAt(alloc, u.value, inst_pos),
                            intLocationAt(alloc, result, inst_pos),
                            intBits(func, dst_ty, xlen),
                            isSignedInt(func, dst_ty),
                        );
                        continue;
                    }
                    if (src_float == dst_float) return error.Unsupported;
                    if (src_float) {
                        const d = reinterpretIsDouble(func, src_ty, dst_ty) orelse return error.Unsupported;
                        try emitFloatToIntReinterpret(
                            allocator,
                            &code,
                            spill_base,
                            float_spill_base,
                            floatLocationAt(alloc, u.value, inst_pos),
                            intLocationAt(alloc, result, inst_pos),
                            d,
                            !d and isUnsignedInt(func, dst_ty),
                            fspill0,
                        );
                    } else {
                        const d = reinterpretIsDouble(func, dst_ty, src_ty) orelse return error.Unsupported;
                        try emitIntToFloatReinterpret(
                            allocator,
                            &code,
                            spill_base,
                            float_spill_base,
                            intLocationAt(alloc, u.value, inst_pos),
                            floatLocationAt(alloc, result, inst_pos),
                            d,
                            fspill0,
                        );
                    }
                },
                .convert => |cv| {
                    const result = func.instResult(inst).?;
                    const src_ty = func.valueType(cv.value);
                    const dst_ty = func.valueType(result);
                    // Any conversion touching f128 has no riscv64 form: the softfp pass rewrites it to an
                    // `__extend*`/`__trunc*`/`__float*`/`__fix*` libcall before isel, so a real f128
                    // convert never reaches here. Reject defensively rather than emit a wrong `fcvt`.
                    if (isQuad(func, src_ty) or isQuad(func, dst_ty)) return error.Unsupported;
                    const src_float = isFloat(func, src_ty);
                    const dst_float = isFloat(func, dst_ty);
                    const src_half = isHalf(func, src_ty);
                    const dst_half = isHalf(func, dst_ty);
                    if (src_float and dst_float) {
                        // Float -> float. In the software f16 path an f16 is held as its f32
                        // widening, so the single-precision view is shared.
                        if (src_half and !dst_half) {
                            // f16 -> f32 / f16 -> f64.
                            const rs = try reloadFloat(allocator, &code, alloc, float_spill_base, cv.value, inst_pos, false, fspill0);
                            const rd = dstFloat(alloc, result, inst_pos, fspill1);
                            if (zfh) {
                                // The native path does one exact widen from the native half (`fcvt.s.h` / `fcvt.d.h`).
                                try code.append(allocator, if (is64Float(func, dst_ty)) encode.fcvt_d_h(rd, rs) else encode.fcvt_s_h(rd, rs));
                            } else if (is64Float(func, dst_ty)) {
                                // In the software path the held f32 is already the exact value, so widen it to f64.
                                try code.append(allocator, encode.fcvt_d_s(rd, rs));
                            } else if (rd != rs) {
                                try code.append(allocator, encode.fmv_s(rd, rs)); // identity move (f16 -> f32)
                            }
                            try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, is64Float(func, dst_ty), rd);
                        } else if (dst_half and !src_half) {
                            // f32 -> f16 / f64 -> f16.
                            const rs = try reloadFloat(allocator, &code, alloc, float_spill_base, cv.value, inst_pos, is64Float(func, src_ty), fspill0);
                            const rd = dstFloat(alloc, result, inst_pos, fspill0);
                            if (zfh) {
                                // The native path does one single-rounded narrow to a native half (`fcvt.h.s` /
                                // `fcvt.h.d`). The double-round through f32 is unnecessary.
                                try code.append(allocator, if (is64Float(func, src_ty)) encode.fcvt_h_d(rd, rs) else encode.fcvt_h_s(rd, rs));
                            } else {
                                // In the software path, reduce to f32 (exact for f32, one round for f64) then round
                                // to nearest-even half via the software routine.
                                if (is64Float(func, src_ty)) {
                                    try code.append(allocator, encode.fcvt_s_d(rd, rs));
                                } else if (rd != rs) {
                                    try code.append(allocator, encode.fmv_s(rd, rs));
                                }
                                try emitRoundToHalf(allocator, &code, rd, fspill0, fspill1);
                            }
                            try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, false, rd);
                        } else {
                            if (src_half) return error.Unsupported;
                            const src_d = is64Float(func, src_ty);
                            const dst_d = is64Float(func, dst_ty);
                            const rs = try reloadFloat(allocator, &code, alloc, float_spill_base, cv.value, inst_pos, src_d, fspill0);
                            const rd = dstFloat(alloc, result, inst_pos, fspill0);
                            if (src_d != dst_d) {
                                try code.append(allocator, if (dst_d) encode.fcvt_d_s(rd, rs) else encode.fcvt_s_d(rd, rs));
                            } else if (rd != rs) {
                                try code.append(allocator, if (dst_d) encode.fmv_d(rd, rs) else encode.fmv_s(rd, rs));
                            }
                            try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, dst_d, rd);
                        }
                    } else if (src_float == dst_float) {
                        // int <-> int width change. Widening extends by the source signedness
                        // (sign-extend a signed source, zero-extend an unsigned one). Same-width or
                        // narrowing keeps the low bits. Values live in 64-bit registers, so a widen
                        // shifts the source up to its top bit then arithmetic/logically back down,
                        // which also discards any dirty high bits above the source width.
                        const src_bits = intBits(func, src_ty, xlen);
                        const dst_bits = intBits(func, dst_ty, xlen);
                        const rs = try reloadInt(allocator, &code, alloc, spill_base, cv.value, inst_pos, spill_scratch1);
                        const rd_loc = intLocationAt(alloc, result, inst_pos);
                        const rd = switch (rd_loc) {
                            .reg => |r| r,
                            .slot => spill_scratch0,
                        };
                        const widened_load = caps.tune_c906 and isSignedWordLoad(func, cv.value);
                        if (dst_bits > src_bits and func.types.type_kind(src_ty) == .bool) {
                            try code.append(allocator, encode.andi(rd, rs, 1));
                        } else if (dst_bits > src_bits and src_bits < xlen and !widened_load) {
                            if (caps.tune_c906 and src_bits == 32 and !isUnsignedInt(func, src_ty)) {
                                try code.append(allocator, encode.sextw(rd, rs));
                            } else {
                                const sh: u6 = @intCast(xlen - src_bits);
                                try code.append(allocator, encode.slli(rd, rs, sh));
                                try code.append(allocator, if (isUnsignedInt(func, src_ty))
                                    encode.srli(rd, rd, sh)
                                else
                                    encode.srai(rd, rd, sh));
                            }
                        } else if (rd != rs) {
                            try code.append(allocator, encode.addi(rd, rs, 0)); // mv: same width / narrowing
                        }
                        switch (rd_loc) {
                            .reg => {},
                            .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                        }
                    } else if (dst_float) {
                        // An f16 result keeps the 32-bit signed source form.
                        const format = if (dst_half)
                            (if (isWord(func, src_ty)) encode.IntFormat.w else return error.Unsupported)
                        else
                            convertIntFormat(func, src_ty) orelse return error.Unsupported;
                        const rs = try reloadInt(allocator, &code, alloc, spill_base, cv.value, inst_pos, spill_scratch0);
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        if (zfh and dst_half) {
                            // Native int -> f16: one single-rounded convert straight to a native half
                            // (`fcvt.h.w`), no detour through f32 and no software re-round.
                            try code.append(allocator, encode.fcvt_h_w(rd, rs));
                        } else {
                            // Software int-to-f16 goes through f32 (fcvt.s.w) then rounds to half.
                            // int-to-f32/f64 is the direct fcvt. `is64Float(f16)` is false, so f16
                            // picks the s-form.
                            try code.append(allocator, if (is64Float(func, dst_ty)) encode.fcvt_d_int(rd, rs, format) else encode.fcvt_s_int(rd, rs, format));
                            if (dst_half) try emitRoundToHalf(allocator, &code, rd, fspill0, fspill1);
                        }
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, is64Float(func, dst_ty), rd);
                    } else {
                        // An f16 source keeps the 32-bit signed result form.
                        const format = if (src_half)
                            (if (isWord(func, dst_ty)) encode.IntFormat.w else return error.Unsupported)
                        else
                            convertIntFormat(func, dst_ty) orelse return error.Unsupported;
                        const rs = try reloadFloat(allocator, &code, alloc, float_spill_base, cv.value, inst_pos, is64Float(func, src_ty), fspill0);
                        const rd_loc = intLocationAt(alloc, result, inst_pos);
                        const rd = switch (rd_loc) {
                            .reg => |r| r,
                            .slot => spill_scratch0,
                        };
                        if (zfh and src_half) {
                            // Native f16 -> int: truncate the native half directly (`fcvt.w.h`, rtz).
                            try code.append(allocator, encode.fcvt_w_h(rd, rs));
                        } else {
                            // Software f16 -> int truncates the held f32 directly (the s-form
                            // fcvt.w.s), exact for the half.
                            try code.append(allocator, if (is64Float(func, src_ty)) encode.fcvt_int_d(rd, rs, format, .rtz) else encode.fcvt_int_s(rd, rs, format, .rtz));
                        }
                        // `fcvt.wu` sign-extends its 32-bit result, and a u32 lives zero-extended.
                        if (format == .wu and intBits(func, dst_ty, xlen) == 32) {
                            try code.append(allocator, encode.slli(rd, rd, 32));
                            try code.append(allocator, encode.srli(rd, rd, 32));
                        }
                        switch (rd_loc) {
                            .reg => {},
                            .slot => |slot| try code.append(allocator, encode.sd(rd, .x2, @intCast(spill_base + slot * 8))),
                        }
                    }
                },
                .load => {
                    // A masked load is per-lane predication (see `Load.mask`), which this backend
                    // has no form for. Reading every lane is a wrong answer, so refuse.
                    if (func.opcode(inst).load.mask != null) return error.Unsupported;
                    const result = func.instResult(inst).?;
                    // A folded load addresses `disp(base)` directly: `baseOf` yields the fold base (the
                    // add's lhs) and `offOf` the displacement. Both are the raw ptr and 0 when unfolded,
                    // so the non-folding case is byte-identical. foldOffset never folds a vector, so a
                    // vector load's `offOf` is 0 and its `vle32`/`flw.ps` addressing stays base-only.
                    const base_val = fold.baseOf(func, inst);
                    // A spilled base (a spilled int value used as a load address) has no reload path
                    // here yet, so reject cleanly rather than panic on the unwrap. Resident in every
                    // currently-compiling case, so this is byte-identical there.
                    const base = switch (intLocationAt(alloc, base_val, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const disp: i12 = @intCast(fold.offOf(inst)); // foldOffset guarantees the i12 range
                    if (isVector(func, func.valueType(result))) {
                        if (vpu) {
                            // `flw.ps`, like scalar `flw`, carries its own displacement, so
                            // (unlike RVV's vle32) no separate address register is needed. `disp` is 0
                            // here (vectors never fold), so the addressing is byte-identical.
                            const rd = dstVpuVector(alloc, result, inst_pos, vpu_vec_work);
                            try code.append(allocator, encode.flw_ps(rd, base, disp));
                            try storeVpuVector(allocator, &code, alloc, vpu_vspill_base, result, inst_pos, rd);
                        } else {
                            const rd = dstVector(alloc, result, inst_pos, vec_work);
                            try code.append(allocator, encode.vle32(rd, base));
                            try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                        }
                    } else if (isHalf(func, func.valueType(result))) {
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        if (zfh) {
                            // In the native path, load the 2-byte IEEE half straight into the float register
                            // (`flh`, NaN-boxed), no software widen.
                            try code.append(allocator, encode.flh(rd, base, disp));
                        } else {
                            // In the software path, f16 memory is a 2-byte IEEE half, so zero-extend it with `lhu`,
                            // widen to f32 in software (exact), then move into the float register as
                            // the held-as-f32 value. `base` is disjoint from the convert scratch.
                            try code.append(allocator, encode.lhu(scratch_reg, base, disp));
                            try emitHalfToFloat(allocator, &code, spill_scratch1, scratch_reg, fspill0, fspill1);
                            try code.append(allocator, encode.fmv_w_x(rd, spill_scratch1));
                        }
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, false, rd);
                    } else if (isQuad(func, func.valueType(result))) {
                        // A 16-byte f128 load: copy both 64-bit halves from `disp(base)`/`disp+8(base)`
                        // into the result's class-4 slot (low at `+0`, high at `+8`). Test before the
                        // scalar-float branch (`isFloat` also matches f128). `base` is never the int
                        // scratch (it is reserved out of the allocatable pool).
                        if (@as(i32, disp) + 8 > 2047) return error.Unsupported; // folded disp too large for the high half
                        const off_lo = quadSlotOff(alloc, quad_spill_base, result);
                        const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                        const disp_hi: i12 = @intCast(@as(i32, disp) + 8);
                        try code.append(allocator, encode.ld(scratch_reg, base, disp));
                        try code.append(allocator, encode.sd(scratch_reg, .x2, off_lo));
                        try code.append(allocator, encode.ld(scratch_reg, base, disp_hi));
                        try code.append(allocator, encode.sd(scratch_reg, .x2, off_hi));
                    } else if (isFloat(func, func.valueType(result))) {
                        const d = is64Float(func, func.valueType(result));
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        try code.append(allocator, if (d) encode.fld(rd, base, disp) else encode.flw(rd, base, disp));
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                    } else {
                        // A spilled result loads into the scratch, then goes to its slot.
                        const rd_loc = intLocationAt(alloc, result, inst_pos);
                        const rd = switch (rd_loc) {
                            .reg => |r| r,
                            .slot => spill_scratch0,
                        };
                        const ty = func.valueType(result);
                        const word = xlen == 32 or isWord(func, ty);
                        const load_word = if (word_only and intBits(func, ty, xlen) == 32)
                            encode.lw(rd, base, disp)
                        else
                            intLoadInsn(func, ty, xlen, rd, base, disp);
                        try code.append(allocator, load_word);
                        // Swap a big-endian 64-bit load to native order.
                        if (!word and endianBig(func, .{ .value = result })) {
                            try code.append(allocator, encode.rev8(rd, rd));
                        } else if (word and endianBig(func, .{ .value = result })) {
                            return error.Unsupported; // sub-word byte-swap not yet handled
                        }
                        try storeIntResult(allocator, &code, spill_base, rd_loc, rd);
                    }
                },
                .store => |st| {
                    // A masked store is per-lane predication (see `Store.mask`), which this backend
                    // has no form for. Writing every lane is a wrong answer, so refuse.
                    if (st.mask != null) return error.Unsupported;
                    // A folded store addresses `disp(base)` directly (see the `.load` arm). `baseOf`/
                    // `offOf` are the raw ptr and 0 when unfolded, and never fold a vector, so both the
                    // non-folding case and every vector store are byte-identical.
                    const base_val = fold.baseOf(func, inst);
                    // A spilled store address has no reload path here yet: reject cleanly rather
                    // than panic. Resident in every currently-compiling case (byte-identical there).
                    const base = switch (intLocationAt(alloc, base_val, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const disp: i12 = @intCast(fold.offOf(inst)); // foldOffset guarantees the i12 range
                    if (isVector(func, func.valueType(st.value))) {
                        if (vpu) {
                            const vr = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, st.value, inst_pos, vpu_vec_op0);
                            try code.append(allocator, encode.fsw_ps(vr, base, disp)); // disp is 0 (vectors never fold)
                        } else {
                            const vr = try reloadVector(allocator, &code, alloc, vspill_base, st.value, inst_pos, vec_op0, spill_scratch1);
                            try code.append(allocator, encode.vse32(vr, base));
                        }
                    } else if (isHalf(func, func.valueType(st.value))) {
                        const vr = try reloadFloat(allocator, &code, alloc, float_spill_base, st.value, inst_pos, false, fspill0);
                        if (zfh) {
                            // In the native path, store the native half's 2 bytes straight to memory (`fsh`).
                            try code.append(allocator, encode.fsh(vr, base, disp));
                        } else {
                            // Software f16 store: move the held-as-f32 value into a GPR, truncate to
                            // the 2-byte IEEE half in software (exact, since the value is already a
                            // half), then store the low halfword with `sh`. `base` is disjoint from
                            // the scratch.
                            try code.append(allocator, encode.fmv_x_w(scratch_reg, vr));
                            try emitFloatToHalf(allocator, &code, spill_scratch1, scratch_reg, fspill0, fspill1);
                            try code.append(allocator, encode.sh(spill_scratch1, base, disp));
                        }
                    } else if (isQuad(func, func.valueType(st.value))) {
                        // A 16-byte f128 store: copy both 64-bit halves from the value's class-4 slot to
                        // `disp(base)`/`disp+8(base)`. Test before the scalar-float branch (`isFloat`
                        // also matches f128). `base` is never the int scratch.
                        if (@as(i32, disp) + 8 > 2047) return error.Unsupported; // folded disp too large for the high half
                        const off_lo = quadSlotOff(alloc, quad_spill_base, st.value);
                        const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                        const disp_hi: i12 = @intCast(@as(i32, disp) + 8);
                        try code.append(allocator, encode.ld(scratch_reg, .x2, off_lo));
                        try code.append(allocator, encode.sd(scratch_reg, base, disp));
                        try code.append(allocator, encode.ld(scratch_reg, .x2, off_hi));
                        try code.append(allocator, encode.sd(scratch_reg, base, disp_hi));
                    } else if (isFloat(func, func.valueType(st.value))) {
                        const d = is64Float(func, func.valueType(st.value));
                        const vr = try reloadFloat(allocator, &code, alloc, float_spill_base, st.value, inst_pos, d, fspill0);
                        try code.append(allocator, if (d) encode.fsd(vr, base, disp) else encode.fsw(vr, base, disp));
                    } else {
                        // A spilled int store value has no reload path here yet: reject cleanly
                        // rather than panic. Resident in every currently-compiling case.
                        const vr = switch (intLocationAt(alloc, st.value, inst_pos)) {
                            .reg => |r| r,
                            .slot => return error.Unsupported,
                        };
                        const ty = func.valueType(st.value);
                        const word = xlen == 32 or isWord(func, ty);
                        // Reverse a big-endian 64-bit value before storing.
                        if (!word and endianBig(func, .{ .inst = inst })) {
                            try code.append(allocator, encode.rev8(scratch_reg, vr));
                            try code.append(allocator, encode.sd(scratch_reg, base, disp));
                        } else if (word and endianBig(func, .{ .inst = inst })) {
                            return error.Unsupported; // sub-word byte-swap not yet handled
                        } else {
                            try code.append(allocator, intStoreInsn(func, ty, xlen, vr, base, disp));
                        }
                    }
                },
                .prefetch => |pf| if (zicbop) {
                    // `pf.ptr` is already the exact address to prefetch: any model-derived
                    // distance was baked into it as address arithmetic upstream, in the
                    // insertion pass (vulcan-opt/microarch/prefetch.zig), so this lowers
                    // straight to `prefetch.r rs1, 0` with no further arithmetic here. `pf.ptr`
                    // is always recorded as a use (recordUses/usesInInst above), so its defining
                    // instruction already materialized it into an int register.
                    // A spilled prefetch address has no reload path here yet: reject cleanly rather
                    // than panic. Resident in every currently-compiling case (byte-identical).
                    const base = switch (intLocationAt(alloc, pf.ptr, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    try code.append(allocator, encode.prefetch_r(base, 0));
                },
                // Without Zicbop, this hint has nothing to lower to: dropping it here is a
                // correct (if suboptimal) no-op.
                .icmp => |cmp| if (fuse_cmp_branch and fusesIntoNextIf(func, block_insts, inst_idx)) {
                    // Fused compare-and-branch: this integer icmp is the single-use
                    // condition of the immediately-following if, so skip its slt/sltu
                    // materialization entirely. The `.@"if"` case re-checks the same
                    // predicate and emits the native compare-and-branch on these operands,
                    // so the comparison is emitted exactly once.
                } else if (isVector(func, func.valueType(cmp.lhs))) {
                    // As on aarch64, a vector compare gives all-ones or all-zeros per lane.
                    const result = func.instResult(inst).?;
                    const lhs_ty = func.valueType(cmp.lhs);
                    if (vpu or !isLane32x4(func, lhs_ty) or !isLane32x4(func, func.valueType(result))) return error.Unsupported;
                    const float_lanes = isF32x4(func, lhs_ty);
                    const unsigned = !float_lanes and isUnsignedIntVector(func, lhs_ty);
                    const rl = try reloadVector(allocator, &code, alloc, vspill_base, cmp.lhs, inst_pos, vec_op0, spill_scratch1);
                    const rr = try reloadVector(allocator, &code, alloc, vspill_base, cmp.rhs, inst_pos, vec_op1, spill_scratch1);
                    try code.append(allocator, vectorCompare(cmp.op, float_lanes, unsigned, rl, rr));
                    const rd = dstVector(alloc, result, inst_pos, vec_work);
                    try code.append(allocator, encode.vmv_v_x(rd, .x0));
                    try code.append(allocator, encode.addi(scratch_reg, .x0, -1));
                    try code.append(allocator, encode.vmerge_vxm(rd, rd, scratch_reg));
                    try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                } else if (isFloat(func, func.valueType(cmp.lhs))) {
                    // f128 has no `feq`/`flt`/`fle`: the softfp pass rewrites an f128 compare to a
                    // `__*tf2` libcall plus an integer compare-against-zero before isel, so a real f128
                    // compare never reaches here. Reject defensively rather than emit a wrong `_s` op.
                    if (isQuad(func, func.valueType(cmp.lhs))) return error.Unsupported;
                    // Float comparison: float operands, integer (bool) result.
                    const rd = switch (intLocationAt(alloc, func.instResult(inst).?, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const d = is64Float(func, func.valueType(cmp.lhs));
                    const rs1 = try reloadFloat(allocator, &code, alloc, float_spill_base, cmp.lhs, inst_pos, d, fspill0);
                    const rs2 = try reloadFloat(allocator, &code, alloc, float_spill_base, cmp.rhs, inst_pos, d, fspill1);
                    // Native f16 (Zfh): compare the native halves directly (`feq.h`/`flt.h`/`fle.h`).
                    // The s-form compare would misread the NaN-boxed half's upper bits. Software f16
                    // compares its held-as-f32 widening with the s-form, which is exact.
                    const half_native = zfh and isHalf(func, func.valueType(cmp.lhs));
                    const feq = if (half_native) &encode.feq_h else if (d) &encode.feq_d else &encode.feq_s;
                    const flt = if (half_native) &encode.flt_h else if (d) &encode.flt_d else &encode.flt_s;
                    const fle = if (half_native) &encode.fle_h else if (d) &encode.fle_d else &encode.fle_s;
                    switch (cmp.op) {
                        .eq => try code.append(allocator, feq(rd, rs1, rs2)),
                        .lt => try code.append(allocator, flt(rd, rs1, rs2)),
                        .gt => try code.append(allocator, flt(rd, rs2, rs1)),
                        .le => try code.append(allocator, fle(rd, rs1, rs2)),
                        .ge => try code.append(allocator, fle(rd, rs2, rs1)),
                        .ne => {
                            try code.append(allocator, feq(rd, rs1, rs2));
                            try code.append(allocator, encode.xori(rd, rd, 1));
                        },
                    }
                } else {
                    const result = func.instResult(inst).?;
                    const cmp_type = func.valueType(cmp.lhs);
                    const cmp_bits: u32 = if (xlen == 32) intBits(func, cmp_type, xlen) else xlen;
                    const zero_ext = !isSignedInt(func, cmp_type);
                    const rs1 = try extend(allocator, &code, xlen, spill_scratch0, try reloadInt(allocator, &code, alloc, spill_base, cmp.lhs, inst_pos, spill_scratch0), cmp_bits, zero_ext);
                    const rs2 = try extend(allocator, &code, xlen, spill_scratch1, try reloadInt(allocator, &code, alloc, spill_base, cmp.rhs, inst_pos, spill_scratch1), cmp_bits, zero_ext);
                    const rd_loc = intLocationAt(alloc, result, inst_pos);
                    const rd = switch (rd_loc) {
                        .reg => |r| r,
                        .slot => spill_scratch0,
                    };
                    // Pick signed `slt` or unsigned `sltu` from the operand type.
                    const setLt = if (isUnsignedInt(func, func.valueType(cmp.lhs))) &encode.sltu else &encode.slt;
                    switch (cmp.op) {
                        .lt => try code.append(allocator, setLt(rd, rs1, rs2)),
                        .gt => try code.append(allocator, setLt(rd, rs2, rs1)),
                        .ge => {
                            try code.append(allocator, setLt(rd, rs1, rs2));
                            try code.append(allocator, encode.xori(rd, rd, 1));
                        },
                        .le => {
                            try code.append(allocator, setLt(rd, rs2, rs1));
                            try code.append(allocator, encode.xori(rd, rd, 1));
                        },
                        .eq => {
                            try code.append(allocator, encode.sub(rd, rs1, rs2));
                            try code.append(allocator, encode.sltiu(rd, rd, 1));
                        },
                        .ne => {
                            try code.append(allocator, encode.sub(rd, rs1, rs2));
                            try code.append(allocator, encode.sltu(rd, .x0, rd));
                        },
                    }
                    switch (rd_loc) {
                        .reg => {},
                        .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                    }
                },
                .@"if" => |cf| {
                    // Edge arguments require prior critical-edge splitting.
                    if (func.blockArgs(cf.then).len != 0 or func.blockArgs(cf.@"else").len != 0) return error.Unsupported;
                    const thread_edge = caps.tune_c906 and alloc.edge_move_driven and alloc.actions.items.len == 0;
                    var targets = [2]Block{ cf.then.target, cf.@"else".target };
                    if (thread_edge) for (&targets) |*target| {
                        target.* = threadBranchTarget(func, alloc, block, target.*);
                    };
                    // Fused compare-and-branch: when the immediately-preceding instruction
                    // is a single-use integer icmp that is exactly this if's condition (the
                    // same predicate the icmp case used to skip its materialization), branch
                    // on the icmp's two operands directly instead of re-testing a boolean.
                    // The else edge falls through to the jal as usual, and the fixup carries
                    // the chosen branch encoder + both source registers so the offset patch
                    // re-encodes the right instruction.
                    if (inst_idx >= 1 and fuse_cmp_branch and fusesIntoNextIf(func, block_insts, inst_idx - 1)) {
                        const cmp = func.opcode(block_insts[inst_idx - 1]).icmp;
                        const cmp_type = func.valueType(cmp.lhs);
                        const cmp_bits: u32 = if (xlen == 32) intBits(func, cmp_type, xlen) else xlen;
                        const zero_ext = !isSignedInt(func, cmp_type);
                        const rl = if (caps.tune_c906 and isLiteralZero(func, cmp.lhs)) .x0 else try extend(allocator, &code, xlen, spill_scratch0, try reloadInt(allocator, &code, alloc, spill_base, cmp.lhs, inst_pos, spill_scratch0), cmp_bits, zero_ext);
                        const rr = if (caps.tune_c906 and isLiteralZero(func, cmp.rhs)) .x0 else try extend(allocator, &code, xlen, spill_scratch1, try reloadInt(allocator, &code, alloc, spill_base, cmp.rhs, inst_pos, spill_scratch1), cmp_bits, zero_ext);
                        const sel = branchFor(cmp.op, isUnsignedInt(func, func.valueType(cmp.lhs)));
                        const rs1 = if (sel.swap) rr else rl;
                        const rs2 = if (sel.swap) rl else rr;
                        if (thread_edge) try threadSharedMoves(allocator, &code, func, alloc, block, &targets, rs1, rs2);
                        const then_target, const else_target = targets;
                        // Fall-through elision. Then is checked first so a degenerate `if` whose then and
                        // else are both the next block still resolves (branch to then, fall through to
                        // else, both reach the same block). When then is next, invert the branch to target
                        // else and fall through to then, dropping the `jal`. When else is next, keep the
                        // branch to then and drop the `jal` (falling through to else). Relaxation expands
                        // the (possibly inverted) `.cbranch` on its own if the target is far.
                        if (next_block != null and then_target == next_block.?) {
                            const inv = sel.kind.invert();
                            try fixups.append(allocator, .{ .index = code.items.len, .target = else_target, .kind = .{ .cbranch = .{ .kind = inv, .rs1 = rs1, .rs2 = rs2 } } });
                            try code.append(allocator, inv.emit(rs1, rs2, 0));
                            exited = true;
                            break;
                        }
                        try fixups.append(allocator, .{ .index = code.items.len, .target = then_target, .kind = .{ .cbranch = .{ .kind = sel.kind, .rs1 = rs1, .rs2 = rs2 } } });
                        try code.append(allocator, sel.kind.emit(rs1, rs2, 0));
                        if (next_block != null and else_target == next_block.?) {
                            exited = true;
                            break;
                        }
                        try fixups.append(allocator, .{ .index = code.items.len, .target = else_target, .kind = .jal });
                        try code.append(allocator, encode.jal(.x0, 0));
                        exited = true;
                        break;
                    }
                    // A spilled condition (for example an i1 block param used directly as the branch test)
                    // has no reload path here yet: reject cleanly rather than panic. Resident in
                    // every currently-compiling case (byte-identical there).
                    const cond_reg = switch (intLocationAt(alloc, cf.cond, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    if (thread_edge) try threadSharedMoves(allocator, &code, func, alloc, block, &targets, cond_reg, .x0);
                    const then_target, const else_target = targets;
                    // bne cond, x0, then  /  jal x0, else  (offsets patched later). Fall-through elision
                    // mirrors the fused path. When then is next, invert `bne cond, x0` to `beq cond, x0`
                    // targeting else and fall through to then, dropping the `jal`. A `.cbranch{ .beq }`
                    // fixup carries it so relaxation can expand a far else (beq.invert = bne, so the long
                    // form is `bne cond, x0, +8; jal else`, the original skip-and-jump). When else is
                    // next, keep the `bne` to then and drop the `jal`.
                    if (next_block != null and then_target == next_block.?) {
                        try fixups.append(allocator, .{ .index = code.items.len, .target = else_target, .kind = .{ .cbranch = .{ .kind = .beq, .rs1 = cond_reg, .rs2 = .x0 } } });
                        try code.append(allocator, encode.beq(cond_reg, .x0, 0));
                        exited = true;
                        break;
                    }
                    try fixups.append(allocator, .{ .index = code.items.len, .target = then_target, .kind = .{ .branch = cond_reg } });
                    try code.append(allocator, encode.bne(cond_reg, .x0, 0));
                    if (next_block != null and else_target == next_block.?) {
                        exited = true;
                        break;
                    }
                    try fixups.append(allocator, .{ .index = code.items.len, .target = else_target, .kind = .jal });
                    try code.append(allocator, encode.jal(.x0, 0));
                    exited = true;
                    break;
                },
                .call => |c| {
                    // Place arguments. Integer register args (0-7) go through a
                    // parallel move (so a conflicting permutation of a0-a7 is
                    // correct). Spilled integer args load from their slot. Args
                    // past the registers store to an outgoing area below sp. Float
                    // args move directly. A float after the 8th uses the integer
                    // convention (see `incomingStackOffset`). Mixing stack args
                    // with spilled integer args is unsupported.
                    var int_moves: std.ArrayList(RegMove) = .empty;
                    defer int_moves.deinit(allocator);
                    var int_spilled: std.ArrayList(struct { dst: Reg, off: i12 }) = .empty;
                    defer int_spilled.deinit(allocator);
                    var int_stack: std.ArrayList(StackArg) = .empty;
                    defer int_stack.deinit(allocator);
                    var float_moves: std.ArrayList(FloatArgMove) = .empty;
                    defer float_moves.deinit(allocator);
                    const late_float = callFloatArgCount(func, func.valueList(c.args), c.is_variadic, c.num_fixed) > 8;
                    // lp64d variadic rule: an ANONYMOUS float/double argument (index >= num_fixed) is
                    // passed in the next integer a-register (or on the stack), not an f-register. It is
                    // bit-copied out of its f-register with `fmv.x.{w,d}` AFTER the integer permutation
                    // below has read every source (its destination a-register may be another integer
                    // argument's source), so the copies are deferred into this list.
                    var anon_float: std.ArrayList(struct { arg: Value, dst: Reg, d64: bool }) = .empty;
                    defer anon_float.deinit(allocator);
                    var int_i: usize = 0;
                    var float_i: usize = 0;
                    for (func.valueList(c.args), 0..) |arg, arg_idx| {
                        if (isQuad(func, func.valueType(arg))) {
                            // An f128 argument goes by the INTEGER convention in an a-register PAIR: low
                            // half in argReg(int_i), high in argReg(int_i+1). Queue both half-loads into
                            // `int_spilled`, which drains AFTER `parallelMoveInt`, so loading the pair
                            // cannot clobber a not-yet-read source of the integer permutation. Consuming
                            // two integer arg registers shifts every following integer arg by two. The
                            // split (int_i == 7) and all-stack (int_i >= 8) cases are not modeled: fail
                            // closed. Test before the float arms (`isFloat` also matches f128).
                            if (int_i & 1 != 0) int_i += 1; // lp64d: a 2xXLEN arg uses an even-aligned register pair
                            if (int_i + 1 >= 8) return error.Unsupported;
                            const off_lo = quadSlotOff(alloc, quad_spill_base, arg);
                            const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                            try int_spilled.append(allocator, .{ .dst = argReg(int_i), .off = off_lo });
                            try int_spilled.append(allocator, .{ .dst = argReg(int_i + 1), .off = off_hi });
                            int_i += 2;
                            continue;
                        }
                        const anonymous = c.is_variadic and arg_idx >= c.num_fixed;
                        const is_float = isFloat(func, func.valueType(arg));
                        if (is_float and (anonymous or float_i >= 8)) {
                            // Anonymous float/double, or a float with no free fa register: the
                            // integer convention (lp64d), the next a-register or a stack slot.
                            if (isHalf(func, func.valueType(arg))) return error.Unsupported;
                            const d = is64Float(func, func.valueType(arg));
                            if (int_i < 8) {
                                try anon_float.append(allocator, .{ .arg = arg, .dst = argReg(int_i), .d64 = d });
                            } else {
                                try int_stack.append(allocator, .{ .float = .{ .value = arg, .d64 = d } });
                            }
                            if (!anonymous) float_i += 1;
                            int_i += 1;
                        } else if (is_float) {
                            try float_moves.append(allocator, .{ .value = arg, .dst = fargReg(float_i), .d64 = is64Float(func, func.valueType(arg)) });
                            float_i += 1;
                        } else if (int_i < 8) {
                            const dst = argReg(int_i);
                            switch (intLocationAt(alloc, arg, inst_pos)) {
                                .reg => |src| try int_moves.append(allocator, .{ .src = src, .dst = dst }),
                                .slot => |slot| try int_spilled.append(allocator, .{ .dst = dst, .off = @intCast(spill_base + slot * 8) }),
                            }
                            int_i += 1;
                        } else {
                            // Stack argument: must be register-resident for now.
                            try int_stack.append(allocator, .{ .int = switch (intLocationAt(alloc, arg, inst_pos)) {
                                .reg => |r| r,
                                .slot => return error.Unsupported,
                            } });
                            int_i += 1;
                        }
                    }
                    if (int_stack.items.len != 0 and int_spilled.items.len != 0) return error.Unsupported;
                    // A spilled float arg reloads into the scratch, which is never an arg register.
                    // With a float in the integer convention, the fa moves wait until it has read
                    // its source.
                    if (!late_float) try emitFloatArgMoves(allocator, &code, alloc, float_spill_base, inst_pos, fspill0, float_moves.items);

                    // Reserve the outgoing stack-argument area (16-byte aligned) and
                    // store the args into it, before shuffling the register args.
                    const stack_area: i12 = @intCast(alignUp(@intCast(int_stack.items.len * xbytes), 16));
                    // Float reloads after the sp drop read the frame at an offset `stack_area` higher.
                    const moved_base = try shiftedFloatSpillBase(float_spill_base, frame_size, stack_area, late_float or anon_float.items.len != 0 or hasFloatStackArg(int_stack.items));
                    if (stack_area != 0) {
                        try code.append(allocator, encode.addi(.x2, .x2, -stack_area));
                        try storeStackArgs(xlen, allocator, &code, alloc, moved_base, inst_pos, fspill0, int_stack.items);
                    }
                    try parallelMoveInt(allocator, &code, int_moves.items, spill_scratch0);
                    for (int_spilled.items) |s| try code.append(allocator, ldx(xlen, s.dst, .x2, s.off));

                    // Float args in integer a-registers (lp64d): bit-copy each into its a-register
                    // now that the integer permutation has read every source register. The float
                    // source (an f-register or a reload of its spill slot) is untouched by the integer
                    // moves above, so it survives to here.
                    for (anon_float.items) |af| {
                        const src = try reloadFloat(allocator, &code, alloc, moved_base, af.arg, inst_pos, af.d64, fspill0);
                        try code.append(allocator, if (af.d64) encode.fmv_x_d(af.dst, src) else encode.fmv_x_w(af.dst, src));
                    }
                    if (late_float) try emitFloatArgMoves(allocator, &code, alloc, moved_base, inst_pos, fspill0, float_moves.items);

                    // On the et-soc model two callee names are instructions and not calls: the cycle
                    // counter read and the cache line prefetch. The result is in a0 as for a call.
                    if (caps.vpu and std.mem.eql(u8, func.symbolName(c.symbol), et_cycle_counter)) {
                        try code.append(allocator, encode.csrrs(.x10, et_csr_hpmcounter3, .x0));
                    } else if (caps.vpu and std.mem.eql(u8, func.symbolName(c.symbol), et_prefetch)) {
                        try code.append(allocator, encode.addi(.x31, .x0, 0));
                        try code.append(allocator, encode.csrw(et_csr_prefetch_va, .x10));
                    } else {
                        // jal ra, <callee>. The target is a relocation.
                        try relocs.append(allocator, .{ .offset = code.items.len, .symbol = func.symbolName(c.symbol) });
                        try code.append(allocator, encode.jal(.x1, 0));
                    }
                    if (vector_state) try code.append(allocator, encode.vsetivli(.x0, 4, 0xD0));
                    if (stack_area != 0) try code.append(allocator, encode.addi(.x2, .x2, stack_area));

                    // A result returns in a0 / fa0. Route it to its register or slot.
                    if (func.instResult(inst)) |result| {
                        if (isQuad(func, func.valueType(result))) {
                            // An f128 result returns in the a0:a1 pair (low in a0, high in a1). Store
                            // both into the result's class-4 slot. Test before the scalar-float arm.
                            const off_lo = quadSlotOff(alloc, quad_spill_base, result);
                            const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                            try code.append(allocator, encode.sd(.x10, .x2, off_lo));
                            try code.append(allocator, encode.sd(.x11, .x2, off_hi));
                        } else if (isFloat(func, func.valueType(result))) {
                            const d = is64Float(func, func.valueType(result));
                            if (alloc.float.get(result)) |rd| {
                                if (rd != .f10) try code.append(allocator, if (d) encode.fmv_d(rd, .f10) else encode.fmv_s(rd, .f10));
                            } else {
                                // Spilled float result: store the incoming fa0 directly to its slot.
                                try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, .f10);
                            }
                        } else switch (intLocationAt(alloc, result, inst_pos)) {
                            .reg => |rd| if (rd != .x10) try code.append(allocator, encode.addi(rd, .x10, 0)),
                            .slot => |slot| try code.append(allocator, sdx(xlen, .x10, .x2, @intCast(spill_base + slot * 8))),
                        }
                    }
                    if (c.ret_dest) |dest| {
                        // A struct returned in registers. The callee left
                        // each eightbyte in the next return register of its bank (integer a0/a1,
                        // float fa0/fa1). Store them into the frontend destination slot (a frame-
                        // relative alloca, addressed sp-relative like the `.alloca` arm). The return
                        // registers hold the values, so store them straight through sp with no scratch.
                        const doff = slot_offset.get(dest).?;
                        try emitStructRetStoreRV(allocator, &code, c.ret_pieces, c.ret_regs, doff);
                    }
                },
                .struct_new => |sn| {
                    const result = func.instResult(inst).?;
                    if (!isVector(func, func.valueType(result))) return error.Unsupported;
                    const fields = func.valueList(sn.fields);
                    if (vpu) {
                        // No VPU lane-insert instruction exists (`fbcx.ps` broadcasts one
                        // scalar to every lane, it does not insert into one), so the only
                        // pack this pass can prove correct is a memory round trip: a plain
                        // scalar `fsw` per field at consecutive 4-byte offsets in the
                        // reserved vpu_pack_base scratch slot, then one `flw.ps` loads all
                        // 8 lanes at once.
                        if (fields.len != 8) return error.Unsupported;
                        if (isIntVector(func, func.valueType(result))) {
                            // Packed-integer pack: the 8 lane scalars are i32 living in the int
                            // register file (which spills freely via int_spill), so each is stored
                            // with a 32-bit `sw` into the pack scratch. No scalar-float-pool
                            // pressure, unlike the packed-single pack below. A single int scratch
                            // (reused per field) suffices because each field is stored immediately
                            // after it is reloaded.
                            for (fields, 0..) |field, k| {
                                const r = try reloadInt(allocator, &code, alloc, spill_base, field, inst_pos, spill_scratch0);
                                try code.append(allocator, encode.sw(r, .x2, @intCast(vpu_pack_base + k * 4)));
                            }
                        } else {
                            for (fields, 0..) |field, k| {
                                // Each field is stored immediately after it is read, so a single float
                                // spill scratch (reused per field) suffices even when several fields are
                                // spilled at once - the exact case the et-soc VPU SLP path hits.
                                const fr = try reloadFloat(allocator, &code, alloc, float_spill_base, field, inst_pos, false, fspill0);
                                try code.append(allocator, encode.fsw(fr, .x2, @intCast(vpu_pack_base + k * 4)));
                            }
                        }
                        const rd = dstVpuVector(alloc, result, inst_pos, vpu_vec_work);
                        try code.append(allocator, encode.flw_ps(rd, .x2, @intCast(vpu_pack_base)));
                        try storeVpuVector(allocator, &code, alloc, vpu_vspill_base, result, inst_pos, rd);
                    } else {
                        // Pack four scalar floats into a <4 x f32>. Seed lane 0 with the
                        // last field, then slide up inserting the earlier ones. The
                        // slide's vd must not overlap vs2, so alternate result and scratch.
                        // Only float lanes have a pack sequence here.
                        if (fields.len != 4 or isIntVector(func, func.valueType(result))) return error.Unsupported;
                        const rd = dstVector(alloc, result, inst_pos, vec_work); // vec_work if the result is spilled
                        // Each field feeds exactly one slide instruction and the four uses are
                        // sequential (never simultaneously live), so a spilled field reloads into a
                        // single float scratch right before its slide. Byte-identical with no spill.
                        const f3 = try reloadFloat(allocator, &code, alloc, float_spill_base, fields[3], inst_pos, false, fspill0);
                        try code.append(allocator, encode.vfmv_s_f(vector_scratch, f3)); // [f3]
                        const f2 = try reloadFloat(allocator, &code, alloc, float_spill_base, fields[2], inst_pos, false, fspill0);
                        try code.append(allocator, encode.vfslide1up_vf(rd, vector_scratch, f2)); // [f2,f3]
                        const f1 = try reloadFloat(allocator, &code, alloc, float_spill_base, fields[1], inst_pos, false, fspill0);
                        try code.append(allocator, encode.vfslide1up_vf(vector_scratch, rd, f1)); // [f1,f2,f3]
                        const f0 = try reloadFloat(allocator, &code, alloc, float_spill_base, fields[0], inst_pos, false, fspill0);
                        try code.append(allocator, encode.vfslide1up_vf(rd, vector_scratch, f0)); // [f0,f1,f2,f3]
                        try storeVector(allocator, &code, alloc, vspill_base, result, inst_pos, rd, spill_scratch1);
                    }
                },
                .extract => |ex| {
                    if (vpu) {
                        if (ex.index >= 8) return error.Unsupported; // fmvs.x.ps takes a u3 lane index
                        const result = func.instResult(inst).?;
                        const vs = try reloadVpuVector(allocator, &code, alloc, vpu_vspill_base, ex.aggregate, inst_pos, vpu_vec_op0);
                        if (isIntVector(func, func.valueType(ex.aggregate))) {
                            // Packed-integer lane extract: `fmvs.x.ps` lands the i32 lane straight
                            // in a GPR, and for an integer vector that GPR IS the result - no
                            // `fmv.w.x` float move. A spilled result stores from the int scratch
                            // (mirrors the int-arith spill store).
                            const rd_loc = intLocationAt(alloc, result, inst_pos);
                            const rd = switch (rd_loc) {
                                .reg => |r| r,
                                .slot => spill_scratch0,
                            };
                            try code.append(allocator, encode.fmvs_x_ps(rd, vs, @intCast(ex.index)));
                            switch (rd_loc) {
                                .reg => {},
                                .slot => |slot| try code.append(allocator, sdx(xlen, rd, .x2, @intCast(spill_base + slot * 8))),
                            }
                        } else {
                            // Packed-single lane extract: extract to a GPR (`fmvs.x.ps`), then move
                            // its bits into the destination float register (`fmv.w.x`). No direct
                            // VPU-lane-to-FPR move instruction exists, so this two-step,
                            // register-only sequence is the smallest change that stays bit-exact
                            // (fmv.w.x only reads the low 32 bits, so fmvs.x.ps's sign-fill of
                            // the upper 32 is harmless).
                            const d = is64Float(func, func.valueType(result));
                            const rd = dstFloat(alloc, result, inst_pos, fspill0);
                            try code.append(allocator, encode.fmvs_x_ps(spill_scratch0, vs, @intCast(ex.index)));
                            try code.append(allocator, encode.fmv_w_x(rd, spill_scratch0));
                            try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                        }
                    } else {
                        if (isIntVector(func, func.valueType(ex.aggregate))) return error.Unsupported;
                        // Extract a lane to a scalar float. Lane 0 is a direct vfmv.f.s.
                        // a higher lane slides down to lane 0 first.
                        const result = func.instResult(inst).?;
                        const d = is64Float(func, func.valueType(result));
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        const vs = try reloadVector(allocator, &code, alloc, vspill_base, ex.aggregate, inst_pos, vec_op0, spill_scratch1);
                        if (ex.index == 0) {
                            try code.append(allocator, encode.vfmv_f_s(rd, vs));
                        } else {
                            try code.append(allocator, encode.vslidedown_vi(vector_scratch, vs, @intCast(ex.index)));
                            try code.append(allocator, encode.vfmv_f_s(rd, vector_scratch));
                        }
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                    }
                },
                .matmul => |mmv| {
                    // et-soc tensor matmul: `C(m x n) = A(m x k) @ B(k x n)` over arbitrary
                    // compile-time m/n/k, emitted as the pure CSR-write protocol proven correct on
                    // sw-sysemu (the single-tile reference kernel is /tmp/etsoc-build/matmul/mm.s. The
                    // encoders + descriptor packers are in encode.zig). The native output tile is 16
                    // rows x up to 16 cols. The contraction per fma pass (K) is up to 16 fp32 / 32 fp16
                    // / 64 int8 (one 64-byte SCP line holds 16 f32 = 32 f16 = 64 int8). Larger shapes
                    // are handled by a fully compile-time-unrolled tile grid (all straight-line, no
                    // runtime branches, since m/n/k are compile-time constants). A/B element dtype comes
                    // from `mmv.dtype`. C is always 32-bit (fp32 accumulators for fp32/fp16, int32 for
                    // int8/uint8), so the fsw.ps readback is dtype-independent. Only the et-soc VPU
                    // model reaches this path. Every other model (and non-riscv backend) rejects matmul.
                    if (!vpu) return error.Unsupported; // matmul only lowers under the et-soc tensor unit
                    // An embedded matmul saves the int temps x28..x31 as part of its clobber set, but
                    // when the function uses software f16 those same registers are reserved as the
                    // f16 convert scratch (see `temp_regs_f16` and `f16_scratch_*`), so a live f16
                    // conversion around the matmul would collide. Reject this combination cleanly. A
                    // non-embedded matmul (standalone/whole-function) is unaffected. See the brief.
                    if (mmv.embedded and uses_f16) return error.Unsupported;
                    // An embedded matmul saves each clobbered float register with a 32-bit `fsw` (the
                    // et-soc fp32 case, the only width sw-sysemu implements), so a live f64 or 256-bit
                    // VPU vector crossing the op would lose its high bits. Reject cleanly rather than
                    // silently truncate it. fp32-scalar surroundings (the recognizer's target) pass.
                    if (mmv.embedded and functionHasWideFloatValue(func)) return error.Unsupported;
                    const m = mmv.m;
                    const n = mmv.n;
                    const k = mmv.k;
                    // Per-dtype layout. `factor` = elements packed per 4-byte column slot (= K per SCP
                    // line / 16), `elem` = A/B element size in bytes, `tt` = the fma `type` field, `uns`
                    // = tena/tenb_unsigned (uint8 only). Citations: tensors.h `tensor_fma` type field
                    // (fp32=0, fp16->fp32=1, int8->int32=3). sw-sysemu tensors.cpp acols scaling per
                    // dtype (`acols=(field+1)*1|2|4` in tensor_fma32/16a32/ima8a32_execute) and the
                    // signed/unsigned int8 element reads (`ua`/`ub` -> sext8 vs zero-extend, :1499/:1507).
                    const DInfo = struct { tt: encode.TensorType, factor: u32, elem: u32, uns: bool };
                    const di: DInfo = switch (mmv.dtype) {
                        .fp32 => .{ .tt = .fp32, .factor = 1, .elem = 4, .uns = false },
                        .fp16 => .{ .tt = .fp16, .factor = 2, .elem = 2, .uns = false },
                        .int8 => .{ .tt = .int8, .factor = 4, .elem = 1, .uns = false }, // signed: sext8
                        .uint8 => .{ .tt = .int8, .factor = 4, .elem = 1, .uns = true }, // unsigned: zero-extend
                    };
                    // The tensor_quant epilogue only requantizes int32 TenC (fp32/fp16 write fp32
                    // TenC, which the quant transform chain cannot consume). `function.verify`
                    // already rejects a non-int8 dtype paired with a quant, but that is upstream of
                    // this backend. Check it again here so a malformed IR that skipped verify fails
                    // cleanly instead of mis-lowering.
                    const has_quant = mmv.quant != null;
                    if (has_quant and di.tt != .int8) return error.Unsupported;
                    // Defensively re-check the per-column scale length here (like the dtype check
                    // above): the per-tile materialization below indexes `scales[ni*TILE+g]` up to
                    // column n-1, so a scale list shorter than n would read out of bounds. verify
                    // already enforces len == n, but isel must fail cleanly (not panic) on malformed
                    // IR that reaches lowering without verify.
                    if (has_quant) switch (mmv.quant.?.scale) {
                        .scalar => {},
                        .per_column => |h| if (func.scaleList(h).len != n) return error.Unsupported,
                    };
                    // Same defensive re-check for the optional per-column bias: the per-tile
                    // materialization below indexes `bias[ni*TILE+g]` up to column n-1, so a bias
                    // list shorter than n would read out of bounds. verify already enforces
                    // len == n when bias is present. This is the isel-side backstop.
                    if (has_quant) if (mmv.quant.?.bias) |bh| if (func.biasList(bh).len != n) return error.Unsupported;
                    // accumulate=true means real `C += A*B`: the tile grid below preloads the existing
                    // fp32 C tile into TenC (f0..) before the fma passes so the first_pass=0 fma computes
                    // `C_initial + A*B`. That preload only makes sense for the fp32-accumulator dtypes
                    // (fp32, and fp16 which also accumulates into an fp32 TenC). Two combinations are out
                    // of scope for this slice and rejected here cleanly instead of mis-lowering:
                    //   - accumulate + quant: the requant epilogue consumes an int32 TenC and writes
                    //     packed bytes, so preloading an fp32 C into it is meaningless. verify.zig also
                    //     forbids this pairing, but isel must fail cleanly on IR that skipped verify.
                    //   - accumulate + int8/uint8 (di.tt == .int8 covers both, since uint8 uses tt int8):
                    //     the int8 path routes TenC through the tenc2rf copy-to-regfile step (bit 23 on
                    //     the last K-tile), which a C preload would have to interleave with. Not done here.
                    if (mmv.accumulate and has_quant) return error.Unsupported;
                    if (mmv.accumulate and di.tt == .int8) return error.Unsupported;
                    // Bounds: nonzero dims, N a multiple of 4 (the fma b_cols field is `cols/4 - 1`), and
                    // K a multiple of `factor` so every fma pass reads a whole packed column group (the
                    // acols field encodes K/factor, and a partial group has no representation). M is free.
                    if (m == 0 or n == 0 or k == 0) return error.Unsupported;
                    if (n % 4 != 0) return error.Unsupported;
                    if (k % di.factor != 0) return error.Unsupported; // int8 needs K%4==0, fp16 K%2==0
                    const TILE: u16 = 16; // output rows/cols per tile (arows<=16, bcols in {4,8,12,16})
                    const K_TILE: u16 = @intCast(16 * di.factor); // contraction per fma pass: 16/32/64
                    // u32 tile counts: `m + TILE - 1` in u16 would overflow for m >= 65521, panicking
                    // before the cap below could reject it. Widen so absurd dims fail cleanly.
                    const m_tiles: u32 = (@as(u32, m) + TILE - 1) / TILE;
                    const n_tiles: u32 = (@as(u32, n) + TILE - 1) / TILE;
                    const k_tiles: u32 = (@as(u32, k) + K_TILE - 1) / K_TILE;
                    // Code-size cap: compile-time unrolling emits O(m_tiles*n_tiles*k_tiles) tensor
                    // passes (plus per-row staging copies for unaligned dims), so a huge matrix would
                    // blow up the instruction stream. Cap the total tile-pass count. Beyond it,
                    // runtime-loop tiling (a deferred follow-up) is needed, so reject cleanly. The
                    // product is computed in u64 so it cannot overflow before the cap rejects it.
                    if (@as(u64, m_tiles) * n_tiles * k_tiles > 64) return error.Unsupported;

                    // The lowering clobbers a fixed set of scratch registers: x6 (the reserved
                    // descriptor scratch), x31 (load stride|id + address/lane temp), x5 (sub-tile
                    // pointer), x7 (staging word copy), x28 (64-aligned staging base). The a/b/c
                    // pointers must be register-resident (the raw `alloc.int.get`). How they must
                    // relate to the scratch set differs by embedded-ness and is handled just below.
                    const a_reg = switch (intLocationAt(alloc, mmv.a, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const b_reg = switch (intLocationAt(alloc, mmv.b, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const c_reg = switch (intLocationAt(alloc, mmv.c, inst_pos)) {
                        .reg => |r| r,
                        .slot => return error.Unsupported,
                    };
                    const desc = scratch_reg; // x6, the descriptor-build scratch
                    const addr_scratch: Reg = .x5; // sub-tile / source-row pointer
                    const copy_tmp: Reg = .x7; // staging word-copy temp
                    const stage_ptr: Reg = .x28; // 64-byte-aligned staging base
                    const stride_reg: Reg = .x31; // load stride|id, and store address/lane temp
                    // Non-embedded (standalone/whole-function) matmul: a/b/c must already live outside
                    // the scratch set. They arrive in arg registers a0..a2 and never move, so this
                    // holds in practice. A conflicting allocation is rejected rather than clobbered.
                    // Embedded matmul drops this gate: it copies a/b/c into the dedicated holder
                    // registers below (saved/restored around the op), so their starting placement,
                    // even inside the scratch set, cannot be clobbered.
                    if (!mmv.embedded) {
                        for ([_]Reg{ a_reg, b_reg, c_reg }) |r| {
                            if (r == desc or r == addr_scratch or r == copy_tmp or r == stage_ptr or r == stride_reg) return error.Unsupported;
                        }
                    }
                    // The A/B/C base pointers used throughout the tile grid below: the holder registers
                    // for an embedded matmul (stable across every clobber), the raw allocated registers
                    // otherwise. For a non-embedded matmul these are exactly a_reg/b_reg/c_reg, so the
                    // emitted bytes are byte-identical to before this field existed.
                    const base_a = if (mmv.embedded) matmul_holder_a else a_reg;
                    const base_b = if (mmv.embedded) matmul_holder_b else b_reg;
                    const base_c = if (mmv.embedded) matmul_holder_c else c_reg;

                    // Staging (a stack scratch is needed) when A's memory row pitch k*elem is not a
                    // multiple of 64 (`emitMatmulLoadSubtile` can't do a direct strided load), or B
                    // needs it. fp32 B stages when n*4 is not 64-aligned (n%16!=0), and fp16/int8 B
                    // always stages because its SCP layout is the K-interleaved transpose-pack
                    // (`emitMatmulLoadBPacked`), never a direct copy of row-major memory.
                    const needs_stage = ((@as(u64, k) * di.elem) % 64 != 0) or (di.factor > 1) or (n % 16 != 0);

                    // The float registers this op clobbers: TenC row i lives in f(2i)/f(2i+1) and the
                    // widest tile has min(16, m) rows, so f0..f(2*min(16,m)-1) are written by the fma
                    // readback. An embedded matmul saves exactly these on entry and restores them on
                    // exit with 32-bit `fsw`/`flw` (see `matmul_save_float_bytes`): the low 32 bits
                    // are the whole value for the fp32 TenC and every et-soc scalar float (the
                    // validated case), and they are what the sw-sysemu oracle supports (it lacks the
                    // 64-bit `fld`/`fsd` doubleword forms). A live f64 or 256-bit VPU vector across an
                    // embedded matmul would need a wider save, so `functionHasWideFloatValue` rejects
                    // that combination above rather than truncating the high bits.
                    // (@min narrows to a 0..16 type, so widen to u16 BEFORE the *2 or it overflows.)
                    const fsave_cnt: u16 = 2 * @as(u16, @min(@as(u16, 16), m));

                    // Embedded save prologue: preserve every register this op clobbers, then relocate
                    // a/b/c into the holder registers via the stack (a memory round-trip is immune to
                    // aliasing between the a/b/c source registers and the holder destinations). Slot
                    // offsets follow `matmul_save_base`'s documented layout.
                    if (mmv.embedded) {
                        const sb: i12 = @intCast(matmul_save_base);
                        // 1. clobbered int scratch temps (x6 is reserved-never-allocated, so no value
                        // is ever live in it and it needs no save).
                        try code.append(allocator, encode.sd(addr_scratch, .x2, sb + 0)); // x5
                        try code.append(allocator, encode.sd(copy_tmp, .x2, sb + 8)); // x7
                        try code.append(allocator, encode.sd(stage_ptr, .x2, sb + 16)); // x28
                        try code.append(allocator, encode.sd(stride_reg, .x2, sb + 24)); // x31
                        // 2. the holder registers' incoming (possibly live-across) values.
                        try code.append(allocator, encode.sd(matmul_holder_a, .x2, sb + 32)); // x29
                        try code.append(allocator, encode.sd(matmul_holder_b, .x2, sb + 40)); // x30
                        try code.append(allocator, encode.sd(matmul_holder_c, .x2, sb + 48)); // x9
                        // 3. capture the a/b/c pointers into transfer slots (sources still intact:
                        // nothing above overwrote an allocatable register).
                        try code.append(allocator, encode.sd(a_reg, .x2, sb + 56));
                        try code.append(allocator, encode.sd(b_reg, .x2, sb + 64));
                        try code.append(allocator, encode.sd(c_reg, .x2, sb + 72));
                        // 4. clobbered float TenC registers f0..f(fsave_cnt-1), 32-bit fsw each.
                        const fbase: i12 = @intCast(matmul_save_base + matmul_save_int_bytes);
                        var fi: u16 = 0;
                        while (fi < fsave_cnt) : (fi += 1) {
                            try code.append(allocator, encode.fsw(@fromBackingInt(@intCast(@as(u5, @intCast(fi)))), .x2, fbase + @as(i12, @intCast(fi * 4))));
                        }
                        // 5. load a/b/c into the holders (via memory, so no aliasing hazard).
                        try code.append(allocator, encode.ld(matmul_holder_a, .x2, sb + 56));
                        try code.append(allocator, encode.ld(matmul_holder_b, .x2, sb + 64));
                        try code.append(allocator, encode.ld(matmul_holder_c, .x2, sb + 72));
                    }

                    // Enable all 8 packed lanes: M0 = 0xff, needed for the fsw.ps readback below
                    // (mm.s line 17). The general vpu mask preamble only fires when the function has
                    // vpu vector values, which a matmul-only function does not, so emit it here. A
                    // duplicate write in a mixed function is a harmless idempotent re-set of M0.
                    try code.append(allocator, encode.mov_m_x(0, .x0, 0xFF));

                    // Enable the L1 scratchpad: mcache_control 0 -> 1 -> 3 (mm.s lines 10-14). Writing
                    // 3 directly is a silent no-op, so the two-step sequence is mandatory. Done once.
                    try loadImm32(allocator, &code, desc, 1);
                    try code.append(allocator, encode.csrw(encode.CSR_MCACHE_CONTROL, desc));
                    try loadImm32(allocator, &code, desc, 3);
                    try code.append(allocator, encode.csrw(encode.CSR_MCACHE_CONTROL, desc));

                    // Compute the 64-byte-aligned staging base once (if any load stages, or quant
                    // needs it for the replicated-scale staging line below, or an accumulate preload
                    // needs it to stage a 4-col C remainder): round sp + matmul_stage_base up to 64.
                    // The reserved region has 63 bytes of slack. `mmv.accumulate and !has_quant` is the
                    // exact gate the C-tile preload uses below, so stage_ptr is valid whenever that
                    // preload's staged-remainder path can fire (accumulate+quant was rejected above, so
                    // this reduces to plain accumulate here, but the explicit form keeps the two gates
                    // textually identical).
                    if (needs_stage or has_quant or (mmv.accumulate and !has_quant)) {
                        try code.append(allocator, encode.addi(stage_ptr, .x2, @intCast(matmul_stage_base)));
                        try code.append(allocator, encode.addi(stage_ptr, stage_ptr, 63));
                        try code.append(allocator, encode.andi(stage_ptr, stage_ptr, -64));
                    }

                    // BASE SCP line for the matmul-quant epilogue's inputs. L1 SCP has 48 lines
                    // (0..47). A/B tiles use at most lines 0..31 (A occupies 0..rows-1, B occupies
                    // rows..rows+15), so line 40 never collides with a live A/B tile. Up to 3
                    // consecutive lines starting here (40, 41, 42) hold, in read order, the
                    // optional per-column bias, the scale (scalar-replicated or per-column), and
                    // the optional per-tensor zero-point (also replicated): `packTensorQuant`'s
                    // `scp_loc` field names only this base line, and the tensor unit auto-advances
                    // it by one after each SCP-reading transform in the chain, so the chain order
                    // below must match the load order here exactly.
                    const QUANT_SCP: u6 = 40;

                    // Per-operand signedness: `mmv.input_signs`, when present, overrides di.uns
                    // independently for A and B (mixed uint8-A x int8-B and vice versa). verify.zig
                    // only allows input_signs paired with dtype == .int8, so di.tt is always .int8
                    // here and every other dtype-derived field above (factor/elem/K-tiling/B
                    // transpose-pack/tenc2rf) is unaffected. Only the two `ua`/`ub` bits packed into
                    // the fma descriptor change. Constant for the whole matmul, hoisted above the tile grid.
                    const a_uns = if (mmv.input_signs) |s| s.a_unsigned else di.uns;
                    const b_uns = if (mmv.input_signs) |s| s.b_unsigned else di.uns;

                    // Compile-time-unrolled tile grid: for each output tile (mi, ni), accumulate the K
                    // slices (ki) into TenC (f0..f31, row i in f(2i)/f(2i+1)), then store the tile.
                    var mi: u16 = 0;
                    while (mi < m_tiles) : (mi += 1) {
                        const rows = @min(TILE, m - mi * TILE); // output rows in this tile
                        var ni: u16 = 0;
                        while (ni < n_tiles) : (ni += 1) {
                            const cols = @min(TILE, n - ni * TILE); // output cols (a multiple of 4)
                            std.debug.assert(cols % 4 == 0);

                            // C-tile preload for accumulate=true (fp32/fp16 only, non-quant). TenC row
                            // i lives in f(2i)/f(2i+1). The (ki==0) fma below runs with first_pass=0
                            // whenever accumulate is set, so it computes `TenC += A*B` onto whatever
                            // TenC holds. Loading the existing C tile into those same FREGS first is
                            // what turns the op into real `C += A*B`. This is the exact reverse of the
                            // non-quant C-store below (full 8-col groups <-> fsw.ps, 4-col remainder <->
                            // scalar lane stores), and it is fully gated so accumulate=false emits zero
                            // preload bytes (byte-identical to before this field had real semantics).
                            // fp16 needs no special case: a fp16-input matmul writes an fp32 C tile (the
                            // accumulator is fp32 in float registers), so its C in memory is fp32 and this exact
                            // fp32 flw.ps path preloads it.
                            if (mmv.accumulate and !has_quant) {
                                const full_groups = cols / 8;
                                const has_rem = (cols % 8) == 4;
                                var i: u16 = 0;
                                while (i < rows) : (i += 1) {
                                    // Same C row address the store builds: R = mi*TILE+i, col base
                                    // ni*TILE, byte stride n*4. desc (x6) = base_c + byte offset.
                                    const c_off = (@as(u64, mi) * TILE + i) * n * 4 + @as(u64, ni) * TILE * 4;
                                    try loadImm64(allocator, &code, stride_reg, c_off);
                                    try code.append(allocator, encode.add(desc, base_c, stride_reg));
                                    // Full 8-col groups: one flw.ps each (256-bit, 8 valid f32 = 32
                                    // bytes, no overhang since a full group is 8 valid columns), into
                                    // f(2i+g), the same reg the store's fsw.ps reads back.
                                    var g: u16 = 0;
                                    while (g < full_groups) : (g += 1) {
                                        const freg: encode.FReg = @fromBackingInt(@intCast(@as(u5, @intCast(i * 2 + g))));
                                        try code.append(allocator, encode.flw_ps(freg, desc, @intCast(g * 32)));
                                    }
                                    if (has_rem) {
                                        // 4-col remainder: a direct 8-lane flw.ps here would read 4
                                        // valid C words plus 4 words past this C row (into the next row,
                                        // or past C's end at the last row) = a potential page fault. So
                                        // stage the 4 valid words into the 64-aligned scratch (scalar
                                        // lw/sw, in-bounds) and flw.ps all 8 lanes from the scratch. The
                                        // upper 4 lanes read staging leftovers, which is harmless: the
                                        // 4-col fma only computes lanes 0..3 and the 4-col store only
                                        // writes lanes 0..3, so the leftover upper lanes are never used.
                                        const rem_freg: encode.FReg = @fromBackingInt(@intCast(@as(u5, @intCast(i * 2 + full_groups))));
                                        const base_col = full_groups * 8;
                                        var lane: u16 = 0;
                                        while (lane < 4) : (lane += 1) {
                                            try code.append(allocator, encode.lw(copy_tmp, desc, @intCast((base_col + lane) * 4)));
                                            try code.append(allocator, encode.sw(copy_tmp, stage_ptr, @intCast(lane * 4)));
                                        }
                                        try code.append(allocator, encode.flw_ps(rem_freg, stage_ptr, 0));
                                    }
                                }
                            }

                            var ki: u16 = 0;
                            while (ki < k_tiles) : (ki += 1) {
                                const kslice = @min(K_TILE, k - ki * K_TILE); // contracted dim this pass (multiple of factor)

                                // Load A sub-tile: `rows` rows x `kslice` elements, real A row pitch
                                // k*elem, base = a + (mi*TILE)*(k*elem) + (ki*K_TILE)*elem, row-major
                                // into SCP lines 0..rows-1 (A is row-major for every dtype).
                                const a_off = @as(u64, mi) * TILE * k * di.elem + @as(u64, ki) * K_TILE * di.elem;
                                try emitMatmulLoadSubtile(allocator, &code, base_a, a_off, @as(u64, k) * di.elem, rows, kslice, di.elem, 0, 0, stage_ptr, addr_scratch, copy_tmp, desc, stride_reg);

                                // Load B sub-tile into SCP lines rows.. . fp32: one row per line
                                // (row-major, `kslice` lines). fp16/int8: the K-interleaved
                                // transpose-pack (`kslice/factor` lines). B memory base = b +
                                // (ki*K_TILE)*(n*elem) + (ni*TILE)*elem, pitch n*elem.
                                const b_off = @as(u64, ki) * K_TILE * n * di.elem + @as(u64, ni) * TILE * di.elem;
                                if (di.factor == 1) {
                                    try emitMatmulLoadSubtile(allocator, &code, base_b, b_off, @as(u64, n) * di.elem, kslice, cols, di.elem, @intCast(rows), 1, stage_ptr, addr_scratch, copy_tmp, desc, stride_reg);
                                } else {
                                    try emitMatmulLoadBPacked(allocator, &code, base_b, b_off, @as(u64, n) * di.elem, di.elem, di.factor, kslice, cols, @intCast(rows), 1, stage_ptr, addr_scratch, copy_tmp, desc, stride_reg);
                                }

                                // tensor_fma: reads A from SCP line 0, B from SCP line `rows`. The
                                // a_cols field is K/factor (tensors.cpp scales it back by `factor`).
                                // type + tena/tenb_unsigned come from the dtype. first_pass is set on the
                                // first K slice (fresh TenC = A*B). Later slices accumulate (TenC += A*B)
                                // into the same registers. An accumulate op forces the first slice to
                                // accumulate onto whatever TenC held (true C-memory accumulation is unused).
                                const first_pass = (ki == 0) and !mmv.accumulate;
                                // packTensorFma's a_cols param is the pre-decrement count (it packs
                                // a_cols-1 into the field). Passing kslice/factor makes the field
                                // kslice/factor-1, which tensors.cpp scales as (field+1)*factor = kslice.
                                const a_cols_arg: u5 = @intCast(kslice / di.factor);
                                // bit 23 (packTensorFma's `tenc_in_mem`) is reinterpreted by the int8
                                // path: tensors.cpp `tensor_ima8a32_execute` accumulates into the
                                // internal TenC and copies it to the vector regfile (float registers, which the
                                // fsw.ps readback reads) only when this bit ("tenc2rf") is set on the
                                // last internal K iteration. fp32/fp16 write float registers directly and ignore
                                // the bit. So set it for int8/uint8 on the final K-tile only (0 on
                                // intermediate tiles so they keep accumulating in TenC). fp32/fp16 leave
                                // it 0 (fp32 thus stays byte-identical).
                                const tenc_to_rf = (di.tt == .int8) and (ki == k_tiles - 1);
                                const fma_desc = encode.packTensorFma(di.tt, @intCast(rows), a_cols_arg, @intCast(cols), 0, 0, @intCast(rows), tenc_to_rf, a_uns, b_uns, first_pass);
                                try loadImm64(allocator, &code, desc, fma_desc);
                                try code.append(allocator, encode.csrw(encode.CSR_TENSOR_FMA, desc));
                                try loadImm32(allocator, &code, desc, @intCast(encode.TENSOR_WAIT_FMA));
                                try code.append(allocator, encode.csrw(encode.CSR_TENSOR_WAIT, desc));
                            }

                            if (has_quant) {
                                // Materialize + load this tile's quant inputs into consecutive SCP
                                // lines starting at QUANT_SCP, in read order (bias, then scale, then
                                // zero-point): the tensor unit auto-advances its internal scp_loc by
                                // one after every SCP-reading transform in the chain built below, so
                                // whichever transform reads a given line must be the Nth one in the
                                // chain if this line is loaded Nth here. Uniform per-tile loading for
                                // both scalar and per_column scale (the scalar case now redundantly
                                // re-replicates the same bits every tile - a tiny, harmless waste of
                                // instructions, not correctness) keeps this block a single, simple
                                // shape instead of a pre-loop/per-tile split.
                                const q = mmv.quant.?;
                                var scp_line: u6 = QUANT_SCP;
                                // 1. bias (per-column int32), if present: column (ni*TILE + g)'s bias
                                // in slot g, one line, read by i32_add_row before the scale.
                                if (q.bias) |bh| {
                                    const bias = func.biasList(bh);
                                    var g: u16 = 0;
                                    while (g < cols) : (g += 1) {
                                        try loadImm32(allocator, &code, desc, @bitCast(bias[@as(usize, ni) * TILE + g]));
                                        try code.append(allocator, encode.sw(desc, stage_ptr, @intCast(g * 4)));
                                    }
                                    try emitQuantScpLineLoad(allocator, &code, scp_line, stage_ptr, desc, stride_reg);
                                    scp_line += 1;
                                }
                                // 2. scale: scalar broadcasts one fp32 bit pattern to all 16 slots.
                                // per_column loads this tile's `cols` scales, column-indexed like bias.
                                switch (q.scale) {
                                    .scalar => |scale_bits| {
                                        var w: u16 = 0;
                                        while (w < 16) : (w += 1) {
                                            try loadImm32(allocator, &code, desc, scale_bits);
                                            try code.append(allocator, encode.sw(desc, stage_ptr, @intCast(w * 4)));
                                        }
                                    },
                                    .per_column => |h| {
                                        const scales = func.scaleList(h); // n words, one fp32-bit scale per output column
                                        var g: u16 = 0;
                                        while (g < cols) : (g += 1) {
                                            try loadImm32(allocator, &code, desc, scales[@as(usize, ni) * TILE + g]);
                                            try code.append(allocator, encode.sw(desc, stage_ptr, @intCast(g * 4)));
                                        }
                                    },
                                }
                                try emitQuantScpLineLoad(allocator, &code, scp_line, stage_ptr, desc, stride_reg);
                                scp_line += 1;
                                // 3. zero-point (per-tensor int32), if nonzero: replicated across all
                                // 16 slots (it is the same value for every column), read by the second
                                // i32_add_row after the int32 requantize.
                                if (q.zero_point != 0) {
                                    var w: u16 = 0;
                                    while (w < 16) : (w += 1) {
                                        try loadImm32(allocator, &code, desc, @bitCast(q.zero_point));
                                        try code.append(allocator, encode.sw(desc, stage_ptr, @intCast(w * 4)));
                                    }
                                    try emitQuantScpLineLoad(allocator, &code, scp_line, stage_ptr, desc, stride_reg);
                                    scp_line += 1;
                                }
                            }

                            if (has_quant) {
                                // Requantize this tile's int32 TenC in place to a packed byte:
                                // (bias?) -> (relu?) -> *scale -> round -> (zero_point?) ->
                                // sat[u]int8 -> pack. start_reg is 0 because every tile's TenC is
                                // f0-based (the fma above always writes f0..). The col/row fields
                                // encode this tile's cols/rows. scp_loc is QUANT_SCP, the first of
                                // the (up to 3) lines loaded just above, matched in order.
                                const q = mmv.quant.?;
                                var chain: [10]encode.QuantTransform = @splat(.last);
                                var ci: usize = 0;
                                if (q.bias != null) { // reads SCP[QUANT_SCP]
                                    chain[ci] = .i32_add_row;
                                    ci += 1;
                                }
                                if (q.relu) {
                                    chain[ci] = .i32_relu;
                                    ci += 1;
                                }
                                chain[ci] = .i32_to_f32;
                                ci += 1;
                                chain[ci] = .fp32_mul_row; // reads the next SCP line (the scale)
                                ci += 1;
                                chain[ci] = .f32_to_i32;
                                ci += 1;
                                if (q.zero_point != 0) { // reads the next SCP line (the zero-point)
                                    chain[ci] = .i32_add_row;
                                    ci += 1;
                                }
                                // Signed int8 or unsigned uint8 output: same pack step either way,
                                // only the saturating clamp range differs.
                                chain[ci] = switch (q.out) {
                                    .i8 => .satint8,
                                    .u8 => .satuint8,
                                };
                                ci += 1;
                                chain[ci] = .pack_128b;
                                ci += 1;
                                const col_field: u2 = @intCast(cols / 4 - 1);
                                const row_field: u4 = @intCast(rows - 1);
                                const qdesc = encode.packTensorQuant(0, col_field, row_field, QUANT_SCP, chain);
                                try loadImm64(allocator, &code, desc, qdesc);
                                try code.append(allocator, encode.csrw(encode.CSR_TENSOR_QUANT, desc));
                                try loadImm32(allocator, &code, desc, @intCast(encode.TENSOR_WAIT_QUANT));
                                try code.append(allocator, encode.csrw(encode.CSR_TENSOR_WAIT, desc));
                            }

                            if (has_quant) {
                                // 8-bit output (signed int8 or unsigned uint8, per quant.out): C is
                                // row-major bytes (stride n). After pack_128b, row i's `cols` results
                                // are packed in the low `cols` bytes of the even reg f(2i) = cols/4
                                // words (lanes 0..cols/4-1). The store is byte-identical for either
                                // signedness (bytes are bytes). Extract each word and store it. cols
                                // is always a multiple of 4, so there is no sub-word remainder.
                                var i: u16 = 0;
                                while (i < rows) : (i += 1) {
                                    const c_off = (@as(u64, mi) * TILE + i) * n + @as(u64, ni) * TILE; // bytes, int8 stride n
                                    try loadImm64(allocator, &code, stride_reg, c_off);
                                    try code.append(allocator, encode.add(desc, base_c, stride_reg));
                                    const freg: encode.FReg = @fromBackingInt(@intCast(@as(u5, @intCast(i * 2)))); // even reg holds the packed row
                                    var g: u16 = 0;
                                    while (g < cols / 4) : (g += 1) {
                                        try code.append(allocator, encode.fmvs_x_ps(stride_reg, freg, @intCast(g)));
                                        try code.append(allocator, encode.sw(stride_reg, desc, @intCast(g * 4)));
                                    }
                                }
                            } else {
                                // Store the completed output tile from TenC to real row-major C. TenC row i
                                // is f(2i) [cols 0..7] and f(2i+1) [cols 8..15]. Each full 8-column group is
                                // one fsw.ps (exactly 8 f32 = 32 bytes, no overhang since all 8 are valid).
                                // A trailing 4-column remainder (cols % 8 == 4) is written with 4 scalar
                                // lane stores, because fsw.ps always writes 8 lanes and would clobber the
                                // next row / past the end of C. c row R = mi*TILE+i, col base = ni*TILE.
                                const full_groups = cols / 8;
                                const has_rem = (cols % 8) == 4;
                                var i: u16 = 0;
                                while (i < rows) : (i += 1) {
                                    const c_off = (@as(u64, mi) * TILE + i) * n * 4 + @as(u64, ni) * TILE * 4;
                                    // Build the row's C address into `desc` (x6). x31 holds the offset first.
                                    try loadImm64(allocator, &code, stride_reg, c_off);
                                    try code.append(allocator, encode.add(desc, base_c, stride_reg));
                                    var g: u16 = 0;
                                    while (g < full_groups) : (g += 1) {
                                        const freg: encode.FReg = @fromBackingInt(@intCast(@as(u5, @intCast(i * 2 + g))));
                                        try code.append(allocator, encode.fsw_ps(freg, desc, @intCast(g * 32)));
                                    }
                                    if (has_rem) {
                                        const rem_freg: encode.FReg = @fromBackingInt(@intCast(@as(u5, @intCast(i * 2 + full_groups))));
                                        const base_col = full_groups * 8;
                                        var lane: u16 = 0;
                                        while (lane < 4) : (lane += 1) {
                                            try code.append(allocator, encode.fmvs_x_ps(stride_reg, rem_freg, @intCast(lane)));
                                            try code.append(allocator, encode.sw(stride_reg, desc, @intCast((base_col + lane) * 4)));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Embedded restore epilogue: the tile grid has finished writing C, so restore
                    // every register saved above, leaving the whole register file exactly as the op
                    // found it (a/b/c holders last, back to their incoming values). Mirrors the save
                    // prologue's layout. M0 is not restored: it is a function-wide 0xFF invariant (the
                    // vpu preamble sets it) that this op only ever re-sets to the same 0xFF.
                    if (mmv.embedded) {
                        const sb: i12 = @intCast(matmul_save_base);
                        const fbase: i12 = @intCast(matmul_save_base + matmul_save_int_bytes);
                        var fi: u16 = 0;
                        while (fi < fsave_cnt) : (fi += 1) {
                            try code.append(allocator, encode.flw(@fromBackingInt(@intCast(@as(u5, @intCast(fi)))), .x2, fbase + @as(i12, @intCast(fi * 4))));
                        }
                        try code.append(allocator, encode.ld(addr_scratch, .x2, sb + 0)); // x5
                        try code.append(allocator, encode.ld(copy_tmp, .x2, sb + 8)); // x7
                        try code.append(allocator, encode.ld(stage_ptr, .x2, sb + 16)); // x28
                        try code.append(allocator, encode.ld(stride_reg, .x2, sb + 24)); // x31
                        try code.append(allocator, encode.ld(matmul_holder_a, .x2, sb + 32)); // x29
                        try code.append(allocator, encode.ld(matmul_holder_b, .x2, sb + 40)); // x30
                        try code.append(allocator, encode.ld(matmul_holder_c, .x2, sb + 48)); // x9
                    }
                },
                .call_indirect => |cl| {
                    // A variadic call through a function pointer is not supported yet. Fail
                    // closed instead of routing an anonymous float argument to an fa-register,
                    // which would miscompile silently.
                    if (cl.is_variadic) return error.Unsupported;
                    // Indirect call through a function pointer: identical
                    // argument setup to the direct `.call` case above, except the target is a
                    // value (`cl.target`), not a relocatable symbol, and the branch is `jalr`
                    // (through a register) instead of `jal` (through a relocation).
                    //
                    // Stage the target into ra before the argument moves, which can write over
                    // a0-a7, x6 and any temporary that holds an argument. The call writes ra
                    // after it reads the target, and a function that calls saves ra already, so
                    // the staging needs no register save of its own.
                    const target_raw = try reloadInt(allocator, &code, alloc, spill_base, cl.target, inst_pos, .x1);
                    if (target_raw != .x1) try code.append(allocator, encode.addi(.x1, target_raw, 0)); // mv
                    const target_reg: Reg = .x1;

                    var int_moves: std.ArrayList(RegMove) = .empty;
                    defer int_moves.deinit(allocator);
                    var int_spilled: std.ArrayList(struct { dst: Reg, off: i12 }) = .empty;
                    defer int_spilled.deinit(allocator);
                    var int_stack: std.ArrayList(StackArg) = .empty;
                    defer int_stack.deinit(allocator);
                    // See the direct `.call` arm: a float after the 8th uses the integer convention.
                    var late_moves: std.ArrayList(struct { arg: Value, dst: Reg, d64: bool }) = .empty;
                    defer late_moves.deinit(allocator);
                    var float_moves: std.ArrayList(FloatArgMove) = .empty;
                    defer float_moves.deinit(allocator);
                    const late_float = callFloatArgCount(func, func.valueList(cl.args), false, 0) > 8;
                    var int_i: usize = 0;
                    var float_i: usize = 0;
                    for (func.valueList(cl.args)) |arg| {
                        if (isQuad(func, func.valueType(arg))) {
                            // An f128 argument goes by the INTEGER convention in an a-register PAIR (low
                            // half in argReg(int_i), high in argReg(int_i+1)). Queue both half-loads into
                            // `int_spilled` (drained after `parallelMoveInt`), consuming two integer arg
                            // registers. The split/all-stack cases are not modeled: fail closed. Test
                            // before the float arm (`isFloat` also matches f128).
                            if (int_i & 1 != 0) int_i += 1; // lp64d: a 2xXLEN arg uses an even-aligned register pair
                            if (int_i + 1 >= 8) return error.Unsupported;
                            const off_lo = quadSlotOff(alloc, quad_spill_base, arg);
                            const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                            try int_spilled.append(allocator, .{ .dst = argReg(int_i), .off = off_lo });
                            try int_spilled.append(allocator, .{ .dst = argReg(int_i + 1), .off = off_hi });
                            int_i += 2;
                            continue;
                        }
                        if (isFloat(func, func.valueType(arg)) and float_i >= 8) {
                            if (isHalf(func, func.valueType(arg))) return error.Unsupported;
                            const d = is64Float(func, func.valueType(arg));
                            if (int_i < 8) {
                                try late_moves.append(allocator, .{ .arg = arg, .dst = argReg(int_i), .d64 = d });
                            } else {
                                try int_stack.append(allocator, .{ .float = .{ .value = arg, .d64 = d } });
                            }
                            float_i += 1;
                            int_i += 1;
                        } else if (isFloat(func, func.valueType(arg))) {
                            try float_moves.append(allocator, .{ .value = arg, .dst = fargReg(float_i), .d64 = is64Float(func, func.valueType(arg)) });
                            float_i += 1;
                        } else if (int_i < 8) {
                            const dst = argReg(int_i);
                            switch (intLocationAt(alloc, arg, inst_pos)) {
                                .reg => |src| try int_moves.append(allocator, .{ .src = src, .dst = dst }),
                                .slot => |slot| try int_spilled.append(allocator, .{ .dst = dst, .off = @intCast(spill_base + slot * 8) }),
                            }
                            int_i += 1;
                        } else {
                            // Stack argument: must be register-resident for now.
                            try int_stack.append(allocator, .{ .int = switch (intLocationAt(alloc, arg, inst_pos)) {
                                .reg => |r| r,
                                .slot => return error.Unsupported,
                            } });
                            int_i += 1;
                        }
                    }
                    if (int_stack.items.len != 0 and int_spilled.items.len != 0) return error.Unsupported;
                    if (!late_float) try emitFloatArgMoves(allocator, &code, alloc, float_spill_base, inst_pos, fspill0, float_moves.items);

                    const stack_area: i12 = @intCast(alignUp(@intCast(int_stack.items.len * xbytes), 16));
                    const moved_base = try shiftedFloatSpillBase(float_spill_base, frame_size, stack_area, late_float);
                    if (stack_area != 0) {
                        try code.append(allocator, encode.addi(.x2, .x2, -stack_area));
                        try storeStackArgs(xlen, allocator, &code, alloc, moved_base, inst_pos, fspill0, int_stack.items);
                    }
                    try parallelMoveInt(allocator, &code, int_moves.items, spill_scratch0);
                    for (int_spilled.items) |s| try code.append(allocator, ldx(xlen, s.dst, .x2, s.off));
                    for (late_moves.items) |lm| {
                        const src = try reloadFloat(allocator, &code, alloc, moved_base, lm.arg, inst_pos, lm.d64, fspill0);
                        try code.append(allocator, if (lm.d64) encode.fmv_x_d(lm.dst, src) else encode.fmv_x_w(lm.dst, src));
                    }
                    if (late_float) try emitFloatArgMoves(allocator, &code, alloc, moved_base, inst_pos, fspill0, float_moves.items);

                    // jalr ra, target_reg, 0. Unlike `jal` (a relocatable direct call), the
                    // target is a runtime value already resolved into `target_reg` above.
                    try code.append(allocator, encode.jalr(.x1, target_reg, 0));
                    if (vector_state) try code.append(allocator, encode.vsetivli(.x0, 4, 0xD0));
                    if (stack_area != 0) try code.append(allocator, encode.addi(.x2, .x2, stack_area));

                    // A result returns in a0 / fa0. Route it to its register or slot (identical
                    // to the direct `.call` case's own result routing).
                    if (func.instResult(inst)) |result| {
                        if (isQuad(func, func.valueType(result))) {
                            // An f128 result returns in the a0:a1 pair. Store both into its class-4 slot.
                            const off_lo = quadSlotOff(alloc, quad_spill_base, result);
                            const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                            try code.append(allocator, encode.sd(.x10, .x2, off_lo));
                            try code.append(allocator, encode.sd(.x11, .x2, off_hi));
                        } else if (isFloat(func, func.valueType(result))) {
                            const d = is64Float(func, func.valueType(result));
                            if (alloc.float.get(result)) |rd| {
                                if (rd != .f10) try code.append(allocator, if (d) encode.fmv_d(rd, .f10) else encode.fmv_s(rd, .f10));
                            } else {
                                try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, .f10);
                            }
                        } else switch (intLocationAt(alloc, result, inst_pos)) {
                            .reg => |rd| if (rd != .x10) try code.append(allocator, encode.addi(rd, .x10, 0)),
                            .slot => |slot| try code.append(allocator, sdx(xlen, .x10, .x2, @intCast(spill_base + slot * 8))),
                        }
                    }
                    if (cl.ret_dest) |dest| {
                        // Store the register-return eightbytes into the
                        // dest slot, sp-relative, see the direct `.call` arm above.
                        const doff = slot_offset.get(dest).?;
                        try emitStructRetStoreRV(allocator, &code, cl.ret_pieces, cl.ret_regs, doff);
                    }
                },
                // LP64D variadic define side. `va_list` is a plain `void*` that walks a
                // single contiguous run of 8-byte slots (the a0..a7 save block, then the incoming
                // stack args). `va_end` owns no resource and is a no-op.
                .va_start => |vs| {
                    // `*list = &(first variadic slot)`. `vs.list` is the address of the void* va_list
                    // object. The first variadic slot sits `8*num_fixed_gp` bytes into the contiguous
                    // run whose base is the a-reg save block (`va_save_base`). num_fixed_gp counts the
                    // fixed parameters that consumed an integer a-register. A fixed float/double uses an
                    // fa-register and does not count, per the LP64D fixed-argument rule.
                    const raw_gp = fixedIntParamCount(func);
                    if (raw_gp > 8) return error.Unsupported; // >8 fixed integer params also spill to the stack (unmodeled)
                    const first_off: u32 = va_save_base + 8 * raw_gp;
                    const lp = try reloadInt(allocator, &code, alloc, spill_base, vs.list, inst_pos, spill_scratch0);
                    try code.append(allocator, encode.addi(spill_scratch1, .x2, @intCast(first_off))); // &first-vararg-slot = sp + first_off
                    try code.append(allocator, encode.sd(spill_scratch1, lp, 0)); // *list = that pointer
                },
                .va_arg => |va| {
                    // `p = *list; *list = p + 8; result = *p`. Every slot is 8 bytes (doubles too), so
                    // the stride is always 8. A double result reads the 8 raw bytes with `fld` (the bits
                    // are already in the slot from the integer-register spill). An int/pointer result
                    // reads its own width.
                    const result = func.instResult(inst).?;
                    const lp = try reloadInt(allocator, &code, alloc, spill_base, va.list, inst_pos, spill_scratch0);
                    try code.append(allocator, encode.ld(spill_scratch1, lp, 0)); // p = *list
                    if (isFloat(func, func.valueType(result))) {
                        const d = is64Float(func, func.valueType(result));
                        const rd = dstFloat(alloc, result, inst_pos, fspill0);
                        try code.append(allocator, if (d) encode.fld(rd, spill_scratch1, 0) else encode.flw(rd, spill_scratch1, 0)); // result = *p
                        try storeFloat(allocator, &code, alloc, float_spill_base, result, inst_pos, d, rd);
                    } else {
                        const rd = switch (intLocationAt(alloc, result, inst_pos)) {
                            .reg => |r| r,
                            .slot => return error.Unsupported, // a spilled va_arg result is unmodeled (resident in every current case)
                        };
                        try code.append(allocator, intLoadInsn(func, func.valueType(result), xlen, rd, spill_scratch1, 0)); // result = *p
                    }
                    // Advance: `*list = p + 8`. p (spill_scratch1) is dead after the load, so reuse it.
                    try code.append(allocator, encode.addi(spill_scratch1, spill_scratch1, 8));
                    try code.append(allocator, encode.sd(spill_scratch1, lp, 0));
                },
                .va_end => {},
                else => return error.Unsupported,
            }
        }

        // After the instruction loop `term_pos` is the terminator position, exactly where the
        // allocator numbers a jump/ret terminator's operands. An `if` terminator is one of the
        // instructions above (it set `exited`), so this only positions ret/jump.
        const term_pos = first_inst_pos + block_insts.len;
        // Drain any split-boundary actions recorded AT the terminator position BEFORE emitting the
        // terminator. `secondChance` can re-home a value used only by `ret` (a non-edge-arg operand,
        // hence `is_intra`) at its next use, which is the terminator position (`block_end`), recording
        // a `.reload` there. The per-instruction drain above only reaches `term_pos - 1`, so without
        // this drain the reload is never emitted and `ret` reads a register that was never loaded. When
        // no action lands on a terminator (the normal case) this drains nothing and is byte-identical.
        while (action_cursor < alloc.actions.items.len and alloc.actions.items[action_cursor].at <= term_pos) {
            const act = alloc.actions.items[action_cursor];
            std.debug.assert(act.at == term_pos); // only terminator-position actions remain here
            try emitSplitAction(xlen, allocator, &code, func, spill_base, float_spill_base, vspill_base, vpu_vspill_base, vpu_pack_base, vpu, act);
            action_cursor += 1;
        }
        if (!exited) {
            switch (func.terminator(block) orelse return error.Unsupported) {
                .ret => |ret_vals| {
                    switch (ret_vals.count) {
                        0 => {},
                        1 => {
                            const v = ret_vals.values[0];
                            if (isQuad(func, func.valueType(v))) {
                                // An f128 return goes in the a0:a1 pair (low in a0, high in a1): load
                                // both halves from the value's class-4 slot. Test before the scalar-float
                                // arm (`isFloat` also matches f128).
                                const off_lo = quadSlotOff(alloc, quad_spill_base, v);
                                const off_hi: i12 = @intCast(@as(i32, off_lo) + 8);
                                try code.append(allocator, encode.ld(.x10, .x2, off_lo));
                                try code.append(allocator, encode.ld(.x11, .x2, off_hi));
                            } else if (isFloat(func, func.valueType(v))) {
                                // fmv fa0, freg  (skipped when already in fa0). A spilled return value
                                // reloads from its slot into the scratch first.
                                const d = is64Float(func, func.valueType(v));
                                const fr = try reloadFloat(allocator, &code, alloc, float_spill_base, v, term_pos, d, fspill0);
                                if (fr != .f10) try code.append(allocator, if (d) encode.fmv_d(.f10, fr) else encode.fmv_s(.f10, fr));
                            } else {
                                const r = try reloadInt(allocator, &code, alloc, spill_base, v, term_pos, spill_scratch0);
                                if (caps.tune_c906 and intBits(func, func.valueType(v), xlen) == 32) {
                                    // LP64D sign-extends word-sized returns, including unsigned int.
                                    try code.append(allocator, encode.sextw(.x10, r));
                                } else if (xlen == 32 and intBits(func, func.valueType(v), xlen) < 32) {
                                    // ilp32 returns a narrow value extended by its signedness.
                                    _ = try extend(allocator, &code, xlen, .x10, r, intBits(func, func.valueType(v), xlen), !isSignedInt(func, func.valueType(v)));
                                } else if (r != .x10) {
                                    try code.append(allocator, encode.addi(.x10, r, 0));
                                }
                            }
                        },
                        else => {
                            // A small struct returned by value across two
                            // register banks. Each value is one eightbyte, routed by its own type to
                            // the next return register of its bank: an integer eightbyte into a0/a1,
                            // a float eightbyte into fa0/fa1. The two banks count independently.
                            // lp64d returns at most 2 eightbytes in registers (a bigger struct is
                            // `.sret`), so the count never exceeds 2.
                            if (ret_vals.count > 2) return error.Unsupported;
                            // Stage each eightbyte into a dedicated scratch of its bank first (GPR
                            // x6/x8, FPR fspill0/fspill1, none an argument register), so placing one
                            // eightbyte into a return register cannot clobber another that still lives
                            // there (the sources can overlap the return set in any permutation).
                            const gp_stage = [_]Reg{ spill_scratch0, spill_scratch1 };
                            const fp_stage = [_]FReg{ fspill0, fspill1 };
                            var gp_staged: [2]Reg = undefined;
                            var fp_staged: [2]FReg = undefined;
                            var fp_wide: [2]bool = undefined;
                            var is_fp: [2]bool = undefined;
                            var gp_i: usize = 0;
                            var fp_i: usize = 0;
                            for (ret_vals.slice(), 0..) |v, i| {
                                if (isFloat(func, func.valueType(v))) {
                                    const d = is64Float(func, func.valueType(v));
                                    const r = try reloadFloat(allocator, &code, alloc, float_spill_base, v, term_pos, d, fp_stage[fp_i]);
                                    if (r != fp_stage[fp_i]) try code.append(allocator, if (d) encode.fmv_d(fp_stage[fp_i], r) else encode.fmv_s(fp_stage[fp_i], r));
                                    fp_staged[fp_i] = fp_stage[fp_i];
                                    fp_wide[fp_i] = d;
                                    is_fp[i] = true;
                                    fp_i += 1;
                                } else {
                                    const r = try reloadInt(allocator, &code, alloc, spill_base, v, term_pos, gp_stage[gp_i]);
                                    if (r != gp_stage[gp_i]) try code.append(allocator, encode.addi(gp_stage[gp_i], r, 0));
                                    gp_staged[gp_i] = gp_stage[gp_i];
                                    is_fp[i] = false;
                                    gp_i += 1;
                                }
                            }
                            var gp_p: usize = 0;
                            var fp_p: usize = 0;
                            for (0..ret_vals.count) |i| {
                                if (is_fp[i]) {
                                    try code.append(allocator, if (fp_wide[fp_p]) encode.fmv_d(floatArgReg(fp_p), fp_staged[fp_p]) else encode.fmv_s(floatArgReg(fp_p), fp_staged[fp_p]));
                                    fp_p += 1;
                                } else {
                                    try code.append(allocator, encode.addi(argReg(gp_p), gp_staged[gp_p], 0));
                                    gp_p += 1;
                                }
                            }
                        },
                    }
                    // Epilogue: restore ra and the callee-saved registers, close the frame.
                    if (non_leaf) try code.append(allocator, ldx(xlen, .x1, .x2, ra_off)); // restore ra
                    for (used_saved.items) |sv| try code.append(allocator, ldx(xlen, sv.reg, .x2, sv.off));
                    // Restore the callee-saved floats with the width they were saved with: flw in vpu
                    // mode (fp32 only, sw-sysemu has no 64-bit fld), fld otherwise (an f64 may live there).
                    for (used_float_saved.items) |sv| try code.append(allocator, if (vpu) encode.flw(sv.reg, .x2, sv.off) else encode.fld(sv.reg, .x2, sv.off));
                    if (frame_size != 0) try code.append(allocator, encode.addi(.x2, .x2, frame_size));
                    try code.append(allocator, encode.jalr(.x0, .x1, 0)); // ret
                },
                .jump => |j| jump_blk: {
                    // Shared Wimmer path: the allocator already resolved this edge into an ordered
                    // parallel-move sequence (params, live-through values, spills, and cycles), so
                    // replay it op-by-op and derive nothing, then the jal. `edge_move_driven` is false
                    // for every default caller, so the derivation below runs unchanged there.
                    if (alloc.edge_move_driven) {
                        try emitEdgeMoves(allocator, &code, alloc, spill_base, float_spill_base, vspill_base, vpu_vspill_base, vpu_pack_base, block, j.target);
                        // A jump to the block emitted immediately after this one falls through: the edge
                        // moves above still run, but the `jal` (and its fixup) is elided.
                        if (next_block != null and j.target == next_block.?) break :jump_blk;
                        try fixups.append(allocator, .{ .index = code.items.len, .target = j.target, .kind = .jal });
                        try code.append(allocator, encode.jal(.x0, 0));
                        break :jump_blk;
                    }
                    // Move each argument into its block parameter's register before the jump. The
                    // edge's (arg_reg -> param_reg) moves can form a permutation cycle (a loop
                    // header whose back-edge permutes its carried values - for example a swap x10<->x11 -
                    // has the header's fixed param registers feeding back into themselves reordered).
                    // A naive in-order emit would clobber a value mid-cycle, so the moves are
                    // gathered per register class and realized by `parallelMove*` (which breaks
                    // cycles through a reserved scratch). The classes use disjoint register files, so
                    // cycles never cross a class boundary and each class is shuffled independently.
                    const args = func.blockArgs(j);
                    const params = func.blockParams(j.target);

                    // Integers, like floats and vectors, may now spill on either side of the edge
                    // (a non-entry int block param that could not get a register - see the param
                    // allocation above). So the int class is split the same way: reg->reg moves go
                    // through `parallelMoveInt`, while a spilled arg feeding a register param reloads
                    // and any arg feeding a spilled param stores, ordered around the parallel move.
                    var int_moves: std.ArrayList(RegMove) = .empty;
                    defer int_moves.deinit(allocator);
                    // A spilled int arg feeding a register param reloads after the reg-to-reg move.
                    // Any arg feeding a spilled int param stores before it (while arg registers still
                    // hold their edge values). Mirrors the float/vector split below.
                    var int_reloads: std.ArrayList(struct { arg: Value, dst: Reg }) = .empty;
                    defer int_reloads.deinit(allocator);
                    var int_stores: std.ArrayList(struct { arg: Value, off: i12 }) = .empty;
                    defer int_stores.deinit(allocator);
                    var float_moves: std.ArrayList(Move(FReg)) = .empty;
                    defer float_moves.deinit(allocator);
                    var vec_moves: std.ArrayList(Move(VReg)) = .empty;
                    defer vec_moves.deinit(allocator);
                    // Spilled-float edges, ordered exactly like the spilled-vector edges below: a
                    // spilled arg feeding a register param reloads. Any arg feeding a spilled param
                    // stores. Stores read arg registers first (before the reg->reg parallel move
                    // clobbers them), then the reg->reg move, then reloads write the final param regs.
                    var float_reloads: std.ArrayList(struct { arg: Value, dst: FReg, d64: bool }) = .empty;
                    defer float_reloads.deinit(allocator);
                    var float_stores: std.ArrayList(struct { arg: Value, off: i12, d64: bool }) = .empty;
                    defer float_stores.deinit(allocator);
                    // Spilled-vector edges (rare: the block-local vectorizer keeps vectors in-block).
                    // A spilled arg feeding a register param reloads. Any arg feeding a spilled param
                    // stores. Neither forms a cycle (distinct arg/param slots), so they are ordered
                    // safely around the reg->reg move: stores read arg registers first (before the
                    // reg->reg moves clobber them), then the reg->reg parallel move, then reloads
                    // write the now-final param registers.
                    var vec_reloads: std.ArrayList(struct { arg: Value, dst: VReg }) = .empty;
                    defer vec_reloads.deinit(allocator);
                    var vec_stores: std.ArrayList(struct { arg: Value, off: i12 }) = .empty;
                    defer vec_stores.deinit(allocator);

                    for (args, params) |arg, param| {
                        if (isVector(func, func.valueType(arg))) {
                            if (vpu) {
                                // A VPU vector carried across a block edge needs a
                                // register-move/spill-store sequence this pass does not
                                // implement yet (unlike RVV's vmv.v.v, there is no single
                                // whole-vector move instruction in the VPU set, and every
                                // real vectorizer output today stays within one block
                                // anyway). Reject cleanly rather than guess at a move
                                // sequence with zero execution feedback.
                                return error.Unsupported;
                            }
                            const arg_reg = alloc.vector.get(arg);
                            if (alloc.vector.get(param)) |pr| {
                                if (arg_reg) |ar| {
                                    try vec_moves.append(allocator, .{ .src = ar, .dst = pr });
                                } else {
                                    try vec_reloads.append(allocator, .{ .arg = arg, .dst = pr });
                                }
                            } else {
                                const off: i12 = @intCast(vspill_base + alloc.vector_spill.get(param).? * 16);
                                try vec_stores.append(allocator, .{ .arg = arg, .off = off });
                            }
                        } else if (isFloat(func, func.valueType(arg))) {
                            const d64 = is64Float(func, func.valueType(arg));
                            if (alloc.float.get(param)) |pr| {
                                if (alloc.float.get(arg)) |ar| {
                                    try float_moves.append(allocator, .{ .src = ar, .dst = pr });
                                } else {
                                    try float_reloads.append(allocator, .{ .arg = arg, .dst = pr, .d64 = d64 });
                                }
                            } else {
                                const off: i12 = @intCast(float_spill_base + alloc.float_spill.get(param).? * 8);
                                try float_stores.append(allocator, .{ .arg = arg, .off = off, .d64 = d64 });
                            }
                        } else {
                            // The destination param reads stay direct (a param is never split). The
                            // arg source is read through `intLocationAt` at the terminator position.
                            if (alloc.int.get(param)) |pr| {
                                switch (intLocationAt(alloc, arg, term_pos)) {
                                    .reg => |ar| try int_moves.append(allocator, .{ .src = ar, .dst = pr }),
                                    .slot => try int_reloads.append(allocator, .{ .arg = arg, .dst = pr }),
                                }
                            } else {
                                const off: i12 = @intCast(spill_base + alloc.int_spill.get(param).? * 8);
                                try int_stores.append(allocator, .{ .arg = arg, .off = off });
                            }
                        }
                    }

                    // Spilled-float stores read arg registers while they still hold their edge
                    // values, so they must precede the reg->reg parallel move (mirrors vectors). A
                    // spilled arg reloads into `fspill0` (disjoint from `float_scratch`, the move's
                    // cycle-breaking scratch) before being stored.
                    for (float_stores.items) |s| {
                        const ar = try reloadFloat(allocator, &code, alloc, float_spill_base, s.arg, term_pos, s.d64, fspill0);
                        try code.append(allocator, if (s.d64) encode.fsd(ar, .x2, s.off) else encode.fsw(ar, .x2, s.off));
                    }

                    // Spilled-int stores read arg registers while they still hold their edge values,
                    // so they must precede the reg->reg parallel move (mirrors the float/vector
                    // stores above). A spilled arg reloads into `spill_scratch1` (x8) - disjoint from
                    // `spill_scratch0` (x6), the move's cycle-breaking scratch, which the parallel
                    // move that follows may clobber - before being stored into the param's slot.
                    for (int_stores.items) |s| {
                        const ar = try reloadInt(allocator, &code, alloc, spill_base, s.arg, term_pos, spill_scratch1);
                        try code.append(allocator, sdx(xlen, ar, .x2, s.off));
                    }

                    try parallelMoveInt(allocator, &code, int_moves.items, spill_scratch0);

                    // Spilled-int reloads write the now-final param registers, after the reg->reg
                    // move (mirrors the float/vector reloads). The arg is spilled by construction
                    // (a register arg took the reg->reg path), so `reloadInt` loads it into `r.dst`.
                    for (int_reloads.items) |r| {
                        _ = try reloadInt(allocator, &code, alloc, spill_base, r.arg, term_pos, r.dst);
                    }

                    try parallelMoveFloat(allocator, &code, float_moves.items, float_scratch);

                    // Spilled-float reloads write the now-final param registers, after the reg->reg
                    // move (mirrors the vector reloads below).
                    for (float_reloads.items) |r| {
                        _ = try reloadFloat(allocator, &code, alloc, float_spill_base, r.arg, term_pos, r.d64, r.dst);
                    }

                    // Vector spill/reg handling (see the ordering note above). Stores read arg
                    // registers while they still hold their edge values, so they must precede the
                    // reg->reg moves.
                    for (vec_stores.items) |s| {
                        const ar = try reloadVector(allocator, &code, alloc, vspill_base, s.arg, term_pos, vec_op0, spill_scratch1);
                        try code.append(allocator, encode.addi(spill_scratch1, .x2, s.off));
                        try code.append(allocator, encode.vse32(ar, spill_scratch1));
                    }
                    try parallelMoveVector(allocator, &code, vec_moves.items, vector_scratch);
                    for (vec_reloads.items) |r| {
                        const ar = try reloadVector(allocator, &code, alloc, vspill_base, r.arg, term_pos, r.dst, spill_scratch1);
                        if (ar != r.dst) try code.append(allocator, encode.vmv_v_v(r.dst, ar));
                    }

                    // A jump to the block emitted immediately after this one falls through: the arg
                    // moves above still run (block-param assignments), but the `jal` is elided.
                    if (next_block != null and j.target == next_block.?) break :jump_blk;
                    try fixups.append(allocator, .{ .index = code.items.len, .target = j.target, .kind = .jal });
                    try code.append(allocator, encode.jal(.x0, 0));
                },
            }
        }

        // Advance past the terminator to the next reachable block's parameter row, keeping `pos` in
        // lockstep with the allocator numbering (param + insts + terminator = block_insts.len + 2).
        pos = term_pos + 1;
    }

    // Every recorded split-boundary action must have been drained by a per-instruction or the
    // terminator-position drain above. A leftover action means an `at` no emission position reached: a
    // numbering bug that would silently drop a store/reload. Fail loudly instead of miscompiling.
    std.debug.assert(action_cursor == alloc.actions.items.len);

    // Branch relaxation. RISC-V B-type conditional branches reach only ±4KiB (i13,
    // even). A branch whose target lies farther would wrap (release) or panic (safe)
    // in the patch below. Decide per conditional-branch fixup whether it must take the
    // long form (an inverted short branch that skips a `jal` reaching ±1MiB), then
    // rebuild the code so every other branch/jump still lands correctly.
    //
    // `long[i]` is set only for `.branch`/`.cbranch` fixups. `.jal` already reaches
    // ±1MiB, so it is never relaxed here (only range-checked at patch time).
    const long = try allocator.alloc(bool, fixups.items.len);
    defer allocator.free(long);
    @memset(long, false);

    // Marking one branch long inserts a word and can push a later branch out of range,
    // so iterate to a fixpoint. Marks are monotonic (a long branch never reverts), and
    // each pass either flips at least one flag or stops, so this converges in at most
    // (#conditional branches) passes. At the fixpoint every branch is classified under
    // the final layout: shorts are provably in i13 range, longs are exactly those that
    // are not.
    var any_long = false;
    var changed = true;
    while (changed) {
        changed = false;
        for (fixups.items, 0..) |fx, i| {
            switch (fx.kind) {
                .branch, .cbranch => {},
                .jal => continue,
            }
            if (long[i]) continue; // already long, monotonic
            const target_word = block_start[@backingInt(fx.target)];
            const adj_target = target_word + extraBeforeWord(fixups.items, long, target_word);
            const adj_branch = fx.index + extraBeforeWord(fixups.items, long, fx.index);
            const off = (@as(i64, @intCast(adj_target)) - @as(i64, @intCast(adj_branch))) * 4;
            if (off < b_type_min or off > b_type_max) {
                long[i] = true;
                any_long = true;
                changed = true;
            }
        }
    }

    // Rebuild `code`, `block_start`, and the fixup indices for the relaxed layout.
    // Skipped entirely when nothing relaxed, so near-branch functions stay byte-
    // identical (and allocation-free) with respect to the pre-relaxation code path.
    if (any_long) {
        // Map each original code word index to the fixup starting there (if any). Fixup
        // indices are unique (one branch/jump per word), appended in increasing order.
        const fixup_at = try allocator.alloc(?usize, code.items.len);
        defer allocator.free(fixup_at);
        @memset(fixup_at, null);
        for (fixups.items, 0..) |fx, i| fixup_at[fx.index] = i;

        var new_code: std.ArrayList(u32) = .empty;
        errdefer new_code.deinit(allocator);
        var new_fixups: std.ArrayList(Fixup) = .empty;
        errdefer new_fixups.deinit(allocator);

        for (code.items, 0..) |word, oi| {
            if (fixup_at[oi]) |fi| {
                const fx = fixups.items[fi];
                if (long[fi]) {
                    // Long form: inverted short branch skipping the far `jal` (+8 bytes =
                    // the instruction after the jal), then `jal x0, far_target`. The far
                    // target is patched below. The skip is fully determined now.
                    const skip = switch (fx.kind) {
                        .branch => |rs1| BranchKind.bne.invert().emit(rs1, .x0, 8),
                        .cbranch => |cb| cb.kind.invert().emit(cb.rs1, cb.rs2, 8),
                        .jal => unreachable, // a jal is never marked long
                    };
                    try new_code.append(allocator, skip);
                    // The fixup now targets the second word (the jal) and re-encodes as a
                    // plain far jump at patch time.
                    try new_fixups.append(allocator, .{ .index = new_code.items.len, .target = fx.target, .kind = .jal });
                    try new_code.append(allocator, encode.jal(.x0, 0));
                } else {
                    try new_fixups.append(allocator, .{ .index = new_code.items.len, .target = fx.target, .kind = fx.kind });
                    try new_code.append(allocator, word);
                }
            } else {
                try new_code.append(allocator, word);
            }
        }

        // Shift every block start by the extra words inserted before it. Computed from
        // the original positions, so read-before-write in place is safe.
        for (0..func.blockCount()) |bi| {
            // Only reachable blocks have a valid `block_start` (the emission loop set theirs).
            // An unreachable block's entry is untouched and unread, so skip it to avoid reading
            // and rewriting an undefined slot. With all blocks reachable this shifts every entry
            // exactly as before.
            if (!reachable[bi]) continue;
            block_start[bi] = block_start[bi] + extraBeforeWord(fixups.items, long, block_start[bi]);
        }

        // Relocation sites and line rows name words of the old layout. Move each by the words
        // inserted before it.
        for (relocs.items) |*r| {
            r.offset += extraBeforeWord(fixups.items, long, r.offset);
            r.pair += extraBeforeWord(fixups.items, long, r.pair);
        }
        for (lines.items) |*row| {
            row.offset += @intCast(extraBeforeWord(fixups.items, long, row.offset / 4) * 4);
        }

        // Move the relaxed image into `code`/`fixups`. Neutralize the temporaries' error
        // cleanup so ownership is not double-freed.
        code.deinit(allocator);
        code = new_code;
        new_code = .empty;
        fixups.deinit(allocator);
        fixups = new_fixups;
        new_fixups = .empty;
    }

    // Patch each branch/jump now that every block's position is known. Post-relaxation,
    // short conditional branches are guaranteed in i13 range (asserted as a programmer-
    // error invariant). A `jal` beyond ±1MiB is a clean failure, not a wrap.
    for (fixups.items) |fx| {
        const target_idx: i64 = @intCast(block_start[@backingInt(fx.target)]);
        const from_idx: i64 = @intCast(fx.index);
        const off: i64 = (target_idx - from_idx) * 4;
        switch (fx.kind) {
            .branch => |rs1| {
                std.debug.assert(off >= b_type_min and off <= b_type_max);
                code.items[fx.index] = encode.bne(rs1, .x0, @intCast(off));
            },
            .cbranch => |cb| {
                std.debug.assert(off >= b_type_min and off <= b_type_max);
                code.items[fx.index] = cb.kind.emit(cb.rs1, cb.rs2, @intCast(off));
            },
            .jal => {
                if (off < j_type_min or off > j_type_max) return error.Unsupported;
                code.items[fx.index] = encode.jal(.x0, @intCast(off));
            },
        }
    }

    // The ET-SoC-1 core has no double-precision unit, so an edge copy of a float register
    // uses the single-precision move.
    if (caps.vpu) {
        for (code.items) |*word| {
            const is_fmv_d = word.* & 0xFE00707F == 0x22000053 and (word.* >> 15 & 31) == (word.* >> 20 & 31);
            if (is_fmv_d) word.* &= ~(@as(u32, 1) << 25);
        }
    }

    const owned_code = try code.toOwnedSlice(allocator);
    errdefer allocator.free(owned_code);
    const owned_relocs = try relocs.toOwnedSlice(allocator);
    errdefer allocator.free(owned_relocs);
    return .{
        .code = owned_code,
        .relocs = owned_relocs,
        .lines = try lines.toOwnedSlice(allocator),
    };
}

test "an unreachable block does not change the compiled output (byte-identical)" {
    // Reachability-aware isel: a block unreachable from the entry must contribute nothing. Compile a
    // normal function, then append a dead block (nothing branches to it) carrying enough live
    // block-params and arithmetic that, if isel processed it, it would allocate registers and emit
    // code and thus shift the output. The compiled bytes must be identical before and after.
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const p0 = try func.appendBlockParam(entry, i64_t);
    const p1 = try func.appendBlockParam(entry, i64_t);
    const s = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = p0, .rhs = p1 } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });

    const before = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(before);

    // Append the unreachable block. Its eight params plus the add chain over them are exactly the
    // kind of live values that would draw registers and emit `add`s if they were ever processed.
    const dead = try func.appendBlock();
    var dp: [8]Value = undefined;
    for (&dp) |*d| d.* = try func.appendBlockParam(dead, i64_t);
    var accd = try func.appendInst(dead, i64_t, .{ .arith = .{ .op = .add, .lhs = dp[0], .rhs = dp[1] } });
    for (dp[2..]) |d| accd = try func.appendInst(dead, i64_t, .{ .arith = .{ .op = .add, .lhs = accd, .rhs = d } });
    func.setTerminator(dead, .{ .ret = ir.function.Ret.one(accd) });

    const after = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(after);

    // Dead block emitted nothing and pressured nothing: identical machine code.
    try std.testing.expectEqualSlices(u32, before, after);
}

test "an unreachable register-pressure block is skipped so the function still compiles" {
    // The plan-17 enabler in miniature: the only reachable content is trivial (a ptr param and a
    // void return), but an unreachable block carries far more simultaneously-live integer
    // block-params than the 17 allocatable integer registers. Block params have no spill path, so if
    // isel walked the dead block `allocateRegisters` would return `error.Unsupported`. Because the
    // block is unreachable it is skipped entirely, and the function compiles.
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    _ = try func.appendBlockParam(entry, ptr_t);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const dead = try func.appendBlock();
    var dp: [40]Value = undefined; // 40 > 17 allocatable integer registers, no block-param spill path
    for (&dp) |*d| d.* = try func.appendBlockParam(dead, i64_t);
    // Chain them so every param is live simultaneously at block entry (the last param is used last).
    var accd = try func.appendInst(dead, i64_t, .{ .arith = .{ .op = .add, .lhs = dp[0], .rhs = dp[1] } });
    for (dp[2..]) |d| accd = try func.appendInst(dead, i64_t, .{ .arith = .{ .op = .add, .lhs = accd, .rhs = d } });
    func.setTerminator(dead, .{ .ret = ir.function.Ret.one(accd) });

    // Before reachability-aware isel this returned error.Unsupported. Now it succeeds.
    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);
    try std.testing.expect(code.len > 0);
}

test "a big-endian load byte-swaps after the load" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const v = try func.appendInst(entry, i64_t, .{ .load = .{ .ptr = p } });
    try func.addAttr(.{ .value = v }, .{ .endian = .big });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.ld(.x5, .x10, 0), // ld t0, 0(a0)
        encode.rev8(.x5, .x5), // rev8 t0, t0  (big-endian -> native)
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "a big-endian store byte-swaps before the store" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const v = try func.appendBlockParam(entry, i64_t);
    try func.appendStore(entry, v, p);
    const insts = func.blockInsts(entry);
    try func.addAttr(.{ .inst = insts[insts.len - 1] }, .{ .endian = .big });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.rev8(.x6, .x11), // rev8 scratch, v  (reverse without clobbering v)
        encode.sd(.x6, .x10, 0), // sd scratch, 0(p)
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "callee-saved float registers are preserved in the frame" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const p0 = try func.appendBlockParam(entry, f32_t);
    const p1 = try func.appendBlockParam(entry, f32_t);

    // Twenty-one independent float values, computed while the two entry params are still live,
    // exceed the caller-saved float registers of a leaf function: the ten temporaries and the eight
    // argument registers (ft10/f30 and ft11/f31 are the float spill scratch registers, out of the
    // pool). So callee-saved float registers (fs0=f8, fs1=f9, fs2=f18, fs3=f19, fs4=f20) are drawn.
    // No value spills to a stack slot here: the pressure lands entirely in registers.
    var vals: [21]Value = undefined;
    for (&vals) |*v| v.* = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = p0, .rhs = p1 } });
    var acc = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = vals[0], .rhs = vals[1] } });
    for (vals[2..]) |v| acc = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = v } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(acc) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // The frame preserves the callee-saved float registers the allocator draws under this pressure
    // with fsd/fld, and restores them before the return. Five 8-byte saves round up to 48 bytes.
    try std.testing.expectEqual(encode.addi(.x2, .x2, -48), code[0]);
    try std.testing.expectEqual(encode.fsd(.f8, .x2, 0), code[1]);
    try std.testing.expectEqual(encode.fsd(.f9, .x2, 8), code[2]);
    try std.testing.expectEqual(encode.fsd(.f18, .x2, 16), code[3]);
    try std.testing.expectEqual(encode.fsd(.f19, .x2, 24), code[4]);
    try std.testing.expectEqual(encode.fsd(.f20, .x2, 32), code[5]);
    try std.testing.expectEqual(encode.fld(.f8, .x2, 0), code[code.len - 7]);
    try std.testing.expectEqual(encode.fld(.f9, .x2, 8), code[code.len - 6]);
    try std.testing.expectEqual(encode.fld(.f18, .x2, 16), code[code.len - 5]);
    try std.testing.expectEqual(encode.fld(.f19, .x2, 24), code[code.len - 4]);
    try std.testing.expectEqual(encode.fld(.f20, .x2, 32), code[code.len - 3]);
    try std.testing.expectEqual(encode.addi(.x2, .x2, 48), code[code.len - 2]);
    try std.testing.expectEqual(encode.jalr(.x0, .x1, 0), code[code.len - 1]);
}

test "a callee-saved register is saved in the prologue and restored before ret" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const p0 = try func.appendBlockParam(entry, i32_t);
    const p1 = try func.appendBlockParam(entry, i32_t);

    // Seven independent values, all live at once, exceed the six caller-saved
    // temporaries, so callee-saved registers are drawn (the shared Wimmer allocator
    // draws six of them: s1=x9, s2=x18, s3=x19, s4=x20, s5=x21, s6=x22).
    var vals: [7]Value = undefined;
    for (&vals) |*v| v.* = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = p0, .rhs = p1 } });
    var acc = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = vals[0], .rhs = vals[1] } });
    for (vals[2..]) |v| acc = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = v } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(acc) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // The shared Wimmer allocator draws six callee-saved registers (s1=x9, s2=x18, s3=x19,
    // s4=x20, s5=x21, s6=x22) under this pressure where the retired native scan drew two, so
    // the prologue preserves all six in a 48-byte frame and the epilogue restores them. The
    // property under test is unchanged: every callee-saved register it uses is saved in the
    // prologue and restored before the return.
    try std.testing.expectEqual(encode.addi(.x2, .x2, -48), code[0]);
    try std.testing.expectEqual(encode.sd(.x9, .x2, 0), code[1]);
    try std.testing.expectEqual(encode.sd(.x18, .x2, 8), code[2]);
    try std.testing.expectEqual(encode.sd(.x19, .x2, 16), code[3]);
    try std.testing.expectEqual(encode.sd(.x20, .x2, 24), code[4]);
    try std.testing.expectEqual(encode.sd(.x21, .x2, 32), code[5]);
    try std.testing.expectEqual(encode.sd(.x22, .x2, 40), code[6]);
    try std.testing.expectEqual(encode.ld(.x9, .x2, 0), code[code.len - 8]);
    try std.testing.expectEqual(encode.ld(.x18, .x2, 8), code[code.len - 7]);
    try std.testing.expectEqual(encode.ld(.x19, .x2, 16), code[code.len - 6]);
    try std.testing.expectEqual(encode.ld(.x20, .x2, 24), code[code.len - 5]);
    try std.testing.expectEqual(encode.ld(.x21, .x2, 32), code[code.len - 4]);
    try std.testing.expectEqual(encode.ld(.x22, .x2, 40), code[code.len - 3]);
    try std.testing.expectEqual(encode.addi(.x2, .x2, 48), code[code.len - 2]);
    try std.testing.expectEqual(encode.jalr(.x0, .x1, 0), code[code.len - 1]);
}

test "an entry parameter that outlives a call is homed to a callee-saved register" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    const y = try func.appendBlockParam(entry, i32_t);
    const a = try func.appendCall(entry, i32_t, "f", &.{y}); // x is live across this call
    const r = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = a } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // Non-leaf (it calls): the prologue saves ra (slot 16) and the callee-saved registers the
    // shared Wimmer allocator draws (x9 in slot 0, and the call result parked in x18 in slot 8),
    // in a 32-byte frame. x arrives in a0 but outlives the call, so it moves into callee-saved x9,
    // which is exactly the property under test.
    try std.testing.expectEqual(encode.addi(.x2, .x2, -32), code[0]);
    try std.testing.expectEqual(encode.sd(.x1, .x2, 16), code[1]); // save ra
    try std.testing.expectEqual(encode.sd(.x9, .x2, 0), code[2]); // save x9
    try std.testing.expectEqual(encode.sd(.x18, .x2, 8), code[3]); // save x18
    try std.testing.expectEqual(encode.addi(.x9, .x10, 0), code[4]); // mv x9, a0 (x homed to callee-saved)
}

test "a value live across a call is placed in a callee-saved register" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    const y = try func.appendBlockParam(entry, i32_t);
    const s = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    const a = try func.appendCall(entry, i32_t, "f", &.{y}); // s is live across this call
    const r = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = a } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // Non-leaf: prologue saves ra (slot 16) and the callee-saved registers the shared Wimmer
    // allocator draws (x9 in slot 0, and the call result parked in x18 in slot 8), in a 32-byte
    // frame. `s` outlives the call so it is computed straight into callee-saved x9
    // (`add x9, x10, x11`), which is the property under test.
    try std.testing.expectEqual(encode.addi(.x2, .x2, -32), code[0]);
    try std.testing.expectEqual(encode.sd(.x1, .x2, 16), code[1]); // save ra
    try std.testing.expectEqual(encode.sd(.x9, .x2, 0), code[2]); // save x9
    try std.testing.expectEqual(encode.sd(.x18, .x2, 8), code[3]); // save x18
    try std.testing.expectEqual(encode.add(.x9, .x10, .x11), code[4]); // s computed into callee-saved x9
}

test "a void call discards its result" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    try func.appendVoidCall(entry, "sink", &.{x});
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    var compiled = try compileFunction(std.testing.allocator, &func, .{});
    defer compiled.deinit(std.testing.allocator);

    // Non-leaf: prologue/epilogue save and restore ra around the call.
    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x2, .x2, -16), // open frame
        encode.sd(.x1, .x2, 0), // save ra
        encode.jal(.x1, 0), // call sink  (no result routing)
        encode.ld(.x1, .x2, 0), // restore ra
        encode.addi(.x2, .x2, 16), // close frame
        encode.jalr(.x0, .x1, 0), // ret
    }, compiled.code);
    try std.testing.expectEqualStrings("sink", compiled.relocs[0].symbol);
}

test "calls an external symbol and routes its result" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const v0 = try func.appendBlockParam(entry, i32_t);
    const v1 = try func.appendBlockParam(entry, i32_t);
    const r = try func.appendCall(entry, i32_t, "add", &.{ v0, v1 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });

    var compiled = try compileFunction(std.testing.allocator, &func, .{});
    defer compiled.deinit(std.testing.allocator);

    // Non-leaf: ra is saved/restored around the call (the args are already in a0/a1, so the call
    // itself is just `jal ra`). The shared Wimmer allocator parks the call result `r` in callee-saved
    // x9 rather than a caller-saved temp, so x9 is also saved/restored and the result routes through
    // it. The property under test is unchanged: the external `add` stays a relocation and its result
    // reaches a0.
    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x2, .x2, -16), // open frame
        encode.sd(.x1, .x2, 8), // save ra
        encode.sd(.x9, .x2, 0), // save x9 (holds the result)
        encode.jal(.x1, 0), // call add  (target is a relocation)
        encode.addi(.x9, .x10, 0), // r = a0  (into callee-saved x9)
        encode.addi(.x10, .x9, 0), // mv a0, r
        encode.ld(.x1, .x2, 8), // restore ra
        encode.ld(.x9, .x2, 0), // restore x9
        encode.addi(.x2, .x2, 16), // close frame
        encode.jalr(.x0, .x1, 0), // ret
    }, compiled.code);
    try std.testing.expectEqual(@as(usize, 1), compiled.relocs.len);
    try std.testing.expectEqual(@as(usize, 3), compiled.relocs[0].offset); // jal at word 3 (after the two saves)
    try std.testing.expectEqualStrings("add", compiled.relocs[0].symbol);
}

test "C906 sign-extends an unsigned word at the LP64D return boundary" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();

    const u32_type = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const entry = try func.appendBlock();
    const value = try func.appendBlockParam(entry, u32_type);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(value) });

    var compiled = try compileFunction(allocator, &func, capsForModel(mm.modelFor(.@"thead-c906")));
    defer compiled.deinit(allocator);
    try std.testing.expectEqualSlices(u32, &.{ encode.sextw(.x10, .x10), encode.jalr(.x0, .x1, 0) }, compiled.code);
}

test "C906 selects an integer MAC for a single-use product" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const block = try func.appendBlock();
    const acc = try func.appendBlockParam(block, ty);
    const lhs = try func.appendBlockParam(block, ty);
    const rhs = try func.appendBlockParam(block, ty);
    const product = try func.appendInst(block, ty, .{ .arith = .{ .op = .mul, .lhs = lhs, .rhs = rhs } });
    const sum = try func.appendInst(block, ty, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = product } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(sum) });

    var compiled = try compileFunction(allocator, &func, capsForModel(mm.modelFor(.@"thead-c906")));
    defer compiled.deinit(allocator);
    try std.testing.expectEqualSlices(u32, &.{ 0x24c5950b, encode.sextw(.x10, .x10), encode.jalr(.x0, .x1, 0) }, compiled.code);
}

test "a narrow comparison observes the register representation" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_ty = try func.types.intern(.bool);
    const block = try func.appendBlock();
    const lhs = try func.appendBlockParam(block, ty);
    const rhs = try func.appendBlockParam(block, ty);
    const cmp = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .lt, .lhs = lhs, .rhs = rhs } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(cmp) });
    try std.testing.expect(!try wordOnlyIntegerUses(allocator, &func));
}

test "widening a boolean preserves one for true" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const bool_ty = try func.types.intern(.bool);
    const int_ty = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const block = try func.appendBlock();
    const flag = try func.appendBlockParam(block, bool_ty);
    const wide = try func.appendInst(block, int_ty, .{ .convert = .{ .value = flag } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(wide) });
    var compiled = try compileFunction(allocator, &func, .{});
    defer compiled.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 0x00157293), compiled.code[0]);
}

test "an alloca opens a stack frame and addresses its slot" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    const p = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = i32_t } });
    try func.appendStore(entry, x, p);
    const v = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x2, .x2, -16), // prologue: sp -= 16 (4-byte slot, 16-aligned)
        encode.addi(.x5, .x2, 0), // p = sp + 0
        encode.sw(.x10, .x5, 0), // store x, [p]
        encode.lw(.x7, .x5, 0), // v = load [p]
        encode.addi(.x10, .x7, 0), // mv a0, v
        encode.addi(.x2, .x2, 16), // epilogue: sp += 16
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "sub-word integer loads and stores pick the right width" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const b = try func.appendBlockParam(entry, i8_t);
    try func.appendStore(entry, b, p);
    const v = try func.appendInst(entry, i8_t, .{ .load = .{ .ptr = p } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.sb(.x11, .x10, 0), // store i8: sb b, [p]
        encode.lb(.x5, .x10, 0), // load i8 (signed): lb v, [p]
        encode.addi(.x10, .x5, 0), // mv a0, v
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "an unsigned halfword load zero-extends" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const u16_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 16 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const v = try func.appendInst(entry, u16_t, .{ .load = .{ .ptr = p } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.lhu(.x5, .x10, 0), // load u16 (zero-extended): lhu v, [p]
        encode.addi(.x10, .x5, 0), // mv a0, v
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects loads and stores" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const v = try func.appendInst(entry, i32_t, .{ .load = .{ .ptr = p } });
    try func.appendStore(entry, v, p);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.lw(.x5, .x10, 0), // lw t0, 0(a0)
        encode.sw(.x5, .x10, 0), // sw t0, 0(a0)
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "splits critical edges so the canonical max lowers" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const block0 = try func.appendBlock();
    const c = try func.appendBlockParam(block0, bool_t);
    const a = try func.appendBlockParam(block0, i32_t);
    const b = try func.appendBlockParam(block0, i32_t);
    const block1 = try func.appendBlock();
    const r = try func.appendBlockParam(block1, i32_t);

    try func.appendIf(block0, c, .{ .target = block1, .args = &.{a} }, .{ .target = block1, .args = &.{b} });
    func.setTerminator(block1, .{ .ret = ir.function.Ret.one(r) });

    try splitCriticalEdges(std.testing.allocator, &func);

    // Two landing blocks were inserted, one per arg-carrying edge.
    try std.testing.expectEqual(@as(usize, 4), func.blockCount());

    // And the whole thing now lowers to RISC-V without error.
    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);
    try std.testing.expect(code.len > 0);
}

test "selects float block arguments on a jump edge" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block0 = try func.appendBlock();
    const v0 = try func.appendBlockParam(block0, f32_t);
    const block1 = try func.appendBlock();
    const v1 = try func.appendBlockParam(block1, f32_t);

    try func.setJump(block0, block1, &.{v0});
    func.setTerminator(block1, .{ .ret = ir.function.Ret.one(v1) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // block1 is emitted right after block0, so the jump falls through: the parallel-move copy still
    // runs, but the `jal` is elided.
    try std.testing.expectEqualSlices(u32, &.{
        encode.fmv_d(.f0, .f10), // fmv.d ft0, fa0  (parallel-move copies the whole float reg,
        // a full 64-bit copy carries the f32 value's exact bits, NaN-box included, across the edge)
        encode.fmv_s(.f10, .f0), // fmv.s fa0, ft0  (return v1)
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects block arguments on a jump edge" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const block0 = try func.appendBlock();
    const v0 = try func.appendBlockParam(block0, i32_t);
    const block1 = try func.appendBlock();
    const v1 = try func.appendBlockParam(block1, i32_t);

    try func.setJump(block0, block1, &.{v0});
    func.setTerminator(block1, .{ .ret = ir.function.Ret.one(v1) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // block0: mv t0, a0  (pass v0 into v1's register). block1 is emitted next so the jump falls
    // through (the edge move stays, the `jal` is elided).
    // block1: mv a0, t0  (return v1) then ret.
    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x5, .x10, 0), // mv t0, a0
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects unsigned division with divu" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, u32_t);
    const b = try func.appendBlockParam(entry, u32_t);
    const q = try func.appendInst(entry, u32_t, .{ .arith = .{ .op = .div, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(q) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.divu(.x5, .x10, .x11), // unsigned: divu t0, a0, a1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects an unsigned comparison with sltu" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, u32_t);
    const b = try func.appendBlockParam(entry, u32_t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(c) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.sltu(.x5, .x10, .x11), // unsigned: sltu t0, a0, a1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects an integer comparison" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i32_t);
    const b = try func.appendBlockParam(entry, i32_t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(c) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.slt(.x5, .x10, .x11), // slt t0, a0, a1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a conditional branch" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const bool_t = try func.types.intern(.bool);
    const block0 = try func.appendBlock();
    const c = try func.appendBlockParam(block0, bool_t);
    const block1 = try func.appendBlock();
    const block2 = try func.appendBlock();

    try func.appendIf(block0, c, .{ .target = block1 }, .{ .target = block2 });
    func.setTerminator(block1, .{ .ret = ir.function.Ret.none() });
    func.setTerminator(block2, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // Layout: block0 [beq], block1 [ret], block2 [ret]. Then (block1) is the block emitted next, so
    // fall-through elision inverts the non-fused test `bne c, x0` (to block1) to `beq c, x0` (to block2)
    // and drops the `jal`, falling through to block1. block2's `ret` sits two words after the branch.
    try std.testing.expectEqualSlices(u32, &.{
        encode.beq(.x10, .x0, 8), // beq c, x0, block2 (inverted, fall through to block1)
        encode.jalr(.x0, .x1, 0), // block1: ret
        encode.jalr(.x0, .x1, 0), // block2: ret
    }, code);
}

test "selects a wide constant with lui+addi" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const v = try func.appendInst(entry, i32_t, .{ .iconst = 0x12345 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.lui(.x5, 0x12), // lui t0, 0x12
        encode.addi(.x5, .x5, 0x345), // addi t0, t0, 0x345
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a small constant" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const v = try func.appendInst(entry, i32_t, .{ .iconst = 42 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x5, .x0, 42), // li t0, 42  ==  addi t0, zero, 42
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "register allocation reuses registers across a long value chain" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i32_t);

    // A 12-deep chain: each value is used only by the next, so at most two are
    // live at once. The naive counter would overflow the 7-register pool. The
    // allocator reuses registers and fits.
    var last = a;
    for (0..12) |_| {
        last = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = last, .rhs = last } });
    }
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(last) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);
    try std.testing.expect(code.len > 0);
}

test "full pipeline: high-profile struct IR lowers to machine bytes" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const st = try func.types.intern(.{ .@"struct" = &.{ i32_t, i32_t } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i32_t);
    const b = try func.appendBlockParam(entry, i32_t);

    // s = { a, b }, then return s.#0 + b   (uses a high-profile aggregate)
    const s = try func.appendStructNew(entry, st, &.{ a, b });
    const f0 = try func.appendInst(entry, i32_t, .{ .extract = .{ .aggregate = s, .index = 0 } });
    const sum = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = f0, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    // Legalize the aggregate away, then select and emit.
    try ir.legalize.legalize(std.testing.allocator, &func);

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // The struct collapsed: `s.#0` forwarded to `a`, so this is just `a + b`.
    try std.testing.expectEqualSlices(u32, &.{
        encode.add(.x5, .x10, .x11), // add t0, a0, a1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);

    const bytes = try emit.emitBytes(std.testing.allocator, code);
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 12), bytes.len);
}

test "end-to-end: parse text, schedule, then compile to machine code" {
    const text =
        \\fn {
        \\  block0(v0: i32, v1: i32):
        \\    let v2 = v0 * v1
        \\    let v3 = v2 + v0
        \\    ret v3
        \\}
    ;
    var func = try ir.parser.parse(std.testing.allocator, text);
    defer func.deinit();

    try schedule.scheduleFunction(std.testing.allocator, &func);
    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // The dependent chain keeps its order through scheduling and lowers cleanly.
    try std.testing.expectEqualSlices(u32, &.{
        encode.mul(.x5, .x10, .x11), // v2 = v0 * v1
        encode.add(.x7, .x5, .x10), // v3 = v2 + v0
        encode.addi(.x10, .x7, 0), // mv a0, v3
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a float comparison" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, f32_t);
    const b = try func.appendBlockParam(entry, f32_t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(c) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.flt_s(.x5, .f10, .f11), // flt.s t0, fa0, fa1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects float loads and stores" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const v = try func.appendInst(entry, f32_t, .{ .load = .{ .ptr = p } });
    try func.appendStore(entry, v, p);
    func.setTerminator(entry, .{ .ret = ir.function.Ret.none() });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.flw(.f0, .x10, 0), // flw ft0, 0(a0)
        encode.fsw(.f0, .x10, 0), // fsw ft0, 0(a0)
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a float constant" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const v = try func.appendInst(entry, f32_t, .{ .fconst = 1.5 });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(v) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    // 1.5f == 0x3FC00000.  lui x6, 0x3FC00, then fmv.w.x ft0, x6. The low 12 bits are zero, so no addi.
    try std.testing.expectEqualSlices(u32, &.{
        encode.lui(.x6, 0x3FC00),
        encode.fmv_w_x(.f0, .x6),
        encode.fmv_s(.f10, .f0), // fmv.s fa0, ft0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "immediate arithmetic lowers without materializing the constant" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    const a = try func.appendArithImm(entry, i32_t, .add, x, 5); // x + 5  -> addi
    const b = try func.appendArithImm(entry, i32_t, .shl, a, 2); // a << 2 -> slli
    const c = try func.appendArithImm(entry, i32_t, .bit_and, b, 255); // b & 255 -> andi
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(c) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.addi(.x5, .x10, 5), // x + 5
        encode.slli(.x7, .x5, 2), // a << 2
        encode.andi(.x5, .x7, 255), // b & 255
        encode.addi(.x10, .x5, 0), // mv a0, c
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects an int-to-float conversion" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, i32_t);
    const f = try func.appendInst(entry, f32_t, .{ .convert = .{ .value = x } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(f) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.fcvt_s_w(.f0, .x10), // fcvt.s.w ft0, a0
        encode.fmv_s(.f10, .f0), // fmv.s fa0, ft0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a float-to-int conversion" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const x = try func.appendBlockParam(entry, f32_t);
    const i = try func.appendInst(entry, i32_t, .{ .convert = .{ .value = x } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(i) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.fcvt_w_s(.x5, .f10), // fcvt.w.s t0, fa0 (round-toward-zero)
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "selects a float add function" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, f32_t);
    const b = try func.appendBlockParam(entry, f32_t);
    const sum = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.fadd_s(.f0, .f10, .f11), // fadd.s ft0, fa0, fa1
        encode.fmv_s(.f10, .f0), // fmv.s fa0, ft0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

test "an f16 function now compiles (software-emulated, no Zfh) instead of being rejected" {
    // f16 was previously rejected on riscv64 (no hardware half). It is now emulated: held as its
    // f32 widening, arithmetic in f32 with a per-op software round to half. This just proves the
    // gate is gone and codegen succeeds. The qemu differentials in tests/f16.zig prove correctness.
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const f16_t = try func.types.intern(.{ .float = .f16 });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, f16_t);
    const b = try func.appendBlockParam(entry, f16_t);
    const sum = try func.appendInst(entry, f16_t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);
    try std.testing.expect(code.len != 0);
}

test "selects a simple add function to RISC-V" {
    var func = Function.init(std.testing.allocator);
    defer func.deinit();

    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i32_t);
    const b = try func.appendBlockParam(entry, i32_t);
    const sum = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = b } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });

    const code = try selectFunction(std.testing.allocator, &func);
    defer std.testing.allocator.free(code);

    try std.testing.expectEqualSlices(u32, &.{
        encode.add(.x5, .x10, .x11), // add t0, a0, a1
        encode.addi(.x10, .x5, 0), // mv a0, t0
        encode.jalr(.x0, .x1, 0), // ret
    }, code);
}

/// Run a vector-float function under qemu-riscv64 with the V extension. An entry
/// stub loads the f32 args into fa0.., calls the function, and exits with the f32
/// result's bits, returning the low byte. Skips when qemu-riscv64 is not on PATH.
fn runRvvFloat(allocator: std.mem.Allocator, func: *Function, fargs: []const f32) !u8 {
    const code = try selectFunction(allocator, func);
    defer allocator.free(code);
    var program: std.ArrayList(u32) = .empty;
    defer program.deinit(allocator);
    for (fargs, 0..) |fa, i| {
        const bits: u32 = @bitCast(fa);
        const hi: u20 = @truncate((bits +% 0x800) >> 12);
        const lo: i12 = @bitCast(@as(u12, @truncate(bits)));
        try program.append(allocator, encode.lui(.x5, hi));
        try program.append(allocator, encode.addi(.x5, .x5, lo));
        try program.append(allocator, encode.fmv_w_x(@fromBackingInt(@intCast(@as(u5, @intCast(10 + i)))), .x5)); // fa_i
    }
    try program.append(allocator, encode.jal(.x1, 16)); // jal ra, function (skip the 3-word epilogue)
    try program.append(allocator, encode.fmv_x_w(.x10, .f10)); // fmv.x.w a0, fa0
    try program.append(allocator, encode.addi(.x17, .x0, 93)); // li a7, 93 (exit)
    try program.append(allocator, encode.ecall());
    try program.appendSlice(allocator, code);

    const bytes = std.mem.sliceAsBytes(program.items);
    const ld = @import("vulcan-link");
    const elf = try ld.writeElfExec(.riscv64, allocator, bytes, bytes.len, 0x10000, 0x10000);
    defer allocator.free(elf);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "a.elf", .data = elf, .flags = .{ .permissions = .executable_file } });
    const run = std.process.run(allocator, std.testing.io, .{
        .argv = &.{ "qemu-riscv64", "-cpu", "rv64,v=true,vlen=128", "a.elf" },
        .cwd = .{ .dir = tmp.dir },
    }) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest, // qemu-riscv64 not on PATH
        else => return e,
    };
    defer allocator.free(run.stdout);
    defer allocator.free(run.stderr);
    return switch (run.term) {
        .exited => |ec| ec,
        else => error.BackendFailed,
    };
}

test "qemu-riscv-V: a packed <4 x f32> add runs on RVV and reduces to the right sum" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const b = try func.appendBlock();
    var ap: [4]V = undefined;
    var bp: [4]V = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(b, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(b, t);
    const va = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const vc = try func.appendInst(b, v4, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    var c: [4]V = undefined;
    for (0..4) |i| c[i] = try func.appendInst(b, t, .{ .extract = .{ .aggregate = vc, .index = @intCast(i) } });
    const s01 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(s) });

    const av = [4]f32{ 1.1, 2.2, 3.3, 4.4 };
    const bv = [4]f32{ 5.5, 6.6, 7.7, 8.8 };
    const ec = try runRvvFloat(allocator, &func, &(av ++ bv));
    var cc: [4]f32 = undefined;
    for (0..4) |i| cc[i] = av[i] + bv[i];
    const expected = ((cc[0] + cc[1]) + cc[2]) + cc[3];
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(expected)))), ec);
}

test "qemu-riscv-V: a chained (a+b)*a keeps the intermediate in a vector register" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const b = try func.appendBlock();
    var ap: [4]V = undefined;
    var bp: [4]V = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(b, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(b, t);
    const va = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const vc = try func.appendInst(b, v4, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const vp = try func.appendInst(b, v4, .{ .arith = .{ .op = .mul, .lhs = vc, .rhs = va } }); // vc and va both live
    var c: [4]V = undefined;
    for (0..4) |i| c[i] = try func.appendInst(b, t, .{ .extract = .{ .aggregate = vp, .index = @intCast(i) } });
    const s01 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(s) });

    const av = [4]f32{ 1.1, 2.2, 3.3, 4.4 };
    const bv = [4]f32{ 5.5, 6.6, 7.7, 8.8 };
    const ec = try runRvvFloat(allocator, &func, &(av ++ bv));
    var pp: [4]f32 = undefined;
    for (0..4) |i| pp[i] = (av[i] + bv[i]) * av[i];
    const expected = ((pp[0] + pp[1]) + pp[2]) + pp[3];
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(expected)))), ec);
}

test "qemu-riscv-V: a <4 x f32> round-trips through an alloca slot (vse32 then vle32)" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    var ap: [4]V = undefined;
    var bp: [4]V = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(b, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(b, t);
    const va = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const vc = try func.appendInst(b, v4, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const slot = try func.appendInst(b, ptr_t, .{ .alloca = .{ .elem = v4 } });
    try func.appendStore(b, vc, slot); // vse32 the vector to the slot
    const vd = try func.appendInst(b, v4, .{ .load = .{ .ptr = slot } }); // vle32 it back
    var c: [4]V = undefined;
    for (0..4) |i| c[i] = try func.appendInst(b, t, .{ .extract = .{ .aggregate = vd, .index = @intCast(i) } });
    const s01 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(s) });

    const av = [4]f32{ 1.1, 2.2, 3.3, 4.4 };
    const bv = [4]f32{ 5.5, 6.6, 7.7, 8.8 };
    const ec = try runRvvFloat(allocator, &func, &(av ++ bv));
    var cc: [4]f32 = undefined;
    for (0..4) |i| cc[i] = av[i] + bv[i];
    const expected = ((cc[0] + cc[1]) + cc[2]) + cc[3];
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(expected)))), ec);
}

test "qemu-riscv-V: high vector pressure spills whole vectors to 16-byte slots and reloads them" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    const N = 30; // > 27 allocatable vector registers, so several vectors spill (vse32/vle32)
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const b = try func.appendBlock();
    var vs: [N]V = undefined;
    for (0..N) |i| {
        const c = try func.appendInst(b, t, .{ .fconst = @as(f64, @floatFromInt(i)) + 0.1 });
        vs[i] = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&.{ c, c, c, c }) } });
    }
    var acc = vs[0];
    for (1..N) |i| acc = try func.appendInst(b, v4, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = vs[i] } });
    var c: [4]V = undefined;
    for (0..4) |i| c[i] = try func.appendInst(b, t, .{ .extract = .{ .aggregate = acc, .index = @intCast(i) } });
    const s01 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(s) });

    const ec = try runRvvFloat(allocator, &func, &.{}); // no float args, vectors built from fconsts
    var lane: f32 = @floatCast(@as(f64, 0.1));
    for (1..N) |i| lane += @as(f32, @floatCast(@as(f64, @floatFromInt(i)) + 0.1));
    const expected = ((lane + lane) + lane) + lane; // four equal lanes, same reduction order
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(expected)))), ec);
}

test "qemu-riscv-V: a vector crosses a block edge via a merge-block vector parameter" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    // (a0 < b0) ? sum(a) : sum(b), where the chosen vector reaches the merge block as a
    // <4 x f32> parameter, so a vmv.v.v carries it across each edge.
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    var ap: [4]V = undefined;
    var bp: [4]V = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(entry, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(entry, t);
    const va = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const lt = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = ap[0], .rhs = bp[0] } });
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const m = try func.appendBlockParam(merge, v4);
    try func.appendIf(entry, lt, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValueList(&.{va}) } });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValueList(&.{vb}) } });
    var c: [4]V = undefined;
    for (0..4) |i| c[i] = try func.appendInst(merge, t, .{ .extract = .{ .aggregate = m, .index = @intCast(i) } });
    const s01 = try func.appendInst(merge, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(merge, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(merge, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(s) });

    const a1 = [4]f32{ 1.1, 2.2, 3.3, 4.5 };
    const b1 = [4]f32{ 9.9, 1.0, 1.0, 1.0 };
    const ec1 = try runRvvFloat(allocator, &func, &(a1 ++ b1)); // a0 < b0 -> then -> sum(a)
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(((a1[0] + a1[1]) + a1[2]) + a1[3])))), ec1);

    const a2 = [4]f32{ 9.9, 2.2, 3.3, 4.5 };
    const b2 = [4]f32{ 5.5, 6.6, 7.7, 8.5 };
    const ec2 = try runRvvFloat(allocator, &func, &(a2 ++ b2)); // a0 >= b0 -> else -> sum(b)
    try std.testing.expectEqual(@as(u8, @truncate(@as(u32, @bitCast(((b2[0] + b2[1]) + b2[2]) + b2[3])))), ec2);
}

/// True if `code` contains a VPU packed-single arithmetic word (opcode 0x7B, funct3 0b111: the
/// dynamic-rounding form `fadd.ps`/`fsub.ps`/`fmul.ps`/`fdiv.ps` share this shape, distinguished
/// only by funct7). Masks the opcode field per instructions.vh's `casex`, like encode.zig's tests.
/// True if `code` contains a real VPU packed-single arithmetic word (`fadd.ps`/`fsub.ps`/
/// `fmul.ps`/`fdiv.ps`, opcode 0x7B, `encode.vpuPsRType`). Checking the opcode and funct3 alone is
/// not enough: `mov.m.x md, xs, imm8` (the M0 mask preamble every VPU kernel starts with) is ALSO
/// opcode 0x7B, and `mov_m_x(0, .x0, 0xFF)` happens to place 0b111 in the funct3 field too (imm8's
/// low 3 bits, 0xFF & 0x7 == 0b111, sit at bits [14:12]), so an opcode+funct3-only check matches
/// the preamble even when no arithmetic op was ever emitted. Two more conditions rule the preamble
/// out: its funct7 [31:25] is 0b0101011 (not one of the four PS-arith funct7 codes below), and its
/// rd/md field [11:7] is a mask-register index (0..7), never inside the VPU vector pool (f16..f27,
/// see `vpu_vector_regs`) that a real arith destination is always allocated from.
fn hasVpuArithWord(code: []const u32) bool {
    const funct7_fadd = 0b0000000;
    const funct7_fsub = 0b0000100;
    const funct7_fmul = 0b0001000;
    const funct7_fdiv = 0b0001100;
    for (code) |w| {
        if ((w & 0x7F) != 0x7B) continue;
        if (((w >> 12) & 0x7) != 0b111) continue;
        const funct7 = (w >> 25) & 0x7F;
        if (funct7 != funct7_fadd and funct7 != funct7_fsub and funct7 != funct7_fmul and funct7 != funct7_fdiv) continue;
        const rd = (w >> 7) & 0x1F;
        if (rd >= 16 and rd <= 27) return true;
    }
    return false;
}

/// True if `code` contains a VPU `flw.ps` (opcode 0x0B, funct3 010) or `fsw.ps` (opcode 0x0B,
/// funct3 110) word.
fn hasVpuLoadStoreWord(code: []const u32) bool {
    for (code) |w| {
        if ((w & 0x7F) != 0x0B) continue;
        const funct3 = (w >> 12) & 0x7;
        if (funct3 == 0b010 or funct3 == 0b110) return true;
    }
    return false;
}

test "et-soc VPU: an 8-lane elementwise f32 add compiles to VPU words with an M0 preamble" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const ptr_a = try func.appendBlockParam(b, ptr_t);
    const ptr_b = try func.appendBlockParam(b, ptr_t);
    const ptr_out = try func.appendBlockParam(b, ptr_t);

    // out[i] = a[i] + b[i] for i in 0..8: loads and stores stay scalar (the SLP vectorizer never
    // fuses those), only the 8 parallel adds fuse into one <8 x f32> arith op. This is exactly the
    // shape vectorize.runModel produces under the et-soc model (pack via struct_new, one vector
    // arith, unpack via extract).
    // Pack `va` immediately after loading all 8 `a` scalars (before loading any `b` scalar), and
    // likewise for `vb`: this keeps peak scalar-float pressure at 8 simultaneously live values
    // (exactly the vpu-mode scalar pool, f0..f7), not 16. Interleaving the two loops would need
    // 16 live scalars at once, more than the disjoint partition provides, and the point of the
    // partition is to prove correctness without needing a general spill-happy allocator here.
    var av: [8]V = undefined;
    for (0..8) |i| {
        const addr_a = try func.appendArithImm(b, ptr_t, .add, ptr_a, @intCast(i * 4));
        av[i] = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = addr_a } });
    }
    const va = try func.appendInst(b, v8, .{ .struct_new = .{ .fields = try func.internValueList(&av) } });
    var bv: [8]V = undefined;
    for (0..8) |i| {
        const addr_b = try func.appendArithImm(b, ptr_t, .add, ptr_b, @intCast(i * 4));
        bv[i] = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = addr_b } });
    }
    const vb = try func.appendInst(b, v8, .{ .struct_new = .{ .fields = try func.internValueList(&bv) } });
    const vc = try func.appendInst(b, v8, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    for (0..8) |i| {
        const c = try func.appendInst(b, f32_t, .{ .extract = .{ .aggregate = vc, .index = @intCast(i) } });
        const addr_out = try func.appendArithImm(b, ptr_t, .add, ptr_out, @intCast(i * 4));
        try func.appendStore(b, c, addr_out);
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    // No emulator decodes et-soc's custom VPU opcodes (see encode.zig), so this is the
    // structural oracle: IR verification plus encoding checks against the RTL match masks.
    var diags = try ir.verify.verify(allocator, &func, .low);
    defer diags.deinit();
    try std.testing.expect(diags.ok());

    const model = mm.modelFor(.@"et-soc");
    try std.testing.expect(model.vpu());
    const code = try selectFunctionForModel(allocator, &func, model);
    defer allocator.free(code);

    // Compiles cleanly (no error.Unsupported for this simple shape) and contains both a VPU
    // arithmetic word (the fused add) and VPU load/store words (the scalar element accesses use
    // plain flw/fsw, not these. The vector pack/spill path is what would use flw.ps/fsw.ps -- this
    // kernel has no vector spill, so absence would also be acceptable, but the M0 preamble and the
    // fused vector add are load-bearing).
    try std.testing.expect(hasVpuArithWord(code));

    // hasVpuArithWord only proves *some* arith-shaped word exists. Pin the exact word too, so a
    // regression that emits, say, fsub.ps by mistake (or drops the add and leaves only the M0
    // preamble, which also decodes to opcode 0x7B/funct3 0b111, see hasVpuArithWord's doc comment)
    // cannot slip through. The register allocator's vpu_vector pool is drawn f16-first (see
    // `vpu_vector_free` in allocateRegisters), and `va`, `vb`, `vc` are the only three vector
    // values live across this kernel, so they land at f16, f17, f18 respectively: `va` is built
    // first (f16), `vb` second (f17), and the `add` computes straight into a fresh register (f18)
    // since neither operand register is free to reuse as the destination.
    const expected_add_word = encode.fadd_ps(.f18, .f16, .f17);
    try std.testing.expect(std.mem.indexOfScalar(u32, code, expected_add_word) != null);

    // The M0 mask preamble (mov_m_x md=0, xs=x0, imm8=0xFF) is the exact known encoding, and must
    // appear near the very start of the function (right after the prologue's frame-open, before
    // any VPU op executes), not merely somewhere in the body.
    const m0_word = encode.mov_m_x(0, .x0, 0xFF);
    var m0_index: ?usize = null;
    for (code, 0..) |w, idx| {
        if (w == m0_word) {
            m0_index = idx;
            break;
        }
    }
    try std.testing.expect(m0_index != null);
    try std.testing.expect(m0_index.? <= 2); // at most: frame-open, then the mask write
}

test "et-soc VPU: a 4-lane vector (RVV's fixed width, not the VPU's fixed 8) is rejected cleanly" {
    const allocator = std.testing.allocator;
    const V = ir.function.Value;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const b = try func.appendBlock();
    var ap: [4]V = undefined;
    var bp: [4]V = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(b, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(b, t);
    const va = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(b, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const vc = try func.appendInst(b, v4, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const c0 = try func.appendInst(b, t, .{ .extract = .{ .aggregate = vc, .index = 0 } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(c0) });

    // The VPU is a fixed 8-lane unit: a 4-lane vector (the RVV width) is a shape this path
    // cannot serve, so `allocateRegisters`'s isVpuWidth check rejects it up front. A clean
    // error, not a crash or (worse) a silent partial-width miscompile.
    const model = mm.modelFor(.@"et-soc");
    try std.testing.expectError(error.Unsupported, selectFunctionForModel(allocator, &func, model));
}

/// True if `code` contains a packed-integer (`pi`) word (opcode 0x7B) with the given
/// funct7/funct3 whose destination is a real VPU vector register (f16..f27, `vpu_vector_regs`).
/// The rd-range check rules out the M0 mask preamble (`mov.m.x`, also opcode 0x7B) the same way
/// `hasVpuArithWord` does: a mask write targets a mask register (0..7), never the vector pool.
fn hasPiWord(code: []const u32, funct7: u32, funct3: u32) bool {
    for (code) |w| {
        if ((w & 0x7F) != 0x7B) continue;
        if (((w >> 12) & 0x7) != funct3) continue;
        if (((w >> 25) & 0x7F) != funct7) continue;
        const rd = (w >> 7) & 0x1F;
        if (rd >= 16 and rd <= 27) return true;
    }
    return false;
}

/// True if `code` contains a scalar 32-bit integer store `sw rs2, imm(x2)` (opcode 0x23, funct3
/// 0b010, base x2): the per-lane store the packed-integer `struct_new` pack emits into the pack
/// scratch on `sp`. The packed-single pack uses `fsw` (opcode 0x27) instead, so this distinguishes
/// an int pack from a float pack.
fn hasIntPackStore(code: []const u32) bool {
    for (code) |w| {
        if ((w & 0x7F) != 0x23) continue; // STORE major opcode
        if (((w >> 12) & 0x7) != 0b010) continue; // funct3 = SW (32-bit)
        if (((w >> 15) & 0x1F) != 2) continue; // rs1 = x2 (sp)
        return true;
    }
    return false;
}

/// True if `code` contains an `fmv.w.x` word (opcode 0x53, funct7 0b1111000, rs2 0, funct3 0): the
/// GPR-to-FPR move the packed-SINGLE lane extract emits after `fmvs.x.ps`. The packed-integer lane
/// extract keeps the extracted lane in the GPR (it IS the i32 result), so it emits no such move.
fn hasFmvWX(code: []const u32) bool {
    for (code) |w| {
        if ((w & 0x7F) != 0x53) continue;
        if (((w >> 25) & 0x7F) != 0b1111000) continue;
        if (((w >> 20) & 0x1F) != 0) continue; // rs2 field = 0
        if (((w >> 12) & 0x7) != 0) continue; // funct3 = 0
        return true;
    }
    return false;
}

/// Build the 8-lane `<8 x i32>` kernel `out[i] = op(a[i], b[i])` in the exact SLP shape the et-soc
/// vectorizer produces (8 scalar int loads, one `struct_new` pack, one vector `arith`, 8 `extract`s,
/// 8 scalar int stores), over an element of the given `signedness`. Mirrors `buildAddKernel` but the
/// lanes are integers, so packing/unpacking rides the int register file, not the scalar float pool.
fn buildIntVecKernel(func: *Function, op: ir.function.BinOp, signedness: std.builtin.Signedness) !void {
    const V = ir.function.Value;
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = signedness, .bits = 32 } });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = i32_t } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const ptr_a = try func.appendBlockParam(b, ptr_t);
    const ptr_b = try func.appendBlockParam(b, ptr_t);
    const ptr_out = try func.appendBlockParam(b, ptr_t);

    var av: [8]V = undefined;
    for (0..8) |i| {
        const addr_a = try func.appendArithImm(b, ptr_t, .add, ptr_a, @intCast(i * 4));
        av[i] = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = addr_a } });
    }
    const va = try func.appendInst(b, v8, .{ .struct_new = .{ .fields = try func.internValueList(&av) } });
    var bv: [8]V = undefined;
    for (0..8) |i| {
        const addr_b = try func.appendArithImm(b, ptr_t, .add, ptr_b, @intCast(i * 4));
        bv[i] = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = addr_b } });
    }
    const vb = try func.appendInst(b, v8, .{ .struct_new = .{ .fields = try func.internValueList(&bv) } });
    const vc = try func.appendInst(b, v8, .{ .arith = .{ .op = op, .lhs = va, .rhs = vb } });
    for (0..8) |i| {
        const c = try func.appendInst(b, i32_t, .{ .extract = .{ .aggregate = vc, .index = @intCast(i) } });
        const addr_out = try func.appendArithImm(b, ptr_t, .add, ptr_out, @intCast(i * 4));
        try func.appendStore(b, c, addr_out);
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
}

test "et-soc VPU: an 8-lane <8 x i32> op lowers to packed-integer (pi) words, int-store pack, and GPR-kept extract" {
    const allocator = std.testing.allocator;
    const model = mm.modelFor(.@"et-soc");
    try std.testing.expect(model.vpu());

    // Each entry pins the exact pi funct7/funct3 (from esperanto-opc.h, see encode.zig) the op must
    // lower to, plus the exact destination register: `va`, `vb`, `vc` are the only three vector
    // values live, and the vpu vector pool is drawn f16-first, so va=f16, vb=f17, and the arith
    // computes into a fresh f18 (neither operand register is free to reuse as the destination).
    const Case = struct { op: ir.function.BinOp, sign: std.builtin.Signedness, word: u32 };
    const cases = [_]Case{
        .{ .op = .add, .sign = .signed, .word = encode.fadd_pi(.f18, .f16, .f17) },
        .{ .op = .sub, .sign = .signed, .word = encode.fsub_pi(.f18, .f16, .f17) },
        .{ .op = .mul, .sign = .signed, .word = encode.fmul_pi(.f18, .f16, .f17) },
        .{ .op = .bit_and, .sign = .signed, .word = encode.fand_pi(.f18, .f16, .f17) },
        .{ .op = .bit_or, .sign = .signed, .word = encode.for_pi(.f18, .f16, .f17) },
        .{ .op = .bit_xor, .sign = .unsigned, .word = encode.fxor_pi(.f18, .f16, .f17) },
        .{ .op = .shl, .sign = .signed, .word = encode.fsll_pi(.f18, .f16, .f17) },
        // Right shift picks the op on the element signedness: arithmetic for signed, logical for
        // unsigned - the single element-type-driven divergence in the pi arith lowering.
        .{ .op = .shr, .sign = .signed, .word = encode.fsra_pi(.f18, .f16, .f17) },
        .{ .op = .shr, .sign = .unsigned, .word = encode.fsrl_pi(.f18, .f16, .f17) },
    };

    for (cases) |c| {
        var func = Function.init(allocator);
        defer func.deinit();
        try buildIntVecKernel(&func, c.op, c.sign);

        var diags = try ir.verify.verify(allocator, &func, .low);
        defer diags.deinit();
        try std.testing.expect(diags.ok());

        const code = try selectFunctionForModel(allocator, &func, model);
        defer allocator.free(code);

        // The exact pi word is present, and it decodes as a genuine pi arith into the vector pool
        // (opcode/funct7/funct3/rd all checked), not the M0 preamble.
        try std.testing.expect(std.mem.indexOfScalar(u32, code, c.word) != null);
        try std.testing.expect(hasPiWord(code, (c.word >> 25) & 0x7F, (c.word >> 12) & 0x7));
        // The pack is via 32-bit int stores (`sw`), not float `fsw`, and the extract keeps each
        // lane in a GPR (no `fmv.w.x` move, unlike the packed-single extract).
        try std.testing.expect(hasIntPackStore(code));
        try std.testing.expect(!hasFmvWX(code));
    }
}

test "et-soc VPU: a <8 x i32> vector op with no packed-integer equivalent (div) is rejected cleanly" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    // Integer divide has no `pi` op, so the vector arith lowering must reject it rather than emit a
    // wrong word. (`rem` is likewise unsupported. `div` stands in for both.)
    try buildIntVecKernel(&func, .div, .signed);
    const model = mm.modelFor(.@"et-soc");
    try std.testing.expectError(error.Unsupported, selectFunctionForModel(allocator, &func, model));
}

test "riscv64: a <8 x i32> vector under a non-vpu model is rejected cleanly (no integer RVV here)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildIntVecKernel(&func, .add, .signed);
    // Without the VPU (`selectFunction` builds the inert, vpu-false caps), an 8-lane vector is not a
    // shape the RVV path serves (it is fixed 4-lane, and there is no integer-RVV lowering at all
    // here), so `allocateRegisters`'s isRvvWidth check rejects it up front. A clean error, not a
    // crash or a silent miscompile.
    try std.testing.expectError(error.Unsupported, selectFunction(allocator, &func));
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

test "selectFunctionAligned pads a loop header with nops but never changes fetch_align 0 output" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const loop = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t);
    const i = try func.appendBlockParam(loop, t);
    const acc = try func.appendBlockParam(loop, t);
    const bi = try func.appendBlockParam(body, t);
    const bacc = try func.appendBlockParam(body, t);
    const racc = try func.appendBlockParam(done, t);

    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    // Seed the accumulator with a narrow constant (a single `addi` entry word) so the loop header
    // lands on an odd word offset and genuinely needs an alignment pad. Fall-through elision drops the
    // entry's `jal` into the header, so the header offset is exactly the entry's emitted word count.
    // Under the shared Wimmer allocator the entry prologue saves two callee-saved
    // registers (three prologue words), so with the narrow seed the header lands on word 5 (odd). The
    // fetch_align-8 hook pads it. A wide `lui + addi` seed would push it to word 6 (already 8-aligned),
    // making the pad a no-op, which is not what these tests exercise. The function is never executed
    // here (structural padding and seam-equivalence checks only), so the seed value is immaterial.
    const seed = try func.appendInst(entry, t, .{ .iconst = 7 });
    try func.setJump(entry, loop, &.{ zero, seed });
    const cmp = try func.appendInst(loop, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = n } });
    try func.appendIf(loop, cmp, .{ .target = body, .args = &.{ i, acc } }, .{ .target = done, .args = &.{acc} });
    const ni = try func.appendArithImm(body, t, .add, bi, 1);
    const nacc = try func.appendInst(body, t, .{ .arith = .{ .op = .add, .lhs = bacc, .rhs = bi } });
    try func.setJump(body, loop, &.{ ni, nacc });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(racc) });

    // The `if` at `loop` carries edge arguments, which this backend requires split
    // into arg-free landing blocks first (the same pipeline `tests/harness.zig`
    // runs before selecting). `loop` keeps its block index, so it is still the loop
    // header `loops.analyze` finds via the `body -> loop` back edge.
    try ir.legalize.legalize(allocator, &func);
    try splitCriticalEdges(allocator, &func);
    try schedule.scheduleFunction(allocator, &func);

    const unaligned = try selectFunction(allocator, &func);
    defer allocator.free(unaligned);
    const aligned = try selectFunctionAligned(allocator, &func, 32);
    defer allocator.free(aligned);

    // The loop header (`loop`, with a real back-edge from `body`) gets padded to a
    // 32-byte boundary, so the aligned build is strictly longer and contains at least
    // one nop word (the padding). The fetch_align-0 path stays untouched.
    try std.testing.expect(aligned.len > unaligned.len);
    var found_nop = false;
    for (aligned) |w| {
        if (w == encode.nop()) found_nop = true;
    }
    try std.testing.expect(found_nop);
}

test "selectFunctionForModel fires the alignment hook from river-rc1.ma, matches selectFunctionAligned" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const loop = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const n = try func.appendBlockParam(entry, t);
    const i = try func.appendBlockParam(loop, t);
    const acc = try func.appendBlockParam(loop, t);
    const bi = try func.appendBlockParam(body, t);
    const bacc = try func.appendBlockParam(body, t);
    const racc = try func.appendBlockParam(done, t);

    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    // Seed the accumulator with a narrow constant (a single `addi` entry word) so the loop header
    // lands on an odd word offset and genuinely needs an alignment pad. Fall-through elision drops the
    // entry's `jal` into the header, so the header offset is exactly the entry's emitted word count.
    // Under the shared Wimmer allocator the entry prologue saves two callee-saved
    // registers (three prologue words), so with the narrow seed the header lands on word 5 (odd). The
    // fetch_align-8 hook pads it. A wide `lui + addi` seed would push it to word 6 (already 8-aligned),
    // making the pad a no-op, which is not what these tests exercise. The function is never executed
    // here (structural padding and seam-equivalence checks only), so the seed value is immaterial.
    const seed = try func.appendInst(entry, t, .{ .iconst = 7 });
    try func.setJump(entry, loop, &.{ zero, seed });
    const cmp = try func.appendInst(loop, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = n } });
    try func.appendIf(loop, cmp, .{ .target = body, .args = &.{ i, acc } }, .{ .target = done, .args = &.{acc} });
    const ni = try func.appendArithImm(body, t, .add, bi, 1);
    const nacc = try func.appendInst(body, t, .{ .arith = .{ .op = .add, .lhs = bacc, .rhs = bi } });
    try func.setJump(body, loop, &.{ ni, nacc });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(racc) });

    try ir.legalize.legalize(allocator, &func);
    try splitCriticalEdges(allocator, &func);
    try schedule.scheduleFunction(allocator, &func);

    const plain = try selectFunction(allocator, &func);
    defer allocator.free(plain);
    const model = mm.modelFor(.@"river-rc1.ma");
    const tuned = try selectFunctionForModel(allocator, &func, model);
    defer allocator.free(tuned);

    // river-rc1.ma's fetch_align is 8 (above the fetch_align<=4 no-op threshold), so the
    // model seam pads the loop header, same as calling selectFunctionAligned(.., 8)
    // directly: the model-compiled build is strictly longer than the plain one and
    // contains at least one nop word (the padding).
    try std.testing.expectEqual(@as(u16, 8), model.fetch_align);
    const via_aligned = try selectFunctionAligned(allocator, &func, model.fetch_align);
    defer allocator.free(via_aligned);
    try std.testing.expectEqualSlices(u32, via_aligned, tuned);
    try std.testing.expect(tuned.len > plain.len);
    var found_nop = false;
    for (tuned) |w| {
        if (w == encode.nop()) found_nop = true;
    }
    try std.testing.expect(found_nop);
}

// ===========================================================================
// A Wimmer bridge gap: a live-range split whose two adjacent segments are both spill
// slots. `transition{Int,Float,Vector,Vpu}Action` now build a `.slot_to_slot` action instead of
// bailing `error.Unsupported`, and `emitSplitAction` expands it into a reload-then-store pair through
// the class scratch (int `spill_scratch0`, float `float_scratch`/`float_spill_scratch0_vpu` in vpu
// mode, RVV `vector_scratch`, VPU `float_scratch`).
//
// A natural Wimmer allocation never reaches this shape on riscv64. Most operands use
// `must_have_register`, while select/reinterpret operands which may remain in a slot need no adjacent
// slot-to-slot transition. The shared `wimmer.zig` `orderMoves`/`orderIntraActions` machinery also
// expands any slot-to-slot parallel-move shuffle through the class scratch before it ever becomes an
// `Action` (see `SplitAction`'s doc comment), so `walloc.actions` never carries one either. These
// tests exercise the exact mechanism (`emitSplitAction`'s `.slot_to_slot` arm) directly with a
// hand-built `SplitAction`, one per register class, the same way the aarch64/x86_64 bridges do.
// ===========================================================================

test "u32/f32 reinterpret emission covers every resident and spilled location pair" {
    const allocator = std.testing.allocator;
    const spill_base: u32 = 16;
    const float_spill_base: u32 = 80;

    inline for (.{ false, true }) |src_spilled| {
        inline for (.{ false, true }) |dst_spilled| {
            var code: std.ArrayList(u32) = .empty;
            defer code.deinit(allocator);
            const src: IntLoc = if (src_spilled) .{ .slot = 2 } else .{ .reg = .x10 };
            const dst: FloatLoc = if (dst_spilled) .{ .slot = 3 } else .{ .reg = .f11 };
            try emitIntToFloatReinterpret(allocator, &code, spill_base, float_spill_base, src, dst, false, float_spill_scratch0);

            var expected: std.ArrayList(u32) = .empty;
            defer expected.deinit(allocator);
            const rs: Reg = if (src_spilled) spill_scratch0 else .x10;
            const rd: FReg = if (dst_spilled) float_spill_scratch0 else .f11;
            if (src_spilled) try expected.append(allocator, encode.ld(rs, .x2, spill_base + 2 * 8));
            try expected.append(allocator, encode.fmv_w_x(rd, rs));
            if (dst_spilled) try expected.append(allocator, encode.fsw(rd, .x2, float_spill_base + 3 * 8));
            try std.testing.expectEqualSlices(u32, expected.items, code.items);
        }
    }

    inline for (.{ false, true }) |src_spilled| {
        inline for (.{ false, true }) |dst_spilled| {
            var code: std.ArrayList(u32) = .empty;
            defer code.deinit(allocator);
            const src: FloatLoc = if (src_spilled) .{ .slot = 4 } else .{ .reg = .f12 };
            const dst: IntLoc = if (dst_spilled) .{ .slot = 5 } else .{ .reg = .x11 };
            try emitFloatToIntReinterpret(allocator, &code, spill_base, float_spill_base, src, dst, false, true, float_spill_scratch0);

            var expected: std.ArrayList(u32) = .empty;
            defer expected.deinit(allocator);
            const rs: FReg = if (src_spilled) float_spill_scratch0 else .f12;
            const rd: Reg = if (dst_spilled) spill_scratch0 else .x11;
            if (src_spilled) try expected.append(allocator, encode.flw(rs, .x2, float_spill_base + 4 * 8));
            try expected.append(allocator, encode.fmv_x_w(rd, rs));
            try expected.append(allocator, encode.slli(rd, rd, 32));
            try expected.append(allocator, encode.srli(rd, rd, 32));
            if (dst_spilled) try expected.append(allocator, encode.sd(rd, .x2, spill_base + 5 * 8));
            try std.testing.expectEqualSlices(u32, expected.items, code.items);
        }
    }
}

test "integer select emission reloads spilled condition arms and result" {
    const allocator = std.testing.allocator;
    const spill_base: u32 = 24;
    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    try emitSpillSafeIntSelect(
        64,
        allocator,
        &code,
        spill_base,
        .{ .slot = 0 },
        .{ .slot = 1 },
        .{ .slot = 2 },
        .{ .slot = 4 },
    );

    const expected = [_]u32{
        encode.ld(spill_scratch0, .x2, spill_base + 0 * 8),
        encode.beq(spill_scratch0, .x0, 20),
        encode.ld(spill_scratch1, .x2, spill_base + 1 * 8),
        encode.addi(spill_scratch0, spill_scratch1, 0),
        encode.sd(spill_scratch0, .x2, spill_base + 4 * 8),
        encode.jal(.x0, 16),
        encode.ld(spill_scratch1, .x2, spill_base + 2 * 8),
        encode.addi(spill_scratch0, spill_scratch1, 0),
        encode.sd(spill_scratch0, .x2, spill_base + 4 * 8),
    };
    try std.testing.expectEqualSlices(u32, &expected, code.items);
}

test "emitSplitAction .slot_to_slot expands to reload+store through the int scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    // A non-zero `spill_base` (as a real frame would have) proves the offset math threads through.
    const spill_base: u32 = 4;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .class = 0, .value = v, .slot = 5, .move_from_slot = 2 };
    try emitSplitAction(64, allocator, &code, &func, spill_base, 0, 0, 0, 0, false, act);

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expected.append(allocator, encode.ld(spill_scratch0, .x2, spill_base + 2 * 8));
    try expected.append(allocator, encode.sd(spill_scratch0, .x2, spill_base + 5 * 8));
    try std.testing.expectEqualSlices(u32, expected.items, code.items);
}

test "emitSplitAction .slot_to_slot expands to reload+store through the float scratch (non-vpu, f64)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f64 });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    const float_spill_base: u32 = 8;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .class = 1, .value = v, .slot = 1, .move_from_slot = 3 };
    try emitSplitAction(64, allocator, &code, &func, 0, float_spill_base, 0, 0, 0, false, act);

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expected.append(allocator, encode.fld(float_scratch, .x2, float_spill_base + 3 * 8));
    try expected.append(allocator, encode.fsd(float_scratch, .x2, float_spill_base + 1 * 8));
    try std.testing.expectEqualSlices(u32, expected.items, code.items);
}

test "emitSplitAction .slot_to_slot expands to reload+store through the vpu-mode float scratch (f32)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    const float_spill_base: u32 = 8;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .class = 1, .value = v, .slot = 2, .move_from_slot = 0 };
    // `vpu = true` selects `float_spill_scratch0_vpu` (f8) over the non-vpu `float_scratch` (f31),
    // since f31 sits inside the vpu vector partition (f16..f31) in vpu mode.
    try emitSplitAction(64, allocator, &code, &func, 0, float_spill_base, 0, 0, 0, true, act);

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expected.append(allocator, encode.flw(float_spill_scratch0_vpu, .x2, float_spill_base + 0 * 8));
    try expected.append(allocator, encode.fsw(float_spill_scratch0_vpu, .x2, float_spill_base + 2 * 8));
    try std.testing.expectEqualSlices(u32, expected.items, code.items);
}

test "emitSplitAction .slot_to_slot round-trips an RVV <4 x f32> vector through the vector scratch" {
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
    const vspill_base: u32 = 16;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .class = 2, .value = v, .slot = 3, .move_from_slot = 1 };
    try emitSplitAction(64, allocator, &code, &func, 0, 0, vspill_base, 0, 0, false, act);

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expected.append(allocator, encode.addi(spill_scratch1, .x2, vspill_base + 1 * 16));
    try expected.append(allocator, encode.vle32(vector_scratch, spill_scratch1));
    try expected.append(allocator, encode.addi(spill_scratch1, .x2, vspill_base + 3 * 16));
    try expected.append(allocator, encode.vse32(vector_scratch, spill_scratch1));
    try std.testing.expectEqualSlices(u32, expected.items, code.items);
}

test "emitSplitAction .slot_to_slot round-trips an et-soc VPU <8 x f32> vector through the float scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, v8);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var code: std.ArrayList(u32) = .empty;
    defer code.deinit(allocator);
    const vpu_vspill_base: u32 = 32;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .class = 3, .value = v, .slot = 2, .move_from_slot = 0 };
    try emitSplitAction(64, allocator, &code, &func, 0, 0, 0, vpu_vspill_base, 0, true, act);

    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(allocator);
    try expected.append(allocator, encode.flw_ps(float_scratch, .x2, vpu_vspill_base + 0 * 32));
    try expected.append(allocator, encode.fsw_ps(float_scratch, .x2, vpu_vspill_base + 2 * 32));
    try std.testing.expectEqualSlices(u32, expected.items, code.items);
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
    // This backend emits no A-extension instruction, so there is no honest lowering. Both
    // IR forms are refused, and refusing must not be a panic.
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

const rv32_caps: ModelCaps = .{ .xlen = 32, .mul = false };

const Rv32Case = enum {
    wide_int,
    ret_wide,
    float,
    vector,
    aggregate,
    array,
    slice,
    atomic,
    barrier,
    matmul,
    dot,
    low_float,
    nvfp4,
    variadic,
    sret,
    variadic_call,
    mul,
    div,
    rem,
    mul_imm,
};

/// A function over an i32 and a pointer. With `bad` set it holds one thing an RV32 target cannot lower.
fn buildRv32Case(func: *Function, case: Rv32Case, bad: bool) !void {
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    const p = try func.appendBlockParam(e, ptr_t);
    var result = x;
    switch (case) {
        .wide_int => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } }) else i32_t),
        .ret_wide => result = try func.appendInst(e, if (bad) try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } }) else i32_t, .{ .iconst = 5 }),
        .float => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .float = .f32 }) else i32_t),
        .vector => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } }) else i32_t),
        .aggregate => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .@"struct" = &.{ i32_t, i32_t } }) else i32_t),
        .array => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .array = .{ .len = 4, .elem = i32_t } }) else i32_t),
        .slice => result = try func.appendBlockParam(e, if (bad) try func.types.intern(.{ .slice = .{ .elem = i32_t } }) else i32_t),
        .atomic => if (bad) {
            try func.appendAtomicRmwStmt(e, .{ .op = .add, .ptr = p, .value = x, .ordering = .relaxed, .scope = .device });
        } else try func.appendStore(e, x, p),
        .barrier => if (bad) try func.appendBarrier(e, .workgroup) else try func.appendStore(e, x, p),
        .matmul => if (bad) try func.appendMatmul(e, p, p, p, 2, 2, 2, .int8, false) else try func.appendStore(e, x, p),
        .dot => result = if (bad) try func.appendDot(e, x, x, x) else try func.appendInst(e, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } }),
        .low_float => result = if (bad) try func.appendInst(e, i32_t, .{ .decode_low_float = .{ .value = x, .format = .bf16 } }) else try func.appendInst(e, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } }),
        .nvfp4 => result = if (bad) try func.appendInst(e, i32_t, .{ .dequantize_nvfp4 = .{ .value = x, .block_scale = x, .global_scale = x, .block_application = .multiply, .global_application = .multiply } }) else try func.appendInst(e, i32_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } }),
        .variadic => func.is_variadic = bad,
        .sret => func.sret = bad,
        .variadic_call => if (bad) {
            try func.appendVoidCallV(e, "f", &.{ x, x }, 1);
        } else try func.appendVoidCall(e, "f", &.{ x, x }),
        .mul => result = try func.appendInst(e, i32_t, .{ .arith = .{ .op = if (bad) .mul else .add, .lhs = x, .rhs = x } }),
        .div => result = try func.appendInst(e, i32_t, .{ .arith = .{ .op = if (bad) .div else .sub, .lhs = x, .rhs = x } }),
        .rem => result = try func.appendInst(e, i32_t, .{ .arith = .{ .op = if (bad) .rem else .bit_xor, .lhs = x, .rhs = x } }),
        .mul_imm => result = try func.appendArithImm(e, i32_t, if (bad) .mul else .add, x, 3),
    }
    func.setTerminator(e, .{ .ret = ir.function.Ret.one(result) });
}

test "the RV32 check refuses each forbidden group and accepts the function without it" {
    const allocator = std.testing.allocator;
    inline for (std.meta.tags(Rv32Case)) |case| {
        var bad = Function.init(allocator);
        defer bad.deinit();
        try buildRv32Case(&bad, case, true);
        try std.testing.expectError(error.Unsupported, compileFunction(allocator, &bad, rv32_caps));

        var good = Function.init(allocator);
        defer good.deinit();
        try buildRv32Case(&good, case, false);
        var compiled = try compileFunction(allocator, &good, rv32_caps);
        compiled.deinit(allocator);
    }
}

test "the RV32 check refuses multiply, divide and remainder only without the M extension" {
    const allocator = std.testing.allocator;
    for ([_]Rv32Case{ .mul, .div, .rem }) |case| {
        var func = Function.init(allocator);
        defer func.deinit();
        try buildRv32Case(&func, case, true);
        var compiled = try compileFunction(allocator, &func, .{ .xlen = 32 });
        compiled.deinit(allocator);
    }
}

test "the RV32 check refuses an integer constant that fits neither i32 nor u32" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { value: i64, ok: bool }{
        .{ .value = 0x1_0000_0000, .ok = false },
        .{ .value = -0x8000_0001, .ok = false },
        .{ .value = 0xFFFF_FFFF, .ok = true },
        .{ .value = 0x7FFF_FFFF, .ok = true },
        .{ .value = -0x8000_0000, .ok = true },
    };
    for (cases) |c| {
        for ([_]bool{ false, true }) |as_imm| {
            var func = Function.init(allocator);
            defer func.deinit();
            const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
            const e = try func.appendBlock();
            const x = try func.appendBlockParam(e, u32_t);
            const r = if (as_imm)
                try func.appendArithImm(e, u32_t, .add, x, c.value)
            else
                try func.appendInst(e, u32_t, .{ .iconst = c.value });
            func.setTerminator(e, .{ .ret = ir.function.Ret.one(r) });
            if (c.ok) {
                var compiled = try compileFunction(allocator, &func, rv32_caps);
                compiled.deinit(allocator);
            } else {
                try std.testing.expectError(error.Unsupported, compileFunction(allocator, &func, rv32_caps));
            }
        }
    }
}

test "the RV32 check does not run for xlen 64" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const f64_t = try func.types.intern(.{ .float = .f64 });
    const e = try func.appendBlock();
    const a = try func.appendBlockParam(e, i64_t);
    const f = try func.appendBlockParam(e, f64_t);
    const g = try func.appendInst(e, f64_t, .{ .arith = .{ .op = .add, .lhs = f, .rhs = f } });
    _ = g;
    func.setTerminator(e, .{ .ret = ir.function.Ret.one(a) });
    var compiled = try compileFunction(allocator, &func, .{});
    compiled.deinit(allocator);
}

test "capsForModel gives xlen 64 with mul and no Tenstorrent words to every RV64 model" {
    inline for (std.meta.tags(mm.Microarch)) |t| {
        const m = mm.modelFor(t);
        if (m.arch == .riscv64 and m.features.riscv64.rv64) {
            const caps = capsForModel(m);
            try std.testing.expectEqual(@as(u7, 64), caps.xlen);
            try std.testing.expect(caps.mul);
            try std.testing.expect(!caps.ttinsn);
        }
    }
}

test "capsForModel reads tt-blackhole as an RV32 core with multiply and Tenstorrent words" {
    const caps = capsForModel(mm.modelFor(.@"tt-blackhole"));
    try std.testing.expectEqual(@as(u7, 32), caps.xlen);
    try std.testing.expect(caps.mul);
    try std.testing.expect(caps.ttinsn);
}
