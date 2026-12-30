//! This module selects x86-64 instructions. The System V AMD64 ABI puts integer
//! arguments in RDI, RSI, RDX, RCX, R8, and R9, and puts the result in RAX. The
//! module handles multiple blocks, including high-IR if and jump instructions with
//! block-parameter edge moves. It also handles comparison, division, shifts,
//! immediate-operand arithmetic, and register spilling.
//!
//! x86 arithmetic uses two operands, so the module turns `c = a op b` into
//! `mov c, a` then `op c, b`. The shared Wimmer-Franz linear-scan-on-SSA allocator
//! (`wimmer.zig`) assigns registers. A spilled value lives in a stack slot. At each
//! use, the module reloads the value into a scratch register (R10 or R11), computes
//! in the scratch register, and stores the result back. R11 also serves as the
//! parallel-move scratch register, since the two uses do not overlap in time. The
//! module reserves RAX and RDX for division, and RCX for shifts.

const std = @import("std");
const ir = @import("vulcan-ir");
const encode = @import("encode.zig");
const wimmer = @import("../wimmer.zig");
const addrfold = @import("../addrfold.zig");
const vopt = @import("vulcan-opt");
const mm = vopt.microarch;

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Reg = encode.Reg;

/// A shared no-fold analysis for paths that must ignore address folding, such as the
/// Wimmer differential compile and the allocator test hooks. Its `baseOf`, `offOf`,
/// and `isDeadAdd` behave as if nothing folded, so those paths emit the same bytes as
/// before address folding existed. `Ctx.fold` defaults to this analysis. Only `compile`
/// (which builds a real analysis) overrides it.
const empty_fold: addrfold.Analysis = addrfold.Analysis.empty;

/// The x86-64 fold predicate for `addrfold.analyze`. It folds a load or store whose
/// pointer is an `arith_imm.add(base, imm)` into a `[base + disp32]` addressing mode,
/// for any access size, since x86 mem operands carry a 32-bit signed displacement
/// regardless of width. The fold applies exactly when the add's imm fits a signed
/// 32-bit displacement. A wider imm stays an add, which builds it in a register.
/// The function returns the byte offset (equal to the add's imm) when in range, else
/// null. `analyze` calls this function only after it confirms the pointer is an
/// `arith_imm.add`, so the unwraps below are guaranteed to succeed. The code still
/// asserts them.
fn x86_64FoldOffset(_: void, func: *const Function, mem_inst: ir.function.Inst) ?i64 {
    const ptr = switch (func.opcode(mem_inst)) {
        .load => |l| l.ptr,
        .store => |st| st.ptr,
        else => unreachable, // analyze hands foldOffset only a load or store
    };
    const def = func.definingInst(ptr).?; // analyze confirmed ptr is defined by an arith_imm.add
    const add = switch (func.opcode(def)) {
        .arith_imm => |a| a,
        else => unreachable,
    };
    std.debug.assert(add.op == .add);
    if (std.math.cast(i32, add.imm) == null) return null;
    return add.imm;
}

pub const Error = std.mem.Allocator.Error || error{Unsupported};

const arg_regs = [_]Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };
const ret_reg: Reg = .rax;
const scratch1: Reg = .r10; // reload scratch for a left operand or a destination
const scratch2: Reg = .r11; // reload scratch for a right operand
const move_scratch: Reg = .r11; // parallel-move cycle scratch, does not overlap with spills

/// Where a value lives: a general register, an SSE (xmm) register, a general-register stack
/// spill slot, or an xmm stack spill slot (16-byte, holds a scalar float or a whole vector).
const Loc = union(enum) { reg: Reg, xmm: encode.Xmm, spill: u32, xmm_spill: u32 };

/// One piece of a split GPR value's life. The value lives in `loc` from position
/// `from` until the next segment, or, for the last segment, to the end of its range.
/// `segments[0].from` is the value's def position, so a lookup at any position at or
/// after the def resolves to some segment. The register allocator fills the segment
/// map when it splits a value's life. While the map is empty, `loc` falls back to the
/// whole-life `loc_of` lookup, and emission produces the same bytes as before
/// splitting existed.
const Segment = struct { from: u32, loc: Loc };

/// A store the emitter must insert at a split boundary. `at` is the instruction
/// position the store lands before, the position at which the register pool ran out
/// for a tail split. The store writes the victim's register to its new slot before
/// the taker (the value defined at `at`) overwrites that register, so the victim's
/// tail uses reload the correct bits. The shared Wimmer translation
/// (`translateAllocationX86`, consuming `walloc.actions`) produces every kind: `.store`
/// and `.reload`, the `.move` re-home, `.slot_to_slot`, and the xmm variants that set
/// `is_xmm` and read `xreg` and `xmove_from`. This is the only allocator in use.
/// `.slot_to_slot` (mirrors aarch64 isel's Wimmer bridge gap #7) re-homes a spilled
/// value from one slot to another without ever holding it in a value register.
/// `emitSplitActionX86` expands it into a reload-then-store pair through the class
/// scratch register (gpr `move_scratch`/r11, xmm `xmm_scratch`/xmm15), so `reg` and
/// `xreg` stay at their defaults and are never read for this kind.
const SplitAction = struct {
    at: u32,
    kind: enum { store, reload, move, slot_to_slot },
    value: Value,
    slot: u32 = 0,
    // GPR class (Wimmer gpr splits).
    reg: Reg = .rax,
    move_from: Reg = .rax, // `.move` source (reg -> reg re-home)
    // XMM class (Wimmer scalar-float / vector splits). `is_xmm` selects which register set the drain reads.
    is_xmm: bool = false,
    xreg: Xmm = .xmm0,
    xmove_from: Xmm = .xmm0,
    /// The source slot of a `.slot_to_slot` re-home. `slot` is the destination. Only
    /// the shared Wimmer translation produces this field.
    move_from_slot: u32 = 0,
};

/// One ordered control-flow-edge move, from the shared Wimmer path. `class` is 0 for
/// gpr or 1 for xmm. A location is a class-relative register index or a per-class
/// spill slot. The shared allocator already ordered these into a valid parallel-move
/// sequence (it reads sources before it overwrites them, and it breaks cycles through
/// the class scratch register), so the emitter replays each one as a primitive op.
const EdgeLoc = union(enum) { reg: u16, slot: u32 };
/// `wide` marks a class-1 (xmm) move of a 256-bit ymm value, emitted with vmovups (32
/// bytes) rather than movups (16 bytes). The moved value's IR type in
/// `translateAllocationX86` sets this field. It is ignored for class 0 (gpr).
const EdgeMove = struct { class: u8, src: EdgeLoc, dst: EdgeLoc, wide: bool = false };
const EdgeMoveSet = struct { pred: Block, succ: Block, moves: []EdgeMove };

const Xmm = encode.Xmm;
const xmm_arg_regs = [_]Xmm{ .xmm0, .xmm1, .xmm2, .xmm3, .xmm4, .xmm5, .xmm6, .xmm7 };
const xmm_ret: Xmm = .xmm0;
// xmm13, xmm14, and xmm15 are reserved scratch registers for operand reloads and the
// move/aliasing temp. The Wimmer xmm pool allocates xmm0 through xmm12. A reloaded
// left operand goes to op0, a right operand to op1.
const xmm_op0: Xmm = .xmm13;
const xmm_op1: Xmm = .xmm14;
const xmm_scratch: Xmm = .xmm15;

/// Whether `v` is a floating-point value. It lives in an xmm register.
fn isFloat(func: *const Function, v: Value) bool {
    return func.types.type_kind(func.valueType(v)) == .float;
}
/// Whether `v` is a SIMD vector, `<N x f32>`. It also lives in an xmm register.
fn isVector(func: *const Function, v: Value) bool {
    return func.types.type_kind(func.valueType(v)) == .vector;
}
/// Whether `v` is a 256-bit (AVX/YMM) vector, with more than four f32 lanes. Such a
/// vector needs the VEX-encoded ops rather than the 128-bit SSE ones. Today the vector
/// has exactly 8 lanes.
fn isWide(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .vector => |vec| vec.len > 4,
        else => false,
    };
}
/// Whether `v` is a double-precision (f64) scalar float.
fn isDouble(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f64,
        else => false,
    };
}
/// Whether `v` is an f16 (half). The module emulates f16: the value lives in an xmm
/// register as its f32 widening, so `isDouble(f16)` is false and every in-register op
/// naturally uses the scalar-single SSE form. The boundaries widen and narrow the
/// value with the F16C conversions. `isHalf` marks the sites that must add that
/// widening or narrowing: memory load and store, narrowing converts, the int-to-f16
/// and f32/f64-to-f16 converts, arithmetic results, and the f16 constant.
fn isHalf(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f16,
        else => false,
    };
}
/// Whether `v` is a binary128 (`f128`) scalar float. It occupies a whole 128-bit xmm
/// register (16 bytes), so its constant, memory load and store, and call-argument reload
/// use the full 128-bit `movups` form rather than the `movss`/`movsd` scalar forms an f32
/// or f64 uses. Its arithmetic, compares, and conversions have no SSE instruction and lower
/// to soft-fp libcalls before isel (see the `softfp` pass), so no f128 value reaches the
/// in-register scalar-arithmetic path here.
fn isQuad(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |f| f == .f128,
        else => false,
    };
}
/// Whether `v` lives in an xmm register, as a scalar float or a SIMD vector.
fn isXmm(func: *const Function, v: Value) bool {
    return isFloat(func, v) or isVector(func, v);
}
/// A SIMD lane's element kind: which register file a scalar extracted from, or packed
/// into, a vector lives in. The vector itself always lives in the xmm file (`isXmm`
/// covers any vector), but a lane read out of it, or a field packed into it, is a float
/// (xmm) or an integer (general register) depending on the element type. Only 32-bit
/// elements are supported, matching the `<4 x T>` lane encoders below; anything else
/// (f64, f16, i64, i8, ...) is `null`.
const LaneKind = enum { f32, i32 };
fn laneKind(func: *const Function, vector_value: Value) ?LaneKind {
    const vec = switch (func.types.type_kind(func.valueType(vector_value))) {
        .vector => |vt| vt,
        else => return null,
    };
    return switch (func.types.type_kind(vec.elem)) {
        .float => |f| if (f == .f32) .f32 else null,
        .int => |i| if (i.bits == 32) .i32 else null,
        else => null,
    };
}
/// The bit width of an integer value. Returns 64 for a non-integer, as the safe
/// 64-bit default.
fn intBits(func: *const Function, v: Value) u16 {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |i| i.bits,
        else => 64,
    };
}
/// Whether the function makes any call, direct or indirect. If it does, its frame
/// needs 16-byte call-site alignment.
fn hasCall(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .call, .call_indirect => return true,
            else => {},
        };
    }
    return false;
}

/// Close the frame and restore the callee-saved GPRs in reverse push order.
fn emitEpilogue(allocator: std.mem.Allocator, ctx: *Ctx) Error!void {
    if (ctx.frame > 0) try ctx.put(allocator, encode.aluImm(0, .rsp, ctx.frame, true)); // add rsp, frame
    var si: usize = ctx.saved.len;
    while (si > 0) {
        si -= 1;
        try ctx.put(allocator, encode.popReg(ctx.saved[si]));
    }
}

/// A call that is the last instruction of a block that returns its result, or returns nothing.
/// The callee can then return straight to our caller. The frame must hold nothing the callee
/// can see, and every argument must fit in a register.
fn tailCall(ctx: *const Ctx, block: Block, inst_idx: usize) bool {
    const func = ctx.func;
    const insts = func.blockInsts(block);
    if (inst_idx + 1 != insts.len) return false;
    if (func.is_variadic or ctx.alloca_off.count() != 0) return false;
    const inst = insts[inst_idx];
    const args, const ret_dest, const sret = switch (func.opcode(inst)) {
        .call => |c| call: {
            const name = func.symbolName(c.symbol);
            for ([_][]const u8{ "setjmp", "_setjmp", "sigsetjmp", "__sigsetjmp", "vfork" }) |twice| {
                if (std.mem.eql(u8, name, twice)) return false;
            }
            break :call .{ c.args, c.ret_dest, c.sret };
        },
        .call_indirect => |c| .{ c.args, c.ret_dest, c.sret },
        else => return false,
    };
    if (ret_dest != null or sret) return false;
    const r = switch (func.terminator(block) orelse return false) {
        .ret => |r| r,
        .jump => return false,
    };
    switch (r.count) {
        0 => {},
        1 => if (func.instResult(inst) != r.values[0]) return false,
        else => return false,
    }
    var gp: usize = 0;
    var xmm: usize = 0;
    for (func.valueList(args)) |arg| {
        if (isXmm(func, arg)) xmm += 1 else gp += 1;
    }
    return gp <= arg_regs.len and xmm <= xmm_arg_regs.len;
}

/// A rel32 branch displacement, or with `table` set, a jump table entry relative to the table.
const Fixup = struct { at: usize, target: u32, table: ?usize = null };

/// A rel32 field patched during emission to reach the code offset `target`. A `branch` field
/// ends a jcc or jmp, which relaxation may shorten.
const Local = struct { at: usize, target: usize, branch: bool };

/// Alignment padding of `len` NOPs at `at`, recomputed when code before it shrinks.
const Pad = struct { at: usize, len: usize, alignment: u16 };

/// Which relocation shape a `Reloc` records. `.call` is a `call rel32`'s displacement,
/// with addend -4 from the E8 opcode, resolved intra-module by the linker.
/// `.pcrel_lea` is a `global_addr`'s `lea rd, [rip+disp32]` displacement, with addend
/// -4 from the end of the disp32 field, patched once the symbol's runtime address is
/// known (see `applyGlobalReloc` in `link.zig`). `.got_pcrel` is a GOT-indirect
/// `global_addr`'s (`via_got`) `mov rd, qword [rip+disp32]` displacement, with addend
/// -4 and the same field math, and it emits `R_X86_64_GOTPCREL`. Its disp32 addresses
/// the symbol's `.got` slot, which a real `ld.so` fills via `R_X86_64_GLOB_DAT`. So the
/// `mov` loads the symbol's address rather than the `lea` computing it. The module uses
/// `.got_pcrel` for a data import of a `.so`'s global.
pub const Kind = enum { call, pcrel_lea, got_pcrel, to_cold, to_hot };

/// A relocation `kind` targeting `symbol`, whose disp32 field starts at byte `offset`
/// within the compiled function's code. All three kinds share the same
/// PC-relative-from-end-of-field math, `target - (offset + 4)`. Only the target and
/// the resolution point differ: `.call` resolves intra-module at link time,
/// `.pcrel_lea` resolves the symbol at map time, and `.got_pcrel` resolves the
/// symbol's GOT slot, which the dynamic linker synthesizes.
/// `.to_cold` and `.to_hot` cross between a function's hot and cold parts: `addend` is the target's
/// offset in the other part, and `symbol` is unused.
pub const Reloc = struct { offset: usize, symbol: []const u8, kind: Kind = .call, addend: i64 = 0 };

/// A compiled function: machine code plus its unresolved call relocations.
/// A source-line row: the byte offset where a source line's code begins, from
/// `debug.line` attributes.
pub const LineEntry = struct { offset: u32, line: u32 };

pub const Compiled = struct {
    code: []u8,
    relocs: []Reloc,
    lines: []LineEntry = &.{},
    // The blocks expected to run rarely, split off for a separate section, and their relocations.
    cold: []u8 = &.{},
    cold_relocs: []Reloc = &.{},

    pub fn deinit(self: *Compiled, allocator: std.mem.Allocator) void {
        allocator.free(self.code);
        allocator.free(self.relocs);
        allocator.free(self.lines);
        allocator.free(self.cold);
        allocator.free(self.cold_relocs);
    }
};

const Ctx = struct {
    func: *const Function,
    loc_of: std.AutoHashMapUnmanaged(Value, Loc) = .{},
    code: std.ArrayList(u8) = .empty,
    fixups: std.ArrayList(Fixup) = .empty,
    locals: std.ArrayList(Local) = .empty,
    pads: std.ArrayList(Pad) = .empty,
    relocs: std.ArrayList(Reloc) = .empty,
    lines: std.ArrayList(LineEntry) = .empty,
    last_line: u32 = 0,
    xmm_base: i32 = 0, // rsp offset of the xmm spill area (16-byte slots)
    alloca_base: i32 = 0, // rsp offset of the alloca region (sits above the spill areas)
    // System V variadic define side, meaningful only when `func.is_variadic`. `frame` is
    // the total `sub rsp` amount, threaded here so `va_start` can address the first
    // incoming stack arg ([rsp+frame+8]). `rsa_off` is the rsp offset of the 176-byte
    // register-save area the prologue reserves and fills. Both stay 0 for a
    // non-variadic function, where the module never emits a `va_*` op.
    frame: i32 = 0,
    rsa_off: i32 = 0,
    // Number of callee-saved GPRs the prologue pushed before `sub rsp` (the `saved`
    // slice length). Each push sits above the frame, between it and the return
    // address, so the first incoming stack argument sits 8 bytes higher per pushed
    // register. `va_start`'s overflow_arg_area must add this.
    saved_count: u32 = 0,
    alloca_off: std.AutoHashMapUnmanaged(Value, u32) = .{}, // each alloca result -> its byte offset in that region
    // Split GPR values only: maps a value to its ascending-by-`from` segment list. An
    // empty list means no value was split, so `loc` falls back to `loc_of` and
    // emission produces the same bytes as before splitting existed.
    segments: std.AutoHashMapUnmanaged(Value, []Segment) = .{},
    // Stores to emit at split boundaries, in ascending-`at` order after the sort in
    // `compile`. An empty list means no value was split, so emission produces the
    // same bytes as before splitting existed.
    actions: std.ArrayList(SplitAction) = .empty,
    def_pos: []u32 = &.{}, // per value: its def position (duped from local liveness, and the emission assert reads it)
    pos: u32 = 0, // current emission position, threaded per instruction so `loc` can pick the active segment
    // Precomputed, already-ordered control-flow-edge moves, from the shared Wimmer
    // path only. When `edge_move_driven` is set, `emitMoves` replays the set for the
    // current edge instead of deriving block-parameter moves. Both stay empty or
    // false for the default path, so emission produces the same bytes as before this
    // path existed.
    edge_moves: []EdgeMoveSet = &.{},
    edge_move_driven: bool = false,
    /// Per value, whether a machine instruction reads it from a register. Empty means all.
    reg_read: []const bool = &.{},
    /// The first numbering position of each block, plus one past the end.
    block_pos: []const u32 = &.{},
    /// Per block, whether an allocator action lands inside it.
    block_busy: []const bool = &.{},
    /// Per block, whether it dispatches a jump table.
    dense_root: []const bool = &.{},
    // Address-mode-fold analysis, consulted by the load/store emit arms and the
    // dead-add skip. Defaults to the empty analysis, where nothing folds, so the
    // Wimmer path and the allocator test hooks produce the same bytes as before
    // folding existed. `compile` overrides it with a real analysis of `func`.
    fold: *const addrfold.Analysis = &empty_fold,
    // Model-tuned capability flags (see `ModelCaps`). Every field defaults to inert
    // (false), so any caller that does not thread a model (`compile`, the Wimmer
    // differential compile, the allocator test hooks) produces the same bytes as
    // before `ModelCaps` existed. Only `compileWithCaps` (via `selectFunctionForModel`)
    // ever sets a field true.
    caps: ModelCaps = .{},
    // The current block's instruction slice and the index of the instruction being
    // emitted. `emitFromAllocation`'s inner loop refreshes both each iteration, before
    // it dispatches to `lowerInst` or `emitIf`. These back `fusesIntoNextIf`: the icmp
    // arm consults `cur_insts[cur_idx]` (itself) to decide whether to skip its
    // materialization, and `emitIf` consults `cur_insts[cur_idx - 1]` (the
    // immediately preceding instruction) to decide whether to fuse. They default to
    // an empty slice and 0, which the code never reads, since no caller reaches
    // either predicate without the loop setting real values first.
    cur_insts: []const ir.function.Inst = &.{},
    cur_idx: usize = 0,
    // The callee-saved GPRs the prologue pushed, popped by each epilogue.
    saved: []const Reg = &.{},
    // The call being lowered ends the function, so it leaves through the epilogue and a jump.
    tail: bool = false,
    // Each compare that runs as a `test`, see `applyTestFolds`.
    tests: ?*const std.AutoHashMapUnmanaged(ir.function.Inst, TestFold) = null,
    // The first block of the cold tail that moves to its own section, or null for none.
    cold_block: ?usize = null,
    // Where the cold part starts once relaxation settles, and each branch that crosses the cut.
    cold_at: ?usize = null,
    crossings: std.ArrayList(Crossing) = .empty,

    fn loc(self: *const Ctx, v: Value) Loc {
        if (self.segments.get(v)) |segs| {
            var chosen = segs[0]; // non-empty, ascending by `from`
            for (segs) |s| {
                if (s.from <= self.pos) chosen = s else break;
            }
            return chosen.loc;
        }
        return self.loc_of.get(v).?;
    }
    fn put(self: *Ctx, allocator: std.mem.Allocator, inst: encode.Inst) Error!void {
        try self.code.appendSlice(allocator, inst.slice());
    }
    fn xmmDisp(self: *const Ctx, slot: u32) i32 {
        return self.xmm_base + @as(i32, @intCast(slot)) * 32;
    }
    /// The register holding `v`, reloading it from its spill slot into `scratch`.
    fn use(self: *Ctx, allocator: std.mem.Allocator, v: Value, scratch: Reg) Error!Reg {
        return switch (self.loc(v)) {
            .reg => |r| r,
            .spill => |slot| {
                try self.put(allocator, encode.movFromStack(scratch, slotDisp(slot)));
                return scratch;
            },
            .xmm, .xmm_spill => unreachable, // a gpr consumer never sees an xmm value
        };
    }
    /// A register to compute `v` into (its own register, or `scratch` if spilled).
    fn dst(self: *const Ctx, v: Value, scratch: Reg) Reg {
        return switch (self.loc(v)) {
            .reg => |r| r,
            .spill => scratch,
            .xmm, .xmm_spill => unreachable,
        };
    }
    /// Store a freshly-computed `v` (in `reg`) back to its spill slot, if any.
    fn store(self: *Ctx, allocator: std.mem.Allocator, v: Value, reg: Reg) Error!void {
        switch (self.loc(v)) {
            .reg => {},
            .spill => |slot| try self.put(allocator, encode.movToStack(slotDisp(slot), reg)),
            .xmm, .xmm_spill => unreachable,
        }
    }

    /// The xmm register holding `v`, reloading a spilled value into `scratch` (movups for a
    /// vector, movss for a scalar float).
    fn useXmm(self: *Ctx, allocator: std.mem.Allocator, v: Value, scratch: Xmm) Error!Xmm {
        return switch (self.loc(v)) {
            .xmm => |x| x,
            .xmm_spill => |slot| {
                // Each slot is 32 bytes. A 256-bit vmovups reloads a whole `<8 x f32>`.
                // A 128-bit movups reloads a scalar float, a double, or a `<4 x f32>`
                // (the low 16 bytes). Neither instruction truncates.
                if (isWide(self.func, v)) {
                    try self.put(allocator, encode.vmovupsLoad(scratch, self.xmmDisp(slot)));
                } else {
                    try self.put(allocator, encode.movupsLoad(scratch, self.xmmDisp(slot)));
                }
                return scratch;
            },
            else => error.Unsupported,
        };
    }
    /// The xmm register to compute `v` into (its own register, or `scratch` if spilled).
    fn dstXmm(self: *const Ctx, v: Value, scratch: Xmm) Error!Xmm {
        return switch (self.loc(v)) {
            .xmm => |x| x,
            .xmm_spill => scratch,
            else => error.Unsupported,
        };
    }
    /// Store a freshly-computed xmm `v` (in `reg`) back to its spill slot, if any.
    fn storeXmm(self: *Ctx, allocator: std.mem.Allocator, v: Value, reg: Xmm) Error!void {
        switch (self.loc(v)) {
            .xmm_spill => |slot| if (isWide(self.func, v)) {
                try self.put(allocator, encode.vmovupsStore(self.xmmDisp(slot), reg));
            } else {
                try self.put(allocator, encode.movupsStore(self.xmmDisp(slot), reg));
            },
            else => {},
        }
    }
};

fn slotDisp(slot: u32) i32 {
    return @intCast(slot * 8);
}

/// Capabilities a model-aware call site threads into `compileWithCaps`. These fields
/// are grouped into one struct, rather than growing `compileWithCaps`'s parameter list
/// one flag per model feature, so adding the next capability never touches every
/// existing call site. `.{}`, where every field is false, is exactly today's behavior
/// for every non-model caller (`compile`/`selectFunction`, the Wimmer differential
/// compile, and the allocator test hooks). Both flags are inert (false) for those
/// callers, so nothing they gate (the `fusesIntoNextIf` and `fusesArithIntoBranch`
/// call sites in `emitIf`/`lowerInst`) ever fires for them.
pub const ModelCaps = struct {
    /// Fuse a compare into its consumer branch: CMP+Jcc becomes a single
    /// flags-setting compare directly followed by the conditional jump, skipping the
    /// separate `setcc`/`test` materialization. This is not base-ISA on x86-64, since
    /// every model still executes a `cmp`, and this flag is about whether the front
    /// end recognizes the macro-op pair. So the flag defaults to false. It gates
    /// `fusesIntoNextIf`, which `fusesArithIntoBranch` also requires.
    fuse_cmp_branch: bool = false,
    /// Fuse an arithmetic op's flag-setting form into its consumer branch, for
    /// example an `add` whose flags are consumed directly by the next `jcc`, without
    /// a separate `cmp`/`test`. Defaults to false. It gates `fusesArithIntoBranch`,
    /// together with `fuse_cmp_branch`, since the fold lives inside the
    /// compare-and-branch path, so both must be on.
    fuse_arith_branch: bool = false,
    /// Align loop tops to this many bytes. Zero or one leaves the code unpadded.
    fetch_align: u16 = 0,
    /// Align each function start to this many bytes. Zero takes the target default.
    func_align: u16 = 0,
    /// Move the blocks expected to run rarely to a separate cold part.
    split_cold: bool = false,
};

/// Select x86-64 machine code for `func` (code only, call relocations dropped). Caller
/// owns the slice.
pub fn selectFunction(allocator: std.mem.Allocator, func: *const Function) Error![]u8 {
    const compiled = try compile(allocator, func);
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// Compile `func` tuned to `model`. The machine-level hooks read the model's fusion
/// table (see `capsForModel`). An inert model, with an empty `.fusion` and no
/// `cmp_branch`/`arith_branch` rule, makes this produce the same bytes as
/// `selectFunction`.
pub fn selectFunctionForModel(allocator: std.mem.Allocator, func: *const Function, model: *const mm.Model) Error![]u8 {
    // Passing a foreign-arch model here is a caller bug, not a runtime fault.
    std.debug.assert(model.arch == .x86_64);
    const compiled = try compileWithCaps(allocator, func, capsForModel(model));
    allocator.free(compiled.relocs);
    allocator.free(compiled.lines);
    return compiled.code;
}

/// The `ModelCaps` that `selectFunctionForModel` builds for `model`. This is split
/// out so the model-to-caps mapping is unit-testable without compiling a whole
/// function. It asserts `model.arch == .x86_64`, same as the caller above.
pub fn capsForModel(model: *const mm.Model) ModelCaps {
    std.debug.assert(model.arch == .x86_64);
    return .{
        .fuse_cmp_branch = model.fuses(.cmp_branch),
        .fuse_arith_branch = model.fuses(.arith_branch),
        .fetch_align = model.fetch_align,
        .func_align = model.func_align,
    };
}

test "x86_64 capsForModel reads cascadelake-sp fusion: cmp and arith on" {
    const caps = capsForModel(mm.modelFor(.@"cascadelake-sp"));
    try std.testing.expect(caps.fuse_cmp_branch);
    try std.testing.expect(caps.fuse_arith_branch);
}

/// Run the shared Wimmer allocation for `func`, on a throwaway clone so the caller's
/// function stays untouched, and hand its per-value segment lists to `f`. The Wimmer
/// allocation is the production allocator, so the split/re-home test gates measure
/// the same allocator that `compile` uses. This helper skips the address-fold
/// rewrite that `compile` runs first, since that rewrite only matters for functions
/// with foldable addresses, and the split/re-home test inputs are fold-free
/// arithmetic. A value's `[]wimmer.Segment` is ascending by `from`, and each
/// segment's `loc` is a register (`.reg`) or a spill slot (`.slot`), uniformly
/// across the gpr and xmm classes.
fn forEachWimmerSegments(allocator: std.mem.Allocator, func: *const Function, comptime f: fn ([]const wimmer.Segment, *usize) void) Error!usize {
    var work = try func.clone(allocator);
    defer work.deinit();
    try splitCriticalEdgesInPlace(allocator, &work);
    var desc = try x86_64RegDescription(allocator, &work);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);
    var count: usize = 0;
    var it = walloc.segments.iterator();
    while (it.next()) |e| f(e.value_ptr.*, &count);
    return count;
}

/// Test hook: report how many values the shared Wimmer allocator split, where the
/// value's life spans more than one segment, for example a register prefix plus a
/// spill tail. Zero means no split occurred. The execution tests call this to assert
/// a case actually exercises the splitter before they check its results, since the
/// production allocator is Wimmer, so this measures the real path.
pub fn splitCountForTest(allocator: std.mem.Allocator, func: *const Function) Error!usize {
    const count = struct {
        fn f(segs: []const wimmer.Segment, c: *usize) void {
            if (segs.len > 1) c.* += 1;
        }
    };
    return forEachWimmerSegments(allocator, func, count.f);
}

/// Test hook: report how many values the shared Wimmer allocator re-homed, meaning a
/// value whose segment list holds a register (`.reg`) segment after a spill (`.slot`)
/// segment. Such a value was spilled, then brought back into a register for its
/// remaining tail uses. This hook exists so an execution test can prove a
/// reload-into-register actually fired, not merely that a value was spilled, which a
/// plain per-use slot read would also satisfy.
pub fn reHomeCountForTest(allocator: std.mem.Allocator, func: *const Function) Error!usize {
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
    return forEachWimmerSegments(allocator, func, count.f);
}

/// Test hook: expand NVFP4 through the production shared pass, allocate the
/// resulting scalar IR with Wimmer, and count integer and f32 values which own a
/// real spill segment. Fresh SSA definitions start in registers by allocator
/// invariant, so these slots demonstrate pressure-driven operand reloads or
/// later result spills without changing allocation policy for the test.
pub fn nvFp4SpillCountsForTest(allocator: std.mem.Allocator, func: *const Function) Error!struct { integer: usize, float: usize } {
    var work = try func.clone(allocator);
    defer work.deinit();
    _ = try ir.expand.expandNvFp4(allocator, &work);
    try splitCriticalEdgesInPlace(allocator, &work);
    var desc = try x86_64RegDescription(allocator, &work);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);

    var integer: usize = 0;
    var float: usize = 0;
    var it = walloc.segments.iterator();
    while (it.next()) |entry| {
        var has_slot = false;
        for (entry.value_ptr.*) |segment| {
            if (segment.loc == .slot) {
                has_slot = true;
                break;
            }
        }
        if (!has_slot) continue;
        switch (work.types.type_kind(work.valueType(entry.key_ptr.*))) {
            .int => integer += 1,
            .float => |kind| if (kind == .f32) {
                float += 1;
            },
            else => {},
        }
    }
    return .{ .integer = integer, .float = float };
}

/// Compile `func` to machine code plus its call relocations. The caller owns the
/// result. This function delegates to `compileWithCaps` with the inert (all-false)
/// `ModelCaps`, so it produces the same bytes no matter what `compileWithCaps` grows
/// to support.
pub fn compile(allocator: std.mem.Allocator, func: *const Function) Error!Compiled {
    return compileWithCaps(allocator, func, .{});
}

/// Like `compile`, but tuned by `caps` (see `ModelCaps`). `compile` is exactly this
/// function with `.{}`, where every flag is inert. So a caller that passes the
/// default caps gets the same allocation, with the model-tuned emission seams
/// (fusion) turned off.
///
/// This is the production register allocator: the shared Wimmer-Franz
/// linear-scan-on-SSA allocator. There is no fallback to the retired native linear
/// scan (`assignRegs`/`assignXmm`, now removed). The pipeline is exactly
/// `compileFunctionWimmerX86Fold`'s pipeline (splitCriticalEdges, then
/// addrfold.analyze, then applyFoldRewriteX86, then x86_64RegDescription, then
/// wimmer.allocate, then translateAllocationX86, then emitFromAllocation), but it
/// runs on an independently owned deep `clone`. This way the public `*const
/// Function` entry points (`selectFunction`, `selectFunctionForModel`, `compile`)
/// never touch a caller's function, since a caller may reuse or share its function
/// across backends. The real `caps` and the real `fold` analysis are threaded to
/// emission, unlike the differential compile's empty-fold, inert-caps compile.
pub fn compileWithCaps(allocator: std.mem.Allocator, func: *const Function, caps: ModelCaps) Error!Compiled {
    // This backend now lowers f16 here via F16C. The value is held as its f32
    // widening in an xmm register, all arithmetic uses scalar-single SSE, and
    // hardware vcvtph2ps/vcvtps2ph conversions run at the boundaries. The other
    // backends still reject f16 via `functionUsesF16`, but x86_64 no longer does.
    // This backend handles only scalar f16, so it still cleanly rejects f16 nested
    // in a vector or aggregate, which would otherwise fall through to the
    // raw-vector path and miscompile the half lanes.
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;

    // The Wimmer pipeline mutates the function: splitCriticalEdges appends
    // forwarding blocks, and applyFoldRewriteX86 repoints folded pointers and
    // removes dead adds. But the public entry points take `*const Function`, so the
    // code works on an independently owned deep `clone` and leaves the caller's
    // function byte-for-byte pristine. This keeps every public `*const` signature
    // unchanged.
    var work = try func.clone(allocator);
    defer work.deinit();

    _ = try ir.expand.expandNvFp4(allocator, &work);
    _ = try ir.expand.expandLowFloat(allocator, &work);
    // x86_64 has no native `reduce`/`splat` lowering (only aarch64 does), so every
    // function runs through the shared expansion before isel ever sees either opcode.
    _ = try ir.expand.expandVectorLanes(allocator, &work);

    // Lower binary128 arithmetic, compares, conversions, and sqrt to soft-fp libcalls before
    // anything numbers the IR, so the call clobbers and argument placement are visible to the
    // register allocator. f128 data movement stays native and is untouched.
    _ = try ir.softfp.lower(allocator, &work);

    // Split critical edges first, before the code builds any numbering. The shared
    // resolver needs a block on every critical edge to place its shuffle moves.
    try splitCriticalEdgesInPlace(allocator, &work);

    // Neutralize every block unreachable from the entry, before the code builds any
    // numbering. A pass that raises a loop nest into one op could orphan its
    // blocks, since the IR has no block-delete. That would leave instructions that
    // use values defined in reachable blocks. The shared `buildIntervals` walks all
    // blocks, so such a value would get a live range built entirely from the dead
    // region, and would trip the allocator's SSA def-in-range assert. Emptying
    // every unreachable block's params, instructions, and terminator removes those
    // spurious uses. This backend emits every block, so it does not consume the
    // returned reachable set. `emitFromAllocation` detects a neutralized block by
    // its emptied shape (no instructions and a null terminator) and emits nothing
    // for it. This is a no-op for a function whose blocks are all reachable, so
    // output stays the same for every existing caller.
    const reachable = try ir.reachable.neutralizeUnreachable(allocator, &work);
    allocator.free(reachable);

    // Address-mode folding is a pre-allocation IR rewrite, so it stays sound under
    // the fold-agnostic shared Wimmer allocator, which reads only the actual IR
    // operands. `analyze` recognizes each foldable `p = arith_imm.add(base, imm);
    // load/store(p)`. `applyFoldRewriteX86` then repoints each folded mem op's
    // `ptr` to `base` and drops the dead adds in the clone, so the allocator keeps
    // `base` live to the load/store. The same analysis threads into emission via
    // `ctx.fold`. `folds` is keyed by the surviving mem inst, so `baseOf`/`offOf`
    // stay consistent with the rewritten IR.
    var fold = try addrfold.analyze(allocator, &work, {}, x86_64FoldOffset);
    defer fold.deinit(allocator);
    applyFoldRewriteX86(&work, &fold);
    var tests: std.AutoHashMapUnmanaged(ir.function.Inst, TestFold) = .{};
    defer tests.deinit(allocator);
    if (caps.fuse_cmp_branch) try applyTestFolds(allocator, &work, &tests);

    var desc = try x86_64RegDescription(allocator, &work);
    defer desc.deinit(allocator);
    const reg_ctx: X86_64RegCtx = .{ .fold = &fold };
    desc.ctx = &reg_ctx;
    var walloc = try wimmer.allocate(allocator, &work, &desc);
    defer walloc.deinit(allocator);

    const reg_read = try registerReads(allocator, &work, &reg_ctx);
    defer allocator.free(reg_read);
    var ctx = Ctx{ .func = &work, .fold = &fold, .caps = caps, .reg_read = reg_read, .tests = &tests };
    defer ctx.loc_of.deinit(allocator);
    defer ctx.code.deinit(allocator);
    defer ctx.fixups.deinit(allocator);
    defer ctx.locals.deinit(allocator);
    defer ctx.pads.deinit(allocator);
    defer ctx.relocs.deinit(allocator);
    defer ctx.lines.deinit(allocator);
    defer ctx.alloca_off.deinit(allocator);
    defer {
        var seg_it = ctx.segments.valueIterator();
        while (seg_it.next()) |s| allocator.free(s.*);
        ctx.segments.deinit(allocator);
    }
    defer ctx.actions.deinit(allocator);
    defer ctx.crossings.deinit(allocator);
    // `def_pos` is always a heap-owned dupe. The `&.{}` sentinel is a zero-length
    // slice with no backing allocation, so freeing it is a no-op. So an
    // unconditional free is safe.
    defer allocator.free(ctx.def_pos);
    defer {
        for (ctx.edge_moves) |es| allocator.free(es.moves);
        allocator.free(ctx.edge_moves);
    }

    var saved: std.ArrayList(Reg) = .empty;
    defer saved.deinit(allocator);
    var num_slots: u32 = 0;
    var xmm_slots: u32 = 0;
    try translateAllocationX86(allocator, &work, &walloc, &ctx, &num_slots, &xmm_slots, &saved);
    // The code does not re-sort `ctx.actions`. It came straight from
    // `walloc.actions`, already ordered ascending by `at`, with each same-position
    // cluster hazard-free through the shared `orderIntraActions`.
    const frame = try frameLayout(allocator, &ctx, &work, num_slots, xmm_slots, saved.items.len);
    var compiled = try emitFromAllocation(allocator, &ctx, &work, frame, saved.items);
    errdefer compiled.deinit(allocator);

    // Every `Reloc.symbol` is a borrowed slice into the emitting function's symbol
    // storage. The contract is that those names outlive `Compiled`, since the
    // caller's function does. Emission borrowed them from the clone, whose storage
    // `work.deinit` frees on return. So the code re-points each name to the
    // original `func`'s identical, longer-lived symbol string. The clone
    // re-interned symbols one to one, so the same name exists there. This keeps
    // the borrowed-name contract intact.
    for ([_][]Reloc{ compiled.relocs, compiled.cold_relocs }) |relocs| for (relocs) |*r| {
        if (r.kind != .to_cold and r.kind != .to_hot) r.symbol = rebindSymbolName(func, r.symbol);
    };
    return compiled;
}

/// The longer-lived symbol string equal to `name`. Most relocations name a callee the
/// function itself interned, so the match is `func`'s own copy. A soft-fp libcall symbol
/// (`__addtf3`, ...) is added to the clone by `softfp.lower`, not the caller's function, so it
/// has no match there; it is one of the pass's static string literals, which outlive every
/// `Compiled`, so the code re-points it to that literal. Any other miss is a codegen bug.
fn rebindSymbolName(func: *const Function, name: []const u8) []const u8 {
    var i: u32 = 0;
    while (i < func.symbolCount()) : (i += 1) {
        const s = func.symbolName(i);
        if (std.mem.eql(u8, s, name)) return s;
    }
    return ir.softfp.staticName(name) orelse unreachable;
}

/// Compute the stack frame and fill the xmm and alloca bases on `ctx`. Frame
/// layout: general spills (8 bytes each), then the xmm spill area (32-byte slots
/// at a 16-aligned base, sized for a whole 256-bit ymm. A scalar or 128-bit value
/// uses the low half), then the alloca region. `num_pushed` is how many
/// callee-saved GPRs the prologue pushes before the `sub rsp`. A function that
/// makes calls must keep RSP 16-aligned at the call site. Entry RSP is 8 (mod 16),
/// and each push subtracts 8, so the `sub` amount must restore 16-alignment. That
/// means frame is congruent to 8 - 8*num_pushed (mod 16): +8 when an even count
/// was pushed (including 0, the default), +0 when odd. A leaf function, with no
/// call, needs no padding.
fn frameLayout(allocator: std.mem.Allocator, ctx: *Ctx, func: *const Function, num_slots: u32, xmm_slots: u32, num_pushed: usize) Error!i32 {
    const xmm_base: u64 = (@as(u64, num_slots) * 8 + 15) & ~@as(u64, 15);
    ctx.xmm_base = @intCast(xmm_base);
    const alloca_base: u64 = (xmm_base + @as(u64, xmm_slots) * 32 + 15) & ~@as(u64, 15);
    ctx.alloca_base = @intCast(alloca_base);
    const alloca_bytes = try computeAllocaSlots(allocator, func, &ctx.alloca_off);
    var frame_base = (alloca_base + alloca_bytes + 15) & ~@as(u64, 15);
    // A variadic function reserves the 176-byte System V register-save area at a
    // 16-byte-aligned frame offset, since the movaps xmm block needs 16-byte
    // alignment. 176 is a multiple of 16, so the frame top stays aligned. This
    // applies only when `is_variadic`, so a non-variadic frame is unchanged.
    if (func.is_variadic) {
        ctx.rsa_off = @intCast(frame_base);
        frame_base += 176;
    }
    // A leaf, non-variadic function needs no call-site alignment padding. The code
    // treats a variadic function like a function that makes calls, for alignment,
    // since its save area must be 16-byte-aligned in absolute terms for movaps.
    // The same padding rule delivers that: entry RSP is 8 mod 16, an even push
    // count keeps that, so a +8 pad makes RSP 16-aligned after the `sub`.
    if (!hasCall(func) and !func.is_variadic) return @intCast(frame_base);
    const pad: u64 = if (num_pushed % 2 == 0) 8 else 0;
    return @intCast(frame_base + pad);
}

/// Emit machine code from a finished, filled `ctx` (allocations, segments,
/// actions, edge moves), plus the computed `frame` and the callee-saved GPRs
/// `saved` to preserve. This is the emission half of `compile`, split out so the
/// shared Wimmer allocator (`compileFunctionWimmerX86`) can drive the same proven
/// emission. `saved` is empty for the default path, since its pool is
/// caller-saved, so the push/pop prologue is inert and the output stays the same.
/// The code pushes `saved` in the given order at the prologue, before `sub rsp`,
/// and pops it in reverse order at each epilogue, after `add rsp`.
fn emitFromAllocation(allocator: std.mem.Allocator, ctx: *Ctx, func: *const Function, frame: i32, saved: []const Reg) Error!Compiled {
    const nblocks = func.blockCount();
    const block_start = try allocator.alloc(usize, nblocks);
    defer allocator.free(block_start);
    const block_pos = try allocator.alloc(u32, nblocks + 1);
    defer allocator.free(block_pos);
    block_pos[0] = 0;
    for (0..nblocks) |bi| {
        block_pos[bi + 1] = block_pos[bi] + 2 + @as(u32, @intCast(func.blockInsts(@fromBackingInt(@intCast(bi))).len));
    }
    const block_busy = try allocator.alloc(bool, nblocks);
    defer allocator.free(block_busy);
    @memset(block_busy, false);
    var busy_block: usize = 0;
    for (ctx.actions.items) |action| {
        while (busy_block + 1 < nblocks and action.at >= block_pos[busy_block + 1]) busy_block += 1;
        block_busy[busy_block] = true;
    }
    ctx.block_pos = block_pos;
    ctx.block_busy = block_busy;
    defer {
        ctx.block_pos = &.{};
        ctx.block_busy = &.{};
    }
    const skip_dispatch = try allocator.alloc(bool, nblocks);
    defer allocator.free(skip_dispatch);
    @memset(skip_dispatch, false);
    const dense_switches = try findDenseSwitches(allocator, ctx, skip_dispatch);
    const dense_root = try allocator.alloc(bool, nblocks);
    defer allocator.free(dense_root);
    for (dense_switches, dense_root) |plan, *root| root.* = plan != null;
    ctx.dense_root = dense_root;
    defer ctx.dense_root = &.{};
    // A pure forwarding block emits no code: every branch into it is retargeted to its final
    // destination, and fall-through only goes to a block that emits code. Execution enters at
    // block 0, so it always emits.
    for (1..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        if (forwardedBlock(ctx, block) != block) skip_dispatch[bi] = true;
    }
    if (ctx.caps.split_cold) ctx.cold_block = coldTail(allocator, func, skip_dispatch);
    const loop_top = try loopTops(allocator, ctx);
    defer allocator.free(loop_top);
    const decided = try decidedBranches(allocator, func);
    defer allocator.free(decided);
    defer {
        for (dense_switches) |plan| if (plan) |p| allocator.free(p.targets);
        allocator.free(dense_switches);
    }

    // Prologue: push the used callee-saved GPRs, a no-op for the default path.
    // Then reserve the spill frame, then move each argument from its ABI register
    // to the entry parameter's location, either a register parallel move or a
    // store for a spilled parameter. The pushes sit above the frame, at higher
    // addresses than the `sub rsp` region, so they do not affect spill-slot
    // offsets.
    for (saved) |r| try ctx.put(allocator, encode.pushReg(r));
    if (frame > 0) try ctx.put(allocator, encode.aluImm(5, .rsp, frame, true)); // sub rsp, frame (64-bit stack ptr)
    ctx.frame = frame; // threaded so `va_start` can address the first incoming stack arg
    ctx.saved_count = @intCast(saved.len); // pushed regs shift the incoming stack args up
    ctx.saved = saved;
    // System V variadic register-save area: before the argument-homing move
    // below, which may overwrite the incoming arg registers, the code spills
    // every integer arg register into the save area, then conditionally spills
    // the xmm arg registers. The FP save is gated on AL, since the caller passes
    // the count of vector registers used, so a non-variadic caller with AL=0
    // skips the movaps block. The module emits this only for a variadic
    // definition, so a normal function's prologue stays the same.
    if (func.is_variadic) try emitVariadicSave(allocator, ctx);
    // System V passes general args in rdi, rsi, and so on, and fp args in xmm0,
    // xmm1, and so on, as separate sequences. So each class has its own
    // incoming-register index.
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    var arg_moves: std.ArrayList(Move) = .empty;
    defer arg_moves.deinit(allocator);
    var gpr_i: usize = 0;
    var xmm_i: usize = 0;
    // Args beyond the ABI registers arrive on the stack, in declaration order. At
    // entry, [rsp+frame] holds the return address, since the prologue already did
    // `sub rsp, frame`. So the first stack arg is at [rsp+frame+8], the next at
    // [rsp+frame+16], and so on.
    var stack_arg: u32 = 0;
    for (eparams) |p| {
        if (isXmm(func, p)) {
            // A vector param also lives in an xmm register, so the code classifies
            // it by isXmm (float or vector), matching the call-site arg handling.
            // A scalar float moves or stores as 128-bit (movups). The extra
            // lanes are harmless. A 128-bit vector moves as movups. A 256-bit vector
            // moves as vmovups, so no lanes are dropped.
            if (xmm_i >= xmm_arg_regs.len) {
                // Fp stack arg. System V lays these out in 8-byte slots above the
                // return address and the saved GPRs, so slot k is at [rsp + frame +
                // 8 + saved_count*8 + k*8], as in the gp arm below. The code
                // handles only a scalar float. A vector on the stack would
                // span several slots, which is rare and unsupported. It loads the
                // arg (scalar movss) into the param's home, via the xmm scratch
                // when the home is a spill slot.
                // An f64 stack arg would need a 64-bit `movsd` load, since movss
                // reads only its low 4 bytes and would truncate the double. So
                // the code rejects it fail-closed until a movsd path exists.
                if (isVector(func, p) or isWide(func, p) or isDouble(func, p)) return error.Unsupported;
                const off: i32 = frame + 8 + (@as(i32, @intCast(ctx.saved_count)) + @as(i32, @intCast(stack_arg))) * 8;
                stack_arg += 1;
                switch (ctx.loc(p)) {
                    .xmm => |x| try ctx.put(allocator, encode.movssLoad(x, off)),
                    .xmm_spill => |slot| {
                        try ctx.put(allocator, encode.movssLoad(xmm_scratch, off));
                        try ctx.put(allocator, encode.movssStore(ctx.xmmDisp(slot), xmm_scratch));
                    },
                    else => unreachable,
                }
                continue;
            }
            const incoming = xmm_arg_regs[xmm_i];
            xmm_i += 1;
            switch (ctx.loc(p)) {
                .xmm => |x| if (x != incoming) try ctx.put(allocator, if (isWide(func, p)) encode.vmovupsRR(x, incoming) else encode.movupsRR(x, incoming)), // no fp move cycles for a single arg
                .xmm_spill => |slot| try ctx.put(allocator, if (isWide(func, p)) encode.vmovupsStore(ctx.xmmDisp(slot), incoming) else encode.movupsStore(ctx.xmmDisp(slot), incoming)),
                else => unreachable,
            }
        } else {
            if (gpr_i >= arg_regs.len) {
                // Gp stack arg. It arrives in the same incoming-stack sequence as
                // an fp stack arg, since System V numbers overflow args together
                // in declaration order, so it uses the shared `stack_arg` counter.
                // Above the frame, the prologue also pushed the used callee-saved
                // GPRs, so the return address sits at [rsp + frame +
                // saved_count*8], and stack-arg slot k is at [rsp + frame + 8 +
                // saved_count*8 + k*8]. This is the same formula `va_start` uses
                // for `overflow_arg_area` (see `emitVaStart`). A vulcan call site
                // cannot pass an fp stack arg, but a host caller can, so the fp
                // arm above uses this formula too. It loads the arg into its home
                // register, or via a scratch register when the home is a spill slot.
                const off: i32 = frame + 8 + (@as(i32, @intCast(ctx.saved_count)) + @as(i32, @intCast(stack_arg))) * 8;
                stack_arg += 1;
                switch (ctx.loc(p)) {
                    .reg => |r| try ctx.put(allocator, encode.movFromStack(r, off)),
                    .spill => |slot| {
                        try ctx.put(allocator, encode.movFromStack(scratch1, off));
                        try ctx.put(allocator, encode.movToStack(slotDisp(slot), scratch1));
                    },
                    .xmm, .xmm_spill => unreachable,
                }
                continue;
            }
            const incoming = arg_regs[gpr_i];
            gpr_i += 1;
            switch (ctx.loc(p)) {
                .spill => |slot| try ctx.put(allocator, encode.movToStack(slotDisp(slot), incoming)),
                .reg => |r| if (r != incoming) try arg_moves.append(allocator, .{ .src = incoming, .dst = r }),
                .xmm, .xmm_spill => unreachable,
            }
        }
    }
    try parallelMove(allocator, ctx, &arg_moves);

    // `pos_base` is the current block's param-row position. It mirrors
    // translateAllocationX86's numbering exactly: param row, then one slot per
    // instruction, then one terminator slot. So the `ctx.pos` set per instruction
    // below equals the position each value's def was numbered at. When
    // `segments` is empty, the pos is otherwise unobservable, so the
    // pos-coupling assert is how the code catches a threading bug.
    var pos_base: u32 = 0;
    var action_cursor: usize = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        if (loop_top[bi] and !skip_dispatch[bi]) try padTo(allocator, ctx, ctx.caps.fetch_align);
        block_start[bi] = ctx.code.items.len;
        // A dispatch block that a jump table replaces. The scan proved it has no allocator
        // actions, so only the numbering advances.
        if (skip_dispatch[bi]) {
            pos_base += 2 + @as(u32, @intCast(func.blockInsts(block).len));
            continue;
        }
        // A neutralized, unreachable block: `neutralizeUnreachable` emptied its
        // params, instructions, and terminator, so downstream passes see only the
        // reachable CFG. It carries no code, and no reachable branch targets it
        // (this is valid SSA), so the code emits nothing for it. The shared
        // Wimmer allocator still numbers it (param row plus 0 instructions plus
        // terminator slot equals 2 positions), so the code advances `pos_base`
        // over that span and discards any split actions the allocator recorded
        // inside a block that is never entered. When every block is reachable,
        // this branch is never taken, so output stays the same for every normal
        // function. The detector, no instructions and a null terminator, is
        // unambiguous: a block ending in a structured `if` has instructions, and
        // a forwarding block has a non-null jump terminator. So only a
        // neutralized block matches both.
        if (func.blockInsts(block).len == 0 and func.terminator(block) == null) {
            const dead_end = pos_base + 1; // the last position this empty block owns: param row, terminator slot
            while (action_cursor < ctx.actions.items.len and ctx.actions.items[action_cursor].at <= dead_end) {
                action_cursor += 1;
            }
            pos_base += 2;
            continue;
        }
        var terminated = false;
        const insts = func.blockInsts(block);
        for (insts, 0..) |inst, inst_idx| {
            // This position stays correct across a `continue`: the code derives
            // it from the block base plus the instruction index, so an early
            // exit cannot desync it. This equals translateAllocationX86's
            // numbering for this instruction: param row at `pos_base`, then one
            // position per instruction.
            ctx.pos = pos_base + 1 + @as(u32, @intCast(inst_idx));
            // Record a source-line row when this instruction starts a new line.
            // The byte offset equals the current code length, since x86 code is
            // already a byte stream.
            if (lineOf(func, inst)) |line| {
                if (line != ctx.last_line) {
                    try ctx.lines.append(allocator, .{ .offset = @intCast(ctx.code.items.len), .line = line });
                    ctx.last_line = line;
                }
            }
            // An instruction with a result must be emitted at exactly that
            // result's def position. This pins the emission numbering to
            // translateAllocationX86's numbering, and the assert must never fire.
            if (func.instResult(inst)) |r| std.debug.assert(ctx.pos == ctx.def_pos[@backingInt(r)]);
            // Drain split-boundary stores landing at this position before the
            // code emits the instruction. A tail-split store writes the
            // victim's register to its slot before the taker (the instruction
            // defined at `p`) computes its result into that same register. The
            // victim's value still occupies the register here, since its last
            // prefix use is before `p`, and nothing reused the register before
            // `p`. So the store captures the correct bits.
            while (action_cursor < ctx.actions.items.len and ctx.actions.items[action_cursor].at <= ctx.pos) {
                const act = ctx.actions.items[action_cursor];
                std.debug.assert(act.at == ctx.pos); // stores land on instruction positions only
                try emitSplitActionX86(allocator, ctx, act);
                action_cursor += 1;
            }
            // Thread the current block's instructions and this instruction's
            // index onto `ctx`, so both the `.icmp` arm (in `lowerInst`) and
            // `emitIf` can consult `fusesIntoNextIf` without growing every call
            // site's parameter list.
            ctx.cur_insts = insts;
            ctx.cur_idx = inst_idx;
            if (func.opcode(inst) == .@"if") {
                // `next_block` is the block emitted immediately after this one.
                // x86_64 emits all blocks in order, so `bi+1` is always the next
                // one emitted, or null at the last block. Whichever successor
                // edge targets `next_block` can fall through, so `emitIf` elides
                // that branch.
                const next_block = nextInPart(ctx, skip_dispatch, bi);
                const cf = func.opcode(inst).@"if";
                if (dense_switches[bi]) |plan| {
                    try emitDenseSwitch(allocator, ctx, plan);
                } else if (decided[bi]) |take_then| {
                    try emitJump(allocator, ctx, if (take_then) cf.then else cf.@"else", block, next_block);
                } else {
                    try emitIf(allocator, ctx, func.opcode(inst).@"if", block, next_block);
                }
                terminated = true;
            } else {
                ctx.tail = tailCall(ctx, block, inst_idx);
                defer ctx.tail = false;
                try lowerInst(allocator, ctx, inst);
                if (ctx.tail) terminated = true;
            }
        }
        // The terminator shares the block-end position. An `.@"if"` terminator
        // is one of the instructions above, and it set `terminated`, so this
        // only positions a ret or jump. But the numbering still reserves a
        // terminator slot, whether or not the code emits one here.
        ctx.pos = pos_base + 1 + @as(u32, @intCast(insts.len));
        // Drain any split-boundary actions recorded at the terminator position
        // before the code emits the terminator. The Wimmer allocation can
        // re-home a value used only by `ret` (a non-edge-arg operand, hence
        // `is_intra`) at its next use, which is the terminator position
        // (`block_end`), and record a `.reload` there. The per-instruction drain
        // above only reaches `term_pos - 1`, so without this drain the reload
        // would never be emitted, and `ret` would read a register that was never
        // loaded. When no action lands on a terminator, the normal case, this
        // drains nothing and produces the same bytes.
        while (action_cursor < ctx.actions.items.len and ctx.actions.items[action_cursor].at <= ctx.pos) {
            const act = ctx.actions.items[action_cursor];
            std.debug.assert(act.at == ctx.pos); // only terminator-position actions remain here
            try emitSplitActionX86(allocator, ctx, act);
            action_cursor += 1;
        }
        if (!terminated) switch (func.terminator(block) orelse ir.function.Terminator{ .ret = ir.function.Ret.none() }) {
            .ret => |r| {
                switch (r.count) {
                    0 => {},
                    1 => {
                        const value = r.values[0];
                        if (isFloat(func, value)) {
                            const src = try ctx.useXmm(allocator, value, xmm_scratch);
                            if (src != xmm_ret) try ctx.put(allocator, encode.movupsRR(xmm_ret, src));
                        } else {
                            const src = try ctx.use(allocator, value, ret_reg);
                            if (src != ret_reg) try ctx.put(allocator, encode.movReg(ret_reg, src));
                        }
                    },
                    else => {
                        // A small struct returned by value across two register
                        // banks. Each value is one eightbyte, routed by its own
                        // type to the next return register of its bank: an
                        // integer eightbyte goes into rax or rdx, an SSE
                        // eightbyte goes into xmm0 or xmm1. The two banks count
                        // independently. x86_64 returns at most 2 eightbytes in
                        // registers. A bigger struct uses `.sret` instead.
                        if (r.count > 2) return error.Unsupported;
                        // Stage each eightbyte into a dedicated scratch register
                        // of its bank first (GPR r10 or r11, XMM xmm13 or xmm14,
                        // none of them a return register), so placing one
                        // eightbyte into a return register cannot clobber
                        // another eightbyte that still lives there. The sources
                        // can overlap the return set in any permutation.
                        const gp_stage = [_]Reg{ scratch1, scratch2 };
                        const fp_stage = [_]Xmm{ xmm_op0, xmm_op1 };
                        const gp_ret = [_]Reg{ .rax, .rdx };
                        const fp_ret = [_]Xmm{ .xmm0, .xmm1 };
                        var gp_staged: [2]Reg = undefined;
                        var fp_staged: [2]Xmm = undefined;
                        var gp_dst: [2]Reg = undefined;
                        var fp_dst: [2]Xmm = undefined;
                        var is_fp: [2]bool = undefined;
                        var gp_i: usize = 0;
                        var fp_i: usize = 0;
                        for (r.slice(), 0..) |value, i| {
                            if (isFloat(func, value)) {
                                const src = try ctx.useXmm(allocator, value, fp_stage[fp_i]);
                                if (src != fp_stage[fp_i]) try ctx.put(allocator, encode.movupsRR(fp_stage[fp_i], src));
                                fp_staged[fp_i] = fp_stage[fp_i];
                                fp_dst[fp_i] = fp_ret[fp_i];
                                is_fp[i] = true;
                                fp_i += 1;
                            } else {
                                const src = try ctx.use(allocator, value, gp_stage[gp_i]);
                                if (src != gp_stage[gp_i]) try ctx.put(allocator, encode.movReg(gp_stage[gp_i], src));
                                gp_staged[gp_i] = gp_stage[gp_i];
                                gp_dst[gp_i] = gp_ret[gp_i];
                                is_fp[i] = false;
                                gp_i += 1;
                            }
                        }
                        var gp_p: usize = 0;
                        var fp_p: usize = 0;
                        for (0..r.count) |i| {
                            if (is_fp[i]) {
                                try ctx.put(allocator, encode.movupsRR(fp_dst[fp_p], fp_staged[fp_p]));
                                fp_p += 1;
                            } else {
                                try ctx.put(allocator, encode.movReg(gp_dst[gp_p], gp_staged[gp_p]));
                                gp_p += 1;
                            }
                        }
                    },
                }
                try emitEpilogue(allocator, ctx);
                try ctx.put(allocator, encode.ret());
            },
            .jump => |j| {
                // `next_block` is the next block emitted (`bi+1`), or null at
                // the last block. A jump to it falls through, so `emitJump`
                // elides the `jmp`.
                const next_block = nextInPart(ctx, skip_dispatch, bi);
                try emitJump(allocator, ctx, j, block, next_block);
            },
        };
        // Advance to the next block's param row: param row (1), plus one slot
        // per instruction, plus one terminator slot, reserved unconditionally,
        // matching translateAllocationX86's per-block final increment.
        pos_base = pos_base + 2 + @as(u32, @intCast(insts.len));
    }
    // Every store must have drained. A tail-split store lands at the taker's def
    // position, which is always an instruction position the loop above visits,
    // so no store can outlive it.
    std.debug.assert(action_cursor == ctx.actions.items.len);

    var jump_at: std.AutoHashMapUnmanaged(usize, u32) = .empty;
    defer jump_at.deinit(allocator);
    for (ctx.fixups.items) |f| if (f.table == null) try jump_at.put(allocator, f.at, f.target);
    var fields: std.ArrayList(Field) = .empty;
    defer fields.deinit(allocator);
    for (ctx.fixups.items) |f| {
        const target = threadedTarget(ctx.code.items, block_start, &jump_at, @backingInt(forwardedBlock(ctx, @fromBackingInt(f.target))));
        try fields.append(allocator, .{ .at = f.at, .target = block_start[target], .table = f.table, .branch = f.table == null });
    }
    for (ctx.locals.items) |l| try fields.append(allocator, .{ .at = l.at, .target = l.target, .table = null, .branch = l.branch });
    // A jump table entry is relative to its table, which no relocation can express across the cut.
    var cut: ?usize = if (ctx.cold_block) |b| block_start[b] else null;
    if (cut) |at| for (fields.items) |f| {
        if (f.table != null and (f.at < at) != (f.target < at)) cut = null;
    };
    try relaxAndPatch(allocator, ctx, fields.items, cut);
    if (ctx.cold_at) |at| return splitCold(allocator, ctx, at);
    return .{ .code = try ctx.code.toOwnedSlice(allocator), .relocs = try ctx.relocs.toOwnedSlice(allocator), .lines = try ctx.lines.toOwnedSlice(allocator) };
}

/// A rel32 field aimed at a code offset. A table entry counts from `table`, every other field
/// from its own end. A `branch` field ends a jcc or jmp.
const Field = struct { at: usize, target: usize, table: ?usize, branch: bool };

/// A rel32 field at `at` whose `target` lies on the other side of the hot and cold cut.
const Crossing = struct { at: usize, target: usize };

/// A branch that may take its rel8 form, or alignment padding, in the order of the code.
const Region = struct { start: usize, len: usize, field: ?usize, alignment: u16, short: bool = false, new_len: usize = 0, before: i64 = 0, after: i64 = 0 };

fn regionLessThan(_: void, a: Region, b: Region) bool {
    return a.start < b.start;
}

fn fitsRel8(d: i64) bool {
    return d >= -128 and d <= 127;
}

/// The offset `x` moves to once the regions take their new lengths.
fn relaxedOffset(regions: []const Region, x: usize) usize {
    var lo: usize = 0;
    var hi: usize = regions.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (regions[mid].start <= x) lo = mid + 1 else hi = mid;
    }
    if (lo == 0) return x;
    const r = regions[lo - 1];
    const delta = if (x < r.start + r.len) r.before else r.after;
    return @intCast(@as(i64, @intCast(x)) + delta);
}

fn layoutRegions(regions: []Region) void {
    var delta: i64 = 0;
    for (regions) |*r| {
        r.before = delta;
        const start: usize = @intCast(@as(i64, @intCast(r.start)) + delta);
        r.new_len = if (r.field != null) (if (r.short) 2 else r.len) else (r.alignment - start % r.alignment) % r.alignment;
        delta += @as(i64, @intCast(r.new_len)) - @as(i64, @intCast(r.len));
        r.after = delta;
    }
}

/// Give every branch that reaches its target within a signed byte the two-byte form, redo the
/// alignment padding behind it, and patch every field. A branch that no longer fits once the
/// padding grows goes back to rel32, and the loop stops when nothing changes.
fn relaxAndPatch(allocator: std.mem.Allocator, ctx: *Ctx, fields: []Field, cut: ?usize) Error!void {
    const code = ctx.code.items;
    var regions: std.ArrayList(Region) = .empty;
    defer regions.deinit(allocator);
    for (fields, 0..) |f, i| {
        if (!f.branch) continue;
        // A branch across the cut becomes a relocation, which needs the rel32 form.
        if (cut) |at| if ((f.at < at) != (f.target < at)) continue;
        const start = if (code[f.at - 1] == 0xE9)
            f.at - 1
        else if (f.at >= 2 and code[f.at - 2] == 0x0F and code[f.at - 1] & 0xF0 == 0x80)
            f.at - 2
        else
            continue;
        try regions.append(allocator, .{ .start = start, .len = f.at + 4 - start, .field = i, .alignment = 0 });
    }
    for (ctx.pads.items) |p| try regions.append(allocator, .{ .start = p.at, .len = p.len, .field = null, .alignment = p.alignment });
    std.mem.sort(Region, regions.items, {}, regionLessThan);

    var settled = false;
    for (0..32) |_| {
        layoutRegions(regions.items);
        var changed = false;
        for (regions.items) |*r| {
            const f = fields[r.field orelse continue];
            const new_start: i64 = @as(i64, @intCast(r.start)) + r.before;
            const target: i64 = @intCast(relaxedOffset(regions.items, f.target));
            if (r.short) {
                if (!fitsRel8(target - new_start - 2)) {
                    r.short = false;
                    changed = true;
                }
            } else {
                // A forward target moves closer by the bytes this branch gives up.
                const d = if (f.target > r.start) target - new_start - @as(i64, @intCast(r.len)) else target - new_start - 2;
                if (fitsRel8(d)) {
                    r.short = true;
                    changed = true;
                }
            }
        }
        if (!changed) {
            settled = true;
            break;
        }
    }
    if (!settled) {
        for (regions.items) |*r| r.short = false;
        layoutRegions(regions.items);
    }

    const total: usize = @intCast(@as(i64, @intCast(code.len)) + (if (regions.items.len == 0) 0 else regions.items[regions.items.len - 1].after));
    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);
    const short_at = try allocator.alloc(?usize, fields.len);
    defer allocator.free(short_at);
    @memset(short_at, null);
    var src: usize = 0;
    var dst: usize = 0;
    for (regions.items) |r| {
        @memcpy(out[dst..][0 .. r.start - src], code[src..r.start]);
        dst += r.start - src;
        src = r.start;
        if (r.field) |i| {
            if (r.short) {
                out[dst] = if (code[r.start] == 0xE9) 0xEB else 0x70 | (code[r.start + 1] & 0x0F);
                short_at[i] = dst + 1;
            } else {
                @memcpy(out[dst..][0..r.len], code[r.start..][0..r.len]);
            }
        } else {
            writeNops(out[dst..][0..r.new_len]);
        }
        dst += r.new_len;
        src += r.len;
    }
    @memcpy(out[dst..][0 .. code.len - src], code[src..]);
    std.debug.assert(dst + code.len - src == total);

    for (fields, 0..) |f, i| {
        const target = relaxedOffset(regions.items, f.target);
        if (short_at[i]) |at| {
            const d: i64 = @as(i64, @intCast(target)) - @as(i64, @intCast(at + 1));
            out[at] = @bitCast(@as(i8, @intCast(d)));
            continue;
        }
        const at = relaxedOffset(regions.items, f.at);
        const origin = if (f.table) |t| relaxedOffset(regions.items, t) else at + 4;
        const rel: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(origin)));
        std.mem.writeInt(u32, out[at..][0..4], @bitCast(rel), .little);
    }
    if (cut) |at| {
        ctx.cold_at = relaxedOffset(regions.items, at);
        for (fields) |f| if ((f.at < at) != (f.target < at)) {
            try ctx.crossings.append(allocator, .{ .at = relaxedOffset(regions.items, f.at), .target = relaxedOffset(regions.items, f.target) });
        };
    }
    for (ctx.relocs.items) |*r| r.offset = relaxedOffset(regions.items, r.offset);
    for (ctx.lines.items) |*l| l.offset = @intCast(relaxedOffset(regions.items, l.offset));
    ctx.code.deinit(allocator);
    ctx.code = .fromOwnedSlice(out);
}

/// Emit one split-boundary drain action. A GPR `store` writes `reg` to its slot.
/// A `reload` brings a slot back into `reg`. A `move` copies `move_from` into
/// `reg`, as a register re-home. The XMM variants (`is_xmm`) mirror these through
/// movups (128-bit, lossless for the scalar floats the Wimmer path allows, or a
/// 32-byte slot's low 16 bytes) or vmovups for a 256-bit ymm. `slot_to_slot`
/// (Wimmer bridge gap #7, mirrors aarch64 isel) re-homes a spilled value from
/// `move_from_slot` to `slot` without ever giving it a value register. It
/// reloads the source slot into the class scratch register (gpr
/// `move_scratch`/r11, xmm `xmm_scratch`/xmm15, both already reserved out of
/// every pool, so this touch can never conflict with a live value), then stores
/// the scratch register straight back out to the destination slot, at the same
/// width the store/reload arms use (movups/vmovups, or the plain gpr mov). The
/// plain gpr split actions are `store` and `reload`, so those two arms produce
/// the same bytes as the pre-extraction inline drain. `move`, `slot_to_slot`,
/// and the xmm arms are reachable only through the shared Wimmer translation.
/// An identity `move` emits nothing.
fn emitSplitActionX86(allocator: std.mem.Allocator, ctx: *Ctx, act: SplitAction) Error!void {
    if (act.is_xmm) {
        const wide = isWide(ctx.func, act.value);
        const disp = ctx.xmmDisp(act.slot);
        switch (act.kind) {
            .store => try ctx.put(allocator, if (wide) encode.vmovupsStore(disp, act.xreg) else encode.movupsStore(disp, act.xreg)),
            .reload => try ctx.put(allocator, if (wide) encode.vmovupsLoad(act.xreg, disp) else encode.movupsLoad(act.xreg, disp)),
            .move => if (act.xreg != act.xmove_from) try ctx.put(allocator, if (wide) encode.vmovupsRR(act.xreg, act.xmove_from) else encode.movupsRR(act.xreg, act.xmove_from)),
            .slot_to_slot => {
                const disp_src = ctx.xmmDisp(act.move_from_slot);
                try ctx.put(allocator, if (wide) encode.vmovupsLoad(xmm_scratch, disp_src) else encode.movupsLoad(xmm_scratch, disp_src));
                try ctx.put(allocator, if (wide) encode.vmovupsStore(disp, xmm_scratch) else encode.movupsStore(disp, xmm_scratch));
            },
        }
        return;
    }
    switch (act.kind) {
        .store => try ctx.put(allocator, encode.movToStack(slotDisp(act.slot), act.reg)),
        .reload => try ctx.put(allocator, encode.movFromStack(act.reg, slotDisp(act.slot))),
        .move => if (act.reg != act.move_from) try ctx.put(allocator, encode.movReg(act.reg, act.move_from)),
        .slot_to_slot => {
            try ctx.put(allocator, encode.movFromStack(move_scratch, slotDisp(act.move_from_slot)));
            try ctx.put(allocator, encode.movToStack(slotDisp(act.slot), move_scratch));
        },
    }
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

/// Round the f16 value held in the low f32 lane of `reg` to nearest-even half,
/// and re-widen it, in place. This is the per-op IEEE rounding of the f16
/// emulation. An f16 arithmetic result, an int/f32/f64-to-f16 convert, or an f16
/// constant is first computed in f32. This function then narrows it to a half
/// (vcvtps2ph, round-to-nearest-even) and widens it back (vcvtph2ps), so the
/// register again holds an exact half value. Skipping this step would keep f32
/// precision, which is wrong for f16 semantics, since each op must round to
/// nearest-even half. Both F16C ops are 128-bit and operate in place, so the
/// function needs no scratch register.
fn roundToHalf(allocator: std.mem.Allocator, ctx: *Ctx, reg: Xmm) Error!void {
    try ctx.put(allocator, encode.vcvtps2ph(reg, reg, 0)); // imm8 = 0 -> round-to-nearest-even
    try ctx.put(allocator, encode.vcvtph2ps(reg, reg));
}

/// Patch a 4-byte PC-relative field at `field` (a `jcc`/`jmp` rel32) to reach
/// `target`. Both are byte offsets into the current code buffer. The
/// displacement is measured from the end of the field, the standard x86
/// relative-branch rule. The code uses this for local branches inside a single
/// instruction's expansion (the variadic prologue AL gate and `va_arg`), which
/// never cross a block boundary and so need no `ctx.fixups` entry.
fn patchRel32(allocator: std.mem.Allocator, ctx: *Ctx, field: usize, target: usize) Error!void {
    try patchLocal(allocator, ctx, field, target, true);
}

/// Patch the rel32 at `field` to reach `target` and record it, so relaxation can move both.
fn patchLocal(allocator: std.mem.Allocator, ctx: *Ctx, field: usize, target: usize, branch: bool) Error!void {
    const rel: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(field + 4)));
    std.mem.writeInt(u32, ctx.code.items[field..][0..4], @bitCast(rel), .little);
    try ctx.locals.append(allocator, .{ .at = field, .target = target, .branch = branch });
}

/// Emit the System V variadic register-save-area fill from the prologue, only
/// when `func.is_variadic`. The save area is 176 bytes at `ctx.rsa_off`: a
/// 48-byte GP block (rdi, rsi, rdx, rcx, r8, r9 at +0, +8, ..., +40), then a
/// 128-byte XMM block (xmm0 through xmm7 at +48, +64, ..., +176, 16-byte
/// stride). The GP spills run unconditionally. The XMM spills are gated on AL,
/// which the caller sets to the count of vector registers it used to pass
/// arguments, so an int-only or fixed-arity caller (AL=0) skips the movaps
/// block: `test al,al; je .skip; movaps ...; .skip:`.
fn emitVariadicSave(allocator: std.mem.Allocator, ctx: *Ctx) Error!void {
    for (arg_regs, 0..) |r, i| {
        try ctx.put(allocator, encode.movToStack(ctx.rsa_off + @as(i32, @intCast(i)) * 8, r));
    }
    try ctx.put(allocator, encode.testAlAl());
    try ctx.put(allocator, encode.jcc(.e, 0)); // je .skip (ZF set when the caller used no xmm regs)
    const je_field = ctx.code.items.len - 4;
    for (xmm_arg_regs, 0..) |x, i| {
        try ctx.put(allocator, encode.movapsStore(ctx.rsa_off + 48 + @as(i32, @intCast(i)) * 16, x));
    }
    try patchRel32(allocator, ctx, je_field, ctx.code.items.len); // .skip lands right after the movaps block
}

/// The System V count of this variadic function's fixed parameters that landed
/// in argument registers. Integer and pointer params consume GP registers,
/// capped at 6. Float and double params consume XMM registers, capped at 8.
/// `va_start` seeds `gp_offset` and `fp_offset` from these counts, so the first
/// `va_arg` reads the first unnamed argument. The classification (`isXmm`) is
/// exactly the prologue's param-homing split.
const NamedRegCounts = struct { gp: u32, fp: u32 };
fn namedRegCounts(func: *const Function) NamedRegCounts {
    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    const n_fixed = @min(func.num_fixed_params, @as(u32, @intCast(eparams.len)));
    var gp: u32 = 0;
    var fp: u32 = 0;
    for (eparams[0..n_fixed]) |p| {
        if (isXmm(func, p)) fp += 1 else gp += 1;
    }
    return .{ .gp = @min(gp, 6), .fp = @min(fp, 8) };
}

/// Expand `va_start(list)` for System V. This writes the four `va_list` fields
/// at `[list]`, where `list` is the object's address: u32 gp_offset @0, u32
/// fp_offset @4, ptr overflow_arg_area @8, ptr reg_save_area @16. `gp_offset`
/// and `fp_offset` start past the named register args. `reg_save_area` points
/// at the prologue's save area. `overflow_arg_area` points at the first
/// incoming stack argument ([rsp+frame+8], above the return address). Only r10
/// is used as a value scratch, since the list base stays in its own register or
/// r11 through `use`, and is read-only. So the code clobbers no allocated
/// value.
fn emitVaStart(allocator: std.mem.Allocator, ctx: *Ctx, list: Value) Error!void {
    const counts = namedRegCounts(ctx.func);
    const lp = try ctx.use(allocator, list, scratch2); // list base (own reg or r11), read-only
    try ctx.put(allocator, encode.movImm(scratch1, @intCast(counts.gp * 8), false)); // gp_offset
    try ctx.put(allocator, encode.movToMem32(lp, 0, scratch1));
    try ctx.put(allocator, encode.movImm(scratch1, @intCast(48 + counts.fp * 16), false)); // fp_offset
    try ctx.put(allocator, encode.movToMem32(lp, 4, scratch1));
    // overflow_arg_area equals the address of the first incoming stack arg: rsp
    // + frame + 8 + 8*num_pushed. The `+8` steps over the return address. The
    // `8*num_pushed` steps over the callee-saved registers the prologue pushed
    // above the frame, since each one shifts the incoming stack args one slot
    // higher.
    try ctx.put(allocator, encode.leaFromStack(scratch1, ctx.frame + 8 + 8 * @as(i32, @intCast(ctx.saved_count))));
    try ctx.put(allocator, encode.movToMem(lp, 8, scratch1));
    try ctx.put(allocator, encode.leaFromStack(scratch1, ctx.rsa_off)); // reg_save_area
    try ctx.put(allocator, encode.movToMem(lp, 16, scratch1));
}

/// Expand `va_arg(list, result-type)` for System V. This fetches the next
/// variadic argument and advances the `va_list` at `[list]`. There are two
/// shapes, by result class:
///   Int or pointer: if gp_offset < 48, p = reg_save_area + gp_offset, and
///     gp_offset += 8. Otherwise p = overflow_arg_area, and overflow_arg_area
///     += 8. result = *p.
///   Double or float: the same, with fp_offset < 176, a save-area stride of
///     16, and an overflow stride of 8.
/// The list base stays in its own register, or r11 via `use`. r10 holds the
/// running offset, then the argument pointer. The offset-field bumps happen
/// directly in memory (`aluMemImm8`), so only two GPRs are ever live (the base
/// and r10), plus the result register. The compare, and the je/jmp, are local
/// branches backpatched within this instruction, mirroring the prologue AL
/// gate, and they never cross a block.
fn emitVaArg(allocator: std.mem.Allocator, ctx: *Ctx, list: Value, result: Value) Error!void {
    const func = ctx.func;
    const lp = try ctx.use(allocator, list, scratch2); // base (own reg or r11), read-only
    const is_fp = isXmm(func, result);
    const off_field: i32 = if (is_fp) 4 else 0; // fp_offset @4, gp_offset @0
    const off_limit: i32 = if (is_fp) 176 else 48;
    const save_stride: i8 = if (is_fp) 16 else 8;
    try ctx.put(allocator, encode.movFromMem32(scratch1, lp, off_field)); // r10 = offset (zero-extended)
    try ctx.put(allocator, encode.aluImm(7, scratch1, off_limit, false)); // cmp off, limit
    try ctx.put(allocator, encode.jcc(.ae, 0)); // jae .overflow (off is unsigned, 0..limit)
    const jae_field = ctx.code.items.len - 4;
    // Register path: p = reg_save_area + off. Bump the offset field in memory.
    try ctx.put(allocator, encode.addRegMem(scratch1, lp, 16)); // r10 += reg_save_area -> p
    try ctx.put(allocator, encode.aluMemImm8(0, lp, off_field, save_stride, false)); // offset += stride
    try ctx.put(allocator, encode.jmp(0)); // jmp .load
    const jmp_field = ctx.code.items.len - 4;
    // Overflow path: p = overflow_arg_area. overflow_arg_area += 8.
    const overflow_target = ctx.code.items.len;
    try ctx.put(allocator, encode.movFromMem(scratch1, lp, 8)); // r10 = overflow_arg_area -> p
    try ctx.put(allocator, encode.aluMemImm8(0, lp, 8, 8, true)); // overflow_arg_area += 8 (64-bit)
    // .load: result = *p (p in r10).
    const load_target = ctx.code.items.len;
    if (is_fp) {
        const rd = try ctx.dstXmm(result, xmm_scratch);
        try ctx.put(allocator, if (isQuad(func, result)) encode.movupsLoadMem(rd, scratch1, 0) else if (isDouble(func, result)) encode.movsdLoadMem(rd, scratch1, 0) else encode.movssLoadMem(rd, scratch1, 0));
        try ctx.storeXmm(allocator, result, rd);
    } else {
        const rd = ctx.dst(result, scratch1);
        const signed = isSigned(func, result);
        try ctx.put(allocator, switch (intBits(func, result)) {
            0...8 => if (signed) encode.movsxByteFromMem(rd, scratch1, 0) else encode.movzxByteFromMem(rd, scratch1, 0),
            9...16 => if (signed) encode.movsxWordFromMem(rd, scratch1, 0) else encode.movzxWordFromMem(rd, scratch1, 0),
            17...32 => if (signed) encode.movsxdFromMem(rd, scratch1, 0) else encode.movFromMem32(rd, scratch1, 0),
            else => encode.movFromMem(rd, scratch1, 0),
        });
        try ctx.store(allocator, result, rd);
    }
    try patchRel32(allocator, ctx, jae_field, overflow_target);
    try patchRel32(allocator, ctx, jmp_field, load_target);
}

/// The call this store serves is a direct call. `result_opt` (on that call) is
/// the call's scalar result, or null for a void call and for a struct-by-value
/// return. This function stores a struct-by-value `.registers` return's
/// register set into the dest slot at rsp-relative displacement `doff`. Each
/// `pieces[0..count]` entry is one return eightbyte. An integer piece stores
/// the next GPR (rax, rdx) with a full-register `mov`. A float piece stores the
/// next XMM (xmm0, xmm1) at its own width (`movsd` for 8 bytes, `movss` for 4).
/// The two banks count independently, matching the ret-placement order. A
/// pure-integer return keeps the pre-existing behavior byte-for-byte (`mov
/// [rsp + i*8], {rax|rdx}`).
fn emitStructRetStoreX86(allocator: std.mem.Allocator, ctx: *Ctx, pieces: [4]ir.function.RetPiece, count: u8, doff: i32) Error!void {
    const gp_ret = [_]Reg{ .rax, .rdx };
    const fp_ret = [_]Xmm{ .xmm0, .xmm1 };
    var gp_i: usize = 0;
    var fp_i: usize = 0;
    for (0..count) |i| {
        const p = pieces[i];
        const off = doff + @as(i32, p.offset);
        if (p.fp) {
            try ctx.put(allocator, if (p.bytes == 8) encode.movsdStore(off, fp_ret[fp_i]) else encode.movssStore(off, fp_ret[fp_i]));
            fp_i += 1;
        } else {
            try ctx.put(allocator, encode.movToStack(off, gp_ret[gp_i]));
            gp_i += 1;
        }
    }
}

/// Handles a struct-returning call (`c.ret_dest` set). A scalar result comes
/// back in rax or xmm0. A struct returned in registers leaves each eightbyte in
/// the next return register of its bank (integer rax/rdx, SSE xmm0/xmm1), and
/// this function stores that eightbyte set into the frontend destination slot
/// `c.ret_dest`, a frame-relative alloca. Everything before the result
/// handling is the argument placement and the call itself, unchanged, so a
/// plain scalar or void call emits exactly the same bytes as before
/// struct-by-value returns were added.
fn lowerDirectCall(allocator: std.mem.Allocator, ctx: *Ctx, c: ir.function.Call, result_opt: ?Value) Error!void {
    const func = ctx.func;
    // Move arguments into the System V argument registers: register sources
    // move through a parallel move, and spilled sources reload straight into
    // the arg register. Then `call` the symbol via a relocation. The result is
    // in RAX. Caller-saved registers are clobbered. Values must not be live
    // across the call, other than the result. General args go in rdi, rsi, and
    // so on, and fp args go in xmm0, xmm1, and so on. Each class has its own
    // incoming-register index.
    const args = func.valueList(c.args);
    var moves: std.ArrayList(Move) = .empty;
    defer moves.deinit(allocator);
    var xmm_moves: std.ArrayList(XmmMove) = .empty;
    defer xmm_moves.deinit(allocator);
    var gi: usize = 0;
    var xi: usize = 0;
    // Count the gp stack args: each non-xmm arg past the 6 gp registers. An fp
    // arg past the 8 xmm registers stays fail-closed, since integer structs
    // never produce one. Only a call with stack args opens a local rsp window,
    // so a call that fits inside the 6 gp or 8 xmm registers emits exactly the
    // same bytes as before stack args were handled.
    var n_stack: usize = 0;
    {
        var g: usize = 0;
        var x: usize = 0;
        for (args) |arg| {
            if (isXmm(func, arg)) {
                if (x >= xmm_arg_regs.len) return error.Unsupported; // fp stack args not handled
                x += 1;
            } else {
                if (g >= arg_regs.len) n_stack += 1;
                g += 1;
            }
        }
    }
    // Round the stack-arg block up to a multiple of 16, so rsp stays 16-aligned
    // at the `call`, per System V. This frame keeps rsp 16-aligned, so
    // subtracting a 16-multiple preserves that. `stack_bytes` is 0 when there
    // are no stack args, so every rsp-relative reload below adds 0 and stays
    // byte-identical for a call that fits inside the argument registers.
    const stack_bytes: i32 = @intCast((n_stack * 8 + 15) & ~@as(usize, 15));
    // Open the local rsp window before any argument placement. This lets the
    // stack-arg stores run while every reg arg still holds its value, so no
    // reg-arg parallel move can clobber a stack arg that the allocator happened
    // to place in an argument register.
    if (n_stack > 0) try ctx.put(allocator, encode.aluImm(5, .rsp, stack_bytes, true)); // sub rsp, stack_bytes
    // Place the gp stack args at [rsp + k*8], with k in declaration order,
    // first, while the reg args are untouched. A reg source stores straight to
    // the slot. A spilled source reloads through scratch1 (r10, reserved from
    // allocation, so it holds no live value), then stores. A spill slot moved
    // up by `stack_bytes` when rsp dropped, so its reload adds that bias.
    if (n_stack > 0) {
        var gk: usize = 0;
        var k: usize = 0;
        for (args) |arg| {
            if (isXmm(func, arg)) continue;
            defer gk += 1;
            if (gk < arg_regs.len) continue;
            switch (ctx.loc(arg)) {
                .reg => |src| try ctx.put(allocator, encode.movToStack(@as(i32, @intCast(k)) * 8, src)),
                .spill => |slot| {
                    try ctx.put(allocator, encode.movFromStack(scratch1, slotDisp(slot) + stack_bytes));
                    try ctx.put(allocator, encode.movToStack(@as(i32, @intCast(k)) * 8, scratch1));
                },
                else => unreachable,
            }
            k += 1;
        }
    }
    for (args) |arg| {
        if (isXmm(func, arg)) {
            const dst = xmm_arg_regs[xi];
            xi += 1;
            switch (ctx.loc(arg)) {
                .xmm => |src| if (src != dst) try xmm_moves.append(allocator, .{ .src = src, .dst = dst, .wide = isWide(func, arg) }),
                .xmm_spill => {}, // reloaded after the parallel move
                else => unreachable,
            }
        } else {
            if (gi >= arg_regs.len) {
                gi += 1; // a gp stack arg, already placed above
                continue;
            }
            const dst = arg_regs[gi];
            gi += 1;
            switch (ctx.loc(arg)) {
                .reg => |src| if (src != dst) try moves.append(allocator, .{ .src = src, .dst = dst }),
                .spill => {},
                else => unreachable,
            }
        }
    }
    try parallelMove(allocator, ctx, &moves);
    try parallelMoveXmm(allocator, ctx, &xmm_moves);
    gi = 0;
    xi = 0;
    for (args) |arg| {
        if (isXmm(func, arg)) {
            const dst = xmm_arg_regs[xi];
            xi += 1;
            if (ctx.loc(arg) == .xmm_spill) {
                const disp = ctx.xmmDisp(ctx.loc(arg).xmm_spill) + stack_bytes;
                try ctx.put(allocator, if (isWide(func, arg)) encode.vmovupsLoad(dst, disp) else encode.movupsLoad(dst, disp));
            }
        } else {
            if (gi >= arg_regs.len) {
                gi += 1; // a gp stack arg, already placed above
                continue;
            }
            const dst = arg_regs[gi];
            gi += 1;
            if (ctx.loc(arg) == .spill) try ctx.put(allocator, encode.movFromStack(dst, slotDisp(ctx.loc(arg).spill) + stack_bytes));
        }
    }
    // System V variadic rule: AL holds the number of xmm registers used to
    // pass arguments (`xi` after the placement loop). A fixed-arity call emits
    // nothing here, so it stays byte-identical. AL is the low byte of RAX,
    // which is caller-saved and holds no argument, so this write clobbers
    // nothing live, and it sits right before the call. The rsp window does not
    // touch RAX, so setting AL here, before the call, is unaffected by it.
    if (c.is_variadic) try ctx.put(allocator, encode.movAlImm(@intCast(xi)));
    if (ctx.tail) {
        try emitEpilogue(allocator, ctx);
        try ctx.put(allocator, encode.jmp(0));
        try ctx.relocs.append(allocator, .{ .offset = ctx.code.items.len - 4, .symbol = func.symbolName(c.symbol) });
        return;
    }
    try ctx.put(allocator, encode.callRel(0));
    try ctx.relocs.append(allocator, .{ .offset = ctx.code.items.len - 4, .symbol = func.symbolName(c.symbol) });
    // Close the local rsp window. System V is caller-cleaned. The result is
    // still in rax.
    if (n_stack > 0) try ctx.put(allocator, encode.aluImm(0, .rsp, stack_bytes, true)); // add rsp, stack_bytes
    if (result_opt) |result| {
        if (isXmm(func, result)) {
            const rd = try ctx.dstXmm(result, xmm_scratch); // fp result comes back in xmm0
            if (rd != xmm_ret) try ctx.put(allocator, if (isWide(func, result)) encode.vmovupsRR(rd, xmm_ret) else encode.movupsRR(rd, xmm_ret));
            try ctx.storeXmm(allocator, result, rd);
        } else {
            const rd = ctx.dst(result, scratch1);
            if (rd != .rax) try ctx.put(allocator, encode.movReg(rd, .rax));
            try ctx.store(allocator, result, rd);
        }
    }
    if (c.ret_dest) |dest| {
        // A small struct returned in registers. The callee left each eightbyte
        // in the next return register of its bank (integer rax/rdx, SSE
        // xmm0/xmm1). Store them into the frontend destination slot, a
        // frame-relative alloca, addressed rsp-relative like the `.alloca`
        // arm. The rsp window, if any, is already closed above, so rsp is back
        // at the frame base, and the return registers still hold the values,
        // so the code needs no scratch register.
        const doff = ctx.alloca_base + @as(i32, @intCast(ctx.alloca_off.get(dest).?));
        try emitStructRetStoreX86(allocator, ctx, c.ret_pieces, c.ret_regs, doff);
    }
}

/// The error for a result-less instruction (a statement) that reaches `lowerInst`'s result
/// unwrap. That unwrap used to be a bare `.?`, which PANICS on a statement instead of failing
/// closed: the lowering switch sits below the unwrap, so its `else => return error.Unsupported`
/// never sees one. The switch here is exhaustive, so a new opcode must make a decision.
fn unhandledStatement(op_code: ir.function.Opcode) Error {
    return switch (op_code) {
        .decode_low_float, .encode_low_float => error.Unsupported,
        .dequantize_nvfp4, .quantize_nvfp4 => error.Unsupported,
        // A tile multiply writes memory at `c`. This backend has no tile-multiply lowering
        // (`expand.zig` rewrites a matmul into scalar loops for a target without one), so it
        // fails closed rather than dropping the write.
        .matmul,
        // These are lowered before the unwrap, so they do not reach here. Refusing them keeps
        // the answer correct if an early handler is ever removed.
        .store,
        .prefetch,
        // An atomic read-modify-write. This backend compiles one thread of a scalar loop
        // nest and emits no LOCK-prefixed form, so there is no lowering. The RESULT-LESS
        // form arrives here; the reading form is refused by the lowering switch below.
        .atomic_rmw,
        .barrier,
        .va_start,
        .va_end,
        .call,
        .call_indirect,
        // The block emitter calls `emitIf` for an `@"if"` and never calls `lowerInst` with one.
        .@"if",
        // These always define a result, so they do not reach this function.
        .iconst,
        .fconst,
        .fconst128,
        .arith,
        .arith_imm,
        .icmp,
        .select,
        .struct_new,
        .extract,
        .convert,
        .unary,
        .alloca,
        .global_addr,
        .load,
        .va_arg,
        .dot,
        .reduce,
        .splat,
        => error.Unsupported,
    };
}

fn lowerInst(allocator: std.mem.Allocator, ctx: *Ctx, inst: ir.function.Inst) Error!void {
    const func = ctx.func;
    // A folded address-add is dead. Every use of its result was rerouted to the
    // base by the fold, so it claims no register, excluded from the intervals,
    // and emits nothing. The code skips it before the result unwrap below,
    // since an arith_imm has a result, mirroring the `.prefetch` no-op drop.
    // With the empty analysis (the Wimmer path, the test hooks), `isDeadAdd` is
    // always false, so this stays byte-identical.
    if (ctx.fold.isDeadAdd(inst)) return;
    if (func.opcode(inst) == .store) {
        // `store` produces no result, so the code handles it before the result
        // unwrap below.
        const st = func.opcode(inst).store;
        // A masked store is per-lane predication (see `Store.mask`), which this backend has no
        // form for. Writing every lane is a wrong answer, so refuse.
        if (st.mask != null) return error.Unsupported;
        if (rmwStore(ctx.fold, func, ctx.cur_insts, ctx.cur_idx)) |rmw| return emitRmw(allocator, ctx, inst, st, rmw);
        if (sibAddress(func, inst)) |sib| {
            try emitIndexedStore(allocator, ctx, inst, sib, st.value);
            return;
        }
        // A folded store addresses `[base + disp32]`. `baseOf` yields the fold
        // base, the add's lhs, and `offOf` yields the displacement. Both are
        // the raw ptr and 0 when unfolded, so the non-folding case stays
        // byte-identical.
        const base = try ctx.use(allocator, ctx.fold.baseOf(func, inst), scratch2);
        const disp: i32 = @intCast(ctx.fold.offOf(inst));
        if (isXmm(func, st.value)) {
            const val = try ctx.useXmm(allocator, st.value, xmm_op0);
            if (isHalf(func, st.value)) {
                // Store a 16-bit IEEE half. Narrow the held f32 (lane 0) to a
                // half with vcvtps2ph (round-to-nearest-even), move it to a
                // gpr, and write exactly 2 bytes. The held value is already an
                // exact half, so the narrow is lossless. The code narrows into
                // xmm_scratch, so it does not clobber `val`, which useXmm never
                // reloads into the scratch.
                try ctx.put(allocator, encode.vcvtps2ph(xmm_scratch, val, 0));
                try ctx.put(allocator, encode.movdFromXmm(scratch1, xmm_scratch));
                try ctx.put(allocator, encode.movToMem16(base, disp, scratch1));
            } else {
                try ctx.put(allocator, xmmStoreMem(func, st.value, base, disp, val));
            }
        } else {
            const val = try ctx.use(allocator, st.value, scratch1);
            // Store the value's own width, so the code writes exactly the
            // object's bytes, never more: an 8-bit store writes 1 byte, a
            // 16-bit store writes 2, a 32-bit store writes 4, and a 64-bit or
            // pointer store writes 8. A wider store would clobber the next
            // element of a tightly packed array, for example an i8 store.
            try ctx.put(allocator, switch (intBits(func, st.value)) {
                0...8 => encode.movToMem8(base, disp, val),
                9...16 => encode.movToMem16(base, disp, val),
                17...32 => encode.movToMem32(base, disp, val),
                else => encode.movToMem(base, disp, val),
            });
        }
        return;
    }
    if (func.opcode(inst) == .prefetch) {
        // A software prefetch hint. It has no result, and x86-64 codegen has no
        // need for one here, so the code simply drops it, a valid no-op
        // lowering of a hint.
        return;
    }
    if (func.opcode(inst) == .barrier) {
        // A barrier synchronizes threads. This backend compiles one thread of a scalar
        // loop nest, so there is nothing to synchronize and no honest lowering. It is
        // refused HERE, beside the other result-less opcodes, and not in the `else` prong
        // of the switch below: the result unwrap between here and that switch sends every
        // statement to `unhandledStatement`, so the switch never sees this one.
        return error.Unsupported;
    }
    if (func.opcode(inst) == .va_start) {
        // Initialize the `va_list` object. It has no result, so, like `store`
        // and `prefetch` above, the code handles it before the result unwrap
        // below.
        return emitVaStart(allocator, ctx, func.opcode(inst).va_start.list);
    }
    if (func.opcode(inst) == .va_end) {
        // `va_end` is a no-op on System V, since the `va_list` holds no owned
        // resource.
        return;
    }
    if (func.opcode(inst) == .call_indirect) {
        // Indirect call through a function pointer, for example the software
        // sampler helper, which returns nothing and writes its result through
        // a pointer arg, so this has no result. Stage the target into r10,
        // which survives the arg moves and the call and is never an arg
        // register. Then move the arguments into the System V arg registers,
        // and put each integer argument past the sixth into the caller's own
        // stack-argument block, then `call r10`.
        const c = func.opcode(inst).call_indirect;
        // A variadic call through a function pointer is not supported yet. The
        // code fails closed instead of emitting a call with no AL
        // vector-count, which would miscompile silently.
        if (c.is_variadic) return error.Unsupported;
        const args = func.valueList(c.args);
        var moves: std.ArrayList(Move) = .empty;
        defer moves.deinit(allocator);
        var xmm_moves: std.ArrayList(XmmMove) = .empty;
        defer xmm_moves.deinit(allocator);
        var gi: usize = 0;
        var xi: usize = 0;
        // Count the gp stack args, the same way `lowerDirectCall` does: each
        // non-xmm arg past the 6 gp registers. An fp arg past the 8 xmm
        // registers stays fail-closed, because no call path on this backend
        // places an fp stack arg yet, and a wrong float ABI is worse than a
        // clear refusal. Only a call with stack args opens a local rsp window,
        // so a call that fits inside the 6 gp or 8 xmm registers emits exactly
        // the same bytes as before stack args were handled.
        var n_stack: usize = 0;
        {
            var g: usize = 0;
            var x: usize = 0;
            for (args) |arg| {
                if (isXmm(func, arg)) {
                    if (x >= xmm_arg_regs.len) return error.Unsupported; // fp stack args not handled
                    x += 1;
                } else {
                    if (g >= arg_regs.len) n_stack += 1;
                    g += 1;
                }
            }
        }
        // Round the stack-arg block up to a multiple of 16, so rsp stays
        // 16-aligned at the `call`, per System V. This frame keeps rsp
        // 16-aligned, so subtracting a 16-multiple preserves that. An odd
        // number of stack args therefore gets 8 bytes of padding above them.
        // `stack_bytes` is 0 when there are no stack args, so every
        // rsp-relative reload below adds 0 and stays byte-identical for a call
        // that fits inside the argument registers.
        const stack_bytes: i32 = @intCast((n_stack * 8 + 15) & ~@as(usize, 15));
        // Stage the target BEFORE the rsp window opens: `use` reloads a
        // spilled target from an rsp-relative slot, and that displacement is
        // correct only while rsp still sits at the frame base. r10 then holds
        // the target for the whole sequence. Nothing below writes r10: the
        // stack-arg stores read r11, and `parallelMove` writes only argument
        // registers and r11.
        const tgt = try ctx.use(allocator, c.target, scratch1);
        if (tgt != scratch1) try ctx.put(allocator, encode.movReg(scratch1, tgt));
        // Open the local rsp window before any argument placement. This lets
        // the stack-arg stores run while every reg arg still holds its value,
        // so no reg-arg parallel move can clobber a stack arg that the
        // allocator happened to place in an argument register.
        if (n_stack > 0) try ctx.put(allocator, encode.aluImm(5, .rsp, stack_bytes, true)); // sub rsp, stack_bytes
        // Place the gp stack args at [rsp + k*8], with k in declaration order,
        // so the leftmost stack arg lands at [rsp] when the callee starts. A
        // reg source stores straight to the slot. A spilled source reloads
        // through scratch2 (r11), NOT through scratch1 (r10) as the direct
        // path does, because r10 holds the call target here. r11 is reserved
        // from allocation, so it holds no live value, and `parallelMove`, its
        // only other reader, runs later. A spill slot moved up by
        // `stack_bytes` when rsp dropped, so its reload adds that bias.
        if (n_stack > 0) {
            var gk: usize = 0;
            var k: usize = 0;
            for (args) |arg| {
                if (isXmm(func, arg)) continue;
                defer gk += 1;
                if (gk < arg_regs.len) continue;
                switch (ctx.loc(arg)) {
                    .reg => |src| try ctx.put(allocator, encode.movToStack(@as(i32, @intCast(k)) * 8, src)),
                    .spill => |slot| {
                        try ctx.put(allocator, encode.movFromStack(scratch2, slotDisp(slot) + stack_bytes));
                        try ctx.put(allocator, encode.movToStack(@as(i32, @intCast(k)) * 8, scratch2));
                    },
                    else => unreachable,
                }
                k += 1;
            }
        }
        for (args) |arg| {
            if (isXmm(func, arg)) {
                const dst = xmm_arg_regs[xi];
                xi += 1;
                switch (ctx.loc(arg)) {
                    .xmm => |src| if (src != dst) try xmm_moves.append(allocator, .{ .src = src, .dst = dst, .wide = isWide(func, arg) }),
                    .xmm_spill => {}, // reloaded after the parallel move
                    else => unreachable,
                }
            } else {
                if (gi >= arg_regs.len) {
                    gi += 1; // a gp stack arg, already placed above
                    continue;
                }
                const dst = arg_regs[gi];
                gi += 1;
                switch (ctx.loc(arg)) {
                    .reg => |src| if (src != dst) try moves.append(allocator, .{ .src = src, .dst = dst }),
                    .spill => {},
                    else => unreachable,
                }
            }
        }
        try parallelMove(allocator, ctx, &moves);
        try parallelMoveXmm(allocator, ctx, &xmm_moves);
        gi = 0;
        xi = 0;
        for (args) |arg| {
            if (isXmm(func, arg)) {
                const dst = xmm_arg_regs[xi];
                xi += 1;
                if (ctx.loc(arg) == .xmm_spill) {
                    const disp = ctx.xmmDisp(ctx.loc(arg).xmm_spill) + stack_bytes;
                    try ctx.put(allocator, if (isWide(func, arg)) encode.vmovupsLoad(dst, disp) else encode.movupsLoad(dst, disp));
                }
            } else {
                if (gi >= arg_regs.len) {
                    gi += 1; // a gp stack arg, already placed above
                    continue;
                }
                const dst = arg_regs[gi];
                gi += 1;
                if (ctx.loc(arg) == .spill) try ctx.put(allocator, encode.movFromStack(dst, slotDisp(ctx.loc(arg).spill) + stack_bytes));
            }
        }
        if (ctx.tail) {
            try emitEpilogue(allocator, ctx);
            try ctx.put(allocator, encode.jmpReg(scratch1));
            return;
        }
        try ctx.put(allocator, encode.callReg(scratch1)); // call r10
        // Close the local rsp window. System V is caller-cleaned. The result
        // is still in rax, and rsp is back at the frame base, which every
        // frame-relative store below depends on.
        if (n_stack > 0) try ctx.put(allocator, encode.aluImm(0, .rsp, stack_bytes, true)); // add rsp, stack_bytes
        if (func.instResult(inst)) |res| {
            if (isXmm(func, res)) {
                const rd = try ctx.dstXmm(res, xmm_scratch); // fp result comes back in xmm0
                if (rd != xmm_ret) try ctx.put(allocator, if (isWide(func, res)) encode.vmovupsRR(rd, xmm_ret) else encode.movupsRR(rd, xmm_ret));
                try ctx.storeXmm(allocator, res, rd);
            } else {
                const rd = ctx.dst(res, scratch1);
                if (rd != .rax) try ctx.put(allocator, encode.movReg(rd, .rax));
                try ctx.store(allocator, res, rd);
            }
        }
        if (c.ret_dest) |dest| {
            // Store the register-return eightbytes into the dest slot,
            // rsp-relative. See `lowerDirectCall`. The stack-arg window, if
            // this call opened one, is already closed above, so rsp is at the
            // frame base, and the return registers still hold the values.
            const doff = ctx.alloca_base + @as(i32, @intCast(ctx.alloca_off.get(dest).?));
            try emitStructRetStoreX86(allocator, ctx, c.ret_pieces, c.ret_regs, doff);
        }
        return;
    }
    if (func.opcode(inst) == .call and func.instResult(inst) == null) {
        // A void or struct-returning direct call has no scalar result, so it
        // cannot go through the `.?` result unwrap below, mirroring the
        // `call_indirect` early handling above. A struct return still stores
        // its register-return eightbytes into `ret_dest`, handled by the
        // shared `lowerDirectCall`.
        return lowerDirectCall(allocator, ctx, func.opcode(inst).call, null);
    }
    const result = func.instResult(inst) orelse return unhandledStatement(func.opcode(inst));
    // The op of an in-place update runs inside the store, see `rmwStore`.
    if ((func.opcode(inst) == .arith or func.opcode(inst) == .arith_imm) and rmwStore(ctx.fold, func, ctx.cur_insts, ctx.cur_idx + 1) != null) return;
    // A pure gpr add, shift or convert that no instruction reads, such as an address an indexed
    // access replaced, emits nothing.
    if (ctx.reg_read.len != 0 and !ctx.reg_read[@backingInt(result)] and !isXmm(func, result)) switch (func.opcode(inst)) {
        .arith => |a| if (pureOp(a.op)) return,
        .arith_imm => |a| if (pureOp(a.op)) return,
        .convert => |c| if (!isXmm(func, c.value)) return,
        else => {},
    };
    switch (func.opcode(inst)) {
        .iconst => |c| {
            if (isXmm(func, result)) {
                // A float-typed integer constant, for example a zero-init. The
                // result lives in an xmm register, so the code materializes
                // the bits in a gpr and moves them across, never a plain
                // integer store into an xmm slot.
                const rd = try ctx.dstXmm(result, xmm_scratch);
                if (isDouble(func, result)) {
                    try ctx.put(allocator, encode.movImm64(scratch1, @bitCast(c)));
                    try ctx.put(allocator, encode.movqToXmm(rd, scratch1));
                } else {
                    const bits: u32 = @truncate(@as(u64, @bitCast(c)));
                    try ctx.put(allocator, encode.movImm(scratch1, @bitCast(bits), false)); // 32-bit float bits into a gpr
                    try ctx.put(allocator, encode.movdToXmm(rd, scratch1));
                }
                try ctx.storeXmm(allocator, result, rd);
            } else {
                // Every use encodes this constant as an immediate.
                if (ctx.reg_read.len != 0 and !ctx.reg_read[@backingInt(result)]) return;
                const rd = ctx.dst(result, scratch1);
                // A 64-bit constant needs the full imm64 mov. `movImm` only
                // carries a sign-extended imm32, and `@intCast(c)` would
                // panic on any value outside i32, for example the 64-bit SWAR
                // popcount masks, or a 0x80000000 sign mask. For a 32-bit or
                // smaller result, the code takes the low 32 bits as a bit
                // pattern. `movImm` sign-extends them into the 64-bit
                // register, which a 32-bit use reads back correctly.
                if (intBits(func, result) > 32) {
                    try ctx.put(allocator, encode.movImm64(rd, @bitCast(c)));
                } else {
                    // A 32-bit or smaller constant: the zero-extending `mov
                    // r32, imm32` puts the exact low-32 bit pattern in the
                    // register and clears the upper 32 bits. This keeps the
                    // clean-upper-bits invariant that the width-aware ops
                    // rely on.
                    const bits: u32 = @truncate(@as(u64, @bitCast(c)));
                    try ctx.put(allocator, encode.movImm(rd, @bitCast(bits), false));
                }
                try ctx.store(allocator, result, rd);
            }
        },
        .fconst => |val| {
            // Materialize the float bits in a scratch gpr, then move into xmm: 32 bits via
            // movd for f32, 64 bits via movq for f64.
            const rd = try ctx.dstXmm(result, xmm_scratch);
            if (isDouble(func, result)) {
                try ctx.put(allocator, encode.movImm64(scratch1, @bitCast(val)));
                try ctx.put(allocator, encode.movqToXmm(rd, scratch1));
            } else {
                // An f16 constant is materialized as its f32 widening. The
                // value is rounded to half first, `@as(f32, @as(f16, val))`,
                // keeping the invariant that an f16 in a register is its
                // exact-half f32 form. f32 keeps its full value.
                const bits: u32 = @bitCast(if (isHalf(func, result)) @as(f32, @as(f16, @floatCast(val))) else @as(f32, @floatCast(val)));
                try ctx.put(allocator, encode.movImm(scratch1, @bitCast(bits), false)); // 32-bit float bits into a gpr
                try ctx.put(allocator, encode.movdToXmm(rd, scratch1));
            }
            try ctx.storeXmm(allocator, result, rd);
        },
        .fconst128 => |val| {
            // A binary128 constant is 16 bytes, too wide for one gpr. Materialize each 64-bit
            // half in a scratch gpr, move it into an xmm low lane with movq (which zeroes the
            // high lane), then splice the two halves with punpcklqdq: the destination keeps
            // the low half and takes the other register's low half as its high half. Baseline
            // x86-64 has no SSE4.1 `pinsrq`, so this SSE2 sequence is the portable path.
            const lo: u64 = @truncate(val);
            const hi: u64 = @truncate(val >> 64);
            const rd = try ctx.dstXmm(result, xmm_scratch);
            try ctx.put(allocator, encode.movImm64(scratch1, lo));
            try ctx.put(allocator, encode.movqToXmm(rd, scratch1)); // rd = [lo, 0]
            try ctx.put(allocator, encode.movImm64(scratch2, hi));
            try ctx.put(allocator, encode.movqToXmm(xmm_op1, scratch2)); // xmm_op1 = [hi, 0]
            try ctx.put(allocator, encode.punpcklqdq(rd, xmm_op1)); // rd = [lo, hi]
            try ctx.storeXmm(allocator, result, rd);
        },
        .arith => |a| {
            // f128 arithmetic has no SSE instruction; the softfp pass rewrites it to a
            // libcall before isel, so a real f128 arith never reaches this scalar path. Reject
            // one defensively rather than emit a wrong-width `addss` if the pass was skipped.
            if (isQuad(func, result)) return error.Unsupported;
            if (isWide(func, result)) {
                // AVX 256-bit is three-operand and non-destructive: `dst =
                // v<op>ps src1, src2` directly. So the code needs no copy and
                // no dst==src alias handling.
                const rl = try ctx.useXmm(allocator, a.lhs, xmm_op0);
                const rr = try ctx.useXmm(allocator, a.rhs, xmm_op1);
                const work = try ctx.dstXmm(result, xmm_scratch);
                try ctx.put(allocator, switch (a.op) {
                    .add => encode.vaddps(work, rl, rr),
                    .sub => encode.vsubps(work, rl, rr),
                    .mul => encode.vmulps(work, rl, rr),
                    .div => encode.vdivps(work, rl, rr),
                    else => return error.Unsupported,
                });
                try ctx.storeXmm(allocator, result, work);
                return;
            }
            if (isXmm(func, result)) {
                // SSE two-operand (`dst op= src`): packed-single (...ps),
                // scalar-double (...sd), or scalar-single (...ss), by type.
                // Copies use a 128-bit movups, so the code does not truncate
                // a double or vector. Spilled operands reload into op0 or
                // op1. A spilled result computes into xmm_scratch, which also
                // breaks the rd==rr alias.
                const vec = isVector(func, result);
                const int_vec = vec and switch (func.types.type_kind(func.valueType(result))) {
                    .vector => |vector| func.types.type_kind(vector.elem) == .int,
                    else => false,
                };
                const dbl = isDouble(func, result);
                const rl = try ctx.useXmm(allocator, a.lhs, xmm_op0);
                const work = try ctx.dstXmm(result, xmm_scratch);
                if (int_vec and (a.op == .shl or a.op == .shr)) {
                    if (vectorSplatInt(func, a.rhs)) |amount| {
                        if (amount >= 0 and amount <= 31) {
                            if (work != rl) try ctx.put(allocator, encode.movupsRR(work, rl));
                            try ctx.put(allocator, if (a.op == .shl)
                                encode.pslldImm(work, @intCast(amount))
                            else if (vectorSigned(func, result))
                                encode.psradImm(work, @intCast(amount))
                            else
                                encode.psrldImm(work, @intCast(amount)));
                            try ctx.storeXmm(allocator, result, work);
                            return;
                        }
                    }
                }
                // pmulld is two uops with a long latency, so a multiply by 2^k, 2^k+1, or
                // 2^k-1 uses a shift and an add or subtract instead.
                if (int_vec and a.op == .mul) if (vectorMulShape(func, a.rhs)) |shape| {
                    switch (shape.kind) {
                        .pow2 => {
                            if (work != rl) try ctx.put(allocator, encode.movupsRR(work, rl));
                            try ctx.put(allocator, encode.pslldImm(work, shape.shift));
                        },
                        .plus => {
                            try ctx.put(allocator, encode.movupsRR(xmm_op1, rl));
                            try ctx.put(allocator, encode.pslldImm(xmm_op1, shape.shift));
                            if (work != rl) try ctx.put(allocator, encode.movupsRR(work, rl));
                            try ctx.put(allocator, encode.paddd(work, xmm_op1));
                        },
                        .minus => {
                            try ctx.put(allocator, encode.movupsRR(xmm_op1, rl));
                            try ctx.put(allocator, encode.pslldImm(xmm_op1, shape.shift));
                            try ctx.put(allocator, encode.psubd(xmm_op1, rl));
                            try ctx.put(allocator, encode.movupsRR(work, xmm_op1));
                        },
                    }
                    try ctx.storeXmm(allocator, result, work);
                    return;
                };
                const rr = try ctx.useXmm(allocator, a.rhs, xmm_op1);
                const op = struct {
                    fn e(o: ir.function.BinOp, v: bool, iv: bool, d: bool, dst: Xmm, src: Xmm) Error!encode.Inst {
                        if (iv) return switch (o) {
                            .add => encode.paddd(dst, src),
                            .sub => encode.psubd(dst, src),
                            .bit_and => encode.pand(dst, src),
                            .bit_or => encode.por(dst, src),
                            .bit_xor => encode.pxor(dst, src),
                            .mul => encode.pmulld(dst, src),
                            else => error.Unsupported,
                        };
                        return switch (o) {
                            .add => if (v) encode.addps(dst, src) else if (d) encode.addsd(dst, src) else encode.addss(dst, src),
                            .sub => if (v) encode.subps(dst, src) else if (d) encode.subsd(dst, src) else encode.subss(dst, src),
                            .mul => if (v) encode.mulps(dst, src) else if (d) encode.mulsd(dst, src) else encode.mulss(dst, src),
                            .div => if (v) encode.divps(dst, src) else if (d) encode.divsd(dst, src) else encode.divss(dst, src),
                            else => error.Unsupported,
                        };
                    }
                }.e;
                if (work == rl) {
                    try ctx.put(allocator, try op(a.op, vec, int_vec, dbl, work, rr));
                } else if (work == rr and commutativeOp(a.op)) {
                    // The result took the dying right operand, so the op runs the other way.
                    try ctx.put(allocator, try op(a.op, vec, int_vec, dbl, work, rl));
                } else if (work == rr) {
                    try ctx.put(allocator, encode.movupsRR(xmm_scratch, rl));
                    try ctx.put(allocator, try op(a.op, vec, int_vec, dbl, xmm_scratch, rr));
                    try ctx.put(allocator, encode.movupsRR(work, xmm_scratch));
                } else {
                    try ctx.put(allocator, encode.movupsRR(work, rl));
                    try ctx.put(allocator, try op(a.op, vec, int_vec, dbl, work, rr));
                }
                // An f16 op runs in the scalar-single (f32) form. Then its
                // result is rounded to nearest-even half, so the register
                // again holds an exact half value. This gives correct per-op
                // IEEE f16 semantics, since the operands were already exact
                // halves.
                if (isHalf(func, result)) try roundToHalf(allocator, ctx, work);
                try ctx.storeXmm(allocator, result, work);
                return;
            }
            const signed = isSigned(func, a.lhs);
            // The code uses 64-bit operand size only for i64 and wider types.
            // i32, i16, and i8 use 32-bit ops, whose result auto-zeroes the
            // upper 32 bits, so the value stays clean.
            const w64 = intBits(func, result) > 32;
            if (fusedLoad(func, ctx.cur_insts, ctx.cur_idx)) |fold| {
                try emitLoadOp(allocator, ctx, a, fold, result);
                return;
            }
            // A constant right operand is an immediate here, and `x86_64FusedOperands`
            // keeps it out of the register allocation, so its register must not be read.
            if (foldedShift(func, a, result)) |count| {
                const rl = try ctx.use(allocator, a.lhs, scratch1);
                const rd = ctx.dst(result, scratch1);
                if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
                try ctx.put(allocator, encode.shiftImm(shiftDigit(a.op, signed), rd, count, w64));
                try ctx.store(allocator, result, rd);
                return;
            }
            if (foldedAluImm(func, a, result)) |fold| {
                const imm = fold.imm;
                const rl = try ctx.use(allocator, fold.reg, scratch1);
                const rd = ctx.dst(result, scratch1);
                if (a.op == .mul) {
                    try ctx.put(allocator, encode.imulImm(rd, rl, imm, w64));
                } else {
                    try emitAluImm(allocator, ctx, a.op, rd, rl, imm, w64);
                }
                try ctx.store(allocator, result, rd);
                return;
            }
            switch (a.op) {
                .div, .rem => {
                    // The dividend width follows the operands. A 32-bit
                    // divide sign-extends with cdq, not cqo, and uses the
                    // 32-bit idiv/div, reading only E(D)X:EAX, so a dirty
                    // upper half of RAX is ignored. For example, `u32
                    // divu(-1, 2) = 0x7FFFFFFF`.
                    const dw = intBits(func, a.lhs) > 32;
                    // The idiv/div instruction destroys RDX, for sign
                    // extension or the remainder, so a divisor allocated
                    // there must be copied out before the cdq/xor writes
                    // RDX. This only happens on the Wimmer path, since the
                    // default pool excludes RAX/RDX when dividing. So the
                    // guard is false, and emission stays byte-identical for
                    // the default path. `ctx.loc` reads the location without
                    // emitting, so the reload order below is unchanged when
                    // the guard is false.
                    const rhs_in_clobber = switch (ctx.loc(a.rhs)) {
                        .reg => |r| r == .rax or r == .rdx,
                        else => false,
                    };
                    var divisor: ?Reg = null;
                    if (rhs_in_clobber) {
                        const rr = try ctx.use(allocator, a.rhs, scratch2);
                        try ctx.put(allocator, encode.movReg(scratch2, rr));
                        divisor = scratch2;
                    }
                    try ctx.put(allocator, encode.movReg(.rax, try ctx.use(allocator, a.lhs, scratch1)));
                    try ctx.put(allocator, if (signed) (if (dw) encode.cqo() else encode.cdq()) else encode.xorr(.rdx, .rdx, dw));
                    const rr = divisor orelse try ctx.use(allocator, a.rhs, scratch2);
                    try ctx.put(allocator, if (signed) encode.idiv(rr, dw) else encode.divu(rr, dw));
                    const rd = ctx.dst(result, scratch1);
                    const res: Reg = if (a.op == .div) .rax else .rdx;
                    if (rd != res) try ctx.put(allocator, encode.movReg(rd, res));
                    try ctx.store(allocator, result, rd);
                },
                // The one-operand mul or imul leaves the high half of the product in RDX. It
                // reads RAX and writes RDX, the same registers as a divide.
                .mulh => {
                    const dw = intBits(func, a.lhs) > 32;
                    const rhs_in_clobber = switch (ctx.loc(a.rhs)) {
                        .reg => |r| r == .rax or r == .rdx,
                        else => false,
                    };
                    var factor: ?Reg = null;
                    if (rhs_in_clobber) {
                        const rr = try ctx.use(allocator, a.rhs, scratch2);
                        try ctx.put(allocator, encode.movReg(scratch2, rr));
                        factor = scratch2;
                    }
                    try ctx.put(allocator, encode.movReg(.rax, try ctx.use(allocator, a.lhs, scratch1)));
                    const rr = factor orelse try ctx.use(allocator, a.rhs, scratch2);
                    try ctx.put(allocator, if (signed) encode.imulWide(rr, dw) else encode.mulWide(rr, dw));
                    const rd = ctx.dst(result, scratch1);
                    if (rd != .rdx) try ctx.put(allocator, encode.movReg(rd, .rdx));
                    try ctx.store(allocator, result, rd);
                },
                .shl, .shr => {
                    // The shift count goes in RCX, so `lhs` allocated to RCX
                    // must be copied out before RCX is overwritten with the
                    // count. Only the Wimmer path can put an operand in RCX,
                    // since the default pool excludes it when shifting. So
                    // the guard is false, and emission stays byte-identical
                    // for the default path.
                    const lhs_in_rcx = switch (ctx.loc(a.lhs)) {
                        .reg => |r| r == .rcx,
                        else => false,
                    };
                    var rl = try ctx.use(allocator, a.lhs, scratch1);
                    if (lhs_in_rcx) {
                        try ctx.put(allocator, encode.movReg(scratch1, rl));
                        rl = scratch1;
                    }
                    try ctx.put(allocator, encode.movReg(.rcx, try ctx.use(allocator, a.rhs, scratch2)));
                    const rd = ctx.dst(result, scratch1);
                    if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
                    // A 32-bit shr/sar shifts within 32 bits, filling from
                    // bit 31, which an i32 needs. A 64-bit shift would cross
                    // bit 31 or 32 and corrupt the result.
                    try ctx.put(allocator, if (a.op == .shl) encode.shlCl(rd, w64) else if (signed) encode.sarCl(rd, w64) else encode.shrCl(rd, w64));
                    try ctx.store(allocator, result, rd);
                },
                else => {
                    const rl = try ctx.use(allocator, a.lhs, scratch1);
                    const rr = try ctx.use(allocator, a.rhs, scratch2);
                    const rd = ctx.dst(result, scratch1);
                    if (a.op == .add and rd != rl and rd != rr and !flagsReadAfter(ctx)) {
                        try ctx.put(allocator, encode.leaBaseIndex(rd, rl, rr, w64));
                    } else if (rd == rr and rd != rl) {
                        // The result took the dying right operand's register (see
                        // `x86_64DestructiveAlternate`), so the commutative op runs the other way.
                        std.debug.assert(commutativeOp(a.op));
                        try ctx.put(allocator, try binary(a.op, rd, rl, w64));
                    } else {
                        if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
                        try ctx.put(allocator, try binary(a.op, rd, rr, w64));
                    }
                    try ctx.store(allocator, result, rd);
                },
            }
        },
        .arith_imm => |a| {
            // The code uses 64-bit operand size only for i64 and wider types.
            // A 32-bit or smaller result uses 32-bit ops.
            const w64 = intBits(func, result) > 32;
            // A 32-bit op reads only the low 32 bits of the constant. A 64-bit op whose
            // constant does not fit a sign-extended imm32 uses the register form.
            const imm: i32 = std.math.cast(i32, a.imm) orelse if (!w64)
                @bitCast(@as(u32, @truncate(@as(u64, @bitCast(a.imm)))))
            else {
                try emitArithWideImm(allocator, ctx, a, result);
                return;
            };
            switch (a.op) {
                .mul => {
                    const rd = ctx.dst(result, scratch1);
                    try ctx.put(allocator, encode.imulImm(rd, try ctx.use(allocator, a.lhs, scratch1), imm, w64));
                    try ctx.store(allocator, result, rd);
                },
                // mulh has no immediate form, so the constant goes in a register.
                .mulh => return emitArithWideImm(allocator, ctx, a, result),
                .add, .sub, .bit_and, .bit_or, .bit_xor => {
                    const rl = try ctx.use(allocator, a.lhs, scratch1);
                    const rd = ctx.dst(result, scratch1);
                    try emitAluImm(allocator, ctx, a.op, rd, rl, imm, w64);
                    try ctx.store(allocator, result, rd);
                },
                .shl, .shr => {
                    const rl = try ctx.use(allocator, a.lhs, scratch1);
                    const rd = ctx.dst(result, scratch1);
                    if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
                    // A 32-bit shr/sar fills from bit 31. The signExt
                    // lowering of i32.extend8_s/16_s (`(x << 24) >> 24`) and
                    // the clz/ctz smears rely on this. A 64-bit shift would
                    // sign-extend from bit 39 or 47 instead.
                    try ctx.put(allocator, encode.shiftImm(shiftDigit(a.op, isSigned(func, a.lhs)), rd, @truncate(@as(u32, @bitCast(imm))), w64));
                    try ctx.store(allocator, result, rd);
                },
                .div, .rem => {
                    const signed = isSigned(func, a.lhs);
                    const dw = intBits(func, a.lhs) > 32;
                    try ctx.put(allocator, encode.movReg(.rax, try ctx.use(allocator, a.lhs, scratch1)));
                    try ctx.put(allocator, if (signed) (if (dw) encode.cqo() else encode.cdq()) else encode.xorr(.rdx, .rdx, dw));
                    try ctx.put(allocator, encode.movImm(scratch2, imm, dw)); // divisor at the operand width
                    try ctx.put(allocator, if (signed) encode.idiv(scratch2, dw) else encode.divu(scratch2, dw));
                    const rd = ctx.dst(result, scratch1);
                    const res: Reg = if (a.op == .div) .rax else .rdx;
                    if (rd != res) try ctx.put(allocator, encode.movReg(rd, res));
                    try ctx.store(allocator, result, rd);
                },
            }
        },
        .icmp => |cmp| {
            if (isVector(func, cmp.lhs) and laneKind(func, cmp.lhs) == .i32) return emitIntVectorCompare(allocator, ctx, cmp, result);
            if (isVector(func, cmp.lhs)) {
                if (laneKind(func, cmp.lhs) != .f32) return error.Unsupported;
                // Per-lane float compare via cmpps, producing an all-ones or
                // all-zero lane mask that a later vector select reads. gt and
                // ge have no ordered SSE predicate, so the code swaps the
                // operands and uses lt or le. It compares in xmm_scratch,
                // since cmpps overwrites its first operand, then moves the
                // result to the result register.
                const rl = try ctx.useXmm(allocator, cmp.lhs, xmm_op0);
                const rr = try ctx.useXmm(allocator, cmp.rhs, xmm_op1);
                const swap = cmp.op == .gt or cmp.op == .ge;
                const first = if (swap) rr else rl;
                const second = if (swap) rl else rr;
                const pred: u8 = switch (cmp.op) {
                    .eq => 0,
                    .ne => 4,
                    .lt, .gt => 1, // LT (gt swapped to lt)
                    .le, .ge => 2, // LE (ge swapped to le)
                };
                try ctx.put(allocator, encode.movupsRR(xmm_scratch, first));
                try ctx.put(allocator, encode.cmpps(xmm_scratch, second, pred));
                const rd = try ctx.dstXmm(result, xmm_scratch);
                if (rd != xmm_scratch) try ctx.put(allocator, encode.movupsRR(rd, xmm_scratch));
                try ctx.storeXmm(allocator, result, rd);
                return;
            }
            if (isFloat(func, cmp.lhs)) {
                // f128 has no ucomiss/ucomisd; the softfp pass rewrites an f128 compare to a
                // libcall (`__eqtf2` and friends) plus an integer compare of its status
                // result before isel, so a real one never reaches here. Reject defensively.
                if (isQuad(func, cmp.lhs)) return error.Unsupported;
                // Float compare via ucomiss and setcc. The bool result lives
                // in a gpr.
                const rd = ctx.dst(result, scratch1);
                if (cmp.op == .eq or cmp.op == .ne) {
                    // ucomiss sets PF on unordered (NaN). Ordered-equal is
                    // ZF=1 and PF=0, and not-equal is its inverse. So the
                    // code combines two setcc results.
                    const ra = try ctx.useXmm(allocator, cmp.lhs, xmm_op0);
                    const rb = try ctx.useXmm(allocator, cmp.rhs, xmm_op1);
                    try ctx.put(allocator, if (isDouble(func, cmp.lhs)) encode.ucomisd(ra, rb) else encode.ucomiss(ra, rb));
                    try ctx.put(allocator, encode.setcc(rd, if (cmp.op == .eq) .e else .ne));
                    try ctx.put(allocator, encode.movzxByte(rd, rd));
                    try ctx.put(allocator, encode.setcc(scratch2, if (cmp.op == .eq) .np else .p));
                    try ctx.put(allocator, encode.movzxByte(scratch2, scratch2));
                    // Combine the two zero-extended 0/1 bytes. The bool
                    // result is 32 bits or smaller, so the code uses a
                    // 32-bit and/or. This is correct for the clean 0/1
                    // operands either way.
                    try ctx.put(allocator, if (cmp.op == .eq) encode.andr(rd, scratch2, intBits(func, result) > 32) else encode.orr(rd, scratch2, intBits(func, result) > 32));
                    try ctx.store(allocator, result, rd);
                    return;
                }
                // lt and le swap the operands, so seta/setae (CF=0 and ZF=0)
                // excludes the unordered case.
                const swap = cmp.op == .lt or cmp.op == .le;
                const ra = try ctx.useXmm(allocator, if (swap) cmp.rhs else cmp.lhs, xmm_op0);
                const rb = try ctx.useXmm(allocator, if (swap) cmp.lhs else cmp.rhs, xmm_op1);
                try ctx.put(allocator, if (isDouble(func, cmp.lhs)) encode.ucomisd(ra, rb) else encode.ucomiss(ra, rb));
                const cc: encode.Cond = if (cmp.op == .lt or cmp.op == .gt) .a else .ae;
                try ctx.put(allocator, encode.setcc(rd, cc));
                try ctx.put(allocator, encode.movzxByte(rd, rd));
                try ctx.store(allocator, result, rd);
                return;
            }
            // Compare-into-branch fold (cmp_branch): when the model enables
            // it, and this icmp fuses into the immediately following `if`
            // (`fusesIntoNextIf`, the same predicate `emitIf` checks below),
            // the code skips the materialize-then-test path entirely. The
            // if's fused setup re-derives `cmp.lhs`/`cmp.rhs` and emits the
            // `cmp`/`jcc` itself. So this icmp's result is never read, since
            // its sole use, the if's cond, is folded away, and its
            // destination register can stay unwritten.
            if (ctx.caps.fuse_cmp_branch and fusesIntoNextIf(func, ctx.cur_insts, ctx.cur_idx)) return;
            if (fusesIntoNextSelect(func, ctx.cur_insts, ctx.cur_idx)) return;
            if (bitTest(func, cmp)) |b| {
                const cc = try emitBitTest(allocator, ctx, b);
                const rd = ctx.dst(result, scratch1);
                try ctx.put(allocator, encode.setcc(rd, cc));
                try ctx.put(allocator, encode.movzxByte(rd, rd));
                try ctx.store(allocator, result, rd);
                return;
            }
            const rl = try ctx.use(allocator, cmp.lhs, scratch1);
            // Compare at the operand width. An i32 compare sets flags from
            // the low 32 bits, so a dirty upper half, for example a
            // sign-extended incoming i32 arg, does not skew the result.
            try emitCompare(allocator, ctx, cmp, rl);
            const rd = ctx.dst(result, scratch1);
            try ctx.put(allocator, encode.setcc(rd, condOf(cmp.op, isSigned(func, cmp.lhs))));
            try ctx.put(allocator, encode.movzxByte(rd, rd));
            try ctx.store(allocator, result, rd);
        },
        .select => |s| {
            if (isVector(func, result)) {
                // Per-lane vector select from a cmpps mask: `result = (then &
                // mask) | (else & ~mask)`. This uses SSE1 and/andn/or only,
                // since there is no SSE4.1 blendv on the baseline. The then
                // half is built in xmm_op1 before the else operand is read, since
                // a spilled else operand reloads into xmm_scratch.
                const mask = try ctx.useXmm(allocator, s.cond, xmm_op0);
                const tr = try ctx.useXmm(allocator, s.then, xmm_op1);
                if (mask != xmm_op0) try ctx.put(allocator, encode.movupsRR(xmm_op0, mask));
                if (tr != xmm_op1) try ctx.put(allocator, encode.movupsRR(xmm_op1, tr));
                try ctx.put(allocator, encode.andps(xmm_op1, xmm_op0)); // then & mask
                const el = try ctx.useXmm(allocator, s.@"else", xmm_scratch);
                try ctx.put(allocator, encode.andnps(xmm_op0, el)); // op0 = (~mask) & else
                try ctx.put(allocator, encode.orps(xmm_op1, xmm_op0)); // combine both halves
                const rd = try ctx.dstXmm(result, xmm_scratch);
                try ctx.put(allocator, encode.movupsRR(rd, xmm_op1));
                try ctx.storeXmm(allocator, result, rd);
                return;
            }
            // x86 has no SSE conditional move, and the result register may
            // alias an operand. So the code lowers select as a two-armed
            // branch: each arm writes exactly one operand into the result,
            // touching nothing else. This works for both gpr and xmm
            // results.
            if (!isXmm(func, result)) {
                // Branch-free. A single-use compare just before the select sets the flags
                // itself. Reloads are plain moves, so the flags survive to the cmov.
                var cc: encode.Cond = .ne;
                if (ctx.cur_idx >= 1 and fusesIntoNextSelect(func, ctx.cur_insts, ctx.cur_idx - 1)) {
                    const cmp = func.opcode(ctx.cur_insts[ctx.cur_idx - 1]).icmp;
                    try emitCompare(allocator, ctx, cmp, try ctx.use(allocator, cmp.lhs, scratch1));
                    cc = condOf(cmp.op, isSigned(func, cmp.lhs));
                } else {
                    const c = try ctx.use(allocator, s.cond, scratch1);
                    try ctx.put(allocator, encode.testReg(c, c, intBits(func, s.cond) > 32));
                }
                // A constant arm is an immediate `mov`, which leaves the flags alone. cmov has no
                // immediate form, so a second constant goes through the scratch register.
                const w64 = intBits(func, result) > 32;
                const then_imm = foldedImm(func, s.then, w64);
                const else_imm = foldedImm(func, s.@"else", w64);
                const not_cc = encode.invertCond(cc);
                if (then_imm != null or else_imm != null) {
                    const rt: ?Reg = if (then_imm == null) try ctx.use(allocator, s.then, scratch1) else null;
                    const re: ?Reg = if (else_imm == null) try ctx.use(allocator, s.@"else", scratch2) else null;
                    const rd = ctx.dst(result, scratch1);
                    if (then_imm != null and else_imm != null) {
                        try ctx.put(allocator, encode.movImm(rd, else_imm.?, w64));
                        try ctx.put(allocator, encode.movImm(scratch2, then_imm.?, w64));
                        try ctx.put(allocator, encode.cmovcc(rd, scratch2, cc));
                    } else if (else_imm) |imm| {
                        if (rd == rt.?) {
                            try ctx.put(allocator, encode.movImm(scratch2, imm, w64));
                            try ctx.put(allocator, encode.cmovcc(rd, scratch2, not_cc));
                        } else {
                            try ctx.put(allocator, encode.movImm(rd, imm, w64));
                            try ctx.put(allocator, encode.cmovcc(rd, rt.?, cc));
                        }
                    } else {
                        const imm = then_imm.?;
                        if (rd == re.?) {
                            try ctx.put(allocator, encode.movImm(scratch2, imm, w64));
                            try ctx.put(allocator, encode.cmovcc(rd, scratch2, cc));
                        } else {
                            try ctx.put(allocator, encode.movImm(rd, imm, w64));
                            try ctx.put(allocator, encode.cmovcc(rd, re.?, not_cc));
                        }
                    }
                    try ctx.store(allocator, result, rd);
                    return;
                }
                const rt = try ctx.use(allocator, s.then, scratch1);
                const re = try ctx.use(allocator, s.@"else", scratch2);
                const rd = ctx.dst(result, scratch1);
                if (rd == rt) {
                    try ctx.put(allocator, encode.cmovcc(rd, re, not_cc));
                } else {
                    if (rd != re) try ctx.put(allocator, encode.movReg(rd, re));
                    try ctx.put(allocator, encode.cmovcc(rd, rt, cc));
                }
                try ctx.store(allocator, result, rd);
                return;
            }
            const c = try ctx.use(allocator, s.cond, scratch1);
            // Test at the condition's width, so a raw i32 cond with a dirty
            // upper half is not read as nonzero on its garbage bits.
            try ctx.put(allocator, encode.testReg(c, c, intBits(func, s.cond) > 32));
            try ctx.put(allocator, encode.jcc(.e, 0)); // je -> else arm (cond == 0), patched
            const je_at = ctx.code.items.len - 4;
            try selectInto(allocator, ctx, result, s.then);
            try ctx.put(allocator, encode.jmp(0)); // jmp -> end, patched
            const jmp_at = ctx.code.items.len - 4;
            try patchRel32(allocator, ctx, je_at, ctx.code.items.len);
            try selectInto(allocator, ctx, result, s.@"else");
            try patchRel32(allocator, ctx, jmp_at, ctx.code.items.len);
        },
        .decode_low_float, .encode_low_float => return error.Unsupported,
        .dequantize_nvfp4, .quantize_nvfp4 => return error.Unsupported,
        .convert => |cv| {
            // Numeric conversions: int to float or back (32-bit int, f32, or
            // f64), int to int (low bits), and f32 to f64 or back.
            // Any conversion touching f128 has no SSE form; the softfp pass rewrites it to an
            // `__extend*`/`__trunc*`/`__float*`/`__fix*` libcall before isel, so a real f128
            // convert never reaches here. Reject defensively rather than emit a wrong convert.
            if (isQuad(func, cv.value) or isQuad(func, result)) return error.Unsupported;
            if (isVector(func, result) or isVector(func, cv.value)) return emitVectorConvert(allocator, ctx, cv.value, result);
            const src_float = isFloat(func, cv.value);
            const dst_float = isFloat(func, result);
            if (!src_float and dst_float) {
                const src = try ctx.use(allocator, cv.value, scratch1); // i32 in a gpr
                const rd = try ctx.dstXmm(result, xmm_scratch);
                // int to float: cvtsi2ss/cvtsi2sd. isDouble(f16) is false, so
                // an int-to-f16 conversion lands in the scalar-single form
                // first, then rounds to nearest-even half.
                try ctx.put(allocator, if (isDouble(func, result)) encode.cvtsi2sd(rd, src) else encode.cvtsi2ss(rd, src));
                if (isHalf(func, result)) try roundToHalf(allocator, ctx, rd);
                try ctx.storeXmm(allocator, result, rd);
            } else if (src_float and !dst_float) {
                // float to int, truncating toward zero. An f16 source is
                // held as its f32 widening, and isDouble(f16) is false, so
                // cvttss2si reads the right value.
                const src = try ctx.useXmm(allocator, cv.value, xmm_op0);
                const rd = ctx.dst(result, scratch1); // i32 result in a gpr
                try ctx.put(allocator, if (isDouble(func, cv.value)) encode.cvttsd2si(rd, src) else encode.cvttss2si(rd, src));
                try ctx.store(allocator, result, rd);
            } else if (src_float and dst_float) {
                // float to float. An f16 is always held as its f32 widening,
                // since isDouble(f16) is false. So f16-to-f32 falls out as a
                // same-width copy, and f16-to-f64 falls out as the plain
                // cvtss2sd widen. Only a narrowing to f16 needs special
                // handling: it must round to nearest-even half rather than
                // leave f32 precision in place.
                const src = try ctx.useXmm(allocator, cv.value, xmm_op0);
                const rd = try ctx.dstXmm(result, xmm_scratch);
                const sd = isDouble(func, cv.value);
                const dd = isDouble(func, result);
                if (isHalf(func, result)) {
                    // To f16: bring the source to f32, narrowing an f64
                    // source with cvtsd2ss, then round to nearest-even half
                    // and widen back to the held f32 form.
                    if (sd) try ctx.put(allocator, encode.cvtsd2ss(rd, src)) else if (rd != src) try ctx.put(allocator, encode.movupsRR(rd, src));
                    try roundToHalf(allocator, ctx, rd);
                } else if (sd == dd) {
                    // Same width, and the dest is not half: a plain copy
                    // (f32 to f32, f64 to f64, f16 to f32).
                    if (rd != src) try ctx.put(allocator, encode.movupsRR(rd, src));
                } else {
                    // Different widths, and the dest is not half: the base
                    // single-to-double convert, byte-identical to the
                    // pre-f16 behavior, and also the exact f16-to-f64 widen.
                    try ctx.put(allocator, if (dd) encode.cvtss2sd(rd, src) else encode.cvtsd2ss(rd, src));
                }
                try ctx.storeXmm(allocator, result, rd);
            } else {
                // int to int. Widening must sign-extend or zero-extend by
                // the source's signedness. A 32-bit x86 ALU result
                // auto-zero-extends into its 64-bit register
                // architecturally, so a negative i32 sits as, for example,
                // 0x00000000_FFFFFFFE. A bare move would carry that
                // zero-extended bit pattern into a wider (for example, i64)
                // destination unchanged, silently discarding the sign. This
                // mirrors aarch64 (sbfm/ubfm) and riscv64 (slli+srai/srli):
                // the code extends by the source's own signedness.
                // Same-width or narrowing keeps the low bits, a plain move,
                // byte-identical to the previous unconditional behavior for
                // those cases.
                const src_bits = intBits(func, cv.value);
                const dst_bits = intBits(func, result);
                const src = try ctx.use(allocator, cv.value, scratch2);
                const rd = ctx.dst(result, scratch1);
                if (dst_bits > src_bits and src_bits < 64 and !loadExtended(func, cv.value, dst_bits)) {
                    const signed = isSigned(func, cv.value);
                    try ctx.put(allocator, switch (src_bits) {
                        8 => if (signed) encode.movsxByte(rd, src) else encode.movzxByte(rd, src),
                        16 => if (signed) encode.movsxWord(rd, src) else encode.movzxWord(rd, src),
                        32 => if (signed) encode.movsxdReg(rd, src) else encode.movReg32(rd, src),
                        else => unreachable, // int widths are 8/16/32/64
                    });
                } else if (rd != src) {
                    try ctx.put(allocator, encode.movReg(rd, src)); // same width / narrowing
                }
                try ctx.store(allocator, result, rd);
            }
        },
        .unary => |u| {
            const result_val = func.instResult(inst);
            const src_float = isFloat(func, u.value);
            if (u.op == .reinterpret) {
                // Which register file each side sits in decides the move. Reading only the source
                // sends an integer-to-integer reinterpret down the gpr-to-xmm path, where it asks
                // for an xmm the allocator never gave it. A reinterpret between two integers, or
                // between an integer and a pointer, changes no bits and no file.
                const res = result_val orelse {
                    // Nothing names the result, so nothing moves. The source is still loaded, the
                    // way the paths below load it.
                    _ = if (src_float)
                        try ctx.useXmm(allocator, u.value, xmm_op0)
                    else
                        try ctx.use(allocator, u.value, scratch1);
                    return;
                };
                const dst_float = isFloat(func, res);
                if (src_float and !dst_float) {
                    // float to int: xmm to gpr.
                    const src = try ctx.useXmm(allocator, u.value, xmm_op0);
                    const rd = ctx.dst(res, scratch1);
                    try ctx.put(allocator, if (isDouble(func, u.value)) encode.movqFromXmm(rd, src) else encode.movdFromXmm(rd, src));
                    try ctx.store(allocator, res, rd);
                } else if (dst_float and !src_float) {
                    // int to float: gpr to xmm.
                    const src = try ctx.use(allocator, u.value, scratch1);
                    const rd = try ctx.dstXmm(res, xmm_scratch);
                    try ctx.put(allocator, if (isDouble(func, res)) encode.movqToXmm(rd, src) else encode.movdToXmm(rd, src));
                    try ctx.storeXmm(allocator, res, rd);
                } else if (!src_float) {
                    // Both sides in a gpr, so the bits are already where they belong.
                    const src = try ctx.use(allocator, u.value, scratch2);
                    const rd = ctx.dst(res, scratch1);
                    if (rd != src) try ctx.put(allocator, encode.movReg(rd, src));
                    try ctx.store(allocator, res, rd);
                } else {
                    // Both sides in an xmm. The reg-to-reg move differs by width and only the
                    // 32-bit form is encoded, so refuse rather than move the wrong width.
                    return error.Unsupported;
                }
                return;
            }
            // Vector math unary: use the packed forms, so every lane is
            // computed, not just lane 0.
            if (isVector(func, result_val.?)) {
                const src = try ctx.useXmm(allocator, u.value, xmm_op0);
                const rd = try ctx.dstXmm(result_val.?, xmm_scratch);
                try ctx.put(allocator, switch (u.op) {
                    .sqrt => encode.sqrtps(rd, src),
                    .ceil => encode.roundps(rd, src, 2),
                    .floor => encode.roundps(rd, src, 1),
                    .trunc => encode.roundps(rd, src, 3),
                    .nearest => encode.roundps(rd, src, 0),
                    .reinterpret => unreachable,
                });
                try ctx.storeXmm(allocator, result_val.?, rd);
                return;
            }
            // Float math unary ops: sqrt, ceil, floor, trunc, nearest. All
            // live in xmm. f16 is held as its f32 widening. A sqrtss/roundss
            // would leave an un-narrowed f32, with no round-to-half, so the
            // code does not lower an f16 unary math op. It rejects cleanly
            // rather than silently produce a value that is not a valid
            // half, mirroring the wasm and aarch64 backends.
            if (isHalf(func, result_val.?)) return error.Unsupported;
            const src = try ctx.useXmm(allocator, u.value, xmm_op0);
            const rd = try ctx.dstXmm(result_val.?, xmm_scratch);
            const dbl = isDouble(func, u.value);
            try ctx.put(allocator, switch (u.op) {
                .sqrt => if (dbl) encode.sqrtsd(rd, src) else encode.sqrtss(rd, src),
                .ceil => if (dbl) encode.roundsd(rd, src, 2) else encode.roundss(rd, src, 2),
                .floor => if (dbl) encode.roundsd(rd, src, 1) else encode.roundss(rd, src, 1),
                .trunc => if (dbl) encode.roundsd(rd, src, 3) else encode.roundss(rd, src, 3),
                .nearest => if (dbl) encode.roundsd(rd, src, 0) else encode.roundss(rd, src, 0),
                .reinterpret => unreachable,
            });
            try ctx.storeXmm(allocator, result_val.?, rd);
        },
        // A direct call. A struct-returning call (`ret_dest` set) and a void
        // call have no scalar result, and the code dispatches them to
        // `lowerDirectCall` before the result unwrap above. So the `result`
        // handed here is always the real scalar result.
        .call => |c| try lowerDirectCall(allocator, ctx, c, result),
        .struct_new => |sn| {
            // Build a SIMD vector from scalar lanes, the vectorizer's pack: one insert
            // per lane, lane 0 last, so a field the allocator placed in the result
            // register keeps its value (in lane 0) until its own insert reads it. The
            // vector result always lives in xmm (`isVector` implies `isXmm`), but the
            // element kind decides which register file each FIELD is read from: a
            // float field is an xmm lane (`insertps`), an integer field is a general
            // register (`pinsrd`).
            if (!isVector(func, result)) return error.Unsupported;
            const elem = laneKind(func, result) orelse return error.Unsupported;
            const fields = func.valueList(sn.fields);
            const rd = try ctx.dstXmm(result, xmm_scratch); // vectors do not spill (rd is a register)
            switch (elem) {
                .f32 => {
                    if (isWide(func, result)) {
                        // AVX `<8 x f32>`: build the two 128-bit halves with
                        // insertps, low in op0, high in op1, then join them into the
                        // 256-bit result with vinsertf128.
                        if (fields.len != 8) return error.Unsupported;
                        for (0..4) |lane| {
                            const fr = try ctx.useXmm(allocator, fields[lane], xmm_scratch);
                            try ctx.put(allocator, encode.insertps(xmm_op0, fr, @as(u8, @intCast(lane)) << 4));
                        }
                        for (0..4) |lane| {
                            const fr = try ctx.useXmm(allocator, fields[4 + lane], xmm_scratch);
                            try ctx.put(allocator, encode.insertps(xmm_op1, fr, @as(u8, @intCast(lane)) << 4));
                        }
                        try ctx.put(allocator, encode.vinsertf128(rd, xmm_op0, xmm_op1, 1)); // rd = [hi:lo]
                        try ctx.storeXmm(allocator, result, rd);
                        return;
                    }
                    if (fields.len != 4) return error.Unsupported; // <4 x f32>
                    if (allSameValue(fields)) {
                        const fr = try ctx.useXmm(allocator, fields[0], xmm_op0);
                        try ctx.put(allocator, encode.pshufd(rd, fr, 0));
                        try ctx.storeXmm(allocator, result, rd);
                        return;
                    }
                    for ([_]u8{ 1, 2, 3, 0 }) |lane| {
                        const fr = try ctx.useXmm(allocator, fields[lane], xmm_op0); // a spilled field reloads to op0
                        try ctx.put(allocator, encode.insertps(rd, fr, lane << 4)); // src lane 0 -> dst lane
                    }
                    try ctx.storeXmm(allocator, result, rd);
                },
                .i32 => {
                    // No AVX 8-lane integer vector exists yet, so the wide path is
                    // out of scope until something builds one.
                    if (isWide(func, result)) return error.Unsupported;
                    if (fields.len != 4) return error.Unsupported; // <4 x i32>
                    if (allSameValue(fields)) {
                        if (vectorSplatInt(func, result) == 0) {
                            try ctx.put(allocator, encode.pxor(rd, rd));
                        } else {
                            try ctx.put(allocator, encode.movdToXmm(rd, try ctx.use(allocator, fields[0], scratch2)));
                            try ctx.put(allocator, encode.pshufd(rd, rd, 0));
                        }
                        try ctx.storeXmm(allocator, result, rd);
                        return;
                    }
                    for ([_]u2{ 1, 2, 3, 0 }) |lane| {
                        // A gpr reload, never xmm: an integer field lives in the
                        // general-register file, so reloading it through the xmm
                        // scratch bucket would read the wrong file entirely.
                        const fr = try ctx.use(allocator, fields[lane], scratch2);
                        try ctx.put(allocator, encode.pinsrd(rd, fr, lane));
                    }
                    try ctx.storeXmm(allocator, result, rd);
                },
            }
        },
        .extract => |e| {
            // Extract a lane of a SIMD vector to a scalar, the vectorizer's unpack.
            // The source vector always lives in xmm, but the element kind decides
            // which register file the RESULT lands in: a float lane stays in xmm
            // (`pshufd` moves it to lane 0), an integer lane crosses into the
            // general-register file (the same `pshufd` followed by `movd`). Both
            // are pure, so a dead extract falls to DCE.
            if (!isVector(func, e.aggregate)) return error.Unsupported;
            const elem = laneKind(func, e.aggregate) orelse return error.Unsupported;
            const src = try ctx.useXmm(allocator, e.aggregate, xmm_op0);
            switch (elem) {
                .f32 => {
                    const rd = try ctx.dstXmm(result, xmm_scratch);
                    if (isWide(func, e.aggregate) and e.index >= 4) {
                        // The lane is in the high 128 bits of the ymm. Bring that
                        // half down to an xmm first, then shuffle the lane, relative
                        // to the half, into lane 0.
                        try ctx.put(allocator, encode.vextractf128(xmm_op1, src, 1));
                        try ctx.put(allocator, encode.pshufd(rd, xmm_op1, @intCast(e.index - 4)));
                    } else {
                        // Lane 0 through 3 lives in the low 128 bits, which a
                        // 128-bit pshufd reads directly.
                        try ctx.put(allocator, encode.pshufd(rd, src, @intCast(e.index)));
                    }
                    try ctx.storeXmm(allocator, result, rd);
                },
                .i32 => {
                    // No AVX 8-lane integer vector exists yet, so the wide path is
                    // out of scope until something builds one.
                    if (isWide(func, e.aggregate)) return error.Unsupported;
                    // pshufd brings the lane to lane 0 of an xmm scratch register,
                    // then movd reads that lane 0 into the general-register result.
                    // A gpr destination, never xmm: `dst` (not `dstXmm`) is right
                    // because the result is a scalar i32, which the allocator
                    // classifies gpr.
                    try ctx.put(allocator, encode.pshufd(xmm_scratch, src, @intCast(e.index)));
                    const rd = ctx.dst(result, scratch1);
                    try ctx.put(allocator, encode.movdFromXmm(rd, xmm_scratch));
                    try ctx.store(allocator, result, rd);
                },
            }
        },
        .alloca => {
            // The alloca's result is the address of its stack slot. lea it
            // from rsp. The slot offset was assigned in
            // `computeAllocaSlots`. The result is a pointer (gpr).
            const off = ctx.alloca_base + @as(i32, @intCast(ctx.alloca_off.get(result).?));
            const rd = ctx.dst(result, scratch1);
            try ctx.put(allocator, encode.leaFromStack(rd, off));
            try ctx.store(allocator, result, rd);
        },
        .global_addr => |ga| {
            const rd = ctx.dst(result, scratch1);
            if (ga.via_got) {
                // GOT-indirect symbol address, a data import: `mov rd, qword
                // [rip + disp32]`, loading the symbol's address from its
                // `.got` slot, which the real `ld.so` fills via
                // `R_X86_64_GLOB_DAT`. disp32 = 0 is a placeholder. The
                // `.got_pcrel` reloc, emitting `R_X86_64_GOTPCREL`, records
                // the disp32 field's byte offset, patched to
                // `got_slot_vaddr - (site + 4)` once the GOT slot is placed.
                // The result register then holds the same runtime address
                // the direct `lea` path would compute, so a downstream
                // `load` through it produces the same bytes.
                try ctx.put(allocator, encode.movRipRel(rd, 0));
                try ctx.relocs.append(allocator, .{ .offset = ctx.code.items.len - 4, .symbol = func.symbolName(ga.symbol), .kind = .got_pcrel });
            } else {
                // PC-relative symbol address: `lea rd, [rip + disp32]`, with
                // disp32 = 0 here. A reloc records the disp32 field's byte
                // offset, patched once the symbol's runtime address is
                // known. See `applyGlobalReloc` in link.zig.
                try ctx.put(allocator, encode.leaRipRel(rd, 0));
                try ctx.relocs.append(allocator, .{ .offset = ctx.code.items.len - 4, .symbol = func.symbolName(ga.symbol), .kind = .pcrel_lea });
            }
            try ctx.store(allocator, result, rd);
        },
        .load => {
            // A masked load is per-lane predication (see `Load.mask`), which this backend has no
            // form for. Reading every lane is a wrong answer, so refuse.
            if (func.opcode(inst).load.mask != null) return error.Unsupported;
            // The store two instructions on writes the result back in place, see `rmwStore`.
            if (rmwStore(ctx.fold, func, ctx.cur_insts, ctx.cur_idx + 2) != null) return;
            // The next arith reads this load as a memory operand.
            if (fusedLoad(func, ctx.cur_insts, ctx.cur_idx + 1) != null) return;
            if (sibAddress(func, inst)) |sib| {
                try emitIndexedLoad(allocator, ctx, inst, sib, result);
                return;
            }
            // A folded load addresses `[base + disp32]`. `baseOf` yields the
            // fold base, the add's lhs, and `offOf` yields the displacement.
            // Both are the raw ptr and 0 when unfolded, so the non-folding
            // case stays byte-identical. An xmm result uses movups (vector),
            // movsd (f64), or movss (f32). Otherwise it uses a general mov.
            const base = try ctx.use(allocator, ctx.fold.baseOf(func, inst), scratch2);
            const disp: i32 = @intCast(ctx.fold.offOf(inst));
            if (isXmm(func, result)) {
                const rd = try ctx.dstXmm(result, xmm_scratch);
                if (isHalf(func, result)) {
                    // Load a 16-bit IEEE half and widen to the held f32
                    // form: movzx word into a gpr, movd into the xmm low
                    // lane, vcvtph2ps. Not movss, which would read 4 bytes
                    // from a 2-byte object, pulling in the next element.
                    try ctx.put(allocator, encode.movzxWordFromMem(scratch1, base, disp));
                    try ctx.put(allocator, encode.movdToXmm(rd, scratch1));
                    try ctx.put(allocator, encode.vcvtph2ps(rd, rd));
                } else {
                    try ctx.put(allocator, xmmLoadMem(func, result, rd, base, disp));
                }
                try ctx.storeXmm(allocator, result, rd);
            } else {
                const rd = ctx.dst(result, scratch1);
                // Load exactly the value's own width, so the code reads no
                // bytes beyond the object. A wider load would pull garbage
                // from the next array element into the register. A narrow
                // load sign-extends a signed value and zero-extends an
                // unsigned one, and the extend targets a 32-bit register, so
                // the upper 32 bits end up clean.
                const signed = isSigned(func, result);
                try ctx.put(allocator, switch (intBits(func, result)) {
                    0...8 => if (signed) encode.movsxByteFromMem(rd, base, disp) else encode.movzxByteFromMem(rd, base, disp),
                    9...16 => if (signed) encode.movsxWordFromMem(rd, base, disp) else encode.movzxWordFromMem(rd, base, disp),
                    17...32 => if (signed) encode.movsxdFromMem(rd, base, disp) else encode.movFromMem32(rd, base, disp),
                    else => encode.movFromMem(rd, base, disp),
                });
                try ctx.store(allocator, result, rd);
            }
        },
        // Fetch the next variadic argument from the `va_list`. `va_start`
        // and `va_end` are handled earlier in this function, before the
        // result unwrap above, since they have no result.
        .va_arg => |va| try emitVaArg(allocator, ctx, va.list, result),
        else => return error.Unsupported,
    }
}

fn emitIf(allocator: std.mem.Allocator, ctx: *Ctx, cf: ir.function.If, pred: Block, next_block: ?Block) Error!void {
    const func = ctx.func;
    // Setup: emit the test that decides the branch, and yield its condition
    // code `cc`. Fused compare-and-branch (the cmp_branch fold): when
    // `caps.fuse_cmp_branch` is on, and the immediately preceding
    // instruction is a single-use integer icmp that is exactly this if's
    // condition (`fusesIntoNextIf`, the same predicate the icmp arm used to
    // skip its own materialization), the code loads the icmp's operands
    // fresh (mov/lea only, so EFLAGS stays untouched between the load and
    // the compare), sets the flags with `cmp`, and branches on the icmp's
    // own condition. Otherwise it materializes the boolean and tests it,
    // branching on `.ne` (nonzero) as before. The three layouts below then
    // all branch on `cc`, inverting it via `encode.invertCond` instead of
    // hardcoding `.ne`, so this is the only place either path diverges.
    //
    // Nested inside the cmp_branch arm: the arith_branch fold. When
    // `fusesArithIntoBranch` also holds, the arith at cur_idx-2, immediately
    // before the icmp, which is immediately before this if, already left ZF
    // = (its result == 0) as a side effect of computing that result. See
    // `fusesArithIntoBranch`'s doc comment: x86's add/sub/and, unlike
    // aarch64's, sets flags in their plain form. So the code emits nothing
    // here at all, neither loading the icmp's operands nor a `cmp`, and
    // branches on eq/ne directly off those flags. The arith itself was
    // lowered normally by `lowerInst`'s `.arith`/`.arith_imm` arm just
    // before this if, since this function never skips it, and the icmp
    // between them was already skipped by the cmp_branch fold above (its
    // sole use, this if's cond, is folded away). So no instruction sits
    // between the arith and the `jcc` this setup yields to, except the
    // arith's own possible flag-neutral spill-store `mov` (see
    // `Ctx.store`), leaving ZF intact at the branch.
    var cc: encode.Cond = .ne;
    const test_fold: ?TestFold = if (ctx.cur_idx >= 1 and ctx.tests != null) ctx.tests.?.get(ctx.cur_insts[ctx.cur_idx - 1]) else null;
    if (test_fold) |fold| {
        try emitTestFold(allocator, ctx, fold);
        cc = condOf(func.opcode(ctx.cur_insts[ctx.cur_idx - 1]).icmp.op, false);
    } else if (ctx.cur_idx >= 1 and ctx.caps.fuse_cmp_branch and fusesIntoNextIf(func, ctx.cur_insts, ctx.cur_idx - 1)) {
        const cmp = func.opcode(ctx.cur_insts[ctx.cur_idx - 1]).icmp;
        if (bitTest(func, cmp)) |b| {
            cc = try emitBitTest(allocator, ctx, b);
        } else if (fusesArithIntoBranch(func, ctx.cur_insts, ctx.cur_idx, ctx.caps.fuse_arith_branch and ctx.caps.fuse_cmp_branch)) {
            // Emit nothing here: the arith at cur_idx-2 already left ZF =
            // (result == 0) set. `cc` below is set from `cmp.op` (eq/ne
            // only, per `fusesArithIntoBranch`), so the `jcc` this setup
            // yields to branches directly on those flags.
        } else {
            // Compare at the operand width, exactly like the unfused icmp
            // lowering. An i32 compare sets flags from the low 32 bits, so
            // a dirty upper half does not skew the result.
            try emitCompare(allocator, ctx, cmp, try ctx.use(allocator, cmp.lhs, scratch1));
        }
        if (bitTest(func, cmp) == null) cc = condOf(cmp.op, isSigned(func, cmp.lhs));
    } else {
        const cond = try ctx.use(allocator, cf.cond, scratch1);
        // Test at the condition's width, so a dirty upper half of a raw i32
        // cond is ignored.
        try ctx.put(allocator, encode.testReg(cond, cond, intBits(func, cf.cond) > 32));
    }

    // Layout selection. `then` and `else` are the two successor blocks.
    // `next` is the block emitted right after this one, or null at the last
    // block. Whichever edge targets `next` can fall through, so the code
    // elides its branch. The code checks `then` first, so a degenerate `if`
    // with then == else == next takes the then-fall-through layout. This
    // elides one branch, and both edges still reach the same block.
    const then_next = next_block != null and cf.then.target == next_block.?;
    const else_next = next_block != null and cf.@"else".target == next_block.?;

    // With no moves on either edge, branch to the final targets past empty forwarding
    // blocks, and fall through only into a block that does real work.
    if (edgeMovesEmpty(ctx, cf.then, pred) and edgeMovesEmpty(ctx, cf.@"else", pred)) {
        const t = forwardedBlock(ctx, cf.then.target);
        const e = forwardedBlock(ctx, cf.@"else".target);
        if (next_block != null and e == next_block.?) {
            try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(t));
        } else if (next_block != null and t == next_block.?) {
            try emitBranchTo(allocator, ctx, encode.jcc(encode.invertCond(cc), 0), @backingInt(e));
        } else {
            try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(t));
            try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(e));
        }
        return;
    }

    // When the edge that does not fall through carries no moves, one conditional branch
    // straight to its target replaces the `jcc` over a `jmp`.
    if (then_next and edgeMovesEmpty(ctx, cf.@"else", pred)) {
        try emitBranchTo(allocator, ctx, encode.jcc(encode.invertCond(cc), 0), @backingInt(cf.@"else".target));
        try emitMoves(allocator, ctx, cf.then, pred);
        return;
    }
    if (else_next and !then_next and edgeMovesEmpty(ctx, cf.then, pred)) {
        try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(cf.then.target));
        try emitMoves(allocator, ctx, cf.@"else", pred);
        return;
    }

    if (then_next) {
        // `then` falls through. Keep `jcc -> then_start`, emit the
        // else-moves and `jmp else` inline, then the then-moves last, and
        // fall through to `then`, eliding the trailing `jmp then`. The jcc
        // still jumps forward over the else section to then_start, so its
        // displacement is unchanged.
        const jcc_at = try emitBranch(allocator, ctx, encode.jcc(cc, 0));
        try emitMoves(allocator, ctx, cf.@"else", pred); // ELSE-moves on the else path
        try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.@"else".target));
        const then_start = ctx.code.items.len;
        try patchRel32(allocator, ctx, jcc_at, then_start);
        try emitMoves(allocator, ctx, cf.then, pred); // THEN-moves, then fall through to THEN
        return;
    }

    if (else_next) {
        // `else` falls through. The code inverts the branch, so it jumps to
        // else_start when the cond is false (the else edge), and falls
        // through to the then-moves when the cond is true. It emits the
        // then-moves and `jmp then` inline, then the else-moves last, and
        // falls through to `else`. The inverted jcc's forward displacement
        // targets else_start.
        const jcc_at = try emitBranch(allocator, ctx, encode.jcc(encode.invertCond(cc), 0));
        try emitMoves(allocator, ctx, cf.then, pred); // THEN-moves on the then (not-taken) path
        try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.then.target));
        const else_start = ctx.code.items.len;
        try patchRel32(allocator, ctx, jcc_at, else_start);
        try emitMoves(allocator, ctx, cf.@"else", pred); // ELSE-moves, then fall through to ELSE
        return;
    }

    // Neither edge is `next`, or this is the last block: emit both branches
    // as before.
    const jcc_at = try emitBranch(allocator, ctx, encode.jcc(cc, 0));
    try emitMoves(allocator, ctx, cf.@"else", pred);
    try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.@"else".target));
    const then_start = ctx.code.items.len;
    try patchRel32(allocator, ctx, jcc_at, then_start);
    try emitMoves(allocator, ctx, cf.then, pred);
    try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.then.target));
}

const min_switch_table_labels = 32;

/// A balanced compare tree over the labels 0..N-1 that one jump table can replace.
const DenseSwitch = struct { value: Value, targets: []Block, default_target: Block, bounds_check: bool };

const SwitchScan = struct {
    value: ?Value = null,
    default_target: ?Block = null,
    labels: std.ArrayList(i64) = .empty,
    targets: std.ArrayList(Block) = .empty,
    dispatch: std.ArrayList(Block) = .empty,
    /// The first numbering position of each block, matching `translateAllocationX86`.
    block_pos: []const u32,
    preds: []const u32,

    fn deinit(self: *SwitchScan, allocator: std.mem.Allocator) void {
        self.labels.deinit(allocator);
        self.targets.deinit(allocator);
        self.dispatch.deinit(allocator);
    }
};

/// Find the dense switch trees the frontend lowers a C `switch` into. The table jumps
/// straight from the root to each case, so every bypassed block and edge must emit no
/// code: no allocator actions, no edge moves, and no instruction other than its own
/// compare and label constant.
fn findDenseSwitches(allocator: std.mem.Allocator, ctx: *const Ctx, skip: []bool) Error![]?DenseSwitch {
    const func = ctx.func;
    const nblocks = func.blockCount();
    const plans = try allocator.alloc(?DenseSwitch, nblocks);
    errdefer allocator.free(plans);
    @memset(plans, null);
    if (!ctx.edge_move_driven) return plans;

    const block_pos = try allocator.alloc(u32, nblocks + 1);
    defer allocator.free(block_pos);
    const preds = try allocator.alloc(u32, nblocks);
    defer allocator.free(preds);
    @memset(preds, 0);
    block_pos[0] = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        block_pos[bi + 1] = block_pos[bi] + 2 + @as(u32, @intCast(func.blockInsts(block).len));
        for (func.blockInsts(block)) |inst| if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            preds[@backingInt(cf.then.target)] += 1;
            preds[@backingInt(cf.@"else".target)] += 1;
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| preds[@backingInt(j.target)] += 1,
            .ret => {},
        };
    }

    for (0..nblocks) |bi| {
        if (skip[bi]) continue;
        var scan: SwitchScan = .{ .block_pos = block_pos, .preds = preds };
        defer scan.deinit(allocator);
        if (!try collectSwitch(allocator, ctx, &scan, @fromBackingInt(@intCast(bi)))) continue;
        const labels = scan.labels.items;
        // A masked selector covers every table entry once the default fills the last slot,
        // so the dispatch needs no bounds check.
        const bounded = maskedUpperBound(ctx.func, scan.value.?) == @as(?u64, @intCast(labels.len));
        // A small tree of compares predicts better on Zen 4: a periodic key made the indirect
        // jump mispredict most of the time, with or without a bounds check.
        const min_labels: usize = min_switch_table_labels;
        if (labels.len < min_labels or labels.len > 4096) continue;
        const dense = for (labels, 0..) |label, i| {
            if (label != @as(i64, @intCast(i))) break false;
        } else true;
        if (!dense) continue;
        if (bounded) try scan.targets.append(allocator, scan.default_target.?);
        plans[bi] = .{
            .value = scan.value.?,
            .targets = try allocator.dupe(Block, scan.targets.items),
            .default_target = scan.default_target.?,
            .bounds_check = !bounded,
        };
        for (scan.dispatch.items[1..]) |child| skip[@backingInt(child)] = true;
    }
    return plans;
}

/// Per block, the `if` edge that is always taken, proven by walking a compare tree on a masked
/// value. The mask bounds the value to `[0, mask]`, each `le k` split narrows that range for
/// its single-predecessor children, and an `eq k` leaf whose range is `{k}` always matches.
fn decidedBranches(allocator: std.mem.Allocator, func: *const Function) Error![]?bool {
    const nblocks = func.blockCount();
    const decided = try allocator.alloc(?bool, nblocks);
    errdefer allocator.free(decided);
    @memset(decided, null);
    const preds = try allocator.alloc(u32, nblocks);
    defer allocator.free(preds);
    @memset(preds, 0);
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| if (func.opcode(inst) == .@"if") {
            preds[@backingInt(func.opcode(inst).@"if".then.target)] += 1;
            preds[@backingInt(func.opcode(inst).@"if".@"else".target)] += 1;
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| preds[@backingInt(j.target)] += 1,
            .ret => {},
        };
    }
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        const tree = treeCompare(func, block) orelse continue;
        const bound = maskedUpperBound(func, tree.cmp.lhs) orelse continue;
        if (bound > std.math.maxInt(i32)) continue;
        decideRange(func, preds, decided, block, tree.cmp.lhs, 0, @intCast(bound), 0);
    }
    return decided;
}

const TreeCompare = struct { cmp: ir.function.Compare, cf: ir.function.If, label: i64 };

/// A block ending in `icmp value, const; if`, the shape of one switch tree node.
fn treeCompare(func: *const Function, block: Block) ?TreeCompare {
    const insts = func.blockInsts(block);
    if (insts.len < 2) return null;
    const cf = switch (func.opcode(insts[insts.len - 1])) {
        .@"if" => |c| c,
        else => return null,
    };
    const cmp = switch (func.opcode(insts[insts.len - 2])) {
        .icmp => |c| c,
        else => return null,
    };
    if (func.instResult(insts[insts.len - 2]) != cf.cond) return null;
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs)) return null;
    const constant = func.definingInst(cmp.rhs) orelse return null;
    const label = switch (func.opcode(constant)) {
        .iconst => |c| c,
        else => return null,
    };
    return .{ .cmp = cmp, .cf = cf, .label = label };
}

fn decideRange(func: *const Function, preds: []const u32, decided: []?bool, block: Block, value: Value, lo: i64, hi: i64, depth: u8) void {
    if (depth > 32) return;
    const tree = treeCompare(func, block) orelse return;
    if (tree.cmp.lhs != value) return;
    const k = tree.label;
    // The value is non-negative here, so a signed and an unsigned compare agree.
    if (k < 0) return;
    const b = @backingInt(block);
    switch (tree.cmp.op) {
        .eq => {
            if (lo == k and hi == k) decided[b] = true else if (k < lo or k > hi) decided[b] = false;
        },
        .le => {
            const then_hi = @min(hi, k);
            const else_lo = @max(lo, k + 1);
            if (then_hi < lo) {
                decided[b] = false;
            } else if (else_lo > hi) {
                decided[b] = true;
            }
            const then_target = tree.cf.then.target;
            const else_target = tree.cf.@"else".target;
            if (then_hi >= lo and preds[@backingInt(then_target)] == 1)
                decideRange(func, preds, decided, then_target, value, lo, then_hi, depth + 1);
            if (else_lo <= hi and preds[@backingInt(else_target)] == 1)
                decideRange(func, preds, decided, else_target, value, else_lo, hi, depth + 1);
        },
        else => {},
    }
}

/// The upper bound that `value = x & mask` proves for a non-negative mask: an AND cannot set
/// a bit the mask lacks.
fn maskedUpperBound(func: *const Function, value: Value) ?u64 {
    const inst = func.definingInst(value) orelse return null;
    switch (func.opcode(inst)) {
        .arith_imm => |a| if (a.op == .bit_and and a.imm >= 0) return @intCast(a.imm),
        .arith => |a| if (a.op == .bit_and) for ([_]Value{ a.lhs, a.rhs }) |operand| {
            const constant_inst = func.definingInst(operand) orelse continue;
            switch (func.opcode(constant_inst)) {
                .iconst => |c| if (c >= 0) return @intCast(c),
                else => {},
            }
        },
        else => {},
    }
    return null;
}

fn blockHasActions(ctx: *const Ctx, scan: *const SwitchScan, block: Block) bool {
    const from = scan.block_pos[@backingInt(block)];
    const to = scan.block_pos[@backingInt(block) + 1];
    for (ctx.actions.items) |action| if (action.at >= from and action.at < to) return true;
    return false;
}

/// Follow empty forwarding blocks from the edge `pred -> jump.target` to the block where
/// code runs. Null when a move or action on the way would be skipped.
fn forwardedSwitchTarget(ctx: *const Ctx, scan: *const SwitchScan, pred: Block, jump: ir.function.Jump) ?Block {
    const func = ctx.func;
    if (!edgeMovesEmpty(ctx, jump, pred)) return null;
    var block = jump.target;
    for (0..func.blockCount()) |_| {
        if (func.blockInsts(block).len != 0 or func.blockParams(block).len != 0) return block;
        const term = func.terminator(block) orelse return block;
        if (term != .jump or func.blockArgs(term.jump).len != 0) return block;
        if (blockHasActions(ctx, scan, block) or !edgeMovesEmpty(ctx, term.jump, block)) return null;
        block = term.jump.target;
    }
    return null;
}

fn collectSwitch(allocator: std.mem.Allocator, ctx: *const Ctx, scan: *SwitchScan, block: Block) Error!bool {
    const func = ctx.func;
    const insts = func.blockInsts(block);
    if (insts.len < 2) return false;
    const cf = switch (func.opcode(insts[insts.len - 1])) {
        .@"if" => |c| c,
        else => return false,
    };
    const cmp = switch (func.opcode(insts[insts.len - 2])) {
        .icmp => |c| c,
        else => return false,
    };
    if (func.instResult(insts[insts.len - 2]) != cf.cond) return false;
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs)) return false;
    const constant_inst = func.definingInst(cmp.rhs) orelse return false;
    const label = switch (func.opcode(constant_inst)) {
        .iconst => |c| c,
        else => return false,
    };
    if (func.blockArgs(cf.then).len != 0 or func.blockArgs(cf.@"else").len != 0) return false;
    if (scan.value) |seen| {
        if (seen != cmp.lhs) return false;
    } else scan.value = cmp.lhs;

    if (scan.dispatch.items.len != 0) {
        if (scan.preds[@backingInt(block)] != 1 or blockHasActions(ctx, scan, block)) return false;
        if (countUses(func, cf.cond) != 1) return false;
        for (insts[0 .. insts.len - 2]) |inst| {
            if (inst != constant_inst or countUses(func, cmp.rhs) != 1) return false;
        }
    }
    try scan.dispatch.append(allocator, block);
    if (!edgeMovesEmpty(ctx, cf.then, block) or !edgeMovesEmpty(ctx, cf.@"else", block)) return false;

    switch (cmp.op) {
        .eq => {
            const fallback = forwardedSwitchTarget(ctx, scan, block, cf.@"else") orelse return false;
            if (scan.default_target) |seen| {
                if (seen != fallback) return false;
            } else scan.default_target = fallback;
            try scan.labels.append(allocator, label);
            try scan.targets.append(allocator, cf.then.target);
            return true;
        },
        .le => return try collectSwitch(allocator, ctx, scan, cf.then.target) and
            try collectSwitch(allocator, ctx, scan, cf.@"else".target),
        else => return false,
    }
}

/// Bounds check, then an indirect jump through a table of rel32 entries:
/// `cmp idx, N-1; ja default; lea r11, [table]; movsxd r10, [r11 + idx*4]; add r10, r11; jmp r10`.
fn emitDenseSwitch(allocator: std.mem.Allocator, ctx: *Ctx, plan: DenseSwitch) Error!void {
    const w64 = intBits(ctx.func, plan.value) > 32;
    const index = try ctx.use(allocator, plan.value, scratch1);
    if (plan.bounds_check) {
        try ctx.put(allocator, encode.aluImm(7, index, @intCast(plan.targets.len - 1), w64));
        try emitBranchTo(allocator, ctx, encode.jcc(.a, 0), @backingInt(plan.default_target));
    }
    // The index must be a clean 64-bit offset. Every 32-bit x86 ALU form zero-extends its
    // result, so only other producers need the zero-extending 32-bit move.
    const clean = w64 or if (ctx.func.definingInst(plan.value)) |def| switch (ctx.func.opcode(def)) {
        .arith, .arith_imm => true,
        else => false,
    } else false;
    const offset = if (clean) index else blk: {
        try ctx.put(allocator, encode.movReg32(scratch1, index));
        break :blk scratch1;
    };
    const lea_at = ctx.code.items.len;
    try ctx.put(allocator, encode.leaRipRel(scratch2, 0));
    try ctx.put(allocator, encode.movsxdIndexed4(scratch1, scratch2, offset));
    try ctx.put(allocator, encode.add(scratch1, scratch2, true));
    try ctx.put(allocator, encode.jmpReg(scratch1));
    const table_at = ctx.code.items.len;
    const lea_end = lea_at + 7;
    try patchLocal(allocator, ctx, lea_end - 4, table_at, false);
    for (plan.targets) |target| {
        try ctx.fixups.append(allocator, .{ .at = ctx.code.items.len, .target = @backingInt(target), .table = table_at });
        try ctx.code.appendSlice(allocator, &.{ 0, 0, 0, 0 });
    }
}

/// Follow blocks that start with an unconditional `jmp` to another block, so a branch lands on
/// the final target. `jump_at` maps a fixup's displacement offset to its target block.
fn threadedTarget(code: []const u8, block_start: []const usize, jump_at: *const std.AutoHashMapUnmanaged(usize, u32), target: u32) u32 {
    var t = target;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        const s = block_start[t];
        if (s >= code.len or code[s] != 0xE9) break;
        const next = jump_at.get(s + 1) orelse break;
        if (next == t) break;
        t = next;
    }
    return t;
}

/// Whether `from` has an edge to `to`.
fn reaches(func: *const Function, from: Block, to: Block) bool {
    for (func.blockInsts(from)) |inst| if (func.opcode(inst) == .@"if") {
        const cf = func.opcode(inst).@"if";
        if (cf.then.target == to or cf.@"else".target == to) return true;
    };
    if (func.terminator(from)) |term| switch (term) {
        .jump => |j| return j.target == to,
        .ret => {},
    };
    return false;
}

/// Split critical edges, then put each new forwarding block next to the block it leaves or enters.
/// Appended at the end, a forwarding block on a loop back edge would sit outside the loop in
/// the allocator's numbering, and the values live across the loop would be stored and
/// reloaded on every iteration.
fn splitCriticalEdgesInPlace(allocator: std.mem.Allocator, func: *Function) Error!void {
    const original = func.blockCount();
    try ir.critical_edge.splitCriticalEdges(allocator, func);
    const total = func.blockCount();
    if (total == original) return;
    for (func.attributeEntries()) |entry| if (entry.target == .block) return;

    const owner = try allocator.alloc(u32, total - original);
    defer allocator.free(owner);
    for (0..original) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            for ([_]Block{ cf.then.target, cf.@"else".target }) |target| {
                const t = @backingInt(target);
                if (t >= original) owner[t - original] = @intCast(bi);
            }
        };
    }
    // A forward edge block goes right before its target when nothing falls into that target, so
    // it needs no jump and the block it leaves can fall through to its other successor.
    const before = try allocator.alloc(?u32, total - original);
    defer allocator.free(before);
    for (before, 0..) |*slot, k| {
        slot.* = null;
        const t = @backingInt(func.terminator(@fromBackingInt(@intCast(original + k))).?.jump.target);
        if (t <= owner[k] or t >= original) continue;
        if (!reaches(func, @fromBackingInt(@intCast(t - 1)), @fromBackingInt(@intCast(t)))) slot.* = t;
    }
    for (before, 0..) |slot, k| {
        const t = slot orelse continue;
        for (owner, 0..) |pred, j| if (pred == t - 1 and before[j] == null) {
            const jt = @backingInt(func.terminator(@fromBackingInt(@intCast(original + j))).?.jump.target);
            if (jt == t) before[k] = null;
        };
    }
    const order = try allocator.alloc(Block, total);
    defer allocator.free(order);
    var n: usize = 0;
    for (0..original) |bi| {
        for (before, 0..) |slot, k| if (slot == @as(u32, @intCast(bi))) {
            order[n] = @fromBackingInt(@intCast(original + k));
            n += 1;
        };
        order[n] = @fromBackingInt(@intCast(bi));
        n += 1;
        for (owner, 0..) |pred, k| if (pred == bi and before[k] == null) {
            order[n] = @fromBackingInt(@intCast(original + k));
            n += 1;
        };
    }
    std.debug.assert(n == total);
    try func.reorderBlocks(allocator, order);
}

/// The headers that a back edge lands on. For a header that `emitHeaderTest` repeats at the
/// latch, that is also the header's successor inside the loop. A backward jump to a block that
/// does not dominate the jump is not a loop and gets no padding.
fn loopTops(allocator: std.mem.Allocator, ctx: *const Ctx) Error![]bool {
    const func = ctx.func;
    const nblocks = func.blockCount();
    const tops = try allocator.alloc(bool, nblocks);
    @memset(tops, false);
    if (ctx.caps.fetch_align <= 1) return tops;
    var doms = try vopt.dominators.compute(allocator, func);
    defer doms.deinit(allocator);
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        var succs: [3]?Block = .{ null, null, null };
        for (func.blockInsts(block)) |inst| if (func.opcode(inst) == .@"if") {
            succs[0] = func.opcode(inst).@"if".then.target;
            succs[1] = func.opcode(inst).@"if".@"else".target;
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| succs[2] = j.target,
            .ret => {},
        };
        for (succs) |maybe| {
            const target = maybe orelse continue;
            const header = forwardedBlock(ctx, target);
            const h = @backingInt(header);
            if (h > bi) continue;
            if (!doms.dominates(@backingInt(target), bi)) continue;
            tops[h] = true;
            const insts = func.blockInsts(header);
            if (insts.len == 0) continue;
            const cf = switch (func.opcode(insts[insts.len - 1])) {
                .@"if" => |c| c,
                else => continue,
            };
            for ([_]Block{ cf.then.target, cf.@"else".target }) |next| {
                const inside = @backingInt(forwardedBlock(ctx, next));
                if (inside > h and inside <= bi) tops[inside] = true;
            }
        }
    }
    return tops;
}

const nops = [_][]const u8{
    &.{0x90},
    &.{ 0x66, 0x90 },
    &.{ 0x0F, 0x1F, 0x00 },
    &.{ 0x0F, 0x1F, 0x40, 0x00 },
    &.{ 0x0F, 0x1F, 0x44, 0x00, 0x00 },
    &.{ 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00 },
    &.{ 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00 },
    &.{ 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
    &.{ 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
};

fn writeNops(out: []u8) void {
    var at: usize = 0;
    while (at < out.len) {
        const chunk = @min(out.len - at, nops.len);
        @memcpy(out[at..][0..chunk], nops[chunk - 1]);
        at += chunk;
    }
}

/// Pad with multi-byte NOPs to the next `alignment` boundary.
fn padTo(allocator: std.mem.Allocator, ctx: *Ctx, alignment: u16) Error!void {
    if (alignment <= 1) return;
    var pad = (alignment - ctx.code.items.len % alignment) % alignment;
    if (pad != 0) try ctx.pads.append(allocator, .{ .at = ctx.code.items.len, .len = pad, .alignment = alignment });
    while (pad > 0) {
        const chunk = @min(pad, nops.len);
        try ctx.code.appendSlice(allocator, nops[chunk - 1]);
        pad -= chunk;
    }
}

/// On a back edge to a header that only compares and branches, repeat that test here and
/// branch straight to the header's successors. This turns a top-tested loop into a
/// bottom-tested one. The back-edge moves already put every value in its header location.
fn emitHeaderTest(allocator: std.mem.Allocator, ctx: *Ctx, header: Block, next_block: ?Block) Error!bool {
    const func = ctx.func;
    if (ctx.block_pos.len == 0) return false;
    const h = @backingInt(header);
    if (ctx.block_busy[h] or ctx.dense_root[h]) return false;
    const insts = func.blockInsts(header);
    // A few plain instructions may come before the compare, for example the load a search loop
    // tests. The header holds no allocator actions, so each one runs again exactly as it does
    // in the header.
    if (insts.len < 2 or insts.len > 6) return false;
    const n = insts.len;
    for (insts[0 .. n - 2]) |inst| switch (func.opcode(inst)) {
        .iconst, .arith, .arith_imm, .convert => {},
        .load => |l| if (l.@"volatile" or l.mask != null) return false,
        else => return false,
    };
    const cmp = switch (func.opcode(insts[n - 2])) {
        .icmp => |c| c,
        else => return false,
    };
    const cf = switch (func.opcode(insts[n - 1])) {
        .@"if" => |c| c,
        else => return false,
    };
    const cond = func.instResult(insts[n - 2]) orelse return false;
    if (cf.cond != cond or countUses(func, cond) != 1) return false;
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs)) return false;
    const then_empty = edgeMovesEmpty(ctx, cf.then, header);
    const else_empty = edgeMovesEmpty(ctx, cf.@"else", header);
    if (!then_empty and !else_empty) return false;

    const saved_pos = ctx.pos;
    const saved_insts = ctx.cur_insts;
    const saved_idx = ctx.cur_idx;
    defer {
        ctx.pos = saved_pos;
        ctx.cur_insts = saved_insts;
        ctx.cur_idx = saved_idx;
    }
    for (insts[0 .. n - 2], 0..) |inst, index| {
        ctx.pos = ctx.block_pos[h] + 1 + @as(u32, @intCast(index));
        ctx.cur_insts = insts;
        ctx.cur_idx = index;
        try lowerInst(allocator, ctx, inst);
    }
    // Read the operands where the header's branch reads them.
    ctx.pos = ctx.block_pos[h] + @as(u32, @intCast(n));
    ctx.cur_insts = insts;
    ctx.cur_idx = n - 1;
    const test_fold: ?TestFold = if (ctx.tests) |tests| tests.get(insts[n - 2]) else null;
    const cc = if (test_fold) |fold| cc: {
        try emitTestFold(allocator, ctx, fold);
        break :cc condOf(cmp.op, false);
    } else if (bitTest(func, cmp)) |b| try emitBitTest(allocator, ctx, b) else cc: {
        try emitCompare(allocator, ctx, cmp, try ctx.use(allocator, cmp.lhs, scratch1));
        break :cc condOf(cmp.op, isSigned(func, cmp.lhs));
    };
    const t = forwardedBlock(ctx, cf.then.target);
    const e = forwardedBlock(ctx, cf.@"else".target);
    // One edge may carry moves, such as reloads on the loop exit. Branch on the clean edge
    // and run the moves on the way out of the other.
    if (!else_empty) {
        try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(t));
        try emitMoves(allocator, ctx, cf.@"else", header);
        if (next_block == null or forwardedBlock(ctx, cf.@"else".target) != next_block.?) try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.@"else".target));
        return true;
    }
    if (!then_empty) {
        try emitBranchTo(allocator, ctx, encode.jcc(encode.invertCond(cc), 0), @backingInt(e));
        try emitMoves(allocator, ctx, cf.then, header);
        if (next_block == null or forwardedBlock(ctx, cf.then.target) != next_block.?) try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(cf.then.target));
        return true;
    }
    if (next_block != null and e == next_block.?) {
        try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(t));
    } else if (next_block != null and t == next_block.?) {
        try emitBranchTo(allocator, ctx, encode.jcc(encode.invertCond(cc), 0), @backingInt(e));
    } else {
        try emitBranchTo(allocator, ctx, encode.jcc(cc, 0), @backingInt(t));
        try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(e));
    }
    return true;
}

/// The next block that emits code, or null when it starts the cold part and `bi` is hot, since
/// the cold part moves to another section.
fn nextInPart(ctx: *const Ctx, skip: []const bool, bi: usize) ?Block {
    const next = nextEmitted(skip, bi) orelse return null;
    if (ctx.cold_block) |cold| {
        if (bi < cold and @backingInt(next) >= cold) return null;
    }
    return next;
}

/// The first block of the run of rarely run blocks that ends the layout, or null when there is
/// none to split off.
fn coldTail(allocator: std.mem.Allocator, func: *const Function, skip: []const bool) ?usize {
    const cold = vopt.blocklayout.coldSet(allocator, func) catch return null;
    defer allocator.free(cold);
    const n = func.blockCount();
    var start = n;
    while (start > 1) : (start -= 1) {
        const b = start - 1;
        if (!cold[b] and !skip[b] and !emptyBlock(func, b)) break;
    }
    while (start < n and (skip[start] or emptyBlock(func, start))) start += 1;
    return if (start < n) start else null;
}

fn emptyBlock(func: *const Function, b: usize) bool {
    const block: Block = @fromBackingInt(@intCast(b));
    return func.blockInsts(block).len == 0 and func.terminator(block) == null;
}

/// Split the finished code at `cut` into its hot and cold parts. A branch across the cut and each
/// relocation in the cold part move to relocations of the part they live in.
fn splitCold(allocator: std.mem.Allocator, ctx: *Ctx, cut: usize) Error!Compiled {
    const code = ctx.code.items;
    var hot_relocs: std.ArrayList(Reloc) = .empty;
    errdefer hot_relocs.deinit(allocator);
    var cold_relocs: std.ArrayList(Reloc) = .empty;
    errdefer cold_relocs.deinit(allocator);
    for (ctx.relocs.items) |r| {
        if (r.offset < cut) {
            try hot_relocs.append(allocator, r);
        } else {
            var moved = r;
            moved.offset -= cut;
            try cold_relocs.append(allocator, moved);
        }
    }
    for (ctx.crossings.items) |c| {
        @memset(code[c.at..][0..4], 0);
        if (c.at < cut) {
            try hot_relocs.append(allocator, .{ .offset = c.at, .symbol = "", .kind = .to_cold, .addend = @intCast(c.target - cut) });
        } else {
            try cold_relocs.append(allocator, .{ .offset = c.at - cut, .symbol = "", .kind = .to_hot, .addend = @intCast(c.target) });
        }
    }
    var lines: std.ArrayList(LineEntry) = .empty;
    errdefer lines.deinit(allocator);
    for (ctx.lines.items) |l| if (l.offset < cut) try lines.append(allocator, l);
    const hot = try allocator.dupe(u8, code[0..cut]);
    errdefer allocator.free(hot);
    const cold = try allocator.dupe(u8, code[cut..]);
    errdefer allocator.free(cold);
    return .{
        .code = hot,
        .relocs = try hot_relocs.toOwnedSlice(allocator),
        .lines = try lines.toOwnedSlice(allocator),
        .cold = cold,
        .cold_relocs = try cold_relocs.toOwnedSlice(allocator),
    };
}

/// The next block after `bi` that emits code, which is where execution falls through.
fn nextEmitted(skip: []const bool, bi: usize) ?Block {
    var next = bi + 1;
    while (next < skip.len and skip[next]) next += 1;
    return if (next < skip.len) @fromBackingInt(@intCast(next)) else null;
}

/// Follow blocks that only jump on, with no instructions, moves, or allocator actions.
fn forwardedBlock(ctx: *const Ctx, start: Block) Block {
    const func = ctx.func;
    if (ctx.block_pos.len == 0) return start;
    var block = start;
    for (0..8) |_| {
        if (func.blockInsts(block).len != 0 or func.blockParams(block).len != 0) return block;
        const term = func.terminator(block) orelse return block;
        // Edge arguments already in their parameter locations emit no moves.
        if (term != .jump) return block;
        if (!edgeMovesEmpty(ctx, term.jump, block) or ctx.block_busy[@backingInt(block)]) return block;
        block = term.jump.target;
    }
    return block;
}

/// Whether the edge `pred -> jump.target` emits no code.
fn edgeMovesEmpty(ctx: *const Ctx, jump: ir.function.Jump, pred: Block) bool {
    if (!ctx.edge_move_driven) return ctx.func.blockArgs(jump).len == 0;
    const set = findEdgeMovesX86(ctx, pred, jump.target) orelse return true;
    for (set.moves) |m| switch (m.src) {
        .reg => |s| switch (m.dst) {
            .reg => |d| if (s != d) return false,
            .slot => return false,
        },
        .slot => return false,
    };
    return true;
}

fn emitJump(allocator: std.mem.Allocator, ctx: *Ctx, jump: ir.function.Jump, pred: Block, next_block: ?Block) Error!void {
    // The block-param edge-moves always run. A jump to the block emitted
    // immediately after this one falls through, so the code elides the
    // `jmp` and its fixup.
    try emitMoves(allocator, ctx, jump, pred);
    if (next_block != null and forwardedBlock(ctx, jump.target) == next_block.?) return;
    if (@backingInt(jump.target) <= @backingInt(pred) and try emitHeaderTest(allocator, ctx, jump.target, next_block)) return;
    try emitBranchTo(allocator, ctx, encode.jmp(0), @backingInt(jump.target));
}

fn emitBranch(allocator: std.mem.Allocator, ctx: *Ctx, inst: encode.Inst) Error!usize {
    const at = ctx.code.items.len + inst.len - 4;
    try ctx.put(allocator, inst);
    return at;
}

fn emitBranchTo(allocator: std.mem.Allocator, ctx: *Ctx, inst: encode.Inst, target: u32) Error!void {
    const at = try emitBranch(allocator, ctx, inst);
    try ctx.fixups.append(allocator, .{ .at = at, .target = target });
}

const Move = struct { src: Reg, dst: Reg };
const XmmMove = struct { src: Xmm, dst: Xmm, wide: bool };

/// Edge moves into the target block's parameter locations, for both gpr and
/// xmm parameters. Register-to-register moves go through a parallel move,
/// per class. Spilled args and params are reloaded or stored via the
/// scratch register around the parallel move, so register sources are read
/// before they are overwritten.
fn emitMoves(allocator: std.mem.Allocator, ctx: *Ctx, jump: ir.function.Jump, pred: Block) Error!void {
    // Shared Wimmer path: the allocator already resolved this edge into an
    // ordered parallel-move sequence (params, live-through values, spills,
    // and cycles broken through the class scratch). So the code replays it
    // op by op and derives nothing. `edge_move_driven` is false for the
    // default path, so the derivation below runs unchanged there.
    if (ctx.edge_move_driven) {
        try emitEdgeMovesX86(allocator, ctx, pred, jump.target);
        return;
    }
    const func = ctx.func;
    const args = func.blockArgs(jump);
    const params = func.blockParams(jump.target);
    if (args.len != params.len) return error.Unsupported;

    var moves: std.ArrayList(Move) = .empty;
    defer moves.deinit(allocator);
    var xmm_moves: std.ArrayList(XmmMove) = .empty;
    defer xmm_moves.deinit(allocator);
    // First: stores into spilled parameters read their register sources now.
    for (args, params) |arg, param| {
        switch (ctx.loc(param)) {
            .spill => |slot| {
                const src = try ctx.use(allocator, arg, scratch1);
                try ctx.put(allocator, encode.movToStack(slotDisp(slot), src));
            },
            .xmm_spill => |slot| {
                const src = try ctx.useXmm(allocator, arg, xmm_scratch);
                const disp = ctx.xmmDisp(slot);
                try ctx.put(allocator, if (isWide(func, param)) encode.vmovupsStore(disp, src) else encode.movupsStore(disp, src));
            },
            .reg => |dst| switch (ctx.loc(arg)) {
                .reg => |src| if (src != dst) try moves.append(allocator, .{ .src = src, .dst = dst }),
                .spill => {}, // reloaded after the parallel move
                .xmm, .xmm_spill => unreachable,
            },
            .xmm => |dst| switch (ctx.loc(arg)) {
                .xmm => |src| if (src != dst) try xmm_moves.append(allocator, .{ .src = src, .dst = dst, .wide = isWide(func, param) }),
                .xmm_spill => {}, // reloaded after the parallel move
                .reg, .spill => unreachable,
            },
        }
    }
    try parallelMove(allocator, ctx, &moves);
    try parallelMoveXmm(allocator, ctx, &xmm_moves);
    // Then: reloads of spilled arguments into register parameters.
    for (args, params) |arg, param| {
        switch (ctx.loc(param)) {
            .reg => |dst| if (ctx.loc(arg) == .spill) try ctx.put(allocator, encode.movFromStack(dst, slotDisp(ctx.loc(arg).spill))),
            .xmm => |dst| if (ctx.loc(arg) == .xmm_spill) {
                const disp = ctx.xmmDisp(ctx.loc(arg).xmm_spill);
                try ctx.put(allocator, if (isWide(func, param)) encode.vmovupsLoad(dst, disp) else encode.movupsLoad(dst, disp));
            },
            else => {},
        }
    }
}

/// The precomputed edge-move set for `pred -> succ`, or null when the edge needs no shuffle.
fn findEdgeMovesX86(ctx: *const Ctx, pred: Block, succ: Block) ?*const EdgeMoveSet {
    for (ctx.edge_moves) |*set| {
        if (set.pred == pred and set.succ == succ) return set;
    }
    return null;
}

/// Replay the precomputed, already-ordered edge moves for `pred -> succ`,
/// op by op, on the Wimmer path. The shared allocator resolved the parallel
/// move (it reads sources before it overwrites them, breaks cycles, and
/// routes any slot-to-slot shuffle through the class scratch), so each move
/// is a primitive reg or slot op.
fn emitEdgeMovesX86(allocator: std.mem.Allocator, ctx: *Ctx, pred: Block, succ: Block) Error!void {
    const set = findEdgeMovesX86(ctx, pred, succ) orelse return;
    for (set.moves) |m| try emitOneEdgeMoveX86(allocator, ctx, m);
}

/// Emit one ordered edge move. Class 0 (gpr): reg-to-reg `mov`, skipped when
/// equal, reg-to-slot store, slot-to-reg reload (8-byte slots at
/// `slotDisp`). Class 1 (xmm): the analogues through movups (128-bit,
/// lossless for a scalar float or a 128-bit vector, or a 32-byte slot's low
/// 16 bytes) or vmovups (256-bit ymm, selected by `m.wide`) at `xmmDisp`.
/// Both xmm forms are unaligned moves, so no aligned spill slot is needed. A
/// slot-to-slot op never appears, since the shared ordering expanded it
/// through the class scratch, so it is unreachable.
fn emitOneEdgeMoveX86(allocator: std.mem.Allocator, ctx: *Ctx, m: EdgeMove) Error!void {
    switch (m.class) {
        0 => switch (m.src) {
            .reg => |si| {
                const sr: Reg = @fromBackingInt(@intCast(@as(u4, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dr: Reg = @fromBackingInt(@intCast(@as(u4, @intCast(di))));
                        if (sr != dr) try ctx.put(allocator, encode.movReg(dr, sr));
                    },
                    .slot => |ds| try ctx.put(allocator, encode.movToStack(slotDisp(ds), sr)),
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| try ctx.put(allocator, encode.movFromStack(@fromBackingInt(@intCast(@as(u4, @intCast(di)))), slotDisp(ss))),
                .slot => unreachable, // slot->slot was expanded through the class scratch
            },
        },
        1 => switch (m.src) {
            .reg => |si| {
                const sx: Xmm = @fromBackingInt(@intCast(@as(u4, @intCast(si))));
                switch (m.dst) {
                    .reg => |di| {
                        const dx: Xmm = @fromBackingInt(@intCast(@as(u4, @intCast(di))));
                        if (sx != dx) try ctx.put(allocator, if (m.wide) encode.vmovupsRR(dx, sx) else encode.movupsRR(dx, sx));
                    },
                    .slot => |ds| try ctx.put(allocator, if (m.wide) encode.vmovupsStore(ctx.xmmDisp(ds), sx) else encode.movupsStore(ctx.xmmDisp(ds), sx)),
                }
            },
            .slot => |ss| switch (m.dst) {
                .reg => |di| try ctx.put(allocator, if (m.wide) encode.vmovupsLoad(@fromBackingInt(@intCast(@as(u4, @intCast(di)))), ctx.xmmDisp(ss)) else encode.movupsLoad(@fromBackingInt(@intCast(@as(u4, @intCast(di)))), ctx.xmmDisp(ss))),
                .slot => unreachable,
            },
        },
        else => unreachable, // only gpr (0) and xmm (1) classes exist
    }
}

fn parallelMove(allocator: std.mem.Allocator, ctx: *Ctx, moves: *std.ArrayList(Move)) Error!void {
    while (moves.items.len > 0) {
        var emitted = false;
        for (moves.items, 0..) |m, i| {
            var blocked = false;
            for (moves.items, 0..) |o, j| if (i != j and o.src == m.dst) {
                blocked = true;
            };
            if (!blocked) {
                try ctx.put(allocator, encode.movReg(m.dst, m.src));
                _ = moves.swapRemove(i);
                emitted = true;
                break;
            }
        }
        if (!emitted) {
            const dst0 = moves.items[0].dst;
            try ctx.put(allocator, encode.movReg(move_scratch, dst0));
            for (moves.items) |*m| if (m.src == dst0) {
                m.src = move_scratch;
            };
        }
    }
}

/// The xmm counterpart of parallelMove. A 256-bit (AVX) move copies the
/// whole ymm with vmovups. A 128-bit move uses movups, which also covers a
/// scalar float, double, or `<4 x f32>` without truncation. The cycle break
/// saves through xmm_scratch at 256 bits whenever any move in the batch is
/// wide, so a wide register parked in the scratch keeps all its lanes.
fn parallelMoveXmm(allocator: std.mem.Allocator, ctx: *Ctx, moves: *std.ArrayList(XmmMove)) Error!void {
    var any_wide = false;
    for (moves.items) |m| {
        if (m.wide) any_wide = true;
    }
    while (moves.items.len > 0) {
        var emitted = false;
        for (moves.items, 0..) |m, i| {
            var blocked = false;
            for (moves.items, 0..) |o, j| if (i != j and o.src == m.dst) {
                blocked = true;
            };
            if (!blocked) {
                try ctx.put(allocator, if (m.wide) encode.vmovupsRR(m.dst, m.src) else encode.movupsRR(m.dst, m.src));
                _ = moves.swapRemove(i);
                emitted = true;
                break;
            }
        }
        if (!emitted) {
            const dst0 = moves.items[0].dst;
            try ctx.put(allocator, if (any_wide) encode.vmovupsRR(xmm_scratch, dst0) else encode.movupsRR(xmm_scratch, dst0));
            for (moves.items) |*m| if (m.src == dst0) {
                m.src = xmm_scratch;
            };
        }
    }
}

fn binary(op: ir.function.BinOp, dst: Reg, src: Reg, w: bool) Error!encode.Inst {
    return switch (op) {
        .add => encode.add(dst, src, w),
        .sub => encode.sub(dst, src, w),
        .mul => encode.imul(dst, src, w),
        .bit_and => encode.andr(dst, src, w),
        .bit_or => encode.orr(dst, src, w),
        .bit_xor => encode.xorr(dst, src, w),
        .div, .rem, .shl, .shr, .mulh => error.Unsupported,
    };
}

fn aluDigit(op: ir.function.BinOp) u3 {
    return switch (op) {
        .add => 0,
        .bit_or => 1,
        .bit_and => 4,
        .sub => 5,
        .bit_xor => 6,
        else => unreachable,
    };
}

fn shiftDigit(op: ir.function.BinOp, signed: bool) u3 {
    return switch (op) {
        .shl => 4,
        .shr => if (signed) 7 else 5,
        else => unreachable,
    };
}

fn condOf(op: ir.function.CmpOp, signed: bool) encode.Cond {
    return switch (op) {
        .eq => .e,
        .ne => .ne,
        .lt => if (signed) .l else .b,
        .le => if (signed) .le else .be,
        .gt => if (signed) .g else .a,
        .ge => if (signed) .ge else .ae,
    };
}

/// Emit `result = value`, a register move plus a spill store if needed.
/// This is one arm of a select. It touches only `result` and `value`, so it
/// stays correct when those share a register.
fn selectInto(allocator: std.mem.Allocator, ctx: *Ctx, result: Value, value: Value) Error!void {
    const func = ctx.func;
    if (isXmm(func, result)) {
        const rv = try ctx.useXmm(allocator, value, xmm_op0);
        const rd = try ctx.dstXmm(result, xmm_scratch);
        if (rd != rv) try ctx.put(allocator, encode.movupsRR(rd, rv));
        try ctx.storeXmm(allocator, result, rd);
    } else {
        const rv = try ctx.use(allocator, value, scratch2);
        const rd = ctx.dst(result, scratch1);
        if (rd != rv) try ctx.put(allocator, encode.movReg(rd, rv));
        try ctx.store(allocator, result, rd);
    }
}

fn isSigned(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |i| i.signedness == .signed,
        else => true,
    };
}

fn vectorSigned(func: *const Function, value: Value) bool {
    const vector = switch (func.types.type_kind(func.valueType(value))) {
        .vector => |vector| vector,
        else => return false,
    };
    return switch (func.types.type_kind(vector.elem)) {
        .int => |int| int.signedness == .signed,
        else => false,
    };
}

/// The imm32 form of an integer constant operand at the given width. A 32-bit op reads only
/// the low 32 bits, so an unsigned 32-bit constant fits too. A 64-bit op sign-extends imm32.
fn foldedImm(func: *const Function, operand: Value, w64: bool) ?i32 {
    const inst = func.definingInst(operand) orelse return null;
    const value = switch (func.opcode(inst)) {
        .iconst => |c| c,
        else => return null,
    };
    if (func.types.type_kind(func.valueType(operand)) != .int) return null;
    if (std.math.cast(i32, value)) |imm| return imm;
    if (!w64 and value >= 0 and value <= std.math.maxInt(u32)) return @bitCast(@as(u32, @intCast(value)));
    return null;
}

/// The shift count when a gpr shift reads a constant in range.
fn foldedShift(func: *const Function, arith: ir.function.Arith, result: Value) ?u8 {
    if (arith.op != .shl and arith.op != .shr) return null;
    const bits = intBits(func, result);
    const imm = foldedImm(func, arith.rhs, bits > 32) orelse return null;
    if (imm < 0 or imm >= @as(i32, @intCast(@min(bits, 64)))) return null;
    return @intCast(imm);
}

const AluImm = struct { reg: Value, imm: i32 };

/// The register operand and immediate when a gpr add, sub, and, or, xor, or mul reads a
/// constant. A commutative op may have the constant on either side.
fn foldedAluImm(func: *const Function, arith: ir.function.Arith, result: Value) ?AluImm {
    const w64 = intBits(func, result) > 32;
    switch (arith.op) {
        .add, .sub, .bit_and, .bit_or, .bit_xor, .mul => {},
        else => return null,
    }
    if (foldedImm(func, arith.rhs, w64)) |imm| return .{ .reg = arith.lhs, .imm = imm };
    if (arith.op == .sub) return null;
    if (foldedImm(func, arith.lhs, w64)) |imm| return .{ .reg = arith.rhs, .imm = imm };
    return null;
}

const InstPosition = struct { insts: []const ir.function.Inst, index: usize };

fn instPosition(func: *const Function, inst: ir.function.Inst) ?InstPosition {
    for (0..func.blockCount()) |bi| {
        const insts = func.blockInsts(@fromBackingInt(@intCast(bi)));
        if (std.mem.indexOfScalar(ir.function.Inst, insts, inst)) |index| return .{ .insts = insts, .index = index };
    }
    return null;
}

/// Whether the integer `icmp` at `insts[idx]` is the sole condition of a gpr `select` right
/// after it. The select then emits the compare and a `cmovcc`, and the icmp emits nothing.
fn fusesIntoNextSelect(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const cmp = switch (func.opcode(insts[idx])) {
        .icmp => |c| c,
        else => return false,
    };
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs) or bitTest(func, cmp) != null) return false;
    if (idx + 1 >= insts.len) return false;
    const sel = switch (func.opcode(insts[idx + 1])) {
        .select => |s| s,
        else => return false,
    };
    const result = func.instResult(insts[idx]) orelse return false;
    const sel_result = func.instResult(insts[idx + 1]) orelse return false;
    if (sel.cond != result or sel.then == result or sel.@"else" == result) return false;
    if (isXmm(func, sel_result)) return false;
    return countUses(func, result) == 1;
}

/// An op whose only effect is its result: no trap, no flags a later branch reads.
fn pureOp(op: ir.function.BinOp) bool {
    return switch (op) {
        .add, .sub, .shl, .shr, .bit_and, .bit_or, .bit_xor, .mul => true,
        .div, .rem, .mulh => false,
    };
}

const Sib = struct { base: Value, index: Value, scale: u2, disp: i32 = 0 };

/// The `[base + index * scale]` form of a load or store pointer `base + (index << k)` or
/// `base + index`. It applies only when every use of the pointer is such an access, so the
/// add and shift that build it become dead.
fn sibAddress(func: *const Function, inst: ir.function.Inst) ?Sib {
    const ptr = switch (func.opcode(inst)) {
        .load => |l| blk: {
            const result = func.instResult(inst) orelse return null;
            if (isHalf(func, result) or isWide(func, result)) return null;
            break :blk l.ptr;
        },
        .store => |s| blk: {
            if (isHalf(func, s.value) or isWide(func, s.value) or s.value == s.ptr) return null;
            break :blk s.ptr;
        },
        else => return null,
    };
    const def = func.definingInst(ptr) orelse return null;
    const add = switch (func.opcode(def)) {
        .arith => |a| if (a.op == .add) a else return null,
        else => return null,
    };
    if (isXmm(func, add.lhs) or isXmm(func, add.rhs)) return null;
    var sib: Sib = .{ .base = add.lhs, .index = add.rhs, .scale = 0 };
    for ([_][2]Value{ .{ add.lhs, add.rhs }, .{ add.rhs, add.lhs } }) |pair| {
        const shl_inst = func.definingInst(pair[1]) orelse continue;
        switch (func.opcode(shl_inst)) {
            .arith_imm => |s| if (s.op == .shl and s.imm >= 1 and s.imm <= 3) {
                sib = .{ .base = pair[0], .index = s.lhs, .scale = @intCast(s.imm) };
                break;
            },
            else => {},
        }
    }
    if (intBits(func, sib.index) != 64) return null;
    if (!onlyAddressUses(func, ptr)) return null;
    // A 32-bit op already cleared the upper half, so a zero extension of its result is the
    // same register.
    if (func.definingInst(sib.index)) |index_def| switch (func.opcode(index_def)) {
        .convert => |c| if (zeroExtendedIn64(func, c.value)) {
            sib.index = c.value;
        },
        else => {},
    };
    // A base built as `inner + imm` for this access alone goes in the displacement instead.
    if (func.definingInst(sib.base)) |base_def| switch (func.opcode(base_def)) {
        .arith_imm => |b| if (b.op == .add and @abs(b.imm) <= 1 << 30 and countUses(func, sib.base) == 1) {
            sib.disp = @intCast(b.imm);
            sib.base = b.lhs;
        },
        else => {},
    };
    return sib;
}

fn onlyAddressUses(func: *const Function, ptr: Value) bool {
    var address_uses: usize = 0;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .load => |l| if (l.ptr == ptr) {
                address_uses += 1;
            },
            .store => |s| if (s.ptr == ptr and s.value != ptr) {
                address_uses += 1;
            },
            else => {},
        };
    }
    return address_uses == countUses(func, ptr);
}

fn emitIndexedLoad(allocator: std.mem.Allocator, ctx: *Ctx, inst: ir.function.Inst, sib: Sib, result: Value) Error!void {
    const func = ctx.func;
    const disp: i32 = @as(i32, @intCast(ctx.fold.offOf(inst))) + sib.disp;
    const base = try ctx.use(allocator, sib.base, scratch2);
    const index = try ctx.use(allocator, sib.index, scratch1);
    if (isXmm(func, result)) {
        const rd = try ctx.dstXmm(result, xmm_scratch);
        try ctx.put(allocator, encode.memIndexed(loadForm(func, result), @backingInt(rd), base, index, sib.scale, disp));
        try ctx.storeXmm(allocator, result, rd);
    } else {
        const rd = ctx.dst(result, scratch1);
        try ctx.put(allocator, encode.memIndexed(loadForm(func, result), @backingInt(rd), base, index, sib.scale, disp));
        try ctx.store(allocator, result, rd);
    }
}

fn emitIndexedStore(allocator: std.mem.Allocator, ctx: *Ctx, inst: ir.function.Inst, sib: Sib, value: Value) Error!void {
    const func = ctx.func;
    const disp: i32 = @as(i32, @intCast(ctx.fold.offOf(inst))) + sib.disp;
    const form = storeForm(func, value);
    if (isXmm(func, value)) {
        const val = try ctx.useXmm(allocator, value, xmm_op0);
        const base = try ctx.use(allocator, sib.base, scratch2);
        const index = try ctx.use(allocator, sib.index, scratch1);
        try ctx.put(allocator, encode.memIndexed(form, @backingInt(val), base, index, sib.scale, disp));
        return;
    }
    const value_spilled = ctx.loc(value) != .reg;
    const index_spilled = ctx.loc(sib.index) != .reg;
    if (value_spilled and index_spilled) {
        // Both need scratch1, so fold the index into the address first.
        const base = try ctx.use(allocator, sib.base, scratch2);
        const index = try ctx.use(allocator, sib.index, scratch1);
        try ctx.put(allocator, encode.memIndexedLea(scratch2, base, index, sib.scale));
        const val = try ctx.use(allocator, value, scratch1);
        try ctx.put(allocator, encode.memIndexed(form, @backingInt(val), scratch2, null, 0, disp));
        return;
    }
    const val = try ctx.use(allocator, value, scratch1);
    const base = try ctx.use(allocator, sib.base, scratch2);
    const index = try ctx.use(allocator, sib.index, scratch1);
    try ctx.put(allocator, encode.memIndexed(form, @backingInt(val), base, index, sib.scale, disp));
}

/// The byte size of a vector narrower than an xmm register, or null. Such a vector moves
/// through memory with movd or movq, so it never reads or writes past its own bytes.
fn narrowVectorBytes(func: *const Function, v: Value) ?u32 {
    const vec = switch (func.types.type_kind(func.valueType(v))) {
        .vector => |vec| vec,
        else => return null,
    };
    const bytes = @as(u32, vec.len) * typeSize(func, vec.elem);
    return if (bytes == 4 or bytes == 8) bytes else null;
}

fn xmmLoadMem(func: *const Function, v: Value, rd: Xmm, base: Reg, disp: i32) encode.Inst {
    if (narrowVectorBytes(func, v)) |bytes| return if (bytes == 4) encode.movdLoadMem(rd, base, disp) else encode.movqLoadMem(rd, base, disp);
    if (isVector(func, v) or isQuad(func, v)) return encode.movupsLoadMem(rd, base, disp);
    return if (isDouble(func, v)) encode.movsdLoadMem(rd, base, disp) else encode.movssLoadMem(rd, base, disp);
}

fn xmmStoreMem(func: *const Function, v: Value, base: Reg, disp: i32, src: Xmm) encode.Inst {
    if (narrowVectorBytes(func, v)) |bytes| return if (bytes == 4) encode.movdStoreMem(base, disp, src) else encode.movqStoreMem(base, disp, src);
    if (isVector(func, v) or isQuad(func, v)) return encode.movupsStoreMem(base, disp, src);
    return if (isDouble(func, v)) encode.movsdStoreMem(base, disp, src) else encode.movssStoreMem(base, disp, src);
}

fn loadForm(func: *const Function, result: Value) encode.MemForm {
    const f = encode.mem_form;
    if (narrowVectorBytes(func, result)) |bytes| return if (bytes == 4) f.movd_load else f.movq_load;
    if (isXmm(func, result)) {
        return if (isVector(func, result) or isQuad(func, result)) f.movups_load else if (isDouble(func, result)) f.movsd_load else f.movss_load;
    }
    const signed = isSigned(func, result);
    return switch (intBits(func, result)) {
        0...8 => if (signed) f.load_sx8 else f.load_zx8,
        9...16 => if (signed) f.load_sx16 else f.load_zx16,
        17...32 => if (signed) f.load_sx32 else f.load32,
        else => f.load64,
    };
}

fn storeForm(func: *const Function, value: Value) encode.MemForm {
    const f = encode.mem_form;
    if (narrowVectorBytes(func, value)) |bytes| return if (bytes == 4) f.movd_store else f.movq_store;
    if (isXmm(func, value)) {
        return if (isVector(func, value) or isQuad(func, value)) f.movups_store else if (isDouble(func, value)) f.movsd_store else f.movss_store;
    }
    return switch (intBits(func, value)) {
        0...8 => f.store8,
        9...16 => f.store16,
        17...32 => f.store32,
        else => f.store64,
    };
}

const LoadFold = struct { load: ir.function.Inst, other: Value };

/// A single-use scalar integer load right before the gpr arith at `insts[idx]`, which then
/// reads memory directly as `op reg, [mem]`. A subtract needs the load on the right.
fn fusedLoad(func: *const Function, insts: []const ir.function.Inst, idx: usize) ?LoadFold {
    if (idx == 0 or idx >= insts.len) return null;
    const arith = switch (func.opcode(insts[idx])) {
        .arith => |a| a,
        else => return null,
    };
    const result = func.instResult(insts[idx]) orelse return null;
    if (isXmm(func, result)) return null;
    const load_inst = insts[idx - 1];
    const load = switch (func.opcode(load_inst)) {
        .load => |l| l,
        else => return null,
    };
    if (load.@"volatile" or load.mask != null) return null;
    if (sibAddress(func, load_inst) != null) return null;
    const loaded = func.instResult(load_inst) orelse return null;
    if (isXmm(func, loaded)) return null;
    const load_bits = intBits(func, loaded);
    const op_bits = intBits(func, result);
    if (load_bits < 17 or load_bits > 64 or (load_bits > 32) != (op_bits > 32) or op_bits < 17) return null;
    const other = if (arith.rhs == loaded and arith.lhs != loaded)
        arith.lhs
    else if (arith.lhs == loaded and arith.rhs != loaded and arith.op != .sub)
        arith.rhs
    else
        return null;
    switch (arith.op) {
        .add, .sub, .bit_and, .bit_or, .bit_xor, .mul => {},
        else => return null,
    }
    if (countUses(func, loaded) != 1) return null;
    return .{ .load = load_inst, .other = other };
}

fn loadsOperand(func: *const Function, arith: ir.function.Arith) bool {
    for ([_]Value{ arith.lhs, arith.rhs }) |operand| {
        const inst = func.definingInst(operand) orelse continue;
        if (func.opcode(inst) == .load) return true;
    }
    return false;
}

fn memOpcode(op: ir.function.BinOp) u8 {
    return switch (op) {
        .add => 0x03,
        .bit_or => 0x0B,
        .bit_and => 0x23,
        .sub => 0x2B,
        .bit_xor => 0x33,
        else => unreachable,
    };
}

/// `rd = other op [mem]` for a load that `fusedLoad` folded into this arith.
fn emitLoadOp(allocator: std.mem.Allocator, ctx: *Ctx, a: ir.function.Arith, fold: LoadFold, result: Value) Error!void {
    const func = ctx.func;
    const w64 = intBits(func, result) > 32;
    const base = try ctx.use(allocator, ctx.fold.baseOf(func, fold.load), scratch2);
    const disp: i32 = @intCast(ctx.fold.offOf(fold.load));
    const other = try ctx.use(allocator, fold.other, scratch1);
    const rd = ctx.dst(result, scratch1);
    if (rd == base and rd != other) {
        // Writing `other` into rd first would lose the address, so load into the scratch.
        try ctx.put(allocator, if (w64) encode.movFromMem(scratch2, base, disp) else encode.movFromMem32(scratch2, base, disp));
        try ctx.put(allocator, encode.movReg(rd, other));
        try ctx.put(allocator, try binary(a.op, rd, scratch2, w64));
    } else {
        if (rd != other) try ctx.put(allocator, encode.movReg(rd, other));
        if (a.op == .mul) {
            try ctx.put(allocator, encode.memIndexed(.{ .w = w64, .escape = true, .op = 0xAF }, @backingInt(rd), base, null, 0, disp));
        } else {
            try ctx.put(allocator, encode.aluFromMem(memOpcode(a.op), rd, base, disp, w64));
        }
    }
    try ctx.store(allocator, result, rd);
}

/// A 64-bit `arith_imm` whose constant needs all 64 bits: build it in the scratch register
/// with `movabs`, then use the register form. A shift count always fits imm8, so shifts
/// never reach here.
fn emitArithWideImm(allocator: std.mem.Allocator, ctx: *Ctx, a: ir.function.ArithImm, result: Value) Error!void {
    const func = ctx.func;
    const bits: u64 = @bitCast(a.imm);
    switch (a.op) {
        .add, .sub, .bit_and, .bit_or, .bit_xor, .mul => {
            const rl = try ctx.use(allocator, a.lhs, scratch1);
            try ctx.put(allocator, encode.movImm64(scratch2, bits));
            const rd = ctx.dst(result, scratch1);
            if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
            try ctx.put(allocator, try binary(a.op, rd, scratch2, true));
            try ctx.store(allocator, result, rd);
        },
        .div, .rem => {
            const signed = isSigned(func, a.lhs);
            try ctx.put(allocator, encode.movReg(.rax, try ctx.use(allocator, a.lhs, scratch1)));
            try ctx.put(allocator, if (signed) encode.cqo() else encode.xorr(.rdx, .rdx, true));
            try ctx.put(allocator, encode.movImm64(scratch2, bits));
            try ctx.put(allocator, if (signed) encode.idiv(scratch2, true) else encode.divu(scratch2, true));
            const rd = ctx.dst(result, scratch1);
            const res: Reg = if (a.op == .div) .rax else .rdx;
            if (rd != res) try ctx.put(allocator, encode.movReg(rd, res));
            try ctx.store(allocator, result, rd);
        },
        .mulh => {
            const signed = isSigned(func, a.lhs);
            try ctx.put(allocator, encode.movReg(.rax, try ctx.use(allocator, a.lhs, scratch1)));
            try ctx.put(allocator, encode.movImm64(scratch2, bits));
            const dw = intBits(func, a.lhs) > 32;
            try ctx.put(allocator, if (signed) encode.imulWide(scratch2, dw) else encode.mulWide(scratch2, dw));
            const rd = ctx.dst(result, scratch1);
            if (rd != .rdx) try ctx.put(allocator, encode.movReg(rd, .rdx));
            try ctx.store(allocator, result, rd);
        },
        .shl, .shr => return error.Unsupported,
    }
}

/// Whether a branch two instructions on reads the flags the current arith sets.
fn flagsReadAfter(ctx: *const Ctx) bool {
    const enabled = ctx.caps.fuse_arith_branch and ctx.caps.fuse_cmp_branch;
    return ctx.cur_idx + 2 < ctx.cur_insts.len and fusesArithIntoBranch(ctx.func, ctx.cur_insts, ctx.cur_idx + 2, enabled);
}

/// `rd = rl op imm`. An add or subtract into a different register is one `lea` when no
/// branch reads its flags.
fn emitAluImm(allocator: std.mem.Allocator, ctx: *Ctx, op: ir.function.BinOp, rd: Reg, rl: Reg, imm: i32, w64: bool) Error!void {
    if (rd != rl and (op == .add or (op == .sub and imm != std.math.minInt(i32))) and !flagsReadAfter(ctx)) {
        try ctx.put(allocator, encode.leaBaseDisp(rd, rl, if (op == .add) imm else -imm, w64));
        return;
    }
    if (rd != rl) try ctx.put(allocator, encode.movReg(rd, rl));
    try ctx.put(allocator, encode.aluImm(aluDigit(op), rd, imm, w64));
}

/// `cmp lhs, rhs` at the operand width, with an immediate when the right operand folds.
/// A lane-wise integer convert between two 128-bit or narrower vectors with the same lane
/// count: a same-width copy, or a zero or sign widening by the source signedness.
fn emitVectorConvert(allocator: std.mem.Allocator, ctx: *Ctx, value: Value, result: Value) Error!void {
    const func = ctx.func;
    const src_vec = vectorType(func, value) orelse return error.Unsupported;
    const dst_vec = vectorType(func, result) orelse return error.Unsupported;
    if (src_vec.len != dst_vec.len or isWide(func, value) or isWide(func, result)) return error.Unsupported;
    const src_int = switch (func.types.type_kind(src_vec.elem)) {
        .int => |int| int,
        else => return error.Unsupported,
    };
    const dst_bits = switch (func.types.type_kind(dst_vec.elem)) {
        .int => |int| int.bits,
        else => return error.Unsupported,
    };
    const signed = src_int.signedness == .signed;
    const src = try ctx.useXmm(allocator, value, xmm_op0);
    const rd = try ctx.dstXmm(result, xmm_scratch);
    if (src_int.bits == dst_bits) {
        if (rd != src) try ctx.put(allocator, encode.movupsRR(rd, src));
    } else if (src_int.bits == 8 and dst_bits == 32) {
        try ctx.put(allocator, if (signed) encode.pmovsxbd(rd, src) else encode.pmovzxbd(rd, src));
    } else if (src_int.bits == 16 and dst_bits == 32) {
        try ctx.put(allocator, if (signed) encode.pmovsxwd(rd, src) else encode.pmovzxwd(rd, src));
    } else if (src_int.bits == 8 and dst_bits == 16) {
        try ctx.put(allocator, if (signed) encode.pmovsxbw(rd, src) else encode.pmovzxbw(rd, src));
    } else return error.Unsupported;
    try ctx.storeXmm(allocator, result, rd);
}

/// A lane-wise compare of two `<4 x i32>` vectors into an all-ones or all-zero lane mask.
/// SSE has only equal and signed greater, so an unsigned order compare is refused.
fn emitIntVectorCompare(allocator: std.mem.Allocator, ctx: *Ctx, cmp: ir.function.Compare, result: Value) Error!void {
    const func = ctx.func;
    if (isWide(func, cmp.lhs)) return error.Unsupported;
    const signed = vectorSigned(func, cmp.lhs);
    if (cmp.op != .eq and cmp.op != .ne and !signed) return error.Unsupported;
    const rl = try ctx.useXmm(allocator, cmp.lhs, xmm_op0);
    const rr = try ctx.useXmm(allocator, cmp.rhs, xmm_op1);
    const swap = cmp.op == .lt or cmp.op == .ge;
    const first = if (swap) rr else rl;
    const second = if (swap) rl else rr;
    // Compare in the result register unless it holds the second operand.
    const rd = try ctx.dstXmm(result, xmm_scratch);
    const work = if (rd == second and rd != first) xmm_scratch else rd;
    if (work != first) try ctx.put(allocator, encode.movupsRR(work, first));
    try ctx.put(allocator, if (cmp.op == .eq or cmp.op == .ne) encode.pcmpeqd(work, second) else encode.pcmpgtd(work, second));
    if (cmp.op == .ne or cmp.op == .le or cmp.op == .ge) {
        const ones = if (work == xmm_op1) xmm_op0 else xmm_op1;
        try ctx.put(allocator, encode.pcmpeqd(ones, ones));
        try ctx.put(allocator, encode.pxor(work, ones));
    }
    if (rd != work) try ctx.put(allocator, encode.movupsRR(rd, work));
    try ctx.storeXmm(allocator, result, rd);
}

fn vectorType(func: *const Function, v: Value) ?ir.types.Vector {
    return switch (func.types.type_kind(func.valueType(v))) {
        .vector => |vec| vec,
        else => null,
    };
}

fn emitCompare(allocator: std.mem.Allocator, ctx: *Ctx, cmp: ir.function.Compare, lhs: Reg) Error!void {
    const w64 = intBits(ctx.func, cmp.lhs) > 32;
    if (foldedCmpImm(ctx.func, cmp)) |imm| {
        try ctx.put(allocator, encode.aluImm(7, lhs, imm, w64));
    } else {
        try ctx.put(allocator, encode.cmp(lhs, try ctx.use(allocator, cmp.rhs, scratch2), w64));
    }
}

fn foldedCmpImm(func: *const Function, cmp: ir.function.Compare) ?i32 {
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs)) return null;
    // A pointer compares with a small constant, such as null, as an immediate too.
    if (func.types.type_kind(func.valueType(cmp.lhs)) == .ptr) {
        const inst = func.definingInst(cmp.rhs) orelse return null;
        return switch (func.opcode(inst)) {
            .iconst => |c| std.math.cast(i32, c),
            else => null,
        };
    }
    return foldedImm(func, cmp.rhs, intBits(func, cmp.lhs) > 32);
}

/// `RegDescription.fusedOperands` for x86_64: a constant operand that the instruction encodes
/// as an immediate is not a register read, so it does not hold a register live.
fn x86_64FusedOperands(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, out: *[wimmer.max_fused_operands]Value) ?u8 {
    const reg_ctx: *const X86_64RegCtx = @ptrCast(@alignCast(ctx));
    if (rmwOperands(reg_ctx.fold, func, inst, out)) |count| return count;
    switch (func.opcode(inst)) {
        .icmp => |cmp| if (bitTest(func, cmp)) |b| {
            out[0] = b.index;
            return 1;
        } else if (foldedCmpImm(func, cmp) != null) {
            out[0] = cmp.lhs;
            return 1;
        },
        // A compare fused into a select is emitted at the select, so the select keeps the
        // compare operands live up to its own position.
        // An indexed access reads its base and index, not the pointer they add up to.
        .load => if (sibAddress(func, inst)) |sib| {
            out[0] = sib.base;
            out[1] = sib.index;
            return 2;
        },
        .store => |st| if (sibAddress(func, inst)) |sib| {
            out[0] = st.value;
            out[1] = sib.base;
            out[2] = sib.index;
            return 3;
        },
        // A compare fused into a gpr select is emitted at the select, so the select keeps the
        // compare operands live up to its own position. Constant arms are immediates.
        .select => |sel| {
            const result = func.instResult(inst) orelse return null;
            if (isXmm(func, result)) return null;
            var count: u8 = 0;
            const cond_inst = func.definingInst(sel.cond);
            const fused = if (cond_inst != null and func.opcode(cond_inst.?) == .icmp)
                if (instPosition(func, inst)) |at| at.index > 0 and fusesIntoNextSelect(func, at.insts, at.index - 1) else false
            else
                false;
            if (fused) {
                const cmp = func.opcode(cond_inst.?).icmp;
                out[count] = cmp.lhs;
                count += 1;
                if (foldedCmpImm(func, cmp) == null) {
                    out[count] = cmp.rhs;
                    count += 1;
                }
            } else {
                out[count] = sel.cond;
                count += 1;
            }
            const w64 = intBits(func, result) > 32;
            for ([_]Value{ sel.then, sel.@"else" }) |arm| if (foldedImm(func, arm, w64) == null) {
                out[count] = arm;
                count += 1;
            };
            return count;
        },
        .arith => |arith| {
            const result = func.instResult(inst) orelse return null;
            if (isXmm(func, result)) {
                if (!isVector(func, result) or laneKind(func, result) != .i32) return null;
                const folds = switch (arith.op) {
                    .shl, .shr => if (vectorSplatInt(func, arith.rhs)) |amount| amount >= 0 and amount <= 31 else false,
                    .mul => vectorMulShape(func, arith.rhs) != null,
                    else => false,
                };
                if (!folds) return null;
                out[0] = arith.lhs;
                return 1;
            }
            if (loadsOperand(func, arith)) if (instPosition(func, inst)) |at| {
                if (fusedLoad(func, at.insts, at.index)) |fold| {
                    out[0] = fold.other;
                    out[1] = func.opcode(fold.load).load.ptr;
                    return 2;
                }
            };
            if (foldedAluImm(func, arith, result)) |fold| {
                out[0] = fold.reg;
                return 1;
            }
            if (foldedShift(func, arith, result) != null) {
                out[0] = arith.lhs;
                return 1;
            }
        },
        else => {},
    }
    return null;
}

const MulShape = struct { kind: enum { pow2, plus, minus }, shift: u8 };

/// A splat multiplier of the form 2^k, 2^k+1, or 2^k-1.
fn vectorMulShape(func: *const Function, rhs: Value) ?MulShape {
    const c = vectorSplatInt(func, rhs) orelse return null;
    if (c < 2 or c > std.math.maxInt(i32)) return null;
    const u: u32 = @intCast(c);
    if (std.math.isPowerOfTwo(u)) return .{ .kind = .pow2, .shift = @intCast(@ctz(u)) };
    if (std.math.isPowerOfTwo(u - 1)) return .{ .kind = .plus, .shift = @intCast(@ctz(u - 1)) };
    if (std.math.isPowerOfTwo(u + 1)) return .{ .kind = .minus, .shift = @intCast(@ctz(u + 1)) };
    return null;
}

fn allSameValue(values: []const Value) bool {
    for (values[1..]) |v| if (v != values[0]) return false;
    return true;
}

fn vectorSplatInt(func: *const Function, value: Value) ?i64 {
    const inst = func.definingInst(value) orelse return null;
    const fields = switch (func.opcode(inst)) {
        .struct_new => |struct_new| func.valueList(struct_new.fields),
        else => return null,
    };
    if (fields.len == 0) return null;
    const first_inst = func.definingInst(fields[0]) orelse return null;
    const first = switch (func.opcode(first_inst)) {
        .iconst => |constant| constant,
        else => return null,
    };
    for (fields[1..]) |field| {
        const field_inst = func.definingInst(field) orelse return null;
        if (func.opcode(field_inst) != .iconst or func.opcode(field_inst).iconst != first) return null;
    }
    return first;
}

// ===========================================================================
// Shared Wimmer-Franz register model: describe the x86_64 register file to
// the shared allocator. This is the description only. No allocation runs
// through it yet. There are two classes: gpr (0) and xmm (1). Unlike the
// retired native allocator, the gpr class includes the callee-saved
// registers, so a value live across a call can occupy one. The div/shift
// fixed-register needs are modeled as per-position clobber sites (fixed
// intervals) rather than a whole-function pool exclusion. Index equals the
// register's own enum value (`@intFromEnum`), and the class disambiguates
// the shared gpr/xmm index space.
// ===========================================================================

/// The caller-saved gpr set: rax, rcx, rdx, rsi, rdi, r8, r9. A call
/// clobbers exactly these, and the callee-saved set survives. R10 and R11
/// are scratch and never enter the pool.
const caller_saved_gpr = [_]Reg{ .rax, .rcx, .rdx, .rsi, .rdi, .r8, .r9 };
/// The callee-saved gpr set: rbx, rbp, r12, r13, r14, r15. This set is
/// allocatable, so cross-call values can use it, but it survives a call, so
/// no call clobbers it. Frames address spill slots from rsp, so rbp is an
/// ordinary register here. Rsp is the stack pointer and is excluded.
const callee_saved_gpr = [_]Reg{ .rbx, .rbp, .r12, .r13, .r14, .r15 };
/// The number of allocatable xmm registers: xmm0 through xmm12. xmm13,
/// xmm14, and xmm15 are reserved scratch.
const xmm_allocatable_count: u16 = 13;

// The backend context that the shared allocator gives to each hook. The default has no address
// folds. A compile that folds addresses sets `ctx` to its own analysis.
const X86_64RegCtx = struct { fold: *const addrfold.Analysis = &empty_fold };
const x86_64_reg_ctx: X86_64RegCtx = .{};

/// `RegDescription.classOf` for x86_64. A value lives in the gpr class (0)
/// or the xmm class (1), as `isXmm` decides. A float or a SIMD vector is
/// xmm, everything else is gpr.
fn x86_64ClassOf(ctx: *const anyopaque, func: *const Function, v: Value) u16 {
    _ = ctx;
    return if (isXmm(func, v)) 1 else 0;
}

/// `RegDescription.useKind` for x86_64. An xmm (float or vector) operand is
/// `should_have_register`. It may read from its spill slot, since the
/// emitter's `useXmm` reloads a spilled xmm operand into a scratch xmm
/// before the instruction. So the allocator is free to leave it in a slot
/// when no register can hold it. This is required on x86 System V, which
/// has no callee-saved xmm register: an xmm value that is a call argument
/// and also live across the call cannot escape the call clobber into a
/// register, and it must live in a slot across it. The retired native
/// allocator force-spilled exactly these. A gpr operand stays the stricter
/// `must_have_register`. The gpr class does have callee-saved registers, so
/// a cross-call value escapes into one rather than needing a slot. Keeping
/// the stricter kind preserves the register-reload-at-use (re-home)
/// behavior the spill tests assert. `inst` is unused, since the kind
/// depends only on the operand's class. Both are the generic hook shape.
fn x86_64UseKind(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) wimmer.UseKind {
    _ = ctx;
    // An xmm operand reloads from a slot through a scratch, so it never forces a register.
    if (isXmm(func, operand)) return .should_have_register;

    // A gp call argument past the first six is passed on the stack. `lowerDirectCall` stores it from
    // its slot through a scratch, so it needs no register either. The gp index is counted over the
    // call's own arguments, the way the emitter counts it, so the two stay in step. An indirect
    // call's target is read through, and every other operand still needs a register.
    const call_args = switch (func.opcode(inst)) {
        .call => |c| c.args,
        .call_indirect => |c| if (operand == c.target) return .must_have_register else c.args,
        else => return .must_have_register,
    };
    var gp: usize = 0;
    var stack_only = false;
    for (func.valueList(call_args)) |arg| {
        if (isXmm(func, arg)) continue;
        // A value used at both a register and a stack index keeps the stricter kind.
        if (arg == operand) {
            if (gp < arg_regs.len) return .must_have_register;
            stack_only = true;
        }
        gp += 1;
    }
    return if (stack_only) .should_have_register else .must_have_register;
}

/// `RegDescription.copySource` for x86_64: report the source value when `v`'s defining
/// instruction is a PURE register copy of it, one the backend lowers to a bare `mov`
/// (or `movups`) that changes no bits. The shared allocator uses this to place the copy
/// destination on its source's register, which turns the copy into a self-move the
/// emission then elides (the `rd != src` guards on those branches). Only the EXACT
/// plain-copy convert cases are safe:
///   - int -> int convert that is same width or narrowing. Its `mov` copies the whole
///     64-bit register, so the destination keeps the source bits. A WIDENING int convert
///     emits movsx/movzx/movsxd (or a 32-bit mov that zero-extends), which changes bits,
///     so it is NOT a copy.
///   - float -> float convert between the SAME scalar view (f32 -> f32, f64 -> f64, or
///     the f16 -> f32 widen, since an f16 is held AS its f32 widening so that move is a
///     no-op copy) with neither a narrowing to f16 nor a single/double view change. Those
///     emit a bare `movups`. A narrowing to f16 rounds (roundToHalf), and an f32<->f64
///     view change emits cvtss2sd/cvtsd2ss, both real conversions that change bits.
/// Every other case (a cross-class int <-> float convert via cvtsi2ss/cvttss2si, a vector
/// operand, or any non-convert) returns null. The unused `ctx` is the generic hook shape.
/// A call argument wants the System V register it is passed in.
fn x86_64UseHint(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) ?u16 {
    _ = ctx;
    const args = switch (func.opcode(inst)) {
        .call => |c| c.args,
        .call_indirect => |c| if (operand == c.target) return null else c.args,
        else => return null,
    };
    var gp: usize = 0;
    var xmm: usize = 0;
    for (func.valueList(args)) |arg| {
        if (isXmm(func, arg)) {
            if (arg == operand) return if (xmm < xmm_arg_regs.len) @backingInt(xmm_arg_regs[xmm]) else null;
            xmm += 1;
        } else {
            if (arg == operand) return if (gp < arg_regs.len) @backingInt(arg_regs[gp]) else null;
            gp += 1;
        }
    }
    return null;
}

/// A call writes its result after it clobbers the caller-saved registers.
fn x86_64DefAfterClobber(ctx: *const anyopaque, func: *const Function, v: Value) bool {
    _ = ctx;
    const inst = func.definingInst(v) orelse return false;
    return switch (func.opcode(inst)) {
        .call, .call_indirect => true,
        else => false,
    };
}

fn x86_64CopySource(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    _ = ctx;
    const inst = func.definingInst(v) orelse return null;
    const cv = switch (func.opcode(inst)) {
        .convert => |c| c,
        else => return null,
    };
    const src = cv.value;
    const src_x = isXmm(func, src);
    const dst_x = isXmm(func, v);
    if (!src_x and !dst_x) {
        // int -> int. Same width or narrowing lowers to a full-register `mov`. Only a
        // widening (a wider result from a source under 64 bits) sign/zero extends, so
        // exclude it, matching the emission's extend branch.
        const src_bits = intBits(func, src);
        const dst_bits = intBits(func, v);
        if (dst_bits > src_bits and src_bits < 64 and !loadExtended(func, src, dst_bits)) return null;
        return src;
    }
    if (src_x and dst_x) {
        // float -> float. A SIMD vector reports xmm too, but a vector convert never emits
        // a bare `movups` whole-value copy here, so exclude it. A narrowing to f16 rounds,
        // and a single/double view change is a real convert. Everything else (same-view
        // scalar float, or the f16 -> f32 widen) is a bare `movups` copy.
        if (isVector(func, src) and isVector(func, v)) {
            const from = vectorType(func, src).?;
            const to = vectorType(func, v).?;
            const same = from.len == to.len and typeSize(func, from.elem) == typeSize(func, to.elem) and
                func.types.type_kind(from.elem) == .int and func.types.type_kind(to.elem) == .int;
            return if (same) src else null;
        }
        if (isVector(func, src) or isVector(func, v)) return null;
        if (isHalf(func, v)) return null;
        if (isDouble(func, src) != isDouble(func, v)) return null;
        return src;
    }
    // Cross-class int <-> float convert (cvtsi2ss/cvttss2si). Never a copy.
    return null;
}

/// x86 ALU and SSE forms are two-address: `dst op= src`. When the left operand dies at the
/// instruction, putting the result in its register removes the `mov dst, lhs` copy. Register
/// shifts are left out because their count moves through rcx. The 256-bit AVX forms are
/// three-address, so reuse there is harmless.
fn x86_64DestructiveSource(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    _ = ctx;
    const inst = func.definingInst(v) orelse return null;
    if (isQuad(func, v) or isHalf(func, v)) return null;
    if (isXmm(func, v)) {
        const arith = switch (func.opcode(inst)) {
            .arith => |a| a,
            .icmp => |c| return if (laneKind(func, c.lhs) == .i32)
                (if (c.op == .lt or c.op == .ge) c.rhs else c.lhs)
            else
                null,
            else => return null,
        };
        return switch (arith.op) {
            .add, .sub, .mul, .div, .bit_and, .bit_or, .bit_xor => arith.lhs,
            .rem, .mulh, .shl, .shr => null,
        };
    }
    return switch (func.opcode(inst)) {
        .arith => |a| switch (a.op) {
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => {
                // With a folded load, the register operand is the one the op writes over.
                if (loadsOperand(func, a)) if (instPosition(func, inst)) |at| {
                    if (fusedLoad(func, at.insts, at.index)) |fold| return fold.other;
                };
                if (foldedAluImm(func, a, v)) |fold| return fold.reg;
                return a.lhs;
            },
            .div, .rem, .mulh, .shl, .shr => null,
        },
        .arith_imm => |a| switch (a.op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor, .shl, .shr => a.lhs,
            .mul, .div, .rem, .mulh => null,
        },
        // A load reads its address before it writes its result. When the result becomes the next
        // value of its own base, as in `p = p->next`, both share one register.
        .load => |l| if (sibAddress(func, inst) == null and feedsOwnBase(func, v, l.ptr)) l.ptr else null,
        // A cmov writes over its result, which may start as either register arm.
        .select => |s| blk: {
            const w64 = intBits(func, v) > 32;
            if (foldedImm(func, s.then, w64) == null) break :blk s.then;
            if (foldedImm(func, s.@"else", w64) == null) break :blk s.@"else";
            break :blk null;
        },
        else => null,
    };
}

/// The right operand of a commutative register-form ALU or SSE op, which the op may write over instead
/// of the left one: `x = y ^ x` is `xor x, y`.
fn x86_64DestructiveAlternate(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    _ = ctx;
    if (isXmm(func, v) and (isWide(func, v) or isQuad(func, v))) return null;
    const inst = func.definingInst(v) orelse return null;
    const a = switch (func.opcode(inst)) {
        .arith => |a| a,
        else => return null,
    };
    switch (a.op) {
        .add, .mul, .bit_and, .bit_or, .bit_xor => {},
        else => return null,
    }
    if (a.lhs == a.rhs) return null;
    // A gpr op may read a constant or a load in place of its right register.
    if (!isXmm(func, v) and (loadsOperand(func, a) or foldedAluImm(func, a, v) != null)) return null;
    return a.rhs;
}

/// Whether a narrow load already left `value` extended to `dst_bits` in its register. An
/// unsigned load zero-extends to 64 bits, a signed 8 or 16-bit load sign-extends to 32, and
/// a signed 32-bit load sign-extends to 64.
fn loadExtended(func: *const Function, value: Value, dst_bits: u32) bool {
    const inst = func.definingInst(value) orelse return false;
    if (func.opcode(inst) != .load or isXmm(func, value)) return false;
    const bits = intBits(func, value);
    if (bits > 32) return false;
    if (!isSigned(func, value)) return true;
    return if (bits == 32) true else dst_bits <= 32;
}

/// Append a `u16` index for every register in `regs` to `list` (via `@intFromEnum`).
fn appendRegIndices(allocator: std.mem.Allocator, list: *std.ArrayList(u16), comptime R: type, regs: []const R) Error!void {
    for (regs) |r| try list.append(allocator, @backingInt(r));
}

/// The kind of fixed-register clobber a single instruction contributes at
/// its position. A call clobbers all caller-saved registers. A div or rem
/// needs rax and rdx. A shift needs rcx. Everything else clobbers nothing.
const ClobberKind = enum { none, call, div, shift };

/// Which fixed-register clobber `inst` contributes. A `div` or `rem` (arith
/// or arith_imm) uses rax and rdx. A `shl` or `shr` `arith` uses rcx. An
/// `arith_imm` shift has an immediate count, so it needs no rcx, unlike the
/// div/rem rax+rdx and shift rcx needs. A call clobbers every caller-saved
/// register.
fn clobberKindOf(func: *const Function, inst: ir.function.Inst) ClobberKind {
    return switch (func.opcode(inst)) {
        .call, .call_indirect => .call,
        .arith => |a| switch (a.op) {
            .div, .rem, .mulh => .div,
            .shl, .shr => .shift,
            else => .none,
        },
        .arith_imm => |a| switch (a.op) {
            .div, .rem, .mulh => .div,
            else => .none,
        },
        else => .none,
    };
}

/// Build the per-function x86_64 `RegDescription` the shared Wimmer-Franz
/// allocator consumes. There are two classes, and the physical-register
/// index equals the register's own enum value. Class 0 (gpr) is allocatable
/// over the caller-saved set plus the callee-saved set, so a cross-call
/// value can live in a callee-saved register instead of always spilling.
/// Class 1 (xmm) is xmm0 through xmm12. Entry params are pre-colored to
/// their System V ABI argument registers as hints. Each call, div/rem, and
/// shl/shr instruction becomes a per-position clobber site (a fixed
/// interval): a call clobbers the caller-saved gpr set and all xmm, a div
/// clobbers {rax, rdx}, and a shift clobbers {rcx}. The caller owns the
/// result and must `deinit` it. This function builds only the description.
/// No allocation runs here.
pub fn x86_64RegDescription(allocator: std.mem.Allocator, func: *const Function) Error!wimmer.RegDescription {
    // --- Class 0 (gpr): caller-saved + callee-saved, 8-byte slots. ---
    var gpr_alloc: std.ArrayList(u16) = .empty;
    errdefer gpr_alloc.deinit(allocator);
    try appendRegIndices(allocator, &gpr_alloc, Reg, &caller_saved_gpr);
    try appendRegIndices(allocator, &gpr_alloc, Reg, &callee_saved_gpr);
    const gpr_alloc_owned = try gpr_alloc.toOwnedSlice(allocator);
    errdefer allocator.free(gpr_alloc_owned);

    var gpr_cs: std.ArrayList(u16) = .empty;
    errdefer gpr_cs.deinit(allocator);
    try appendRegIndices(allocator, &gpr_cs, Reg, &callee_saved_gpr);
    const gpr_cs_owned = try gpr_cs.toOwnedSlice(allocator);
    errdefer allocator.free(gpr_cs_owned);

    // --- Class 1 (xmm): xmm0 through xmm12, no callee-saved, since System
    // V has no callee-saved xmm, 16-byte slots for a scalar float or a
    // whole vector. ---
    const xmm_alloc = try allocator.alloc(u16, xmm_allocatable_count);
    errdefer allocator.free(xmm_alloc);
    for (0..xmm_allocatable_count) |i| xmm_alloc[i] = @intCast(i);
    const xmm_cs = try allocator.alloc(u16, 0);
    errdefer allocator.free(xmm_cs);

    const classes = try allocator.alloc(wimmer.RegClass, 2);
    errdefer allocator.free(classes);
    classes[0] = .{ .name = "gpr", .allocatable = gpr_alloc_owned, .callee_saved = gpr_cs_owned, .slot_bytes = 8 };
    classes[1] = .{ .name = "xmm", .allocatable = xmm_alloc, .callee_saved = xmm_cs, .slot_bytes = 16 };

    // --- Entry params: the first 6 gpr params pin the ABI arg registers
    // rdi, rsi, rdx, rcx, r8, r9. The first 8 xmm params pin xmm0 through
    // xmm7. These are hints, since the prologue moves each param to its
    // assigned register anyway, so the hint just reduces moves. Params past
    // the first 6 gpr or 8 xmm arrive on the stack and are left to the
    // translation. Int and xmm use separate ABI counters. ---
    var ef: std.ArrayList(wimmer.FixedAssign) = .empty;
    errdefer ef.deinit(allocator);
    if (func.blockCount() != 0) {
        var gpr_idx: usize = 0;
        var xmm_idx: usize = 0;
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            if (isXmm(func, p)) {
                if (xmm_idx < xmm_arg_regs.len) try ef.append(allocator, .{ .value = p, .class = 1, .reg = @backingInt(xmm_arg_regs[xmm_idx]) });
                xmm_idx += 1;
            } else {
                if (gpr_idx < arg_regs.len) try ef.append(allocator, .{ .value = p, .class = 0, .reg = @backingInt(arg_regs[gpr_idx]) });
                gpr_idx += 1;
            }
        }
    }
    const entry_fixed = try ef.toOwnedSlice(allocator);
    errdefer allocator.free(entry_fixed);

    // --- Clobber sites: one per call, div/rem, and shl/shr position, in
    // the same single-step numbering `buildIntervals` uses (block-param
    // row, one position per instruction, one terminator slot, over every
    // block), so the positions line up with the intervals. A call clobbers
    // the caller-saved gpr set and all xmm. A div clobbers {rax, rdx}. A
    // shift clobbers {rcx}. ---
    var sites: std.ArrayList(wimmer.CallSite) = .empty;
    var built: usize = 0;
    errdefer {
        for (sites.items[0..built]) |cs| {
            for (cs.clobbered) |cr| allocator.free(cr.regs);
            allocator.free(cs.clobbered);
        }
        sites.deinit(allocator);
    }
    {
        var pos: u32 = 0;
        for (0..func.blockCount()) |bi| {
            pos += 1; // block-parameter row
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                const clob = try buildClobber(allocator, clobberKindOf(func, inst));
                if (clob) |cr| {
                    errdefer freeClassRegs(allocator, cr);
                    try sites.append(allocator, .{ .pos = pos, .clobbered = cr });
                    built = sites.items.len;
                }
                pos += 1;
            }
            pos += 1; // terminator slot
        }
    }
    const call_sites = try sites.toOwnedSlice(allocator);
    errdefer {
        for (call_sites) |cs| {
            for (cs.clobbered) |cr| allocator.free(cr.regs);
            allocator.free(cs.clobbered);
        }
        allocator.free(call_sites);
    }

    // --- Scratch, indexed by class: the reserved registers the backend
    // already keeps out of every pool. Class 0 uses the parallel-move
    // scratch r11 (index 11). Class 1 uses xmm15 (index 15). ---
    const scratch = try allocator.alloc(u16, 2);
    errdefer allocator.free(scratch);
    scratch[0] = @backingInt(move_scratch);
    scratch[1] = @backingInt(xmm_scratch);

    return .{
        .classes = classes,
        .classOf = x86_64ClassOf,
        .useKind = x86_64UseKind,
        .copySource = x86_64CopySource,
        .defAfterClobber = x86_64DefAfterClobber,
        .useHint = x86_64UseHint,
        .destructiveSource = x86_64DestructiveSource,
        .destructiveAlternate = x86_64DestructiveAlternate,
        .fusedOperands = x86_64FusedOperands,
        .coalesce_block_params = true,
        .coalesce_spill_slots = true,
        .hoist_loop_reloads = true,
        .destructive_holes = true,
        .entry_fixed = entry_fixed,
        .call_sites = call_sites,
        .scratch = scratch,
        .ctx = &x86_64_reg_ctx,
    };
}

/// Build the per-class clobber list for a clobber `kind`, or null when the
/// instruction clobbers nothing, so no site is recorded. A call clobbers
/// class 0 (the caller-saved gpr set) and class 1 (all allocatable xmm). A
/// div clobbers class 0 ({rax, rdx}). A shift clobbers class 0 ({rcx}). The
/// caller owns the returned slices and frees them via
/// `RegDescription.deinit`.
fn freeClassRegs(allocator: std.mem.Allocator, cr: []wimmer.ClassRegs) void {
    for (cr) |c| allocator.free(c.regs);
    allocator.free(cr);
}

fn buildClobber(allocator: std.mem.Allocator, kind: ClobberKind) Error!?[]wimmer.ClassRegs {
    switch (kind) {
        .none => return null,
        .call => {
            const gpr_clob = try allocator.alloc(u16, caller_saved_gpr.len);
            errdefer allocator.free(gpr_clob);
            for (caller_saved_gpr, 0..) |r, i| gpr_clob[i] = @backingInt(r);
            const xmm_clob = try allocator.alloc(u16, xmm_allocatable_count);
            errdefer allocator.free(xmm_clob);
            for (0..xmm_allocatable_count) |i| xmm_clob[i] = @intCast(i);
            const clob = try allocator.alloc(wimmer.ClassRegs, 2);
            clob[0] = .{ .class = 0, .regs = gpr_clob };
            clob[1] = .{ .class = 1, .regs = xmm_clob };
            return clob;
        },
        .div => {
            const gpr_clob = try allocator.alloc(u16, 2);
            errdefer allocator.free(gpr_clob);
            gpr_clob[0] = @backingInt(Reg.rax);
            gpr_clob[1] = @backingInt(Reg.rdx);
            const clob = try allocator.alloc(wimmer.ClassRegs, 1);
            clob[0] = .{ .class = 0, .regs = gpr_clob };
            return clob;
        },
        .shift => {
            const gpr_clob = try allocator.alloc(u16, 1);
            errdefer allocator.free(gpr_clob);
            gpr_clob[0] = @backingInt(Reg.rcx);
            const clob = try allocator.alloc(wimmer.ClassRegs, 1);
            clob[0] = .{ .class = 0, .regs = gpr_clob };
            return clob;
        },
    }
}

// ===========================================================================
// Run the shared Wimmer-Franz allocator and emit executable code through
// `emitFromAllocation`. This path is test-only, additional to the default
// `compile`/`selectFunction`, which stay untouched. The headline capability
// is that a value live across a call can occupy a callee-saved GPR (rbx,
// r12 through r15) via the push/pop prologue, instead of always spilling.
// SIMD vectors (128-bit xmm and 256-bit ymm) also flow through the class-1
// (xmm) maps. The shared `Move` carries the moved value, so every
// spill/reload, reg-move, and edge move picks its width (movups vs
// vmovups) from the value's IR type. All are unaligned moves, so no extra
// spill-slot alignment is needed.
// ===========================================================================

/// Map a shared gpr `wimmer.Location` to this backend's `Loc`. A register
/// index maps to the enum, and a per-class slot maps to a gpr spill slot.
fn wimmerGprLoc(loc: wimmer.Location) Loc {
    return switch (loc) {
        .reg => |ri| .{ .reg = @fromBackingInt(@intCast(@as(u4, @intCast(ri)))) },
        .slot => |s| .{ .spill = s },
    };
}

/// Map a shared xmm `wimmer.Location` to this backend's `Loc`. A register
/// index maps to the Xmm enum, and a per-class slot maps to an xmm spill
/// slot.
fn wimmerXmmLoc(loc: wimmer.Location) Loc {
    return switch (loc) {
        .reg => |ri| .{ .xmm = @fromBackingInt(@intCast(@as(u4, @intCast(ri)))) },
        .slot => |s| .{ .xmm_spill = s },
    };
}

/// Build the gpr drain action realizing `src -> dst` for `value` at `at`,
/// already translated into this backend's `Loc` space via `wimmerGprLoc`.
/// reg-to-slot becomes a `store`, slot-to-reg becomes a `reload`, reg-to-reg
/// becomes a `move`, and slot-to-slot becomes a `slot_to_slot` (Wimmer
/// bridge gap #7). `emitSplitActionX86` expands the slot-to-slot case into
/// a reload-then-store pair through the gpr class scratch, so it never
/// needs a value register of its own. This function is infallible: every
/// arm always succeeds, matching aarch64's `translateTransition`.
fn wimmerGprTransition(value: Value, src: Loc, dst: Loc, at: u32) SplitAction {
    return switch (src) {
        .reg => |sr| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .move, .value = value, .reg = dr, .move_from = sr },
            .spill => |ds| .{ .at = at, .kind = .store, .value = value, .reg = sr, .slot = ds },
            .xmm, .xmm_spill => unreachable, // a gpr-class transition never carries an xmm Loc
        },
        .spill => |ss| switch (dst) {
            .reg => |dr| .{ .at = at, .kind = .reload, .value = value, .reg = dr, .slot = ss },
            .spill => |ds| .{ .at = at, .kind = .slot_to_slot, .value = value, .slot = ds, .move_from_slot = ss },
            .xmm, .xmm_spill => unreachable,
        },
        .xmm, .xmm_spill => unreachable,
    };
}

/// The xmm analogue of `wimmerGprTransition`. `is_xmm` is set, and
/// `xreg`/`xmove_from` carry the Xmm. `slot_to_slot` expands through the
/// xmm class scratch, xmm15.
fn wimmerXmmTransition(value: Value, src: Loc, dst: Loc, at: u32) SplitAction {
    return switch (src) {
        .xmm => |sr| switch (dst) {
            .xmm => |dr| .{ .at = at, .kind = .move, .value = value, .is_xmm = true, .xreg = dr, .xmove_from = sr },
            .xmm_spill => |ds| .{ .at = at, .kind = .store, .value = value, .is_xmm = true, .xreg = sr, .slot = ds },
            .reg, .spill => unreachable, // an xmm-class transition never carries a gpr Loc
        },
        .xmm_spill => |ss| switch (dst) {
            .xmm => |dr| .{ .at = at, .kind = .reload, .value = value, .is_xmm = true, .xreg = dr, .slot = ss },
            .xmm_spill => |ds| .{ .at = at, .kind = .slot_to_slot, .value = value, .is_xmm = true, .slot = ds, .move_from_slot = ss },
            .reg, .spill => unreachable,
        },
        .reg, .spill => unreachable,
    };
}

/// Map a shared edge-move `wimmer.Location` to an `EdgeLoc`: a
/// class-relative register index or a slot.
fn edgeLocX86(loc: wimmer.Location) EdgeLoc {
    return switch (loc) {
        .reg => |ri| .{ .reg = ri },
        .slot => |s| .{ .slot = s },
    };
}

fn regLessThanX86(_: void, a: Reg, b: Reg) bool {
    return @backingInt(a) < @backingInt(b);
}

/// Translate a finished shared `wimmer.Allocation` into a filled `ctx`
/// (loc_of, segments, actions, edge_moves, def_pos), plus the per-class slot
/// counts and the callee-saved GPR push set. A whole-life value (one
/// segment) lands in `loc_of` exactly as the native allocate would leave it,
/// so the prologue's direct reads and the epilogue behave identically. A
/// genuinely split value lands in `segments`, and the code consumes the
/// shared allocator's already-ordered `walloc.actions` verbatim into
/// `ctx.actions` (one store, reload, move, or slot_to_slot per intra-block
/// boundary, in hazard-free order, see the loop below). The entry-param
/// moves are handled by the same prologue as the default path, since it
/// moves each ABI arg register to the param's location, whatever the
/// allocator chose, so this function imposes no ABI-register requirement.
/// Vectors (128-bit xmm, 256-bit ymm) ride the class-1 maps, with width
/// picked from each value's IR type. This function bails with
/// `error.Unsupported` only on a callee-saved xmm, which would be a model
/// bug, since System V has no callee-saved xmm register.
fn translateAllocationX86(
    allocator: std.mem.Allocator,
    func: *const Function,
    walloc: *const wimmer.Allocation,
    ctx: *Ctx,
    num_slots_out: *u32,
    xmm_slots_out: *u32,
    saved: *std.ArrayList(Reg),
) Error!void {
    // def_pos uses the same single-step numbering the shared allocator and
    // `emitFromAllocation` use (block-param row, one position per
    // instruction, one terminator slot, over every block). `ctx` owns it
    // immediately, so the caller's `defer` frees it on any later failure.
    const nval = func.valueCount();
    const def_pos = try allocator.alloc(u32, nval);
    ctx.def_pos = def_pos;
    @memset(def_pos, 0);
    {
        var pos: u32 = 0;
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

    std.debug.assert(walloc.slot_count_per_class.len == 2);
    num_slots_out.* = walloc.slot_count_per_class[0];
    xmm_slots_out.* = walloc.slot_count_per_class[1];

    var it = walloc.segments.iterator();
    while (it.next()) |e| {
        const value = e.key_ptr.*;
        const wsegs = e.value_ptr.*;
        std.debug.assert(wsegs.len > 0);
        // A vector value, including a 256-bit ymm, rides the same class-1
        // (xmm) maps as a scalar float. Its spill store/reload and
        // reg-to-reg move pick the width from the value's IR type in
        // `emitSplitActionX86` (movups for 128-bit, vmovups for 256-bit),
        // and the edge moves do the same via the `wide` flag set below.
        // Both use unaligned moves, so the existing frame alignment
        // suffices, and no 16- or 32-byte aligned spill slot is required.
        const is_x = isXmm(func, value);
        if (wsegs.len == 1) {
            try ctx.loc_of.put(allocator, value, if (is_x) wimmerXmmLoc(wsegs[0].loc) else wimmerGprLoc(wsegs[0].loc));
            continue;
        }
        const segs = try allocator.alloc(Segment, wsegs.len);
        for (wsegs, 0..) |ws, i| segs[i] = .{ .from = ws.from, .loc = if (is_x) wimmerXmmLoc(ws.loc) else wimmerGprLoc(ws.loc) };
        ctx.segments.put(allocator, value, segs) catch |err| {
            allocator.free(segs);
            return err;
        };
        // The code does not derive the intra-block re-home actions for
        // these transitions here. The shared allocator already emitted them
        // into `walloc.actions`, ordered per same-position cluster into a
        // hazard-free parallel-move sequence (`orderIntraActions`).
        // Consuming that list below, rather than re-deriving raw
        // per-transition actions and policing them with an ad-hoc hazard
        // detector, is what makes the same-position drain always safe.
    }

    // Consume the shared allocator's already-ordered intra-block actions.
    // Each is one primitive transfer at its position (`src -> dst` in the
    // shared per-class `Location` space). The code maps both sides into
    // this backend's `Loc` and turns each one into the matching
    // `SplitAction`. The list is ascending by `at`, with each same-position
    // cluster in hazard-free order, so appending it verbatim and draining
    // in order never clobbers a live value (the retired
    // `wimmerHasSamePosRegHazard`). A cross-block location change does not
    // appear here, since that is an edge move, translated below. Only
    // genuine mid-block re-homes appear.
    for (walloc.actions) |wa| {
        std.debug.assert(wa.class == 0 or wa.class == 1);
        const is_x = wa.class == 1;
        const src = if (is_x) wimmerXmmLoc(wa.src) else wimmerGprLoc(wa.src);
        const dst = if (is_x) wimmerXmmLoc(wa.dst) else wimmerGprLoc(wa.dst);
        const act = if (is_x) wimmerXmmTransition(wa.value, src, dst, wa.at) else wimmerGprTransition(wa.value, src, dst, wa.at);
        try ctx.actions.append(allocator, act);
    }

    // Map the callee-saved GPRs the allocation used to the prologue push
    // set. Class 0 only, since System V has no callee-saved xmm, so a
    // class-1 used-saved register would be a model bug.
    for (walloc.used_callee_saved) |us| {
        if (us.class != 0) return error.Unsupported;
        try saved.append(allocator, @fromBackingInt(@intCast(@as(u4, @intCast(us.reg)))));
    }
    std.mem.sort(Reg, saved.items, {}, regLessThanX86);

    // Control-flow-edge moves: translate each ordered `wimmer.Move` into an
    // `EdgeMove`, keyed by (pred, succ). `emitMoves` replays them when
    // `edge_move_driven` is set.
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
            // A class-1 move of a 256-bit ymm needs vmovups. The width comes
            // from the moved value's IR type. The shared ordering routes
            // every step, including a scratch save, with the value whose
            // bits it transfers, so `wm.value` names the correct width even
            // for a cycle break.
            moves[i] = .{ .class = @intCast(wm.class), .src = edgeLocX86(wm.src), .dst = edgeLocX86(wm.dst), .wide = isWide(func, wm.value) };
        }
        try edge_sets.append(allocator, .{ .pred = wem.pred, .succ = wem.succ, .moves = moves });
    }
    ctx.edge_moves = try edge_sets.toOwnedSlice(allocator);
    ctx.edge_move_driven = true;
}

/// Rewrite `func` in place, so address folding stays sound under the
/// fold-agnostic shared Wimmer allocator. The shared allocator
/// (`wimmer.zig`) reads only the raw IR operands, so for a foldable `p =
/// arith_imm.add(base, imm); load(p)`, it sees `base` used only at the add,
/// lets `base` die there, and reuses its register after it. Emitting the
/// fold (`[base + disp32]`, with the add dropped) would then read a stale
/// register. This rewrite makes the fold visible to the allocator instead
/// of hiding it:
///   1. Repoint every folded load/store's `ptr` operand directly to its
///      fold base, so `wimmer`'s interval build sees `base` used at the
///      load/store position and keeps its live range correct.
///   2. Drop every now-dead address-add, since its result had no use left
///      once the folded ptr uses moved to the base, so the allocator
///      wastes no register on it.
/// `fold` stays consistent for emission: `folds` is keyed by the surviving
/// mem inst and holds the base and offset, so `baseOf` returns the (now
/// raw) ptr, equal to base, and `offOf` returns the displacement. The code
/// removes only dead adds, never a mem inst, so the offsets survive. This
/// runs on the caller's function (a Wimmer caller passes a throwaway
/// copy), after critical-edge splitting and before `wimmer.allocate`. It
/// stays sound across blocks: base dominated the add, and the add
/// dominated the load, so base dominates the load.
fn applyFoldRewriteX86(func: *Function, fold: *const addrfold.Analysis) void {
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
    // Drop the dead adds. Every use of a dead add was a folded ptr use, now
    // repointed to the base, so its result is unused. Assert that before
    // removing it, since a surviving use would mean dropping a live def, a
    // miscompile. Removal order does not matter, since no dead add's
    // result feeds another instruction.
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

/// Compile `func` through the shared Wimmer-Franz allocator, then emit
/// through the same proven `emitFromAllocation`. This path is test-only,
/// additional to the default `compile`. It runs the shared scan,
/// translates its target-independent `Allocation` into a filled `Ctx`, and
/// reuses the existing emission verbatim. It bails with `error.Unsupported`
/// on anything not faithfully translatable (see `translateAllocationX86`),
/// never a silent miscompile. This function takes `func` by mutable
/// pointer, since `splitCriticalEdges` inserts forwarding blocks in place,
/// and a differential caller builds two identical functions and compiles
/// one each way.
pub fn compileFunctionWimmerX86(allocator: std.mem.Allocator, func: *Function) Error!Compiled {
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;
    // f128 data movement (constant, move, spill, memory load and store) is emitted natively
    // as 128-bit xmm traffic. Its arithmetic, compares, and conversions have no SSE form and
    // are lowered to soft-fp libcalls here by the softfp pass, so no f128 arith, compare, or
    // convert reaches emission; any that slips through is rejected per-op rather than
    // miscompiled.
    _ = try ir.softfp.lower(allocator, func);

    // Split critical edges first, mutating `func`, so the shared resolver's
    // no-critical-edge precondition holds, and the RegDescription, scan,
    // and emission all see one CFG. x86 emits edge moves inline, so a
    // forwarding block just carries the shuffle, same as the other
    // backends.
    try ir.critical_edge.splitCriticalEdges(allocator, func);

    var desc = try x86_64RegDescription(allocator, func);
    defer desc.deinit(allocator);
    var walloc = try wimmer.allocate(allocator, func, &desc);
    defer walloc.deinit(allocator);

    var ctx = Ctx{ .func = func };
    defer ctx.loc_of.deinit(allocator);
    defer ctx.code.deinit(allocator);
    defer ctx.fixups.deinit(allocator);
    defer ctx.locals.deinit(allocator);
    defer ctx.pads.deinit(allocator);
    defer ctx.relocs.deinit(allocator);
    defer ctx.lines.deinit(allocator);
    defer ctx.alloca_off.deinit(allocator);
    defer {
        var seg_it = ctx.segments.valueIterator();
        while (seg_it.next()) |s| allocator.free(s.*);
        ctx.segments.deinit(allocator);
    }
    defer ctx.actions.deinit(allocator);
    defer allocator.free(ctx.def_pos);
    defer {
        for (ctx.edge_moves) |es| allocator.free(es.moves);
        allocator.free(ctx.edge_moves);
    }

    var saved: std.ArrayList(Reg) = .empty;
    defer saved.deinit(allocator);
    var num_slots: u32 = 0;
    var xmm_slots: u32 = 0;
    try translateAllocationX86(allocator, func, &walloc, &ctx, &num_slots, &xmm_slots, &saved);
    // The code does not re-sort `ctx.actions`. It came straight from
    // `walloc.actions`, which the shared allocator already orders ascending
    // by `at`, with each same-position cluster in hazard-free order
    // (`orderIntraActions`). An unstable re-sort here would risk scrambling
    // that resolution.
    const frame = try frameLayout(allocator, &ctx, func, num_slots, xmm_slots, saved.items.len);
    return emitFromAllocation(allocator, &ctx, func, frame, saved.items);
}

/// Like `compileFunctionWimmerX86`, but with address-mode folding on: this
/// is the exact pipeline the production entry uses. It analyzes the folds,
/// then `applyFoldRewriteX86` repoints each folded mem op's `ptr` to its
/// base and removes the dead adds in place, so the fold is visible to the
/// fold-blind shared allocator, which reads only raw operands, and `base`
/// stays live to the load/store. The same analysis threads into emission
/// via `ctx.fold`: `folds` is keyed by the surviving mem inst, so `baseOf`
/// returns the (now raw) ptr, equal to base, and `offOf` returns the
/// displacement, consistent with the rewritten IR. The mem inst survives,
/// and only the add is removed, so the offset side-table stays valid. This
/// function is test-only here, since the differential exercises the
/// rewrite. It takes `func` by mutable pointer: `splitCriticalEdges` and
/// `applyFoldRewriteX86` mutate it in place, so a differential caller
/// builds two identical functions and compiles one each way.
pub fn compileFunctionWimmerX86Fold(allocator: std.mem.Allocator, func: *Function) Error!Compiled {
    if (ir.function.functionUsesCompositeF16(func)) return error.Unsupported;
    if (func.blockCount() == 0) return error.Unsupported;

    // Split critical edges first, mutating `func`, matching
    // `compileFunctionWimmerX86`.
    try ir.critical_edge.splitCriticalEdges(allocator, func);

    // Analyze before the rewrite, since it reads the `arith_imm.add` each
    // fold rests on, then rewrite the IR so the fold is visible to the
    // fold-blind shared allocator. `analyze` yields an empty analysis when
    // nothing folds, so this path degrades to
    // `compileFunctionWimmerX86`'s behavior on such a function.
    var fold = try addrfold.analyze(allocator, func, {}, x86_64FoldOffset);
    defer fold.deinit(allocator);
    applyFoldRewriteX86(func, &fold);

    var desc = try x86_64RegDescription(allocator, func);
    defer desc.deinit(allocator);
    const reg_ctx: X86_64RegCtx = .{ .fold = &fold };
    desc.ctx = &reg_ctx;
    var walloc = try wimmer.allocate(allocator, func, &desc);
    defer walloc.deinit(allocator);

    var ctx = Ctx{ .func = func, .fold = &fold };
    defer ctx.loc_of.deinit(allocator);
    defer ctx.code.deinit(allocator);
    defer ctx.fixups.deinit(allocator);
    defer ctx.locals.deinit(allocator);
    defer ctx.pads.deinit(allocator);
    defer ctx.relocs.deinit(allocator);
    defer ctx.lines.deinit(allocator);
    defer ctx.alloca_off.deinit(allocator);
    defer {
        var seg_it = ctx.segments.valueIterator();
        while (seg_it.next()) |s| allocator.free(s.*);
        ctx.segments.deinit(allocator);
    }
    defer ctx.actions.deinit(allocator);
    defer allocator.free(ctx.def_pos);
    defer {
        for (ctx.edge_moves) |es| allocator.free(es.moves);
        allocator.free(ctx.edge_moves);
    }

    var saved: std.ArrayList(Reg) = .empty;
    defer saved.deinit(allocator);
    var num_slots: u32 = 0;
    var xmm_slots: u32 = 0;
    try translateAllocationX86(allocator, func, &walloc, &ctx, &num_slots, &xmm_slots, &saved);
    const frame = try frameLayout(allocator, &ctx, func, num_slots, xmm_slots, saved.items.len);
    return emitFromAllocation(allocator, &ctx, func, frame, saved.items);
}

/// Visit every operand value read by `inst`, calling `f(ctx, value,
/// is_edge_arg)`. The block arguments of an `if` are edge args, since they
/// move along a control edge. Every other operand is an ordinary use. This
/// local walk defines the exact operand set the split-liveness `is_intra`
/// predicate scores, carrying the edge-arg flag that predicate needs.
fn forEachOperand(func: *const Function, inst: ir.function.Inst, fold: *const addrfold.Analysis, ctx: anytype, comptime f: fn (@TypeOf(ctx), Value, bool) void) void {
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
        // A folded load/store attributes its pointer use to the fold base,
        // the add's lhs, not the add's own result, so the base stays live
        // to the mem op, and the dead add's result gets no use. `baseOf`
        // returns the raw ptr when unfolded, the empty analysis, so the
        // non-folding case stays byte-identical. Keeping this local walk in
        // lockstep with the emission's operand reads is what keeps the
        // fold's liveness sound.
        .load => f(ctx, fold.baseOf(func, inst), false),
        .store => |st| {
            f(ctx, st.value, false);
            f(ctx, fold.baseOf(func, inst), false);
        },
        .prefetch => |pf| f(ctx, pf.ptr, false),
        // This backend does not yet expand `va_start` here, but the code
        // still visits it here, so regalloc sees `list` as a use ahead of
        // that.
        .va_start => |vs| f(ctx, vs.list, false),
        .va_arg => |va| f(ctx, va.list, false),
        .va_end => |ve| f(ctx, ve.list, false),
        .dot => |d| {
            f(ctx, d.acc, false);
            f(ctx, d.a, false);
            f(ctx, d.b, false);
        },
        // Never reached: `expandVectorLanes` (wired in `compileWithCaps` above) rewrites
        // every `reduce`/`splat` into `extract`/`arith`/`struct_new` before isel runs.
        // Real arms all the same, matching `dot`'s walk, so a caller that skips the
        // expansion still gets sound liveness instead of an unhandled use.
        .reduce => |red| f(ctx, red.vector, false),
        .splat => |sp| f(ctx, sp.scalar, false),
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

/// Terminator analogue of `forEachOperand`. The `jump` arguments are edge args, the `ret` value is
/// an ordinary operand.
fn forEachTermOperand(func: *const Function, term: ir.function.Terminator, ctx: anytype, comptime f: fn (@TypeOf(ctx), Value, bool) void) void {
    switch (term) {
        .ret => |r| for (r.slice()) |vv| f(ctx, vv, false),
        .jump => |j| for (func.blockArgs(j)) |a| f(ctx, a, true),
    }
}

/// Mark every value that some emitted machine instruction reads from a register, using the
/// same operand lists the register allocator sees. A pure op nobody reads emits nothing, so
/// its own operands do not count as read either.
fn registerReads(allocator: std.mem.Allocator, func: *const Function, reg_ctx: *const X86_64RegCtx) Error![]bool {
    const readers = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(readers);
    @memset(readers, 0);
    const Count = struct {
        fn add(counts: []u32, operand: Value, is_edge_arg: bool) void {
            _ = is_edge_arg;
            counts[@backingInt(operand)] += 1;
        }
    };
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            var operands: [wimmer.max_fused_operands]Value = undefined;
            if (x86_64FusedOperands(reg_ctx, func, inst, &operands)) |count| {
                for (operands[0..count]) |v| readers[@backingInt(v)] += 1;
            } else {
                forEachOperand(func, inst, &empty_fold, readers, Count.add);
            }
        }
        if (func.terminator(block)) |term| forEachTermOperand(func, term, readers, Count.add);
    }

    var work: std.ArrayList(ir.function.Inst) = .empty;
    defer work.deinit(allocator);
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (deadPure(func, inst, readers)) try work.append(allocator, inst);
        }
    }
    while (work.pop()) |inst| {
        var operands: [wimmer.max_fused_operands]Value = undefined;
        const count: u8 = x86_64FusedOperands(reg_ctx, func, inst, &operands) orelse blk: {
            const a = func.opcode(inst);
            switch (a) {
                .arith => |x| {
                    operands[0] = x.lhs;
                    operands[1] = x.rhs;
                    break :blk 2;
                },
                .arith_imm => |x| {
                    operands[0] = x.lhs;
                    break :blk 1;
                },
                .convert => |x| {
                    operands[0] = x.value;
                    break :blk 1;
                },
                else => unreachable,
            }
        };
        for (operands[0..count]) |v| {
            readers[@backingInt(v)] -= 1;
            if (readers[@backingInt(v)] != 0) continue;
            const def = func.definingInst(v) orelse continue;
            if (deadPure(func, def, readers)) try work.append(allocator, def);
        }
    }

    const read = try allocator.alloc(bool, func.valueCount());
    for (readers, read) |n, *r| r.* = n != 0;
    return read;
}

/// A gpr add, shift, or other pure arith whose result no instruction reads.
fn deadPure(func: *const Function, inst: ir.function.Inst, readers: []const u32) bool {
    const result = func.instResult(inst) orelse return false;
    if (readers[@backingInt(result)] != 0 or isXmm(func, result)) return false;
    return switch (func.opcode(inst)) {
        .arith => |a| pureOp(a.op),
        .arith_imm => |a| pureOp(a.op),
        .convert => |c| !isXmm(func, c.value),
        else => false,
    };
}

const CountCtx = struct { target: Value, count: *usize };
fn countOperand(ctx: CountCtx, operand: Value, is_edge_arg: bool) void {
    _ = is_edge_arg;
    if (operand == ctx.target) ctx.count.* += 1;
}

/// Total operand uses of `v` across the whole function (instruction
/// operands, if/jump edge args, and terminators). This backs
/// `fusesIntoNextIf`'s single-use check. It is built on the shared
/// `forEachOperand`/`forEachTermOperand` walkers, the same operand
/// enumeration the local liveness computation uses, so it never drifts
/// from what the allocator considers a use. The code deliberately uses
/// `empty_fold` here rather than a real fold analysis: `fusesIntoNextIf`
/// only ever counts uses of an icmp's boolean result, never a pointer, so
/// address-fold operand rerouting, which only touches load/store pointer
/// operands, is irrelevant to this count either way.
fn countUses(func: *const Function, v: Value) usize {
    var count: usize = 0;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| forEachOperand(func, inst, &empty_fold, CountCtx{ .target = v, .count = &count }, countOperand);
        if (func.terminator(block)) |term| forEachTermOperand(func, term, CountCtx{ .target = v, .count = &count }, countOperand);
    }
    return count;
}

/// Whether the integer `icmp` at `insts[idx]` fuses into an immediately
/// following `@"if"` whose condition it is, and whose only use it is. When
/// it fuses, the code skips the icmp materialization (`cmp`, `setcc`,
/// `movzx`), and the if emits a fused `cmp`, `jcc` on the icmp's operands
/// directly (see `emitIf`). This is the one eligibility predicate shared by
/// the icmp-skip (in `lowerInst`'s `.icmp` arm) and the fused `emitIf`, so
/// the two never disagree: no dangling or doubled compare.
///
/// This predicate is gated to integer/gpr operands, the plain icmp path. A
/// vector icmp (`cmpps` mask) or a float icmp (`ucomiss`/`ucomisd` plus
/// `setcc`) lowers through a different arm entirely and must keep its
/// current materialize-then-test path untouched.
///
/// This predicate itself carries no model gate. Both call sites
/// additionally require `ctx.caps.fuse_cmp_branch` before honoring it, so a
/// model without the fusion falls back to the materialize-then-test path
/// unchanged, byte-identical to before this fold existed.
fn fusesIntoNextIf(func: *const Function, insts: []const ir.function.Inst, idx: usize) bool {
    const cmp = switch (func.opcode(insts[idx])) {
        .icmp => |c| c,
        else => return false,
    };
    // Integer and gpr operands only: isVector and isFloat both route to a
    // different lowering (cmpps mask, or ucomiss/sd plus setcc) that this
    // fold must not touch.
    if (isVector(func, cmp.lhs) or isFloat(func, cmp.lhs)) return false;
    if (idx + 1 >= insts.len) return false; // must be immediately followed by the if
    const cf = switch (func.opcode(insts[idx + 1])) {
        .@"if" => |c| c,
        else => return false,
    };
    const result = func.instResult(insts[idx]) orelse return false;
    if (cf.cond != result) return false; // the if must test exactly this icmp's result
    // Single-use: the boolean is read only by this if's condition. Since the icmp immediately
    // precedes the if and equals cf.cond, a total use-count of exactly 1 means the if's cond is
    // the sole use, so skipping the boolean harms nothing.
    return countUses(func, result) == 1;
}

/// Whether the `if` at `insts[if_idx]` folds a flag-setting arithmetic op
/// into its branch. The arith at `if_idx-2` is a single-use `add`, `sub`,
/// or `bit_and` (register form), or `add`/`sub` (immediate `arith_imm`
/// form), whose result is compared eq/ne against a literal `0` by the icmp
/// at `if_idx-1`. That icmp is itself the single-use condition of this if,
/// meaning the compare-and-branch fold already applies (`fusesIntoNextIf`).
///
/// Unlike aarch64, a plain x86 `add`/`sub`/`and` already sets ZF, and the
/// rest of the flags, as a side effect of computing its result, lowering
/// through `binary`'s flag-setting `encode.add`/`sub`/`andr`, never a
/// flag-silent `lea`. So this predicate does not gate a skip-and-reemit at
/// the arith's own site the way aarch64's does. The arith runs through its
/// normal `.arith`/`.arith_imm` lowering completely unchanged, since
/// neither arm reads this predicate, still materializing its result and
/// leaving ZF set. It is `emitIf`'s fused setup alone that reads this
/// predicate, to emit no compare at all, neither `cmp` nor `test`, and
/// branch directly on the flags the arith already left behind. This is the
/// one eligibility predicate the fold uses, mirroring `fusesIntoNextIf` and
/// aarch64's `fusesArithIntoBranch`.
///
/// `enabled` carries `caps.fuse_arith_branch and caps.fuse_cmp_branch`,
/// since the fold lives inside the compare-and-branch path. A model
/// without either falls back to the plain arith followed by the cmp/test
/// and branch of the unfused `emitIf` path, byte-identical to before this
/// fold existed.
///
/// Scope, bounded for correctness: eq/ne only. ZF equals (result == 0) for
/// the eq/ne relation only. lt/le/gt/ge need SF/OF/CF reasoning tied to the
/// actual compare, which an arith's flags do not reproduce, so they stay on
/// the plain cmp path. The icmp RHS must be a literal `iconst 0`. The op
/// must be register `add`, `sub`, or `bit_and`, or `add`/`sub` in the
/// immediate (`arith_imm`) form. A `bit_and` immediate is excluded,
/// mirroring aarch64's bitmask-immediate exclusion, and is simply
/// unneeded, since the plain path already handles it. Integer and gpr
/// only, since float/vector arith routes through entirely different
/// lowering and never sets integer ZF this way. The arith result must be
/// single-use, so only the icmp reads it, and nothing else depends on its
/// materialization happening at any particular point relative to the
/// icmp.
fn fusesArithIntoBranch(func: *const Function, insts: []const ir.function.Inst, if_idx: usize, enabled: bool) bool {
    if (!enabled) return false;
    if (if_idx < 2) return false; // need the arith at if_idx-2 and the icmp at if_idx-1
    // The compare-and-branch fold must already apply: the icmp at if_idx-1 is a single-use,
    // integer/gpr icmp that is exactly this if's condition (see `fusesIntoNextIf`).
    if (!fusesIntoNextIf(func, insts, if_idx - 1)) return false;
    const cmp = func.opcode(insts[if_idx - 1]).icmp; // an icmp, per fusesIntoNextIf
    // eq/ne only: ZF equals (result == 0), exactly these two relations.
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
    // Integer and gpr only. A float/vector arith routes through a
    // different lowering entirely and never leaves ZF meaningfully set for
    // this fold.
    if (isVector(func, arith_result) or isFloat(func, arith_result)) return false;
    // Other readers of the result, such as the next trip of a loop, keep the arith emitted as a
    // plain flag-setting instruction. A pointer result is left out, since an address may fold.
    if (func.types.type_kind(func.valueType(arith_result)) == .ptr) return false;
    return switch (func.opcode(arith_inst)) {
        .arith => |a| a.op == .add or a.op == .sub or a.op == .bit_and,
        // Only add/sub in the immediate form. A bit_and immediate stays
        // on the plain path, mirroring aarch64's bitmask-immediate
        // exclusion. x86's `aluImm` could encode it, but narrowing the
        // fold's surface keeps this port a direct match to the reference.
        .arith_imm => |a| a.op == .add or a.op == .sub,
        else => false,
    };
}

/// Lay out the alloca region. Each `alloca` result gets a naturally
/// aligned byte offset, relative to the region base, recorded in `map`.
/// This function returns the region's size.
fn computeAllocaSlots(allocator: std.mem.Allocator, func: *const Function, map: *std.AutoHashMapUnmanaged(Value, u32)) Error!u32 {
    var cur: u32 = 0;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            switch (func.opcode(inst)) {
                .alloca => |al| {
                    cur = alignUp(cur, typeAlign(func, al.elem));
                    try map.put(allocator, func.instResult(inst).?, cur);
                    cur += typeSize(func, al.elem);
                },
                else => {},
            }
        }
    }
    return cur;
}

fn alignUp(v: u32, a: u32) u32 {
    return (v + a - 1) & ~(a - 1);
}

/// The storage size of a type in bytes (for sizing an alloca slot).
fn typeSize(func: *const Function, ty: ir.types.Type) u32 {
    return switch (func.types.type_kind(ty)) {
        .bool => 1,
        .int => |i| (@as(u32, i.bits) + 7) / 8,
        .ptr => 8,
        .float => |f| switch (f) {
            .f16 => 2, // a 2-byte IEEE half in memory (its in-register form is the f32 widening)
            .f32 => 4,
            .f64 => 8,
            .f128 => 16, // a 16-byte IEEE quad in memory
        },
        .array => |a| @as(u32, @intCast(a.len)) * typeSize(func, a.elem),
        .vector => |v| @as(u32, v.len) * typeSize(func, v.elem),
        else => 8,
    };
}

/// The natural alignment of a type's storage (for alloca slot placement).
fn typeAlign(func: *const Function, ty: ir.types.Type) u32 {
    const sz = switch (func.types.type_kind(ty)) {
        .array => |a| typeSize(func, a.elem), // align an array to its element
        else => typeSize(func, ty),
    };
    return if (sz <= 1) 1 else if (sz <= 2) 2 else if (sz <= 4) 4 else if (sz <= 8) 8 else 16;
}

test "selects a scalar float function (SSE, xmm allocation)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    const p = try func.appendInst(b, t, .{ .arith = .{ .op = .mul, .lhs = s, .rhs = x } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(p) });
    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]); // ends in ret
    var addss = false;
    var mulss = false;
    for (0..code.len - 1) |i| {
        if (code[i] == 0x0F and code[i + 1] == 0x58) addss = true; // addss opcode (any prefix)
        if (code[i] == 0x0F and code[i + 1] == 0x59) mulss = true; // mulss opcode
    }
    try std.testing.expect(addss and mulss); // the float add/mul lowered to SSE
}

test "an f16 function now compiles on x86_64 (F16C, no reject gate)" {
    // The f16 rejection gate was replaced with real F16C lowering. A function that adds two f16
    // values must now compile: it emits the scalar-single addss followed by the round-to-half
    // pair (vcvtps2ph then vcvtph2ps). Byte-scan the code for both F16C opcode maps.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f16 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const s = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(s) });

    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    var saw_narrow = false; // vcvtps2ph: VEX C4, ..., 0F3A map, opcode 1D
    var saw_widen = false; // vcvtph2ps: VEX C4, ..., 0F38 map, opcode 13
    for (0..code.len) |i| {
        if (code[i] != 0xC4 or i + 4 >= code.len) continue;
        const map = code[i + 1] & 0x1F; // low 5 bits of VEX byte2 are mmmmm
        const op = code[i + 3];
        if (map == 0x03 and op == 0x1D) saw_narrow = true;
        if (map == 0x02 and op == 0x13) saw_widen = true;
    }
    try std.testing.expect(saw_narrow and saw_widen);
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
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]); // ends in ret
}

test "global_addr emits lea [rip+disp32] and a .pcrel_lea reloc at the disp32 field" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const b = try func.appendBlock();
    const g = try func.appendGlobalAddr(b, ptr_t, "g");
    const v = try func.appendInst(b, i8_t, .{ .load = .{ .ptr = g } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var compiled = try compile(allocator, &func);
    defer compiled.deinit(allocator);

    // Exactly one reloc, naming "g", kind `.pcrel_lea` (not the default `.call`).
    try std.testing.expectEqual(@as(usize, 1), compiled.relocs.len);
    const r = compiled.relocs[0];
    try std.testing.expectEqualStrings("g", r.symbol);
    try std.testing.expectEqual(Kind.pcrel_lea, r.kind);

    // The reloc offset lands on a real `lea` (REX.W 8D) whose modrm selects the
    // RIP-relative form (mod=00, rm=101), 3 bytes before the recorded disp32 field.
    try std.testing.expect(r.offset >= 3);
    const rex = compiled.code[r.offset - 3];
    const opcode = compiled.code[r.offset - 2];
    const modrm = compiled.code[r.offset - 1];
    try std.testing.expectEqual(@as(u8, 0x8D), opcode);
    try std.testing.expectEqual(@as(u8, 0x48), rex & 0x48); // REX.W set
    try std.testing.expectEqual(@as(u8, 0x05), modrm & 0xC7); // mod=00, rm=101 (RIP-relative)
    // The placeholder disp32 is zero (patched later by the linker).
    try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, compiled.code[r.offset..][0..4], .little));
}

test "a via_got global_addr emits mov [rip+disp32] and a .got_pcrel reloc (GOT-indirect data import)" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const b = try func.appendBlock();
    const g = try func.appendGlobalAddrGot(b, ptr_t, "g");
    const v = try func.appendInst(b, i8_t, .{ .load = .{ .ptr = g } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var compiled = try compile(allocator, &func);
    defer compiled.deinit(allocator);

    // Exactly one reloc, naming "g", kind `.got_pcrel` (the GOT-indirect data import).
    try std.testing.expectEqual(@as(usize, 1), compiled.relocs.len);
    const r = compiled.relocs[0];
    try std.testing.expectEqualStrings("g", r.symbol);
    try std.testing.expectEqual(Kind.got_pcrel, r.kind);

    // The reloc offset lands on a real `mov r64, [rip+disp32]` (REX.W 8B)
    // whose modrm selects the RIP-relative form (mod=00, rm=101), 3 bytes
    // before the recorded disp32 field. The opcode is `0x8B` (mov, which
    // loads from the GOT slot), not `0x8D` (lea, which would compute the
    // address of the GOT slot itself).
    try std.testing.expect(r.offset >= 3);
    const rex = compiled.code[r.offset - 3];
    const opcode = compiled.code[r.offset - 2];
    const modrm = compiled.code[r.offset - 1];
    try std.testing.expectEqual(@as(u8, 0x8B), opcode);
    try std.testing.expectEqual(@as(u8, 0x48), rex & 0x48); // REX.W set
    try std.testing.expectEqual(@as(u8, 0x05), modrm & 0xC7); // mod=00, rm=101 (RIP-relative)
    // The placeholder disp32 is zero (patched later by the linker to the GOT slot).
    try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, compiled.code[r.offset..][0..4], .little));
}

test "a call's reloc still defaults to .call (existing call sites unaffected by the Reloc.kind field)" {
    const allocator = std.testing.allocator;
    var callee = Function.init(allocator);
    defer callee.deinit();
    {
        const t = try callee.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const b = try callee.appendBlock();
        const x = try callee.appendBlockParam(b, t);
        callee.setTerminator(b, .{ .ret = ir.function.Ret.one(x) });
    }
    var caller = Function.init(allocator);
    defer caller.deinit();
    {
        const t = try caller.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const b = try caller.appendBlock();
        const x = try caller.appendBlockParam(b, t);
        const r = try caller.appendCall(b, t, "callee", &.{x});
        caller.setTerminator(b, .{ .ret = ir.function.Ret.one(r) });
    }
    var compiled = try compile(allocator, &caller);
    defer compiled.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), compiled.relocs.len);
    try std.testing.expectEqual(Kind.call, compiled.relocs[0].kind);
    try std.testing.expectEqualStrings("callee", compiled.relocs[0].symbol);
}

test "a call whose result is returned leaves through a jump, and one whose result is used does not" {
    const allocator = std.testing.allocator;
    for ([_]bool{ true, false }) |tail| {
        var caller = Function.init(allocator);
        defer caller.deinit();
        const t = try caller.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
        const b = try caller.appendBlock();
        const x = try caller.appendBlockParam(b, t);
        const y = try caller.appendBlockParam(b, t);
        const r = try caller.appendCall(b, t, "callee", &.{ y, x });
        const out = if (tail) r else try caller.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = r, .rhs = x } });
        caller.setTerminator(b, .{ .ret = ir.function.Ret.one(out) });
        var compiled = try compile(allocator, &caller);
        defer compiled.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), compiled.relocs.len);
        const opcode = compiled.code[compiled.relocs[0].offset - 1];
        try std.testing.expectEqual(@as(u8, if (tail) 0xE9 else 0xE8), opcode);
        if (tail) try std.testing.expectEqual(@as(usize, compiled.relocs[0].offset + 4), compiled.code.len);
    }
}

test "a call keeps RSP 16-aligned at the call site (movaps-safe host calls)" {
    // A callee that reads its stack with movaps faults on real hardware
    // when the caller's RSP is misaligned. qemu-user does not enforce this,
    // so only a codegen check catches it. Entry RSP is 8 (mod 16), so the
    // prologue frame must be 8 (mod 16) to land calls on a 16 boundary.
    const allocator = std.testing.allocator;
    var callee = Function.init(allocator);
    defer callee.deinit();
    {
        const t = try callee.types.intern(.{ .float = .f32 });
        const b = try callee.appendBlock();
        const a = try callee.appendBlockParam(b, t);
        callee.setTerminator(b, .{ .ret = ir.function.Ret.one(a) });
    }
    var caller = Function.init(allocator);
    defer caller.deinit();
    {
        const t = try caller.types.intern(.{ .float = .f32 });
        const b = try caller.appendBlock();
        const x = try caller.appendBlockParam(b, t);
        const r = try caller.appendCall(b, t, "helper", &.{x});
        caller.setTerminator(b, .{ .ret = ir.function.Ret.one(r) });
    }
    const code = try selectFunction(allocator, &caller);
    defer allocator.free(code);
    const text = try @import("disasm.zig").format(allocator, code);
    defer allocator.free(text);
    const marker = "sub rsp, ";
    const at = std.mem.indexOf(u8, text, marker) orelse return error.NoPrologue;
    const rest = text[at + marker.len ..];
    const end = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    const frame = try std.fmt.parseInt(u32, rest[0..end], 10);
    try std.testing.expectEqual(@as(u32, 8), frame % 16);
}

// ===========================================================================
// System V gives only six registers to integer arguments. An argument past
// the sixth goes in the caller's stack-argument block. `lowerDirectCall` has
// always done this. The `call_indirect` path did not: it answered
// `error.Unsupported`, so a whole module failed to compile. The tests below
// pin the stack-argument block, its 16-byte rounding, and the fact that the
// call target survives the argument placement.
//
// This was invisible on aarch64, which has eight argument registers, so the
// seven-argument shape that a wasm `call_indirect` produces (the wasm
// frontend prepends a hidden context pointer to the wasm parameters) fits in
// registers there.
// ===========================================================================

/// Build a function that calls a pointer parameter with `n` integer arguments
/// (the constants 1 through n) and returns the result. The caller owns the
/// returned code and must free it.
fn indirectCallWithArgs(allocator: std.mem.Allocator, comptime n: usize) Error![]u8 {
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const target = try func.appendBlockParam(b, ptr_t);
    var args: [n]Value = undefined;
    for (&args, 0..) |*a, i| a.* = try func.appendInst(b, t, .{ .iconst = @intCast(i + 1) });
    const r = try func.appendCallIndirect(b, t, target, &args);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(r) });
    return selectFunction(allocator, &func);
}

test "call_indirect with 7 integer args puts the 7th in a 16-byte stack window" {
    const allocator = std.testing.allocator;
    const code = try indirectCallWithArgs(allocator, 7);
    defer allocator.free(code);
    const text = try @import("disasm.zig").format(allocator, code);
    defer allocator.free(text);
    // One stack argument needs 8 bytes, rounded up to 16 so rsp is still
    // 16-aligned at the call. The argument itself sits at the bottom of the
    // window, which is where the callee reads its first stack argument.
    try std.testing.expect(std.mem.indexOf(u8, text, "sub rsp, 16\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "mov qword ptr [rsp], ") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "call r10") != null);
    // System V is caller-cleaned, so the window closes after the call.
    try std.testing.expect(std.mem.indexOf(u8, text, "add rsp, 16\n") != null);
}

test "call_indirect stack args are laid out left to right from [rsp]" {
    // Nine integer arguments: six in registers, three on the stack. 24 bytes
    // round up to a 32-byte window, which keeps rsp 16-aligned at the call.
    // The seventh argument goes to [rsp], the eighth to [rsp + 8], and the
    // ninth to [rsp + 16], so the leftmost stack argument has the lowest
    // address.
    const allocator = std.testing.allocator;
    const code = try indirectCallWithArgs(allocator, 9);
    defer allocator.free(code);
    const text = try @import("disasm.zig").format(allocator, code);
    defer allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "sub rsp, 32\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "add rsp, 32\n") != null);
    const at0 = std.mem.indexOf(u8, text, "mov qword ptr [rsp], ") orelse return error.NoFirstStackArg;
    const at8 = std.mem.indexOf(u8, text, "mov qword ptr [rsp + 8], ") orelse return error.NoSecondStackArg;
    const at16 = std.mem.indexOf(u8, text, "mov qword ptr [rsp + 16], ") orelse return error.NoThirdStackArg;
    try std.testing.expect(at0 < at8 and at8 < at16);
}

test "a call_indirect that fits in the argument registers opens no stack window" {
    // Six integer arguments need no stack block, so the sequence must be
    // exactly what it was before stack arguments existed: no rsp window at
    // all. This is what keeps the common call byte-identical.
    const allocator = std.testing.allocator;
    const code = try indirectCallWithArgs(allocator, 6);
    defer allocator.free(code);
    const text = try @import("disasm.zig").format(allocator, code);
    defer allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "mov qword ptr [rsp], ") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "jmp r10") != null);
}

test "a gp stack argument stored from a slot goes through the scratch" {
    // Six parameters are register args; seven more values are computed from them and passed as the
    // stack args, kept live across the call. Six callee-saved registers cannot hold seven, so at least
    // one must sit in a slot at the call. A slot-resident
    // stack arg reloads into the scratch (r10) and then stores to the argument window, the `.spill`
    // path in `lowerDirectCall`. The companion running test in `tests/cases.zig` checks that the values
    // reach the callee; this one pins the reload that delivers them.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    var a: [13]Value = undefined;
    inline for (0..6) |i| a[i] = try func.appendArithImm(b, t, .add, x, @intCast((i + 1) * 10));
    inline for (0..7) |i| a[6 + i] = try func.appendArithImm(b, t, .add, x, @intCast(i + 1));
    var acc = try func.appendCall(b, t, "callee", &a);
    inline for (0..7) |i| {
        acc = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = a[6 + i] } });
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(acc) });
    const code = try selectFunction(allocator, &func);
    defer allocator.free(code);
    const text = try @import("disasm.zig").format(allocator, code);
    defer allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "mov r10, qword ptr [rsp + ") != null);
}

// ===========================================================================
// Wimmer bridge gap #7: a live-range split whose two adjacent segments are
// both spill slots. `wimmerGprTransition`/`wimmerXmmTransition` now build a
// `.slot_to_slot` action instead of bailing with `error.Unsupported`, and
// `emitSplitActionX86` expands it into a reload-then-store pair through the
// class scratch (gpr `move_scratch`/r11, xmm `xmm_scratch`/xmm15).
//
// A natural Wimmer allocation rarely reaches this shape on x86, for the
// same structural reason aarch64's isel documents at its own
// `.slot_to_slot` tests. `x86_64UseKind` makes every operand use
// `must_have_register` bar a gp call argument past the sixth, which is
// stack-passed and may read from a slot (see its doc comment above), and
// `spillCurrent`'s only two call sites in the shared `wimmer.zig`
// (backend-independent code, not aarch64- or x86-specific) either split a
// value at its own next must-have use, which its next pop is then proven to
// resolve into a register rather than a second self-spill, or fire only when
// `current.start()` is not itself a use. The blocked-register path can also
// demote a whole same-start interval to a slot, which is one segment, not an
// adjacent pair. So a placed value almost always alternates register, slot,
// register, and two adjacent slot segments are rare rather than impossible;
// `emitSplitActionX86` handles them either way.
// This was confirmed empirically against several x86 differential
// candidates (see wimmer_diff.zig's own same-position cluster shape):
// none ever produced a `walloc.actions` entry with both `src` and `dst` as
// `.slot`. So these tests exercise the exact mechanism
// (`emitSplitActionX86`'s `.slot_to_slot` arm) directly with a hand-built
// `SplitAction`, the same way aarch64's isel tests do, and the same way
// this file's other low-level tests check exact encoded bytes rather than
// routing through a full differential compile.
// ===========================================================================

test "emitSplitActionX86 .slot_to_slot expands to reload+store through the gpr scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var ctx = Ctx{ .func = &func };
    defer ctx.code.deinit(allocator);
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .slot = 5, .move_from_slot = 2 };
    try emitSplitActionX86(allocator, &ctx, act);

    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try expected.appendSlice(allocator, encode.movFromStack(move_scratch, slotDisp(2)).slice());
    try expected.appendSlice(allocator, encode.movToStack(slotDisp(5), move_scratch).slice());
    try std.testing.expectEqualSlices(u8, expected.items, ctx.code.items);
}

test "emitSplitActionX86 .slot_to_slot expands to reload+store through the xmm scratch for a scalar float" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f64 });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var ctx = Ctx{ .func = &func };
    defer ctx.code.deinit(allocator);
    // A non-zero `xmm_base` (as a real frame would have) proves the offset math threads through.
    ctx.xmm_base = 64;
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .is_xmm = true, .slot = 1, .move_from_slot = 3 };
    try emitSplitActionX86(allocator, &ctx, act);

    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try expected.appendSlice(allocator, encode.movupsLoad(xmm_scratch, ctx.xmmDisp(3)).slice());
    try expected.appendSlice(allocator, encode.movupsStore(ctx.xmmDisp(1), xmm_scratch).slice());
    try std.testing.expectEqualSlices(u8, expected.items, ctx.code.items);
}

test "emitSplitActionX86 .slot_to_slot round-trips a full 128-bit vector through the xmm scratch" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = f32_t } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, v4);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var ctx = Ctx{ .func = &func };
    defer ctx.code.deinit(allocator);
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .is_xmm = true, .slot = 7, .move_from_slot = 0 };
    try emitSplitActionX86(allocator, &ctx, act);

    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try expected.appendSlice(allocator, encode.movupsLoad(xmm_scratch, ctx.xmmDisp(0)).slice());
    try expected.appendSlice(allocator, encode.movupsStore(ctx.xmmDisp(7), xmm_scratch).slice());
    try std.testing.expectEqualSlices(u8, expected.items, ctx.code.items);
}

test "emitSplitActionX86 .slot_to_slot round-trips a 256-bit ymm through the xmm scratch with vmovups" {
    // x86, unlike aarch64's 128-bit-only NEON, has a genuine wide-vector
    // `slot_to_slot` case. An 8-lane f32 vector is a 256-bit ymm, so both
    // halves must use vmovups (32 bytes) rather than movups (16 bytes), or
    // the upper 4 lanes would be dropped.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = f32_t } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, v8);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var ctx = Ctx{ .func = &func };
    defer ctx.code.deinit(allocator);
    const act = SplitAction{ .at = 0, .kind = .slot_to_slot, .value = v, .is_xmm = true, .slot = 2, .move_from_slot = 4 };
    try emitSplitActionX86(allocator, &ctx, act);

    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(allocator);
    try expected.appendSlice(allocator, encode.vmovupsLoad(xmm_scratch, ctx.xmmDisp(4)).slice());
    try expected.appendSlice(allocator, encode.vmovupsStore(ctx.xmmDisp(2), xmm_scratch).slice());
    try std.testing.expectEqualSlices(u8, expected.items, ctx.code.items);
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

test "a later compile error preserves low float IR bitcode and attributes" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const source = try func.appendBlockParam(block, u8_t);
    const result = try func.appendInst(block, f32_t, .{ .decode_low_float = .{ .value = source, .format = .f8_e4m3 } });
    try func.addAttr(.{ .value = result }, .{ .custom = .{ .namespace = "test", .key = "preserve", .value = .flag } });
    try func.appendBarrier(block, .workgroup);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    const before = try ir.bitcode.encode(allocator, &func);
    defer allocator.free(before);

    try std.testing.expectError(error.Unsupported, selectFunction(allocator, &func));
    const after = try ir.bitcode.encode(allocator, &func);
    defer allocator.free(after);
    try std.testing.expectEqualSlices(u8, before, after);
}

test "a matmul is refused, not a panic on the result unwrap" {
    // `matmul` has no result. Before `unhandledStatement`, `lowerInst`'s result unwrap was a
    // bare `.?`, so a matmul reaching this backend PANICKED with "attempt to use null value"
    // instead of failing closed. The lowering switch's `else => return error.Unsupported`
    // could not catch it, because the switch sits BELOW the unwrap.
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.intern(.{ .ptr = .global });
    const e = try func.appendBlock();
    const x = try func.appendBlockParam(e, i32_t);
    const a = try func.appendBlockParam(e, ptr_t);
    const b = try func.appendBlockParam(e, ptr_t);
    const c = try func.appendBlockParam(e, ptr_t);
    try func.appendMatmul(e, a, b, c, 4, 4, 4, .int8, false);
    func.setTerminator(e, .{ .ret = ir.function.Ret.one(x) });

    try std.testing.expectError(error.Unsupported, selectFunction(allocator, &func));
}

test "an atomic is rejected, not dropped like a prefetch" {
    // This backend emits no LOCK-prefixed form, so there is no honest lowering. The
    // RESULT-LESS form is the one that matters: it reaches the result unwrap in `lowerInst`,
    // which used to be a bare `.?` that PANICS on a statement instead of failing closed.
    // `unhandledStatement` names it, so the refusal is an error and not a trap.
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

fn commutativeOp(op: ir.function.BinOp) bool {
    return switch (op) {
        .add, .mul, .bit_and, .bit_or, .bit_xor => true,
        else => false,
    };
}

/// Whether `v` is an unsigned 32-bit value whose register always holds it zero-extended to 64
/// bits: the result of a 32-bit ALU op or a 32-bit load, or a block parameter fed only such
/// values, since edge moves copy whole registers. A function argument, a convert or a select may
/// carry stale upper bits, so they do not count.
fn zeroExtendedIn64(func: *const Function, v: Value) bool {
    if (!unsigned32(func, v)) return false;
    if (func.definingInst(v)) |def| return producesZeroUpper(func, def);
    var param_block: ?Block = null;
    var param_index: usize = 0;
    for (1..func.blockCount()) |bi| {
        for (func.blockParams(@fromBackingInt(@intCast(bi))), 0..) |p, index| if (p == v) {
            param_block = @fromBackingInt(@intCast(bi));
            param_index = index;
        };
    }
    const target = param_block orelse return false;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            for ([_]ir.function.Jump{ cf.then, cf.@"else" }) |edge| if (edge.target == target) {
                if (!zeroUpperArg(func, func.blockArgs(edge), param_index)) return false;
            };
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| if (j.target == target) {
                if (!zeroUpperArg(func, func.blockArgs(j), param_index)) return false;
            },
            .ret => {},
        };
    }
    return true;
}

fn zeroUpperArg(func: *const Function, args: []const Value, index: usize) bool {
    if (index >= args.len) return false;
    const arg = args[index];
    if (!unsigned32(func, arg)) return false;
    const def = func.definingInst(arg) orelse return false;
    return producesZeroUpper(func, def);
}

fn unsigned32(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |int| int.signedness == .unsigned and int.bits == 32,
        else => false,
    };
}

fn producesZeroUpper(func: *const Function, def: ir.function.Inst) bool {
    return switch (func.opcode(def)) {
        .arith, .arith_imm => true,
        .load => |l| l.mask == null,
        else => false,
    };
}

/// Whether `v` is passed on an edge to the block parameter `base`.
fn feedsOwnBase(func: *const Function, v: Value, base: Value) bool {
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            for ([_]ir.function.Jump{ cf.then, cf.@"else" }) |edge| if (edgeFeeds(func, edge, v, base)) return true;
        };
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| if (edgeFeeds(func, j, v, base)) return true,
            .ret => {},
        };
    }
    return false;
}

fn edgeFeeds(func: *const Function, edge: ir.function.Jump, v: Value, param: Value) bool {
    const params = func.blockParams(edge.target);
    for (func.blockArgs(edge), 0..) |arg, index| {
        if (arg == v and index < params.len and params[index] == param) return true;
    }
    return false;
}

/// An in-place update `store (load p) op x, p`, three adjacent instructions with the load and
/// the op each read once. x86 runs it as one `op [p], x`.
const Rmw = struct { load: ir.function.Inst, op: ir.function.BinOp, other: ?Value, imm: ?i32 };

/// The update whose store is `insts[idx]`, or null.
fn rmwStore(fold: *const addrfold.Analysis, func: *const Function, insts: []const ir.function.Inst, idx: usize) ?Rmw {
    if (idx < 2 or idx >= insts.len) return null;
    const st = switch (func.opcode(insts[idx])) {
        .store => |s| s,
        else => return null,
    };
    if (st.@"volatile" or st.mask != null or func.isByteOrderTagged(insts[idx])) return null;
    const bits = switch (func.types.type_kind(func.valueType(st.value))) {
        .int => |int| int.bits,
        else => return null,
    };
    if (bits != 8 and bits != 16 and bits != 32 and bits != 64) return null;
    const load_inst = insts[idx - 2];
    const load = switch (func.opcode(load_inst)) {
        .load => |l| l,
        else => return null,
    };
    if (load.ptr != st.ptr or load.@"volatile" or load.mask != null or func.isByteOrderTagged(load_inst)) return null;
    if (fold.offOf(load_inst) != fold.offOf(insts[idx])) return null;
    const loaded = func.instResult(load_inst) orelse return null;
    if (func.valueType(loaded) != func.valueType(st.value)) return null;
    const op_inst = insts[idx - 1];
    if (func.instResult(op_inst) != st.value) return null;
    var rmw: Rmw = switch (func.opcode(op_inst)) {
        .arith => |a| blk: {
            if (a.lhs == loaded and a.rhs != loaded) break :blk .{ .load = load_inst, .op = a.op, .other = a.rhs, .imm = null };
            if (a.rhs == loaded and a.lhs != loaded and a.op != .sub) break :blk .{ .load = load_inst, .op = a.op, .other = a.lhs, .imm = null };
            return null;
        },
        .arith_imm => |a| blk: {
            if (a.lhs != loaded) return null;
            const imm: i32 = std.math.cast(i32, a.imm) orelse if (bits <= 32)
                @bitCast(@as(u32, @truncate(@as(u64, @bitCast(a.imm)))))
            else
                return null;
            break :blk .{ .load = load_inst, .op = a.op, .other = null, .imm = imm };
        },
        else => return null,
    };
    switch (rmw.op) {
        .add, .sub, .bit_and, .bit_or, .bit_xor => {},
        else => return null,
    }
    if (rmw.other) |other| if (foldedImm(func, other, bits > 32)) |imm| {
        rmw.other = null;
        rmw.imm = imm;
    };
    if (countUses(func, loaded) != 1 or countUses(func, st.value) != 1) return null;
    return rmw;
}

/// The register reads of an instruction that is part of an in-place update: the load and the op
/// read nothing, and the store reads the address and the other operand.
fn rmwOperands(fold: *const addrfold.Analysis, func: *const Function, inst: ir.function.Inst, out: *[wimmer.max_fused_operands]Value) ?u8 {
    const offset: usize = switch (func.opcode(inst)) {
        .load => 2,
        .arith, .arith_imm => 1,
        .store => 0,
        else => return null,
    };
    if (func.opcode(inst) == .store) {
        const value_def = func.definingInst(func.opcode(inst).store.value) orelse return null;
        if (func.opcode(value_def) != .arith and func.opcode(value_def) != .arith_imm) return null;
    }
    const at = instPosition(func, inst) orelse return null;
    const rmw = rmwStore(fold, func, at.insts, at.index + offset) orelse return null;
    if (offset != 0) return 0;
    var count: u8 = 0;
    if (sibAddress(func, inst)) |sib| {
        out[0] = sib.base;
        out[1] = sib.index;
        count = 2;
    } else {
        out[0] = func.opcode(inst).store.ptr;
        count = 1;
    }
    if (rmw.other) |other| {
        out[count] = other;
        count += 1;
    }
    return count;
}

fn emitRmw(allocator: std.mem.Allocator, ctx: *Ctx, inst: ir.function.Inst, st: ir.function.Store, rmw: Rmw) Error!void {
    const func = ctx.func;
    const bits = intBits(func, st.value);
    var base: Reg = undefined;
    var index: ?Reg = null;
    var scale: u2 = 0;
    var disp: i32 = @intCast(ctx.fold.offOf(inst));
    if (sibAddress(func, inst)) |sib| {
        base = try ctx.use(allocator, sib.base, scratch2);
        index = try ctx.use(allocator, sib.index, scratch1);
        scale = sib.scale;
        disp += sib.disp;
        // A spilled register operand reloads into scratch1, so fold the index in first.
        if (rmw.other) |other| if (ctx.loc(other) != .reg and ctx.loc(sib.index) != .reg) {
            try ctx.put(allocator, encode.memIndexedLea(scratch2, base, index.?, scale));
            base = scratch2;
            index = null;
            scale = 0;
        };
    } else {
        base = try ctx.use(allocator, ctx.fold.baseOf(func, inst), scratch2);
    }
    const prefix: ?u8 = if (bits == 16) 0x66 else null;
    if (rmw.imm) |imm| {
        const digit: u3 = switch (rmw.op) {
            .add => 0,
            .bit_or => 1,
            .bit_and => 4,
            .sub => 5,
            .bit_xor => 6,
            else => unreachable,
        };
        const small = imm >= -128 and imm <= 127;
        const form: encode.MemForm = .{ .prefix = prefix, .w = bits == 64, .op = if (bits == 8) 0x80 else if (small) 0x83 else 0x81 };
        const imm_bytes: u3 = if (bits == 8 or small) 1 else if (bits == 16) 2 else 4;
        try ctx.put(allocator, encode.memIndexedImm(form, digit, base, index, scale, disp, imm, imm_bytes));
        return;
    }
    const reg = try ctx.use(allocator, rmw.other.?, scratch1);
    const op: u8 = switch (rmw.op) {
        .add => 0x01,
        .bit_or => 0x09,
        .bit_and => 0x21,
        .sub => 0x29,
        .bit_xor => 0x31,
        else => unreachable,
    };
    const form: encode.MemForm = .{ .prefix = prefix, .w = bits == 64, .op = if (bits == 8) op - 1 else op, .byte_reg = bits == 8 };
    try ctx.put(allocator, encode.memIndexed(form, @backingInt(reg), base, index, scale, disp));
}

/// A branch on `(x & k) == 0` or `!= 0`, run as one `test`. With `load` set, `x` is a load that
/// only this test reads, and the test reads memory at the load's address.
const TestFold = struct { operand: Value, imm: i64, bits: u16, load: ?ir.function.Inst };

fn testFold(func: *const Function, insts: []const ir.function.Inst, if_idx: usize) ?TestFold {
    if (if_idx < 1 or !fusesIntoNextIf(func, insts, if_idx - 1)) return null;
    const cmp = func.opcode(insts[if_idx - 1]).icmp;
    if (cmp.op != .eq and cmp.op != .ne) return null;
    const zero = func.definingInst(cmp.rhs) orelse return null;
    switch (func.opcode(zero)) {
        .iconst => |c| if (c != 0) return null,
        else => return null,
    }
    if (bitTest(func, cmp) != null) return null;
    if (func.types.type_kind(func.valueType(cmp.lhs)) != .int) return null;
    const and_inst = func.definingInst(cmp.lhs) orelse return null;
    if (std.mem.indexOfScalar(ir.function.Inst, insts[0 .. if_idx - 1], and_inst) == null) return null;
    const x: Value, const k: i64 = switch (func.opcode(and_inst)) {
        .arith => |a| mask: {
            if (a.op != .bit_and) return null;
            const c = func.definingInst(a.rhs) orelse return null;
            break :mask switch (func.opcode(c)) {
                .iconst => |v| .{ a.lhs, v },
                else => return null,
            };
        },
        .arith_imm => |a| if (a.op == .bit_and) .{ a.lhs, a.imm } else return null,
        else => return null,
    };
    if (func.types.type_kind(func.valueType(x)) != .int) return null;
    if (countUses(func, cmp.lhs) != 1) return null;
    const bits = intBits(func, x);
    if (bits > 64) return null;
    const imm: i64 = if (bits == 64) k else k & ((@as(i64, 1) << @intCast(bits)) - 1);
    var fold: TestFold = .{ .operand = x, .imm = imm, .bits = bits, .load = null };
    if (testLoad(func, insts, x, if_idx)) |load| {
        fold.load = load;
        if (memTest(.rax, 0, fold) != null) return fold;
        fold.load = null;
    }
    if (bits == 64 and std.math.cast(i32, imm) == null) return null;
    return fold;
}

/// The load that defines `x` when a test may read its memory in place: only the test reads it,
/// and nothing between the load and the branch writes memory.
fn testLoad(func: *const Function, insts: []const ir.function.Inst, x: Value, if_idx: usize) ?ir.function.Inst {
    const inst = func.definingInst(x) orelse return null;
    const l = switch (func.opcode(inst)) {
        .load => |l| l,
        else => return null,
    };
    if (l.@"volatile" or l.mask != null or sibAddress(func, inst) != null) return null;
    switch (intBits(func, x)) {
        8, 16, 32, 64 => {},
        else => return null,
    }
    const at = std.mem.indexOfScalar(ir.function.Inst, insts[0..if_idx], inst) orelse return null;
    if (countUses(func, x) != 1) return null;
    for (insts[at + 1 .. if_idx]) |between| switch (func.opcode(between)) {
        .iconst, .arith, .arith_imm, .icmp, .convert, .select, .unary, .global_addr, .load, .extract => {},
        else => return null,
    };
    return inst;
}

/// `test [base + disp], imm` for a test fold, or null when the mask has no encoding. A mask
/// inside one byte tests only that byte.
fn memTest(base: Reg, disp: i32, fold: TestFold) ?encode.Inst {
    const bytes: u6 = @intCast(fold.bits / 8);
    for (0..bytes) |j| {
        const shift: u6 = @intCast(j * 8);
        if (fold.imm & ~(@as(i64, 0xFF) << shift) == 0) {
            const lane: i32 = @intCast((fold.imm >> shift) & 0xFF);
            return encode.memIndexedImm(.{ .op = 0xF6 }, 0, base, null, 0, disp + @as(i32, @intCast(j)), lane, 1);
        }
    }
    return switch (fold.bits) {
        16 => encode.memIndexedImm(.{ .prefix = 0x66, .op = 0xF7 }, 0, base, null, 0, disp, @intCast(fold.imm), 2),
        32 => encode.memIndexedImm(.{ .op = 0xF7 }, 0, base, null, 0, disp, @bitCast(@as(u32, @intCast(fold.imm))), 4),
        64 => encode.memIndexedImm(.{ .w = true, .op = 0xF7 }, 0, base, null, 0, disp, std.math.cast(i32, fold.imm) orelse return null, 4),
        else => null,
    };
}

/// Turn each test fold into a compare of its operand with itself, the shape no other analysis
/// reads, and drop the `and` and the load. `tests` maps each compare to its fold for emission.
fn applyTestFolds(allocator: std.mem.Allocator, func: *Function, tests: *std.AutoHashMapUnmanaged(ir.function.Inst, TestFold)) Error!void {
    for (0..func.blockCount()) |bi| {
        const list = func.blockInstsMut(@fromBackingInt(@intCast(bi)));
        if (list.items.len < 2) continue;
        const last = list.items.len - 1;
        if (func.opcode(list.items[last]) != .@"if") continue;
        const fold = testFold(func, list.items, last) orelse continue;
        const icmp_inst = list.items[last - 1];
        const cmp = &func.opcodeMut(icmp_inst).icmp;
        const and_inst = func.definingInst(cmp.lhs).?;
        const operand = if (fold.load) |load| func.opcode(load).load.ptr else fold.operand;
        cmp.lhs = operand;
        cmp.rhs = operand;
        try tests.put(allocator, icmp_inst, fold);
        for ([_]?ir.function.Inst{ and_inst, fold.load }) |gone| {
            const inst = gone orelse continue;
            const at = std.mem.indexOfScalar(ir.function.Inst, list.items, inst).?;
            _ = list.orderedRemove(at);
        }
    }
}

fn emitTestFold(allocator: std.mem.Allocator, ctx: *Ctx, fold: TestFold) Error!void {
    if (fold.load) |load| {
        const base = try ctx.use(allocator, ctx.fold.baseOf(ctx.func, load), scratch1);
        const disp: i32 = @intCast(ctx.fold.offOf(load));
        try ctx.put(allocator, memTest(base, disp, fold).?);
        return;
    }
    const r = try ctx.use(allocator, fold.operand, scratch1);
    const imm: i32 = if (fold.bits > 32) @intCast(fold.imm) else @bitCast(@as(u32, @intCast(fold.imm)));
    try ctx.put(allocator, encode.testImm(r, imm, fold.bits > 32));
}

/// A compare of `(mask >> index) & 1` against zero with a constant mask: a set membership test,
/// see the `bitset` pass. x86 runs it as one `bt`, so the shift and the mask are never computed.
const BitTest = struct { mask: i64, index: Value, set: bool };

fn bitTest(func: *const Function, cmp: ir.function.Compare) ?BitTest {
    if (cmp.op != .eq and cmp.op != .ne) return null;
    const zero = func.definingInst(cmp.rhs) orelse return null;
    if (func.opcode(zero) != .iconst or func.opcode(zero).iconst != 0) return null;
    if (intBits(func, cmp.lhs) != 64) return null;
    const and_inst = func.definingInst(cmp.lhs) orelse return null;
    const bit = switch (func.opcode(and_inst)) {
        .arith_imm => |a| if (a.op == .bit_and and a.imm == 1) a else return null,
        else => return null,
    };
    const shr_inst = func.definingInst(bit.lhs) orelse return null;
    const shr = switch (func.opcode(shr_inst)) {
        .arith => |a| if (a.op == .shr) a else return null,
        else => return null,
    };
    const mask_inst = func.definingInst(shr.lhs) orelse return null;
    const mask = switch (func.opcode(mask_inst)) {
        .iconst => |c| c,
        else => return null,
    };
    if (isXmm(func, shr.rhs) or intBits(func, shr.rhs) != 64) return null;
    if (countUses(func, cmp.lhs) != 1 or countUses(func, bit.lhs) != 1) return null;
    return .{ .mask = mask, .index = shr.rhs, .set = cmp.op == .ne };
}

/// Emit the `bt` of a bit test and return the condition that holds when the compare is true.
fn emitBitTest(allocator: std.mem.Allocator, ctx: *Ctx, b: BitTest) Error!encode.Cond {
    const index = try ctx.use(allocator, b.index, scratch1);
    try ctx.put(allocator, encode.movImm64(scratch2, @bitCast(b.mask)));
    try ctx.put(allocator, encode.btReg(scratch2, index));
    return if (b.set) .b else .ae;
}

test "split_cold moves the unexpected side of a hinted branch to the cold part" {
    const allocator = std.testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const work = try func.appendBlock();
    const fail = try func.appendBlock();
    const flag = try func.appendBlockParam(entry, bool_t);
    const x = try func.appendBlockParam(entry, t);
    try func.appendIf(entry, flag, .{ .target = work }, .{ .target = fail });
    const if_inst = func.blockInsts(entry)[func.blockInsts(entry).len - 1];
    try func.setBranchHint(if_inst, true);
    const y = try func.appendArithImm(work, t, .add, x, 1);
    func.setTerminator(work, .{ .ret = ir.function.Ret.one(y) });
    const r = try func.appendCall(fail, t, "report", &.{x});
    const z = try func.appendArithImm(fail, t, .mul, r, 3);
    func.setTerminator(fail, .{ .ret = ir.function.Ret.one(z) });

    var compiled = try compileWithCaps(allocator, &func, .{ .split_cold = true });
    defer compiled.deinit(allocator);
    try std.testing.expect(compiled.cold.len != 0);
    var to_cold: usize = 0;
    for (compiled.relocs) |rel| {
        if (rel.kind == .to_cold) to_cold += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), to_cold);
    try std.testing.expectEqual(@as(usize, 1), compiled.cold_relocs.len);
    try std.testing.expectEqualStrings("report", compiled.cold_relocs[0].symbol);
}
