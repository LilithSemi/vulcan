//! Shared, target-independent Wimmer-Franz register allocator (Wimmer & Franz, CGO 2010).
//! This module owns the ALGORITHM. Each backend owns ENCODING and supplies a `RegDescription`
//! that describes its register model to the allocator.
//!
//! Physical registers are an ABSTRACTION here. The allocator only ever sees a `u16` register
//! INDEX within a class. The backend picks a stable numbering and maps the index back to its
//! own register enum. See each backend's `*RegDescription` for the numbering it picked. For
//! example, aarch64 uses the register's own enum integer value. So gpr class index n names x_n,
//! and fpr class index n names v_n.
//!
//! A value normally occupies ONE register. A backend that supplies `RegDescription.regWidth` may
//! give a value a span of N CONSECUTIVE registers under an alignment, which is what an NVIDIA 64-bit
//! address pair needs. `Location.reg` then names the BASE of the span, and every place the allocator
//! picks, blocks, or compares a register works over the whole span. See `RegWidth`.

const std = @import("std");
const ir = @import("vulcan-ir");

const Value = ir.function.Value;
const Inst = ir.function.Inst;
const Block = ir.function.Block;
const Function = ir.function.Function;
const Terminator = ir.function.Terminator;
const Jump = ir.function.Jump;

/// Interval construction can fail only with an out-of-memory error.
pub const Error = std.mem.Allocator.Error;

/// Where a value lives at a program point: a physical register (a class-relative INDEX) or a
/// spill slot. The value's `classOf` sets the class.
pub const Location = union(enum) { reg: u16, slot: u32 };

/// How many CONSECUTIVE physical registers ONE value occupies, and the alignment its BASE register
/// index must satisfy. The default, one register at any index, is the model every backend used
/// before this type existed.
///
/// A value with `regs = 2, alignment = 2` occupies `R(n)` and `R(n + 1)` with `n` even, which is how
/// an NVIDIA 64-bit address is held. `Location.reg` always names the BASE of the span, and the
/// backend derives the other registers of the span from that base.
///
/// A width above one puts TWO obligations on the backend:
///   1. `RegClass.slot_bytes` must be large enough for the WIDEST value of the class, because a
///      spilled value still gets exactly ONE slot. This is the rule aarch64 already follows to keep
///      a 128-bit vector in a 16-byte slot.
///   2. The class `scratch`, and `scratch2` when it is supplied, must reserve a whole ALIGNED span
///      of that width, because a move the resolver routes through the scratch carries a whole value.
/// `allocate` checks obligation 2 while safety checks are on. Obligation 1 is a byte count the
/// allocator cannot see, so it stays a documented contract.
pub const RegWidth = struct {
    regs: u16 = 1,
    alignment: u16 = 1,
};

/// How many operands `RegDescription.fusedOperands` may report for one instruction. Three is what
/// the NVIDIA multiply-add contraction needs (two multiply sources and one addend), and the buffer
/// is sized above that so a later fusion has room without a shared-module change.
pub const max_fused_operands: usize = 4;

/// Whether an operand use requires a register. A `must_have_register` operand cannot read from a
/// spill slot on this target. This is the safe, conservative default. A `should_have_register`
/// operand may fold or reload from a slot. A target that supports this, for example x86 memory
/// operands, relaxes specific opcodes.
pub const UseKind = enum { must_have_register, should_have_register };

/// One register class, for example gpr or fpr. `allocatable` is the set of physical register
/// INDICES the scan may hand out for this class. `callee_saved` is the subset that needs a
/// prologue save and restore when used. `slot_bytes` is the spill-slot size for a value of this
/// class.
pub const RegClass = struct {
    name: []const u8,
    allocatable: []const u16,
    callee_saved: []const u16,
    slot_bytes: u16,
    // OPTIONAL subset of registers whose CALL clobber only destroys a WIDE value, preserving a
    // NARROW one (a value the backend's `RegDescription.isNarrow` flags). This models an ABI that
    // saves only the low half of certain callee-saved registers across a call: aarch64 AAPCS64
    // preserves the low 64 bits of v8..v15, so a scalar float there survives a call while a 128-bit
    // vector loses its upper half. A value flagged `narrow` therefore does NOT conflict with a call
    // clobber of a register in this set, so it may stay resident across the call. Empty (the default)
    // means every clobber destroys every value, byte-identical to the prior behavior.
    narrow_preserved: []const u16 = &.{},
    // OPTIONAL. When true, a value takes the lowest register outside `callee_saved` that stays free
    // for its whole lifetime, before the one free the longest. A leaf function then saves no register
    // it does not need. False keeps the allocator byte-identical.
    prefer_caller_saved: bool = false,
};

/// A per-class set of register indices clobbered at some point. Used by `CallSite`.
pub const ClassRegs = struct { class: u16, regs: []const u16 };

/// A call at position `pos` clobbers `clobbered`, one `ClassRegs` per affected class. The
/// allocator turns each into a fixed interval, so no value survives the call in a clobbered
/// register.
pub const CallSite = struct { pos: u32, clobbered: []const ClassRegs };

/// An entry parameter, or any value, pre-colored to a fixed physical register of a class. This
/// covers the ABI argument registers at function entry.
pub const FixedAssign = struct { value: Value, class: u16, reg: u16 };

/// A backend's description of its register model for one function. It is built per function
/// because the allocatable sets can differ by function, for example aarch64 leaf vs non-leaf
/// pools. `classOf` and `useKind` receive the backend `ctx`, so they can consult backend helpers.
/// `aarch64RegDescription`, and each backend's builder, allocates the owned slices. Call `deinit`
/// to free them.
pub const RegDescription = struct {
    classes: []const RegClass,
    classOf: *const fn (ctx: *const anyopaque, func: *const Function, v: Value) u16,
    useKind: *const fn (ctx: *const anyopaque, func: *const Function, inst: Inst, operand: Value) UseKind,
    entry_fixed: []const FixedAssign,
    call_sites: []const CallSite,
    scratch: []const u16,
    // OPTIONAL second per-class scratch register, one per class, reserved exactly like `scratch`
    // (never allocatable, no raw edge move touches it). It exists ONLY to break a parallel-move CYCLE
    // that involves a spill slot both a source and a destination on one edge: the cycle value is held
    // here while `scratch` stays free to realize any slot-to-slot memory move drained during the hold.
    // A backend provides it (a spare reserved temp) to let `coalesce_spill_slots` commit on high-
    // pressure functions instead of reverting. Empty (the default) means "not provided": the resolver
    // keeps its single-scratch reg-only cycle break and `coalesceSpillSlots` keeps its revert guard, so
    // a backend without a spare temp (x86-32) is unaffected and byte-identical.
    scratch2: []const u16 = &.{},
    ctx: *const anyopaque,
    // OPTIONAL interference-aware copy coalescing hook. Given a value `v`, return the source value
    // when the instruction that defines `v` is a PURE same-class register copy of that source (a
    // plain `mov`/`fmov` the backend emits with no bit change), else null. The allocator uses it to
    // place a copy destination and its source on one register when the source dies at the copy, so
    // the copy becomes a no-op. Null (the default) keeps the allocator's behavior byte-identical, so
    // a backend that does not opt in is unaffected. Only a case the backend lowers to an EXACT plain
    // copy is safe to report. A widening or narrowing that changes bits must NOT be reported.
    copySource: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) ?Value = null,
    // OPTIONAL destructive-operand coalescing hook. Return an operand that the instruction defining
    // `v` may read from the same register it writes. When that operand dies at the instruction, the
    // allocator may overlap both intervals. Unlike `copySource`, the instruction is still emitted;
    // this only enables normal two-address-style register reuse on a three-address ISA.
    destructiveSource: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) ?Value = null,
    // OPTIONAL second operand for `destructiveSource`, for a commutative instruction that may write
    // over either input. The allocator treats it exactly like the first.
    destructiveAlternate: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) ?Value = null,
    // OPTIONAL narrow-value predicate. Return true when value `v` survives a call clobber of a
    // register in its class's `narrow_preserved` set (i.e. it fits in the preserved low half). On
    // aarch64 this is a SCALAR float (not a 128-bit vector), which AAPCS64 preserves in v8..v15
    // across a call. Consulted once per value at interval-build time to set `Interval.narrow`. Null
    // (the default) flags nothing narrow, byte-identical to the prior behavior.
    isNarrow: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) bool = null,
    // OPTIONAL. True when the instruction that defines `v` writes it after its own clobber takes
    // effect, like a call result, so `v` may take a register that instruction clobbers.
    defAfterClobber: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) bool = null,
    // OPTIONAL. The register an instruction wants `operand` in, such as a call argument register.
    // The scan takes it when it is free for the whole interval.
    useHint: ?*const fn (ctx: *const anyopaque, func: *const Function, inst: Inst, operand: Value) ?u16 = null,
    // OPTIONAL block-argument coalescing. When true, the scan hints a block parameter toward the
    // register of an incoming argument that is already placed, so the edge move that feeds the
    // parameter becomes a same-register no-op the edge resolver drops. A parameter and its incoming
    // argument live in different blocks and never interfere (the argument dies on the edge, before
    // the parameter is born), so this is a pure PREFERENCE, never a correctness change. Combined with
    // `copySource`, it lets a copy chain (source -> convert -> block parameter) collapse onto one
    // register. False (the default) keeps the allocator byte-identical for a backend that does not
    // opt in.
    coalesce_block_params: bool = false,
    // OPTIONAL declaration that the backend can host an edge move on a CRITICAL edge, so the
    // no-critical-edge precondition below does not apply to it.
    //
    // Resolution normally places an edge's moves in one of the two blocks the edge joins, and a
    // critical edge (a multi-successor source feeding a multi-predecessor target) has neither block
    // to spare: moves in the source corrupt the sibling edge, moves in the target corrupt the other
    // predecessor's path. So every caller splits critical edges first and `assertNoCriticalEdges`
    // fails loudly on a wiring mistake.
    //
    // A backend that emits its own per-arm branch sequence has a third place: the arm itself. The
    // NVIDIA backend lays a conditional out as `@P BRA L_then; <else moves>; BRA else; L_then:
    // <then moves>; BRA then`, so each arm's moves sit on a path only that edge takes. Such a
    // backend sets this to skip the check. It is still responsible for realizing, or refusing,
    // `Allocation.needs_resolution`, which is the other half of what the precondition protects.
    // False (the default) keeps the check for every backend that relies on split edges.
    hosts_critical_edge_moves: bool = false,
    // OPTIONAL spill-slot coalescing. When true, after the scan a block parameter that SPILLED shares
    // ONE spill slot with an incoming argument that also spilled, when the two do not interfere. The
    // edge move that fed the parameter then becomes a same-slot no-op the edge resolver drops, so a
    // `ldr scratch,[arg_slot]; str scratch,[param_slot]` pair disappears. Coalescing is interference-
    // checked (two simultaneously live values never share a slot) and guarded so the parallel-move
    // ordering precondition still holds (no slot is both a source and a destination on one edge); if
    // the guard ever fails the whole coalescing is dropped and the byte-identical distinct-slot
    // placement stands. False (the default) keeps the allocator byte-identical for a non-opting backend.
    coalesce_spill_slots: bool = false,
    // OPTIONAL loop-aware reload placement. When a spilled value is reloaded for a use inside a
    // loop that the spilled part enters from outside, the reload moves to the loop entry. The
    // value then stays in its register around the back edge instead of a store and reload each
    // iteration. False (the default) keeps the reload at the use.
    hoist_loop_reloads: bool = false,
    // OPTIONAL relaxed destructive coalescing. A result may reuse its destructive source register
    // when the source range ends at the def, even if the source is live again later, as long as
    // the two never overlap after the def. False keeps the stricter rule that the source dies.
    destructive_holes: bool = false,
    // OPTIONAL multi-register width hook. Return how many CONSECUTIVE registers value `v` occupies
    // and the alignment its base register index must satisfy. It exists because an NVIDIA 64-bit
    // address lives in an EVEN-ALIGNED GPR pair `R(n):R(n + 1)`, the first value in this project that
    // needs more than one architectural register. aarch64 and x86_64 hold a 128-bit vector in ONE
    // register, so they never need it. The hook is read once per value while the intervals are built,
    // and once per entry-parameter pin, so its answer must not change for a value inside one
    // function. Null (the default) gives every value exactly one register at any index, byte-identical
    // to the prior behavior for a backend that does not opt in. Read the `RegWidth` doc comment for
    // the two obligations a width above one puts on the backend.
    regWidth: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) RegWidth = null,
    // OPTIONAL operand-rewrite hook for an instruction the backend FUSES. Return null to leave the
    // IR operand walk alone, which is what every instruction of a backend that does not opt in does.
    // Otherwise fill `out` with the values the MACHINE instruction really reads and return how many
    // (at most `max_fused_operands`); that list then REPLACES the IR operands of `inst` for uses and
    // live ranges.
    //
    // It exists because a fused instruction reads neither more nor less than the IR says, but
    // something DIFFERENT. The NVIDIA multiply-add contraction emits nothing for the multiply and
    // makes the ADD read the multiply's own sources: the IR says the add reads the product, and the
    // machine says it reads the two factors. Both halves of that matter. Left unreported, the
    // factors die at the suppressed multiply and the fused instruction multiplies whatever landed in
    // their registers, with no diagnostic. And the product, counted as a use it is not, holds a
    // register across the fused instruction and blocks the very register the result wants.
    fusedOperands: ?*const fn (ctx: *const anyopaque, func: *const Function, inst: Inst, out: *[max_fused_operands]Value) ?u8 = null,
    // OPTIONAL late-read hook. Return true when `inst` may collect `operand` after issue. The
    // allocator then keeps the operand live until the instruction result's first use in this
    // block, where the result dependency proves that the instruction completed. If the result has
    // no local use, the operand stays live to the block boundary. This prevents a later value from
    // overwriting a decoupled instruction's source register while the instruction is in flight.
    lateRead: ?*const fn (ctx: *const anyopaque, func: *const Function, inst: Inst, operand: Value) bool = null,
    // OPTIONAL keep-alive hook. Return a position when `v` must stay live up to and including it
    // although no IR instruction reads `v` there, for example a register that hardware reads by
    // number. The position uses this module's numbering. The range adds no use, so the value may
    // leave its register where nothing reads it.
    extraLiveRange: ?*const fn (ctx: *const anyopaque, func: *const Function, v: Value) ?u32 = null,
    // OPTIONAL. When true, a value takes the lowest register that stays free for its whole lifetime
    // instead of the one free the longest. This reuses registers early and keeps the highest
    // register in use low, which a target that declares its register count needs. False keeps the
    // allocator byte-identical.
    prefer_low_registers: bool = false,

    /// Free every owned slice the backend builder allocated: each class's `allocatable` and
    /// `callee_saved`, the `classes` slice, each call site's per-class `regs` and its `clobbered`
    /// slice, the `call_sites` slice, `entry_fixed`, and `scratch`. Class names and `ctx` are
    /// static, so they are not owned.
    pub fn deinit(self: *RegDescription, allocator: std.mem.Allocator) void {
        for (self.classes) |c| {
            allocator.free(c.allocatable);
            allocator.free(c.callee_saved);
            if (c.narrow_preserved.len > 0) allocator.free(c.narrow_preserved);
        }
        allocator.free(self.classes);
        for (self.call_sites) |cs| {
            for (cs.clobbered) |cr| allocator.free(cr.regs);
            allocator.free(cs.clobbered);
        }
        allocator.free(self.call_sites);
        allocator.free(self.entry_fixed);
        allocator.free(self.scratch);
        if (self.scratch2.len > 0) allocator.free(self.scratch2);
        self.* = undefined;
    }
};

// ===========================================================================
// Lifetime intervals (BUILDINTERVALS, Wimmer & Franz Fig 4).
//
// A value's lifetime is a set of half-open live RANGES with HOLES between the
// regions where it is dead, plus the positions it is USED at. Physical
// registers are constrained by FIXED intervals: one per call-clobbered
// register (blocking it over each call) and one per entry parameter (pinning
// its ABI register at function entry). No allocation happens here. The scan
// step that follows consumes these intervals.
//
// Position numbering matches the aarch64 backend's `linearize` EXACTLY, so the
// `RegDescription.call_sites` positions, built with that same numbering, line
// up. Blocks are walked in block-index order 0..nblocks (NOT reverse-post
// order). A block's parameter row shares the block's start position, then adds
// 1 per instruction and 1 for the terminator slot. Blocks are numbered
// contiguously: `block_from[bi+1] == block_to[bi]`.
// ===========================================================================

/// A half-open live range `[from, to)`. A value live over disjoint ranges has HOLES between them.
pub const Range = struct { from: u32, to: u32 };

/// A use of a value at position `pos` with the register requirement the backend reported.
pub const UsePos = struct { pos: u32, kind: UseKind };

/// One lifetime interval. A VALUE interval (`fixed_reg == null`) describes where an SSA value is
/// live and used. A FIXED interval (`fixed_reg != null`) blocks a physical register over its
/// ranges. A call-clobber fixed interval carries `value == null`. An entry-parameter fixed
/// interval keeps `value` set to the pinned parameter, so the scan can honor the ABI hint.
pub const Interval = struct {
    value: ?Value,
    class: u16,
    fixed_reg: ?u16,
    ranges: []Range, // ascending, disjoint, merged
    uses: []UsePos, // ascending by `pos`
    location: ?Location = null, // filled by the scan, null here
    // For a value interval that is a COALESCABLE COPY DESTINATION, the source value the backend's
    // `copySource` reported. It means: the instruction that defines this value is a pure register
    // copy of `copy_src` in the same class (a plain `mov`/`fmov` that changes no bits). When the
    // source dies AT the copy (its last live position is this value's def), the allocator may place
    // both on ONE register, which turns the copy into a no-op the backend elides. Null for a
    // non-copy value, and for every backend that does not set `RegDescription.copySource`.
    copy_src: ?Value = null,
    // An input the defining instruction may safely alias with this result. The instruction remains
    // real code; sharing merely chooses Rd == Rn when the input dies at the definition.
    destructive_src: ?Value = null,
    destructive_alt: ?Value = null,
    // For a VALUE interval, true when the backend's `RegDescription.isNarrow` flagged this value as
    // one that survives a clobber of a `RegClass.narrow_preserved` register (e.g. a scalar float in
    // aarch64 v8..v15, whose low 64 bits AAPCS64 preserves across a call). A narrow value may stay
    // register-resident across such a clobber. Inherited by split children. False by default.
    narrow: bool = false,
    // For a FIXED call-clobber interval, true when its register is in the class's `narrow_preserved`
    // set, so the clobber spares a `narrow` value. False by default (a full clobber, or a value
    // interval).
    preserves_narrow: bool = false,
    // For a VALUE interval, true when its defining instruction writes it after that instruction's
    // clobber, so the clobber at its first position does not cut it.
    def_after_clobber: bool = false,
    // For a VALUE interval, the register its first hinted use wants it in.
    use_hint: ?u16 = null,
    // How many CONSECUTIVE registers this interval occupies, and the alignment its base register
    // must meet. Both come from the backend's `RegDescription.regWidth` for the interval's value.
    // They stay 1 and 1 for every backend that does not opt in, and for a CALL-CLOBBER fixed
    // interval, which always blocks exactly one register. An ENTRY-PARAMETER fixed interval carries
    // the width of the parameter it pins, so the pin blocks the whole span. A split child inherits
    // both from its parent, because a split cuts a lifetime and never changes a value's width.
    regs: u16 = 1,
    reg_align: u16 = 1,
    /// True for an interval `splitInterval` created. The value has an EARLIER piece, so it already
    /// has a location the store can read at the split point. False for an interval `buildIntervals`
    /// made, which is the value's first piece and holds no location before its own start.
    split_child: bool = false,
    // True for an interval a split cut short, so a later piece of the same value follows it. Such
    // an interval does not end its value, so no copy or destructive result may take its register.
    has_tail: bool = false,
    /// For a SPILLED interval whose value must reach memory BEFORE the interval starts: the position
    /// the store is emitted at, in place of the interval's own start. A reload-at-use split leaves a
    /// register holding the value for exactly the position of a must-have use, and a fixed clobber
    /// destroys that register the instant the use is over, so the store goes IN FRONT of the
    /// clobbering instruction, not behind it. Null for every other interval.
    store_at: ?u32 = null,

    /// The interval's first live position. Programmer error to call on an empty interval.
    pub fn start(self: *const Interval) u32 {
        std.debug.assert(self.ranges.len > 0);
        return self.ranges[0].from;
    }

    /// The interval's half-open end (one past its last live position).
    pub fn end(self: *const Interval) u32 {
        std.debug.assert(self.ranges.len > 0);
        return self.ranges[self.ranges.len - 1].to;
    }

    /// Whether `pos` falls inside one of the interval's live ranges.
    pub fn covers(self: *const Interval, pos: u32) bool {
        for (self.ranges) |r| {
            if (r.from <= pos and pos < r.to) return true;
        }
        return false;
    }

    /// The first use at position `>= pos` (Wimmer's `>=` convention), or null if none remain.
    pub fn firstUseAfter(self: *const Interval, pos: u32) ?u32 {
        for (self.uses) |u| {
            if (u.pos >= pos) return u.pos;
        }
        return null;
    }

    /// The first position both intervals cover (their earliest overlap), or null if they never
    /// overlap. Used by the scan's `freeUntilPos`. Both range lists are ascending and disjoint, so a
    /// two-pointer merge finds the earliest intersection.
    pub fn nextIntersection(self: *const Interval, other: *const Interval) ?u32 {
        var i: usize = 0;
        var j: usize = 0;
        while (i < self.ranges.len and j < other.ranges.len) {
            const a = self.ranges[i];
            const b = other.ranges[j];
            const lo = @max(a.from, b.from);
            const hi = @min(a.to, b.to);
            if (lo < hi) return lo;
            // Advance whichever range ends first. It cannot intersect any later range of the other.
            if (a.to < b.to) i += 1 else j += 1;
        }
        return null;
    }
};

/// Free the interval slice and every interval's owned `ranges`/`uses`.
pub fn freeIntervals(allocator: std.mem.Allocator, intervals: []Interval) void {
    for (intervals) |iv| {
        allocator.free(iv.ranges);
        allocator.free(iv.uses);
    }
    allocator.free(intervals);
}

fn rangeLessThan(_: void, a: Range, b: Range) bool {
    return a.from < b.from;
}

/// Sort `ranges` ascending and merge overlapping OR touching ranges in place, leaving disjoint
/// ranges with holes where the value is dead. `[a, b)` and `[b, c)` touch and merge into `[a, c)`.
fn normalizeRanges(ranges: *std.ArrayList(Range)) void {
    if (ranges.items.len == 0) return;
    std.mem.sort(Range, ranges.items, {}, rangeLessThan);
    var w: usize = 0;
    for (ranges.items) |r| {
        if (w > 0 and r.from <= ranges.items[w - 1].to) {
            // Overlap or adjacency: extend the previous range.
            if (r.to > ranges.items[w - 1].to) ranges.items[w - 1].to = r.to;
        } else {
            ranges.items[w] = r;
            w += 1;
        }
    }
    ranges.shrinkRetainingCapacity(w);
}

/// Visit every operand VALUE of `inst`, calling `f(ctx, value, is_edge_arg)`. Edge arguments (the
/// values passed to a successor's block parameters by an `if`) are flagged so callers can treat them
/// as uses in the PREDECESSOR. Independent reimplementation of the backend's operand walk over the
/// target-independent `Opcode` set (exhaustive, so a new opcode forces an update here).
fn visitOperands(func: *const Function, inst: Inst, ctx: anytype, comptime f: fn (@TypeOf(ctx), Value, bool) void) void {
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            f(ctx, a.ptr, false);
            f(ctx, a.value, false);
            if (a.compare) |c| f(ctx, c, false);
        },
        // A barrier carries no Value operand to visit.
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
        .load => |l| {
            f(ctx, l.ptr, false);
            if (l.mask) |m| f(ctx, m, false);
        },
        .store => |st| {
            f(ctx, st.value, false);
            f(ctx, st.ptr, false);
            if (st.mask) |m| f(ctx, m, false);
        },
        .prefetch => |pf| f(ctx, pf.ptr, false),
        .va_start => |vs| f(ctx, vs.list, false),
        .va_arg => |va| f(ctx, va.list, false),
        .va_end => |ve| f(ctx, ve.list, false),
        .dot => |d| {
            f(ctx, d.acc, false);
            f(ctx, d.a, false);
            f(ctx, d.b, false);
        },
        .reduce => |red| f(ctx, red.vector, false),
        .splat => |sp| f(ctx, sp.scalar, false),
        .matmul => |mm| {
            f(ctx, mm.a, false);
            f(ctx, mm.b, false);
            f(ctx, mm.c, false);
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

/// Visit every operand VALUE of a terminator. A `.ret` value is an ordinary operand, a `.jump`'s
/// arguments are edge arguments (uses in this block, flowing into the successor's parameters).
fn visitTermOperands(func: *const Function, term: Terminator, ctx: anytype, comptime f: fn (@TypeOf(ctx), Value, bool) void) void {
    switch (term) {
        .ret => |r| for (r.slice()) |vv| f(ctx, vv, false),
        .jump => |j| for (func.blockArgs(j)) |a| f(ctx, a, true),
    }
}

/// Build the lifetime intervals the scan consumes: one interval per value that is ever live (with
/// ranges, holes, and use positions), plus fixed intervals for physical registers (call clobbers
/// from `desc.call_sites` and entry parameters from `desc.entry_fixed`). The caller owns the result
/// and must release it with `freeIntervals`.
pub fn buildIntervals(allocator: std.mem.Allocator, func: *const Function, desc: *const RegDescription) Error![]Interval {
    const nblocks = func.blockCount();
    const nval = func.valueCount();

    // --- Per-block numbering + per-value scratch ---
    const block_from = try allocator.alloc(u32, nblocks);
    defer allocator.free(block_from);
    const block_to = try allocator.alloc(u32, nblocks);
    defer allocator.free(block_to);
    const def_pos = try allocator.alloc(u32, nval);
    defer allocator.free(def_pos);
    const is_def = try allocator.alloc(bool, nval);
    defer allocator.free(is_def);
    @memset(def_pos, 0);
    @memset(is_def, false);

    // Per-value range and use builders. Ranges are appended raw, and possibly overlapping, then
    // normalized once at the end. A raw append plus a single sort and merge is simpler than an
    // incremental insert-and-merge step, and it gives the same disjoint result.
    const range_lists = try allocator.alloc(std.ArrayList(Range), nval);
    defer allocator.free(range_lists);
    for (range_lists) |*rl| rl.* = .empty;
    defer for (range_lists) |*rl| rl.deinit(allocator);
    const use_lists = try allocator.alloc(std.ArrayList(UsePos), nval);
    defer allocator.free(use_lists);
    for (use_lists) |*ul| ul.* = .empty;
    defer for (use_lists) |*ul| ul.deinit(allocator);

    const LateRead = struct {
        operand: Value,
        result: Value,
        block: u32,
        producer_pos: u32,
    };
    var late_reads: std.ArrayList(LateRead) = .empty;
    defer late_reads.deinit(allocator);

    // Liveness sets use one bit per value. Dense boolean matrices made every fixpoint edge scan
    // one byte at a time and used eight times the storage needed for the same information.
    const words_per_block = std.math.divCeil(usize, nval, 64) catch unreachable;
    const defined = try allocator.alloc(u64, nblocks * words_per_block);
    defer allocator.free(defined);
    const used = try allocator.alloc(u64, nblocks * words_per_block);
    defer allocator.free(used);
    @memset(defined, 0);
    @memset(used, 0);

    // Successor lists, driving the liveness fixpoint (from `if` instructions and `jump` terminators).
    const succ = try allocator.alloc(std.ArrayList(u32), nblocks);
    defer allocator.free(succ);
    for (succ) |*s| s.* = .empty;
    defer for (succ) |*s| s.deinit(allocator);

    // The context threaded through the operand walk while gathering uses and ranges.
    const Gather = struct {
        allocator: std.mem.Allocator,
        func: *const Function,
        desc: *const RegDescription,
        used_row: []u64,
        range_lists: []std.ArrayList(Range),
        use_lists: []std.ArrayList(UsePos),
        block_from: u32,
        pos: u32,
        inst: Inst,
        term_kind: bool, // true when visiting a terminator (no `inst`, default kind)
        block: u32,
        result: ?Value,
        late_reads: *std.ArrayList(LateRead),
        err: ?Error = null,

        fn visit(self: *@This(), v: Value, is_edge_arg: bool) void {
            const vi = @backingInt(v);
            self.used_row[vi / 64] |= @as(u64, 1) << @intCast(vi % 64);
            const kind: UseKind = if (is_edge_arg)
                // An edge argument feeds a successor block parameter through the parallel move the
                // resolver realizes on the edge. That move can load from or store to a spill slot
                // (orderMoves routes a slot end through the class scratch), so an edge argument does
                // NOT need a register. Marking it should_have lets a high-pressure loop back-edge
                // leave a carried value in a slot instead of demanding a register for EVERY carried
                // value at the single terminator position, a demand no register-poor target (i386,
                // x86_64) can satisfy once the value count passes the register file size.
                .should_have_register
            else if (self.term_kind)
                // A ret value normally goes to its ABI return register at the block boundary, so it
                // needs a register. The exception is a value whose class has NO allocatable register
                // (a memory-resident class, for example riscv64/i386 binary128, which lives in a
                // stack slot and moves into its ABI location, a GPR pair or the stack, only at the
                // ret): it can never occupy a register, so a `must_have_register` demand would be
                // unsatisfiable. The terminator emitter reads it straight from its slot, so mark it
                // `should_have_register` instead. Non-empty classes are unaffected (byte-identical).
                (if (self.desc.classes[self.desc.classOf(self.desc.ctx, self.func, v)].allocatable.len == 0) UseKind.should_have_register else .must_have_register)
            else
                self.desc.useKind(self.desc.ctx, self.func, self.inst, v);
            self.use_lists[vi].append(self.allocator, .{ .pos = self.pos, .kind = kind }) catch |e| {
                self.err = e;
            };
            // A use makes the value live from its block's start up to and including the use position.
            self.range_lists[vi].append(self.allocator, .{ .from = self.block_from, .to = self.pos + 1 }) catch |e| {
                self.err = e;
            };
            if (!self.term_kind and self.result != null and self.desc.lateRead != null and
                self.desc.lateRead.?(self.desc.ctx, self.func, self.inst, v))
            {
                self.late_reads.append(self.allocator, .{
                    .operand = v,
                    .result = self.result.?,
                    .block = self.block,
                    .producer_pos = self.pos,
                }) catch |e| {
                    self.err = e;
                };
            }
        }
    };

    // --- Pass A: number positions, record defs, gather uses + use-ranges, build the CFG. ---
    var pos: u32 = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        block_from[bi] = pos;
        for (func.blockParams(block)) |p| {
            const pi = @backingInt(p);
            def_pos[pi] = pos;
            is_def[pi] = true;
            defined[bi * words_per_block + pi / 64] |= @as(u64, 1) << @intCast(pi % 64);
        }
        pos += 1;
        for (func.blockInsts(block)) |inst| {
            var g = Gather{
                .allocator = allocator,
                .func = func,
                .desc = desc,
                .used_row = used[bi * words_per_block ..][0..words_per_block],
                .range_lists = range_lists,
                .use_lists = use_lists,
                .block_from = block_from[bi],
                .pos = pos,
                .inst = inst,
                .term_kind = false,
                .block = @intCast(bi),
                .result = func.instResult(inst),
                .late_reads = &late_reads,
            };
            // What the MACHINE instruction reads, which a fusing backend may report as a different
            // list from the IR operands. See `RegDescription.fusedOperands`.
            var fused: [max_fused_operands]Value = undefined;
            const fused_len: ?u8 = if (desc.fusedOperands) |hook| hook(desc.ctx, func, inst, &fused) else null;
            if (fused_len) |n| {
                std.debug.assert(n <= max_fused_operands);
                for (fused[0..n]) |fv| g.visit(fv, false);
            } else {
                visitOperands(func, inst, &g, Gather.visit);
            }
            if (g.err) |e| return e;
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                try succ[bi].append(allocator, @backingInt(cf.then.target));
                try succ[bi].append(allocator, @backingInt(cf.@"else".target));
            }
            if (func.instResult(inst)) |r| {
                const ri = @backingInt(r);
                def_pos[ri] = pos;
                is_def[ri] = true;
                defined[bi * words_per_block + ri / 64] |= @as(u64, 1) << @intCast(ri % 64);
            }
            pos += 1;
        }
        const term_pos = pos;
        if (func.terminator(block)) |term| {
            var g = Gather{
                .allocator = allocator,
                .func = func,
                .desc = desc,
                .used_row = used[bi * words_per_block ..][0..words_per_block],
                .range_lists = range_lists,
                .use_lists = use_lists,
                .block_from = block_from[bi],
                .pos = term_pos,
                .inst = undefined,
                .term_kind = true,
                .block = @intCast(bi),
                .result = null,
                .late_reads = &late_reads,
            };
            visitTermOperands(func, term, &g, Gather.visit);
            if (g.err) |e| return e;
            if (term == .jump) try succ[bi].append(allocator, @backingInt(term.jump.target));
        }
        block_to[bi] = term_pos + 1;
        pos += 1;
    }

    // A decoupled instruction has certainly collected its operands once its result is consumed.
    // Keep each late-read operand live to that first local result use. A result with no local use is
    // protected through the block boundary, where the target's control-flow schedule drains it.
    for (late_reads.items) |late| {
        const bi: usize = late.block;
        var until = block_to[bi] - 1;
        const result_uses = use_lists[@backingInt(late.result)].items;
        for (result_uses) |use| {
            if (use.pos > late.producer_pos and use.pos < block_to[bi]) {
                until = use.pos;
                break;
            }
        }
        try range_lists[@backingInt(late.operand)].append(allocator, .{
            .from = block_from[bi],
            .to = until + 1,
        });
    }

    if (desc.extraLiveRange) |hook| {
        for (0..nval) |v| {
            if (!is_def[v]) continue;
            const until = hook(desc.ctx, func, @fromBackingInt(@intCast(v))) orelse continue;
            if (until < def_pos[v] or until >= pos) continue;
            var bi: usize = 0;
            while (until >= block_to[bi]) bi += 1;
            used[bi * words_per_block + v / 64] |= @as(u64, 1) << @intCast(v % 64);
            try range_lists[v].append(allocator, .{ .from = block_from[bi], .to = until + 1 });
        }
    }

    // --- Liveness fixpoint: live_out[b] is the union of successors' live_in. live_in[b] is used[b]
    // union (live_out[b] minus defined[b]). Back-edges make a loop header's live-in flow into the
    // body's live-out, so loop-carried values stay live across the whole body with no separate
    // loop pass. A block parameter is `defined` in its block, so it is never live-in from an edge.
    // The edge ARGUMENT that feeds it is `used` in the predecessor. The computation is monotonic,
    // so the fixpoint terminates. ---
    const live_in = try allocator.alloc(u64, nblocks * words_per_block);
    defer allocator.free(live_in);
    const live_out = try allocator.alloc(u64, nblocks * words_per_block);
    defer allocator.free(live_out);
    @memset(live_in, 0);
    @memset(live_out, 0);
    if (nblocks > 0 and nval > 0) {
        var changed = true;
        while (changed) {
            changed = false;
            var b: usize = nblocks;
            while (b > 0) {
                b -= 1;
                for (succ[b].items) |s| {
                    for (0..words_per_block) |word_index| {
                        const out_index = b * words_per_block + word_index;
                        const next = live_out[out_index] | live_in[@as(usize, s) * words_per_block + word_index];
                        if (next != live_out[out_index]) {
                            live_out[out_index] = next;
                            changed = true;
                        }
                    }
                }
                for (0..words_per_block) |word_index| {
                    const index = b * words_per_block + word_index;
                    const next = live_in[index] | ((used[index] | live_out[index]) & ~defined[index]);
                    if (next != live_in[index]) {
                        live_in[index] = next;
                        changed = true;
                    }
                }
            }
        }
    }

    // --- Pass B: every value live-out of a block is live across that whole block. ---
    for (0..nblocks) |bi| {
        for (0..words_per_block) |word_index| {
            var word = live_out[bi * words_per_block + word_index];
            while (word != 0) {
                const bit: usize = @intCast(@ctz(word));
                const value_index = word_index * 64 + bit;
                if (value_index < nval) try range_lists[value_index].append(allocator, .{ .from = block_from[bi], .to = block_to[bi] });
                word &= word - 1;
            }
        }
    }

    // --- Pass C: normalize, clamp each range set to start at the value's single def, and ensure a
    // dead def (defined, never used, not live-out) still gets a minimal [def, def+1) range. ---
    for (0..nval) |v| {
        if (is_def[v] and range_lists[v].items.len == 0) {
            try range_lists[v].append(allocator, .{ .from = def_pos[v], .to = def_pos[v] + 1 });
        }
        normalizeRanges(&range_lists[v]);
        if (range_lists[v].items.len == 0) continue;
        if (is_def[v]) {
            // In SSA a value is not live before its single def, which lies in its earliest range.
            const first = &range_lists[v].items[0];
            if (first.from <= def_pos[v] and def_pos[v] < first.to) {
                first.from = def_pos[v];
            } else {
                // Defensive path: the def is reachable but every use of the value lies in an
                // unreachable block, so its ranges were built entirely from the dead region and the
                // earliest one does not contain the def. This is only reachable when a caller skipped
                // `ir.reachable.neutralizeUnreachable` (which empties dead blocks so no such range is
                // ever built). Degrade the value to a single dead-def range instead of crashing: drop
                // the dead-region ranges and keep only [def, def+1). For an all-reachable function the
                // invariant always holds, so this branch is never taken and the output is unchanged.
                range_lists[v].clearRetainingCapacity();
                try range_lists[v].append(allocator, .{ .from = def_pos[v], .to = def_pos[v] + 1 });
            }
        }
    }

    const use_hints = try allocator.alloc(?u16, nval);
    defer allocator.free(use_hints);
    @memset(use_hints, null);
    if (desc.useHint) |hook| {
        const Hints = struct {
            func: *const Function,
            ctx: *const anyopaque,
            inst: Inst,
            hook: @TypeOf(hook),
            hints: []?u16,

            fn visit(self: *@This(), v: Value, is_edge_arg: bool) void {
                if (is_edge_arg) return;
                const slot = &self.hints[@backingInt(v)];
                if (slot.* == null) slot.* = self.hook(self.ctx, self.func, self.inst, v);
            }
        };
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                var h = Hints{ .func = func, .ctx = desc.ctx, .inst = inst, .hook = hook, .hints = use_hints };
                visitOperands(func, inst, &h, Hints.visit);
            }
        }
    }

    // --- Assemble the result: value intervals first, then fixed intervals. ---
    var result: std.ArrayList(Interval) = .empty;
    errdefer {
        for (result.items) |iv| {
            allocator.free(iv.ranges);
            allocator.free(iv.uses);
        }
        result.deinit(allocator);
    }

    for (0..nval) |v| {
        if (range_lists[v].items.len == 0) continue;
        // Assert the ascending+disjoint invariant and ascending uses (programmer errors otherwise).
        assertRangesSorted(range_lists[v].items);
        assertUsesSorted(use_lists[v].items);
        const rs = try range_lists[v].toOwnedSlice(allocator);
        errdefer allocator.free(rs);
        const us = try use_lists[v].toOwnedSlice(allocator);
        errdefer allocator.free(us);
        const value: Value = @fromBackingInt(@intCast(v));
        const class = desc.classOf(desc.ctx, func, value);
        // Record the copy source when the backend opts into coalescing and reports this value as a
        // pure same-class copy. The same-class guard is defensive: a cross-class copy shares no
        // register pool, so it can never coalesce. Whether the source actually DIES at the copy is
        // checked later, at the allocation and verification sites, from the source's live range.
        var copy_src: ?Value = null;
        if (desc.copySource) |hook| {
            if (hook(desc.ctx, func, value)) |s| {
                if (desc.classOf(desc.ctx, func, s) == class) copy_src = s;
            }
        }
        var destructive_src: ?Value = null;
        if (desc.destructiveSource) |hook| {
            if (hook(desc.ctx, func, value)) |s| {
                if (desc.classOf(desc.ctx, func, s) == class) destructive_src = s;
            }
        }
        var destructive_alt: ?Value = null;
        if (desc.destructiveAlternate) |hook| {
            if (hook(desc.ctx, func, value)) |s| {
                if (desc.classOf(desc.ctx, func, s) == class) destructive_alt = s;
            }
        }
        const narrow = if (desc.isNarrow) |hook| hook(desc.ctx, func, value) else false;
        const def_after_clobber = if (desc.defAfterClobber) |hook| hook(desc.ctx, func, value) else false;
        // The register width is read ONCE here and carried on the interval, so every later site
        // (the scan, the splitter, the resolver, the verifier) reads one answer.
        const width = widthOf(desc, func, value);
        try result.append(allocator, .{
            .value = value,
            .class = class,
            .fixed_reg = null,
            .ranges = rs,
            .uses = us,
            .copy_src = copy_src,
            .destructive_src = destructive_src,
            .destructive_alt = destructive_alt,
            .narrow = narrow,
            .def_after_clobber = def_after_clobber,
            .use_hint = use_hints[v],
            .regs = width.regs,
            .reg_align = width.alignment,
        });
    }

    try appendFixedIntervals(allocator, func, desc, &result);

    return result.toOwnedSlice(allocator);
}

/// Assert `ranges` is ascending and disjoint (holes allowed).
fn assertRangesSorted(ranges: []const Range) void {
    var prev_to: u32 = 0;
    for (ranges, 0..) |r, idx| {
        std.debug.assert(r.from < r.to);
        if (idx > 0) std.debug.assert(r.from > prev_to);
        prev_to = r.to;
    }
}

/// Assert `uses` is ascending by position (equal positions allowed for a doubly-used operand).
fn assertUsesSorted(uses: []const UsePos) void {
    var prev: u32 = 0;
    for (uses, 0..) |u, idx| {
        if (idx > 0) std.debug.assert(u.pos >= prev);
        prev = u.pos;
    }
}

/// A per-(class, register) accumulator for call-clobber fixed intervals.
const FixedKey = struct { class: u16, reg: u16 };

/// Append fixed intervals: one merged interval per call-clobbered physical register (blocking it
/// over each call position) and one per entry parameter (pinning its ABI register at `[0, 1)`, with
/// the parameter value kept as an allocation hint for the scan).
fn appendFixedIntervals(allocator: std.mem.Allocator, func: *const Function, desc: *const RegDescription, result: *std.ArrayList(Interval)) Error!void {
    // Merge call clobbers per (class, reg): each clobbered register gets a [pos, pos+1) range at
    // every call it is live across, collected into a single interval with multiple ranges + holes.
    var keys: std.ArrayList(FixedKey) = .empty;
    defer keys.deinit(allocator);
    var builders: std.ArrayList(std.ArrayList(Range)) = .empty;
    defer {
        for (builders.items) |*b| b.deinit(allocator);
        builders.deinit(allocator);
    }

    for (desc.call_sites) |cs| {
        for (cs.clobbered) |cr| {
            for (cr.regs) |reg| {
                const key = FixedKey{ .class = cr.class, .reg = reg };
                var idx: ?usize = null;
                for (keys.items, 0..) |k, i| {
                    if (k.class == key.class and k.reg == key.reg) {
                        idx = i;
                        break;
                    }
                }
                if (idx == null) {
                    try keys.append(allocator, key);
                    try builders.append(allocator, .empty);
                    idx = builders.items.len - 1;
                }
                try builders.items[idx.?].append(allocator, .{ .from = cs.pos, .to = cs.pos + 1 });
            }
        }
    }

    for (keys.items, 0..) |key, i| {
        normalizeRanges(&builders.items[i]);
        assertRangesSorted(builders.items[i].items);
        const rs = try builders.items[i].toOwnedSlice(allocator);
        errdefer allocator.free(rs);
        const us = try allocator.alloc(UsePos, 0);
        errdefer allocator.free(us);
        const preserves_narrow = containsReg(desc.classes[key.class].narrow_preserved, key.reg);
        try result.append(allocator, .{
            .value = null,
            .class = key.class,
            .fixed_reg = key.reg,
            .ranges = rs,
            .uses = us,
            .preserves_narrow = preserves_narrow,
        });
    }

    // Entry parameters: each arrives in a fixed ABI register at function entry. Represented as a
    // fixed interval over `[0, 1)` on that register, tagged with the parameter value so the scan can
    // honor the pre-color. `fixed_reg != null` marks it as a fixed interval regardless of `value`.
    for (desc.entry_fixed) |ef| {
        const rs = try allocator.alloc(Range, 1);
        errdefer allocator.free(rs);
        rs[0] = .{ .from = 0, .to = 1 };
        const us = try allocator.alloc(UsePos, 0);
        errdefer allocator.free(us);
        // The pin covers the parameter's WHOLE register span. A two-register parameter pinned at
        // `R(n)` owns `R(n)` and `R(n + 1)` at entry, so a pin that blocked only the base would let
        // the scan hand `R(n + 1)` to another value that is live at entry.
        const width = widthOf(desc, func, ef.value);
        try result.append(allocator, .{
            .value = ef.value,
            .class = ef.class,
            .fixed_reg = ef.reg,
            .ranges = rs,
            .uses = us,
            .regs = width.regs,
            .reg_align = width.alignment,
        });
    }
}

// ===========================================================================
// The linear scan (LINEARSCAN, Wimmer & Franz Fig 5) plus TRYALLOCATEFREEREG
// (Fig 6), extended with ALLOCATEBLOCKEDREG (Fig 7), SPLITINTERVAL, and
// spill-slot assignment. The scan now handles register pressure. When no
// whole register is free, it splits live ranges and spills, so a value may
// span MULTIPLE intervals with different locations. The output is the full
// `Allocation` the later resolution and emission steps consume: its
// per-value multi-segment map, per-class slot counts, and
// `used_callee_saved`.
// ===========================================================================

/// One placement of a value: from position `from`, the value lives at `loc`. A value that never
/// splits has a single segment. The splitter produces multi-segment values.
pub const Segment = struct { from: u32, loc: Location };

/// A data move the resolver emits: move `src` to `dst` within `class`. `value` is the IR value
/// whose bits this move transfers. It is carried so a backend can look up its type and pick the
/// width-appropriate move, store, or load, for example x86 movups for a 128-bit vector vs vmovups
/// for 256-bit. It is populated for EVERY move, including the scratch cycle-break and
/// slot-to-slot routing steps. Each of these routes one specific value's bits through the class
/// scratch. aarch64 and riscv64 emit their vector moves at a fixed width, so they ignore this
/// field.
pub const Move = struct {
    src: Location,
    dst: Location,
    class: u16,
    value: Value,
    /// The move immediately follows this value's defining instruction in the predecessor IR.
    coalesce_result: bool = false,
    /// The source value has no live range at the successor entry. Backends may combine this with
    /// machine-level adjacency and entry proofs to retarget a producer across an empty block.
    source_dead: bool = false,
    /// No value occupies the destination register at any other successor entry of this
    /// predecessor. A backend may execute this edge move before a flag-based conditional branch:
    /// the untaken edge cannot observe the clobber.
    destination_free_other_edges: bool = false,
};

/// An intra-block spill, reload, or move the resolver emits at position `at`. A same-position
/// CLUSTER of these is a parallel move: all sources read from the pre-instruction state, and all
/// destinations are written. So `buildAllocation` orders each cluster through the SAME routine the
/// control-flow edges use, `orderMoves`. Every source is read before it is overwritten, register
/// cycles are broken through the class scratch, and a slot-to-slot shuffle is expanded through the
/// scratch too. `value` carries the IR value whose bits the action transfers, so a width-aware
/// backend can pick the move, store, or load form. It survives the scratch routing, since each
/// step carries the routed value. Draining the resulting list in order is hazard-free.
pub const Action = struct {
    at: u32,
    kind: enum { store, reload, move },
    class: u16,
    src: Location,
    dst: Location,
    value: Value,
};

/// The parallel move set on a control-flow edge: resolution and block-param moves. Unused here.
pub const EdgeMoves = struct { pred: Block, succ: Block, moves: []Move };

/// A callee-saved physical register that the allocation actually used, so the prologue must save it.
pub const UsedSaved = struct { class: u16, reg: u16 };

/// The register allocation result. The scan fills `segments`, one register segment per value,
/// `slot_count_per_class`, all zero until something spills, and `used_callee_saved`. The
/// remaining fields belong to later processing steps and stay empty here.
pub const Allocation = struct {
    segments: std.AutoHashMapUnmanaged(Value, []Segment) = .empty,
    actions: []Action = &.{},
    edge_moves: []EdgeMoves = &.{},
    slot_count_per_class: []u32 = &.{},
    used_callee_saved: []UsedSaved = &.{},
    /// True when some value's location CHANGES across a block boundary. This is a segment
    /// transition whose two sides fall in different blocks. Realizing that change needs a
    /// control-flow-edge move, the job of cross-block resolution. The intra-block `actions` here
    /// do NOT cover it. A backend that emits from this allocation before resolution runs must bail
    /// when this flag is set, rather than silently drop the edge move. This is false for a
    /// single-block function, or any function whose every value keeps one location per block.
    needs_resolution: bool = false,

    /// Free every owned slice: each value's segment slice and the map itself, the action slice, each
    /// edge's move slice and the edge slice, the per-class slot counts, and the used-saved slice.
    pub fn deinit(self: *Allocation, allocator: std.mem.Allocator) void {
        var it = self.segments.iterator();
        while (it.next()) |e| allocator.free(e.value_ptr.*);
        self.segments.deinit(allocator);
        allocator.free(self.actions);
        for (self.edge_moves) |em| allocator.free(em.moves);
        allocator.free(self.edge_moves);
        allocator.free(self.slot_count_per_class);
        allocator.free(self.used_callee_saved);
        self.* = undefined;
    }
};

/// `allocate`'s failure modes: out of memory, or `error.Unsupported` when a single position demands
/// more simultaneous must-have registers than the class has. This bail is deliberate. It matches
/// the OLD allocator's "too many live params" rejection of the same shape. The splitter handles
/// every OTHER register-pressure case by splitting and spilling. This is the residual case where
/// nothing is left to split.
pub const AllocateError = Error || error{Unsupported};

/// A free-until position meaning "never conflicts". Program positions never reach it.
const infinity: u32 = std.math.maxInt(u32);

/// The widest physical register index the freeUntilPos bookkeeping supports. aarch64 uses 0..31,
/// and the NVIDIA GPR file reaches R254, so the fixed-size scan arrays are sized for the widest
/// register file any backend has. A backend does NOT pay for the whole array: `regLimit` gives one
/// function the bound its own description reaches, and every scan loop stops there. See `regLimit`.
const max_phys_regs: usize = 256;

/// One past the highest register index the scan can touch for ONE function. Every fixed-size scan
/// array is `max_phys_regs` wide, but a backend whose classes hand out 32 registers must not pay for
/// 256: a loop over the whole array made the aarch64 allocator twice as slow when the array grew for
/// NVIDIA. This RECOMPUTES the bound from the description and the built intervals, so a class that
/// grows, or a fixed pin that reaches higher, cannot leave a stale bound behind.
///
/// It covers every index the scan writes or reads: each class pool, both scratch sets, and the whole
/// span of each fixed interval (an entry-parameter pin owns its parameter's full register span).
/// A register above the bound is never a candidate, so stopping there drops only registers the scan
/// would have skipped, and the pick is unchanged.
fn regLimit(intervals: []const Interval, desc: *const RegDescription) usize {
    var m: usize = 0;
    for (desc.classes) |c| {
        for (c.allocatable) |r| m = @max(m, @as(usize, r) + 1);
    }
    for (desc.scratch) |r| m = @max(m, @as(usize, r) + 1);
    for (desc.scratch2) |r| m = @max(m, @as(usize, r) + 1);
    for (intervals) |*iv| {
        const fr = iv.fixed_reg orelse continue;
        m = @max(m, @as(usize, fr) + iv.regs);
    }
    return @min(m, max_phys_regs);
}

fn intervalStartLessThan(_: void, a: *Interval, b: *Interval) bool {
    return a.start() < b.start();
}

/// The physical register an interval currently occupies. A fixed interval blocks its `fixed_reg`.
/// A placed value interval lives in its assigned register. It is a programmer error to call this
/// on an unplaced or spilled value interval, since the scan keeps every active or inactive value
/// in a register.
fn assignedReg(it: *const Interval) u16 {
    if (it.fixed_reg) |fr| return fr;
    return switch (it.location.?) {
        .reg => |r| r,
        .slot => unreachable,
    };
}

/// True iff `set` contains `reg`.
fn containsReg(set: []const u16, reg: u16) bool {
    for (set) |x| if (x == reg) return true;
    return false;
}

fn spanTouches(set: []const u16, base: usize, regs: u16) bool {
    for (base..base + regs) |r| if (containsReg(set, @intCast(r))) return true;
    return false;
}

/// The register width value `v` occupies, from the backend's optional `regWidth` hook. A backend
/// that does not supply the hook gets one register at any index, which is what every backend but
/// NVIDIA needs.
fn widthOf(desc: *const RegDescription, func: *const Function, v: Value) RegWidth {
    const hook = desc.regWidth orelse return .{};
    const w = hook(desc.ctx, func, v);
    // A width of zero holds no bits, and an alignment of zero divides nothing. Both are programmer
    // errors in the backend, not runtime faults, so they assert.
    std.debug.assert(w.regs >= 1);
    std.debug.assert(w.alignment >= 1);
    return w;
}

/// True iff the register spans `[base_a, base_a + regs_a)` and `[base_b, base_b + regs_b)` share at
/// least one register. This is the WHOLE-SPAN test that replaces a base-only equality compare. A
/// check that tests only the base lets a two-register value sit on top of its neighbor, which is a
/// silent wrong-answer bug, so every interference site uses this.
fn spansOverlap(base_a: u16, regs_a: u16, base_b: u16, regs_b: u16) bool {
    return base_a < base_b +| regs_b and base_b < base_a +| regs_a;
}

/// True iff `[base, base + regs)` is a legal placement for a value of this alignment: the base meets
/// the alignment, the span fits inside `limit` (the scan bound `regLimit` gave this function), and
/// every register of the span is in the candidate set. When `evictable` is given, every register of
/// the span must be evictable too. For a one-register value with alignment 1 this reduces to the
/// candidate (and evictable) flag of the single register, which is what the scan tested before
/// multi-register values existed.
fn spanPlaceable(
    is_candidate: *const [max_phys_regs]bool,
    evictable: ?*const [max_phys_regs]bool,
    limit: usize,
    base: usize,
    regs: u16,
    alignment: u16,
) bool {
    // The modulo is skipped for the alignment of one every backend but NVIDIA uses, and that
    // NVIDIA uses for every value but an address. An integer division per candidate register per
    // interval is the dominant cost of the scan on a 251-register file.
    if (alignment != 1 and base % alignment != 0) return false;
    if (base + regs > limit) return false;
    for (base..base + regs) |r| {
        if (!is_candidate[r]) return false;
        if (evictable) |e| {
            if (!e[r]) return false;
        }
    }
    return true;
}

/// The minimum of `arr` over the register span `[base, base + regs)`. A span is only as free, or as
/// unblocked, as its most constrained register. The caller checks `spanPlaceable` first, so the span
/// is in range.
fn spanMin(arr: *const [max_phys_regs]u32, base: usize, regs: u16) u32 {
    var m: u32 = infinity;
    for (base..base + regs) |r| {
        if (arr[r] < m) m = arr[r];
    }
    return m;
}

/// The earliest position at which the call-clobber `fixed` interval genuinely forces `current` out
/// of its register: a clobber point `c` that `current` holds a register ACROSS, i.e. it `covers(c)`
/// and `covers(c + 1)`. A value that merely READS an operand at the call (`covers(c)` but dead at
/// `c + 1`) is not forced out, because the operand read happens before the call clobbers registers.
/// This is the half-open-numbering analogue of the backend's `spansCall`, and it is what keeps a
/// call ARGUMENT in a caller-saved register from being spuriously spilled. Null if the clobber never
/// cuts across `current`. Programmer error unless `fixed` is a call-clobber interval (`value` null).
fn fixedClobberConflict(current: *const Interval, fixed: *const Interval) ?u32 {
    std.debug.assert(fixed.value == null);
    // A NARROW value survives a clobber that only preserves the low half (aarch64: a scalar float in
    // a v8..v15 whose low 64 bits AAPCS64 keeps across a call). Such a value stays register-resident
    // across the call, so the clobber never forces it out. A WIDE value (e.g. a 128-bit vector) is
    // NOT flagged narrow and still conflicts, since the call destroys its upper half.
    if (fixed.preserves_narrow and current.narrow) return null;
    for (fixed.ranges) |r| {
        var c = r.from;
        while (c < r.to) : (c += 1) {
            if (current.def_after_clobber and !current.split_child and c == current.start()) continue;
            if (current.covers(c) and current.covers(c + 1)) return c;
        }
    }
    return null;
}

/// The ABI register `v` is hinted to hold at entry, or null if `v` is not an entry parameter of
/// class `class`. The entry-param fixed interval is a HINT, not a hard block, so the scan may hand
/// the parameter its own ABI register.
fn entryHint(desc: *const RegDescription, v: Value, class: u16) ?u16 {
    for (desc.entry_fixed) |ef| {
        if (ef.class == class and ef.value == v) return ef.reg;
    }
    return null;
}

/// TRYALLOCATEFREEREG (Wimmer & Franz Fig 6), without the splitting tail. Compute `freeUntilPos` for
/// every candidate register of `current`'s class, its class pool plus its entry-param hint
/// register. Clamp it by the active and inactive intervals that occupy those registers, then pick
/// the register free the longest, with ties broken toward a hint. `param_hint`, when set, is the
/// register an incoming argument holds for a block parameter, so the tie breaks toward eliding the
/// edge move. Return that register when it covers `current`'s whole lifetime, otherwise null. A null
/// result means either no register is free at all, or a register is free for a prefix only. Both
/// cases require a split, which this function defers to the blocked-register path.
fn tryAllocateFreeReg(
    current: *const Interval,
    active: []const *Interval,
    inactive: []const *Interval,
    desc: *const RegDescription,
    limit: usize,
    param_hints: []const u16,
    avoid: []const u16,
) ?u16 {
    const class_idx = current.class;
    const class = desc.classes[class_idx];

    // Only `[0, limit)` of each array is initialized, read, or scanned. See `regLimit`.
    var free_until: [max_phys_regs]u32 = undefined;
    var is_candidate: [max_phys_regs]bool = undefined;
    @memset(free_until[0..limit], 0);
    @memset(is_candidate[0..limit], false);
    for (class.allocatable) |r| {
        std.debug.assert(r < limit);
        is_candidate[r] = true;
        free_until[r] = infinity;
    }
    const hint = if (current.value) |v| entryHint(desc, v, class_idx) else null;
    if (hint) |h| {
        // The pin names the BASE of the parameter's span, so every register of that span joins the
        // candidate set. For a one-register value this is the single hinted register, as before.
        var k: u16 = 0;
        while (k < current.regs) : (k += 1) {
            std.debug.assert(h + k < limit);
            is_candidate[h + k] = true;
            free_until[h + k] = infinity;
        }
    }

    // An active interval of this class occupies its register right now (free until position 0). An
    // entry-param fixed interval for `current`'s own value is the hint, not a block, so skip it.
    // When `current` is a copy of an active interval that DIES at the copy, that active interval's
    // register is NOT a block: the one instruction reads it and writes `current`, so sharing the
    // register makes the copy a no-op. Keep the register free for `current` and record it as the
    // preferred (coalesce) register, so the backend elides the move.
    var coalesce_hint: ?u16 = null;
    // The second operand of a commutative op is a fallback, taken only when the first cannot be.
    var alternate_hint: ?u16 = null;
    for (active) |it| {
        if (it.class != class_idx) continue;
        if (sameValue(it, current)) continue;
        const r = assignedReg(it);
        if (copyDiesAt(current, it) or destructiveSourceDiesAt(current, it) or
            (desc.destructive_holes and !it.has_tail and destructiveSourceFreeAfter(current, it)))
        {
            if (r < limit and is_candidate[r]) {
                if (it.value != null and it.value == current.destructive_alt and it.value != current.destructive_src)
                    alternate_hint = r
                else
                    coalesce_hint = r;
            }
            continue;
        }
        if (callOperandFreeAfter(current, it)) continue;
        // A call result is written after the call's own clobber, so only a later clobber cuts it.
        if (it.fixed_reg != null and it.value == null and current.def_after_clobber) {
            if (fixedClobberConflict(current, it)) |x| {
                if (r < limit and is_candidate[r] and x < free_until[r]) free_until[r] = x;
            }
            continue;
        }
        // The occupant holds its WHOLE span right now, so every register of it is busy. Marking only
        // the base would leave the second register of a pair looking free.
        var k: u16 = 0;
        while (k < it.regs) : (k += 1) {
            const rr = r +| k;
            if (rr < limit and is_candidate[rr]) free_until[rr] = 0;
        }
    }
    // An inactive interval of this class has a hole here, so its register is free only until the two
    // ranges next intersect. A call-clobber fixed interval (seeded into `inactive`) uses the
    // read-before-clobber rule so a call ARGUMENT is not treated as conflicting. Same hint exception.
    for (inactive) |it| {
        if (it.class != class_idx) continue;
        if (sameValue(it, current)) continue;
        const r = assignedReg(it);
        if (r >= limit) continue;
        const x = if (it.fixed_reg != null) fixedClobberConflict(current, it) else current.nextIntersection(it);
        if (x) |xx| {
            // The reclaim takes back the occupant's WHOLE span, so clamp every register of it.
            var k: u16 = 0;
            while (k < it.regs) : (k += 1) {
                const rr = r +| k;
                if (rr < limit and is_candidate[rr] and xx < free_until[rr]) free_until[rr] = xx;
            }
        }
    }

    // Pick the register free the longest, preferring a hint that covers the whole interval. Three
    // hints can apply: the copy-coalesce hint (a copy destination keeps its source's register), the
    // block-parameter hint (a parameter keeps an incoming argument's register, eliding the edge
    // move), and the entry-parameter hint (a parameter keeps its ABI register). The coalesce hint
    // wins, then the block-parameter hint, then the entry hint. These three never apply to the same
    // value (a copy destination is not a parameter, and only a block-0 parameter has an entry hint).
    // The candidate now is a BASE register, and its span is free only as long as its most
    // constrained register. For the one-register default this is exactly the old per-register scan,
    // in the same ascending order, so the pick is byte-identical.
    var best_free: u32 = 0;
    for (0..limit) |b| {
        if (!spanPlaceable(&is_candidate, null, limit, b, current.regs, current.reg_align)) continue;
        const f = spanMin(&free_until, b, current.regs);
        if (f > best_free) best_free = f;
        // `infinity` is the largest value a span can hold, so no later register can beat it and the
        // rest of the sweep cannot change the answer. Stopping makes the common case, a register
        // free for the whole lifetime, cost the distance to the FIRST free register instead of a
        // pass over the whole file. That matters on a 251-register file and changes nothing: the
        // maximum is the same, and the pick below still starts its own sweep at zero.
        if (best_free == infinity) break;
    }
    if (best_free == 0) return null;
    var chosen: ?u16 = null;
    if (coalesce_hint) |h| {
        if (spanPlaceable(&is_candidate, null, limit, h, current.regs, current.reg_align) and
            spanMin(&free_until, h, current.regs) >= current.end()) chosen = h;
    }
    if (chosen == null) {
        for (param_hints) |h| {
            if (spanPlaceable(&is_candidate, null, limit, h, current.regs, current.reg_align) and
                spanMin(&free_until, h, current.regs) >= current.end())
            {
                chosen = h;
                break;
            }
        }
    }
    if (chosen == null) if (hint) |h| {
        if (spanPlaceable(&is_candidate, null, limit, h, current.regs, current.reg_align) and
            spanMin(&free_until, h, current.regs) >= current.end()) chosen = h;
    };
    if (chosen == null) if (current.use_hint) |h| {
        if (h < limit and spanPlaceable(&is_candidate, null, limit, h, current.regs, current.reg_align) and
            spanMin(&free_until, h, current.regs) >= current.end()) chosen = h;
    };
    if (chosen == null) if (alternate_hint) |h| {
        if (spanPlaceable(&is_candidate, null, limit, h, current.regs, current.reg_align) and
            spanMin(&free_until, h, current.regs) >= current.end()) chosen = h;
    };
    if (chosen == null and class.prefer_caller_saved) {
        for (0..limit) |b| {
            if (!spanPlaceable(&is_candidate, null, limit, b, current.regs, current.reg_align)) continue;
            if (std.mem.indexOfScalar(u16, avoid, @intCast(b)) != null) continue;
            if (spanTouches(class.callee_saved, b, current.regs)) continue;
            if (spanMin(&free_until, b, current.regs) >= current.end()) {
                chosen = @intCast(b);
                break;
            }
        }
    }
    if (chosen == null and desc.prefer_low_registers) {
        for (0..limit) |b| {
            if (!spanPlaceable(&is_candidate, null, limit, b, current.regs, current.reg_align)) continue;
            if (std.mem.indexOfScalar(u16, avoid, @intCast(b)) != null) continue;
            if (spanMin(&free_until, b, current.regs) >= current.end()) {
                chosen = @intCast(b);
                break;
            }
        }
    }
    if (chosen == null) {
        for (0..limit) |b| {
            if (!spanPlaceable(&is_candidate, null, limit, b, current.regs, current.reg_align)) continue;
            if (std.mem.indexOfScalar(u16, avoid, @intCast(b)) != null) continue;
            if (spanMin(&free_until, b, current.regs) == best_free) {
                chosen = @intCast(b);
                break;
            }
        }
    }
    if (chosen == null) {
        for (0..limit) |b| {
            if (!spanPlaceable(&is_candidate, null, limit, b, current.regs, current.reg_align)) continue;
            if (spanMin(&free_until, b, current.regs) == best_free) {
                chosen = @intCast(b);
                break;
            }
        }
    }
    const reg = chosen.?;

    // A span free at least to `current.end()` (half-open) covers the whole interval. Anything less
    // would need a split, which this function does not do.
    if (best_free >= current.end()) return reg;
    return null;
}

/// True iff `dst` is a coalescable copy of `src`, and `src` DIES at the copy. That is, `dst`'s
/// defining instruction is a pure same-class copy of `src`'s value (the backend reported it through
/// `copySource`), and `src`'s last live position is `dst`'s def position. The single instruction
/// reads `src` and writes `dst`, and their live ranges touch at ONLY that one position (`src` covers
/// `[.., P + 1)`, `dst` covers `[P, ..)`). So placing both on one register makes the copy a no-op the
/// backend elides, with no loss of `src`, which is dead right after. `src` must be a real value
/// interval, not a fixed one. This is the single safety test both the scan and the verifier key off.
fn copyDiesAt(dst: *const Interval, src: *const Interval) bool {
    const cs = dst.copy_src orelse return false;
    if (src.fixed_reg != null or src.has_tail) return false;
    const sv = src.value orelse return false;
    if (cs != sv) return false;
    // Two values can share ONE register span only when they have the same shape. A width or an
    // alignment difference means the two cover different register sets, so placing one on the other
    // would leave part of the wider one on a register the narrower one does not own. Both fields are
    // 1 for a backend with no `regWidth` hook, so this is byte-identical there.
    if (src.regs != dst.regs or src.reg_align != dst.reg_align) return false;
    return src.end() == dst.start() + 1;
}

/// A call result and a value the call reads last. The call reads its operands before it writes the
/// result, so both may use one register.
fn callOperandFreeAfter(dst: *const Interval, src: *const Interval) bool {
    if (!dst.def_after_clobber or dst.split_child) return false;
    if (src.fixed_reg != null or src.value == null) return false;
    if (src.regs != dst.regs or src.reg_align != dst.reg_align) return false;
    const def = dst.start();
    var ends_at_def = false;
    for (src.ranges) |r| {
        if (r.from <= def and r.to == def + 1) ends_at_def = true;
    }
    if (!ends_at_def) return false;
    for (src.ranges) |r| for (dst.ranges) |d| {
        if (@max(r.from, d.from, def + 1) < @min(r.to, d.to)) return false;
    };
    return true;
}

/// Like `destructiveSourceDiesAt`, but the source may live again later: its range ends at the def,
/// and it never overlaps the result after that.
fn destructiveSourceFreeAfter(dst: *const Interval, src: *const Interval) bool {
    if (src.fixed_reg != null) return false;
    const sv = src.value orelse return false;
    if (!isDestructiveOperand(dst, sv)) return false;
    if (src.regs != dst.regs or src.reg_align != dst.reg_align) return false;
    const def = dst.start();
    var ends_at_def = false;
    for (src.ranges) |r| {
        if (r.from <= def and r.to == def + 1) ends_at_def = true;
    }
    if (!ends_at_def) return false;
    for (src.ranges) |r| for (dst.ranges) |d| {
        if (@max(r.from, d.from, def + 1) < @min(r.to, d.to)) return false;
    };
    return true;
}

fn destructiveSourceDiesAt(dst: *const Interval, src: *const Interval) bool {
    if (src.fixed_reg != null or src.has_tail) return false;
    const sv = src.value orelse return false;
    if (!isDestructiveOperand(dst, sv)) return false;
    if (src.regs != dst.regs or src.reg_align != dst.reg_align) return false;
    return src.end() == dst.start() + 1;
}

/// True iff the two intervals are a legitimate copy-coalesce pair: one is a copy destination, the
/// other is its source that dies at the copy. Their only same-register overlap is the single copy
/// position, which is a no-op move, so the verifier accepts them sharing one register. This is the
/// coalescing analogue of `isEntryParamHintPair`.
fn isCopyCoalescePair(a: *const Interval, b: *const Interval) bool {
    return copyDiesAt(a, b) or copyDiesAt(b, a);
}

fn isDestructiveCoalescePair(a: *const Interval, b: *const Interval) bool {
    return destructiveSourceFreeAfter(a, b) or destructiveSourceFreeAfter(b, a) or
        callOperandFreeAfter(a, b) or callOperandFreeAfter(b, a);
}

/// True iff both intervals describe the same value (used to skip a value's own entry-param hint
/// interval while computing `freeUntilPos`).
fn sameValue(a: *const Interval, b: *const Interval) bool {
    const av = a.value orelse return false;
    const bv = b.value orelse return false;
    return av == bv;
}

/// The physical register value `v` is placed in, or null when `v` has no placed register interval
/// yet. Among `v`'s intervals (the original plus any split children), it returns the register of the
/// one placed in a register that lives LATEST (the greatest `end`), which is the register `v` holds
/// as it flows out toward a block edge. It is used only to seed a block-parameter register HINT, so
/// an imprecise pick can cost optimality but never correctness. Fixed intervals are skipped.
fn placedRegOf(intervals: []const Interval, children: []const *Interval, v: Value) ?u16 {
    var best: ?u16 = null;
    var best_end: u32 = 0;
    for (intervals) |*it| {
        if (it.fixed_reg != null) continue;
        if (it.value != v) continue;
        const loc = it.location orelse continue;
        switch (loc) {
            .reg => |r| if (best == null or it.end() >= best_end) {
                best = r;
                best_end = it.end();
            },
            .slot => {},
        }
    }
    for (children) |it| {
        if (it.fixed_reg != null) continue;
        if (it.value != v) continue;
        const loc = it.location orelse continue;
        switch (loc) {
            .reg => |r| if (best == null or it.end() >= best_end) {
                best = r;
                best_end = it.end();
            },
            .slot => {},
        }
    }
    return best;
}

const ValueRelations = std.AutoHashMapUnmanaged(Value, std.ArrayListUnmanaged(Value));

/// Both directions of every block-parameter relation. `param_args` lets a parameter reuse an
/// already-placed incoming argument's register. `arg_params` handles block layouts where the merge
/// block is numbered before its predecessors: a later argument can then reuse the already-placed
/// successor parameter's register.
const ParamRelations = struct {
    param_args: ValueRelations = .empty,
    arg_params: ValueRelations = .empty,
    /// For each argument, the other parameters of an edge it is passed on. Placing the argument
    /// in one of their registers makes the edge copy a cycle.
    arg_siblings: ValueRelations = .empty,

    fn deinit(self: *ParamRelations, allocator: std.mem.Allocator) void {
        freeValueRelations(allocator, &self.param_args);
        freeValueRelations(allocator, &self.arg_params);
        freeValueRelations(allocator, &self.arg_siblings);
    }
};

fn addValueRelation(allocator: std.mem.Allocator, map: *ValueRelations, key: Value, related: Value) Error!void {
    const gop = try map.getOrPut(allocator, key);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    try gop.value_ptr.append(allocator, related);
}

/// Record, for edge `edge`, that each successor parameter receives the argument at the same index.
/// An arity mismatch is an IR invariant break, so this skips it defensively rather than pairing a
/// parameter with the wrong argument.
fn addParamArgEdge(allocator: std.mem.Allocator, func: *const Function, relations: *ParamRelations, edge: Jump) Error!void {
    const params = func.blockParams(edge.target);
    const args = func.blockArgs(edge);
    if (params.len != args.len) return;
    for (params, args) |p, a| {
        try addValueRelation(allocator, &relations.param_args, p, a);
        try addValueRelation(allocator, &relations.arg_params, a, p);
    }
    for (args, 0..) |a, i| {
        for (params, args, 0..) |p, other, j| {
            if (i != j and other != a) try addValueRelation(allocator, &relations.arg_siblings, a, p);
        }
    }
}

/// Build both directions of the block-parameter relations by walking every edge.
fn buildParamRelations(allocator: std.mem.Allocator, func: *const Function) Error!ParamRelations {
    var relations: ParamRelations = .{};
    errdefer relations.deinit(allocator);
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                try addParamArgEdge(allocator, func, &relations, cf.then);
                try addParamArgEdge(allocator, func, &relations, cf.@"else");
            }
        }
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| try addParamArgEdge(allocator, func, &relations, j),
            .ret => {},
        };
    }
    return relations;
}

fn freeValueRelations(allocator: std.mem.Allocator, map: *ValueRelations) void {
    var it = map.valueIterator();
    while (it.next()) |list| list.deinit(allocator);
    map.deinit(allocator);
}

/// The placed registers of the parameters `current` must not land on, see `arg_siblings`.
fn siblingRegs(
    relations: *const ParamRelations,
    intervals: []const Interval,
    children: []const *Interval,
    current: *const Interval,
    out: *[max_phys_regs]u16,
) []const u16 {
    const v = current.value orelse return out[0..0];
    const list = relations.arg_siblings.getPtr(v) orelse return out[0..0];
    var len: usize = 0;
    for (list.items) |related| {
        const r = placedRegOf(intervals, children, related) orelse continue;
        if (std.mem.indexOfScalar(u16, out[0..len], r) == null and len < out.len) {
            out[len] = r;
            len += 1;
        }
    }
    return out[0..len];
}

/// Fill `out` with the distinct registers already assigned to incoming arguments of block parameter
/// `current`, in edge order. The scan processes intervals by ascending start, so arguments from
/// earlier predecessors are available while a not-yet-placed argument, such as one on a loop
/// back-edge, is skipped. The free-register scan tries every returned register. This matters when
/// the first incoming register is fixed, outside the allocation pool, or blocked across the
/// parameter's lifetime but a later incoming register is placeable.
///
fn computeParamHints(
    relations: *const ParamRelations,
    intervals: []const Interval,
    children: []const *Interval,
    current: *const Interval,
    out: *[max_phys_regs]u16,
) []const u16 {
    const v = current.value orelse return out[0..0];
    var len: usize = 0;
    const maps = [_]*const ValueRelations{ &relations.param_args, &relations.arg_params };
    for (maps) |map| {
        const list = map.getPtr(v) orelse continue;
        for (list.items) |related| {
            const r = placedRegOf(intervals, children, related) orelse continue;
            var seen = false;
            for (out[0..len]) |existing| {
                if (existing == r) {
                    seen = true;
                    break;
                }
            }
            if (!seen and len < out.len) {
                out[len] = r;
                len += 1;
            }
        }
    }
    return out[0..len];
}

// ===========================================================================
// SPILL-SLOT COALESCING. The scan hands every spilled interval its own fresh
// slot, so a spilled block parameter and the spilled argument that feeds it
// land on DIFFERENT slots. The edge move for the pair is then a slot-to-slot
// copy, `ldr scratch,[arg_slot]; str scratch,[param_slot]`, two memory ops per
// phi per in-edge. In a high-pressure function with many spilled loop-carried
// phis this dominates the memory traffic. Giving the parameter and its argument
// ONE slot makes the edge move same-slot, and the edge resolver drops a
// same-location move, so the copy vanishes. This mirrors what a graph-coloring
// allocator gets from phi coalescing, extended onto the stack.
//
// Two soundness properties are enforced:
//   1. INTERFERENCE: two values that are simultaneously live never share a
//      slot. A union is rejected unless every interval on one slot is disjoint
//      from every interval on the other. A loop phi and its own back-edge
//      argument, which overlap in the loop body, are correctly NOT coalesced.
//   2. PARALLEL-MOVE PRECONDITION: `orderClassMoves` relies on no spill slot
//      being both a source and a destination on one edge (its cycle-break
//      routes only registers through the scratch). After coalescing this is
//      re-verified over every edge's full move set; if any edge would break it,
//      the WHOLE coalescing is dropped and the byte-identical distinct-slot
//      placement stands.
// Both checks run under the same numbering the scan and resolver use, so the
// coalesced placement is exactly what `buildAllocation` and `resolveDataFlow`
// then consume, with the redundant same-slot moves naturally absent.
// ===========================================================================

/// Union-find representative of `i` with path halving, over the flat per-class slot space.
fn ufFind(parent: []u32, i: u32) u32 {
    var x = i;
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

/// The location value `v` occupies at position `pos`, read from its intervals the way `locationAt`
/// reads a segment list: the location of the interval with the greatest `start()` at or before `pos`.
/// Null when `v` has no interval starting at or before `pos`. `all` holds every value interval
/// (originals plus split children), each with a filled `location`.
fn valueLocAt(all: []const *Interval, v: Value, pos: u32) ?Location {
    var best: ?*const Interval = null;
    for (all) |iv| {
        if (iv.value.? != v) continue;
        if (iv.start() > pos) continue;
        if (best == null or iv.start() > best.?.start()) best = iv;
    }
    if (best) |b| return b.location.?;
    return null;
}

/// True iff the half-open range `[from, to)` meets any live range of `it`, or the EARLY-STORE prefix
/// `it` occupies. An interval with `store_at` writes its slot at that position, so the slot carries
/// the value from there, ahead of the interval's first range.
///
/// The range must not be empty. Both callers pass the early-store prefix `[store_at, start())` of
/// some interval, and `spillCurrent` always sets `store_at` strictly before the start of the
/// interval it sets it on. The assert names that invariant instead of returning a quiet `false` for
/// a range that cannot arise. `verifyIntervals` reports a broken `store_at` as its own violation, so
/// a bad allocation is named there rather than swallowed here.
fn rangeMeetsInterval(from: u32, to: u32, it: *const Interval) bool {
    std.debug.assert(from < to);
    for (it.ranges) |r| {
        if (from < r.to and r.from < to) return true;
    }
    if (it.store_at) |p| {
        if (from < it.start() and p < to) return true;
    }
    return false;
}

/// True iff two intervals hold their slot at the same time. This is `nextIntersection` plus the
/// early-store prefix of either side. A reload-at-use split writes the slot one position in front of
/// the interval, so the slot is busy from there. Reading the ranges alone would let the coalescer
/// hand that slot to a value whose own range ends exactly at the store position, and the early store
/// would then destroy it.
fn slotIntervalsInterfere(a: *const Interval, b: *const Interval) bool {
    if (a.nextIntersection(b) != null) return true;
    if (a.store_at) |pa| {
        if (rangeMeetsInterval(pa, a.start(), b)) return true;
    }
    if (b.store_at) |pb| {
        if (rangeMeetsInterval(pb, b.start(), a)) return true;
    }
    return false;
}

/// True iff the two spill-slot groups (all class-`class` intervals whose slot's representative is
/// `rep_a`, versus `rep_b`) contain a pair of intervals whose live ranges overlap. Such a pair
/// cannot share a slot: they would hold two different live values at once. Reads the pre-rewrite
/// slot numbers still stored in each interval's `location`.
fn slotGroupsInterfere(all: []const *Interval, parent: []u32, class_off: []const u32, class: u16, rep_a: u32, rep_b: u32) bool {
    for (all) |ia| {
        if (ia.class != class) continue;
        const sa = switch (ia.location.?) {
            .slot => |s| s,
            .reg => continue,
        };
        if (ufFind(parent, class_off[class] + sa) != rep_a) continue;
        for (all) |ib| {
            if (ib.class != class) continue;
            const sb = switch (ib.location.?) {
                .slot => |s| s,
                .reg => continue,
            };
            if (ufFind(parent, class_off[class] + sb) != rep_b) continue;
            if (slotIntervalsInterfere(ia, ib)) return true;
        }
    }
    return false;
}

/// Attempt to coalesce, for one edge `pred -> edge.target`, each spilled successor parameter with the
/// spilled argument the predecessor passes for it. `pt` is the predecessor's branch position and `ss`
/// the successor's parameter row, so a location read at `pt` is the argument's placement leaving
/// `pred` and at `ss` the parameter's placement entering the successor. A union is taken only when the
/// two slots are distinct and their groups do not interfere.
fn coalesceEdgeParams(all: []const *Interval, parent: []u32, class_off: []const u32, func: *const Function, desc: *const RegDescription, block_from: []const u32, block_to: []const u32, pred: Block, edge: Jump) void {
    const succ = edge.target;
    const pt = block_to[@backingInt(pred)] - 1;
    const ss = block_from[@backingInt(succ)];
    const params = func.blockParams(succ);
    const args = func.blockArgs(edge);
    if (params.len != args.len) return;
    for (params, args) |p, a| {
        const p_loc = valueLocAt(all, p, ss) orelse continue;
        const a_loc = valueLocAt(all, a, pt) orelse continue;
        const p_slot = switch (p_loc) {
            .slot => |s| s,
            .reg => continue,
        };
        const a_slot = switch (a_loc) {
            .slot => |s| s,
            .reg => continue,
        };
        const c = desc.classOf(desc.ctx, func, p);
        // A parameter and its argument carry the same IR type, so the same class. A mismatch would be
        // an invariant break; skip it rather than union across classes.
        if (desc.classOf(desc.ctx, func, a) != c) continue;
        const rep_p = ufFind(parent, class_off[c] + p_slot);
        const rep_a = ufFind(parent, class_off[c] + a_slot);
        if (rep_p == rep_a) continue;
        if (slotGroupsInterfere(all, parent, class_off, c, rep_p, rep_a)) continue;
        parent[rep_p] = rep_a;
    }
}

/// Accumulate, into `mark` (bit0 = used as a move SOURCE, bit1 = used as a move DESTINATION), every
/// spill slot that one edge's move set reads or writes, and report whether any slot ends up BOTH. That
/// is exactly the condition `orderClassMoves` forbids. Covers both parameter moves and the live-in
/// (through) values whose location changes across the edge, matching `addEdgeMoves`. Reads the
/// post-rewrite slot numbers now in each interval's `location`.
fn edgeSlotBothSrcAndDst(all: []const *Interval, live: *const LiveIndex, func: *const Function, desc: *const RegDescription, class_off: []const u32, mark: []u8, block_from: []const u32, block_to: []const u32, pred: Block, edge: Jump) bool {
    const succ = edge.target;
    const pt = block_to[@backingInt(pred)] - 1;
    const ss = block_from[@backingInt(succ)];

    const Marker = struct {
        fn go(m: []u8, coff: []const u32, cls: u16, from: Location, to: Location) bool {
            if (locEql(from, to)) return false;
            switch (from) {
                .slot => |s| m[coff[cls] + s] |= 1,
                .reg => {},
            }
            switch (to) {
                .slot => |s| m[coff[cls] + s] |= 2,
                .reg => {},
            }
            return false;
        }
    };

    // (1) Parameter moves.
    const params = func.blockParams(succ);
    const args = func.blockArgs(edge);
    if (params.len == args.len) {
        for (params, args) |p, a| {
            const from = valueLocAt(all, a, pt) orelse continue;
            const to = valueLocAt(all, p, ss) orelse continue;
            _ = Marker.go(mark, class_off, desc.classOf(desc.ctx, func, p), from, to);
        }
    }
    // (2) Live-through moves: a value live-in to `succ`, not a parameter, whose location changes.
    for (all) |iv| {
        const v = iv.value.?;
        if (isParamOf(func, succ, v)) continue;
        if (!live.liveAt(v, ss)) continue;
        const from = valueLocAt(all, v, pt) orelse continue;
        const to = valueLocAt(all, v, ss) orelse continue;
        _ = Marker.go(mark, class_off, desc.classOf(desc.ctx, func, v), from, to);
    }

    for (mark) |x| {
        if (x == 3) return true;
    }
    return false;
}

/// Coalesce spilled block parameters with their spilled incoming arguments onto shared slots, so the
/// feeding edge moves become same-slot no-ops the resolver drops. Interference-checked (property 1)
/// and guarded by the parallel-move precondition (property 2); an unsafe result reverts to the
/// distinct-slot placement, keeping the allocation byte-identical to the non-coalescing path. A no-op
/// unless the backend set `RegDescription.coalesce_spill_slots`. Rewrites the `location` of the
/// spilled intervals in place and compacts `slots` to the reduced per-class count.
///
/// Register WIDTH never enters this code, and that is correct rather than an oversight: a spilled
/// value takes exactly ONE slot whatever its register width, because a slot is `RegClass.slot_bytes`
/// wide and the backend sizes that for its widest value (see `RegWidth`). Sharing is decided by live
/// ranges alone, so a two-register value coalesces with a non-interfering partner exactly as a
/// one-register value does, and the slot renumbering stays a plain dense remap.
fn coalesceSpillSlots(allocator: std.mem.Allocator, func: *const Function, intervals: []Interval, children: []const *Interval, slots: []u32, desc: *const RegDescription) Error!void {
    if (!desc.coalesce_spill_slots) return;
    const nclasses: u16 = @intCast(desc.classes.len);

    var total: u32 = 0;
    for (slots) |s| total += s;
    if (total == 0) return; // nothing spilled

    var live = try LiveIndex.build(allocator, intervals, children);
    defer live.deinit(allocator);

    // Flatten every value interval (originals + split children); each has a filled location.
    var all_list: std.ArrayList(*Interval) = .empty;
    defer all_list.deinit(allocator);
    for (intervals) |*iv| {
        if (iv.fixed_reg != null) continue;
        if (iv.value == null) continue;
        try all_list.append(allocator, iv);
    }
    for (children) |iv| try all_list.append(allocator, iv);
    const all = all_list.items;

    // Per-class slot offsets and a union-find over the flat slot space (unions stay within a class).
    const class_off = try allocator.alloc(u32, nclasses + 1);
    defer allocator.free(class_off);
    class_off[0] = 0;
    for (0..nclasses) |c| class_off[c + 1] = class_off[c] + slots[c];
    const parent = try allocator.alloc(u32, total);
    defer allocator.free(parent);
    for (0..total) |i| parent[i] = @intCast(i);

    const bounds = try computeBlockBounds(allocator, func);
    defer allocator.free(bounds.from);
    defer allocator.free(bounds.to);

    // PASS 0: union all spilled pieces of the SAME value onto one slot. The splitter hands each split
    // child its own fresh slot, so a value split under pressure and spilled on both sides of a split
    // lands on two slots and pays a slot-to-slot move where its location "changes" across an edge, even
    // though it is one value. Its pieces have DISJOINT lifetimes (a split partitions a lifetime), so
    // they never hold two live values at once; coalescing them is always interference-safe and removes
    // that self-move. The interference check still runs as a guard.
    var value_slot: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    defer value_slot.deinit(allocator);
    for (all) |ia| {
        const sa = switch (ia.location.?) {
            .slot => |s| s,
            .reg => continue,
        };
        const c = ia.class;
        const gop = try value_slot.getOrPut(allocator, ia.value.?);
        if (!gop.found_existing) {
            gop.value_ptr.* = sa;
            continue;
        }
        const rep_a = ufFind(parent, class_off[c] + sa);
        const rep_b = ufFind(parent, class_off[c] + gop.value_ptr.*);
        if (rep_a == rep_b) continue;
        if (slotGroupsInterfere(all, parent, class_off, c, rep_a, rep_b)) continue;
        parent[rep_a] = rep_b;
    }

    // PASS 1: union each spilled parameter with a non-interfering spilled incoming argument.
    for (0..func.blockCount()) |bi| {
        const pred: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(pred)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                coalesceEdgeParams(all, parent, class_off, func, desc, bounds.from, bounds.to, pred, cf.then);
                coalesceEdgeParams(all, parent, class_off, func, desc, bounds.from, bounds.to, pred, cf.@"else");
            }
        }
        if (func.terminator(pred)) |term| switch (term) {
            .jump => |j| coalesceEdgeParams(all, parent, class_off, func, desc, bounds.from, bounds.to, pred, j),
            .ret => {},
        };
    }

    // Compact each class's live slots to a dense 0.. numbering (a rep gets the next free index).
    const remap = try allocator.alloc(u32, total);
    defer allocator.free(remap);
    @memset(remap, std.math.maxInt(u32));
    const new_counts = try allocator.alloc(u32, nclasses);
    defer allocator.free(new_counts);
    for (0..nclasses) |c| {
        var next: u32 = 0;
        for (0..slots[c]) |s| {
            const flat = class_off[c] + @as(u32, @intCast(s));
            const r = ufFind(parent, flat);
            if (remap[r] == std.math.maxInt(u32)) {
                remap[r] = next;
                next += 1;
            }
            remap[flat] = remap[r];
        }
        new_counts[c] = next;
    }

    // Snapshot the original locations so an unsafe result can revert bit-for-bit.
    const orig_loc = try allocator.alloc(Location, all.len);
    defer allocator.free(orig_loc);
    for (all, 0..) |iv, i| orig_loc[i] = iv.location.?;

    // Apply the remap to every spilled interval.
    for (all) |iv| {
        switch (iv.location.?) {
            .slot => |s| iv.location = .{ .slot = remap[class_off[iv.class] + s] },
            .reg => {},
        }
    }

    // PASS 2: re-verify the parallel-move precondition over every edge, on the rewritten locations.
    // When the backend gives EVERY class a second scratch, the resolver breaks slot-involving cycles
    // through it (`orderClassMoves`), so a slot being both a source and a destination on an edge is
    // fully handled and this guard is not needed; the coalescing always commits. Without full scratch2
    // (x86-32), keep the conservative all-or-nothing revert so the single-scratch resolver never faces
    // a slot cycle it cannot break.
    const full_scratch2 = desc.scratch2.len == nclasses;
    if (!full_scratch2) {
        const mark = try allocator.alloc(u8, total);
        defer allocator.free(mark);
        var unsafe = false;
        walk: for (0..func.blockCount()) |bi| {
            const pred: Block = @fromBackingInt(@intCast(bi));
            for (func.blockInsts(pred)) |inst| {
                if (func.opcode(inst) == .@"if") {
                    const cf = func.opcode(inst).@"if";
                    for ([_]Jump{ cf.then, cf.@"else" }) |e| {
                        @memset(mark, 0);
                        if (edgeSlotBothSrcAndDst(all, &live, func, desc, class_off, mark, bounds.from, bounds.to, pred, e)) {
                            unsafe = true;
                            break :walk;
                        }
                    }
                }
            }
            if (func.terminator(pred)) |term| switch (term) {
                .jump => |j| {
                    @memset(mark, 0);
                    if (edgeSlotBothSrcAndDst(all, &live, func, desc, class_off, mark, bounds.from, bounds.to, pred, j)) {
                        unsafe = true;
                        break :walk;
                    }
                },
                .ret => {},
            };
        }

        if (unsafe) {
            // Revert to the distinct-slot placement; leave `slots` untouched.
            for (all, 0..) |iv, i| iv.location = orig_loc[i];
            return;
        }
    }

    // Commit the reduced per-class slot counts.
    for (0..nclasses) |c| slots[c] = new_counts[c];
}

/// Allocate registers for `func` using the shared linear scan with live-range splitting. It
/// builds intervals, then seeds the call-clobber fixed intervals into `inactive` so they are
/// visible before their first range. This is the fixed-interval visibility rule the scan depends
/// on. It runs LINEARSCAN with `allocateBlockedReg` (Fig 7) and `splitInterval` under register
/// pressure, then collapses each value's placement, possibly across multiple intervals, into a
/// multi-segment `Allocation`. The caller owns the result and releases it with
/// `Allocation.deinit`.
pub fn allocate(allocator: std.mem.Allocator, func: *const Function, desc: *const RegDescription) AllocateError!Allocation {
    const intervals = try buildIntervals(allocator, func, desc);
    defer freeIntervals(allocator, intervals);

    // A move the resolver routes through a class scratch carries a WHOLE value, so a class that
    // holds a multi-register value needs an aligned, fully reserved scratch span of that width.
    // Checking it here, against the widths this function actually built, beats a comment that says
    // the backend must remember. It costs nothing for a backend with no `regWidth` hook.
    if (std.debug.runtime_safety) assertScratchFitsWidth(intervals, desc);

    // The scan bound for THIS function. Every fixed-size register array below is `max_phys_regs`
    // wide, and every loop over one stops here instead. See `regLimit`.
    const limit = regLimit(intervals, desc);

    // Split children are heap-allocated intervals born during the scan. They are tracked here, so
    // their owned `ranges`, `uses`, and the interval box itself are freed even on an error path.
    var children: std.ArrayList(*Interval) = .empty;
    defer {
        for (children.items) |c| {
            allocator.free(c.ranges);
            allocator.free(c.uses);
            allocator.destroy(c);
        }
        children.deinit(allocator);
    }

    // One spill slot per spilled interval, counted per class (no slot coloring yet).
    const slots = try allocator.alloc(u32, desc.classes.len);
    defer allocator.free(slots);
    @memset(slots, 0);

    // The block-entry positions, computed once for the whole scan. `spillCurrent` reads them to keep
    // a reload-at-use split inside one block, so resolution never emits an edge move for the same
    // location change the split already stores. This copy is local to the scan. `coalesceSpillSlots`
    // and `buildAllocation` each compute their own, because they run after the scan frees this one.
    const bounds = try computeBlockBounds(allocator, func);
    defer allocator.free(bounds.from);
    defer allocator.free(bounds.to);
    const loop_spans: []Range = if (desc.hoist_loop_reloads) try loopSpans(allocator, func, bounds.from, bounds.to) else &.{};
    defer allocator.free(loop_spans);

    // The worklist (`unhandled`) is a priority queue. It holds value intervals sorted descending
    // by start, popped from the end, with split children re-inserted in sorted position. Fixed
    // intervals never enter it. A CALL-CLOBBER fixed interval (`value == null`) is seeded into
    // `inactive`, since its first range is at a call, a hole at position 0. This lets
    // `tryAllocateFreeReg` and `allocateBlockedReg` see the clobber at every EARLIER position. An
    // entry-param fixed interval is seeded into `active`: it lives at position 0, and it must
    // block its ABI register from the first value pop. In the worklist it popped LAST at position
    // 0 (buildIntervals appends fixed intervals after every value interval), so a value whose own
    // hint was clamped, by a div or shift clobber for example, could take another parameter's pin
    // before the pin was ever seen. The verifier caught exactly that overlap.
    var unhandled: std.ArrayList(*Interval) = .empty;
    defer unhandled.deinit(allocator);
    var active: std.ArrayList(*Interval) = .empty;
    defer active.deinit(allocator);
    var inactive: std.ArrayList(*Interval) = .empty;
    defer inactive.deinit(allocator);

    for (intervals) |*iv| {
        if (iv.fixed_reg != null) {
            iv.location = .{ .reg = iv.fixed_reg.? };
            if (iv.value == null) {
                try inactive.append(allocator, iv);
            } else {
                try active.append(allocator, iv);
            }
        } else {
            try unhandled.append(allocator, iv);
        }
    }
    // Sort in the historical order first, then reverse it. This keeps equal-start
    // interval priority unchanged while making removal from the end constant time.
    std.mem.sort(*Interval, unhandled.items, {}, intervalStartLessThan);
    std.mem.reverse(*Interval, unhandled.items);

    // Block-argument coalescing map. Empty (and unused) unless the backend opted in. It hints a
    // parameter toward an incoming argument's register so the edge move becomes a no-op.
    var param_relations: ParamRelations = if (desc.coalesce_block_params) try buildParamRelations(allocator, func) else .{};
    defer param_relations.deinit(allocator);

    // The scan is a worklist loop. Every split child starts strictly after the interval it came
    // from, so the total interval count is bounded by (values x positions). The guard asserts that
    // bound, to catch a splitting bug that would otherwise loop forever.
    //
    // The factor of two covers the reload-at-use split. That split pops an interval and puts the SAME
    // interval back, so one interval can cost two iterations. It cannot cost more than two: the
    // requeued interval is one position wide, and precondition 2 of `canReloadAtUse` refuses a second
    // reload-at-use split on it.
    const max_pos = maxEndPosition(intervals);
    const iter_bound: usize = 2 * (intervals.len + intervals.len * (@as(usize, max_pos) + 1));
    var iters: usize = 0;
    var scanned: u32 = 0;
    while (unhandled.items.len > 0) {
        iters += 1;
        std.debug.assert(iters <= iter_bound);
        const current = unhandled.pop().?;
        const position = current.start();
        // A split queues its tail at or after the scan, so starts never go backwards.
        std.debug.assert(position >= scanned);
        scanned = position;

        // Expire or deactivate active intervals. Ranges are half-open, so `end() <= position` means
        // the interval's last live position is behind us, and it is handled. A live interval that
        // does not cover `position` sits in a hole, so it becomes inactive. `swapRemove` reorders
        // the list, which is fine here.
        var ai: usize = 0;
        while (ai < active.items.len) {
            const it = active.items[ai];
            if (it.end() <= position) {
                _ = active.swapRemove(ai);
            } else if (!it.covers(position)) {
                try inactive.append(allocator, active.swapRemove(ai));
            } else {
                ai += 1;
            }
        }
        // Expire or reactivate inactive intervals: an expired one is handled, one that now covers
        // `position` returns to active.
        var ii: usize = 0;
        while (ii < inactive.items.len) {
            const it = inactive.items[ii];
            if (it.end() <= position) {
                _ = inactive.swapRemove(ii);
            } else if (it.covers(position)) {
                try active.append(allocator, inactive.swapRemove(ii));
            } else {
                ii += 1;
            }
        }

        // Every fixed interval was seeded at the start: call clobbers into `inactive`,
        // entry-param pins into `active`. The worklist holds value intervals only.
        std.debug.assert(current.fixed_reg == null);

        // A value interval: take a free register covering its whole lifetime, or fall back to the
        // blocked-register path that splits and spills to make room. A block-parameter hint (from an
        // already-placed incoming argument) biases the free-register pick toward eliding the edge move.
        var param_hint_buf: [max_phys_regs]u16 = undefined;
        const param_hints: []const u16 = if (desc.coalesce_block_params)
            computeParamHints(&param_relations, intervals, children.items, current, &param_hint_buf)
        else
            param_hint_buf[0..0];
        var avoid_buf: [max_phys_regs]u16 = undefined;
        const avoid: []const u16 = if (desc.coalesce_block_params)
            siblingRegs(&param_relations, intervals, children.items, current, &avoid_buf)
        else
            avoid_buf[0..0];
        if (tryAllocateFreeReg(current, active.items, inactive.items, desc, limit, param_hints, avoid)) |reg| {
            current.location = .{ .reg = reg };
            try active.append(allocator, current);
        } else {
            try allocateBlockedReg(allocator, current, &active, &inactive, &unhandled, &children, slots, desc, limit, bounds.from, loop_spans);
        }
    }

    // Coalesce spilled block parameters with their spilled incoming arguments onto shared slots, so
    // the feeding edge moves collapse to same-slot no-ops the resolver drops. A no-op unless the
    // backend opted in; interference-checked and guarded so an unsafe result reverts to the
    // distinct-slot placement. Runs before the verifier, so the verified intervals are the final ones.
    try coalesceSpillSlots(allocator, func, intervals, children.items, slots, desc);

    // In a test or debug build, verify the completed allocation before lowering it. A firing assert
    // here means the scan produced an UNSOUND allocation, a real bug, caught now instead of as a
    // downstream miscompile. This check is gated on `runtime_safety`, so the ReleaseFast production
    // JIT is not slowed. The verifier reasons over the final intervals, the originals plus the split
    // children, flattened into one read-only slice.
    if (std.debug.runtime_safety) {
        const all = try allocator.alloc(Interval, intervals.len + children.items.len);
        defer allocator.free(all);
        @memcpy(all[0..intervals.len], intervals);
        for (children.items, 0..) |c, ci| all[intervals.len + ci] = c.*;
        const violations = try verifyIntervals(allocator, all);
        defer allocator.free(violations);
        std.debug.assert(violations.len == 0);
    }

    var result = try buildAllocation(allocator, func, intervals, children.items, slots, desc);
    errdefer result.deinit(allocator);
    // RESOLVEDATAFLOW: compute the control-flow-edge moves while the intervals, needed for
    // liveness, are still alive. Order each edge's moves as a valid parallel move.
    try resolveDataFlow(allocator, func, desc, intervals, children.items, &result);
    return result;
}

/// Assert the reserved scratch registers of every class can hold that class's WIDEST value. The
/// resolver routes a slot-to-slot move, and a broken move cycle, through the class scratch, and that
/// transfer carries a whole value. So a class whose widest value takes N registers needs the N
/// registers from the scratch base reserved, and the base must meet the alignment that width demands.
/// A backend that reserved only the base would silently destroy the register beside its scratch.
/// A backend with no `regWidth` hook cannot report a width above one, so this returns at once and
/// costs such a backend nothing, even in a safety build.
fn assertScratchFitsWidth(intervals: []const Interval, desc: *const RegDescription) void {
    if (desc.regWidth == null) return;
    for (0..desc.classes.len) |ci| {
        var regs: u16 = 1;
        var alignment: u16 = 1;
        for (intervals) |*iv| {
            if (iv.class != ci) continue;
            if (iv.regs > regs) regs = iv.regs;
            if (iv.reg_align > alignment) alignment = iv.reg_align;
        }
        if (regs == 1 and alignment == 1) continue;
        const bases = [_]?u16{
            if (ci < desc.scratch.len) desc.scratch[ci] else null,
            if (ci < desc.scratch2.len) desc.scratch2[ci] else null,
        };
        for (bases) |maybe_base| {
            const base = maybe_base orelse continue;
            std.debug.assert(base % alignment == 0);
            // Every register the scratch span covers must be outside the allocatable pool, so no
            // value is ever placed where a routed move will overwrite it.
            var k: u16 = 1;
            while (k < regs) : (k += 1) {
                std.debug.assert(!containsReg(desc.classes[ci].allocatable, base + k));
            }
        }
    }
}

/// The per-block half-open position bounds `[from, to)`, numbered EXACTLY as `buildIntervals` does
/// (block start row, one position per instruction, one terminator slot), so a position looked up
/// here lands in the same block the intervals were built against. Blocks are contiguous
/// (`from[bi+1] == to[bi]`). The caller owns both slices.
fn computeBlockBounds(allocator: std.mem.Allocator, func: *const Function) Error!struct { from: []u32, to: []u32 } {
    const nblocks = func.blockCount();
    const from = try allocator.alloc(u32, nblocks);
    errdefer allocator.free(from);
    const to = try allocator.alloc(u32, nblocks);
    errdefer allocator.free(to);
    var pos: u32 = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        from[bi] = pos;
        pos += 1; // the block-parameter row
        pos += @intCast(func.blockInsts(block).len);
        // The terminator shares the block-end position, then one final increment lands on the next
        // block, so the block's half-open end is one past the terminator slot.
        to[bi] = pos + 1;
        pos += 1;
    }
    return .{ .from = from, .to = to };
}

/// The index of the block containing `pos`. Programmer error if `pos` lies outside every block
/// (the numbering is dense and contiguous, so every valid position belongs to exactly one block).
fn blockOfPos(block_from: []const u32, block_to: []const u32, pos: u32) usize {
    for (0..block_from.len) |bi| {
        if (block_from[bi] <= pos and pos < block_to[bi]) return bi;
    }
    unreachable;
}

/// The largest half-open `end()` across all intervals (the position count), or 0 if there are none.
fn maxEndPosition(intervals: []const Interval) u32 {
    var m: u32 = 0;
    for (intervals) |*iv| {
        if (iv.ranges.len == 0) continue;
        if (iv.end() > m) m = iv.end();
    }
    return m;
}

/// The first `must_have_register` use of `it`, or null if it has none (then the interval may live in
/// memory over its whole lifetime).
fn firstMustHaveUse(it: *const Interval) ?u32 {
    for (it.uses) |u| {
        if (u.kind == .must_have_register) return u.pos;
    }
    return null;
}

/// Insert `iv` into the descending worklist. Equal-start intervals already in the list stay closer
/// to the end and are popped first.
fn insertSorted(allocator: std.mem.Allocator, list: *std.ArrayList(*Interval), iv: *Interval) Error!void {
    var idx: usize = 0;
    while (idx < list.items.len and list.items[idx].start() > iv.start()) : (idx += 1) {}
    try list.insert(allocator, idx, iv);
}

/// SPLITINTERVAL (Wimmer & Franz): split `parent` at `pos` into a head the parent keeps, with
/// ranges and uses at positions `< pos`, and a freshly allocated CHILD carrying everything at
/// positions `>= pos`. A range straddling `pos` is cut into `[from, pos)` for the head and
/// `[pos, to)` for the child. Both reference the same `value`. The child's `location` is unset,
/// since the caller re-inserts it into the worklist or assigns it a slot. The child is appended
/// to `children`, so it is freed with the rest. It is a programmer error unless
/// `parent.start() < pos < parent.end()`, so both halves stay non-empty.
fn splitInterval(allocator: std.mem.Allocator, parent: *Interval, pos: u32, children: *std.ArrayList(*Interval)) Error!*Interval {
    std.debug.assert(parent.fixed_reg == null);
    std.debug.assert(pos > parent.start());
    std.debug.assert(pos < parent.end());

    var head_ranges: std.ArrayList(Range) = .empty;
    errdefer head_ranges.deinit(allocator);
    var tail_ranges: std.ArrayList(Range) = .empty;
    errdefer tail_ranges.deinit(allocator);
    for (parent.ranges) |r| {
        if (r.to <= pos) {
            try head_ranges.append(allocator, r);
        } else if (r.from >= pos) {
            try tail_ranges.append(allocator, r);
        } else {
            try head_ranges.append(allocator, .{ .from = r.from, .to = pos });
            try tail_ranges.append(allocator, .{ .from = pos, .to = r.to });
        }
    }
    var head_uses: std.ArrayList(UsePos) = .empty;
    errdefer head_uses.deinit(allocator);
    var tail_uses: std.ArrayList(UsePos) = .empty;
    errdefer tail_uses.deinit(allocator);
    for (parent.uses) |u| {
        if (u.pos < pos) {
            try head_uses.append(allocator, u);
        } else {
            try tail_uses.append(allocator, u);
        }
    }

    // The split point lies strictly inside the parent's live span, so both halves keep a range.
    std.debug.assert(head_ranges.items.len > 0);
    std.debug.assert(tail_ranges.items.len > 0);

    const child = try allocator.create(Interval);
    errdefer allocator.destroy(child);
    const tr = try tail_ranges.toOwnedSlice(allocator);
    errdefer allocator.free(tr);
    const tu = try tail_uses.toOwnedSlice(allocator);
    errdefer allocator.free(tu);
    const hr = try head_ranges.toOwnedSlice(allocator);
    errdefer allocator.free(hr);
    const hu = try head_uses.toOwnedSlice(allocator);
    errdefer allocator.free(hu);

    child.* = .{
        .value = parent.value,
        .class = parent.class,
        .fixed_reg = null,
        .ranges = tr,
        .uses = tu,
        .location = null,
        .narrow = parent.narrow,
        .use_hint = parent.use_hint,
        // A split cuts a LIFETIME, never a value's shape, so the child holds the same number of
        // registers under the same alignment as its parent.
        .regs = parent.regs,
        .reg_align = parent.reg_align,
        // The head keeps everything before `pos`, so this child always has an earlier piece. The
        // reload-at-use split in `spillCurrent` reads this to know a location exists to store from.
        .split_child = true,
    };
    try children.append(allocator, child);

    parent.has_tail = true;
    // Commit: the child now owns the tail. Replace the parent's ranges and uses with the head.
    allocator.free(parent.ranges);
    parent.ranges = hr;
    allocator.free(parent.uses);
    parent.uses = hu;
    return child;
}

/// Whether the RELOAD-AT-USE split is legal for `current`, whose first `must_have_register` use `u`
/// sits at its own start. The split keeps `[u, u + 1)` in a register for the use alone and puts the
/// remainder in a slot that is written at `u`, in front of the clobber. Four things must hold, and
/// each one guards a different way the result would be wrong:
///
///  1. `current` is a split child. The value then has an EARLIER piece, so it already occupies a
///     location at `u` that the early store can read. Without one the value is DEFINED at `u` and
///     nothing is in memory yet to store.
///  2. `current.end() > u + 1`. There must be room for both halves. An interval that is already one
///     position wide and still cannot hold a register is the genuinely unsatisfiable case.
///  3. No `must_have_register` use sits at `u + 1`, which is where the remainder starts. The
///     remainder must not need a register at its own start, or the move that gives it one lands
///     behind the clobber and reads the destroyed register.
///  4. `u + 1` is not a block-entry position. The transition must stay inside one block. A
///     block-entry transition is an edge move resolution emits, and the value would then be stored
///     twice.
///
/// Precondition 4 tests `u + 1`, but the position resolution classifies is the START of the
/// remainder. The two are the same position unless `current` has a hole immediately after `u`. In
/// the hole shape the remainder starts at the next range, and every range after an interval's first
/// range starts at a block-entry row. Resolution then DOES emit an edge move for the same transition
/// the early store made, and the value goes to memory twice. That result is still correct, for a
/// reason liveness gives. The hole says the value is not live-out of the block that holds `u`. The
/// block the remainder starts at has the value live-in, so the value is live-out of every
/// predecessor of that block. If that block were reachable from the block that holds `u`, then the
/// value would be live-out of the block that holds `u` too, and the liveness passes would have
/// filled the hole. So the two stores sit on paths that never meet, and the store at `u` is dead but
/// harmless. `coalesceSpillSlots` holds the slot over the whole prefix `[store_at, start())`, so no
/// other value can take the slot inside the gap.
/// The position span of each loop, from its header entry to the end of its last back-edge
/// block. A back edge is an edge to a block at the same or a lower index, which matches the
/// dominance-respecting block order the numbering already relies on.
fn loopSpans(allocator: std.mem.Allocator, func: *const Function, block_from: []const u32, block_to: []const u32) Error![]Range {
    var spans: std.ArrayList(Range) = .empty;
    errdefer spans.deinit(allocator);
    for (0..func.blockCount()) |bi| {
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
            const succ = maybe orelse continue;
            const hi = @backingInt(succ);
            if (hi > bi) continue;
            try spans.append(allocator, .{ .from = block_from[hi], .to = block_to[bi] });
        }
    }
    return spans.toOwnedSlice(allocator);
}

/// The entry of the outermost loop containing `p` that `it` lives through without a use, or
/// null. Spilling there keeps the store and reload out of the loop.
fn loopThroughSpill(it: *const Interval, p: u32, loop_spans: []const Range) ?u32 {
    var best: ?u32 = null;
    for (loop_spans) |span| {
        if (span.from > p or p >= span.to) continue;
        if (span.from <= it.start() or !it.covers(span.from)) continue;
        const used = for (it.uses) |use| {
            if (use.pos >= span.from and use.pos < span.to) break true;
        } else false;
        if (used) continue;
        if (best == null or span.from < best.?) best = span.from;
    }
    return best;
}

/// The next use of `it` after `p`, seen around the back edge of the innermost loop containing
/// `p`. A value live at that loop's end with a use earlier in the loop is wanted again next
/// iteration, so it counts as used at the loop end instead of at its next linear use.
fn loopAwareNextUse(it: *const Interval, p: u32, loop_spans: []const Range) u32 {
    const linear = it.firstUseAfter(p) orelse it.end();
    var inner: ?Range = null;
    for (loop_spans) |span| {
        if (span.from > p or p >= span.to) continue;
        if (inner == null or span.to - span.from < inner.?.to - inner.?.from) inner = span;
    }
    const loop = inner orelse return linear;
    if (linear < loop.to or !it.covers(loop.to - 1)) return linear;
    for (it.uses) |use| {
        if (use.pos >= loop.from and use.pos < p) return loop.to;
    }
    return linear;
}

/// For a spilled part that reloads at `use`, the entry of the outermost loop that contains the
/// use and starts after both the spilled part and `floor` do. Null when no loop qualifies. The
/// scan has handled every position up to `floor`, so a split there would queue the tail late.
fn loopEntrySplit(current: *const Interval, use: u32, loop_spans: []const Range, floor: u32) ?u32 {
    var best: ?u32 = null;
    for (loop_spans) |span| {
        if (span.from <= @max(current.start(), floor) or span.from > use or use >= span.to) continue;
        if (!current.covers(span.from)) continue;
        if (best == null or span.from < best.?) best = span.from;
    }
    return best;
}

fn canReloadAtUse(current: *const Interval, u: u32, block_from: []const u32) bool {
    if (!current.split_child) return false;
    if (current.end() <= u + 1) return false;
    // The uses are ascending, so a must-have use at `u + 1` IS the first must-have use after `u`.
    for (current.uses) |use| {
        if (use.pos != u + 1) continue;
        if (use.kind == .must_have_register) return false;
    }
    for (block_from) |f| {
        if (f == u + 1) return false;
    }
    return true;
}

/// Spill `current`. It is the cheapest interval to move to memory: its own first use is further
/// off than any evictable register's next use, or no register can be evicted here at all. A
/// `must_have_register` use forces the spilled part to end at that use, so the use lands back in
/// a register. The head, which holds no must_have use, is safe in memory, and the register-needing
/// tail is re-queued. Otherwise the whole interval goes to a slot. Both spill-current paths share
/// this function. It returns `error.Unsupported` when a same-position must-have demand exceeds
/// the register pool, the unsatisfiable case the old allocator also rejects as "too many live
/// params".
///
/// The scan has handled every position up to `floor`, so the re-queued tail must start after it.
///
/// A MULTI-REGISTER value spills the same way a one-register value does, into ONE slot. The slot is
/// `RegClass.slot_bytes` wide and the backend must size that for the class's widest value, so the
/// store and the reload the resolver emits carry the whole span. `Move.value` names the IR value, so
/// a width-aware backend picks the wide store and the wide load from it, the same mechanism aarch64
/// uses for a 128-bit vector in a 16-byte slot. Nothing here counts registers.
fn spillCurrent(
    allocator: std.mem.Allocator,
    current: *Interval,
    unhandled: *std.ArrayList(*Interval),
    children: *std.ArrayList(*Interval),
    slots: []u32,
    class_idx: u16,
    block_from: []const u32,
    loop_spans: []const Range,
    floor: u32,
) AllocateError!void {
    if (firstMustHaveUse(current)) |u| {
        // A must_have use AT `current.start()` means `current` needs a register the instant it
        // becomes live. But it is the interval being spilled BECAUSE nothing here can be freed for
        // it. The RELOAD-AT-USE split below serves that demand where it can: the value stays in
        // memory across the clobber and comes back to a register for the one position that reads
        // it. Where a precondition of that split fails, this is more simultaneous must-have demand
        // than the class can ever satisfy. It is the SAME "too many live params" limit the old
        // allocator (aarch64 isel.zig `allocate`) rejects for this shape. So this bails to match,
        // rather than asserting a programmer error.
        if (u <= current.start()) {
            // `u` is never BEFORE the start. `firstMustHaveUse` reads this interval's own uses, and
            // `splitInterval` gives a child only the uses at or past the child's start. The branch
            // below needs that equality, because `splitInterval(current, u + 1)` asserts
            // `u + 1 > current.start()`. The `<=` test above is defensive, so name the real shape.
            std.debug.assert(u == current.start());
            // `current` goes back to the worklist for a REGISTER, not for a slot, so it must hold no
            // early store position. Only a spilled interval has one, and the branch below is the only
            // writer of the field. A stale `store_at` would make `buildAllocation` put the reload of
            // the requeued head at an earlier position, into a register the clobber destroys.
            std.debug.assert(current.store_at == null);
            if (!canReloadAtUse(current, u, block_from)) return error.Unsupported;
            // Cut `current` down to `[u, u + 1)`, EXACTLY the use, and give everything past the use
            // to `rest`. `rest` carries the slot and stores at `u`, in front of the instruction that
            // clobbers the register, because a store behind the clobber would read a dead register.
            const rest = try splitInterval(allocator, current, u + 1, children);
            rest.store_at = u;
            // One level deep, and no deeper. The bound is that `rest` has no must-have use at its
            // own start, in BOTH shapes `rest` can take. When `current` has no hole after `u`, `rest`
            // starts at `u + 1`, and precondition 3 rejected a must-have use there. When `current`
            // has a hole after `u`, `rest` starts at the next range, and every range after an
            // interval's first range starts at a block-entry row. `buildIntervals` records a use only
            // at an instruction position, never at a block-entry row, so `rest` then has NO use at
            // its own start. Precondition 3 alone does not prove this. It is vacuous in the hole
            // shape. In both shapes this call takes the ordinary branch and never recurses again.
            //
            // The assert turns that two-shape argument into a checked fact. The uses are ascending,
            // so the first one is the only one that can sit at the start. If a later change records
            // a use at a block-entry row, the hole shape stops holding and this fires here, instead
            // of recursing without a bound.
            std.debug.assert(rest.uses.len == 0 or rest.uses[0].pos > rest.start() or rest.uses[0].kind != .must_have_register);
            try spillCurrent(allocator, rest, unhandled, children, slots, class_idx, block_from, loop_spans, floor);
            // Re-queue `current`. It no longer covers `u + 1`, so `fixedClobberConflict` reports no
            // conflict with the call clobber and `tryAllocateFreeReg` serves it from a caller-saved
            // register on the next pop. Clearing the location drops any register the caller handed
            // it before it decided to spill.
            current.location = null;
            try insertSorted(allocator, unhandled, current);
            return;
        }
        const tail = try splitInterval(allocator, current, loopEntrySplit(current, u, loop_spans, floor) orelse u, children);
        current.location = .{ .slot = slots[class_idx] };
        slots[class_idx] += 1;
        try insertSorted(allocator, unhandled, tail);
    } else {
        current.location = .{ .slot = slots[class_idx] };
        slots[class_idx] += 1;
    }
}

/// Part of `allocateBlockedReg`'s refusal path. Every candidate register is held by an interval that
/// starts at `p`, so none is evictable. A same-start occupant with no must-have use needs no register
/// at `p`, since each of its uses may read from a slot. Demote the occupants of one placeable span to
/// a slot, with no split, and return that span's base for `current`. Returns null when no span is held
/// entirely by such occupants. A demoted interval leaves `active` as it takes its slot, because
/// `active` holds only register-resident intervals.
fn demoteForSpan(
    current: *Interval,
    active: *std.ArrayList(*Interval),
    slots: []u32,
    is_candidate: *const [max_phys_regs]bool,
    block_pos: *const [max_phys_regs]u32,
    limit: usize,
) ?u16 {
    const class_idx = current.class;
    const p = current.start();

    var freeable: [max_phys_regs]bool = undefined;
    @memset(freeable[0..limit], false);
    for (active.items) |it| {
        if (it.class != class_idx or it.fixed_reg != null) continue;
        if (it.start() != p or firstMustHaveUse(it) != null) continue;
        const r = assignedReg(it);
        var k: u16 = 0;
        while (k < it.regs) : (k += 1) {
            const rr = r +| k;
            if (rr < limit) freeable[rr] = true;
        }
    }

    var base: ?u16 = null;
    for (0..limit) |b| {
        // A fixed clobber at `p` on any register of the span, an entry-parameter pin for example,
        // bars taking it for `current`, the same `block_pos[rr] <= p` test every other take path makes.
        if (spanPlaceable(is_candidate, &freeable, limit, b, current.regs, current.reg_align) and
            spanMin(block_pos, b, current.regs) > p)
        {
            base = @intCast(b);
            break;
        }
    }
    const chosen_base = base orelse return null;

    var i: usize = 0;
    while (i < active.items.len) {
        const it = active.items[i];
        if (it.class == class_idx and it.fixed_reg == null and it.start() == p and
            firstMustHaveUse(it) == null and
            spansOverlap(assignedReg(it), it.regs, chosen_base, current.regs))
        {
            it.location = .{ .slot = slots[class_idx] };
            slots[class_idx] += 1;
            _ = active.swapRemove(i);
        } else {
            i += 1;
        }
    }
    return chosen_base;
}

/// ALLOCATEBLOCKEDREG (Wimmer & Franz Fig 7). `current` could not get a free register, so either
/// it, or an interval occupying a register, must be split. Compute `nextUsePos[r]` for every
/// allocatable register `r` of `current`'s class: the earliest future use of whatever holds `r`,
/// or a hard block where a fixed interval clobbers `r`. Pick the register whose next use is
/// FURTHEST away. Then spill `current` if its own first use is even further off. Otherwise take
/// the register and split the intervals it displaces. A fixed clobber of the chosen register
/// before `current` ends also splits `current` before the clobber. This honors
/// `must_have_register`: a spilled head is cut before the first must_have use, so that use lands
/// back in a register. It propagates `error.Unsupported` from `spillCurrent` when a same-position
/// must-have demand exceeds the register pool.
fn allocateBlockedReg(
    allocator: std.mem.Allocator,
    current: *Interval,
    active: *std.ArrayList(*Interval),
    inactive: *std.ArrayList(*Interval),
    unhandled: *std.ArrayList(*Interval),
    children: *std.ArrayList(*Interval),
    slots: []u32,
    desc: *const RegDescription,
    limit: usize,
    block_from: []const u32,
    loop_spans: []const Range,
) AllocateError!void {
    const class_idx = current.class;
    const class = desc.classes[class_idx];
    const p = current.start();

    // Only `[0, limit)` of each array is initialized, read, or scanned. See `regLimit`.
    var next_use: [max_phys_regs]u32 = undefined;
    var block_pos: [max_phys_regs]u32 = undefined;
    var is_candidate: [max_phys_regs]bool = undefined;
    @memset(next_use[0..limit], infinity);
    @memset(block_pos[0..limit], infinity);
    @memset(is_candidate[0..limit], false);
    // A register is EVICTABLE only if the active value interval occupying it can be legally split
    // at `p`. That is, that interval starts strictly before `p`. An occupant starting AT `p`, a
    // same-start same-class value, for example one of a block's params when there are more of
    // them than the pool, cannot be split there, since `splitInterval` requires `pos > start`. So
    // its register is not evictable here.
    var evictable: [max_phys_regs]bool = undefined;
    @memset(evictable[0..limit], true);
    for (class.allocatable) |r| {
        std.debug.assert(r < limit);
        is_candidate[r] = true;
    }

    // An active VALUE interval occupies its register from here. The register is wanted again at
    // that interval's next use (`>= p`), or is spillable cheaply until its end if it has no
    // further use.
    for (active.items) |it| {
        if (it.class != class_idx) continue;
        if (it.fixed_reg != null) continue;
        const r = assignedReg(it);
        if (r >= limit) continue;
        const u = loopAwareNextUse(it, p, loop_spans);
        // The occupant holds its WHOLE span, so every register of it is wanted again at that use,
        // and every register of it is unevictable when the occupant starts here. Recording the base
        // only would let the scan steal the second half of a two-register value.
        var k: u16 = 0;
        while (k < it.regs) : (k += 1) {
            const rr = r +| k;
            if (rr >= limit or !is_candidate[rr]) continue;
            if (u < next_use[rr]) next_use[rr] = u;
            if (it.start() == p) evictable[rr] = false;
        }
    }
    // An inactive VALUE interval only reclaims its register where it next intersects `current`.
    // Its next use bounds how soon that register is genuinely wanted.
    for (inactive.items) |it| {
        if (it.class != class_idx) continue;
        if (it.fixed_reg != null) continue;
        const r = assignedReg(it);
        if (r >= limit) continue;
        if (current.nextIntersection(it) == null) continue;
        const u = it.firstUseAfter(p) orelse it.end();
        var k: u16 = 0;
        while (k < it.regs) : (k += 1) {
            const rr = r +| k;
            if (rr >= limit or !is_candidate[rr]) continue;
            if (u < next_use[rr]) next_use[rr] = u;
        }
    }
    // A fixed interval is a HARD block on its register: record it in both `next_use` (the register
    // cannot be chosen past there) and `block_pos` (the point `current` must be split before). A
    // call-clobber interval (`value == null`) uses the read-before-clobber rule so a call ARGUMENT is
    // not spuriously forced out. An entry-param fixed interval (`value != null`) OWNS its ABI register
    // over `[0, 1)`, so any overlap is a hard block computed by plain intersection. This mirrors
    // `tryAllocateFreeReg` so a register held ONLY by another value's entry pin is not read as
    // `infinity` and wrongly taken with no split, which would overlap two values on one ABI register.
    // The value's own entry-param pin is its hint, not a block, so it is skipped.
    for ([_][]const *Interval{ active.items, inactive.items }) |list| {
        for (list) |it| {
            if (it.fixed_reg == null) continue;
            if (it.class != class_idx) continue;
            if (sameValue(it, current)) continue;
            const r = it.fixed_reg.?;
            if (r >= limit) continue;
            const x = if (it.value == null) fixedClobberConflict(current, it) else current.nextIntersection(it);
            if (x) |xx| {
                // A call clobber is one register wide, but an entry pin covers its parameter's whole
                // span, so block every register the fixed interval owns.
                var k: u16 = 0;
                while (k < it.regs) : (k += 1) {
                    const rr = r +| k;
                    if (rr >= limit or !is_candidate[rr]) continue;
                    if (xx < next_use[rr]) next_use[rr] = xx;
                    if (xx < block_pos[rr]) block_pos[rr] = xx;
                }
            }
        }
    }

    // Pick the EVICTABLE register whose next use is furthest away (the least costly to steal). A
    // register whose active occupant starts at `p` is skipped: it cannot be split at `p` to make room.
    // The candidate is a BASE register whose whole span is placeable and evictable, and the span is
    // wanted back as soon as its earliest-wanted register. For the one-register default this is the
    // old per-register loop in the same order, so the pick is byte-identical.
    //
    // A hard block is folded into `next_use` too, so a register a fixed interval clobbers AT `p`
    // looks exactly like one an ordinary occupant wants back at `p`. That tie is not neutral. A
    // register blocked at `p` cannot carry `current` past the block, and `current` cannot be split
    // before it either, since `splitInterval` needs `pos > start`. So taking it forces `current`
    // into a slot, and a MUST_HAVE use at `p` then has no register at all. That is the shape a call
    // argument which is ALSO live across the call makes: every caller-saved register is blocked at
    // the call, every callee-saved one is held by another argument wanted at the same call, and the
    // whole pool ties at `p`. Rank a blocked register last, so a callee-saved register that can
    // carry `current` across the call wins the tie. A fixed conflict is never reported before
    // `current` starts, so `blocked` holds only where the block falls exactly at `p`, and a
    // contested position with no clobber on it picks the same register as before.
    //
    // A call clobber is not the only source of a block at `p`. An entry-parameter pin gives one too,
    // through `current.nextIntersection(it)`, at `p == 0`. The tie-break reorders that case as well,
    // and the pick there really can change. Where SOME candidate wants its register back later than
    // `p`, both rules take that candidate and the pin loses either way. But where the WHOLE pool
    // ties at `p`, which is what more entry parameters than registers makes, the old rule broke the
    // tie by register index and could take the pinned register, and the new rule takes an unpinned
    // one instead. Both picks are legal, because the pin blocks the register for both rules, and
    // `verifyIntervals` checks the placement that comes out of either.
    var chosen: ?u16 = null;
    var best: u32 = 0;
    var chosen_blocked = true;
    for (0..limit) |b| {
        if (!spanPlaceable(&is_candidate, &evictable, limit, b, current.regs, current.reg_align)) continue;
        const nu = spanMin(&next_use, b, current.regs);
        const blocked = spanMin(&block_pos, b, current.regs) <= p;
        const better = if (chosen == null) true else if (blocked != chosen_blocked) chosen_blocked else nu > best;
        if (better) {
            best = nu;
            chosen = @intCast(b);
            chosen_blocked = blocked;
        }
        // Same bound as in `tryAllocateFreeReg`: `infinity` is the furthest a next use can be, and
        // the comparison above is strict, so the register already chosen is the one the whole sweep
        // would have chosen. The tie-break cannot beat it either: a block folds its position into
        // `next_use`, that position is `p`, and `p` is a real position. So a blocked register never
        // reaches `infinity`. The assert makes that a checked fact. A `!chosen_blocked` test in the
        // condition would read as a test and never fire.
        if (best == infinity) {
            std.debug.assert(!chosen_blocked);
            break;
        }
    }

    // No register is evictable: every candidate is held by a same-start same-class interval (e.g. more
    // params than the pool). None can be split at `p`.
    const reg = chosen orelse {
        // Where `current` needs a register at its own start and lives one position, demote the
        // same-start occupants that need no register here, the ones with no must-have use, to a slot
        // and take the register one frees. A whole interval in a slot is what `spillCurrent` already
        // produces, so nothing is split and the `pos > start` obstacle that made the group unevictable
        // never arises. This runs only on the refusal path, so an allocation that compiles today is
        // unchanged.
        //
        // The one-position restriction is load-bearing twice over. It means `current` needs no
        // fixed-clobber split, since it ends at `p + 1`. And it is why `fixedClobberConflict`
        // (`current.covers(c) and current.covers(c + 1)`, see its definition) records no call clobber
        // at `p` for `current`: a one-position interval covers `p` but not `p + 1`. `demoteForSpan`
        // still runs the `block_pos` test, so the demote refuses a register an entry-parameter pin
        // holds at `p` rather than rest on that argument. Widen this gate and both halves move: the
        // clobber handling here and the block test there have to be rechecked together.
        if (firstMustHaveUse(current)) |u| {
            if (u == current.start() and current.end() == current.start() + 1) {
                if (demoteForSpan(current, active, slots, &is_candidate, &block_pos, limit)) |base| {
                    current.location = .{ .reg = base };
                    try active.append(allocator, current);
                    return;
                }
            }
        }
        // A multi-position `current` reaching here still refuses, by design. It is a register call
        // argument whose reload-at-use child spans more than one position, which a call with every
        // argument also live across it builds. The one-position gate above declines it and
        // `spillCurrent` bails, because demoting for it would need `current` split before its next
        // clobber, the split the gate deliberately avoids. Left for a real case to justify the cost.
        try spillCurrent(allocator, current, unhandled, children, slots, class_idx, block_from, loop_spans, current.start());
        return;
    };

    // If `current`'s own first use is later than the chosen register's next use, `current` is the
    // cheapest to spill: keep it in memory over the head and re-allocate the register-needing tail.
    // `best` is the chosen span's next-use position, the value `next_use[reg]` held before spans
    // existed.
    const current_first_use = current.firstUseAfter(p);
    if (current_first_use == null or current_first_use.? > best) {
        try spillCurrent(allocator, current, unhandled, children, slots, class_idx, block_from, loop_spans, current.start());
        return;
    }

    // Otherwise take the span based at `reg` for `current` and split whatever occupies any register
    // of it.
    current.location = .{ .reg = reg };

    // Every active value interval whose span OVERLAPS the taken span is split at `p`: its head keeps
    // its registers up to here (and expires next step), its tail is re-allocated elsewhere. Register
    // exclusivity means a ONE-register span has at most one such occupant, so this walks the same
    // single interval the earlier base-equality test found. A WIDER span can displace more than one
    // occupant, so the loop no longer stops at the first.
    for (active.items) |it| {
        if (it.class != class_idx) continue;
        if (it.fixed_reg != null) continue;
        if (!spansOverlap(assignedReg(it), it.regs, reg, current.regs)) continue;
        std.debug.assert(it.start() < p);
        // A value the loop around `p` never reads leaves its register at the loop entry, so
        // the store sits on the entry edge instead of inside every iteration.
        if (loopThroughSpill(it, p, loop_spans)) |entry| {
            const tail = try splitInterval(allocator, it, entry, children);
            try spillCurrent(allocator, tail, unhandled, children, slots, class_idx, block_from, loop_spans, p);
            continue;
        }
        const tail = try splitInterval(allocator, it, p, children);
        try insertSorted(allocator, unhandled, tail);
    }
    // Each inactive value interval overlapping the taken span that would reclaim it inside
    // `current`'s life is split at that intersection. Its tail is re-allocated elsewhere.
    for (inactive.items) |it| {
        if (it.class != class_idx) continue;
        if (it.fixed_reg != null) continue;
        if (!spansOverlap(assignedReg(it), it.regs, reg, current.regs)) continue;
        const x = current.nextIntersection(it) orelse continue;
        std.debug.assert(x > it.start() and x < it.end());
        const tail = try splitInterval(allocator, it, x, children);
        try insertSorted(allocator, unhandled, tail);
    }
    // A fixed interval clobbers some register of the taken span before `current` ends: `current`
    // cannot hold the span across the clobber, so split it before the block and re-allocate the far
    // side.
    const span_block_pos = spanMin(&block_pos, reg, current.regs);
    if (span_block_pos < current.end()) {
        const bp = span_block_pos;
        // `bp <= p` means the clobber falls AT `current`'s very start, which is not a legal split
        // point, since `splitInterval` needs pos > start. This arises when `current` is a value used
        // AT `p` and ALSO live past a clobber it cannot escape, for example an xmm value that is a
        // call ARGUMENT and live across the call, in a class with no callee-saved register. It
        // cannot bridge the clobber in `reg`, so it must live in a slot across it. Spill `current`
        // instead of splitting. The occupants evicted above are simply re-allocated, which is
        // harmless. `spillCurrent` still bails `error.Unsupported` if `current` has a MUST_HAVE use
        // at its start, a demand no slot can satisfy. A target whose uses may read from a slot
        // (`should_have_register`) spills cleanly.
        if (bp <= p) {
            try spillCurrent(allocator, current, unhandled, children, slots, class_idx, block_from, loop_spans, current.start());
            return;
        }
        const tail = try splitInterval(allocator, current, bp, children);
        try insertSorted(allocator, unhandled, tail);
    }
    try active.append(allocator, current);
}

fn intervalStartLessThanConst(_: void, a: *const Interval, b: *const Interval) bool {
    return a.start() < b.start();
}

/// True iff two locations name the same register or the same slot (for merging adjacent segments).
fn locEql(a: Location, b: Location) bool {
    return switch (a) {
        .reg => |ra| switch (b) {
            .reg => |rb| ra == rb,
            .slot => false,
        },
        .slot => |sa| switch (b) {
            .reg => false,
            .slot => |sb| sa == sb,
        },
    };
}

/// The move kind that realizes a `src -> dst` location change: a register drop to a slot is a
/// `store`, a slot lift back to a register is a `reload`, and a register-to-register or (backend
/// scratch-realized) slot-to-slot shuffle is a `move`.
fn actionKind(src: Location, dst: Location) @FieldType(Action, "kind") {
    return switch (src) {
        .reg => switch (dst) {
            .reg => .move,
            .slot => .store,
        },
        .slot => switch (dst) {
            .reg => .reload,
            .slot => .move,
        },
    };
}

fn actionAtLessThan(_: void, a: Action, b: Action) bool {
    return a.at < b.at;
}

/// Order the intra-block actions so every same-position cluster drains hazard-free. The input is
/// the actions already sorted ascending by `at`. For each maximal same-`at` run, this treats the
/// cluster as a parallel move, where each action is one `(src -> dst)` transfer at that position,
/// and runs it through `orderMoves`, the SAME routine and scratch cycle-break the control-flow
/// edges use. It then re-tags the ordered primitive moves as actions at that position. The result
/// is still ascending by `at`, and within a cluster every source is read before it is overwritten.
/// The caller owns the returned slice. Reusing the edge resolver is what lets the aarch64 bridge
/// drop its ad-hoc same-position hazard detector: the ordering makes the fixed drain order always
/// safe.
///
/// The parallel-move invariants `orderClassMoves` relies on hold for an intra-block cluster
/// exactly as for an edge. Every spill slot names a distinct interval, so within one position a
/// slot is never both a source and a destination. A store writes a fresh slot no other action
/// reads, and a reload reads a slot no other action writes. So every register cycle is reg-to-reg
/// and every slot-to-slot move is independent, and the scratch routing is never nested inside a
/// held cycle.
///
/// A reload-at-use split adds a same-position pattern this paragraph must cover: ONE source feeds
/// BOTH a reload and an early store at the position of the use. `buildAllocation` gives the store
/// the location the value holds just before that position, which is the same location the reload
/// reads. Two transfers out of one source are not a hazard for a parallel move. The source is read,
/// never written, so neither sentence above breaks, and `orderMoves` is free to emit the pair in
/// either order.
fn orderIntraActions(allocator: std.mem.Allocator, sorted: []const Action, desc: *const RegDescription) Error![]Action {
    var out: std.ArrayList(Action) = .empty;
    errdefer out.deinit(allocator);

    var moves: std.ArrayList(Move) = .empty;
    defer moves.deinit(allocator);

    var i: usize = 0;
    while (i < sorted.len) {
        const at = sorted[i].at;
        var j = i;
        while (j < sorted.len and sorted[j].at == at) : (j += 1) {}

        moves.clearRetainingCapacity();
        for (sorted[i..j]) |a| {
            try moves.append(allocator, .{ .src = a.src, .dst = a.dst, .class = a.class, .value = a.value });
        }
        const ordered = try orderMoves(allocator, moves.items, desc);
        defer allocator.free(ordered);
        for (ordered) |m| {
            try out.append(allocator, .{
                .at = at,
                .kind = actionKind(m.src, m.dst),
                .class = m.class,
                .src = m.src,
                .dst = m.dst,
                .value = m.value,
            });
        }
        i = j;
    }
    return out.toOwnedSlice(allocator);
}

/// Invoke `f(iv)` for every placed VALUE interval, both the originals and the split children (fixed
/// intervals and unplaced intervals are skipped). Keeps the two storage lists in one walk.
fn forEachPlacedValue(originals: []const Interval, children: []const *Interval, ctx: anytype, comptime f: fn (@TypeOf(ctx), *const Interval) Error!void) Error!void {
    for (originals) |*iv| {
        if (iv.fixed_reg != null) continue;
        if (iv.value == null) continue;
        // The scan places every value interval it processes. A null here would silently drop a
        // segment and miscompile, so it is a programmer error, not a skip.
        std.debug.assert(iv.location != null);
        try f(ctx, iv);
    }
    for (children) |iv| {
        std.debug.assert(iv.fixed_reg == null);
        std.debug.assert(iv.value != null);
        std.debug.assert(iv.location != null);
        try f(ctx, iv);
    }
}

/// Collapse the placed intervals into an `Allocation`. A value now owns MULTIPLE intervals (a parent
/// plus split children) with different locations, so gather every interval per value, sort by
/// `start()`, and emit one ascending segment per interval (merging adjacent identical-location
/// segments). Also records the per-class spill-slot counts and the callee-saved registers used.
fn buildAllocation(allocator: std.mem.Allocator, func: *const Function, intervals: []const Interval, children: []const *Interval, slots: []const u32, desc: *const RegDescription) AllocateError!Allocation {
    var result = Allocation{};
    errdefer result.deinit(allocator);

    // Block bounds drive the intra- vs cross-block classification of every segment transition below.
    const bounds = try computeBlockBounds(allocator, func);
    defer allocator.free(bounds.from);
    defer allocator.free(bounds.to);

    // Intra-block data moves (spill, reload, reg-move) accumulated across every value, sorted
    // ascending by `at` at the end. A cross-block transition is NOT an action here. Resolution
    // emits it as an edge move instead, so this only flips `needs_resolution`, so the backend
    // bails instead of miscompiling.
    var actions: std.ArrayList(Action) = .empty;
    errdefer actions.deinit(allocator);

    // Group every placed value interval (originals + children) by its value.
    var groups: std.AutoHashMapUnmanaged(Value, std.ArrayList(*const Interval)) = .empty;
    defer {
        var git = groups.iterator();
        while (git.next()) |e| e.value_ptr.deinit(allocator);
        groups.deinit(allocator);
    }
    const Grouper = struct {
        allocator: std.mem.Allocator,
        groups: *std.AutoHashMapUnmanaged(Value, std.ArrayList(*const Interval)),
        fn add(self: @This(), iv: *const Interval) Error!void {
            const gop = try self.groups.getOrPut(self.allocator, iv.value.?);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(self.allocator, iv);
        }
    };
    try forEachPlacedValue(intervals, children, Grouper{ .allocator = allocator, .groups = &groups }, Grouper.add);

    // Emit each value's ascending multi-segment list.
    var git = groups.iterator();
    while (git.next()) |e| {
        const list = e.value_ptr;
        std.mem.sort(*const Interval, list.items, {}, intervalStartLessThanConst);
        var segs: std.ArrayList(Segment) = .empty;
        errdefer segs.deinit(allocator);
        // The interval each segment came from, kept beside the segment list. A `store_at` lives on
        // the interval, not on the segment, and the transition loop below must read it.
        var seg_owner: std.ArrayList(*const Interval) = .empty;
        defer seg_owner.deinit(allocator);
        for (list.items) |iv| {
            const loc = iv.location.?;
            if (segs.items.len > 0 and locEql(segs.items[segs.items.len - 1].loc, loc)) continue;
            try segs.append(allocator, .{ .from = iv.start(), .loc = loc });
            try seg_owner.append(allocator, iv);
        }
        // Every consecutive segment pair is a location change the emitter must realize. An
        // INTRA-block change, where both sides fall in one block, becomes an `Action` at the later
        // segment's `from`. A CROSS-block change is an edge move resolution owns, so it only
        // records `needs_resolution`.
        const class = list.items[0].class;
        var i: usize = 0;
        while (i + 1 < segs.items.len) : (i += 1) {
            const a = segs.items[i];
            const b = segs.items[i + 1];
            var at = b.from;
            var src = a.loc;
            // An interval the reload-at-use split made carries `store_at`. Its value must reach the
            // slot BEFORE the interval starts, because the instruction at the earlier position
            // clobbers the register the value sits in. So the action moves in front of that
            // instruction, and it reads what the value occupies just before that position, not the
            // register the clobber is about to destroy.
            if (seg_owner.items[i + 1].store_at) |store_pos| {
                at = store_pos;
                src = segmentLocBefore(segs.items[0 .. i + 1], store_pos);
                // The value is already in that slot, so the store would copy a slot onto itself.
                // Spill-slot coalescing puts every piece of one value on one slot, which makes this
                // the common outcome.
                if (locEql(src, b.loc)) continue;
            }
            // A transition is cross-block, resolved on the edge, ONLY when the later segment begins
            // EXACTLY on a block-entry position. Any other transition happens mid-block and is an
            // intra-block action, even when the earlier segment began in an earlier block. A value
            // held in a register across a block boundary and evicted mid-block must be stored HERE,
            // not on the edge, since the edge sees the same register on both sides, so it emits no
            // move. Classifying such a mid-block spill as cross-block drops the store, a silent
            // miscompile.
            const at_block = blockOfPos(bounds.from, bounds.to, at);
            const is_cross_block = at == bounds.from[at_block];
            if (is_cross_block) {
                result.needs_resolution = true;
                continue;
            }
            try actions.append(allocator, .{ .at = at, .kind = actionKind(src, b.loc), .class = class, .src = src, .dst = b.loc, .value = e.key_ptr.* });
        }

        const owned = try segs.toOwnedSlice(allocator);
        errdefer allocator.free(owned);
        try result.segments.put(allocator, e.key_ptr.*, owned);
    }

    // Actions land in ascending-`at` order for the emitter's single-cursor drain, and every
    // same-position cluster is ordered into a hazard-free parallel-move sequence. Draining the
    // result in order can never clobber a live value: a store's source is read before a reload
    // overwrites that register, a register cycle is broken through the class scratch, and a
    // slot-to-slot shuffle is expanded through it. This reuses `orderMoves`, the edge-move
    // ordering, not a second resolver.
    std.mem.sort(Action, actions.items, {}, actionAtLessThan);
    const raw_actions = try actions.toOwnedSlice(allocator);
    defer allocator.free(raw_actions);
    result.actions = try orderIntraActions(allocator, raw_actions, desc);

    // Copy the accumulated per-class slot counts into an owned slice for the result. The result owns
    // it from here, so `result.deinit` frees it on a later error.
    const slot_counts = try allocator.alloc(u32, desc.classes.len);
    std.debug.assert(slots.len == desc.classes.len);
    @memcpy(slot_counts, slots);
    result.slot_count_per_class = slot_counts;

    // Record the callee-saved registers any value segment landed in, so the prologue saves them.
    const Saver = struct {
        allocator: std.mem.Allocator,
        used: *std.ArrayList(UsedSaved),
        desc: *const RegDescription,
        fn add(self: @This(), iv: *const Interval) Error!void {
            const reg = switch (iv.location.?) {
                .reg => |r| r,
                .slot => return,
            };
            // A multi-register value occupies its WHOLE span, so EVERY callee-saved register of the
            // span needs a prologue save. Recording the base only would leave the second half of a
            // pair unsaved, and the function would destroy its caller's copy.
            var k: u16 = 0;
            while (k < iv.regs) : (k += 1) {
                const rr = reg +| k;
                if (!containsReg(self.desc.classes[iv.class].callee_saved, rr)) continue;
                var seen = false;
                for (self.used.items) |u| {
                    if (u.class == iv.class and u.reg == rr) seen = true;
                }
                if (seen) continue;
                try self.used.append(self.allocator, .{ .class = iv.class, .reg = rr });
            }
        }
    };
    var used: std.ArrayList(UsedSaved) = .empty;
    errdefer used.deinit(allocator);
    try forEachPlacedValue(intervals, children, Saver{ .allocator = allocator, .used = &used, .desc = desc }, Saver.add);
    result.used_callee_saved = try used.toOwnedSlice(allocator);

    return result;
}

// ===========================================================================
// RESOLVEDATAFLOW (Wimmer & Franz Fig 8) plus the standard parallel-move
// ordering. After the scan, a value may live in DIFFERENT locations on the two
// sides of a control-flow edge. The splitter placed it in a register in one
// block and a slot in another, or a block parameter simply lands in a different
// register than the argument that feeds it. Each such difference becomes a MOVE
// on that edge. The raw move set of one edge may contain conflicts, where one
// move's destination is another's source, and cycles, a register swap. So each
// edge's moves are ordered into a valid sequence. Every source is read before
// it is overwritten, cycles are broken through the class scratch register, and
// a slot-to-slot shuffle is routed through the class scratch too, since no
// target moves memory to memory in one op. The backend emits the ordered list
// op by op with no further reordering.
//
// PRECONDITION: the function has NO critical edge. Resolution places moves at
// an edge, and a critical edge, a multi-successor `if` block feeding a
// multi-predecessor block, has no block that can host them without corrupting
// the sibling edge. The driver calls `splitCriticalEdges` before building the
// RegDescription, so numbering stays consistent. `assertNoCriticalEdges` fails
// loudly on a wiring mistake. `allocate` never splits edges itself, since that
// would invalidate the already-built positions.
// ===========================================================================

/// The location the value occupies JUST BEFORE `pos`: the location of the last segment that starts
/// strictly before `pos`. `segs` is ascending by `from` and holds at least one such segment.
///
/// This is the source an early store reads. It is NOT the location of the segment that starts at
/// `pos`. A store and a reload at one position run as a PARALLEL move, so both must read the same
/// source, or the ordering can run the store first and read a register the reload has not filled
/// yet. Where two pieces beside each other share a location, their segments merge into one, and that
/// one segment starts before `pos` and already names the correct source. So this walk is correct for
/// both shapes.
fn segmentLocBefore(segs: []const Segment, pos: u32) Location {
    std.debug.assert(segs.len > 0);
    std.debug.assert(segs[0].from < pos);
    var loc = segs[0].loc;
    for (segs) |s| {
        if (s.from < pos) loc = s.loc;
    }
    return loc;
}

/// The location a value occupies at position `pos`, read from its ascending segment list: the
/// location of the last segment that starts at or before `pos`. Programmer error if `pos` precedes
/// the value's first segment (the caller only looks up positions the value is defined at or past).
fn locationAt(segs: []const Segment, pos: u32) Location {
    std.debug.assert(segs.len > 0);
    std.debug.assert(segs[0].from <= pos);
    var loc = segs[0].loc;
    for (segs) |s| {
        if (s.from <= pos) loc = s.loc;
    }
    return loc;
}

/// True iff some VALUE interval of `v`, an original or a split child, never a fixed interval,
/// covers `pos`. A value's lifetime is the union of its intervals, so this is its true liveness
/// at `pos`.
/// Every interval that belongs to a value, so asking whether a value is live costs a lookup and a
/// walk of that value's own intervals instead of a scan of the whole function's.
///
/// `resolveDataFlow` asks that question once per value per edge. Scanning every interval each time
/// made the pass cubic in the function: a 735-block body out of a C toolchain reached roughly
/// 5 * 10^10 interval checks and did not finish.
const LiveIndex = struct {
    map: std.AutoHashMapUnmanaged(Value, std.ArrayListUnmanaged(*const Interval)) = .empty,

    fn build(allocator: std.mem.Allocator, intervals: []const Interval, children: []const *Interval) Error!LiveIndex {
        var self: LiveIndex = .{};
        errdefer self.deinit(allocator);
        for (intervals) |*iv| {
            if (iv.fixed_reg != null) continue;
            const v = iv.value orelse continue;
            try self.add(allocator, v, iv);
        }
        for (children) |iv| {
            std.debug.assert(iv.fixed_reg == null);
            try self.add(allocator, iv.value.?, iv);
        }
        return self;
    }

    fn add(self: *LiveIndex, allocator: std.mem.Allocator, v: Value, iv: *const Interval) Error!void {
        const slot = try self.map.getOrPut(allocator, v);
        if (!slot.found_existing) slot.value_ptr.* = .empty;
        try slot.value_ptr.append(allocator, iv);
    }

    fn deinit(self: *LiveIndex, allocator: std.mem.Allocator) void {
        var it = self.map.valueIterator();
        while (it.next()) |list| list.deinit(allocator);
        self.map.deinit(allocator);
    }

    /// True iff any interval of `v` covers `pos`. Same answer as a scan of every interval.
    fn liveAt(self: *const LiveIndex, v: Value, pos: u32) bool {
        const list = self.map.getPtr(v) orelse return false;
        for (list.items) |iv| if (iv.covers(pos)) return true;
        return false;
    }
};

/// True iff `v` is a block parameter of `block`.
fn isParamOf(func: *const Function, block: Block, v: Value) bool {
    for (func.blockParams(block)) |p| {
        if (p == v) return true;
    }
    return false;
}

/// RESOLVEDATAFLOW: fill `result.edge_moves` with one ordered `EdgeMoves` per control-flow edge that
/// actually needs a shuffle. Consumes the (post-scan) intervals for liveness and `result.segments`
/// for locations, so it must run before `freeIntervals`.
fn resolveDataFlow(
    allocator: std.mem.Allocator,
    func: *const Function,
    desc: *const RegDescription,
    intervals: []const Interval,
    children: []const *Interval,
    result: *Allocation,
) Error!void {
    if (std.debug.runtime_safety and !desc.hosts_critical_edge_moves) try assertNoCriticalEdges(allocator, func);

    const bounds = try computeBlockBounds(allocator, func);
    defer allocator.free(bounds.from);
    defer allocator.free(bounds.to);
    var live = try LiveIndex.build(allocator, intervals, children);
    defer live.deinit(allocator);

    var edges: std.ArrayList(EdgeMoves) = .empty;
    errdefer {
        for (edges.items) |em| allocator.free(em.moves);
        edges.deinit(allocator);
    }

    const nblocks = func.blockCount();
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        // An `if` instruction contributes its two edges, then and else. Each carries its own args.
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                try addEdgeMoves(allocator, func, desc, &live, result, bounds.from, bounds.to, &edges, block, cf.then);
                try addEdgeMoves(allocator, func, desc, &live, result, bounds.from, bounds.to, &edges, block, cf.@"else");
            }
        }
        // A `jump` terminator contributes one edge. A `ret` contributes none.
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| try addEdgeMoves(allocator, func, desc, &live, result, bounds.from, bounds.to, &edges, block, j),
            .ret => {},
        };
    }

    result.edge_moves = try edges.toOwnedSlice(allocator);
}

/// Compute and store the ordered move list for one edge `pred -> edge.target`. The raw move set is
/// (1) one move per successor PARAMETER whose location differs from the location of the ARGUMENT the
/// predecessor passes for it, and (2) one move per NON-parameter value that is live-in to the
/// successor and whose location differs across the edge. An edge with no differing location adds no
/// `EdgeMoves`.
fn addEdgeMoves(
    allocator: std.mem.Allocator,
    func: *const Function,
    desc: *const RegDescription,
    live: *const LiveIndex,
    result: *const Allocation,
    block_from: []const u32,
    block_to: []const u32,
    edges: *std.ArrayList(EdgeMoves),
    pred: Block,
    edge: Jump,
) Error!void {
    const succ = edge.target;
    // The predecessor's branch executes at its last position. The successor is entered at its
    // parameter row. A location looked up at `pt` is the value's placement as control leaves
    // `pred`, and at `ss` its placement as control enters `succ`.
    const pt = block_to[@backingInt(pred)] - 1;
    const ss = block_from[@backingInt(succ)];

    var raw: std.ArrayList(Move) = .empty;
    defer raw.deinit(allocator);

    // (1) Block-parameter moves: the argument's location at pred exit into the parameter's location
    // at succ entry. Same length is an IR invariant (verification guarantees arg/param arity).
    const params = func.blockParams(succ);
    const args = func.blockArgs(edge);
    std.debug.assert(params.len == args.len);
    for (params, args) |p, a| {
        // Every used value has a segment by invariant (a def, even a dead one, gets a minimal interval).
        // A missing segment is an invariant break, not a move to skip: skipping it would silently drop
        // the move (a miscompile), so fail loudly instead.
        const a_segs = result.segments.get(a) orelse {
            std.debug.assert(false);
            continue;
        };
        const p_segs = result.segments.get(p) orelse {
            std.debug.assert(false);
            continue;
        };
        const from = locationAt(a_segs, pt);
        const to = locationAt(p_segs, ss);
        if (!locEql(from, to)) {
            // The move transfers the parameter's bits (same IR type as the argument), so `p` names the
            // width for a width-aware backend.
            const insts = func.blockInsts(pred);
            const last_result = if (insts.len > 0) func.instResult(insts[insts.len - 1]) else null;
            const class = desc.classOf(desc.ctx, func, p);
            try raw.append(allocator, .{
                .src = from,
                .dst = to,
                .class = class,
                .value = p,
                .coalesce_result = !live.liveAt(a, ss) and last_result == a,
                .source_dead = !live.liveAt(a, ss),
                .destination_free_other_edges = destinationFreeOnOtherEdges(func, desc, live, result, block_from, pred, succ, class, to),
            });
        }
    }

    // (2) Non-parameter live-in moves: a value that flows THROUGH the edge (live-in to succ, not a
    // succ parameter) and whose location changes across the edge. A value only live-out of pred but
    // dead at succ entry is not moved.
    var it = result.segments.iterator();
    while (it.next()) |e| {
        const v = e.key_ptr.*;
        if (isParamOf(func, succ, v)) continue;
        if (!live.liveAt(v, ss)) continue;
        const segs = e.value_ptr.*;
        // Live-in to succ across this edge implies defined before the edge, so both lookups are valid.
        std.debug.assert(segs[0].from <= ss);
        std.debug.assert(segs[0].from <= pt);
        const from = locationAt(segs, pt);
        const to = locationAt(segs, ss);
        if (!locEql(from, to)) {
            try raw.append(allocator, .{ .src = from, .dst = to, .class = desc.classOf(desc.ctx, func, v), .value = v });
        }
    }

    if (raw.items.len == 0) return;

    const ordered = try orderMoves(allocator, raw.items, desc);
    errdefer allocator.free(ordered);
    try edges.append(allocator, .{ .pred = pred, .succ = succ, .moves = ordered });
}

fn destinationFreeOnOtherEdges(
    func: *const Function,
    desc: *const RegDescription,
    live: *const LiveIndex,
    result: *const Allocation,
    block_from: []const u32,
    pred: Block,
    selected_succ: Block,
    class: u16,
    destination: Location,
) bool {
    if (!locIsReg(destination)) return false;
    var alternative: ?Block = null;
    for (func.blockInsts(pred)) |inst| switch (func.opcode(inst)) {
        .@"if" => |cf| for ([_]Jump{ cf.then, cf.@"else" }) |edge| {
            if (edge.target == selected_succ) continue;
            if (alternative != null and alternative.? != edge.target) return false;
            alternative = edge.target;
        },
        else => {},
    };
    if (func.terminator(pred)) |term| switch (term) {
        .jump => |edge| if (edge.target != selected_succ) {
            if (alternative != null and alternative.? != edge.target) return false;
            alternative = edge.target;
        },
        .ret => {},
    };
    if (alternative == null and func.blockInsts(pred).len == 0) {
        var origin: ?Block = null;
        for (0..func.blockCount()) |block_index| {
            const candidate: Block = @fromBackingInt(@intCast(block_index));
            for (func.blockInsts(candidate)) |inst| switch (func.opcode(inst)) {
                .@"if" => |cf| {
                    const reaches_pred = cf.then.target == pred or cf.@"else".target == pred;
                    if (!reaches_pred) continue;
                    if (origin != null and origin.? != candidate) return false;
                    origin = candidate;
                    const sibling = if (cf.then.target == pred) cf.@"else".target else cf.then.target;
                    if (sibling != pred) alternative = sibling;
                },
                else => {},
            };
        }
    }
    const other = alternative orelse return false;
    const other_start = block_from[@backingInt(other)];
    var it = result.segments.iterator();
    while (it.next()) |entry| {
        const value = entry.key_ptr.*;
        if (!live.liveAt(value, other_start)) continue;
        if (desc.classOf(desc.ctx, func, value) != class) continue;
        const segments = entry.value_ptr.*;
        if (segments.len == 0 or segments[0].from > other_start) continue;
        if (locEql(locationAt(segments, other_start), destination)) return false;
    }
    return true;
}

/// True iff `loc` is a register (rather than a spill slot).
fn locIsReg(loc: Location) bool {
    return switch (loc) {
        .reg => true,
        .slot => false,
    };
}

/// A stable u64 key for a `Location`, disjoint across the reg/slot spaces (register keys in the low
/// half, slot keys in the high half). Used by the ordering validator's content simulation.
fn locKey(loc: Location) u64 {
    return switch (loc) {
        .reg => |r| r,
        .slot => |s| (@as(u64, 1) << 32) | s,
    };
}

/// Order a raw parallel-move set into a valid emission sequence, grouping by class (a move never
/// conflicts with one of another class, since the register/slot spaces are per class) and ordering
/// each class independently through `orderClassMoves`. The caller owns the returned slice. Exposed
/// for white-box testing of the cycle/swap and slot->slot routing.
pub fn orderMoves(allocator: std.mem.Allocator, raw: []const Move, desc: *const RegDescription) Error![]Move {
    std.debug.assert(desc.scratch.len == desc.classes.len);
    var out: std.ArrayList(Move) = .empty;
    errdefer out.deinit(allocator);
    for (0..desc.classes.len) |ci| {
        const class_idx: u16 = @intCast(ci);
        const s2: ?u16 = if (ci < desc.scratch2.len) desc.scratch2[ci] else null;
        try orderClassMoves(allocator, class_idx, raw, desc.scratch[ci], s2, &out);
    }
    return out.toOwnedSlice(allocator);
}

/// True iff some pending move OTHER than `self_i` still reads `loc` as its source (so writing `loc`
/// now would clobber a value not yet moved).
fn readByOther(pending: []const Move, self_i: usize, loc: Location) bool {
    for (pending, 0..) |m, j| {
        if (j == self_i) continue;
        if (locEql(m.src, loc)) return true;
    }
    return false;
}

/// The standard parallel-move sequencing for one class. Repeatedly emit a move whose destination no
/// other pending move still reads (safe to overwrite). When only cycles remain, break one by routing
/// a node's value through the class scratch register: emit `scratch <- src`, retarget that move to
/// read the scratch, and continue (the location it used to read is now free, unblocking the rest of
/// the cycle). A slot->slot move is expanded to `scratch <- slot` then `slot <- scratch` at emit time
/// (memory cannot move to memory in one op). Appends the ordered primitive moves to `out`.
///
/// Cycle handling depends on whether any spill slot is BOTH a source and a destination among this
/// class's moves. Without a slot conflict (the historical case: each slot names a unique interval, so
/// slots never both send and receive), every cycle is reg->reg and the single class `scratch` breaks
/// it, byte-identical to before. WITH a slot conflict (spill-slot coalescing merged a parameter and
/// its argument, so a value in a slot and the same slot receiving another value can sit in one cycle),
/// the cycle value is routed through the SECOND scratch `scratch2` instead, leaving `scratch` free to
/// realize any slot->slot memory move drained while the cycle is held. A slot conflict only reaches
/// here when the backend provided `scratch2` (coalescing commits such a placement only then), so the
/// `scratch2 == null` branch is unreachable and fails closed.
fn orderClassMoves(
    allocator: std.mem.Allocator,
    class_idx: u16,
    raw: []const Move,
    scratch_reg: u16,
    scratch2_reg: ?u16,
    out: *std.ArrayList(Move),
) Error!void {
    var pending: std.ArrayList(Move) = .empty;
    defer pending.deinit(allocator);
    for (raw) |m| {
        if (m.class == class_idx) try pending.append(allocator, m);
    }
    if (pending.items.len == 0) return;

    const scratch_loc: Location = .{ .reg = scratch_reg };
    const scratch2_loc: ?Location = if (scratch2_reg) |r| .{ .reg = r } else null;
    // Both scratch registers are reserved, so no value ever lives there: no raw move may touch either.
    for (pending.items) |m| {
        std.debug.assert(!locEql(m.src, scratch_loc));
        std.debug.assert(!locEql(m.dst, scratch_loc));
        if (scratch2_loc) |s2| {
            std.debug.assert(!locEql(m.src, s2));
            std.debug.assert(!locEql(m.dst, s2));
        }
    }

    // A slot both source and destination means a cycle can contain a slot; break such cycles through
    // scratch2. `cycle_loc` is where a broken cycle node's value is parked: scratch2 under a conflict,
    // else the ordinary scratch (byte-identical single-scratch path).
    // A slot is both a source and a destination only after spill-slot coalescing merged a slot, which
    // `coalesceSpillSlots` commits ONLY when every class has a scratch2. So a conflict here guarantees
    // scratch2 is present; the `orelse` is an unreachable invariant, not a runtime path.
    const has_slot_conflict = slotBothSrcAndDst(pending.items);
    const cycle_loc: Location = if (has_slot_conflict) (scratch2_loc orelse unreachable) else scratch_loc;

    const out_start = out.items.len;
    var scratch_busy = false; // scratch held: a slot->slot expansion, or a no-conflict cycle break
    var scratch2_busy = false; // scratch2 held: a slot-conflict cycle break
    // Each loop iteration either emits one pending move (shrinking `pending`) or breaks one cycle
    // (which unblocks at least one emit next), so the count is bounded by twice the move count.
    const bound: usize = pending.items.len * 2 + 4;
    var iters: usize = 0;
    while (pending.items.len > 0) {
        iters += 1;
        std.debug.assert(iters <= bound);

        var free_idx: ?usize = null;
        for (pending.items, 0..) |m, i| {
            if (readByOther(pending.items, i, m.dst)) continue;
            free_idx = i;
            break;
        }

        if (free_idx) |i| {
            const m = pending.orderedRemove(i);
            try emitPrimitive(allocator, out, m, scratch_loc, scratch2_loc, class_idx, &scratch_busy, &scratch2_busy);
            continue;
        }

        // Only cycles remain. Break one by saving its source into the cycle scratch, then reading the
        // scratch in its place; the location it used to read is now free, unblocking the rest.
        const m0 = &pending.items[0];
        if (has_slot_conflict) {
            std.debug.assert(!scratch2_busy);
            scratch2_busy = true;
        } else {
            std.debug.assert(!scratch_busy);
            // Without a slot conflict every cycle node is reg->reg (the classic invariant).
            std.debug.assert(locIsReg(m0.src) and locIsReg(m0.dst));
            scratch_busy = true;
        }
        // The save routes m0's value through the cycle scratch, so it carries m0's value for the width.
        // m0.src may be a slot under a conflict, making this a load rather than a reg move.
        try out.append(allocator, .{ .src = m0.src, .dst = cycle_loc, .class = class_idx, .value = m0.value });
        m0.src = cycle_loc;
        m0.coalesce_result = false;
        m0.source_dead = false;
    }
    std.debug.assert(!scratch_busy and !scratch2_busy);

    if (std.debug.runtime_safety) {
        try assertOrderingValid(allocator, class_idx, raw, out.items[out_start..]);
    }
}

/// True iff some spill slot in `moves` is the source of one move and the destination of a DIFFERENT
/// move. That is the one situation the single-scratch cycle break cannot serve (a cycle may then
/// contain a slot both sent and received), so it selects the scratch2 routing. A self-move (a slot to
/// itself) is not a conflict: it moves nothing.
fn slotBothSrcAndDst(moves: []const Move) bool {
    for (moves, 0..) |a, i| {
        const s = switch (a.src) {
            .slot => |x| x,
            .reg => continue,
        };
        for (moves, 0..) |b, j| {
            if (i == j) continue;
            switch (b.dst) {
                .slot => |y| if (y == s and a.class == b.class) return true,
                .reg => {},
            }
        }
    }
    return false;
}

/// Emit one ordered move as backend-primitive op(s): a reg source (reg->reg move or reg->slot store)
/// and a slot->reg load pass through unchanged, while a slot->slot shuffle expands to a load into the
/// scratch then a store out of it. A move that READS either scratch closes a broken cycle, so that
/// scratch is free again after it. A move retargeted onto scratch2 reads a register, so it never
/// re-enters the slot->slot path and never needs `scratch` while scratch2 is held.
fn emitPrimitive(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(Move),
    m: Move,
    scratch_loc: Location,
    scratch2_loc: ?Location,
    class_idx: u16,
    scratch_busy: *bool,
    scratch2_busy: *bool,
) Error!void {
    const closes = locEql(m.src, scratch_loc);
    const closes2 = if (scratch2_loc) |s2| locEql(m.src, s2) else false;
    switch (m.src) {
        .reg => try out.append(allocator, m),
        .slot => switch (m.dst) {
            .reg => try out.append(allocator, m),
            .slot => {
                // Memory-to-memory needs the scratch, which is free outside a cycle break. Both halves
                // route `m`'s value through the scratch, so they carry its value for the width.
                std.debug.assert(!scratch_busy.*);
                try out.append(allocator, .{ .src = m.src, .dst = scratch_loc, .class = class_idx, .value = m.value });
                try out.append(allocator, .{ .src = scratch_loc, .dst = m.dst, .class = class_idx, .value = m.value });
            },
        },
    }
    if (closes) scratch_busy.* = false;
    if (closes2) scratch2_busy.* = false;
}

/// Validate an ordered class sequence realizes the raw parallel move: simulate each location's
/// contents (a token per original source) through the ordered ops, then assert every raw move's
/// destination ends holding its source's original value. Catches any read-after-overwrite ordering
/// bug (including a mishandled cycle or scratch clobber). Debug-only (allocates a scratch map).
fn assertOrderingValid(
    allocator: std.mem.Allocator,
    class_idx: u16,
    raw: []const Move,
    ordered: []const Move,
) Error!void {
    var content: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    defer content.deinit(allocator);
    for (raw) |m| {
        if (m.class != class_idx) continue;
        const k = locKey(m.src);
        try content.put(allocator, k, k);
    }
    for (ordered) |m| {
        // A source must have been initialized (an original source, or the scratch written earlier).
        const val = content.get(locKey(m.src)).?;
        try content.put(allocator, locKey(m.dst), val);
    }
    for (raw) |m| {
        if (m.class != class_idx) continue;
        const got = content.get(locKey(m.dst)).?;
        std.debug.assert(got == locKey(m.src));
    }
}

/// Debug assertion that the function has NO critical edge: a `>1`-successor `if` block feeding a
/// `>1`-predecessor block. Resolution assumes the driver split them first. A violation is a
/// wiring bug, surfaced here rather than as a silent miscompile.
fn assertNoCriticalEdges(allocator: std.mem.Allocator, func: *const Function) Error!void {
    const nblocks = func.blockCount();
    if (nblocks == 0) return;

    const pred_count = try allocator.alloc(u32, nblocks);
    defer allocator.free(pred_count);
    @memset(pred_count, 0);
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                pred_count[@backingInt(cf.then.target)] += 1;
                pred_count[@backingInt(cf.@"else".target)] += 1;
            }
        }
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| pred_count[@backingInt(j.target)] += 1,
            .ret => {},
        };
    }

    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                // The `if` block already has two successors, so either target with more than one
                // predecessor makes that edge critical.
                std.debug.assert(pred_count[@backingInt(cf.then.target)] <= 1);
                std.debug.assert(pred_count[@backingInt(cf.@"else".target)] <= 1);
            }
        }
    }
}

// ===========================================================================
// The debug verifier (VERIFYINTERVALS).
//
// A white-box checker that validates a COMPLETED allocation and runs inside
// `allocate` whenever `std.debug.runtime_safety` is on, in every test and
// debug build. So an allocation bug fails loudly at an assert instead of
// silently miscompiling. It never runs under ReleaseFast, so the production
// JIT keeps its speed. It operates on the final intervals, the originals AND
// the split children flattened into one slice, and checks three soundness
// properties:
//
//   1. REGISTER EXCLUSIVITY: no two same-class intervals whose register SPANS
//      overlap have overlapping live ranges. This is the core soundness
//      property. A value that occupies N consecutive registers is compared over
//      its whole span, not its base alone, so a two-register value sitting on
//      top of its neighbor is caught here.
//   2. MUST_HAVE_REGISTER: every `must_have_register` use is covered by a
//      register-located interval of its value, never only a spill slot.
//   3. ASSIGNMENT: every value interval with a use was placed somewhere.
//   4. SPAN LEGALITY: a placed interval's base register meets the alignment its
//      width demands, and its span fits the register-index space.
//   5. EARLY STORE: an interval with `store_at` reads a location that still
//      holds the value at that position, and owns its slot over the whole
//      prefix from the store to its own start. A reload-at-use split is the
//      only maker of such an interval, and it is the first thing that makes a
//      slot busy OUTSIDE the ranges of the interval that owns it. Slot
//      exclusivity was true by construction before spill-slot coalescing, and
//      the coalescer polices itself, so this is where the new obligation is
//      answered rather than argued.
//
// The two legitimate same-span overlaps, a value interval and its OWN
// entry-parameter fixed interval at entry, and a coalesced copy pair, are
// exempt from check 1. Both share a WHOLE span. A PARTIAL span overlap is never
// legitimate, so it stays a violation even for such a pair.
// ===========================================================================

/// One thing the allocation got wrong, found by `verifyIntervals`. `a` and `b` index the intervals
/// slice passed to the verifier, and `b == a` for the single-interval checks. `pos` is the program
/// position the violation manifests at.
pub const Violation = struct {
    kind: enum { reg_overlap, must_have_spilled, unassigned, misaligned_span, store_src_dead, store_slot_busy },
    a: usize,
    b: usize,
    pos: u32,
};

/// The physical register an interval OCCUPIES, or null when it holds none: a spilled value
/// interval, or a value interval the scan never placed. A fixed interval occupies its
/// `fixed_reg`. A placed value interval occupies its assigned `.reg`. This is the nullable
/// analogue of `assignedReg`.
fn occupiedReg(it: *const Interval) ?u16 {
    if (it.fixed_reg) |fr| return fr;
    const loc = it.location orelse return null;
    return switch (loc) {
        .reg => |r| r,
        .slot => null,
    };
}

fn baseKey(class: u16, reg: u16) u32 {
    return (@as(u32, class) << 16) | reg;
}

/// True iff the pair is a value interval and its OWN entry-parameter fixed interval, the single
/// legitimate same-(class, reg) overlap (the ABI register they share at entry over `[0, 1)`). Exactly
/// one of the pair is a fixed interval (`fixed_reg != null`) and both carry the same pinned value.
fn isEntryParamHintPair(a: *const Interval, b: *const Interval) bool {
    const av = a.value orelse return false;
    const bv = b.value orelse return false;
    if (av != bv) return false;
    return (a.fixed_reg != null) != (b.fixed_reg != null);
}

/// True iff the two intervals occupy the SAME register span: same base, same width. Both legitimate
/// same-register overlaps, an entry-parameter pin and a coalesced copy pair, share a whole span, so
/// the exemptions in check 1 are gated on this. A PARTIAL overlap, for example a two-register value
/// based one register into another two-register value, is never legitimate and stays a violation.
/// For a one-register model this is exactly the `base_a == base_b` the check already required before
/// reaching an exemption.
fn sameSpan(a: *const Interval, base_a: u16, b: *const Interval, base_b: u16) bool {
    return base_a == base_b and a.regs == b.regs;
}

/// The earliest position two same-(class, reg) intervals genuinely conflict at, or null. When one is a
/// CALL-CLOBBER fixed interval (`value == null`) the read-before-clobber rule applies (a value may READ
/// an operand in a caller-saved register AT the call and die before the clobber takes effect), so the
/// conflict is `fixedClobberConflict`, EXACTLY the rule the scan itself allocated by. Any other pair
/// conflicts wherever their ranges intersect.
fn occupancyConflict(a: *const Interval, b: *const Interval) ?u32 {
    if (a.fixed_reg != null and a.value == null) return fixedClobberConflict(b, a);
    if (b.fixed_reg != null and b.value == null) return fixedClobberConflict(a, b);
    return a.nextIntersection(b);
}

/// True iff some `.reg`-located piece covers `pos`. `pieces` indexes every non-fixed interval of one value.
fn valueInRegAt(intervals: []const Interval, pieces: []const u32, pos: u32) bool {
    for (pieces) |index| {
        const it = &intervals[index];
        const loc = it.location orelse continue;
        switch (loc) {
            .reg => if (it.covers(pos)) return true,
            .slot => {},
        }
    }
    return false;
}

/// True iff some OTHER piece of value `v` still holds the value at `pos`: a piece with a location,
/// starting strictly before `pos`, that stays live up to it. `self` indexes the piece that asks, so
/// a piece never answers about itself.
///
/// "Up to `pos`" means a range `[from, to)` with `from < pos` and `to >= pos`. A range that ends
/// EXACTLY at `pos` counts. Ranges are half-open, so such a range is the value's last piece before
/// `pos`, and a parallel move at `pos` reads the state the instruction at `pos` has not touched yet,
/// which that piece still owns. This is the liveness an early store needs. The store reads the piece
/// just BEFORE the store position, never the piece that starts there, because the piece that starts
/// there is filled by a reload in the same parallel move.
fn valueHeldBefore(intervals: []const Interval, v: Value, pos: u32, self: usize) bool {
    for (intervals, 0..) |*it, i| {
        if (i == self) continue;
        if (it.fixed_reg != null) continue;
        const iv = it.value orelse continue;
        if (iv != v) continue;
        if (it.location == null) continue;
        for (it.ranges) |r| {
            if (r.from < pos and r.to >= pos) return true;
        }
    }
    return false;
}

/// Verify a completed allocation, returning every soundness `Violation`. An empty slice means the
/// allocation is valid. The caller owns and frees the returned slice. See the section header for
/// the three checks. The input is the flattened final intervals, originals plus split children.
/// It is read-only and not freed here.
pub fn verifyIntervals(allocator: std.mem.Allocator, intervals: []const Interval) Error![]Violation {
    var violations: std.ArrayList(Violation) = .empty;
    errdefer violations.deinit(allocator);

    // CHECK 1: register exclusivity. Every pair of same-class intervals whose register SPANS overlap
    // must have disjoint live ranges, except a value interval and its own entry-param fixed interval
    // sharing the ABI register span at entry, or a coalesced copy pair.
    //
    // Only intervals whose spans share a register can conflict, so each interval is compared with the
    // ones based at a register its own span reaches, in index order.
    var by_base: std.AutoHashMapUnmanaged(u32, std.ArrayList(u32)) = .empty;
    defer {
        var lists = by_base.valueIterator();
        while (lists.next()) |list| list.deinit(allocator);
        by_base.deinit(allocator);
    }
    var widest: u16 = 1;
    for (intervals, 0..) |*it, i| {
        const base = occupiedReg(it) orelse continue;
        widest = @max(widest, it.regs);
        const slot = try by_base.getOrPut(allocator, baseKey(it.class, base));
        if (!slot.found_existing) slot.value_ptr.* = .empty;
        try slot.value_ptr.append(allocator, @intCast(i));
    }
    var candidates: std.ArrayList(u32) = .empty;
    defer candidates.deinit(allocator);
    for (intervals, 0..) |*ia, i| {
        const ra = occupiedReg(ia) orelse continue;
        candidates.clearRetainingCapacity();
        var base = ra -| (widest - 1);
        while (base < ra +| ia.regs) : (base += 1) {
            const list = by_base.get(baseKey(ia.class, base)) orelse continue;
            for (list.items) |j| {
                if (j > i) try candidates.append(allocator, j);
            }
        }
        std.mem.sort(u32, candidates.items, {}, std.sort.asc(u32));
        for (candidates.items) |j| {
            const ib = &intervals[j];
            if (ia.class != ib.class) continue;
            const rb = occupiedReg(ib) orelse continue;
            // The FULL span, not just the base. A two-register value based at R4 occupies R4 AND R5,
            // so it conflicts with anything that holds R5 as well. A base-only compare misses that,
            // and a missed conflict is a silent wrong-answer bug.
            if (!spansOverlap(ra, ia.regs, rb, ib.regs)) continue;
            if (sameSpan(ia, ra, ib, rb)) {
                if (isEntryParamHintPair(ia, ib)) continue;
                // A coalesced copy destination and its source share one register span over the
                // single copy position, a no-op move. That is their only overlap (the source dies at
                // the copy), so it is not a conflict.
                if (isCopyCoalescePair(ia, ib) or isDestructiveCoalescePair(ia, ib)) continue;
            }
            if (occupancyConflict(ia, ib)) |pos| {
                try violations.append(allocator, .{ .kind = .reg_overlap, .a = i, .b = j, .pos = pos });
            }
        }
    }

    // CHECK 2: must_have_register satisfaction. Every `must_have_register` use of a value must
    // fall in a `.reg`-located interval of that same value. A use covered ONLY by a `.slot`
    // interval would read an operand from memory where the target forbids it.
    var pieces: std.AutoHashMapUnmanaged(Value, std.ArrayList(u32)) = .empty;
    defer {
        var lists = pieces.valueIterator();
        while (lists.next()) |list| list.deinit(allocator);
        pieces.deinit(allocator);
    }
    for (intervals, 0..) |*it, i| {
        if (it.fixed_reg != null) continue;
        const v = it.value orelse continue;
        const slot = try pieces.getOrPut(allocator, v);
        if (!slot.found_existing) slot.value_ptr.* = .empty;
        try slot.value_ptr.append(allocator, @intCast(i));
    }
    for (intervals, 0..) |*ia, i| {
        if (ia.fixed_reg != null) continue;
        const va = ia.value orelse continue;
        for (ia.uses) |u| {
            if (u.kind != .must_have_register) continue;
            if (!valueInRegAt(intervals, pieces.get(va).?.items, u.pos)) {
                try violations.append(allocator, .{ .kind = .must_have_spilled, .a = i, .b = i, .pos = u.pos });
            }
        }
    }

    // CHECK 3: assignment. Every value interval that has at least one use must have been placed.
    for (intervals, 0..) |*ia, i| {
        if (ia.fixed_reg != null) continue;
        if (ia.value == null) continue;
        if (ia.uses.len == 0) continue;
        if (ia.location == null) {
            try violations.append(allocator, .{ .kind = .unassigned, .a = i, .b = i, .pos = ia.start() });
        }
    }

    // CHECK 4: span legality. A placed interval's BASE must meet the alignment its width demands,
    // and the whole span must fit the register-index space the scan reasons over. A misaligned base
    // is the first shape of bug a width-aware backend hits, for example an odd base handed to a
    // 64-bit address pair, and the hardware would then read the wrong register. An alignment of 1
    // divides every index, so a one-register model never reaches this.
    for (intervals, 0..) |*ia, i| {
        const ra = occupiedReg(ia) orelse continue;
        std.debug.assert(ia.reg_align >= 1);
        if (ra % ia.reg_align == 0 and @as(usize, ra) + ia.regs <= max_phys_regs) continue;
        try violations.append(allocator, .{ .kind = .misaligned_span, .a = i, .b = i, .pos = ia.start() });
    }

    // CHECK 5: the early store. An interval with `store_at` writes its slot IN FRONT of its own
    // first range. No other interval touches a location outside its own ranges, so this interval
    // carries two obligations that belong to it alone.
    //
    // SOURCE. The store position must lie before the interval, and the value must still be in a
    // located piece there. That piece is what the store reads. A dead source means the store writes
    // whatever the register or slot holds now, which is another value's bits.
    //
    // SLOT. The interval must own its slot over the WHOLE prefix `[store_at, start())`, not only
    // over its ranges. The store makes the slot busy from `store_at`, so a value that is still live
    // in that slot anywhere in the prefix loses its bits. `coalesceSpillSlots` is the only pass that
    // puts two values on one slot and it tests the same prefix, so this re-answers the question at
    // the output instead of trusting the pass. An interval with `store_at` and no slot at all cannot
    // meet the obligation either, and is reported the same way.
    for (intervals, 0..) |*ia, i| {
        const p = ia.store_at orelse continue;
        const va = ia.value orelse continue;
        if (p >= ia.start() or !valueHeldBefore(intervals, va, p, i)) {
            try violations.append(allocator, .{ .kind = .store_src_dead, .a = i, .b = i, .pos = p });
            continue;
        }
        // An early store needs a slot to write. A register location, or no location, gives it no
        // target at all, so the slot obligation fails in the plainest way.
        const slot_or_none: ?u32 = if (ia.location) |loc| switch (loc) {
            .slot => |s| s,
            .reg => null,
        } else null;
        const sa = slot_or_none orelse {
            try violations.append(allocator, .{ .kind = .store_slot_busy, .a = i, .b = i, .pos = p });
            continue;
        };
        for (intervals, 0..) |*ib, j| {
            if (j == i) continue;
            if (ib.class != ia.class) continue;
            const sb = switch (ib.location orelse continue) {
                .slot => |s| s,
                .reg => continue,
            };
            if (sb != sa) continue;
            if (!rangeMeetsInterval(p, ia.start(), ib)) continue;
            try violations.append(allocator, .{ .kind = .store_slot_busy, .a = i, .b = j, .pos = p });
        }
    }

    return violations.toOwnedSlice(allocator);
}

// ===========================================================================
// In-module tests. These read functions this module keeps private, which the
// tests in `wimmer_test.zig` cannot reach. The `vulcan-target` module test in
// build.zig runs them.
// ===========================================================================

// The rule the whole RELOAD-AT-USE split rests on: a fixed call-clobber interval takes a register
// away from a value interval ONLY where that value interval covers BOTH the clobber position `c`
// and `c + 1`. A value that is dead the instant the call is over therefore keeps its register
// through the call. The call reads the register as an argument, then writes it, and nothing later
// wants the old contents.
//
// `spillCurrent` builds exactly such a value. It cuts the spilled interval down to `[u, u + 1)`,
// one position wide, where `u` is the position of the call. The head is legal in a CALLER-SAVED
// register only because of the rule above. If the rule became "covers `c`", that head would
// conflict with every caller-saved register, the split would have nowhere to put the use, and the
// allocator would refuse the function again. This test goes red on such a change. A comment cannot,
// because a comment survives the change it describes.
test "fixedClobberConflict: a one-position interval at a call keeps its register" {
    const c: u32 = 7;
    var no_uses = [_]UsePos{};

    // The call clobber: one fixed interval per clobbered register, live over the call row alone.
    var clobber_ranges = [_]Range{.{ .from = c, .to = c + 1 }};
    const clobber: Interval = .{
        .value = null,
        .class = 0,
        .fixed_reg = 0,
        .ranges = &clobber_ranges,
        .uses = &no_uses,
    };

    // THE LOAD-BEARING CASE. The reload-at-use head is live for the call row and nothing more, so
    // the clobber does not conflict with it and every caller-saved register stays open to it.
    var head_ranges = [_]Range{.{ .from = c, .to = c + 1 }};
    const head: Interval = .{
        .value = @fromBackingInt(@intCast(0)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &head_ranges,
        .uses = &no_uses,
    };
    try std.testing.expectEqual(@as(?u32, null), fixedClobberConflict(&head, &clobber));

    // A value that is an argument AND is read after the call covers both rows, so it conflicts. This
    // is the case the head was split OUT of, and it must keep conflicting.
    var across_ranges = [_]Range{.{ .from = c, .to = c + 2 }};
    const across: Interval = .{
        .value = @fromBackingInt(@intCast(1)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &across_ranges,
        .uses = &no_uses,
    };
    try std.testing.expectEqual(@as(?u32, c), fixedClobberConflict(&across, &clobber));

    // A value the call DEFINES starts after the clobber row, so it covers `c + 1` but not `c`.
    var tail_ranges = [_]Range{.{ .from = c + 1, .to = c + 3 }};
    const tail: Interval = .{
        .value = @fromBackingInt(@intCast(2)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &tail_ranges,
        .uses = &no_uses,
    };
    try std.testing.expectEqual(@as(?u32, null), fixedClobberConflict(&tail, &clobber));

    // A value that dies AT the call covers `c` but not `c + 1`, which is the same shape as the head
    // with a longer lead-in. It keeps its register too.
    var dying_ranges = [_]Range{.{ .from = c - 2, .to = c + 1 }};
    const dying: Interval = .{
        .value = @fromBackingInt(@intCast(3)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &dying_ranges,
        .uses = &no_uses,
    };
    try std.testing.expectEqual(@as(?u32, null), fixedClobberConflict(&dying, &clobber));

    // A value with a HOLE over the call row covers neither row, so it is free of the clobber even
    // though it is live on both sides of it.
    var holed_ranges = [_]Range{ .{ .from = c - 2, .to = c }, .{ .from = c + 1, .to = c + 3 } };
    const holed: Interval = .{
        .value = @fromBackingInt(@intCast(4)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &holed_ranges,
        .uses = &no_uses,
    };
    try std.testing.expectEqual(@as(?u32, null), fixedClobberConflict(&holed, &clobber));
}

// The slot rule the RELOAD-AT-USE split adds: an interval with `store_at` holds its slot FROM that
// position, in front of its own first range. `nextIntersection` reads ranges alone, so it answers
// "no overlap" for a foreign value that dies exactly where the early store lands. Spill-slot
// coalescing would then put both values on one slot and the store would destroy the foreign one.
// The wrong answer is a number in generated machine code, on a path only the coalescer takes.
//
// This test drives `slotIntervalsInterfere` AND `slotGroupsInterfere`, its caller, so it goes red
// both when the prefix test leaves the helpers and when the call site goes back to
// `nextIntersection`. Nothing else here observes this rule: the repo's other tests build no
// interval with `store_at` that shares a class with a foreign spilled value.
test "slotIntervalsInterfere: an early store holds the slot in front of the interval" {
    const p: u32 = 7;
    var no_uses = [_]UsePos{};

    // `rest`, the spilled remainder of a reload-at-use split. Its value reaches slot 0 at `p`, one
    // position before its own first range, because the instruction at `p` destroys the register the
    // head reads there.
    var rest_ranges = [_]Range{.{ .from = p + 1, .to = p + 6 }};
    var rest: Interval = .{
        .value = @fromBackingInt(@intCast(0)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &rest_ranges,
        .uses = &no_uses,
        .location = .{ .slot = 0 },
        .store_at = p,
    };

    // THE LOAD-BEARING CASE. A foreign value that dies AT `p`: its range ends at `p + 1`, so it is
    // still live where the early store writes. The two range sets never meet.
    var dies_ranges = [_]Range{.{ .from = p - 3, .to = p + 1 }};
    var dies: Interval = .{
        .value = @fromBackingInt(@intCast(1)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &dies_ranges,
        .uses = &no_uses,
        .location = .{ .slot = 1 },
    };
    try std.testing.expectEqual(@as(?u32, null), rest.nextIntersection(&dies));
    try std.testing.expect(slotIntervalsInterfere(&rest, &dies));
    // The answer must not depend on which side asks.
    try std.testing.expect(slotIntervalsInterfere(&dies, &rest));

    // A foreign value that dies one position earlier, ending AT `p`. Ranges are half-open, so it is
    // dead by the time the store runs and the slot is free for it. This pins the convention the two
    // helpers share: a range `[x, p)` does not meet the prefix `[p, start())`.
    var earlier_ranges = [_]Range{.{ .from = p - 3, .to = p }};
    var earlier: Interval = .{
        .value = @fromBackingInt(@intCast(2)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &earlier_ranges,
        .uses = &no_uses,
        .location = .{ .slot = 1 },
    };
    try std.testing.expect(!slotIntervalsInterfere(&rest, &earlier));
    try std.testing.expect(!slotIntervalsInterfere(&earlier, &rest));

    // A SECOND early store, whose own prefix runs over `rest`. Neither range set meets the other and
    // neither prefix meets the other's prefix, so only the prefix-against-ranges test finds this
    // pair. A reload-at-use split whose remainder starts after a hole makes exactly this shape.
    var late_ranges = [_]Range{.{ .from = p + 6, .to = p + 8 }};
    var late: Interval = .{
        .value = @fromBackingInt(@intCast(3)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &late_ranges,
        .uses = &no_uses,
        .location = .{ .slot = 1 },
        .store_at = p + 1,
    };
    try std.testing.expectEqual(@as(?u32, null), rest.nextIntersection(&late));
    try std.testing.expect(slotIntervalsInterfere(&rest, &late));
    try std.testing.expect(slotIntervalsInterfere(&late, &rest));

    // A foreign value that ends before the store and starts after it would need both. This one ends
    // at `p` and carries an early store of its own that is earlier still, so it stays clear of
    // `rest` on every test.
    var clear_ranges = [_]Range{.{ .from = p - 4, .to = p }};
    var clear: Interval = .{
        .value = @fromBackingInt(@intCast(4)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &clear_ranges,
        .uses = &no_uses,
        .location = .{ .slot = 1 },
        .store_at = p - 5,
    };
    try std.testing.expect(!slotIntervalsInterfere(&rest, &clear));
    try std.testing.expect(!slotIntervalsInterfere(&clear, &rest));

    // THE CALLER. `slotGroupsInterfere` is what `coalesceSpillSlots` asks before it unions two
    // slots. Each interval is its own group here, so the group answer is the pair answer. A call
    // site back on `nextIntersection` would union slot 0 with slot 1 and let the early store destroy
    // `dies`.
    const busy = [_]*Interval{ &rest, &dies };
    var parent = [_]u32{ 0, 1 };
    const class_off = [_]u32{0};
    try std.testing.expect(slotGroupsInterfere(&busy, &parent, &class_off, 0, 0, 1));
    // A pair that really is clear of each other still answers false, so the guard does not simply
    // refuse every union.
    const free = [_]*Interval{ &rest, &earlier };
    try std.testing.expect(!slotGroupsInterfere(&free, &parent, &class_off, 0, 0, 1));
}

/// Whether `sv` is an input the instruction defining `dst` may write over.
fn isDestructiveOperand(dst: *const Interval, sv: Value) bool {
    return dst.destructive_src == sv or dst.destructive_alt == sv;
}

test "a copy or destructive result never takes the register of a piece its value outlives" {
    var no_uses = [_]UsePos{};
    // The source's piece ends where the result is defined, at position 9.
    var src_ranges = [_]Range{.{ .from = 0, .to = 10 }};
    var src: Interval = .{
        .value = @fromBackingInt(@intCast(1)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &src_ranges,
        .uses = &no_uses,
    };
    var dst_ranges = [_]Range{.{ .from = 9, .to = 20 }};
    const dst: Interval = .{
        .value = @fromBackingInt(@intCast(2)),
        .class = 0,
        .fixed_reg = null,
        .ranges = &dst_ranges,
        .uses = &no_uses,
        .copy_src = @fromBackingInt(@intCast(1)),
        .destructive_src = @fromBackingInt(@intCast(1)),
    };
    try std.testing.expect(copyDiesAt(&dst, &src));
    try std.testing.expect(destructiveSourceDiesAt(&dst, &src));

    // A split cut the source short: the value lives on in a later piece, which a store at the
    // split reads from this register. The result must not overwrite it.
    src.has_tail = true;
    try std.testing.expect(!copyDiesAt(&dst, &src));
    try std.testing.expect(!destructiveSourceDiesAt(&dst, &src));
}
