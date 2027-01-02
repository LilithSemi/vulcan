//! NVIDIA SASS instruction selection. This module lowers a Vulcan IR function to
//! a compute kernel or a graphics shader.
//!
//! Kernels are leaf functions. The isel inlines calls before it runs, so there
//! is no call stack. A pointer takes an even-aligned register pair, and a boolean takes a
//! predicate register (P0 to P5, where P6 holds the 64-bit-add carry). A COMPUTE kernel
//! allocates through the SHARED Wimmer-Franz allocator in `wimmer.zig`, the same one the four
//! CPU backends use, which coalesces a block parameter onto the register of the argument that
//! feeds it. A graphics shader allocates through it too, and may split a value across registers
//! or, when `Options.spill_to_local` is set, spill it to local memory. See `assignLocsWimmer`. Kernel
//! ABI: parameters arrive in constant bank 0 at the caller's `Abi.param_base`,
//! and `vulcan-gpu` places them. A kernel that
//! returns a value reads a 64-bit output pointer first (its `ret` stores the
//! result there). A void compute kernel has no output pointer. Each parameter
//! then loads in order: the tagged invocation ID comes from the hardware thread
//! ID (S2R), a pointer loads as a 64-bit pair from the constant bank, and a
//! scalar loads as one value. Memory load and store use LDG and STG through a
//! 64-bit pointer pair. Pointer arithmetic uses a 64-bit IADD3 carry chain: the
//! low add carries out, and the high `.X` add carries in. Control flow uses BRA
//! with block-parameter edge moves. schedule.zig then assigns write barriers to
//! the variable-latency ops (LDG, S2R) and adds waits before their consumers.
//!
//! Validation checks the structure of the emitted instruction stream. Live
//! execution happens later, in prism's compute dispatch. Unsupported IR (calls,
//! aggregates, integer divide) makes this module return `error.Unsupported`.

const std = @import("std");
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const opt = @import("vulcan-opt");
const encode = @import("encode.zig");
const schedule = @import("schedule.zig");
const wimmer = @import("../wimmer.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Terminator = ir.function.Terminator;
const Inst = encode.Inst;

pub const Error = std.mem.Allocator.Error || gpu.abi.Error || error{Unsupported};

/// The default NVIDIA parameter ABI. `param_base` 0x160 is the CUDA driver convention, where a
/// driver-owned block sits in front of the kernel parameters. A runtime that binds its own
/// parameter buffer as the base of constant bank 0 passes 0 instead, which is what the
/// hardware-verified sm_120 dispatch in nvidia.zig does. Both values are correct for their own
/// binding convention, so the caller chooses.
pub const nvidia_abi: gpu.Abi = .{
    .param_base = 0x160,
    .pointer_bytes = 8,
    .param_align = 4,
    .max_shared_bytes = 48 * 1024,
    // The hardware holds a thread index and a workgroup index per AXIS, in SR_TID_X/Y/Z and
    // SR_CTAID_X/Y/Z, so this backend never splits a linear identifier. Only the grid size
    // comes out of the parameter block.
    .linear_thread_id = false,
};
const bank0: u5 = 0;

/// Graphics prologue padding. These are throwaway instructions emitted before
/// the first attribute fetch or color write. They wait out the asynchronous
/// hardware delivery of sysvals and barycentrics into the low registers (a
/// clean threshold of 4, with 6 used for margin). Each pad instruction writes
/// to a dedicated high scratch register, not RZ, because a write to RZ can
/// retire instantly and skip the cycles the delivery window needs. The register
/// allocator excludes this register from its pool (see assignLocsWimmer).
const graphics_prologue_pad: u32 = 6;
const graphics_pad_reg: u8 = 40;
const graphics_memory_scratch_reg: u8 = 41;

/// Compute reserves R0:R1 as scratch and R2:R3 as the 64-bit output pointer. Graphics
/// reserves R40:R41 for scratch because its architectural outputs occupy low registers.
/// Values get GPRs starting at R4.
const r_scratch: u8 = 0;
const r_scratch2: u8 = 1; // second prologue scratch register, for invocation-ID computation
const r_outptr: u8 = 2; // pair R2:R3
const value_reg_base: u8 = 4;

/// The GPR the ROP reads gl_FragDepth from at EXIT. NAK lays out fragment
/// outputs as a fixed contiguous block: [RT0 c0..c3, ..., RT(N-1) c0..c3,
/// sample-mask, depth], pinned to R0, R1, and so on (OpRegOut src[i] maps to
/// R[i]). N color targets occupy R0..R[4N-1], the always-reserved sample-mask
/// slot is R[4N], and the depth value lands at R[4N+1]. A fragment shader that
/// writes depth reserves that register, excluding it from the allocator pool,
/// and moves the depth value into it. The SPH's OMAP_DEPTH flag tells the ROP
/// to read the fragment depth from there. The ROP derives the same register
/// from omap_targets, so MRT and gl_FragDepth work together correctly.
fn fragDepthReg(func: *const Function) u8 {
    return 4 * colorTargetCount(func) + 1;
}

/// Whether the fragment shader stores gl_FragDepth (a store the frontend tagged
/// `frag_depth`). Such a shader routes the depth into `frag_depth_out_reg` and
/// sets SPH OMAP_DEPTH, so the ROP reads the depth from the shader instead of
/// the interpolated z value.
fn writesFragDepth(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (func.opcode(inst) == .store and attrTag(func, func.opcode(inst).store.ptr, "frag_depth") != null) return true;
        }
    }
    return false;
}

/// The number of render targets a fragment shader writes (MRT). The frontend
/// tags each color store `color_out` = target*4 + component, so the highest
/// such tag gives the target count. The ROP reads target T's RGBA from
/// R[T*4 .. T*4+3] (the fixed fragment-shader-output register block), so N
/// targets occupy R0..R[4N-1]. assignLocsWimmer reserves those registers when N > 1.
/// When N == 1, the existing R0..R3 color path stays unchanged. Returns 1 for a
/// single-RT or non-fragment shader (the default), up to 8.
fn colorTargetCount(func: *const Function) u8 {
    var max_comp: i32 = -1;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (func.opcode(inst) != .store) continue;
            if (attrTag(func, func.opcode(inst).store.ptr, "color_out")) |comp| {
                if (@as(i32, comp) > max_comp) max_comp = comp;
            }
        }
    }
    if (max_comp < 0) return 1;
    return @intCast(@min(8, @as(u32, @intCast(max_comp)) / 4 + 1));
}

/// A compiled kernel: the SASS instruction stream and the register count the
/// launch descriptor needs.
pub const Kernel = struct {
    code: []u32,
    reg_count: u32,
    /// Whether a fragment shader writes gl_FragDepth (this routes it to
    /// frag_depth_out_reg). When true, the nvidia pipeline sets the SPH
    /// OMAP_DEPTH bit, so the ROP reads the fragment depth from the shader.
    /// False for vertex shaders and fragment shaders that do not write depth.
    writes_depth: bool = false,
    /// The number of render targets a fragment shader writes (MRT). 1 for a
    /// single-RT shader or a vertex shader. The nvidia pipeline declares this
    /// many color targets in the SPH omap and binds that many color surfaces
    /// to the ROP.
    color_targets: u8 = 1,
    /// What a runtime needs to launch this kernel. `params` is owned by this Kernel.
    launch: gpu.LaunchInfo,

    pub fn deinit(self: *Kernel, allocator: std.mem.Allocator) void {
        allocator.free(self.code);
        allocator.free(self.launch.params);
    }
};

/// Where each IR value lives: a general register, or a predicate register (for
/// booleans produced by a compare).
const Loc = union(enum) { gpr: u8, pred: u8 };

/// A texture-sample result block. The SPIR-V image-sample lowering uses an
/// alloca as the host-sampler out-pointer. This gives that alloca a block of 4
/// consecutive registers (RGBA). The NVIDIA TEX instruction writes its result
/// there. The lowering's 4 reload `load`s resolve to those registers. Keyed by
/// the alloca Value, mapped to its base register.
const TexResult = struct { base: u8 };

// A BRA to patch. `at` is the branch instruction's index. The destination is
// either a block (`target`, resolved through block_start) or a direct
// instruction index (`target_inst`, a local label inside emitIf). Exactly one
// of the two is set. `is_bssy` marks a BSSY convergence-barrier setup: a
// forward branch to the reconvergence block, with the barrier register kept
// from the original encoding.
const Fixup = struct { at: usize, target: u32 = 0, target_inst: ?usize = null, is_bssy: bool = false };

/// Emit Volta-and-later convergence barriers (BSSY/BSYNC) around divergent
/// `if` regions. This lets a quad-dependent op (TEX or a derivative SHFL)
/// after the merge run with the warp reconverged. See computeConvergence and
/// encode.{bclear,bssy,bsync}.
const emit_convergence_barriers = true;

/// Convergence-barrier plan. For each block that ends in a divergent `if`,
/// this records the reconvergence (post-dominator) block where the warp must
/// meet, and which hardware barrier register (B0..B15) to use. On Volta and
/// later, a divergent branch splits the warp. A quad-dependent op (TEX or a
/// derivative SHFL) executed afterward, without reconverging, reads garbage
/// from the lanes that took the other path. NAK wraps every divergent region
/// in BSSY (set a reconvergence point before the branch) and BSYNC (meet at
/// the join). This backend does the same: for each `if` block, it finds the
/// immediate post-dominator (the merge block both arms reach), emits
/// BCLEAR and BSSY before the branch, and emits BSYNC at the start of the
/// merge block.
const Convergence = struct {
    // bar_at_if[bi]: the barrier register if block bi ends in a divergent if (else null).
    bar_at_if: []?u4,
    // merge_of_if[bi]: the reconvergence (ipdom) block of block bi's if (else undefined).
    merge_of_if: []Block,
    // syncs_at[bi]: barrier registers whose BSYNC must be emitted at the start of block bi.
    syncs_at: [][]u4,

    fn deinit(self: *Convergence, allocator: std.mem.Allocator) void {
        allocator.free(self.bar_at_if);
        allocator.free(self.merge_of_if);
        for (self.syncs_at) |s| allocator.free(s);
        allocator.free(self.syncs_at);
    }
};

/// Successors of a block: the `if` then/else targets, or the jump target, or none.
fn blockSuccessors(func: *const Function, bi: usize, buf: *[2]usize) []const usize {
    const block: Block = @fromBackingInt(@intCast(bi));
    for (func.blockInsts(block)) |inst| {
        if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            buf[0] = @backingInt(cf.then.target);
            buf[1] = @backingInt(cf.@"else".target);
            return buf[0..2];
        }
    }
    switch (func.terminator(block) orelse Terminator{ .ret = ir.function.Ret.none() }) {
        .ret => return buf[0..0],
        .jump => |j| {
            buf[0] = @backingInt(j.target);
            return buf[0..1];
        },
    }
}

/// Whether block bi ends in a divergent `if` (a conditional branch whose two
/// arms reach different blocks). A degenerate `if` whose then and else target
/// the same block is not divergent and needs no barrier.
fn divergentIf(func: *const Function, uni: *const opt.uniform.Uniformity, bi: usize) ?ir.function.If {
    const block: Block = @fromBackingInt(@intCast(bi));
    for (func.blockInsts(block)) |inst| {
        if (func.opcode(inst) == .@"if") {
            const cf = func.opcode(inst).@"if";
            if (cf.then.target == cf.@"else".target) return null;
            // A UNIFORM condition never splits the warp, so its branch needs no
            // convergence barrier: every thread of the workgroup takes the same side,
            // so nothing reconverges and no quad uniformity is lost. ptxas emits no
            // BSSY for such a loop either: its counted loops are one compare, one
            // branch and the body. The uniformity analysis is the one
            // `checkBarrierConvergence` already trusts for the same question, with
            // the same conservative seeds: a load is always divergent, and so is any
            // value defined under a branch this one could be. `blockIsSplit` keeps a
            // uniform if nested inside a genuinely divergent region on the safe side.
            if (!uni.blockIsSplit(bi) and uni.isUniform(cf.cond)) return null;
            return cf;
        }
    }
    return null;
}

/// Compute the convergence-barrier plan. This builds the block CFG, computes
/// post-dominators with the standard iterative dataflow (the reverse of the
/// dominator algorithm), and finds each divergent `if`'s immediate
/// post-dominator, which is its reconvergence block. Barrier registers are
/// assigned by region nesting depth, so nested divergent regions use distinct
/// barriers. This matches how NAK's allocator keeps overlapping convergence
/// barriers in distinct Bar registers. Returns a plan with no barriers (all
/// null) when there are no divergent ifs.
fn computeConvergence(allocator: std.mem.Allocator, func: *const Function, uni: *const opt.uniform.Uniformity) Error!Convergence {
    const n = func.blockCount();
    const bar_at_if = try allocator.alloc(?u4, n);
    @memset(bar_at_if, null);
    errdefer allocator.free(bar_at_if);
    const merge_of_if = try allocator.alloc(Block, n);
    @memset(merge_of_if, @fromBackingInt(@intCast(0)));
    errdefer allocator.free(merge_of_if);
    const syncs_at = try allocator.alloc([]u4, n);
    @memset(syncs_at, &.{});
    errdefer allocator.free(syncs_at);

    // Any divergent ifs at all?
    var any = false;
    for (0..n) |bi| {
        if (divergentIf(func, uni, bi) != null) {
            any = true;
            break;
        }
    }
    if (!any or !emit_convergence_barriers) return .{ .bar_at_if = bar_at_if, .merge_of_if = merge_of_if, .syncs_at = syncs_at };

    // Post-dominators: pdom[b] is the set of blocks that post-dominate b. Exit
    // blocks (no successors) post-dominate only themselves. Every other
    // block's pdom set is {b} union the intersection, over successors s, of
    // pdom[s]. Iterate to a fixpoint. The block order from the frontend is
    // close to a topological order, so iterating in reverse converges quickly
    // for these small shaders (under about 30 blocks).
    const word_count = (n + 63) / 64;
    const pdom = try allocator.alloc(u64, n * word_count);
    defer allocator.free(pdom);
    const tmp = try allocator.alloc(u64, word_count);
    defer allocator.free(tmp);

    // init: exit blocks -> {self}. Others -> universe (all bits set).
    for (0..n) |b| {
        const row = pdom[b * word_count ..][0..word_count];
        var succ_buf: [2]usize = undefined;
        const succs = blockSuccessors(func, b, &succ_buf);
        if (succs.len == 0) {
            @memset(row, 0);
            row[b / 64] |= @as(u64, 1) << @intCast(b % 64);
        } else {
            @memset(row, ~@as(u64, 0));
        }
    }

    var changed = true;
    var guard: usize = 0;
    while (changed and guard < n + 4) : (guard += 1) {
        changed = false;
        var bi: usize = n;
        while (bi > 0) {
            bi -= 1;
            var succ_buf: [2]usize = undefined;
            const succs = blockSuccessors(func, bi, &succ_buf);
            if (succs.len == 0) continue; // exit block fixed at {self}
            // tmp = intersection of pdom[s] over successors.
            @memset(tmp, ~@as(u64, 0));
            for (succs) |s| {
                const srow = pdom[s * word_count ..][0..word_count];
                for (tmp, srow) |*t, sv| t.* &= sv;
            }
            // add self.
            tmp[bi / 64] |= @as(u64, 1) << @intCast(bi % 64);
            const row = pdom[bi * word_count ..][0..word_count];
            if (!std.mem.eql(u64, row, tmp)) {
                @memcpy(row, tmp);
                changed = true;
            }
        }
    }

    // The immediate post-dominator of an if block is the closest strict
    // post-dominator, the merge block right after the if. Among the strict
    // post-dominators of `bi` (its pdom set minus itself), the ipdom is the one
    // that every other strict pdom also post-dominates. In other words, it is
    // the one nearest to `bi`. The closer a strict pdom `p` is to `bi`, the more
    // blocks post-dominate-chain through it, so its own pdom set is the
    // largest: it includes itself plus every farther merge or exit block it
    // leads toward. So this code picks the strict pdom with the largest
    // pdom-set size. For the diamond `if a else b -> merge -> ...`, the
    // merge's pdom set is {merge} union all later blocks, which is the
    // largest. The final exit's pdom set is {exit}, the smallest. An earlier
    // version picked the smallest set and wrongly chose the function exit.
    // That over-extended every region to the final block and nested EXIT
    // instructions inside live barriers, causing an illegal-instruction-
    // encoding warp fault. Ties cannot occur in a reducible CFG's
    // post-dominator tree.
    var count: usize = 0;
    for (0..n) |bi| {
        if (divergentIf(func, uni, bi) == null) continue;
        const row = pdom[bi * word_count ..][0..word_count];
        var best: ?usize = null;
        var best_size: usize = 0;
        for (0..n) |p| {
            if (p == bi) continue;
            if ((row[p / 64] >> @intCast(p % 64)) & 1 == 0) continue; // p not a pdom of bi
            // size of pdom[p].
            const prow = pdom[p * word_count ..][0..word_count];
            var sz: usize = 0;
            for (prow) |w| sz += @popCount(w);
            if (sz > best_size) {
                best_size = sz;
                best = p;
            }
        }
        if (best) |m| {
            // Cycle through B0..B15. After 16 ifs, do not take a barrier that a region
            // around or inside this one holds.
            var bar: u4 = @truncate(count);
            if (count >= 16) {
                var held: u16 = 0;
                for (0..bi) |j| {
                    const other = bar_at_if[j] orelse continue;
                    const join = @backingInt(merge_of_if[j]);
                    const inside = bi != join and try reachesFromSuccessors(allocator, func, j, bi, join, null);
                    const around = j != m and try reachesFromSuccessors(allocator, func, bi, j, m, null);
                    if (inside or around) held |= @as(u16, 1) << other;
                }
                if (held == std.math.maxInt(u16)) return error.Unsupported;
                if (held >> bar & 1 != 0) bar = @intCast(@ctz(~held));
            }
            count += 1;
            bar_at_if[bi] = bar;
            merge_of_if[bi] = @fromBackingInt(@intCast(m));
        }
    }

    // Collect, per merge block, the barrier registers whose BSYNC fires there.
    for (0..n) |bi| {
        if (bar_at_if[bi]) |bar| {
            const m = @backingInt(merge_of_if[bi]);
            const old = syncs_at[m];
            const grown = try allocator.alloc(u4, old.len + 1);
            @memcpy(grown[0..old.len], old);
            grown[old.len] = bar;
            if (old.len != 0) allocator.free(old);
            syncs_at[m] = grown;
        }
    }

    return .{ .bar_at_if = bar_at_if, .merge_of_if = merge_of_if, .syncs_at = syncs_at };
}

/// Whether `block` holds a `barrier` instruction.
fn blockHasCollective(func: *const Function, bi: usize) bool {
    if (blockHasBarrier(func, bi)) return true;
    for (func.blockInsts(@as(Block, @fromBackingInt(@intCast(bi))))) |inst| {
        const op = func.opcode(inst);
        if (op == .call and (gpu.warp.parse(func.symbolName(op.call.symbol)) != null or gpu.warp.parseTile(func.symbolName(op.call.symbol)) != null)) return true;
    }
    return false;
}

fn blockHasBarrier(func: *const Function, bi: usize) bool {
    for (func.blockInsts(@as(Block, @fromBackingInt(@intCast(bi))))) |inst| {
        if (func.opcode(inst) == .barrier) return true;
    }
    return false;
}

/// Whether `target` is reachable from a SUCCESSOR of block `from`, never entering `avoid` and
/// never leaving `stop`. A path that arrives at `stop` ends there, because `stop` is a region
/// join and everything past it is outside the region. `avoid` and `stop` are optional.
fn reachesFromSuccessors(
    allocator: std.mem.Allocator,
    func: *const Function,
    from: usize,
    target: usize,
    stop: ?usize,
    avoid: ?usize,
) Error!bool {
    const n = func.blockCount();
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);

    var stack: std.ArrayList(usize) = .empty;
    defer stack.deinit(allocator);

    var buf: [2]usize = undefined;
    for (blockSuccessors(func, from, &buf)) |s| {
        if (avoid != null and s == avoid.?) continue;
        if (seen[s]) continue;
        seen[s] = true;
        try stack.append(allocator, s);
    }
    while (stack.pop()) |b| {
        if (b == target) return true;
        if (stop != null and b == stop.?) continue;
        var sbuf: [2]usize = undefined;
        for (blockSuccessors(func, b, &sbuf)) |s| {
            if (avoid != null and s == avoid.?) continue;
            if (seen[s]) continue;
            seen[s] = true;
            try stack.append(allocator, s);
        }
    }
    return false;
}

/// Whether the branch at block `ai` leaves a loop that holds block `b`, and leaves it on a
/// UNIFORM condition. Such a branch never splits the workgroup, so a barrier in `b` runs the
/// same number of times in every thread.
///
/// Four things must all hold, and each one closes a way to be wrong:
///   - `ai` and `b` belong to the same natural loop. An irreducible loop is not a natural loop,
///     so it finds none here and keeps the refusal.
///   - The branch is an EXIT of that loop: one edge stays inside, the other leaves. A branch
///     with both edges inside is an ordinary `if` in the body, and the region check owns it.
///   - The exit condition is uniform.
///   - Neither block runs under a divergent branch itself. A uniform condition proves the
///     threads agree at each visit of `ai`, not that every thread visits it.
///
/// The fourth condition is DEFENSE IN DEPTH, not the load-bearing guard. An outer divergent
/// branch that can reach the barrier already fails the region check on its own pass, because a
/// block strictly inside a region that the join cannot be reached around WOULD BE the join.
/// Removing this line therefore breaks no test today. It stays because it makes the exemption
/// stop where its own reasoning stops, instead of resting on another check to catch it.
fn isUniformLoopExit(
    func: *const Function,
    uni: *const opt.uniform.Uniformity,
    info: *const opt.loops.LoopInfo,
    ai: usize,
    b: usize,
) bool {
    if (uni.blockIsSplit(ai) or uni.blockIsSplit(b)) return false;
    const cf = opt.uniform.twoWayIf(func, ai) orelse return false;
    if (uni.isDivergent(cf.cond)) return false;
    const then_i: usize = @backingInt(cf.then.target);
    const else_i: usize = @backingInt(cf.@"else".target);
    for (info.loops) |*l| {
        if (!l.contains(ai) or !l.contains(b)) continue;
        if (l.contains(then_i) == l.contains(else_i)) continue; // not an exit branch
        return true;
    }
    return false;
}

/// Refuse a `barrier` the warp can split around. Returns `error.Unsupported` for one, and
/// nothing when every barrier in `func` is safely placed.
///
/// The hardware fact, measured on the GB10 (Blackwell): a divergent branch AROUND a BAR.SYNC
/// corrupts a staged shared-memory tile. The BSSY/BSYNC pair this backend emits does NOT save
/// such a barrier. BSYNC sits at the JOIN, which is AFTER the arm's body, so a BAR.SYNC inside
/// an arm still executes with the warp split. A barrier placed AFTER a divergent region is
/// genuinely safe here, and this check accepts that one.
///
/// The rule: for a divergent `if` at block A whose join is M, a barrier in a block B inside that
/// region must lie on EVERY path from A to M. Two shapes fail it:
///   - A barrier in one arm of a diamond. The other arm reaches M without running it.
///   - A barrier in a loop body whose trip count the compiler cannot prove uniform. A thread
///     that leaves such a loop early skips a barrier the other threads still run.
///
/// ONE EXEMPTION, and only one: a loop whose EXIT CONDITION IS UNIFORM. Every thread of the
/// workgroup then makes the same number of trips, so every thread runs the body's barrier the
/// same number of times and none of them is left waiting. `opt.uniform` proves that, and it
/// refuses to prove it wherever it cannot, so an unprovable trip count keeps the refusal. This
/// admits the tiled-matmul shape, which stages a tile into shared memory, waits, computes from
/// it, and waits again, once per tile.
///
/// The exemption is NOT widened to a plain `if` with a uniform condition, although such a branch
/// sends the whole workgroup the same way and is therefore also safe. The loop is the shape with
/// a demonstrated need. Widening the acceptance any further is a separate decision, and every
/// refusal that stands today keeps standing.
///
/// Every remaining refusal is deliberate. The frontend is not trusted to have predicated the
/// guard: a wrong answer that varies with scheduling is much worse than a compile error. A guard
/// around a barrier must be PREDICATED, not branched, and `encode.barSync` takes a full `Control`
/// so a predicated barrier stays expressible once a lowering builds one.
fn checkBarrierConvergence(allocator: std.mem.Allocator, func: *const Function, conv: *const Convergence, uni: *const opt.uniform.Uniformity) Error!void {
    const n = func.blockCount();

    var any = false;
    for (0..n) |bi| {
        if (blockHasCollective(func, bi)) {
            any = true;
            break;
        }
    }
    if (!any) return;

    // Only a function that holds a barrier pays for the loop analysis. The uniformity
    // analysis the caller already ran, for `divergentIf`, is the same one.
    var loop_info = try opt.loops.analyze(allocator, func);
    defer loop_info.deinit(allocator);

    for (0..n) |ai| {
        if (divergentIf(func, uni, ai) == null) continue;
        // `computeConvergence` records a join only where it found an immediate post-dominator.
        // Without one the two arms never meet again (each one exits), so nothing reconverges
        // the warp and every barrier the branch can reach runs split.
        const merge: ?usize = if (conv.bar_at_if[ai] != null) @backingInt(conv.merge_of_if[ai]) else null;

        for (0..n) |b| {
            if (!blockHasCollective(func, b)) continue;
            // The branch sits at the END of block A, so A's own instructions run with the warp
            // still whole.
            if (b == ai) continue;
            // The one exemption: A is the exit branch of a loop that holds B, and the exit
            // condition is uniform, so the whole workgroup makes the same trips.
            if (isUniformLoopExit(func, uni, &loop_info, ai, b)) continue;

            const m = merge orelse {
                if (try reachesFromSuccessors(allocator, func, ai, b, null, null)) return error.Unsupported;
                continue;
            };
            // The join is where the BSYNC reconverges the warp, so a barrier there is safe.
            if (b == m) continue;
            // Outside this region: some other region, or after it. Not this check's business.
            if (!try reachesFromSuccessors(allocator, func, ai, b, m, null)) continue;
            // Inside. If the join is still reachable with B cut out, some thread reaches the
            // join without running the barrier.
            if (try reachesFromSuccessors(allocator, func, ai, m, m, b)) return error.Unsupported;
        }
    }
}

/// How many hardware control barriers `func` needs in its launch descriptor. The NVIDIA QMD has
/// a BARRIER_COUNT field, and a dispatch that leaves it at 0 while the kernel runs a BAR.SYNC is
/// UNDEFINED. NAK sets `info.num_control_barriers = 1` beside its `OpBar`, and this matches: one
/// barrier register serves every BAR.SYNC in the kernel, so the count is 1 or 0.
fn barrierCount(func: *const Function) u32 {
    for (0..func.blockCount()) |bi| {
        if (blockHasBarrier(func, bi)) return 1;
    }
    return 0;
}

/// The shader stage being compiled. Compute kernels source parameters from the
/// constant bank and store via STG. Graphics shaders use the attribute interface
/// (vertex inputs via ALD, fragment inputs via IPA, outputs via AST).
pub const Stage = enum { compute, vertex, fragment };

/// Code-generation choices this backend leaves to the caller. Every field has the default
/// this target ships with, so `.{}` is the shipped compiler.
pub const Options = struct {
    /// Contract `a * b + c` into ONE instruction: FFMA for floats, IMAD for 32-bit
    /// integers. See `FmaFold` for the conditions.
    ///
    /// THIS CHANGES FLOAT RESULTS. `a * b + c` as one FFMA rounds once, and as an FMUL
    /// followed by an FADD it rounds twice. The fused answer is the more accurate of the
    /// two, but it is a DIFFERENT answer, so a program that depends on the rounded
    /// intermediate changes behaviour.
    ///
    /// IT IS ON BY DEFAULT because that is what the platform does. nvcc contracts unless
    /// it is told `-fmad=false`, so a kernel built here matches what the same source
    /// gives under NVIDIA's own compiler. A caller that needs the two-rounding answer,
    /// such as a differential test against a scalar CPU oracle that does not fuse, sets
    /// this to false.
    ///
    /// Integer contraction is exact either way: `a * b + c` in 32-bit wrapping
    /// arithmetic gives the same bits fused or not. The flag still covers it, so that one
    /// switch turns off the whole transform when a codegen question is being isolated.
    contract_fma: bool = true,

    /// Let a graphics shader spill values into per-thread local memory when it needs more
    /// registers than the hardware has. The kernel then reports `LaunchInfo.local_bytes`, and
    /// the runtime must back that much local memory per thread. With this off, a shader that
    /// needs a spill fails with `error.Unsupported`. Splitting a value across two registers
    /// needs no memory and is always allowed on a graphics stage.
    spill_to_local: bool = false,
};

/// Lower `func` to a SASS compute kernel under the parameter ABI `a`. The caller owns the result.
pub fn compileKernel(allocator: std.mem.Allocator, func: *Function, a: gpu.Abi) Error!Kernel {
    return compileShaderOpts(allocator, func, .compute, a, .{});
}

/// `compileKernel` with explicit code-generation options. See `Options`.
pub fn compileKernelOpts(allocator: std.mem.Allocator, func: *Function, a: gpu.Abi, options: Options) Error!Kernel {
    return compileShaderOpts(allocator, func, .compute, a, options);
}

/// Lower `func` to a SASS shader for `stage` under the parameter ABI `a`. The caller owns the result.
pub fn compileShader(allocator: std.mem.Allocator, func: *Function, stage: Stage, a: gpu.Abi) Error!Kernel {
    return compileShaderOpts(allocator, func, stage, a, .{});
}

/// `compileShader` with explicit code-generation options. See `Options`.
pub fn compileShaderOpts(allocator: std.mem.Allocator, func: *Function, stage: Stage, a: gpu.Abi, options: Options) Error!Kernel {
    var work = try func.clone(allocator);
    defer work.deinit();
    if (stage == .compute) {
        _ = try ir.expand.expandNvFp4(allocator, &work);
        _ = try ir.expand.expandF32Div(allocator, &work);
        _ = try ir.expand.expandLowFloat(allocator, &work);
        // A warp lane is already the vector lane on an SM (see vectorize.zig/loopvec.zig),
        // so this backend has no native `reduce`/`splat` lowering; run the shared expansion
        // before isel, the same as every backend but aarch64.
        _ = try ir.expand.expandVectorLanes(allocator, &work);
    }
    return compileShaderOwned(allocator, &work, stage, a, options);
}

fn compileShaderOwned(allocator: std.mem.Allocator, func: *Function, stage: Stage, a: gpu.Abi, options: Options) Error!Kernel {
    // This backend does not lower f16 yet. Reject it cleanly instead of
    // silently treating it as f64. This check covers both this direct entry
    // and compileKernel, which calls this function.
    if (ir.function.functionUsesF16(func)) return error.Unsupported;
    if (ir.function.functionUsesF128(func)) return error.Unsupported;
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
            .decode_low_float, .encode_low_float => return error.Unsupported,
            .dequantize_nvfp4, .quantize_nvfp4 => return error.Unsupported,
            .arith => |arithmetic| if (stage == .compute and arithmetic.op == .div and
                std.meta.activeTag(func.types.type_kind(func.valueType(func.instResult(inst).?))) == .float)
            {
                return error.Unsupported;
            },
            else => {},
        };
    }

    const nblocks = func.blockCount();
    if (nblocks == 0) return error.Unsupported;
    // The compute prologue walks the entry parameters positionally against the placed layout,
    // and `layoutParams` reads the same list to decide whether the launch-shape region is
    // present. `mem2reg` adds and removes block parameters on any block that has a
    // predecessor, so an entry a branch reaches has no stable list for the two to share.
    if (stage == .compute and gpu.abi.entryIsBranchTarget(func)) return error.Unsupported;

    // The workgroup shared frame: one byte offset in the CTA's shared window per shared
    // `alloca`. `gpu.abi.layoutSharedFrame` OWNS the placement and cross-checks it against the
    // kernel's declared `vulcan.gpu.shared_bytes`, so a disagreement is an error here and not a
    // window the runtime sizes wrongly at dispatch. See that function for the rule.
    var shared = try gpu.abi.layoutSharedFrame(allocator, func, a);
    defer shared.deinit(allocator);
    // A graphics stage has no workgroup, so it has no workgroup shared memory. This mirrors the
    // refusal of a shared POINTER parameter further down.
    if (stage != .compute and shared.slots.len != 0) return error.Unsupported;

    // Fold constant arith operands into immediates before register allocation.
    // This stops each constant from pinning a GPR for its whole live range.
    // Heavy shaders (the noise and terrain shaders) need this to fit the
    // 251-GPR pool instead of exhausting it.
    foldConstantsToImm(func);

    // Move each constant byte displacement into the load or store that reads it, so the
    // access carries the offset in its own field instead of an IADD3 chain and a register.
    // This runs before `assignLocsWimmer`, because it REWRITES each access to name the base
    // pointer and the liveness scan must see that. See `foldAddressDisplacements`.
    var disp = DispFold{};
    defer disp.deinit(allocator);
    try foldAddressDisplacements(allocator, func, &disp);
    try sinkUniformLoads(allocator, func, stage);

    // Decide which `a * b + c` pairs become ONE fused instruction. This runs before
    // `assignLocsWimmer`, because the allocator has to keep the multiply's operands live as far
    // as the add that now reads them. See `FmaFold`.
    var fma = FmaFold{};
    defer fma.deinit(allocator);
    try scanFma(allocator, func, options, &fma);

    var pred_fold = PredicateFold{};
    defer pred_fold.deinit(allocator);
    try scanPredicateAnds(allocator, func, &pred_fold);

    var uniform_params = UniformParams{};
    defer uniform_params.deinit(allocator);
    if (stage == .compute) try scanUniformParams(allocator, func, &uniform_params);

    var loc = std.AutoHashMapUnmanaged(Value, Loc){};
    defer loc.deinit(allocator);
    var max_reg: u8 = r_outptr + 1; // the output pointer pair is always live
    // Both stages allocate through the shared Wimmer-Franz allocator. A graphics stage also
    // gets a route, so a value may split across registers and, when the caller allows it,
    // spill. See `assignLocsWimmer`.
    var route = Route{ .allow_spill = options.spill_to_local };
    defer route.deinit(allocator);
    if (stage == .compute) {
        try assignLocsWimmer(allocator, func, stage, &loc, &max_reg, &fma, null);
    } else {
        route.top = try graphicsTopReg(allocator, func, stage, &fma);
        try assignLocsWimmer(allocator, func, stage, &loc, &max_reg, &fma, &route);
        // Graphics keeps R0..R3 for the ROP and can reserve further low registers for MRT
        // and depth. R40:R41 are outside that architectural output block and outside the
        // allocator pool, so every later graphics reservation starts above both scratches.
        //
        // BOTH ARE ALWAYS DECLARED. The prologue pads with MOVs into R40 on every graphics
        // shader, so that one is always written, and a register the shader writes without
        // declaring is outside what the warp owns. Making this conditional on the bytewise
        // lowering bought nothing anyway: the hardware hands out registers in multiples of
        // eight, so R40 and R41 land in the same granule.
        max_reg = @max(max_reg, graphics_memory_scratch_reg);
    }

    // Give each hoisted constant a register above everything the allocator handed
    // out. The prologue below writes them, once each, before the first block. See
    // `commitHoists`.
    try reserveHoistRegs(func, stage, &fma, &max_reg);

    // Texture-sample lowering. The SPIR-V image-sample op becomes a
    // host-sampler `call_indirect(sampler_fn, {desc, u, v, lod, out_ptr})`
    // that writes an RGBA vec4 into a stack alloca, followed by four reload
    // `load`s of out_ptr+c*4. The GPU has no host stack, so each such alloca
    // instead gets a block of 4 consecutive registers (the TEX result RGBA).
    // The sampler call becomes a TEX into that block, and the reload loads
    // resolve to those registers. This builds the alloca-to-base-register map
    // by allocating one fresh 4-register block, above the watermark, per
    // sampler call. `tex` also records the loads (and the element-pointer
    // arith) that target each tex alloca, so lowerInst maps them to the
    // result registers instead of emitting LDG.
    var tex = TexLowering.init(allocator);
    defer tex.deinit();
    try tex.scan(func, &max_reg, stage);

    // Screen-space-derivative lowering. A varying's dFdx/dFdy was lowered
    // (shared with the software path) to a `grad_buf[index]` load. The GPU has
    // no host gradient buffer. Each such load instead becomes an IPA of the
    // varying, plus a quad SHFL, plus an FSWZADD that differences the quad
    // neighbour (the native 2x2-quad derivative). `deriv` records the
    // grad_buf param (to skip in the prologue), the grad-pointer address
    // arith (a tag carrier), and each grad load's slot, axis, and scratch
    // registers.
    var deriv = DerivLowering.init(allocator);
    defer deriv.deinit();
    try deriv.scan(func, &max_reg);

    // Host-math lowering. A transcendental function (pow, exp, log, sin, or
    // cos) was lowered (shared with the software path) to a
    // `math_fn(op, a, b)` call_indirect through a synthesized function
    // pointer. On the GPU, the special-function unit (MUFU) evaluates these
    // natively. `math` records each call's op code and a scratch register, so
    // lowerInst emits the MUFU sequence and the prologue skips the math_fn
    // param.
    var math = MathLowering.init(allocator);
    defer math.deinit();
    try math.scan(func, &max_reg);
    var mma_base: ?u8 = null;
    var scaled_base: ?u8 = null;
    var gemv_base: ?u8 = null;

    var code: std.ArrayList(Inst) = .empty;
    defer code.deinit(allocator);
    var fixups: std.ArrayList(Fixup) = .empty;
    defer fixups.deinit(allocator);
    var block_start = try allocator.alloc(usize, nblocks);
    defer allocator.free(block_start);

    const eparams = func.blockParams(@fromBackingInt(@intCast(0)));
    // The graphics slice is allocated rather than a `&.{}` literal so `Kernel.deinit` can free
    // it unconditionally, with no special case for a zero-length non-heap slice. A graphics
    // shader sources its inputs from the attribute interface and not from a parameter block,
    // so it never goes through `layoutParams`.
    var layout: gpu.kernel.Layout = if (stage == .compute)
        try gpu.layoutParams(allocator, func, a, returnsValue(func))
    else
        .{ .params = try allocator.alloc(gpu.Param, 0), .bytes = 0, .out_pointer = null, .launch_shape = null };
    errdefer layout.deinit(allocator);

    if (stage == .compute) {
        // A kernel that returns a value reads an output pointer from the front
        // of the constant bank (its `ret` stores the result there). A void
        // compute kernel has no output pointer.
        if (layout.out_pointer) |out| {
            const at: u16 = @intCast(a.param_base + out.offset);
            try emitPointerLdc(allocator, &code, r_outptr, bank0, at);
        }
        var placed: usize = 0;
        for (eparams) |p| {
            if (gpu.attrs.builtinOf(func, p)) |bi| {
                try emitComputeBuiltin(allocator, &code, func, loc, p, bi, a, layout.launch_shape);
                continue;
            }
            const slot = layout.params[placed];
            placed += 1;
            const at: u16 = @intCast(a.param_base + slot.offset);
            const lo = gprOf(loc, p);
            // A 64-bit address occupies a register PAIR, so `emitPointerLdc` fills lo and
            // lo + 1, with one LDC.64 where the offset allows it.
            //
            // A SHARED address does not. It is a 32-bit byte offset into the CTA's
            // shared-memory window, so one 32-bit LDC is the whole load. The parameter
            // block still reserves `pointer_bytes` for it, because `layoutParams` places every
            // pointer at the target's address width, so the runtime writes the offset into the
            // low dword of that slot and leaves the high dword alone.
            switch (slot.kind) {
                .scalar => if (uniform_params.regOf(p)) |ur|
                    try code.append(allocator, encode.ldcu(ur, bank0, at, .{}))
                else
                    try code.append(allocator, encode.ldc(lo, bank0, at, .{})),
                .pointer => |space| switch (space) {
                    .global, .constant, .private => try emitPointerLdc(allocator, &code, lo, bank0, at),
                    .shared => try code.append(allocator, encode.ldc(lo, bank0, at, .{})),
                },
            }
        }
    } else {
        // The SMs deliver the hardware-provided inputs (vertex ID, fragment
        // barycentrics, and sysvals) into the low registers asynchronously, a
        // few instructions into warp execution. An attribute fetch or color
        // write issued before that window closes reads zeros, or gets
        // clobbered by them. To avoid this, pad the prologue with throwaway
        // MOVs to a high scratch register before any ALD or IPA. Testing
        // found a clean threshold of 4. This uses 6 for margin.
        var pad: u32 = 0;
        while (pad < graphics_prologue_pad) : (pad += 1) {
            try code.append(allocator, encode.movImm(graphics_pad_reg, pad, .{}));
        }
        // Each parameter loads by kind, in declaration order:
        //   - A buffer or UBO pointer (a `ptr`, such as a uniform-block base)
        //     loads as a 64-bit address pair from constant bank 0. The
        //     dispatch side binds the bound UBO's GPU virtual address into
        //     CB0 at `graphics_ubo_cb_base` + slot*8, in the same
        //     buffer-declaration order the lowering appended the pointer
        //     params. A following `.load` (LDG) then reads the std-layout
        //     members through that pointer pair, reusing the compute load
        //     path.
        //   - An input attribute scalar: a vertex shader fetches it (ALD), a
        //     fragment shader interpolates it (IPA), at the parameter's
        //     `attr` slot.
        // Pointer and attribute loads are variable-latency. The scoreboard
        // pass adds the consumer waits.
        var ubo_slot: u16 = 0;
        // Map each fragment-input attribute byte-slot to the register the
        // prologue IPA'd it into. The screen-space-derivative lowering reuses
        // these registers, instead of a re-IPA in the body, so the quad SHFL
        // reads a value that has long since landed in every lane. A freshly
        // re-IPA'd value is variable-latency, and a cross-lane SHFL cannot
        // wait on the neighbour lane's scoreboard, so shuffling it would read
        // stale garbage. NAK shuffles the existing, single prologue IPA SSA
        // value for exactly this reason. (This records the base attr slot.
        // Per-component grad slots index from it.)
        // A parameter the allocator keeps only in a slot arrives in the scratch register,
        // and the next parameter reuses that register, so its store goes in between.
        var pending_slot: ?Value = null;
        for (eparams) |p| {
            try storeFirstSlot(allocator, func, &code, &route, pending_slot);
            pending_slot = if (route.first_slot.contains(p)) p else null;
            const rd = gprOf(loc, p);
            // gl_VertexIndex / gl_InstanceIndex: a synthesized i32 builtin
            // param the frontend tagged. On Volta and later, a vertex shader
            // reads it from the attribute interface (ALD
            // a[NAK_ATTR_VERTEX_ID/INSTANCE_ID]), not a special register. The
            // fixed-function Data Assembler writes the per-vertex ID into the
            // attribute RAM. This is what NAK emits for SystemValue VertexId.
            // With SET_VERTEX_ID_BASE = 0 (a non-indexed draw), the delivered
            // value equals Vulkan's gl_VertexIndex. The shader then
            // multiplies it by the array stride, adds it to the UBO base
            // pointer (the dynamic-index OpAccessChain the frontend
            // lowered), and does an LDG load. This pulls its vertices from a
            // UBO array with no vertex buffer. ALD is variable-latency: the
            // scheduler drains it before its use. The pipeline's SPH must
            // also declare the vertex-ID sysval input.
            if (gpu.attrs.builtinOf(func, p)) |bi| {
                switch (bi) {
                    // gl_FragCoord: the window-space fragment
                    // position. Each component is IPA'd (freq Pass) from the
                    // POSITION attribute a[0x70+c*4] (NAK_ATTR_POSITION),
                    // tagged `bicomp` = component. The SPH declares the
                    // position input as SCREEN_LINEAR (readsFragPosition), so
                    // the raster delivers x and y in pixels, z as the
                    // interpolated depth, and w as 1/clip_w.
                    .frag_coord => {
                        const comp: u16 = attrTag(func, p, "bicomp") orelse 0;
                        try code.append(allocator, encode.ipa(rd, encode.ATTR_POSITION + comp * 4, .{}));
                        continue;
                    },
                    // gl_FrontFacing: the raster delivers a flat
                    // per-primitive facing flag at a[0x3fc]
                    // (NAK_ATTR_FRONT_FACE) as an integer mask: all-ones for
                    // a front face, zero for back. The frontend types this as
                    // an f32 param and compares it `!= 0` with a float
                    // set-predicate (FSETP). But the integer all-ones bit
                    // pattern, reinterpreted as f32, is a NaN, and
                    // FSETP.NE(NaN, 0) is false, so a front face would
                    // wrongly read as back. To fix this, convert the
                    // delivered integer to a clean ordered float with I2F
                    // right after the flat IPA: any nonzero mask becomes a
                    // nonzero float (front), and zero stays 0.0 (back), so
                    // the downstream FSETP behaves correctly. The raster
                    // always delivers a[0x3fc], so no extra SPH imap entry is
                    // needed.
                    .front_facing => {
                        try code.append(allocator, encode.ipaConstant(rd, encode.ATTR_FRONT_FACE, .{}));
                        try code.append(allocator, encode.i2f(rd, rd, true, .{}));
                        continue;
                    },
                    // gl_PointCoord: a point sprite's s/t
                    // coordinate, running 0..1 across the sprite quad. Each
                    // component is a normal IPA from the point-sprite
                    // attribute a[0x2e0]+comp*4 (NAK_ATTR_POINT_SPRITE_S/T).
                    // The SPH imap declares these two inputs as
                    // SCREEN_LINEAR (readsPointSprite), so the raster
                    // delivers the perspective-free sprite-local coordinate,
                    // and the draw state enables SET_POINT_SPRITE (done once
                    // at channel init).
                    .point_coord => {
                        const comp: u16 = attrTag(func, p, "bicomp") orelse 0;
                        try code.append(allocator, encode.ipa(rd, encode.ATTR_POINT_SPRITE + comp * 4, .{}));
                        continue;
                    },
                    // gl_VertexIndex / gl_InstanceIndex: a vertex shader reads
                    // them from the DA-delivered attribute interface (ALD),
                    // not IPA.
                    .vertex_index, .instance_index => {
                        const attr: u16 = if (bi == .instance_index) encode.ATTR_INSTANCE_ID else encode.ATTR_VERTEX_ID;
                        try code.append(allocator, encode.ald(rd, attr, 1, .{}));
                        continue;
                    },
                    // A compute builtin has no graphics delivery path. The
                    // hardware gives it to a kernel, not to the attribute
                    // interface, so a graphics shader that asks for one is a
                    // frontend error and not a shape this backend can emit.
                    .thread_id_x,
                    .thread_id_y,
                    .thread_id_z,
                    .block_id_x,
                    .block_id_y,
                    .block_id_z,
                    .block_dim_x,
                    .block_dim_y,
                    .block_dim_z,
                    .grid_dim_x,
                    .grid_dim_y,
                    .grid_dim_z,
                    .global_id_x,
                    .global_id_y,
                    .global_id_z,
                    .local_invocation_index,
                    .lane_id,
                    .warp_id,
                    .subgroup_size,
                    => return error.Unsupported,
                }
            }
            // The host-sampler function pointer the SPIR-V image-sample
            // lowering appends is meaningless on the GPU, since TEX needs no
            // host function. It gets no constant-bank slot, and the sampler
            // `call_indirect` through it lowers to a TEX instead.
            if (isSamplerFn(func, p) or isSamplerVec3Fn(func, p) or isAnyShadowFn(func, p) or isSamplerGatherFn(func, p) or isSamplerFetchFn(func, p) or isSamplerFetch3Fn(func, p)) continue;
            // The synthesized grad_buf pointer (the software path's
            // per-triangle gradient buffer) has no GPU backing. The
            // derivative lowering computes dFdx/dFdy from the live quad
            // through SHFL instead. Source nothing for it: no constant-bank
            // slot, since it is not a bound UBO, and no load.
            if (hasGpuKey(func, p, "grad_buf")) continue;
            // The host-math function pointer the transcendental lowering
            // appends (pow, exp, log, sin, or cos) is meaningless on the
            // GPU. The special-function unit (MUFU) evaluates these
            // natively, so the param gets no constant-bank slot, and the
            // math `call_indirect` through it lowers to MUFU (see the
            // call_indirect arm).
            if (hasGpuKey(func, p, "math_fn")) continue;
            // The discard function pointer (OpKill) is meaningless on the
            // GPU. The discard call lowers to a KIL, so the param gets no
            // constant-bank slot.
            if (hasGpuKey(func, p, "discard_fn")) continue;
            // A combined-image-sampler descriptor param: its constant-bank
            // slot holds the 32-bit bindless texture handle (tic | tsc<<20)
            // the dispatch binds, not a memory address. Load just the low
            // dword (a single LDC) into the value's register. The sampler
            // `call_indirect` feeds it to TEX as the handle. It consumes a
            // UBO or descriptor constant-bank slot in declaration order,
            // exactly like a UBO pointer, so the dispatch writes the handle
            // at the same offset.
            if (isSamplerDesc(func, p)) {
                // Place the descriptor at its Vulkan binding slot, not a
                // per-stage declaration-order slot. The constant bank is
                // shared across the vertex and fragment shaders, and the
                // dispatch side writes each descriptor's handle or address
                // at graphics_ubo_cb_base + binding*8. Using declaration
                // order would collide: for example, a fragment shader
                // sampler at binding 1, whose only-in-stage param is "slot
                // 0", would read the vertex shader UBO's pointer at slot 0.
                // Falls back to ubo_slot when a shader carries no binding
                // decoration, as in the hand-built isel tests.
                const slot = attrTag(func, p, "binding") orelse ubo_slot;
                const off = encode.graphics_ubo_cb_base + slot * 8;
                try code.append(allocator, encode.ldc(rd, encode.graphics_const_bank, off, .{})); // the bindless handle (root table 1)
                ubo_slot += 1;
                continue;
            }
            // A graphics stage has no workgroup, so it has no workgroup shared memory. Refuse
            // a shared pointer here rather than let it reach the attribute path below, which
            // would silently interpolate a varying into the address register.
            if (isSharedPtr(func, p)) return error.Unsupported;
            if (isWidePtr(func, p)) {
                const slot = attrTag(func, p, "binding") orelse ubo_slot;
                const off = encode.graphics_ubo_cb_base + slot * 8;
                try emitPointerLdc(allocator, &code, rd, encode.graphics_const_bank, off); // the 64-bit address (root table 1)
                ubo_slot += 1;
                continue;
            }
            const attr = attrTag(func, p, "attr") orelse encode.ATTR_GENERIC0;
            try code.append(allocator, if (stage == .vertex)
                encode.ald(rd, attr, 1, .{})
            else
                encode.ipa(rd, attr, .{}));
            // Remember which register holds this prologue-interpolated
            // varying scalar, so the derivative lowering can SHFL it
            // directly instead of re-IPA in the body. Each fragment input
            // scalar is its own param, IPA'd at its `attr`, so this adds one
            // (attr, rd) entry.
            if (stage == .fragment)
                try deriv.prologue_reg.put(allocator, attr, rd);
        }
        try storeFirstSlot(allocator, func, &code, &route, pending_slot);
    }

    // The hoisted constants of the contracted multiply-add sites: the MULTIPLIER of a
    // float `a * k1 + k2` and the ADDEND of an integer one. ONE MOV32I EACH, HERE AND
    // NOWHERE ELSE. This point is ahead of the first block, so a loop body pays nothing
    // for it, and that is the only reason the fused form is shorter than the FMUL and
    // FADD pair it replaced. See `collectHoist`.
    for (fma.hoist_imm[0..fma.hoist_len], fma.hoist_reg[0..fma.hoist_len]) |imm, reg| {
        try code.append(allocator, encode.movImm(reg, imm, .{}));
    }

    // Convergence-barrier plan (Volta and later): wrap each divergent `if`
    // region in a BSSY/BSYNC pair, so a TEX or derivative SHFL after the
    // merge runs with the warp reconverged and quad uniformity restored.
    // Without this, divergent branches combined with texture or derivative
    // ops produce per-pixel noise, because the lanes that took the other arm
    // are inactive for the quad op. See computeConvergence and
    // encode.{bssy,bsync}.
    // The uniformity analysis runs ONCE here and feeds every question about
    // whether a branch can split the warp: the convergence plan, which now
    // emits no BSSY for a uniform condition, and the barrier legality check.
    var uni = try opt.uniform.analyze(allocator, func);
    defer uni.deinit(allocator);
    var conv = try computeConvergence(allocator, func, &uni);
    defer conv.deinit(allocator);

    // Refuse a barrier the warp can split around, before a single instruction is emitted. See
    // `checkBarrierConvergence` for the hardware fact behind this.
    try checkBarrierConvergence(allocator, func, &conv, &uni);

    var emit_pos: u32 = 0;
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        // Reconverge: emit a BSYNC for every divergent region whose join is
        // this block. block_start[bi] points at the BSYNC, so branches into
        // the merge block (the arm BRAs, the BSSY) land on it. The warp then
        // meets on arrival, restoring quad uniformity before this block's
        // code, which may contain a TEX or a derivative op.
        block_start[bi] = code.items.len;
        for (conv.syncs_at[bi]) |bar| {
            try code.append(allocator, encode.bsync(bar, .{ .stall = 1 }));
        }
        var terminated = false;
        var next_part: usize = 0;
        var scaled_part: usize = 0;
        var matrix_args: []const Value = undefined;
        var matrix_kind: gpu.warp.Kind = undefined;
        var tile_index: usize = 0;
        var tile_addr: Value = undefined;
        var tile_start: gpu.warp.Tile = undefined;

        // Positions follow `wimmer.buildIntervals`: one for the parameter row, one per
        // instruction and one for the terminator.
        emit_pos += 1;
        for (func.blockInsts(block)) |inst| {
            try replayRoute(allocator, func, &route, &loc, &code, emit_pos);
            emit_pos += 1;
            const op = func.opcode(inst);
            if (scaled_part == 0 and tile_index == 0 and op == .call and std.mem.eql(u8, func.symbolName(op.call.symbol), "vulcan.nvidia.stage_tile")) {
                const size = gpu.attrs.localSize(func);
                if ((size[0] != 64 and size[0] != 128) or size[1] != 1 or size[2] != 1 or next_part != 0 or op.call.is_variadic or op.call.sret or op.call.ret_dest != null) return error.Unsupported;
                const args = func.valueList(op.call.args);
                if (args.len != 2 or !isSharedPtr(func, args[0]) or ptrSpace(func, args[1]) != .global or stage != .compute) return error.Unsupported;
                try reserveMatrixGroup(&mma_base, &max_reg);
                const width: encode.MemType = if (gpu.attrs.localSize(func)[0] == 64) .b128 else .b64;
                try code.append(allocator, encode.ldg(mma_base.?, gprOf(loc, args[1]), width, .{}));
                try code.append(allocator, encode.sts(gprOf(loc, args[0]), mma_base.?, width, .{}));
                continue;
            }
            if (op == .call and std.mem.startsWith(u8, func.symbolName(op.call.symbol), "vulcan.nvidia.scaled_imma4.")) {
                const name = func.symbolName(op.call.symbol);
                const args = func.valueList(op.call.args);
                const dst = func.instResult(inst) orelse return error.Unsupported;
                if (next_part != 0 or tile_index != 0 or stage != .compute or args.len != 8 or name.len != "vulcan.nvidia.scaled_imma4.0".len or name[name.len - 1] != '0' + scaled_part) return error.Unsupported;
                if (op.call.is_variadic or op.call.sret or op.call.ret_dest != null or gpu.attrs.localSize(func)[0] == 0 or gpu.attrs.localSize(func)[0] % 32 != 0) return error.Unsupported;
                const ty = func.types.type_kind(func.valueType(dst));
                if (ty != .float or ty.float != .f32) return error.Unsupported;
                for (args[4..]) |v| if (func.valueType(v) != func.valueType(dst)) return error.Unsupported;
                if (scaled_part == 0) {
                    if (ptrSpace(func, args[0]) != .global or ptrSpace(func, args[2]) != .global or ptrSpace(func, args[3]) != .global) return error.Unsupported;
                    const sm = isSharedPtr(func, args[1]);
                    if (!sm and ptrSpace(func, args[1]) != .global) return error.Unsupported;
                    if (scaled_base == null) {
                        const first = std.mem.alignForward(u32, @as(u32, max_reg) + 1, 4);
                        if (first + 64 + hw_reserved_regs > 256) return error.Unsupported;
                        scaled_base = @intCast(first);
                        max_reg = @intCast(first + 63);
                    }
                    matrix_args = args;
                    var regs: [8]u8 = undefined;
                    for (&regs, args) |*r, v| r.* = gprOf(loc, v);
                    try emitScaledImma4(allocator, &code, scaled_base.?, regs, sm);
                } else if (!std.mem.eql(Value, args, matrix_args)) return error.Unsupported;
                try code.append(allocator, encode.movReg(gprOf(loc, dst), scaled_base.? + 60 + @as(u8, @intCast(scaled_part)), .{}));
                try storeFirstSlot(allocator, func, &code, &route, dst);
                scaled_part = (scaled_part + 1) % 4;
                continue;
            }
            if (scaled_part != 0) return error.Unsupported;
            if (op == .call) if (gpu.warp.parseTile(func.symbolName(op.call.symbol))) |part| {
                const args = func.valueList(op.call.args);
                const dst = func.instResult(inst) orelse return error.Unsupported;
                if (stage != .compute or gpu.attrs.localSize(func)[0] == 0 or gpu.attrs.localSize(func)[0] % 32 != 0 or args.len != 1 or !isSharedPtr(func, args[0]) or !gpu.warp.word(func, dst) or next_part != 0 or part.index != tile_index or op.call.is_variadic or op.call.sret or op.call.ret_dest != null) return error.Unsupported;
                if (tile_index == 0) {
                    try reserveMatrixGroup(&mma_base, &max_reg);
                    tile_start = part;
                    tile_addr = args[0];
                    const count: encode.LdsmCount = switch (part.count) {
                        1 => .x1,
                        2 => .x2,
                        4 => .x4,
                        else => unreachable,
                    };
                    try code.append(allocator, encode.ldsm(mma_base.?, gprOf(loc, tile_addr), count, part.transpose, .{}));
                } else if (tile_addr != args[0] or part.count != tile_start.count or part.transpose != tile_start.transpose) return error.Unsupported;
                try code.append(allocator, encode.movReg(gprOf(loc, dst), mma_base.? + @as(u8, @intCast(part.index)), .{}));
                try storeFirstSlot(allocator, func, &code, &route, dst);
                tile_index = (tile_index + 1) % part.count;
                continue;
            };
            if (tile_index != 0) return error.Unsupported;
            if (op == .call) if (gpu.warp.parse(func.symbolName(op.call.symbol))) |part| {
                const args = func.valueList(op.call.args);
                const dst = func.instResult(inst) orelse return error.Unsupported;
                if (stage != .compute or gpu.attrs.localSize(func)[0] == 0 or gpu.attrs.localSize(func)[0] % 32 != 0 or !gpu.warp.valid(func, args, part.kind) or !gpu.warp.result(func, dst, part.kind) or op.call.is_variadic or op.call.sret or op.call.ret_dest != null) return error.Unsupported;
                if (part.index != next_part) return error.Unsupported;
                if (next_part == 0) {
                    // Allocate one aligned A4/C4/B2 group outside the scalar
                    // intervals. D aliases C only for the duration of the MMA.
                    try reserveMatrixGroup(&mma_base, &max_reg);
                    matrix_args = args;
                    matrix_kind = part.kind;
                    const r = mma_base.?;
                    for (args[0..10], [_]u8{ 0, 1, 2, 3, 8, 9, 4, 5, 6, 7 }) |v, i| try code.append(allocator, encode.movReg(r + i, gprOf(loc, v), .{}));
                    const instruction = switch (part.kind) {
                        .s8, .u8 => blk: {
                            const operand = encode.ImmaOperand{ .signed = part.kind == .s8 };
                            break :blk encode.imma(r + 4, r, r + 8, r + 4, .m16n8k32, operand, operand, false, .{});
                        },
                        .half => encode.hmma(r + 4, r, r + 8, r + 4, .m16n8k16, .f32, .{}),
                        .bf16 => encode.hmmaBf16(r + 4, r, r + 8, r + 4, .{}),
                        .nvfp4 => encode.ommaNvFp4(r + 4, r, r + 8, r + 4, gprOf(loc, args[10]), gprOf(loc, args[11]), .{}),
                        .mxfp4 => encode.ommaMxFp4(r + 4, r, r + 8, r + 4, gprOf(loc, args[10]), gprOf(loc, args[11]), .{}),
                    };
                    try code.append(allocator, instruction);

                    try code.append(allocator, encode.nop(.{ .stall = 13 }));
                } else if (part.kind != matrix_kind or !std.mem.eql(Value, args, matrix_args)) return error.Unsupported;
                try code.append(allocator, encode.movReg(gprOf(loc, dst), mma_base.? + 4 + @as(u8, @intCast(part.index)), .{}));
                try storeFirstSlot(allocator, func, &code, &route, dst);
                next_part = (next_part + 1) % 4;
                continue;
            };
            if (next_part != 0) return error.Unsupported;
            const paired_gemv = op == .call and std.mem.eql(u8, func.symbolName(op.call.symbol), @import("nvfp4.zig").gemv_pair_symbol);
            if (paired_gemv or (op == .call and std.mem.eql(u8, func.symbolName(op.call.symbol), @import("nvfp4.zig").gemv_symbol))) {
                const args = func.valueList(op.call.args);
                if (stage != .compute or args.len != 6 or func.instResult(inst) != null or op.call.is_variadic or op.call.sret or op.call.ret_dest != null) return error.Unsupported;
                const size = gpu.attrs.localSize(func);
                if (size[0] == 0 or size[0] % 32 != 0) return error.Unsupported;
                for (args[0..5]) |arg| if (ptrSpace(func, arg) != .global) return error.Unsupported;
                const n = func.opcode(func.definingInst(args[5]) orelse return error.Unsupported);
                if (n != .iconst or n.iconst < 1 or n.iconst > 256) return error.Unsupported;
                if (gemv_base == null) {
                    const start = std.mem.alignForward(u32, @as(u32, max_reg) + 1, 4);
                    if (start + 36 + hw_reserved_regs > 256) return error.Unsupported;
                    gemv_base = @intCast(start);
                    max_reg = @intCast(start + 35);
                }
                var ptrs: [5]u8 = undefined;
                for (&ptrs, args[0..5]) |*reg, arg| reg.* = gprOf(loc, arg);
                try emitNvFp4Gemv(allocator, &code, gemv_base.?, ptrs, @intCast(n.iconst), paired_gemv);
                continue;
            }
            if (op == .call and std.mem.eql(u8, func.symbolName(op.call.symbol), @import("nvfp4.zig").mma_symbol)) {
                const args = func.valueList(op.call.args);
                if (stage != .compute or args.len != 6 or func.instResult(inst) != null or op.call.is_variadic or op.call.sret or op.call.ret_dest != null) return error.Unsupported;
                const size = gpu.attrs.localSize(func);
                if (size[0] == 0 or size[0] % 32 != 0) return error.Unsupported;
                for (args[0..4]) |arg| if (ptrSpace(func, arg) != .global) return error.Unsupported;
                for (args[4..]) |arg| {
                    const t = func.types.type_kind(func.valueType(arg));
                    if (t != .int or t.int.bits != 32 or t.int.signedness != .unsigned) return error.Unsupported;
                }
                // Reserve aligned fragments above Wimmer's live registers, once
                // per kernel. OMMA writes the four accumulator registers in place.
                try reserveMatrixGroup(&mma_base, &max_reg);
                const r = mma_base.?;
                try code.append(allocator, encode.ldg(r, gprOf(loc, args[1]), .b128, .{}));
                try code.append(allocator, encode.ldg(r + 8, gprOf(loc, args[2]), .b64, .{}));
                try code.append(allocator, encode.ldg(r + 4, gprOf(loc, args[3]), .b128, .{}));
                try code.append(allocator, encode.ommaNvFp4(r + 4, r, r + 8, r + 4, gprOf(loc, args[4]), gprOf(loc, args[5]), .{}));
                try code.append(allocator, encode.nop(.{ .stall = 13 }));
                try code.append(allocator, encode.stg(gprOf(loc, args[0]), r + 4, .b128, .{}));
                continue;
            }
            try lowerInst(allocator, func, stage, &loc, &code, &tex, &deriv, &math, &shared, &disp, &fma, &pred_fold, &uniform_params, inst);
            if (func.instResult(inst)) |r| try storeFirstSlot(allocator, func, &code, &route, r);
            if (func.opcode(inst) == .@"if") {
                // Set up the convergence barrier just before the divergent
                // branch. BCLEAR initializes the barrier register, and BSSY
                // records the reconvergence point, the merge block. The
                // fixup pass patches the BSSY's forward offset.
                if (conv.bar_at_if[bi]) |bar| {
                    try code.append(allocator, encode.bclear(bar, .{ .stall = 1 }));
                    const at = code.items.len;
                    try code.append(allocator, encode.bssy(bar, 0, .{ .stall = 1 }));
                    try fixups.append(allocator, .{ .at = at, .target = @backingInt(conv.merge_of_if[bi]), .is_bssy = true });
                }
                try emitIf(allocator, func, stage, &loc, &code, &fixups, &route, bi, func.opcode(inst).@"if");
                terminated = true;
            }
        }

        try replayRoute(allocator, func, &route, &loc, &code, emit_pos);
        emit_pos += 1;

        if (next_part != 0) return error.Unsupported;
        if (scaled_part != 0) return error.Unsupported;
        if (tile_index != 0) return error.Unsupported;
        if (!terminated) switch (func.terminator(block) orelse ir.function.Terminator{ .ret = ir.function.Ret.none() }) {
            .ret => |r| {
                switch (r.count) {
                    0 => {},
                    1 => {
                        // The width stays 32 bits on purpose. The out-pointer slot is laid out
                        // by the kernel ABI, not by the isel, so narrowing this store to the
                        // value's own width would leave the rest of the slot holding whatever
                        // the host buffer held before. What the width check DOES buy is the
                        // refusal of a return value wider than one register: `memTypeOf`
                        // rejects a 64-bit scalar, which this store would otherwise truncate
                        // to its low half with no diagnostic.
                        if (try memTypeOf(func, r.values[0]) == .b64) return error.Unsupported;
                        const src = gprOf(loc, r.values[0]);
                        try code.append(allocator, encode.stgU32(r_outptr, src, .{}));
                    },
                    else => return error.Unsupported, // multi-value struct return is not yet lowered
                }
                try code.append(allocator, encode.exit(.{ .stall = 1 }));
            },
            .jump => |j| try emitJump(allocator, func, stage, &loc, &code, &fixups, &route, bi, j),
        };
    }

    // A move the walk never reached would drop a spill or a reload without a diagnostic.
    if (route.action_next != route.actions.len) return error.Unsupported;

    // Patch each control-flow op's relative displacement. The destination is
    // a block start (resolved through block_start) or a direct instruction
    // index (a local label from emitIf). The offset is computed exactly like
    // NAK's `get_rel_offset` (sm70_encode.rs): `target_ip - cur_ip - 4`, where
    // `ip` counts in 32-bit words and one 128-bit instruction equals 4
    // words. So the encoded value is in word units:
    // `(dst_inst - cur_inst)*4 - 4 = (dst_inst - next_inst)*4`. An earlier
    // version used a byte-unit `*16` convention, which was 4 times too
    // large. That made every predicated branch land on the wrong
    // instruction, or run the warp off the end.
    for (fixups.items) |f| {
        const cur: i64 = @intCast(f.at);
        const dst_inst: usize = f.target_inst orelse block_start[f.target];
        const off_words: i32 = @intCast((@as(i64, @intCast(dst_inst)) - cur) * 4 - 4);
        if (f.is_bssy) {
            // BSSY uses the same get_rel_offset base: word units, `dst - cur - 1` instructions.
            const bar: u4 = @intCast(code.items[f.at][0] >> 16 & 0xf);
            code.items[f.at] = encode.bssy(bar, off_words, .{ .stall = 1 });
            continue;
        }
        // The branch's taken condition lives at bits 87..89, plus negate at
        // bit 90, that is, word 2 bits 23..25, plus bit 26. This is not the
        // 12..14 guard, which is PT.
        const pred = (code.items[f.at][2] >> 23) & 0x7;
        const neg = ((code.items[f.at][2] >> 26) & 1) == 1;
        // ptxas gives every branch stall 6 on sm_120, never the field's maximum: the
        // branch pipe needs its resolution cycles and nothing more. The isel used to
        // leave the Control default of 15 here, which cost nine idle cycles on every
        // loop back edge.
        code.items[f.at] = encode.bra(off_words, .{ .pred = @intCast(pred), .pred_neg = neg, .stall = 6 });
    }

    // Scoreboard scheduling: add write barriers on variable-latency ops (LDG,
    // S2R) and waits on their consumers, so code reads results only once
    // they are ready. The block-start indices let the scheduler drain
    // scoreboards at each basic-block boundary, so its linear walk stays
    // correct across the control flow that inlining introduces.
    //
    // THIS RUNS AFTER THE DISPLACEMENT PATCH, and the order is load-bearing:
    // `assignStalls` decodes each branch's target to measure the distance to a
    // consumer across it, which reads the patched offset. Run before the patch,
    // every branch still holds its placeholder offset and decodes to its own
    // fallthrough, so a loop-carried consumer looks a step away instead of around
    // the back edge and the computed stalls come out far too small. The order
    // also keeps the patch's re-encoded branches from wiping a wait mask or a
    // stall the scheduler chose for them: the re-encode builds a fresh Control,
    // and with the patch first the scheduler runs last and its choices stand.
    // A fragment shader publishes its colours in R0..R[4N-1] and, when it writes one, its depth
    // just above them. The ROP latches that block when the warp exits, so the stall pass has to
    // know those registers have a consumer at EXIT that no register field names.
    const exit_regs: u16 = if (stage == .fragment)
        @as(u16, if (writesFragDepth(func)) fragDepthReg(func) + 1 else 4 * @as(u16, colorTargetCount(func)))
    else
        0;
    schedule.scheduleBlocksExit(code.items, block_start, exit_regs);

    // The instruction fetch unit reads AHEAD of the program counter, so the bytes after the last
    // instruction get fetched whether or not they are code. ptxas ends every shader with a
    // branch to itself and pads with NOPs out to a 128-byte multiple, so what the fetcher reads
    // ahead is always a NOP, and a warp that somehow runs past EXIT loops instead of executing
    // whatever memory happens to follow the buffer. We emitted nothing at all, which left the
    // tail of the last fetch line holding other people's data.
    //
    // This goes after scheduling on purpose. The padding has no dependencies, needs no barrier,
    // no wait and no stall, and the scheduler must not treat the trap branch as control flow
    // that ends a basic block.
    try code.append(allocator, encode.bra(-4, .{ .stall = 0 }));
    while (code.items.len % 8 != 0) try code.append(allocator, encode.nop(.{ .stall = 0 }));

    // Flatten to dwords.
    const out = try allocator.alloc(u32, code.items.len * 4);
    errdefer allocator.free(out);
    for (code.items, 0..) |w, i| @memcpy(out[i * 4 ..][0..4], &w);
    // The parameter slice moves from `layout` to the Kernel here, so the Kernel's `deinit`
    // releases it from this point on and the `errdefer layout.deinit` above must not fire.
    const reg_count = regCount(max_reg);
    if (stage != .compute and reg_count > 255) return error.Unsupported;
    return .{
        .code = out,
        .reg_count = reg_count,
        .writes_depth = writesFragDepth(func),
        .color_targets = colorTargetCount(func),
        .launch = .{
            .params = layout.params,
            .param_bytes = layout.bytes,
            .launch_shape = layout.launch_shape,
            .block = gpu.attrs.localSize(func),
            .shared_bytes = shared.total,
            .reg_count = reg_count,
            .barrier_count = barrierCount(func),
            .local_bytes = route.localBytes(),
        },
    };
}

/// Registers per thread for the launch descriptor.
///
/// The hardware RESERVES the top two GPRs of each thread's allocation. A write to one of them
/// is dropped and a read gives zero, with no fault, so a kernel that uses register `max_reg`
/// needs an allocation of `max_reg + 1 + 2`. Rounding to the granularity does not always
/// absorb the two: with `max_reg = 14` the used count is 15, which rounds to 16, and the
/// kernel then silently loses R14. This was measured on Blackwell (GB10) silicon.
fn regCount(max_reg: u8) u32 {
    const used = @as(u32, max_reg) + 1 + hw_reserved_regs;
    return @max(16, (used + 7) & ~@as(u32, 7)); // hardware granularity: multiples of 8, min 16
}

/// The top GPRs of each thread's allocation that the hardware keeps for itself. See `regCount`.
const hw_reserved_regs: u32 = 2;

fn reserveMatrixGroup(base: *?u8, high: *u8) Error!void {
    if (base.* != null) return;
    const start = std.mem.alignForward(u32, @as(u32, high.*) + 1, 4);
    if (start + 10 + hw_reserved_regs > 256) return error.Unsupported;
    base.* = @intCast(start);
    high.* = @intCast(start + 9);
}

fn gprOf(loc: std.AutoHashMapUnmanaged(Value, Loc), v: Value) u8 {
    return switch (loc.get(v).?) {
        .gpr => |r| r,
        .pred => unreachable, // a predicate used where a GPR was expected
    };
}

fn predOf(loc: std.AutoHashMapUnmanaged(Value, Loc), v: Value) u8 {
    return switch (loc.get(v).?) {
        .pred => |p| p,
        .gpr => unreachable,
    };
}

const carry_pred: u8 = 6; // predicate reserved for the 64-bit-add carry chain

// ---------------------------------------------------------------------------
// The shared Wimmer-Franz allocator.
//
// `wimmer.zig` has interference-aware block-parameter coalescing, which places a parameter on
// the register of its incoming argument and makes that edge copy a same-register no-op the
// emitter drops. It also splits live ranges and spills under register pressure.
//
// A compute kernel takes no route, so each value holds one register for its whole life and any
// allocation that splits or spills is refused. The back edge of a loop still copies: each carried
// value's chain ends in whatever register its last instruction took. Removing those copies needs
// unrolling or chain-aware placement, not a better hint.
//
// A graphics shader takes a `Route`. Three things differ from compute:
//
//   - The prologue pad, the depth output and the extra colour targets are not in the pool.
//   - Two live ranges are not SSA uses: every value that feeds a colour store lives to the last
//     colour store, and a fragment varying lives to the end of the shader. `collectKeepAlive`
//     reports both through `RegDescription.extraLiveRange`.
//   - A value may split across registers. The emitter replays the route: `replayRoute` emits the
//     moves at their position and re-points each split value, and `emitRoutedMoves` emits the
//     moves on a control-flow edge.
//
// A spill uses per-thread local memory (STL and LDL, 8 bytes per slot) and is off unless the
// caller sets `Options.spill_to_local`, because the runtime must back `LaunchInfo.local_bytes`.
// A value with no register at its definition is written to `graphics_pad_reg` and stored at once.
// A predicate never splits or spills, because the class scratch is the carry predicate.
//
// The allocator has no rematerialisation. A graphics shader reloads a spilled uniform load from
// local memory, where it could issue the load again.
//
// The hoisted constants, texture blocks, derivative scratch and math scratch take registers
// above the values, so `graphicsTopReg` lowers the top of the pool by what they need.
// ---------------------------------------------------------------------------

/// The general-register class index in the `wimmer.RegDescription` this backend builds.
const gpr_class: u16 = 0;
/// The predicate class index. A boolean lives in a predicate, never in a GPR.
const pred_class: u16 = 1;

/// The predicate named as the shared allocator's class scratch. It is `carry_pred`, P6, and that
/// sharing is safe only because NO PREDICATE EVER MOVES on this backend.
///
/// `wimmer.orderMoves` needs one reserved scratch per class to break a parallel-move cycle, and
/// every predicate is already spoken for: P0..P5 are the pool `assignLocsWimmer` hands out, P6 carries
/// the 64-bit-add carry chain, and P7 is PT, the hardware always-true predicate, which is not
/// assignable. Shrinking the pool to make room would cost a predicate the old allocator gave out,
/// which is a regression on a cutover.
///
/// So the pool stays P0..P5 and the scratch is P6, under a CHECKED condition rather than a hoped
/// one: a predicate lives in a predicate register, `emitMoves` refuses a boolean block parameter
/// outright, and `wimmerLocsFrom` refuses any allocation with a predicate-class move in it. A
/// predicate move therefore never reaches the hardware, so nothing is ever routed through P6 and
/// the carry chain is never touched. If that ever changes, the refusal fires instead of the carry
/// silently going missing.
const wimmer_pred_scratch: u8 = carry_pred;

/// The predicates the shared allocator may hand out: P0..P5, the same pool `assignLocsWimmer` uses.
const wimmer_pred_count: u8 = carry_pred;

/// The context the `wimmer.RegDescription` hooks read. `func` arrives as a hook argument, so
/// only the contraction decision and the keep-alive positions have to be carried.
const WimmerCtx = struct {
    fma: *const FmaFold,
    keep_alive: *const std.AutoHashMapUnmanaged(Value, u32),
};

/// The position a value must stay live to although no instruction reads it there.
fn wimmerExtraLiveRange(ctx: *const anyopaque, func: *const Function, v: Value) ?u32 {
    _ = func;
    const self: *const WimmerCtx = @ptrCast(@alignCast(ctx));
    return self.keep_alive.get(v);
}

/// Find the graphics values that live in a register the hardware reads by number. Positions
/// follow the numbering of `wimmer.buildIntervals`.
///
/// Every value that feeds a colour store stays live to the last colour store. A fragment
/// varying stays live to the end of the shader, because its register is never handed out
/// again: a late attribute write can land on the register of a dead varying. A vertex shader
/// has the same exposure, and closing it made a prism horse scene four times worse at the same
/// instruction and register count, so the rule stays fragment only.
fn collectKeepAlive(allocator: std.mem.Allocator, func: *const Function, stage: Stage, keep: *std.AutoHashMapUnmanaged(Value, u32)) Error!void {
    if (stage == .compute) return;
    var feeds: std.ArrayList(Value) = .empty;
    defer feeds.deinit(allocator);
    var last_color: u32 = 0;
    var pos: u32 = 0;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        pos += 1;
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .store) {
                const st = func.opcode(inst).store;
                if (attrTag(func, st.ptr, "color_out") != null) {
                    try feeds.append(allocator, st.value);
                    last_color = pos;
                }
            }
            pos += 1;
        }
        pos += 1;
    }
    for (feeds.items) |v| try keep.put(allocator, v, last_color);
    if (stage != .fragment) return;
    for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
        if (attrTag(func, p, "attr") != null) try keep.put(allocator, p, pos - 1);
    }
}

/// A boolean takes a predicate, everything else a general register.
fn wimmerClassOf(ctx: *const anyopaque, func: *const Function, v: Value) u16 {
    _ = ctx;
    return if (isBool(func, v)) pred_class else gpr_class;
}

/// Every SASS source operand reads a register. This target has no memory operand, so no use
/// may be served from a spill slot.
fn wimmerUseKind(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) wimmer.UseKind {
    _ = ctx;
    _ = func;
    _ = inst;
    _ = operand;
    return .must_have_register;
}

/// A 64-bit address occupies an even-aligned GPR pair, everything else one register. This is
/// the same width question `isWidePtr` answers for `assignLocsWimmer`, asked through the shared
/// allocator's hook.
fn wimmerRegWidth(ctx: *const anyopaque, func: *const Function, v: Value) wimmer.RegWidth {
    _ = ctx;
    return if (isWidePtr(func, v)) .{ .regs = 2, .alignment = 2 } else .{};
}

/// Global and shared loads collect their address registers on the decoupled memory pipe. Keep an
/// address allocated until the loaded value's first consumer waits for completion.
fn wimmerLateRead(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, operand: Value) bool {
    _ = ctx;
    _ = operand;
    return func.opcode(inst) == .load;
}

/// What a CONTRACTED multiply-add really reads: the two multiply sources and the addend, which is
/// exactly the operand list `fmaInst` encodes. The IR instead says the add reads the PRODUCT, and
/// both halves of that difference matter.
///
/// The multiply sources, read by the multiply in the IR, would otherwise die there. The fused
/// instruction would then multiply whatever landed in their registers, with no diagnostic. This is
/// the same live-range extension `assignLocsWimmer` makes from `fma.at`.
///
/// The product, counted as a use it is not, would otherwise hold a register ACROSS the fused
/// instruction. That blocks the register the result wants, which on a loop back edge is the very
/// register that makes the edge copy disappear. Measured on the `a = a * c + k` kernel: the product
/// sat on the loop parameter's register and cost one MOV per accumulator per trip.
///
/// A constant multiplier or a constant addend is in the instruction's own immediate field, or in a
/// hoisted register, so neither is a value here. See `Fma`.
fn wimmerFusedOperands(ctx: *const anyopaque, func: *const Function, inst: ir.function.Inst, out: *[wimmer.max_fused_operands]Value) ?u8 {
    const self: *const WimmerCtx = @ptrCast(@alignCast(ctx));
    const result = func.instResult(inst) orelse return null;
    const m = self.fma.at.get(result) orelse return null;
    var n: u8 = 0;
    out[n] = m.mul_a;
    n += 1;
    if (m.mul_b) |b| {
        out[n] = b;
        n += 1;
    }
    if (m.addend) |a| {
        out[n] = a;
        n += 1;
    }
    return n;
}

/// Build the register model this backend hands the shared allocator. The caller owns the
/// result and must call `deinit`. `top` is the highest register a value may take.
fn nvidiaRegDescription(allocator: std.mem.Allocator, ctx: *const WimmerCtx, func: *const Function, stage: Stage, top: u8) Error!wimmer.RegDescription {
    // GPRs R4..top. R0 and R1 are the compute prologue scratch pair, R2:R3 is the compute output
    // pointer, and R255 is RZ. A graphics stage also leaves out the registers the prologue or
    // the ROP owns: the pad pair, the depth output and the extra colour targets.
    var pool: std.ArrayList(u16) = .empty;
    errdefer pool.deinit(allocator);
    const depth_reg: ?u8 = if (stage == .fragment and writesFragDepth(func)) fragDepthReg(func) else null;
    const mrt_regs: u32 = if (stage == .fragment) (if (colorTargetCount(func) > 1) @as(u32, colorTargetCount(func)) * 4 else 0) else 0;
    for (value_reg_base..@as(usize, top) + 1) |r| {
        if (stage != .compute and (r == graphics_pad_reg or r == graphics_memory_scratch_reg)) continue;
        if ((depth_reg != null and r == depth_reg.?) or r < mrt_regs) continue;
        try pool.append(allocator, @intCast(r));
    }
    const gprs = try pool.toOwnedSlice(allocator);
    errdefer allocator.free(gprs);
    // P0..P5. See `wimmer_pred_scratch` for where P6 and P7 went.
    const preds = try allocator.alloc(u16, wimmer_pred_count);
    errdefer allocator.free(preds);
    for (preds, 0..) |*p, i| p.* = @intCast(i);

    const classes = try allocator.alloc(wimmer.RegClass, 2);
    errdefer allocator.free(classes);
    classes[gpr_class] = .{
        .name = "gpr",
        .allocatable = gprs,
        .callee_saved = try allocator.alloc(u16, 0),
        // One slot holds the widest value of the class, a 64-bit address pair.
        .slot_bytes = 8,
    };
    classes[pred_class] = .{
        .name = "pred",
        .allocatable = preds,
        .callee_saved = try allocator.alloc(u16, 0),
        .slot_bytes = 4,
    };

    const scratch = try allocator.alloc(u16, 2);
    errdefer allocator.free(scratch);
    // R0 is the base of the reserved R0:R1 prologue scratch PAIR, which is what a routed move of
    // a 64-bit address needs. `assertScratchFitsWidth` re-checks that, so this is not a promise.
    scratch[gpr_class] = if (stage == .compute) r_scratch else graphics_pad_reg;
    scratch[pred_class] = wimmer_pred_scratch;

    return .{
        .classes = classes,
        .classOf = wimmerClassOf,
        .useKind = wimmerUseKind,
        // A kernel takes its parameters from the constant bank, and the prologue loads each into
        // whatever register the allocator picked, so no value is pinned at entry.
        .entry_fixed = try allocator.alloc(wimmer.FixedAssign, 0),
        // A kernel is a leaf: the isel inlines every call before it runs, so nothing clobbers.
        .call_sites = try allocator.alloc(wimmer.CallSite, 0),
        .scratch = scratch,
        .ctx = ctx,
        .coalesce_block_params = true,
        // A conditional is laid out here as a per-arm branch sequence, so each arm's edge moves sit
        // on a path only that edge takes. `wimmerLocsFrom` refuses `needs_resolution`, the other half
        // of what the no-critical-edge precondition protects.
        .hosts_critical_edge_moves = true,
        .regWidth = wimmerRegWidth,
        .fusedOperands = wimmerFusedOperands,
        // The scheduler arms a read barrier on a load whose address register is overwritten later,
        // so a graphics stage does not hold an address live past the load.
        .lateRead = if (stage == .compute) wimmerLateRead else null,
        .copySource = wimmerCopySource,
        .extraLiveRange = wimmerExtraLiveRange,
        // A graphics shader loaded as raw SASS runs under the pipeline default register count, so
        // it keeps its registers low.
        .prefer_low_registers = stage != .compute,
    };
}

/// The `copySource` hook: a contracted multiply-add or a 64-bit pointer add takes the register of
/// the operand that dies at it. This is the loop-carried accumulator or address.
///
/// THIS EXTENDS THE HOOK'S DOCUMENTED CONTRACT, and the extension is sound for exactly the
/// two consumers `copy_src` has inside the allocator. The contract asks for a plain copy
/// because for a copy the elision is the point: sharing a register turns the copy into a
/// no-op the backend drops. A multiply-add is not a copy and this backend emits it whatever
/// registers it lands on. What sharing a register with its source buys is the chain: the
/// instruction reads the operand at issue and writes the result at completion, a
/// read-before-write, so the two may share one register exactly as a copy's may. The
/// allocator's two consumers are both sound for that: the placement hint, which keeps the
/// dying operand's register free and prefers it, and the verifier's pair acceptance, whose
/// overlap is the one instruction that reads before it writes.
///
/// THE PAYOFF IS THE BACK EDGE. Each accumulator chain then holds ONE register for the whole
/// kernel: the head parameter hints toward its entry argument, the first fused op coalesces
/// with the parameter's register, and every later one coalesces with the value before it,
/// so the back-edge move that a four-accumulator loop paid five MOVs a trip for becomes a
/// same-register no-op the edge resolver drops. ptxas's loop carries no such MOVs.
/// A wide pointer add has the same read-before-write property for its aligned register pair.
/// Coalescing it removes the two register moves that otherwise copy a carried address on the
/// unrolled loop edge.
///
/// WHICH OPERAND: the addend when it is a value (`acc = a * b + acc`), else the multiplier's
/// left operand (`acc = acc * k + c`). Those are the two loop shapes this backend
/// contracts, and the operand named is the one whose death at the instruction makes the
/// hint fire. For a wide pointer add, the base pointer is the matching operand.
fn wimmerCopySource(ctx: *const anyopaque, func: *const Function, v: Value) ?Value {
    const self: *const WimmerCtx = @ptrCast(@alignCast(ctx));
    if (self.fma.at.get(v)) |m| {
        if (m.addend) |a| return a;
        return m.mul_a;
    }
    if (!isWidePtr(func, v)) return null;
    const inst = func.definingInst(v) orelse return null;
    return switch (func.opcode(inst)) {
        .arith => |a| if (a.op == .add) a.lhs else null,
        .arith_imm => |a| if (a.op == .add) a.lhs else null,
        else => null,
    };
}

/// The highest register a graphics value may take. The launch descriptor holds at most 255
/// registers per thread, and `regCount` adds the two registers the hardware keeps and rounds
/// to a multiple of eight, so R245 is the last register that count can cover.
const graphics_top_reg: u8 = 245;

/// What the emitter replays for an allocation that splits or spills a value. A compute
/// kernel passes no route and keeps the one-register-per-value rule.
const Route = struct {
    /// Input: the highest register the allocator may hand out.
    top: u8 = graphics_top_reg,
    /// Input: whether a value may live in local memory.
    allow_spill: bool = false,
    /// Output: the intra-block moves, spills and reloads, in position order.
    actions: []wimmer.Action = &.{},
    /// Output: the ordered moves on each control-flow edge.
    edge_moves: []wimmer.EdgeMoves = &.{},
    /// Output: where each split value moves to, in position order. Register segments only.
    changes: []Change = &.{},
    /// Output: the slot of each value that has no register at its definition.
    first_slot: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    /// Output: the local-memory slots in use.
    slots: u32 = 0,
    /// Output: whether the emitter must replay `actions`, `changes` and `edge_moves`.
    active: bool = false,
    /// Replay state: how many actions and changes the emitter has consumed.
    action_next: usize = 0,
    change_next: usize = 0,

    const Change = struct { at: u32, value: Value, loc: Loc };

    /// The bytes one slot takes in local memory.
    const slot_bytes: u32 = 8;

    fn localBytes(self: *const Route) u32 {
        return self.slots * slot_bytes;
    }

    fn deinit(self: *Route, allocator: std.mem.Allocator) void {
        allocator.free(self.actions);
        for (self.edge_moves) |em| allocator.free(em.moves);
        allocator.free(self.edge_moves);
        allocator.free(self.changes);
        self.first_slot.deinit(allocator);
        self.* = undefined;
    }
};

/// Turn a completed `wimmer.Allocation` into the location map the emitter reads.
///
/// The emitter looks a value up in `loc` and uses that answer for the instruction it lowers. With
/// no `route`, a value must hold ONE register for its whole life, and this refuses a split, a
/// spill slot, an action or a cross-block location change, because the emitter has nowhere to put
/// them and a dropped move is a silently wrong answer. With a `route`, `loc` holds the first
/// location of each value, and the route carries the rest for the emitter to replay.
///
/// `edge_moves` is not refused wholesale. With every value on one register, the only move the
/// resolver can produce is a block parameter reading its incoming argument, which `emitMoves`
/// recomputes from `loc` and emits as its own parallel copy. A predicate move is refused in both
/// modes, because the predicate class scratch is the 64-bit-add carry predicate and a routed move
/// would destroy a carry. See `wimmer_pred_scratch`.
fn wimmerLocsFrom(
    allocator: std.mem.Allocator,
    func: *const Function,
    result: *wimmer.Allocation,
    loc: *std.AutoHashMapUnmanaged(Value, Loc),
    max_reg: *u8,
    route: ?*Route,
) Error!void {
    if (route == null) {
        if (result.needs_resolution) return error.Unsupported;
        if (result.actions.len != 0) return error.Unsupported;
        for (result.slot_count_per_class) |n| {
            if (n != 0) return error.Unsupported;
        }
    }
    for (result.edge_moves) |em| {
        for (em.moves) |m| {
            if (m.class == pred_class) return error.Unsupported;
        }
    }
    if (route != null) {
        for (result.actions) |a| {
            if (a.class == pred_class) return error.Unsupported;
        }
        if (slotCount(result, pred_class) != 0) return error.Unsupported;
    }

    var changes: std.ArrayList(Route.Change) = .empty;
    errdefer changes.deinit(allocator);
    var it = result.segments.iterator();
    while (it.next()) |e| {
        const v = e.key_ptr.*;
        const segs = e.value_ptr.*;
        if (route == null and segs.len != 1) return error.Unsupported;
        const bool_value = isBool(func, v);
        if (bool_value and segs.len != 1) return error.Unsupported;
        const wide = isWidePtr(func, v);
        for (segs, 0..) |seg, i| {
            const reg = switch (seg.loc) {
                .reg => |r| r,
                .slot => |n| {
                    const r = route orelse return error.Unsupported;
                    if (bool_value) return error.Unsupported;
                    // The defining instruction writes the scratch register, and the emitter
                    // stores it to the slot right after. See `storeFirstSlot`.
                    if (i == 0) {
                        try loc.put(allocator, v, .{ .gpr = graphics_pad_reg });
                        try r.first_slot.put(allocator, v, n);
                    }
                    continue;
                },
            };
            if (bool_value) {
                std.debug.assert(reg < wimmer_pred_count);
                try loc.put(allocator, v, .{ .pred = @intCast(reg) });
                continue;
            }
            const top: u16 = reg + @intFromBool(wide);
            // Recomputed, not trusted. A base below the pool would sit on the output pointer, an odd
            // base would split a 64-bit address across a pair boundary, and a span reaching RZ would
            // address through the zero register, which reads as zero and drops every write.
            std.debug.assert(reg >= value_reg_base and top < encode.RZ);
            std.debug.assert(!wide or reg % 2 == 0);
            if (top > max_reg.*) max_reg.* = @intCast(top);
            const l: Loc = .{ .gpr = @intCast(reg) };
            // A value that starts in a slot takes its first register from its first change.
            if (i == 0) {
                try loc.put(allocator, v, l);
            } else {
                try changes.append(allocator, .{ .at = seg.from, .value = v, .loc = l });
            }
        }
    }

    const r = route orelse return;
    std.mem.sort(Route.Change, changes.items, {}, struct {
        fn lessThan(_: void, a: Route.Change, b: Route.Change) bool {
            return a.at < b.at;
        }
    }.lessThan);
    r.changes = try changes.toOwnedSlice(allocator);
    r.actions = result.actions;
    result.actions = &.{};
    r.edge_moves = result.edge_moves;
    result.edge_moves = &.{};
    r.slots = slotCount(result, gpr_class);
    r.active = r.changes.len != 0 or r.actions.len != 0 or r.slots != 0 or result.needs_resolution;
}

/// The highest register the allocator may give a graphics value. The hoisted constants, texture
/// blocks, derivative scratch and math scratch take registers above the values, so a trial run
/// of the same reservations from the bottom of the file counts how many they need. The extra
/// 8 covers the alignment each block adds when it follows the real watermark.
fn graphicsTopReg(allocator: std.mem.Allocator, func: *const Function, stage: Stage, fma: *const FmaFold) Error!u8 {
    const start: u8 = value_reg_base - 1;
    var probe: u8 = start;
    var probe_fold = fma.*;
    try reserveHoistRegs(func, stage, &probe_fold, &probe);
    var tex = TexLowering.init(allocator);
    defer tex.deinit();
    try tex.scan(func, &probe, stage);
    var deriv = DerivLowering.init(allocator);
    defer deriv.deinit();
    try deriv.scan(func, &probe);
    var math = MathLowering.init(allocator);
    defer math.deinit();
    try math.scan(func, &probe);
    const needed: u32 = @as(u32, probe - start) + 8;
    if (needed + value_reg_base > graphics_top_reg) return error.Unsupported;
    return @intCast(graphics_top_reg - needed);
}

/// How many spill slots the allocation uses in `class`.
fn slotCount(result: *const wimmer.Allocation, class: u16) u32 {
    return if (class < result.slot_count_per_class.len) result.slot_count_per_class[class] else 0;
}

/// Whether a shader reads its varying registers by number, so the allocator must keep each one
/// in the register the prologue interpolated it into. The derivative lowering shuffles them.
fn pinsVaryings(func: *const Function, stage: Stage) bool {
    if (stage != .fragment) return false;
    for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
        if (hasGpuKey(func, p, "grad_buf")) return true;
    }
    return false;
}

/// Register allocation through the shared Wimmer-Franz allocator. A compute kernel passes no
/// `route`. A graphics stage passes one and gets splits and, when `route.allow_spill` is set,
/// spills. See `wimmerLocsFrom`.
fn assignLocsWimmer(
    allocator: std.mem.Allocator,
    func: *const Function,
    stage: Stage,
    loc: *std.AutoHashMapUnmanaged(Value, Loc),
    max_reg: *u8,
    fma: *const FmaFold,
    route: ?*Route,
) Error!void {
    if ((stage == .compute) != (route == null)) return error.Unsupported;
    if (func.valueCount() == 0) return;

    var keep: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    defer keep.deinit(allocator);
    try collectKeepAlive(allocator, func, stage, &keep);
    const ctx = WimmerCtx{ .fma = fma, .keep_alive = &keep };
    const top: u8 = if (route) |r| r.top else encode.RZ - 1;
    var desc = try nvidiaRegDescription(allocator, &ctx, func, stage, top);
    defer desc.deinit(allocator);
    var result = try wimmer.allocate(allocator, func, &desc);
    defer result.deinit(allocator);
    if (route) |r| {
        if (!r.allow_spill and slotCount(&result, gpr_class) != 0) return error.Unsupported;
        if (pinsVaryings(func, stage)) {
            for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
                if (attrTag(func, p, "attr") == null) continue;
                if (result.segments.get(p)) |segs| {
                    if (segs.len != 1) return error.Unsupported;
                }
            }
        }
    }
    try wimmerLocsFrom(allocator, func, &result, loc, max_reg, route);
}

fn isBool(func: *const Function, v: Value) bool {
    return func.types.type_kind(func.valueType(v)) == .bool;
}

/// The 32-bit value or bit pattern of a scalar constant value: an integer
/// constant's value, or a float constant's IEEE-754 f32 bits. Returns null if
/// `value` is not a constant. The nvidia `arith_imm` lowering writes this
/// straight into the instruction's 32-bit immediate field, so any 32-bit
/// constant, int or float, can be an immediate operand.
fn constBits(func: *const Function, value: Value) ?i64 {
    const inst = func.definingInst(value) orelse return null;
    return switch (func.opcode(inst)) {
        .iconst => |c| c,
        .fconst => |v| @as(i64, @as(u32, @bitCast(@as(f32, @floatCast(v))))),
        else => null,
    };
}

fn isCommutativeBinOp(op: ir.function.BinOp) bool {
    return switch (op) {
        .add, .mul, .bit_and, .bit_or, .bit_xor => true,
        else => false,
    };
}

/// Fold a constant operand of an `arith` into `arith_imm`, so codegen puts the
/// constant in the instruction's own immediate field instead of holding it in
/// an allocated GPR for its whole live range.
/// The simplex-noise and terrain shaders define 100 or more float constants.
/// Without this fold, those constants would each pin a register and exhaust
/// the GPR pool, since the linear-scan allocator has no spilling. After
/// folding, those constants are dead: each is a [def,def] interval that
/// reuses one register, so peak pressure drops to the real computation
/// pressure. This skips div and rem, since those are lowered specially and
/// not through the general `arithImm` path, pointer adds (64-bit carry), and
/// bool ops (predicate combines). Non-commutative ops fold only the right
/// operand, since the arith_imm form computes `lhs op imm`.
fn foldConstantsToImm(func: *Function) void {
    var i: usize = 0;
    while (i < func.instCount()) : (i += 1) {
        const inst: ir.function.Inst = @fromBackingInt(@intCast(i));
        const op = func.opcodeMut(inst);
        const a = switch (op.*) {
            .arith => |a| a,
            else => continue,
        };
        if (a.op == .div or a.op == .rem) continue;
        const result = func.instResult(inst) orelse continue;
        // A 64-bit address add is a carry chain over a register pair, and a bool op is a
        // predicate combine. Neither has an immediate form. A SHARED address add is plain
        // 32-bit integer arithmetic, so it folds like any other integer.
        if (isWidePtr(func, result) or isBool(func, result)) continue;
        if (constBits(func, a.rhs)) |c| {
            op.* = .{ .arith_imm = .{ .op = a.op, .lhs = a.lhs, .imm = c } };
        } else if (isCommutativeBinOp(a.op)) {
            if (constBits(func, a.lhs)) |c| {
                op.* = .{ .arith_imm = .{ .op = a.op, .lhs = a.rhs, .imm = c } };
            }
        }
    }
}

/// What the address-displacement fold decided, per instruction.
///
/// LDG, STG, LDS and STS each carry a 24-BIT SIGNED BYTE DISPLACEMENT that the hardware
/// adds to the address register. A constant array index or a struct field offset belongs
/// there. Without this fold the instruction selector computed every such address with an
/// IADD3, or with an IADD3 plus an IADD3.X for a 64-bit pointer, and gave the sum a
/// register of its own: three instructions and one register for a number the access could
/// have carried itself.
const DispFold = struct {
    /// The displacement each folded access carries, keyed by the load or store.
    at: std.AutoHashMapUnmanaged(ir.function.Inst, i32) = .empty,
    /// The address instructions the fold left with NO USE AT ALL. Emitting one would
    /// compute a register nothing reads.
    dead: std.AutoHashMapUnmanaged(ir.function.Inst, void) = .empty,

    fn deinit(self: *DispFold, allocator: std.mem.Allocator) void {
        self.at.deinit(allocator);
        self.dead.deinit(allocator);
    }

    /// The byte displacement of a load or store. Zero when nothing folded into it.
    fn offsetOf(self: *const DispFold, inst: ir.function.Inst) i32 {
        return self.at.get(inst) orelse 0;
    }

    /// Whether `inst` computes an address that no instruction reads any more.
    fn isDead(self: *const DispFold, inst: ir.function.Inst) bool {
        return self.dead.contains(inst);
    }
};

/// One step up an address chain: the pointer `v` is `base + imm` bytes, and the constant
/// can move into the access that reads `v`. Returns null when it cannot.
///
/// THE PRIVATE ADDRESS SPACE IS REFUSED. The only private pointers this backend supports
/// are the texture-sample result alloca and its element pointers, which `TexLowering`
/// resolves to TEX result REGISTERS and never to memory at all.
///
/// A POINTER THAT CARRIES AN ATTRIBUTE IS REFUSED. A graphics output attribute, a fragment
/// color, gl_FragDepth and the derivative gradient buffer are all identified by a tag on
/// the pointer value, and each lowers to something other than a memory access. Folding
/// would move the access onto a different value and lose the tag.
fn addrChainStep(func: *const Function, v: Value) ?struct { base: Value, imm: i64 } {
    const space = ptrSpace(func, v) orelse return null;
    switch (space) {
        .global, .constant, .shared => {},
        .private => return null,
    }
    if (hasTagAttribute(func, v)) return null;
    const inst = func.definingInst(v) orelse return null;
    const a = switch (func.opcode(inst)) {
        .arith_imm => |x| x,
        else => return null,
    };
    if (a.op != .add) return null;
    return .{ .base = a.lhs, .imm = a.imm };
}

/// Whether `v` carries an attribute that gives it an identity, which is every attribute other
/// than `align`. See `addrChainStep` for why the fold cares. An alignment is a fact about the
/// address the value holds, so moving an access onto or off such a value keeps it true.
fn hasTagAttribute(func: *const Function, v: Value) bool {
    var it = func.attributesOf(.{ .value = v });
    while (it.next()) |a| switch (a) {
        .@"align" => {},
        else => return true,
    };
    return false;
}

/// The largest power of two `knownFactor` reports, which is large enough for every access
/// width the hardware has.
const max_factor: u32 = 1 << 30;

/// The largest power of two that divides `n`. Zero divides by anything, so it takes the cap.
fn factorOf(n: i64) u32 {
    if (n == 0) return max_factor;
    return @as(u32, 1) << @intCast(@min(@ctz(@abs(n)), 30));
}

/// The largest power of two that is known to divide the address or the integer in `v`, or 1
/// when nothing proves one. A front end states the alignment of a buffer the API hands it with
/// an `align` attribute, and address arithmetic keeps whatever the base and the offset share.
///
/// Only powers of two are trusted. Integer arithmetic here wraps at the operand width, and a
/// wrap keeps divisibility only for a divisor of that width. So `i * 4` stays a multiple of 4
/// but `i * 12` is not reliably a multiple of 12.
fn knownFactor(func: *const Function, v: Value, depth: u8) u32 {
    if (depth == 0) return 1;
    var it = func.attributesOf(.{ .value = v });
    while (it.next()) |a| switch (a) {
        .@"align" => |n| return factorOf(n),
        else => {},
    };
    const inst = func.definingInst(v) orelse return 1;
    return switch (func.opcode(inst)) {
        .iconst => |c| factorOf(c),
        .arith_imm => |a| switch (a.op) {
            .add, .sub => @min(knownFactor(func, a.lhs, depth - 1), factorOf(a.imm)),
            .mul => factorOf(a.imm),
            // A shift past the cap keeps at least the cap. A negative shift is not a shift at
            // all, so it proves nothing.
            .shl => if (a.imm < 0) 1 else if (a.imm < 30) @as(u32, 1) << @intCast(a.imm) else max_factor,
            else => 1,
        },
        .arith => |a| switch (a.op) {
            // Either side can hold the pointer, and the other holds the scaled index. Both
            // read the same way, so the smaller factor is what the sum keeps.
            .add, .sub => @min(knownFactor(func, a.lhs, depth - 1), knownFactor(func, a.rhs, depth - 1)),
            .mul => @min(knownFactor(func, a.lhs, depth - 1) *| knownFactor(func, a.rhs, depth - 1), max_factor),
            else => 1,
        },
        else => 1,
    };
}

/// Whether an access of `width` at `displacement` from `ptr` is proven to sit on a multiple of
/// its own size. One wide global access is then legal, and the bytewise lowering below is only
/// needed when the address could be anywhere.
fn globalAccessIsAligned(func: *const Function, ptr: Value, displacement: i32, width: encode.MemType) bool {
    const need: u32 = width.byteSize();
    if (need <= 1) return true;
    if (knownFactor(func, ptr, 16) < need) return false;
    return @abs(displacement) % need == 0;
}

/// Collapse a chain of constant pointer increments into its last increment.
///
/// Unrolling turns a carried address into `p + 4`, `(p + 4) + 4`, and so on. After the
/// displacement fold moves each intermediate address into its load, only the last address is
/// needed by the loop edge. Keeping the chain costs two carry instructions and one register pair
/// for every unrolled step. Addition is associative at the pointer width, so the last value can
/// read the original base and add the sum once. The dead-address scan below then removes the
/// bypassed steps.
fn collapsePointerAddChains(func: *Function) void {
    for (0..func.blockCount()) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const result = func.instResult(inst) orelse continue;
            if (ptrSpace(func, result) == null or hasTagAttribute(func, result)) continue;
            const op = func.opcodeMut(inst);
            var add = switch (op.*) {
                .arith_imm => |a| a,
                else => continue,
            };
            if (add.op != .add) continue;

            var base = add.lhs;
            while (!hasTagAttribute(func, base)) {
                const defining = func.definingInst(base) orelse break;
                const previous = switch (func.opcode(defining)) {
                    .arith_imm => |a| a,
                    else => break,
                };
                if (previous.op != .add or ptrSpace(func, previous.lhs) == null) break;
                const sum = @addWithOverflow(add.imm, previous.imm);
                if (sum[1] != 0) break;
                add.imm = sum[0];
                base = previous.lhs;
            }
            if (base != add.lhs) {
                add.lhs = base;
                op.* = .{ .arith_imm = add };
            }
        }
    }
}

/// Move every constant byte displacement out of a load's or store's address chain and into
/// the access itself, then record which address instructions that left with nothing to do.
///
/// THE REWRITE CHANGES THE IR, and that is deliberate. The access now names the BASE
/// pointer as its operand, so the liveness scan that follows extends the base's live range
/// to the access on its own. A side table would not: the linear-scan allocator would end
/// the base's range at the address instruction and hand its register to the next value
/// before the access read it.
///
/// This runs BEFORE `assignLocsWimmer`, for that reason, and therefore before `TexLowering` and
/// `DerivLowering` scan. `addrChainStep` refuses every pointer either of those owns.
fn foldAddressDisplacements(allocator: std.mem.Allocator, func: *Function, out: *DispFold) Error!void {
    const nblocks = func.blockCount();
    for (0..nblocks) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const access = func.opcode(inst);
            const ptr = switch (access) {
                .load => |l| l.ptr,
                .store => |s| s.ptr,
                else => continue,
            };
            const width = switch (access) {
                .load => memTypeOf(func, func.instResult(inst).?) catch continue,
                .store => |s| memTypeOf(func, s.value) catch continue,
                else => unreachable,
            };
            var base = ptr;
            var total: i64 = 0;
            // Collapse a whole chain, so `(p + 4) + 8` folds as one displacement of 12.
            // The walk stops at the first step that would leave the field's range.
            while (addrChainStep(func, base)) |step| {
                const next = std.math.add(i64, total, step.imm) catch break;
                const last = std.math.add(i64, next, @as(i64, width.byteSize()) - 1) catch break;
                if (!encode.fitsAddrOffset(next) or !encode.fitsAddrOffset(last)) break;
                total = next;
                base = step.base;
            }
            if (base == ptr) continue;
            // The base is what the access will read, so it must keep its own identity for
            // the same reason `addrChainStep` refuses a tagged pointer.
            if (hasTagAttribute(func, base)) continue;
            const op = func.opcodeMut(inst);
            switch (op.*) {
                .load => |l| {
                    var moved = l;
                    moved.ptr = base;
                    op.* = .{ .load = moved };
                },
                .store => |s| {
                    var moved = s;
                    moved.ptr = base;
                    op.* = .{ .store = moved };
                },
                else => continue,
            }
            try out.at.put(allocator, inst, @intCast(total));
        }
    }

    // The accesses no longer use the intermediate constant addresses. Shorten the remaining
    // loop-carried chain before finding dead address instructions.
    collapsePointerAddChains(func);

    // An address instruction whose result nothing reads any more. The fold above is the
    // only thing that removes a use, so this finds exactly the addresses it emptied, plus
    // any pointer arithmetic that was already dead.
    //
    // THE SCAN REPEATS UNTIL IT FINDS NOTHING NEW, because a chain dies from the far end
    // inwards. In `(p + 4) + 8` the fold empties the outer add first, and the inner add
    // still looks used until the outer one is known dead. One pass therefore leaves the
    // inner add alive, and it is a 64-bit pointer add, so it costs two instructions and a
    // register pair for an address the load no longer reads.
    const nval = func.valueCount();
    if (nval == 0) return;
    const used = try allocator.alloc(bool, nval);
    defer allocator.free(used);
    var changed = true;
    while (changed) {
        changed = false;
        @memset(used, false);
        for (0..nblocks) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            for (func.blockInsts(block)) |inst| {
                if (out.dead.contains(inst)) continue;
                markUsedBitset(func, inst, used);
            }
            if (func.terminator(block)) |term| markUsedTermBitset(func, term, used);
        }
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (out.dead.contains(inst)) continue;
                if (func.opcode(inst) != .arith_imm) continue;
                const r = func.instResult(inst) orelse continue;
                if (ptrSpace(func, r) == null) continue; // an address, not a value
                if (used[@backingInt(r)]) continue;
                try out.dead.put(allocator, inst, {});
                changed = true;
            }
        }
    }
}

/// One contracted multiply-add: `dst = mul_a * (mul_b or mul_imm) + (addend or addend_imm)`.
const Fma = struct {
    /// The multiply's first operand. Always a register.
    mul_a: Value,
    /// The multiply's second operand, when it is a register. Null when the multiply
    /// scales by a constant, which `foldConstantsToImm` has already moved into `mul_imm`.
    mul_b: ?Value,
    /// The constant multiplier, valid only when `mul_b` is null. For a float this is the
    /// IEEE-754 binary32 bit pattern, exactly as `arithImm` passes it. A float whose
    /// addend is also a constant reaches the fused form through a register this
    /// constant owns, because FFMA form 2 carries the ADDEND as the immediate: see
    /// `commitHoists`.
    mul_imm: u32,
    /// The value the add contributed, which becomes the third source. Null when the add
    /// contributed a CONSTANT instead. A float then carries that constant in the fused
    /// instruction's own immediate field (form 2), and an INTEGER needs a register a
    /// prologue MOV32I holds, the one `FmaFold.hoistRegOf(addend_imm)` names, because
    /// IMAD has no immediate addend. See `commitHoists`.
    addend: ?Value,
    /// The constant addend, valid only when `addend` is null. For a float it is the
    /// IEEE-754 binary32 bit pattern and it becomes the fused instruction's immediate.
    /// For an integer it is the key into the hoist table.
    addend_imm: u32,
    /// True for FFMA, false for IMAD.
    is_float: bool,
};

/// How many DISTINCT constants may take a register of their own: the MULTIPLIER for a
/// float site and the ADDEND for an integer site. See `commitHoists`.
///
/// A HOISTED CONSTANT HOLDS A GPR FOR THE WHOLE KERNEL, and the GPRs per thread set how
/// many warps an SM holds, which is how this hardware hides latency. Registers are a
/// budget and not an appetite, and this is the budget.
///
/// FOUR IS HALF AN ALLOCATION GRANULE. The hardware hands out registers in multiples of
/// eight per thread, which `regCount` rounds to. A kernel whose count does not already sit
/// on a granule boundary absorbs some of these for nothing, and the worst case over the
/// whole cap is ONE granule step, that is one step of occupancy. A larger cap lets one
/// kernel walk occupancy down several steps to save one instruction per step, which gives
/// away more latency hiding than the saved instructions buy back.
const hoist_reg_cap: usize = 4;

/// One `a * k1 + k2` waiting on the hoist decision. See `commitHoists`.
const HoistCand = struct {
    /// The add's result.
    result: Value,
    /// The multiply's result, which the fused form absorbs.
    mul: Value,
    /// The fused form, with `addend_imm` filled in and `addend` null.
    m: Fma,
    /// The constant that would take the hoisted register: the multiplier for a float
    /// (FFMA form 2 keeps the addend in the immediate field) and the addend for an
    /// integer (IMAD has no immediate addend). This is the key the whole table is
    /// deduplicated on, so it is decided here and `commitHoists` never re-derives it.
    hoist_imm: u32,
    /// Whether the add sits inside a loop, where one prologue MOV serves every trip.
    in_loop: bool,
};

/// Fused multiply-add contraction: which multiplies disappear into which adds.
///
/// THIS IS WORTH A FACTOR OF TWO ON COMPUTE-BOUND KERNELS. Without it `a * b + c` is an
/// FMUL and then an FADD: two instructions, and two dependent latencies, where the
/// hardware has a single-instruction fused multiply-add. Measured against ptxas on an RTX
/// 5070 (sm_120), the missing contraction was the largest single part of a 3.09x gap on
/// compute-bound work. The integer half costs nothing at all to add, because `.mul`
/// already emits `IMAD dst, a, b, RZ` and the addend field it wastes on RZ is exactly
/// where the add's operand belongs.
///
/// `scan` decides, and `lowerInst` obeys: a multiply in `folded` emits NOTHING, and the
/// add in `at` emits the fused instruction instead of a plain add.
///
/// THE MULTIPLY'S OPERANDS MUST STILL BE IN THEIR REGISTERS AT THE ADD. The multiply no
/// longer reads them where it stood, so nothing but this would keep them: the linear-scan
/// allocator ends a value's interval at its last use, which for such an operand was the
/// multiply. `assignLocsWimmer` therefore extends both operands to the add, and the scan below
/// is what tells it which those are. Without that extension a value defined between the
/// multiply and the add can take an operand's register and the fused instruction
/// multiplies the wrong number, with no diagnostic.
const FmaFold = struct {
    /// Multiplies that emit nothing, keyed by the multiply's RESULT value.
    folded: std.AutoHashMapUnmanaged(Value, void) = .empty,
    /// The fused form of each contracted add, keyed by the add's RESULT value.
    at: std.AutoHashMapUnmanaged(Value, Fma) = .empty,
    /// The hoisted constants that earned a register, in prologue order. The prologue
    /// writes `hoist_imm[i]` into `hoist_reg[i]` with one MOV32I. For a FLOAT site the
    /// constant is the MULTIPLIER, because FFMA form 2 carries the addend in the
    /// instruction's own immediate field. For an INTEGER site it is the ADDEND, because
    /// IMAD has no immediate addend. `commitHoists` fills the constants and
    /// `reserveHoistRegs` fills the registers.
    hoist_imm: [hoist_reg_cap]u32 = @splat(0),
    hoist_reg: [hoist_reg_cap]u8 = @splat(0),
    hoist_len: usize = 0,

    fn deinit(self: *FmaFold, allocator: std.mem.Allocator) void {
        self.folded.deinit(allocator);
        self.at.deinit(allocator);
    }

    /// Whether the instruction that defines `v` is a multiply the fused form absorbed.
    fn isFolded(self: *const FmaFold, v: Value) bool {
        return self.folded.contains(v);
    }

    /// Where `imm` sits in the hoist table, or null when it was not hoisted. THIS IS THE
    /// DEDUPLICATION: the key is the constant itself, so every site that adds the same
    /// number finds the same entry, and therefore the same register.
    fn hoistIndexOf(self: *const FmaFold, imm: u32) ?usize {
        for (self.hoist_imm[0..self.hoist_len], 0..) |k, i| {
            if (k == imm) return i;
        }
        return null;
    }

    /// The register a prologue MOV32I loaded `imm` into. Meaningful only after
    /// `reserveHoistRegs` has run.
    fn hoistRegOf(self: *const FmaFold, imm: u32) ?u8 {
        return self.hoist_reg[self.hoistIndexOf(imm) orelse return null];
    }
};

const PredicateAnd = struct {
    dst: Value,
    accum: Value,
};

/// Integer predicate AND folding. The later of two same-block compares writes
/// the AND result directly and reads the earlier predicate as its accumulator.
/// The later compare must have no reader besides the AND, because its own
/// predicate register is not written by the folded instruction.
const PredicateFold = struct {
    at: std.AutoHashMapUnmanaged(Value, PredicateAnd) = .empty,
    combined: std.AutoHashMapUnmanaged(Value, void) = .empty,

    fn deinit(self: *PredicateFold, allocator: std.mem.Allocator) void {
        self.at.deinit(allocator);
        self.combined.deinit(allocator);
    }
};

/// Entry integer parameters that stay in the uniform datapath. Promotion is
/// limited to operand shapes with validated mixed GPR and UREG encodings.
const UniformParams = struct {
    regs: std.AutoHashMapUnmanaged(Value, u8) = .empty,

    fn deinit(self: *UniformParams, allocator: std.mem.Allocator) void {
        self.regs.deinit(allocator);
    }

    fn regOf(self: *const UniformParams, value: Value) ?u8 {
        return self.regs.get(value);
    }
};

fn scanUniformParams(allocator: std.mem.Allocator, func: *const Function, out: *UniformParams) Error!void {
    if (func.valueCount() == 0) return;
    const uses = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(uses);
    opt.dce.countUses(func, uses);

    var next_ureg: u16 = 4;
    for (func.blockParams(@fromBackingInt(@intCast(0)))) |param| {
        if (gpu.attrs.builtinOf(func, param) != null) continue;
        const int = switch (func.types.type_kind(func.valueType(param))) {
            .int => |x| x,
            else => continue,
        };
        if (int.bits > 32) continue;

        var supported: u32 = 0;
        var multiplies: u32 = 0;
        for (0..func.blockCount()) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| switch (func.opcode(inst)) {
                .icmp => |cmp| {
                    if (cmp.lhs == param) supported += 1;
                    if (cmp.rhs == param) supported += 1;
                },
                .arith => |arith_op| {
                    if (arith_op.op != .mul or arith_op.lhs == arith_op.rhs) continue;
                    if (arith_op.lhs == param) {
                        supported += 1;
                        multiplies += 1;
                    }
                    if (arith_op.rhs == param) {
                        supported += 1;
                        multiplies += 1;
                    }
                },
                else => {},
            };
        }
        // A compare-only parameter does not repay the extra uniform-data-path
        // dependency. k2 measures faster with its bound in a GPR. Mixed IMAD
        // is the profitable shape until loop induction itself is uniform.
        if (multiplies == 0 or supported < 3 or supported != uses[@backingInt(param)]) continue;
        if (next_ureg >= encode.URZ) return error.Unsupported;
        try out.regs.put(allocator, param, @intCast(next_ureg));
        next_ureg += 1;
    }
}

fn scanPredicateAnds(allocator: std.mem.Allocator, func: *const Function, out: *PredicateFold) Error!void {
    if (func.valueCount() == 0) return;
    const uses = try allocator.alloc(u32, func.valueCount());
    defer allocator.free(uses);
    opt.dce.countUses(func, uses);

    // A combined ISETP creates a serial predicate dependency. That removes an
    // instruction in arithmetic loops such as k2, but it prevents the
    // scheduler from overlapping a load-bearing loop's two comparisons and
    // nearly doubles k3's run time. Keep those loop guards independent.
    const avoid = try allocator.alloc(bool, func.blockCount());
    defer allocator.free(avoid);
    @memset(avoid, false);
    var loop_info = try opt.loops.analyze(allocator, func);
    defer loop_info.deinit(allocator);
    for (loop_info.loops) |loop| {
        var has_load = false;
        for (loop.body, 0..) |in_loop, block_index| {
            if (!in_loop) continue;
            for (func.blockInsts(@fromBackingInt(@intCast(block_index)))) |inst| {
                if (func.opcode(inst) == .load) has_load = true;
            }
        }
        if (has_load) for (loop.body, 0..) |in_loop, block_index| {
            if (in_loop) avoid[block_index] = true;
        };
    }

    var compare_pos: std.AutoHashMapUnmanaged(Value, u32) = .empty;
    defer compare_pos.deinit(allocator);

    for (0..func.blockCount()) |bi| {
        compare_pos.clearRetainingCapacity();
        if (avoid[bi]) continue;
        var pos: u32 = 0;
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            const op = func.opcode(inst);
            if (op == .icmp) {
                const result = func.instResult(inst).?;
                if (!isFloat(func, op.icmp.lhs)) try compare_pos.put(allocator, result, pos);
            } else if (op == .arith and op.arith.op == .bit_and) {
                const result = func.instResult(inst) orelse continue;
                if (!isBool(func, result)) continue;
                const lhs_pos = compare_pos.get(op.arith.lhs) orelse continue;
                const rhs_pos = compare_pos.get(op.arith.rhs) orelse continue;
                const later = if (lhs_pos > rhs_pos) op.arith.lhs else op.arith.rhs;
                const earlier = if (lhs_pos > rhs_pos) op.arith.rhs else op.arith.lhs;
                if (uses[@backingInt(later)] != 1) continue;
                try out.at.put(allocator, later, .{ .dst = result, .accum = earlier });
                try out.combined.put(allocator, result, {});
            }
            pos += 1;
        }
    }
}

/// Give every hoisted constant a register above all the registers `assignLocsWimmer` handed out,
/// and step over the few the shader writes through another path.
///
/// THE REGISTERS THIS SKIPS ARE IN NO POOL. `assignLocsWimmer` takes the graphics prologue pad,
/// the fragment depth output and the extra MRT color registers out of its free list, and
/// none of the three is covered by the `max_reg` watermark, because nothing is ALLOCATED
/// into them. A hoisted constant put on one of them would be overwritten by the pad MOV or
/// read by the ROP as a color.
fn reserveHoistRegs(func: *const Function, stage: Stage, fold: *FmaFold, max_reg: *u8) Error!void {
    var r: u32 = @as(u32, max_reg.*) + 1;
    for (fold.hoist_reg[0..fold.hoist_len]) |*out| {
        while (r < encode.RZ and hoistRegTaken(func, stage, @intCast(r))) r += 1;
        if (r >= encode.RZ) return error.Unsupported;
        out.* = @intCast(r);
        if (r > max_reg.*) max_reg.* = @intCast(r);
        r += 1;
    }
}

/// Whether register `r` is one `assignLocsWimmer` reserves outside its pool. See `reserveHoistRegs`.
fn hoistRegTaken(func: *const Function, stage: Stage, r: u8) bool {
    if (stage != .compute and (r == graphics_pad_reg or r == graphics_memory_scratch_reg)) return true;
    if (stage == .fragment) {
        if (writesFragDepth(func) and r == fragDepthReg(func)) return true;
        const nt: u32 = colorTargetCount(func);
        if (nt > 1 and r < nt * 4) return true;
    }
    return false;
}

/// Which blocks lie inside a loop, by the BACK-EDGE INTERVAL rule: an edge from block `b`
/// to a block `h` at or before it in the block order closes a loop, and every block from
/// `h` to `b` is in that loop. The machine backends already require the block order to
/// follow dominance, which makes the interval the natural loop's block set on a reducible
/// control-flow graph.
///
/// THIS STEERS A COST DECISION AND NOTHING ELSE. A block wrongly called a loop member
/// spends one register and one prologue MOV. A loop member wrongly missed leaves a
/// multiply-add unfused. Neither changes the number the kernel computes, so an
/// approximation is safe here in a way it would not be inside the fold itself.
fn loopBlocks(allocator: std.mem.Allocator, func: *const Function) Error![]bool {
    const nblocks = func.blockCount();
    const out = try allocator.alloc(bool, nblocks);
    @memset(out, false);
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) == .@"if") {
                const cf = func.opcode(inst).@"if";
                markBackEdge(out, bi, @backingInt(cf.then.target));
                markBackEdge(out, bi, @backingInt(cf.@"else".target));
            }
        }
        if (func.terminator(block)) |term| {
            if (term == .jump) markBackEdge(out, bi, @backingInt(term.jump.target));
        }
    }
    return out;
}

/// Mark every block an edge from `from` to `to` encloses, when that edge runs backwards.
fn markBackEdge(in_loop: []bool, from: usize, to: usize) void {
    if (to > from) return;
    for (in_loop[to .. from + 1]) |*x| x.* = true;
}

/// The multiply an `add` can absorb, or null when it cannot absorb `v`.
///
/// EVERY CONDITION HERE IS CHECKED, NOT ASSUMED, because each one is a wrong answer when
/// it does not hold:
///
///   - ONE USE. A multiply read twice must keep its own instruction. Contracting it would
///     put the multiply inside the add and leave the other reader with an unwritten
///     register. `uses` comes from `opt.dce.countUses`, which counts every instruction
///     operand, every `if` edge argument and every terminator operand.
///   - SAME BLOCK. `in_block` holds the values this block defines above the add, so a
///     multiply from another block is refused. SSA already orders a definition before its
///     use inside a block, so membership is the whole test.
///   - THE SAME 32-BIT TYPE. FFMA and IMAD are both 32 bits wide. A wider or narrower
///     type would be truncated silently, so it is refused rather than contracted.
///
/// `same_type_as` is the value whose type the multiply must match: the addend for a
/// register addend, and the add's own result for a constant one. THE ADDEND FIELDS COME
/// BACK EMPTY, because only the caller knows which of the two the add carried.
fn fmaOperand(
    func: *const Function,
    uses: []const u32,
    in_block: *const std.AutoHashMapUnmanaged(Value, void),
    v: Value,
    same_type_as: Value,
) ?Fma {
    if (uses[@backingInt(v)] != 1) return null;
    if (!in_block.contains(v)) return null;
    // Both sources of the fused instruction must be the SAME 32-bit type. Checking the
    // add's result alone would not say that, so each operand is tested here.
    if (!isFmaWidth(func, v)) return null;
    if (func.valueType(v) != func.valueType(same_type_as)) return null;
    const inst = func.definingInst(v) orelse return null;
    const is_float = isFloat(func, v);
    return switch (func.opcode(inst)) {
        .arith => |m| if (m.op == .mul)
            .{ .mul_a = m.lhs, .mul_b = m.rhs, .mul_imm = 0, .addend = null, .addend_imm = 0, .is_float = is_float }
        else
            null,
        // `foldConstantsToImm` has already turned `x * k` into an `arith_imm`. FFMA and
        // IMAD both read a 32-bit immediate multiplier with a register addend, which is
        // the `base + index * stride` an array walk writes.
        .arith_imm => |m| if (m.op == .mul)
            .{
                .mul_a = m.lhs,
                .mul_b = null,
                .mul_imm = @truncate(@as(u64, @bitCast(m.imm))),
                .addend = null,
                .addend_imm = 0,
                .is_float = is_float,
            }
        else
            null,
        else => null,
    };
}

/// Whether `v` is a 32-bit float or a 32-bit integer, the two types FFMA and IMAD cover.
/// A bool, a pointer, a vector and every other width are refused.
fn isFmaWidth(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => |k| k == .f32,
        .int => |x| x.bits == 32,
        .bool, .ptr, .vector, .array, .slice, .@"struct" => false,
    };
}

/// Find every `a * b + c` this backend can fuse. See `FmaFold`.
///
/// SUBTRACTION IS DELIBERATELY LEFT ALONE. `a * b - c` and `c - a * b` are both fusible on
/// the hardware, but each negates a DIFFERENT source, and this encoder has no tested
/// negate modifier for either FFMA or IMAD. A wrong negate bit is a silent wrong answer,
/// which this backend has been bitten by before, so `sub` keeps its FMUL and FADD pair
/// until the negate bits are read out of a real ptxas encoding and tested.
fn scanFma(allocator: std.mem.Allocator, func: *const Function, options: Options, out: *FmaFold) Error!void {
    if (!options.contract_fma) return;
    // Preserve separate FP rounding without suppressing integer IMAD folding.
    var attrs = func.attributesOf(.func);
    const separate = while (attrs.next()) |attr| switch (attr) {
        .custom => |a| if (std.mem.eql(u8, a.namespace, "vulcan") and std.mem.eql(u8, a.key, "no_contract") and a.value == .flag) break true,
        else => {},
    } else false;
    const nval = func.valueCount();
    if (nval == 0) return;

    const uses = try allocator.alloc(u32, nval);
    defer allocator.free(uses);
    opt.dce.countUses(func, uses);

    const in_loop = try loopBlocks(allocator, func);
    defer allocator.free(in_loop);

    // `a * k1 + k2` cannot be decided one instruction at a time: the register its addend
    // needs is only worth spending once the whole function says how many sites share the
    // constant and whether any of them runs in a loop. So the sites are collected here and
    // judged together in `commitHoists`.
    var cands: std.ArrayList(HoistCand) = .empty;
    defer cands.deinit(allocator);

    var in_block: std.AutoHashMapUnmanaged(Value, void) = .empty;
    defer in_block.deinit(allocator);

    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        in_block.clearRetainingCapacity();
        for (func.blockParams(block)) |p| try in_block.put(allocator, p, {});
        for (func.blockInsts(block)) |inst| {
            if (separate) {
                if (func.instResult(inst)) |r| {
                    if (isFloat(func, r)) {
                        try in_block.put(allocator, r, {});
                        continue;
                    }
                }
            }
            try contractOne(allocator, func, uses, &in_block, inst, out);
            try contractMixed(allocator, func, uses, &in_block, inst, out);
            try collectHoist(allocator, func, uses, &in_block, in_loop[bi], inst, &cands);
            // After the decision, never before it: `in_block` must hold what stands ABOVE
            // this instruction, so an add can never absorb its own result.
            if (func.instResult(inst)) |r| try in_block.put(allocator, r, {});
        }
    }
    try commitHoists(allocator, cands.items, out);
}

/// Contract `inst` if it is an add that can absorb a multiply. See `scanFma`.
fn contractOne(
    allocator: std.mem.Allocator,
    func: *const Function,
    uses: []const u32,
    in_block: *const std.AutoHashMapUnmanaged(Value, void),
    inst: ir.function.Inst,
    out: *FmaFold,
) Error!void {
    const a = switch (func.opcode(inst)) {
        .arith => |x| x,
        // An `arith_imm` add carries its addend as an IMMEDIATE, and neither FFMA nor IMAD
        // has an immediate third source: the immediate field is the multiplier. That shape
        // is `collectHoist`'s, which puts the constant in a register first.
        else => return,
    };
    if (a.op != .add) return;
    const r = func.instResult(inst) orelse return;
    // Only the plain 32-bit register-add arm of `lowerInst` becomes a fused instruction. A
    // 64-bit pointer add is an IMAD.WIDE carry chain and a boolean add is a predicate
    // combine, and the width test refuses both.
    if (!isFmaWidth(func, r)) return;
    if (isWidePtr(func, r)) return;
    // `a * b + c`, then the commuted `c + a * b`. Both forms reach here, because nothing
    // orders an add's operands. When BOTH operands are contractible multiplies only one is
    // taken, since the instruction has room for one multiply.
    const on_rhs = fmaOperand(func, uses, in_block, a.rhs, a.lhs);
    var fused = on_rhs orelse fmaOperand(func, uses, in_block, a.lhs, a.rhs) orelse return;
    fused.addend = if (on_rhs != null) a.lhs else a.rhs;
    try out.folded.put(allocator, if (on_rhs != null) a.rhs else a.lhs, {});
    try out.at.put(allocator, r, fused);
}

/// Contract the MIXED float shape `x * y + k2`, where the multiplier is a VALUE and the
/// addend a CONSTANT, into the form-2 FFMA. See `scanFma`.
///
/// THIS ONE NEEDS NO HOISTED REGISTER AT ALL, which is what makes it a strict win over
/// both the pair it replaces and the shape `collectHoist` serves: FFMA form 2 carries the
/// ADDEND in the instruction's immediate field, with the multiplier register beside it.
/// One instruction instead of an FMUL and an FADD, and no register held for the kernel.
/// ptxas emits exactly this form for the shape.
///
/// THE INTEGER HALF OF THE SHAPE STAYS WITH `collectHoist`. IMAD has no immediate
/// addend, so an integer `x * y + k2` still needs k2 in a register and the register is
/// still a budget decision. Only the float arm contracts here, and `collectHoist`
/// excludes what this took so the two never double-book a site.
fn contractMixed(
    allocator: std.mem.Allocator,
    func: *const Function,
    uses: []const u32,
    in_block: *const std.AutoHashMapUnmanaged(Value, void),
    inst: ir.function.Inst,
    out: *FmaFold,
) Error!void {
    const a = switch (func.opcode(inst)) {
        .arith_imm => |x| x,
        else => return,
    };
    if (a.op != .add) return;
    const r = func.instResult(inst) orelse return;
    // The same two refusals `contractOne` makes, for the same reasons: a 64-bit pointer
    // add is a carry chain and a boolean add is a predicate combine.
    if (!isFmaWidth(func, r)) return;
    if (isWidePtr(func, r)) return;
    var m = fmaOperand(func, uses, in_block, a.lhs, r) orelse return;
    // A CONSTANT multiplier is `collectHoist`'s shape, whose register is a budget
    // question. Only the register-multiplier site contracts for free.
    if (m.mul_b == null) return;
    if (!m.is_float) return;
    m.addend_imm = @truncate(@as(u64, @bitCast(a.imm)));
    try out.folded.put(allocator, a.lhs, {});
    try out.at.put(allocator, r, m);
}

/// Collect `a * k1 + k2`, where BOTH the multiplier and the addend are constants, as a
/// candidate for a hoisted register. `commitHoists` makes the decision. The INTEGER
/// mixed shape `x * y + k2` arrives here too, because IMAD still needs its addend in a
/// register; the FLOAT mixed shape does not, because `contractMixed` took it.
///
/// FFMA FORM 2 CARRIES THE ADDEND AS THE IMMEDIATE, so a float with a constant on BOTH
/// sides fuses when the MULTIPLIER is already sitting in a register, with the addend
/// constant kept in the instruction. That is what ptxas does (`acc = acc * 0.9 + 0.05`
/// compiles to a hoisted 0.9 and `FFMA Rd, Ra, Rk, 0.05`) and what `commitHoists`
/// arranges. IMAD has no immediate addend, so an integer site still hoists the ADDEND
/// instead.
///
/// THE CONSTANT MUST BE MATERIALIZED OUTSIDE THE LOOP, which is the whole point. A MOV32I
/// in the loop body would make the pair `MOV + FFMA`: two instructions per trip, exactly
/// what `FMUL + FADD` already cost, and one register worse. The MOV therefore goes in the
/// prologue, ahead of the first block, and `in_loop` is what says the trip count makes it
/// worth a register at all.
///
/// THIS IS THE WEIGHT-DEQUANTIZATION SHAPE, not only a benchmark's. `w = scale * (q -
/// zero)` expands to `scale * q - scale * zero`, and a scale-and-bias in a normalization
/// or an activation is the same two constants.
fn collectHoist(
    allocator: std.mem.Allocator,
    func: *const Function,
    uses: []const u32,
    in_block: *const std.AutoHashMapUnmanaged(Value, void),
    in_loop: bool,
    inst: ir.function.Inst,
    out: *std.ArrayList(HoistCand),
) Error!void {
    const a = switch (func.opcode(inst)) {
        .arith_imm => |x| x,
        else => return,
    };
    if (a.op != .add) return;
    const r = func.instResult(inst) orelse return;
    // The same two refusals `contractOne` makes, for the same reasons: a 64-bit pointer add
    // is a carry chain and a boolean add is a predicate combine.
    if (!isFmaWidth(func, r)) return;
    if (isWidePtr(func, r)) return;
    // There is NO COMMUTED FORM to try here. `foldConstantsToImm` has already moved the
    // constant into the immediate field, so `lhs` is the add's only register operand.
    var m = fmaOperand(func, uses, in_block, a.lhs, r) orelse return;
    m.addend_imm = @truncate(@as(u64, @bitCast(a.imm)));
    // A FLOAT site whose multiplier is a REGISTER fused in `contractMixed` above, with
    // the addend as its own immediate, and needs no register. The INTEGER mixed shape
    // stays, because IMAD has no immediate addend, and so does every site with a constant
    // multiplier.
    if (m.is_float and m.mul_b != null) return;
    const hoisted: u32 = if (m.is_float) m.mul_imm else m.addend_imm;
    try out.append(allocator, .{ .result = r, .mul = a.lhs, .m = m, .hoist_imm = hoisted, .in_loop = in_loop });
}

/// Decide which hoisted constants earn a register, then contract the sites that use them.
/// The constant is the MULTIPLIER for a float site and the ADDEND for an integer site,
/// which `HoistCand.hoist_imm` already decided.
///
/// TWO RULES, AND BOTH ASK WHETHER THE REGISTER PAYS FOR ITSELF:
///
///   - THE MOV MUST BE AMORTIZED. A single site outside every loop saves one instruction
///     and spends one on the prologue MOV, so it breaks even on the count and loses a
///     register. A site inside a loop saves one instruction PER TRIP, and two or more
///     sites sharing one constant save two or more. Those two cases are taken, and nothing
///     else is.
///   - THE BUDGET IS `hoist_reg_cap`. When more constants qualify than that, the ones a
///     loop uses go first, then the ones with the most sites. The order is total and
///     stable, ties breaking on first appearance, so one function always gives one answer.
///
/// DEDUPLICATION IS THE TABLE ITSELF. The key is the 32-bit constant, so sixteen
/// multiply-adds that all scale by 0.9 share ONE entry, ONE register and ONE prologue
/// MOV. A float multiplier and an integer addend with the same bit pattern also share an
/// entry, correctly, because the register holds the BITS and each fused instruction reads
/// them with its own type.
///
/// A SEPARATE WASTE IS STILL HERE AND IS NOT THIS FUNCTION'S. When `foldConstantsToImm`
/// moves a constant into an immediate field it leaves the `fconst` or `iconst` that
/// supplied it with NO READER, and `lowerInst` still gives that instruction a register and
/// a MOV32I of the same value. This hoist neither causes nor cures that.
fn commitHoists(allocator: std.mem.Allocator, cands: []const HoistCand, out: *FmaFold) Error!void {
    if (cands.len == 0) return;
    const Tally = struct { imm: u32, count: u32, in_loop: bool, first: u32 };

    var seen: std.AutoHashMapUnmanaged(u32, u32) = .empty; // constant -> index into `tally`
    defer seen.deinit(allocator);
    var tally: std.ArrayList(Tally) = .empty;
    defer tally.deinit(allocator);
    for (cands) |c| {
        const gop = try seen.getOrPut(allocator, c.hoist_imm);
        if (!gop.found_existing) {
            gop.value_ptr.* = @intCast(tally.items.len);
            try tally.append(allocator, .{
                .imm = c.hoist_imm,
                .count = 0,
                .in_loop = false,
                .first = @intCast(tally.items.len),
            });
        }
        const t = &tally.items[gop.value_ptr.*];
        t.count += 1;
        t.in_loop = t.in_loop or c.in_loop;
    }

    // Drop every constant the prologue MOV would not pay for, then rank what is left.
    var keep: std.ArrayList(Tally) = .empty;
    defer keep.deinit(allocator);
    for (tally.items) |t| {
        if (t.in_loop or t.count >= 2) try keep.append(allocator, t);
    }
    std.mem.sort(Tally, keep.items, {}, struct {
        fn less(_: void, x: Tally, y: Tally) bool {
            if (x.in_loop != y.in_loop) return x.in_loop;
            if (x.count != y.count) return x.count > y.count;
            return x.first < y.first;
        }
    }.less);

    out.hoist_len = @min(keep.items.len, hoist_reg_cap);
    for (keep.items[0..out.hoist_len], 0..) |t, i| out.hoist_imm[i] = t.imm;

    // Contract every site whose constant made the budget. The rest keep the FMUL and FADD
    // pair they already had, which is why nothing above may touch `out` before here.
    for (cands) |c| {
        if (out.hoistIndexOf(c.hoist_imm) == null) continue;
        try out.folded.put(allocator, c.mul, {});
        try out.at.put(allocator, c.result, c.m);
    }
}

/// The one instruction a contracted multiply-add becomes.
///
/// THE HOISTED REGISTER IS LOOKED UP AGAIN HERE, not remembered from the scan. A constant
/// reaches a fused instruction through a register only when `commitHoists` put it in the
/// table and `reserveHoistRegs` gave it a register, and re-reading the table is what
/// proves both ran instead of assuming it.
///
/// WHICH CONSTANT NEEDS THE REGISTER DEPENDS ON THE TYPE. FFMA form 2 carries the ADDEND
/// in the immediate field with the multiplier register beside it, so a float holds its
/// constant MULTIPLIER in the hoisted register and its constant addend in the instruction.
/// IMAD has no immediate addend, so an integer holds its constant ADDEND in the register
/// and its constant multiplier in the instruction (form 4).
fn fmaInst(loc: std.AutoHashMapUnmanaged(Value, Loc), fold: *const FmaFold, uniform: *const UniformParams, rd: u8, m: Fma) Error!Inst {
    if (m.mul_b) |b| {
        if (!m.is_float) {
            if (uniform.regOf(b)) |ub| {
                const rc = if (m.addend) |v| gprOf(loc, v) else fold.hoistRegOf(m.addend_imm) orelse return error.Unsupported;
                return encode.imadUreg(rd, gprOf(loc, m.mul_a), ub, rc, .{});
            }
            if (uniform.regOf(m.mul_a)) |ua| {
                const rc = if (m.addend) |v| gprOf(loc, v) else fold.hoistRegOf(m.addend_imm) orelse return error.Unsupported;
                return encode.imadUreg(rd, gprOf(loc, b), ua, rc, .{});
            }
        }
        const ra = gprOf(loc, m.mul_a);
        const rb = gprOf(loc, b);
        if (m.addend) |v| {
            const rc = gprOf(loc, v);
            return if (m.is_float) encode.ffma(rd, ra, rb, rc, .{}) else encode.imad(rd, ra, rb, rc, .{});
        }
        // The mixed shape: a register multiplier and a constant addend. A float keeps
        // the addend in its own immediate field, which is why this arm never touches the
        // hoist table. An integer still needs the addend in a register.
        if (m.is_float) return encode.ffmaAddendImm(rd, ra, rb, m.addend_imm, .{});
        const rc = fold.hoistRegOf(m.addend_imm) orelse return error.Unsupported;
        return encode.imad(rd, ra, rb, rc, .{});
    }
    const ra = gprOf(loc, m.mul_a);
    if (m.addend) |v| {
        // A constant multiplier with a register addend: form 4 keeps the multiplier in
        // the immediate field and the addend register at bits 64..71, for both types.
        const rc = gprOf(loc, v);
        return if (m.is_float) encode.ffmaImm(rd, ra, m.mul_imm, rc, .{}) else encode.imadImm(rd, ra, m.mul_imm, rc, .{});
    }
    // Both constants. The float hoisted its multiplier, so the fused instruction carries
    // the addend as its immediate. The integer hoisted its addend, so the instruction
    // carries the multiplier as its immediate.
    if (m.is_float) {
        const rb = fold.hoistRegOf(m.mul_imm) orelse return error.Unsupported;
        return encode.ffmaAddendImm(rd, ra, rb, m.addend_imm, .{});
    }
    const rc = fold.hoistRegOf(m.addend_imm) orelse return error.Unsupported;
    return encode.imadImm(rd, ra, m.mul_imm, rc, .{});
}

/// The address space a pointer-typed value points into, or null when the value is not a
/// pointer at all.
fn ptrSpace(func: *const Function, v: Value) ?ir.types.AddressSpace {
    return switch (func.types.type_kind(func.valueType(v))) {
        .ptr => |space| space,
        .bool, .int, .float, .vector, .array, .slice, .@"struct" => null,
    };
}

/// True when a value is an address that occupies an ALIGNED 64-BIT GPR PAIR (lo, lo+1).
///
/// This answers the WIDTH question, and the width depends on the address space. A `global` or
/// `constant` address is a full 64-bit device address, so it needs a pair, a carry-chain add,
/// and two constant-bank loads. A `private` address is one too on this backend, because the
/// only local storage it models is reached through the generic 64-bit window.
///
/// A `shared` address is NOT. It is a 32-bit byte offset into the CTA's shared-memory window,
/// which LDS and STS read out of ONE register. Giving it a pair would waste a register, add a
/// meaningless high word to every address computation, and emit a 64-bit carry chain over an
/// offset that cannot carry.
fn isWidePtr(func: *const Function, v: Value) bool {
    const space = ptrSpace(func, v) orelse return false;
    return switch (space) {
        .global, .constant, .private => true,
        .shared => false,
    };
}

/// True for a 64-bit integer or float. It owns one register, so it cannot keep its high half.
fn isWideScalar(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |i| i.bits > 32,
        .float => |f| f == .f64,
        .bool, .ptr, .vector, .array, .slice, .@"struct" => false,
    };
}

/// The memory access width for the value a load produces or a store consumes.
///
/// The IR value type is the only thing that knows how many bytes the access moves, so an
/// encoder that always used B32 read or wrote the wrong number of bytes for every other type,
/// with no diagnostic: a byte store destroyed the three bytes next to it, and a 64-bit load
/// took only the low half.
///
/// A value 32 bits wide or narrower lands in ONE GPR, which is what `assignLocsWimmer` gives it, so
/// every such width is emitted here. A narrow load extends into the whole register, signed or
/// unsigned to match the type.
///
/// A 64-BIT SCALAR is refused, and that refusal is deliberate. `assignLocsWimmer` gives a pointer an
/// aligned GPR pair, but it gives every other non-boolean value exactly ONE register, and this
/// backend has no 64-bit scalar arithmetic: an `arith` on an i64 lowers to a single 32-bit
/// IADD3 or IMAD over the low half. A B64 load would therefore write a register the allocator
/// has already given to a different live value, and its consumers would still do 32-bit
/// arithmetic on it. Refusing follows `emitComputeBuiltin`: a kernel that looks right and
/// computes garbage is worse than one that does not compile, because no test in this
/// repository can execute SASS to catch it. Full 64-bit scalar support needs a paired register
/// class plus a carry-chain lowering for every integer operation.
///
/// A POINTER is different: `isWidePtr` already reserves the aligned pair for a global,
/// constant or private address, so a B64 access fills or reads exactly the pair that value
/// owns. A shared address is a 32-bit window offset in one register.
fn memTypeOf(func: *const Function, v: Value) Error!encode.MemType {
    switch (func.types.type_kind(func.valueType(v))) {
        // A boolean lives in a PREDICATE, not a GPR, so it has no register for a load to fill
        // or a store to read. `gprOf` would trip its `unreachable` on the way here.
        .bool => return error.Unsupported,
        .int => |i| {
            const is_signed = i.signedness == .signed;
            if (i.bits <= 8) return if (is_signed) .i8 else .u8;
            if (i.bits <= 16) return if (is_signed) .i16 else .u16;
            if (i.bits <= 32) return .b32;
            return error.Unsupported; // see the 64-bit note above
        },
        // f16 and f128 never reach here: `compileKernel` and `compileShader` refuse a function
        // that holds either. f64 needs the register pair the note above describes.
        .float => |f| return switch (f) {
            .f32 => .b32,
            .f16, .f64, .f128 => error.Unsupported,
        },
        .ptr => return if (isWidePtr(func, v)) .b64 else .b32,
        .vector, .@"struct", .array, .slice => return error.Unsupported,
    }
}

/// Add one byte lane to an already validated memory displacement. Address folding proves
/// the complete access range fits the instruction field, and an unfolded access starts at
/// zero. Rechecking here keeps a future caller from turning a lane offset into wrapping SASS.
fn globalByteOffset(displacement: i32, lane: u8) i32 {
    return std.math.add(i32, displacement, lane) catch unreachable;
}

const MemoryScratch = struct {
    byte: u8,
    pack: u8,
};

/// Compute owns R0:R1 as general scratch. A graphics shader cannot use those registers after
/// it has published a fragment color or depth because the ROP reads the low architectural
/// output block at EXIT. Its bytewise memory lowering therefore uses the reserved high pair.
fn memoryScratch(stage: Stage) MemoryScratch {
    return if (stage == .compute)
        .{ .byte = r_scratch, .pack = r_scratch2 }
    else
        .{ .byte = graphics_pad_reg, .pack = graphics_memory_scratch_reg };
}

/// Load one 32-bit register from four exact-footprint byte accesses. The packed scratch holds
/// the word until every access has collected its address, so an allocator choice which reuses
/// the address's low register for the result cannot clobber the address between byte loads.
/// Later bytes use the other reserved scratch; neither register belongs to an SSA value.
fn emitGlobalLoadWord(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), scratch: MemoryScratch, destination: u8, address: u8, displacement: i32, byte_count: u8) Error!void {
    std.debug.assert(byte_count >= 1 and byte_count <= 4);
    try code.append(allocator, encode.ldgAt(scratch.pack, address, displacement, .u8, .{}));
    for (1..byte_count) |lane_usize| {
        const lane: u8 = @intCast(lane_usize);
        try code.append(allocator, encode.ldgAt(scratch.byte, address, globalByteOffset(displacement, lane), .u8, .{}));
        try code.append(allocator, encode.shfImm(scratch.byte, scratch.byte, @as(u32, lane) * 8, false, false, .{}));
        try code.append(allocator, encode.lop3(scratch.pack, scratch.pack, scratch.byte, encode.LUT_OR, .{}));
    }
    try code.append(allocator, encode.movReg(destination, scratch.pack, .{}));
}

/// Load an ordinary global scalar without relying on an alignment promise the IR does not
/// carry. Pointer payloads own a register pair, so each half is reconstructed independently.
fn emitGlobalLoadBytes(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), scratch: MemoryScratch, destination: u8, address: u8, displacement: i32, width: encode.MemType) Error!void {
    switch (width) {
        .u8, .i8 => try code.append(allocator, encode.ldgAt(destination, address, displacement, width, .{})),
        .u16, .i16 => {
            try emitGlobalLoadWord(allocator, code, scratch, destination, address, displacement, 2);
            if (width == .i16) {
                try code.append(allocator, encode.shfImm(destination, destination, 16, false, false, .{}));
                try code.append(allocator, encode.shfImm(destination, destination, 16, true, true, .{}));
            }
        },
        .b32 => try emitGlobalLoadWord(allocator, code, scratch, destination, address, displacement, 4),
        .b64 => {
            try emitGlobalLoadWord(allocator, code, scratch, destination, address, displacement, 4);
            try emitGlobalLoadWord(allocator, code, scratch, destination + 1, address, globalByteOffset(displacement, 4), 4);
        },
        .b128 => return error.Unsupported,
    }
}

/// Store one register through exact-footprint byte stores. Byte zero can use the source
/// directly; every later byte is extracted through reserved R0 immediately before its store.
fn emitGlobalStoreWord(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), scratch: MemoryScratch, source: u8, address: u8, displacement: i32, byte_count: u8) Error!void {
    std.debug.assert(byte_count >= 1 and byte_count <= 4);
    try code.append(allocator, encode.stgAt(address, source, displacement, .u8, .{}));
    for (1..byte_count) |lane_usize| {
        const lane: u8 = @intCast(lane_usize);
        try code.append(allocator, encode.shfImm(scratch.byte, source, @as(u32, lane) * 8, true, false, .{}));
        try code.append(allocator, encode.stgAt(address, scratch.byte, globalByteOffset(displacement, lane), .u8, .{}));
    }
}

/// Store an ordinary global scalar without touching bytes outside its IR footprint.
fn emitGlobalStoreBytes(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), scratch: MemoryScratch, source: u8, address: u8, displacement: i32, width: encode.MemType) Error!void {
    switch (width) {
        .u8, .i8 => try code.append(allocator, encode.stgAt(address, source, displacement, width, .{})),
        .u16, .i16 => try emitGlobalStoreWord(allocator, code, scratch, source, address, displacement, 2),
        .b32 => try emitGlobalStoreWord(allocator, code, scratch, source, address, displacement, 4),
        .b64 => {
            try emitGlobalStoreWord(allocator, code, scratch, source, address, displacement, 4);
            try emitGlobalStoreWord(allocator, code, scratch, source + 1, address, globalByteOffset(displacement, 4), 4);
        },
        .b128 => return error.Unsupported,
    }
}

/// The atomic access type for `v`. It sets the WIDTH of the read-modify-write and, for `min`
/// and `max`, whether the comparison is signed.
///
/// The hardware field holds one of four values, so only a 32-bit and a 64-bit access exist.
/// There is no byte or half-word atomic, so an i8 or an i16 is REFUSED and never widened: a
/// widened access reads and writes the bytes beside it, which is a data race this backend
/// would have created on its own.
///
/// 64 bits is refused for the reason `memTypeOf` refuses a 64-bit scalar: the old value comes
/// back in a register PAIR, and this backend has no pair allocation for a scalar value. The
/// encoders accept `u64`/`i64` and are tested for them, so the refusal is here and not there.
fn atomTypeOf(func: *const Function, v: Value) Error!encode.AtomType {
    switch (func.types.type_kind(func.valueType(v))) {
        .int => |i| {
            if (i.bits != 32) return error.Unsupported;
            return if (i.signedness == .signed) .i32 else .u32;
        },
        // `verify` rejects a non-integer operand, so none of these reaches a verified
        // function. The refusal keeps an unverified one from picking an integer atomic of
        // the same width and computing integer arithmetic on a float bit pattern.
        .bool, .float, .ptr, .vector, .@"struct", .array, .slice => return error.Unsupported,
    }
}

/// The hardware operation selector for an IR atomic operation.
fn atomOpOf(op: ir.function.AtomicOp) Error!encode.AtomOp {
    return switch (op) {
        .add => .add,
        .min => .min,
        .max => .max,
        .bit_and => .bit_and,
        .bit_or => .bit_or,
        .bit_xor => .bit_xor,
        .exchange => .exch,
        // Compare-exchange is a SEPARATE opcode with a second data operand, so it has no
        // value in this field. `lowerAtomicRmw` routes it to ATOMG.CAS or ATOMS.CAS before
        // it reaches here.
        .compare_exchange => error.Unsupported,
    };
}

/// Lower an atomic read-modify-write. Four instructions, picked by two independent facts.
///
/// The ADDRESS SPACE comes from the pointer type, exactly as it does for `load` and `store`:
/// a shared pointer takes ATOMS, whose address is a 32-bit window offset in ONE register, and
/// anything else takes the global form, whose address is a 64-bit pair at (addr, addr+1).
///
/// WHETHER THE OLD VALUE IS READ picks between the two global forms, and this is the whole
/// reason the IR result is optional. A read old value takes ATOMG, which writes a destination
/// register and so claims one of the SIX scoreboards this GPU has. An old value nobody reads
/// takes RED, which writes no register at all and claims none. A fire-and-forget counter
/// increment therefore costs no scoreboard.
///
/// A `compare_exchange` is its own opcode in both spaces, because it needs a second data
/// operand.
///
/// Nothing here refuses a divergent placement, unlike `checkBarrierConvergence`. An atomic
/// inside a divergent arm is well defined: the threads that take the arm apply it, and the
/// hardware serialises them.
fn lowerAtomicRmw(
    allocator: std.mem.Allocator,
    func: *const Function,
    loc: std.AutoHashMapUnmanaged(Value, Loc),
    code: *std.ArrayList(Inst),
    inst: ir.function.Inst,
    a: ir.function.AtomicRmw,
) Error!void {
    const ty = try atomTypeOf(func, a.value);
    const addr = gprOf(loc, a.ptr);
    const data = gprOf(loc, a.value);
    // RZ discards the value written to it, and the scheduler skips an RZ destination when it
    // hands out scoreboards, so this is how a form that must name a destination register
    // gives back nothing.
    const dst: u8 = if (func.instResult(inst)) |r| gprOf(loc, r) else encode.RZ;

    if (isSharedPtr(func, a.ptr)) {
        // ATOMS is Strong(CTA) in the hardware: NAK asserts it, and the encoder writes no
        // memory-order field at all. Shared memory is private to the CTA, so workgroup scope
        // is the whole of it and a wider scope is a promise ATOMS cannot keep. Refuse rather
        // than emit an instruction that orders less than the program asked for.
        if (a.scope != .workgroup) return error.Unsupported;
        if (a.op == .compare_exchange) {
            try code.append(allocator, encode.atomsCas(dst, addr, gprOf(loc, a.compare.?), data, ty, .{}));
            return;
        }
        try code.append(allocator, encode.atoms(dst, addr, data, try atomOpOf(a.op), ty, .{}));
        return;
    }

    // Every global form the encoders build sets memory order STRONG / SYS, the strongest one
    // there is, so it satisfies every ordering and every scope the IR can ask for. A backend
    // may lower a weak order with a stronger instruction; the reverse is what is forbidden.
    if (a.op == .compare_exchange) {
        try code.append(allocator, encode.atomgCas(dst, addr, gprOf(loc, a.compare.?), data, ty, .{}));
        return;
    }
    if (func.instResult(inst) == null and a.op != .exchange) {
        try code.append(allocator, encode.redg(addr, data, try atomOpOf(a.op), ty, .{}));
        return;
    }
    // ATOMG, either because the old value is read or because the operation is an exchange.
    // RED's operation field is only 3 bits wide, so `exch` (8) does not fit it and
    // `encode.redg` asserts on one. An unread exchange therefore takes ATOMG with an RZ
    // destination, which discards the old value and still claims no scoreboard.
    try code.append(allocator, encode.atomg(dst, addr, data, try atomOpOf(a.op), ty, .{}));
}

/// True when a value is a workgroup-shared address: a 32-bit window offset in ONE register,
/// which a load or a store reaches with LDS or STS instead of LDG or STG.
fn isSharedPtr(func: *const Function, v: Value) bool {
    const space = ptrSpace(func, v) orelse return false;
    return switch (space) {
        .shared => true,
        .global, .constant, .private => false,
    };
}

/// Emit the hardware read for a compute builtin parameter.
///
/// The thread index, the block index and the fused global index lower on all three axes. Each
/// index reads its own special register, whose number comes from NAK (see the `SR_*` block in
/// `encode.zig`). The workgroup size lowers to an immediate, because the kernel declares it.
/// The grid size loads from the launch-shape region of the parameter block, exactly as a
/// 32-bit scalar parameter loads.
///
/// The subgroup builtins have no correct lowering here yet and return `error.Unsupported`.
/// Each refusal says why below. A refusal is deliberate: a builtin that reads the wrong
/// register produces a kernel that looks right and computes garbage, and no test in this
/// repository can execute SASS to catch that.
fn emitComputeBuiltin(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(Inst),
    func: *const Function,
    loc: std.AutoHashMapUnmanaged(Value, Loc),
    p: Value,
    bi: gpu.Builtin,
    a: gpu.Abi,
    shape: ?gpu.kernel.LaunchShape,
) Error!void {
    if (!bi.isCompute()) return error.Unsupported;
    const dst = gprOf(loc, p);
    switch (bi) {
        .thread_id_x => try code.append(allocator, encode.s2r(dst, encode.SR_TID_X, .{})),
        .thread_id_y => try code.append(allocator, encode.s2r(dst, encode.SR_TID_Y, .{})),
        .thread_id_z => try code.append(allocator, encode.s2r(dst, encode.SR_TID_Z, .{})),
        .block_id_x => try code.append(allocator, encode.s2r(dst, encode.SR_CTAID_X, .{})),
        .block_id_y => try code.append(allocator, encode.s2r(dst, encode.SR_CTAID_Y, .{})),
        .block_id_z => try code.append(allocator, encode.s2r(dst, encode.SR_CTAID_Z, .{})),
        .lane_id => try code.append(allocator, encode.s2r(dst, encode.SR_LANEID, .{})),
        .global_id_x => try emitGlobalId(allocator, code, func, dst, 0),
        .global_id_y => try emitGlobalId(allocator, code, func, dst, 1),
        .global_id_z => try emitGlobalId(allocator, code, func, dst, 2),
        // The workgroup size is not a special register on this hardware. It is the size the
        // kernel DECLARES, which `Kernel.launch.block` carries to the runtime and which the
        // launch descriptor must match, so it is a compile-time constant here. The fused
        // global index above folds the same number into the same immediate, so a kernel that
        // reads both stays self-consistent.
        .block_dim_x => try code.append(allocator, encode.movImm(dst, gpu.attrs.localSize(func)[0], .{})),
        .block_dim_y => try code.append(allocator, encode.movImm(dst, gpu.attrs.localSize(func)[1], .{})),
        .block_dim_z => try code.append(allocator, encode.movImm(dst, gpu.attrs.localSize(func)[2], .{})),
        // The grid size is a launch-time value, not a compile-time one, and NVIDIA has no
        // special register for it. It comes from the launch-shape region that `layoutParams`
        // reserves at the end of the parameter block, and it loads exactly as a 32-bit scalar
        // parameter loads: one LDC from constant bank 0 at the ABI's parameter base plus the
        // region's offset for this axis. The CUDA driver puts the same three numbers in its
        // own reserved area of the bank, but that offset is a driver convention this ABI does
        // not define, so the region is where a vulcan runtime writes them.
        //
        // `layoutParams` reserves the region for exactly these three builtins, so `shape` is
        // never null on this path. It stays a checked refusal rather than an assert, because
        // the two decisions live in different modules.
        .grid_dim_x,
        .grid_dim_y,
        .grid_dim_z,
        => {
            const region = shape orelse return error.Unsupported;
            const at: u16 = @intCast(a.param_base + region.axisOffset(bi.axis().?));
            try code.append(allocator, encode.ldc(dst, bank0, at, .{}));
        },
        // The warp index inside a workgroup has no special register of its own. It is
        // derivable from the combined thread index and the warp width, but that derivation
        // needs the full workgroup shape and has no oracle to check it against, because the
        // host loop nest runs one thread at a time and has no subgroup. `subgroup_size` waits
        // with it, so the whole subgroup group lands together and gets tested together.
        .local_invocation_index,
        .warp_id,
        .subgroup_size,
        => return error.Unsupported,
        .vertex_index,
        .instance_index,
        .frag_coord,
        .point_coord,
        .front_facing,
        => return error.Unsupported,
    }
}

/// Load a 64-bit address from a constant bank into the register pair (dst, dst + 1).
///
/// ONE `LDC.64` DOES BOTH HALVES. Two 32-bit LDCs were emitted before, and every kernel
/// paid an extra instruction per pointer parameter in its prologue.
///
/// A 64-bit constant-bank read needs an 8-ALIGNED offset. `gpu.abi.layoutParams` aligns
/// every pointer slot to the target's pointer width, so the offset inside the block is
/// always 8-aligned, but `Abi.param_base` is DATA that a runtime chooses: the nvidia.zig
/// dispatch uses 0 and the CUDA driver uses 0x160, both 8-aligned, and a base that is only
/// 4-aligned would move every pointer off it. So the alignment is checked and not assumed,
/// and a misaligned offset takes the two-LDC path that always worked.
///
/// `dst` is even, because `assignLocsWimmer` gives every 64-bit address an aligned pair.
fn emitPointerLdc(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(Inst),
    dst: u8,
    bank: u5,
    at: u16,
) Error!void {
    if (at % 8 == 0 and dst % 2 == 0) {
        try code.append(allocator, encode.ldcWide(dst, bank, at, .{}));
        return;
    }
    try code.append(allocator, encode.ldc(dst, bank, at, .{})); // address lo
    try code.append(allocator, encode.ldc(dst + 1, bank, at + 4, .{})); // address hi
}

/// Emit `gid.a = ctaid.a * ntid.a + tid.a` into `dst` for axis `a`.
///
/// The workgroup size is a compile-time constant, so it goes in IMAD's own immediate field
/// rather than into a register of its own. The two scratch registers hold the hardware
/// reads: the prologue owns them, and the allocator keeps values out of them.
fn emitGlobalId(
    allocator: std.mem.Allocator,
    code: *std.ArrayList(Inst),
    func: *const Function,
    dst: u8,
    a: u2,
) Error!void {
    const size = gpu.attrs.localSize(func)[a];
    try code.append(allocator, encode.s2r(r_scratch, encode.sr_tid[a], .{}));
    try code.append(allocator, encode.s2r(r_scratch2, encode.sr_ctaid[a], .{}));
    try code.append(allocator, encode.imadImm(dst, r_scratch2, size, r_scratch, .{}));
}

/// Whether `v` carries the named `vulcan.gpu` flag or attribute, in any value form.
fn hasGpuKey(func: *const Function, v: Value, key: []const u8) bool {
    var it = func.attributesOf(.{ .value = v });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, key)) return true,
        else => {},
    };
    return false;
}

/// Whether `v` is the synthesized host-sampler function-pointer entry param
/// the SPIR-V image-sample lowering appends, tagged `vulcan.gpu.sampler_fn`.
/// The NVIDIA backend ignores it: a GPU TEX needs no host function pointer,
/// so the param gets no constant-bank slot, and the sampler `call_indirect`
/// through it becomes a TEX.
fn isSamplerFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_fn");
}

/// Whether `v` is the host vec3-sampler param: a `samplerCube`
/// (sampler_cube_fn), `sampler3D` (sampler_3d_fn), or `sampler2DArray`
/// (sampler_2darray_fn). The GPU emits a TEX with the matching dimension and
/// a 3-register coordinate group.
fn isSamplerVec3Fn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_cube_fn") or hasGpuKey(func, v, "sampler_3d_fn") or hasGpuKey(func, v, "sampler_2darray_fn");
}
/// The NAK TEX dim for a vec3 sampler param (cube vs 3D vs 2D-array).
fn samplerVec3Dim(func: *const Function, v: Value) u8 {
    if (hasGpuKey(func, v, "sampler_3d_fn")) return encode.TexDim.dim_3d;
    if (hasGpuKey(func, v, "sampler_2darray_fn")) return encode.TexDim.array_2d;
    return encode.TexDim.cube;
}

/// Whether `v` is the host depth-compare sampler param, tagged
/// `vulcan.gpu.sampler_shadow_fn`: a `sampler2DShadow` sample (SPIR-V
/// OpImageSampleDref). The GPU emits a TEX with z_cmpr (bit 78) that compares
/// the shader dref against the stored depth (R) and returns a scalar pass
/// fraction instead of a host call. The ABI is
/// `f32 sampler_shadow_fn(desc, u, v, lod, dref)`, a direct scalar result
/// with no out pointer. The dref is packed into src1 right after the handle
/// (src1 = [handle, dref], NAK z_cmpr).
fn isSamplerShadowFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_shadow_fn");
}

/// Whether `v` is the host cube depth-compare sampler param
/// (`sampler_cube_shadow_fn`): a `samplerCubeShadow` sample. ABI
/// `f32 sampler_cube_shadow_fn(desc, x, y, z, lod, dref)`. The GPU reuses the
/// samplerCube atlas lowering (major-axis to a 2D atlas u, v), then does a
/// 2D z_cmpr TEX.
fn isSamplerCubeShadowFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_cube_shadow_fn");
}

/// Whether `v` is the host 2D-array depth-compare sampler param
/// (`sampler_2darray_shadow_fn`): a `sampler2DArrayShadow` sample. ABI
/// `f32 sampler_2darray_shadow_fn(desc, u, v, layer, lod, dref)`. The GPU
/// emits a native TWO_D_ARRAY z_cmpr TEX, with coordinate = layer, u, v and
/// the layer index first.
fn isSampler2dArrayShadowFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_2darray_shadow_fn");
}

/// Any depth-compare (shadow) sampler param: 2D, cube, or 2D-array. All three
/// lower to a z_cmpr TEX (encode.texShadow) that returns a scalar compare
/// fraction with the dref in src1, right after the handle. They differ only
/// in the TEX dimension and coordinate assembly.
fn isAnyShadowFn(func: *const Function, v: Value) bool {
    return isSamplerShadowFn(func, v) or isSamplerCubeShadowFn(func, v) or isSampler2dArrayShadowFn(func, v);
}

/// Whether `v` is the host gather param, tagged
/// `vulcan.gpu.sampler_gather_fn`: the `textureGather` idiom. The GPU emits a
/// TLD4 (bindless gather) instead of a host call. The ABI is
/// `sampler_gather_fn(desc, u, v, comp, out)`, where `comp` (0..3) is a
/// compile-time fconst.
fn isSamplerGatherFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_gather_fn");
}

/// Whether `v` is the host fetch param, tagged
/// `vulcan.gpu.sampler_fetch_fn`: the `texelFetch` idiom. The GPU emits a TLD
/// (bindless texel fetch) instead of a host call. The ABI is
/// `sampler_fetch_fn(desc, x:i32, y:i32, lod:i32, out)`: integer
/// coordinates, an explicit LOD, and no filter.
fn isSamplerFetchFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_fetch_fn");
}

/// Whether `v` is a 2D-array or 3D fetch param (`sampler_fetch_array_fn` or
/// `sampler_fetch_3d_fn`): a `texelFetch` on a layered or volume texture. ABI
/// `fn(desc, x:i32, y:i32, z:i32, lod:i32, out)`. The GPU emits a TLD with
/// the matching dimension (Array2D or 3D) and a 3-register integer
/// coordinate.
fn isSamplerFetch3Fn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_fetch_array_fn") or hasGpuKey(func, v, "sampler_fetch_3d_fn");
}
/// The NAK TLD dimension for a fetch3 param (2D-array or 3D). The coordinate
/// order also differs. See the emit code.
fn fetch3Dim(func: *const Function, v: Value) u8 {
    return if (hasGpuKey(func, v, "sampler_fetch_array_fn")) encode.TexDim.array_2d else encode.TexDim.dim_3d;
}

/// Whether `v` is a combined-image-sampler descriptor entry param, tagged
/// `vulcan.gpu.sampler_desc`. On the NVIDIA backend it is not a memory
/// pointer: its constant-bank slot holds the bindless texture handle
/// (tic | tsc<<20) the dispatch side binds, loaded with a single LDC and fed
/// to TEX.
fn isSamplerDesc(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "sampler_desc");
}

/// A `vulcan.gpu` integer attribute named `key` attached to value `v` (a
/// graphics attribute slot). Returns null if absent.
fn attrTag(func: *const Function, v: Value, key: []const u8) ?u16 {
    var it = func.attributesOf(.{ .value = v });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, key)) {
            return switch (c.value) {
                .int => |n| @intCast(n),
                else => null,
            };
        },
        else => {},
    };
    return null;
}

fn returnsValue(func: *const Function) bool {
    for (0..func.blockCount()) |bi| {
        if (func.terminator(@fromBackingInt(@intCast(bi)))) |t| switch (t) {
            .ret => |r| if (r.count != 0) return true,
            else => {},
        };
    }
    return false;
}

/// Per-function texture-sample lowering state for the NVIDIA backend. This
/// maps the SPIR-V image-sample idiom (a stack alloca written by a
/// host-sampler call and reloaded component by component) onto a TEX result
/// register block.
const TexLowering = struct {
    allocator: std.mem.Allocator,
    /// Maps an alloca Value (the sampler out-pointer) to the base of its
    /// 4-register RGBA block.
    out_base: std.AutoHashMapUnmanaged(Value, u8) = .empty,
    /// Maps an element-pointer value (the alloca itself or `alloca + c*4`) to
    /// its out alloca and component index. A reload `load` of one of these
    /// resolves to out_base+component.
    elem: std.AutoHashMapUnmanaged(Value, Elem) = .empty,
    /// Maps a `call_indirect` Inst that is a sampler call to its out alloca,
    /// u, v, and handle.
    calls: std.AutoHashMapUnmanaged(u32, Call) = .empty,

    const Elem = struct { alloca: Value, comp: u8 };
    // `coord` is a reserved consecutive register pair (coord, coord+1) the
    // TEX reads u and v from. It is reserved above the allocator's
    // watermark, not the fixed R0/R1 scratch. When a shader has both a
    // texture and other low-register-pressure features (for example,
    // derivatives), the linear-scan allocator can legitimately assign live
    // SSA values to R0/R1, and moving u/v into R0/R1 for the TEX would
    // clobber them mid-shader.
    // `w`/`dim`: a vec3 sampler (cube or 3D) threads a third coordinate (w)
    // and a non-2D TEX dimension. The reserved coordinate group is then a
    // triple (coord, coord+1, coord+2). `w` is undefined for 2D.
    // `scratch`: the base of a reserved 12-register block the cube lowering
    // uses for the branchless major-axis math (direction to face plus face
    // u, v). This is 0 for non-cube calls, which need no scratch.
    // `gather_comp`, when non-null, marks a `textureGather` call: emit a
    // TLD4 that fetches this component (0..3) of the 4-texel footprint
    // instead of a filtered TEX. Null means an ordinary sample.
    // `is_fetch` marks a `texelFetch` call: emit a TLD (integer coordinates
    // plus explicit LOD) into a quad coordinate group (x, y, handle, lod)
    // instead of a filtered TEX.
    // `is_shadow` marks a `sampler2DShadow` depth-compare sample
    // (OpImageSampleDref): emit a TEX with z_cmpr (encode.texShadow) that
    // returns a scalar into the call's SSA result register, not a 4-register
    // out block, since there is no out pointer. `dref` is the compare
    // reference, packed into src1 right after the handle (src1 = [handle,
    // dref]). The coordinate group is a quad (u, v, handle-copy, dref).
    // `explicit_lod` marks a 2D sample whose LOD is explicit: textureLod, or
    // any sample in a vertex shader, since a vertex shader has no
    // derivatives, so its `texture2D` lowered to explicit LOD-0. Emit a
    // TEX.LL (encode.texLod) that reads the LOD from the (handle, lod) pair
    // at coord+2, instead of the auto-LOD TEX. The auto-LOD TEX needs quad
    // derivatives, which are undefined in a vertex shader and give the
    // wrong level for textureLod. Implicit 2D samples carry the LOD
    // sentinel (-1e30) and keep the auto-LOD TEX.
    const Call = struct { out: Value, u: Value, v: Value, w: Value, lod: Value, handle: Value, coord: u8, dim: u8, scratch: u8 = 0, gather_comp: ?u8 = null, is_fetch: bool = false, is_shadow: bool = false, explicit_lod: bool = false, dref: Value = undefined };
    const cube_scratch_regs: u8 = 12;

    fn init(allocator: std.mem.Allocator) TexLowering {
        return .{ .allocator = allocator };
    }
    fn deinit(self: *TexLowering) void {
        self.out_base.deinit(self.allocator);
        self.elem.deinit(self.allocator);
        self.calls.deinit(self.allocator);
    }

    /// Whether any sampler call was found (this function textures).
    fn any(self: *const TexLowering) bool {
        return self.calls.count() > 0;
    }

    /// Scan the function for sampler `call_indirect`s whose target is tagged
    /// `sampler_fn`. Allocate a 4-register RGBA block per out-pointer alloca,
    /// above `max_reg`, and record the element-pointer values and components
    /// so the reload loads resolve.
    fn scan(self: *TexLowering, func: *const Function, max_reg: *u8, stage: Stage) Error!void {
        const nblocks = func.blockCount();
        // Map each iconst result value to its integer, so a texture
        // element-pointer's static byte offset (`alloca + iconst`) can be
        // recovered without a value-to-def index, since the IR exposes no
        // such lookup.
        var iconst_of = std.AutoHashMapUnmanaged(Value, i64){};
        defer iconst_of.deinit(self.allocator);
        // The gather component reaches isel as an `fconst` call argument,
        // since the reader synthesizes `fconst(comp)`. Map fconst results to
        // their value so a gather call can recover its component.
        var fconst_of = std.AutoHashMapUnmanaged(Value, f64){};
        defer fconst_of.deinit(self.allocator);
        for (0..nblocks) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            for (func.blockInsts(block)) |inst| {
                if (func.opcode(inst) == .iconst) {
                    if (func.instResult(inst)) |r| try iconst_of.put(self.allocator, r, func.opcode(inst).iconst);
                } else if (func.opcode(inst) == .fconst) {
                    if (func.instResult(inst)) |r| try fconst_of.put(self.allocator, r, func.opcode(inst).fconst);
                }
            }
        }
        for (0..nblocks) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            for (func.blockInsts(block)) |inst| {
                if (func.opcode(inst) != .call_indirect) continue;
                const c = func.opcode(inst).call_indirect;
                const is_2d = isSamplerFn(func, c.target);
                const is_vec3 = isSamplerVec3Fn(func, c.target);
                const is_gather = isSamplerGatherFn(func, c.target);
                const is_fetch = isSamplerFetchFn(func, c.target);
                const is_fetch3 = isSamplerFetch3Fn(func, c.target);
                const is_cube_shadow = isSamplerCubeShadowFn(func, c.target);
                const is_array_shadow = isSampler2dArrayShadowFn(func, c.target);
                const is_shadow = isSamplerShadowFn(func, c.target) or is_cube_shadow or is_array_shadow;
                if (!is_2d and !is_vec3 and !is_gather and !is_fetch and !is_fetch3 and !is_shadow) continue;
                const args = func.valueList(c.args);
                // Depth-compare samples (OpImageSampleDref) have no out
                // pointer. The call returns a scalar directly into its
                // allocator-assigned result register, and the dref is the
                // last arg, packed into src1 right after the handle (z_cmpr
                // reads it from handle_reg+1). The three variants differ in
                // coordinate assembly:
                //   sampler2DShadow:      {desc, u, v, lod, dref} becomes a
                //                         coordinate quad (u, v, handle, dref).
                //   samplerCubeShadow:    {desc, x, y, z, lod, dref} becomes
                //                         atlas major-axis math (reusing the
                //                         samplerCube lowering) into a
                //                         coordinate quad (u', v, handle,
                //                         dref) plus a 12-register scratch
                //                         block. The emitted TEX is 2D over
                //                         the 6-face atlas.
                //   sampler2DArrayShadow: {desc, u, v, layer, lod, dref}
                //                         becomes a native TWO_D_ARRAY: a
                //                         4-aligned coordinate group (layer,
                //                         u, v) (a 3-register coordinate
                //                         faults Xid 13 if only 2-aligned)
                //                         plus a (handle, dref) pair at
                //                         coord+4/coord+5.
                if (is_shadow) {
                    if (is_cube_shadow) {
                        if (args.len != 6) return error.Unsupported;
                        // The emitted TEX is 2D over the 6-face atlas: it
                        // reads a 2-register coordinate pair (u', v) at
                        // `coord`, and a 2-register [handle, dref] pair at
                        // coord+2. Both are power-of-2-sized vector
                        // operands, so `coord` must be even-aligned. An odd
                        // base faults the SM with Xid 13, "Misaligned
                        // Register". The 2D shadow path only survived this
                        // because its watermark happened to land coord
                        // even. alignForward to 2 keeps coord and coord+2
                        // even.
                        var coord: u8 = @intCast(@as(u32, max_reg.*) + 1);
                        coord = std.mem.alignForward(u8, coord, 2);
                        if (@as(u32, coord) + 4 - 1 >= encode.RZ) return error.Unsupported;
                        max_reg.* = coord + 3;
                        const scratch: u8 = @intCast(@as(u32, max_reg.*) + 1);
                        if (@as(u32, scratch) + cube_scratch_regs - 1 >= encode.RZ) return error.Unsupported;
                        max_reg.* = scratch + cube_scratch_regs - 1;
                        try self.calls.put(self.allocator, @backingInt(inst), .{
                            .out = args[0], // unused for shadow (no out block); kept non-undefined
                            .u = args[1], // x
                            .v = args[2], // y
                            .w = args[3], // z
                            .lod = args[4],
                            .handle = args[0],
                            .coord = coord,
                            .dim = encode.TexDim.cube,
                            .scratch = scratch,
                            .is_shadow = true,
                            .dref = args[5],
                        });
                    } else if (is_array_shadow) {
                        if (args.len != 6) return error.Unsupported;
                        var coord: u8 = @intCast(@as(u32, max_reg.*) + 1);
                        coord = std.mem.alignForward(u8, coord, 4);
                        if (@as(u32, coord) + 6 - 1 >= encode.RZ) return error.Unsupported;
                        max_reg.* = coord + 5;
                        try self.calls.put(self.allocator, @backingInt(inst), .{
                            .out = args[0],
                            .u = args[1],
                            .v = args[2],
                            .w = args[3], // layer
                            .lod = args[4],
                            .handle = args[0],
                            .coord = coord,
                            .dim = encode.TexDim.array_2d,
                            .is_shadow = true,
                            .dref = args[5],
                        });
                    } else {
                        if (args.len != 5) return error.Unsupported;
                        // sampler2DShadow emits a 2D TEX reading a
                        // 2-register coordinate pair (u, v) at `coord`,
                        // plus a 2-register [handle, dref] pair at coord+2.
                        // Even-align `coord` so both power-of-2 vector
                        // operands are aligned. An odd base faults with
                        // Xid 13, "Misaligned Register". This path
                        // previously survived only when the watermark
                        // happened to leave coord even.
                        var coord: u8 = @intCast(@as(u32, max_reg.*) + 1);
                        coord = std.mem.alignForward(u8, coord, 2);
                        if (@as(u32, coord) + 4 - 1 >= encode.RZ) return error.Unsupported;
                        max_reg.* = coord + 3;
                        try self.calls.put(self.allocator, @backingInt(inst), .{
                            .out = args[0],
                            .u = args[1],
                            .v = args[2],
                            .w = args[1],
                            .lod = args[3],
                            .handle = args[0],
                            .coord = coord,
                            .dim = encode.TexDim.dim_2d,
                            .is_shadow = true,
                            .dref = args[4],
                        });
                    }
                    continue;
                }
                // 2D: {desc, u, v, lod, out}. Cube/3D: {desc, u, v, w, lod,
                // out}. Gather: {desc, u, v, comp, out}. Fetch: {desc, x, y,
                // lod, out}. Fetch3 (array/3D): {desc, x, y, z, lod, out}.
                if (is_2d and args.len != 5) return error.Unsupported;
                if (is_vec3 and args.len != 6) return error.Unsupported;
                if (is_gather and args.len != 5) return error.Unsupported;
                if (is_fetch and args.len != 5) return error.Unsupported;
                if (is_fetch3 and args.len != 6) return error.Unsupported;
                const has_w = is_vec3 or is_fetch3; // a 3-register coordinate (u,v,w / x,y,z)
                const out = if (has_w) args[5] else args[4];
                // A gather's comp is the fconst at args[3], rounded to a
                // 0..3 channel index.
                const gather_comp: ?u8 = if (is_gather) blk: {
                    const cf = fconst_of.get(args[3]) orelse return error.Unsupported;
                    const ci: i64 = @intFromFloat(@round(cf));
                    break :blk @intCast(std.math.clamp(ci, 0, 3));
                } else null;
                // A vertex-stage 2D sample with an explicit LOD: the lod arg
                // (args[3]) is a real value, not the implicit sentinel
                // (-1e30). A vertex shader has no derivatives, so it must
                // emit a TEX.LL over a quad coordinate (u, v, handle, lod)
                // rather than the auto-LOD TEX, which is undefined with no
                // quad neighbours. This is scoped to the vertex stage: a
                // fragment shader keeps the auto-LOD TEX for both implicit
                // sampling and textureLod, the pre-existing behavior, so the
                // deferred fragment-textureLod-level bug stays deferred. The
                // extra 2 coordinate registers per sample would otherwise
                // overflow a heavy fragment shader's register budget (the
                // glmark2 desktop blur shader has many taps) and fail the
                // compile.
                const is_explicit_2d = is_2d and !is_gather and stage == .vertex and blk: {
                    const lc = fconst_of.get(args[3]);
                    break :blk (lc == null) or (lc.? > -1.0e29);
                };
                // Allocate the 4-register RGBA result block above the
                // watermark, quad aligned. An odd base faults the SM with Xid 13,
                // "Misaligned Register". One block per sampler call.
                const base32 = std.mem.alignForward(u32, @as(u32, max_reg.*) + 1, 4);
                if (base32 + 3 >= encode.RZ) return error.Unsupported;
                const base: u8 = @intCast(base32);
                max_reg.* = base + 3;
                // A dedicated, reserved coordinate group for this TEX, never
                // the fixed R0/R1, which the allocator may have given to
                // live values. 2D uses a pair, 3D uses a triple. A cube
                // samples the atlas as 2D with an explicit LOD: it needs
                // coord, coord+1 = u', v, plus a consecutive (handle, lod)
                // pair at coord+2, coord+3 (NAK packs the explicit LOD as
                // src1[1], that is, handle_reg + 1), so it reserves a quad.
                const is_cube_call = is_vec3 and samplerVec3Dim(func, c.target) == encode.TexDim.cube;
                // A 2D fetch reserves a quad like the cube: coord, coord+1 =
                // x, y (integer), plus a consecutive (handle, lod) pair at
                // coord+2, coord+3 (the explicit LOD, Lod mode). A fetch3
                // (array/3D) reserves 6: three integer coordinates at
                // coord..coord+2 (4-aligned), a padding register at
                // coord+3, and the (handle, lod) pair at coord+4/coord+5.
                // That pair must be even-aligned, since it is a 2-register
                // Lod operand. coord is 4-aligned, so coord+4 is even
                // (coord+3 is odd).
                // An explicit-LOD 2D sample reserves a quad like the cube or
                // fetch: u, v at coord/coord+1, and the (handle, lod) pair
                // at coord+2/coord+3 (NAK packs the explicit LOD as src1[1]).
                const ncoord: u8 = if (is_fetch3) 6 else if (is_cube_call or is_fetch or is_explicit_2d) 4 else if (is_vec3) 3 else 2;
                // A genuine 3D TEX (dim_3d) reads a 3-register coordinate.
                // NAK allocates a 3-component tex-coordinate vector
                // 4-register-aligned (alloc_ssa_vec rounds the count up to a
                // power of two), and the hardware faults with Xid 13,
                // "Misaligned Register", if that base is only 2-aligned. 2D
                // (a coordinate pair) and the cube path (its final emitted
                // TEX is 2D) need only even alignment. A 3D or array fetch
                // also has a 3-register coordinate, so 4-align it too.
                const is_3d_sample = is_vec3 and !is_cube_call;
                var coord: u8 = @intCast(@as(u32, max_reg.*) + 1);
                if (is_3d_sample or is_fetch3) coord = std.mem.alignForward(u8, coord, 4);
                // The explicit-2D (handle, lod) pair at coord+2 is a
                // 2-register Lod operand: coord must be even so coord+2 is
                // even. An odd base faults with Xid 13, "Misaligned
                // Register".
                if (!is_3d_sample and !is_fetch3) coord = std.mem.alignForward(u8, coord, 2);
                if (@as(u32, coord) + ncoord - 1 >= encode.RZ) return error.Unsupported;
                max_reg.* = coord + ncoord - 1;
                const dim = if (is_vec3) samplerVec3Dim(func, c.target) else if (is_fetch3) fetch3Dim(func, c.target) else encode.TexDim.dim_2d;
                // Cube samples lower to major-axis math plus a 3D TEX.
                // Reserve a scratch block for it.
                var scratch: u8 = 0;
                if (dim == encode.TexDim.cube) {
                    scratch = @intCast(@as(u32, max_reg.*) + 1);
                    if (@as(u32, scratch) + cube_scratch_regs - 1 >= encode.RZ) return error.Unsupported;
                    max_reg.* = scratch + cube_scratch_regs - 1;
                }
                try self.out_base.put(self.allocator, out, base);
                try self.calls.put(self.allocator, @backingInt(inst), .{
                    .out = out,
                    .u = args[1],
                    .v = args[2],
                    .w = if (has_w) args[3] else args[1],
                    .lod = if (has_w) args[4] else args[3], // {desc,u,v,[w,]lod,out}
                    .handle = args[0],
                    .coord = coord,
                    .dim = dim,
                    .scratch = scratch,
                    .gather_comp = gather_comp,
                    .is_fetch = is_fetch or is_fetch3,
                    .explicit_lod = is_explicit_2d,
                });
                // Component 0 is the alloca itself.
                try self.elem.put(self.allocator, out, .{ .alloca = out, .comp = 0 });
            }
        }
        // A second pass records `alloca + c*4` element pointers as
        // components. The lowering builds these as
        // `arith add(out_ptr, iconst c*4)`. Match that shape.
        for (0..nblocks) |bi| {
            const block: Block = @fromBackingInt(@intCast(bi));
            for (func.blockInsts(block)) |inst| {
                if (func.opcode(inst) != .arith) continue;
                const a = func.opcode(inst).arith;
                if (a.op != .add) continue;
                if (!self.out_base.contains(a.lhs)) continue; // base must be a tex alloca
                const off = iconst_of.get(a.rhs) orelse continue;
                const result = func.instResult(inst) orelse continue;
                try self.elem.put(self.allocator, result, .{ .alloca = a.lhs, .comp = @intCast(@divTrunc(off, 4)) });
            }
        }
    }

    /// The (out alloca, component) a `load`'s pointer resolves to, if it is a
    /// reload of a sampled-texture result. Returns null for an ordinary
    /// memory load.
    fn loadComp(self: *const TexLowering, ptr: Value) ?Elem {
        return self.elem.get(ptr);
    }
};

/// Per-function screen-space-derivative lowering for the NVIDIA backend. The
/// SPIR-V frontend lowers OpDPdx/OpDPdy/OpFwidth of a varying scalar to a
/// load of a synthesized `grad_buf[index]`, a per-(varying-slot, axis)
/// gradient the software rasterizer fills. The GPU has no host gradient
/// buffer. The warp shades 2x2 pixel quads whose four lanes are co-resident,
/// so a derivative is computed natively by shuffling the varying from the
/// quad neighbour and differencing (NAK's nir_op_fddx/fddy, which is
/// SHFL.BFLY plus FSWZADD). This pass recognizes each grad_buf load,
/// recovers which varying attribute slot and axis it is from the ordered
/// `grad_slot` func attrs the frontend emitted, and records it, so lowerInst
/// emits IPA(slot) plus SHFL plus FSWZADD into the load's result register
/// instead of LDG.
const DerivLowering = struct {
    allocator: std.mem.Allocator,
    /// The grad_buf pointer entry param, tagged `vulcan.gpu.grad_buf`, or
    /// null if the function takes no derivatives. It is not a real memory
    /// buffer on the GPU, so the prologue must not load a constant-bank slot
    /// for it.
    grad_buf: ?Value = null,
    /// Per buffer index, the attribute byte slot and axis of the varying
    /// derivative, recovered from the `grad_slot` func attrs in append
    /// (index) order.
    descs: std.ArrayList(Desc) = .empty,
    /// Maps a pointer value that addresses `grad_buf[index]`, the grad_buf
    /// param itself for index 0, or `add(grad_buf, iconst index*4)`, to its
    /// buffer index. The address arithmetic for these is a tag carrier and
    /// is never emitted.
    grad_ptr: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    /// Maps a `load` result value of a grad pointer to its slot and axis,
    /// plus the two scratch registers (the IPA'd varying, and the SHFL'd
    /// neighbour) the derivation uses.
    loads: std.AutoHashMapUnmanaged(Value, Load) = .empty,
    /// Maps a fragment varying attribute byte-slot to the register the
    /// prologue IPA'd it into. The derivative SHFLs this prologue value,
    /// which has long since landed in every lane, rather than doing a body
    /// re-IPA. A cross-lane SHFL cannot scoreboard-wait on a per-lane basis.
    prologue_reg: std.AutoHashMapUnmanaged(u16, u8) = .empty,

    const Desc = struct { slot: u16, axis: u1 }; // axis: 0 = x (dFdx), 1 = y (dFdy)
    const Load = struct { slot: u16, axis: u1, varying_reg: u8, shfl_reg: u8 };

    fn init(allocator: std.mem.Allocator) DerivLowering {
        return .{ .allocator = allocator };
    }
    fn deinit(self: *DerivLowering) void {
        self.descs.deinit(self.allocator);
        self.grad_ptr.deinit(self.allocator);
        self.loads.deinit(self.allocator);
        self.prologue_reg.deinit(self.allocator);
    }

    fn any(self: *const DerivLowering) bool {
        return self.grad_buf != null;
    }

    /// Find the grad_buf param and the slot/axis descriptor table, map each
    /// grad_buf load to its derivative, and reserve two scratch registers
    /// per load.
    fn scan(self: *DerivLowering, func: *const Function, max_reg: *u8) Error!void {
        // The grad_buf entry param (tagged on the entry block's parameters).
        for (func.blockParams(@fromBackingInt(@intCast(0)))) |p| {
            if (hasGpuKey(func, p, "grad_buf")) {
                self.grad_buf = p;
                break;
            }
        }
        if (self.grad_buf == null) return; // no derivatives in this function

        // The slot and axis per buffer index, in the order the frontend
        // appended the `grad_slot` func attrs (one per index), packed as
        // (slot << 1 | axis).
        var it = func.attributesOf(.func);
        while (it.next()) |attr| switch (attr) {
            .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, "grad_slot")) {
                const packed_val: i64 = switch (c.value) {
                    .int => |n| n,
                    else => return error.Unsupported,
                };
                try self.descs.append(self.allocator, .{
                    .slot = @intCast(@as(u64, @bitCast(packed_val)) >> 1),
                    .axis = @intCast(@as(u64, @bitCast(packed_val)) & 1),
                });
            },
            else => {},
        };

        const nblocks = func.blockCount();
        // Recover iconst values so a grad-pointer
        // `add(grad_buf, iconst index*4)` can be decoded to its buffer
        // index. This mirrors TexLowering's iconst table.
        var iconst_of = std.AutoHashMapUnmanaged(Value, i64){};
        defer iconst_of.deinit(self.allocator);
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (func.opcode(inst) == .iconst) {
                    if (func.instResult(inst)) |r| try iconst_of.put(self.allocator, r, func.opcode(inst).iconst);
                }
            }
        }
        // The grad_buf param itself addresses index 0.
        try self.grad_ptr.put(self.allocator, self.grad_buf.?, 0);
        // `add(grad_buf, iconst k)` addresses index k/4.
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (func.opcode(inst) != .arith) continue;
                const a = func.opcode(inst).arith;
                if (a.op != .add or a.lhs != self.grad_buf.?) continue;
                const off = iconst_of.get(a.rhs) orelse continue;
                const result = func.instResult(inst) orelse continue;
                try self.grad_ptr.put(self.allocator, result, @intCast(@divTrunc(off, 4)));
            }
        }
        // Each grad_buf load maps to its slot, axis, and two reserved scratch registers.
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (func.opcode(inst) != .load) continue;
                const l = func.opcode(inst).load;
                const index = self.grad_ptr.get(l.ptr) orelse continue;
                if (index >= self.descs.items.len) return error.Unsupported;
                const result = func.instResult(inst) orelse continue;
                const varying_reg: u8 = @intCast(@as(u32, max_reg.*) + 1);
                const shfl_reg: u8 = varying_reg + 1;
                if (@as(u32, shfl_reg) >= encode.RZ) return error.Unsupported;
                max_reg.* = shfl_reg;
                const d = self.descs.items[index];
                try self.loads.put(self.allocator, result, .{
                    .slot = d.slot,
                    .axis = d.axis,
                    .varying_reg = varying_reg,
                    .shfl_reg = shfl_reg,
                });
            }
        }
    }
};

/// Whether `v` is the synthesized host-math function-pointer entry param the
/// transcendental lowering appends, tagged `vulcan.gpu.math_fn`. The NVIDIA
/// backend ignores it: the special-function unit (MUFU) evaluates pow, exp,
/// log, sin, and cos natively, so the param gets no constant-bank slot, and
/// the math `call_indirect` through it lowers to MUFU.
fn isMathFn(func: *const Function, v: Value) bool {
    return hasGpuKey(func, v, "math_fn");
}

// The host-math op selector codes the SPIR-V transcendental lowering passes
// as the math_fn call's first argument (mirrors lower.zig MATH_*). The
// backend dispatches these to the MUFU special-function unit.
const MATH_POW: i64 = 0;
const MATH_EXP: i64 = 1;
const MATH_LOG: i64 = 2;
const MATH_EXP2: i64 = 3;
const MATH_LOG2: i64 = 4;
const MATH_SIN: i64 = 5;
const MATH_COS: i64 = 6;

/// Per-function host-math lowering state for the NVIDIA backend. This maps
/// each math_fn `call_indirect(op, a, b)` to its op code and scratch
/// register, so lowerInst emits the native MUFU sequence. pow, exp, and log
/// need a free scratch register for the intermediate value (MUFU.LG2, then
/// FMUL, then MUFU.EX2). The unary ops (exp2, log2, sin, cos) need none.
const MathLowering = struct {
    allocator: std.mem.Allocator,
    /// Maps a math_fn `call_indirect` Inst to the op code it carries plus a
    /// reserved scratch register.
    calls: std.AutoHashMapUnmanaged(u32, Call) = .empty,

    const Call = struct { op: i64, scratch: u8 };

    fn init(allocator: std.mem.Allocator) MathLowering {
        return .{ .allocator = allocator };
    }
    fn deinit(self: *MathLowering) void {
        self.calls.deinit(self.allocator);
    }

    /// Find every math_fn `call_indirect`, decode its op-code constant, the
    /// first arg, and reserve one scratch register per call for the
    /// intermediate value.
    fn scan(self: *MathLowering, func: *const Function, max_reg: *u8) Error!void {
        const nblocks = func.blockCount();
        // Recover iconst values so a call's op-code argument can be decoded.
        var iconst_of = std.AutoHashMapUnmanaged(Value, i64){};
        defer iconst_of.deinit(self.allocator);
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (func.opcode(inst) == .iconst) {
                    if (func.instResult(inst)) |r| try iconst_of.put(self.allocator, r, func.opcode(inst).iconst);
                }
            }
        }
        for (0..nblocks) |bi| {
            for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
                if (func.opcode(inst) != .call_indirect) continue;
                const c = func.opcode(inst).call_indirect;
                if (!isMathFn(func, c.target)) continue;
                const args = func.valueList(c.args);
                if (args.len != 3) return error.Unsupported; // {op, a, b}
                const op = iconst_of.get(args[0]) orelse return error.Unsupported;
                const scratch: u8 = @intCast(@as(u32, max_reg.*) + 1);
                if (@as(u32, scratch) >= encode.RZ) return error.Unsupported;
                max_reg.* = scratch;
                try self.calls.put(self.allocator, @backingInt(inst), .{ .op = op, .scratch = scratch });
            }
        }
    }
};

/// Emit the samplerCube atlas major-axis lowering shared by the non-shadow
/// `samplerCube` sample and the `samplerCubeShadow` depth-compare sample.
/// From the direction (x = call.u, y = call.v, z = call.w), it computes the
/// GL cube (face, within-face u, v) branchlessly: the largest absolute
/// component picks the axis, and its sign picks the face. It writes the
/// 6-face-atlas coordinate u' = (face + u)/6 into `call.coord`, and v into
/// `call.coord + 1`. This is a 2D sample of the 6-face-wide atlas at column
/// [face/6, (face+1)/6). It uses the reserved 12-register scratch block
/// `call.scratch`. The caller then places the src1 operands (handle plus lod
/// for a plain sample, or handle plus dref for the z_cmpr shadow) and emits
/// the 2D TEX.
fn emitCubeAtlasUv(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), loc: *std.AutoHashMapUnmanaged(Value, Loc), call: TexLowering.Call) Error!void {
    const x = gprOf(loc.*, call.u);
    const y = gprOf(loc.*, call.v);
    const z = gprOf(loc.*, call.w);
    const s = call.scratch;
    const F = struct {
        fn base(comptime face: comptime_int) u32 {
            return @bitCast(@as(f32, @as(f32, face) / 6.0));
        }
    }.base;
    const f_half: u32 = @bitCast(@as(f32, 0.5));
    const f_sixth: u32 = @bitCast(@as(f32, 1.0 / 6.0));
    // |x|, |y|, |z| go into s+1, s+3, s+5. Sign predicates P0/P1/P2 = (comp >= 0).
    try code.append(allocator, encode.fsub(s + 0, encode.RZ, x, .{})); // -x
    try code.append(allocator, encode.fsetp(0, x, encode.RZ, .ge, .{})); // P0 = x>=0
    try code.append(allocator, encode.sel(s + 1, x, s + 0, 0, .{})); // |x|
    try code.append(allocator, encode.fsub(s + 2, encode.RZ, y, .{}));
    try code.append(allocator, encode.fsetp(1, y, encode.RZ, .ge, .{})); // P1 = y>=0
    try code.append(allocator, encode.sel(s + 3, y, s + 2, 1, .{})); // |y|
    try code.append(allocator, encode.fsub(s + 4, encode.RZ, z, .{}));
    try code.append(allocator, encode.fsetp(2, z, encode.RZ, .ge, .{})); // P2 = z>=0
    try code.append(allocator, encode.sel(s + 5, z, s + 4, 2, .{})); // |z|
    // P3 = |x|>=|y|. maxxy = P3 ? |x| : |y|. P4 = maxxy >= |z|.
    try code.append(allocator, encode.fsetp(3, s + 1, s + 3, .ge, .{}));
    try code.append(allocator, encode.sel(s + 6, s + 1, s + 3, 3, .{})); // max(|x|,|y|)
    try code.append(allocator, encode.fsetp(4, s + 6, s + 5, .ge, .{})); // P4 = xy wins vs z
    // faceBase = face/6, picked by sign then major axis.
    try code.append(allocator, encode.movImm(s + 7, F(0), .{}));
    try code.append(allocator, encode.movImm(s + 8, F(1), .{}));
    try code.append(allocator, encode.sel(s + 7, s + 7, s + 8, 0, .{})); // baseX
    try code.append(allocator, encode.movImm(s + 8, F(2), .{}));
    try code.append(allocator, encode.movImm(s + 9, F(3), .{}));
    try code.append(allocator, encode.sel(s + 8, s + 8, s + 9, 1, .{})); // baseY
    try code.append(allocator, encode.movImm(s + 9, F(4), .{}));
    try code.append(allocator, encode.movImm(s + 10, F(5), .{}));
    try code.append(allocator, encode.sel(s + 9, s + 9, s + 10, 2, .{})); // baseZ
    try code.append(allocator, encode.sel(s + 7, s + 7, s + 8, 3, .{})); // baseXY
    try code.append(allocator, encode.sel(s + 7, s + 7, s + 9, 4, .{})); // faceBase -> s+7
    // Within-face u, v (GL convention, matching software cubeFaceUv): ma is
    // the winning absolute axis value. sc/tc are the two other coordinates
    // (signed per face). u=(sc/ma+1)/2, v=(tc/ma+1)/2. negx/negy/negz are
    // still live in s+0/s+2/s+4 from the abs step above.
    try code.append(allocator, encode.sel(s + 8, s + 6, s + 5, 4, .{})); // ma = P4? maxxy : |z|
    try code.append(allocator, encode.sel(s + 9, s + 4, z, 0, .{})); // scX = P0? -z : z
    try code.append(allocator, encode.sel(s + 10, x, s + 0, 2, .{})); // scZ = P2? x : -x
    try code.append(allocator, encode.sel(s + 9, s + 9, x, 3, .{})); // scXY = P3? scX : x
    try code.append(allocator, encode.sel(s + 9, s + 9, s + 10, 4, .{})); // sc -> s+9
    try code.append(allocator, encode.sel(s + 10, z, s + 4, 1, .{})); // tcY = P1? z : -z
    try code.append(allocator, encode.sel(s + 10, s + 2, s + 10, 3, .{})); // tcXY = P3? -y : tcY
    try code.append(allocator, encode.sel(s + 10, s + 10, s + 2, 4, .{})); // tc -> s+10
    try code.append(allocator, encode.mufu(s + 11, s + 8, .rcp, .{})); // 1/ma
    try code.append(allocator, encode.movImm(s + 1, f_half, .{})); // 0.5
    try code.append(allocator, encode.movImm(s + 2, f_sixth, .{})); // 1/6
    // u_within = sc/ma*0.5 + 0.5. Then u' = u_within*(1/6) + faceBase.
    try code.append(allocator, encode.fmul(s + 3, s + 9, s + 11, .{})); // sc/ma
    try code.append(allocator, encode.ffma(s + 9, s + 3, s + 1, s + 1, .{})); // u_within
    // Clamp u_within to [half_texel, 1-half_texel], where half_texel =
    // 0.5/face_w, from CB0. This keeps a linear tap near a face edge inside
    // this face's atlas column (a per-face clamp-to-edge), instead of
    // bleeding into the neighbour. Reuses P0/P1, since the sign predicates
    // are dead here.
    try code.append(allocator, encode.ldc(s + 3, encode.graphics_const_bank, encode.cube_halftexel_cb, .{})); // half_texel (root table 1)
    try code.append(allocator, encode.fsetp(0, s + 9, s + 3, .ge, .{})); // u_within >= ht
    try code.append(allocator, encode.sel(s + 9, s + 9, s + 3, 0, .{})); // max(u_within, ht)
    try code.append(allocator, encode.movImm(s + 4, @bitCast(@as(f32, 1.0)), .{}));
    try code.append(allocator, encode.fsub(s + 4, s + 4, s + 3, .{})); // 1 - ht
    try code.append(allocator, encode.fsetp(1, s + 9, s + 4, .le, .{})); // u_within <= 1-ht
    try code.append(allocator, encode.sel(s + 9, s + 9, s + 4, 1, .{})); // min(.., 1-ht)
    try code.append(allocator, encode.ffma(call.coord, s + 9, s + 2, s + 7, .{})); // u'
    // v = tc/ma*0.5 + 0.5.
    try code.append(allocator, encode.fmul(s + 3, s + 10, s + 11, .{})); // tc/ma
    try code.append(allocator, encode.ffma(call.coord + 1, s + 3, s + 1, s + 1, .{})); // v
}

fn lowerInst(allocator: std.mem.Allocator, func: *const Function, stage: Stage, loc: *std.AutoHashMapUnmanaged(Value, Loc), code: *std.ArrayList(Inst), tex: *const TexLowering, deriv: *const DerivLowering, math: *const MathLowering, shared: *const gpu.abi.SharedFrame, disp: *const DispFold, fma: *const FmaFold, pred_fold: *const PredicateFold, uniform: *const UniformParams, inst: ir.function.Inst) Error!void {
    switch (func.opcode(inst)) {
        .iconst => |c| {
            // A graphics output-attribute store pointer is a tag-carrier
            // iconst (the slot), never a real value the SASS computes. Skip
            // emitting it.
            const result = func.instResult(inst).?;
            if (attrTag(func, result, "out_attr") != null or attrTag(func, result, "color_out") != null or attrTag(func, result, "frag_depth") != null) return;
            const rd = gprOf(loc.*, result);
            const bits: u64 = @bitCast(c);
            try code.append(allocator, encode.movImm(rd, @truncate(bits), .{}));
            if (isWidePtr(func, result)) try code.append(allocator, encode.movImm(rd + 1, @truncate(bits >> 32), .{}));
        },
        .fconst => |val| {
            const rd = gprOf(loc.*, func.instResult(inst).?);
            const bits: u32 = @bitCast(@as(f32, @floatCast(val)));
            try code.append(allocator, encode.movImm(rd, bits, .{}));
        },
        .arith => |a| {
            const result = func.instResult(inst).?;
            if (pred_fold.combined.contains(result)) return;
            // A texture-result element pointer (`tex_alloca + c*4`) is a tag
            // carrier: the reload load resolves straight to a TEX result
            // register, so the address arithmetic is never emitted.
            if (tex.elem.contains(result)) return;
            // A grad_buf element pointer (`grad_buf + index*4`) is likewise
            // a tag carrier: the load is replaced by the SHFL-quad
            // derivative, so its address arith is never emitted.
            if (deriv.grad_ptr.contains(result)) return;
            // A multiply the add below absorbed emits NOTHING here, and the add emits one
            // FFMA or IMAD that multiplies and adds together. See `FmaFold`.
            if (fma.isFolded(result)) return;
            if (fma.at.get(result)) |m| {
                try code.append(allocator, try fmaInst(loc.*, fma, uniform, gprOf(loc.*, result), m));
                return;
            }
            if (isWidePtr(func, result) and (a.op != .add or !isWidePtr(func, a.lhs))) return error.Unsupported;
            if (isWidePtr(func, result)) {
                // 64-bit pointer add: (dst:dst+1) = (base:base+1) + zext(offset).
                //
                // ONE IMAD.WIDE.U32 DOES ALL OF IT. The unsigned wide multiply-add
                // computes `zext(offset) * 1 + (base:base+1)` as one 64-bit sum, which is
                // exactly what the pair of adds computed: the low half, the carry out of
                // it, and the high half. It replaces an IADD3 with a carry-out predicate
                // plus an IADD3.X that reads it, so it also frees the carry predicate for
                // the whole span the two adds used to hold it.
                //
                // The scale is 1 and not the element size on purpose. Folding the element
                // size in would make the product a FULL 64-bit `index * size`, while the
                // IR says the byte offset is computed in 32 bits and then widened, and the
                // two differ whenever that 32-bit offset would wrap. See the report note
                // on what folding the scale would need.
                const dlo = gprOf(loc.*, result);
                const base = gprOf(loc.*, a.lhs); // pointer pair (lo:hi)
                const offset = gprOf(loc.*, a.rhs); // 32-bit, zero-extended
                try code.append(allocator, encode.imadWideImm(dlo, offset, 1, base, false, .{}));
            } else if (isBool(func, result)) {
                // A boolean-valued bitwise op is a logical predicate combine
                // (`a && b`, `a || b`, `a ^^ b`). The shared lowering emits
                // SPIR-V LogicalAnd/Or/NotEqual as a bool-typed `.binary`
                // bit_and/bit_or/bit_xor. The result lives in a predicate
                // register, since the allocator gives bools predicates, so
                // it combines the operand predicates with PLOP3, not GPR
                // LOP3. The glmark2 light-phong fragment shader hits this: a
                // comparison ANDed or ORed into another bool.
                const pd = predOf(loc.*, result);
                const pa = predOf(loc.*, a.lhs);
                const pb = predOf(loc.*, a.rhs);
                try code.append(allocator, encode.plop3(pd, pa, pb, try lutOf(a.op), .{}));
            } else if (if (a.op == .mul) uniform.regOf(a.rhs) else null) |ur| {
                try code.append(allocator, encode.imadUreg(gprOf(loc.*, result), gprOf(loc.*, a.lhs), ur, encode.RZ, .{}));
            } else if (if (a.op == .mul) uniform.regOf(a.lhs) else null) |ur| {
                try code.append(allocator, encode.imadUreg(gprOf(loc.*, result), gprOf(loc.*, a.rhs), ur, encode.RZ, .{}));
            } else if (a.op == .div and isFloat(func, a.lhs)) {
                // Float divide a/b = a * (1/b): the GPU has no FDIV, so reciprocate b on the
                // multifunction unit (MUFU.RCP), then multiply. `normalize` uses this path for
                // its 1.0/sqrt(dot) reciprocal.
                //
                // THE SCRATCH BELONGS TO THE STAGE. This used R0 for every stage, and a
                // graphics shader publishes its colours and depth out of the low registers
                // while the SMs deliver sysvals into them asynchronously. See `memoryScratch`.
                //
                // MUFU is DECOUPLED on sm_120, so the FMUL below depends on a scoreboard and
                // not on a stall: `isVariableLatency` names it for exactly this reason, and the
                // comment that used to sit here claimed the opposite.
                const rd = gprOf(loc.*, result);
                const ra = gprOf(loc.*, a.lhs);
                const rb = gprOf(loc.*, a.rhs);
                const scratch = memoryScratch(stage).byte;
                try code.append(allocator, encode.mufu(scratch, rb, .rcp, .{}));
                try code.append(allocator, encode.fmul(rd, ra, scratch, .{}));
            } else {
                const rd = gprOf(loc.*, result);
                const ra = gprOf(loc.*, a.lhs);
                const rb = gprOf(loc.*, a.rhs);
                try code.append(allocator, try arith(func, a.op, rd, ra, rb, a.lhs));
            }
        },
        .unary => |u| {
            // Float transcendentals on the multifunction unit. `sqrt`, used
            // by `length` and `normalize`'s sqrt(dot), maps to MUFU.SQRT.
            // `reinterpret` is a bitcast, so it is a register copy. The
            // rounding ops (floor, ceil, trunc) have no direct F32-to-F32
            // instruction here, so they go through F2I, with the matching
            // round mode, then back through I2F. This is exact for any
            // integer-representable value, which covers the GLSL floor(),
            // ceil(), and trunc() the simplex-noise and terrain shaders
            // need. `nearest` is not modeled.
            const rd = gprOf(loc.*, func.instResult(inst).?);
            const rs = gprOf(loc.*, u.value);
            switch (u.op) {
                .sqrt => try code.append(allocator, encode.mufu(rd, rs, .sqrt, .{})),
                .reinterpret => try code.append(allocator, encode.movReg(rd, rs, .{})),
                .floor, .ceil, .trunc => {
                    const mode: encode.F2IRound = switch (u.op) {
                        .floor => .floor,
                        .ceil => .ceil,
                        else => .zero, // trunc
                    };
                    try code.append(allocator, encode.f2iRound(rd, rs, true, mode, .{})); // rd = round(x) as i32
                    try code.append(allocator, encode.i2f(rd, rd, true, .{})); // rd = (f32) that int
                },
                else => return error.Unsupported,
            }
        },
        .load => |l| {
            // A masked load is per-lane predication (see `Load.mask`). This backend predicates
            // with its own guard registers and nothing builds that from an IR mask yet, so refuse
            // rather than read every lane.
            if (l.mask != null) return error.Unsupported;
            const rd = gprOf(loc.*, func.instResult(inst).?);
            // A reload of a sampled-texture result: the four loads of the
            // host-sampler out-pointer resolve to the TEX result block
            // (out_base + component), so the load is a register copy, not
            // an LDG. The TEX's write barrier, set when the sampler call
            // lowered, already gates the read through the scheduler.
            if (tex.loadComp(l.ptr)) |e| {
                const src = tex.out_base.get(e.alloca).? + e.comp;
                try code.append(allocator, encode.movReg(rd, src, .{}));
                return;
            }
            // A grad_buf load: the screen-space derivative of a varying.
            // Interpolate the varying into a scratch register (IPA at its
            // attribute slot), shuffle the varying from the quad neighbour
            // (XOR the lane index with 1 for dFdx/horizontal, 2 for
            // dFdy/vertical), then use FSWZADD to difference them with the
            // correct per-lane sign. The coarse per-quad gradient lands in
            // `rd`. The varying IPA is variable-latency: the scheduler
            // waits for the SHFL, which reads it at srcA, on its scoreboard
            // automatically.
            if (deriv.loads.get(func.instResult(inst).?)) |gl| {
                const scratch = gl.shfl_reg;
                // Source the varying for the quad SHFL with a fresh IPA into
                // a private reserved register. The prologue-reused register
                // is not safe here: the body reuses it for fragment-shader
                // values between the prologue interpolation and this grad
                // load, so by the time the SHFL/FSWZADD read it, `self` is a
                // different, much larger, value than the actual varying. The
                // derivative then comes out saturated. Proven on the GPU: a
                // fresh-IPA SHFL gives the exact 1-pixel-neighbour step and
                // the correct dFdx, while the prologue-reg path gave a
                // 2x-or-more saturated dFdx. A fresh IPA is
                // variable-latency, but the scheduler scoreboards both the
                // IPA and the SHFL (both in isVariableLatency), so the
                // cross-lane read waits until the value has landed in every
                // lane.
                try code.append(allocator, encode.ipa(gl.varying_reg, gl.slot, .{}));
                const vary: u8 = gl.varying_reg;
                const lane_xor: u5 = if (gl.axis == 0) 1 else 2;
                try code.append(allocator, encode.shflBflyQuad(scratch, vary, lane_xor, .{}));
                // dFdx: [SubLeft, SubRight, SubLeft, SubRight], NAK's fddx
                // pattern. dFdy: [SubLeft, SubLeft, SubRight, SubRight],
                // NAK's fddy pattern. This is the raw NAK orientation.
                // prism's nvidia viewport now uses a positive Y scale
                // (setViewport: window_y = (ndc_y+1)/2*h, NDC y=-1 maps to
                // row 0), the same framebuffer Y-origin as the software
                // driver, so the on-screen vertical quad neighbour matches
                // NAK's assumed quad orientation. No sign compensation is
                // needed. The earlier `[SubRight,SubRight,SubLeft,SubLeft]`
                // negation existed only to cancel the old negative-Y-scale
                // flip, and was reverted along with restoring the positive Y
                // scale.
                const ops: [4]encode.SwzOp = if (gl.axis == 0)
                    .{ .sub_left, .sub_right, .sub_left, .sub_right }
                else
                    .{ .sub_left, .sub_left, .sub_right, .sub_right };
                try code.append(allocator, encode.fswzadd(rd, scratch, vary, ops, .{}));
                return;
            }
            // The loaded value's own type decides how many bytes the access
            // moves. Without it every load was a 32-bit one, which over-read a
            // byte or a half word and truncated anything wider.
            const width = try memTypeOf(func, func.instResult(inst).?);
            // A load through a SHARED pointer reads the CTA's shared-memory
            // window, which is a different memory and a different
            // instruction. Its address is a 32-bit offset in ONE register,
            // so there is no pointer pair to read.
            if (isSharedPtr(func, l.ptr)) {
                try code.append(allocator, encode.ldsAt(rd, gprOf(loc.*, l.ptr), disp.offsetOf(inst), width, .{}));
                return;
            }
            // Otherwise this is an ordinary LDG from the 64-bit pointer pair
            // into the result register. This is variable latency: the
            // scoreboard scheduler assigns its write barrier and the wait on
            // each consumer. An address the IR does not prove aligned reads
            // one byte at a time, because a wide access off its own multiple
            // reads the wrong bytes.
            const offset = disp.offsetOf(inst);
            if (globalAccessIsAligned(func, l.ptr, offset, width)) {
                try code.append(allocator, encode.ldgAt(rd, gprOf(loc.*, l.ptr), offset, width, .{}));
            } else {
                try emitGlobalLoadBytes(allocator, code, memoryScratch(stage), rd, gprOf(loc.*, l.ptr), offset, width);
            }
        },
        .store => |st| {
            // A masked store is per-lane predication (see `Store.mask`). This backend predicates
            // with its own guard registers and nothing builds that from an IR mask yet, so refuse
            // rather than write every lane.
            if (st.mask != null) return error.Unsupported;
            // A store whose pointer is tagged with a graphics output
            // attribute goes to that attribute (AST). A fragment color
            // output is moved into the ROP color register (R0..R3), and
            // otherwise it is an ordinary global store.
            if (attrTag(func, st.ptr, "out_attr")) |attr| {
                try code.append(allocator, encode.ast(attr, gprOf(loc.*, st.value), 1, .{}));
            } else if (attrTag(func, st.ptr, "frag_depth") != null) {
                // gl_FragDepth: move the shader-computed depth into the ROP
                // depth-output register, reserved in assignLocsWimmer past all N
                // color targets. The SPH's OMAP_DEPTH makes the ROP read
                // the fragment depth from here instead of the interpolated
                // z value.
                try code.append(allocator, encode.movReg(fragDepthReg(func), gprOf(loc.*, st.value), .{}));
            } else if (attrTag(func, st.ptr, "color_out")) |comp| {
                // The fragment shader's render-target color: the ROP reads
                // target T's RGBA from R[T*4 .. T*4+3] at EXIT, so `comp`
                // (= target*4 + component) moves into R<comp>. R0..R3 (RT0)
                // are always reserved. R4..R[4N-1] (RT1+) are reserved in
                // assignLocsWimmer when the shader is MRT. The register allocator
                // extends every color value's live range to the last color
                // store, so the color values occupy distinct registers that
                // all stay live to EXIT. The source register read here is
                // never reused for another value before its move. The
                // prologue pad already covers the async input-delivery
                // window.
                if (comp < 32) try code.append(allocator, encode.movReg(@intCast(comp), gprOf(loc.*, st.value), .{}));
            } else if (isSharedPtr(func, st.ptr)) {
                // A store through a SHARED pointer writes the CTA's
                // shared-memory window. Its address is a 32-bit offset in ONE
                // register, so there is no pointer pair to read. The STORED
                // VALUE's type decides the width: a 32-bit store of a byte
                // value destroys the three bytes beside it.
                const width = try memTypeOf(func, st.value);
                try code.append(allocator, encode.stsAt(gprOf(loc.*, st.ptr), gprOf(loc.*, st.value), disp.offsetOf(inst), width, .{}));
            } else {
                const width = try memTypeOf(func, st.value);
                const offset = disp.offsetOf(inst);
                if (globalAccessIsAligned(func, st.ptr, offset, width)) {
                    try code.append(allocator, encode.stgAt(gprOf(loc.*, st.ptr), gprOf(loc.*, st.value), offset, width, .{}));
                } else {
                    try emitGlobalStoreBytes(allocator, code, memoryScratch(stage), gprOf(loc.*, st.value), gprOf(loc.*, st.ptr), offset, width);
                }
            }
        },
        .prefetch => {}, // a hint; this GPU target has no CPU-style prefetch, so it is dropped
        .arith_imm => |a| {
            const result = func.instResult(inst).?;
            // An address whose constant moved into the load or store that read it. The
            // sum has no reader left, so computing it would waste an instruction and a
            // register. See `foldAddressDisplacements`.
            if (disp.isDead(inst)) return;
            // A constant-scale multiply that a fused multiply-add absorbed. The add reads
            // the same constant out of the FFMA or IMAD immediate field. See `FmaFold`.
            if (fma.isFolded(result)) return;
            if (isWidePtr(func, result) and (a.op != .add or !isWidePtr(func, a.lhs))) return error.Unsupported;
            // A contracted add with a constant addend: `a * k1 + k2` on both sides, or
            // the mixed `a * b + k2`. One instruction here either way. See `collectHoist`
            // and `contractMixed`.
            if (fma.at.get(result)) |m| {
                try code.append(allocator, try fmaInst(loc.*, fma, uniform, gprOf(loc.*, result), m));
                return;
            }
            // Logical NOT lowers to `bool ^ -1` (bit_xor against all-ones).
            // A boolean result lives in a predicate, so negate the source
            // predicate with PLOP3 (`p ^ PT` = `!p`, since PT is true). The
            // GPR LOP3 path cannot touch it.
            if (isBool(func, result)) {
                std.debug.assert(a.op == .bit_xor); // the only bool arith_imm the lowering emits
                const pd = predOf(loc.*, result);
                const pa = predOf(loc.*, a.lhs);
                try code.append(allocator, encode.plop3(pd, pa, encode.PT, encode.LUT_XOR, .{}));
            } else if (isWidePtr(func, result)) {
                // A 64-bit pointer plus a CONSTANT byte offset, the same carry chain the
                // register form uses: (dst:dst+1) = (base:base+1) + zext(imm).
                //
                // Before this arm the constant add fell to the 32-bit path below, which
                // wrote the LOW half of the pair and LEFT THE HIGH HALF UNWRITTEN. The
                // access that read the pair then took whatever the high register held.
                // Every kernel that reached a constant array index through a global
                // pointer had that shape. Most such adds now fold into the access itself,
                // so this arm covers the ones that do not: a displacement too wide for the
                // 24-bit field, or an address a second instruction still reads.
                //
                // THE CONSTANT IS SIGN EXTENDED, not zero extended. A negative byte offset
                // is an ordinary thing to write, and its high word is 0xFFFFFFFF: added as
                // zero it would move the address 4 GiB up instead of a few bytes down. The
                // REGISTER form beside this one zero-extends, and that is right for it,
                // because the offset there is a 32-bit IR value and not a signed constant.
                const dlo = gprOf(loc.*, result);
                const base = gprOf(loc.*, a.lhs);
                const wide: i64 = a.imm;
                const lo_bits: u32 = @truncate(@as(u64, @bitCast(wide)));
                const hi_bits: u32 = @truncate(@as(u64, @bitCast(wide)) >> 32);
                try code.append(allocator, encode.iadd3CarryOutImm(dlo, base, lo_bits, carry_pred, .{}));
                try code.append(allocator, encode.iadd3CarryInImm(dlo + 1, base + 1, hi_bits, carry_pred, .{}));
            } else {
                const rd = gprOf(loc.*, result);
                const ra = gprOf(loc.*, a.lhs);
                const bits: u32 = @truncate(@as(u64, @bitCast(a.imm)));
                try code.append(allocator, try arithImm(func, a.op, rd, ra, bits, a.lhs));
            }
        },
        .icmp => |cmp| {
            // ISETP compares 32 bits.
            if (isWidePtr(func, cmp.lhs)) return error.Unsupported;
            const result = func.instResult(inst).?;
            const folded = pred_fold.at.get(result);
            const pd = predOf(loc.*, if (folded) |f| f.dst else result);
            // A compare of float operands must read them as IEEE floats
            // (FSETP), not as integer bit patterns (ISETP). The shared
            // lowering emits `.icmp` for the GLSL float min, max, and clamp
            // ordered compares too (lower.zig f_max maps to icmp.gt). An
            // integer compare mis-orders negative floats, so for example
            // `max(0.0, dot)` would return 0 for a positive dot. This is
            // what made vkcube's lighting go black. This mirrors the
            // software backend, which already picks a float compare for
            // float operands.
            if (isFloat(func, cmp.lhs)) {
                try code.append(allocator, encode.fsetp(pd, gprOf(loc.*, cmp.lhs), gprOf(loc.*, cmp.rhs), cmpOf(cmp.op), .{}));
            } else {
                const accum = if (folded) |f| predOf(loc.*, f.accum) else encode.PT;
                if (uniform.regOf(cmp.rhs)) |ur| {
                    try code.append(allocator, encode.isetpUregAnd(pd, gprOf(loc.*, cmp.lhs), ur, cmpOf(cmp.op), isSigned(func, cmp.lhs), accum, .{}));
                } else if (uniform.regOf(cmp.lhs)) |ur| {
                    try code.append(allocator, encode.isetpUregAnd(pd, gprOf(loc.*, cmp.rhs), ur, reverseCmp(cmpOf(cmp.op)), isSigned(func, cmp.lhs), accum, .{}));
                } else {
                    try code.append(allocator, encode.isetpAnd(pd, gprOf(loc.*, cmp.lhs), gprOf(loc.*, cmp.rhs), cmpOf(cmp.op), isSigned(func, cmp.lhs), accum, .{}));
                }
            }
        },
        .select => |s| {
            const result = func.instResult(inst).?;
            if (isWideScalar(func, result)) return error.Unsupported;
            const rd = gprOf(loc.*, result);
            const a = gprOf(loc.*, s.then);
            const b = gprOf(loc.*, s.@"else");
            const pred = predOf(loc.*, s.cond);
            try code.append(allocator, encode.sel(rd, a, b, pred, .{}));
            if (isWidePtr(func, result)) try code.append(allocator, encode.sel(rd + 1, a + 1, b + 1, pred, .{}));
        },
        .convert => |cv| {
            const result = func.instResult(inst).?;
            const rd = gprOf(loc.*, result);
            const rs = gprOf(loc.*, cv.value);
            const dst_kind = func.types.type_kind(func.valueType(result));
            const src_kind = func.types.type_kind(func.valueType(cv.value));
            switch (src_kind) {
                .float => |src_float| switch (dst_kind) {
                    .int => |dst_int| {
                        if (src_float != .f32 or dst_int.bits != 32) return error.Unsupported;
                        try code.append(allocator, encode.f2i(rd, rs, dst_int.signedness == .signed, .{}));
                    },
                    else => return error.Unsupported,
                },
                .int => |src_int| switch (dst_kind) {
                    .float => |dst_float| {
                        if (dst_float != .f32 or src_int.bits != 32) return error.Unsupported;
                        try code.append(allocator, encode.i2f(rd, rs, src_int.signedness == .signed, .{}));
                    },
                    .int => |dst_int| {
                        if (src_int.signedness != .unsigned or dst_int.signedness != .unsigned) return error.Unsupported;
                        const mask: u32 = if ((src_int.bits == 8 and dst_int.bits == 32) or (src_int.bits == 32 and dst_int.bits == 8))
                            0xff
                        else if ((src_int.bits == 16 and dst_int.bits == 32) or (src_int.bits == 32 and dst_int.bits == 16))
                            0xffff
                        else
                            return error.Unsupported;
                        try code.append(allocator, encode.lop3Imm(rd, rs, mask, encode.LUT_AND, .{}));
                    },
                    else => return error.Unsupported,
                },
                else => return error.Unsupported,
            }
        },
        .alloca => {
            const result = func.instResult(inst).?;
            // A WORKGROUP-SHARED alloca is a slot in the CTA's shared window, and its address
            // is that slot's byte offset. The offset is a 32-bit constant in ONE register,
            // which LDS and STS consume directly, so the whole lowering is a MOV of the
            // immediate the shared frame assigned. There is no pointer pair and no window base
            // to add, because the hardware addresses the window from zero.
            if (shared.offsetOf(result)) |off| {
                try code.append(allocator, encode.movImm(gprOf(loc.*, result), off, .{}));
                return;
            }
            // The only other alloca the NVIDIA backend supports is the
            // host-sampler out-pointer (a vec4 RGBA result slot), which is
            // materialized as a 4-register TEX result block, with no real
            // stack. Any other alloca is unsupported.
            if (!tex.out_base.contains(result)) return error.Unsupported;
        },
        .call => |call| {
            const args = func.valueList(call.args);
            const result = func.instResult(inst) orelse return error.Unsupported;
            if (call.is_variadic or call.sret or call.ret_dest != null) return error.Unsupported;
            const symbol = func.symbolName(call.symbol);
            inline for (@import("nvfp4.zig").widen_symbols, 0..) |name, lane| {
                if (std.mem.eql(u8, symbol, name)) {
                    if (stage != .compute or args.len != 1) return error.Unsupported;
                    const dst = func.types.type_kind(func.valueType(result));
                    const src = func.types.type_kind(func.valueType(args[0]));
                    if (dst != .float or dst.float != .f32 or src != .int or src.int.bits != 32 or src.int.signedness != .unsigned) return error.Unsupported;
                    try code.append(allocator, encode.widenHalf(gprOf(loc.*, result), gprOf(loc.*, args[0]), lane, .{}));
                    return;
                }
            }
            if (std.mem.eql(u8, symbol, @import("nvfp4.zig").pack_symbol)) {
                if (stage != .compute or args.len != 2) return error.Unsupported;
                const dst = func.types.type_kind(func.valueType(result));
                if (dst != .int or dst.int.bits != 8 or dst.int.signedness != .unsigned) return error.Unsupported;
                for (args) |arg| {
                    const src = func.types.type_kind(func.valueType(arg));
                    if (src != .float or src.float != .f32) return error.Unsupported;
                }
                try code.append(allocator, encode.packNvFp4(@fromBackingInt(gprOf(loc.*, result)), gprOf(loc.*, args[0]), gprOf(loc.*, args[1]), .{}));
                return;
            }
            if (std.mem.eql(u8, symbol, @import("nvfp4.zig").unpack_symbol)) {
                if (stage != .compute or args.len != 1) return error.Unsupported;
                const dst = func.types.type_kind(func.valueType(result));
                const src = func.types.type_kind(func.valueType(args[0]));
                if (dst != .int or dst.int.bits != 32 or dst.int.signedness != .unsigned or src != .int or src.int.bits != 8 or src.int.signedness != .unsigned) return error.Unsupported;
                try code.append(allocator, encode.unpackNvFp4(gprOf(loc.*, result), @fromBackingInt(gprOf(loc.*, args[0])), .{}));
                return;
            }
            if (std.mem.eql(u8, symbol, "vulcan.gpu.rcp_approx.f32")) {
                if (stage != .compute or args.len != 1 or func.valueType(result) != func.valueType(args[0])) return error.Unsupported;
                const t = func.types.type_kind(func.valueType(result));
                if (t != .float or t.float != .f32) return error.Unsupported;
                try code.append(allocator, encode.mufu(gprOf(loc.*, result), gprOf(loc.*, args[0]), .rcp, .{}));
                return;
            }
            if (std.mem.eql(u8, symbol, "vulcan.gpu.shuffle_xor.f32")) {
                if (args.len != 2 or func.valueType(result) != func.valueType(args[0])) return error.Unsupported;
                const t = func.types.type_kind(func.valueType(result));
                if (t != .float or t.float != .f32) return error.Unsupported;
                const mask = func.opcode(func.definingInst(args[1]) orelse return error.Unsupported);
                if (mask != .iconst or mask.iconst < 0 or mask.iconst > 31) return error.Unsupported;
                try code.append(allocator, encode.shflBfly(gprOf(loc.*, result), gprOf(loc.*, args[0]), @intCast(mask.iconst), 31, .{}));
                return;
            }
            if (!std.mem.eql(u8, symbol, "vulcan.gpu.dp4a.s32") or args.len != 3) return error.Unsupported;
            const ty = func.valueType(result);
            const kind = func.types.type_kind(ty);
            if (kind != .int or kind.int.bits != 32) return error.Unsupported;
            for (args) |arg| if (func.valueType(arg) != ty) return error.Unsupported;
            try code.append(allocator, encode.idp4a(gprOf(loc.*, result), gprOf(loc.*, args[0]), gprOf(loc.*, args[1]), gprOf(loc.*, args[2]), .{}));
        },
        .call_indirect => |c| {
            // The only indirect call the NVIDIA backend supports is the
            // host-sampler call the SPIR-V image-sample lowering emits:
            // lower it to a GPU TEX. The descriptor arg is the bindless
            // handle (tic | tsc<<20) the prologue loaded from the constant
            // bank. The (u, v) coordinate must occupy a consecutive
            // register pair, since TEX reads the pair from one source, so
            // move them into the R0:R1 scratch pair. The RGBA result lands
            // in the alloca's TEX result block.
            // A discard call (OpKill): emit a KIL, which masks the fragment
            // so the ROP does not write it. Execution continues to EXIT,
            // since the surrounding structured control flow already gates a
            // conditional `if (cond) discard`.
            if (hasGpuKey(func, c.target, "discard_fn")) {
                try code.append(allocator, encode.kil(.{}));
                return;
            }
            // A host-math call (pow, exp, log, sin, cos): evaluate it on the
            // MUFU special-function unit instead of a host function. The
            // lowering passes (op:i32, a:f32, b:f32). The unary ops (exp2,
            // log2, sin, cos) ignore b. pow, exp, and log compose two MUFUs
            // around an FMUL through a reserved scratch register.
            if (isMathFn(func, c.target)) {
                const m = math.calls.get(@backingInt(inst)) orelse return error.Unsupported;
                const args = func.valueList(c.args);
                const rd = gprOf(loc.*, func.instResult(inst).?);
                const a = gprOf(loc.*, args[1]); // primary operand
                switch (m.op) {
                    MATH_EXP2 => try code.append(allocator, encode.mufu(rd, a, .exp2, .{})),
                    MATH_LOG2 => try code.append(allocator, encode.mufu(rd, a, .log2, .{})),
                    MATH_SIN => try code.append(allocator, encode.mufu(rd, a, .sin, .{})),
                    MATH_COS => try code.append(allocator, encode.mufu(rd, a, .cos, .{})),
                    // pow(a, b) = exp2(b * log2(a)).
                    MATH_POW => {
                        const b = gprOf(loc.*, args[2]); // the exponent
                        try code.append(allocator, encode.mufu(m.scratch, a, .log2, .{}));
                        try code.append(allocator, encode.fmul(m.scratch, m.scratch, b, .{}));
                        try code.append(allocator, encode.mufu(rd, m.scratch, .exp2, .{}));
                    },
                    // exp(a) = exp2(a * log2(e)). log2(e) = 1.4426950408889634.
                    MATH_EXP => {
                        try code.append(allocator, encode.movImm(m.scratch, @as(u32, @bitCast(@as(f32, 1.4426950408889634))), .{}));
                        try code.append(allocator, encode.fmul(m.scratch, a, m.scratch, .{}));
                        try code.append(allocator, encode.mufu(rd, m.scratch, .exp2, .{}));
                    },
                    // log(a) = log2(a) * ln(2). ln(2) = 0.6931471805599453.
                    MATH_LOG => {
                        try code.append(allocator, encode.mufu(m.scratch, a, .log2, .{}));
                        try code.append(allocator, encode.movImm(rd, @as(u32, @bitCast(@as(f32, 0.6931471805599453))), .{}));
                        try code.append(allocator, encode.fmul(rd, m.scratch, rd, .{}));
                    },
                    else => return error.Unsupported,
                }
                return;
            }
            if (!isSamplerFn(func, c.target) and !isSamplerVec3Fn(func, c.target) and !isAnyShadowFn(func, c.target) and !isSamplerGatherFn(func, c.target) and !isSamplerFetchFn(func, c.target) and !isSamplerFetch3Fn(func, c.target)) return error.Unsupported;
            const call = tex.calls.get(@backingInt(inst)) orelse return error.Unsupported;
            // sampler2DShadow: a depth-compare TEX (z_cmpr) that returns a
            // scalar into the call's SSA result register, with no out
            // block. Build src0 = (u, v) and src1 = [handle, dref] in the
            // reserved coordinate quad, then emit texShadow (bit 78). The
            // scheduler gives the single-register result a write barrier,
            // from the R-only channel mask span, so consumers wait
            // correctly.
            if (call.is_shadow) {
                const rdst = gprOf(loc.*, func.instResult(inst).?);
                const handle = gprOf(loc.*, call.handle);
                const dref = gprOf(loc.*, call.dref);
                if (call.dim == encode.TexDim.cube) {
                    // samplerCubeShadow: run the samplerCube atlas major-axis
                    // lowering to get (u', v) into coord/coord+1, then do a
                    // 2D z_cmpr TEX over the 6-face ZF32 atlas. src1 =
                    // [handle, dref] at coord+2/coord+3. z_cmpr reads the
                    // dref from handle_reg+1 (NAK: src1 = [tex_h, z_cmpr],
                    // with no explicit lod). LOD is implicit (Auto), giving
                    // a base-level shadow cube.
                    try emitCubeAtlasUv(allocator, code, loc, call);
                    try code.append(allocator, encode.movReg(call.coord + 2, handle, .{})); // src1[0] = handle
                    try code.append(allocator, encode.movReg(call.coord + 3, dref, .{})); // src1[1] = dref
                    try code.append(allocator, encode.texShadow(rdst, call.coord, call.coord + 2, encode.TexDim.dim_2d, .{ .wr_barrier = 0 }));
                    return;
                }
                if (call.dim == encode.TexDim.array_2d) {
                    // sampler2DArrayShadow: native TWO_D_ARRAY z_cmpr TEX.
                    // NAK assembles src0 = [arr_idx, coords...], with the
                    // layer first. The hardware layer index is an integer,
                    // f2u(layer+0.5), like the non-shadow array path. The
                    // 3-register coordinate (layer, u, v) is 4-aligned. The
                    // (handle, dref) pair goes at coord+4/coord+5 (coord+3
                    // is padding), with src1 base = coord+4.
                    const layer = gprOf(loc.*, call.w);
                    try code.append(allocator, encode.movImm(call.coord + 1, @bitCast(@as(f32, 0.5)), .{}));
                    try code.append(allocator, encode.fadd(call.coord, layer, call.coord + 1, .{}));
                    try code.append(allocator, encode.f2iRound(call.coord, call.coord, false, .zero, .{})); // (u32)floor(layer+0.5)
                    try code.append(allocator, encode.movReg(call.coord + 1, gprOf(loc.*, call.u), .{})); // u
                    try code.append(allocator, encode.movReg(call.coord + 2, gprOf(loc.*, call.v), .{})); // v
                    try code.append(allocator, encode.movReg(call.coord + 4, handle, .{})); // src1[0] = handle
                    try code.append(allocator, encode.movReg(call.coord + 5, dref, .{})); // src1[1] = dref
                    try code.append(allocator, encode.texShadow(rdst, call.coord, call.coord + 4, encode.TexDim.array_2d, .{ .wr_barrier = 0 }));
                    return;
                }
                // sampler2DShadow: coordinate pair (u, v) plus
                // src1 = [handle, dref] at coord+2/coord+3.
                try code.append(allocator, encode.movReg(call.coord, gprOf(loc.*, call.u), .{})); // u
                try code.append(allocator, encode.movReg(call.coord + 1, gprOf(loc.*, call.v), .{})); // v
                try code.append(allocator, encode.movReg(call.coord + 2, handle, .{})); // src1[0] = handle
                try code.append(allocator, encode.movReg(call.coord + 3, dref, .{})); // src1[1] = dref
                try code.append(allocator, encode.texShadow(rdst, call.coord, call.coord + 2, encode.TexDim.dim_2d, .{ .wr_barrier = 0 }));
                return;
            }
            const dst = tex.out_base.get(call.out).?;
            const handle = gprOf(loc.*, call.handle);
            const u = gprOf(loc.*, call.u);
            const v = gprOf(loc.*, call.v);
            // Build the coordinate group in the reserved registers
            // (coord = u, coord+1 = v, and for a cube or 3D sample
            // coord+2 = w). Never use the fixed R0/R1, which the allocator
            // may have given to live SSA values a texture-and-derivative
            // shader still needs after the sample.
            var tex_dim = call.dim;
            var cube_lod = false; // cube samples carry an explicit LOD in coord+2 (emit TLD)
            var fetch_src1: u8 = call.coord + 2; // the TLD (handle, lod) pair base (2D fetch)
            if (call.is_fetch) {
                // texelFetch: integer coordinates plus a consecutive
                // (handle, lod) pair, the explicit LOD, Lod mode, read from
                // handle_reg+1. This emits a TLD, an integer fetch with no
                // filter. See encode.tld. 2D = (x, y). 3D = (x, y, z) =
                // (u, v, w). 2D-array = (LAYER, x, y) = (w, u, v), since NAK
                // packs the array index first. The (handle, lod) pair
                // follows the spatial coordinates.
                const w = gprOf(loc.*, call.w);
                const lodr = gprOf(loc.*, call.lod);
                if (call.dim == encode.TexDim.dim_3d) {
                    // The 3-register coordinate is 4-aligned. The
                    // (handle, lod) pair goes at coord+4 (even). coord+3 is
                    // padding. An odd base would fault with "Misaligned
                    // Register".
                    try code.append(allocator, encode.movReg(call.coord, u, .{})); // x
                    try code.append(allocator, encode.movReg(call.coord + 1, v, .{})); // y
                    try code.append(allocator, encode.movReg(call.coord + 2, w, .{})); // z
                    try code.append(allocator, encode.movReg(call.coord + 4, handle, .{}));
                    try code.append(allocator, encode.movReg(call.coord + 5, lodr, .{}));
                    fetch_src1 = call.coord + 4;
                } else if (call.dim == encode.TexDim.array_2d) {
                    try code.append(allocator, encode.movReg(call.coord, w, .{})); // layer FIRST
                    try code.append(allocator, encode.movReg(call.coord + 1, u, .{})); // x
                    try code.append(allocator, encode.movReg(call.coord + 2, v, .{})); // y
                    try code.append(allocator, encode.movReg(call.coord + 4, handle, .{}));
                    try code.append(allocator, encode.movReg(call.coord + 5, lodr, .{}));
                    fetch_src1 = call.coord + 4;
                } else {
                    try code.append(allocator, encode.movReg(call.coord, u, .{})); // x
                    try code.append(allocator, encode.movReg(call.coord + 1, v, .{})); // y
                    try code.append(allocator, encode.movReg(call.coord + 2, handle, .{}));
                    try code.append(allocator, encode.movReg(call.coord + 3, lodr, .{}));
                    fetch_src1 = call.coord + 2;
                }
            } else if (call.dim == encode.TexDim.cube) {
                // Cube is lowered to a 2D sample of a 6-face-wide atlas: the
                // 6 faces stored side by side, with face f in the x-column
                // block [f/6, (f+1)/6). The native cube TEX does not select
                // the face on this Blackwell path, and the 3D
                // within-slice u, v addressing is unreliable. So this
                // computes the GL cube (face, u, v) from (x, y, z) here and
                // samples the proven 2D path at (u' = (face + u)/6, v). The
                // branchless major-axis lowering is shared with
                // samplerCubeShadow through emitCubeAtlasUv, which writes
                // u' to coord and v to coord+1.
                try emitCubeAtlasUv(allocator, code, loc, call);
                // Explicit LOD: NAK packs the sample's src1 as [handle,
                // lod], so the hardware reads the LOD from handle_reg + 1.
                // Build that consecutive pair in coord+2 (handle copy) and
                // coord+3 (lod), and point the TEX's src1 at coord+2.
                // textureCube passes lod 0, and textureCubeLod passes its
                // explicit level. Explicit LOD, not implicit, matches the
                // software path and avoids the atlas face-boundary
                // derivative seam.
                try code.append(allocator, encode.movReg(call.coord + 2, handle, .{})); // handle copy
                try code.append(allocator, encode.movReg(call.coord + 3, gprOf(loc.*, call.lod), .{})); // lod
                tex_dim = encode.TexDim.dim_2d;
                cube_lod = true;
            } else if (call.dim == encode.TexDim.array_2d) {
                // 2D array: NAK packs the array-texture coordinate with the
                // layer first (arr_idx at src0[0], then u, v). Crucially,
                // the hardware array index is an integer, not a float. NAK
                // converts it with f2u(layer + 0.5) (nak_nir_lower_tex.c,
                // around line 244). A raw float layer, for example
                // 1.0 = 0x3F800000, reads as garbage, always layer 0. So
                // this rounds and converts the layer to a u32 in coord[0],
                // using coord[1] as scratch for the 0.5 before u lands
                // there. Then u, v (still floats) go at coord[1], coord[2].
                // The 3-register coordinate is 4-aligned.
                const layer = gprOf(loc.*, call.w);
                try code.append(allocator, encode.movImm(call.coord + 1, @bitCast(@as(f32, 0.5)), .{}));
                try code.append(allocator, encode.fadd(call.coord, layer, call.coord + 1, .{}));
                try code.append(allocator, encode.f2iRound(call.coord, call.coord, false, .zero, .{})); // (u32)floor(layer+0.5)
                try code.append(allocator, encode.movReg(call.coord + 1, u, .{}));
                try code.append(allocator, encode.movReg(call.coord + 2, v, .{}));
            } else if (call.dim != encode.TexDim.dim_2d) {
                // 3D on Blackwell: with a properly 4-aligned coordinate
                // group, the hardware reads the natural NAK/NIR order
                // (u, v, w): u, v in-slice at coord/coord+1, and the
                // slice/depth w at coord+2. The earlier "(w,u,v)
                // slice-first" finding was an artifact of a 2-aligned
                // coordinate that also faulted with Xid 13, "Misaligned
                // Register". Fixing the alignment restores the standard
                // order. See [[prism-3d-textures]].
                const w = gprOf(loc.*, call.w);
                try code.append(allocator, encode.movReg(call.coord, u, .{}));
                try code.append(allocator, encode.movReg(call.coord + 1, v, .{}));
                try code.append(allocator, encode.movReg(call.coord + 2, w, .{}));
            } else if (call.explicit_lod) {
                // Explicit-LOD 2D (textureLod, or any vertex-shader sample,
                // since a vertex shader has no derivatives). Pack (u, v),
                // then a consecutive (handle, lod) pair at coord+2/coord+3,
                // and emit a TEX.LL, like the cube-LOD path: NAK reads the
                // explicit LOD from src1[1] = handle+1.
                try code.append(allocator, encode.movReg(call.coord, u, .{}));
                try code.append(allocator, encode.movReg(call.coord + 1, v, .{}));
                try code.append(allocator, encode.movReg(call.coord + 2, handle, .{})); // handle copy
                try code.append(allocator, encode.movReg(call.coord + 3, gprOf(loc.*, call.lod), .{})); // lod
                cube_lod = true;
            } else {
                try code.append(allocator, encode.movReg(call.coord, u, .{}));
                try code.append(allocator, encode.movReg(call.coord + 1, v, .{}));
            }
            // TEX result goes to dst..dst+3. wr_barrier lets the scheduler
            // gate the reloads, since the result lands a variable number of
            // cycles after issue. `dim` selects the texture target and
            // coordinate count. A gather emits TLD4, fetching one component
            // of the footprint. A cube carries an explicit LOD (coord+2), so
            // it emits TLD. Otherwise this emits an implicit-LOD TEX.
            const tex_inst = if (call.is_fetch)
                // src1 base = fetch_src1, which holds the handle. The
                // hardware reads the explicit LOD from the next register.
                encode.tld(dst, call.coord, fetch_src1, tex_dim, .{ .wr_barrier = 0 })
            else if (call.gather_comp) |comp|
                encode.tld4(dst, call.coord, handle, tex_dim, comp, .{ .wr_barrier = 0 })
            else if (cube_lod)
                // src1 base = coord+2, which holds the handle. The hardware
                // reads the explicit LOD from coord+3.
                encode.texLod(dst, call.coord, call.coord + 2, tex_dim, .{ .wr_barrier = 0 })
            else
                encode.tex(dst, call.coord, handle, tex_dim, .{ .wr_barrier = 0 });
            try code.append(allocator, tex_inst);
        },
        .barrier => |bar| switch (bar.scope) {
            // BAR.SYNC makes every thread of the CTA wait, and the CTA is the workgroup.
            // `checkBarrierConvergence` has already refused a placement the warp can split
            // around, so this emits the plain unpredicated form.
            //
            // A barrier WIDENED past the workgroup by `gpu.attrs` is refused rather than narrowed.
            // BAR.SYNC would synchronise one CTA for a kernel that asked for every warp of a
            // core, which is a weaker guarantee than it was promised and nothing downstream could
            // tell. This backend has no instruction for the wider scope.
            .workgroup => {
                if (gpu.attrs.isClusterBarrier(func, inst)) return error.Unsupported;
                try code.append(allocator, encode.barSync(.{}));
            },
            // A subgroup (warp) barrier is a different instruction. Emitting BAR.SYNC for it
            // would make every warp of the workgroup wait, not just the asking one, which
            // deadlocks a kernel whose other warps never reach the barrier. Refuse instead.
            .subgroup => return error.Unsupported,
        },
        .atomic_rmw => |a| try lowerAtomicRmw(allocator, func, loc.*, code, inst, a),
        .@"if" => {}, // handled by the caller (it terminates the block)
        else => return error.Unsupported,
    }
}

fn arith(func: *const Function, op: ir.function.BinOp, rd: u8, ra: u8, rb: u8, lhs: Value) Error!Inst {
    const is_float = isFloat(func, lhs);
    return switch (op) {
        .add => if (is_float) encode.fadd(rd, ra, rb, .{}) else encode.iadd3(rd, ra, rb, .{}),
        .sub => if (is_float) encode.fsub(rd, ra, rb, .{}) else encode.isub(rd, ra, rb, .{}),
        .mul => if (is_float) encode.fmul(rd, ra, rb, .{}) else encode.imad(rd, ra, rb, encode.RZ, .{}),
        .bit_and => encode.lop3(rd, ra, rb, encode.LUT_AND, .{}),
        .bit_or => encode.lop3(rd, ra, rb, encode.LUT_OR, .{}),
        .bit_xor => encode.lop3(rd, ra, rb, encode.LUT_XOR, .{}),
        .shl => encode.shf(rd, ra, rb, false, false, .{}),
        .shr => encode.shf(rd, ra, rb, true, isSignedRaw(func, lhs), .{}),
        // Integer divide is a multi-instruction reciprocal sequence, and is
        // deferred. `mulh` is expanded to plain multiplies and shifts
        // (`expandMulh`) before this backend's isel.
        .div, .rem, .mulh => error.Unsupported,
    };
}

/// The same binary operation as `arith`, but with a CONSTANT right operand that
/// goes straight into the instruction's immediate field.
///
/// Every ALU op here has a form that reads a 32-bit immediate in place of its
/// second source register, so the constant costs no MOV and no register. The
/// old lowering emitted `movImm` into a scratch register and then the register
/// form, which is two instructions and an extra write for every constant in the
/// kernel. See the immediate-form section of `encode.zig`.
///
/// SUBTRACTION NEGATES THE VALUE rather than the operand. The register forms
/// subtract by setting the srcB negate bit, which is bit 63, and the immediate
/// forms use bit 63 as a value bit.
///
/// The shift ops read a shift COUNT, not a general operand, so their immediate
/// is the count and the value stays in a register.
fn arithImm(func: *const Function, op: ir.function.BinOp, rd: u8, ra: u8, imm: u32, lhs: Value) Error!Inst {
    const is_float = isFloat(func, lhs);
    return switch (op) {
        .add => if (is_float) encode.faddImm(rd, ra, imm, .{}) else encode.iadd3Imm(rd, ra, imm, .{}),
        .sub => if (is_float) encode.fsubImm(rd, ra, imm, .{}) else encode.iadd3Imm(rd, ra, 0 -% imm, .{}),
        .mul => if (is_float) encode.fmulImm(rd, ra, imm, .{}) else encode.imadImm(rd, ra, imm, encode.RZ, .{}),
        .bit_and => encode.lop3Imm(rd, ra, imm, encode.LUT_AND, .{}),
        .bit_or => encode.lop3Imm(rd, ra, imm, encode.LUT_OR, .{}),
        .bit_xor => encode.lop3Imm(rd, ra, imm, encode.LUT_XOR, .{}),
        .shl => encode.shfImm(rd, ra, imm, false, false, .{}),
        .shr => encode.shfImm(rd, ra, imm, true, isSignedRaw(func, lhs), .{}),
        // The same three `arith` refuses, for the same reasons.
        .div, .rem, .mulh => error.Unsupported,
    };
}

/// The 3-input logic-op LUT (src0=0xF0, src1=0xCC, src2=0xAA truth table)
/// for a two-input bitwise op, shared by LOP3 (integer) and PLOP3
/// (predicate). Only the bitwise ops are valid here, since a logical
/// predicate combine is always one of these.
fn lutOf(op: ir.function.BinOp) error{Unsupported}!u8 {
    return switch (op) {
        .bit_and => encode.LUT_AND,
        .bit_or => encode.LUT_OR,
        .bit_xor => encode.LUT_XOR,
        // Only bitwise ops produce a bool that reaches a predicate combine.
        // Any other op here is an unsupported IR shape. This surfaces as an
        // error, not a panic, matching isel's no-panic policy, since the
        // convention is not compiler-enforced.
        else => error.Unsupported,
    };
}

fn cmpOf(op: ir.function.CmpOp) encode.Cmp {
    return switch (op) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
    };
}

fn reverseCmp(cmp: encode.Cmp) encode.Cmp {
    return switch (cmp) {
        .lt => .gt,
        .le => .ge,
        .gt => .lt,
        .ge => .le,
        .eq => .eq,
        .ne => .ne,
    };
}

fn isFloat(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .float => true,
        else => false,
    };
}

fn isSigned(func: *const Function, v: Value) bool {
    return isSignedRaw(func, v);
}

fn isSignedRaw(func: *const Function, v: Value) bool {
    return switch (func.types.type_kind(func.valueType(v))) {
        .int => |x| x.signedness == .signed,
        else => true,
    };
}

fn emitIf(allocator: std.mem.Allocator, func: *const Function, stage: Stage, loc: *std.AutoHashMapUnmanaged(Value, Loc), code: *std.ArrayList(Inst), fixups: *std.ArrayList(Fixup), route: *const Route, bi: usize, cf: ir.function.If) Error!void {
    const next = bi + 1;
    const pred = predOf(loc.*, cf.cond);
    // Each path's phi edge moves must execute only on that path. The old
    // layout emitted the `then` moves unconditionally, before the guarded
    // branch, so when the condition was false they still ran and clobbered
    // registers before the `else` moves. This was benign for a single phi,
    // since the else move overwrote it, but it corrupted state when a then
    // edge move's source was a register a later, else-path, value needed.
    // A shader with several phi-merging branches over live texture or
    // derivative values hits this. The layout is now:
    //     @P BRA L_then          (cond true -> skip the else moves)
    //        <else edge moves>
    //        BRA else_target
    //   L_then:
    //        <then edge moves>
    //        BRA then_target
    const skip_else = code.items.len;
    try code.append(allocator, encode.bra(0, .{ .pred = pred })); // taken if cond -> L_then
    // else path
    try emitMoves(allocator, func, stage, loc, code, route, bi, cf.@"else");
    const else_bra = code.items.len;
    try code.append(allocator, encode.bra(0, .{}));
    try fixups.append(allocator, .{ .at = else_bra, .target = @backingInt(cf.@"else".target) });
    // L_then: the then edge moves. With none, the guarded branch jumps
    // straight to the then block, and a taken path costs one branch instead
    // of two: the old layout landed it on a bare trampoline BRA that only
    // existed to reach moves that were not there.
    const then_moves_start = code.items.len;
    try emitMoves(allocator, func, stage, loc, code, route, bi, cf.then);
    if (code.items.len == then_moves_start) {
        try fixups.append(allocator, .{ .at = skip_else, .target = @backingInt(cf.then.target) });
        return;
    }
    try fixups.append(allocator, .{ .at = skip_else, .target_inst = then_moves_start });
    // A jump to the block that comes next in emission order is a fallthrough: the
    // code that follows this block IS the target, so the branch costs an issue slot
    // and a branch latency for nothing. ptxas emits no such trampoline. The else
    // branch below cannot elide the same way, because the then-edge moves sit between
    // it and the next block.
    if (@backingInt(cf.then.target) != next) {
        const then_bra = code.items.len;
        try code.append(allocator, encode.bra(0, .{}));
        try fixups.append(allocator, .{ .at = then_bra, .target = @backingInt(cf.then.target) });
    }
}

fn emitJump(allocator: std.mem.Allocator, func: *const Function, stage: Stage, loc: *std.AutoHashMapUnmanaged(Value, Loc), code: *std.ArrayList(Inst), fixups: *std.ArrayList(Fixup), route: *const Route, bi: usize, jump: ir.function.Jump) Error!void {
    const next = bi + 1;
    try emitMoves(allocator, func, stage, loc, code, route, bi, jump);
    // The same fallthrough rule as the then-branch of an `if`: a jump to the next
    // emitted block needs no BRA.
    if (@backingInt(jump.target) == next) return;
    const at = code.items.len;
    try code.append(allocator, encode.bra(0, .{}));
    try fixups.append(allocator, .{ .at = at, .target = @backingInt(jump.target) });
}

/// Emit one whole-value location change: a register copy, a spill to local memory or a reload.
/// A 64-bit address moves as a pair. The allocator never asks for a slot-to-slot move, because
/// it routes one through the class scratch.
fn emitLocMove(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), src: wimmer.Location, dst: wimmer.Location, wide: bool) Error!void {
    const ty: encode.MemType = if (wide) .b64 else .b32;
    switch (src) {
        .reg => |s| switch (dst) {
            .reg => |d| {
                var i: u8 = 0;
                while (i < @as(u8, if (wide) 2 else 1)) : (i += 1) {
                    if (d + i != s + i) try code.append(allocator, encode.movReg(@intCast(d + i), @intCast(s + i), .{}));
                }
            },
            .slot => |n| try code.append(allocator, encode.stlAt(@intCast(s), @intCast(n * Route.slot_bytes), ty, .{})),
        },
        .slot => |n| switch (dst) {
            .reg => |d| try code.append(allocator, encode.ldlAt(@intCast(d), @intCast(n * Route.slot_bytes), ty, .{})),
            .slot => return error.Unsupported,
        },
    }
}

/// Store a value that starts life in a spill slot. Its defining instruction wrote the scratch
/// register, and this moves that result into the slot before anything reuses the register.
fn storeFirstSlot(allocator: std.mem.Allocator, func: *const Function, code: *std.ArrayList(Inst), route: *const Route, v: ?Value) Error!void {
    const value = v orelse return;
    const slot = route.first_slot.get(value) orelse return;
    try emitLocMove(allocator, code, .{ .reg = graphics_pad_reg }, .{ .slot = slot }, isWidePtr(func, value));
}

/// Emit the moves the allocator ordered for the edge from block `bi` to `target`. They hold the
/// block parameter copies and every other location change the edge needs.
fn emitRoutedMoves(allocator: std.mem.Allocator, func: *const Function, code: *std.ArrayList(Inst), route: *const Route, bi: usize, target: Block) Error!void {
    for (route.edge_moves) |em| {
        if (@backingInt(em.pred) != bi or em.succ != target) continue;
        for (em.moves) |m| try emitLocMove(allocator, code, m.src, m.dst, isWidePtr(func, m.value));
    }
}

/// Emit every spill, reload and register copy the allocator placed at or before `pos`, then
/// move each split value to the location it holds from there on.
fn replayRoute(allocator: std.mem.Allocator, func: *const Function, route: *Route, loc: *std.AutoHashMapUnmanaged(Value, Loc), code: *std.ArrayList(Inst), pos: u32) Error!void {
    while (route.action_next < route.actions.len and route.actions[route.action_next].at <= pos) : (route.action_next += 1) {
        const a = route.actions[route.action_next];
        try emitLocMove(allocator, code, a.src, a.dst, isWidePtr(func, a.value));
    }
    while (route.change_next < route.changes.len and route.changes[route.change_next].at <= pos) : (route.change_next += 1) {
        const c = route.changes[route.change_next];
        try loc.put(allocator, c.value, c.loc);
    }
}

/// One register-to-register copy on a control-flow edge.
const EdgeMove = struct { dst: u8, src: u8 };

/// Edge moves into the target block's parameters.
///
/// These copies are a PARALLEL assignment: every source is read as it was before the edge,
/// and every destination is written after. Emitting them in argument order does not do
/// that, and `emitParallelCopy` is what makes the emitted order behave as if they happened
/// at once.
///
/// A 64-BIT ADDRESS MOVES AS A PAIR. `assignLocsWimmer` gives a global, constant or private
/// pointer an aligned register pair, so a single copy of the low half left the high half of
/// the target parameter holding whatever the allocator last put there, and every access
/// through that parameter addressed another place.
///
/// A BOOLEAN LIVES IN A PREDICATE, not a GPR. There is no spare predicate to break a cycle
/// with: the allocator hands out P0..P5 and P6 is the carry scratch. An edge that passes
/// one is refused, which is what `gprOf` would otherwise reach an `unreachable` on.
fn emitMoves(allocator: std.mem.Allocator, func: *const Function, stage: Stage, loc: *std.AutoHashMapUnmanaged(Value, Loc), code: *std.ArrayList(Inst), route: *const Route, bi: usize, jump: ir.function.Jump) Error!void {
    if (route.active) return emitRoutedMoves(allocator, func, code, route, bi, jump.target);
    const args = func.blockArgs(jump);
    const params = func.blockParams(jump.target);
    if (args.len != params.len) return error.Unsupported;

    var moves: std.ArrayList(EdgeMove) = .empty;
    defer moves.deinit(allocator);
    for (args, params) |arg, param| {
        if (isBool(func, param) or isBool(func, arg)) return error.Unsupported;
        const dst = gprOf(loc.*, param);
        const src = gprOf(loc.*, arg);
        const span: u8 = if (isWidePtr(func, param)) 2 else 1;
        var i: u8 = 0;
        while (i < span) : (i += 1) {
            if (dst + i != src + i) try moves.append(allocator, .{ .dst = dst + i, .src = src + i });
        }
    }
    try emitParallelCopy(allocator, code, &moves, memoryScratch(stage).byte);
}

/// Whether a move OTHER than the one at `skip` still reads `reg`.
fn readByAnotherMove(moves: []const EdgeMove, skip: usize, reg: u8) bool {
    for (moves, 0..) |m, i| {
        if (i == skip) continue;
        if (m.src == reg) return true;
    }
    return false;
}

/// Emit a set of register copies so that the result is the PARALLEL assignment they
/// describe, whatever order the hardware runs them in.
///
/// Emitted in the order they were built, a copy can overwrite a register a later copy still
/// reads. A CYCLE has no safe order at all. The old code emitted a five-way block-parameter
/// permutation as five plain MOVs:
///
///     MOV R4, R9 ; MOV R5, R7 ; MOV R7, R4 ; MOV R8, R5 ; MOV R9, R8
///
/// The first MOV destroyed R4, so the third copied the NEW R4 into R7 and the value R4 held
/// never arrived. R7 came out zero. Every block argument on an edge whose permutation
/// contains a cycle was silently lost.
///
/// The rule is the standard one. Emit any move whose DESTINATION no other remaining move
/// reads: nothing else needs the register it overwrites, so it is safe now. When no such
/// move is left, only cycles remain. Park one cycle member's source in the scratch register
/// and point every reader of that register at the scratch instead, which opens the cycle
/// into a chain.
///
/// THE SCRATCH IS FREE AGAIN BEFORE THE NEXT PARK. Breaking a cycle makes exactly one of its
/// own moves ready, and no move of any OTHER cycle can be ready, so the broken cycle unwinds
/// to its end before the loop stalls again. The last move of that chain is the one that
/// reads the scratch.
///
/// `r_scratch` is the parking register. The prologue owns it and `assignLocsWimmer` gives it to no
/// value, so parking there destroys nothing.
fn emitParallelCopy(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), moves: *std.ArrayList(EdgeMove), scratch: u8) Error!void {
    // Each turn either emits a move or breaks a cycle, and a broken cycle lets at least one
    // move go on the next turn, so the whole set drains.
    while (moves.items.len > 0) {
        var ready: ?usize = null;
        for (moves.items, 0..) |m, i| {
            if (readByAnotherMove(moves.items, i, m.dst)) continue;
            ready = i;
            break;
        }
        if (ready) |i| {
            const m = moves.orderedRemove(i);
            try code.append(allocator, encode.movReg(m.dst, m.src, .{}));
            continue;
        }
        // Park one value so a move can go. The scratch BELONGS TO THE STAGE: compute owns
        // R0:R1, but a graphics shader publishes its colours and depth out of the low registers
        // and the ROP reads them at EXIT, so parking into R0 there overwrites an architectural
        // output with a loop-carried value. Which edges even have a cycle depends entirely on
        // the registers the allocator handed out, so this fires on one allocation and not on
        // the next. See `memoryScratch`.
        const parked = moves.items[0].src;
        try code.append(allocator, encode.movReg(scratch, parked, .{}));
        for (moves.items) |*m| {
            if (m.src == parked) m.src = scratch;
        }
    }
}

// Liveness (for the allocator).

/// Records which values a block reads that another block defines.
const OtherBlockUses = struct {
    def_block: []const u32,
    cur: u32 = 0,
    used: []bool,

    fn use(self: *OtherBlockUses, v: Value) void {
        if (self.def_block[@backingInt(v)] != self.cur) self.used[@backingInt(v)] = true;
    }
};

/// Emits a deferred instruction, and the deferred instructions it reads, at its first reader.
const PendingReads = struct {
    func: *const Function,
    pending: []const ?ir.function.Inst,
    emitted: []bool,
    out: *std.ArrayList(ir.function.Inst),
    allocator: std.mem.Allocator,
    failed: bool = false,

    fn use(self: *PendingReads, v: Value) void {
        const idx = @backingInt(v);
        const inst = self.pending[idx] orelse return;
        if (self.emitted[idx]) return;
        self.emitted[idx] = true;
        visitUses(self.func, inst, self);
        self.out.append(self.allocator, inst) catch {
            self.failed = true;
        };
    }
};

/// The pointer a chain of adds starts from.
fn pointerRoot(func: *const Function, v: Value) Value {
    var cur = v;
    while (func.definingInst(cur)) |inst| switch (func.opcode(inst)) {
        .arith => |a| {
            if (a.op != .add) return cur;
            cur = a.lhs;
        },
        else => return cur,
    };
    return cur;
}

/// Whether `v` is an entry parameter that points at a uniform block.
fn isUniformPointer(func: *const Function, v: Value) bool {
    const entry: Block = @fromBackingInt(@intCast(0));
    for (func.blockParams(entry)) |p| {
        if (p != v) continue;
        if (func.types.type_kind(func.valueType(p)) != .ptr) return false;
        const keys = [_][]const u8{ "grad_buf", "sampler_fn", "math_fn", "sampler_desc", "attr" };
        for (keys) |key| if (hasGpuKey(func, p, key)) return false;
        return true;
    }
    return false;
}

/// The constant offset of `inst` when it adds a constant to a uniform block pointer.
fn uniformPointerAdd(func: *const Function, inst: ir.function.Inst) ?Value {
    const a = switch (func.opcode(inst)) {
        .arith => |a| a,
        else => return null,
    };
    if (a.op != .add or !isUniformPointer(func, pointerRoot(func, a.lhs))) return null;
    const offset = func.definingInst(a.rhs) orelse return null;
    if (func.opcode(offset) != .iconst) return null;
    return a.rhs;
}

/// Whether `inst` can wait in its block until its first reader: a load from a uniform block
/// that nothing writes, the constant offset it adds to the block pointer, and that constant.
fn canDefer(func: *const Function, inst: ir.function.Inst, other_block: []const bool, written: []const bool, offset_const: []const bool) bool {
    const result = func.instResult(inst) orelse return false;
    if (other_block[@backingInt(result)]) return false;
    return switch (func.opcode(inst)) {
        .iconst => offset_const[@backingInt(result)],
        .arith => uniformPointerAdd(func, inst) != null,
        .load => |ld| blk: {
            const root = pointerRoot(func, ld.ptr);
            break :blk !written[@backingInt(root)] and isUniformPointer(func, root);
        },
        else => false,
    };
}

/// Move each load of a uniform block to the instruction that first reads it, together with the
/// address arithmetic that only feeds it. The front end loads every uniform float at the top of
/// the entry block, so without this each one holds a register from the first instruction to its
/// last use. Only a fragment shader moves, and only values that stay inside their block. A load
/// can move later in its block because nothing in a graphics stage writes a uniform block.
fn sinkUniformLoads(allocator: std.mem.Allocator, func: *Function, stage: Stage) Error!void {
    if (stage != .fragment) return;
    const nval = func.valueCount();
    const nblocks = func.blockCount();
    if (nval == 0 or nblocks == 0) return;

    const def_block = try allocator.alloc(u32, nval);
    defer allocator.free(def_block);
    @memset(def_block, std.math.maxInt(u32));
    const written = try allocator.alloc(bool, nval);
    defer allocator.free(written);
    @memset(written, false);
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockParams(block)) |p| def_block[@backingInt(p)] = @intCast(bi);
        for (func.blockInsts(block)) |inst| {
            if (func.instResult(inst)) |r| def_block[@backingInt(r)] = @intCast(bi);
            switch (func.opcode(inst)) {
                .store => |st| written[@backingInt(pointerRoot(func, st.ptr))] = true,
                .atomic_rmw => |a| written[@backingInt(pointerRoot(func, a.ptr))] = true,
                else => {},
            }
        }
    }

    const other_block = try allocator.alloc(bool, nval);
    defer allocator.free(other_block);
    @memset(other_block, false);
    var scan = OtherBlockUses{ .def_block = def_block, .used = other_block };
    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        scan.cur = @intCast(bi);
        for (func.blockInsts(block)) |inst| visitUses(func, inst, &scan);
        if (func.terminator(block)) |term| visitTermUses(func, term, &scan);
    }

    // The constant offsets that only feed a uniform pointer add move with the add.
    const offset_const = try allocator.alloc(bool, nval);
    defer allocator.free(offset_const);
    @memset(offset_const, false);
    for (0..nblocks) |bi| {
        for (func.blockInsts(@fromBackingInt(@intCast(bi)))) |inst| {
            if (uniformPointerAdd(func, inst)) |offset| offset_const[@backingInt(offset)] = true;
        }
    }

    const pending = try allocator.alloc(?ir.function.Inst, nval);
    defer allocator.free(pending);
    const emitted = try allocator.alloc(bool, nval);
    defer allocator.free(emitted);
    var order: std.ArrayList(ir.function.Inst) = .empty;
    defer order.deinit(allocator);

    for (0..nblocks) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        const insts = func.blockInsts(block);
        @memset(pending, null);
        @memset(emitted, false);
        order.clearRetainingCapacity();
        var moved: usize = 0;
        var reads = PendingReads{ .func = func, .pending = pending, .emitted = emitted, .out = &order, .allocator = allocator };
        for (insts) |inst| {
            if (canDefer(func, inst, other_block, written, offset_const)) {
                pending[@backingInt(func.instResult(inst).?)] = inst;
                if (func.opcode(inst) == .load) moved += 1;
                continue;
            }
            visitUses(func, inst, &reads);
            try order.append(allocator, inst);
        }
        if (moved == 0) continue;
        if (func.terminator(block)) |term| visitTermUses(func, term, &reads);
        if (reads.failed) return error.OutOfMemory;
        // An instruction nobody reads stays in the block, at the end.
        for (insts) |inst| {
            const result = func.instResult(inst) orelse continue;
            if (pending[@backingInt(result)] != null and !emitted[@backingInt(result)]) try order.append(allocator, inst);
        }
        try func.setBlockInsts(block, order.items);
    }
}

fn visitUses(func: *const Function, inst: ir.function.Inst, visitor: anytype) void {
    switch (func.opcode(inst)) {
        .atomic_rmw => |a| {
            visitor.use(a.ptr);
            visitor.use(a.value);
            if (a.compare) |c| visitor.use(c);
        },
        // A barrier reads no Value operand.
        .iconst, .fconst, .fconst128, .alloca, .global_addr, .barrier => {},
        .arith => |a| {
            visitor.use(a.lhs);
            visitor.use(a.rhs);
        },
        .arith_imm => |a| visitor.use(a.lhs),
        .icmp => |c| {
            visitor.use(c.lhs);
            visitor.use(c.rhs);
        },
        .select => |s| {
            visitor.use(s.cond);
            visitor.use(s.then);
            visitor.use(s.@"else");
        },
        .extract => |e| visitor.use(e.aggregate),
        .convert => |cv| visitor.use(cv.value),
        .decode_low_float, .encode_low_float => |cv| visitor.use(cv.value),
        .dequantize_nvfp4, .quantize_nvfp4 => |cv| {
            visitor.use(cv.value);
            visitor.use(cv.block_scale);
            visitor.use(cv.global_scale);
        },
        .unary => |u| visitor.use(u.value),
        .load => |ld| visitor.use(ld.ptr),
        .store => |st| {
            visitor.use(st.value);
            visitor.use(st.ptr);
        },
        .prefetch => {}, // dropped at emission, no register read here
        .va_start => |vs| visitor.use(vs.list),
        .va_arg => |va| visitor.use(va.list),
        .va_end => |ve| visitor.use(ve.list),
        .dot => |d| {
            visitor.use(d.acc);
            visitor.use(d.a);
            visitor.use(d.b);
        },
        .reduce => |red| visitor.use(red.vector),
        .splat => |sp| visitor.use(sp.scalar),
        .matmul => |mmv| {
            visitor.use(mmv.a);
            visitor.use(mmv.b);
            visitor.use(mmv.c);
        },
        .struct_new => |sn| for (func.valueList(sn.fields)) |f| visitor.use(f),
        .call => |c| for (func.valueList(c.args)) |a| visitor.use(a),
        .call_indirect => |c| {
            visitor.use(c.target);
            for (func.valueList(c.args)) |a| visitor.use(a);
        },
        .@"if" => |cf| {
            visitor.use(cf.cond);
            for (func.blockArgs(cf.then)) |a| visitor.use(a);
            for (func.blockArgs(cf.@"else")) |a| visitor.use(a);
        },
    }
}

fn visitTermUses(func: *const Function, term: Terminator, visitor: anytype) void {
    switch (term) {
        .ret => |r| for (r.slice()) |vv| visitor.use(vv),
        .jump => |j| for (func.blockArgs(j)) |a| visitor.use(a),
    }
}

fn setUsed(row: []bool, v: Value) void {
    row[@backingInt(v)] = true;
}

fn markUsedBitset(func: *const Function, inst: ir.function.Inst, row: []bool) void {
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
        .load => |ld| setUsed(row, ld.ptr),
        .store => |st| {
            setUsed(row, st.value);
            setUsed(row, st.ptr);
        },
        .prefetch => {}, // dropped at emission, no register read here
        .va_start => |vs| setUsed(row, vs.list),
        .va_arg => |va| setUsed(row, va.list),
        .va_end => |ve| setUsed(row, ve.list),
        .dot => |d| {
            setUsed(row, d.acc);
            setUsed(row, d.a);
            setUsed(row, d.b);
        },
        .reduce => |red| setUsed(row, red.vector),
        .splat => |sp| setUsed(row, sp.scalar),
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

const testing = std.testing;

test "compiles a vertex shader: attribute load, compute, attribute store, exit" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();

    // A vertex input attribute, tagged with its slot, incremented and
    // written to the clip-space position output.
    const in = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const one = try func.appendInst(b, f32_t, .{ .fconst = 1.0 });
    const sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = in, .rhs = one } });
    const out_ptr = try func.appendInst(b, i32_t, .{ .iconst = 0 }); // the position output slot
    try func.addAttr(.{ .value = out_ptr }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "out_attr", .value = .{ .int = encode.ATTR_POSITION } } });
    try func.appendStore(b, sum, out_ptr);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .vertex, nvidia_abi);
    defer kernel.deinit(allocator);

    // The sequence is: ALD (attribute fetch), FADD, AST (write position), EXIT.
    //
    // The FADD is the IMMEDIATE form (0x421), not the register form (0x221): the 1.0 is a
    // constant, so `foldConstantsToImm` moves it into the instruction and no MOV
    // materializes it. `encode.faddImm` explains why an immediate FADD carries form 2.
    var has_ald = false;
    var has_fadd = false;
    var has_ast = false;
    var has_exit = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x321 => has_ald = true,
            0x421 => has_fadd = true,
            0x322 => has_ast = true,
            0x94d => has_exit = true,
            else => {},
        }
    }
    try testing.expect(has_ald and has_fadd and has_ast and has_exit);
}

test "graphics: a UBO pointer param loads its address from constant bank (LDC), then LDG" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    // Entry params, in graphics order: a vertex input attribute scalar,
    // then a UBO base pointer (a `ptr`, untagged, exactly what the SPIR-V
    // lowering appends for a uniform block). The body loads a uniform
    // float through the UBO pointer, adds the input, and writes the
    // clip-space position output.
    const in = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const ubo = try func.appendBlockParam(b, ptr_t);
    const uval = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = ubo } });
    const sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = in, .rhs = uval } });
    const out_ptr = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = out_ptr }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "out_attr", .value = .{ .int = encode.ATTR_POSITION } } });
    try func.appendStore(b, sum, out_ptr);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .vertex, nvidia_abi);
    defer kernel.deinit(allocator);

    // The prologue must source the UBO pointer from the constant bank (ONE LDC.64 for the
    // whole 64-bit address), and the body must LDG through it, plus do an ALD for the
    // input.
    var ldc_count: usize = 0;
    var has_ldg = false;
    var has_ald = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0xb82 => ldc_count += 1, // LDC (constant-bank load)
            0x981 => has_ldg = true, // LDG (global load through the UBO pointer)
            0x321 => has_ald = true, // ALD (the input attribute)
            else => {},
        }
    }
    try testing.expectEqual(@as(usize, 1), ldc_count); // one LDC.64 for the whole address
    try testing.expect(has_ldg);
    try testing.expect(has_ald);
    // The LDC reads the whole address at graphics_ubo_cb_base.
    i = 0;
    var first_ldc_off: ?u16 = null;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0xb82) {
            first_ldc_off = @truncate(kernel.code[i + 1] >> 6);
            break;
        }
    }
    try testing.expectEqual(@as(u16, encode.graphics_ubo_cb_base), first_ldc_off.?);
}

test "graphics: gl_VertexIndex sources from S2R and pulls a vec from a UBO array (no attribute)" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    // Entry params, in vertex-pulling order with no attribute inputs: the
    // gl_VertexIndex builtin (i32, tagged with the vertex_index builtin), then the
    // UBO base pointer. The body computes
    // &u.pos[gl_VertexIndex] = base + index*stride, loads a float through
    // it, and writes the clip-space position output. This is exactly the
    // IR the SPIR-V lowering produces for `u.pos[gl_VertexIndex]` with a
    // zero-attribute pipeline.
    const vi = try func.appendBlockParam(b, i32_t);
    try gpu.attrs.setBuiltin(&func, vi, .vertex_index);
    const ubo = try func.appendBlockParam(b, ptr_t);
    const stride = try func.appendInst(b, i32_t, .{ .iconst = 16 }); // std140 vec4 stride
    const off = try func.appendInst(b, i32_t, .{ .arith = .{ .op = .mul, .lhs = vi, .rhs = stride } });
    const elem_ptr = try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = ubo, .rhs = off } });
    const uval = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = elem_ptr } });
    const out_ptr = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = out_ptr }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "out_attr", .value = .{ .int = encode.ATTR_POSITION } } });
    try func.appendStore(b, uval, out_ptr);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .vertex, nvidia_abi);
    defer kernel.deinit(allocator);

    // This must source gl_VertexIndex through ALD a[ATTR_VERTEX_ID] (the
    // DA-delivered vertex-ID attribute), scale it (IMAD index*stride), load
    // the UBO pointer (one LDC.64), and LDG through base+offset. The only ALD
    // is the vertex-ID read. There is no vertex attribute, since the vertex
    // shader pulls from the UBO, not a vertex buffer.
    var has_ald_vid = false;
    var has_imad = false;
    var ldc_count: usize = 0;
    var has_ldg = false;
    var ald_count: usize = 0;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x321 => { // ALD
                ald_count += 1;
                if ((kernel.code[i + 1] >> 8) & 0x3ff == encode.ATTR_VERTEX_ID) has_ald_vid = true;
            },
            0x824 => has_imad = true, // IMAD with an immediate scale (base 0x024 | imm form)
            0xb82 => ldc_count += 1,
            0x981 => has_ldg = true,
            else => {},
        }
    }
    try testing.expect(has_ald_vid);
    try testing.expect(has_imad);
    // ONE LDC.64 reads the whole UBO address. It was two 32-bit LDCs before.
    try testing.expectEqual(@as(usize, 1), ldc_count);
    try testing.expect(has_ldg);
    try testing.expectEqual(@as(usize, 1), ald_count); // only the vertex-id ALD, no attribute fetch
}

test "compiles a kernel: load params, multiply-add, store, exit" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const prod = try func.appendInst(b, t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
    const sum = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = prod, .rhs = x } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // Prologue: ONE LDC.64 for the output pointer plus two scalar LDCs equals 3
    // instructions, then IMAD, STG, EXIT equals 6 instructions total (24 dwords).
    // The output pointer took two LDCs of its own before.
    //
    // THE ADD IS GONE, and that is the contraction: `x * y + x` is one IMAD, whose addend
    // field held RZ while the sum needed a separate IADD3. This test read 7 instructions
    // with an IADD3 after the IMAD before `FmaFold` existed.
    try testing.expectEqual(@as(usize, 6), bodyLen(kernel.code));
    try testing.expectEqual(@as(u32, 0xb82), kernel.code[0] & 0xfff); // first LDC
    // The first LDC reads the whole output pointer at the ABI's parameter base.
    try testing.expectEqual(
        @as(u32, nvidia_abi.param_base),
        @as(u32, @as(u16, @truncate(kernel.code[1] >> 6)) & 0xffff),
    );

    // The instruction words: LDC.64, LDC, LDC, IMAD, STG, EXIT.
    const op = struct {
        fn at(code: []const u32, i: usize) u32 {
            return code[i * 4] & 0xfff;
        }
    }.at;
    try testing.expectEqual(@as(u32, 0xb82), op(kernel.code, 2)); // last param LDC
    try testing.expectEqual(@as(u32, 0x224), op(kernel.code, 3)); // IMAD (base 0x024 | reg form)
    try testing.expectEqual(@as(u32, 0x986), op(kernel.code, 4)); // STG
    try testing.expectEqual(@as(u32, 0x94d), op(kernel.code, 5)); // EXIT
    // The addend is x, not RZ. A plain multiply leaves RZ there, so this field is the
    // whole difference between a contracted IMAD and the multiply it grew out of.
    try testing.expectEqual(gprOfCompiled(&func, x, .{}), regAt(kernel.code, 3, 64));
}

// The opcodes the contraction tests below read, as `opAt` sees them: the 9-bit NAK base
// ORed with the source form in bits 9..11. Form 1 is a register second source and form 4 a
// 32-bit immediate one. See `encode.alu` and `encode.aluImm`.
const FMUL_REG: u32 = 0x220;
const FMUL_IMM: u32 = 0x820;
const FADD_REG: u32 = 0x221;
const FFMA_REG: u32 = 0x223;
const FFMA_IMM: u32 = 0x823;
/// The addend-immediate FFMA, `FFMA Rd, Ra, Rb, imm`: form 2 keeps the multiplier
/// REGISTER at bits 64..71 and moves the 32-bit addend into bits 32..63. `ffmaAddendImm`
/// emits it, and it is the form the hoisted-multiplier contraction produces.
const FFMA_ADD_IMM: u32 = 0x423;
const IMAD_REG: u32 = 0x224;
const IMAD_IMM: u32 = 0x824;
const IADD3_REG: u32 = 0x210;
/// FADD against an immediate is NOT form 4. `encode.faddImm` goes through `aluImm2`, which
/// carries the 32-bit value in the srcC slot and sets form 2, so the low 12 bits read
/// `0x021 | 2 << 9`. Reading it as 0x821 finds nothing at all and every count comes back
/// zero, which is a test that passes for the wrong reason.
const FADD_IMM: u32 = 0x421;
const MOV_IMM: u32 = 0x802;
const ISETP_REG: u32 = 0x20c;

/// How many instructions in a compiled kernel carry opcode `want`.
fn countOp(code: []const u32, want: u32) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i * 4 < code.len) : (i += 1) {
        if (opAt(code, i) == want) n += 1;
    }
    return n;
}

/// The single instruction with opcode `want` AND 32-bit immediate `imm`, failing when
/// there is not exactly one. One MOV32I is told from the next only by the constant it
/// writes, since a kernel materializes several, so the hoist tests match on both halves.
fn onlyOpWithImm(code: []const u32, want: u32, imm: u32) !usize {
    var found: ?usize = null;
    var i: usize = 0;
    while (i * 4 < code.len) : (i += 1) {
        if (opAt(code, i) == want and immAt(code, i) == imm) {
            try testing.expect(found == null); // exactly one, never two
            found = i;
        }
    }
    return found orelse error.NotFound;
}

/// A three-parameter scalar kernel `out = f(p0, p1, p2)`, where `body` builds the value to
/// return out of the three parameters. Every contraction test has this shape.
fn buildTernaryKernel(
    func: *Function,
    ty: ir.types.Type,
    body: *const fn (*Function, Block, Value, Value, Value) anyerror!Value,
) !struct { a: Value, b: Value, c: Value } {
    const blk = try func.appendBlock();
    const a = try func.appendBlockParam(blk, ty);
    const b = try func.appendBlockParam(blk, ty);
    const c = try func.appendBlockParam(blk, ty);
    const r = try body(func, blk, a, b, c);
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(r) });
    return .{ .a = a, .b = b, .c = c };
}

fn mulThenAdd(func: *Function, blk: Block, a: Value, b: Value, c: Value) anyerror!Value {
    const ty = func.valueType(a);
    const p = try func.appendInst(blk, ty, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    return func.appendInst(blk, ty, .{ .arith = .{ .op = .add, .lhs = p, .rhs = c } });
}

fn addThenMul(func: *Function, blk: Block, a: Value, b: Value, c: Value) anyerror!Value {
    const ty = func.valueType(a);
    const p = try func.appendInst(blk, ty, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    return func.appendInst(blk, ty, .{ .arith = .{ .op = .add, .lhs = c, .rhs = p } });
}

test "a float multiply-add contracts into ONE FFMA that names all three operands" {
    // `a * b + c`. The pair it replaces is an FMUL and then an FADD: two instructions and
    // two dependent latencies where the hardware fuses both into one.
    //
    // COUNTING OPCODES IS NOT ENOUGH. An FFMA whose operand fields name the wrong
    // registers is shorter AND wrong, so every field is checked against the register the
    // allocator really gave that value.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const p = try buildTernaryKernel(&func, f32_t, mulThenAdd);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FMUL_REG));
    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FADD_REG));
    const at = try onlyOpAt(kernel.code, FFMA_REG);
    try testing.expectEqual(gprOfCompiled(&func, p.a, .{}), regAt(kernel.code, at, 24));
    try testing.expectEqual(gprOfCompiled(&func, p.b, .{}), regAt(kernel.code, at, 32));
    try testing.expectEqual(gprOfCompiled(&func, p.c, .{}), regAt(kernel.code, at, 64));
}

/// One `acc = acc * mul + add` step of a test loop body. See `buildHoistLoop`.
const HoistStep = struct {
    /// The multiplier and the addend. A float loop reads them as they stand, and an
    /// integer loop truncates them, so an integer test passes whole numbers.
    mul: f64,
    add: f64,
};

/// The `arith_imm` payload for a constant, exactly as `foldConstantsToImm` writes it: an
/// integer as it stands, and a float as its IEEE-754 binary32 bit pattern.
fn hoistImm(float: bool, v: f64) i64 {
    if (!float) return @intFromFloat(v);
    return @as(i64, @as(u32, @bitCast(@as(f32, @floatCast(v)))));
}

/// One `acc = acc * mul + add` as the two `arith_imm` instructions the backend sees.
///
/// THE CONSTANTS GO STRAIGHT INTO THE IMMEDIATE FIELDS, and no `fconst` instruction is
/// built. `foldConstantsToImm` would reach the same `arith_imm` from an `fconst` plus an
/// `arith`, but it leaves the `fconst` behind with no reader, and a dead `fconst` still
/// emits a MOV32I of THE SAME constant. The hoist tests count MOV32I by its value, so that
/// second MOV would make every count ambiguous. See the note in `commitHoists`.
fn hoistStepInsts(func: *Function, blk: Block, ty: ir.types.Type, float: bool, acc: Value, s: HoistStep) !Value {
    const m = try func.appendInst(blk, ty, .{ .arith_imm = .{ .op = .mul, .lhs = acc, .imm = hoistImm(float, s.mul) } });
    return func.appendInst(blk, ty, .{ .arith_imm = .{ .op = .add, .lhs = m, .imm = hoistImm(float, s.add) } });
}

/// A counted loop `while (t < trips) { for each step: acc = acc * mul + add }`, returning
/// the accumulator.
///
/// EVERY HOIST TEST NEEDS A LOOP, because a single site outside one is refused on purpose:
/// there the prologue MOV only breaks even and the register is lost for nothing. See
/// `commitHoists`.
fn buildHoistLoop(func: *Function, float: bool, steps: []const HoistStep) !void {
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const ty = if (float) try func.types.intern(.{ .float = .f32 }) else i32_t;

    const entry = try func.appendBlock();
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();

    const trips = try func.appendBlockParam(entry, i32_t);
    const seed = try func.appendBlockParam(entry, ty);
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    try func.setJump(entry, head, &.{ zero, seed });

    const t = try func.appendBlockParam(head, i32_t);
    const acc_in = try func.appendBlockParam(head, ty);
    const more = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = t, .rhs = trips } });
    try func.appendIf(head, more, .{ .target = body }, .{ .target = done, .args = &.{acc_in} });

    var acc = acc_in;
    for (steps) |s| acc = try hoistStepInsts(func, body, ty, float, acc, s);
    const next = try func.appendInst(body, i32_t, .{ .arith_imm = .{ .op = .add, .lhs = t, .imm = 1 } });
    try func.setJump(body, head, &.{ next, acc });

    const out = try func.appendBlockParam(done, ty);
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(out) });
}

/// A single-block kernel that runs `x * mul + add` on each element of `steps`, chained.
/// The straight-line counterpart of `buildHoistLoop`.
fn buildHoistLine(func: *Function, steps: []const HoistStep) !void {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const blk = try func.appendBlock();
    var acc = try func.appendBlockParam(blk, f32_t);
    for (steps) |s| acc = try hoistStepInsts(func, blk, f32_t, true, acc, s);
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(acc) });
}

test "`a * k1 + k2` fuses against a constant the PROLOGUE materializes ONCE" {
    // THE SHAPE THE WHOLE HOIST EXISTS FOR. `x * 0.9 + 0.05` carries a constant on BOTH
    // sides, and one fused instruction encodes exactly one of them, so this stayed an
    // FMUL and an FADD however hot the loop was. ptxas hoists the MULTIPLIER 0.9 into a
    // register ahead of the loop and issues `FFMA Rd, Ra, Rk, 0.05`, the form-2 operand
    // order with the addend as the immediate, and this is that.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLoop(&func, true, &.{.{ .mul = 0.9, .add = 0.05 }});

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const mov = try onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.9)));
    const at = try onlyOpAt(kernel.code, FFMA_ADD_IMM);
    // THE MOV IS OUTSIDE THE LOOP, which is the only reason the fused form is shorter than
    // the pair it replaced. `mov < at` alone would not say that, since a MOV at the top of
    // the body also precedes the FFMA. The loop-head compare does say it: the head runs
    // once per trip and the MOV stands ahead of it, so the MOV runs once per thread.
    const isetp = try onlyOpAt(kernel.code, ISETP_REG);
    try testing.expect(mov < isetp);
    // The addend stays in the immediate field, at bits 32..63.
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.05))), immAt(kernel.code, at));
    // The FFMA's multiplier, at bits 64..71, is the register the MOV wrote, at 16..23.
    try testing.expectEqual(regAt(kernel.code, mov, 16), regAt(kernel.code, at, 64));
    // Neither half of the pair survives.
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FADD_IMM));
}

test "sixteen multiply-adds that share one constant share ONE register and ONE MOV" {
    // DEDUPLICATION. Sixteen sites scaling by 0.9 must find one table entry, so the loop
    // body is sixteen FFMA and the prologue is one MOV. Sixteen MOVs would cost sixteen
    // registers and would not shorten the body at all.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const steps: [16]HoistStep = @splat(.{ .mul = 0.9, .add = 0.05 });
    try buildHoistLoop(&func, true, &steps);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const mov = try onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.9)));
    const reg = regAt(kernel.code, mov, 16);
    try testing.expectEqual(@as(usize, 16), countOp(kernel.code, FFMA_ADD_IMM));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FADD_IMM));
    // All sixteen read the SAME register as their multiplier.
    var i: usize = 0;
    var seen: usize = 0;
    while (i * 4 < kernel.code.len) : (i += 1) {
        if (opAt(kernel.code, i) != FFMA_ADD_IMM) continue;
        try testing.expectEqual(reg, regAt(kernel.code, i, 64));
        seen += 1;
    }
    try testing.expectEqual(@as(usize, 16), seen);
}

test "a single `a * k1 + k2` outside every loop is NOT hoisted" {
    // THE GUARD IN THE OTHER DIRECTION, and a guard that never refuses is not a guard. One
    // site in straight-line code saves one instruction and spends one on the prologue MOV,
    // so it breaks even on the count and loses a register for the whole kernel. It keeps
    // the FMUL and FADD pair.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLine(&func, &.{.{ .mul = 0.9, .add = 0.05 }});

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FFMA_ADD_IMM));
    try testing.expectEqual(@as(usize, 1), countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(@as(usize, 1), countOp(kernel.code, FADD_IMM));
    // Neither constant of the pair earned a register.
    try testing.expectError(error.NotFound, onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.9))));
    try testing.expectError(error.NotFound, onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.05))));
}

test "TWO straight-line sites sharing one constant DO earn the register" {
    // The other arm of the same rule. Two sites save two instructions against the one the
    // prologue MOV spends, so the register pays for itself with no loop at all. The SHARED
    // constant is the multiplier now, so both steps scale by the same 0.9 and add
    // different constants.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLine(&func, &.{ .{ .mul = 0.9, .add = 0.05 }, .{ .mul = 0.9, .add = 0.06 } });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    _ = try onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.9)));
    try testing.expectEqual(@as(usize, 2), countOp(kernel.code, FFMA_ADD_IMM));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FADD_IMM));
}

test "the hoist budget stops at `hoist_reg_cap`, and the rest keep their pair" {
    // REGISTERS ARE NOT FREE. Six distinct multipliers all inside a loop all qualify, and
    // the budget takes the first `hoist_reg_cap` of them. The remainder must come out as
    // the FMUL and FADD pair, not as a fused instruction reading a register nothing wrote.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const steps = [_]HoistStep{
        .{ .mul = 0.9, .add = 0.05 },
        .{ .mul = 0.8, .add = 0.06 },
        .{ .mul = 0.7, .add = 0.07 },
        .{ .mul = 0.6, .add = 0.08 },
        .{ .mul = 0.5, .add = 0.09 },
        .{ .mul = 0.4, .add = 0.10 },
    };
    try buildHoistLoop(&func, true, &steps);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // THE CAP MUST STAND BELOW THE NUMBER OF DISTINCT CONSTANTS HERE, or the budget is
    // never reached and this test proves nothing. The saturating subtraction keeps a
    // raised cap a TEST failure and not a compile error, so the guard still reports.
    try testing.expect(hoist_reg_cap < steps.len);
    const left = steps.len -| hoist_reg_cap;
    try testing.expectEqual(hoist_reg_cap, countOp(kernel.code, FFMA_ADD_IMM));
    try testing.expectEqual(left, countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(left, countOp(kernel.code, FADD_IMM));
}

test "an integer `a * k1 + k2` fuses into IMAD against the same hoisted register" {
    // The integer half of the shape. `IMAD Rd, Ra, imm, Rk` is the same encoding the
    // float path uses, and `foldConstantsToImm` leaves the same two immediates behind.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLoop(&func, false, &.{.{ .mul = 3.0, .add = 7.0 }});

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const mov = try onlyOpWithImm(kernel.code, MOV_IMM, 7);
    // The loop counter increment is an IADD3 with an immediate too, so the multiply-add is
    // told apart by its opcode and not by counting immediates.
    const at = try onlyOpAt(kernel.code, IMAD_IMM);
    try testing.expectEqual(@as(u32, 3), immAt(kernel.code, at));
    try testing.expectEqual(regAt(kernel.code, mov, 16), regAt(kernel.code, at, 64));
}

test "the mixed float shape `a * b + k2` contracts with NO hoisted register" {
    // A VALUE multiplier and a CONSTANT addend. FFMA form 2 carries the addend in the
    // instruction's own immediate field, so this shape fuses with no register and no
    // prologue MOV at all. That is why it contracts in straight-line code, where the
    // both-constant shape is refused: there is no register to pay for.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const blk = try func.appendBlock();
    const a = try func.appendBlockParam(blk, f32_t);
    const b = try func.appendBlockParam(blk, f32_t);
    const prod = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    const sum = try func.appendInst(blk, f32_t, .{ .arith_imm = .{ .op = .add, .lhs = prod, .imm = @as(i64, @as(u32, @bitCast(@as(f32, 0.05)))) } });
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(sum) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // ONE fused instruction, and no pair and no hoisted register anywhere.
    const at = try onlyOpAt(kernel.code, FFMA_ADD_IMM);
    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FMUL_REG));
    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FADD_IMM));
    try testing.expectError(error.NotFound, onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.05))));
    // The multiplier register sits at bits 64..71, the addend at bits 32..63.
    try testing.expectEqual(gprOfCompiled(&func, a, .{}), regAt(kernel.code, at, 24));
    try testing.expectEqual(gprOfCompiled(&func, b, .{}), regAt(kernel.code, at, 64));
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.05))), immAt(kernel.code, at));
}

test "the mixed INTEGER shape `a * b + k2` still hoists its addend" {
    // IMAD has no immediate addend, so the integer half of the mixed shape still needs
    // k2 in a register, and the budget still decides. A loop makes the register pay for
    // itself, and the fused instruction is the REGISTER form of IMAD with the hoisted
    // addend at bits 64..71.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();

    const trips = try func.appendBlockParam(entry, i32_t);
    const seed = try func.appendBlockParam(entry, i32_t);
    const scale = try func.appendBlockParam(entry, i32_t);
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    try func.setJump(entry, head, &.{ zero, seed });

    const t = try func.appendBlockParam(head, i32_t);
    const acc_in = try func.appendBlockParam(head, i32_t);
    const more = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = t, .rhs = trips } });
    try func.appendIf(head, more, .{ .target = body }, .{ .target = done, .args = &.{acc_in} });

    const m = try func.appendInst(body, i32_t, .{ .arith = .{ .op = .mul, .lhs = acc_in, .rhs = scale } });
    const acc = try func.appendInst(body, i32_t, .{ .arith_imm = .{ .op = .add, .lhs = m, .imm = 7 } });
    const next = try func.appendInst(body, i32_t, .{ .arith_imm = .{ .op = .add, .lhs = t, .imm = 1 } });
    try func.setJump(body, head, &.{ next, acc });

    const out = try func.appendBlockParam(done, i32_t);
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(out) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const mov = try onlyOpWithImm(kernel.code, MOV_IMM, 7);
    const at = try onlyOpAt(kernel.code, IMAD_REG);
    // The register multiplier sits at bits 32..39 and the hoisted addend at 64..71.
    try testing.expectEqual(gprOfCompiled(&func, scale, .{}), regAt(kernel.code, at, 32));
    try testing.expectEqual(regAt(kernel.code, mov, 16), regAt(kernel.code, at, 64));
}

test "contract_fma = false hoists nothing and keeps the FMUL and FADD pair" {
    // ONE SWITCH TURNS OFF THE WHOLE TRANSFORM, the hoisted register included. A caller
    // isolating a codegen question must get the kernel it would have got before any of
    // this existed, and a stray MOV32I in the prologue would not be that.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLoop(&func, true, &.{ .{ .mul = 0.9, .add = 0.05 }, .{ .mul = 0.8, .add = 0.05 } });

    var kernel = try compileKernelOpts(allocator, &func, nvidia_abi, .{ .contract_fma = false });
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(usize, 0), countOp(kernel.code, FFMA_ADD_IMM));
    try testing.expectEqual(@as(usize, 2), countOp(kernel.code, FMUL_IMM));
    try testing.expectEqual(@as(usize, 2), countOp(kernel.code, FADD_IMM));
    try testing.expectError(error.NotFound, onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.9))));
    try testing.expectError(error.NotFound, onlyOpWithImm(kernel.code, MOV_IMM, @bitCast(@as(f32, 0.05))));
}

test "the commuted float form c + a * b contracts, with the same three operands" {
    // Nothing orders an add's operands, so a rule that only reads the left one leaves half
    // the multiply-adds in a real kernel uncontracted.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const p = try buildTernaryKernel(&func, f32_t, addThenMul);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FMUL_REG));
    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FADD_REG));
    const at = try onlyOpAt(kernel.code, FFMA_REG);
    // The multiply keeps its own operands at srcA and srcB. The ADD's other operand is the
    // addend, wherever it stood in the add.
    try testing.expectEqual(gprOfCompiled(&func, p.a, .{}), regAt(kernel.code, at, 24));
    try testing.expectEqual(gprOfCompiled(&func, p.b, .{}), regAt(kernel.code, at, 32));
    try testing.expectEqual(gprOfCompiled(&func, p.c, .{}), regAt(kernel.code, at, 64));
}

test "an integer multiply-add contracts into IMAD, with the addend where RZ stood" {
    // This costs nothing to encode. A plain integer `.mul` ALREADY emits
    // `IMAD dst, a, b, RZ`, so contraction is the addend field holding the add's other
    // operand instead of the zero register.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const p = try buildTernaryKernel(&func, i32_t, mulThenAdd);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(?usize, null), findOp(kernel.code, IADD3_REG));
    const at = try onlyOpAt(kernel.code, IMAD_REG);
    try testing.expectEqual(gprOfCompiled(&func, p.a, .{}), regAt(kernel.code, at, 24));
    try testing.expectEqual(gprOfCompiled(&func, p.b, .{}), regAt(kernel.code, at, 32));
    const addend = regAt(kernel.code, at, 64);
    try testing.expectEqual(gprOfCompiled(&func, p.c, .{}), addend);
    try testing.expect(addend != encode.RZ); // the uncontracted multiply's addend
}

test "a constant-scale multiply-add contracts into the IMMEDIATE FFMA and IMAD forms" {
    // `x * k + y`, where the scale is a compile-time constant. `foldConstantsToImm` has
    // already put the constant in the multiply's immediate field, and FFMA and IMAD both
    // read a 32-bit immediate multiplier beside a register addend. This is the shape
    // `base + index * stride` takes, which every array walk writes.
    const allocator = testing.allocator;
    const Case = struct { float: bool, want: u32, imm: u32 };
    for ([_]Case{
        .{ .float = true, .want = FFMA_IMM, .imm = @bitCast(@as(f32, 0.5)) },
        .{ .float = false, .want = IMAD_IMM, .imm = 4 },
    }) |case| {
        var func = Function.init(allocator);
        defer func.deinit();
        const ty = if (case.float)
            try func.types.intern(.{ .float = .f32 })
        else
            try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const blk = try func.appendBlock();
        const x = try func.appendBlockParam(blk, ty);
        const y = try func.appendBlockParam(blk, ty);
        const k = if (case.float)
            try func.appendInst(blk, ty, .{ .fconst = 0.5 })
        else
            try func.appendInst(blk, ty, .{ .iconst = 4 });
        const scaled = try func.appendInst(blk, ty, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = k } });
        const sum = try func.appendInst(blk, ty, .{ .arith = .{ .op = .add, .lhs = scaled, .rhs = y } });
        func.setTerminator(blk, .{ .ret = ir.function.Ret.one(sum) });

        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        defer kernel.deinit(allocator);

        try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FMUL_IMM));
        const at = try onlyOpAt(kernel.code, case.want);
        try testing.expectEqual(gprOfCompiled(&func, x, .{}), regAt(kernel.code, at, 24));
        try testing.expectEqual(case.imm, immAt(kernel.code, at)); // the scale, at bits 32..63
        try testing.expectEqual(gprOfCompiled(&func, y, .{}), regAt(kernel.code, at, 64));
    }
}

test "a multiply read TWICE keeps its own FMUL, and neither add contracts" {
    // THE GUARD IN THE OTHER DIRECTION. Contracting a multiply with two readers would put
    // the multiply inside one add and leave the second reader with a register nothing ever
    // writes. A guard that never refuses is not a guard, so this proves it refuses.
    //
    // `p = a * b; s = p + c; out = s + p`. p has two readers.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const blk = try func.appendBlock();
    const a = try func.appendBlockParam(blk, f32_t);
    const b = try func.appendBlockParam(blk, f32_t);
    const c = try func.appendBlockParam(blk, f32_t);
    const prod = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    const s = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .add, .lhs = prod, .rhs = c } });
    const out = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = prod } });
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(out) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FFMA_REG));
    const mul_at = try onlyOpAt(kernel.code, FMUL_REG);
    try testing.expectEqual(gprOfCompiled(&func, a, .{}), regAt(kernel.code, mul_at, 24));
    try testing.expectEqual(gprOfCompiled(&func, b, .{}), regAt(kernel.code, mul_at, 32));
    // Both adds are still there, in their own instructions.
    var adds: usize = 0;
    var i: usize = 0;
    while (i * 4 < kernel.code.len) : (i += 1) {
        if (opAt(kernel.code, i) == FADD_REG) adds += 1;
    }
    try testing.expectEqual(@as(usize, 2), adds);
}

test "a multiply in ANOTHER block is not contracted into the add that reads it" {
    // The operand registers of the multiply have to survive as far as the add, and this
    // backend only extends live ranges inside the block it scans. A multiply reached
    // through a branch can be executed a different number of times from the add, so
    // folding it across the edge would move work onto a path that never ran it.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, f32_t);
    const b = try func.appendBlockParam(entry, f32_t);
    const c = try func.appendBlockParam(entry, f32_t);
    const tail = try func.appendBlock();
    const prod = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    try func.setJump(entry, tail, &.{});
    const sum = try func.appendInst(tail, f32_t, .{ .arith = .{ .op = .add, .lhs = prod, .rhs = c } });
    func.setTerminator(tail, .{ .ret = ir.function.Ret.one(sum) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FFMA_REG));
    _ = try onlyOpAt(kernel.code, FMUL_REG);
    _ = try onlyOpAt(kernel.code, FADD_REG);
}

test "no_contract keeps separate float rounding and integer IMAD" {
    const allocator = testing.allocator;
    for ([_]bool{ true, false }) |float| {
        var func = Function.init(allocator);
        defer func.deinit();
        const ty = try func.types.intern(if (float) .{ .float = .f32 } else .{ .int = .{ .signedness = .signed, .bits = 32 } });
        _ = try buildTernaryKernel(&func, ty, mulThenAdd);
        try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        defer kernel.deinit(allocator);
        if (float) {
            _ = try onlyOpAt(kernel.code, FMUL_REG);
            _ = try onlyOpAt(kernel.code, FADD_REG);
            try testing.expectEqual(@as(?usize, null), findOp(kernel.code, FFMA_REG));
        } else {
            _ = try onlyOpAt(kernel.code, IMAD_REG);
            try testing.expectEqual(@as(?usize, null), findOp(kernel.code, IADD3_REG));
        }
    }
}

test "contract_fma = false emits the FMUL and FADD pair, and nothing fuses" {
    // The default is ON, matching nvcc's `-fmad=true`. This proves the switch is real: the
    // SAME function compiled with contraction off keeps both instructions, so a caller
    // that needs the two-rounding answer can have it. See `Options.contract_fma`.
    const allocator = testing.allocator;
    const cases = [_]struct { options: Options, fused: bool }{
        .{ .options = .{}, .fused = true },
        .{ .options = .{ .contract_fma = false }, .fused = false },
    };
    for (cases) |case| {
        var func = Function.init(allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        _ = try buildTernaryKernel(&func, f32_t, mulThenAdd);

        var kernel = try compileKernelOpts(allocator, &func, nvidia_abi, case.options);
        defer kernel.deinit(allocator);

        if (case.fused) {
            _ = try onlyOpAt(kernel.code, FFMA_REG);
            try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FMUL_REG));
            try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FADD_REG));
        } else {
            try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FFMA_REG));
            _ = try onlyOpAt(kernel.code, FMUL_REG);
            _ = try onlyOpAt(kernel.code, FADD_REG);
        }
    }
}

test "a SUBTRACT is left alone: no negate bit is guessed at" {
    // `a * b - c` is fusible on the hardware, and so is `c - a * b`, but the two negate
    // DIFFERENT sources and this encoder has no tested negate modifier for FFMA. A wrong
    // negate bit returns a wrong number with no diagnostic, so the pair stands until the
    // bits are read out of a real ptxas encoding. This test states that choice, so a later
    // change that adds the negate has to come here and say so.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const blk = try func.appendBlock();
    const a = try func.appendBlockParam(blk, f32_t);
    const b = try func.appendBlockParam(blk, f32_t);
    const c = try func.appendBlockParam(blk, f32_t);
    const prod = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
    const diff = try func.appendInst(blk, f32_t, .{ .arith = .{ .op = .sub, .lhs = prod, .rhs = c } });
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(diff) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, FFMA_REG));
    _ = try onlyOpAt(kernel.code, FMUL_REG);
    // FADD with the srcB negate bit (63) set is the subtract. See `encode.fsub`.
    const at = try onlyOpAt(kernel.code, FADD_REG);
    try testing.expectEqual(@as(u32, 1), (kernel.code[at * 4 + 1] >> 31) & 1);
}

test "the emitted LDC offsets match the offsets LaunchInfo reports" {
    // The whole point of LaunchInfo is that a runtime can build a parameter buffer without
    // reading the instruction stream. If codegen and the metadata ever disagree, the runtime
    // writes a parameter where the kernel does not read it, and the failure is silent garbage
    // rather than an error. This decodes the real LDC offsets back out of the SASS and
    // compares them.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const buf = try func.appendBlockParam(b, ptr_t);
    const n = try func.appendBlockParam(b, i32_t);
    const loaded = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = buf } });
    const sum = try func.appendInst(b, i32_t, .{ .arith = .{ .op = .add, .lhs = loaded, .rhs = n } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // Collect the static offset field of every LDC in the stream, in order.
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(allocator);
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff != 0xb82) continue;
        try offsets.append(allocator, @as(u16, @truncate(kernel.code[i + 1] >> 6)) & 0xffff);
    }

    // The output pointer is ONE LDC.64, then the buffer pointer is ONE LDC.64, then the
    // scalar. Each pointer took two LDCs before, so this was five.
    try testing.expectEqual(@as(usize, 3), offsets.items.len);
    try testing.expectEqual(@as(usize, 2), kernel.launch.params.len);

    const base = nvidia_abi.param_base;
    try testing.expectEqual(base + kernel.launch.params[0].offset, offsets.items[1]);
    try testing.expectEqual(base + kernel.launch.params[1].offset, offsets.items[2]);

    // The reported block size is the declared default, and the pointer is global in M1.
    try testing.expectEqual([3]u32{ 1, 1, 1 }, kernel.launch.block);
    try testing.expectEqual(@as(u32, 0), kernel.launch.shared_bytes);
    try testing.expectEqual(gpu.AddressSpace.global, kernel.launch.params[0].kind.pointer);
    try testing.expectEqual(@as(u8, 4), kernel.launch.params[1].kind.scalar);
}

test "a graphics builtin on a compute kernel is rejected, not miscompiled" {
    // Regression: isInvocationId fired on ANY builtin attribute and compiled every tagged
    // parameter into the global-id sequence, so a graphics builtin silently became gid.x.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, t);
    try gpu.attrs.setBuiltin(&func, v, .vertex_index);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "the register count covers the two GPRs the hardware reserves" {
    // Regression, measured on Blackwell (GB10) silicon: the hardware keeps the top two GPRs of
    // each thread's allocation, dropping writes and reading zero with NO fault. A launch
    // descriptor built from a count that omits them loses the kernel's highest registers and
    // computes silent garbage.
    //
    // The granularity rounding hides this for most values, so the cases that matter are the
    // ones where the used count already sits on or just under a multiple of 8.
    try testing.expectEqual(@as(u32, 16), regCount(0)); // the 16 floor dominates
    try testing.expectEqual(@as(u32, 16), regCount(13)); // used 14, +2 = 16, exactly fits
    try testing.expectEqual(@as(u32, 24), regCount(14)); // used 15, +2 = 17: the old code gave 16
    try testing.expectEqual(@as(u32, 24), regCount(15)); // used 16, +2 = 18: the old code gave 16
    try testing.expectEqual(@as(u32, 32), regCount(22)); // used 23, +2 = 25: the old code gave 24

    // Every register the allocator may hand out stays inside the reported count, with the two
    // reserved registers still free above it. This is the property the launch depends on.
    var reg: u8 = 0;
    while (reg < 200) : (reg += 1) {
        try testing.expect(regCount(reg) >= @as(u32, reg) + 1 + hw_reserved_regs);
    }
}

test "an f16 function is rejected cleanly, not miscompiled as f64" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .float = .f16 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, t);
    const y = try func.appendBlockParam(b, t);
    const sum = try func.appendInst(b, t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = y } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(sum) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

fn buildLowFloatFixture(allocator: std.mem.Allocator, format: ir.low_float.Format, decode_direction: bool, later_failure: bool) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const payload_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = format.payloadBits() } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const source = try func.appendBlockParam(block, if (decode_direction) payload_t else f32_t);
    const conversion: ir.function.LowFloatConvert = .{ .value = source, .format = format };
    const result = try func.appendInst(block, if (decode_direction) f32_t else payload_t, if (decode_direction) .{ .decode_low_float = conversion } else .{ .encode_low_float = conversion });
    try func.addAttr(.{ .inst = func.definingInst(result).? }, .{ .custom = .{ .namespace = "debug", .key = "line", .value = .{ .int = 44 } } });
    try func.addAttr(.{ .value = result }, .{ .custom = .{ .namespace = "test", .key = "preserve", .value = .flag } });
    if (later_failure) try func.appendBarrier(block, .subgroup);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

const ComputeFunnel = enum { kernel, kernel_opts, shader, shader_opts };

fn compileComputeFunnel(allocator: std.mem.Allocator, func: *Function, funnel: ComputeFunnel) Error!Kernel {
    return switch (funnel) {
        .kernel => compileKernel(allocator, func, nvidia_abi),
        .kernel_opts => compileKernelOpts(allocator, func, nvidia_abi, .{}),
        .shader => compileShader(allocator, func, .compute, nvidia_abi),
        .shader_opts => compileShaderOpts(allocator, func, .compute, nvidia_abi, .{}),
    };
}

test "all NVIDIA compute funnels expand every low float conversion without mutating callers" {
    const allocator = testing.allocator;
    inline for (std.enums.values(ir.low_float.Format)) |format| inline for (.{ true, false }) |decode_direction| {
        var baseline_code: ?[]u32 = null;
        defer if (baseline_code) |code| allocator.free(code);
        inline for (std.enums.values(ComputeFunnel)) |funnel| {
            var func = try buildLowFloatFixture(allocator, format, decode_direction, false);
            defer func.deinit();
            const text_before = try std.fmt.allocPrint(allocator, "{f}", .{func});
            defer allocator.free(text_before);
            const bits_before = try ir.bitcode.encode(allocator, &func);
            defer allocator.free(bits_before);
            var kernel = try compileComputeFunnel(allocator, &func, funnel);
            defer kernel.deinit(allocator);
            try testing.expect(kernel.code.len != 0);
            if (baseline_code) |code| {
                try testing.expectEqualSlices(u32, code, kernel.code);
            } else {
                baseline_code = try allocator.dupe(u32, kernel.code);
            }
            const text_after = try std.fmt.allocPrint(allocator, "{f}", .{func});
            defer allocator.free(text_after);
            const bits_after = try ir.bitcode.encode(allocator, &func);
            defer allocator.free(bits_after);
            try testing.expectEqualStrings(text_before, text_after);
            try testing.expectEqualSlices(u8, bits_before, bits_after);

            var expanded = try func.clone(allocator);
            defer expanded.deinit();
            try testing.expect(try ir.expand.expandLowFloat(allocator, &expanded));
            var diags = try ir.verify.verify(allocator, &expanded, .low);
            defer diags.deinit();
            try testing.expect(diags.ok());
            for (0..expanded.blockCount()) |block_index| for (expanded.blockInsts(@fromBackingInt(@intCast(block_index)))) |inst| switch (expanded.opcode(inst)) {
                .decode_low_float, .encode_low_float => return error.TestUnexpectedResult,
                else => {},
            };
        }
    };
}

test "NVIDIA compute low float expansion reaches later failure without mutating callers" {
    const allocator = testing.allocator;
    inline for (std.enums.values(ir.low_float.Format)) |format| inline for (.{ true, false }) |decode_direction| {
        var func = try buildLowFloatFixture(allocator, format, decode_direction, true);
        defer func.deinit();
        const text_before = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_before);
        const bits_before = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_before);
        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
        const text_after = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_after);
        const bits_after = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_after);
        try testing.expectEqualStrings(text_before, text_after);
        try testing.expectEqualSlices(u8, bits_before, bits_after);
    };
}

test "NVIDIA graphics keeps every low float conversion unsupported" {
    const allocator = testing.allocator;
    inline for (std.enums.values(ir.low_float.Format)) |format| inline for (.{ true, false }) |decode_direction| {
        var func = try buildLowFloatFixture(allocator, format, decode_direction, false);
        defer func.deinit();
        try testing.expectError(error.Unsupported, compileShader(allocator, &func, .fragment, nvidia_abi));
        try testing.expectError(error.Unsupported, compileShaderOpts(allocator, &func, .vertex, nvidia_abi, .{}));
    };
}

fn buildConvertFixture(allocator: std.mem.Allocator, source_kind: ir.types.TypeKind, result_kind: ir.types.TypeKind, dirty_upper: bool) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const source_t = try func.types.intern(source_kind);
    const result_t = try func.types.intern(result_kind);
    const block = try func.appendBlock();
    const source = try func.appendBlockParam(block, source_t);
    const converted_source = if (dirty_upper) dirty: {
        const bits = source_kind.int.bits;
        break :dirty try func.appendArithImm(block, source_t, .add, source, @as(i64, 1) << @intCast(@min(bits, 31)));
    } else source;
    const result = try func.appendInst(block, result_t, .{ .convert = .{ .value = converted_source } });
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

test "NVIDIA unsigned low width conversions emit exact integer masks" {
    const allocator = testing.allocator;
    const cases = [_]struct { source_bits: u16, result_bits: u16, mask: u32 }{
        .{ .source_bits = 8, .result_bits = 32, .mask = 0xff },
        .{ .source_bits = 16, .result_bits = 32, .mask = 0xffff },
        .{ .source_bits = 32, .result_bits = 8, .mask = 0xff },
        .{ .source_bits = 32, .result_bits = 16, .mask = 0xffff },
    };
    for (cases) |case| {
        var func = try buildConvertFixture(
            allocator,
            .{ .int = .{ .signedness = .unsigned, .bits = case.source_bits } },
            .{ .int = .{ .signedness = .unsigned, .bits = case.result_bits } },
            true,
        );
        defer func.deinit();
        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        defer kernel.deinit(allocator);
        var saw_mask = false;
        var index: usize = 0;
        while (index * 4 < kernel.code.len) : (index += 1) {
            const opcode = opAt(kernel.code, index);
            try testing.expect(opcode != encode.I2F_OPCODE);
            try testing.expect(opcode != encode.F2I_OPCODE);
            if (opcode == 0x812 and immAt(kernel.code, index) == case.mask) saw_mask = true;
        }
        try testing.expect(saw_mask);
    }
}

test "NVIDIA conversion selector keeps its scalar whitelist narrow" {
    const allocator = testing.allocator;
    const int_cases = [_]struct { source: ir.types.Int, result: ir.types.Int }{
        .{ .source = .{ .signedness = .unsigned, .bits = 8 }, .result = .{ .signedness = .unsigned, .bits = 16 } },
        .{ .source = .{ .signedness = .unsigned, .bits = 16 }, .result = .{ .signedness = .unsigned, .bits = 8 } },
        .{ .source = .{ .signedness = .unsigned, .bits = 32 }, .result = .{ .signedness = .unsigned, .bits = 32 } },
        .{ .source = .{ .signedness = .signed, .bits = 8 }, .result = .{ .signedness = .signed, .bits = 32 } },
        .{ .source = .{ .signedness = .signed, .bits = 32 }, .result = .{ .signedness = .signed, .bits = 8 } },
        .{ .source = .{ .signedness = .unsigned, .bits = 64 }, .result = .{ .signedness = .unsigned, .bits = 32 } },
        .{ .source = .{ .signedness = .unsigned, .bits = 32 }, .result = .{ .signedness = .unsigned, .bits = 64 } },
    };
    for (int_cases) |case| {
        var func = try buildConvertFixture(allocator, .{ .int = case.source }, .{ .int = case.result }, false);
        defer func.deinit();
        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }

    const mixed_cases = [_]struct { source: ir.types.TypeKind, result: ir.types.TypeKind }{
        .{ .source = .{ .int = .{ .signedness = .unsigned, .bits = 16 } }, .result = .{ .float = .f32 } },
        .{ .source = .{ .float = .f32 }, .result = .{ .int = .{ .signedness = .unsigned, .bits = 16 } } },
        .{ .source = .{ .float = .f64 }, .result = .{ .int = .{ .signedness = .signed, .bits = 32 } } },
        .{ .source = .{ .float = .f32 }, .result = .{ .float = .f64 } },
    };
    for (mixed_cases) |case| {
        var func = try buildConvertFixture(allocator, case.source, case.result, false);
        defer func.deinit();
        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }

    inline for (.{ std.builtin.Signedness.signed, std.builtin.Signedness.unsigned }) |signedness| {
        var to_float = try buildConvertFixture(allocator, .{ .int = .{ .signedness = signedness, .bits = 32 } }, .{ .float = .f32 }, false);
        defer to_float.deinit();
        var to_float_kernel = try compileKernel(allocator, &to_float, nvidia_abi);
        defer to_float_kernel.deinit(allocator);
        var from_float = try buildConvertFixture(allocator, .{ .float = .f32 }, .{ .int = .{ .signedness = signedness, .bits = 32 } }, false);
        defer from_float.deinit();
        var from_float_kernel = try compileKernel(allocator, &from_float, nvidia_abi);
        defer from_float_kernel.deinit(allocator);
        try testing.expect(to_float_kernel.code.len != 0);
        try testing.expect(from_float_kernel.code.len != 0);
    }

    var vector_func = Function.init(allocator);
    defer vector_func.deinit();
    const u8_t = try vector_func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const u32_t = try vector_func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const v8_t = try vector_func.types.intern(.{ .vector = .{ .len = 4, .elem = u8_t } });
    const v32_t = try vector_func.types.intern(.{ .vector = .{ .len = 4, .elem = u32_t } });
    const block = try vector_func.appendBlock();
    const source = try vector_func.appendBlockParam(block, v8_t);
    const result = try vector_func.appendInst(block, v32_t, .{ .convert = .{ .value = source } });
    vector_func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    if (compileKernel(allocator, &vector_func, nvidia_abi)) |kernel_value| {
        var kernel = kernel_value;
        defer kernel.deinit(allocator);
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expect(err == error.Unsupported or err == error.UnsupportedParamType);
    }
}

fn buildF32DivisionFixture(allocator: std.mem.Allocator, later_failure: bool) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const numerator = try func.appendBlockParam(block, f32_t);
    const denominator = try func.appendBlockParam(block, f32_t);
    const result = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = numerator, .rhs = denominator } });
    try func.addAttr(.{ .inst = func.definingInst(result).? }, .{ .custom = .{ .namespace = "debug", .key = "line", .value = .{ .int = 45 } } });
    try func.addAttr(.{ .value = result }, .{ .custom = .{ .namespace = "test", .key = "division", .value = .flag } });
    if (later_failure) try func.appendBarrier(block, .subgroup);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

fn kernelHasOpcode(kernel: *const Kernel, opcode: u32) bool {
    for (0..kernel.code.len / 4) |index| if (opAt(kernel.code, index) == opcode) return true;
    return false;
}

test "all NVIDIA compute funnels expand exact f32 division without mutating callers" {
    const allocator = testing.allocator;
    var baseline_code: ?[]u32 = null;
    defer if (baseline_code) |code| allocator.free(code);
    inline for (std.enums.values(ComputeFunnel)) |funnel| {
        var func = try buildF32DivisionFixture(allocator, false);
        defer func.deinit();
        const text_before = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_before);
        const bits_before = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_before);
        var kernel = try compileComputeFunnel(allocator, &func, funnel);
        defer kernel.deinit(allocator);
        try testing.expect(!kernelHasOpcode(&kernel, encode.MUFU_OPCODE));
        if (baseline_code) |code| {
            try testing.expectEqualSlices(u32, code, kernel.code);
        } else {
            baseline_code = try allocator.dupe(u32, kernel.code);
        }
        const text_after = try std.fmt.allocPrint(allocator, "{f}", .{func});
        defer allocator.free(text_after);
        const bits_after = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(bits_after);
        try testing.expectEqualStrings(text_before, text_after);
        try testing.expectEqualSlices(u8, bits_before, bits_after);
    }
}

test "NVIDIA exact division preserves callers on later failure and rejects an unexpanded compute preflight" {
    const allocator = testing.allocator;
    var func = try buildF32DivisionFixture(allocator, true);
    defer func.deinit();
    const before = try ir.bitcode.encode(allocator, &func);
    defer allocator.free(before);
    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    const after = try ir.bitcode.encode(allocator, &func);
    defer allocator.free(after);
    try testing.expectEqualSlices(u8, before, after);

    var raw = try buildF32DivisionFixture(allocator, false);
    defer raw.deinit();
    try testing.expectError(error.Unsupported, compileShaderOwned(allocator, &raw, .compute, nvidia_abi, .{}));
}

test "NVIDIA graphics retains reciprocal multiplication for ordinary f32 division" {
    const allocator = testing.allocator;
    inline for (.{ Stage.vertex, Stage.fragment }) |stage| {
        var func = try buildF32DivisionFixture(allocator, false);
        defer func.deinit();
        var kernel = try compileShader(allocator, &func, stage, nvidia_abi);
        defer kernel.deinit(allocator);
        try testing.expect(kernelHasOpcode(&kernel, encode.MUFU_OPCODE));
        try testing.expect(kernelHasOpcode(&kernel, FMUL_REG));
    }
}

fn buildNvFp4Fixture(
    allocator: std.mem.Allocator,
    dequantize: bool,
    block_application: ir.nvfp4.ScaleApplication,
    global_application: ir.nvfp4.ScaleApplication,
    later_failure: bool,
) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const block = try func.appendBlock();
    const payload = try func.appendBlockParam(block, u8_t);
    const block_scale = try func.appendBlockParam(block, u8_t);
    const value = try func.appendBlockParam(block, f32_t);
    const global_scale = try func.appendBlockParam(block, f32_t);
    const conversion: ir.function.NvFp4Convert = .{
        .value = if (dequantize) payload else value,
        .block_scale = block_scale,
        .global_scale = global_scale,
        .block_application = block_application,
        .global_application = global_application,
    };
    const result = try func.appendInst(block, if (dequantize) f32_t else u8_t, if (dequantize)
        .{ .dequantize_nvfp4 = conversion }
    else
        .{ .quantize_nvfp4 = conversion });
    try func.addAttr(.{ .inst = func.definingInst(result).? }, .{ .custom = .{ .namespace = "debug", .key = "line", .value = .{ .int = 45 } } });
    try func.addAttr(.{ .value = result }, .{ .custom = .{ .namespace = "test", .key = "nvfp4", .value = .flag } });
    if (later_failure) try func.appendBarrier(block, .subgroup);
    func.setTerminator(block, .{ .ret = ir.function.Ret.one(result) });
    return func;
}

test "all NVIDIA compute funnels expand every nvfp4 policy and direction" {
    const allocator = testing.allocator;
    inline for (.{ true, false }) |dequantize|
        inline for (.{ ir.nvfp4.ScaleApplication.multiply, .divide }) |block_application|
            inline for (.{ ir.nvfp4.ScaleApplication.multiply, .divide }) |global_application|
                inline for (std.enums.values(ComputeFunnel)) |funnel| {
                    var func = try buildNvFp4Fixture(allocator, dequantize, block_application, global_application, false);
                    defer func.deinit();
                    const before = try ir.bitcode.encode(allocator, &func);
                    defer allocator.free(before);
                    var kernel = try compileComputeFunnel(allocator, &func, funnel);
                    defer kernel.deinit(allocator);
                    try testing.expect(kernel.code.len != 0);
                    try testing.expect(!kernelHasOpcode(&kernel, encode.MUFU_OPCODE));
                    const after = try ir.bitcode.encode(allocator, &func);
                    defer allocator.free(after);
                    try testing.expectEqualSlices(u8, before, after);
                };
}

test "NVIDIA graphics rejects every nvfp4 policy and later compute failures preserve callers" {
    const allocator = testing.allocator;
    inline for (.{ true, false }) |dequantize|
        inline for (.{ ir.nvfp4.ScaleApplication.multiply, .divide }) |block_application|
            inline for (.{ ir.nvfp4.ScaleApplication.multiply, .divide }) |global_application| {
                var func = try buildNvFp4Fixture(allocator, dequantize, block_application, global_application, false);
                defer func.deinit();
                try testing.expectError(error.Unsupported, compileShader(allocator, &func, .vertex, nvidia_abi));
                try testing.expectError(error.Unsupported, compileShaderOpts(allocator, &func, .fragment, nvidia_abi, .{}));
            };
    inline for (.{ true, false }) |dequantize| {
        var func = try buildNvFp4Fixture(allocator, dequantize, .divide, .divide, true);
        defer func.deinit();
        const before = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(before);
        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
        const after = try ir.bitcode.encode(allocator, &func);
        defer allocator.free(after);
        try testing.expectEqualSlices(u8, before, after);
    }
}

test "NVIDIA production allocation handles interleaved division and nvfp4 pressure" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const block = try func.appendBlock();
    const output = try func.appendBlockParam(block, ptr_t);
    const numerator = try func.appendBlockParam(block, f32_t);
    const denominator = try func.appendBlockParam(block, f32_t);
    const carrier = try func.appendBlockParam(block, u8_t);
    const block_scale = try func.appendBlockParam(block, u8_t);
    const global_scale = try func.appendBlockParam(block, f32_t);
    const value = try func.appendBlockParam(block, f32_t);
    const live_predicate = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = numerator, .rhs = denominator } });
    const quotient = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = numerator, .rhs = denominator } });
    const dequantized = try func.appendInst(block, f32_t, .{ .dequantize_nvfp4 = .{
        .value = carrier,
        .block_scale = block_scale,
        .global_scale = global_scale,
        .block_application = .divide,
        .global_application = .divide,
    } });
    const quantized = try func.appendInst(block, u8_t, .{ .quantize_nvfp4 = .{
        .value = value,
        .block_scale = block_scale,
        .global_scale = global_scale,
        .block_application = .multiply,
        .global_application = .multiply,
    } });
    const selected = try func.appendInst(block, f32_t, .{ .select = .{ .cond = live_predicate, .then = quotient, .@"else" = dequantized } });
    const second_quotient = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = selected, .rhs = value } });
    try func.appendStore(block, selected, output);
    try func.appendStore(block, quantized, try func.appendArithImm(block, ptr_t, .add, output, 4));
    try func.appendStore(block, second_quotient, try func.appendArithImm(block, ptr_t, .add, output, 8));
    func.setTerminator(block, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expect(kernel.code.len != 0);
    try testing.expect(kernel.reg_count > 0);
    try testing.expect(kernel.reg_count <= 255);
    try testing.expect(!kernelHasOpcode(&kernel, encode.MUFU_OPCODE));
}

test "compiles control flow: a max via if and a merge block" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, t);
    const b = try func.appendBlockParam(entry, t);
    const exit_b = try func.appendBlock();
    const r = try func.appendBlockParam(exit_b, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = b } });
    try func.appendIf(entry, c, .{ .target = exit_b, .args = &.{a} }, .{ .target = exit_b, .args = &.{b} });
    func.setTerminator(exit_b, .{ .ret = ir.function.Ret.one(r) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // The stream contains an ISETP (compare), at least two BRA instructions,
    // an STG, and an EXIT.
    var saw_isetp = false;
    var bra_count: usize = 0;
    var saw_exit = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x20c => saw_isetp = true, // ISETP (base 0x00c | reg form)
            0x947 => bra_count += 1,
            0x94d => saw_exit = true,
            else => {},
        }
    }
    try testing.expect(saw_isetp);
    try testing.expect(bra_count >= 2);
    try testing.expect(saw_exit);
}

test "convergence: a DIVERGENT if (distinct then/else blocks) wraps in BCLEAR/BSSY/BSYNC" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    // entry: if c { then_b } else { else_b }. Both go to merge. Merge does
    // a ret. The condition reads the thread index, so the threads of one
    // workgroup can disagree and the branch is genuinely divergent, and the
    // Volta-and-later convergence barrier must wrap it: BCLEAR plus BSSY before
    // the branch, and BSYNC at the merge. A condition over kernel parameters
    // alone is uniform and gets no barrier, which the test below pins. A
    // degenerate if whose then and else targets match is not divergent either.
    // See the "max via if" test above.
    const entry = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const a = try func.appendBlockParam(entry, t);
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const r = try func.appendBlockParam(merge, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = tid, .rhs = a } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    const one = try func.appendInst(then_b, t, .{ .iconst = 1 });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{one}) } });
    const two = try func.appendInst(else_b, t, .{ .iconst = 2 });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{two}) } });
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(r) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    var saw_bclear = false;
    var saw_bssy = false;
    var saw_bsync = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x355 => saw_bclear = true, // BCLEAR
            0x945 => saw_bssy = true, // BSSY
            0x941 => saw_bsync = true, // BSYNC
            else => {},
        }
    }
    try testing.expect(saw_bclear);
    try testing.expect(saw_bssy);
    try testing.expect(saw_bsync);
}

test "a FLOAT compare (max/min of floats) lowers to FSETP, not ISETP" {
    // The shared lowering turns GLSL f_max(a,b) into `icmp .gt` of the
    // float operands plus a select. The NVIDIA backend must emit a float
    // set-predicate (FSETP, opcode 0x00b) for float operands, not an
    // integer ISETP (0x00c). An integer compare of the float bit patterns
    // mis-orders values, for example max(0.0, x) would return 0 for a
    // positive x, which is the bug that rendered vkcube's lit faces black.
    // This test asserts the codegen distinction.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    // out[0] = max(a, 0.0) modelled as (a > 0) ? a : 0 over FLOAT operands.
    const a = try func.appendBlockParam(b, f32_t);
    const outp = try func.appendBlockParam(b, ptr_t);
    const zero = try func.appendInst(b, f32_t, .{ .fconst = 0.0 });
    const gt = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = zero } });
    const mx = try func.appendInst(b, f32_t, .{ .select = .{ .cond = gt, .then = a, .@"else" = zero } });
    try func.appendStore(b, mx, outp);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    var saw_fsetp = false;
    var saw_isetp = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x20b => saw_fsetp = true, // FSETP (base 0x00b | reg form 1<<9)
            0x20c => saw_isetp = true, // ISETP (base 0x00c | reg form)
            else => {},
        }
    }
    try testing.expect(saw_fsetp); // a float compare emits FSETP
    try testing.expect(!saw_isetp); // and not an integer ISETP
}

test "REPRO: derivative + multi-component color outputs stay distinct until their stores" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    // A frag_pos.x varying, interpolated. The derivative descriptor table
    // records its slot and axis. The fragment shader computes
    // 0.5 + frag_pos.x*0.5 (RED) and 0.5 + dFdx(x)*32 (GREEN).
    const x = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = x }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    // The synthesized grad_buf pointer param, lazily appended after the
    // varyings, exactly as the SPIR-V derivative lowering does, plus the
    // one grad_slot descriptor: index 0, slot = ATTR_GENERIC0, axis = x.
    const grad_buf = try func.appendBlockParam(b, ptr_t);
    try func.addAttr(.{ .value = grad_buf }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_buf", .value = .{ .int = 0 } } });
    try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_slot", .value = .{ .int = @as(i64, encode.ATTR_GENERIC0) << 1 } } });

    // RED = 0.5 + frag_pos.x*0.5.
    const half = try func.appendInst(b, f32_t, .{ .fconst = 0.5 });
    const x_half = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = half } });
    const red = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = half, .rhs = x_half } });
    // GREEN = 0.5 + dFdx(x)*32. dFdx(x) is a grad_buf[0] load (index 0
    // maps to the grad_buf param itself), replaced by the SHFL/FSWZADD
    // quad-derivative in the backend.
    const dfdx = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = grad_buf } });
    const k32 = try func.appendInst(b, f32_t, .{ .fconst = 32.0 });
    const dfdx32 = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = dfdx, .rhs = k32 } });
    const green = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = half, .rhs = dfdx32 } });
    // BLUE = 0.5, ALPHA = 1.0.
    const blue = try func.appendInst(b, f32_t, .{ .fconst = 0.5 });
    const alpha = try func.appendInst(b, f32_t, .{ .fconst = 1.0 });
    const comps = [_]Value{ red, green, blue, alpha };

    // Now the four color-out stores, batched at the end.
    for (comps, 0..) |comp, ci| {
        const color_slot = try func.appendInst(b, i32_t, .{ .iconst = @as(i64, @intCast(ci)) });
        try func.addAttr(.{ .value = color_slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = @intCast(ci) } } });
        try func.appendStore(b, comp, color_slot);
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
    defer kernel.deinit(allocator);

    try assertNoColorClobber(&kernel);
}

test "REPRO: derivative FS with interleaved color stores does not clobber a color value" {
    // The exact shape behind the reported trace: a fragment shader that
    // takes a screen-space derivative and writes a multi-component color,
    // where each color component is stored as soon as it is computed, an
    // interleaved store, the natural per-component lowering. The hazard:
    // RED is computed and stored, then GREEN, the derivative path, reuses
    // RED's register, and a later batched color-store move for RED reads
    // the clobbered register. The fix must keep each color value live
    // until its store move.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    const x = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = x }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const grad_buf = try func.appendBlockParam(b, ptr_t);
    try func.addAttr(.{ .value = grad_buf }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_buf", .value = .{ .int = 0 } } });
    try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_slot", .value = .{ .int = @as(i64, encode.ATTR_GENERIC0) << 1 } } });

    const half = try func.appendInst(b, f32_t, .{ .fconst = 0.5 });

    // RED = 0.5 + x*0.5, stored immediately.
    const x_half = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = half } });
    const red = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = half, .rhs = x_half } });
    {
        const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
        try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
        try func.appendStore(b, red, slot);
    }
    // GREEN = 0.5 + dFdx(x)*32, computed after red's store, then stored.
    const dfdx = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = grad_buf } });
    const k32 = try func.appendInst(b, f32_t, .{ .fconst = 32.0 });
    const dfdx32 = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = dfdx, .rhs = k32 } });
    const green = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = half, .rhs = dfdx32 } });
    {
        const slot = try func.appendInst(b, i32_t, .{ .iconst = 1 });
        try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 1 } } });
        try func.appendStore(b, green, slot);
    }
    // BLUE, ALPHA stored immediately.
    const blue = try func.appendInst(b, f32_t, .{ .fconst = 0.5 });
    {
        const slot = try func.appendInst(b, i32_t, .{ .iconst = 2 });
        try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 2 } } });
        try func.appendStore(b, blue, slot);
    }
    const alpha = try func.appendInst(b, f32_t, .{ .fconst = 1.0 });
    {
        const slot = try func.appendInst(b, i32_t, .{ .iconst = 3 });
        try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 3 } } });
        try func.appendStore(b, alpha, slot);
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
    defer kernel.deinit(allocator);
    try assertNoColorClobber(&kernel);
}

test "REPRO: a derivative SHFL's source varying register is not clobbered before the SHFL" {
    // The screen-space-derivative SHFL sources the prologue-IPA'd varying
    // by register number, not as a tracked SSA use, so the linear-scan
    // allocator did not see that use. It freed and reused the varying
    // register for a later value, the shader's `*32` immediate, before the
    // SHFL read it, so the SHFL then shuffled garbage. The allocator now
    // extends every fragment input-attribute param's live range to the
    // last grad_buf load. This asserts the SHFL's source register is
    // written by an IPA and by nothing else between that IPA and the SHFL.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    const x = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = x }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const grad_buf = try func.appendBlockParam(b, ptr_t);
    try func.addAttr(.{ .value = grad_buf }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_buf", .value = .{ .int = 0 } } });
    try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_slot", .value = .{ .int = @as(i64, encode.ATTR_GENERIC0) << 1 } } });

    // o.r = 0.5 + dFdx(x)*32. The multiply materializes a constant into a
    // GPR that the allocator would otherwise place in the IPA'd varying's
    // register, which was the bug.
    const half = try func.appendInst(b, f32_t, .{ .fconst = 0.5 });
    const dfdx = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = grad_buf } });
    const k32 = try func.appendInst(b, f32_t, .{ .fconst = 32.0 });
    const dfdx32 = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = dfdx, .rhs = k32 } });
    const red = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = half, .rhs = dfdx32 } });
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
    try func.appendStore(b, red, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
    defer kernel.deinit(allocator);

    // Find the first SHFL (opcode 0xf89) and its source register (bits 24..31).
    var shfl_idx: ?usize = null;
    var shfl_src: u8 = 0;
    {
        var i: usize = 0;
        var prog: usize = 0;
        while (i < kernel.code.len) : (i += 4) {
            if ((kernel.code[i] & 0xfff) == 0xf89) {
                shfl_idx = prog;
                shfl_src = @intCast((kernel.code[i] >> 24) & 0xff);
                break;
            }
            prog += 1;
        }
    }
    try testing.expect(shfl_idx != null);
    // The SHFL source must be produced by an IPA (opcode 0x326) and not
    // written again between that IPA and the SHFL.
    var last_ipa: ?usize = null;
    {
        var k: usize = 0;
        var p: usize = 0;
        while (k < kernel.code.len) : (k += 4) {
            if (p >= shfl_idx.?) break;
            const op = kernel.code[k] & 0xfff;
            const dst: u8 = @intCast((kernel.code[k] >> 16) & 0xff);
            if (op == 0x326 and dst == shfl_src) last_ipa = p;
            p += 1;
        }
    }
    try testing.expect(last_ipa != null); // the SHFL source is an interpolated varying
    {
        var k: usize = 0;
        var p: usize = 0;
        while (k < kernel.code.len) : (k += 4) {
            defer p += 1;
            if (p <= last_ipa.?) continue;
            if (p >= shfl_idx.?) break;
            const op = kernel.code[k] & 0x1ff;
            const dst: u8 = @intCast((kernel.code[k] >> 16) & 0xff);
            const writes = switch (op) {
                0x086, 0x047, 0x04d => false, // STG, BRA, EXIT
                else => true,
            };
            // A write to the SHFL source between its IPA and the SHFL would shuffle garbage.
            try testing.expect(!(writes and dst == shfl_src));
        }
    }
}

/// A color-store move is `MOV R<comp>, R<src>` (the 9-bit opcode field
/// == 0x002, dst in 0..3). The bug: an instruction writes R<src> between the
/// move's source's last definition and the move, so the move reads a
/// clobbered value. RED ended up reading GREEN's data because the allocator
/// reused the register. This asserts that for each color move, nothing
/// writes its source register in the window from that source's last write
/// before the move, up to but not including the move.
fn assertNoColorClobber(kernel: *const Kernel) !void {
    // Walk the stream once. For every color move, find its source's most
    // recent writer and ensure no later writer clobbers it before the move
    // executes. Also assert the four color sources are mutually distinct
    // registers at their move points.
    var move_src: [4]?u8 = .{ null, null, null, null };
    var move_idx: [4]usize = .{ 0, 0, 0, 0 };
    var prog: usize = 0;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        const op = kernel.code[i] & 0x1ff;
        const dst: u8 = @intCast((kernel.code[i] >> 16) & 0xff);
        if (op == 0x002 and dst < 4) {
            move_src[dst] = @intCast(kernel.code[i + 1] & 0xff);
            move_idx[dst] = prog;
        }
        prog += 1;
    }
    for (move_src) |s| try testing.expect(s != null);
    // For each color move, the source register must hold the value
    // produced for that component. That is, no instruction between the
    // producing write and the move writes the source register, which would
    // be a clobber. The producing write is the last write to the source
    // strictly before the move.
    for (0..4) |ci| {
        const src = move_src[ci].?;
        const mv = move_idx[ci];
        // The last writer of `src` strictly before the move.
        var last_writer: ?usize = null;
        var p: usize = 0;
        var k: usize = 0;
        while (k < kernel.code.len) : (k += 4) {
            if (p >= mv) break;
            const op = kernel.code[k] & 0x1ff;
            const dst: u8 = @intCast((kernel.code[k] >> 16) & 0xff);
            // Instructions that write a GPR dst. This excludes stores,
            // branches, and exit. The color moves themselves are fine to
            // count as writers of R0..R3, not src.
            const writes = switch (op) {
                0x086, 0x047, 0x04d => false, // STG, BRA, EXIT (low 9 bits)
                else => true,
            };
            if (writes and dst == src and dst != encode.RZ) last_writer = p;
            p += 1;
        }
        try testing.expect(last_writer != null); // the value was produced into src
        // No intervening writer of `src` between last_writer and the move.
        p = 0;
        k = 0;
        while (k < kernel.code.len) : (k += 4) {
            defer p += 1;
            if (p <= last_writer.?) continue;
            if (p >= mv) break;
            const op = kernel.code[k] & 0x1ff;
            const dst: u8 = @intCast((kernel.code[k] >> 16) & 0xff);
            const writes = switch (op) {
                0x086, 0x047, 0x04d => false,
                else => true,
            };
            // A write to `src` here would clobber the color value before its move reads it.
            try testing.expect(!(writes and dst == src));
        }
    }
    // Mutually distinct color sources. Overlapping liveness would give the
    // same register, which is the bug.
    for (0..4) |a| for (a + 1..4) |c| {
        try testing.expect(move_src[a].? != move_src[c].?);
    };
}

test "graphics: a texturing fragment shader lowers the host-sampler call to a TEX" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u128_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 128 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();

    // Entry params, in exactly the order the SPIR-V image-sample lowering
    // produces for a fragment shader `o = texture(tex, uv)`: the two
    // interpolated uv components (attribute inputs), then the
    // combined-image-sampler descriptor (tagged sampler_desc), then the
    // host sampler-fn pointer (tagged sampler_fn, appended last and lazily).
    const u = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = u }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const v = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = v }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 + 4 } } });
    const desc = try func.appendBlockParam(b, ptr_t);
    try func.addAttr(.{ .value = desc }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_desc", .value = .{ .int = 1 } } });
    const sampler_fn = try func.appendBlockParam(b, ptr_t);
    try func.addAttr(.{ .value = sampler_fn }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_fn", .value = .flag } });

    // out_ptr alloca (vec4 RGBA slot), the sampler call, then 4 reloads stored to color.
    const out_ptr = try func.appendInst(b, ptr_t, .{ .alloca = .{ .elem = u128_t } });
    const lod0 = try func.appendInst(b, f32_t, .{ .fconst = 0 });
    _ = try func.appendStmtRaw(b, .{ .call_indirect = .{
        .target = sampler_fn,
        .args = try func.internValues(&.{ desc, u, v, lod0, out_ptr }),
    } });
    var c: u8 = 0;
    while (c < 4) : (c += 1) {
        const eptr = if (c == 0) out_ptr else blk: {
            const off = try func.appendInst(b, i32_t, .{ .iconst = @as(i64, c) * 4 });
            break :blk try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = off } });
        };
        const comp = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = eptr } });
        const color_slot = try func.appendInst(b, i32_t, .{ .iconst = c });
        try func.addAttr(.{ .value = color_slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = c } } });
        try func.appendStore(b, comp, color_slot);
    }
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
    defer kernel.deinit(allocator);

    // The compiled fragment shader must load the bindless handle from the
    // constant bank (LDC), emit exactly one TEX, and have no LDG, since the
    // four reloads are register copies from the TEX result, not global
    // loads. The two uv inputs are IPA'd (fragment interpolation).
    var has_ldc = false;
    var tex_count: usize = 0;
    var ldg_count: usize = 0;
    var ipa_count: usize = 0;
    var tex_idx: ?usize = null;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0xb82 => has_ldc = true, // LDC (handle from constant bank)
            encode.TEX_OPCODE => {
                tex_count += 1;
                tex_idx = i;
            },
            0x981 => ldg_count += 1, // LDG
            0x326 => ipa_count += 1, // IPA
            else => {},
        }
    }
    try testing.expect(has_ldc);
    try testing.expectEqual(@as(usize, 1), tex_count);
    try testing.expectEqual(@as(usize, 0), ldg_count); // reloads are register copies, no LDG
    try testing.expectEqual(@as(usize, 2), ipa_count); // u and v interpolated
    // The TEX carries the bindless marker (bit 91, word 2 bit 27), 2D dimension, RGBA mask.
    const t = tex_idx.?;
    try testing.expectEqual(@as(u32, 1), (kernel.code[t + 2] >> 27) & 1); // bindless bit 91
    try testing.expectEqual(@as(u32, 1), (kernel.code[t + 1] >> 29) & 0x7); // dim _2D at bit 61
    try testing.expectEqual(@as(u32, 0xf), (kernel.code[t + 2] >> 8) & 0xf); // channel mask at bit 72
}

test "a boolean-valued && (bit_and of two bool compares) lowers to PLOP3, not a GPR LOP3" {
    // The shared SPIR-V lowering emits `LogicalAnd`/`LogicalOr`/`LogicalNot`
    // as a bool-typed `.binary` (bit_and/bit_or/bit_xor). The allocator
    // gives a bool a predicate register, so the result must combine the
    // source predicates with PLOP3, the predicate-logic op, opcode 0x81c,
    // not the integer GPR LOP3. The GPR path would call `gprOf` on a
    // predicate and hit `unreachable`, which was the glmark2 light-phong
    // panic.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const a = try func.appendBlockParam(b, f32_t);
    const outp = try func.appendBlockParam(b, ptr_t);
    const zero = try func.appendInst(b, f32_t, .{ .fconst = 0.0 });
    const one = try func.appendInst(b, f32_t, .{ .fconst = 1.0 });
    const c1 = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = zero } });
    const c2 = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = one } });
    // bool both = c1 && c2 (LogicalAnd becomes bit_and of bools). A boolean value consumed by select.
    const both = try func.appendInst(b, bool_t, .{ .arith = .{ .op = .bit_and, .lhs = c1, .rhs = c2 } });
    const sel = try func.appendInst(b, f32_t, .{ .select = .{ .cond = both, .then = one, .@"else" = zero } });
    try func.appendStore(b, sel, outp);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    var saw_plop3 = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0x81c) saw_plop3 = true; // PLOP3 warp form
    }
    try testing.expect(saw_plop3);
}

test "a single-use integer comparison AND folds into ISETP accumulator input" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const a = try func.appendBlockParam(b, i32_t);
    const lo = try func.appendBlockParam(b, i32_t);
    const hi = try func.appendBlockParam(b, i32_t);
    const outp = try func.appendBlockParam(b, ptr_t);
    const above = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = lo } });
    const below = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = hi } });
    const inside = try func.appendInst(b, bool_t, .{ .arith = .{ .op = .bit_and, .lhs = above, .rhs = below } });
    const picked = try func.appendInst(b, i32_t, .{ .select = .{ .cond = inside, .then = a, .@"else" = lo } });
    try func.appendStore(b, picked, outp);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    var isetp_count: usize = 0;
    var saw_accum = false;
    var saw_plop3 = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0x20c) {
            isetp_count += 1;
            if ((kernel.code[i + 2] >> (87 - 64)) & 0x7 != encode.PT) saw_accum = true;
        }
        if (kernel.code[i] & 0xfff == 0x81c) saw_plop3 = true;
    }
    try testing.expectEqual(@as(usize, 2), isetp_count);
    try testing.expect(saw_accum);
    try testing.expect(!saw_plop3);
}

test "a repeatedly used compute integer parameter stays in a uniform register" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const n = try func.appendBlockParam(b, i32_t);
    const x = try func.appendBlockParam(b, i32_t);
    const outp = try func.appendBlockParam(b, ptr_t);
    const product = try func.appendInst(b, i32_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = n } });
    const square = try func.appendInst(b, i32_t, .{ .arith = .{ .op = .mul, .lhs = product, .rhs = n } });
    const below = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .lt, .lhs = square, .rhs = n } });
    const picked = try func.appendInst(b, i32_t, .{ .select = .{ .cond = below, .then = square, .@"else" = product } });
    try func.appendStore(b, picked, outp);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    var ldcu_count: usize = 0;
    var mixed_count: usize = 0;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        const opcode = kernel.code[i] & 0xfff;
        if (opcode == 0x7ac) ldcu_count += 1;
        if ((opcode & 0x1ff == 0x024 or opcode & 0x1ff == 0x00c) and (opcode >> 9) & 0x7 == 6)
            mixed_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), ldcu_count);
    try testing.expectEqual(@as(usize, 3), mixed_count);
}

test "a boolean-valued NOT (bit_xor bool, -1) lowers to PLOP3 (predicate negation)" {
    // LogicalNot lowers to `bool ^ -1` (an arith_imm bit_xor). The bool
    // result is a predicate, so it negates through PLOP3 (`p ^ PT`), not
    // the GPR immediate-xor path.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const a = try func.appendBlockParam(b, f32_t);
    const outp = try func.appendBlockParam(b, ptr_t);
    const zero = try func.appendInst(b, f32_t, .{ .fconst = 0.0 });
    const one = try func.appendInst(b, f32_t, .{ .fconst = 1.0 });
    const c = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = zero } });
    const nc = try func.appendInst(b, bool_t, .{ .arith_imm = .{ .op = .bit_xor, .lhs = c, .imm = -1 } });
    const sel = try func.appendInst(b, f32_t, .{ .select = .{ .cond = nc, .then = one, .@"else" = zero } });
    try func.appendStore(b, sel, outp);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    var saw_plop3 = false;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0x81c) saw_plop3 = true;
    }
    try testing.expect(saw_plop3);
}

/// The opcode of the instruction at index `i` in a compiled kernel's dword stream.
fn opAt(code: []const u32, i: usize) u32 {
    return code[i * 4] & 0xfff;
}

/// The 8-bit register field at bit `lo` of the instruction at index `i`.
fn regAt(code: []const u32, i: usize, comptime lo: usize) u8 {
    return @truncate(code[i * 4 + lo / 32] >> (lo % 32));
}

test "a shared pointer parameter is 32 bits: ONE LDC, and its accesses are LDS and STS" {
    // The two things this pins, both of them silent miscompiles if they regress:
    //   - a shared address takes ONE register, not an aligned pair, so the prologue reads
    //     ONE dword out of the parameter block and the allocator gives it one register;
    //   - a load or store through it reaches the CTA's shared window with LDS/STS, not the
    //     global memory with LDG/STG.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const n = try func.appendBlockParam(b, i32_t);
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = tile } });
    const sum = try func.appendInst(b, i32_t, .{ .arith = .{ .op = .add, .lhs = v, .rhs = n } });
    try func.appendStore(b, sum, tile);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // LDC.64 outptr, LDC tile, LDC n, LDS, IADD3, STS, STG, EXIT.
    // The tile pointer contributes ONE LDC. A 64-bit pointer would read a PAIR, which is
    // what the outptr LDC.64 does in one instruction.
    try testing.expectEqual(@as(usize, 8), bodyLen(kernel.code));
    try testing.expectEqual(@as(u32, 0xb82), opAt(kernel.code, 0)); // outptr, one LDC.64
    try testing.expectEqual(@as(u32, 0xb82), opAt(kernel.code, 1)); // tile, the ONLY one
    try testing.expectEqual(@as(u32, 0xb82), opAt(kernel.code, 2)); // n
    try testing.expectEqual(@as(u32, 0x984), opAt(kernel.code, 3)); // LDS, not LDG (0x981)
    try testing.expectEqual(@as(u32, 0x210), opAt(kernel.code, 4)); // IADD3
    try testing.expectEqual(@as(u32, 0x988), opAt(kernel.code, 5)); // STS, not STG (0x986)
    try testing.expectEqual(@as(u32, 0x986), opAt(kernel.code, 6)); // STG: the return, still global
    try testing.expectEqual(@as(u32, 0x94d), opAt(kernel.code, 7)); // EXIT

    // The outptr LDC.64 fills a PAIR and the tile LDC fills ONE register, so a b64 width
    // field on the first and a b32 on the second is what keeps the two apart.
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.b64)), (kernel.code[2] >> (73 - 64)) & 0x7);
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.b32)), (kernel.code[6] >> (73 - 64)) & 0x7);

    // The tile parameter occupies exactly ONE register: the next parameter takes the very
    // next register. A pair would have pushed `n` one further along.
    const r_tile = regAt(kernel.code, 1, 16); // LDC dst
    const r_n = regAt(kernel.code, 2, 16);
    try testing.expectEqual(r_tile + 1, r_n);
    try testing.expectEqual(@as(u8, value_reg_base), r_tile);

    // LDS reads the shared window offset out of that one register at bit 24, and writes the
    // loaded value into the register the STG then returns.
    const r_v = regAt(kernel.code, 3, 16); // LDS dst
    try testing.expectEqual(r_tile, regAt(kernel.code, 3, 24)); // LDS address
    try testing.expectEqual(@as(u8, encode.URZ), regAt(kernel.code, 3, 32)); // no uniform base
    // STS addresses the same register and stores the IADD3 result at bit 32.
    try testing.expectEqual(r_tile, regAt(kernel.code, 5, 24)); // STS address
    try testing.expectEqual(regAt(kernel.code, 4, 16), regAt(kernel.code, 5, 32)); // STS data
    try testing.expectEqual(r_v, regAt(kernel.code, 6, 32)); // STG stores the loaded value

    // The runtime is told the space, so it binds shared memory rather than a buffer.
    try testing.expectEqual(@as(usize, 2), kernel.launch.params.len);
    try testing.expectEqual(gpu.AddressSpace.shared, kernel.launch.params[0].kind.pointer);
    try testing.expectEqual(@as(u8, 4), kernel.launch.params[1].kind.scalar);
}

test "shared address arithmetic is one 32-bit IADD3, where a global address is a carry chain" {
    // A shared address cannot carry out of 32 bits, so `tile + i` is a plain integer add.
    // The same shape on a global pointer stays the two-instruction carry chain.
    const allocator = testing.allocator;

    const Case = struct {
        fn compile(alloc: std.mem.Allocator, space: ir.types.AddressSpace) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
            const ptr_t = try func.types.intern(.{ .ptr = space });
            const b = try func.appendBlock();
            const base_ptr = try func.appendBlockParam(b, ptr_t);
            const i = try func.appendBlockParam(b, i32_t);
            const elem = try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = base_ptr, .rhs = i } });
            const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = elem } });
            func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });
            return compileKernel(alloc, &func, nvidia_abi);
        }
    };

    var shared_k = try Case.compile(allocator, .shared);
    defer shared_k.deinit(allocator);
    var global_k = try Case.compile(allocator, .global);
    defer global_k.deinit(allocator);

    const count = struct {
        fn of(code: []const u32, opcode: u32) usize {
            var n: usize = 0;
            var i: usize = 0;
            while (i < code.len) : (i += 4) {
                if (code[i] & 0xfff == opcode) n += 1;
            }
            return n;
        }
    }.of;

    // Shared: LDC.64 outptr, LDC tile, LDC i, IADD3, LDS, STG, EXIT.
    try testing.expectEqual(@as(usize, 7), bodyLen(shared_k.code));
    try testing.expectEqual(@as(usize, 1), count(shared_k.code, 0x210)); // ONE IADD3
    try testing.expectEqual(@as(usize, 1), count(shared_k.code, 0x984)); // LDS
    try testing.expectEqual(@as(usize, 0), count(shared_k.code, 0x981)); // no LDG
    // The LDS reads the register the single IADD3 wrote.
    try testing.expectEqual(@as(u32, 0x210), opAt(shared_k.code, 3));
    try testing.expectEqual(@as(u32, 0x984), opAt(shared_k.code, 4));
    try testing.expectEqual(regAt(shared_k.code, 3, 16), regAt(shared_k.code, 4, 24));

    // Global: the pointer is a PAIR, so it is one LDC.64 and one IMAD.WIDE. The wide
    // multiply-add replaced the IADD3 carry-out plus IADD3.X pair, and it keeps the carry
    // inside one instruction, so no plain IADD3 forms the address at all.
    try testing.expectEqual(@as(usize, 0), count(global_k.code, 0x210)); // no 32-bit address add
    try testing.expectEqual(@as(usize, 1), count(global_k.code, encode.IMAD_WIDE_IMM_OPCODE));
    try testing.expectEqual(@as(usize, 4), count(global_k.code, 0x981)); // four exact bytes
    try testing.expectEqual(@as(usize, 0), count(global_k.code, 0x984)); // no LDS
    try testing.expectEqual(@as(usize, 3), count(global_k.code, 0xb82)); // outptr, base, i
}

test "a proven alignment turns a global access back into one wide LDG and STG" {
    // A global access whose address could be anywhere moves one byte at a time, because a wide
    // access off its own multiple reads and writes the wrong bytes. That costs eleven
    // instructions for every 32-bit load. A front end that knows how the API aligns the buffer
    // says so with an `align` attribute, and the access goes back to one instruction.
    const allocator = testing.allocator;

    const Case = struct {
        fn compile(alloc: std.mem.Allocator, promise: ?u32) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
            const ptr_t = try func.types.ptrGlobal();
            const b = try func.appendBlock();
            const base = try func.appendBlockParam(b, ptr_t);
            if (promise) |n| try func.addAttr(.{ .value = base }, .{ .@"align" = n });
            const slot = try func.appendInst(b, ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = base, .imm = 8 } });
            const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = slot } });
            try func.appendStore(b, v, slot);
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileKernel(alloc, &func, nvidia_abi);
        }
    };

    const count = struct {
        fn of(code: []const u32, opcode: u32) usize {
            var n: usize = 0;
            var i: usize = 0;
            while (i < code.len) : (i += 4) {
                if (code[i] & 0xfff == opcode) n += 1;
            }
            return n;
        }
    }.of;

    var unknown = try Case.compile(allocator, null);
    defer unknown.deinit(allocator);
    try testing.expectEqual(@as(usize, 4), count(unknown.code, 0x981)); // four LDG.U8
    try testing.expectEqual(@as(usize, 4), count(unknown.code, 0x986)); // four STG.U8

    // Four bytes is the whole promise a 32-bit access needs, and the displacement of 8 keeps it.
    var aligned = try Case.compile(allocator, 4);
    defer aligned.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), count(aligned.code, 0x981));
    try testing.expectEqual(@as(usize, 1), count(aligned.code, 0x986));
    try testing.expect(aligned.code.len < unknown.code.len);

    // A promise smaller than the access proves nothing, so the bytes come back. This is the
    // guard that keeps an odd buffer correct while a std-layout one stays fast.
    var half = try Case.compile(allocator, 2);
    defer half.deinit(allocator);
    try testing.expectEqual(@as(usize, 4), count(half.code, 0x981));
}
test "a graphics stage rejects a shared pointer parameter instead of interpolating it" {
    // A graphics stage has no workgroup and therefore no workgroup shared memory. Before the
    // address-space split, `isPtr` sent this parameter down the UBO path and read a 64-bit
    // address out of the graphics constant bank for it.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const v = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = tile } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    try testing.expectError(
        error.Unsupported,
        compileShader(allocator, &func, .fragment, nvidia_abi),
    );
}

/// The index of the first instruction with `opcode` in a compiled kernel's dword stream, or
/// null when there is none.
fn findOp(code: []const u32, opcode: u32) ?usize {
    var i: usize = 0;
    while (i * 4 < code.len) : (i += 1) if (opAt(code, i) == opcode) return i;
    return null;
}

/// The 3-bit memory type field (bits 73..76) of the instruction at index `i`.
fn memTypeAt(code: []const u32, i: usize) u32 {
    return (code[i * 4 + 2] >> (73 - 64)) & 0x7;
}

/// The signed 24-bit byte displacement at bits 40..63.
fn addressOffsetAt(code: []const u32, i: usize) i32 {
    const raw = code[i * 4 + 1] >> 8;
    const shifted: i32 = @bitCast(raw << 8);
    return shifted >> 8;
}

/// One scheduling-control field from the fourth dword of instruction `i`.
fn controlAt(code: []const u32, i: usize, comptime lo: u7, comptime width: u4) u32 {
    std.debug.assert(lo >= 96 and lo + width <= 128);
    return (code[i * 4 + 3] >> @intCast(lo - 96)) & ((@as(u32, 1) << width) - 1);
}

test "a byte access uses the 8-bit memory type, not a 32-bit one" {
    // Regression: the load and store arms ignored the IR value type and always emitted the
    // B32 encoders. A byte store then wrote FOUR bytes, destroying the three bytes beside its
    // own, and a byte load read four and kept whatever the neighbours held in the top 24 bits.
    // Neither produced a diagnostic. The signed type picks I8 so the value sign-extends into
    // the whole destination register.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendInst(b, i8_t, .{ .load = .{ .ptr = p } });
    try func.appendStore(b, v, p);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const ld = findOp(kernel.code, 0x981).?; // LDG
    const st = findOp(kernel.code, 0x986).?; // STG
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.i8)), memTypeAt(kernel.code, ld));
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.i8)), memTypeAt(kernel.code, st));
    // The address is still the 64-bit pointer pair, and the data register is still at bit 32.
    try testing.expectEqual(regAt(kernel.code, ld, 24), regAt(kernel.code, st, 24));
    try testing.expectEqual(regAt(kernel.code, ld, 16), regAt(kernel.code, st, 32));
}

test "ordinary global multi-byte accesses use exact-footprint unsigned byte operations" {
    const allocator = testing.allocator;
    const cases = [_]struct {
        kind: ir.types.TypeKind,
        bytes: u8,
        words: u8,
        signed_half: bool = false,
    }{
        .{ .kind = .{ .int = .{ .signedness = .unsigned, .bits = 16 } }, .bytes = 2, .words = 1 },
        .{ .kind = .{ .int = .{ .signedness = .signed, .bits = 16 } }, .bytes = 2, .words = 1, .signed_half = true },
        .{ .kind = .{ .int = .{ .signedness = .unsigned, .bits = 32 } }, .bytes = 4, .words = 1 },
        .{ .kind = .{ .int = .{ .signedness = .signed, .bits = 32 } }, .bytes = 4, .words = 1 },
        .{ .kind = .{ .float = .f32 }, .bytes = 4, .words = 1 },
        .{ .kind = .{ .ptr = .shared }, .bytes = 4, .words = 1 },
        .{ .kind = .{ .ptr = .global }, .bytes = 8, .words = 2 },
        .{ .kind = .{ .ptr = .constant }, .bytes = 8, .words = 2 },
        .{ .kind = .{ .ptr = .private }, .bytes = 8, .words = 2 },
    };
    for (cases) |case| for ([_]i64{ 0, 1 }) |displacement| {
        var func = Function.init(allocator);
        defer func.deinit();
        const value_t = try func.types.intern(case.kind);
        const ptr_t = try func.types.ptrGlobal();
        const b = try func.appendBlock();
        const out = try func.appendBlockParam(b, ptr_t);
        const input = try func.appendBlockParam(b, ptr_t);
        const load_at = if (displacement == 0) input else try func.appendArithImm(b, ptr_t, .add, input, displacement);
        const store_at = if (displacement == 0) out else try func.appendArithImm(b, ptr_t, .add, out, displacement);
        const value = try func.appendInst(b, value_t, .{ .load = .{ .ptr = load_at } });
        try func.appendStore(b, value, store_at);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        defer kernel.deinit(allocator);

        var load_lane: u8 = 0;
        var store_lane: u8 = 0;
        var lop_count: usize = 0;
        var shift_count: usize = 0;
        var load_word_count: u8 = 0;
        var first_load_dst: ?u8 = null;
        var high_load_dst: ?u8 = null;
        var first_store_src: ?u8 = null;
        var high_store_src: ?u8 = null;
        for (0..kernel.code.len / 4) |i| switch (opAt(kernel.code, i)) {
            0x981 => {
                try testing.expect(load_lane < case.bytes);
                try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, i));
                try testing.expectEqual(@as(i32, @intCast(displacement + load_lane)), addressOffsetAt(kernel.code, i));
                const dst = regAt(kernel.code, i, 16);
                if (load_lane % 4 == 0) {
                    try testing.expectEqual(r_scratch2, dst);
                } else {
                    try testing.expectEqual(r_scratch, dst);
                    const shift = i + 1;
                    try testing.expectEqual(@as(u32, 0x819), opAt(kernel.code, shift));
                    try testing.expectEqual(r_scratch, regAt(kernel.code, shift, 16));
                    const barrier = controlAt(kernel.code, i, 110, 3);
                    try testing.expect(barrier < 6);
                    try testing.expect(controlAt(kernel.code, shift, 116, 6) & (@as(u32, 1) << @intCast(barrier)) != 0);
                }
                load_lane += 1;
            },
            0x202 => if (regAt(kernel.code, i, 32) == r_scratch2) {
                const dst = regAt(kernel.code, i, 16);
                if (load_word_count == 0) first_load_dst = dst;
                if (load_word_count == 1) high_load_dst = dst;
                load_word_count += 1;
            },
            0x986 => {
                try testing.expect(store_lane < case.bytes);
                try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, i));
                try testing.expectEqual(@as(i32, @intCast(displacement + store_lane)), addressOffsetAt(kernel.code, i));
                const src = regAt(kernel.code, i, 32);
                if (store_lane == 0) first_store_src = src;
                if (store_lane == 4) high_store_src = src;
                if (store_lane % 4 != 0) {
                    try testing.expectEqual(r_scratch, src);
                    try testing.expect(i != 0);
                    try testing.expectEqual(@as(u32, 0x819), opAt(kernel.code, i - 1));
                    try testing.expectEqual(r_scratch, regAt(kernel.code, i - 1, 16));
                    // The store reads the extraction result immediately, so the fixed-latency
                    // scheduler must keep the SHF live for the measured ALU latency.
                    try testing.expectEqual(@as(u32, 5), controlAt(kernel.code, i - 1, 105, 4));
                }
                store_lane += 1;
            },
            0x212 => lop_count += 1,
            0x819 => shift_count += 1,
            else => {},
        };
        try testing.expectEqual(case.bytes, load_lane);
        try testing.expectEqual(case.bytes, store_lane);
        try testing.expectEqual(case.words, load_word_count);
        try testing.expectEqual(@as(usize, case.bytes - case.words), lop_count);
        try testing.expectEqual(@as(usize, 2 * (case.bytes - case.words)) + @as(usize, @intFromBool(case.signed_half)) * 2, shift_count);
        if (case.bytes == 8) {
            try testing.expectEqual(first_load_dst.? + 1, high_load_dst.?);
            try testing.expectEqual(first_store_src.? + 1, high_store_src.?);
        }
    };
}

test "a signed global B16 load extends only after its unsigned-byte pack" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i16_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 16 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendInst(b, i16_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, p, 1) } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    const pack = findOp(kernel.code, 0x212).?;
    const copy = pack + 1;
    const left = copy + 1;
    const right = copy + 2;
    try testing.expectEqual(@as(u32, 0x202), opAt(kernel.code, copy));
    try testing.expectEqual(@as(u32, 0x819), opAt(kernel.code, left));
    try testing.expectEqual(@as(u32, 0x819), opAt(kernel.code, right));
    try testing.expectEqual(@as(u32, 16), kernel.code[left * 4 + 1]);
    try testing.expectEqual(@as(u32, 16), kernel.code[right * 4 + 1]);
    try testing.expectEqual(@as(u32, 0), (kernel.code[left * 4 + 2] >> (76 - 64)) & 1);
    try testing.expectEqual(@as(u32, 3), (kernel.code[left * 4 + 2] >> (73 - 64)) & 0x3);
    try testing.expectEqual(@as(u32, 1), (kernel.code[right * 4 + 2] >> (76 - 64)) & 1);
    try testing.expectEqual(@as(u32, 2), (kernel.code[right * 4 + 2] >> (73 - 64)) & 0x3);
    try testing.expectEqual(regAt(kernel.code, copy, 16), regAt(kernel.code, left, 16));
    try testing.expectEqual(regAt(kernel.code, left, 16), regAt(kernel.code, right, 16));
}

const FragmentOutputKind = enum { color, depth };

fn fragmentMemoryAfterOutput(allocator: std.mem.Allocator, output_kind: FragmentOutputKind) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const output = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = output }, .{ .custom = .{
        .namespace = "vulcan.gpu",
        .key = "attr",
        .value = .{ .int = encode.ATTR_GENERIC0 },
    } });
    const memory = try func.appendBlockParam(b, ptr_t);

    // Publish the architectural output first. Every bytewise memory instruction below it
    // must leave the ROP registers intact until EXIT.
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{
        .namespace = "vulcan.gpu",
        .key = if (output_kind == .color) "color_out" else "frag_depth",
        .value = .{ .int = 0 },
    } });
    try func.appendStore(b, output, slot);

    const word = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, memory, 1) } });
    try func.appendStore(b, word, try func.appendArithImm(b, ptr_t, .add, memory, 5));
    const pointer = try func.appendInst(b, ptr_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, memory, 9) } });
    try func.appendStore(b, pointer, try func.appendArithImm(b, ptr_t, .add, memory, 17));
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    return func;
}

test "fragment bytewise global memory uses high scratch after color and depth outputs" {
    const allocator = testing.allocator;
    for ([_]FragmentOutputKind{ .color, .depth }) |output_kind| {
        var func = try fragmentMemoryAfterOutput(allocator, output_kind);
        defer func.deinit();
        const output_reg: u8 = if (output_kind == .color) 0 else fragDepthReg(&func);

        var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
        defer kernel.deinit(allocator);
        try testing.expect(kernel.reg_count >= graphics_memory_scratch_reg + 1 + hw_reserved_regs);

        var output_at: ?usize = null;
        for (0..kernel.code.len / 4) |i| {
            if (opAt(kernel.code, i) == 0x202 and regAt(kernel.code, i, 16) == output_reg) {
                output_at = i;
                break;
            }
        }
        try testing.expect(output_at != null);

        var byte_loads: usize = 0;
        var byte_stores: usize = 0;
        var packs: usize = 0;
        var shifts: usize = 0;
        for (output_at.? + 1..kernel.code.len / 4) |i| {
            const op = opAt(kernel.code, i);
            const dst = regAt(kernel.code, i, 16);
            switch (op) {
                0x981 => {
                    byte_loads += 1;
                    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, i));
                    try testing.expect(dst == graphics_pad_reg or dst == graphics_memory_scratch_reg);
                },
                0x986 => {
                    byte_stores += 1;
                    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, i));
                },
                0x212 => {
                    packs += 1;
                    try testing.expectEqual(graphics_memory_scratch_reg, dst);
                },
                0x819 => {
                    shifts += 1;
                    try testing.expectEqual(graphics_pad_reg, dst);
                },
                else => {},
            }
            if (op == 0x202 and regAt(kernel.code, i, 32) == graphics_memory_scratch_reg) {
                try testing.expect(dst != graphics_pad_reg and dst != graphics_memory_scratch_reg);
            }
            // The fixture has no later operation which legitimately writes an architectural
            // output. A low destination on any emitted writer is therefore a clobber.
            if (op == 0x981 or op == 0x212 or op == 0x819 or op == 0x202) {
                try testing.expect(dst >= value_reg_base);
                if (output_kind == .depth) try testing.expect(dst != output_reg);
            }
        }
        try testing.expectEqual(@as(usize, 12), byte_loads);
        try testing.expectEqual(@as(usize, 12), byte_stores);
        try testing.expectEqual(@as(usize, 9), packs);
        try testing.expectEqual(@as(usize, 18), shifts);
    }
}

test "vertex bytewise global memory uses the reserved high scratch pair" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const memory = try func.appendBlockParam(b, ptr_t);
    const word = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, memory, 1) } });
    try func.appendStore(b, word, try func.appendArithImm(b, ptr_t, .add, memory, 5));
    const pointer = try func.appendInst(b, ptr_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, memory, 9) } });
    try func.appendStore(b, pointer, try func.appendArithImm(b, ptr_t, .add, memory, 17));
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .vertex, nvidia_abi);
    defer kernel.deinit(allocator);
    var loads: usize = 0;
    for (0..kernel.code.len / 4) |i| switch (opAt(kernel.code, i)) {
        0x981 => {
            loads += 1;
            const dst = regAt(kernel.code, i, 16);
            try testing.expect(dst == graphics_pad_reg or dst == graphics_memory_scratch_reg);
        },
        0x819 => try testing.expectEqual(graphics_pad_reg, regAt(kernel.code, i, 16)),
        0x212 => try testing.expectEqual(graphics_memory_scratch_reg, regAt(kernel.code, i, 16)),
        0x202 => if (regAt(kernel.code, i, 32) == graphics_memory_scratch_reg) {
            const dst = regAt(kernel.code, i, 16);
            try testing.expect(dst != graphics_pad_reg and dst != graphics_memory_scratch_reg);
        },
        else => {},
    };
    try testing.expectEqual(@as(usize, 12), loads);
}

test "every graphics shader declares the scratch registers its prologue writes" {
    // The prologue pads with MOVs into R40 on every graphics shader, and the bytewise memory
    // lowering and the parallel-copy cycle break both park into the reserved pair. A shader that
    // writes a register it did not declare writes outside what the warp owns, so the declared
    // count covers them whatever the shader does. Registers come in granules of eight, so this
    // pins 48 rather than the 16 a tiny shader would otherwise ask for.
    const allocator = testing.allocator;
    const Case = struct {
        fn compile(alloc: std.mem.Allocator, offset: i64) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const f32_t = try func.types.intern(.{ .float = .f32 });
            const ptr_t = try func.types.ptrGlobal();
            const b = try func.appendBlock();
            const memory = try func.appendBlockParam(b, ptr_t);
            try func.addAttr(.{ .value = memory }, .{ .@"align" = 4 });
            const word = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, memory, offset) } });
            try func.appendStore(b, word, try func.appendArithImm(b, ptr_t, .add, memory, offset + 8));
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileShader(alloc, &func, .vertex, nvidia_abi);
        }
    };

    var aligned = try Case.compile(allocator, 4);
    defer aligned.deinit(allocator);
    try testing.expectEqual(@as(u32, 48), aligned.reg_count);

    // And the same shader one byte off the boundary, which does use the bytewise lowering.
    var odd = try Case.compile(allocator, 1);
    defer odd.deinit(allocator);
    try testing.expectEqual(@as(u32, 48), odd.reg_count);
}
test "a shared byte access uses the 8-bit memory type on LDS and STS too" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const v = try func.appendInst(b, u8_t, .{ .load = .{ .ptr = tile } });
    try func.appendStore(b, v, tile);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const ld = findOp(kernel.code, 0x984).?; // LDS
    const st = findOp(kernel.code, 0x988).?; // STS
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, ld));
    try testing.expectEqual(@as(u32, @backingInt(encode.MemType.u8)), memTypeAt(kernel.code, st));
    // A shared access still reads ONE address register, and the STS data is at bit 32.
    try testing.expectEqual(regAt(kernel.code, ld, 24), regAt(kernel.code, st, 24));
    try testing.expectEqual(regAt(kernel.code, ld, 16), regAt(kernel.code, st, 32));
}

test "a 64-bit scalar access is REFUSED, not silently truncated" {
    // The value model gives every non-pointer, non-boolean value exactly ONE 32-bit register,
    // and this backend has no 64-bit scalar arithmetic. A B64 load would write a register the
    // allocator gave to a different live value, and a B32 load would keep only the low half.
    // Refusing is the only answer that does not produce a kernel which looks right and
    // computes garbage.
    const allocator = testing.allocator;
    const cases = [_]ir.types.TypeKind{
        .{ .int = .{ .signedness = .signed, .bits = 64 } },
        .{ .float = .f64 },
    };
    for (cases) |kind| {
        var func = Function.init(allocator);
        defer func.deinit();
        const wide_t = try func.types.intern(kind);
        const ptr_t = try func.types.ptrGlobal();
        const b = try func.appendBlock();
        const p = try func.appendBlockParam(b, ptr_t);
        const v = try func.appendInst(b, wide_t, .{ .load = .{ .ptr = p } });
        try func.appendStore(b, v, p);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }
}

test "a select of a 64-bit pointer moves both halves of the address" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const q = try func.appendBlockParam(b, ptr_t);
    const n = try func.appendBlockParam(b, i32_t);
    const c = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = n, .rhs = n } });
    const picked = try func.appendInst(b, ptr_t, .{ .select = .{ .cond = c, .then = p, .@"else" = q } });
    try func.appendStore(b, n, picked);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    try testing.expectEqual(@as(usize, 2), countOp(kernel.code, 0x207));
    const lo = findOp(kernel.code, 0x207).?;
    const hi = lo + 1;
    try testing.expectEqual(@as(u32, 0x207), opAt(kernel.code, hi));
    for ([_]usize{ 16, 24, 32 }) |field| {
        const low: u8 = switch (field) {
            16 => regAt(kernel.code, lo, 16),
            24 => regAt(kernel.code, lo, 24),
            else => regAt(kernel.code, lo, 32),
        };
        const high: u8 = switch (field) {
            16 => regAt(kernel.code, hi, 16),
            24 => regAt(kernel.code, hi, 24),
            else => regAt(kernel.code, hi, 32),
        };
        try testing.expectEqual(low + 1, high);
    }
}

test "a 64-bit pointer constant writes both halves of the pair" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const out = try func.appendBlockParam(b, ptr_t);
    const address = try func.appendInst(b, ptr_t, .{ .iconst = 0x1234_5678_9abc_def0 });
    try func.appendStore(b, address, out);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const lo = try onlyOpWithImm(kernel.code, 0x802, 0x9abc_def0);
    const hi = try onlyOpWithImm(kernel.code, 0x802, 0x1234_5678);
    try testing.expectEqual(regAt(kernel.code, lo, 16) + 1, regAt(kernel.code, hi, 16));
}

test "a select of a 64-bit scalar is refused" {
    const allocator = testing.allocator;
    for ([_]ir.types.TypeKind{ .{ .int = .{ .signedness = .signed, .bits = 64 } }, .{ .float = .f64 } }) |kind| {
        var func = Function.init(allocator);
        defer func.deinit();
        const wide_t = try func.types.intern(kind);
        const bool_t = try func.types.intern(.bool);
        const b = try func.appendBlock();
        const x = try func.appendBlockParam(b, wide_t);
        const y = try func.appendBlockParam(b, wide_t);
        const n = try func.appendBlockParam(b, try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }));
        const c = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .gt, .lhs = n, .rhs = n } });
        _ = try func.appendInst(b, wide_t, .{ .select = .{ .cond = c, .then = x, .@"else" = y } });
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }
}

test "64-bit pointer operations that would drop the high half are refused" {
    const allocator = testing.allocator;
    for ([_]enum { compare, sub, sub_imm, int_plus_pointer, ret }{ .compare, .sub, .sub_imm, .int_plus_pointer, .ret }) |case| {
        var func = Function.init(allocator);
        defer func.deinit();
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const bool_t = try func.types.intern(.bool);
        const ptr_t = try func.types.ptrGlobal();
        const b = try func.appendBlock();
        const p = try func.appendBlockParam(b, ptr_t);
        const n = try func.appendBlockParam(b, i32_t);
        var ret = ir.function.Ret.none();
        switch (case) {
            .compare => {
                const q = try func.appendBlockParam(b, ptr_t);
                const c = try func.appendInst(b, bool_t, .{ .icmp = .{ .op = .eq, .lhs = p, .rhs = q } });
                try func.appendStore(b, try func.appendInst(b, i32_t, .{ .select = .{ .cond = c, .then = n, .@"else" = n } }), p);
            },
            .sub => try func.appendStore(b, n, try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .sub, .lhs = p, .rhs = n } })),
            .sub_imm => try func.appendStore(b, n, try func.appendArithImm(b, ptr_t, .sub, p, 4)),
            .int_plus_pointer => try func.appendStore(b, n, try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = n, .rhs = p } })),
            .ret => ret = ir.function.Ret.one(p),
        }
        func.setTerminator(b, .{ .ret = ret });

        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }
}

/// A kernel of `count` divergent ifs. Sequential ifs each join before the next one starts.
/// Nested ifs each open inside the one before. `wrapped` puts all of them inside one more if.
fn buildDivergentIfs(allocator: std.mem.Allocator, count: usize, nested: bool, wrapped: bool) !Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    var block = try func.appendBlock();
    const tid = try func.appendBlockParam(block, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const n = try func.appendBlockParam(block, t);
    const c = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .gt, .lhs = tid, .rhs = n } });
    var exit = try func.appendBlock();
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
    if (wrapped) {
        const inner = try func.appendBlock();
        try func.appendIf(block, c, .{ .target = inner, .args = &.{} }, .{ .target = exit, .args = &.{} });
        block = inner;
    }
    for (0..count) |_| {
        const then = try func.appendBlock();
        const join = try func.appendBlock();
        try func.appendIf(block, c, .{ .target = then, .args = &.{} }, .{ .target = join, .args = &.{} });
        if (nested) {
            func.setTerminator(join, .{ .jump = .{ .target = exit, .args = try func.internValues(&.{}) } });
            exit = join;
            block = then;
        } else {
            func.setTerminator(then, .{ .jump = .{ .target = join, .args = try func.internValues(&.{}) } });
            block = join;
        }
    }
    func.setTerminator(block, .{ .jump = .{ .target = exit, .args = try func.internValues(&.{}) } });
    return func;
}

test "convergence: more than 16 divergent ifs in sequence reuse the barriers" {
    const allocator = testing.allocator;
    var func = try buildDivergentIfs(allocator, 40, false, false);
    defer func.deinit();
    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(usize, 40), countOp(kernel.code, 0x945));
    try testing.expectEqual(@as(usize, 40), countOp(kernel.code, 0x941));
}

test "convergence: a barrier that an outer region holds is not reused inside it" {
    const allocator = testing.allocator;
    var func = try buildDivergentIfs(allocator, 20, false, true);
    defer func.deinit();
    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(usize, 21), countOp(kernel.code, 0x945));
    var outer: usize = 0;
    for (0..kernel.code.len / 4) |i| {
        if (opAt(kernel.code, i) == 0x945 and (kernel.code[i * 4] >> 16) & 0xf == 0) outer += 1;
    }
    try testing.expectEqual(@as(usize, 1), outer);
}

test "convergence: 16 nested divergent ifs compile and 17 are refused" {
    const allocator = testing.allocator;
    var fits = try buildDivergentIfs(allocator, 16, true, false);
    defer fits.deinit();
    var kernel = try compileKernel(allocator, &fits, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(usize, 16), countOp(kernel.code, 0x945));

    var deep = try buildDivergentIfs(allocator, 17, true, false);
    defer deep.deinit();
    try testing.expectError(error.Unsupported, compileKernel(allocator, &deep, nvidia_abi));
}

test "a workgroup barrier lowers to BAR.SYNC and declares one control barrier" {
    // The launch descriptor half matters as much as the instruction: the NVIDIA QMD has a
    // BARRIER_COUNT field, and a dispatch that leaves it at 0 while the kernel runs a
    // BAR.SYNC is UNDEFINED.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const n = try func.appendBlockParam(b, i32_t);
    try func.appendStore(b, n, tile);
    try func.appendBarrier(b, .workgroup);
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = tile } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    var bars: usize = 0;
    var bar_at: usize = 0;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0xb1d) {
            bars += 1;
            bar_at = i / 4;
        }
    }
    try testing.expectEqual(@as(usize, 1), bars);

    // The BAR.SYNC sits between the STS and the LDS, in program order.
    try testing.expectEqual(@as(u32, 0x988), opAt(kernel.code, bar_at - 1)); // STS
    try testing.expectEqual(@as(u32, 0x984), opAt(kernel.code, bar_at + 1)); // LDS

    try testing.expectEqual(@as(u32, 1), kernel.launch.barrier_count);
}

test "a barrier widened past the workgroup is refused rather than narrowed to BAR.SYNC" {
    // BAR.SYNC synchronises one CTA. A kernel that asked for every warp of a core asked for more
    // than that, and emitting the narrower instruction would give it a weaker guarantee than it
    // was promised with nothing downstream able to tell. This backend has no wider barrier.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const n = try func.appendBlockParam(b, i32_t);
    try func.appendStore(b, n, tile);
    const bar = try func.appendStmtRaw(b, .{ .barrier = .{ .scope = .workgroup } });
    try gpu.attrs.setClusterBarrier(&func, bar);
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = tile } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}
test "a kernel with no barrier declares zero control barriers" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const n = try func.appendBlockParam(b, i32_t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(n) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), kernel.launch.barrier_count);
}

test "a subgroup barrier is refused, not lowered to a workgroup BAR.SYNC" {
    // BAR.SYNC makes every warp of the CTA wait. Using it for a warp-scope request would
    // deadlock a kernel whose other warps never reach the barrier, so the backend refuses.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const n = try func.appendBlockParam(b, i32_t);
    try func.appendBarrier(b, .subgroup);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(n) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a barrier INSIDE a divergent arm is refused" {
    // The Blackwell quirk, measured on the GB10: a divergent branch around a BAR.SYNC
    // corrupts a staged shared-memory tile. The BSSY/BSYNC pair this backend emits does not
    // save it, because BSYNC sits at the JOIN, after the arm's body. The other arm reaches
    // the merge without running the barrier, so this placement is refused rather than
    // trusted to a frontend that may not have predicated the guard. The condition reads
    // the thread index: a parameter-only condition is uniform, all threads take one arm
    // together, and that shape is the accepted test below.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const a = try func.appendBlockParam(entry, t);
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const r = try func.appendBlockParam(merge, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = tid, .rhs = a } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    try func.appendBarrier(then_b, .workgroup); // only ONE arm runs it
    const one = try func.appendInst(then_b, t, .{ .iconst = 1 });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{one}) } });
    const two = try func.appendInst(else_b, t, .{ .iconst = 2 });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{two}) } });
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(r) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a barrier inside an arm of a UNIFORM condition compiles" {
    // The other side of the same question. The condition is a pair of kernel parameters,
    // so the uniformity analysis proves every thread of the workgroup takes the same arm:
    // the barrier runs for all of them or for none, and the placement is safe without a
    // convergence barrier. This is the widening the old refusal test pinned as a separate
    // decision, now taken: ptxas compiles the same shape with no BSSY at all.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, t);
    const b = try func.appendBlockParam(entry, t);
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const r = try func.appendBlockParam(merge, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = b } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    try func.appendBarrier(then_b, .workgroup);
    const one = try func.appendInst(then_b, t, .{ .iconst = 1 });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{one}) } });
    const two = try func.appendInst(else_b, t, .{ .iconst = 2 });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{two}) } });
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(r) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(u32, 1), kernel.launch.barrier_count);

    // No convergence machinery for a uniform condition: no BCLEAR, no BSSY, no BSYNC.
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        switch (kernel.code[i] & 0xfff) {
            0x355, 0x945, 0x941 => return error.TestUnexpectedResult,
            else => {},
        }
    }
}

test "a barrier BEFORE and AFTER a divergent region is accepted" {
    // The same CFG, with the barrier moved out of the arm. Before the branch the warp is
    // still whole, and at the merge the BSYNC has reconverged it, so both placements are
    // safe and both must compile. This is the case vulcan is genuinely better off in than a
    // hand assembler with no reconvergence markers.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, t);
    const b = try func.appendBlockParam(entry, t);
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const r = try func.appendBlockParam(merge, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = b } });
    try func.appendBarrier(entry, .workgroup); // before the branch
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    const one = try func.appendInst(then_b, t, .{ .iconst = 1 });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{one}) } });
    const two = try func.appendInst(else_b, t, .{ .iconst = 2 });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{two}) } });
    try func.appendBarrier(merge, .workgroup); // at the join, after the BSYNC
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(r) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    var bars: usize = 0;
    var i: usize = 0;
    while (i < kernel.code.len) : (i += 4) {
        if (kernel.code[i] & 0xfff == 0xb1d) bars += 1;
    }
    try testing.expectEqual(@as(usize, 2), bars);
    try testing.expectEqual(@as(u32, 1), kernel.launch.barrier_count);
}

/// Build the tiled-matmul control shape into `func`: a counted loop whose body stages a tile,
/// waits, computes, and waits again. `trips` is the trip-count value the loop compares against,
/// which is what decides whether the loop is uniform. The caller owns `entry` and supplies
/// `trips`, so each test below changes only where the trip count comes from.
fn buildTileLoop(func: *Function, trips: Value, entry: Block) !void {
    const t = func.valueType(trips);
    const bool_t = try func.types.intern(.bool);
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const i = try func.appendBlockParam(head, t);
    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    func.setTerminator(entry, .{ .jump = .{ .target = head, .args = try func.internValues(&.{zero}) } });
    const c = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = trips } });
    try func.appendIf(head, c, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    try func.appendBarrier(body, .workgroup); // the tile is staged, wait for every thread
    const acc = try func.appendArithImm(body, t, .mul, i, 3); // stands in for the tile compute
    try func.appendBarrier(body, .workgroup); // the tile is consumed, wait before overwriting it
    const next = try func.appendArithImm(body, t, .add, acc, 1);
    func.setTerminator(body, .{ .jump = .{ .target = head, .args = try func.internValues(&.{next}) } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(trips) });
}

/// How many BAR.SYNC instructions a compiled kernel holds.
fn countBarSync(code: []const u32) usize {
    var bars: usize = 0;
    var i: usize = 0;
    while (i < code.len) : (i += 4) {
        if (code[i] & 0xfff == 0xb1d) bars += 1;
    }
    return bars;
}

test "a barrier in a LOOP body is accepted when the trip count is a kernel parameter" {
    // The tiled-matmul shape, and the reason the uniformity analysis exists. The trip count is
    // a scalar kernel parameter, so every thread of the workgroup reads the same number of
    // tiles and makes the same number of trips. No thread leaves the loop while another waits,
    // so both barriers in the body are safe.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const tiles = try func.appendBlockParam(entry, t);
    try buildTileLoop(&func, tiles, entry);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(usize, 2), countBarSync(kernel.code));
    try testing.expectEqual(@as(u32, 1), kernel.launch.barrier_count);
}

test "a barrier in a LOOP body is refused when the trip count comes from thread_id_x" {
    // The negative control for the acceptance above: the SAME shape, with the trip count tagged
    // as the thread index instead of read from the parameter block. Threads then leave the loop
    // at different trips, and a thread that leaves early skips a barrier the others still wait
    // at. A check that accepted every loop would pass the test above and fail this one.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    try buildTileLoop(&func, tid, entry);

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a barrier in a LOOP body is refused when the trip count is LOADED from memory" {
    // The conservative choice in `opt.uniform`, seen from the backend. Nothing proves that no
    // divergent thread wrote to the address, so the loaded tile count is not uniform and the
    // loop keeps the refusal. Passing the count as a scalar parameter is the way through.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const tiles = try func.appendInst(entry, t, .{ .load = .{ .ptr = p } });
    try buildTileLoop(&func, tiles, entry);

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a barrier in a LOOP body is refused when the trip count arrives as a block parameter" {
    // The same refusal as the `thread_id_x` case, reached through an EDGE instead of an operand.
    // The bound is handed to the loop header as a block argument, so nothing inside the header
    // names the thread index. An analysis that only walks operands would read the bound as
    // uniform here and admit a barrier that half the workgroup walks away from.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const i = try func.appendBlockParam(head, t);
    const bound = try func.appendBlockParam(head, t);
    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    func.setTerminator(entry, .{ .jump = .{ .target = head, .args = try func.internValues(&.{ zero, tid }) } });
    const c = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = bound } });
    try func.appendIf(head, c, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    try func.appendBarrier(body, .workgroup);
    const next = try func.appendArithImm(body, t, .add, i, 1);
    func.setTerminator(body, .{ .jump = .{ .target = head, .args = try func.internValues(&.{ next, bound }) } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(bound) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a UNIFORM if inside a uniform loop compiles around a barrier" {
    // The line this test pins has MOVED. The `if` sits in the loop body with both edges
    // inside the loop, and its condition is a pair of kernel parameters, so the whole
    // workgroup takes the same arm and the placement is safe: the barrier runs for every
    // thread of the workgroup or for none. The backend used to refuse this because it
    // could not prove the condition uniform; the uniformity analysis now can, the same
    // one the barrier legality check already trusted, so the kernel compiles with the
    // barrier declared and no convergence machinery around the branch.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const tiles = try func.appendBlockParam(entry, t);
    const limit = try func.appendBlockParam(entry, t);
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const guarded = try func.appendBlock();
    const latch = try func.appendBlock();
    const done = try func.appendBlock();
    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    func.setTerminator(entry, .{ .jump = .{ .target = head, .args = try func.internValues(&.{zero}) } });
    const i = try func.appendBlockParam(head, t);
    const c = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = tiles } });
    try func.appendIf(head, c, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    const guard = try func.appendInst(body, bool_t, .{ .icmp = .{ .op = .gt, .lhs = limit, .rhs = i } });
    try func.appendIf(body, guard, .{ .target = guarded, .args = &.{} }, .{ .target = latch, .args = &.{} });
    try func.appendBarrier(guarded, .workgroup);
    try func.setJump(guarded, latch, &.{});
    const next = try func.appendArithImm(latch, t, .add, i, 1);
    func.setTerminator(latch, .{ .jump = .{ .target = head, .args = try func.internValues(&.{next}) } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(tiles) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(u32, 1), kernel.launch.barrier_count);

    // No convergence machinery for a uniform condition: no BCLEAR, no BSSY, no BSYNC.
    var w: usize = 0;
    while (w < kernel.code.len) : (w += 4) {
        switch (kernel.code[w] & 0xfff) {
            0x355, 0x945, 0x941 => return error.TestUnexpectedResult,
            else => {},
        }
    }
}

test "a uniform loop nested inside a divergent guard is still refused" {
    // The exemption covers the loop's own exit branch and nothing else. The guard around the
    // whole loop is a separate divergent branch, and the threads it turns away reach the join
    // without running any of the loop's barriers.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    const tiles = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const pre = try func.appendBlock();
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();
    const four = try func.appendInst(entry, t, .{ .iconst = 4 });
    const guard = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = tid, .rhs = four } });
    try func.appendIf(entry, guard, .{ .target = pre, .args = &.{} }, .{ .target = done, .args = &.{} });
    const zero = try func.appendInst(pre, t, .{ .iconst = 0 });
    func.setTerminator(pre, .{ .jump = .{ .target = head, .args = try func.internValues(&.{zero}) } });
    const i = try func.appendBlockParam(head, t);
    const c = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = tiles } });
    try func.appendIf(head, c, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    try func.appendBarrier(body, .workgroup);
    const next = try func.appendArithImm(body, t, .add, i, 1);
    func.setTerminator(body, .{ .jump = .{ .target = head, .args = try func.internValues(&.{next}) } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(tiles) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

test "a divergent guard AROUND the barrier inside a uniform loop is still refused" {
    // The loop is uniform, so its own exit branch is exempt. The `if (tid < 4)` inside the body
    // is not, and the threads it turns away reach the latch without running the barrier. Each
    // branch is judged on its own, so the exemption on one does not cover the other.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const tid = try func.appendBlockParam(entry, t);
    const tiles = try func.appendBlockParam(entry, t);
    try gpu.attrs.setBuiltin(&func, tid, .thread_id_x);
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const guarded = try func.appendBlock();
    const latch = try func.appendBlock();
    const done = try func.appendBlock();
    const zero = try func.appendInst(entry, t, .{ .iconst = 0 });
    func.setTerminator(entry, .{ .jump = .{ .target = head, .args = try func.internValues(&.{zero}) } });
    const i = try func.appendBlockParam(head, t);
    const c = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = tiles } });
    try func.appendIf(head, c, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    const four = try func.appendInst(body, t, .{ .iconst = 4 });
    const guard = try func.appendInst(body, bool_t, .{ .icmp = .{ .op = .lt, .lhs = tid, .rhs = four } });
    try func.appendIf(body, guard, .{ .target = guarded, .args = &.{} }, .{ .target = latch, .args = &.{} });
    try func.appendBarrier(guarded, .workgroup); // only some threads run it
    try func.setJump(guarded, latch, &.{});
    const next = try func.appendArithImm(latch, t, .add, i, 1);
    func.setTerminator(latch, .{ .jump = .{ .target = head, .args = try func.internValues(&.{next}) } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(tiles) });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

/// The 4-bit field at bit `lo` of the instruction at index `i` in a compiled kernel's dword
/// stream. The atomic operation selector and the atomic type both live in such a field.
fn nibbleAt(code: []const u32, i: usize, comptime lo: usize) u32 {
    return (code[i * 4 + lo / 32] >> (lo % 32)) & 0xf;
}

/// Find the single instruction with opcode `want` in a compiled kernel, and fail if there is
/// not exactly one. Every atomic test below wants exactly one.
fn onlyOpAt(code: []const u32, want: u32) !usize {
    var found: ?usize = null;
    var i: usize = 0;
    while (i * 4 < code.len) : (i += 1) {
        if (opAt(code, i) == want) {
            try testing.expect(found == null); // exactly one, never two
            found = i;
        }
    }
    return found orelse error.NotFound;
}

test "a global atomic whose result is READ lowers to ATOMG with the right operation" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendBlockParam(b, i32_t);
    const old = try func.appendAtomicRmw(b, .{ .op = .min, .ptr = p, .value = v, .ordering = .seq_cst, .scope = .device });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(old) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const at = try onlyOpAt(kernel.code, encode.ATOMG_OPCODE);
    // The operation selector is the 4-bit field at bit 87, and `min` is 1.
    try testing.expectEqual(@backingInt(encode.AtomOp.min), nibbleAt(kernel.code, at, 87));
    // The atomic TYPE is the 4-bit field at bit 73, and a signed 32-bit operand is `i32`.
    // Signedness comes from the operand type alone, and it is what makes `min` a signed
    // comparison.
    try testing.expectEqual(@backingInt(encode.AtomType.i32), nibbleAt(kernel.code, at, 73));
    // No RED was emitted: the reading form is the ATOMG one.
    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.RED_OPCODE));
}

test "a global atomic whose result is UNREAD lowers to RED, which claims no scoreboard" {
    // This is the whole reason the IR result is optional. RED writes no register, so the
    // scheduler hands it no write barrier, and a fire-and-forget counter increment costs
    // none of the six scoreboards. The test above is the control: the same operation with
    // its result read produces ATOMG instead.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendBlockParam(b, u32_t);
    try func.appendAtomicRmwStmt(b, .{ .op = .add, .ptr = p, .value = v, .ordering = .relaxed, .scope = .device });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const at = try onlyOpAt(kernel.code, encode.RED_OPCODE);
    // RED's operation selector is only 3 bits wide, and `add` is 0.
    try testing.expectEqual(@as(u32, @backingInt(encode.AtomOp.add)), (kernel.code[at * 4 + 2] >> (87 - 64)) & 0x7);
    // An unsigned operand selects the unsigned atomic type.
    try testing.expectEqual(@backingInt(encode.AtomType.u32), nibbleAt(kernel.code, at, 73));
    // The destination field reads RZ, so no consumer can wait on it and the scheduler
    // records no write.
    try testing.expectEqual(encode.RZ, regAt(kernel.code, at, 16));
    // No ATOMG was emitted.
    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.ATOMG_OPCODE));
}

test "an unread global EXCHANGE lowers to ATOMG with an RZ destination, not RED" {
    // RED's operation field is 3 bits, so `exch` (8) does not fit it. An unread exchange
    // takes ATOMG with RZ instead, which discards the old value and still claims no
    // scoreboard, rather than truncating the selector to `add`.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendBlockParam(b, u32_t);
    try func.appendAtomicRmwStmt(b, .{ .op = .exchange, .ptr = p, .value = v, .ordering = .relaxed, .scope = .device });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const at = try onlyOpAt(kernel.code, encode.ATOMG_OPCODE);
    try testing.expectEqual(@backingInt(encode.AtomOp.exch), nibbleAt(kernel.code, at, 87));
    try testing.expectEqual(encode.RZ, regAt(kernel.code, at, 16));
    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.RED_OPCODE));
}

test "a SHARED-pointer atomic lowers to ATOMS, from the pointer type alone" {
    // The address space rides in the pointer type, exactly as it does for LDS and STS, so
    // no new attribute is needed. The global tests above are the control: the same
    // operation through a global pointer produces ATOMG or RED.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const v = try func.appendBlockParam(b, i32_t);
    const old = try func.appendAtomicRmw(b, .{ .op = .bit_xor, .ptr = tile, .value = v, .ordering = .relaxed, .scope = .workgroup });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(old) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const at = try onlyOpAt(kernel.code, encode.ATOMS_OPCODE);
    try testing.expectEqual(@backingInt(encode.AtomOp.bit_xor), nibbleAt(kernel.code, at, 87));
    try testing.expectEqual(@backingInt(encode.AtomType.i32), nibbleAt(kernel.code, at, 73));
    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.ATOMG_OPCODE));
    try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.RED_OPCODE));
}

test "an unread SHARED atomic still uses ATOMS, with RZ as its destination" {
    // The encoders have no shared reduction form, so ATOMS is the only shared instruction.
    // NAK writes RZ into the destination field for a `Dst::None` atomic and this matches:
    // the scheduler skips an RZ destination, so this claims no scoreboard either.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const tile = try func.appendBlockParam(b, shared_t);
    const v = try func.appendBlockParam(b, i32_t);
    try func.appendAtomicRmwStmt(b, .{ .op = .add, .ptr = tile, .value = v, .ordering = .relaxed, .scope = .workgroup });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    const at = try onlyOpAt(kernel.code, encode.ATOMS_OPCODE);
    try testing.expectEqual(encode.RZ, regAt(kernel.code, at, 16));
}

test "a compare-exchange lowers to the CAS opcode of its address space" {
    const allocator = testing.allocator;
    const spaces = [_]struct { space: ir.types.AddressSpace, want: u32 }{
        .{ .space = .global, .want = encode.ATOMG_CAS_OPCODE },
        .{ .space = .shared, .want = encode.ATOMS_CAS_OPCODE },
    };
    for (spaces) |s| {
        var func = Function.init(allocator);
        defer func.deinit();
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const ptr_t = try func.types.intern(.{ .ptr = s.space });
        const b = try func.appendBlock();
        const p = try func.appendBlockParam(b, ptr_t);
        const desired = try func.appendBlockParam(b, i32_t);
        const expected = try func.appendBlockParam(b, i32_t);
        const old = try func.appendAtomicRmw(b, .{
            .op = .compare_exchange,
            .ptr = p,
            .value = desired,
            .compare = expected,
            .ordering = .seq_cst,
            .scope = .workgroup,
        });
        func.setTerminator(b, .{ .ret = ir.function.Ret.one(old) });

        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        defer kernel.deinit(allocator);

        const at = try onlyOpAt(kernel.code, s.want);
        try testing.expectEqual(@backingInt(encode.AtomType.i32), nibbleAt(kernel.code, at, 73));
        // The compare operand goes in the bit-32 register field and the swap data in the
        // bit-64 one. Swapping the two silently inverts what the instruction does.
        try testing.expectEqual(gprOfTest(&func, expected), regAt(kernel.code, at, 32));
        try testing.expectEqual(gprOfTest(&func, desired), regAt(kernel.code, at, 64));
        // The plain forms were NOT emitted for a compare-exchange.
        try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.ATOMG_OPCODE));
        try testing.expectError(error.NotFound, onlyOpAt(kernel.code, encode.ATOMS_OPCODE));
    }
}

/// The register a kernel parameter lands in, recomputed the way a COMPUTE kernel's allocation is,
/// so the CAS test can name the operand registers without reaching into the isel's private map.
fn gprOfTest(func: *const Function, v: Value) u8 {
    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(std.testing.allocator);
    var max_reg: u8 = r_outptr + 1;
    // An empty fold: the atomic kernels this helper serves contain no multiply-add, so
    // nothing here changes when contraction is on.
    const fma = FmaFold{};
    assignLocsWimmer(std.testing.allocator, func, .compute, &locs, &max_reg, &fma, null) catch unreachable;
    return gprOf(locs, v);
}

/// The register `compileShaderOpts` gives `v`, recomputed by running the SAME pre-passes in
/// the same order it does. A contraction test needs this and not `gprOfTest`: the fused
/// instruction names the MULTIPLY's operand registers, and keeping those operands live to
/// the add is itself part of what the allocation decides.
///
/// Every pre-pass here is idempotent, so calling this after `compileKernel` on the same
/// function gives the allocation that kernel used.
fn gprOfCompiled(func: *Function, v: Value, options: Options) u8 {
    const allocator = std.testing.allocator;
    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    foldConstantsToImm(func);
    var disp = DispFold{};
    defer disp.deinit(allocator);
    foldAddressDisplacements(allocator, func, &disp) catch unreachable;
    var fma = FmaFold{};
    defer fma.deinit(allocator);
    scanFma(allocator, func, options, &fma) catch unreachable;
    var max_reg: u8 = r_outptr + 1;
    assignLocsWimmer(allocator, func, .compute, &locs, &max_reg, &fma, null) catch unreachable;
    return gprOf(locs, v);
}

fn memoryPointer(func: *const Function, inst: ir.function.Inst) Value {
    return switch (func.opcode(inst)) {
        .load => |load| load.ptr,
        .store => |store| store.ptr,
        else => unreachable,
    };
}

test "address folding accepts only complete B16 B32 and B64 byte ranges" {
    const allocator = testing.allocator;
    const field_min: i64 = -(1 << 23);
    const field_max: i64 = (1 << 23) - 1;
    const widths = [_]struct { kind: ir.types.TypeKind, bytes: u8 }{
        .{ .kind = .{ .int = .{ .signedness = .unsigned, .bits = 16 } }, .bytes = 2 },
        .{ .kind = .{ .int = .{ .signedness = .unsigned, .bits = 32 } }, .bytes = 4 },
        .{ .kind = .{ .ptr = .global }, .bytes = 8 },
    };
    for (widths) |width| for ([_]bool{ false, true }) |store_direction| {
        const max_base = field_max - (width.bytes - 1);
        const boundaries = [_]struct { displacement: i64, folds: bool }{
            .{ .displacement = field_min, .folds = true },
            .{ .displacement = field_min - 1, .folds = false },
            .{ .displacement = max_base, .folds = true },
            // Byte zero fits, but the inclusive final byte does not.
            .{ .displacement = max_base + 1, .folds = false },
            .{ .displacement = field_max, .folds = false },
        };
        for (boundaries) |boundary| {
            var func = Function.init(allocator);
            defer func.deinit();
            const value_t = try func.types.intern(width.kind);
            const ptr_t = try func.types.ptrGlobal();
            const b = try func.appendBlock();
            const base = try func.appendBlockParam(b, ptr_t);
            const address = try func.appendArithImm(b, ptr_t, .add, base, boundary.displacement);
            const access: ir.function.Inst = if (store_direction) access: {
                const value = try func.appendBlockParam(b, value_t);
                const index = func.instCount();
                try func.appendStore(b, value, address);
                break :access @fromBackingInt(@intCast(index));
            } else func.definingInst(try func.appendInst(b, value_t, .{ .load = .{ .ptr = address } })).?;
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

            var fold = DispFold{};
            defer fold.deinit(allocator);
            try foldAddressDisplacements(allocator, &func, &fold);
            if (boundary.folds) {
                try testing.expectEqual(base, memoryPointer(&func, access));
                try testing.expectEqual(@as(i32, @intCast(boundary.displacement)), fold.offsetOf(access));
            } else {
                try testing.expectEqual(address, memoryPointer(&func, access));
                try testing.expectEqual(@as(i32, 0), fold.offsetOf(access));
            }
        }
    };
}

test "address folding uses checked arithmetic before a partial chain rewrite" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const base = try func.appendBlockParam(b, ptr_t);
    const huge = try func.appendArithImm(b, ptr_t, .add, base, std.math.maxInt(i64));
    const outer = try func.appendArithImm(b, ptr_t, .add, huge, 1);
    const loaded = try func.appendInst(b, u32_t, .{ .load = .{ .ptr = outer } });
    const access = func.definingInst(loaded).?;
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var fold = DispFold{};
    defer fold.deinit(allocator);
    try foldAddressDisplacements(allocator, &func, &fold);
    // The outer one-byte step is legal. Adding it to maxInt is not, so the walk stops at
    // `huge` instead of wrapping the chain onto the original base.
    try testing.expectEqual(huge, memoryPointer(&func, access));
    try testing.expectEqual(@as(i32, 1), fold.offsetOf(access));
}

test "constant pointer increments collapse into the last address" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const base = try func.appendBlockParam(b, ptr_t);
    const p1 = try func.appendArithImm(b, ptr_t, .add, base, 4);
    const p2 = try func.appendArithImm(b, ptr_t, .add, p1, 4);
    const p3 = try func.appendArithImm(b, ptr_t, .add, p2, -2);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(p3) });

    collapsePointerAddChains(&func);

    const folded = func.opcode(func.definingInst(p3).?).arith_imm;
    try testing.expectEqual(base, folded.lhs);
    try testing.expectEqual(@as(i64, 6), folded.imm);
}

test "a shared atomic wider than workgroup scope is refused, not silently narrowed" {
    // ATOMS is Strong(CTA) in the hardware. Emitting it for a device- or system-scope
    // request would order less than the program asked for, so it is refused. The
    // workgroup control proves the refusal comes from the scope and nothing else.
    const allocator = testing.allocator;
    const scopes = [_]struct { scope: ir.function.AtomicScope, ok: bool }{
        .{ .scope = .workgroup, .ok = true },
        .{ .scope = .device, .ok = false },
        .{ .scope = .system, .ok = false },
    };
    for (scopes) |s| {
        var func = Function.init(allocator);
        defer func.deinit();
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const shared_t = try func.types.intern(.{ .ptr = .shared });
        const b = try func.appendBlock();
        const tile = try func.appendBlockParam(b, shared_t);
        const v = try func.appendBlockParam(b, i32_t);
        try func.appendAtomicRmwStmt(b, .{ .op = .add, .ptr = tile, .value = v, .ordering = .relaxed, .scope = s.scope });
        func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

        if (s.ok) {
            var kernel = try compileKernel(allocator, &func, nvidia_abi);
            defer kernel.deinit(allocator);
            _ = try onlyOpAt(kernel.code, encode.ATOMS_OPCODE);
        } else {
            try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
        }
    }
}

test "an atomic on a narrow integer is refused, not widened to 32 bits" {
    // There is no byte or half-word atomic. Widening the access would read and write the
    // three bytes beside it, which is a data race this backend would have created itself.
    // The i32 control proves the refusal comes from the width.
    const allocator = testing.allocator;
    const widths = [_]struct { bits: u16, ok: bool }{ .{ .bits = 32, .ok = true }, .{ .bits = 8, .ok = false }, .{ .bits = 16, .ok = false } };
    for (widths) |w| {
        var func = Function.init(allocator);
        defer func.deinit();
        const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = w.bits } });
        const ptr_t = try func.types.ptrGlobal();
        const b = try func.appendBlock();
        const p = try func.appendBlockParam(b, ptr_t);
        const v = try func.appendBlockParam(b, t);
        try func.appendAtomicRmwStmt(b, .{ .op = .add, .ptr = p, .value = v, .ordering = .relaxed, .scope = .device });
        func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

        if (w.ok) {
            var kernel = try compileKernel(allocator, &func, nvidia_abi);
            defer kernel.deinit(allocator);
            _ = try onlyOpAt(kernel.code, encode.RED_OPCODE);
        } else {
            try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
        }
    }
}

test "an atomic inside a divergent arm compiles, unlike a barrier" {
    // An atomic in a divergent arm is well defined: the threads that take the arm apply it
    // and the hardware serialises them. `checkBarrierConvergence` refuses the same CFG with
    // a barrier in the arm, and this test pins that the atomic is NOT given that treatment.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();

    const entry = try func.appendBlock();
    const p = try func.appendBlockParam(entry, ptr_t);
    const a = try func.appendBlockParam(entry, t);
    const bv = try func.appendBlockParam(entry, t);
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const r = try func.appendBlockParam(merge, t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = bv } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    try func.appendAtomicRmwStmt(then_b, .{ .op = .add, .ptr = p, .value = a, .ordering = .relaxed, .scope = .device });
    const one = try func.appendInst(then_b, t, .{ .iconst = 1 });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{one}) } });
    const two = try func.appendInst(else_b, t, .{ .iconst = 2 });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{two}) } });
    func.setTerminator(merge, .{ .ret = ir.function.Ret.one(r) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    _ = try onlyOpAt(kernel.code, encode.RED_OPCODE);
}

test "a compute kernel whose entry a branch reaches refuses, and the forward edge compiles" {
    // `layoutParams` reads the entry parameter list to place every slot and to decide whether
    // the launch-shape region is present, and the prologue walks the same list. `mem2reg`
    // adds and removes block parameters on any block with a predecessor, so the two would
    // stop agreeing. The negative control is the same two blocks with the edge forward.
    const allocator = testing.allocator;
    {
        var func = Function.init(allocator);
        defer func.deinit();
        const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const ptr_t = try func.types.ptrGlobal();
        const b0 = try func.appendBlock();
        const out = try func.appendBlockParam(b0, ptr_t);
        const v = try func.appendBlockParam(b0, t);
        try gpu.attrs.setBuiltin(&func, v, .grid_dim_x);
        try func.appendStore(b0, v, out);
        const back = try func.appendBlock();
        try func.setJump(b0, back, &.{});
        try func.setJump(back, b0, &.{});
        try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
    }
    {
        var func = Function.init(allocator);
        defer func.deinit();
        const t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const ptr_t = try func.types.ptrGlobal();
        const b0 = try func.appendBlock();
        const out = try func.appendBlockParam(b0, ptr_t);
        const v = try func.appendBlockParam(b0, t);
        try gpu.attrs.setBuiltin(&func, v, .grid_dim_x);
        try func.appendStore(b0, v, out);
        const tail = try func.appendBlock();
        try func.setJump(b0, tail, &.{});
        func.setTerminator(tail, .{ .ret = ir.function.Ret.none() });
        var kernel = try compileKernel(allocator, &func, nvidia_abi);
        kernel.deinit(allocator);
    }
}

/// The 32-bit immediate of the instruction at index `i`. It sits in the second dword, which is
/// where `encode.movImm` writes it.
fn immAt(code: []const u32, i: usize) u32 {
    return code[i * 4 + 1];
}

test "a shared alloca lowers to a MOV of its frame offset, and two of them do not overlap" {
    // The whole shared-alloca lowering in one shape. A shared address is a 32-bit byte offset
    // into the CTA's window, so the address of a slot is the offset the frame assigned and
    // nothing else: no pointer pair, no base register, no LDC. The two slots must land at
    // distinct offsets, or a kernel would stage both tiles on top of each other and read one
    // thread's data as another's.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const tile_t = try func.types.intern(.{ .array = .{ .len = 32, .elem = f32_t } });
    const small_t = try func.types.intern(.{ .array = .{ .len = 16, .elem = i32_t } });
    const b = try func.appendBlock();
    const n = try func.appendBlockParam(b, i32_t);
    const tile = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = tile_t } });
    const small = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = small_t } });
    try func.appendStore(b, n, tile);
    try func.appendStore(b, n, small);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // LDC n, MOV tile, MOV small, STS, STS, EXIT. No LDC for either slot.
    try testing.expectEqual(@as(usize, 6), bodyLen(kernel.code));
    try testing.expectEqual(@as(u32, 0xb82), opAt(kernel.code, 0)); // LDC n
    try testing.expectEqual(@as(u32, 0x802), opAt(kernel.code, 1)); // MOV immediate
    try testing.expectEqual(@as(u32, 0x802), opAt(kernel.code, 2));
    try testing.expectEqual(@as(u32, 0x988), opAt(kernel.code, 3)); // STS, not STG (0x986)
    try testing.expectEqual(@as(u32, 0x988), opAt(kernel.code, 4));

    // The first slot starts the window and the second follows it, 32 floats along.
    try testing.expectEqual(@as(u32, 0), immAt(kernel.code, 1));
    try testing.expectEqual(@as(u32, 128), immAt(kernel.code, 2));
    // Each STS addresses the register its own MOV wrote, so the two stores reach two slots.
    try testing.expectEqual(regAt(kernel.code, 1, 16), regAt(kernel.code, 3, 24));
    try testing.expectEqual(regAt(kernel.code, 2, 16), regAt(kernel.code, 4, 24));
    try testing.expect(regAt(kernel.code, 1, 16) != regAt(kernel.code, 2, 16));

    // The runtime sizes the CTA window from this, and it is the frame the isel placed.
    try testing.expectEqual(@as(u32, 128 + 64), kernel.launch.shared_bytes);
}

test "a shared alloca's element address is ONE 32-bit IADD3, with no carry chain" {
    // The M1.5 address-space rule, checked on an alloca rather than on a parameter:
    // `tile + i` keeps the shared space, so it stays a plain integer add of the frame offset
    // and its accesses stay LDS and STS. A carry chain here would mean the allocator had given
    // the slot a register PAIR and the second register held a meaningless high word.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const tile_t = try func.types.intern(.{ .array = .{ .len = 8, .elem = i32_t } });
    const b = try func.appendBlock();
    const i = try func.appendBlockParam(b, i32_t);
    const tile = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = tile_t } });
    const elem = try func.appendInst(b, shared_t, .{ .arith = .{ .op = .add, .lhs = tile, .rhs = i } });
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = elem } });
    try func.appendStore(b, v, elem);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // LDC i, MOV tile, IADD3, LDS, STS, EXIT. A global pointer would need two IADD3s here.
    try testing.expectEqual(@as(usize, 6), bodyLen(kernel.code));
    try testing.expectEqual(@as(u32, 0x802), opAt(kernel.code, 1)); // MOV frame offset
    try testing.expectEqual(@as(u32, 0x210), opAt(kernel.code, 2)); // the ONE IADD3
    try testing.expectEqual(@as(u32, 0x984), opAt(kernel.code, 3)); // LDS
    try testing.expectEqual(@as(u32, 0x988), opAt(kernel.code, 4)); // STS
    // The add reads the MOV's register, and both accesses address the add's result.
    try testing.expectEqual(regAt(kernel.code, 1, 16), regAt(kernel.code, 2, 24));
    try testing.expectEqual(regAt(kernel.code, 2, 16), regAt(kernel.code, 3, 24));
    try testing.expectEqual(regAt(kernel.code, 2, 16), regAt(kernel.code, 4, 24));
    try testing.expectEqual(@as(u32, 32), kernel.launch.shared_bytes);
}

test "a shared frame larger than the target window is refused, not truncated" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const big_t = try func.types.intern(.{ .array = .{ .len = 64 * 1024, .elem = f32_t } });
    const b = try func.appendBlock();
    _ = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = big_t } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    try testing.expectError(error.SharedMemoryTooLarge, compileKernel(allocator, &func, nvidia_abi));
}

test "a declared shared_bytes that disagrees with the assigned frame is refused" {
    // The frontend says 64 bytes and the frame places 128. Reporting either number would give
    // the runtime a window the kernel does not have, and a shared access past the end of a CTA
    // window is not faulted on this hardware.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const tile_t = try func.types.intern(.{ .array = .{ .len = 32, .elem = f32_t } });
    const b = try func.appendBlock();
    _ = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = tile_t } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    try gpu.attrs.setSharedBytes(&func, 64);

    try testing.expectError(error.SharedFrameMismatch, compileKernel(allocator, &func, nvidia_abi));
}

test "a declared shared_bytes that AGREES with the frame compiles, the negative control" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const tile_t = try func.types.intern(.{ .array = .{ .len = 32, .elem = f32_t } });
    const b = try func.appendBlock();
    _ = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = tile_t } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    try gpu.attrs.setSharedBytes(&func, 128);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expectEqual(@as(u32, 128), kernel.launch.shared_bytes);
}

test "a shared alloca beside a shared PARAMETER is refused" {
    // Both claim offset 0 of one window, and nothing in the IR says that they do not overlap.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const extern_tile = try func.appendBlockParam(b, shared_t);
    const own_tile = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = i32_t } });
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = extern_tile } });
    try func.appendStore(b, v, own_tile);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    try testing.expectError(error.SharedFrameAliasesParameter, compileKernel(allocator, &func, nvidia_abi));
}

test "a graphics stage rejects a shared alloca instead of placing a workgroup frame" {
    // A graphics stage has no workgroup, so it has no workgroup shared memory. This is the
    // alloca half of the same refusal a shared POINTER parameter already gets.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const shared_t = try func.types.intern(.{ .ptr = .shared });
    const b = try func.appendBlock();
    const uv = try func.appendBlockParam(b, f32_t);
    const tile = try func.appendInst(b, shared_t, .{ .alloca = .{ .elem = f32_t } });
    try func.appendStore(b, uv, tile);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    try testing.expectError(error.Unsupported, compileShader(allocator, &func, .fragment, nvidia_abi));
}

test "a PRIVATE alloca is still refused, and takes no room in the shared window" {
    // The negative control for the whole feature. Only a `ptr(shared)` alloca gets a frame
    // slot; an ordinary stack slot has no backing on this target and keeps its refusal.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const private_t = try func.types.intern(.{ .ptr = .private });
    const b = try func.appendBlock();
    const n = try func.appendBlockParam(b, i32_t);
    const slot = try func.appendInst(b, private_t, .{ .alloca = .{ .elem = i32_t } });
    try func.appendStore(b, n, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    try testing.expectError(error.Unsupported, compileKernel(allocator, &func, nvidia_abi));
}

/// Run a list of edge moves through `emitParallelCopy` and simulate the MOVs it emits over a
/// register file, so a test can compare the result against the parallel assignment the moves
/// describe. `initial[r]` is what register r holds before the edge.
fn simulateParallelCopy(allocator: std.mem.Allocator, moves: []const EdgeMove, initial: [256]u32) ![256]u32 {
    var list: std.ArrayList(EdgeMove) = .empty;
    defer list.deinit(allocator);
    try list.appendSlice(allocator, moves);
    var code: std.ArrayList(Inst) = .empty;
    defer code.deinit(allocator);
    try emitParallelCopy(allocator, &code, &list, r_scratch);

    var regs = initial;
    for (code.items) |inst| {
        try testing.expectEqual(@as(u32, 0x202), inst[0] & 0xfff); // MOV, register form
        const dst: u8 = @truncate(inst[0] >> 16);
        const src: u8 = @truncate(inst[1]);
        regs[dst] = regs[src];
    }
    return regs;
}

test "a CYCLE of edge moves still delivers every value" {
    // The five-way block-argument permutation that came out wrong. Emitted in order, the
    // first MOV destroys R4 and the value it held never reaches R7, which read back zero.
    // A parallel assignment must deliver all five.
    const allocator = testing.allocator;
    const moves = [_]EdgeMove{
        .{ .dst = 4, .src = 9 },
        .{ .dst = 5, .src = 7 },
        .{ .dst = 7, .src = 4 },
        .{ .dst = 8, .src = 5 },
        .{ .dst = 9, .src = 8 },
    };
    var initial: [256]u32 = @splat(0);
    for (4..10) |r| initial[r] = @intCast(0x100 + r);

    const regs = try simulateParallelCopy(allocator, &moves, initial);
    for (moves) |m| {
        try testing.expectEqual(initial[m.src], regs[m.dst]);
    }
}

test "a SWAP of two edge moves still delivers both values" {
    // The smallest cycle. Two plain MOVs give both registers the same value.
    const allocator = testing.allocator;
    const moves = [_]EdgeMove{
        .{ .dst = 4, .src = 5 },
        .{ .dst = 5, .src = 4 },
    };
    var initial: [256]u32 = @splat(0);
    initial[4] = 0xaaaa;
    initial[5] = 0xbbbb;

    const regs = try simulateParallelCopy(allocator, &moves, initial);
    try testing.expectEqual(@as(u32, 0xbbbb), regs[4]);
    try testing.expectEqual(@as(u32, 0xaaaa), regs[5]);
}

test "a CHAIN of edge moves needs no scratch register" {
    // The negative control. `R4 <- R5 <- R6` has a safe order, so the ordering must find it
    // and emit exactly one MOV per move, with none through the scratch register. A copy
    // that always parked through the scratch would pass the two tests above and double the
    // instruction count of every ordinary edge.
    const allocator = testing.allocator;
    var list: std.ArrayList(EdgeMove) = .empty;
    defer list.deinit(allocator);
    try list.appendSlice(allocator, &.{
        .{ .dst = 4, .src = 5 },
        .{ .dst = 5, .src = 6 },
    });
    var code: std.ArrayList(Inst) = .empty;
    defer code.deinit(allocator);
    try emitParallelCopy(allocator, &code, &list, r_scratch);

    try testing.expectEqual(@as(usize, 2), code.items.len);
    for (code.items) |inst| {
        try testing.expect(@as(u8, @truncate(inst[0] >> 16)) != r_scratch);
    }
}

// ---------------------------------------------------------------------------
// The shared Wimmer-Franz allocator on the compute path. See `assignLocsWimmer`.
// ---------------------------------------------------------------------------

/// The opcode of a register-to-register MOV (`encode.movReg`: base 0x002, form 1).
const MOV_REG: u32 = 0x202;

/// How many register copies `emitMoves` emits over every edge of `func` under the locations
/// `locs` holds. This is the edge-copy cost of one allocation, and lowering it is the whole
/// reason the compute path moved to the shared allocator. It counts exactly what `emitMoves`
/// counts: one copy per differing register, two for a 64-bit address pair.
fn edgeCopyCount(func: *const Function, locs: std.AutoHashMapUnmanaged(Value, Loc)) usize {
    var n: usize = 0;
    for (0..func.blockCount()) |bi| {
        const block: Block = @fromBackingInt(@intCast(bi));
        for (func.blockInsts(block)) |inst| {
            if (func.opcode(inst) != .@"if") continue;
            const cf = func.opcode(inst).@"if";
            n += edgeCopyCountOne(func, locs, cf.then);
            n += edgeCopyCountOne(func, locs, cf.@"else");
        }
        if (func.terminator(block)) |term| switch (term) {
            .jump => |j| n += edgeCopyCountOne(func, locs, j),
            .ret => {},
        };
    }
    return n;
}

fn edgeCopyCountOne(func: *const Function, locs: std.AutoHashMapUnmanaged(Value, Loc), jump: ir.function.Jump) usize {
    var n: usize = 0;
    for (func.blockArgs(jump), func.blockParams(jump.target)) |arg, param| {
        const dst = gprOf(locs, param);
        const src = gprOf(locs, arg);
        const span: u8 = if (isWidePtr(func, param)) 2 else 1;
        var i: u8 = 0;
        while (i < span) : (i += 1) {
            if (dst + i != src + i) n += 1;
        }
    }
    return n;
}

/// Build `out = a0 * a1 * ... over a counted loop that carries `carried` accumulators`, the
/// shape whose edge copies this backend used to pay per trip. Every accumulator is multiplied
/// and added by a constant, so each one is a separate carried value.
fn buildCarriedLoop(func: *Function, carried: usize) Error!void {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const head = try func.appendBlock();
    const body = try func.appendBlock();
    const done = try func.appendBlock();

    const trips = try func.appendBlockParam(entry, i32_t);
    const seed = try func.appendBlockParam(entry, f32_t);
    var init_args: [5]Value = undefined;
    init_args[0] = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    for (0..carried) |k| {
        init_args[k + 1] = try func.appendArithImm(entry, f32_t, .add, seed, @as(i64, @intCast(k + 1)));
    }
    func.setTerminator(entry, .{ .jump = .{
        .target = head,
        .args = try func.internValues(init_args[0 .. carried + 1]),
    } });

    const t = try func.appendBlockParam(head, i32_t);
    var acc: [4]Value = undefined;
    for (0..carried) |k| acc[k] = try func.appendBlockParam(head, f32_t);
    const more = try func.appendInst(head, bool_t, .{ .icmp = .{ .op = .lt, .lhs = t, .rhs = trips } });
    try func.appendIf(head, more, .{ .target = body, .args = &.{} }, .{ .target = done, .args = acc[0..carried] });

    var next_args: [5]Value = undefined;
    for (0..carried) |k| {
        const m = try func.appendArithImm(body, f32_t, .mul, acc[k], @as(i64, 0x3f666666));
        next_args[k + 1] = try func.appendArithImm(body, f32_t, .add, m, @as(i64, 0x3d4ccccd));
    }
    next_args[0] = try func.appendArithImm(body, i32_t, .add, t, 1);
    func.setTerminator(body, .{ .jump = .{
        .target = head,
        .args = try func.internValues(next_args[0 .. carried + 1]),
    } });

    var out: [4]Value = undefined;
    for (0..carried) |k| out[k] = try func.appendBlockParam(done, f32_t);
    var s = out[0];
    for (out[1..carried]) |x| s = try func.appendInst(done, f32_t, .{ .arith = .{ .op = .mul, .lhs = s, .rhs = x } });
    func.setTerminator(done, .{ .ret = ir.function.Ret.one(s) });
}

/// Run the pre-passes `compileShaderOpts` runs, then the compute allocator, and give back the
/// locations. The pre-passes are idempotent, so this reproduces what a compile decided.
fn locsUnder(allocator: std.mem.Allocator, func: *Function, locs: *std.AutoHashMapUnmanaged(Value, Loc)) !void {
    foldConstantsToImm(func);
    var disp = DispFold{};
    defer disp.deinit(allocator);
    try foldAddressDisplacements(allocator, func, &disp);
    var fma = FmaFold{};
    defer fma.deinit(allocator);
    try scanFma(allocator, func, .{}, &fma);
    var max_reg: u8 = r_outptr + 1;
    try assignLocsWimmer(allocator, func, .compute, locs, &max_reg, &fma, null);
}

test "the shared allocator coalesces loop edge copies" {
    // A block parameter that gets a fresh register costs one copy per carried value on every
    // edge. The shared allocator hints the parameter onto the argument's register where they do
    // not interfere, which makes the entry and exit edges free.
    const allocator = testing.allocator;
    for ([_]usize{ 2, 3, 4 }) |carried| {
        var func = Function.init(allocator);
        defer func.deinit();
        try buildCarriedLoop(&func, carried);

        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        try locsUnder(allocator, &func, &locs);
        const copies = edgeCopyCount(&func, locs);

        // What is left is the back edge, whose arguments are defined AFTER the parameters they
        // feed, so each chain ends in whatever register its last instruction took.
        try testing.expect(copies <= carried + 1);
    }
}

test "a compute kernel's block-parameter copies survive into the emitted stream as no-ops" {
    // The end-to-end half of the test above: a compiled kernel has to CONTAIN fewer MOVs, not
    // just a better location map. A four-accumulator loop pays the old allocator a copy on the
    // entry edge, the exit edge and the back edge for every carried value.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildCarriedLoop(&func, 4);

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // Five carried values over three edges is fifteen copies under the old scan. Coalescing
    // clears the entry and the exit edge outright.
    try testing.expect(countOp(kernel.code, MOV_REG) <= 5);
    try testing.expectEqual(@as(usize, 4), countOp(kernel.code, FFMA_ADD_IMM));
}

test "a contracted multiply-add keeps its own sources alive across the suppressed multiply" {
    // THE SILENT WRONG ANSWER THIS GUARDS. Contraction emits nothing for the multiply and makes
    // the fused add read the multiply's operands. In the IR those operands are read by the
    // multiply and die there, so an allocator that believes the IR hands their registers to a
    // value defined in between, and the FFMA then multiplies that value instead. Here `spacer`
    // is exactly such a value: defined after the multiply and live past the fused add.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, f32_t);
    const y = try func.appendBlockParam(b, f32_t);
    const z = try func.appendBlockParam(b, f32_t);
    const w = try func.appendBlockParam(b, f32_t);
    const prod = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = y } });
    const spacer = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = z, .rhs = w } });
    const fused = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = prod, .rhs = z } });
    const use = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = fused, .rhs = spacer } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(use) });

    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    try locsUnder(allocator, &func, &locs);

    // The two multiply sources must not share a register with the value defined between the
    // multiply and the add.
    try testing.expect(gprOf(locs, x) != gprOf(locs, spacer));
    try testing.expect(gprOf(locs, y) != gprOf(locs, spacer));
}

test "a route goes with a graphics stage and a compute kernel takes none" {
    // A compute kernel keeps one register per value, so it gets no route. A graphics stage
    // needs one to replay a split. Each mismatch is refused, and the matching cases work.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const b = try func.appendBlock();
    const x = try func.appendBlockParam(b, f32_t);
    const y = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = x, .rhs = x } });
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(y) });

    const fma = FmaFold{};
    for ([_]Stage{ .vertex, .fragment }) |stage| {
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, assignLocsWimmer(allocator, &func, stage, &locs, &max_reg, &fma, null));
        var route = Route{};
        defer route.deinit(allocator);
        try assignLocsWimmer(allocator, &func, stage, &locs, &max_reg, &fma, &route);
        try testing.expect(locs.count() > 0);
        try testing.expect(!route.active);
    }
    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    var max_reg: u8 = r_outptr + 1;
    var route = Route{};
    defer route.deinit(allocator);
    try testing.expectError(error.Unsupported, assignLocsWimmer(allocator, &func, .compute, &locs, &max_reg, &fma, &route));
    try assignLocsWimmer(allocator, &func, .compute, &locs, &max_reg, &fma, null);
    try testing.expect(locs.count() > 0);
}

/// One hand-built `wimmer.Allocation` for the refusal tests below. The allocator itself only
/// produces these shapes under register pressure a kernel with 251 GPRs does not reach, so the
/// guard is exercised by handing `wimmerLocsFrom` the shape directly.
fn oneSegmentAlloc(allocator: std.mem.Allocator, v: Value, segs: []const wimmer.Segment) !wimmer.Allocation {
    var result: wimmer.Allocation = .{};
    const owned = try allocator.alloc(wimmer.Segment, segs.len);
    @memcpy(owned, segs);
    try result.segments.put(allocator, v, owned);
    return result;
}

test "every allocation shape this emitter cannot realize is refused, not emitted" {
    // A REGISTER ALLOCATOR BUG IS A SILENTLY WRONG ANSWER. The emitter holds ONE location per
    // value for the whole kernel, so a split, a spill slot, an intra-block move or a
    // cross-block location change has nowhere to go. Each is refused here. The last case is the
    // control: a single register segment is accepted.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, f32_t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.one(v) });

    // A value split across two registers.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{ .{ .from = 0, .loc = .{ .reg = 4 } }, .{ .from = 3, .loc = .{ .reg = 5 } } });
        defer result.deinit(allocator);
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null));
    }
    // A value in a spill slot.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{.{ .from = 0, .loc = .{ .slot = 0 } }});
        defer result.deinit(allocator);
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null));
    }
    // An intra-block spill, reload or move.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{.{ .from = 0, .loc = .{ .reg = 4 } }});
        defer result.deinit(allocator);
        result.actions = try allocator.alloc(wimmer.Action, 1);
        result.actions[0] = .{ .at = 1, .kind = .move, .class = gpr_class, .src = .{ .reg = 4 }, .dst = .{ .reg = 5 }, .value = v };
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null));
    }
    // A location that changes across a control-flow edge.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{.{ .from = 0, .loc = .{ .reg = 4 } }});
        defer result.deinit(allocator);
        result.needs_resolution = true;
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null));
    }
    // A PREDICATE move: the predicate class scratch is the 64-bit-add carry predicate, so a
    // routed predicate move would destroy a carry. See `wimmer_pred_scratch`.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{.{ .from = 0, .loc = .{ .reg = 4 } }});
        defer result.deinit(allocator);
        result.edge_moves = try allocator.alloc(wimmer.EdgeMoves, 1);
        const moves = try allocator.alloc(wimmer.Move, 1);
        moves[0] = .{ .src = .{ .reg = 0 }, .dst = .{ .reg = 1 }, .class = pred_class, .value = v };
        result.edge_moves[0] = .{ .pred = b, .succ = b, .moves = moves };
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try testing.expectError(error.Unsupported, wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null));
    }
    // The control: one register segment, which the emitter CAN realize.
    {
        var result = try oneSegmentAlloc(allocator, v, &.{.{ .from = 0, .loc = .{ .reg = 4 } }});
        defer result.deinit(allocator);
        var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
        defer locs.deinit(allocator);
        var max_reg: u8 = r_outptr + 1;
        try wimmerLocsFrom(allocator, &func, &result, &locs, &max_reg, null);
        try testing.expectEqual(@as(u8, 4), gprOf(locs, v));
        try testing.expectEqual(@as(u8, 4), max_reg);
    }
}

test "a 64-bit address takes an even-aligned pair, and two of them never overlap" {
    // The width rule the shared allocator reads out of `isWidePtr`. A pointer that landed on an
    // odd base, or on a pair overlapping another pointer's pair, addresses another place with
    // no diagnostic.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const p0 = try func.appendBlockParam(b, ptr_t);
    const p1 = try func.appendBlockParam(b, ptr_t);
    const p2 = try func.appendBlockParam(b, ptr_t);
    const v = try func.appendInst(b, i32_t, .{ .load = .{ .ptr = p0 } });
    try func.appendStore(b, v, p1);
    try func.appendStore(b, v, p2);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    try locsUnder(allocator, &func, &locs);

    const regs = [_]u8{ gprOf(locs, p0), gprOf(locs, p1), gprOf(locs, p2) };
    for (regs) |r| {
        try testing.expectEqual(@as(u8, 0), r % 2);
        try testing.expect(r >= value_reg_base);
    }
    for (regs, 0..) |a, i| {
        for (regs[i + 1 ..]) |c| {
            try testing.expect(a + 1 < c or c + 1 < a);
        }
    }
}

test "a CRITICAL edge compiles: the arms carry their own block-parameter copies" {
    // The shared allocator normally demands that critical edges be split first, because a
    // resolution move has no block to sit in: the source has a sibling edge and the target has
    // another predecessor. THIS backend has a third place. It lays a conditional out as a
    // per-arm branch sequence, so each arm's copies run only on the path that edge takes, and
    // `wimmerLocsFrom` refuses the cross-block location changes that are the other half of what
    // the precondition protects. Here `join` has two predecessors and one of them ends in an
    // `if`, which is exactly the shape the precondition rejects.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const mid = try func.appendBlock();
    const join = try func.appendBlock();

    const a = try func.appendBlockParam(entry, i32_t);
    const b = try func.appendBlockParam(entry, i32_t);
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
    // The `then` arm goes to `join` directly, and `join` is ALSO reached from `mid`. That edge
    // is critical: `entry` has two successors and `join` has two predecessors.
    try func.appendIf(entry, c, .{ .target = join, .args = &.{a} }, .{ .target = mid, .args = &.{} });
    const d = try func.appendArithImm(mid, i32_t, .add, b, 7);
    func.setTerminator(mid, .{ .jump = .{ .target = join, .args = try func.internValues(&.{d}) } });
    const p = try func.appendBlockParam(join, i32_t);
    func.setTerminator(join, .{ .ret = ir.function.Ret.one(p) });

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);
    try testing.expect(kernel.code.len > 0);
}

test "an accumulator chain holds one register across the back edge" {
    // THE BACK-EDGE ROTATION IS GONE. A four-accumulator loop used to pay five MOVs a
    // trip rotating the carried values back into the registers the next trip's readers
    // expected, because each chain's fused op landed on whatever register the free pool
    // handed it. `wimmerCopySource` coalesces each fused op's result with the carried
    // operand that dies at it, so every chain holds ONE register for the whole kernel and
    // the back-edge move becomes a same-register no-op the edge resolver drops. ptxas's
    // loop carries no such MOVs either. This pins the shape: the FFMA reads and writes
    // the SAME register, and the kernel carries no register-to-register MOV at all.
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildHoistLoop(&func, true, &.{.{ .mul = 0.9, .add = 0.05 }});

    var kernel = try compileKernel(allocator, &func, nvidia_abi);
    defer kernel.deinit(allocator);

    // The FFMA reads and writes the SAME register: dst at bits 16..23, srcA at 24..31.
    const at = try onlyOpAt(kernel.code, FFMA_ADD_IMM);
    try testing.expectEqual(regAt(kernel.code, at, 16), regAt(kernel.code, at, 24));

    // The accumulator rotation is gone: the ONE register-to-register MOV left is the
    // COUNTER's back-edge move, whose IADD3 result nothing coalesces. The unrolled loop
    // dodges even that by ping-ponging the counter between two IADD3 results.
    try testing.expectEqual(@as(usize, 1), countOp(kernel.code, MOV_REG));
}

test "a long load batch stays covered whether it is loaded wide or byte by byte" {
    // Forty uniform loads is the shape that broke: consecutive global loads share a write
    // barrier, and before the group had a cap they all sat on one. The check is not the
    // scheduler's own bookkeeping, so a group deeper than the barrier counts shows up here.
    //
    // Both lowerings of the SAME function are checked. The bytewise one is what shipped while
    // the alignment attribute went unread, and it is the control: a hazard the wide path has
    // and the byte path does not belongs to the wide path, and one they share was always there.
    const allocator = testing.allocator;
    const Case = struct {
        fn compile(alloc: std.mem.Allocator, promise: bool) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const f32_t = try func.types.intern(.{ .float = .f32 });
            const ptr_t = try func.types.ptrGlobal();
            const b = try func.appendBlock();
            const base = try func.appendBlockParam(b, ptr_t);
            if (promise) try func.addAttr(.{ .value = base }, .{ .@"align" = 4 });
            var loaded: [40]Value = undefined;
            for (0..40) |i| {
                const slot = try func.appendArithImm(b, ptr_t, .add, base, @intCast(i * 4));
                loaded[i] = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = slot } });
            }
            // A sum of products, which is what a matrix multiply is and what contracts into
            // FFMA. A plain product chain would never exercise the contraction at all.
            var sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = loaded[0], .rhs = loaded[1] } });
            var i: usize = 2;
            while (i + 1 < 40) : (i += 2) {
                const product = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = loaded[i], .rhs = loaded[i + 1] } });
                sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = product } });
            }
            try func.appendStore(b, sum, base);
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileShader(alloc, &func, .vertex, nvidia_abi);
        }
    };

    for ([_]bool{ true, false }) |promise| {
        var kernel = try Case.compile(allocator, promise);
        defer kernel.deinit(allocator);
        // Clean against a barrier that counts every load this shader puts on one, and against
        // one that counts without bound.
        for ([_]u32{ 40, 64 }) |depth| {
            try testing.expectEqual(@as(?schedule.Hazard, null), schedule.findHazard(@ptrCast(kernel.code), depth));
        }
    }

    // The ARITHMETIC is identical between the two. Contraction runs on the IR, before any
    // lowering, and reads no attribute, so the same multiply-adds fuse either way. Only the
    // loads, the register numbers and the schedule differ, and none of those changes a float
    // value. So a difference in a rendered frame between the two paths is not the arithmetic.
    var wide_ops: std.ArrayList(u32) = .empty;
    defer wide_ops.deinit(allocator);
    var byte_ops: std.ArrayList(u32) = .empty;
    defer byte_ops.deinit(allocator);
    for ([_]bool{ true, false }) |promise| {
        var k = try Case.compile(allocator, promise);
        defer k.deinit(allocator);
        var i: usize = 0;
        while (i < k.code.len) : (i += 4) switch (k.code[i] & 0x1ff) {
            0x020, 0x021, 0x023 => try (if (promise) &wide_ops else &byte_ops).append(allocator, k.code[i] & 0x1ff),
            else => {},
        };
    }
    try testing.expectEqualSlices(u32, byte_ops.items, wide_ops.items);

    // The wide path puts every load on one barrier, so it depends on the barrier counting that
    // deep. A shallower counter does NOT cover it, which is what pins the dependency: if the
    // grouping is ever capped or the hardware is ever measured shallower, this is where it shows.
    var wide = try Case.compile(allocator, true);
    defer wide.deinit(allocator);
    try testing.expect(schedule.findHazard(@ptrCast(wide.code), 8) != null);
}

test "a fragment shader never writes onto a delivered attribute register, a vertex one does" {
    // An attribute delivery completes some unknown time after its scoreboard clears, so a
    // fragment shader never hands a delivered register out again. A four-input shader that
    // reads one input is the shape that exposes this, because only a DEAD attribute register
    // is ever free for something else to take.
    //
    // A vertex shader IS exposed, and this pins that rather than hiding it. ALD delivers its
    // inputs as asynchronously as IPA does, so the same argument applies, but closing it made
    // a prism horse scene four times worse by 16.8 sigma at an identical instruction and
    // register count. See the live-range rule in `collectKeepAlive` for why that trade goes this way.
    // If this count ever reaches zero on its own, the exposure is gone and that comment is stale.
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const b = try func.appendBlock();
        // Four declared inputs, only the first one read: the shape that met the race.
        var ins: [4]Value = undefined;
        for (0..4) |i| {
            ins[i] = try func.appendBlockParam(b, f32_t);
            try func.addAttr(.{ .value = ins[i] }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 + @as(i64, @intCast(i)) * 4 } } });
        }
        var acc = ins[0];
        for (0..8) |_| acc = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = ins[0] } });
        const out_ptr = try func.appendInst(b, i32_t, .{ .iconst = 0 });
        try func.addAttr(.{ .value = out_ptr }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "out_attr", .value = .{ .int = encode.ATTR_POSITION } } });
        try func.appendStore(b, acc, out_ptr);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

        var k = try compileShader(allocator, &func, stage, nvidia_abi);
        defer k.deinit(allocator);
        // Every register an asynchronous attribute delivery writes: ALD in vertex, IPA in fragment.
        var delivered: [256]bool = @splat(false);
        var i: usize = 0;
        while (i < k.code.len) : (i += 4) {
            const op = k.code[i] & 0xfff;
            if (op == 0x321 or op == 0x326) delivered[(k.code[i] >> 16) & 0xff] = true;
        }
        var reused: usize = 0;
        i = 0;
        while (i < k.code.len) : (i += 4) {
            const op = k.code[i] & 0xfff;
            if (op == 0x321 or op == 0x326) continue;
            const dst = (k.code[i] >> 16) & 0xff;
            if (dst < 255 and delivered[dst]) reused += 1;
        }
        var count: usize = 0;
        for (delivered) |d| count += @intFromBool(d);
        try testing.expectEqual(@as(usize, 4), count); // all four inputs really were delivered
        switch (stage) {
            .fragment => try testing.expectEqual(@as(usize, 0), reused),
            else => try testing.expect(reused > 0),
        }
    }
}

test "no emitted instruction reads a source field its opcode leaves at zero" {
    // A field an opcode does not use is left at a fixed value by its encoder. If that value is
    // zero the scheduler reads it as R0, waits on R0 scoreboard and CLEARS its tag, so whatever
    // really consumes R0 emits no wait and reads it stale. Our encoders write RZ, which every
    // caller skips, and this holds them to that. See `readsSrc`, where the same shape was fixed
    // once for IPA and again for FADD and FMUL after real ptxas was seen writing zero there.
    const allocator = testing.allocator;
    const Case = struct {
        fn build(alloc: std.mem.Allocator, stage: Stage, loads: usize) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const f32_t = try func.types.intern(.{ .float = .f32 });
            const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
            const ptr_t = try func.types.ptrGlobal();
            const b = try func.appendBlock();
            const in = try func.appendBlockParam(b, f32_t);
            try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
            const base = try func.appendBlockParam(b, ptr_t);
            try func.addAttr(.{ .value = base }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "binding", .value = .{ .int = 0 } } });
            try func.addAttr(.{ .value = base }, .{ .@"align" = 4 });
            var acc = in;
            for (0..loads) |i| {
                const v = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(b, ptr_t, .add, base, @intCast(i * 4)) } });
                const s = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = v } });
                acc = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = s, .rhs = v } });
            }
            const out = try func.appendInst(b, i32_t, .{ .iconst = 0 });
            const key = if (stage == .fragment) "color_out" else "out_attr";
            const val: i64 = if (stage == .fragment) 0 else encode.ATTR_POSITION;
            try func.addAttr(.{ .value = out }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
            try func.appendStore(b, acc, out);
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileShader(alloc, &func, stage, nvidia_abi);
        }
    };
    for ([_]Stage{ .vertex, .fragment, .compute }) |stage| {
        for ([_]usize{ 2, 8, 20 }) |loads| {
            var k = Case.build(allocator, stage, loads) catch continue;
            defer k.deinit(allocator);
            try testing.expect(k.code.len > 0);
            try testing.expectEqual(@as(usize, 0), schedule.countPhantomR0(@ptrCast(k.code)));
            // And no coupled result is left with a stall shorter than a reader needs, judged
            // against a scan that trusts no opcode table. See `findStallShortfall`.
            try testing.expectEqual(@as(?schedule.StallShortfall, null), schedule.findStallShortfall(@ptrCast(k.code)));
            // And nothing arms a barrier it waits on. See `countSelfWaits`.
            try testing.expectEqual(@as(usize, 0), schedule.countSelfWaits(@ptrCast(k.code)));
            // And no FADD carries a reuse bit, which sm_120 does not define. See `countIllegalReuse`.
            try testing.expectEqual(@as(usize, 0), schedule.countIllegalReuse(@ptrCast(k.code)));
        }
    }
}

test "a parallel copy cycle parks in the scratch its stage owns, not the ROP block" {
    // A graphics shader publishes its colours and depth out of R0..R3 and the ROP reads them at
    // EXIT, so parking a loop-carried value in R0 there replaces an architectural output. Which
    // edges even have a cycle depends entirely on the registers the allocator handed out, so a
    // copy that parks in the wrong place corrupts one allocation and not the next.
    const allocator = testing.allocator;
    for ([_]Stage{ .compute, .vertex, .fragment }) |stage| {
        var code: std.ArrayList(Inst) = .empty;
        defer code.deinit(allocator);
        var moves: std.ArrayList(EdgeMove) = .empty;
        defer moves.deinit(allocator);
        // A two-cycle: R5 and R6 swap, so no move can go first and one value must be parked.
        try moves.append(allocator, .{ .dst = 5, .src = 6 });
        try moves.append(allocator, .{ .dst = 6, .src = 5 });
        const scratch = memoryScratch(stage).byte;
        try emitParallelCopy(allocator, &code, &moves, scratch);

        // Three moves: park, then the two swaps.
        try testing.expectEqual(@as(usize, 3), code.items.len);
        try testing.expectEqual(@as(u32, scratch), (code.items[0][0] >> 16) & 0xff);
        if (stage != .compute) {
            try testing.expect(scratch == graphics_pad_reg);
            // Nothing in a graphics copy may write the ROP output block.
            for (code.items) |inst| try testing.expect((inst[0] >> 16) & 0xff >= 4);
        } else {
            try testing.expectEqual(@as(u8, r_scratch), scratch);
        }
    }
}

test "every shader ends with a trap branch and NOP padding" {
    // The instruction fetch unit reads ahead of the program counter, so the bytes after the
    // last instruction are fetched whether or not they are code. ptxas ends every shader with a
    // branch to itself and pads with NOPs to a 128-byte multiple, and this holds us to that:
    // what the fetcher reads ahead is a NOP, and a warp that runs past EXIT loops instead of
    // executing whatever memory follows the buffer.
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment, .compute }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const b = try func.appendBlock();
        const in = try func.appendBlockParam(b, f32_t);
        try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
        const two = try func.appendInst(b, f32_t, .{ .fconst = 2.0 });
        const sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = in, .rhs = two } });
        const out = try func.appendInst(b, i32_t, .{ .iconst = 0 });
        const key = if (stage == .fragment) "color_out" else "out_attr";
        const val: i64 = if (stage == .fragment) 0 else encode.ATTR_POSITION;
        try func.addAttr(.{ .value = out }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
        try func.appendStore(b, sum, out);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
        var k = compileShader(allocator, &func, stage, nvidia_abi) catch continue;
        defer k.deinit(allocator);
        const n = k.code.len / 4;
        const body = bodyLen(k.code);
        try testing.expect(body < n); // something follows EXIT
        try testing.expectEqual(@as(u32, 0x947), k.code[body * 4] & 0xfff); // the trap branch
        var j = body + 1;
        while (j < n) : (j += 1) try testing.expectEqual(@as(u32, 0x918), k.code[j * 4] & 0xfff);
        try testing.expectEqual(@as(usize, 0), n % 8); // padded to a 128-byte multiple
    }
}

/// Instructions up to and including EXIT, so a count means the shader's body and not the trap
/// branch and NOP padding that follow it. See the fetch-ahead note in `compileShaderOwned`.
fn bodyLen(code: []const u32) usize {
    var i: usize = 0;
    while (i < code.len) : (i += 4) {
        if (code[i] & 0xfff == 0x94d) return i / 4 + 1;
    }
    return code.len / 4;
}

test "a fragment colour publish keeps its latency before the exit" {
    // The ROP latches R0..R[4N-1] when the warp exits, so the MOV that publishes a colour has a
    // consumer, EXIT, that no register field names. With stalls computed rather than pinned at
    // 15, that MOV dropped to the stall floor of 1 and the ROP could latch a colour it had not
    // landed yet. A compute kernel reads nothing at its exit and must NOT pay for this.
    const allocator = testing.allocator;
    const Case = struct {
        fn build(alloc: std.mem.Allocator, stage: Stage) !Kernel {
            var func = Function.init(alloc);
            defer func.deinit();
            const f32_t = try func.types.intern(.{ .float = .f32 });
            const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
            const b = try func.appendBlock();
            const in = try func.appendBlockParam(b, f32_t);
            try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
            const two = try func.appendInst(b, f32_t, .{ .fconst = 2.0 });
            const sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = in, .rhs = two } });
            const out = try func.appendInst(b, i32_t, .{ .iconst = 0 });
            const key = if (stage == .fragment) "color_out" else "out_attr";
            const val: i64 = if (stage == .fragment) 0 else encode.ATTR_POSITION;
            try func.addAttr(.{ .value = out }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
            try func.appendStore(b, sum, out);
            func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileShader(alloc, &func, stage, nvidia_abi);
        }
    };

    var frag = try Case.build(allocator, .fragment);
    defer frag.deinit(allocator);
    // The last MOV into the colour block carries its full latency, not the floor.
    const body = bodyLen(frag.code);
    const publish = body - 2; // the MOV just before EXIT
    try testing.expectEqual(@as(u32, 0x202), frag.code[publish * 4] & 0xfff);
    try testing.expect((frag.code[publish * 4] >> 16) & 0xff < 4); // into the ROP block
    try testing.expect((frag.code[publish * 4 + 3] >> 9) & 0xf > 1);

    // A vertex shader publishes through AST, which names its source register, so the ordinary
    // scan already covers it and nothing here is paid twice.
    var vert = try Case.build(allocator, .vertex);
    defer vert.deinit(allocator);
    try testing.expectEqual(@as(?schedule.StallShortfall, null), schedule.findStallShortfall(@ptrCast(vert.code)));
    try testing.expectEqual(@as(?schedule.StallShortfall, null), schedule.findStallShortfall(@ptrCast(frag.code)));
}

test "a graphics divide reciprocates into the scratch its stage owns" {
    // A float divide has no FDIV: it reciprocates on the multifunction unit into a scratch
    // register and multiplies. That scratch was R0 for every stage, and a graphics shader
    // publishes its colours and depth out of the low registers while the SMs deliver sysvals
    // into them asynchronously. `normalize` is the common source of these divides, so a
    // lighting chain wrote R0 once per normalize.
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment, .compute }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const b = try func.appendBlock();
        const in = try func.appendBlockParam(b, f32_t);
        if (stage != .compute) try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
        const two = try func.appendInst(b, f32_t, .{ .fconst = 2.0 });
        const len = try func.appendInst(b, f32_t, .{ .unary = .{ .op = .sqrt, .value = in } });
        const q = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .div, .lhs = two, .rhs = len } });
        const out = try func.appendInst(b, i32_t, .{ .iconst = 0 });
        const key = if (stage == .fragment) "color_out" else "out_attr";
        const val: i64 = if (stage == .fragment) 0 else encode.ATTR_POSITION;
        if (stage != .compute) try func.addAttr(.{ .value = out }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
        try func.appendStore(b, q, out);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
        var k = compileShader(allocator, &func, stage, nvidia_abi) catch continue;
        defer k.deinit(allocator);

        // Every MUFU in a graphics shader stays clear of the architectural output block.
        var i: usize = 0;
        var mufus: usize = 0;
        while (i < k.code.len) : (i += 4) {
            if (k.code[i] & 0xfff != encode.MUFU_OPCODE) continue;
            mufus += 1;
            const dst: u8 = @intCast((k.code[i] >> 16) & 0xff);
            if (stage != .compute) try testing.expect(dst >= 4);
        }
        try testing.expect(mufus >= 1); // at least the reciprocal
    }
}

test "graphics: uniform loads move to their first use, so a long sum holds few registers" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const ubo = try func.appendBlockParam(b, ptr_t);

    // The front end loads every uniform float at the top, then the shader sums them. With
    // every load live to its use the sum needs a register per load.
    const count = 64;
    var loaded: [count]Value = undefined;
    for (0..count) |i| {
        const offset = try func.appendInst(b, i32_t, .{ .iconst = @intCast(i * 4) });
        const ptr = try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = ubo, .rhs = offset } });
        loaded[i] = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = ptr } });
    }
    var sum = loaded[0];
    for (loaded[1..]) |v| sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = v } });
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
    try func.appendStore(b, sum, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var kernel = try compileShader(allocator, &func, .fragment, nvidia_abi);
    defer kernel.deinit(allocator);
    // 80 without the move. 48 is the least any fragment shader declares.
    try testing.expect(kernel.reg_count <= 48);
}

test "graphics: a load whose uniform block is written keeps its place" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const ubo = try func.appendBlockParam(b, ptr_t);

    const first = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = ubo } });
    try func.appendStore(b, first, ubo);
    const second = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = ubo } });
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
    try func.appendStore(b, second, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    try sinkUniformLoads(allocator, &func, .fragment);
    const insts = func.blockInsts(b);
    try testing.expect(func.opcode(insts[0]) == .load);
    try testing.expect(func.opcode(insts[1]) == .store);
    try testing.expect(func.opcode(insts[2]) == .load);
}

/// A graphics shader that defines `count` values from one varying and then sums them in
/// reverse, so every one of them is live at the same point.
fn buildPressureShader(func: *Function, stage: Stage, count: usize) !void {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const in = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const values = try std.testing.allocator.alloc(Value, count);
    defer std.testing.allocator.free(values);
    for (values, 0..) |*v, i| {
        const k = try func.appendInst(b, f32_t, .{ .fconst = @floatFromInt(i + 1) });
        v.* = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = in, .rhs = k } });
    }
    var sum = values[count - 1];
    var i = count - 1;
    while (i > 0) {
        i -= 1;
        sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = values[i] } });
    }
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    const key = if (stage == .fragment) "color_out" else "out_attr";
    const val: i64 = if (stage == .fragment) 0 else encode.ATTR_POSITION;
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
    try func.appendStore(b, sum, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });
}

fn countOpcode(kernel: *const Kernel, opcode: u32) usize {
    var n: usize = 0;
    for (0..kernel.code.len / 4) |index| {
        if (opAt(kernel.code, index) == opcode) n += 1;
    }
    return n;
}

test "graphics: a shader with more live values than registers fails without a spill and compiles with one" {
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        try buildPressureShader(&func, stage, 300);

        try testing.expectError(error.Unsupported, compileShaderOpts(allocator, &func, stage, nvidia_abi, .{}));

        var kernel = try compileShaderOpts(allocator, &func, stage, nvidia_abi, .{ .spill_to_local = true });
        defer kernel.deinit(allocator);
        try testing.expect(kernel.reg_count <= 255);
        try testing.expect(kernel.launch.local_bytes > 0);
        try testing.expect(countOpcode(&kernel, encode.STL_OPCODE) > 0);
        try testing.expect(countOpcode(&kernel, encode.LDL_OPCODE) > 0);
        // Every reload has a store behind it, and the scheduler still sees clean code.
        try testing.expect(countOpcode(&kernel, encode.STL_OPCODE) >= countOpcode(&kernel, encode.LDL_OPCODE) / 2);
        try testing.expectEqual(@as(usize, 0), schedule.countPhantomR0(@ptrCast(kernel.code)));
        try testing.expectEqual(@as(?schedule.StallShortfall, null), schedule.findStallShortfall(@ptrCast(kernel.code)));
        try testing.expectEqual(@as(usize, 0), schedule.countSelfWaits(@ptrCast(kernel.code)));
    }
}

test "graphics: a shader that fits its registers spills nothing" {
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        try buildPressureShader(&func, stage, 60);

        var kernel = try compileShaderOpts(allocator, &func, stage, nvidia_abi, .{ .spill_to_local = true });
        defer kernel.deinit(allocator);
        try testing.expectEqual(@as(u32, 0), kernel.launch.local_bytes);
        try testing.expectEqual(@as(usize, 0), countOpcode(&kernel, encode.STL_OPCODE));
        try testing.expectEqual(@as(usize, 0), countOpcode(&kernel, encode.LDL_OPCODE));
        // 60 live values and the three reserved low registers fit well under the hardware limit.
        try testing.expect(kernel.reg_count >= 64 and kernel.reg_count <= 80);
    }
}

test "graphics: no value takes a register the prologue or the ROP owns" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    try buildPressureShader(&func, .fragment, 120);
    // A second render target and a depth output reserve R4..R7 and the depth register.
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry: Block = @fromBackingInt(@intCast(0));
    const mrt = try func.appendInst(entry, i32_t, .{ .iconst = 4 });
    try func.addAttr(.{ .value = mrt }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 4 } } });
    const zero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    try func.appendStore(entry, zero, mrt);

    var fma = FmaFold{};
    defer fma.deinit(allocator);
    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    var route = Route{};
    defer route.deinit(allocator);
    var max_reg: u8 = r_outptr + 1;
    try assignLocsWimmer(allocator, &func, .fragment, &locs, &max_reg, &fma, &route);
    try testing.expectEqual(@as(u8, 2), colorTargetCount(&func));
    var it = locs.iterator();
    while (it.next()) |e| switch (e.value_ptr.*) {
        .gpr => |r| {
            try testing.expect(r >= 8);
            try testing.expect(r != graphics_pad_reg and r != graphics_memory_scratch_reg);
            try testing.expect(r <= route.top);
        },
        .pred => {},
    };
}

test "graphics: a dead varying keeps its register to the end of the shader" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const b = try func.appendBlock();
    const dead = try func.appendBlockParam(b, f32_t);
    const live = try func.appendBlockParam(b, f32_t);
    try func.addAttr(.{ .value = dead }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    try func.addAttr(.{ .value = live }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 + 16 } } });
    var acc = live;
    var temps: [8]Value = undefined;
    for (&temps) |*t| {
        acc = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .mul, .lhs = acc, .rhs = acc } });
        t.* = acc;
    }
    const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
    try func.appendStore(b, acc, slot);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var fma = FmaFold{};
    defer fma.deinit(allocator);
    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    var route = Route{};
    defer route.deinit(allocator);
    var max_reg: u8 = r_outptr + 1;
    try assignLocsWimmer(allocator, &func, .fragment, &locs, &max_reg, &fma, &route);
    for (temps) |t| try testing.expect(gprOf(locs, t) != gprOf(locs, dead));
    try testing.expect(gprOf(locs, acc) != gprOf(locs, dead));

    // A vertex shader has no such rule, so its dead input may be overwritten.
    var vlocs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer vlocs.deinit(allocator);
    var vroute = Route{};
    defer vroute.deinit(allocator);
    var vmax: u8 = r_outptr + 1;
    try assignLocsWimmer(allocator, &func, .vertex, &vlocs, &vmax, &fma, &vroute);
    var reused = false;
    for (temps) |t| reused = reused or gprOf(vlocs, t) == gprOf(vlocs, dead);
    try testing.expect(reused);
}

test "graphics: a route replays a copy, a spill and a reload in order" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const ptr_t = try func.types.ptrGlobal();
    const b = try func.appendBlock();
    const v = try func.appendBlockParam(b, f32_t);
    const p = try func.appendBlockParam(b, ptr_t);
    func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

    var locs: std.AutoHashMapUnmanaged(Value, Loc) = .empty;
    defer locs.deinit(allocator);
    try locs.put(allocator, v, .{ .gpr = 10 });
    var route = Route{};
    defer route.deinit(allocator);
    route.actions = try allocator.dupe(wimmer.Action, &.{
        .{ .at = 3, .kind = .move, .class = gpr_class, .src = .{ .reg = 10 }, .dst = .{ .reg = 12 }, .value = v },
        .{ .at = 5, .kind = .store, .class = gpr_class, .src = .{ .reg = 12 }, .dst = .{ .slot = 1 }, .value = v },
        .{ .at = 7, .kind = .reload, .class = gpr_class, .src = .{ .slot = 1 }, .dst = .{ .reg = 14 }, .value = v },
        .{ .at = 7, .kind = .move, .class = gpr_class, .src = .{ .reg = 4 }, .dst = .{ .reg = 6 }, .value = p },
    });
    route.changes = try allocator.dupe(Route.Change, &.{
        .{ .at = 3, .value = v, .loc = .{ .gpr = 12 } },
        .{ .at = 7, .value = v, .loc = .{ .gpr = 14 } },
    });
    route.active = true;

    var code: std.ArrayList(Inst) = .empty;
    defer code.deinit(allocator);
    try replayRoute(allocator, &func, &route, &locs, &code, 2);
    try testing.expectEqual(@as(usize, 0), code.items.len);
    try testing.expectEqual(@as(u8, 10), gprOf(locs, v));

    try replayRoute(allocator, &func, &route, &locs, &code, 6);
    try testing.expectEqual(@as(usize, 2), code.items.len);
    try testing.expectEqual(@as(u32, 0x202), opAt(@ptrCast(code.items), 0)); // MOV
    try testing.expectEqual(encode.STL_OPCODE, opAt(@ptrCast(code.items), 1));
    try testing.expectEqual(@as(u8, 12), gprOf(locs, v));

    // A 64-bit address moves as a pair of copies.
    try replayRoute(allocator, &func, &route, &locs, &code, 7);
    try testing.expectEqual(@as(usize, 5), code.items.len);
    try testing.expectEqual(encode.LDL_OPCODE, opAt(@ptrCast(code.items), 2));
    try testing.expectEqual(@as(u32, 0x202), opAt(@ptrCast(code.items), 3));
    try testing.expectEqual(@as(u32, 0x202), opAt(@ptrCast(code.items), 4));
    try testing.expectEqual(@as(u8, 14), gprOf(locs, v));
    try testing.expectEqual(route.actions.len, route.action_next);
}

test "graphics: a local spill slot takes eight bytes and a 64-bit store covers a pair" {
    const allocator = testing.allocator;
    var code: std.ArrayList(Inst) = .empty;
    defer code.deinit(allocator);
    try emitLocMove(allocator, &code, .{ .reg = 8 }, .{ .slot = 3 }, true);
    try emitLocMove(allocator, &code, .{ .slot = 3 }, .{ .reg = 10 }, true);
    try emitLocMove(allocator, &code, .{ .reg = 8 }, .{ .slot = 0 }, false);
    try testing.expectEqual(@as(usize, 3), code.items.len);
    const words: []const u32 = @ptrCast(code.items);
    // The byte displacement sits in bits 40..63, the memory type in bits 73..75.
    try testing.expectEqual(@as(u32, 24), words[1] >> 8);
    try testing.expectEqual(@as(u32, 5), (words[2] >> 9) & 7); // b64
    try testing.expectEqual(@as(u32, 24), words[5] >> 8);
    try testing.expectEqual(@as(u32, 4), (words[10] >> 9) & 7); // b32
    try testing.expectEqual(@as(u32, 0), words[9] >> 8);
    try testing.expectError(error.Unsupported, emitLocMove(allocator, &code, .{ .slot = 1 }, .{ .slot = 2 }, false));
}

test "graphics: spilled values cross a branch and a merge" {
    const allocator = testing.allocator;
    var func = Function.init(allocator);
    defer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const merge = try func.appendBlock();
    const in = try func.appendBlockParam(entry, f32_t);
    try func.addAttr(.{ .value = in }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
    const a = try func.appendBlockParam(entry, i32_t);
    const b = try func.appendBlockParam(entry, i32_t);
    const count = 300;
    var values: [count]Value = undefined;
    for (&values, 0..) |*v, i| {
        const k = try func.appendInst(entry, f32_t, .{ .fconst = @floatFromInt(i + 1) });
        v.* = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = in, .rhs = k } });
    }
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = a, .rhs = b } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });
    const t = try func.appendInst(then_b, f32_t, .{ .arith = .{ .op = .add, .lhs = values[0], .rhs = values[1] } });
    func.setTerminator(then_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{t}) } });
    const e = try func.appendInst(else_b, f32_t, .{ .arith = .{ .op = .add, .lhs = values[2], .rhs = values[3] } });
    func.setTerminator(else_b, .{ .jump = .{ .target = merge, .args = try func.internValues(&.{e}) } });
    var sum = try func.appendBlockParam(merge, f32_t);
    for (values) |v| sum = try func.appendInst(merge, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = v } });
    const slot = try func.appendInst(merge, i32_t, .{ .iconst = 0 });
    try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "color_out", .value = .{ .int = 0 } } });
    try func.appendStore(merge, sum, slot);
    func.setTerminator(merge, .{ .ret = ir.function.Ret.none() });

    try testing.expectError(error.Unsupported, compileShaderOpts(allocator, &func, .fragment, nvidia_abi, .{}));

    var kernel = try compileShaderOpts(allocator, &func, .fragment, nvidia_abi, .{ .spill_to_local = true });
    defer kernel.deinit(allocator);
    try testing.expect(kernel.reg_count <= 255);
    try testing.expect(kernel.launch.local_bytes > 0);
    try testing.expect(countOpcode(&kernel, encode.STL_OPCODE) > 0);
    try testing.expect(countOpcode(&kernel, encode.LDL_OPCODE) > 0);
    try testing.expectEqual(@as(usize, 0), schedule.countSelfWaits(@ptrCast(kernel.code)));
    try testing.expectEqual(@as(?schedule.StallShortfall, null), schedule.findStallShortfall(@ptrCast(kernel.code)));
}

test "graphics: loads through a computed pointer reuse registers instead of walking up the file" {
    // A vertex shader that pulls vec4s from a uniform block holds each loaded value for one store.
    // A pipeline that gets raw SASS declares a default register count, and a shader that uses
    // registers above it reads zero as a pointer and faults.
    const allocator = testing.allocator;
    for ([_]Stage{ .vertex, .fragment }) |stage| {
        var func = Function.init(allocator);
        defer func.deinit();
        const f32_t = try func.types.intern(.{ .float = .f32 });
        const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const ptr_t = try func.types.ptrGlobal();
        const b = try func.appendBlock();
        const ubo = try func.appendBlockParam(b, ptr_t);
        const index = try func.appendBlockParam(b, i32_t);
        try func.addAttr(.{ .value = index }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "attr", .value = .{ .int = encode.ATTR_GENERIC0 } } });
        const row = try func.appendArithImm(b, i32_t, .mul, index, 16);
        var loaded: [20]Value = undefined;
        for (&loaded, 0..) |*v, i| {
            const off = try func.appendArithImm(b, i32_t, .add, row, @intCast(i * 4));
            const addr = try func.appendInst(b, ptr_t, .{ .arith = .{ .op = .add, .lhs = ubo, .rhs = off } });
            v.* = try func.appendInst(b, f32_t, .{ .load = .{ .ptr = addr } });
        }
        var sum = loaded[0];
        for (loaded[1..]) |v| sum = try func.appendInst(b, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = v } });
        const slot = try func.appendInst(b, i32_t, .{ .iconst = 0 });
        const key = if (stage == .fragment) "color_out" else "out_attr";
        const val: i64 = if (stage == .fragment) 0 else encode.ATTR_GENERIC0;
        try func.addAttr(.{ .value = slot }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = val } } });
        try func.appendStore(b, sum, slot);
        func.setTerminator(b, .{ .ret = ir.function.Ret.none() });

        var kernel = try compileShader(allocator, &func, stage, nvidia_abi);
        defer kernel.deinit(allocator);
        try testing.expect(kernel.reg_count <= 64);
    }
}

/// Pipeline four fragments ahead of the current OMMA. The B fragment
/// repeats across all eight columns, so each quad needs only its first
/// lane's two outputs. The accumulator stays live for the whole row.
fn emitNvFp4Gemv(allocator: std.mem.Allocator, code: *std.ArrayList(Inst), r: u8, ptrs: [5]u8, tiles: usize, paired: bool) Error!void {
    const dst, const a, const b, const sa, const sb = ptrs;
    for (0..4) |j| try code.append(allocator, encode.movImm(r + @as(u8, @intCast(j)), 0, .{}));
    for (0..tiles + 4) |i| {
        const base = r + 4 + @as(u8, @intCast(i % 4 * 8));
        if (i >= 4) {
            try code.append(allocator, encode.ommaNvFp4(r, base, base + 4, r, base + 6, base + 7, .{}));
            try code.append(allocator, encode.nop(.{ .stall = 13 }));
        }
        if (i < tiles) {
            try code.append(allocator, encode.ldgAt(base, a, @intCast(i * 576), .b128, .{}));
            try code.append(allocator, encode.ldgAt(base + 4, b, @intCast(i * 40), .b64, .{}));
            try code.append(allocator, encode.ldgAt(base + 6, sa, @intCast(i * 576), .b32, .{}));
            try code.append(allocator, encode.ldgAt(base + 7, sb, @intCast(i * 40), .b32, .{}));
        }
    }
    try code.append(allocator, encode.s2r(r + 4, encode.SR_LANEID, .{}));
    try code.append(allocator, encode.lop3Imm(r + 4, r + 4, 3, encode.LUT_AND, .{}));
    try code.append(allocator, encode.isetp(carry_pred, r + 4, encode.RZ, .ne, false, .{}));
    // Skip both 16-byte STG instructions (eight instruction words) for nonleaders.
    // A guarded STG alone did not suppress these writes on SM120.
    try code.append(allocator, encode.bra(8, .{ .pred = carry_pred, .stall = 6 }));
    try code.append(allocator, encode.stgAt(dst, r, 0, if (paired) .b64 else .b32, .{}));
    try code.append(allocator, encode.stgAt(dst, r + 2, if (paired) 64 else 32, if (paired) .b64 else .b32, .{}));
}

test "warp products lower to one aligned instruction with tied accumulators" {
    inline for (std.enums.values(gpu.warp.Kind)) |kind| {
        var f = Function.init(testing.allocator);
        defer f.deinit();
        const b = try f.appendBlock();
        try gpu.attrs.setLocalSize(&f, .{ 32, 1, 1 });
        const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const t = if (gpu.warp.depth(kind) == 32) try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }) else try f.types.intern(.{ .float = .f32 });
        const x = try f.appendBlockParam(b, u);
        const y = try f.appendBlockParam(b, t);
        const dst = try f.appendBlockParam(b, try f.types.ptrGlobal());
        const frag = gpu.warp.Fragment{ .a = @splat(x), .b = @splat(x), .c = @splat(y), .scales = if (gpu.warp.depth(kind) == 64) .{ x, x } else null };
        const res = try gpu.warp.mma(&f, b, kind, frag);
        for (res) |v| try f.appendStore(b, v, dst);
        f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
        var kernel = try compileKernel(testing.allocator, &f, nvidia_abi);
        defer kernel.deinit(testing.allocator);
        const op = switch (kind) {
            .s8, .u8 => encode.IMMA_OPCODE,
            .half, .bf16 => encode.HMMA_OPCODE,
            .nvfp4, .mxfp4 => encode.OMMA_OPCODE,
        };
        const i = findOp(kernel.code, op) orelse return error.MissingMma;
        try testing.expectEqual(regAt(kernel.code, i, 16), regAt(kernel.code, i, 64));
        try testing.expectEqual(0, regAt(kernel.code, i, 16) % 4);
        try testing.expectEqual(0, regAt(kernel.code, i, 24) % 4);
        try testing.expectEqual(0, regAt(kernel.code, i, 32) % 2);
        try testing.expectEqual(15, controlAt(kernel.code, i, 105, 4));
        try testing.expectEqual(13, controlAt(kernel.code, i + 1, 105, 4));
        try testing.expect(findOp(kernel.code[(i + 1) * 4 ..], op) == null);
    }
}
test "shared tile loads bracket the grouped read with workgroup barriers" {
    inline for (.{ 1, 2, 4 }) |n| inline for (.{ false, true }) |transpose| {
        var f = Function.init(testing.allocator);
        defer f.deinit();
        const b = try f.appendBlock();
        try gpu.attrs.setLocalSize(&f, .{ 32, 1, 1 });
        const shared = try f.appendBlockParam(b, try f.types.intern(.{ .ptr = .shared }));
        const values = try gpu.warp.loadTile(&f, b, shared, n, transpose);
        for (values) |v| try f.appendStore(b, v, shared);
        f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
        var kernel = try compileKernel(testing.allocator, &f, nvidia_abi);
        defer kernel.deinit(testing.allocator);
        const i = findOp(kernel.code, encode.LDSM_OPCODE) orelse return error.MissingLdsm;
        try testing.expectEqual(0, regAt(kernel.code, i, 16) % n);
        try testing.expectEqual(@intFromBool(transpose), (kernel.code[i * 4 + 2] >> 14) & 1);
        try testing.expectEqual(@ctz(@as(u8, n)), (kernel.code[i * 4 + 2] >> 8) & 3);
        try testing.expectEqual(1, kernel.launch.barrier_count);
    };
}

// Scaled int8 matrix product. Four independent K blocks, each scaled separately.
fn emitScaledImma4(alloc: std.mem.Allocator, code: *std.ArrayList(Inst), r: u8, p: [8]u8, sm: bool) Error!void {
    const op = encode.ImmaOperand{ .signed = true };
    for (0..4) |b| {
        const j: u8 = @intCast(b);
        try code.append(alloc, encode.ldgAt(r + j * 4, p[0], @intCast(b * 512), .b128, .{}));
        try code.append(alloc, if (sm) encode.ldsAt(r + 16 + j * 2, p[1], @intCast(b * 256), .b64, .{}) else encode.ldgAt(r + 16 + j * 2, p[1], @intCast(b * 256), .b64, .{}));
    }
    for (0..4) |b| {
        const j: u8 = @intCast(b);
        try code.append(alloc, encode.imma(r + 24 + 4 * j, r + 4 * j, r + 16 + 2 * j, encode.RZ, .m16n8k32, op, op, false, .{ .stall = if (j < 3) 4 else 15 }));
    }
    try code.append(alloc, encode.nop(.{ .stall = 13 }));
    for (0..4) |b| {
        const j: u8 = @intCast(b);
        try code.append(alloc, encode.ldgAt(r + 40 + 2 * j, p[2], @intCast(b * 64), .b64, .{}));
        try code.append(alloc, encode.ldgAt(r + 48 + 2 * j, p[3], @intCast(b * 32), .b64, .{}));
    }
    for (0..4) |b| {
        const j: u8 = @intCast(b);
        for (0..4) |i| {
            const k: u8 = @intCast(i);
            try code.append(alloc, encode.i2f(r + 24 + 4 * j + k, r + 24 + 4 * j + k, true, .{}));
        }
        for (0..4) |i| {
            const k: u8 = @intCast(i);
            try code.append(alloc, encode.fmul(r + 56 + k, r + 40 + 2 * j + k / 2, r + 48 + 2 * j + k % 2, .{}));
        }
        for (0..4) |i| {
            const k: u8 = @intCast(i);
            try code.append(alloc, encode.fmul(r + 24 + 4 * j + k, r + 24 + 4 * j + k, r + 56 + k, .{}));
        }
        for (0..4) |i| {
            const k: u8 = @intCast(i);
            try code.append(alloc, encode.fadd(r + 60 + k, if (j == 0) p[4 + i] else r + 60 + k, r + 24 + 4 * j + k, .{}));
        }
    }
}

test "scaled int8 product requires a full warp and four ordered results" {
    const Case = struct {
        fn compile(comptime width: u32, comptime parts: usize) !Kernel {
            var f = Function.init(testing.allocator);
            defer f.deinit();
            const b = try f.appendBlock();
            try gpu.attrs.setLocalSize(&f, .{ width, 1, 1 });
            const fp = try f.types.intern(.{ .float = .f32 });
            const ptr = try f.types.ptrGlobal();
            const input = try f.appendBlockParam(b, ptr);
            const output = try f.appendBlockParam(b, ptr);
            const seed = try f.appendBlockParam(b, fp);
            const args = [_]Value{ input, input, input, input, seed, seed, seed, seed };
            var results: [parts]Value = undefined;
            inline for (&results, 0..) |*v, i| v.* = try f.appendCall(b, fp, std.fmt.comptimePrint("vulcan.nvidia.scaled_imma4.{}", .{i}), &args);
            for (results) |v| try f.appendStore(b, v, output);
            f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
            return compileKernel(testing.allocator, &f, nvidia_abi);
        }
    };
    try testing.expectError(error.Unsupported, Case.compile(16, 4));
    try testing.expectError(error.Unsupported, Case.compile(32, 3));
    var k = try Case.compile(32, 4);
    defer k.deinit(testing.allocator);
    const first = findOp(k.code, encode.IMMA_OPCODE) orelse return error.MissingMma;
    for (0..4) |i| {
        try testing.expectEqual(encode.IMMA_OPCODE, k.code[(first + i) * 4] & 0xfff);
        try testing.expectEqual(if (i == 3) @as(u32, 15) else 4, controlAt(k.code, first + i, 105, 4));
    }
}
