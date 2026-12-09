//! The shared Wimmer-Franz allocator produces executable x86-64 code. Each test builds two identical
//! functions. The test compiles one function with the backend's own `selectFunction` (the reference
//! path). The test compiles the other function with `isel.compileFunctionWimmerX86` (the shared
//! allocator and the same emission code). The test runs both functions under qemu-x86_64 (`-cpu max`)
//! and checks the results are bit-identical across many inputs.
//!
//! The scope covers the gpr and xmm register classes (scalar float values and 128-bit or 256-bit SIMD
//! vectors). It also covers this rule: a value that stays live across a call occupies a callee-saved
//! GPR (rbx or r12 to r15) through a push/pop prologue, instead of a spill. qemu is the execution
//! oracle. A mismatch means the shared allocator translated or emitted the code wrong. The 256-bit
//! (AVX) cases need `-cpu max`, which the harness always passes.

const std = @import("std");
const ir = @import("vulcan-ir");
const isel = @import("../isel.zig");
const encode = @import("../encode.zig");
const disasm = @import("../disasm.zig");
const harness = @import("harness.zig");

const Function = ir.function.Function;
const Value = ir.function.Value;

/// Compiles `func` through the shared Wimmer allocator. This mutates `func`, because the allocator
/// splits critical edges. Runs the function under qemu with integer args. Returns the low byte of rax.
fn runWimmer(io: std.Io, allocator: std.mem.Allocator, func: *Function, args: []const i64) !u8 {
    var compiled = try isel.compileFunctionWimmerX86(allocator, func);
    defer compiled.deinit(allocator);
    return harness.runCodeInt(io, allocator, compiled.code, args, harness.qemu);
}

/// Runs the reference path (`selectFunction`) and the Wimmer differential path on two freshly built
/// copies of the same function, for every input. Checks that both results match the hand-computed
/// ground truth `expected` (checked mod 256, the process exit code). `build` takes only the allocator,
/// so each side gets its own untouched function. The Wimmer path mutates the IR in place.
///
/// `selectFunction` now uses the shared Wimmer allocator itself, with fold on. A bare `ref == got`
/// check would compare Wimmer-fold against Wimmer-nofold, so a bug shared by both paths would pass
/// unnoticed. Checking each side against an independent, Zig-computed ground truth keeps the test
/// honest: a miscompile in the shared allocator now diverges from `expected` and fails the test.
/// `expected` is parallel to `inputs`, one i64 value per input tuple.
fn expectIntMatch(io: std.Io, comptime build: fn (std.mem.Allocator) anyerror!Function, inputs: []const []const i64, expected: []const i64) !void {
    const allocator = std.testing.allocator;
    std.debug.assert(inputs.len == expected.len);
    for (inputs, expected) |args, exp| {
        var ref_func = try build(allocator);
        defer ref_func.deinit();
        var wim_func = try build(allocator);
        defer wim_func.deinit();

        const want: u8 = @truncate(@as(u64, @bitCast(exp)));
        const ref = harness.runFunc(io, allocator, &ref_func, args, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const got = runWimmer(io, allocator, &wim_func, args) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}

// ---------------------------------------------------------------------------
// 1. Straight-line integer arithmetic.
// ---------------------------------------------------------------------------

/// f(a, b, c) = (a + b) * (b + c) - (a * c). A few temporary values stay live at once, and none spill.
/// This is the baseline case: it checks the prologue, the ABI register param moves, and the integer
/// arithmetic all translate correctly.
fn buildStraightLine(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i64_t);
    const b = try func.appendBlockParam(entry, i64_t);
    const c = try func.appendBlockParam(entry, i64_t);
    const ab = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = b } });
    const bc = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = b, .rhs = c } });
    const ac = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = c } });
    const prod = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .mul, .lhs = ab, .rhs = bc } });
    const res = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .sub, .lhs = prod, .rhs = ac } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(res) });
    return func;
}

test "wimmer-x86: straight-line int arithmetic matches" {
    const inputs = [_][]const i64{ &.{ 1, 2, 3 }, &.{ 0, 0, 0 }, &.{ -5, 7, -9 }, &.{ 100, -20, 30 }, &.{ 123456, -1, 2 } };
    // Ground truth: (a + b) * (b + c) - (a * c), with i64 wrapping. This mirrors the IR exactly.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, i| {
        const a = in[0];
        const b = in[1];
        const c = in[2];
        expected[i] = (a +% b) *% (b +% c) -% (a *% c);
    }
    try expectIntMatch(std.testing.io, buildStraightLine, &inputs, &expected);
}

// ---------------------------------------------------------------------------
// 2. Integer register-pressure kernel (forces spilling / live-range splitting).
// ---------------------------------------------------------------------------

const n_fan = 30;

/// f(n) = sum_k (n*(k+1) + k) for k in 0..30. The code creates all 30 terms before it consumes any of
/// them. This makes far more integer values live at once than the 12 allocatable gpr registers, so the
/// shared allocator must spill values and split live ranges. The reduction reloads every operand, so a
/// wrong split or spill causes a mismatch.
fn buildIntPressure(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const n = try func.appendBlockParam(entry, i64_t);
    var a: [n_fan]Value = undefined;
    for (0..n_fan) |k| {
        const coeff = try func.appendInst(entry, i64_t, .{ .iconst = @intCast(k + 1) });
        const prod = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .mul, .lhs = n, .rhs = coeff } });
        a[k] = try func.appendArithImm(entry, i64_t, .add, prod, @intCast(k));
    }
    var sum = a[n_fan - 1];
    var k: usize = n_fan - 1;
    while (k > 0) {
        k -= 1;
        sum = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = a[k] } });
    }
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(sum) });
    return func;
}

test "wimmer-x86: int register pressure spills/splits and matches" {
    const inputs = [_][]const i64{ &.{0}, &.{1}, &.{7}, &.{-3}, &.{100}, &.{-1000}, &.{123456} };
    // Ground truth: sum_{k=0..29} (n*(k+1) + k), with i64 wrapping. Integer add is associative, so the
    // reverse reduction order in the IR gives the same value.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, i| {
        const n = in[0];
        var s: i64 = 0;
        for (0..n_fan) |k| s +%= n *% @as(i64, @intCast(k + 1)) +% @as(i64, @intCast(k));
        expected[i] = s;
    }
    try expectIntMatch(std.testing.io, buildIntPressure, &inputs, &expected);
}

// ---------------------------------------------------------------------------
// 3. A value live across a call survives in a callee-saved register (the push/pop prologue).
// ---------------------------------------------------------------------------

/// The leaf callee `g(x) = x + 2`. This is built as its own function, so the caller's `call`
/// instruction is a real inter-function call that clobbers every caller-saved register.
fn buildAddTwoCallee(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const blk = try func.appendBlock();
    const x = try func.appendBlockParam(blk, i64_t);
    const r = try func.appendArithImm(blk, i64_t, .add, x, 2);
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(r) });
    return func;
}

/// The caller `f(a)`: t = a + 1 (defined before the call), cr = g(10), return t + cr = a + 13. `t`
/// stays live across the call. The call clobbers every caller-saved register, so the shared allocator
/// keeps `t` in a callee-saved register (rbx or r12 to r15) instead of spilling it. This triggers the
/// push/pop prologue. The reference native path spills `t` across the call instead. Both paths compute
/// a + 13.
fn buildAcrossCall(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i64_t);
    const t = try func.appendArithImm(entry, i64_t, .add, a, 1);
    const ten = try func.appendInst(entry, i64_t, .{ .iconst = 10 });
    const cr = try func.appendCall(entry, i64_t, "callee", &.{ten});
    const r = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = t, .rhs = cr } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(r) });
    return func;
}

/// Concatenates `caller_c` (the entry, at offset 0) with `callee_c`. Patches every call relocation in
/// the caller (all target "callee") into an intra-image rel32. Runs the combined code under qemu with
/// integer args. The caller may come from either compile pipeline the test chose, Wimmer or reference.
fn linkRunInt(io: std.Io, allocator: std.mem.Allocator, caller_c: *const isel.Compiled, callee_c: *const isel.Compiled, args: []const i64) !u8 {
    const code = try allocator.alloc(u8, caller_c.code.len + callee_c.code.len);
    defer allocator.free(code);
    @memcpy(code[0..caller_c.code.len], caller_c.code);
    @memcpy(code[caller_c.code.len..], callee_c.code);
    const callee_start = caller_c.code.len;
    for (caller_c.relocs) |reloc| {
        std.debug.assert(std.mem.eql(u8, reloc.symbol, "callee"));
        // rel32 for `call` (E8 disp): target minus (site + 4). Both addresses sit inside the same code.
        const rel: i32 = @intCast(@as(i64, @intCast(callee_start)) - @as(i64, @intCast(reloc.offset + 4)));
        std.mem.writeInt(u32, code[reloc.offset..][0..4], @bitCast(rel), .little);
    }
    return harness.runCodeInt(io, allocator, code, args, harness.qemu);
}

/// Returns true only if `code` begins with a `push r64` of a callee-saved GPR (rbx = 0x53, r12 to r15
/// = 0x41 0x54 to 0x57). The Wimmer prologue pushes the used callee-saved registers first, before
/// `sub rsp`. So a push at code[0] proves the allocator placed a value in a callee-saved register, and
/// used the push/pop prologue instead of a spill.
fn startsWithCalleeSavedPush(code: []const u8) bool {
    if (code.len >= 1 and code[0] == 0x53) return true; // push rbx
    if (code.len >= 2 and code[0] == 0x41 and code[1] >= 0x54 and code[1] <= 0x57) return true; // push r12..r15
    return false;
}

test "wimmer-x86: a value live across a call survives in a callee-saved register (new push/pop prologue)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const inputs = [_]i64{ 0, 1, 7, -3, 100, -1000, 123456 };

    // Compile the callee once (leaf, no calls). Both the reference and the Wimmer caller share it.
    var callee = try buildAddTwoCallee(allocator);
    defer callee.deinit();
    var callee_c = isel.compile(allocator, &callee) catch |e| switch (e) {
        error.Unsupported => return error.SkipZigTest,
        else => return e,
    };
    defer callee_c.deinit(allocator);

    // The Wimmer caller must place `t` in a callee-saved register and emit the push/pop prologue.
    var probe = try buildAcrossCall(allocator);
    defer probe.deinit();
    var probe_c = try isel.compileFunctionWimmerX86(allocator, &probe);
    defer probe_c.deinit(allocator);
    try std.testing.expect(startsWithCalleeSavedPush(probe_c.code));

    for (inputs) |a| {
        var ref_caller = try buildAcrossCall(allocator);
        defer ref_caller.deinit();
        var wim_caller = try buildAcrossCall(allocator);
        defer wim_caller.deinit();

        var ref_caller_c = try isel.compile(allocator, &ref_caller);
        defer ref_caller_c.deinit(allocator);
        var wim_caller_c = try isel.compileFunctionWimmerX86(allocator, &wim_caller);
        defer wim_caller_c.deinit(allocator);

        const ref = linkRunInt(io, allocator, &ref_caller_c, &callee_c, &.{a}) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const got = linkRunInt(io, allocator, &wim_caller_c, &callee_c, &.{a}) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(ref, got);
        try std.testing.expectEqual(@as(u8, @truncate(@as(u64, @bitCast(a + 13)))), got);
    }
}

// ---------------------------------------------------------------------------
// 4. A div and a shift function (fixed-register clobbers rax/rdx/rcx per position).
// ---------------------------------------------------------------------------

/// f(a, b, c) = (a / b) + (a % b) + (c << 3) + (a >> 1). This checks the div/rem instructions (which
/// clobber rax and rdx) and the shl/shr instructions (which clobber rcx). These fixed intervals mean
/// the shared allocator may place operands in the clobbered registers, unlike the native pool
/// exclusion. The div/shift lowering code stages operands out of those registers defensively. `b` is
/// nonzero in every input, so the divide is always defined.
fn buildDivShift(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, i64_t);
    const b = try func.appendBlockParam(entry, i64_t);
    const c = try func.appendBlockParam(entry, i64_t);
    const q = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .div, .lhs = a, .rhs = b } });
    const rem = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .rem, .lhs = a, .rhs = b } });
    const three = try func.appendInst(entry, i64_t, .{ .iconst = 3 });
    const shl = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .shl, .lhs = c, .rhs = three } });
    const one = try func.appendInst(entry, i64_t, .{ .iconst = 1 });
    const shr = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .shr, .lhs = a, .rhs = one } });
    const s1 = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = q, .rhs = rem } });
    const s2 = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = s1, .rhs = shl } });
    const s3 = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .add, .lhs = s2, .rhs = shr } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s3) });
    return func;
}

test "wimmer-x86: a div and a shift function matches (fixed-reg clobbers)" {
    const inputs = [_][]const i64{ &.{ 100, 7, 3 }, &.{ 40, 6, 1 }, &.{ -50, 8, 2 }, &.{ 12345, 11, -4 }, &.{ 7, 2, 5 } };
    // Ground truth: (a / b) + (a % b) + (c << 3) + (a >> 1). Signed div and rem truncate toward zero
    // (idiv). The left shift is `c * 8` with wrapping. The right shift is arithmetic (sar on a signed
    // value). The adds use i64 wrapping.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, i| {
        const a = in[0];
        const b = in[1];
        const c = in[2];
        expected[i] = @divTrunc(a, b) +% @rem(a, b) +% (c *% 8) +% (a >> 1);
    }
    try expectIntMatch(std.testing.io, buildDivShift, &inputs, &expected);
}

// ---------------------------------------------------------------------------
// 5. A loop-carried int sum across a pressured body, and a diamond (cross-block edge moves).
// ---------------------------------------------------------------------------

const n_body = 20;

/// f(n): acc = 0; for i in 0..n: { t[k] = (i+1)*(k+1) for k in 0..20, all live at once; acc += sum(t) };
/// return acc. Three integers cross the loop as block params (i, n, acc), so the back-edge jump needs a
/// reg-to-reg parallel move, the cross-block Wimmer edge-move path. The body creates 20 temporaries
/// that are all live at once, past the 12 allocatable gpr registers, so the shared allocator spills and
/// splits live ranges inside the body. A wrong intra-block split or a wrong back-edge move causes a
/// mismatch.
fn buildLoopSum(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const n = try func.appendBlockParam(entry, i64_t);
    const iv0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const acc0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    try func.setJump(entry, header, &.{ iv0, n, acc0 });

    const h_i = try func.appendBlockParam(header, i64_t);
    const h_n = try func.appendBlockParam(header, i64_t);
    const h_acc = try func.appendBlockParam(header, i64_t);
    const cond = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_i, .rhs = h_n } });
    try func.appendIf(header, cond, .{ .target = body, .args = &.{ h_i, h_n, h_acc } }, .{ .target = exit, .args = &.{h_acc} });

    const b_i = try func.appendBlockParam(body, i64_t);
    const b_n = try func.appendBlockParam(body, i64_t);
    const b_acc = try func.appendBlockParam(body, i64_t);
    const ip1 = try func.appendArithImm(body, i64_t, .add, b_i, 1);
    var t: [n_body]Value = undefined;
    for (0..n_body) |k| {
        const coeff = try func.appendInst(body, i64_t, .{ .iconst = @intCast(k + 1) });
        t[k] = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .mul, .lhs = ip1, .rhs = coeff } });
    }
    var s = t[n_body - 1];
    var k: usize = n_body - 1;
    while (k > 0) {
        k -= 1;
        s = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = t[k] } });
    }
    const next_acc = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = b_acc, .rhs = s } });
    const next_i = try func.appendArithImm(body, i64_t, .add, b_i, 1);
    try func.setJump(body, header, &.{ next_i, b_n, next_acc });

    const e_acc = try func.appendBlockParam(exit, i64_t);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.one(e_acc) });
    return func;
}

test "wimmer-x86: a loop-carried sum + a diamond match (cross-block edge moves)" {
    const inputs = [_][]const i64{ &.{0}, &.{1}, &.{3}, &.{7}, &.{12} };
    // Ground truth: acc = 0; for i in 0..n: acc += sum_{k=0..19} ((i+1)*(k+1)); return acc. A
    // non-positive n never enters the loop, so acc stays 0. Uses i64 wrapping.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, idx| {
        const n = in[0];
        var acc: i64 = 0;
        var i: i64 = 0;
        while (i < n) : (i += 1) {
            var s: i64 = 0;
            for (0..n_body) |k| s +%= (i +% 1) *% @as(i64, @intCast(k + 1));
            acc +%= s;
        }
        expected[idx] = acc;
    }
    try expectIntMatch(std.testing.io, buildLoopSum, &inputs, &expected);
}

/// f(n): c = n*3, live on both arms and at the join; if n > 0 then a else b; a: va = c + 10; b: vb =
/// c + 20; m(p): return p + c. The join block `m` takes a phi `p` (va from a, vb from b), resolved by
/// moves on the jump edges a to m and b to m. `c` is defined in the entry block and stays live across
/// both arms into `m`.
fn buildDiamond(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);

    const entry = try func.appendBlock();
    const a_blk = try func.appendBlock();
    const b_blk = try func.appendBlock();
    const m_blk = try func.appendBlock();

    const n = try func.appendBlockParam(entry, i64_t);
    const three = try func.appendInst(entry, i64_t, .{ .iconst = 3 });
    const c = try func.appendInst(entry, i64_t, .{ .arith = .{ .op = .mul, .lhs = n, .rhs = three } });
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const cond = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = n, .rhs = zero } });
    try func.appendIf(entry, cond, .{ .target = a_blk }, .{ .target = b_blk });

    const va = try func.appendArithImm(a_blk, i64_t, .add, c, 10);
    try func.setJump(a_blk, m_blk, &.{va});

    const vb = try func.appendArithImm(b_blk, i64_t, .add, c, 20);
    try func.setJump(b_blk, m_blk, &.{vb});

    const p = try func.appendBlockParam(m_blk, i64_t);
    const r = try func.appendInst(m_blk, i64_t, .{ .arith = .{ .op = .add, .lhs = p, .rhs = c } });
    func.setTerminator(m_blk, .{ .ret = ir.function.Ret.one(r) });
    return func;
}

test "wimmer-x86: a diamond with an int value live on both paths matches" {
    const inputs = [_][]const i64{ &.{0}, &.{1}, &.{-1}, &.{5}, &.{-9}, &.{40} };
    // Ground truth: c = n*3; p = (n > 0) ? c + 10 : c + 20; return p + c. Uses i64 wrapping.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, i| {
        const n = in[0];
        const c = n *% 3;
        const p = if (n > 0) c +% 10 else c +% 20;
        expected[i] = p +% c;
    }
    try expectIntMatch(std.testing.io, buildDiamond, &inputs, &expected);
}

// ---------------------------------------------------------------------------
// 6. An xmm scalar-float pressure kernel (xmm split: intra-block store/reload of a scalar float).
// ---------------------------------------------------------------------------

const n_flive = 20;

/// f(a) = sum_i (a + i) for i in 0..20, in f32. All 20 sums are live at once, more than the 13
/// allocatable xmm registers, so the shared allocator spills and splits scalar floats. This uses the
/// class-1 store and reload actions through movups. Every intermediate value is an exact small integer
/// in f32, so the reduction order does not affect the result, and it must match the reference
/// bit-for-bit.
fn buildFloatPressure(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const entry = try func.appendBlock();
    const a = try func.appendBlockParam(entry, f32_t);
    var vals: [n_flive]Value = undefined;
    for (0..n_flive) |i| {
        const ci = try func.appendInst(entry, i32_t, .{ .iconst = @intCast(i) });
        const cf = try func.appendInst(entry, f32_t, .{ .convert = .{ .value = ci } });
        vals[i] = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = a, .rhs = cf } });
    }
    var acc = vals[0];
    for (vals[1..]) |v| acc = try func.appendInst(entry, f32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = v } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(acc) });
    return func;
}

test "wimmer-x86: an xmm float pressure kernel matches" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const a_vals = [_]f32{ 0.0, 1.0, 100.0, -7.0, 1234.0 };
    for (a_vals) |a_val| {
        var ref_func = try buildFloatPressure(allocator);
        defer ref_func.deinit();
        var wim_func = try buildFloatPressure(allocator);
        defer wim_func.deinit();

        // Ground truth: vals[i] = a + f32(i); acc = vals[0]; acc += vals[1..] in order. Every term is
        // an exact small integer in f32 (i < 20, |a| <= 1234), so the sum is exact.
        var acc: f32 = a_val + 0.0;
        for (1..n_flive) |i| acc = acc + (a_val + @as(f32, @floatFromInt(i)));
        const want: u8 = @truncate(@as(u32, @bitCast(acc)));

        const ref = harness.runFloatFunc(io, allocator, &ref_func, &.{a_val}, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        var wim_c = try isel.compileFunctionWimmerX86(allocator, &wim_func);
        defer wim_c.deinit(allocator);
        const got = harness.runCodeFloat(io, allocator, wim_c.code, &.{a_val}, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}

// ---------------------------------------------------------------------------
// 7. SIMD vectors (128-bit xmm and 256-bit ymm) through the shared allocator.
// ---------------------------------------------------------------------------

/// Runs the reference path (`selectFunction`) and the Wimmer differential path on two fresh copies of
/// the same function, for every f32 input tuple. Checks that both results match the hand-computed
/// ground truth `expected` (the low byte of the result's bits, the process exit code). `build` takes
/// only the allocator, so each side gets its own untouched function. The Wimmer path mutates the IR in
/// place. Skips the test, rather than failing it, when qemu is unavailable.
///
/// The ground truth is computed in Zig `f32`, in the exact lane and reduction order the IR specifies.
/// addps and mulss round to nearest-even, like Zig's `+` and `*`. An f32 `fconst` emits
/// `@as(f32, @floatCast(val))` bits, so a Zig `@floatCast` of the same constant is bit-identical.
/// `selectFunction` now uses Wimmer itself, so this independent oracle, not a bare `ref == got` check,
/// is what catches a shared-allocator miscompile. `expected` is parallel to `inputs`.
fn expectFloatMatch(io: std.Io, comptime build: fn (std.mem.Allocator) anyerror!Function, inputs: []const []const f32, expected: []const f32) !void {
    const allocator = std.testing.allocator;
    std.debug.assert(inputs.len == expected.len);
    for (inputs, expected) |args, exp| {
        var ref_func = try build(allocator);
        defer ref_func.deinit();
        var wim_func = try build(allocator);
        defer wim_func.deinit();

        const want: u8 = @truncate(@as(u32, @bitCast(exp)));
        const ref = harness.runFloatFunc(io, allocator, &ref_func, args, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        var wim_c = try isel.compileFunctionWimmerX86(allocator, &wim_func);
        defer wim_c.deinit(allocator);
        const got = harness.runCodeFloat(io, allocator, wim_c.code, args, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}

/// f(a0..3, b0..3): va = <a>, vb = <b>, vc = va + vb, vd = vc * va (a 128-bit addps then a 128-bit
/// mulps), then extract the four lanes and reduce to a scalar. Eight f32 params fit in xmm0 to xmm7,
/// so the function needs no stack args. This checks 128-bit vector values that live in and move
/// between xmm registers on the shared path.
fn build128Arith(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const entry = try func.appendBlock();
    var ap: [4]Value = undefined;
    var bp: [4]Value = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(entry, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(entry, t);
    const va = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const vc = try func.appendInst(entry, v4, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const vd = try func.appendInst(entry, v4, .{ .arith = .{ .op = .mul, .lhs = vc, .rhs = va } });
    var c: [4]Value = undefined;
    for (0..4) |i| c[i] = try func.appendInst(entry, t, .{ .extract = .{ .aggregate = vd, .index = @intCast(i) } });
    const s01 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

test "wimmer-x86: a 128-bit vector arithmetic function matches" {
    const inputs = [_][]const f32{
        &.{ 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8 },
        &.{ 0.0, 1.0, -2.0, 3.0, 10.0, -20.0, 30.0, 0.5 },
        &.{ -1.5, -2.5, -3.5, -4.5, 100.0, 0.25, -0.75, 9.0 },
    };
    // Ground truth: c[j] = (a[j] + b[j]) * a[j] (lanewise addps then mulps); s = ((c0+c1)+c2)+c3.
    var expected: [inputs.len]f32 = undefined;
    for (inputs, 0..) |in, i| {
        var c: [4]f32 = undefined;
        for (0..4) |j| c[j] = (in[j] + in[4 + j]) * in[j];
        var s: f32 = c[0];
        s = s + c[1];
        s = s + c[2];
        s = s + c[3];
        expected[i] = s;
    }
    try expectFloatMatch(std.testing.io, build128Arith, &inputs, &expected);
}

/// The 256-bit (AVX) counterpart of `build128Arith`. Eight lanes need sixteen scalars, more than the
/// eight xmm arg registers, so the code builds the two `<8 x f32>` vectors from fconsts instead, with
/// no stack args. One 256-bit vaddps runs, then vmulps. The code extracts all eight lanes, the high
/// four through vextractf128, then reduces them.
fn build256Arith(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const ca = [8]f32{ 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8 };
    const da = [8]f32{ 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 };
    const t = try func.types.intern(.{ .float = .f32 });
    const v8 = try func.types.intern(.{ .vector = .{ .len = 8, .elem = t } });
    const entry = try func.appendBlock();
    var af: [8]Value = undefined;
    for (0..8) |i| af[i] = try func.appendInst(entry, t, .{ .fconst = ca[i] });
    const va = try func.appendInst(entry, v8, .{ .struct_new = .{ .fields = try func.internValueList(&af) } });
    var bf: [8]Value = undefined;
    for (0..8) |i| bf[i] = try func.appendInst(entry, t, .{ .fconst = da[i] });
    const vb = try func.appendInst(entry, v8, .{ .struct_new = .{ .fields = try func.internValueList(&bf) } });
    const vc = try func.appendInst(entry, v8, .{ .arith = .{ .op = .add, .lhs = va, .rhs = vb } });
    const vd = try func.appendInst(entry, v8, .{ .arith = .{ .op = .mul, .lhs = vc, .rhs = va } });
    var e: [8]Value = undefined;
    for (0..8) |i| e[i] = try func.appendInst(entry, t, .{ .extract = .{ .aggregate = vd, .index = @intCast(i) } });
    var s = e[0];
    for (1..8) |i| s = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = e[i] } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

test "wimmer-x86: a 256-bit vector arithmetic function matches" {
    // No inputs: the vectors are constants, since 256-bit needs 16 lanes, more than the 8 xmm arg
    // registers. Runs under qemu -cpu max, which exposes AVX. Ground truth mirrors the builder's ca/da
    // constants: e[i] = (ca[i] + da[i]) * ca[i]; s = e[0] + e[1] + ... + e[7].
    const ca = [8]f32{ 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8 };
    const da = [8]f32{ 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 };
    var s: f32 = (ca[0] + da[0]) * ca[0];
    for (1..8) |i| s = s + (ca[i] + da[i]) * ca[i];
    const expected = [_]f32{s};
    try expectFloatMatch(std.testing.io, build256Arith, &.{&.{}}, &expected);
}

/// Builds a register-pressure vector kernel of `lanes`-wide vectors. `count` vectors, each a broadcast
/// of a distinct constant, are all live before the code consumes any of them. This is more than the 13
/// allocatable xmm registers, so the shared allocator splits a vector to a spill slot and reloads it.
/// The slot store and reload pick their width from the value's IR type, movups for 128-bit or vmovups
/// for the 256-bit ymm. Both are unaligned, so the existing 32-byte slot area is large enough. The
/// code sums the vectors, then extracts and reduces all lanes. A wrong-width spill or reload drops
/// lanes and causes a mismatch.
fn buildVecPressure(allocator: std.mem.Allocator, comptime lanes: u32, comptime count: usize) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const vt = try func.types.intern(.{ .vector = .{ .len = lanes, .elem = t } });
    const entry = try func.appendBlock();
    var vs: [count]Value = undefined;
    for (0..count) |i| {
        const c = try func.appendInst(entry, t, .{ .fconst = @as(f64, @floatFromInt(i)) + 0.1 });
        var fields: [lanes]Value = undefined;
        for (0..lanes) |k| fields[k] = c;
        vs[i] = try func.appendInst(entry, vt, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    }
    var acc = vs[0];
    for (1..count) |i| acc = try func.appendInst(entry, vt, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = vs[i] } });
    var e: [lanes]Value = undefined;
    for (0..lanes) |k| e[k] = try func.appendInst(entry, t, .{ .extract = .{ .aggregate = acc, .index = @intCast(k) } });
    var s = e[0];
    for (1..lanes) |k| s = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = e[k] } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

fn build128Pressure(allocator: std.mem.Allocator) anyerror!Function {
    return buildVecPressure(allocator, 4, 16);
}
fn build256Pressure(allocator: std.mem.Allocator) anyerror!Function {
    return buildVecPressure(allocator, 8, 16);
}

/// Ground truth for `buildVecPressure`: each vector `vs[i]` is a broadcast of the constant
/// `L_i = f32(f64(i) + 0.1)`, so every lane of `acc = vs[0] + vs[1] + ... + vs[count-1]` holds the
/// same running sum. Extracting the `lanes` equal lanes and summing them adds that lane value `lanes`
/// times. The code computes all of this in `f32`, in the IR's order.
fn vecPressureExpected(comptime lanes: u32, comptime count: usize) f32 {
    var lane: f32 = 0;
    for (0..count) |i| {
        const li: f32 = @floatCast(@as(f64, @floatFromInt(i)) + 0.1);
        lane = if (i == 0) li else lane + li;
    }
    var s: f32 = lane;
    for (1..lanes) |_| s = s + lane;
    return s;
}

test "wimmer-x86: vector register pressure spills a vector to a slot and reloads" {
    // 128-bit (movups, 16-byte) and 256-bit (vmovups, 32-byte) both round-trip through a spill slot.
    try expectFloatMatch(std.testing.io, build128Pressure, &.{&.{}}, &.{vecPressureExpected(4, 16)});
    try expectFloatMatch(std.testing.io, build256Pressure, &.{&.{}}, &.{vecPressureExpected(8, 16)});
}

/// The leaf callee `g(x) = x + x`, in f32. A real inter-function call, so the caller's `call`
/// instruction clobbers every caller-saved register, including all xmm registers.
fn buildDoubleCallee(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const blk = try func.appendBlock();
    const x = try func.appendBlockParam(blk, t);
    const r = try func.appendInst(blk, t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = x } });
    func.setTerminator(blk, .{ .ret = ir.function.Ret.one(r) });
    return func;
}

/// The caller `f(a,b,c,d)`: v = <a,b,c,d>, a 128-bit vector, is defined before a call and used after
/// it, so v stays live across the call. xmm has no callee-saved register, so the shared allocator must
/// spill v to a 32-byte slot, storing it before the call and reloading it after, instead of keeping it
/// in a register. cr = g(a); return reduce(v lanes) + cr. This checks the vector spill and reload that
/// a call clobber forces.
fn buildVecAcrossCall(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const entry = try func.appendBlock();
    var ap: [4]Value = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(entry, t);
    const v = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const cr = try func.appendCall(entry, t, "callee", &.{ap[0]});
    var c: [4]Value = undefined;
    for (0..4) |i| c[i] = try func.appendInst(entry, t, .{ .extract = .{ .aggregate = v, .index = @intCast(i) } });
    const s01 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s0123 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    const s = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s0123, .rhs = cr } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

/// Concatenates `caller_c` (the entry, at offset 0) with `callee_c`. Patches the caller's "callee"
/// relocations into intra-image rel32 values. Runs the combined code under qemu with f32 args, and
/// reads the result from xmm0. The float analogue of `linkRunInt`.
fn linkRunFloat(io: std.Io, allocator: std.mem.Allocator, caller_c: *const isel.Compiled, callee_c: *const isel.Compiled, fargs: []const f32) !u8 {
    const code = try allocator.alloc(u8, caller_c.code.len + callee_c.code.len);
    defer allocator.free(code);
    @memcpy(code[0..caller_c.code.len], caller_c.code);
    @memcpy(code[caller_c.code.len..], callee_c.code);
    const callee_start = caller_c.code.len;
    for (caller_c.relocs) |reloc| {
        std.debug.assert(std.mem.eql(u8, reloc.symbol, "callee"));
        const rel: i32 = @intCast(@as(i64, @intCast(callee_start)) - @as(i64, @intCast(reloc.offset + 4)));
        std.mem.writeInt(u32, code[reloc.offset..][0..4], @bitCast(rel), .little);
    }
    return harness.runCodeFloat(io, allocator, code, fargs, harness.qemu);
}

test "wimmer-x86: a vector live across a call survives (callee-saved not available for xmm, so it spills)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const inputs = [_][]const f32{
        &.{ 1.1, 2.2, 3.3, 4.4 },
        &.{ -5.0, 6.5, 7.25, -8.75 },
        &.{ 0.5, 0.25, 100.0, -3.0 },
    };

    // The callee is a leaf, with no calls. Compile it once, and share it between the reference and
    // Wimmer callers.
    var callee = try buildDoubleCallee(allocator);
    defer callee.deinit();
    var callee_c = isel.compile(allocator, &callee) catch |e| switch (e) {
        error.Unsupported => return error.SkipZigTest,
        else => return e,
    };
    defer callee_c.deinit(allocator);

    for (inputs) |fargs| {
        var ref_caller = try buildVecAcrossCall(allocator);
        defer ref_caller.deinit();
        var wim_caller = try buildVecAcrossCall(allocator);
        defer wim_caller.deinit();

        var ref_caller_c = isel.compile(allocator, &ref_caller) catch |e| switch (e) {
            error.Unsupported => return error.SkipZigTest,
            else => return e,
        };
        defer ref_caller_c.deinit(allocator);
        var wim_caller_c = try isel.compileFunctionWimmerX86(allocator, &wim_caller);
        defer wim_caller_c.deinit(allocator);

        // Ground truth: v = <a0..3>; cr = g(a0) = a0 + a0; s = (((a0+a1)+a2)+a3) + cr, all f32.
        var s: f32 = fargs[0];
        s = s + fargs[1];
        s = s + fargs[2];
        s = s + fargs[3];
        s = s + (fargs[0] + fargs[0]);
        const want: u8 = @truncate(@as(u32, @bitCast(s)));

        const ref = linkRunFloat(io, allocator, &ref_caller_c, &callee_c, fargs) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const got = linkRunFloat(io, allocator, &wim_caller_c, &callee_c, fargs) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}

/// `select(a < b, a, b)` per lane after a call. Every xmm register is caller-saved, so both vectors
/// are spilled across the call and reloaded at the select.
fn buildSelectAcrossCall(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = t } });
    const entry = try func.appendBlock();
    var ap: [4]Value = undefined;
    var bp: [4]Value = undefined;
    for (0..4) |i| ap[i] = try func.appendBlockParam(entry, t);
    for (0..4) |i| bp[i] = try func.appendBlockParam(entry, t);
    const va = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&ap) } });
    const vb = try func.appendInst(entry, v4, .{ .struct_new = .{ .fields = try func.internValueList(&bp) } });
    const mask = try func.appendInst(entry, v4, .{ .icmp = .{ .op = .lt, .lhs = va, .rhs = vb } });
    const cr = try func.appendCall(entry, t, "callee", &.{ap[0]});
    const low = try func.appendInst(entry, v4, .{ .select = .{ .cond = mask, .then = va, .@"else" = vb } });
    var c: [4]Value = undefined;
    for (0..4) |i| c[i] = try func.appendInst(entry, t, .{ .extract = .{ .aggregate = low, .index = @intCast(i) } });
    const s01 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = c[0], .rhs = c[1] } });
    const s012 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s01, .rhs = c[2] } });
    const s0123 = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s012, .rhs = c[3] } });
    const s = try func.appendInst(entry, t, .{ .arith = .{ .op = .add, .lhs = s0123, .rhs = cr } });
    func.setTerminator(entry, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

test "wimmer-x86: a vector select keeps its else lanes when both arms were spilled across a call" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    // Each row mixes lanes where a < b with lanes where it is not, so the else arm is read.
    const inputs = [_][8]f32{
        .{ 1.1, 9.3, 2.7, 7.9, 3.3, 4.1, 6.7, 0.9 },
        .{ -2.3, 5.7, 10.1, -1.9, 4.3, 3.1, -6.1, 8.7 },
    };

    var callee = try buildDoubleCallee(allocator);
    defer callee.deinit();
    var callee_c = isel.compile(allocator, &callee) catch |e| switch (e) {
        error.Unsupported => return error.SkipZigTest,
        else => return e,
    };
    defer callee_c.deinit(allocator);

    for (inputs) |fargs| {
        var ref_caller = try buildSelectAcrossCall(allocator);
        defer ref_caller.deinit();
        var wim_caller = try buildSelectAcrossCall(allocator);
        defer wim_caller.deinit();
        var ref_caller_c = isel.compile(allocator, &ref_caller) catch |e| switch (e) {
            error.Unsupported => return error.SkipZigTest,
            else => return e,
        };
        defer ref_caller_c.deinit(allocator);
        var wim_caller_c = try isel.compileFunctionWimmerX86(allocator, &wim_caller);
        defer wim_caller_c.deinit(allocator);

        var s: f32 = @min(fargs[0], fargs[4]);
        s = s + @min(fargs[1], fargs[5]);
        s = s + @min(fargs[2], fargs[6]);
        s = s + @min(fargs[3], fargs[7]);
        s = s + (fargs[0] + fargs[0]);
        // The harness compares the low byte only, so a result whose else lanes were lost must differ.
        var lost: f32 = if (fargs[0] < fargs[4]) fargs[0] else 0;
        lost = lost + (if (fargs[1] < fargs[5]) fargs[1] else 0);
        lost = lost + (if (fargs[2] < fargs[6]) fargs[2] else 0);
        lost = lost + (if (fargs[3] < fargs[7]) fargs[3] else 0);
        lost = lost + (fargs[0] + fargs[0]);
        try std.testing.expect(@as(u8, @truncate(@as(u32, @bitCast(lost)))) != @as(u8, @truncate(@as(u32, @bitCast(s)))));
        const want: u8 = @truncate(@as(u32, @bitCast(s)));

        const ref = linkRunFloat(io, allocator, &ref_caller_c, &callee_c, &fargs) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        const got = linkRunFloat(io, allocator, &wim_caller_c, &callee_c, &fargs) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}

/// A loop that carries a `lanes`-wide vector accumulator across block edges, entry to header and the
/// body to header back-edge. `count` vectors stay live at once in the body, creating register
/// pressure. The carried vector is used at the end of the body, so it stays live across the whole
/// pressured region, and the shared allocator splits it. This makes the block-param and back-edge
/// shuffle a class-1 (xmm) edge move, whose width comes from the value's IR type, movups for 128-bit
/// or vmovups for the 256-bit ymm. A wrong-width edge move drops the upper lanes and causes a mismatch
/// with the reference. The trip count is a constant, so the function needs no gpr argument, since the
/// float stub loads only xmm args.
fn buildVecLoopPressure(allocator: std.mem.Allocator, comptime lanes: u32, comptime count: usize) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const t = try func.types.intern(.{ .float = .f32 });
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const vt = try func.types.intern(.{ .vector = .{ .len = lanes, .elem = t } });

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    // entry: seed vacc = <0.1, ...>, i = 0, n = 5; jump header.
    const seed_c = try func.appendInst(entry, t, .{ .fconst = 0.1 });
    var seed_fields: [lanes]Value = undefined;
    for (0..lanes) |k| seed_fields[k] = seed_c;
    const vseed = try func.appendInst(entry, vt, .{ .struct_new = .{ .fields = try func.internValueList(&seed_fields) } });
    const iter0 = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const limit0 = try func.appendInst(entry, i32_t, .{ .iconst = 5 });
    try func.setJump(entry, header, &.{ vseed, iter0, limit0 });

    // header(vacc, i, n): if i < n -> body else exit.
    const h_v = try func.appendBlockParam(header, vt);
    const h_i = try func.appendBlockParam(header, i32_t);
    const h_n = try func.appendBlockParam(header, i32_t);
    const cond = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_i, .rhs = h_n } });
    try func.appendIf(header, cond, .{ .target = body, .args = &.{ h_v, h_i, h_n } }, .{ .target = exit, .args = &.{h_v} });

    // body(vacc, i, n): build `count` live vectors, reduce them, add the carried vacc last so vacc stays
    // live across the whole pressured body, then i+1, jump header.
    const b_v = try func.appendBlockParam(body, vt);
    const b_i = try func.appendBlockParam(body, i32_t);
    const b_n = try func.appendBlockParam(body, i32_t);
    var vs: [count]Value = undefined;
    for (0..count) |j| {
        const c = try func.appendInst(body, t, .{ .fconst = @as(f64, @floatFromInt(j)) + 0.1 });
        var fields: [lanes]Value = undefined;
        for (0..lanes) |k| fields[k] = c;
        vs[j] = try func.appendInst(body, vt, .{ .struct_new = .{ .fields = try func.internValueList(&fields) } });
    }
    var red = vs[0];
    for (1..count) |j| red = try func.appendInst(body, vt, .{ .arith = .{ .op = .add, .lhs = red, .rhs = vs[j] } });
    const vnext = try func.appendInst(body, vt, .{ .arith = .{ .op = .add, .lhs = red, .rhs = b_v } });
    const inext = try func.appendArithImm(body, i32_t, .add, b_i, 1);
    try func.setJump(body, header, &.{ vnext, inext, b_n });

    // exit(vacc): reduce the lanes to a scalar and return.
    const e_v = try func.appendBlockParam(exit, vt);
    var e: [lanes]Value = undefined;
    for (0..lanes) |k| e[k] = try func.appendInst(exit, t, .{ .extract = .{ .aggregate = e_v, .index = @intCast(k) } });
    var s = e[0];
    for (1..lanes) |k| s = try func.appendInst(exit, t, .{ .arith = .{ .op = .add, .lhs = s, .rhs = e[k] } });
    func.setTerminator(exit, .{ .ret = ir.function.Ret.one(s) });
    return func;
}

fn build128LoopPressure(allocator: std.mem.Allocator) anyerror!Function {
    return buildVecLoopPressure(allocator, 4, 16);
}
fn build256LoopPressure(allocator: std.mem.Allocator) anyerror!Function {
    return buildVecLoopPressure(allocator, 8, 16);
}

/// Ground truth for `buildVecLoopPressure`: the seed lane is `f32(0.1)`. Each of the 5 loop
/// iterations sets `vacc = red + vacc`, where `red = L_0 + L_1 + ... + L_{count-1}` and
/// `L_j = f32(f64(j) + 0.1)`. All lanes stay equal, since they are broadcasts, so the exit sums the
/// final lane `lanes` times. The code computes all of this in `f32`, in the IR's order.
fn vecLoopExpected(comptime lanes: u32, comptime count: usize) f32 {
    var red: f32 = 0;
    for (0..count) |j| {
        const lj: f32 = @floatCast(@as(f64, @floatFromInt(j)) + 0.1);
        red = if (j == 0) lj else red + lj;
    }
    var vacc: f32 = @floatCast(@as(f64, 0.1));
    for (0..5) |_| vacc = red + vacc;
    var s: f32 = vacc;
    for (1..lanes) |_| s = s + vacc;
    return s;
}

test "wimmer-x86: a wide vector carried across loop edges under pressure uses width-correct edge moves" {
    // The carried vector crosses the entry and back edges as a class-1 edge move. 128-bit (movups) and
    // 256-bit (vmovups) must each move the full width, or the reduced result diverges.
    try expectFloatMatch(std.testing.io, build128LoopPressure, &.{&.{}}, &.{vecLoopExpected(4, 16)});
    try expectFloatMatch(std.testing.io, build256LoopPressure, &.{&.{}}, &.{vecLoopExpected(8, 16)});
}

// ---------------------------------------------------------------------------
// 8. A same-position store/reload cluster at a block-param boundary. This exercises the bridge code
//    path that replaced the retired `wimmerHasSamePosRegHazard` bail. Instead of that detector, the
//    bridge now consumes the shared allocator's already-ordered `walloc.actions` directly.
//
// A "spill across a call" shape, similar to the matching aarch64 case, turns out not to reach this
// hazard on x86. The shared scan's `allocateBlockedReg` deliberately avoids handing a
// call-clobbered (caller-saved) register to any value whose live range spans the call. An idle
// caller-saved register's `next_use` is pinned at the near clobber point, so it always loses to a
// busy callee-saved occupant's real, farther-off next use. So a value that spans a call only ever
// cycles through the 5 callee-saved registers, or spills straight to memory. It never produces two
// conflicting register touches at one position. This was confirmed empirically: a 40-value "many
// locals live across a call" shape, the x86 analogue of the matching aarch64 test, with args 0-13
// reduced in reverse order and arg0 as the call argument, never produces two actions that share an
// `at` value, at any size tried (14, 20, 40).
//
// A genuine same-position cluster does arise at a block-parameter boundary. `n_pre` values stay
// active, live in registers, from the entry block into the loop body, while the body's own `n_hdr`
// carried params arrive at that same shared param-row position. `n_pre + n_hdr + 2` (seed, iter)
// is more than the 12-register gpr pool, so entering the body for the first time must evict several
// `n_pre` occupants at that one position while it places the arriving body params. This produces a
// store, which evicts an occupant, and a reload, which places an arrival, that target the same
// physical register at the same position. This is confirmed directly through `wimmer.allocate`: this
// shape's `walloc.actions` contains several `at`-duplicate pairs, each a store-and-reload pair on one
// register, for example a `store reg=15 -> slot` immediately followed by a `reload slot -> reg=15` at
// the identical `at`.
// ---------------------------------------------------------------------------

const n_pre = 10;
const n_hdr = 8;

/// Pre-loop: `n_pre` temporaries are defined and used only deep inside the loop body, so they stay
/// active, occupying registers, when the loop body's param row is reached. Header and body: `n_hdr`
/// loop-carried params share one start position, each block's own param row, plus a running total and
/// the iteration counter. `n_pre + n_hdr + 2 > 12`, more than the gpr pool, so reaching the body for
/// the first time must evict several of the `n_pre` occupants right at the body's shared param
/// position.
fn buildHeaderEvictsPreLoop(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const seed = try func.appendBlockParam(entry, i64_t);
    var pre: [n_pre]Value = undefined;
    for (0..n_pre) |k| pre[k] = try func.appendArithImm(entry, i64_t, .add, seed, @intCast(k));

    var hseed: [n_hdr]Value = undefined;
    for (0..n_hdr) |k| hseed[k] = try func.appendArithImm(entry, i64_t, .add, seed, @intCast(100 + k));
    const iter0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const total0 = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    var entry_args: [n_hdr + 2]Value = undefined;
    for (0..n_hdr) |k| entry_args[k] = hseed[k];
    entry_args[n_hdr] = total0;
    entry_args[n_hdr + 1] = iter0;
    try func.setJump(entry, header, &entry_args);

    var h: [n_hdr]Value = undefined;
    for (0..n_hdr) |k| h[k] = try func.appendBlockParam(header, i64_t);
    const h_total = try func.appendBlockParam(header, i64_t);
    const h_iter = try func.appendBlockParam(header, i64_t);
    const limit = try func.appendInst(header, i64_t, .{ .iconst = 3 });
    const cond = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = h_iter, .rhs = limit } });
    var body_args: [n_hdr + 2]Value = undefined;
    for (0..n_hdr) |k| body_args[k] = h[k];
    body_args[n_hdr] = h_total;
    body_args[n_hdr + 1] = h_iter;
    try func.appendIf(header, cond, .{ .target = body, .args = &body_args }, .{ .target = exit, .args = &.{h_total} });

    var b: [n_hdr]Value = undefined;
    for (0..n_hdr) |k| b[k] = try func.appendBlockParam(body, i64_t);
    const b_total = try func.appendBlockParam(body, i64_t);
    const b_iter = try func.appendBlockParam(body, i64_t);
    // Deep in the body, consume the n_pre pre-loop values and the header-carried params together.
    // This shared read point is exactly where the n_pre occupants, still active from the entry
    // block, collide with the freshly arrived body params for the gpr pool.
    var acc = pre[0];
    for (1..n_pre) |k| acc = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = pre[k] } });
    for (0..n_hdr) |k| acc = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = b[k] } });
    const new_total = try func.appendInst(body, i64_t, .{ .arith = .{ .op = .add, .lhs = b_total, .rhs = acc } });
    const next_iter = try func.appendArithImm(body, i64_t, .add, b_iter, 1);
    var back_args: [n_hdr + 2]Value = undefined;
    for (0..n_hdr) |k| back_args[k] = b[k];
    back_args[n_hdr] = new_total;
    back_args[n_hdr + 1] = next_iter;
    try func.setJump(body, header, &back_args);

    const e_total = try func.appendBlockParam(exit, i64_t);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.one(e_total) });
    return func;
}

test "wimmer-x86: a header/body param cluster forces a same-position store/reload and matches" {
    const inputs = [_][]const i64{ &.{0}, &.{1}, &.{-1}, &.{5}, &.{-9}, &.{100}, &.{-1000} };
    // Ground truth: the n_hdr carried params stay at hseed[k] = seed+100+k across the 3 iterations,
    // since the back-edge forwards them unchanged. So each body computes acc = sum_{k=0..9}(seed+k) +
    // sum_{k=0..7}(seed+100+k), and total += acc for 3 iterations. Uses i64 wrapping.
    var expected: [inputs.len]i64 = undefined;
    for (inputs, 0..) |in, i| {
        const seed = in[0];
        var acc_iter: i64 = 0;
        for (0..n_pre) |k| acc_iter +%= seed +% @as(i64, @intCast(k));
        for (0..n_hdr) |k| acc_iter +%= seed +% @as(i64, @intCast(100 + k));
        var total: i64 = 0;
        var it: i64 = 0;
        while (it < 3) : (it += 1) total +%= acc_iter;
        expected[i] = total;
    }
    try expectIntMatch(std.testing.io, buildHeaderEvictsPreLoop, &inputs, &expected);
}

// ---------------------------------------------------------------------------
// 9. Address folding under register pressure, through the fold-aware Wimmer pipeline
//    (`compileFunctionWimmerX86Fold`: analyze, then `applyFoldRewriteX86`, then shared allocate, then
//    emit).
//
// The shared allocator is fold-blind: it reads only the raw IR operands. A foldable
// `p = arith_imm.add(base, imm); load/store(p)` shape uses `base` only at the add. So a naive
// fold-on Wimmer compile would let `base` die at the add, reuse its register across the pressured
// region, then emit `[base + disp32]` that reads the stale register. This is the same trap seen on
// aarch64. `applyFoldRewriteX86` repoints each folded memory op's pointer to `base` and removes the
// dead adds as dead code before the scan, so `base` stays live to the load or store. The analysis,
// keyed by the surviving memory instruction, still drives the `[base + disp32]` emission. This test
// builds the fold-under-pressure shape, compiles it through the fold-aware Wimmer pipeline and the
// fold-on reference (`selectFunction`), runs both under qemu, and checks two things: (a) the results
// are bit-identical, and (b) the fold actually fired, shown by a disassembled `[base + disp]` off a
// non-rsp register. This check vanishes if the rewrite ever elides the fold or leaves the allocator
// fold-blind.
// ---------------------------------------------------------------------------

const fold_pressure = 8;

/// f(arg, cond): in the entry block, three consecutive i64 allocas buf0, buf1, buf2 give buf0+8 = buf1
/// and buf0+16 = buf2. buf1 is initialized to `arg`. Two dead address-adds off buf0 (`pl = buf0+8`,
/// `ps = buf0+16`) are each used only by a successor memory op, so both fold. On cond > 0, `then_b`
/// first builds `fold_pressure` live temporaries, enough to make a fold-blind allocator reuse buf0's
/// register. It then does a folded store to `ps` (= buf2) and a folded load from `pl` (= buf1 = arg),
/// reads buf2 back through its own pointer, and reduces the loaded values together with the still-live
/// pressure temporaries, so they span the folded memory ops. buf0 must stay live across the whole
/// pressured region for both folded accesses to read the right slot. Expected(cond>0) = arg + cond +
/// sum_{k=1..P}(cond + k); Expected(cond<=0) = cond.
fn buildFoldUnderPressure(allocator: std.mem.Allocator) anyerror!Function {
    var func = Function.init(allocator);
    errdefer func.deinit();
    const i64_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 64 } });
    const bool_t = try func.types.intern(.bool);
    const ptr_t = try func.types.ptrGlobal();
    const entry = try func.appendBlock();
    const then_b = try func.appendBlock();
    const else_b = try func.appendBlock();
    const arg = try func.appendBlockParam(entry, i64_t);
    const cond = try func.appendBlockParam(entry, i64_t);

    const buf0 = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = i64_t } });
    const buf1 = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = i64_t } });
    const buf2 = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = i64_t } });
    try func.appendStore(entry, arg, buf1); // buf1 = arg (own pointer, offset 0, references buf1)
    // Two dead adds off buf0: each result feeds only a successor memory op, so buf0's successor
    // liveness flows solely through the folded accesses' base.
    const pl = try func.appendInst(entry, ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = buf0, .imm = 8 } }); // = buf1
    const ps = try func.appendInst(entry, ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = buf0, .imm = 16 } }); // = buf2
    const zero = try func.appendInst(entry, i64_t, .{ .iconst = 0 });
    const c = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .gt, .lhs = cond, .rhs = zero } });
    try func.appendIf(entry, c, .{ .target = then_b, .args = &.{} }, .{ .target = else_b, .args = &.{} });

    // then_b: build the pressure temporaries first, then the folded store and load. A fold-blind
    // allocator would already have handed buf0's register to a temp by the time the folded accesses run.
    var vals: [fold_pressure]Value = undefined;
    for (0..fold_pressure) |k| {
        vals[k] = try func.appendInst(then_b, i64_t, .{ .arith_imm = .{ .op = .add, .lhs = cond, .imm = @intCast(k + 1) } });
    }
    try func.appendStore(then_b, cond, ps); // folded store to [buf0 + 16] = buf2
    const w = try func.appendInst(then_b, i64_t, .{ .load = .{ .ptr = pl } }); // folded load [buf0 + 8] = buf1 = arg
    const rb = try func.appendInst(then_b, i64_t, .{ .load = .{ .ptr = buf2 } }); // read buf2 back (own ptr) = cond
    var acc = try func.appendInst(then_b, i64_t, .{ .arith = .{ .op = .add, .lhs = w, .rhs = rb } }); // arg + cond
    for (0..fold_pressure) |k| acc = try func.appendInst(then_b, i64_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = vals[k] } });
    func.setTerminator(then_b, .{ .ret = ir.function.Ret.one(acc) });
    func.setTerminator(else_b, .{ .ret = ir.function.Ret.one(cond) });
    return func;
}

/// Counts memory accesses in raw compiled `code` that carry a nonzero displacement off a base register
/// other than rsp, a folded `[base + off]` where off != 0 and base != rsp. Spill, alloca, and frame
/// accesses address off rsp, so requiring base != rsp isolates the folds. This stays zero unless
/// address folding fired. It mirrors the `foldedMemOps` disasm probe in `tests/addrfold.zig`, but it
/// works on already-compiled bytes, so it can inspect the Wimmer-fold output directly.
fn foldedMemOpsInCode(allocator: std.mem.Allocator, code: []const u8) !usize {
    const text = try disasm.format(allocator, code);
    defer allocator.free(text);
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const lb = std.mem.indexOfScalar(u8, line, '[') orelse continue;
        const rb = std.mem.indexOfScalarPos(u8, line, lb, ']') orelse continue;
        const inner = line[lb + 1 .. rb];
        const base_end = std.mem.indexOfScalar(u8, inner, ' ') orelse inner.len;
        if (std.mem.eql(u8, inner[0..base_end], "rsp")) continue; // a spill, alloca, or frame access, not a fold
        if (std.mem.indexOf(u8, inner, " + ") != null or std.mem.indexOf(u8, inner, " - ") != null) count += 1;
    }
    return count;
}

test "wimmer-x86: address fold under register pressure matches the reference and the fold fires" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // The fold must fire in the fold-aware Wimmer output: at least the folded load and the folded store
    // survive as `[base + disp]` off a non-rsp register. A zero here means the rewrite elided the fold,
    // or the pipeline stayed fold-blind.
    var probe = try buildFoldUnderPressure(allocator);
    defer probe.deinit();
    var probe_c = try isel.compileFunctionWimmerX86Fold(allocator, &probe);
    defer probe_c.deinit(allocator);
    try std.testing.expect(try foldedMemOpsInCode(allocator, probe_c.code) >= 2);

    const inputs = [_][]const i64{ &.{ 21, 1 }, &.{ 20, 0 }, &.{ 25, 5 }, &.{ 50, 30 }, &.{ 32, 12 }, &.{ 7, -4 } };
    for (inputs) |args| {
        var ref_func = try buildFoldUnderPressure(allocator);
        defer ref_func.deinit();
        var wim_func = try buildFoldUnderPressure(allocator);
        defer wim_func.deinit();

        // Ground truth: on cond > 0, the folded load reads arg, and the folded store and read-back give
        // cond. Then the P=fold_pressure temporaries (cond+k, k=1..P) sum in: arg + cond +
        // sum_{k=1..P}(cond + k). On cond <= 0, the else arm returns cond. Uses i64 wrapping, mod 256.
        const arg = args[0];
        const cond = args[1];
        var exp: i64 = cond;
        if (cond > 0) {
            exp = arg +% cond;
            for (0..fold_pressure) |k| exp +%= cond +% @as(i64, @intCast(k + 1));
        }
        const want: u8 = @truncate(@as(u64, @bitCast(exp)));

        const ref = harness.runFunc(io, allocator, &ref_func, args, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        var wim_c = try isel.compileFunctionWimmerX86Fold(allocator, &wim_func);
        defer wim_c.deinit(allocator);
        const got = harness.runCodeInt(io, allocator, wim_c.code, args, harness.qemu) catch |e| switch (e) {
            error.SkipZigTest => return error.SkipZigTest,
            else => return e,
        };
        try std.testing.expectEqual(want, ref);
        try std.testing.expectEqual(want, got);
    }
}
