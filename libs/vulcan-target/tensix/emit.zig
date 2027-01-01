//! Builds the control core programs of a Tensix tile as Vulcan IR. Every register access is a
//! volatile load or store, so the compiler keeps them and their order.

const std = @import("std");
const ir = @import("vulcan-ir");
const config = @import("config.zig");
const encode = @import("encode.zig");

const Function = ir.function.Function;
const Block = ir.function.Block;
const Value = ir.function.Value;
const Type = ir.types.Type;
const Error = std.mem.Allocator.Error;

/// Extra work that only changes the timing of a program, to find what limits its speed. With the
/// default value a program has no extra work, and its image does not change.
pub const Probe = struct {
    /// Loads of a word of the arguments after each row of the unpack program.
    loads: u8 = 0,
    /// Fences after each row of the unpack program.
    fences: u8 = 0,
    /// Scalar unit instructions after each row of the unpack program.
    pushes: u8 = 0,
    /// Instructions without effect after each tile of the math program.
    math_nops: u8 = 0,
    /// Instructions without effect after each block of the pack program.
    pack_nops: u8 = 0,
    /// Faces of each weight tile that the unpack program reads, 1 to 4. Zero means all four.
    faces: u8 = 0,
    /// The reader program does not start reads, so the ring keeps old data.
    no_reads: bool = false,
    /// The most reads that the reader program has open at once. Zero means all eight.
    window: u8 = 0,
    /// The math program gives the weight tile back without a multiply.
    no_math: bool = false,
    /// The rows of the input, or of the results, go through the loads and stores of the core, not
    /// through moves of the network interface of the tile.
    cpu_input: bool = false,
    cpu_output: bool = false,
    /// The queue reader does not write the x tiles from the rows of the input.
    no_spread: bool = false,
    /// The writer of results does not copy the rows into its buffer.
    skip_copy: bool = false,
    /// The pack program writes at most this many tiles of a block. Zero means all of them.
    pack_cols: u8 = 0,
};

pub const Emit = struct {
    f: *Function,
    b: Block,
    word: Type,
    ptr: Type,
    flag: Type,
    probe: Probe = .{},

    /// Starts a function with one entry block that takes a pointer.
    pub fn init(f: *Function) Error!Emit {
        const e = try f.appendBlock();
        const ptr = try f.types.ptrGlobal();
        _ = try f.appendBlockParam(e, ptr);
        return .{
            .f = f,
            .b = e,
            .word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } }),
            .ptr = ptr,
            .flag = try f.types.intern(.bool),
        };
    }

    pub fn arg(e: Emit) Value {
        return e.f.blockParams(@fromBackingInt(0))[0];
    }

    pub fn newBlock(e: *Emit, params: u32) Error!Block {
        const b = try e.f.appendBlock();
        for (0..params) |_| _ = try e.f.appendBlockParam(b, e.word);
        return b;
    }

    pub fn param(e: Emit, b: Block, i: usize) Value {
        return e.f.blockParams(b)[i];
    }

    pub fn c(e: *Emit, v: u32) Error!Value {
        return e.f.appendInst(e.b, e.word, .{ .iconst = v });
    }

    pub fn at(e: *Emit, address: u32) Error!Value {
        return e.f.appendInst(e.b, e.ptr, .{ .iconst = address });
    }

    pub fn add(e: *Emit, a: Value, v: anytype) Error!Value {
        return e.f.appendArithImm(e.b, e.word, .add, a, @intCast(v));
    }

    pub fn op(e: *Emit, o: ir.function.BinOp, a: Value, b: Value) Error!Value {
        return e.f.appendInst(e.b, e.word, .{ .arith = .{ .op = o, .lhs = a, .rhs = b } });
    }

    /// An operation with a constant. A multiply has no immediate form, a logic operation takes 12 bits.
    pub fn opi(e: *Emit, o: ir.function.BinOp, a: Value, v: u32) Error!Value {
        if (o == .mul or (o != .add and o != .shl and o != .shr and v > 2047)) return e.op(o, a, try e.c(v));
        return e.f.appendArithImm(e.b, e.word, o, a, v);
    }

    pub fn load(e: *Emit, p: Value, off: i64) Error!Value {
        const q = if (off == 0) p else try e.f.appendArithImm(e.b, e.ptr, .add, p, off);
        return e.f.appendInst(e.b, e.word, .{ .load = .{ .ptr = q, .@"volatile" = true } });
    }

    pub fn storeAt(e: *Emit, p: Value, v: Value) Error!void {
        try e.f.appendStoreVol(e.b, v, p, true);
    }

    /// A store of a word to a register or to memory.
    pub fn store(e: *Emit, address: u32, v: u32) Error!void {
        try e.storeAt(try e.at(address), try e.c(v));
    }

    pub fn storeValue(e: *Emit, address: u32, v: Value) Error!void {
        try e.storeAt(try e.at(address), v);
    }

    /// Sends a Tensix instruction to the thread of the core.
    pub fn push(e: *Emit, i: encode.Instruction) Error!void {
        try e.store(config.push.base, i.word());
    }

    pub fn storeInstr(e: *Emit, address: u32, i: encode.Instruction) Error!void {
        try e.store(address, i.word());
    }

    pub fn pushWord(e: *Emit, w: Value) Error!void {
        try e.storeValue(config.push.base, w);
    }

    /// Changes the bits of a field in a configuration word, one push for each byte it touches.
    pub fn rmw(e: *Emit, field: config.Field, value: u32) Error!void {
        const shifted = value << field.shift;
        for (0..4) |byte| {
            const s: u5 = @intCast(8 * byte);
            const mask: u8 = @truncate(field.mask >> s);
            if (mask == 0) continue;
            try e.push(.{ .rmwcib = .{
                .index4 = field.word,
                .new_value = @as(u8, @truncate(shifted >> s)) & mask,
                .mask = mask,
                .opcode = @fromBackingInt(@intCast(0xb3 + byte)),
            } });
        }
    }

    /// A load whose result stalls the core until it returns.
    pub fn read(e: *Emit, address: u32) Error!void {
        _ = try e.f.appendCall(e.b, e.word, "rv_read_back", &.{try e.at(address)});
    }

    /// The same for the word at the pointer `p`.
    pub fn readFrom(e: *Emit, p: Value) Error!void {
        _ = try e.f.appendCall(e.b, e.word, "rv_read_back", &.{p});
    }

    /// The pointer for an address that the program computes.
    pub fn ptrOf(e: *Emit, address: Value) Error!Value {
        return e.index(try e.at(0), address);
    }

    /// Waits until the coprocessor has run every instruction that the core sent.
    pub fn drain(e: *Emit, address: u32) Error!void {
        try e.store(address, 0);
        try e.read(address);
    }

    /// Loops while the word at `address` is not below `limit`.
    pub fn pollBelow(e: *Emit, address: u32, limit: u32) Error!void {
        const p = try e.at(address);
        const head = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.f.setJump(e.b, head, &.{});
        e.b = head;
        const v = try e.f.appendInst(e.b, e.word, .{ .load = .{ .ptr = p, .@"volatile" = true } });
        const busy = try e.f.appendInst(e.b, e.flag, .{ .icmp = .{ .op = .ge, .lhs = v, .rhs = try e.c(limit) } });
        try e.f.appendIf(e.b, busy, .{ .target = head }, .{ .target = next });
        e.b = next;
    }

    /// Loops while the word in memory at `p` is zero. The loop fences, so the core sees the store
    /// of another core.
    pub fn pollSet(e: *Emit, p: Value) Error!void {
        const head = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.f.setJump(e.b, head, &.{});
        e.b = head;
        _ = try e.f.appendCall(e.b, e.word, "rv_fence", &.{});
        const v = try e.f.appendInst(e.b, e.word, .{ .load = .{ .ptr = p, .@"volatile" = true } });
        const zero = try e.f.appendInst(e.b, e.flag, .{ .icmp = .{ .op = .eq, .lhs = v, .rhs = try e.c(0) } });
        try e.f.appendIf(e.b, zero, .{ .target = head }, .{ .target = next });
        e.b = next;
    }

    /// A volatile load of the word at a fixed address.
    pub fn get(e: *Emit, address: u32) Error!Value {
        return e.load(try e.at(address), 0);
    }

    pub fn select(e: *Emit, cond: Value, yes: Value, no: Value) Error!Value {
        return e.f.appendInst(e.b, e.word, .{ .select = .{ .cond = cond, .then = yes, .@"else" = no } });
    }

    /// The pointer `p` moved on by `off` bytes.
    pub fn index(e: *Emit, p: Value, off: Value) Error!Value {
        return e.f.appendInst(e.b, e.ptr, .{ .arith = .{ .op = .add, .lhs = p, .rhs = off } });
    }

    /// A volatile store of a value to the word at `p` plus `off`.
    pub fn save(e: *Emit, p: Value, off: i64, v: Value) Error!void {
        const q = if (off == 0) p else try e.f.appendArithImm(e.b, e.ptr, .add, p, off);
        try e.storeAt(q, v);
    }

    /// Loops while the word at `p` plus `off` is not above `v`. The loop fences, so the core sees
    /// the store of another core.
    pub fn pollAbove(e: *Emit, p: Value, off: i64, v: Value) Error!void {
        const head = try e.newBlock(0);
        const next = try e.newBlock(0);
        try e.f.setJump(e.b, head, &.{});
        e.b = head;
        _ = try e.f.appendCall(e.b, e.word, "rv_fence", &.{});
        const w = try e.load(p, off);
        const wait = try e.cmp(.le, w, v);
        try e.f.appendIf(e.b, wait, .{ .target = head }, .{ .target = next });
        e.b = next;
    }

    /// Calls the function `name` of the same image with the pointer to the arguments.
    pub fn part(e: *Emit, name: []const u8) Error!void {
        _ = try e.f.appendCall(e.b, e.word, name, &.{e.arg()});
    }

    /// The same with a pointer to `address`.
    pub fn partAt(e: *Emit, name: []const u8, address: u32) Error!void {
        _ = try e.f.appendCall(e.b, e.word, name, &.{try e.at(address)});
    }

    pub fn fence(e: *Emit) Error!void {
        _ = try e.f.appendCall(e.b, e.word, "rv_fence", &.{});
    }

    pub fn jump(e: *Emit, target: Block, args: []const Value) Error!void {
        try e.f.setJump(e.b, target, args);
    }

    pub fn branch(e: *Emit, cond: Value, yes: Block, yes_args: []const Value, no: Block, no_args: []const Value) Error!void {
        try e.f.appendIf(e.b, cond, .{ .target = yes, .args = yes_args }, .{ .target = no, .args = no_args });
    }

    pub fn cmp(e: *Emit, o: ir.function.CmpOp, a: Value, b: Value) Error!Value {
        return e.f.appendInst(e.b, e.flag, .{ .icmp = .{ .op = o, .lhs = a, .rhs = b } });
    }

    pub fn ret(e: *Emit, v: u32) Error!void {
        e.f.setTerminator(e.b, .{ .ret = ir.function.Ret.one(try e.c(v)) });
    }
};
