//! AGX graphics shader selection: SPIR-V, to Vulcan scalar IR, to AGX instructions.
//! Unsupported IR is rejected before any GPU submission.
//!
//! Constants and loads that need no other register are rematerialised when the register
//! pool runs out. See `regalloc.zig` for the allocation scheme.

const std = @import("std");
const spirv = @import("vulcan-spirv");
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const api = @import("api.zig");
const encode = @import("encode.zig");
const flatten = @import("flatten.zig");
const frontend = @import("frontend.zig");
const regalloc = @import("regalloc.zig");

const F = ir.function;
const Function = F.Function;
const Value = F.Value;
const Inst = F.Inst;
const Program = encode.Program;
const Error = api.Error;
const LowerError = Error || regalloc.OutOfRegisters;

/// Values dropped from the pool in one retry. A larger batch needs fewer retries.
const victims_per_retry = 16;
/// After the first overflow, a re-creatable value that lives longer than this many
/// instructions is re-created at each use.
const remat_span = 32;
/// Rematerialised operands of one instruction that can be live together.
const max_temps = 8;

/// How to re-create a value at a use.
const Remat = union(enum) {
    /// A 32-bit immediate: a float or integer constant.
    immediate: u32,
    uniform: struct { binding: u32, byte_offset: u32 },
    /// A half-register-pair slot of a texture result.
    local: u32,
};

const Pointer = struct {
    kind: enum { uniform, sampler, local, gradient } = .uniform,
    binding: u32,
    offset: u32 = 0,
    local_reg: u32 = 0,
    dynamic: ?u32 = null,
};

fn attr(func: *const Function, value: Value, key: []const u8) ?u32 {
    var it = func.attributesOf(.{ .value = value });
    while (it.next()) |a| switch (a) {
        .custom => |c| {
            if (!std.mem.eql(u8, c.namespace, "vulcan.gpu") or !std.mem.eql(u8, c.key, key)) continue;
            return switch (c.value) {
                .int => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else null,
                else => null,
            };
        },
        else => {},
    };
    return null;
}

fn tagged(func: *const Function, value: Value, key: []const u8) bool {
    var it = func.attributesOf(.{ .value = value });
    while (it.next()) |a| switch (a) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, key)) return true,
        else => {},
    };
    return false;
}

fn index(value: Value) usize {
    return @backingInt(value);
}

/// Compile a SPIR-V entry point to an AGX program. `layout` describes the vertex buffer a
/// vertex shader reads. `color_format` and `blend` shape the fragment output.
pub fn compile(
    gpa: std.mem.Allocator,
    code: []const u8,
    stage: api.Stage,
    layout: api.VertexLayout,
    color_format: api.ColorFormat,
    blend: api.BlendState,
) Error!Program {
    try validateInterface(code, stage);
    var func = frontend.parse(gpa, code) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Unsupported;
    defer func.deinit();
    flatten.run(&func) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Unsupported;
    const block: F.Block = @fromBackingInt(@intCast(0));
    switch (func.terminator(block) orelse return error.Unsupported) {
        .ret => {},
        else => return error.Unsupported,
    }
    var lowering = try Lowering.init(gpa, &func, block, stage, layout, color_format, blend);
    defer lowering.deinit();
    return lowering.run();
}

const Lowering = struct {
    gpa: std.mem.Allocator,
    func: *const Function,
    block: F.Block,
    insts: []const Inst,
    stage: api.Stage,
    layout: api.VertexLayout,
    color_format: api.ColorFormat,
    blend: api.BlendState,
    gradients: [64]u32 = undefined,
    gradient_count: usize = 0,
    live: regalloc.Liveness,
    /// Values dropped from the pool. A use of one re-creates it.
    remat: []bool,
    // State rebuilt by every attempt.
    regs: []?u32,
    pointers: []?Pointer,
    constants: []?u32,
    recipes: []?Remat,
    expiry: regalloc.Expiry,
    pool: regalloc.Pool = .{},
    p: Program = .{},
    position: usize = 0,
    temps: [max_temps]struct { value: Value, reg: u32 } = undefined,
    temp_count: usize = 0,
    outputs: [36]?Value = @splat(null),
    /// A re-creatable value whose last use is more than this many instructions after its
    /// definition is not given a register.
    span_limit: ?usize = null,

    fn init(
        gpa: std.mem.Allocator,
        func: *const Function,
        block: F.Block,
        stage: api.Stage,
        layout: api.VertexLayout,
        color_format: api.ColorFormat,
        blend: api.BlendState,
    ) Error!Lowering {
        const insts = func.blockInsts(block);
        const count = func.valueCount();
        var self: Lowering = .{
            .gpa = gpa,
            .func = func,
            .block = block,
            .insts = insts,
            .stage = stage,
            .layout = layout,
            .color_format = color_format,
            .blend = blend,
            .live = undefined,
            .remat = undefined,
            .regs = undefined,
            .pointers = undefined,
            .constants = undefined,
            .recipes = undefined,
            .expiry = undefined,
        };
        var attrs = func.attributesOf(.func);
        while (attrs.next()) |attribute| switch (attribute) {
            .custom => |a| if (std.mem.eql(u8, a.namespace, "vulcan.gpu") and std.mem.eql(u8, a.key, "grad_slot")) {
                if (self.gradient_count == self.gradients.len) return error.Unsupported;
                self.gradients[self.gradient_count] = switch (a.value) {
                    .int => |n| @intCast(n),
                    else => return error.Unsupported,
                };
                self.gradient_count += 1;
            },
            else => {},
        };
        // A varying that feeds a derivative is read again after the last instruction.
        var held: std.ArrayList(Value) = .empty;
        defer held.deinit(gpa);
        for (func.blockParams(block)) |param| if (attr(func, param, "attr")) |slot| {
            for (self.gradients[0..self.gradient_count]) |g| if (g >> 1 == slot) try held.append(gpa, param);
        };
        self.live = try regalloc.analyze(gpa, func, insts, held.items);
        errdefer self.live.deinit(gpa);
        self.remat = try gpa.alloc(bool, count);
        errdefer gpa.free(self.remat);
        @memset(self.remat, false);
        self.regs = try gpa.alloc(?u32, count);
        errdefer gpa.free(self.regs);
        self.pointers = try gpa.alloc(?Pointer, count);
        errdefer gpa.free(self.pointers);
        self.constants = try gpa.alloc(?u32, count);
        errdefer gpa.free(self.constants);
        self.recipes = try gpa.alloc(?Remat, count);
        errdefer gpa.free(self.recipes);
        self.expiry = try regalloc.Expiry.init(gpa, insts.len, count);
        return self;
    }

    fn deinit(self: *Lowering) void {
        self.live.deinit(self.gpa);
        self.expiry.deinit(self.gpa);
        self.gpa.free(self.remat);
        self.gpa.free(self.regs);
        self.gpa.free(self.pointers);
        self.gpa.free(self.constants);
        self.gpa.free(self.recipes);
    }

    /// Lower the shader. A pool overflow drops the values with the farthest next use from
    /// the pool and lowers again, so a shader fails only when nothing re-creatable is left.
    fn run(self: *Lowering) Error!Program {
        var attempts: usize = 0;
        while (attempts <= self.regs.len) : (attempts += 1) {
            self.reset();
            self.lower() catch |e| switch (e) {
                error.OutOfRegisters => {
                    if (self.span_limit == null) self.span_limit = remat_span else try self.relieve();
                    continue;
                },
                else => |other| return other,
            };
            return self.p;
        }
        return error.Unsupported;
    }

    fn reset(self: *Lowering) void {
        @memset(self.regs, null);
        @memset(self.pointers, null);
        @memset(self.constants, null);
        @memset(self.recipes, null);
        self.expiry.reset();
        self.pool = .{};
        self.p = .{};
        self.position = 0;
        self.temp_count = 0;
        self.outputs = @splat(null);
    }

    fn relieve(self: *Lowering) Error!void {
        var candidates: std.ArrayList(Value) = .empty;
        defer candidates.deinit(self.gpa);
        for (self.regs, 0..) |reg, i| {
            if (reg == null or self.recipes[i] == null or self.remat[i]) continue;
            try candidates.append(self.gpa, @fromBackingInt(@intCast(i)));
        }
        var picked: [victims_per_retry]regalloc.Victim = undefined;
        const count = regalloc.pickVictims(&self.live, candidates.items, self.position, &picked);
        if (count == 0) return error.Unsupported;
        for (picked[0..count]) |victim| self.remat[index(victim.value)] = true;
    }

    fn exceedsSpan(self: *const Lowering, value: Value) bool {
        const limit = self.span_limit orelse return false;
        return self.live.last[index(value)] > self.position + 1 + limit;
    }

    /// Give `value` a pool register until its last use.
    fn defineReg(self: *Lowering, value: Value) LowerError!u32 {
        const reg = try self.pool.alloc(regalloc.tagOf(value));
        self.regs[index(value)] = reg;
        self.expiry.schedule(value, @max(self.live.last[index(value)], self.position + 1));
        return reg;
    }

    fn regOf(self: *Lowering, value: Value) LowerError!u32 {
        if (self.remat[index(value)]) return self.materialize(value);
        const reg = self.regs[index(value)] orelse return error.Unsupported;
        std.debug.assert(self.pool.owner[reg] == regalloc.tagOf(value) or reg < encode.first_free_register);
        return reg;
    }

    /// Emit the code that creates `value` in a scratch register, valid to the end of the
    /// current instruction.
    fn materialize(self: *Lowering, value: Value) LowerError!u32 {
        for (self.temps[0..self.temp_count]) |temp| if (temp.value == value) return temp.reg;
        if (self.temp_count == self.temps.len) return error.Unsupported;
        const recipe = self.recipes[index(value)] orelse return error.Unsupported;
        const reg = try self.pool.alloc(regalloc.tagOf(value));
        try self.emitRecipe(reg, recipe);
        self.temps[self.temp_count] = .{ .value = value, .reg = reg };
        self.temp_count += 1;
        return reg;
    }

    fn releaseTemps(self: *Lowering) void {
        for (self.temps[0..self.temp_count]) |temp| self.pool.release(temp.reg);
        self.temp_count = 0;
    }

    fn emitRecipe(self: *Lowering, dst: u32, recipe: Remat) Error!void {
        switch (recipe) {
            .immediate => |bits| try self.p.mov(dst, bits),
            .uniform => |u| try self.p.uniformLoad(dst, u.binding, u.byte_offset, null),
            .local => |reg| {
                try self.p.mov(4, 0);
                try self.p.binary(0x2a, dst, reg, 4, false);
            },
        }
    }

    /// How `result` of `op` could be re-created. Null when the value needs another register
    /// or has no cheap form.
    fn recipeOf(self: *Lowering, op: F.Opcode, result: Value) Error!?Remat {
        const func = self.func;
        switch (op) {
            .fconst => |f| {
                switch (func.types.type_kind(func.valueType(result))) {
                    .float => |kind| if (kind != .f32) return error.Unsupported,
                    else => return error.Unsupported,
                }
                return .{ .immediate = @bitCast(@as(f32, @floatCast(f))) };
            },
            .iconst => |n| return .{ .immediate = @truncate(@as(u64, @bitCast(n))) },
            .load => |load| {
                if (load.mask != null or load.@"volatile") return error.Unsupported;
                const pointer = self.pointers[index(load.ptr)] orelse return error.Unsupported;
                switch (pointer.kind) {
                    .uniform => return if (pointer.dynamic == null) .{ .uniform = .{ .binding = pointer.binding, .byte_offset = pointer.offset } } else null,
                    .local => {
                        if (pointer.offset >= 16 or pointer.offset % 4 != 0) return error.Unsupported;
                        return .{ .local = pointer.local_reg + pointer.offset / 4 };
                    },
                    .sampler => return error.Unsupported,
                    .gradient => return null,
                }
            },
            else => return null,
        }
    }

    fn lower(self: *Lowering) LowerError!void {
        const func = self.func;
        const stage = self.stage;
        const p = &self.p;
        if (stage == .vertex) {
            if (self.layout.stride % 4 != 0) return error.Unsupported;
            try p.mov(0, 0);
            try p.mov(1, 0);
            try p.mov(3, self.layout.stride / 4);
        }
        for (func.blockParams(self.block)) |param| {
            if (self.live.last[index(param)] == 0) continue;
            if (gpu.attrs.builtinOf(func, param)) |bi| {
                if (bi == .frag_coord) {
                    const component = attr(func, param, "bicomp") orelse 0;
                    if (stage != .fragment or component > 1) return error.Unsupported;
                    const dst = try self.defineReg(param);
                    try p.fragmentCoordinate(dst, component);
                    continue;
                }
                self.regs[index(param)] = switch (bi) {
                    .vertex_index => 5,
                    .instance_index => 6,
                    else => return error.Unsupported,
                };
                continue;
            }
            if (func.types.type_kind(func.valueType(param)) == .ptr) {
                if (tagged(func, param, "sampler_fn") or tagged(func, param, "math_fn")) continue;
                if (tagged(func, param, "grad_buf")) {
                    self.pointers[index(param)] = .{ .binding = 0, .kind = .gradient };
                    continue;
                }
                const binding = attr(func, param, "binding") orelse return error.Unsupported;
                if (binding >= 8) return error.Unsupported;
                self.pointers[index(param)] = .{ .binding = binding, .kind = if (tagged(func, param, "sampler_desc")) .sampler else .uniform };
                continue;
            }
            const slot = attr(func, param, "attr") orelse return error.Unsupported;
            if (slot < 0x80 or slot >= 0x100 or slot % 4 != 0) return error.Unsupported;
            if (p.input_count == p.inputs.len) return error.Unsupported;
            const next = try self.defineReg(param);
            switch (func.types.type_kind(func.valueType(param))) {
                .float => |f| if (f != .f32) return error.Unsupported,
                else => return error.Unsupported,
            }
            if (stage == .vertex) {
                const loc = (slot - 0x80) / 16;
                const component = (slot % 16) / 4;
                var offset: ?u32 = null;
                for (self.layout.attributes) |a| if (a.location == loc) {
                    const count: u32 = switch (a.format) {
                        .r32_float => 1,
                        .r32g32_float => 2,
                        .r32g32b32_float => 3,
                        .r32g32b32a32_float => 4,
                        .unsupported => return error.Unsupported,
                    };
                    if (a.offset % 4 != 0 or @as(u64, a.offset) + count * 4 > self.layout.stride) return error.InvalidArgument;
                    if (component < count) offset = a.offset + component * 4;
                };
                if (offset) |o| try p.fetch(next, o) else try p.mov(next, @bitCast(@as(f32, if (component == 3) 1 else 0)));
            } else {
                p.inputs[p.input_count] = (slot - 0x80) / 4;
                p.input_count += 1;
                try p.interpolate(next, p.input_count);
            }
        }
        for (self.insts, 0..) |inst, position| {
            self.position = position;
            var e = self.expiry.first(position);
            while (e) |v| : (e = self.expiry.following(v)) {
                if (self.regs[v]) |reg| {
                    self.pool.release(reg);
                    self.regs[v] = null;
                }
            }
            try self.lowerInst(inst);
            self.releaseTemps();
        }
        self.position = self.insts.len;
        try self.finish();
        try p.emit(0x88, 2);
        // Trap footer as emitted by the AGX compiler.
        for (0..8) |_| try p.emit(0x08, 2);
        p.registers = self.pool.high * 2;
    }

    fn finish(self: *Lowering) LowerError!void {
        const p = &self.p;
        if (self.stage == .vertex) {
            for (self.outputs[0..4]) |o| if (o == null) return error.Unsupported;
            for (self.outputs[4..], 0..) |o, i| if (o != null) {
                p.outputs[i] = 4 + p.varying_count;
                p.varying_count += 1;
            };
            var remaining: u32 = 4 + p.varying_count;
            for (self.outputs, 0..) |o, i| if (o) |value| {
                remaining -= 1;
                const reg = try self.regOf(value);
                try p.storeVarying(reg, if (i < 4) @intCast(i) else p.outputs[i - 4].?, remaining == 0);
                self.releaseTemps();
            };
        } else {
            // Gather color in r0..r3, away from all allocated SSA registers.
            var channels: [4]u32 = undefined;
            for (0..4) |i| {
                const channel = if (self.color_format == .bgra8_unorm and (i == 0 or i == 2)) 2 - i else i;
                channels[i] = try self.regOf(self.outputs[channel] orelse return error.Unsupported);
            }
            try p.mov(4, 0);
            for (channels, 0..) |reg, i| try p.binary(0x2a, @intCast(i), reg, 4, false);
            self.releaseTemps();
            if (self.blend.enable or !std.mem.eql(bool, &self.blend.write_mask, &.{ true, true, true, true })) {
                try p.blendColor(self.blend, self.color_format);
                self.pool.high = @max(self.pool.high, 16);
            }
            try p.emit(0x00000c48, 4); // wait_pix 12
            try p.emit(0x0300fcf004000109, 8);
        }
    }

    fn lowerInst(self: *Lowering, inst: Inst) LowerError!void {
        const func = self.func;
        const p = &self.p;
        const op = func.opcode(inst);
        if (op == .store) {
            const s = op.store;
            if (s.mask != null or s.@"volatile") return error.Unsupported;
            switch (func.types.type_kind(func.valueType(s.value))) {
                .float => |f| if (f != .f32) return error.Unsupported,
                else => return error.Unsupported,
            }
            const slot = attr(func, s.ptr, if (self.stage == .vertex) "out_attr" else "color_out") orelse return error.Unsupported;
            const out: u32 = if (self.stage == .vertex) blk: {
                if (slot >= 0x70 and slot < 0x80) break :blk (slot - 0x70) / 4;
                if (slot >= 0x80 and slot < 0x100) break :blk 4 + (slot - 0x80) / 4;
                return error.Unsupported;
            } else if (slot < 4) slot else return error.Unsupported;
            self.outputs[out] = s.value;
            return;
        }
        if (op == .call_indirect) return self.lowerCall(inst, op.call_indirect);
        const result = func.instResult(inst) orelse return error.Unsupported;
        if (attr(func, result, "out_attr") != null or attr(func, result, "color_out") != null) return;
        if (func.types.type_kind(func.valueType(result)) == .ptr) {
            self.pointers[index(result)] = try self.lowerPointer(op, result);
            return;
        }
        const recipe = try self.recipeOf(op, result);
        self.recipes[index(result)] = recipe;
        if (op == .iconst) self.constants[index(result)] = recipe.?.immediate;
        if (recipe != null and (self.remat[index(result)] or self.exceedsSpan(result))) {
            self.remat[index(result)] = true;
            return;
        }
        const dst = try self.defineReg(result);
        if (recipe) |r| return self.emitRecipe(dst, r);
        switch (op) {
            .load => |load| {
                const pointer = self.pointers[index(load.ptr)] orelse return error.Unsupported;
                switch (pointer.kind) {
                    .uniform => try p.uniformLoad(dst, pointer.binding, pointer.offset, pointer.dynamic),
                    .gradient => {
                        if (pointer.offset % 4 != 0 or pointer.offset / 4 >= self.gradient_count) return error.Unsupported;
                        const gradient = self.gradients[pointer.offset / 4];
                        var input: ?u32 = null;
                        for (func.blockParams(self.block)) |param| if (attr(func, param, "attr") == gradient >> 1) {
                            input = try self.regOf(param);
                        };
                        try p.unary(if (gradient & 1 == 0) 4 else 6, dst, input orelse return error.Unsupported);
                    },
                    .local, .sampler => unreachable,
                }
            },
            .unary => |u| {
                const src = try self.regOf(u.value);
                switch (u.op) {
                    .reinterpret => {
                        try p.mov(2, 1);
                        try p.mov(4, 0);
                        try p.imad(dst, src, 2, 4);
                    },
                    .sqrt => {
                        try p.unary(9, 2, src);
                        try p.binary(0x1a, dst, src, 2, false);
                        try p.mov(4, 0);
                        try p.cmpsel(true, 0, dst, src, 4, 4, dst);
                    },
                    .floor => try p.unary(0, dst, src),
                    .ceil => try p.unary(16, dst, src),
                    .trunc => try p.unary(32, dst, src),
                    .nearest => try p.unary(48, dst, src),
                }
            },
            .convert => |c| {
                const src = try self.regOf(c.value);
                const from = func.types.type_kind(func.valueType(c.value));
                const to = func.types.type_kind(func.valueType(result));
                if (from == .float and to == .int and to.int.bits == 32) {
                    try p.convert(dst, src, if (to.int.signedness == .signed) 9 else 8, false);
                } else if (from == .int and from.int.bits == 32 and to == .float) {
                    try p.convert(dst, src, if (from.int.signedness == .signed) 11 else 10, false);
                } else if (from == .int and to == .int and from.int.bits == 32 and to.int.bits == 32) {
                    try p.mov(2, 1);
                    try p.mov(4, 0);
                    try p.imad(dst, src, 2, 4);
                } else return error.Unsupported;
            },
            .icmp => |c| {
                const a = try self.regOf(c.lhs);
                const b = try self.regOf(c.rhs);
                try p.mov(2, 1);
                try p.mov(4, 0);
                const float = func.types.type_kind(func.valueType(c.lhs)) == .float;
                var inverted = c.op == .ne;
                const condition: u32 = if (float) switch (c.op) {
                    .eq, .ne => 0,
                    .lt => 1,
                    .gt => 2,
                    .ge => 5,
                    .le => 6,
                } else blk: {
                    const signed = switch (func.types.type_kind(func.valueType(c.lhs))) {
                        .int => |i| i.signedness == .signed,
                        else => false,
                    };
                    const base: u32 = switch (c.op) {
                        .eq, .ne => 0,
                        .lt, .ge => 1,
                        .gt, .le => 2,
                    };
                    inverted = c.op == .ne or c.op == .ge or c.op == .le;
                    break :blk base + if (signed) @as(u32, 4) else 0;
                };
                try p.cmpsel(float, condition, dst, a, b, if (inverted) 4 else 2, if (inverted) 2 else 4);
            },
            .select => |s| {
                const condition = try self.regOf(s.cond);
                const yes = try self.regOf(s.then);
                const no = try self.regOf(s.@"else");
                try p.mov(4, 0);
                try p.cmpsel(false, 0, dst, condition, 4, no, yes);
            },
            .arith => |a| try self.lowerArith(a, result, dst),
            else => return error.Unsupported,
        }
    }

    fn lowerArith(self: *Lowering, a: anytype, result: Value, dst: u32) LowerError!void {
        const func = self.func;
        const p = &self.p;
        if (func.types.type_kind(func.valueType(result)) == .int) {
            const lhs = try self.regOf(a.lhs);
            const rhs = try self.regOf(a.rhs);
            try p.mov(2, 1);
            try p.mov(4, 0);
            switch (a.op) {
                .add => try p.imad(dst, lhs, 2, rhs),
                .mul => try p.imad(dst, lhs, rhs, 4),
                .sub => {
                    try p.mov(2, 0xffffffff);
                    try p.imad(dst, rhs, 2, lhs);
                },
                .shl => {
                    const shift = self.constants[index(a.rhs)] orelse return error.Unsupported;
                    if (shift >= 32) return error.Unsupported;
                    try p.mov(2, @as(u32, 1) << @intCast(shift));
                    try p.imad(dst, lhs, 2, 4);
                },
                .shr => try p.shiftRight(dst, lhs, self.constants[index(a.rhs)] orelse return error.Unsupported),
                else => return error.Unsupported,
            }
            if (self.constants[index(a.lhs)]) |left| if (self.constants[index(a.rhs)]) |right| {
                self.constants[index(result)] = switch (a.op) {
                    .add => left +% right,
                    .sub => left -% right,
                    .mul => left *% right,
                    else => null,
                };
            };
            return;
        }
        switch (func.types.type_kind(func.valueType(result))) {
            .float => |f| if (f != .f32) return error.Unsupported,
            else => return error.Unsupported,
        }
        const lhs = try self.regOf(a.lhs);
        const rhs = try self.regOf(a.rhs);
        switch (a.op) {
            .add, .sub => try p.binary(0x2a, dst, lhs, rhs, a.op == .sub),
            .mul => try p.binary(0x1a, dst, lhs, rhs, false),
            .div => {
                try p.unary(8, 2, rhs);
                try p.binary(0x1a, dst, lhs, 2, false);
            },
            else => return error.Unsupported,
        }
    }

    /// The pointer a pointer-typed result stands for. A pointer with a run-time index also
    /// takes a register for that index.
    fn lowerPointer(self: *Lowering, op: F.Opcode, result: Value) LowerError!Pointer {
        const p = &self.p;
        switch (op) {
            .alloca => {
                // A texture result stays resident in four adjacent registers for the whole
                // shader, so its scalar loads can read it at any later point.
                const base = try self.pool.allocRun(4, regalloc.texture_tag);
                return .{ .kind = .local, .binding = 0, .local_reg = base };
            },
            .arith => |a| {
                if (a.op != .add) return error.Unsupported;
                const base = self.pointers[index(a.lhs)] orelse return error.Unsupported;
                var ptr = base;
                if (self.constants[index(a.rhs)]) |offset| {
                    ptr.offset = std.math.add(u32, base.offset, offset) catch return error.Unsupported;
                } else {
                    if (base.kind != .uniform) return error.Unsupported;
                    const rhs = try self.regOf(a.rhs);
                    const dst = try self.defineReg(result);
                    try p.mov(2, 1);
                    try p.mov(4, 0);
                    try p.imad(dst, rhs, 2, base.dynamic orelse 4);
                    ptr.dynamic = dst;
                }
                if (base.dynamic != null and ptr.dynamic == base.dynamic) {
                    const dst = try self.defineReg(result);
                    try p.mov(2, 1);
                    try p.mov(4, 0);
                    try p.imad(dst, base.dynamic.?, 2, 4);
                    ptr.dynamic = dst;
                }
                return ptr;
            },
            .arith_imm => |a| {
                if (a.op != .add or a.imm < 0 or a.imm > std.math.maxInt(u32)) return error.Unsupported;
                const base = self.pointers[index(a.lhs)] orelse return error.Unsupported;
                var ptr = base;
                ptr.offset = std.math.add(u32, base.offset, @intCast(a.imm)) catch return error.Unsupported;
                if (base.dynamic) |offset| {
                    const dst = try self.defineReg(result);
                    try p.mov(2, 1);
                    try p.mov(4, 0);
                    try p.imad(dst, offset, 2, 4);
                    ptr.dynamic = dst;
                }
                return ptr;
            },
            else => return error.Unsupported,
        }
    }

    fn lowerCall(self: *Lowering, inst: Inst, call: anytype) LowerError!void {
        const func = self.func;
        const p = &self.p;
        if (tagged(func, call.target, "math_fn")) {
            const args = func.valueList(call.args);
            if (args.len != 3) return error.Unsupported;
            const operation = self.constants[index(args[0])] orelse return error.Unsupported;
            const result = func.instResult(inst) orelse return error.Unsupported;
            const dst = try self.defineReg(result);
            const a = try self.regOf(args[1]);
            const b = try self.regOf(args[2]);
            switch (operation) {
                0 => {
                    try p.unary(12, 2, a);
                    try p.binary(0x1a, 2, 2, b, false);
                    try p.unary(13, dst, 2);
                },
                1 => {
                    try p.mov(4, @bitCast(@as(f32, 1.4426950408889634)));
                    try p.binary(0x1a, 2, a, 4, false);
                    try p.unary(13, dst, 2);
                },
                2 => {
                    try p.unary(12, 2, a);
                    try p.mov(4, @bitCast(@as(f32, 0.6931471805599453)));
                    try p.binary(0x1a, dst, 2, 4, false);
                },
                3 => try p.unary(13, dst, a),
                4 => try p.unary(12, dst, a),
                5, 6 => {
                    try p.mov(4, @bitCast(@as(f32, 0.15915494309189535)));
                    try p.binary(0x1a, 2, a, 4, false);
                    if (operation == 6) {
                        try p.mov(4, @bitCast(@as(f32, 0.25)));
                        try p.binary(0x2a, 2, 2, 4, false);
                    }
                    try p.unary(0, 3, 2);
                    try p.binary(0x2a, 2, 2, 3, true);
                    try p.mov(4, @bitCast(@as(f32, 4)));
                    try p.binary(0x1a, 2, 2, 4, false);
                    try p.unary(10, 3, 2);
                    try p.unary(14, 2, 3);
                    try p.binary(0x1a, dst, 2, 3, false);
                },
                else => return error.Unsupported,
            }
            return;
        }
        if (!tagged(func, call.target, "sampler_fn") or self.stage != .fragment) return error.Unsupported;
        const args = func.valueList(call.args);
        if (args.len != 5) return error.Unsupported;
        const descriptor = self.pointers[index(args[0])] orelse return error.Unsupported;
        const out = self.pointers[index(args[4])] orelse return error.Unsupported;
        if (descriptor.kind != .sampler or out.kind != .local) return error.Unsupported;
        const u = try self.regOf(args[1]);
        const v = try self.regOf(args[2]);
        const definition = func.definingInst(args[3]);
        const automatic = if (definition) |def| switch (func.opcode(def)) {
            .fconst => |f| f < -1.0e20,
            else => false,
        } else false;
        const constant: ?f64 = if (definition) |def| switch (func.opcode(def)) {
            .fconst => |f| f,
            else => null,
        } else null;
        const lod: u32 = if (!automatic and constant == null) try self.regOf(args[3]) else 0;
        try p.mov(4, 0);
        try p.binary(0x2a, 0, u, 4, false);
        try p.binary(0x2a, 1, v, 4, false);
        if (!automatic) {
            if (constant) |f| try p.mov(2, @as(u16, @bitCast(@as(f16, @floatCast(f))))) else try p.floatToHalf(2, lod);
        }
        const R: u64 = out.local_reg * 2;
        const D: u64 = if (automatic) 0 else 4;
        const extend: u32 = @intCast(((R >> 6) << 8) | ((D >> 6) << 12));
        const raw = @as(u64, 0x31) | (1 << 8) | ((R & 63) << 9) |
            (@as(u64, @intFromBool(extend != 0)) << 15) | ((D & 63) << 24) |
            (@as(u64, descriptor.binding) << 32) | (2 << 40) | (12 << 43) |
            (15 << 48) | (@as(u64, if (automatic) @as(u32, 0) else 6) << 52) |
            (@as(u64, descriptor.binding + 1) << 56);
        try p.emit(raw, 8);
        if (extend != 0) try p.emit(extend, 4);
        try p.emit(0x38, 2);
        p.texture_mask |= @as(u8, 1) << @intCast(descriptor.binding);
    }
};

fn validateInterface(code: []const u8, stage: api.Stage) Error!void {
    const op = spirv.opcodes;
    if (code.len < 20 or code.len % 4 != 0 or std.mem.readInt(u32, code[0..4], .little) != 0x07230203)
        return error.InvalidArgument;
    var offset: usize = 20;
    var entries: u32 = 0;
    while (offset < code.len) {
        const header = std.mem.readInt(u32, code[offset..][0..4], .little);
        const bytes = @as(usize, header >> 16) * 4;
        if (bytes == 0 or bytes > code.len - offset) return error.InvalidArgument;
        const instruction = code[offset..][0..bytes];
        const opcode = header & 0xffff;
        if (opcode == op.EntryPoint) {
            if (bytes < 16) return error.InvalidArgument;
            const model = std.mem.readInt(u32, instruction[4..8], .little);
            if (model != @as(u32, if (stage == .vertex) 0 else 4)) return error.Unsupported;
            entries += 1;
        } else if (opcode == op.Decorate or opcode == op.MemberDecorate) {
            const position: usize = if (opcode == op.Decorate) 8 else 12;
            if (bytes < position + 4) return error.InvalidArgument;
            const decoration = std.mem.readInt(u32, instruction[position..][0..4], .little);
            // The shared IR does not retain interpolation qualifiers. Reject
            // NoPerspective, Flat, Patch, Centroid and Sample before lowering.
            if (decoration >= 13 and decoration <= 17) return error.Unsupported;
        } else if (opcode == op.ExecutionMode) {
            if (bytes < 12) return error.InvalidArgument;
            if (std.mem.readInt(u32, instruction[8..12], .little) != 7) return error.Unsupported;
        }
        offset += bytes;
    }
    if (entries != 1) return error.Unsupported;
}
