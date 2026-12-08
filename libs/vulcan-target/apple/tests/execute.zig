//! AGX hardware execution. The compile tests check the structure of the generated code.
//! This file compiles shaders with the Apple backend, draws with them on a real AGX GPU
//! through asahi.zig, reads the pixels back and checks them. Every test skips when no
//! Apple GPU answers or the GPU is not a G13.

const std = @import("std");
const glsl = @import("vulcan-glsl");
const apple = @import("vulcan-target").apple;
const asahi = @import("asahi");
const render = asahi.render;

const page = asahi.PAGE;
const size: u32 = 64;
const target_bytes = size * size * 4;
const resource_base: u64 = 0x2_0000_0000;
const vertex_base: u64 = resource_base + 0x10_0000;
const infra_count = 18;

const Gpu = struct {
    dev: asahi.Device,
    vm_id: u32,
    queue_id: u32,

    fn open() !Gpu {
        var dev = asahi.Device.open(std.testing.io) catch |err| switch (err) {
            error.NoDevice, error.OpenFailed => return error.SkipZigTest,
            else => return err,
        };
        errdefer dev.deinit();
        const info = try dev.getParams();
        if (info.gpu_generation != 13) return error.SkipZigTest;
        const vm_id = try dev.vmCreate(info);
        errdefer dev.vmDestroy(vm_id);
        const queue_id = try dev.queueCreate(vm_id, asahi.uapi.PRIORITY_MEDIUM, asahi.USC_EXEC_BASE);
        return .{ .dev = dev, .vm_id = vm_id, .queue_id = queue_id };
    }

    fn deinit(self: *Gpu) void {
        self.dev.queueDestroy(self.queue_id);
        self.dev.vmDestroy(self.vm_id);
        self.dev.deinit();
    }
};

const Draw = struct {
    vertex_source: []const u8,
    fragment_source: []const u8,
    layout: apple.VertexLayout,
    vertices: []const f32,
    format: apple.ColorFormat = .rgba8_unorm,
    blend: apple.BlendState = .{},
    clear: [4]f32,
};

fn put(buf: []u8, offset: usize, value: u32) void {
    std.mem.writeInt(u32, buf[offset..][0..4], value, .little);
}

fn get(buf: []const u8, offset: usize) u32 {
    return std.mem.readInt(u32, buf[offset..][0..4], .little);
}

fn compileStage(gpa: std.mem.Allocator, source: []const u8, stage: apple.Stage, draw: Draw) !apple.Program {
    const words = try glsl.compileShaderToSpirv(gpa, source, if (stage == .vertex) .vertex else .fragment);
    defer gpa.free(words);
    const blend: apple.BlendState = if (stage == .fragment) draw.blend else .{};
    return apple.compile(gpa, std.mem.sliceAsBytes(words), stage, draw.layout, draw.format, blend);
}

/// One CF binding per fragment input, as the Prism driver links them.
fn bindings(out: []u8, vertex: *const apple.Program, fragment: *const apple.Program) u32 {
    if (fragment.input_count == 0) return 0;
    put(out, 0, (1 + vertex.varying_count) | ((1 + fragment.input_count) << 8));
    put(out, 4, 3 << 2);
    for (fragment.inputs[0..fragment.input_count], 0..) |slot, i| {
        const uvs = vertex.outputs[slot].?;
        put(out, 8 + i * 4, (7 << 2) | ((uvs - 3) << 8) | (@as(u32, @intCast(i + 1)) << 16));
    }
    return fragment.input_count + 1;
}

/// Clear a 64 by 64 target, draw one triangle and return the target bytes.
fn run(gpa: std.mem.Allocator, gpu: *Gpu, draw: Draw) ![target_bytes]u8 {
    var vertex = try compileStage(gpa, draw.vertex_source, .vertex, draw);
    var fragment = try compileStage(gpa, draw.fragment_source, .fragment, draw);
    const stride = draw.layout.stride;
    const vertex_count: u32 = @intCast(std.mem.sliceAsBytes(draw.vertices).len / stride);
    std.debug.assert(vertex_count == 3);

    var bos: [infra_count]asahi.Bo = undefined;
    var allocated: usize = 0;
    defer for (bos[0..allocated]) |bo| gpu.dev.freeBo(gpu.vm_id, bo);
    for (&bos, 0..) |*bo, i| {
        const code_len: usize = if (i == 0) vertex.len else if (i == 1) fragment.len else 0;
        const bytes = @max(page, std.mem.alignForward(usize, code_len, page));
        const va = asahi.USC_EXEC_BASE + if (i == 0) @as(u64, 0x0100_0000) else if (i == 1) @as(u64, 0x0200_0000) else @as(u64, i + 1) * page;
        bo.* = try gpu.dev.allocBo(gpu.vm_id, bytes, va);
        allocated += 1;
        @memset(bo.cpu, 0);
    }
    const vs_code, const fs_code, const eot_code = .{ bos[0], bos[1], bos[2] };
    const vs_usc, const fs_usc, const bg_usc, const eot_usc = .{ bos[3], bos[4], bos[5], bos[6] };
    const vdm, const ppp, const pbe, const cf = .{ bos[7], bos[8], bos[9], bos[10] };
    const bg_code, const init_ppp, const scissor, const dbias = .{ bos[11], bos[12], bos[13], bos[14] };
    const viewport, const sampler, const dummy_uniform = .{ bos[15], bos[16], bos[17] };

    const target = try gpu.dev.allocBo(gpu.vm_id, target_bytes, resource_base);
    defer gpu.dev.freeBo(gpu.vm_id, target);
    const vertex_buffer = try gpu.dev.allocBo(gpu.vm_id, page, vertex_base);
    defer gpu.dev.freeBo(gpu.vm_id, vertex_buffer);
    @memset(target.cpu, 0);
    @memcpy(vertex_buffer.cpu[0..std.mem.sliceAsBytes(draw.vertices).len], std.mem.sliceAsBytes(draw.vertices));
    asahi.cleanToPoC(vertex_buffer.cpu);

    _ = render.buildEotShader(eot_code.cpu);
    const clear = if (draw.format == .bgra8_unorm)
        [4]f32{ draw.clear[2], draw.clear[1], draw.clear[0], draw.clear[3] }
    else
        draw.clear;
    _ = render.buildBgClearShaderColor(bg_code.cpu, clear);
    _ = render.buildBgUsc(bg_usc.cpu, @intCast(bg_code.gpu_va - asahi.USC_EXEC_BASE), 8);
    _ = render.buildEotUsc(eot_usc.cpu, @intCast(eot_code.gpu_va - asahi.USC_EXEC_BASE), 2, pbe.gpu_va);
    _ = render.buildPbe(pbe.cpu, target.gpu_va, size * 4, size, size);
    _ = render.buildTxfSampler(sampler.cpu);
    const init_len = render.buildInitPpp(init_ppp.cpu);
    _ = render.buildScissor(scissor.cpu, size, size);
    _ = render.buildDepthBias(dbias.cpu);
    const viewport_len = render.buildViewportScissorPpp(viewport.cpu, size, size);

    vertex.patchVertexBase(vertex_buffer.gpu_va);
    @memcpy(vs_code.cpu[0..vertex.len], vertex.bytes[0..vertex.len]);
    @memcpy(fs_code.cpu[0..fragment.len], fragment.bytes[0..fragment.len]);
    _ = render.buildVsUsc(vs_usc.cpu, @intCast(vs_code.gpu_va - asahi.USC_EXEC_BASE), vertex.registers, sampler.gpu_va);
    _ = render.buildFsUsc(fs_usc.cpu, @intCast(fs_code.gpu_va - asahi.USC_EXEC_BASE), fragment.registers, sampler.gpu_va, dummy_uniform.gpu_va);
    if (fragment.input_count != 0) fs_usc.cpu[21] |= 1;

    const cf_count = bindings(cf.cpu, &vertex, &fragment);
    const ppp_len = render.buildPpp(ppp.cpu, @intCast(fs_usc.gpu_va - asahi.USC_EXEC_BASE));
    const state = ppp.cpu[0..ppp_len];
    if (draw.blend.enable or !std.mem.allEqual(bool, &draw.blend.write_mask, true)) {
        put(state, 4, get(state, 4) | (1 << 29));
        put(state, 8, get(state, 8) | (1 << 29));
    }
    for ([_]usize{ 12, 16, 20, 24 }) |offset| put(state, offset, (7 << 24) | (1 << 21));
    put(state, 28, if (vertex.varying_count != 0) 1 << 16 else 0);
    put(state, 32, vertex.varying_count);
    put(state, 48, get(state, 48) | (cf_count << 16));
    put(state, 56, if (cf_count != 0) @intCast(cf.gpu_va - asahi.USC_EXEC_BASE) else 0);
    put(state, ppp_len - 4, 4 + vertex.varying_count);

    var one: [128]u8 = @splat(0);
    const n = render.buildVdmStream(&one, @intCast(vs_usc.gpu_va - asahi.USC_EXEC_BASE), ppp.gpu_va, @intCast(ppp_len / 4), init_ppp.gpu_va, @intCast(init_len / 4), viewport.gpu_va, @intCast(viewport_len / 4));
    put(&one, 24, (4 + vertex.varying_count) * 0x101);
    put(&one, n - 16, vertex_count);
    put(&one, n - 12, 1);
    put(&one, n - 8, 0);
    put(vdm.cpu, 0, (1 << 29) | (1 << 3));
    @memcpy(vdm.cpu[4..][0 .. n - 8], one[4 .. n - 4]);
    const stream_len = 4 + (n - 8);
    put(vdm.cpu, stream_len, 6 << 29);

    const bg = asahi.uapi.drm_asahi_bg_eot{ .usc = @as(u32, @intCast(bg_usc.gpu_va - asahi.USC_EXEC_BASE)) | 4, .rsrc_spec = render.buildCounts(0, true) };
    const eot = asahi.uapi.drm_asahi_bg_eot{ .usc = @as(u32, @intCast(eot_usc.gpu_va - asahi.USC_EXEC_BASE)) | 4, .rsrc_spec = render.buildCounts(1, false) };
    var command: [1024]u8 = @splat(0);
    const command_len = render.buildCmdbuf(&command, vdm.gpu_va, stream_len + 4, target.gpu_va, target.size, bg, eot, scissor.gpu_va, dbias.gpu_va, size, size);
    for (bos) |bo| asahi.cleanToPoC(bo.cpu);

    const sync = try gpu.dev.syncobjCreate(false);
    defer gpu.dev.syncobjDestroy(sync);
    const signals = [_]asahi.uapi.drm_asahi_sync{asahi.Device.binarySync(sync)};
    try gpu.dev.submit(gpu.queue_id, command[0..command_len], &.{}, &signals);
    try gpu.dev.syncobjWait(&.{sync}, 1_000_000_000);
    asahi.cleanInvalidateToPoC(target.cpu);

    var pixels: [target_bytes]u8 = undefined;
    @memcpy(&pixels, target.cpu[0..target_bytes]);
    return pixels;
}

fn pixel(pixels: *const [target_bytes]u8, x: u32, y: u32) [4]u8 {
    return pixels[(y * size + x) * 4 ..][0..4].*;
}

fn expectNear(expected: [4]u8, actual: [4]u8, tolerance: u8) !void {
    for (expected, actual) |e, a| {
        if (@abs(@as(i16, e) - @as(i16, a)) > tolerance) {
            std.debug.print("expected {any}, found {any}\n", .{ expected, actual });
            return error.TestExpectedEqual;
        }
    }
}

const position_layout: apple.VertexLayout = .{ .stride = 8, .attributes = &.{.{ .location = 0, .format = .r32g32_float, .offset = 0 }} };
const color_layout: apple.VertexLayout = .{ .stride = 20, .attributes = &.{
    .{ .location = 0, .format = .r32g32_float, .offset = 0 },
    .{ .location = 1, .format = .r32g32b32_float, .offset = 8 },
} };
const triangle = [_]f32{ -0.8, -0.8, 0.8, -0.8, 0, 0.8 };
const position_vertex = "attribute vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }";

test "a solid triangle covers its interior and leaves the clear color outside" {
    var gpu = try Gpu.open();
    defer gpu.deinit();
    const pixels = try run(std.testing.allocator, &gpu, .{
        .vertex_source = position_vertex,
        .fragment_source = "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }",
        .layout = position_layout,
        .vertices = &triangle,
        .clear = .{ 0, 0, 0.5, 1 },
    });
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0, 255 }, &pixel(&pixels, 32, 32));
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 128, 255 }, &pixel(&pixels, 0, 0));
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 128, 255 }, &pixel(&pixels, 63, 63));
}

test "a BGRA target stores the red channel in the third byte" {
    var gpu = try Gpu.open();
    defer gpu.deinit();
    const pixels = try run(std.testing.allocator, &gpu, .{
        .vertex_source = position_vertex,
        .fragment_source = "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }",
        .layout = position_layout,
        .vertices = &triangle,
        .format = .bgra8_unorm,
        .clear = .{ 0, 0, 0.5, 1 },
    });
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255, 255 }, &pixel(&pixels, 32, 32));
    try std.testing.expectEqualSlices(u8, &.{ 128, 0, 0, 255 }, &pixel(&pixels, 0, 0));
}

test "interpolated varyings blend the vertex colors across the triangle" {
    var gpu = try Gpu.open();
    defer gpu.deinit();
    const vertices = [_]f32{
        -0.8, -0.8, 1, 0, 0,
        0.8,  -0.8, 0, 1, 0,
        0,    0.8,  0, 0, 1,
    };
    const pixels = try run(std.testing.allocator, &gpu, .{
        .vertex_source = "attribute vec2 p;\nattribute vec3 c;\nvarying vec3 color;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); color = c; }",
        .fragment_source = "precision mediump float;\nvarying vec3 color;\nvoid main() { gl_FragColor = vec4(color, 1.0); }",
        .layout = color_layout,
        .vertices = &vertices,
        .clear = .{ 0, 0, 0, 1 },
    });
    try expectNear(.{ 64, 64, 128, 255 }, pixel(&pixels, 32, 32), 12);
    const left = pixel(&pixels, 25, 32);
    const right = pixel(&pixels, 38, 32);
    try std.testing.expect(left[0] > right[0] + 40);
    try std.testing.expect(right[1] > left[1] + 40);
}

test "alpha blending mixes the source with the cleared destination" {
    var gpu = try Gpu.open();
    defer gpu.deinit();
    const pixels = try run(std.testing.allocator, &gpu, .{
        .vertex_source = position_vertex,
        .fragment_source = "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 0.5); }",
        .layout = position_layout,
        .vertices = &triangle,
        .blend = .{ .enable = true, .src_color = .src_alpha, .dst_color = .one_minus_src_alpha, .src_alpha = .one, .dst_alpha = .one_minus_src_alpha },
        .clear = .{ 0, 0, 1, 1 },
    });
    try expectNear(.{ 128, 0, 128, 255 }, pixel(&pixels, 32, 32), 4);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255, 255 }, &pixel(&pixels, 0, 0));
}
