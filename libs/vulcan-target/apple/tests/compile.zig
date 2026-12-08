//! AGX compiler tests. Each recorded shader was compiled by the compiler that Prism
//! carried before it moved here, and the stream is the byte-exact result.

const std = @import("std");
const glsl = @import("vulcan-glsl");
const apple = @import("vulcan-target").apple;

const Job = struct {
    name: []const u8,
    stage: apple.Stage,
    layout: apple.VertexLayout = .{ .stride = 0, .attributes = &.{} },
    format: apple.ColorFormat = .rgba8_unorm,
    blend: apple.BlendState = .{},
};

const l2: apple.VertexLayout = .{ .stride = 8, .attributes = &.{.{ .location = 0, .format = .r32g32_float, .offset = 0 }} };
const l5: apple.VertexLayout = .{ .stride = 20, .attributes = &.{
    .{ .location = 0, .format = .r32g32_float, .offset = 0 },
    .{ .location = 1, .format = .r32g32b32_float, .offset = 8 },
} };
const l4: apple.VertexLayout = .{ .stride = 16, .attributes = &.{
    .{ .location = 0, .format = .r32g32_float, .offset = 0 },
    .{ .location = 1, .format = .r32g32_float, .offset = 8 },
} };
const gears: apple.VertexLayout = .{ .stride = 24, .attributes = &.{
    .{ .location = 0, .format = .r32g32b32_float, .offset = 0 },
    .{ .location = 1, .format = .r32g32b32_float, .offset = 12 },
} };

const jobs = [_]Job{
    .{ .name = "solid_vs", .stage = .vertex, .layout = l2 },
    .{ .name = "solid_fs", .stage = .fragment },
    .{ .name = "solid_fs_bgra", .stage = .fragment, .format = .bgra8_unorm },
    .{ .name = "gradient_vs", .stage = .vertex, .layout = l5 },
    .{ .name = "gradient_fs", .stage = .fragment },
    .{ .name = "uniform_vs", .stage = .vertex, .layout = l5 },
    .{ .name = "uniform_fs", .stage = .fragment },
    .{ .name = "tex_vs", .stage = .vertex, .layout = l4 },
    .{ .name = "tex_fs", .stage = .fragment },
    .{ .name = "lod_fs", .stage = .fragment },
    .{ .name = "coord_fs", .stage = .fragment },
    .{ .name = "blend_alpha_fs", .stage = .fragment, .blend = .{ .enable = true, .src_color = .src_alpha, .dst_color = .one_minus_src_alpha, .src_alpha = .one, .dst_alpha = .one_minus_src_alpha } },
    .{ .name = "blend_mask_fs", .stage = .fragment, .blend = .{ .write_mask = .{ false, false, false, true } } },
    .{ .name = "blend_minmax_fs", .stage = .fragment, .format = .bgra8_unorm, .blend = .{ .enable = true, .color_op = .max, .alpha_op = .min } },
    .{ .name = "blend_const_fs", .stage = .fragment, .blend = .{ .enable = true, .src_color = .constant_color, .dst_color = .one_minus_dst_alpha, .src_alpha = .src_alpha_saturate, .dst_alpha = .dst_color, .color_op = .reverse_subtract, .alpha_op = .subtract, .constant = .{ 0.25, 0.5, 0.75, 1 } } },
    .{ .name = "branch_fs", .stage = .fragment },
    .{ .name = "lights_fs", .stage = .fragment },
    .{ .name = "vkcube_fs", .stage = .fragment },
    .{ .name = "vkcube_vs", .stage = .vertex },
    .{ .name = "vkgears_vs", .stage = .vertex, .layout = gears },
    .{ .name = "vkgears_fs", .stage = .fragment, .layout = gears },
};

/// The recorded layout: the length, register count and interface tables, then the bytes.
fn serialize(gpa: std.mem.Allocator, program: *const apple.Program) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(gpa);
    const fields = [_]u32{ @intCast(program.len), program.registers, program.input_count };
    for (fields) |v| try appendWord(gpa, &list, v);
    for (program.inputs) |v| try appendWord(gpa, &list, v);
    for (program.outputs) |o| try appendWord(gpa, &list, o orelse 0xffffffff);
    try appendWord(gpa, &list, program.varying_count);
    try appendWord(gpa, &list, program.texture_mask);
    try appendWord(gpa, &list, program.uniform_patch_count);
    for (program.uniform_patches[0..program.uniform_patch_count]) |u| {
        try appendWord(gpa, &list, u.offset);
        try appendWord(gpa, &list, u.binding);
        try appendWord(gpa, &list, u.byte_offset);
    }
    try list.appendSlice(gpa, program.bytes[0..program.len]);
    return list.toOwnedSlice(gpa);
}

fn appendWord(gpa: std.mem.Allocator, list: *std.ArrayList(u8), value: u32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, value, .little);
    try list.appendSlice(gpa, &bytes);
}

test "recorded shaders compile to the same bytes as the Prism compiler" {
    const gpa = std.testing.allocator;
    inline for (jobs) |job| {
        const code = @embedFile("data/" ++ job.name ++ ".spv");
        const recorded = @embedFile("data/" ++ job.name ++ ".bin");
        var program = try apple.compile(gpa, code, job.stage, job.layout, job.format, job.blend);
        const actual = try serialize(gpa, &program);
        defer gpa.free(actual);
        std.testing.expectEqualSlices(u8, recorded, actual) catch |err| {
            std.debug.print("shader {s} differs\n", .{job.name});
            return err;
        };
    }
}

const lambert_source =
    \\uniform vec4 uColor;
    \\uniform vec4 uEmissive;
    \\uniform vec4 uAmbient;
    \\uniform vec4 uCamera;
    \\uniform vec4 uFogColor;
    \\uniform vec4 uFog;
    \\uniform vec4 uLightPos[8];
    \\uniform vec4 uLightColor[8];
    \\varying vec3 vWorld;
    \\varying vec3 vNormal;
    \\varying vec2 vUv;
    \\uniform sampler2D uTex;
    \\void main() {
    \\    vec3 tex = texture2D(uTex, vUv).rgb;
    \\    vec3 n = normalize(vNormal);
    \\    vec3 light = uAmbient.rgb;
    \\    for (int i = 0; i < 8; i++) {
    \\        vec3 d = uLightPos[i].xyz - vWorld;
    \\        float d2 = dot(d, d);
    \\        float facing = max(dot(n, d), 0.0) * inversesqrt(max(d2, 1e-8));
    \\        float r = uLightPos[i].w;
    \\        float x2 = d2 / max(r * r, 1e-8);
    \\        float window = clamp(1.0 - x2 * x2, 0.0, 1.0);
    \\        float att = mix(1.0, window * window / (1.0 + d2), uLightColor[i].w);
    \\        float k = facing * att;
    \\        light += uLightColor[i].rgb * k;
    \\    }
    \\    vec3 lit = uColor.rgb * tex * light + uEmissive.rgb;
    \\    float f = clamp((length(vWorld - uCamera.xyz) - uFog.x) / (uFog.y - uFog.x), 0.0, 1.0) * uFog.z;
    \\    gl_FragColor = vec4(mix(lit, uFogColor.rgb, f), 1.0);
    \\}
;

const no_layout: apple.VertexLayout = .{ .stride = 0, .attributes = &.{} };

fn compileGlsl(gpa: std.mem.Allocator, source: []const u8) !apple.Program {
    const words = try glsl.compileShaderToSpirv(gpa, source, .fragment);
    defer gpa.free(words);
    return apple.compile(gpa, std.mem.sliceAsBytes(words), .fragment, no_layout, .rgba8_unorm, .{});
}

/// Every uniform load is two patched immediate moves, and each patch names the first.
fn expectPatchesAlign(program: *const apple.Program) !void {
    var previous: ?u32 = null;
    for (program.uniform_patches[0..program.uniform_patch_count]) |patch| {
        if (previous) |p| try std.testing.expect(patch.offset > p);
        previous = patch.offset;
        try std.testing.expectEqual(@as(u8, 0x62), program.bytes[patch.offset] & 0x7f);
        try std.testing.expectEqual(@as(u8, 0x62), program.bytes[patch.offset + 8] & 0x7f);
    }
}

test "the full lambert shader with texture, light loop and fog compiles" {
    const program = try compileGlsl(std.testing.allocator, lambert_source);
    try std.testing.expectEqual(@as(u8, 1 << 2), program.texture_mask);
    try std.testing.expectEqual(@as(u32, 8), program.input_count);
    try expectPatchesAlign(&program);
}

test "the lambert shader keeps its live values in far fewer registers than the file holds" {
    // The unrolled loop defines every constant and uniform load ahead of its use. They
    // are re-created at the use, so the live set stays at what the arithmetic needs.
    const program = try compileGlsl(std.testing.allocator, lambert_source);
    try std.testing.expect(program.registers <= 64);
}

test "the lambert shader from Prism's GLSL path compiles to the same program" {
    const gpa = std.testing.allocator;
    const words = try glsl.compileShaderToSpirv(gpa, lambert_source, .fragment);
    defer gpa.free(words);
    var direct = try apple.compile(gpa, std.mem.sliceAsBytes(words), .fragment, no_layout, .rgba8_unorm, .{});
    var named = try apple.compile(gpa, @embedFile("data/lambert_fs.spv"), .fragment, no_layout, .rgba8_unorm, .{});
    try std.testing.expectEqualSlices(u8, direct.bytes[0..direct.len], named.bytes[0..named.len]);
}

test "a shader that fits in the register file is not rematerialised" {
    const program = try compileGlsl(std.testing.allocator,
        \\uniform vec4 uAmbient;
        \\uniform vec4 uLightPos[8];
        \\uniform vec4 uLightColor[8];
        \\varying vec3 vWorld;
        \\varying vec3 vNormal;
        \\void main() {
        \\    vec3 n = normalize(vNormal);
        \\    vec3 light = uAmbient.rgb;
        \\    for (int i = 0; i < 8; i++) {
        \\        vec3 d = uLightPos[i].xyz - vWorld;
        \\        float d2 = dot(d, d);
        \\        float facing = max(dot(n, d), 0.0) * inversesqrt(max(d2, 1e-8));
        \\        float k = facing / (1.0 + d2);
        \\        light += uLightColor[i].rgb * k;
        \\    }
        \\    gl_FragColor = vec4(light, 1.0);
        \\}
    );
    // The recorded Prism stream for this loop has one patched load per uniform read.
    const recorded = @embedFile("data/lights_fs.bin");
    try std.testing.expectEqual(@as(u32, @intCast(program.len)), std.mem.readInt(u32, recorded[0..4], .little));
    try expectPatchesAlign(&program);
}

fn manyLiveValues(gpa: std.mem.Allocator, count: usize) ![]u8 {
    var source: std.ArrayList(u8) = .empty;
    errdefer source.deinit(gpa);
    try source.appendSlice(gpa, "uniform vec4 u[64];\nvarying vec4 v;\nvoid main() {\n");
    for (0..count) |i| try source.print(gpa, "    float p{d} = u[{d}].{c} * v.x + v.y;\n", .{ i, i % 64, "xyzw"[i % 4] });
    try source.appendSlice(gpa, "    float s = p0");
    for (1..count) |i| try source.print(gpa, " + p{d}", .{i});
    try source.appendSlice(gpa, ";\n    gl_FragColor = vec4(s);\n}\n");
    return source.toOwnedSlice(gpa);
}

test "a shader with more live results than registers is rejected" {
    const gpa = std.testing.allocator;
    const source = try manyLiveValues(gpa, 150);
    defer gpa.free(source);
    try std.testing.expectError(error.Unsupported, compileGlsl(gpa, source));
}

test "a shader with fewer live results than registers compiles" {
    const gpa = std.testing.allocator;
    const source = try manyLiveValues(gpa, 40);
    defer gpa.free(source);
    const program = try compileGlsl(gpa, source);
    try std.testing.expect(program.registers > 40 * 2);
    try expectPatchesAlign(&program);
}

test "a vertex shader is rejected when compiled as a fragment shader" {
    try std.testing.expectError(error.Unsupported, apple.compile(std.testing.allocator, @embedFile("data/solid_vs.spv"), .fragment, no_layout, .rgba8_unorm, .{}));
}

test "a byte stream that is not SPIR-V is invalid" {
    try std.testing.expectError(error.InvalidArgument, apple.compile(std.testing.allocator, "not spir-v at all, not at all", .fragment, no_layout, .rgba8_unorm, .{}));
}

test "a vertex stride that is not a multiple of four is rejected" {
    const layout: apple.VertexLayout = .{ .stride = 6, .attributes = &.{} };
    try std.testing.expectError(error.Unsupported, apple.compile(std.testing.allocator, @embedFile("data/solid_vs.spv"), .vertex, layout, .rgba8_unorm, .{}));
}

test "a vertex attribute that overruns the stride is invalid" {
    const layout: apple.VertexLayout = .{ .stride = 8, .attributes = &.{.{ .location = 0, .format = .r32g32b32_float, .offset = 0 }} };
    try std.testing.expectError(error.InvalidArgument, apple.compile(std.testing.allocator, @embedFile("data/solid_vs.spv"), .vertex, layout, .rgba8_unorm, .{}));
}

test "the blue and red channels swap for a BGRA target" {
    const gpa = std.testing.allocator;
    const code = @embedFile("data/solid_fs.spv");
    const rgba = try apple.compile(gpa, code, .fragment, no_layout, .rgba8_unorm, .{});
    const bgra = try apple.compile(gpa, code, .fragment, no_layout, .bgra8_unorm, .{});
    try std.testing.expectEqual(rgba.len, bgra.len);
    try std.testing.expect(!std.mem.eql(u8, rgba.bytes[0..rgba.len], bgra.bytes[0..bgra.len]));
}

test "patching uniforms writes the buffer address into both halves" {
    var program = try apple.compile(std.testing.allocator, @embedFile("data/uniform_fs.spv"), .fragment, no_layout, .rgba8_unorm, .{});
    try std.testing.expect(program.uniform_patch_count > 0);
    const patch = program.uniform_patches[0];
    var bases: [8]u64 = @splat(0);
    bases[patch.binding] = 0x0000_0012_3456_7890;
    try program.patchUniforms(bases[0 .. patch.binding + 1]);
    try std.testing.expectEqual(@as(u32, 0x3456_7890), std.mem.readInt(u32, program.bytes[patch.offset + 2 ..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 0x12), std.mem.readInt(u32, program.bytes[patch.offset + 10 ..][0..4], .little));
    try std.testing.expectError(error.InvalidArgument, program.patchUniforms(&.{}));
}
