//! AGX compiler tests. They check the shape of the compiled programs: the interface
//! tables, size bounds, which instructions appear, and that output does not change between
//! two runs. The recorded SPIR-V inputs are in `data`.

const std = @import("std");
const glsl = @import("vulcan-glsl");
const apple = @import("vulcan-target").apple;

const Job = struct {
    name: []const u8,
    stage: apple.Stage,
    layout: apple.VertexLayout = .{ .stride = 0, .attributes = &.{} },
    format: apple.ColorFormat = .rgba8_unorm,
    blend: apple.BlendState = .{},
    /// Fragment inputs, or vertex varyings.
    interface: u32 = 0,
    /// Bit mask of the texture units the program samples.
    textures: u8 = 0,
    uniforms: bool = false,
    max_len: usize,
    max_registers: u32,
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

const alpha_blend: apple.BlendState = .{ .enable = true, .src_color = .src_alpha, .dst_color = .one_minus_src_alpha, .src_alpha = .one, .dst_alpha = .one_minus_src_alpha };
const mask_blend: apple.BlendState = .{ .write_mask = .{ false, false, false, true } };
const minmax_blend: apple.BlendState = .{ .enable = true, .color_op = .max, .alpha_op = .min };
const const_blend: apple.BlendState = .{ .enable = true, .src_color = .constant_color, .dst_color = .one_minus_dst_alpha, .src_alpha = .src_alpha_saturate, .dst_alpha = .dst_color, .color_op = .reverse_subtract, .alpha_op = .subtract, .constant = .{ 0.25, 0.5, 0.75, 1 } };

// The size bounds sit about one and a half times above the current output.
const jobs = [_]Job{
    .{ .name = "solid_vs", .stage = .vertex, .layout = l2, .max_len = 288, .max_registers = 48 },
    .{ .name = "solid_fs", .stage = .fragment, .max_len = 192, .max_registers = 40 },
    .{ .name = "solid_fs_bgra", .stage = .fragment, .format = .bgra8_unorm, .max_len = 192, .max_registers = 40 },
    .{ .name = "gradient_vs", .stage = .vertex, .layout = l5, .interface = 3, .max_len = 416, .max_registers = 48 },
    .{ .name = "gradient_fs", .stage = .fragment, .interface = 3, .max_len = 320, .max_registers = 48 },
    .{ .name = "uniform_vs", .stage = .vertex, .layout = l5, .interface = 3, .uniforms = true, .max_len = 1856, .max_registers = 96 },
    .{ .name = "uniform_fs", .stage = .fragment, .interface = 3, .uniforms = true, .max_len = 600, .max_registers = 56 },
    .{ .name = "tex_vs", .stage = .vertex, .layout = l4, .interface = 2, .max_len = 352, .max_registers = 44 },
    .{ .name = "tex_fs", .stage = .fragment, .interface = 2, .textures = 1 << 2, .max_len = 352, .max_registers = 48 },
    .{ .name = "lod_fs", .stage = .fragment, .textures = 1 << 2, .max_len = 352, .max_registers = 48 },
    .{ .name = "coord_fs", .stage = .fragment, .max_len = 464, .max_registers = 48 },
    .{ .name = "blend_alpha_fs", .stage = .fragment, .blend = alpha_blend, .max_len = 528, .max_registers = 48 },
    .{ .name = "blend_mask_fs", .stage = .fragment, .blend = mask_blend, .max_len = 352, .max_registers = 48 },
    .{ .name = "blend_minmax_fs", .stage = .fragment, .format = .bgra8_unorm, .blend = minmax_blend, .max_len = 320, .max_registers = 48 },
    .{ .name = "blend_const_fs", .stage = .fragment, .blend = const_blend, .max_len = 496, .max_registers = 48 },
    .{ .name = "branch_fs", .stage = .fragment, .interface = 3, .max_len = 800, .max_registers = 64 },
    .{ .name = "lights_fs", .stage = .fragment, .interface = 6, .uniforms = true, .max_len = 9216, .max_registers = 256 },
    // The recorded vkcube_fs bytes depend on the vector local promotion in vulcan-spirv,
    // so only the interface and generous bounds are checked here.
    .{ .name = "vkcube_fs", .stage = .fragment, .interface = 5, .textures = 1 << 1, .max_len = 4096, .max_registers = 128 },
    .{ .name = "vkcube_vs", .stage = .vertex, .interface = 7, .uniforms = true, .max_len = 2720, .max_registers = 104 },
    .{ .name = "vkgears_vs", .stage = .vertex, .layout = gears, .interface = 4, .uniforms = true, .max_len = 9120, .max_registers = 150 },
    .{ .name = "vkgears_fs", .stage = .fragment, .layout = gears, .interface = 4, .max_len = 144, .max_registers = 40 },
};

fn compileJob(comptime job: Job) !apple.Program {
    return apple.compile(std.testing.allocator, @embedFile("data/" ++ job.name ++ ".spv"), job.stage, job.layout, job.format, job.blend);
}

fn expectSameProgram(a: *const apple.Program, b: *const apple.Program) !void {
    try std.testing.expectEqualSlices(u8, a.bytes[0..a.len], b.bytes[0..b.len]);
    try std.testing.expectEqual(a.registers, b.registers);
    try std.testing.expectEqualSlices(u32, a.inputs[0..a.input_count], b.inputs[0..b.input_count]);
    try std.testing.expectEqualSlices(?u32, &a.outputs, &b.outputs);
    try std.testing.expectEqual(a.varying_count, b.varying_count);
    try std.testing.expectEqual(a.texture_mask, b.texture_mask);
    try std.testing.expectEqual(a.uniform_patch_count, b.uniform_patch_count);
    for (a.uniform_patches[0..a.uniform_patch_count], b.uniform_patches[0..b.uniform_patch_count]) |x, y| {
        try std.testing.expectEqual(x, y);
    }
}

/// A uniform load is re-created when the register pool runs out, so a repeated
/// (binding, offset) pair counts one re-created load.
fn recreatedLoads(program: *const apple.Program) usize {
    var count: usize = 0;
    const patches = program.uniform_patches[0..program.uniform_patch_count];
    for (patches, 0..) |patch, i| {
        for (patches[0..i]) |earlier| {
            if (earlier.binding == patch.binding and earlier.byte_offset == patch.byte_offset) {
                count += 1;
                break;
            }
        }
    }
    return count;
}

test "recorded shaders keep their interface and stay within their size bounds" {
    inline for (jobs) |job| {
        errdefer std.debug.print("shader {s}\n", .{job.name});
        const program = try compileJob(job);
        try std.testing.expect(program.len > 0);
        try std.testing.expect(program.len <= job.max_len);
        try std.testing.expect(program.registers <= job.max_registers);
        try std.testing.expectEqual(job.textures, program.texture_mask);
        try std.testing.expectEqual(job.uniforms, program.uniform_patch_count > 0);
        try expectPatchesAlign(&program);
        switch (job.stage) {
            .vertex => {
                try std.testing.expectEqual(@as(u32, 0), program.input_count);
                try std.testing.expect(program.varying_count <= job.interface);
                // Position takes the first four slots, so a varying starts at the fifth.
                var linked: u32 = 0;
                for (program.outputs, 0..) |output, i| {
                    const slot = output orelse continue;
                    try std.testing.expect(slot >= 4);
                    linked += 1;
                    for (program.outputs[0..i]) |earlier| try std.testing.expect(earlier != slot);
                }
                try std.testing.expectEqual(program.varying_count, linked);
            },
            .fragment => {
                try std.testing.expect(program.input_count <= job.interface);
                try std.testing.expectEqual(@as(u32, 0), program.varying_count);
                for (program.inputs[0..program.input_count], 0..) |slot, i| {
                    try std.testing.expect(slot < program.outputs.len);
                    for (program.inputs[0..i]) |earlier| try std.testing.expect(earlier != slot);
                }
            },
        }
    }
}

test "compiling a recorded shader twice gives the same program" {
    inline for (jobs) |job| {
        errdefer std.debug.print("shader {s}\n", .{job.name});
        const first = try compileJob(job);
        const second = try compileJob(job);
        try expectSameProgram(&first, &second);
    }
}

test "every fragment input of a recorded pair has a vertex output" {
    inline for (.{
        .{ "gradient_vs", "gradient_fs" },
        .{ "uniform_vs", "uniform_fs" },
        .{ "tex_vs", "tex_fs" },
        .{ "vkcube_vs", "vkcube_fs" },
        .{ "vkgears_vs", "vkgears_fs" },
    }) |pair| {
        errdefer std.debug.print("pair {s} and {s}\n", .{ pair[0], pair[1] });
        var vertex: ?apple.Program = null;
        var fragment: ?apple.Program = null;
        inline for (jobs) |job| {
            if (comptime std.mem.eql(u8, job.name, pair[0])) vertex = try compileJob(job);
            if (comptime std.mem.eql(u8, job.name, pair[1])) fragment = try compileJob(job);
        }
        const vs = vertex.?;
        const fs = fragment.?;
        try std.testing.expect(fs.input_count <= vs.varying_count);
        for (fs.inputs[0..fs.input_count]) |slot| try std.testing.expect(vs.outputs[slot] != null);
    }
}

test "a blend state or write mask makes the fragment program longer" {
    inline for (jobs) |job| {
        const blended = comptime job.blend.enable or !std.mem.allEqual(bool, &job.blend.write_mask, true);
        if (blended) {
            errdefer std.debug.print("shader {s}\n", .{job.name});
            const program = try compileJob(job);
            const plain_job = comptime blk: {
                var copy = job;
                copy.blend = .{};
                break :blk copy;
            };
            const plain = try compileJob(plain_job);
            try std.testing.expect(program.len > plain.len);
            try std.testing.expect(!std.mem.eql(u8, program.bytes[0..program.len], plain.bytes[0..plain.len]));
        }
    }
}

test "different blend states give different programs" {
    const gpa = std.testing.allocator;
    const code = @embedFile("data/solid_fs.spv");
    const states = [_]apple.BlendState{ .{}, alpha_blend, mask_blend, const_blend };
    var programs: [states.len]apple.Program = undefined;
    for (states, &programs) |state, *program| program.* = try apple.compile(gpa, code, .fragment, .{ .stride = 0, .attributes = &.{} }, .rgba8_unorm, state);
    for (programs, 0..) |a, i| for (programs[0..i]) |b| {
        try std.testing.expect(!std.mem.eql(u8, a.bytes[0..a.len], b.bytes[0..b.len]));
    };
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
    try std.testing.expect(program.input_count <= 8);
    try expectPatchesAlign(&program);
}

test "the lambert shader keeps its live values in far fewer registers than the file holds" {
    // The unrolled loop defines every constant and uniform load ahead of its use. They
    // are re-created at the use, so the live set stays at what the arithmetic needs.
    const program = try compileGlsl(std.testing.allocator, lambert_source);
    try std.testing.expect(program.registers <= 64);
}

test "the lambert shader compiled from GLSL matches the recorded SPIR-V" {
    const gpa = std.testing.allocator;
    const direct = try compileGlsl(gpa, lambert_source);
    const named = try apple.compile(gpa, @embedFile("data/lambert_fs.spv"), .fragment, no_layout, .rgba8_unorm, .{});
    try expectSameProgram(&direct, &named);
}

test "a shader that fits in the register file is not rematerialised" {
    const gpa = std.testing.allocator;
    const program = try compileGlsl(gpa,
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
    try std.testing.expectEqual(@as(usize, 0), recreatedLoads(&program));
    try expectPatchesAlign(&program);
    const recorded = try apple.compile(gpa, @embedFile("data/lights_fs.spv"), .fragment, no_layout, .rgba8_unorm, .{});
    try expectSameProgram(&program, &recorded);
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

test "a vertex shader that indexes a uniform array at run time compiles" {
    const gpa = std.testing.allocator;
    const source =
        \\uniform vec4 uInstance[512];
        \\varying vec4 vColor;
        \\void main() {
        \\    int i = gl_InstanceIndex * 4;
        \\    vColor = uInstance[i + 1];
        \\    gl_Position = uInstance[i];
        \\}
    ;
    const words = try glsl.compileShaderToSpirv(gpa, source, .vertex);
    defer gpa.free(words);
    const program = try apple.compile(gpa, std.mem.sliceAsBytes(words), .vertex, no_layout, .rgba8_unorm, .{});
    try std.testing.expect(program.uniform_patch_count > 0);
}

test "an instanced vertex shader with attributes, matrices and a 512 vec4 array compiles" {
    const gpa = std.testing.allocator;
    const source =
        \\attribute vec3 aPosition;
        \\attribute vec3 aNormal;
        \\attribute vec2 aUv;
        \\uniform mat4 uViewProj;
        \\uniform vec4 uUvRepeat;
        \\uniform vec4 uInstance[512];
        \\varying vec3 vNormal;
        \\varying vec3 vWorld;
        \\varying vec2 vUv;
        \\varying vec3 vColor;
        \\void main() {
        \\    int i = gl_InstanceIndex * 4;
        \\    vec4 r0 = uInstance[i];
        \\    vec4 r1 = uInstance[i + 1];
        \\    vec4 r2 = uInstance[i + 2];
        \\    vec4 p = vec4(aPosition, 1.0);
        \\    vec3 world = vec3(dot(r0, p), dot(r1, p), dot(r2, p));
        \\    vNormal = vec3(dot(r0.xyz, aNormal), dot(r1.xyz, aNormal), dot(r2.xyz, aNormal));
        \\    vWorld = world;
        \\    vUv = aUv * uUvRepeat.xy;
        \\    vColor = uInstance[i + 3].rgb;
        \\    gl_Position = uViewProj * vec4(world, 1.0);
        \\}
    ;
    const words = try glsl.compileShaderToSpirv(gpa, source, .vertex);
    defer gpa.free(words);
    const attributes = [_]apple.VertexAttribute{
        .{ .location = 0, .format = .r32g32b32_float, .offset = 0 },
        .{ .location = 1, .format = .r32g32b32_float, .offset = 12 },
        .{ .location = 2, .format = .r32g32_float, .offset = 24 },
    };
    const program = try apple.compile(gpa, std.mem.sliceAsBytes(words), .vertex, .{ .stride = 32, .attributes = &attributes }, .rgba8_unorm, .{});
    try std.testing.expect(program.uniform_patch_count > 0);
}

test "a vertex shader that reads one element of a 512 vec4 array with a constant index compiles" {
    const gpa = std.testing.allocator;
    const words = try glsl.compileShaderToSpirv(gpa,
        \\attribute vec3 aPosition;
        \\uniform mat4 uViewProj;
        \\uniform vec4 uInstance[512];
        \\void main() {
        \\    gl_Position = uViewProj * vec4(aPosition, 1.0) + uInstance[0] * 0.0;
        \\}
    , .vertex);
    defer gpa.free(words);
    const attributes = [_]apple.VertexAttribute{.{ .location = 0, .format = .r32g32b32_float, .offset = 0 }};
    const program = try apple.compile(gpa, std.mem.sliceAsBytes(words), .vertex, .{ .stride = 12, .attributes = &attributes }, .rgba8_unorm, .{});
    try std.testing.expect(program.uniform_patch_count > 0);
}
