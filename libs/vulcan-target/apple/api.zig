//! Types a caller passes to the AGX graphics compiler.

/// The compiler reports a shader it cannot lower as `Unsupported`. `InvalidArgument`
/// marks a vertex layout that does not fit its stride.
pub const Error = error{ OutOfMemory, Unsupported, InvalidArgument };

pub const Stage = enum { vertex, fragment };

/// Color attachment channel order. A caller maps every format other than a BGRA one to
/// `rgba8_unorm`.
pub const ColorFormat = enum { rgba8_unorm, bgra8_unorm };

/// Vertex attribute formats the compiler can fetch. A caller maps any other format to
/// `unsupported`.
pub const VertexFormat = enum {
    r32_float,
    r32g32_float,
    r32g32b32_float,
    r32g32b32a32_float,
    unsupported,
};

pub const VertexAttribute = struct {
    location: u32,
    format: VertexFormat,
    offset: u32,
};

pub const VertexLayout = struct {
    stride: u32,
    attributes: []const VertexAttribute,
};

pub const BlendFactor = enum {
    zero,
    one,
    src_color,
    one_minus_src_color,
    src_alpha,
    one_minus_src_alpha,
    dst_alpha,
    one_minus_dst_alpha,
    dst_color,
    one_minus_dst_color,
    constant_color,
    one_minus_constant_color,
    constant_alpha,
    one_minus_constant_alpha,
    src_alpha_saturate,
};

pub const BlendOp = enum { add, subtract, reverse_subtract, min, max };

pub const BlendState = struct {
    enable: bool = false,
    src_color: BlendFactor = .one,
    dst_color: BlendFactor = .zero,
    src_alpha: BlendFactor = .one,
    dst_alpha: BlendFactor = .zero,
    color_op: BlendOp = .add,
    alpha_op: BlendOp = .add,
    constant: [4]f32 = .{ 0, 0, 0, 0 },
    /// A false channel keeps the destination value. Applies with blending off too.
    write_mask: [4]bool = .{ true, true, true, true },
};
