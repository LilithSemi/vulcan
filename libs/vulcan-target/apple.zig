//! The Apple AGX graphics target: SPIR-V vertex and fragment shaders compiled to G13 machine
//! code. Prism's Apple driver runs the output. The compiler rejects IR it cannot lower
//! before any GPU submission.
//!
//! `compile` is the entry point. It returns a `Program`: the instruction bytes plus the
//! interface tables the driver needs to bind inputs, outputs, uniforms and textures.

const std = @import("std");

pub const api = @import("apple/api.zig");
pub const encode = @import("apple/encode.zig");
pub const isel = @import("apple/isel.zig");
pub const regalloc = @import("apple/regalloc.zig");
pub const flatten = @import("apple/flatten.zig");
pub const frontend = @import("apple/frontend.zig");

pub const Error = api.Error;
pub const Stage = api.Stage;
pub const ColorFormat = api.ColorFormat;
pub const VertexFormat = api.VertexFormat;
pub const VertexAttribute = api.VertexAttribute;
pub const VertexLayout = api.VertexLayout;
pub const BlendFactor = api.BlendFactor;
pub const BlendOp = api.BlendOp;
pub const BlendState = api.BlendState;
pub const Program = encode.Program;
pub const compile = isel.compile;

test {
    std.testing.refAllDecls(@This());
}
