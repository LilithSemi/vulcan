//! The Tensix coprocessor of a Tenstorrent Blackhole tile. Its control cores are RISC-V, see
//! `riscv64.zig` with the `tt-blackhole` model.

const std = @import("std");

pub const encode = @import("tensix/encode.zig");
pub const config = @import("tensix/config.zig");
pub const emit = @import("tensix/emit.zig");
pub const shared = @import("tensix/shared.zig");
pub const matmul = @import("tensix/matmul.zig");
pub const expert = @import("tensix/expert.zig");
pub const matrix = @import("tensix/matrix.zig");
pub const service = @import("tensix/service.zig");
pub const queue = @import("tensix/queue.zig");
pub const vector = @import("tensix/vector.zig");
pub const dst = @import("tensix/dst.zig");
pub const hyper = @import("tensix/hyper.zig");
pub const hyper_data = @import("tensix/hyper_data.zig");
pub const sums = @import("tensix/sums.zig");
pub const grid = @import("tensix/grid.zig");
pub const reading = @import("tensix/reading.zig");
pub const grid_plan = @import("tensix/grid_plan.zig");
pub const grid_data = @import("tensix/grid_data.zig");
pub const delta = @import("tensix/delta.zig");
pub const delta_plan = @import("tensix/delta_plan.zig");
pub const delta_moves = @import("tensix/delta_moves.zig");
pub const mixer = @import("tensix/mixer.zig");
pub const mixer_data = @import("tensix/mixer_data.zig");
pub const delta_data = @import("tensix/delta_data.zig");
/// The model of many tiles, for tests of programs that use these images.
pub const grid_sim = if (@import("builtin").is_test) @import("tensix/tests/grid_sim.zig") else struct {};
pub const delta_sim = if (@import("builtin").is_test) @import("tensix/tests/delta_sim.zig") else struct {};
pub const reading_sim = if (@import("builtin").is_test) @import("tensix/tests/reading_sim.zig") else struct {};

test {
    std.testing.refAllDecls(@This());
    _ = @import("tensix/tests/matmul.zig");
    _ = @import("tensix/tests/expert.zig");
    _ = @import("tensix/tests/vector.zig");
    _ = @import("tensix/tests/matrix.zig");
    _ = @import("tensix/tests/service.zig");
    _ = @import("tensix/tests/queue.zig");
    _ = @import("tensix/tests/kernels.zig");
    _ = @import("tensix/tests/hyper.zig");
    _ = @import("tensix/tests/sums.zig");
    _ = @import("tensix/tests/grid.zig");
    _ = @import("tensix/tests/reading.zig");
    _ = @import("tensix/tests/delta.zig");
    _ = @import("tensix/tests/mixer.zig");
}
