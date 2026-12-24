//! Target-independent intermediate representation shared by every later Vulcan
//! component. Freestanding: no libc, no OS, no globals. Allocation flows through
//! a caller-supplied allocator.

const std = @import("std");

pub const entity = @import("vulcan-ir/entity.zig");
pub const types = @import("vulcan-ir/types.zig");
pub const low_float = @import("vulcan-ir/low_float.zig");
pub const nvfp4 = @import("vulcan-ir/nvfp4.zig");
pub const function = @import("vulcan-ir/function.zig");
pub const builder = @import("vulcan-ir/builder.zig");
pub const parser = @import("vulcan-ir/parser.zig");
pub const verify = @import("vulcan-ir/verify.zig");
pub const legalize = @import("vulcan-ir/legalize.zig");
pub const softfp = @import("vulcan-ir/softfp.zig");
pub const softfloat = @import("vulcan-ir/softfloat.zig");
pub const critical_edge = @import("vulcan-ir/critical_edge.zig");
pub const reachable = @import("vulcan-ir/reachable.zig");
pub const expand = @import("vulcan-ir/expand.zig");
pub const bitcode = @import("vulcan-ir/bitcode.zig");
pub const netlist = @import("vulcan-ir/netlist.zig");
pub const circuit = @import("vulcan-ir/circuit.zig");
pub const circuit_parser = @import("vulcan-ir/circuit_parser.zig");

test {
    std.testing.refAllDecls(@This());
}
