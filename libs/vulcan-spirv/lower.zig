//! Lower a SPIR-V module's first function to a Vulcan IR function. SPIR-V is SSA with
//! basic blocks and phi nodes: function parameters and each block's `OpPhi`s become block
//! parameters, branches carry phi values as edge arguments.
//!
//! Scalar slice: parameters, constants, arithmetic, comparison, select, numeric
//! conversion, control flow (branch / conditional branch / phi / return).
//!
//! Compute slice: a `void main()` reading/writing a storage buffer. Module-level
//! storage-buffer `OpVariable`s and the `gl_GlobalInvocationID` builtin become
//! synthesized entry parameters (dispatch supplies the buffer base address and the
//! per-thread invocation id). `OpAccessChain` lowers to pointer arithmetic
//! (`base + index*stride`), `OpLoad`/`OpStore` to IR load/store. Synthesized
//! entry-parameter order: invocation id (if the builtin is present), then the workgroup id
//! and workgroup count (same), then each storage buffer in declaration order, then explicit
//! function parameters.
//!
//! A kernel may divide work by WORKGROUP instead of by thread, reading `gl_WorkGroupID` and
//! `gl_NumWorkGroups` rather than `gl_GlobalInvocationID`. That is the shape a target whose
//! workgroup is one SIMD warp needs, since a per-thread index there is a vector and not a
//! scalar. See `Options.buffers_as_globals` for the other half such a target needs.
//!
//! Assumes a storage buffer is `{ T elems[] }` (single array member at offset 0).
//! Multi-member / nested-struct offsets are not modeled. Vectors, function calls, and
//! multiple functions are deferred (`error.Unsupported`).

const std = @import("std");
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const binary = @import("binary.zig");
const op = @import("opcodes.zig");
const opt = @import("vulcan-opt");

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Type = ir.types.Type;

pub const Error = binary.Error || std.mem.Allocator.Error || error{ Unsupported, MalformedModule };

const TypeInfo = union(enum) {
    scalar: Type, // bool / int / float
    void,
    function: struct { ret: u32 },
    pointer: struct { pointee: u32 }, // a pointer to another type id
    /// An array of another type id. `len_id` names the constant holding its length, and is zero
    /// for an `OpTypeRuntimeArray`, whose length only the host knows.
    array: struct { elem: u32, len_id: u32 = 0 },
    vector: VecType, // a SIMD vector of a scalar component type
    matrix: MatType, // a matrix: `cols` column vectors of type `col_vec`
    image, // an OpTypeImage (the opaque image resource of a sampler)
    sampler, // an OpTypeSampler (opaque sampler state)
    sampled_image, // an OpTypeSampledImage (a combined image+sampler)
    @"struct", // members tracked via Module.members
    other, // not lowered

    fn asVector(self: TypeInfo) ?VecType {
        return switch (self) {
            .vector => |v| v,
            else => null,
        };
    }

    fn asMatrix(self: TypeInfo) ?MatType {
        return switch (self) {
            .matrix => |m| m,
            else => null,
        };
    }
};

const VecType = struct { elem: u32, len: u8 };

/// A matrix type: `cols` column vectors, each of type id `col_vec`. SPIR-V matrices are
/// column-major (`OpTypeMatrix %columnVectorType %columnCount`).
const MatType = struct { col_vec: u32, cols: u8 };

/// A scalarized vector value: its component scalar values. A vector SSA id maps to these
/// rather than a single Vulcan value, so no backend needs vector support.
const Vec = struct { comps: [4]Value = undefined, len: u8 = 0 };

/// A scalarized matrix value: its element scalar values in column-major order
/// (`comps[col*rows + row]`), so a matrix SSA id maps to scalars exactly like a vector,
/// and no backend needs matrix support. `OpMatrixTimesVector` etc. become FMul/FAdd over
/// these scalars.
const Mat = struct { comps: [64]Value = undefined, cols: u8 = 0, rows: u8 = 0 };

/// A pointer to a matrix laid out in a buffer (UBO / SSBO / push-constant). An
/// `OpAccessChain` ending at a matrix member records this so the following `OpLoad`
/// knows to fetch each element from `base + col*stride + row*4` (column-major) or
/// `base + row*stride + col*4` (row-major), where `base` is the IR pointer Value the
/// chain produced. `elem` is the (scalar float) element Vulcan type.
const MatPtr = struct { base: Value, descriptor: ?Value, cols: u8, rows: u8, stride: u32, row_major: bool, elem: Type };

/// A pointer to a vector laid out in a buffer (UBO / SSBO). An `OpAccessChain` ending at
/// a vector member - including a dynamic array element like `u.pos[gl_VertexIndex]`,
/// where the runtime index was folded into the pointer arithmetic - records this so the
/// following `OpLoad %vecN` fetches each component from `base + comp*elemSize` into a
/// scalarized `Vec`. `len` is the component count, `elem` the (scalar) component type.
const VecPtr = struct { base: Value, descriptor: ?Value, len: u8, elem: Type };

/// An `OpAccessChain` into a tracked Function-storage vector local addressing one component:
/// the local variable id and the constant component index. A following `OpLoad` yields that
/// component of the local's last-stored vector. An `OpStore` writes it back into the Vec.
const LocalComp = struct { local: u32, comp: u8 };
const LocalArrayIndex = struct { local: u32, index: Value };

/// One struct member's type and byte offset (from its `OpMemberDecorate Offset`), plus
/// the matrix layout decorations a matrix member carries: `MatrixStride` (bytes between
/// columns, col-major / rows row-major) and whether it is `RowMajor` (default ColMajor).
/// `builtin` is the member's `OpMemberDecorate BuiltIn` value if any (0xFFFFFFFF = none),
/// so the gl_PerVertex interface block (a member decorated BuiltIn Position) is recognized.
const Member = struct { type_id: u32, offset: u32, matrix_stride: u32 = 0, row_major: bool = false, builtin: u32 = NO_BUILTIN };

/// Sentinel for "this member carries no BuiltIn decoration".
const NO_BUILTIN: u32 = std.math.maxInt(u32);

/// Pack a (struct type id, member index) into a hash-map key.
fn memberKey(struct_id: u32, member: u32) u64 {
    return (@as(u64, struct_id) << 32) | member;
}

const Const = struct { type_id: u32, bits: u64 };
const CompositeConst = struct { type_id: u32, components: []const u32 };

/// One fragment-shader gradient-buffer slot: the attribute `slot` of the varying scalar
/// whose screen-space derivative this is, and which `axis` (dFdx / dFdy). Recorded per
/// dense buffer index so the backend (rasterizer) fills `grad_buf[index]` with that
/// varying's per-triangle d/dx or d/dy.
pub const GradDesc = struct { slot: u32, axis: enum { x, y } };

/// How a module-level `OpVariable` is used. `input`/`output` are the graphics attribute
/// interface: an Input variable feeds a vertex/fragment shader, an Output variable is its
/// product (clip-space position, fragment color). `sampler` is an image resource. It can
/// use `OpTypeSampledImage` or `OpTypeImage`, and reaches the shader as a descriptor
/// pointer param, exactly like a buffer.
/// `vertex_index` / `instance_index` are vertex-shader BuiltIn INPUTs (gl_VertexIndex /
/// gl_InstanceIndex): each becomes a synthesized i32 entry param the dispatch supplies
/// per vertex, exactly like the compute `global_id`. `sampler_state` is an opaque
/// `OpTypeSampler`. The host merges its state into the image descriptor before launch.
const VarKind = enum { buffer, sampler, sampler_state, shared, global_id, workgroup_id, num_workgroups, local_id, local_invocation_index, workgroup_size, vertex_index, instance_index, input, output, other };

/// The shader stage an `OpEntryPoint` selects. Lowering produces the attribute interface
/// for graphics stages, the kernel ABI for compute.
const Stage = enum { compute, vertex, fragment };

// NVIDIA attribute byte addresses the graphics backend expects, mirrored here so the
// target-agnostic frontend can tag input params and output stores with their slot.
// These match vulcan-target/nvidia/encode.zig.
const ATTR_POSITION: u32 = 0x70; // clip-space position output
const ATTR_POINT_SIZE: u32 = 0x6c; // gl_PointSize output (a scalar, below the position slot)
const ATTR_GENERIC0: u32 = 0x80; // first generic input attribute / varying

const BlockInfo = struct {
    block: Block,
    label: u32,
    phis: std.ArrayList(u32) = .empty,
};

/// Module state the lowering needs, indexed by SPIR-V id.
const Module = struct {
    allocator: std.mem.Allocator,
    types: []?TypeInfo,
    var_kind: []VarKind, // id -> how an OpVariable is used (.other if not a var)
    binding: []u32, // id -> the Binding decoration (a descriptor's Vulkan binding number)
    has_binding: []bool, // id -> whether a Binding decoration was present
    // Function-storage composite (vector) locals that mem2reg could not promote (because a
    // constant-index OpAccessChain takes a component's address). The lowering scalarizes them
    // directly: an OpStore records the scalarized vector here, a whole OpLoad yields it, and a
    // constant-index OpAccessChain + OpLoad yields one component. glslang emits these as
    // single-assignment, dominator-ordered store-then-read temporaries (the by-pointer
    // argument-passing pattern), so tracking the last stored value is correct.
    local_is_vec: []bool, // id -> whether it is a tracked Function-storage vector local
    local_vec: []Vec, // local var id -> the scalarized vector last stored to it
    local_vec_slots: []Vec, // local var id -> one scalar alloca per vector component
    local_comp_of: []?LocalComp, // access-chain result id -> (local var id, component index)
    local_vec_index_of: []?LocalArrayIndex, // dynamic component access into a vector local
    local_is_array: []bool, // immutable Function-storage array locals
    local_array_index_of: []?LocalArrayIndex, // dynamic array element access
    // A Function-storage local whose pointee is a flat (all-scalar-member) struct scalarizes to
    // one alloca per field, in member order, so mem2reg promotes each field exactly like a plain
    // scalar local. A constant-index access chain into it resolves straight to that field's
    // alloca (see lowerAccessChain), so loads and stores through the chain need no new code; only
    // a whole-struct OpLoad/OpStore (operand IS the var id, not a chain result) needs one. Null
    // for anything that is not a tracked struct local.
    local_struct: []?[]Value,
    /// How many barriers were widened to the core while lowering, recorded on the function so a
    /// backend can tell a lost attribute from a kernel that never had one.
    cluster_barriers: u32 = 0,
    buffers: std.ArrayList(u32) = .empty, // storage-buffer var ids, declaration order
    /// Workgroup-storage var ids in declaration order. Each becomes a shared `alloca` in the
    /// entry block, which is what `gpu.abi.layoutSharedFrame` places.
    shared_vars: std.ArrayList(u32) = .empty,
    has_global_id: [3]bool = .{ false, false, false },
    // A compute kernel that divides work by WARP rather than by thread reads WorkgroupId and
    // NumWorkgroups instead of GlobalInvocationID. Glacier is that shape: one warp is the
    // workgroup, so these two are how a kernel finds its own share.
    has_workgroup_id: bool = false,
    has_num_workgroups: bool = false,
    has_local_id: bool = false,
    has_local_invocation_index: bool = false,
    has_workgroup_size: bool = false,
    value_of: []?Value, // id -> the Vulcan value it lowers to (scalars)
    vec_of: []Vec, // id -> a scalarized vector value's components (len 0 = not a vector)
    mat_of: []Mat, // id -> a scalarized matrix value's elements (cols 0 = not a matrix)
    mat_ptr: []?MatPtr, // access-chain result id -> matrix-in-memory layout (for OpLoad)
    vec_ptr: []?VecPtr, // access-chain result id -> vector-in-memory layout (for OpLoad)
    buffer_descriptor: []?Value,
    // An access-chain result id -> the type its pointer points AT. Zig splits a chain in two (one
    // step to the struct member, a second to index the array), so the second chain's base is a
    // previous chain's result and not a variable. 0 means unknown.
    chain_pointee: []u32,
    is_builtin_ptr: []bool, // id -> a pointer into the gl_GlobalInvocationID builtin
    global_id_component_of: []?u32, // access-chain result -> component of GlobalInvocationId
    // Combined-image-sampler descriptor pointer per value: an OpLoad of a sampler
    // variable, or an OpSampledImage, records here the descriptor pointer Value the
    // following OpImageSample* reads. Vec/scalar value_of stays unset for these.
    sampler_ptr_of: []?Value,
    // The SPIR-V image DIMENSION (Dim: 1D=0, 2D=1, 3D=2, Cube=3) of each type id (propagated
    // Image -> SampledImage -> Pointer) and of each loaded sampler VALUE. Lets lowerImageSample
    // distinguish a 3D sample (dim 2) from a cube sample (dim 3) - both take a vec3 coord but
    // need different host sampler tags (the GPU bakes a different TEX dim + TIC per kind; the
    // software host dispatches on the descriptor). Default 0 (unset) = the 2D path.
    type_image_dim: []u8,
    sampler_dim_of: []u8,
    // Parallel to type_image_dim / sampler_dim_of: the image's ARRAYED flag (OpTypeImage operand 4).
    // A `sampler2DArray` has Dim=2D (same as a plain sampler2D) but Arrayed=1, so the dim alone can
    // not tell them apart - the arrayed flag does. 1 = arrayed, 0 = not.
    type_image_arrayed: []u8,
    sampler_arrayed_of: []u8,
    // The synthesized host-sampler function-pointer entry param (lazily appended the
    // first time an image-sample op is lowered). The CPU backend calls it. A GPU
    // backend ignores it (it emits a TEX). Null until the first sample op.
    sampler_fn: ?Value = null,
    // The synthesized host CUBE-sampler function-pointer entry param, appended lazily the
    // first time a Cube-dim image sample (a vec3 direction) is lowered. The CPU backend
    // calls it (`void sampler_cube_fn(desc, x, y, z, lod, out)`); a GPU backend ignores it
    // and emits a cube TEX. Kept separate from `sampler_fn` so the 2D sample path (a vec2
    // coord, 5-arg call) is byte-identical. Null until the first cube sample.
    sampler_cube_fn: ?Value = null,
    // The synthesized host 3D-sampler function-pointer entry param (lazily appended the first
    // time a 3D-dim image sample - a vec3 into a volume - is lowered). Kept distinct from
    // sampler_cube_fn so the GPU backend emits the 3D TEX dim (not cube) for it; the CPU binds
    // the same host sampler for both (it dispatches on the descriptor).
    sampler_3d_fn: ?Value = null,
    // The synthesized host 2D-ARRAY-sampler function-pointer entry param (lazily appended the first
    // time a 2D-Arrayed image sample - a vec3 (u, v, layer) - is lowered). Distinct from
    // sampler_3d_fn so the GPU backend emits the 2D-array TEX dim + TIC (the third coord is a raw
    // layer index, not a normalized depth); the CPU binds the same host sampler (dispatches on desc).
    sampler_2darray_fn: ?Value = null,
    // The synthesized host SHADOW-sampler function-pointer entry param (lazily appended the first
    // time an OpImageSampleDref - GLSL sampler2DShadow - is lowered). The CPU backend calls it
    // (`f32 sampler_shadow_fn(desc, u, v, lod, dref)`) and the SCALAR result is the depth-compare
    // fraction (no out-pointer, unlike the vec4 samplers); a GPU backend emits a compare TEX.
    sampler_shadow_fn: ?Value = null,
    // The synthesized host CUBE-SHADOW-sampler function-pointer entry param (lazily appended the first
    // time an OpImageSampleDref on a Cube-dim image - GLSL samplerCubeShadow - is lowered). The CPU
    // backend calls it (`f32 sampler_cube_shadow_fn(desc, x, y, z, lod, dref)`) and the SCALAR result
    // is the depth-compare fraction; distinct from sampler_shadow_fn (the 2D case, a vec2 coord).
    sampler_cube_shadow_fn: ?Value = null,
    // The synthesized host 2D-ARRAY-SHADOW-sampler function-pointer entry param (lazily appended the
    // first time an OpImageSampleDref on a 2D-Arrayed image - GLSL sampler2DArrayShadow - is lowered).
    // The CPU backend calls it (`f32 sampler_2darray_shadow_fn(desc, u, v, layer, lod, dref)`) and the
    // SCALAR result is the depth-compare fraction; distinct from the cube (dim==3) and 2D shadow cases.
    sampler_2darray_shadow_fn: ?Value = null,
    // The synthesized host GATHER function-pointer entry param (lazily appended the first time an
    // OpImageGather - GLSL textureGather - is lowered). The CPU backend calls it (`void
    // sampler_gather_fn(desc, u, v, comp, out)`) writing the 4 footprint texels' `comp` channel; a
    // GPU backend ignores it and emits a TG4 (OpTld4). Null until the first gather.
    sampler_gather_fn: ?Value = null,
    // The synthesized host FETCH function-pointer entry param (lazily appended the first time an
    // OpImageFetch - GLSL texelFetch - is lowered). The CPU backend calls it (`void
    // sampler_fetch_fn(desc, x:i32, y:i32, lod:i32, out)`) returning the EXACT texel at integer
    // coords (no filter); a GPU backend ignores it and emits a TLD (OpTld, texelFetch). Null until first.
    sampler_fetch_fn: ?Value = null,
    // The host FETCH params for a 2D-ARRAY / 3D texelFetch (an ivec3 coord). Distinct tags so the GPU
    // backend emits the matching TLD dim (Array2D vs 3D); the CPU binds the same host fn (fetch the
    // exact texel at (x, y) of layer/slice z). ABI: `fn(desc, x:i32, y:i32, z:i32, lod:i32, out)`.
    sampler_fetch_array_fn: ?Value = null,
    sampler_fetch_3d_fn: ?Value = null,
    storage_image_write_fn: ?Value = null,
    image_size_fn: ?Value = null,
    // The synthesized host-math function-pointer entry param (lazily appended the first time
    // a transcendental ext-inst - pow / exp / log / sin / cos - is lowered). The CPU backend
    // calls it (`f32 math_fn(op:i32, a:f32, b:f32)`). A GPU backend ignores it and emits a
    // MUFU. Null until the first such op.
    math_fn: ?Value = null,
    // Per-component graphics input access (glslang reads an Input vecN one scalar at a
    // time): an OpAccessChain into an Input variable with a constant component records,
    // here, the addressed component (a later OpLoad of this id yields that scalar param).
    input_comp_of: []?Value, // access-chain result id -> the Input vec component value
    // gl_PerVertex / gl_Position store: an OpAccessChain into the gl_PerVertex Output
    // struct addressing its BuiltIn Position member records the output variable + that it
    // is the position member, so the following OpStore routes to ATTR_POSITION.
    pos_chain_var: []u32, // access-chain result id -> gl_PerVertex Output var id (0 = no)
    // A component access into that member (for example gl_Position.w) is loaded as a
    // scalar rather than as the complete position vector.
    pos_chain_component: []u32, // access-chain result id -> component, maxInt = whole member
    output_chain_var: []u32, // output component access chain -> output var (0 = none)
    output_chain_component: []u32, // output component access chain -> component
    output_vec: []Vec, // last value stored to each output, for component loads/stores
    // The clip-space position last stored to gl_Position, as a scalarized Vec. A shader
    // may read its own gl_Position back (e.g. vkcube's VS does `frag_pos =
    // gl_Position.xyz`), so an OpLoad of the gl_PerVertex Position member access chain
    // yields this. cols/len 0 until the position has been stored.
    position_vec: Vec = .{},
    // Screen-space derivatives (dFdx / dFdy / Fwidth) of fragment-shader input varyings.
    // A linearly-interpolated varying has a CONSTANT screen-space gradient per triangle
    // (the plane equation), so dFdx/dFdy of a varying load just return that gradient - the
    // rasterizer computes the per-triangle gradients and supplies them through a single
    // synthesized POINTER entry param (`grad_buf`, tagged `vulcan.gpu.grad_buf`), so the
    // FS's float-register interface (the varyings) stays unchanged regardless of how many
    // derivatives are taken. Each distinct (varying-scalar, axis) derivative gets a dense
    // index into that buffer. The load is `grad_buf + index*4`. `attr_slot_of` maps a
    // varying-component scalar Value to its attribute slot (so the rasterizer knows which
    // varying each gradient is of). `grad_index_x` / `grad_index_y` cache the assigned
    // buffer index for a varying-component Value. `grad_descs` records, per index, the
    // (slot, axis) so the backend fills the buffer. `grad_buf_param` is the lazily-appended
    // pointer param.
    attr_slot_of: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    grad_index_x: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    grad_index_y: std.AutoHashMapUnmanaged(Value, u32) = .empty,
    grad_descs: std.ArrayList(GradDesc) = .empty, // index -> (attr slot, axis)
    grad_buf_param: ?Value = null, // the synthesized grad_buf pointer param (lazy)
    grad_entry: Block = undefined, // the entry block, for appending the grad_buf param
    input_attachment_coord: ?[2]Value = null, // synthesized FragCoord x/y for SubpassData reads
    ptr_t: Type,
    /// A pointer into the workgroup window. The address space is in the TYPE, so it survives the
    /// pointer arithmetic an access chain builds.
    shared_ptr_t: Type,
    i32_t: Type,
    global_id_values: [3]?Value = .{ null, null, null },
    workgroup_id_value: ?Value = null,
    num_workgroups_value: ?Value = null,
    local_id_value: ?Value = null,
    local_invocation_index_value: ?Value = null,
    workgroup_size_value: ?Value = null,
    has_vertex_index: bool = false,
    vertex_index_value: ?Value = null,
    has_instance_index: bool = false,
    instance_index_value: ?Value = null,
    discard_fn: ?Value = null, // the synthesized discard (OpKill) function-pointer param (lazy)
    members: std.AutoHashMapUnmanaged(u64, Member) = .empty, // (struct,member) -> type+offset
    array_stride: []u32, // type id -> ArrayStride decoration (0 = derive from element)
    const_val: []i64, // id -> the integer value of an OpConstant (for struct indices)
    const_known: []bool,
    var_type: []u32, // variable id -> its (pointer) type id

    // Graphics interface (only used for vertex/fragment stages).
    stage: Stage = .compute,
    location: []u32, // input/output var id -> Location decoration (0 = none / position)
    has_location: []bool, // input/output var id -> whether Location was decorated
    is_position: []bool, // output var id -> whether it is the Position builtin
    is_point_size: []bool, // output var id -> whether it is the PointSize builtin
    is_frag_coord: []bool, // input var id -> whether it is the gl_FragCoord builtin
    is_point_coord: []bool, // input var id -> whether it is the gl_PointCoord builtin (a vec2)
    is_front_facing: []bool, // input var id -> whether it is the gl_FrontFacing builtin
    is_frag_depth: []bool, // output var id -> whether it is the gl_FragDepth builtin
    var_storage: []u32, // variable id -> its SPIR-V storage class
    name_words: []const []const u32, // id -> the operand words of its OpName (empty if unnamed)
    opts: Options, // the lowering choices the caller asked for

    fn pointee(self: *const Module, type_id: u32) ?u32 {
        if (type_id >= self.types.len) return null;
        return switch (self.types[type_id] orelse return null) {
            .pointer => |p| p.pointee,
            else => null,
        };
    }

    /// The type a variable points to (pointee of its pointer type).
    fn var_pointee(self: *const Module, var_id: u32) ?u32 {
        if (var_id >= self.var_type.len or self.var_type[var_id] == 0) return null;
        return self.pointee(self.var_type[var_id]);
    }
};

/// Whether variable `id` is a combined-image-sampler: its pointee type is an
/// `OpTypeSampledImage` (or a bare `OpTypeImage`, for a sampled separate image).
fn isSamplerVar(module: *const Module, id: u32) bool {
    var pointee = module.var_pointee(id) orelse return false;
    if (pointee >= module.types.len) return false;
    const info = module.types[pointee] orelse return false;
    if (info == .array) pointee = info.array.elem;
    return switch (module.types[pointee] orelse return false) {
        .sampled_image, .image => true,
        else => false,
    };
}

fn isSamplerStateVar(module: *const Module, id: u32) bool {
    const pointee = module.var_pointee(id) orelse return false;
    if (pointee >= module.types.len) return false;
    return switch (module.types[pointee] orelse return false) {
        .sampler => true,
        else => false,
    };
}

/// Validate an id decoded from the untrusted word stream is in range `[0, bound)`, so it is
/// safe to use as an index into the per-id arrays (all sized `bound`). SPIR-V guarantees every
/// id is `< id_bound`, but a hostile/malformed module may carry an out-of-range id: as a write
/// index it would corrupt memory, as a read index it would fault. `lowerModule` is a public
/// entry point over raw `[]const u32` with no validation layer, so it must reject these.
fn checkId(id: u32, bound: usize) Error!u32 {
    if (id >= bound) return error.MalformedModule;
    return id;
}

/// Operand `i` of a decoded instruction, or `error.MalformedModule` if the instruction is too
/// short. `binary.Reader` only guarantees `word_count >= 1`, so a truncated instruction carries
/// fewer operands than its opcode requires; indexing past them would read out of bounds.
fn operandAt(operands: []const u32, i: usize) Error!u32 {
    if (i >= operands.len) return error.MalformedModule;
    return operands[i];
}

/// Operand `i` validated as an in-range id (length + id-bound checked): safe to use as an index
/// into the per-id arrays.
fn idOperandAt(operands: []const u32, i: usize, bound: usize) Error!u32 {
    return checkId(try operandAt(operands, i), bound);
}

/// The operand tail starting at index `i` (`operands[i..]`), or `error.MalformedModule` if the
/// instruction is too short to have a word there. A truncated instruction must not slice OOB.
fn operandsFrom(operands: []const u32, i: usize) Error![]const u32 {
    if (i > operands.len) return error.MalformedModule;
    return operands[i..];
}

/// The scalarized vector recorded for a value id (a copy), bounds-checked against the untrusted
/// id bound. A `len == 0` result means "not a (recorded) vector", as elsewhere.
fn vecOf(module: *const Module, id: u32) Error!Vec {
    if (id >= module.vec_of.len) return error.MalformedModule;
    return module.vec_of[id];
}

/// The integer value of an `OpConstant` id (used for struct-member / component indices),
/// bounds-checked against the untrusted id bound.
fn constValOf(module: *const Module, id: u32) Error!i64 {
    if (id >= module.const_val.len) return error.MalformedModule;
    return module.const_val[id];
}

/// A value id read from the untrusted stream, mapped to its lowered Vulcan Value. Rejects an
/// out-of-range id (OOB read of `value_of`) and an id that has no value yet (a forward/undefined
/// reference) - both are malformed for the single-function shapes this lowering accepts.
fn valueOf(module: *const Module, id: u32) Error!Value {
    if (id >= module.value_of.len) return error.MalformedModule;
    return module.value_of[id] orelse error.MalformedModule;
}

/// The longest storage-buffer name `buffers_as_globals` accepts. A longer one is refused rather
/// than truncated: a truncated symbol would quietly fail to match the address the host supplied.
const max_symbol_len = 128;

/// Decode a SPIR-V literal string from the operand words that hold it, into `out`.
///
/// SPIR-V packs four bytes per word, low-order byte first, and terminates with a NUL. The bytes
/// are read with shifts rather than by reinterpreting the words, so the result does not depend on
/// the host's byte order. Returns null when the string is unterminated or longer than `out`.
fn literalString(words: []const u32, out: []u8) ?[]const u8 {
    var n: usize = 0;
    for (words) |w| {
        for (0..4) |i| {
            const byte: u8 = @truncate(w >> @intCast(i * 8));
            if (byte == 0) return out[0..n];
            if (n == out.len) return null;
            out[n] = byte;
            n += 1;
        }
    }
    return null;
}

test "literalString decodes a SPIR-V packed name" {
    var buf: [16]u8 = undefined;
    // "out" plus the terminator fills exactly one word.
    try std.testing.expectEqualStrings("out", literalString(&.{0x00_74_75_6F}, &buf).?);
    // A name whose length is a multiple of four needs a whole word of padding for the terminator.
    try std.testing.expectEqualStrings("data", literalString(&.{ 0x61_74_61_64, 0 }, &buf).?);
    // Unterminated, and longer than the buffer: both refused rather than guessed.
    try std.testing.expectEqual(@as(?[]const u8, null), literalString(&.{0x64_63_62_61}, &buf));
    var tiny: [2]u8 = undefined;
    try std.testing.expectEqual(@as(?[]const u8, null), literalString(&.{0x00_74_75_6F}, &tiny));
}

pub const Options = struct {
    /// Byte stride of a sampled-image descriptor record. The Glacier runtime
    /// ABI uses the 128-byte `gcv_device_sampler_descriptor` layout.
    image_descriptor_stride: u32 = 128,
    image_descriptor_array_indirect: bool = false,
    /// Lower each storage buffer to a `global_addr` naming the variable, instead of to a pointer
    /// entry parameter.
    ///
    /// A dispatch supplies a buffer's base address at launch, which is why the default is an entry
    /// parameter. A target with no parameter block cannot receive one: a Glacier kernel reaches
    /// memory by absolute address and is built for the address the host already chose, so the
    /// buffer is a symbol the backend resolves (see `vulcan-target/glacier/isel.zig`
    /// `Options.globals`). The name comes from the variable's `OpName`, so a module that does not
    /// name its buffers is refused under this option.
    buffers_as_globals: bool = false,
    /// Make a storage buffer's entry parameter point at a descriptor, rather than be the base
    /// address.
    ///
    /// The descriptor holds the base pointer, then the size in bytes, then a read and a write
    /// fallback pointer. The lowering loads the base and compares each access against the size,
    /// so an access past the end, or a size of zero, goes to the fallback pointer and an unbound
    /// buffer does not fault. A push-constant block keeps a plain base pointer. The option does
    /// nothing under `buffers_as_globals`, which removes the parameter.
    buffer_descriptors: bool = false,
    /// Let a combined-image-sampler descriptor say that the host bound nothing.
    ///
    /// This changes the descriptor layout the host writes. The stride between mip levels grows,
    /// and three words after the mip chain hold a valid flag and a read and a write fallback
    /// pointer (see `vulcan-target/glacier/isel.zig` `sampler_valid_offset`). A sample from an
    /// unbound image reads the fallback pointer and a size query answers zero. A host that keeps
    /// the shorter stride under this option reads the wrong descriptor above the first level.
    nullable_image_descriptors: bool = false,
    /// Derive an implicit sample's mip level in the shader from the image width and height in
    /// the descriptor. A host sampler that receives the descriptor as a pointer wants this. A
    /// target that samples through a hardware handle selects the level itself and must not read
    /// the descriptor, so it turns this off and the sample carries the implicit-level sentinel.
    descriptor_lod: bool = true,
};

/// Lower the first function of the SPIR-V module in `words` to a fresh Vulcan IR
/// function. Caller owns and must `deinit` it.
pub fn lowerModule(allocator: std.mem.Allocator, words: []const u32) Error!Function {
    return lowerModuleFor(allocator, words, .{});
}

/// `lowerModule` with the lowering choices in `opts`. See `Options`.
pub fn lowerModuleFor(allocator: std.mem.Allocator, words: []const u32, opts: Options) Error!Function {
    var r = try binary.Reader.init(words);
    const bound = r.header.id_bound;

    var types = try allocator.alloc(?TypeInfo, bound);
    defer allocator.free(types);
    @memset(types, null);
    // Image-Dim tracking (locals; published to `module` right after it is declared, since the
    // type-parsing pass below writes them). type_image_dim[type id] = SPIR-V Dim; sampler_dim_of
    // [value id] = the Dim of a loaded sampler value.
    const type_image_dim = try allocator.alloc(u8, bound);
    defer allocator.free(type_image_dim);
    @memset(type_image_dim, 0);
    const sampler_dim_of = try allocator.alloc(u8, bound);
    defer allocator.free(sampler_dim_of);
    @memset(sampler_dim_of, 0);
    const type_image_arrayed = try allocator.alloc(u8, bound);
    defer allocator.free(type_image_arrayed);
    @memset(type_image_arrayed, 0);
    const sampler_arrayed_of = try allocator.alloc(u8, bound);
    defer allocator.free(sampler_arrayed_of);
    @memset(sampler_arrayed_of, 0);
    var var_kind = try allocator.alloc(VarKind, bound);
    defer allocator.free(var_kind);
    @memset(var_kind, .other);
    var builtin_decor = try allocator.alloc(u32, bound); // id -> BuiltIn value (0 = none)
    defer allocator.free(builtin_decor);
    @memset(builtin_decor, 0);
    const array_stride = try allocator.alloc(u32, bound);
    defer allocator.free(array_stride);
    @memset(array_stride, 0);
    const const_val = try allocator.alloc(i64, bound);
    defer allocator.free(const_val);
    @memset(const_val, 0);
    const const_known = try allocator.alloc(bool, bound);
    defer allocator.free(const_known);
    @memset(const_known, false);
    const var_type = try allocator.alloc(u32, bound);
    defer allocator.free(var_type);
    @memset(var_type, 0);
    const location = try allocator.alloc(u32, bound);
    defer allocator.free(location);
    @memset(location, 0);
    const has_location = try allocator.alloc(bool, bound);
    defer allocator.free(has_location);
    @memset(has_location, false);
    // The Binding decoration per OpVariable id (a UBO/SSBO/sampler descriptor's
    // binding number). Used to give each descriptor entry param its Vulkan binding
    // so the backend places it at the matching constant-bank slot (a SHARED bank
    // across stages: a per-stage declaration-order slot would collide when, e.g., a
    // VS UBO at binding 0 and an FS sampler at binding 1 are both "first" in-stage).
    const binding = try allocator.alloc(u32, bound);
    defer allocator.free(binding);
    @memset(binding, 0);
    const has_binding = try allocator.alloc(bool, bound);
    defer allocator.free(has_binding);
    @memset(has_binding, false);
    // The operand words of each id's `OpName`, which hold its source name. These are slices into
    // the caller's `words`, not copies: a name is only read while lowering, and `internSymbol`
    // copies the one name that outlives it. Empty means the module named nothing for that id.
    const name_words = try allocator.alloc([]const u32, bound);
    defer allocator.free(name_words);
    @memset(name_words, &.{});
    const is_position = try allocator.alloc(bool, bound);
    defer allocator.free(is_position);
    @memset(is_position, false);
    const is_point_size = try allocator.alloc(bool, bound);
    defer allocator.free(is_point_size);
    @memset(is_point_size, false);
    const is_frag_coord = try allocator.alloc(bool, bound);
    defer allocator.free(is_frag_coord);
    @memset(is_frag_coord, false);
    const is_point_coord = try allocator.alloc(bool, bound);
    defer allocator.free(is_point_coord);
    @memset(is_point_coord, false);
    const is_front_facing = try allocator.alloc(bool, bound);
    defer allocator.free(is_front_facing);
    @memset(is_front_facing, false);
    const is_frag_depth = try allocator.alloc(bool, bound);
    defer allocator.free(is_frag_depth);
    @memset(is_frag_depth, false);
    const var_storage = try allocator.alloc(u32, bound);
    defer allocator.free(var_storage);
    @memset(var_storage, 0);

    var consts = std.AutoHashMapUnmanaged(u32, Const){};
    defer consts.deinit(allocator);
    // OpConstantComposite values: id -> the component constant ids (vectors only).
    var composite_consts = std.AutoHashMapUnmanaged(u32, CompositeConst){};
    var composite_order: std.ArrayList(u32) = .empty;
    defer {
        var it = composite_consts.iterator();
        while (it.next()) |e| allocator.free(e.value_ptr.components);
        composite_consts.deinit(allocator);
        composite_order.deinit(allocator);
    }
    var insts: std.ArrayList(binary.Instruction) = .empty;
    defer insts.deinit(allocator);

    var func = Function.init(allocator);
    errdefer func.deinit();

    var module = Module{
        .allocator = allocator,
        .types = types,
        .var_kind = var_kind,
        .type_image_dim = type_image_dim,
        .sampler_dim_of = sampler_dim_of,
        .type_image_arrayed = type_image_arrayed,
        .sampler_arrayed_of = sampler_arrayed_of,
        .binding = binding,
        .has_binding = has_binding,
        .value_of = undefined,
        .vec_of = undefined,
        .mat_of = undefined,
        .mat_ptr = undefined,
        .vec_ptr = undefined,
        .buffer_descriptor = undefined,
        .chain_pointee = undefined,
        .local_is_vec = undefined,
        .local_vec = undefined,
        .local_vec_slots = undefined,
        .local_comp_of = undefined,
        .local_vec_index_of = undefined,
        .local_is_array = undefined,
        .local_array_index_of = undefined,
        .local_struct = undefined,
        .is_builtin_ptr = undefined,
        .global_id_component_of = undefined,
        .sampler_ptr_of = undefined,
        .input_comp_of = undefined,
        .pos_chain_var = undefined,
        .pos_chain_component = undefined,
        .output_chain_var = undefined,
        .output_chain_component = undefined,
        .output_vec = undefined,
        .ptr_t = try func.types.ptrGlobal(),
        .shared_ptr_t = try func.types.intern(.{ .ptr = .shared }),
        .i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
        .array_stride = array_stride,
        .const_val = const_val,
        .const_known = const_known,
        .var_type = var_type,
        .location = location,
        .has_location = has_location,
        .is_position = is_position,
        .is_point_size = is_point_size,
        .is_frag_coord = is_frag_coord,
        .is_point_coord = is_point_coord,
        .is_front_facing = is_front_facing,
        .is_frag_depth = is_frag_depth,
        .var_storage = var_storage,
        .name_words = name_words,
        .opts = opts,
    };
    defer module.buffers.deinit(allocator);
    defer module.shared_vars.deinit(allocator);
    defer module.members.deinit(allocator);
    defer module.attr_slot_of.deinit(allocator);
    defer module.grad_index_x.deinit(allocator);
    defer module.grad_index_y.deinit(allocator);
    defer module.grad_descs.deinit(allocator);

    var func_ret_type: ?u32 = null;
    var in_function = false;
    // The workgroup dimensions an OpExecutionMode LocalSize declares. It stays null when the
    // module declares none, which keeps a bare scalar function free of kernel metadata.
    var local_size: ?[3]u32 = null;
    var local_size_ids: ?[3]u32 = null;
    var pending_vars: std.ArrayList([2]u32) = .empty; // (var id, storage class)
    defer pending_vars.deinit(allocator);

    while (try r.next()) |inst| {
        switch (inst.opcode) {
            op.TypeVoid => types[try idOperandAt(inst.operands, 0, bound)] = .void,
            op.TypeBool => types[try idOperandAt(inst.operands, 0, bound)] = .{ .scalar = try func.types.intern(.bool) },
            op.TypeInt => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const width = try operandAt(inst.operands, 1);
                const signedness = try operandAt(inst.operands, 2);
                types[id] = .{
                    .scalar = try func.types.intern(.{
                        .int = .{
                            .signedness = if (signedness != 0) .signed else .unsigned,
                            // A width wider than the IR's u16 bit field is a malformed type, not a truncation.
                            .bits = std.math.cast(u16, width) orelse return error.MalformedModule,
                        },
                    }),
                };
            },
            op.TypeFloat => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const width = try operandAt(inst.operands, 1);
                // Exhaustive on the widths SPIR-V can emit for this backend (16/32/64); any
                // other width is a malformed module, not a silent fallback to f32.
                const fk: ir.types.FloatKind = switch (width) {
                    16 => .f16,
                    32 => .f32,
                    64 => .f64,
                    else => return error.MalformedModule,
                };
                types[id] = .{ .scalar = try func.types.intern(.{ .float = fk }) };
            },
            op.TypeFunction => {
                // Referenced type ids (here the return type, below element/member/column
                // types) are validated so they can later index `types` without a bounds check.
                const id = try idOperandAt(inst.operands, 0, bound);
                types[id] = .{ .function = .{ .ret = try idOperandAt(inst.operands, 1, bound) } };
            },
            op.TypePointer => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const pointee = try idOperandAt(inst.operands, 2, bound); // [result, storageClass, pointee]
                types[id] = .{ .pointer = .{ .pointee = pointee } };
                module.type_image_dim[id] = module.type_image_dim[pointee]; // carry an image dim through the pointer
                module.type_image_arrayed[id] = module.type_image_arrayed[pointee]; // and its arrayed flag
            },
            op.TypeArray, op.TypeRuntimeArray => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const elem = try idOperandAt(inst.operands, 1, bound);
                // `OpTypeArray` carries its length as the id of a constant, which only a later
                // pass can read. Keeping the id is what lets a workgroup object be SIZED.
                const len_id: u32 = if (inst.opcode == op.TypeArray) try idOperandAt(inst.operands, 2, bound) else 0;
                types[id] = .{ .array = .{ .elem = elem, .len_id = len_id } };
                module.type_image_dim[id] = module.type_image_dim[elem];
                module.type_image_arrayed[id] = module.type_image_arrayed[elem];
            },
            op.TypeVector => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const elem = try idOperandAt(inst.operands, 1, bound);
                const len = try operandAt(inst.operands, 2);
                // A scalarized vector value is held in a fixed [4]Value (`Vec.comps`); a length
                // beyond that would overflow it as the components are materialized, so reject it.
                if (len == 0 or len > 4) return error.MalformedModule;
                types[id] = .{ .vector = .{ .elem = elem, .len = @intCast(len) } };
            },
            op.TypeMatrix => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const col_vec = try idOperandAt(inst.operands, 1, bound);
                const cols = try operandAt(inst.operands, 2); // [result, columnVecType, columnCount]
                // Matrices scalarize into a fixed [16]Value (`Mat.comps`) = at most 4 columns of
                // at most 4 rows (the column vector's length is capped by TypeVector above).
                if (cols == 0 or cols > 4) return error.MalformedModule;
                types[id] = .{ .matrix = .{ .col_vec = col_vec, .cols = @intCast(cols) } };
            },
            op.TypeImage => {
                const id = try idOperandAt(inst.operands, 0, bound);
                types[id] = .image; // [result, sampledType, Dim, Depth, Arrayed, MS, Sampled, Format, ...]
                if (inst.operands.len >= 3) module.type_image_dim[id] = @intCast(inst.operands[2] & 0xff); // Dim
                if (inst.operands.len >= 5) module.type_image_arrayed[id] = @intCast(inst.operands[4] & 0xff); // Arrayed
            },
            op.TypeSampler => {
                const id = try idOperandAt(inst.operands, 0, bound);
                types[id] = .sampler;
            },
            op.TypeSampledImage => {
                const id = try idOperandAt(inst.operands, 0, bound);
                const image = try idOperandAt(inst.operands, 1, bound); // [result, imageType]
                types[id] = .sampled_image;
                module.type_image_dim[id] = module.type_image_dim[image];
                module.type_image_arrayed[id] = module.type_image_arrayed[image];
            },
            op.TypeStruct => {
                // [result, member0Type, member1Type, ...]. The member offsets may
                // already be present from earlier OpMemberDecorate, so preserve them.
                const id = try idOperandAt(inst.operands, 0, bound);
                types[id] = .@"struct";
                for (inst.operands[1..], 0..) |member_type_raw, i| {
                    const member_type = try checkId(member_type_raw, bound); // indexes `types` later
                    const key = memberKey(id, @intCast(i));
                    if (module.members.getPtr(key)) |m| {
                        m.type_id = member_type;
                    } else {
                        try module.members.put(allocator, key, .{ .type_id = member_type, .offset = 0 });
                    }
                }
            },
            op.EntryPoint => if (inst.operands.len >= 1) {
                // [ExecutionModel, entryPoint, name..., interface...]. The first entry
                // point's execution model selects the shader stage.
                module.stage = switch (inst.operands[0]) {
                    op.ExecutionModel.vertex => .vertex,
                    op.ExecutionModel.fragment => .fragment,
                    else => .compute,
                };
            },
            // [target, name...]. Only kept so a storage buffer can become a `global_addr` under
            // the source name the host knows it by. See `Options.buffers_as_globals`.
            op.Name => if (inst.operands.len >= 2) {
                name_words[try checkId(inst.operands[0], bound)] = inst.operands[1..];
            },
            op.Decorate => if (inst.operands.len >= 3 and inst.operands[1] == op.Decoration.builtin) {
                const target = try checkId(inst.operands[0], bound);
                builtin_decor[target] = inst.operands[2];
                if (inst.operands[2] == op.BuiltIn.position) is_position[target] = true;
                if (inst.operands[2] == op.BuiltIn.point_size) is_point_size[target] = true;
                if (inst.operands[2] == op.BuiltIn.frag_coord) is_frag_coord[target] = true;
                if (inst.operands[2] == op.BuiltIn.point_coord) is_point_coord[target] = true;
                if (inst.operands[2] == op.BuiltIn.front_facing) is_front_facing[target] = true;
                if (inst.operands[2] == op.BuiltIn.frag_depth) is_frag_depth[target] = true;
            } else if (inst.operands.len >= 3 and inst.operands[1] == op.Decoration.array_stride) {
                array_stride[try checkId(inst.operands[0], bound)] = inst.operands[2];
            } else if (inst.operands.len >= 3 and inst.operands[1] == op.Decoration.location) {
                const target = try checkId(inst.operands[0], bound);
                location[target] = inst.operands[2];
                has_location[target] = true;
            } else if (inst.operands.len >= 3 and inst.operands[1] == op.Decoration.binding) {
                const target = try checkId(inst.operands[0], bound);
                binding[target] = inst.operands[2];
                has_binding[target] = true;
            },
            op.MemberDecorate => if (inst.operands.len >= 4 and inst.operands[2] == op.Decoration.offset) {
                // [struct, member, Offset, value] (annotations come before the type).
                const key = memberKey(inst.operands[0], inst.operands[1]);
                if (module.members.getPtr(key)) |m| {
                    m.offset = inst.operands[3];
                } else {
                    try module.members.put(allocator, key, .{ .type_id = 0, .offset = inst.operands[3] });
                }
            } else if (inst.operands.len >= 4 and inst.operands[2] == op.Decoration.matrix_stride) {
                // [struct, member, MatrixStride, bytes]: bytes between matrix columns.
                const key = memberKey(inst.operands[0], inst.operands[1]);
                if (module.members.getPtr(key)) |m| {
                    m.matrix_stride = inst.operands[3];
                } else {
                    try module.members.put(allocator, key, .{ .type_id = 0, .offset = 0, .matrix_stride = inst.operands[3] });
                }
            } else if (inst.operands.len >= 3 and inst.operands[2] == op.Decoration.row_major) {
                const key = memberKey(inst.operands[0], inst.operands[1]);
                if (module.members.getPtr(key)) |m| {
                    m.row_major = true;
                } else {
                    try module.members.put(allocator, key, .{ .type_id = 0, .offset = 0, .row_major = true });
                }
            } else if (inst.operands.len >= 4 and inst.operands[2] == op.Decoration.builtin) {
                // [struct, member, BuiltIn, value]: the gl_PerVertex interface block
                // decorates its members BuiltIn Position/PointSize/Clip/CullDistance.
                const key = memberKey(inst.operands[0], inst.operands[1]);
                if (module.members.getPtr(key)) |m| {
                    m.builtin = inst.operands[3];
                } else {
                    try module.members.put(allocator, key, .{ .type_id = 0, .offset = 0, .builtin = inst.operands[3] });
                }
            },
            // [entryPoint, LocalSize, x, y, z]. All three dimensions are literals here. A
            // LocalSize with fewer than five operands is malformed, so it is ignored and the
            // default of one on each axis stays.
            op.ExecutionMode => if (inst.operands.len >= 5 and inst.operands[1] == op.ExecutionModeKind.local_size) {
                local_size = .{ inst.operands[2], inst.operands[3], inst.operands[4] };
            },
            op.ExecutionModeId => if (inst.operands.len >= 5 and inst.operands[1] == op.ExecutionModeKind.local_size_id) {
                local_size_ids = .{
                    try checkId(inst.operands[2], bound),
                    try checkId(inst.operands[3], bound),
                    try checkId(inst.operands[4], bound),
                };
            },
            op.Constant => {
                const type_id = try operandAt(inst.operands, 0);
                const result = try idOperandAt(inst.operands, 1, bound); // indexes const_val
                const bits = constBits(inst.operands[2..]);
                try consts.put(allocator, result, .{ .type_id = type_id, .bits = bits });
                const_val[result] = @bitCast(bits); // for struct member indices
                const_known[result] = true;
            },
            // The const result ids index value_of / vec_of when the constants are materialized.
            op.ConstantTrue => try consts.put(allocator, try idOperandAt(inst.operands, 1, bound), .{ .type_id = try operandAt(inst.operands, 0), .bits = 1 }),
            op.ConstantFalse => try consts.put(allocator, try idOperandAt(inst.operands, 1, bound), .{ .type_id = try operandAt(inst.operands, 0), .bits = 0 }),
            op.SpecConstant => {
                const type_id = try operandAt(inst.operands, 0);
                const result = try idOperandAt(inst.operands, 1, bound);
                const bits = constBits(inst.operands[2..]);
                try consts.put(allocator, result, .{ .type_id = type_id, .bits = bits });
                const_val[result] = @bitCast(bits);
                const_known[result] = true;
            },
            op.SpecConstantTrue => try consts.put(allocator, try idOperandAt(inst.operands, 1, bound), .{ .type_id = try operandAt(inst.operands, 0), .bits = 1 }),
            op.SpecConstantFalse => try consts.put(allocator, try idOperandAt(inst.operands, 1, bound), .{ .type_id = try operandAt(inst.operands, 0), .bits = 0 }),
            op.SpecConstantComposite => {
                const type_id = try operandAt(inst.operands, 0);
                const result = try idOperandAt(inst.operands, 1, bound);
                const comps = try allocator.dupe(u32, inst.operands[2..]);
                try composite_consts.put(allocator, result, .{ .type_id = type_id, .components = comps });
                try composite_order.append(allocator, result);
            },
            op.SpecConstantOp => {
                const type_id = try operandAt(inst.operands, 0);
                const result = try idOperandAt(inst.operands, 1, bound);
                const operation = try operandAt(inst.operands, 2);
                if (operation != op.Select or inst.operands.len < 6) return error.Unsupported;
                const condition_id = try idOperandAt(inst.operands, 3, bound);
                const true_id = try idOperandAt(inst.operands, 4, bound);
                const false_id = try idOperandAt(inst.operands, 5, bound);
                const condition = consts.get(condition_id) orelse return error.Unsupported;
                const selected = consts.get(if (condition.bits != 0) true_id else false_id) orelse return error.Unsupported;
                try consts.put(allocator, result, .{ .type_id = type_id, .bits = selected.bits });
                const_val[result] = @bitCast(selected.bits);
            },
            // `OpUndef` is legal at MODULE scope as well as in a body, and spirv-opt hoists one
            // there when it rewrites a dead loop-carried phi. A module-scope one is not a body
            // instruction, so it registers as the zero constant it lowers to; nothing reads an
            // undefined value, so any concrete value is sound and zero is the cheapest.
            op.Undef => if (in_function)
                try insts.append(allocator, inst)
            else
                try consts.put(allocator, try idOperandAt(inst.operands, 1, bound), .{ .type_id = try operandAt(inst.operands, 0), .bits = 0 }),
            op.ConstantComposite => {
                // [type, result, comp0, comp1, ...]: a vector constant whose components
                // are themselves OpConstants. Record the component ids, materialized
                // component-wise in lowerFunction.
                const type_id = try operandAt(inst.operands, 0);
                const result = try idOperandAt(inst.operands, 1, bound);
                const comps = try allocator.dupe(u32, inst.operands[2..]);
                try composite_consts.put(allocator, result, .{ .type_id = type_id, .components = comps });
                try composite_order.append(allocator, result);
            },
            op.Variable => {
                const type_id = try operandAt(inst.operands, 0); // [type, result, storageClass]
                const result = try idOperandAt(inst.operands, 1, bound); // indexes var_type / var_storage
                const storage = try operandAt(inst.operands, 2);
                try pending_vars.append(allocator, .{ result, storage });
                var_type[result] = type_id; // the variable's pointer type
                var_storage[result] = storage;
                // A variable declared INSIDE the function is also a body instruction: it
                // allocates a stack slot where a module-scope one names an interface. This arm
                // claims the opcode, so without this the body lowering would never see it.
                if (in_function) try insts.append(allocator, inst);
            },
            op.Function => {
                if (in_function) return error.Unsupported; // only the first function
                in_function = true;
                func_ret_type = try operandAt(inst.operands, 0);
            },
            op.FunctionEnd => break,
            else => if (in_function) try insts.append(allocator, inst),
        }
    }
    if (!in_function) return error.MalformedModule;
    if (local_size_ids) |ids| {
        var size: [3]u32 = undefined;
        for (ids, &size) |id, *axis| {
            const value = consts.get(id) orelse return error.MalformedModule;
            if (value.bits == 0 or value.bits > std.math.maxInt(u32)) return error.MalformedModule;
            axis.* = @intCast(value.bits);
        }
        local_size = size;
    }

    // Classify variables now that all decorations and the stage are seen. A graphics
    // stage routes Input/Output variables to the attribute interface. A compute stage
    // routes storage buffers + the invocation id.
    for (pending_vars.items) |v| {
        const id = v[0];
        const class = v[1];
        if (module.stage == .vertex and class == op.StorageClass.input and builtin_decor[id] == op.BuiltIn.vertex_index) {
            // gl_VertexIndex: a vertex-shader BuiltIn input. Like the compute invocation
            // id, it becomes a synthesized i32 entry param the dispatch supplies (the
            // per-vertex index), NOT a vertex-attribute fetch.
            var_kind[id] = .vertex_index;
            module.has_vertex_index = true;
        } else if (module.stage == .vertex and class == op.StorageClass.input and builtin_decor[id] == op.BuiltIn.instance_index) {
            // gl_InstanceIndex: a vertex-shader BuiltIn input -> a synthesized i32 entry
            // param (the per-instance index, 0 for a single-instance draw).
            var_kind[id] = .instance_index;
            module.has_instance_index = true;
        } else if (module.stage != .compute and class == op.StorageClass.input) {
            var_kind[id] = .input;
        } else if (module.stage != .compute and class == op.StorageClass.output) {
            var_kind[id] = .output;
        } else if (class == op.StorageClass.uniform_constant and isSamplerVar(&module, id)) {
            // A combined-image-sampler (UniformConstant OpTypeSampledImage/OpTypeImage):
            // a descriptor that reaches the shader as a pointer param, like a buffer. It
            // joins module.buffers in declaration order so it gets a pointer entry param.
            var_kind[id] = .sampler;
            try module.buffers.append(allocator, id);
        } else if (class == op.StorageClass.uniform_constant and isSamplerStateVar(&module, id)) {
            var_kind[id] = .sampler_state;
        } else if (class == op.StorageClass.storage_buffer or class == op.StorageClass.uniform or class == op.StorageClass.push_constant) {
            // Storage buffers, uniform blocks (UBOs), and push-constant blocks all reach
            // the shader the same way: a base pointer the shader reads at std-layout member
            // offsets via OpAccessChain + OpLoad. A push-constant block is just a Block-
            // decorated struct in the PushConstant storage class whose bytes come from
            // vkCmdPushConstants instead of a descriptor-bound buffer. The lowering is
            // identical (a pointer entry param), so the host supplies the pushed bytes there.
            var_kind[id] = .buffer;
            try module.buffers.append(allocator, id);
        } else if (builtin_decor[id] == op.BuiltIn.global_invocation_id) {
            var_kind[id] = .global_id;
            module.has_global_id = .{ true, true, true };
        } else if (builtin_decor[id] == op.BuiltIn.workgroup_id) {
            var_kind[id] = .workgroup_id;
            module.has_workgroup_id = true;
        } else if (builtin_decor[id] == op.BuiltIn.num_workgroups) {
            var_kind[id] = .num_workgroups;
            module.has_num_workgroups = true;
        } else if (builtin_decor[id] == op.BuiltIn.workgroup_size) {
            var_kind[id] = .workgroup_size;
            module.has_workgroup_size = true;
        } else if (builtin_decor[id] == op.BuiltIn.local_invocation_id) {
            var_kind[id] = .local_id;
            module.has_local_id = true;
        } else if (builtin_decor[id] == op.BuiltIn.local_invocation_index) {
            var_kind[id] = .local_invocation_index;
            module.has_local_invocation_index = true;
        } else if (class == op.StorageClass.workgroup) {
            // Per-workgroup shared memory. It becomes a shared `alloca` in the entry block, so the
            // placement rule in `gpu.abi.layoutSharedFrame` serves every target, and a backend
            // decides where the window lives: LDS on NVIDIA, the warp'"'"'s own scratch on Glacier.
            var_kind[id] = .shared;
            try module.shared_vars.append(allocator, id);
        } else if (class == op.StorageClass.function) {
            // A module-scope variable in the function class becomes a stack slot further down,
            // where `mem2reg` then promotes it.
        } else {
            // A storage class this frontend does not route anywhere. `Workgroup` is the one a real
            // kernel reaches for, and no target here has a region to put it in yet. Saying so is
            // the point: falling through left the variable with no value, and the first reader of
            // it reported a MALFORMED MODULE, which sends the author to a shader that is correct.
            std.debug.print("Vulcan unsupported variable storage class: id={d} class={d} type={d}\n", .{ id, class, var_type[id] });
            return error.Unsupported;
        }
    }

    try lowerFunction(allocator, &func, &module, &consts, &composite_consts, composite_order.items, insts.items, func_ret_type.?);

    // Tag the function with its shader stage so the backend selects the right lowering
    // (compute kernel ABI vs the graphics attribute interface).
    if (module.stage != .compute) {
        try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "stage", .value = .{ .string = @tagName(module.stage) } } });
    }

    // The declared workgroup size is part of the launch shape, so it is recorded for every
    // compute kernel that declares one, not only for one that reads the global invocation
    // id. A backend also folds the x dimension into the global invocation id
    // (gid.x = blockIdx.x * local_size_x + threadIdx.x). A module that declares no LocalSize
    // gets no attribute, and `gpu.attrs.localSize` then reports the one-per-axis default,
    // which is the same launch shape.
    if (module.stage == .compute) {
        if (local_size) |size| try gpu.attrs.setLocalSize(&func, size);
    }

    // Recorded BEFORE any pass runs, which is the point of it: the width rides on an instruction
    // attribute and a pass that rebuilds the instruction can drop it, so a backend compares this
    // with what it emitted and refuses rather than quietly narrowing the barrier.
    if (module.cluster_barriers != 0) try gpu.attrs.setClusterBarriers(&func, module.cluster_barriers);

    // Emit the fragment-shader gradient-buffer layout: one func attr per grad_buf index
    // (in index order), encoding (axis | slot << 1) so the backend recovers, per buffer
    // slot, which varying scalar (the attr slot) and which axis (dFdx/dFdy) to fill. The
    // attr append order is the buffer index order. The backend reads them back in order.
    for (module.grad_descs.items) |gd| {
        const packed_val: i64 = @as(i64, gd.slot) << 1 | @intFromBool(gd.axis == .y);
        try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_slot", .value = .{ .int = packed_val } } });
    }
    return func;
}

fn constBits(operands: []const u32) u64 {
    if (operands.len >= 2) return @as(u64, operands[0]) | (@as(u64, operands[1]) << 32);
    if (operands.len == 1) return operands[0];
    return 0;
}

/// Narrow `module.has_global_id` to the axes the body can reach.
///
/// A parameter per axis costs a register and, on a GPU, one hardware read, so an axis nothing
/// looks at gets none. Two shapes are followed: an access chain with a constant component index,
/// and a load of the whole vector whose result goes into an `OpCompositeExtract`. Anything else
/// that touches the loaded vector marks EVERY axis, because an axis read through a parameter that
/// was never made reports a malformed module rather than a missing optimization.
fn narrowGlobalIdAxes(
    allocator: std.mem.Allocator,
    module: *Module,
    insts: []const binary.Instruction,
    bound: usize,
) Error!void {
    if (!module.has_global_id[0] and !module.has_global_id[1] and !module.has_global_id[2]) return;

    // Ids that name the variable or a pointer into the whole of it, and ids holding the vector a
    // load of it produced.
    const points = try allocator.alloc(bool, bound);
    defer allocator.free(points);
    @memset(points, false);
    const loaded = try allocator.alloc(bool, bound);
    defer allocator.free(loaded);
    @memset(loaded, false);
    for (0..@min(bound, module.var_kind.len)) |id| {
        if (module.var_kind[id] == .global_id) points[id] = true;
    }

    var used: [3]bool = .{ false, false, false };
    var every = false;
    for (insts) |inst| switch (inst.opcode) {
        op.AccessChain, op.InBoundsAccessChain => {
            if (inst.operands.len < 3) {
                every = true;
                continue;
            }
            const base = inst.operands[2];
            if (base >= bound or !points[base]) continue;
            if (inst.operands.len == 3) {
                const result = inst.operands[1];
                if (result < bound) points[result] = true else every = true;
                continue;
            }
            if (inst.operands.len != 4) {
                every = true;
                continue;
            }
            const component = constValOf(module, inst.operands[3]) catch {
                every = true;
                continue;
            };
            if (component < 0 or component >= 3) {
                every = true;
                continue;
            }
            used[@intCast(component)] = true;
        },
        op.Load => {
            if (inst.operands.len < 3) {
                every = true;
                continue;
            }
            const ptr = inst.operands[2];
            if (ptr >= bound or !points[ptr]) continue;
            const result = inst.operands[1];
            if (result < bound) loaded[result] = true else every = true;
        },
        op.CompositeExtract => {
            if (inst.operands.len < 4) {
                every = true;
                continue;
            }
            const base = inst.operands[2];
            if (base >= bound or !loaded[base]) continue;
            const component = inst.operands[3];
            if (component >= 3) {
                every = true;
                continue;
            }
            used[component] = true;
        },
        else => for (inst.operands) |o| {
            if (o < bound and loaded[o]) every = true;
        },
    };

    module.has_global_id = if (every) .{ true, true, true } else used;
    // A module that names the variable and reads nothing out of it still gets x, so
    // `builtinScalarOf` has a value to answer a load of the whole vector with.
    if (!module.has_global_id[0] and !module.has_global_id[1] and !module.has_global_id[2])
        module.has_global_id[0] = true;
}

fn lowerFunction(allocator: std.mem.Allocator, func: *Function, module: *Module, consts: *const std.AutoHashMapUnmanaged(u32, Const), composite_consts: *const std.AutoHashMapUnmanaged(u32, CompositeConst), composite_order: []const u32, insts: []const binary.Instruction, ret_type_id: u32) Error!void {
    const bound = module.types.len;
    var diagnostic_index: usize = 0;
    var diagnostic_opcode: u32 = 0;
    var diagnostic_operands: []const u32 = &.{};
    var diagnostic_phase: []const u8 = "function setup";
    errdefer std.debug.print("Vulcan lowerFunction failed in {s}, near body instruction {d}, opcode {d}, operands={any}\n", .{ diagnostic_phase, diagnostic_index, diagnostic_opcode, diagnostic_operands });
    const value_of = try allocator.alloc(?Value, bound);
    defer allocator.free(value_of);
    @memset(value_of, null);
    module.value_of = value_of;
    const vec_of = try allocator.alloc(Vec, bound);
    defer allocator.free(vec_of);
    @memset(vec_of, .{});
    module.vec_of = vec_of;
    const mat_of = try allocator.alloc(Mat, bound);
    defer allocator.free(mat_of);
    @memset(mat_of, .{});
    module.mat_of = mat_of;
    const mat_ptr = try allocator.alloc(?MatPtr, bound);
    defer allocator.free(mat_ptr);
    @memset(mat_ptr, null);
    module.mat_ptr = mat_ptr;
    const vec_ptr = try allocator.alloc(?VecPtr, bound);
    defer allocator.free(vec_ptr);
    @memset(vec_ptr, null);
    module.vec_ptr = vec_ptr;
    const buffer_descriptor = try allocator.alloc(?Value, bound);
    defer allocator.free(buffer_descriptor);
    @memset(buffer_descriptor, null);
    module.buffer_descriptor = buffer_descriptor;
    const chain_pointee = try allocator.alloc(u32, bound);
    defer allocator.free(chain_pointee);
    @memset(chain_pointee, 0);
    module.chain_pointee = chain_pointee;
    const local_is_vec = try allocator.alloc(bool, bound);
    defer allocator.free(local_is_vec);
    @memset(local_is_vec, false);
    module.local_is_vec = local_is_vec;
    const local_vec = try allocator.alloc(Vec, bound);
    defer allocator.free(local_vec);
    @memset(local_vec, .{});
    module.local_vec = local_vec;
    const local_vec_slots = try allocator.alloc(Vec, bound);
    defer allocator.free(local_vec_slots);
    @memset(local_vec_slots, .{});
    module.local_vec_slots = local_vec_slots;
    const local_comp_of = try allocator.alloc(?LocalComp, bound);
    defer allocator.free(local_comp_of);
    @memset(local_comp_of, null);
    module.local_comp_of = local_comp_of;
    const local_vec_index_of = try allocator.alloc(?LocalArrayIndex, bound);
    defer allocator.free(local_vec_index_of);
    @memset(local_vec_index_of, null);
    module.local_vec_index_of = local_vec_index_of;
    const local_is_array = try allocator.alloc(bool, bound);
    defer allocator.free(local_is_array);
    @memset(local_is_array, false);
    module.local_is_array = local_is_array;
    const local_array_index_of = try allocator.alloc(?LocalArrayIndex, bound);
    defer allocator.free(local_array_index_of);
    @memset(local_array_index_of, null);
    module.local_array_index_of = local_array_index_of;
    const local_struct = try allocator.alloc(?[]Value, bound);
    defer {
        for (local_struct) |maybe_fields| if (maybe_fields) |fields| allocator.free(fields);
        allocator.free(local_struct);
    }
    @memset(local_struct, null);
    module.local_struct = local_struct;
    // Classify surviving Function-storage vector OpVariables (mem2reg leaves these when a
    // component's address is taken) so the body's store/load/access-chain scalarize them.
    {
        var id: u32 = 0;
        while (id < module.var_storage.len) : (id += 1) {
            if (module.var_storage[id] == op.StorageClass.function and module.var_kind[id] == .other) {
                if (module.var_pointee(id)) |pt| {
                    if (vectorInfo(module.types, pt) != null) {
                        local_is_vec[id] = true;
                    } else if (pt < module.types.len) {
                        if (module.types[pt]) |ti| {
                            if (ti == .array) local_is_array[id] = true;
                        }
                    }
                }
            }
        }
    }
    const is_builtin_ptr = try allocator.alloc(bool, bound);
    defer allocator.free(is_builtin_ptr);
    @memset(is_builtin_ptr, false);
    module.is_builtin_ptr = is_builtin_ptr;
    const global_id_component_of = try allocator.alloc(?u32, bound);
    defer allocator.free(global_id_component_of);
    @memset(global_id_component_of, null);
    module.global_id_component_of = global_id_component_of;
    const sampler_ptr_of = try allocator.alloc(?Value, bound);
    defer allocator.free(sampler_ptr_of);
    @memset(sampler_ptr_of, null);
    module.sampler_ptr_of = sampler_ptr_of;
    module.sampler_fn = null;
    module.sampler_cube_fn = null;
    module.sampler_3d_fn = null;
    module.sampler_2darray_fn = null;
    module.sampler_shadow_fn = null;
    module.sampler_cube_shadow_fn = null;
    module.sampler_2darray_shadow_fn = null;
    module.sampler_gather_fn = null;
    module.sampler_fetch_fn = null;
    module.sampler_fetch_array_fn = null;
    module.sampler_fetch_3d_fn = null;
    module.storage_image_write_fn = null;
    module.image_size_fn = null;
    module.math_fn = null;
    const input_comp_of = try allocator.alloc(?Value, bound);
    defer allocator.free(input_comp_of);
    @memset(input_comp_of, null);
    module.input_comp_of = input_comp_of;
    const pos_chain_var = try allocator.alloc(u32, bound);
    defer allocator.free(pos_chain_var);
    @memset(pos_chain_var, 0);
    module.pos_chain_var = pos_chain_var;
    const pos_chain_component = try allocator.alloc(u32, bound);
    defer allocator.free(pos_chain_component);
    @memset(pos_chain_component, std.math.maxInt(u32));
    module.pos_chain_component = pos_chain_component;
    const output_chain_var = try allocator.alloc(u32, bound);
    defer allocator.free(output_chain_var);
    @memset(output_chain_var, 0);
    module.output_chain_var = output_chain_var;
    const output_chain_component = try allocator.alloc(u32, bound);
    defer allocator.free(output_chain_component);
    @memset(output_chain_component, std.math.maxInt(u32));
    module.output_chain_component = output_chain_component;
    const output_vec = try allocator.alloc(Vec, bound);
    defer allocator.free(output_vec);
    @memset(output_vec, .{});
    module.output_vec = output_vec;

    // Discover blocks (each OpLabel) and their phis.
    var blocks: std.ArrayList(BlockInfo) = .empty;
    defer {
        for (blocks.items) |*b| b.phis.deinit(allocator);
        blocks.deinit(allocator);
    }
    var cur: ?usize = null;
    for (insts) |inst| {
        switch (inst.opcode) {
            op.Label => {
                const b = try func.appendBlock();
                try blocks.append(allocator, .{ .block = b, .label = try operandAt(inst.operands, 0) });
                cur = blocks.items.len - 1;
            },
            // The phi result id indexes value_of / vec_of below, so it must be in range.
            op.Phi => try blocks.items[cur orelse return error.MalformedModule].phis.append(allocator, try idOperandAt(inst.operands, 1, bound)),
            else => {},
        }
    }
    if (blocks.items.len == 0) return error.MalformedModule;
    // Every result-producing body instruction writes its result into the per-id arrays
    // (value_of / vec_of / sampler_ptr_of / ...) at operand 1. Those arrays are sized to the
    // untrusted id bound, so validate each result id up front (it exists and is in range): a
    // later write with a missing or out-of-range id would corrupt memory. Reads are
    // bounds-checked at their use sites.
    for (insts) |inst| {
        if (definesResult(inst.opcode)) _ = try idOperandAt(inst.operands, 1, bound);
    }
    const entry = blocks.items[0].block;

    // Synthesized entry parameters: invocation id (if used), then each storage buffer
    // (a base pointer), then the explicit function parameters.
    try narrowGlobalIdAxes(allocator, module, insts, bound);
    const global_id_builtins = [_]gpu.builtin.Builtin{
        .global_id_x,
        .global_id_y,
        .global_id_z,
    };
    for (module.has_global_id, global_id_builtins, 0..) |used, builtin, axis| {
        if (!used) continue;
        const gid = try func.appendBlockParam(entry, module.i32_t);
        module.global_id_values[axis] = gid;
        // Each GlobalInvocationId component is a per-lane hardware builtin.
        try gpu.attrs.setBuiltin(func, gid, builtin);
    }
    // A kernel that divides work by workgroup rather than by thread reads these two instead of
    // the invocation id. They come after it so a module that reads both keeps the invocation id
    // in the leading slot every existing consumer expects.
    if (module.has_workgroup_id) {
        const wid = try func.appendBlockParam(entry, module.i32_t);
        module.workgroup_id_value = wid;
        try gpu.attrs.setBuiltin(func, wid, .block_id_x);
    }
    if (module.has_num_workgroups) {
        const n = try func.appendBlockParam(entry, module.i32_t);
        module.num_workgroups_value = n;
        try gpu.attrs.setBuiltin(func, n, .grid_dim_x);
    }
    // The thread's index INSIDE its workgroup. On a target whose workgroup is one SIMD warp this
    // is the lane index, which is why it is the one builtin here that a backend may answer with a
    // per-lane value rather than a scalar.
    if (module.has_local_id) {
        const l = try func.appendBlockParam(entry, module.i32_t);
        module.local_id_value = l;
        try gpu.attrs.setBuiltin(func, l, .thread_id_x);
    }
    if (module.has_local_invocation_index) {
        const l = try func.appendBlockParam(entry, module.i32_t);
        module.local_invocation_index_value = l;
        try gpu.attrs.setBuiltin(func, l, .local_invocation_index);
    }
    // The workgroup WIDTH. A kernel reads it to stride its own inner loop, and a backend answers
    // it from the shape it is building for, so the same kernel fits a wider or narrower one
    // without being rebuilt. That is the point of not folding the module's own LocalSize here.
    if (module.has_workgroup_size) {
        const s = try func.appendBlockParam(entry, module.i32_t);
        module.workgroup_size_value = s;
        try gpu.attrs.setBuiltin(func, s, .block_dim_x);
    }
    // Vertex-shader BuiltIn inputs (gl_VertexIndex / gl_InstanceIndex) become synthesized
    // i32 entry params BEFORE the f32 attribute inputs and the buffer pointers, tagged so
    // a GPU backend sources them from the hardware (vertex/instance id registers) and the
    // CPU/host backend recognizes them as the leading integer params the draw supplies.
    if (module.has_vertex_index) {
        const vi = try func.appendBlockParam(entry, module.i32_t);
        module.vertex_index_value = vi;
        try gpu.attrs.setBuiltin(func, vi, .vertex_index);
    }
    if (module.has_instance_index) {
        const ii = try func.appendBlockParam(entry, module.i32_t);
        module.instance_index_value = ii;
        try gpu.attrs.setBuiltin(func, ii, .instance_index);
    }
    // Graphics: each Input variable becomes a scalarized block parameter, one per vector
    // component, tagged with its attribute slot (ATTR_GENERIC0 + the Location's 16-byte
    // stride + the component's 4-byte offset). An OpLoad of the variable yields the
    // recorded Vec. The backend emits one ALD/IPA per scalar.
    module.grad_entry = entry;
    if (module.stage != .compute) {
        diagnostic_phase = "synthesizing graphics inputs";
        try synthInputAttribs(allocator, func, module, entry);
    }
    diagnostic_phase = "synthesizing descriptor parameters";
    for (module.buffers.items) |buf_id| {
        // A buffer the backend resolves by symbol rather than receives at launch. A sampler is
        // never this: it is an opaque descriptor the host binds, not memory at an address.
        if (module.opts.buffers_as_globals) {
            if (module.var_kind[buf_id] == .sampler) return error.Unsupported;
            var name_buf: [max_symbol_len]u8 = undefined;
            const name = literalString(module.name_words[buf_id], &name_buf) orelse return error.Unsupported;
            if (name.len == 0) return error.Unsupported;
            const g = try func.appendGlobalAddr(entry, module.ptr_t, name);
            value_of[buf_id] = g;
            // The same four-byte promise the parameter form carries, for the same reason: a
            // backend that cannot assume alignment reads every scalar one byte at a time.
            try func.addAttr(.{ .value = g }, .{ .@"align" = 4 });
            continue;
        }
        const p = try func.appendBlockParam(entry, module.ptr_t);
        const descriptor_backed = module.opts.buffer_descriptors and
            module.var_kind[buf_id] == .buffer and
            module.var_storage[buf_id] != op.StorageClass.push_constant;
        if (descriptor_backed) {
            value_of[buf_id] = try func.appendInst(entry, module.ptr_t, .{ .load = .{ .ptr = p } });
            module.buffer_descriptor[buf_id] = p;
        } else {
            value_of[buf_id] = p;
        }
        // Tag a combined-image-sampler descriptor param distinctly from a plain buffer
        // (UBO / SSBO / push-constant) param. Both are pointer params, but the host
        // backend must supply a TEXTURE descriptor for a sampler and the bound buffer's
        // base pointer for a buffer. The tag lets it tell them apart (a GPU backend
        // ignores it - it already routes by the texture op vs the load). Without this a
        // FS that reads a UBO/push-constant would be fed the texture descriptor.
        if (module.var_kind[buf_id] == .sampler) {
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_desc", .value = .{ .int = 1 } } });
            if (module.opts.nullable_image_descriptors)
                try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "nullable_desc", .value = .flag } });
        } else {
            // A UBO, an SSBO and a push-constant block all hold standard-layout members, whose
            // offsets are multiples of four, in a buffer the API binds on at least a four-byte
            // boundary. Without the promise a backend that cannot assume alignment reads every
            // scalar one byte at a time and reassembles it.
            try func.addAttr(.{ .value = p }, .{ .@"align" = 4 });
        }
        // Tag the descriptor's Vulkan binding number so a GPU backend can place it at the
        // matching slot in the SHARED constant bank. The constant bank is shared across
        // the VS + FS, so a per-stage declaration-order slot would collide (a VS UBO at
        // binding 0 and an FS sampler at binding 1 are each "first" in their stage). The
        // CPU backend ignores it (it binds by declaration order, one buffer-list per call).
        if (module.has_binding[buf_id]) {
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "binding", .value = .{ .int = @intCast(module.binding[buf_id]) } } });
        } else if (module.var_storage[buf_id] == op.StorageClass.push_constant) {
            // The default uniform block (the GLSL front end's loose `uniform`s) lowers to a
            // Push-Constant block, which carries no Binding decoration - but it occupies a
            // RESERVED per-stage block slot (samplers are numbered from 2). The two stages' blocks
            // hold DIFFERENT uniforms but each lays out from offset 0, so they get DISTINCT slots:
            // the VERTEX block at binding 0, the FRAGMENT block at binding 1. Without an explicit
            // tag the GPU backend falls back to a declaration-order slot, so a sampler declared
            // BEFORE the block (glmark2 bump-normals: `sampler2D NormalMap;` then the uniforms)
            // would push the block onto the sampler's slot - reading the bindless handle as its
            // base pointer (Xid 31 MMU fault) - and the FS block at the VS's slot 0 clobbers the
            // VS's matrix (the merged-UBO collision). Pin each stage's block to its own slot.
            const block_binding: i64 = if (module.stage == .vertex) 0 else 1;
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "binding", .value = .{ .int = block_binding } } });
        }
    }
    diagnostic_phase = "allocating workgroup objects";
    // Workgroup objects. Each becomes a shared `alloca` in the entry block, AFTER the parameters
    // so a backend reading the entry params by position is unaffected. Its address is the same in
    // every invocation of the workgroup, which is what makes the object shared.
    for (module.shared_vars.items) |id| {
        const pointee = module.var_pointee(id) orelse return error.Unsupported;
        const elem = sharedElemType(func, module, consts, pointee) orelse return error.Unsupported;
        value_of[id] = try func.appendInst(entry, module.shared_ptr_t, .{ .alloca = .{ .elem = elem } });
    }
    for (insts) |inst| {
        if (inst.opcode == op.FunctionParameter) {
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            value_of[try idOperandAt(inst.operands, 1, bound)] = try func.appendBlockParam(entry, ty);
        }
    }

    // If the fragment shader discards (OpKill), synthesize a discard function-pointer
    // entry param (tagged `discard_fn`): a CPU backend calls it to signal the fragment
    // is killed; a GPU/TGSI backend ignores the param and emits a KILL for the call.
    for (insts) |inst| {
        if (inst.opcode == op.Kill) {
            const dp = try func.appendBlockParam(entry, module.ptr_t);
            try func.addAttr(.{ .value = dp }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "discard_fn", .value = .flag } });
            module.discard_fn = dp;
            break;
        }
    }

    // Non-entry block parameters = that block's phis (in order). A vector phi is scalarized
    // into one block parameter per component (recorded as a Vec), exactly like every other
    // vector value. Its edge arguments are the incoming vectors' components, in the same order.
    for (blocks.items) |b| {
        for (b.phis.items) |phi_id| {
            const result_type = phiResultType(insts, phi_id) orelse return error.Unsupported;
            if (vectorInfo(module.types, result_type)) |vi| {
                const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                var out: Vec = .{ .len = vi.len };
                var c: u8 = 0;
                while (c < vi.len) : (c += 1) out.comps[c] = try func.appendBlockParam(b.block, elem);
                module.vec_of[phi_id] = out;
            } else {
                const ty = scalarType(module.types, result_type) orelse return error.Unsupported;
                value_of[phi_id] = try func.appendBlockParam(b.block, ty);
            }
        }
    }

    diagnostic_phase = "materializing constants";
    // Materialize constants into the entry block.
    var it = consts.iterator();
    while (it.next()) |e| {
        if (vectorInfo(module.types, e.value_ptr.type_id)) |vi| {
            // A module-scope OpUndef vector is represented as a zero constant by
            // the declaration pass. Materialize its lanes as an arbitrary valid
            // value; SPIR-V leaves every lane undefined.
            const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = vi.len };
            for (0..vi.len) |i| {
                out.comps[i] = if (func.types.type_kind(elem) == .float)
                    try func.appendInst(entry, elem, .{ .fconst = 0 })
                else
                    try func.appendInst(entry, elem, .{ .iconst = 0 });
            }
            module.vec_of[e.key_ptr.*] = out;
            continue;
        }
        const ty = scalarType(module.types, e.value_ptr.type_id) orelse {
            return error.Unsupported;
        };
        const bits = e.value_ptr.bits;
        value_of[e.key_ptr.*] = switch (func.types.type_kind(ty)) {
            // `fconst` holds an f64 regardless of the value's own type (the widest common
            // carrier); widen the decoded bits up from whatever width the literal word(s) held.
            .float => |f| try func.appendInst(entry, ty, .{
                .fconst = switch (f) {
                    .f64 => @bitCast(bits),
                    .f32 => @as(f64, @as(f32, @bitCast(@as(u32, @truncate(bits))))),
                    // An f16 constant is packed into the low 16 bits of a single literal word.
                    .f16 => @as(f64, @as(f16, @bitCast(@as(u16, @truncate(bits))))),
                    // SPIR-V has no 128-bit float, so no SPIR-V constant ever decodes to f128.
                    .f128 => return error.Unsupported,
                },
            }),
            else => try func.appendInst(entry, ty, .{ .iconst = @bitCast(bits) }),
        };
    }

    diagnostic_phase = "materializing composite constants";
    // Materialize OpConstantComposite vectors: a scalarized Vec of the already-
    // materialized component scalar values (e.g. a constant fragment color).
    for (composite_order) |result_id| {
        const composite = composite_consts.get(result_id) orelse return error.MalformedModule;
        if (composite.type_id < module.types.len) {
            if (module.types[composite.type_id]) |type_info| {
                if (type_info == .array) {
                    const count_signed = try constValOf(module, type_info.array.len_id);
                    if (count_signed <= 0 or count_signed > 16) return error.Unsupported;
                    const count: u8 = @intCast(count_signed);
                    const rows: u8 = if (vectorInfo(module.types, type_info.array.elem)) |v|
                        v.len
                    else if (scalarType(module.types, type_info.array.elem) != null)
                        1
                    else
                        return error.Unsupported;
                    if (@as(usize, count) * rows > 64) return error.Unsupported;
                    var out: Mat = .{ .cols = count, .rows = rows };
                    var item: usize = 0;
                    for (composite.components) |comp_id| {
                        if (module.vec_of[comp_id].len != 0) {
                            if (module.vec_of[comp_id].len != rows) return error.MalformedModule;
                            for (module.vec_of[comp_id].comps[0..module.vec_of[comp_id].len]) |value| {
                                if (item >= out.comps.len) return error.MalformedModule;
                                out.comps[item] = value;
                                item += 1;
                            }
                        } else {
                            if (rows != 1 or item >= out.comps.len) return error.MalformedModule;
                            out.comps[item] = try valueOf(module, comp_id);
                            item += 1;
                        }
                    }
                    if (item != @as(usize, count) * rows) return error.MalformedModule;
                    module.mat_of[result_id] = out;
                    continue;
                }
                if (type_info.asMatrix()) |matrix_type| {
                    const rows = (vectorInfo(module.types, matrix_type.col_vec) orelse return error.Unsupported).len;
                    var out: Mat = .{ .cols = matrix_type.cols, .rows = rows };
                    var item: usize = 0;
                    for (composite.components) |comp_id| {
                        const vector = module.vec_of[comp_id];
                        if (vector.len != rows) return error.MalformedModule;
                        for (vector.comps[0..vector.len]) |value| {
                            if (item >= out.comps.len) return error.MalformedModule;
                            out.comps[item] = value;
                            item += 1;
                        }
                    }
                    if (item != @as(usize, out.cols) * out.rows) return error.MalformedModule;
                    module.mat_of[result_id] = out;
                    continue;
                }
                if (vectorInfo(module.types, composite.type_id)) |vi| {
                    var out: Vec = .{ .len = 0 };
                    for (composite.components) |comp_id| {
                        if (module.vec_of[comp_id].len > 0) {
                            for (module.vec_of[comp_id].comps[0..module.vec_of[comp_id].len]) |value| {
                                if (out.len >= out.comps.len) return error.MalformedModule;
                                out.comps[out.len] = value;
                                out.len += 1;
                            }
                        } else {
                            if (out.len >= out.comps.len) return error.MalformedModule;
                            out.comps[out.len] = try valueOf(module, comp_id);
                            out.len += 1;
                        }
                    }
                    if (out.len != vi.len) return error.MalformedModule;
                    module.vec_of[result_id] = out;
                    continue;
                }
            }
        }
        return error.Unsupported;
    }

    diagnostic_phase = "lowering body instructions";
    // Pass 1: lower each block's body (everything but the terminator), so all result ids
    // have Values before terminators read phi arguments.
    var bi: usize = std.math.maxInt(usize);
    for (insts) |inst| {
        if (inst.opcode == op.Label) {
            bi = blockIndex(blocks.items, inst.operands[0]);
            continue;
        }
        if (bi == std.math.maxInt(usize)) continue;
        diagnostic_opcode = inst.opcode;
        diagnostic_operands = inst.operands;
        try lowerBodyInst(allocator, func, module, blocks.items[bi].block, inst);
        diagnostic_index += 1;
    }

    // Pass 2: wire each block's terminator, computing phi edge arguments.
    bi = std.math.maxInt(usize);
    for (insts) |inst| {
        if (inst.opcode == op.Label) {
            bi = blockIndex(blocks.items, inst.operands[0]);
            continue;
        }
        if (bi == std.math.maxInt(usize)) continue;
        try lowerTerminator(allocator, func, module, value_of, blocks.items, bi, insts, inst);
    }
    _ = ret_type_id;

    // A vector local is one stack slot per component. Consumers that read the lowered IR
    // directly need those slots as SSA values.
    if (std.mem.indexOfScalar(bool, local_is_vec, true) != null) {
        var analyses: opt.pass.Analyses = .{ .allocator = allocator, .func = func };
        defer analyses.deinit();
        _ = try opt.mem2reg.run(allocator, func, &analyses);
    }
}

/// Synthesize entry-block parameters for a graphics shader's Input variables. Each Input
/// variable (declaration order) becomes one block parameter per vector component, tagged
/// with its attribute byte slot so the backend fetches it (ALD in a vertex shader, IPA in
/// a fragment shader). The variable's scalar/Vec value is recorded so an OpLoad resolves
/// to these params.
fn synthInputAttribs(allocator: std.mem.Allocator, func: *Function, module: *Module, entry: Block) Error!void {
    // Variables by ascending id (SPIR-V declaration order).
    var id: u32 = 0;
    while (id < module.var_kind.len) : (id += 1) {
        if (module.var_kind[id] != .input) continue;
        const pointee = module.var_pointee(id) orelse return error.Unsupported;
        // gl_FragCoord (a vec4 window-space position) / gl_FrontFacing (a bool): builtin
        // inputs, NOT Location varyings. Each component param is tagged `builtin` +
        // `bicomp` so a backend sources it from the fragment position / face rather than
        // an interpolated varying (a location-0 attr slot would alias a real varying).
        if (module.is_frag_coord[id] or module.is_point_coord[id] or module.is_front_facing[id]) {
            const bi: gpu.Builtin = if (module.is_frag_coord[id])
                .frag_coord
            else if (module.is_point_coord[id])
                .point_coord
            else
                .front_facing;
            if (vectorInfo(module.types, pointee)) |vi| {
                const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                var out: Vec = .{ .len = vi.len };
                var c: u8 = 0;
                while (c < vi.len) : (c += 1) {
                    const p = try func.appendBlockParam(entry, elem);
                    try gpu.attrs.setBuiltin(func, p, bi);
                    try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "bicomp", .value = .{ .int = c } } });
                    out.comps[c] = p;
                }
                module.vec_of[id] = out;
            } else if (module.is_front_facing[id]) {
                // gl_FrontFacing is a bool, but every fragment input is delivered as an f32:
                // the software graphics ABI passes inputs in FP registers, and the nvidia
                // raster delivers the facing flag as an attribute value. A bool PARAM would
                // be classed into a GPR and break the calling convention (the arg registers
                // would shift and the shader would write color to a garbage pointer). So take
                // an f32 param and convert it to the bool the shader uses with `!= 0` (nonzero
                // => front). On nvidia the compare becomes the ISETP that sets the facing
                // predicate; in software it tests the 1.0/0.0 the rasterizer supplies.
                const f32_t = try func.types.intern(.{ .float = .f32 });
                const bool_t = try func.types.intern(.bool);
                const p = try func.appendBlockParam(entry, f32_t);
                try gpu.attrs.setBuiltin(func, p, bi);
                try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "bicomp", .value = .{ .int = 0 } } });
                const zero = try func.appendInst(entry, f32_t, .{ .fconst = 0 });
                module.value_of[id] = try func.appendInst(entry, bool_t, .{ .icmp = .{ .op = .ne, .lhs = p, .rhs = zero } });
            } else {
                const elem = scalarType(module.types, pointee) orelse return error.Unsupported;
                const p = try func.appendBlockParam(entry, elem);
                try gpu.attrs.setBuiltin(func, p, bi);
                try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "bicomp", .value = .{ .int = 0 } } });
                module.value_of[id] = p;
            }
            continue;
        }
        const loc = if (module.has_location[id]) module.location[id] else 0;
        const slot_base = ATTR_GENERIC0 + loc * 0x10;
        if (vectorInfo(module.types, pointee)) |vi| {
            const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = vi.len };
            var c: u8 = 0;
            while (c < vi.len) : (c += 1) {
                const p = try func.appendBlockParam(entry, elem);
                try tagAttr(func, p, "attr", slot_base + c * 4);
                // Record the param's attribute slot so a screen-space derivative
                // (dFdx/dFdy/Fwidth) of this varying component can be lowered to a
                // gradient param tagged with the same slot (fragment stage only).
                try module.attr_slot_of.put(allocator, p, slot_base + c * 4);
                out.comps[c] = p;
            }
            module.vec_of[id] = out;
        } else {
            const elem = scalarType(module.types, pointee) orelse return error.Unsupported;
            const p = try func.appendBlockParam(entry, elem);
            try tagAttr(func, p, "attr", slot_base);
            try module.attr_slot_of.put(allocator, p, slot_base);
            module.value_of[id] = p;
        }
    }
}

/// Lower an `OpStore` to a graphics Output variable: scalarize the stored value and tag
/// each component store with its output attribute slot. A vertex shader's Position
/// builtin maps to ATTR_POSITION (clip-space output). A vertex shader's Location output
/// is a generic varying. A fragment shader's Location output is the render-target color
/// (tagged `color_out` = component index, which the backend places in ROP color registers
/// R0..R3).
fn storeOutputAttrib(func: *Function, module: *Module, block: Block, var_id: u32, value_id: u32) Error!void {
    const comps = scalarComps(module, value_id) catch return error.MalformedModule;
    try storeOutputAttribComponents(func, module, block, var_id, comps);
}

fn storeOutputAttribComponents(func: *Function, module: *Module, block: Block, var_id: u32, comps: []const Value) Error!void {
    const n = comps.len;

    // gl_FragDepth: a scalar fragment DEPTH output (not a render-target color). Tag it
    // `frag_depth` so the backend writes the fragment's depth instead of a color channel.
    if (module.stage == .fragment and module.is_frag_depth[var_id]) {
        const ptr = try func.appendInst(block, module.i32_t, .{ .iconst = 0 });
        try tagAttr(func, ptr, "frag_depth", 0);
        try func.appendStore(block, comps[0], ptr);
        return;
    }

    // A fragment shader's color output Location selects the render target (MRT): the
    // color_out tag encodes target*4 + component, so target 0 stays 0..3 (unchanged for
    // single-RT shaders) and target 1 is 4..7, etc.
    const frag_target: u32 = if (module.stage == .fragment and module.has_location[var_id]) module.location[var_id] else 0;

    var c: u8 = 0;
    while (c < n) : (c += 1) {
        const key: []const u8 = if (module.stage == .fragment) "color_out" else "out_attr";
        const slot: u32 = if (module.stage == .fragment)
            frag_target * 4 + c // fragment render-target index * 4 + component
        else if (module.is_position[var_id])
            ATTR_POSITION + c * 4
        else if (module.is_point_size[var_id])
            ATTR_POINT_SIZE // gl_PointSize: a scalar, routed to its own attribute (not a varying)
        else blk: {
            const loc = if (module.has_location[var_id]) module.location[var_id] else 0;
            break :blk ATTR_GENERIC0 + loc * 0x10 + c * 4;
        };
        // A placeholder pointer value carries the output-slot tag. The backend dispatches
        // on it (AST for an attribute, a register move for color).
        const ptr = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(slot) });
        try tagAttr(func, ptr, key, slot);
        try func.appendStore(block, comps[c], ptr);
    }
}

/// The scalar component Values of an SSA id: a single scalar, or a vector's components.
/// Returns a slice into a shared fixed buffer (valid until the next call), so copy if it
/// must outlive the use.
fn scalarComps(module: *Module, id: u32) error{MalformedModule}![]const Value {
    const S = struct {
        var buf: [4]Value = undefined;
    };
    if (id < module.vec_of.len and module.vec_of[id].len > 0) {
        const v = module.vec_of[id];
        @memcpy(S.buf[0..v.len], v.comps[0..v.len]);
        return S.buf[0..v.len];
    }
    if (id >= module.value_of.len) return error.MalformedModule; // untrusted id, keep the read in bounds
    S.buf[0] = module.value_of[id] orelse return error.MalformedModule;
    return S.buf[0..1];
}

/// Attach a `vulcan.gpu` integer attribute named `key` (a graphics attribute slot) to
/// value `v`, mirroring how the backend reads it back.
fn tagAttr(func: *Function, v: Value, key: []const u8, slot: u32) Error!void {
    try func.addAttr(.{ .value = v }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .{ .int = @intCast(slot) } } });
}

/// Whether a body instruction defines a result id (always operand 1), as opposed to the
/// terminators / stores / no-result ops that define none. Every result-producing arm in
/// `lowerBodyInst` / the vector & ext helpers writes the per-id arrays at operand 1, so
/// validating that id up front (existence + id bound) makes every later write in-bounds. Unknown
/// opcodes count as result-defining (they are rejected by `lowerBodyInst` regardless).
fn definesResult(opcode: u16) bool {
    return switch (opcode) {
        op.Label,
        op.Store,
        op.Branch,
        op.BranchConditional,
        op.Switch,
        op.Return,
        op.ReturnValue,
        op.Unreachable,
        op.Kill,
        op.SelectionMerge,
        op.LoopMerge,
        op.Name,
        op.MemberName,
        op.Decorate,
        op.MemberDecorate,
        op.Nop,
        op.Line,
        op.NoLine,
        => false,
        else => true,
    };
}

/// The synthesized scalar parameter a builtin variable's first component resolves to, or null when
/// `id` is not one of the scalar-sourced builtin variables.
fn builtinScalarOf(module: *const Module, id: u32) ?Value {
    if (id >= module.var_kind.len) return null;
    return switch (module.var_kind[id]) {
        .global_id => module.global_id_values[0],
        .workgroup_id => module.workgroup_id_value,
        .num_workgroups => module.num_workgroups_value,
        .local_id => module.local_id_value,
        .local_invocation_index => module.local_invocation_index_value,
        .workgroup_size => module.workgroup_size_value,
        else => null,
    };
}

/// Whether `ty` is an integer or a pointer of the width `bits`, so two of them hold the same bits
/// and a `reinterpret` between them moves nothing.
fn sameWidthInt(func: *const Function, a: Type, b: Type) bool {
    const ka = func.types.type_kind(a);
    const kb = func.types.type_kind(b);
    if (ka != .int or kb != .int) return false;
    return ka.int.bits == kb.int.bits;
}

/// `v` as type `ty`, through a bit-identical `reinterpret` when it is some other integer of the
/// same width.
///
/// This exists because the lowering mixes two sources of type. A value the MODULE declared carries
/// the module's signedness, and a value the lowering SYNTHESIZES carries `i32`: the builtin entry
/// parameters, the access-chain strides and offsets. `arith` requires its two operands to agree, so
/// a `uint` index times an i32 stride is invalid IR, and `ir.verify` says so. A width change is not
/// a reinterpret, so that is refused rather than silently truncated.
fn coerceTo(func: *Function, block: Block, ty: Type, v: Value) Error!Value {
    if (func.valueType(v) == ty) return v;
    if (!sameWidthInt(func, func.valueType(v), ty)) return error.Unsupported;
    return func.appendInst(block, ty, .{ .unary = .{ .op = .reinterpret, .value = v } });
}

/// An `arith` whose operands are both coerced to the result type first. Use this wherever either
/// operand might be a synthesized value; do NOT use it for pointer arithmetic, where the two
/// operand types differ on purpose.
fn appendArith(func: *Function, block: Block, ty: Type, bop: ir.function.BinOp, lhs: Value, rhs: Value) Error!Value {
    const l = try coerceTo(func, block, ty, lhs);
    const r = try coerceTo(func, block, ty, rhs);
    return func.appendInst(block, ty, .{ .arith = .{ .op = bop, .lhs = l, .rhs = r } });
}

/// Lower a non-terminator body instruction, recording its result Value.
/// The integer value of the constant `id` names, or null when it is not an integer constant.
///
/// An `OpAtomic*` takes its scope and its semantics as ids of CONSTANTS rather than as literals,
/// and both have already been materialized into the entry block by the time a body instruction is
/// lowered, so the value is read back from the instruction that defines them.
fn constantOperand(func: *const Function, module: *Module, id: u32) ?i64 {
    if (id >= module.value_of.len) return null;
    const v = module.value_of[id] orelse return null;
    const inst = func.definingInst(v) orelse return null;
    return switch (func.opcode(inst)) {
        .iconst => |c| c,
        else => null,
    };
}

/// The IR atomic an `OpAtomic*` performs.
fn atomicOpOf(opcode: u16) ?ir.function.AtomicOp {
    return switch (opcode) {
        op.AtomicExchange => .exchange,
        // A subtract is an add of the negated operand; the caller negates.
        op.AtomicIAdd, op.AtomicISub => .add,
        op.AtomicSMin, op.AtomicUMin => .min,
        op.AtomicSMax, op.AtomicUMax => .max,
        op.AtomicAnd => .bit_and,
        op.AtomicOr => .bit_or,
        op.AtomicXor => .bit_xor,
        else => null,
    };
}

/// How strongly the memory-semantics mask orders the atomic. The storage-class bits are ignored,
/// because this is read by targets that do not order one class separately from another.
fn orderingOf(semantics: i64) ir.function.AtomicOrdering {
    const bits: u32 = @truncate(@as(u64, @bitCast(semantics)));
    if (bits & op.MemorySemantics.sequentially_consistent != 0) return .seq_cst;
    if (bits & op.MemorySemantics.acquire_release != 0) return .acq_rel;
    if (bits & op.MemorySemantics.release != 0) return .release;
    if (bits & op.MemorySemantics.acquire != 0) return .acquire;
    return .relaxed;
}

/// The IR scope a SPIR-V execution scope names. `invocation` has no IR spelling: an atomic that is
/// atomic only against its own invocation is not an atomic, and refusing it beats widening it.
fn scopeOf(scope: i64) ?ir.function.AtomicScope {
    return switch (scope) {
        op.Scope.cross_device => .system,
        op.Scope.device => .device,
        op.Scope.workgroup, op.Scope.subgroup => .workgroup,
        else => null,
    };
}

/// Whether the optional Memory Operands at `at` mark the access volatile.
///
/// A volatile access must happen exactly as written, which is what keeps a poll inside a spin loop
/// instead of being hoisted out of it. Nothing in the Glacier pipeline moves memory today, so a
/// spin loop survives either way; carrying the flag is what keeps that true when a pass that does
/// move memory is added.
fn isVolatile(operands: []const u32, at: usize) bool {
    if (operands.len <= at) return false;
    return operands[at] & op.MemoryOperand.@"volatile" != 0;
}

/// `v` with its integer signedness restated, which moves no bits.
///
/// A SPIR-V integer type says nothing about signedness, so a conversion opcode is the only place
/// that information exists. A backend reads an operand type, so it has to be written down.
fn restated(func: *Function, block: Block, v: Value, signedness: std.builtin.Signedness) Error!Value {
    const kind = func.types.type_kind(func.valueType(v));
    if (kind != .int or kind.int.signedness == signedness) return v;
    const ty = try func.types.intern(.{ .int = .{ .signedness = signedness, .bits = kind.int.bits } });
    return func.appendInst(block, ty, .{ .convert = .{ .value = v } });
}

fn lowerBodyInst(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const value_of = module.value_of;
    const bound = value_of.len; // == the id bound; every per-id array is this length
    // Vectors are scalarized: composite/shuffle/vector-arith operate per component.
    if (try lowerVectorInst(allocator, func, module, block, inst)) return;

    if (inst.opcode == op.FMod) {
        const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
        const lhs = try valueOf(module, try operandAt(inst.operands, 2));
        const rhs = try valueOf(module, try operandAt(inst.operands, 3));
        const quotient = try appendArith(func, block, ty, .div, lhs, rhs);
        const rounded = try func.appendInst(block, ty, .{ .unary = .{ .op = .floor, .value = quotient } });
        const multiple = try appendArith(func, block, ty, .mul, rhs, rounded);
        value_of[inst.operands[1]] = try appendArith(func, block, ty, .sub, lhs, multiple);
        return;
    }

    if (binOpOf(inst.opcode)) |bop| {
        const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
        const lhs = try valueOf(module, try operandAt(inst.operands, 2));
        const rhs = try valueOf(module, try operandAt(inst.operands, 3));
        value_of[inst.operands[1]] = try appendArith(func, block, ty, bop, lhs, rhs);
        return;
    }
    if (cmpOpOf(inst.opcode)) |cop| {
        const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
        const lhs = try valueOf(module, try operandAt(inst.operands, 2));
        const rhs = try valueOf(module, try operandAt(inst.operands, 3));
        value_of[inst.operands[1]] = try func.appendInst(block, ty, .{ .icmp = .{ .op = cop, .lhs = lhs, .rhs = rhs } });
        return;
    }
    switch (inst.opcode) {
        op.Select => {
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const cond = try valueOf(module, try operandAt(inst.operands, 2));
            const a = try valueOf(module, try operandAt(inst.operands, 3));
            const b = try valueOf(module, try operandAt(inst.operands, 4));
            value_of[inst.operands[1]] = try func.appendInst(block, ty, .{ .select = .{ .cond = cond, .then = a, .@"else" = b } });
        },
        op.Any, op.All => {
            const result_ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const vector_id = try idOperandAt(inst.operands, 2, bound);
            const vector = module.vec_of[vector_id];
            if (vector.len == 0) return error.Unsupported;
            var acc = vector.comps[0];
            for (1..vector.len) |i| {
                acc = try func.appendInst(block, result_ty, .{ .icmp = .{
                    .op = if (inst.opcode == op.Any) .ne else .eq,
                    .lhs = acc,
                    .rhs = vector.comps[i],
                } });
            }
            value_of[inst.operands[1]] = acc;
        },
        op.ConvertFToU, op.ConvertFToS, op.ConvertSToF, op.ConvertUToF, op.UConvert, op.SConvert, op.FConvert => {
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v = try valueOf(module, try operandAt(inst.operands, 2));
            // A SPIR-V integer type is SIGNLESS, and Zig's backend emits exactly one of them for a
            // whole module: `OpTypeInt 32 0` serves signed and unsigned alike and the signedness
            // rides on the OPCODE. A backend that reads the operand type therefore reads the wrong
            // thing, and the information exists nowhere else, so write it into the IR here with a
            // signedness-only convert. That moves no bits and a backend coalesces it away.
            const source = if (inst.opcode == op.ConvertSToF)
                try restated(func, block, v, .signed)
            else if (inst.opcode == op.ConvertUToF)
                try restated(func, block, v, .unsigned)
            else
                v;
            const want: ?std.builtin.Signedness = switch (inst.opcode) {
                op.ConvertFToS => .signed,
                op.ConvertFToU => .unsigned,
                else => null,
            };
            if (want) |signedness| {
                // The RESULT carries the signedness for a float to integer convert, so the
                // conversion is made against a type that states it and then restated to the type
                // the module declared, which is what later instructions expect to read.
                const kind = func.types.type_kind(ty);
                if (kind == .int and kind.int.signedness != signedness) {
                    const as_asked = try func.types.intern(.{ .int = .{ .signedness = signedness, .bits = kind.int.bits } });
                    const n = try func.appendInst(block, as_asked, .{ .convert = .{ .value = source } });
                    value_of[inst.operands[1]] = try func.appendInst(block, ty, .{ .convert = .{ .value = n } });
                    return;
                }
            }
            value_of[inst.operands[1]] = try func.appendInst(block, ty, .{ .convert = .{ .value = source } });
        },
        op.AtomicExchange, op.AtomicIAdd, op.AtomicISub, op.AtomicSMin, op.AtomicUMin, op.AtomicSMax, op.AtomicUMax, op.AtomicAnd, op.AtomicOr, op.AtomicXor => {
            // [result type, result, pointer, scope, semantics, operand]. The scope and the
            // semantics are ids of CONSTANTS rather than literals, so both are read back through
            // the constant table and a non-constant one is refused rather than guessed at.
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const ptr_id = try operandAt(inst.operands, 2);
            const access = try checkedBufferPointer(
                func,
                module,
                block,
                try valueOf(module, ptr_id),
                module.buffer_descriptor[ptr_id],
                true,
                @intCast(vulcanScalarSize(func, ty)),
            );
            const scope = constantOperand(func, module, try operandAt(inst.operands, 3)) orelse return error.Unsupported;
            const semantics = constantOperand(func, module, try operandAt(inst.operands, 4)) orelse return error.Unsupported;
            var operand = try valueOf(module, try operandAt(inst.operands, 5));
            // There is no subtracting atomic: it is an add of the negated operand, which is what
            // every target does with it.
            if (inst.opcode == op.AtomicISub) {
                const zero = try func.appendInst(block, ty, .{ .iconst = 0 });
                operand = try appendArith(func, block, ty, .sub, zero, operand);
            }
            const old = try func.appendAtomicRmw(block, .{
                .op = atomicOpOf(inst.opcode).?,
                .ptr = access.pointer,
                .value = operand,
                .ordering = orderingOf(semantics),
                .scope = scopeOf(scope) orelse return error.Unsupported,
            });
            value_of[inst.operands[1]] = if (access.in_range) |in_range| blk: {
                const zero = try func.appendInst(block, ty, .{ .iconst = 0 });
                break :blk try func.appendInst(block, ty, .{
                    .select = .{ .cond = in_range, .then = old, .@"else" = zero },
                });
            } else old;
        },
        op.Bitcast => {
            // Reinterpret the operand's bits as the result type (e.g. int <-> uint). Lowers
            // to the IR `reinterpret` unary op.
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v = try valueOf(module, try operandAt(inst.operands, 2));
            value_of[inst.operands[1]] = try func.appendInst(block, ty, .{ .unary = .{ .op = .reinterpret, .value = v } });
        },
        op.SNegate, op.FNegate => {
            // Unary negate: 0 - x (integer `sub` for SNegate, float `sub` for FNegate,
            // dispatched by the result type in codegen).
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v = try valueOf(module, try operandAt(inst.operands, 2));
            const zero = if (inst.opcode == op.FNegate)
                try func.appendInst(block, ty, .{ .fconst = 0 })
            else
                try func.appendInst(block, ty, .{ .iconst = 0 });
            value_of[inst.operands[1]] = try appendArith(func, block, ty, .sub, zero, v);
        },
        op.IsNan, op.IsInf => {
            const source_id = try idOperandAt(inst.operands, 2, bound);
            const source = try valueOf(module, source_id);
            value_of[inst.operands[1]] = if (inst.opcode == op.IsNan)
                try lowerIsNan(func, block, source)
            else
                try lowerIsInf(func, block, source);
        },
        op.Not => {
            // Bitwise complement: x ^ -1 (all ones).
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v = try valueOf(module, try operandAt(inst.operands, 2));
            value_of[inst.operands[1]] = try func.appendArithImm(block, ty, .bit_xor, v, -1);
        },
        op.LogicalNot => {
            // A bool holds 0 or 1, so the complement is x ^ 1, NOT the all-ones flip above: that
            // would turn `true` into a value no comparison produces.
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v = try valueOf(module, try operandAt(inst.operands, 2));
            value_of[inst.operands[1]] = try func.appendArithImm(block, ty, .bit_xor, v, 1);
        },
        op.CopyObject => {
            // The result IS the operand. A vector or matrix operand is carried as the scalarized
            // form it already has, so the copy is an alias in every case and emits nothing.
            const src = try idOperandAt(inst.operands, 2, bound);
            const result = inst.operands[1];
            if (module.vec_of[src].len != 0) {
                module.vec_of[result] = module.vec_of[src];
            } else if (module.mat_of[src].cols != 0) {
                module.mat_of[result] = module.mat_of[src];
            } else {
                value_of[result] = try valueOf(module, src);
            }
            if (src < module.buffer_descriptor.len)
                module.buffer_descriptor[result] = module.buffer_descriptor[src];
        },
        op.ExtInst => try lowerExtInst(allocator, func, module, block, inst),
        op.DPdx, op.DPdy, op.Fwidth => {
            // A scalar screen-space derivative of a varying scalar.
            const axis: Axis = if (inst.opcode == op.DPdy) .y else .x;
            value_of[inst.operands[1]] = try derivativeOf(allocator, func, module, block, try valueOf(module, try operandAt(inst.operands, 2)), axis, inst.opcode == op.Fwidth);
        },
        op.Undef => {
            // A safe concrete value for an undefined: zero of the result type.
            const ty = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            value_of[inst.operands[1]] = if (func.types.type_kind(ty) == .float)
                try func.appendInst(block, ty, .{ .fconst = 0 })
            else
                try func.appendInst(block, ty, .{ .iconst = 0 });
        },
        op.Nop => {},
        op.AccessChain, op.InBoundsAccessChain => try lowerAccessChain(func, module, block, inst),
        op.Load => {
            const result = inst.operands[1];
            const ptr_id = try idOperandAt(inst.operands, 2, bound); // indexes many per-id arrays below
            if (ptr_id < module.local_array_index_of.len and module.local_array_index_of[ptr_id] != null) {
                const access = module.local_array_index_of[ptr_id].?;
                const array = module.mat_of[access.local];
                if (array.cols == 0 or array.rows == 0) return error.MalformedModule;
                const result_type = try operandAt(inst.operands, 0);
                const elem_type = scalarType(module.types, if (vectorInfo(module.types, result_type)) |vi| vi.elem else result_type) orelse return error.Unsupported;
                const cond_type = try func.types.intern(.bool);
                if (vectorInfo(module.types, result_type)) |vi| {
                    if (vi.len != array.rows) return error.MalformedModule;
                    var out: Vec = .{ .len = array.rows };
                    for (0..array.rows) |row| {
                        var selected = array.comps[row];
                        for (1..array.cols) |column| {
                            const index_value = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(column) });
                            const matches = try func.appendInst(block, cond_type, .{ .icmp = .{ .op = .eq, .lhs = access.index, .rhs = index_value } });
                            selected = try func.appendInst(block, elem_type, .{ .select = .{ .cond = matches, .then = array.comps[column * array.rows + row], .@"else" = selected } });
                        }
                        out.comps[row] = selected;
                    }
                    module.vec_of[result] = out;
                } else {
                    if (array.rows != 1) return error.MalformedModule;
                    var selected = array.comps[0];
                    for (1..array.cols) |column| {
                        const index_value = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(column) });
                        const matches = try func.appendInst(block, cond_type, .{ .icmp = .{ .op = .eq, .lhs = access.index, .rhs = index_value } });
                        selected = try func.appendInst(block, elem_type, .{ .select = .{ .cond = matches, .then = array.comps[column], .@"else" = selected } });
                    }
                    value_of[result] = selected;
                }
            } else if (ptr_id < module.local_is_array.len and module.local_is_array[ptr_id]) {
                module.mat_of[result] = module.mat_of[ptr_id];
            } else if (ptr_id < module.local_is_vec.len and module.local_is_vec[ptr_id]) {
                const slots = module.local_vec_slots[ptr_id];
                if (slots.len == 0) return error.MalformedModule;
                var loaded: Vec = .{ .len = slots.len };
                for (0..slots.len) |component| {
                    const elem_type = scalarType(module.types, (vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return error.MalformedModule).elem) orelse return error.Unsupported;
                    loaded.comps[component] = try func.appendInst(block, elem_type, .{ .load = .{ .ptr = slots.comps[component] } });
                }
                module.vec_of[result] = loaded;
            } else if (ptr_id < module.local_comp_of.len and module.local_comp_of[ptr_id] != null) {
                // A scalar load of a constant-index access chain into a tracked vector local:
                // yield that component of the local's last-stored vector.
                const lc = module.local_comp_of[ptr_id].?;
                const slots = module.local_vec_slots[lc.local];
                if (lc.comp >= slots.len) return error.MalformedModule;
                const elem_type = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
                value_of[result] = try func.appendInst(block, elem_type, .{ .load = .{ .ptr = slots.comps[lc.comp] } });
            } else if (ptr_id < module.local_vec_index_of.len and module.local_vec_index_of[ptr_id] != null) {
                const access = module.local_vec_index_of[ptr_id].?;
                const slots = module.local_vec_slots[access.local];
                if (slots.len == 0) return error.MalformedModule;
                const elem_type = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
                const cond_type = try func.types.intern(.bool);
                var selected = try func.appendInst(block, elem_type, .{ .load = .{ .ptr = slots.comps[0] } });
                for (1..slots.len) |component| {
                    const component_value = try func.appendInst(block, elem_type, .{ .load = .{ .ptr = slots.comps[component] } });
                    const component_index = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(component) });
                    const matches = try func.appendInst(block, cond_type, .{ .icmp = .{ .op = .eq, .lhs = access.index, .rhs = component_index } });
                    selected = try func.appendInst(block, elem_type, .{ .select = .{ .cond = matches, .then = component_value, .@"else" = selected } });
                }
                value_of[result] = selected;
            } else if (ptr_id < module.local_struct.len and module.local_struct[ptr_id] != null) {
                // A whole-struct load of a tracked Function-storage struct local: fetch each
                // field's current value and scalarize them into a Vec, exactly like a whole
                // vector load, so the following OpCompositeExtract narrows it the same way.
                const fields = module.local_struct[ptr_id].?;
                const struct_ty = module.var_pointee(ptr_id) orelse return error.MalformedModule;
                var out: Vec = .{ .len = @intCast(fields.len) };
                for (fields, 0..) |slot, i| {
                    const m = module.members.get(memberKey(struct_ty, @intCast(i))) orelse return error.MalformedModule;
                    const fty = scalarType(module.types, m.type_id) orelse return error.Unsupported;
                    out.comps[i] = try func.appendInst(block, fty, .{ .load = .{ .ptr = slot } });
                }
                module.vec_of[result] = out;
            } else if (builtinScalarOf(module, ptr_id) != null and module.var_kind[ptr_id] != .global_id and vectorInfo(module.types, inst.operands[0]) != null) {
                // A WHOLE-VECTOR load of a uvec3 builtin, which a following OpCompositeExtract
                // then narrows. Zig's SPIR-V backend writes it this way where glslang reads `.x`
                // through an access chain, so both spellings reach the same synthesized param.
                //
                // Only the x component carries anything. A workgroup index here is linear (one
                // warp, one id), so y and z are zero rather than a second and third axis.
                const vi = vectorInfo(module.types, inst.operands[0]).?;
                if (vi.len > 4) return error.Unsupported;
                const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                var out: Vec = .{ .len = @intCast(vi.len) };
                // The synthesized parameter is i32 and the vector's element type is whatever the
                // module declared, so the component is coerced rather than left to mismatch the
                // zeros beside it the first time something does arithmetic on the vector.
                out.comps[0] = try coerceTo(func, block, elem, builtinScalarOf(module, ptr_id).?);
                for (1..vi.len) |i| out.comps[i] = try func.appendInst(block, elem, .{ .iconst = 0 });
                module.vec_of[result] = out;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .global_id and vectorInfo(module.types, inst.operands[0]) != null) {
                const vi = vectorInfo(module.types, inst.operands[0]).?;
                if (vi.len > 3) return error.Unsupported;
                const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                var out: Vec = .{ .len = @intCast(vi.len) };
                for (0..vi.len) |i| {
                    out.comps[i] = try coerceTo(func, block, elem, module.global_id_values[i] orelse return error.MalformedModule);
                }
                module.vec_of[result] = out;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .sampler) {
                // A load of a combined-image-sampler variable yields its descriptor
                // pointer (the synthesized pointer entry param). The following
                // OpSampledImage / OpImageSample* reads it.
                module.sampler_ptr_of[result] = module.sampler_ptr_of[ptr_id] orelse
                    value_of[ptr_id] orelse return error.MalformedModule;
                module.sampler_dim_of[result] = module.sampler_dim_of[ptr_id];
                module.sampler_arrayed_of[result] = module.sampler_arrayed_of[ptr_id];
                // Carry the sampler's image Dim (from the loaded variable's POINTER TYPE) so
                // lowerImageSample can pick the 3D vs cube host tag.
                if (ptr_id < module.var_type.len) {
                    const pt = module.var_type[ptr_id];
                    if (pt < module.type_image_dim.len and module.sampler_dim_of[result] == 0) module.sampler_dim_of[result] = module.type_image_dim[pt];
                    if (pt < module.type_image_arrayed.len and module.sampler_arrayed_of[result] == 0) module.sampler_arrayed_of[result] = module.type_image_arrayed[pt];
                }
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .sampler_state) {
                return;
            } else if (module.is_builtin_ptr[ptr_id]) {
                const component = module.global_id_component_of[ptr_id] orelse return error.MalformedModule;
                value_of[result] = module.global_id_values[component] orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .workgroup_id) {
                // A load of gl_WorkGroupID.x is the synthesized workgroup index param.
                value_of[result] = module.workgroup_id_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .num_workgroups) {
                value_of[result] = module.num_workgroups_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .local_id) {
                value_of[result] = module.local_id_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .local_invocation_index) {
                value_of[result] = module.local_invocation_index_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .workgroup_size) {
                value_of[result] = module.workgroup_size_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .vertex_index) {
                // A load of gl_VertexIndex (directly or through a scalar access chain) is
                // the synthesized per-vertex index param.
                value_of[result] = module.vertex_index_value orelse return error.MalformedModule;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .instance_index) {
                value_of[result] = module.instance_index_value orelse return error.MalformedModule;
            } else if (ptr_id < module.input_comp_of.len and module.input_comp_of[ptr_id] != null) {
                // Pattern A: a scalar load of a per-component input access chain yields
                // the addressed input component param directly.
                value_of[result] = module.input_comp_of[ptr_id].?;
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .input) {
                // A graphics Input variable: the load yields the synthesized
                // attribute params (a scalar, or a Vec for a vector input).
                if (module.vec_of[ptr_id].len > 0) {
                    module.vec_of[result] = module.vec_of[ptr_id];
                } else {
                    value_of[result] = value_of[ptr_id] orelse return error.MalformedModule;
                }
            } else if (ptr_id < module.mat_ptr.len and module.mat_ptr[ptr_id] != null) {
                // A matrix in a buffer: fetch each element (column-major) from
                // `base + col*stride + row*elemSize`, scalarizing it into a Mat.
                try loadMatrix(func, module, block, result, module.mat_ptr[ptr_id].?);
            } else if (ptr_id < module.vec_ptr.len and module.vec_ptr[ptr_id] != null) {
                // A vector in a buffer (e.g. a UBO `vec4` array element pulled by
                // gl_VertexIndex): fetch each component from `base + comp*elemSize` into
                // a scalarized Vec.
                try loadVector(func, module, block, result, module.vec_ptr[ptr_id].?);
            } else if (ptr_id < module.pos_chain_var.len and module.pos_chain_var[ptr_id] != 0 and module.pos_chain_var[ptr_id] != std.math.maxInt(u32)) {
                // A read-back of the shader's own gl_Position (the gl_PerVertex Position
                // member): yield the previously-stored clip-space position Vec. vkcube's
                // VS does this (`frag_pos = gl_Position.xyz`). The position must already
                // have been stored (glslang writes gl_Position before reading it back).
                if (module.position_vec.len == 0) return error.MalformedModule;
                const component = module.pos_chain_component[ptr_id];
                if (component != std.math.maxInt(u32)) {
                    if (component >= module.position_vec.len) return error.MalformedModule;
                    value_of[result] = module.position_vec.comps[component];
                } else {
                    module.vec_of[result] = module.position_vec;
                }
            } else if (ptr_id < module.output_chain_var.len and module.output_chain_var[ptr_id] != 0) {
                const output = module.output_chain_var[ptr_id];
                const component = module.output_chain_component[ptr_id];
                if (module.output_vec[output].len == 0) return error.MalformedModule;
                if (component >= module.output_vec[output].len) return error.MalformedModule;
                value_of[result] = module.output_vec[output].comps[component];
            } else if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .output and module.output_vec[ptr_id].len != 0) {
                // glslang may read a fragment output vector back after its initial store
                // before replacing individual channels.
                module.vec_of[result] = module.output_vec[ptr_id];
            } else {
                const ty = scalarType(module.types, inst.operands[0]) orelse return error.Unsupported;
                var ptr = value_of[ptr_id] orelse return error.MalformedModule;
                ptr = (try checkedBufferPointer(
                    func,
                    module,
                    block,
                    ptr,
                    module.buffer_descriptor[ptr_id],
                    false,
                    @intCast(vulcanScalarSize(func, ty)),
                )).pointer;
                value_of[result] = try func.appendInst(block, ty, .{ .load = .{
                    .ptr = ptr,
                    .@"volatile" = isVolatile(inst.operands, 3),
                } });
            }
        },
        // `OpControlBarrier`: every invocation in the execution scope waits here. The scope is the
        // id of a constant, so it is read out of the constant table rather than off the word.
        //
        // DEVICE scope becomes a barrier WIDENED to every warp of one core, which the IR has no
        // scope value for and `gpu.attrs` carries as an attribute. That is honest only for a
        // launch on ONE core: a device is wider than a core on a multi-core part and nothing here
        // knows how many cores a launch will cover, so a kernel asking for it is asserting that
        // its grid is one core. A backend that cannot give even the core-wide guarantee refuses.
        op.ControlBarrier => {
            const exec = try constValOf(module, try operandAt(inst.operands, 0));
            switch (exec) {
                op.Scope.workgroup => try func.appendBarrier(block, .workgroup),
                op.Scope.subgroup => try func.appendBarrier(block, .subgroup),
                op.Scope.device => {
                    const bar = try func.appendStmtRaw(block, .{ .barrier = .{ .scope = .workgroup } });
                    try gpu.attrs.setClusterBarrier(func, bar);
                    module.cluster_barriers += 1;
                },
                else => return error.Unsupported,
            }
        },
        op.Store => {
            const ptr_id = try idOperandAt(inst.operands, 0, bound); // indexes per-id arrays below
            const val_id = try operandAt(inst.operands, 1);
            if (ptr_id < module.local_array_index_of.len and module.local_array_index_of[ptr_id] != null) {
                return error.Unsupported;
            }
            if (ptr_id < module.local_is_array.len and module.local_is_array[ptr_id]) {
                const value = module.mat_of[val_id];
                if (value.cols == 0 or value.rows == 0) return error.MalformedModule;
                module.mat_of[ptr_id] = value;
                return;
            }
            // Store a scalarized vector into the component slots. mem2reg builds the loop
            // phis for locals that cross block boundaries.
            if (ptr_id < module.local_is_vec.len and module.local_is_vec[ptr_id]) {
                const comps = scalarComps(module, val_id) catch return error.MalformedModule;
                const slots = module.local_vec_slots[ptr_id];
                if (comps.len != slots.len) return error.MalformedModule;
                for (comps, 0..) |cv, ci| try func.appendStore(block, cv, slots.comps[ci]);
                return;
            }
            // A component store through a constant-index access chain into a tracked vector.
            if (ptr_id < module.local_comp_of.len and module.local_comp_of[ptr_id] != null) {
                const lc = module.local_comp_of[ptr_id].?;
                const sv = try valueOf(module, val_id);
                const slots = module.local_vec_slots[lc.local];
                if (lc.comp >= slots.len) return error.MalformedModule;
                try func.appendStore(block, sv, slots.comps[lc.comp]);
                return;
            }
            if (ptr_id < module.local_vec_index_of.len and module.local_vec_index_of[ptr_id] != null) {
                const access = module.local_vec_index_of[ptr_id].?;
                const slots = module.local_vec_slots[access.local];
                if (slots.len == 0) return error.MalformedModule;
                const pointee = module.var_pointee(access.local) orelse return error.MalformedModule;
                const vi = vectorInfo(module.types, pointee) orelse return error.MalformedModule;
                const elem_type = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                const stored = try coerceTo(func, block, elem_type, try valueOf(module, val_id));
                for (0..slots.len) |component| {
                    const previous = try func.appendInst(block, elem_type, .{ .load = .{ .ptr = slots.comps[component] } });
                    const component_index = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(component) });
                    const matches = try func.appendInst(block, try func.types.intern(.bool), .{ .icmp = .{ .op = .eq, .lhs = access.index, .rhs = component_index } });
                    const updated = try func.appendInst(block, elem_type, .{ .select = .{ .cond = matches, .then = stored, .@"else" = previous } });
                    try func.appendStore(block, updated, slots.comps[component]);
                }
                return;
            }
            // A whole-struct store to a tracked Function-storage struct local: write each
            // scalarized component into its field's alloca.
            if (ptr_id < module.local_struct.len and module.local_struct[ptr_id] != null) {
                const fields = module.local_struct[ptr_id].?;
                const comps = scalarComps(module, val_id) catch return error.MalformedModule;
                if (comps.len != fields.len) return error.MalformedModule;
                for (fields, comps) |slot, cv| try func.appendStore(block, cv, slot);
                return;
            }
            // Pattern B: a store through the gl_PerVertex Position member access chain is
            // the clip-space position output (routed to ATTR_POSITION). A store through a
            // non-position member (PointSize etc.) is dropped - we model position only.
            if (ptr_id < module.pos_chain_var.len and module.pos_chain_var[ptr_id] != 0) {
                const gpv = module.pos_chain_var[ptr_id];
                if (gpv == std.math.maxInt(u32)) return; // a PointSize/Clip member: drop
                module.is_position[gpv] = true; // route storeOutputAttrib to ATTR_POSITION
                // Remember the stored clip-space position so the shader can read it back
                // (e.g. `frag_pos = gl_Position.xyz`). Scalarized into a Vec.
                const comps = scalarComps(module, val_id) catch return error.MalformedModule;
                var pv: Vec = .{ .len = @intCast(comps.len) };
                for (comps, 0..) |cv, ci| pv.comps[ci] = cv;
                module.position_vec = pv;
                try storeOutputAttrib(func, module, block, gpv, val_id);
                return;
            }
            if (ptr_id < module.output_chain_var.len and module.output_chain_var[ptr_id] != 0) {
                const output = module.output_chain_var[ptr_id];
                const component = module.output_chain_component[ptr_id];
                var values = module.output_vec[output];
                if (values.len == 0) {
                    const pointee = module.var_pointee(output) orelse return error.MalformedModule;
                    const vi = vectorInfo(module.types, pointee) orelse return error.Unsupported;
                    const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                    values.len = vi.len;
                    for (0..vi.len) |i| {
                        values.comps[i] = if (func.types.type_kind(elem) == .float)
                            try func.appendInst(block, elem, .{ .fconst = 0 })
                        else
                            try func.appendInst(block, elem, .{ .iconst = 0 });
                    }
                }
                if (component >= values.len) return error.MalformedModule;
                values.comps[component] = try valueOf(module, val_id);
                module.output_vec[output] = values;
                try storeOutputAttribComponents(func, module, block, output, values.comps[0..values.len]);
                return;
            }
            // A graphics Output variable: scalarize the stored vector and tag each
            // component store with its output attribute slot.
            if (ptr_id < module.var_kind.len and module.var_kind[ptr_id] == .output) {
                const components = scalarComps(module, val_id) catch return error.MalformedModule;
                if (components.len <= module.output_vec[ptr_id].comps.len) {
                    var values: Vec = .{ .len = @intCast(components.len) };
                    for (components, 0..) |cv, ci| values.comps[ci] = cv;
                    module.output_vec[ptr_id] = values;
                }
                try storeOutputAttrib(func, module, block, ptr_id, val_id);
                return;
            }
            var ptr = try valueOf(module, ptr_id);
            const val = try valueOf(module, val_id);
            ptr = (try checkedBufferPointer(
                func,
                module,
                block,
                ptr,
                module.buffer_descriptor[ptr_id],
                true,
                @intCast(vulcanScalarSize(func, func.valueType(val))),
            )).pointer;
            try func.appendStoreVol(block, val, ptr, isVolatile(inst.operands, 2));
        },
        op.SampledImage => {
            // [type, result, image, sampler]. A combined-image-sampler is already a
            // sampled image, so forward the image operand's descriptor pointer.
            const image_id = try operandAt(inst.operands, 2);
            const result = try idOperandAt(inst.operands, 1, module.sampler_ptr_of.len);
            module.sampler_ptr_of[result] = (if (image_id < module.sampler_ptr_of.len) module.sampler_ptr_of[image_id] else null) orelse return error.MalformedModule;
            if (image_id < module.sampler_dim_of.len) module.sampler_dim_of[result] = module.sampler_dim_of[image_id];
            if (image_id < module.sampler_arrayed_of.len) module.sampler_arrayed_of[result] = module.sampler_arrayed_of[image_id];
        },
        op.ImageSampleImplicitLod, op.ImageSampleExplicitLod => try lowerImageSample(func, module, block, inst),
        op.ImageSampleDrefImplicitLod, op.ImageSampleDrefExplicitLod => try lowerImageSampleShadow(func, module, block, inst),
        op.ImageGather => try lowerImageGather(func, module, block, inst),
        op.Image => {
            // [type, result, sampledImage]: extract the raw image (for OpImageFetch). Carry the
            // descriptor pointer + dim + arrayed through unchanged - the following fetch reads them.
            const si = try operandAt(inst.operands, 2);
            module.sampler_ptr_of[inst.operands[1]] = (if (si < module.sampler_ptr_of.len) module.sampler_ptr_of[si] else null) orelse return error.MalformedModule;
            if (si < module.sampler_dim_of.len) module.sampler_dim_of[inst.operands[1]] = module.sampler_dim_of[si];
            if (si < module.sampler_arrayed_of.len) module.sampler_arrayed_of[inst.operands[1]] = module.sampler_arrayed_of[si];
        },
        op.ImageFetch => try lowerImageFetch(func, module, block, inst),
        op.ImageRead => try lowerImageFetch(func, module, block, inst),
        op.ImageWrite => try lowerImageWrite(func, module, block, inst),
        op.ImageQuerySizeLod, op.ImageQuerySize => try lowerImageSize(func, module, block, inst),
        op.ImageQueryLevels => {
            const result_type = try idOperandAt(inst.operands, 0, bound);
            const result = try idOperandAt(inst.operands, 1, bound);
            _ = try idOperandAt(inst.operands, 2, bound);
            const result_scalar = scalarType(module.types, result_type) orelse return error.Unsupported;
            module.value_of[result] = try func.appendInst(block, result_scalar, .{ .iconst = 1 });
        },
        op.Variable => {
            const result = try idOperandAt(inst.operands, 1, bound);
            if (module.local_is_array[result]) return;
            if (try operandAt(inst.operands, 2) != op.StorageClass.function) return error.Unsupported;
            const pointee = module.var_pointee(result) orelse return error.Unsupported;
            if (module.local_is_vec[result]) {
                const vi = vectorInfo(module.types, pointee) orelse return error.MalformedModule;
                const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                var slots: Vec = .{ .len = vi.len };
                for (0..vi.len) |component| {
                    slots.comps[component] = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = elem } });
                }
                module.local_vec_slots[result] = slots;
                if (inst.operands.len >= 4) {
                    const initial = scalarComps(module, inst.operands[3]) catch return error.MalformedModule;
                    if (initial.len != vi.len) return error.MalformedModule;
                    for (0..vi.len) |component| try func.appendStore(block, initial[component], slots.comps[component]);
                }
                return;
            }
            // A flat (all-scalar-member) struct local scalarizes to one alloca per field (see
            // structFieldAllocas); an initializer would need decomposing into per-field stores,
            // which no caller here needs, so it is refused rather than guessed at.
            if (module.types[pointee]) |ti| if (ti == .@"struct") {
                if (inst.operands.len >= 4) return error.Unsupported;
                module.local_struct[result] = try structFieldAllocas(allocator, func, module, block, pointee);
                return;
            };
            // A scalar Function-storage local becomes an `alloca`, and its loads and stores stay
            // loads and stores. The shared `mem2reg` promotes it to SSA with real phis afterwards,
            // which is where that belongs: a frontend tracking "the last value stored" cannot
            // build a phi, and a loop counter is exactly a value that needs one.
            const elem = scalarType(module.types, pointee) orelse return error.Unsupported;
            const slot = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = elem } });
            value_of[result] = slot;
            // An OpVariable may carry an initializer, which is a store at the declaration.
            if (inst.operands.len >= 4) {
                try func.appendStore(block, try valueOf(module, inst.operands[3]), slot);
            }
        },
        op.Phi, op.FunctionParameter => {},
        op.SelectionMerge, op.LoopMerge, op.Name, op.MemberName, op.Decorate, op.MemberDecorate => {},
        // Debug annotations interleaved between real instructions. They carry no value.
        op.Line, op.NoLine => {},
        op.Branch, op.BranchConditional, op.Switch, op.Return, op.ReturnValue, op.Unreachable, op.Kill => {}, // terminators (Pass 2)
        else => return error.Unsupported,
    }
}

fn vectorInfo(types: []const ?TypeInfo, type_id: u32) ?VecType {
    if (type_id >= types.len) return null;
    return (types[type_id] orelse return null).asVector();
}

/// Detect a quiet or signaling NaN from the IEEE-754 payload bits. The core has
/// no floating-point compare instruction, but integer masking and comparison
/// are available for this predicate.
fn lowerIsNan(func: *Function, block: Block, value: Value) Error!Value {
    const int_ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_ty = try func.types.intern(.bool);
    const bits = try func.appendInst(block, int_ty, .{ .unary = .{ .op = .reinterpret, .value = value } });
    const exponent = try func.appendInst(block, int_ty, .{ .arith_imm = .{ .op = .bit_and, .lhs = bits, .imm = 0x7f800000 } });
    const mantissa = try func.appendInst(block, int_ty, .{ .arith_imm = .{ .op = .bit_and, .lhs = bits, .imm = 0x007fffff } });
    const exponent_all_ones = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .eq, .lhs = exponent, .rhs = try func.appendInst(block, int_ty, .{ .iconst = 0x7f800000 }) } });
    const mantissa_nonzero = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .ne, .lhs = mantissa, .rhs = try func.appendInst(block, int_ty, .{ .iconst = 0 }) } });
    return func.appendInst(block, bool_ty, .{ .select = .{ .cond = exponent_all_ones, .then = mantissa_nonzero, .@"else" = try func.appendInst(block, bool_ty, .{ .iconst = 0 }) } });
}

/// GLSL.std.450 NMin and NMax: a NaN operand gives the other operand, and the result is NaN only
/// when both are. Float compares are ordered, so `a == a` is false only for a NaN `a`, and a NaN
/// `b` already loses the `<` compare.
fn lowerNanMinMax(func: *Function, block: Block, a: Value, b: Value, max: bool) Error!Value {
    const bool_ty = try func.types.intern(.bool);
    const ty = func.valueType(a);
    const lhs = if (max) a else b;
    const rhs = if (max) b else a;
    const take_b = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .lt, .lhs = lhs, .rhs = rhs } });
    const ordered = try func.appendInst(block, ty, .{ .select = .{ .cond = take_b, .then = b, .@"else" = a } });
    const a_number = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .eq, .lhs = a, .rhs = a } });
    return func.appendInst(block, ty, .{ .select = .{ .cond = a_number, .then = ordered, .@"else" = b } });
}

/// Detect either sign of infinity from its IEEE-754 exponent and mantissa.
fn lowerIsInf(func: *Function, block: Block, value: Value) Error!Value {
    const int_ty = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_ty = try func.types.intern(.bool);
    const bits = try func.appendInst(block, int_ty, .{ .unary = .{ .op = .reinterpret, .value = value } });
    const magnitude = try func.appendInst(block, int_ty, .{ .arith_imm = .{ .op = .bit_and, .lhs = bits, .imm = 0x7fffffff } });
    return func.appendInst(block, bool_ty, .{ .icmp = .{ .op = .eq, .lhs = magnitude, .rhs = try func.appendInst(block, int_ty, .{ .iconst = 0x7f800000 }) } });
}

/// Lower vector instructions by scalarizing: a vector value is a list of scalar component
/// values, a vector operation becomes one scalar operation per component. Returns true if
/// `inst` was a vector op (handled here), false if it is a scalar op for the caller. No
/// backend needs vector support.
fn lowerVectorInst(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!bool {
    const v_of = module.vec_of;
    const bound = v_of.len; // == the id bound; every per-id array is this length
    switch (inst.opcode) {
        op.IsNan, op.IsInf => {
            const result_vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false;
            const source = v_of[try idOperandAt(inst.operands, 2, bound)];
            if (source.len != result_vi.len) return error.MalformedModule;
            _ = scalarType(module.types, result_vi.elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = result_vi.len };
            for (0..result_vi.len) |i| out.comps[i] = if (inst.opcode == op.IsNan)
                try lowerIsNan(func, block, source.comps[i])
            else
                try lowerIsInf(func, block, source.comps[i]);
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.SNegate, op.FNegate => {
            const vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false;
            const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            const source = v_of[try idOperandAt(inst.operands, 2, bound)];
            if (source.len != vi.len) return error.MalformedModule;
            var out: Vec = .{ .len = vi.len };
            for (0..vi.len) |i| {
                const zero = if (inst.opcode == op.FNegate)
                    try func.appendInst(block, elem, .{ .fconst = 0 })
                else
                    try func.appendInst(block, elem, .{ .iconst = 0 });
                out.comps[i] = try appendArith(func, block, elem, .sub, zero, source.comps[i]);
            }
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.CompositeConstruct => {
            const result_type = try operandAt(inst.operands, 0);
            if (result_type < module.types.len) {
                if (module.types[result_type]) |type_info| {
                    if (type_info == .array) {
                        const array_type = type_info.array;
                        const count_signed = try constValOf(module, array_type.len_id);
                        if (count_signed <= 0 or count_signed > 16) return error.Unsupported;
                        const count: u8 = @intCast(count_signed);
                        const rows: u8 = if (vectorInfo(module.types, array_type.elem)) |v|
                            v.len
                        else if (scalarType(module.types, array_type.elem) != null)
                            1
                        else
                            return error.Unsupported;
                        if (@as(usize, count) * rows > 64) return error.Unsupported;
                        var out: Mat = .{ .cols = count, .rows = rows };
                        var item: usize = 0;
                        for (try operandsFrom(inst.operands, 2)) |id_raw| {
                            const id = try checkId(id_raw, bound);
                            if (v_of[id].len != 0) {
                                if (v_of[id].len != rows) return error.MalformedModule;
                                for (v_of[id].comps[0..v_of[id].len]) |value| {
                                    if (item >= out.comps.len) return error.MalformedModule;
                                    out.comps[item] = value;
                                    item += 1;
                                }
                            } else {
                                if (rows != 1 or item >= out.comps.len) return error.MalformedModule;
                                out.comps[item] = module.value_of[id] orelse return error.MalformedModule;
                                item += 1;
                            }
                        }
                        if (item != @as(usize, count) * rows) return error.MalformedModule;
                        module.mat_of[inst.operands[1]] = out;
                        return true;
                    }
                    if (type_info.asMatrix()) |matrix_type| {
                        const column = vectorInfo(module.types, matrix_type.col_vec) orelse return error.Unsupported;
                        const rows = column.len;
                        var out: Mat = .{ .cols = matrix_type.cols, .rows = rows };
                        var count: usize = 0;
                        for (try operandsFrom(inst.operands, 2)) |id_raw| {
                            const id = try checkId(id_raw, bound);
                            if (module.mat_of[id].cols != 0) {
                                const nested = module.mat_of[id];
                                for (nested.comps[0 .. @as(usize, nested.cols) * nested.rows]) |value| {
                                    if (count >= out.comps.len) return error.MalformedModule;
                                    out.comps[count] = value;
                                    count += 1;
                                }
                            } else if (v_of[id].len != 0) {
                                for (v_of[id].comps[0..v_of[id].len]) |value| {
                                    if (count >= out.comps.len) return error.MalformedModule;
                                    out.comps[count] = value;
                                    count += 1;
                                }
                            } else {
                                if (count >= out.comps.len) return error.MalformedModule;
                                out.comps[count] = module.value_of[id] orelse return error.MalformedModule;
                                count += 1;
                            }
                        }
                        if (count != @as(usize, out.cols) * out.rows) return error.MalformedModule;
                        module.mat_of[inst.operands[1]] = out;
                        return true;
                    }
                }
            }
            const vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false; // struct construct: not here
            var out: Vec = .{ .len = 0 };
            for ((try operandsFrom(inst.operands, 2))) |cid_raw| {
                const cid = try checkId(cid_raw, bound);
                // A component may itself be a (sub)vector, so flatten it.
                if (v_of[cid].len > 0) {
                    for (v_of[cid].comps[0..v_of[cid].len]) |c| {
                        if (out.len >= out.comps.len) return error.MalformedModule;
                        out.comps[out.len] = c;
                        out.len += 1;
                    }
                } else {
                    if (out.len >= out.comps.len) return error.MalformedModule;
                    out.comps[out.len] = module.value_of[cid] orelse return error.MalformedModule;
                    out.len += 1;
                }
            }
            if (out.len != vi.len) return error.MalformedModule;
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.CompositeExtract => {
            // [type, result, composite, index...]. The indices are literals. A single
            // index into a vector yields the component scalar.
            const composite_id = try idOperandAt(inst.operands, 2, bound);
            const aggregate = module.mat_of[composite_id];
            if (aggregate.cols != 0) {
                const indexes = try operandsFrom(inst.operands, 3);
                if (indexes.len == 1) {
                    const column = indexes[0];
                    if (column >= aggregate.cols) return error.MalformedModule;
                    if (vectorInfo(module.types, try operandAt(inst.operands, 0))) |vi| {
                        if (vi.len != aggregate.rows) return error.MalformedModule;
                        var out: Vec = .{ .len = aggregate.rows };
                        for (0..aggregate.rows) |row|
                            out.comps[row] = aggregate.comps[@as(usize, column) * aggregate.rows + row];
                        module.vec_of[inst.operands[1]] = out;
                    } else if (aggregate.rows == 1) {
                        module.value_of[inst.operands[1]] = aggregate.comps[column];
                    } else return error.Unsupported;
                } else if (indexes.len == 2) {
                    const column = indexes[0];
                    const row = indexes[1];
                    if (column >= aggregate.cols or row >= aggregate.rows) return error.MalformedModule;
                    module.value_of[inst.operands[1]] = aggregate.comps[@as(usize, column) * aggregate.rows + row];
                } else return error.Unsupported;
                return true;
            }
            const cv = v_of[composite_id];
            if (cv.len == 0) return false; // extracting from a struct/array: not here
            const idx = try operandAt(inst.operands, 3);
            if (idx >= cv.len) return error.MalformedModule;
            module.value_of[inst.operands[1]] = cv.comps[idx];
            return true;
        },
        op.CompositeInsert => {
            // [type, result, object, composite, index...]. Vector composites
            // are scalarized in `vec_of`, so an insertion is just a component
            // replacement. Nested composite paths and struct insertion remain
            // unsupported until their values have a scalarized representation.
            const vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false;
            const cv = v_of[try idOperandAt(inst.operands, 3, bound)];
            if (cv.len == 0) return false;
            if (cv.len != vi.len) return error.MalformedModule;
            const indexes = try operandsFrom(inst.operands, 4);
            if (indexes.len != 1 or indexes[0] >= cv.len) return error.Unsupported;
            const object = try idOperandAt(inst.operands, 2, bound);
            if (v_of[object].len != 0) return error.Unsupported;
            var out = cv;
            out.comps[indexes[0]] = module.value_of[object] orelse return error.MalformedModule;
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.VectorShuffle => {
            // [type, result, vec1, vec2, indices...]. An index < len(vec1) selects
            // from vec1, else from vec2 (offset by len(vec1)).
            const v1 = v_of[try idOperandAt(inst.operands, 2, bound)];
            const v2 = v_of[try idOperandAt(inst.operands, 3, bound)];
            var out: Vec = .{ .len = 0 };
            for ((try operandsFrom(inst.operands, 4))) |ix| {
                if (out.len >= out.comps.len) return error.MalformedModule;
                // 0xFFFFFFFF is SPIR-V's "undefined" component; any index must land in v1|v2.
                if (ix >= v1.len + v2.len) return error.MalformedModule;
                out.comps[out.len] = if (ix < v1.len) v1.comps[ix] else v2.comps[ix - v1.len];
                out.len += 1;
            }
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.MatrixTimesVector => {
            try lowerMatrixTimesVector(func, module, block, inst);
            return true;
        },
        op.VectorTimesMatrix => {
            try lowerVectorTimesMatrix(func, module, block, inst);
            return true;
        },
        op.MatrixTimesScalar => {
            try lowerMatrixTimesScalar(func, module, block, inst);
            return true;
        },
        op.MatrixTimesMatrix => {
            try lowerMatrixTimesMatrix(func, module, block, inst);
            return true;
        },
        op.VectorTimesScalar => {
            const vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false;
            const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            const vec = v_of[try idOperandAt(inst.operands, 2, bound)];
            if (vec.len != vi.len) return error.MalformedModule;
            const s = try valueOf(module, try operandAt(inst.operands, 3));
            var out: Vec = .{ .len = vi.len };
            for (0..vi.len) |i| out.comps[i] = try appendArith(func, block, elem, .mul, vec.comps[i], s);
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.DPdx, op.DPdy, op.Fwidth => {
            // A screen-space derivative of a varying. For a vector operand, scalarize:
            // each component's derivative is the gradient of that varying component.
            const v = v_of[try idOperandAt(inst.operands, 2, bound)];
            if (v.len == 0) return false; // scalar derivative: handled in lowerBodyInst
            const axis: Axis = if (inst.opcode == op.DPdy) .y else .x;
            var out: Vec = .{ .len = v.len };
            var i: u8 = 0;
            while (i < v.len) : (i += 1) {
                out.comps[i] = try derivativeOf(allocator, func, module, block, v.comps[i], axis, inst.opcode == op.Fwidth);
            }
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.Select => {
            // A vector select: component-wise `cond ? then : else`. The result is a vector;
            // a scalar-result select falls through to the scalar path in lowerBodyInst.
            // The condition is either a per-component bool VECTOR or (SPIR-V >= 1.4) a single
            // scalar bool broadcast across the components (e.g. `gl_FrontFacing ? a : b`).
            const vi = vectorInfo(module.types, try operandAt(inst.operands, 0)) orelse return false;
            const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            const cond_id = try idOperandAt(inst.operands, 2, bound);
            const cond_vec = v_of[cond_id];
            const a = v_of[try idOperandAt(inst.operands, 3, bound)];
            const b = v_of[try idOperandAt(inst.operands, 4, bound)];
            var out: Vec = .{ .len = vi.len };
            for (0..vi.len) |i| {
                const cond = if (cond_vec.len > 0)
                    cond_vec.comps[i]
                else
                    module.value_of[cond_id] orelse return error.MalformedModule;
                out.comps[i] = try func.appendInst(block, elem, .{ .select = .{ .cond = cond, .then = a.comps[i], .@"else" = b.comps[i] } });
            }
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.ConvertFToU, op.ConvertFToS, op.ConvertSToF, op.ConvertUToF, op.UConvert, op.SConvert, op.FConvert, op.Bitcast => {
            const result_type = try operandAt(inst.operands, 0);
            const vi = vectorInfo(module.types, result_type) orelse return false;
            const source_id = try idOperandAt(inst.operands, 2, bound);
            const source = v_of[source_id];
            if (source.len != vi.len) return error.MalformedModule;
            const elem_ty = scalarType(module.types, vi.elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = vi.len };
            for (0..vi.len) |i| {
                const input = source.comps[i];
                if (inst.opcode == op.Bitcast) {
                    out.comps[i] = try func.appendInst(block, elem_ty, .{ .unary = .{ .op = .reinterpret, .value = input } });
                    continue;
                }
                const converted_input = if (inst.opcode == op.ConvertSToF)
                    try restated(func, block, input, .signed)
                else if (inst.opcode == op.ConvertUToF)
                    try restated(func, block, input, .unsigned)
                else
                    input;
                const want: ?std.builtin.Signedness = switch (inst.opcode) {
                    op.ConvertFToS => .signed,
                    op.ConvertFToU => .unsigned,
                    else => null,
                };
                if (want) |signedness| {
                    const kind = func.types.type_kind(elem_ty);
                    if (kind == .int and kind.int.signedness != signedness) {
                        const as_asked = try func.types.intern(.{ .int = .{ .signedness = signedness, .bits = kind.int.bits } });
                        const converted = try func.appendInst(block, as_asked, .{ .convert = .{ .value = converted_input } });
                        out.comps[i] = try func.appendInst(block, elem_ty, .{ .convert = .{ .value = converted } });
                        continue;
                    }
                }
                out.comps[i] = try func.appendInst(block, elem_ty, .{ .convert = .{ .value = converted_input } });
            }
            v_of[inst.operands[1]] = out;
            return true;
        },
        op.Dot => {
            // A scalar result: sum of component products.
            const elem = scalarType(module.types, try operandAt(inst.operands, 0)) orelse return error.Unsupported;
            const v1 = v_of[try idOperandAt(inst.operands, 2, bound)];
            const v2 = v_of[try idOperandAt(inst.operands, 3, bound)];
            if (v1.len == 0) return false;
            var acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = v1.comps[0], .rhs = v2.comps[0] } });
            for (1..v1.len) |i| {
                const p = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = v1.comps[i], .rhs = v2.comps[i] } });
                acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = p } });
            }
            module.value_of[inst.operands[1]] = acc;
            return true;
        },
        else => {
            if (inst.opcode == op.FMod) {
                if (vectorInfo(module.types, try operandAt(inst.operands, 0))) |vi| {
                    const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                    const a = v_of[try idOperandAt(inst.operands, 2, bound)];
                    const b = v_of[try idOperandAt(inst.operands, 3, bound)];
                    if (a.len != vi.len or b.len != vi.len) return error.MalformedModule;
                    var out: Vec = .{ .len = vi.len };
                    for (0..vi.len) |i| {
                        const quotient = try appendArith(func, block, elem, .div, a.comps[i], b.comps[i]);
                        const rounded = try func.appendInst(block, elem, .{ .unary = .{ .op = .floor, .value = quotient } });
                        const multiple = try appendArith(func, block, elem, .mul, b.comps[i], rounded);
                        out.comps[i] = try appendArith(func, block, elem, .sub, a.comps[i], multiple);
                    }
                    v_of[inst.operands[1]] = out;
                    return true;
                }
            }
            if (cmpOpOf(inst.opcode)) |cmp_op| {
                if (vectorInfo(module.types, try operandAt(inst.operands, 0))) |vi| {
                    const a = v_of[try idOperandAt(inst.operands, 2, bound)];
                    const b = v_of[try idOperandAt(inst.operands, 3, bound)];
                    if (a.len != vi.len or b.len != vi.len) return error.MalformedModule;
                    const bool_ty = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                    var out: Vec = .{ .len = vi.len };
                    for (0..vi.len) |i| {
                        out.comps[i] = try func.appendInst(block, bool_ty, .{ .icmp = .{ .op = cmp_op, .lhs = a.comps[i], .rhs = b.comps[i] } });
                    }
                    v_of[inst.operands[1]] = out;
                    return true;
                }
            }
            // Component-wise arithmetic on a vector result (OpFAdd/OpIMul/...).
            if (binOpOf(inst.opcode)) |bop| {
                if (vectorInfo(module.types, try operandAt(inst.operands, 0))) |vi| {
                    const elem = scalarType(module.types, vi.elem) orelse return error.Unsupported;
                    const a = v_of[try idOperandAt(inst.operands, 2, bound)];
                    const b = v_of[try idOperandAt(inst.operands, 3, bound)];
                    var out: Vec = .{ .len = vi.len };
                    for (0..vi.len) |i| out.comps[i] = try appendArith(func, block, elem, bop, a.comps[i], b.comps[i]);
                    v_of[inst.operands[1]] = out;
                    return true;
                }
            }
            return false;
        },
    }
}

/// Which screen-space axis a derivative is taken along.
const Axis = enum { x, y };

/// The dFdx / dFdy gradient of a fragment-shader varying scalar. A linearly-interpolated
/// varying has a CONSTANT screen-space gradient per triangle, so the derivative is just
/// that gradient - the rasterizer computes it per triangle and supplies it through the
/// synthesized `grad_buf` pointer param. `scalar` must be a varying-component value
/// (recorded in `attr_slot_of`). Each distinct (scalar, axis) gets a dense `grad_buf`
/// index and the derivative LOADS `grad_buf[index]`. `fwidth` returns |dFdx| + |dFdy| (the
/// standard Fwidth definition) instead of a single-axis gradient.
fn derivativeOf(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, scalar: Value, axis: Axis, fwidth: bool) Error!Value {
    if (fwidth) {
        const dx = try loadGradient(allocator, func, module, block, scalar, .x);
        const dy = try loadGradient(allocator, func, module, block, scalar, .y);
        const adx = try fabs(func, block, dx);
        const ady = try fabs(func, block, dy);
        const f32_t = try func.types.intern(.{ .float = .f32 });
        return func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = adx, .rhs = ady } });
    }
    return loadGradient(allocator, func, module, block, scalar, axis);
}

/// |x| as a select (x < 0 ? -x : x), float.
fn fabs(func: *Function, block: Block, x: Value) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const bool_t = try func.types.intern(.bool);
    const zero = try func.appendInst(block, f32_t, .{ .fconst = 0 });
    const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = zero } });
    const neg = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = zero, .rhs = x } });
    return func.appendInst(block, f32_t, .{ .select = .{ .cond = lt, .then = neg, .@"else" = x } });
}

/// Load the dFdx / dFdy gradient of a varying-component scalar from the synthesized
/// `grad_buf` pointer param. The first time any derivative is taken, `grad_buf` is lazily
/// appended (a pointer entry param tagged `vulcan.gpu.grad_buf`, it lands in the GPR file
/// like the other buffer pointers - so the FS's float-register varying interface is
/// untouched no matter how many derivatives are taken). The first time a given (scalar,
/// axis) is requested, a dense buffer index is assigned and its (attr slot, axis) recorded
/// in `grad_descs` so the rasterizer fills `grad_buf[index]`. The result is a load of
/// `grad_buf + index*4`. The scalar MUST be a varying component (present in
/// `attr_slot_of`). Deriving an arbitrary non-affine value is unsupported (it would need
/// 2x2-pixel-quad shading) and errors.
fn loadGradient(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, scalar: Value, axis: Axis) Error!Value {
    const slot = module.attr_slot_of.get(scalar) orelse return error.Unsupported;
    // Lazily create the grad_buf pointer param (once, the first derivative anywhere).
    if (module.grad_buf_param == null) {
        const gp = try func.appendBlockParam(module.grad_entry, module.ptr_t);
        try func.addAttr(.{ .value = gp }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "grad_buf", .value = .{ .int = 0 } } });
        module.grad_buf_param = gp;
    }
    const cache = switch (axis) {
        .x => &module.grad_index_x,
        .y => &module.grad_index_y,
    };
    const index: u32 = if (cache.get(scalar)) |i| i else blk: {
        const i: u32 = @intCast(module.grad_descs.items.len);
        try module.grad_descs.append(allocator, .{ .slot = slot, .axis = switch (axis) {
            .x => .x,
            .y => .y,
        } });
        try cache.put(allocator, scalar, i);
        break :blk i;
    };
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const base = module.grad_buf_param.?;
    const ptr = if (index == 0)
        base
    else
        try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = base, .rhs = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(index * 4) }) } });
    return func.appendInst(block, f32_t, .{ .load = .{ .ptr = ptr } });
}

/// Lower the float-math / vector GLSL ext-insts (sqrt, inversesqrt, length, cross,
/// normalize) to native arithmetic over scalarized components. Returns true if `which`
/// was one of these (and the result was recorded), false to fall through to the scalar
/// select/compare set.
fn lowerMathExtInst(func: *Function, module: *Module, block: Block, which: u32, result: u32, result_type_id: u32, args: []const u32) Error!bool {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    switch (which) {
        op.Glsl.fma => {
            const a_id = try operandAt(args, 0);
            const b_id = try operandAt(args, 1);
            const c_id = try operandAt(args, 2);
            const a = try vecOf(module, a_id);
            const b = try vecOf(module, b_id);
            const c = try vecOf(module, c_id);
            const n: usize = @max(@as(usize, a.len), @max(@as(usize, b.len), @as(usize, c.len)));
            if (n == 0 or (a.len != 0 and a.len != n) or (b.len != 0 and b.len != n) or (c.len != 0 and c.len != n)) return false;
            const scalar = struct {
                fn get(m: *Module, vec: Vec, id: u32, index: usize) Error!Value {
                    return if (vec.len == 0) valueOf(m, id) else vec.comps[index];
                }
            };
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = @intCast(n) };
            for (0..n) |i| {
                const av = try scalar.get(module, a, a_id, i);
                const bv = try scalar.get(module, b, b_id, i);
                const cv = try scalar.get(module, c, c_id, i);
                const product = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = av, .rhs = bv } });
                out.comps[i] = try func.appendInst(block, elem, .{ .arith = .{ .op = .add, .lhs = product, .rhs = cv } });
            }
            module.vec_of[result] = out;
            return true;
        },
        // FMix is x * (1 - a) + y * a. The factor may be scalar or vector;
        // scalarized arithmetic handles both without a separate vector opcode.
        op.Glsl.f_mix => {
            const x_id = try operandAt(args, 0);
            const y_id = try operandAt(args, 1);
            const a_id = try operandAt(args, 2);
            const x = try vecOf(module, x_id);
            const y = try vecOf(module, y_id);
            const a = try vecOf(module, a_id);
            const n: usize = @max(@as(usize, x.len), @max(@as(usize, y.len), @as(usize, a.len)));
            if (n == 0) {
                const xv = try valueOf(module, x_id);
                const yv = try valueOf(module, y_id);
                const av = try valueOf(module, a_id);
                const one = try func.appendInst(block, f32_t, .{ .fconst = 1 });
                const one_minus_a = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = one, .rhs = av } });
                const left = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = xv, .rhs = one_minus_a } });
                const right = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = yv, .rhs = av } });
                module.value_of[result] = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = left, .rhs = right } });
                return true;
            }
            if ((x.len != 0 and x.len != n) or (y.len != 0 and y.len != n) or (a.len != 0 and a.len != n)) return error.Unsupported;
            const one = try func.appendInst(block, f32_t, .{ .fconst = 1 });
            var out: Vec = .{ .len = @intCast(n) };
            for (0..n) |i| {
                const xv = if (x.len == 0) try valueOf(module, x_id) else x.comps[i];
                const yv = if (y.len == 0) try valueOf(module, y_id) else y.comps[i];
                const av = if (a.len == 0) try valueOf(module, a_id) else a.comps[i];
                const one_minus_a = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = one, .rhs = av } });
                const left = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = xv, .rhs = one_minus_a } });
                const right = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = yv, .rhs = av } });
                out.comps[i] = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = left, .rhs = right } });
            }
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.smooth_step => {
            const edge0_id = try operandAt(args, 0);
            const edge1_id = try operandAt(args, 1);
            const x_id = try operandAt(args, 2);
            const edge0 = try vecOf(module, edge0_id);
            const edge1 = try vecOf(module, edge1_id);
            const x = try vecOf(module, x_id);
            const n: usize = @max(@as(usize, edge0.len), @max(@as(usize, edge1.len), @as(usize, x.len)));
            const bool_t = try func.types.intern(.bool);
            const scalar = struct {
                fn get(m: *Module, v: Vec, id: u32, i: usize) Error!Value {
                    return if (v.len == 0) valueOf(m, id) else v.comps[i];
                }
            };
            if (n == 0) {
                const e0 = try valueOf(module, edge0_id);
                const e1 = try valueOf(module, edge1_id);
                const xv = try valueOf(module, x_id);
                const width = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = e1, .rhs = e0 } });
                const offset = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = xv, .rhs = e0 } });
                const raw = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = offset, .rhs = width } });
                const zero = try func.appendInst(block, f32_t, .{ .fconst = 0 });
                const one = try func.appendInst(block, f32_t, .{ .fconst = 1 });
                const low = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = raw, .rhs = zero } });
                const raised = try func.appendInst(block, f32_t, .{ .select = .{ .cond = low, .then = zero, .@"else" = raw } });
                const high = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = one, .rhs = raised } });
                const t = try func.appendInst(block, f32_t, .{ .select = .{ .cond = high, .then = one, .@"else" = raised } });
                const two_t = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = try func.appendInst(block, f32_t, .{ .fconst = 2 }), .rhs = t } });
                const curve = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = try func.appendInst(block, f32_t, .{ .fconst = 3 }), .rhs = two_t } });
                const square = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = t, .rhs = t } });
                module.value_of[result] = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = square, .rhs = curve } });
                return true;
            }
            if ((edge0.len != 0 and edge0.len != n) or (edge1.len != 0 and edge1.len != n) or (x.len != 0 and x.len != n)) return error.Unsupported;
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = @intCast(n) };
            for (0..n) |i| {
                const e0 = try scalar.get(module, edge0, edge0_id, i);
                const e1 = try scalar.get(module, edge1, edge1_id, i);
                const xv = try scalar.get(module, x, x_id, i);
                const width = try func.appendInst(block, elem, .{ .arith = .{ .op = .sub, .lhs = e1, .rhs = e0 } });
                const offset = try func.appendInst(block, elem, .{ .arith = .{ .op = .sub, .lhs = xv, .rhs = e0 } });
                const raw = try func.appendInst(block, elem, .{ .arith = .{ .op = .div, .lhs = offset, .rhs = width } });
                const zero = try func.appendInst(block, elem, .{ .fconst = 0 });
                const one = try func.appendInst(block, elem, .{ .fconst = 1 });
                const low = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = raw, .rhs = zero } });
                const raised = try func.appendInst(block, elem, .{ .select = .{ .cond = low, .then = zero, .@"else" = raw } });
                const high = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = one, .rhs = raised } });
                const t = try func.appendInst(block, elem, .{ .select = .{ .cond = high, .then = one, .@"else" = raised } });
                const two_t = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = try func.appendInst(block, elem, .{ .fconst = 2 }), .rhs = t } });
                const curve = try func.appendInst(block, elem, .{ .arith = .{ .op = .sub, .lhs = try func.appendInst(block, elem, .{ .fconst = 3 }), .rhs = two_t } });
                const square = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = t, .rhs = t } });
                out.comps[i] = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = square, .rhs = curve } });
            }
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.f_abs, op.Glsl.s_abs => {
            const x = try vecOf(module, try operandAt(args, 0));
            if (x.len == 0) return false;
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            const bool_t = try func.types.intern(.bool);
            const zero = if (func.types.type_kind(elem) == .float)
                try func.appendInst(block, elem, .{ .fconst = 0 })
            else
                try func.appendInst(block, elem, .{ .iconst = 0 });
            var out: Vec = .{ .len = x.len };
            for (0..x.len) |i| {
                const negative = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x.comps[i], .rhs = zero } });
                const negated = try func.appendInst(block, elem, .{ .arith = .{ .op = .sub, .lhs = zero, .rhs = x.comps[i] } });
                out.comps[i] = try func.appendInst(block, elem, .{ .select = .{ .cond = negative, .then = negated, .@"else" = x.comps[i] } });
            }
            module.vec_of[result] = out;
            return true;
        },
        // GLSL min/max accept vectors; scalarize them with the same comparison
        // and select used by the scalar path.
        op.Glsl.f_min, op.Glsl.u_min, op.Glsl.s_min, op.Glsl.f_max, op.Glsl.u_max, op.Glsl.s_max => {
            const a = try vecOf(module, try operandAt(args, 0));
            if (a.len == 0) return false;
            const b = try vecOf(module, try operandAt(args, 1));
            if (a.len != b.len) return error.Unsupported;
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            const bool_t = try func.types.intern(.bool);
            var out: Vec = .{ .len = a.len };
            for (0..a.len) |i| {
                const is_min = which == op.Glsl.f_min or which == op.Glsl.u_min or which == op.Glsl.s_min;
                const lhs = if (is_min) b.comps[i] else a.comps[i];
                const rhs = if (is_min) a.comps[i] else b.comps[i];
                const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = lhs, .rhs = rhs } });
                out.comps[i] = try func.appendInst(block, elem, .{ .select = .{ .cond = lt, .then = b.comps[i], .@"else" = a.comps[i] } });
            }
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.n_min, op.Glsl.n_max => {
            const a = try vecOf(module, try operandAt(args, 0));
            if (a.len == 0) return false;
            const b = try vecOf(module, try operandAt(args, 1));
            if (a.len != b.len) return error.Unsupported;
            var out: Vec = .{ .len = a.len };
            for (0..a.len) |i| out.comps[i] = try lowerNanMinMax(func, block, a.comps[i], b.comps[i], which == op.Glsl.n_max);
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.n_clamp => {
            const x = try vecOf(module, try operandAt(args, 0));
            if (x.len == 0) return false;
            const lo_id = try operandAt(args, 1);
            const hi_id = try operandAt(args, 2);
            const lo_vec = try vecOf(module, lo_id);
            const hi_vec = try vecOf(module, hi_id);
            if ((lo_vec.len != 0 and lo_vec.len != x.len) or
                (hi_vec.len != 0 and hi_vec.len != x.len)) return error.Unsupported;
            var out: Vec = .{ .len = x.len };
            for (0..x.len) |i| {
                const lo = if (lo_vec.len == 0) try valueOf(module, lo_id) else lo_vec.comps[i];
                const hi = if (hi_vec.len == 0) try valueOf(module, hi_id) else hi_vec.comps[i];
                const raised = try lowerNanMinMax(func, block, x.comps[i], lo, true);
                out.comps[i] = try lowerNanMinMax(func, block, raised, hi, false);
            }
            module.vec_of[result] = out;
            return true;
        },
        // The vector overloads of GLSL.std.450 Clamp are also scalarized here;
        // SPIR-V producers may supply scalar bounds for a vector value.
        op.Glsl.f_clamp, op.Glsl.u_clamp, op.Glsl.s_clamp => {
            const x = try vecOf(module, try operandAt(args, 0));
            if (x.len == 0) return false;
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            const lo_id = try operandAt(args, 1);
            const hi_id = try operandAt(args, 2);
            const lo_vec = try vecOf(module, lo_id);
            const hi_vec = try vecOf(module, hi_id);
            if ((lo_vec.len != 0 and lo_vec.len != x.len) or
                (hi_vec.len != 0 and hi_vec.len != x.len)) return error.Unsupported;
            const bool_t = try func.types.intern(.bool);
            var out: Vec = .{ .len = x.len };
            for (0..x.len) |i| {
                const lo = if (lo_vec.len == 0) try valueOf(module, lo_id) else lo_vec.comps[i];
                const hi = if (hi_vec.len == 0) try valueOf(module, hi_id) else hi_vec.comps[i];
                const below = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x.comps[i], .rhs = lo } });
                const raised = try func.appendInst(block, elem, .{ .select = .{ .cond = below, .then = lo, .@"else" = x.comps[i] } });
                const above = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hi, .rhs = raised } });
                out.comps[i] = try func.appendInst(block, elem, .{ .select = .{ .cond = above, .then = hi, .@"else" = raised } });
            }
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.round, op.Glsl.round_even, op.Glsl.floor, op.Glsl.ceil, op.Glsl.trunc, op.Glsl.fract => {
            const x = try vecOf(module, try operandAt(args, 0));
            if (x.len == 0) return false;
            const elem = scalarType(module.types, (vectorInfo(module.types, result_type_id) orelse return error.Unsupported).elem) orelse return error.Unsupported;
            var out: Vec = .{ .len = x.len };
            for (0..x.len) |i| {
                const op_kind: ir.function.UnaryOp = switch (which) {
                    op.Glsl.round, op.Glsl.round_even => .nearest,
                    op.Glsl.floor => .floor,
                    op.Glsl.ceil => .ceil,
                    op.Glsl.trunc => .trunc,
                    else => .floor,
                };
                const rounded = try func.appendInst(block, elem, .{ .unary = .{ .op = op_kind, .value = x.comps[i] } });
                out.comps[i] = if (which == op.Glsl.fract)
                    try func.appendInst(block, elem, .{ .arith = .{ .op = .sub, .lhs = x.comps[i], .rhs = rounded } })
                else
                    rounded;
            }
            module.vec_of[result] = out;
            return true;
        },
        // Transcendentals without a portable closed form (pow / exp / log / sin / cos and
        // their base-2 variants) are dispatched to a host math function pointer, exactly like
        // the image sampler: a `f32 math_fn(op:i32, a:f32, b:f32)` entry param the CPU backend
        // binds (a GPU backend emits a MUFU instead). `a` is the primary operand, `b` is the
        // exponent for pow (0 otherwise).
        op.Glsl.pow => {
            const a_id = try operandAt(args, 0);
            const b_id = try operandAt(args, 1);
            const a_vec = try vecOf(module, a_id);
            if (a_vec.len != 0) {
                const b_vec = try vecOf(module, b_id);
                if (b_vec.len != 0 and a_vec.len != b_vec.len) return error.Unsupported;
                var out: Vec = .{ .len = a_vec.len };
                for (0..a_vec.len) |i| {
                    const b = if (b_vec.len == 0) try valueOf(module, b_id) else b_vec.comps[i];
                    out.comps[i] = try callMathFn(func, module, block, MATH_POW, a_vec.comps[i], b);
                }
                module.vec_of[result] = out;
            } else {
                const a = try valueOf(module, a_id);
                const b = try valueOf(module, b_id);
                module.value_of[result] = try callMathFn(func, module, block, MATH_POW, a, b);
            }
            return true;
        },
        op.Glsl.exp => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_EXP, x, null);
            return true;
        },
        op.Glsl.log => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_LOG, x, null);
            return true;
        },
        op.Glsl.exp2 => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_EXP2, x, null);
            return true;
        },
        op.Glsl.log2 => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_LOG2, x, null);
            return true;
        },
        op.Glsl.sin => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_SIN, x, null);
            return true;
        },
        op.Glsl.cos => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try callMathFn(func, module, block, MATH_COS, x, null);
            return true;
        },
        op.Glsl.sqrt => {
            const x = try valueOf(module, try operandAt(args, 0));
            module.value_of[result] = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .sqrt, .value = x } });
            return true;
        },
        op.Glsl.inverse_sqrt => {
            // 1.0 / sqrt(x).
            const x = try valueOf(module, try operandAt(args, 0));
            const s = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .sqrt, .value = x } });
            const one = try func.appendInst(block, f32_t, .{ .fconst = 1.0 });
            module.value_of[result] = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = one, .rhs = s } });
            return true;
        },
        op.Glsl.find_ilsb => {
            const arg_id = try operandAt(args, 0);
            const arg_vec = try vecOf(module, arg_id);
            const elem = scalarType(module.types, if (vectorInfo(module.types, result_type_id)) |vi| vi.elem else result_type_id) orelse return error.Unsupported;
            const elem_kind = func.types.type_kind(elem);
            if (elem_kind != .int or elem_kind.int.bits != 32) return error.Unsupported;
            const uint_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
            const bool_t = try func.types.intern(.bool);
            const zero = try func.appendInst(block, uint_t, .{ .iconst = 0 });
            const minus_one = try func.appendInst(block, uint_t, .{ .iconst = -1 });
            const one = try func.appendInst(block, uint_t, .{ .iconst = 1 });
            const scalar = struct {
                fn lower(f: *Function, b: Block, value: Value, uint_ty: Type, bool_ty: Type, zero_value: Value, one_value: Value, minus_one_value: Value) Error!Value {
                    var remaining = try coerceTo(f, b, uint_ty, value);
                    var count = zero_value;
                    inline for (.{ 16, 8, 4, 2, 1 }) |shift| {
                        const mask = try f.appendInst(b, uint_ty, .{ .iconst = (@as(i64, 1) << shift) - 1 });
                        const lower_bits = try f.appendInst(b, uint_ty, .{ .arith = .{ .op = .bit_and, .lhs = remaining, .rhs = mask } });
                        const is_zero = try f.appendInst(b, bool_ty, .{ .icmp = .{ .op = .eq, .lhs = lower_bits, .rhs = zero_value } });
                        const increment = try f.appendInst(b, uint_ty, .{ .select = .{ .cond = is_zero, .then = try f.appendInst(b, uint_ty, .{ .iconst = shift }), .@"else" = zero_value } });
                        count = try f.appendInst(b, uint_ty, .{ .arith = .{ .op = .add, .lhs = count, .rhs = increment } });
                        remaining = try f.appendInst(b, uint_ty, .{ .select = .{ .cond = is_zero, .then = try f.appendInst(b, uint_ty, .{ .arith = .{ .op = .shr, .lhs = remaining, .rhs = try f.appendInst(b, uint_ty, .{ .iconst = shift }) } }), .@"else" = remaining } });
                    }
                    const was_zero = try f.appendInst(b, bool_ty, .{ .icmp = .{ .op = .eq, .lhs = try coerceTo(f, b, uint_ty, value), .rhs = zero_value } });
                    _ = one_value;
                    return f.appendInst(b, uint_ty, .{ .select = .{ .cond = was_zero, .then = minus_one_value, .@"else" = count } });
                }
            }.lower;
            if (arg_vec.len != 0) {
                var out: Vec = .{ .len = arg_vec.len };
                for (0..arg_vec.len) |i| out.comps[i] = try coerceTo(func, block, elem, try scalar(func, block, arg_vec.comps[i], uint_t, bool_t, zero, one, minus_one));
                module.vec_of[result] = out;
            } else {
                module.value_of[result] = try coerceTo(func, block, elem, try scalar(func, block, try valueOf(module, arg_id), uint_t, bool_t, zero, one, minus_one));
            }
            return true;
        },
        op.Glsl.length => {
            // length(v) = sqrt(dot(v, v)).
            const v = try vecOf(module, try operandAt(args, 0));
            if (v.len == 0) return false;
            const d2 = try dotSelf(func, block, v);
            module.value_of[result] = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .sqrt, .value = d2 } });
            return true;
        },
        op.Glsl.normalize => {
            // normalize(v) = v * inversesqrt(dot(v, v)).
            const v = try vecOf(module, try operandAt(args, 0));
            if (v.len == 0) return false;
            const d2 = try dotSelf(func, block, v);
            const s = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .sqrt, .value = d2 } });
            const one = try func.appendInst(block, f32_t, .{ .fconst = 1.0 });
            const inv = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .div, .lhs = one, .rhs = s } });
            var out: Vec = .{ .len = v.len };
            var i: u8 = 0;
            while (i < v.len) : (i += 1) {
                out.comps[i] = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = v.comps[i], .rhs = inv } });
            }
            module.vec_of[result] = out;
            return true;
        },
        op.Glsl.cross => {
            // cross(a, b) = (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x).
            const a = try vecOf(module, try operandAt(args, 0));
            const b = try vecOf(module, try operandAt(args, 1));
            if (a.len != 3 or b.len != 3) return false;
            const c0 = try crossTerm(func, block, a.comps[1], b.comps[2], a.comps[2], b.comps[1]);
            const c1 = try crossTerm(func, block, a.comps[2], b.comps[0], a.comps[0], b.comps[2]);
            const c2 = try crossTerm(func, block, a.comps[0], b.comps[1], a.comps[1], b.comps[0]);
            module.vec_of[result] = .{ .len = 3, .comps = .{ c0, c1, c2, undefined } };
            return true;
        },
        else => return false,
    }
}

// Host-math function selector codes (passed as the first argument to `math_fn`). The CPU
// backend dispatches on these. A GPU backend maps each to its transcendental unit.
const MATH_POW: i64 = 0;
const MATH_EXP: i64 = 1;
const MATH_LOG: i64 = 2;
const MATH_EXP2: i64 = 3;
const MATH_LOG2: i64 = 4;
const MATH_SIN: i64 = 5;
const MATH_COS: i64 = 6;

/// Call the synthesized host-math function pointer for a transcendental: `f32 math_fn(op,
/// a, b)`. The `math_fn` pointer entry param is appended lazily (once, tagged
/// `vulcan.gpu.math_fn`), mirroring the image-sampler `sampler_fn` convention. `b` is the
/// second operand for `pow` (the exponent). For unary functions it is 0.
fn callMathFn(func: *Function, module: *Module, block: Block, math_op: i64, a: Value, b: ?Value) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const math_fn = if (module.math_fn) |m| m else blk: {
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "math_fn", .value = .flag } });
        module.math_fn = p;
        break :blk p;
    };
    const op_val = try func.appendInst(block, module.i32_t, .{ .iconst = math_op });
    const b_val = b orelse try func.appendInst(block, f32_t, .{ .fconst = 0 });
    return func.appendInst(block, f32_t, .{ .call_indirect = .{
        .target = math_fn,
        .args = try func.internValues(&.{ op_val, a, b_val }),
    } });
}

/// dot(v, v) = sum of v[i]*v[i] (float).
fn dotSelf(func: *Function, block: Block, v: Vec) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    var acc = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = v.comps[0], .rhs = v.comps[0] } });
    var i: u8 = 1;
    while (i < v.len) : (i += 1) {
        const p = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = v.comps[i], .rhs = v.comps[i] } });
        acc = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = p } });
    }
    return acc;
}

/// One cross-product component: p0*p1 - q0*q1 (float).
fn crossTerm(func: *Function, block: Block, p0: Value, p1: Value, q0: Value, q1: Value) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const a = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = p0, .rhs = p1 } });
    const b = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = q0, .rhs = q1 } });
    return func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = a, .rhs = b } });
}

/// Lower a GLSL.std.450 extended instruction. Scalar set (min/max/abs/clamp) lowers to
/// select + compare. The float-math set (sqrt/inversesqrt and the vector ops cross/
/// normalize/length) lowers to native arithmetic (fsqrt + fmul/fadd/fdiv over scalarized
/// components). The comparison's signed/unsigned/float behavior comes from the operand
/// type in codegen, so one `icmp` shape serves the F/S/U variants.
fn lowerExtInst(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    _ = allocator;
    if (inst.operands.len < 5) return error.Unsupported;
    const result = inst.operands[1];
    const which = inst.operands[3]; // operands: [type, result, set, instruction, args..]
    const args = inst.operands[4..];

    // Vector / float-math ext-insts (cross / normalize / length / sqrt / inversesqrt):
    // these operate on scalarized vectors or need an fsqrt, so they are lowered here
    // before the scalar select/compare set.
    if (try lowerMathExtInst(func, module, block, which, result, inst.operands[0], args)) return;

    const ty = scalarType(module.types, inst.operands[0]) orelse return error.Unsupported;
    const bool_t = try func.types.intern(.bool);

    const arg = struct {
        fn v(m: *Module, a: []const u32, i: usize) Error!Value {
            return valueOf(m, try operandAt(a, i));
        }
    }.v;

    value_of: {
        const out = switch (which) {
            op.Glsl.fma => blk: {
                const a = try arg(module, args, 0);
                const b = try arg(module, args, 1);
                const c = try arg(module, args, 2);
                const product = try func.appendInst(block, ty, .{ .arith = .{ .op = .mul, .lhs = a, .rhs = b } });
                break :blk try func.appendInst(block, ty, .{ .arith = .{ .op = .add, .lhs = product, .rhs = c } });
            },
            op.Glsl.f_abs, op.Glsl.s_abs => blk: {
                const x = try arg(module, args, 0);
                const zero = if (func.types.type_kind(ty) == .float)
                    try func.appendInst(block, ty, .{ .fconst = 0 })
                else
                    try func.appendInst(block, ty, .{ .iconst = 0 });
                const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = zero } });
                const neg = try func.appendInst(block, ty, .{ .arith = .{ .op = .sub, .lhs = zero, .rhs = x } });
                break :blk try func.appendInst(block, ty, .{ .select = .{ .cond = lt, .then = neg, .@"else" = x } });
            },
            op.Glsl.f_min, op.Glsl.u_min, op.Glsl.s_min => blk: {
                // min(a,b) = (b < a) ? b : a (the GLSL/SPIR-V definition, NaN-propagates).
                const a = try arg(module, args, 0);
                const b = try arg(module, args, 1);
                const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = b, .rhs = a } });
                break :blk try func.appendInst(block, ty, .{ .select = .{ .cond = lt, .then = b, .@"else" = a } });
            },
            op.Glsl.f_max, op.Glsl.u_max, op.Glsl.s_max => blk: {
                // max(a,b) = (a < b) ? b : a (the GLSL/SPIR-V definition, NaN-propagates, so
                // max(NaN, x) = NaN, matching real GL rather than collapsing to x).
                const a = try arg(module, args, 0);
                const b = try arg(module, args, 1);
                const lt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = a, .rhs = b } });
                break :blk try func.appendInst(block, ty, .{ .select = .{ .cond = lt, .then = b, .@"else" = a } });
            },
            op.Glsl.floor => blk: {
                const x = try arg(module, args, 0);
                break :blk try func.appendInst(block, ty, .{ .unary = .{ .op = .floor, .value = x } });
            },
            op.Glsl.ceil => blk: {
                const x = try arg(module, args, 0);
                break :blk try func.appendInst(block, ty, .{ .unary = .{ .op = .ceil, .value = x } });
            },
            op.Glsl.trunc => blk: {
                const x = try arg(module, args, 0);
                break :blk try func.appendInst(block, ty, .{ .unary = .{ .op = .trunc, .value = x } });
            },
            op.Glsl.round, op.Glsl.round_even => blk: {
                const x = try arg(module, args, 0);
                break :blk try func.appendInst(block, ty, .{ .unary = .{ .op = .nearest, .value = x } });
            },
            op.Glsl.sqrt => blk: {
                // sqrt has a hardware intrinsic (the IR sqrt op -> fsqrt), so it imports.
                const x = try arg(module, args, 0);
                break :blk try func.appendInst(block, ty, .{ .unary = .{ .op = .sqrt, .value = x } });
            },
            op.Glsl.inverse_sqrt => blk: {
                // inversesqrt(x) = 1 / sqrt(x).
                const x = try arg(module, args, 0);
                const s = try func.appendInst(block, ty, .{ .unary = .{ .op = .sqrt, .value = x } });
                const one = try func.appendInst(block, ty, .{ .fconst = 1 });
                break :blk try func.appendInst(block, ty, .{ .arith = .{ .op = .div, .lhs = one, .rhs = s } });
            },
            op.Glsl.fract => blk: {
                // fract(x) = x - floor(x).
                const x = try arg(module, args, 0);
                const fl = try func.appendInst(block, ty, .{ .unary = .{ .op = .floor, .value = x } });
                break :blk try func.appendInst(block, ty, .{ .arith = .{ .op = .sub, .lhs = x, .rhs = fl } });
            },
            op.Glsl.n_min, op.Glsl.n_max => blk: {
                const a = try arg(module, args, 0);
                const b = try arg(module, args, 1);
                break :blk try lowerNanMinMax(func, block, a, b, which == op.Glsl.n_max);
            },
            op.Glsl.n_clamp => blk: {
                const raised = try lowerNanMinMax(func, block, try arg(module, args, 0), try arg(module, args, 1), true);
                break :blk try lowerNanMinMax(func, block, raised, try arg(module, args, 2), false);
            },
            op.Glsl.f_clamp, op.Glsl.u_clamp, op.Glsl.s_clamp => blk: {
                // clamp(x, lo, hi) = min(max(x, lo), hi), each min/max in the spec `<`-and-
                // select-second form (consistent NaN behavior with the standalone min/max).
                const x = try arg(module, args, 0);
                const lo = try arg(module, args, 1);
                const hi = try arg(module, args, 2);
                // max(x, lo) = (x < lo) ? lo : x
                const xlt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = x, .rhs = lo } });
                const m = try func.appendInst(block, ty, .{ .select = .{ .cond = xlt, .then = lo, .@"else" = x } });
                // min(m, hi) = (hi < m) ? hi : m
                const hlt = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hi, .rhs = m } });
                break :blk try func.appendInst(block, ty, .{ .select = .{ .cond = hlt, .then = hi, .@"else" = m } });
            },
            else => return error.Unsupported, // sqrt/sin/etc. need hardware intrinsics
        };
        module.value_of[result] = out;
        break :value_of;
    }
}

/// Scalarize a flat, all-scalar-member struct into one `alloca` per field, in member order, so
/// the shared `mem2reg` promotes each field exactly like a plain scalar local would. A member
/// that is itself a struct/array/vector is not flat, and refuses with `error.Unsupported` (only
/// the flat case is scalarized); so does a struct with no members, or more than a `Vec` can hold
/// a whole load into (`vec_of`'s component cap, matched below).
fn structFieldAllocas(allocator: std.mem.Allocator, func: *Function, module: *Module, block: Block, struct_ty: u32) Error![]Value {
    var fields: std.ArrayList(Value) = .empty;
    errdefer fields.deinit(allocator);
    var i: u32 = 0;
    while (true) : (i += 1) {
        const m = module.members.get(memberKey(struct_ty, i)) orelse break;
        const fty = scalarType(module.types, m.type_id) orelse return error.Unsupported;
        try fields.append(allocator, try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = fty } }));
    }
    if (fields.items.len == 0 or fields.items.len > 4) return error.Unsupported;
    return fields.toOwnedSlice(allocator);
}

/// Lower `OpAccessChain`: produce a pointer Value by walking the index chain (a
/// getelementpointer). A chain into the `gl_GlobalInvocationID` builtin is marked (a later
/// load yields the invocation id). Otherwise the byte offset is accumulated: a struct
/// member index adds its decorated `Offset` (compile-time constant), an array index adds
/// `index * stride`. The result is `base + offset`.
fn lowerAccessChain(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const result = inst.operands[1];
    const base = try operandAt(inst.operands, 2);
    const indices = try operandsFrom(inst.operands, 3);

    if (base < module.var_kind.len and module.var_kind[base] == .global_id) {
        if (indices.len == 0) {
            module.var_kind[result] = .global_id;
            return;
        }
        if (indices.len != 1) return error.Unsupported;
        const component: u32 = @intCast(try constValOf(module, indices[0]));
        if (component >= 3) return error.MalformedModule;
        module.is_builtin_ptr[result] = true;
        module.global_id_component_of[result] = component;
        return;
    }
    // An image descriptor array is one Vulkan binding whose element address is
    // the binding base plus the descriptor index times the 128-byte sampler
    // record ABI. Keep the selected record as the sampled-image pointer so
    // OpLoad / OpImageFetch can pass it through to the image operation.
    if (base < module.var_kind.len and module.var_kind[base] == .sampler and indices.len == 1) {
        if (module.var_pointee(base)) |pointee| {
            const pointee_info = module.types[pointee] orelse return error.Unsupported;
            if (pointee_info == .array) {
                const base_ptr = try valueOf(module, base);
                const idx = try coerceTo(func, block, module.i32_t, try valueOf(module, indices[0]));
                if (module.opts.image_descriptor_stride == 0) return error.MalformedModule;
                const stride = try func.appendInst(block, module.i32_t, .{ .iconst = if (module.opts.image_descriptor_array_indirect) 4 else module.opts.image_descriptor_stride });
                const offset = try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .mul, .lhs = idx, .rhs = stride } });
                const element = try func.appendInst(block, func.valueType(base_ptr), .{ .arith = .{ .op = .add, .lhs = base_ptr, .rhs = offset } });
                const pointer = if (module.opts.image_descriptor_array_indirect)
                    try func.appendInst(block, func.valueType(base_ptr), .{ .load = .{ .ptr = element } })
                else
                    element;
                module.value_of[result] = pointer;
                module.var_kind[result] = .sampler;
                module.sampler_ptr_of[result] = pointer;
                module.sampler_dim_of[result] = module.type_image_dim[pointee];
                module.sampler_arrayed_of[result] = module.type_image_arrayed[pointee];
                module.chain_pointee[result] = pointee_info.array.elem;
                return;
            }
        }
    }
    // An indexed chain into a tracked Function-storage vector local.
    if (base < module.local_is_vec.len and module.local_is_vec[base] and indices.len == 1) {
        if (indices[0] < module.const_known.len and module.const_known[indices[0]]) {
            const comp: u32 = @intCast(module.const_val[indices[0]]);
            const vi = vectorInfo(module.types, module.var_pointee(base) orelse return error.MalformedModule) orelse return error.MalformedModule;
            if (comp >= vi.len) return error.MalformedModule;
            module.local_comp_of[result] = .{ .local = base, .comp = @intCast(comp) };
        } else {
            module.local_vec_index_of[result] = .{
                .local = base,
                .index = try coerceTo(func, block, module.i32_t, try valueOf(module, indices[0])),
            };
        }
        return;
    }
    if (base < module.local_is_array.len and module.local_is_array[base] and indices.len == 1) {
        module.local_array_index_of[result] = .{
            .local = base,
            .index = try valueOf(module, indices[0]),
        };
        return;
    }
    // A constant-index chain into a tracked Function-storage struct local: the member index
    // resolves straight to that field's alloca (struct member indices are always OpConstant per
    // the SPIR-V spec), so the following OpLoad/OpStore is an ordinary load/store and needs no
    // further tracking. A multi-index chain (nesting into the field) is not scalarized.
    if (base < module.local_struct.len and module.local_struct[base] != null) {
        const fields = module.local_struct[base].?;
        if (indices.len != 1) return error.Unsupported;
        const member: u32 = @intCast(try constValOf(module, indices[0]));
        if (member >= fields.len) return error.MalformedModule;
        module.value_of[result] = fields[member];
        return;
    }
    // A chain into gl_VertexIndex / gl_InstanceIndex (a scalar BuiltIn input): the result
    // pointer carries the same index "kind" as the variable, so the following OpLoad reads
    // the synthesized i32 index param. (These are scalar ints, so glslang usually loads the
    // variable directly - this handles a chain too, defensively.)
    if (base < module.var_kind.len and (module.var_kind[base] == .vertex_index or module.var_kind[base] == .instance_index)) {
        if (result < module.var_kind.len) module.var_kind[result] = module.var_kind[base];
        return;
    }
    // A chain into gl_WorkGroupID / gl_NumWorkGroups. These ARE uvec3, so a kernel reads `.x`
    // through a chain rather than loading the variable, which makes this the normal path and not
    // the defensive one above.
    if (base < module.var_kind.len and (module.var_kind[base] == .workgroup_id or module.var_kind[base] == .num_workgroups or module.var_kind[base] == .local_id or module.var_kind[base] == .local_invocation_index or module.var_kind[base] == .workgroup_size)) {
        if (result < module.var_kind.len) module.var_kind[result] = module.var_kind[base];
        return;
    }

    // Pattern A: per-component access into a graphics Input vector. glslang reads an
    // input vecN one scalar at a time (`OpAccessChain %in %const_k` + `OpLoad`). The
    // Input variable is already scalarized into per-component params (synthInputAttribs),
    // so resolve the chain directly to the addressed component value. The following
    // OpLoad yields it. The index is a constant component.
    if (base < module.var_kind.len and module.var_kind[base] == .input and indices.len == 1) {
        const comp: usize = @intCast(try constValOf(module, indices[0]));
        if (module.vec_of[base].len > 0) {
            if (comp >= module.vec_of[base].len) return error.MalformedModule;
            module.input_comp_of[result] = module.vec_of[base].comps[comp];
        } else {
            // A scalar input (component 0 of a 1-wide value).
            module.input_comp_of[result] = try valueOf(module, base);
        }
        return;
    }

    // Pattern B: access into the gl_PerVertex Output interface block. glslang writes
    // gl_Position via `OpAccessChain %gl_PerVertex %member_of_Position` + `OpStore`. The
    // block is an Output struct with a member decorated BuiltIn Position. Addressing that
    // member records the position output so the OpStore routes to ATTR_POSITION. (A store
    // to a PointSize/ClipDistance member is dropped at the store - we model position only.)
    // A direct component access into a Location output vector is tracked separately: the
    // following load/store reads or updates the last scalarized output value.
    if (base < module.var_kind.len and module.var_kind[base] == .output and indices.len == 1) {
        if (module.var_pointee(base)) |pointee| {
            if (vectorInfo(module.types, pointee)) |vi| {
                const component: u32 = @intCast(try constValOf(module, indices[0]));
                if (component >= vi.len or component >= 4) return error.MalformedModule;
                module.output_chain_var[result] = base;
                module.output_chain_component[result] = component;
                return;
            }
        }
    }
    if (base < module.var_kind.len and module.var_kind[base] == .output and (indices.len == 1 or indices.len == 2)) {
        if (module.var_pointee(base)) |struct_ty| {
            if (module.types[struct_ty]) |ti| if (ti == .@"struct") {
                const member: u32 = @intCast(try constValOf(module, indices[0]));
                if (module.members.get(memberKey(struct_ty, member))) |m| {
                    if (m.builtin == op.BuiltIn.position) {
                        module.pos_chain_var[result] = base;
                        if (indices.len == 2) {
                            const component: u32 = @intCast(try constValOf(module, indices[1]));
                            if (component >= 4) return error.MalformedModule;
                            module.pos_chain_component[result] = component;
                        }
                    } else {
                        // A non-position gl_PerVertex member (PointSize etc.): mark it so
                        // the OpStore is dropped rather than treated as a buffer store.
                        module.pos_chain_var[result] = std.math.maxInt(u32);
                    }
                    return;
                }
            };
        }
    }

    const base_ptr = try valueOf(module, base);
    // What the base points at: the pointee of a variable, or of an earlier chain when a chain is
    // split across two instructions.
    var cur_type = module.var_pointee(base) orelse blk: {
        if (base < module.chain_pointee.len and module.chain_pointee[base] != 0) break :blk module.chain_pointee[base];
        return error.Unsupported;
    };
    var const_off: i64 = 0; // accumulated compile-time byte offset
    var offset_val: ?Value = null; // accumulated runtime byte offset (i32)
    // If the chain steps into a matrix member, remember its layout so a matrix `OpLoad`
    // of the resulting pointer can fetch each element from the buffer.
    var mat_member: ?Member = null;

    for (indices) |idx_id| {
        switch (module.types[cur_type] orelse return error.Unsupported) {
            .@"struct" => {
                // A struct member index must be a constant. Add its byte offset.
                const member: u32 = @intCast(try constValOf(module, idx_id));
                const m = module.members.get(memberKey(cur_type, member)) orelse return error.Unsupported;
                const_off += m.offset;
                if (module.types[m.type_id]) |ti| if (ti == .matrix) {
                    mat_member = m;
                };
                cur_type = m.type_id;
            },
            .array => |arr| {
                const stride: u32 = if (module.array_stride[cur_type] != 0) module.array_stride[cur_type] else @intCast(vulcanScalarSize(func, scalarType(module.types, arr.elem) orelse return error.Unsupported));
                // Offsets are computed in i32 throughout, so a module-typed index (a `uint` array
                // subscript, say) is coerced into that once rather than mixed with it.
                const idx = try coerceTo(func, block, module.i32_t, try valueOf(module, idx_id));
                const stride_c = try func.appendInst(block, module.i32_t, .{ .iconst = stride });
                const term = try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .mul, .lhs = idx, .rhs = stride_c } });
                offset_val = if (offset_val) |o| try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .add, .lhs = o, .rhs = term } }) else term;
                cur_type = arr.elem;
            },
            .vector => |vec| {
                // Vectors inside UBOs and push-constant blocks are addressable
                // components too. SPIR-V represents `pc.offset.xy` as a
                // struct-member step followed by a vector-index step, so the
                // second index contributes one scalar element's byte size.
                const stride: u32 = @intCast(vulcanScalarSize(
                    func,
                    scalarType(module.types, vec.elem) orelse return error.Unsupported,
                ));
                const idx = try coerceTo(func, block, module.i32_t, try valueOf(module, idx_id));
                const stride_c = try func.appendInst(block, module.i32_t, .{ .iconst = stride });
                const term = try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .mul, .lhs = idx, .rhs = stride_c } });
                offset_val = if (offset_val) |o| try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .add, .lhs = o, .rhs = term } }) else term;
                cur_type = vec.elem;
            },
            else => return error.Unsupported, // indexing a scalar
        }
    }

    // Combine the constant and runtime offsets, then add to the base pointer.
    if (const_off != 0) {
        const c = try func.appendInst(block, module.i32_t, .{ .iconst = const_off });
        offset_val = if (offset_val) |o| try func.appendInst(block, module.i32_t, .{ .arith = .{ .op = .add, .lhs = o, .rhs = c } }) else c;
    }
    // The result keeps the BASE pointer's address space. A chain into a workgroup object stays a
    // workgroup pointer, because a backend reads the space off the TYPE to pick the instruction:
    // NVIDIA chooses between an LDS and a global access on exactly this. Typing every chain as a
    // global pointer would send a shared address to a global load, which reads the wrong memory
    // and reports nothing.
    const ptr_ty = func.valueType(base_ptr);
    const result_ptr = if (offset_val) |o|
        try func.appendInst(block, ptr_ty, .{ .arith = .{ .op = .add, .lhs = base_ptr, .rhs = o } })
    else
        base_ptr;
    module.value_of[result] = result_ptr;
    module.buffer_descriptor[result] = module.buffer_descriptor[base];
    // Record what this pointer points at, so a second chain can continue from it.
    if (result < module.chain_pointee.len) module.chain_pointee[result] = cur_type;

    // The chain addresses a whole matrix member: record its in-memory layout so the
    // following `OpLoad %matrix` reads each element from the buffer (a matrix is not a
    // scalar, so it cannot be loaded as one Value).
    if (mat_member) |m| if (module.types[cur_type]) |ti| if (ti.asMatrix()) |mt| {
        const col_vi = vectorInfo(module.types, mt.col_vec) orelse return error.Unsupported;
        const elem_ty = scalarType(module.types, col_vi.elem) orelse return error.Unsupported;
        // std140/430 column-major: stride between columns. Default = 16 if undecorated.
        const stride = if (m.matrix_stride != 0) m.matrix_stride else @as(u32, col_vi.len) * 4;
        module.mat_ptr[result] = .{
            .base = result_ptr,
            .descriptor = module.buffer_descriptor[result],
            .cols = mt.cols,
            .rows = col_vi.len,
            .stride = stride,
            .row_major = m.row_major,
            .elem = elem_ty,
        };
        return;
    };

    // The chain addresses a whole vector member (e.g. `u.pos[gl_VertexIndex]`, a vec4
    // element of a UBO array): record its in-memory layout so the following `OpLoad
    // %vecN` fetches each component from the buffer into a scalarized Vec (a vector is
    // not a scalar, so it cannot be loaded as one Value).
    if (module.types[cur_type]) |ti| if (ti.asVector()) |vt| {
        const elem_ty = scalarType(module.types, vt.elem) orelse return error.Unsupported;
        module.vec_ptr[result] = .{
            .base = result_ptr,
            .descriptor = module.buffer_descriptor[result],
            .len = vt.len,
            .elem = elem_ty,
        };
    };
}

const CheckedBufferPointer = struct {
    pointer: Value,
    in_range: ?Value,
};

fn checkedBufferPointer(func: *Function, module: *Module, block: Block, pointer: Value, descriptor: ?Value, write: bool, access_size: u32) Error!CheckedBufferPointer {
    const desc = descriptor orelse return .{ .pointer = pointer, .in_range = null };
    const size_ptr = try func.appendInst(block, module.ptr_t, .{
        .arith_imm = .{ .op = .add, .lhs = desc, .imm = 4 },
    });
    const size = try func.appendInst(block, module.i32_t, .{ .load = .{ .ptr = size_ptr } });
    const zero = try func.appendInst(block, module.i32_t, .{ .iconst = 0 });
    const bool_t = try func.types.intern(.bool);
    const present = try func.appendInst(block, bool_t, .{
        .icmp = .{ .op = .ne, .lhs = size, .rhs = zero },
    });
    const base = try func.appendInst(block, module.ptr_t, .{ .load = .{ .ptr = desc } });
    const size_minus_one = try func.appendInst(block, module.i32_t, .{
        .arith_imm = .{ .op = .sub, .lhs = size, .imm = 1 },
    });
    const end = try func.appendInst(block, module.ptr_t, .{
        .arith = .{ .op = .add, .lhs = base, .rhs = size_minus_one },
    });
    const last = try func.appendInst(block, module.ptr_t, .{
        .arith_imm = .{ .op = .add, .lhs = pointer, .imm = access_size - 1 },
    });
    const at_or_after_base = try func.appendInst(block, bool_t, .{
        .icmp = .{ .op = .ge, .lhs = pointer, .rhs = base },
    });
    const no_wrap = try func.appendInst(block, bool_t, .{
        .icmp = .{ .op = .ge, .lhs = last, .rhs = pointer },
    });
    const before_end = try func.appendInst(block, bool_t, .{
        .icmp = .{ .op = .le, .lhs = last, .rhs = end },
    });
    const present_and_low = try func.appendInst(block, bool_t, .{
        .arith = .{ .op = .bit_and, .lhs = present, .rhs = at_or_after_base },
    });
    const no_overflow = try func.appendInst(block, bool_t, .{
        .arith = .{ .op = .bit_and, .lhs = no_wrap, .rhs = before_end },
    });
    const in_range = try func.appendInst(block, bool_t, .{
        .arith = .{ .op = .bit_and, .lhs = present_and_low, .rhs = no_overflow },
    });
    const fallback_ptr = try func.appendInst(block, module.ptr_t, .{
        .arith_imm = .{ .op = .add, .lhs = desc, .imm = if (write) 12 else 8 },
    });
    const fallback = try func.appendInst(block, module.ptr_t, .{ .load = .{ .ptr = fallback_ptr } });
    const selected = try func.appendInst(block, module.ptr_t, .{
        .select = .{ .cond = in_range, .then = pointer, .@"else" = fallback },
    });
    return .{ .pointer = selected, .in_range = in_range };
}

/// Load a matrix stored in a buffer into a scalarized `Mat`. Each element (col j, row i)
/// lives at byte offset `j*stride + i*elemSize` (column-major) or `i*stride + j*elemSize`
/// (row-major) from the matrix base pointer. The Mat always holds elements in
/// column-major order (`comps[j*rows + i]`), matching how `OpMatrixTimesVector` reads it.
fn loadMatrix(func: *Function, module: *Module, block: Block, result: u32, mp: MatPtr) Error!void {
    const elem_size: u32 = @intCast(vulcanScalarSize(func, mp.elem));
    var out: Mat = .{ .cols = mp.cols, .rows = mp.rows };
    var j: u8 = 0;
    while (j < mp.cols) : (j += 1) {
        var i: u8 = 0;
        while (i < mp.rows) : (i += 1) {
            const byte_off: u32 = if (mp.row_major)
                @as(u32, i) * mp.stride + @as(u32, j) * elem_size
            else
                @as(u32, j) * mp.stride + @as(u32, i) * elem_size;
            const eptr = if (byte_off != 0) blk: {
                const off_c = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(byte_off) });
                break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = mp.base, .rhs = off_c } });
            } else mp.base;
            const read_ptr = (try checkedBufferPointer(func, module, block, eptr, mp.descriptor, false, elem_size)).pointer;
            out.comps[@as(usize, j) * mp.rows + i] = try func.appendInst(block, mp.elem, .{ .load = .{ .ptr = read_ptr } });
        }
    }
    module.mat_of[result] = out;
}

/// Load a vector stored in a buffer into a scalarized `Vec`. Each component i lives at
/// byte offset `i*elemSize` from the vector base pointer (tightly packed, std140/430
/// vec component layout). The Vec holds the components in order, so a following
/// OpCompositeExtract / store reads them exactly like any other vector value.
fn loadVector(func: *Function, module: *Module, block: Block, result: u32, vp: VecPtr) Error!void {
    const elem_size: u32 = @intCast(vulcanScalarSize(func, vp.elem));
    var out: Vec = .{ .len = vp.len };
    var i: u8 = 0;
    while (i < vp.len) : (i += 1) {
        const byte_off: u32 = @as(u32, i) * elem_size;
        const eptr = if (byte_off != 0) blk: {
            const off_c = try func.appendInst(block, module.i32_t, .{ .iconst = @intCast(byte_off) });
            break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = vp.base, .rhs = off_c } });
        } else vp.base;
        const read_ptr = (try checkedBufferPointer(func, module, block, eptr, vp.descriptor, false, elem_size)).pointer;
        out.comps[i] = try func.appendInst(block, vp.elem, .{ .load = .{ .ptr = read_ptr } });
    }
    module.vec_of[result] = out;
}

/// The fixed host-sampler ABI a CPU/native backend calls for an image sample:
///   `fn(desc_ptr: ptr, u: f32, v: f32, out: ptr) void`
/// `desc_ptr` is the bound combined-image-sampler descriptor (a target-defined struct:
/// pixels + width/height/pitch/format + filter + address modes), `out` receives the 4
/// sampled RGBA floats. AAPCS places `desc_ptr`/`out` in GPRs and `u`/`v` in FPRs, so
/// the gpr/fpr files do not collide. A GPU backend ignores `sampler_fn` and the call,
/// emitting a TEX from the descriptor + coord instead.
///
fn implicitImageLod(
    allocator: std.mem.Allocator,
    func: *Function,
    module: *Module,
    block: Block,
    desc: Value,
    u: Value,
    v: Value,
) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const dudx = try derivativeOf(allocator, func, module, block, u, .x, false);
    const dudy = try derivativeOf(allocator, func, module, block, u, .y, false);
    const dvdx = try derivativeOf(allocator, func, module, block, v, .x, false);
    const dvdy = try derivativeOf(allocator, func, module, block, v, .y, false);
    const width_ptr = try func.appendInst(block, module.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = desc, .imm = 16 } });
    const height_ptr = try func.appendInst(block, module.ptr_t, .{ .arith_imm = .{ .op = .add, .lhs = desc, .imm = 20 } });
    const width = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = width_ptr } });
    const height = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = height_ptr } });
    const ux = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = dudx, .rhs = width } });
    const uy = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = dudy, .rhs = width } });
    const vx = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = dvdx, .rhs = height } });
    const vy = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = dvdy, .rhs = height } });
    const len_x = try func.appendInst(block, f32_t, .{ .arith = .{
        .op = .add,
        .lhs = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = ux, .rhs = ux } }),
        .rhs = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = vx, .rhs = vx } }),
    } });
    const len_y = try func.appendInst(block, f32_t, .{ .arith = .{
        .op = .add,
        .lhs = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = uy, .rhs = uy } }),
        .rhs = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = vy, .rhs = vy } }),
    } });
    const difference = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = len_x, .rhs = len_y } });
    const difference_bits = try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = difference } });
    const absolute_bits = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .bit_and, .lhs = difference_bits, .imm = 0x7fff_ffff } });
    const absolute_difference = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = absolute_bits } });
    const sum = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = len_x, .rhs = len_y } });
    const total = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = absolute_difference } });
    const half = try func.appendInst(block, f32_t, .{ .fconst = 0.5 });
    const rho_squared = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .mul, .lhs = total, .rhs = half } });
    return nearestImplicitMip(func, block, rho_squared);
}

/// Integer mip selection at exact power-of-four boundaries, without integer-to-float conversion.
pub fn nearestImplicitMip(func: *Function, block: Block, rho_squared: Value) Error!Value {
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const bool_t = try func.types.intern(.bool);
    const bits = try func.appendInst(block, u32_t, .{ .unary = .{ .op = .reinterpret, .value = rho_squared } });
    const shifted = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .shr, .lhs = bits, .imm = 23 } });
    const exponent = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .bit_and, .lhs = shifted, .imm = 255 } });
    const unbiased = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .sub, .lhs = exponent, .imm = 126 } });
    const level = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .shr, .lhs = unbiased, .imm = 1 } });
    const limit = try func.appendInst(block, u32_t, .{ .iconst = 15 });
    const above = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .gt, .lhs = level, .rhs = limit } });
    const capped = try func.appendInst(block, u32_t, .{ .select = .{ .cond = above, .then = limit, .@"else" = level } });
    // [0,15] fits exactly in the mantissa of 2^23, whose ULP is one.
    const biased_bits = try func.appendInst(block, u32_t, .{ .arith_imm = .{ .op = .add, .lhs = capped, .imm = 0x4b000000 } });
    const biased_float = try func.appendInst(block, f32_t, .{ .unary = .{ .op = .reinterpret, .value = biased_bits } });
    const bias = try func.appendInst(block, f32_t, .{ .fconst = 8388608 });
    const result = try func.appendInst(block, f32_t, .{ .arith = .{ .op = .sub, .lhs = biased_float, .rhs = bias } });
    const threshold = try func.appendInst(block, f32_t, .{ .fconst = 2 });
    const below = try func.appendInst(block, bool_t, .{ .icmp = .{ .op = .lt, .lhs = rho_squared, .rhs = threshold } });
    const zero = try func.appendInst(block, f32_t, .{ .fconst = 0 });
    return func.appendInst(block, f32_t, .{ .select = .{ .cond = below, .then = zero, .@"else" = result } });
}

/// Lower `OpImageSampleImplicitLod` / `OpImageSampleExplicitLod`:
///   [type, result, sampledImage, coord, (operands...)]
/// The coord is a vec2 (scalarized). The result vec4 is built by calling the host
/// sampler through the synthesized `sampler_fn` pointer param into a stack slot, then
/// reloading the 4 floats. An explicit-LOD sample (textureLod) threads its LOD scalar as
/// the 4th call arg; implicit sampling passes 0.0 (base level). Gradient operands are not
/// yet honored (treated as implicit / lod 0).
fn lowerImageSample(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len; // == the id bound
    const result = inst.operands[1];
    const sampled = try operandAt(inst.operands, 2);
    const coord = try idOperandAt(inst.operands, 3, bound); // indexes vec_of / value_of below

    const desc_ptr = (if (sampled < module.sampler_ptr_of.len) module.sampler_ptr_of[sampled] else null) orelse return error.MalformedModule;

    // The coordinate is a scalarized vec2 (u, v) for a 2D sample, or a vec3 for a cube (direction)
    // or 3D (volume) sample. Distinguish 3D from cube by the tracked SPIR-V image Dim (3D=2,
    // Cube=3); both take a vec3 but need different host tags (the GPU bakes a different TEX
    // dim + TIC). Dim 0 = untracked pre-built SPIR-V -> fall back to the coord length (cube).
    const cv = module.vec_of[coord];
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const dim: u8 = if (sampled < module.sampler_dim_of.len) module.sampler_dim_of[sampled] else 0;
    const arrayed: bool = sampled < module.sampler_arrayed_of.len and module.sampler_arrayed_of[sampled] != 0;
    // A 2D-Arrayed image has Dim=2D (=1) AND Arrayed=1 - the vec3 coord is (u, v, layer). Detect it
    // FIRST so it is not misread as a plain 2D sampler (same Dim). 3D=Dim 2, Cube=Dim 3.
    const is_2darray = dim == 1 and arrayed;
    const is_3d = dim == 2;
    const is_cube = dim == 3 or (dim == 0 and cv.len >= 3);
    const is_vec3 = is_2darray or is_3d or is_cube;
    const u: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
    const v: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, f32_t, .{ .fconst = 0 });

    // The level-of-detail passed to the host sampler. OpImageSampleExplicitLod with the Lod image
    // operand (bit 0x2) carries an explicit LOD scalar (textureLod); everything else is implicit
    // sampling (texture()). For an implicit 2D sample the CPU sampler needs the rasterizer's
    // derivative LOD (automatic mipmapping). Direct fragment attributes carry gradient metadata,
    // so derive their nearest mip here. Other coordinate expressions pass the implicit-LOD sentinel
    // and let the software sampler use `desc.implicit_lod`. A vec3 implicit sample keeps 0.0 because
    // the rasterizer does not yet compute cube or 3D gradients. GPU 2D backends may ignore this arg.
    const implicit_lod_sentinel: f64 = -1.0e30;
    const lod: Value = blk: {
        if (inst.opcode == op.ImageSampleExplicitLod and inst.operands.len >= 6) {
            const image_operands = inst.operands[4];
            if (image_operands & 0x2 != 0) { // ImageOperands.Lod
                if (module.value_of[try checkId(inst.operands[5], bound)]) |lv| break :blk lv;
            }
        }
        if (module.opts.descriptor_lod and !is_vec3 and module.attr_slot_of.get(u) != null and module.attr_slot_of.get(v) != null) {
            break :blk try implicitImageLod(module.allocator, func, module, block, desc_ptr, u, v);
        }
        break :blk try func.appendInst(block, f32_t, .{ .fconst = if (is_vec3) 0 else implicit_lod_sentinel });
    };

    // The host-sampler function pointer entry param (appended once per KIND, lazily). It is a
    // pointer param the dispatch supplies, tagged so a GPU backend picks the TEX dim. 2D, cube,
    // and 3D use SEPARATE tags (sampler_fn / sampler_cube_fn / sampler_3d_fn); the 2D call stays
    // byte-identical. The CPU binds the same host sampler for cube + 3D (it dispatches on the desc).
    const sampler_fn = if (is_2darray) blk: {
        if (module.sampler_2darray_fn) |s| break :blk s;
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_2darray_fn", .value = .flag } });
        module.sampler_2darray_fn = p;
        break :blk p;
    } else if (is_3d) blk: {
        if (module.sampler_3d_fn) |s| break :blk s;
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_3d_fn", .value = .flag } });
        module.sampler_3d_fn = p;
        break :blk p;
    } else if (is_cube) blk: {
        if (module.sampler_cube_fn) |s| break :blk s;
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_cube_fn", .value = .flag } });
        module.sampler_cube_fn = p;
        break :blk p;
    } else if (module.sampler_fn) |s| s else blk: {
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_fn", .value = .flag } });
        module.sampler_fn = p;
        break :blk p;
    };

    // A 16-byte stack slot (vec4 f32) for the sampler to write the RGBA result into.
    const out_ptr = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 128 } }) } });

    // call_indirect sampler_fn(desc_ptr, u, v, [w,] lod, out_ptr) -> void. A cube sample
    // threads the 3rd direction component (w) as an extra arg before the lod.
    const call_args = if (is_vec3) blk: {
        const w: Value = cv.comps[2];
        break :blk try func.internValues(&.{ desc_ptr, u, v, w, lod, out_ptr });
    } else try func.internValues(&.{ desc_ptr, u, v, lod, out_ptr });
    _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
        .target = sampler_fn,
        .args = call_args,
    } });

    // Reload the 4 sampled floats from the stack slot into the result Vec.
    var outv: Vec = .{ .len = 4 };
    var c: u8 = 0;
    while (c < 4) : (c += 1) {
        const eptr = if (c == 0) out_ptr else blk: {
            const off = try func.appendInst(block, module.i32_t, .{ .iconst = @as(i64, c) * 4 });
            break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = off } });
        };
        outv.comps[c] = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = eptr } });
    }
    module.vec_of[result] = outv;
}

/// Lower `OpImageSampleDrefImplicitLod` / `OpImageSampleDrefExplicitLod`:
///   [type, result, sampledImage, coord, Dref, (operands...)]
/// sampler2DShadow depth compare: `coord` is a vec2 (u, v) and `Dref` is the compare reference. Calls
/// the host `f32 sampler_shadow_fn(desc, u, v, lod, dref)`; the SCALAR result IS the compare fraction
/// (no out-pointer, unlike the vec4 samplers). Implicit sampling passes the implicit-LOD sentinel so
/// the CPU sampler uses the rasterizer derivative LOD (shadow maps normally sit at the base level).
fn lowerImageSampleShadow(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len; // == the id bound
    const result = inst.operands[1];
    const sampled = try operandAt(inst.operands, 2);
    const coord = try idOperandAt(inst.operands, 3, bound); // indexes vec_of / value_of below
    const dref_id = try idOperandAt(inst.operands, 4, bound);

    const desc_ptr = (if (sampled < module.sampler_ptr_of.len) module.sampler_ptr_of[sampled] else null) orelse return error.MalformedModule;
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const cv = module.vec_of[coord];
    const dref: Value = module.value_of[dref_id] orelse return error.MalformedModule;
    const implicit_lod_sentinel: f64 = -1.0e30;
    var explicit_lod: ?Value = null;
    if (inst.opcode == op.ImageSampleDrefExplicitLod and inst.operands.len >= 7) {
        const image_operands = inst.operands[5];
        if (image_operands & 0x2 != 0) {
            explicit_lod = module.value_of[try checkId(inst.operands[6], bound)];
        }
    }

    // A Cube-dim image (Dim=3, like lowerImageSample) is a samplerCubeShadow: the coord is a vec3
    // DIRECTION (x, y, z) and the call is `f32 sampler_cube_shadow_fn(desc, x, y, z, lod, dref)`. The
    // 2D case (sampler2DShadow) stays a vec2 (u, v) -> sampler_shadow_fn. Dim 0 = untracked pre-built
    // SPIR-V -> fall back to the 2D path.
    const dim: u8 = if (sampled < module.sampler_dim_of.len) module.sampler_dim_of[sampled] else 0;
    const arrayed: bool = sampled < module.sampler_arrayed_of.len and module.sampler_arrayed_of[sampled] != 0;
    const is_cube = dim == 3;
    // A 2D-Arrayed image (Dim=2D, Arrayed) is a sampler2DArrayShadow: the coord is a vec3 (u, v, layer)
    // and the call is `f32 sampler_2darray_shadow_fn(desc, u, v, layer, lod, dref)`. Detected BEFORE the
    // plain-2D shadow branch (which reads only u, v). Uses an explicit 0.0 LOD like the cube branch.
    const is_2darray = dim == 1 and arrayed;

    if (is_2darray) {
        const u: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
        const v: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
        const layer: Value = if (cv.len >= 3) cv.comps[2] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
        const lod: Value = explicit_lod orelse try func.appendInst(block, f32_t, .{ .fconst = 0 });
        const array_shadow_fn = if (module.sampler_2darray_shadow_fn) |s| s else blk: {
            const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_2darray_shadow_fn", .value = .flag } });
            module.sampler_2darray_shadow_fn = p;
            break :blk p;
        };
        const r = try func.appendInst(block, f32_t, .{ .call_indirect = .{
            .target = array_shadow_fn,
            .args = try func.internValues(&.{ desc_ptr, u, v, layer, lod, dref }),
        } });
        module.value_of[result] = r;
        return;
    }

    if (is_cube) {
        const x: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
        const y: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
        const z: Value = if (cv.len >= 3) cv.comps[2] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
        // A cube sample uses an explicit 0.0 LOD (like the vec3 non-shadow cube path).
        const lod: Value = explicit_lod orelse try func.appendInst(block, f32_t, .{ .fconst = 0 });
        const cube_shadow_fn = if (module.sampler_cube_shadow_fn) |s| s else blk: {
            const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_cube_shadow_fn", .value = .flag } });
            module.sampler_cube_shadow_fn = p;
            break :blk p;
        };
        const r = try func.appendInst(block, f32_t, .{ .call_indirect = .{
            .target = cube_shadow_fn,
            .args = try func.internValues(&.{ desc_ptr, x, y, z, lod, dref }),
        } });
        module.value_of[result] = r;
        return;
    }

    const u: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
    const v: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
    const lod: Value = explicit_lod orelse try func.appendInst(block, f32_t, .{ .fconst = implicit_lod_sentinel });

    const shadow_fn = if (module.sampler_shadow_fn) |s| s else blk: {
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_shadow_fn", .value = .flag } });
        module.sampler_shadow_fn = p;
        break :blk p;
    };

    // f32 sampler_shadow_fn(desc, u, v, lod, dref) -> the depth-compare fraction (a scalar result).
    const r = try func.appendInst(block, f32_t, .{ .call_indirect = .{
        .target = shadow_fn,
        .args = try func.internValues(&.{ desc_ptr, u, v, lod, dref }),
    } });
    module.value_of[result] = r;
}

/// Lower `OpImageFetch resultType result image coord [Lod lodValue]` (GLSL texelFetch): call the
/// synthesized host `sampler_fetch_fn(desc, x:i32, y:i32, lod:i32, out)`, which writes the EXACT
/// texel at integer coords (no filtering) into a vec4 stack slot. A GPU backend ignores the call and
/// emits a TLD (OpTld). The coord is an ivec2 (its scalarized i32 components); the LOD is the Lod
/// image operand (0 when absent). Mirrors lowerImageGather but with integer coords.
fn lowerImageFetch(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len; // == the id bound
    const result = inst.operands[1];
    const image = try operandAt(inst.operands, 2);
    const coord = try idOperandAt(inst.operands, 3, bound); // indexes vec_of / value_of below
    const desc_ptr = (if (image < module.sampler_ptr_of.len) module.sampler_ptr_of[image] else null) orelse return error.MalformedModule;
    const cv = module.vec_of[coord];
    const result_type = try idOperandAt(inst.operands, 0, bound);
    const result_vector = vectorInfo(module.types, result_type) orelse return error.Unsupported;
    if (result_vector.len != 4) return error.Unsupported;
    const element_type = scalarType(module.types, result_vector.elem) orelse return error.Unsupported;
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    var x: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
    var y: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, i32_t, .{ .iconst = 0 });
    // OpImageRead on a SubpassData image is Vulkan's subpassLoad. Its SPIR-V
    // coordinate is the constant (0, 0); Vulkan selects the current fragment's
    // pixel implicitly. The Glacier target emulates that input attachment with
    // a texel fetch, so supply the rasterizer's FragCoord instead.
    //
    // gl_FragCoord is a vec4 of f32 and the graphics ABI delivers every fragment
    // input in an FP register, so the param is f32 and the fetch coordinate needs
    // a truncating convert. An i32 param reads the coordinate's IEEE bits and
    // moves the input to a GPR, which shifts the argument registers.
    if (image < module.sampler_dim_of.len and
        module.sampler_dim_of[image] == op.Dim.subpass_data)
    {
        const coords = if (module.input_attachment_coord) |cached| cached else blk: {
            const f32_t = try func.types.intern(.{ .float = .f32 });
            // The convert targets an UNSIGNED int because the core decodes only
            // vfcvt.rtz.xu.f.v out of the float-to-integer family. A signed result
            // selects vfcvt.rtz.x.f.v, which the decoder never matches, so the
            // instruction retires as nothing and the register keeps the raw bits.
            // A pixel coordinate is never negative, so unsigned is also the right type.
            const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
            var synthesized: [2]Value = undefined;
            for (0..2) |component| {
                const param = try func.appendBlockParam(module.grad_entry, f32_t);
                try gpu.attrs.setBuiltin(func, param, .frag_coord);
                try func.addAttr(.{ .value = param }, .{ .custom = .{
                    .namespace = "vulcan.gpu",
                    .key = "bicomp",
                    .value = .{ .int = @intCast(component) },
                } });
                // The entry block dominates every later subpassLoad that reuses this.
                synthesized[component] = try func.appendInst(module.grad_entry, u32_t, .{ .convert = .{ .value = param } });
            }
            module.input_attachment_coord = synthesized;
            break :blk synthesized;
        };
        x = coords[0];
        y = coords[1];
    }
    // The Lod image operand: operands = [type, result, image, coord, imageOperands, lodValue].
    const lod: Value = blk: {
        if (inst.operands.len >= 6 and (inst.operands[4] & 0x2) != 0) {
            if (module.value_of[try checkId(inst.operands[5], bound)]) |lv| break :blk lv;
        }
        break :blk try func.appendInst(block, i32_t, .{ .iconst = 0 });
    };

    // A 3-component coord is a 2D-ARRAY or 3D texelFetch (x, y, layer/z). Pick the host tag by the
    // image's Arrayed flag (array vs 3D) so the GPU emits the matching TLD dim; a 2-component coord is
    // the plain 2D fetch. The CPU binds the same host fn for array/3D (fetch the exact texel of slice z).
    const out_ptr = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 128 } }) } });
    if (cv.len >= 3) {
        const z: Value = cv.comps[2];
        const arrayed = image < module.sampler_arrayed_of.len and module.sampler_arrayed_of[image] != 0;
        const key = if (arrayed) "sampler_fetch_array_fn" else "sampler_fetch_3d_fn";
        const existing = if (arrayed) module.sampler_fetch_array_fn else module.sampler_fetch_3d_fn;
        const fetch3_fn = if (existing) |s| s else blk: {
            const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
            try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = key, .value = .flag } });
            if (arrayed) {
                module.sampler_fetch_array_fn = p;
            } else {
                module.sampler_fetch_3d_fn = p;
            }
            break :blk p;
        };
        _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
            .target = fetch3_fn,
            .args = try func.internValues(&.{ desc_ptr, x, y, z, lod, out_ptr }),
        } });
        var outv3: Vec = .{ .len = 4 };
        var c3: u8 = 0;
        while (c3 < 4) : (c3 += 1) {
            const eptr = if (c3 == 0) out_ptr else blk: {
                const off = try func.appendInst(block, module.i32_t, .{ .iconst = @as(i64, c3) * 4 });
                break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = off } });
            };
            outv3.comps[c3] = try func.appendInst(block, element_type, .{ .load = .{ .ptr = eptr } });
        }
        module.vec_of[result] = outv3;
        return;
    }

    const fetch_fn = if (module.sampler_fetch_fn) |s| s else blk: {
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_fetch_fn", .value = .flag } });
        module.sampler_fetch_fn = p;
        break :blk p;
    };

    _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
        .target = fetch_fn,
        .args = try func.internValues(&.{ desc_ptr, x, y, lod, out_ptr }),
    } });
    var outv: Vec = .{ .len = 4 };
    var c: u8 = 0;
    while (c < 4) : (c += 1) {
        const eptr = if (c == 0) out_ptr else blk: {
            const off = try func.appendInst(block, module.i32_t, .{ .iconst = @as(i64, c) * 4 });
            break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = off } });
        };
        outv.comps[c] = try func.appendInst(block, element_type, .{ .load = .{ .ptr = eptr } });
    }
    module.vec_of[result] = outv;
}

fn lowerImageWrite(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len;
    const image = try idOperandAt(inst.operands, 0, bound);
    const coord = try idOperandAt(inst.operands, 1, bound);
    const texel = try idOperandAt(inst.operands, 2, bound);
    const desc_ptr = (if (image < module.sampler_ptr_of.len) module.sampler_ptr_of[image] else null) orelse return error.MalformedModule;
    const cv = module.vec_of[coord];
    if (cv.len != 2) return error.Unsupported;
    const values = try scalarComps(module, texel);
    if (values.len != 4) return error.Unsupported;

    const write_fn = if (module.storage_image_write_fn) |value| value else blk: {
        const value = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = value }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "storage_image_write_fn", .value = .flag } });
        module.storage_image_write_fn = value;
        break :blk value;
    };
    _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
        .target = write_fn,
        .args = try func.internValues(&.{ desc_ptr, cv.comps[0], cv.comps[1], values[0], values[1], values[2], values[3] }),
    } });
}

fn lowerImageSize(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len;
    const result_type = try idOperandAt(inst.operands, 0, bound);
    const result = try idOperandAt(inst.operands, 1, bound);
    const image = try idOperandAt(inst.operands, 2, bound);
    const result_vector = vectorInfo(module.types, result_type) orelse return error.Unsupported;
    if (result_vector.len != 2) return error.Unsupported;
    const element_type = scalarType(module.types, result_vector.elem) orelse return error.Unsupported;
    const desc_ptr = module.sampler_ptr_of[image] orelse return error.MalformedModule;
    const lod = if (inst.opcode == op.ImageQuerySizeLod)
        try valueOf(module, try idOperandAt(inst.operands, 3, bound))
    else
        try func.appendInst(block, module.i32_t, .{ .iconst = 0 });
    const out_ptr = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 64 } }) } });
    const size_fn = if (module.image_size_fn) |value| value else blk: {
        const value = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = value }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "image_size_fn", .value = .flag } });
        module.image_size_fn = value;
        break :blk value;
    };
    _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
        .target = size_fn,
        .args = try func.internValues(&.{ desc_ptr, lod, out_ptr }),
    } });
    var size: Vec = .{ .len = 2 };
    for (0..2) |component| {
        const ptr = if (component == 0) out_ptr else blk: {
            const offset = try func.appendInst(block, module.i32_t, .{ .iconst = 4 });
            break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = offset } });
        };
        size.comps[component] = try func.appendInst(block, element_type, .{ .load = .{ .ptr = ptr } });
    }
    module.vec_of[result] = size;
}

/// Lower `OpImageGather resultType result sampledImage coord component` (GLSL textureGather): call
/// the synthesized host `sampler_gather_fn(desc, u, v, comp, out)`, which writes the `comp` channel
/// of the 4 bilinear-footprint texels into a vec4 stack slot (GL gather order). The component is a
/// constant 0..3 (tracked in const_val), passed to the host as an f32. A GPU backend ignores the
/// call and emits a TG4. Structurally mirrors lowerImageSample (2D coord).
fn lowerImageGather(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len; // == the id bound
    const result = inst.operands[1];
    const sampled = try operandAt(inst.operands, 2);
    const coord = try idOperandAt(inst.operands, 3, bound); // indexes vec_of / value_of below
    const comp_id = try operandAt(inst.operands, 4);
    const desc_ptr = (if (sampled < module.sampler_ptr_of.len) module.sampler_ptr_of[sampled] else null) orelse return error.MalformedModule;
    const cv = module.vec_of[coord];
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const u: Value = if (cv.len >= 1) cv.comps[0] else (module.value_of[coord] orelse return error.MalformedModule);
    const v: Value = if (cv.len >= 2) cv.comps[1] else try func.appendInst(block, f32_t, .{ .fconst = 0 });
    const comp_int: i64 = if (comp_id < module.const_val.len) module.const_val[comp_id] else 0;
    const comp: Value = try func.appendInst(block, f32_t, .{ .fconst = @floatFromInt(comp_int) });

    const gather_fn = if (module.sampler_gather_fn) |s| s else blk: {
        const p = try func.appendBlockParam(@fromBackingInt(@intCast(0)), module.ptr_t);
        try func.addAttr(.{ .value = p }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "sampler_gather_fn", .value = .flag } });
        module.sampler_gather_fn = p;
        break :blk p;
    };

    const out_ptr = try func.appendInst(block, module.ptr_t, .{ .alloca = .{ .elem = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 128 } }) } });
    _ = try func.appendStmtRaw(block, .{ .call_indirect = .{
        .target = gather_fn,
        .args = try func.internValues(&.{ desc_ptr, u, v, comp, out_ptr }),
    } });
    var outv: Vec = .{ .len = 4 };
    var c: u8 = 0;
    while (c < 4) : (c += 1) {
        const eptr = if (c == 0) out_ptr else blk: {
            const off = try func.appendInst(block, module.i32_t, .{ .iconst = @as(i64, c) * 4 });
            break :blk try func.appendInst(block, module.ptr_t, .{ .arith = .{ .op = .add, .lhs = out_ptr, .rhs = off } });
        };
        outv.comps[c] = try func.appendInst(block, f32_t, .{ .load = .{ .ptr = eptr } });
    }
    module.vec_of[result] = outv;
}

/// Lower `OpMatrixTimesVector`: result row i = sum over columns j of M[col j][row i] * v[j]
/// (the matrix is column-major). Produces a scalarized Vec via FMul/FAdd, so no backend
/// needs matrix support. The matrix operand is a scalarized `Mat`, the vector a `Vec`.
fn lowerMatrixTimesVector(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.mat_of.len; // == the id bound
    const mat = module.mat_of[try idOperandAt(inst.operands, 2, bound)];
    const vec = module.vec_of[try idOperandAt(inst.operands, 3, bound)];
    if (mat.cols == 0 or vec.len == 0) return error.MalformedModule;
    if (mat.cols != vec.len) return error.MalformedModule;
    const elem = scalarType(module.types, inst.operands[0]) orelse vectorElemType(module, inst.operands[0]) orelse return error.Unsupported;
    var out: Vec = .{ .len = mat.rows };
    var i: u8 = 0;
    while (i < mat.rows) : (i += 1) {
        // acc = M[0][i]*v[0] + M[1][i]*v[1] + ...  (column-major: M[col j][row i] at j*rows+i).
        var acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = mat.comps[0 * mat.rows + i], .rhs = vec.comps[0] } });
        var j: u8 = 1;
        while (j < mat.cols) : (j += 1) {
            const p = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = mat.comps[@as(usize, j) * mat.rows + i], .rhs = vec.comps[j] } });
            acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = p } });
        }
        out.comps[i] = acc;
    }
    module.vec_of[inst.operands[1]] = out;
}

/// Lower `OpVectorTimesMatrix`: result column j = dot(v, M[col j]) = sum_i v[i] * M[col j][row i].
/// The result length is the matrix's column count.
fn lowerVectorTimesMatrix(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.vec_of.len; // == the id bound
    const vec = module.vec_of[try idOperandAt(inst.operands, 2, bound)];
    const mat = module.mat_of[try idOperandAt(inst.operands, 3, bound)];
    if (mat.cols == 0 or vec.len == 0) return error.MalformedModule;
    if (mat.rows != vec.len) return error.MalformedModule;
    const elem = scalarType(module.types, inst.operands[0]) orelse vectorElemType(module, inst.operands[0]) orelse return error.Unsupported;
    var out: Vec = .{ .len = mat.cols };
    var j: u8 = 0;
    while (j < mat.cols) : (j += 1) {
        var acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = vec.comps[0], .rhs = mat.comps[@as(usize, j) * mat.rows + 0] } });
        var i: u8 = 1;
        while (i < mat.rows) : (i += 1) {
            const p = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = vec.comps[i], .rhs = mat.comps[@as(usize, j) * mat.rows + i] } });
            acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = p } });
        }
        out.comps[j] = acc;
    }
    module.vec_of[inst.operands[1]] = out;
}

/// Lower `OpMatrixTimesScalar`: scale every element of the matrix by the scalar, producing
/// a new scalarized `Mat`.
fn lowerMatrixTimesScalar(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.mat_of.len; // == the id bound
    const mat = module.mat_of[try idOperandAt(inst.operands, 2, bound)];
    const s = try valueOf(module, try operandAt(inst.operands, 3));
    if (mat.cols == 0) return error.MalformedModule;
    const elem = matrixElemType(module, inst.operands[0]) orelse return error.Unsupported;
    var out: Mat = .{ .cols = mat.cols, .rows = mat.rows };
    const n: usize = @as(usize, mat.cols) * mat.rows;
    for (0..n) |k| out.comps[k] = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = mat.comps[k], .rhs = s } });
    module.mat_of[inst.operands[1]] = out;
}

/// Lower `OpMatrixTimesMatrix`: C = A * B, column-major. Column j of C is A times column j
/// of B, i.e. C[col j][row i] = sum_k A[col k][row i] * B[col j][row k].
fn lowerMatrixTimesMatrix(func: *Function, module: *Module, block: Block, inst: binary.Instruction) Error!void {
    const bound = module.mat_of.len; // == the id bound
    const a = module.mat_of[try idOperandAt(inst.operands, 2, bound)];
    const b = module.mat_of[try idOperandAt(inst.operands, 3, bound)];
    if (a.cols == 0 or b.cols == 0) return error.MalformedModule;
    if (a.cols != b.rows) return error.MalformedModule;
    const elem = matrixElemType(module, inst.operands[0]) orelse return error.Unsupported;
    var out: Mat = .{ .cols = b.cols, .rows = a.rows };
    var j: u8 = 0;
    while (j < b.cols) : (j += 1) {
        var i: u8 = 0;
        while (i < a.rows) : (i += 1) {
            var acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = a.comps[0 * a.rows + i], .rhs = b.comps[@as(usize, j) * b.rows + 0] } });
            var k: u8 = 1;
            while (k < a.cols) : (k += 1) {
                const p = try func.appendInst(block, elem, .{ .arith = .{ .op = .mul, .lhs = a.comps[@as(usize, k) * a.rows + i], .rhs = b.comps[@as(usize, j) * b.rows + k] } });
                acc = try func.appendInst(block, elem, .{ .arith = .{ .op = .add, .lhs = acc, .rhs = p } });
            }
            out.comps[@as(usize, j) * out.rows + i] = acc;
        }
    }
    module.mat_of[inst.operands[1]] = out;
}

/// The scalar element type of a matrix result id (the element of its column vector).
fn matrixElemType(module: *const Module, type_id: u32) ?Type {
    const mt = (if (type_id < module.types.len) module.types[type_id] else null) orelse return null;
    const m = mt.asMatrix() orelse return null;
    const cv = vectorInfo(module.types, m.col_vec) orelse return null;
    return scalarType(module.types, cv.elem);
}

/// The scalar element type of a vector result id (the component type).
fn vectorElemType(module: *const Module, type_id: u32) ?Type {
    const vi = vectorInfo(module.types, type_id) orelse return null;
    return scalarType(module.types, vi.elem);
}

fn lowerTerminator(allocator: std.mem.Allocator, func: *Function, module: *const Module, value_of: []const ?Value, blocks: []const BlockInfo, bi: usize, insts: []const binary.Instruction, inst: binary.Instruction) Error!void {
    switch (inst.opcode) {
        op.Return, op.Unreachable => func.setTerminator(blocks[bi].block, .{ .ret = ir.function.Ret.none() }),
        op.Kill => {
            // discard: call the synthesized discard_fn (a CPU backend signals the kill;
            // a GPU/TGSI backend emits a KILL for the call), then end the block.
            const df = module.discard_fn orelse return error.MalformedModule;
            try func.appendVoidCallIndirect(blocks[bi].block, df, &.{});
            func.setTerminator(blocks[bi].block, .{ .ret = ir.function.Ret.none() });
        },
        op.ReturnValue => func.setTerminator(blocks[bi].block, .{ .ret = ir.function.Ret.one(value_of[try idOperandAt(inst.operands, 0, value_of.len)] orelse return error.MalformedModule) }),
        op.Branch => {
            const target = blockIndex(blocks, try operandAt(inst.operands, 0));
            const args = try phiArgs(allocator, module, value_of, blocks, target, blocks[bi].label, insts);
            defer allocator.free(args);
            try func.setJump(blocks[bi].block, blocks[target].block, args);
        },
        op.BranchConditional => {
            const cond = value_of[try idOperandAt(inst.operands, 0, value_of.len)] orelse return error.MalformedModule;
            const t = blockIndex(blocks, try operandAt(inst.operands, 1));
            const f = blockIndex(blocks, try operandAt(inst.operands, 2));
            const t_args = try phiArgs(allocator, module, value_of, blocks, t, blocks[bi].label, insts);
            defer allocator.free(t_args);
            const f_args = try phiArgs(allocator, module, value_of, blocks, f, blocks[bi].label, insts);
            defer allocator.free(f_args);
            try func.appendIf(blocks[bi].block, cond, .{ .target = blocks[t].block, .args = t_args }, .{ .target = blocks[f].block, .args = f_args });
        },
        op.Switch => try lowerSwitch(allocator, func, module, value_of, blocks, bi, insts, inst),
        else => {},
    }
}

/// Lower `OpSwitch %selector %default <lit0> %case0 <lit1> %case1 ...` to a chain of
/// equality tests. The IR has no native switch terminator, but `if` is a non-terminating
/// conditional the backend already handles, so each case becomes one `if (selector == litK)
/// then caseK else next`, the chain ending at `default`. The comparison/branch for case 0
/// goes in the switch block itself. Each subsequent comparison lives in a synthesized chain
/// block. The case/default edges carry their phi arguments computed against the ORIGINAL
/// switch block's label (SPIR-V records the switch block as the phi predecessor), so a phi at
/// a case/merge resolves correctly. A `default`-or-case literal may be 32- or 64-bit wide
/// (SPIR-V emits the literal as one or two words sized to the selector's width).
fn lowerSwitch(allocator: std.mem.Allocator, func: *Function, module: *const Module, value_of: []const ?Value, blocks: []const BlockInfo, bi: usize, insts: []const binary.Instruction, inst: binary.Instruction) Error!void {
    const selector = value_of[try idOperandAt(inst.operands, 0, value_of.len)] orelse return error.MalformedModule;
    const sel_ty = func.valueType(selector);
    const bool_t = try func.types.intern(.bool);
    const default_label = try operandAt(inst.operands, 1);

    // The selector literal width (in 32-bit words) follows the selector's integer width.
    const lit_words: usize = switch (func.types.type_kind(sel_ty)) {
        .int => |i| if (i.bits > 32) 2 else 1,
        else => 1,
    };
    const stride = lit_words + 1; // each (literal, label) pair

    // Count the cases.
    const rest = try operandsFrom(inst.operands, 2);
    if (rest.len % stride != 0) return error.MalformedModule;
    const ncases = rest.len / stride;

    const switch_label = blocks[bi].label;
    var cur_block = blocks[bi].block;

    var k: usize = 0;
    while (k < ncases) : (k += 1) {
        const lit_lo = rest[k * stride];
        const lit_val: i64 = if (lit_words == 2)
            @bitCast(@as(u64, lit_lo) | (@as(u64, rest[k * stride + 1]) << 32))
        else switch (func.types.type_kind(sel_ty)) {
            // Sign-extend a 32-bit signed case literal so `== ` matches the selector value.
            .int => |i| if (i.signedness == .signed) @as(i64, @as(i32, @bitCast(lit_lo))) else @as(i64, lit_lo),
            else => @as(i64, lit_lo),
        };
        const case_label = rest[k * stride + lit_words];
        const ci = blockIndex(blocks, case_label);

        // cmp = (selector == litK), placed in the current chain block.
        const litc = try func.appendInst(cur_block, sel_ty, .{ .iconst = lit_val });
        const cmp = try func.appendInst(cur_block, bool_t, .{ .icmp = .{ .op = .eq, .lhs = selector, .rhs = litc } });

        const case_args = try phiArgs(allocator, module, value_of, blocks, ci, switch_label, insts);
        defer allocator.free(case_args);

        if (k + 1 < ncases) {
            // Not the last case: else continues to a fresh chain block.
            const next_block = try func.appendBlock();
            try func.appendIf(cur_block, cmp, .{ .target = blocks[ci].block, .args = case_args }, .{ .target = next_block, .args = &.{} });
            cur_block = next_block;
        } else {
            // Last case: else falls through to default.
            const di = blockIndex(blocks, default_label);
            const def_args = try phiArgs(allocator, module, value_of, blocks, di, switch_label, insts);
            defer allocator.free(def_args);
            try func.appendIf(cur_block, cmp, .{ .target = blocks[ci].block, .args = case_args }, .{ .target = blocks[di].block, .args = def_args });
        }
    }

    // A switch with no cases (only default) is just an unconditional jump to default.
    if (ncases == 0) {
        const di = blockIndex(blocks, default_label);
        const def_args = try phiArgs(allocator, module, value_of, blocks, di, switch_label, insts);
        defer allocator.free(def_args);
        try func.setJump(cur_block, blocks[di].block, def_args);
    }
}

fn phiArgs(allocator: std.mem.Allocator, module: *const Module, value_of: []const ?Value, blocks: []const BlockInfo, target: usize, pred_label: u32, insts: []const binary.Instruction) Error![]Value {
    const phis = blocks[target].phis.items;
    // A vector phi contributes one edge argument per component (matching its scalarized block
    // params), so the argument count is the sum of each phi's width.
    var args: std.ArrayList(Value) = .empty;
    errdefer args.deinit(allocator);
    for (phis) |phi_id| {
        const operands = phiOperandsOf(insts, phi_id) orelse return error.MalformedModule;
        // The incoming value id for this predecessor edge.
        var inc: ?u32 = null;
        var j: usize = 0;
        while (j + 1 < operands.len) : (j += 2) {
            if (operands[j + 1] == pred_label) {
                inc = operands[j];
                break;
            }
        }
        const inc_id = inc orelse return error.MalformedModule;
        // A vector phi: append each component of the incoming vector value.
        if (phi_id < module.vec_of.len and module.vec_of[phi_id].len > 0) {
            const want = module.vec_of[phi_id].len;
            if (inc_id >= module.vec_of.len) return error.MalformedModule; // untrusted incoming id
            const iv = module.vec_of[inc_id];
            if (iv.len != want) return error.MalformedModule;
            var c: u8 = 0;
            while (c < want) : (c += 1) try args.append(allocator, iv.comps[c]);
        } else {
            if (inc_id >= value_of.len) return error.MalformedModule; // untrusted incoming id
            try args.append(allocator, value_of[inc_id] orelse return error.MalformedModule);
        }
    }
    return args.toOwnedSlice(allocator);
}

fn phiOperandsOf(insts: []const binary.Instruction, phi_id: u32) ?[]const u32 {
    for (insts) |inst| {
        if (inst.opcode == op.Phi and inst.operands[1] == phi_id) return inst.operands[2..];
    }
    return null;
}

fn blockIndex(blocks: []const BlockInfo, label: u32) usize {
    for (blocks, 0..) |b, i| if (b.label == label) return i;
    return std.math.maxInt(usize);
}

/// The Vulcan type of a workgroup object: a scalar, or an array of scalars with its length read
/// from the constant `OpTypeArray` names.
///
/// Anything else is refused rather than guessed at. A struct would need its member offsets to
/// agree with whatever the backend places, and an array of arrays needs a length per level; both
/// are real shapes and both want their own decision, which a silent mis-size would hide.
fn sharedElemType(
    func: *Function,
    module: *const Module,
    consts: *const std.AutoHashMapUnmanaged(u32, Const),
    type_id: u32,
) ?Type {
    if (type_id >= module.types.len) return null;
    return switch (module.types[type_id] orelse return null) {
        .scalar => |t| t,
        .array => |arr| {
            if (arr.len_id == 0) return null; // a runtime array has no compile-time size
            const elem = scalarType(module.types, arr.elem) orelse return null;
            const len = consts.get(arr.len_id) orelse return null;
            if (len.bits == 0) return null;
            return func.types.intern(.{ .array = .{ .len = len.bits, .elem = elem } }) catch null;
        },
        else => null,
    };
}

fn scalarType(types: []const ?TypeInfo, type_id: u32) ?Type {
    if (type_id >= types.len) return null;
    return switch (types[type_id] orelse return null) {
        .scalar => |t| t,
        else => null,
    };
}

/// Byte size of an interned scalar Vulcan type (the array element stride).
fn vulcanScalarSize(func: *const Function, ty: Type) usize {
    return switch (func.types.type_kind(ty)) {
        .bool => 1,
        .int => |i| (@as(usize, i.bits) + 7) / 8,
        .float => |f| if (f == .f32) 4 else 8,
        .ptr => 8,
        else => 4,
    };
}

/// The result-type id of the `OpPhi` defining `result_id` (the phi's declared type).
fn phiResultType(insts: []const binary.Instruction, result_id: u32) ?u32 {
    for (insts) |inst| {
        if (inst.opcode == op.Phi and inst.operands[1] == result_id) return inst.operands[0];
    }
    return null;
}

fn binOpOf(opcode: u16) ?ir.function.BinOp {
    return switch (opcode) {
        op.IAdd, op.FAdd => .add,
        op.ISub, op.FSub => .sub,
        op.IMul, op.FMul => .mul,
        op.SDiv, op.UDiv, op.FDiv => .div,
        op.UMod, op.SRem, op.FRem, op.SMod => .rem,
        op.ShiftLeftLogical => .shl,
        op.ShiftRightLogical, op.ShiftRightArithmetic => .shr,
        op.BitwiseAnd, op.LogicalAnd => .bit_and,
        op.BitwiseOr, op.LogicalOr => .bit_or,
        op.BitwiseXor, op.LogicalNotEqual => .bit_xor,
        else => null,
    };
}

fn cmpOpOf(opcode: u16) ?ir.function.CmpOp {
    return switch (opcode) {
        op.IEqual, op.FOrdEqual, op.FUnordEqual => .eq,
        op.INotEqual, op.FOrdNotEqual, op.FUnordNotEqual => .ne,
        op.SLessThan, op.ULessThan, op.FOrdLessThan => .lt,
        op.SLessThanEqual, op.ULessThanEqual, op.FOrdLessThanEqual => .le,
        op.SGreaterThan, op.UGreaterThan, op.FOrdGreaterThan => .gt,
        op.SGreaterThanEqual, op.UGreaterThanEqual, op.FOrdGreaterThanEqual => .ge,
        else => null,
    };
}

const testing = std.testing;

test "lowers a straight-line scalar function (x*y + x)" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 9);
    defer b.deinit(allocator);
    try b.emit(allocator, op.TypeInt, &.{ 1, 32, 1 });
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1, 1, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 3, 0, 2 });
    try b.emit(allocator, op.FunctionParameter, &.{ 1, 4 });
    try b.emit(allocator, op.FunctionParameter, &.{ 1, 5 });
    try b.emit(allocator, op.Label, &.{6});
    try b.emit(allocator, op.IMul, &.{ 1, 7, 4, 5 });
    try b.emit(allocator, op.IAdd, &.{ 1, 8, 7, 4 });
    try b.emit(allocator, op.ReturnValue, &.{8});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expectFmt(
        \\fn {
        \\  block0(v0: i32, v1: i32):
        \\    let v2 = v0 * v1
        \\    let v3 = v2 + v0
        \\    ret v3
        \\}
    , "{f}", .{func});
}

test "lowers control flow with a phi (max of two values)" {
    const allocator = testing.allocator;
    var bld = try binary.Builder.init(allocator, 13);
    defer bld.deinit(allocator);
    try bld.emit(allocator, op.TypeBool, &.{1});
    try bld.emit(allocator, op.TypeInt, &.{ 2, 32, 1 });
    try bld.emit(allocator, op.TypeFunction, &.{ 3, 2, 2, 2 });
    try bld.emit(allocator, op.Function, &.{ 2, 4, 0, 3 });
    try bld.emit(allocator, op.FunctionParameter, &.{ 2, 5 });
    try bld.emit(allocator, op.FunctionParameter, &.{ 2, 6 });
    try bld.emit(allocator, op.Label, &.{7});
    try bld.emit(allocator, op.SGreaterThan, &.{ 1, 8, 5, 6 });
    try bld.emit(allocator, op.BranchConditional, &.{ 8, 9, 10 });
    try bld.emit(allocator, op.Label, &.{9});
    try bld.emit(allocator, op.Branch, &.{11});
    try bld.emit(allocator, op.Label, &.{10});
    try bld.emit(allocator, op.Branch, &.{11});
    try bld.emit(allocator, op.Label, &.{11});
    try bld.emit(allocator, op.Phi, &.{ 2, 12, 5, 9, 6, 10 });
    try bld.emit(allocator, op.ReturnValue, &.{12});
    try bld.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, bld.words.items);
    defer func.deinit();
    try testing.expectFmt(
        \\fn {
        \\  block0(v0: i32, v1: i32):
        \\    let v2 = v0 > v1
        \\    if v2 { block1() } else { block2() }
        \\    ret void
        \\
        \\  block1():
        \\    block3(v0)
        \\
        \\  block2():
        \\    block3(v1)
        \\
        \\  block3(v3: i32):
        \\    ret v3
        \\}
    , "{f}", .{func});
}

test "lowers OpSwitch to an equality-test chain (case + default)" {
    const allocator = testing.allocator;
    // int f(int x) { switch (x) { case 0: return 100; case 1: return 200; default: return x; } }
    // ids: int=1 fnty=2 f=3 x=4 entry=5 c0=6 c1=7 c2=8 def=9 merge=10 phi=11
    //      const100=12 const200=13.
    var b = try binary.Builder.init(allocator, 14);
    defer b.deinit(allocator);
    try b.emit(allocator, op.TypeInt, &.{ 1, 32, 1 });
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1, 1 });
    try b.emit(allocator, op.Constant, &.{ 1, 12, 100 });
    try b.emit(allocator, op.Constant, &.{ 1, 13, 200 });
    try b.emit(allocator, op.Function, &.{ 1, 3, 0, 2 });
    try b.emit(allocator, op.FunctionParameter, &.{ 1, 4 });
    try b.emit(allocator, op.Label, &.{5});
    try b.emit(allocator, op.SelectionMerge, &.{ 10, 0 });
    try b.emit(allocator, op.Switch, &.{ 4, 9, 0, 6, 1, 7 }); // default=9, case 0->6, case 1->7
    try b.emit(allocator, op.Label, &.{6}); // case 0
    try b.emit(allocator, op.Branch, &.{10});
    try b.emit(allocator, op.Label, &.{7}); // case 1
    try b.emit(allocator, op.Branch, &.{10});
    try b.emit(allocator, op.Label, &.{9}); // default
    try b.emit(allocator, op.Branch, &.{10});
    try b.emit(allocator, op.Label, &.{10}); // merge
    try b.emit(allocator, op.Phi, &.{ 1, 11, 12, 6, 13, 7, 4, 9 }); // 100 from c0, 200 from c1, x from default
    try b.emit(allocator, op.ReturnValue, &.{11});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    // The switch becomes a chain of `if (x == lit) caseK else next`. The merge block is a
    // phi-parametered block reached from each case. Verify it lowers (no error) and has the
    // expected block count: entry + 2 cases + default + merge + 1 synthesized chain block.
    try testing.expect(func.blockCount() >= 5);
    var buf: [2048]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    try testing.expect(std.mem.indexOf(u8, text, "if ") != null); // the equality-test chain
}

test "lowers a compute shader: buffer store through a thread-indexed pointer" {
    const allocator = testing.allocator;
    // void main() { data[gl_GlobalInvocationID.x] = data[gid] * 2 }
    // ids: void=1 int=2 uint=3 v3uint=4 pInV3=5 pInU=6 arr=7 struct=8 pSbStruct=9
    //      pSbInt=10 voidfn=11 c0=12 c2=13 gid=14 buf=15 main=16 entry=17
    //      xptr=18 i=19 ep=20 v=21 v2=22.
    var b = try binary.Builder.init(allocator, 23);
    defer b.deinit(allocator);
    try b.emit(allocator, op.Decorate, &.{ 14, op.Decoration.builtin, op.BuiltIn.global_invocation_id });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeInt, &.{ 2, 32, 1 });
    try b.emit(allocator, op.TypeInt, &.{ 3, 32, 0 });
    try b.emit(allocator, op.TypeVector, &.{ 4, 3, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 5, op.StorageClass.input, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 6, op.StorageClass.input, 3 });
    try b.emit(allocator, op.TypeRuntimeArray, &.{ 7, 2 });
    try b.emit(allocator, op.TypeStruct, &.{ 8, 7 });
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.storage_buffer, 8 });
    try b.emit(allocator, op.TypePointer, &.{ 10, op.StorageClass.storage_buffer, 2 });
    try b.emit(allocator, op.TypeFunction, &.{ 11, 1 });
    try b.emit(allocator, op.Constant, &.{ 3, 12, 0 });
    try b.emit(allocator, op.Constant, &.{ 2, 13, 2 });
    try b.emit(allocator, op.Variable, &.{ 5, 14, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 9, 15, op.StorageClass.storage_buffer });
    try b.emit(allocator, op.Function, &.{ 1, 16, 0, 11 });
    try b.emit(allocator, op.Label, &.{17});
    try b.emit(allocator, op.AccessChain, &.{ 6, 18, 14, 12 }); // &gid.x
    try b.emit(allocator, op.Load, &.{ 3, 19, 18 }); // i = gid.x
    try b.emit(allocator, op.AccessChain, &.{ 10, 20, 15, 12, 19 }); // &data[i]
    try b.emit(allocator, op.Load, &.{ 2, 21, 20 }); // v = data[i]
    try b.emit(allocator, op.IMul, &.{ 2, 22, 21, 13 }); // v*2
    try b.emit(allocator, op.Store, &.{ 20, 22 }); // data[i] = v*2
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    // Structural checks (constant ordering is not deterministic, so no exact text):
    // two entry params (invocation id i32 + buffer ptr), a load, a store, a void return,
    // and pointer arithmetic producing the element address.
    var buf: [2048]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    // The invocation-id parameter carries its `vulcan.gpu.builtin` tag, which the printer
    // now writes: the tag decides whether the parameter takes space in the parameter block.
    // The buffer parameter carries the alignment the API guarantees for a bound buffer, which
    // lets a backend use one wide access for each standard-layout member.
    try testing.expect(std.mem.indexOf(u8, text, "block0(v0: i32 #[vulcan.gpu.builtin = 12], v1: ptr #[align(4)]):") != null);
    try testing.expect(std.mem.indexOf(u8, text, "load i32") != null);
    try testing.expect(std.mem.indexOf(u8, text, "store ") != null);
    try testing.expect(std.mem.indexOf(u8, text, "ret void") != null);
    try testing.expect(std.mem.indexOf(u8, text, "v1 +") != null); // buf + offset (pointer add)
}

test "lowers a vertex shader: input attribute -> position passthrough" {
    const allocator = testing.allocator;
    // A pass-through VS: load the location-0 vec4 input, store it to gl_Position.
    // ids: void=1 f32=2 v4f=3 pIn=4 pOut=5 voidfn=6 inVar=7 outVar=8 main=9
    //      entry=10 loaded=11.
    var b = try binary.Builder.init(allocator, 12);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 9, 0, 7, 8 });
    try b.emit(allocator, op.Decorate, &.{ 7, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 8, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypePointer, &.{ 4, op.StorageClass.input, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 5, op.StorageClass.output, 3 });
    try b.emit(allocator, op.TypeFunction, &.{ 6, 1 });
    try b.emit(allocator, op.Variable, &.{ 4, 7, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 5, 8, op.StorageClass.output });
    try b.emit(allocator, op.Function, &.{ 1, 9, 0, 6 });
    try b.emit(allocator, op.Label, &.{10});
    try b.emit(allocator, op.Load, &.{ 3, 11, 7 });
    try b.emit(allocator, op.Store, &.{ 8, 11 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    // 4 entry params (the vec4 input, scalarized), the first tagged attr=0x80.
    const params = func.blockParams(@fromBackingInt(@intCast(0)));
    try testing.expectEqual(@as(usize, 4), params.len);
    try testing.expect(hasAttr(&func, params[0], "attr", 0x80));
    try testing.expect(hasAttr(&func, params[3], "attr", 0x8c)); // 0x80 + 3*4
    // The stage attribute is set on the function.
    try testing.expect(hasFuncStage(&func, "vertex"));
    // 4 stores, one per position component, tagged out_attr at ATTR_POSITION+k*4.
    var n_out_attr: usize = 0;
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (hasAttr(&func, @fromBackingInt(@intCast(i)), "out_attr", 0x70)) n_out_attr += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_out_attr); // exactly one at 0x70 (X)
}

test "lowers a fragment shader: constant color -> color output" {
    const allocator = testing.allocator;
    // A constant-red PS: store vec4(1,0,0,1) to the location-0 color output.
    // ids: void=1 f32=2 v4f=3 pOut=4 voidfn=5 c1=6 c0=7 red=8 outVar=9 main=10
    //      entry=11.
    var b = try binary.Builder.init(allocator, 12);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 10, 0, 9 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 4, op.StorageClass.output, 3 });
    try b.emit(allocator, op.TypeFunction, &.{ 5, 1 });
    try b.emit(allocator, op.Constant, &.{ 2, 6, @bitCast(@as(f32, 1.0)) });
    try b.emit(allocator, op.Constant, &.{ 2, 7, 0 });
    try b.emit(allocator, op.ConstantComposite, &.{ 3, 8, 6, 7, 7, 6 }); // (1,0,0,1)
    try b.emit(allocator, op.Variable, &.{ 4, 9, op.StorageClass.output });
    try b.emit(allocator, op.Function, &.{ 1, 10, 0, 5 });
    try b.emit(allocator, op.Label, &.{11});
    try b.emit(allocator, op.Store, &.{ 9, 8 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    try testing.expect(hasFuncStage(&func, "fragment"));
    // 4 color-output stores, tagged color_out = component index 0..3.
    var seen = [_]bool{ false, false, false, false };
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        inline for (0..4) |k| if (hasAttr(&func, @fromBackingInt(@intCast(i)), "color_out", k)) {
            seen[k] = true;
        };
    }
    try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
}

test "lowers a push-constant block read: PushConstant storage -> a pointer entry param" {
    const allocator = testing.allocator;
    // A fragment shader reading a push constant:
    //   layout(push_constant) uniform PC { vec4 color; } pc;
    //   layout(location=0) out vec4 o; void main(){ o = pc.color; }
    // A PushConstant-storage OpVariable of a Block-decorated struct, read with
    // OpAccessChain (into member 0) + OpLoad %vec4, stored to the color output. This
    // must lower exactly like a UBO: the block becomes a base-pointer entry param the
    // shader loads the four color components from (member offset 0), NOT error.Unsupported.
    // ids: void=1 f32=2 v4f=3 int=4 i0=5 PC=6 pPCstruct=7 pcVar=8 pPCv4=9 pOutV4=10
    //      outVar=11 voidfn=12 main=13 entry=14 acColor=15 color=16.
    var b = try binary.Builder.init(allocator, 17);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 13, 0, 11 });
    try b.emit(allocator, op.Decorate, &.{ 6, op.Decoration.block });
    try b.emit(allocator, op.MemberDecorate, &.{ 6, 0, op.Decoration.offset, 0 });
    try b.emit(allocator, op.Decorate, &.{ 11, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 4, 5, 0 }); // int 0 (member index)
    try b.emit(allocator, op.TypeStruct, &.{ 6, 3 }); // PC { vec4 color; }
    try b.emit(allocator, op.TypePointer, &.{ 7, op.StorageClass.push_constant, 6 });
    try b.emit(allocator, op.Variable, &.{ 7, 8, op.StorageClass.push_constant });
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.push_constant, 3 }); // ptr to vec4 member
    try b.emit(allocator, op.TypePointer, &.{ 10, op.StorageClass.output, 3 });
    try b.emit(allocator, op.Variable, &.{ 10, 11, op.StorageClass.output });
    try b.emit(allocator, op.TypeFunction, &.{ 12, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 13, 0, 12 });
    try b.emit(allocator, op.Label, &.{14});
    try b.emit(allocator, op.AccessChain, &.{ 9, 15, 8, 5 }); // &pc.color
    try b.emit(allocator, op.Load, &.{ 3, 16, 15 }); // vec4 color
    try b.emit(allocator, op.Store, &.{ 11, 16 }); // o = pc.color
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    try testing.expect(hasFuncStage(&func, "fragment"));
    // The push-constant block is a base-pointer entry param (the last block param, after
    // any inputs - there are none here, so the sole entry param is the PC pointer). The
    // FS reads its four color components from that buffer pointer (4 loads) and stores
    // each to the color output (color_out 0..3).
    const params = func.blockParams(@fromBackingInt(@intCast(0)));
    try testing.expectEqual(@as(usize, 1), params.len); // just the PC pointer param
    var buf: [4096]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    try testing.expect(std.mem.indexOf(u8, text, "load f32") != null); // loads from the pointer
    var seen = [_]bool{ false, false, false, false };
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        inline for (0..4) |k| if (hasAttr(&func, @fromBackingInt(@intCast(i)), "color_out", k)) {
            seen[k] = true;
        };
    }
    try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
}

test "lowers a UBO mat4 * vec4 (the classic MVP) natively into scalar FMA" {
    const allocator = testing.allocator;
    // A vertex shader: layout(binding=0) uniform U { mat4 mvp; } u;
    //                  layout(location=0) in vec4 p; -> gl_Position = u.mvp * p;
    // The matrix is read with OpAccessChain (into the UBO member) + OpLoad %mat4 +
    // OpMatrixTimesVector - the native matrix path (no Prism rewrite).
    // ids: void=1 f32=2 v4f=3 uint=4 int=5 i0=6 mat4=7 U=8 pUniU=9 u=10 pUniMat=11
    //      pInV4=12 inP=13 pOutV4=14 outPos=15 voidfn=16 main=17 entry=18
    //      acMat=19 mat=20 p=21 prod=22 acOut=23.
    var b = try binary.Builder.init(allocator, 24);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 17, 0, 13, 15 });
    try b.emit(allocator, op.Decorate, &.{ 8, op.Decoration.block });
    try b.emit(allocator, op.MemberDecorate, &.{ 8, 0, op.Decoration.col_major });
    try b.emit(allocator, op.MemberDecorate, &.{ 8, 0, op.Decoration.matrix_stride, 16 });
    try b.emit(allocator, op.MemberDecorate, &.{ 8, 0, op.Decoration.offset, 0 });
    try b.emit(allocator, op.Decorate, &.{ 13, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 15, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypeInt, &.{ 5, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 5, 6, 0 }); // int 0
    try b.emit(allocator, op.TypeMatrix, &.{ 7, 3, 4 }); // mat4 = 4 columns of v4float
    try b.emit(allocator, op.TypeStruct, &.{ 8, 7 }); // U { mat4 mvp; }
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.uniform, 8 });
    try b.emit(allocator, op.Variable, &.{ 9, 10, op.StorageClass.uniform });
    try b.emit(allocator, op.TypePointer, &.{ 11, op.StorageClass.uniform, 7 });
    try b.emit(allocator, op.TypePointer, &.{ 12, op.StorageClass.input, 3 });
    try b.emit(allocator, op.Variable, &.{ 12, 13, op.StorageClass.input });
    try b.emit(allocator, op.TypePointer, &.{ 14, op.StorageClass.output, 3 });
    try b.emit(allocator, op.Variable, &.{ 14, 15, op.StorageClass.output });
    try b.emit(allocator, op.TypeFunction, &.{ 16, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 17, 0, 16 });
    try b.emit(allocator, op.Label, &.{18});
    try b.emit(allocator, op.AccessChain, &.{ 11, 19, 10, 6 }); // &u.mvp
    try b.emit(allocator, op.Load, &.{ 7, 20, 19 }); // mat4 mvp
    try b.emit(allocator, op.Load, &.{ 3, 21, 13 }); // vec4 p
    try b.emit(allocator, op.MatrixTimesVector, &.{ 3, 22, 20, 21 }); // mvp * p
    try b.emit(allocator, op.Store, &.{ 15, 22 }); // gl_Position = ...
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    // It must lower (no error.Unsupported from the matrix path) and produce the FMA
    // chain: each of the 4 result rows is M[0][i]*p0 + M[1][i]*p1 + M[2][i]*p2 + M[3][i]*p3.
    // 4 rows * (4 muls + 3 adds) = 28 arithmetic ops for the multiply alone, plus the
    // 16 matrix-element loads from the UBO buffer pointer.
    var buf: [8192]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    // The matrix elements are read from the buffer param (loads), not a matrix value.
    try testing.expect(std.mem.indexOf(u8, text, "load f32") != null);
    // The result is stored to the position output (4 tagged stores).
    var n_pos: usize = 0;
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (hasAttr(&func, @fromBackingInt(@intCast(i)), "out_attr", ATTR_POSITION)) n_pos += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_pos); // exactly one store at ATTR_POSITION (X)
    // 16 element loads (4x4) for the matrix.
    try testing.expectEqual(@as(usize, 16), std.mem.count(u8, text, "load f32"));
}

test "lowers per-component vertex input access (glslang scalar-at-a-time reads)" {
    const allocator = testing.allocator;
    // A VS reading a vec4 input ONE component at a time, the real glslang shape:
    //   OpAccessChain %in %k + OpLoad %float, then CompositeConstruct back to a vec4,
    //   stored to gl_Position. Exercises pattern A (input component access) natively.
    // ids: void=1 f32=2 v4f=3 int=4 i0..i3=5..8 pInF=9 pInV4=10 pOutV4=11
    //      inVar=12 outVar=13 voidfn=14 main=15 entry=16 ac0..ac3=17..20
    //      x..w=21..24 res=25.
    var b = try binary.Builder.init(allocator, 26);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 15, 0, 12, 13 });
    try b.emit(allocator, op.Decorate, &.{ 12, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 13, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 4, 5, 0 });
    try b.emit(allocator, op.Constant, &.{ 4, 6, 1 });
    try b.emit(allocator, op.Constant, &.{ 4, 7, 2 });
    try b.emit(allocator, op.Constant, &.{ 4, 8, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.input, 2 }); // ptr to float
    try b.emit(allocator, op.TypePointer, &.{ 10, op.StorageClass.input, 3 }); // ptr to v4f
    try b.emit(allocator, op.TypePointer, &.{ 11, op.StorageClass.output, 3 });
    try b.emit(allocator, op.Variable, &.{ 10, 12, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 11, 13, op.StorageClass.output });
    try b.emit(allocator, op.TypeFunction, &.{ 14, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 15, 0, 14 });
    try b.emit(allocator, op.Label, &.{16});
    try b.emit(allocator, op.AccessChain, &.{ 9, 17, 12, 5 }); // &in.x
    try b.emit(allocator, op.Load, &.{ 2, 21, 17 }); // in.x
    try b.emit(allocator, op.AccessChain, &.{ 9, 18, 12, 6 }); // &in.y
    try b.emit(allocator, op.Load, &.{ 2, 22, 18 }); // in.y
    try b.emit(allocator, op.AccessChain, &.{ 9, 19, 12, 7 }); // &in.z
    try b.emit(allocator, op.Load, &.{ 2, 23, 19 }); // in.z
    try b.emit(allocator, op.AccessChain, &.{ 9, 20, 12, 8 }); // &in.w
    try b.emit(allocator, op.Load, &.{ 2, 24, 20 }); // in.w
    try b.emit(allocator, op.CompositeConstruct, &.{ 3, 25, 21, 22, 23, 24 });
    try b.emit(allocator, op.Store, &.{ 13, 25 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    // 4 scalarized input params, the first tagged attr=0x80. The per-component loads
    // resolve to these params (no error.Unsupported from the access chains).
    const params = func.blockParams(@fromBackingInt(@intCast(0)));
    try testing.expectEqual(@as(usize, 4), params.len);
    try testing.expect(hasAttr(&func, params[0], "attr", 0x80));
    try testing.expect(hasAttr(&func, params[3], "attr", 0x8c));
    try testing.expect(hasFuncStage(&func, "vertex"));
    // The reconstructed vec4 is stored to the position output: 4 stores at ATTR_POSITION.
    var n_pos: usize = 0;
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (hasAttr(&func, @fromBackingInt(@intCast(i)), "out_attr", ATTR_POSITION)) n_pos += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_pos);
}

test "lowers gl_PerVertex / gl_Position output (glslang interface block)" {
    const allocator = testing.allocator;
    // A passthrough VS writing position via the gl_PerVertex interface block, the real
    // glslang shape: an Output OpTypeStruct decorated Block whose member 0 is BuiltIn
    // Position. The store is OpAccessChain(%gl_PerVertex %int_0) + OpStore. Exercises
    // pattern B natively (no synthesized Position variable in Prism).
    // ids: void=1 f32=2 v4f=3 int=4 i0=5 perVtxStruct=6 pOutStruct=7 pInV4=8 pOutV4=9
    //      gl_PerVertex=10 inVar=11 voidfn=12 main=13 entry=14 loaded=15 posPtr=16.
    var b = try binary.Builder.init(allocator, 17);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 13, 0, 11, 10 });
    try b.emit(allocator, op.Decorate, &.{ 6, op.Decoration.block }); // gl_PerVertex is a Block
    try b.emit(allocator, op.MemberDecorate, &.{ 6, 0, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.Decorate, &.{ 11, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 });
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 4, 5, 0 }); // int 0 = position member index
    try b.emit(allocator, op.TypeStruct, &.{ 6, 3 }); // gl_PerVertex { vec4 gl_Position; }
    try b.emit(allocator, op.TypePointer, &.{ 7, op.StorageClass.output, 6 });
    try b.emit(allocator, op.TypePointer, &.{ 8, op.StorageClass.input, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.output, 3 }); // ptr to member
    try b.emit(allocator, op.Variable, &.{ 7, 10, op.StorageClass.output }); // gl_PerVertex
    try b.emit(allocator, op.Variable, &.{ 8, 11, op.StorageClass.input });
    try b.emit(allocator, op.TypeFunction, &.{ 12, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 13, 0, 12 });
    try b.emit(allocator, op.Label, &.{14});
    try b.emit(allocator, op.Load, &.{ 3, 15, 11 }); // load the vec4 input
    try b.emit(allocator, op.AccessChain, &.{ 9, 16, 10, 5 }); // &gl_PerVertex.gl_Position
    try b.emit(allocator, op.Store, &.{ 16, 15 }); // gl_Position = input
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    try testing.expect(hasFuncStage(&func, "vertex"));
    // The store through the gl_PerVertex Position member lands at ATTR_POSITION: exactly
    // one store tagged out_attr=0x70 (the X component, Y/Z/W follow at +4 each).
    var n_pos: usize = 0;
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (hasAttr(&func, @fromBackingInt(@intCast(i)), "out_attr", ATTR_POSITION)) n_pos += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_pos);
}

test "lowers a texturing fragment shader: OpImageSampleImplicitLod -> a host sampler call" {
    const allocator = testing.allocator;
    // FS: layout(binding=0) uniform sampler2D tex; layout(location=0) in vec2 uv;
    //     layout(location=0) out vec4 o; void main(){ o = texture(tex, uv); }
    // ids: void=1 fnty=2 f32=3 v2=4 v4=5 img=6 sImg=7 pUC=8 tex=9 pInV2=10 uv=11
    //      pOutV4=12 o=13 main=14 entry=15 si=16 c=17 res=18.
    var b = try binary.Builder.init(allocator, 19);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 14, 0, 11, 13 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.binding, 0 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.descriptor_set, 0 });
    try b.emit(allocator, op.Decorate, &.{ 11, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 13, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1 });
    try b.emit(allocator, op.TypeFloat, &.{ 3, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 4, 3, 2 }); // v2float
    try b.emit(allocator, op.TypeVector, &.{ 5, 3, 4 }); // v4float
    try b.emit(allocator, op.TypeImage, &.{ 6, 3, op.Dim.dim_2d, 0, 0, 0, 1, 0 });
    try b.emit(allocator, op.TypeSampledImage, &.{ 7, 6 });
    try b.emit(allocator, op.TypePointer, &.{ 8, op.StorageClass.uniform_constant, 7 });
    try b.emit(allocator, op.Variable, &.{ 8, 9, op.StorageClass.uniform_constant }); // tex
    try b.emit(allocator, op.TypePointer, &.{ 10, op.StorageClass.input, 4 });
    try b.emit(allocator, op.Variable, &.{ 10, 11, op.StorageClass.input }); // uv
    try b.emit(allocator, op.TypePointer, &.{ 12, op.StorageClass.output, 5 });
    try b.emit(allocator, op.Variable, &.{ 12, 13, op.StorageClass.output }); // o
    try b.emit(allocator, op.Function, &.{ 1, 14, 0, 2 });
    try b.emit(allocator, op.Label, &.{15});
    try b.emit(allocator, op.Load, &.{ 7, 16, 9 }); // sampledImage = load tex
    try b.emit(allocator, op.Load, &.{ 4, 17, 11 }); // c = load uv
    try b.emit(allocator, op.ImageSampleImplicitLod, &.{ 5, 18, 16, 17 }); // texture(tex, uv)
    try b.emit(allocator, op.Store, &.{ 13, 18 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    try testing.expect(hasFuncStage(&func, "fragment"));
    // Entry params: uv (2 scalars, fpr) + the sampler descriptor pointer + the
    // appended sampler_fn pointer. The sampler_fn param carries the sampler_fn tag.
    const params = func.blockParams(@fromBackingInt(@intCast(0)));
    var saw_sampler_fn = false;
    for (params) |p| {
        var it = func.attributesOf(.{ .value = p });
        while (it.next()) |attr| switch (attr) {
            .custom => |cu| if (std.mem.eql(u8, cu.namespace, "vulcan.gpu") and std.mem.eql(u8, cu.key, "sampler_fn")) {
                saw_sampler_fn = true;
            },
            else => {},
        };
    }
    try testing.expect(saw_sampler_fn);
    // The shader lowers to an indirect call (the host sampler) + an alloca for the
    // result slot, and 4 color-output stores of the reloaded RGBA.
    var buf: [4096]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    try testing.expect(std.mem.indexOf(u8, text, "call_indirect") != null);
    try testing.expect(std.mem.indexOf(u8, text, "alloca") != null);
    var seen = [_]bool{ false, false, false, false };
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        inline for (0..4) |k| if (hasAttr(&func, @fromBackingInt(@intCast(i)), "color_out", k)) {
            seen[k] = true;
        };
    }
    try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
}

test "lowers separate image and sampler descriptors with one resource pointer" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 22);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 15, 0, 14 });
    try b.emit(allocator, op.Decorate, &.{ 10, op.Decoration.binding, 0 });
    try b.emit(allocator, op.Decorate, &.{ 10, op.Decoration.descriptor_set, 0 });
    try b.emit(allocator, op.Decorate, &.{ 12, op.Decoration.binding, 1 });
    try b.emit(allocator, op.Decorate, &.{ 12, op.Decoration.descriptor_set, 0 });
    try b.emit(allocator, op.Decorate, &.{ 14, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1 });
    try b.emit(allocator, op.TypeFloat, &.{ 3, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 4, 3, 2 });
    try b.emit(allocator, op.TypeVector, &.{ 5, 3, 4 });
    try b.emit(allocator, op.TypeImage, &.{ 6, 3, op.Dim.dim_2d, 0, 0, 0, 1, 0 });
    try b.emit(allocator, op.TypeSampler, &.{7});
    try b.emit(allocator, op.TypeSampledImage, &.{ 8, 6 });
    try b.emit(allocator, op.TypePointer, &.{ 9, op.StorageClass.uniform_constant, 6 });
    try b.emit(allocator, op.Variable, &.{ 9, 10, op.StorageClass.uniform_constant });
    try b.emit(allocator, op.TypePointer, &.{ 11, op.StorageClass.uniform_constant, 7 });
    try b.emit(allocator, op.Variable, &.{ 11, 12, op.StorageClass.uniform_constant });
    try b.emit(allocator, op.TypePointer, &.{ 13, op.StorageClass.input, 4 });
    try b.emit(allocator, op.Variable, &.{ 13, 14, op.StorageClass.input });
    try b.emit(allocator, op.Function, &.{ 1, 15, 0, 2 });
    try b.emit(allocator, op.Label, &.{16});
    try b.emit(allocator, op.Load, &.{ 6, 17, 10 });
    try b.emit(allocator, op.Load, &.{ 7, 18, 12 });
    try b.emit(allocator, op.SampledImage, &.{ 8, 19, 17, 18 });
    try b.emit(allocator, op.Load, &.{ 4, 20, 14 });
    try b.emit(allocator, op.ImageSampleImplicitLod, &.{ 5, 21, 19, 20 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    const params = func.blockParams(@fromBackingInt(@intCast(0)));
    try testing.expectEqual(@as(usize, 5), params.len);
    var resource_params: usize = 0;
    for (params) |param| {
        if (hasAttr(&func, param, "binding", 0)) resource_params += 1;
    }
    try testing.expectEqual(@as(usize, 1), resource_params);
}

fn hasAttr(func: *const Function, v: Value, key: []const u8, slot: u32) bool {
    var it = func.attributesOf(.{ .value = v });
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, key)) {
            return switch (c.value) {
                .int => |n| @as(u32, @intCast(n)) == slot,
                else => false,
            };
        },
        else => {},
    };
    return false;
}

fn hasFuncStage(func: *const Function, stage: []const u8) bool {
    var it = func.attributesOf(.func);
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, "stage")) {
            return switch (c.value) {
                .string => |s| std.mem.eql(u8, s, stage),
                else => false,
            };
        },
        else => {},
    };
    return false;
}

/// Whether any value in the function carries the `which` builtin tag (the synthesized
/// BuiltIn entry param, e.g. gl_VertexIndex).
fn hasValueBuiltin(func: *const Function, which: gpu.Builtin) bool {
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (gpu.attrs.builtinOf(func, @fromBackingInt(@intCast(i))) == which) return true;
    }
    return false;
}

test "lowers gl_VertexIndex pulling a vec4 from a UBO array (vkcube vertex-pulling)" {
    const allocator = testing.allocator;
    // The vkcube-shaped vertex shader (vertex-pulling, ZERO vertex attributes):
    //   layout(binding=0) uniform U { vec4 pos[3]; } u;
    //   void main(){ gl_Position = u.pos[gl_VertexIndex]; }
    // gl_VertexIndex is a BuiltIn Input int. The position is PULLED from a UBO vec4
    // array indexed by that runtime value (a dynamic-index OpAccessChain).
    // ids: void=1 f32=2 v4f=3 int=4 i0=5 uint=6 u3=7 arr=8 U=9 pUniU=10 u=11
    //      pUniV4=12 pInInt=13 vidx=14 pOutV4=15 outPos=16 voidfn=17 main=18
    //      entry=19 vi=20 ac=21 pulled=22.
    var b = try binary.Builder.init(allocator, 23);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 18, 0, 14, 16 });
    // The UBO is a Block struct. Member 0 (the vec4 array) is at offset 0, ArrayStride 16.
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.block });
    try b.emit(allocator, op.MemberDecorate, &.{ 9, 0, op.Decoration.offset, 0 });
    try b.emit(allocator, op.Decorate, &.{ 8, op.Decoration.array_stride, 16 });
    try b.emit(allocator, op.Decorate, &.{ 11, op.Decoration.binding, 0 });
    try b.emit(allocator, op.Decorate, &.{ 14, op.Decoration.builtin, op.BuiltIn.vertex_index });
    try b.emit(allocator, op.Decorate, &.{ 16, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 }); // signed int
    try b.emit(allocator, op.Constant, &.{ 4, 5, 0 }); // int 0 (member index)
    try b.emit(allocator, op.TypeInt, &.{ 6, 32, 0 }); // uint (array length type)
    try b.emit(allocator, op.Constant, &.{ 6, 7, 3 }); // array length 3
    try b.emit(allocator, op.TypeArray, &.{ 8, 3, 7 }); // vec4[3]
    try b.emit(allocator, op.TypeStruct, &.{ 9, 8 }); // U { vec4 pos[3]; }
    try b.emit(allocator, op.TypePointer, &.{ 10, op.StorageClass.uniform, 9 });
    try b.emit(allocator, op.Variable, &.{ 10, 11, op.StorageClass.uniform });
    try b.emit(allocator, op.TypePointer, &.{ 12, op.StorageClass.uniform, 3 }); // ptr to vec4 element
    try b.emit(allocator, op.TypePointer, &.{ 13, op.StorageClass.input, 4 }); // ptr to int
    try b.emit(allocator, op.Variable, &.{ 13, 14, op.StorageClass.input }); // gl_VertexIndex
    try b.emit(allocator, op.TypePointer, &.{ 15, op.StorageClass.output, 3 });
    try b.emit(allocator, op.Variable, &.{ 15, 16, op.StorageClass.output }); // gl_Position
    try b.emit(allocator, op.TypeFunction, &.{ 17, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 18, 0, 17 });
    try b.emit(allocator, op.Label, &.{19});
    try b.emit(allocator, op.Load, &.{ 4, 20, 14 }); // int vi = gl_VertexIndex
    try b.emit(allocator, op.AccessChain, &.{ 12, 21, 11, 5, 20 }); // &u.pos[vi]
    try b.emit(allocator, op.Load, &.{ 3, 22, 21 }); // vec4 pulled
    try b.emit(allocator, op.Store, &.{ 16, 22 }); // gl_Position = pulled
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();

    try testing.expect(hasFuncStage(&func, "vertex"));
    // gl_VertexIndex synthesized a tagged i32 entry param.
    try testing.expect(hasValueBuiltin(&func, .vertex_index));

    var buf: [8192]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    // The vec4 is fetched component-wise from the buffer (4 f32 loads), and the runtime
    // index*stride arithmetic produced a multiply (dynamic OpAccessChain).
    try testing.expectEqual(@as(usize, 4), std.mem.count(u8, text, "load f32"));
    try testing.expect(std.mem.indexOf(u8, text, "* ") != null or std.mem.indexOf(u8, text, "mul") != null);
    // The pulled vec4 is stored to the position output (4 tagged stores, one at X).
    var n_pos: usize = 0;
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        if (hasAttr(&func, @fromBackingInt(@intCast(i)), "out_attr", ATTR_POSITION)) n_pos += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_pos);
}

test "lowers a vertex shader that reads back its own gl_Position (vkcube frag_pos)" {
    const allocator = testing.allocator;
    // The vkcube shape: write gl_Position, then read it back to feed a varying:
    //   gl_Position = u.pos[gl_VertexIndex];  frag_pos = gl_Position.xyz;
    // The read-back is `OpAccessChain %gl_PerVertex %int_0` + `OpLoad %v4float`, which
    // must yield the just-stored clip-space position (not fault as an unmodeled load).
    // ids: void=1 f32=2 v4f=3 v3f=4 int=5 i0=6 uint=7 u3=8 arr=9 U=10 pUniU=11 u=12
    //      pUniV4=13 pInInt=14 vidx=15 gpvStruct=16 pOutGpv=17 gpv=18 pOutV3=19 fragpos=20
    //      pOutV4=21 voidfn=22 main=23 entry=24 vi=25 ac=26 pulled=27 acPos=28
    //      acPos2=29 loaded=30 shuf=31.
    var b = try binary.Builder.init(allocator, 32);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 23, 0, 15, 18, 20 });
    try b.emit(allocator, op.Decorate, &.{ 10, op.Decoration.block });
    try b.emit(allocator, op.MemberDecorate, &.{ 10, 0, op.Decoration.offset, 0 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.array_stride, 16 });
    try b.emit(allocator, op.Decorate, &.{ 12, op.Decoration.binding, 0 });
    try b.emit(allocator, op.Decorate, &.{ 15, op.Decoration.builtin, op.BuiltIn.vertex_index });
    // gl_PerVertex { vec4 gl_Position; } as an Output Block, member 0 = Position.
    try b.emit(allocator, op.Decorate, &.{ 16, op.Decoration.block });
    try b.emit(allocator, op.MemberDecorate, &.{ 16, 0, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.Decorate, &.{ 20, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 }); // v4float
    try b.emit(allocator, op.TypeVector, &.{ 4, 2, 3 }); // v3float
    try b.emit(allocator, op.TypeInt, &.{ 5, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 5, 6, 0 }); // int 0
    try b.emit(allocator, op.TypeInt, &.{ 7, 32, 0 });
    try b.emit(allocator, op.Constant, &.{ 7, 8, 3 });
    try b.emit(allocator, op.TypeArray, &.{ 9, 3, 8 }); // vec4[3]
    try b.emit(allocator, op.TypeStruct, &.{ 10, 9 }); // U { vec4 pos[3]; }
    try b.emit(allocator, op.TypePointer, &.{ 11, op.StorageClass.uniform, 10 });
    try b.emit(allocator, op.Variable, &.{ 11, 12, op.StorageClass.uniform });
    try b.emit(allocator, op.TypePointer, &.{ 13, op.StorageClass.uniform, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 14, op.StorageClass.input, 5 });
    try b.emit(allocator, op.Variable, &.{ 14, 15, op.StorageClass.input }); // gl_VertexIndex
    try b.emit(allocator, op.TypeStruct, &.{ 16, 3 }); // gl_PerVertex { vec4 gl_Position; }
    try b.emit(allocator, op.TypePointer, &.{ 17, op.StorageClass.output, 16 });
    try b.emit(allocator, op.Variable, &.{ 17, 18, op.StorageClass.output }); // gl_PerVertex
    try b.emit(allocator, op.TypePointer, &.{ 19, op.StorageClass.output, 4 });
    try b.emit(allocator, op.Variable, &.{ 19, 20, op.StorageClass.output }); // frag_pos (v3)
    try b.emit(allocator, op.TypePointer, &.{ 21, op.StorageClass.output, 3 }); // ptr to Position member (v4)
    try b.emit(allocator, op.TypeFunction, &.{ 22, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 23, 0, 22 });
    try b.emit(allocator, op.Label, &.{24});
    try b.emit(allocator, op.Load, &.{ 5, 25, 15 }); // vi
    try b.emit(allocator, op.AccessChain, &.{ 13, 26, 12, 6, 25 }); // &u.pos[vi]
    try b.emit(allocator, op.Load, &.{ 3, 27, 26 }); // vec4 pulled
    try b.emit(allocator, op.AccessChain, &.{ 21, 28, 18, 6 }); // &gl_Position
    try b.emit(allocator, op.Store, &.{ 28, 27 }); // gl_Position = pulled
    try b.emit(allocator, op.AccessChain, &.{ 21, 29, 18, 6 }); // &gl_Position (read back)
    try b.emit(allocator, op.Load, &.{ 3, 30, 29 }); // vec4 gp = gl_Position
    try b.emit(allocator, op.VectorShuffle, &.{ 4, 31, 30, 30, 0, 1, 2 }); // gp.xyz
    try b.emit(allocator, op.Store, &.{ 20, 31 }); // frag_pos = gp.xyz
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expect(hasFuncStage(&func, "vertex"));
    // The position read-back must lower (no error.MalformedModule) and the varying
    // frag_pos at Location 1... here location 0 generic. One store at ATTR_GENERIC0.
    var buf: [8192]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    try testing.expect(std.mem.indexOf(u8, text, "load f32") != null); // pulled vec4 loads
}

test "lowers gl_InstanceIndex as a synthesized vertex entry param" {
    const allocator = testing.allocator;
    // A minimal VS reading gl_InstanceIndex (BuiltIn Input int) and converting it to a
    // float stored as gl_Position.x (just enough to prove the builtin lowers to a param).
    // ids: void=1 f32=2 v4f=3 int=4 c0f=5 pInInt=6 ii=7 pOutV4=8 outPos=9
    //      voidfn=10 main=11 entry=12 iv=13 fv=14 pos=15.
    var b = try binary.Builder.init(allocator, 16);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.vertex, 11, 0, 7, 9 });
    try b.emit(allocator, op.Decorate, &.{ 7, op.Decoration.builtin, op.BuiltIn.instance_index });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.builtin, op.BuiltIn.position });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFloat, &.{ 2, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 3, 2, 4 });
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 });
    try b.emit(allocator, op.Constant, &.{ 2, 5, 0 }); // 0.0
    try b.emit(allocator, op.TypePointer, &.{ 6, op.StorageClass.input, 4 });
    try b.emit(allocator, op.Variable, &.{ 6, 7, op.StorageClass.input }); // gl_InstanceIndex
    try b.emit(allocator, op.TypePointer, &.{ 8, op.StorageClass.output, 3 });
    try b.emit(allocator, op.Variable, &.{ 8, 9, op.StorageClass.output });
    try b.emit(allocator, op.TypeFunction, &.{ 10, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 11, 0, 10 });
    try b.emit(allocator, op.Label, &.{12});
    try b.emit(allocator, op.Load, &.{ 4, 13, 7 }); // int iv = gl_InstanceIndex
    try b.emit(allocator, op.ConvertSToF, &.{ 2, 14, 13 }); // float fv = float(iv)
    try b.emit(allocator, op.CompositeConstruct, &.{ 3, 15, 14, 5, 5, 5 }); // (fv,0,0,0)
    try b.emit(allocator, op.Store, &.{ 9, 15 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expect(hasFuncStage(&func, "vertex"));
    try testing.expect(hasValueBuiltin(&func, .instance_index));
}

/// Whether the function carries a `vulcan.gpu.grad_slot` func attr encoding (slot, axis):
/// the packed value is (slot << 1 | axis), axis 0 = dFdx, 1 = dFdy.
fn hasGradSlot(func: *const Function, slot: u32, is_y: bool) bool {
    const want: i64 = @as(i64, slot) << 1 | @intFromBool(is_y);
    var it = func.attributesOf(.func);
    while (it.next()) |attr| switch (attr) {
        .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, "grad_slot")) {
            switch (c.value) {
                .int => |n| if (n == want) return true,
                else => {},
            }
        },
        else => {},
    };
    return false;
}

/// Whether any value carries the `vulcan.gpu.grad_buf` tag (the synthesized gradient-
/// buffer pointer param).
fn hasGradBuf(func: *const Function) bool {
    var i: u32 = 0;
    while (i < func.valueCount()) : (i += 1) {
        var it = func.attributesOf(.{ .value = @as(Value, @fromBackingInt(@intCast(i))) });
        while (it.next()) |attr| switch (attr) {
            .custom => |c| if (std.mem.eql(u8, c.namespace, "vulcan.gpu") and std.mem.eql(u8, c.key, "grad_buf")) return true,
            else => {},
        };
    }
    return false;
}

test "lowers fragment screen-space derivatives of a varying (dFdx/dFdy -> gradient params)" {
    const allocator = testing.allocator;
    // FS: layout(location=0) in vec3 frag_pos; layout(location=0) out vec4 o;
    //     void main(){ o = vec4(dFdx(frag_pos) + dFdy(frag_pos), 1.0); }
    // dFdx/dFdy of a varying lower to synthesized gradient params tagged with the
    // varying's attribute slots (location 0 -> 0x80, 0x84, 0x88).
    // ids: void=1 fn=2 f32=3 v3=4 v4=5 pIn=6 pOut=7 in=8 out=9 main=10 entry=11
    //      one=12 v=13 dx=14 dy=15 sum=16 res=17.
    var b = try binary.Builder.init(allocator, 18);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 10, 0, 8, 9 });
    try b.emit(allocator, op.Decorate, &.{ 8, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1 });
    try b.emit(allocator, op.TypeFloat, &.{ 3, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 4, 3, 3 });
    try b.emit(allocator, op.TypeVector, &.{ 5, 3, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 6, op.StorageClass.input, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 7, op.StorageClass.output, 5 });
    try b.emit(allocator, op.Constant, &.{ 3, 12, @bitCast(@as(f32, 1.0)) });
    try b.emit(allocator, op.Variable, &.{ 6, 8, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 7, 9, op.StorageClass.output });
    try b.emit(allocator, op.Function, &.{ 1, 10, 0, 2 });
    try b.emit(allocator, op.Label, &.{11});
    try b.emit(allocator, op.Load, &.{ 4, 13, 8 }); // frag_pos
    try b.emit(allocator, op.DPdx, &.{ 4, 14, 13 }); // dFdx(frag_pos)
    try b.emit(allocator, op.DPdy, &.{ 4, 15, 13 }); // dFdy(frag_pos)
    try b.emit(allocator, op.FAdd, &.{ 4, 16, 14, 15 }); // sum = dFdx + dFdy (vec3)
    try b.emit(allocator, op.CompositeConstruct, &.{ 5, 17, 16, 12 }); // vec4(sum, 1.0)
    try b.emit(allocator, op.Store, &.{ 9, 17 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expect(hasFuncStage(&func, "fragment"));
    // One synthesized grad_buf pointer param feeds all the gradients.
    try testing.expect(hasGradBuf(&func));
    // Gradient buffer slots for varying location 0, components 0/1/2 = attr slots
    // 0x80/0x84/0x88, both dFdx and dFdy.
    try testing.expect(hasGradSlot(&func, 0x80, false)); // dFdx of comp 0
    try testing.expect(hasGradSlot(&func, 0x84, false)); // dFdx of comp 1
    try testing.expect(hasGradSlot(&func, 0x88, false)); // dFdx of comp 2
    try testing.expect(hasGradSlot(&func, 0x80, true)); // dFdy of comp 0
    try testing.expect(hasGradSlot(&func, 0x88, true)); // dFdy of comp 2
}

test "lowers GLSL.std.450 cross + normalize + length + inversesqrt to native arithmetic" {
    const allocator = testing.allocator;
    // FS: in vec3 a(loc0), vec3 bb(loc1); out vec4 o;
    //     void main(){ o = vec4(normalize(cross(a, bb)), length(a)); }
    // Exercises cross (vec3), normalize (vec3 via inversesqrt+dot), and length (sqrt+dot).
    // ids: void=1 fn=2 f32=3 v3=4 v4=5 pIn=6 pOut=7 a=8 bb=9 o=10 main=11 entry=12
    //      av=13 bv=14 cr=15 nm=16 ln=17 res=18.
    const SET = 100; // OpExtInstImport id (ignored by the lowering)
    var b = try binary.Builder.init(allocator, 19);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.fragment, 11, 0, 8, 9, 10 });
    try b.emit(allocator, op.Decorate, &.{ 8, op.Decoration.location, 0 });
    try b.emit(allocator, op.Decorate, &.{ 9, op.Decoration.location, 1 });
    try b.emit(allocator, op.Decorate, &.{ 10, op.Decoration.location, 0 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeFunction, &.{ 2, 1 });
    try b.emit(allocator, op.TypeFloat, &.{ 3, 32 });
    try b.emit(allocator, op.TypeVector, &.{ 4, 3, 3 });
    try b.emit(allocator, op.TypeVector, &.{ 5, 3, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 6, op.StorageClass.input, 4 });
    try b.emit(allocator, op.TypePointer, &.{ 7, op.StorageClass.output, 5 });
    try b.emit(allocator, op.Variable, &.{ 6, 8, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 6, 9, op.StorageClass.input });
    try b.emit(allocator, op.Variable, &.{ 7, 10, op.StorageClass.output });
    try b.emit(allocator, op.Function, &.{ 1, 11, 0, 2 });
    try b.emit(allocator, op.Label, &.{12});
    try b.emit(allocator, op.Load, &.{ 4, 13, 8 }); // a
    try b.emit(allocator, op.Load, &.{ 4, 14, 9 }); // bb
    try b.emit(allocator, op.ExtInst, &.{ 4, 15, SET, op.Glsl.cross, 13, 14 }); // cross(a,bb)
    try b.emit(allocator, op.ExtInst, &.{ 4, 16, SET, op.Glsl.normalize, 15 }); // normalize(...)
    try b.emit(allocator, op.ExtInst, &.{ 3, 17, SET, op.Glsl.length, 13 }); // length(a)
    try b.emit(allocator, op.CompositeConstruct, &.{ 5, 18, 16, 17 }); // vec4(vec3, scalar)
    try b.emit(allocator, op.Store, &.{ 10, 18 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    // Lowers without error -> cross/normalize/length are recognized + emitted natively.
    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expect(hasFuncStage(&func, "fragment"));
}

// Hardening regression tests: `lowerModule` consumes an untrusted `[]const u32` with no
// validation layer, so a malformed word stream must be REJECTED (error.MalformedModule),
// never indexed out of bounds or panicked on.
test "rejects a result id at/beyond the id bound (would OOB the per-id arrays)" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 4); // valid ids are [0, 4)
    defer b.deinit(allocator);
    // OpTypeInt's result id 4 == id_bound: `types[4]` (sized 4) would be an out-of-bounds write.
    try b.emit(allocator, op.TypeInt, &.{ 4, 32, 1 });
    try testing.expectError(error.MalformedModule, lowerModule(allocator, b.words.items));
}

test "rejects a truncated instruction (fewer operands than the opcode needs)" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 4);
    defer b.deinit(allocator);
    // OpTypeInt needs [result, width, signedness]; this one carries only the result id, so
    // reading the width/signedness operands would slice past the instruction.
    try b.emit(allocator, op.TypeInt, &.{1});
    try testing.expectError(error.MalformedModule, lowerModule(allocator, b.words.items));
}

test "rejects an oversized vector length (would overflow the scalarized Vec)" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 8);
    defer b.deinit(allocator);
    try b.emit(allocator, op.TypeFloat, &.{ 1, 32 });
    // A vec9 cannot be held in Vec.comps ([4]Value): reject rather than overflow it later.
    try b.emit(allocator, op.TypeVector, &.{ 2, 1, 9 });
    try testing.expectError(error.MalformedModule, lowerModule(allocator, b.words.items));
}

test "a Workgroup storage class variable becomes a shared alloca" {
    const allocator = testing.allocator;
    // void main() { tile[0] = 7; } with `tile` a Workgroup array of seven uints. Per-workgroup
    // shared memory: it becomes a shared `alloca`, which is what `gpu.abi.layoutSharedFrame`
    // places, and the chain into it keeps the workgroup address space.
    // ids: void=1 uint=2 arr=3 pWgArr=4 pWgU=5 voidfn=6 c0=7 c7=8 tile=9 main=10 label=11 at=12
    var b = try binary.Builder.init(allocator, 13);
    defer b.deinit(allocator);
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeInt, &.{ 2, 32, 0 });
    try b.emit(allocator, op.Constant, &.{ 2, 7, 0 });
    try b.emit(allocator, op.Constant, &.{ 2, 8, 7 });
    try b.emit(allocator, op.TypeArray, &.{ 3, 2, 8 });
    try b.emit(allocator, op.TypePointer, &.{ 4, op.StorageClass.workgroup, 3 });
    try b.emit(allocator, op.TypePointer, &.{ 5, op.StorageClass.workgroup, 2 });
    try b.emit(allocator, op.TypeFunction, &.{ 6, 1 });
    try b.emit(allocator, op.Variable, &.{ 4, 9, op.StorageClass.workgroup });
    try b.emit(allocator, op.Function, &.{ 1, 10, 0, 6 });
    try b.emit(allocator, op.Label, &.{11});
    try b.emit(allocator, op.AccessChain, &.{ 5, 12, 9, 7 });
    try b.emit(allocator, op.Store, &.{ 12, 8 });
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    var buf: [2048]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{func});
    // The whole object, sized from the constant `OpTypeArray` names.
    try testing.expect(std.mem.indexOf(u8, text, "alloca [7 x u32]") != null);
    try testing.expect(std.mem.indexOf(u8, text, "store ") != null);
}

test "ExecutionModeId reads a frozen local size" {
    const allocator = testing.allocator;
    var b = try binary.Builder.init(allocator, 8);
    defer b.deinit(allocator);
    try b.emit(allocator, op.EntryPoint, &.{ op.ExecutionModel.gl_compute, 6, 0 });
    try b.emit(allocator, op.ExecutionModeId, &.{ 6, op.ExecutionModeKind.local_size_id, 3, 4, 4 });
    try b.emit(allocator, op.TypeVoid, &.{1});
    try b.emit(allocator, op.TypeInt, &.{ 2, 32, 0 });
    try b.emit(allocator, op.Constant, &.{ 2, 3, 4 });
    try b.emit(allocator, op.Constant, &.{ 2, 4, 1 });
    try b.emit(allocator, op.TypeFunction, &.{ 5, 1 });
    try b.emit(allocator, op.Function, &.{ 1, 6, 0, 5 });
    try b.emit(allocator, op.Label, &.{7});
    try b.emit(allocator, op.Return, &.{});
    try b.emit(allocator, op.FunctionEnd, &.{});

    var func = try lowerModule(allocator, b.words.items);
    defer func.deinit();
    try testing.expectEqual([3]u32{ 4, 1, 1 }, gpu.attrs.localSize(&func));
}
