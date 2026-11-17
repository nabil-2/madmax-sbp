module BoostFractorCUDAExt

using ..BoostFractor
using CUDA
using LinearAlgebra
import AbstractFFTs: plan_fft!, plan_ifft!

import ..BoostFractor:
    _as_mode_basis,
    _cuda_calc_propagation_matrices,
    _cuda_calc_propagation_matrix_grid,
    _cuda_last_run_stats,
    _cuda_prepare_propagation_matrix_grid,
    _cuda_run_propagation_matrix_grid!,
    _enumerate_propagation_cases,
    _is_air_permittivity,
    _perfect_solid,
    _require_standard_propagator,
    _SPEED_OF_LIGHT,
    CUDABackend,
    ModeBasis,
    PropagationCase,
    propagator

const _LAST_RUN_STATS = Ref{Any}(nothing)

"""Device-resident buffers reused by every homogeneous region chunk."""
mutable struct GPUPropagationWorkspace{T<:AbstractFloat}
    # Static geometry and mode data.
    x::CuArray{T,1}
    y::CuArray{T,1}
    kx::CuArray{T,1}
    ky::CuArray{T,1}
    aperture::CuArray{T,2}
    surfaces::CuArray{Complex{T},3}
    base_modes::CuArray{Complex{T},4}
    base_modes_adjoint::CuArray{Complex{T},2}
    mode_kt::CuArray{Complex{T},1}
    diagonal_mask::CuArray{T,2}
    gemm_alpha::CuArray{Complex{T},1}
    gemm_beta::CuArray{Complex{T},1}

    # Per-case parameters.
    case_dz::CuArray{T,1}
    case_k0sq::CuArray{Complex{T},1}
    case_k0::CuArray{Complex{T},1}
    case_tilt_x::CuArray{T,1}
    case_tilt_y::CuArray{T,1}

    # Per-chunk buffers.
    fields::CuArray{Complex{T},5}
    kphase::CuArray{Complex{T},3}
    xyphase::CuArray{Complex{T},3}
    output_flat::CuArray{Complex{T},2}
    output::CuArray{Complex{T},3}

    # Plans are intentionally untyped. Application happens behind a function
    # barrier so the steady-state implementation still specializes on them.
    fft_plan::Any
    ifft_plan::Any
    capacity::Int

    # Pinned memory is not required for correctness. These ordinary host
    # buffers make all transfers explicit and allocation-free in the chunk loop.
    host_dz::Vector{T}
    host_k0sq::Vector{Complex{T}}
    host_k0::Vector{Complex{T}}
    host_tilt_x::Vector{T}
    host_tilt_y::Vector{T}
    host_output::Array{Complex{T},3}
end

mutable struct CUDAPropagationGridPlan{T<:AbstractFloat}
    workspace::GPUPropagationWorkspace{T}
    output::Array{Complex{T},7}
    gpu_cases_by_region::Vector{Vector{PropagationCase{T}}}
    perfect_cases_by_region::Vector{Vector{PropagationCase{T}}}
    gpu_regions::Vector{Int}
    perfect_regions::Vector{Int}
    air_region::BitVector
    gram::Matrix{Complex{T}}
    mode_kt::Vector{Complex{T}}
    frequencies::Vector{T}
    onlydiagonal::Bool
    active_gpu_cases::Int
    perfect_solid_cases::Int
end

@inline function _validate_cuda(backend::CUDABackend)
    CUDA.functional() || throw(ArgumentError(
        "CUDABackend was requested, but CUDA.jl cannot initialize a functional NVIDIA device",
    ))
    try
        CUDA.device!(backend.device)
    catch error
        throw(ArgumentError("cannot select CUDA device $(backend.device): $(sprint(showerror, error))"))
    end
    CUDA.allowscalar(false)
    return CUDA.device()
end

@inline function _workspace_bytes_per_case(nx, ny, ncomponent, nmode, ::Type{T}) where {T}
    complex_bytes = sizeof(Complex{T})
    return (
        nx * ny * ncomponent * nmode * complex_bytes +
        2 * nx * ny * complex_bytes +
        nmode * nmode * complex_bytes
    )
end

function _memory_limited_capacity(bytes_per_case::Integer, maximum_cases::Integer)
    usable = floor(Int, 0.60 * Float64(CUDA.free_memory()))
    memory_capacity = max(1, fld(usable, bytes_per_case))
    # Capping by the actual homogeneous group prevents a small workload from
    # becoming one mostly padded 4096-lane transform on large-memory GPUs.
    return clamp(min(maximum_cases, memory_capacity), 1, 4096)
end

@inline function _is_gpu_oom(error)
    error isa CUDA.OutOfGPUMemoryError && return true
    message = lowercase(sprint(showerror, error))
    return occursin("out of gpu memory", message) || occursin("out of memory", message)
end

function _allocate_chunk_arrays(::Type{T}, nx, ny, ncomponent, nmode, capacity) where {T}
    case_dz = CUDA.zeros(T, capacity)
    case_k0sq = CUDA.zeros(Complex{T}, capacity)
    case_k0 = CUDA.zeros(Complex{T}, capacity)
    case_tilt_x = CUDA.zeros(T, capacity)
    case_tilt_y = CUDA.zeros(T, capacity)
    fields = CUDA.zeros(Complex{T}, nx, ny, ncomponent, nmode, capacity)
    kphase = CUDA.zeros(Complex{T}, nx, ny, capacity)
    xyphase = CUDA.zeros(Complex{T}, nx, ny, capacity)
    output_flat = CUDA.zeros(Complex{T}, nmode, nmode * capacity)
    output = reshape(output_flat, nmode, nmode, capacity)
    fft_plan = plan_fft!(fields, (1, 2))
    ifft_plan = plan_ifft!(fields, (1, 2))
    return (;
        case_dz,
        case_k0sq,
        case_k0,
        case_tilt_x,
        case_tilt_y,
        fields,
        kphase,
        xyphase,
        output_flat,
        output,
        fft_plan,
        ifft_plan,
    )
end

function GPUPropagationWorkspace(
    coordinates,
    basis::ModeBasis{T},
    boundaries;
    disk_radius,
    maximum_cases::Integer,
) where {T<:AbstractFloat}
    T === Float64 || throw(ArgumentError(
        "the production CUDA backend supports Float64/ComplexF64 only",
    ))
    maximum_cases > 0 || throw(ArgumentError("at least one CUDA case is required"))
    radius = T(disk_radius)
    radius > zero(T) || throw(ArgumentError("disk_radius must be positive"))
    nx, ny, ncomponent, nmode = size(basis.fields)
    length(basis.kt) == nmode || throw(DimensionMismatch(
        "ModeBasis has $nmode field columns but $(length(basis.kt)) transverse wavenumbers",
    ))
    length(coordinates.X) == nx || throw(DimensionMismatch("mode/coordinate x mismatch"))
    length(coordinates.Y) == ny || throw(DimensionMismatch("mode/coordinate y mismatch"))

    x = CuArray(Vector{T}(coordinates.X))
    y = CuArray(Vector{T}(coordinates.Y))
    kx = CuArray(Vector{T}(coordinates.kX_fft))
    ky = CuArray(Vector{T}(coordinates.kY_fft))
    aperture_host = T.([
        abs(xvalue^2 + yvalue^2) < radius^2
        for xvalue in coordinates.X, yvalue in coordinates.Y
    ])
    aperture = CuArray(aperture_host)
    surfaces_host = Complex{T}.(permutedims(boundaries.relative_surfaces, (2, 3, 1)))
    surfaces = CuArray(surfaces_host)
    base_host = Array{Complex{T},4}(basis.fields)
    base_modes = CuArray(base_host)
    base_modes_adjoint = CuArray(Matrix(adjoint(reshape(base_host, :, nmode))))
    mode_kt = CuArray(Vector{Complex{T}}(basis.kt))
    diagonal_mask = CuArray(T.([row == column for row in 1:nmode, column in 1:nmode]))
    # CUDA.jl's ordinary `mul!` path creates fresh device-side alpha and beta
    # boxes for every GEMM. Keep those scalars resident so the chunk loop can
    # pass non-owning CuRefArray conversions to cuBLAS without allocating.
    gemm_alpha = CuArray(Complex{T}[one(T)])
    gemm_beta = CuArray(Complex{T}[zero(T)])

    bytes_per_case = _workspace_bytes_per_case(nx, ny, ncomponent, nmode, T)
    capacity = _memory_limited_capacity(bytes_per_case, maximum_cases)
    arrays = nothing
    while true
        try
            arrays = _allocate_chunk_arrays(T, nx, ny, ncomponent, nmode, capacity)
            break
        catch error
            if capacity == 1 || !_is_gpu_oom(error)
                rethrow()
            end
            capacity = max(1, fld(capacity, 2))
            GC.gc(true)
        end
    end

    return GPUPropagationWorkspace(
        x,
        y,
        kx,
        ky,
        aperture,
        surfaces,
        base_modes,
        base_modes_adjoint,
        mode_kt,
        diagonal_mask,
        gemm_alpha,
        gemm_beta,
        arrays.case_dz,
        arrays.case_k0sq,
        arrays.case_k0,
        arrays.case_tilt_x,
        arrays.case_tilt_y,
        arrays.fields,
        arrays.kphase,
        arrays.xyphase,
        arrays.output_flat,
        arrays.output,
        arrays.fft_plan,
        arrays.ifft_plan,
        capacity,
        zeros(T, capacity),
        zeros(Complex{T}, capacity),
        zeros(Complex{T}, capacity),
        zeros(T, capacity),
        zeros(T, capacity),
        Array{Complex{T}}(undef, nmode, nmode, capacity),
    )
end

function _fill_case_parameters!(
    workspace::GPUPropagationWorkspace{T},
    cases::AbstractVector{PropagationCase{T}},
    frequencies,
) where {T}
    count = length(cases)
    count <= workspace.capacity || throw(DimensionMismatch("chunk exceeds workspace capacity"))
    fill!(workspace.host_dz, zero(T))
    fill!(workspace.host_k0sq, Complex{T}(zero(T), -zero(T)))
    fill!(workspace.host_k0, Complex{T}(zero(T), -zero(T)))
    fill!(workspace.host_tilt_x, zero(T))
    fill!(workspace.host_tilt_y, zero(T))
    frequency_scale = T(2pi / _SPEED_OF_LIGHT)
    @inbounds for lane in 1:count
        case = cases[lane]
        k0vac = frequency_scale * T(frequencies[case.frequency_index])
        # Squaring k0, rather than multiplying a positive real by epsilon,
        # preserves the negative signed-zero branch needed for evanescent decay.
        k0 = k0vac * sqrt(case.eps)
        k0sq = k0 * k0
        workspace.host_dz[lane] = case.dz
        workspace.host_k0sq[lane] = k0sq
        workspace.host_k0[lane] = k0
        workspace.host_tilt_x[lane] = case.tilt_x
        workspace.host_tilt_y[lane] = case.tilt_y
    end
    copyto!(workspace.case_dz, workspace.host_dz)
    copyto!(workspace.case_k0sq, workspace.host_k0sq)
    copyto!(workspace.case_k0, workspace.host_k0)
    copyto!(workspace.case_tilt_x, workspace.host_tilt_x)
    copyto!(workspace.case_tilt_y, workspace.host_tilt_y)
    return count
end

function _apply_fft_plan!(fields, plan)
    mul!(fields, plan, fields)
    return fields
end

function _load_base_fields!(workspace::GPUPropagationWorkspace, valid_cases::Integer)
    nx, ny, ncomponent, nmode, capacity = size(workspace.fields)
    base = reshape(workspace.base_modes, nx, ny, ncomponent, nmode, 1)
    if valid_cases == capacity
        workspace.fields .= base
    else
        fill!(workspace.fields, zero(eltype(workspace.fields)))
        @views workspace.fields[:, :, :, :, 1:valid_cases] .= base
    end
    return workspace.fields
end

function _fill_kphase!(workspace::GPUPropagationWorkspace)
    nx, ny, _, _, capacity = size(workspace.fields)
    kx = reshape(workspace.kx, nx, 1, 1)
    ky = reshape(workspace.ky, 1, ny, 1)
    k0sq = reshape(workspace.case_k0sq, 1, 1, capacity)
    dz = reshape(workspace.case_dz, 1, 1, capacity)
    minus_i = Complex{eltype(workspace.x)}(0, -1)
    workspace.kphase .= exp.(minus_i .* sqrt.(k0sq .- kx.^2 .- ky.^2) .* dz)
    return workspace.kphase
end

function _fill_xyphase!(workspace::GPUPropagationWorkspace, region::Integer)
    nx, ny, _, _, capacity = size(workspace.fields)
    x = reshape(workspace.x, nx, 1, 1)
    y = reshape(workspace.y, 1, ny, 1)
    k0 = reshape(workspace.case_k0, 1, 1, capacity)
    tilt_x = reshape(workspace.case_tilt_x, 1, 1, capacity)
    tilt_y = reshape(workspace.case_tilt_y, 1, 1, capacity)
    surface = reshape(@view(workspace.surfaces[:, :, region]), nx, ny, 1)
    minus_i = Complex{eltype(workspace.x)}(0, -1)
    workspace.xyphase .=
        exp.(minus_i .* k0 .* tilt_x .* x) .*
        exp.(minus_i .* k0 .* tilt_y .* y) .*
        exp.(minus_i .* k0 .* surface)
    return workspace.xyphase
end

function _apply_solid_axial_phase!(workspace::GPUPropagationWorkspace)
    nmode, _, capacity = size(workspace.output)
    k0sq = reshape(workspace.case_k0sq, 1, 1, capacity)
    dz = reshape(workspace.case_dz, 1, 1, capacity)
    kt = reshape(workspace.mode_kt, nmode, 1, 1)
    minus_i = Complex{eltype(workspace.x)}(0, -1)
    workspace.output .*= exp.(minus_i .* sqrt.(k0sq .- kt.^2) .* dz)
    return workspace.output
end

function _run_gpu_chunk!(
    workspace::GPUPropagationWorkspace{T},
    cases::AbstractVector{PropagationCase{T}},
    frequencies,
    region::Integer,
    is_air::Bool,
    onlydiagonal::Bool,
) where {T}
    valid_cases = _fill_case_parameters!(workspace, cases, frequencies)
    nx, ny, ncomponent, nmode, capacity = size(workspace.fields)
    _load_base_fields!(workspace, valid_cases)

    if is_air
        workspace.fields .*= reshape(workspace.aperture, nx, ny, 1, 1, 1)
        _apply_fft_plan!(workspace.fields, workspace.fft_plan)
        _fill_kphase!(workspace)
        workspace.fields .*= reshape(workspace.kphase, nx, ny, 1, 1, capacity)
        _apply_fft_plan!(workspace.fields, workspace.ifft_plan)
    end

    # The caller groups by region; cases carry all varying tilt values.
    needs_position_phase = any(case -> !iszero(case.tilt_x) || !iszero(case.tilt_y), cases)
    # Device surfaces cannot be scalar-indexed. Computing the phase also for a
    # zero surface is inexpensive and preserves a single generic imperfect path.
    needs_position_phase |= !is_air
    if needs_position_phase || is_air
        _fill_xyphase!(workspace, region)
        workspace.fields .*= reshape(workspace.xyphase, nx, ny, 1, 1, capacity)
    end

    propagated_flat = reshape(workspace.fields, nx * ny * ncomponent, nmode * capacity)
    CUDA.CUBLAS.gemm!(
        'N',
        'N',
        workspace.gemm_alpha,
        workspace.base_modes_adjoint,
        propagated_flat,
        workspace.gemm_beta,
        workspace.output_flat,
    )
    is_air || _apply_solid_axial_phase!(workspace)
    if onlydiagonal
        workspace.output .*= reshape(workspace.diagonal_mask, nmode, nmode, 1)
    end
    # Only valid lanes cross the PCIe/NVLink boundary; padded tail lanes are
    # deliberately executed but never downloaded or exposed to the caller.
    copyto!(
        workspace.host_output,
        1,
        workspace.output,
        1,
        nmode * nmode * valid_cases,
    )
    return valid_cases
end

function _store_chunk!(
    output,
    workspace::GPUPropagationWorkspace,
    cases,
)
    @inbounds for lane in eachindex(cases)
        case = cases[lane]
        copyto!(
            @view(output[
                :,
                :,
                case.region,
                case.frequency_index,
                case.spacing_index,
                case.tilt_x_index,
                case.tilt_y_index,
            ]),
            @view(workspace.host_output[:, :, lane]),
        )
    end
    return output
end

function _workspace_device_bytes(workspace::GPUPropagationWorkspace)
    arrays = (
        workspace.x,
        workspace.y,
        workspace.kx,
        workspace.ky,
        workspace.aperture,
        workspace.surfaces,
        workspace.base_modes,
        workspace.base_modes_adjoint,
        workspace.mode_kt,
        workspace.diagonal_mask,
        workspace.gemm_alpha,
        workspace.gemm_beta,
        workspace.case_dz,
        workspace.case_k0sq,
        workspace.case_k0,
        workspace.case_tilt_x,
        workspace.case_tilt_y,
        workspace.fields,
        workspace.kphase,
        workspace.xyphase,
        workspace.output_flat,
    )
    return sum(sizeof(eltype(array)) * length(array) for array in arrays)
end

function _assemble_perfect_solids!(
    output::Array{Complex{T},7},
    cases_by_region,
    perfect_regions,
    gram::AbstractMatrix{Complex{T}},
    mode_kt::AbstractVector{Complex{T}},
    frequencies,
    onlydiagonal,
) where {T}
    nmode = size(gram, 1)
    size(gram, 2) == nmode || throw(DimensionMismatch("mode Gram matrix must be square"))
    length(mode_kt) == nmode || throw(DimensionMismatch(
        "mode Gram matrix and transverse wavenumbers have different mode counts",
    ))
    frequency_scale = T(2pi / _SPEED_OF_LIGHT)
    perfect_count = 0
    for region in perfect_regions
        for case in cases_by_region[region]
            k0vac = frequency_scale * T(frequencies[case.frequency_index])
            k0 = k0vac * sqrt(case.eps)
            k0sq = k0 * k0
            @inbounds for destination in 1:nmode
                phase = exp(
                    Complex{T}(0, -1) *
                    sqrt(k0sq - mode_kt[destination]^2) * case.dz,
                )
                for source in 1:nmode
                    output[
                        destination,
                        source,
                        case.region,
                        case.frequency_index,
                        case.spacing_index,
                        case.tilt_x_index,
                        case.tilt_y_index,
                    ] = onlydiagonal && destination != source ?
                        zero(Complex{T}) : phase * gram[destination, source]
                end
            end
            perfect_count += 1
        end
    end
    return perfect_count
end

function _prepare_grid(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes,
    spacing_grid,
    frequencies;
    tilt_x_grid=[0.0],
    tilt_y_grid=[0.0],
    disk_radius,
    onlydiagonal::Bool=false,
    prop=propagator,
    _capacity_limit::Union{Nothing,Integer}=nothing,
)
    _require_standard_propagator(prop)
    _validate_cuda(backend)
    basis = _as_mode_basis(modes)
    T = typeof(real(zero(eltype(basis.fields))))
    T === Float64 || throw(ArgumentError("CUDABackend supports Float64/ComplexF64 only"))
    eltype(coordinates.X) === T || throw(ArgumentError(
        "CUDABackend requires Float64 coordinates to match its ComplexF64 mode basis",
    ))
    cases = _enumerate_propagation_cases(
        boundaries,
        coordinates,
        spacing_grid,
        frequencies,
        tilt_x_grid,
        tilt_y_grid,
    )
    nregion = length(boundaries.eps)
    gpu_cases_by_region = [PropagationCase{T}[] for _ in 1:nregion]
    perfect_cases_by_region = [PropagationCase{T}[] for _ in 1:nregion]
    gpu_regions = Int[]
    perfect_regions = Int[]
    air_region = falses(nregion)
    surface_is_zero = [
        all(iszero, @view(boundaries.relative_surfaces[region, :, :]))
        for region in 1:nregion
    ]
    for case in cases
        air = _is_air_permittivity(case.eps)
        air_region[case.region] = air
        perfect = !air && _perfect_solid(
            case.tilt_x,
            case.tilt_y,
            surface_is_zero[case.region],
        )
        push!(
            perfect ? perfect_cases_by_region[case.region] : gpu_cases_by_region[case.region],
            case,
        )
    end
    for region in 1:nregion
        isempty(gpu_cases_by_region[region]) || push!(gpu_regions, region)
        isempty(perfect_cases_by_region[region]) || push!(perfect_regions, region)
    end

    nmode = size(basis.fields, 4)
    output = Array{Complex{T}}(
        undef,
        nmode,
        nmode,
        nregion,
        length(frequencies),
        length(spacing_grid),
        length(tilt_x_grid),
        length(tilt_y_grid),
    )
    base_flat = reshape(Array(basis.fields), :, nmode)
    gram = Matrix{Complex{T}}(adjoint(base_flat) * base_flat)
    mode_kt = Vector{Complex{T}}(basis.kt)
    perfect_count = mapreduce(
        r -> length(perfect_cases_by_region[r]),
        +,
        perfect_regions;
        init=0,
    )
    maximum_group = isempty(gpu_regions) ? 1 :
        maximum(length(gpu_cases_by_region[r]) for r in gpu_regions)
    if _capacity_limit !== nothing
        _capacity_limit > 0 || throw(ArgumentError("_capacity_limit must be positive"))
        maximum_group = min(maximum_group, Int(_capacity_limit))
    end
    workspace = GPUPropagationWorkspace(
        coordinates,
        basis,
        boundaries;
        disk_radius=disk_radius,
        maximum_cases=maximum_group,
    )
    return CUDAPropagationGridPlan(
        workspace,
        output,
        gpu_cases_by_region,
        perfect_cases_by_region,
        gpu_regions,
        perfect_regions,
        air_region,
        gram,
        mode_kt,
        Vector{T}(frequencies),
        onlydiagonal,
        mapreduce(r -> length(gpu_cases_by_region[r]), +, gpu_regions; init=0),
        perfect_count,
    )
end

function _cuda_prepare_propagation_matrix_grid(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes,
    spacing_grid,
    frequencies;
    kwargs...,
)
    return _prepare_grid(
        backend,
        boundaries,
        coordinates,
        modes,
        spacing_grid,
        frequencies;
        kwargs...,
    )
end

function _cuda_run_propagation_matrix_grid!(plan::CUDAPropagationGridPlan)
    start_time = time_ns()
    _assemble_perfect_solids!(
        plan.output,
        plan.perfect_cases_by_region,
        plan.perfect_regions,
        plan.gram,
        plan.mode_kt,
        plan.frequencies,
        plan.onlydiagonal,
    )
    chunks = 0
    padded_cases = 0
    capacity = plan.workspace.capacity
    for region in plan.gpu_regions
        region_cases = plan.gpu_cases_by_region[region]
        for first_index in 1:capacity:length(region_cases)
            last_index = min(first_index + capacity - 1, length(region_cases))
            chunk = @view region_cases[first_index:last_index]
            _run_gpu_chunk!(
                plan.workspace,
                chunk,
                plan.frequencies,
                region,
                plan.air_region[region],
                plan.onlydiagonal,
            )
            _store_chunk!(plan.output, plan.workspace, chunk)
            chunks += 1
            padded_cases += capacity - length(chunk)
        end
    end
    CUDA.synchronize()
    runtime_seconds = (time_ns() - start_time) / 1e9
    device = CUDA.device()
    _LAST_RUN_STATS[] = (
        device=string(CUDA.name(device)),
        capacity=capacity,
        active_gpu_cases=plan.active_gpu_cases,
        perfect_solid_cases=plan.perfect_solid_cases,
        chunks=chunks,
        padded_cases=padded_cases,
        runtime_seconds=runtime_seconds,
        output_bytes=sizeof(eltype(plan.output)) * length(plan.output),
        workspace_device_bytes=_workspace_device_bytes(plan.workspace),
        cuda_pool_used_bytes=CUDA.used_memory(),
        device_free_bytes=CUDA.free_memory(),
        device_total_bytes=CUDA.total_memory(),
    )
    return plan.output
end

function _cuda_calc_propagation_matrix_grid(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes,
    spacing_grid,
    frequencies;
    kwargs...,
)
    plan = _prepare_grid(
        backend,
        boundaries,
        coordinates,
        modes,
        spacing_grid,
        frequencies;
        kwargs...,
    )
    return _cuda_run_propagation_matrix_grid!(plan)
end

function _cuda_calc_propagation_matrices(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes;
    frequency,
    disk_radius,
    onlydiagonal::Bool=false,
    prop=propagator,
)
    grid = _cuda_calc_propagation_matrix_grid(
        backend,
        boundaries,
        coordinates,
        modes,
        [0.0],
        [frequency];
        tilt_x_grid=[0.0],
        tilt_y_grid=[0.0],
        disk_radius=disk_radius,
        onlydiagonal=onlydiagonal,
        prop=prop,
    )
    return copy(@view(grid[:, :, :, 1, 1, 1, 1]))
end

_cuda_last_run_stats(::CUDABackend) = _LAST_RUN_STATS[]

end # module
