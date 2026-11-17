# Shift-free CPU propagation for the backend API.
#
# The legacy propagators in boost_fractor.jl intentionally remain the numerical
# reference.  This file implements the same standard propagator using native FFT
# ordering, reusable buffers, planned in-place transforms, and dense overlap
# matrices.

const _SPEED_OF_LIGHT = 299_792_458.0

"""
    CPUPropagatorWorkspace(field, coordinates; disk_radius, flags=FFTW.ESTIMATE)

Reusable buffers and planned transforms for `propagator_cpu!`.  The first two
dimensions of `field` are interpreted as the spatial dimensions; any remaining
dimensions are independent FFT batches.
"""
mutable struct CPUPropagatorWorkspace{
    T<:AbstractFloat,
    N,
    PF,
    PI,
}
    fields::Array{Complex{T},N}
    kphase::Matrix{Complex{T}}
    xyphase::Matrix{Complex{T}}
    aperture::BitMatrix
    x::Vector{T}
    y::Vector{T}
    kx::Vector{T}
    ky::Vector{T}
    disk_radius::T
    fft_plan::PF
    ifft_plan::PI
end

function CPUPropagatorWorkspace(
    field::AbstractArray{Complex{T},N},
    coordinates;
    disk_radius,
    flags=FFTW.ESTIMATE,
) where {T<:AbstractFloat,N}
    N >= 2 || throw(ArgumentError("a propagated field must have at least two dimensions"))

    nx, ny = size(field, 1), size(field, 2)
    length(coordinates.X) == nx || throw(DimensionMismatch(
        "field x dimension $nx does not match $(length(coordinates.X)) coordinates",
    ))
    length(coordinates.Y) == ny || throw(DimensionMismatch(
        "field y dimension $ny does not match $(length(coordinates.Y)) coordinates",
    ))
    length(coordinates.kX_fft) == nx || throw(DimensionMismatch(
        "native x-wavenumber dimension does not match the field",
    ))
    length(coordinates.kY_fft) == ny || throw(DimensionMismatch(
        "native y-wavenumber dimension does not match the field",
    ))

    radius = T(disk_radius)
    radius > zero(T) || throw(ArgumentError("disk_radius must be positive"))

    fields = Array{Complex{T},N}(undef, size(field))
    copyto!(fields, field)
    kphase = Matrix{Complex{T}}(undef, nx, ny)
    xyphase = Matrix{Complex{T}}(undef, nx, ny)
    aperture = falses(nx, ny)
    x = Vector{T}(coordinates.X)
    y = Vector{T}(coordinates.Y)
    kx = Vector{T}(coordinates.kX_fft)
    ky = Vector{T}(coordinates.kY_fft)
    _fill_aperture!(aperture, x, y, radius)

    fft_plan = FFTW.plan_fft!(fields, (1, 2); flags=flags)
    ifft_plan = FFTW.plan_ifft!(fields, (1, 2); flags=flags)

    return CPUPropagatorWorkspace(
        fields,
        kphase,
        xyphase,
        aperture,
        x,
        y,
        kx,
        ky,
        radius,
        fft_plan,
        ifft_plan,
    )
end

"""
    CPUPropagationWorkspace(coordinates, basis; disk_radius, flags=FFTW.ESTIMATE)

Reusable workspace for dense CPU propagation-matrix construction.  The mode Gram
matrix and materialized mode-basis adjoint are computed once.
"""
mutable struct CPUPropagationWorkspace{
    T<:AbstractFloat,
    W<:CPUPropagatorWorkspace{T,4},
}
    propagator::W
    base_fields::Array{Complex{T},4}
    base_modes_adjoint::Matrix{Complex{T}}
    matching::Matrix{Complex{T}}
    gram::Matrix{Complex{T}}
end

function CPUPropagationWorkspace(
    coordinates,
    basis::ModeBasis{T};
    disk_radius,
    flags=FFTW.ESTIMATE,
) where {T<:AbstractFloat}
    base_fields = Array(basis.fields)
    ndims(base_fields) == 4 || throw(DimensionMismatch(
        "ModeBasis fields must have layout (x, y, component, mode)",
    ))
    nmode = size(base_fields, 4)
    nmode == length(basis.kt) || throw(DimensionMismatch(
        "ModeBasis has $nmode field columns but $(length(basis.kt)) transverse wavenumbers",
    ))

    propagator_workspace = CPUPropagatorWorkspace(
        base_fields,
        coordinates;
        disk_radius=disk_radius,
        flags=flags,
    )
    base_flat = reshape(base_fields, :, nmode)
    base_modes_adjoint = Matrix(adjoint(base_flat))
    matching = Matrix{Complex{T}}(undef, nmode, nmode)
    gram = Matrix{Complex{T}}(undef, nmode, nmode)
    mul!(gram, base_modes_adjoint, base_flat)

    return CPUPropagationWorkspace(
        propagator_workspace,
        base_fields,
        base_modes_adjoint,
        matching,
        gram,
    )
end

function CPUPropagationWorkspace(coordinates, modes::Modes; kwargs...)
    return CPUPropagationWorkspace(coordinates, ModeBasis(modes); kwargs...)
end

@inline function _negative_zero_permittivity(eps, ::Type{T}) where {T<:AbstractFloat}
    value = Complex{T}(eps)
    if iszero(imag(value))
        return Complex{T}(real(value), -zero(T))
    end
    return value
end

@inline function _local_boundary_permittivity(eps, ::Type{T}) where {T<:AbstractFloat}
    value = Complex{T}(eps)
    if isnan(real(value)) || isnan(imag(value))
        value = Complex{T}(T(1e30), -zero(T))
    end
    return _negative_zero_permittivity(value, T)
end

@inline _is_air_permittivity(eps) = real(eps) == one(real(eps))

function _fill_aperture!(
    aperture::AbstractMatrix{Bool},
    x::AbstractVector{T},
    y::AbstractVector{T},
    disk_radius::T,
) where {T<:AbstractFloat}
    radius_squared = disk_radius * disk_radius
    @inbounds for j in eachindex(y), i in eachindex(x)
        # This strict predicate deliberately matches the preserved propagator.
        aperture[i, j] = abs(x[i] * x[i] + y[j] * y[j]) < radius_squared
    end
    return aperture
end

function _set_disk_radius!(workspace::CPUPropagatorWorkspace{T}, disk_radius) where {T}
    radius = T(disk_radius)
    radius > zero(T) || throw(ArgumentError("disk_radius must be positive"))
    if radius != workspace.disk_radius
        _fill_aperture!(workspace.aperture, workspace.x, workspace.y, radius)
        workspace.disk_radius = radius
    end
    return workspace
end

function _check_surface(workspace::CPUPropagatorWorkspace, surface)
    expected = (length(workspace.x), length(workspace.y))
    size(surface) == expected || throw(DimensionMismatch(
        "surface has size $(size(surface)); expected $expected",
    ))
    return nothing
end

function _fill_momentum_phase!(
    workspace::CPUPropagatorWorkspace{T},
    k0_squared::Complex{T},
    dz::T,
) where {T}
    minus_i = Complex{T}(zero(T), -one(T))
    @inbounds for j in eachindex(workspace.ky), i in eachindex(workspace.kx)
        kz = sqrt(k0_squared - workspace.kx[i]^2 - workspace.ky[j]^2)
        workspace.kphase[i, j] = exp(minus_i * kz * dz)
    end
    return workspace.kphase
end

function _fill_position_phase!(
    workspace::CPUPropagatorWorkspace{T},
    k0::Complex{T},
    tilt_x::T,
    tilt_y::T,
    surface,
) where {T}
    _check_surface(workspace, surface)
    minus_i_k0 = Complex{T}(zero(T), -one(T)) * k0
    @inbounds for j in eachindex(workspace.y), i in eachindex(workspace.x)
        workspace.xyphase[i, j] =
            exp(minus_i_k0 * tilt_x * workspace.x[i]) *
            exp(minus_i_k0 * tilt_y * workspace.y[j]) *
            exp(minus_i_k0 * surface[i, j])
    end
    return workspace.xyphase
end

@inline function _spatial_broadcast_shape(fields)
    return (size(fields, 1), size(fields, 2), ntuple(_ -> 1, ndims(fields) - 2)...)
end

function _apply_spatial_factor!(fields, factor)
    fields .*= reshape(factor, _spatial_broadcast_shape(fields))
    return fields
end

function _run_standard_propagator!(
    workspace::CPUPropagatorWorkspace{T},
    source,
    dz,
    eps,
    tilt_x,
    tilt_y,
    surface,
    lambda,
    surface_is_zero::Bool,
) where {T}
    size(source) == size(workspace.fields) || throw(DimensionMismatch(
        "source has size $(size(source)); workspace expects $(size(workspace.fields))",
    ))
    _check_surface(workspace, surface)
    copyto!(workspace.fields, source)

    epsilon = _negative_zero_permittivity(eps, T)
    distance = T(dz)
    wavelength_value = T(lambda)
    wavelength_value > zero(T) || throw(ArgumentError("wavelength must be positive"))
    tx = T(tilt_x)
    ty = T(tilt_y)
    k0 = T(2pi) / wavelength_value * sqrt(epsilon)

    _apply_spatial_factor!(workspace.fields, workspace.aperture)
    mul!(workspace.fields, workspace.fft_plan, workspace.fields)
    _fill_momentum_phase!(workspace, k0 * k0, distance)
    _apply_spatial_factor!(workspace.fields, workspace.kphase)
    mul!(workspace.fields, workspace.ifft_plan, workspace.fields)

    # Multiplication by a unit phase is exact, so the common perfectly aligned
    # case can avoid constructing a position-space phase altogether.
    if !iszero(tx) || !iszero(ty) || !surface_is_zero
        _fill_position_phase!(workspace, k0, tx, ty, surface)
        _apply_spatial_factor!(workspace.fields, workspace.xyphase)
    end

    return workspace.fields
end

"""
    propagator_cpu!(field, dz, disk_radius, eps, tilt_x, tilt_y, surface,
                    lambda, coordinates[, workspace])

Shift-free, planned CPU implementation of the standard legacy propagator.  `field`
is updated in place.  Pass a `CPUPropagatorWorkspace` to reuse FFT plans and buffers.
"""
function propagator_cpu!(
    field::AbstractArray{Complex{T},N},
    dz,
    disk_radius,
    eps,
    tilt_x,
    tilt_y,
    surface,
    lambda,
    coordinates,
    workspace::CPUPropagatorWorkspace{T,N},
) where {T<:AbstractFloat,N}
    _set_disk_radius!(workspace, disk_radius)
    result = _run_standard_propagator!(
        workspace,
        field,
        dz,
        eps,
        tilt_x,
        tilt_y,
        surface,
        lambda,
        all(iszero, surface),
    )
    copyto!(field, result)
    return field
end

function propagator_cpu!(
    field::AbstractArray{Complex{T},N},
    dz,
    disk_radius,
    eps,
    tilt_x,
    tilt_y,
    surface,
    lambda,
    coordinates,
) where {T<:AbstractFloat,N}
    workspace = CPUPropagatorWorkspace(field, coordinates; disk_radius=disk_radius)
    return propagator_cpu!(
        field,
        dz,
        disk_radius,
        eps,
        tilt_x,
        tilt_y,
        surface,
        lambda,
        coordinates,
        workspace,
    )
end

# A spelling useful to callers that think of the operation as propagation rather
# than as a particular propagator implementation.
propagate_cpu!(args...; kwargs...) = propagator_cpu!(args...; kwargs...)

function _zero_offdiagonal!(matrix::AbstractMatrix)
    @inbounds for j in axes(matrix, 2), i in axes(matrix, 1)
        i == j || (matrix[i, j] = zero(eltype(matrix)))
    end
    return matrix
end

@inline function _perfect_solid(tilt_x, tilt_y, surface_is_zero::Bool)
    return iszero(tilt_x) && iszero(tilt_y) && surface_is_zero
end

function _project_propagated_fields!(workspace::CPUPropagationWorkspace)
    nmode = size(workspace.base_fields, 4)
    propagated_flat = reshape(workspace.propagator.fields, :, nmode)
    mul!(workspace.matching, workspace.base_modes_adjoint, propagated_flat)
    return workspace.matching
end

function _apply_solid_axial_phase!(
    matrix::AbstractMatrix{Complex{T}},
    kt,
    k0::Complex{T},
    dz::T,
) where {T}
    minus_i = Complex{T}(zero(T), -one(T))
    @inbounds for i in axes(matrix, 1)
        phase = exp(minus_i * sqrt(k0 * k0 - kt[i]^2) * dz)
        for j in axes(matrix, 2)
            matrix[i, j] *= phase
        end
    end
    return matrix
end

"""
    propagation_matrix_cpu!(output, workspace, basis, dz, eps, tilt_x,
                            tilt_y, surface, frequency; onlydiagonal=false)

Construct one dense mode-mixing matrix using the native-order CPU backend.
"""
function propagation_matrix_cpu!(
    output::AbstractMatrix{Complex{T}},
    workspace::CPUPropagationWorkspace{T},
    basis::ModeBasis{T},
    dz,
    eps,
    tilt_x,
    tilt_y,
    surface,
    frequency;
    onlydiagonal::Bool=false,
    surface_is_zero=nothing,
) where {T<:AbstractFloat}
    nmode = size(workspace.base_fields, 4)
    size(basis.fields) == size(workspace.base_fields) || throw(DimensionMismatch(
        "the ModeBasis does not match this propagation workspace",
    ))
    length(basis.kt) == nmode || throw(DimensionMismatch(
        "ModeBasis transverse wavenumbers do not match its mode count",
    ))
    size(output) == (nmode, nmode) || throw(DimensionMismatch(
        "output has size $(size(output)); expected ($nmode, $nmode)",
    ))
    _check_surface(workspace.propagator, surface)
    zero_surface = surface_is_zero === nothing ? all(iszero, surface) : Bool(surface_is_zero)

    frequency_value = T(frequency)
    frequency_value > zero(T) || throw(ArgumentError("frequency must be positive"))
    wavelength_value = T(_SPEED_OF_LIGHT) / frequency_value
    epsilon = _local_boundary_permittivity(eps, T)
    distance = T(dz)
    tx = T(tilt_x)
    ty = T(tilt_y)
    k0 = T(2pi) / wavelength_value * sqrt(epsilon)

    if _is_air_permittivity(epsilon)
        _run_standard_propagator!(
            workspace.propagator,
            workspace.base_fields,
            distance,
            epsilon,
            tx,
            ty,
            surface,
            wavelength_value,
            zero_surface,
        )
        _project_propagated_fields!(workspace)
    elseif _perfect_solid(tx, ty, zero_surface)
        copyto!(workspace.matching, workspace.gram)
        _apply_solid_axial_phase!(workspace.matching, basis.kt, k0, distance)
    else
        copyto!(workspace.propagator.fields, workspace.base_fields)
        _fill_position_phase!(workspace.propagator, k0, tx, ty, surface)
        _apply_spatial_factor!(workspace.propagator.fields, workspace.propagator.xyphase)
        _project_propagated_fields!(workspace)
        _apply_solid_axial_phase!(workspace.matching, basis.kt, k0, distance)
    end

    onlydiagonal && _zero_offdiagonal!(workspace.matching)
    copyto!(output, workspace.matching)
    return output
end

@inline _as_mode_basis(basis::ModeBasis) = basis
@inline _as_mode_basis(modes::Modes) = ModeBasis(modes)

function _require_standard_propagator(prop)
    prop === propagator || throw(ArgumentError(
        "the optimized CPU/CUDA backends implement only the standard propagator; custom propagators are unsupported",
    ))
    return nothing
end

function _validate_boundary_arrays(boundaries, coordinates)
    nregion = length(boundaries.eps)
    length(boundaries.distance) == nregion || throw(DimensionMismatch(
        "distance and permittivity arrays must have the same length",
    ))
    length(boundaries.relative_tilt_x) == nregion || throw(DimensionMismatch(
        "relative_tilt_x and permittivity arrays must have the same length",
    ))
    length(boundaries.relative_tilt_y) == nregion || throw(DimensionMismatch(
        "relative_tilt_y and permittivity arrays must have the same length",
    ))
    size(boundaries.relative_surfaces) ==
        (nregion, length(coordinates.X), length(coordinates.Y)) ||
        throw(DimensionMismatch(
            "relative_surfaces must have layout (region, x, y)",
        ))
    return nregion
end

function _zero_surface_regions(boundaries, nregion)
    result = falses(nregion)
    @inbounds for region in 1:nregion
        result[region] = all(iszero, view(boundaries.relative_surfaces, region, :, :))
    end
    return result
end

"""
    calc_propagation_matrices(CPUBackend(), boundaries, coordinates, modes;
                              frequency, disk_radius, onlydiagonal=false)

Return a dense `(mode, mode, region)` array from the shift-free CPU backend.
The legacy no-backend method remains untouched and continues to return a vector of
matrices.
"""
function calc_propagation_matrices(
    ::CPUBackend,
    boundaries,
    coordinates,
    modes;
    frequency,
    disk_radius,
    onlydiagonal::Bool=false,
    prop=propagator,
)
    _require_standard_propagator(prop)
    basis = _as_mode_basis(modes)
    nregion = _validate_boundary_arrays(boundaries, coordinates)
    workspace = CPUPropagationWorkspace(
        coordinates,
        basis;
        disk_radius=disk_radius,
    )
    T = typeof(real(zero(eltype(basis.fields))))
    nmode = size(basis.fields, 4)
    result = Array{Complex{T}}(undef, nmode, nmode, nregion)
    zero_surface = _zero_surface_regions(boundaries, nregion)

    @inbounds for region in 1:nregion
        propagation_matrix_cpu!(
            view(result, :, :, region),
            workspace,
            basis,
            boundaries.distance[region],
            boundaries.eps[region],
            boundaries.relative_tilt_x[region],
            boundaries.relative_tilt_y[region],
            view(boundaries.relative_surfaces, region, :, :),
            frequency;
            onlydiagonal=onlydiagonal,
            surface_is_zero=zero_surface[region],
        )
    end
    return result
end

function _nonempty_grid(values, name)
    isempty(values) && throw(ArgumentError("$name must not be empty"))
    return values
end

"""
    _enumerate_propagation_cases(boundaries, coordinates, spacing_grid,
                                 frequencies, tilt_x_grid, tilt_y_grid)

Enumerate cases in deterministic region/frequency/spacing/tilt-x/tilt-y order.
Spacing and tilt sweep offsets apply to even-indexed air-gap regions, matching the
historical Transformer optimization utility.
"""
function _enumerate_propagation_cases(
    boundaries,
    coordinates,
    spacing_grid,
    frequencies,
    tilt_x_grid,
    tilt_y_grid,
)
    nregion = _validate_boundary_arrays(boundaries, coordinates)
    _nonempty_grid(spacing_grid, "spacing_grid")
    _nonempty_grid(frequencies, "frequencies")
    _nonempty_grid(tilt_x_grid, "tilt_x_grid")
    _nonempty_grid(tilt_y_grid, "tilt_y_grid")
    T = eltype(coordinates.X)

    for frequency in frequencies
        T(frequency) > zero(T) || throw(ArgumentError("frequencies must be positive"))
    end

    ncase = nregion * length(frequencies) * length(spacing_grid) *
            length(tilt_x_grid) * length(tilt_y_grid)
    cases = Vector{PropagationCase{T}}()
    sizehint!(cases, ncase)

    for region in 1:nregion
        swept_gap = iseven(region)
        epsilon = _local_boundary_permittivity(boundaries.eps[region], T)
        for frequency_index in eachindex(frequencies)
            for spacing_index in eachindex(spacing_grid)
                spacing_offset = swept_gap ? T(spacing_grid[spacing_index]) : zero(T)
                dz = T(boundaries.distance[region]) + spacing_offset
                for tilt_x_index in eachindex(tilt_x_grid)
                    tilt_x_offset = swept_gap ? T(tilt_x_grid[tilt_x_index]) : zero(T)
                    tx = T(boundaries.relative_tilt_x[region]) + tilt_x_offset
                    for tilt_y_index in eachindex(tilt_y_grid)
                        tilt_y_offset = swept_gap ? T(tilt_y_grid[tilt_y_index]) : zero(T)
                        ty = T(boundaries.relative_tilt_y[region]) + tilt_y_offset
                        push!(cases, PropagationCase{T}(
                            region,
                            frequency_index,
                            spacing_index,
                            tilt_x_index,
                            tilt_y_index,
                            dz,
                            epsilon,
                            tx,
                            ty,
                        ))
                    end
                end
            end
        end
    end
    return cases
end

"""
    calc_propagation_matrix_grid(CPUBackend(), boundaries, coordinates, modes,
                                 spacing_grid, frequencies; ...)

Return the dense grid with layout
`(mode, mode, region, frequency, spacing, tilt_x, tilt_y)`.
"""
function calc_propagation_matrix_grid(
    ::CPUBackend,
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
)
    _require_standard_propagator(prop)
    basis = _as_mode_basis(modes)
    cases = _enumerate_propagation_cases(
        boundaries,
        coordinates,
        spacing_grid,
        frequencies,
        tilt_x_grid,
        tilt_y_grid,
    )
    workspace = CPUPropagationWorkspace(
        coordinates,
        basis;
        disk_radius=disk_radius,
    )
    T = typeof(real(zero(eltype(basis.fields))))
    nmode = size(basis.fields, 4)
    nregion = length(boundaries.eps)
    result = Array{Complex{T}}(
        undef,
        nmode,
        nmode,
        nregion,
        length(frequencies),
        length(spacing_grid),
        length(tilt_x_grid),
        length(tilt_y_grid),
    )
    zero_surface = _zero_surface_regions(boundaries, nregion)

    for case in cases
        propagation_matrix_cpu!(
            view(
                result,
                :,
                :,
                case.region,
                case.frequency_index,
                case.spacing_index,
                case.tilt_x_index,
                case.tilt_y_index,
            ),
            workspace,
            basis,
            case.dz,
            case.eps,
            case.tilt_x,
            case.tilt_y,
            view(boundaries.relative_surfaces, case.region, :, :),
            frequencies[case.frequency_index];
            onlydiagonal=onlydiagonal,
            surface_is_zero=zero_surface[case.region],
        )
    end
    return result
end
