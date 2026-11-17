"""
Reusable host workspace for the dense Transformer implementation.

The legacy Transformer is intentionally left in `boost_fractor_transformer.jl`.
This workspace belongs exclusively to the new, non-mutating dense-array path.
"""
mutable struct TransformerWorkspace{T<:AbstractFloat}
    transmission::Matrix{Complex{T}}
    scratch::Matrix{Complex{T}}
    axion_beam::Vector{Complex{T}}
    identity_modes::Matrix{Complex{T}}
end

function TransformerWorkspace(::Type{T}, nmode::Integer) where {T<:AbstractFloat}
    nmode > 0 || throw(ArgumentError("nmode must be positive"))
    identity_modes = Matrix{Complex{T}}(I, nmode, nmode)
    return TransformerWorkspace(
        zeros(Complex{T}, 2nmode, 2nmode),
        zeros(Complex{T}, 2nmode, 2nmode),
        zeros(Complex{T}, nmode),
        identity_modes,
    )
end

TransformerWorkspace(nmode::Integer) = TransformerWorkspace(Float64, nmode)

@inline function _mirror_safe_eps(e::Complex{T}) where {T<:AbstractFloat}
    return isnan(e) ? Complex{T}(T(1e30), zero(T)) : e
end

@inline function _mirror_safe_eps(e::Number, ::Type{T}) where {T<:AbstractFloat}
    z = Complex{T}(e)
    return _mirror_safe_eps(z)
end

function _local_permittivities(bdry::SetupBoundaries, ::Type{T}) where {T<:AbstractFloat}
    return [_mirror_safe_eps(e, T) for e in bdry.eps]
end

function _reset!(workspace::TransformerWorkspace{T}) where {T}
    fill!(workspace.transmission, zero(Complex{T}))
    fill!(workspace.scratch, zero(Complex{T}))
    fill!(workspace.axion_beam, zero(Complex{T}))
    nmode = size(workspace.identity_modes, 1)
    copyto!(@view(workspace.transmission[1:nmode, 1:nmode]), workspace.identity_modes)
    copyto!(@view(workspace.transmission[nmode+1:2nmode, nmode+1:2nmode]), workspace.identity_modes)
    return workspace
end

"""
    apply_boundary_step!(transmission, n_left, n_right, propagation, scratch)

Right-multiply a running transfer matrix by one interface and propagation step.
The backward block is applied with a factorization-backed right division; no
explicit matrix inverse is formed.
"""
function apply_boundary_step!(
    transmission::AbstractMatrix{Complex{T}},
    n_left,
    n_right,
    propagation::AbstractMatrix,
    scratch::AbstractMatrix{Complex{T}},
) where {T<:AbstractFloat}
    nmode = size(propagation, 1)
    size(propagation, 2) == nmode || throw(DimensionMismatch("propagation matrix must be square"))
    size(transmission) == (2nmode, 2nmode) ||
        throw(DimensionMismatch("transmission workspace has the wrong size"))
    size(scratch) == size(transmission) ||
        throw(DimensionMismatch("scratch workspace has the wrong size"))

    a = (n_right + n_left) / (2n_right)
    b = (n_right - n_left) / (2n_right)
    left = @view transmission[:, 1:nmode]
    right = @view transmission[:, nmode+1:2nmode]
    scratch_left = @view scratch[:, 1:nmode]
    scratch_right = @view scratch[:, nmode+1:2nmode]

    @. scratch_left = a * left + b * right
    @. scratch_right = b * left + a * right

    mul!(left, scratch_left, propagation)
    # X / P is X * P^-1, but Julia performs it through a factorization/solve.
    right .= scratch_right / propagation
    return transmission
end

function _propagation_at(propagation_matrices::AbstractArray, region::Integer)
    ndims(propagation_matrices) == 3 ||
        throw(DimensionMismatch("dense propagation matrices must have layout (mode, mode, region)"))
    return @view propagation_matrices[:, :, region]
end

function _validate_dense_propagation(
    propagation_matrices::AbstractArray{<:Number,3},
    nmode::Integer,
    nregion::Integer,
)
    size(propagation_matrices) == (nmode, nmode, nregion) ||
        throw(DimensionMismatch(
            "expected propagation layout ($nmode, $nmode, $nregion), got $(size(propagation_matrices))",
        ))
    return propagation_matrices
end

function _default_mode_field(coords::CoordinateSystem, basis::ModeBasis{T}) where {T}
    ncomponent = size(basis.fields, 3)
    if ncomponent == 1
        return ones(Complex{T}, length(coords.X), length(coords.Y), 1)
    elseif ncomponent == 3
        field = zeros(Complex{T}, length(coords.X), length(coords.Y), 3)
        @views field[:, :, 2] .= one(T)
        return field
    end
    throw(ArgumentError("automatic emission is defined only for one- or three-component fields"))
end

function _mode_coefficients(
    coords::CoordinateSystem,
    basis::ModeBasis{T};
    field=nothing,
    velocity_x::Real=0,
    disk_radius::Real=0.15,
    frequency::Real=20e9,
) where {T<:AbstractFloat}
    source = field === nothing ? _default_mode_field(coords, basis) : Complex{T}.(field)
    size(source) == size(basis.fields)[1:3] ||
        throw(DimensionMismatch("source field must have layout (x, y, component)"))
    source = copy(source) # neither the caller nor the setup objects are mutated

    if !iszero(velocity_x)
        k0 = T(2pi * frequency / 299792458.0)
        @views source .*= reshape(
            # Preserve the legacy convention, whose explicit `-velocity_x`
            # inside a leading negative phase gives a positive exponent.
            exp.(Complex{T}(0, 1) .* k0 .* T(velocity_x) .* T.(coords.X)),
            length(coords.X), 1, 1,
        )
    end

    aperture = [x^2 + y^2 <= disk_radius^2 for x in coords.X, y in coords.Y]
    source .*= reshape(aperture, size(aperture)..., 1)
    source_norm = sqrt(sum(abs2, source))
    iszero(source_norm) && throw(ArgumentError("emission field has zero norm inside the aperture"))
    source ./= source_norm

    mode_matrix = reshape(basis.fields, :, size(basis.fields, 4))
    return adjoint(mode_matrix) * vec(source)
end

function _accumulate_axion!(
    workspace::TransformerWorkspace{T},
    initial::AbstractVector,
    n_left,
    n_right,
) where {T}
    nmode = length(workspace.axion_beam)
    factor = Complex{T}(axion_S_factor(n_right, n_left))
    bottom_left = @view workspace.transmission[nmode+1:2nmode, 1:nmode]
    bottom_right = @view workspace.transmission[nmode+1:2nmode, nmode+1:2nmode]
    mul!(workspace.axion_beam, bottom_left, initial, factor, one(Complex{T}))
    mul!(workspace.axion_beam, bottom_right, initial, factor, one(Complex{T}))
    return workspace.axion_beam
end

function _transformer_dense!(
    workspace::TransformerWorkspace{T},
    bdry::SetupBoundaries,
    basis::ModeBasis,
    propagation_matrices::AbstractArray{<:Number,3};
    initial::AbstractVector,
    reflect=nothing,
) where {T<:AbstractFloat}
    nmode = size(basis.fields, 4)
    length(initial) == nmode || throw(DimensionMismatch("initial mode vector has the wrong length"))
    nregions = length(bdry.eps)
    _validate_dense_propagation(propagation_matrices, nmode, nregions)
    eps_local = _local_permittivities(bdry, T)
    _reset!(workspace)

    idx_reg(s) = nregions - s + 1
    for s in (nregions-1):-1:1
        region = idx_reg(s)
        n_left = sqrt(eps_local[region])
        n_right = sqrt(eps_local[idx_reg(s + 1)])
        _accumulate_axion!(workspace, initial, n_left, n_right)
        apply_boundary_step!(
            workspace.transmission,
            n_left,
            n_right,
            _propagation_at(propagation_matrices, region),
            workspace.scratch,
        )
    end

    bottom_right = @view workspace.transmission[nmode+1:2nmode, nmode+1:2nmode]
    boost = -(bottom_right \ workspace.axion_beam)
    reflect === nothing && return boost
    length(reflect) == nmode || throw(DimensionMismatch("reflection input has the wrong length"))
    bottom_left = @view workspace.transmission[nmode+1:2nmode, 1:nmode]
    reflected = -(bottom_right \ (bottom_left * reflect))
    return boost, reflected
end

"""
    transformer(boundaries, coordinates, basis::ModeBasis; frequency,
                propagation_matrices, ...)

New dense, non-mutating Transformer entry point.  The positional `ModeBasis`
keeps it distinct from the preserved legacy `transformer(::Modes; f=...)` API.
"""
function transformer(
    bdry::SetupBoundaries,
    coords::CoordinateSystem,
    basis::ModeBasis{T};
    frequency::Real,
    propagation_matrices=nothing,
    velocity_x::Real=0,
    disk_radius::Real=0.15,
    emit=nothing,
    reflect=nothing,
    workspace::Union{Nothing,TransformerWorkspace{T}}=nothing,
) where {T<:AbstractFloat}
    matrices = propagation_matrices
    if matrices === nothing
        matrices = calc_propagation_matrices(
            CPUBackend(), bdry, coords, basis;
            frequency=frequency, disk_radius=disk_radius,
        )
    end
    matrices isa AbstractVector && (matrices = dense_propagation_matrices(matrices))
    initial = emit === nothing ?
        _mode_coefficients(
            coords, basis;
            velocity_x=velocity_x,
            disk_radius=disk_radius,
            frequency=frequency,
        ) : Complex{T}.(emit)
    local_workspace = workspace === nothing ? TransformerWorkspace(T, size(basis.fields, 4)) : workspace
    return _transformer_dense!(
        local_workspace, bdry, basis, matrices;
        initial=initial, reflect=reflect,
    )
end

function _grid_frequency_view(grid::AbstractArray, frequency_index, spacing_index, tilt_x_index, tilt_y_index)
    ndims(grid) == 7 || throw(DimensionMismatch(
        "propagation grid must have layout (mode, mode, region, frequency, spacing, tilt_x, tilt_y)",
    ))
    return @view grid[:, :, :, frequency_index, spacing_index, tilt_x_index, tilt_y_index]
end

"""
    transformer_sweep(boundaries, coordinates, modes, frequencies,
                      propagation_matrix_grid; ...)

Run the small transfer solves on the CPU after dense propagation matrices have
been generated.  Frequencies are threaded; each Julia thread owns a workspace.
The result layout is `(mode, frequency)` (or a pair of such matrices when a
reflection input is supplied).
"""
function transformer_sweep(
    bdry::SetupBoundaries,
    coords::CoordinateSystem,
    modes,
    frequencies::AbstractVector,
    propagation_matrix_grid::AbstractArray;
    spacing_index::Integer=1,
    tilt_x_index::Integer=1,
    tilt_y_index::Integer=1,
    velocity_x::Real=0,
    disk_radius::Real=0.15,
    emit=nothing,
    reflect=nothing,
    threaded::Bool=true,
)
    basis = modes isa ModeBasis ? modes : ModeBasis(modes)
    T = typeof(real(zero(eltype(basis.fields))))
    nmode = size(basis.fields, 4)
    nfrequency = length(frequencies)
    size(propagation_matrix_grid, 1) == nmode || throw(DimensionMismatch("grid mode dimension mismatch"))
    size(propagation_matrix_grid, 2) == nmode || throw(DimensionMismatch("grid mode dimension mismatch"))
    size(propagation_matrix_grid, 3) == length(bdry.eps) || throw(DimensionMismatch("grid region dimension mismatch"))
    size(propagation_matrix_grid, 4) == nfrequency || throw(DimensionMismatch("grid frequency dimension mismatch"))

    boosts = Matrix{Complex{T}}(undef, nmode, nfrequency)
    reflections = reflect === nothing ? nothing : similar(boosts)
    # Julia thread IDs span all configured pools and are not guaranteed to be
    # dense in `1:Threads.nthreads()` for the default pool. Size direct-indexed
    # storage by the documented global upper bound instead.
    workspaces = [TransformerWorkspace(T, nmode) for _ in 1:Threads.maxthreadid()]
    old_blas_threads = BLAS.get_num_threads()
    use_threads = threaded && Threads.nthreads() > 1 && nfrequency > 1
    use_threads && BLAS.set_num_threads(1)

    solve_frequency = function (frequency_index)
        frequency = frequencies[frequency_index]
        local_emit = if emit === nothing
            _mode_coefficients(
                coords, basis;
                velocity_x=velocity_x,
                disk_radius=disk_radius,
                frequency=frequency,
            )
        elseif emit isa AbstractMatrix
            @view emit[:, frequency_index]
        else
            emit
        end
        local_reflect = if reflect isa AbstractMatrix
            @view reflect[:, frequency_index]
        else
            reflect
        end
        matrices = _grid_frequency_view(
            propagation_matrix_grid,
            frequency_index,
            spacing_index,
            tilt_x_index,
            tilt_y_index,
        )
        result = _transformer_dense!(
            workspaces[Threads.threadid()], bdry, basis, matrices;
            initial=local_emit, reflect=local_reflect,
        )
        if local_reflect === nothing
            @views boosts[:, frequency_index] .= result
        else
            @views boosts[:, frequency_index] .= result[1]
            @views reflections[:, frequency_index] .= result[2]
        end
        return nothing
    end

    try
        if use_threads
            Threads.@threads for frequency_index in eachindex(frequencies)
                solve_frequency(frequency_index)
            end
        else
            for frequency_index in eachindex(frequencies)
                solve_frequency(frequency_index)
            end
        end
    finally
        use_threads && BLAS.set_num_threads(old_blas_threads)
    end
    return reflections === nothing ? boosts : (boosts, reflections)
end

"""
Trace a dense-API solution through all regions without relying on the legacy
call-order mutation of `bdry.eps`. The returned layout is
`(region, direction, mode)`, with direction 1 forward and direction 2 backward.
This fixes the preserved routine's historical column-major slice assignment for
multi-mode traces while leaving that legacy method untouched.
"""
function transformer_trace_back(
    reflected_beam,
    input_beam,
    bdry::SetupBoundaries,
    coords::CoordinateSystem,
    basis::ModeBasis{T};
    frequency::Real,
    propagation_matrices=nothing,
    includes_axion::Bool=false,
    velocity_x::Real=0,
    disk_radius::Real=0.15,
    emit=nothing,
) where {T<:AbstractFloat}
    matrices = propagation_matrices === nothing ?
        calc_propagation_matrices(
            CPUBackend(), bdry, coords, basis;
            frequency=frequency, disk_radius=disk_radius,
        ) : propagation_matrices
    matrices isa AbstractVector && (matrices = dense_propagation_matrices(matrices))
    nmode = size(basis.fields, 4)
    nregions = length(bdry.eps)
    _validate_dense_propagation(matrices, nmode, nregions)
    eps_local = _local_permittivities(bdry, T)
    initial = emit === nothing ?
        _mode_coefficients(
            coords, basis;
            velocity_x=velocity_x,
            disk_radius=disk_radius,
            frequency=frequency,
        ) : Complex{T}.(emit)

    current = vcat(Complex{T}.(input_beam), Complex{T}.(reflected_beam))
    length(current) == 2nmode || throw(DimensionMismatch("beam vectors have the wrong length"))
    fields_regions = zeros(Complex{T}, nregions, 2, nmode)
    idx_reg(s) = nregions - s + 1
    @views fields_regions[idx_reg(1), 1, :] .= current[1:nmode]
    @views fields_regions[idx_reg(1), 2, :] .= current[nmode+1:2nmode]

    for s in 1:nregions-1
        region = idx_reg(s)
        propagation = _propagation_at(matrices, region)
        propagated_forward = propagation * @view(current[1:nmode])
        propagated_backward = propagation \ @view(current[nmode+1:2nmode])
        n_left = sqrt(eps_local[region])
        n_right = sqrt(eps_local[idx_reg(s + 1)])
        a = (n_right + n_left) / (2n_right)
        b = (n_right - n_left) / (2n_right)
        @views current[1:nmode] .= a .* propagated_forward .+ b .* propagated_backward
        @views current[nmode+1:2nmode] .= b .* propagated_forward .+ a .* propagated_backward
        if includes_axion
            contribution = axion_S_factor(n_right, n_left) .* initial
            @views current[1:nmode] .+= contribution
            @views current[nmode+1:2nmode] .+= contribution
        end
        @views fields_regions[idx_reg(s + 1), 1, :] .= current[1:nmode]
        @views fields_regions[idx_reg(s + 1), 2, :] .= current[nmode+1:2nmode]
    end
    return fields_regions
end
