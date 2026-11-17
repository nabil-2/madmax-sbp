"""
    dense_propagation_matrices(matrices)

Convert the legacy vector-of-matrices representation to the dense internal
layout `(destination_mode, source_mode, region)`. Dense inputs are returned
without copying after shape validation.
"""
function dense_propagation_matrices(matrices::AbstractVector{<:AbstractMatrix})
    isempty(matrices) && throw(ArgumentError("at least one propagation matrix is required"))
    nrow, ncolumn = size(first(matrices))
    nrow == ncolumn || throw(DimensionMismatch("propagation matrices must be square"))
    all(size(matrix) == (nrow, ncolumn) for matrix in matrices) ||
        throw(DimensionMismatch("all propagation matrices must have the same shape"))
    T = promote_type(map(eltype, matrices)...)
    dense = Array{T}(undef, nrow, ncolumn, length(matrices))
    for region in eachindex(matrices)
        copyto!(@view(dense[:, :, region]), matrices[region])
    end
    return dense
end

function dense_propagation_matrices(matrices::AbstractArray{<:Number,3})
    size(matrices, 1) == size(matrices, 2) ||
        throw(DimensionMismatch("propagation matrices must be square"))
    return matrices
end

"""
    legacy_propagation_matrices(dense; copy_matrices=true)

Create the legacy vector representation at an explicit compatibility boundary.
The optimized implementation never uses this representation internally.
"""
function legacy_propagation_matrices(
    dense::AbstractArray{<:Number,3};
    copy_matrices::Bool=true,
)
    size(dense, 1) == size(dense, 2) ||
        throw(DimensionMismatch("propagation matrices must be square"))
    if copy_matrices
        return [Matrix(@view(dense[:, :, region])) for region in axes(dense, 3)]
    end
    return [@view(dense[:, :, region]) for region in axes(dense, 3)]
end

function _cuda_extension_unavailable()
    throw(ArgumentError(
        "CUDABackend requires CUDA.jl and a functional NVIDIA device. " *
        "Load CUDA before calling the GPU API; BoostFractor never falls back silently to the CPU.",
    ))
end

# Package-extension dispatch hooks.  BoostFractorCUDAExt supplies more-specific
# methods when CUDA is loaded; these fallbacks keep the CPU-only package usable.
_cuda_calc_propagation_matrices(args...; kwargs...) = _cuda_extension_unavailable()
_cuda_calc_propagation_matrix_grid(args...; kwargs...) = _cuda_extension_unavailable()
_cuda_prepare_propagation_matrix_grid(args...; kwargs...) = _cuda_extension_unavailable()
_cuda_run_propagation_matrix_grid!(args...; kwargs...) = _cuda_extension_unavailable()
_cuda_last_run_stats(::AbstractComputeBackend) = _cuda_extension_unavailable()

function calc_propagation_matrices(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes;
    kwargs...,
)
    return _cuda_calc_propagation_matrices(
        backend, boundaries, coordinates, modes; kwargs...,
    )
end

function prepare_propagation_matrix_grid(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes,
    spacing_grid,
    frequencies;
    kwargs...,
)
    return _cuda_prepare_propagation_matrix_grid(
        backend,
        boundaries,
        coordinates,
        modes,
        spacing_grid,
        frequencies;
        kwargs...,
    )
end


run_propagation_matrix_grid!(plan) = _cuda_run_propagation_matrix_grid!(plan)


gpu_last_run_stats() = _cuda_last_run_stats(CUDABackend())


function calc_propagation_matrix_grid(
    backend::CUDABackend,
    boundaries,
    coordinates,
    modes,
    spacing_grid,
    frequencies;
    kwargs...,
)
    return _cuda_calc_propagation_matrix_grid(
        backend,
        boundaries,
        coordinates,
        modes,
        spacing_grid,
        frequencies;
        kwargs...,
    )
end
