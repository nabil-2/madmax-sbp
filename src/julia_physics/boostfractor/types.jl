export AbstractComputeBackend, CPUBackend, CUDABackend

import Adapt

"""Abstract dispatch point for propagation-matrix compute backends."""
abstract type AbstractComputeBackend end

"""Select the native-order CPU propagation pipeline."""
struct CPUBackend <: AbstractComputeBackend end

"""
    CUDABackend([device=0])

Select a zero-based CUDA device. CUDA execution is supplied by the optional package
extension; constructing this value does not load CUDA or silently fall back to the CPU.
"""
struct CUDABackend <: AbstractComputeBackend
    device::Int
end

CUDABackend() = CUDABackend(0)

"""Scalar description of one region/frequency/geometry propagation case."""
struct PropagationCase{T<:AbstractFloat}
    region::Int
    frequency_index::Int
    spacing_index::Int
    tilt_x_index::Int
    tilt_y_index::Int
    dz::T
    eps::Complex{T}
    tilt_x::T
    tilt_y::T
end

# Coordinate arrays can be moved as one object by optional array backends. Scalar
# spacings remain host scalars, as required by Adapt's normal structure traversal.
Adapt.@adapt_structure CoordinateSystem
