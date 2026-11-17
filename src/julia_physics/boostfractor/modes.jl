export ModeBasis

import Adapt

"""
    ModeBasis(modes::Modes)

Dense mode data used by the vectorized CPU and GPU implementations. `fields` has the
fixed layout `(x, y, field_component, mode)`, with the azimuthal index varying fastest
inside each radial-mode block. `kt` uses the same linear mode order.
"""
struct ModeBasis{
    T<:AbstractFloat,
    A<:AbstractArray{Complex{T},4},
    V<:AbstractVector{Complex{T}},
}
    mmax::Int
    lmax::Int
    fields::A
    kt::V
end

function ModeBasis(modes::Modes)
    mmax = modes.M
    lmax = modes.L
    nx = size(modes.mode_patterns, 3)
    ny = size(modes.mode_patterns, 4)
    ncomponent = size(modes.mode_patterns, 5)
    nmode = mmax * (2lmax + 1)

    # Legacy storage is (m, l, x, y, component). Putting (l, m) last before
    # reshaping preserves the legacy linear index `(m-1)*(2L+1) + l+L+1`.
    fields = reshape(
        permutedims(modes.mode_patterns, (3, 4, 5, 2, 1)),
        nx, ny, ncomponent, nmode,
    )
    kt = vec(permutedims(modes.mode_kt, (2, 1)))
    return ModeBasis(mmax, lmax, fields, kt)
end

e_field_dimensions(modes::ModeBasis) = size(modes.fields, 3)

function _mode_field_shape(coords::CoordinateSystem, modes::ModeBasis)
    nx, ny, ncomponent, nmode = size(modes.fields)
    nx == length(coords.X) ||
        throw(DimensionMismatch("mode x dimension does not match the coordinate system"))
    ny == length(coords.Y) ||
        throw(DimensionMismatch("mode y dimension does not match the coordinate system"))
    nmode == modes.mmax * (2modes.lmax + 1) ||
        throw(DimensionMismatch("mode dimension does not match mmax and lmax"))
    length(modes.kt) == nmode ||
        throw(DimensionMismatch("kt length does not match the number of modes"))
    return nx, ny, ncomponent, nmode
end

function _projection_field(pattern, modes::ModeBasis{T}, nx, ny, ncomponent) where {T}
    field = similar(modes.fields, Complex{T}, nx, ny, ncomponent)
    if pattern === nothing
        fill!(field, zero(Complex{T}))
        if ncomponent == 1
            fill!(field, one(Complex{T}))
        elseif ncomponent == 3
            selectdim(field, 3, 2) .= one(Complex{T})
        else
            throw(ArgumentError(
                "a default field is defined only for scalar or three-component modes",
            ))
        end
    else
        if size(pattern) == (nx, ny) && ncomponent == 1
            copyto!(field, reshape(pattern, nx, ny, 1))
        elseif size(pattern) == (nx, ny, ncomponent)
            copyto!(field, pattern)
        else
            throw(DimensionMismatch(
                "field must have size ($nx, $ny, $ncomponent)" *
                (ncomponent == 1 ? " or ($nx, $ny)" : ""),
            ))
        end
    end
    return field
end

"""
    field2modes(pattern, coords, modes::ModeBasis; diskR=0.15)

Project a normalized, aperture-limited field onto a `ModeBasis`. This is the
vectorized equivalent of the legacy method and does not mutate `pattern`.
"""
function field2modes(pattern, coords::CoordinateSystem,
                     modes::ModeBasis{T}; diskR=0.15) where {T}
    nx, ny, ncomponent, nmode = _mode_field_shape(coords, modes)
    field = _projection_field(pattern, modes, nx, ny, ncomponent)

    x = reshape(coords.X, nx, 1)
    y = reshape(coords.Y, 1, ny)
    aperture = @. x^2 + y^2 <= diskR^2
    field .*= reshape(aperture, nx, ny, 1)

    field_norm = sqrt(sum(abs2, field))
    iszero(field_norm) &&
        throw(ArgumentError("the field is zero inside the projection aperture"))
    field ./= field_norm

    mode_matrix = reshape(modes.fields, nx * ny * ncomponent, nmode)
    return adjoint(mode_matrix) * reshape(field, nx * ny * ncomponent)
end

"""
    modes2field(mode_coeffs, coords, modes::ModeBasis)

Reconstruct an `(x, y, field_component)` field with one matrix-vector product.
"""
function modes2field(mode_coeffs, coords::CoordinateSystem,
                     modes::ModeBasis{T}) where {T}
    nx, ny, ncomponent, nmode = _mode_field_shape(coords, modes)
    length(mode_coeffs) == nmode ||
        throw(DimensionMismatch("the coefficient vector must contain $nmode entries"))

    coefficients = similar(modes.kt, Complex{T}, nmode)
    copyto!(coefficients, mode_coeffs)
    mode_matrix = reshape(modes.fields, nx * ny * ncomponent, nmode)
    return reshape(mode_matrix * coefficients, nx, ny, ncomponent)
end

Adapt.@adapt_structure ModeBasis
