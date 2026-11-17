"""Evaluate MADBead fields from a supplied parameter dictionary for plotting.

This evaluator reads no measurement or reference files. Both spider and
full-reference plots supply their own independently obtained parameters.

The input parameters are central values from ``p_final_ν`` (or one saved Monte
Carlo draw), not a new fit. ``E_0`` scales a transverse field integral, so field
outputs have units V m and the longitudinal integral has units V m².

This preserves MADBead/field_1D_fit.jl's conjugated backward phase inside lossy
dielectrics for reproducibility. The 1D fitting backend now uses that original
Julia implementation directly. This plotting helper reports the longitudinal
integral multiplied by -i; its magnitude is unchanged. A model at mean parameters must not
replace the archive's Monte Carlo-derived boost or uncertainty.
"""

from collections.abc import Mapping

import numpy as np

from .fit_1D import ModelFields
from .julia_physics import request


def _number(parameters, key, *, positive=False, nonnegative=False):
    value = float(parameters[key])
    if (
        not np.isfinite(value)
        or (positive and value <= 0)
        or (nonnegative and value < 0)
    ):
        raise ValueError(f"Invalid saved full-bead parameter {key!r}: {value}.")
    return value


def _geometry(parameters):
    number = _number(parameters, "n_disk", nonnegative=True)
    count = int(number)
    if count != number:
        raise ValueError("n_disk must be a nonnegative integer.")
    gaps = np.array(
        [_number(parameters, f"d_v_{i}", positive=True) for i in range(1, count + 1)]
    )
    thickness = np.array(
        [_number(parameters, f"d_d_{i}", positive=True) for i in range(1, count + 1)]
    )
    return gaps, thickness


def disk_edges(parameters: Mapping[str, float]) -> np.ndarray:
    """Return disk [near face, far face] coordinates outward from the mirror."""
    gaps, thickness = _geometry(parameters)
    far_faces = np.cumsum(gaps + thickness)
    return np.column_stack((far_faces - thickness, far_faces))


def evaluate_full_model(
    frequency_Hz: float, z_from_mirror_m, parameters: Mapping[str, float]
) -> ModelFields:
    """Evaluate one saved frequency, preserving each disk's individual properties.

    ``field`` and ``bead_magnitude`` have shape (z, 1), and ``integral`` has
    shape (1,). All outputs include the saved ``E_0`` amplitude. Bead magnitude
    is NaN inside dielectric disks; display code should also exclude bead
    centres closer than one radius to an interface.

    Coordinates are u = z_m - z_absolute. The supplied coordinates already
    use u, so the fitted absolute mirror position is not subtracted again.
    """
    frequency = float(frequency_Hz)
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency_Hz must be a positive finite scalar.")
    z = np.atleast_1d(np.asarray(z_from_mirror_m, dtype=float))
    if z.ndim != 1 or not z.size or not np.all(np.isfinite(z)) or np.any(z < 0):
        raise ValueError(
            "z_from_mirror_m must be a nonempty finite vector with z >= 0."
        )
    gaps, _ = _geometry(parameters)
    for i in range(1, len(gaps) + 1):
        _number(parameters, f"ϵ_d_{i}", positive=True)
        _number(parameters, f"tanD_d_{i}", nonnegative=True)
    _number(parameters, "E_0")
    conductivity = float(parameters["σ_m"])
    if np.isnan(conductivity) or conductivity <= 0:
        raise ValueError("σ_m must be positive; infinity gives a perfect mirror.")
    _number(parameters, "r_b", positive=True)
    _number(parameters, "ϵ_b", positive=True)
    _number(parameters, "z_m")
    result = request(
        "full_model",
        frequency=frequency,
        z=z,
        **{"parameter__" + key: float(value) for key, value in parameters.items()},
    )
    bead_magnitude = result["bead_magnitude"].copy()
    for near, far in disk_edges(parameters):
        bead_magnitude[(z >= near) & (z < far)] = np.nan
    return ModelFields(
        result["field"][:, None], bead_magnitude[:, None], result["integral"]
    )
