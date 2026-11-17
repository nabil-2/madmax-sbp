"""Call the original MADBead finite-sphere Mie factors in Julia."""

import numpy as np

if __package__:
    from .julia_physics import request
else:
    from julia_physics import request


def bead_factors(freq, radius=0.00293 / 2, eps=9.23, order=6):
    frequency = np.asarray(freq, dtype=float)
    result = request(
        "bead_factors",
        frequency=frequency.ravel(),
        radius=radius,
        epsilon=eps,
        order=order,
    )
    return (
        result["delta_e"].reshape(frequency.shape),
        result["delta_c"].reshape(frequency.shape),
    )
