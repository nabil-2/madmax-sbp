"""Direct receive fields at every bead's current (x, y, z).

Every call propagates the inward and outward fields to each bead's current z.
There are no saved fields at reference z positions and no interpolation in z.
The native FFT-grid field is sampled bilinearly in x and y, before destination
mode projection. The exterior incident beam uses propagating components only
when continued backwards from the horizontal input reference plane.
"""

import numpy as np

from .julia_physics import context_for, request, sample_arguments


class BilinearChord:
    """Precomputed equivalent of RegularGridInterpolator((x,y), field)(xy)."""

    def __init__(self, x, y, xy):
        x, y, xy = np.asarray(x), np.asarray(y), np.asarray(xy)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("xy must have shape (sample,2)")
        if np.any(xy < [x[0], y[0]]) or np.any(xy > [x[-1], y[-1]]):
            raise ValueError("Chord point outside the FFT spatial grid")
        self.xy = xy.copy()
        self.i = np.clip(np.searchsorted(x, xy[:, 0]) - 1, 0, len(x) - 2)
        self.j = np.clip(np.searchsorted(y, xy[:, 1]) - 1, 0, len(y) - 2)
        tx = (xy[:, 0] - x[self.i]) / (x[self.i + 1] - x[self.i])
        ty = (xy[:, 1] - y[self.j]) / (y[self.j + 1] - y[self.j])
        self.weights = np.array(
            [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty]
        )

    def __call__(self, field):
        i, j, w = self.i, self.j, self.weights
        return (
            w[0] * field[..., i, j]
            + w[1] * field[..., i + 1, j]
            + w[2] * field[..., i, j + 1]
            + w[3] * field[..., i + 1, j + 1]
        )

    def at(self, field, point):
        """Sample only the bead whose z was used for this propagated grid."""
        i, j, w = self.i[point], self.j[point], self.weights[:, point]
        return (
            w[0] * field[..., i, j]
            + w[1] * field[..., i + 1, j]
            + w[2] * field[..., i, j + 1]
            + w[3] * field[..., i + 1, j + 1]
        )


class DirectLineEvaluator:
    """Shared x/y sampling and validation of per-bead distances along z."""

    def __init__(self, model, xy):
        self.model = model
        self.sample = BilinearChord(model.x, model.y, xy)

    def _z_distances(self, distances_m):
        distances = np.asarray(distances_m, dtype=float)
        if distances.shape != (len(self.sample.xy),):
            raise ValueError("One z distance is required for each bead position")
        if not np.all(np.isfinite(distances)) or np.any(distances < -2e-14):
            raise ValueError(
                "Bead propagation distances along z must be finite and nonnegative"
            )
        return np.maximum(distances, 0.0)


class ExteriorLineEvaluator(DirectLineEvaluator):
    """Direct T0 fields at z_bead - (central D3 near-face z + 1 mm)."""

    def waves(self, solution, distances_m, *, scaled=True):
        distances = self._z_distances(distances_m)
        result = request(
            "exterior_samples",
            context=context_for(self.model),
            indices=np.arange(len(self.model.f)),
            distances=distances,
            input_field=solution["input_field"],
            reflected=solution["reflected"],
            **sample_arguments(self.sample),
        )["waves"]
        return result * self.model.scale if scaled else result

    def fields(self, solution, distances_m, frequency_indices):
        indices = np.asarray(frequency_indices)
        return request(
            "exterior_fields",
            context=context_for(self.model),
            indices=indices,
            distances=np.atleast_1d(distances_m),
            input_field=solution["input_field"][indices],
            reflected=solution["reflected"][indices],
        )["waves"]


class GapLineEvaluator(DirectLineEvaluator):
    """Direct native partial-gap fields, including outside the disk radius."""

    def __init__(self, model, xy, region):
        if region not in (1, 3, 5):
            raise ValueError("A bead-pull gap region must be 1, 3 or 5")
        super().__init__(model, xy)
        self.region = region

    def waves(self, solution, from_upper_m, from_lower_m, *, scaled=True):
        from_upper = self._z_distances(from_upper_m)
        from_lower = self._z_distances(from_lower_m)
        r = self.region
        incoming = solution["trace"][:, r, 0]
        outgoing = np.linalg.solve(solution["P"][:, r], solution["trace"][:, r, 1])
        heights = solution["boundary_heights_m"]
        fields = []
        for vectors, distances, surface in (
            (incoming, from_upper, heights[r]),
            (outgoing, from_lower, -heights[r - 1]),
        ):
            fields.append(
                request(
                    "air_samples",
                    context=context_for(self.model),
                    indices=np.arange(len(self.model.f)),
                    vectors=vectors,
                    distances=distances,
                    surface=surface,
                    **sample_arguments(self.sample),
                )["field"]
            )
        output = np.stack(fields, axis=-1)
        return output * self.model.scale if scaled else output
