"""SBP geometry adapter for the copied, unmodified BoostFractor Julia sources."""

import numpy as np

from .receive_field import ReceiveModel
from .disk_surfaces import DiskSurfaces
from .julia_physics import context_for, request

FORWARD_MODEL = "native_julia_sources_direct_beads_v4"


class TiltedReceiveModel(ReceiveModel):
    def __init__(self, bank_path, measured_surfaces=True, **kwargs):
        super().__init__(bank_path, **kwargs)
        self.surfaces = DiskSurfaces() if measured_surfaces else None
        self._prepare_native_propagation()
        self._fixed_field = self.beam_field()

    def _prepare_native_propagation(self):
        """Register only the immutable grid/basis with the Julia process."""
        context_for(self)

    def boundary_heights(self, slopes):
        """Map measured faces and fitted slopes to departures along z."""
        heights = np.zeros((8, len(self.x), len(self.y)))
        measured = (
            np.zeros((3, 2, len(self.x), len(self.y)))
            if self.surfaces is None
            else self.surfaces.on_grid(self.x, self.y)
        )
        for d, (sx, sy) in enumerate(np.asarray(slopes).reshape(3, 2)):
            rigid = sx * self.X + sy * self.Y
            heights[2 * d + 1] = rigid + measured[d, 0]
            heights[2 * d + 2] = rigid + measured[d, 1]
        return heights

    def _boundary_data(self, disks_mm, slopes):
        disks = np.asarray(disks_mm, dtype=float) * 1e-3
        gaps = np.r_[disks[0], np.diff(disks) - 0.001]
        if np.any(gaps <= 0):
            raise ValueError("Nonpositive gap")
        eps = np.array(
            [
                1e30,
                1,
                9.3 * (1 - 1j * 1e-5),
                1,
                9.3 * (1 - 1j * 1e-5),
                1,
                9.3 * (1 - 1j * 1e-5),
                1,
            ],
            complex,
        )
        distances = np.array([0, gaps[0], 0.001, gaps[1], 0.001, gaps[2], 0.001, 0])
        heights = self.boundary_heights(slopes)
        relative = np.zeros_like(heights)
        relative[1:] = np.diff(heights, axis=0)
        args = dict(
            context=context_for(self),
            epsilon=eps,
            distances=distances,
            relative=relative,
        )
        return args, eps, gaps, heights, relative

    def native_propagation_matrices(self, disks_mm, slopes):
        args, eps, gaps, heights, relative = self._boundary_data(disks_mm, slopes)
        matrices = request("matrices", **args)["P"]
        return matrices, eps, gaps, heights, relative

    def propagate_air_fields(
        self, vectors, distances_m, height_m, frequency_indices=None
    ):
        indices = (
            np.arange(len(self.f))
            if frequency_indices is None
            else np.asarray(frequency_indices)
        )
        return request(
            "air_fields",
            context=context_for(self),
            vectors=vectors,
            distances=np.atleast_1d(distances_m),
            surface=height_m,
            indices=indices,
        )["field"]

    def iter_air_fields(self, vectors, distances_m, height_m, frequency_indices=None):
        for distance in np.atleast_1d(distances_m):
            yield self.propagate_air_fields(
                vectors, [distance], height_m, frequency_indices
            )[0]

    def propagate_air_vectors(
        self, vectors, distances_m, height_m, frequency_indices=None
    ):
        fields = self.propagate_air_fields(
            vectors, distances_m, height_m, frequency_indices
        )
        return np.asarray(
            [
                field.reshape((len(field), -1), order="F") @ self.B.conj()
                for field in fields
            ]
        )

    def solve_tilted(
        self,
        disks_mm,
        slopes,
        curvature=0.0,
        width_scale=1.0,
        center_scale=0.0,
        center_shift_m=(0.0, 0.0),
    ):
        slopes = np.asarray(slopes, float).reshape(3, 2)
        field = (
            self._fixed_field
            if (
                curvature == 0
                and width_scale == 1
                and center_scale == 0
                and tuple(center_shift_m) == (0.0, 0.0)
            )
            else self.beam_field(
                curvature, width_scale, center_scale, "omc", center_shift_m
            )
        )
        args, _, gaps, heights, relative = self._boundary_data(disks_mm, slopes)
        result = request("stack", **args, input_field=field)
        result.update(
            input_field=field,
            gaps=gaps,
            disks_m=np.asarray(disks_mm) * 1e-3,
            slopes=slopes,
            boundary_heights_m=heights,
            relative_heights_m=relative,
            forward_model=FORWARD_MODEL,
            compute_backend=self.compute_backend,
            compute_threads=self.compute_threads,
            measured_disk_surfaces=self.surfaces is not None,
        )
        return result
