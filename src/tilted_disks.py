"""The native BoostFractor scalar phase-screen and mode-matching mathematics.

Each region uses its relative thickness variation, a single endpoint phase
screen, the ordinary B† projection, and G diag(P, P⁻¹). No projected interface
scattering operators or dual-basis surface-phase corrections are applied.
"""

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from .receive_field import ReceiveModel, C
from .disk_surfaces import DiskSurfaces

FORWARD_MODEL = "boostfractor_native_phase_screen_full_grid_v2"


class TiltedReceiveModel(ReceiveModel):
    def __init__(self, bank_path, measured_surfaces=True, **kwargs):
        super().__init__(bank_path, **kwargs)
        self.surfaces = DiskSurfaces() if measured_surfaces else None
        self._prepare_native_propagation()
        self._fixed_field = self.beam_field()
        self._fixed_incident = self._fixed_field @ self.B.conj()
        self._fixed_reciprocal = self._fixed_field @ self.B

    def _prepare_native_propagation(self):
        shape = (len(self.x), len(self.y), self.n)
        fields = self.B.reshape(shape, order="F")
        # Preserve Julia's strict propagator aperture, distinct from its <=
        # source/mode projection aperture. Do not renormalize the sampled basis.
        aperture = self.X**2 + self.Y**2 < self.radius**2
        self._basis_adjoint = self.B.conj().T
        self._basis_fft = np.fft.fft2(fields * aperture[..., None], axes=(0, 1))
        self._strict_aperture = aperture
        kx = 2 * np.pi * np.fft.fftfreq(len(self.x), d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(len(self.y), d=self.dy)
        kz2 = (
            (2 * np.pi * self.f[:, None, None] / C) ** 2
            - kx[None, :, None] ** 2
            - ky[None, None, :] ** 2
        )
        self._air_kz = np.sqrt(kz2.astype(complex)).conj()

    def boundary_heights(self, slopes):
        """Absolute height departures from mirror to horizontal input plane.

        Indices 0 and 7 are the horizontal mirror and exterior reference.
        Indices 1..6 are the three physical near/far disk faces.
        """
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

    def native_propagation_matrices(self, disks_mm, slopes):
        """Port of Julia propagation_matrix / propagation_matrix_cpu!.

        Air: B† D(-k Δh) IFFT[exp(-ik_z d) FFT(A B)].
        Solid: diag(exp(-ik_z,mode d)) B† D(-k Δh) B.
        Phase multiplication precedes projection; no intermediate modal
        projection of the diffracted grid field is introduced.
        """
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
        matrices = np.empty((len(self.f), 8, self.n, self.n), complex)
        base = self.B.reshape((len(self.x), len(self.y), self.n), order="F")
        k0 = 2 * np.pi * self.f / C
        for r in range(8):
            for j in range(len(self.f)):
                k = k0[j] * np.sqrt(eps[r])
                screen = np.exp(-1j * k * relative[r])
                if eps[r].real == 1:
                    propagated = np.fft.ifft2(
                        self._basis_fft
                        * np.exp(-1j * self._air_kz[j] * distances[r])[..., None],
                        axes=(0, 1),
                    )
                    phased = propagated * screen[..., None]
                    matrices[j, r] = self._basis_adjoint @ phased.reshape(
                        (-1, self.n), order="F"
                    )
                else:
                    matching = self._basis_adjoint @ (base * screen[..., None]).reshape(
                        (-1, self.n), order="F"
                    )
                    kz = np.sqrt((k * k - self.arr["kt_per_m"] ** 2).astype(complex))
                    kz = np.where(kz.imag > 0, kz.conj(), kz)
                    matrices[j, r] = np.exp(-1j * kz * distances[r])[:, None] * matching
        return matrices, eps, gaps, heights, relative

    def iter_air_fields(self, vectors, distances_m, height_m, frequency_indices=None):
        """Yield native propagated grid fields before destination mode projection.

        Each field has axes (frequency, x, y). The source is aperture limited,
        as in Julia, but diffraction can produce a field outside that aperture.
        """
        indices = (
            np.arange(len(self.f))
            if frequency_indices is None
            else np.asarray(frequency_indices)
        )
        vectors = np.asarray(vectors)
        if vectors.shape != (len(indices), self.n):
            raise ValueError("Expected one modal vector per selected frequency.")
        field = (vectors @ self.B.T).reshape(
            (len(indices), len(self.x), len(self.y)), order="F"
        )
        spectra = np.fft.fft2(field * self._strict_aperture[None], axes=(1, 2))
        screen = np.exp(
            -1j
            * (2 * np.pi * self.f[indices] / C)[:, None, None]
            * np.asarray(height_m)[None]
        )
        for distance in np.atleast_1d(distances_m):
            propagated = np.fft.ifft2(
                spectra * np.exp(-1j * self._air_kz[indices] * distance), axes=(1, 2)
            )
            yield propagated * screen

    def propagate_air_fields(
        self, vectors, distances_m, height_m, frequency_indices=None
    ):
        """Return native grid fields with axes (distance, frequency, x, y)."""
        return np.asarray(
            list(
                self.iter_air_fields(vectors, distances_m, height_m, frequency_indices)
            )
        )

    def propagate_air_vectors(
        self, vectors, distances_m, height_m, frequency_indices=None
    ):
        """Apply Julia's destination mode projection to the propagated fields."""
        return np.asarray(
            [
                field.reshape((len(field), -1), order="F") @ self._basis_adjoint.T
                for field in self.iter_air_fields(
                    vectors, distances_m, height_m, frequency_indices
                )
            ]
        )

    def gap_interpolators(
        self, solution, region, node_count=33, frequency_indices=None
    ):
        """Projected native modal vectors for operator comparisons.

        Split the relative thickness screen at a horizontal observation plane:
        upper half uses h_right, lower half uses -h_left. Interpolate complex
        modal coefficients in distance. Bead readout instead samples grid
        fields through GapLineEvaluator, before this destination projection.
        """
        indices = (
            np.arange(len(self.f))
            if frequency_indices is None
            else np.asarray(frequency_indices)
        )
        low, high = float(self.ds[0]), float(self.ds[-1])
        nodes = (low + high) / 2 - (high - low) / 2 * np.cos(
            np.pi * np.arange(node_count) / (node_count - 1)
        )
        incoming = solution["trace"][indices, region, 0]
        outgoing = np.linalg.solve(
            solution["P"][indices, region], solution["trace"][indices, region, 1]
        )
        heights = solution["boundary_heights_m"]
        inward = self.propagate_air_vectors(incoming, nodes, heights[region], indices)
        outward = self.propagate_air_vectors(
            outgoing, nodes, -heights[region - 1], indices
        )
        return (
            BarycentricInterpolator(nodes, inward, axis=0),
            BarycentricInterpolator(nodes, outward, axis=0),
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
        """Port Julia's native transfer recursion and unphased uniform sources."""
        slopes = np.asarray(slopes, float).reshape(3, 2)
        if (
            curvature == 0
            and width_scale == 1
            and center_scale == 0
            and tuple(center_shift_m) == (0.0, 0.0)
        ):
            field, incident, reciprocal = (
                self._fixed_field,
                self._fixed_incident,
                self._fixed_reciprocal,
            )
        else:
            field = self.beam_field(
                curvature, width_scale, center_scale, "omc", center_shift_m
            )
            incident, reciprocal = field @ self.B.conj(), field @ self.B
        P, eps, gaps, heights, relative = self.native_propagation_matrices(
            disks_mm, slopes
        )
        nf, n = len(self.f), self.n
        transfer = np.broadcast_to(
            np.eye(2 * n, dtype=complex), (nf, 2 * n, 2 * n)
        ).copy()
        source = np.zeros((nf, n), complex)
        refr = np.sqrt(eps)
        interfaces = []
        for r in range(1, 8):
            a = (refr[r - 1] + refr[r]) / (2 * refr[r - 1])
            b = (refr[r - 1] - refr[r]) / (2 * refr[r - 1])
            interfaces.append((a, b))
            factor = (1 / eps[r - 1] - 1 / eps[r]) / 2
            source += factor * np.einsum(
                "fij,j->fi",
                transfer[:, n:, :n] + transfer[:, n:, n:],
                self.axion_initial,
            )
            left = a * transfer[:, :, :n] + b * transfer[:, :, n:]
            right = b * transfer[:, :, :n] + a * transfer[:, :, n:]
            transfer[:, :, :n] = left @ P[:, r]
            transfer[:, :, n:] = np.linalg.solve(
                P[:, r].swapaxes(-1, -2), right.swapaxes(-1, -2)
            ).swapaxes(-1, -2)
        emitted = -np.linalg.solve(transfer[:, n:, n:], source)
        reflected = -np.linalg.solve(
            transfer[:, n:, n:], np.einsum("fij,fj->fi", transfer[:, n:, :n], incident)
        )
        trace = np.zeros((nf, 8, 2, n), complex)
        trace[:, 7, 0], trace[:, 7, 1] = incident, reflected
        for r in range(7, 0, -1):
            inward = np.einsum("fij,fj->fi", P[:, r], trace[:, r, 0])
            outward = np.linalg.solve(P[:, r], trace[:, r, 1])
            a, b = interfaces[r - 1]
            trace[:, r - 1, 0], trace[:, r - 1, 1] = (
                a * inward + b * outward,
                b * inward + a * outward,
            )
        overlap = np.sum(reciprocal * emitted, axis=1)
        return dict(
            P=P,
            trace=trace,
            emitted=emitted,
            reflected=reflected,
            incident=incident,
            input_field=field,
            beta_received=abs(overlap) ** 2 * self.aperture_area_ratio,
            beta_total=np.einsum("fi,ij,fj->f", emitted.conj(), self.gram, emitted).real
            * self.aperture_area_ratio,
            gaps=gaps,
            disks_m=np.asarray(disks_mm) * 1e-3,
            slopes=slopes,
            boundary_heights_m=heights,
            relative_heights_m=relative,
            forward_model=FORWARD_MODEL,
            measured_disk_surfaces=self.surfaces is not None,
            mirror_termination_residual=np.linalg.norm(trace[:, 0, 1], axis=1)
            / np.linalg.norm(incident, axis=1),
        )
