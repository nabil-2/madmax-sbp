"""Fixed-geometry CPU/CUDA comparison; no fit or production result overwrite."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "outputs/cuda_runtime"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))


def workload():
    from src.receive_field import read_bank, Z0
    from src.disk_surfaces import DiskSurfaces
    from src.bead_response import bead_factors
    from src.tilted_disks import TiltedReceiveModel
    from src.exterior_field import ExteriorLineEvaluator, GapLineEvaluator

    meta, arr = read_bank("data/3d/bank", exclude=("air_P",))
    m = TiltedReceiveModel.__new__(TiltedReceiveModel)
    m.meta, m.arr = meta, arr
    m.x, m.y, m.f = arr["x_m"], arr["y_m"], arr["frequencies_hz"]
    m.B = arr["basis_fields"].reshape((-1, len(arr["kt_per_m"])), order="F")
    m.n = m.B.shape[1]
    m.X, m.Y = np.meshgrid(m.x, m.y, indexing="ij")
    m.dx, m.dy = np.diff(m.x)[0], np.diff(m.y)[0]
    m.area, m.radius = m.dx * m.dy, meta["normalization"]["disk_radius_m"]
    m.scale = np.sqrt(2 * Z0 / m.area)
    m.surfaces = DiskSurfaces()
    m.de, m.dc = bead_factors(m.f)
    m._prepare_native_propagation()
    field = np.sqrt(2 * m.area / (np.pi * 0.1078**2)) * np.exp(
        -(m.X * m.X + m.Y * m.Y) / 0.1078**2
    )
    m._fixed_field = np.broadcast_to(
        field.ravel(order="F"), (len(m.f), field.size)
    ).copy()
    m.gram = m.B.conj().T @ m.B
    xy = np.column_stack((np.linspace(-0.2, 0.2, 81), np.zeros(81)))
    exterior = ExteriorLineEvaluator(m, xy)
    gaps = {t: GapLineEvaluator(m, xy, 7 - 2 * t) for t in (1, 2, 3)}
    disks = np.array([7.803, 17.656, 27.511])
    slopes = np.array([[0.001, -0.002], [-0.0025, 0.003], [0.004, 0.0015]])
    z0 = np.linspace(0.0033, 0.0037, len(xy))

    def evaluate():
        solution = m.solve_tilted(disks, slopes)
        waves = [exterior.waves(solution, z0)]
        for t in (1, 2, 3):
            high = 3 - t
            upper = disks[high] * 1e-3
            lower = 0 if high == 0 else disks[high - 1] * 1e-3 + 0.001
            z = (upper + lower) / 2 + np.linspace(-0.0002, 0.0002, len(xy))
            waves.append(gaps[t].waves(solution, upper - z, z - lower))
        joined = np.concatenate(waves, axis=1)
        _, q, _ = m.finite_bead_field(joined)
        return dict(P=solution["P"], waves=joined, Q=q, beta=solution["beta_received"])

    return m, evaluate


if "--one" in sys.argv:
    from src.julia_physics import backend_info

    backend = os.environ["MADMAX_SBP_BACKEND"]
    m, evaluate = workload()
    print("Warmup", backend, backend_info(), flush=True)
    evaluate()
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        arrays = evaluate()
        durations.append(time.perf_counter() - start)
        print(backend, "evaluation_seconds", durations[-1], flush=True)
    np.savez(OUT / f"{backend}_benchmark_arrays.npz", **arrays)
    report = dict(
        backend=backend_info(),
        seconds=durations,
        median_seconds=statistics.median(durations),
        grid=[len(m.x), len(m.y)],
        modes=m.n,
        frequencies=len(m.f),
        beads_per_thread=81,
    )
    (OUT / f"{backend}_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
else:
    for backend in ["cpu", "cuda"]:
        env = os.environ.copy()
        env["MADMAX_SBP_BACKEND"] = backend
        subprocess.run([sys.executable, __file__, "--one"], env=env, check=True)
    cpu = json.loads((OUT / "cpu_benchmark.json").read_text())
    gpu = json.loads((OUT / "cuda_benchmark.json").read_text())
    errors = {}
    with (
        np.load(OUT / "cpu_benchmark_arrays.npz") as a,
        np.load(OUT / "cuda_benchmark_arrays.npz") as b,
    ):
        for key in a:
            errors[key] = float(
                np.linalg.norm(a[key] - b[key]) / np.linalg.norm(a[key])
            )
            np.testing.assert_allclose(b[key], a[key], rtol=5e-9, atol=2e-8)
    report = dict(
        cpu=cpu,
        cuda=gpu,
        speedup=cpu["median_seconds"] / gpu["median_seconds"],
        relative_l2_errors=errors,
        scope="Fixed synthetic incident Gaussian and geometry on production bank grid/modes/frequencies with measured disk faces. Stack plus direct bead fields, no optimizer or measurement refit.",
    )
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
