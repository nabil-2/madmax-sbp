"""Geometry identifiability for the q < 0.30 bead-pull configurations.

The local experiment uses simulated traces as data. The boost profile uses the
measured complex traces and the geometry objective of the selected pipeline.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile

import numpy as np

from .analysis_3d import EndpointFitProblem, fit_complex_scale
from .geometry_modes import FREE_PARAMETERS, GEOMETRY_MODES, saved_geometry_mode
from .analysis_3d_reports import comparison_directory, variant_input_directory
from .julia_physics import backend_info

WORK = Path("outputs/degeneracy")
CASE_NAMES = tuple(f"{gate}_{threads}_{scale}"
                   for gate in ("ungated", "gated")
                   for threads in GEOMETRY_MODES for scale in ("during", "after"))
BOOST_HZ = 20.825e9
EDGE_MM_PER_MRAD = 0.15  # radius 150 mm
FD_MM = 0.001


def canonical_case(name):
    return name.replace("_tVar_", "_var_")


def atomic_save(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save_json(path, record):
    atomic_save(path, lambda stream: stream.write(
        (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()))


class Experiment:
    def __init__(self, name):
        name = canonical_case(name)
        if name not in CASE_NAMES:
            raise ValueError(f"Unknown configuration {name}")
        gate, threads, scale = name.split("_")
        self.name = name
        self.gated = gate == "gated"
        self.profiled = scale == "during"
        self.mode = threads
        self.indices = list(FREE_PARAMETERS[threads])
        self.n = len(self.indices)
        self.disk_count = sum(i < 9 for i in self.indices)
        self.coordinate_profile = "thread" if threads == "dFix" else "disk"
        units = np.ones(17)
        units[3:9] = EDGE_MM_PER_MRAD
        self.units = units[self.indices]
        pair = comparison_directory(self.gated, 0.30, self.mode)
        stages = ("profiled", "after_geometry") if self.profiled else ("after_geometry", "profiled")
        self.folder, peer = (pair / stage for stage in stages)
        if self.mode == "seq":
            # The other scale policy fits different endpoints. The first-stage
            # geometry is a second, directly replayable start on this disk fit's constraints.
            peer = comparison_directory(self.gated, 0.30, "dFix") / stages[0]
        self.data = variant_input_directory(self.gated, 0.30)
        self.out = WORK / name
        with np.load(self.folder / "disk_tilts_threads.npz") as a:
            mask = a["eligible"]
            self.f = a["frequency_hz"][mask]
            self.reference = a["template_S22"][mask]
            self.y = (a["observed_S22"] - a["fitted_background"])[mask]
            self.fit = a["parameters"][self.indices] * self.units
            endpoints = a["parameters"][9:]
            self.k = int(np.flatnonzero(self.f == BOOST_HZ).item())
            self.fit_boost = float(a["beta2_conditional"][mask][self.k])
            self.fit_rms = float(np.sqrt(np.mean(a["geometry_fit_relative_residual"][mask]**2)))
            assert saved_geometry_mode(a) == self.mode
            assert str(a["scale_fit_stage"]) == stages[0]
            assert bool(a.get("time_gate_enabled", False)) == self.gated
        with np.load(peer / "disk_tilts_threads.npz") as a:
            np.testing.assert_array_equal(a["frequency_hz"][a["eligible"]], self.f)
            np.testing.assert_array_equal((a["observed_S22"]-a["fitted_background"])[a["eligible"]], self.y)
            assert saved_geometry_mode(a) == ("dFix" if self.mode == "seq" else self.mode)
            if self.mode == "seq":
                np.testing.assert_array_equal(a["parameters"][9:], endpoints)
            self.peer = a["parameters"][self.indices] * self.units
            self.peer_boost = float(a["beta2_conditional"][a["eligible"]][self.k])
        manifest = json.loads((self.folder / "run_manifest.json").read_text())
        self.fixed = np.array(manifest["search"]["nominal_parameters"])
        self.nominal = self.fixed[self.indices] * self.units
        if self.mode == "seq":
            np.testing.assert_array_equal(self.fixed[9:], endpoints)
            np.testing.assert_array_equal(self.peer, self.nominal)
        self.fixed[self.indices] = 0.
        self.geometry = json.loads((self.folder / "disk_tilts_threads.json").read_text())
        self.signature = hashlib.sha256(b"".join(
            np.ascontiguousarray(a).tobytes() for a in
            (self.fit, self.peer, self.nominal, self.f, self.y, self.reference)
        )).hexdigest()

    def open(self):
        p = EndpointFitProblem(self.data / "bank_fit", self.data / "measurement_inputs.npz",
                               self.data / "beam_prior.npz", geometry_mode=self.mode, nominal_geometry=self.geometry,
                               fixed_thread_shifts_mm=self.fixed[9:] if self.mode == "seq" else None)
        np.testing.assert_array_equal(p.f, self.f)
        np.testing.assert_array_equal(np.concatenate([line["yp"] for line in p.lines], axis=1), self.y)
        self.problem = p
        # A @ u <= b, including the physical parameter bounds. u is in mm
        # (tilts measured as their change in z at the rim).
        rows, limits = [], []
        for constraint in p.constraints():
            A = constraint.A[:, self.indices] / self.units
            fixed_offset = constraint.A @ self.fixed
            for sign, bound in ((1., constraint.ub), (-1., constraint.lb)):
                bound = np.broadcast_to(bound, len(A)) - fixed_offset
                take = np.isfinite(bound)
                rows.append(sign*A[take])
                limits.append(sign*bound[take])
        bounds = np.asarray(p.bounds())[self.indices] * self.units[:, None]
        self.bounds = bounds
        self.A = np.vstack([*rows, np.eye(self.n), -np.eye(self.n)])
        self.b = np.concatenate([*limits, bounds[:, 1], -bounds[:, 0]])
        return self

    def solve(self, u):
        q = self.fixed.copy()
        q[self.indices] = u / self.units
        r = self.problem.evaluate(q, fit_scale=False)
        return r["template"], float(r["solution"]["beta_received"][self.k])

    def feasible(self, u, tol=2e-7):
        return np.max(self.A @ u-self.b) <= tol

    def scaled_boost(self, t, beta):
        return float(abs(fit_complex_scale(t[self.k:self.k+1], self.y[self.k:self.k+1])[0])*beta)


def scale_projection(t, change):
    """Remove the complex component parallel to each frequency's bead trace."""
    coef = np.einsum("fp,fpd->fd", t.conj(), change) / np.sum(abs(t)**2, axis=1)[:, None]
    return change - t[..., None] * coef[:, None, :]


def real_matrix(complex_array):
    array = complex_array.reshape(-1, complex_array.shape[-1])
    return np.vstack((array.real, array.imag))


def sensitivity_spectra(t, derivative):
    weights = (np.linalg.norm(t, axis=1) * np.sqrt(len(t)))[:, None, None]
    J = real_matrix(derivative / weights)
    Jp = real_matrix(scale_projection(t, derivative) / weights)
    _, unit_s, unit_v = np.linalg.svd(J, full_matrices=False)
    _, free_s, free_v = np.linalg.svd(Jp, full_matrices=False)
    # Fix the arbitrary sign so displacement scans and loadings are reproducible.
    for v in (unit_v, free_v):
        signs = np.sign(v[np.arange(len(v)), np.argmax(abs(v), axis=1)])
        v *= signs[:, None]
    return dict(unit_s=unit_s, free_s=free_s, unit_v=unit_v, free_v=free_v,
                free_dirs_at_unit_scale=np.linalg.norm(J @ free_v.T, axis=0),
                unit_dirs_at_free_scale=np.linalg.norm(Jp @ unit_v.T, axis=0))


def local(experiment, reference):
    u = getattr(experiment, reference)
    t, beta = experiment.solve(u)
    if reference == "fit":
        mismatch = np.linalg.norm(t-experiment.reference)/np.linalg.norm(experiment.reference)
        if mismatch > 2e-7 or not np.isclose(experiment.scaled_boost(t, beta), experiment.fit_boost, rtol=2e-6):
            raise ValueError(f"Saved prediction and recomputed GPU prediction differ: {mismatch}")
    derivatives, boost_derivatives, methods = [], [], []
    for direction in np.eye(experiment.n):
        h = FD_MM * direction
        plus, minus = (experiment.feasible(u+sign*h) for sign in (1, -1))
        if plus == minus:
            ta, ba = experiment.solve(u+h)
            tb, bb = experiment.solve(u-h)
            dt, db = (ta-tb)/(2*FD_MM), (ba-bb)/(2*FD_MM)
            methods.append("central" if plus else "ambient central at corner")
        else:
            sign = 1 if plus else -1
            ta, ba = experiment.solve(u+sign*h)
            tb, bb = experiment.solve(u+2*sign*h)
            dt = sign*(4*ta-tb-3*t)/(2*FD_MM)
            db = sign*(4*ba-bb-3*beta)/(2*FD_MM)
            methods.append("one-sided")
        derivatives.append(dt)
        boost_derivatives.append(db)
    dt = np.stack(derivatives, axis=-1)
    spectra = sensitivity_spectra(t, dt)
    path = experiment.out / f"local_{reference}.npz"
    atomic_save(path, lambda stream: np.savez_compressed(stream, u=u, t=t, dt=dt, beta=beta,
                db=boost_derivatives, methods=methods, **spectra,
                signature=experiment.signature, **hardware()))
    if reference == "fit" and experiment.mode == "dFix":
        # A fixed stack can greatly restrict the accessible scaled boost. Retain
        # two feasible endpoint geometries bracketing the dFix target grid.
        from .geometry_search import nominal_candidates
        nominal = experiment.fixed.copy()
        nominal[experiment.indices] = experiment.nominal / experiment.units
        candidates = nominal_candidates(experiment.problem, nominal)
        samples = [(experiment.fit_boost, experiment.fit), (experiment.peer_boost, experiment.peer)]
        for parameters in candidates:
            u = parameters[experiment.indices] * experiment.units
            samples.append((experiment.scaled_boost(*experiment.solve(u)), u))
        samples.sort(key=lambda sample: sample[0])
        save_json(experiment.out / "boost_bracket.json", dict(signature=experiment.signature,
                  bounds=[dict(boost=boost, geometry=u.tolist()) for boost, u in (samples[0], samples[-1])]))
    print(f"{experiment.name} {reference} {path}", flush=True)


def hardware():
    info = backend_info()
    if info["backend"] != "cuda":
        raise RuntimeError("The requested diagnostic requires a CUDA worker")
    return dict(device=info["device"], node=socket.gethostname(), job=os.getenv("SLURM_JOB_ID", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["local", "profile", "resume"])
    parser.add_argument("case", type=canonical_case, choices=CASE_NAMES)
    parser.add_argument("args", nargs="*")
    parser.add_argument("--gradient-gpus", type=int, default=1,
                        help="split finite-difference evaluations for one profile across this many visible GPUs")
    parser.add_argument("--bracket-boost", action="store_true",
                        help="resume a failed boost fit from a feasible segment between same-seed solutions")
    args = parser.parse_args()
    if args.bracket_boost and (args.action != "resume" or args.args[:1] != ["boost"]):
        parser.error("--bracket-boost applies to resume CASE boost INDEX SEED")
    e = Experiment(args.case).open()
    if args.action == "local":
        if args.args not in (["nominal"], ["fit"]):
            parser.error("local takes 'nominal' or 'fit'")
        local(e, args.args[0])
    else:
        from .degeneracy_profiles import run_profile
        from .degeneracy_workers import gradient_workers
        with gradient_workers(e, args.gradient_gpus):
            run_profile(e, *args.args, resume=args.action == "resume", bracket_boost=args.bracket_boost)


if __name__ == "__main__":
    main()
