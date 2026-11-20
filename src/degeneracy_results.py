"""Collect, independently replay and read the compact geometry profile results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .analysis_3d import NAMES, fit_complex_scale
from .degeneracy_3d import BOOST_HZ, CASE_NAMES, FD_MM, WORK, Experiment, hardware, save_json
from .receive_field import NOM_DISKS_MM

RESULTS = Path("notebooks/3d_analysis/degeneracy_results")


def fit_digest(frequency, parameters, data, template):
    return hashlib.sha256(b"".join(np.ascontiguousarray(x, dtype=dtype).tobytes()
                                  for x, dtype in ((frequency, "<f8"), (parameters, "<f8"),
                                                   (data, "<c16"), (template, "<c16")))).hexdigest()


def load_result(scale_mode, time_gate, thread_positions, result, *, quality=0.30):
    if quality != .30:
        raise ValueError("The saved degeneracy scans use q < 0.30")
    if scale_mode not in ("during", "after") or thread_positions not in ("fixed", "variable"):
        raise ValueError("Unknown geometry configuration")
    name = "_".join(("gated" if time_gate else "ungated", "tFix" if thread_positions == "fixed" else "tVar", scale_mode))
    record = json.loads((RESULTS/f"{name}.json").read_text())
    mask = result["eligible"]
    digest = fit_digest(result["frequency_hz"][mask], result["parameters"],
                        (result["observed_S22"]-result["fitted_background"])[mask], result["template_S22"][mask])
    if record["case"] != name or digest != record["fit_digest"]:
        raise ValueError(f"The saved {name} profile belongs to a different geometry or measurement")
    return record


def read_starts(e):
    plan = json.loads((WORK/"profiles.json").read_text())
    kinds = {"disk": {}, "weak": {}, "boost": {}}
    for _, name, kind, index, seed in plan:
        if name != e.name:
            continue
        raw = json.loads((e.out/f"{kind}_{index}_{seed}.json").read_text())
        if (raw["signature"], raw["case"], raw["kind"], raw["index"], raw["start"]) != (
                e.signature, name, kind, int(index), seed):
            raise ValueError("Profile result disagrees with its input or task")
        entries = kinds[kind].setdefault(int(index), [])
        if entries and abs(entries[0]["target"]-raw["target"]) > 1e-7:
            raise ValueError("Independent starts used different targets")
        entries.append(raw)
    for kind, points in kinds.items():
        if not points or sorted(points) != list(range(len(points))):
            raise ValueError(f"Incomplete target grid for {e.name} {kind}")
        if any(sorted(s["start"] for s in starts) != ["fit", "peer"] for starts in points.values()):
            raise ValueError(f"Missing independent starts for {e.name} {kind}")
    return kinds


def starts_digest(kinds):
    return hashlib.sha256(json.dumps(kinds, sort_keys=True).encode()).hexdigest()


def trace_rms(e, template, data):
    scale = fit_complex_scale(template, data) if e.profiled else np.ones(len(template))
    relative = np.linalg.norm(scale[:, None]*template-data, axis=1) / np.linalg.norm(data, axis=1)
    return float(np.sqrt(np.mean(relative**2)))


def replay_sensitivities(e):
    """Move along the weakest singular vector directly, independently of the Jacobian."""
    output = {}
    h = FD_MM/10
    for reference in ("nominal", "fit"):
        output[reference] = {}
        with np.load(e.out/f"local_{reference}.npz") as archive:
            u, t = archive["u"], archive["t"]
            for scale in ("unit", "free"):
                v = archive[scale+"_v"][-1]
                shifted = []
                for sign in (-1., 1.):
                    trial, _ = e.solve(u+sign*h*v)
                    if scale == "free":
                        trial = fit_complex_scale(trial, t)[:, None]*trial
                    shifted.append(trial)
                slope = np.linalg.norm((shifted[1]-shifted[0])/(2*h), axis=1)/np.linalg.norm(t, axis=1)
                output[reference][scale] = dict(step_mm=h, direct=float(np.sqrt(np.mean(slope**2))),
                                                singular=float(archive[scale+"_s"][-1]),
                                                feasible_sides=[bool(e.feasible(u+s*h*v)) for s in (-1., 1.)])
    return output


def verify_case(e):
    """Re-evaluate every winning point on a fresh CUDA process at saved coordinates."""
    from .degeneracy_profiles import geometry_inequalities, profile_definition
    kinds = read_starts(e)
    A, b = geometry_inequalities(e)
    with np.load(e.out/"local_fit.npz") as a:
        weak = a["free_v" if e.profiled else "unit_v"][-1]
        for kind, points in kinds.items():
            _, _, targets = profile_definition(e, kind, a, A, b)
            np.testing.assert_allclose([points[i][0]["target"] for i in sorted(points)], targets, atol=1e-7)
    anchors = []
    for label, geometry in (("saved", e.fit), ("paired", e.peer)):
        t, b = e.solve(geometry)
        anchors.append(dict(start=label, geometry=geometry.tolist(), scaled_boost=e.scaled_boost(t, b),
                            rms=trace_rms(e, t, e.y)))
    np.testing.assert_allclose([a["scaled_boost"] for a in anchors], [e.fit_boost, e.peer_boost], rtol=2e-6)
    np.testing.assert_allclose(anchors[0]["rms"], e.fit_rms, rtol=2e-6, atol=2e-7)
    proof = []
    for kind, points in kinds.items():
        for index, starts in points.items():
            accepted = [s for s in starts if s["feasible"]]
            if not any(s["converged"] for s in accepted):
                raise ValueError(f"No converged feasible solution for {e.name} {kind} {index}")
            target = starts[0]["target"]
            if kind == "boost":
                # Both original geometries supply known feasible bounds at their own boost.
                accepted.extend(a for a in anchors if np.isclose(a["scaled_boost"], target, rtol=1e-8))
            best = min(accepted, key=lambda s: s["rms"])
            u = np.asarray(best["geometry"])
            if not e.feasible(u, 1e-6):
                raise ValueError("Failed the full original geometry constraints")
            t, b = e.solve(u)
            measured = e.y if kind == "boost" else e.reference
            rms = trace_rms(e, t, measured)
            beta = e.scaled_boost(t, b)
            coordinate = {"boost": beta, "disk": u[1]-e.fit[1], "weak": weak @ (u-e.fit)}[kind]
            np.testing.assert_allclose(rms, best["rms"], rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(beta, best["scaled_boost"], rtol=3e-6, atol=1e-7)
            np.testing.assert_allclose(coordinate, target, rtol=2.1e-4 if kind == "boost" else 0, atol=2e-6)
            proof.append(dict(kind=kind, index=index, start=best["start"], rms=rms, boost=beta,
                              achieved=float(coordinate), geometry=u.tolist(), converged=best.get("converged")))
    save_json(e.out/"verified.json", dict(case=e.name, signature=e.signature, starts_digest=starts_digest(kinds),
                                         points=proof, anchors=anchors, sensitivities=replay_sensitivities(e),
                                         **hardware()))


def collect(e):
    kinds = read_starts(e)
    verified = json.loads((e.out/"verified.json").read_text())
    if verified["signature"] != e.signature or verified["starts_digest"] != starts_digest(kinds):
        raise ValueError("Inputs or scan results changed since the independent replay")
    proof = {(r["kind"], r["index"]): r for r in verified["points"]}
    with np.load(e.folder/"disk_tilts_threads.npz") as a:
        raw_parameters = a["parameters"]
    output = dict(case=e.name, dataset=str(e.folder), selected_frequencies_GHz=(e.f/1e9).tolist(),
                  positions=e.y.shape[1], fit_digest=fit_digest(e.f, raw_parameters, e.y, e.reference),
                  parameter_names=NAMES[:e.n], mm_per_parameter_unit=e.units.tolist(),
                  fd_step_mm=FD_MM, frequency_GHz=BOOST_HZ/1e9, fit_boost=e.fit_boost,
                  saved_rms=e.fit_rms, fit_parameters=raw_parameters[:e.n].tolist(),
                  disk2_z_mm=float(NOM_DISKS_MM[1]+e.fit[1]), local={}, profiles={},
                  verification_device=verified["device"], verification_job=verified["job"],
                  starts_digest=verified["starts_digest"], anchors=verified["anchors"],
                  sensitivity_replay=verified["sensitivities"])
    for ref in ("fit", "nominal"):
        with np.load(e.out/f"local_{ref}.npz") as a:
            assert a["signature"].item() == e.signature
            output["local"][ref] = {k: a[k].tolist() for k in (
                "u", "unit_s", "free_s", "unit_v", "free_v", "free_dirs_at_unit_scale",
                "unit_dirs_at_free_scale", "methods", "device", "job")}
    for kind, by_index in kinds.items():
        target_points = []
        for idx, starts in sorted(by_index.items()):
            winner = proof[kind, idx]
            seeds = []
            for s in starts:
                fields = {k: s[k] for k in ("start", "rms", "achieved", "converged", "feasible",
                                            "scaled_boost", "constraint_error", "evaluations", "seconds",
                                            "device", "job", "stages")}
                fields["parameters"] = (np.asarray(s["geometry"])/e.units).tolist()
                for key in ("continued_from_job", "continued_from_target", "continued_from_bracket"):
                    if key in s:
                        fields[key] = s[key]
                seeds.append(fields)
            target_points.append(dict(x=starts[0]["target"], achieved=winner["achieved"],
                                      rms=winner["rms"], boost=winner["boost"], winner=winner["start"],
                                      winner_converged=winner.get("converged"),
                                      parameters=(np.asarray(winner["geometry"])/e.units).tolist(),
                                      starts=seeds))
        output["profiles"][kind] = dict(points=target_points, feasible_limits=starts[0]["limits"])
    save_json(RESULTS/f"{e.name}.json", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "collect"])
    parser.add_argument("case", choices=CASE_NAMES)
    args = parser.parse_args()
    e = Experiment(args.case)
    if args.action == "verify":
        verify_case(e.open())
    else:
        collect(e)


if __name__ == "__main__":
    main()
