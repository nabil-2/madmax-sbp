"""Independent Slurm worker steps for the gate/quality/scale combinations.

The plan records input folders, a nominal geometry, and frozen source hashes.
Each fit uses the existing 3D objective and constraints without modification.
Run ``python -m src.run_3d_variants --help`` for the individual worker steps.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import socket
import time

import numpy as np

from .analysis_3d import EndpointFitProblem, fit_full_tilt
from .analysis_3d_inputs import prepare_measurement, load_measurement
from .analysis_3d_frequency_plots import selection_diagnostics
from .geometry_search import (block_starts, continuation_index, continue_feasible_route, refine_search_route,
                              screen_nominal_candidates, DEFAULT_SEARCH_SEED)
from .julia_physics import backend_info
from .run_3d import export_analysis, input_fingerprints, sequential_parent
from .time_gating import TimeGate, preprocessing_metadata


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare_dataset(dataset):
    """Re-use identical beam inputs; only the gate and q selection vary."""
    from .run_3d import select_fit_bank

    data = Path(dataset["data_directory"])
    data.mkdir(parents=True, exist_ok=True)
    target = data / "measurement_inputs.npz"
    threshold = dataset["quality_threshold"]
    if dataset.get("selection_source"):
        # q does not affect Gaussian fitting. Re-use its recorded convergence
        # flags and fitted profiles so changing q only changes the acceptance.
        measured = load_measurement(dataset["selection_source"])
        metrics = selection_diagnostics(measured)
        measured["profile_quality_threshold"] = threshold
        measured["profile_quality"] = measured["profile_fit_valid"] & (metrics["q"] < threshold)
        measured["shared_fit_mask"] = measured["profile_quality"][:, 1:].all(axis=1)
        np.savez_compressed(target, **measured)
    else:
        gate = TimeGate(**dataset["gate"]) if dataset["time_gate"] else None
        prepare_measurement(
            "data/spider_bead_pull_runs/run_20261025_141003", target,
            quality_threshold=threshold, time_gate=gate,
        )
    for name in ("beam_prior.npz", "incident_beam_profile.npz"):
        shutil.copy2(Path(dataset["beam_source"]) / name, data / name)
    bank = data / "bank_full401"
    if not bank.exists():
        bank.symlink_to(Path("data/3d/bank_full401").resolve(), target_is_directory=True)
    select_fit_bank(target, bank, data / "bank_fit")
    measured = load_measurement(target)
    meta = preprocessing_metadata(measured)
    assert meta["time_gate_enabled"] == dataset["time_gate"]
    assert float(measured["profile_quality_threshold"]) == threshold
    if dataset["time_gate"]:
        original = load_measurement("data/3d/quality_q0p30/measurement_inputs.npz")
        np.testing.assert_array_equal(measured["raw_observed_S22"], original["observed_S22"])
    selected = measured["frequency_hz"][measured["shared_fit_mask"]]
    if not len(selected):
        raise ValueError("No frequencies pass this gate/quality combination")
    report = dict(dataset, selected_frequency_count=len(selected),
                  selected_frequencies_hz=selected.tolist(), preprocessing=meta,
                  input_fingerprints=input_fingerprints(data))
    write_json(data / "prepared.json", report)
    print(json.dumps(report), flush=True)


def hardware():
    backend = backend_info()
    if backend["backend"] != "cuda":
        raise RuntimeError("The geometry and export jobs require CUDA; no CPU fallback")
    return dict(backend=backend, node=socket.gethostname(),
                slurm_job=os.environ.get("SLURM_JOB_ID"))


def open_problem(case, geometry=None):
    data = Path(case["data_directory"])
    parent = None
    if case.get("geometry_mode") == "seq":
        parent = sequential_parent(data, case["scale_fit_stage"], geometry)
        if parent != case["thread_fit"]:
            raise ValueError("The dFix fit changed since this sequential run was planned")
    problem = EndpointFitProblem(data / "bank_fit", data / "measurement_inputs.npz", data / "beam_prior.npz",
                                 geometry_mode=case.get("geometry_mode"), thread_positions=case.get("thread_positions"),
                                 nominal_geometry=geometry, fixed_thread_shifts_mm=parent["endpoint_shifts_mm"] if parent else None)
    assert problem.profile_quality_threshold == case["quality_threshold"]
    assert problem.preprocessing_metadata["time_gate_enabled"] == case["time_gate"]
    if len(problem.f) != int(problem.eligible.sum()):
        raise ValueError("The fitting bank must contain exactly the selected frequencies")
    return problem


def screen(case, plan):
    problem = open_problem(case, plan["geometry"])
    info = hardware()
    initial = problem.nominal.copy()
    began = time.perf_counter()
    if case.get("search_strategy", "legacy") == "blocks":
        starts, design = block_starts(problem, case["scale_fit_stage"])
        screened = dict(design, block_design=design, families=[name for name, _ in starts],
                        parameters=[q.tolist() for _, q in starts], selected_indices=list(range(1, len(starts))))
    else:
        screened = screen_nominal_candidates(problem, initial, scale_fit_stage=case["scale_fit_stage"])
        screened = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in screened.items()}
    screened.update(info, nominal_parameters=initial.tolist(), seconds=time.perf_counter() - began,
                    input_fingerprints=input_fingerprints(case["data_directory"]),
                    source_sha256=plan["source_sha256"])
    write_json(Path(case["output_directory"]) / "screen.json", screened)


def fit(case, plan, index):
    problem = open_problem(case, plan["geometry"])
    info = hardware()
    output = Path(case["output_directory"])
    initial = problem.nominal.copy()
    fingerprints = input_fingerprints(case["data_directory"])
    if index:
        screened = json.loads((output / "screen.json").read_text())
        assert screened["input_fingerprints"] == fingerprints
        if not 1 <= index <= len(screened["selected_indices"]):
            raise ValueError(f"Start {index} is outside this search design")
        initial = np.asarray(screened["parameters"][screened["selected_indices"][index - 1]])
    output /= f"start_{index}"
    began = time.perf_counter()
    iterations = 0
    stage = case["scale_fit_stage"]
    initial_loss = problem.loss(initial, scale_fit_stage=stage)

    def progress(q):
        nonlocal iterations
        iterations += 1
        record = dict(iteration=iterations, parameters=np.asarray(q).tolist(),
                      loss=problem.loss(q, scale_fit_stage=stage), seconds=time.perf_counter() - began)
        write_json(output / "checkpoint.json", record)
        print(json.dumps(record), flush=True)

    if case.get("search_strategy", "legacy") == "blocks":
        family = screened["families"][index] if index else "legacy_0"
        local = refine_search_route(problem, initial, stage, family, callback=progress)
        q = np.asarray(local["parameters"])
        record = dict(info, success=local["success"], status=local["status"], message=local["message"],
                      final_loss=local["loss"], iterations=local["iterations"],
                      function_evaluations=local["evaluations"], gradient_evaluations=local["gradient_evaluations"])
    else:
        result = fit_full_tilt(problem, initial, maxiter=180, callback=progress, scale_fit_stage=stage)
        q = result.x
        record = dict(info, success=bool(result.success), status=int(result.status), message=str(result.message),
                      final_loss=float(result.fun), iterations=int(result.nit),
                      function_evaluations=int(result.nfev), gradient_evaluations=int(result.njev))
    record.update(parameters=q.tolist(), initial_parameters=initial.tolist(), initial_loss=float(initial_loss),
                  fit_seconds=time.perf_counter() - began, geometry_refitted=True,
                  scale_fit_stage=stage, profile_quality_threshold=case["quality_threshold"],
                  fit_frequency_count=len(problem.f), input_fingerprints=fingerprints,
                  source_sha256=plan["source_sha256"], feasible=problem.feasible(q),
                  preprocessing=problem.preprocessing_metadata)
    record["geometry_mode"] = problem.geometry_mode
    record["thread_positions"] = problem.thread_positions
    record["endpoint_adjustment_bound_mm"] = problem.endpoint_bound
    if "thread_fit" in case:
        record["thread_fit"] = case["thread_fit"]
    write_json(output / "complete.json", record)
    print(json.dumps(record), flush=True)


def export(case, plan):
    output = Path(case["output_directory"])
    screened = json.loads((output / "screen.json").read_text())
    count = 1 + len(screened["selected_indices"])
    runs = [json.loads((output / f"start_{i}/complete.json").read_text()) for i in range(count)]
    for run in runs:
        assert run["input_fingerprints"] == input_fingerprints(case["data_directory"])
        assert run["source_sha256"] == plan["source_sha256"]
    families = list(screened.get("families", (f"legacy_{i}" for i in range(count))))
    if "block_design" in screened:
        parent = continuation_index([r["final_loss"] for r in runs], [r["success"] and r["feasible"] for r in runs])
        if parent is not None:
            problem = open_problem(case, plan["geometry"])
            began = time.perf_counter()
            local = continue_feasible_route(problem, runs[parent]["parameters"], case["scale_fit_stage"])
            continued = dict(runs[parent], **hardware())
            continued.update(parameters=local["parameters"], initial_parameters=local["initial_parameters"],
                             final_loss=local["loss"], initial_loss=runs[parent]["final_loss"],
                             status=local["status"], success=local["success"], iterations=local["iterations"],
                             message=local["message"], function_evaluations=local["evaluations"],
                             gradient_evaluations=local["gradient_evaluations"], fit_seconds=time.perf_counter()-began,
                             feasible=problem.feasible(np.array(local["parameters"]), tol=2e-8))
            families.append("continue_" + families[parent])
            runs.append(continued)
    eligible = [i for i, run in enumerate(runs) if run["success"] and run["feasible"] and np.isfinite(run["final_loss"])]
    if not eligible:
        raise RuntimeError("No search start converged to a feasible geometry")
    minimum = min(runs[i]["final_loss"] for i in eligible)
    best = next(i for i in eligible if runs[i]["final_loss"] <= minimum + 1e-8)
    details = dict(runs[best])
    design = screened.get("block_design")
    if design is None:
        design = dict(policy="Nominal first, deterministic nominal-derived proposals, lowest converged residual",
                      seed=DEFAULT_SEARCH_SEED, samples=64, restarts=count-1, loss_tie_tolerance=1e-8,
                      nominal_parameters=screened["nominal_parameters"], coarse_evaluations=len(screened["losses"]),
                      candidate_pool_sha256=screened["candidate_pool_sha256"])
    else:
        design = dict(design, policy="Nominal controls plus feasible disk-gap and thread-end search")
    details.update(hardware(), starts=len(runs), iterations=sum(r["iterations"] for r in runs),
                   selected_local_iterations=runs[best]["iterations"],
                   function_evaluations=sum(r["function_evaluations"] for r in runs) + design["coarse_evaluations"],
                   initial_parameters=screened["nominal_parameters"], initial_loss=runs[0]["initial_loss"],
                   fit_seconds=sum(r["fit_seconds"] for r in runs) + screened["seconds"],
                   fit_timing="Sum of parallel starts and screening",
                   search=dict(design, selected_start=best, minimum_converged_loss=minimum,
                               starts=[dict(initial_parameters=r["initial_parameters"], success=r["success"],
                                            message=r["message"], loss=r["final_loss"], parameters=r["parameters"],
                                            iterations=r["iterations"], evaluations=r["function_evaluations"],
                                            family=families[i])
                                       for i, r in enumerate(runs)]))
    target = Path(case["result_directory"])
    report = export_analysis(runs[best]["parameters"], details, target, output / "export",
                             geometry=plan["geometry"], data_dir=case["data_directory"])
    write_json(output / "exported.json", dict(result_directory=str(target), selected_start=best, report=report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "screen", "fit", "export"))
    parser.add_argument("name", help="Dataset or case key from the plan")
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("--plan", default="outputs/3d_variants/plan.json")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    source_root = Path(__file__).resolve().parents[1]
    for name, expected in plan["source_sha256"].items():
        if hashlib.sha256((source_root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Analysis source changed since submission: {name}")
    if args.action == "prepare":
        prepare_dataset(plan["datasets"][args.name])
    elif args.action == "screen":
        screen(plan["cases"][args.name], plan)
    elif args.action == "fit":
        if args.index is None or args.index < 0:
            parser.error("fit requires a start index")
        fit(plan["cases"][args.name], plan, args.index)
    else:
        export(plan["cases"][args.name], plan)


if __name__ == "__main__":
    main()
