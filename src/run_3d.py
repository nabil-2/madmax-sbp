"""Run either scale-fit policy, or both, from the same nominal geometry.

Run on a compute node with MADMAX_SBP_BACKEND=cuda. Use --prepare to refit
measurement/beam inputs and select the fitting frequencies before optimization.
"""

from pathlib import Path
import argparse
import hashlib
import tomllib
import json
import os
import socket
import time
import shutil
import subprocess
import sys

import numpy as np

from .analysis_3d import (
    EndpointFitProblem,
    save_result,
    NOM_Z_MM,
    SCALE_FIT_STAGES,
    validate_scale_fit_stage,
)
from .receive_field import NOM_DISKS_MM
from .geometry_search import fit_geometry_search, DEFAULT_SEARCH_SEED
from .analysis_3d_exports import (
    conditional_bands,
    midpoint_maps,
    nominal_midpoint_maps,
    Q,
)
from .analysis_3d_inputs import load_measurement
from .julia_physics import backend_info


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare_inputs():
    """Refit raw measurement diagnostics/beam and select immutable bank modes."""
    from .analysis_3d_inputs import prepare_measurement, prepare_beam

    data = Path("data/3d")
    prepare_measurement(
        Path("data/spider_bead_pull_runs/run_20261025_141003"),
        data / "measurement_inputs.npz",
    )
    measurement = load_measurement(data / "measurement_inputs.npz")
    prepare_beam(
        Path("data/reference_data/beam_measurements/measurement_2026_08_11_13_00.hdf5"),
        data / "beam_prior.npz",
        measurement["frequency_hz"],
    )
    source, target = data / "bank_full401", data / "bank_fit"
    target.mkdir(exist_ok=True)
    manifest = tomllib.loads((source / "manifest.toml").read_text())
    manifest["arrays"].pop("air_P", None)  # Never used by the direct runtime solver.
    for name, spec in manifest["arrays"].items():
        if name != "frequencies_hz":
            destination = target / spec["file"]
            if destination.exists():
                destination.unlink()
            destination.hardlink_to(source / spec["file"])
    f = measurement["frequency_hz"][measurement["shared_fit_mask"]]
    file = target / "frequencies_hz.bin"
    if file.exists():
        file.unlink()
    file.write_bytes(np.asarray(f, dtype="<f8").tobytes(order="F"))
    manifest["arrays"]["frequencies_hz"].update(
        file=file.name,
        shape=[len(f)],
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
    manifest["metadata"].update(
        fit_frequency_count=len(f),
        runtime="Direct native Julia CPU/CUDA propagation; no sampled air_P array",
    )
    manifest["metadata"]["config"]["frequencies_hz"] = f.tolist()
    # All bank manifest leaves are JSON-compatible scalars/lists, which are also
    # valid TOML values; only table headers need separate serialization.
    tables = []

    def append_table(table, prefix=()):
        leaves = [(k, v) for k, v in table.items() if not isinstance(v, dict)]
        if prefix:
            tables.append("[" + ".".join(prefix) + "]")
        tables.extend(k + " = " + json.dumps(v) for k, v in leaves)
        tables.append("")
        for key, value in table.items():
            if isinstance(value, dict):
                append_table(value, (*prefix, key))

    append_table(manifest)
    (target / "manifest.toml").write_text("\n".join(tables))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def nominal_parameters(geometry):
    """The defined starting point for both production fits."""
    q = np.zeros(17)
    q[:3] = np.asarray(geometry["nominal_disk_nearface_z_mm"]) - NOM_DISKS_MM
    q[3:9] = np.asarray(geometry["nominal_disk_slopes_mrad"]).ravel()
    q[9:] = np.repeat(np.asarray(geometry["nominal_thread_z_mm"]) - NOM_Z_MM, 2)
    return q


def input_fingerprints():
    return {
        str(path): digest(path)
        for path in map(
            Path,
            (
                "data/3d/measurement_inputs.npz",
                "data/3d/beam_prior.npz",
                "data/3d/bank_fit/manifest.toml",
                "data/3d/bank_full401/manifest.toml",
                "config/disk_surfaces/manifest.json",
            ),
        )
    }


def export_analysis(
    parameters,
    details,
    result_dir,
    output_dir,
    *,
    geometry=None,
    selected_problem=None,
    include_nominal=True,
):
    """Complete a successful fit: dense spectrum, bands and field exports.

    A recorded, already completed fit can be supplied without optimizing again.
    Its input hashes must agree with the present immutable analysis inputs.
    """
    from .analysis_3d_exports import longitudinal_field_integrals

    stage = validate_scale_fit_stage(details["scale_fit_stage"])
    if not details.get("success", False):
        raise ValueError("Only a converged fit can be exported")
    fingerprints = input_fingerprints()
    if details.get("input_fingerprints") != fingerprints:
        raise ValueError("Completed fit inputs differ from the current analysis inputs")
    began = time.perf_counter()
    data, result, output = Path("data/3d"), Path(result_dir), Path(output_dir)
    result.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    geometry = geometry or json.loads(
        Path("config/full_tilt_geometry.json").read_text()
    )
    measurement, beam = data / "measurement_inputs.npz", data / "beam_prior.npz"
    selected = selected_problem or EndpointFitProblem(
        data / "bank_fit", measurement, beam
    )
    q = np.asarray(parameters, float)
    if not selected.feasible(q):
        raise ValueError("Completed fit violates the geometry constraints")
    details = dict(details)
    _, fit_arrays = save_result(selected, q, output / "selected", details)
    final_loss = selected.loss(q, scale_fit_stage=stage)
    np.testing.assert_allclose(final_loss, details["final_loss"], rtol=1e-7, atol=1e-9)
    dense = EndpointFitProblem(data / "bank_full401", measurement, beam)
    details["export_frequency_count"] = len(dense.f)
    record, arrays = save_result(dense, q, result, details)
    ix = np.searchsorted(dense.f, selected.f)
    for key in (
        "predicted_S22",
        "quadratic_scale",
        "beta2_conditional",
        "relative_residual",
        "geometry_relative_residual",
        "directional_waves_V_per_m",
    ):
        np.testing.assert_allclose(
            arrays[key][ix], fit_arrays[key], rtol=2e-9, atol=1e-10
        )
    raw = load_measurement(measurement)
    rows = np.searchsorted(raw["trace_index"], arrays["trace_index"])
    np.testing.assert_array_equal(raw["observed_S22"][rows].T, arrays["observed_S22"])
    if not np.all(np.isfinite(arrays["beta2_conditional"])) or np.any(
        arrays["beta2_conditional"] < 0
    ):
        raise ValueError("Invalid dense boost")
    np.savez_compressed(
        result / "conditional_bands.npz",
        frequency_hz=dense.f,
        quantiles=conditional_bands(arrays, dense.fit_threads, draws=1000),
        quantile_probabilities=Q,
    )
    frequencies = (20.795e9, 20.825e9, 21e9)
    midpoint_maps(dense, q, result, frequencies_hz=frequencies)
    if include_nominal:
        nominal_midpoint_maps(
            data / "bank_full401",
            measurement,
            beam,
            geometry,
            result / "nominal_geometry",
            frequencies_hz=frequencies,
        )
    sections = longitudinal_field_integrals(arrays, data / "bank_fit", beam, 20.825)
    np.savez_compressed(result / "longitudinal_field_integrals.npz", **sections)
    record.update({k: v for k, v in geometry.items() if k.startswith("nominal_")})
    write_json(result / "disk_tilts_threads.json", record)
    report = dict(
        details,
        stage="complete",
        export_seconds=time.perf_counter() - began,
        parameters=q.tolist(),
        geometry_fit_relative_rms=record["geometry_fit_relative_rms"],
        unscaled_pooled_relative_rms=record["unscaled_pooled_relative_rms"],
        postfit_scaled_pooled_relative_rms=record["postfit_scaled_pooled_relative_rms"],
        minimum_bead_surface_clearance_mm=record[
            "minimum_continuous_bead_surface_clearance_mm"
        ],
        peak_frequency_GHz=float(dense.f[np.argmax(arrays["beta2_conditional"])] / 1e9),
        peak_beta2=float(np.max(arrays["beta2_conditional"])),
        maximum_mirror_termination_residual=float(
            np.max(arrays["mirror_termination_residual"])
        ),
        maximum_reflected_power_fraction=float(
            np.max(arrays["reflected_power_fraction"])
        ),
        dense_selected_comparison="passed",
        raw_data_identity="passed",
        transients_excluded=bool(raw.get("transients_excluded", True)),
    )
    write_json(output / "complete.json", report)
    write_json(result / "run_manifest.json", report)
    print(json.dumps(report), flush=True)
    return report


def activate_result(result_dir):
    """Explicitly select one completed branch for the existing single-case view."""
    result, data = Path(result_dir), Path("data/3d")
    for path in result.iterdir():
        if path.is_file() and path.suffix in (".npz", ".json"):
            shutil.copy2(path, data / path.name)
    if (result / "nominal_geometry").exists():
        shutil.copytree(
            result / "nominal_geometry", data / "nominal_geometry", dirs_exist_ok=True
        )
    shutil.copy2(result / "disk_tilts_threads.json", "config/full_tilt_geometry.json")

    provenance_path = Path("config/analysis_3d_provenance.json")
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        record = json.loads((result / "disk_tilts_threads.json").read_text())
        manifest = json.loads((result / "run_manifest.json").read_text())
        provenance.update(
            scope=record["geometry_objective"],
            geometry_fit_scale=record["geometry_fit_scale"],
            scale_fit_stage=record["scale_fit_stage"],
            fit_details=record["fit_details"],
            validation=manifest,
            active_result_directory=str(result),
        )
        for path in data.iterdir():
            if path.is_file() and path.suffix in (".npz", ".json"):
                provenance.setdefault("files", {})[str(path)] = dict(
                    sha256=digest(path), bytes=path.stat().st_size
                )
        write_json(provenance_path, provenance)


def run(
    output_dir,
    maxiter=180,
    *,
    scale_fit_stage="after_geometry",
    result_dir=None,
    activate=False,
    restarts=2,
    search_samples=64,
    search_seed=DEFAULT_SEARCH_SEED,
):
    stage = validate_scale_fit_stage(scale_fit_stage)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = Path(result_dir or f"data/3d/scale_comparison/{stage}")
    geometry = json.loads(Path("config/full_tilt_geometry.json").read_text())
    problem = EndpointFitProblem(
        "data/3d/bank_fit", "data/3d/measurement_inputs.npz", "data/3d/beam_prior.npz"
    )
    initial = nominal_parameters(geometry)
    loss = lambda q: problem.loss(q, scale_fit_stage=stage)
    initial_loss = loss(initial)
    began = time.perf_counter()
    iterations = 0

    def progress(q, *, start_index=0):
        nonlocal iterations
        iterations += 1
        checkpoint = dict(
            scale_fit_stage=stage,
            search_start=start_index,
            iteration=iterations,
            loss=loss(q),
            parameters=np.asarray(q).tolist(),
            elapsed_seconds=time.perf_counter() - began,
        )
        write_json(output / "checkpoint.json", checkpoint)
        print(json.dumps(checkpoint), flush=True)

    opt = fit_geometry_search(
        problem,
        initial,
        maxiter=maxiter,
        callback=progress,
        scale_fit_stage=stage,
        restarts=restarts,
        samples=search_samples,
        seed=search_seed,
    )
    details = dict(
        geometry_refitted=True,
        success=bool(opt.success),
        message=str(opt.message),
        status=int(opt.status),
        iterations=sum(r["iterations"] for r in opt.search["starts"]),
        selected_local_iterations=int(opt.nit),
        function_evaluations=sum(r["evaluations"] for r in opt.search["starts"])
        + opt.search["coarse_evaluations"],
        gradient_evaluations=int(opt.njev),
        initial_loss=float(initial_loss),
        final_loss=float(opt.fun),
        start_name="Nominal geometry with deterministic nominal-derived exploration",
        initial_parameters=initial.tolist(),
        starts=len(opt.search["starts"]),
        search=opt.search,
        scale_fit_stage=stage,
        input_fingerprints=input_fingerprints(),
        backend=backend_info(),
        fit_seconds=time.perf_counter() - began,
        node=socket.gethostname(),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        fit_frequency_count=len(problem.f),
    )
    write_json(output / "optimization.json", dict(details, parameters=opt.x.tolist()))
    if not opt.success:
        raise RuntimeError("Geometry fit did not converge; see optimization.json")
    report = export_analysis(
        opt.x, details, result, output, geometry=geometry, selected_problem=problem
    )
    if activate:
        activate_result(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale-fit-stage", choices=SCALE_FIT_STAGES, default="after_geometry"
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="Run both modes from nominal geometry into separate folders",
    )
    parser.add_argument(
        "--output-dir", help="Run-log directory; default outputs/scale_comparison/MODE"
    )
    parser.add_argument(
        "--result-dir",
        help="Single-mode output directory; default data/3d/scale_comparison/MODE",
    )
    parser.add_argument("--maxiter", type=int, default=180)
    parser.add_argument(
        "--restarts",
        type=int,
        default=2,
        help="Additional local fits from nominal-derived proposals; 0 keeps the original single start",
    )
    parser.add_argument(
        "--search-samples",
        type=int,
        default=64,
        help="Sobol proposals to screen in addition to thread-offset sign combinations",
    )
    parser.add_argument("--search-seed", type=int, default=DEFAULT_SEARCH_SEED)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Recreate measurement/beam inputs and subset bank first",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Select this completed mode for legacy single-case outputs",
    )
    args = parser.parse_args()
    if args.restarts < 0 or args.search_samples < 0:
        parser.error("--restarts and --search-samples must be nonnegative")
    if args.both and (args.result_dir or args.activate):
        parser.error(
            "--both uses separate per-mode directories and cannot activate two results"
        )
    if args.prepare:
        prepare_inputs()
    if args.both:
        # Separate workers release each mode's large CUDA workspaces before the
        # next run; neither geometry nor field results pass between optimizers.
        for stage in SCALE_FIT_STAGES:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.run_3d",
                    "--scale-fit-stage",
                    stage,
                    "--output-dir",
                    str(Path(args.output_dir or "outputs/scale_comparison") / stage),
                    "--maxiter",
                    str(args.maxiter),
                    "--restarts",
                    str(args.restarts),
                    "--search-samples",
                    str(args.search_samples),
                    "--search-seed",
                    str(args.search_seed),
                ],
                check=True,
            )
    else:
        run(
            args.output_dir or f"outputs/scale_comparison/{args.scale_fit_stage}",
            args.maxiter,
            scale_fit_stage=args.scale_fit_stage,
            result_dir=args.result_dir,
            activate=args.activate,
            restarts=args.restarts,
            search_samples=args.search_samples,
            search_seed=args.search_seed,
        )


if __name__ == "__main__":
    main()
