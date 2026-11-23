"""Compare two complete twelve-configuration result directories frequency by frequency."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from src.analysis_3d_reports import comparison_directory
from src.degeneracy_results import fit_digest
from scripts.plot_geometry_optimizer_comparison import plot


def metrics(data, stage):
    use = data["eligible"]
    unscaled = data["geometry_relative_residual"]
    scaled = data["relative_residual"]
    rms = lambda r: float(np.sqrt(np.mean(r[use] ** 2)))
    boost = data["beta2_conditional"]
    index = int(np.argmax(boost))
    resonance = np.flatnonzero(data["frequency_hz"] == 20.825e9).item()
    template, y = data["template_S22"][use], (data["observed_S22"] - data["fitted_background"])[use]
    ny = np.linalg.norm(y, axis=1)
    amplitude = float(np.sqrt(np.mean(np.sum(abs(template) ** 2, axis=1) / ny**2)))
    overlap = float(np.mean(np.real((template.conj() * y).sum(axis=1)) / ny**2))
    np.testing.assert_allclose(rms(unscaled) ** 2, 1 + amplitude**2 - 2 * overlap, rtol=1e-10)
    return dict(
        objective_pct=100 * rms(scaled if stage == "profiled" else unscaled),
        unscaled_pct=100 * rms(unscaled),
        scaled_pct=100 * rms(scaled),
        model_amplitude_pct=100 * amplitude,
        in_phase_correlation=overlap / amplitude if amplitude else 0,
        unscaled_below_zero_predictor_bins=int(sum(unscaled[use] < 1)),
        boost_20p825=float(boost[resonance]),
        unscaled_boost_20p825=float(data["beta2_received_geometry_only"][resonance]),
        peak_boost=float(boost[index]),
        peak_GHz=float(data["frequency_hz"][index] / 1e9),
    )


def summarize(old_root, new_root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, provenance, spectra = [], {}, []
    profile_dir = new_root / "notebooks/3d_analysis/degeneracy_results"
    for gated in (False, True):
        for policy, stage in (("after", "after_geometry"), ("during", "profiled")):
            for mode in ("var", "tFix", "dFix"):
                case = f"{'gated' if gated else 'ungated'}_{mode}_{policy}"
                sub = comparison_directory(gated, 0.30, mode) / stage
                folders = [old_root / sub, new_root / sub]
                manifests = [json.loads((d / "run_manifest.json").read_text()) for d in folders]
                assert manifests[0]["input_fingerprints"] == manifests[1]["input_fingerprints"]
                data = []
                for folder in folders:
                    with np.load(folder / "disk_tilts_threads.npz") as f:
                        data.append(
                            {
                                key: f[key]
                                for key in (
                                    "frequency_hz",
                                    "eligible",
                                    "geometry_relative_residual",
                                    "relative_residual",
                                    "parameters",
                                    "beta2_conditional",
                                    "beta2_received_geometry_only",
                                    "trace_index",
                                    "signed_line_m",
                                    "xy_m",
                                    "observed_S22",
                                    "fitted_background",
                                    "template_S22",
                                    "scale_fit_stage",
                                )
                            }
                        )
                previous, new = data
                for key in (
                    "frequency_hz",
                    "eligible",
                    "trace_index",
                    "signed_line_m",
                    "xy_m",
                    "observed_S22",
                    "fitted_background",
                    "scale_fit_stage",
                ):
                    np.testing.assert_array_equal(previous[key], new[key])
                assert new["scale_fit_stage"].item() == stage and len(new["frequency_hz"]) == 401
                row = dict(case=case, selected_frequencies=int(sum(new["eligible"])))
                nominal_residuals = []
                for folder in folders:
                    with np.load(folder / "nominal_geometry" / "disk_tilts_threads.npz") as nominal:
                        for key in ("frequency_hz", "eligible"):
                            np.testing.assert_array_equal(nominal[key], new[key])
                        nominal_residuals.append(nominal["geometry_relative_residual"][new["eligible"]])
                np.testing.assert_allclose(*nominal_residuals, rtol=1e-9, atol=1e-12)
                row["nominal_unscaled_pct"] = 100 * np.sqrt(np.mean(nominal_residuals[0] ** 2))
                row.update(best_boost_profile_rms_pct=None, boost_at_best_profile_point=None)
                profile = profile_dir / f"{case}.json"
                if profile.is_file():
                    record = json.loads(profile.read_text())
                    use = new["eligible"]
                    measured = (new["observed_S22"] - new["fitted_background"])[use]
                    digest = fit_digest(
                        new["frequency_hz"][use], new["parameters"], measured, new["template_S22"][use]
                    )
                    if record["case"] != case or record["fit_digest"] != digest:
                        raise ValueError(
                            f"Boost-profile results do not match the exported geometry for {case}"
                        )
                    point = min(record["profiles"]["boost"]["points"], key=lambda p: p["rms"])
                    row.update(
                        best_boost_profile_rms_pct=100 * point["rms"],
                        boost_at_best_profile_point=point["x"],
                    )
                for label, d, manifest in zip(("previous", "new"), data, manifests):
                    m = metrics(d, stage)
                    np.testing.assert_allclose(
                        m["objective_pct"], 100 * np.sqrt(manifest["final_loss"]), rtol=2e-8
                    )
                    row.update({label + "_" + k: v for k, v in m.items()})
                    search = manifest["search"]
                    row[label + "_screen_evaluations"] = int(search["coarse_evaluations"])
                    row[label + "_local_evaluations"] = sum(
                        int(route["evaluations"]) for route in search["starts"]
                    )
                    row[label + "_local_routes"] = len(search["starts"])
                row["improvement_pp"] = row["previous_objective_pct"] - row["new_objective_pct"]
                row["relative_loss_reduction_pct"] = 100 * (
                    1 - (row["new_objective_pct"] / row["previous_objective_pct"]) ** 2
                )
                rows.append(row)
                provenance[case] = dict(
                    input_fingerprints=manifests[1]["input_fingerprints"],
                    previous_parameters=previous["parameters"].tolist(),
                    new_parameters=new["parameters"].tolist(),
                    search=manifests[1]["search"],
                    previous_search=manifests[0]["search"],
                    final_loss=manifests[1]["final_loss"],
                    dense_bins=len(new["frequency_hz"]),
                )
                for i, f in enumerate(new["frequency_hz"]):
                    spectrum = dict(
                        case=case, frequency_GHz=float(f / 1e9), selected=int(new["eligible"][i])
                    )
                    for label, d in zip(("previous", "new"), data):
                        spectrum.update(
                            {
                                label + "_" + key: float(d[field][i])
                                for key, field in (
                                    ("unscaled_residual", "geometry_relative_residual"),
                                    ("scaled_residual", "relative_residual"),
                                    ("geometry_boost", "beta2_received_geometry_only"),
                                    ("scaled_boost", "beta2_conditional"),
                                )
                            }
                        )
                    spectra.append(spectrum)
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "spectra.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=spectra[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(spectra)
    (out / "fits.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    plot(out)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-root",
        type=Path,
        required=True,
        help="Previous project root, or snapshot containing data/3d",
    )
    parser.add_argument("--new-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("notes/geometry_optimizer"))
    args = parser.parse_args()
    summarize(args.old_root, args.new_root, args.output)
