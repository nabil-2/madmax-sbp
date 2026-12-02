# MADMAX SBP

**SBP means spider bead pull.**

[Documentation: verification, data taking and analysis](https://max-display005.tail6d0c52.ts.net/)
describes the code and mathematical steps. Sphinx sources live in `docs/` and
GitHub Actions publishes them to GitHub Pages. The 1D/3D booster models and the
bead-response calculation are treated as black boxes; the bead-response page
cites Egge et al.

The first workflow, **SBP verification**, checks how well a few lines from a full
bead-pull grid reproduce its transverse field and coherent transverse integrals.
Open [sbp_verification.ipynb](sbp_verification.ipynb) and run it from top to bottom.

Measurement analysis notebooks:

- [sbp_1d_analysis.ipynb](sbp_1d_analysis.ipynb): original measurement and 1D plot sequence.
- [3D analysis notebooks](notebooks/3d_analysis/README.md): the sixteen default q < 0.30 gate, scale and geometry combinations, with earlier analyses in `historical/`.
- [3D scale comparison](notebooks/3d_analysis/sbp_3d_scale_comparison_var.ipynb): compare both scaling policies with matched gate/q inputs.
- [Browse the plot gallery](https://max-display005.tail6d0c52.ts.net/analysis/plot_gallery.html) to compare saved notebook figures across configurations and download them as PNGs.

For measurement preparation and acquisition:

- [sbp_calibration.ipynb](sbp_calibration.ipynb): record each sub-thread's XYZ
  endpoints and motor step anchors, then save the calibration.
- [sbp_acquisition.ipynb](sbp_acquisition.ipynb): preview the scan, acquire VNA
  traces and inspect the saved run.

Both notebooks start in simulation mode and run without instruments.

## Setup

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra notebook
uv run jupyter lab
```

Or use Python 3.11 or newer:

```bash
python -m pip install numpy scipy h5py matplotlib pandas tqdm jupyterlab ipykernel DFO-LS quadprog
python -m jupyter lab
```

Run Jupyter from this repository's root.

## Files

- `src/sbp_verification.py`: gap and plane selection, running the analysis,
  comparison metrics and saving results.
- `src/verification_core.py`: the original time gating, background subtraction,
  field extraction, line selection, complex Gaussian fit and integration.
- `src/verification_plots.py`: field maps and transverse-integral comparisons.
- `src/verification_diagnostics.py`: the original sampling, background,
  alignment, complex-field, integral-frequency and illustrative mode plots.
- `sbp_verification.ipynb`: configuration, analysis steps and plots.
- `src/calibration.py`: per-sub-thread position conversion and calibration files.
- `src/motor.py`: real/simulated motor, stored position/home and travel limits.
- `src/acquisition.py`: configuration, VNA readout, scan execution and logging.

Functions live in `src/`; the notebooks import and use them. Hardware dependencies
are optional and are only needed when connecting real instruments.

## Calibration and data acquisition

Both notebooks default to simulation with four sub-threads and write under
`outputs/`. The VNA test mode stores zero traces to exercise scan execution
and logging.

For a real setup, install the instrument dependencies and initialize the local
configuration and calibration from the recorded setup:

```bash
uv sync --extra notebook --extra hardware
cp -n config/measurement_config.example.json config/measurement_config.json
cp -n config/bead_pull_calibration.example.json config/bead_pull_calibration.json
```

The bundled calibration uses the x/y endpoints and motor counts recorded on
2026-10-25. Both ends of each thread use its nominal 3D height from
`nominal_thread_z_mm` in `config/full_tilt_geometry.json`, with z increasing
from the mirror towards the antenna. Check that the four thread
paths, motor reference and travel limits still match the setup. The saved
measurement profile uses a 5 mm scan step, 1 s settling time and a 2001-point S22 sweep
from 18 to 24 GHz. Preview the scan in the acquisition notebook. To recalibrate,
review the XYZ endpoints in the calibration notebook (centimetres by default),
set `SIMULATE=False`, capture both step counts per thread and save.

To record the nine carriage positions with an existing configuration, copy the
`interferometers` block from the example into `config/measurement_config.json`
beside `vna`. Check the disk-to-IP mapping and the cabling of front-panel axes
1–3 to the three supports on each disk. The example uses the photographed labels
for disks 1 and 2 and assigns the remaining address (`192.168.3.5`) to disk 3.
Omitting the block or setting it to `null` disables IDS recording.

Acquisition reads the three absolute optical positions per disk over TCP port
9090. A read-only mode query selects the RPC namespace independently for each
device (`ids` on firmware 1.7.9 and `sen` on 2.0.0). An idle IDS starts
measuring automatically. A device already measuring
keeps its reference and continues measuring after the scan. During homing,
travel, settling and VNA sweeps, a background sampler polls the three devices
in disk order. `sample_interval_s` sets the target interval between rounds
(default 1 s). Each disk has its own host UTC read-completion timestamp in the
CSV, on the same clock as the scan log. Axis values are in picometres relative
to the instrument's optical reference. A device error fails the scan and
previously flushed samples remain available. Running with both simulation
flags records zero positions and marks them simulated in the manifest.
[attocube IDS position API](https://github.com/attocube-systems/IDS-APIs/blob/a073d01490cd9f3b69caee552764533cc3824bcb/python/displacement.py)

Each sub-thread's scale is its step span divided by its XYZ endpoint separation.
Coordinate fields saved as `*_xyz_m` and scan distances are in metres. The
calibration keeps the old schema (version 2), including start/end margins.

The real motor keeps its logical position and manually chosen home in
`~/.madmax_bead_pull/motor_state.json`, shared with the original software.
`stepper.state_file` can select another file. This rig has no hardware limit
switch; home is a manually established reference. The original travel-limit,
move-size, timeout and emergency-stop handling is retained. Background jogging
keeps the notebook STOP button responsive. After an emergency stop, re-establish
the position with `motor.set_position(known_steps)` before further motion.

Acquisition also runs from the command line. A quick instrument-free example:

```bash
uv run python -c "from src.acquisition import create_demo_config; create_demo_config('outputs/demo')"
uv run python -m src.acquisition --config outputs/demo/measurement_config.json --dry-run
uv run python -m src.acquisition --config outputs/demo/measurement_config.json --simulate --vna-testmode
```

For a real run, use your local config and omit the simulation flags. Each run
writes a timestamped folder under `output.root` unless `output.directory` is set.
Existing scan files are refused unless overwrite is explicitly enabled.

| File | Contents |
| --- | --- |
| `s11_traces.h5` | Complex `s_parameter` with axes `(trace, frequency)` and `frequencies_Hz` |
| `scan_log.csv`, `scan_log.jsonl` | Reached bead positions, XYZ coordinates, timestamps and trace indices |
| `interferometer_positions.csv` | One row per polling round with a UTC timestamp and three axis positions in pm for each disk, when configured |
| `scan_manifest.json` | Configuration, calibration, completion status and measured-point count |
| `vna_log.txt` | Communication log when a real VNA is connected |

The historical HDF5 filename is retained; attributes identify the actual
S-parameter (normally S22, ports 2/2). The instrument's sweep is read back before
writing the frequency axis. Kernel Interrupt aborts a scan and cleanup releases
the motor and VNA. Local configurations, measurement files and generated outputs
are excluded from Git.

Motor/calibration routines and the VNA writer are ported from
`spider-bead-pull-ai/src/bead_pull_controller.py` and
`spider-bead-pull-ai/run_bead_pull_measurement.py`. The implementation was checked
against the original with the same calibration and a short simulated scan;
physical instrument operation has not been tested here.

## Measurement input

Place the full-grid `.hdf5` files in `data/full_bead_pull/`, or set `DATA_DIR` in
the notebook. Measurement data and generated outputs are ignored by Git.

The input format is the same as in the original repository:

- `s11_map`: complex reflection array with axes `(x, y, z, frequency)`.
- `vna_config`: a JSON HDF5 attribute containing `start`, `stop`, `points`.
- `measurement_config`: a JSON HDF5 attribute containing
  `space = [[x_min, x_max], [y_min, y_max], [z_min, z_max]]`, in **millimetres**.

The initial notebook settings use the original four OB300 fixed-disk grid
measurements over 18–24 GHz. It starts with nine frequency bins near 19.5 GHz;
set `FREQUENCY_INDICES=None` to process every acquired frequency. Time gating is
applied before frequency selection.

## Calculation

1. Read the full grids and order the gaps by acquisition z.
2. Time gate the reflection traces with the original 180 ns window, 55 ns offset
   and cosine edges.
3. Subtract a complex affine background estimated from the edge samples.
4. Take a spatially unwrapped complex square root of the reflection change and
   convert it to the finite-bead field estimate using a 2.93 mm alumina bead,
   relative permittivity 9.23 and the 1 W normalization convention.
5. Retain 1–4 lines and selected z planes; fit the original complex fundamental
   Gaussian with phase curvature.
6. Compare the fitted field and its transverse integral with the full grid.

`REFERENCE_ALIGNMENT=True` reproduces the original **reference-assisted**
calculation: full-grid values align the line-wise square-root signs and complex
amplitudes before fitting. The full reference therefore contributes information
to the reduced reconstruction. Set it to `False` to disable that assistance.

A single line does not independently determine the perpendicular beam centre.
The reconstructed transverse shape and its integral depend on the Gaussian model.
The field here includes the bead response; no longitudinal finite-bead
correction or boost fit is applied in this workflow.

## Output

The notebook writes `outputs/sbp_verification/ET_results.npz` and includes all
original verification diagnostic families. Its default three-line configuration
has **19 rendered figures**, with editable labels and automatic PNG/PDF exports
under `plots/verification/L3_Z1_G4/reference_assisted/`. Sampling, preprocessing,
fields, integrals and mode checks have separate subfolders. Changing the line,
plane or gap count, or disabling reference alignment, selects a separate folder.
The NPZ keeps the original downstream input keys:

| Array | Shape | Unit |
| --- | --- | --- |
| `ETs_full` | `(full_z, frequency)` | V m |
| `ETs_reduced` | `(reduced_z, frequency)` | V m |
| `z_full`, `z_reduced` | `(z,)` | m |
| `frequencies` | `(frequency,)` | Hz |

The z arrays retain the original positive acquisition-relative coordinate. An
absolute lab/mirror coordinate conversion belongs to the downstream model.
The file also records the configuration and whether reference alignment was used.

To compare other configurations, change `LINE_COUNT`, `Z_SLICE_COUNT` or
`GAP_COUNT` in the notebook. The original per-gap plane-selection rules are
retained and the selected indices are printed before fitting.

## Origin

The numerical routines are extracted from
[`spider-bead-pull-ai/src/adaptive_bead_pull.py`](https://github.com/nabil-2/spider-bead-pull-ai/blob/9f28201c14dbc6724984ee4ea5e8e05af2fecda3/src/adaptive_bead_pull.py).
The migration removes the old plotting, Slurm and cache orchestration while
preserving the numerical calculations and defaults. The original source SHA-256
is `aae7978eabf8ac849e58057220a7fed735580514e465677032192493ac4b1909`.

Migration check: on an original measurement grid, the old and new routines gave
identical gated traces, fields, fitted parameters and ET arrays for 1–4 lines
at 19.494, 19.500 and 19.506 GHz. The notebook was also executed on all four
original grids using its nine-frequency initial selection. No full-spectrum
reanalysis is claimed by this quick check.

## 1D measurement analysis

The [1D documentation](https://max-display005.tail6d0c52.ts.net/analysis/one_dimensional.html)
explains the SBP trace-to-integral preparation and geometry extension. It treats
the calculations already present in the old `5_` notebook as the **existing 1D
analysis pipeline**: a black box for amplitude fitting, field integration and
boost calculation. Disk-gap fitting already exists there. The backend now uses
the notebook's functions and original MADBead routines directly, including
frequency-outlier rejection and Monte Carlo propagation. Our raw-to-transverse-
integral logic is retained, along with the shared geometry extensions.

Install the Julia dependencies once before enabling recomputation:

```bash
julia --project=julia/analysis_1d -e 'using Pkg; Pkg.instantiate()'
```

Julia must be on `PATH`, or selected through `MADMAX_SBP_JULIA`. The cluster's
`/software/julia/default/bin/julia` is detected automatically. No separate
MADBead checkout is needed; the required original routines are in `src/madbead/`.

Open [sbp_1d_analysis.ipynb](sbp_1d_analysis.ipynb). It retains the plots and their
order from `pipeline_overview.ipynb`: setup, raw complex traces, reference
subtraction, centre finding, radial fields and maps, transverse integration,
longitudinal fits, geometry shifts, boost/residual spectra and the full-grid
comparison. Figure titles and labels remain editable in each plot cell.
Rendered figures are saved in the notebook for viewing on GitHub.

Both analysis notebooks save every displayed figure as **PNG and PDF** under
the root `plots/` folder. They create the directories automatically. The figure
cells expose their titles, axis labels, legend entries, colorbar labels and
annotations as editable keyword arguments, matching the original notebook style.
Edit a string and rerun its cell to update the inline figure and both exports.
Templates such as `{frequency_GHz:.3f}` keep numerical values current; raw
strings such as `r"$|E|$ [V/m]"` support mathematical labels. `PLOT_ROOT` in each
notebook selects the export root.

```text
plots/
  verification/L3_Z1_G4/reference_assisted/
    sampling/
    preprocessing/background/
    fields/
    integrals/frequency/
    model_checks/
  1d/
    measurement/{setup,raw,transverse,incident_beam}/
    both/{fits,fields}/                   # selected GEOMETRY
    geometry_comparison/{fits,geometry,boost,history,residuals}/
    full_bead_comparison/both/
  3d/analysis_historical/
  3d/analysis_scale_during/
  3d/analysis_scale_after/
    measurement/{raw,incident_beam}/
    boost/
    profiles/
    fields/{chords,transverse}/
    geometry/
    residuals/
    full_bead_comparison/
```

`plots/` is ignored by Git. All exports can be recreated by running the notebooks
with the local measurement/result files described below. The notebooks themselves
are committed with their rendered figures included; no external plotting script
is required.

- `src/sbp_analysis.py`: raw line data to radial fields and transverse integrals.
- `src/fit_1D.py`: numeric adapter for the existing Julia 1D analysis pipeline.
- `src/run_1d.jl`: shared geometry amendments and the existing analysis calls.
- `src/existing_1d_functions.jl`, `src/madbead/`: notebook/MADBead routines.
- `src/pipeline_plots.py`: the original measurement and 1D figures.
- `src/full_bead_comparison.py`, `src/full_bead_model.py`: read the saved full-pull
  results and reproduce their model/normalization for comparison.

The four cases keep geometry fixed, adjust disk gaps, adjust thread z, or adjust
both. This longitudinal model has no disk-tilt degrees of freedom; disk and
thread tilts belong to the 3D workflow. The nominal mirror gap is
**7.803 mm**. The existing pipeline propagates its input uncertainties through
100 Monte Carlo draws by default, with an assumed 5% ET error. The shared
geometry fit does not supply an additional covariance estimate. The old
too-few-z fallback and reduced-grid configuration ranking are omitted.

The default notebook reads local copies of these original inputs/results:

```text
data/spider_bead_pull_runs/run_20261025_141003/
    scan_manifest.json, scan_log.csv, s11_traces.h5
data/outputs/run_20261025_141003/
    integrated_fields.npz, integrated_fields_fit_1D_{fixed,gaps,positions,both}.npz
    geometry_correction.json
    history/nominal_gap_8p803mm/   # comparison with previous nominal geometry
data/reference_data/beam_measurements/beam_fit_S31.csv
data/reference_data/beam_measurements/measurement_2026_08_11_13_00.hdf5
data/full_bead_pull/result_bf_21_0.jld2
```

These files are deliberately excluded from Git. They have been copied into the
local checkout; another checkout needs its own measurement files to rerun the
notebook. The saved figures remain viewable without them. Both measurement
pipelines normally discard raw frequencies outside **20–22 GHz before preprocessing**.
The optional 3D time gate is an explicit exception: it filters the full raw
complex sweep before selecting 20–22 GHz.
This includes baseline estimation, centre finding, phase unwrapping and fitting;
the 3D incident beam is fitted directly to raw S31 samples in this band at scan
z = 100 mm, before frequency interpolation. The beam-fit CSV is used only by
the separate 1D reference plots.

The raw incident-beam map and its separate horizontal/vertical Gaussian-fit
comparisons read the S31 HDF5 scan on its acquired grid. They use the nearest
recorded frequency and show percentage residuals, 100 × (data − fit) / fit,
using Gaussian fits performed in the analysis on that raw plane. Horizontal and
vertical cuts have matching colours on the measured map and their separate
comparison figures. Neither the incident-field model nor these 3D diagnostics
reads the old fitted-profile CSV.

The 1D notebook contains the new results from all four geometry cases, using
raw 20–22 GHz data and 100 Monte Carlo draws per retained frequency. The existing
1D analysis pipeline runs after our transverse reconstruction and shared geometry
fit. The optional recompute cell remains disabled so that reopening the notebook
does not launch another fit. The updated loader rejects results from the earlier
backend. The 3D rerun is described below.

The measurement rerun was performed on a compute node, with four geometry cases
in parallel and eight Julia threads per case. Its local run manifest is
`data/outputs/run_20261025_141003/fit_1D_refit_manifest.json`.


## 3D analysis with disk and thread tilts

The [sixteen current 3D notebooks](notebooks/3d_analysis/README.md) use q < 0.30
and cover time gating on/off, scale during/after and four geometry settings.
`var` fits disks and threads together, `tFix` fits disks with nominal threads, and `dFix` fits threads with nominal disks.
`seq` takes the matching `dFix` solution, holds its eight endpoints fixed and fits the disks. The q < 0.20 notebooks
and original historical analysis are in `notebooks/3d_analysis/historical/`. Each contains
the same full plot sequence, with labels editable in its plot cells.

To run both sequential scale policies on the prepared ungated data, use
`python -m src.run_3d --geometry-mode seq --both --data-dir data/3d/quality_q0p30`.
For gated data use `data/3d/time_gated/quality_q0p30`. Each policy reuses its
completed `dFix` result or runs that first stage if it is missing.

All notebooks are in `notebooks/3d_analysis/`. They retain 330 samples and use their own
measurement preprocessing, frequency selection, geometry and field snapshots.
Opening them does not refit the beam or geometry. Raw acquisition plots remain
raw. PNG/PDF exports have separate gate/q subfolders under `plots/3d/`.
Dataset entry points are in `config/analysis_3d_notebooks.json`.

[The scale-fit comparison notebook](notebooks/3d_analysis/sbp_3d_scale_comparison_var.ipynb) overlays both
current procedures, with matching input checks, boost curves, complex residuals,
scales, fitted geometry, field maps and an advantages/disadvantages table.
Both policies start from the same nominal geometry and screen the same feasible disk
and thread configurations. Each policy ranks and refines candidates with its own
complex bead-response residual. The full reports'
rendered plots include
boost curves, raw measurement spectra and dB traces, the actual incident-beam profile,
frequency-selection diagnostics, complex chord fits and backgrounds, field
spectra/maps, nominal/fitted geometry, spatial residuals and the full-pull
comparison. Each plot cell exports PNG/PDF under its case-specific folder, with
editable labels in the notebook. Embedded PNG outputs also work during headless
execution; large measurements, banks and plot exports remain excluded from Git.

The likelihood uses measured **complex S22 samples directly**, at their actual
recorded x/y and nominal or fitted z. `var` and `tFix` fit three disk shifts and two
slopes per disk. `var` also fits two endpoint heights per straight thread,
giving **17 shared geometry parameters**; `tFix` holds those eight shifts at
zero and fits **9 disk parameters**. `dFix` fits **8 endpoint heights** with all three disks
at their nominal positions and tilts. Each
thread's complex linear background is fitted only to its first and last
five valid points and held fixed. By default the geometry fit uses **cν = 1** throughout;
only after all geometry parameters are fixed does a separate least-squares
step fit one complex coefficient per frequency. The explicit alternative
`profiled` recalculates that coefficient analytically at every trial geometry.
Both options report the final scale and scaled boost; they generally select
different geometries because their optimization objectives differ. The Gaussian quality diagnostic currently selects
23 frequencies with all 330 raw points retained; its nuisance offset/slope are
never used as the physical background. Boost follows from the model's receive
coupling multiplied by the magnitude of the post-fit coefficient. It is not fitted as
an independent spectral curve.

- `src/analysis_3d_inputs.py`: raw run → unchanged measured S22, profile diagnostics,
  selected-frequency mask; raw S31 scan → single-plane Gaussian incident beam.
- `src/receive_field.py`, `src/tilted_disks.py`: geometry/beam adapters that call
  the original BoostFractor propagation and stack routines in `src/julia_physics/`.
- `src/disk_surfaces.py`: measured face geometry and continuous curved-face
  clearance bounds.
- `src/exterior_field.py`: direct Fourier propagation to every bead's current z on all four paths, sampled before destination mode projection.
- `src/bead_response.py`: calls to the original MADBead finite-sphere Mie routines.
- `src/analysis_3d.py`: physical scan chords, fit constraints, unit-scale
  SLSQP fitting and post-geometry scale fitting and saved result arrays.
- `src/run_3d.py`: full geometry fit, post-geometry scale fit and dense exports.
- `src/analysis_3d_exports.py`: conditional residual-bootstrap bands and physical
  electric-field maps at horizontal thread midpoint sections.
- `src/analysis_3d_plots.py`: the full-tilt report figures.
- `src/analysis_3d_diagnostics.py`: input, field, background and residual diagnostics.
- `src/build_bank.jl`: CPU/CUDA propagation-bank construction.

The incident beam is fitted directly to the raw S31 scan in the **z = 100 mm**
plane, independently at every acquired 20–22 GHz frequency (10 MHz spacing).
The circular Gaussian fit has four parameters: peak magnitude, 1/e amplitude
radius and transverse centre. These parameters are linearly interpolated in
frequency to the model bins; **no averaging over z** is performed. The model
centres this one fitted Gaussian on the disk axis, assumes flat phase and
normalizes its whole-plane incident power to 1 W. The scan origin is not
registered to the mirror; no axial transport from the scan is inferred.
Beam width and alignment stay fixed during the geometry fit. The notebook
prepares the beam from the raw scan before showing the input plots, and its
optional reprocessing step uses the same procedure. Legacy beam caches made
from the fitted-profile CSV are rejected and must be regenerated.
Preliminary Gaussian fits to spider chords select quality frequencies; they do
not supply a rotated field to the 3D model. The radial reconstruction in the
1D notebook is a separate path.

The six measured disk-face maps are versioned in `config/disk_surfaces/`.
Booster disks D1–D3 use measured disks 2, 3, 1, in the shared x/y frame.
The mirror-facing A map contributes axial departure −A and the antenna-facing
B map contributes +B. Their measured shapes and local thickness variations
are fixed while the common rigid shifts and slopes are fitted. The native region-thickness
phase screens, continuous bead-clearance constraints, field masks and geometry plots
all use those measured faces. `config/disk_surfaces/manifest.json` records
the source, coordinate convention and hashes of the unchanged measurements.

The current geometry, boost curves and field maps use the single-plane beam,
native Julia phase-screen model and full-grid bead response. Local data in
`data/3d/` comprise `measurement_inputs.npz`, `beam_prior.npz`,
`disk_tilts_threads.npz`, `conditional_bands.npz`, `field_maps.npz` and `bank_fit/`.
Their source history and current SHA-256 hashes are recorded in
[config/analysis_3d_provenance.json](config/analysis_3d_provenance.json).
[config/full_tilt_geometry.json](config/full_tilt_geometry.json) keeps the fitted
17-vector, units, nominal positions and measured relative slopes.
The notebook prepares the incident beam from the raw scan in its beam section.
It has optional cells to reprocess the bead measurements, run a new single-start
fit, and export results. Those switches default to off; loading a notebook does not
start an optimization. No additive endpoint-template correction is applied.
Old corrected inputs are rejected by the measurement loader.

All four threads use the native propagated FFT-grid fields at every measured
x/y and fitted z, including beyond the 150 mm disk radius. Interior fields
are sampled before destination mode projection, so diffracted tails are
retained. Every geometry evaluation recalculates the disk-stack solution and
propagates both directional fields directly to each bead's current z.
The former 33-node interior and 25-node exterior field caches and their
interpolation in z have been removed, together with fit-result reuse.
Sampling on the transverse FFT grid remains bilinear in x/y.
The finite bead response is calculated from those local fields
throughout the scan; no radial zero-response rule is imposed. Finite disk
apertures still enter source and stack propagation. Field maps exclude actual
material and apply physical bead clearance separately. Transverse integrals
still use radius 150 mm as their integration domain.

The current q < 0.30 grid uses 44 selected frequencies without the gate and 37
with the gate. Both scale policies use those frequencies for a given gate
and evaluate the fitted geometry on all 401 bins. The archived ungated
q < 0.20 comparison used 23 selected frequencies and three local starts.
Conditional bands use 1,000 residual block-bootstrap draws with geometry fixed.
The comparison keeps measurement, beam, disk faces, bounds and optimizer
settings identical. The default remains `after_geometry`; both current
procedures save separately for their respective report notebooks.
[The investigation and tradeoffs](notes/3d_scale_fit_comparison.md) explain why
moving the scale can change both geometry and boost. Numerical results and
input hashes are recorded in `config/scale_fit_comparison.json`.

On a GPU compute node, reproduce both full analyses with:

```bash
MADMAX_SBP_BACKEND=cuda MADMAX_SBP_JULIA_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  python -m src.run_3d --both --prepare
```

For one mode use `--scale-fit-stage after_geometry` or
`--scale-fit-stage profiled`. Results, bands, horizontal maps and field integrals
are saved under `data/3d/scale_comparison/MODE/`, with run logs under
`outputs/scale_comparison/`. Use `--activate` explicitly on a single-mode run to
also select it for the legacy root `data/3d/` products and configuration. The comparison notebook
reads both saved folders without launching another optimization.

Optional first-return time gating is **off by default**. To prepare gated
inputs without running a geometry fit:

```bash
python -m src.run_3d --prepare-only --time-gate
```

The default gate rises over 20–22 ns, stays flat over 22–43 ns and falls over
43–45 ns. It acts on the full 12–22 GHz complex sweep before cropping; all
positions use the same gate. Override its outer edges and taper with
`--gate-start-ns`, `--gate-stop-ns` and `--gate-taper-ns`.
Original in-band samples are retained as `raw_observed_S22`; `observed_S22`
contains the prepared data. Gate settings and source-sweep metadata propagate
into fit results and run manifests. Existing raw files are never overwritten.

With `--time-gate`, the default input directory is `data/3d/time_gated/`,
including its own frequency selection and per-mode result folders. To run both
full gated analyses on a compute node:

```bash
MADMAX_SBP_BACKEND=cuda MADMAX_SBP_JULIA_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  python -m src.run_3d --both --prepare --time-gate
```

Use `--data-dir data/3d/time_gated` to reuse those prepared inputs. The
ungated default remains `data/3d/`. `--prepare-only` implies preparation and
stops before optimization. Explicit gate flags require preparation, so they
cannot silently reuse ungated inputs.

This is a de-embedding test: the intrinsic booster model is unchanged, so the
gate must retain its response. It does not simulate the filter's action on
intrinsic ringdown. Preserve an ungated comparison and check gate-width
sensitivity before interpreting a gated result as a full-setup boost.

For q < 0.30, the default optimizer retains the nominal local fit and both
legacy restarts. With movable disks it also screens 512 Sobol disk poses and
the edges and faces of the feasible gap region. It refines four interior and
two boundary starts with SLSQP and tries residual-vector trust-region refinement
on three of those starts. With fixed disks it screens a 33-by-33 endpoint grid
per thread and refines its best combination. Both scale policies use the same
search design. Every finalist is scored on the original physical constraints
and full complex geometry objective. Use `--search-strategy legacy` for the
earlier search or `--restarts 0` for a single nominal start. Slurm case plans can
request the wider search with `"search_strategy": "blocks"`.
[Benchmark, residuals and boost spectra](notes/geometry_optimizer/README.md)

The current input preparation keeps all 330 raw measurement points
(`EXCLUDE_TRANSIENTS=False`); the previous six-point exclusion can be selected
explicitly in the optional notebook reprocessing cell. The `bank_fit/` manifest
selects the accepted frequencies from `bank_full401/` without generating
propagation operators. The runtime recalculates the matrices directly from
the verified 120-mode basis and 128 × 128 grid for every geometry.

It follows the native relative
region-thickness screens: it propagates the full grid field, applies its endpoint
phase, and then projects with B†. It uses the same transfer blocks G diag(P, P⁻¹)
and uniform axion sources. The previous projected interface-scattering solver
and dual-basis/Taylor surface cache have been removed. The flat propagation
bank alone cannot reproduce a nonzero endpoint screen without an additional
intermediate projection, so those screened operators are evaluated directly.
Small synthetic cases are compared against the unmodified pinned Julia API in
`tests/reference/native_boostfractor.jl` and `tests/test_native_mode_matching.py`.
No full measurement refit is needed to run these regression checks. To build a bank with Julia 1.10+:

```bash
julia --project=julia -e 'using Pkg; Pkg.add(PackageSpec(url="https://github.com/nabil-2/BoostFractor.jl", rev="acf4f491fe633ab05c3b8abbafe6d6288e42aba0"))'
julia --project=julia src/build_bank.jl config/3d_bank.toml
```

For GPU construction, add CUDA to that environment with
`julia --project=julia -e 'using Pkg; Pkg.add("CUDA")'`, then change `backend` to
`"cuda"` in the configuration and run on a GPU node. The config writes banks
under `data/3d/`; edit its frequency list for a dense export. Python runs the
geometry optimizer; the copied Julia CUDA/CPU routines calculate its field model
directly. The builder preserves the original matrix calculation; it was not
rerun during this migration.

Historical migration check, before removing the template correction: at all
33 geometry-fit frequencies, this port reproduced
the original full-tilt boost, common scale, predicted complex S22, directional
fields and pointwise heights. Relative L2 differences were below **2×10⁻¹⁴**.
The former preprocessing reproduced every saved input array, including the
33-bin mask; the six-profile beam parameters were bit-identical. Those checks
describe the imported historical results. The current 3D notebook uses measured
S22 and regenerated local outputs.
This migration does not establish a better physical fit: fitted bounds remain
active, weak-thread residuals remain large, and the shaded bootstrap interval
keeps geometry, beam and calibration fixed.

The forward physics now calls the copied Julia sources in
[`src/julia_physics/`](src/julia_physics/README.md). This replaces the Python
propagation, stack/trace and Mie-series ports, as well as the 1D plotting field
and integral traversal. The CUDA backend batches propagation and bead readout
on the GPU, with frequency-parallel CPU stack solves. The source audit lists exactly which library functions
are used and which measurement/geometry/statistical adapters remain specific
to SBP. Instantiate `julia/physics` before using the Python physics interface.
The existing optional Julia bank builder retains its full-package CUDA path.
Set `MADMAX_SBP_BACKEND=cuda` before starting Python to require GPU execution
(or use the default `auto`); `MADMAX_SBP_JULIA_THREADS` controls CPU frequency
parallelism. The CUDA source and scalar-index-free bead adapters are described
in the source audit. For cluster validation, create `outputs/cuda_runtime` and
submit `tests/cuda_runtime.sbatch` from the repository root. The optional
`tests/benchmark_cuda.py` compares CPU and CUDA at fixed geometry without
refitting measurements or replacing saved analysis results.
