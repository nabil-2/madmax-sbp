# Geometry degeneracy in the sixteen current 3D fits

Section 10 of each analysis notebook displays these results. Each comparison notebook shows the two scale policies for both ungated and gated data. All sixteen configurations use the same 330 bead positions on T0–T3. The ungated selection contains 44 frequencies and the gated selection contains 37. Every selected frequency enters each fit.

| Check | Quantity held fixed | What the figure measures |
|---|---|---|
| Local sensitivity | Initial and fitted geometry. For `seq` the initial geometry includes the fitted threads. | Relative change of the complex simulated traces per millimetre along each independent combination of geometry parameters. The two spectra at each geometry show the effect of allowing one complex scale per frequency. |
| Finite geometry displacement | Disk 2 z for `var`, `tFix` and `seq`, T2 midpoint z for `dFix`, or displacement along the weakest local combination | Smallest relative RMS change from the simulated fitted traces found by refitting all remaining coordinates under the original physical constraints. |
| Boost profile | Scaled boost at 20.825 GHz | Smallest RMS residual against the measured complex traces found at each specified boost. All other selected frequencies still constrain the geometry. |

The RMS is the square root of the mean over frequencies of the squared trace residual divided by the squared reference trace norm. Each norm combines all retained positions on all four threads. For synthetic checks the reference is the simulated trace. For the boost check it is the measured, baseline-subtracted trace. Orientations are expressed as the displacement at the 150 mm disk rim, so 1 mrad corresponds to 0.15 mm. The finite scans retain the complete geometry bounds and bead clearance constraints.

For `var`, `tFix` and `dFix`, each target is evaluated from the two saved geometries for the same gate, one from each scale policy. The `seq` checks vary the nine disk coordinates with the fitted thread endpoints held fixed. Their two starting points are the first-stage `dFix` geometry and the final `seq` geometry for that gate and scale policy. The local sensitivity is evaluated at both. The zero-displacement control from the fitted geometry exactly reproduces its own synthetic reference. The boost scan also checks both saved geometries at their own boost. A separate CUDA job re-evaluates each winning geometry and checks its feasibility, target, trace residual and boost. The JSON files contain both sets of optimized parameters, the winning solution, the local singular vectors and the fit fingerprint. Profile parameters use the units in their names, millimetres or milliradians. Local vectors use millimetres of displacement throughout. Per-start evaluation counts cover the objective and gradient computations. The numerical tolerances in the reports describe sampled solutions. A statistical confidence interval would require a noise model.

For `dFix`, the T2 coordinate is the mean of its two endpoint heights. The unscaled boost is constant. The boost profile therefore probes changes in the fitted scale as the thread endpoints move. Targets outside the range spanned by the two fits and their 81 screened candidates are clipped to that sampled range.

## Results at 20.825 GHz

The displacement column gives the extremes of the sampled shifts within 5% RMS of the fitted synthetic reference. The boost column gives the extremes of the sampled boosts within one percentage point of the lowest measured-trace RMS found. The plots show the intervening sampled values.

| Gate | Geometry | Scale fit | Weakest change [% RMS/mm] | Displacement within 5% [mm] | Lowest measured RMS [%] | Saved boost | Boosts within +1 pp | Qualifying targets |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Off | `var` | During | 0.445 | +0.000 to +0.112 | 40.520 | 515.7 | 361.0 to 670.4 | 5/8 |
| Off | `var` | After | 0.232 | -0.223 to +0.000 | 97.406 | 43.6 | 30.5 to 515.7 | 8/8 |
| Off | `tFix` | During | 2.47 | +0.000 | 42.547 | 95.9 | 86.3 to 124.6 | 4/8 |
| Off | `tFix` | After | 1.55 | +0.000 | 97.614 | 35.5 | 24.9 to 95.9 | 8/8 |
| Off | `dFix` | During | 0.478 | +0.000 | 64.249 | 548.8 | 493.9 to 645.6 | 4/8 |
| Off | `dFix` | After | 0.595 | +0.000 | 109.186 | 893.5 | 893.5 | 1/6 |
| Off | `seq` | During | 3.23 | -0.079 to +0.000 | 41.782 | 514.5 | 360.1 to 668.8 | 8/8 |
| Off | `seq` | After | 3.52 | +0.000 | 98.229 | 81.1 | 56.8 to 893.5 | 8/8 |
| On | `var` | During | 0.269 | +0.000 | 25.480 | 286.3 | 200.4 to 372.2 | 5/8 |
| On | `var` | After | 0.0995 | +0.000 | 95.711 | 20.4 | 18.4 to 26.6 | 4/8 |
| On | `tFix` | During | 4.41 | +0.000 | 31.710 | 29.3 | 20.5 to 38.1 | 5/8 |
| On | `tFix` | After | 10.8 | +0.000 | 98.120 | 153.6 | 88.4 to 199.6 | 5/8 |
| On | `dFix` | During | 0.312 | +0.000 | 58.240 | 265.7 | 239.1 to 311.6 | 4/8 |
| On | `dFix` | After | 0.236 | +0.000 | 100.432 | 428.7 | 300.1 to 428.7 | 5/6 |
| On | `seq` | During | 2.59 | -0.017 to +0.000 | 27.962 | 230.0 | 161.0 to 299.0 | 8/8 |
| On | `seq` | After | 11.9 | +0.000 | 97.774 | 207.2 | 186.5 to 428.7 | 5/8 |

Independent forward evaluations verified all 298 constrained profile points. At least one start reached each target. Across both starts per point, 579 of 596 met the constraint and local convergence criteria. Direct steps of 0.0001 mm along the weakest directions reproduced the local singular values to within 1.02% across the two reference geometries and scale treatments.

## Reproduce the checks

Run these commands from the repository root with the sixteen saved fits, their input banks, and the native Julia environment available. On Maxwell the example uses up to 32 single-GPU nodes. Multi-GPU allocations can run one independent worker per GPU by passing `--lanes` equal to the GPU count and requesting the corresponding node feature and CPU resources.

```bash
mkdir -p outputs/degeneracy/jobs
export OPENBLAS_NUM_THREADS=1
python -m src.degeneracy_batch outputs/degeneracy/local_plan.json --write-locals
sbatch --wait --array=0-31 scripts/degeneracy_gpu.sbatch outputs/degeneracy/local_plan.json
python -m src.degeneracy_batch outputs/degeneracy/profiles.json --write-profiles
sbatch --wait --array=0-31 scripts/degeneracy_gpu.sbatch outputs/degeneracy/profiles.json --pool
python -m src.degeneracy_batch outputs/degeneracy/verify_plan.json --write-verification
sbatch --wait --array=0-15 scripts/degeneracy_gpu.sbatch outputs/degeneracy/verify_plan.json
for gate in ungated gated; do
    for threads in var tFix dFix seq; do
        for scale in during after; do
            python -m src.degeneracy_results collect "${gate}_${threads}_${scale}"
        done
    done
done
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/3d_analysis/*.ipynb
```

The worker pool checkpoints each completed start under `outputs/degeneracy/`. After an interrupted pool or an iteration-limited fit, create a direct retry array with `python -m src.degeneracy_batch outputs/degeneracy/retry.json --remaining-from outputs/degeneracy/profiles.json`. For a reported count of N, submit that plan with array indices 0 through N−1. Continuations use fresh central differences and restart from their saved coordinates when feasible. When the absolute error in log boost exceeds 0.02, a closer converged boost target reached from the same seed can supply the continuation geometry. If a line search could take no step, the continuation can use the nearest solved target from that seed. The JSON records that target when used. The machine-readable summary for a configuration is collected after the independent replay has completed.

For a single slow start on a four-GPU node, append `--gradient-gpus 4` to the profile or continuation command. For example, `python -m src.degeneracy_3d resume ungated_var_during boost 5 peer --gradient-gpus 4` distributes the independent finite-difference geometries over four native CUDA solvers. Each optimizer iteration still evaluates the same objective and constraints.

For a boost target that is hard to reach, `--bracket-boost` can initialize a continuation on the requested boost. It samples line segments between physically admissible geometries visited from the same original seed, including the last candidate, finds a crossing with a one-dimensional root solve and then minimizes the measured residual under the full constraints. Linear geometry bounds hold along the whole segment. The output records the endpoints and interpolation fraction when this route supplies the solution.
