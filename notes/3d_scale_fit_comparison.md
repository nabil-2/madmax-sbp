# Comparing scale fitting during and after the geometry fit

Two different comparisons need separating: moving the scale **after geometry** changes the objective, while the first **scale-during versus historical** comparison also changed the search history and frequency selection. At the historical fixed geometry, the current beam, native Julia propagation and direct bead-field calculation recover a scaled boost of **508.35 at 20.825 GHz**, compared with **508.01** in the saved historical analysis. At fixed geometry the current forward calculation preserves the historical boost. A broader nominal-derived search now recovers its resonance frequency; the changed data selection explains why the optimized peak need not be identical.

The [rendered comparison notebook](../notebooks/3d_analysis/sbp_3d_scale_comparison_var.ipynb) contains the scaled and unscaled boost curves, both complex-residual definitions, common complex scales, fitted coordinates, measured/predicted complex bead responses and field maps. PNG/PDF copies are gitignored under `plots/3d/scale_comparison/`.

## Matched full analyses

Both modes now run the same search: the nominal local fit, followed by two local refinements from a deterministic pool derived only from nominal geometry. The pool contains 16 common thread-offset sign combinations and 64 Sobol proposals; candidates are made feasible along segments from nominal. Each mode ranks and selects using its own response-residual objective. Neither the historical fitted geometry nor a target boost enters the production search.

Both share 330 raw points, fixed endpoint-only baselines, 23 selected frequencies, the raw z = 100 mm beam fit, measured curved disks, 120 modes, native Julia CUDA physics and geometry constraints. Completed nominal fits were reused with matching input hashes, then both selected results were fully exported over 401 frequencies, including maps and 1,000 conditional bootstrap draws.

| Quantity | Scale during geometry | Scale after geometry |
|---|---:|---:|
| Unscaled complex RMS, selected bins | 100.86% | 98.02% |
| Post-scale complex RMS, selected bins | 29.77% | 55.71% |
| Peak scaled boost | 616.97 | 69.75 |
| Frequency of peak scaled boost | 20.825 GHz | 20.905 GHz |
| Scaled boost at 20.825 GHz | 616.97 | 59.69 |
| Unscaled boost at 20.825 GHz | 25.70 | 1.93 |
| Median magnitude of cν, selected bins | 12.01 | 17.67 |
| Local optimizer runs | 3 | 3 |
| Iterations over all runs | 314 | 315 |
| Minimum conservative bead clearance | 0.0002 mm | 0.0000 mm |

These are the best converged fits among three starts, not demonstrated global minima. Active bounds and residuals limit interpretation. Bands condition on geometry and beam, excluding geometry, calibration and model uncertainty. The full historical, scale-during and scale-after notebooks use matching case-specific datasets and the same plot sequence; the comparison notebook overlays the current results.

## Why the ordering matters

For stacked baseline-subtracted data $y_\nu$ and simulated responses $t_\nu(g)$, the analytic common scale is

$$\widehat c_\nu(g)=\frac{t_\nu(g)^\dagger y_\nu}{t_\nu(g)^\dagger t_\nu(g)}.$$

During-geometry fitting minimizes the frequency-averaged normalized residual with this scale. After-geometry fitting minimizes it with $c_\nu=1$. Orthogonality at the complex least-squares minimum gives

$$\frac{\|y_\nu-t_\nu(g)\|^2}{\|y_\nu\|^2}
=\frac{\|y_\nu-\widehat c_\nu(g)t_\nu(g)\|^2}{\|y_\nu\|^2}
+|1-\widehat c_\nu(g)|^2\frac{\|t_\nu(g)\|^2}{\|y_\nu\|^2}.$$

The second term changes the preferred geometry. At identical geometry and inputs, both procedures give the same final scale and boost. Applying the scale afterwards cannot undo the geometry chosen by the unit-scale objective.

For the historical geometry evaluated with all current inputs, the selected-bin unscaled loss is **1.02210**: post-scale loss **0.09047** plus unit-scale penalty **0.93164**. The previous nominal-only unit-scale geometry lowered total loss to **0.96089**, while increasing post-scale loss to **0.33577**. This is a numerical demonstration of the changed objective, rather than a CUDA or propagation discrepancy.

## Controlled changes at fixed geometry

The historical templates were first reproduced numerically. Subsequent cases change one part of the forward calculation while retaining that geometry. Residuals below all use the same current 23 frequencies for comparability.

| Case | Post-scale RMS | Scaled boost at 20.825 GHz |
|---|---:|---:|
| Historical model and beam; reproduced saved result | 29.71% | 508.01 |
| Historical model, current single-plane beam | 29.70% | 506.88 |
| Native stack with historical field readout | 30.76% | 506.48 |
| Current native direct fields, historical 324-point policy | 29.74% | 508.18 |
| Current physics with historical beam | 29.75% | 509.31 |
| Current pipeline at historical geometry, all 330 points | 30.08% | 508.35 |
| Current pipeline at previous nominal-only unit-scale geometry, all 330 points | 57.95% | 59.02 |

Replacing the beam alone changes the boost by about 0.22%. Native stack/direct readout changes nearly cancel at this fixed geometry; the final current result differs from the historical one by about 0.07% at 20.825 GHz. Keeping the six transition points changes the residual modestly and reduces the quality-selected set from 35 to 23 bins. The older 35-bin residual was 35.85%; the same historical geometry on the easier current 23-bin subset gives about 30%, so these percentages must not be compared as identical selections.

The audit does not show that the historical geometry is true, or that a shared complex multiplier can correct arbitrary missing physics. It establishes that the new forward calculation closely preserves the earlier result at the same geometry, and that objective, search history and data selection must be distinguished when comparing optimized curves. Removing interpolation, copying the original Julia routines and using CUDA were independently checked for numerical equivalence; no physics was reverted to manufacture a larger boost.

## Why “scale during” differed from the historical curve

The historical curve was the best of three converged starts, including two warm starts. Its **nominal-only** local fit gave **141.83 at 20.825 GHz**, close to **137.41** for the first current nominal-only fit. Comparing that one current local fit to the historical best made a search difference look like a large physics difference. The original comparison should have made this explicit.

The refreshed nominal-derived search lowers the current profiled loss from **0.12490 to 0.08860** (RMS **35.34% → 29.77%**). The peak changes from **335.40 at 20.760 GHz** to **616.97 at 20.825 GHz**. The historical peak was **508.01 at 20.825 GHz**. The new resonance location agrees, while its peak remains about **21.4% higher**. Selection used residuals alone.

The remaining difference cannot be interpreted without matching data selection. The historical pipeline excluded six flagged transition/glitch samples and selected 35 frequencies; the current pipeline keeps all 330 samples and selects 23. Keeping those samples has little effect on boost **at fixed geometry**, but the new frequency mask changes which geometry is preferred.

Two diagnostic refinements use identical current physics/beam, the same historical starting geometry, and the same local optimizer, changing the sample/frequency policy:

| Policy for diagnostic refinement | Selected-bin RMS | Peak scaled boost | Peak frequency |
|---|---:|---:|---:|
| Historical: 324 samples, 35 frequencies | 35.89% | 507.66 | 20.825 GHz |
| Current: 330 samples, 23 frequencies | 29.70% | 625.73 | 20.825 GHz |

Those residuals use different frequency selections and must not be ranked directly. This control shows that current physics still recovers the historical curve with the historical data policy, whereas optimizing the current selection favors a different geometry and peak. Historical-start controls are excluded from production selection. The production nominal-derived result (616.97) is close to the current-policy control (625.73) without starting from historical geometry.

As a separate check at several fixed geometries, using the historical beam and data in both forward calculations gives **508.01 → 509.31** at the historical best geometry and **141.83 → 141.22** at the historical nominal-only geometry. Thus the close agreement is not confined to one geometry. Small forward-model differences can still shift local solutions; these checks do not prove exact equivalence or a global minimum.

The current all-sample policy is retained. A historical-policy production rerun would be a separate comparison. Matching a historical boost value is not used as a fitting objective.

## Advantages and disadvantages

| | Scale fitted during geometry | Scale fitted after geometry |
|---|---|---|
| Advantages | Tolerates a common amplitude/phase discrepancy; geometry is constrained by spatial shape and relative thread responses; directly minimizes the final scaled residual. | Uses absolute amplitude and phase to constrain geometry; geometry cannot hide an overall response mismatch in the scale; the later scale diagnoses disagreement. |
| Disadvantages | A geometry effect equivalent to a common complex multiplier is less identifiable; the scale can absorb part of geometry/model error; a lower residual does not establish physical accuracy. | Requires trustworthy absolute normalization and phase registration; geometry can compensate for a calibration/model discrepancy or suppress the simulated response; later scaling cannot reverse that geometry choice. |

One shared scale per frequency cannot change the relative complex responses between points or threads. It can absorb geometry changes that mostly multiply all those responses by the same number. Conversely, setting that number to one is an additional physical constraint, justified only if amplitude normalization, phase reference and the model are sufficiently trustworthy. The shape fit or a recovered larger boost alone cannot validate those assumptions. Independent geometry measurements and held-out data are useful discriminants.

Both reported scaled boosts use $\beta^2_{\mathrm{scaled}}=|c_\nu|\beta^2_{\mathrm{geometry}}$. This transfer is appropriate for a common field-amplitude correction; general model inadequacy need not obey it.

## Usage and saved results

The default remains `after_geometry`; the explicit alternative is `profiled`. Both use nominal geometry as reference and two additional refinements. Use `--restarts 0` for the previous single-start procedure; the same seed/pool/search budget is used for both policies. From a CUDA compute node, run both with:

```bash
MADMAX_SBP_BACKEND=cuda MADMAX_SBP_JULIA_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  python -m src.run_3d --both --prepare
```

Outputs remain separate in `data/3d/scale_comparison/after_geometry/` and `data/3d/scale_comparison/profiled/`. Input hashes, convergence, dense/selected agreement and comparison numbers are recorded in [config/scale_fit_comparison.json](../config/scale_fit_comparison.json). The raw data and computed arrays remain gitignored. A single-mode `--activate` also selects that result for the legacy root data/configuration. The full scale-during and scale-after notebooks read their separate case directories.
