# Disk and thread geometry fits

At q < 0.30, `var` fits all 17 parameters, `tFix` fits the nine disk coordinates, and `dFix` fits the eight thread endpoint heights. The measured observations, endpoint backgrounds, frequency masks, beam and disk surface measurements are identical within each pair. All fits use the nominal start plus two screened restarts. The full bead-pull reference does not enter any fit.

| Gate | Scale | Geometry | Fit frequencies | Geometry-fit RMS | Post-scale RMS | Peak β² | Peak [GHz] | β² at 20.825 GHz |
|---|---|---|---:|---:|---:|---:|---:|---:|
| off | during | var | 44 | 40.62% | 40.62% | 499.66 | 20.825 | 499.66 |
| off | during | tFix | 44 | 42.55% | 42.55% | 97.49 | 20.795 | 95.88 |
| off | during | dFix | 44 | 64.25% | 64.25% | 548.94 | 20.825 | 548.94 |
| off | after | var | 44 | 98.06% | 54.55% | 176.80 | 20.825 | 176.80 |
| off | after | tFix | 44 | 97.94% | 57.43% | 274.33 | 20.825 | 274.33 |
| off | after | dFix | 44 | 109.19% | 69.81% | 893.52 | 20.825 | 893.52 |
| on | during | var | 37 | 25.64% | 25.64% | 311.91 | 20.855 | 286.23 |
| on | during | tFix | 37 | 34.73% | 34.73% | 129.65 | 20.795 | 115.92 |
| on | during | dFix | 37 | 58.25% | 58.25% | 285.30 | 20.855 | 265.74 |
| on | after | var | 37 | 99.86% | 97.31% | 72.16 | 20.860 | 9.24 |
| on | after | tFix | 37 | 99.99% | 99.61% | 12.82 | 20.000 | 4.97 |
| on | after | dFix | 37 | 100.43% | 64.63% | 459.25 | 20.850 | 430.45 |

The scale-during objective includes the fitted common complex scale; the scale-after geometry objective fixes that scale to one. Geometry-fit RMS is therefore a comparison within a scaling policy. Post-scale RMS describes the final response in both. All minima are local results of the stated search, not a guarantee of the global optimum. Gated and ungated runs use different observations and selected frequencies.

Both T2 endpoint shifts reach their lower bound of −2.00 mm in all four `dFix` fits.

The fixed-thread search screens 65 candidates (nominal plus 64 disk proposals). The `var` and `dFix` searches also screen 16 common thread-offset sign combinations. In `dFix` the 64 Sobol proposals vary only the eight thread endpoints. Two distinct low-loss proposals are locally refined alongside the nominal local fit, with the lowest converged feasible objective selected.
