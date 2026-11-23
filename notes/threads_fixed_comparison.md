# Disk and thread geometry fits

At q < 0.30, `var` fits all 17 parameters, `tFix` fits the nine disk coordinates, and `dFix` fits the eight thread endpoint heights. The measured observations, endpoint backgrounds, frequency masks, beam and disk surface measurements are identical within each pair. Each policy uses the same nominal-derived search design for a given geometry mode. The measured complex bead response alone determines the geometry fit.

| Gate | Scale | Geometry | Fit frequencies | Geometry-fit RMS | Post-scale RMS | Peak β² | Peak [GHz] | β² at 20.825 GHz |
|---|---|---|---:|---:|---:|---:|---:|---:|
| off | during | var | 44 | 40.52% | 40.52% | 515.70 | 20.825 | 515.70 |
| off | during | tFix | 44 | 42.55% | 42.55% | 97.49 | 20.795 | 95.88 |
| off | during | dFix | 44 | 64.25% | 64.25% | 548.82 | 20.825 | 548.82 |
| off | after | var | 44 | 97.44% | 54.55% | 61.40 | 20.940 | 43.62 |
| off | after | tFix | 44 | 97.74% | 57.05% | 38.68 | 20.905 | 35.53 |
| off | after | dFix | 44 | 109.19% | 69.81% | 893.52 | 20.825 | 893.52 |
| on | during | var | 37 | 25.64% | 25.64% | 312.00 | 20.855 | 286.31 |
| on | during | tFix | 37 | 31.71% | 31.71% | 45.54 | 20.930 | 29.30 |
| on | during | dFix | 37 | 58.24% | 58.24% | 285.24 | 20.855 | 265.70 |
| on | after | var | 37 | 96.40% | 74.48% | 50.49 | 20.960 | 20.43 |
| on | after | tFix | 37 | 99.04% | 86.80% | 253.58 | 20.915 | 153.56 |
| on | after | dFix | 37 | 100.43% | 65.33% | 458.73 | 20.855 | 428.74 |

Scale during fits the common complex scale within the geometry objective. Scale after fixes that scale to one during the geometry fit. Post-scale RMS describes the final response for both. Compare optimizer gains within a scale policy and gate setting.

Both T2 endpoints reach their lower shift bound of −2.00 mm in all four fixed-disk fits.

[Previous results, optimizer benchmarks and all twelve spectra](geometry_optimizer/README.md)
