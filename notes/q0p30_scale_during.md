# Scale-during analysis with q < 0.30

The geometry uses 44 selected frequencies instead of 23. Measurement samples, endpoint backgrounds, beam, measured disk shapes, geometry constraints and nominal-derived candidate pool are unchanged. The q < 0.20 result is preserved.

| Metric | q < 0.20 geometry | q < 0.30 geometry |
|---|---:|---:|
| RMS on the original 23 frequencies | 29.75% | 30.95% |
| RMS on the new 44 frequencies | 41.64% | 40.62% |
| RMS on the 21 added frequencies | 51.62% | 49.07% |
| Peak boost β² | 615.609 | 499.659 |
| Peak frequency [GHz] | 20.825 | 20.825 |
| Boost β² at 20.825 GHz | 615.609 | 499.659 |

Both geometries are evaluated on the same frequency sets in this table. The saved full bead-pull reference does not enter either fit or either spider boost curve.

All 17 parameter changes and search details are recorded in `outputs/q0p30_scale_during/comparison.json`.

Boost comparison: `plots/3d/analysis_scale_during/quality_threshold/boost_q020_q030.png`.
