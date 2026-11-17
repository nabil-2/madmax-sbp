# Surface-map registration correction

The raw maps and all measurement/beam inputs are unchanged. The map origin is now the independently verified circular-footprint centre. Both policies use the same 330 samples, 23 selected frequencies, three nominal-derived starts and 401-frequency export as before. Historical results are retained.

| Policy | Old peak β² | Corrected peak β² | Old/new peak [GHz] | Old/new post-scale RMS |
|---|---:|---:|---|---|
| scale_during | 616.973 | 615.609 | 20.825 / 20.825 | 29.77% / 29.75% |
| scale_after | 69.753 | 71.679 | 20.905 / 20.905 | 55.71% / 58.12% |

Fixed-geometry controls and all 17 parameter changes are recorded in `config/surface_registration_impact.json`. The control first reproduces the old calculation with origin (199,199), then changes only registration at the same geometry. The final results additionally refit geometry. Conditional uncertainty bands were recomputed with 1,000 draws; they retain the previous uncertainty scope.

Comparison figures: `plots/3d/surface_registration_fix/POLICY/boost_impact.{png,pdf}`.
