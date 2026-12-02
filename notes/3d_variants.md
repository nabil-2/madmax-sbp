# Eight 3D configurations

All eight notebooks are in `notebooks/3d_analysis/`; the folder README links to each configuration. Gate settings, beam, geometry constraints and deterministic three-start policy are shared. The full bead-pull reference does not enter the fits.

| q cutoff | Gate | Scale | Fit frequencies | Post-scale RMS | Peak β² | Peak [GHz] |
|---|---|---|---:|---:|---:|---:|
| 0.20 | off | during | 23 | 29.75% | 615.61 | 20.825 |
| 0.20 | off | after | 23 | 58.12% | 71.68 | 20.905 |
| 0.20 | on | during | 30 | 23.95% | 201.22 | 20.850 |
| 0.20 | on | after | 30 | 52.46% | 472.94 | 20.910 |
| 0.30 | off | during | 44 | 40.62% | 499.66 | 20.825 |
| 0.30 | off | after | 44 | 54.55% | 176.80 | 20.825 |
| 0.30 | on | during | 37 | 25.64% | 311.91 | 20.855 |
| 0.30 | on | after | 37 | 97.31% | 72.16 | 20.860 |

RMS values across gate/q choices use different observations or frequency masks. Compare the two scaling policies within a gate/q pair on their common inputs.

The previous q<0.40 datasets remain available, without dedicated notebooks in the requested matrix.
