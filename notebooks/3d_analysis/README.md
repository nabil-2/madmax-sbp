# 3D analysis notebooks

The default is **q < 0.30**. `var` fits three disk positions, six disk tilt components and the eight thread endpoint heights (17 parameters). `tFix` holds the endpoints at their nominal positions and fits only disk positions and tilts (9 parameters). `dFix` holds all three disks at their nominal positions and tilts and fits the eight endpoint heights. `seq` starts from the matching `dFix` result and fits the nine disk coordinates with those eight endpoints fixed. Both stages use the same scale policy and gate. All four modes use the measured surface shapes.

The [plot gallery](https://max-display005.tail6d0c52.ts.net/analysis/plot_gallery.html) shows the saved figures for each configuration. Search for **magnitude and phase** to find the Gaussian fits and the bead response before and after scaling.

| Geometry | Time gate | Scale during | Scale after |
|---|---|---|---|
| var | off | [Notebook](sbp_3d_scale_during_ungated_var.ipynb) | [Notebook](sbp_3d_scale_after_ungated_var.ipynb) |
| var | on | [Notebook](sbp_3d_scale_during_gated_var.ipynb) | [Notebook](sbp_3d_scale_after_gated_var.ipynb) |
| tFix | off | [Notebook](sbp_3d_scale_during_ungated_tFix.ipynb) | [Notebook](sbp_3d_scale_after_ungated_tFix.ipynb) |
| tFix | on | [Notebook](sbp_3d_scale_during_gated_tFix.ipynb) | [Notebook](sbp_3d_scale_after_gated_tFix.ipynb) |
| dFix | off | [Notebook](sbp_3d_scale_during_ungated_dFix.ipynb) | [Notebook](sbp_3d_scale_after_ungated_dFix.ipynb) |
| dFix | on | [Notebook](sbp_3d_scale_during_gated_dFix.ipynb) | [Notebook](sbp_3d_scale_after_gated_dFix.ipynb) |
| seq | off | [Notebook](sbp_3d_scale_during_ungated_seq.ipynb) | [Notebook](sbp_3d_scale_after_ungated_seq.ipynb) |
| seq | on | [Notebook](sbp_3d_scale_during_gated_seq.ipynb) | [Notebook](sbp_3d_scale_after_gated_seq.ipynb) |

Section 10 presents the three geometry degeneracy checks and their results. [Methods and numerical summaries](degeneracy_results/README.md)

Each notebook contains the full plot sequence, with editable labels. Time-gated notebooks also show the delay window and before/after measurement comparisons.

Ungated fits use 44 selected frequencies; gated fits use 37. The gate is 20–45 ns with 2 ns cosine edges. Each configuration has its own results and plot exports. A pending fit raises an explicit message when its notebook is executed.

[Scale-policy comparison | var](sbp_3d_scale_comparison_var.ipynb) | [Scale-policy comparison | tFix](sbp_3d_scale_comparison_tFix.ipynb) | [Scale-policy comparison | dFix](sbp_3d_scale_comparison_dFix.ipynb) | [Scale-policy comparison | seq](sbp_3d_scale_comparison_seq.ipynb) | [Historical notebooks](historical/README.md)

## Fixed-disk results

The unscaled boost at 20.825 GHz is 50.65 in all four cases. Moving a thread changes where its beads sample the field, which can change the fitted scale. Both T2 endpoints reached their lower shift bound of −2.00 mm in all four fits. The residual column uses the fitted scale on the selected frequencies.

| Time gate | Scale fit | Post-scale RMS | Scaled boost at 20.825 GHz | Peak scaled boost | Peak frequency |
|---|---|---:|---:|---:|---:|
| Off | During | 64.25% | 548.82 | 548.82 | 20.825 GHz |
| Off | After | 69.81% | 893.52 | 893.52 | 20.825 GHz |
| On | During | 58.24% | 265.70 | 285.24 | 20.855 GHz |
| On | After | 65.33% | 428.74 | 458.73 | 20.855 GHz |

[Residuals and boost for the original twelve fits](../../notes/threads_fixed_comparison.md) · [Optimizer comparison and spectra](../../notes/geometry_optimizer/README.md)

## Sequential results

Both stages use the same geometry-fit residual. Scale-during includes the fitted complex scale in both columns. Scale-after uses unit scale in both columns and fits the final scale after the disk fit. The peak is the largest scaled boost across the 401 evaluated frequencies.

| Time gate | Scale fit | RMS after fitting threads | RMS after fitting disks | Peak scaled boost | Peak frequency [GHz] |
|---|---|---:|---:|---:|---:|
| Off | During | 64.25% | 41.78% | 514.49 | 20.825 |
| Off | After | 109.19% | 98.23% | 101.06 | 20.940 |
| On | During | 58.24% | 27.96% | 252.04 | 20.855 |
| On | After | 100.43% | 97.92% | 220.59 | 20.840 |
