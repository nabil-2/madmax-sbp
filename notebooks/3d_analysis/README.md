# 3D analysis notebooks

The default is **q < 0.30**. `tVar` fits both endpoint heights of every thread (17 geometry parameters in total). `tFix` holds the endpoints at their nominal positions and fits only disk positions and tilts (9 geometry parameters).

The [plot gallery](https://nabil-2.github.io/madmax-sbp/analysis/plot_gallery.html) shows the saved figures for each configuration. Search for **magnitude and phase** to find the Gaussian fits and the bead response before and after scaling.

| Threads | Time gate | Scale during | Scale after |
|---|---|---|---|
| tVar | off | [Notebook](sbp_3d_scale_during_ungated_tVar.ipynb) | [Notebook](sbp_3d_scale_after_ungated_tVar.ipynb) |
| tVar | on | [Notebook](sbp_3d_scale_during_gated_tVar.ipynb) | [Notebook](sbp_3d_scale_after_gated_tVar.ipynb) |
| tFix | off | [Notebook](sbp_3d_scale_during_ungated_tFix.ipynb) | [Notebook](sbp_3d_scale_after_ungated_tFix.ipynb) |
| tFix | on | [Notebook](sbp_3d_scale_during_gated_tFix.ipynb) | [Notebook](sbp_3d_scale_after_gated_tFix.ipynb) |

Section 10 presents the three geometry degeneracy checks and their results. [Methods and numerical summaries](degeneracy_results/README.md)

Each notebook contains the full plot sequence, with editable labels. Time-gated notebooks also show the delay window and before/after measurement comparisons.

Ungated fits use 44 selected frequencies; gated fits use 37. The gate is 20–45 ns with 2 ns cosine edges. Each configuration has its own results and plot exports. A pending fit raises an explicit message when its notebook is executed.

[Scale-policy comparison | tVar](sbp_3d_scale_comparison_tVar.ipynb) | [Scale-policy comparison | tFix](sbp_3d_scale_comparison_tFix.ipynb) | [Historical notebooks](historical/README.md)
