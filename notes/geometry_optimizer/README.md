# Can a better geometry optimizer reduce the unscaled bead residual?

The benchmark uses the twelve current fits at $q<0.30$. The scale-after question concerns the complex residual **before** fitting any scale. A model that predicts zero perturbation on every thread has exactly 100% residual. A value near 100% means that the geometry fit explains little of the measured perturbation on this metric. The best attainable residual has to be investigated separately.

## Results for the twelve fits

[Geometry-fit RMS and frequency-resolved residuals (PDF)](geometry_residuals.pdf) · [Previous and new boost curves for all twelve fits (PDF)](boost_comparison.pdf)

| Gate | Fitted geometry | Previous scale-after RMS | New scale-after RMS | Decrease in squared loss | Previous scale-during RMS | New scale-during RMS |
|---|---|---:|---:|---:|---:|---:|
| Off | `var` (disks and threads) | 98.06% | 97.44% | 1.269% | 40.62% | 40.52% |
| Off | `tFix` (disks only) | 97.94% | 97.74% | 0.406% | 42.55% | 42.55% |
| Off | `dFix` (threads only) | 109.19% | 109.19% | 0.000% | 64.25% | 64.25% |
| On | `var` (disks and threads) | 99.86% | 96.40% | 6.822% | 25.64% | 25.64% |
| On | `tFix` (disks only) | 99.99% | 99.04% | 1.879% | 34.73% | 31.71% |
| On | `dFix` (threads only) | 100.43% | 100.43% | 0.002% | 58.25% | 58.24% |

Before fitting any geometry, the unscaled RMS is 134.01% ungated and 103.74% gated. With both disks and threads free, the gated scale-after fit improved by 3.47 percentage points. Its model amplitude was 1.57% of the measured amplitude under the fit’s frequency weighting and became 31.99%. Its in-phase correlation with the data changed from 0.095 to 0.271. The ungated fit improved by 0.62 percentage points. These numbers measure agreement on the selected fit data.

The new gated variable-geometry fit reduces the mean normalized squared residual by 7.08% compared with predicting zero bead response. With the gate off and disks fixed, the fitted unscaled response gives a larger squared error than that zero prediction. In the ungated fixed-thread fit, RMS improved from 97.94% to 97.74%, while the scaled boost at 20.825 GHz changed from 274.33 to 35.53. This small residual difference gives little leverage for distinguishing those two boost estimates.

[Numerical residuals, boost peaks and values at 20.825 GHz](comparison.csv) · [401-bin spectra](spectra.csv.gz) · [Fitted coordinates, input fingerprints and starting geometries](fits.json)

Individual frequencies can improve much more than the overall RMS. With the gate on and all geometry parameters free, 20 of 37 selected frequencies improved by more than 0.001 percentage points. At 20.795 GHz, the unscaled residual fell from 100.06% to 57.30%. At 21 frequencies the new geometry beat a zero-response prediction.


The wider search used 37,233 screening and local evaluations for gated `var` with scale after, compared with 1,397 previously. Across all twelve runs the counts increased by factors of 1.9 to 26.7. Some simulations at the same disk pose share a disk solution, so evaluation counts measure search effort and do not give a wall-time ratio.

The table uses a common production search design for the two scale policies. The following exploratory trials found lower unscaled residuals.

- gate off, `var` 97.37% (projected feasible gap edges and faces)
- gate off, `tFix` 97.66% (Sobol disk pose 193)

### Independent check from the boost profiles

Each notebook also refits the geometry at a set of prescribed boosts at 20.825 GHz, starting from both scale policies. The scale-after profile evaluates the same unscaled bead residual on the same frequencies with one extra equality constraint. A lower value there exhibits another admissible geometry. The main fit selects its starts independently of any boost target.

| Gate | Geometry | Production scale-after RMS | Lowest RMS in boost profile | Scaled boost at this sampled point |
|---|---|---:|---:|---:|
| Off | `var` | 97.44% | 97.41% | 99.37 |
| Off | `tFix` | 97.74% | 97.61% | 95.88 |
| Off | `dFix` | 109.19% | 109.19% | 893.52 |
| On | `var` | 96.40% | 95.71% | 22.47 |
| On | `tFix` | 99.04% | 98.12% | 168.91 |
| On | `dFix` | 100.43% | 100.43% | 428.74 |

[All profile points, convergence and independent forward checks](../../notebooks/3d_analysis/degeneracy_results/README.md)

## What was held fixed

The two gate settings have 44 and 37 selected frequencies, respectively. Each retained frequency contributes all 330 bead positions on T0–T3. The baseline, measurement, beam fit, disk surfaces, native Julia CUDA field calculation, frequency selection, frequency weights and scale policy are identical for each old/new comparison. Three gap changes are bounded by ±2 mm, the disk slopes by ±5 mrad and the free thread endpoint shifts by ±2 mm. Every reported geometry must also satisfy the original bead-clearance and propagation inequalities.

Writing the measured and simulated complex bead traces at a frequency as $y_\nu$ and $t_\nu(g)$, the scale-after fit minimizes the square of

$$
 R(g)=\sqrt{\frac{1}{N_f}\sum_\nu
       \frac{\|y_\nu-t_\nu(g)\|_2^2}{\|y_\nu\|_2^2}}.
$$

The reported relative model amplitude $A$ is the RMS of $\|t_\nu\|_2/\|y_\nu\|_2$ over the selected frequencies. The in-phase correlation is $\rho=\langle\operatorname{Re}(t_\nu^\dagger y_\nu)/\|y_\nu\|_2^2\rangle_\nu/A$. Expanding the squared residual gives $R^2=1+A^2-2A\rho$. A small simulated amplitude sends $R$ toward one. An appreciable simulated signal with poor phase or spatial agreement can also give a residual near one.

The scale-during comparison uses its usual fitted complex multiplier inside this same norm. Each policy selects and refines its candidates exclusively with its own objective. The boost is evaluated after the geometry is selected.

## Which optimization change helped?

The previous search refined three starts with SLSQP, including nominal. A local solver can converge accurately and still miss another feasible solution. In particular, when the predicted signal is small, a large part of the search region scores close to 100%. The gated, fully variable case demonstrates how narrow the useful regions can be. At one feasible geometry, changing only the mirror-to-first-disk gap by −0.0025 mm increased the unscaled residual from 97.41% to 101.30%, with both other gaps, all tilt components and all thread endpoints held fixed. This slice describes how the model residual changes locally along that particular direction.

Physical constraints are active at the previous optima. Eight independent constraints were active in ungated `var` and four in gated `var`, out of 17 coordinates. Using the measured numerical Jacobian there, a linear program gave at most $1.24\times10^{-5}$ and $8.82\times10^{-5}$ decrease in *squared loss*, respectively, for a feasible step of up to 0.01 mm in each coordinate (tilts expressed as rim displacement). This first-order calculation probes the immediate neighborhood. The larger observed gains came from searches elsewhere in the feasible region.

The wider search retains the original three starts. For movable disks it also screens a 512-point scrambled Sobol design over gap changes and tilts, followed by points on the edges and faces of the feasible gap region at nominal tilt. Each trial disk pose has eight endpoint proposals per thread in the Sobol design and six on the boundary. With fixed threads the actual nominal endpoints are used. Four distinct low-residual starts from the interior design and two from the boundary design are refined. Their gap-change vectors must be more than 0.32 mm apart in Euclidean distance within each group. The 0.32 mm threshold diversifies starting points. The local solver can subsequently move throughout the feasible region.

Per gate, 496 interior-design disk poses and 2,262 boundary-design poses admitted variable threads. Their 17,540 full field evaluations covered 4,963,168 endpoint combinations before duplicate projections. With fixed threads, 352 and 1,659 poses, respectively, were feasible. These counts describe screening before continuous local optimization.

At three of the same starting geometries (the first two Sobol starts and the first boundary start), a second local route uses DFO-LS on the individual complex residuals, then SLSQP to polish the result. This gives nine distinct initial geometries and twelve local routes with movable disks. The fixed-disk runs use four initial geometries. Each local route retains the lowest actually evaluated point that passes the original physical inequalities. Solver convergence records how that route terminated. Finalists are scored again by the full geometry objective. If the best unfinished route beats every converged fit, it receives a further local solve from its best feasible point before selection.

The largest scale-after gain came from a gated candidate with movable disks and threads. The Sobol candidate began at 99.70% RMS. SLSQP reached 96.90% and stopped at its 180-iteration limit. Starting DFO-LS at the best feasible point reached 96.40% in 273 further residual evaluations and met its trust-region convergence criterion. Both steps used unit scale throughout.

At fixed disks the field on a given thread depends only on that thread's two endpoints. The four contributions to the squared **unscaled** residual therefore add. Testing eight endpoint pairs per thread takes eight full field evaluations and covers all $8^4=4096$ combinations exactly. With scale during, one common multiplier couples all four threads. For eight choices we evaluate the shared-scale objective on every combination using the four template powers and complex overlaps. With all disks fixed, the wider search uses a 33-by-33 grid for each endpoint pair. Scale after selects the best combination on that discrete grid exactly. Scale during uses repeated one-thread minimizations from several starting combinations. Both continue with a full continuous local refinement. Every candidate uses fields calculated at its actual bead positions.

The archived $q<0.20$ geometry was also tested as a diagnostic. Its reported score here uses all 37 currently selected gated frequencies. The production rerun derives every starting geometry from the nominal setup. The three original starts were independently regenerated and matched in all twelve configurations. A separate run of the ordinary analysis command reproduced the gated, fixed-disk scale-after geometry and every one of its 401 scaled boost values.

## Optimizers tested

| Trial | What it tests |
|---|---|
| Original constrained SLSQP | Reference and matched-start control. Repeating it from new starts separates the effects of the local algorithm and the starting position. |
| Differential evolution | Population exploration using a feasible initial population and contraction of proposed steps to the physical polytope, followed by a local polish. [Storn and Price](https://doi.org/10.1023/A:1008202821328) |
| CMA-ES | Adaptive covariance in gap, tilt and thread coordinates with trial points projected onto the same feasible polytope. [Hansen](https://arxiv.org/abs/1604.00772) |
| COBYQA | Derivative-free, constrained trust-region minimization of the scalar loss from nominal and from screened points. [Ragonneau and Zhang](https://www.cobyqa.com/v1.1.2/) |
| DFO-LS | Derivative-free trust-region fitting using the individual real and imaginary residuals. Euclidean projection enforces the same set of linear constraints in transformed variables. [Hough and Roberts](https://arxiv.org/abs/2111.05443) |
| Feasible multistart with exact thread combinations | Search the disk-gap volume and its boundary, then refine distinct candidates with SLSQP. This spends extra forward solves on finding better starting geometries. |

### How much does changing only the local solver help?

In the fully variable fit, starting directly from nominal geometry gave 98.64% ungated and 99.99% gated with COBYQA (301 evaluations each). Feasible differential evolution plus COBYQA gave 98.32% and 99.99% (1,219 evaluations). CMA-ES gave 98.47% and 99.99% (478 evaluations). The earlier constrained search had already reached 98.06% and 99.86%. A population solver alone did not remove the large residual in these finite budgets.

| Identical nominal-derived start | DFO-LS RMS | DFO-LS evaluations | SLSQP RMS | SLSQP evaluations |
|---|---:|---:|---:|---:|
| Ungated, variable disks and threads, Sobol pose 103 | 97.43% | 502 | 97.69% | 1,169 |
| Ungated, fixed threads, Sobol pose 193 | 97.66% | 317 | 97.78% | 717 |
| Gated, variable disks and threads, Sobol pose 382 | 99.05% | 132 | 96.90% | 1,800 (budget reached) |
| Gated, fixed threads, Sobol pose 472 | 99.73% | 48 | 99.04% | 183 |

The paired rows use the same physical starts and exact objective. Evaluation counts reflect each solver’s stopping rule and budget. The new search spends more forward solves overall. Its gains measure what a wider search can recover, including the cost of doing so. Independent fits started from the archived gated geometry reached 96.68–96.69% with DFO-LS.

[All solver trials, evaluation counts and timings](optimizer_trials.csv) · [Trial coordinates, geometry-constraint checks, and gap scans](optimizer_trials.json)

A finite search supplies upper bounds on the attainable minimum. The grid check is exhaustive on the specified endpoint samples for scale after with fixed disks. Neither the grid check nor convergence from multiple starts proves a continuous global minimum.


## Reproduction

From the repository root, run the ordinary analysis on the prepared current inputs. For example, the following runs both scale policies with a time gate and movable disks and threads.

```bash
MADMAX_SBP_BACKEND=cuda python -m src.run_3d --both --geometry-mode var \
  --data-dir data/3d/time_gated/quality_q0p30 --search-strategy blocks
```

The ungated input directory is `data/3d/quality_q0p30`. The alternate geometry modes are `tFix` and `dFix`. The new optimizer can generate its starts from nominal geometry using the prepared data and field banks alone. The research trials used Python 3.11.7, NumPy 1.26.3, SciPy 1.12.0, DFO-LS 1.6.5 and quadprog 0.1.14. The optional population and scalar trust-region comparisons used CMA 4.6.0 and COBYQA 1.1.4. Runs used NVIDIA H200 and A100 compute nodes.

[Solver-comparison command](../../scripts/benchmark_geometry_optimizers.py) · [Compute the tables from two full exports](../../scripts/summarize_geometry_optimizer.py) · [Redraw the figures from the published spectra](../../scripts/plot_geometry_optimizer_comparison.py)
