"""Deterministic exploration of geometry basins around the nominal setup.

Only the requested residual objective ranks candidates. No saved fitted geometry
or target boost enters candidate generation or selection.
"""

from itertools import product
import hashlib
import numpy as np
from scipy.stats import qmc

from .analysis_3d import fit_full_tilt, validate_scale_fit_stage

DEFAULT_SEARCH_SEED = 20261116


def feasible_on_segment(problem, initial, proposal):
    """Intersect a nominal-to-proposal segment with all linear constraints."""
    initial, proposal = np.asarray(initial, float), np.asarray(proposal, float)
    direction = proposal - initial
    fraction = 1.0
    bounds = np.asarray(problem.bounds(), float)
    rows = [(np.eye(len(initial)), bounds[:, 0], bounds[:, 1])]
    rows += [
        (c.A, np.broadcast_to(c.lb, c.A.shape[0]), np.broadcast_to(c.ub, c.A.shape[0]))
        for c in problem.constraints()
    ]
    for matrix, lower, upper in rows:
        at, delta = np.asarray(matrix @ initial), np.asarray(matrix @ direction)
        up = (delta > 0) & np.isfinite(upper)
        down = (delta < 0) & np.isfinite(lower)
        if np.any(up):
            fraction = min(fraction, float(np.min((upper[up] - at[up]) / delta[up])))
        if np.any(down):
            fraction = min(
                fraction, float(np.min((lower[down] - at[down]) / delta[down]))
            )
    fraction = max(0.0, min(1.0, fraction))
    if fraction < 1:
        fraction *= 1 - 1e-9
    candidate = initial + fraction * direction
    if not problem.feasible(candidate):
        raise ValueError(
            "Linear geometry projection did not produce a feasible candidate"
        )
    return candidate


def nominal_candidates(problem, initial, *, samples=64, seed=DEFAULT_SEARCH_SEED):
    """Nominal anchor, thread-offset sign combinations and Sobol proposals."""
    initial = np.asarray(initial, float)
    if initial.shape != (17,) or not problem.feasible(initial):
        raise ValueError("The nominal geometry must be a feasible 17-vector")
    if samples < 0:
        raise ValueError("samples must be nonnegative")
    proposals = [initial.copy()]
    spans = np.ptp(np.asarray(problem.bounds()), axis=1)
    move_threads = np.any(spans[9:] > 0)
    move_disks = np.any(spans[:9] > 0)
    if move_threads:
        for signs in product((-1.0, 1.0), repeat=4):
            q = initial.copy()
            q[9:] += np.repeat(1.8 * np.asarray(signs), 2)
            proposals.append(q)
    if samples:
        engine = qmc.Sobol(13 if move_disks else 8, scramble=True, seed=seed)
        u = (
            engine.random_base2(int(np.ceil(np.log2(max(1, samples)))))[:samples] * 2
            - 1
        )
        for row in u:
            q = initial.copy()
            if move_disks:
                q[:3] += np.cumsum(1.5 * row[:3])
                q[3:9] += 4 * row[3:9]
                if move_threads:
                    q[9:] += np.repeat(1.8 * row[9:], 2)
            else:
                q[9:] += 1.8 * row
            proposals.append(q)
    return np.asarray([feasible_on_segment(problem, initial, q) for q in proposals])


def screen_nominal_candidates(
    problem,
    initial,
    *,
    scale_fit_stage,
    restarts=2,
    samples=64,
    seed=DEFAULT_SEARCH_SEED,
):
    validate_scale_fit_stage(scale_fit_stage)
    if restarts < 0:
        raise ValueError("restarts must be nonnegative")
    if restarts == 0:
        return dict(
            parameters=np.asarray(initial)[None],
            losses=np.array([problem.loss(initial, scale_fit_stage=scale_fit_stage)]),
            selected_indices=[],
        )
    candidates = nominal_candidates(problem, initial, samples=samples, seed=seed)
    losses = np.asarray(
        [problem.loss(q, scale_fit_stage=scale_fit_stage) for q in candidates]
    )
    # Keep distinct proposals instead of spending both refinements on nearly
    # identical points. Distance is expressed in the physical parameter bounds.
    scale = np.maximum(np.ptp(np.asarray(problem.bounds(), float), axis=1) / 2, 1e-12)
    ranked = [
        int(i)
        for i in np.argsort(losses)
        if i != 0 and np.isfinite(losses[i]) and losses[i] < 1e3
    ]
    chosen = []
    for i in ranked:
        if all(
            np.linalg.norm((candidates[i] - candidates[j]) / scale) >= 1 for j in chosen
        ):
            chosen.append(i)
            if len(chosen) == restarts:
                break
    if len(chosen) < restarts:
        chosen += [i for i in ranked if i not in chosen][: restarts - len(chosen)]
    return dict(
        parameters=candidates,
        losses=losses,
        selected_indices=chosen,
        candidate_pool_sha256=hashlib.sha256(
            candidates.astype("<f8").tobytes()
        ).hexdigest(),
    )


def fit_geometry_search(
    problem,
    initial,
    *,
    scale_fit_stage="after_geometry",
    restarts=2,
    samples=64,
    seed=DEFAULT_SEARCH_SEED,
    maxiter=180,
    callback=None,
):
    """Fit nominal first, refine nominal-derived proposals, retain lowest loss."""
    validate_scale_fit_stage(scale_fit_stage)
    if restarts < 0 or samples < 0:
        raise ValueError("restarts and samples must be nonnegative")
    initial = np.asarray(initial, float)
    runs = []
    initial_points = []

    def refine(q, index):
        hook = None if callback is None else lambda x: callback(x, start_index=index)
        r = fit_full_tilt(
            problem, q, scale_fit_stage=scale_fit_stage, maxiter=maxiter, callback=hook
        )
        runs.append(r)
        initial_points.append(np.asarray(q).tolist())

    refine(initial, 0)
    screening = None
    if restarts:
        screening = screen_nominal_candidates(
            problem,
            initial,
            scale_fit_stage=scale_fit_stage,
            restarts=restarts,
            samples=samples,
            seed=seed,
        )
        for index, j in enumerate(screening["selected_indices"], 1):
            refine(screening["parameters"][j], index)
    eligible = [
        i
        for i, r in enumerate(runs)
        if r.success and problem.feasible(r.x) and np.isfinite(r.fun) and r.fun < 1e3
    ]
    if not eligible:
        raise RuntimeError("No geometry search start converged to a feasible solution")
    minimum = min(float(runs[i].fun) for i in eligible)
    # Treat differences below the local solver's stopping tolerance as ties;
    # retain the earlier (nominal-first) fit rather than selecting round-off.
    best = min(i for i in eligible if float(runs[i].fun) <= minimum + 1e-8)
    result = runs[best]
    result.search = dict(
        policy="Nominal first, deterministic nominal-derived proposals, lowest converged residual",
        seed=seed,
        samples=samples,
        restarts=restarts,
        selected_start=best,
        loss_tie_tolerance=1e-8,
        minimum_converged_loss=minimum,
        nominal_parameters=initial.tolist(),
        coarse_evaluations=0 if screening is None else len(screening["losses"]),
        candidate_pool_sha256=(
            None if screening is None else screening["candidate_pool_sha256"]
        ),
        starts=[
            dict(
                initial_parameters=initial_points[i],
                success=bool(r.success),
                message=str(r.message),
                loss=float(r.fun),
                parameters=r.x.tolist(),
                iterations=int(r.nit),
                evaluations=int(r.nfev),
            )
            for i, r in enumerate(runs)
        ],
    )
    return result


def refine_feasible_start(problem, initial, stage, *, maxiter=180, callback=None):
    """Retain the lowest full-objective evaluation satisfying every original bound."""
    best = np.asarray(initial).copy()
    best_loss = problem.loss(best, scale_fit_stage=stage)

    def objective(q):
        nonlocal best, best_loss
        value = problem.loss(q, scale_fit_stage=stage)
        if value < best_loss and problem.feasible(q, tol=2e-8):
            best, best_loss = np.copy(q), value
        return value

    local = fit_full_tilt(problem, initial, scale_fit_stage=stage, maxiter=maxiter,
                          callback=callback, objective=objective)
    if problem.feasible(local.x, tol=2e-8) and local.fun < best_loss:
        best, best_loss = local.x.copy(), local.fun
    exact = problem.loss(best, scale_fit_stage=stage)
    np.testing.assert_allclose(exact, best_loss, rtol=2e-10, atol=1e-13)
    return dict(initial_parameters=np.asarray(initial).tolist(), parameters=best.tolist(),
                loss=float(exact), success=bool(local.success), status=int(local.status),
                terminal_parameters=local.x.tolist(), terminal_loss=float(local.fun),
                message=str(local.message), iterations=int(local.nit), evaluations=int(local.nfev),
                gradient_evaluations=int(local.njev))


def refine_search_route(problem, initial, stage, family, *, maxiter=180, callback=None):
    """Use the scalar solver alone or initialize it with a residual-vector trust region."""
    if not family.startswith("residual_"):
        return refine_feasible_start(problem, initial, stage, maxiter=maxiter, callback=callback)
    from .geometry_residual_solver import residual_refinement

    residual = residual_refinement(problem, initial, stage)
    polish = refine_feasible_start(problem, residual["parameters"], stage, maxiter=maxiter, callback=callback)
    completed = [run for run in (residual, polish) if run["success"]]
    winner = min(completed or [residual, polish], key=lambda r: r["loss"])
    return dict(winner, initial_parameters=np.asarray(initial).tolist(), iterations=polish["iterations"],
                evaluations=residual["evaluations"] + polish["evaluations"],
                gradient_evaluations=polish["gradient_evaluations"], residual_solver=residual, polish=polish)


def block_starts(problem, stage):
    """Build the wider, matched search design solely from the nominal setup."""
    from .geometry_block_search import (
        BLOCK_SEED, disk_screen, distinct_disk_starts, fixed_disk_screen, gap_face_poses, sobol_disk_poses,
    )
    initial = problem.nominal
    baseline = screen_nominal_candidates(problem, initial, scale_fit_stage=stage)
    starts = [("legacy_0", initial)]
    for i, j in enumerate(baseline["selected_indices"], 1):
        starts.append((f"legacy_{i}", baseline["parameters"][j]))
    fields = len(baseline["losses"])
    digest = hashlib.sha256(baseline["candidate_pool_sha256"].encode())
    if problem.geometry_mode == "dFix":
        rows, checksum, calls = fixed_disk_screen(problem, [stage])
        starts.append(("grid_0", np.asarray(rows[stage]["q"])))
        digest.update(checksum.encode())
        fields += calls
    else:
        for name, poses, endpoints, n_starts in (
            ("sobol", sobol_disk_poses(problem), 8, 4),
            ("face", gap_face_poses(problem), 6, 2),
        ):
            rows, checksum, calls = disk_screen(problem, poses, stage, seed=BLOCK_SEED, count=endpoints)
            digest.update(checksum.encode())
            fields += calls
            for i, row in enumerate(distinct_disk_starts(rows, n_starts)):
                starts.append((f"{name}_{i}", np.asarray(row["q"])))
        alternatives = [(f"residual_{name}", q) for name, q in starts if name in ("sobol_0", "sobol_1", "face_0")]
        starts.extend(alternatives)
    return starts, dict(seed=BLOCK_SEED, samples=1089 if problem.geometry_mode == "dFix" else 512,
                        restarts=len(starts)-1, loss_tie_tolerance=1e-8,
                        nominal_parameters=initial.tolist(), candidate_pool_sha256=digest.hexdigest(),
                        coarse_evaluations=fields)


def continue_feasible_route(problem, initial, stage, *, maxiter=180):
    """Change local solver at a promising unfinished point before one final polish."""
    if problem.geometry_mode == "dFix":
        return refine_feasible_start(problem, initial, stage, maxiter=maxiter)
    from .geometry_residual_solver import residual_refinement

    residual = residual_refinement(problem, initial, stage, budget=500, radius=.04)
    if residual["success"]:
        return dict(residual, iterations=0)
    polish = refine_feasible_start(problem, residual["parameters"], stage, maxiter=maxiter)
    return dict(polish, initial_parameters=np.asarray(initial).tolist(),
                evaluations=residual["evaluations"] + polish["evaluations"], residual_solver=residual)


def continuation_index(losses, converged, tolerance=1e-8):
    """Give one more local solve to the best unfinished route if it beats every converged fit."""
    best_finished = min((v for v, ok in zip(losses, converged) if ok), default=np.inf)
    pending = [i for i, (v, ok) in enumerate(zip(losses, converged))
               if not ok and np.isfinite(v) and v < best_finished - tolerance]
    return min(pending, key=lambda i: losses[i], default=None)


def fit_block_search(problem, stage, *, maxiter=180, callback=None):
    """Run the nominal-start controls and the new constrained multistart fit serially."""
    from scipy.optimize import OptimizeResult

    starts, design = block_starts(problem, validate_scale_fit_stage(stage))
    runs = []
    for index, (family, q) in enumerate(starts):
        hook = None if callback is None else lambda x: callback(x, start_index=index)
        local = refine_search_route(problem, q, stage, family, maxiter=maxiter, callback=hook)
        runs.append(dict(local, family=family))
    index = continuation_index([r["loss"] for r in runs], [r["success"] for r in runs])
    if index is not None:
        parent = runs[index]
        continuation = continue_feasible_route(problem, np.asarray(parent["parameters"]), stage, maxiter=maxiter)
        continuation.update(family="continue_" + parent["family"], parent=parent["family"])
        runs.append(continuation)
    eligible = [i for i, run in enumerate(runs) if run["success"] and np.isfinite(run["loss"]) and run["loss"] < 1e3]
    if not eligible:
        raise RuntimeError("No local refinement converged to a feasible geometry")
    minimum = min(runs[i]["loss"] for i in eligible)
    best = next(i for i in eligible if runs[i]["loss"] <= minimum + design["loss_tie_tolerance"])
    winner = runs[best]
    search = dict(design, policy="Nominal controls plus feasible disk-gap and thread-end search",
                  selected_start=best, minimum_converged_loss=minimum, starts=runs)
    return OptimizeResult(x=np.asarray(winner["parameters"]), fun=winner["loss"], success=True,
                          status=winner["status"], message=winner["message"], nit=winner["iterations"],
                          nfev=winner["evaluations"], njev=winner["gradient_evaluations"], search=search)
