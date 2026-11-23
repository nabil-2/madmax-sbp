"""Compare local and population methods on the current, unchanged bead-response loss.

Run from the repository root with python -m scripts.benchmark_geometry_optimizers.
Install the optimizer-study extra to run all five solver families.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, differential_evolution

from src.analysis_3d import EndpointFitProblem
from src.analysis_3d_reports import variant_input_directory
from src.geometry_residual_solver import search_coordinates
from src.geometry_search import refine_feasible_start


def run(problem, stage, method, initial, *, seed, budget, radius):
    from numpy.random import default_rng

    indices = np.asarray(problem.free_indices)
    n = len(indices)
    nominal = problem.nominal
    from_geometry, to_geometry, project, a, b, transform = search_coordinates(problem)
    bounds = np.asarray(problem.bounds())
    rng = default_rng(seed)
    np.random.seed(seed)  # DFO-LS uses NumPy's legacy random generator.
    start = from_geometry(initial)
    if not problem.feasible(initial, tol=1e-7):
        raise ValueError("Initial geometry violates the original constraints")
    best = initial.copy()
    loss = problem.loss(best, scale_fit_stage=stage)
    evaluations = 0
    history = []

    def residual(x):
        nonlocal evaluations, best, loss
        q = to_geometry(x)
        if not problem.feasible(q, tol=2e-6):
            raise ValueError("Trial violates physical constraints")
        sim = problem.evaluate(q, fit_scale=stage == "profiled")
        r = sim["residual_vectors"][problem.eligible].ravel() / np.sqrt(problem.eligible.sum())
        vector = np.r_[r.real, r.imag]
        value = float(vector @ vector)
        evaluations += 1
        if value < loss and problem.feasible(q, tol=2e-8):
            best, loss = q, value
            history.append((evaluations, float(np.sqrt(loss))))
        return vector

    def objective(x):
        v = residual(x)
        return float(v @ v)

    began = time.monotonic()
    if method == "slsqp":
        record = refine_feasible_start(problem, initial, stage, maxiter=budget)
        best, loss = np.array(record["parameters"]), record["loss"]
        evaluations, message = record["evaluations"], record["message"]
    elif method == "dfols":
        import dfols

        fit = dfols.solve(
            residual,
            start,
            projections=[project],
            rhobeg=radius,
            rhoend=3e-5,
            maxfun=budget,
            user_params={"restarts.use_restarts": False},
            do_logging=False,
        )
        message = fit.msg
    elif method == "cobyqa":
        from cobyqa import minimize

        fit = minimize(
            lambda x: objective(project(x)),
            start,
            constraints=LinearConstraint(a, -np.inf, b),
            options={"maxfev": budget, "radius_init": radius, "radius_final": 3e-5},
        )
        message = fit.message
    elif method == "cma":
        import cma

        es = cma.CMAEvolutionStrategy(
            start,
            radius,
            {
                "seed": seed,
                "verbose": -9,
                "CMA_active": False,
                "popsize": max(14, n),
                "maxfevals": budget,
            },
        )
        while not es.stop() and evaluations + es.popsize <= budget:
            trials = [project(x) for x in es.ask()]
            es.tell(trials, [objective(x) for x in trials], check_points=False)
        message = str(es.stop())
    else:
        count = max(28, 2 * n)
        pop = [start]
        x = np.copy(start)
        for i in range(4 * (count - 1)):
            v = rng.normal(size=n)
            v /= np.linalg.norm(v)
            delta, slack = a @ v, np.maximum(b - a @ x, 0.0)
            positive, negative = delta > 1e-12, delta < -1e-12
            left = (slack[negative] / delta[negative]).max()
            right = (slack[positive] / delta[positive]).min()
            x = x + rng.uniform(left, right) * v
            if i % 4 == 3:
                pop.append(x.copy())
        # Enclose the transformed physical box for SciPy. Projection handles
        # all true bounds and clearance inequalities when evaluating a trial.
        inverse = np.linalg.inv(transform)
        width = np.maximum(
            abs(bounds[indices, 0] - nominal[indices]), abs(bounds[indices, 1] - nominal[indices])
        )
        outer = abs(inverse) @ width
        fit = differential_evolution(
            lambda x: objective(project(x)),
            Bounds(-outer, outer),
            init=np.asarray(pop),
            maxiter=max(0, budget // count - 1),
            seed=seed,
            tol=0,
            atol=0,
            polish=False,
        )
        message = str(fit.message)
    exact = problem.loss(best, scale_fit_stage=stage)
    np.testing.assert_allclose(exact, loss, atol=1e-12, rtol=2e-10)
    if not problem.feasible(best, tol=5e-8):
        raise ValueError("Final geometry violates the original constraints")
    return dict(
        method=method,
        stage=stage,
        seed=seed,
        budget=budget,
        initial=initial.tolist(),
        parameters=best.tolist(),
        loss=exact,
        rms=float(np.sqrt(exact)),
        evaluations=evaluations,
        elapsed_seconds=time.monotonic() - began,
        message=str(message),
        improvements=history,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("slsqp", "dfols", "cobyqa", "cma", "de"))
    parser.add_argument("mode", choices=("var", "tFix", "dFix"))
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--stage", choices=("after_geometry", "profiled"), default="after_geometry")
    parser.add_argument(
        "--initial", type=Path, help="JSON array of 17 coordinates, or object with a q member"
    )
    parser.add_argument("--seed", type=int, default=1041)
    parser.add_argument("--radius", type=float, default=0.23)
    parser.add_argument(
        "--budget", type=int, default=480, help="Function evaluations, or iterations for SLSQP"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = variant_input_directory(args.gate, 0.30)
    p = EndpointFitProblem(
        data / "bank_fit",
        data / "measurement_inputs.npz",
        data / "beam_prior.npz",
        geometry_mode=args.mode,
    )
    q = p.nominal
    if args.initial:
        row = json.loads(args.initial.read_text())
        q = np.asarray(row["q"] if isinstance(row, dict) else row, dtype=float)
    result = run(p, args.stage, args.method, q, seed=args.seed, budget=args.budget, radius=args.radius)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
