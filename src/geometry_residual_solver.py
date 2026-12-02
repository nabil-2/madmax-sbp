"""Constrained residual-vector trust-region refinement for movable disks."""

import numpy as np

from .analysis_3d import validate_scale_fit_stage
from .geometry_block_search import geometry_halfspaces


def search_coordinates(problem):
    """Map gap changes, tilts and independent endpoint shifts onto the original feasible set."""
    ids = np.asarray(problem.free_indices)
    nominal = problem.nominal
    transform = np.diag([2.0] * 3 + [5.0] * 6 + [2.0] * 8)
    transform[:3, :3] = 2 * np.tril(np.ones((3, 3)))
    if problem.geometry_mode == "var":
        d1, d2, d3 = transform[:3, :3]
        # Independent endpoint shifts relative to the nearest gap midpoint.
        # This is an invertible change of search coordinates.
        transform[9:, :3] = np.repeat([d3, (d2 + d3) / 2, (d1 + d2) / 2, d1 / 2], 2, axis=0)
    transform = transform[np.ix_(ids, ids)]
    a, b = geometry_halfspaces(problem)
    bounds = np.asarray(problem.bounds())
    a = np.vstack((a, np.eye(17), -np.eye(17)))
    b = np.r_[b, bounds[:, 1], -bounds[:, 0]] - a @ nominal
    a = a[:, ids] @ transform
    norm = np.linalg.norm(a, axis=1)
    take = norm > 1e-12
    a, b = a[take] / norm[take, None], b[take] / norm[take]
    normals = np.asfortranarray(-a.T)
    identity = np.eye(len(ids))

    def project(x):
        import quadprog

        if np.all(a @ x <= b + 1e-12):
            return np.copy(x)
        return quadprog.solve_qp(identity, x, normals, -b)[0]

    def from_geometry(q):
        return np.linalg.solve(transform, np.asarray(q)[ids] - nominal[ids])

    def to_geometry(x):
        q = nominal.copy()
        q[ids] += transform @ x
        return q

    return from_geometry, to_geometry, project, a, b, transform


def residual_refinement(problem, initial, stage, *, budget=600, radius=0.09, seed=9100):
    """Fit the original complex residual with DFO-LS in normalized gap coordinates."""
    import dfols

    validate_scale_fit_stage(stage)
    if problem.geometry_mode not in ("var", "tFix", "seq") or not problem.feasible(initial, tol=1e-7):
        raise ValueError("This refinement requires movable disks and a feasible starting geometry")
    from_geometry, to_geometry, project, _, _, _ = search_coordinates(problem)
    x0 = project(from_geometry(initial))
    best = np.copy(initial)
    best_loss = problem.loss(best, scale_fit_stage=stage)
    count = 0
    weight = np.sqrt(np.count_nonzero(problem.eligible))

    def vector(x):
        nonlocal best, best_loss, count
        q = to_geometry(x)
        if not problem.feasible(q, tol=2e-6):
            raise ValueError("Residual solver evaluated a point outside the geometry polytope")
        result = problem.evaluate(q, fit_scale=stage == "profiled")
        r = result["residual_vectors"][problem.eligible].ravel() / weight
        packed = np.r_[r.real, r.imag]
        loss = float(packed @ packed)
        if loss < best_loss and problem.feasible(q, tol=2e-8):
            best, best_loss = q, loss
        count += 1
        return packed

    state = np.random.get_state()
    try:
        np.random.seed(seed)
        fit = dfols.solve(
            vector,
            x0,
            projections=[project],
            rhobeg=radius,
            rhoend=3e-5,
            maxfun=budget,
            user_params={"restarts.use_restarts": False},
            do_logging=False,
        )
    finally:
        np.random.set_state(state)
    exact = problem.loss(best, scale_fit_stage=stage)
    np.testing.assert_allclose(best_loss, exact, rtol=2e-10, atol=1e-13)
    return dict(
        initial_parameters=np.asarray(initial).tolist(),
        parameters=best.tolist(),
        loss=float(exact),
        success=fit.flag == fit.EXIT_SUCCESS,
        status=int(fit.flag),
        message=str(fit.msg),
        evaluations=count,
        gradient_evaluations=0,
    )
