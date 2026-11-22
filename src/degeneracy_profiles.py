"""Finite, constrained profiles evaluated with the native 3D field solver."""
from functools import lru_cache
from itertools import combinations
import json
import time

import numpy as np
from scipy.optimize import LinearConstraint, brentq, linprog, minimize

from .analysis_3d import fit_complex_scale
from .degeneracy_3d import WORK, hardware, save_json


def geometry_inequalities(e):
    """Remove redundant clearance rows along a chord, keeping its upper hull.

    Within a given thread/face pair the row of coefficients varies affinely
    with chord position. An intermediate lower bound below the straight chord
    between two retained lower bounds is implied by the two retained rows.
    Every returned solution is also checked against the original inequalities.
    """
    p = e.problem
    groups = {}
    for i, (*face, position) in enumerate(p.clear_meta):
        points = groups.setdefault(tuple(face), {})
        if position not in points or p.clear_lower[i] > p.clear_lower[points[position]]:
            points[position] = i
    keep = []
    for group in groups.values():
        hull = []
        for x, i in sorted(group.items()):
            y = p.clear_lower[i]
            while len(hull) >= 2:
                xa, ya, _ = hull[-2]
                xb, yb, _ = hull[-1]
                if (yb-ya)*(x-xb) > (y-yb)*(xb-xa):
                    break
                hull.pop()
            hull.append((x, y, i))
        keep.extend(point[2] for point in hull)
    # Experiment.open emits lower clearance rows first and box bounds last.
    keep.extend(range(len(p.clear_meta), len(e.b)-2*e.n))
    return e.A[keep], e.b[keep]


def target_values(e, kind, row, limits):
    if kind == "boost":
        targets = np.r_[np.geomspace(e.fit_boost, e.peer_boost, 4),
                        e.fit_boost * np.array([.7, .9, 1.1, 1.3])]
        if e.mode == "dFix":
            bracket = json.loads((e.out / "boost_bracket.json").read_text())
            if bracket["signature"] != e.signature:
                raise ValueError("Boost bracket belongs to a different fit")
            lo, hi = (side["boost"] for side in bracket["bounds"])
            targets = np.clip(targets, lo, hi)
        return np.unique(targets)
    lower, upper = limits
    offsets = [0.]
    for side, reach in ((-1, -lower), (1, upper)):
        if reach > 0.002:
            end = min(1., reach)
            offsets.extend([side*end/2, side*end])
    if kind in ("disk", "thread"):
        delta = float(row @ (e.peer-e.fit))
        offsets.extend([delta/2, delta])
    return np.unique(np.round(offsets, 8))


def profile_definition(e, kind, local, A, b):
    if kind == "boost":
        return None, None, target_values(e, kind, None, None)
    if kind == "disk":
        row = np.eye(e.n)[1]
    elif kind == "thread":
        # T2 midpoint z is the mean of its two endpoint coordinates.
        row = np.zeros(e.n)
        row[[e.indices.index(i) for i in (13, 14)]] = .5
    else:
        row = local["free_v" if e.profiled else "unit_v"][-1].copy()
    ends = []
    for sign in (1, -1):
        opt = linprog(sign*row, A_ub=A, b_ub=b, bounds=e.bounds, method="highs")
        if not opt.success:
            raise ValueError(opt.message)
        ends.append(float(row @ (opt.x-e.fit)))
    return row, ends, target_values(e, kind, row, ends)


def scale_and_derivative(t, dt, y):
    power = np.vdot(t, t).real
    c = np.vdot(t, y)/power
    dc = (dt.conj().T @ y - 2*c*(t.conj() @ dt).real)/power
    return c, dc


class ProfileModel:
    """Exact objective and reported boost. Share field calls between their Jacobians."""
    def __init__(self, e, measured, anchor):
        self.e = e
        self.y = e.y if measured else e.reference
        self.weights = 1/(len(e.f)*np.sum(abs(self.y)**2, axis=1))
        self.value = lru_cache(maxsize=4)(self._value)
        self.u = anchor["u"].copy()
        self.t, self.beta = anchor["t"].copy(), float(anchor["beta"])
        self.dt, self.db = anchor["dt"].copy(), anchor["db"].copy()
        self.uses = 0
        self.calls = 0
        self.exact = False
        self.central = False
        self.exact_at_u = True
        self.disk_count = getattr(e, "disk_count", min(9, e.n))
        self.thread_weights = np.zeros((e.y.shape[1], e.n-self.disk_count))
        if self.thread_weights.shape[1]:
            offset = 0
            for thread, line in enumerate(e.problem.lines):
                w = line["weights"]
                self.thread_weights[offset:offset+len(w), 2*thread:2*thread+2] = w
                offset += len(w)

    def _value(self, key):
        self.calls += 1
        return self.e.solve(np.frombuffer(key, dtype=np.float64))

    def fields(self, u):
        return self.value(np.ascontiguousarray(u, dtype=np.float64).tobytes())

    def _finite_differences(self, u, t, beta):
        h = 1e-4  # mm in every coordinate
        disks = self.disk_count
        steps = np.eye(self.e.n)[:disks] * h
        signs = np.where(u[:disks]+h > self.e.bounds[:disks, 1], -1., 1.)
        steps *= signs[:, None]
        if self.thread_weights.shape[1]:
            # z=(1-w)z_A+w*z_B. A common displacement gives the derivative
            # with respect to z at all bead positions in one forward solve.
            steps = np.vstack([steps, np.r_[np.zeros(disks), np.full(self.e.n-disks, h)]])
            signs = np.r_[signs, 1.]
        trials = list(u+steps)
        if self.central:
            trials.extend(u-steps)
        if hasattr(self.e, "solve_many"):
            values = self.e.solve_many(trials)
            self.calls += len(trials)
        else:
            values = [self.fields(q) for q in trials]
        for j, sign in enumerate(signs):
            tt, bb = values[j]
            other, base_beta = values[j+len(steps)] if self.central else (t, beta)
            step = (2 if self.central else 1)*h*sign
            dt = (tt-other)/step
            if j == disks:
                self.dt[..., disks:] = dt[..., None]*self.thread_weights[None, ...]
                self.db[disks:] = 0.
            else:
                self.dt[..., j] = dt
                self.db[j] = (bb-base_beta)/step

    def derivatives(self, u):
        if np.array_equal(u, self.u) and (not self.exact or self.exact_at_u):
            return self.dt, self.db
        t, beta = self.fields(u)
        step = u-self.u
        norm2 = float(step @ step)
        # Secant derivatives accelerate the approach. The final optimization
        # uses fresh finite differences at every distinct gradient location.
        if not self.exact and 1e-15 < norm2 < .35**2 and self.uses < 10:
            self.dt += ((t-self.t-self.dt @ step)/norm2)[..., None]*step
            self.db += (beta-self.beta-self.db @ step)/norm2*step
            self.uses += 1
            self.exact_at_u = False
        else:
            self._finite_differences(u, t, beta)
            self.uses = 0
            self.exact_at_u = True
        self.u, self.t, self.beta = u.copy(), t, beta
        return self.dt, self.db

    def residual(self, t):
        c = (fit_complex_scale(t, self.y) if self.e.profiled else np.ones(len(t)))
        return c, c[:, None]*t-self.y

    def loss(self, u):
        _, r = self.residual(self.fields(u)[0])
        return float(np.sum(self.weights * np.sum(abs(r)**2, axis=1)))

    def gradient(self, u):
        t, _ = self.fields(u)
        dt, _ = self.derivatives(u)
        c, r = self.residual(t)
        # With a profiled scale r is orthogonal to t, so the dc term vanishes.
        return 2*np.einsum("fp,fpd->d", r.conj()*(self.weights*c)[:, None], dt).real

    def boost(self, u):
        t, b = self.fields(u)
        return self.e.scaled_boost(t, b)

    def log_boost_gradient(self, u):
        t, b = self.fields(u)
        dt, db = self.derivatives(u)
        k = self.e.k
        c, dc = scale_and_derivative(t[k], dt[k], self.e.y[k])
        return np.real(dc/c) + db/b


def optimize_point(model, u, kind, row, target, A, b, *, warm_iterations=38,
                   polish_iterations=140):
    e = model.e
    linear = LinearConstraint(A, -np.inf, b)
    # SLSQP may try a point outside its linear constraints during a line
    # search. A bead past a disk face has no forward solution in that gap.
    # Use a merit penalty there. All accepted results are evaluated directly.
    def violation(x):
        gaps = A @ x - b
        index = int(np.argmax(gaps))
        return gaps[index], A[index]

    if row is None:
        anchor_u = u.copy()
        anchor_log = np.log(model.boost(u)/target)
        anchor_gradient = model.log_boost_gradient(u)
        def boost_error(x):
            if violation(x)[0] > .001:
                return anchor_log + anchor_gradient @ (x-anchor_u)
            return np.log(model.boost(x)/target)
        def boost_gradient(x):
            return anchor_gradient if violation(x)[0] > .001 else model.log_boost_gradient(x)
        equality = dict(type="eq", fun=boost_error, jac=boost_gradient)
    else:
        value = target + row @ e.fit
        equality = LinearConstraint(row, value, value)
        nearest = minimize(lambda x: .5*np.sum((x-u)**2), u, jac=lambda x: x-u,
                           method="SLSQP", bounds=e.bounds, constraints=[linear, equality],
                           options={"ftol": 1e-12, "maxiter": 100})
        if not e.feasible(nearest.x) or abs(row @ nearest.x-value)>1e-6:
            raise RuntimeError(f"Could not construct the geometry slice: {nearest.message}")
        u = nearest.x
    constraints = [linear, equality]
    def scaled_loss(x):
        excess, _ = violation(x)
        if excess > .001:
            return 1e5*(1+excess)
        return 100*model.loss(x)
    def scaled_gradient(x):
        excess, normal = violation(x)
        if excess > .001:
            return 1e5*normal
        return 100*model.gradient(x)

    results = []
    for exact, iterations, tol in ((False, warm_iterations, 1e-5), (True, polish_iterations, 2e-6)):
        if iterations == 0:
            continue
        model.exact = exact
        if exact and hasattr(e, "solve_many"):
            model.central = True
        result = minimize(scaled_loss, u, jac=scaled_gradient, method="SLSQP",
                          bounds=e.bounds, constraints=constraints,
                          options={"ftol": tol, "maxiter": iterations})
        u = result.x
        results.append(dict(success=bool(result.success), message=str(result.message), iterations=int(result.nit)))
    boost = model.boost(u)
    achieved = float(row @ (u-e.fit)) if row is not None else boost
    error = abs(achieved-target) if row is not None else abs(np.log(boost/target))
    return dict(target=float(target), achieved=achieved, geometry=u.tolist(), scaled_boost=boost,
                rms=float(np.sqrt(model.loss(u))), constraint_error=float(error),
                feasible=bool(e.feasible(u, 1e-6) and error <= (2e-6 if row is not None else 2e-4)),
                converged=bool(result.success), stages=results, evaluations=model.calls)


def continuation_geometry(e, prior, fallback):
    initial = np.asarray(prior["geometry"])
    feasible = e.feasible(initial, 1e-6)
    if not feasible:
        initial = fallback.copy()
    if prior["kind"] != "boost" or prior["constraint_error"] < .02:
        return initial, None
    # A large boost jump can leave the original optimization far off its
    # constraint. Follow the closest converged boost reached from the same seed.
    stages = prior.get("stages", [])
    blocked_line_search = stages and "directional derivative" in stages[-1]["message"].lower()
    closest = prior["constraint_error"] if feasible and not blocked_line_search else np.inf
    source = None
    for path in e.out.glob(f'boost_*_{prior["start"]}.json'):
        trial = json.loads(path.read_text())
        if trial["signature"] != e.signature or not (trial["converged"] and trial["feasible"]):
            continue
        distance = abs(np.log(trial["achieved"]/prior["target"]))
        if distance < closest:
            closest = distance
            initial = np.asarray(trial["geometry"])
            source = {k: trial[k] for k in ("start", "target", "index", "job")}
    return initial, source


def bracketed_boost_geometry(e, prior):
    """Look for a feasible boost along segments between results reached from the same seed."""
    target = prior["target"]
    paths = sorted(e.out.glob(f'boost_*_{prior["start"]}.json'))
    seeds = [json.loads(p.read_text()) for p in paths]
    seeds = [s for s in seeds if s["signature"] == e.signature and
             ((s["converged"] and s["feasible"]) or s["index"] == prior["index"]) and
             e.feasible(np.asarray(s["geometry"]), 1e-6)]
    seeds.sort(key=lambda s: (abs(np.log(s["scaled_boost"]/target)), s["index"]))
    fractions = np.linspace(0., 1., 9)
    for a, b in combinations(seeds, 2):
        left, right = np.asarray(a["geometry"]), np.asarray(b["geometry"])
        def geometry(fraction):
            return (1.-fraction)*left + fraction*right
        trials = [geometry(f) for f in fractions[1:-1]]
        fields = e.solve_many(trials) if hasattr(e, "solve_many") else [e.solve(q) for q in trials]
        boosts = [a["scaled_boost"], *(e.scaled_boost(t, beta) for t, beta in fields), b["scaled_boost"]]
        brackets = np.flatnonzero((np.asarray(boosts[:-1])-target)*(np.asarray(boosts[1:])-target) <= 0)
        if len(brackets):
            j = brackets[0]
            def error(fraction):
                return e.scaled_boost(*e.solve(geometry(fraction)))-target
            fraction = brentq(error, fractions[j], fractions[j+1], xtol=1e-11)
            return geometry(fraction), dict(start=prior["start"], indices=[a["index"], b["index"]],
                                             jobs=[a["job"], b["job"]], fraction=float(fraction))
    return None, None


def run_profile(e, kind, index, start, *, resume=False, bracket_boost=False):
    if kind not in (e.coordinate_profile, "weak", "boost") or start not in ("fit", "peer"):
        raise ValueError("Expected coordinate/weak/boost profile and start fit/peer")
    if bracket_boost and (not resume or kind != "boost"):
        raise ValueError("Boost bracketing requires a boost continuation")
    peer_name = e.name.rsplit("_", 1)[0] + ("_after" if e.profiled else "_during")
    with np.load(e.out/"local_fit.npz") as local:
        assert str(local["signature"]) == e.signature
        A, b = geometry_inequalities(e)
        row, ends, targets = profile_definition(e, kind, local, A, b)
        index = int(index)
        target = targets[index]
        anchor_path = (e.out if start == "fit" else WORK/peer_name)/"local_fit.npz"
        with np.load(anchor_path) as anchor:
            np.testing.assert_array_equal(anchor["u"], e.fit if start == "fit" else e.peer)
            model = ProfileModel(e, kind == "boost", anchor)
    path = e.out / f"{kind}_{index}_{start}.json"
    begin = time.monotonic()
    prior_seconds = 0.
    if resume:
        prior = json.loads(path.read_text())
        if prior["signature"] != e.signature or prior["target"] != target:
            raise ValueError("Continuation requires the same input geometry, traces and target")
        if prior["converged"] and prior["feasible"]:
            return
        initial, nearby = continuation_geometry(e, prior, model.u)
        bracket = None
        if bracket_boost:
            initial, bracket = bracketed_boost_geometry(e, prior)
            if initial is None:
                print("The sampled segments from this seed did not bracket the target boost", flush=True)
                return
            nearby = None
        model.exact = model.central = True
        result = optimize_point(model, initial, kind, row, target, A, b,
                                warm_iterations=0, polish_iterations=260)
        result["stages"] = prior["stages"] + result["stages"]
        result["evaluations"] += prior["evaluations"]
        result["continued_from_job"] = prior["job"]
        if nearby is not None:
            result["continued_from_target"] = nearby
        if bracket is not None:
            result["continued_from_bracket"] = bracket
        prior_seconds = prior["seconds"]
    elif kind != "boost" and abs(target) < 1e-9 and start == "fit":
        result = dict(target=float(target), achieved=0., geometry=e.fit.tolist(), scaled_boost=e.fit_boost,
                      rms=0., constraint_error=0., feasible=True, converged=True, stages=[], evaluations=0)
    else:
        result = optimize_point(model, model.u.copy(), kind, row, target, A, b)
    result.update(case=e.name, kind=kind, start=start, index=index, signature=e.signature,
                  limits=ends, seconds=prior_seconds+time.monotonic()-begin, **hardware())
    save_json(path, result)
    print(json_line(result), flush=True)


def json_line(result):
    return (f"{result['case']} {result['kind']} {result['target']:.5g} {result['start']} "
            f"RMS {result['rms']:.6g}, feasible={result['feasible']}, converged={result['converged']}, "
            f"{result['evaluations']} optimizer field evaluations in {result['seconds']:.1f} s")
