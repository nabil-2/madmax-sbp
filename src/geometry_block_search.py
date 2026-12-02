"""Screen nominal-derived disk positions and independently feasible thread ends.

All scored fields come from EndpointFitProblem. At fixed disks a thread's field
depends only on its own pair of endpoint shifts. This permits exact scoring of
many combinations of already evaluated traces.
"""

import hashlib
from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.stats import qmc

from .analysis_3d import validate_scale_fit_stage

BLOCK_SEED = 281107


def clearance_hull_rows(problem):
    """Keep the upper hull of the required clearance along each thread and face."""
    groups = {}
    for i, (*face, position) in enumerate(problem.clear_meta):
        points = groups.setdefault(tuple(face), {})
        if position not in points or problem.clear_lower[i] > problem.clear_lower[points[position]]:
            points[position] = i
    keep = []
    for group in groups.values():
        hull = []
        for x, i in sorted(group.items()):
            y = problem.clear_lower[i]
            while len(hull) >= 2:
                xa, ya, _ = hull[-2]
                xb, yb, _ = hull[-1]
                if (yb - ya) * (x - xb) > (y - yb) * (xb - xa):
                    break
                hull.pop()
            hull.append((x, y, i))
        keep.extend(point[2] for point in hull)
    return keep


def geometry_halfspaces(problem):
    """Return A and b in the native 17 coordinates, with A @ q <= b."""
    keep = clearance_hull_rows(problem)
    matrices = [-problem.clear_A[keep]]
    limits = [-problem.clear_lower[keep]]
    for constraint in problem.constraints()[1:]:
        for sign, limit in ((1, constraint.ub), (-1, constraint.lb)):
            bound = np.broadcast_to(limit, len(constraint.A))
            take = np.isfinite(bound)
            matrices.append(sign * constraint.A[take])
            limits.append(sign * bound[take])
    return np.vstack(matrices), np.concatenate(limits)


def feasible_polygon(rows, limits, bounds):
    """Clip the two endpoint bounds against a thread's linear clearance constraints."""
    (x0, x1), (y0, y1) = bounds
    polygon = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    for row, limit in zip(rows, limits):
        distance = polygon @ row - limit
        inside = distance <= 1e-12
        if inside.all():
            continue
        if not inside.any():
            return np.empty((0, 2))
        clipped = []
        for j, vertex in enumerate(polygon):
            k = (j + 1) % len(polygon)
            if inside[j]:
                clipped.append(vertex)
            if inside[j] != inside[k]:
                fraction = np.clip(distance[j] / (distance[j] - distance[k]), 0.0, 1.0)
                clipped.append(vertex + fraction * (polygon[k] - vertex))
        polygon = np.asarray(clipped)
    return polygon


def nearest_point(point, polygon):
    """Euclidean projection onto a convex polygon, segment, or single point."""
    edge = np.roll(polygon, -1, axis=0) - polygon
    offset = point - polygon
    cross = edge[:, 0] * offset[:, 1] - edge[:, 1] * offset[:, 0]
    area2 = abs(
        np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1))
    )
    if area2 > 1e-10 and np.all(cross >= -1e-11):
        return np.copy(point)
    lengths = np.sum(edge**2, axis=1)
    fraction = np.divide(
        np.sum(offset * edge, axis=1), lengths, out=np.zeros_like(lengths), where=lengths > 0
    )
    closest = polygon + np.clip(fraction, 0.0, 1.0)[:, None] * edge
    return closest[np.argmin(np.sum((closest - point) ** 2, axis=1))]


def sobol_disk_poses(problem, samples=512, seed=BLOCK_SEED):
    """Cover three gap changes and six absolute tilts, with the nominal pose first."""
    if samples < 1:
        raise ValueError("At least one disk pose is required")
    points = (
        2 * qmc.Sobol(9, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(samples))))[:samples]
        - 1
    )
    poses = np.tile(problem.nominal[:9], (samples, 1))
    bound = problem.tilt_bound
    for i in range(1, samples):
        poses[i, :3] += np.cumsum(2 * points[i, :3])
        excursion = (0.0, 0.35, 1.0, 1.0)[i % 4]
        poses[i, 3:] = np.clip(poses[i, 3:] + bound * excursion * points[i, 3:], -bound, bound)
    return poses


def endpoint_geometry(problem):
    matrix, limits = geometry_halfspaces(problem)
    moves = np.any(matrix[:, 9:].reshape(-1, 4, 2) != 0, axis=2)
    if np.any(moves.sum(axis=1) > 1):
        raise ValueError("A clearance constraint couples different threads")
    groups = []
    for thread in range(4):
        take = moves[:, thread]
        pair = slice(9 + 2 * thread, 11 + 2 * thread)
        groups.append((matrix[take, :9], matrix[take, pair], limits[take]))
    return (matrix[~moves.any(axis=1), :9], limits[~moves.any(axis=1)]), groups


def endpoint_choices(problem, disk, groups, index, seed, count):
    """Build feasible pairs for each thread at this disk pose."""
    if count < 6:
        raise ValueError("At least six endpoint proposals are required")
    bounds = np.asarray(problem.bounds())[9:].reshape(4, 2, 2)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    endpoints = np.empty((count, 4, 2))
    for j, (disk_rows, endpoint_rows, rhs) in enumerate(groups):
        poly = feasible_polygon(endpoint_rows, rhs - disk_rows @ disk, bounds[j])
        if not len(poly):
            return None
        low, high = bounds[j].T
        proposals = [
            problem.nominal[9 + 2 * j : 11 + 2 * j],
            low,
            high,
            (low[0], high[1]),
            (high[0], low[1]),
            poly.mean(axis=0),
        ]
        proposals.extend(rng.uniform(low, high, size=(count - len(proposals), 2)))
        endpoints[:, j] = [nearest_point(np.asarray(v), poly) for v in proposals]
    return endpoints


class ThreadScores:
    """Sufficient statistics of the original normalized complex residual."""

    def __init__(self, problem):
        if tuple(problem.fit_threads) != (0, 1, 2, 3) or not np.any(problem.eligible):
            raise ValueError("This search needs four fitted threads and selected frequencies")
        self.use = problem.eligible
        self.observed = np.concatenate([line["yp"] for line in problem.lines], axis=1)[self.use]
        self.power = (abs(self.observed) ** 2).sum(axis=1)
        self.edges = np.cumsum([0] + [line["yp"].shape[1] for line in problem.lines])
        if np.any(self.power <= 0):
            raise ValueError("A selected frequency has zero measured power")

    def terms(self, template):
        t = template[self.use]
        model_power, overlap = [], []
        for left, right in zip(self.edges[:-1], self.edges[1:]):
            part = t[:, left:right]
            model_power.append((abs(part) ** 2).sum(axis=1))
            overlap.append((part.conj() * self.observed[:, left:right]).sum(axis=1))
        return np.asarray(model_power), np.asarray(overlap)

    def loss(self, stage, power, overlap):
        if stage == "after_geometry":
            return np.mean(1 + (power - 2 * overlap.real) / self.power, axis=-1)
        validate_scale_fit_stage(stage)
        safe = np.where(power > 0, power, 1.0)
        loss = np.mean(1 - abs(overlap) ** 2 / (safe * self.power), axis=-1)
        return np.where(np.any(power <= 0, axis=-1), np.inf, np.maximum(loss, 0.0))

    def best_indices(self, stage, powers, overlaps, *, exhaustive=True):
        """Select four endpoint pairs by the requested geometry objective alone."""
        if stage == "after_geometry":
            return np.argmin(np.mean((powers - 2 * overlaps.real) / self.power, axis=-1), axis=0)
        validate_scale_fit_stage(stage)
        count = len(powers)
        if exhaustive:
            indices = np.indices((count,) * 4).reshape(4, -1)
            power = sum(powers[indices[t], t] for t in range(4))
            overlap = sum(overlaps[indices[t], t] for t in range(4))
            return indices[:, np.argmin(self.loss(stage, power, overlap))]
        # A 33-by-33 grid has 1089 choices per thread. Minimize exactly along
        # one thread at a time with one shared c per frequency across all four.
        matched = self.loss(stage, powers.sum(axis=1), overlaps.sum(axis=1))
        initials = np.unique(
            np.r_[np.argsort(matched, kind="stable")[:4], np.linspace(0, count - 1, 5, dtype=int)]
        )
        best, best_indices = np.inf, None
        for start in initials:
            indices = np.full(4, start)
            for _ in range(40):
                previous = indices.copy()
                for j in range(4):
                    other = [t for t in range(4) if t != j]
                    power = sum(powers[indices[t], t] for t in other) + powers[:, j]
                    overlap = sum(overlaps[indices[t], t] for t in other) + overlaps[:, j]
                    losses = self.loss(stage, power, overlap)
                    k = int(np.argmin(losses))
                    if losses[k] + 1e-14 < losses[indices[j]]:
                        indices[j] = k
                if np.array_equal(previous, indices):
                    break
            total = self.loss(
                stage, powers[indices, range(4)].sum(axis=0), overlaps[indices, range(4)].sum(axis=0)
            )
            if total < best:
                best, best_indices = total, indices.copy()
        return best_indices


def block_terms(problem, disk, choices, scores):
    """Solve the stack once for identical disks. Every bead field uses its actual endpoints."""
    rows = []
    original = problem._fixed_disk_solution
    if problem.geometry_mode != "dFix":
        problem._fixed_disk_solution = None
    try:
        for endpoints in choices:
            geometry = np.r_[disk, endpoints.ravel()]
            if not problem.feasible(geometry, tol=1e-7):
                raise ValueError("Endpoint proposal violates the original constraints")
            result = problem.evaluate(geometry, fit_scale=False)
            problem._fixed_disk_solution = result["solution"]
            rows.append(scores.terms(result["template"]))
    finally:
        problem._fixed_disk_solution = original
    return tuple(np.asarray(column) for column in zip(*rows))


def block_record(disk, choices, scores, powers, overlaps, stage, index, *, exhaustive=True):
    indices = scores.best_indices(stage, powers, overlaps, exhaustive=exhaustive)
    threads = np.arange(4)
    loss = scores.loss(
        stage, powers[indices, threads].sum(axis=0), overlaps[indices, threads].sum(axis=0)
    )
    return dict(
        index=int(index), q=np.r_[disk, choices[indices, threads].ravel()].tolist(), loss=float(loss)
    )


def fixed_disk_screen(problem, stages, mesh=33):
    """Screen a square endpoint grid for all four threads at nominal disks."""
    if problem.geometry_mode != "dFix" or mesh < 2:
        raise ValueError("Fixed-disk screening requires dFix and at least two grid points per axis")
    _, groups = endpoint_geometry(problem)
    disk = problem.nominal[:9]
    bounds = np.asarray(problem.bounds())[9:].reshape(4, 2, 2)
    grid = np.asarray(list(product(np.linspace(0.0, 1.0, mesh), repeat=2)))
    choices = np.empty((len(grid), 4, 2))
    for j, (disk_rows, rows, rhs) in enumerate(groups):
        # Contract along a segment from the known feasible nominal endpoint pair.
        # This samples the full square in the interior and retains its clearance boundary.
        nominal = problem.nominal[9 + 2 * j : 11 + 2 * j]
        low, high = bounds[j].T
        direction = low + (high - low) * grid - nominal
        slack = rhs - disk_rows @ disk - rows @ nominal
        delta = direction @ rows.T
        fraction = np.divide(
            slack[None, :], delta, where=delta > 1e-12, out=np.full_like(delta, np.inf)
        ).min(axis=1, initial=np.inf)
        fraction = np.minimum(1.0, np.maximum(0.0, fraction)) * (1 - 1e-9)
        choices[:, j] = nominal + direction * fraction[:, None]
    scores = ThreadScores(problem)
    powers, overlaps = block_terms(problem, disk, choices, scores)
    records = {
        stage: block_record(disk, choices, scores, powers, overlaps, stage, 0, exhaustive=False)
        for stage in stages
    }
    digest = hashlib.sha256(choices.astype("<f8").tobytes()).hexdigest()
    for stage, row in records.items():
        direct = problem.loss(np.asarray(row["q"]), scale_fit_stage=stage)
        np.testing.assert_allclose(direct, row["loss"], rtol=2e-10, atol=1e-13)
    return records, digest, len(choices)


def disk_screen(problem, poses, stage, *, seed=BLOCK_SEED, count=8, indices=None):
    """Return one ranked endpoint combination per feasible disk pose (or the fixed endpoints)."""
    validate_scale_fit_stage(stage)
    scores = ThreadScores(problem)
    fixed = problem.geometry_mode in ("tFix", "seq")
    if problem.geometry_mode not in ("var", "tFix", "seq"):
        raise ValueError("Disk screening requires movable disks")
    (disk_rows, rhs), groups = endpoint_geometry(problem)
    records = []
    digest = hashlib.sha256()
    calls = 0
    for i in range(len(poses)) if indices is None else indices:
        disk = poses[i]
        if np.any(disk_rows @ disk > rhs + 1e-10):
            continue
        if fixed:
            q = np.r_[disk, problem.nominal[9:]]
            if not problem.feasible(q, tol=1e-9):
                continue
            loss = problem.loss(q, scale_fit_stage=stage)
            records.append(dict(index=int(i), q=q.tolist(), loss=float(loss)))
            digest.update(q.astype("<f8").tobytes())
            calls += 1
            continue
        choices = endpoint_choices(problem, disk, groups, i, seed, count)
        if choices is None:
            continue
        digest.update(disk.astype("<f8").tobytes())
        digest.update(choices.astype("<f8").tobytes())
        powers, overlaps = block_terms(problem, disk, choices, scores)
        records.append(block_record(disk, choices, scores, powers, overlaps, stage, i))
        calls += len(choices)
    return records, digest.hexdigest(), calls


def distinct_disk_starts(records, count, separation_mm=0.32):
    """Keep distinct disk-gap basins, in increasing loss order."""
    if count < 0 or separation_mm < 0:
        raise ValueError("The start count and gap separation must be nonnegative")
    if count == 0:
        return []
    chosen, gaps = [], []
    for row in sorted(records, key=lambda r: (r["loss"], r["index"])):
        distances = np.diff([0.0, *row["q"][:3]])
        if all(np.linalg.norm(distances - previous) > separation_mm for previous in gaps):
            chosen.append(row)
            gaps.append(distances)
            if len(chosen) == count:
                break
    return chosen


def gap_face_poses(problem):
    """Cover edges and faces of the feasible three-gap region at nominal tilts.

    Project the joint gap/endpoint polytope onto gap coordinates by solving
    linear programs in the outward normal directions of its convex hull.
    Include the fixed-endpoint section in the same deterministic design.
    """
    matrix, limits = geometry_halfspaces(problem)
    cumulative = np.tril(np.ones((3, 3)))
    nominal = problem.nominal
    limit_at_tilt = limits - matrix[:, 3:9] @ nominal[3:9]
    gap_matrix = matrix[:, :3] @ cumulative
    points = {}
    for moving_threads in (True, False):
        coefficients = np.column_stack((gap_matrix, matrix[:, 9:])) if moving_threads else gap_matrix
        rhs = limit_at_tilt if moving_threads else limit_at_tilt - matrix[:, 9:] @ nominal[9:]
        keep = np.linalg.norm(coefficients, axis=1) > 1e-12
        a, b = coefficients[keep], rhs[keep]
        # Both scale policies and both movable-disk configurations share the design.
        # A tFix problem subsequently discards all poses infeasible with fixed ends.
        endpoint_bound = problem.endpoint_bound if problem.geometry_mode == "var" else 2.0
        bounds = [(-2.0, 2.0)] * 3 + ([(-endpoint_bound, endpoint_bound)] * 8 if moving_threads else [])

        def support(normal):
            cost = np.zeros(a.shape[1])
            cost[:3] = -normal
            result = linprog(cost, A_ub=a, b_ub=b, bounds=bounds, method="highs")
            if not result.success:
                raise ValueError(f"Cannot construct the feasible disk-gap region: {result.message}")
            return result.x[:3]

        directions = np.vstack(
            (
                np.eye(3),
                -np.eye(3),
                list(product((-1, 1), repeat=3)),
                np.random.default_rng(3366).normal(size=(25, 3)),
            )
        )
        vertices = {tuple(np.round(support(d), 10)) for d in directions}
        for _ in range(100):
            coordinates = np.array(sorted(vertices))
            hull = ConvexHull(coordinates)
            additions = set()
            for facet in np.unique(hull.equations.round(9), axis=0):
                normal, offset = facet[:3], facet[3]
                point = support(normal)
                if normal @ point + offset > 3e-8:
                    additions.add(tuple(np.round(point, 10)))
            if not additions - vertices:
                break
            vertices.update(additions)
        else:
            raise RuntimeError("Feasible gap hull did not close")
        edge_normals = {}
        for tri, equation in zip(hull.simplices, hull.equations):
            for j, k in combinations(tri, 2):
                edge_normals.setdefault(tuple(sorted((j, k))), []).append(equation[:3])

        def add(gaps):
            points[tuple(np.round(gaps, 7))] = np.r_[cumulative @ gaps, nominal[3:9]]

        for (j, k), normals in edge_normals.items():
            if any(np.linalg.norm(normals[0] - n) > 2e-6 for n in normals[1:]):
                steps = int(np.ceil(np.max(abs(coordinates[j] - coordinates[k])) / 0.065)) + 1
                for gaps in np.linspace(coordinates[j], coordinates[k], steps):
                    add(gaps)
        samples = qmc.Sobol(2, scramble=True, seed=537).random_base2(4)
        for tri in hull.simplices:
            a0, a1, a2 = coordinates[tri]
            for u, v in samples:
                t = np.sqrt(u)
                add((1 - t) * a0 + t * ((1 - v) * a1 + v * a2))
    poses = np.array(list(points.values()))
    poses = poses[np.random.default_rng(4281).permutation(len(poses))]
    # Rounded LP vertices can exceed an inequality by nanometres.
    return nominal[:9] + (poses - nominal[:9]) * (1 - 1e-8)
