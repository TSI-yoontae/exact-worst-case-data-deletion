from dataclasses import make_dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


class ScalarMModel:

    reg = 0.0
    delta = 1.345
    tau = 0.5
    smooth = 0.1

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float).reshape(-1)
        self.y = np.asarray(self.y, dtype=float).reshape(-1)
        self.offset = np.asarray(self.offset, dtype=float).reshape(-1)
        if not (self.x.size == self.y.size == self.offset.size):
            raise ValueError("x, y, and offset must have equal length")
        if self.x.size == 0:
            raise ValueError("empty model")
        if self.reg < 0:
            raise ValueError("reg must be non-negative")
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        if not (0 < self.tau < 1):
            raise ValueError("tau must be in (0, 1)")
        if self.smooth <= 0:
            raise ValueError("smooth must be positive")
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.y)) or not np.all(np.isfinite(self.offset)):
            raise ValueError("model arrays must be finite")

    @property
    def n(self):
        return int(self.x.size)

    @property
    def nonsmooth(self):
        return self.kind == "quantile"

    def linear_predictor(self, theta):
        return self.offset + self.x * theta

    def score(self, theta, indices = None):
        x = self.x if indices is None else self.x[indices]
        y = self.y if indices is None else self.y[indices]
        o = self.offset if indices is None else self.offset[indices]
        eta = o + x * theta

        if self.kind == "ols":
            return x * (eta - y)
        if self.kind == "logistic":
            return x * (expit(eta) - y)
        if self.kind == "poisson":
            mu = np.exp(np.clip(eta, -40.0, 40.0))
            return x * (mu - y)
        if self.kind == "huber":
            e = eta - y
            return x * np.clip(e, -self.delta, self.delta)
        if self.kind == "pseudo_huber":
            e = eta - y
            z = e / self.delta
            return x * e / np.sqrt(1.0 + z * z)
        if self.kind == "quantile":


            out = np.zeros_like(x)
            nz = x != 0.0
            xn = x[nz]
            b = (y[nz] - o[nz]) / xn
            initial = np.where(xn > 0.0, -self.tau * xn, (1.0 - self.tau) * xn)
            out[nz] = initial + np.abs(xn) * (theta >= b)
            return out
        if self.kind == "smooth_quantile":


            p = expit((eta - y) / self.smooth)
            return x * (p - self.tau)
        raise ValueError(f"unknown kind: {self.kind}")

    def score_left(self, theta, indices = None):
        if self.kind != "quantile":
            return self.score(theta, indices)
        x = self.x if indices is None else self.x[indices]
        y = self.y if indices is None else self.y[indices]
        o = self.offset if indices is None else self.offset[indices]
        out = np.zeros_like(x)
        nz = x != 0.0
        xn = x[nz]
        b = (y[nz] - o[nz]) / xn
        initial = np.where(xn > 0.0, -self.tau * xn, (1.0 - self.tau) * xn)
        out[nz] = initial + np.abs(xn) * (theta > b)
        return out

    def curvature(self, theta, indices = None):
        x = self.x if indices is None else self.x[indices]
        y = self.y if indices is None else self.y[indices]
        o = self.offset if indices is None else self.offset[indices]
        eta = o + x * theta

        if self.kind == "ols":
            return x * x
        if self.kind == "logistic":
            p = expit(eta)
            return x * x * p * (1.0 - p)
        if self.kind == "poisson":
            mu = np.exp(np.clip(eta, -40.0, 40.0))
            return x * x * mu
        if self.kind == "huber":
            return x * x * (np.abs(eta - y) < self.delta)
        if self.kind == "pseudo_huber":
            z = (eta - y) / self.delta
            return x * x / np.power(1.0 + z * z, 1.5)
        if self.kind == "quantile":
            return np.zeros_like(x)
        if self.kind == "smooth_quantile":
            p = expit((eta - y) / self.smooth)
            return x * x * p * (1.0 - p) / self.smooth
        raise ValueError(f"unknown kind: {self.kind}")

    def objective(self, theta, indices = None):
        x = self.x if indices is None else self.x[indices]
        y = self.y if indices is None else self.y[indices]
        o = self.offset if indices is None else self.offset[indices]
        eta = o + x * theta
        e = eta - y

        if self.kind == "ols":
            losses = 0.5 * e * e
        elif self.kind == "logistic":
            losses = np.logaddexp(0.0, eta) - y * eta
        elif self.kind == "poisson":
            losses = np.exp(np.clip(eta, -40.0, 40.0)) - y * eta
        elif self.kind == "huber":
            ae = np.abs(e)
            losses = np.where(ae <= self.delta, 0.5 * e * e, self.delta * (ae - 0.5 * self.delta))
        elif self.kind == "pseudo_huber":
            losses = self.delta * self.delta * (np.sqrt(1.0 + (e / self.delta) ** 2) - 1.0)
        elif self.kind == "quantile":
            r = -e
            losses = np.where(r >= 0.0, self.tau * r, (self.tau - 1.0) * r)
        elif self.kind == "smooth_quantile":

            u = y - eta
            losses = self.tau * u + self.smooth * np.logaddexp(0.0, -u / self.smooth)
        else:
            raise ValueError(f"unknown kind: {self.kind}")
        return float(0.5 * self.reg * theta * theta + np.sum(losses))


ScalarMModel = make_dataclass(
    "ScalarMModel",
    [
        "x",
        "y",
        "offset",
        "kind",
        "reg",
        "delta",
        "tau",
        "smooth",
    ],
    namespace={
        key: value
        for key, value in vars(ScalarMModel).items()
        if key not in {"__dict__", "__weakref__"}
    },
    module=__name__,
)


def _monotone_crossing(f, lo, hi, tol = 1e-11, max_iter = 160):
    flo = float(f(lo))
    fhi = float(f(hi))
    if not (flo < 0.0 and fhi >= 0.0):
        if flo == 0.0:
            return lo
        if fhi == 0.0:
            return hi
        raise ValueError(f"invalid monotone bracket: f(lo)={flo}, f(hi)={fhi}")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = float(f(mid))
        if fm >= 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tol * (1.0 + abs(lo) + abs(hi)):
            break
    return hi


def _bracket(f, center = 0.0, initial_step = 1.0, max_expand = 100):
    fc = float(f(center))
    if not np.isfinite(fc):
        center = 0.0
        fc = float(f(center))
    if abs(fc) <= 1e-15:
        return center, center

    if fc < 0.0:
        lo = center
        step = initial_step
        hi = center + step
        fhi = float(f(hi))
        for _ in range(max_expand):
            if np.isfinite(fhi) and fhi >= 0.0:
                return lo, hi
            step *= 2.0
            hi = center + step
            fhi = float(f(hi))
    else:
        hi = center
        step = initial_step
        lo = center - step
        flo = float(f(lo))
        for _ in range(max_expand):
            if np.isfinite(flo) and flo <= 0.0:
                return lo, hi
            step *= 2.0
            lo = center - step
            flo = float(f(lo))
    raise RuntimeError("failed to bracket monotone root; finite equilibrium may not exist")


def solve_score_root(f, *, center = 0.0, nonsmooth = False, tol = 1e-11):
    lo, hi = _bracket(f, center=center)
    if lo == hi:
        return lo
    if nonsmooth:
        return _monotone_crossing(f, lo, hi, tol=tol)
    return float(brentq(f, lo, hi, xtol=tol, rtol=max(4 * np.finfo(float).eps, tol), maxiter=200))


def _fit_quantile_direct(model, idx):
    if model.reg <= 0.0:
        raise ValueError("direct quantile solver requires positive ridge regularization")
    x = model.x if idx is None else model.x[idx]
    y = model.y if idx is None else model.y[idx]
    o = model.offset if idx is None else model.offset[idx]
    nz = x != 0.0
    x = x[nz]
    y = y[nz]
    o = o[nz]
    if x.size == 0:
        return 0.0
    b = (y - o) / x
    initial = np.where(x > 0.0, -model.tau * x, (1.0 - model.tau) * x)
    c = float(np.sum(initial))
    order = np.argsort(b, kind="mergesort")
    b = b[order]
    jumps = np.abs(x[order])
    j = 0
    n = b.size
    while j < n:
        bj = float(b[j])
        candidate = -c / model.reg
        if candidate <= bj:
            return float(candidate)
        h = j + 1
        while h < n and b[h] == b[j]:
            h += 1
        c += float(np.sum(jumps[j:h]))
        if model.reg * bj + c >= 0.0:
            return bj
        j = h
    return float(-c / model.reg)


def fit_model(model, deleted = None, center = 0.0, tol = 1e-11):
    if deleted is None or len(deleted) == 0:
        idx = None
    else:
        mask = np.ones(model.n, dtype=bool)
        mask[np.asarray(deleted, dtype=int)] = False
        idx = np.flatnonzero(mask).astype(np.int64)

    if model.kind == "quantile" and model.reg > 0.0:
        return _fit_quantile_direct(model, idx)

    def f(theta):
        return model.reg * theta + float(np.sum(model.score(theta, idx)))

    return solve_score_root(f, center=center, nonsmooth=model.nonsmooth, tol=tol)


def _select_indices(values, k, largest, deterministic = True):
    n = values.size
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    if deterministic or n < 10_000:
        if largest:
            order = np.lexsort((np.arange(n), -values))
        else:
            order = np.lexsort((np.arange(n), values))
        return order[:k].astype(np.int64)
    if largest:
        return np.argpartition(values, n - k)[n - k :].astype(np.int64)
    return np.argpartition(values, k - 1)[:k].astype(np.int64)


OSIFResult = make_dataclass(
    "OSIFResult",
    [
        "direction",
        "k",
        "theta",
        "deleted",
        "curvature",
        "margin",
        "boundary_score",
        "residual",
    ],
    module=__name__,
)


def osif(model, k, direction, *, center = None,
         tol = 1e-11, deterministic_set = True):
    if not 0 <= k < model.n:
        raise ValueError("k must satisfy 0 <= k < n")
    if center is None:
        center = fit_model(model, tol=tol)

    largest = direction == "max"


    if model.kind == "logistic" and model.reg == 0.0:
        if direction == "max":
            limit_scores = np.where(model.x > 0.0,
                                    model.x * (1.0 - model.y),
                                    -model.x * model.y)
            deleted_lim = _select_indices(limit_scores, k, largest=True, deterministic=False)
            endpoint = float(np.sum(limit_scores) - np.sum(limit_scores[deleted_lim]))
            if endpoint <= 1e-14 * (1.0 + float(np.sum(np.abs(limit_scores)))):
                raise RuntimeError("finite equilibrium does not exist: +infinity logistic separation")
        else:
            limit_scores = np.where(model.x > 0.0,
                                    -model.x * model.y,
                                    model.x * (1.0 - model.y))
            deleted_lim = _select_indices(limit_scores, k, largest=False, deterministic=False)
            endpoint = float(np.sum(limit_scores) - np.sum(limit_scores[deleted_lim]))
            if endpoint >= -1e-14 * (1.0 + float(np.sum(np.abs(limit_scores)))):
                raise RuntimeError("finite equilibrium does not exist: -infinity logistic separation")

    def envelope(theta):
        s = model.score(theta)
        deleted = _select_indices(s, k, largest=largest, deterministic=False)
        return model.reg * theta + float(np.sum(s) - np.sum(s[deleted]))

    theta = solve_score_root(envelope, center=center, nonsmooth=model.nonsmooth, tol=tol)
    scores = model.score(theta)
    deleted = _select_indices(scores, k, largest=largest, deterministic=deterministic_set)


    if model.kind == "quantile" and k > 0:
        nz = np.abs(model.x) > 1e-15
        bps = (model.y[nz] - model.offset[nz]) / model.x[nz]
        distances = np.abs(bps - theta)
        scale = 1.0 + abs(theta)
        base_eps = max(100.0 * tol * scale, 1e-9 * scale)
        farther = distances[distances > 10.0 * base_eps]
        if farther.size:
            eps = min(base_eps, 0.25 * float(np.min(farther)))
        else:
            eps = base_eps
        eps = max(eps, 10.0 * np.finfo(float).eps * scale)
        candidates = []
        for th_side in (theta - eps, theta, theta + eps):
            ss = model.score(th_side)
            cand = np.sort(_select_indices(ss, k, largest=largest, deterministic=True))
            val = fit_model(model, cand, center=theta, tol=tol)
            candidates.append((val, cand, ss))
        if direction == "max":
            val, deleted, scores = max(candidates, key=lambda z: z[0])
        else:
            val, deleted, scores = min(candidates, key=lambda z: z[0])
        theta = float(val)

        side_theta = theta - eps if direction == "max" else theta + eps
        scores = model.score(side_theta)

    keep = np.ones(model.n, dtype=bool)
    keep[deleted] = False
    curvature = model.reg + float(np.sum(model.curvature(theta)[keep]))

    if k == 0:
        margin = np.inf
        boundary = np.nan
    else:
        ordered = np.sort(scores)
        if direction == "max":

            boundary = float(ordered[model.n - k])
            margin = float(ordered[model.n - k] - ordered[model.n - k - 1]) if model.n - k - 1 >= 0 else np.inf
        else:

            boundary = float(ordered[k - 1])
            margin = float(ordered[k] - ordered[k - 1]) if k < model.n else np.inf

    residual = float(model.reg * theta + np.sum(scores[keep]))
    return OSIFResult(direction, k, theta, np.sort(deleted), curvature, margin, boundary, residual)


def exhaustive(model, k, *, center = None, tol = 1e-11):
    if center is None:
        center = fit_model(model, tol=tol)
    values = []
    sets = []
    for comb in combinations(range(model.n), k):
        values.append(fit_model(model, comb, center=center, tol=tol))
        sets.append(comb)
    arr = np.asarray(values)
    imax = int(np.argmax(arr))
    imin = int(np.argmin(arr))
    return {
        "max_theta": float(arr[imax]),
        "max_set": np.asarray(sets[imax], dtype=np.int64),
        "min_theta": float(arr[imin]),
        "min_set": np.asarray(sets[imin], dtype=np.int64),
        "values": arr,
        "sets": sets,
    }


def static_if_set(model, theta0, k, direction):
    s = model.score(theta0)
    return np.sort(_select_indices(s, k, largest=(direction == "max"), deterministic=True))


def newton_singleton_set(model, theta0, k, direction):
    s = model.score(theta0)
    c = model.curvature(theta0)
    full_curv = model.reg + float(np.sum(c))
    denom = full_curv - c
    approx = np.full(model.n, theta0)
    good = denom > 1e-14
    approx[good] = theta0 + s[good] / denom[good]
    approx[~good] = np.sign(s[~good]) * np.inf
    return np.sort(_select_indices(approx, k, largest=(direction == "max"), deterministic=True))


def singleton_refit_set(model, theta0, k, direction, tol = 1e-11):
    vals = np.asarray([fit_model(model, [i], center=theta0, tol=tol) for i in range(model.n)])
    return np.sort(_select_indices(vals, k, largest=(direction == "max"), deterministic=True))


def exact_greedy_set(model, theta0, k, direction, tol = 1e-11):
    deleted = []
    theta = theta0
    available = set(range(model.n))
    for _ in range(k):
        best_i = None
        best_val = -np.inf if direction == "max" else np.inf
        for i in sorted(available):
            cand = deleted + [i]
            val = fit_model(model, cand, center=theta, tol=tol)
            if (direction == "max" and val > best_val) or (direction == "min" and val < best_val):
                best_val = val
                best_i = i
        assert best_i is not None
        deleted.append(best_i)
        available.remove(best_i)
        theta = best_val
    return np.sort(np.asarray(deleted, dtype=np.int64))


def adaptive_score_greedy_path(model, K, direction, tol = 1e-10):
    if K >= model.n:
        raise ValueError("K must be < n")
    deleted = []
    alive = np.ones(model.n, dtype=bool)
    theta = fit_model(model, tol=tol)
    sets = []
    vals = np.empty(K, dtype=float)
    for j in range(K):
        s = model.score(theta)
        idx_alive = np.flatnonzero(alive)
        cand_scores = s[idx_alive]
        if direction == "max":
            local = int(np.argmax(cand_scores))
        else:
            local = int(np.argmin(cand_scores))
        chosen = int(idx_alive[local])
        alive[chosen] = False
        deleted.append(chosen)
        theta = fit_model(model, deleted, center=theta, tol=tol)
        sets.append(np.sort(np.asarray(deleted, dtype=np.int64)))
        vals[j] = theta
    return sets, vals


def directional_regret(theta_star, theta_candidate, theta0, direction):
    denom = abs(theta_star - theta0) + 1e-12
    if direction == "max":
        return max(0.0, (theta_star - theta_candidate) / denom)
    return max(0.0, (theta_candidate - theta_star) / denom)


def jaccard(a, b):
    aa, bb = set(map(int, a)), set(map(int, b))
    if not aa and not bb:
        return 1.0
    return len(aa & bb) / len(aa | bb)


def dinkelbach_ols(x, y, k, direction,
                   tol = 1e-13, max_iter = 1000):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    total = float(np.dot(x, x))
    beta = float(np.dot(x, y) / total)
    resid = y - x * beta
    w = x * resid
    c = x * x
    sign = 1.0 if direction == "min" else -1.0
    num = sign * w

    denom_single = total - c
    valid = denom_single > 0
    lam = float(np.max(np.where(valid, num / denom_single, -np.inf)))
    last = None
    for it in range(1, max_iter + 1):
        scores = num + lam * c
        S = _select_indices(scores, k, largest=True, deterministic=True)
        den = total - float(np.sum(c[S]))
        if den <= 0:
            raise RuntimeError("non-positive retained OLS curvature")
        new_lam = float(np.sum(num[S]) / den)
        if last is not None and np.array_equal(np.sort(S), np.sort(last)):
            lam = new_lam
            break
        if abs(new_lam - lam) <= tol * (1 + abs(lam)):
            lam = new_lam
            break
        last = S.copy()
        lam = new_lam
    theta = beta - sign * lam
    return {"theta": theta, "deleted": np.sort(S), "iterations": it, "beta": beta, "lambda": lam}
