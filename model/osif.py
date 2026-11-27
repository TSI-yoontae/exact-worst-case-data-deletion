from dataclasses import make_dataclass
from itertools import combinations
from math import comb
from time import perf_counter
import warnings

import numpy as np
from scipy.special import expit


class ScalarMEstimator:
    ridge = 0.0
    delta = 1.345
    tau = 0.5
    name = ""

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float).reshape(-1)
        y = np.asarray(self.y, dtype=float).reshape(-1)
        offset = np.asarray(self.offset, dtype=float)
        if offset.ndim == 0:
            offset = np.full_like(x, float(offset))
        else:
            offset = offset.reshape(-1)
        if not (len(x) == len(y) == len(offset)):
            raise ValueError("x, y, and offset must have equal lengths")
        if len(x) < 2:
            raise ValueError("at least two observations are required")
        if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(offset).all()):
            raise ValueError("x, y, and offset must be finite")
        if self.ridge < 0:
            raise ValueError("ridge must be nonnegative")
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        if not (0 < self.tau < 1):
            raise ValueError("tau must lie in (0, 1)")
        if self.kind == "logistic" and not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("logistic y values must be 0/1")
        if self.kind == "poisson" and (y < 0).any():
            raise ValueError("poisson y values must be nonnegative")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "offset", offset)

    @property
    def n(self):
        return len(self.x)

    @property
    def smooth(self):
        return self.kind != "quantile"

    def score(self, theta):
        eta = self.offset + self.x * theta
        if self.kind == "ols":
            return self.x * (eta - self.y)
        if self.kind == "logistic":
            return self.x * (expit(eta) - self.y)
        if self.kind == "poisson":
            mu = np.exp(np.clip(eta, -50.0, 50.0))
            return self.x * (mu - self.y)
        residual_signed = eta - self.y
        if self.kind == "huber":
            return self.x * np.clip(residual_signed, -self.delta, self.delta)
        if self.kind == "pseudo_huber":
            z = residual_signed / self.delta
            return self.x * residual_signed / np.sqrt(1.0 + z * z)
        if self.kind == "quantile":


            out = np.empty_like(eta)
            below = eta < self.y
            above = eta > self.y
            equal = ~(below | above)
            out[below] = -self.tau * self.x[below]
            out[above] = (1.0 - self.tau) * self.x[above]
            out[equal] = (0.5 - self.tau) * self.x[equal]
            return out
        raise AssertionError(f"unknown kind {self.kind}")

    def score_side(self, theta, side = "mid"):
        if self.kind != "quantile" or side == "mid":
            return self.score(theta)
        eta = self.offset + self.x * theta
        below = eta < self.y
        above = eta > self.y
        equal = ~(below | above)
        out = np.empty_like(eta)
        out[below] = -self.tau * self.x[below]
        out[above] = (1.0 - self.tau) * self.x[above]
        if side == "left":
            out[equal] = np.minimum(-self.tau * self.x[equal], (1.0 - self.tau) * self.x[equal])
        elif side == "right":
            out[equal] = np.maximum(-self.tau * self.x[equal], (1.0 - self.tau) * self.x[equal])
        else:
            raise ValueError(side)
        return out

    def curvature(self, theta):
        eta = self.offset + self.x * theta
        if self.kind == "ols":
            return self.x * self.x
        if self.kind == "logistic":
            p = expit(eta)
            return self.x * self.x * p * (1.0 - p)
        if self.kind == "poisson":
            mu = np.exp(np.clip(eta, -50.0, 50.0))
            return self.x * self.x * mu
        residual_signed = eta - self.y
        if self.kind == "huber":
            return self.x * self.x * (np.abs(residual_signed) < self.delta)
        if self.kind == "pseudo_huber":
            z = residual_signed / self.delta
            return self.x * self.x / np.power(1.0 + z * z, 1.5)
        if self.kind == "quantile":
            return np.zeros_like(self.x)
        raise AssertionError(f"unknown kind {self.kind}")

    def reg_score(self, theta):
        return self.ridge * theta

    def reg_curvature(self, theta):
        return self.ridge

    def objective(self, theta, retained = None):
        idx = slice(None) if retained is None else retained
        x = self.x[idx]
        y = self.y[idx]
        eta = self.offset[idx] + x * theta
        if self.kind == "ols":
            loss = 0.5 * np.square(y - eta)
        elif self.kind == "logistic":
            loss = np.logaddexp(0.0, eta) - y * eta
        elif self.kind == "poisson":
            loss = np.exp(np.clip(eta, -50.0, 50.0)) - y * eta
        elif self.kind == "huber":
            r = y - eta
            a = np.abs(r)
            loss = np.where(a <= self.delta, 0.5 * r * r, self.delta * (a - 0.5 * self.delta))
        elif self.kind == "pseudo_huber":
            r = y - eta
            loss = self.delta * self.delta * (np.sqrt(1.0 + np.square(r / self.delta)) - 1.0)
        elif self.kind == "quantile":
            r = y - eta
            loss = np.where(r >= 0, self.tau * r, (self.tau - 1.0) * r)
        else:
            raise AssertionError
        return float(loss.sum() + 0.5 * self.ridge * theta * theta)


ScalarMEstimator = make_dataclass(
    "ScalarMEstimator",
    [
        "x",
        "y",
        "offset",
        "kind",
        "ridge",
        "delta",
        "tau",
        "name",
    ],
    namespace={
        key: value
        for key, value in vars(ScalarMEstimator).items()
        if key not in {"__dict__", "__weakref__"}
    },
    frozen=True,
    module=__name__,
)


RootResult = make_dataclass(
    "RootResult",
    [
        "theta",
        "converged",
        "finite",
        "iterations",
        "lo",
        "hi",
        "score_value",
        "curvature",
        "status",
    ],
    module=__name__,
)


ExtremeResult = make_dataclass(
    "ExtremeResult",
    [
        "k",
        "direction",
        "deleted",
        "retained",
        "margin",
        "boundary_score",
        "runtime_s",
    ],
    bases=(RootResult,),
    module=__name__,
)


CandidateResult = make_dataclass(
    "CandidateResult",
    [
        "method",
        "direction",
        "k",
        "deleted",
        "theta",
        "runtime_s",
        "status",
    ],
    namespace={
        "status": 'ok',
    },
    module=__name__,
)


def _subset_sum_score_curvature(
    model,
    theta,
    retained,
    side = "mid",
):
    s = model.score_side(theta, side)
    h = model.curvature(theta)
    if retained is not None:
        s = s[retained]
        h = h[retained]
    return model.reg_score(theta) + float(s.sum()), model.reg_curvature(theta) + float(h.sum())


def _bracket_monotone(
    eval_fn,
    theta0,
    initial_step = 1.0,
    max_abs = 1e8,
    max_expand = 100,
):
    f0, _ = eval_fn(theta0)
    if not np.isfinite(f0):
        raise FloatingPointError(f"non-finite estimating score at initial theta={theta0}")
    if f0 == 0.0:
        return theta0, theta0, f0, f0, "exact-initial"
    step = max(float(initial_step), 1e-8 * (1.0 + abs(theta0)))
    if f0 < 0:
        lo, flo = theta0, f0
        hi = theta0 + step
        for _ in range(max_expand):
            if abs(hi) > max_abs:
                return lo, hi, flo, np.nan, "no-upper-bracket"
            fhi, _ = eval_fn(hi)
            if np.isfinite(fhi) and fhi >= 0:
                return lo, hi, flo, fhi, "bracketed"
            hi = theta0 + 2.0 * (hi - theta0)
        return lo, hi, flo, np.nan, "no-upper-bracket"
    hi, fhi = theta0, f0
    lo = theta0 - step
    for _ in range(max_expand):
        if abs(lo) > max_abs:
            return lo, hi, np.nan, fhi, "no-lower-bracket"
        flo, _ = eval_fn(lo)
        if np.isfinite(flo) and flo <= 0:
            return lo, hi, flo, fhi, "bracketed"
        lo = theta0 - 2.0 * (theta0 - lo)
    return lo, hi, np.nan, fhi, "no-lower-bracket"


def solve_monotone_root(
    eval_fn,
    theta0 = 0.0,
    tol_theta = 1e-11,
    tol_score = 1e-10,
    max_iter = 200,
    smooth = True,
    initial_step = 1.0,
    max_abs = 1e8,
):
    lo, hi, flo, fhi, bracket_status = _bracket_monotone(
        eval_fn, theta0, initial_step=initial_step, max_abs=max_abs
    )
    if lo == hi:
        f, h = eval_fn(lo)
        return RootResult(lo, True, True, 0, lo, hi, f, h, bracket_status)
    if bracket_status != "bracketed":
        theta = np.inf if bracket_status == "no-upper-bracket" else -np.inf
        return RootResult(theta, False, False, 0, lo, hi, np.nan, 0.0, bracket_status)


    theta = 0.5 * (lo + hi)
    f, h = eval_fn(theta)
    for it in range(1, max_iter + 1):
        if f >= 0:
            hi, fhi = theta, f
        else:
            lo, flo = theta, f

        width = hi - lo
        scale = 1.0 + max(abs(lo), abs(hi))
        if width <= tol_theta * scale:
            theta_out = hi if not smooth else 0.5 * (lo + hi)
            f_out, h_out = eval_fn(theta_out)
            return RootResult(theta_out, True, True, it, lo, hi, f_out, h_out, "converged-width")
        if smooth and abs(f) <= tol_score:
            return RootResult(theta, True, True, it, lo, hi, f, h, "converged-score")

        if smooth and np.isfinite(h) and h > 0:
            candidate = theta - f / h

            buffer = 1e-12 * scale
            if not (lo + buffer < candidate < hi - buffer):
                candidate = 0.5 * (lo + hi)
        else:
            candidate = 0.5 * (lo + hi)
        theta = float(candidate)
        f, h = eval_fn(theta)
        if not np.isfinite(f):
            theta = 0.5 * (lo + hi)
            f, h = eval_fn(theta)

    theta_out = hi if not smooth else 0.5 * (lo + hi)
    f_out, h_out = eval_fn(theta_out)
    return RootResult(theta_out, False, True, max_iter, lo, hi, f_out, h_out, "max-iterations")


def solve_monotone_threshold(
    eval_fn,
    theta0 = 0.0,
    mode = "first_ge",
    tol_theta = 1e-11,
    max_iter = 250,
    initial_step = 1.0,
    max_abs = 1e8,
):
    f0, h0 = eval_fn(theta0)
    if not np.isfinite(f0):
        raise FloatingPointError("non-finite threshold function at initial value")
    step = max(float(initial_step), 1e-8 * (1.0 + abs(theta0)))

    if mode == "first_ge":
        if f0 >= 0:
            hi, fhi = theta0, f0
            lo = theta0 - step
            for _ in range(120):
                if abs(lo) > max_abs:
                    return RootResult(-np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-lower-bracket")
                flo, _ = eval_fn(lo)
                if flo < 0:
                    break
                lo = theta0 - 2.0 * (theta0 - lo)
            else:
                return RootResult(-np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-lower-bracket")
        else:
            lo, flo = theta0, f0
            hi = theta0 + step
            for _ in range(120):
                if abs(hi) > max_abs:
                    return RootResult(np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-upper-bracket")
                fhi, _ = eval_fn(hi)
                if fhi >= 0:
                    break
                hi = theta0 + 2.0 * (hi - theta0)
            else:
                return RootResult(np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-upper-bracket")
        for it in range(1, max_iter + 1):
            mid = 0.5 * (lo + hi)
            fm, _ = eval_fn(mid)
            if fm >= 0:
                hi = mid
            else:
                lo = mid
            if hi - lo <= tol_theta * (1.0 + max(abs(lo), abs(hi))):
                f, h = eval_fn(hi)
                return RootResult(hi, True, True, it, lo, hi, f, h, "converged-first-ge")
        f, h = eval_fn(hi)
        return RootResult(hi, False, True, max_iter, lo, hi, f, h, "max-iterations-first-ge")

    if mode == "last_le":
        if f0 <= 0:
            lo, flo = theta0, f0
            hi = theta0 + step
            for _ in range(120):
                if abs(hi) > max_abs:
                    return RootResult(np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-upper-bracket")
                fhi, _ = eval_fn(hi)
                if fhi > 0:
                    break
                hi = theta0 + 2.0 * (hi - theta0)
            else:
                return RootResult(np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-upper-bracket")
        else:
            hi, fhi = theta0, f0
            lo = theta0 - step
            for _ in range(120):
                if abs(lo) > max_abs:
                    return RootResult(-np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-lower-bracket")
                flo, _ = eval_fn(lo)
                if flo <= 0:
                    break
                lo = theta0 - 2.0 * (theta0 - lo)
            else:
                return RootResult(-np.inf, False, False, 0, lo, hi, np.nan, 0.0, "no-lower-bracket")
        for it in range(1, max_iter + 1):
            mid = 0.5 * (lo + hi)
            fm, _ = eval_fn(mid)
            if fm <= 0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= tol_theta * (1.0 + max(abs(lo), abs(hi))):
                f, h = eval_fn(lo)
                return RootResult(lo, True, True, it, lo, hi, f, h, "converged-last-le")
        f, h = eval_fn(lo)
        return RootResult(lo, False, True, max_iter, lo, hi, f, h, "max-iterations-last-le")
    raise ValueError(mode)


def _logistic_tail_magnitudes(model):
    x=model.x; y=model.y
    plus=np.where((x>0)&(y==0),x,np.where((x<0)&(y==1),-x,0.0))
    minus=np.where((x>0)&(y==1),x,np.where((x<0)&(y==0),-x,0.0))
    return plus.astype(float),minus.astype(float)


def fit_scalar(
    model,
    retained = None,
    theta0 = 0.0,
    **kwargs,
):
    idx = None if retained is None else np.asarray(retained, dtype=np.int64)

    if model.kind == "logistic" and model.ridge == 0:
        plus, minus = _logistic_tail_magnitudes(model)
        use = np.arange(model.n) if idx is None else idx
        plus_sum=float(plus[use].sum()); minus_sum=float(minus[use].sum())
        tail_tol=1e-14*max(1.0,float(np.abs(model.x[use]).sum()))
        if plus_sum <= tail_tol:
            return RootResult(np.inf,False,False,0,0.0,np.inf,np.nan,0.0,'positive-separation')
        if minus_sum <= tail_tol:
            return RootResult(-np.inf,False,False,0,-np.inf,0.0,np.nan,0.0,'negative-separation')

    if model.kind == "quantile":
        def fn_right(theta):
            return _subset_sum_score_curvature(model, theta, idx, side="right")
        allowed = {k: v for k, v in kwargs.items() if k in {"tol_theta", "max_iter", "initial_step", "max_abs"}}
        return solve_monotone_threshold(fn_right, theta0=theta0, mode="first_ge", **allowed)

    def fn(theta):
        return _subset_sum_score_curvature(model, theta, idx, side="mid")

    return solve_monotone_root(fn, theta0=theta0, smooth=True, **kwargs)


def _active_indices(scores, k, direction):
    n = len(scores)
    if not (0 <= k < n):
        raise ValueError(f"k must satisfy 0 <= k < n, got k={k}, n={n}")
    if k == 0:
        retained = np.arange(n, dtype=np.int64)
        return np.empty(0, dtype=np.int64), retained
    if direction == "max":

        retained = np.argpartition(scores, n - k - 1)[: n - k]
        mask = np.ones(n, dtype=bool)
        mask[retained] = False
        deleted = np.flatnonzero(mask)
    elif direction == "min":

        deleted = np.argpartition(scores, k - 1)[:k]
        mask = np.ones(n, dtype=bool)
        mask[deleted] = False
        retained = np.flatnonzero(mask)
    else:
        raise ValueError(direction)
    return np.sort(deleted.astype(np.int64)), np.sort(retained.astype(np.int64))


def _envelope_eval(
    model,
    theta,
    k,
    direction,
    side = "mid",
):
    scores = model.score_side(theta, side)
    deleted, retained = _active_indices(scores, k, direction)
    curv = model.curvature(theta)
    f = model.reg_score(theta) + float(scores[retained].sum())
    h = model.reg_curvature(theta) + float(curv[retained].sum())
    return f, h, deleted, retained


def osif_extreme(
    model,
    k,
    direction,
    theta0 = None,
    **kwargs,
):
    start = perf_counter()
    if model.kind == "logistic" and model.ridge == 0 and k > 0:
        plus, minus = _logistic_tail_magnitudes(model)
        tail = plus if direction == "max" else minus
        deleted = np.argpartition(tail, model.n-k)[-k:]
        deleted = np.sort(deleted.astype(np.int64))
        mask=np.ones(model.n,dtype=bool);mask[deleted]=False;retained=np.flatnonzero(mask)
        tail_tol=1e-14*max(1.0,float(np.abs(model.x).sum()))
        if float(tail[retained].sum()) <= tail_tol:
            theta=np.inf if direction=="max" else -np.inf
            return ExtremeResult(theta=theta,converged=False,finite=False,iterations=0,
                lo=-np.inf if direction=="min" else 0.0,hi=np.inf if direction=="max" else 0.0,
                score_value=np.nan,curvature=0.0,status='loss-of-equilibrium-separation',
                k=k,direction=direction,deleted=deleted,retained=retained,margin=np.nan,
                boundary_score=np.nan,runtime_s=perf_counter()-start)
    if theta0 is None:
        full = fit_scalar(model, theta0=0.0, **kwargs)
        theta0 = full.theta if full.finite else 0.0

    if model.kind == "quantile":
        side = "left" if direction == "max" else "right"
        mode = "last_le" if direction == "max" else "first_ge"
        def fn(theta):
            f, h, _, _ = _envelope_eval(model, theta, k, direction, side=side)
            return f, h
        allowed = {key: val for key, val in kwargs.items() if key in {"tol_theta", "max_iter", "initial_step", "max_abs"}}
        root = solve_monotone_threshold(fn, theta0=float(theta0), mode=mode, **allowed)
    else:
        side = "mid"
        def fn(theta):
            f, h, _, _ = _envelope_eval(model, theta, k, direction, side=side)
            return f, h
        root = solve_monotone_root(fn, theta0=float(theta0), smooth=True, **kwargs)

    if root.finite:
        scores = model.score_side(root.theta, side)
        deleted, retained = _active_indices(scores, k, direction)
        refit = fit_scalar(model, retained=retained, theta0=root.theta, **kwargs)
        theta = refit.theta if refit.finite else root.theta

        f, h, deleted2, retained2 = _envelope_eval(model, theta, k, direction, side=side)
        if model.kind != "quantile" or np.array_equal(deleted, deleted2):
            deleted, retained = deleted2, retained2
        scores_final = model.score_side(theta, side)
        sorted_scores = np.sort(scores_final)
        if k == 0:
            margin = np.inf
            boundary = np.nan
        elif direction == "max":
            margin = float(sorted_scores[-k] - sorted_scores[-k - 1])
            boundary = float(sorted_scores[-k])
        else:
            margin = float(sorted_scores[k] - sorted_scores[k - 1])
            boundary = float(sorted_scores[k - 1])
        runtime = perf_counter() - start
        return ExtremeResult(
            theta=float(theta), converged=root.converged and refit.converged,
            finite=True, iterations=root.iterations + refit.iterations,
            lo=root.lo, hi=root.hi, score_value=float(f), curvature=float(h),
            status=f"{root.status};refit={refit.status}", k=k, direction=direction,
            deleted=np.sort(deleted), retained=np.sort(retained), margin=margin,
            boundary_score=boundary, runtime_s=runtime,
        )

    runtime = perf_counter() - start
    return ExtremeResult(
        theta=root.theta, converged=False, finite=False, iterations=root.iterations,
        lo=root.lo, hi=root.hi, score_value=np.nan, curvature=0.0,
        status=root.status, k=k, direction=direction,
        deleted=np.empty(0, dtype=np.int64), retained=np.empty(0, dtype=np.int64),
        margin=np.nan, boundary_score=np.nan, runtime_s=runtime,
    )


def dinkelbach_ols(
    model,
    k,
    direction,
    tol = 1e-13,
    max_iter = 1000,
):
    if model.kind != "ols" or model.ridge != 0:
        raise ValueError("Dinkelbach reference requires unregularized OLS")
    start = perf_counter()
    full = fit_scalar(model)
    theta_hat = full.theta
    x = model.x
    residual = model.y - (model.offset + x * theta_hat)
    w = x * residual
    c = x * x
    total = float(c.sum())
    sign = 1.0 if direction == "min" else -1.0


    num = sign * w
    denom_single = total - c
    valid = denom_single > 0
    lam = float(np.max(np.where(valid, num / denom_single, -np.inf)))
    prev = None
    deleted = np.empty(0, dtype=np.int64)
    for _ in range(max_iter):
        scores = num + lam * c
        deleted = np.argpartition(scores, len(scores) - k)[-k:]
        deleted = np.sort(deleted.astype(np.int64))
        den = total - float(c[deleted].sum())
        if den <= 0:
            return CandidateResult("dinkelbach", direction, k, deleted, np.nan,
                                   perf_counter() - start, "nonpositive-denominator")
        new_lam = float(num[deleted].sum() / den)
        if prev is not None and np.array_equal(prev, deleted):
            lam = new_lam
            break
        if abs(new_lam - lam) <= tol * (1 + abs(lam)):
            lam = new_lam
            break
        prev = deleted.copy()
        lam = new_lam
    theta = theta_hat - sign * lam
    return CandidateResult("dinkelbach", direction, k, deleted, float(theta), perf_counter() - start)


def evaluate_deleted_set(
    model,
    deleted,
    theta0 = None,
    **kwargs,
):
    deleted_arr = np.unique(np.asarray(deleted, dtype=np.int64))
    mask = np.ones(model.n, dtype=bool)
    mask[deleted_arr] = False
    retained = np.flatnonzero(mask)
    if theta0 is None:
        theta0 = fit_scalar(model, **kwargs).theta
    return fit_scalar(model, retained=retained, theta0=float(theta0), **kwargs)


def exhaustive_extreme(
    model,
    k,
    direction,
    max_combinations = 2_000_000,
    **kwargs,
):
    total = comb(model.n, k)
    if total > max_combinations:
        raise ValueError(f"enumeration requires {total:,} subsets > limit {max_combinations:,}")
    start = perf_counter()
    full = fit_scalar(model, **kwargs)
    best_theta = -np.inf if direction == "max" else np.inf
    best_set = None
    indices = np.arange(model.n, dtype=np.int64)
    for subset in combinations(range(model.n), k):
        mask = np.ones(model.n, dtype=bool)
        mask[list(subset)] = False
        root = fit_scalar(model, retained=indices[mask], theta0=full.theta, **kwargs)
        val = root.theta
        if not root.finite:
            if direction == "max" and val == np.inf:
                best_theta, best_set = val, subset
                break
            if direction == "min" and val == -np.inf:
                best_theta, best_set = val, subset
                break
            continue
        if (direction == "max" and val > best_theta) or (direction == "min" and val < best_theta):
            best_theta, best_set = val, subset
    if best_set is None:
        raise RuntimeError("no feasible subset found")
    return CandidateResult("enumeration", direction, k, np.asarray(best_set, dtype=np.int64),
                           float(best_theta), perf_counter() - start)


def static_score_baseline(
    model,
    k,
    direction,
    exact_singletons = False,
    **kwargs,
):
    start = perf_counter()
    full = fit_scalar(model, **kwargs)
    if exact_singletons:
        effects = np.empty(model.n)
        for i in range(model.n):
            root = evaluate_deleted_set(model, [i], theta0=full.theta, **kwargs)
            effects[i] = root.theta
        if direction == "max":
            deleted = np.argpartition(effects, model.n - k)[-k:]
        else:
            deleted = np.argpartition(effects, k - 1)[:k]
        method = "exact-singleton-ranking"
    else:
        scores = model.score(full.theta)
        if direction == "max":
            deleted = np.argpartition(scores, model.n - k)[-k:]
        else:
            deleted = np.argpartition(scores, k - 1)[:k]
        method = "static-score"
    deleted = np.sort(deleted.astype(np.int64))
    root = evaluate_deleted_set(model, deleted, theta0=full.theta, **kwargs)
    return CandidateResult(method, direction, k, deleted, root.theta,
                           perf_counter() - start, root.status)


def local_fractional_baseline(
    model,
    k,
    direction,
    tol = 1e-12,
    max_iter = 1000,
    **kwargs,
):
    start = perf_counter()
    full = fit_scalar(model, **kwargs)
    psi = model.score(full.theta)
    h = model.curvature(full.theta)
    total_h = model.reg_curvature(full.theta) + float(h.sum())
    num = psi if direction == "max" else -psi
    lam = 0.0
    deleted = np.empty(0, dtype=np.int64)
    prev = None
    for _ in range(max_iter):
        scores = num + lam * h
        deleted = np.argpartition(scores, model.n - k)[-k:]
        deleted = np.sort(deleted.astype(np.int64))
        den = total_h - float(h[deleted].sum())
        if den <= 0:
            break
        new_lam = float(num[deleted].sum() / den)
        if prev is not None and np.array_equal(prev, deleted):
            lam = new_lam
            break
        if abs(new_lam - lam) <= tol * (1 + abs(lam)):
            lam = new_lam
            break
        prev = deleted.copy()
        lam = new_lam
    root = evaluate_deleted_set(model, deleted, theta0=full.theta, **kwargs)
    return CandidateResult("local-fractional", direction, k, deleted, root.theta,
                           perf_counter() - start, root.status)


def adaptive_greedy_baseline(
    model,
    k,
    direction,
    **kwargs,
):
    start = perf_counter()
    retained = np.arange(model.n, dtype=np.int64)
    deleted = []
    current = fit_scalar(model, retained=retained, **kwargs)
    for _ in range(k):
        best_val = -np.inf if direction == "max" else np.inf
        best_pos = None

        for pos in range(len(retained)):
            trial = np.delete(retained, pos)
            root = fit_scalar(model, retained=trial, theta0=current.theta, **kwargs)
            val = root.theta
            better = (direction == "max" and val > best_val) or (direction == "min" and val < best_val)
            if better:
                best_val, best_pos = val, pos
        if best_pos is None:
            return CandidateResult("adaptive-greedy", direction, k,
                                   np.asarray(deleted, dtype=np.int64), current.theta,
                                   perf_counter() - start, "no-candidate")
        deleted.append(int(retained[best_pos]))
        retained = np.delete(retained, best_pos)
        current = fit_scalar(model, retained=retained, theta0=best_val, **kwargs)
    return CandidateResult("adaptive-greedy", direction, k,
                           np.sort(np.asarray(deleted, dtype=np.int64)), current.theta,
                           perf_counter() - start, current.status)


def directional_change(theta_full, theta_deleted, direction):
    return theta_deleted - theta_full if direction == "max" else theta_full - theta_deleted


def relative_regret(
    theta_full,
    theta_oracle,
    theta_candidate,
    direction,
    eps = 1e-12,
):
    best = directional_change(theta_full, theta_oracle, direction)
    got = directional_change(theta_full, theta_candidate, direction)
    return float(max(0.0, (best - got) / (abs(best) + eps)))


def jaccard(a, b):
    aa = set(np.asarray(a, dtype=int).tolist())
    bb = set(np.asarray(b, dtype=int).tolist())
    if not aa and not bb:
        return 1.0
    return len(aa & bb) / len(aa | bb)


def set_equal(a, b):
    return np.array_equal(np.sort(np.asarray(a, dtype=int)), np.sort(np.asarray(b, dtype=int)))


def _score_matrix(model, theta, side='mid'):
    th = np.asarray(theta, dtype=float).reshape(-1, 1)
    x = model.x.reshape(1, -1)
    y = model.y.reshape(1, -1)
    eta = model.offset.reshape(1, -1) + th * x
    if model.kind == 'ols':
        return x * (eta - y)
    if model.kind == 'logistic':
        return x * (expit(eta) - y)
    if model.kind == 'poisson':
        return x * (np.exp(np.clip(eta, -50.0, 50.0)) - y)
    rs = eta - y
    if model.kind == 'huber':
        return x * np.clip(rs, -model.delta, model.delta)
    if model.kind == 'pseudo_huber':
        z = rs / model.delta
        return x * rs / np.sqrt(1.0 + z*z)
    if model.kind == 'quantile':
        below = eta < y
        above = eta > y
        equal = ~(below | above)
        out = np.empty_like(eta)
        out[below] = np.broadcast_to(-model.tau*x, eta.shape)[below]
        out[above] = np.broadcast_to((1.0-model.tau)*x, eta.shape)[above]
        if side == 'left':
            eqv = np.minimum(-model.tau*x, (1.0-model.tau)*x)
        elif side == 'right':
            eqv = np.maximum(-model.tau*x, (1.0-model.tau)*x)
        else:
            eqv = (0.5-model.tau)*x
        out[equal] = np.broadcast_to(eqv, eta.shape)[equal]
        return out
    raise AssertionError(model.kind)


def enumerate_subset_roots_vectorized(
    model,
    k,
    tol_theta = 1e-11,
    max_iter = 100,
    max_abs = 1e8,
):
    if not (0 <= k < model.n):
        raise ValueError('invalid k')
    subsets = np.asarray(list(combinations(range(model.n), k)), dtype=np.int64)
    m = len(subsets)
    retained = np.ones((m, model.n), dtype=bool)
    if k:
        retained[np.arange(m)[:, None], subsets] = False

    side = 'right' if model.kind == 'quantile' else 'mid'
    def values(theta_vec):
        scores = _score_matrix(model, theta_vec, side=side)
        return model.ridge * theta_vec + np.sum(scores * retained, axis=1)

    full = fit_scalar(model)
    center = full.theta if full.finite else 0.0
    step = 1.0 + abs(center) * 0.1
    lo = np.full(m, center - step, dtype=float)
    hi = np.full(m, center + step, dtype=float)
    flo = values(lo); fhi = values(hi)
    for _ in range(80):
        need = flo > 0
        if not need.any():
            break
        new = center - 2.0 * (center - lo[need])
        if np.max(np.abs(new)) > max_abs:
            raise RuntimeError('failed to lower-bracket all exhaustive roots')
        lo[need] = new
        flo[need] = values(lo[need]) if need.all() else _subset_values_selected(model, lo[need], retained[need], side)
    for _ in range(80):
        need = fhi < 0
        if not need.any():
            break
        new = center + 2.0 * (hi[need] - center)
        if np.max(np.abs(new)) > max_abs:
            raise RuntimeError('failed to upper-bracket all exhaustive roots')
        hi[need] = new
        fhi[need] = values(hi[need]) if need.all() else _subset_values_selected(model, hi[need], retained[need], side)
    if (flo > 0).any() or (fhi < 0).any():
        raise RuntimeError('invalid exhaustive root brackets')

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = values(mid)
        ge = fm >= 0
        hi[ge] = mid[ge]
        lo[~ge] = mid[~ge]
        if np.max(hi - lo) <= tol_theta * (1.0 + np.max(np.maximum(np.abs(lo), np.abs(hi)))):
            break
    roots = hi if model.kind == 'quantile' else 0.5 * (lo + hi)
    return subsets, roots


def _subset_values_selected(
    model,
    theta,
    retained,
    side,
):
    scores = _score_matrix(model, theta, side=side)
    return model.ridge * theta + np.sum(scores * retained, axis=1)


def exhaustive_extreme_vectorized(
    model,
    k,
    direction,
    **kwargs,
):
    start = perf_counter()
    subsets, roots = enumerate_subset_roots_vectorized(model, k, **kwargs)
    idx = int(np.argmax(roots) if direction == 'max' else np.argmin(roots))
    return CandidateResult('enumeration-vectorized', direction, k, subsets[idx], float(roots[idx]), perf_counter()-start)


def fit_retained_masks_vectorized(
    model,
    retained,
    theta0 = None,
    tol_theta = 1e-11,
    max_iter = 100,
    max_abs = 1e8,
):
    retained = np.asarray(retained, dtype=bool)
    if retained.ndim != 2 or retained.shape[1] != model.n:
        raise ValueError(f'retained must have shape (m,{model.n})')
    if np.any(retained.sum(axis=1) == 0):
        raise ValueError('each mask must retain at least one observation')
    m = retained.shape[0]
    side = 'right' if model.kind == 'quantile' else 'mid'
    if theta0 is None:
        full = fit_scalar(model)
        center = full.theta if full.finite else 0.0
    else:
        center = float(theta0)

    def values(theta_vec, masks = retained):
        return _subset_values_selected(model, np.asarray(theta_vec, dtype=float), masks, side)

    step = 1.0 + abs(center) * 0.1
    lo = np.full(m, center - step, dtype=float)
    hi = np.full(m, center + step, dtype=float)
    flo = values(lo); fhi = values(hi)
    for _ in range(100):
        need = flo > 0
        if not need.any():
            break
        lo_new = center - 2.0 * (center - lo[need])
        if np.max(np.abs(lo_new)) > max_abs:
            raise RuntimeError('failed lower bracket for vectorized masks')
        lo[need] = lo_new
        flo[need] = _subset_values_selected(model, lo[need], retained[need], side)
    for _ in range(100):
        need = fhi < 0
        if not need.any():
            break
        hi_new = center + 2.0 * (hi[need] - center)
        if np.max(np.abs(hi_new)) > max_abs:
            raise RuntimeError('failed upper bracket for vectorized masks')
        hi[need] = hi_new
        fhi[need] = _subset_values_selected(model, hi[need], retained[need], side)
    if (flo > 0).any() or (fhi < 0).any():
        raise RuntimeError('invalid vectorized mask root brackets')
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = values(mid)
        ge = fm >= 0
        hi[ge] = mid[ge]
        lo[~ge] = mid[~ge]
        if np.max(hi-lo) <= tol_theta * (1.0 + np.max(np.maximum(np.abs(lo),np.abs(hi)))):
            break
    return hi if model.kind == 'quantile' else 0.5*(lo+hi)


def static_score_baseline_fast(
    model,
    k,
    direction,
    exact_singletons = False,
    tol_theta = 1e-11,
    **kwargs,
):
    start=perf_counter()
    full=fit_scalar(model,tol_theta=tol_theta,**kwargs)
    if exact_singletons:
        masks=np.ones((model.n,model.n),dtype=bool)
        masks[np.arange(model.n),np.arange(model.n)]=False
        effects=fit_retained_masks_vectorized(model,masks,theta0=full.theta,tol_theta=tol_theta)
        deleted=np.argpartition(effects,model.n-k)[-k:] if direction=='max' else np.argpartition(effects,k-1)[:k]
        method='exact-singleton-ranking'
    else:
        scores=model.score(full.theta)
        deleted=np.argpartition(scores,model.n-k)[-k:] if direction=='max' else np.argpartition(scores,k-1)[:k]
        method='static-score'
    deleted=np.sort(deleted.astype(np.int64))
    root=evaluate_deleted_set(model,deleted,theta0=full.theta,tol_theta=tol_theta,**kwargs)
    return CandidateResult(method,direction,k,deleted,root.theta,perf_counter()-start,root.status)


def adaptive_greedy_baseline_fast(
    model,
    k,
    direction,
    tol_theta = 1e-11,
    **kwargs,
):
    start=perf_counter()
    current_mask=np.ones(model.n,dtype=bool)
    current=fit_scalar(model,tol_theta=tol_theta,**kwargs)
    deleted=[]
    for _ in range(k):
        candidates=np.flatnonzero(current_mask)
        masks=np.tile(current_mask,(len(candidates),1))
        masks[np.arange(len(candidates)),candidates]=False
        roots=fit_retained_masks_vectorized(model,masks,theta0=current.theta,tol_theta=tol_theta)
        pos=int(np.argmax(roots) if direction=='max' else np.argmin(roots))
        chosen=int(candidates[pos])
        deleted.append(chosen)
        current_mask[chosen]=False
        current=RootResult(float(roots[pos]),True,True,0,float(roots[pos]),float(roots[pos]),0.0,0.0,'vectorized-greedy')
    return CandidateResult('adaptive-greedy',direction,k,np.sort(np.asarray(deleted,dtype=np.int64)),
                           current.theta,perf_counter()-start,'ok')
