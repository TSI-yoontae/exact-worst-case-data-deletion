#!/usr/bin/env python3

from dataclasses import asdict, make_dataclass
import argparse
import json
import math
from pathlib import Path


EnvelopeResult = make_dataclass(
    "EnvelopeResult",
    [
        "status",
        "lower",
        "upper",
        "midpoint",
        "width",
        "left_value",
        "right_value",
        "residual",
        "residual_within_tolerance",
        "evals",
        "derivative_evals",
        "iterations",
    ],
    frozen=True,
    module=__name__,
)


def solve_envelope(
    envelope, *,
    derivative,
    theta0,
    h0,
    gamma,
    B,
    eta,
    epsilon_theta,
    epsilon_G,
):
    values = (theta0, h0, gamma, B, eta, epsilon_theta, epsilon_G)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Protocol parameters must be finite")
    if not (0 < h0 <= B and gamma > 1 and 0 < eta < 0.5
            and epsilon_theta > 0 and epsilon_G > 0):
        raise ValueError("Require 0<h0<=B, gamma>1, 0<eta<1/2 and positive tolerances")
    cap_lower, cap_upper = theta0-B, theta0+B
    if not all(math.isfinite(v) for v in (cap_lower, cap_upper, cap_upper-cap_lower)):
        raise ValueError("The search endpoints and search width must be representable")

    evals = derivative_evals = iterations = 0

    def evaluate(theta):
        nonlocal evals
        evals += 1
        return float(envelope(theta))

    def finish(status, lower, upper, f_lower, f_upper):
        width = upper-lower
        midpoint = lower+width/2
        residual = evaluate(midpoint)
        if not math.isfinite(residual):
            residual_out, diagnostic = None, None
            if status == "converged_width":
                status = "unresolved_nonfinite_score"
        else:
            residual_out = residual
            diagnostic = abs(residual) <= epsilon_G
        return EnvelopeResult(
            status, lower, upper, midpoint, width,
            f_lower if math.isfinite(f_lower) else None,
            f_upper if math.isfinite(f_upper) else None,
            residual_out, diagnostic, evals, derivative_evals, iterations,
        )

    h = h0
    while True:
        lower, upper = theta0-h, theta0+h
        f_lower, f_upper = evaluate(lower), evaluate(upper)
        if not (math.isfinite(f_lower) and math.isfinite(f_upper)):
            return finish("unresolved_nonfinite_score", lower, upper, f_lower, f_upper)
        if f_lower < 0 <= f_upper:
            break
        if h == B:
            return finish("unresolved_bracket_cap", lower, upper, f_lower, f_upper)
        next_h = min(gamma*h, B)
        if next_h <= h:
            return finish("unresolved_rounding", lower, upper, f_lower, f_upper)
        h = next_h

    while upper-lower > epsilon_theta:
        width = upper-lower
        midpoint = lower+width/2
        if not lower < midpoint < upper:
            return finish("unresolved_rounding", lower, upper, f_lower, f_upper)
        f_midpoint = evaluate(midpoint)
        if not math.isfinite(f_midpoint):
            return finish("unresolved_nonfinite_score", lower, upper, f_lower, f_upper)
        trial, f_trial = midpoint, f_midpoint
        if derivative is not None:
            derivative_evals += 1
            slope = float(derivative(midpoint))
            if math.isfinite(slope) and slope > 0:
                candidate = midpoint-f_midpoint/slope
                central_lower = lower+eta*width
                central_upper = upper-eta*width
                if (math.isfinite(candidate)
                        and central_lower <= candidate <= central_upper
                        and lower < candidate < upper):
                    trial = candidate
                    if trial != midpoint:
                        f_trial = evaluate(trial)
                        if not math.isfinite(f_trial):
                            return finish("unresolved_nonfinite_score", lower, upper, f_lower, f_upper)
        if f_trial < 0:
            lower, f_lower = trial, f_trial
        else:
            upper, f_upper = trial, f_trial
        iterations += 1
        if upper-lower >= width:
            return finish("unresolved_rounding", lower, upper, f_lower, f_upper)

    return finish("converged_width", lower, upper, f_lower, f_upper)


def classify_retained_logistic_root(
    x, y, offsets, *, ridge,
):
    x, y, offsets = tuple(x), tuple(y), tuple(offsets)
    if not (len(x) == len(y) == len(offsets)) or len(x) == 0:
        raise ValueError("Retained x, y and offsets must have the same nonzero length")
    if not all(math.isfinite(v) for seq in (x, y, offsets) for v in seq):
        raise ValueError("Predictors, responses and offsets must be finite")
    if any(v not in (0, 1) for v in y):
        raise ValueError("Responses must be binary")
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Ridge must be finite and nonnegative")
    positive_tail = any((a > 0 and b == 0) or (a < 0 and b == 1) for a, b in zip(x, y))
    negative_tail = any((a > 0 and b == 1) or (a < 0 and b == 0) for a, b in zip(x, y))
    if ridge > 0:
        status, root = "finite_unique", None
        reason = "Positive fixed ridge gives strict growth and opposite infinite tails"
    elif not positive_tail and not negative_tail:
        status, root = "degenerate_all_zero", "-infinity"
        reason = "All retained predictors are zero; every real parameter minimizes the constant objective"
    elif positive_tail and negative_tail:
        status, root = "finite_unique", None
        reason = "Nonzero observations contribute to both opposing score tails"
    elif negative_tail:
        status, root = "positive_infinite", "+infinity"
        reason = "Every nonzero observation is compatible with positive separation"
    else:
        status, root = "negative_infinite", "-infinity"
        reason = "Every nonzero observation is compatible with negative separation"
    return dict(status=status, generalized_root=root, reason=reason,
                retained_n=len(x), ridge=ridge,
                positive_tail_present=positive_tail, negative_tail_present=negative_tail)


def focused_checks():
    parameters = dict(theta0=0.0, h0=0.125, gamma=2.0, B=4.0,
                      eta=0.25, epsilon_theta=1e-12, epsilon_G=1e-10)
    flat = solve_envelope(
        lambda t: min(t+1, 0.0)+max(t-1, 0.0),
        derivative=lambda t: 1.0 if t < -1 or t > 1 else 0.0, **parameters,
    )
    assert flat.status == "converged_width" and flat.lower < -1 <= flat.upper
    assert flat.width <= parameters["epsilon_theta"] and flat.left_value < 0 <= flat.right_value

    jump = solve_envelope(lambda t: -1.0 if t < 0.3 else 1.0,
                          derivative=None, **parameters)
    assert jump.status == "converged_width" and jump.lower < 0.3 <= jump.upper
    assert jump.width <= parameters["epsilon_theta"] and not jump.residual_within_tolerance

    cap_parameters = dict(parameters, h0=1.0, B=1e8)
    capped = solve_envelope(lambda t: t-1e9, derivative=lambda t: 1.0, **cap_parameters)
    assert capped.status == "unresolved_bracket_cap" and capped.right_value < 0

    mixed = classify_retained_logistic_root([1.0, 1e-16], [1, 0], [0.0, 0.0], ridge=0.0)
    separated = classify_retained_logistic_root([1.0, 1e-16], [1, 1], [0.0, 0.0], ridge=0.0)
    assert mixed["status"] == "finite_unique"
    assert separated["status"] == "positive_infinite"

    rounding_parameters = dict(parameters, theta0=1e16, h0=2.0, B=2.0)
    rounded = solve_envelope(lambda t: t-1e16, derivative=None, **rounding_parameters)
    assert rounded.status == "unresolved_rounding" and rounded.width > parameters["epsilon_theta"]

    return dict(
        scope="Floating-point reference only; evaluated signs are not certified interval bounds. No historical experiment was changed or rerun.",
        parameters=parameters, cap_parameters=cap_parameters, rounding_parameters=rounding_parameters,
        cases={
            "flat_zero_interval_infimum_minus_one": asdict(flat),
            "discontinuous_jump_infimum_point_three": asdict(jump),
            "finite_root_beyond_search_cap": asdict(capped),
            "tiny_predictor_opposing_labels": mixed,
            "tiny_predictor_compatible_labels": separated,
            "precision_stagnation_below_requested_width": asdict(rounded),
        }, all_checks_passed=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Floating-point reference for the revised scalar envelope protocol.')
    parser.add_argument("--check-json", type=Path, required=True)
    args = parser.parse_args()
    report = focused_checks()
    args.check_json.parent.mkdir(parents=True, exist_ok=True)
    args.check_json.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"all_checks_passed": report["all_checks_passed"],
                      "statuses": {k: v["status"] for k, v in report["cases"].items()}}, indent=2))
