import csv
import hashlib
import json
import math
from statistics import median


def endpoint_budget(reference):
    path = reference / "logistic_profile_runs.csv"
    expected = json.loads((reference / "endpoint_budget.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["input_sha256"]:
        raise ValueError("Archived profile CSV differs from its recorded checksum")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected["runs"]) or not rows:
        raise ValueError("Unexpected number of archived profile runs")

    runs = []
    for row, recorded in zip(rows, expected["runs"]):
        if int(row["n"]) != expected["sample_size"] or int(row["k"]) != expected["deletion_count"]:
            raise ValueError("Unexpected dimensions in archived profile")
        stages = [float(row[key]) for key in ("generation_seconds", "full_fit_seconds", "solve_seconds")]
        run = {
            "run": int(row["rep"]),
            "generation_seconds": stages[0],
            "full_fit_seconds": stages[1],
            "solve_seconds": stages[2],
            "combined_seconds": sum(stages),
            "timed_envelope_evaluations": int(row["timed_envelope_evaluations"]),
        }
        if any(not math.isclose(value, recorded[key], rel_tol=1e-12, abs_tol=1e-12) for key, value in run.items()):
            raise ValueError(f"Archived stage timings differ for run {run['run']}")
        runs.append(run)

    medians = {
        "median_upper_solve_seconds": median(run["solve_seconds"] for run in runs),
        "median_combined_seconds": median(run["combined_seconds"] for run in runs),
    }
    if any(not math.isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-12) for key, value in medians.items()):
        raise ValueError("Recomputed medians differ from the reference")
    return {"input": path.name, "runs": runs, **medians}
