import json
import math
import subprocess
import sys
from pathlib import Path

from experiments.verification.endpoint_budget import endpoint_budget
from experiments.verification.envelope_protocol import focused_checks


class Exp_Verification:
    def __init__(self, args):
        self.args = args
        self.root = Path(__file__).resolve().parents[1]
        self.reference = self.root / "results" / "reference"
        self.output = Path(args.output_path).resolve() / args.task_name
        if self.output.is_relative_to(self.reference.resolve()):
            raise ValueError("Choose an output directory outside results/reference")

    def write_json(self, name, value):
        (self.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    def program(self, name, *args):
        path = self.root / "experiments" / "verification" / name
        subprocess.run([sys.executable, str(path), *map(str, args)], cwd=self.root, check=True)

    def verify(self):
        from experiments.verification.recompute_conditional_se_fixed import recompute

        envelope = focused_checks()
        reference = json.loads((self.reference / "envelope_protocol_checks.json").read_text())
        if envelope["cases"] != reference["cases"] or not envelope["all_checks_passed"]:
            raise ValueError("Envelope checks differ from the reference")
        self.write_json("envelope_protocol_checks.json", envelope)
        fixed = recompute(self.reference, self.output / "conditional_se_rechecked.csv")
        budget = endpoint_budget(self.reference)
        self.write_json("endpoint_budget.json", budget)
        summary = {
            "envelope_cases": len(envelope["cases"]),
            "conditional_estimates": fixed,
            "archived_profile_runs": len(budget["runs"]),
            "median_upper_solve_seconds": budget["median_upper_solve_seconds"],
            "median_combined_seconds": budget["median_combined_seconds"],
        }
        self.write_json("verification.json", summary)
        print(json.dumps(summary, indent=2))

    def flow(self):
        self.program("flow_small_alpha_check.py", "--code-root", self.root,
                     "--fixed-inputs", self.reference / "flow_fixed_arrays.npz", "--output-dir", self.output)
        filename = "flow_small_alpha_summary.json"
        computed = json.loads((self.output / filename).read_text())
        expected = json.loads((self.reference / filename).read_text())
        if any(not math.isclose(computed[k], v, rel_tol=1e-6, abs_tol=1e-8) for k, v in expected.items()):
            raise ValueError("Fixed-input flow summary differs from the reference")

    def conditional_se(self):
        self.program("conditional_standard_errors.py", "--code-root", self.root,
                     "--data-root", self.args.data_root, "--cache-root", self.output / "nuisance",
                     "--out", self.output)

    def profile(self):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("The fresh-process RSS profile requires Linux")
        self.program("profile_logistic_fresh.py", "--code-root", self.root, "--out", self.output,
                     "--n", self.args.max_n, "--repetitions", self.args.repetitions)

    def run(self):
        tasks = {"verify": self.verify, "flow": self.flow, "conditional_se": self.conditional_se,
                 "profile": self.profile}
        self.output.mkdir(parents=True, exist_ok=True)
        tasks[self.args.task_name]()
