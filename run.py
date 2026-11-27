import argparse
import random
from importlib import import_module
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "exactness": ("experiments.exp_exactness", "Exp_Exactness"),
    "dynamics": ("experiments.exp_dynamics", "Exp_Dynamics"),
    "real_data": ("experiments.exp_real_data", "Exp_Real_Data"),
    "scalability": ("experiments.exp_scalability", "Exp_Scalability"),
    "outputs": ("experiments.exp_outputs", "Exp_Outputs"),
    "analysis": ("experiments.exp_analysis", "Exp_Analysis"),
}
CHECKS = ("verify", "flow", "conditional_se", "profile")
RAW_DATA_TASKS = {"exactness", "dynamics", "real_data", "outputs", "analysis", "conditional_se", "all"}


def parse_args():
    parser = argparse.ArgumentParser(description="Scalar OSIF experiments and numerical checks")
    parser.add_argument("--task_name", choices=("prepare", *CHECKS, *EXPERIMENTS, "all"), required=True)
    parser.add_argument("--dataset_root", default="dataset", help="Directory for prepared data")
    parser.add_argument("--data_root", help="Use an existing extracted raw data directory")
    parser.add_argument("--output_path", default="outputs", help="Directory for generated results")
    parser.add_argument("--max_n", type=int, default=10_000_000, help="Maximum sample size for scalability or profile")
    parser.add_argument("--repetitions", type=int, default=3, help="Independent workers for the profile task")
    args = parser.parse_args()
    if args.max_n < 1 or args.repetitions < 1:
        parser.error("--max_n and --repetitions must be positive")
    if args.task_name == "scalability" and args.max_n < 10_000:
        parser.error("the scalability series starts at 10000 observations")
    if args.task_name == "all" and args.max_n < 10_000_000:
        parser.error("the complete suite validates the 10000000-row run; use --task_name scalability for a smaller series")
    args.output_path = str((ROOT / args.output_path).resolve())
    args.dataset_root = str((ROOT / args.dataset_root).resolve())
    if args.data_root:
        args.data_root = str((ROOT / args.data_root).resolve())
    return args


def main():
    args = parse_args()
    if args.task_name == "prepare" or (args.task_name in RAW_DATA_TASKS and args.data_root is None):
        from data_provider.data_factory import prepare

        args.data_root = str(prepare(args.dataset_root))
    if args.task_name == "prepare":
        print(args.data_root)
        return
    if args.data_root is None:
        args.data_root = str(Path(args.dataset_root) / "findingMIS-main" / "data")
    if args.task_name in RAW_DATA_TASKS and not Path(args.data_root).is_dir():
        raise SystemExit("No raw inputs in --data_root. Run --task_name prepare or supply an extracted data directory.")
    import numpy as np

    random.seed(20260730)
    np.random.seed(20260730)
    chosen = tuple(EXPERIMENTS) if args.task_name == "all" else (args.task_name,)
    for task in chosen:
        if task in CHECKS:
            module, name = "experiments.exp_verification", "Exp_Verification"
        else:
            module, name = EXPERIMENTS[task]
        experiment = getattr(import_module(module), name)
        print(f"Running {task}", flush=True)
        experiment(args).run()


if __name__ == "__main__":
    main()
