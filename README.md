# Exact Worst-Case Data Deletion as an Order-Statistic Equilibrium Problem in Scalar Nonlinear M-Estimation

**Yoontae Hwang**

*Communications in Nonlinear Science and Numerical Simulation*, vol. 167, article 111150 (2027). [Published paper](https://doi.org/10.1016/j.cnsns.2026.111150)

This repository contains the implementation and reproduction code for the paper. Given a budget of `k` observations to delete, OSIF computes the smallest and largest refitted scalar estimates and identifies deletion sets that attain them. It finds each endpoint by solving a one-dimensional equation or locating a crossing in an order-statistic score envelope.

## Quick start

From the repository root, set up a Python 3.12 environment and verify the bundled reference results.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --task_name verify
```

The verification recomputes envelope and logistic checks, conditional estimates and standard errors, and summaries of archived timing runs. It uses fixed inputs and writes `outputs/verify/verification.json`.

## Reproduce the experiments

```bash
bash scripts/full_reproduction/OSIF.sh
```

The full suite runs exactness checks, dynamics and stability analyses, real-data deletion experiments, and scalability benchmarks up to 10 million observations. It prepares the bundled data and writes tables and figures to `outputs/` by default.

To run a smaller scalability benchmark, use `python run.py --task_name scalability --max_n 10000`. For individual tasks and output options, run `python run.py --help`.

- [Data sources and preparation](dataset/README.md)
- [Fixed inputs and reference results](results/reference/README.md)
- [Estimator implementation](model/osif_core.py)

## Example

For an intercept-only least-squares fit, deleting one observation from `[1, 2, 3, 6]` gives a minimum fitted mean of 2 and a maximum of 11/3.

```python
import numpy as np

from model.osif_core import ScalarMModel, osif

y = np.array([1.0, 2.0, 3.0, 6.0])
model = ScalarMModel(np.ones_like(y), y, np.zeros_like(y), "ols")

for direction in ("min", "max"):
    result = osif(model, 1, direction)
    print(direction, result.theta, result.deleted.tolist())
```

The deleted row indices are zero-based. The minimum deletes row 3 and the maximum deletes row 0.

## Citation

```bibtex
@article{Hwang2027ExactWorstCaseDataDeletion,
  author  = {Hwang, Yoontae},
  title   = {Exact worst-case data deletion as an order-statistic equilibrium problem in scalar nonlinear {M}-Estimation},
  journal = {Communications in Nonlinear Science and Numerical Simulation},
  year    = {2027},
  volume  = {167},
  pages   = {111150},
  doi     = {10.1016/j.cnsns.2026.111150}
}
```

## License

The OSIF code is distributed under the MIT License. Data attributions are recorded in the [dataset documentation](dataset/README.md).
