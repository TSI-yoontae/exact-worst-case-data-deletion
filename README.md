# Exact Worst-Case Data Deletion as an Order-Statistic Equilibrium Problem in Scalar Nonlinear M-Estimation

**Anonymous Authors**

Compute the smallest and largest fitted scalar coefficients attainable after deleting a specified number of observations. Experiments cover least squares, logistic and Poisson scores, robust losses, quantiles and structured deletion.

## Quick start

Use Python 3.12 and run these commands from the directory containing `run.py`:

```bash
python -m pip install -r requirements.txt
python run.py --task_name verify
```

The quick check uses the supplied fixed inputs. It checks six envelope and logistic cases, recomputes twelve conditional coefficients and standard errors, and derives the timing summaries from three recorded runs. The output is written to `outputs/verify/verification.json`. No raw-data extraction or performance benchmark is needed for this check.

## Use the estimator directly

For an intercept-only least-squares fit with outcomes 1, 2, 3 and 6, the full estimate is 3. Deleting the largest outcome gives the lower endpoint 2. Deleting the smallest gives the upper endpoint 11/3.

```python
import numpy as np
from model.osif_core import ScalarMModel, fit_model, osif

y = np.array([1., 2., 3., 6.])
problem = ScalarMModel(np.ones_like(y), y, np.zeros_like(y), "ols")
print(fit_model(problem))

for direction in ("min", "max"):
    result = osif(problem, 1, direction)
    print(direction, result.theta, result.deleted.tolist())
```

The returned indices are zero-based. The two deletions above are rows 3 and 0, respectively.

## Run experiments

The interface follows the task scripts and root entry point of [iTransformer](https://github.com/thuml/iTransformer). OSIF uses NumPy and SciPy for the estimators. The shell scripts call the same `run.py` available to Python users.

| Task | Command | Inputs or prerequisites |
| --- | --- | --- |
| Prepare data | `python run.py --task_name prepare` | Bundled raw inputs |
| Validate fixed inputs | `bash scripts/verification/OSIF.sh` | Supplied reference records |
| Recompute the flow increments | `python run.py --task_name flow` | Four fixed problems in `results/reference/flow_fixed_arrays.npz` |
| Refit nuisance quantities and compute precision | `python run.py --task_name conditional_se` | Raw inputs, prepared automatically |
| Profile a fresh worker | `python run.py --task_name profile --max_n 10000 --repetitions 1` | Linux; measures the selected local problem size |
| Exactness and baseline comparisons | `bash scripts/exactness/OSIF.sh` | Raw inputs |
| Dynamics and stability | `bash scripts/dynamics/OSIF.sh` | Raw inputs |
| Real-data deletion budgets | `bash scripts/real_data/OSIF.sh` | Raw inputs |
| Scaling benchmark | `bash scripts/scalability/OSIF.sh --max_n 10000` | Synthetic data; 10,000 is the smallest supported size |
| Aggregate and audit results | `bash scripts/outputs/OSIF.sh` | Completed exactness, dynamics, real-data and full scaling outputs |
| Additional analyses and plots | `bash scripts/analysis/OSIF.sh` | Completed experiment outputs and tables |
| Full historical experiment sequence | `bash scripts/full_reproduction/OSIF.sh` | Runs the four experiment groups, then aggregation and analysis |

Run `python run.py --help` to list all switches. Generated data go to `outputs/` or the directory supplied with `--output_path`. To run successive groups against the same results, pass the same output path to each. The full sequence includes the ten-million-observation benchmark. A shorter scalability run is useful on its own but does not supply the largest case checked by the complete results audit. The four verification tasks (`verify`, `flow`, `conditional_se`, `profile`) can be run independently.

Preparing raw inputs verifies the SHA-256 of each bundled file. Use `--dataset_root` to choose a separate cache, or `--data_root` to use previously prepared data. Paths passed to `run.py` are relative to the project root unless absolute. See [dataset/README.md](dataset/README.md) for source and data dictionary details.

## Repository layout

| Path | Purpose |
| --- | --- |
| `run.py` | Argument parsing and experiment dispatch |
| `model/` | Scalar estimators, roots, deletion oracles and baselines |
| `data_provider/` | Data preparation, parsing and transformations |
| `dataset/` | Raw inputs and per-file provenance |
| `experiments/` | Task controllers, numerical programs and verification routines |
| `scripts/` | Task-specific shell entry points |
| `utils/` | Shared experimental utilities and plot generation |
| `results/reference/` | Fixed arrays, measurements and numerical targets |

The bracketing reference implementation is [experiments/verification/envelope_protocol.py](experiments/verification/envelope_protocol.py) and its six recorded cases are in [envelope_protocol_checks.json](results/reference/envelope_protocol_checks.json).

For a description of each reference record, see [results/reference/README.md](results/reference/README.md). The archived profile gives a median of 2.2365 seconds for one upper endpoint, including ten timed envelope calls. The median of the within-run sums for data generation, full fitting and the endpoint solve is 3.7473 seconds. These are archived measurements, independent of the runtime of a new `profile` command.

The OSIF code is distributed under the MIT License. Original data attributions are recorded in `dataset/`.
