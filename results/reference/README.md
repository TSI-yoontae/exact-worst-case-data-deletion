# Reference inputs and results

This directory contains inputs and numerical results used for verification.
New execution output belongs in `outputs/`, outside this directory.

| Files | Use |
| --- | --- |
| `envelope_protocol_checks.json` | Targets for four bracket tests and two logistic classification tests |
| `conditional_score_inputs.npz`, `conditional_standard_errors*`, `conditional_se_independent_check.csv` | Fixed transformed inputs, conditional coefficient and precision estimates for 12 tasks |
| `flow_fixed_arrays.npz`, `flow_small_alpha*` | Four fixed flow inputs and 1,392 increments |
| `adult_threshold_scan.json`, `adult_amplification.json`, `table_reversal_budgets_with_adult.csv` | Reference results for deletion thresholds and directional changes |
| `logistic_profile_*`, `endpoint_budget.json` | Three recorded fresh-worker profiles and the within-run time sums |

`endpoint_budget.json` identifies the local CSV used for the timing calculation.
The other archived JSON metadata retains paths, source hashes and environment
information from the original computations; these describe their provenance.
The current entry points locate their inputs relative to this repository.
