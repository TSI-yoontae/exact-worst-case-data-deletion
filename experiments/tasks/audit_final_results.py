import os

from data_provider.data_factory import input_manifest, sha256
import json
import math
import platform
from dataclasses import asdict, make_dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))
DATASET_ROOT = Path(os.environ.get('OSIF_DATASET_ROOT', Path(__file__).resolve().parents[2] / 'dataset'))
DATA_ROOT = Path(os.environ.get('FINDING_MIS_DATA', DATASET_ROOT / 'findingMIS-main' / 'data'))
FINAL = ROOT / 'final_results'
RAW = ROOT / 'results'
OUT_JSON = FINAL / 'AUDIT_CHECKS.json'
OUT_CSV = FINAL / 'AUDIT_CHECKS.csv'


AuditCheck = make_dataclass(
    "AuditCheck",
    [
        "check_id",
        "category",
        "passed",
        "observed",
        "criterion",
        "details",
    ],
    namespace={
        "details": '',
    },
    module=__name__,
)


checks = []


def add(check_id, category, passed, observed, criterion, details = ''):
    checks.append(AuditCheck(check_id, category, bool(passed), observed, criterion, details))


def as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin({'true', '1', 'yes'})


for entry in input_manifest()['files']:
    rel = entry['path']
    path = DATA_ROOT / rel
    actual = sha256(path) if path.is_file() else None
    add(f'input_hash_{rel}', 'provenance', actual == entry['sha256'], actual,
        entry['sha256'], f'bytes={path.stat().st_size if path.is_file() else "missing"}')

required = [
    FINAL / 'table_ols_equivalence.csv',
    FINAL / 'table_nonlinear_exactness.csv',
    FINAL / 'table_baseline_nonlinear_aggregate.csv',
    FINAL / 'table_criticality_summary.csv',
    FINAL / 'table_influence_flow.csv',
    FINAL / 'table_mean_field_convergence.csv',
    FINAL / 'table_real_aggregate.csv',
    FINAL / 'table_adult_seed_sensitivity.csv',
    FINAL / 'table_scalability.csv',
]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
add('required_outputs_exist', 'provenance', not missing, len(required) - len(missing),
    f'all {len(required)} required files', f'missing={missing}')

figures = sorted((ROOT / 'figures_final').glob('fig*.png'))
add('final_figures_exist', 'provenance', len(figures) >= 10 and all(p.stat().st_size > 10_000 for p in figures),
    {'count': len(figures), 'min_bytes': min((p.stat().st_size for p in figures), default=0)},
    'at least 10 nontrivial final PNG figures')


ols = pd.read_csv(FINAL / 'table_ols_equivalence.csv')
syn = ols.loc[ols.source.eq('synthetic')].iloc[0]
src = ols.loc[ols.source.eq('source_data')].iloc[0]
add('ols_synthetic_value_exact', 'exactness',
    float(syn.max_osif_dinkelbach_error) <= 1e-8 and float(syn.max_osif_enumeration_error) <= 1e-8,
    {'dinkelbach': float(syn.max_osif_dinkelbach_error), 'enumeration': float(syn.max_osif_enumeration_error)},
    'both maximum errors <= 1e-8')
add('ols_synthetic_set_exact', 'exactness',
    float(syn.dinkelbach_set_match_rate) == 1.0 and float(syn.enumeration_set_match_rate) == 1.0,
    {'dinkelbach': float(syn.dinkelbach_set_match_rate), 'enumeration': float(syn.enumeration_set_match_rate)},
    'both set-match rates equal 1')

tie = pd.read_csv(FINAL / 'ols_source_tie_audit.csv')
mis = tie.loc[~as_bool(tie.set_equal)]
source_ties_ok = len(mis) == int(src.zero_margin_mismatch_count) and (
    len(mis) == 0 or ((mis.margin.abs() <= 1e-12).all() and (mis.abs_diff <= 1e-8).all()))
add('ols_source_value_exact', 'exactness', float(src.max_osif_dinkelbach_error) <= 1e-8,
    float(src.max_osif_dinkelbach_error), '<= 1e-8')
add('ols_source_set_mismatches_are_ties', 'exactness', source_ties_ok,
    {'mismatches': len(mis), 'max_abs_margin': float(mis.margin.abs().max()) if len(mis) else 0.0,
     'max_value_diff': float(mis.abs_diff.max()) if len(mis) else 0.0},
    'all source set mismatches have zero boundary margin and equal objective')


ex = pd.read_csv(FINAL / 'nonlinear_exhaustive_refined.csv')
smooth = ex.loc[ex.kind.isin(['logistic', 'poisson', 'huber', 'pseudo_huber'])]
quant = ex.loc[ex.kind.eq('quantile')]
add('nonlinear_refined_design_complete', 'exactness', len(ex) == 960 and len(smooth) == 768 and len(quant) == 192,
    {'all': len(ex), 'smooth': len(smooth), 'quantile': len(quant)},
    '960 total = 768 smooth + 192 quantile direction problems')
add('smooth_nonlinear_value_exact', 'exactness',
    float(smooth.value_abs_error.max()) <= 1e-8,
    float(smooth.value_abs_error.max()), '<= 1e-8')
add('smooth_nonlinear_set_exact', 'exactness', as_bool(smooth.set_equal_first_enum).all(),
    float(as_bool(smooth.set_equal_first_enum).mean()), 'set-match rate = 1')
add('quantile_value_exact', 'exactness', float(quant.value_abs_error.max()) <= 1e-8,
    float(quant.value_abs_error.max()), '<= 1e-8')

qt = pd.read_csv(FINAL / 'quantile_tie_audit_refined.csv')
q_membership = np.isclose(qt.best_jaccard_to_optimal_family, 1.0, atol=1e-12).all()
add('quantile_optimal_family_membership', 'exactness', len(qt) == 128 and q_membership and float(qt.abs_error.max()) <= 1e-8,
    {'audits': len(qt), 'membership_rate': float(np.isclose(qt.best_jaccard_to_optimal_family, 1.0, atol=1e-12).mean()),
     'max_value_error': float(qt.abs_error.max()), 'max_optimal_set_count': int(qt.optimal_set_count.max())},
    '128 audits, OSIF set belongs to an optimal family, value error <= 1e-8')

ss = pd.read_csv(RAW / 'source_subsample_exactness' / 'source_subsample_exactness_raw.csv')
add('source_context_subsample_exactness', 'exactness',
    len(ss) == 200 and as_bool(ss.value_exact).all() and float(ss.abs_error.max()) <= 1e-8,
    {'problems': len(ss), 'value_exact_rate': float(as_bool(ss.value_exact).mean()),
     'max_value_error': float(ss.abs_error.max()), 'max_stationarity_residual': float(ss.stationarity_residual.abs().max())},
    '200 actual-source-context problems, all value-exact within 1e-8')

cross = pd.read_csv(RAW / 'implementation_crosscheck.csv')
add('independent_implementation_crosscheck', 'exactness',
    len(cross) == 27 and float(cross.abs_error.max()) <= 1e-8 and int(cross.set_symmetric_difference.max()) == 0,
    {'cases': len(cross), 'max_error': float(cross.abs_error.max()),
     'max_set_symmetric_difference': int(cross.set_symmetric_difference.max())},
    'independent implementation: max error <= 1e-8 and identical sets')

repro = json.loads((FINAL / 'refined_reproduction_check.json').read_text())
repro_max = max(float(v) for v in repro['numeric_max_abs_diff'].values())
add('tightened_exactness_deterministic_rerun', 'exactness',
    repro['nonlinear_rows_authoritative'] == repro['nonlinear_rows_rerun'] == 960 and
    repro_max == 0.0 and repro['set_flag_mismatch_count'] == 0 and
    repro['quantile_rows_authoritative'] == repro['quantile_rows_rerun'] == 128 and
    repro['quantile_osif_theta_max_abs_diff'] == 0.0 and
    repro['quantile_optimal_set_count_mismatch_count'] == 0,
    {'max_numeric_difference': repro_max,
     'set_flag_mismatches': repro['set_flag_mismatch_count'],
     'quantile_set_count_mismatches': repro['quantile_optimal_set_count_mismatch_count']},
    'fresh deterministic rerun reproduces all authoritative tightened exactness values and set flags exactly')


base = pd.read_csv(FINAL / 'table_baseline_nonlinear_aggregate.csv')
static = base.loc[base.method.eq('static-score')].iloc[0]
local = base.loc[base.method.eq('local-fractional')].iloc[0]
greedy = base.loc[base.method.eq('adaptive-greedy')].iloc[0]
add('static_baseline_not_exact_replacement', 'baselines',
    float(static.exact_value_rate) < 0.60 and float(static.p95_conditional_relative_regret) > 0.10,
    {'exact_value_rate': float(static.exact_value_rate),
     'p95_conditional_relative_regret': float(static.p95_conditional_relative_regret)},
    'exact-value rate < 0.60 and p95 conditional regret > 0.10')
add('local_fractional_strong_but_not_exact', 'baselines',
    0.70 < float(local.exact_value_rate) < 1.0 and float(local.p95_conditional_relative_regret) > 0,
    {'exact_value_rate': float(local.exact_value_rate),
     'p95_conditional_relative_regret': float(local.p95_conditional_relative_regret)},
    'strong approximation but exact-value rate < 1 and nonzero p95 regret')
add('adaptive_greedy_strong_but_not_certified', 'baselines',
    0.75 < float(greedy.exact_value_rate) < 1.0 and float(greedy.p95_conditional_relative_regret) > 0,
    {'exact_value_rate': float(greedy.exact_value_rate),
     'p95_conditional_relative_regret': float(greedy.p95_conditional_relative_regret)},
    'strong average performance but exact-value rate < 1 and nonzero p95 regret')


crit = pd.read_csv(FINAL / 'table_criticality_summary.csv').set_index('metric').value
add('crafted_equilibrium_loss_at_k40', 'criticality',
    int(round(float(crit.crafted_last_finite_k))) == 39 and int(round(float(crit.crafted_first_nonfinite_k))) == 40 and abs(float(crit.crafted_first_nonfinite_alpha) - 0.1) <= 1e-12,
    {'last_finite_k': float(crit.crafted_last_finite_k), 'first_nonfinite_k': float(crit.crafted_first_nonfinite_k),
     'alpha_c': float(crit.crafted_first_nonfinite_alpha)},
    'last finite k=39, first nonfinite k=40, alpha_c=0.1')
ct = pd.read_csv(RAW / 'critical_threshold_tests.csv')
add('random_critical_threshold_tests', 'criticality', len(ct) == 80 and as_bool(ct.threshold_test_pass).all(),
    {'tests': len(ct), 'pass_rate': float(as_bool(ct.threshold_test_pass).mean())},
    '80/80 pass')

flow = pd.read_csv(FINAL / 'table_influence_flow.csv')
add('ridge_influence_flow_agreement', 'criticality',
    float(flow.spearman_prediction_vs_finite_difference.min()) >= 0.98 and float(flow.median_relative_error.max()) <= 0.02,
    {'min_spearman': float(flow.spearman_prediction_vs_finite_difference.min()),
     'max_median_relative_error': float(flow.median_relative_error.max())},
    'all ridge paths: Spearman >= 0.98 and median relative error <= 0.02')

source_flow = pd.read_csv(RAW / 'source_flow_summary.csv')
non_sq = source_flow.loc[source_flow.kind.ne('smooth_quantile')]
sq = source_flow.loc[source_flow.kind.eq('smooth_quantile')]
add('source_smooth_flow_agreement', 'criticality',
    float(non_sq.correlation.median()) >= 0.99 and float(non_sq.median_relative_error.median()) <= 0.02,
    {'median_correlation': float(non_sq.correlation.median()),
     'median_of_median_relative_error': float(non_sq.median_relative_error.median())},
    'smooth representative source tasks: median correlation >= .99 and median relative error <= .02')
add('smooth_quantile_flow_requires_qualification', 'criticality',
    len(sq) == 2 and float(sq.correlation.min()) < 0.9,
    {'correlations': [float(x) for x in sq.correlation], 'p90_relative_errors': [float(x) for x in sq.p90_relative_error]},
    'quantile-like flow shows substantially weaker differential agreement, so qualification is required')

mf = pd.read_csv(FINAL / 'table_mean_field_convergence.csv').sort_values('n')
rmse_monotone = np.all(np.diff(mf.rmse.to_numpy(float)) < 0)
slope = float(mf.log_log_rmse_slope.iloc[0])
add('mean_field_convergence', 'criticality', rmse_monotone and -0.70 <= slope <= -0.40,
    {'rmse': [float(x) for x in mf.rmse], 'slope': slope},
    'RMSE decreases with n and log-log slope lies in [-0.70,-0.40]')

cm = pd.read_csv(RAW / 'curvature_margin_grid.csv')
cm_rb = as_bool(cm.root_bound_holds)
cm_cond = as_bool(cm.set_condition_holds)
cm_set = as_bool(cm.set_same)
add('curvature_root_perturbation_bound', 'stability', len(cm) == 768 and cm_rb.all(),
    {'cases': len(cm), 'bound_pass_rate': float(cm_rb.mean()),
     'spearman_log_susceptibility_root_shift': float(pd.Series(np.log10(np.maximum(cm.susceptibility, 1e-300))).corr(
         pd.Series(np.log10(np.maximum(cm.root_shift, 1e-300))), method='spearman'))},
    '768/768 root perturbation bounds hold')
add('margin_sufficient_set_condition', 'stability', int(cm_cond.sum()) == 651 and cm_set.loc[cm_cond].all(),
    {'condition_applicable': int(cm_cond.sum()), 'set_same_when_applicable': float(cm_set.loc[cm_cond].mean())},
    '651 applicable cases and no set change when sufficient condition holds')

corr = pd.read_csv(RAW / 'stress_correlations.csv')
margin_row = corr.loc[corr.predictor.eq('-log10(normalized margin)') & corr.outcome.eq('set_instability')].iloc[0]
curv_row = corr.loc[corr.predictor.eq('log10(n/K)') & corr.outcome.eq('if_regret_stable')].iloc[0]
add('controlled_curvature_margin_correlations', 'stability',
    float(curv_row.spearman_r) > 0.3 and float(margin_row.spearman_r) > 0.3 and float(curv_row.p_value) < 1e-10 and float(margin_row.p_value) < 1e-10,
    {'curvature_vs_if_regret_rho': float(curv_row.spearman_r),
     'inverse_margin_vs_set_instability_rho': float(margin_row.spearman_r)},
    'both controlled Spearman correlations > .3 with p < 1e-10')


real = pd.read_csv(FINAL / 'real_residualized_paths.csv')
real_status = real.status.astype(str).str.contains('converged|nonsmooth', case=False, regex=True)
add('real_source_paths_complete', 'real_data',
    len(real) == 2832 and real.task.nunique() == 11 and real.estimator.nunique() == 4 and real_status.all(),
    {'rows': len(real), 'tasks': int(real.task.nunique()), 'estimators': int(real.estimator.nunique()),
     'status_pass_rate': float(real_status.mean())},
    '2832 rows, 11 tasks, 4 estimators, all solver statuses valid')
add('real_directional_shifts_nonnegative', 'real_data', float(real.directional_shift.min()) >= -1e-8,
    float(real.directional_shift.min()), 'minimum directional shift >= -1e-8')

real_summary = pd.read_csv(FINAL / 'real_residualized_summary.csv')
add('real_nonnested_switching_observed', 'real_data', int(real_summary.nonnested_events.sum()) > 0,
    {'events': int(real_summary.nonnested_events.sum()),
     'models_with_events': int((real_summary.nonnested_events > 0).sum())},
    'at least one non-nested active-set transition')

rob = pd.read_csv(FINAL / 'table_real_aggregate.csv').set_index('estimator')
rob_pattern = (int(rob.loc['pseudo_huber', 'tasks_less_sensitive_than_ols']) == 11 and
               int(rob.loc['huber', 'tasks_less_sensitive_than_ols']) == 9 and
               int(rob.loc['median', 'tasks_less_sensitive_than_ols']) == 7 and
               float(rob.loc['median', 'max_ratio_to_ols']) > 3.0)
add('robustness_is_not_uniform', 'real_data', rob_pattern,
    {'huber_less_sensitive': int(rob.loc['huber', 'tasks_less_sensitive_than_ols']),
     'pseudo_huber_less_sensitive': int(rob.loc['pseudo_huber', 'tasks_less_sensitive_than_ols']),
     'median_less_sensitive': int(rob.loc['median', 'tasks_less_sensitive_than_ols']),
     'median_max_ratio': float(rob.loc['median', 'max_ratio_to_ols'])},
    'observed 9/11, 11/11, 7/11 pattern and a median counterexample >3x OLS')

adult = pd.read_csv(FINAL / 'adult_logistic_path.csv')
adult_status = adult.status.astype(str).str.contains('converged', case=False, regex=True)
near10 = adult.iloc[(adult.alpha - 0.1).abs().groupby(adult.direction).idxmin()]
mx = near10.loc[near10.direction.eq('max')].iloc[0]
mn = near10.loc[near10.direction.eq('min')].iloc[0]
add('adult_path_complete_and_sign_reversal', 'real_data',
    len(adult) == 72 and adult_status.all() and float(mx.extreme_theta) > 0 and float(mn.extreme_theta) < 0,
    {'rows': len(adult), 'max_theta_at_10pct': float(mx.extreme_theta),
     'min_theta_at_10pct': float(mn.extreme_theta), 'status_pass_rate': float(adult_status.mean())},
    '72 valid path rows and the 10% deletion interval crosses zero')

seed = pd.read_csv(FINAL / 'adult_seed_sensitivity.csv')
seed10 = seed.loc[np.isclose(seed.alpha, 0.1)]
add('adult_crossfit_seed_stability', 'real_data',
    seed.seed.nunique() == 4 and float(seed10.groupby('direction').directional_shift.std().max()) <= 0.002,
    {'seeds': int(seed.seed.nunique()),
     'max_sd_10pct_shift': float(seed10.groupby('direction').directional_shift.std().max())},
    '4 seeds and 10% shift SD <= 0.002')


meta = json.loads((FINAL / 'scalability_meta.json').read_text())
sc = pd.read_csv(FINAL / 'table_scalability.csv')
raw_sc = pd.read_csv(FINAL / 'scalability_all_processes_raw.csv')
tenm = raw_sc.loc[(raw_sc.benchmark.eq('n_scaling')) & (raw_sc.n.eq(10_000_000))]
add('near_linear_scalability', 'scalability',
    meta['process_repetitions'] == 3 and 0.90 <= float(meta['n_scaling_slope']) <= 1.20 and int(meta['max_n']) == 10_000_000,
    {'process_repetitions': meta['process_repetitions'], 'slope': float(meta['n_scaling_slope']),
     'max_n': int(meta['max_n'])},
    '3 processes, runtime exponent in [0.90,1.20], max n=10M')
add('ten_million_run_numerically_valid', 'scalability',
    len(tenm) == 3 and float(tenm.residual.abs().max()) <= 1e-5 and int(tenm.evaluations.max()) <= 20,
    {'runs': len(tenm), 'median_seconds': float(tenm.elapsed_seconds.median()),
     'min_seconds': float(tenm.elapsed_seconds.min()), 'max_seconds': float(tenm.elapsed_seconds.max()),
     'max_abs_residual': float(tenm.residual.abs().max()), 'max_evaluations': int(tenm.evaluations.max()),
     'max_rss_mb': float(tenm.rss_after_mb.max())},
    '3 runs, residual <=1e-5 and <=20 envelope evaluations')


records = [asdict(c) for c in checks]
for r in records:
    if isinstance(r['observed'], (dict, list, tuple)):
        r['observed'] = json.dumps(r['observed'], ensure_ascii=False, sort_keys=True)

out_df = pd.DataFrame(records)
out_df.to_csv(OUT_CSV, index=False)
overall = bool(out_df.passed.all())
payload = {
    'overall_pass': overall,
    'passed': int(out_df.passed.sum()),
    'failed': int((~out_df.passed).sum()),
    'total': len(out_df),
    'generated_with': {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
    },
    'checks': records,
}
OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

print(json.dumps({'overall_pass': overall, 'passed': payload['passed'], 'failed': payload['failed'], 'total': payload['total']}, indent=2))
if not overall:
    print(out_df.loc[~out_df.passed, ['check_id', 'observed', 'criterion', 'details']].to_string(index=False))
