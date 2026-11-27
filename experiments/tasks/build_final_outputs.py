from data_provider.data_factory import input_manifest, sha256
import json
import os
import math
import platform
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs')))
DATASET_ROOT = Path(os.environ.get('OSIF_DATASET_ROOT', str(Path(__file__).resolve().parents[2] / 'dataset')))
RAW = ROOT / 'results'
DATA_ROOT = Path(os.environ.get('FINDING_MIS_DATA', DATASET_ROOT / 'findingMIS-main' / 'data'))
FINAL = ROOT / 'final_results'
FIG = ROOT / 'figures_final'
FINAL.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def directional_columns(d):
    d = d.copy()
    sign = np.where(d['direction'].eq('max'), 1.0, -1.0)
    d['oracle_shift'] = sign * (d['oracle_theta'] - d['full_theta'])
    d['candidate_shift'] = sign * (d['candidate_theta'] - d['full_theta'])
    d['absolute_regret'] = np.maximum(0.0, d['oracle_shift'] - d['candidate_shift'])
    d['exact_value'] = d['absolute_regret'] <= 1e-7 * (1.0 + np.abs(d['oracle_theta']))
    threshold = 1e-5 * (1.0 + np.abs(d['full_theta']))
    d['conditional_relative_regret'] = d['absolute_regret'] / np.maximum(d['oracle_shift'], 1e-300)
    d.loc[d['oracle_shift'] <= threshold, 'conditional_relative_regret'] = np.nan
    return d


def make_summaries():
    summary = {}


    ols = pd.read_csv(RAW / 'ols_equivalence.csv')
    ols_summary = (ols.groupby('source')
                   .agg(problems=('task', 'size'),
                        max_osif_dinkelbach_error=('osif_vs_dink_abs', 'max'),
                        max_osif_enumeration_error=('osif_vs_enum_abs', 'max'),
                        dinkelbach_set_match_rate=('osif_dink_set_equal', 'mean'),
                        enumeration_set_match_rate=('osif_enum_set_equal', 'mean'))
                   .reset_index())
    tie = pd.read_csv(FINAL / 'ols_source_tie_audit.csv')
    ols_summary['zero_margin_mismatch_count'] = 0
    source_idx = ols_summary.index[ols_summary.source.eq('source_data')]
    if len(source_idx):
        ols_summary.loc[source_idx, 'zero_margin_mismatch_count'] = int((~tie.set_equal).sum())
    ols_summary.to_csv(FINAL / 'table_ols_equivalence.csv', index=False)


    ex = pd.read_csv(FINAL / 'nonlinear_exhaustive_refined.csv')
    ex_summary = (ex.groupby('kind')
                  .agg(direction_problems=('case', 'size'),
                       max_abs_value_error=('value_abs_error', 'max'),
                       max_relative_value_error=('relative_value_error', 'max'),
                       median_abs_value_error=('value_abs_error', 'median'),
                       first_enumerated_set_match_rate=('set_equal_first_enum', 'mean'),
                       mean_first_set_jaccard=('jaccard_first_enum', 'mean'),
                       median_osif_seconds=('osif_runtime_s', 'median'),
                       median_enumeration_seconds=('enum_runtime_s', 'median'))
                  .reset_index())
    ex_summary['median_speedup_over_batched_enumeration'] = (
        ex_summary['median_enumeration_seconds'] / ex_summary['median_osif_seconds'])
    qt = pd.read_csv(FINAL / 'quantile_tie_audit_refined.csv')
    qrow = ex_summary.kind.eq('quantile')
    ex_summary.loc[qrow, 'optimal_family_membership_rate'] = float(
        (qt.best_jaccard_to_optimal_family == 1).mean())
    ex_summary.loc[qrow, 'mean_optimal_set_count'] = float(qt.optimal_set_count.mean())
    ex_summary.loc[qrow, 'median_optimal_set_count'] = float(qt.optimal_set_count.median())
    ex_summary.loc[qrow, 'max_optimal_set_count'] = int(qt.optimal_set_count.max())
    ex_summary.to_csv(FINAL / 'table_nonlinear_exactness.csv', index=False)


    b = directional_columns(pd.read_csv(RAW / 'baseline_benchmark.csv'))
    b.to_csv(FINAL / 'baseline_benchmark_stable_metrics.csv', index=False)
    bsum = (b.groupby(['kind', 'method'])
            .agg(direction_problems=('absolute_regret', 'size'),
                 exact_value_rate=('exact_value', 'mean'),
                 exact_set_rate=('set_equal', 'mean'),
                 mean_jaccard=('jaccard', 'mean'),
                 median_absolute_regret=('absolute_regret', 'median'),
                 p95_absolute_regret=('absolute_regret', lambda x: float(np.quantile(x, .95))),
                 conditional_count=('conditional_relative_regret', 'count'),
                 median_conditional_relative_regret=('conditional_relative_regret', 'median'),
                 p95_conditional_relative_regret=('conditional_relative_regret', lambda x: float(np.nanquantile(x, .95))),
                 median_runtime_seconds=('candidate_runtime_s', 'median'))
            .reset_index())
    bsum.to_csv(FINAL / 'table_baseline_summary.csv', index=False)
    nonlin = b[b.kind.ne('ols')]
    nonlin_sum = (nonlin.groupby('method')
                  .agg(direction_problems=('absolute_regret', 'size'),
                       exact_value_rate=('exact_value', 'mean'),
                       exact_set_rate=('set_equal', 'mean'),
                       mean_jaccard=('jaccard', 'mean'),
                       median_absolute_regret=('absolute_regret', 'median'),
                       p95_absolute_regret=('absolute_regret', lambda x: float(np.quantile(x, .95))),
                       median_conditional_relative_regret=('conditional_relative_regret', 'median'),
                       p95_conditional_relative_regret=('conditional_relative_regret', lambda x: float(np.nanquantile(x, .95))),
                       median_runtime_seconds=('candidate_runtime_s', 'median'))
                  .reset_index())
    nonlin_sum.to_csv(FINAL / 'table_baseline_nonlinear_aggregate.csv', index=False)


    crit = pd.read_csv(RAW / 'critical_separability_path.csv')
    flow_rows = []
    for lam, g in crit[crit.ridge_per_obs.gt(0)].groupby('ridge_per_obs'):
        use = g[g.k.between(5, 35) & g.finite_difference_dtheta_dalpha.notna()].copy()
        flow_rows.append({
            'ridge_per_obs': lam,
            'spearman_prediction_vs_finite_difference': float(spearmanr(
                use.finite_difference_dtheta_dalpha, use.flow_prediction).statistic),
            'median_relative_error': float(use.flow_relative_error.median()),
            'p90_relative_error': float(use.flow_relative_error.quantile(.9)),
            'theta_at_k40': float(g.loc[g.k.eq(40), 'theta'].iloc[0]),
            'max_susceptibility': float(g.susceptibility.replace(np.inf, np.nan).max()),
        })
    flow_summary = pd.DataFrame(flow_rows)
    flow_summary.to_csv(FINAL / 'table_influence_flow.csv', index=False)

    threshold = pd.read_csv(RAW / 'critical_threshold_tests.csv')
    cm = pd.read_csv(RAW / 'curvature_margin_grid.csv')
    stress_corr = pd.read_csv(RAW / 'stress_correlations.csv')
    unreg = crit[crit.ridge_per_obs.eq(0)]
    last_finite = unreg[unreg.finite].sort_values('k').iloc[-1]
    first_nonfinite = unreg[~unreg.finite].sort_values('k').iloc[0]
    critical_summary = pd.DataFrame([
        {'metric': 'crafted_last_finite_k', 'value': int(last_finite.k)},
        {'metric': 'crafted_last_finite_theta', 'value': float(last_finite.theta)},
        {'metric': 'crafted_last_finite_curvature', 'value': float(last_finite.curvature)},
        {'metric': 'crafted_first_nonfinite_k', 'value': int(first_nonfinite.k)},
        {'metric': 'crafted_first_nonfinite_alpha', 'value': float(first_nonfinite.alpha)},
        {'metric': 'random_threshold_tests', 'value': int(len(threshold))},
        {'metric': 'random_threshold_pass_rate', 'value': float(threshold.threshold_test_pass.mean())},
        {'metric': 'root_perturbation_bound_pass_rate', 'value': float(cm.root_bound_holds.mean())},
        {'metric': 'set_sufficient_condition_cases', 'value': int(cm.set_condition_holds.sum())},
        {'metric': 'set_sufficient_condition_valid_rate', 'value': float(cm.loc[cm.set_condition_holds, 'set_same'].mean())},
        {'metric': 'overall_perturbed_set_unchanged_rate', 'value': float(cm.set_same.mean())},
        {'metric': 'spearman_log_susceptibility_root_shift', 'value': float(spearmanr(np.log10(cm.susceptibility), np.log10(cm.root_shift + 1e-16)).statistic)},
        {'metric': 'spearman_inverse_margin_set_instability_grid', 'value': float(spearmanr(np.log10(cm.inverse_margin), 1-cm.set_jaccard).statistic)},
        {'metric': 'spearman_inverse_margin_set_instability_factorial', 'value': float(stress_corr.loc[stress_corr.outcome.eq('set_instability'), 'spearman_r'].iloc[0])},
    ])
    critical_summary.to_csv(FINAL / 'table_criticality_summary.csv', index=False)


    mf = pd.read_csv(RAW / 'mean_field_convergence.csv')
    mfs = (mf.groupby('n')
           .agg(direction_paths=('error', 'size'),
                rmse=('error', lambda x: float(np.sqrt(np.mean(np.square(x))))),
                mean_absolute_error=('abs_error', 'mean'),
                mean_scaled_absolute_error=('scaled_abs_error', 'mean'))
           .reset_index())
    slope = float(np.polyfit(np.log(mfs.n), np.log(mfs.rmse), 1)[0])
    mfs['log_log_rmse_slope'] = slope
    mfs.to_csv(FINAL / 'table_mean_field_convergence.csv', index=False)


    heavy = pd.read_csv(RAW / 'stress_heavy_tail.csv')
    hp = heavy.groupby(['tail', 'contamination', 'alpha', 'kind']).deletion_width.mean().unstack('kind')
    for est in ['huber', 'pseudo_huber', 'smooth_quantile']:
        hp[f'{est}_to_ols_ratio'] = hp[est] / hp['ols']
    hp.reset_index().to_csv(FINAL / 'table_heavy_tail_widths.csv', index=False)


    real = pd.read_csv(FINAL / 'real_residualized_summary.csv')
    rp = real.pivot(index='task', columns='estimator', values='worst_abs_shift_10pct')
    rr = pd.DataFrame({'task': rp.index, 'ols': rp.ols.values})
    for est in ['huber', 'pseudo_huber', 'median']:
        rr[est] = rp[est].values
        rr[f'{est}_to_ols_ratio'] = (rp[est] / rp.ols).values
    rr.to_csv(FINAL / 'table_real_10pct_robustness.csv', index=False)
    ragg = []
    for est in ['huber', 'pseudo_huber', 'median']:
        vals = rr[f'{est}_to_ols_ratio']
        ragg.append({
            'estimator': est,
            'tasks': len(vals),
            'tasks_less_sensitive_than_ols': int((vals < 1).sum()),
            'median_ratio_to_ols': float(vals.median()),
            'mean_ratio_to_ols': float(vals.mean()),
            'min_ratio_to_ols': float(vals.min()),
            'max_ratio_to_ols': float(vals.max()),
            'mean_deleted_set_jaccard_to_ols': float(real.loc[real.estimator.eq(est), 'mean_jaccard_to_ols'].mean()),
        })
    pd.DataFrame(ragg).to_csv(FINAL / 'table_real_aggregate.csv', index=False)


    adult_seed = pd.read_csv(FINAL / 'adult_seed_sensitivity.csv')
    adult_sum = (adult_seed.groupby(['alpha', 'direction'])
                 .agg(seeds=('seed', 'size'),
                      mean_full_theta=('full_theta', 'mean'),
                      sd_full_theta=('full_theta', 'std'),
                      mean_directional_shift=('directional_shift', 'mean'),
                      sd_directional_shift=('directional_shift', 'std'),
                      min_directional_shift=('directional_shift', 'min'),
                      max_directional_shift=('directional_shift', 'max'),
                      mean_curvature=('curvature', 'mean'),
                      mean_margin=('margin', 'mean'))
                 .reset_index())
    adult_sum.to_csv(FINAL / 'table_adult_seed_sensitivity.csv', index=False)


    scdirs = [RAW / 'scalability_full', RAW / 'scalability_rep2', RAW / 'scalability_rep3']
    scraw = []
    gcand = []
    for process_rep, scdir in enumerate(scdirs, 1):
        x = pd.read_csv(scdir / 'scalability_raw.csv')
        x['process_rep'] = process_rep
        scraw.append(x)
        gx = pd.read_csv(scdir / 'greedy_scalability.csv')
        gx['process_rep'] = process_rep
        gcand.append(gx)
    scraw = pd.concat(scraw, ignore_index=True)
    sc = (scraw.groupby(['benchmark','n','k','alpha'])
          .agg(reps=('elapsed_seconds','size'),
               median_seconds=('elapsed_seconds','median'),
               min_seconds=('elapsed_seconds','min'),
               max_seconds=('elapsed_seconds','max'),
               median_evaluations=('evaluations','median'),
               median_score_seconds=('score_seconds','median'),
               median_select_seconds=('select_seconds','median'),
               max_rss_mb=('rss_after_mb','max'),
               max_abs_residual=('residual', lambda x: float(np.max(np.abs(x)))))
          .reset_index())
    sc.to_csv(FINAL / 'table_scalability.csv', index=False)
    scraw.to_csv(FINAL / 'scalability_all_processes_raw.csv', index=False)
    gall = pd.concat(gcand, ignore_index=True)
    gs = (gall.groupby(['n','K'])
          .agg(reps=('elapsed_seconds','size'),
               median_seconds=('elapsed_seconds','median'),
               min_seconds=('elapsed_seconds','min'),
               max_seconds=('elapsed_seconds','max'),
               median_seconds_per_deletion=('seconds_per_deletion','median'))
          .reset_index())
    gs.to_csv(FINAL / 'table_greedy_scalability.csv', index=False)
    ng = sc[sc.benchmark.eq('n_scaling')]
    scaling_meta = {
        'process_repetitions': 3,
        'n_scaling_slope': float(np.polyfit(np.log(ng.n), np.log(ng.median_seconds), 1)[0]),
        'greedy_n_slope': float(np.polyfit(np.log(gs.n), np.log(gs.median_seconds), 1)[0]),
        'max_n': int(ng.n.max()),
        'ten_million_median_seconds': float(ng.loc[ng.n.eq(10_000_000), 'median_seconds'].iloc[0]),
        'ten_million_min_seconds': float(ng.loc[ng.n.eq(10_000_000), 'min_seconds'].iloc[0]),
        'ten_million_max_seconds': float(ng.loc[ng.n.eq(10_000_000), 'max_seconds'].iloc[0]),
        'ten_million_max_rss_mb': float(ng.loc[ng.n.eq(10_000_000), 'max_rss_mb'].iloc[0]),
    }
    (FINAL / 'scalability_meta.json').write_text(json.dumps(scaling_meta, indent=2))


    summary.update({
        'ols': ols_summary.to_dict(orient='records'),
        'nonlinear_exactness': ex_summary.to_dict(orient='records'),
        'mean_field_slope': slope,
        'critical_threshold_pass_rate': float(threshold.threshold_test_pass.mean()),
        'scalability': scaling_meta,
        'real_aggregate': ragg,
    })
    return summary


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_figures():

    ex = pd.read_csv(FINAL / 'nonlinear_exhaustive_refined.csv')
    fig = plt.figure(figsize=(7.4, 6.0))
    ax = fig.add_axes([0.13, 0.13, 0.82, 0.80])
    markers = ['o', 's', '^', 'D', 'x']
    for marker, (kind, g) in zip(markers, ex.groupby('kind', sort=False)):
        ax.scatter(g.enumeration_theta, g.osif_theta, s=18, alpha=.55, marker=marker, label=kind.replace('_', '-'))
    lo = min(ex.enumeration_theta.min(), ex.osif_theta.min())
    hi = max(ex.enumeration_theta.max(), ex.osif_theta.max())
    ax.plot([lo, hi], [lo, hi], linestyle='--', linewidth=1.2, label='identity')
    ax.set_xlabel('Exhaustive-enumeration extreme')
    ax.set_ylabel('OSIF extreme')
    ax.set_title('Finite-sample exactness across nonlinear scalar estimators')
    ax.grid(True, alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, 'fig01_exactness_scatter.png')


    bsum = pd.read_csv(FINAL / 'table_baseline_summary.csv')
    order = ['ols', 'logistic', 'poisson', 'huber', 'pseudo_huber', 'quantile']
    methods = ['static-score', 'exact-singleton-ranking', 'local-fractional', 'adaptive-greedy']
    labels = {'static-score': 'Static score', 'exact-singleton-ranking': 'Exact singleton rank',
              'local-fractional': 'Local fractional', 'adaptive-greedy': 'Adaptive greedy'}
    fig = plt.figure(figsize=(8.1, 5.6))
    ax = fig.add_axes([0.11, 0.17, 0.86, 0.76])
    for method, marker in zip(methods, ['o', 's', '^', 'D']):
        g = bsum[bsum.method.eq(method)].set_index('kind').reindex(order)
        y = np.maximum(g.p95_conditional_relative_regret.to_numpy(), 1e-9)
        ax.plot(np.arange(len(order)), y, marker=marker, linewidth=1.5, label=labels[method])
    ax.set_yscale('log')
    ax.set_xticks(np.arange(len(order)), [x.replace('_', '-') for x in order], rotation=20, ha='right')
    ax.set_ylabel('95th percentile conditional relative regret')
    ax.set_title('Approximation quality: strong averages do not imply exactness')
    ax.grid(True, which='both', alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, 'fig02_baseline_regret.png')


    crit = pd.read_csv(RAW / 'critical_separability_path.csv')
    fig = plt.figure(figsize=(7.4, 5.6))
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.80])
    for lam, marker in zip([0.0, 1e-6, 1e-4, 1e-2], ['o', 's', '^', 'D']):
        g = crit[crit.ridge_per_obs.eq(lam)].copy()
        g = g[np.isfinite(g.theta)]
        label = 'unregularized' if lam == 0 else f'ridge/n={lam:g}'
        ax.plot(g.alpha, g.theta, marker=marker, markevery=max(1, len(g)//10), linewidth=1.4, label=label)
    ax.axvline(.10, linestyle='--', linewidth=1.2)
    ax.set_xlabel('Deletion fraction')
    ax.set_ylabel('Worst-case maximum coefficient')
    ax.set_title('Critical slowing down and loss of equilibrium at 10% deletion')
    ax.grid(True, alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, 'fig03_critical_transition.png')


    fig = plt.figure(figsize=(6.5, 5.8))
    ax = fig.add_axes([0.14, 0.13, 0.82, 0.80])
    xmax = 0.0
    xmin = np.inf
    for lam, marker in zip([1e-6, 1e-5, 1e-4, 1e-3, 1e-2], ['o', 's', '^', 'D', 'x']):
        g = crit[crit.ridge_per_obs.eq(lam) & crit.k.between(5, 35) & crit.finite_difference_dtheta_dalpha.notna()]
        ax.scatter(g.flow_prediction, g.finite_difference_dtheta_dalpha, s=24, alpha=.65, marker=marker, label=f'{lam:g}')
        xmin = min(xmin, g.flow_prediction.min(), g.finite_difference_dtheta_dalpha.min())
        xmax = max(xmax, g.flow_prediction.max(), g.finite_difference_dtheta_dalpha.max())
    ax.plot([xmin, xmax], [xmin, xmax], linestyle='--', linewidth=1.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Influence-flow prediction: n q / K')
    ax.set_ylabel('Finite-difference dθ/dα')
    ax.set_title('Influence-flow equation predicts the deletion path')
    ax.grid(True, which='both', alpha=.25)
    ax.legend(title='ridge/n', frameon=False, fontsize=8)
    savefig(fig, 'fig04_influence_flow.png')


    mf = pd.read_csv(FINAL / 'table_mean_field_convergence.csv')
    slope = float(mf.log_log_rmse_slope.iloc[0])
    x = mf.n.to_numpy(float); y = mf.rmse.to_numpy(float)
    fit = np.exp(np.polyval(np.polyfit(np.log(x), np.log(y), 1), np.log(x)))
    fig = plt.figure(figsize=(6.6, 5.3))
    ax = fig.add_axes([0.14, 0.14, 0.82, 0.79])
    ax.plot(x, y, marker='o', linewidth=1.6, label='empirical RMSE')
    ax.plot(x, fit, linestyle='--', linewidth=1.3, label=f'log-log fit, slope={slope:.3f}')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Sample size n')
    ax.set_ylabel('RMSE to population-reference path')
    ax.set_title('Macroscopic deletion path converges at approximately root-n rate')
    ax.grid(True, which='both', alpha=.25)
    ax.legend(frameon=False)
    savefig(fig, 'fig05_mean_field_convergence.png')


    sf = pd.read_csv(RAW / 'stress_logistic_factorial.csv')
    x = np.log10(sf.susceptibility_n_over_K)
    y = -np.log10(np.maximum(sf.margin_normalized, 1e-16))
    fig = plt.figure(figsize=(7.1, 5.7))
    ax = fig.add_axes([0.13, 0.13, 0.75, 0.80])
    hb = ax.hexbin(x, y, C=sf.if_regret_stable, reduce_C_function=np.mean, gridsize=20, mincnt=1)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label('Mean static-influence relative regret')
    ax.set_xlabel('log10 deletion susceptibility n/K')
    ax.set_ylabel('-log10 normalized score margin')
    ax.set_title('Curvature-margin phase map: value approximation error')
    savefig(fig, 'fig06_phase_value_regret.png')


    fig = plt.figure(figsize=(7.1, 5.7))
    ax = fig.add_axes([0.13, 0.13, 0.75, 0.80])
    hb = ax.hexbin(x, y, C=sf.set_instability, reduce_C_function=np.mean, gridsize=20, mincnt=1)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label('Mean perturbed-set instability')
    ax.set_xlabel('log10 deletion susceptibility n/K')
    ax.set_ylabel('-log10 normalized score margin')
    ax.set_title('Curvature-margin phase map: active-set switching')
    savefig(fig, 'fig07_phase_set_instability.png')


    rr = pd.read_csv(FINAL / 'table_real_10pct_robustness.csv')
    tasks = rr.task.str.replace('microcredit_', 'micro-').str.replace('_', '-').tolist()
    fig = plt.figure(figsize=(10.0, 5.7))
    ax = fig.add_axes([0.08, 0.27, 0.90, 0.66])
    for est, marker in zip(['huber', 'pseudo_huber', 'median'], ['o', 's', '^']):
        ax.plot(np.arange(len(rr)), rr[f'{est}_to_ols_ratio'], marker=marker, linewidth=1.4, label=est.replace('_', '-'))
    ax.axhline(1.0, linestyle='--', linewidth=1.2, label='OLS sensitivity')
    ax.set_xticks(np.arange(len(tasks)), tasks, rotation=38, ha='right')
    ax.set_ylabel('10% worst-shift ratio to OLS')
    ax.set_title('Robust losses usually reduce deletion sensitivity, but not uniformly')
    ax.grid(True, alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, 'fig08_real_robustness.png')


    ad = pd.read_csv(FINAL / 'adult_logistic_path.csv')
    fig = plt.figure(figsize=(7.5, 5.8))
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.80])
    for direction, marker in [('max', 'o'), ('min', 's')]:
        g = ad[ad.direction.eq(direction)].sort_values('alpha')
        ax.plot(g.alpha, g.extreme_theta, marker=marker, markevery=max(1, len(g)//10), linewidth=1.6, label=f'exact {direction}')
        ax.plot(g.alpha, g.static_theta, linestyle='--', linewidth=1.0, label=f'static {direction}')
    full = float(ad.full_theta.iloc[0])
    ax.axhline(full, linestyle=':', linewidth=1.2, label='full-data coefficient')
    ax.set_xlabel('Deletion fraction')
    ax.set_ylabel('Adult sex-contrast logistic coefficient')
    ax.set_title('Adult Income: exact adversarial deletion interval')
    ax.grid(True, alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, 'fig09_adult_path.png')


    sc = pd.read_csv(FINAL / 'table_scalability.csv')
    g = sc[sc.benchmark.eq('n_scaling')].sort_values('n')
    slope = json.loads((FINAL / 'scalability_meta.json').read_text())['n_scaling_slope']
    fit = np.exp(np.polyval(np.polyfit(np.log(g.n), np.log(g.median_seconds), 1), np.log(g.n)))
    fig = plt.figure(figsize=(6.8, 5.4))
    ax = fig.add_axes([0.14, 0.14, 0.82, 0.79])
    ax.plot(g.n, g.median_seconds, marker='o', linewidth=1.6, label='measured')
    ax.plot(g.n, fit, linestyle='--', linewidth=1.3, label=f'fit slope={slope:.3f}')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of observations')
    ax.set_ylabel('Wall-clock seconds')
    ax.set_title('OSIF scaling at a 1% deletion budget')
    ax.grid(True, which='both', alpha=.25)
    ax.legend(frameon=False)
    savefig(fig, 'fig10_scalability.png')


def input_hashes():
    out = {}
    for entry in input_manifest()['files']:
        rel = entry['path']
        path = DATA_ROOT / rel
        out[rel] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    return out


def manifest(summary):
    import matplotlib, scipy, sklearn, psutil
    data = {
        'inputs': input_hashes(),
        'environment': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'scipy': scipy.__version__,
            'sklearn': sklearn.__version__,
            'matplotlib': matplotlib.__version__,
            'cpu_count': psutil.cpu_count(),
            'memory_gib': psutil.virtual_memory().total / 2**30,
        },
        'summary': summary,
    }
    (FINAL / 'reproducibility_manifest.json').write_text(json.dumps(data, indent=2, default=float))


if __name__ == '__main__':
    s = make_summaries()
    make_figures()
    manifest(s)
    print(json.dumps({'final_tables': len(list(FINAL.glob('table_*.csv'))),
                      'figures': len(list(FIG.glob('*.png')))}, indent=2))
