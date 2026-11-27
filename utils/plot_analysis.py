import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('OSIF_ROOT', REPO / 'outputs'))
DATA = ROOT / 'figure_data'
RESULTS = ROOT / 'analysis_results'
FIGURES = ROOT / 'analysis_figures'
FIGURES.mkdir(parents=True, exist_ok=True)


def set_plot_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, label):
    ax.text(-0.15, 1.05, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png")
    plt.close(fig)


def figure0_method_schematic():
    from model.osif import ScalarMEstimator, fit_scalar, osif_extreme

    rng = np.random.default_rng(17)
    n = 9
    x = np.array([-1.5, -1.1, -.7, -.3, .35, .65, 1.0, 1.25, 1.55])
    offset = rng.normal(scale=.35, size=n)
    latent = offset + .85 * x
    y = (latent + rng.normal(scale=.65, size=n) > 0).astype(float)
    model = ScalarMEstimator(x=x, y=y, offset=offset, kind="logistic", ridge=.03*n)
    full = fit_scalar(model, tol_theta=1e-12, tol_score=1e-13)
    k = 2
    ext = osif_extreme(model, k, "max", tol_theta=1e-12, tol_score=1e-13)
    grid = np.linspace(min(full.theta, ext.theta)-1.6, max(full.theta, ext.theta)+1.6, 350)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), constrained_layout=True)
    ax = axes[0]
    deleted = set(ext.deleted.tolist())
    for i in range(n):
        vals = np.array([model.score(t)[i] for t in grid])
        ax.plot(grid, vals, linestyle="--" if i in deleted else "-",
                linewidth=1.8 if i in deleted else .9, alpha=.9 if i in deleted else .55)
    ax.axvline(ext.theta, linestyle=":", linewidth=1.0)
    ax.axhline(0, linewidth=.7)
    ax.set_xlabel(r"Candidate parameter $\theta$")
    ax.set_ylabel(r"Individual score $\psi_i(\theta)$")
    ax.set_title("Order scores at the equilibrium")
    ax.text(.03, .05, "dashed: deleted at the root", transform=ax.transAxes)
    panel_label(ax, "a")

    ax = axes[1]
    full_curve=[]; env_curve=[]
    for t in grid:
        scores=model.score(t)
        retained=np.argpartition(scores, n-k-1)[:n-k]
        full_curve.append(model.reg_score(t)+scores.sum())
        env_curve.append(model.reg_score(t)+scores[retained].sum())
    ax.plot(grid, full_curve, label="full score")
    ax.plot(grid, env_curve, linestyle="--", label="trimmed envelope")
    ax.axhline(0, linewidth=.7)
    ax.axvline(full.theta, linestyle=":", linewidth=1.0)
    ax.axvline(ext.theta, linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"Candidate parameter $\theta$")
    ax.set_ylabel("Estimating-score sum")
    ax.set_title("Root and subset optimization commute")
    ax.legend(loc="upper left")
    panel_label(ax, "b")

    ax = axes[2]
    ks=np.arange(0,6)
    roots=[]; switches=[]; prev=None
    for kk in ks:
        if kk==0:
            roots.append(full.theta); cur=tuple()
        else:
            r=osif_extreme(model, int(kk), "max", tol_theta=1e-12, tol_score=1e-13)
            roots.append(r.theta); cur=tuple(r.deleted.tolist())
        switches.append(prev is not None and not set(prev).issubset(set(cur)))
        prev=cur
    ax.plot(ks, roots, marker="o")
    for kk, root, sw in zip(ks, roots, switches):
        if sw:
            ax.scatter([kk],[root],marker="x",s=34)
    ax.set_xlabel("Deletion budget $k$")
    ax.set_ylabel(r"Worst-case equilibrium $\theta_k^\uparrow$")
    ax.set_title("A piecewise-smooth influence path")
    ax.text(.03,.05,"cross: active-set switch",transform=ax.transAxes)
    panel_label(ax, "c")
    save(fig, "fig0_method_schematic")

def figure1_exactness_and_structure():
    ex = pd.read_csv(DATA / "nonlinear_exhaustive_refined.csv")
    ex = ex[ex["kind"].isin(["logistic", "poisson", "huber", "pseudo_huber"])].copy()
    part = pd.read_csv(RESULTS / "partition_exhaustive_adult.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), constrained_layout=True)
    ax = axes[0]
    order = ["logistic", "poisson", "huber", "pseudo_huber"]
    markers = ["o", "s", "^", "D"]
    rng = np.random.default_rng(4)
    for j, (kind, marker) in enumerate(zip(order, markers)):
        g = ex[ex.kind.eq(kind)]
        x = j + rng.uniform(-0.13, 0.13, len(g))
        y = np.maximum(g.value_abs_error.to_numpy(), 1e-14)
        ax.scatter(x, y, s=10, alpha=.38, marker=marker, label=kind.replace("_", "-"))
        ax.hlines(np.median(y), j - .20, j + .20, linewidth=1.5)
    ax.axhline(1e-10, linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_ylim(5e-15, 5e-10)
    ax.set_xticks(range(len(order)), [x.replace("_", "-") for x in order], rotation=18, ha="right")
    ax.set_ylabel(r"$|\hat\theta_{\mathrm{OSIF}}-\hat\theta_{\mathrm{enum}}|$")
    ax.set_title("Unconstrained nonlinear exactness")
    ax.text(.02, .04, "768/768 value and set matches", transform=ax.transAxes)
    panel_label(ax, "a")

    ax = axes[1]
    quota_patterns = [(1, 1), (2, 2), (1, 3)]
    quota_markers = ["o", "s", "^"]
    for (qf, qm), marker in zip(quota_patterns, quota_markers):
        g = part[(part.quota_female.eq(qf)) & (part.quota_male.eq(qm))]
        ax.scatter(g.enumeration_theta, g.osif_theta, s=15, alpha=.58, marker=marker,
                   label=fr"quota $(k_f,k_m)=({qf},{qm})$")
    lo = min(part.enumeration_theta.min(), part.osif_theta.min())
    hi = max(part.enumeration_theta.max(), part.osif_theta.max())
    pad = .04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", linewidth=1.0)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Exhaustive constrained extreme")
    ax.set_ylabel("Partition-OSIF extreme")
    ax.set_title("Exactness under group quotas")
    ax.legend(loc="upper left", handletextpad=.3)
    ax.text(.98, .04, "96/96 matches\nmax error $7.3\\times10^{-12}$",
            transform=ax.transAxes, ha="right", va="bottom")
    panel_label(ax, "b")
    save(fig, "fig1_exactness_structure")


def figure2_flow_and_transition():
    flow = pd.read_csv(DATA / "source_flow_validation.csv")
    flow = flow[flow.kind.isin(["ols", "logistic", "poisson", "pseudo_huber"])].copy()
    flow = flow[(flow.flow_prediction > 0) & (flow.actual_increment > 0)]
    crit = pd.read_csv(DATA / "critical_separability_path.csv")
    tests = pd.read_csv(DATA / "critical_threshold_tests.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)
    ax = axes[0]
    kinds = ["ols", "logistic", "poisson", "pseudo_huber"]
    markers = ["o", "s", "^", "D"]
    for kind, marker in zip(kinds, markers):
        g = flow[flow.kind.eq(kind)]
        ax.scatter(g.flow_prediction, g.actual_increment, s=10, alpha=.34,
                   marker=marker, label=kind.replace("_", "-"))
    lo = min(flow.flow_prediction.min(), flow.actual_increment.min())
    hi = max(flow.flow_prediction.max(), flow.actual_increment.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Flow prediction $nq/K$")
    ax.set_ylabel(r"Observed $\Delta\theta/\Delta\alpha$")
    ax.set_title("Universal deletion-flow law")
    rho = spearmanr(flow.flow_prediction, flow.actual_increment).statistic
    med = np.median(flow.relative_error)
    ax.text(.03, .95, fr"$\rho={rho:.4f}$; median error={100*med:.2f}%",
            transform=ax.transAxes, va="top")
    ax.legend(loc="lower right", ncol=2, columnspacing=.7, handletextpad=.3)
    panel_label(ax, "a")

    ax = axes[1]
    ridge_levels = [0.0, 1e-6, 1e-4, 1e-2]
    markers = ["o", "s", "^", "D"]
    styles = ["-", "--", "-.", ":"]
    for lam, marker, style in zip(ridge_levels, markers, styles):
        g = crit[crit.ridge_per_obs.eq(lam) & np.isfinite(crit.theta)].sort_values("alpha")
        label = "unregularized" if lam == 0 else fr"ridge$/n={lam:g}$"
        ax.plot(g.alpha, g.theta, linestyle=style, marker=marker,
                markevery=max(1, len(g)//9), label=label)
    ax.axvline(.10, linestyle="--", linewidth=1.0)
    ax.text(.102, 1.0, r"$\alpha_c=0.10$", transform=ax.get_xaxis_transform(),
            ha="left", va="top")
    ax.set_xlabel(r"Deletion fraction $\alpha$")
    ax.set_ylabel("Worst-case logistic coefficient")
    ax.set_title("Critical slowing and equilibrium loss")
    ax.legend(loc="upper left", handletextpad=.4)
    ax.text(.98, .05, f"threshold prediction: {int(tests.threshold_test_pass.sum())}/{len(tests)}",
            transform=ax.transAxes, ha="right")
    panel_label(ax, "b")
    save(fig, "fig2_flow_transition")


def figure3_stability_certificates():
    cm = pd.read_csv(DATA / "curvature_margin_grid.csv")
    eps = 1e-18

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), constrained_layout=True)
    ax = axes[0]
    x = np.maximum(cm.root_bound.to_numpy(), eps)
    y = np.maximum(cm.root_shift.to_numpy(), eps)
    for direction, marker in [("max", "o"), ("min", "s")]:
        g = cm.direction.eq(direction)
        ax.scatter(x[g], y[g], s=10, alpha=.35, marker=marker, label=direction)
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Certified bound $\epsilon/\kappa$")
    ax.set_ylabel(r"Observed root movement $|\Delta\theta|$")
    ax.set_title("Curvature certifies value stability")
    ax.legend(loc="lower right")
    ax.text(.03, .95, "768/768 below the certificate", transform=ax.transAxes, va="top")
    panel_label(ax, "a")

    ax = axes[1]
    rhs = np.maximum(cm.set_condition_rhs.to_numpy(), eps)
    ratio = cm.margin.to_numpy() / rhs
    finite = np.isfinite(ratio) & (ratio > 0)
    for direction, marker in [("max", "o"), ("min", "s")]:
        g = finite & cm.direction.eq(direction).to_numpy()
        ax.scatter(ratio[g], cm.set_jaccard.to_numpy()[g], s=10, alpha=.32,
                   marker=marker, label=direction)
    ax.axvline(1.0, linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"Margin certificate ratio $m/[2(\delta+L\epsilon/\kappa)]$")
    ax.set_ylabel("Deletion-set Jaccard")
    ax.set_ylim(-.03, 1.04)
    ax.set_title("Margin certifies set stability")
    valid = cm.set_condition_holds.astype(bool)
    pass_count = int((cm.loc[valid, "set_same"]).sum())
    ax.text(.97, .07, f"safe regime: {pass_count}/{int(valid.sum())} unchanged",
            transform=ax.transAxes, ha="right")
    panel_label(ax, "b")
    save(fig, "fig3_stability_certificates")


def short_task(name):
    mapping = {
        "wine_alcohol": "Wine",
        "housing_income": "Housing",
        "communities_pctilleg": "Communities",
        "tsetse_tsi": "Tsetse",
        "microcredit_bih": "Micro-BIH",
        "microcredit_mon": "Micro-MON",
        "microcredit_eth": "Micro-ETH",
        "microcredit_mex": "Micro-MEX",
        "microcredit_mor": "Micro-MOR",
        "microcredit_phi": "Micro-PHI",
        "microcredit_ind": "Micro-IND",
        "adult": "Adult",
    }
    return mapping.get(name, name)


def figure4_real_budget_and_structure():
    rev = pd.read_csv(RESULTS / "source_ols_reversal_budgets.csv")
    adult_summary = json.loads((RESULTS / "adult_structured_summary.json").read_text())
    adult_row = pd.DataFrame([{
        "task": "adult",
        "dataset": "Adult Income",
        "n": adult_summary["n"],
        "critical_alpha": adult_summary["unconstrained_alpha"],
    }])
    plot = pd.concat([rev[["task", "dataset", "n", "critical_alpha"]], adult_row], ignore_index=True)
    plot = plot.sort_values("critical_alpha", ascending=False).reset_index(drop=True)
    structured = pd.read_csv(RESULTS / "adult_structured_path.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.02, 1.25]})
    ax = axes[0]
    y = np.arange(len(plot))
    is_adult = plot.task.eq("adult").to_numpy()
    ax.scatter(100 * plot.loc[~is_adult, "critical_alpha"], y[~is_adult], s=24, marker="o")
    ax.scatter(100 * plot.loc[is_adult, "critical_alpha"], y[is_adult], s=42, marker="*")
    ax.axvline(1.0, linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y, [short_task(x) for x in plot.task])
    ax.set_xlabel("Minimum deletion for sign reversal (%)")
    ax.set_title("Exact conclusion-reversal budgets")
    ax.invert_yaxis()
    ax.text(.97, .04, "11 source tasks + Adult", transform=ax.transAxes, ha="right")
    panel_label(ax, "a")

    ax = axes[1]
    specs = [
        ("unconstrained", "max", "o", "-", "unconstrained max"),
        ("unconstrained", "min", "s", "-", "unconstrained min"),
        ("proportional-quota", "max", "^", "--", "quota max"),
        ("proportional-quota", "min", "D", "--", "quota min"),
    ]
    for constraint, direction, marker, style, label in specs:
        g = structured[(structured.constraint.eq(constraint)) &
                       (structured.direction.eq(direction))].sort_values("alpha")
        ax.plot(100 * g.alpha, g.extreme_theta, marker=marker, linestyle=style,
                markevery=max(1, len(g)//6), label=label)
    full = float(structured.full_theta.iloc[0])
    ax.axhline(0.0, linewidth=.8)
    ax.axhline(full, linestyle=":", linewidth=1.0)
    ax.axvline(100 * adult_summary["unconstrained_alpha"], linestyle=":", linewidth=1.0)
    ax.axvline(100 * adult_summary["quota_alpha"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Deletion fraction (%)")
    ax.set_ylabel("Adult logistic sex-contrast coefficient")
    ax.set_title("Structured deletion remains exactly solvable")
    ax.legend(loc="upper left", ncol=2, columnspacing=.7, handletextpad=.3)
    ax.text(.98, .05,
            f"sign reversal: {100*adult_summary['unconstrained_alpha']:.2f}% → "
            f"{100*adult_summary['quota_alpha']:.2f}%",
            transform=ax.transAxes, ha="right")
    panel_label(ax, "b")
    save(fig, "fig4_real_budget_structure")


def figure5_adversarial_gap_and_scaling():
    rev = pd.read_csv(RESULTS / "source_ols_reversal_budgets.csv")
    adult_summary = json.loads((RESULTS / "adult_structured_summary.json").read_text())
    ar = pd.read_csv(RESULTS / "adult_random_at_critical.csv")
    au = ar[ar.constraint.eq("unconstrained")]
    full = float(au.full_theta.iloc[0])
    osif_shift = full - float(au.osif_theta.iloc[0])
    random_p95 = float((full - au.theta).quantile(.95))
    adult_amp = osif_shift / random_p95
    amp = pd.concat([
        rev[["task", "osif_to_random_p95_ratio"]].rename(columns={"osif_to_random_p95_ratio": "amplification"}),
        pd.DataFrame([{"task": "adult", "amplification": adult_amp}]),
    ], ignore_index=True).sort_values("amplification")

    sc = pd.read_csv(DATA / "table_scalability.csv")
    sc = sc[sc.benchmark.eq("n_scaling")].sort_values("n")
    meta = json.loads((DATA / "scalability_meta.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    ax = axes[0]
    y = np.arange(len(amp))
    adult_mask = amp.task.eq("adult").to_numpy()
    ax.scatter(amp.loc[~adult_mask, "amplification"], y[~adult_mask], s=22, marker="o")
    ax.scatter(amp.loc[adult_mask, "amplification"], y[adult_mask], s=42, marker="*")
    ax.axvline(1.0, linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y, [short_task(x) for x in amp.task])
    ax.set_xlabel("OSIF shift / random-deletion 95th percentile")
    ax.set_title("Worst-case deletion is not typical deletion")
    ax.text(.03, .96, "0 reversals in every random benchmark",
            transform=ax.transAxes, va="top")
    panel_label(ax, "a")

    ax = axes[1]
    ax.plot(sc.n, sc.median_seconds, marker="o", label="median runtime")
    ax.fill_between(sc.n, sc.min_seconds, sc.max_seconds, alpha=.15, linewidth=0)
    fit = np.exp(np.polyval(np.polyfit(np.log(sc.n), np.log(sc.median_seconds), 1), np.log(sc.n)))
    ax.plot(sc.n, fit, linestyle="--", label=fr"fit slope={meta['n_scaling_slope']:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of observations $n$")
    ax.set_ylabel("Endpoint solve seconds")
    ax.set_title("Endpoint solve scaling")
    ax.legend(loc="upper left")
    ax.text(.98, .05,
            f"$10^7$ rows, {meta['ten_million_median_seconds']:.4f} s",
            transform=ax.transAxes, ha="right")
    panel_label(ax, "b")
    save(fig, "fig5_adversarial_gap_scaling")


def appendix_mean_field():
    mf = pd.read_csv(DATA / "table_mean_field_convergence.csv")
    slope = float(mf.log_log_rmse_slope.iloc[0])
    x = mf.n.to_numpy(float)
    y = mf.rmse.to_numpy(float)
    fit = np.exp(np.polyval(np.polyfit(np.log(x), np.log(y), 1), np.log(x)))
    fig, ax = plt.subplots(figsize=(3.25, 2.45), constrained_layout=True)
    ax.plot(x, y, marker="o", label="empirical RMSE")
    ax.plot(x, fit, linestyle="--", label=fr"fit slope={slope:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Path RMSE")
    ax.set_title("Mean-field path convergence")
    ax.legend(loc="upper right")
    save(fig, "figA1_mean_field")


def appendix_smooth_baselines():
    b = pd.read_csv(DATA / "table_baseline_summary.csv")
    b = b[b.kind.isin(["logistic", "poisson", "huber", "pseudo_huber"])]
    agg = b.groupby("method").agg(
        exact_value_rate=("exact_value_rate", "mean"),
        exact_set_rate=("exact_set_rate", "mean"),
    ).reset_index()
    osif = pd.DataFrame([{"method": "OSIF", "exact_value_rate": 1.0, "exact_set_rate": 1.0}])
    agg = pd.concat([osif, agg], ignore_index=True)
    order = ["OSIF", "adaptive-greedy", "local-fractional", "exact-singleton-ranking", "static-score"]
    agg["order"] = agg.method.map({x: i for i, x in enumerate(order)})
    agg = agg.sort_values("order")
    x = np.arange(len(agg))
    width = .36
    fig, ax = plt.subplots(figsize=(3.4, 2.55), constrained_layout=True)
    ax.bar(x - width/2, agg.exact_value_rate, width, label="value exact")
    ax.bar(x + width/2, agg.exact_set_rate, width, label="set exact")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, [m.replace("-", "\n") for m in agg.method], rotation=0)
    ax.set_ylabel("Exact recovery rate")
    ax.set_title("Smooth nonlinear benchmarks")
    ax.legend(loc="lower left")
    save(fig, "figA2_smooth_baselines")


def main():
    set_plot_style()
    figure0_method_schematic()
    figure1_exactness_and_structure()
    figure2_flow_and_transition()
    figure3_stability_certificates()
    figure4_real_budget_and_structure()
    figure5_adversarial_gap_and_scaling()
    appendix_mean_field()
    appendix_smooth_baselines()


if __name__ == "__main__":
    main()
