#!/usr/bin/env python3
"""Reproduce the paired CoMF analysis from the supplied run-level SUMO counts.

Inputs are never modified. Outputs include a complete cell-level audit, compact
manuscript tables, alternative ratio intervals, a negative-binomial random-
intercept sensitivity analysis, and revised figures.

v02 changes two things relative to v01:

  1. The archived count input is read from ``data/processed/archived_conflict_counts.v01.csv``,
     which is the copy shipped in this repository (byte-identical to the
     original archive file, SHA-256
     99014434a7945e42ab21d38d05c75724131b3c9a19b424d09a7c742f5a2b9968).
     v01 pointed at ``source_archive/sumo_output/...``, a path that does not
     exist in the public repository, so the script aborted on the first read.

  2. The encounter-level value figure (manuscript Figure 1) is regenerated in
     the revised form: the recording-threshold annotation carries its unit,
     the tail-panel vertical axes use plain numeric labels at the selected
     logarithmic ticks instead of 10^k exponent notation, the vertical-axis
     labels carry the measure units, and the file is written at 300 dpi.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "archived_conflict_counts.v01.csv"
# Fall back to the original archive layout when the script is run inside the
# full working tree rather than inside the public repository.
if not DATA.exists():
    _alt = ROOT / "source_archive" / "sumo_output" / \
        "separate_processing_conflict_counts_20260201_102641.csv"
    if _alt.exists():
        DATA = _alt
OUT = ROOT / "analysis" / "outputs"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SCENARIOS = [f"S{i}" for i in range(1, 8)]
TYPES = ["total", "rear_end", "crossing", "merging_diverging"]
REFERENCE = {"TTC": 1.5, "DRAC": 3.4, "PET": 1.5}
DIAGNOSTIC = {"TTC": 2.5, "DRAC": 3.4, "PET": 1.5}

# Colorblind-accessible palettes used consistently across all empirical figures.
METRIC_COLORS = {"TTC": "#0072B2", "DRAC": "#D55E00", "PET": "#009E73"}
SCENARIO_COLORS = {
    "S0": "#9E9E9E", "S1": "#0072B2", "S2": "#D55E00", "S3": "#009E73",
    "S4": "#CC79A7", "S5": "#E69F00", "S6": "#56B4E9", "S7": "#000000",
}
CONFLICT_TYPE_COLORS = {
    "rear_end": "#0072B2", "crossing": "#D55E00", "merging_diverging": "#009E73",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "figure.titlesize": 12.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def polish_axis(ax, grid_axis="y"):
    """Apply the shared publication style without changing plotted values."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.6, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fieller_interval(mt, mb, vt, vb, cov, n, crit):
    """Fieller set for treatment mean / baseline mean, allowing covariance.

    Returns finite lower/upper limits where the usual bounded condition holds.
    Other cases are encoded as NaN and a status string, not silently truncated.
    """
    q = crit * crit
    A = mb * mb - q * vb / n
    B = -2.0 * mt * mb + 2.0 * q * cov / n
    C = mt * mt - q * vt / n
    disc = B * B - 4.0 * A * C
    if A > 0 and disc >= 0:
        r1 = (-B - math.sqrt(disc)) / (2.0 * A)
        r2 = (-B + math.sqrt(disc)) / (2.0 * A)
        return min(r1, r2), max(r1, r2), "bounded"
    if disc < 0 and A < 0:
        return -math.inf, math.inf, "all_real"
    return math.nan, math.nan, "unbounded_or_disjoint"


def paired_bootstrap(a, b, B=10_000, seed=0):
    """Percentile CI for mean(b*)/mean(a*) after resampling run pairs."""
    rng = np.random.default_rng(seed)
    n = len(a)
    # Chunking controls memory while preserving deterministic output.
    ratios = np.empty(B, dtype=float)
    done = 0
    while done < B:
        k = min(1000, B - done)
        idx = rng.integers(0, n, size=(k, n))
        den = a[idx].mean(axis=1)
        num = b[idx].mean(axis=1)
        ratios[done : done + k] = np.divide(num, den, out=np.full(k, np.nan), where=den != 0)
        done += k
    finite = ratios[np.isfinite(ratios)]
    if len(finite) < 0.95 * B:
        return math.nan, math.nan
    return tuple(np.quantile(finite, [0.025, 0.975]))


def cell_stats(a, b, bootstrap_seed):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    assert len(b) == n
    mb, mt = a.mean(), b.mean()
    vb, vt = a.var(ddof=1), b.var(ddof=1)
    cov = np.cov(a, b, ddof=1)[0, 1]
    rb = np.std(a, ddof=1)
    rt = np.std(b, ddof=1)
    corr = cov / (rb * rt) if rb > 0 and rt > 0 else math.nan
    row = dict(n=n, base_mean=mb, treatment_mean=mt, base_var=vb, treatment_var=vt,
               covariance=cov, correlation=corr, base_zero_fraction=np.mean(a == 0),
               treatment_zero_fraction=np.mean(b == 0))
    if mb <= 0:
        row.update(comf=math.nan, se_unpaired=math.nan, se_paired=math.nan,
                   vrf=math.nan, precision_budget_multiplier=math.nan,
                   delta_lo=math.nan, delta_hi=math.nan, log_lo=math.nan,
                   log_hi=math.nan, fieller_lo=math.nan, fieller_hi=math.nan,
                   fieller_status="undefined_zero_denominator", bootstrap_lo=math.nan,
                   bootstrap_hi=math.nan)
        return row
    ratio = mt / mb
    var_u = ratio * ratio * (vt / (n * mt * mt) + vb / (n * mb * mb)) if mt > 0 else math.nan
    var_p = ratio * ratio * (vt / (n * mt * mt) + vb / (n * mb * mb) - 2 * cov / (n * mt * mb)) if mt > 0 else math.nan
    # Algebraically stable form when treatment mean is zero.
    if mt == 0:
        var_p = vt / (n * mb * mb)
    if np.isfinite(var_p) and var_p < 0 and var_p > -1e-14:
        var_p = 0.0
    se_u = math.sqrt(var_u) if np.isfinite(var_u) and var_u >= 0 else math.nan
    se_p = math.sqrt(var_p) if np.isfinite(var_p) and var_p >= 0 else math.nan
    crit = student_t.ppf(0.975, n - 1)
    d_lo, d_hi = ratio - crit * se_p, ratio + crit * se_p
    if mt > 0:
        se_log = math.sqrt(vt / (n * mt * mt) + vb / (n * mb * mb) - 2 * cov / (n * mt * mb))
        l_lo, l_hi = math.exp(math.log(ratio) - crit * se_log), math.exp(math.log(ratio) + crit * se_log)
    else:
        l_lo = l_hi = math.nan
    f_lo, f_hi, f_status = fieller_interval(mt, mb, vt, vb, cov, n, crit)
    bs_lo, bs_hi = paired_bootstrap(a, b, seed=bootstrap_seed) if mt > 0 else (math.nan, math.nan)
    vrf = var_p / var_u if np.isfinite(var_u) and var_u > 0 else math.nan
    budget = 1.0 / vrf if np.isfinite(vrf) and vrf > 0 else math.nan
    row.update(comf=ratio, se_unpaired=se_u, se_paired=se_p, vrf=vrf,
               precision_budget_multiplier=budget, delta_lo=d_lo, delta_hi=d_hi,
               log_lo=l_lo, log_hi=l_hi, fieller_lo=f_lo, fieller_hi=f_hi,
               fieller_status=f_status, bootstrap_lo=bs_lo, bootstrap_hi=bs_hi)
    return row


def approx_hessian(x, fun, rel_step=2e-4):
    """Central finite-difference Hessian for the four-parameter GLMM."""
    x = np.asarray(x, dtype=float)
    m = len(x)
    h = rel_step * np.maximum(1.0, np.abs(x))
    H = np.empty((m, m), dtype=float)
    f0 = fun(x)
    for i in range(m):
        ei = np.zeros(m); ei[i] = h[i]
        H[i, i] = (fun(x + ei) - 2.0 * f0 + fun(x - ei)) / (h[i] ** 2)
        for j in range(i):
            ej = np.zeros(m); ej[j] = h[j]
            H[i, j] = H[j, i] = (fun(x + ei + ej) - fun(x + ei - ej)
                                   - fun(x - ei + ej) + fun(x - ei - ej)) / (4.0 * h[i] * h[j])
    return H


def nb2_logpmf(y, mu, alpha):
    # NB2: Var(Y|b)=mu+alpha*mu^2. Alpha approaches Poisson at zero.
    size = 1.0 / alpha
    return (gammaln(y + size) - gammaln(size) - gammaln(y + 1)
            + size * (math.log(size) - np.log(size + mu))
            + y * (np.log(mu) - np.log(size + mu)))


def fit_nb_random_intercept(base, treatment, nodes=30):
    """NB2 log-link GLMM with a seed random intercept, fitted by GH quadrature.

    y_ij | u_i ~ NB2(mu_ij, alpha), log(mu_ij)=beta0+beta1*T_ij+u_i,
    u_i ~ N(0, sigma^2). exp(beta1) is the conditional and marginal mean ratio
    because the same random-effect distribution multiplies both scenarios.
    """
    base = np.asarray(base, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    x, w = hermgauss(nodes)
    logw = np.log(w) - 0.5 * math.log(math.pi)
    tiny = 1e-8

    def nll(par):
        beta0, beta1, log_alpha, log_sigma = par
        alpha = math.exp(log_alpha)
        sigma = math.exp(log_sigma)
        bnodes = math.sqrt(2.0) * sigma * x
        mu0 = np.exp(np.clip(beta0 + bnodes, -30, 30))
        mu1 = np.exp(np.clip(beta0 + beta1 + bnodes, -30, 30))
        ll0 = nb2_logpmf(base[:, None], mu0[None, :], alpha)
        ll1 = nb2_logpmf(treatment[:, None], mu1[None, :], alpha)
        lli = logsumexp(logw[None, :] + ll0 + ll1, axis=1)
        if not np.all(np.isfinite(lli)):
            return 1e100
        return -float(lli.sum())

    m0, m1 = max(base.mean(), tiny), max(treatment.mean(), tiny)
    pooled = np.r_[base, treatment]
    # Conservative moment starts; bounded away from zero for numerical stability.
    alpha0 = max((pooled.var(ddof=1) - pooled.mean()) / max(pooled.mean() ** 2, tiny), 0.01)
    corr = np.corrcoef(base, treatment)[0, 1] if base.std() > 0 and treatment.std() > 0 else 0.1
    sigma0 = math.sqrt(max(math.log1p(max(corr, 0.01) * pooled.var() / max(m0 * m1, tiny)), 0.001))
    start = np.array([math.log(m0) - 0.5 * sigma0**2, math.log(m1 / m0), math.log(alpha0), math.log(sigma0)])
    bounds = [(-15, 15), (-8, 8), (-12, 4), (-8, 3)]
    fit = minimize(nll, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000, "ftol": 1e-10})
    if not fit.success:
        warnings.warn(f"NB GLMM did not fully converge: {fit.message}")
    try:
        H = approx_hessian(fit.x, nll)
        vc = np.linalg.inv(H)
        se_b1 = math.sqrt(vc[1, 1]) if vc[1, 1] > 0 else math.nan
    except Exception:
        se_b1 = math.nan
    crit = 1.959963984540054
    ratio = math.exp(fit.x[1])
    lo = math.exp(fit.x[1] - crit * se_b1) if np.isfinite(se_b1) else math.nan
    hi = math.exp(fit.x[1] + crit * se_b1) if np.isfinite(se_b1) else math.nan
    return dict(nbmm_comf=ratio, nbmm_lo=lo, nbmm_hi=hi, nbmm_se_log=se_b1,
                nbmm_alpha=math.exp(fit.x[2]), nbmm_seed_sd=math.exp(fit.x[3]),
                nbmm_converged=bool(fit.success), nbmm_nll=float(fit.fun),
                nbmm_message=str(fit.message))


def fmt(x, digits=3):
    return "--" if not np.isfinite(x) else f"{x:.{digits}f}"


def plot_event_value_distributions():
    """Plot pooled encounter-level SSM value distributions from the external archive.

    These are conditional on the SUMO conflict-selection OR gate: an encounter is
    present because at least one of PET<=5 s, min TTC<=3 s, or max DRAC>=3 m/s^2
    breached. Axes are limited to a stated range so the long numerical tail is
    reported rather than allowed to compress the body of the distribution.
    """
    # The encounter-level cache lives in the separate dataset record, not in
    # this repository. Search the documented locations and skip the figure
    # when it is absent, rather than failing the whole run.
    candidates = [
        ROOT / "verification" / "outputs" / "ssm_events.parquet",
        ROOT / "data" / "processed" / "ssm_events.parquet",
        ROOT.parent / "verification" / "outputs" / "ssm_events.parquet",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        print("skipping value figures: ssm_events.parquet not present in any of "
              + ", ".join(str(p) for p in candidates))
        return []

    limits = {"TTC": (0.0, 5.0, "TTC (s)", "s"),
              "DRAC": (0.0, 4.5, "DRAC (m/s$^2$)", "m/s$^2$"),
              "PET": (0.0, 5.0, "PET (s)", "s")}
    recording = {"TTC": 3.0, "DRAC": 3.0, "PET": 5.0}
    order = ["TTC", "DRAC", "PET"]
    panels = ["a", "b", "c", "d", "e", "f"]
    made = []

    samples = {}
    for metric in order:
        df = pd.read_parquet(src, columns=["metric", "value"])
        v = df.loc[df.metric == metric, "value"].to_numpy()
        if v.size:
            samples[metric] = v
    if not samples:
        return made

    # One full-page figure: three measure rows (TTC, DRAC, PET), each pairing the
    # in-range histogram with a percentile view of the tail beyond the axis limit.
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 9.5),
                             gridspec_kw={"width_ratios": [2.3, 1.0], "hspace": 0.42})

    for row, metric in enumerate(order):
        lo, hi, xlabel, unit = limits[metric]
        v = samples.get(metric)
        if v is None:
            continue
        total = v.size
        ax, ax_tail = axes[row]

        in_range = v[(v >= lo) & (v <= hi)]
        ax.hist(in_range, bins=90, range=(lo, hi), color=METRIC_COLORS[metric],
                edgecolor="white", linewidth=0.25)
        ax.axvline(recording[metric], color="black", linestyle="--", linewidth=1.2)
        # PET's recording threshold (5.0 s) coincides exactly with its display limit,
        # so the dashed line landed on the right spine and its label crowded the
        # neighbouring panel. Pad only the axis when the threshold sits at the edge;
        # the histogram range and the "beyond limit" count still use the true hi.
        span = hi - lo
        x_hi = hi + span * 0.045 if recording[metric] >= hi - span * 0.045 else hi
        ax.set_xlim(lo, x_hi)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Encounters")
        beyond = int((v > hi).sum())
        ax.set_title(f"{metric} within display range: {total:,} encounters, "
                     f"{100 * beyond / total:.2f}% beyond limit")
        # The annotation carries the unit of the measure it refers to, on two
        # lines, with an opaque background: the threshold line and the histogram
        # bars were drawn over it, so in panel (c) the unit was read as hidden
        # ("recording threshold 3"). Two lines shorten the text and the box keeps
        # it legible over any bar height.
        ax.text(0.98, 0.96, f"recording threshold\n{recording[metric]:g} {unit}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                linespacing=1.2,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        ax.text(0.015, 0.96, f"({panels[row * 2]})", transform=ax.transAxes,
                ha="left", va="top", fontsize=11.0, fontweight="bold")
        polish_axis(ax)

        qs = np.array([50, 75, 90, 95, 99, 99.9, 99.99, 100.0])
        vals = np.percentile(v, qs)
        ax_tail.plot(qs, np.maximum(vals, 1e-3), "o-", color=METRIC_COLORS[metric],
                     markersize=4.5)
        ax_tail.set_yscale("log")
        # Plain numeric labels at the selected logarithmic ticks rather than the
        # 10^k exponent notation, which the reviewer flagged as awkward.
        plain = mtick.FuncFormatter(lambda value, _pos: f"{value:g}")
        ax_tail.yaxis.set_major_formatter(plain)
        ax_tail.yaxis.set_minor_formatter(mtick.NullFormatter())
        ax_tail.set_xlabel("Percentile")
        # The vertical-axis label carries the measure unit.
        ax_tail.set_ylabel(f"{metric} value ({unit})")
        ax_tail.set_title(f"{metric} upper tail")
        ax_tail.grid(True, which="both", linewidth=0.4, alpha=0.45)
        ax_tail.axhline(recording[metric], color="black", linestyle="--", linewidth=1.0)
        ax_tail.text(0.015, 0.96, f"({panels[row * 2 + 1]})", transform=ax_tail.transAxes,
                     ha="left", va="top", fontsize=11.0, fontweight="bold")
        polish_axis(ax_tail)

    # fig.suptitle("Pooled de-duplicated encounter-level SSM value distributions, "
    # "conditional on the conflict-selection gate",
    # fontsize=11.5, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.985, top=1.0, bottom=0.055,
                        hspace=0.46, wspace=0.20)

    name = "event_value_distributions.png"
    # bbox_inches="tight" is required here: this is the only figure saved without it, so
    # raising subplots_adjust(top=1.0) after removing the suptitle pushed the top row of
    # panels past the canvas edge and clipped it (17.6% border ink). Tight bbox crops to the
    # drawn artists, which reclaims the title band without clipping.
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    made.append(name)
    print(f"wrote {name}: {len(samples)} measures, {len(panels)} panels")

    return made


def make_latex_table(df, path, type_table=False):
    lines = ["% Auto-generated by analysis/reanalyse_ssm.py; do not edit by hand.",
             r"\begin{tabular}{llrrrrrr}", r"\toprule"]
    if type_table:
        lines += [r"Measure & Scenario/type & $\bar N_b$ & $\bar N_t$ & CoMF & $\hat r$ & $SE_P/SE_U$ & $1/VRF$ \\", r"\midrule"]
    else:
        lines += [r"Measure & Scenario & $\bar N_b$ & $\bar N_t$ & CoMF & $\hat r$ & $SE_P/SE_U$ & $1/VRF$ \\", r"\midrule"]
    for _, r in df.iterrows():
        measure = f"{r.metric} {r.threshold:g}"
        scen = r.scenario if not type_table else f"{r.scenario}/{r.conflict_type.replace('_', '-')}"
        ser = math.sqrt(r.vrf) if np.isfinite(r.vrf) and r.vrf >= 0 else math.nan
        lines.append(f"{measure} & {scen} & {fmt(r.base_mean,2)} & {fmt(r.treatment_mean,2)} & {fmt(r.comf)} & {fmt(r.correlation)} & {fmt(ser)} & {fmt(r.precision_budget_multiplier,2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    d = pd.read_csv(DATA)
    expected_cols = {"scenario", "run_id", "metric", "threshold", "conflict_type", "filtered", "count"}
    assert set(d.columns) == expected_cols
    assert d["scenario"].nunique() == 8
    assert d.groupby("scenario")["run_id"].nunique().eq(100).all()
    run_sets = d.groupby("scenario")["run_id"].apply(lambda x: frozenset(x.unique()))
    assert run_sets.nunique() == 1  # identical identifier set in all scenarios
    assert not d.duplicated(["scenario", "run_id", "metric", "threshold", "conflict_type", "filtered"]).any()
    # Verify total count identity for every row-group.
    p = d.pivot(index=["scenario", "run_id", "metric", "threshold", "filtered"], columns="conflict_type", values="count")
    total_error = p["total"] - p[["rear_end", "crossing", "merging_diverging"]].sum(axis=1)
    assert (total_error == 0).all()

    filt = d[d["filtered"] == True].copy()  # noqa: E712
    wide = filt.pivot(index="run_id", columns=["scenario", "metric", "threshold", "conflict_type"], values="count")
    rows = []
    k = 0
    for metric in sorted(filt.metric.unique()):
        for threshold in sorted(filt.loc[filt.metric == metric, "threshold"].unique()):
            for ctype in TYPES:
                base = wide[("S0", metric, threshold, ctype)].to_numpy()
                for scenario in SCENARIOS:
                    treat = wide[(scenario, metric, threshold, ctype)].to_numpy()
                    row = dict(metric=metric, threshold=float(threshold), conflict_type=ctype, scenario=scenario, filtered=True)
                    row.update(cell_stats(base, treat, bootstrap_seed=20260201 + k))
                    rows.append(row)
                    k += 1
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "all_paired_statistics.csv", index=False)

    # Compact reference-threshold total table.
    ref = stats[(stats.conflict_type == "total") & stats.apply(lambda r: r.threshold == REFERENCE[r.metric], axis=1)].copy()
    ref["metric_order"] = ref.metric.map({"TTC": 0, "DRAC": 1, "PET": 2})
    ref = ref.sort_values(["metric_order", "scenario"]).drop(columns="metric_order")
    ref.to_csv(OUT / "reference_threshold_total.csv", index=False)
    make_latex_table(ref, TAB / "reference_threshold_total.tex")

    # Conflict-type analysis at thresholds with informative type counts.
    typ = stats[stats.apply(lambda r: r.threshold == DIAGNOSTIC[r.metric], axis=1)].copy()
    typ = typ[(typ.conflict_type != "total") & (typ.base_mean > 0)]
    typ["metric_order"] = typ.metric.map({"TTC": 0, "DRAC": 1, "PET": 2})
    typ["type_order"] = typ.conflict_type.map({"rear_end": 0, "crossing": 1, "merging_diverging": 2})
    typ = typ.sort_values(["metric_order", "scenario", "type_order"]).drop(columns=["metric_order", "type_order"])
    typ.to_csv(OUT / "diagnostic_threshold_by_conflict_type.csv", index=False)
    make_latex_table(typ, TAB / "diagnostic_threshold_by_conflict_type.tex", type_table=True)

    # Alternative methods at reference thresholds. Fit one NB random-intercept model per cell.
    alt_rows = []
    for _, r in ref.iterrows():
        base = wide[("S0", r.metric, r.threshold, "total")].to_numpy()
        treat = wide[(r.scenario, r.metric, r.threshold, "total")].to_numpy()
        nb = fit_nb_random_intercept(base, treat)
        z = r.to_dict()
        z.update(nb)
        alt_rows.append(z)
    alt = pd.DataFrame(alt_rows)
    alt.to_csv(OUT / "alternative_interval_comparison.csv", index=False)

    # Audit the originally criticized naive significance labels (TTC 2.5, DRAC 3.4).
    old_primary = stats[(stats.conflict_type == "total") & (((stats.metric == "TTC") & (stats.threshold == 2.5)) | ((stats.metric == "DRAC") & (stats.threshold == 3.4)))].copy()
    crit = student_t.ppf(0.975, 99)
    old_primary["se_naive"] = old_primary.se_unpaired * 10.0
    old_primary["naive_lo"] = old_primary.comf - crit * old_primary.se_naive
    old_primary["naive_hi"] = old_primary.comf + crit * old_primary.se_naive
    old_primary["naive_excludes_one"] = (old_primary.naive_lo > 1) | (old_primary.naive_hi < 1)
    old_primary.to_csv(OUT / "naive_label_audit.csv", index=False)

    # Figure 1: pairing gain vs observed correlation over all analyzable total-count cells.
    q = stats[(stats.conflict_type == "total") & np.isfinite(stats.vrf) & np.isfinite(stats.correlation)].copy()
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    markers = {"TTC": "o", "DRAC": "s", "PET": "^"}
    for metric in ["TTC", "DRAC", "PET"]:
        g = q[q.metric == metric]
        ax.scatter(g.correlation, g.vrf, s=38, alpha=0.82, edgecolor="white", linewidth=0.55,
                   c=METRIC_COLORS[metric], marker=markers[metric], label=metric, zorder=3)
    xx = np.linspace(min(-0.2, q.correlation.min() - 0.03), max(0.95, q.correlation.max() + 0.03), 200)
    ax.plot(xx, 1 - xx, color="0.15", linestyle="--", linewidth=1.25,
            label=r"equal relative dispersion: $VRF=1-\hat r$")
    ax.axhline(1, color="0.45", linewidth=0.8)
    ax.set(
        xlabel=r"seed-matched count correlation $\hat r$",
        ylabel=r"variance ratio $VRF=\widehat{\mathrm{Var}}_P/\widehat{\mathrm{Var}}_U$",
        # title="Observed pairing gain across measures and thresholds",
        # Whole-figure title removed: it restates the LaTeX caption. This was set through
        # ax.set(title=...), not fig.suptitle, so a suptitle-only search misses it.
    )
    polish_axis(ax, grid_axis="both")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "vrf_vs_correlation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: total-count threshold sensitivity; values above/below 1 deliberately shown.
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 4.2), sharey=True)
    for panel, (ax, metric) in enumerate(zip(axes, ["TTC", "DRAC", "PET"])):
        g = stats[(stats.conflict_type == "total") & (stats.metric == metric) & (stats.base_mean > 0)].copy()
        # Markers only, and ticks only at thresholds that were actually simulated.
        # TTC and DRAC were probed on 3-point grids (1.0/1.5/2.5 and 3.4/4.0/4.5)
        # while PET has 6. A connecting line plus auto-ticks implied a measured
        # response curve at 0.5-unit resolution and drew phantom ticks at
        # unprobed thresholds (TTC 2.0; DRAC 3.75 and 4.25). Plotting the
        # sampled points alone keeps the sampling asymmetry visible.
        simulated = sorted(g.threshold.unique())
        for scenario in SCENARIOS:
            z = g[g.scenario == scenario].sort_values("threshold")
            ax.plot(z.threshold, z.comf, ls="none", color=SCENARIO_COLORS[scenario],
                    marker="o", markersize=4.6, label=scenario)
        ax.axhline(1, color="0.20", linestyle="--", linewidth=0.9)
        ax.set_xticks(simulated)
        # One decimal throughout: every simulated threshold is a one-decimal value,
        # and a %g-style format would print 4.0 as "4" beside 3.4 and 4.5.
        ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
        ax.set_title(metric, fontweight="semibold")
        ax.set_xlabel("threshold (s)" if metric != "DRAC" else r"threshold (m/s$^2$)")
        ax.text(0.02, 0.96, f"({chr(97 + panel)})", transform=ax.transAxes,
                ha="left", va="top", fontweight="semibold")
        polish_axis(ax, grid_axis="both")
    axes[0].set_ylabel("total-count CoMF")
    axes[0].set_ylim(0.58, 1.98)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    # fig.suptitle("Threshold sensitivity: direction and magnitude are measure-dependent", y=0.995)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "threshold_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Conflict-type decomposition at the three diagnostic thresholds. PET is
    # included for completeness with Figure 2 and Table 5; because only the
    # crossing type has a positive baseline count under PET, that panel carries
    # a single series, which is itself the finding.
    sel = stats[((stats.metric == "TTC") & (stats.threshold == 2.5))
                | ((stats.metric == "DRAC") & (stats.threshold == 3.4))
                | ((stats.metric == "PET") & (stats.threshold == 1.5))]
    sel = sel[sel.conflict_type.isin(["rear_end", "crossing", "merging_diverging"]) & (sel.base_mean > 0)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.2), sharey=True)
    for panel, (ax, metric) in enumerate(zip(axes, ["TTC", "DRAC", "PET"])):
        z = sel[sel.metric == metric]
        types = [x for x in ["rear_end", "crossing", "merging_diverging"] if x in z.conflict_type.unique()]
        xloc = np.arange(7)
        width = 0.78 / max(len(types), 1)
        for j, ctype in enumerate(types):
            zz = z[z.conflict_type == ctype].set_index("scenario").loc[SCENARIOS]
            ax.bar(xloc - 0.39 + width / 2 + j * width, zz.comf, width=width,
                   color=CONFLICT_TYPE_COLORS[ctype], edgecolor="white", linewidth=0.5,
                   label=ctype.replace("_", "–"))
        ax.axhline(1, color="0.20", linestyle="--", linewidth=0.9)
        ax.set_xticks(xloc, SCENARIOS)
        ax.set_title(f"{metric} ({DIAGNOSTIC[metric]:g}{' m/s$^2$' if metric == 'DRAC' else ' s'})",
                     fontweight="semibold")
        ax.text(0.02, 0.96, f"({chr(97 + panel)})", transform=ax.transAxes,
                ha="left", va="top", fontweight="semibold")
        polish_axis(ax, grid_axis="y")
    axes[0].set_ylabel("conflict-type CoMF")
    axes[0].set_ylim(0, 1.29)
    legend_handles = [
        Patch(facecolor=CONFLICT_TYPE_COLORS[c], edgecolor="white", label=c.replace("_", "–"))
        for c in ["rear_end", "crossing", "merging_diverging"]
    ]
    fig.legend(handles=legend_handles, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.01))
    # fig.suptitle("Conflict-type decomposition explains opposing aggregate patterns", y=0.995)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "conflict_type_decomposition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figures 5--7: per-run total-count histograms at the reference thresholds.
    # Raw event-level SSM values are unavailable; these are distributions of
    # thresholded counts across the 100 matched run identifiers.
    hist_summary = []
    hist_specs = [
        ("TTC", REFERENCE["TTC"], "ttc_count_histograms.png", "TTC $\\leq$ 1.5 s"),
        ("DRAC", REFERENCE["DRAC"], "drac_count_histograms.png", "DRAC $\\geq$ 3.4 m/s$^2$"),
        ("PET", REFERENCE["PET"], "pet_count_histograms.png", "PET $\\leq$ 1.5 s"),
    ]
    for metric, threshold, filename, label in hist_specs:
        values = {
            scenario: wide[(scenario, metric, threshold, "total")].to_numpy(dtype=float)
            for scenario in ["S0"] + SCENARIOS
        }
        pooled = np.concatenate(list(values.values()))
        if metric == "TTC":
            bins = np.arange(math.floor(pooled.min()) - 0.5, math.ceil(pooled.max()) + 1.5, 1.0)
        else:
            bins = np.histogram_bin_edges(pooled, bins="fd")
            if len(bins) < 9:
                bins = np.linspace(pooled.min() - 0.5, pooled.max() + 0.5, 10)
        max_pct = 0.0
        for arr in values.values():
            heights, _ = np.histogram(arr, bins=bins)
            max_pct = max(max_pct, 100.0 * heights.max() / len(arr))
        fig, axes = plt.subplots(2, 4, figsize=(10.2, 5.0), sharex=True, sharey=True)
        axes = axes.ravel()
        base = values["S0"]
        base_weights = np.full(len(base), 100.0 / len(base))
        for j, scenario in enumerate(SCENARIOS):
            ax = axes[j]
            treat = values[scenario]
            treat_weights = np.full(len(treat), 100.0 / len(treat))
            ax.hist(base, bins=bins, weights=base_weights, color=SCENARIO_COLORS["S0"], alpha=0.38,
                    edgecolor="0.35", linewidth=0.55, label="S0")
            ax.hist(treat, bins=bins, weights=treat_weights, histtype="step",
                    color=SCENARIO_COLORS[scenario], linewidth=1.7, label=scenario)
            ax.axvline(base.mean(), color="0.30", linestyle=":", linewidth=1.05)
            ax.axvline(treat.mean(), color=SCENARIO_COLORS[scenario], linestyle="--", linewidth=1.15)
            ax.set_title(f"S0 vs {scenario}", fontweight="semibold")
            ax.set_ylim(0, max_pct * 1.12)
            polish_axis(ax, grid_axis="y")
            if j % 4 == 0:
                ax.set_ylabel("runs per bin (\\%)")
            if j >= 4:
                ax.set_xlabel("conflicts per run")
        axes[7].axis("off")
        legend_handles = [
            Patch(facecolor=SCENARIO_COLORS["S0"], edgecolor="0.35", alpha=0.38, label="S0"),
            Line2D([0], [0], color="0.15", linewidth=1.7, label="treatment"),
        ]
        axes[7].legend(handles=legend_handles, loc="upper left", frameon=False)
        axes[7].text(0.02, 0.55, "Dotted line: S0 mean\nDashed line: treatment mean",
                     transform=axes[7].transAxes, va="top", fontsize=8.8)
        # fig.suptitle(f"Per-run total-count distributions: {label}", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 1))
        for ax in axes:
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
        fig.savefig(FIG / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        for scenario, arr in values.items():
            hist_summary.append({
                "metric": metric, "threshold": threshold, "scenario": scenario,
                "n": len(arr), "mean": arr.mean(), "sd": arr.std(ddof=1),
                "min": arr.min(), "max": arr.max(),
                "variance_to_mean": arr.var(ddof=1) / arr.mean() if arr.mean() > 0 else math.nan,
            })
    pd.DataFrame(hist_summary).to_csv(OUT / "reference_count_distribution_summary.csv", index=False)

    # Figures 8--10: compact boxplots for every supplied threshold. These
    # figures retain all 100 per-run total counts for S0--S7. Panels use
    # threshold-specific y scales because count magnitudes differ sharply.
    all_threshold_summary = []
    all_threshold_specs = [
        ("TTC", sorted(d.loc[d.metric == "TTC", "threshold"].unique()),
         "ttc_all_threshold_boxplots.png", r"TTC $\leq c$"),
        ("DRAC", sorted(d.loc[d.metric == "DRAC", "threshold"].unique()),
         "drac_all_threshold_boxplots.png", r"DRAC $\geq c$"),
        ("PET", sorted(d.loc[d.metric == "PET", "threshold"].unique()),
         "pet_all_threshold_boxplots.png", r"PET $\leq c$"),
    ]
    all_scenarios = ["S0"] + SCENARIOS
    all_colors = [SCENARIO_COLORS[s] for s in all_scenarios]
    metric_seed = {"TTC": 1000, "DRAC": 2000, "PET": 3000}
    for metric, thresholds, filename, inequality_label in all_threshold_specs:
        # Choose a grid with the fewest blank cells; single-row layouts score
        # extra because four or more panels in a row become unreadably narrow.
        best = None
        for nc in (3, 2, 4, 1):
            nr = math.ceil(len(thresholds) / nc)
            blanks = nr * nc - len(thresholds)
            score = blanks * 10 + (5 if nr == 1 else 0)
            cand = (score, -nc)   # fewer columns win on ties is avoided by -nc: prefer more cols on equal score
            if best is None or cand < best[0]:
                best = (cand, (nr, nc))
        nrows, ncols = best[1]
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.9 * nrows), squeeze=False)
        axes = axes.ravel()
        for k, threshold in enumerate(thresholds):
            ax = axes[k]
            arrays = [
                wide[(scenario, metric, threshold, "total")].to_numpy(dtype=float)
                for scenario in all_scenarios
            ]
            bp = ax.boxplot(
                arrays, patch_artist=True, widths=0.55, showmeans=True, showfliers=False,
                medianprops={"color": "black", "linewidth": 1.1},
                whiskerprops={"color": "0.35", "linewidth": 0.9},
                capprops={"color": "0.35", "linewidth": 0.9},
                meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black",
                           "markersize": 3.5},
            )
            for patch, color in zip(bp["boxes"], all_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.54)
                patch.set_edgecolor("0.25")
                patch.set_linewidth(0.85)
            rng_jitter = np.random.default_rng(20261005 + metric_seed[metric] + k)
            for j, (arr, color) in enumerate(zip(arrays, all_colors), start=1):
                x = j + rng_jitter.uniform(-0.14, 0.14, size=len(arr))
                ax.scatter(x, arr, s=7, alpha=0.22, color=color, linewidths=0, zorder=1)
                q1, median, q3 = np.quantile(arr, [0.25, 0.50, 0.75])
                all_threshold_summary.append({
                    "metric": metric, "threshold": threshold, "scenario": all_scenarios[j - 1],
                    "n": len(arr), "mean": arr.mean(), "sd": arr.std(ddof=1),
                    "min": arr.min(), "q1": q1, "median": median, "q3": q3, "max": arr.max(),
                    "zero_fraction": np.mean(arr == 0),
                    "variance_to_mean": arr.var(ddof=1) / arr.mean() if arr.mean() > 0 else math.nan,
                })
            unit = "s" if metric != "DRAC" else r"m/s$^2$"
            sign = r"$\leq$" if metric != "DRAC" else r"$\geq$"
            ax.set_title(f"{metric} {sign} {threshold:g} {unit}", fontweight="semibold")
            ax.set_xticks(range(1, len(all_scenarios) + 1), all_scenarios)
            if k % ncols == 0:
                ax.set_ylabel("total conflicts per run")
            polish_axis(ax, grid_axis="y")
            pooled = np.concatenate(arrays)
            if np.all(pooled == 0):
                ax.set_ylim(-0.08, 0.55)
                ax.set_yticks([0])
                ax.text(0.5, 0.82, "all 800 counts are zero\n(CoMFs undefined)",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8.8)
        for ax in axes[len(thresholds):]:
            ax.axis("off")
        # fig.suptitle(f"Per-run total-count distributions across all supplied {metric} thresholds", y=0.995)
        fig.text(0.5, 0.008,
                 "Points: individual runs; boxes: IQR with median; diamonds: means; whiskers: 1.5×IQR. Panel y-axes differ.",
                 ha="center", fontsize=8.8)
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        fig.savefig(FIG / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    all_threshold_df = pd.DataFrame(all_threshold_summary)
    all_threshold_df.to_csv(OUT / "all_threshold_count_distribution_summary.csv", index=False)

    # Appendix longtables for all scenarios and every supplied cutoff.
    distribution_table_specs = [
        ("TTC", "TTC", r"$TTC\leq c$", "ttc_all_threshold_distribution_summary_longtable.tex", "tab:ttcdistall"),
        ("DRAC", "DRAC", r"$DRAC\geq c$", "drac_all_threshold_distribution_summary_longtable.tex", "tab:dracdistall"),
        ("PET", "PET", r"$PET\leq c$", "pet_all_threshold_distribution_summary_longtable.tex", "tab:petdistall"),
    ]
    for metric, metric_name, rule, filename, label in distribution_table_specs:
        z = all_threshold_df[all_threshold_df.metric == metric]
        unit = r"m/s$^2$" if metric == "DRAC" else "s"
        lines = [
            r"{\small",
            r"\setlength{\tabcolsep}{3.4pt}",
            r"\renewcommand{\arraystretch}{0.96}",
            r"\begin{longtable}{@{}llrrrrrrr@{}}",
            (f"\\caption{{Per-run total conflict-count summaries at all supplied {metric_name} cutoffs "
             f"({rule}). Each row summarizes 100 filtered runs.}}\\label{{{label}}}\\\\"),
            r"\toprule",
            r"Cutoff & Scenario & Mean & SD & Q1 & Median & Q3 & Range & Zero (\%)\\",
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{9}{c}{\tablename\ \thetable{}---continued}\\",
            r"\toprule",
            r"Cutoff & Scenario & Mean & SD & Q1 & Median & Q3 & Range & Zero (\%)\\",
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{9}{r}{Continued on next page}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
        for threshold in sorted(z.threshold.unique()):
            zz = z[z.threshold == threshold].set_index("scenario").loc[all_scenarios]
            for scenario, row in zz.iterrows():
                cutoff = f"{threshold:g}~{unit}"
                value_range = f"{int(row['min'])}--{int(row['max'])}"
                lines.append(
                    f"{cutoff} & {scenario} & {row['mean']:.2f} & {row['sd']:.2f} & "
                    f"{row['q1']:.2f} & {row['median']:.2f} & {row['q3']:.2f} & "
                    f"{value_range} & {100 * row['zero_fraction']:.1f}\\\\"
                )
            lines.append(r"\addlinespace")
        lines.extend([r"\end{longtable}", r"}"])
        (TAB / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")

    value_figures = plot_event_value_distributions()

    summary = {
        "input": str(DATA.relative_to(ROOT)), "input_sha256": file_sha256(DATA),
        "rows": int(len(d)), "scenarios": int(d.scenario.nunique()),
        "run_identifiers_per_scenario": 100, "all_total_rows_equal_sum_of_types": True,
        "candidate_cells": int(len(stats)),
        "finite_ratio_cells": int(np.isfinite(stats.comf).sum()),
        "candidate_total_count_cells": int((stats.conflict_type == "total").sum()),
        "finite_total_count_cells": int(((stats.conflict_type == "total") & np.isfinite(stats.comf)).sum()),
        "reference_cells": int(len(ref)), "type_diagnostic_cells": int(len(typ)),
        "reference_count_distribution_rows": int(len(hist_summary)),
        "histogram_figures": [spec[2] for spec in hist_specs],
        "histogram_scope": "Per-run thresholded total-count distributions.",
        "all_threshold_count_distribution_rows": int(len(all_threshold_summary)),
        "all_threshold_distribution_figures": [spec[2] for spec in all_threshold_specs],
        "all_threshold_distribution_scope": "All supplied thresholds, including all-zero TTC 0.5 s and DRAC 6 and 9 m/s^2 cells.",
        "naive_primary_cells_excluding_one": int(old_primary.naive_excludes_one.sum()),
        "naive_primary_cells_total": int(len(old_primary)),
        "software": {"python": __import__("sys").version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
