#!/usr/bin/env python3
"""Broad Monte Carlo coverage study for correlated count ratios.

The design deliberately spans count level, overdispersion, dependence, and run
budget rather than reproducing only the observed SUMO cells. A Gaussian copula
induces dependence; Poisson or NB2 quantiles produce the count margins.

v02 changes the coverage figure from the earlier single-row layout to the
two-row layout used in the revised manuscript: the upper row retains the
coverage panels for n=20 and n=100 and the lower row plots the corresponding
mean Fieller bounded-set fraction on the same realized-correlation axis, with
the sparsest cell annotated. The panel letters are (a) and (b) for the upper
row and (c) and (d) for the lower row. This makes the figure regenerate
byte-identically to the manuscript's Figure 6.

The grid CSV is unchanged: the same seeds, cells and replications as v01.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson, nbinom, t as student_t
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "outputs"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MEANS = [0.5, 5.0, 50.0]
VMRS = [0.25, 1.0, 2.0, 5.0]
RHO_Z = [0.0, 0.3, 0.6, 0.9]
NS = [20, 100]
TRUE_RATIO = 0.8
REPS = 2000
MASTER_SEED = 20261005

METHOD_STYLES = [
    ("coverage_unpaired", "unpaired delta", "#0072B2", "o"),
    ("coverage_paired_raw", "paired delta", "#009E73", "s"),
    ("coverage_paired_log", "paired log-ratio", "#D55E00", "^"),
    ("coverage_fieller", "Fieller", "#CC79A7", "D"),
]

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


def polish_axis(ax, grid_axis="both"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.6, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def qcount(u, mean, vmr):
    u = np.clip(u, 1e-12, 1 - 1e-12)
    if vmr == 1:
        return poisson.ppf(u, mean).astype(float)
    if vmr < 1:
        # Underdispersed margin: Binomial(K, p) with p = 1 - vmr has variance
        # = mean * (1-p). Use the smallest integer K matching the mean and set
        # p = mean / K, which yields variance = mean * (1 - p).
        from scipy.stats import binom
        K = max(1, int(round(mean / max(1e-9, 1.0 - vmr))))
        p = min(1.0, max(0.0, mean / K))
        return binom.ppf(u, K, p).astype(float)
    # NB2 with variance = mean + alpha*mean^2 = vmr*mean.
    alpha = (vmr - 1.0) / mean
    size = 1.0 / alpha
    prob = size / (size + mean)
    return nbinom.ppf(u, size, prob).astype(float)


def simulate_case(mean_b, vmr, rho_z, n, reps, rng):
    mean_t = mean_b * TRUE_RATIO
    z1 = rng.standard_normal((reps, n))
    z2 = rho_z * z1 + math.sqrt(max(0.0, 1-rho_z**2)) * rng.standard_normal((reps, n))
    b = qcount(norm.cdf(z1), mean_b, vmr)
    t = qcount(norm.cdf(z2), mean_t, vmr)
    return b, t


def evaluate(b, t):
    reps, n = b.shape
    mb, mt = b.mean(axis=1), t.mean(axis=1)
    vb, vt = b.var(axis=1, ddof=1), t.var(axis=1, ddof=1)
    cov = ((b-mb[:,None])*(t-mt[:,None])).sum(axis=1)/(n-1)
    sb, st = np.sqrt(vb), np.sqrt(vt)
    corr = np.divide(cov, sb*st, out=np.full(reps, np.nan), where=(sb*st)>0)
    valid = (mb > 0) & (mt > 0)
    ratio = np.divide(mt, mb, out=np.full(reps, np.nan), where=mb>0)
    crit = student_t.ppf(.975, n-1)

    vu = ratio**2 * (vt/(n*mt**2) + vb/(n*mb**2))
    vp = ratio**2 * (vt/(n*mt**2) + vb/(n*mb**2) - 2*cov/(n*mt*mb))
    vp = np.where((vp < 0) & (vp > -1e-12), 0, vp)
    seu, sep = np.sqrt(vu), np.sqrt(vp)
    raw_lo, raw_hi = ratio-crit*sep, ratio+crit*sep
    unp_lo, unp_hi = ratio-crit*seu, ratio+crit*seu
    selog = np.sqrt(vt/(n*mt**2) + vb/(n*mb**2) - 2*cov/(n*mt*mb))
    log_lo, log_hi = np.exp(np.log(ratio)-crit*selog), np.exp(np.log(ratio)+crit*selog)

    q = crit**2
    A = mb**2-q*vb/n
    B = -2*mt*mb+2*q*cov/n
    C = mt**2-q*vt/n
    disc = B**2-4*A*C
    bounded = valid & (A>0) & (disc>=0)
    root = np.sqrt(np.maximum(disc, 0))
    f1 = (-B-root)/(2*A)
    f2 = (-B+root)/(2*A)
    flo, fhi = np.minimum(f1,f2), np.maximum(f1,f2)
    # If Fieller's set is all real, it covers; disjoint sets are uncommon here
    # and are conservatively counted according to direct quadratic inequality.
    fieller_cover = valid & (((A*TRUE_RATIO**2+B*TRUE_RATIO+C) <= 0))

    def covrate(lo, hi):
        return np.mean((lo[valid] <= TRUE_RATIO) & (TRUE_RATIO <= hi[valid])) if valid.any() else np.nan
    def width(lo, hi):
        return np.nanmean((hi-lo)[valid]) if valid.any() else np.nan
    return {
        "valid_fraction": valid.mean(), "mean_count_correlation": np.nanmean(corr),
        "coverage_unpaired": covrate(unp_lo, unp_hi), "coverage_paired_raw": covrate(raw_lo, raw_hi),
        "coverage_paired_log": covrate(log_lo, log_hi), "coverage_fieller": np.mean(fieller_cover[valid]) if valid.any() else np.nan,
        "fieller_bounded_fraction": np.mean(bounded[valid]) if valid.any() else np.nan,
        "width_unpaired": width(unp_lo,unp_hi), "width_paired_raw": width(raw_lo,raw_hi),
        "width_paired_log": width(log_lo,log_hi), "width_fieller_bounded": np.nanmean((fhi-flo)[bounded]) if bounded.any() else np.nan,
        "mean_vrf": np.nanmean(vp[valid]/vu[valid]),
    }


def bootstrap_selected(mean_b, vmr, rho_z, n, reps, B, rng):
    b, t = simulate_case(mean_b, vmr, rho_z, n, reps, rng)
    covers=[]; widths=[]; valid=0
    for i in range(reps):
        if b[i].mean()<=0 or t[i].mean()<=0:
            continue
        valid += 1
        idx=rng.integers(0,n,size=(B,n))
        den=b[i,idx].mean(axis=1); num=t[i,idx].mean(axis=1)
        rr=np.divide(num,den,out=np.full(B,np.nan),where=den>0)
        rr=rr[np.isfinite(rr)]
        if len(rr)<.95*B:
            continue
        lo,hi=np.quantile(rr,[.025,.975])
        covers.append(lo<=TRUE_RATIO<=hi); widths.append(hi-lo)
    return dict(bootstrap_valid=valid/reps, coverage_bootstrap=np.mean(covers), width_bootstrap=np.mean(widths),
                bootstrap_reps=len(covers), bootstrap_B=B)


def main():
    master=np.random.SeedSequence(MASTER_SEED)
    configs=[(m,v,r,n) for m in MEANS for v in VMRS for r in RHO_Z for n in NS]
    children=master.spawn(len(configs)+4)
    rows=[]
    for k,(m,v,r,n) in enumerate(configs):
        rng=np.random.default_rng(children[k])
        b,t=simulate_case(m,v,r,n,REPS,rng)
        out=evaluate(b,t)
        out.update(base_mean=m, treatment_mean=m*TRUE_RATIO, vmr=v, latent_copula_rho=r, n=n, replications=REPS)
        rows.append(out)
    res=pd.DataFrame(rows)
    res.to_csv(OUT/"monte_carlo_grid.csv",index=False)

    selected=[(0.5,1.0,0.6,20),(0.5,5.0,0.6,20),(0.5,1.0,0.6,100),(5.0,2.0,0.6,20)]
    brows=[]
    for j,cfg in enumerate(selected):
        rng=np.random.default_rng(children[len(configs)+j])
        z=bootstrap_selected(*cfg,reps=1000,B=1000,rng=rng)
        z.update(base_mean=cfg[0],vmr=cfg[1],latent_copula_rho=cfg[2],n=cfg[3])
        brows.append(z)
    pd.DataFrame(brows).to_csv(OUT/"monte_carlo_bootstrap_selected.csv",index=False)

    # Aggregated coverage by realized-correlation design level, separately by n.
    summary=(res.groupby(["n","latent_copula_rho"])[["mean_count_correlation","coverage_unpaired","coverage_paired_raw","coverage_paired_log","coverage_fieller","valid_fraction","fieller_bounded_fraction"]].mean().reset_index())
    summary.to_csv(OUT/"monte_carlo_summary_by_dependence.csv",index=False)

    # Two-row figure (manuscript Figure 6). Upper row: coverage curves for
    # n=20 and n=100. Lower row: the corresponding mean Fieller bounded-set
    # fraction on the same realized-correlation axis, so the coverage curve is
    # never read without its boundedness. Panel letters are (a)/(b) on the
    # upper row and (c)/(d) on the lower row.
    worst = res[
        (res["base_mean"] == 0.5)
        & (res["vmr"] == 5.0)
        & (res["latent_copula_rho"] == 0.9)
        & (res["n"] == 20)
    ]
    assert len(worst) == 1, f"worst sparse cell rows: {len(worst)}"
    worst_bounded = float(worst.iloc[0]["fieller_bounded_fraction"])

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=True, sharey=False)
    for panel, n in enumerate(NS):
        g = summary[summary.n == n]
        ax_cov = axes[0, panel]
        for col, label, color, mark in METHOD_STYLES:
            ax_cov.plot(g.mean_count_correlation, g[col] * 100, label=label, color=color,
                        marker=mark, markersize=5.2, linewidth=1.55)
        ax_cov.axhline(95, color="0.20", linestyle="--", linewidth=0.9)
        ax_cov.set_title(f"n = {n} run pairs", fontweight="semibold")
        ax_cov.text(0.02, 0.96, f"({chr(97 + panel)})", transform=ax_cov.transAxes,
                    ha="left", va="top", fontweight="semibold")
        ax_cov.set_ylim(91.5, 100.3)
        polish_axis(ax_cov, grid_axis="both")

        ax_bnd = axes[1, panel]
        ax_bnd.plot(g.mean_count_correlation, g.fieller_bounded_fraction * 100,
                    color="#CC79A7", marker="D", markersize=5.2, linewidth=1.55)
        ax_bnd.set_ylim(-2, 104)
        ax_bnd.set_xlabel("mean realized count correlation")
        ax_bnd.text(0.02, 0.96, f"({chr(99 + panel)})", transform=ax_bnd.transAxes,
                    ha="left", va="top", fontweight="semibold")
        polish_axis(ax_bnd, grid_axis="both")

    axes[0, 0].set_ylabel("mean empirical coverage (%)\n(averaged over count and dispersion settings)")
    axes[1, 0].set_ylabel("mean Fieller\nbounded-set fraction (%)")
    axes[1, 0].text(
        0.02, 0.08,
        f"Sparsest cell (mean 0.5, V/M 5,\n$\\rho$ = 0.9, n = 20): "
        f"{100 * worst_bounded:.1f}% bounded",
        transform=axes[1, 0].transAxes, ha="left", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, linewidth=0.6),
    )
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "monte_carlo_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Worst/best ranges are more transparent than one calibrated case.
    metrics=["coverage_unpaired","coverage_paired_raw","coverage_paired_log","coverage_fieller","valid_fraction","fieller_bounded_fraction"]
    ranges={x:{"min":float(res[x].min()),"median":float(res[x].median()),"max":float(res[x].max())} for x in metrics}
    manifest={"design_cells":len(res),"replications_per_cell":REPS,"true_ratio":TRUE_RATIO,"master_seed":MASTER_SEED,
              "base_means":MEANS,"vmrs":VMRS,"latent_copula_correlations":RHO_Z,"run_pair_counts":NS,
              "coverage_ranges":ranges,"grid_sha256":hashlib.sha256((OUT/"monte_carlo_grid.csv").read_bytes()).hexdigest()}
    (OUT/"monte_carlo_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    main()
