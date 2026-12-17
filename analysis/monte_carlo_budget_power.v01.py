#!/usr/bin/env python3
"""Run-budget sweep: empirical coverage and empirical power versus run pairs n.

These two figures answer Reviewer 2, comment 2.2, which asked that variance
reduction, interval-width equivalence, and power equivalence be separated and
reported clearly. This module deliberately reports power as an *empirical
rejection rate* measured by simulation, never as the ratio 1/VRF, which is only
a first-order precision multiplier and is not a power ratio.

Kept separate from analysis/monte_carlo_grid.py so that the broad 72-cell grid
and its audit-pinned SHA-256 remain untouched.
"""
from __future__ import annotations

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

NS = [10, 20, 30, 50, 100]
TRUE_RATIO = 0.8
REPS = 3000
MASTER_SEED = 20260211

# Two regimes already present in the audited data: a large-count cell and a
# sparse, highly overdispersed cell. Reporting both prevents the budget
# conclusion from being an artifact of one count regime.
REGIMES = [
    {"label": "large counts", "base_mean": 50.0, "vmr": 1.0, "rho_z": 0.6},
    {"label": "sparse, overdispersed", "base_mean": 0.5, "vmr": 5.0, "rho_z": 0.6},
]

METHOD_STYLES = [
    ("coverage_unpaired", "power_unpaired", "unpaired delta", "#0072B2", "o"),
    ("coverage_paired_raw", "power_paired_raw", "paired delta", "#009E73", "s"),
    ("coverage_paired_log", "power_paired_log", "paired log-ratio", "#D55E00", "^"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "figure.titlesize": 12.0,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def polish_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="both", color="#D9D9D9", linewidth=0.6, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def qcount(u, mean, vmr):
    u = np.clip(u, 1e-12, 1 - 1e-12)
    if vmr == 1:
        return poisson.ppf(u, mean).astype(float)
    alpha = (vmr - 1.0) / mean
    size = 1.0 / alpha
    prob = size / (size + mean)
    return nbinom.ppf(u, size, prob).astype(float)


def evaluate(b, t, true_ratio):
    reps, n = b.shape
    mb, mt = b.mean(axis=1), t.mean(axis=1)
    vb, vt = b.var(axis=1, ddof=1), t.var(axis=1, ddof=1)
    cov = ((b - mb[:, None]) * (t - mt[:, None])).sum(axis=1) / (n - 1)
    sb, st = np.sqrt(vb), np.sqrt(vt)
    valid = (mb > 0) & (mt > 0)
    ratio = np.divide(mt, mb, out=np.full(reps, np.nan), where=mb > 0)
    crit = student_t.ppf(.975, n - 1)

    vu = ratio**2 * (vt / (n * mt**2) + vb / (n * mb**2))
    vp = ratio**2 * (vt / (n * mt**2) + vb / (n * mb**2) - 2 * cov / (n * mt * mb))
    vp = np.where((vp < 0) & (vp > -1e-12), 0, vp)
    seu, sep = np.sqrt(vu), np.sqrt(vp)
    selog = np.sqrt(vt / (n * mt**2) + vb / (n * mb**2) - 2 * cov / (n * mt * mb))

    out = {"valid_fraction": valid.mean()}
    v = valid
    out["coverage_unpaired"] = np.mean((ratio[v] - crit * seu[v] <= true_ratio)
                                       & (true_ratio <= ratio[v] + crit * seu[v]))
    out["coverage_paired_raw"] = np.mean((ratio[v] - crit * sep[v] <= true_ratio)
                                         & (true_ratio <= ratio[v] + crit * sep[v]))
    out["coverage_paired_log"] = np.mean(
        (np.exp(np.log(ratio[v]) - crit * selog[v]) <= true_ratio)
        & (true_ratio <= np.exp(np.log(ratio[v]) + crit * selog[v])))

    # Power is the empirical frequency with which the null value 1.0 is
    # excluded, evaluated at the simulated true ratio.
    out["power_unpaired"] = np.mean((ratio[v] - crit * seu[v] > 1.0) | (ratio[v] + crit * seu[v] < 1.0))
    out["power_paired_raw"] = np.mean((ratio[v] - crit * sep[v] > 1.0) | (ratio[v] + crit * sep[v] < 1.0))
    out["power_paired_log"] = np.mean(
        (np.exp(np.log(ratio[v]) - crit * selog[v]) > 1.0) | (np.exp(np.log(ratio[v]) + crit * selog[v]) < 1.0))
    return out


def main():
    master = np.random.SeedSequence(MASTER_SEED)
    configs = [(r["base_mean"], r["vmr"], r["rho_z"], n) for r in REGIMES for n in NS]
    children = master.spawn(len(configs))

    rows = []
    for k, (mb, vmr, rho_z, n) in enumerate(configs):
        rng = np.random.default_rng(children[k])
        z1 = rng.standard_normal((REPS, n))
        z2 = rho_z * z1 + math.sqrt(max(0.0, 1 - rho_z**2)) * rng.standard_normal((REPS, n))
        b = qcount(norm.cdf(z1), mb, vmr)
        t = qcount(norm.cdf(z2), mb * TRUE_RATIO, vmr)
        out = evaluate(b, t, TRUE_RATIO)
        out.update(base_mean=mb, vmr=vmr, latent_copula_rho=rho_z, n=n, replications=REPS)
        rows.append(out)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "monte_carlo_budget_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5), sharex=True)

    ax = axes[0]
    for r in REGIMES:
        g = res[(res.base_mean == r["base_mean"]) & (res.vmr == r["vmr"])]
        for cov_col, _, label, color, mark in METHOD_STYLES:
            ax.plot(g.n, g[cov_col] * 100, label=f"{label} ({r['label']})",
                    color=color, marker=mark, markersize=5.0, linewidth=1.5,
                    linestyle="-" if r is REGIMES[0] else "--", alpha=1.0 if r is REGIMES[0] else 0.72)
    ax.axhline(95, color="0.20", linestyle=":", linewidth=0.9)
    ax.text(11, 95.4, "nominal 95%", fontsize=7.6, color="0.25")
    ax.set_ylabel("empirical coverage of the\nnominal 95% interval (%)")
    ax.set_title("(a) Interval calibration", fontweight="semibold")
    ax.set_ylim(55, 104.0)
    ax.set_xticks(NS)
    ax.set_xlim(min(NS) - 0.06*(max(NS)-min(NS)), max(NS) + 0.06*(max(NS)-min(NS)))
    polish_axis(ax)

    ax = axes[1]
    for r in REGIMES:
        g = res[(res.base_mean == r["base_mean"]) & (res.vmr == r["vmr"])]
        for _, pow_col, label, color, mark in METHOD_STYLES:
            ax.plot(g.n, g[pow_col] * 100, label=f"{label} ({r['label']})",
                    color=color, marker=mark, markersize=5.0, linewidth=1.5,
                    linestyle="-" if r is REGIMES[0] else "--", alpha=1.0 if r is REGIMES[0] else 0.72)
    ax.set_ylabel("empirical power to reject\nCoMF = 1 (%)")
    ax.set_title("(b) Empirical rejection rate at true CoMF = 0.80", fontweight="semibold")
    ax.set_ylim(-3, 106)
    ax.set_xticks(NS)
    ax.set_xlim(min(NS) - 0.06*(max(NS)-min(NS)), max(NS) + 0.06*(max(NS)-min(NS)))
    polish_axis(ax)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.10))
    # fig.suptitle("Run-budget sweep: coverage and empirical power versus run pairs", y=1.0)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "monte_carlo_budget_coverage_power.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "design_cells": len(res),
        "replications_per_cell": REPS,
        "true_ratio": TRUE_RATIO,
        "master_seed": MASTER_SEED,
        "run_pair_counts": NS,
        "regimes": REGIMES,
        "power_definition": "empirical rejection frequency of CoMF = 1; not 1/VRF",
        "power_ranges": {
            c: {"min": float(res[c].min()), "max": float(res[c].max())}
            for c in ["power_unpaired", "power_paired_raw", "power_paired_log"]
        },
        "coverage_ranges": {
            c: {"min": float(res[c].min()), "max": float(res[c].max())}
            for c in ["coverage_unpaired", "coverage_paired_raw", "coverage_paired_log"]
        },
    }
    (OUT / "monte_carlo_budget_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
