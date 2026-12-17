#!/usr/bin/env python3
"""Small-effect power: empirical rejection rates at true CoMF 0.95 and 0.98.

Companion to analysis/monte_carlo_budget_power.py (which fixes TRUE_RATIO at
0.80). Same two regimes, same Gaussian-copula construction, same 3,000
replications per cell — only the true ratio varies, so the run-budget
conclusions can be read at effect sizes where power is not already saturated.
Reuses qcount/evaluate from the budget script so the statistics cannot drift
between the two files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from monte_carlo_budget_power import (
    NS,
    REGIMES,
    REPS,
    evaluate,
    qcount,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "outputs"

TRUE_RATIOS = [0.95, 0.98]
MASTER_SEED = 20260212


def main():
    master = np.random.SeedSequence(MASTER_SEED)
    configs = [(tr, r["base_mean"], r["vmr"], r["rho_z"], n)
               for tr in TRUE_RATIOS for r in REGIMES for n in NS]
    children = master.spawn(len(configs))
    rows = []
    for k, (tr, mb, vmr, rho_z, n) in enumerate(configs):
        rng = np.random.default_rng(children[k])
        z1 = rng.standard_normal((REPS, n))
        z2 = rho_z * z1 + math.sqrt(max(0.0, 1 - rho_z**2)) * rng.standard_normal((REPS, n))
        b = qcount(norm.cdf(z1), mb, vmr)
        t = qcount(norm.cdf(z2), mb * tr, vmr)
        out = evaluate(b, t, tr)
        out.update(true_ratio=tr, base_mean=mb, vmr=vmr,
                   latent_copula_rho=rho_z, n=n, replications=REPS)
        rows.append(out)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "monte_carlo_small_effect_sweep.csv", index=False)
    print(res[["true_ratio", "base_mean", "vmr", "n",
               "power_unpaired", "power_paired_raw", "power_paired_log",
               "coverage_paired_raw", "coverage_unpaired"]].to_string(index=False))


if __name__ == "__main__":
    main()
