#!/usr/bin/env python3
"""Empirical sub-sampling of the observed run pairs (design-based check).

For TTC 2.5 s total counts (filtered=True), draws 2,000 random subsets of the
100 observed run identifiers at each run-pair budget n, and recomputes the
paired delta interval width and the empirical rejection frequency of CoMF = 1
for the paired and unpaired estimators. Unlike the Monte Carlo sweep this
uses the observed SUMO process, so it carries no copula/margin assumptions —
but without a known truth it reports widths and rejection rates, not coverage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "outputs"

NS = [10, 20, 30, 50, 100]
SUBSETS = 2000
MASTER_SEED = 20260213
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]


def subset_stats(b, t):
    n = len(b)
    mb, mt = b.mean(), t.mean()
    if mb <= 0 or mt <= 0:
        return None
    vb, vt = b.var(ddof=1), t.var(ddof=1)
    cov = np.cov(b, t, ddof=1)[0, 1]
    ratio = mt / mb
    crit = student_t.ppf(.975, n - 1)
    vu = ratio**2 * (vt / (n * mt**2) + vb / (n * mb**2))
    vp = ratio**2 * (vt / (n * mt**2) + vb / (n * mb**2) - 2 * cov / (n * mt * mb))
    vp = max(vp, 0.0)
    return {
        "width_unpaired": 2 * crit * np.sqrt(vu),
        "width_paired": 2 * crit * np.sqrt(vp),
        "reject_unpaired": bool(abs(ratio - 1.0) > crit * np.sqrt(vu)),
        "reject_paired": bool(abs(ratio - 1.0) > crit * np.sqrt(vp)),
    }


def main():
    df = pd.read_csv(ROOT / "source_archive" / "sumo_output" /
                     "separate_processing_conflict_counts_20260201_102641.csv")
    cell = df[(df.metric == "TTC") & (df.threshold == 2.5)
              & (df.conflict_type == "total") & (df.filtered == True)]
    wide = cell.pivot_table(index="run_id", columns="scenario", values="count")
    assert wide.shape == (100, 8), wide.shape
    assert wide.notna().all().all()
    base = wide["S0"].to_numpy(dtype=float)
    master = np.random.SeedSequence(MASTER_SEED)
    rows = []
    for s in SCENARIOS:
        treat = wide[s].to_numpy(dtype=float)
        kids = master.spawn(len(NS))
        for k, n in enumerate(NS):
            rng = np.random.default_rng(kids[k])
            idx = rng.integers(0, 100, size=(SUBSETS, n))
            wu, wp, ru, rp, ok = [], [], [], [], 0
            for sub in idx:
                st = subset_stats(base[sub], treat[sub])
                if st is None:
                    continue
                ok += 1
                wu.append(st["width_unpaired"]); wp.append(st["width_paired"])
                ru.append(st["reject_unpaired"]); rp.append(st["reject_paired"])
            rows.append({"scenario": s, "n": n, "subsets": SUBSETS,
                         "estimable_fraction": ok / SUBSETS,
                         "mean_width_unpaired": float(np.mean(wu)),
                         "mean_width_paired": float(np.mean(wp)),
                         "reject_unpaired": float(np.mean(ru)),
                         "reject_paired": float(np.mean(rp))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "empirical_subsample.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
