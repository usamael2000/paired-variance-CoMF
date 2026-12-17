#!/usr/bin/env python3
"""Analyze the four paired-variance revision analyses.

The script consumes the joined SSM count table and the simulation manifest. It
keeps the submitted paired delta, log-ratio, Fieller, and bootstrap constructions
primary and treats the independent-seed, stochastic-demand, W99, and mean-CMP
analyses as design checks or sensitivity analyses.

Undefined mathematical quantities are written as empty CSV fields, never as the
text ``NaN``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import t as student_t

MAX_BOOTSTRAP = 100_000
REFERENCE_CELLS = (("TTC", 1.5), ("DRAC", 3.4), ("PET", 1.5))
SPARSE_CELLS = (("DRAC", 4.5),)
TREATMENT_SCENARIOS = ("S5", "S6", "S7")
W99_TREATMENT_SCENARIOS = ("S5", "S7")
DEFAULT_BOOTSTRAP_SEED = 20261212

GROUP_FIELDS = ("experiment", "block", "demand_process", "w99_setting")
COUNT_FIELDS = (
    "run_key",
    "experiment",
    "block",
    "demand_process",
    "w99_setting",
    "scenario",
    "replicate",
    "root_seed",
    "metric",
    "threshold",
    "conflict_type",
    "filtered",
    "count",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def fieller_interval(
    treatment_mean: float,
    baseline_mean: float,
    treatment_var: float,
    baseline_var: float,
    covariance: float,
    n: int,
    critical: float,
) -> tuple[float, float, str]:
    """Fieller set for a mean-count ratio, including unbounded/disjoint status."""
    q = critical * critical
    a = baseline_mean * baseline_mean - q * baseline_var / n
    b = -2.0 * treatment_mean * baseline_mean + 2.0 * q * covariance / n
    c = treatment_mean * treatment_mean - q * treatment_var / n
    discriminant = b * b - 4.0 * a * c
    if a > 0.0 and discriminant >= 0.0:
        root = math.sqrt(discriminant)
        lower = (-b - root) / (2.0 * a)
        upper = (-b + root) / (2.0 * a)
        return min(lower, upper), max(lower, upper), "bounded"
    if discriminant < 0.0 and a < 0.0:
        return -math.inf, math.inf, "all_real"
    return math.nan, math.nan, "unbounded_or_disjoint"


def paired_bootstrap_ratio(
    baseline: np.ndarray,
    treatment: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap the treatment/baseline mean ratio by resampling run pairs."""
    n = len(baseline)
    ratios = np.empty(resamples, dtype=float)
    completed = 0
    while completed < resamples:
        size = min(250, resamples - completed)
        index = rng.integers(0, n, size=(size, n))
        denominator = baseline[index].mean(axis=1)
        numerator = treatment[index].mean(axis=1)
        ratios[completed : completed + size] = np.divide(
            numerator,
            denominator,
            out=np.full(size, np.nan),
            where=denominator != 0.0,
        )
        completed += size
    return ratios


def paired_ratio_stats(
    baseline: np.ndarray,
    treatment: np.ndarray,
    bootstrap_seed: int,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    """Submitted matched-block cell statistics."""
    baseline = np.asarray(baseline, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    if len(baseline) != len(treatment) or len(baseline) < 2:
        raise ValueError("Paired statistics require equal arrays of length at least two")
    n = len(baseline)
    base_mean = float(baseline.mean())
    treatment_mean = float(treatment.mean())
    base_var = float(baseline.var(ddof=1))
    treatment_var = float(treatment.var(ddof=1))
    covariance = float(np.cov(baseline, treatment, ddof=1)[0, 1])
    base_sd = float(baseline.std(ddof=1))
    treatment_sd = float(treatment.std(ddof=1))
    correlation = covariance / (base_sd * treatment_sd) if base_sd > 0.0 and treatment_sd > 0.0 else math.nan
    row: dict[str, Any] = {
        "n": n,
        "base_mean": base_mean,
        "treatment_mean": treatment_mean,
        "base_var": base_var,
        "treatment_var": treatment_var,
        "covariance": covariance,
        "correlation": correlation,
        "base_zero_fraction": float(np.mean(baseline == 0.0)),
        "treatment_zero_fraction": float(np.mean(treatment == 0.0)),
    }
    if base_mean <= 0.0:
        row.update(
            {
                "comf": math.nan,
                "se_unpaired": math.nan,
                "se_paired": math.nan,
                "vrf": math.nan,
                "one_over_vrf": math.nan,
                "delta_lo": math.nan,
                "delta_hi": math.nan,
                "log_lo": math.nan,
                "log_hi": math.nan,
                "fieller_lo": math.nan,
                "fieller_hi": math.nan,
                "fieller_status": "undefined_zero_denominator",
                "bootstrap_lo": math.nan,
                "bootstrap_hi": math.nan,
                "estimable_fraction": 0.0,
                "fieller_bounded_fraction": 0.0,
            }
        )
        return row

    ratio = treatment_mean / base_mean
    if treatment_mean > 0.0:
        variance_unpaired = ratio * ratio * (
            treatment_var / (n * treatment_mean * treatment_mean)
            + base_var / (n * base_mean * base_mean)
        )
        variance_paired = ratio * ratio * (
            treatment_var / (n * treatment_mean * treatment_mean)
            + base_var / (n * base_mean * base_mean)
            - 2.0 * covariance / (n * treatment_mean * base_mean)
        )
        if math.isfinite(variance_paired) and variance_paired < 0.0 and variance_paired > -1e-14:
            variance_paired = 0.0
    else:
        variance_unpaired = math.nan
        variance_paired = treatment_var / (n * base_mean * base_mean)
    se_unpaired = math.sqrt(variance_unpaired) if math.isfinite(variance_unpaired) and variance_unpaired >= 0.0 else math.nan
    se_paired = math.sqrt(variance_paired) if math.isfinite(variance_paired) and variance_paired >= 0.0 else math.nan
    critical = float(student_t.ppf(0.975, n - 1))
    delta_lo = ratio - critical * se_paired
    delta_hi = ratio + critical * se_paired
    if treatment_mean > 0.0:
        se_log = math.sqrt(
            treatment_var / (n * treatment_mean * treatment_mean)
            + base_var / (n * base_mean * base_mean)
            - 2.0 * covariance / (n * treatment_mean * base_mean)
        )
        log_lo = math.exp(math.log(ratio) - critical * se_log)
        log_hi = math.exp(math.log(ratio) + critical * se_log)
    else:
        log_lo = log_hi = math.nan
    fieller_lo, fieller_hi, fieller_status = fieller_interval(
        treatment_mean,
        base_mean,
        treatment_var,
        base_var,
        covariance,
        n,
        critical,
    )
    rng = np.random.default_rng(bootstrap_seed)
    ratios = paired_bootstrap_ratio(baseline, treatment, bootstrap_resamples, rng)
    finite = ratios[np.isfinite(ratios)]
    if len(finite) >= 0.95 * bootstrap_resamples:
        bootstrap_lo, bootstrap_hi = (float(value) for value in np.quantile(finite, [0.025, 0.975]))
    else:
        bootstrap_lo = bootstrap_hi = math.nan
    vrf = variance_paired / variance_unpaired if math.isfinite(variance_unpaired) and variance_unpaired > 0.0 else math.nan
    one_over_vrf = 1.0 / vrf if math.isfinite(vrf) and vrf > 0.0 else math.nan
    row.update(
        {
            "comf": ratio,
            "se_unpaired": se_unpaired,
            "se_paired": se_paired,
            "vrf": vrf,
            "one_over_vrf": one_over_vrf,
            "delta_lo": delta_lo,
            "delta_hi": delta_hi,
            "log_lo": log_lo,
            "log_hi": log_hi,
            "fieller_lo": fieller_lo,
            "fieller_hi": fieller_hi,
            "fieller_status": fieller_status,
            "bootstrap_lo": bootstrap_lo,
            "bootstrap_hi": bootstrap_hi,
            "estimable_fraction": float(len(finite) / bootstrap_resamples),
        }
    )
    row["fieller_bounded_fraction"] = bootstrap_fieller_fraction(
        baseline,
        treatment,
        bootstrap_resamples,
        np.random.default_rng(bootstrap_seed + 1),
    )
    return row


def bootstrap_fieller_fraction(
    baseline: np.ndarray,
    treatment: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
) -> float:
    """Fraction of paired bootstrap samples with a bounded Fieller set."""
    n = len(baseline)
    if n < 2:
        return 0.0
    bounded = 0
    completed = 0
    critical = float(student_t.ppf(0.975, n - 1))
    while completed < resamples:
        size = min(250, resamples - completed)
        index = rng.integers(0, n, size=(size, n))
        base_boot = baseline[index]
        treat_boot = treatment[index]
        for base_values, treatment_values in zip(base_boot, treat_boot):
            base_mean = float(base_values.mean())
            treatment_mean = float(treatment_values.mean())
            if base_mean <= 0.0:
                completed += 1
                continue
            covariance = float(np.cov(base_values, treatment_values, ddof=1)[0, 1])
            _, _, status = fieller_interval(
                treatment_mean,
                base_mean,
                float(treatment_values.var(ddof=1)),
                float(base_values.var(ddof=1)),
                covariance,
                n,
                critical,
            )
            bounded += int(status == "bounded")
            completed += 1
        if completed >= resamples:
            break
    return float(bounded / resamples)


def unpaired_ratio_stats(
    baseline: np.ndarray,
    treatment: np.ndarray,
    bootstrap_seed: int,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    """Unpaired-block ratio statistics; covariance is not estimated."""
    baseline = np.asarray(baseline, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    if len(baseline) < 2 or len(treatment) < 2:
        raise ValueError("Unpaired statistics require two arrays of length at least two")
    base_mean = float(baseline.mean())
    treatment_mean = float(treatment.mean())
    base_var = float(baseline.var(ddof=1))
    treatment_var = float(treatment.var(ddof=1))
    row: dict[str, Any] = {
        "n_base": len(baseline),
        "n_treatment": len(treatment),
        "base_mean": base_mean,
        "treatment_mean": treatment_mean,
        "base_var": base_var,
        "treatment_var": treatment_var,
        "count_component_se": math.sqrt(base_var / len(baseline) + treatment_var / len(treatment)),
        "correlation": math.nan,
        "covariance": math.nan,
    }
    if base_mean <= 0.0:
        row.update(
            {
                "comf": math.nan,
                "se_unpaired_ratio": math.nan,
                "fieller_lo": math.nan,
                "fieller_hi": math.nan,
                "fieller_status": "undefined_zero_denominator",
                "bootstrap_lo": math.nan,
                "bootstrap_hi": math.nan,
                "estimable_fraction": 0.0,
                "fieller_bounded_fraction": 0.0,
            }
        )
        return row
    ratio = treatment_mean / base_mean
    variance = (
        ratio * ratio
        * (
            treatment_var / (len(treatment) * treatment_mean * treatment_mean)
            + base_var / (len(baseline) * base_mean * base_mean)
        )
        if treatment_mean > 0.0
        else math.nan
    )
    se_ratio = math.sqrt(variance) if math.isfinite(variance) and variance >= 0.0 else math.nan
    critical = float(student_t.ppf(0.975, min(len(baseline), len(treatment)) - 1))
    fieller_lo, fieller_hi, fieller_status = fieller_interval(
        treatment_mean,
        base_mean,
        treatment_var,
        base_var,
        0.0,
        min(len(baseline), len(treatment)),
        critical,
    )
    rng = np.random.default_rng(bootstrap_seed)
    ratios = np.empty(bootstrap_resamples, dtype=float)
    bounded = 0
    completed = 0
    while completed < bootstrap_resamples:
        size = min(250, bootstrap_resamples - completed)
        base_index = rng.integers(0, len(baseline), size=(size, len(baseline)))
        treatment_index = rng.integers(0, len(treatment), size=(size, len(treatment)))
        base_boot = baseline[base_index]
        treatment_boot = treatment[treatment_index]
        denominator = base_boot.mean(axis=1)
        numerator = treatment_boot.mean(axis=1)
        ratios[completed : completed + size] = np.divide(
            numerator,
            denominator,
            out=np.full(size, np.nan),
            where=denominator != 0.0,
        )
        for base_values, treatment_values in zip(base_boot, treatment_boot):
            base_mean_boot = float(base_values.mean())
            treatment_mean_boot = float(treatment_values.mean())
            if base_mean_boot <= 0.0:
                completed += 1
                continue
            _, _, status = fieller_interval(
                treatment_mean_boot,
                base_mean_boot,
                float(treatment_values.var(ddof=1)),
                float(base_values.var(ddof=1)),
                0.0,
                min(len(base_values), len(treatment_values)),
                critical,
            )
            bounded += int(status == "bounded")
            completed += 1
        if completed >= bootstrap_resamples:
            break
    finite = ratios[np.isfinite(ratios)]
    if len(finite) >= 0.95 * bootstrap_resamples:
        bootstrap_lo, bootstrap_hi = (float(value) for value in np.quantile(finite, [0.025, 0.975]))
    else:
        bootstrap_lo = bootstrap_hi = math.nan
    row.update(
        {
            "comf": ratio,
            "se_unpaired_ratio": se_ratio,
            "fieller_lo": fieller_lo,
            "fieller_hi": fieller_hi,
            "fieller_status": fieller_status,
            "bootstrap_lo": bootstrap_lo,
            "bootstrap_hi": bootstrap_hi,
            "estimable_fraction": float(len(finite) / bootstrap_resamples),
            "fieller_bounded_fraction": float(bounded / bootstrap_resamples),
        }
    )
    return row


def load_counts(path: Path) -> tuple[dict[tuple[Any, ...], int], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in COUNT_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Joined count table is missing fields: {missing}")
        rows = [dict(row) for row in reader]
    counts: dict[tuple[Any, ...], int] = {}
    for row in rows:
        key = (
            row["experiment"],
            row["block"],
            row["demand_process"],
            row["w99_setting"],
            row["scenario"],
            row["replicate"],
            row["metric"],
            f"{float(row['threshold']):g}",
            row["conflict_type"],
            row["filtered"].strip().lower(),
        )
        counts[key] = int(row["count"])
    return counts, rows


def group_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return tuple(str(row[field]) for field in GROUP_FIELDS)


def series_for(
    counts: Mapping[tuple[Any, ...], int],
    group: tuple[str, str, str, str],
    scenario: str,
    metric: str,
    threshold: float,
) -> np.ndarray:
    prefix = (*group, scenario)
    selected = [
        (int(replicate), count)
        for key, count in counts.items()
        if key[:5] == prefix
        and key[6] == metric
        and key[7] == f"{threshold:g}"
        and key[8] == "total"
        and key[9] == "true"
        for replicate in [key[5]]
    ]
    if not selected:
        return np.empty(0, dtype=float)
    return np.asarray([value for _, value in sorted(selected)], dtype=float)


def cell_definitions(scenario: str) -> tuple[tuple[str, float], ...]:
    cells = REFERENCE_CELLS
    if scenario == "S5":
        cells += SPARSE_CELLS
    return cells


def compute_cell_metrics(
    counts: Mapping[tuple[Any, ...], int],
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> list[dict[str, Any]]:
    groups = sorted({key[:4] for key in counts})
    output: list[dict[str, Any]] = []
    seed_offset = 0
    for group in groups:
        scenarios = sorted({key[4] for key in counts if key[:4] == group})
        if "S0" not in scenarios:
            continue
        for scenario in scenarios:
            if scenario == "S0":
                continue
            for metric, threshold in cell_definitions(scenario):
                baseline = series_for(counts, group, "S0", metric, threshold)
                treatment = series_for(counts, group, scenario, metric, threshold)
                if len(baseline) == 0 or len(treatment) == 0:
                    continue
                seed_offset += 1
                if len(baseline) == len(treatment):
                    stats = paired_ratio_stats(
                        baseline,
                        treatment,
                        bootstrap_seed + seed_offset,
                        bootstrap_resamples,
                    )
                    design = "matched"
                else:
                    stats = unpaired_ratio_stats(
                        baseline,
                        treatment,
                        bootstrap_seed + seed_offset,
                        bootstrap_resamples,
                    )
                row = {
                    "experiment": group[0],
                    "block": group[1],
                    "demand_process": group[2],
                    "w99_setting": group[3],
                    "design": design,
                    "scenario": scenario,
                    "metric": metric,
                    "threshold": threshold,
                    **stats,
                }
                output.append(row)
    return output


def ratio_se(
    baseline: np.ndarray,
    treatment: np.ndarray,
    covariance: float | None,
) -> float:
    n_base = len(baseline)
    n_treatment = len(treatment)
    base_mean = float(baseline.mean())
    treatment_mean = float(treatment.mean())
    if base_mean <= 0.0 or treatment_mean <= 0.0:
        return math.nan
    ratio = treatment_mean / base_mean
    variance = ratio * ratio * (
        treatment.var(ddof=1) / (n_treatment * treatment_mean * treatment_mean)
        + baseline.var(ddof=1) / (n_base * base_mean * base_mean)
    )
    if covariance is not None:
        variance -= 2.0 * ratio * ratio * covariance / (n_base * treatment_mean * base_mean)
        if variance < 0.0 and variance > -1e-14:
            variance = 0.0
    return math.sqrt(variance) if math.isfinite(variance) and variance >= 0.0 else math.nan


def bootstrap_design_comparison(
    matched_baseline: np.ndarray,
    matched_treatment: np.ndarray,
    independent_baseline: np.ndarray,
    independent_treatment: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap literal independent-seed multiplier and 1/VRF decomposition."""
    rng = np.random.default_rng(seed)
    n_matched = len(matched_baseline)
    n_base = len(independent_baseline)
    n_treatment = len(independent_treatment)
    literal = np.full(resamples, np.nan)
    algebraic = np.full(resamples, np.nan)
    difference = np.full(resamples, np.nan)
    base_variance_ratio = np.full(resamples, math.nan)
    treatment_variance_ratio = np.full(resamples, math.nan)
    matched_bounded = 0
    independent_bounded = 0
    matched_estimable = 0
    independent_estimable = 0
    critical = float(student_t.ppf(0.975, n_matched - 1))
    independent_critical = float(student_t.ppf(0.975, min(n_base, n_treatment) - 1))
    completed = 0
    while completed < resamples:
        size = min(200, resamples - completed)
        matched_index = rng.integers(0, n_matched, size=(size, n_matched))
        base_index = rng.integers(0, n_base, size=(size, n_base))
        treatment_index = rng.integers(0, n_treatment, size=(size, n_treatment))
        for local in range(size):
            matched_base = matched_baseline[matched_index[local]]
            matched_treat = matched_treatment[matched_index[local]]
            independent_base = independent_baseline[base_index[local]]
            independent_treat = independent_treatment[treatment_index[local]]
            matched_se = ratio_se(matched_base, matched_treat, float(np.cov(matched_base, matched_treat, ddof=1)[0, 1]))
            independent_se = ratio_se(independent_base, independent_treat, None)
            literal_value = math.nan
            if math.isfinite(matched_se) and matched_se > 0.0 and math.isfinite(independent_se):
                literal_value = (independent_se / matched_se) ** 2
                literal[completed] = literal_value
            matched_unpaired_se = ratio_se(matched_base, matched_treat, None)
            if (
                math.isfinite(matched_se)
                and math.isfinite(matched_unpaired_se)
                and matched_unpaired_se > 0.0
                and matched_se > 0.0
            ):
                algebraic_value = (matched_unpaired_se / matched_se) ** 2
                algebraic[completed] = algebraic_value
                difference[completed] = literal_value - algebraic_value if math.isfinite(literal_value) else math.nan
            base_variance_ratio[completed] = (
                independent_base.var(ddof=1) / matched_base.var(ddof=1)
                if matched_base.var(ddof=1) > 0.0
                else math.nan
            )
            treatment_variance_ratio[completed] = (
                independent_treat.var(ddof=1) / matched_treat.var(ddof=1)
                if matched_treat.var(ddof=1) > 0.0
                else math.nan
            )
            _, _, matched_status = fieller_interval(
                float(matched_treat.mean()),
                float(matched_base.mean()),
                float(matched_treat.var(ddof=1)),
                float(matched_base.var(ddof=1)),
                float(np.cov(matched_base, matched_treat, ddof=1)[0, 1]),
                n_matched,
                critical,
            )
            _, _, independent_status = fieller_interval(
                float(independent_treat.mean()),
                float(independent_base.mean()),
                float(independent_treat.var(ddof=1)),
                float(independent_base.var(ddof=1)),
                0.0,
                min(n_base, n_treatment),
                independent_critical,
            )
            matched_bounded += int(matched_status == "bounded")
            independent_bounded += int(independent_status == "bounded")
            matched_estimable += int(math.isfinite(float(matched_base.mean())) and float(matched_base.mean()) > 0.0)
            independent_estimable += int(math.isfinite(float(independent_base.mean())) and float(independent_base.mean()) > 0.0)
            completed += 1
        if completed >= resamples:
            break

    def interval(values: np.ndarray) -> tuple[float, float]:
        finite = values[np.isfinite(values)]
        if len(finite) < 0.95 * resamples:
            return math.nan, math.nan
        return tuple(float(value) for value in np.quantile(finite, [0.025, 0.975]))

    return {
        "literal_multiplier_ci_lo": interval(literal)[0],
        "literal_multiplier_ci_hi": interval(literal)[1],
        "algebraic_multiplier_ci_lo": interval(algebraic)[0],
        "algebraic_multiplier_ci_hi": interval(algebraic)[1],
        "multiplier_difference_ci_lo": interval(difference)[0],
        "multiplier_difference_ci_hi": interval(difference)[1],
        "base_variance_ratio_ci_lo": interval(base_variance_ratio)[0],
        "base_variance_ratio_ci_hi": interval(base_variance_ratio)[1],
        "treatment_variance_ratio_ci_lo": interval(treatment_variance_ratio)[0],
        "treatment_variance_ratio_ci_hi": interval(treatment_variance_ratio)[1],
        "matched_fieller_bounded_fraction": float(matched_bounded / resamples),
        "independent_fieller_bounded_fraction": float(independent_bounded / resamples),
        "matched_estimable_fraction": float(matched_estimable / resamples),
        "independent_estimable_fraction": float(independent_estimable / resamples),
    }


def find_group(groups: Mapping[tuple[str, str, str, str], dict[str, Any]], block: str) -> tuple[str, str, str, str]:
    matches = [key for key in groups if key[1] == block]
    if len(matches) != 1:
        raise ValueError(f"Expected one group for block {block}, found {matches}")
    return matches[0]


def compare_seed_designs(
    counts: Mapping[tuple[Any, ...], int],
    matched_block: str,
    independent_block: str,
    comparison_id: str,
    comparison_type: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    groups = {key[:4] for key in counts}
    matched_group = find_group({key: {} for key in groups}, matched_block)
    independent_group = find_group({key: {} for key in groups}, independent_block)
    rows: list[dict[str, Any]] = []
    for scenario in TREATMENT_SCENARIOS:
        for metric, threshold in cell_definitions(scenario):
            matched_base = series_for(counts, matched_group, "S0", metric, threshold)
            matched_treat = series_for(counts, matched_group, scenario, metric, threshold)
            independent_base = series_for(counts, independent_group, "S0", metric, threshold)
            independent_treat = series_for(counts, independent_group, scenario, metric, threshold)
            if min(len(matched_base), len(matched_treat), len(independent_base), len(independent_treat)) == 0:
                continue
            matched = paired_ratio_stats(
                matched_base,
                matched_treat,
                bootstrap_seed,
                bootstrap_resamples,
            )
            independent = unpaired_ratio_stats(
                independent_base,
                independent_treat,
                bootstrap_seed + 1,
                bootstrap_resamples,
            )
            bootstrap = bootstrap_design_comparison(
                matched_base,
                matched_treat,
                independent_base,
                independent_treat,
                bootstrap_resamples,
                bootstrap_seed + 2,
            )
            literal = (
                (independent["se_unpaired_ratio"] / matched["se_paired"]) ** 2
                if math.isfinite(independent["se_unpaired_ratio"])
                and math.isfinite(matched["se_paired"])
                and matched["se_paired"] > 0.0
                else math.nan
            )
            difference = literal - matched["one_over_vrf"] if math.isfinite(literal) and math.isfinite(matched["one_over_vrf"]) else math.nan
            base_variance_ratio = (
                independent["base_var"] / matched["base_var"] if matched["base_var"] > 0.0 else math.nan
            )
            treatment_variance_ratio = (
                independent["treatment_var"] / matched["treatment_var"]
                if matched["treatment_var"] > 0.0
                else math.nan
            )
            literal_ci = (
                bootstrap["literal_multiplier_ci_lo"],
                bootstrap["literal_multiplier_ci_hi"],
            )
            algebraic_ci = (
                bootstrap["algebraic_multiplier_ci_lo"],
                bootstrap["algebraic_multiplier_ci_hi"],
            )
            supports = bool(
                math.isfinite(literal_ci[0])
                and math.isfinite(algebraic_ci[0])
                and literal_ci[0] <= algebraic_ci[1]
                and algebraic_ci[0] <= literal_ci[1]
            )
            row = {
                "comparison_id": comparison_id,
                "comparison_type": comparison_type,
                "matched_block": matched_block,
                "independent_block": independent_block,
                "scenario": scenario,
                "metric": metric,
                "threshold": threshold,
                "matched_comf": matched["comf"],
                "matched_se_paired": matched["se_paired"],
                "matched_vrf": matched["vrf"],
                "algebraic_multiplier": matched["one_over_vrf"],
                "independent_comf": independent["comf"],
                "independent_se_unpaired_ratio": independent["se_unpaired_ratio"],
                "independent_count_component_se": independent["count_component_se"],
                "literal_multiplier": literal,
                "literal_multiplier_ci_lo": literal_ci[0],
                "literal_multiplier_ci_hi": literal_ci[1],
                "algebraic_multiplier_ci_lo": algebraic_ci[0],
                "algebraic_multiplier_ci_hi": algebraic_ci[1],
                "multiplier_difference": difference,
                "multiplier_difference_ci_lo": bootstrap["multiplier_difference_ci_lo"],
                "multiplier_difference_ci_hi": bootstrap["multiplier_difference_ci_hi"],
                "base_variance_ratio": base_variance_ratio,
                "base_variance_ratio_ci_lo": bootstrap["base_variance_ratio_ci_lo"],
                "base_variance_ratio_ci_hi": bootstrap["base_variance_ratio_ci_hi"],
                "treatment_variance_ratio": treatment_variance_ratio,
                "treatment_variance_ratio_ci_lo": bootstrap["treatment_variance_ratio_ci_lo"],
                "treatment_variance_ratio_ci_hi": bootstrap["treatment_variance_ratio_ci_hi"],
                "matched_fieller_status": matched["fieller_status"],
                "independent_fieller_status": independent["fieller_status"],
                "matched_fieller_bounded_fraction": bootstrap["matched_fieller_bounded_fraction"],
                "independent_fieller_bounded_fraction": bootstrap["independent_fieller_bounded_fraction"],
                "matched_estimable_fraction": bootstrap["matched_estimable_fraction"],
                "independent_estimable_fraction": bootstrap["independent_estimable_fraction"],
                "supports_decomposition": supports,
            }
            rows.append(row)
            bootstrap_seed += 10
    return rows


def compare_matched_blocks(
    counts: Mapping[tuple[Any, ...], int],
    first_block: str,
    second_block: str,
    comparison_id: str,
    comparison_type: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    groups = {key[:4] for key in counts}
    first_group = find_group({key: {} for key in groups}, first_block)
    second_group = find_group({key: {} for key in groups}, second_block)
    rows: list[dict[str, Any]] = []
    for scenario in TREATMENT_SCENARIOS:
        for metric, threshold in cell_definitions(scenario):
            first_base = series_for(counts, first_group, "S0", metric, threshold)
            first_treat = series_for(counts, first_group, scenario, metric, threshold)
            second_base = series_for(counts, second_group, "S0", metric, threshold)
            second_treat = series_for(counts, second_group, scenario, metric, threshold)
            if min(len(first_base), len(first_treat), len(second_base), len(second_treat)) == 0:
                continue
            first_stats = paired_ratio_stats(first_base, first_treat, bootstrap_seed, bootstrap_resamples)
            second_stats = paired_ratio_stats(second_base, second_treat, bootstrap_seed + 1, bootstrap_resamples)
            comf_change = second_stats["comf"] - first_stats["comf"]
            rows.append(
                {
                    "comparison_id": comparison_id,
                    "comparison_type": comparison_type,
                    "first_block": first_block,
                    "second_block": second_block,
                    "scenario": scenario,
                    "metric": metric,
                    "threshold": threshold,
                    "first_comf": first_stats["comf"],
                    "second_comf": second_stats["comf"],
                    "comf_absolute_change": comf_change,
                    "comf_percent_change": 100.0 * comf_change / first_stats["comf"] if first_stats["comf"] != 0.0 else math.nan,
                    "first_delta_lo": first_stats["delta_lo"],
                    "first_delta_hi": first_stats["delta_hi"],
                    "second_delta_lo": second_stats["delta_lo"],
                    "second_delta_hi": second_stats["delta_hi"],
                    "first_vrf": first_stats["vrf"],
                    "second_vrf": second_stats["vrf"],
                    "first_fieller_status": first_stats["fieller_status"],
                    "second_fieller_status": second_stats["fieller_status"],
                    "effect_direction_changed": bool(
                        math.isfinite(first_stats["comf"])
                        and math.isfinite(second_stats["comf"])
                        and ((first_stats["comf"] - 1.0) * (second_stats["comf"] - 1.0) < 0.0)
                    ),
                }
            )
            bootstrap_seed += 10
    return rows


def compare_w99_settings(
    cell_metrics: Sequence[Mapping[str, Any]],
    output_rows: list[dict[str, Any]],
) -> None:
    baseline_rows = {
        (row["scenario"], row["metric"], float(row["threshold"])): row
        for row in cell_metrics
        if row["block"] == "det_matched" and row["w99_setting"] == "P0"
    }
    for row in cell_metrics:
        setting = row["w99_setting"]
        block = row["block"]
        # The pipeline's W99 block is named "w99_sensitivity" for every
        # perturbed setting; the setting itself is already distinguished by
        # ``w99_setting``.  (v03 compared against f"w99_{setting}", which
        # matched no real block and silently produced zero rows.)
        if setting not in {"P1", "P2", "P3", "P4"} or block != "w99_sensitivity":
            continue
        if row["scenario"] not in W99_TREATMENT_SCENARIOS:
            continue
        key = (row["scenario"], row["metric"], float(row["threshold"]))
        baseline = baseline_rows.get(key)
        if baseline is None:
            continue
        comf_change = float(row["comf"]) - float(baseline["comf"])
        output_rows.append(
            {
                "w99_setting": setting,
                "scenario": row["scenario"],
                "metric": row["metric"],
                "threshold": row["threshold"],
                "p0_comf": baseline["comf"],
                "setting_comf": row["comf"],
                "comf_absolute_change": comf_change,
                "comf_percent_change": 100.0 * comf_change / float(baseline["comf"])
                if float(baseline["comf"]) != 0.0
                else math.nan,
                "p0_delta_lo": baseline["delta_lo"],
                "p0_delta_hi": baseline["delta_hi"],
                "setting_delta_lo": row["delta_lo"],
                "setting_delta_hi": row["delta_hi"],
                "p0_fieller_status": baseline["fieller_status"],
                "setting_fieller_status": row["fieller_status"],
                "bounded_status_changed": baseline["fieller_status"] != row["fieller_status"],
                "effect_direction_changed": bool(
                    (float(baseline["comf"]) - 1.0) * (float(row["comf"]) - 1.0) < 0.0
                ),
            }
        )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: "" if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
                    for field, value in row.items()
                }
            )


def analyze(
    counts_path: Path,
    output_dir: Path,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if bootstrap_resamples < 1 or bootstrap_resamples > MAX_BOOTSTRAP:
        raise ValueError(f"bootstrap_resamples must be between 1 and {MAX_BOOTSTRAP}")
    counts, raw_rows = load_counts(counts_path)
    cell_rows = compute_cell_metrics(counts, bootstrap_seed, bootstrap_resamples)
    if not cell_rows:
        raise ValueError("No analyzable cells were found")

    comparison_rows: list[dict[str, Any]] = []
    comparison_rows.extend(
        compare_seed_designs(
            counts,
            "det_matched",
            "det_independent",
            "deterministic_seed_design",
            "matched_versus_independent_seeds",
            bootstrap_resamples,
            bootstrap_seed + 100_000,
        )
    )
    comparison_rows.extend(
        compare_seed_designs(
            counts,
            "sto_matched",
            "sto_independent",
            "stochastic_seed_design",
            "matched_versus_independent_seeds",
            bootstrap_resamples,
            bootstrap_seed + 200_000,
        )
    )
    comparison_rows.extend(
        compare_matched_blocks(
            counts,
            "det_matched",
            "sto_matched",
            "deterministic_versus_stochastic_matched",
            "demand_process_change",
            bootstrap_resamples,
            bootstrap_seed + 300_000,
        )
    )
    comparison_rows.extend(
        compare_matched_blocks(
            counts,
            "det_independent",
            "sto_independent",
            "deterministic_versus_stochastic_independent",
            "descriptive_demand_and_seed_change",
            bootstrap_resamples,
            bootstrap_seed + 400_000,
        )
    )
    w99_rows: list[dict[str, Any]] = []
    compare_w99_settings(cell_rows, w99_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    cell_path = output_dir / "cell_metrics.v01.csv"
    comparison_path = output_dir / "benchmark_comparison.v01.csv"
    w99_path = output_dir / "w99_comparison.v01.csv"
    write_csv(cell_path, cell_rows)
    write_csv(comparison_path, comparison_rows)
    write_csv(w99_path, w99_rows)

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import pandas  # noqa: F401
        import scipy  # noqa: F401

        versions["pandas"] = pandas.__version__
        versions["scipy"] = scipy.__version__
    except Exception:
        pass
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": Path(__file__).name,
        "input": str(counts_path),
        "input_sha256": file_sha256(counts_path),
        "input_rows": len(raw_rows),
        "cell_metric_rows": len(cell_rows),
        "comparison_rows": len(comparison_rows),
        "w99_comparison_rows": len(w99_rows),
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": bootstrap_seed,
        "software_versions": versions,
        "outputs": {
            cell_path.name: {"sha256": file_sha256(cell_path), "rows": len(cell_rows)},
            comparison_path.name: {"sha256": file_sha256(comparison_path), "rows": len(comparison_rows)},
            w99_path.name: {"sha256": file_sha256(w99_path), "rows": len(w99_rows)},
        },
        "primary_inference": ["paired_delta", "log_ratio", "Fieller", "paired_bootstrap"],
        "sensitivity_analyses": [
            "independent_seed_benchmark",
            "stochastic_demand",
            "W99_cc1_cc2",
            "mean_parameterized_CMP",
        ],
    }
    manifest_path = output_dir / "analysis_manifest.v01.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = file_sha256(manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_parser = subparsers.add_parser("analyze", help="Compute revision-analysis metrics")
    analyze_parser.add_argument("--counts", required=True, type=Path)
    analyze_parser.add_argument("--output-dir", required=True, type=Path)
    analyze_parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    analyze_parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        result = analyze(
            counts_path=args.counts.resolve(),
            output_dir=args.output_dir.resolve(),
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
        )
        print(json.dumps(result, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
