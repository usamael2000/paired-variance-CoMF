#!/usr/bin/env python3
"""Fit the mean-parameterized CMP comparator on the archived counts.

Implements ``analysis_specifications_Dec11_2026.v02.md`` section 5: for
each of the 21 reference cells (scenarios S1--S7 at TTC 1.5 s, DRAC
3.4 m/s^2, and PET 1.5 s) and the sparse S5 DRAC 4.5 m/s^2 cell, fit
Huang's (2017) exact-mean Conway--Maxwell--Poisson model to the 100
matched archived baseline/treatment pairs (``filtered=True``, conflict
type ``total``), with pair-clustered sandwich inference.  ``exp(beta_T)``
is the exact treatment-to-baseline mean-count ratio.

The archived counts are read from the supplied count file; nothing is
dropped.  Cells whose fit does not converge, or ends on a boundary, are
written with their structured failure record rather than omitted.

Outputs (new directory only): ``cmp_results.v01.csv`` and
``cmp_results_summary.v01.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_PATH = Path(__file__).resolve()
REVISION_ROOT = SCRIPT_PATH.parents[2]
WORKING_ROOT = REVISION_ROOT.parent
MEAN_CMP_PATH = SCRIPT_PATH.parent / "mean_cmp.v04.py"
DEFAULT_ARCHIVED_COUNTS = (
    WORKING_ROOT
    / "source_archive"
    / "sumo_output"
    / "separate_processing_conflict_counts_20260201_102641.csv"
)
DEFAULT_OUTPUT_DIR = REVISION_ROOT / "simulation_products" / "cmp_results.v02"

REFERENCE_CELLS = (("TTC", "1.5"), ("DRAC", "3.4"), ("PET", "1.5"))
SPARSE_CELL = ("DRAC", "4.5")
TREATMENT_SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")

RESULT_FIELDS = (
    "scenario",
    "metric",
    "threshold",
    "n_pairs",
    "baseline_mean",
    "treatment_mean",
    "sample_ratio",
    "status",
    "converged",
    "failure_reason",
    "failure_type",
    "iterations",
    "log_likelihood",
    "beta_intercept",
    "beta_treatment",
    "se_intercept",
    "se_treatment",
    "treatment_ratio",
    "treatment_ratio_ci_lower",
    "treatment_ratio_ci_upper",
    "nu",
    "log_nu",
    "covariance_min_eigenvalue",
    "covariance_max_eigenvalue",
    "covariance_psd_tolerance",
    "cluster_correction",
    "boundary_flags",
)


def load_mean_cmp_module():
    spec = importlib.util.spec_from_file_location("mean_cmp_v04", MEAN_CMP_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load mean-CMP module from {MEAN_CMP_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_archived_series(
    counts_path: Path,
) -> dict[tuple[str, str, str, str], int]:
    """Return {(scenario, metric, threshold, run_id): count} for total/filtered=True."""
    series: dict[tuple[str, str, str, str], int] = {}
    with counts_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["conflict_type"] != "total" or row["filtered"] != "True":
                continue
            threshold = str(float(row["threshold"]))
            # Normalise 1.5/3.4/4.5 spellings: float round-trip then fixed trim.
            threshold = threshold.rstrip("0").rstrip(".") if "." in threshold else threshold
            key = (row["scenario"], row["metric"], threshold, str(int(float(row["run_id"]))))
            if key in series:
                raise SystemExit(f"duplicate archived count row for key {key}")
            series[key] = int(row["count"])
    return series


def collect_pairs(
    flat: Mapping[tuple[str, str, str, str], int],
    scenario: str,
    metric: str,
    threshold: str,
) -> tuple[list[int], list[int]]:
    """Align baseline (S0) and treatment counts by archived run_id."""
    base: dict[int, int] = {}
    treat: dict[int, int] = {}
    for (row_scenario, row_metric, row_threshold, run_id), count in flat.items():
        if row_metric != metric or row_threshold != threshold:
            continue
        if row_scenario == "S0":
            base[int(run_id)] = count
        elif row_scenario == scenario:
            treat[int(run_id)] = count
    if set(base) != set(treat):
        raise SystemExit(
            f"{scenario} {metric} {threshold}: baseline/treatment run_id sets differ "
            f"(baseline {len(base)}, treatment {len(treat)})"
        )
    ordered = sorted(base)
    return [base[i] for i in ordered], [treat[i] for i in ordered]


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return repr(value)
    return str(value)


def fit_all(counts_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    module = load_mean_cmp_module()
    flat = load_archived_series(counts_path)

    cells: list[tuple[str, str, str]] = []
    for scenario in TREATMENT_SCENARIOS:
        for metric, threshold in REFERENCE_CELLS:
            cells.append((scenario, metric, threshold))
    cells.append(("S5", SPARSE_CELL[0], SPARSE_CELL[1]))

    rows: list[dict[str, Any]] = []
    for scenario, metric, threshold in cells:
        y_base, y_treatment = collect_pairs(flat, scenario, metric, threshold)
        result = module.fit_cmp_cell(y_base, y_treatment)
        fitted = result.as_dict()
        beta = fitted["beta"] or [None, None]
        standard_errors = fitted["standard_errors"] or [None, None]
        ci = fitted["treatment_ratio_ci"] or [None, None]
        rows.append(
            {
                "scenario": scenario,
                "metric": metric,
                "threshold": threshold,
                "n_pairs": len(y_base),
                "baseline_mean": sum(y_base) / len(y_base) if y_base else None,
                "treatment_mean": (
                    sum(y_treatment) / len(y_treatment) if y_treatment else None
                ),
                "sample_ratio": (
                    (sum(y_treatment) / sum(y_base))
                    if y_base and sum(y_base) > 0
                    else None
                ),
                "status": fitted["status"],
                "converged": fitted["converged"],
                "failure_reason": fitted["failure_reason"],
                "failure_type": fitted["failure_type"],
                "iterations": fitted["iterations"],
                "log_likelihood": fitted["log_likelihood"],
                "beta_intercept": beta[0] if len(beta) > 0 else None,
                "beta_treatment": beta[1] if len(beta) > 1 else None,
                "se_intercept": standard_errors[0] if len(standard_errors) > 0 else None,
                "se_treatment": standard_errors[1] if len(standard_errors) > 1 else None,
                "treatment_ratio": fitted["treatment_ratio"],
                "treatment_ratio_ci_lower": ci[0] if len(ci) > 0 else None,
                "treatment_ratio_ci_upper": ci[1] if len(ci) > 1 else None,
                "nu": fitted["nu"],
                "log_nu": fitted["log_nu"],
                "covariance_min_eigenvalue": fitted["covariance_min_eigenvalue"],
                "covariance_max_eigenvalue": fitted["covariance_max_eigenvalue"],
                "covariance_psd_tolerance": fitted["covariance_psd_tolerance"],
                "cluster_correction": fitted["cluster_correction"],
                "boundary_flags": ";".join(fitted["boundary_flags"]),
            }
        )
        print(
            f"{scenario} {metric} {threshold}: status={rows[-1]['status']} "
            f"converged={rows[-1]['converged']} nu={rows[-1]['nu']} "
            f"ratio={rows[-1]['treatment_ratio']}",
            flush=True,
        )

    summary = {
        "archived_counts": str(counts_path),
        "archived_counts_sha256": file_sha256(counts_path),
        "cell_count": len(rows),
        "converged_count": sum(1 for row in rows if row["converged"]),
        "status_counts": {
            status: sum(1 for row in rows if row["status"] == status)
            for status in sorted({row["status"] for row in rows})
        },
        "non_converged_cells": [
            {
                "scenario": row["scenario"],
                "metric": row["metric"],
                "threshold": row["threshold"],
                "status": row["status"],
                "failure_type": row["failure_type"],
                "failure_reason": row["failure_reason"],
            }
            for row in rows
            if not row["converged"]
        ],
    }
    return rows, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-counts", type=Path, default=DEFAULT_ARCHIVED_COUNTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    rows, summary = fit_all(args.archived_counts.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "cmp_results.v01.csv"
    # "x" mode: never overwrite a previous version's output in place.
    with results_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_value(row[field]) for field in RESULT_FIELDS})

    summary_path = output_dir / "cmp_results_summary.v01.json"
    with summary_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"written: {results_path}")
    print(f"written: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
