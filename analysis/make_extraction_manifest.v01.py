#!/usr/bin/env python3
"""Build an extractor-compatible manifest from a production run manifest.

``simulation_pipeline`` writes ``run_manifest.v01.csv`` with per-run hashes
but no ``ssm_file`` column; ``extract_ssm_counts`` requires one.  This
adapter joins the manifest to the conventional per-run SSM output path
``<output-root>/runs/<run_key>/ssm_output.xml``.

Only rows with ``status == "success"`` are written to the extraction
manifest.  The adapter fails loudly if a successful row's SSM file is
missing, and prints the row accounting so the extraction denominator is
auditable.  It reads the run manifest without modifying it and writes only
the manifest path given on the command line.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

EXTRACTION_FIELDS = (
    "run_key",
    "experiment",
    "block",
    "demand_process",
    "w99_setting",
    "scenario",
    "replicate",
    "root_seed",
    "ssm_file",
    "status",
)

SOURCE_FIELDS = (
    "run_key",
    "experiment",
    "block",
    "demand_process",
    "w99_setting",
    "scenario",
    "replicate",
    "root_seed",
    "status",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    run_manifest = args.run_manifest.resolve()
    output_root = args.output_root.resolve()
    output = args.output.resolve()

    with run_manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in SOURCE_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"run manifest is missing required fields: {missing}")
        rows = list(reader)

    selected: list[dict[str, str]] = []
    skipped_status: dict[str, int] = {}
    missing_files: list[str] = []
    for row in rows:
        status = row["status"]
        if status != "success":
            skipped_status[status] = skipped_status.get(status, 0) + 1
            continue
        ssm_file = output_root / "runs" / row["run_key"] / "ssm_output.xml"
        if not ssm_file.is_file():
            missing_files.append(row["run_key"])
            continue
        selected.append(
            {
                "run_key": row["run_key"],
                "experiment": row["experiment"],
                "block": row["block"],
                "demand_process": row["demand_process"],
                "w99_setting": row["w99_setting"],
                "scenario": row["scenario"],
                "replicate": row["replicate"],
                "root_seed": row["root_seed"],
                "ssm_file": str(ssm_file),
                "status": status,
            }
        )

    if missing_files:
        raise SystemExit(
            f"{len(missing_files)} successful runs are missing their SSM output; "
            f"first: {missing_files[:5]}"
        )
    if len({row["run_key"] for row in selected}) != len(selected):
        raise SystemExit("duplicate run keys in extraction manifest")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTRACTION_FIELDS)
        writer.writeheader()
        writer.writerows(selected)

    print(f"run_manifest_rows={len(rows)}")
    print(f"selected_success_rows={len(selected)}")
    print(f"skipped_by_status={skipped_status}")
    print(f"written={output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
