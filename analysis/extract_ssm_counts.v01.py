#!/usr/bin/env python3
"""Extract thresholded conflict counts from SUMO SSM XML files.

The extraction rules reproduce the supplied analysis convention without modifying
that convention:

* analysis window 900--15,300 s (the upper bound is inert for 5,400-s runs);
* measure-specific direction and validity rules;
* the 10 km/h ego-speed screen, with missing PET speed treated as passing;
* the supplied symmetric ego/foe, position, value, and time de-duplication key;
* the supplied conflict-type code mapping.

Two machine-readable tables are produced. The direct table contains only the
run-level count records. The joined table adds run-manifest metadata. A grouped
zero-delta comparison between the two tables is a mandatory release gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

MAX_WORKERS = 10
ANALYSIS_START_S = 900.0
ANALYSIS_END_S = 15300.0
EGO_SPEED_THRESHOLD_KMH = 10.0
EGO_SPEED_THRESHOLD_MS = EGO_SPEED_THRESHOLD_KMH / 3.6

MEASURE_SPECS: dict[str, dict[str, Any]] = {
    "TTC": {
        "element": "minTTC",
        "thresholds": (0.5, 1.0, 1.5, 2.5),
        "direction": "le",
        "strictly_positive": True,
        "missing_speed_passes": False,
    },
    "DRAC": {
        "element": "maxDRAC",
        "thresholds": (3.4, 4.0, 4.5, 6.0, 9.0),
        "direction": "ge",
        "strictly_positive": False,
        "missing_speed_passes": False,
    },
    "PET": {
        "element": "PET",
        "thresholds": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
        "direction": "le",
        "strictly_positive": False,
        "missing_speed_passes": True,
    },
}

CONFLICT_TYPES: dict[str, frozenset[int]] = {
    "rear_end": frozenset({2, 3}),
    "crossing": frozenset({10, 11, 12, 13, 17}),
    "merging_diverging": frozenset({6, 7}),
}
CONFLICT_TYPE_NAMES = ("total", "rear_end", "crossing", "merging_diverging")

DIRECT_FIELDS = (
    "run_key",
    "metric",
    "threshold",
    "conflict_type",
    "filtered",
    "count",
    "ssm_file_sha256",
)
JOINED_FIELDS = (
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
    "ssm_file_sha256",
)
REQUIRED_MANIFEST_FIELDS = (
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_float(value: str | None, default: float = math.nan) -> float:
    if value in (None, "", "NA"):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def iter_conflicts(path: Path) -> Iterator[ET.Element]:
    """Yield conflict elements while releasing each parsed subtree."""
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "conflict":
            yield element
            element.clear()


def extract_measure_events(
    path: Path,
    measure: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract and de-duplicate one measure from an SSM XML file."""
    spec = MEASURE_SPECS[measure]
    events: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    diagnostics = Counter()

    for conflict in iter_conflicts(path):
        ego = conflict.get("ego", "")
        foe = conflict.get("foe", "")
        element = conflict.find(spec["element"])
        if element is None:
            diagnostics["missing_measure_element"] += 1
            continue
        value = safe_float(element.get("value"))
        time_s = safe_float(element.get("time"))
        speed = safe_float(element.get("speed"))
        type_value = safe_float(element.get("type"), 0.0)
        conflict_type = int(type_value) if math.isfinite(type_value) else 0
        position = element.get("position", "")

        if not math.isfinite(value):
            diagnostics["invalid_value"] += 1
            continue
        if spec["strictly_positive"] and value <= 0.0:
            diagnostics["invalid_value"] += 1
            continue
        if not math.isfinite(time_s):
            diagnostics["invalid_time"] += 1
            continue
        if not (ANALYSIS_START_S <= time_s <= ANALYSIS_END_S):
            diagnostics["outside_window"] += 1
            continue

        event_key = (
            tuple(sorted((ego, foe))),
            position,
            round(value, 2),
            round(time_s, 1),
        )
        if event_key in seen:
            diagnostics["removed_duplicate"] += 1
            continue
        seen.add(event_key)
        events.append(
            {
                "value": value,
                "time": time_s,
                "speed": speed,
                "type": conflict_type,
            }
        )

    diagnostics["unique_events"] = len(events)
    return events, dict(diagnostics)


def count_events(events: Sequence[Mapping[str, Any]], measure: str) -> list[tuple[str, float, str, bool, int]]:
    """Return count records in stable threshold/type/filter order."""
    spec = MEASURE_SPECS[measure]
    records: list[tuple[str, float, str, bool, int]] = []
    for threshold in spec["thresholds"]:
        if spec["direction"] == "le":
            threshold_events = [event for event in events if event["value"] <= threshold]
        else:
            threshold_events = [event for event in events if event["value"] >= threshold]
        if spec["missing_speed_passes"]:
            speed_events = [
                event
                for event in threshold_events
                if not math.isfinite(event["speed"])
                or event["speed"] >= EGO_SPEED_THRESHOLD_MS
            ]
        else:
            speed_events = [
                event
                for event in threshold_events
                if math.isfinite(event["speed"])
                and event["speed"] >= EGO_SPEED_THRESHOLD_MS
            ]
        for conflict_type in CONFLICT_TYPE_NAMES:
            for filtered, selected in ((False, threshold_events), (True, speed_events)):
                if conflict_type == "total":
                    count = len(selected)
                else:
                    codes = CONFLICT_TYPES[conflict_type]
                    count = sum(1 for event in selected if event["type"] in codes)
                records.append((measure, float(threshold), conflict_type, filtered, int(count)))
    return records


def extract_run(run: Mapping[str, str]) -> dict[str, Any]:
    """Extract all measures from one manifest row."""
    ssm_path = Path(run["ssm_file"]).expanduser().resolve()
    started = time.time()
    result: dict[str, Any] = {
        "run_key": run["run_key"],
        "ssm_file": str(ssm_path),
        "status": "failed",
        "error": "",
        "diagnostics": {},
        "rows": [],
        "elapsed_seconds": math.nan,
    }
    if not ssm_path.is_file():
        result["error"] = "missing_ssm_file"
        return result
    try:
        digest = file_sha256(ssm_path)
        all_rows: list[tuple[str, float, str, bool, int]] = []
        diagnostics: dict[str, Any] = {}
        for measure in MEASURE_SPECS:
            events, measure_diagnostics = extract_measure_events(ssm_path, measure)
            all_rows.extend(count_events(events, measure))
            diagnostics[measure] = measure_diagnostics
        result["ssm_file_sha256"] = digest
        result["rows"] = all_rows
        result["diagnostics"] = diagnostics
        result["status"] = "success"
    except Exception as exc:  # pragma: no cover - defensive process boundary
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_seconds"] = time.time() - started
    return result


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [field for field in REQUIRED_MANIFEST_FIELDS if field not in fields]
        if missing:
            raise ValueError(f"Manifest is missing required fields: {missing}")
        rows = [dict(row) for row in reader]
    keys = [row["run_key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest contains duplicate run_key values")
    return rows


def write_direct_csv(path: Path, results: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIRECT_FIELDS)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item["run_key"]):
            for measure, threshold, conflict_type, filtered, count in result["rows"]:
                writer.writerow(
                    {
                        "run_key": result["run_key"],
                        "metric": measure,
                        "threshold": f"{threshold:g}",
                        "conflict_type": conflict_type,
                        "filtered": str(filtered).lower(),
                        "count": count,
                        "ssm_file_sha256": result["ssm_file_sha256"],
                    }
                )


def join_manifest(
    manifest: Sequence[Mapping[str, str]],
    results: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    by_key = {row["run_key"]: row for row in manifest}
    joined: list[dict[str, str]] = []
    for result in sorted(results, key=lambda item: item["run_key"]):
        run = by_key[result["run_key"]]
        for measure, threshold, conflict_type, filtered, count in result["rows"]:
            joined.append(
                {
                    "run_key": run["run_key"],
                    "experiment": run["experiment"],
                    "block": run["block"],
                    "demand_process": run["demand_process"],
                    "w99_setting": run["w99_setting"],
                    "scenario": run["scenario"],
                    "replicate": run["replicate"],
                    "root_seed": run["root_seed"],
                    "metric": measure,
                    "threshold": f"{threshold:g}",
                    "conflict_type": conflict_type,
                    "filtered": str(filtered).lower(),
                    "count": str(count),
                    "ssm_file_sha256": result["ssm_file_sha256"],
                }
            )
    return joined


def write_joined_csv(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=JOINED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def zero_delta_check(
    direct_path: Path,
    joined_path: Path,
) -> dict[str, Any]:
    """Compare direct and joined count tables after dropping manifest metadata."""
    def aggregate(path: Path) -> dict[tuple[str, str, str, str], int]:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            values: dict[tuple[str, str, str, str], int] = defaultdict(int)
            for row in rows:
                key = (
                    row["run_key"],
                    row["metric"],
                    row["threshold"],
                    row["conflict_type"],
                    row["filtered"].lower(),
                )
                values[key] += int(row["count"])
            return dict(values)

    direct = aggregate(direct_path)
    joined = aggregate(joined_path)
    missing = sorted(set(direct) - set(joined))
    extra = sorted(set(joined) - set(direct))
    differences = {
        "|".join(key): int(joined[key] - direct[key])
        for key in sorted(set(direct) & set(joined))
        if int(joined[key]) != int(direct[key])
    }
    return {
        "direct_key_count": len(direct),
        "joined_key_count": len(joined),
        "missing_from_joined": len(missing),
        "extra_in_joined": len(extra),
        "nonzero_difference_count": len(differences),
        "maximum_absolute_difference": max((abs(value) for value in differences.values()), default=0),
        "pass": not missing and not extra and not differences,
    }


def extract_all(
    manifest_path: Path,
    output_dir: Path,
    workers: int,
    direct_name: str,
    joined_name: str,
    summary_name: str,
) -> dict[str, Any]:
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    manifest = read_manifest(manifest_path)
    selected = [row for row in manifest if row.get("status", "").lower() == "success"]
    if not selected:
        raise ValueError("Manifest contains no successful runs")

    results: list[dict[str, Any]] = []
    if workers == 1:
        for row in selected:
            results.append(extract_run(row))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(extract_run, row): row["run_key"] for row in selected}
            for future in as_completed(futures):
                results.append(future.result())

    failures = [result for result in results if result["status"] != "success"]
    output_dir.mkdir(parents=True, exist_ok=True)
    direct_path = output_dir / direct_name
    joined_path = output_dir / joined_name
    write_direct_csv(direct_path, results)
    joined_rows = join_manifest(manifest, results)
    write_joined_csv(joined_path, joined_rows)
    delta = zero_delta_check(direct_path, joined_path)

    totals_by_measure: Counter[str] = Counter()
    for result in results:
        for measure, _, _, _, count in result.get("rows", []):
            totals_by_measure[measure] += count

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": Path(__file__).name,
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "manifest_rows": len(manifest),
        "successful_manifest_rows_selected": len(selected),
        "extraction_success_count": len(results) - len(failures),
        "extraction_failure_count": len(failures),
        "failure_records": [
            {"run_key": item["run_key"], "ssm_file": item["ssm_file"], "error": item["error"]}
            for item in failures
        ],
        "direct_rows": len(results) * len(CONFLICT_TYPE_NAMES) * 2 * sum(len(item["thresholds"]) for item in MEASURE_SPECS.values()),
        "joined_rows": len(joined_rows),
        "totals_by_measure": dict(sorted(totals_by_measure.items())),
        "zero_delta_check": delta,
        "direct_csv": str(direct_path),
        "direct_csv_sha256": file_sha256(direct_path),
        "joined_csv": str(joined_path),
        "joined_csv_sha256": file_sha256(joined_path),
    }
    summary_path = output_dir / summary_name
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    summary["summary_sha256"] = file_sha256(summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract_parser = subparsers.add_parser("extract", help="Extract and join SSM counts")
    extract_parser.add_argument("--manifest", required=True, type=Path)
    extract_parser.add_argument("--output-dir", required=True, type=Path)
    extract_parser.add_argument("--workers", type=int, default=1)
    extract_parser.add_argument("--direct-name", default="direct_counts.v01.csv")
    extract_parser.add_argument("--joined-name", default="joined_counts.v01.csv")
    extract_parser.add_argument("--summary-name", default="extraction_summary.v01.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        summary = extract_all(
            manifest_path=args.manifest.resolve(),
            output_dir=args.output_dir.resolve(),
            workers=args.workers,
            direct_name=args.direct_name,
            joined_name=args.joined_name,
            summary_name=args.summary_name,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["extraction_failure_count"] == 0 and summary["zero_delta_check"]["pass"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
