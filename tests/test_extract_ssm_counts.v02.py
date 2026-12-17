#!/usr/bin/env python3
"""Pure-Python tests for the supplied-convention SSM count extractor."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "extract_ssm_counts.v01.py"
SPEC = importlib.util.spec_from_file_location("extract_ssm_counts_v01", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

SCRATCH_ROOT = (
    Path(__file__).resolve().parents[3]
    / "simulation_products"
    / "test_scratch.v01"
)


def write_synthetic_ssm(path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<meandata>
  <conflict ego="a" foe="b">
    <minTTC value="1.2" time="900.0" speed="5.0" type="10" position="1.0,2.0"/>
    <maxDRAC value="4.0" time="901.0" speed="5.0" type="10" position="1.0,2.0"/>
    <PET value="1.0" time="902.0" speed="NA" type="10" position="1.0,2.0"/>
  </conflict>
  <conflict ego="b" foe="a">
    <minTTC value="1.2" time="900.0" speed="5.0" type="10" position="1.0,2.0"/>
    <maxDRAC value="4.0" time="901.0" speed="5.0" type="10" position="1.0,2.0"/>
    <PET value="1.0" time="902.0" speed="NA" type="10" position="1.0,2.0"/>
  </conflict>
  <conflict ego="c" foe="d">
    <minTTC value="2.0" time="901.0" speed="1.0" type="2" position="3.0,4.0"/>
    <maxDRAC value="5.0" time="903.0" speed="1.0" type="2" position="3.0,4.0"/>
    <PET value="2.5" time="904.0" speed="5.0" type="2" position="3.0,4.0"/>
  </conflict>
  <conflict ego="e" foe="f">
    <minTTC value="0.0" time="905.0" speed="5.0" type="10" position="5.0,6.0"/>
    <maxDRAC value="6.0" time="906.0" speed="5.0" type="10" position="5.0,6.0"/>
    <PET value="0.5" time="800.0" speed="5.0" type="10" position="5.0,6.0"/>
  </conflict>
</meandata>
"""
    path.write_text(xml, encoding="utf-8")


class ExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="extract_", dir=SCRATCH_ROOT))
        self.ssm_path = self.temp_dir / "ssm.xml"
        write_synthetic_ssm(self.ssm_path)

    def test_measure_counts_follow_supplied_rules(self) -> None:
        result = MODULE.extract_run(
            {
                "run_key": "synthetic",
                "ssm_file": str(self.ssm_path),
            }
        )
        self.assertEqual(result["status"], "success", result.get("error"))
        values = {
            (measure, threshold, conflict_type, filtered): count
            for measure, threshold, conflict_type, filtered, count in result["rows"]
        }
        self.assertEqual(values[("TTC", 1.5, "total", False)], 1)
        self.assertEqual(values[("TTC", 2.5, "total", False)], 2)
        self.assertEqual(values[("TTC", 1.5, "total", True)], 1)
        self.assertEqual(values[("TTC", 2.5, "total", True)], 1)
        self.assertEqual(values[("TTC", 2.5, "crossing", False)], 1)
        self.assertEqual(values[("TTC", 2.5, "rear_end", False)], 1)
        self.assertEqual(values[("DRAC", 3.4, "total", False)], 3)
        self.assertEqual(values[("DRAC", 4.5, "total", False)], 2)
        self.assertEqual(values[("DRAC", 6.0, "total", False)], 1)
        self.assertEqual(values[("DRAC", 9.0, "total", False)], 0)
        self.assertEqual(values[("DRAC", 3.4, "total", True)], 2)
        self.assertEqual(values[("PET", 1.0, "total", False)], 1)
        self.assertEqual(values[("PET", 2.5, "total", False)], 2)
        self.assertEqual(values[("PET", 1.0, "total", True)], 1)
        self.assertEqual(result["diagnostics"]["TTC"]["removed_duplicate"], 1)
        self.assertEqual(result["diagnostics"]["TTC"]["invalid_value"], 1)
        self.assertEqual(result["diagnostics"]["PET"]["outside_window"], 1)

    def test_direct_joined_zero_delta(self) -> None:
        result = MODULE.extract_run(
            {
                "run_key": "synthetic",
                "ssm_file": str(self.ssm_path),
            }
        )
        manifest = [
            {
                "run_key": "synthetic",
                "experiment": "test",
                "block": "test",
                "demand_process": "deterministic",
                "w99_setting": "P0",
                "scenario": "S0",
                "replicate": "1000",
                "root_seed": "31000",
                "ssm_file": str(self.ssm_path),
                "status": "success",
            }
        ]
        direct_path = self.temp_dir / "direct.csv"
        joined_path = self.temp_dir / "joined.csv"
        MODULE.write_direct_csv(direct_path, [result])
        MODULE.write_joined_csv(joined_path, MODULE.join_manifest(manifest, [result]))
        check = MODULE.zero_delta_check(direct_path, joined_path)
        self.assertTrue(check["pass"], check)
        self.assertEqual(check["maximum_absolute_difference"], 0)
        self.assertEqual(check["direct_key_count"], 120)

    def test_manifest_rejects_duplicate_run_keys(self) -> None:
        manifest_path = self.temp_dir / "manifest.csv"
        fields = list(MODULE.REQUIRED_MANIFEST_FIELDS)
        row = {field: "value" for field in fields}
        row["run_key"] = "duplicate"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(row)
            writer.writerow(row)
        with self.assertRaisesRegex(ValueError, "duplicate run_key"):
            MODULE.read_manifest(manifest_path)

    def test_worker_cap_is_enforced_before_extraction(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 10"):
            MODULE.extract_all(
                manifest_path=self.temp_dir / "absent.csv",
                output_dir=self.temp_dir / "out",
                workers=11,
                direct_name="direct.csv",
                joined_name="joined.csv",
                summary_name="summary.json",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
