#!/usr/bin/env python3
"""Pure-Python tests for the revision-analysis statistics."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "analysis_revision.v04.py"
SPEC = importlib.util.spec_from_file_location("analysis_revision_v04", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

SCRATCH_ROOT = (
    Path(__file__).resolve().parents[3]
    / "simulation_products"
    / "test_scratch.v04"
)


def count_key(group: tuple[str, str, str, str], scenario: str, replicate: int, value: int):
    return (*group, scenario, str(replicate), "TTC", "1.5", "total", "true", value)


class RevisionAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="analysis_", dir=SCRATCH_ROOT))

    def test_paired_and_unpaired_statistics(self) -> None:
        baseline = np.asarray([1.0, 2.0, 4.0, 7.0])
        treatment = np.asarray([2.0, 3.0, 6.0, 8.0])
        paired = MODULE.paired_ratio_stats(baseline, treatment, 11, 200)
        unpaired = MODULE.unpaired_ratio_stats(baseline, treatment, 12, 200)
        self.assertAlmostEqual(paired["comf"], treatment.mean() / baseline.mean())
        self.assertAlmostEqual(unpaired["comf"], treatment.mean() / baseline.mean())
        self.assertTrue(np.isfinite(paired["se_paired"]))
        self.assertTrue(np.isfinite(unpaired["se_unpaired_ratio"]))
        self.assertGreaterEqual(paired["estimable_fraction"], 0.95)
        self.assertGreaterEqual(unpaired["estimable_fraction"], 0.95)
        self.assertIn(
            paired["fieller_status"],
            {"bounded", "all_real", "unbounded_or_disjoint"},
        )

    def test_zero_baseline_is_explicitly_undefined(self) -> None:
        stats = MODULE.paired_ratio_stats(
            np.asarray([0.0, 0.0, 0.0]),
            np.asarray([1.0, 2.0, 3.0]),
            13,
            50,
        )
        self.assertEqual(stats["fieller_status"], "undefined_zero_denominator")
        self.assertEqual(stats["estimable_fraction"], 0.0)
        self.assertTrue(np.isnan(stats["comf"]))

    def test_seed_design_comparison_returns_finite_decomposition(self) -> None:
        matched_base = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
        matched_treat = np.asarray([2.0, 3.0, 4.0, 5.0, 6.0])
        independent_base = np.asarray([1.0, 3.0, 2.0, 5.0, 4.0])
        independent_treat = np.asarray([2.0, 5.0, 3.0, 6.0, 4.0])
        result = MODULE.bootstrap_design_comparison(
            matched_base,
            matched_treat,
            independent_base,
            independent_treat,
            100,
            17,
        )
        self.assertIn("literal_multiplier_ci_lo", result)
        self.assertGreaterEqual(result["matched_estimable_fraction"], 0.95)
        self.assertGreaterEqual(result["independent_estimable_fraction"], 0.95)

    def test_write_csv_uses_empty_fields_for_undefined_values(self) -> None:
        path = self.temp_dir / "undefined.csv"
        MODULE.write_csv(path, [{"value": float("nan"), "defined": 1.5}])
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("NaN", text)
        self.assertIn(",1.5", text)

    def test_w99_comparison_uses_real_block_name(self) -> None:
        """Regression: v03 matched block f"w99_{setting}" and returned zero rows.

        The pipeline names every perturbed block ``w99_sensitivity``; the
        setting is carried by ``w99_setting``.  A P1 row under the real
        block name must produce a comparison row against the P0 baseline.
        """

        def row(block: str, setting: str, comf: float) -> dict:
            return {
                "block": block,
                "w99_setting": setting,
                "scenario": "S5",
                "metric": "TTC",
                "threshold": 1.5,
                "comf": comf,
                "delta_lo": comf - 0.1,
                "delta_hi": comf + 0.1,
                "fieller_status": "bounded",
            }

        cell_metrics = [
            row("det_matched", "P0", 0.80),
            row("w99_sensitivity", "P1", 0.88),
            row("w99_sensitivity", "P2", 0.72),
        ]
        output: list[dict] = []
        MODULE.compare_w99_settings(cell_metrics, output)
        self.assertEqual(len(output), 2)
        by_setting = {item["w99_setting"]: item for item in output}
        self.assertAlmostEqual(by_setting["P1"]["comf_percent_change"], 10.0)
        self.assertAlmostEqual(by_setting["P2"]["comf_percent_change"], -10.0)
        self.assertFalse(by_setting["P1"]["effect_direction_changed"])

    def test_end_to_end_synthetic_design(self) -> None:
        groups = {
            "det_matched": ("benchmark", "det_matched", "deterministic", "P0"),
            "det_independent": ("benchmark", "det_independent", "deterministic", "P0"),
            "sto_matched": ("benchmark", "sto_matched", "stochastic", "P0"),
            "sto_independent": ("benchmark", "sto_independent", "stochastic", "P0"),
        }
        counts: dict[tuple, int] = {}
        for block, group in groups.items():
            for replicate in range(4):
                baseline = replicate % 3
                treatment = (replicate + (1 if block.endswith("independent") else 0)) % 4
                counts[count_key(group, "S0", replicate, baseline)] = baseline
                counts[count_key(group, "S5", replicate, treatment)] = treatment
        counts_path = self.temp_dir / "counts.csv"
        fields = list(MODULE.COUNT_FIELDS)
        with counts_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, (key, value) in enumerate(counts.items()):
                writer.writerow(
                    {
                        "run_key": f"run_{index}",
                        "experiment": key[0],
                        "block": key[1],
                        "demand_process": key[2],
                        "w99_setting": key[3],
                        "scenario": key[4],
                        "replicate": key[5],
                        "root_seed": "31000",
                        "metric": key[6],
                        "threshold": key[7],
                        "conflict_type": key[8],
                        "filtered": key[9],
                        "count": value,
                    }
                )
        output_dir = self.temp_dir / "output"
        manifest = MODULE.analyze(counts_path, output_dir, 50, 19)
        self.assertTrue((output_dir / "cell_metrics.v01.csv").is_file())
        self.assertTrue((output_dir / "benchmark_comparison.v01.csv").is_file())
        self.assertTrue((output_dir / "analysis_manifest.v01.json").is_file())
        self.assertGreater(manifest["cell_metric_rows"], 0)
        self.assertGreater(manifest["comparison_rows"], 0)
        text = (output_dir / "cell_metrics.v01.csv").read_text(encoding="utf-8")
        self.assertNotIn("NaN", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
