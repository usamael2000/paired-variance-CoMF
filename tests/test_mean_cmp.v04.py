#!/usr/bin/env python3
"""Numerical tests for the mean-CMP implementation (v04).

Run directly (the dotted filename is intentionally not a conventional pytest
module name)::

    PYTHONDONTWRITEBYTECODE=1 python tests/test_mean_cmp.v04.py
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "analysis" / "mean_cmp.v04.py"
)
SPEC = importlib.util.spec_from_file_location("mean_cmp_v04", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {MODULE_PATH}")
mean_cmp = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mean_cmp
SPEC.loader.exec_module(mean_cmp)


class MeanCMPGateTests(unittest.TestCase):
    """The eight gates specified in analysis specification section 5.4."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.report: Dict[str, Any] = mean_cmp.validate_cmp_gates()
        cls.gates: Dict[str, Any] = cls.report["gates"]

    def assert_gate(self, name: str) -> Dict[str, Any]:
        self.assertIn(name, self.gates)
        gate = self.gates[name]
        self.assertTrue(
            gate["pass"],
            msg=(
                f"Gate {name} failed: {gate.get('failure_reason')}\n"
                f"details={gate.get('details')}"
            ),
        )
        return gate

    def test_gate_1_poisson_equivalence(self) -> None:
        gate = self.assert_gate("poisson_equivalence")
        self.assertLessEqual(
            gate["details"]["absolute_log_likelihood_difference"], 1.0e-8
        )
        self.assertLessEqual(
            gate["details"]["maximum_absolute_fitted_mean_difference"], 1.0e-10
        )

    def test_gate_2_exact_mean_constraint(self) -> None:
        gate = self.assert_gate("mean_constraint")
        self.assertGreaterEqual(gate["details"]["points_evaluated"], 50)
        self.assertLessEqual(
            gate["details"]["maximum_relative_mean_residual"], 1.0e-8
        )

    def test_gate_3_normalizer_tail(self) -> None:
        gate = self.assert_gate("normalizer_tail")
        self.assertLessEqual(
            gate["details"]["maximum_normalized_final_term"], 1.0e-12
        )
        self.assertLessEqual(
            gate["details"]["maximum_normalized_omitted_tail_bound"], 1.0e-12
        )

    def test_gate_4_analytic_gradient(self) -> None:
        gate = self.assert_gate("analytic_gradient")
        self.assertLessEqual(
            gate["details"]["maximum_scaled_relative_error"], 1.0e-6
        )

    def test_gate_5_observed_hessian(self) -> None:
        gate = self.assert_gate("observed_hessian")
        self.assertLessEqual(gate["details"]["maximum_scaled_asymmetry"], 1.0e-10)
        self.assertLessEqual(
            gate["details"]["maximum_scaled_central_difference_error"], 1.0e-5
        )

    def test_gate_6_synthetic_recovery(self) -> None:
        gate = self.assert_gate("synthetic_recovery")
        self.assertLessEqual(gate["details"]["intercept_absolute_error"], 0.08)
        self.assertLessEqual(
            gate["details"]["treatment_log_ratio_absolute_error"], 0.08
        )
        self.assertLessEqual(gate["details"]["log_nu_absolute_error"], 0.12)

    def test_gate_7_cluster_covariance_psd(self) -> None:
        gate = self.assert_gate("cluster_psd")
        self.assertGreaterEqual(
            gate["details"]["minimum_eigenvalue"],
            gate["details"]["minimum_allowed_eigenvalue"],
        )

    def test_gate_8_structured_failures(self) -> None:
        gate = self.assert_gate("failure_reporting")
        boundary = gate["details"]["zero_mean_boundary"]
        nonconvergence = gate["details"]["zero_iteration_nonconvergence"]
        single_pair = gate["details"]["single_pair_boundary"]
        self.assertEqual(boundary["status"], "boundary")
        self.assertEqual(boundary["failure_type"], "zero_mean_group_boundary")
        self.assertIsNotNone(boundary["failure_reason"])
        self.assertEqual(nonconvergence["status"], "nonconverged")
        self.assertEqual(
            nonconvergence["failure_type"], "likelihood_nonconvergence"
        )
        self.assertIsNotNone(nonconvergence["failure_reason"])
        self.assertEqual(single_pair["status"], "boundary")
        self.assertEqual(
            single_pair["failure_type"], "insufficient_clusters"
        )
        self.assertIsNotNone(single_pair["failure_reason"])

    def test_report_shape(self) -> None:
        self.assertEqual(self.report["gate_count"], 8)
        self.assertEqual(self.report["passed_gate_count"], 8)
        self.assertTrue(self.report["overall_pass"])
        self.assertEqual(self.report["failures"], [])


class MeanCMPPublicInterfaceTests(unittest.TestCase):
    """Focused checks of the public fitting and solver interfaces."""

    def test_public_fit_returns_all_rows_and_cluster_diagnostics(self) -> None:
        rng = __import__("numpy").random.default_rng(9)
        base = rng.poisson(1.0, size=30)
        treatment = rng.poisson(1.5, size=30)
        result = mean_cmp.fit_cmp_cell(base, treatment, max_iter=50)
        payload = result.as_dict()
        self.assertEqual(payload["n_obs"], 60)
        self.assertEqual(payload["n_clusters"], 30)
        self.assertEqual(payload["p"], 2)
        self.assertIsNotNone(payload["failure_reason"] or payload["beta"])
        self.assertIn(payload["status"], {"converged", "boundary", "nonconverged"})

    def test_large_mean_underdispersed_cell_converges(self) -> None:
        """Regression for the v03 gradient-tolerance stall.

        v03 required max|score| <= 1e-4 absolutely; on large-mean,
        strongly underdispersed cells (archived PET: means ~470, nu ~4-5,
        n=200) the optimizer reaches the MLE with relative log-likelihood
        change exactly 0.0 but residual score components of order
        1e-4..3e-4, then stalls to the iteration cap and reports
        nonconvergence.  v04 scales the tolerance with sqrt(n).
        """
        base, treatment, _truth = mean_cmp._synthetic_mean_cmp_data(
            seed=20261213,
            n_pairs=100,
            intercept=math.log(470.0),
            treatment_log_ratio=math.log(1.01),
            nu=4.1,
        )
        result = mean_cmp.fit_cmp_cell(base, treatment)
        self.assertTrue(
            result.converged,
            f"expected convergence, got status={result.status} "
            f"reason={result.failure_reason} iterations={result.iterations}",
        )
        self.assertIsNotNone(result.treatment_ratio)
        self.assertAlmostEqual(result.treatment_ratio, 1.01, delta=0.03)
        self.assertGreater(result.nu, 2.0)

    def test_public_solver_reports_exact_residual(self) -> None:
        solution = mean_cmp.solve_lambda(2.5, 0.9)
        self.assertTrue(solution["converged"])
        self.assertLessEqual(solution["relative_mean_residual"], 1.0e-8)
        self.assertLessEqual(solution["normalizer"]["normalized_final_term"], 1.0e-12)
        self.assertLessEqual(
            solution["normalizer"]["normalized_omitted_tail_bound"], 1.0e-12
        )

    def test_prescribed_score_discrepancy_is_reported(self) -> None:
        """The request's dispersion expression is not silently called exact."""

        gate = self.report_gate()
        details = gate["details"]
        self.assertIn(
            "prescribed_formula_scaled_discrepancy", details
        )
        self.assertIn(
            "prescribed_formula_is_likelihood_consistent", details
        )

    @classmethod
    def report_gate(cls) -> Dict[str, Any]:
        if not hasattr(cls, "_cached_report"):
            cls._cached_report = mean_cmp.validate_cmp_gates()
        return cls._cached_report["gates"]["analytic_gradient"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
