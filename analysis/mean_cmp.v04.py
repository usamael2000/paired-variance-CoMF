#!/usr/bin/env python3
"""Mean-parameterized Conway--Maxwell--Poisson regression (v03).

This module implements the constant-dispersion mean-CMP model in Huang (2017),
with ``log(mu_i) = X_i beta``, ``X = [1, treatment]``, and positive constant
``nu``.  The exact mean constraint is solved for the CMP rate ``lambda`` at
every evaluated mean.

The implementation is deliberately dependency-light (NumPy and SciPy only),
records numerical failures rather than dropping observations, and provides
pair-clustered sandwich inference over matched baseline/treatment runs.

Primary source
--------------
Huang, A. (2017). Mean-parametrized Conway-Maxwell-Poisson regression models
for dispersed counts. Statistical Modelling 17:359-380.
https://doi.org/10.1177/1471082X17697749

Important score note
--------------------
The exact derivative of the stated mean-CMP log-likelihood with respect to
``nu`` is

    d ell / d log(nu) = nu * [
        (y - mu) * (L2 - mu * L1) / Var
        - (log(y!) - L1)
    ],

where ``L1 = E[log(Y!)]`` and ``L2 = E[Y log(Y!)]`` under the mean-CMP law.
This is the expression used for optimization and sandwich scores.  The
prescribed expression requested for this implementation,

    nu * (y - mu) * (lambda * L2 - mu * L1) / Var,

is also implemented and compared numerically with the likelihood derivative
by :func:`validate_cmp_gates`; its discrepancy is reported rather than hidden.

CLI
---
Run all eight numerical gates and write a compact JSON report::

    python analysis/mean_cmp.v03.py --validate

The default report directory is
``revised_version_Dec11_2026/simulation_products/cmp_validation/`` relative
to this repository's parent release directory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize


__all__ = [
    "CMPNumericalError",
    "cmp_log_likelihood",
    "fit_cmp_cell",
    "normalizer_summary",
    "solve_lambda",
    "validate_cmp_gates",
]


TAIL_TOL = 1.0e-12
INTERNAL_TAIL_TOL = 1.0e-14
MEAN_RESIDUAL_TOL = 1.0e-8
MAX_NORMALIZER_TERMS = 100_000
LOG_NU_LOWER = math.log(1.0e-4)
LOG_NU_UPPER = math.log(1.0e4)
LOG_FACTORIAL_FLOAT = np.array([math.lgamma(k + 1.0) for k in range(256)], dtype=float)


class CMPNumericalError(RuntimeError):
    """Structured numerical failure raised by an internal CMP calculation."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def as_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


@dataclass(frozen=True)
class NormalizerResult:
    """Truncated CMP normalizer and distribution moments."""

    log_lambda: float
    nu: float
    log_z: float
    mean: float
    variance: float
    l1: float
    l2: float
    normalized_final_term: float
    normalized_omitted_tail_bound: float
    terms_used: int
    tail_ratio_bound: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "log_lambda": self.log_lambda,
            "nu": self.nu,
            "log_z": self.log_z,
            "mean": self.mean,
            "variance": self.variance,
            "l1": self.l1,
            "l2": self.l2,
            "normalized_final_term": self.normalized_final_term,
            "normalized_omitted_tail_bound": self.normalized_omitted_tail_bound,
            "terms_used": self.terms_used,
            "tail_ratio_bound": self.tail_ratio_bound,
        }


@dataclass(frozen=True)
class LambdaSolution:
    """Rate solving the exact mean constraint."""

    mu: float
    nu: float
    log_lambda: float
    lambda_value: float
    mean_residual: float
    relative_mean_residual: float
    normalizer: NormalizerResult
    root_iterations: int
    converged: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "mu": self.mu,
            "nu": self.nu,
            "log_lambda": self.log_lambda,
            "lambda": self.lambda_value,
            "mean_residual": self.mean_residual,
            "relative_mean_residual": self.relative_mean_residual,
            "root_iterations": self.root_iterations,
            "converged": self.converged,
            "normalizer": self.normalizer.as_dict(),
        }


@dataclass(frozen=True)
class LikelihoodEvaluation:
    """Exact log-likelihood, scores, and numerical diagnostics."""

    log_likelihood: float
    beta: np.ndarray
    log_nu: float
    nu: float
    mu: np.ndarray
    lambda_values: np.ndarray
    variances: np.ndarray
    l1_values: np.ndarray
    l2_values: np.ndarray
    score_beta: np.ndarray
    score_log_nu: np.ndarray
    prescribed_score_log_nu: np.ndarray
    mean_residuals: np.ndarray
    relative_mean_residuals: np.ndarray
    max_normalized_final_term: float
    max_normalized_omitted_tail_bound: float
    max_terms_used: int

    @property
    def gradient(self) -> np.ndarray:
        """Total gradient ordered as (beta_0, beta_1, log_nu)."""

        return np.concatenate((self.score_beta, [self.score_log_nu]))


@dataclass(frozen=True)
class FitResult:
    """Structured result returned by :func:`fit_cmp_cell`."""

    status: str
    converged: bool
    failure_reason: Optional[str]
    failure_type: Optional[str]
    n_obs: int
    n_clusters: int
    p: int
    iterations: int
    log_likelihood: Optional[float]
    beta: Optional[np.ndarray]
    nu: Optional[float]
    log_nu: Optional[float]
    standard_errors: Optional[np.ndarray]
    covariance: Optional[np.ndarray]
    treatment_ratio: Optional[float]
    treatment_ratio_ci: Optional[Tuple[float, float]]
    covariance_min_eigenvalue: Optional[float]
    covariance_max_eigenvalue: Optional[float]
    covariance_psd_tolerance: Optional[float]
    score_at_solution: Optional[np.ndarray]
    max_mean_relative_residual: Optional[float]
    max_normalized_final_term: Optional[float]
    max_normalized_omitted_tail_bound: Optional[float]
    cluster_correction: Optional[float]
    boundary_flags: Tuple[str, ...]
    diagnostics: Dict[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        def array_or_none(value: Optional[np.ndarray]) -> Optional[List[float]]:
            if value is None:
                return None
            return [float(item) for item in np.asarray(value).ravel()]

        return {
            "status": self.status,
            "converged": self.converged,
            "failure_reason": self.failure_reason,
            "failure_type": self.failure_type,
            "n_obs": self.n_obs,
            "n_clusters": self.n_clusters,
            "p": self.p,
            "iterations": self.iterations,
            "log_likelihood": self.log_likelihood,
            "beta": array_or_none(self.beta),
            "nu": self.nu,
            "log_nu": self.log_nu,
            "standard_errors": array_or_none(self.standard_errors),
            "covariance": (
                None
                if self.covariance is None
                else [[float(v) for v in row] for row in np.asarray(self.covariance)]
            ),
            "treatment_ratio": self.treatment_ratio,
            "treatment_ratio_ci": (
                None
                if self.treatment_ratio_ci is None
                else [float(self.treatment_ratio_ci[0]), float(self.treatment_ratio_ci[1])]
            ),
            "covariance_min_eigenvalue": self.covariance_min_eigenvalue,
            "covariance_max_eigenvalue": self.covariance_max_eigenvalue,
            "covariance_psd_tolerance": self.covariance_psd_tolerance,
            "score_at_solution": array_or_none(self.score_at_solution),
            "max_mean_relative_residual": self.max_mean_relative_residual,
            "max_normalized_final_term": self.max_normalized_final_term,
            "max_normalized_omitted_tail_bound": self.max_normalized_omitted_tail_bound,
            "cluster_correction": self.cluster_correction,
            "boundary_flags": list(self.boundary_flags),
            "diagnostics": self.diagnostics,
        }


def _as_count_vector(values: Any, name: str) -> np.ndarray:
    """Validate and return a one-dimensional integer count vector."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(array < 0):
        raise ValueError(f"{name} contains negative values")
    rounded = np.rint(array)
    if not np.allclose(array, rounded, rtol=0.0, atol=1.0e-10):
        raise ValueError(f"{name} contains non-integer counts")
    return rounded.astype(np.int64)


def _log_factorial_array(values: np.ndarray) -> np.ndarray:
    """Vectorized log-factorial values for nonnegative integer counts."""

    values = np.asarray(values, dtype=np.int64)
    result = np.empty(values.shape, dtype=float)
    small = values < LOG_FACTORIAL_FLOAT.size
    if np.any(small):
        result[small] = LOG_FACTORIAL_FLOAT[values[small]]
    if np.any(~small):
        result[~small] = np.vectorize(math.lgamma, otypes=[float])(values[~small] + 1.0)
    return result


def _logsumexp(values: Sequence[float]) -> float:
    """Stable scalar log-sum-exp."""

    array = np.asarray(values, dtype=float)
    maximum = float(np.max(array))
    if not np.isfinite(maximum):
        raise CMPNumericalError(
            "nonfinite_logsumexp",
            "The log-sum-exp input contains a non-finite maximum.",
        )
    return maximum + float(math.log(np.sum(np.exp(array - maximum))))


def _normalizer_core(
    log_lambda: float,
    nu: float,
    tail_tol: float = TAIL_TOL,
    max_terms: int = MAX_NORMALIZER_TERMS,
    include_terms: bool = False,
) -> Tuple[NormalizerResult, Optional[np.ndarray]]:
    """Compute an adaptive log-sum-exp CMP normalizer and moments.

    The omitted tail is bounded after the CMP term ratio becomes decreasing.
    If ``t_k`` denotes term ``k`` and ``r = t_{k+2}/t_{k+1} < 1``, then

        sum_{j=k+1}^infinity t_j <= t_{k+1} / (1 - r).

    Both the normalized final included term and this normalized omitted-tail
    bound must be below the requested tolerance.
    """

    if not np.isfinite(log_lambda):
        raise CMPNumericalError(
            "invalid_log_lambda",
            "log(lambda) must be finite.",
            log_lambda=float(log_lambda),
        )
    if not np.isfinite(nu) or nu <= 0.0:
        raise CMPNumericalError(
            "invalid_dispersion",
            "nu must be finite and strictly positive.",
            nu=float(nu),
        )
    if not np.isfinite(tail_tol) or tail_tol <= 0.0:
        raise CMPNumericalError(
            "invalid_tail_tolerance",
            "tail_tol must be finite and strictly positive.",
            tail_tol=float(tail_tol),
        )

    stop_tol = min(float(tail_tol), INTERNAL_TAIL_TOL)
    log_terms: List[float] = [0.0]
    log_term = 0.0
    log_factorial = 0.0
    log_factorials: List[float] = [0.0]
    next_log_term = log_term
    next_log_factorial = log_factorial
    tail_ratio = math.inf
    tail_log_bound = math.inf
    normalized_final = math.inf
    normalized_tail = math.inf

    # Maintain the log-sum-exp in O(1) per term.  Recomputing the sum over
    # all terms at every iteration would make difficult tails quadratic.
    maximum_log_term = 0.0
    scaled_sum = 1.0
    for k in range(1, max_terms + 1):
        log_factorial += math.log(k)
        log_term += log_lambda - nu * math.log(k)
        if not np.isfinite(log_term):
            raise CMPNumericalError(
                "normalizer_term_overflow",
                "A CMP normalizer term overflowed in log space.",
                log_lambda=float(log_lambda),
                nu=float(nu),
                term=int(k),
            )
        log_terms.append(log_term)
        log_factorials.append(log_factorial)

        if log_term > maximum_log_term:
            scaled_sum = scaled_sum * math.exp(maximum_log_term - log_term) + 1.0
            maximum_log_term = log_term
        else:
            scaled_sum += math.exp(log_term - maximum_log_term)
        log_z = maximum_log_term + math.log(scaled_sum)
        normalized_final = math.exp(log_term - log_z)

        # The next omitted term is t_{k+1}; the next ratio is t_{k+2}/t_{k+1}.
        next_log_term = log_term + log_lambda - nu * math.log(k + 1)
        next_log_factorial = log_factorial + math.log(k + 1)
        log_ratio = log_lambda - nu * math.log(k + 2)
        if log_ratio < 0.0:
            tail_ratio = math.exp(log_ratio)
            tail_log_bound = next_log_term - math.log1p(-tail_ratio)
            normalized_tail = math.exp(tail_log_bound - log_z)
        else:
            tail_ratio = math.inf
            tail_log_bound = math.inf
            normalized_tail = math.inf

        if (
            k >= 3
            and normalized_final <= stop_tol
            and normalized_tail <= stop_tol
        ):
            terms_array = np.asarray(log_terms, dtype=float) if include_terms else None
            probabilities = np.exp(np.asarray(log_terms, dtype=float) - log_z)
            mean = float(np.dot(np.arange(k + 1, dtype=float), probabilities))
            second_moment = float(
                np.dot(np.arange(k + 1, dtype=float) ** 2, probabilities)
            )
            l1 = float(np.dot(np.asarray(log_factorials), probabilities))
            l2 = float(
                np.dot(
                    np.arange(k + 1, dtype=float) * np.asarray(log_factorials),
                    probabilities,
                )
            )
            variance = max(0.0, second_moment - mean * mean)
            if not np.isfinite(variance) or variance <= 0.0:
                raise CMPNumericalError(
                    "nonpositive_variance",
                    "The CMP variance is not strictly positive.",
                    log_lambda=float(log_lambda),
                    nu=float(nu),
                    variance=float(variance),
                )
            result = NormalizerResult(
                log_lambda=float(log_lambda),
                nu=float(nu),
                log_z=float(log_z),
                mean=mean,
                variance=float(variance),
                l1=l1,
                l2=l2,
                normalized_final_term=float(normalized_final),
                normalized_omitted_tail_bound=float(normalized_tail),
                terms_used=int(k + 1),
                tail_ratio_bound=float(tail_ratio),
            )
            return result, terms_array

    raise CMPNumericalError(
        "normalizer_iteration_limit",
        "The adaptive CMP normalizer did not meet its tail criterion.",
        log_lambda=float(log_lambda),
        nu=float(nu),
        terms_used=int(max_terms),
        normalized_final_term=float(normalized_final),
        normalized_omitted_tail_bound=float(normalized_tail),
    )


@lru_cache(maxsize=8192)
def _normalizer_cached(
    log_lambda: float,
    nu: float,
    tail_tol: float,
    max_terms: int,
) -> NormalizerResult:
    result, _ = _normalizer_core(
        float(log_lambda),
        float(nu),
        tail_tol=float(tail_tol),
        max_terms=int(max_terms),
        include_terms=False,
    )
    return result


def normalizer_summary(
    log_lambda: float,
    nu: float,
    tail_tol: float = TAIL_TOL,
    max_terms: int = MAX_NORMALIZER_TERMS,
) -> Dict[str, Any]:
    """Public adaptive-normalizer summary."""

    result = _normalizer_cached(
        float(log_lambda), float(nu), float(tail_tol), int(max_terms)
    )
    return result.as_dict()


@lru_cache(maxsize=8192)
def _solve_lambda_cached(
    mu: float,
    nu: float,
    rel_tol: float,
    tail_tol: float,
    max_terms: int,
) -> LambdaSolution:
    """Cached bracketed root solve for the exact mean constraint."""

    if not np.isfinite(mu) or mu <= 0.0:
        raise CMPNumericalError(
            "nonpositive_mean",
            "The log-linked mean must be finite and strictly positive.",
            mu=float(mu),
        )
    if not np.isfinite(nu) or nu <= 0.0:
        raise CMPNumericalError(
            "invalid_dispersion",
            "nu must be finite and strictly positive.",
            nu=float(nu),
        )

    def mean_at(log_lambda: float) -> float:
        summary = _normalizer_cached(log_lambda, nu, tail_tol, max_terms)
        return summary.mean

    # Bracket around the Poisson-equivalent rate and expand locally.  This
    # avoids evaluating an arbitrary extreme rate (for example exp(30)) whose
    # CMP mode could require an impractical number of exact-sum terms.
    center = math.log(mu)
    center_value = mean_at(center)
    bracket_expansions = 0
    if center_value < mu:
        lower = center
        lower_value = center_value
        upper = center + 1.0
        upper_value = mean_at(upper)
        while upper_value < mu and bracket_expansions < 100:
            lower = upper
            lower_value = upper_value
            upper += 1.0
            upper_value = mean_at(upper)
            bracket_expansions += 1
    elif center_value > mu:
        upper = center
        upper_value = center_value
        lower = center - 1.0
        lower_value = mean_at(lower)
        while lower_value > mu and bracket_expansions < 100:
            upper = lower
            upper_value = lower_value
            lower -= 1.0
            lower_value = mean_at(lower)
            bracket_expansions += 1
    else:
        lower = center - 1.0e-6
        upper = center + 1.0e-6
        lower_value = mean_at(lower)
        upper_value = mean_at(upper)

    if lower_value > mu or upper_value < mu:
        raise CMPNumericalError(
            "mean_constraint_bracket_failure",
            "Could not bracket the monotone mean constraint.",
            mu=float(mu),
            nu=float(nu),
            lower=float(lower),
            upper=float(upper),
            lower_mean=float(lower_value),
            upper_mean=float(upper_value),
        )

    root_output = optimize.brentq(
        lambda value: mean_at(value) - mu,
        lower,
        upper,
        xtol=5.0e-15,
        rtol=4.0 * np.finfo(float).eps,
        maxiter=300,
        full_output=True,
        disp=True,
    )
    # SciPy releases differ in whether ``full_output`` returns RootResults
    # directly or a ``(root, RootResults)`` tuple.
    if isinstance(root_output, tuple):
        root_value, root_results = root_output
    else:
        root_value, root_results = root_output, None
    log_lambda = float(root_value)
    iterations = (
        int(root_results.iterations)
        if root_results is not None and hasattr(root_results, "iterations")
        else 0
    )

    # Newton refinement in log(lambda): d E[Y] / d log(lambda) = Var(Y).
    for _ in range(12):
        summary = _normalizer_cached(log_lambda, nu, tail_tol, max_terms)
        residual = mu - summary.mean
        if abs(residual) / max(1.0, mu) <= max(rel_tol * 0.1, 1.0e-12):
            break
        if summary.variance <= 0.0 or not np.isfinite(summary.variance):
            break
        candidate = log_lambda + residual / summary.variance
        if not (lower < candidate < upper):
            break
        candidate_summary = _normalizer_cached(candidate, nu, tail_tol, max_terms)
        if abs(candidate_summary.mean - mu) >= abs(summary.mean - mu):
            break
        log_lambda = float(candidate)
        iterations += 1

    summary = _normalizer_cached(log_lambda, nu, tail_tol, max_terms)
    residual = summary.mean - mu
    relative_residual = abs(residual) / max(1.0, abs(mu))
    if relative_residual > rel_tol:
        raise CMPNumericalError(
            "mean_constraint_nonconvergence",
            "The solved rate does not satisfy the requested relative mean residual.",
            mu=float(mu),
            nu=float(nu),
            log_lambda=float(log_lambda),
            mean_residual=float(residual),
            relative_mean_residual=float(relative_residual),
            requested_relative_tolerance=float(rel_tol),
        )
    return LambdaSolution(
        mu=float(mu),
        nu=float(nu),
        log_lambda=float(log_lambda),
        lambda_value=float(math.exp(log_lambda)),
        mean_residual=float(residual),
        relative_mean_residual=float(relative_residual),
        normalizer=summary,
        root_iterations=iterations,
        converged=True,
    )


def solve_lambda(
    mu: float,
    nu: float,
    rel_tol: float = MEAN_RESIDUAL_TOL,
    tail_tol: float = TAIL_TOL,
    max_terms: int = MAX_NORMALIZER_TERMS,
) -> Dict[str, Any]:
    """Solve ``lambda(mu, nu)`` under the exact mean constraint.

    The returned dictionary records the absolute and relative mean residual,
    root iterations, and the adaptive-normalizer tail diagnostics.
    """

    solution = _solve_lambda_cached(
        float(mu), float(nu), float(rel_tol), float(tail_tol), int(max_terms)
    )
    return solution.as_dict()


def _design_matrix(y_base: np.ndarray, y_treatment: np.ndarray) -> np.ndarray:
    n_pairs = int(y_base.size)
    design = np.zeros((2 * n_pairs, 2), dtype=float)
    design[:n_pairs, 0] = 1.0
    design[n_pairs:, 0] = 1.0
    design[n_pairs:, 1] = 1.0
    return design


def _poisson_irls(
    x: np.ndarray,
    y: np.ndarray,
    max_iter: int = 100,
    rel_tol: float = 1.0e-12,
) -> Tuple[np.ndarray, bool, Optional[str]]:
    """Self-contained Poisson IRLS used only for starting coefficients."""

    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return np.zeros(x.shape[1]), False, "empty_response"

    # Safe group-mean starting values avoid the all-zero intercept singularity.
    beta = np.zeros(x.shape[1], dtype=float)
    positive_means = []
    for column in range(x.shape[1]):
        values = x[:, column]
        unique = np.unique(values)
        if unique.size == 1:
            positive_means.append(float(np.mean(y)))
            continue
        means = [np.mean(y[values == level]) for level in unique]
        positive_means.append(float(np.mean(means)))
    intercept_mean = max(positive_means[0], 1.0e-6)
    beta[0] = math.log(intercept_mean)
    if x.shape[1] > 1 and np.unique(x[:, 1]).size > 1:
        base_mask = x[:, 1] == np.min(x[:, 1])
        treatment_mask = ~base_mask
        base_mean = float(np.mean(y[base_mask]))
        treatment_mean = float(np.mean(y[treatment_mask]))
        if base_mean > 0.0 and treatment_mean > 0.0:
            beta[1] = math.log(treatment_mean / base_mean)

    for _ in range(max_iter):
        eta = x @ beta
        eta = np.clip(eta, -700.0, 700.0)
        mu = np.exp(eta)
        weights = mu
        working = eta + (y - mu) / np.maximum(mu, 1.0e-300)
        information = x.T @ (weights[:, None] * x)
        score = x.T @ (y - mu)
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return beta, False, "poisson_irls_singular_information"
        beta_new = beta + step
        if not np.all(np.isfinite(beta_new)):
            return beta, False, "poisson_irls_nonfinite_solution"
        if np.max(np.abs(beta_new - beta)) <= rel_tol * max(
            1.0, float(np.max(np.abs(beta_new)))
        ):
            return beta_new, True, None
        beta = beta_new

    return beta, False, "poisson_irls_iteration_limit"


def _prescribed_log_nu_score(
    y: np.ndarray,
    mu: np.ndarray,
    variances: np.ndarray,
    lambda_values: np.ndarray,
    l1_values: np.ndarray,
    l2_values: np.ndarray,
    nu: float,
) -> np.ndarray:
    """Score expression prescribed in the implementation request.

    This is retained as a transparent diagnostic.  It is not the derivative
    of Huang's stated log-likelihood (see the module docstring).
    """

    return (
        nu
        * (y - mu)
        * (lambda_values * l2_values - mu * l1_values)
        / variances
    )


def _cmp_evaluation(
    y: np.ndarray,
    x: np.ndarray,
    beta: np.ndarray,
    log_nu: float,
    mean_rel_tol: float = MEAN_RESIDUAL_TOL,
    tail_tol: float = TAIL_TOL,
    max_terms: int = MAX_NORMALIZER_TERMS,
) -> LikelihoodEvaluation:
    """Evaluate the exact log-likelihood and exact analytic scores."""

    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (x.shape[1],):
        raise CMPNumericalError(
            "invalid_beta_shape",
            "beta does not match the design matrix.",
            beta_shape=list(beta.shape),
            design_shape=list(x.shape),
        )
    if not np.isfinite(log_nu):
        raise CMPNumericalError(
            "invalid_log_nu",
            "log(nu) must be finite.",
            log_nu=float(log_nu),
        )
    nu = math.exp(float(log_nu))
    if not np.isfinite(nu) or nu <= 0.0:
        raise CMPNumericalError(
            "invalid_dispersion",
            "nu must be finite and strictly positive.",
            log_nu=float(log_nu),
        )

    eta = x @ beta
    if np.any(eta > 700.0) or np.any(eta < -745.0):
        raise CMPNumericalError(
            "invalid_fitted_mean",
            "The fitted log mean is outside the finite exponential range.",
            minimum_eta=float(np.min(eta)),
            maximum_eta=float(np.max(eta)),
        )
    mu = np.exp(eta)
    if np.any(~np.isfinite(mu)) or np.any(mu <= 0.0):
        raise CMPNumericalError(
            "invalid_fitted_mean",
            "All fitted means must be finite and strictly positive.",
        )

    unique_mu = np.unique(mu)
    distribution_by_mu: Dict[float, LambdaSolution] = {}
    for value in unique_mu:
        distribution_by_mu[float(value)] = _solve_lambda_cached(
            float(value),
            nu,
            float(mean_rel_tol),
            float(tail_tol),
            int(max_terms),
        )

    lambda_values = np.empty_like(mu)
    variances = np.empty_like(mu)
    l1_values = np.empty_like(mu)
    l2_values = np.empty_like(mu)
    log_z_values = np.empty_like(mu)
    mean_residuals = np.empty_like(mu)
    relative_mean_residuals = np.empty_like(mu)
    final_terms: List[float] = []
    tail_bounds: List[float] = []
    terms_used: List[int] = []

    for index, value in enumerate(mu):
        solution = distribution_by_mu[float(value)]
        normalizer = solution.normalizer
        lambda_values[index] = solution.lambda_value
        variances[index] = normalizer.variance
        l1_values[index] = normalizer.l1
        l2_values[index] = normalizer.l2
        log_z_values[index] = normalizer.log_z
        mean_residuals[index] = solution.mean_residual
        relative_mean_residuals[index] = solution.relative_mean_residual
        final_terms.append(normalizer.normalized_final_term)
        tail_bounds.append(normalizer.normalized_omitted_tail_bound)
        terms_used.append(normalizer.terms_used)

    log_factorial_y = _log_factorial_array(y)
    log_likelihood = float(
        np.sum(y * np.log(lambda_values) - nu * log_factorial_y - log_z_values)
    )

    beta_natural_scores = mu * (y - mu) / variances
    score_beta = x.T @ beta_natural_scores

    # Exact score of Huang's likelihood with respect to log(nu).
    a_term = l2_values - mu * l1_values
    score_log_nu = float(
        np.sum(
            nu
            * (
                (y - mu) * a_term / variances
                - (log_factorial_y - l1_values)
            )
        )
    )
    prescribed_score = _prescribed_log_nu_score(
        y, mu, variances, lambda_values, l1_values, l2_values, nu
    )

    return LikelihoodEvaluation(
        log_likelihood=log_likelihood,
        beta=beta.copy(),
        log_nu=float(log_nu),
        nu=float(nu),
        mu=mu,
        lambda_values=lambda_values,
        variances=variances,
        l1_values=l1_values,
        l2_values=l2_values,
        score_beta=score_beta,
        score_log_nu=score_log_nu,
        prescribed_score_log_nu=prescribed_score,
        mean_residuals=mean_residuals,
        relative_mean_residuals=relative_mean_residuals,
        max_normalized_final_term=float(max(final_terms)),
        max_normalized_omitted_tail_bound=float(max(tail_bounds)),
        max_terms_used=int(max(terms_used)),
    )


def cmp_log_likelihood(
    y: Sequence[int],
    beta: Sequence[float],
    log_nu: float,
    treatment: Optional[Sequence[int]] = None,
    return_details: bool = False,
) -> Any:
    """Evaluate the exact mean-CMP log-likelihood.

    ``treatment`` defaults to half baseline observations and half treatment
    observations, matching :func:`fit_cmp_cell`'s paired input layout.
    """

    y_array = _as_count_vector(y, "y")
    if treatment is None:
        if y_array.size % 2 != 0:
            raise ValueError("y must have an even length when treatment is omitted")
        half = y_array.size // 2
        treatment_array = np.concatenate(
            (np.zeros(half, dtype=np.int64), np.ones(half, dtype=np.int64))
        )
    else:
        treatment_array = _as_count_vector(treatment, "treatment")
        if treatment_array.size != y_array.size:
            raise ValueError("y and treatment must have the same length")
        if not np.all(np.isin(treatment_array, [0, 1])):
            raise ValueError("treatment must contain only 0 and 1")
    x = np.column_stack((np.ones(y_array.size), treatment_array.astype(float)))
    evaluation = _cmp_evaluation(
        y_array.astype(float), x, np.asarray(beta, dtype=float), float(log_nu)
    )
    if return_details:
        return evaluation
    return evaluation.log_likelihood


def _numerical_gradient(
    objective: Callable[[np.ndarray], float],
    point: np.ndarray,
    step: float = 1.0e-6,
) -> np.ndarray:
    """Central finite-difference gradient with component-scaled steps."""

    point = np.asarray(point, dtype=float)
    gradient = np.empty(point.size, dtype=float)
    for index in range(point.size):
        local_step = step * max(1.0, abs(float(point[index])))
        plus = point.copy()
        minus = point.copy()
        plus[index] += local_step
        minus[index] -= local_step
        gradient[index] = (objective(plus) - objective(minus)) / (2.0 * local_step)
    return gradient


def _maximize_with_halving(
    y: np.ndarray,
    x: np.ndarray,
    beta_start: np.ndarray,
    log_nu_start: float,
    max_iter: int,
    rel_tol: float,
) -> Tuple[np.ndarray, float, int, bool, Optional[str], Dict[str, Any]]:
    """Damped BFGS maximization with explicit likelihood-decrease halving."""

    theta = np.concatenate((np.asarray(beta_start, dtype=float), [float(log_nu_start)]))
    evaluation = _cmp_evaluation(y, x, theta[:-1], theta[-1])
    current_ll = evaluation.log_likelihood
    current_gradient = evaluation.gradient
    # Minimize the negative log-likelihood with BFGS.  The inverse Hessian is
    # therefore an approximation to the inverse observed Hessian of the
    # negative log-likelihood.
    inverse_hessian = np.eye(theta.size, dtype=float)
    diagnostics: Dict[str, Any] = {
        "optimizer": "damped_bfgs_with_likelihood_decrease_halving",
        "accepted_step_sizes": [],
        "relative_log_likelihood_changes": [],
    }
    accepted_steps: List[float] = []
    relative_changes: List[float] = []

    if max_iter <= 0:
        return theta, current_ll, 0, False, "iteration_limit_zero", diagnostics

    # The gradient is a sum of per-observation scores, so a fixed absolute
    # tolerance is not scale-free: for large-mean, strongly underdispersed
    # cells the optimizer reaches the MLE (relative log-likelihood change
    # exactly 0.0) with residual score components of order 1e-4..3e-4 at
    # n=200 and then stalls to the iteration cap without ever satisfying a
    # fixed 1e-4 cutoff (mean_cmp.v03 defect on the archived PET cells,
    # diagnosed against an independent scipy fit of the same likelihood).
    # Scale the tolerance with sqrt(n) so the per-observation tolerance
    # remains 1e-4.
    gradient_tolerance = 1.0e-4 * max(1.0, float(np.sqrt(y.size)))

    for iteration in range(1, max_iter + 1):
        gradient = current_gradient
        # The objective being minimized is f(theta) = -logL(theta), so its
        # gradient is -gradient.  BFGS then proposes
        # d = -H_f^{-1} grad(f) = -H_f^{-1}(-gradient).
        negative_gradient = -gradient
        direction = -(inverse_hessian @ negative_gradient)
        directional_derivative = float(negative_gradient @ direction)
        if (
            not np.all(np.isfinite(direction))
            or directional_derivative >= -1.0e-14
        ):
            inverse_hessian = np.eye(theta.size, dtype=float)
            direction = -negative_gradient
            directional_derivative = float(negative_gradient @ direction)
        if directional_derivative >= 0.0:
            return (
                theta,
                current_ll,
                iteration,
                False,
                "optimizer_no_ascent_direction",
                diagnostics,
            )

        # Limit the first trial step so that the dispersion coordinate remains
        # inside its positive-nu log domain.  Recompute the directional
        # derivative after this feasible scaling; using the derivative of the
        # unbounded direction would make the Armijo test inconsistent.
        step = 1.0
        if direction[-1] > 0.0:
            step = min(
                step,
                (LOG_NU_UPPER - theta[-1]) / direction[-1],
            )
        elif direction[-1] < 0.0:
            step = min(
                step,
                (LOG_NU_LOWER - theta[-1]) / direction[-1],
            )
        if not np.isfinite(step) or step <= 0.0:
            return (
                theta,
                current_ll,
                iteration,
                False,
                "optimizer_invalid_feasible_step",
                diagnostics,
            )
        feasible_directional_derivative = step * directional_derivative
        accepted = False
        candidate_theta: Optional[np.ndarray] = None
        candidate_evaluation: Optional[LikelihoodEvaluation] = None
        for _ in range(80):
            proposal = theta + step * direction
            proposal[-1] = float(np.clip(proposal[-1], LOG_NU_LOWER, LOG_NU_UPPER))
            try:
                proposal_evaluation = _cmp_evaluation(
                    y, x, proposal[:-1], proposal[-1]
                )
            except CMPNumericalError:
                step *= 0.5
                feasible_directional_derivative = step * directional_derivative
                continue
            # Equivalent Armijo test written for the minimized negative
            # log-likelihood: f_new <= f + c1 * step * grad(f)'d.
            armijo_negative = (
                -current_ll + 1.0e-4 * feasible_directional_derivative
            )
            if -proposal_evaluation.log_likelihood <= armijo_negative + 1.0e-12:
                candidate_theta = proposal
                candidate_evaluation = proposal_evaluation
                accepted = True
                break
            step *= 0.5
            feasible_directional_derivative = step * directional_derivative

        if not accepted or candidate_theta is None or candidate_evaluation is None:
            return (
                theta,
                current_ll,
                iteration,
                False,
                "optimizer_line_search_failed",
                diagnostics,
            )

        new_theta = candidate_theta
        new_evaluation = candidate_evaluation
        new_gradient = new_evaluation.gradient
        step_vector = new_theta - theta
        negative_gradient_change = -(new_gradient - gradient)
        curvature = float(step_vector @ negative_gradient_change)
        if curvature > 1.0e-12 * np.linalg.norm(step_vector) * max(
            1.0, np.linalg.norm(negative_gradient_change)
        ):
            rho = 1.0 / curvature
            identity = np.eye(theta.size, dtype=float)
            left = identity - rho * np.outer(step_vector, negative_gradient_change)
            inverse_hessian = (
                left @ inverse_hessian @ left.T + rho * np.outer(step_vector, step_vector)
            )
            inverse_hessian = 0.5 * (inverse_hessian + inverse_hessian.T)

        relative_change = abs(new_evaluation.log_likelihood - current_ll) / max(
            1.0, abs(current_ll)
        )
        accepted_steps.append(float(step))
        relative_changes.append(float(relative_change))
        theta = new_theta
        current_ll = new_evaluation.log_likelihood
        current_gradient = new_gradient

        if (
            relative_change <= rel_tol
            and float(np.max(np.abs(new_gradient))) <= gradient_tolerance
        ):
            diagnostics["accepted_step_sizes"] = accepted_steps
            diagnostics["relative_log_likelihood_changes"] = relative_changes
            return theta, current_ll, iteration, True, None, diagnostics

    diagnostics["accepted_step_sizes"] = accepted_steps
    diagnostics["relative_log_likelihood_changes"] = relative_changes
    return theta, current_ll, max_iter, False, "maximum_iterations", diagnostics


def _beta_observed_hessian(
    y: np.ndarray,
    x: np.ndarray,
    beta: np.ndarray,
    nu: float,
    step: float = 2.0e-5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Observed beta Hessian from central differences of exact gradients."""

    beta = np.asarray(beta, dtype=float)
    p = beta.size
    hessian = np.zeros((p, p), dtype=float)

    def gradient_at(local_beta: np.ndarray) -> np.ndarray:
        evaluation = _cmp_evaluation(y, x, local_beta, math.log(nu))
        return evaluation.score_beta

    steps = np.asarray(
        [step * max(1.0, abs(float(beta[index]))) for index in range(p)], dtype=float
    )
    for row in range(p):
        plus = beta.copy()
        minus = beta.copy()
        plus[row] += steps[row]
        minus[row] -= steps[row]
        hessian[row, :] = (gradient_at(plus) - gradient_at(minus)) / (2.0 * steps[row])

    asymmetry = float(np.max(np.abs(hessian - hessian.T)))
    hessian = 0.5 * (hessian + hessian.T)
    return hessian, {
        "max_raw_asymmetry": asymmetry,
        "finite_difference_step": float(step),
    }


def _cluster_sandwich(
    y: np.ndarray,
    x: np.ndarray,
    beta: np.ndarray,
    nu: float,
    n_clusters: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Pair-clustered sandwich covariance for the two beta coefficients."""

    evaluation = _cmp_evaluation(y, x, beta, math.log(nu))
    n_obs = int(y.size)
    p = int(beta.size)
    if n_clusters <= 1:
        raise CMPNumericalError(
            "insufficient_clusters_for_finite_sample_correction",
            "At least two clusters are required for the finite-sample correction.",
            n_clusters=int(n_clusters),
        )
    if n_obs <= p:
        raise CMPNumericalError(
            "insufficient_observations_for_covariance",
            "The number of observations must exceed the number of coefficients.",
            n_obs=int(n_obs),
            p=int(p),
        )

    natural_scores = evaluation.mu * (y - evaluation.mu) / evaluation.variances
    observation_scores = x * natural_scores[:, None]
    cluster_scores = observation_scores.reshape(n_clusters, 2, p).sum(axis=1)
    meat = cluster_scores.T @ cluster_scores

    hessian, hessian_diagnostics = _beta_observed_hessian(y, x, beta, nu)
    try:
        hessian_inverse = np.linalg.inv(hessian)
    except np.linalg.LinAlgError as exc:
        raise CMPNumericalError(
            "singular_observed_hessian",
            "The observed beta Hessian is singular.",
            error=str(exc),
        ) from exc

    correction = (n_clusters / (n_clusters - 1.0)) * (
        (n_obs - 1.0) / (n_obs - p)
    )
    covariance = hessian_inverse @ meat @ hessian_inverse.T * correction
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    largest = float(np.max(eigenvalues)) if eigenvalues.size else 0.0
    smallest = float(np.min(eigenvalues)) if eigenvalues.size else 0.0
    psd_tolerance = -1.0e-10 * largest if largest > 0.0 else 0.0
    diagnostics = {
        "observed_hessian": hessian.tolist(),
        "observed_hessian_inverse": hessian_inverse.tolist(),
        "cluster_meat": meat.tolist(),
        "cluster_scores": cluster_scores.tolist(),
        "cluster_correction": float(correction),
        "hessian_diagnostics": hessian_diagnostics,
        "covariance_min_eigenvalue": smallest,
        "covariance_max_eigenvalue": largest,
        "covariance_psd_tolerance": float(psd_tolerance),
    }
    return covariance, cluster_scores, diagnostics


def _failed_fit(
    y_base: np.ndarray,
    y_treatment: np.ndarray,
    status: str,
    reason: str,
    failure_type: str,
    diagnostics: Optional[Mapping[str, Any]] = None,
    iterations: int = 0,
) -> FitResult:
    return FitResult(
        status=status,
        converged=False,
        failure_reason=reason,
        failure_type=failure_type,
        n_obs=int(y_base.size + y_treatment.size),
        n_clusters=int(y_base.size),
        p=2,
        iterations=int(iterations),
        log_likelihood=None,
        beta=None,
        nu=None,
        log_nu=None,
        standard_errors=None,
        covariance=None,
        treatment_ratio=None,
        treatment_ratio_ci=None,
        covariance_min_eigenvalue=None,
        covariance_max_eigenvalue=None,
        covariance_psd_tolerance=None,
        score_at_solution=None,
        max_mean_relative_residual=None,
        max_normalized_final_term=None,
        max_normalized_omitted_tail_bound=None,
        cluster_correction=None,
        boundary_flags=(),
        diagnostics=dict(diagnostics or {}),
    )


def fit_cmp_cell(
    y_base: Sequence[int],
    y_treatment: Sequence[int],
    max_iter: int = 200,
    rel_tol: float = 1.0e-8,
    seed: int = 0,
) -> FitResult:
    """Fit one mean-CMP cell with pair-clustered sandwich inference.

    Parameters
    ----------
    y_base, y_treatment:
        Equal-length vectors containing the matched baseline and treatment
        run counts.  Neither vector may be dropped or modified.
    max_iter:
        Maximum number of likelihood-maximization iterations.
    rel_tol:
        Relative log-likelihood convergence tolerance.
    seed:
        Retained for a stable public interface and future deterministic
        refinements.  The current deterministic fitter does not draw random
        numbers.

    Returns
    -------
    FitResult
        Structured status, estimates, covariance diagnostics, and failure
        reason.  Expected input and numerical failures do not raise.
    """

    del seed  # The current estimator is deterministic.

    try:
        base = _as_count_vector(y_base, "y_base")
        treatment = _as_count_vector(y_treatment, "y_treatment")
    except ValueError as exc:
        return _failed_fit(
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            status="failed",
            reason=str(exc),
            failure_type="invalid_data",
        )

    if base.size != treatment.size:
        return _failed_fit(
            base,
            treatment,
            status="failed",
            reason="y_base and y_treatment must have the same length.",
            failure_type="invalid_data",
        )
    if base.size < 2:
        return _failed_fit(
            base,
            treatment,
            status="boundary",
            reason="At least two matched pairs are required for finite-sample inference.",
            failure_type="insufficient_clusters",
        )
    if not np.isfinite(rel_tol) or rel_tol <= 0.0:
        return _failed_fit(
            base,
            treatment,
            status="failed",
            reason="rel_tol must be finite and strictly positive.",
            failure_type="invalid_optimizer_settings",
        )
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        return _failed_fit(
            base,
            treatment,
            status="failed",
            reason="max_iter must be a nonnegative integer.",
            failure_type="invalid_optimizer_settings",
        )

    y = np.concatenate((base, treatment)).astype(float)
    x = _design_matrix(base, treatment)
    n_pairs = int(base.size)

    if np.mean(base) <= 0.0 or np.mean(treatment) <= 0.0:
        return _failed_fit(
            base,
            treatment,
            status="boundary",
            reason=(
                "A group has zero sample mean; the strictly positive log-linked "
                "mean boundary is not attained by the interior MLE."
            ),
            failure_type="zero_mean_group_boundary",
            diagnostics={
                "baseline_sample_mean": float(np.mean(base)),
                "treatment_sample_mean": float(np.mean(treatment)),
                "zero_denominator": bool(
                    np.mean(base) == 0.0 or np.mean(treatment) == 0.0
                ),
            },
        )

    poisson_beta, poisson_ok, poisson_reason = _poisson_irls(x, y)
    if not poisson_ok:
        return _failed_fit(
            base,
            treatment,
            status="boundary",
            reason=f"Poisson starting fit failed: {poisson_reason}",
            failure_type="poisson_start_failure",
            diagnostics={"poisson_start_beta": poisson_beta.tolist()},
        )

    try:
        theta, log_likelihood, iterations, converged, reason, diagnostics = (
            _maximize_with_halving(
                y,
                x,
                poisson_beta,
                0.0,
                max_iter=int(max_iter),
                rel_tol=float(rel_tol),
            )
        )
    except CMPNumericalError as exc:
        return _failed_fit(
            base,
            treatment,
            status="failed",
            reason=exc.message,
            failure_type=exc.code,
            diagnostics=exc.as_dict(),
        )

    beta = theta[:-1]
    log_nu = float(theta[-1])
    nu = math.exp(log_nu)
    try:
        evaluation = _cmp_evaluation(y, x, beta, log_nu)
    except CMPNumericalError as exc:
        return _failed_fit(
            base,
            treatment,
            status="failed",
            reason=exc.message,
            failure_type=exc.code,
            diagnostics=exc.as_dict(),
            iterations=iterations,
        )

    if not converged:
        return _failed_fit(
            base,
            treatment,
            status="nonconverged",
            reason=reason or "The likelihood optimizer did not converge.",
            failure_type="likelihood_nonconvergence",
            diagnostics={
                **diagnostics,
                "last_log_likelihood": float(log_likelihood),
                "last_beta": beta.tolist(),
                "last_nu": float(nu),
                "last_score": evaluation.gradient.tolist(),
            },
            iterations=iterations,
        )

    boundary_flags: List[str] = []
    if log_nu <= LOG_NU_LOWER + 1.0e-8:
        boundary_flags.append("dispersion_at_lower_log_scale_bound")
    if log_nu >= LOG_NU_UPPER - 1.0e-8:
        boundary_flags.append("dispersion_at_upper_log_scale_bound")

    try:
        covariance, cluster_scores, covariance_diagnostics = _cluster_sandwich(
            y, x, beta, nu, n_pairs
        )
    except CMPNumericalError as exc:
        return _failed_fit(
            base,
            treatment,
            status="boundary",
            reason=exc.message,
            failure_type=exc.code,
            diagnostics={
                **diagnostics,
                **exc.as_dict(),
                "last_log_likelihood": float(log_likelihood),
                "last_beta": beta.tolist(),
                "last_nu": float(nu),
            },
            iterations=iterations,
        )

    eigenvalues = np.linalg.eigvalsh(covariance)
    smallest = float(np.min(eigenvalues))
    largest = float(np.max(eigenvalues))
    psd_tolerance = -1.0e-10 * largest if largest > 0.0 else 0.0
    variances = np.diag(covariance)
    standard_errors = np.sqrt(np.maximum(variances, 0.0))
    if np.any(variances < -1.0e-12 * max(1.0, largest)):
        return _failed_fit(
            base,
            treatment,
            status="boundary",
            reason="The clustered covariance has a materially negative variance.",
            failure_type="invalid_cluster_covariance",
            diagnostics={
                **diagnostics,
                **covariance_diagnostics,
                "last_log_likelihood": float(log_likelihood),
                "last_beta": beta.tolist(),
                "last_nu": float(nu),
            },
            iterations=iterations,
        )

    treatment_ratio = float(math.exp(beta[1]))
    treatment_log_se = float(standard_errors[1])
    interval = (
        float(math.exp(beta[1] - 1.959963984540054 * treatment_log_se)),
        float(math.exp(beta[1] + 1.959963984540054 * treatment_log_se)),
    )
    score_at_solution = evaluation.gradient
    maximum_gradient = float(np.max(np.abs(score_at_solution)))
    # Stationarity tolerance scaled with sqrt(n), matching the optimizer
    # tolerance in _maximize_with_halving: the score sums per-observation
    # contributions, so a fixed 1e-4 cutoff rejects genuine MLEs of
    # large-mean underdispersed cells whose residual score at the plateau
    # is of order 1e-4..3e-4 (the v03 defect diagnosed on archived PET).
    score_tolerance = 1.0e-4 * max(1.0, float(np.sqrt(y.size)))
    if maximum_gradient > score_tolerance:
        status = "nonconverged"
        failure_reason = "Relative likelihood criterion met, but the score is not near zero."
        failure_type = "score_not_stationary"
        converged = False
    elif boundary_flags:
        status = "boundary"
        failure_reason = "The MLE lies on the imposed log-dispersion bound."
        failure_type = "dispersion_boundary"
    else:
        status = "converged"
        failure_reason = None
        failure_type = None

    all_diagnostics: Dict[str, Any] = {
        **diagnostics,
        **covariance_diagnostics,
        "poisson_start_beta": poisson_beta.tolist(),
        "poisson_start_converged": bool(poisson_ok),
        "score_at_solution": score_at_solution.tolist(),
        "maximum_absolute_score": maximum_gradient,
        "prescribed_log_nu_score_sum": float(
            np.sum(evaluation.prescribed_score_log_nu)
        ),
        "exact_log_nu_score_sum": float(evaluation.score_log_nu),
        "mean_residuals": evaluation.mean_residuals.tolist(),
        "relative_mean_residuals": evaluation.relative_mean_residuals.tolist(),
        "normalizer_max_terms_used": evaluation.max_terms_used,
        "cluster_count": n_pairs,
    }

    return FitResult(
        status=status,
        converged=converged,
        failure_reason=failure_reason,
        failure_type=failure_type,
        n_obs=int(y.size),
        n_clusters=n_pairs,
        p=2,
        iterations=int(iterations),
        log_likelihood=float(log_likelihood),
        beta=beta.copy(),
        nu=float(nu),
        log_nu=float(log_nu),
        standard_errors=standard_errors,
        covariance=covariance,
        treatment_ratio=treatment_ratio,
        treatment_ratio_ci=interval,
        covariance_min_eigenvalue=smallest,
        covariance_max_eigenvalue=largest,
        covariance_psd_tolerance=float(psd_tolerance),
        score_at_solution=score_at_solution,
        max_mean_relative_residual=float(
            np.max(evaluation.relative_mean_residuals)
        ),
        max_normalized_final_term=float(evaluation.max_normalized_final_term),
        max_normalized_omitted_tail_bound=float(
            evaluation.max_normalized_omitted_tail_bound
        ),
        cluster_correction=float(covariance_diagnostics["cluster_correction"]),
        boundary_flags=tuple(boundary_flags),
        diagnostics=all_diagnostics,
    )


def _sample_cmp(
    mu: float,
    nu: float,
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    """Draw exact mean-CMP counts by inverse-CDF sampling."""

    solution = _solve_lambda_cached(
        float(mu), float(nu), MEAN_RESIDUAL_TOL, TAIL_TOL, MAX_NORMALIZER_TERMS
    )
    summary, log_terms = _normalizer_core(
        solution.log_lambda,
        float(nu),
        tail_tol=TAIL_TOL,
        max_terms=MAX_NORMALIZER_TERMS,
        include_terms=True,
    )
    assert log_terms is not None
    probabilities = np.exp(log_terms - summary.log_z)
    probabilities /= np.sum(probabilities)
    cumulative = np.cumsum(probabilities)
    cumulative[-1] = 1.0
    draws = np.searchsorted(cumulative, rng.random(size), side="right")
    return np.minimum(draws, len(probabilities) - 1).astype(np.int64)


def _synthetic_mean_cmp_data(
    seed: int = 20261212,
    n_pairs: int = 3000,
    intercept: float = math.log(3.0),
    treatment_log_ratio: float = math.log(1.25),
    nu: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Synthetic mean-CMP benchmark used by the recovery and PSD gates."""

    rng = np.random.default_rng(seed)
    base_mu = math.exp(intercept)
    treatment_mu = math.exp(intercept + treatment_log_ratio)
    base = _sample_cmp(base_mu, nu, rng, n_pairs)
    treatment = _sample_cmp(treatment_mu, nu, rng, n_pairs)
    truth = {
        "intercept": float(intercept),
        "treatment_log_ratio": float(treatment_log_ratio),
        "treatment_ratio": float(math.exp(treatment_log_ratio)),
        "nu": float(nu),
        "n_pairs": float(n_pairs),
    }
    return base, treatment, truth


def _gate_result(
    passed: bool,
    details: Mapping[str, Any],
    failure_reason: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "pass": bool(passed),
        "failure_reason": failure_reason,
        "details": dict(details),
    }


def validate_cmp_gates() -> Dict[str, Any]:
    """Run the eight pre-specified numerical gates from specification 5.4.

    The function never raises for an individual gate failure.  It returns a
    structured report with one entry per gate and an ``overall_pass`` flag.
    """

    gates: Dict[str, Dict[str, Any]] = {}
    tolerances: Dict[str, Any] = {
        "poisson_log_likelihood_absolute": 1.0e-8,
        "poisson_fitted_mean_absolute": 1.0e-10,
        "mean_constraint_relative": 1.0e-8,
        "normalized_final_term": 1.0e-12,
        "normalized_omitted_tail_bound": 1.0e-12,
        "gradient_scaled_relative": 1.0e-6,
        "hessian_scaled_relative": 1.0e-5,
        "synthetic_intercept_absolute": 0.08,
        "synthetic_treatment_log_ratio_absolute": 0.08,
        "synthetic_log_nu_absolute": 0.12,
        "cluster_psd_relative": -1.0e-10,
    }

    # Gate 1: Poisson equivalence.
    try:
        rng = np.random.default_rng(101)
        poisson_base = rng.poisson(2.0, size=250)
        poisson_treatment = rng.poisson(3.0, size=250)
        poisson_y = np.concatenate((poisson_base, poisson_treatment)).astype(float)
        poisson_x = _design_matrix(poisson_base, poisson_treatment)
        poisson_beta, poisson_ok, poisson_reason = _poisson_irls(poisson_x, poisson_y)
        cmp_at_poisson = _cmp_evaluation(poisson_y, poisson_x, poisson_beta, 0.0)
        poisson_mu = np.exp(poisson_x @ poisson_beta)
        poisson_loglik = float(
            np.sum(
                poisson_y * np.log(poisson_mu)
                - _log_factorial_array(poisson_y)
                - poisson_mu
            )
        )
        loglik_difference = abs(cmp_at_poisson.log_likelihood - poisson_loglik)
        mean_difference = float(np.max(np.abs(cmp_at_poisson.mu - poisson_mu)))
        passed = (
            poisson_ok
            and loglik_difference <= tolerances["poisson_log_likelihood_absolute"]
            and mean_difference <= tolerances["poisson_fitted_mean_absolute"]
        )
        gates["poisson_equivalence"] = _gate_result(
            passed,
            {
                "poisson_irls_converged": bool(poisson_ok),
                "poisson_irls_reason": poisson_reason,
                "beta": poisson_beta.tolist(),
                "cmp_log_likelihood": cmp_at_poisson.log_likelihood,
                "poisson_log_likelihood": poisson_loglik,
                "absolute_log_likelihood_difference": loglik_difference,
                "maximum_absolute_fitted_mean_difference": mean_difference,
                "normalized_final_term": cmp_at_poisson.max_normalized_final_term,
                "normalized_omitted_tail_bound": (
                    cmp_at_poisson.max_normalized_omitted_tail_bound
                ),
            },
            None if passed else "Poisson likelihood or fitted-mean equivalence failed.",
        )
    except Exception as exc:  # Gate failures are data, not exceptions for callers.
        gates["poisson_equivalence"] = _gate_result(
            False, {"exception": repr(exc)}, f"Gate raised {type(exc).__name__}: {exc}"
        )

    # Gates 2 and 3 use the same dense mean/dispersion grid.
    grid_means = np.geomspace(0.05, 20.0, 19)
    grid_nu = np.asarray([0.35, 0.70, 1.0, 1.40, 2.50], dtype=float)
    mean_records: List[Dict[str, Any]] = []
    max_mean_residual = 0.0
    max_final_term = 0.0
    max_tail_bound = 0.0
    grid_exception: Optional[str] = None
    try:
        for nu_value in grid_nu:
            for mu_value in grid_means:
                solution = _solve_lambda_cached(
                    float(mu_value),
                    float(nu_value),
                    MEAN_RESIDUAL_TOL,
                    TAIL_TOL,
                    MAX_NORMALIZER_TERMS,
                )
                record = solution.as_dict()
                mean_records.append(record)
                max_mean_residual = max(
                    max_mean_residual, solution.relative_mean_residual
                )
                max_final_term = max(
                    max_final_term,
                    solution.normalizer.normalized_final_term,
                )
                max_tail_bound = max(
                    max_tail_bound,
                    solution.normalizer.normalized_omitted_tail_bound,
                )
    except Exception as exc:
        grid_exception = f"{type(exc).__name__}: {exc}"

    mean_passed = (
        grid_exception is None
        and max_mean_residual <= tolerances["mean_constraint_relative"]
    )
    gates["mean_constraint"] = _gate_result(
        mean_passed,
        {
            "grid_means": grid_means.tolist(),
            "grid_nu": grid_nu.tolist(),
            "points_evaluated": len(mean_records),
            "maximum_relative_mean_residual": float(max_mean_residual),
            "exception": grid_exception,
            "records": mean_records,
        },
        None if mean_passed else "The exact mean-constraint residual exceeded tolerance.",
    )
    tail_passed = (
        grid_exception is None
        and max_final_term <= tolerances["normalized_final_term"]
        and max_tail_bound <= tolerances["normalized_omitted_tail_bound"]
    )
    gates["normalizer_tail"] = _gate_result(
        tail_passed,
        {
            "points_evaluated": len(mean_records),
            "maximum_normalized_final_term": float(max_final_term),
            "maximum_normalized_omitted_tail_bound": float(max_tail_bound),
            "exception": grid_exception,
        },
        None if tail_passed else "The adaptive-normalizer tail criterion failed.",
    )

    # Gate 4: exact analytic score versus numerical log-likelihood gradient.
    try:
        gradient_y = np.asarray(
            [0, 1, 2, 3, 0, 1, 4, 2, 0, 2, 1, 5, 3, 1, 0, 4], dtype=float
        )
        gradient_x = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
             [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0],
             [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
             [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            dtype=float,
        )
        gradient_beta = np.asarray([0.55, 0.20], dtype=float)
        gradient_log_nu = -0.15
        analytic = _cmp_evaluation(
            gradient_y, gradient_x, gradient_beta, gradient_log_nu
        ).gradient
        numerical = _numerical_gradient(
            lambda point: _cmp_evaluation(
                gradient_y, gradient_x, point[:-1], point[-1]
            ).log_likelihood,
            np.concatenate((gradient_beta, [gradient_log_nu])),
            step=1.0e-6,
        )
        scaled_errors = np.abs(numerical - analytic) / np.maximum(
            1.0, np.maximum(np.abs(numerical), np.abs(analytic))
        )
        maximum_gradient_error = float(np.max(scaled_errors))

        # Quantify the separately prescribed expression without using it for
        # inference.  This is reported because it is not likelihood-consistent.
        prescribed_evaluation = _cmp_evaluation(
            gradient_y, gradient_x, gradient_beta, gradient_log_nu
        )
        prescribed_total = float(
            np.sum(prescribed_evaluation.prescribed_score_log_nu)
        )
        numerical_log_nu = float(numerical[2])
        prescribed_scaled_error = abs(prescribed_total - numerical_log_nu) / max(
            1.0, abs(numerical_log_nu), abs(prescribed_total)
        )

        passed = maximum_gradient_error <= tolerances["gradient_scaled_relative"]
        gates["analytic_gradient"] = _gate_result(
            passed,
            {
                "analytic_gradient": analytic.tolist(),
                "numerical_gradient": numerical.tolist(),
                "component_scaled_relative_errors": scaled_errors.tolist(),
                "maximum_scaled_relative_error": maximum_gradient_error,
                "exact_log_nu_score_sum": float(analytic[2]),
                "prescribed_log_nu_score_sum": prescribed_total,
                "prescribed_formula_scaled_discrepancy": prescribed_scaled_error,
                "prescribed_formula_is_likelihood_consistent": (
                    prescribed_scaled_error
                    <= tolerances["gradient_scaled_relative"]
                ),
            },
            None if passed else "The exact score and numerical gradient disagree.",
        )
    except Exception as exc:
        gates["analytic_gradient"] = _gate_result(
            False, {"exception": repr(exc)}, f"Gate raised {type(exc).__name__}: {exc}"
        )

    # Gate 5: observed Hessian symmetry and central-difference agreement.
    try:
        hessian_y = np.asarray(
            [0, 1, 2, 3, 1, 0, 2, 4, 0, 1, 2, 5, 1, 2, 0, 3], dtype=float
        )
        hessian_x = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
             [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0],
             [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
             [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            dtype=float,
        )
        hessian_beta = np.asarray([0.45, 0.18], dtype=float)
        hessian_nu = 0.85
        hessian, hessian_diagnostics = _beta_observed_hessian(
            hessian_y, hessian_x, hessian_beta, hessian_nu
        )
        raw_asymmetry = hessian_diagnostics["max_raw_asymmetry"]
        symmetry_scale = max(1.0, float(np.max(np.abs(hessian))))
        scaled_asymmetry = raw_asymmetry / symmetry_scale

        # Independent central finite differences of the log-likelihood.
        step = 2.0e-5
        h0 = step * max(1.0, abs(hessian_beta[0]))
        h1 = step * max(1.0, abs(hessian_beta[1]))
        ll00p = _cmp_evaluation(
            hessian_y, hessian_x, hessian_beta + np.asarray([h0, 0.0]), math.log(hessian_nu)
        ).log_likelihood
        ll00m = _cmp_evaluation(
            hessian_y, hessian_x, hessian_beta - np.asarray([h0, 0.0]), math.log(hessian_nu)
        ).log_likelihood
        ll11p = _cmp_evaluation(
            hessian_y, hessian_x, hessian_beta + np.asarray([0.0, h1]), math.log(hessian_nu)
        ).log_likelihood
        ll11m = _cmp_evaluation(
            hessian_y, hessian_x, hessian_beta - np.asarray([0.0, h1]), math.log(hessian_nu)
        ).log_likelihood
        llpp = _cmp_evaluation(
            hessian_y,
            hessian_x,
            hessian_beta + np.asarray([h0, h1]),
            math.log(hessian_nu),
        ).log_likelihood
        llpm = _cmp_evaluation(
            hessian_y,
            hessian_x,
            hessian_beta + np.asarray([h0, -h1]),
            math.log(hessian_nu),
        ).log_likelihood
        llmp = _cmp_evaluation(
            hessian_y,
            hessian_x,
            hessian_beta + np.asarray([-h0, h1]),
            math.log(hessian_nu),
        ).log_likelihood
        llmm = _cmp_evaluation(
            hessian_y,
            hessian_x,
            hessian_beta - np.asarray([h0, h1]),
            math.log(hessian_nu),
        ).log_likelihood
        loglik_hessian = np.asarray(
            [
                [(ll00p - 2.0 * _cmp_evaluation(hessian_y, hessian_x, hessian_beta, math.log(hessian_nu)).log_likelihood + ll00m) / h0**2,
                 (llpp - llpm - llmp + llmm) / (4.0 * h0 * h1)],
                [(llpp - llpm - llmp + llmm) / (4.0 * h0 * h1),
                 (ll11p - 2.0 * _cmp_evaluation(hessian_y, hessian_x, hessian_beta, math.log(hessian_nu)).log_likelihood + ll11m) / h1**2],
            ],
            dtype=float,
        )
        hessian_difference = hessian - loglik_hessian
        hessian_scale = max(
            1.0,
            float(np.max(np.abs(hessian))),
            float(np.max(np.abs(loglik_hessian))),
        )
        hessian_scaled_error = float(np.max(np.abs(hessian_difference)) / hessian_scale)
        passed = (
            scaled_asymmetry <= 1.0e-10
            and hessian_scaled_error <= tolerances["hessian_scaled_relative"]
        )
        gates["observed_hessian"] = _gate_result(
            passed,
            {
                "gradient_difference_hessian": hessian.tolist(),
                "log_likelihood_second_difference_hessian": loglik_hessian.tolist(),
                "maximum_raw_asymmetry": raw_asymmetry,
                "maximum_scaled_asymmetry": scaled_asymmetry,
                "maximum_scaled_central_difference_error": hessian_scaled_error,
                "finite_difference_step": step,
            },
            None if passed else "Observed-Hessian symmetry or agreement check failed.",
        )
    except Exception as exc:
        gates["observed_hessian"] = _gate_result(
            False, {"exception": repr(exc)}, f"Gate raised {type(exc).__name__}: {exc}"
        )

    # Gates 6 and 7 share one synthetic fit.
    synthetic_fit: Optional[FitResult] = None
    synthetic_truth: Optional[Dict[str, float]] = None
    synthetic_error: Optional[str] = None
    try:
        synthetic_base, synthetic_treatment, synthetic_truth = _synthetic_mean_cmp_data()
        synthetic_fit = fit_cmp_cell(
            synthetic_base, synthetic_treatment, max_iter=200, rel_tol=1.0e-8, seed=0
        )
    except Exception as exc:
        synthetic_error = f"{type(exc).__name__}: {exc}"

    if synthetic_fit is None or synthetic_truth is None:
        gates["synthetic_recovery"] = _gate_result(
            False,
            {"exception": synthetic_error},
            "Synthetic mean-CMP recovery could not be run.",
        )
        gates["cluster_psd"] = _gate_result(
            False,
            {"exception": synthetic_error},
            "Cluster covariance could not be evaluated.",
        )
    else:
        if synthetic_fit.beta is None or synthetic_fit.nu is None:
            intercept_error = math.inf
            treatment_error = math.inf
            log_nu_error = math.inf
        else:
            intercept_error = abs(
                float(synthetic_fit.beta[0]) - synthetic_truth["intercept"]
            )
            treatment_error = abs(
                float(synthetic_fit.beta[1]) - synthetic_truth["treatment_log_ratio"]
            )
            log_nu_error = abs(
                float(synthetic_fit.log_nu) - math.log(synthetic_truth["nu"])
            )
        recovery_passed = (
            synthetic_fit.converged
            and intercept_error <= tolerances["synthetic_intercept_absolute"]
            and treatment_error <= tolerances["synthetic_treatment_log_ratio_absolute"]
            and log_nu_error <= tolerances["synthetic_log_nu_absolute"]
        )
        gates["synthetic_recovery"] = _gate_result(
            recovery_passed,
            {
                "truth": synthetic_truth,
                "fit_status": synthetic_fit.status,
                "fit_failure_reason": synthetic_fit.failure_reason,
                "estimated_beta": (
                    None if synthetic_fit.beta is None else synthetic_fit.beta.tolist()
                ),
                "estimated_nu": synthetic_fit.nu,
                "intercept_absolute_error": intercept_error,
                "treatment_log_ratio_absolute_error": treatment_error,
                "log_nu_absolute_error": log_nu_error,
                "log_likelihood": synthetic_fit.log_likelihood,
            },
            None
            if recovery_passed
            else "Synthetic parameter recovery exceeded the documented tolerances.",
        )

        if synthetic_fit.covariance is None:
            psd_passed = False
            psd_details = {
                "fit_status": synthetic_fit.status,
                "fit_failure_reason": synthetic_fit.failure_reason,
                "message": "No covariance matrix was produced.",
            }
        else:
            smallest = synthetic_fit.covariance_min_eigenvalue
            largest = synthetic_fit.covariance_max_eigenvalue
            tolerance = (
                synthetic_fit.covariance_psd_tolerance
                if synthetic_fit.covariance_psd_tolerance is not None
                else (-1.0e-10 * (largest or 0.0))
            )
            symmetry_error = float(
                np.max(
                    np.abs(
                        synthetic_fit.covariance
                        - synthetic_fit.covariance.T
                    )
                )
            )
            psd_passed = (
                smallest is not None
                and largest is not None
                and smallest >= tolerance
                and symmetry_error <= 1.0e-12 * max(1.0, abs(largest or 0.0))
            )
            psd_details = {
                "covariance": synthetic_fit.covariance.tolist(),
                "minimum_eigenvalue": smallest,
                "maximum_eigenvalue": largest,
                "minimum_allowed_eigenvalue": tolerance,
                "maximum_symmetry_error": symmetry_error,
                "cluster_correction": synthetic_fit.cluster_correction,
                "fit_status": synthetic_fit.status,
            }
        gates["cluster_psd"] = _gate_result(
            psd_passed,
            psd_details,
            None if psd_passed else "The clustered covariance failed the PSD diagnostic.",
        )

    # Gate 8: deliberate nonconvergence and boundary records.
    try:
        zero_base = np.zeros(20, dtype=np.int64)
        positive_treatment = np.ones(20, dtype=np.int64)
        boundary_fit = fit_cmp_cell(zero_base, positive_treatment)
        zero_iteration_fit = fit_cmp_cell(
            np.arange(20, dtype=np.int64),
            np.arange(20, dtype=np.int64) + 1,
            max_iter=0,
        )
        one_pair_fit = fit_cmp_cell(
            np.asarray([1], dtype=np.int64), np.asarray([2], dtype=np.int64)
        )
        boundary_structured = (
            boundary_fit.status == "boundary"
            and boundary_fit.failure_reason is not None
            and boundary_fit.failure_type == "zero_mean_group_boundary"
        )
        nonconvergence_structured = (
            zero_iteration_fit.status == "nonconverged"
            and zero_iteration_fit.failure_reason is not None
            and zero_iteration_fit.failure_type == "likelihood_nonconvergence"
        )
        cluster_structured = (
            one_pair_fit.status == "boundary"
            and one_pair_fit.failure_reason is not None
            and one_pair_fit.failure_type == "insufficient_clusters"
        )
        passed = (
            boundary_structured
            and nonconvergence_structured
            and cluster_structured
        )
        gates["failure_reporting"] = _gate_result(
            passed,
            {
                "zero_mean_boundary": boundary_fit.as_dict(),
                "zero_iteration_nonconvergence": zero_iteration_fit.as_dict(),
                "single_pair_boundary": one_pair_fit.as_dict(),
            },
            None
            if passed
            else "Deliberate failure cases did not produce structured records.",
        )
    except Exception as exc:
        gates["failure_reporting"] = _gate_result(
            False, {"exception": repr(exc)}, f"Gate raised {type(exc).__name__}: {exc}"
        )

    expected_gate_order = [
        "poisson_equivalence",
        "mean_constraint",
        "normalizer_tail",
        "analytic_gradient",
        "observed_hessian",
        "synthetic_recovery",
        "cluster_psd",
        "failure_reporting",
    ]
    ordered_gates = {name: gates[name] for name in expected_gate_order if name in gates}
    overall = len(ordered_gates) == 8 and all(
        bool(item["pass"]) for item in ordered_gates.values()
    )
    failures = [
        {
            "gate": name,
            "failure_reason": item["failure_reason"],
        }
        for name, item in ordered_gates.items()
        if not item["pass"]
    ]
    return {
        "schema_version": "1.0",
        "implementation_version": "v03",
        "overall_pass": bool(overall),
        "gate_count": len(ordered_gates),
        "passed_gate_count": sum(
            1 for item in ordered_gates.values() if item["pass"]
        ),
        "tolerances": tolerances,
        "gates": ordered_gates,
        "failures": failures,
    }


def _default_output_dir() -> Path:
    """Return the required release-local CMP validation directory."""

    release_dir = Path(__file__).resolve().parents[2]
    return release_dir / "simulation_products" / "cmp_validation"


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats to JSON-safe values."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_validation_report(report: Mapping[str, Any], output_dir: Path) -> Path:
    """Write one compact JSON report without silently overwriting a file."""

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cmp_validation.v01.json"
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing validation report: {output_path}"
        )
    payload = _json_safe(report)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return output_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point for the numerical validation gates."""

    parser = argparse.ArgumentParser(
        description="Validate the mean-parameterized CMP implementation."
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run all eight numerical gates (the only supported action).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for the compact JSON report. Default: "
            "revised_version_Dec11_2026/simulation_products/cmp_validation/."
        ),
    )
    arguments = parser.parse_args(list(argv) if argv is not None else None)
    if not arguments.validate:
        parser.error("specify --validate")

    report = validate_cmp_gates()
    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else _default_output_dir().resolve()
    )
    output_path = _write_validation_report(report, output_dir)
    print(
        json.dumps(
            {
                "overall_pass": report["overall_pass"],
                "passed_gate_count": report["passed_gate_count"],
                "gate_count": report["gate_count"],
                "output": str(output_path),
            },
            sort_keys=True,
        )
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
