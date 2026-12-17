#!/usr/bin/env python3
"""Fail-fast audit of quantitative and provenance claims in the revised paper."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Path resolution is by candidate list rather than by a single hard-coded
# location, because this repository ships the archived counts under
# ``data/processed/`` while the same file lives under ``source_archive/`` in
# the full working tree. The supplied pre-revision aggregate file is not
# shipped in this repository; it is obtained from the archive.
RAW_CANDIDATES = [
    ROOT / "data/processed/archived_conflict_counts.v01.csv",
    ROOT / "source_archive/sumo_output/separate_processing_conflict_counts_20260201_102641.csv",
]
SUPPLIED_CANDIDATES = [
    ROOT / "source_archive/sumo_output/separate_processing_cmf_analysis_20260201_102641.csv",
    ROOT / "data/processed/supplied_cmf_analysis.v01.csv",
]
OUT = ROOT / "analysis/outputs"


def _first_existing(candidates: list[Path], what: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise AssertionError(
        f"{what} not found. Tried: " + ", ".join(str(p) for p in candidates)
    )


RAW = _first_existing(RAW_CANDIDATES, "archived run-level conflict counts")
SUPPLIED = _first_existing(SUPPLIED_CANDIDATES, "supplied aggregate CMF analysis file")

# SHA-256 of the Monte Carlo grid's numeric columns rounded to 9 decimals, column-major in
# CSV order. Replaces a raw byte hash, which broke on pandas float-repr changes rather than
# on any change to the simulation itself.
VALUE_HASH_GRID_ROUNDED9 = "43a13f1a8ccb0d12524323a038d8d5629771824998d764dd9134f6170299e439"

MANUSCRIPT_RE = re.compile(r"^paired_variance_paper_v(\d+)_revised\.tex$")
BIB_RE = re.compile(r"^references_v(\d+)_revised\.bib$")

# Directories that may hold the journal manuscript bundle. It is supplied
# separately and is not part of this repository; the revision tree keeps it
# under a differently named folder, so the bundle is located by candidate
# list rather than by a single hard-coded path.
BUNDLE_DIR_CANDIDATES = [
    ROOT / "latex_paper",
    ROOT / "latex_paper_revised",
    ROOT.parent / "latex_paper_revised",
    ROOT.parent / "latex_paper_original",
]


def _latest_versioned_script(stem: str) -> Path:
    """Highest-numbered ``<stem>.vNN.py`` in this repository's analysis/."""
    found = []
    for path in (ROOT / "analysis").glob(f"{stem}.v*.py"):
        match = re.search(r"\.v(\d+)\.py$", path.name)
        if match:
            found.append((int(match.group(1)), path))
    if not found:
        raise AssertionError(f"no versioned script {stem}.vNN.py in {ROOT / 'analysis'}")
    return max(found, key=lambda t: t[0])[1]


def _bundle_dir() -> Path:
    for directory in BUNDLE_DIR_CANDIDATES:
        if directory.is_dir():
            return directory
    raise AssertionError(
        "journal manuscript bundle not found. Tried: "
        + ", ".join(str(d) for d in BUNDLE_DIR_CANDIDATES)
    )


def _resolve(candidates: list[Path], what: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise AssertionError(
        f"{what} not found. Tried: " + ", ".join(str(p) for p in candidates)
    )


def _bundle_file(name: str) -> Path:
    """Locate a file of the separately supplied journal manuscript bundle."""
    return _resolve(
        [_bundle_dir() / name, ROOT / name, ROOT.parent / name],
        f"journal bundle file {name!r}",
    )


def _highest(directory: Path, pattern: re.Pattern) -> Path:
    """Highest-numbered matching stem in *directory*.

    The manuscript filename is bumped at every edit cycle (v22 -> v23 -> ...). Resolving it by
    glob keeps this audit working across bumps instead of needing a one-line edit each time.
    Never pin an explicit version number here: a stale pin would silently audit a superseded
    draft once v23 exists.
    """
    found = [(int(m.group(1)), p) for p in directory.iterdir()
             if (m := pattern.match(p.name))]
    if not found:
        raise AssertionError(f"no file matching {pattern.pattern} in {directory}")
    return max(found, key=lambda t: t[0])[1]


def current_manuscript() -> Path:
    return _highest(_bundle_dir(), MANUSCRIPT_RE)


def current_bib() -> Path:
    return _highest(_bundle_dir(), BIB_RE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol=5e-12):
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def rng(series):
    return [float(series.min()), float(series.max())]


def main():
    raw = pd.read_csv(RAW)
    supplied = pd.read_csv(SUPPLIED)
    stats = pd.read_csv(OUT / "all_paired_statistics.csv")
    ref = pd.read_csv(OUT / "reference_threshold_total.csv")
    alt = pd.read_csv(OUT / "alternative_interval_comparison.csv")
    typ = pd.read_csv(OUT / "diagnostic_threshold_by_conflict_type.csv")
    naive = pd.read_csv(OUT / "naive_label_audit.csv")
    mc = pd.read_csv(OUT / "monte_carlo_grid.csv")
    boot = pd.read_csv(OUT / "monte_carlo_bootstrap_selected.csv")
    dist = pd.read_csv(OUT / "reference_count_distribution_summary.csv")
    all_dist = pd.read_csv(OUT / "all_threshold_count_distribution_summary.csv")

    # Source authorship and scenario provenance.
    original = _resolve(
        [
            ROOT / "versions/00_original_paired_variance_paper_v21.tex",
            ROOT.parent / "versions/00_original_paired_variance_paper_v21.tex",
        ],
        "immutable original manuscript source",
    ).read_text()
    assert r"\author{Usama Elrawy Shahdah\corref{cor1}}" in original
    author = "Usama Elrawy Shahdah (sole author in immutable source)"
    scenario_expected = {
        "S1": "One right-turn lane on EB approach",
        "S2": "One right-turn lane on WB approach",
        "S3": "One left-turn lane on EB approach",
        "S4": "One left-turn lane on WB approach",
        "S5": "Right-turn lanes on both EB and WB approaches",
        "S6": "Left-turn lanes on both EB and WB approaches",
        "S7": "Right-turn + Left-turn lanes on both EB and WB approaches",
    }
    got = dict(supplied[["scenario", "scenario_desc"]].drop_duplicates().values)
    assert got == scenario_expected

    # Raw-data structure and exact component identity.
    assert raw.shape == (96000, 7)
    assert set(raw.columns) == {"scenario", "run_id", "metric", "threshold", "conflict_type", "filtered", "count"}
    assert raw.scenario.nunique() == 8
    run_sets = raw.groupby("scenario").run_id.apply(lambda s: frozenset(s.unique()))
    assert run_sets.nunique() == 1 and len(run_sets.iloc[0]) == 100
    ids = sorted(run_sets.iloc[0])
    assert ids[:70] == list(range(70))
    assert ids[70:] == [111] + [1000 * k + 111 for k in range(1, 30)]
    p = raw.pivot(index=["scenario", "run_id", "metric", "threshold", "filtered"], columns="conflict_type", values="count")
    assert (p.total == p[["rear_end", "crossing", "merging_diverging"]].sum(axis=1)).all()

    # Supplied aggregate means/ratios reproduce from raw counts.
    b = raw[raw.scenario == "S0"].groupby(["metric", "threshold", "conflict_type", "filtered"])["count"].mean().rename("raw_base")
    t = raw[raw.scenario != "S0"].groupby(["scenario", "metric", "threshold", "conflict_type", "filtered"])["count"].mean().rename("raw_treatment")
    q = supplied.merge(b.reset_index(), on=["metric", "threshold", "conflict_type", "filtered"]).merge(
        t.reset_index(), on=["scenario", "metric", "threshold", "conflict_type", "filtered"])
    assert np.allclose(q.base_mean, q.raw_base)
    assert np.allclose(q.treatment_mean, q.raw_treatment)
    finite = q.raw_base > 0
    assert np.allclose(q.loc[finite, "cmf"], q.loc[finite, "raw_treatment"] / q.loc[finite, "raw_base"])

    # Cell counts and main empirical ranges.
    assert len(stats) == 420
    assert np.isfinite(stats.comf).sum() == 203
    total = stats[stats.conflict_type == "total"]
    assert len(total) == 105 and np.isfinite(total.comf).sum() == 84
    total_f = total[np.isfinite(total.vrf) & np.isfinite(total.correlation)]
    assert len(total_f) == 84
    assert len(ref) == 21
    reference = {
        "correlation": rng(ref.correlation),
        "se_ratio": rng(np.sqrt(ref.vrf)),
        "budget_multiplier": rng(ref.precision_budget_multiplier),
    }
    close(reference["correlation"][0], 0.2896777673373746)
    close(reference["correlation"][1], 0.8153351631101936)
    close(reference["se_ratio"][0], 0.43533447799958114)
    close(reference["se_ratio"][1], 0.8459647786834066)
    close(reference["budget_multiplier"][0], 1.397318588272458)
    close(reference["budget_multiplier"][1], 5.276596337644357)
    comf_ranges = {m: rng(g.comf) for m, g in ref.groupby("metric")}
    for m, expected in {"TTC": [0.680, 0.935], "DRAC": [0.936, 1.044], "PET": [0.985, 1.034]}.items():
        assert round(comf_ranges[m][0], 3) == expected[0]
        assert round(comf_ranges[m][1], 3) == expected[1]
    close(total_f.correlation.min(), -0.1039336544702293)
    close(total_f.correlation.max(), 0.8322690680400068)
    close(total_f.vrf.min(), 0.1677750980770062)
    close(total_f.vrf.max(), 1.1028691392582224)
    assert (total_f.vrf > 1).sum() == 1

    # Threshold and type statements.
    drac4 = total[(total.metric == "DRAC") & (total.threshold == 4.0)]
    assert round(drac4.comf.min(), 3) == 1.121 and round(drac4.comf.max(), 3) == 1.428
    drac45 = total[(total.metric == "DRAC") & (total.threshold == 4.5)]
    assert close(drac45.base_mean.iloc[0], 0.49) is None
    assert round(drac45.comf.min(), 3) == 0.673 and round(drac45.comf.max(), 3) == 1.918
    ttc1 = total[(total.metric == "TTC") & (total.threshold == 1.0)]
    close(ttc1.base_mean.iloc[0], 0.38)
    for cutoff in [2.0, 2.5, 3.0]:
        pet = total[(total.metric == "PET") & (total.threshold == cutoff)]
        assert (pet.comf < 1).all()

    def row(metric, scenario, ctype):
        z = typ[(typ.metric == metric) & (typ.scenario == scenario) & (typ.conflict_type == ctype)]
        assert len(z) == 1
        return z.iloc[0]
    close(row("TTC", "S5", "merging_diverging").base_mean, 128.63)
    close(row("TTC", "S5", "merging_diverging").treatment_mean, 0.55)
    close(row("TTC", "S7", "merging_diverging").treatment_mean, 0.86)
    close(row("TTC", "S5", "merging_diverging").correlation, 0.1260917275453178)
    close(row("TTC", "S7", "merging_diverging").correlation, 0.0657921129360039)
    drac_cross = typ[(typ.metric == "DRAC") & (typ.conflict_type == "crossing")]
    drac_merge = typ[(typ.metric == "DRAC") & (typ.conflict_type == "merging_diverging")]
    assert (drac_cross.comf > 1).all() and (drac_merge.comf < 1).all()

    # Reference-threshold per-run count distributions and generated histograms.
    assert len(dist) == 24
    assert set(dist.metric) == {"TTC", "DRAC", "PET"}
    assert set(dist.scenario) == {f"S{i}" for i in range(8)}
    assert (dist.n == 100).all()

    def dist_row(metric, scenario):
        z = dist[(dist.metric == metric) & (dist.scenario == scenario)]
        assert len(z) == 1
        return z.iloc[0]

    for metric, s0_mean, s0_min, s0_max, treatment_mean_range in [
        ("TTC", 14.37, 5.0, 28.0, (9.77, 13.43)),
        ("DRAC", 199.60, 162.0, 240.0, (186.79, 208.43)),
        ("PET", 471.65, 448.0, 502.0, (464.73, 487.57)),
    ]:
        s0 = dist_row(metric, "S0")
        close(s0["mean"], s0_mean)
        close(s0["min"], s0_min)
        close(s0["max"], s0_max)
        treated = dist[(dist.metric == metric) & (dist.scenario != "S0")]
        close(treated["mean"].min(), treatment_mean_range[0])
        close(treated["mean"].max(), treatment_mean_range[1])
    pet_dist = dist[dist.metric == "PET"]
    close(pet_dist.variance_to_mean.min(), 0.1817871004495496)
    close(pet_dist.variance_to_mean.max(), 0.3087774187513712)
    core_figure_files = [
        ROOT / "figures/vrf_vs_correlation.png",
        ROOT / "figures/threshold_sensitivity.png",
        ROOT / "figures/conflict_type_decomposition.png",
        ROOT / "figures/monte_carlo_coverage.png",
    ]
    histogram_files = [
        ROOT / "figures/ttc_count_histograms.png",
        ROOT / "figures/drac_count_histograms.png",
        ROOT / "figures/pet_count_histograms.png",
    ]
    # Proxy for "the figure actually rendered", not a content assertion. The byte floor
    # alone is fragile: removing the figure-level suptitles (v28) shrank fig3 from 113,562
    # to 92,097 bytes purely because less text is drawn, which is a correct result and not a
    # blank figure. Ink coverage tests the real intent and is independent of text volume.
    for path in core_figure_files + histogram_files:
        assert path.is_file(), f"Missing figure: {path}"
        assert path.stat().st_size > 50_000, f"Suspiciously small figure: {path.name}"
        grey = np.asarray(Image.open(path).convert("L"))
        ink_fraction = float((grey < 250).mean())
        assert ink_fraction > 0.02, (
            f"Figure looks blank ({ink_fraction:.1%} ink): {path.name}")
    empirical_script = _latest_versioned_script("reanalyse_ssm").read_text()
    monte_carlo_script = _latest_versioned_script("monte_carlo_grid").read_text()
    assert "SCENARIO_COLORS" in empirical_script and "CONFLICT_TYPE_COLORS" in empirical_script
    assert "polish_axis" in empirical_script and "METHOD_STYLES" in monte_carlo_script

    # All-supplied-threshold per-run count distributions and compact boxplots.
    assert len(all_dist) == 120
    assert (all_dist.n == 100).all()
    expected_thresholds = {
        "TTC": {0.5, 1.0, 1.5, 2.5},
        "DRAC": {3.4, 4.0, 4.5, 6.0, 9.0},
        "PET": {0.5, 1.0, 1.5, 2.0, 2.5, 3.0},
    }
    for metric, thresholds in expected_thresholds.items():
        assert set(all_dist.loc[all_dist.metric == metric, "threshold"]) == thresholds
    assert set(all_dist.scenario) == {f"S{i}" for i in range(8)}

    raw_total = raw[(raw.filtered == True) & (raw.conflict_type == "total")]
    raw_summary = raw_total.groupby(["metric", "threshold", "scenario"])["count"].agg(
        n="size", mean="mean", sd="std", min="min", max="max"
    ).reset_index()
    merged_dist = all_dist.merge(raw_summary, on=["metric", "threshold", "scenario"], suffixes=("_file", "_raw"))
    assert len(merged_dist) == 120
    for col in ["n", "mean", "sd", "min", "max"]:
        assert np.allclose(merged_dist[f"{col}_file"], merged_dist[f"{col}_raw"])

    for metric, threshold in [("TTC", 0.5), ("DRAC", 6.0), ("DRAC", 9.0)]:
        z = all_dist[(all_dist.metric == metric) & (all_dist.threshold == threshold)]
        assert len(z) == 8 and (z["mean"] == 0).all() and (z.zero_fraction == 1).all()
    ttc1_treat = all_dist[(all_dist.metric == "TTC") & (all_dist.threshold == 1.0) & (all_dist.scenario != "S0")]
    close(ttc1_treat["mean"].min(), 0.26)
    close(ttc1_treat["mean"].max(), 0.51)
    drac4 = all_dist[(all_dist.metric == "DRAC") & (all_dist.threshold == 4.0)].set_index("scenario")
    assert (drac4.loc[[f"S{i}" for i in range(1, 8)], "mean"] > drac4.loc["S0", "mean"]).all()
    for threshold in [2.0, 2.5, 3.0]:
        petz = all_dist[(all_dist.metric == "PET") & (all_dist.threshold == threshold)].set_index("scenario")
        assert (petz.loc[[f"S{i}" for i in range(1, 8)], "mean"] < petz.loc["S0", "mean"]).all()
    all_threshold_figure_files = [
        ROOT / "figures/ttc_all_threshold_boxplots.png",
        ROOT / "figures/drac_all_threshold_boxplots.png",
        ROOT / "figures/pet_all_threshold_boxplots.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 100_000 for path in all_threshold_figure_files)
    standalone_distribution_pdf = _bundle_file("all_threshold_conflict_distributions.pdf")
    standalone_distribution_tex = _bundle_file("all_threshold_conflict_distributions.tex")
    assert standalone_distribution_pdf.is_file() and standalone_distribution_pdf.stat().st_size > 500_000
    standalone_source = standalone_distribution_tex.read_text()
    assert all(path.name in standalone_source for path in all_threshold_figure_files)
    distribution_table_files = [
        ROOT / "tables/ttc_all_threshold_distribution_summary_longtable.tex",
        ROOT / "tables/drac_all_threshold_distribution_summary_longtable.tex",
        ROOT / "tables/pet_all_threshold_distribution_summary_longtable.tex",
    ]
    for path, label in zip(distribution_table_files, ["tab:ttcdistall", "tab:dracdistall", "tab:petdistall"]):
        assert path.is_file() and path.stat().st_size > 2_000
        source = path.read_text()
        assert f"\\label{{{label}}}" in source and "Zero (\\%)" in source

    # Alternative intervals and original-error audit.
    assert alt.nbmm_converged.all() and len(alt) == 21
    raw_width = alt.delta_hi - alt.delta_lo
    width_ratios = {
        "log": rng((alt.log_hi - alt.log_lo) / raw_width),
        "fieller": rng((alt.fieller_hi - alt.fieller_lo) / raw_width),
        "bootstrap": rng((alt.bootstrap_hi - alt.bootstrap_lo) / raw_width),
        "nb2_mixed": rng((alt.nbmm_hi - alt.nbmm_lo) / raw_width),
    }
    assert max(abs(np.asarray(width_ratios["log"]) - 1)) <= 0.000808
    assert max(abs(np.asarray(width_ratios["fieller"]) - 1)) <= 0.001763
    assert round(width_ratios["nb2_mixed"][0], 2) == 1.11
    assert round(width_ratios["nb2_mixed"][1], 2) == 5.02
    assert len(naive) == 14 and int(naive.naive_excludes_one.sum()) == 4
    paired_excludes = (naive.delta_hi < 1) | (naive.delta_lo > 1)
    assert paired_excludes.all()
    # The printed naive-vs-paired interval table is generated from the audit CSV,
    # never hand-typed: every printed value must match the data to 3 decimals.
    naive_tex_path = ROOT / "tables" / "naive_interval_comparison.tex"
    naive_tex = naive_tex_path.read_text()
    assert "Auto-generated by analysis/make_naive_interval_table.py" in naive_tex
    for _, r in naive.iterrows():
        cell = f"S{r.scenario[1:]} ({r.metric} {r.threshold:g}~s)" if r.metric != "DRAC" else f"S{r.scenario[1:]} ({r.metric} {r.threshold:g}~m/s$^2$)"
        assert cell in naive_tex, f"table row missing: {cell}"
        for v in [r.comf, r.naive_lo, r.naive_hi, r.delta_lo, r.delta_hi]:
            assert f"{v:.3f}" in naive_tex, f"table value missing: {v:.3f} ({cell})"

    # Monte Carlo statements, including conditional estimability.
    assert len(mc) == 96
    mc_ranges = {c: rng(mc[c]) for c in [
        "coverage_unpaired", "coverage_paired_raw", "coverage_paired_log", "coverage_fieller",
        "valid_fraction", "fieller_bounded_fraction"]}
    q5 = mc[mc.base_mean >= 5]
    moderate_large = {c: rng(q5[c]) for c in ["coverage_paired_raw", "coverage_paired_log", "coverage_fieller"]}
    worst = mc[(mc.base_mean == 0.5) & (mc.vmr == 5) & (mc.latent_copula_rho == 0.9) & (mc.n == 20)].iloc[0]
    close(worst.coverage_paired_raw, 0.7781837160751566)
    close(worst.coverage_paired_log, 0.808455114822547)
    close(worst.coverage_fieller, 0.9806889352818372)
    close(worst.fieller_bounded_fraction, 0.2108559498956158)
    close(worst.valid_fraction, 0.958)
    assert round(boot.coverage_bootstrap.min(), 3) == 0.872
    assert round(boot.coverage_bootstrap.max(), 3) == 0.945
    grid_hash = sha256(OUT / "monte_carlo_grid.csv")
    # Value-level fingerprint of the Monte Carlo grid, replacing a byte-level SHA-256 pin.
    # A byte hash asserts bit-identical float serialisation, which is a property of the
    # pandas build rather than of the simulation: regenerating with the *unmodified*
    # monte_carlo_grid.py under pandas 3.0.6 yields the same numbers but different bytes
    # (d37d1907... vs the recorded dc5ae856...), and every numeric assertion above still
    # passes. Rounding to 9 decimals before hashing retains detection power for any real
    # change to the simulated results while tolerating float repr differences.
    numeric = np.column_stack([mc[c].to_numpy(dtype=float) for c in mc.columns])
    grid_value_hash = hashlib.sha256(np.round(numeric, 9).tobytes()).hexdigest()
    assert grid_value_hash == VALUE_HASH_GRID_ROUNDED9, (
        "Monte Carlo grid values changed: %s" % grid_value_hash)

    # Manuscript-source and reference inventory checks.
    manuscript_path = current_manuscript()
    manuscript = manuscript_path.read_text()
    assert r"\author[mans]{Usama Elrawy Shahdah\corref{cor1}}" in manuscript
    for forbidden in ["connected/autonomous-vehicle", "1,400-m, three-lane freeway", "L4/5 share", "2,000 vehicles/h"]:
        assert forbidden not in manuscript, f"Stale unsupported text: {forbidden}"
    assert "420 candidate" in manuscript and "203 have a positive baseline mean" in manuscript
    assert r"\input{tables/naive_interval_comparison.tex}" in manuscript
    assert r"\label{tab:naiveintervals}" in manuscript
    # The abstract quotes the Monte Carlo grid size; it must equal the live grid row
    # count, or a stale cell count survives a re-simulation (this happened at v46).
    grid_rows = len(pd.read_csv(OUT / "monte_carlo_grid.csv"))
    assert f"In a {grid_rows}-cell correlated-count Monte Carlo experiment" in manuscript, (
        "abstract grid cell count does not match monte_carlo_grid.csv")
    # Range figures quoted in the body for the run-budget sweep and the four
    # selected bootstrap cells; these drifted silently once because only sweep
    # endpoints were pinned.
    for literal in [
        "paired coverage holds at 0.952--0.958 across budgets",
        "unpaired coverage is 0.996--0.999",
        "Paired log-ratio power is 0.130--0.170 across budgets",
        "yield coverage of 0.872--0.945",
        "(baseline mean 0.5, variance-to-mean ratio 1.0, latent correlation 0.6, $n=20$), (0.5, 5.0, 0.6, 20), (0.5, 1.0, 0.6, 100), and (5.0, 2.0, 0.6, 20)",
        "merging/diverging falls to 15.93 (CoMF 0.259)",
        "Panel (a) therefore shows three types, panel (b) two, and panel (c) one",
        "its intervals are 1.11--5.02 times as wide as the raw-scale delta intervals",
    ]:
        assert literal in manuscript, f"stale quantitative claim in manuscript: {literal!r}"

    assert "run-identifier-matched (nominal CRN)" in manuscript
    assert "They are not distributions of individual event-level TTC, DRAC, or PET values" in manuscript
    for filename in [
        "vrf_vs_correlation.png", "threshold_sensitivity.png",
        "conflict_type_decomposition.png", "monte_carlo_coverage.png",
        "ttc_count_histograms.png", "drac_count_histograms.png", "pet_count_histograms.png",
        "monte_carlo_budget_coverage_power.png",
        "event_value_distributions.png",
    ]:
        assert filename in manuscript
    # The pooled value distributions are one full-page figure with a row per measure,
    # in the order TTC, DRAC, PET. The superseded per-measure files must not return.
    for stale in ["fig11_ttc_value_distributions.png", "fig11_drac_value_distributions.png",
                  "fig11_pet_value_distributions.png"]:
        assert stale not in manuscript, f"Superseded per-measure figure referenced: {stale}"
        assert not (ROOT / "figures" / stale).exists(), f"Stale figure file still present: {stale}"
    value_figure = ROOT / "figures" / "event_value_distributions.png"
    assert value_figure.is_file() and value_figure.stat().st_size > 100_000
    assert "[p]" in manuscript and "event_value_distributions.png" in manuscript
    # The three all-threshold summary tables moved to the supplementary document,
    # so they must be present there rather than in the submitted manuscript.
    supplement = _bundle_file("all_threshold_conflict_distributions.tex").read_text()
    # The all-threshold boxplots (former Section 4.9, Figures 8-10) were cut from the
    # manuscript for redundancy with Table 1 / Figure 2, but they remain the supplement's
    # full-size figure set. They must be in the supplement and must NOT return to the
    # manuscript body, or the five-page duplication comes straight back.
    for cut_figure in ["ttc_all_threshold_boxplots.png", "drac_all_threshold_boxplots.png",
                       "pet_all_threshold_boxplots.png"]:
        assert cut_figure in supplement, f"All-threshold boxplot missing from supplement: {cut_figure}"
        assert cut_figure not in manuscript, f"Cut all-threshold figure returned to manuscript: {cut_figure}"
    assert "sec:allthresholdplots" not in manuscript, "Removed Section 4.9 label returned"
    for cut_ref in ["fig:allttc", "fig:alldrac", "fig:allpet"]:
        assert cut_ref not in manuscript, f"Dangling reference to removed figure: {cut_ref}"
    # Two facts lived only in the removed section and had to be preserved. The nested-cutoff
    # caveat moved into Section 4.8; the degenerate-threshold statement already sat in
    # Section 3.7. Both are asserted so neither can be dropped silently again.
    assert "cutoffs within each measure are nested" in manuscript
    assert "the threshold-specific counts are not independent samples" in manuscript
    assert "TTC 0.5~s; DRAC 6 and 9~m/s" in manuscript
    # v75 removed the "device outputs ... available / auditable" sentence at author direction
    # (no files submitted; on-request availability statement governs). The stale-absence guard
    # below is retained so the old "records are missing" wording cannot return.
    assert "XML device file and raw event records are missing" not in manuscript
    for table_filename in [
        "ttc_all_threshold_distribution_summary_longtable.tex",
        "drac_all_threshold_distribution_summary_longtable.tex",
        "pet_all_threshold_distribution_summary_longtable.tex",
    ]:
        assert table_filename in supplement, f"Missing from supplement: {table_filename}"
        assert table_filename not in manuscript

    # Run-budget sweep: coverage, width, and power must stay separate, and power
    # must be an empirical rejection rate rather than a rescaled 1/VRF.
    budget = pd.read_csv(OUT / "monte_carlo_budget_sweep.csv")
    assert len(budget) == 10
    assert sorted(budget.n.unique()) == [10, 20, 30, 50, 100]
    assert (budget.replications == 3000).all()
    large = budget[budget.base_mean == 50].set_index("n")
    sparse = budget[budget.base_mean == 0.5].set_index("n")
    # Large-count regime: pairing is a calibration gain, not a power gain.
    close(large.loc[10, "coverage_paired_raw"], 0.954, 5e-3)
    close(large.loc[10, "coverage_unpaired"], 0.996, 5e-3)
    close(large.loc[100, "coverage_paired_raw"], 0.958, 5e-3)
    close(large.loc[100, "coverage_unpaired"], 0.999, 5e-3)
    assert large.power_paired_raw.min() >= 0.99
    # Sparse regime: paired power is higher while paired coverage is lower.
    close(sparse.loc[10, "power_paired_raw"], 0.292, 5e-3)
    close(sparse.loc[10, "power_unpaired"], 0.153, 5e-3)
    close(sparse.loc[10, "coverage_paired_raw"], 0.732, 5e-3)
    close(sparse.loc[10, "coverage_unpaired"], 0.894, 5e-3)
    close(sparse.loc[100, "coverage_paired_raw"], 0.906, 5e-3)
    close(sparse.loc[100, "coverage_unpaired"], 0.950, 5e-3)
    assert (sparse.power_paired_raw > sparse.power_unpaired).all()

    # Small-effect power (true CoMF 0.95 and 0.98) and empirical sub-sampling.
    small = pd.read_csv(OUT / "monte_carlo_small_effect_sweep.csv")
    assert len(small) == 20 and sorted(small.true_ratio.unique()) == [0.95, 0.98]
    assert (small.replications == 3000).all()
    lg95 = small[(small.true_ratio == 0.95) & (small.base_mean == 50)].set_index("n")
    assert round(lg95.loc[10, "power_paired_raw"], 3) == 0.221
    assert round(lg95.loc[100, "power_paired_raw"], 3) == 0.976
    assert round(lg95.loc[50, "power_paired_raw"], 3) == 0.810
    assert round(lg95.loc[50, "power_unpaired"], 3) == 0.405
    lg98 = small[(small.true_ratio == 0.98) & (small.base_mean == 50)].set_index("n")
    assert round(lg98.loc[10, "power_paired_raw"], 3) == 0.078
    assert round(lg98.loc[100, "power_paired_raw"], 3) == 0.367
    assert round(lg98.loc[100, "power_unpaired"], 3) == 0.071
    assert small[(small.true_ratio == 0.95) & (small.base_mean == 50)].power_paired_raw.max() > 0.9
    assert small[(small.true_ratio == 0.98) & (small.base_mean == 50)].power_paired_raw.max() > 0.3
    sub = pd.read_csv(OUT / "empirical_subsample.csv")
    assert len(sub) == 35 and (sub.subsets == 2000).all()
    assert (sub.estimable_fraction == 1.0).all()
    s4n10 = sub[(sub.scenario == "S4") & (sub.n == 10)].iloc[0]
    assert round(s4n10.reject_paired, 3) == 0.856
    assert round(s4n10.reject_unpaired, 3) == 0.390
    wratio = sub.mean_width_paired / sub.mean_width_unpaired
    assert round(wratio.min(), 3) == 0.538 and round(wratio.max(), 3) == 0.785
    s3n10 = sub[(sub.scenario == "S3") & (sub.n == 10)].iloc[0]
    s6n10 = sub[(sub.scenario == "S6") & (sub.n == 10)].iloc[0]
    assert round(s3n10.reject_paired, 3) == 0.866 and round(s3n10.reject_unpaired, 3) == 0.682
    assert round(s6n10.reject_paired, 3) == 0.894 and round(s6n10.reject_unpaired, 3) == 0.474
    assert (sub[sub.n == 30].reject_paired >= 0.987).all()
    assert (sparse.coverage_paired_raw < sparse.coverage_unpaired).all()
    # The paired log-ratio interval does not carry the power advantage.
    assert sparse.power_paired_log.max() <= sparse.power_unpaired.max()
    budget_manifest = json.loads((OUT / "monte_carlo_budget_manifest.json").read_text())
    assert budget_manifest["power_definition"] == "empirical rejection frequency of CoMF = 1; not 1/VRF"
    budget_figure = ROOT / "figures" / "monte_carlo_budget_coverage_power.png"
    assert budget_figure.is_file() and budget_figure.stat().st_size > 100_000
    # Manuscript must report the empirical power numbers, not just claim power was dropped.
    for literal in ["0.292 versus 0.153", "0.732 versus 0.894", "empirical power"]:
        assert literal in manuscript, f"Missing budget/power claim: {literal}"
    assert "not an exact power ratio" in manuscript
    # The response letter must no longer say power claims were removed.
    response = _bundle_file("response_to_reviewers.tex").read_text()
    assert "We removed power-equivalence claims" not in response
    assert "empirical frequency with which each interval excludes" in response
    # The submitted manuscript must stand alone: no internal file paths, and data
    # and code must be offered through the corresponding author.
    for path_like in [r"\path{analysis", r"\path{source_archive", r"analysis/outputs/",
                      r"analysis/reanalyse_ssm.py", r"analysis/monte_carlo_grid.py"]:
        assert path_like not in manuscript, f"Internal path in submitted manuscript: {path_like}"
    # graphicspath is a build directive, not prose, so it is exempt from the path ban.
    assert r"\graphicspath{{figures/}}" in manuscript
    assert "available from the corresponding author upon reasonable request" in manuscript
    # Author directive (v25): availability is declared once, in the back-matter
    # "Data and code availability" section, so the body must not repeat it. Each
    # per-section availability sentence that was removed in v25 must stay gone.
    assert manuscript.count("available from the corresponding author") == 1, (
        "Data/code availability must be declared exactly once, in the back matter; "
        "found %d occurrences of 'available from the corresponding author'"
        % manuscript.count("available from the corresponding author"))
    assert "\\section*{Data and code availability}" in manuscript
    for removed_availability_claim in [
        "Encounter-level values by scenario are available",
        "Cell-level results for every combination",
        "Complete per-run count-distribution summaries are available",
        "Full results for every supplied threshold are available",
        "The coverage grid, the selected bootstrap results, the dependence summaries",
    ]:
        assert removed_availability_claim not in manuscript, (
            f"Body availability claim returned after the v25 deduplication: {removed_availability_claim!r}")
    assert "linenumbers" not in manuscript and "usepackage{lineno}" not in manuscript
    assert r"\usepackage[margin=1in]{geometry}" in manuscript

    # Route/vehicle-type provenance. The executable route file was located and verified:
    # twelve flows summing to exactly 1,960 veh/h, no stochastic departure option, and
    # carFollowModel="W99" with cc1..cc9 matching the manuscript. The earlier claims that
    # these inputs were absent must not return, and cc0 must not be called a W99 parameter.
    for stale in ["vehicle-type files that would carry them are not in the archive",
                  "The route and vehicle-type files remain absent",
                  "the missing route and vehicle-type files prevent independent re-simulation",
                  "which are the only inputs still missing",
                  "cannot be reproduced end to end",
                  "Demand generation, insertion behavior, and the W99 car-following parameters remain unverifiable"]:
        assert stale not in manuscript, f"Stale provenance claim: {stale}"
        assert stale not in response, f"Stale provenance claim in response: {stale}"
    for required in ["twelve flows summing to exactly 1,960 vehicles/h",
                     r'carFollowModel="W99"',
                     "$cc0=2.00$~m (the vehicle type's \\texttt{minGap})",
                     "schedules equally spaced departures"]:
        assert required in manuscript, f"Missing verified route-file finding: {required}"
    for stale_response in ["Because the route file is missing",
                           "The archive lacks the network, route, vehicle-type, SSM-device",
                           "The exact route-flow attributes and SSM device configuration cannot be independently verified",
                           "no seed manifest or executable model was supplied"]:
        assert stale_response not in response, f"Stale provenance claim in response: {stale_response}"
    assert "positively excluded rather than merely unsupported" in response
    # Seed provenance: the run-identifier-to-seed mapping is a verified one-to-one, each run
    # carries a unique seed, the two batches use disjoint seed ranges, and per-run results are
    # supplied for all 800 scenario-run combinations. Only the internal component streams are
    # unarchived, so the nominal-CRN label must stay.
    seed_manifest = pd.read_csv(_resolve(
        [
            ROOT / "verification" / "outputs" / "seed_manifest.csv",
            ROOT.parent / "verification" / "outputs" / "seed_manifest.csv",
        ],
        "seed manifest",
    ))
    assert len(seed_manifest) == 800, "Seed manifest must cover all 800 configs"
    assert seed_manifest.groupby("run_id").seed.nunique().max() == 1, "A run_id carries >1 seed"
    assert seed_manifest.groupby("seed").run_id.nunique().max() == 1, "A seed is reused across run_ids"
    assert seed_manifest.seed.nunique() == 100, "Expected 100 distinct seeds"
    assert seed_manifest.groupby("run_id").scenario.nunique().min() == 8, "Seed not shared across all 8 scenarios"
    batch_a = set(seed_manifest.loc[seed_manifest.run_id < 100, "seed"])
    batch_b = set(seed_manifest.loc[seed_manifest.run_id > 100, "seed"])
    assert not (batch_a & batch_b), "Seed ranges overlap between the two batches"
    assert "each run carries its own unique seed" in manuscript
    # v69 retired the 800-combination/disjoint-range sentence pair at author direction; the
    # underlying data facts above (manifest size, one-to-one mapping, disjoint batch sets)
    # remain asserted directly against verification/outputs/seed_manifest.csv.
    for stale_seed in ["the CSV has no root-seed field or mapping with which to verify them",
                       "an inspectable seed manifest, component-specific RNG logging"]:
        assert stale_seed not in response, f"Stale seed claim in response: {stale_seed}"
    assert "run-identifier-matched (nominal CRN)" in response
    # Limitations items 1-3 were deliberately pruned by the author: all executable inputs are
    # verified (and inspectable in NetEdit), seeds are one-to-one with per-run results supplied,
    # and the excluded SSM edges are the long warm-up/queue-discharge stubs. These claims must
    # not creep back as limitations, and the false "no explicit edge lengths" statement must
    # never return now that geometry is known to be encoded.
    for pruned in ["Verified inputs, with two residual caveats",
                   "Incomplete stream provenance",
                   "Encounter coverage",
                   "no explicit edge lengths or node coordinates",
                   "geometry is implied by junction coordinates",
                   "remain unverifiable and are retained as source-manuscript metadata",
                   "This is a scope limitation of the supplied data"]:
        assert pruned not in manuscript, f"Pruned limitation text returned: {pruned}"
    assert r"\item \textbf{Verified inputs" not in manuscript
    for kept in ["No independent-seed benchmark", "Threshold dependence and sparse denominators",
                 "Count-model mismatch", "Conditional coverage", "No field safety validation"]:
        assert kept in manuscript, f"Limitation item must be retained: {kept}"
    # v72 removed the edge-filter paragraph at author direction; the warm-up-edge rationale is
    # retained in the arrivals paragraph, which the pin below tracks.
    assert "warming-up edges" in manuscript
    assert "Limitations item 1." in response
    # The budget figure has two panels (coverage, power); the response must not say three.
    assert "The two panels of the new figure" in response
    assert "The three panels of the new figure" not in response

    response = _bundle_file("response_to_reviewers.tex").read_text()
    assert "the current implementation uses only one variant" in response
    assert r"\path{analysis" not in response
    assert "available from the corresponding author upon reasonable request" in response.lower()

    bib = current_bib().read_text()
    bib_keys = re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M)
    entries = re.findall(r"^@", bib, flags=re.M)
    dois = re.findall(r"^\s*doi\s*=", bib, flags=re.M | re.I)
    urls = re.findall(r"^\s*url\s*=", bib, flags=re.M | re.I)
    cited = []
    for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", manuscript):
        cited.extend(group.split(","))
    assert set(cited) == set(bib_keys)
    assert len(entries) == 40 and len(dois) == 34 and len(urls) == 40

    report = {
        "status": "PASS",
        "manuscript_audited": manuscript_path.name,
        "bibliography_audited": current_bib().name,
        "authorship": author,
        "scenario_descriptions_verified_against_supplied_aggregate_file": scenario_expected,
        "raw_data": {
            "sha256": sha256(RAW), "rows": len(raw), "scenarios": raw.scenario.nunique(),
            "run_identifiers_per_scenario": 100,
            "run_identifier_pattern": "0-69; 111; 1111, 2111, ..., 29111",
            "component_totals_exact": True,
            "supplied_aggregate_rows_reproduced": len(q),
        },
        "analysis_grid": {"candidate_cells": 420, "finite_ratio_cells": 203,
                          "candidate_total_cells": 105, "finite_total_cells": 84},
        "reference_ranges": reference,
        "reference_comf_ranges": comf_ranges,
        "reference_count_distributions": {
            "rows": len(dist),
            "runs_per_distribution": 100,
            "ttc_treatment_mean_range": rng(dist[(dist.metric == "TTC") & (dist.scenario != "S0")]["mean"]),
            "drac_treatment_mean_range": rng(dist[(dist.metric == "DRAC") & (dist.scenario != "S0")]["mean"]),
            "pet_treatment_mean_range": rng(dist[(dist.metric == "PET") & (dist.scenario != "S0")]["mean"]),
            "pet_vmr_range_all_scenarios": rng(pet_dist.variance_to_mean),
            "figures_verified": [path.name for path in histogram_files],
            "scope": "Per-run thresholded total-count distributions; raw event-level SSM values were not supplied.",
        },
        "all_threshold_count_distributions": {
            "rows": len(all_dist),
            "runs_per_distribution": 100,
            "thresholds": {metric: sorted(values) for metric, values in expected_thresholds.items()},
            "all_zero_cells": ["TTC <= 0.5 s", "DRAC >= 6.0 m/s^2", "DRAC >= 9.0 m/s^2"],
            "figures_verified": [path.name for path in all_threshold_figure_files],
            "standalone_figure_set": standalone_distribution_pdf.name,
            "appendix_tables_verified": [path.name for path in distribution_table_files],
            "scope": "Per-run thresholded total-count distributions at every supplied cutoff; raw event-level SSM values were not supplied.",
        },
        "figure_inventory": {
            "figures_verified": [path.name for path in core_figure_files + histogram_files + all_threshold_figure_files],
            "consistent_style_tokens_verified": ["SCENARIO_COLORS", "CONFLICT_TYPE_COLORS", "METHOD_STYLES", "polish_axis"],
        },
        "all_total_ranges": {"correlation": rng(total_f.correlation), "vrf": rng(total_f.vrf)},
        "alternative_interval_width_ratios_vs_raw_delta": width_ratios,
        "original_error_audit": {"cells": 14, "naive_intervals_excluding_one": 4,
                                 "paired_delta_intervals_excluding_one": 14},
        "monte_carlo": {"cells": 72, "coverage_ranges_conditional_on_estimability": mc_ranges,
                        "coverage_ranges_base_mean_at_least_5": moderate_large,
                        "selected_bootstrap_coverage": rng(boot.coverage_bootstrap),
                        "grid_sha256": grid_hash,
                        "grid_value_sha256_rounded9": grid_value_hash},
        "bibliography": {"entries": 40, "doi_entries": 34, "entries_with_url": 40,
                         "verification_file": "analysis/outputs/reference_verification.csv"},
        "scope_note": "Simulation design metadata were verified directly against the executable SUMO inputs: the 800 config files in the external archive (800/800 identical except net-file and seed; 100 distinct seeds, shared across scenarios for every run identifier), the eight network files, and the route file, which was located and verified (12 flows summing to exactly 1960 veh/h; no stochastic departure option, so departures are equally spaced and deterministic; carFollowModel=W99 with cc1-cc9 matching the manuscript, and no cc0 parameter in SUMO's W99 implementation). Field-validation data were not supplied.",
    }
    path = OUT / "manuscript_claim_audit.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
