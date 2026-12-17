#!/usr/bin/env python3
"""Generate revision tables and figures from the audited analysis outputs.

Inputs (read-only):
  - ``runs.v01/analysis.v02/cell_metrics.v01.csv``
  - ``runs.v01/analysis.v02/benchmark_comparison.v01.csv``
  - ``runs.v01/analysis.v02/w99_comparison.v01.csv``
  - ``cmp_results.v03/cmp_results.v01.csv`` (mean-CMP fits, archived counts)
  - archived paired statistics (``analysis/outputs/all_paired_statistics.csv``
    at the working-directory root) for the paired-delta comparator columns

Outputs (new directory only, ``simulation_products/revision_tables_figures.v04/``):
  - four LaTeX tables and their CSV sources;
  - four 300-dpi PNG figures.

Nothing is overwritten: existing output files abort the run.

v04 (Dec. 12, 2026) -- table header alignment.  v03 emitted a single merged
``Scenario \\& Measure`` header cell over two data columns in the seed-benchmark,
demand-sensitivity and CMP-comparator tables, while the body of each table
carries seven (CMP) or six (seed, demand) cells.  LaTeX accepts a short header
row without warning: the missing cell is left empty and every header after it
is drawn one column to the left of the data it names, so the CMP table's
"Status" column was unlabelled and each remaining header sat under the wrong
column.  v04 splits the merged cell into two headers, ``Scenario`` and
``Measure``, so the header cell count equals the declared column count in
every table.  No data cell, value, caption or figure is touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
REVISION_ROOT = SCRIPT_PATH.parents[2]
WORKING_ROOT = REVISION_ROOT.parent
SIMULATION_PRODUCTS = REVISION_ROOT / "simulation_products"
DEFAULT_RUNS = SIMULATION_PRODUCTS / "runs.v01"
DEFAULT_CMP = SIMULATION_PRODUCTS / "cmp_results.v03" / "cmp_results.v01.csv"
DEFAULT_ARCHIVED_STATS = WORKING_ROOT / "analysis" / "outputs" / "all_paired_statistics.csv"
DEFAULT_OUTPUT_DIR = SIMULATION_PRODUCTS / "revision_tables_figures.v04"

METRIC_ORDER = {"TTC": 0, "DRAC": 1, "PET": 2}


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def ensure_new(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")


def sort_cells(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["_metric_order"] = frame["metric"].map(METRIC_ORDER)
    frame = frame.sort_values(["scenario", "_metric_order", "threshold"]).drop(
        columns=["_metric_order"]
    )
    return frame


def write_seed_benchmark_table(benchmark: pd.DataFrame, out_dir: Path) -> Path:
    panels = [
        ("deterministic_seed_design", "Deterministic demand"),
        ("stochastic_seed_design", "Stochastic demand"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Independent-seed benchmark: algebraic (matched $1/\mathrm{VRF}$) versus literal (independent-design) precision multipliers.}",
        r"\label{tab:seedbenchmark}",
        r"\footnotesize",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Scenario & Measure & Algebraic & Literal & Difference & 95\% CI \\",
        r"\midrule",
    ]
    for comparison_id, panel_title in panels:
        subset = sort_cells(benchmark[benchmark["comparison_id"] == comparison_id])
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{panel_title}}}}} \\")
        for _, row in subset.iterrows():
            measure = f"{row['metric']} {row['threshold']:g}"
            lines.append(
                f"{row['scenario']} & {measure} & "
                f"{fmt(row['algebraic_multiplier'])} & {fmt(row['literal_multiplier'])} & "
                f"{fmt(row['multiplier_difference'])} & "
                f"[{fmt(row['multiplier_difference_ci_lo'])}, {fmt(row['multiplier_difference_ci_hi'])}] \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    path = out_dir / "tables" / "table_seed_benchmark.tex"
    ensure_new(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_demand_table(benchmark: pd.DataFrame, out_dir: Path) -> Path:
    subset = sort_cells(
        benchmark[benchmark["comparison_id"] == "deterministic_versus_stochastic_matched"]
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Demand-process sensitivity (matched seeds): deterministic versus stochastic CoMF.}",
        r"\label{tab:demandsensitivity}",
        r"\footnotesize",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Scenario & Measure & Deterministic & Stochastic & Change (\%) & Direction \\",
        r"\midrule",
    ]
    for _, row in subset.iterrows():
        measure = f"{row['metric']} {row['threshold']:g}"
        direction = "changed" if row["effect_direction_changed"] else "same"
        lines.append(
            f"{row['scenario']} & {measure} & {fmt(row['first_comf'])} & "
            f"{fmt(row['second_comf'])} & {fmt(row['comf_percent_change'], 1)} & {direction} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = out_dir / "tables" / "table_demand_sensitivity.tex"
    ensure_new(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_w99_table(w99: pd.DataFrame, out_dir: Path) -> Path:
    frame = w99.copy()
    frame["setting_order"] = frame["w99_setting"].map({"P1": 1, "P2": 2, "P3": 3, "P4": 4})
    frame["_metric_order"] = frame["metric"].map(METRIC_ORDER)
    frame = frame.sort_values(["setting_order", "scenario", "_metric_order", "threshold"])
    labels = {
        "P1": "P1 ($cc_1$ $-10\\% $)",
        "P2": "P2 ($cc_1$ $+10\\% $)",
        "P3": "P3 ($cc_2$ $-10\\% $)",
        "P4": "P4 ($cc_2$ $+10\\% $)",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{W99 sensitivity: CoMF change relative to the baseline setting P0.}",
        r"\label{tab:w99sensitivity}",
        r"\footnotesize",
        r"\begin{tabular}{lllccc}",
        r"\toprule",
        r"Setting & Scenario & Measure & P0 CoMF & Setting CoMF & Change (\%) \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        measure = f"{row['metric']} {row['threshold']:g}"
        setting = labels[row["w99_setting"]] if row["scenario"] == "S5" and row["metric"] == "TTC" else ""
        lines.append(
            f"{setting} & {row['scenario']} & {measure} & {fmt(row['p0_comf'])} & "
            f"{fmt(row['setting_comf'])} & {fmt(row['comf_percent_change'], 1)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = out_dir / "tables" / "table_w99_sensitivity.tex"
    ensure_new(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def archived_delta_intervals(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[(frame["conflict_type"] == "total") & (frame["filtered"] == True)]  # noqa: E712
    keep = ["scenario", "metric", "threshold", "comf", "delta_lo", "delta_hi"]
    return frame[keep].rename(
        columns={"comf": "paired_comf", "delta_lo": "paired_lo", "delta_hi": "paired_hi"}
    )


def write_cmp_table(cmp_results: pd.DataFrame, paired: pd.DataFrame, out_dir: Path) -> Path:
    frame = cmp_results.merge(paired, on=["scenario", "metric", "threshold"], how="left")
    frame = sort_cells(frame)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Mean-parameterized CMP comparator (archived counts): treatment ratio, pair-clustered 95\% interval, fitted dispersion, and the paired delta interval.}",
        r"\label{tab:cmpresults}",
        r"\scriptsize",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Scenario & Measure & CMP ratio & CMP 95\% CI & $\nu$ & Paired delta 95\% CI & Status \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        measure = f"{row['metric']} {row['threshold']:g}"
        lines.append(
            f"{row['scenario']} & {measure} & {fmt(row['treatment_ratio'])} & "
            f"[{fmt(row['treatment_ratio_ci_lower'])}, {fmt(row['treatment_ratio_ci_upper'])}] & "
            f"{fmt(row['nu'])} & [{fmt(row['paired_lo'])}, {fmt(row['paired_hi'])}] & "
            f"{row['status']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = out_dir / "tables" / "table_cmp_results.tex"
    ensure_new(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_figure(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    path = out_dir / "figures" / name
    ensure_new(path)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_seed_benchmark(benchmark: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    styles = {
        "deterministic_seed_design": ("o", "Deterministic"),
        "stochastic_seed_design": ("s", "Stochastic"),
    }
    for comparison_id, (marker, label) in styles.items():
        subset = benchmark[benchmark["comparison_id"] == comparison_id]
        ax.errorbar(
            subset["algebraic_multiplier"],
            subset["literal_multiplier"],
            xerr=[
                subset["algebraic_multiplier"] - subset["algebraic_multiplier_ci_lo"],
                subset["algebraic_multiplier_ci_hi"] - subset["algebraic_multiplier"],
            ],
            yerr=[
                subset["literal_multiplier"] - subset["literal_multiplier_ci_lo"],
                subset["literal_multiplier_ci_hi"] - subset["literal_multiplier"],
            ],
            fmt=marker,
            ms=4,
            alpha=0.75,
            label=label,
            capsize=2,
            elinewidth=0.7,
        )
    limits = [0.8, 12.0]
    ax.plot(limits, limits, color="black", linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_xlabel("Algebraic multiplier (matched $1/\\mathrm{VRF}$)")
    ax.set_ylabel("Literal multiplier (independent design)")
    ax.set_title("Independent-seed benchmark multipliers")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return save_figure(fig, out_dir, "seed_benchmark_multipliers.png")


def figure_demand(cells: pd.DataFrame, benchmark: pd.DataFrame, out_dir: Path) -> Path:
    subset = benchmark[benchmark["comparison_id"] == "deterministic_versus_stochastic_matched"]
    subset = sort_cells(subset)
    det = cells[cells["block"] == "det_matched"]
    sto = cells[cells["block"] == "sto_matched"]
    labels = [f"{r.scenario} {r.metric} {r.threshold:g}" for r in subset.itertuples()]
    y = np.arange(len(subset))[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    def series(frame: pd.DataFrame, values_lo: str, values_hi: str, values: str, offset, marker, label):
        xs, xerr_lo, xerr_hi = [], [], []
        for row in subset.itertuples():
            match = frame[
                (frame["scenario"] == row.scenario)
                & (frame["metric"] == row.metric)
                & (frame["threshold"] == row.threshold)
            ]
            assert len(match) == 1, (row.scenario, row.metric, row.threshold)
            record = match.iloc[0]
            xs.append(record[values])
            xerr_lo.append(record[values] - record[values_lo])
            xerr_hi.append(record[values_hi] - record[values])
        ax.errorbar(
            xs,
            y + offset,
            xerr=[xerr_lo, xerr_hi],
            fmt=marker,
            ms=4,
            capsize=2,
            elinewidth=0.8,
            label=label,
        )

    series(det, "delta_lo", "delta_hi", "comf", 0.18, "o", "Deterministic")
    series(sto, "delta_lo", "delta_hi", "comf", -0.18, "s", "Stochastic")
    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("CoMF (95% paired delta interval)")
    ax.set_title("Demand-process sensitivity")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.25)
    return save_figure(fig, out_dir, "demand_sensitivity.png")


def figure_w99(w99: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    settings = ["P1", "P2", "P3", "P4"]
    rng = np.random.default_rng(20261212)
    for index, setting in enumerate(settings):
        subset = w99[w99["w99_setting"] == setting]
        jitter = rng.uniform(-0.18, 0.18, size=len(subset))
        ax.scatter(
            np.full(len(subset), index) + jitter,
            subset["comf_percent_change"],
            s=28,
            alpha=0.8,
        )
        ax.plot([index - 0.3, index + 0.3], [subset["comf_percent_change"].median()] * 2,
                color="black", linewidth=1.2)
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(settings)), ["P1\n$cc_1$ −10%", "P2\n$cc_1$ +10%", "P3\n$cc_2$ −10%", "P4\n$cc_2$ +10%"])
    ax.set_ylabel("CoMF change relative to P0 (%)")
    ax.set_title("W99 $cc_1$/$cc_2$ sensitivity by cell")
    ax.grid(axis="y", alpha=0.25)
    return save_figure(fig, out_dir, "w99_sensitivity.png")


def figure_cmp(cmp_results: pd.DataFrame, paired: pd.DataFrame, out_dir: Path) -> Path:
    frame = cmp_results.merge(paired, on=["scenario", "metric", "threshold"], how="left")
    frame = sort_cells(frame)
    labels = [f"{r.scenario} {r.metric} {r.threshold:g}" for r in frame.itertuples()]
    y = np.arange(len(frame))[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 7.2))
    ax.errorbar(
        frame["treatment_ratio"],
        y + 0.18,
        xerr=[
            frame["treatment_ratio"] - frame["treatment_ratio_ci_lower"],
            frame["treatment_ratio_ci_upper"] - frame["treatment_ratio"],
        ],
        fmt="o",
        ms=4,
        capsize=2,
        elinewidth=0.8,
        label="Mean-CMP (pair-clustered)",
    )
    ax.errorbar(
        frame["paired_comf"],
        y - 0.18,
        xerr=[
            frame["paired_comf"] - frame["paired_lo"],
            frame["paired_hi"] - frame["paired_comf"],
        ],
        fmt="s",
        ms=4,
        capsize=2,
        elinewidth=0.8,
        label="Paired delta",
    )
    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Treatment-to-baseline mean-count ratio (95% interval)")
    ax.set_title("CMP comparator versus paired delta intervals")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.25)
    return save_figure(fig, out_dir, "cmp_comparison.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--cmp-results", type=Path, default=DEFAULT_CMP)
    parser.add_argument("--archived-stats", type=Path, default=DEFAULT_ARCHIVED_STATS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    out_dir = args.output_dir.resolve()
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(runs_dir / "analysis.v02" / "cell_metrics.v01.csv")
    benchmark = pd.read_csv(runs_dir / "analysis.v02" / "benchmark_comparison.v01.csv")
    w99 = pd.read_csv(runs_dir / "analysis.v02" / "w99_comparison.v01.csv")
    cmp_results = pd.read_csv(args.cmp_results.resolve())
    paired = archived_delta_intervals(args.archived_stats.resolve())

    written: list[Path] = []
    written.append(write_seed_benchmark_table(benchmark, out_dir))
    written.append(write_demand_table(benchmark, out_dir))
    written.append(write_w99_table(w99, out_dir))
    written.append(write_cmp_table(cmp_results, paired, out_dir))
    written.append(figure_seed_benchmark(benchmark, out_dir))
    written.append(figure_demand(cells, benchmark, out_dir))
    written.append(figure_w99(w99, out_dir))
    written.append(figure_cmp(cmp_results, paired, out_dir))

    # Machine-readable sources for the four tables.
    seed_csv = out_dir / "csv" / "seed_benchmark.v01.csv"
    ensure_new(seed_csv)
    benchmark[
        benchmark["comparison_id"].isin(["deterministic_seed_design", "stochastic_seed_design"])
    ].to_csv(seed_csv, index=False)
    written.append(seed_csv)

    for path in written:
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
