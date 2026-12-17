#!/usr/bin/env python3
"""Portable planning, route generation, configuration, and execution pipeline.

The pipeline uses only the Python standard library and NumPy. It does not execute
SUMO unless the ``run`` subcommand is explicitly invoked.

Stochastic route files name explicit ``<vehicle>`` elements and one
``<route>`` per archived flow.  Each route lists the ordinary edges between
the flow's origin and destination edges, resolved from the supplied
network's connections; SUMO inserts the internal junction edges itself when
a vehicle traverses a junction, so no route names an internal edge.  The
resolved sequences are verified to be identical for every benchmark
network before any route file is written, which is what makes the matched
stochastic route file shareable byte-for-byte across those networks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

PIPELINE_VERSION = "v01"
MAX_WORKERS = 10
SIMULATION_END_S = 5400
REPLICATE_START = 1000
REPLICATE_END = 1099
REPLICATES = tuple(range(REPLICATE_START, REPLICATE_END + 1))
BENCHMARK_SCENARIOS = ("S0", "S5", "S6", "S7")
W99_SCENARIOS = ("S0", "S5", "S7")
# Expected sizes of the stochastic route set.  These are named so that the
# route audit can be exercised against a reduced design in the test suite.
EXPECTED_MATCHED_ROUTE_FILES = 100
EXPECTED_INDEPENDENT_ROUTE_FILES = 400
EXPECTED_INDEPENDENT_SCENARIOS = 4
ARCHIVED_SEED_RANGES = ((100, 390), (1010, 1700))
MATCHED_SEED_BASE = 31000
INDEPENDENT_SEED_BASES = {"S0": 32000, "S5": 33000, "S6": 34000, "S7": 35000}
SCENARIO_INDEX = {"S0": 0, "S5": 1, "S6": 2, "S7": 3}
NETWORK_FILES = {
    "S0": "test.net.xml",
    "S5": "test05.net.xml",
    "S6": "test06.net.xml",
    "S7": "test07.net.xml",
}
W99_OVERRIDES = {
    "P0": {"cc1": "1.99", "cc2": "7.86"},
    "P1": {"cc1": "1.791", "cc2": "7.86"},
    "P2": {"cc1": "2.189", "cc2": "7.86"},
    "P3": {"cc1": "1.99", "cc2": "7.074"},
    "P4": {"cc1": "1.99", "cc2": "8.646"},
}
REQUIRED_OUTPUT_FILES = (
    "ssm_output.xml",
    "tripinfo.xml",
    "statistics.xml",
    "e3_output.xml",
)
MANIFEST_FIELDS = (
    "run_key",
    "experiment",
    "block",
    "demand_process",
    "w99_setting",
    "scenario",
    "replicate",
    "root_seed",
    "network_sha256",
    "route_sha256",
    "edge_filter_sha256",
    "config_sha256",
    "ssm_output_sha256",
    "tripinfo_output_sha256",
    "statistics_output_sha256",
    "e3_output_sha256",
    "status",
    "attempt",
    "started_utc",
    "finished_utc",
    "duration_seconds",
    "python_version",
    "numpy_version",
    "os_version",
    "sumo_version_output",
)

SCRIPT_PATH = Path(__file__).resolve()
REVISION_ROOT = SCRIPT_PATH.parents[2]
GITHUB_REPO_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_OUTPUT_ROOT = REVISION_ROOT / "simulation_products" / "runs.v01"


class PipelineError(RuntimeError):
    """Raised for a validated pipeline violation."""


@dataclass(frozen=True)
class RunSpec:
    """One planned simulation run."""

    run_key: str
    experiment: str
    block: str
    demand_process: str
    w99_setting: str
    scenario: str
    replicate: int
    root_seed: int
    route_kind: str


@dataclass(frozen=True)
class ArchivedFlow:
    """Flow metadata parsed from the supplied deterministic route file."""

    flow_id: str
    vehicle_type: str
    from_edge: str
    to_edge: str
    rate_per_hour: float
    attributes: Mapping[str, str]


@dataclass(frozen=True)
class ArchivedRouteDefinition:
    """Vehicle type and flow definition from the supplied route file."""

    vtype_attributes: Mapping[str, str]
    flows: tuple[ArchivedFlow, ...]


@dataclass(frozen=True)
class VehicleRecord:
    """Departure data retained for the stochastic arrival audit."""

    vehicle_id: str
    flow_id: str
    unrounded_departure_s: float
    rounded_departure_s: float


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_sha256(payload: bytes) -> str:
    """Return the SHA-256 digest of bytes."""
    return hashlib.sha256(payload).hexdigest()


def utc_now() -> str:
    """Return an ISO-like UTC timestamp."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether path is below parent, with Python 3.8 compatibility."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def ensure_output_root_allowed(output_root: Path) -> Path:
    """Reject output locations below the public repository."""
    resolved = output_root.expanduser().resolve()
    if resolved == GITHUB_REPO_ROOT or is_relative_to(resolved, GITHUB_REPO_ROOT):
        raise PipelineError(
            "raw output root must not be located under revised_version_Dec11_2026/github_repo"
        )
    return resolved


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically replace a file with bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace a file with UTF-8 text."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a machine-readable JSON object."""
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_idempotent_bytes(path: Path, payload: bytes) -> None:
    """Create a deterministic artifact or verify that an existing copy matches."""
    if path.exists():
        if path.read_bytes() != payload:
            raise PipelineError(f"existing artifact differs from deterministic output: {path.name}")
        return
    atomic_write_bytes(path, payload)


def relative_posix(path: Path, base: Path) -> str:
    """Return a portable relative POSIX path."""
    return PurePosixPath(path.resolve().relative_to(base.resolve())).as_posix()


def validate_worker_count(workers: int) -> int:
    """Validate the hard process-worker limit."""
    if workers < 1 or workers > MAX_WORKERS:
        raise PipelineError(f"workers must be between 1 and {MAX_WORKERS}")
    return workers


def matched_root_seed(replicate: int) -> int:
    """Return the matched root seed for a replicate identifier."""
    if replicate not in REPLICATES:
        raise PipelineError(f"replicate must be between {REPLICATE_START} and {REPLICATE_END}")
    return MATCHED_SEED_BASE + 10 * (replicate - REPLICATE_START)


def independent_root_seed(scenario: str, replicate: int) -> int:
    """Return the scenario-specific independent root seed."""
    if scenario not in INDEPENDENT_SEED_BASES:
        raise PipelineError(f"unknown independent-seed scenario: {scenario}")
    if replicate not in REPLICATES:
        raise PipelineError(f"replicate must be between {REPLICATE_START} and {REPLICATE_END}")
    return INDEPENDENT_SEED_BASES[scenario] + 10 * (replicate - REPLICATE_START)


def build_plan() -> tuple[RunSpec, ...]:
    """Build the complete 2,800-run plan."""
    specifications: list[RunSpec] = []

    block_definitions = (
        ("independent_seed_benchmark", "det_matched", "deterministic"),
        ("independent_seed_benchmark", "det_independent", "deterministic"),
        ("stochastic_demand_sensitivity", "sto_matched", "stochastic"),
        ("stochastic_demand_sensitivity", "sto_independent", "stochastic"),
    )
    for experiment, block, demand_process in block_definitions:
        for scenario in BENCHMARK_SCENARIOS:
            for replicate in REPLICATES:
                if block in {"det_matched", "sto_matched"}:
                    root_seed = matched_root_seed(replicate)
                else:
                    root_seed = independent_root_seed(scenario, replicate)
                run_key = f"{block}__{scenario}__r{replicate}"
                specifications.append(
                    RunSpec(
                        run_key=run_key,
                        experiment=experiment,
                        block=block,
                        demand_process=demand_process,
                        w99_setting="P0",
                        scenario=scenario,
                        replicate=replicate,
                        root_seed=root_seed,
                        route_kind="deterministic" if demand_process == "deterministic" else "stochastic",
                    )
                )

    for setting in ("P1", "P2", "P3", "P4"):
        for scenario in W99_SCENARIOS:
            for replicate in REPLICATES:
                run_key = f"w99_sensitivity__{setting}__{scenario}__r{replicate}"
                specifications.append(
                    RunSpec(
                        run_key=run_key,
                        experiment="w99_cc1_cc2_sensitivity",
                        block="w99_sensitivity",
                        demand_process="deterministic",
                        w99_setting=setting,
                        scenario=scenario,
                        replicate=replicate,
                        root_seed=matched_root_seed(replicate),
                        route_kind="w99_variant",
                    )
                )

    assert_unique_run_keys(specifications)
    if len(specifications) != 2800:
        raise PipelineError(f"plan must contain 2800 runs, found {len(specifications)}")
    return tuple(specifications)


def assert_unique_run_keys(specifications: Sequence[RunSpec | Mapping[str, Any]]) -> None:
    """Reject duplicate run identifiers."""
    keys = [item.run_key if isinstance(item, RunSpec) else str(item["run_key"]) for item in specifications]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicates:
        raise PipelineError(f"duplicate run_key values: {duplicates[:5]}")


def plan_summary(specifications: Sequence[RunSpec]) -> dict[str, Any]:
    """Return count and seed summaries for the run plan."""
    block_counts = Counter(item.block for item in specifications)
    experiment_counts = Counter(item.experiment for item in specifications)
    scenario_counts = Counter(item.scenario for item in specifications)
    root_seeds = sorted({item.root_seed for item in specifications})
    return {
        "run_count": len(specifications),
        "unique_run_key_count": len({item.run_key for item in specifications}),
        "block_counts": dict(sorted(block_counts.items())),
        "experiment_counts": dict(sorted(experiment_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "replicate_range": [REPLICATE_START, REPLICATE_END],
        "new_root_seed_minimum": min(root_seeds),
        "new_root_seed_maximum": max(root_seeds),
        "archived_seed_ranges": [list(item) for item in ARCHIVED_SEED_RANGES],
        "w99_p0_reused_from": "det_matched",
        "w99_p0_rerun_count": 0,
    }


def plan_payload(specifications: Sequence[RunSpec]) -> dict[str, Any]:
    """Create a machine-readable plan without local absolute paths."""
    p0_reuse = []
    for scenario in W99_SCENARIOS:
        for replicate in REPLICATES:
            p0_reuse.append(
                {
                    "w99_setting": "P0",
                    "scenario": scenario,
                    "replicate": replicate,
                    "source_run_key": f"det_matched__{scenario}__r{replicate}",
                }
            )
    return {
        "schema_version": PIPELINE_VERSION,
        "generated_utc": utc_now(),
        "summary": plan_summary(specifications),
        "w99_p0_reuse": p0_reuse,
        "runs": [asdict(item) for item in specifications],
    }


def write_plan(output_root: Path, specifications: Sequence[RunSpec]) -> Path:
    """Write the complete run plan."""
    path = output_root / "plan.v01.json"
    atomic_write_json(path, plan_payload(specifications))
    return path


def locate_inputs(inputs_dir: Path) -> dict[str, Path]:
    """Locate required supplied inputs without generating replacements."""
    root = inputs_dir.expanduser().resolve()
    route_source = root / "routes.rou.xml"
    edge_filter = root / "exclude_SSM_list.txt"
    required = {"route_source": route_source, "edge_filter": edge_filter}
    for scenario, filename in NETWORK_FILES.items():
        required[f"network_{scenario}"] = root / "networks" / filename
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise PipelineError(f"required supplied inputs are missing: {', '.join(sorted(missing))}")
    return required


def parse_archived_route_definition(route_source: Path) -> ArchivedRouteDefinition:
    """Parse the supplied deterministic route definition."""
    root = ET.parse(route_source).getroot()
    vtypes = [element for element in root.findall("vType") if element.get("id") == "car"]
    if len(vtypes) != 1:
        raise PipelineError("supplied route file must define exactly one car vType")
    flows: list[ArchivedFlow] = []
    for element in root.findall("flow"):
        required = ("id", "type", "from", "to", "vehsPerHour")
        missing = [name for name in required if not element.get(name)]
        if missing:
            raise PipelineError(f"flow is missing required attributes: {', '.join(missing)}")
        try:
            rate = float(element.attrib["vehsPerHour"])
        except ValueError as exc:
            raise PipelineError(f"flow has invalid vehsPerHour: {element.get('id')}") from exc
        flows.append(
            ArchivedFlow(
                flow_id=element.attrib["id"],
                vehicle_type=element.attrib["type"],
                from_edge=element.attrib["from"],
                to_edge=element.attrib["to"],
                rate_per_hour=rate,
                attributes=dict(element.attrib),
            )
        )
    if len(flows) != 12:
        raise PipelineError(f"supplied route file must define 12 flows, found {len(flows)}")
    if len({flow.flow_id for flow in flows}) != len(flows):
        raise PipelineError("supplied flow identifiers are not unique")
    total_rate = sum(flow.rate_per_hour for flow in flows)
    if not np.isclose(total_rate, 1960.0):
        raise PipelineError(f"supplied flow rates must sum to 1960 veh/h, found {total_rate:g}")
    return ArchivedRouteDefinition(vtype_attributes=dict(vtypes[0].attrib), flows=tuple(flows))


def network_edge_graph(
    network_path: Path,
) -> tuple[frozenset[str], dict[str, tuple[str, ...]], frozenset[tuple[str, str]]]:
    """Return ordinary edges, their adjacency, and their connection pairs.

    Junction-internal edges (``function="internal"``, identifiers such as
    ``:J4_11``) are excluded: they are connection details that SUMO inserts
    while a vehicle traverses a junction, never route-file content.  Only
    connections between two ordinary edges enter the adjacency.
    """
    root = ET.parse(network_path).getroot()
    normal_edges: list[str] = []
    for element in root.findall("edge"):
        edge_id = element.get("id", "")
        if not edge_id or edge_id.startswith(":"):
            continue
        if element.get("function") == "internal":
            continue
        normal_edges.append(edge_id)
    normal_set = frozenset(normal_edges)
    adjacency_sets: dict[str, list[str]] = {edge_id: [] for edge_id in normal_edges}
    connection_pairs: set[tuple[str, str]] = set()
    for element in root.findall("connection"):
        source = element.get("from", "")
        target = element.get("to", "")
        if source not in normal_set or target not in normal_set:
            continue
        connection_pairs.add((source, target))
        if target not in adjacency_sets[source]:
            adjacency_sets[source].append(target)
    adjacency = {edge_id: tuple(targets) for edge_id, targets in adjacency_sets.items()}
    return normal_set, adjacency, frozenset(connection_pairs)


def resolve_flow_route_edges(
    definition: ArchivedRouteDefinition,
    network_path: Path,
) -> dict[str, tuple[str, ...]]:
    """Resolve each flow's ordinary-edge route in one network.

    The archived deterministic design expresses a movement with
    ``<flow from=... to=...>``, so SUMO selects the connecting ordinary
    edges itself.  The stochastic design must name that sequence
    explicitly.  A breadth-first search over ordinary-edge connections
    recovers the unique connecting sequence; writing only the two
    endpoint edges (``E0 E5``) is not a traversable route, because the
    endpoints are not directly connected.
    """
    normal_edges, adjacency, _ = network_edge_graph(network_path)
    resolved: dict[str, tuple[str, ...]] = {}
    for flow in definition.flows:
        for endpoint, role in ((flow.from_edge, "from"), (flow.to_edge, "to")):
            if endpoint not in normal_edges:
                raise PipelineError(
                    f"flow {flow.flow_id}: {role} edge {endpoint!r} is not an "
                    f"ordinary edge of {network_path.name}"
                )
        parents: dict[str, str | None] = {flow.from_edge: None}
        queue: deque[str] = deque([flow.from_edge])
        while queue:
            current = queue.popleft()
            if current == flow.to_edge:
                break
            for following in adjacency[current]:
                if following not in parents:
                    parents[following] = current
                    queue.append(following)
        if flow.to_edge not in parents:
            raise PipelineError(
                f"flow {flow.flow_id}: no ordinary-edge path from "
                f"{flow.from_edge} to {flow.to_edge} in {network_path.name}"
            )
        sequence: list[str] = []
        cursor: str | None = flow.to_edge
        while cursor is not None:
            sequence.append(cursor)
            cursor = parents[cursor]
        sequence.reverse()
        resolved[flow.flow_id] = tuple(sequence)
    return resolved


def resolve_all_flow_route_edges(
    definition: ArchivedRouteDefinition,
    network_paths: Mapping[str, Path],
) -> dict[str, tuple[str, ...]]:
    """Resolve flow routes in every network and require one shared answer.

    The matched stochastic route file is used byte-for-byte by every
    benchmark scenario, so its edge sequences must be the paths SUMO
    selects in each of those networks.  Any disagreement is a hard error
    rather than a silently scenario-dependent route.
    """
    if not network_paths:
        raise PipelineError("at least one network is required to resolve flow routes")
    resolved_by_scenario = {
        scenario: resolve_flow_route_edges(definition, path)
        for scenario, path in network_paths.items()
    }
    reference_scenario = next(iter(resolved_by_scenario))
    reference = resolved_by_scenario[reference_scenario]
    for scenario, resolved in resolved_by_scenario.items():
        if resolved != reference:
            differing = [
                flow_id
                for flow_id in reference
                if resolved.get(flow_id) != reference[flow_id]
            ]
            raise PipelineError(
                "ordinary-edge routes differ between "
                f"{reference_scenario} and {scenario} for flows: {', '.join(differing)}"
            )
    return reference


def validate_route_edges(
    definition: ArchivedRouteDefinition,
    route_edges: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Validate explicit ordinary-edge routes against the flow definition."""
    expected_ids = {flow.flow_id for flow in definition.flows}
    supplied_ids = set(route_edges)
    if supplied_ids != expected_ids:
        raise PipelineError(
            "route edges must cover exactly the defined flows; "
            f"missing={sorted(expected_ids - supplied_ids)}, "
            f"extra={sorted(supplied_ids - expected_ids)}"
        )
    validated: dict[str, tuple[str, ...]] = {}
    for flow in definition.flows:
        sequence = tuple(route_edges[flow.flow_id])
        if len(sequence) < 2:
            raise PipelineError(f"flow {flow.flow_id}: route needs at least two edges")
        if sequence[0] != flow.from_edge or sequence[-1] != flow.to_edge:
            raise PipelineError(
                f"flow {flow.flow_id}: route must run from {flow.from_edge} "
                f"to {flow.to_edge}, found {' '.join(sequence)}"
            )
        if any(edge_id.startswith(":") for edge_id in sequence):
            raise PipelineError(
                f"flow {flow.flow_id}: route names an internal junction edge; "
                "internal edges are inserted by SUMO and must not be written"
            )
        if len(set(sequence)) != len(sequence):
            raise PipelineError(f"flow {flow.flow_id}: route repeats an edge")
        validated[flow.flow_id] = sequence
    return validated


def rounded_millisecond(value: float) -> float:
    """Round a departure to milliseconds while retaining a positive time."""
    rounded = round(float(value), 3)
    if rounded <= 0.0:
        return 0.001
    return rounded


def generate_stochastic_arrivals(
    definition: ArchivedRouteDefinition,
    replicate: int,
    matched: bool,
    scenario_index: int,
    route_edges: Mapping[str, Sequence[str]] | None = None,
) -> tuple[bytes, tuple[VehicleRecord, ...]]:
    """Generate one explicit-vehicle stochastic route file.

    The matched entropy is ``SeedSequence([20261211, 1, replicate])`` and the
    independent entropy is ``SeedSequence([20261211, 2, scenario_index, replicate])``.
    Twelve child sequences are spawned in supplied-flow order.

    ``route_edges`` gives the ordinary-edge sequence for every flow, as
    resolved by :func:`resolve_all_flow_route_edges`.  It is mandatory:
    endpoint-only routes are not traversable in these networks.
    """
    if route_edges is None:
        raise PipelineError(
            "explicit ordinary-edge routes are required; resolve them with "
            "resolve_all_flow_route_edges before generating stochastic routes"
        )
    resolved_route_edges = validate_route_edges(definition, route_edges)
    if replicate not in REPLICATES:
        raise PipelineError(f"replicate must be between {REPLICATE_START} and {REPLICATE_END}")
    if matched:
        entropy = (20261211, 1, replicate)
    else:
        entropy = (20261211, 2, scenario_index, replicate)
    seed_sequence = np.random.SeedSequence(list(entropy))
    child_sequences = seed_sequence.spawn(len(definition.flows))

    unsorted_records: list[tuple[float, int, int, VehicleRecord]] = []
    for flow_index, (flow, child) in enumerate(zip(definition.flows, child_sequences)):
        generator = np.random.Generator(np.random.PCG64(child))
        rate_per_second = flow.rate_per_hour / 3600.0
        departure = 0.0
        ordinal = 0
        while True:
            departure += float(generator.exponential(1.0 / rate_per_second))
            if departure > SIMULATION_END_S:
                break
            vehicle_id = f"veh_{flow_index}_{ordinal:04d}"
            record = VehicleRecord(
                vehicle_id=vehicle_id,
                flow_id=flow.flow_id,
                unrounded_departure_s=departure,
                rounded_departure_s=rounded_millisecond(departure),
            )
            unsorted_records.append((departure, flow_index, ordinal, record))
            ordinal += 1

    unsorted_records.sort(key=lambda item: (item[0], item[1], item[2]))
    ordered_records: list[VehicleRecord] = []
    for index, (_, _, _, record) in enumerate(unsorted_records, start=1):
        ordered_records.append(
            VehicleRecord(
                vehicle_id=f"veh_{index:06d}",
                flow_id=record.flow_id,
                unrounded_departure_s=record.unrounded_departure_s,
                rounded_departure_s=record.rounded_departure_s,
            )
        )

    routes_root = ET.Element("routes")
    ET.SubElement(routes_root, "vType", dict(definition.vtype_attributes))
    flow_by_id = {flow.flow_id: flow for flow in definition.flows}
    for flow in definition.flows:
        ET.SubElement(
            routes_root,
            "route",
            {
                "id": f"route_{flow.flow_id}",
                "edges": " ".join(resolved_route_edges[flow.flow_id]),
            },
        )
    for record in ordered_records:
        flow = flow_by_id[record.flow_id]
        vehicle_attributes = {
            "id": record.vehicle_id,
            "type": flow.vehicle_type,
            "route": f"route_{flow.flow_id}",
            "depart": f"{record.rounded_departure_s:.3f}",
        }
        for name in ("departLane", "departPos", "departSpeed", "insertionChecks"):
            if name in flow.attributes:
                vehicle_attributes[name] = flow.attributes[name]
        ET.SubElement(routes_root, "vehicle", vehicle_attributes)

    xml_text = ET.tostring(routes_root, encoding="unicode", short_empty_elements=True)
    payload = ('<?xml version="1.0" encoding="UTF-8"?>\n' + xml_text + "\n").encode("utf-8")
    return payload, tuple(ordered_records)


def route_key_for_spec(specification: RunSpec) -> str:
    """Return the canonical route artifact key for a run."""
    if specification.route_kind == "deterministic":
        return "deterministic/source"
    if specification.route_kind == "w99_variant":
        return f"w99/{specification.w99_setting}/source"
    if specification.block == "sto_matched":
        return f"sto_matched/rep{specification.replicate}"
    if specification.block == "sto_independent":
        return f"sto_independent/{specification.scenario}/rep{specification.replicate}"
    raise PipelineError(f"unknown route kind: {specification.route_kind}")


def route_relative_path(specification: RunSpec) -> str:
    """Return the route path used by a run configuration."""
    if specification.route_kind == "deterministic":
        return "inputs/routes.rou.xml"
    if specification.route_kind == "w99_variant":
        return f"routes/w99/{specification.w99_setting}/routes.rou.xml"
    if specification.block == "sto_matched":
        return f"routes/sto_matched/rep{specification.replicate}/routes.rou.xml"
    if specification.block == "sto_independent":
        return (
            f"routes/sto_independent/{specification.scenario}"
            f"/rep{specification.replicate}/routes.rou.xml"
        )
    raise PipelineError(f"unknown route kind: {specification.route_kind}")


def config_relative_route_path(specification: RunSpec) -> str:
    """Return the route path as written into a run configuration.

    SUMO is launched with the per-run directory as its working directory, so
    every path inside a configuration is resolved against
    ``<output-root>/runs/<run_key>/``.  The configured route path therefore
    needs the two leading parent segments that the network and edge-filter
    paths already carry.  The output-root-relative path returned by
    ``route_relative_path`` is what the manifest rows and the per-run input
    hashes are keyed on, so the two forms are deliberately kept separate.
    """
    return f"../../{route_relative_path(specification)}"


def materialize_input_copies(inputs_dir: Path, output_root: Path) -> dict[str, Path]:
    """Copy supplied inputs into the portable product tree without alteration."""
    located = locate_inputs(inputs_dir)
    destinations = {
        "route_source": output_root / "inputs" / "routes.rou.xml",
        "edge_filter": output_root / "inputs" / "exclude_SSM_list.txt",
    }
    for scenario, filename in NETWORK_FILES.items():
        destinations[f"network_{scenario}"] = output_root / "inputs" / "networks" / filename
    for name, source in located.items():
        destination = destinations[name]
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_idempotent_bytes(destination, source.read_bytes())
    return destinations


def create_w99_route_variant(
    source_route: Path,
    destination: Path,
    setting: str,
) -> None:
    """Create a route variant by overriding only cc1 and cc2."""
    if setting not in W99_OVERRIDES or setting == "P0":
        raise PipelineError(f"invalid W99 variant setting: {setting}")
    root = ET.parse(source_route).getroot()
    vtypes = [element for element in root.findall("vType") if element.get("id") == "car"]
    if len(vtypes) != 1:
        raise PipelineError("supplied route file must define exactly one car vType")
    vtype = vtypes[0]
    vtype.set("cc1", W99_OVERRIDES[setting]["cc1"])
    vtype.set("cc2", W99_OVERRIDES[setting]["cc2"])
    xml_text = ET.tostring(root, encoding="unicode", short_empty_elements=True)
    payload = ('<?xml version="1.0" encoding="UTF-8"?>\n' + xml_text + "\n").encode("utf-8")
    write_idempotent_bytes(destination, payload)


def format_float(value: float) -> str:
    """Format an audit value without locale dependence."""
    return format(float(value), ".17g")


def write_route_artifacts(
    inputs_dir: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Generate deterministic variants and all stochastic route files."""
    materialized = materialize_input_copies(inputs_dir, output_root)
    source_route = materialized["route_source"]
    definition = parse_archived_route_definition(source_route)
    benchmark_networks = {
        scenario: materialized[f"network_{scenario}"] for scenario in BENCHMARK_SCENARIOS
    }
    route_edges = resolve_all_flow_route_edges(definition, benchmark_networks)

    for setting in ("P1", "P2", "P3", "P4"):
        create_w99_route_variant(
            source_route,
            output_root / "routes" / "w99" / setting / "routes.rou.xml",
            setting,
        )

    route_rows: list[dict[str, Any]] = [
        {
            "route_key": "deterministic/source",
            "route_kind": "deterministic_source",
            "block": "",
            "scenario": "",
            "replicate": "",
            "root_seed": "",
            "route_file": "inputs/routes.rou.xml",
            "sha256": file_sha256(source_route),
            "vehicle_count": "",
            "expected_count": "",
            "realized_count": "",
        }
    ]
    for setting in ("P1", "P2", "P3", "P4"):
        path = output_root / "routes" / "w99" / setting / "routes.rou.xml"
        route_rows.append(
            {
                "route_key": f"w99/{setting}/source",
                "route_kind": "w99_variant",
                "block": "w99_sensitivity",
                "scenario": "",
                "replicate": "",
                "root_seed": "",
                "route_file": relative_posix(path, output_root),
                "sha256": file_sha256(path),
                "vehicle_count": "",
                "expected_count": "",
                "realized_count": "",
            }
        )

    route_manifest_path = output_root / "route_manifest.v01.csv"
    arrival_audit_path = output_root / "arrival_audit.v01.csv"
    arrival_summary_path = output_root / "arrival_summary.v01.csv"
    route_manifest_fields = (
        "route_key",
        "route_kind",
        "block",
        "scenario",
        "replicate",
        "root_seed",
        "route_file",
        "sha256",
        "vehicle_count",
        "expected_count",
        "realized_count",
    )
    arrival_fields = (
        "route_key",
        "flow_id",
        "vehicle_id",
        "unrounded_departure_s",
        "rounded_departure_s",
    )
    summary_fields = (
        "route_key",
        "flow_id",
        "rate_per_hour",
        "expected_count",
        "realized_count",
        "first_unrounded_departure_s",
        "last_unrounded_departure_s",
        "first_rounded_departure_s",
        "last_rounded_departure_s",
    )

    route_manifest_descriptor, route_manifest_name = tempfile.mkstemp(
        prefix=".route_manifest.", suffix=".tmp", dir=output_root
    )
    arrival_descriptor, arrival_name = tempfile.mkstemp(
        prefix=".arrival_audit.", suffix=".tmp", dir=output_root
    )
    summary_descriptor, summary_name = tempfile.mkstemp(
        prefix=".arrival_summary.", suffix=".tmp", dir=output_root
    )
    route_manifest_temp = Path(route_manifest_name)
    arrival_temp = Path(arrival_name)
    summary_temp = Path(summary_name)
    try:
        with (
            os.fdopen(route_manifest_descriptor, "w", newline="", encoding="utf-8") as route_handle,
            os.fdopen(arrival_descriptor, "w", newline="", encoding="utf-8") as arrival_handle,
            os.fdopen(summary_descriptor, "w", newline="", encoding="utf-8") as summary_handle,
        ):
            route_writer = csv.DictWriter(route_handle, fieldnames=route_manifest_fields)
            arrival_writer = csv.DictWriter(arrival_handle, fieldnames=arrival_fields)
            summary_writer = csv.DictWriter(summary_handle, fieldnames=summary_fields)
            route_writer.writeheader()
            arrival_writer.writeheader()
            summary_writer.writeheader()
            for row in route_rows:
                route_writer.writerow(row)

            for replicate in REPLICATES:
                matched_payload, matched_records = generate_stochastic_arrivals(
                    definition,
                    replicate,
                    matched=True,
                    scenario_index=0,
                    route_edges=route_edges,
                )
                matched_path = output_root / "routes" / "sto_matched" / f"rep{replicate}" / "routes.rou.xml"
                write_idempotent_bytes(matched_path, matched_payload)
                route_key = f"sto_matched/rep{replicate}"
                route_writer.writerow(
                    {
                        "route_key": route_key,
                        "route_kind": "stochastic_matched",
                        "block": "sto_matched",
                        "scenario": "SHARED",
                        "replicate": replicate,
                        "root_seed": matched_root_seed(replicate),
                        "route_file": relative_posix(matched_path, output_root),
                        "sha256": bytes_sha256(matched_payload),
                        "vehicle_count": len(matched_records),
                        "expected_count": sum(flow.rate_per_hour for flow in definition.flows) * 1.5,
                        "realized_count": len(matched_records),
                    }
                )
                write_arrival_rows(
                    arrival_writer,
                    summary_writer,
                    route_key,
                    definition.flows,
                    matched_records,
                )

            for scenario in BENCHMARK_SCENARIOS:
                scenario_index = SCENARIO_INDEX[scenario]
                for replicate in REPLICATES:
                    payload, records = generate_stochastic_arrivals(
                        definition,
                        replicate,
                        matched=False,
                        scenario_index=scenario_index,
                        route_edges=route_edges,
                    )
                    path = (
                        output_root
                        / "routes"
                        / "sto_independent"
                        / scenario
                        / f"rep{replicate}"
                        / "routes.rou.xml"
                    )
                    write_idempotent_bytes(path, payload)
                    route_key = f"sto_independent/{scenario}/rep{replicate}"
                    route_writer.writerow(
                        {
                            "route_key": route_key,
                            "route_kind": "stochastic_independent",
                            "block": "sto_independent",
                            "scenario": scenario,
                            "replicate": replicate,
                            "root_seed": independent_root_seed(scenario, replicate),
                            "route_file": relative_posix(path, output_root),
                            "sha256": bytes_sha256(payload),
                            "vehicle_count": len(records),
                            "expected_count": sum(flow.rate_per_hour for flow in definition.flows) * 1.5,
                            "realized_count": len(records),
                        }
                    )
                    write_arrival_rows(
                        arrival_writer,
                        summary_writer,
                        route_key,
                        definition.flows,
                        records,
                    )
            for handle in (route_handle, arrival_handle, summary_handle):
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(route_manifest_temp, route_manifest_path)
        os.replace(arrival_temp, arrival_audit_path)
        os.replace(summary_temp, arrival_summary_path)
    finally:
        for temporary_path in (route_manifest_temp, arrival_temp, summary_temp):
            if temporary_path.exists():
                temporary_path.unlink()

    return {
        "route_manifest": str(route_manifest_path.name),
        "arrival_audit": str(arrival_audit_path.name),
        "arrival_summary": str(arrival_summary_path.name),
        "stochastic_route_file_count": 500,
        "matched_route_file_count": 100,
        "independent_route_file_count": 400,
    }


def write_arrival_rows(
    arrival_writer: csv.DictWriter,
    summary_writer: csv.DictWriter,
    route_key: str,
    flows: Sequence[ArchivedFlow],
    records: Sequence[VehicleRecord],
) -> None:
    """Write vehicle-level and flow-level arrival audit rows."""
    by_flow: dict[str, list[VehicleRecord]] = {flow.flow_id: [] for flow in flows}
    for record in records:
        by_flow[record.flow_id].append(record)
        arrival_writer.writerow(
            {
                "route_key": route_key,
                "flow_id": record.flow_id,
                "vehicle_id": record.vehicle_id,
                "unrounded_departure_s": format_float(record.unrounded_departure_s),
                "rounded_departure_s": f"{record.rounded_departure_s:.3f}",
            }
        )
    for flow in flows:
        flow_records = by_flow[flow.flow_id]
        first = flow_records[0] if flow_records else None
        last = flow_records[-1] if flow_records else None
        summary_writer.writerow(
            {
                "route_key": route_key,
                "flow_id": flow.flow_id,
                "rate_per_hour": format_float(flow.rate_per_hour),
                "expected_count": format_float(flow.rate_per_hour * 1.5),
                "realized_count": len(flow_records),
                "first_unrounded_departure_s": format_float(first.unrounded_departure_s) if first else "",
                "last_unrounded_departure_s": format_float(last.unrounded_departure_s) if last else "",
                "first_rounded_departure_s": f"{first.rounded_departure_s:.3f}" if first else "",
                "last_rounded_departure_s": f"{last.rounded_departure_s:.3f}" if last else "",
            }
        )


def build_config_text(
    specification: RunSpec,
    network_relative_path: str,
    route_relative_path_value: str,
) -> str:
    """Build one SUMO configuration matching the audited archived design."""
    escaped_network = html.escape(network_relative_path, quote=True)
    escaped_route = html.escape(route_relative_path_value, quote=True)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
               xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{escaped_network}"/>
        <route-files value="{escaped_route}"/>
        <additional-files value="e3_detectors.add.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="5400"/>
        <step-length value="0.1"/>
    </time>
    <processing>
        <default.action-step-length value="0.4"/>
        <time-to-impatience value="180"/>
        <time-to-teleport value="-1"/>
        <time-to-teleport.remove value="true"/>
        <extrapolate-departpos value="true"/>
        <collision.action value="none"/>
        <collision.check-junctions value="true"/>
    </processing>
    <output>
        <write-license value="true"/>
        <tripinfo-output value="tripinfo.xml"/>
        <tripinfo-output.write-unfinished value="true"/>
        <tripinfo-output.write-undeparted value="true"/>
        <statistic-output value="statistics.xml"/>
    </output>
    <Ssm_Device>
        <device.ssm.probability value="1"/>
        <device.ssm.file value="ssm_output.xml"/>
        <device.ssm.measures value="TTC DRAC PET"/>
        <device.ssm.thresholds value="3.0 3.0 5.0"/>
        <device.ssm.range value="50"/>
        <device.ssm.extratime value="5"/>
        <device.ssm.trajectories value="false"/>
        <device.ssm.geo value="true"/>
        <device.ssm.write-positions value="true"/>
        <device.ssm.write-lane-positions value="true"/>
        <device.ssm.mdrac.prt value="1"/>
        <device.ssm.exclude-conflict-types value=""/>
        <device.ssm.filter-edges.input-file value="../../inputs/exclude_SSM_list.txt"/>
    </Ssm_Device>
    <report>
        <verbose value="true"/>
        <log value="sumo_log.xml"/>
        <error-log value="sumo_error_log.xml"/>
        <duration-log.statistics value="true"/>
        <duration-log.disable value="true"/>
        <no-step-log value="true"/>
        <step-log.period value="100"/>
    </report>
    <Random-Number>
        <random value="false"/>
        <seed value="{specification.root_seed}"/>
    </Random-Number>
    <Gui-Only>
        <quit-on-end value="true"/>
        <start value="true"/>
    </Gui-Only>
</configuration>
"""


def build_e3_additional_text() -> str:
    """Build the per-run E3 detector additional file."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<additional xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/additional_file.xsd">
    <entryExitDetector id="e3_0" pos="-20.00,20.00" period="900.00" file="e3_output.xml">
        <detEntry lane="E1_0" pos="5.00"/>
        <detEntry lane="E1_1" pos="5.00"/>
        <detEntry lane="-E4_0" pos="5.00"/>
        <detEntry lane="-E4_1" pos="5.00"/>
        <detEntry lane="E8_0" pos="5.00"/>
        <detEntry lane="-E9_0" pos="5.00"/>
        <detExit lane="-E1_1" pos="-5.00"/>
        <detExit lane="-E1_0" pos="-5.00"/>
        <detExit lane="E4_0" pos="-5.00"/>
        <detExit lane="E4_1" pos="-5.00"/>
        <detExit lane="-E8_0" pos="-5.00"/>
        <detExit lane="E9_0" pos="-5.00"/>
    </entryExitDetector>
</additional>
"""


def run_directory(output_root: Path, specification: RunSpec) -> Path:
    """Return the collision-free directory for a run."""
    return output_root / "runs" / specification.run_key


def write_run_configuration(
    output_root: Path,
    specification: RunSpec,
) -> tuple[Path, Path, Path]:
    """Write the per-run configuration and E3 additional file."""
    directory = run_directory(output_root, specification)
    directory.mkdir(parents=True, exist_ok=True)
    network_relative = f"../../inputs/networks/{NETWORK_FILES[specification.scenario]}"
    config_text = build_config_text(
        specification,
        network_relative,
        config_relative_route_path(specification),
    )
    config_path = directory / "config.sumocfg"
    additional_path = directory / "e3_detectors.add.xml"
    atomic_write_text(config_path, config_text)
    atomic_write_text(additional_path, build_e3_additional_text())
    return directory, config_path, additional_path


def software_versions(sumo_version_output: str = "") -> dict[str, str]:
    """Return portable software-version metadata."""
    return {
        "python_version": sys.version.replace("\n", " "),
        "numpy_version": np.__version__,
        "os_version": platform.platform(),
        "sumo_version_output": sumo_version_output,
    }


def sanitize_error(
    message: str,
    output_root: Path,
    inputs_dir: Path | None = None,
) -> str:
    """Remove known local absolute paths from persisted error text."""
    sanitized = message.replace(str(output_root), "<output-root>")
    if inputs_dir is not None:
        sanitized = sanitized.replace(str(inputs_dir.expanduser().resolve()), "<inputs-dir>")
    return sanitized


def atomic_status_path(output_root: Path, specification: RunSpec) -> Path:
    """Return the per-run status path."""
    return run_directory(output_root, specification) / "status.json"


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise PipelineError(f"JSON object expected in {path.name}")
    return payload


def status_is_valid_success(output_root: Path, specification: RunSpec) -> bool:
    """Return whether a successful status and all hashed outputs remain valid."""
    status_path = atomic_status_path(output_root, specification)
    if not status_path.is_file():
        return False
    try:
        status = read_json(status_path)
    except (OSError, ValueError, PipelineError):
        return False
    if status.get("status") != "success":
        return False
    output_hashes = status.get("output_hashes")
    if not isinstance(output_hashes, dict):
        return False
    for filename in REQUIRED_OUTPUT_FILES:
        expected = output_hashes.get(filename)
        output_path = run_directory(output_root, specification) / filename
        if not isinstance(expected, str) or not output_path.is_file():
            return False
        if file_sha256(output_path) != expected:
            return False
    config_path = run_directory(output_root, specification) / "config.sumocfg"
    config_hash = status.get("input_hashes", {}).get("config")
    if not config_path.is_file() or not isinstance(config_hash, str):
        return False
    return file_sha256(config_path) == config_hash


def append_ledger_event(output_root: Path, event: Mapping[str, Any]) -> None:
    """Append one event to the parent JSONL ledger."""
    path = output_root / "run_ledger.v01.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(event), sort_keys=True, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def execute_run(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one run in a worker process and atomically persist its status."""
    specification = RunSpec(**payload["specification"])
    output_root = Path(payload["output_root"])
    sumo_binary = str(payload["sumo_binary"])
    sumo_version_output = str(payload["sumo_version_output"])
    timeout_seconds = int(payload["timeout_seconds"])
    inputs_dir = Path(payload["inputs_dir"]) if payload.get("inputs_dir") else None

    directory = run_directory(output_root, specification)
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "status.json"
    previous_attempt = 0
    if status_path.is_file():
        try:
            previous_attempt = int(read_json(status_path).get("attempt", 0))
        except (OSError, ValueError, PipelineError):
            previous_attempt = 0
    attempt = previous_attempt + 1

    started_utc = utc_now()
    start_clock = time.perf_counter()
    input_hashes: dict[str, str] = {}
    output_hashes: dict[str, str] = {}
    status = "failed"
    error = ""
    return_code: int | None = None

    try:
        _, config_path, _ = write_run_configuration(output_root, specification)
        route_path = output_root / route_relative_path(specification)
        network_path = output_root / "inputs" / "networks" / NETWORK_FILES[specification.scenario]
        edge_filter_path = output_root / "inputs" / "exclude_SSM_list.txt"
        for name, path in (
            ("config", config_path),
            ("route", route_path),
            ("network", network_path),
            ("edge_filter", edge_filter_path),
        ):
            if not path.is_file():
                raise PipelineError(f"required run input is missing: {name}")
            input_hashes[name] = file_sha256(path)

        environment = dict(os.environ)
        environment.update(
            {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
        )
        try:
            result = subprocess.run(
                [sumo_binary, "-c", "config.sumocfg"],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds if timeout_seconds > 0 else None,
                env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise PipelineError(f"SUMO timed out after {timeout_seconds} seconds") from exc
        except OSError as exc:
            raise PipelineError(f"could not execute SUMO: {exc}") from exc
        return_code = result.returncode
        if return_code != 0:
            raise PipelineError(f"SUMO exited with status {return_code}")
        for filename in REQUIRED_OUTPUT_FILES:
            output_path = directory / filename
            if not output_path.is_file():
                raise PipelineError(f"required SUMO output is missing: {filename}")
            output_hashes[filename] = file_sha256(output_path)
        status = "success"
    except Exception as exc:  # Failure details are persisted, never dropped.
        error = sanitize_error(str(exc), output_root, inputs_dir)

    finished_utc = utc_now()
    duration = time.perf_counter() - start_clock
    status_payload = {
        "schema_version": PIPELINE_VERSION,
        "run_key": specification.run_key,
        "experiment": specification.experiment,
        "block": specification.block,
        "demand_process": specification.demand_process,
        "w99_setting": specification.w99_setting,
        "scenario": specification.scenario,
        "replicate": specification.replicate,
        "root_seed": specification.root_seed,
        "status": status,
        "attempt": attempt,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "duration_seconds": round(duration, 6),
        "return_code": return_code,
        "input_hashes": input_hashes,
        "output_hashes": output_hashes,
        "software_versions": software_versions(sumo_version_output),
        "error": error,
    }
    atomic_write_json(status_path, status_payload)
    return status_payload


def resolve_sumo_binary(requested: str) -> Path:
    """Resolve an explicit binary, SUMO_HOME, or PATH in that order."""
    candidate = Path(requested).expanduser()
    if candidate.parent != Path(".") or candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise PipelineError(f"SUMO binary is not executable: {requested}")
        return resolved
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        home_candidate = Path(sumo_home).expanduser() / "bin" / requested
        if home_candidate.is_file() and os.access(home_candidate, os.X_OK):
            return home_candidate.resolve()
    path_candidate = shutil.which(requested)
    if path_candidate:
        return Path(path_candidate).resolve()
    raise PipelineError(f"could not resolve SUMO executable: {requested}")


def query_sumo_version(binary: Path, expected_substring: str | None) -> str:
    """Return exact SUMO version output and enforce an optional substring."""
    result = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = result.stdout + result.stderr
    if result.returncode != 0:
        raise PipelineError(f"SUMO version query failed with status {result.returncode}")
    if expected_substring and expected_substring not in combined:
        raise PipelineError(
            f"SUMO version output does not contain expected substring: {expected_substring}"
        )
    return combined


def load_statuses(output_root: Path) -> dict[str, dict[str, Any]]:
    """Load all persisted per-run status objects."""
    statuses: dict[str, dict[str, Any]] = {}
    runs_root = output_root / "runs"
    if not runs_root.is_dir():
        return statuses
    for path in runs_root.glob("*/status.json"):
        try:
            status = read_json(path)
        except (OSError, ValueError, PipelineError):
            continue
        run_key = status.get("run_key")
        if isinstance(run_key, str):
            statuses[run_key] = status
    return statuses


def build_manifest_rows(
    specifications: Sequence[RunSpec],
    statuses: Mapping[str, Mapping[str, Any]],
    output_root: Path,
) -> list[dict[str, Any]]:
    """Build one manifest row per planned run."""
    rows: list[dict[str, Any]] = []
    for specification in specifications:
        status = statuses.get(specification.run_key, {})
        input_hashes = status.get("input_hashes", {}) if isinstance(status, Mapping) else {}
        output_hashes = status.get("output_hashes", {}) if isinstance(status, Mapping) else {}
        versions = status.get("software_versions", {}) if isinstance(status, Mapping) else {}

        network_path = output_root / "inputs" / "networks" / NETWORK_FILES[specification.scenario]
        route_path = output_root / route_relative_path(specification)
        edge_filter_path = output_root / "inputs" / "exclude_SSM_list.txt"
        config_path = run_directory(output_root, specification) / "config.sumocfg"

        def hash_or_empty(path: Path) -> str:
            return file_sha256(path) if path.is_file() else ""

        rows.append(
            {
                "run_key": specification.run_key,
                "experiment": specification.experiment,
                "block": specification.block,
                "demand_process": specification.demand_process,
                "w99_setting": specification.w99_setting,
                "scenario": specification.scenario,
                "replicate": specification.replicate,
                "root_seed": specification.root_seed,
                "network_sha256": hash_or_empty(network_path),
                "route_sha256": hash_or_empty(route_path),
                "edge_filter_sha256": hash_or_empty(edge_filter_path),
                "config_sha256": hash_or_empty(config_path),
                "ssm_output_sha256": output_hashes.get("ssm_output.xml", ""),
                "tripinfo_output_sha256": output_hashes.get("tripinfo.xml", ""),
                "statistics_output_sha256": output_hashes.get("statistics.xml", ""),
                "e3_output_sha256": output_hashes.get("e3_output.xml", ""),
                "status": status.get("status", "not_run"),
                "attempt": status.get("attempt", 0),
                "started_utc": status.get("started_utc", ""),
                "finished_utc": status.get("finished_utc", ""),
                "duration_seconds": status.get("duration_seconds", ""),
                "python_version": versions.get("python_version", ""),
                "numpy_version": versions.get("numpy_version", ""),
                "os_version": versions.get("os_version", ""),
                "sumo_version_output": versions.get("sumo_version_output", ""),
            }
        )
    assert_unique_run_keys(rows)
    return rows


def write_manifest(
    specifications: Sequence[RunSpec],
    output_root: Path,
    filename: str = "run_manifest.v01.csv",
) -> Path:
    """Write the one-row-per-run manifest CSV."""
    statuses = load_statuses(output_root)
    rows = build_manifest_rows(specifications, statuses, output_root)
    path = output_root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path


def seed_audit(specifications: Sequence[RunSpec]) -> dict[str, Any]:
    """Audit the complete seed schedule."""
    violations: list[str] = []
    assert_unique_run_keys(specifications)
    if len(specifications) != 2800:
        violations.append(f"expected 2800 runs, found {len(specifications)}")

    expected_block_counts = {
        "det_independent": 400,
        "det_matched": 400,
        "sto_independent": 400,
        "sto_matched": 400,
        "w99_sensitivity": 1200,
    }
    actual_block_counts = Counter(item.block for item in specifications)
    if dict(sorted(actual_block_counts.items())) != expected_block_counts:
        violations.append("block counts do not match the pre-specified design")

    matched_scenarios = ("S0", "S5", "S6", "S7")
    for replicate in REPLICATES:
        expected = matched_root_seed(replicate)
        for scenario in matched_scenarios:
            roots = {
                item.root_seed
                for item in specifications
                if item.replicate == replicate
                and item.scenario == scenario
                and item.block in {"det_matched", "sto_matched"}
            }
            if roots != {expected}:
                violations.append(f"matched root mismatch for r{replicate}, {scenario}")
        for scenario, base in INDEPENDENT_SEED_BASES.items():
            expected_independent = base + 10 * (replicate - REPLICATE_START)
            roots = {
                item.root_seed
                for item in specifications
                if item.replicate == replicate
                and item.scenario == scenario
                and item.block in {"det_independent", "sto_independent"}
            }
            if roots != {expected_independent}:
                violations.append(f"independent root mismatch for r{replicate}, {scenario}")

    independent_roots = {
        item.root_seed
        for item in specifications
        if item.block in {"det_independent", "sto_independent"}
    }
    if len(independent_roots) != 400:
        violations.append(f"expected 400 distinct independent roots, found {len(independent_roots)}")

    new_roots = {item.root_seed for item in specifications}
    for lower, upper in ARCHIVED_SEED_RANGES:
        overlap = sorted(root for root in new_roots if lower <= root <= upper)
        if overlap:
            violations.append(f"new roots overlap archived range {lower}-{upper}")

    return {
        "schema_version": PIPELINE_VERSION,
        "audit": "seed",
        "status": "PASS" if not violations else "FAIL",
        "violations": violations,
        "run_count": len(specifications),
        "independent_root_count": len(independent_roots),
        "new_root_minimum": min(new_roots),
        "new_root_maximum": max(new_roots),
        "archived_seed_ranges": [list(item) for item in ARCHIVED_SEED_RANGES],
    }


def expected_config_values(specification: RunSpec) -> dict[str, str]:
    """Return fixed SUMO configuration values audited for every run."""
    return {
        "time/begin": "0",
        "time/end": "5400",
        "time/step-length": "0.1",
        "processing/default.action-step-length": "0.4",
        "processing/time-to-impatience": "180",
        "processing/time-to-teleport": "-1",
        "processing/time-to-teleport.remove": "true",
        "processing/extrapolate-departpos": "true",
        "processing/collision.action": "none",
        "processing/collision.check-junctions": "true",
        "output/tripinfo-output": "tripinfo.xml",
        "output/statistic-output": "statistics.xml",
        "Ssm_Device/device.ssm.probability": "1",
        "Ssm_Device/device.ssm.file": "ssm_output.xml",
        "Ssm_Device/device.ssm.measures": "TTC DRAC PET",
        "Ssm_Device/device.ssm.thresholds": "3.0 3.0 5.0",
        "Ssm_Device/device.ssm.range": "50",
        "Ssm_Device/device.ssm.extratime": "5",
        "Ssm_Device/device.ssm.trajectories": "false",
        "Ssm_Device/device.ssm.geo": "true",
        "Ssm_Device/device.ssm.write-positions": "true",
        "Ssm_Device/device.ssm.write-lane-positions": "true",
        "Ssm_Device/device.ssm.mdrac.prt": "1",
        "Ssm_Device/device.ssm.exclude-conflict-types": "",
        "Ssm_Device/device.ssm.filter-edges.input-file": "../../inputs/exclude_SSM_list.txt",
        "Random-Number/random": "false",
        "Random-Number/seed": str(specification.root_seed),
    }


def audit_config_file(
    config_path: Path,
    specification: RunSpec,
) -> list[str]:
    """Audit one generated SUMO configuration."""
    violations: list[str] = []
    try:
        root = ET.parse(config_path).getroot()
    except (ET.ParseError, OSError) as exc:
        return [f"cannot parse configuration: {exc}"]
    for xpath, expected in expected_config_values(specification).items():
        element = root.find(f".//{xpath}")
        if element is None:
            violations.append(f"missing configuration element {xpath}")
        elif element.get("value") != expected:
            violations.append(
                f"configuration value mismatch for {xpath}: "
                f"expected {expected!r}, found {element.get('value')!r}"
            )
    expected_network = f"../../inputs/networks/{NETWORK_FILES[specification.scenario]}"
    expected_route = config_relative_route_path(specification)
    net_element = root.find(".//input/net-file")
    route_element = root.find(".//input/route-files")
    if net_element is None or net_element.get("value") != expected_network:
        violations.append("network path does not match the declared scenario")
    if route_element is None or route_element.get("value") != expected_route:
        violations.append("route path does not match the declared run")
    for element in root.iter():
        value = element.get("value", "")
        if value.startswith("/"):
            violations.append(f"absolute path found in configuration value {value!r}")
    return violations


def audit_configs(
    specifications: Sequence[RunSpec],
    output_root: Path,
    require_configs: bool,
) -> dict[str, Any]:
    """Audit all generated per-run configurations."""
    violations: list[str] = []
    checked = 0
    missing = 0
    for specification in specifications:
        config_path = run_directory(output_root, specification) / "config.sumocfg"
        if not config_path.is_file():
            missing += 1
            continue
        checked += 1
        config_violations = audit_config_file(config_path, specification)
        if config_violations:
            violations.append(f"{specification.run_key}: {config_violations[0]}")
    if checked == 0 and missing:
        if require_configs:
            violations.append(f"all {missing} expected run configurations are missing")
    elif missing:
        violations.append(f"{missing} of {len(specifications)} run configurations are missing")
    status = "NOT_RUN" if checked == 0 and not require_configs and not violations else ("PASS" if not violations else "FAIL")
    return {
        "schema_version": PIPELINE_VERSION,
        "audit": "config",
        "status": status,
        "violations": violations,
        "configuration_count": checked,
        "missing_configuration_count": missing,
        "expected_configuration_count": len(specifications),
    }


def read_csv_index(path: Path, key_fields: Sequence[str]) -> dict[tuple[str, ...], dict[str, str]]:
    """Read a CSV into a tuple-keyed dictionary."""
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        indexed: dict[tuple[str, ...], dict[str, str]] = {}
        for row in reader:
            key = tuple(row[field] for field in key_fields)
            if key in indexed:
                raise PipelineError(f"duplicate key in {path.name}: {key}")
            indexed[key] = row
    return indexed


def audit_stochastic_route_file(
    path: Path,
    definition: ArchivedRouteDefinition,
    route_edges: Mapping[str, Sequence[str]] | None = None,
    connection_pairs: Iterable[tuple[str, str]] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Audit explicit vehicles, ordering, uniqueness, and flow assignment.

    When ``route_edges`` is supplied, every ``<route>`` must name exactly
    that ordinary-edge sequence.  Either way, a route may not name an
    internal junction edge, and when ``connection_pairs`` is supplied each
    consecutive pair must be a real ordinary-edge connection of the
    network — the endpoint-only sequence ``E0 E5`` fails that check.
    """
    violations: list[str] = []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return [f"cannot parse route file: {exc}"], []
    vtypes = [element for element in root.findall("vType") if element.get("id") == "car"]
    if len(vtypes) != 1:
        violations.append("route file does not define exactly one car vType")
    elif dict(vtypes[0].attrib) != dict(definition.vtype_attributes):
        violations.append("car vType differs from the supplied deterministic definition")
    routes = {element.get("id", ""): element for element in root.findall("route")}
    if len(routes) != len(definition.flows):
        violations.append(f"expected {len(definition.flows)} routes, found {len(routes)}")
    allowed_pairs = (
        frozenset(connection_pairs) if connection_pairs is not None else None
    )
    for flow in definition.flows:
        route = routes.get(f"route_{flow.flow_id}")
        if route is None:
            violations.append(f"missing route for flow {flow.flow_id}")
            continue
        tokens = (route.get("edges") or "").split()
        if route_edges is not None:
            expected_sequence = route_edges.get(flow.flow_id)
            if expected_sequence is None or tokens != list(expected_sequence):
                violations.append(f"route edges differ for flow {flow.flow_id}")
        elif not tokens or tokens[0] != flow.from_edge or tokens[-1] != flow.to_edge:
            violations.append(f"route endpoints differ for flow {flow.flow_id}")
        if any(token.startswith(":") for token in tokens):
            violations.append(
                f"route for flow {flow.flow_id} names an internal junction edge"
            )
        if allowed_pairs is not None:
            for source, target in zip(tokens, tokens[1:]):
                if (source, target) not in allowed_pairs:
                    violations.append(
                        f"route for flow {flow.flow_id} has no connection "
                        f"between {source} and {target}"
                    )
                    break

    vehicles = root.findall("vehicle")
    vehicle_ids: set[str] = set()
    previous_departure = -1.0
    flow_counts = Counter()
    parsed_rows: list[dict[str, str]] = []
    for vehicle in vehicles:
        vehicle_id = vehicle.get("id", "")
        if not vehicle_id or vehicle_id in vehicle_ids:
            violations.append(f"vehicle identifier is empty or duplicated: {vehicle_id!r}")
        vehicle_ids.add(vehicle_id)
        try:
            departure = float(vehicle.get("depart", ""))
        except ValueError:
            violations.append(f"vehicle has invalid departure: {vehicle_id}")
            continue
        if not 0.0 < departure <= SIMULATION_END_S:
            violations.append(f"vehicle departure is outside (0, 5400]: {vehicle_id}")
        if departure < previous_departure:
            violations.append(f"vehicles are not globally departure-sorted: {vehicle_id}")
        previous_departure = departure
        flow_id = vehicle.get("route", "").removeprefix("route_")
        flow_counts[flow_id] += 1
        parsed_rows.append(
            {
                "vehicle_id": vehicle_id,
                "flow_id": flow_id,
                "departure": f"{departure:.3f}",
            }
        )
    for flow in definition.flows:
        if flow_counts[flow.flow_id] == 0:
            violations.append(f"flow has no generated vehicles: {flow.flow_id}")
    return violations, parsed_rows


def audit_routes(
    specifications: Sequence[RunSpec],
    output_root: Path,
    inputs_dir: Path | None,
    require_routes: bool,
) -> dict[str, Any]:
    """Audit route artifacts, sharing, distinctness, and arrival records."""
    violations: list[str] = []
    manifest_path = output_root / "route_manifest.v01.csv"
    arrival_audit_path = output_root / "arrival_audit.v01.csv"
    arrival_summary_path = output_root / "arrival_summary.v01.csv"
    missing = [
        path.name
        for path in (manifest_path, arrival_audit_path, arrival_summary_path)
        if not path.is_file()
    ]
    if missing:
        if require_routes:
            violations.append(f"route audit artifacts are missing: {', '.join(missing)}")
        return {
            "schema_version": PIPELINE_VERSION,
            "audit": "route",
            "status": "NOT_RUN" if not require_routes else "FAIL",
            "violations": violations,
            "route_count": 0,
        }

    rows = read_csv_index(manifest_path, ("route_key",))
    route_rows = {key[0]: row for key, row in rows.items()}
    expected_keys = {"deterministic/source"}
    expected_keys.update({f"w99/{setting}/source" for setting in ("P1", "P2", "P3", "P4")})
    expected_keys.update({f"sto_matched/rep{replicate}" for replicate in REPLICATES})
    expected_keys.update(
        {
            f"sto_independent/{scenario}/rep{replicate}"
            for scenario in BENCHMARK_SCENARIOS
            for replicate in REPLICATES
        }
    )
    if set(route_rows) != expected_keys:
        violations.append("route manifest keys do not match the pre-specified design")

    materialized_source = output_root / "inputs" / "routes.rou.xml"
    if not materialized_source.is_file():
        violations.append("materialized deterministic route source is missing")
        definition = None
    else:
        definition = parse_archived_route_definition(materialized_source)
        if inputs_dir is not None:
            supplied = locate_inputs(inputs_dir)["route_source"]
            if file_sha256(supplied) != file_sha256(materialized_source):
                violations.append("materialized deterministic route differs from supplied source")

    if definition is not None:
        source_attributes = dict(definition.vtype_attributes)
        for setting in ("P1", "P2", "P3", "P4"):
            variant_path = output_root / "routes" / "w99" / setting / "routes.rou.xml"
            if not variant_path.is_file():
                violations.append(f"W99 route variant is missing: {setting}")
                continue
            root = ET.parse(variant_path).getroot()
            vtype = next(
                (element for element in root.findall("vType") if element.get("id") == "car"),
                None,
            )
            if vtype is None:
                violations.append(f"W99 route variant lacks car vType: {setting}")
                continue
            attributes = dict(vtype.attrib)
            for name in ("cc1", "cc2"):
                expected = W99_OVERRIDES[setting][name]
                if attributes.get(name) != expected:
                    violations.append(f"W99 {setting} {name} is not {expected}")
            for name, value in source_attributes.items():
                if name not in {"cc1", "cc2"} and attributes.get(name) != value:
                    violations.append(f"W99 {setting} changed non-target attribute {name}")

    matched_paths: set[str] = set()
    independent_paths: set[str] = set()
    for specification in specifications:
        if specification.route_kind == "stochastic":
            relative = route_relative_path(specification)
            if specification.block == "sto_matched":
                matched_paths.add(relative)
            else:
                independent_paths.add(relative)
    if len(matched_paths) != EXPECTED_MATCHED_ROUTE_FILES:
        violations.append(
            f"expected {EXPECTED_MATCHED_ROUTE_FILES} matched stochastic route files, "
            f"found {len(matched_paths)}"
        )
    if len(independent_paths) != EXPECTED_INDEPENDENT_ROUTE_FILES:
        violations.append(
            f"expected {EXPECTED_INDEPENDENT_ROUTE_FILES} independent stochastic route files, "
            f"found {len(independent_paths)}"
        )

    for replicate in REPLICATES:
        matched_references = {
            route_relative_path(specification)
            for specification in specifications
            if specification.block == "sto_matched" and specification.replicate == replicate
        }
        if len(matched_references) != 1:
            violations.append(f"matched stochastic route is not shared for r{replicate}")
        independent_references = {
            route_relative_path(specification)
            for specification in specifications
            if specification.block == "sto_independent" and specification.replicate == replicate
        }
        if len(independent_references) != EXPECTED_INDEPENDENT_SCENARIOS:
            violations.append(f"independent stochastic routes are not distinct for r{replicate}")

    checked_stochastic_files = 0
    if definition is not None:
        resolved_route_edges: dict[str, tuple[str, ...]] | None = None
        connection_pairs: frozenset[tuple[str, str]] | None = None
        try:
            materialized_networks = {
                scenario: output_root / "inputs" / "networks" / NETWORK_FILES[scenario]
                for scenario in BENCHMARK_SCENARIOS
            }
            resolved_route_edges = resolve_all_flow_route_edges(
                definition, materialized_networks
            )
            _, _, connection_pairs = network_edge_graph(
                next(iter(materialized_networks.values()))
            )
        except (OSError, PipelineError) as exc:
            violations.append(f"cannot resolve ordinary-edge routes: {exc}")
        # ``read_csv_index`` keys rows by tuples of the requested key fields;
        # ``route_rows`` is the same index with the single key field unwrapped
        # to a plain string, which is what the route-key tests below expect.
        for route_key, row in route_rows.items():
            if not route_key.startswith("sto_"):
                continue
            path = output_root / row["route_file"]
            if not path.is_file():
                violations.append(f"route file is missing: {route_key}")
                continue
            if file_sha256(path) != row["sha256"]:
                violations.append(f"route hash mismatch: {route_key}")
            route_violations, _ = audit_stochastic_route_file(
                path,
                definition,
                route_edges=resolved_route_edges,
                connection_pairs=connection_pairs,
            )
            if route_violations:
                violations.append(f"{route_key}: {route_violations[0]}")
            checked_stochastic_files += 1

    arrival_rows = 0
    with arrival_audit_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            arrival_rows += 1
            try:
                unrounded = float(row["unrounded_departure_s"])
                rounded = float(row["rounded_departure_s"])
            except ValueError:
                violations.append("arrival audit contains a nonnumeric departure")
                continue
            if rounded != rounded_millisecond(unrounded):
                violations.append("arrival audit rounded time is inconsistent")
                break
            if not 0.0 < rounded <= SIMULATION_END_S:
                violations.append("arrival audit contains an out-of-range departure")
                break
    if arrival_rows == 0:
        violations.append("arrival audit contains no vehicle rows")

    return {
        "schema_version": PIPELINE_VERSION,
        "audit": "route",
        "status": "PASS" if not violations else "FAIL",
        "violations": violations,
        "route_count": len(route_rows),
        "stochastic_route_file_count_checked": checked_stochastic_files,
        "arrival_vehicle_row_count": arrival_rows,
    }


def write_audit_json(
    output_root: Path,
    name: str,
    payload: Mapping[str, Any],
    include_local_provenance: bool,
    inputs_dir: Path | None,
) -> Path:
    """Write one audit JSON object."""
    result = dict(payload)
    if include_local_provenance:
        result["local_provenance"] = {
            "output_root": str(output_root.resolve()),
            "inputs_dir": str(inputs_dir.resolve()) if inputs_dir is not None else "",
        }
    path = output_root / name
    atomic_write_json(path, result)
    return path


def run_pipeline(
    inputs_dir: Path,
    output_root: Path,
    workers: int,
    sumo_binary_requested: str,
    expected_sumo_version: str | None,
    resume: bool,
    retry_failed: bool,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Execute selected runs with a bounded process pool."""
    validate_worker_count(workers)
    output_root = ensure_output_root_allowed(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    located = locate_inputs(inputs_dir)
    materialized = materialize_input_copies(inputs_dir, output_root)
    if file_sha256(located["route_source"]) != file_sha256(materialized["route_source"]):
        raise PipelineError("materialized deterministic route differs from supplied source")

    specifications = build_plan()
    sumo_binary = resolve_sumo_binary(sumo_binary_requested)
    sumo_version_output = query_sumo_version(sumo_binary, expected_sumo_version)
    append_ledger_event(
        output_root,
        {
            "event": "run_session_started",
            "timestamp_utc": utc_now(),
            "worker_count": workers,
            "sumo_version_output": sumo_version_output,
            "plan_run_count": len(specifications),
        },
    )

    selected: list[RunSpec] = []
    skipped: list[str] = []
    failed_not_retried: list[str] = []
    statuses = load_statuses(output_root)
    for specification in specifications:
        prior_status = statuses.get(specification.run_key, {}).get("status")
        if resume and prior_status == "success" and status_is_valid_success(
            output_root, specification
        ):
            skipped.append(specification.run_key)
            continue
        if resume and prior_status == "failed" and not retry_failed:
            failed_not_retried.append(specification.run_key)
            continue
        selected.append(specification)

    for run_key in skipped:
        append_ledger_event(
            output_root,
            {"event": "run_skipped", "timestamp_utc": utc_now(), "run_key": run_key},
        )
    for run_key in failed_not_retried:
        append_ledger_event(
            output_root,
            {
                "event": "run_not_retried",
                "timestamp_utc": utc_now(),
                "run_key": run_key,
                "reason": "explicit retry was not requested",
            },
        )

    payloads = [
        {
            "specification": asdict(specification),
            "output_root": str(output_root),
            "sumo_binary": str(sumo_binary),
            "sumo_version_output": sumo_version_output,
            "timeout_seconds": timeout_seconds,
            "inputs_dir": str(inputs_dir.expanduser().resolve()),
        }
        for specification in selected
    ]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(execute_run, payload): payload["specification"]["run_key"]
            for payload in payloads
        }
        for future in as_completed(futures):
            run_key = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "run_key": run_key,
                    "status": "failed",
                    "error": sanitize_error(str(exc), output_root, inputs_dir),
                }
            results.append(result)
            append_ledger_event(
                output_root,
                {
                    "event": "run_completed",
                    "timestamp_utc": utc_now(),
                    "run_key": run_key,
                    "status": result.get("status"),
                    "duration_seconds": result.get("duration_seconds"),
                    "error": result.get("error", ""),
                },
            )

    manifest_path = write_manifest(specifications, output_root)
    failures = [item for item in results if item.get("status") != "success"]
    append_ledger_event(
        output_root,
        {
            "event": "run_session_finished",
            "timestamp_utc": utc_now(),
            "selected_count": len(selected),
            "skipped_count": len(skipped),
            "not_retried_failure_count": len(failed_not_retried),
            "failure_count": len(failures),
        },
    )
    return {
        "selected_count": len(selected),
        "skipped_count": len(skipped),
        "not_retried_failure_count": len(failed_not_retried),
        "failure_count": len(failures),
        "failure_run_keys": sorted(item["run_key"] for item in failures),
        "not_retried_run_keys": sorted(failed_not_retried),
        "manifest": manifest_path.name,
        "sumo_version_output": sumo_version_output,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Portable SUMO simulation planning and execution pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="write the complete run plan")
    plan_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)

    routes_parser = subparsers.add_parser(
        "generate-routes", help="materialize inputs and generate route files"
    )
    routes_parser.add_argument("--inputs-dir", type=Path, required=True)
    routes_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)

    run_parser = subparsers.add_parser("run", help="execute planned simulations")
    run_parser.add_argument("--inputs-dir", type=Path, required=True)
    run_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run_parser.add_argument("--workers", type=int, default=min(MAX_WORKERS, os.cpu_count() or 1))
    run_parser.add_argument("--sumo-binary", default="sumo")
    run_parser.add_argument("--expected-sumo-version", default=None)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--retry-failed", action="store_true")
    run_parser.add_argument("--timeout-seconds", type=int, default=0)

    manifest_parser = subparsers.add_parser("manifest", help="write the run manifest")
    manifest_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    manifest_parser.add_argument("--filename", default="run_manifest.v01.csv")

    audit_parser = subparsers.add_parser("audit-plan", help="audit plan, seeds, routes, and configs")
    audit_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    audit_parser.add_argument("--inputs-dir", type=Path, default=None)
    audit_parser.add_argument("--require-routes", action="store_true")
    audit_parser.add_argument("--require-configs", action="store_true")
    audit_parser.add_argument("--include-local-provenance", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "plan":
            output_root = ensure_output_root_allowed(arguments.output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            specifications = build_plan()
            path = write_plan(output_root, specifications)
            print(json.dumps({"status": "PASS", "plan": path.name, **plan_summary(specifications)}))
            return 0

        if arguments.command == "generate-routes":
            output_root = ensure_output_root_allowed(arguments.output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            result = write_route_artifacts(arguments.inputs_dir, output_root)
            print(json.dumps({"status": "PASS", **result}))
            return 0

        if arguments.command == "run":
            result = run_pipeline(
                inputs_dir=arguments.inputs_dir,
                output_root=arguments.output_root,
                workers=arguments.workers,
                sumo_binary_requested=arguments.sumo_binary,
                expected_sumo_version=arguments.expected_sumo_version,
                resume=arguments.resume,
                retry_failed=arguments.retry_failed,
                timeout_seconds=arguments.timeout_seconds,
            )
            print(json.dumps(result, sort_keys=True))
            return 1 if result["failure_count"] or result["not_retried_failure_count"] else 0

        if arguments.command == "manifest":
            output_root = ensure_output_root_allowed(arguments.output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            specifications = build_plan()
            path = write_manifest(specifications, output_root, arguments.filename)
            print(json.dumps({"status": "PASS", "manifest": path.name, "rows": len(specifications)}))
            return 0

        if arguments.command == "audit-plan":
            output_root = ensure_output_root_allowed(arguments.output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            specifications = build_plan()
            seed_result = seed_audit(specifications)
            route_result = audit_routes(
                specifications,
                output_root,
                arguments.inputs_dir,
                arguments.require_routes,
            )
            config_result = audit_configs(
                specifications,
                output_root,
                arguments.require_configs,
            )
            write_audit_json(
                output_root,
                "seed_audit.v01.json",
                seed_result,
                arguments.include_local_provenance,
                arguments.inputs_dir,
            )
            write_audit_json(
                output_root,
                "route_audit.v01.json",
                route_result,
                arguments.include_local_provenance,
                arguments.inputs_dir,
            )
            write_audit_json(
                output_root,
                "config_audit.v01.json",
                config_result,
                arguments.include_local_provenance,
                arguments.inputs_dir,
            )
            violations = (
                seed_result["violations"]
                + route_result["violations"]
                + config_result["violations"]
            )
            combined = {
                "schema_version": PIPELINE_VERSION,
                "audit": "plan",
                "status": "PASS" if not violations else "FAIL",
                "violations": violations,
                "seed_status": seed_result["status"],
                "route_status": route_result["status"],
                "config_status": config_result["status"],
            }
            if arguments.include_local_provenance:
                combined["local_provenance"] = {
                    "output_root": str(output_root.resolve()),
                    "inputs_dir": str(arguments.inputs_dir.resolve())
                    if arguments.inputs_dir is not None
                    else "",
                }
            atomic_write_json(output_root / "audit_plan.v01.json", combined)
            print(json.dumps(combined, sort_keys=True))
            return 1 if violations else 0

        raise PipelineError(f"unknown command: {arguments.command}")
    except (PipelineError, OSError, ValueError, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
