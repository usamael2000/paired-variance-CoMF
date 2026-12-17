#!/usr/bin/env python3
"""Pure-Python tests for the portable simulation pipeline.

No SUMO process is launched. All generated files are confined to a temporary
directory below ``revised_version_Dec11_2026/simulation_products/test_scratch.v01``.
"""

from __future__ import annotations

import csv
import importlib.util
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "analysis"
    / "simulation_pipeline.v05.py"
)
SPEC = importlib.util.spec_from_file_location("simulation_pipeline_v05", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
# Registering the module before execution is required: dataclasses resolves
# cls.__module__ through sys.modules while the class body is executed.
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

SCRATCH_ROOT = (
    Path(__file__).resolve().parents[2]
    / "simulation_products"
    / "test_scratch.v03"
)

# The supplied benchmark networks, used to resolve ordinary-edge routes.
# Supplied inputs are resolved from the working-tree product area when it
# exists, and otherwise from this repository's own ``inputs/`` directory, so
# the suite also runs in a standalone download of the repository.
_INPUT_CANDIDATES = (
    Path(__file__).resolve().parents[2] / "simulation_products" / "inputs.v01",
    Path(__file__).resolve().parents[1] / "inputs",
)
INPUTS_V01 = next(
    (candidate for candidate in _INPUT_CANDIDATES if (candidate / "networks").is_dir()),
    _INPUT_CANDIDATES[-1],
)

EXPECTED_ROUTE_EDGES = {
    "flow_eb_through": ("E0", "E1", "E2", "E3", "E4", "E5"),
    "flow_eb_right": ("E0", "E1", "E2", "-E8", "-E7"),
    "flow_eb_left": ("E0", "E1", "E2", "E9", "E10"),
    "flow_wb_through": ("-E5", "-E4", "-E3", "-E2", "-E1", "-E0"),
    "flow_wb_right": ("-E5", "-E4", "-E3", "E9", "E10"),
    "flow_wb_left": ("-E5", "-E4", "-E3", "-E8", "-E7"),
    "flow_nb_through": ("E7", "E8", "E9", "E10"),
    "flow_nb_right": ("E7", "E8", "E3", "E4", "E5"),
    "flow_nb_left": ("E7", "E8", "-E2", "-E1", "-E0"),
    "flow_sb_through": ("-E10", "-E9", "-E8", "-E7"),
    "flow_sb_right": ("-E10", "-E9", "-E2", "-E1", "-E0"),
    "flow_sb_left": ("-E10", "-E9", "E3", "E4", "E5"),
}


class SimulationPipelineTests(unittest.TestCase):
    """Checks for design, route generation, validation, and manifest behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="simulation_", dir=SCRATCH_ROOT))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_plan_has_exact_unique_run_counts(self) -> None:
        plan = MODULE.build_plan()
        self.assertEqual(len(plan), 2800)
        self.assertEqual(len({item.run_key for item in plan}), 2800)
        counts = Counter(item.block for item in plan)
        self.assertEqual(
            counts,
            {
                "det_matched": 400,
                "det_independent": 400,
                "sto_matched": 400,
                "sto_independent": 400,
                "w99_sensitivity": 1200,
            },
        )
        self.assertEqual(
            Counter(item.scenario for item in plan if item.block == "w99_sensitivity"),
            {"S0": 400, "S5": 400, "S7": 400},
        )
        self.assertEqual(
            {item.w99_setting for item in plan if item.block == "w99_sensitivity"},
            {"P1", "P2", "P3", "P4"},
        )
        self.assertEqual(
            {item.replicate for item in plan},
            set(range(1000, 1100)),
        )

    def test_seed_schedule_sharing_independence_and_archive_disjointness(self) -> None:
        plan = MODULE.build_plan()
        for replicate in MODULE.REPLICATES:
            matched = {
                item.root_seed
                for item in plan
                if item.replicate == replicate
                and item.block in {"det_matched", "sto_matched"}
            }
            self.assertEqual(matched, {31000 + 10 * (replicate - 1000)})
            for scenario, base in MODULE.INDEPENDENT_SEED_BASES.items():
                independent = {
                    item.root_seed
                    for item in plan
                    if item.replicate == replicate
                    and item.scenario == scenario
                    and item.block in {"det_independent", "sto_independent"}
                }
                self.assertEqual(independent, {base + 10 * (replicate - 1000)})
        independent_roots = {
            item.root_seed
            for item in plan
            if item.block in {"det_independent", "sto_independent"}
        }
        self.assertEqual(len(independent_roots), 400)
        for lower, upper in MODULE.ARCHIVED_SEED_RANGES:
            self.assertFalse(any(lower <= seed <= upper for seed in independent_roots))
        audit = MODULE.seed_audit(plan)
        self.assertEqual(audit["status"], "PASS", audit)

    def test_w99_values_are_exact_and_only_cc1_cc2_change(self) -> None:
        self.assertEqual(
            MODULE.W99_OVERRIDES,
            {
                "P0": {"cc1": "1.99", "cc2": "7.86"},
                "P1": {"cc1": "1.791", "cc2": "7.86"},
                "P2": {"cc1": "2.189", "cc2": "7.86"},
                "P3": {"cc1": "1.99", "cc2": "7.074"},
                "P4": {"cc1": "1.99", "cc2": "8.646"},
            },
        )
        source = self._write_minimal_route_source()
        destination = self.temp_dir / "variant.rou.xml"
        MODULE.create_w99_route_variant(source, destination, "P3")
        import xml.etree.ElementTree as ET

        source_root = ET.parse(source).getroot()
        variant_root = ET.parse(destination).getroot()
        source_type = source_root.find("vType")
        variant_type = variant_root.find("vType")
        assert source_type is not None and variant_type is not None
        self.assertEqual(variant_type.get("cc1"), "1.99")
        self.assertEqual(variant_type.get("cc2"), "7.074")
        for name, value in source_type.attrib.items():
            if name not in {"cc1", "cc2"}:
                self.assertEqual(variant_type.get(name), value)

    def test_poisson_route_generation_is_reproducible_with_flow_counts(self) -> None:
        source = self._write_minimal_route_source()
        definition = MODULE.parse_archived_route_definition(source)
        route_edges = self._route_edges(definition)
        first, first_records = MODULE.generate_stochastic_arrivals(
            definition, replicate=1000, matched=True, scenario_index=0, route_edges=route_edges
        )
        second, second_records = MODULE.generate_stochastic_arrivals(
            definition, replicate=1000, matched=True, scenario_index=0, route_edges=route_edges
        )
        self.assertEqual(first, second)
        self.assertEqual(first_records, second_records)
        counts = Counter(record.flow_id for record in first_records)
        self.assertEqual(set(counts), {flow.flow_id for flow in definition.flows})
        self.assertEqual(len(first_records), sum(counts.values()))
        self.assertGreater(len(first_records), 2500)
        self.assertLess(len(first_records), 3400)
        for flow in definition.flows:
            expected = flow.rate_per_hour * 1.5
            self.assertLess(abs(counts[flow.flow_id] - expected), 8.0 * expected**0.5)

        independent_a, _ = MODULE.generate_stochastic_arrivals(
            definition,
            replicate=1000,
            matched=False,
            scenario_index=0,
            route_edges=route_edges,
        )
        independent_b, _ = MODULE.generate_stochastic_arrivals(
            definition,
            replicate=1000,
            matched=False,
            scenario_index=1,
            route_edges=route_edges,
        )
        self.assertNotEqual(independent_a, independent_b)

    def test_matched_route_is_shared_and_independent_routes_are_distinct(self) -> None:
        plan = MODULE.build_plan()
        for replicate in (1000, 1099):
            matched = {
                MODULE.route_relative_path(item)
                for item in plan
                if item.block == "sto_matched" and item.replicate == replicate
            }
            self.assertEqual(len(matched), 1)
            independent = {
                MODULE.route_relative_path(item)
                for item in plan
                if item.block == "sto_independent" and item.replicate == replicate
            }
            self.assertEqual(len(independent), 4)

    def test_vehicle_ordering_and_uniqueness(self) -> None:
        source = self._write_minimal_route_source()
        definition = MODULE.parse_archived_route_definition(source)
        route_edges = self._route_edges(definition)
        _, _, connection_pairs = MODULE.network_edge_graph(
            self._benchmark_networks()["S0"]
        )
        payload, records = MODULE.generate_stochastic_arrivals(
            definition,
            replicate=1007,
            matched=False,
            scenario_index=2,
            route_edges=route_edges,
        )
        path = self.temp_dir / "stochastic.rou.xml"
        path.write_bytes(payload)
        violations, parsed = MODULE.audit_stochastic_route_file(
            path,
            definition,
            route_edges=route_edges,
            connection_pairs=connection_pairs,
        )
        self.assertEqual(violations, [])
        self.assertEqual(len(parsed), len(records))
        self.assertEqual(len({row["vehicle_id"] for row in parsed}), len(parsed))
        departures = [float(row["departure"]) for row in parsed]
        self.assertEqual(departures, sorted(departures))
        self.assertTrue(all(0.0 < value <= 5400.0 for value in departures))
        self.assertEqual(
            [record.vehicle_id for record in records],
            [row["vehicle_id"] for row in parsed],
        )

    def test_worker_cap_is_rejected(self) -> None:
        MODULE.validate_worker_count(10)
        with self.assertRaisesRegex(MODULE.PipelineError, "between 1 and 10"):
            MODULE.validate_worker_count(11)
        with self.assertRaisesRegex(MODULE.PipelineError, "between 1 and 10"):
            MODULE.validate_worker_count(0)

    def test_manifest_has_one_unique_row_per_run(self) -> None:
        output_root = self.temp_dir / "manifest_root"
        output_root.mkdir(parents=True, exist_ok=True)
        plan = MODULE.build_plan()
        statuses = {
            item.run_key: {
                "status": "success",
                "attempt": 1,
                "started_utc": "2026-12-12T00:00:00Z",
                "finished_utc": "2026-12-12T00:00:01Z",
                "duration_seconds": 1.0,
                "input_hashes": {},
                "output_hashes": {
                    "ssm_output.xml": "a" * 64,
                    "tripinfo.xml": "b" * 64,
                    "statistics.xml": "c" * 64,
                    "e3_output.xml": "d" * 64,
                },
                "software_versions": {
                    "python_version": "test",
                    "numpy_version": "test",
                    "os_version": "test",
                    "sumo_version_output": "test",
                },
            }
            for item in plan
        }
        rows = MODULE.build_manifest_rows(plan, statuses, output_root)
        self.assertEqual(len(rows), 2800)
        self.assertEqual(len({row["run_key"] for row in rows}), 2800)
        path = MODULE.write_manifest(plan, output_root)
        with path.open("r", newline="", encoding="utf-8") as handle:
            manifest_rows = list(csv.DictReader(handle))
        self.assertEqual(len(manifest_rows), 2800)
        self.assertEqual(len({row["run_key"] for row in manifest_rows}), 2800)

    def test_config_contains_required_fixed_settings(self) -> None:
        specification = next(
            item
            for item in MODULE.build_plan()
            if item.block == "det_matched" and item.scenario == "S0"
        )
        config = self.temp_dir / "config.sumocfg"
        config.write_text(
            MODULE.build_config_text(
                specification,
                "../../inputs/networks/test.net.xml",
                MODULE.config_relative_route_path(specification),
            ),
            encoding="utf-8",
        )
        violations = MODULE.audit_config_file(config, specification)
        self.assertEqual(violations, [])

    def test_configured_route_path_resolves_from_the_run_directory(self) -> None:
        """The configured route path must resolve to a real file.

        The v02 test wrote the configuration and audited it with the *same*
        route string, so the two agreed while the path was still unresolvable
        from the directory SUMO actually runs in.  SUMO is launched with the
        per-run directory as its working directory, so this test materializes
        a small output tree and resolves the configured path the way SUMO
        does, for every route kind.
        """
        output_root = self.temp_dir / "resolve_root"
        inputs_root = output_root / "inputs"
        (inputs_root / "networks").mkdir(parents=True, exist_ok=True)
        for filename in MODULE.NETWORK_FILES.values():
            (inputs_root / "networks" / filename).write_text("<net/>", encoding="utf-8")
        (inputs_root / "exclude_SSM_list.txt").write_text("", encoding="utf-8")
        (inputs_root / "routes.rou.xml").write_text("<routes/>", encoding="utf-8")

        plan = MODULE.build_plan()
        checks = (
            next(item for item in plan if item.block == "det_matched"),
            next(item for item in plan if item.block == "det_independent"),
            next(item for item in plan if item.block == "sto_matched"),
            next(item for item in plan if item.block == "sto_independent"),
            next(item for item in plan if item.block == "w99_sensitivity"),
        )
        for specification in checks:
            output_relative = MODULE.route_relative_path(specification)
            route_file = output_root / output_relative
            route_file.parent.mkdir(parents=True, exist_ok=True)
            route_file.write_text("<routes/>", encoding="utf-8")

            configured = MODULE.config_relative_route_path(specification)
            self.assertEqual(configured, f"../../{output_relative}")

            directory = MODULE.run_directory(output_root, specification)
            directory.mkdir(parents=True, exist_ok=True)
            resolved = (directory / configured).resolve()
            self.assertEqual(resolved, route_file.resolve())
            self.assertTrue(resolved.is_file(), configured)

    def test_generated_configuration_uses_the_resolvable_route_path(self) -> None:
        """``write_run_configuration`` must emit the run-relative route path."""
        output_root = self.temp_dir / "config_root"
        output_root.mkdir(parents=True, exist_ok=True)
        plan = MODULE.build_plan()
        for block in ("det_matched", "sto_matched", "sto_independent", "w99_sensitivity"):
            specification = next(item for item in plan if item.block == block)
            directory, config_path, _ = MODULE.write_run_configuration(
                output_root, specification
            )
            text = config_path.read_text(encoding="utf-8")
            self.assertIn(
                f'<route-files value="{MODULE.config_relative_route_path(specification)}"/>',
                text,
            )
            self.assertEqual(MODULE.audit_config_file(config_path, specification), [])
            self.assertEqual(directory, MODULE.run_directory(output_root, specification))

    def test_route_audit_completes_on_a_generated_route_set(self) -> None:
        """``audit_routes`` must run to completion over a generated route set.

        The v02 implementation crashed on this path: ``read_csv_index`` keys
        rows by tuples, and the stochastic-route loop called ``startswith`` on
        the tuple key.  The audit is exercised here against a reduced design so
        the check stays cheap.
        """
        output_root = self.temp_dir / "route_audit_root"
        output_root.mkdir(parents=True, exist_ok=True)
        source = self._write_minimal_route_source()

        # The full plan is captured before the design constants are reduced:
        # ``build_plan`` enforces the 2,800-run size, so it cannot be called
        # again once the replicate set has been narrowed.
        full_plan = MODULE.build_plan()

        original_replicates = MODULE.REPLICATES
        original_scenarios = MODULE.BENCHMARK_SCENARIOS
        original_matched = MODULE.EXPECTED_MATCHED_ROUTE_FILES
        original_independent = MODULE.EXPECTED_INDEPENDENT_ROUTE_FILES
        original_independent_scenarios = MODULE.EXPECTED_INDEPENDENT_SCENARIOS
        MODULE.REPLICATES = (1000, 1001)
        MODULE.BENCHMARK_SCENARIOS = ("S0", "S5")
        MODULE.EXPECTED_MATCHED_ROUTE_FILES = 2
        MODULE.EXPECTED_INDEPENDENT_ROUTE_FILES = 4
        MODULE.EXPECTED_INDEPENDENT_SCENARIOS = 2
        try:
            inputs_root = output_root / "inputs"
            (inputs_root / "networks").mkdir(parents=True, exist_ok=True)
            # Real supplied networks: route generation resolves the
            # ordinary-edge sequences from their connections, so placeholder
            # network files are no longer sufficient here.
            for scenario, network_path in self._benchmark_networks().items():
                destination = inputs_root / "networks" / MODULE.NETWORK_FILES[scenario]
                destination.write_bytes(network_path.read_bytes())
            (inputs_root / "exclude_SSM_list.txt").write_text("", encoding="utf-8")
            (inputs_root / "routes.rou.xml").write_bytes(source.read_bytes())

            MODULE.write_route_artifacts(inputs_root, output_root)
            specifications = tuple(
                item
                for item in full_plan
                if item.replicate in MODULE.REPLICATES
                and item.scenario in MODULE.BENCHMARK_SCENARIOS
            )
            audit = MODULE.audit_routes(
                specifications, output_root, inputs_root, require_routes=True
            )
            self.assertEqual(audit["status"], "PASS", audit)
            self.assertEqual(audit["violations"], [])
            self.assertEqual(audit["stochastic_route_file_count_checked"], 6)
            self.assertGreater(audit["arrival_vehicle_row_count"], 0)
        finally:
            MODULE.REPLICATES = original_replicates
            MODULE.BENCHMARK_SCENARIOS = original_scenarios
            MODULE.EXPECTED_MATCHED_ROUTE_FILES = original_matched
            MODULE.EXPECTED_INDEPENDENT_ROUTE_FILES = original_independent
            MODULE.EXPECTED_INDEPENDENT_SCENARIOS = original_independent_scenarios

    def test_resolved_route_edges_are_ordinary_and_identical_across_networks(self) -> None:
        """Flow routes are ordinary-edge sequences, identical in S0/S5/S6/S7.

        The pinned sequences are the ones SUMO 1.29.0 itself reported for
        the archived ``<flow from=... to=...>`` design (``--vehroute-output``
        with internal edges), with internal junction edges removed.  The
        endpoint-only form ``E0 E5`` is not traversable: E0 connects only
        to E1 in the supplied networks.
        """
        definition = MODULE.parse_archived_route_definition(self._write_minimal_route_source())
        resolved = self._route_edges(definition)
        self.assertEqual(resolved, EXPECTED_ROUTE_EDGES)
        _, _, connection_pairs = MODULE.network_edge_graph(
            self._benchmark_networks()["S0"]
        )
        for flow in definition.flows:
            sequence = resolved[flow.flow_id]
            self.assertEqual(sequence[0], flow.from_edge)
            self.assertEqual(sequence[-1], flow.to_edge)
            self.assertTrue(all(not edge.startswith(":") for edge in sequence))
            for source, target in zip(sequence, sequence[1:]):
                self.assertIn((source, target), connection_pairs)

    def test_generated_stochastic_file_uses_resolved_ordinary_edge_routes(self) -> None:
        import xml.etree.ElementTree as ET

        definition = MODULE.parse_archived_route_definition(self._write_minimal_route_source())
        route_edges = self._route_edges(definition)
        payload, _ = MODULE.generate_stochastic_arrivals(
            definition,
            replicate=1000,
            matched=True,
            scenario_index=0,
            route_edges=route_edges,
        )
        root = ET.fromstring(payload.decode("utf-8"))
        written = {
            element.get("id", "").removeprefix("route_"): tuple(
                (element.get("edges") or "").split()
            )
            for element in root.findall("route")
        }
        self.assertEqual(written, EXPECTED_ROUTE_EDGES)
        for sequence in written.values():
            self.assertTrue(all(not edge.startswith(":") for edge in sequence))

    def test_route_audit_rejects_endpoints_only_and_internal_edge_routes(self) -> None:
        """The audit must catch both historical failure forms.

        Endpoint-only routes (``E0 E5``) fail SUMO with "No connection
        between edge 'E0' and edge 'E5'"; routes naming internal junction
        edges are likewise rejected.  ``from``/``to`` is SUMO's routing
        job — the route file must list the connecting ordinary edges and
        nothing else.
        """
        import xml.etree.ElementTree as ET

        definition = MODULE.parse_archived_route_definition(self._write_minimal_route_source())
        route_edges = self._route_edges(definition)
        _, _, connection_pairs = MODULE.network_edge_graph(
            self._benchmark_networks()["S0"]
        )
        payload, _ = MODULE.generate_stochastic_arrivals(
            definition,
            replicate=1005,
            matched=True,
            scenario_index=0,
            route_edges=route_edges,
        )
        for broken_edges in ("E0 E5", "E0 :J2_2 E1 E2 E3 E4 E5"):
            root = ET.fromstring(payload.decode("utf-8"))
            for element in root.findall("route"):
                if element.get("id") == "route_flow_eb_through":
                    element.set("edges", broken_edges)
            path = self.temp_dir / "broken_route.rou.xml"
            path.write_bytes(
                ('<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n").encode("utf-8")
            )
            violations, _ = MODULE.audit_stochastic_route_file(
                path,
                definition,
                route_edges=route_edges,
                connection_pairs=connection_pairs,
            )
            self.assertTrue(violations, broken_edges)

    def test_generate_requires_explicit_route_edges(self) -> None:
        definition = MODULE.parse_archived_route_definition(self._write_minimal_route_source())
        with self.assertRaisesRegex(MODULE.PipelineError, "ordinary-edge routes are required"):
            MODULE.generate_stochastic_arrivals(
                definition, replicate=1000, matched=True, scenario_index=0
            )

    def _benchmark_networks(self) -> dict[str, Path]:
        networks = {
            scenario: INPUTS_V01 / "networks" / filename
            for scenario, filename in MODULE.NETWORK_FILES.items()
        }
        for scenario, path in networks.items():
            self.assertTrue(path.is_file(), f"supplied network missing for {scenario}: {path}")
        return networks

    def _route_edges(self, definition) -> dict[str, tuple[str, ...]]:
        return MODULE.resolve_all_flow_route_edges(definition, self._benchmark_networks())

    def _write_minimal_route_source(self) -> Path:
        path = self.temp_dir / "routes.rou.xml"
        if path.exists():
            return path
        flow_specs = (
            ("flow_eb_through", "E0", "E5", 600),
            ("flow_eb_right", "E0", "-E7", 120),
            ("flow_eb_left", "E0", "E10", 120),
            ("flow_wb_through", "-E5", "-E0", 600),
            ("flow_wb_right", "-E5", "E10", 120),
            ("flow_wb_left", "-E5", "-E7", 120),
            ("flow_nb_through", "E7", "E10", 100),
            ("flow_nb_right", "E7", "E5", 20),
            ("flow_nb_left", "E7", "-E0", 20),
            ("flow_sb_through", "-E10", "-E7", 100),
            ("flow_sb_right", "-E10", "-E0", 20),
            ("flow_sb_left", "-E10", "E5", 20),
        )
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"',
            '        xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
            '    <vType id="car" vClass="passenger" length="5.00" width="1.80"',
            '           impatience="0.50" collisionMinGapFactor="0.50"',
            '           carFollowModel="W99" minGap="2.00" cc1="1.99" cc2="7.86"',
            '           cc3="-7.11" cc4="-0.35" cc5="0.35" cc6="11.44"',
            '           cc7="0.25" cc8="3.50" cc9="1.50"',
            '           lcSpeedGainLookahead="2.00" lcAssertive="1.10"/>',
        ]
        for flow_id, origin, destination, rate in flow_specs:
            lines.append(
                f'    <flow id="{flow_id}" type="car" begin="0" end="5400" '
                f'from="{origin}" to="{destination}" vehsPerHour="{rate}" '
                'departLane="best_prob" departPos="last" departSpeed="max" '
                'insertionChecks="none"/>'
            )
        lines.append("</routes>")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main(verbosity=2)
