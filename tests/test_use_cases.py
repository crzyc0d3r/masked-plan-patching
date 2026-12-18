"""Comprehensive unit, invariant, isolation, validation, regression, and benchmark tests."""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

from planpatch.repair import repair
from planpatch.segments import parse
from planpatch.simulator import Event, Ride, State, World, replay

from benchmarks.bench_use_cases import run_benchmarks
import benchmarks
from use_cases import (
    build_default_contingency_suite,
    build_default_corridors,
    build_default_incidents,
    build_scaled_contingency_workload,
    evaluate_contingency_shock,
    execute_contingency_shocks,
    execute_corridors,
    execute_dispatch_incidents,
    full_plan_replan_baseline,
    greedy_per_span_baseline,
    list_use_cases,
    prepare_contingency_shocks,
    prepare_corridors,
    prepare_dispatch_incidents,
    run_all_use_cases,
    run_contingency_audit,
    run_corridor_repatching,
    run_dispatch_recovery,
)
from use_cases._common import (
    coerce_world,
    defensive_copy,
    parse_world_from_mapping,
    require_float,
    require_identifier,
    require_int,
    require_unique_strings,
    verify_protected_bytes_preserved,
)
from use_cases.cold_chain_corridor_repatching import CorridorCase, _greedy_fill_single_prefix_span
from use_cases.contingency_scope_audit import ContingencyShock, _find_escalated_subgoals
from use_cases.field_service_dispatch_recovery import DispatchIncident

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


class FieldServiceDispatchRecoveryTests(unittest.TestCase):
    def test_end_to_end_dispatch_recovery_invariants_and_baseline_differentiation(self):
        out = run_dispatch_recovery(seed=42, budget=5000, limit=60, include_baseline=True)
        self.assertEqual(out["slug"], "field_service_dispatch_recovery")
        m = out["metrics"]
        self.assertEqual(m["incidents_total"], 4)
        self.assertEqual(m["repaired_count"], 3)
        self.assertEqual(m["abstained_count"], 1)
        self.assertEqual(m["via_intents_cleared"], 2)
        self.assertEqual(m["protected_bytes_preserved_rate"], 1.0)
        self.assertAlmostEqual(m["mean_completed_preserved_repaired"], 0.6667, places=4)
        self.assertEqual(m["baseline_mean_completed_preserved_repaired"], 0.0)
        self.assertEqual(m["baseline_protected_bytes_preserved_rate_repaired"], 0.0)
        self.assertGreater(m["baseline_mean_changed_tokens_repaired"], m["mean_changed_tokens_repaired"])
        self.assertGreater(m["token_churn_reduction_pct"], 70.0)
        self.assertLess(m["total_expanded_states"], m["baseline_total_expanded_states"])

        by_id = {row["incident_id"]: row for row in out["result"]["incidents"]}

        delayed = by_id["delayed_express_sla"]
        self.assertEqual(delayed["initial_status"], "missed_window")
        self.assertEqual(delayed["first_failure"], "east_sla")
        self.assertEqual(delayed["status"], "repaired")
        self.assertEqual(delayed["selected_spans"], ["midday_transfer.intent", "east_leg"])
        self.assertEqual(delayed["cleared_intents"], ["midday_transfer.intent"])
        self.assertEqual(delayed["metadata"]["region"], "east-grid")
        # Independently verify in the reparsed plan bytes that stale via hint is actually cleared to "".
        delayed_reparsed = parse(delayed["repaired_plan"].encode("utf-8"))
        self.assertEqual(delayed_reparsed.nodes["midday_transfer"].intent, "")
        self.assertNotIn("via direct_east", delayed["repaired_plan"])
        self.assertEqual(
            delayed["repaired_actions"],
            [
                "ride:depot_north",
                "attend:north_pm",
                "ride:north_to_hub",
                "ride:hub_to_east",
                "attend:east_repair",
                "ride:east_to_south",
                "attend:south_calib",
            ],
        )
        self.assertTrue(delayed["protected_bytes_preserved"])
        self.assertEqual(delayed["baseline"]["status"], "repaired")
        self.assertFalse(delayed["baseline"]["protected_bytes_preserved"])
        self.assertGreater(delayed["baseline"]["changed_tokens"], delayed["changed_tokens"])

        wrong = by_id["misrouted_shuttle_depot"]
        self.assertEqual(wrong["initial_status"], "wrong_station")
        self.assertEqual(wrong["first_failure"], "final_hop")
        self.assertEqual(wrong["status"], "repaired")
        self.assertEqual(wrong["selected_spans"], ["hub_transfer.intent", "transfer_leg"])
        self.assertEqual(wrong["cleared_intents"], ["hub_transfer.intent"])
        wrong_reparsed = parse(wrong["repaired_plan"].encode("utf-8"))
        self.assertEqual(wrong_reparsed.nodes["hub_transfer"].intent, "")
        self.assertNotIn("via west_detour", wrong["repaired_plan"])
        self.assertIn("ride:north_hub_fast", wrong["repaired_actions"])
        self.assertTrue(wrong["protected_bytes_preserved"])

        stale = by_id["stale_buffer_wait"]
        self.assertEqual(stale["initial_status"], "missed_departure")
        self.assertEqual(stale["first_failure"], "express_link")
        self.assertEqual(stale["status"], "repaired")
        self.assertEqual(stale["selected_spans"], ["staging_hold"])
        self.assertEqual(stale["cleared_intents"], [])
        self.assertNotIn("staging_hold", stale["repaired_steps"])
        self.assertTrue(stale["protected_bytes_preserved"])

        locked = by_id["fixed_vip_lockout"]
        self.assertEqual(locked["status"], "abstained")
        self.assertEqual(locked["selected_spans"], [])
        self.assertEqual(locked["expanded_states"], 0)
        self.assertEqual(locked["changed_tokens"], 0)
        self.assertTrue(locked["rollback_exact"])
        self.assertEqual(locked["baseline"]["status"], "abstained")

    def test_full_plan_replan_baseline_produces_valid_replaying_plan_without_preserving_fixed_bytes(self):
        incidents = build_default_incidents(seed=42)
        delayed = incidents[0]
        world = coerce_world(delayed["world"])
        base = full_plan_replan_baseline(delayed["plan_bytes"], world, budget=5000, limit=60)
        self.assertEqual(base["status"], "repaired")
        rebuilt = parse(base["plan"].encode("utf-8"))
        trace = replay(rebuilt, world, limit=60)
        self.assertEqual(trace.status, "goal")
        self.assertEqual(base["completed_preserved"], 0.0)
        self.assertFalse(base["protected_bytes_preserved"])
        self.assertGreater(base["changed_tokens"], 400)

    def test_full_plan_replan_baseline_avoids_goal_id_collision_with_regen_1(self):
        raw = (
            b"goal regen_1 ev {\n"
            b'  step hop ride late_r intent "delayed direct shuttle to target site"\n'
            b"  fixed step meet attend ev\n"
            b"}\n"
        )
        world = World(
            State("A", 480),
            (
                Ride("late_r", "A", "B", 485, 560),
                Ride("fast_r", "A", "B", 485, 520),
            ),
            (Event("ev", "B", 530, 540),),
        )
        base = full_plan_replan_baseline(raw, world, budget=1000, limit=30)
        self.assertEqual(base["status"], "repaired")
        rebuilt = parse(base["plan"].encode("utf-8"))
        self.assertEqual(replay(rebuilt, world, limit=30).status, "goal")
        self.assertIn("regen_1_s", rebuilt.nodes)

        out = run_dispatch_recovery(
            [
                {
                    "incident_id": "collision_case",
                    "description": "Goal named regen_1 must not collide with regenerated step IDs.",
                    "plan_bytes": raw,
                    "world": world,
                }
            ],
            include_baseline=True,
        )
        self.assertEqual(out["result"]["incidents"][0]["baseline"]["status"], "repaired")

    def test_tight_budget_dispatch_metrics_use_paired_denominators_and_none_when_baseline_zero(self):
        # At budget=45, masked repairs all 3 incidents (41/20/6 states) while baseline (68/46/24)
        # only repairs stale_buffer_wait (1/3).
        tight = run_dispatch_recovery(seed=42, budget=45, limit=60, include_baseline=True)
        tm = tight["metrics"]
        self.assertEqual(tm["repaired_count"], 3)
        self.assertEqual(tm["baseline_repaired_count"], 1)
        by_id = {row["incident_id"]: row for row in tight["result"]["incidents"]}
        stale = by_id["stale_buffer_wait"]
        expected_pct = round(100.0 * (1.0 - stale["changed_tokens"] / stale["baseline"]["changed_tokens"]), 2)
        self.assertEqual(tm["token_churn_reduction_pct"], expected_pct)
        self.assertGreater(tm["token_churn_reduction_pct"], 0.0)

        # At budget=10, masked repairs 1 incident while baseline repairs 0; baseline_*_repaired must be None (not 1.0).
        tiny = run_dispatch_recovery(seed=42, budget=10, limit=60, include_baseline=True)
        m0 = tiny["metrics"]
        self.assertEqual(m0["baseline_repaired_count"], 0)
        self.assertIsNone(m0["baseline_mean_changed_tokens_repaired"])
        self.assertIsNone(m0["baseline_mean_completed_preserved_repaired"])
        self.assertIsNone(m0["baseline_protected_bytes_preserved_rate_repaired"])
        self.assertEqual(m0["token_churn_reduction_pct"], 0.0)

    def test_asymmetric_baseline_only_and_zero_repair_aggregate_metrics(self):
        # 1. Zero-budget run: neither masked nor baseline repairs anything -> all *_repaired means/rates are None.
        zero = run_dispatch_recovery(seed=42, budget=0, limit=60, include_baseline=True)
        zm = zero["metrics"]
        self.assertEqual(zm["repaired_count"], 0)
        self.assertEqual(zm["baseline_repaired_count"], 0)
        self.assertIsNone(zm["mean_changed_tokens_repaired"])
        self.assertIsNone(zm["mean_completed_preserved_repaired"])
        self.assertIsNone(zm["baseline_mean_changed_tokens_repaired"])
        self.assertIsNone(zm["baseline_mean_completed_preserved_repaired"])
        self.assertIsNone(zm["baseline_protected_bytes_preserved_rate_repaired"])
        self.assertEqual(zm["token_churn_reduction_pct"], 0.0)

        # 2. Terse-step incident: step-level masked repair hits 2|R| capacity (infeasible) while full replan succeeds.
        terse_plan = (
            b"goal field_day clinic_alpha {\n"
            b"  step hop_a ride r_direct\n"
            b'  fixed step visit_alpha attend clinic_alpha expect "clinic_alpha:ClinicAlpha@09:00"\n'
            b"}\n"
        )
        world = World(
            State("Depot", 480),
            (
                Ride("r_direct", "Depot", "ClinicAlpha", 480, 560),
                Ride("r_hop1", "Depot", "RelayA", 480, 505),
                Ride("r_hop2", "RelayA", "ClinicAlpha", 510, 530),
            ),
            (Event("clinic_alpha", "ClinicAlpha", 540, 550),),
        )
        asym = run_dispatch_recovery(
            [
                {
                    "incident_id": "terse_step_capacity_infeasible",
                    "description": "Two-hop repair overflows terse step 2|R| capacity while full replan succeeds.",
                    "plan_bytes": terse_plan,
                    "world": world,
                }
            ],
            budget=5000,
            limit=60,
            include_baseline=True,
        )
        am = asym["metrics"]
        row = asym["result"]["incidents"][0]
        self.assertEqual(row["status"], "infeasible")
        self.assertEqual(row["baseline"]["status"], "repaired")
        self.assertEqual(am["repaired_count"], 0)
        self.assertEqual(am["baseline_repaired_count"], 1)
        self.assertIsNone(am["mean_changed_tokens_repaired"])
        self.assertIsNone(am["mean_completed_preserved_repaired"])
        self.assertEqual(am["baseline_mean_changed_tokens_repaired"], float(row["baseline"]["changed_tokens"]))
        self.assertGreater(am["baseline_mean_changed_tokens_repaired"], 0.0)
        self.assertEqual(am["baseline_mean_completed_preserved_repaired"], 0.0)
        self.assertEqual(am["baseline_protected_bytes_preserved_rate_repaired"], 0.0)
        self.assertEqual(am["token_churn_reduction_pct"], 0.0)


class ColdChainCorridorRepatchingTests(unittest.TestCase):
    def test_joint_repair_beats_greedy_baseline_and_preserves_utf8_and_crlf(self):
        out = run_corridor_repatching(seed=42, budget=5000, limit=60, include_baseline=True)
        self.assertEqual(out["slug"], "cold_chain_corridor_repatching")
        m = out["metrics"]
        self.assertEqual(m["corridors_total"], 3)
        self.assertEqual(m["joint_success_count"], 3)
        self.assertEqual(m["joint_success_rate"], 1.0)
        self.assertEqual(m["greedy_success_count"], 1)
        self.assertAlmostEqual(m["greedy_success_rate"], 0.3333, places=4)
        self.assertAlmostEqual(m["joint_advantage_rate"], 0.6667, places=4)
        self.assertEqual(m["joint_strictly_better_count"], 3)
        self.assertEqual(m["intervening_bytes_preserved_rate"], 1.0)
        self.assertEqual(m["protected_bytes_preserved_rate"], 1.0)
        self.assertEqual(m["crlf_preserved_rate"], 1.0)
        self.assertEqual(
            m["greedy_total_expanded_states"],
            sum(row["baseline"]["expanded_states"] for row in out["result"]["corridors"]),
        )
        self.assertEqual(m["greedy_total_expanded_states"], 54)

        by_id = {row["corridor_id"]: row for row in out["result"]["corridors"]}

        alpine = by_id["alpine_biologics_corridor"]
        self.assertEqual(alpine["normalized_spans"], ["leg_out", "leg_in"])
        self.assertEqual(alpine["status"], "repaired")
        self.assertEqual(
            alpine["repaired_actions"],
            [
                "ride:cold_corridor",
                "wait:540",
                "ride:cold_hop_1",
                "ride:cold_hop_2",
                "attend:lab_handoff",
            ],
        )
        self.assertTrue(alpine["intervening_markers_preserved"])
        self.assertTrue(alpine["crlf_preserved"])
        self.assertEqual(alpine["baseline"]["status"], "infeasible")
        self.assertTrue(alpine["baseline"]["joint_strictly_better"])

        cryo = by_id["dual_checkpoint_cryo_chain"]
        self.assertEqual(cryo["normalized_spans"], ["leg_1", "leg_2", "leg_3"])
        self.assertEqual(cryo["status"], "repaired")
        self.assertEqual(
            cryo["repaired_actions"],
            [
                "ride:via_beta",
                "wait:510",
                "ride:beta_to_delta",
                "wait:600",
                "ride:delta_express",
                "attend:cryo_lab",
            ],
        )
        self.assertTrue(cryo["intervening_markers_preserved"])
        self.assertEqual(cryo["baseline"]["status"], "infeasible")

        plasma = by_id["regional_plasma_relay"]
        self.assertEqual(plasma["status"], "repaired")
        self.assertEqual(plasma["inserted_actions"], 2)
        self.assertEqual(plasma["final_ride_arrival"], 580)
        self.assertEqual(plasma["baseline"]["status"], "repaired")
        self.assertEqual(plasma["baseline"]["inserted_actions"], 3)
        self.assertEqual(plasma["baseline"]["final_ride_arrival"], 598)
        self.assertTrue(plasma["baseline"]["joint_strictly_better"])

    def test_greedy_baseline_direct_plan_is_valid_on_non_dead_end_corridor(self):
        corridors = build_default_corridors(seed=42)
        plasma = corridors[2]
        world = coerce_world(plasma["world"])
        base = greedy_per_span_baseline(
            plasma["plan_bytes"],
            world,
            plasma["selected_spans"],
            budget=5000,
            limit=60,
        )
        self.assertEqual(base["status"], "repaired")
        self.assertEqual(base["inserted_actions"], 3)
        self.assertEqual(base["final_ride_arrival"], 598)
        trace = replay(parse(base["plan"].encode("utf-8")), world, limit=60)
        self.assertEqual(trace.status, "goal")

        # Independently verify two-pass expanded-state accounting: prefix_expanded + final_expanded.
        patched, p_status, prefix_exp, _ = _greedy_fill_single_prefix_span(
            plasma["plan_bytes"], world, "leg_first", "leg_second", budget=5000, limit=60
        )
        self.assertEqual(p_status, "repaired")
        assert patched is not None
        final_res = repair(patched, world, ["leg_second"], budget=5000 - prefix_exp, limit=60)
        self.assertEqual(final_res.status, "repaired")
        self.assertGreater(prefix_exp, 0)
        self.assertEqual(base["expanded_states"], prefix_exp + final_res.expanded)
        self.assertGreater(base["expanded_states"], final_res.expanded)

    def test_single_span_and_nested_collapsed_corridors_report_equal_actions_and_not_strictly_better(self):
        raw = (
            b"goal deliver drop_a {\n"
            b'  step untouched_pre wait 08:05 intent "unselected non-fixed staging step"\n'
            b'  subgoal transit intent "editable wrapper" {\n'
            b'    step leg_only ride late_r intent "delayed transit shuttle to hub"\n'
            b"  }\n"
            b"  fixed step hold wait 08:50\n"
            b"  fixed step drop attend drop_a\n"
            b"}\n"
        )
        world = World(
            State("A", 480),
            (
                Ride("late_r", "A", "B", 485, 560),
                Ride("fast_r", "A", "B", 485, 520),
            ),
            (Event("drop_a", "B", 535, 550),),
        )
        for spans in (["leg_only"], ["transit", "leg_only"]):
            with self.subTest(spans=spans):
                out = run_corridor_repatching(
                    [
                        {
                            "corridor_id": "single_corridor",
                            "description": "Single-span parity check.",
                            "plan_bytes": raw,
                            "world": world,
                            "selected_spans": spans,
                        }
                    ],
                    include_baseline=True,
                )
                row = out["result"]["corridors"][0]
                self.assertEqual(row["status"], "repaired")
                self.assertEqual(row["baseline"]["status"], "repaired")
                self.assertEqual(row["inserted_actions"], 1)
                self.assertEqual(row["baseline"]["inserted_actions"], 1)
                self.assertFalse(row["baseline"]["joint_strictly_better"])

    def test_selected_spans_with_leading_and_trailing_intent_fields_never_crash_baseline(self):
        corridors = build_default_corridors(seed=42)
        plasma = copy.deepcopy(corridors[2])
        for extra_spans in (
            ["inbound.intent", "leg_first", "leg_second"],
            ["leg_first", "leg_second", "outbound.intent"],
            ["inbound.intent", "leg_first", "outbound.intent", "leg_second"],
        ):
            with self.subTest(selected_spans=extra_spans):
                case = copy.deepcopy(plasma)
                case["selected_spans"] = extra_spans
                out = run_corridor_repatching([case], include_baseline=True)
                row = out["result"]["corridors"][0]
                self.assertEqual(row["status"], "repaired")
                self.assertEqual(row["baseline"]["status"], "repaired")
                self.assertEqual(row["inserted_actions"], 2)
                self.assertEqual(row["baseline"]["inserted_actions"], 3)
                reparsed = parse(row["repaired_plan"].encode("utf-8"))
                for key in extra_spans:
                    if key.endswith(".intent"):
                        node_name = key[: -len(".intent")]
                        self.assertEqual(reparsed.nodes[node_name].intent, "")

                # Directly verify greedy_per_span_baseline also clears every selected .intent in its normal branch.
                base_direct = greedy_per_span_baseline(
                    case["plan_bytes"],
                    coerce_world(case["world"]),
                    extra_spans,
                    budget=5000,
                    limit=60,
                )
                self.assertEqual(base_direct["status"], "repaired")
                base_reparsed = parse(base_direct["plan"].encode("utf-8"))
                for key in extra_spans:
                    if key.endswith(".intent"):
                        node_name = key[: -len(".intent")]
                        self.assertEqual(base_reparsed.nodes[node_name].intent, "")

    def test_joint_strictly_better_on_equal_inserted_actions_earlier_arrival(self):
        # Greedy chooses locally earlier A->X (arrives 08:15) -> X->C (arrives 09:50) = 2 actions.
        # Joint chooses A->Y (arrives 08:30) -> Y->C (arrives 09:20) = 2 actions, 30 min earlier.
        raw_tie = (
            b"goal deliver done {\n"
            b'  step leg1 ride broken_1 intent "initial transit leg to transfer hub"\n'
            b"  fixed step hold wait 09:00\n"
            b'  step leg2 ride broken_2 intent "final transfer leg to destination"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        world_tie = World(
            State("A", 480),
            (
                Ride("broken_1", "A", "Dead", 480, 550),
                Ride("fast_to_x", "A", "X", 480, 495),
                Ride("x_to_c_late", "X", "C", 545, 590),
                Ride("slower_to_y", "A", "Y", 485, 510),
                Ride("y_to_c_early", "Y", "C", 545, 560),
            ),
            (Event("done", "C", 595, 610),),
        )
        out = run_corridor_repatching(
            [
                {
                    "corridor_id": "equal_actions_earlier_arrival",
                    "description": "Joint and greedy both insert 2 actions, but joint arrives 30 minutes earlier.",
                    "plan_bytes": raw_tie,
                    "world": world_tie,
                    "selected_spans": ["leg1", "leg2"],
                }
            ],
            include_baseline=True,
        )
        row = out["result"]["corridors"][0]
        self.assertEqual(row["status"], "repaired")
        self.assertEqual(row["baseline"]["status"], "repaired")
        self.assertEqual(row["inserted_actions"], 2)
        self.assertEqual(row["baseline"]["inserted_actions"], 2)
        self.assertEqual(row["final_ride_arrival"], 560)
        self.assertEqual(row["baseline"]["final_ride_arrival"], 590)
        self.assertTrue(row["baseline"]["joint_strictly_better"])
        self.assertEqual(out["metrics"]["joint_strictly_better_count"], 1)

    def test_greedy_baseline_honors_intervening_expect_and_short_circuits_already_valid_at_budget_zero(self):
        # 1. Intervening fixed step with expect clause requires station B (not locally-earlier X).
        raw_expect = (
            b"goal deliver done {\n"
            b'  step leg1 ride broken_1 intent "initial transit leg to transfer station"\n'
            b'  fixed step check wait 09:00 expect "B@09:00"\n'
            b'  step leg2 ride broken_2 intent "final transfer leg to destination lab"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        world_expect = World(
            State("A", 480),
            (
                Ride("broken_1", "A", "Dead", 480, 550),
                Ride("early_wrong", "A", "X", 480, 495),
                Ride("to_b", "A", "B", 485, 515),
                Ride("b_to_c", "B", "C", 545, 575),
            ),
            (Event("done", "C", 580, 600),),
        )
        base = greedy_per_span_baseline(raw_expect, world_expect, ["leg1", "leg2"], budget=500, limit=30)
        self.assertEqual(base["status"], "repaired")
        self.assertEqual(replay(parse(base["plan"].encode("utf-8")), world_expect, limit=30).status, "goal")

        # 2. Already-valid 2-span plan at budget=0 short-circuits to already_valid with 0 expansions.
        raw_valid = (
            b"goal deliver done {\n"
            b'  step leg1 ride to_b intent "first valid leg"\n'
            b"  fixed step check wait 09:00\n"
            b'  step leg2 ride b_to_c intent "second valid leg"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        valid_base = greedy_per_span_baseline(raw_valid, world_expect, ["leg1", "leg2"], budget=0, limit=30)
        self.assertEqual(valid_base["status"], "already_valid")
        self.assertEqual(valid_base["expanded_states"], 0)

    def test_greedy_baseline_preserves_upstream_repairs_when_final_span_already_valid_and_clears_intents(self):
        # 2-span corridor where fixing leg1 already makes leg2 + goal valid (with .intent selection).
        raw_2span = (
            b"goal deliver done {\n"
            b'  subgoal s1 intent "old outbound hint" {\n'
            b'    step leg1 ride late_1 intent "delayed first leg toward B"\n'
            b"  }\n"
            b"  fixed step hold wait 09:00\n"
            b'  step leg2 ride b_to_c intent "already working second leg to C"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        world_2span = World(
            State("A", 480),
            (
                Ride("late_1", "A", "B", 480, 550),
                Ride("good_1", "A", "B", 485, 515),
                Ride("b_to_c", "B", "C", 545, 575),
            ),
            (Event("done", "C", 580, 600),),
        )
        base = greedy_per_span_baseline(
            raw_2span, world_2span, ["s1.intent", "leg1", "leg2"], budget=500, limit=30
        )
        self.assertEqual(base["status"], "repaired")
        self.assertEqual(base["inserted_actions"], 2)
        self.assertEqual(base["final_ride_arrival"], 575)
        reparsed = parse(base["plan"].encode("utf-8"))
        self.assertEqual(reparsed.nodes["s1"].intent, "")
        self.assertEqual(replay(reparsed, world_2span, limit=30).status, "goal")

        out = run_corridor_repatching(
            [
                {
                    "corridor_id": "upstream_resolves_2span",
                    "description": "Fixing upstream span resolves full 2-span corridor.",
                    "plan_bytes": raw_2span,
                    "world": world_2span,
                    "selected_spans": ["s1.intent", "leg1", "leg2"],
                }
            ],
            include_baseline=True,
        )
        row = out["result"]["corridors"][0]
        self.assertEqual(row["status"], "repaired")
        self.assertEqual(row["baseline"]["status"], "repaired")
        self.assertEqual(row["inserted_actions"], row["baseline"]["inserted_actions"])
        self.assertFalse(row["baseline"]["joint_strictly_better"])

        # 3-span corridor where fixing leg1 and leg2 already makes leg3 + goal valid.
        raw_3span = (
            b"goal deliver done {\n"
            b'  step leg1 ride late_1 intent "delayed first leg toward B"\n'
            b"  fixed step hold1 wait 09:00\n"
            b'  step leg2 ride late_2 intent "delayed second leg toward C"\n'
            b"  fixed step hold2 wait 10:00\n"
            b'  step leg3 ride c_to_d intent "already valid third leg to D"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        world_3span = World(
            State("A", 480),
            (
                Ride("late_1", "A", "B", 480, 550),
                Ride("good_1", "A", "B", 485, 515),
                Ride("late_2", "B", "C", 545, 620),
                Ride("good_2", "B", "C", 545, 575),
                Ride("c_to_d", "C", "D", 605, 635),
            ),
            (Event("done", "D", 640, 660),),
        )
        base3 = greedy_per_span_baseline(raw_3span, world_3span, ["leg1", "leg2", "leg3"], budget=500, limit=30)
        self.assertEqual(base3["status"], "repaired")
        self.assertEqual(base3["inserted_actions"], 3)
        self.assertEqual(replay(parse(base3["plan"].encode("utf-8")), world_3span, limit=30).status, "goal")

    def test_greedy_baseline_nested_subgoal_ride_unselected_ride_count_and_exact_budget_infeasible(self):
        # 1. Nested 2-level subgoal outer_1 -> inner_1 -> step leg1 ride broken_1 PLUS an unselected fixed ride.
        raw_nested = (
            b"goal deliver done {\n"
            b'  fixed step pre_feeder ride feeder_0 expect "A@08:00"\n'
            b'  subgoal outer_1 intent "outer editable block" {\n'
            b'    subgoal inner_1 intent "inner editable block" {\n'
            b'      step leg1 ride broken_1 intent "broken ride inside nested subgoal"\n'
            b"    }\n"
            b"  }\n"
            b"  fixed step hold wait 09:00\n"
            b'  step leg2 ride broken_2 intent "broken final ride to C"\n'
            b"  fixed step finish attend done\n"
            b"}\n"
        )
        world_nested = World(
            State("Start", 460),
            (
                Ride("feeder_0", "Start", "A", 465, 480),
                Ride("broken_1", "A", "Dead", 480, 550),
                Ride("good_1", "A", "B", 485, 515),
                Ride("good_2", "B", "C", 545, 575),
            ),
            (Event("done", "C", 580, 600),),
        )
        out = run_corridor_repatching(
            [
                {
                    "corridor_id": "nested_with_unselected_ride",
                    "description": "Nested subgoal ride detection and unselected ride exclusion.",
                    "plan_bytes": raw_nested,
                    "world": world_nested,
                    "selected_spans": ["outer_1", "leg2"],
                }
            ],
            include_baseline=True,
        )
        row = out["result"]["corridors"][0]
        self.assertEqual(row["status"], "repaired")
        self.assertEqual(row["baseline"]["status"], "repaired")
        # 3 total rides execute (feeder_0 + good_1 + good_2), but feeder_0 is unselected so inserted_actions == 2.
        self.assertEqual(row["inserted_actions"], 2)
        self.assertEqual(row["baseline"]["inserted_actions"], 2)
        self.assertFalse(row["baseline"]["joint_strictly_better"])

        # 2. Exact-budget frontier exhaustion must stay "infeasible", not "budget_exhausted".
        world_infeasible = World(
            State("Start", 460),
            (
                Ride("feeder_0", "Start", "A", 465, 480),
                Ride("broken_1", "A", "Dead", 480, 550),
            ),
            (Event("done", "C", 580, 600),),
        )
        full_inf = greedy_per_span_baseline(raw_nested, world_infeasible, ["outer_1", "leg2"], budget=500, limit=30)
        self.assertEqual(full_inf["status"], "infeasible")
        exact_budget = full_inf["expanded_states"]
        self.assertGreater(exact_budget, 0)
        exact_inf = greedy_per_span_baseline(
            raw_nested, world_infeasible, ["outer_1", "leg2"], budget=exact_budget, limit=30
        )
        self.assertEqual(exact_inf["status"], "infeasible")
        self.assertEqual(exact_inf["expanded_states"], exact_budget)

    def test_greedy_baseline_enforces_cumulative_budget_across_multi_span_passes(self):
        # regional_plasma_relay uses 5 states in pass 1 and 15 states in pass 2 (20 total).
        # With budget=16, pass 1 succeeds (5 states) and pass 2 must cap at rem_budget=11 (16 total).
        plasma = build_default_corridors(seed=42)[2]
        world = coerce_world(plasma["world"])
        capped = greedy_per_span_baseline(
            plasma["plan_bytes"],
            world,
            plasma["selected_spans"],
            budget=16,
            limit=60,
        )
        self.assertEqual(capped["status"], "budget_exhausted")
        self.assertEqual(capped["expanded_states"], 16)
        self.assertLessEqual(capped["expanded_states"], 16)

        exact = greedy_per_span_baseline(
            plasma["plan_bytes"],
            world,
            plasma["selected_spans"],
            budget=20,
            limit=60,
        )
        self.assertEqual(exact["status"], "repaired")
        self.assertEqual(exact["expanded_states"], 20)


class ContingencyScopeAuditTests(unittest.TestCase):
    def test_adaptive_scope_escalation_and_atomic_rollback_audit(self):
        out = run_contingency_audit(seed=42, budget=5000, limit=60, include_baseline=True)
        self.assertEqual(out["slug"], "contingency_scope_audit")
        m = out["metrics"]
        self.assertEqual(m["shocks_total"], 7)
        self.assertEqual(m["already_valid_count"], 1)
        self.assertEqual(m["broken_shocks_total"], 6)
        self.assertEqual(m["adaptive_repaired_count"], 3)
        self.assertEqual(m["step_only_repaired_count"], 1)
        self.assertEqual(m["escalated_recoveries"], 2)
        self.assertEqual(m["escalation_gain_count"], 2)
        self.assertEqual(m["rollback_checked_count"], 3)
        self.assertEqual(m["rollback_integrity_rate"], 1.0)
        self.assertEqual(m["protected_bytes_preserved_rate"], 1.0)
        # Exact broken-shock denominators: 3/6 = 0.5 adaptive vs 1/6 = 0.1667 step-only (excluding nominal shock).
        self.assertAlmostEqual(m["adaptive_recovery_rate"], 0.5, places=4)
        self.assertAlmostEqual(m["step_only_recovery_rate"], 0.1667, places=4)
        self.assertGreater(m["adaptive_recovery_rate"], m["step_only_recovery_rate"])

        # All-nominal suite (broken_shocks_total == 0) reports 1.0 for both recovery rates.
        nominal_only = run_contingency_audit([build_default_contingency_suite(seed=42)[0]], include_baseline=True)
        self.assertEqual(nominal_only["metrics"]["broken_shocks_total"], 0)
        self.assertEqual(nominal_only["metrics"]["adaptive_recovery_rate"], 1.0)
        self.assertEqual(nominal_only["metrics"]["step_only_recovery_rate"], 1.0)

        by_id = {row["shock_id"]: row for row in out["result"]["shocks"]}
        self.assertEqual(by_id["nominal_already_valid"]["resolution_mode"], "already_valid")
        self.assertEqual(by_id["nominal_already_valid"]["expanded_states"], 0)

        self.assertEqual(by_id["morning_delay_step_fit"]["resolution_mode"], "step_scope")
        self.assertEqual(by_id["morning_delay_step_fit"]["baseline_step_only"]["status"], "repaired")

        m_esc = by_id["morning_bridge_outage_escalate"]
        self.assertEqual(m_esc["step_scope_status"], "infeasible")
        self.assertEqual(m_esc["resolution_mode"], "subgoal_escalated")
        self.assertEqual(m_esc["selected_spans"], ["leg_alpha"])
        self.assertEqual(m_esc["baseline_step_only"]["status"], "infeasible")
        self.assertGreater(m_esc["expanded_states"], m_esc["baseline_step_only"]["expanded_states"])
        self.assertTrue(m_esc["goal_reached"])

        a_esc = by_id["afternoon_corridor_outage_escalate"]
        self.assertEqual(a_esc["step_scope_status"], "infeasible")
        self.assertEqual(a_esc["resolution_mode"], "subgoal_escalated")
        self.assertEqual(a_esc["selected_spans"], ["leg_beta"])
        self.assertAlmostEqual(a_esc["completed_preserved"], 0.6667, places=4)
        self.assertEqual(a_esc["baseline_step_only"]["status"], "infeasible")
        self.assertGreater(a_esc["expanded_states"], a_esc["baseline_step_only"]["expanded_states"])
        self.assertGreater(m["total_expanded_states"], m["baseline_total_expanded_states"])

        for sid, expected_status in (
            ("total_beta_closure_rollback", "infeasible"),
            ("fixed_leg_shock_abstention", "abstained"),
            ("tight_budget_cutoff_rollback", "budget_exhausted"),
        ):
            row = by_id[sid]
            self.assertEqual(row["status"], expected_status)
            self.assertTrue(row["rollback_required"])
            self.assertTrue(row["rollback_exact"])
            self.assertTrue(row["rollback_valid"])
            self.assertEqual(row["changed_tokens"], 0)

        # Independently verify two-pass expanded-state accounting (step_pass + escalated_pass) on all escalated shocks.
        prepared_by_id = {s.shock_id: s for s in prepare_contingency_shocks(seed=42)}
        for sid, expected_total in (
            ("morning_bridge_outage_escalate", 19),
            ("afternoon_corridor_outage_escalate", 27),
            ("total_beta_closure_rollback", 24),
        ):
            row = by_id[sid]
            shock_obj = prepared_by_id[sid]
            step_exp = row["baseline_step_only"]["expanded_states"]
            direct_esc = repair(
                shock_obj.plan_bytes,
                shock_obj.world,
                selected=row["escalated_subgoals"] + row["diagnosed_keys"],
                budget=5000 - step_exp,
                limit=60,
            )
            self.assertEqual(row["expanded_states"], step_exp + direct_esc.expanded)
            self.assertEqual(row["expanded_states"], expected_total)
        self.assertEqual(
            m["total_expanded_states"],
            sum(row["expanded_states"] for row in out["result"]["shocks"]),
        )
        self.assertEqual(m["total_expanded_states"], 82)

    def test_escalation_remaining_budget_cap_enforced_strictly(self):
        # morning_bridge_outage_escalate uses 6 states in step pass and 13 in escalated pass (19 total).
        # With budget=14, step pass finishes (6 states) and escalation must stop within remaining 8 states (14 total).
        shocks = {s.shock_id: s for s in prepare_contingency_shocks(seed=42)}
        morning = shocks["morning_bridge_outage_escalate"]
        capped = evaluate_contingency_shock(morning, budget=14, limit=60, allow_escalation=True)
        self.assertEqual(capped["step_scope_status"], "infeasible")
        self.assertEqual(capped["status"], "budget_exhausted")
        self.assertEqual(capped["expanded_states"], 14)
        self.assertLessEqual(capped["expanded_states"], 14)
        self.assertTrue(capped["rollback_required"])
        self.assertTrue(capped["rollback_exact"])
        self.assertTrue(capped["rollback_valid"])

    def test_find_escalated_subgoals_selects_smallest_nested_unprotected_ancestor(self):
        # 2-level nested unprotected subgoals: outer_block -> sibling_hold + inner_block -> terse hop_a.
        # Escalation must stop at inner_block (preserving sibling_hold in outer_block untouched).
        raw_nested = (
            b"goal day_ops clinic_alpha {\n"
            b'  subgoal outer_block intent "outer unprotected itinerary container" {\n'
            b'    step sibling_hold wait 08:05 intent "untouched outer sibling staging"\n'
            b'    subgoal inner_block intent "inner morning transit corridor to ClinicAlpha" {\n'
            b"      step hop_a ride r_alpha_direct\n"
            b"    }\n"
            b"  }\n"
            b'  fixed step visit_alpha attend clinic_alpha expect "clinic_alpha:ClinicAlpha@09:00"\n'
            b"}\n"
        )
        world = World(
            State("Depot", 480),
            (
                Ride("r_alpha_direct", "Depot", "ClinicAlpha", 485, 560),
                Ride("r_a1", "Depot", "RelayA", 485, 505),
                Ride("r_a2", "RelayA", "ClinicAlpha", 510, 530),
            ),
            (Event("clinic_alpha", "ClinicAlpha", 540, 550),),
        )
        plan = parse(raw_nested)
        self.assertEqual(_find_escalated_subgoals(plan, ["hop_a"]), ["inner_block"])

        ev = evaluate_contingency_shock(
            {
                "shock_id": "nested_smallest_ancestor",
                "description": "Escalating terse hop_a selects inner_block and preserves outer sibling_hold.",
                "plan_bytes": raw_nested,
                "world": world,
            },
            budget=5000,
            limit=60,
            allow_escalation=True,
        )
        self.assertEqual(ev["status"], "repaired")
        self.assertEqual(ev["resolution_mode"], "subgoal_escalated")
        self.assertEqual(ev["escalated_subgoals"], ["inner_block"])
        self.assertEqual(ev["selected_spans"], ["inner_block"])
        self.assertEqual(ev["repaired_actions"][0], "wait:485")
        self.assertTrue(ev["protected_bytes_preserved"])

    def test_protected_enclosing_subgoal_never_escalates_and_rolls_back_cleanly(self):
        # Terse step hop_a shares enclosing subgoal morning_block with sibling fixed step visit_alpha.
        # Escalating to morning_block would violate fixed protection and raise ValueError.
        raw_protected_parent = (
            b"goal day_ops clinic_alpha {\n"
            b'  subgoal morning_block intent "combined leg and fixed appointment" {\n'
            b"    step hop_a ride r_alpha_direct\n"
            b'    fixed step visit_alpha attend clinic_alpha expect "clinic_alpha:ClinicAlpha@09:00"\n'
            b"  }\n"
            b"}\n"
        )
        world = World(
            State("Depot", 480),
            (
                Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 560),
                Ride("r_a1", "Depot", "RelayA", 480, 505),
                Ride("r_a2", "RelayA", "ClinicAlpha", 510, 530),
            ),
            (Event("clinic_alpha", "ClinicAlpha", 540, 550),),
        )
        plan = parse(raw_protected_parent)
        self.assertEqual(_find_escalated_subgoals(plan, ["hop_a"]), [])

        out = run_contingency_audit(
            [
                {
                    "shock_id": "protected_parent_guard",
                    "description": "Protected parent subgoal must not be selected during escalation.",
                    "plan_bytes": raw_protected_parent,
                    "world": world,
                }
            ],
            include_baseline=True,
        )
        row = out["result"]["shocks"][0]
        self.assertEqual(row["status"], "infeasible")
        self.assertEqual(row["escalated_subgoals"], [])
        self.assertTrue(row["rollback_required"])
        self.assertTrue(row["rollback_exact"])
        self.assertTrue(row["rollback_valid"])
        self.assertTrue(row["protected_bytes_preserved"])

    def test_scaled_contingency_workload_grows_routes_and_search_states(self):
        small = run_contingency_audit(build_scaled_contingency_workload(0, seed=42), include_baseline=False)
        large = run_contingency_audit(build_scaled_contingency_workload(42, seed=42), include_baseline=False)
        self.assertEqual(small["metrics"]["adaptive_repaired_count"], 3)
        self.assertEqual(large["metrics"]["adaptive_repaired_count"], 3)
        self.assertGreater(
            large["metrics"]["total_expanded_states"],
            small["metrics"]["total_expanded_states"],
        )


class ValidationCopyIsolationAndDeterminismTests(unittest.TestCase):
    def test_common_validation_rejects_bool_nan_inf_whitespace_duplicates_and_unhashable(self):
        for bad in (True, False, 1.5, "3", None):
            with self.assertRaises(ValueError):
                require_int(bad, "x")
        with self.assertRaises(ValueError):
            require_int(-1, "x", min_value=0)
        with self.assertRaises(ValueError):
            require_int(10, "x", max_value=5)

        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "1.0", None):
            with self.assertRaises(ValueError):
                require_float(bad, "f")

        for bad in ("", "   ", "1bad", "bad id", 123, None):
            with self.assertRaises(ValueError):
                require_identifier(bad, "ident")

        for bad in (
            None,
            "not_a_list",
            b"bytes",
            {"a": 1},
            [],
            ["a", "a"],
            [{"unhashable": 1}],
            [["nested_list"]],
        ):
            with self.assertRaises(ValueError):
                require_unique_strings(bad, "items")

    def test_use_case_edge_and_invalid_inputs_raise_value_error(self):
        for fn in (run_dispatch_recovery, run_corridor_repatching, run_contingency_audit):
            for bad_items in ([], "abc", b"abc", {"k": "v"}):
                with self.assertRaises(ValueError):
                    fn(bad_items)
            with self.assertRaises(ValueError):
                fn(budget=True)
            with self.assertRaises(ValueError):
                fn(budget=-1)
            with self.assertRaises(ValueError):
                fn(limit=False)
            with self.assertRaises(ValueError):
                fn(limit=0)
            with self.assertRaises(ValueError):
                fn(seed=True)
            with self.assertRaises(ValueError):
                fn(seed=-1)
            with self.assertRaises(ValueError):
                fn(include_baseline="yes")  # type: ignore[arg-type]

        # Duplicate IDs rejected
        inc = build_default_incidents(seed=42)
        with self.assertRaises(ValueError):
            run_dispatch_recovery([inc[0], copy.deepcopy(inc[0])])
        cor = build_default_corridors(seed=42)
        with self.assertRaises(ValueError):
            run_corridor_repatching([cor[0], copy.deepcopy(cor[0])])
        shk = build_default_contingency_suite(seed=42)
        with self.assertRaises(ValueError):
            run_contingency_audit([shk[0], copy.deepcopy(shk[0])])

        # Unhashable / invalid nested fields / bool-as-int / non-JSON or NaN metadata / absent markers
        bad_inc = copy.deepcopy(inc[0])
        bad_inc["world"]["rides"][0]["depart"] = True
        with self.assertRaises(ValueError):
            run_dispatch_recovery([bad_inc])

        for bad_meta in ({"k": {1, 2}}, {"k": float("nan")}, {"k": float("inf")}):
            bad_m = copy.deepcopy(inc[0])
            bad_m["metadata"] = bad_meta
            with self.assertRaises(ValueError):
                run_dispatch_recovery([bad_m])

        with self.assertRaises(ValueError):
            run_dispatch_recovery(
                [
                    DispatchIncident(
                        "bad_meta_type",
                        "Non-iterable metadata must raise ValueError.",
                        inc[0]["plan_bytes"],
                        coerce_world(inc[0]["world"]),
                        metadata=123,  # type: ignore[arg-type]
                    )
                ]
            )

        bad_cor = copy.deepcopy(cor[0])
        bad_cor["selected_spans"] = [{"unhashable": 1}]
        with self.assertRaises(ValueError):
            run_corridor_repatching([bad_cor])

        bad_marker = copy.deepcopy(cor[0])
        bad_marker["preserved_markers"] = [b"NOT_PRESENT_IN_PLAN"]
        with self.assertRaises(ValueError):
            run_corridor_repatching([bad_marker])

        bad_shk = copy.deepcopy(shk[0])
        bad_shk["budget_override"] = True
        with self.assertRaises(ValueError):
            run_contingency_audit([bad_shk])

        with self.assertRaises(ValueError):
            run_all_use_cases(only="nonexistent_slug")
        with self.assertRaises(ValueError):
            run_all_use_cases(budget=True)

        # Exported execute_* and evaluate_contingency_shock helpers reject empty inputs and invalid flags.
        with self.assertRaises(ValueError):
            execute_dispatch_incidents(())
        with self.assertRaises(ValueError):
            execute_corridors(())
        with self.assertRaises(ValueError):
            execute_contingency_shocks(())

        prep_inc = prepare_dispatch_incidents(seed=42)
        prep_cor = prepare_corridors(seed=42)
        prep_shk = prepare_contingency_shocks(seed=42)
        for fn, arg in (
            (execute_dispatch_incidents, prep_inc),
            (execute_corridors, prep_cor),
            (execute_contingency_shocks, prep_shk),
        ):
            with self.assertRaises(ValueError):
                fn(arg, budget=True)
            with self.assertRaises(ValueError):
                fn(arg, seed=-1)
            with self.assertRaises(ValueError):
                fn(arg, include_baseline="yes")  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            evaluate_contingency_shock(prep_shk[0], budget=True)
        with self.assertRaises(ValueError):
            evaluate_contingency_shock(prep_shk[0], limit=True)
        with self.assertRaises(ValueError):
            evaluate_contingency_shock(prep_shk[0], allow_escalation="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            execute_contingency_shocks(prep_shk, allow_escalation="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_contingency_shock("not_a_shock")  # type: ignore[arg-type]
        # Mapping shock accepted directly by evaluate_contingency_shock
        dict_eval = evaluate_contingency_shock(build_default_contingency_suite(seed=42)[0])
        self.assertEqual(dict_eval["status"], "already_valid")

        # Duplicate pre-prepared IDs rejected in execute_* helpers
        with self.assertRaises(ValueError):
            execute_dispatch_incidents((prep_inc[0], prep_inc[0]))
        with self.assertRaises(ValueError):
            execute_corridors((prep_cor[0], prep_cor[0]))
        with self.assertRaises(ValueError):
            execute_contingency_shocks((prep_shk[0], prep_shk[0]))

        # Dataclass __post_init__ rejects malformed DispatchIncident, CorridorCase, and ContingencyShock
        valid_plan = prep_shk[0].plan_bytes
        valid_world = prep_shk[0].world
        with self.assertRaises(ValueError):
            DispatchIncident("1bad", "desc", valid_plan, valid_world)
        with self.assertRaises(ValueError):
            DispatchIncident("ok_id", "   ", valid_plan, valid_world)
        with self.assertRaises(ValueError):
            DispatchIncident("ok_id", "desc", "not_bytes", valid_world)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CorridorCase("1bad", "desc", prep_cor[0].plan_bytes, prep_cor[0].world, ("leg_out",), (), False)
        with self.assertRaises(ValueError):
            CorridorCase("ok_id", "desc", prep_cor[0].plan_bytes, prep_cor[0].world, ("leg_out",), (b"MISSING",), False)
        with self.assertRaises(ValueError):
            ContingencyShock("1bad", "desc", valid_plan, valid_world)
        with self.assertRaises(ValueError):
            ContingencyShock("ok_id", "   ", valid_plan, valid_world)
        with self.assertRaises(ValueError):
            ContingencyShock("ok_id", "desc", valid_plan, World(State("A", True), (), ()))
        with self.assertRaises(ValueError):
            ContingencyShock("ok_id", "desc", "not_bytes", "not_world")  # type: ignore[arg-type]

        # Even if ContingencyShock.__post_init__ were bypassed, evaluate_contingency_shock rejects malformed instances
        for bad_fields in (
            {"shock_id": "1bad", "description": "d", "plan_bytes": valid_plan, "world": valid_world, "budget_override": None},
            {"shock_id": "ok", "description": "  ", "plan_bytes": valid_plan, "world": valid_world, "budget_override": None},
            {"shock_id": "ok", "description": "d", "plan_bytes": "not_bytes", "world": valid_world, "budget_override": None},
            {"shock_id": "ok", "description": "d", "plan_bytes": valid_plan, "world": World(State("A", 480, attended=None), (), ()), "budget_override": None},  # type: ignore[arg-type]
        ):
            raw_shock = object.__new__(ContingencyShock)
            for fk, fv in bad_fields.items():
                object.__setattr__(raw_shock, fk, fv)
            with self.assertRaises(ValueError):
                evaluate_contingency_shock(raw_shock)

    def test_world_and_mapping_validation_rejects_bool_whitespace_and_bad_attended(self):
        with self.assertRaises(ValueError):
            coerce_world(World(State("A", True), (), ()))
        with self.assertRaises(ValueError):
            coerce_world(World(State("A", 480), (Ride("r1", "A", "B", False, 500),), ()))
        with self.assertRaises(ValueError):
            coerce_world(World(State("A", 480), (), (Event("e1", "A", False, 500),)))

        # Invalid State.attended inside World must raise ValueError (never TypeError downstream).
        for bad_attended in (None, ["ev1"], frozenset({123}), frozenset({"1bad"})):
            with self.subTest(attended=bad_attended), self.assertRaises(ValueError):
                coerce_world(World(State("Depot", 450, attended=bad_attended), (), ()))  # type: ignore[arg-type]

        # Embedded Ride/Event dataclasses inside world dicts must undergo identical strict validation.
        for bad_world in (
            {"initial": {"station": "A", "time": 480}, "rides": [Ride("r1", "A", "B", False, True)], "events": []},
            {"initial": {"station": "A", "time": 480}, "rides": [Ride("r1", "   ", "B", 480, 500)], "events": []},
            {"initial": {"station": "A", "time": 480}, "rides": [], "events": [Event("e1", "A", True, 500)]},
            {"initial": {"station": "A", "time": 480}, "rides": [], "events": [Event("e1", "   ", 480, 500)]},
            {"initial": State("Depot", 450, attended=None), "rides": [], "events": []},  # type: ignore[arg-type]
        ):
            with self.subTest(bad_world=bad_world), self.assertRaises(ValueError):
                parse_world_from_mapping(bad_world)

    def test_generator_inputs_are_materialized_cleanly_without_exhaustion(self):
        inc_list = build_default_incidents(seed=42)
        out_list = run_dispatch_recovery(inc_list, seed=42)
        out_gen = run_dispatch_recovery((x for x in inc_list), seed=42)
        self.assertEqual(out_list, out_gen)

        cor_list = build_default_corridors(seed=42)
        out_cor_list = run_corridor_repatching(cor_list, seed=42)
        out_cor_gen = run_corridor_repatching((x for x in cor_list), seed=42)
        self.assertEqual(out_cor_list, out_cor_gen)

        shk_list = build_default_contingency_suite(seed=42)
        out_shk_list = run_contingency_audit(shk_list, seed=42)
        out_shk_gen = run_contingency_audit((x for x in shk_list), seed=42)
        self.assertEqual(out_shk_list, out_shk_gen)

    def test_deep_defensive_copy_and_nested_mutation_isolation(self):
        nested = {"outer": [{"tags": ["a", "b"], "meta": {"k": 1}}]}
        cloned = defensive_copy(nested)
        cloned["outer"][0]["tags"].append("MUTATED")
        cloned["outer"][0]["meta"]["k"] = 999
        self.assertEqual(nested["outer"][0]["tags"], ["a", "b"])
        self.assertEqual(nested["outer"][0]["meta"]["k"], 1)

        inc_in = build_default_incidents(seed=42)
        inc_snapshot = copy.deepcopy(inc_in)
        r1 = run_dispatch_recovery(inc_in, seed=42)
        self.assertEqual(inc_in, inc_snapshot)
        r1_clean = copy.deepcopy(r1)
        r1["metrics"]["repaired_count"] = -1
        r1["result"]["incidents"][0]["repaired_actions"].append("TAMPERED")
        r1["result"]["incidents"][0]["baseline"]["status"] = "TAMPERED"
        r1["result"]["incidents"][0]["metadata"]["tags"].append("TAMPERED")
        r2 = run_dispatch_recovery(inc_in, seed=42)
        self.assertEqual(r2, r1_clean)

        cor_in = build_default_corridors(seed=42)
        cor_snapshot = copy.deepcopy(cor_in)
        c1 = run_corridor_repatching(cor_in, seed=42)
        self.assertEqual(cor_in, cor_snapshot)
        c1_clean = copy.deepcopy(c1)
        c1["result"]["corridors"][0]["repaired_actions"].append("TAMPERED")
        c1["result"]["corridors"][0]["baseline"]["status"] = "TAMPERED"
        c2 = run_corridor_repatching(cor_in, seed=42)
        self.assertEqual(c2, c1_clean)

        shk_in = build_default_contingency_suite(seed=42)
        shk_snapshot = copy.deepcopy(shk_in)
        s1 = run_contingency_audit(shk_in, seed=42)
        self.assertEqual(shk_in, shk_snapshot)
        s1_clean = copy.deepcopy(s1)
        s1["result"]["shocks"][0]["diagnosed_keys"].append("TAMPERED")
        s1["result"]["shocks"][0]["baseline_step_only"]["status"] = "TAMPERED"
        s2 = run_contingency_audit(shk_in, seed=42)
        self.assertEqual(s2, s1_clean)

        meta1 = list_use_cases()
        meta1[0]["slug"] = "TAMPERED"
        meta2 = list_use_cases()
        self.assertEqual(meta2[0]["slug"], "field_service_dispatch_recovery")

    def test_verify_protected_bytes_preserved_detects_tampering(self):
        raw = build_default_incidents(seed=42)[0]["plan_bytes"]
        plan = parse(raw)
        ok, mismatches = verify_protected_bytes_preserved(plan, raw)
        self.assertTrue(ok)
        self.assertEqual(mismatches, [])

        tampered = raw.replace(b"fixed step east_sla", b"fixed step  east_sla")
        ok_bad, mismatches_bad = verify_protected_bytes_preserved(plan, tampered)
        self.assertFalse(ok_bad)
        self.assertTrue(any("east_sla" in m for m in mismatches_bad))

        # Relocating an identical fixed step line outside its enclosing subgoal triggers structure_changed.
        nested_raw = (
            b"goal g ev {\n"
            b'  subgoal wrap intent "enclosing block" {\n'
            b"    step w1 wait 08:10\n"
            b'    fixed step f1 attend ev expect "ev:A@09:00"\n'
            b"  }\n"
            b"}\n"
        )
        relocated_raw = (
            b"goal g ev {\n"
            b'  subgoal wrap intent "enclosing block" {\n'
            b"    step w1 wait 08:10\n"
            b"  }\n"
            b'  fixed step f1 attend ev expect "ev:A@09:00"\n'
            b"}\n"
        )
        ok_reloc, mm_reloc = verify_protected_bytes_preserved(parse(nested_raw), relocated_raw)
        self.assertFalse(ok_reloc)
        self.assertIn("structure_changed:f1", mm_reloc)

    def test_pythonhashseed_and_cp437_cli_determinism(self):
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "17"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONHASHSEED="1", PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "17"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONHASHSEED="42", PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p1.returncode, 0, msg=p1.stderr)
        self.assertEqual(p2.returncode, 0, msg=p2.stderr)
        self.assertEqual(p1.stdout, p2.stdout)
        parsed = json.loads(p1.stdout)
        self.assertEqual(len(parsed["use_cases"]), 3)

        ph = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ph.returncode, 0, msg=ph.stderr)
        self.assertIn("field_service_dispatch_recovery", ph.stdout)


class BenchmarkHarnessTests(unittest.TestCase):
    def test_benchmark_api_schema_timings_and_validation(self):
        report = run_benchmarks(runs=3, seed=42)
        self.assertEqual(report["config"]["runs"], 3)
        self.assertEqual(report["config"]["seed"], 42)
        benches = report["benchmarks"]
        self.assertEqual(
            [b["slug"] for b in benches],
            [
                "field_service_dispatch_recovery",
                "cold_chain_corridor_repatching",
                "contingency_scope_audit",
            ],
        )
        for entry in benches:
            self.assertEqual(entry["runs"], 3)
            for key in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "ops_per_sec",
                "peak_memory_kb",
                "baseline_mean_ms",
                "baseline_peak_memory_kb",
            ):
                val = entry[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertIsInstance(entry["quality_metrics"], dict)

        scaling = benches[2]["scaling"]
        self.assertEqual([r["tier"] for r in scaling], ["small", "medium", "large"])
        self.assertLess(scaling[0]["total_routes"], scaling[1]["total_routes"])
        self.assertLess(scaling[1]["total_routes"], scaling[2]["total_routes"])
        self.assertLess(
            benches[2]["quality_metrics"]["scale_expanded_states"]["small"],
            benches[2]["quality_metrics"]["scale_expanded_states"]["large"],
        )

        for kwargs in ({"runs": 0}, {"runs": True}, {"seed": -1}, {"budget": 0}, {"limit": 0}):
            with self.assertRaises(ValueError):
                run_benchmarks(**kwargs)

    def test_benchmark_handles_tight_budget_limit_and_honors_runs_one_in_scaling(self):
        low_b = run_benchmarks(runs=1, seed=42, budget=1, limit=1)
        for entry in low_b["benchmarks"]:
            self.assertEqual(entry["runs"], 1)
            self.assertGreater(entry["mean_ms"], 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
        # Scaling sweep must honor runs=1 instead of forcing 3 iterations.
        for row in low_b["benchmarks"][2]["scaling"]:
            self.assertEqual(row["runs"], 1)

        mid_b = run_benchmarks(runs=2, seed=42, budget=100, limit=5)
        self.assertEqual(len(mid_b["benchmarks"]), 3)
        for row in mid_b["benchmarks"][2]["scaling"]:
            self.assertEqual(row["runs"], 2)

        cli_low = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "1",
                "--budget",
                "10",
                "--limit",
                "3",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli_low.returncode, 0, msg=cli_low.stderr)
        parsed = json.loads(cli_low.stdout)
        self.assertEqual(len(parsed["benchmarks"]), 3)

    def test_benchmark_cli_json_human_hashseed_and_invalid_args(self):
        b1 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "19"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONHASHSEED="1", PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        b2 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "19"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONHASHSEED="42", PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(b1.returncode, 0, msg=b1.stderr)
        self.assertEqual(b2.returncode, 0, msg=b2.stderr)
        j1 = json.loads(b1.stdout)
        j2 = json.loads(b2.stdout)
        self.assertEqual(
            [x["quality_metrics"] for x in j1["benchmarks"]],
            [x["quality_metrics"] for x in j2["benchmarks"]],
        )

        bh = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2"],
            cwd=str(REPO_ROOT),
            env=_clean_env(PYTHONIOENCODING="cp437:strict"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bh.returncode, 0, msg=bh.stderr)
        self.assertIn("Scaling (contingency_scope_audit)", bh.stdout)

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)

        # Running the documented benchmark CLI under -W error with PYTHONWARNINGS unset must emit zero warnings.
        clean_warn_env = _clean_env(PYTHONIOENCODING="cp437:strict")
        clean_warn_env.pop("PYTHONWARNINGS", None)
        werr = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--runs", "1"],
            cwd=str(REPO_ROOT),
            env=clean_warn_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(werr.returncode, 0, msg=werr.stderr)
        self.assertEqual(werr.stderr, "")
        self.assertIn("peak_KiB", werr.stdout)
        # PEP 562 lazy attribute export on benchmarks package remains functional.
        self.assertIs(benchmarks.run_benchmarks, run_benchmarks)
        with self.assertRaises(AttributeError):
            getattr(benchmarks, "nonexistent_symbol")


if __name__ == "__main__":
    unittest.main()
