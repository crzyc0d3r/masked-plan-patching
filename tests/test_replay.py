import unittest
from dataclasses import replace

from planpatch.__main__ import DEMO, network
from planpatch.detect import diagnose
from planpatch.repair import repair, verify
from planpatch.segments import encode, parse
from planpatch.simulator import Event, Ride, State, World, replay


class ReplayTests(unittest.TestCase):
    def test_cause_precedes_first_visible_failure(self):
        world = network()
        plan = parse(DEMO)
        old = replay(plan, world)
        train, meeting = old.records
        self.assertEqual(train.before, State("A", 480))
        self.assertEqual(train.after, State("C", 560))
        self.assertEqual(train.actual, train.expected)
        self.assertEqual(meeting.expected, "briefing:C@09:00")
        self.assertEqual(meeting.before, train.after)
        self.assertEqual(meeting.failure, "missed_window")
        self.assertEqual(diagnose(plan, world, old), ["train", "commute.intent"])
        self.assertEqual(world.initial, State("A", 480))

    def test_goal_terminates_before_unreachable_invalid_trip(self):
        original = b"goal g tour {\nstep a attend tour\nstep extra ride unknown\n}"
        world = World(State("A", 480), (), (Event("tour", "A", 480, 490),))
        result = repair(original, world)
        self.assertEqual(result.status, "already_valid")
        self.assertEqual(len(result.after.records), 1)
        self.assertEqual(result.data, original)

    def test_no_progress_limit_and_observations(self):
        world = network()
        for line, outcome in [(b"wait 08:00", "no_progress"),
                              (b"wait 07:50", "past_wait"),
                              (b"ride absent", "unknown_ride"),
                              (b"ride link", "wrong_station"),
                              (b'ride slow expect "early"', "observation_mismatch")]:
            with self.subTest(line=line):
                plan = parse(b"goal g briefing {\nstep x " + line + b"\n}")
                self.assertEqual(replay(plan, world).status, outcome)
        self.assertEqual(replay(parse(DEMO), world, limit=1).status, "leaf_limit")
        long = b"goal g briefing {\n" + b"".join(
            f"step a{i} wait {i // 60:02d}:{i % 60:02d}\n".encode() for i in range(1, 62)
        ) + b"}"
        trace = replay(parse(long), replace(world, initial=State("A", 0)))
        self.assertEqual((trace.status, len(trace.records)), ("leaf_limit", 60))

    def test_unattributable_or_fixed_cause_abstains(self):
        for raw in (b"goal g briefing {\nstep x attend briefing\n}",
                    DEMO.replace(b"step train", b"fixed step train"),
                    DEMO.replace(b"ride slow", b"ride missing")):
            result = repair(raw, network())
            self.assertEqual((result.status, result.data, result.expanded),
                             ("abstained", raw, 0))

    def test_graph_validation(self):
        for bad in ((Ride("slow", "A", "B", 480, 479),),
                    (network().rides[0], network().rides[0])):
            with self.assertRaises(ValueError):
                replace(network(), rides=bad)
        with self.assertRaises(ValueError):
            replace(network(), events=(Event("test", "X", 100, 90),))

    def test_malformed_or_unsuccessful_candidate_never_commits(self):
        plan = parse(DEMO)
        span, = plan.select(["train"])
        for body in (b"step meeting ride slow\n", b"step new ride slow\n",
                     b"step new transport slow\n", b""):
            with self.assertRaises(ValueError):
                verify(plan, network(), [span], {"train": encode(span, body)}, 60)
            self.assertEqual(plan.raw, DEMO)
