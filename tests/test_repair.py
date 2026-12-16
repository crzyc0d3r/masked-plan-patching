import unittest
from dataclasses import replace

from planpatch.__main__ import DEMO, network
from planpatch.repair import repair
from planpatch.segments import parse
from planpatch.simulator import Event, Ride, State, World


class RepairTests(unittest.TestCase):
    def test_two_rides_restore_the_original_appointment(self):
        result = repair(DEMO, network())
        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.first_failure, "meeting")
        self.assertEqual(result.selected, ("commute.intent", "train"))
        self.assertEqual(result.after.records[0].before, State("A", 480))
        self.assertEqual([r.action.arg for r in result.after.records],
                         ["local", "link", "briefing"])
        self.assertEqual([r.after.time for r in result.after.records], [505, 530, 540])
        self.assertEqual(result.after.status, "goal")
        self.assertEqual(result.data.splitlines(True)[-2], DEMO.splitlines(True)[-2])
        self.assertGreater(result.changed_tokens, 0)
        self.assertEqual(result.completed_preserved, 0.0)

    def test_joint_repair_rejects_a_locally_earlier_dead_end(self):
        middle = '\t fixed   step   pause wait 08:30 intent "Café — 東京"  \r\n'.encode()
        raw = (b"goal visit show {\r\n"
               b" step leg1 ride wrong intent \"slow direct service to X\"\r\n"
               + middle +
               b" step leg2 ride broken intent \"second ride, with room for two short legs\"\r\n"
               b" fixed step watch attend show\r\n}\r\n")
        world = World(State("A", 480),
                      (Ride("wrong", "A", "X", 480, 485),
                       Ride("through", "A", "B", 481, 505),
                       Ride("one", "B", "D", 512, 519),
                       Ride("two", "D", "C", 521, 532)),
                      (Event("show", "C", 540, 540),))
        self.assertEqual(repair(raw, world, ["leg2"]).status, "infeasible")
        result = repair(raw, world, ["leg2", "leg1"])
        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.completed_preserved, 0.5)
        self.assertEqual([s.action.arg for s in result.after.records],
                         ["through", 510, "one", "two", "show"])
        self.assertEqual(result.selected, ("leg1", "leg2"))
        self.assertEqual(result.data.count(middle), 1)
        self.assertNotIn(b"\n", result.data.replace(b"\r\n", b""))
        self.assertEqual(result.data.splitlines(True)[-2:], raw.splitlines(True)[-2:])

    def test_preference_order_and_repeatability(self):
        routes = network().rides + (
            Ride("aa", "A", "C", 480, 539),
            Ride("zz", "A", "C", 485, 535),
            Ride("bb", "A", "C", 490, 535))
        world = replace(network(), rides=routes)
        # One ride beats two even if it arrives later. Then earlier arrival
        # takes precedence over names, followed by the alphabetic tie break.
        result = repair(DEMO, world)
        self.assertEqual(result.after.records[0].action.arg, "bb")
        self.assertEqual(result, repair(DEMO, replace(world, rides=routes[::-1])))

    def test_no_route_or_small_budget_returns_identical_bytes(self):
        result = repair(DEMO, replace(network(), rides=network().rides[:-1]))
        self.assertEqual((result.status, result.data), ("infeasible", DEMO))
        tiny = repair(DEMO, network(), budget=1)
        self.assertEqual((tiny.status, tiny.expanded), ("budget_exhausted", 1))
        self.assertEqual((tiny.before, tiny.changed_tokens, tiny.data), (tiny.after, 0, DEMO))
        self.assertEqual(repair(DEMO, network(), budget=0).expanded, 0)

    def test_room_for_both_rides_is_required(self):
        raw = b"goal g briefing {\nstep x ride slow\nstep y attend briefing\n}\n"
        result = repair(raw, network())
        self.assertEqual((result.status, result.data), ("infeasible", raw))

    def test_repair_entire_subgoal_and_resolve_generated_id_collision(self):
        group = repair(DEMO, network(), ["commute", "train"])
        self.assertEqual(group.selected, ("commute",))
        self.assertEqual(group.status, "repaired")
        self.assertEqual(parse(group.data).nodes["commute"].kind, "subgoal")
        raw = DEMO.replace(b"step meeting", b"step train-2")
        result = repair(raw, network())
        self.assertEqual(result.status, "repaired")
        self.assertEqual([r.step for r in result.after.records], ["train", "train-2-x", "train-2"])

    def test_deleted_wait_and_preserved_rides(self):
        raw = (b"goal g briefing {\nstep stale wait 08:10\n"
               b"fixed step a ride local\nfixed step b ride link\nstep y attend briefing\n}")
        result = repair(raw, network())
        self.assertEqual(result.selected, ("stale",))
        self.assertEqual(result.status, "repaired")
        self.assertNotIn(b"stale", result.data)
        self.assertEqual(result.after.records[0].before, State("A", 480))
