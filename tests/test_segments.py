import unittest

from planpatch.__main__ import DEMO
from planpatch.segments import DELETE, MASK, Span, assemble, encode, normalize, parse


class SegmentTests(unittest.TestCase):
    def test_offsets_are_utf8_byte_indices(self):
        raw = DEMO.replace(b"via slow", "café ★".encode()).replace(b"\n", b"\r\n")
        p = parse(raw)
        self.assertEqual(p.nodes["commute"].fields["intent"].read(raw), '"café ★"'.encode())
        self.assertEqual(p.nodes["train"].fields["arg"].read(raw), b"slow")
        self.assertEqual(p.nodes["train"].span.read(raw), raw.splitlines(True)[2])
        self.assertEqual(p.root.span.read(raw), raw)
        self.assertEqual(p.nodes["commute"].children[0], p.leaves[0])
        self.assertEqual([n.name for n in p.leaves], ["train", "meeting"])

    def test_duplicate_ids_nesting_and_typing(self):
        for bad in (DEMO.replace(b"meeting", b"train"),
                    DEMO.replace(b"ride slow", b"ride 10:00"),
                    DEMO.replace(b"ride slow", b"wait 24:00"),
                    DEMO.replace(b"ride slow", b"teleport C"),
                    DEMO.replace(b"ride slow", b"wait slow"),
                    DEMO[:-2], DEMO + b"}", DEMO + DEMO,
                    DEMO.replace(b"subgoal", b"goal"),
                    DEMO.replace(b'"via slow"', b'"missing'),
                    DEMO.replace(b"via slow", b"\xff")):
            with self.subTest(raw=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_ancestor_wins_and_immutable_fields_are_rejected(self):
        p = parse(DEMO)
        self.assertEqual(p.select(["train", "commute", "train.intent", "commute"]),
                         [p.nodes["commute"].span])
        for key in ("visit", "meeting", "train.expect", "unknown", "meeting.intent"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.select([key])
        with self.assertRaises(ValueError):
            parse(DEMO.replace(b"step train", b"fixed step train")).select(["commute"])
        with self.assertRaises(ValueError):
            normalize([Span(5, 9, "a"), Span(6, 11, "b")])

    def test_exact_capacity_includes_one_sentinel(self):
        span = Span(7, 10, "gap")
        self.assertEqual(encode(span, b"abcde"), [97, 98, 99, 100, 101, DELETE])
        self.assertEqual(encode(span, b""), [DELETE] * 6)
        with self.assertRaises(ValueError):
            encode(span, b"abcdef")

    def test_unresolved_truncated_and_unterminated_are_invalid(self):
        p = parse(DEMO)
        span, = p.select(["train"])
        for data in ([MASK, DELETE] + [0] * (span.capacity - 2),
                     [DELETE], [32] * span.capacity):
            with self.assertRaises(ValueError):
                assemble(p, [span], {"train": data})
        with self.assertRaises(ValueError):
            assemble(p, [Span(span.start + 1, span.end, "train")],
                     {"train": encode(span, b"x")})

    def test_disjoint_segments_consume_only_through_first_delete(self):
        p = parse(DEMO)
        spans = p.select(["train.intent", "commute.intent"])
        replacements = {}
        for s, text in zip(spans, [b'"new"', b'"other"']):
            slots = encode(s, text)
            slots[-1] = 63
            replacements[s.key] = slots
        self.assertEqual(sum(map(len, replacements.values())),
                         2 * sum(s.end - s.start for s in spans))
        result = assemble(p, spans, replacements)
        self.assertEqual(result, DEMO.replace(b'"via slow"', b'"new"').replace(
            b'"take the direct service"', b'"other"'))
