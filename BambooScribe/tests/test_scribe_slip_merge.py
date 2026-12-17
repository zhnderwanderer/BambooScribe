"""Reproduce the slip-level archival merge and audit its evidence and split boundaries."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from bambooscribe.scribe_expand import keyed, read
from bambooscribe.scribe_slip_merge import (
    BASE,
    OUT,
    STUDY,
    build,
    decision,
    summarize,
    valid_match,
)


class TestSlipMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.summary = build(cls.folder)
        cls.main = keyed(read(cls.folder / "weak_labels.csv"))
        cls.hits = keyed(read(cls.folder / "match_audit.csv"))
        cls.pool = keyed(read(STUDY / "glyph_links.csv"))
        cls.base = keyed(read(BASE / "weak_labels.csv"))

    def test_repository_and_increments(self):
        published = read(STUDY / "slip_links.csv")
        supported = {s["slip_id"] for s in published if s["link_status"] == "repeated"}
        original = keyed(read(self.folder / "repo_two_types.csv"))
        self.assertEqual(len(supported), 130)
        self.assertEqual(
            self.base.keys() | {u for u, x in self.pool.items() if x["slip_id"] in supported},
            original.keys(),
        )
        self.assertEqual((len(self.base), len(original), len(self.main)), (6749, 9625, 9800))
        self.assertEqual(
            self.summary["added_by_tier"],
            {"repo_two_types": 2876, "extra_two_types": 124, "single_direct": 51},
        )
        self.assertEqual(self.summary["added_by_method"], {"match": 536, "two_types": 2515})
        added = keyed(read(self.folder / "added.csv"))
        self.assertEqual(self.main.keys() - self.base.keys(), added.keys())
        for r in original.values():
            if r["historical_ids"]:
                self.assertTrue(set(r["historical_ids"].split("|")) <= self.pool.keys())
                self.assertGreaterEqual(int(r["types_15k"]), 2)
        for u, r in self.base.items():
            self.assertEqual(self.main[u]["literature_groups"], r["slip_groups"])
            self.assertEqual(self.main[u]["literature_ids"], r["anchor_ids"])

    def test_attribution(self):
        self.assertEqual(
            Counter(r["status"] for r in self.hits.values()),
            {"in_15k": 655, "same_slip_extra": 85, "outside_slips": 27, "non_numeric": 1},
        )
        self.assertEqual(self.hits["01F-B14-07"]["status"], "non_numeric")
        self.assertFalse(self.main.keys() - self.pool.keys())
        self.assertNotIn("07D-72-21", self.main)
        self.assertEqual(len({r["slip_id"] for r in self.main.values()}), 410)
        for uid, row in self.main.items():
            self.assertEqual(row["eligible"], "False")
            if not row["historical_group"]:
                self.assertIn(uid, self.base)
                continue
            hits = [self.hits[u] for u in row["historical_ids"].split("|")]
            self.assertEqual({r["slip_id"] for r in hits}, {row["slip_id"]})
            self.assertEqual({r["scribe_id"] for r in hits}, {row["historical_group"]})
            if row["history_basis"] == "match":
                self.assertTrue(valid_match(self.hits[uid]))
                self.assertEqual(row["match_score"], self.hits[uid]["score"])
            else:
                self.assertEqual(row["history_basis"], "two_types")
                self.assertGreaterEqual(len({r["glyph"] for r in hits}), 2)
                self.assertFalse(row["match_score"] or row["match_gap"])

    def test_training_and_holdout(self):
        train = keyed(read(self.folder / "train_only.csv"))
        extra = keyed(read(self.folder / "single_type_extra.csv"))
        self.assertEqual(len(train), 6717)
        self.assertEqual(len(extra), 1318)
        self.assertFalse(extra.keys() & self.main.keys())
        self.assertNotIn("07D-72-21", extra)
        self.assertEqual(train.keys(), {u for u in self.main if self.pool[u]["split"] == "train"})
        self.assertFalse(
            {x["slip_id"] for x in train.values()}
            & {r["slip_id"] for r in self.pool.values() if r["split"] != "train"}
        )
        self.assertEqual(self.main["04B-08-08"]["split"], "test")
        self.assertTrue(all(r["history_basis"] == "one_type" for r in extra.values()))

    def test_duplicate_glyph_and_conflict_policy(self):
        x = {"glyph": "王", "scribe_id": "writer1"}
        repeat = summarize([x, x])
        self.assertEqual(repeat, ("single_type", "writer1", 1))
        self.assertFalse(decision(repeat, False, retain_direct=True))
        self.assertEqual(decision(repeat, True, retain_direct=True), "writer1")
        conflict = summarize([x, {"glyph": "大", "scribe_id": "writer2"}])
        self.assertFalse(decision(conflict, True, allow_single=True, retain_direct=True))
        minimum = {"mutual": "1", "score": "0.95", "gap": "0.10"}
        self.assertTrue(valid_match(minimum))
        for change in [{"mutual": "0"}, {"score": ".9499"}, {"gap": ".0999"}]:
            self.assertFalse(valid_match({**minimum, **change}))

    def test_replay(self):
        for f in self.folder.iterdir():
            with self.subTest(file=f.name):
                self.assertEqual(f.read_text(encoding="utf8"), (OUT / f.name).read_text(encoding="utf8"))
