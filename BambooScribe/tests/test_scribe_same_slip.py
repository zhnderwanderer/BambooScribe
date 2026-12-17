"""The single-hand assumption changes coverage, not which glyphs have citations."""

import csv
import gzip
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from bambooscribe.scribe_expand import REPORT, keyed, read
from bambooscribe.scribe_same_slip import build, group_anchors, group_slips


class TestSameSlip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.stats = build(cls.out)
        cls.all = keyed(read(cls.out / "all_assumed.csv"))
        cls.seeds = keyed(read(REPORT / "weak_labels.csv"))
        cls.pool, _ = group_slips()

    def test_exact_coverage_and_citations(self):
        slips = {r["slip_id"] for r in self.seeds.values()}
        self.assertEqual(len(slips), 250)
        self.assertEqual(set(self.all), {k for k, r in self.pool.items() if r["slip_id"] in slips})
        self.assertEqual(
            Counter(r["basis"] for r in self.all.values()), {"direct": 914, "same_slip": 5836}
        )
        for uid, r in self.all.items():
            self.assertEqual(r["direct_group"], self.seeds.get(uid, {}).get("source_group", ""))
            anchors = [self.seeds[u] for u in r["anchor_ids"].split("|")]
            self.assertEqual({x["slip_id"] for x in anchors}, {r["slip_id"]})
            self.assertEqual({x["source_group"] for x in anchors}, set(r["slip_groups"].split("|")))
            self.assertEqual(r["eligible"], "False")

    def test_corrections_and_threshold(self):
        kept = keyed(read(self.out / "weak_labels.csv"))
        self.assertEqual(self.all.keys() - kept.keys(), {"07D-72-21"})
        self.assertIn("05F-04-21", kept)
        self.assertEqual(kept["07A-02-11"]["basis"], "same_slip")
        strict = keyed(read(self.out / "two_or_more.csv"))
        self.assertEqual(len(strict), 6024)
        self.assertEqual(
            strict.keys(), self.seeds.keys() | {u for u, r in kept.items() if int(r["n_anchors"]) >= 2}
        )
        self.assertEqual(self.stats["multi_source_images"], 591)

    def test_source_conflict(self):
        a, b = [dict(self.seeds[u]) for u in ["01A-01-04", "01A-01-08"]]
        b["source_group"] = "xiao2024:B"
        with self.assertRaises(ValueError):
            group_anchors([a, b], self.pool)

    def test_no_cross_split_pairs(self):
        train = read(self.out / "train_only.csv")
        self.assertEqual(len(train), 4669)
        self.assertTrue(all(self.pool[r["image_id"]]["split"] == "train" for r in train))
        seen = set()
        with gzip.open(self.out / "train_positives.csv.gz", "rt", encoding="utf8") as f:
            for p in csv.DictReader(f):
                a, b = p["image_a"], p["image_b"]
                self.assertTrue(a < b and p["label"] == "1")
                self.assertEqual(self.pool[a]["slip_id"], self.pool[b]["slip_id"])
                self.assertTrue(self.pool[a]["split"] == self.pool[b]["split"] == "train")
                seen.add(p["pair_id"])
        self.assertEqual(len(seen), 136079)
        self.assertEqual(len(seen), self.stats["train_positives_all_slips"])
