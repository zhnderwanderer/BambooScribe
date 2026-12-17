"""Audit round 2 without network requests, model scores, or copies of the illustrations."""

import tempfile
import unittest
from pathlib import Path

from bambooscribe.scribe_expand import (
    DATA,
    REPORT,
    build,
    keyed,
    read,
    split,
    table1_inputs,
)


class TestRoundTwo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name)
        cls.stats = build(cls.path)
        cls.rows = keyed(read(cls.path / "weak_labels.csv"))
        cls.first = keyed(read(REPORT.parent / "weak_labels.csv"))

    def test_replay(self):
        for name in (
            "weak_labels.csv",
            "added.csv",
            "set_only.csv",
            "reserve.csv",
            "evidence.csv",
            "index.html",
            "summary.json",
        ):
            with self.subTest(name):
                self.assertEqual(
                    (self.path / name).read_text(encoding="utf8"),
                    (REPORT / name).read_text(encoding="utf8"),
                )

    def test_increment_and_scope(self):
        adds = keyed(read(self.path / "added.csv"))
        self.assertEqual(self.first.keys() | adds.keys(), self.rows.keys())
        self.assertFalse(self.first.keys() & adds.keys())
        self.assertEqual((len(self.first), len(adds), len(self.rows)), (450, 464, 914))
        self.assertEqual(
            self.stats["direct"], {"image_id": 914, "article": 17, "slip_id": 250, "glyph": 143}
        )
        self.assertEqual(
            self.stats["added_by_alignment"], {"图形自动": 346, "逐图复核": 60, "释字定位": 58}
        )
        for uid, r in self.first.items():
            self.assertEqual(self.rows[uid]["source_group"], r["source_group"])
        for r in read(self.path / "evidence.csv"):
            self.assertEqual(r["eligible"], "False")
            self.assertEqual(r["review"], "待专家复核")
            self.assertTrue(r["url"].startswith("https://"))
            self.assertTrue(r["locator"] and r["method"])
        self.assertEqual(self.stats["disputed"], 397)
        self.assertEqual(self.stats["reused"], 490)
        self.assertNotEqual(
            self.rows["07A-01-07"]["source_group"], self.rows["05F-04-21"]["source_group"]
        )

    def test_uncertainty_is_not_a_label(self):
        sets = keyed(read(self.path / "set_only.csv"))
        hold = keyed(read(self.path / "reserve.csv"))
        self.assertEqual((len(sets), len(hold)), (28, 87))
        self.assertFalse((sets.keys() | hold.keys()) & self.rows.keys())
        self.assertFalse(sets.keys() & hold.keys())
        self.assertIn("03E-28-05", hold)
        for uid in ("07A-11-30", "07A-02-05", "07A-02-07", "07A-02-11", "03B-06-21"):
            self.assertNotIn(uid, self.rows)
        _, groups, candidates, archive = table1_inputs()
        self.assertEqual(len(archive), 30841)
        self.assertEqual(
            {u for group in candidates.values() for u in group},
            keyed(read(DATA / "table1/hashes.csv")).keys(),
        )
        for uid, r in sets.items():
            key = r["slip_id"], r["printed"]
            self.assertIn(uid, candidates[key])
            self.assertEqual(len(candidates[key]), len(groups[key]))
            self.assertNotIn("#", r["locator"])

    def test_literature_positions(self):
        _, _, _, archive = table1_inputs()
        for uid, r in self.rows.items():
            if r["alignment"] != "释字定位" or r["previous"] == "True":
                continue
            self.assertEqual(r["glyph"], archive[uid]["glyph"])
            if uid in ("03F-07-24", "03F-07-25"):
                self.assertEqual(archive["03F-07-24"]["glyph"] + archive["03F-07-25"]["glyph"], "大夫=")
                continue
            wanted = r["printed"].replace("尧", "堯")
            options = [
                u
                for u, v in archive.items()
                if u.rsplit("-", 1)[0] == uid.rsplit("-", 1)[0]
                and v["glyph"].split("（")[0].rstrip("=") == wanted
            ]
            self.assertEqual(options, [uid])

    def test_image_scores_only_for_paired_illustrations(self):
        for r in read(self.path / "evidence.csv"):
            if r["alignment"] == "图形自动":
                self.assertGreaterEqual(float(r["image_score"]), 0.80)
                self.assertGreaterEqual(float(r["margin"]), 0.04)
            elif r["alignment"] == "逐图复核":
                self.assertTrue(r["image_score"] and r["margin"])
            else:
                self.assertFalse(r["image_score"] or r["margin"])

    def test_duplicate_direct_fails_closed(self):
        row = next(iter(self.rows.values()))
        with self.assertRaises(ValueError):
            split([row, dict(row, source_group="other")], {})


if __name__ == "__main__":
    unittest.main()
