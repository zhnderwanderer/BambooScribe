import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bambooscribe.scribe_evidence import (
    INPUT,
    compare,
    freeze,
    items,
    pair_index,
    path,
    project,
)
from bambooscribe.scribe_index import render
from bambooscribe.scribe_retrieve import aliases, read_manifest, search


def claim(uid, a, b, rel="same"):
    return {
        "id": uid,
        "level": "篇目",
        "relation": rel,
        "count": True,
        "scope": "内",
        "codes": [a, b],
        "structure": "group" if rel == "same" else "distinct",
    }


class TestAgent(unittest.TestCase):
    def test_retrieval_fields(self):
        rows = read_manifest()
        self.assertEqual(set(rows[0]), {"article", "title", "num", "slip_id", "image_id", "glyph"})
        hits = list(search(["《湯在帝門》簡12補寫", "无命中"], aliases(rows)))
        self.assertEqual((hits[0]["articles"], hits[0]["page"]), (["05E"], 1))
        self.assertGreaterEqual(hits[0]["score"], 5)

    def test_no_negative_transitivity(self):
        pairs, graph = pair_index([claim("1", "a", "b", "different"), claim("2", "b", "c", "different")])
        self.assertNotIn(("a", "c"), pairs)
        self.assertFalse(path(graph, "a", "c"))

    def test_conflict_witness_not_evidence(self):
        pairs, graph = pair_index(
            [claim("1", "a", "b"), claim("2", "b", "c"), claim("3", "a", "c", "different")]
        )
        self.assertEqual(path(graph, "a", "c"), "a [1] b [2] c")
        self.assertEqual(pairs["a", "c"]["same"], [])

    def test_scope(self):
        rows = {r["id"]: r for r in items(INPUT / "claims.jsonl")}
        for i in ["C02", "C03", "C12", "C22", "Y08", "Y10", "Y14", "Z02", "Z04", "N05"]:
            self.assertFalse(project(rows[i]), i)
        self.assertEqual(len(project(rows["N01"])), 28)
        self.assertEqual(len(project(rows["Y04"])), 4)
        self.assertNotIn(("07A", "07B"), project(rows["Y04"]))

    def test_round_trip_and_freeze(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            stats = freeze(out=out)
            self.assertEqual(stats["categories"], {"计入": 50, "背景": 7, "存疑": 2, "同链": 9})
            self.assertEqual(stats["weak_slips"], 203)
            self.assertEqual(stats["direct_local_images"], 2)
            weak = items(out / "weak_labels.csv")
            labels = {r["image_id"]: r["source_group"] for r in weak}
            self.assertEqual(len(labels), 450)
            self.assertEqual(labels["05F-04-21"], "xiao2024:A")
            self.assertNotIn("05C-08-16", labels)
            self.assertNotIn("07D-72-21", labels)
            self.assertTrue(all(r["eligible"] == "False" for r in weak))
            self.assertTrue(all(r["eligible"] == "False" for r in items(out / "evidence.csv")))
            self.assertEqual(len(items(out / "pairs.csv")), 630)
            self.assertEqual(len(items(out / "conflicts.csv")), 10)
            self.assertFalse((out / "comparison.csv").exists())
            comparison = compare(out=out)
            self.assertEqual(comparison["comparison"]["未知"], 479)
            render(out)
            self.assertIn("05F-04-21", (out / "index.html").read_text(encoding="utf8"))
            with (out / "pairs.csv").open("a", encoding="utf8") as f:
                f.write("changed\n")
            with self.assertRaisesRegex(ValueError, "Re-freeze"):
                compare(out=out)

    def test_repeats_and_anchors(self):
        self.assertEqual(sum(r["repeat_mark"] == "True" for r in items(INPUT / "xiao_examples.csv")), 5)
        checks = json.loads((INPUT / "anchor_checks.json").read_text(encoding="utf8"))
        self.assertEqual(len(checks), 42)
        self.assertTrue(all(c["found"] for c in checks))


if __name__ == "__main__":
    unittest.main()
