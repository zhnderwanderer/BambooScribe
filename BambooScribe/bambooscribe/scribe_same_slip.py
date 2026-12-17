"""Estimate single-scribe-per-slip coverage without changing the original annotations."""

import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import comb

from .scribe_expand import DATA, REPORT, keyed, read, write
from .scribe_retrieve import GLYPHS

OUT = REPORT.parent / "same_slip"
FIELDS = ("image_id", "slip_id", "article", "title", "glyph", "split")


def group_slips():
    # The original split is needed to keep train-only exports separate.
    with GLYPHS.open(encoding="utf-8-sig", newline="") as fp:
        pool = keyed([{k: r[k] for k in FIELDS} for r in csv.DictReader(fp)])
    by_slip = defaultdict(list)
    for r in pool.values():
        article, number, _ = r["image_id"].split("-")
        if r["slip_id"] != f"{article}-{int(number)}" or article != r["article"]:
            raise ValueError("Inconsistent slip key: " + r["image_id"])
        by_slip[r["slip_id"]].append(r)
    for slip, rows in by_slip.items():
        if len({r["split"] for r in rows}) != 1:
            raise ValueError("Split leakage on " + slip)
    return pool, by_slip


def group_anchors(rows, pool):
    anchors = defaultdict(list)
    namespace = {}
    for uid, r in keyed(rows).items():
        slip = r["slip_id"]
        if r["grade"] != "direct" or pool[uid]["slip_id"] != slip:
            raise ValueError("Invalid anchor: " + uid)
        key = slip, r["source"]
        if namespace.setdefault(key, r["source_group"]) != r["source_group"]:
            raise ValueError(f"Conflicting hands within {key}")
        anchors[slip].append(r)
    return anchors


def corrections(pool):
    # Keep Xiao's self-correction as a direct example. Y10 has no known correcting hand.
    cases = {}
    for r in read(REPORT.parent / "local_candidates.csv"):
        uid = r["position"]
        if r["label"] == "校补" and uid in pool:
            if r["id"] not in {"C25", "Y10"}:
                raise ValueError("Review new correction " + r["id"])
            cases[uid] = r
    return cases


def write_train_pairs(path, slips, held):
    """Use the same pair ID convention as split.pairs_frame. No negatives inferred."""
    count = 0
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as fp,
    ):
        writer = csv.writer(fp)
        writer.writerow(["pair_id", "image_a", "image_b", "label"])
        for group in slips.values():
            ids = sorted(
                x["image_id"] for x in group if x["split"] == "train" and x["image_id"] not in held
            )
            for a, b in combinations(ids, 2):
                pid = hashlib.sha256(json.dumps([a, b], ensure_ascii=False).encode()).hexdigest()[:24]
                writer.writerow([pid, a, b, 1])
                count += 1
    return count


def build(out=OUT):
    pool, slips = group_slips()
    seeds = keyed(read(REPORT / "weak_labels.csv"))
    anchors = group_anchors(list(seeds.values()), pool)
    cases = corrections(pool)
    held = {u for u, r in cases.items() if r["id"] == "Y10"}
    if held & seeds.keys():
        raise ValueError("A held-out correction is also an anchor")
    excluded = keyed(read(DATA / "shi/excluded.csv"))
    results = []
    for slip, group in slips.items():
        if slip not in anchors:
            continue
        refs = anchors[slip]
        groups = sorted({r["source_group"] for r in refs})
        for r in group:
            uid = r["image_id"]
            seed = seeds.get(uid)
            flags = []
            if uid in cases:
                flags.append(cases[uid]["id"] + " " + cases[uid]["certainty"])
            if uid in excluded:
                flags.append("史文该处已排除，仅按同简推断")
            if r["glyph"] in {"□", "○"}:
                flags.append("库内符号或未释字")
            results.append(
                {
                    **r,
                    "basis": "direct" if seed else "same_slip",
                    "direct_group": seed["source_group"] if seed else "",
                    "slip_groups": "|".join(groups),
                    "n_anchors": len(refs),
                    "anchor_ids": "|".join(x["image_id"] for x in refs),
                    "multi_source": len(groups) > 1,
                    "disputed_group": any(x["disputed"] == "True" for x in refs),
                    "hold": uid in held,
                    "keep_2plus": uid not in held and (bool(seed) or len(refs) >= 2),
                    "note": " / ".join(flags),
                    "eligible": False,
                }
            )
    keyed(results)
    results.sort(key=lambda r: r["image_id"])
    kept = [r for r in results if not r["hold"]]
    train = [r for r in kept if r["split"] == "train"]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "all_assumed.csv", results)
    write(out / "weak_labels.csv", kept)
    write(out / "train_only.csv", train)
    write(out / "two_or_more.csv", [r for r in kept if r["keep_2plus"]])
    pairs = write_train_pairs(out / "train_positives.csv.gz", slips, held)
    stats = {
        "pool": len(pool),
        "slips": len(slips),
        "anchors": len(seeds),
        "covered_slips": len(anchors),
        "articles": len({r["article"] for r in results}),
        "assuming_all": len(results),
        "extra_assumed": len(results) - len(seeds),
        "percent": round(100 * len(results) / len(pool), 2),
        "held": sorted(held),
        "retained": len(kept),
        "extra_retained": len(kept) - len(seeds),
        "multi_source_slips": len({r["slip_id"] for r in results if r["multi_source"]}),
        "multi_source_images": sum(r["multi_source"] for r in results),
        "single_anchor_slips": sum(len(a) == 1 for a in anchors.values()),
        "retain_originals_and_propagate_with_2plus": sum(r["keep_2plus"] for r in kept),
        "retained_by_split": dict(Counter(r["split"] for r in kept)),
        "train_direct": sum(r["basis"] == "direct" for r in train),
        "train_positives_all_slips": pairs,
        "all_splits_unfiltered_pairs": sum(comb(len(v), 2) for v in slips.values()),
    }
    (out / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
