"""核对后续研究的固定配对清单。命令：python3 audit_manifest.py"""

import csv
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parent
REPO = "dimiliakop/ScribeVerification"
COMMIT = "9fdec18844e77794de808eddd0d5a2c8043b176b"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/test_pairs.csv"
SHA256 = "d342b914ffc20a801e45b878e19b655f67075a3ed6f7ccea55f8e355f9b59b96"
# Published test-image counts in Wang et al., Table 2.
PUBLISHED = {
    "Yin Zhi": 852, "Guan Zhong": 377, "Huang Men": 1071,
    "Shi Fa": 420, "Bao Xun": 40, "Cheng Wu": 53, "Chu Ju": 111,
    "Liang Chen": 71, "Bie Gua": 8, "Feng Xu Zhi Ming": 40, "Ming Xun": 107,
}


def read_rows():
    path = ROOT / "test_pairs.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        data = subprocess.check_output([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--max-time", "90", "--retry", "2", URL,
        ])
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"配对清单 SHA256 与指定版本不一致：{path}")
    if not path.exists():
        path.write_bytes(data)
    return csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))


def summarize_pairs(counts):
    largest = max(counts.values())
    example = min(pair for pair, count in counts.items() if count == largest)
    return {
        "rows": sum(counts.values()),
        "unique_unordered_pairs": len(counts),
        "rows_beyond_first_occurrence": sum(counts.values()) - len(counts),
        "distinct_pairs_repeated": sum(count > 1 for count in counts.values()),
        "max_occurrences": largest,
        "one_pair_with_max_occurrences": list(example),
    }


def main():
    files = defaultdict(set)
    by_label = {0: Counter(), 1: Counter()}
    by_writer = defaultdict(lambda: {0: Counter(), 1: Counter()})
    ordered = Counter()
    self_pairs = 0
    mismatches = 0
    for row in read_rows():
        a, b = row["path1"], row["path2"]
        label = int(row["label"])
        scribe_a = PureWindowsPath(a).parent.name
        scribe_b = PureWindowsPath(b).parent.name
        files[scribe_a].add(a)
        files[scribe_b].add(b)
        self_pairs += a == b
        mismatches += (scribe_a == scribe_b) != label
        pair = tuple(sorted((a, b)))
        by_label[label][pair] += 1
        ordered[(a, b)] += 1
        for scribe in {scribe_a, scribe_b}:
            by_writer[scribe][label][pair] += 1
    if set(files) != set(PUBLISHED):
        raise ValueError("书手目录与表 2 的书手列表不匹配")

    summary = {
        "source_url": URL,
        "sha256": SHA256,
        "manifest_bytes": (ROOT / "test_pairs.csv").stat().st_size,
        "image_bytes_in_manifest": 0,
        "rows": ordered.total(),
        "unique_ordered_pairs": len(ordered),
        "unique_unordered_pairs": sum(map(len, by_label.values())),
        "unique_paths": sum(map(len, files.values())),
        "self_pairs": self_pairs,
        "mismatches_against_parent_directory": mismatches,
        "same_scribe": summarize_pairs(by_label[1]),
        "different_scribe": summarize_pairs(by_label[0]),
        "published_wang_table2_test_images": sum(PUBLISHED.values()),
        "published_wang_table2_url": "https://www.nature.com/articles/s40494-026-02416-8/tables/2",
        "per_writer_negative_count_rule": "Count a negative pair for each of its endpoint scribes.",
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    writer_rows = []
    for writer, published in PUBLISHED.items():
        n = len(files[writer])
        item = {
            "scribe": writer, "table2_test_images": published, "distinct_manifest_paths": n,
            "distinct_paths_minus_published_count": n - published,
        }
        for label, kind in [(1, "positive"), (0, "negative_touching_scribe")]:
            item.update({
                f"{kind}_{field}": value
                for field, value in summarize_pairs(by_writer[writer][label]).items()
                if field != "one_pair_with_max_occurrences"
            })
        writer_rows.append(item)
    with (ROOT / "by_scribe.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(writer_rows[0]))
        writer.writeheader()
        writer.writerows(writer_rows)


if __name__ == "__main__":
    main()
