"""Join later pair paths to the earlier public image tree; verify pixels with Pillow."""

import argparse
import csv
import io
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import PurePosixPath, PureWindowsPath

from PIL import Image

from audit_manifest import ROOT, read_rows


HISTORY = "8bfcc7a9f35b9bfc537a5c0041637e1578db2670"
IMAGE_ROOT = "data/BambooSlipsDataset/"


def inspect_image_tree(repo):
    listing = subprocess.check_output(["git", "-C", repo, "ls-tree", "-rz", HISTORY, IMAGE_ROOT])
    images = {}
    for record in listing.rstrip(b"\0").split(b"\0"):
        meta, raw_path = record.split(b"\t", 1)
        path = raw_path.decode("utf-8")
        if path.endswith(".png"):
            images[path] = meta.split()[-1].decode("ascii")
    state = {}
    with subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as batch:
        for blob in sorted(set(images.values())):
            batch.stdin.write(blob.encode("ascii") + b"\n")
            batch.stdin.flush()
            _, kind, size = batch.stdout.readline().split()
            if kind != b"blob":
                raise ValueError(f"Unexpected git object: {blob}")
            raw = batch.stdout.read(int(size))
            if batch.stdout.read(1) != b"\n":
                raise ValueError("Truncated git output")
            if not raw:
                state[blob] = "empty"
                continue
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    if image.format != "PNG":
                        raise ValueError(f"Unexpected format: {image.format}")
                state[blob] = "decoded"
            except (OSError, ValueError):
                state[blob] = "undecodable"
        batch.stdin.close()
    return images, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Local clone of dimiliakop/ScribeVerification with full history")
    args = parser.parse_args()
    images, state = inspect_image_tree(args.repo)
    pairs = list(read_rows())
    paths = {row[column] for row in pairs for column in ("path1", "path2")}
    index = defaultdict(list)
    prefixes = defaultdict(set)
    for path in sorted(images):
        split, author, filename = PurePosixPath(path).parts[-3:]
        index[(split, author.casefold(), filename)].append(path)
        prefixes[author.casefold()].add(re.sub(r"\d+\.png$", "", filename))
    manifest = {}
    for path in sorted(paths):
        top, split, author, filename = PureWindowsPath(path).parts
        if (top, split) != ("data", "test"):
            raise ValueError(f"Unexpected path: {path}")
        candidates = index.get((split, author.casefold(), filename), [])
        matched = candidates[0] if len(candidates) == 1 else ""
        if matched:
            match = "exact" if PurePosixPath(matched).parent.name == author else "case_only"
        else:
            match = "missing" if not candidates else "ambiguous"
        obj = images.get(matched, "")
        manifest[path] = {
            "manifest_path": path, "scribe": author, "match": match,
            "historical_path": matched, "git_blob": obj, "pixel_status": state.get(obj, match),
        }
    with (ROOT / "historical_path_matches.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(manifest.values()))))
        writer.writeheader()
        writer.writerows(manifest.values())
    available = {p for p, item in manifest.items() if item["pixel_status"] == "decoded"}
    unique_pairs = defaultdict(set)
    endpoint_counts = defaultdict(Counter)
    for row in pairs:
        a, b = row["path1"], row["path2"]
        count = int(a in available) + int(b in available)
        kind = "positive" if int(row["label"]) else "negative"
        endpoint_counts[kind][count] += 1
        if count == 2:
            unique_pairs[kind].add(tuple(sorted((a, b))))
    summary = {
        "historical_image_commit": HISTORY,
        "tree_pixel_status": {
            part: dict(Counter(state[blob] for path, blob in images.items()
                               if PurePosixPath(path).parts[-3] == part))
            for part in ("train", "test")
        },
        "manifest_path_match": dict(Counter(item["match"] for item in manifest.values())),
        "manifest_path_pixel_status": dict(Counter(item["pixel_status"] for item in manifest.values())),
        "matched_pairs_by_number_of_decodable_endpoints": endpoint_counts,
        "unique_unordered_pairs_with_two_decodable_endpoints": {
            label: len(keys) for label, keys in unique_pairs.items()
        },
        "filename_prefixes_by_scribe_lowercase": {k: sorted(v) for k, v in sorted(prefixes.items())},
    }
    (ROOT / "historical_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
