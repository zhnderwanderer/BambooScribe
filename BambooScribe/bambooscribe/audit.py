"""Audit original files against documented labels, or check the upstream mirrors."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .sources import check_sources

OPTIONAL = ("character_id", "manuscript_id", "slip_id", "source_group", "original_image_id",
            "official_split", "source_split", "label_source")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


def phash(gray):
    import numpy as np
    from PIL import Image
    from scipy.fft import dctn

    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    coefficients = dctn(small, type=2)[:8, :8]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def candidate_groups(rows):
    """All hashes at Hamming distance <= 4 must agree in at least one of five disjoint bands."""
    parent = list(range(len(rows)))
    postings = defaultdict(set)
    seen_bytes = {}
    edges = []

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        hashes = [int(row["phash"], 16), int(row["inverted_phash"], 16)]
        candidates = set()
        # Index original hashes, query with both polarities to include intensity inversion.
        for h in hashes:
            for shift in range(0, 64, 13):
                candidates.update(postings[(shift, h >> shift & 8191)])
        byte_match = seen_bytes.get(row["sha256"])
        if byte_match is not None:
            candidates.add(byte_match)
        for j in sorted(candidates):
            other = rows[j]
            h = int(other["phash"], 16)
            regular, inverted = [(h ^ candidate).bit_count() for candidate in hashes]
            distance = min(regular, inverted)
            exact = row["sha256"] == other["sha256"]
            if not exact and distance > 4:
                continue
            kind = "exact" if exact else ("phash" if regular <= inverted else "phash_gray_inverse")
            edges.append((other["image_id"], row["image_id"], kind, distance, other["scribe_id"] != row["scribe_id"]))
            parent[root(i)] = root(j)
        for shift in range(0, 64, 13):
            postings[(shift, hashes[0] >> shift & 8191)].add(i)
        seen_bytes[row["sha256"]] = i
    leaders = {}
    for i, row in enumerate(rows):
        group = root(i)
        leaders[group] = min(leaders.get(group, row["image_id"]), row["image_id"])
    for i, row in enumerate(rows):
        row["duplicate_group"] = "dup-" + leaders[root(i)]
    return edges


def sample_sheet(frame, root, path):
    import numpy as np
    from PIL import Image, ImageDraw

    groups = list(frame.groupby("scribe_id", sort=True))
    rng = np.random.default_rng(42)
    sheet = Image.new("RGB", (540, len(groups) * 132), "white")
    draw = ImageDraw.Draw(sheet)
    selection = []
    for i, (scribe, subset) in enumerate(groups):
        # Numeric legend keeps rendering portable when system fonts lack ancient Chinese glyphs.
        draw.text((8, i * 132 + 4), f"Group {i + 1}  (n={len(subset)})", fill="black")
        for j, pos in enumerate(rng.choice(len(subset), min(len(subset), 5), replace=False)):
            row = subset.iloc[pos]
            with Image.open(root / row.path) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((98, 100))
                sheet.paste(thumb, (j * 106 + 6, i * 132 + 24))
            selection.append({"row": i + 1, "column": j + 1, "scribe_id": scribe, "image_id": row.image_id})
    sheet.save(path / "contact_sheet.png", dpi=(300, 300))
    import pandas as pd
    pd.DataFrame(selection).to_csv(path / "contact_sheet_key.csv", index=False)


def read_images(labels, root):
    import pandas as pd
    from PIL import Image, ImageOps

    raw = (root / "data/raw").resolve()
    table = pd.read_csv(labels, dtype=str, keep_default_na=False)
    if table.empty or not {"path", "scribe_id"} <= set(table.columns):
        raise ValueError("A nonempty label CSV with path and scribe_id is required")
    rows, paths, identifiers = [], set(), set()
    for entry in table.to_dict("records"):
        entry = {key: value.strip() for key, value in entry.items()}
        path = (raw / entry["path"]).resolve()
        if not path.is_relative_to(raw) or path in paths or not path.is_file():
            raise ValueError(f"Missing, duplicate or outside raw: {entry['path']}")
        paths.add(path)
        relative = path.relative_to(raw).as_posix()
        image_id = entry.get("image_id") or hashlib.sha256(relative.encode()).hexdigest()[:24]
        if not entry["scribe_id"] or image_id in identifiers:
            raise ValueError(f"Missing scribe_id or duplicate image_id in {relative}")
        identifiers.add(image_id)
        aug = entry.get("is_augmented", "").lower()
        if aug not in {"", "true", "false", "1", "0"}:
            raise ValueError(f"Invalid is_augmented for {image_id}: {aug!r}")
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Multiple frames require individual image records: {relative}")
            gray = image.convert("L")
            rows.append({"image_id": image_id, "path": path.relative_to(root).as_posix(), "scribe_id": entry["scribe_id"],
                         **{k: entry.get(k) or None for k in OPTIONAL}, "sha256": checksum,
                         "width": image.width, "height": image.height, "mode": image.mode,
                         "gray_min": gray.getextrema()[0], "gray_max": gray.getextrema()[1],
                         "phash": f"{phash(gray):016x}", "inverted_phash": f"{phash(ImageOps.invert(gray)):016x}",
                         "is_augmented": None if aug == "" else aug in {"true", "1"}})
    unlisted = sorted(path.relative_to(raw).as_posix() for path in raw.rglob("*")
                      if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.resolve() not in paths)
    return sorted(rows, key=lambda r: r["image_id"]), unlisted


def audit_images(labels, root):
    import pandas as pd

    root = root.resolve()
    rows, unlisted = read_images(labels, root)
    edges = candidate_groups(rows)
    frame = pd.DataFrame(rows)
    frame["is_augmented"] = frame.is_augmented.astype("boolean")
    reports = root / "reports/image_audit"
    reports.mkdir(parents=True, exist_ok=True)
    data = root / "data/processed"
    data.mkdir(parents=True, exist_ok=True)
    for unit in ("source_group", "manuscript_id", "slip_id", "character_id", "official_split"):
        table = frame.groupby(["scribe_id", unit], dropna=False).size().rename("images").reset_index()
        table.to_csv(reports / f"scribe_by_{unit}.csv", index=False)
    pd.DataFrame(edges, columns=["image_a", "image_b", "kind", "hamming", "different_scribe_label"]).to_csv(
        reports / "duplicate_candidates.csv", index=False)
    pd.DataFrame({"unlisted_path": unlisted}).to_csv(reports / "unlisted_images.csv", index=False)
    summary = {"image_records": len(frame), "distinct_scribes": frame.scribe_id.nunique(),
               "distinct_byte_hashes": frame.sha256.nunique(), "candidate_components": frame.duplicate_group.nunique(),
               "candidate_edges": len(edges), "cross_label_edges": sum(edge[-1] for edge in edges),
               "sources_per_scribe": frame.groupby("scribe_id").source_group.nunique().to_dict(),
               "missing_values": frame.isna().sum().to_dict(), "unlisted_image_files": len(unlisted),
               "physical_dimensions": {k: [int(frame[k].min()), int(frame[k].max())] for k in ["width", "height"]},
               "modes": frame["mode"].value_counts().to_dict(),
               "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest()}
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample_sheet(frame, root, reports)
    target = data / "metadata.parquet"
    frame.to_parquet(target.with_suffix(".tmp.parquet"), index=False)
    target.with_suffix(".tmp.parquet").replace(target)
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--labels", type=Path, help="CSV of paths relative to data/raw and documented scribe identities")
    action.add_argument("--check-sources", action="store_true", help="probe the official repository's published links")
    cli.add_argument("--root", type=Path, default=Path.cwd(), help="project root (default current directory)")
    args = cli.parse_args()
    result = check_sources(args.root.resolve()) if args.check_sources else audit_images(args.labels, args.root)
    print(result)


if __name__ == "__main__":
    main()
