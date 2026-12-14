"""Compare exact image hashes with the independent, character-labelled CHUBS corpus."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps
from skimage.filters import threshold_otsu


ROOT = Path(__file__).resolve().parent
SHA256 = "2933e7e61f0fd0710acecb7e38388cedced21135b53b5b0ccf917ec6157e0a0b"


def pixel_hash(image):
    return hashlib.sha256(f"{image.size}:{image.mode}:".encode() + image.tobytes()).digest()


def fingerprints(raw):
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        gray = ImageOps.grayscale(image)
    result = {
        "file_bytes": hashlib.sha256(raw).digest(),
        "native_gray": pixel_hash(gray),
        "full_gray_128": pixel_hash(gray.resize((128, 128), Image.Resampling.LANCZOS)),
    }
    pixels = np.asarray(gray)
    if pixels.min() == pixels.max():
        return result
    ink = pixels <= threshold_otsu(pixels)
    if min(ink.sum(), (~ink).sum()) < 24:
        return result
    silhouette = Image.fromarray(ink.astype("uint8") * 255)
    box = silhouette.getbbox()
    if min(box[2] - box[0], box[3] - box[1]) < 4:
        return result
    result["bbox_gray_128"] = pixel_hash(gray.crop(box).resize((128, 128), Image.Resampling.LANCZOS))
    result["bbox_binary_128"] = pixel_hash(
        silhouette.crop(box).resize((128, 128), Image.Resampling.NEAREST)
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chubs_zip", type=Path)
    parser.add_argument("historical_images", type=Path, help="Decoded followup/train and followup/test root")
    args = parser.parse_args()
    with args.chubs_zip.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected CHUBS release")
    history = defaultdict(Counter)
    candidates = defaultdict(Counter)
    historical_count = 0
    for path in sorted(args.historical_images.rglob("*.png")):
        raw = path.read_bytes()
        if not raw:
            continue
        result = fingerprints(raw)
        historical_count += 1
        for kind, key in result.items():
            history[kind][key] += 1
    docs = set()
    characters = set()
    totals = Counter()
    chubs_count = 0
    with zipfile.ZipFile(args.chubs_zip) as z:
        for path in z.namelist():
            name = PurePosixPath(path)
            if not (name.name.startswith("清華簡_") and name.suffix == ".png"):
                continue
            chubs_count += 1
            docs.add(name.name.split("_")[1])
            characters.add(name.parent.name)
            for kind, key in fingerprints(z.read(path)).items():
                totals[kind] += 1
                if key in history[kind]:
                    candidates[kind][key] += 1
    out = {
        "chubs_source": "https://huggingface.co/datasets/chen-yingfa/CHUBS/blob/c32ac9e157bf309255a6d22553fddefbac5212e8/glyphs.zip",
        "chubs_sha256": SHA256, "historical_images": historical_count,
        "chubs_tsinghua_pngs": chubs_count, "chubs_manuscript_codes": len(docs),
        "chubs_character_directories": len(characters),
        "exact_hash_overlap": {
            kind: {
                "historical_images_hashable": counts.total(),
                "chubs_images_hashable": totals[kind],
                "distinct_shared_hashes": len(candidates[kind]),
                "one_to_one_shared_hashes": sum(
                    count == 1 and counts[key] == 1 for key, count in candidates[kind].items()
                ),
            }
            for kind, counts in history.items()
        },
    }
    (ROOT / "chubs_overlap.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
