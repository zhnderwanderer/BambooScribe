import csv
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageOps

from bambooscribe.audit import audit_images, read_images


def test_audit_deduplication_and_unknown_lineage(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8))
    image.save(raw / "a.png")
    shutil.copyfile(raw / "a.png", raw / "copy.png")
    ImageOps.invert(image).save(raw / "inverse.png")
    rows = [("a", "a.png", ""), ("c", "copy.png", "0"), ("i", "inverse.png", "true")]
    with (raw / "labels.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "path", "is_augmented", "scribe_id"])
        writer.writerows([(*r, "test label") for r in rows])
    meta = pd.read_parquet(audit_images(raw / "labels.csv", tmp_path)).set_index("image_id")
    assert meta.duplicate_group.nunique() == 1
    assert meta.sha256.nunique() == 2
    assert pd.isna(meta.loc["a", "is_augmented"])
    assert meta.loc["i", "is_augmented"]
    assert not meta.loc["c", "is_augmented"]
    assert meta.character_id.isna().all()
    dup = pd.read_csv(tmp_path / "reports/image_audit/duplicate_candidates.csv")
    assert set(dup.kind) == {"phash_gray_inverse", "exact"}


def test_audit_rejects_paths_outside_raw(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    Image.new("L", (8, 8)).save(tmp_path / "outside.png")
    labels = raw / "labels.csv"
    labels.write_text("path,scribe_id\n../../outside.png,s1\n")
    with pytest.raises(ValueError, match="outside raw"):
        read_images(labels, tmp_path)
