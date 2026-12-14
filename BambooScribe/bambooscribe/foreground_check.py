"""Independent, pre-test duplicate screening after foreground normalization."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.filters import threshold_otsu

from .audit import phash


def canonical(gray):
    x = np.asarray(gray.convert("L"))
    if x.min() == x.max():
        return None
    border = np.r_[x[0], x[-1], x[:, 0], x[:, -1]]
    threshold = threshold_otsu(x)
    ink = (x <= threshold) if np.median(border) > threshold else (x > threshold)
    cc, n = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    if not n:
        return None
    counts = np.bincount(cc.ravel())
    counts[0] = 0
    keep = counts >= max(3, .005 * counts.max())
    mask = keep[cc]
    if not mask.any():
        return None
    y, x = np.where(mask)
    crop = mask[y.min():y.max()+1, x.min():x.max()+1]
    h, w = crop.shape
    ratio = 60 / max(h, w)
    sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
    small = Image.fromarray(crop.astype("uint8") * 255).resize((sw, sh), Image.Resampling.LANCZOS)
    normalized = Image.new("L", (64, 64))
    normalized.paste(small, ((64 - sw) // 2, (64 - sh) // 2))
    bits = np.asarray(normalized) >= 128
    binary = Image.fromarray(bits.astype("uint8") * 255)
    return phash(binary), hashlib.sha256(np.packbits(bits).tobytes()).hexdigest(), bits, w / h


def compare(a, b):
    distance = (a[0] ^ b[0]).bit_count()
    exact = a[1] == b[1]
    intersection = (a[2] & b[2]).sum()
    au, bu = a[2].sum(), b[2].sum()
    iou = intersection / (au + bu - intersection)
    area_ratio = min(au,bu) / max(au,bu)
    aspect_ratio = min(a[3],b[3]) / max(a[3],b[3])
    return {"hamming": distance, "exact_normalized_mask": exact, "iou": iou, "relative_area": area_ratio,
            "relative_aspect": aspect_ratio,
            "geometric_match": bool((exact or distance <= 4) and iou >= .80 and area_ratio >= .80 and aspect_ratio >= .85)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--folds", type=Path, help="Image manifest for annotating edges with their pre-screen split")
    args = cli.parse_args()
    root = args.root
    out = root / "reports/image_audit"
    d = pd.read_parquet(root / "data/processed/metadata.parquet").sort_values("image_id")
    d = d.set_index("image_id")
    # Annotate with the initial split used to discover cross-fold candidates.
    # Their treatment and the final split must not retroactively change the evidence.
    prior = root / "splits/preliminary_full_image_hash/archive_pilot/images.csv"
    folds_file = args.folds or (prior if prior.is_file() else root / "splits/archive_pilot/images.csv")
    folds = pd.read_csv(folds_file, dtype=str).set_index("image_id").split.to_dict()
    posts = defaultdict(list)
    canon, edges = {}, []
    for i, row in d.iterrows():
        with Image.open(root / row.path) as im:
            a = canonical(im)
        if a is None:
            continue
        matches = set()
        for shift in range(0, 64, 13):
            key = (shift, (a[0] >> shift) & 8191)
            matches.update(posts[key])
            posts[key].append(i)
        for j in sorted(matches):
            b = canon[j]
            if (a[0] ^ b[0]).bit_count() > 4 and a[1] != b[1]:
                continue
            scores = compare(a,b)
            edges.append({"image_a": j, "image_b": i, "fold_a": folds.get(j, "excluded"), "fold_b": folds.get(i, "excluded"),
                          "scribe_a": d.at[j, "scribe_id"], "scribe_b": row.scribe_id,
                          "old_group": row.duplicate_group == d.at[j, "duplicate_group"], **scores})
        canon[i] = a
    table = pd.DataFrame(edges)
    table.to_csv(out / "foreground_candidates.csv", index=False)
    print("Canonical foregrounds",len(canon),"edges",len(table),"passing",int(table.geometric_match.sum()), flush=True)
    print(table.groupby(["fold_a","fold_b","geometric_match"]).size().to_string(), flush=True)
    ref = root / "data/reference/wang_fig8.png"
    if hashlib.sha256(ref.read_bytes()).hexdigest() != "b46d585547aa633617758116e6b2a7c002aae38d933272acd0289df16b0fb27f":
        raise ValueError("Unexpected version of Figure 8")
    xs, ys = (0,182,386,590,795,1000), (0,205,409,614)
    rows = []
    with Image.open(ref) as im:
        for i in range(3):
            cs = [canonical(im.crop((xs[j]+2,ys[i]+2,xs[j+1]-2,ys[i+1]-2))) for j in range(5)]
            for j,name in enumerate(["gray_inverse", "crop", "noise", "rotation"]):
                rows.append({"row":i+1,"variant":name,**compare(cs[0],cs[j+1])})
    pd.DataFrame(rows).to_csv(out / "figure8_foreground.csv", index=False)
    for pg, start in enumerate(range(0,len(table),48)):
        block = table.iloc[start:start+48]
        sheet = Image.new("RGB", (960, ((len(block)+5)//6)*102), "white")
        draw = ImageDraw.Draw(sheet)
        for n,(idx,edge) in enumerate(block.iterrows()):
            col, row = n%6*160, n//6*102
            tag = f"{idx+1} {edge.fold_a[:2]}/{edge.fold_b[:2]} {edge.iou:.2f}"
            draw.text((col+2,row+1),tag, fill="black")
            for k,image_id in enumerate((edge.image_a,edge.image_b)):
                with Image.open(root / d.at[image_id,"path"]) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((74,77))
                    sheet.paste(thumb, (col+76*k,row+18))
        sheet.save(out / f"foreground_review_{pg+1}.png", dpi=(300,300))


if __name__ == "__main__":
    main()
