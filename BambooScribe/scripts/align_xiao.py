"""Recompute Xiao Table 1 image matches from local source materials, without labels.
Run as python -m scripts.align_xiao --pdf xiao.pdf --archive glyphs.zip
"""

import argparse
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf
from PIL import Image
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import linear_sum_assignment

from bambooscribe.scribe_expand import DATA, read, read_manifest, table1_inputs, write

PDF_SHA256 = "f2074e270cce080e0ad66701776a35658ed17ef33ece17efa186d537b6cb4bf5"


def read_images(args, uids, archive):
    if args.images:
        raw = {u: (args.images / (u + ".png")).read_bytes() for u in uids}
    else:
        with ZipFile(args.archive) as z:
            names = {}
            for name in z.namelist():
                m = re.fullmatch(r"glyphs/([^/]+)/清華簡_.*_((\d\d[A-Z])-(\d+)-\d+)\.png", name)
                if m:
                    assert m[2] not in names and m[1] == archive[m[2]]["glyph"]
                    names[m[2]] = name
            assert names.keys() == archive.keys()
            raw = {u: z.read(names[u]) for u in uids}
    hashes = {r["image_id"]: r["sha256"] for r in read(DATA / "table1/hashes.csv")}
    if {u: hashlib.sha256(b).hexdigest() for u, b in raw.items()} != hashes:
        raise ValueError("Expected the pinned CHUBS glyphs")
    return raw


def get_cut(pdf, xrefs, i):
    im = Image.open(io.BytesIO(pdf.extract_image(xrefs[i])["image"])).convert("L")
    m = np.asarray(im) < 132
    h, w = m.shape
    # Find the blank band between the figure and its vertical caption.
    hist = np.where(m.sum(axis=1) > 1)[0]
    sep = np.where(np.diff(hist) >= 3)[0]
    sep = [
        (hist[k + 1] - hist[k], int(hist[k]))
        for k in sep
        if 0.205 * h < hist[k] < 0.635 * h and hist[k + 1] < 0.69 * h
    ]
    y = max(sep, key=lambda t: t[0] - 0.085 * abs(t[1] - 0.42 * h))[1] if sep else int(h * 0.48)
    return im.crop((0, 0, w, y + 1))


def norm(im, mode=0):
    g = np.asarray(im.convert("L"), float)
    bg = np.quantile(g, 0.85)
    fg = np.quantile(g, 0.025)
    ink = np.clip((bg - g) / max(1, bg - fg), 0, 1)
    if mode == 1:
        paper = np.maximum(np.quantile(g, 0.82, axis=0), bg - 0.55 * (bg - fg))
        ink = np.clip((paper - g) / max(1, bg - fg), 0, 1)
    comp, _n = label(ink > (0.53 if mode == 1 else 0.43), structure=np.ones((3, 3)))
    size = np.bincount(comp.ravel())
    size[0] = 0
    row, col = np.where((size >= max(3, size.max() * (0.06 if mode == 1 else 0.033)))[comp])
    crop = ink[row.min() : row.max() + 1, col.min() : col.max() + 1]
    v = np.asarray(Image.fromarray(crop.astype("float32")).resize((42, 54), Image.Resampling.BILINEAR))
    v = gaussian_filter(v, 1.05)
    v -= v.mean()
    return v / np.linalg.norm(v)


def corr(a, b):
    out = np.full((len(a), len(b)), -1.0, dtype=np.float32)
    padded = np.pad(b, ((0, 0), (2, 2), (2, 2)))
    for i in range(5):
        for j in range(5):
            np.maximum(
                out,
                a.reshape(len(a), -1) @ padded[:, i : i + 54, j : j + 42].reshape(len(b), -1).T,
                out=out,
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, required=True)
    files = p.add_mutually_exclusive_group(required=True)
    files.add_argument("--archive", type=Path)
    files.add_argument("--images", type=Path)
    p.add_argument("--output", type=Path, default=Path("matches.csv"))
    args = p.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("This script requires the indexed edition of Xiao (2024)")
    tab, groups, c, archive = table1_inputs()
    inventory = {r["image_id"] for r in read_manifest()}
    uids = sorted({u for vs in c.values() for u in vs})
    assert len(uids) == 514
    raw = read_images(args, uids, archive)
    with pymupdf.open(args.pdf) as pdf:
        xrefs = [
            im["xref"]
            for page in list(pdf)[6:11]
            for im in page.get_image_info(xrefs=True)
            if 0 < im["bbox"][0] < page.rect.width
        ]
        assert len(xrefs) == len(tab) == 517
        paper = np.stack([norm(get_cut(pdf, xrefs, i)) for i in range(len(tab))])
    scores = np.maximum.reduce(
        [
            corr(paper, np.stack([norm(Image.open(io.BytesIO(raw[u])), mode) for u in uids]))
            for mode in (0, 1)
        ]
    )
    rows = []
    for key, examples in groups.items():
        cols = [uids.index(u) for u in c.get(key, [])]
        if not cols:
            continue
        sub = scores[np.ix_(examples, cols)]
        x, y = linear_sum_assignment(-sub)
        for a, b in zip(x, y):
            i, j = examples[a], cols[b]
            r = tab[i]
            u = uids[j]
            s = scores[i, j]
            rival = np.delete(scores[i], j).max()
            other = np.delete(scores[:, j], i).max()
            runner = max((scores[i, z] for z in cols if z != j), default=-1)
            rows.append(
                {
                    "image_id": u,
                    "slip": key[0],
                    "glyph": archive[u]["glyph"],
                    "printed": key[1],
                    "page": r["page"],
                    "ordinal": r["ordinal"],
                    "seq": i,
                    "ref": xrefs[i],
                    "match": round(float(s), 4),
                    "margin": round(float(s - rival), 4),
                    "rev_margin": round(float(s - other), 4),
                    "gap_slip": round(float(s - runner), 4) if runner != -1 else "",
                    "status": r["status"],
                    "in15": int(u in inventory),
                    "sha256": hashlib.sha256(raw[u]).hexdigest(),
                }
            )

    write(args.output, rows)
    print(f"{len(rows)} assignments saved to {args.output}")


if __name__ == "__main__":
    main()
