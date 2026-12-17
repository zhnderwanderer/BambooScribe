"""Recheck Shi Zhenying (2018) against the pinned CHUBS release.

    python verify_shi.py                      # replay saved scores and source checks
    python verify_shi.py --recompute          # use local images, SHA-256 checked
    python verify_shi.py --fetch --recompute  # fetch missing images and recompute

All I/O is relative to the supplied paths. The original data never change.
"""

import argparse
import csv
import hashlib
import os
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
NUMBERING = "07A-11-30"
# Prior Codex comparison, not adjudication by an independent paleographer.
MISMATCH = {
    "07A-02-05": "作者图为天，CHUBS为乃，横笔及下方形态明显不同",
    "07A-02-07": "作者图为交叉长笔，CHUBS为心，中央弧线与下方圈形不符",
    "07A-02-11": "作者图有贯穿中竖和上部闭合结构，CHUBS为也，下方为长横，不符",
}
EXAMINED = {
    "07D-10-02": "不，顶部短横、中竖下方墨团及左侧纵向缺墨吻合",
    "07D-45-34": "不，右侧断笔、左下斜长笔及中竖末端吻合",
    "07D-41-29": "不，弧形上横、右下分叉、中竖末端吻合",
    "07D-44-33": "是，右上两条封闭横区、左侧断墨、底横吻合",
    "07D-38-04": "而，左侧两折竖笔及右下弯折长笔吻合",
    "07D-37-31": "頂部重叠横画、左下三垂笔和右侧曲线吻合",
    "07D-23-07": "左上交叠斜画、右上弯笔、下方断墨及长竖吻合",
    "07C-08-03": "左侧多道斜笔、右上纵笔、下方断墨位置吻合，裁片下另有墨点",
    "07D-12-26": "左侧折笔、中央两道曲笔和左长右短的下横吻合",
    "07A-02-18": "女，右上闭合三角、左侧粗笔、右下渐细斜笔吻合",
    "07A-04-23": "女，左竖与上横相交，左下回勾和长斜笔走势吻合",
    "07D-20-02": "左侧斜折笔、上端分岔与右部多折、底横轮廓吻合",
    "07C-06-29": "左上墨团、右上半圆钩、下部横笔与弧形底横吻合",
    "07A-01-10": "上部闭合三角、右下短分叉、左下断墨吻合",
    "07B-04-35": "左侧三短横与末端竖细笔、右部交叉斜画吻合",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def normalized(path):
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter, label

    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=float)
    fg, paper = np.quantile(g, (0.02, 0.80))
    ink = np.clip((paper - g) / (paper - fg), 0, 1)
    comp, _ = label(ink > 0.44, structure=np.ones((3, 3)))
    size = np.bincount(comp.ravel())
    size[0] = 0
    y, x = np.where((size >= max(3, size.max() * 0.05))[comp])
    crop = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
    im = Image.fromarray(crop.astype("float32"))
    v = np.asarray(im.resize((44, 56), Image.Resampling.BILINEAR))
    v = gaussian_filter(v, 1.1)
    v -= v.mean()
    return v / np.linalg.norm(v)


def compare(rows, cache):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import numpy as np

    names = list(dict.fromkeys(n for r in rows.values() for n in r["illustration"].split("|")))
    a = np.stack([normalized(cache / "originals" / (uid + ".png")) for uid in rows])
    b = np.stack([normalized(cache / "figures" / n) for n in names])
    scores = np.full((len(rows), len(names)), -1.0)
    padded = np.pad(b, ((0, 0), (3, 3), (3, 3)))
    for i in range(7):
        for j in range(7):
            shifted = padded[:, i : i + 56, j : j + 44].reshape(len(b), -1)
            np.maximum(scores, a.reshape(len(a), -1) @ shifted.T, out=scores)
    out = []
    for i, (uid, r) in enumerate(rows.items()):
        indices = [names.index(n) for n in r["illustration"].split("|")]
        best = max(indices, key=lambda n: scores[i, n])
        value = scores[i, best]
        all_scores = "|".join(f"{scores[i, j]:.4f}" for j in indices)
        scores[i, indices] = -1
        rival = np.argmax(scores[i])
        gap = value - scores[i, rival]
        out.append(
            {
                "image_id": uid,
                "source": names[best],
                "glyph": r["glyph"],
                "similarity": round(float(value), 4),
                "other": round(float(scores[i, rival]), 4),
                "other_file": names[rival],
                "delta": round(float(gap), 4),
                "all_scores": all_scores,
            }
        )
    return out


def check_images(catalog, rows, cache):
    for c in catalog:
        uid = c["image_id"]
        photos = rows[uid]["illustration"].split("|")
        hashes = c["src_hashes"].split("|")
        assert len(photos) == len(hashes)
        check = [(cache / "figures" / n, h) for n, h in zip(photos, hashes)]
        check.append((cache / "originals" / (uid + ".png"), c["sha256"]))
        for path, expected in check:
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed file: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    indices = [base / "data/scribe_evidence/shi_examples.csv" for base in BASE.parents]
    p.add_argument(
        "--index",
        type=Path,
        default=next((f for f in indices if f.is_file()), BASE / "shi_examples.csv"),
    )
    p.add_argument("--output", type=Path, default=BASE)
    p.add_argument("--cache", type=Path, default=BASE)
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    candidates = [r for r in read(a.index) if r["image_id"]]
    rows = {r["image_id"]: r for r in candidates}
    catalog = read(BASE / "catalog.csv")
    assert len(rows) == len(candidates) == len(catalog) == 401
    assert set(rows) == {r["image_id"] for r in catalog}
    for c in catalog:
        uid = c["image_id"]
        assert c["zip_path"].endswith("_" + uid + ".png")
        assert c["zip_path"].split("/")[1] == rows[uid]["glyph"]
    if a.fetch:
        from fetch_shi import fetch

        fetch(catalog, rows, a.cache)
    if a.recompute or a.fetch:
        check_images(catalog, rows, a.cache)
    if a.recompute:
        scores = compare(rows, a.cache)
        write(a.output / "scores401.csv", scores)
    else:
        scores = read(BASE / "scores401.csv")
    assert len(scores) == 401 and {r["image_id"] for r in scores} == set(rows)
    added, kept, audit, excluded = [], [], [], []
    for match in sorted(scores, key=lambda s: s["image_id"]):
        uid = match["image_id"]
        r = rows[uid]
        assert match["source"] in r["illustration"].split("|")
        previous = r["status"] == "坐标与释字吻合"
        strong = float(match["similarity"]) >= 0.80 and float(match["delta"]) >= 0.04
        if uid == NUMBERING:
            reason, verdict = "原文用来解释编号，排除", "exclude"
        elif uid in MISMATCH:
            reason, verdict = MISMATCH[uid], "exclude"
        elif strong:
            reason, verdict = "全字形相关度及与次位之差均达阈值", "automatic"
        elif uid in EXAMINED:
            reason, verdict = EXAMINED[uid], "visual"
        else:
            raise ValueError(f"New unresolved record {uid}")
        details = {
            "image_id": uid,
            "previous": int(previous),
            "glyph": r["glyph"],
            "locator": r["original_ref"],
            "source": match["source"],
            "similarity": match["similarity"],
            "delta": match["delta"],
            "result": verdict,
            "reason": reason,
        }
        audit.append(details)
        if verdict == "exclude":
            excluded.append(details)
            continue
        group = "A" if uid[:3] in ("07A", "07B") else "B"
        evidence = "整字图形匹配" if verdict == "automatic" else "整字图形目视吻合"
        row = {
            "image_id": uid,
            "source_group": "yue_shi2018:" + group,
            "printed": r["glyph"],
            "locator": r["original_ref"] + " " + match["source"] + " " + r["section"],
            "method": evidence + "，释字按CHUBS",
            "url": r["source_url"],
            "grade": "direct",
        }
        (kept if previous else added).append(row)
    assert len(added) == 220 and len(kept) == 177
    assert not {r["image_id"] for r in added} & {r["image_id"] for r in kept}
    for filename, data in (("added", added), ("kept", kept), ("checks", audit), ("excluded", excluded)):
        write(a.output / (filename + ".csv"), data)
    print(Counter((r["previous"], r["result"]) for r in audit))


if __name__ == "__main__":
    main()
