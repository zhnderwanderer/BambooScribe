"""Single-CPU audit of archived Otsu masks. Run python -B image_study/qc.py.

All inputs are per-image measurements or pixels. No pair labels or model scores
are used. Nearest-neighbour transport is a geometric reference, not ground truth.
"""

import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_THREAD_LIMIT"] = "1"

import numpy as np
from PIL import Image, ImageOps
from skimage.filters import threshold_otsu
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
VIEWS, CLASSIC, DEST = ROOT / "views", ROOT / "classic", ROOT / "qc"
ARMS = "ABCDEF"
N = 15000
SIDE = 224
AREA = SIDE ** 2
REF = {v: ("D" if v in "DF" else "A") for v in ARMS}
COUNTS = [
    "native_blank", "native_touch", "blank224", "full224", "touch224",
    "new_touch", "cleared_touch", "inverted224", "same_frame_changed",
]
RATES = [
    "native_ink_frac", "ink_frac224", "bbox_long_frac224", "aligned_iou",
    "aligned_miss_frac", "aligned_added_frac", "same_frame_iou", "same_frame_area_delta",
]


def check(ok, info):
    if not ok:
        raise ValueError(info)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tables(stack, folder, v, keys):
    reader = csv.reader(stack.enter_context((folder / f"{v}.csv").open(encoding="utf-8-sig", newline="")))
    check(next(reader) == keys.split(), (folder, v, "CSV schema"))
    return reader


def pixel_stream(stack, v, metadata):
    """Read 50 kB at a time and verify the NPY digest in the same pass."""
    stream = stack.enter_context((VIEWS / f"{v}.npy").open("rb", buffering=2**18))
    version = np.lib.format.read_magic(stream)
    check(version == (1, 0), (v, "unexpected npy version", version))
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    check(shape == (N, SIDE, SIDE) and not fortran and dtype == np.uint8, (v, shape, dtype))
    pos = stream.tell()
    stream.seek(0)
    checksum = hashlib.sha256(stream.read(pos))
    for _ in range(N):
        block = stream.read(AREA)
        checksum.update(block)
        yield np.frombuffer(block, dtype=np.uint8).reshape(SIDE, SIDE)
    check(not stream.read(1) and checksum.hexdigest() == metadata["npy"], (v, "npy digest"))


def edge(a):
    # Match the archive. Corners contribute twice to its border sum and median.
    return np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])


def map_mask(mask):
    src = Image.fromarray(mask.astype(np.uint8))
    canvas = ImageOps.pad(src, (SIDE, SIDE), method=Image.Resampling.NEAREST, color=0)
    return np.asarray(canvas, dtype=bool)


def native_references(raw, original):
    width, height, _, _, border, t, ink, touches = original
    with Image.open(io.BytesIO(raw)) as im:
        a = np.asarray(im.convert("L"))
    check(a.shape == (height, width), a.shape)
    check(int(np.median(edge(a))) == border and threshold_otsu(a) == t < border, "Native threshold")
    m = a <= t
    check(np.count_nonzero(m) == ink and edge(m).any() == touches, "Native mask")
    first = map_mask(m)
    if not ink:
        return {"A": first, "D": first}, max(width, height)
    y, x = np.nonzero(m)
    box_h, box_w = np.ptp(y) + 1, np.ptp(x) + 1
    side = int(np.ceil(max(box_h, box_w) / 0.80))
    top = (y.min() + y.max() + 1 - side) // 2
    left = (x.min() + x.max() + 1 - side) // 2
    framed = np.zeros((side, side), dtype=bool)
    check(y.min() >= top and x.min() >= left and y.max() < top + side and x.max() < left + side, side)
    framed[y - top, x - left] = True
    check(np.count_nonzero(framed) == ink, "Mask transport")
    return {"A": first, "D": map_mask(framed)}, side


def infer(a, stored):
    # Same polarity rule as gpu4060/build.py:binary, evaluated afresh on the saved canvas.
    t = threshold_otsu(a)
    inverted = np.median(edge(a)) <= t
    m = a > t if inverted else a <= t
    count = np.count_nonzero(m)
    bound = np.count_nonzero(edge(m))
    yy, xx = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    box = [yy[0], yy[-1], xx[0], xx[-1]] if count else [-1] * 4
    check([count, bound, *box] == stored, ("classic mask mismatch", count, bound, box, stored))
    span = max(box[1] - box[0], box[3] - box[2]) + 1 if count else 0
    return m, int(t), int(inverted), count, int(bound > 0), span


def overlap(mask, size, ref):
    inter = np.count_nonzero(mask & ref)
    total = np.count_nonzero(ref)
    union = size + total - inter
    return (inter / union if union else 1.0,
            (total - inter) / max(total, 1), (size - inter) / max(size, 1))


def inspect(stack, writer):
    scripts = [sha(ROOT / f) for f in ("render_views.py", "classic_views.py")]
    originals = ROOT.parent / "assets/bundle/glyphs.zip"
    origin_hash = sha(originals)
    archive = stack.enter_context(zipfile.ZipFile(originals))
    native, classic, canvases = {}, {}, {}
    for v in ARMS:
        meta = json.loads((VIEWS / f"{v}.json").read_text())
        desc = json.loads((CLASSIC / f"{v}.json").read_text())
        check(meta["source"] == origin_hash and meta["view"] == v and meta["images"] == N, v)
        check(meta == desc["source"] and [meta["script"], desc["program"]] == scripts, v)
        native[v] = tables(stack, VIEWS, v, "image_id width height new_width new_height border otsu ink_pixels edge_touch")
        classic[v] = tables(stack, CLASSIC, v, "image_id ink border_ink y0 y1 x0 x1")
        canvases[v] = pixel_stream(stack, v, meta)
    store = np.empty((len(ARMS), N, len(COUNTS + RATES)), dtype=np.float64)
    seen = set()
    for row in range(N):
        reference = {}
        for j, v in enumerate(ARMS):
            uid, *cols = next(native[v])
            info = list(map(int, cols))
            uid224, *saved = next(classic[v])
            check(uid == uid224, (v, uid, uid224))
            if v == "A":
                check(uid not in seen, uid)
                seen.add(uid)
                first_uid, base = uid, info
                refs, side = native_references(archive.read(uid + ".png"), base)
            width, height, w2, h2, _, _, raw_count, raw_touch = info
            check(uid == first_uid and info[:2] == base[:2] and info[4:] == base[4:], (v, uid, "native"))
            anchor = REF[v]
            check((w2, h2) == ((side, side) if anchor == "D" else (width, height)), (v, uid, "frame"))
            m, cutoff, inverse, ink, touch, span = infer(next(canvases[v]), list(map(int, saved)))
            if anchor == v:
                reference[v] = (m, ink)
            same_frame, same_count = reference[anchor]
            mapped = refs[anchor]
            iou, miss, added = overlap(m, ink, mapped)
            same_iou = overlap(m, ink, same_frame)[0]
            flags = [
                int(not raw_count), raw_touch, int(ink == 0), int(ink == AREA), touch,
                int(touch and not raw_touch), int(raw_touch and not touch), inverse, int(same_iou < 1.0),
            ]
            ratios = [raw_count / (width * height), ink / AREA, span / SIDE, iou, miss, added,
                      same_iou, (ink - same_count) / AREA]
            store[j, row] = flags + ratios
            writer.writerow([uid, v, anchor, raw_count, int(np.count_nonzero(mapped)), cutoff, ink,
                             *flags, *(f"{val:.7f}" for val in ratios)])
        if (row + 1) % 3000 == 0:
            print("Verified masks", row + 1, "per view", flush=True)
    for v in ARMS:
        for stream in (native[v], classic[v], canvases[v]):
            check(next(stream, None) is None, (v, "extra rows"))
    return store


def summary(values):
    cols = [f"{k}_{s}" for k in RATES for s in ("p05", "median", "p95")]
    with (DEST / "summary.csv").open("w", encoding="utf8", newline="") as file:
        w = csv.writer(file)
        w.writerow(["view", "same_frame_reference", "images", *COUNTS, *cols])
        for view, table in zip(ARMS, values, strict=True):
            counts = table[:, :len(COUNTS)].sum(0).astype(int)
            quant = np.quantile(table[:, len(COUNTS):], [0.05, 0.50, 0.95], axis=0).T
            w.writerow([view, REF[view], N, *counts, *(f"{x:.7f}" for x in quant.flat)])


def glossary():
    fields = [
        ("scope", "每个版本覆盖同一批 15000 张字图。逐图表按图和版本排列。汇总表中的计数单位是图，分数在逐图计算后取第5、50、95百分位，无百分号。"),
        ("native", "原始文件上的 Otsu 前景掩膜，各版本 views/*.csv 均记录处理前数值。native_ink_frac 以原图长宽乘积作分母。"),
        ("aligned_pixels", "按实际画布变换搬运原始掩膜并以最近邻缩放至 224 方图所得的前景像素数。D、F 按原掩膜框重构画布，其他版直接等比补边。"),
        ("cutoff224", "在保存的 224 灰度图上重新计算的 Otsu 阈值。inverted224 表示边缘灰度中位数不高于阈值，此时采用亮前景。"),
        ("blank224, full224", "重阈值后无前景或全图均为前景。native_blank 表示原始掩膜无前景。"),
        ("native_touch, touch224", "任一前景像素接触原始图边缘或 224 图边缘。边界求和按原脚本重复计角点，仅判断有无触边。"),
        ("new_touch, cleared_touch", "原图不触边而 224 图触边的图数，以及相反情况。补边和重构画布可改变触边状态，不能据此判定笔画被截断或修复。"),
        ("ink_frac224, bbox_long_frac224", "224 掩膜前景像素占整幅面积比例，以及掩膜外接框长边与 224 的比值。不同画布的墨占比不可直接当作墨迹保留率。"),
        ("aligned_iou", "重阈值掩膜与几何对齐的原始掩膜的交集面积除以并集面积。"),
        ("aligned_miss_frac", "对齐参考中有而重阈值掩膜中无的面积，除以对齐参考面积。"),
        ("aligned_added_frac", "重阈值掩膜中有而对齐参考中无的面积，除以重阈值掩膜面积。"),
        ("same_frame_reference", "画布相同的版本间比较。A、B、C、E 以 A 为参考。D、F 以 D 为参考。A 与 D 的该项均是自比较。"),
        ("same_frame_changed, same_frame_iou", "相对同画布参考改变至少一个像素的图数，以及两掩膜的交并比。"),
        ("same_frame_area_delta", "重阈值掩膜面积减同画布参考面积，除以 224 的平方。"),
        ("limitations", "原始前景未经人工逐像素标注。插值、补边、重阈值、背景和笔画灰度变化都能改变结果。差异不能解释为真实笔画损失率。未使用训练、验证或测试指标。"),
    ]
    with (DEST / "fields.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["field", "definition"])
        writer.writerows(fields)


def main():
    DEST.mkdir(exist_ok=True)
    with ExitStack() as stack:
        file = stack.enter_context((DEST / "per_image.csv").open("w", encoding="utf8", newline=""))
        writer = csv.writer(file)
        writer.writerow(["image_id", "view", "same_frame_reference", "native_pixels",
                         "aligned_pixels", "cutoff224", "ink224", *COUNTS, *RATES])
        values = inspect(stack, writer)
    summary(values)
    glossary()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

