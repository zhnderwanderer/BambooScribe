"""Handwriting statistics from the shape of the ink, independent of its grey level."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from .experiment import digest, read_table, write_json


def distribution(values, bins, upper):
    counts = np.histogram(np.minimum(values, upper), bins=bins, range=(0, upper))[0]
    return np.sqrt(counts / max(1, counts.sum()))


def contour_features(mask):
    # Closed contours. For every pivot, measure the two arms at several spans.
    contours = find_contours(np.pad(mask, 1), .5)
    blocks = []
    for step in (3, 7, 14, 25):
        rings = [c[:-1] for c in contours if len(c) > 2*step + 1]
        if not rings:
            blocks.append(np.zeros(16*16 + 24))
            continue
        angles = []
        for points in rings:
            arms = np.stack([np.roll(points, shift, axis=0) - points for shift in (step, -step)])
            angles.append(np.arctan2(arms[:, :, 0], arms[:, :, 1]))
        a, b = np.concatenate(angles, axis=1) % (2*np.pi)
        bins = np.floor(np.stack([a, b]) * 8/np.pi).astype(int) % 16
        joint = np.bincount(16*bins[0] + bins[1], minlength=256)
        turn = np.abs(np.angle(np.exp(1j*(a-b))))
        blocks.append(np.r_[np.sqrt(joint/joint.sum()), distribution(turn, 24, np.pi)])
    return np.concatenate(blocks)


def run_lengths(mask):
    delta = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    return np.where(delta == -1)[1] - np.where(delta == 1)[1]


def describe(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    cutoff = threshold_otsu(gray)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    mask = gray <= cutoff if np.median(border) > cutoff else gray > cutoff
    radius = ndimage.distance_transform_edt(mask)
    center = skeletonize(mask)
    widths = radius[center]
    if not len(widths):
        raise ValueError(f"Empty glyph in {path}")
    scale = max(np.median(widths), 1)
    runs = []
    for plane in (mask, mask.T):
        for region in (plane, ~plane):
            lengths = run_lengths(region)
            runs.extend([distribution(lengths, 48, 48), distribution(lengths / scale, 32, 8)])
    runs.extend([distribution(radius[mask], 32, 16), distribution(widths, 32, 16)])
    # Joint width and local boundary orientation around the pen skeleton.
    widths_by_angle = []
    for sigma in (1, 3, 6):
        smooth = ndimage.gaussian_filter(mask.astype(float), sigma)
        dy, dx = np.gradient(smooth)
        xx, xy, yy = [ndimage.gaussian_filter(t, sigma*2)[center] for t in (dx*dx, dx*dy, dy*dy)]
        angle = (.5*np.arctan2(2*xy, xx-yy)) % np.pi
        coherence = np.hypot(xx-yy, 2*xy)/(xx+yy+1e-10)
        for v, upper in [(widths, 15), (widths/scale, 2.5), (coherence, 1)]:
            counts = np.histogram2d(angle, np.minimum(v, upper), bins=(12, 12),
                                    range=((0, np.pi), (0, upper)))[0]
            widths_by_angle.append(np.sqrt(counts.ravel()/len(widths)))
    return contour_features(mask), np.concatenate(runs), np.concatenate(widths_by_angle)


if __name__ == "__main__":
    manifest = Path("splits/archive_pilot/images.csv")
    table = read_table(manifest)
    dest = Path("artifacts/features/style_ink.npz")
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(describe, table.path, chunksize=12))
    arrays = {key: np.asarray(values, dtype=np.float32)
              for key, values in zip(("hinge", "runs", "angle"), zip(*results))}
    temp = dest.with_suffix(".tmp.npz")
    np.savez(temp, image_ids=table.image_id.to_numpy(dtype=str), **arrays)
    temp.replace(dest)
    write_json(dest.with_suffix(".json"), dict(count=len(table), manifest=digest(manifest),
               code=digest(__file__), sha256=digest(dest)))
