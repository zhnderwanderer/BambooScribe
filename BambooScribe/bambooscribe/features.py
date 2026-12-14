"""Deterministic descriptors of a single image. No labels or fitted operations."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage.feature import hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from skimage.morphology import skeletonize

VERSION = "classic-1"
SIDE = 128


def _hist(values, bins, limits):
    counts, _ = np.histogram(values, bins=bins, range=limits)
    return counts / max(1, counts.sum())


def preprocess(path):
    with Image.open(path) as source:
        gray = ImageOps.grayscale(ImageOps.exif_transpose(source))
        w, h = gray.size
        ratio = SIDE / max(w, h)
        gray = np.asarray(gray.resize((max(1, round(w * ratio)), max(1, round(h * ratio))),
                                      Image.Resampling.LANCZOS))
    h, w = gray.shape
    top, left = (SIDE-h)//2, (SIDE-w)//2
    region = np.s_[top:top+h, left:left+w]
    valid = np.zeros((SIDE, SIDE), dtype=bool)
    valid[region] = True
    raw = np.full((SIDE, SIDE), 255, np.uint8)
    raw[region] = gray
    mask = np.zeros_like(valid)
    if gray.max() != gray.min():
        # The border estimates paper polarity independently for each crop.
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        cutoff = threshold_otsu(gray)
        dark_ink = np.median(border) > cutoff
        mask[region] = (gray <= cutoff) if dark_ink else (gray > cutoff)
    else:
        dark_ink = True
    # Explicitly clear padding and retain grayscale variation within the ink.
    strength = np.where(mask, 255-raw if dark_ink else raw, 0).astype(np.uint8)
    return raw, valid, mask, strength


def _shape(mask, valid):
    skeleton = skeletonize(mask)
    skeleton_points = skeleton.sum()
    neighbors = ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                             mode="constant") - skeleton
    width = 2 * ndi.distance_transform_edt(mask)[skeleton]
    components, n_components = ndi.label(mask, np.ones((3, 3), np.uint8))
    area = max(1, int(mask.sum()))
    largest = np.bincount(components.ravel())[1:].max() if n_components else 0
    shape = [area / max(1, valid.sum()) if mask.any() else 0, skeleton_points/SIDE,
             np.sum(skeleton & (neighbors == 1))/max(1, skeleton_points),
             np.sum(skeleton & (neighbors >= 3))/max(1, skeleton_points),
             n_components, largest / area]
    widths = np.quantile(width, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(width) else np.zeros(5)
    # Use three-pixel tangent strides; angles are modulo pi, turns unsigned.
    contours = find_contours(np.pad(mask, 1), 0.5)
    directions, turns = [], []
    for contour in contours:
        tangent = contour[3:] - contour[:-3]
        angles = np.arctan2(tangent[:, 0], tangent[:, 1])
        directions.extend(angles % np.pi)
        changes = angles[3:] - angles[:-3]
        turns.extend(np.abs(np.arctan2(np.sin(changes), np.cos(changes))))
    return np.r_[shape, np.mean(width) if len(width) else 0., widths,
                 _hist(directions, 12, (0, np.pi)), _hist(turns, 8, (0, np.pi))]


def classic_features(path):
    raw, valid, mask, ink = preprocess(Path(path))
    local = ndi.binary_dilation(mask, iterations=2) & valid
    hog_values = hog(ink, orientations=9, pixels_per_cell=(16, 16),
                     cells_per_block=(2, 2), block_norm="L2-Hys")
    texture = []
    for points, radius in ((8, 1), (16, 2)):
        codes = local_binary_pattern(ink, points, radius, method="uniform")
        for row in (0, SIDE//2):
            for col in (0, SIDE//2):
                region = np.s_[row:row+SIDE//2, col:col+SIDE//2]
                texture.extend(_hist(codes[region][local[region]], points+2, (-0.5, points+1.5)))
    # Removing a neighborhood of ink and the image boundary prevents derivatives
    # from encoding ink outlines or the edge of the crop. No mask geometry used.
    remaining = valid & ~ndi.binary_dilation(mask, iterations=4)
    interior = ndi.binary_erosion(remaining, structure=np.ones((3, 3)))
    image = raw.astype(float) / 255
    values = image[remaining]
    energy = np.hypot(ndi.sobel(image, axis=0), ndi.sobel(image, axis=1))[interior]
    background = np.r_[_hist(values, 16, (0, 1)), _hist(energy, 12, (0, 6))]
    return {name: np.asarray(vector, dtype=np.float32) for name, vector in
            (("hog", hog_values), ("lbp", texture), ("shape", _shape(mask, valid)),
             ("background", background))}
