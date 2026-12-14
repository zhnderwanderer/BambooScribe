"""Label-free descriptors of skeleton walks and multiscale ink topology."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from .experiment import digest, read_table, write_json

CACHE = Path("artifacts/features/topology.npz")
MANIFEST = Path("splits/archive_pilot/images.csv")
KEYS = ("walk", "betti", "gray_curve", "euler")
FULL = np.ones((3,3), bool)


def betti(mask):
    """Count 8-connected ink components and bounded 4-connected background components."""
    components = ndi.label(mask, FULL)[1]
    holes = ndi.label(~np.pad(mask, 1))[1] - 1
    return components, holes


def skeleton_walk(mask, radius):
    # Use an undirected skeleton graph, omitting diagonals that short-circuit a corner.
    skel = np.pad(skeletonize(mask), 1)
    y, x = np.nonzero(skel)
    ids = np.full(skel.shape, -1, int)
    ids[y, x] = np.arange(len(x))
    src, dst = [], []
    for dy, dx in ((0,1), (1,0), (1,1), (1,-1)):
        valid = skel[y+dy,x+dx]
        if dx and dy:
            valid &= ~(skel[y+dy,x] | skel[y,x+dx])
        src.extend(np.flatnonzero(valid))
        dst.extend(ids[y[valid]+dy,x[valid]+dx])
    edges = csr_matrix((np.ones(len(src)), (src,dst)), shape=(len(x),len(x)))
    edges = edges + edges.T
    degree = np.asarray(edges.sum(axis=1)).ravel().astype(int)
    # States encode the degree and ink radius of a vertex. Pool transitions over all starts.
    width = radius[y-1,x-1]
    states = np.minimum(degree, 3)*6 + np.digitize(width, [2,3,4.5,6,9])
    start = np.eye(24)[states]
    transition = edges.multiply((1 / np.maximum(1,degree))[:,None]).tocsr()
    walks = start
    parts = [np.sqrt(start.mean(axis=0))]
    for step in range(1,17):
        walks = transition @ walks
        if step in (1,4,16):
            joint = start.T @ walks
            parts.append(np.sqrt(joint.ravel()/max(1,joint.sum())))
    return np.concatenate(parts)


def local_euler(mask):
    # Sample the Euler characteristic of square ink crops at multiple radii.
    features = []
    for side in (8,16,32,64):
        windows = np.lib.stride_tricks.sliding_window_view(mask,(side,side))[::side//2,::side//2]
        # Each crop gets its own exterior when computing Euler contributions.
        patches = windows.reshape(-1,side,side)
        patches = patches[patches.any(axis=(1,2))]
        padded = np.pad(patches.astype(np.int8), ((0,0),(1,1),(1,1)))
        a,b = padded[:,:-1,:-1],padded[:,:-1,1:]
        c,d = padded[:,1:,:-1],padded[:,1:,1:]
        count = a+b+c+d
        diagonal = ((a*d+b*c)>0) & (count==2)
        chi = ((count==1).astype(np.int8) - (count==3) - 2*diagonal).sum(axis=(1,2))//4
        density = np.minimum((patches.mean(axis=(1,2))*8).astype(int),7)
        hist = np.bincount(8*(np.clip(chi,-3,8)+3)+density,minlength=96)
        features.append(np.sqrt(hist/max(1,hist.sum())))
    return np.concatenate(features)


def describe(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    cutoff = threshold_otsu(gray)
    border = np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])
    if np.median(border) <= cutoff:
        gray, cutoff = 255-gray, 254-int(cutoff)
    mask = gray <= cutoff
    if not mask.any() or mask.all():
        raise ValueError(f"No separable ink in {path}")
    inside = ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    outside = ndi.distance_transform_edt(~mask)
    curve = [betti(inside > t) for t in (10,8,6,5,4,3,2,1,0)]
    curve.extend(betti(outside <= t) for t in (1,2,3,4,5,6,8,10,14,20))
    gray_curve = [betti(gray <= t) for t in range(15,255,12)]
    return (skeleton_walk(mask,inside), np.log1p(curve).ravel(),
            np.log1p(gray_curve).ravel(), local_euler(mask))


if __name__ == "__main__":
    table = read_table(MANIFEST)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(describe,table.path,chunksize=12))
    arrays = {k:np.asarray(v,dtype=np.float32) for k,v in zip(KEYS,zip(*rows))}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite topology features")
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez(tmp,image_ids=table.image_id.to_numpy(dtype=str),**arrays)
    tmp.replace(CACHE)
    write_json(CACHE.with_suffix(".json"),dict(manifest=digest(MANIFEST),sha256=digest(CACHE),
               code=digest(__file__),shapes={k:list(v.shape) for k,v in arrays.items()}))
