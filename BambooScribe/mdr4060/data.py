"""Use the exact CHUBS-15k v1 manifests. No DINO or pair-training files needed."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = (42, 123, 2026)
BATCH = 64


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifests(folder):
    lock = json.loads((HERE / 'checksums.json').read_text())
    for name, digest in lock.items():
        if sha(folder / name) != digest:
            raise ValueError(f'Invalid CHUBS-15k file: {name}')

    def read(name):
        with (folder / name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    rows = read('images.csv')
    ids = {r['image_id']: i for i, r in enumerate(rows)}
    if len(ids) != 15000 or len(rows) != len(ids):
        raise ValueError('Unexpected image count')
    slips = {}
    for r in rows:
        if slips.setdefault(r['slip_id'], r['split']) != r['split']:
            raise ValueError('Shared slip between splits')
    writers, labels = np.unique([r['scribe_id'] for r in rows], return_inverse=True)
    split = np.array([r['split'] for r in rows])
    parts = {name: np.flatnonzero(split == name) for name in ('train', 'val', 'test')}
    if [len(a) for a in parts.values()] != [10528, 2236, 2236] or len(writers) != 11:
        raise ValueError('Unexpected split or class count')
    pairs = {}
    for name, n in [('val', 1200), ('test', 2400)]:
        data = read(name + '.csv')
        a, b, y = np.array([(ids[r['image_a']], ids[r['image_b']], int(r['label']))
                            for r in data], dtype=np.int64).T
        if not (len(data) == n and y.sum() == n // 2 and len(set(zip(a, b))) == n
                and np.all(a < b) and np.all(split[a] == name) and np.all(split[b] == name)
                and np.array_equal(labels[a] == labels[b], y)):
            raise ValueError(f'Bad {name} pairs')
        pairs[name] = ([r['pair_id'] for r in data], a, b, y)
    print('Verified CHUBS-15k v1:', len(slips), 'slip groups, 1200 val / 2400 test pairs')
    return rows, labels, parts, pairs, writers.tolist()


def pixels(folder, rows, indices):
    # Keep RGB bytes in host RAM, upload only the current microbatch.
    buf = torch.empty((len(indices), 224, 224, 3), dtype=torch.uint8)
    with ZipFile(folder / 'glyphs.zip') as archive:
        for j, i in enumerate(indices):
            row = rows[i]
            raw = archive.read(row['image_id'] + '.png')
            if hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError('PNG mismatch: ' + row['image_id'])
            with Image.open(io.BytesIO(raw)) as im:
                buf[j].numpy()[:] = np.asarray(im.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC))
    return buf


def inputs(raw, device, augment=False):
    x = raw.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    if not augment:
        return x
    # Independent random affine maps, border replication and square erasing.
    u = torch.rand(7, len(x), device=device)
    angle = (u[0] - .5) * .24
    zoom = .94 + .12 * u[1]
    c, s = angle.cos() * zoom, angle.sin() * zoom
    theta = torch.stack([c, -s, .12 * (u[2] - .5), s, c, .12 * (u[3] - .5)], dim=1)
    grid = F.affine_grid(theta.view(-1, 2, 3), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='border', align_corners=False)
    p = torch.arange(224, device=device)
    inside = (p - u[4:6, :, None] * 224).abs() < 16
    mask = inside[0, :, :, None] & inside[1, :, None, :] & (u[6, :, None, None] < .2)
    return x.masked_fill_(mask[:, None], 0.).contiguous(memory_format=torch.channels_last)


def batches(train, seed, epoch, k):
    # Re-shuffle the entire image set K times. ArcFace uses per-image labels.
    rng = np.random.default_rng([seed, epoch])
    order = np.concatenate([rng.permutation(train) for _ in range(k)])
    return [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
