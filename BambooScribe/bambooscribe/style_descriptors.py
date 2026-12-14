"""Frozen whole-image and local DINO features. The binary view removes paper color."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.filters import threshold_otsu

from .experiment import digest, read_table, write_json
from .frozen import MEAN, STD, encoder, image_tensor

ROOT = Path("artifacts/features")
MANIFEST = Path("splits/archive_pilot/images.csv")


def ink_mask(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    cutoff = threshold_otsu(gray)
    edge = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    return gray <= cutoff if np.median(edge) > cutoff else gray > cutoff


def tensor(path, view):
    if view == "original":
        return image_tensor(path, Image.Resampling.BICUBIC)
    mask = ink_mask(path)
    if mask.shape != (224, 224):
        raise ValueError("Binary view expects 224 by 224 source crops")
    pixels = (~mask).astype(np.float32)[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(((pixels - MEAN) / STD).transpose(2, 0, 1)))


def extract(view, device, batch_size=24):
    table = read_table(MANIFEST)
    net = encoder("dinov2", Path("artifacts/checkpoints")).to(device)
    blocks = {}
    torch.set_num_threads(3)
    with torch.inference_mode():
        for start in range(0, len(table), batch_size):
            batch = table.iloc[start:start + batch_size]
            data = torch.stack([tensor(path, view) for path in batch.path]).to(device)
            states = net(data, output_hidden_states=True).hidden_states
            for depth in (3, 6, 9, 12):
                # Normalize each token before pooling so high-norm outliers do not dominate.
                tokens = torch.nn.functional.layer_norm(states[depth], (384,))
                patches = tokens[:, 1:]
                mean = patches.mean(dim=1)
                std = ((patches - mean[:, None]).square().mean(dim=1) + 1e-8).sqrt()
                for name, values in [("cls", tokens[:, 0]), ("avg", mean), ("std", std)]:
                    blocks.setdefault(f"{name}{depth}", []).append(values.cpu().numpy())
            if start % (batch_size * 20) == 0:
                print(view, start, flush=True)
    dest = ROOT / f"style_{view}.npz"
    arrays = {key: np.concatenate(parts) for key, parts in blocks.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite DINO feature")
    temp = dest.with_suffix(".tmp.npz")
    np.savez(temp, image_ids=table.image_id.to_numpy(dtype=str), **arrays)
    temp.replace(dest)
    write_json(dest.with_suffix(".json"), dict(view=view, device=device, count=len(table),
               manifest=digest(MANIFEST), code=digest(__file__), sha256=digest(dest)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    for mode in ("binary", "original"):
        extract(mode, args.device)
