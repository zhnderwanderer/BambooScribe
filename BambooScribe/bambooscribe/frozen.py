"""Extract immutable pretrained CNN or ViT vectors, preserving each whole glyph."""
import argparse
import os
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import torch

from .experiment import digest, read_table, table_ids, write_json

HUB_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
HF_BASE = "https://huggingface.co/facebook/dinov2-small/resolve/" + HUB_REVISION
RESNET = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
WEIGHTS = {
    "resnet50": [
        ("resnet50-11ad3fa6.pth", RESNET, "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca")],
    "dinov2": [
        ("dinov2-small/" + name, HF_BASE + "/" + name, fingerprint)
        for name, fingerprint in [
            ("config.json", "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"),
            ("model.safetensors", "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1")
        ]],
}
MEAN = np.array([.485,.456,.406], np.float32)
STD = np.array([.229,.224,.225], np.float32)


def checkpoints(name, folder):
    for relative, url, expected in WEIGHTS[name]:
        path = folder/relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=90) as response, staging.open("wb") as out:
                while chunk := response.read(1024**2):
                    out.write(chunk)
            if digest(staging) != expected:
                raise ValueError(f"Downloaded weight fingerprint differs for {relative}")
            os.replace(staging, path)
        if digest(path) != expected:
            raise ValueError(f"Cached weight fingerprint differs for {relative}")


def encoder(name, folder):
    checkpoints(name, folder)
    if name == "resnet50":
        from torchvision.models import resnet50
        model = resnet50(weights=None)
        model.load_state_dict(torch.load(folder/WEIGHTS[name][0][0], map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
    else:
        from transformers import Dinov2Model
        model = Dinov2Model.from_pretrained(folder/"dinov2-small", local_files_only=True)
    return model.requires_grad_(False).eval()


def image_tensor(path, interpolation):
    with Image.open(path) as img:
        gray = ImageOps.grayscale(ImageOps.exif_transpose(img))
        raster = np.asarray(gray)
        border = np.concatenate((raster[0], raster[-1], raster[:,0], raster[:,-1]))
        letterbox = ImageOps.pad(gray, (224,224), method=interpolation,
                                  color=int(np.median(border)), centering=(.5,.5))
        # Replicate grayscale across channels, with ImageNet normalization.
        pixels = np.asarray(letterbox, dtype=np.float32)[:, :, None]/255
    return torch.from_numpy(np.ascontiguousarray(((pixels-MEAN)/STD).transpose(2,0,1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--model", choices=WEIGHTS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoints", default=Path("artifacts/checkpoints"), type=Path)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--device", choices=["cpu","mps","cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = encoder(args.model, args.checkpoints).to(args.device)
    table = read_table(args.images)
    ids = table_ids(table.image_id)
    if len(ids)==0 or len(set(ids))!=len(ids):
        raise ValueError("Manifest requires unique nonempty images")
    paths = table.path.to_list()
    interp = Image.Resampling.BILINEAR if args.model == "resnet50" else Image.Resampling.BICUBIC
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    source = {"resnet50":"torchvision ResNet50_Weights.IMAGENET1K_V2, global average pool (2048)",
              "dinov2":"facebook/dinov2-small (no registers), final normalized CLS token (384)"}
    started = perf_counter()
    features = []
    with torch.inference_mode():
        for i in range(0,len(paths),args.batch_size):
            batch = torch.stack([image_tensor(p,interp) for p in paths[i:i+args.batch_size]]).to(args.device)
            hidden = model(batch)
            values = hidden if args.model=="resnet50" else hidden.last_hidden_state[:,0]
            features.append(values.float().cpu().numpy())
            if (i//args.batch_size) % 20 == 0:
                print(f"{args.model}: {min(i+args.batch_size,len(paths))}/{len(paths)}", flush=True)
    vectors = np.concatenate(features)
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite embeddings")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix(".tmp.npz")
    np.savez(stage, image_ids=ids, vectors=vectors)
    os.replace(stage,args.output)
    write_json(args.output.with_suffix(".json"),
               dict(model=source[args.model], frozen=True, fine_tuned_parameters=0,
                    sources=[dict(path=rel,url=url,sha256=h) for rel,url,h in WEIGHTS[args.model]],
                    preprocessing="Whole glyph, aspect-preserving centered 224x224 letterbox filled with "
                                  "median gray border; grayscale repeated as RGB, scaled [0,1] and ImageNet-normalized.",
                    resampling=interp.name, mean=MEAN.tolist(), std=STD.tolist(), device=args.device,
                    batch_size=args.batch_size, shape=list(vectors.shape),
                    image_manifest_sha256=digest(args.images), cache_sha256=digest(args.output),
                    seconds=perf_counter()-started, torch_version=str(torch.__version__)))


if __name__ == "__main__":
    main()
