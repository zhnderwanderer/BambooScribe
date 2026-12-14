"""Score two glyphs with the locked two-feature verification model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps

from .efe_design import SEEDS, read
from .experiment import digest
from .frozen import encoder
from .ink_style import describe
from .style_descriptors import tensor
from .style_experiment import LOCK, OUT, PLAN


def encode(paths, device):
    net = encoder("dinov2", Path("artifacts/checkpoints")).to(device)
    raw = {"i_hinge": np.stack([describe(path)[0] for path in paths]).astype(np.float32)}
    with torch.inference_mode():
        for mode in ("original","binary"):
            inputs = torch.stack([tensor(path,mode) for path in paths]).to(device)
            states = net(inputs, output_hidden_states=True).hidden_states
            for depth in (3,6,9):
                tokens = torch.nn.functional.layer_norm(states[depth], (384,))
                local = tokens[:,1:]
                mean = local.mean(dim=1)
                std = ((local-mean[:,None]).square().mean(dim=1)+1e-8).sqrt()
                for feature, values in [("avg", mean), ("std", std), ("cls", tokens[:,0])]:
                    raw[f"{mode[0]}_{feature}{depth}"] = values.cpu().numpy()
    return raw


def score_two(left, right, seed=42, device="cpu"):
    selection = read(LOCK)
    name = selection["selected"]
    if digest(PLAN) != selection["protocol"] or read(PLAN)["models"][name][1] != "01":
        raise ValueError("Expected the locked cosine and overlap SVM")
    record = selection["records"][name][str(seed)]
    model_path = OUT/name/str(seed)/"model.joblib"
    if digest(model_path) != record["sha256"]:
        raise ValueError("Changed model checkpoint")
    model = joblib.load(model_path)
    if model.threshold != record["validation"]["threshold"] or model.columns != [0,1]:
        raise ValueError("Model does not match decision lock")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, path in enumerate([left,right]):
            with Image.open(path) as image:
                gray = ImageOps.exif_transpose(image).convert("L")
                if gray.getextrema()[0] == gray.getextrema()[1]:
                    raise ValueError("The image has no visible contrast")
                if gray.size != (224,224):
                    raster = np.asarray(gray)
                    border = np.concatenate([raster[0],raster[-1],raster[:,0],raster[:,-1]])
                    gray = ImageOps.pad(gray,(224,224),method=Image.Resampling.BICUBIC,color=int(np.median(border)))
                paths.append(Path(tmp)/f"{i}.png")
                gray.save(paths[-1])
        features = encode(paths, device)
    pair = model.encoder.profile.features(features, [0], [1])[:,model.columns]
    score = float(model.classifier.decision_function(pair)[0])
    return dict(model=name,seed=seed,cosine=float(pair[0,0]), overlap=float(pair[0,1]),
                decision_score=score,validation_threshold=model.threshold,
                prediction=int(score >= model.threshold),
                predicted_label="同书手" if score>=model.threshold else "异书手")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left",type=Path)
    parser.add_argument("right",type=Path)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(json.dumps(score_two(args.left,args.right,args.seed,args.device),ensure_ascii=False,indent=2))
