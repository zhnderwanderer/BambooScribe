"""Freeze seed-controlled random programs and verify candidate identities before evaluation."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from .evolutionary_features import base_feature_names

CONFIG = Path("configs/efe.yaml")
DESIGNS = Path("configs/efe")
OUTPUT = Path("results/efe")
ROUTES = ("classic", "fusion")
SEEDS = (42, 123, 2026)


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Frozen file changed: {path}")
        return
    with path.open("x") as handle:
        handle.write(content)


def program_key(tokens):
    return hashlib.sha256(json.dumps(sorted(tokens), separators=(",", ":")).encode()).hexdigest()


def random_programs(route, budget, seed):
    rng = random.Random(seed)
    primitives = sorted(base_feature_names(include_dino=route == "fusion"))
    archive, seen = [], set()
    while len(archive) < budget:
        size = rng.randrange(1, 9)
        tokens = []
        while len(tokens) < size:
            kind = rng.randrange(6)
            if kind < 3:
                token = rng.choice(primitives)
            elif kind == 3:
                token = f"{rng.choice(['sqrt','sq'])}({rng.choice(primitives)})"
            else:
                a, b = sorted(rng.sample(primitives, 2))
                token = f"{rng.choice(['mul','gap','mean','rel'])}({a},{b})"
            if token not in tokens:
                tokens.append(token)
        key = program_key(tokens)
        if key in seen:
            continue
        seen.add(key)
        archive.append(dict(id=f"{route}-r{len(archive)+1:02d}", program=tokens, parent=None,
                            change="seeded random draw", rationale="Fixed random policy before inner scores."))
    return archive


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    config = read(CONFIG)
    for route in ROUTES:
        root = DESIGNS / route
        write_once(root/"random.json",random_programs(route,config["search_budget_per_route_and_arm"],
                                                      config["random_seed"][route]))
        write_once(root/"fixed.json", [
            dict(id=f"{route}-raw",program=None,parent=None,change="fixed",rationale="Original symmetric pair features."),
            dict(id=f"{route}-manual",program=config["manual_program"],parent=None,change="fixed",
                 rationale="Preset eight-feature texture, contour, width and skeleton panel.")])

if __name__ == "__main__":
    main()
