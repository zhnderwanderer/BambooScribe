"""Replace random training pairs by difficult HOG neighbours within fixed writer strata."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .experiment import digest, read_table, write_json
from .split import pairs_frame


def allocate(sizes, ratio, rng):
    """Largest-remainder integer quotas, with seed-based ties."""
    counts = {k: v * ratio // 100 for k, v in sizes.items()}
    keys = list(sizes)
    rng.shuffle(keys)
    keys.sort(key=lambda k: sizes[k] * ratio % 100, reverse=True)
    for k in keys[:round(sum(sizes.values()) * ratio / 100) - sum(counts.values())]:
        counts[k] += 1
    return counts


def mine(ids, writers, similarity, base, ratio, seed):
    rng = np.random.default_rng(seed)
    index = pd.Index(ids)
    if not index.is_unique or len(writers) != len(ids) or similarity.shape != (len(ids), len(ids)):
        raise ValueError("Incompatible training IDs, writer labels or HOG similarities")
    writer_ids = {w:np.flatnonzero(writers == w) for w in np.unique(writers)}
    left, right = index.get_indexer(base.image_a), index.get_indexer(base.image_b)
    if (left < 0).any() or (right < 0).any():
        raise ValueError("Base pair is outside training set")
    if not np.array_equal(writers[left] == writers[right], base.label.astype(int).values.astype(bool)):
        raise ValueError("Incorrect base labels")
    pairs = [tuple(sorted((int(a), int(b)))) for a, b in zip(left, right)]
    present = set(pairs)
    if len(present) != len(pairs) or any(a == b for a, b in pairs):
        raise ValueError("Base contains duplicate or self pairs")
    usage = Counter(i for pair in pairs for i in pair)
    # The base manifest witnesses feasibility. No writer may exceed its original maximum reuse.
    cap = {w:max(usage[i] for i in indices) for w, indices in writer_ids.items()}
    strata = defaultdict(list)
    for n, (a, b) in enumerate(pairs):
        strata[tuple(sorted([writers[a], writers[b]]))].append(n)
    target = {}
    for label in (0, 1):
        sizes = {k:len(v) for k,v in strata.items() if (k[0] == k[1]) == label}
        target.update(allocate(sizes, ratio, rng))
    logs = []
    for key in sorted(strata):
        slots = rng.choice(strata[key], target[key], replace=False)
        positives = key[0] == key[1]
        x, y = writer_ids[key[0]], writer_ids[key[1]]
        if positives:
            i, j = np.triu_indices(len(x), 1)
            ca, cb = x[i], x[j]
        else:
            ca, cb = np.repeat(x, len(y)), np.tile(y, len(x))
        # Higher hardness means lower cosine for positives, higher cosine for negatives.
        sign = -1 if positives else 1
        hardness = sign * similarity[ca, cb]
        order = np.argsort(-hardness, kind="stable")
        # Top 20% of *all* eligible training pairs in this writer stratum.
        top = order[:max(1, int(np.ceil(.2 * len(order))))]
        pool = [(tuple(sorted((int(ca[i]), int(cb[i])))), float(hardness[i])) for i in top]
        replaced = 0
        for slot in slots:
            a, b = original = pairs[slot]
            old_hard = sign * similarity[a, b]
            usage[a] -= 1
            usage[b] -= 1
            selected = original
            for alternative, hard in pool:
                if hard <= old_hard:
                    break
                i, j = alternative
                if alternative not in present and usage[i] < cap[writers[i]] and usage[j] < cap[writers[j]]:
                    selected = alternative
                    break
            usage.update(selected)
            if selected != original:
                present.remove(original)
                present.add(selected)
                pairs[slot] = selected
                replaced += 1
        logs.append({"writer_a": str(key[0]), "writer_b": str(key[1]), "stratum_size": len(strata[key]),
                     "hard_slots": len(slots), "hard_replacements": replaced, "candidate_pool": len(pool)})
    if any(usage[i] > cap[writers[i]] for i in range(len(ids))):
        raise AssertionError("Endpoint exposure exceeded writer-specific baseline cap")
    rows = [(*sorted((ids[a], ids[b])), int(writers[a] == writers[b])) for a,b in pairs]
    diagnostics = {"target_slots": sum(target.values()), "replacements": sum(r["hard_replacements"] for r in logs),
                   "writer_max_reuse_baseline": {str(k):int(v) for k,v in cap.items()},
                   "writer_max_reuse_mined": {str(k):int(max(usage[i] for i in idx)) for k,idx in writer_ids.items()},
                   "strata": logs}
    return pairs_frame(rows), diagnostics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-dir", type=Path, default=Path("splits/archive_pilot"))
    cli.add_argument("--output", type=Path, default=Path("splits"))
    cli.add_argument("--cache", type=Path, default=Path("artifacts/features/classic.npz"))
    cli.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = cli.parse_args()
    images = read_table(args.base_dir / "images.csv")
    train = images.loc[images.split.eq("train")].sort_values("image_id")
    ids, writers = train.image_id.to_numpy(dtype=str), train.scribe_id.to_numpy(dtype=str)
    with np.load(args.cache, allow_pickle=False) as cache:
        positions = pd.Index(cache["image_ids"].astype(str)).get_indexer(ids)
        if (positions < 0).any() or not (cache["splits"][positions].astype(str) == "train").all():
            raise ValueError("HOG cache disagrees with training image manifest")
        features = normalize(cache["hog"][positions])
    with threadpool_limits(limits=2):
        similarity = features @ features.T
    provenance = {"method": "fixed HOG cosine; bottom quintile for positive pairs, top quintile for negative pairs",
                  "image_manifest_sha256": digest(args.base_dir / "images.csv"), "cache_sha256": digest(args.cache),
                  "train_images": len(ids), "endpoint_cap": "maximum original incidences per image within writer"}
    for ratio in (25, 50):
        directory = args.output / f"hard_{ratio}"
        directory.mkdir(parents=True, exist_ok=True)
        plans = {}
        for seed in args.seeds:
            source = args.base_dir / f"train_{seed}.csv"
            table, details = mine(ids, writers, similarity, read_table(source), ratio, seed)
            output = directory / f"train_{seed}.csv"
            table.to_csv(output, index=False)
            details.update(baseline_sha256=digest(source), sha256=digest(output))
            plans[str(seed)] = details
        write_json(directory / "provenance.json", {**provenance, "target_percent": ratio, "seeds": plans})
        print(ratio, {s:v["replacements"] for s,v in plans.items()}, flush=True)


if __name__ == "__main__":
    main()
