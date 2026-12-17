"""Recall by held-out source group for cross-article positive pairs only.

Each positive pair belongs to one held-out fold. Its three seed predictions
have equal weight. Recall and signed differences from baseline are proportions.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ("baseline", "no_center", "no_l2", "neither")
SEEDS = (42, 123, 2026)
COUNTS = {("A", "Huang Men"): 93, ("B", "Yin Zhi"): 99, ("C", "Guan Zhong"): 69, ("C", "Shi Fa"): 53}
KEYS = ["image_a", "image_b", "label"]
PRED = [method + "_pred" for method in METHODS]


def read_pairs(path):
    table = pd.read_csv(path, dtype={"pair_id": str}, keep_default_na=False)
    if len(table) != 2400 or table.pair_id.eq("").any():
        raise ValueError(f"Invalid pair count or missing ID in {path}")
    return table.set_index("pair_id", verify_integrity=True)


def breakdown(root):
    ref = read_pairs(root.parent / "legacy_holdout" / "pair_audit.csv")
    cross = ref.loc[ref.label.eq(1) & ref.article_a.ne(ref.article_b)]
    if not (cross.group_a.eq(cross.group_b) & cross.held_a.eq(cross.held_b)).all():
        raise ValueError("Positive pair has different group or fold assignments")
    counts = cross.groupby(["held_a", "group_a"]).size().to_dict()
    if len(cross) != 314 or counts != COUNTS:
        raise ValueError(f"Unexpected cross-article positive pairs: {counts}")

    rows = []
    for fold, batch in cross.groupby("held_a"):
        predictions = {}
        for seed in SEEDS:
            path = root / fold / f"test_{seed}.csv"
            test = read_pairs(path).loc[ref.index]
            if not test[KEYS].equals(ref[KEYS]):
                raise ValueError(f"Endpoint order or label mismatch in {path}")
            if not test[PRED].isin([0, 1]).all().all():
                raise ValueError(f"Invalid binary predictions in {path}")
            raw = read_pairs(root.parent / "l2_ablation" / fold / f"test_{seed}.csv").loc[ref.index]
            if not raw[KEYS].equals(ref[KEYS]) or not raw["raw_pred"].eq(test["baseline_pred"]).all():
                raise ValueError(f"Different raw reference predictions in {path}")
            predictions[seed] = test.loc[batch.index, PRED].astype("int64")

        for group, pairs in batch.groupby("group_a"):
            hits = pd.DataFrame({s: predictions[s].loc[pairs.index].sum() for s in SEEDS})
            totals = hits.sum(axis=1)
            n = len(pairs)
            for method, key in zip(METHODS, PRED):
                rows.append({
                    "fold": fold,
                    "group": group,
                    "method": method,
                    "n_pairs": n,
                    "hits_all_seeds": totals[key],
                    "n_predictions": n * len(SEEDS),
                    "recall": totals[key] / (n * len(SEEDS)),
                    "delta_vs_baseline": (totals[key] - totals["baseline_pred"]) / (n * len(SEEDS)),
                    **{f"recall_{s}": hits.at[key, s] / n for s in SEEDS},
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = breakdown(ROOT)
    result.to_csv(ROOT / "group_breakdown.csv", index=False, encoding="utf-8-sig")
    print("314 unique cross-article positives, 942 predictions per method")
    print(result[["fold", "group", "method", "n_pairs", "recall", "delta_vs_baseline"]].to_string(index=False))



