"""Independent, standard-library audit of the ridge normalization ablation.

Run python -B ridge_ablation/verify.py after all nine prediction CSVs exist.
Use the saved binary judgments. Never estimate or change a threshold on test.
All columns except counts and identifiers are proportions, including deltas.
"""
from bisect import bisect_left, bisect_right
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "assets" / "bundle"
SPLITS = ROOT / "legacy_holdout"
BASE = ROOT / "l2_ablation"
SEEDS = (42, 123, 2026)
FOLDS = ("A", "B", "C")
METHODS = ("baseline", "no_center", "no_l2", "neither")
REFERENCES = ("raw",)
COLUMNS = ("pair_id", "image_a", "image_b", "label")
PANELS = ("seen", "unseen", "strict_seen", "both_unseen", "cross_unseen")
MEASURES = ("acc", "ba", "recall", "far", "frr")
COUNTS = {"seen": (1200,1200), "unseen": (1200,1200), "strict_seen": (1200,327),
          "both_unseen": (1200,327), "cross_unseen": (314,1200)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def config(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def layout():
    expected = config(ROOT/"gpu4060"/"checksums.json")
    for name in ("images.csv", "test.csv"):
        require(digest(SOURCE/name)==expected[name], f"Original manifest changed: {name}")
    src = read(SOURCE/"images.csv")
    table = {r["image_id"]:r for r in src}
    require(len(table)==len(src)==15000, "Unexpected inventory")
    slip_split = {}
    for r in src:
        require(slip_split.setdefault(r["slip_id"],r["split"])==r["split"], "Slip split leakage")
    rotation = {}
    for fold in FOLDS:
        folder = SPLITS/fold
        held = set(config(folder/"config.json")["heldout"])
        require(digest(folder/"test.csv")==expected["test.csv"], f"{fold} has a different test set")
        local = read(folder/"images.csv")
        require(local==[r for r in src if r["split"]=="test" or r["scribe_id"] not in held],
                f"Unexpected retained inventory in fold {fold}")
        for group in held:
            require(group not in rotation, f"Group held twice: {group}")
            rotation[group] = fold
    require(set(rotation)=={r["scribe_id"] for r in src} and len(rotation)==11, "Bad group rotation")
    test = read(SOURCE/"test.csv")
    require(len(test)==len({r["pair_id"] for r in test})==2400, "Test pair IDs are invalid")
    panels = {k:[[],[]] for k in PANELS}  # negatives, positives
    unique = set()
    for i,r in enumerate(test):
        a,b = table[r["image_a"]],table[r["image_b"]]
        y = int(r["label"])
        require(a["split"]==b["split"]=="test" and (a["scribe_id"]==b["scribe_id"])==y,
                f"Inconsistent test labels: {r['pair_id']}")
        key = frozenset((a["image_id"],b["image_id"]))
        require(len(key)==2 and key not in unique, "Self-pair or duplicate pair")
        unique.add(key)
        # Every group is held out once. This pair has one or two eligible unseen folds.
        unknown = {rotation[a["scribe_id"]],rotation[b["scribe_id"]]}
        unseen = tuple(f for f in FOLDS if f in unknown)
        seen = tuple(f for f in FOLDS if f not in unknown)
        panels["seen"][y].append((i,seen))
        panels["unseen"][y].append((i,unseen))
        if len(unknown)==1:
            panels["both_unseen"][y].append((i,unseen))
            panels["strict_seen"][y].append((i,seen))
        if a["article"]!=b["article"]:
            panels["cross_unseen"][y].append((i,unseen))
    for name,(neg,pos) in panels.items():
        require((len(pos),len(neg))==COUNTS[name],f"Unexpected composition: {name}")
    return test,panels


def judgments(test, folder, seed, methods):
    correct = {name:{} for name in methods}
    scores = {name:{} for name in methods}
    for fold in FOLDS:
        path = folder/fold/f"test_{seed}.csv"
        rows = read(path)
        require(len(rows)==len(test),f"Wrong row count: {path}")
        anchor = read(BASE/fold/f"test_{seed}.csv") if folder==HERE else None
        audit = read(folder/fold/f"audit_{seed}.csv")
        cuts = {r["method"]:float(r["threshold"]) for r in audit}
        require(len(cuts)==len(audit) and set(methods)<=set(cuts),f"Wrong thresholds: {path}")
        require(all(math.isfinite(cuts[name]) for name in methods),f"Invalid threshold: {path}")
        for name in methods:
            correct[name][fold], scores[name][fold] = [], []
        for i,(ref,row) in enumerate(zip(test,rows)):
            require(all(ref[k]==row[k] for k in COLUMNS), f"Mismatched pair: {path}, {ref['pair_id']}")
            for name in methods:
                score = float(row[name])
                answer = float(row[name+"_pred"])
                require(math.isfinite(score) and answer in (0,1),f"Invalid output: {name} in {path}")
                require(answer==(score>=cuts[name]),f"Threshold mismatch: {name} in {path}")
                if anchor is not None and name=="baseline":
                    require(answer==int(anchor[i]["raw_pred"]) and abs(score-float(anchor[i]["raw"]))<1e-6,
                            f"Different anchor at {path}, {ref['pair_id']}")
                correct[name][fold].append(int(answer==int(ref["label"])))
                scores[name][fold].append(score)
    return correct,scores


def fold_auc(scores,panel):
    # Probability that a positive outranks a negative. Give half credit for ties.
    aucs=[]
    for fold in FOLDS:
        neg,pos = ([scores[fold][i] for i,eligible in items if fold in eligible] for items in panel)
        neg.sort()
        wins2=sum(bisect_left(neg,s)+bisect_right(neg,s) for s in pos)
        aucs.append(wins2/(2*len(pos)*len(neg)))
    return math.fsum(aucs)/len(aucs)


def rates(decisions, scores, panels):
    result = {}
    for name,(negative,positive) in panels.items():
        # Twice the per-pair correctness is integer-valued: 0, 1, or 2.
        # Weight by the number of qualifying pairs, never the number of fold appearances.
        def hits2(items):
            return sum(sum(decisions[f][i] for f in folds)*(2//len(folds)) for i,folds in items)
        tp,tn = hits2(positive)/2, hits2(negative)/2
        tpr,tnr = tp/len(positive),tn/len(negative)
        numbers = ((tp+tn)/(len(positive)+len(negative)),(tpr+tnr)/2,tpr,1-tnr,1-tpr)
        result.update({f"{name}_{k}":v for k,v in zip(MEASURES,numbers)})



    result["unseen_tnr"] = 1-result["unseen_far"]
    for name in ("unseen","cross_unseen"):
        result[name+"_auc"] = fold_auc(scores,panels[name])
    # Cross-title subsets use all negatives. Positive ends are always withheld together.
    cross = {i for i,_ in panels["cross_unseen"][1]}
    matches = [(i,folds) for i,folds in panels["seen"][1] if i in cross]
    result["cross_seen_recall"] = math.fsum(
        sum(decisions[f][i] for f in folds)/len(folds) for i,folds in matches)/len(matches)
    result["cross_seen_ba"] = (result["cross_seen_recall"]+1-result["seen_far"])/2
    result["cross_both_unseen_ba"] = (result["cross_unseen_recall"]+1-result["both_unseen_far"])/2
    return result


def collect(test,panels,folder,methods):
    results = {}
    for seed in SEEDS:
        valid,values = judgments(test,folder,seed,methods)
        for name in methods:
            results[name,seed] = rates(valid[name],values[name],panels)
    for name in methods:
        results[name,"mean"] = {k:math.fsum(results[name,s][k] for s in SEEDS)/len(SEEDS)
                                for k in results[name,SEEDS[0]]}
    return results


def baseline(test,panels):
    scores = collect(test,panels,BASE,REFERENCES)
    for fn in ("by_seed.csv","summary.csv"):
        checked = set()
        for row in read(BASE/fn):
            if row["method"]!="raw":
                continue
            seed = int(row["seed"]) if "seed" in row else "mean"
            require(seed not in checked,f"Duplicate raw row in {fn}")
            checked.add(seed)
            for key,value in row.items():
                if key not in ("method","seed"):
                    require(abs(float(value)-scores["raw",seed][key])<1e-12,
                            f"Different raw baseline in {fn}, {seed}, {key}")
        require(checked==(set(SEEDS) if fn=="by_seed.csv" else {"mean"}),f"Missing raw row in {fn}")
    return scores


def main():
    test,panels = layout()
    scores = baseline(test,panels)
    scores.update(collect(test,panels,HERE,METHODS))
    records = []
    for name in METHODS+REFERENCES:
        for seed in (*SEEDS,"mean"):
            values = scores[name,seed]
            ref = scores["raw",seed]
            row = dict(method=name,seed=seed,source="l2_ablation" if name in REFERENCES else "ridge_ablation",
                       n=2400,strict_n=1527,cross_unseen_n=1514,cross_positive=314,cross_negative=1200,**{f"{p}_{k}":values[f"{p}_{k}"] for p in PANELS for k in MEASURES})
            row.update({"delta_"+k:values[k]-ref[k] for k in
                        ("seen_ba","unseen_ba","both_unseen_ba","cross_unseen_acc","cross_unseen_ba","cross_unseen_recall")})
            records.append(row)
    out = HERE/"verify.csv"
    with out.open("w",encoding="utf-8-sig",newline="") as handle:
        w = csv.DictWriter(handle,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print("Verified:",out,len(records),"rows. Deltas relative to l2_ablation raw.")
    for r in records:
        if r["seed"]=="mean":
            print(r["method"],*(f"{k}={r[k]:.6f}" for k in
                ("seen_ba","unseen_ba","both_unseen_ba","cross_unseen_acc","cross_unseen_ba","cross_unseen_recall")))


if __name__=="__main__":
    main()




