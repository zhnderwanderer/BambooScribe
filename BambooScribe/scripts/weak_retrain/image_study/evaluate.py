"""Evaluate fixed old-15k test pairs under three candidate-group holdouts.

python -B image_study/evaluate.py
python -B image_study/evaluate.py --require-all --replay
python -B image_study/evaluate.py --self-test

Each pair receives equal weight within a scenario. Average correctness across
eligible folds for that pair, then across pairs, then across matching seeds.
Never pool raw model scores from different folds to estimate a global AUC.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "2"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = ROOT / "assets" / "bundle"
LEGACY = ROOT / "legacy_holdout"
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from bambooscribe.model import validation_threshold, measure

VIEWS = tuple("ABCDEF")
MODES = ("locked", "search")
SEEDS = (42, 123, 2026)
FOLDS = {
    "A": {"Bao Xun", "Bie Gua", "Huang Men"},
    "B": {"Yin Zhi", "Ming Xun", "Liang Chen", "Feng Xu Zhi Ming"},
    "C": {"Guan Zhong", "Shi Fa", "Chu Ju", "Cheng Wu"},
}
KEYS = ["pair_id", "image_a", "image_b", "label"]
RATES = ("acc", "ba", "frr", "far", "same_title_recall", "cross_title_recall")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(dest, name, data, columns=None):
    tab = pd.DataFrame(data, columns=columns)
    path = dest / (name+".csv")
    tmp = path.with_suffix(".csv.partial")
    tab.to_csv(tmp, encoding="utf-8-sig", index=False)
    tmp.replace(path)
    return tab


def check_pairs(path, tab, split, n):
    q = read(path)
    check(len(q)==n and q.pair_id.is_unique and q.label.sum()==n//2, f"Bad pair counts: {path}")
    a,b = (tab.loc[q[col]].reset_index() for col in ("image_a","image_b"))
    check((a.split==split).all() and (b.split==split).all(), f"Split mismatch: {path}")
    check(np.array_equal(a.scribe_id==b.scribe_id,q.label), f"Unexpected pair labels: {path}")
    check((a.image_id!=b.image_id).all() and len({tuple(sorted(x)) for x in zip(a.image_id,b.image_id)})==n,
          f"Repeated pair: {path}")
    return q[KEYS], a, b


def metadata():
    expected = load(ROOT/"gpu4060/checksums.json")
    for fn in ("images.csv","test.csv"):
        check(sha(BUNDLE/fn)==expected[fn], f"Changed release asset: {fn}")
    inp = read(BUNDLE/"images.csv")
    check(inp.image_id.is_unique and inp.sha256.is_unique and inp.groupby("slip_id").split.nunique().max()==1,
          "Images or slips overlap")
    mapping = {g:f for f,groups in FOLDS.items() for g in groups}
    check(len(mapping)==11 and all(set(part.scribe_id)==set(mapping) for _,part in inp.groupby("split")),
          "Unexpected source candidate groups")
    check(inp.groupby("article").scribe_id.nunique().max()==1, "Inconsistent title-to-group mapping")
    q,a,b = check_pairs(BUNDLE/"test.csv",inp.set_index("image_id"),"test",2400)
    val = {}
    for fold,held in FOLDS.items():
        d = LEGACY/fold
        cfg = load(d/"config.json")
        check(set(cfg["heldout"])==held and sha(d/"test.csv")==expected["test.csv"]
              and sha(d/"val.csv")==cfg["sha256"]["val.csv"], f"Wrong group rotation: {fold}")
        local = read(d/"images.csv")
        retained = inp[(inp.split=="test") | ~inp.scribe_id.isin(held)].reset_index(drop=True)
        check(local.equals(retained), f"Wrong retained set: {fold}")
        check(not set(local.loc[local.split!="test","article"]) & set(inp.loc[inp.scribe_id.isin(held),"article"]),
              f"Exposed held-out title: {fold}")
        tab = local.set_index("image_id")
        val[fold] = check_pairs(d/"val.csv",tab,"val",1200)[0]
        for seed in SEEDS:
            check_pairs(d/f"train_{seed}.csv",tab,"train",15000)
    qa,qb = (side.scribe_id.map(mapping).to_numpy() for side in (a,b))
    levels = np.stack([(qa==fold).astype(int)+(qb==fold).astype(int) for fold in FOLDS])
    y = q.label.to_numpy()
    same = (a.article==b.article).to_numpy()
    cross = (y==1) & ~same
    equal = qa==qb
    check(same.sum()==886 and cross.sum()==314 and not np.any(same & (y==0)), "Wrong title composition")
    check(equal.sum()==1527 and np.all(equal[y==1]) and np.all((levels==2).sum(0)==equal),
          "Wrong both-unseen subset")
    meta = q.assign(group_a=a.scribe_id,group_b=b.scribe_id,slip_a=a.slip_id,slip_b=b.slip_id,
                    article_a=a.article,article_b=b.article,held_a=qa,held_b=qb)
    check(len(set(meta.slip_a)|set(meta.slip_b))==87, "Unexpected test slips")
    return dict(test=q, val=val, meta=meta, mapping=mapping, levels=levels, y=y,
                positive=y==1, negative=y==0, same=same, cross=cross, equal=equal)


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def metrics(z, ok, subset):
    pos,neg = z["positive"] & subset, z["negative"] & subset
    same,cross = z["same"] & subset, z["cross"] & subset
    tpr,tnr = mean(ok[pos]),mean(ok[neg])
    return dict(n=int(subset.sum()),positives=int(pos.sum()),negatives=int(neg.sum()),
                acc=mean(ok[subset]),ba=(tpr+tnr)/2,frr=1-tpr,far=1-tnr,
                same_title_recall=mean(ok[same]),cross_title_recall=mean(ok[cross]),
                same_title_positives=int(same.sum()),cross_title_positives=int(cross.sum()))


def scenarios(z):
    all_pairs = np.ones_like(z["positive"])
    return [("all","seen",all_pairs), ("all","at_least_one_unseen",all_pairs),
            ("both_possible","seen",z["equal"]), ("both_possible","both_unseen",z["equal"])]


def verify_csv(path, expected, threshold=None):
    pred = read(path)
    check(pred[KEYS].equals(expected),f"Pair IDs, order, endpoints or labels changed: {path}")
    values = pred.score.to_numpy(dtype=float)
    check(np.isfinite(values).all(), f"Non-finite scores: {path}")
    if threshold is None:
        threshold = validation_threshold(expected.label.to_numpy(),values)
    check(np.array_equal(values>=threshold,pred.prediction.to_numpy()),
          f"Predictions do not follow validation threshold: {path}")
    return pred,threshold


def archive_check(folder,view,fold,seed,mode,planfile,v,t,th):
    """Cross-check model-side archives when present, without loading fitted weights."""
    stem = f"{mode}_{seed}"
    locks = [folder/"done.json",folder/f"{stem}_test.json",folder/f"{stem}_fit.json"]
    for path in locks:
        if not path.exists():
            continue
        mark = load(path)
        if path.name=="done.json":
            check((mark["view"],mark["fold"])==(view,fold), f"Wrong done marker: {folder}")
            for fn in (planfile.name,"config.json",f"{stem}_test.csv",f"{stem}_val.csv"):
                check(mark["files"][fn]==sha(folder/fn), f"Wrong archived digest: {fn} in {folder}")
            config = load(folder/"config.json")
            check((config["view"],config["fold"])==(view,fold) and set(config["heldout"])==FOLDS[fold],
                  f"Different training split: {folder}")
            for fn,h in config["inputs"].items():
                check(sha(LEGACY/fold/fn)==h,f"Changed input {fn}: {folder}")
        else:
            part,series = ("test",t) if path.name.endswith("_test.json") else ("val",v)
            fn = f"{stem}_{part}.csv"
            check(mark["files"][fn]==sha(folder/fn),f"Archived digest differs: {folder/fn}")
            m = measure(series.label.to_numpy(),series.score.to_numpy(),th)
            check(all(np.isclose(m[k],value,atol=1e-10,rtol=0) for k,value in mark["metrics"].items()),
                  f"Archived metrics differ: {path}")
    return all(p.is_file() for p in locks)


def fold_scores(z, model_root, view, mode, seed):
    audits, breakdown, predictions = [],[],[]
    for idx,fold in enumerate(FOLDS):
        d = model_root/view/fold
        vfile,tfile = (d/f"{mode}_{seed}_{part}.csv" for part in ("val","test"))
        v,th = verify_csv(vfile,z["val"][fold])
        t,_ = verify_csv(tfile,z["test"],th)
        planfile = d/f"{mode}.json"
        if planfile.exists():
            plan = load(planfile)
            check(np.isclose(plan["thresholds"][str(seed)],th,atol=1e-10,rtol=0),
                  f"Threshold differs from lock: {planfile}, seed {seed}")
            if mode=="locked":
                check(plan["recipe"]["selected"]==load(LEGACY/fold/"locked.json")["recipe"]["selected"],
                      f"Locked selection differs from legacy: {d}")
        archived = archive_check(d,view,fold,seed,mode,planfile,v,t,th)
        ids = dict(view=view,mode=mode,seed=seed,fold=fold)
        audits.append(dict(**ids,threshold=th,threshold_file=planfile.is_file(),archive_verified=archived,n_val=len(v),n_test=len(t),
                           val_sha256=sha(vfile),test_sha256=sha(tfile),val_prediction_changes=0,test_prediction_changes=0))
        ok = (t.prediction.to_numpy()==z["y"]).astype(float)
        predictions.append(ok)
        level = z["levels"][idx]
        for scenario,mask in (("seen",level==0),("at_least_one_unseen",level>0),("both_unseen",level==2)):
            auc = roc_auc_score(z["y"][mask],t.score.to_numpy()[mask])
            breakdown.append(dict(**ids,scenario=scenario,threshold=th,auc=auc,**metrics(z,ok,mask)))
    scores = np.stack(predictions)
    def conditional(eligible):
        count = eligible.sum(0)
        return np.divide((scores*eligible).sum(0),count,out=np.full(len(count),np.nan),where=count>0)
    combined = {"seen":conditional(z["levels"]==0),
                "at_least_one_unseen":conditional(z["levels"]>0),
                "both_unseen":conditional(z["levels"]==2)}
    check(np.array_equal(combined["both_unseen"][z["equal"]],combined["at_least_one_unseen"][z["equal"]]),
          "Conditional outcomes differ on both-eligible pairs")
    return audits,breakdown,combined


def pool(scores,view,mode,seeds,scenario):
    return np.mean(np.stack([scores[view,mode,s][scenario] for s in seeds]),axis=0)


def summaries(z,scores,dest):
    byseed,summary,groups,negative = [],[],[],[]
    pair = z["meta"].copy()
    for (v,m,s),outcomes in scores.items():
        for c,t,subset in scenarios(z):
            byseed.append(dict(view=v,mode=m,seed=s,comparison=c,scenario=t,**metrics(z,outcomes[t],subset)))
        for key in ("seen","at_least_one_unseen"):
            pair[f"{v}_{m}_{s}_{key}"] = outcomes[key]
    for v,m in dict.fromkeys((v,m) for v,m,s in scores):
        seeds = [s for s in SEEDS if (v,m,s) in scores]
        for c,t,subset in scenarios(z):
            agg = pool(scores,v,m,seeds,t)
            ids = dict(view=v,mode=m,comparison=c,scenario=t,seeds=len(seeds))
            summary.append(dict(**ids,**metrics(z,agg,subset),seed_ids="|".join(map(str,seeds))))
            for group,hold in sorted(z["mapping"].items()):
                mask = subset & ((pair.group_a==group)|(pair.group_b==group)).to_numpy()
                # Negative pairs touch two groups and are counted once for each endpoint group.
                # These rows are diagnostic only and must not be added to get summary rates.
                r = metrics(z,agg,mask)
                groups.append(dict(**ids,group=group,heldout=hold,positive_recall=1-r["frr"],**r))
        seen = pool(scores,v,m,seeds,"seen")
        unseen = pool(scores,v,m,seeds,"at_least_one_unseen")
        for name,sub in (("all",z["negative"]),("one_unknown",z["negative"] & ~z["equal"]),
                         ("two_unknown",z["negative"] & z["equal"])):
            negative.append(dict(view=v,mode=m,seeds=len(seeds),scenario=name,n=int(sub.sum()),
                                 seen_far=1-mean(seen[sub]),unseen_far=1-mean(unseen[sub])))
    table = save(dest,"summary",summary)
    save(dest,"by_seed",byseed)
    save(dest,"by_group",groups)
    save(dest,"negative_pairs",negative)
    save(dest,"pair_correct_fractions",pair)
    return table


def influence(z,scores,dest):
    # Delete all pairs touching one slip in either endpoint. No refitting or rethresholding.
    pair = z["meta"]
    all_slips = sorted(set(pair.slip_a)|set(pair.slip_b))
    affected = {s:((pair.slip_a==s)|(pair.slip_b==s)).to_numpy() for s in all_slips}
    rows,stats = [],[]
    for v,m in dict.fromkeys((v,m) for v,m,s in scores if v!="A"):
        seeds = [s for s in SEEDS if (v,m,s) in scores and ("A",m,s) in scores]
        if not seeds:
            continue
        for c,t,sub in scenarios(z):
            a,b = [pool(scores,k,m,seeds,t) for k in ("A",v)]
            orig,variant = metrics(z,a,sub),metrics(z,b,sub)
            full = {k:variant[k]-orig[k] for k in RATES}
            dd = []
            ids = dict(view=v,mode=m,comparison=c,scenario=t,seeds=len(seeds),seed_ids="|".join(map(str,seeds)))
            for slip,touches in affected.items():
                if not (touches & sub).any():
                    continue
                keep = sub & ~touches
                base,changed = metrics(z,a,keep),metrics(z,b,keep)
                row = dict(**ids,slip_id=slip,removed=int((touches&sub).sum()),n_left=int(keep.sum()))
                for k in RATES:
                    row[f"delta_{k}"] = changed[k]-base[k]
                    row[f"influence_{k}"] = row[f"delta_{k}"]-full[k]
                rows.append(row)
                dd.append(row)
            for k in RATES:
                after = np.asarray([r[f"delta_{k}"] for r in dd])
                worst = int(np.nanargmax(abs(after-full[k])))
                stats.append(dict(**ids,metric=k,n_slips=len(dd),baseline=orig[k],variant=variant[k],delta=full[k],
                                  min_after_delete=np.nanmin(after),max_after_delete=np.nanmax(after),
                                  max_abs_shift=abs(after[worst]-full[k]),most_influential=dd[worst]["slip_id"],
                                  positive_after_delete=int((after>0).sum()),negative_after_delete=int((after<0).sum())))
    common = ["view","mode","comparison","scenario","seeds","seed_ids"]
    save(dest,"slip_influence",rows,common+["slip_id","removed","n_left"]+
         [name for k in RATES for name in (f"delta_{k}",f"influence_{k}")])
    save(dest,"slip_summary",stats,common+["metric","n_slips","baseline","variant","delta","min_after_delete",
         "max_after_delete","max_abs_shift","most_influential","positive_after_delete","negative_after_delete"])


def replay(model_root, audits, dest):
    # Only unpickle trusted classifiers created by fit_fusion.py in the local experiment.
    import joblib
    import pyarrow
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    from bambooscribe.efe15k_search import design
    results = []
    for a in audits:
        v,m,s,f = a["view"],a["mode"],a["seed"],a["fold"]
        folder = model_root/v/f
        plan = load(folder/f"{m}.json")
        selected = plan["recipe"]["selected"]
        check(len(set(selected))==len(selected)==16, f"Invalid feature recipe: {folder} {m}")
        check(np.isclose(plan["thresholds"][str(s)],a["threshold"],atol=1e-10,rtol=0), "Changed threshold")
        weight_path = folder/f"{m}_{s}.joblib"
        if "weights" in plan:
            check(sha(weight_path)==plan["weights"][str(s)], f"Changed classifier: {weight_path}")
        bank_marker = folder/f"bank_done_{s}.json"
        clf = joblib.load(weight_path)
        for part in ("val","test"):
            path = folder/f"{m}_{s}_{part}.csv"
            check(sha(path)==a[part+"_sha256"], f"Predictions changed since evaluation: {path}")
            pred = read(path)
            source = folder/f"{s}_{part}.parquet"
            if bank_marker.exists():
                check(sha(source)==load(bank_marker)["files"][source.name], f"Changed bank: {source}")
            bank = pd.read_parquet(source,use_threads=False)
            check(bank.shape==(len(pred),111), f"Unexpected feature dimensions: {folder}, {part}")
            scores = clf.decision_function(design(bank,selected))
            gap = float(np.abs(scores-pred.score.to_numpy()).max())
            diff = int(np.sum((scores>=a["threshold"])!=pred.prediction.to_numpy()))
            check(gap<1e-8 and diff==0, f"Replay mismatch at {path}, max gap {gap}, changed predictions {diff}")
            results.append(dict(view=v,mode=m,seed=s,fold=f,subset=part,n=len(pred),max_score_diff=gap,changes=diff,
                                scores_sha256=a[part+"_sha256"],classifier_sha256=sha(weight_path),bank_sha256=sha(source)))
    save(dest,"replay",results)
    print("Replayed",len(results),"score files. Largest score difference",max(r["max_score_diff"] for r in results),flush=True)


def evaluate(model_root,dest,strict=False,do_replay=False):
    z = metadata()
    scores,audits,byfold,status = {},[],[],[]
    dest.mkdir(parents=True,exist_ok=True)
    for v in VIEWS:
        for m in MODES:
            for s in SEEDS:
                missing = []
                for f in FOLDS:
                    for part in ("val","test"):
                        path = model_root/v/f/f"{m}_{s}_{part}.csv"
                        if not path.is_file() or path.stat().st_size==0:
                            missing.append(f"{f}/{part}")
                status.append(dict(view=v,mode=m,seed=s,complete=not missing,missing="|".join(missing)))
                if missing:
                    continue
                audit,fold,outcomes = fold_scores(z,model_root,v,m,s)
                audits.extend(audit)
                byfold.extend(fold)
                scores[v,m,s] = outcomes
    save(dest,"status",status)
    if not scores:
        if strict:
            raise RuntimeError("No complete view/mode/seed triplet of folds. See status.csv.")
        print("No complete three-fold predictions yet. See status.csv.",flush=True)
        return None
    save(dest,"audit",audits)
    save(dest,"by_fold",byfold)
    table = summaries(z,scores,dest)
    print("Evaluated",len(scores),"of",len(status),"view/mode/seed combinations",flush=True)
    print(table[["view","mode","seeds","comparison","scenario","acc","ba","far","frr","cross_title_recall"]].round(5).to_string(index=False),flush=True)
    influence(z,scores,dest)
    if strict and len(scores)!=len(status):
        raise RuntimeError(f"Only {len(scores)} of {len(status)} combinations available. See status.csv.")
    if do_replay:
        replay(model_root,audits,dest)
    return table


def self_test(do_replay):
    # Isolated synthetic directory. Reuse legacy predictions as A and B so every variant delta must be zero.
    with tempfile.TemporaryDirectory(prefix="evaluation_SELF_TEST_",dir=HERE) as temp:
        base = Path(temp)
        dest = base/"scratch"
        for v in "AB":
            for f in FOLDS:
                d = base/"synthetic"/v/f
                d.mkdir(parents=True)
                shutil.copyfile(LEGACY/f/"locked.json",d/"locked.json")
                for s in SEEDS:
                    if do_replay:
                        shutil.copyfile(LEGACY/f/f"fusion_{s}.joblib",d/f"locked_{s}.joblib")
                        for part in ("val","test"):
                            fn = f"{s}_{part}.parquet"
                            shutil.copyfile(LEGACY/f/fn,d/fn)
                    for orig,part in [(f"val_{s}.csv","val"),(f"{s}.csv","test")]:
                        shutil.copyfile(LEGACY/f/orig,d/f"locked_{s}_{part}.csv")
        print("SELF TEST ONLY: duplicated old folds, no image-study findings.",flush=True)
        table = evaluate(base/"synthetic",dest,do_replay=do_replay)
        ref = read(LEGACY/"summary.csv")
        for _,r in table.iterrows():
            expected = ref[(ref.scenario==r.scenario)&(ref.comparison==r.comparison)]
            check(len(expected)==1 and all(abs(r[k]-expected.iloc[0][k])<1e-12 for k in RATES),
                  "Legacy summary mismatch")
        check((read(dest/"slip_summary.csv").max_abs_shift==0).all(), "Identical models changed under deletion")
        fold = read(dest/"by_fold.csv")
        ref = read(LEGACY/"by_fold.csv")
        for v in "AB":
            check(np.allclose(fold.loc[fold.view==v,"auc"].to_numpy(),ref.auc.to_numpy(),atol=1e-12,rtol=0),
                  "Per-fold AUC mismatch")
        print("SELF TEST PASSED: old summary, per-fold AUC and zero paired deletion effect.",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-all",action="store_true",help="Fail if any of the 108 model outputs is missing.")
    ap.add_argument("--replay",action="store_true",help="Recompute scores from local classifiers and feature banks after writing tables.")
    ap.add_argument("--self-test",action="store_true",help="Use temporary legacy fixtures only and do not write official results.")
    opts=ap.parse_args()
    with threadpool_limits(limits=2):
        if opts.self_test:
            self_test(opts.replay)
        else:
            evaluate(HERE/"models",HERE/"results",opts.require_all,opts.replay)

