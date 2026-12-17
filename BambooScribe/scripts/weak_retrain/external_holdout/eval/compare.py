"""Compare archived uncentered projection fusion against two external encoders.

Each row is read from a fixed pair manifest. Validation alone determines the
threshold. A result includes only seeds with three complete folds for every
model in that result. See README.md for the independent replay and controls.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from itertools import combinations
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
HERE = Path(__file__).resolve().parent
EXT = HERE.parent
ROOT = EXT.parent
LEGACY = ROOT/"legacy_holdout"
LOCAL = ROOT/"norm_audit"
BUNDLE = ROOT/"assets"/"bundle"
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve
from threadpoolctl import threadpool_limits
from bambooscribe.model import validation_threshold, measure

ARM = "uncentered_l2"
MODELS = (ARM,"wang","mdr")
SEEDS = (42,123,2026)
SCENARIOS = ("seen","unseen","seen_strict","both_unseen")
FOLDS = {
    "A": {"Bao Xun", "Bie Gua", "Huang Men"},
    "B": {"Yin Zhi", "Ming Xun", "Liang Chen", "Feng Xu Zhi Ming"},
    "C": {"Guan Zhong", "Shi Fa", "Chu Ju", "Cheng Wu"},
}
KEYS = ["pair_id", "image_a", "image_b", "label"]
RATES = ("accuracy", "balanced_accuracy", "frr", "far", "same_title_recall", "cross_title_recall")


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
                accuracy=mean(ok[subset]),balanced_accuracy=(tpr+tnr)/2,frr=1-tpr,far=1-tnr,
                same_title_recall=mean(ok[same]),cross_title_recall=mean(ok[cross]),
                same_title_positives=int(same.sum()),cross_title_positives=int(cross.sum()))



def threshold(y,score):
    """Recompute maximum Youden J, preferring the highest validation cutoff on ties."""
    fp,tp,cuts = roc_curve(y,score,drop_intermediate=False)
    cuts[0] = np.nextafter(np.max(score),np.inf,dtype=np.float64)
    result = validation_threshold(y,score)
    check(result==float(cuts[np.argmax(tp-fp)]),'Youden implementation mismatch')
    return result


def check_table(path,table,score_col,pred_col=None):
    df = read(path)
    check(df[KEYS].equals(table),f"Pair ID, order, endpoints, label mismatch: {path}")
    score = df[score_col].to_numpy(dtype=np.float64)
    check(np.isfinite(score).all(),f"Non-finite scores: {path}")
    if pred_col is not None:
        check(df[pred_col].isin([0,1]).all(),f"Bad prediction: {path}")
    return score, None if pred_col is None else df[pred_col].to_numpy()


def aligned(z,root,model,fold,seed):
    is_local = model==ARM
    verify_epochs,verify_hashes,epochs = False,False,10
    if is_local:
        d = LOCAL/fold
        vp,tp,sp = d/f"val_{seed}.csv", d/f"test_{seed}.csv", d/"audit.csv"
        audit = read(sp)
        audit = audit[(audit.arm==ARM)&(audit.seed==seed)&(audit.fold==fold)]
        check(len(audit)==1,f"Missing local lock: {fold}/{seed}")
        cut = float(audit.threshold.iloc[0])
        epoch = 10  # bambooscribe.arc_head.EPOCHS, no checkpoint selection
        val,vpred = check_table(vp,z["val"][fold],ARM)
        test,tpred = check_table(tp,z["test"],ARM,ARM+"_pred")
    else:
        d = root/model/fold/str(seed)
        vp,tp,sp = d/"val.csv",d/"test.csv",d/"summary.json"
        info = load(sp)
        check(info["fold"]==fold and int(info["seed"])==seed,f"Wrong fold/seed: {sp}")
        cut = float(info["threshold"])
        epoch = int(info["epoch"])
        check(epoch>=1,f"Missing epoch: {sp}")
        epochs = int(info["epochs"]) if "epochs" in info else None
        for key in ("heldout","excluded"):
            if key in info:
                check(set(info[key])==FOLDS[fold],f"Wrong held groups: {sp}")
        if "files" in info:
            for path in (vp,tp):
                check(info["files"][path.name]==sha(path),f"Wrong archived digest: {path}")
            verify_hashes = True
        hp = d/"history.json"
        if hp.is_file():
            if "files" in info:
                check(info["files"]["history.json"]==sha(hp),f"Wrong history digest: {hp}")
            history = load(hp)
            best = max(history,key=lambda r:(r["val"]["balanced_accuracy"],r["val"]["auc"]))
            check((epochs is None or len(history)==epochs) and best["epoch"]==epoch and
                  best["val"]["threshold"]==cut,f"Wrong best validation epoch or cutoff: {hp}")
            verify_epochs = True
        val,vpred = check_table(vp,z["val"][fold],"score","prediction")
        test,tpred = check_table(tp,z["test"],"score","prediction")
    vy,y = z["val"][fold].label.to_numpy(),z["y"]
    th = threshold(vy,val)
    check(np.isfinite(cut) and np.isclose(th,cut,atol=1e-10,rtol=0),f"Wrong validation cutoff {d}, {seed}: {cut} vs {th}")
    for scores,pred,part in ((val,vpred,"val"),(test,tpred,"test")):
        check(np.array_equal(scores>=th,scores>=cut),f"Threshold rounding changes {part} decisions: {d}")
        if pred is not None:
            check(np.array_equal(scores>=th,pred),f"Wrong {part} predictions: {d}, {seed}")
    val_auc = roc_auc_score(vy,val)
    if is_local:
        check(np.isclose(val_auc,audit.val_auc.iloc[0],atol=1e-12,rtol=0),f"Wrong local validation AUC: {sp}")
    if not is_local:
        for part,labels,scores in (("val",vy,val),("test",y,test)):
            reported = info.get(part,{})
            if isinstance(reported,dict):
                for k,value in measure(labels,scores,cut).items():
                    if k in reported:
                        check(np.isclose(reported[k],value,rtol=0,atol=1e-10),f"Archived metric differs: {sp} {part} {k}")
    record = dict(model=model,fold=fold,seed=seed,epoch=epoch,epochs=epochs,epoch_verified=verify_epochs,
                  file_hashes_verified=verify_hashes,threshold=cut,validation_cutoff=th,
                  val_auc=val_auc,val_acc=np.mean((val>=cut)==vy),n_val=len(val),n_test=len(test),
                  val_predictions_archived=vpred is not None,n_equal_val=int((val==cut).sum()),
                  n_equal_test=int((test==cut).sum()),test_predictions_changed=int(((test>=cut)!=tpred).sum()),
                  val_sha256=sha(vp),test_sha256=sha(tp),summary_sha256=sha(sp))
    return record,val,test


def replay_local(z,scores,dest,seeds):
    """Rebuild the 17 projection features, then use the archived 94 companion columns."""
    os.chdir(ROOT)
    import torch,joblib,pyarrow
    torch.set_num_threads(3)  # match norm_audit/ablate.py on the original CPU
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    from bambooscribe.arc_head import pair_features,EPOCHS
    from bambooscribe.arc_search import merge
    from bambooscribe.arc_views import KEYS as DINO
    from bambooscribe.efe15k_search import design
    check(EPOCHS==10,"Historical projection epoch count changed")
    cache = BUNDLE/"features.npz"
    check(sha(cache)==load(ROOT/"gpu4060/checksums.json")["features.npz"],"Feature source changed")
    with np.load(cache,allow_pickle=False) as data:
        index = pd.Index(data["image_id"])
        check(index.is_unique and index.tolist()==read(BUNDLE/"images.csv").image_id.tolist(),"Feature order mismatch")
        x = torch.from_numpy(np.stack([data[k] for k in [*("o_"+k for k in DINO),"b_avg6","b_avg9"]],axis=1))
    replay = []
    for f in FOLDS:
        d,orig = LOCAL/f,LEGACY/f
        cols = load(orig/"locked.json")["recipe"]["selected"]
        check(len(cols)==len(set(cols))==16,"Wrong legacy feature count")
        for seed in seeds:
            hp,cp = d/f"{seed}_{ARM}.pt",d/f"{seed}_{ARM}.joblib"
            model = joblib.load(cp)
            state = torch.load(hp,map_location="cpu",weights_only=True)
            check("scale" not in state and state["mean"].shape==x.shape[1:],"Unexpected projection")
            # arc_head.transform is normalize(v - mean, dim=2). Zeroing only the
            # temporary in-memory mean independently reconstructs uncentered L2.
            state["mean"] = torch.zeros_like(state["mean"])
            log,sv,st = scores[ARM,seed,f]
            for part,pairs,archived in [("val",z["val"][f],sv),("test",z["test"],st)]:
                i,j = index.get_indexer(pairs.image_a),index.get_indexer(pairs.image_b)
                check(min(i.min(),j.min())>=0,"Unknown endpoint")
                updated = merge(pair_features(state,x,i,j))
                path = orig/f"{seed}_{part}.parquet"
                bank = pd.read_parquet(path,use_threads=False)
                check(bank.shape==(len(pairs),111) and list(bank.columns[:17])==list(updated.columns),
                      f"Feature layout mismatch: {path}")
                features = pd.concat([updated,bank.iloc[:,17:]],axis=1)
                actual = model.decision_function(design(features,cols))
                diff = float(np.max(abs(actual-archived)))
                changes = int(((actual>=log["threshold"])!=(archived>=log["threshold"])).sum())
                if part=="val":
                    rebuilt = threshold(pairs.label.to_numpy(),actual)
                    check(abs(rebuilt-log["threshold"])<1e-8, f"Different validation cutoff: {f}/{seed}")
                check(diff<1e-8 and changes==0,f"Projection replay mismatch: {f}/{seed}/{part}: {diff}, {changes}")
                replay.append(dict(fold=f,seed=seed,split=part,n=len(pairs),max_abs_difference=diff,
                    changed_predictions=changes,projection_sha256=sha(hp),classifier_sha256=sha(cp),
                    bank_sha256=sha(path),formula_sha256=sha(orig/"locked.json")))
    save(dest,"local_replay",replay)
    print("Projection replay",len(replay),"files. Max error",max(r["max_abs_difference"] for r in replay),
          "test decisions changed",sum(r["changed_predictions"] for r in replay if r["split"]=="test"),flush=True)

def scenario_mask(z,t):
    return z["equal"] if t in ("seen_strict","both_unseen") else np.ones(len(z["y"]),dtype=bool)


def summarize(z,scores,models,seeds,dest):
    all_results,by_seed,by_fold,summary,negative = {},[],[],[],[]
    pair = z["meta"].copy()
    seed_ids = "|".join(map(str,seeds))
    for model in models:
        for seed in seeds:
            correct=[]
            for k,f in enumerate(FOLDS):
                log,_,test = scores[model,seed,f]
                ok = ((test>=log["threshold"])==z["y"]).astype(float)
                correct.append(ok)
                for scenario,mask in [("seen",z["levels"][k]==0),("unseen",z["levels"][k]>0),
                                      ("both_unseen",z["levels"][k]==2)]:
                    stats = metrics(z,ok,mask)
                    by_fold.append(dict(model=model,seed=seed,fold=f,scenario=scenario,epoch=log["epoch"],
                        threshold=log["threshold"],auc=roc_auc_score(z["y"][mask],test[mask]),**stats))
            for t in SCENARIOS:
                eligible = {"seen":z["levels"]==0,"seen_strict":z["levels"]==0,
                            "unseen":z["levels"]>0,"both_unseen":z["levels"]==2}[t]
                use = scenario_mask(z,t)
                n = eligible.sum(0)
                check(n[use].min()>0, "Ineligible pair")
                ok = np.sum(np.stack(correct)*eligible,axis=0)/np.maximum(n,1)
                ok[~use] = np.nan
                all_results[model,seed,t] = ok
                stats = metrics(z,ok,use)
                by_seed.append(dict(model=model,seed=seed,scenario=t,**stats))
                if t in ("seen","unseen"):
                    pair[f"{model}_{seed}_{t}"] = ok
        for t in SCENARIOS:
            use = scenario_mask(z,t)
            tmp = [r for r in by_seed if r["model"]==model and r["scenario"]==t]
            ok = np.mean([all_results[model,s,t] for s in seeds],axis=0)
            all_results[model,None,t] = ok
            rec = dict(model=model,scenario=t,seeds=len(seeds),seed_ids=seed_ids,**metrics(z,ok,use))
            for k in RATES:
                check(abs(rec[k]-np.mean([r[k] for r in tmp]))<1e-12,f"Wrong seed weighting: {t} {k}")
            rec["sd_ba"] = float(np.std([r["balanced_accuracy"] for r in tmp],ddof=1)) if len(seeds)>1 else np.nan
            summary.append(rec)
        for name,mask in [("one_unknown",z["negative"] & ~z["equal"]),("two_unknown",z["negative"] & z["equal"])]:
            negative.append(dict(model=model,seed_ids=seed_ids,category=name,n=int(mask.sum()),
                                 seen_far=1-mean(all_results[model,None,"seen"][mask]),
                                 unseen_far=1-mean(all_results[model,None,"unseen"][mask])))
    for key,records,target in [("by_seed",by_seed,["seed","scenario"]),("by_fold",by_fold,["seed","fold","scenario"]),
                               ("summary",summary,["scenario"])]:
        reference = read(LOCAL/f"{key}.csv")
        reference = reference.loc[reference.method==ARM].set_index(target)
        for r in records:
            if r["model"]!=ARM:
                continue
            k = tuple(r[q] for q in target) if len(target)>1 else r["scenario"]
            ref = reference.loc[k]
            for name in ("accuracy","balanced_accuracy","far","frr","cross_title_recall","auc","n","sd_ba"):
                if name not in ref.index or (key=="summary" and seeds!=SEEDS):
                    continue
                check(abs(ref[name]-r[name])<1e-12,f"Local {key} mismatch {k} {name}")
        save(dest,key,records)
    save(dest,"pair_correct_fractions",pair)
    save(dest,"negative_pairs",negative)
    print(pd.DataFrame(summary)[["model","scenario","seed_ids","n","accuracy","balanced_accuracy","far","frr","cross_title_recall"]].round(6).to_string(index=False),flush=True)
    return all_results


def influence(z,ok,models,seeds,dest):
    if len(models)==1:
        return
    meta = z["meta"]
    slips = sorted(set(meta.slip_a)|set(meta.slip_b))
    incident = {s:((meta.slip_a==s)|(meta.slip_b==s)).to_numpy() for s in slips}
    deltas,details,results = [],[],[]
    for left,right in combinations(models,2):
        for t in SCENARIOS:
            use = scenario_mask(z,t)
            ids = dict(model_left=left,model_right=right,scenario=t,seed_ids="|".join(map(str,seeds)))
            for seed in (*seeds,None):
                a,b = ok[left,seed,t],ok[right,seed,t]
                m1,m2 = metrics(z,a,use),metrics(z,b,use)
                full = {k:m1[k]-m2[k] for k in RATES}
                deltas.append(dict(**ids,seed=seed if seed is not None else "mean",**full))
            deleted = []
            for slip,touch in incident.items():
                if not (use&touch).any():
                    continue
                keep = use&~touch
                x,y = metrics(z,a,keep),metrics(z,b,keep)
                row = dict(**ids,slip_id=slip,removed=int((touch&use).sum()),n=int(keep.sum()))
                for k in RATES:
                    row["delta_"+k] = x[k]-y[k]
                    row["shift_"+k] = row["delta_"+k]-full[k]
                details.append(row)
                deleted.append(row)
            for k in RATES:
                d = np.array([r["delta_"+k] for r in deleted])
                i = int(np.nanargmax(np.abs(d-full[k])))
                results.append(dict(**ids,metric=k,n_slips=len(d),left=m1[k],right=m2[k],delta=full[k],
                    min_after_delete=float(np.nanmin(d)),max_after_delete=float(np.nanmax(d)),
                    max_abs_shift=float(abs(d[i]-full[k])),most_influential=deleted[i]["slip_id"],
                    positive_after_delete=int((d>0).sum()),negative_after_delete=int((d<0).sum())))
    save(dest,"paired_differences",deltas)
    save(dest,"slip_influence",details)
    save(dest,"slip_summary",results)


def available(root):
    complete = []
    status = []
    for seed in SEEDS:
        missing = []
        for m in MODELS[1:]:
            for f in FOLDS:
                src = root/m/f/str(seed)
                for fn in ("val.csv","test.csv","summary.json"):
                    if not (src/fn).is_file() or (src/fn).stat().st_size==0:
                        missing.append(f"{m}/{f}/{fn}")
        if not missing:
            complete.append(seed)
        status.append(dict(seed=seed,complete=not missing,missing="|".join(missing)))
    return tuple(complete),status


def evaluate(z,root,base,mode,local_replay=False):
    if mode=="local":
        models,seeds,folder = (ARM,),SEEDS,"local"
    else:
        common,status = available(root)
        save(base,"availability",status)
        if mode=="full" and common!=SEEDS:
            raise RuntimeError("Incomplete three-seed study. Inspect availability.csv. No full report written.")
        if not common:
            print("No joint complete seed. No comparison written. See availability.csv.",flush=True)
            return None
        models = MODELS
        seeds = common[:1] if mode=="first" else common
        folder = "full" if mode=="full" else mode+"_"+"_".join(map(str,seeds))
    dest = base/folder
    dest.mkdir(exist_ok=True,parents=True)
    print("Scope",mode,"models",models,"seeds",seeds,flush=True)
    scores = {(model,s,f):aligned(z,root,model,f,s) for model in models for s in seeds for f in FOLDS}
    if local_replay:
        replay_local(z,scores,dest,seeds)
    records = [v[0] for v in scores.values()]
    save(dest,"audit",records)
    result = summarize(z,scores,models,seeds,dest)
    influence(z,result,models,seeds,dest)
    provenance = dict(mode=mode,models=models,seeds=seeds,source=sha(Path(__file__)),
                      validation_rule="Validation Youden J, highest cutoff on ties; score >= threshold",
                      local_weight_replay=local_replay,
                      release={fn:sha(BUNDLE/fn) for fn in ("images.csv","test.csv")},
                      folds={f:dict(heldout=sorted(FOLDS[f]),digests={fn:sha(LEGACY/f/fn) for fn in
                               ("config.json","images.csv","val.csv","test.csv",*[f"train_{s}.csv" for s in seeds])}) for f in FOLDS})
    (dest/"provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf8")
    print("Verified",len(records),"model/fold/seed records",dest,flush=True)
    return dest


def self_test(z):
    """Isolated mocks only: exercise inclusion/exclusion, zero contrasts and explicit rejection."""
    with tempfile.TemporaryDirectory(prefix="MOCK_ONLY_",dir=HERE) as tmp:
        base = Path(tmp)
        print("Synthetic I/O tests only. No external benchmark results.",flush=True)
        for s in SEEDS:
            for f in FOLDS:
                rec,sv,st = aligned(z,base,ARM,f,s)
                for model in MODELS[1:]:
                    d = base/model/f/str(s)
                    d.mkdir(parents=True)
                    for part,q,v in [("val",z["val"][f],sv),("test",z["test"],st)]:
                        q.assign(score=v,prediction=(v>=rec["threshold"]).astype(int)).to_csv(d/f"{part}.csv",index=False)
                    (d/"summary.json").write_text(json.dumps({"threshold":rec["threshold"],"seed":s,"fold":f,"epoch":1}))
            if s==42:
                check(available(base)[0]==(42,), "Wrong first seed")
            if s==123:
                check(available(base)[0]==(42,123), "Wrong shared subset")
        first = evaluate(z,base,base,"first")
        check(set(read(first/"summary.csv").seed_ids.astype(str))=={"42"}, "Included extra seeds")
        full = evaluate(z,base,base,"full")
        check((read(full/"slip_summary.csv").max_abs_shift==0).all(),"Identical scores changed after deletion")
        p = base/"wang"/"A"/"123"/"summary.json"
        info = load(p)
        info["threshold"] += .01
        p.write_text(json.dumps(info))
        try:
            aligned(z,base,"wang","A",123)
        except ValueError as ex:
            check("Wrong validation cutoff" in str(ex),str(ex))
        else:
            raise ValueError("Invalid threshold not rejected")
        p.unlink()
        check(available(base)[0]==(42,2026),"Incomplete seed not removed")
        try:
            evaluate(z,base,base,"full")
        except RuntimeError as ex:
            check("Incomplete three-seed" in str(ex),str(ex))
        else:
            raise ValueError("Full mode accepted a missing fold")
    print("Self-test passed, no synthetic files retained.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--local",action="store_true",help="Audit all original uncentered_l2 scores and rebuild predictions from saved weights.")
    g.add_argument("--first",action="store_true",help="Use the first fully shared seed in order 42,123,2026.")
    g.add_argument("--common",action="store_true",help="Use the intersection of complete seeds for all three models.")
    g.add_argument("--require-all",action="store_true",help="Require 27 model/fold/seed combinations and all 54 prediction files.")
    g.add_argument("--self-test",action="store_true",help="Run an isolated I/O exercise with duplicated local predictions.")
    p.add_argument("--replay-local",action="store_true",help="Also replay local weights while comparing the selected seeds.")
    args = p.parse_args()
    z = metadata()
    if args.self_test:
        return self_test(z)
    mode = "local" if args.local else "first" if args.first else "common" if args.common else "full"
    evaluate(z,EXT,HERE,mode,args.local or args.replay_local)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

