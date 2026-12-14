"""Grouped inner-fold fitness and a serializable outer SVM for numerical feature programs."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .evolutionary_features import ProgramTransformer, pair_bank
from .experiment import CLASSIC, digest, read_table
from .metric_learning import Kissme, symmetric_pairs
from .model import ImageReducer
from .split import components, controlled_pairs

BASE = Path("splits/archive_pilot")
INNER = Path("splits/efe_inner")
CACHE = Path("artifacts/features")
PREPARED = CACHE / "efe_inner"
ROUTES = {"classic": tuple(CLASSIC), "fusion": (*CLASSIC, "dinov2")}
FOLDS = 3
SEED = 64491
TRAIN_PAIRS, VALID_PAIRS = 1200, 600
SPLIT_KEYS = ["family", "sha256", "original_image_id", "duplicate_group", "source_group", "manuscript_id", "slip_id"]
FEATURE_CODE = ["efe_eval.py", "evolutionary_features.py", "model.py", "metric_learning.py", "split.py"]


def hash_object(item):
    payload = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def dump_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def image_folds(outer, seed=SEED):
    if outer.empty or not outer.split.eq("train").all():
        raise ValueError("Inner folds require exclusively outer training images")
    if not outer.image_id.is_unique or outer.scribe_id.eq("").any() or outer.image_id.eq("").any():
        raise ValueError("Duplicate or missing training image identifiers or labels")
    data = outer.sort_values("image_id").copy()
    data["inner_group"] = components(data,SPLIT_KEYS)
    if data.groupby("inner_group").scribe_id.nunique().max() > 1:
        raise ValueError("Inner data have an unresolved cross-scribe source group")
    data["inner_fold"] = -1
    rng = np.random.default_rng(seed)
    total = np.zeros(FOLDS,dtype=int)
    for _, block in data.groupby("scribe_id",sort=True):
        groups = sorted(block.groupby("inner_group").groups)
        rng.shuffle(groups)
        sizes = block.inner_group.value_counts()
        groups.sort(key=lambda key:-sizes[key])
        writer_count = np.zeros(FOLDS,dtype=int)
        for group in groups:
            i = min(rng.permutation(FOLDS),key=lambda k:(writer_count[k],total[k]))
            data.loc[block.index[block.inner_group.eq(group)],"inner_fold"] = i
            writer_count[i] += sizes[group]
            total[i] += sizes[group]
    return data[["image_id","scribe_id","inner_group","inner_fold"]]


def freeze_inner(base=BASE, inner=INNER):
    base,inner = Path(base),Path(inner)
    protocol = json.loads((base/"protocol.json").read_text())
    source = base/"images.csv"
    if digest(source) != protocol["sha256"][source.name]:
        raise ValueError("Outer image manifest differs from protocol")
    settings = dict(outer_images_sha256=digest(source), outer_protocol_sha256=digest(base/"protocol.json"),
                    seed=SEED,folds=FOLDS,train_pairs=TRAIN_PAIRS,validation_pairs=VALID_PAIRS,
                    train_pair_seeds=[SEED+10*i+1 for i in range(FOLDS)],
                    validation_pair_seeds=[SEED+10*i+2 for i in range(FOLDS)],grouping_evidence=SPLIT_KEYS)
    if inner.exists():
        record = json.loads((inner/"protocol.json").read_text())
        if any(record.get(k) != v for k,v in settings.items()) or any(
                digest(inner/name) != sha for name,sha in record["sha256"].items()):
            raise ValueError("Frozen inner protocol has different settings or manifests")
        return record
    outer=read_table(source)
    images=image_folds(outer.loc[outer.split.eq("train")])
    inner.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=inner.parent) as tmp:
        stage=Path(tmp)/"inner"
        stage.mkdir()
        images.to_csv(stage/"images.csv",index=False)
        counts = []
        for i in range(FOLDS):
            for name, subset, budget, seed in [
                ("train",images[images.inner_fold.ne(i)],TRAIN_PAIRS,settings["train_pair_seeds"][i]),
                ("val",images[images.inner_fold.eq(i)],VALID_PAIRS,settings["validation_pair_seeds"][i])]:
                pairs=controlled_pairs(subset,budget,seed)
                if len(pairs)!=budget or int(pairs.label.sum())!=budget//2:
                    raise ValueError(f"Insufficient independent pairs for {i}/{name}")
                pairs.to_csv(stage/f"fold_{i}_{name}.csv",index=False)
                counts.append({"fold":i,"part":name,"images":len(subset),"image_groups":subset.inner_group.nunique(),
                               "writers":subset.scribe_id.nunique(),"writers_with_positive_pairs":
                               len(set(subset.set_index("image_id").scribe_id.loc[pairs.loc[pairs.label.eq(1),"image_a"]]))})
        record={**settings,"counts":counts,"sha256":{p.name:digest(p) for p in sorted(stage.glob("*.csv"))}}
        dump_json(stage/"protocol.json",record)
        try:
            stage.rename(inner)
        except OSError:
            if not inner.is_dir():
                raise
            return freeze_inner(base,inner)
    return record


def load_raw(images, route, cache_dir=CACHE):
    """Only return descriptors in the caller's image order; cache includes no identifiable program inputs."""
    cache_dir=Path(cache_dir)
    names=ROUTES[route]
    result={}
    for name in (["classic","dinov2"] if "dinov2" in names else ["classic"]):
        with np.load(cache_dir/(name+".npz"),allow_pickle=False) as loaded:
            index=pd.Index(loaded["image_ids"].astype(str))
            if not index.is_unique or not images.image_id.is_unique:
                raise ValueError("Duplicate image identifiers")
            ix=index.get_indexer(images.image_id)
            if (ix<0).any():
                raise ValueError(f"Missing {name} image")
            if name=="classic":
                if "split" in images and not np.array_equal(loaded["splits"][ix].astype(str),images.split.astype(str)):
                    raise ValueError("Outer split differs from cache")
                if not np.array_equal(loaded["scribes"][ix].astype(str),images.scribe_id.astype(str)):
                    raise ValueError("Writer label differs from cache")
                for feature in CLASSIC:
                    result[feature]=loaded[feature][ix]
            else:
                result[name]=loaded["vectors"][ix]
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Invalid numerical features")
    return result


def pair_indices(images,pairs):
    """Map a single fold's fixed manifest to local array indices, validating labels and uniqueness."""
    index=pd.Index(images.image_id)
    ia,ib=index.get_indexer(pairs.image_a),index.get_indexer(pairs.image_b)
    if not index.is_unique or np.any(ia<0) or np.any(ib<0):
        raise ValueError("Pair endpoints outside fold")
    if (pairs.image_a>=pairs.image_b).any() or pairs.duplicated(["image_a","image_b"]).any() or not pairs.pair_id.is_unique:
        raise ValueError("Invalid or duplicate unordered pair")
    if not pairs.label.astype(str).isin(["0","1"]).all():
        raise ValueError("Invalid pair labels")
    y=pairs.label.to_numpy(dtype=int)
    writers=images.scribe_id.to_numpy()
    if set(y)!={0,1} or not np.array_equal(y.astype(bool),writers[ia]==writers[ib]):
        raise ValueError("Pair labels disagree with writer identity")
    return ia,ib,y


def _design(base, bank, fitted, metric_distance=None):
    parts=[base]
    if fitted is not None:
        parts.append(fitted.transform(bank))
    if metric_distance is not None:
        parts.append(np.asarray(metric_distance).reshape(-1,1))
    return np.column_stack(parts)


def _classifier():
    return make_pipeline(StandardScaler(),SVC(kernel="rbf",C=1.,gamma="scale",cache_size=96))


class OuterSVM:
    """Portable fold-local preprocessing, optional program and KISSME scalar, and fixed RBF-SVM."""
    def __init__(self,route,program=None,kissme=False):
        self.route,self.program,self.kissme=route,program,kissme

    def fit(self, raw, ia, ib, y):
        raw={k:raw[k] for k in ROUTES[self.route]}
        y=np.asarray(y,dtype=int)
        self.reducer_=ImageReducer(ROUTES[self.route],32).fit(raw)
        x=self.reducer_.transform(raw)
        a,b=x[ia],x[ib]
        self.metric_=Kissme().fit(a-b,y) if self.kissme else None
        bank=pair_bank(raw,ia,ib) if self.program is not None else None
        self.transformer_=ProgramTransformer(self.program).fit(bank) if self.program is not None else None
        distance=self.metric_.distance(a-b) if self.metric_ is not None else None
        design=_design(symmetric_pairs(a,b),bank,self.transformer_,distance)
        self.classifier_=_classifier().fit(design,y)
        self.n_features_=design.shape[1]
        return self

    def score(self,raw,ia,ib):
        raw={k:raw[k] for k in ROUTES[self.route]}
        x=self.reducer_.transform(raw)
        a,b=x[ia],x[ib]
        bank=pair_bank(raw,ia,ib) if self.program is not None else None
        distance=self.metric_.distance(a-b) if self.metric_ is not None else None
        design=_design(symmetric_pairs(a,b),bank,self.transformer_,distance)
        return self.classifier_.decision_function(design)


def _prepare_fold(raw,images,train_pairs,valid_pairs,fold,route):
    splits=[]
    for mask,pairs in [(images.inner_fold.ne(fold),train_pairs),(images.inner_fold.eq(fold),valid_pairs)]:
        ix=np.flatnonzero(mask)
        split_raw={k:v[ix] for k,v in raw.items()}
        ia,ib,y=pair_indices(images.iloc[ix],pairs)
        splits.append((split_raw,ia,ib,y))
    train,valid=splits
    reducer=ImageReducer(ROUTES[route],32).fit(train[0])
    prepared={}
    metric=None
    for key,(features,ia,ib,y) in zip(["train","val"],[train,valid]):
        xs=reducer.transform(features)
        a,b=xs[ia],xs[ib]
        if key=="train":
            metric=Kissme().fit(a-b,y)
        prepared[key]={"raw_pair":symmetric_pairs(a,b), "distance":metric.distance(a-b), "y":y,
                       "bank":pair_bank(features,ia,ib)}
    return prepared


def prepared_path(route,base=BASE,inner=INNER,cache_dir=CACHE,prepared_dir=PREPARED):
    """Return a private trusted numeric cache shared by candidates; never cache a fitted program across folds."""
    record=freeze_inner(base,inner)
    cache_dir=Path(cache_dir)
    files=["classic.npz"] + (["dinov2.npz"] if route=="fusion" else [])
    source=Path(__file__).parent
    sig={"route":route,"protocol_sha256":hash_object(record),"components":32,
         "cache_sha256":{k:digest(cache_dir/k) for k in files},"code_sha256":{k:digest(source/k) for k in FEATURE_CODE}}
    folder=Path(prepared_dir)
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/f"{route}-{hash_object(sig)[:20]}.joblib"
    if target.exists():
        return target
    images=read_table(Path(inner)/"images.csv")
    images["inner_fold"]=images.inner_fold.astype(int)
    images["split"]="train"
    raw=load_raw(images,route,cache_dir)
    data=[]
    started=time.perf_counter()
    for i in range(FOLDS):
        train=read_table(Path(inner)/f"fold_{i}_train.csv")
        valid=read_table(Path(inner)/f"fold_{i}_val.csv")
        data.append(_prepare_fold(raw,images,train,valid,i,route))
    with tempfile.NamedTemporaryFile(dir=folder,suffix=".joblib",delete=False) as fh:
        tmp=Path(fh.name)
    try:
        joblib.dump({"signature":sig,"folds":data,"preparation_seconds":time.perf_counter()-started},tmp)
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def score_program(folds,program,kissme=False):
    """Score a single vetted numerical program on frozen numeric folds; no held-out tuning."""
    rows=[]
    for fold,blocks in enumerate(folds):
        start=time.perf_counter()
        tr,va=blocks["train"],blocks["val"]
        transformer=ProgramTransformer(program).fit(tr["bank"]) if program is not None else None
        train=_design(tr["raw_pair"],tr["bank"],transformer,tr["distance"] if kissme else None)
        valid=_design(va["raw_pair"],va["bank"],transformer,va["distance"] if kissme else None)
        scores=_classifier().fit(train,tr["y"]).decision_function(valid)
        extra=transformer.get_feature_names_out().tolist() if transformer is not None else []
        rows.append({"fold":fold,"auc":float(roc_auc_score(va["y"],scores)),
                     "balanced_accuracy":float(balanced_accuracy_score(va["y"],scores>=0)),
                     "features":int(train.shape[1]),"program_features":len(extra),"feature_names":extra,
                     "seconds":time.perf_counter()-start})
    auc=np.array([r["auc"] for r in rows]);ba=np.array([r["balanced_accuracy"] for r in rows])
    return {"status":"ok","folds":rows,"mean_auc":float(auc.mean()),"mean_ba":float(ba.mean()),
            "std_auc":float(auc.std(ddof=1)),"std_ba":float(ba.std(ddof=1)),
            "mean_program_features":float(np.mean([r["program_features"] for r in rows])),
            "seconds":sum(r["seconds"] for r in rows)}


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU,(40,45))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    # macOS does not enforce RLIMIT_AS uniformly; the DSL additionally limits rows, depth and column count.
    if sys.platform.startswith("linux"):
        current=resource.getrusage(resource.RUSAGE_SELF)
        vm_kb=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmSize:")))
        cap=max(2*1024**3,vm_kb*1024+512*1024**2)
        resource.setrlimit(resource.RLIMIT_AS,(cap,cap))


def evaluate_candidates(route,candidates,output,cache_file):
    """Append completed successes/failures to a resumable, candidate-hashed JSONL archive."""
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    key=digest(cache_file)
    done={}
    if output.is_file():
        for line in output.read_text().splitlines():
            if line.strip():
                row=json.loads(line)
                if row["route"]!=route or row["prepared_sha256"]!=key:
                    raise ValueError("Existing results use different inner-fold data or code")
                if row["id"] in done:
                    raise ValueError("Repeated candidate ID in archive")
                done[row["id"]]=row["candidate_sha256"]
    if not isinstance(candidates,list) or not candidates:
        raise ValueError("Candidate batch must be a nonempty JSON list")
    seen=set()
    for candidate in candidates:
        ident=candidate["id"]
        if not isinstance(ident,str) or not ident or ident in seen or "program" not in candidate:
            raise ValueError("Each candidate needs a unique nonempty id and program")
        seen.add(ident)
        h=hash_object(candidate)
        if ident in done:
            if done[ident]!=h:
                raise ValueError(f"Modified candidate: {ident}")
            continue
        start=time.perf_counter()
        env={**os.environ, **{k:"1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
                                              "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")}}
        try:
            call=subprocess.run([sys.executable,"-m","bambooscribe.efe_eval","worker","--prepared",str(cache_file)],
                                input=json.dumps(candidate),text=True,capture_output=True,env=env,timeout=60)
            if call.returncode!=0:
                raise ValueError(call.stderr.strip()[-1000:] or f"worker exit {call.returncode}")
            result=json.loads(call.stdout)
        except (ValueError,subprocess.TimeoutExpired) as err:
            result={"status":"failed","error":str(err)}
        row={**candidate,**result,"route":route,"candidate_sha256":h,"prepared_sha256":key,"id":ident,
             "wall_seconds":time.perf_counter()-start}
        with output.open("a",encoding="utf-8") as handle:
            handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(f"{route} {ident}: {result.get('mean_auc',result['status'])}",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_subparsers(dest="action",required=True)
    prep=action.add_parser("prepare")
    prep.add_argument("--route",choices=ROUTES)
    search=action.add_parser("search")
    search.add_argument("--route",choices=ROUTES,required=True)
    search.add_argument("--candidates",type=Path,required=True)
    search.add_argument("--output",type=Path,required=True)
    worker=action.add_parser("worker")
    worker.add_argument("--prepared",type=Path,required=True)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.action=="prepare":
            if args.route:
                print(prepared_path(args.route))
            else:
                print(json.dumps(freeze_inner()["counts"]))
        elif args.action=="search":
            evaluate_candidates(args.route,json.loads(args.candidates.read_text()),args.output,prepared_path(args.route))
        else:
            _limits()
            candidate=json.load(sys.stdin)
            if type(candidate.get("kissme",False)) is not bool:
                raise ValueError("kissme must be boolean")
            data=joblib.load(args.prepared)
            result=score_program(data["folds"],candidate["program"],candidate.get("kissme",False))
            print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    main()
