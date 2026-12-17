"""Fit two fixed classifier swaps from this experiment's fold-excluded banks (CPU only)."""
import os, sys, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "3"
import numpy as np
import pandas as pd
import torch, pyarrow, sklearn, joblib
from threadpoolctl import threadpool_limits
from train_arc import SEEDS, digest, dump, design, classify, pairs, measure, validation_threshold

DS = ("mined","propagated","merged")
ARMS = {"fusion_16_svm":("fusion_16_lr","svm"),"efe_16_lr":("efe_16_svm","lr")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data(name):
    folder = ROOT / "datasets" / name
    base = ROOT / "outputs" / name / "arc"
    config = read(base/"config.json")
    assert config["name"] == name and config["seeds"] == list(SEEDS)
    assert config["bank_inputs"] == digest(folder/"manifest.json")
    assert config["code"] == digest(ROOT/"train_arc.py")
    for fn,h in read(folder/"manifest.json")["files"].items():
        assert digest(folder/fn) == h
    df = pd.read_csv(folder/"images.csv",keep_default_na=False)
    assert df.image_id.is_unique and df.groupby("slip_id").split.nunique().max() == 1
    return folder,base,config,df


def features(table, tag, recipe):
    if tag == "efe_16_lr":
        table = table.filter(regex="^old_").rename(columns=lambda s:s[4:])
        assert table.shape[1] == 94
    else:
        assert table.shape[1] == 111
    assert len(set(recipe)) == len(recipe) == 16
    x = design(table,recipe)
    assert x.shape == (len(table),16) and np.isfinite(x).all()
    return x


def fit_one(job):
    ds,seed = job
    start = time.monotonic()
    folder,base,_,df = data(ds)
    dest = OUT/ds
    dest.mkdir(exist_ok=True)
    cfg = read(base/"selection.json")
    tr = pairs(folder,df,f"train_{seed}")[0][-1]
    (_,_,vy),vr = pairs(folder,df,"val")
    train = pd.read_parquet(base/f"{seed}_train.parquet",use_threads=False)
    val = pd.read_parquet(base/f"{seed}_val.parquet",use_threads=False)
    assert len(train) == len(tr) == sum(f["pairs"] for f in read(base/f"folds_{seed}.json")) == 15000
    assert len(val) == len(vy) == 1200 and train.columns.equals(val.columns)
    source = {fn:digest(base/fn) for fn in ["config.json","selection.json",f"{seed}_train.parquet",
              f"{seed}_val.parquet",f"folds_{seed}.json",f"arc_{seed}.pt"]}
    rows = []
    lock = dict(dataset=ds,seed=seed,source=source,models={})
    for tag,(original,kind) in ARMS.items():
        recipe = cfg[original]["recipe"]["selected"]
        print("fit",ds,seed,tag,flush=True)
        model = classify(kind).fit(features(train,tag,recipe),tr)
        v = model.decision_function(features(val,tag,recipe))
        assert np.isfinite(v).all()
        threshold = validation_threshold(vy,v)
        metrics = measure(vy,v,threshold)
        weights = dest/f"{tag}_{seed}.joblib"
        joblib.dump(model,weights)
        path = dest/f"{tag}_{seed}_val.csv"
        vr.assign(score=v,prediction=(v>=threshold).astype(int)).to_csv(path,index=False)
        lock["models"][tag] = dict(selected=recipe,source_recipe=original,threshold=threshold,
                                  validation=metrics,weights=digest(weights),validation_scores=digest(path))
        rows.append(dict(dataset=ds,model=tag,seed=seed,**metrics))
        print("locked",ds,seed,tag,"validation",metrics["accuracy"],"seconds",round(time.monotonic()-start,2),flush=True)
    dump(dest/f"lock_{seed}.json",lock)
    return rows


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    cache = {k:digest(ROOT/p) for k,p in (("classic","prep/classic.npz"),("hinge","prep/hinge.npz"),
                                        ("encoder_cache","assets/bundle/features.npz"))}
    for d in DS:
        cfg = data(d)[2]
        assert all(cfg[k] == h for k,h in cache.items())
    dump(OUT/"fit_config.json",dict(cache=cache, datasets=DS, seeds=SEEDS, arms=ARMS,
         strategy="Three CPU workers with one BLAS thread each. Validation Youden J per fit.",
         script=digest(Path(__file__)), python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
         sklearn=sklearn.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__))
    jobs = [(name,s) for name in DS for s in SEEDS]
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        records=[r for result in pool.map(fit_one,jobs) for r in result]
    assert len(records)==18
    pd.DataFrame(records).to_csv(OUT/"validation.csv",index=False)
    print("Completed 18 fits. Validation thresholds frozen.",flush=True)


if __name__ == "__main__":
    main()

