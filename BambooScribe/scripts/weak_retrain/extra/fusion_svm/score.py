"""Evaluate the two locked classifier swaps on every test panel using CPU only."""
from fit import (OUT,ROOT,DS,SEEDS,ARMS,data,read,features,measure,digest,dump,validation_threshold,
                 torch,pyarrow,joblib,pd,np,threadpool_limits,time,Path,pairs)
from train_arc import load_vectors,pair_features,comparisons,flat,merge


def frame(path):
    return pd.read_csv(path,keep_default_na=False,float_precision="round_trip")


def score_all():
    start = time.monotonic()
    config = read(OUT/"fit_config.json")
    assert config["script"] == digest(OUT/"fit.py")
    tables = {k:data(k) for k in DS}
    full = tables["merged"][-1]
    idx = pd.Index(full.image_id)
    for k,p in (("classic","prep/classic.npz"),("hinge","prep/hinge.npz"),("encoder_cache","assets/bundle/features.npz")):
        assert config["cache"][k] == digest(ROOT/p)
    for ds,(folder,base,cfg,df) in tables.items():
        loc = idx.get_indexer(df.image_id)
        assert loc.min() >= 0 and full.iloc[loc].reset_index(drop=True).equals(df)
        assert all(cfg[k]==v for k,v in config["cache"].items())
    dev_slips = set(full.query("split != 'test'").slip_id)
    test_slips = set(full.query("split == 'test'").slip_id)
    assert dev_slips.isdisjoint(test_slips)
    exams = {k:pairs(tables[k][0],full,"test")[1] for k in DS}
    assert all(len(t)==2400 for t in exams.values())
    combined = pd.concat(exams.values(),ignore_index=True)
    i,j = idx.get_indexer(combined.image_a),idx.get_indexer(combined.image_b)
    assert (full.split.values[np.r_[i,j]] == "test").all()
    raw,x = load_vectors(full)
    # All models use identical label-free pixel primitives. Supervised response profiles vary by fit.
    primitives = flat(raw,i,j)
    del raw["background"]
    print("Inputs verified",len(dev_slips),len(test_slips),"nonoverlapping slips, pairs",len(i),flush=True)
    records,audit,files = [],[],{}
    for ds,(folder,base,cfg,df) in tables.items():
        keep = (full.split=="train").to_numpy() & full.image_id.isin(df.image_id).to_numpy()
        assert keep.sum() == (df.split=="train").sum()
        dest = OUT/ds
        for seed in SEEDS:
            lock = read(dest/f"lock_{seed}.json")
            assert lock["dataset"] == ds and lock["seed"] == seed
            for fn,h in lock["source"].items():
                assert digest(base/fn) == h
            tr = pairs(folder,full,f"train_{seed}")[0]
            assert keep[np.r_[tr[0],tr[1]]].all()
            profile = comparisons(raw,tr,keep,i,j)
            bank = pd.concat([profile,primitives],axis=1).clip(0,1)
            head = pair_features(torch.load(base/f"arc_{seed}.pt",weights_only=True,map_location="cpu"),x,i,j)
            cols = merge(head,bank)
            original = pd.read_parquet(base/f"{seed}_test.parquet",use_threads=False)
            assert len(original) == 4800 and cols.columns.equals(original.columns)
            for tag in ARMS:
                c = lock["models"][tag]
                threshold,recipe = c["threshold"],c["selected"]
                weights = dest/f"{tag}_{seed}.joblib"
                assert digest(weights) == c["weights"]
                model = joblib.load(weights)
                val = dest/f"{tag}_{seed}_val.csv"
                assert digest(val) == c["validation_scores"]
                v = frame(val)
                assert threshold == validation_threshold(v.label.values,v.score.values)
                xeval = features(cols,tag,recipe)
                scores = model.decision_function(xeval)
                assert np.isfinite(scores).all()
                saved = model.decision_function(features(original,tag,recipe))
                for k,(p,sub) in enumerate(exams.items()):
                    u = scores[k*2400:(k+1)*2400]
                    pred = (u>=threshold).astype(int)
                    if p in {ds,"mined"}:
                        old = saved[:2400] if p==ds else saved[2400:]
                        gap = float(np.abs(u-old).max())
                        flips = int(((old>=threshold)!=pred).sum())
                        audit.append(dict(dataset=ds,model=tag,seed=seed,panel=p,max_diff=gap,flips=flips))
                        assert gap < 1e-3, (ds,seed,tag,p,gap,flips)
                    path = dest/f"{tag}_{seed}_{p}.csv"
                    sub.assign(score=u,prediction=pred).to_csv(path,index=False)
                    check = frame(path)
                    assert check[sub.columns].equals(sub) and np.array_equal(check.score.values,u)
                    assert np.array_equal(check.prediction.values,pred)
                    stats = measure(check.label.to_numpy(),u,threshold)
                    records.append(dict(dataset=ds,model=tag,seed=seed,panel=p,acc=stats["accuracy"],
                                        auc=stats["auc"],ba=stats["balanced_accuracy"],threshold=threshold))
                    files[str(path.relative_to(OUT)).replace("\\","/")] = digest(path)
                print("scored",ds,seed,tag,"accuracy",[round(r["acc"],5) for r in records[-3:]],
                      "elapsed",round(time.monotonic()-start,2),flush=True)
    summary = pd.DataFrame(records)
    assert len(summary)==54 and not summary.duplicated(["dataset","model","seed","panel"]).any()
    assert (summary.groupby(["dataset","model","seed"]).threshold.nunique()==1).all()
    checks = pd.DataFrame(audit)
    checks.to_csv(OUT/"replay_checks.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    table = summary.groupby(["dataset","model","panel"])[["acc","auc","ba"]].agg(["mean","std"])
    table.to_csv(OUT/"by_panel.csv")
    dump(OUT/"report.json",dict(script=digest(Path(__file__)),script_fit=config["script"],
         n_models=18,n_scored_pairs=len(records)*2400,seconds=time.monotonic()-start,
         non_test_slips=len(dev_slips),test_slips=len(test_slips),max_replay_deviation=float(checks.max_diff.max()),
         changed_predictions=int(checks.flips.sum()),files=files))
    print(table.round(6).to_string(),flush=True)
    print("verified",len(files),"files, max replay delta",checks.max_diff.max(),"flips",checks.flips.sum(),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    with threadpool_limits(limits=3):
        score_all()

