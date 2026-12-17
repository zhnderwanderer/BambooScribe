"""Predeclared controls: sizes only and sizes plus the raw border median, no title or ink features."""
from pathlib import Path
import sys,os,hashlib,json
sys.dont_write_bytecode=True
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="2"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
DEST=Path(__file__).resolve().parent
ROOT=DEST.parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from bambooscribe.model import measure,validation_threshold
from threadpoolctl import threadpool_limits

def main():
    base=ROOT/"assets/bundle"
    lock=json.loads((ROOT/"gpu4060/checksums.json").read_text())
    df=pd.read_csv(DEST/"pixels.csv")
    idx=pd.Index(df.image_id)
    table=pd.read_csv(base/"images.csv")
    assert df.image_id.equals(table.image_id) and df.split.equals(table.split)
    assert table.groupby("slip_id").split.nunique().max()==1
    def pair_data(part,cols):
        path=base/(part+".csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[path.name]
        pairs=pd.read_csv(path)
        a,b=idx.get_indexer(pairs.image_a),idx.get_indexer(pairs.image_b)
        assert min(a.min(),b.min())>=0 and (df.split.values[np.r_[a,b]]==part.split("_")[0]).all()
        raw=df[cols].values.astype(float)
        x,y=raw[a],raw[b]
        return np.c_[np.minimum(x,y),np.maximum(x,y),abs(x-y)],pairs
    records=[]
    for tag,cols in [("size",["w","h","pad"]),("size_edge",["w","h","pad","edge_raw"])]:
        for seed in (42,123,2026):
            x,q=pair_data(f"train_{seed}",cols)
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,early_stopping=False,random_state=seed)
            model.fit(x,q.label)
            xv,v=pair_data("val",cols)
            sv=model.decision_function(xv)
            th=validation_threshold(v.label.values,sv)
            xt,t=pair_data("test",cols)
            st=model.decision_function(xt)
            for part,rows,score in [("val",v,sv),("test",t,st)]:
                stats=measure(rows.label.values,score,th)
                records.append(dict(model=tag,seed=seed,split=part,**stats))
                rows.assign(score=score,prediction=(score>=th).astype(int)).to_csv(DEST/f"{tag}_{seed}_{part}.csv",index=False)
                print(tag,seed,part,stats["accuracy"],stats["auc"],flush=True)
    out=pd.DataFrame(records)
    out.to_csv(DEST/"controls.csv",index=False)
    print(out.groupby(["model","split"])[["accuracy","auc"]].agg(["mean","std"]))
if __name__=="__main__":
    with threadpool_limits(limits=2):main()

