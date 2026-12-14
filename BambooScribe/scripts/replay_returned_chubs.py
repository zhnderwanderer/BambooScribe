"""Replay only the fitted tensor states using the project's own encoder. No archive code imported."""
import hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile
import torch
import numpy as np
import pandas as pd
from gpu4060 import run
from bambooscribe.model import measure

archive=Path(sys.argv[1])
dest=Path('reports/efe15k/returned')
with archive.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==(dest/'archive.sha256').read_text().strip()
run.DATA=Path('artifacts/gpu-test/bundle')
rows,parts,pairs=run.inputs()
torch.set_num_threads(4)
device='mps' if torch.backends.mps.is_available() else 'cpu'
data=run.pixels(rows,np.r_[parts['val'],parts['test']],device)
reports=[]
with ZipFile(archive) as z, torch.inference_mode():
    for seed in run.SEEDS:
        base='siamese-'+str(seed)+'/'
        checkpoint=torch.load(io.BytesIO(z.read(base+'best.pt')),map_location='cpu',weights_only=True)
        model=run.network(device)
        model.load_state_dict(checkpoint['model'],strict=True)
        assert checkpoint['epoch']==pd.read_csv(dest/'timing.csv').set_index('seed').loc[seed,'best_epoch']
        threshold=json.loads(z.read(base+'metrics.json'))['val']['threshold']
        for part in ('val','test'):
            original=pd.read_csv(io.BytesIO(z.read(base+part+'.csv')),converters={'score':float})
            pred=run.scores(model,data,pairs[part],64)
            scores=measure(pairs[part][2],pred,threshold)
            diff=abs(pred-original.score.values)
            reports.append(dict(seed=seed,split=part,device=device,n=len(pred),max_abs_error=diff.max(),mae=diff.mean(),
                                decisions_changed=int(((pred>=threshold)!=original.prediction.values).sum()),
                                accuracy=scores['accuracy'],auc=scores['auc']))
            print(reports[-1],flush=True)
pd.DataFrame(reports).to_csv(dest/'replay.csv',index=False)
