"""Recompute the full 9,800-row hinge feature block using the release preprocessing."""
import json, zipfile, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from gpu4060.build import prepare, binary
from bambooscribe.ink_style import contour_features

def main():
    root=Path(__file__).resolve().parent
    df=pd.read_csv(root/'datasets/merged/images.csv')
    with np.load(root/'assets/bundle/features.npz') as z:
        loc=pd.Index(z['image_id']).get_indexer(df.image_id)
        assert loc.min() >= 0
        ref=z['i_hinge'][loc]
    own=np.zeros_like(ref)
    with zipfile.ZipFile(root/'assets/bundle/glyphs.zip') as z:
        for j,row in enumerate(df.itertuples()):
            buf=z.read(row.image_id+'.png')
            assert hashlib.sha256(buf).hexdigest()==row.sha256
            own[j]=contour_features(binary(prepare(buf)))
            if j%1000==0:print(j,flush=True)
    (root/'prep').mkdir(exist_ok=True)
    np.savez(root/'prep/hinge.npz',image_id=df.image_id.to_numpy(dtype=str),i_hinge=own)
    diff=np.abs(own-ref)
    row=dict(images=len(df),dimensions=own.shape[1],exact_rows=int((diff.max(1)==0).sum()),
             max_diff=float(diff.max()),mean_diff=float(diff.mean()),max_per_row_l2=float(np.linalg.norm(diff,axis=1).max()))
    print(row,flush=True)
    dest=root/'deliverables'
    dest.mkdir(exist_ok=True)
    (dest/'ink_checks.json').write_text(json.dumps(row,indent=2),encoding='utf8')
if __name__=='__main__':main()
