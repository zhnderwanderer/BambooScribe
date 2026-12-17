"""Complete the original 15,000-row classic descriptor cache on five CPU workers."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from bambooscribe.features import classic_features

BUNDLE = ROOT / "assets" / "bundle"
CACHE = ROOT / "prep" / "classic.npz"
OUT = HERE / "classic.npz"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    start = time.monotonic()
    checks = json.loads((ROOT/"gpu4060/checksums.json").read_text(encoding="utf-8"))
    for fn in ("images.csv","glyphs.zip"):
        assert sha(BUNDLE/fn) == checks[fn], fn
    rows = read(BUNDLE/"images.csv")
    ids = [r["image_id"] for r in rows]
    ix = {uid:i for i,uid in enumerate(ids)}
    assert len(ids) == len(ix) == len({r["sha256"] for r in rows}) == 15000
    with np.load(CACHE,allow_pickle=False) as z:
        old = z["image_id"]
        original = {k:z[k] for k in z.files if k!="image_id"}
    existing = set(old.tolist())
    assert len(existing) == len(old) == 9800 and existing.issubset(ix)
    assert set(original) == {"hog","lbp","shape","background"}
    old_rows = read(ROOT/"datasets/merged/images.csv")
    assert [r["image_id"] for r in old_rows] == old.tolist()
    assert all(r["sha256"] == rows[ix[r["image_id"]]]["sha256"] for r in old_rows)
    positions = [ix[uid] for uid in old]
    arrays = {}
    for k,a in original.items():
        assert a.shape[0] == len(old) and np.isfinite(a).all()
        arrays[k] = np.empty((len(ids),a.shape[1]),dtype=a.dtype)
        arrays[k][positions] = a
    with TemporaryDirectory(dir=HERE,prefix="missing_png_") as tmp:
        files,indices = [],[]
        with ZipFile(BUNDLE/"glyphs.zip") as z:
            for i,r in enumerate(rows):
                raw = z.read(ids[i]+".png")
                assert hashlib.sha256(raw).hexdigest() == r["sha256"], ids[i]
                if ids[i] not in existing:
                    path = Path(tmp)/f"{i}.png"
                    path.write_bytes(raw)
                    indices.append(i)
                    files.append(path)
        assert len(files) == 5200
        print("Verified 15000 PNGs, reusing",len(old),"extracting",len(files),"CPU workers=5",flush=True)
        with ProcessPoolExecutor(max_workers=5) as pool:
            jobs = pool.map(classic_features,files,chunksize=32)
            for count,(i,values) in enumerate(zip(indices,jobs,strict=True),1):
                assert values.keys() == original.keys()
                for k,v in values.items():
                    assert v.dtype==original[k].dtype and v.shape==original[k].shape[1:]
                    arrays[k][i] = v
                if count%1000==0 or count==len(files):
                    print("Extracted",count,round(time.monotonic()-start,2),"s",flush=True)
    encoded = np.asarray(ids)
    assert encoded.tolist()==ids and encoded.dtype==old.dtype
    for k,a in arrays.items():
        assert np.isfinite(a).all() and np.array_equal(a[positions],original[k])
        print(k,a.shape,a.dtype,flush=True)
    temp = OUT.with_suffix(".tmp.npz")
    np.savez(temp,image_id=encoded,**arrays)
    with np.load(temp,allow_pickle=False) as z:
        assert z["image_id"].tolist()==ids
        for k,a in arrays.items():
            assert np.array_equal(z[k],a)
    temp.replace(OUT)
    print("Done",OUT,"sha256",sha(OUT),"seconds",round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()

