"""Build the standalone release after preparing the bundle. No git history, tokens or old datasets."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import hashlib, json, sys
root=Path(__file__).resolve().parents[1]
data=Path(sys.argv[1]) if len(sys.argv)>1 else root/'bundle'
runner=root/'gpu4060'
names=['glyphs.zip','images.csv','train_42.csv','train_123.csv','train_2026.csv','val.csv','test.csv','features.npz']
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
lock={f:sha(data/f) for f in names}
(runner/'checksums.json').write_text(json.dumps(lock,indent=2)+'\n')
dest=root/'artifacts/BambooID-4060.zip'
dest.parent.mkdir(exist_ok=True)
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=1) as z:
    for name in names:
        z.write(data/name,'bundle/'+name,compress_type=ZIP_STORED if name.endswith('.zip') else ZIP_DEFLATED)
    for s in ['run.py','profile.py','selected.json','checksums.json','requirements-win.txt','start.ps1']:
        z.write(runner/s,'gpu4060/'+s)
    for s in ['__init__.py','siamese_model.py','model.py','metric_learning.py']:
        z.write(root/'bambooscribe'/s,'bambooscribe/'+s)
    for s in ['LICENSE-CHUBS.txt','NOTICE.txt','README.md']:
        z.write(runner/s,s)
    z.writestr('run.bat',(runner/'run.bat').read_text().replace('\n','\r\n'))
digest=sha(dest)
dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n')
print(dest, dest.stat().st_size,digest)
