"""Create allow-listed archives. Inputs and replay are independent."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import argparse,hashlib,json,csv,os
D=Path(__file__).resolve().parent
ROOT=D.parent
OUT=ROOT/'deliverables'
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def source_files():
    files=['assets/NOTICE.txt','assets/LICENSE-CHUBS.txt','assets/bundle/images.csv','assets/bundle/test.csv',
           'requirements.txt','train_arc.py','gpu4060/build.py','gpu4060/checksums.json',
           'gpu4060/profile.py','gpu4060/selected.json','image_study/README.md','image_study/requirements-image.txt']
    for pat in ['bambooscribe/*.py','image_study/*.py']:
        files.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pat))
    for k in 'ABC':
        files+=['legacy_holdout/'+k+'/'+name for name in ['config.json','locked.json','images.csv','test.csv','val.csv','train_42.csv','train_123.csv','train_2026.csv']]
    return files
def make(kind):
    OUT.mkdir(exist_ok=True)
    dest=OUT/f'BambooScribe-15k-{kind}.zip'
    def collect(*pats):
        return [p.relative_to(ROOT).as_posix() for pat in pats for p in D.glob(pat) if p.is_file()]
    if kind=='inputs':
        files=source_files()+['assets/bundle/glyphs.zip','assets/bundle/features.npz','prep/hinge.npz','legacy_holdout/classic.npz']
        for fn in ['glyphs.zip','features.npz','images.csv','test.csv']:
            assert sha(ROOT/'assets/bundle'/fn)==read(ROOT/'gpu4060/checksums.json')[fn]
        files+=collect('examples.html','preview*.png','soft/examples.html')
    elif kind=='views':
        files=['assets/NOTICE.txt','assets/LICENSE-CHUBS.txt','assets/bundle/images.csv','image_study/README.md',
              'image_study/render_views.py','image_study/preview.py','image_study/qc.py']
        files+=collect('examples.html','preview*.png','views/?.zip','views/?.json','views/?.csv','classic/?.csv','qc/*.csv')
        for v in 'ABCDEF':
            z=D/'views'/(v+'.zip')
            assert sha(z)==read(z.with_suffix('.json'))['native_zip']
            with ZipFile(z) as arc:
                assert len(set(arc.namelist()))==15000 and arc.testzip() is None
    elif kind=='preprocess':
        files=source_files()+collect('examples.html','index.html','preview*.png','interpretation.txt','results/*.csv','qc/*.csv',
                  'logs/A_vs_published.json','views/?.json','views/?.csv','classic/?.json','classic/?.csv','dino/*.json','features/?.json')
        assert (D/'index.html').exists()
        extra=(D/'soft/results/replay.csv').is_file()
        if extra:files+=collect('soft/results/*.csv','soft/examples.html','soft/mask_overlap.csv','soft/mask_summary.json','soft/dino/calibration.json')
        nviews=6+int(extra)
        for v in ('ABCDEFG' if extra else 'ABCDEF'):
            for k in 'ABC':
                folder=D/'models'/v/k
                marker=folder/'done.json'
                data=read(marker)
                assert data['view']==v and data['fold']==k
                files.append(marker.relative_to(ROOT).as_posix())
                for name,sig in data['files'].items():
                    f=folder/name
                    assert f.parent==folder and sha(f)==sig
                    if not name.endswith('_train.parquet'):files.append(f.relative_to(ROOT).as_posix())
        assert len([p for p in files if p.endswith('.joblib')])==18*nviews
        assert len([p for p in files if p.endswith('.parquet')])==18*nviews
        assert len([p for p in files if p.endswith('.pt')])==9*nviews
    files=sorted(set(files))
    print('Creating',kind,len(files),flush=True)
    md={}
    tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=2) as archive:
        for rel in files:
            p=ROOT/rel
            assert p.resolve().is_relative_to(ROOT) and p.is_file()
            md[rel]=sha(p)
            archive.write(p,rel,compress_type=ZIP_STORED if p.suffix in ('.zip','.parquet','.png') else ZIP_DEFLATED)
        archive.writestr('sha256.json',json.dumps(md,indent=2,ensure_ascii=False).encode('utf8'))
    with ZipFile(tmp) as archive:
        assert set(archive.namelist())==set(files)|{'sha256.json'}
        for rel,sig in md.items():
            with archive.open(rel) as h:
                if hashlib.file_digest(h,'sha256').hexdigest()!=sig:raise ValueError(rel)
    tmp.replace(dest)
    digest=sha(dest)
    dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n',encoding='ascii')
    print('Verified',dest,round(dest.stat().st_size/1e6,2),'MB',digest,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',nargs='+',choices=['inputs','views','preprocess'])
    for kind in ap.parse_args().kind:make(kind)
