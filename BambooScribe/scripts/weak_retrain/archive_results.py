"""Pack only the explicitly listed files. No downloads, virtualenv or resume state."""
import hashlib,sys,zipfile,json,time
from pathlib import Path
from prepare_fresh import ROOT,base
from verify_package import digest
OUT=ROOT/'deliverables'
def archive(label,files):
    files=sorted(set(files))
    dest=OUT/('BambooScribe-'+label+'.zip')
    stage=dest.with_suffix('.staging')
    entries=[]
    with zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p in files:
            assert p.resolve().is_relative_to(ROOT) and p.is_file(),p
            name=p.relative_to(ROOT).as_posix()
            assert not any(x in name for x in ['.venv/','__pycache__','resume.pt','checks/','parts/','output.tmp']),name
            entries.append(digest(p)+'  '+name)
            kind=zipfile.ZIP_STORED if p.suffix in ['.gz','.zip','.parquet'] else zipfile.ZIP_DEFLATED
            z.write(p,name,compress_type=kind,compresslevel=3 if kind==zipfile.ZIP_DEFLATED else None)
        z.writestr('SHA256SUMS.txt','\n'.join(entries)+'\n')
    with zipfile.ZipFile(stage) as z:
        assert len(z.namelist())==len(entries)+1
        assert z.testzip() is None
    stage.replace(dest)
    print(dest,len(files),dest.stat().st_size,flush=True)
    return dest

def main():
    raw=base()
    files=set(raw)
    for mask in ('datasets/*/*.csv','datasets/*/*.json','panels/*/*.csv','panels/*/*.json','panels/arc_checks.csv',
                 'deliverables/*.csv','deliverables/*.json','deliverables/*.csv.gz','deliverables/index.html',
                 'deliverables/BambooScribe-9800.zip','release_reference/deliverables/cross_scores.csv',
                 'release_reference/train_arc.py','release_reference/deliverables/features.csv',
                 'runlogs/queue.log','runlogs/local_ink.log','runlogs/arc_train.log','runlogs/mdr_mined.log',
                 'runlogs/mdr_propagated.log','runlogs/mdr_merged.log','runlogs/wang_mined.log',
                 'runlogs/wang_propagated.log','runlogs/wang_merged.log'):
        for f in ROOT.glob(mask):
            if 'failed' not in f.name:files.add(f)
    for d in ['mined','propagated','merged']:
        for folder in [ROOT/'outputs'/d/'arc',ROOT/'wang'/d/'42',ROOT/'mdr/runs'/d/'42/epoch_100']:
            assert (folder/('metrics.csv' if folder.name=='arc' else 'metrics.json')).is_file()
            files.update(p for p in folder.iterdir() if p.is_file() and p.name!='resume.pt' and p.suffix in ['.pt','.csv','.joblib','.npz','.json','.parquet'])
    files.update([ROOT/'prep/classic.npz',ROOT/'prep/hinge.npz'])
    assert (OUT/'index.html') in files and (OUT/'comparison.csv') in files
    assert sum(f.suffix=='.pt' for f in files)==15 and sum(f.suffix=='.joblib' for f in files)==18
    assert sum(f.suffix=='.parquet' for f in files)==27
    for d in ['mined','propagated','merged']:
        more=ROOT/'wang'/d/'123'
        assert (more/'metrics.json').is_file()
        files.update(p for p in more.iterdir() if p.name!='resume.pt' and p.is_file() and p.suffix in ['.pt','.csv','.npz','.json'])
    files.add(ROOT/'extra_report.py')
    files.update(p for p in (ROOT/'extra').rglob('*') if p.is_file() and p.name!='resume.pt' and p.suffix in ['.py','.log','.json','.md','.csv','.pt','.joblib','.jsonl'])
    assert sum(f.suffix=='.pt' for f in files)==36 and sum(f.suffix=='.joblib' for f in files)==36
    result_files=[p for p in files if (p.is_relative_to(ROOT/'extra') and p.suffix=='.csv') or p.is_relative_to(OUT) or p.is_relative_to(ROOT/'panels') or p.is_relative_to(ROOT/'datasets') or p.is_relative_to(ROOT/'inputs') or p.name in ('NOTICE.txt','LICENSE-CHUBS.txt')]
    small=archive('results',result_files)
    full=archive('retrain',files)
    keys=[small,full,OUT/'BambooScribe-9800.zip']
    (OUT/'SHA256SUMS.txt').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in keys),encoding='utf8')
if __name__=='__main__':main()
