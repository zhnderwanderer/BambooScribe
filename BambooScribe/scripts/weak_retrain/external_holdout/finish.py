"""Audit and package completed runs; never modify trained models, splits or thresholds."""
import csv,json,zipfile,tempfile,sys,os,subprocess,time,argparse,datetime
from pathlib import Path
from protocol import D,R,H,M,B,read,load,sha,save,audit,FOLDS,SEEDS
C=D/'eval/full'
L=D/'logs'
OUT=R/'deliverables'
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='2')
def log(*a):print(datetime.datetime.now().isoformat(timespec='seconds'),*a,flush=True)
def invoke(name,cmd,root=R):
    log('start',name)
    with (L/(name+'.log')).open('w') as target,(L/(name+'.err')).open('w') as err:
        subprocess.run([sys.executable,'-B','-u',*cmd],cwd=root,stdout=target,stderr=err,check=True)
    log('passed',name)
def verify():
    assert len(read(C/'audit.csv'))==27
    summaries=read(C/'summary.csv')
    assert len(summaries)==12 and all(r['seed_ids']=='42|123|2026' for r in summaries)
    rows=[]
    for model,name in [('uncentered_l2','local_replay'),('mdr','mdr_weight_replay'),('wang','wang_weight_replay')]:
        data=read(C/(name+'.csv'))
        assert len(data)==18 and sum(int(r['n']) for r in data)==32400
        assert {(r['fold'],int(r['seed']),r['split']) for r in data}=={(f,s,p) for f in FOLDS for s in SEEDS for p in ('val','test')}
        for r in data:
            if model=='uncentered_l2':
                diff,changed=r['max_abs_difference'],r['changed_predictions']
            else:
                folder=D/model/r['fold']/r['seed']
                assert sha(folder/'best.pt')==r['weight_sha256'] and sha(folder/(r['split']+'.csv'))==r['score_sha256']
                diff,changed=r['max_abs'],r['changed']
            rows.append([model,r['fold'],r['seed'],r['split'],r['n'],diff,changed])
    assert len(rows)==54 and sum(int(t[4]) for t in rows)==97200
    assert sum(int(t[-1]) for t in rows if t[3]=='test')==0
    with (C/'replay_summary.csv').open('w',encoding='utf-8-sig',newline='') as w:
        out=csv.writer(w);out.writerow('model fold seed split n max_score_difference changed_decisions'.split());out.writerows(rows)
    log('Replay',len(rows),'files, max difference',max(float(t[5]) for t in rows),'flips',sum(int(t[-1]) for t in rows))
def pack(full=False):
    OUT.mkdir(parents=True,exist_ok=True)
    name='BambooScribe-15k-external-'+('weights' if full else 'scores')
    zpath=OUT/(name+'.zip')
    files=set()
    def collect(base,*patterns):
        for pat in patterns:
            files.update(p for p in base.glob(pat) if p.is_file())
    collect(R,'requirements.txt','assets/NOTICE.txt','assets/LICENSE-CHUBS.txt','gpu4060/*.py','gpu4060/*.json','bambooscribe/*.py','mdr/*.py','mdr/mdr4060/*.py','mdr/mdr4060/NOTICE.txt','mdr/bambooscribe/*.py','train_arc.py')
    collect(D,'*.py','*.md','protocol.json','wang/*.py','wang/*.md','mdr/*.py','mdr/*.md','mdr/inputs.json','eval/*.py','eval/*.md','logs/dispatch.log')
    collect(C,'*.csv','*.html','*.md','*.json')
    for rel in load(D/'protocol.json')['sha256']:
        if full or rel!='assets/bundle/glyphs.zip':files.add(R/rel)
    if full:files.add(B/'features.npz')
    for f in FOLDS:
        for s in SEEDS:
            if full:
                for ext in ('pt','joblib'):files.add(M/f/f'{s}_uncentered_l2.{ext}')
                for part in ('val','test'):files.add(H/f/f'{s}_{part}.parquet')
            for m in ('wang','mdr'):
                model=D/m/f/str(s)
                pin=load(model/'summary.json')
                files.add(model/'summary.json')
                files.add(L/f'{m}_{f}_{s}.log')
                for fn,checksum in pin['files'].items():
                    p=model/fn
                    assert p.parent==model and sha(p)==checksum
                    if p.suffix=='.pt' and not full:continue
                    files.add(p)
    assert sum(p.name=='best.pt' for p in files)==(18 if full else 0)
    md={p.relative_to(R).as_posix():sha(p) for p in sorted(files)}
    temp=zpath.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for rel in md:
            path=R/rel
            assert path.resolve().is_relative_to(R) and path.is_file()
            z.write(path,rel,compress_type=zipfile.ZIP_STORED if path.suffix in ('.pt','.npz','.zip','.parquet') else zipfile.ZIP_DEFLATED)
        z.writestr('sha256.json',json.dumps(md,ensure_ascii=False,indent=2).encode('utf8'))
    with zipfile.ZipFile(temp) as z:
        assert set(z.namelist())==set(md)|{'sha256.json'}
        import hashlib
        for key,h in md.items():
            with z.open(key) as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==h
    temp.replace(zpath)
    zpath.with_suffix('.zip.sha256').write_text(sha(zpath)+'  '+zpath.name+'\n',encoding='ascii')
    log('verified',name,len(md),'files',round(zpath.stat().st_size/1.e6,2),'MB')
    return zpath
def extracted(path,full):
    label='weights' if full else 'scores'
    with tempfile.TemporaryDirectory(dir=R/'checks',prefix='holdout_'+label+'_') as folder:
        target=Path(folder)
        with zipfile.ZipFile(path) as z:z.extractall(target)
        flags=[]
        if full:
            invoke('unpack_protocol',['external_holdout/protocol.py'],target)
            flags=['--replay-local']
        invoke('unpack_'+label,['external_holdout/eval/compare.py','--require-all',*flags],target)
        invoke('unpack_report_'+label,['external_holdout/report.py'],target)
        got=target/'external_holdout/eval/full'
        for name in ['summary.csv','by_seed.csv','by_fold.csv','comparison_zh.csv','index.html','slip_summary.csv','decomposition.csv','cross_title_auc.csv']:
            assert sha(got/name)==sha(C/name),name
        log('Isolated extraction check passed',label)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    p.add_argument('--skip-replay',action='store_true')
    opts=p.parse_args()
    if opts.wait:
        while True:
            text=(L/'dispatch.log').read_text(encoding='utf-8-sig',errors='replace')
            if 'ALL TRAINING VERIFIED 18' in text:break
            if (L/'dispatch.err').stat().st_size or time.time()-(L/'dispatch.log').stat().st_mtime>3*3600:
                raise RuntimeError('Review dispatcher before continuing')
            time.sleep(20)
    audit()
    for m in ['wang','mdr']:
        for f in FOLDS:
            for s in SEEDS:assert (D/m/f/str(s)/'summary.json').exists()
    invoke('complete_metrics',['external_holdout/eval/compare.py','--require-all','--replay-local'])
    invoke('complete_report',['external_holdout/report.py'])
    if not opts.skip_replay:
        for model in ('wang','mdr'):
            invoke('replay_'+model,['external_holdout/replay_weights.py',model])
    verify()
    for full in (False,True):
        path=pack(full);extracted(path,full)
    log('COMPLETE')
if __name__=='__main__':main()
