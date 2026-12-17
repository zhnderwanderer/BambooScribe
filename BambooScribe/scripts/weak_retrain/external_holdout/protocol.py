"""Verify the fixed 15k group holdout against both the release and previous experiment."""
import hashlib,json,sys,os,csv
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
H=R/'legacy_holdout'
M=R/'norm_audit'
B=R/'assets'/'bundle'
FOLDS={'A':('Bao Xun','Bie Gua','Huang Men'),'B':('Feng Xu Zhi Ming','Liang Chen','Ming Xun','Yin Zhi'),'C':('Cheng Wu','Chu Ju','Guan Zhong','Shi Fa')}
SEEDS=[42,123,2026]
def sha(p):
    with p.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fd:return list(csv.DictReader(fd))
def load(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(p)
def audit():
    if not __debug__:raise ValueError('Run Python without -O')
    orig=load(R/'gpu4060/checksums.json')
    files=[B/n for n in ('images.csv','test.csv','glyphs.zip')]
    for f in files:assert sha(f)==orig[f.name]
    files+=[M/'summary.csv',M/'by_seed.csv',M/'by_fold.csv',M/'ablate.py',M/'analyze.py',H/'pair_audit.csv',R/'bambooscribe/model.py']
    inventory=read(B/'images.csv')
    assert len(inventory)==len({r['image_id'] for r in inventory})==len({r['sha256'] for r in inventory})==15000
    assert set(r['scribe_id'] for r in inventory)==set(sum(FOLDS.values(),()))
    ref=read(M/'summary.csv')
    row=next(r for r in ref if r['method']=='uncentered_l2' and r['scenario']=='unseen')
    assert abs(float(row['accuracy'])-0.7694444444444445)<1e-14
    splits={}
    for fold,held in FOLDS.items():
        p=H/fold; q=M/fold; cfg=load(p/'config.json')
        assert sorted(held)==sorted(cfg['heldout'])
        ff=[p/s for s in ('images.csv','config.json','test.csv','val.csv','train_42.csv','train_123.csv','train_2026.csv','locked.json')]
        ff+=[q/'audit.csv']+[q/f'{part}_{s}.csv' for part in ['val','test'] for s in SEEDS]
        files+=ff
        rows=read(p/'images.csv')
        assert rows==[r for r in inventory if r['split']=='test' or r['scribe_id'] not in held]
        tab={r['image_id']:r for r in rows}
        slips={}; sets={}; counts=Counter(r['split'] for r in rows)
        for r in rows:
            assert slips.setdefault(r['slip_id'],r['split'])==r['split']
            sets.setdefault(r['split'],set()).add(r['scribe_id'])
        assert sets['val']==sets['train']==sets['test']-set(held)
        assert counts==dict(train=cfg['n_train'],val=cfg['n_validation'],test=2236)
        assert sha(p/'test.csv')==orig['test.csv'] and sha(p/'val.csv')==cfg['sha256']['val.csv']
        for t in ('val','test','train_42','train_123','train_2026'):
            ps=read(p/(t+'.csv')); partition=t.split('_')[0]
            n={'train':15000,'val':1200,'test':2400}[partition]
            assert len(ps)==len(set(a['pair_id'] for a in ps))==len({(a['image_a'],a['image_b']) for a in ps})==n
            assert sum(int(r['label']) for r in ps)==n//2
            for a in ps:
                u,v=tab[a['image_a']],tab[a['image_b']]
                assert u['split']==v['split']==partition and (u['scribe_id']==v['scribe_id'])==bool(int(a['label']))
            if t in ('val','test'):
                for seed in SEEDS:
                    old=read(q/f'{t}_{seed}.csv')
                    assert len(old)==n and all(all(b[k]==v for k,v in a.items()) for a,b in zip(ps,old))
        splits[fold]=dict(excluded=list(held),images=dict(counts),slips=dict(Counter(slips.values())),groups={s:len(g) for s,g in sets.items()})
    entries={f.relative_to(R).as_posix():sha(f) for f in files}
    data=dict(dataset='CHUBS-15k v1',reference='norm_audit/uncentered_l2',seeds=SEEDS,folds=splits,
              decision='bambooscribe.model.validation_threshold(val_labels, val_scores); score >= threshold',
              primary='unseen: equal weight for each of the 2400 test pairs, average correctness over eligible folds and then seeds',
              secondary='seen, both_unseen (balanced accuracy on 1527 pairs), cross-title recall, FAR, FRR',
              models={'wang':'repository Wang Siamese, 15000 fixed training pairs, up to 12 epochs, validation early stopping',
                      'mdr':'MDR-Net K=1, image labels, 100 epochs, one pass over training images per epoch, validation selected cosine',
                      'ours':'archived DINOv2 / ArcFace fusion, uncentered_l2'}, sha256=entries)
    lock=D/'protocol.json'
    if lock.is_file(): assert data==load(lock)
    else:save(lock,data)
    print('Verified split inventory, reference and',len(files),'files:',sha(lock),flush=True)
    return data
if __name__=='__main__':audit()
