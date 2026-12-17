"""Replay seed 42 from each training set against all three published test panels.

Run from the experiment directory with
.venv/Scripts/python.exe -B mdr/replay_panels.py --datasets mined propagated merged --device cpu
Only files below panels/<training set> are created or updated.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'

import numpy as np
import torch
from mdr4060 import run as m
from mdr4060.data import pixels, sha
from mdr4060.network import MDRNet
from retrain import HERE, ROOT, BUNDLE, csv_rows, verify_result, manifests
from replay_shared import checked_pairs, embed

VERSIONS = ('mined','propagated','merged')
SEED = 42
# Cross-backend CPU runs are diagnostics. Report whether CUDA's stricter
# tolerance would also pass and record every threshold flip on both backends.
SCORE_ATOL = {'cpu':1e-2,'cuda':1e-4}
MAE_LIMIT = {'cpu':2e-3,'cuda':1e-4}


def panels():
    """Validate every split and pair before evaluating any checkpoint."""
    by_slip, by_id, by_digest = {}, {}, {}
    sets, tests, source = {}, {}, {}
    for name in VERSIONS:
        folder = ROOT/'datasets'/name
        lock = m.read(folder/'manifest.json')
        digests = {f:sha(folder/f) for f in ('images.csv','val.csv','test.csv')}
        if any(lock['files'][f] != h for f,h in digests.items()):
            raise ValueError(f'Manifest changed in {name}')
        source[name] = digests
        rows, _, parts, _, writers = manifests(folder)
        for row in rows:
            uid, sid, split, digest = (row[k] for k in ('image_id','slip_id','split','sha256'))
            if by_slip.setdefault(sid,split) != split:
                raise ValueError(f'Global slip leak: {sid}')
            if by_digest.setdefault(digest,split) != split:
                raise ValueError(f'Global PNG leak: {digest}')
            if by_id.setdefault(uid,(sid,split,digest)) != (sid,split,digest):
                raise ValueError(f'Inconsistent physical image: {uid}')
        held = [rows[i] for i in parts['test']]
        pairs, labels = checked_pairs(rows,folder,'test.csv')
        if len(pairs) != 2400 or int(labels.sum()) != 1200:
            raise ValueError(f'Invalid panel size or balance in {name}')
        tests[name] = held
        used = {p[k] for p in pairs for k in ('image_a','image_b')}
        sets[name] = (pairs,labels,writers,[r['image_id'] for r in held if r['image_id'] in used])
    master = tests['merged']
    lookup = {r['image_id']:i for i,r in enumerate(master)}
    if len(lookup) != 1631 or any(r['image_id'] not in lookup for held in tests.values() for r in held):
        raise ValueError('The 1,631 merged test images must cover every test split')
    split_slips = {s:sum(v==s for v in by_slip.values()) for s in ('train','val','test')}
    print('Global splits OK:',split_slips,'slips,',len(master),'held-out images',flush=True)
    return master, lookup, sets, source, split_slips


def load_trained(name, writers, digest_map, image_sha, device):
    folder = HERE/'runs'/name/str(SEED)/'epoch_100'
    cfg = m.read(folder/'plan.json')
    if (cfg['dataset']!=name or cfg['seed']!=SEED or cfg['epochs']!=100 or cfg['k']!=1
            or cfg['writers']!=writers or cfg['manifests']!=digest_map or cfg['glyphs']!=image_sha):
        raise ValueError(f'Unexpected data or stored plan for {name}')
    for p in (HERE/'retrain.py',HERE/'mdr4060/run.py',HERE/'mdr4060/network.py',
              HERE/'mdr4060/data.py',HERE/'bambooscribe/model.py',HERE/'bambooscribe/metric_learning.py'):
        if sha(p)!=cfg['code'][p.name]:
            raise ValueError(f'Changed training source: {p}')
    metrics = verify_result(folder,cfg)
    selection = m.read(folder/'selection.json')
    threshold = selection['thresholds']['cosine']
    if selection['epoch']!=metrics['best_epoch'] or threshold!=metrics['val']['cosine']['threshold']:
        raise ValueError('Frozen validation threshold or epoch mismatch')
    state = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    if state['epoch']!=metrics['best_epoch'] or state['cfg']!=cfg:
        raise ValueError('Checkpoint mismatch')
    model = MDRNet(classes=len(writers))
    model.load_state_dict(state['model'],strict=True)
    model.to(device=device,memory_format=torch.channels_last)
    return model, cfg, metrics, threshold, csv_rows(folder/'test.csv')


def native_check(scores, prediction, saved, threshold, device):
    prior = np.asarray([float(p['score']) for p in saved])
    prior_pred = np.asarray([int(p['prediction']) for p in saved])
    delta = np.abs(scores-prior)
    changed = np.flatnonzero(prediction!=prior_pred)
    tol, mae = SCORE_ATOL[device.type], MAE_LIMIT[device.type]
    passed=bool(np.allclose(scores,prior,rtol=0,atol=tol) and delta.mean()<=mae
                and np.all(np.abs(prior[changed]-threshold)<=tol))
    return dict(max_abs_error=float(delta.max()),mean_abs_error=float(delta.mean()),atol=tol,
                mae_limit=mae,passed=passed,passes_cuda_tolerance=bool(delta.max()<=SCORE_ATOL['cuda']),
                largest_error_pair=saved[delta.argmax()]['pair_id'],changed=int(len(changed)),
                changed_pair_ids=[saved[i]['pair_id'] for i in changed],
                changed_scores=[dict(pair_id=saved[i]['pair_id'],original=float(prior[i]),replayed=float(scores[i]))
                                for i in changed])


def save_panel(path, pairs, scores, prediction):
    cols = ('pair_id','image_a','image_b','label')
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow([*cols,'score','prediction'])
        for row, score, answer in zip(pairs,scores,prediction,strict=True):
            w.writerow([*(row[k] for k in cols),float(score),int(answer)])
    saved = csv_rows(tmp)
    if (len(saved)!=len(pairs) or any(r[k]!=s[k] for r,s in zip(saved,pairs) for k in cols)
            or not np.array_equal([float(r['score']) for r in saved],scores)
            or not np.array_equal([int(r['prediction']) for r in saved],prediction)):
        raise RuntimeError('CSV roundtrip mismatch')
    tmp.replace(path)


def evaluate(name, device, raw, lookup, sets, source, slip_counts, image_sha):
    started = time.perf_counter()
    model,cfg,metrics,threshold,stored = load_trained(name,sets[name][2],source[name],image_sha,device)
    batch = cfg['micro'] if device.type=='cuda' else 16
    # Match native test endpoint order, including the final partial batch,
    # then process all remaining held-out images with the same network.
    native = [lookup[uid] for uid in sets[name][3]]
    extras = sorted(set(range(len(raw)))-set(native))
    vectors = np.full((len(lookup),512),np.nan,dtype=np.float64)
    done = 0
    for group in (native,extras):
        for offset in range(0,len(group),batch*16):
            indices=group[offset:offset+batch*16]
            vectors[indices],_,_ = embed(model,raw[indices],batch,device)
            done+=len(indices)
            print(name,'embedded',done,'/',len(raw),'elapsed %.1fs'%(time.perf_counter()-started),flush=True)
    if done!=len(raw) or not np.isfinite(vectors).all():
        raise ValueError('Invalid vector count or values')
    report=dict(train=name,seed=SEED,epoch=metrics['best_epoch'],threshold=threshold,device=str(device),
                batch=batch,torch=str(torch.__version__),n_images=len(lookup),global_slips=slip_counts,
                manifests=source,checkpoint=metrics['files']['best.pt'],selection=metrics['files']['selection.json'],
                script=sha(Path(__file__)),helpers=sha(HERE/'replay_shared.py'),panels={})
    outputs={}
    for test,(pairs,y,_,_) in sets.items():
        left,right = [[lookup[p[k]] for p in pairs] for k in ('image_a','image_b')]
        scores = np.einsum('ij,ij->i',vectors[left],vectors[right])
        prediction = scores>=threshold
        if test==name:
            report['native_replay']=native_check(scores,prediction,stored,threshold,device)
        result = m.measure(y,scores,threshold)
        result['n_endpoints']=len(set(left+right))
        report['panels'][test]=result
        outputs[test]=(pairs,scores,prediction)
    dest=ROOT/'panels'/name
    dest.mkdir(parents=True,exist_ok=True)
    if not report['native_replay']['passed']:
        m.write(dest/f'mdr_{SEED}_failed_{device.type}.json',report)
        raise RuntimeError(f"Native score replay failed, largest error {report['native_replay']['max_abs_error']:.8g}")
    for test,data in outputs.items():
        path=dest/f'mdr_{SEED}_{test}.csv'
        save_panel(path,*data)
        report['panels'][test]['file_sha256']=sha(path)
    report['elapsed_seconds']=time.perf_counter()-started
    m.write(dest/f'mdr_{SEED}_audit.json',report)
    print(name,'native replay',report['native_replay'],flush=True)
    print(name,'panel accuracy',{k:r['accuracy'] for k,r in report['panels'].items()},flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',choices=VERSIONS,default=list(VERSIONS))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    master,lookup,sets,source,slips=panels()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    digest=sha(BUNDLE/'glyphs.zip')
    if m.read(HERE/'mdr4060/checksums.json')['glyphs.zip']!=digest:
        raise ValueError('Wrong glyph archive')
    raw=pixels(BUNDLE,master,range(len(master)))
    for name in args.datasets:
        evaluate(name,torch.device(args.device),raw,lookup,sets,source,slips,digest)


if __name__=='__main__':
    main()
