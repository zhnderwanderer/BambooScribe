"""Read-only checkpoint replay for shared_test. Produces new sidecars, never updates training files.

From F:/BambooScribe-Retrain-20261216:
.venv/Scripts/python.exe -B mdr/replay_shared.py --datasets mined --device cpu
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import sys
sys.dont_write_bytecode = True

import numpy as np
import torch
from mdr4060 import run as m
from mdr4060.data import inputs, pixels, sha, SEEDS
from mdr4060.network import MDRNet, SCALE
from retrain import HERE, ROOT, BUNDLE, DATASETS, csv_rows, manifests, verify_result


def checked_pairs(rows, paths, name):
    ids = {r['image_id']: i for i,r in enumerate(rows) if r['split']=='test'}
    pairs = csv_rows(paths / name)
    pids = [r['pair_id'] for r in pairs]
    left, right = [[r[k] for r in pairs] for k in ('image_a','image_b')]
    if any(u not in ids for u in left+right):
        raise ValueError(f'{name}: evaluation image outside test')
    if len(set(pids)) != len(pids) or len({tuple(sorted(p)) for p in zip(left,right)}) != len(pids):
        raise ValueError(f'{name}: repeated pair or pair ID')
    labels = np.asarray([int(r['label']) for r in pairs], dtype=np.int64)
    if set(labels) != {0,1} or any(a==b or (rows[ids[a]]['scribe_id']==rows[ids[b]]['scribe_id'])!=bool(y)
                                   for a,b,y in zip(left,right,labels)):
        raise ValueError(f'{name}: inconsistent pair labels')
    return pairs, labels


@torch.inference_mode()
def embed(model, images, batch, device):
    model.eval()
    zs, probs, gates = [], [], []
    for chunk in images.split(batch):
        z, cosine, weights = model(inputs(chunk,device))
        zs.append(z.float().cpu())
        probs.append((cosine*SCALE).softmax(1).float().cpu())
        gates.append(weights.float().cpu())
    z, p, g = (torch.cat(seq,dim=0).numpy() for seq in (zs,probs,gates))
    if (z.shape != (len(images),512) or g.shape != (len(images),3) or
        not np.allclose(np.linalg.norm(z,axis=1),1,atol=1e-5) or
        not np.allclose(g.sum(axis=1),1,atol=1e-5) or
        not np.allclose(p.sum(axis=1),1,atol=1e-5)):
        raise RuntimeError('Non-finite or non-normalized representation')
    return z,p,g


def scores(pairs, index, z, prob):
    left,right = [[index[r[k]] for r in pairs] for k in ('image_a','image_b')]
    return {key:np.einsum('ij,ij->i', block[left].astype(float),block[right].astype(float))
            for key,block in [('cosine',z),('posterior',prob)]}


def replay(ds, seed, epoch_limit, device, batch_size, verify_only=False):
    here = HERE/'runs'/ds/str(seed)/f'epoch_{epoch_limit:03d}'
    if not (here/'metrics.json').exists():
        raise FileNotFoundError(f'Training incomplete: {here}')
    started = time.perf_counter()
    cfg = m.read(here/'plan.json')
    if cfg['dataset']!=ds or cfg['seed']!=seed or cfg['epochs']!=epoch_limit or cfg['k']!=1:
        raise ValueError('Unexpected training plan')
    folder = ROOT/'datasets'/ds
    for name,h in cfg['manifests'].items():
        if sha(folder/name)!=h:
            raise ValueError('Manifest changed: '+name)
    for path in (HERE/'retrain.py', HERE/'mdr4060/run.py', HERE/'mdr4060/data.py',
                 HERE/'mdr4060/network.py', HERE/'bambooscribe/model.py', HERE/'bambooscribe/metric_learning.py'):
        if sha(path)!=cfg['code'][path.name]:
            raise ValueError('Training code changed: '+path.name)
    if sha(BUNDLE/'glyphs.zip') != cfg['glyphs']:
        raise ValueError('Image archive changed')
    shared_sha = sha(folder/'shared_test.csv')
    if shared_sha!=sha(ROOT/'datasets/mined/test.csv'):
        raise ValueError('Shared test differs from original mined test')
    metrics = verify_result(here,cfg)
    thresholds = m.read(here/'selection.json')['thresholds']
    if any(metrics['val'][key]['threshold']!=thresholds[key] for key in ('cosine','posterior')):
        raise RuntimeError('Threshold mismatch')
    rows,_,parts,_,writers = manifests(folder)
    if writers!=cfg['writers'] or cfg['split_sizes']!={s:len(v) for s,v in parts.items()}:
        raise ValueError('Training classes or split sizes differ')
    pairs,y = checked_pairs(rows,folder,'shared_test.csv')
    native,yn = checked_pairs(rows,folder,'test.csv')
    test_ids = [rows[i]['image_id'] for i in parts['test']]
    lookup = {uid:i for i,uid in enumerate(test_ids)}
    result_path = here/'shared_metrics.json'
    pair_path = here/'shared_test.csv'
    emb_path = here/'test_embeddings.npz'
    provenance = {'shared_input':shared_sha, 'images':cfg['manifests']['images.csv'],
                  'checkpoint':metrics['files']['best.pt'], 'selection':metrics['files']['selection.json'],
                  'training_metrics':sha(here/'metrics.json'), 'script':sha(Path(__file__))}
    if not verify_only:
        state = torch.load(here/'best.pt',map_location='cpu',weights_only=True)
        if state['epoch']!=metrics['best_epoch'] or state['cfg']!=cfg:
            raise ValueError('Checkpoint config mismatch')
        model = MDRNet(classes=len(writers))
        model.load_state_dict(state['model'],strict=True)
        del state
        model.to(device=device,memory_format=torch.channels_last)
        x = pixels(BUNDLE,rows,parts['test'])
        batch = batch_size or (cfg['micro'] if device.type=='cuda' else 16)
        z,p,g = embed(model,x,batch,device)
        shared = scores(pairs,lookup,z,p)
        native_scores = scores(native,lookup,z,p)
        native_preds = csv_rows(here/'test.csv')
        measures = {}
        check = {}
        for key,col,decision in [('cosine','score','prediction'),('posterior','posterior','posterior_prediction')]:
            t = thresholds[key]
            orig = np.asarray([float(r[col]) for r in native_preds])
            old_pred = np.asarray([int(r[decision]) for r in native_preds])
            check[key] = dict(max_abs_error=float(np.abs(orig-native_scores[key]).max()),
                              changed=int(np.sum(old_pred!=(native_scores[key]>=t))),
                              replay_accuracy=float(np.mean((native_scores[key]>=t)==yn)))
            measures[key] = m.measure(y,shared[key],t)
        with emb_path.with_suffix('.npz.tmp').open('wb') as f:
            np.savez_compressed(f,image_id=np.asarray(test_ids),embedding=z,posterior=p,router=g,
                                writers=np.asarray(writers),epoch=np.int64(metrics['best_epoch']))
        emb_path.with_suffix('.npz.tmp').replace(emb_path)
        with pair_path.with_suffix('.csv.tmp').open('w',encoding='utf-8',newline='') as f:
            w = csv.writer(f)
            w.writerow(['pair_id','image_a','image_b','label','score','prediction','posterior','posterior_prediction'])
            for row,c,d in zip(pairs,shared['cosine'],shared['posterior']):
                w.writerow([row['pair_id'],row['image_a'],row['image_b'],row['label'],float(c),
                            int(c>=thresholds['cosine']),float(d),int(d>=thresholds['posterior'])])
        pair_path.with_suffix('.csv.tmp').replace(pair_path)
        evidence = dict(dataset=ds,seed=seed,best_epoch=metrics['best_epoch'],budget_epochs=epoch_limit,
                        device=str(device),batch=batch,torch=str(torch.__version__),primary='cosine',
                        thresholds=thresholds,n_test_images=len(test_ids),
                        n_shared_images=len({r[k] for r in pairs for k in ('image_a','image_b')}),
                        shared_test=measures,comparison_with_original_test=check,
                        provenance=provenance,files={p.name:sha(p) for p in (pair_path,emb_path)},
                        seconds=time.perf_counter()-started)
        m.write(result_path,evidence)
    # Reload all sidecars. No network call is required for this verification.
    summary=m.read(result_path)
    if summary['provenance']!=provenance or summary['thresholds']!=thresholds or any(
            sha(here/n)!=h for n,h in summary['files'].items()):
        raise ValueError('Shared outputs or inputs changed')
    with np.load(emb_path,allow_pickle=False) as packed:
        if packed['image_id'].tolist()!=test_ids or packed['writers'].tolist()!=writers or int(packed['epoch'])!=metrics['best_epoch']:
            raise RuntimeError('Embedding order, class list or epoch mismatch')
        rescored = scores(pairs,lookup,packed['embedding'],packed['posterior'])
    saved=csv_rows(pair_path)
    if len(saved)!=len(pairs) or any(r[k]!=t[k] for r,t in zip(saved,pairs) for k in ('pair_id','image_a','image_b','label')):
        raise RuntimeError('Pair output misaligned')
    for key,col,dcol in [('cosine','score','prediction'),('posterior','posterior','posterior_prediction')]:
        score = np.asarray([float(r[col]) for r in saved])
        prediction = np.asarray([int(r[dcol]) for r in saved])
        expected = m.measure(y,score,thresholds[key])
        if (not np.allclose(score,rescored[key],rtol=0,atol=1e-12)
            or not np.array_equal(score>=thresholds[key],prediction)
            or any(not np.isclose(v,summary['shared_test'][key][k]) for k,v in expected.items())):
            raise RuntimeError('Shared result check failed')
    print(ds,seed,'verified',json.dumps(summary['shared_test']['cosine']),
          'vs original test',summary['comparison_with_original_test']['cosine'],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=[42])
    ap.add_argument('--until',type=int,default=100)
    ap.add_argument('--batch-size',type=int)
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.device=='cuda' and not args.verify_only and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')
    for ds in args.datasets:
        for seed in args.seeds:
            replay(ds,seed,args.until,torch.device(args.device),args.batch_size,args.verify_only)

if __name__=='__main__':
    main()
