"""Adapt BambooScribe 85ec070, mdr4060 K=1, to new frozen split manifests."""
import argparse
import csv
import gc
import math
from pathlib import Path
import time

import numpy as np
import torch
import torchvision
from mdr4060 import run as m
from mdr4060.data import pixels, batches, BATCH, sha, SEEDS
from mdr4060.network import MDRNet, SCALE, MARGIN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = '85ec07059a6953d50489d561a9f388fc26faa26b'
BUNDLE = ROOT / 'assets' / 'bundle'
EPOCHS = 100
DATASETS = ('mined', 'merged', 'propagated')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def manifests(folder):
    rows = csv_rows(folder / 'images.csv')
    index = {r['image_id']: i for i, r in enumerate(rows)}
    split = np.array([r['split'] for r in rows])
    parts = {s: np.flatnonzero(split == s) for s in ('train', 'val', 'test')}
    if len(index) != len(rows) or set(split) != set(parts):
        raise ValueError('Image IDs duplicated or bad split')
    slips, hashes = {}, {}
    for row in rows:
        s = row['split']
        if slips.setdefault(row['slip_id'], s) != s or hashes.setdefault(row['sha256'], s) != s:
            raise ValueError('Slip or image digest crosses a partition')
    all_names = [r['scribe_id'] for r in rows]
    train_names = sorted({all_names[i] for i in parts['train']})
    if len(train_names) < 2 or not all(train_names):
        raise ValueError('Need at least two nonempty training classes')
    name_to_class = {name: i for i, name in enumerate(train_names)}
    # Never use held-out labels to determine model dimensions.
    y = torch.tensor([name_to_class.get(name, -1) for name in all_names], dtype=torch.long)
    pairs = {}
    for s in ('val', 'test'):
        p = csv_rows(folder / (s + '.csv'))
        pid = [r['pair_id'] for r in p]
        a, b, target = np.asarray([(index[r['image_a']], index[r['image_b']], int(r['label'])) for r in p],
                                 dtype=np.int64).T
        if (len(set(pid)) != len(pid) or set(target) != {0, 1}
                or len(set(zip(np.minimum(a, b), np.maximum(a, b)))) != len(pid)
                or (a == b).any() or not (split[a] == s).all() or not (split[b] == s).all()
                or any((all_names[i] == all_names[j]) != bool(t) for i, j, t in zip(a, b, target))):
            raise ValueError('Inconsistent ' + s + ' pairs')
        pairs[s] = pid, a, b, target
    print(folder.name, 'splits', {s: len(v) for s, v in parts.items()},
          'training classes', len(train_names), 'pairs', {s: len(v[0]) for s,v in pairs.items()}, flush=True)
    return rows, y, parts, pairs, train_names


def make_model(seed, n_classes, device, dtype):
    torch.manual_seed(seed)
    net = MDRNet(classes=n_classes).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4, foreach=False)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    return net, opt, scaler


def order_for(tr, seed, epoch, micro):
    # Avoid singleton BatchNorm batches while visiting every training image once.
    order = batches(tr, seed, epoch, 1)
    if len(order[-1]) % micro == 1:
        if len(order) > 1:
            order[-1] = np.concatenate((order[-2][-1:], order[-1]))
            order[-2] = order[-2][:-1]
        else:
            raise ValueError('Degenerate train length for this microbatch')
    return order


def train(out, cfg, raw, y, tr, val, device, dtype, until, every):
    seed, micro = cfg['seed'], cfg['micro']
    model, opt, scaler = make_model(seed, len(cfg['writers']), device, dtype)
    latest = out / 'resume.pt'
    history, best = [], None
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location='cpu')
        if state['cfg'] != cfg:
            raise RuntimeError('Resume configuration mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history, best = state['history'], state['best']
        del state
    if len(history) > until:
        raise RuntimeError('Requested horizon earlier than last checkpoint')
    for epoch in range(len(history) + 1, until + 1):
        start = time.perf_counter()
        model.train()
        lr = 1e-6 + (2e-4 - 1e-6) * .5 * (1 + math.cos(math.pi * (epoch-1) / EPOCHS))
        for group in opt.param_groups:
            group['lr'] = lr
        order = order_for(tr, seed, epoch, micro)
        total = torch.zeros((), device=device, dtype=torch.float64)
        for step, indices in enumerate(order):
            torch.manual_seed(seed * 10**8 + epoch * 100000 + step)
            idx = torch.as_tensor(indices)
            total += m.update(model, opt, scaler, raw[idx], y[idx], micro, device, dtype) * len(idx)
            if epoch == 1 and step+1 in (1, 20, 100):
                print(f'{cfg["dataset"]} seed {seed} step {step+1}/{len(order)} sumloss={total.item():.2f}'
                      f' elapsed={time.perf_counter()-start:.1f}s', flush=True)
        loss = total.item() / len(tr)
        if not math.isfinite(loss):
            raise ValueError('Nonfinite loss')
        val_scores = m.scores(model, raw, val, micro, device)['cosine']
        result = m.measure(val[3], val_scores, m.validation_threshold(val[3], val_scores))
        key = result['balanced_accuracy'], result['auc']
        if best is None or key > best['key']:
            best = dict(epoch=epoch, key=key,
                        model={k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
        elapsed = time.perf_counter() - start
        history.append(dict(epoch=epoch, val=result, lr=lr, train_loss=loss, seconds=elapsed))
        m.write(out / 'history.json', history)
        print(f'{cfg["dataset"]} seed {seed} epoch {epoch}/{until} loss {loss:.5f}'
              f' val_BA {key[0]:.4f} val_AUC {key[1]:.4f} best {best["epoch"]}'
              f' {elapsed:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
        if epoch % every == 0 or epoch == until:
            m.save(latest, dict(cfg=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                                scaler=scaler.state_dict(), history=history, best=best))
    model.load_state_dict(best['model'])
    return model, best, history


def verify_result(dest, cfg):
    r = m.read(dest/'metrics.json')
    if r['cfg'] != cfg or any(sha(dest/f) != h for f,h in r['files'].items()):
        raise RuntimeError('Result does not match plan or checksums')
    history = m.read(dest/'history.json')
    chosen = max(history, key=lambda row:(row['val']['balanced_accuracy'], row['val']['auc']))
    if len(history) != cfg['epochs'] or r['best_epoch'] != chosen['epoch']:
        raise RuntimeError('Epoch selection mismatch')
    for s in ('val','test'):
        src = csv_rows(ROOT/'datasets'/cfg['dataset']/(s+'.csv'))
        preds = csv_rows(dest/(s+'.csv'))
        if [(p['pair_id'],p['label']) for p in src] != [(p['pair_id'],p['label']) for p in preds]:
            raise RuntimeError('Unexpected pair order or label')
        labels = np.array([int(p['label']) for p in preds])
        score = np.array([float(p['score']) for p in preds])
        th = r['val']['cosine']['threshold']
        if s == 'val' and (th != m.validation_threshold(labels, score)
                           or not np.isclose(th, chosen['val']['threshold'])):
            raise RuntimeError('Incorrect threshold')
        if not np.array_equal(score >= th, [int(p['prediction']) for p in preds]):
            raise RuntimeError('Prediction mismatch')
        expected = m.measure(labels, score, th)
        if not all(np.isclose(r[s]['cosine'][k], v) for k,v in expected.items()):
            raise RuntimeError('Metric mismatch')
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['verify','smoke','train','audit'], default='verify')
    ap.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    ap.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[42])
    ap.add_argument('--until', type=int, default=100)
    ap.add_argument('--checkpoint-every', type=int, default=10)
    args = ap.parse_args()
    if not 1 <= args.until <= EPOCHS or args.checkpoint_every < 1:
        ap.error('Invalid epoch budget')
    torch.set_num_threads(4)
    if args.mode == 'smoke':
        cpu = torch.device('cpu')
        model, opt, scaler = make_model(42, 4, cpu, None)
        raw = torch.randint(0, 256, (4,224,224,3), dtype=torch.uint8)
        loss = m.update(model, opt, scaler, raw, torch.arange(4), 2, cpu, None)
        assert math.isfinite(loss.item())
        for micro in (64,32,16,8):
            for n in range(65, 256):
                batches_ = order_for(np.arange(n), 42, 1, micro)
                assert all(len(idx) % micro != 1 for idx in batches_)
                assert np.array_equal(np.sort(np.concatenate(batches_)), np.arange(n))
        print('CPU smoke OK', loss.item())
        return
    image_sha = sha(BUNDLE/'glyphs.zip')
    if image_sha != m.read(HERE/'mdr4060/checksums.json')['glyphs.zip']:
        raise ValueError('Not original CHUBS archive')
    config_sources = [Path(__file__)] + [HERE/'mdr4060'/n for n in ('run.py','network.py','data.py')]
    config_sources.extend([HERE/'bambooscribe'/n for n in ('model.py','metric_learning.py')])
    code = {p.name: sha(p) for p in config_sources}
    if args.mode == 'train':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA required')
        device = torch.device('cuda:0')
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        micro = m.select_micro(device, dtype)
        torch.cuda.empty_cache()
        print('GPU',torch.cuda.get_device_name(), 'micro',micro, dtype,flush=True)
    for ds in args.datasets:
        folder = ROOT/'datasets'/ds
        rows, y, parts, pairs, writers = manifests(folder)
        hashes = {n:sha(folder/n) for n in ('images.csv','val.csv','test.csv')}
        if args.mode == 'verify':
            pixels(BUNDLE, rows, range(len(rows)))
            print(ds, 'verified PNG digests', len(rows))
            continue
        raw = None
        for seed in args.seeds:
            out = HERE/'runs'/ds/str(seed)
            dest = out/f'epoch_{args.until:03d}'
            if args.mode == 'audit':
                cfg = m.read(dest/'metrics.json')['cfg']
                if (cfg['manifests'] != hashes or cfg['code'] != code or cfg['epochs'] != args.until
                    or cfg['dataset'] != ds or cfg['seed'] != seed):
                    raise RuntimeError('Source, data or seed mismatch')
                verify_result(dest,cfg)
                print(ds,seed,'audit OK')
                continue
            cfg = dict(dataset=ds, seed=seed, k=1, batch=BATCH, micro=micro, schedule_epochs=EPOCHS,
                       writers=writers, margin=MARGIN, scale=SCALE, torch=str(torch.__version__),
                       torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                       device=torch.cuda.get_device_name(), precision=str(dtype), code=code, git=SOURCE,
                       manifests=hashes, glyphs=image_sha, primary='cosine', split_sizes={s:len(v) for s,v in parts.items()})
            plan = dict(cfg, epochs=args.until)
            dest.mkdir(parents=True, exist_ok=True)
            if (dest/'metrics.json').exists():
                verify_result(dest,plan)
                print(ds,seed,'verified existing run')
                continue
            if (dest/'plan.json').exists() and m.read(dest/'plan.json') != plan:
                raise ValueError('Existing plan differs, use separate directory')
            m.write(dest/'plan.json',plan)
            if raw is None:
                print('Decoding and hashing PNGs',ds,len(rows),flush=True)
                raw = pixels(BUNDLE, rows, range(len(rows)))
            torch.cuda.reset_peak_memory_stats()
            net, best, history = train(out,cfg,raw,y,parts['train'],pairs['val'],device,dtype,
                                       args.until,args.checkpoint_every)
            m.write(dest/'history.json',history)
            m.save(dest/'best.pt',dict(model=best['model'],epoch=best['epoch'],cfg=plan))
            m.report(dest,plan,net,best['epoch'],raw,pairs,device)
            r = verify_result(dest, plan)
            print('VERIFIED',ds,seed,best['epoch'],r['test']['cosine'],flush=True)
            del net, best, history
            gc.collect()
        del raw
        gc.collect()

if __name__=='__main__':
    main()
