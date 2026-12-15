"""CHUBS-15k matched evaluation of the paper-guided MDR-Net reimplementation."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np
import torch
import torchvision

from bambooscribe.model import measure, validation_threshold
from .data import HERE, ROOT, SEEDS, BATCH, sha, manifests, pixels, inputs, batches
from .network import MDRNet, arcface_loss, SCALE, MARGIN

EPOCHS = 100
SCORES = ('cosine', 'posterior')


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, obj):
    temp = path.with_suffix('.partial')
    torch.save(obj, temp)
    temp.replace(path)


def setup(seed, device, dtype):
    torch.manual_seed(seed)
    model = MDRNet().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4, foreach=False)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    return model, optimizer, scaler


def update(model, optimizer, scaler, raw, labels, micro, device, dtype):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for i in range(0, len(raw), micro):
        x = inputs(raw[i:i+micro], device, augment=True)
        y = labels[i:i+micro].to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            _, cosine, _ = model(x)
        loss = arcface_loss(cosine, y) * (len(y) / len(raw))
        scaler.scale(loss).backward()
        total += loss.detach()
    scaler.step(optimizer)
    scaler.update()
    return total


def probe(device, dtype, micro):
    # Includes backward, optimizer state allocation and a second step.
    m, opt, scaler = setup(42, device, dtype)
    raw = torch.randint(0, 256, (micro, 224, 224, 3), dtype=torch.uint8)
    for _ in range(2):
        loss = update(m, opt, scaler, raw, torch.arange(micro) % 11, micro, device, dtype)
        if not math.isfinite(loss.item()):
            raise RuntimeError('CUDA probe produced a non-finite loss')


def select_micro(device, dtype):
    for size in (64, 32, 16, 8):
        torch.cuda.empty_cache()
        try:
            print('CUDA trial step, microbatch', size)
            probe(device, dtype, size)
            return size
        except torch.cuda.OutOfMemoryError:
            print('CUDA memory insufficient for', size)
    raise RuntimeError('Close GPU applications and retry. CPU training disabled.')


@torch.inference_mode()
def scores(model, images, pairs, micro, device):
    model.eval()
    _, a, b, _ = pairs
    ids, inverse = np.unique(np.r_[a, b], return_inverse=True)
    embeddings = []
    for chunk in torch.as_tensor(ids).split(micro):
        z, cosine, _ = model(inputs(images[chunk], device))
        embeddings.append(torch.cat([z, (cosine * SCALE).softmax(1)], dim=1).cpu())
    data = torch.cat(embeddings).numpy().astype(float)
    left, right = inverse.reshape(2, -1)
    output = {key: np.einsum('ij,ij->i', block[left], block[right])
              for key, block in zip(SCORES, (data[:, :512], data[:, 512:]))}
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError('Non-finite scores')
    return output


def train(dest, cfg, images, labels, train_ids, val, device, dtype):
    seed, k, micro = cfg['seed'], cfg['k'], cfg['micro']
    model, opt, scaler = setup(seed, device, dtype)
    resume = dest / 'resume.pt'
    history, best, offset, running, elapsed = [], None, 0, 0., 0.
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['cfg'] != cfg:
            raise ValueError('Checkpoint differs from this run. Restore original environment.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history, best, offset = state['history'], state['best'], state['offset']
        running, elapsed = state['running'], state['elapsed']
        del state
        print(f'Restored {len(history)} epochs and {offset} steps')

    def checkpoint(step, loss_sum, seconds):
        save(resume, dict(cfg=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                          scaler=scaler.state_dict(), history=history, best=best,
                          offset=step, running=loss_sum, elapsed=seconds))

    for epoch in range(len(history)+1, EPOCHS+1):
        model.train()
        start = time.monotonic()
        lr = 1e-6 + (2e-4 - 1e-6) * .5 * (1 + math.cos(math.pi*(epoch-1)/EPOCHS))
        for group in opt.param_groups:
            group['lr'] = lr
        order = batches(train_ids, seed, epoch, k)
        total = torch.tensor(running, device=device, dtype=torch.float64)
        for step in range(offset, len(order)):
            # Restore augmentation stream at any saved step independently of probing.
            torch.manual_seed(seed * 10**8 + epoch * 100000 + step)
            idx = torch.as_tensor(order[step])
            total += update(model, opt, scaler, images[idx], labels[idx], micro, device, dtype) * len(idx)
            done = step + 1
            if done in (1, 20, len(order)) or done % 100 == 0:
                loss = total.item() / min(done * BATCH, len(train_ids)*k)
                if not math.isfinite(loss):
                    raise ValueError('Non-finite training loss')
                seconds = elapsed + time.monotonic() - start
                eta = seconds / done * (len(order) * (EPOCHS - epoch + 1) - done)
                print(f'Seed {seed} epoch {epoch}/{EPOCHS} step {done}/{len(order)} '
                      f'loss {loss:.5f} train ETA this seed {eta/3600:.2f} h')
                if done % 500 == 0 and done < len(order):
                    checkpoint(done, total.item(), seconds)
        v = scores(model, images, val, micro, device)['cosine']
        result = measure(val[3], v, validation_threshold(val[3], v))
        key = (result['balanced_accuracy'], result['auc'])
        if best is None or key > best['key']:
            best = dict(epoch=epoch, key=key, model={k_: v_.detach().cpu().clone()
                                                    for k_, v_ in model.state_dict().items()})
        history.append(dict(epoch=epoch, val=result, lr=lr, train_loss=loss,
                            seconds=elapsed + time.monotonic() - start))
        offset, running, elapsed = 0, 0., 0.
        checkpoint(0, 0., 0.)
        write(dest / 'history.json', history)
        print(f"Epoch {epoch} validation accuracy {key[0]:.4f}, best epoch {best['epoch']}")
    write(dest / 'history.json', history)
    model.load_state_dict(best['model'])
    save(dest / 'best.pt', dict(model=best['model'], epoch=best['epoch'], cfg=cfg))
    return model, best['epoch']


def report(dest, cfg, model, epoch, images, pairs, device):
    result = dict(cfg=cfg, best_epoch=epoch)
    thresholds = {}
    for name in ('val', 'test'):
        pair_ids, a, b, y = pairs[name]
        values = scores(model, images, pairs[name], cfg['micro'], device)
        if name == 'val':
            thresholds = {key: validation_threshold(y, v) for key, v in values.items()}
            write(dest / 'selection.json', dict(epoch=epoch, thresholds=thresholds))
        result[name] = {key: measure(y, score, thresholds[key]) for key, score in values.items()}
        with (dest / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['pair_id', 'label', 'score', 'prediction', 'posterior', 'posterior_prediction'])
            for uid, label, c, p in zip(pair_ids, y, values['cosine'], values['posterior']):
                writer.writerow([uid, label, float(c), int(c >= thresholds['cosine']),
                                 float(p), int(p >= thresholds['posterior'])])
    result['files'] = {name: sha(dest / name) for name in
                       ('history.json', 'best.pt', 'selection.json', 'val.csv', 'test.csv')}
    write(dest / 'metrics.json', result)
    return result


def package(out, records, k):
    summary = dict(dataset='CHUBS-15k v1', model='MDR-Net independent implementation',
                   primary='cosine', k=k, seeds=[r['cfg']['seed'] for r in records])
    for key in SCORES:
        summary[key] = {m: float(np.mean([r['test'][key][m] for r in records]))
                        for m in ('accuracy', 'auc', 'far', 'frr', 'eer', 'f1')}
    write(out / 'summary.json', summary)
    path = out.parent / f'BambooID-MDR-K{k}-results.zip'
    tmp = path.with_suffix('.tmp')
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as archive:
        for p in (HERE / 'checksums.json', out / 'summary.json', out / 'config.json', out / 'gpu.json'):
            archive.write(p, p.name)
        for r in records:
            folder = out / str(r['cfg']['seed'])
            for name in ['metrics.json', *r['files']]:
                archive.write(folder / name, folder.name + '/' + name,
                              compress_type=ZIP_STORED if name.endswith('.pt') else ZIP_DEFLATED)
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError('Result ZIP corrupted')
    tmp.replace(path)
    print(json.dumps(summary, indent=2))
    print('DONE:', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, choices=(1, 200), default=1)
    parser.add_argument('--mode', choices=('verify', 'smoke', 'train'), default='train')
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = ROOT / 'bundle'
    rows, y, parts, pairs, writers = manifests(folder)
    if args.mode == 'verify':
        pixels(folder, rows, range(len(rows)))
        print('All 15000 RGB images verified')
        return
    if args.mode == 'smoke':
        cpu = torch.device('cpu')
        model, opt, scaler = setup(42, cpu, None)
        idx = parts['train'][:4]
        raw = pixels(folder, rows, idx)
        loss = update(model, opt, scaler, raw, torch.as_tensor(y[idx]), 2, cpu, None)
        if not math.isfinite(loss.item()):
            raise ValueError('Smoke failed')
        print('CPU smoke only, loss', loss.item())
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check NVIDIA driver. No CPU fallback.')
    device = torch.device('cuda:0')
    cap = torch.cuda.get_device_capability(device)
    dtype = torch.bfloat16 if cap[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    gpu = dict(display_name=torch.cuda.get_device_name(device), capability=list(cap),
               total_bytes=torch.cuda.get_device_properties(device).total_memory, precision=str(dtype))
    print('Device (display name is informational only):', gpu)
    out = ROOT / f'output-MDR-K{args.k}'
    out.mkdir(exist_ok=True)
    lock = out / 'config.json'
    if lock.exists():
        micro = read(lock)['micro']
    else:
        micro = select_micro(device, dtype)
        torch.cuda.empty_cache()
    paths = [HERE / f for f in ('run.py', 'data.py', 'network.py', 'checksums.json', 'requirements-win.txt')]
    paths.extend(ROOT / 'bambooscribe' / f for f in ('model.py', 'metric_learning.py'))
    cfg = dict(k=args.k, batch=BATCH, micro=micro, epochs=EPOCHS, margin=MARGIN, scale=SCALE,
               seeds=list(SEEDS), writers=writers, code={p.name: sha(p) for p in paths},
               torch=str(torch.__version__), torchvision=str(torchvision.__version__),
               cuda=torch.version.cuda, capability=list(cap), precision=str(dtype))
    if lock.exists() and cfg != read(lock):
        raise ValueError('Environment or settings changed. Use the original folder and software.')
    write(lock, cfg)
    if not (out / 'gpu.json').exists():
        write(out / 'gpu.json', gpu)
    print('Batch 64, microbatch', micro, 'K', args.k, 'epochs', EPOCHS)
    images, records = None, []
    for seed in SEEDS:
        dest = out / str(seed)
        dest.mkdir(exist_ok=True)
        record = dest / 'metrics.json'
        current = dict(cfg, seed=seed)
        if record.exists():
            result = read(record)
            if result['cfg'] != current or any(sha(dest / f) != h for f, h in result['files'].items()):
                raise ValueError('Changed configuration or incomplete results')
        else:
            if images is None:
                print('Loading and checking RGB images in system RAM...')
                images = pixels(folder, rows, range(len(rows)))
            model, epoch = train(dest, current, images, torch.as_tensor(y), parts['train'],
                                 pairs['val'], device, dtype)
            result = report(dest, current, model, epoch, images, pairs, device)
            del model
            (dest / 'resume.pt').unlink(missing_ok=True)
        records.append(result)
        print('Completed seed', seed)
    package(out, records, args.k)


class Log:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, s):
        self.file.write(s)
        self.file.flush()
        return self.stream.write(s)

    def flush(self):
        self.file.flush()
        self.stream.flush()


if __name__ == '__main__':
    from contextlib import redirect_stdout
    with (ROOT / 'MDR.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(Log(sys.stdout, log)):
            main()
