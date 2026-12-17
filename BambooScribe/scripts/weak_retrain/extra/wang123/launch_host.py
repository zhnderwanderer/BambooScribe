"""Use the same capped Wang 123 runner with CPU uint8 storage and CUDA batches."""
import launch
import json
import hashlib
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(launch.ROOT))
from gpu4060 import run as repo

original_pixels = repo.pixels
original_batch = repo.batch
original_scores = repo.scores


def scores(net,images,pairs,bs):
    # BF16 training intermediates are no longer needed for FP32 evaluation.
    # Return unused blocks before and after each call without changing batch size.
    torch.cuda.empty_cache()
    try:
        return original_scores(net,images,pairs,bs)
    finally:
        torch.cuda.empty_cache()


class HostCache:
    def __init__(self, data, device):
        self.data = data
        # The original trainer uses images.device for constructing the model,
        # the optimizer's training target and the scalar loss accumulator.
        self.device = torch.device(device)


def host_batch(images, ids):
    if not isinstance(images, HostCache):
        return original_batch(images, ids)
    subset = images.data[torch.as_tensor(ids, device='cpu')].to(images.device)
    return original_batch(subset,torch.arange(len(ids),device=images.device))


@torch.no_grad()
def compare_all(cache):
    """Check each actual glyph, permuted and repeated, before updating any weights."""
    n = len(cache.data)
    checks = 0
    for start in range(0,n,64):
        reference = cache.data[start:start+64].to(cache.device)
        ids = torch.arange(len(reference)-1,-1,-1).roll(7)
        if start==0:
            variants = (ids,ids[:48],ids[:32].repeat(2),ids[:1])
        else:
            variants = (ids,)
        for order in variants:
            expected = original_batch(reference,order)
            actual = host_batch(cache,start+order)
            if (expected.dtype != actual.dtype or expected.stride() != actual.stride()
                    or expected.device != actual.device
                    or not torch.equal(expected.view(torch.int32),actual.view(torch.int32))):
                raise RuntimeError(f'Host cache altered a CUDA batch near row {start}')
            checks += len(order)
            del expected, actual
        del reference
    return checks


def host_pixels(rows,indices,device):
    if str(device)!='cuda':
        raise ValueError('CUDA training required')
    data=original_pixels(rows,indices,'cpu')
    if data.dtype!=torch.uint8 or data.shape!=(len(rows),224,224):
        raise RuntimeError('Bad host image cache')
    cache=HostCache(data,device)
    checks=compare_all(cache)
    torch.cuda.empty_cache()
    matches = [name for name in ('mined','propagated','merged')
               if json.loads((launch.ROOT/'datasets'/name/'manifest.json').read_text('utf-8'))['n_images']==len(rows)]
    name, = matches
    report=dict(dataset=name,n_images=len(data),checked_including_repeats=checks,
                identical_float32_bits=True,identical_stride=True,device='cuda',storage='cpu',
                cache_bytes=data.numel(),cache_sha256=hashlib.sha256(memoryview(data.numpy()).cast('B')).hexdigest(),
                launcher=repo.sha(Path(__file__)),limits=repo.sha(Path(launch.__file__)),
                trainer=repo.sha(launch.ENTRY),engine=repo.sha(Path(repo.__file__)))
    repo.write(launch.HOME/f'host_{name}.json',report)
    print('Host cache verified bit for bit',report,flush=True)
    return cache


if __name__ == '__main__':
    repo.pixels=host_pixels
    repo.batch=host_batch
    repo.scores=scores
    try:
        launch.main()
    finally:
        repo.pixels=original_pixels
        repo.batch=original_batch
        repo.scores=original_scores
