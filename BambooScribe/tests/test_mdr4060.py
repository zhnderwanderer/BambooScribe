import csv
import json
import shutil
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from mdr4060 import run
from mdr4060.data import batches, inputs
from mdr4060.network import MDRNet, arcface_loss


def test_sampling():
    train = np.arange(10528)
    assert len(batches(train, 42, 1, 1)) == 165
    steps = batches(train, 42, 1, 200)
    assert len(steps) == 32900
    assert (np.bincount(np.concatenate(steps)) == 200).all()


def test_architecture():
    torch.set_num_threads(3)
    model = MDRNet()
    images = torch.randint(256, (2, 224, 224, 3), dtype=torch.uint8)
    z, cos, weights = model(inputs(images, 'cpu', augment=True))
    assert z.shape == (2, 512) and cos.shape == (2, 11) and weights.shape == (2, 3)
    torch.testing.assert_close(z.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    loss = arcface_loss(cos, torch.tensor([0, 1]))
    loss.backward()
    for branch in [model.attention2.filter, model.attention3.filter, model.router[0]]:
        assert torch.isfinite(branch.weight.grad).all() and branch.weight.grad.abs().sum() > 0


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 512)
        self.center = nn.Linear(512, 11)

    def forward(self, x):
        z = torch.nn.functional.normalize(self.fc(x.mean((2, 3))), dim=1)
        return z, self.center(z).tanh(), None


def test_resume_and_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(run, 'MDRNet', TinyModel)
    monkeypatch.setattr(run, 'EPOCHS', 2)
    torch.set_num_threads(2)
    images = torch.randint(256, (16, 224, 224, 3), dtype=torch.uint8)
    labels = torch.arange(16) // 2
    cfg = dict(seed=42, k=1, micro=4)
    device = torch.device('cpu')
    out = tmp_path / 'output'
    dest = out / '42'
    dest.mkdir(parents=True)
    for path in ('gpu.json', 'config.json'):
        run.write(out / path, cfg)
    pairs = {name: (list('abcd'), np.array([0, 2, 0, 1])+i,
                    np.array([1, 3, 2, 3])+i, np.array([1, 1, 0, 0]))
             for name, i in [('val', 8), ('test', 12)]}
    args = (cfg, images, labels, np.arange(8), pairs['val'], device, None)
    ref = tmp_path / 'ref'
    ref.mkdir()
    expected, epoch = run.train(ref, *args)
    update = run.update
    calls = []
    def interrupt(*a):
        if calls:
            raise InterruptedError
        calls.append(1)
        return update(*a)
    monkeypatch.setattr(run, 'update', interrupt)
    with pytest.raises(InterruptedError):
        run.train(dest, *args)
    monkeypatch.setattr(run, 'update', update)
    model, best = run.train(dest, *args)
    assert best == epoch
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, expected.state_dict()[key], atol=0, rtol=0)
    record = run.report(dest, cfg, model, best, images, pairs, device)
    run.package(out, [record], 1)
    with ZipFile(tmp_path / 'BambooID-MDR-K1-results.zip') as archive:
        assert json.loads(archive.read('summary.json'))['seeds'] == [42]
        assert len(archive.read('42/test.csv').splitlines()) == 5
        assert '42/best.pt' in archive.namelist()
    with (dest / 'test.csv').open() as f:
        for row in csv.DictReader(f):
            for key, col, pred in [('cosine', 'score', 'prediction'), ('posterior','posterior','posterior_prediction')]:
                assert int(row[pred]) == (float(row[col]) >= record['val'][key]['threshold'])


def test_display_name_is_not_an_eligibility_check(monkeypatch, tmp_path):
    (tmp_path / 'bambooscribe').mkdir()
    for name in ['model.py', 'metric_learning.py']:
        shutil.copy(run.ROOT / 'bambooscribe' / name, tmp_path / 'bambooscribe')
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    monkeypatch.setattr(run, 'SEEDS', ())
    monkeypatch.setattr(run, 'manifests', lambda _: ([], [], {}, {}, []))
    monkeypatch.setattr(run, 'package', lambda *args: None)
    monkeypatch.setattr(run, 'select_micro', lambda *args: 32)
    monkeypatch.setattr('sys.argv', ['run'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda dev: (8, 9))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda dev: type('GPU', (), {'total_memory': 8*2**30}))
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    for name in ('GTX 1050', 'RTX 4060 Laptop'):
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda dev: name)
        run.main()
    cfg = run.read(tmp_path / 'output-MDR-K1/config.json')
    assert cfg['capability'] == [8, 9] and cfg['micro'] == 32
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(SystemExit, match='No CPU fallback'):
        run.main()
