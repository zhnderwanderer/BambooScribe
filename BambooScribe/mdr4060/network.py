"""Independent implementation following Cui et al. CVIDL 2026, Figs. 2–4."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnext50_32x4d


class DualSparseECA(nn.Module):
    """Sparse local connectivity across channels. Kernel size is an assumption."""
    def __init__(self):
        super().__init__()
        self.filter = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=False)

    def forward(self, x):
        # The text specifies average + maximum, despite two GAP labels in Fig. 3.
        pooled = x.mean((2, 3)) + x.amax((2, 3))
        gate = self.filter(pooled.unsqueeze(1)).sigmoid().squeeze(1)
        return x * gate[:, :, None, None]


class MDRNet(nn.Module):
    def __init__(self, classes=11):
        super().__init__()
        net = resnext50_32x4d(weights=None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3, self.layer4 = net.layer2, net.layer3, net.layer4
        self.attention2, self.attention3 = DualSparseECA(), DualSparseECA()
        self.heads = nn.ModuleList(nn.Linear(c, 512) for c in (512, 1024, 2048))
        self.router = nn.Sequential(nn.Linear(1536, 128), nn.BatchNorm1d(128),
                                    nn.ReLU(), nn.Linear(128, 3))
        self.centers = nn.Parameter(F.normalize(torch.randn(classes, 512), dim=1))

    def forward(self, x):
        a = self.layer2(self.stem(x))
        b = self.layer3(a)
        c = self.layer4(b)
        # Fig. 2 puts the two gates on the branches before GAP.
        branches = (self.attention2(a), self.attention3(b), c)
        features = [head(t.mean((2, 3))) for head, t in zip(self.heads, branches)]
        logits = self.router(torch.cat(features, dim=1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = logits.float().softmax(dim=1)
            fused = (torch.stack(features, dim=1).float() * weights.unsqueeze(-1)).sum(1)
            z = F.normalize(fused, dim=1)
            return z, z @ F.normalize(self.centers, dim=1).T, weights


MARGIN, SCALE = .25, 20.


def arcface_loss(cosine, labels):
    target = cosine.gather(1, labels[:, None]).clamp(-1 + 1e-6, 1 - 1e-6)
    phi = target * math.cos(MARGIN) - (1 - target.square()).sqrt() * math.sin(MARGIN)
    phi = torch.where(target > math.cos(math.pi - MARGIN), phi,
                      target - MARGIN * math.sin(MARGIN))
    return F.cross_entropy(SCALE * cosine.scatter(1, labels[:, None], phi), labels)
