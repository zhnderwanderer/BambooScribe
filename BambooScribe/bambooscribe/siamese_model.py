"""Single shared encoder reconstructed from Wang et al., Figs. 3–5 and Eqs. 1–2.

Wang et al. https://doi.org/10.1038/s40494-026-02416-8
Figures 3 and 4 specify stage outputs, kernels, stem and tail activations, and
the 960→10 projection. The paper does not give the expansion width or SE flag
for every block. We fill in repeat counts and expansion widths from Table 1
of Howard et al. (https://arxiv.org/abs/1905.02244), whose Large configuration
matches all six figure stages. We use the illustrated SE block in all 15
positions and standard batch normalization on linear projections. Initialization
is from scratch. The encoder outputs unconstrained Euclidean coordinates.
"""
import torch
from torch import nn
from torch.nn import functional as F


# (depthwise kernel, output channels, stride of first block, expansion channels per block)
STAGES = (
    (3, 16, 1, (16,)),
    (3, 24, 2, (64, 72)),
    (5, 40, 2, (72, 120, 120)),
    (3, 80, 2, (240, 200, 184, 184)),
    (3, 112, 1, (480, 672)),
    (5, 160, 2, (672, 960, 960)),
)


def conv_bn_relu6(ch_in, ch_out, kernel, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(ch_in, ch_out, kernel, stride=stride, padding=kernel//2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(ch_out),
        nn.ReLU6(inplace=True),
    )


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels//4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//4, channels, 1),
            nn.Hardsigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class InvertedResidualSE(nn.Module):
    def __init__(self, channels, expanded, out, kernel, stride):
        super().__init__()
        self.residual = stride == 1 and channels == out
        self.block = nn.Sequential(
            conv_bn_relu6(channels, expanded, 1),
            conv_bn_relu6(expanded, expanded, kernel, stride, groups=expanded),
            SqueezeExcitation(expanded),
            nn.Conv2d(expanded, out, 1, bias=False),
            nn.BatchNorm2d(out),
        )

    def forward(self, x):
        result = self.block(x)
        return result + x if self.residual else result


class WangSiameseEncoder(nn.Module):
    """Map an (N, 3, 224, 224) image batch to (N, 10) embeddings. Reuse for both sides."""

    def __init__(self):
        super().__init__()
        self.stem = conv_bn_relu6(3, 16, 3, stride=2)
        channels = 16
        stages = []
        for kernel, out, first_stride, widths in STAGES:
            blocks = []
            for index, expanded in enumerate(widths):
                blocks.append(InvertedResidualSE(channels, expanded, out, kernel,
                                                 first_stride if index == 0 else 1))
                channels = out
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.tail = conv_bn_relu6(channels, 960, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(960, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, images):
        x = self.stages(self.stem(images))
        return self.fc(self.pool(self.tail(x)).flatten(1))


def contrastive_loss(embedding_a, embedding_b, label, margin=0.60):
    """Half-mean contrastive loss. Label 1 pulls together, 0 pushes to the margin."""
    if embedding_a.ndim != 2 or embedding_a.shape != embedding_b.shape:
        raise ValueError("Expect two equally shaped (N, D) embeddings.")
    labels = label.reshape(-1).to(dtype=embedding_a.dtype, device=embedding_a.device)
    if len(labels) != len(embedding_a):
        raise ValueError("Need one label per embedding pair.")
    distance = torch.linalg.vector_norm(embedding_a - embedding_b, dim=1)
    hinge = F.relu(margin - distance)
    return (labels*distance.square() + (1-labels)*hinge.square()).mean()*0.5
