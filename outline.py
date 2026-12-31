"""One network, two jobs: outline the tumour and name the class (lung CT and kidney CT).

EfficientNet-B0 encoder + small U-Net decoder (lump.Finder). The class head sees the whole slice (encoder average) and the
strongest spots of the outline branch, so the answer rests on where a tumour was found and not on the look of the hospital's
scans. Trained on patients with expert outlines plus the older image-level sets (tools/outline_training/).
It offers the same calls as a timm model (forward, forward_features, forward_head), so Grad-CAM and similar cases work unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lump import Finder

_MEAN, _STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class OutlineNet(nn.Module):
    def __init__(self, n_classes, maps=1):
        super().__init__()
        self.u = Finder(maps); self.sp = nn.Conv2d(32 + maps, 64, 1); self.fc = nn.Linear(320 + 64, n_classes); self.dp = nn.Dropout(0.3)

    def _decode(self, f):
        y = f[-1]
        for u, k in zip(self.u.up, f[-2::-1]):
            y = u(torch.cat([F.interpolate(y, size=k.shape[-2:], mode="bilinear", align_corners=False), k], 1))
        return y, self.u.head(y)

    def forward_features(self, x):
        g = (x * _STD + _MEAN).mean(1, keepdim=True)  # back to the grey image, then the normalisation used in training
        g = ((g - 0.449) / 0.226).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        f = self.u.enc(g); self._skips = f[:-1]
        return f[-1]

    def forward_head(self, feats, pre_logits=False):
        y, o = self._decode([*self._skips, feats]); self._map = o
        spots = F.avg_pool2d(F.silu(self.sp(torch.cat([y, o], 1))), 4).amax((2, 3))
        v = torch.cat([feats.mean((2, 3)), spots], 1)
        return v if pre_logits else self.fc(self.dp(v))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def raw(self, g3):
        """Outline maps and class scores for an input that is already grey-normalised (lump._norm)."""
        f = self.u.enc(g3); y, o = self._decode(f); self._skips = f[:-1]
        spots = F.avg_pool2d(F.silu(self.sp(torch.cat([y, o], 1))), 4).amax((2, 3))
        return o, self.fc(self.dp(torch.cat([f[-1].mean((2, 3)), spots], 1)))

    @torch.no_grad()
    def outline(self, x):
        """Tumour probability for every pixel (last map), at the input size."""
        self.eval(); self(x)
        return F.interpolate(self._map[:, -1:].sigmoid(), size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].numpy()
