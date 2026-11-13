"""
Mamba scan layers used by AnisoMamba-Reg.

  * MambaLayer: single-scan Mamba layer of the MambaMorph baseline
    (derived from https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).

Modified by Min Sung Lee (2026): removed unused scan layers.
"""

import torch
from torch import nn
from mamba_ssm import Mamba


class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, downsample=None, depth=1):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        if depth > 1:
            self.extra_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth - 1)])
            self.extra_mambas = nn.ModuleList(
                [
                    Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
                    for _ in range(depth - 1)
                ]
            )
        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=nn.LayerNorm, reduce_factor=4)
        else:
            self.downsample = None

    def forward(self, x, H, W, T):
        B, C = x.shape[0], x.shape[-1]
        assert C == self.dim
        x_norm = self.norm(x)
        if x_norm.dtype == torch.float16:
            x_norm = x_norm.type(torch.float32)
        x_mamba = self.mamba(x_norm)
        if self.depth == 1:
            x = x_mamba.type(x.dtype)
        else:
            x = x + x_mamba.type(x.dtype)  # depth>1: residual
            for i in range(self.depth - 1):
                x_norm = self.extra_norms[i](x)
                if x_norm.dtype == torch.float16:
                    x_norm = x_norm.type(torch.float32)
                x_mamba = self.extra_mambas[i](x_norm)
                x = x + x_mamba.type(x.dtype)

        if self.downsample is not None:
            x_down = self.downsample(x, H, W, T)
            Wh, Ww, Wt = (H + 1) // 2, (W + 1) // 2, (T + 1) // 2
            return x, H, W, T, x_down, Wh, Ww, Wt
        else:
            return x, H, W, T, x, H, W, T


_SCAN_PERMS = {
    "HWT": (0, 1, 2, 3, 4),
    "THW": (0, 3, 1, 2, 4),
    "HTW": (0, 1, 3, 2, 4),  # order H, T, W
    "WHT": (0, 2, 1, 3, 4),  # order W, H, T
    "WTH": (0, 2, 3, 1, 4),  # order W, T, H
    "TWH": (0, 3, 2, 1, 4),  # order T, W, H
}


class FlexScanMambaLayer(nn.Module):
    def __init__(
        self,
        dim,
        scan_order="THW",
        scan_order2=None,
        scan_order3=None,
        scan_order4=None,
        flip_scans=False,
        d_state=16,
        d_conv=4,
        expand=2,
        downsample=None,
    ):
        super().__init__()
        for so in [scan_order, scan_order2, scan_order3, scan_order4]:
            assert so is None or so in _SCAN_PERMS, f"Unknown scan_order: {so}"
        self.dim = dim
        self.perms = [_SCAN_PERMS[scan_order]]
        for so in [scan_order2, scan_order3, scan_order4]:
            if so is not None:
                self.perms.append(_SCAN_PERMS[so])
        self.flip_scans = flip_scans
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.downsample = (
            downsample(dim=dim, norm_layer=nn.LayerNorm, reduce_factor=4) if downsample else None
        )
        self.perm = self.perms[0]

    def _single_scan(self, x_norm, H, W, T, p, flip=False):
        """Process one scan direction and restore the HWT order; flip=True reverses the sequence."""
        B, L, C = x_norm.shape
        x_perm = x_norm.reshape(B, H, W, T, C).permute(*p).reshape(B, L, C)
        if flip:
            x_perm = torch.flip(x_perm, dims=[1])
        x_mb = self.mamba(x_perm)
        if flip:
            x_mb = torch.flip(x_mb, dims=[1])
        inv_p = [0] + [p.index(i) for i in range(1, 4)] + [4]
        shape_perm = [H, W, T]
        perm_shape = [shape_perm[p[i + 1] - 1] for i in range(3)]
        return (
            x_mb.reshape(B, *perm_shape, C)
            .permute(*[0] + [inv_p[i + 1] for i in range(3)] + [4])
            .reshape(B, L, C)
        )

    def forward(self, x, H, W, T):
        B, L, C = x.shape
        x_norm = self.norm(x)
        if x_norm.dtype == torch.float16:
            x_norm = x_norm.type(torch.float32)

        x_back = self._single_scan(x_norm, H, W, T, self.perms[0])
        for p in self.perms[1:]:
            x_back = x_back + self._single_scan(x_norm, H, W, T, p)
        if self.flip_scans:
            for p in self.perms:
                x_back = x_back + self._single_scan(x_norm, H, W, T, p, flip=True)

        x = x + x_back.type(x.dtype)

        if self.downsample is not None:
            x_down = self.downsample(x, H, W, T)
            return x, H, W, T, x_down, (H + 1) // 2, (W + 1) // 2, (T + 1) // 2
        return x, H, W, T, x, H, W, T
