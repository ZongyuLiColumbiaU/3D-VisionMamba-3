from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_vendor_mamba_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    vendor = repo_root / "third_party" / "mamba-main"
    if vendor.exists() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


_ensure_vendor_mamba_on_path()

try:
    from mamba_ssm.modules.mamba3 import Mamba3
except Exception as exc:
    raise ImportError(
        "Failed to import Mamba3 from the bundled third_party/mamba-main source tree. "
        "Make sure the Mamba-3 runtime dependencies are available."
    ) from exc


class LayerNormChannelFirst3D(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None, None] + self.bias[:, None, None, None]


class ConvStem3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, patch_size: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
            bias=False,
        )
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.proj(x)))


class ConvDownsample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            LayerNormChannelFirst3D(in_channels),
            nn.Conv3d(in_channels, out_channels, kernel_size=2, stride=2, bias=False),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeedForwardTokens(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Mamba3VisionBlock3D(nn.Module):
    """
    Mamba-3 block for 3D feature maps.

    Input shape: (B, C, D, H, W)
    Flattened token shape inside the block: (B, L, C)
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 32,
        ngroups: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if (expand * dim) % headdim != 0:
            raise ValueError(
                f"expand * dim must be divisible by headdim. Got expand={expand}, dim={dim}, headdim={headdim}."
            )
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim)
        self.mamba = Mamba3(
            d_model=dim,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForwardTokens(dim=dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        spatial = x.shape[2:]
        tokens = x.reshape(b, c, -1).transpose(1, 2)
        tokens = tokens + self.mamba(self.norm1(tokens))
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, *spatial)


class Stage3D(nn.Module):
    def __init__(
        self,
        channels: int,
        depth: int,
        d_state: int,
        expand: int,
        headdim: int,
        ngroups: int,
        mlp_ratio: float,
        dropout: float,
        chunk_size: int,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                Mamba3VisionBlock3D(
                    dim=channels,
                    d_state=d_state,
                    expand=expand,
                    headdim=headdim,
                    ngroups=ngroups,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    chunk_size=chunk_size,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


@dataclass
class VisionMamba3DConfig:
    in_channels: int = 1
    out_channels: int = 1
    patch_size: int = 4
    dims: Tuple[int, int, int, int] = (64, 128, 256, 384)
    depths: Tuple[int, int, int, int] = (1, 1, 2, 2)
    d_state: int = 64
    expand: int = 2
    headdim: int = 32
    ngroups: int = 1
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    chunk_size: int = 64


class VisionMamba3DRegressor(nn.Module):
    """
    Hierarchical 3D VisionMamba-3 backbone with a regression head.

    Intended use:
    - brain age prediction
    - disease severity prediction
    - quantitative imaging biomarker regression
    """

    def __init__(self, cfg: VisionMamba3DConfig | None = None, **kwargs) -> None:
        super().__init__()
        if cfg is None:
            cfg = VisionMamba3DConfig(**kwargs)
        self.cfg = cfg

        dims = cfg.dims
        depths = cfg.depths
        if len(dims) != 4 or len(depths) != 4:
            raise ValueError("dims and depths must both have length 4.")

        self.stem = ConvStem3D(cfg.in_channels, dims[0], patch_size=cfg.patch_size)

        self.stage1 = Stage3D(
            channels=dims[0],
            depth=depths[0],
            d_state=cfg.d_state,
            expand=cfg.expand,
            headdim=cfg.headdim,
            ngroups=cfg.ngroups,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            chunk_size=cfg.chunk_size,
        )
        self.down1 = ConvDownsample3D(dims[0], dims[1])

        self.stage2 = Stage3D(
            channels=dims[1],
            depth=depths[1],
            d_state=cfg.d_state,
            expand=cfg.expand,
            headdim=cfg.headdim,
            ngroups=cfg.ngroups,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            chunk_size=cfg.chunk_size,
        )
        self.down2 = ConvDownsample3D(dims[1], dims[2])

        self.stage3 = Stage3D(
            channels=dims[2],
            depth=depths[2],
            d_state=cfg.d_state,
            expand=cfg.expand,
            headdim=cfg.headdim,
            ngroups=cfg.ngroups,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            chunk_size=cfg.chunk_size,
        )
        self.down3 = ConvDownsample3D(dims[2], dims[3])

        self.stage4 = Stage3D(
            channels=dims[3],
            depth=depths[3],
            d_state=cfg.d_state,
            expand=cfg.expand,
            headdim=cfg.headdim,
            ngroups=cfg.ngroups,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            chunk_size=cfg.chunk_size,
        )

        self.head_norm = LayerNormChannelFirst3D(dims[3])
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(dims[3], dims[3] // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(dims[3] // 2, cfg.out_channels),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down1(x))
        x = self.stage3(self.down2(x))
        x = self.stage4(self.down3(x))
        x = self.head_norm(x)
        x = self.pool(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        out = self.head(features)
        return out


if __name__ == "__main__":
    cfg = VisionMamba3DConfig(in_channels=1, out_channels=1)
    model = VisionMamba3DRegressor(cfg)
    x = torch.randn(2, 1, 96, 96, 96)
    y = model(x)
    print(f"input : {tuple(x.shape)}")
    print(f"output: {tuple(y.shape)}")
