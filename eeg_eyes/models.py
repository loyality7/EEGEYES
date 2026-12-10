"""Shared neural architectures for EEGEYES."""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelSE(nn.Module):
    """Squeeze-and-Excitation attention over EEG channels."""

    def __init__(self, n_channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, n_channels // reduction)
        self.net = nn.Sequential(
            nn.Linear(n_channels, mid),
            nn.GELU(),
            nn.Linear(mid, n_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.net(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class EEGEncoderV3(nn.Module):
    """Multi-scale Spatiotemporal Conv + Channel-SE + Transformer for 1-rep & 80-rep EEG."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 512):
        super().__init__()
        self.se = ChannelSE(n_channels)

        self.fast_conv = nn.Conv1d(n_channels, n_channels * 2, kernel_size=9, padding=4, groups=n_channels, bias=False)
        self.slow_conv = nn.Conv1d(n_channels, n_channels * 2, kernel_size=25, padding=12, groups=n_channels, bias=False)
        self.tok_norm = nn.Sequential(nn.BatchNorm1d(n_channels * 4), nn.GELU())

        self.ch_proj = nn.Linear(n_channels * 4, 128)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.25, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.conv_branch = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(),
            nn.Conv2d(48, 48, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 5), stride=(1, 2)),
            nn.Dropout(0.35),
        )
        with torch.no_grad():
            conv_dim = self.conv_branch(torch.zeros(1, 1, n_channels, n_times)).flatten(1).shape[1]

        self.head = nn.Sequential(
            nn.Linear(conv_dim + 128, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(768, embed_dim),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.se(x)
        c_feat = self.conv_branch(x.unsqueeze(1)).flatten(1)
        t_tok = self.tok_norm(torch.cat([self.fast_conv(x), self.slow_conv(x)], dim=1)).transpose(1, 2)
        t_feat = self.transformer(self.ch_proj(t_tok)).mean(dim=1)
        return F.normalize(self.head(torch.cat([c_feat, t_feat], dim=1)), dim=-1)


class EEGPixelDecoder(nn.Module):
    """Maps (B, C, T) EEG to a (B, 3, 64, 64) blurry layout/color image."""

    def __init__(self, n_channels: int = 17, n_times: int = 100):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 2)),
            nn.Dropout(0.25),
        )
        with torch.no_grad():
            flat_dim = self.encoder(torch.zeros(1, 1, n_channels, n_times)).flatten(1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.GELU(),
            nn.Linear(512, 256 * 4 * 4),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x.unsqueeze(1)).flatten(1)
        z = self.fc(h).view(-1, 256, 4, 4)
        return self.decoder(z)


class ImageryBridgeModel(nn.Module):
    """Adapts 14-ch 32-step imagined EEG into the 17-ch 100-step EEGEncoderV3 CLIP space."""

    def __init__(self, pretrained_ckpt: Path | None = None):
        super().__init__()
        self.spatial_adapter = nn.Sequential(
            nn.Conv1d(14, 17, kernel_size=1),
            nn.BatchNorm1d(17),
            nn.GELU(),
        )
        self.backbone = EEGEncoderV3(n_channels=17, n_times=100, embed_dim=512)
        if pretrained_ckpt is not None and pretrained_ckpt.exists():
            state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)["model"]
            self.backbone.load_state_dict(state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=100, mode="linear", align_corners=False)
        x = self.spatial_adapter(x)
        return self.backbone(x)


class SubjectAffineAdapter(nn.Module):
    """Per-subject spatial linear alignment + channel normalization initialized at identity."""

    def __init__(self, n_channels: int = 17):
        super().__init__()
        self.spatial = nn.Conv1d(n_channels, n_channels, kernel_size=1, bias=True)
        nn.init.eye_(self.spatial.weight.view(n_channels, n_channels))
        nn.init.zeros_(self.spatial.bias)
        self.norm = nn.BatchNorm1d(n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.spatial(x))


class MultiSubjectEEGEncoderV3(nn.Module):
    """Shared EEGEncoderV3 with per-subject affine adapters and a canonical path for unseen subjects."""

    def __init__(self, n_subjects: int = 10, n_channels: int = 17, n_times: int = 100, embed_dim: int = 512):
        super().__init__()
        self.adapters = nn.ModuleList([SubjectAffineAdapter(n_channels) for _ in range(n_subjects)])
        self.canonical_norm = nn.BatchNorm1d(n_channels)
        self.backbone = EEGEncoderV3(n_channels=n_channels, n_times=n_times, embed_dim=embed_dim)

    @property
    def logit_scale(self) -> nn.Parameter:
        return self.backbone.logit_scale

    def forward(self, x: torch.Tensor, subj_ids: torch.Tensor | None = None) -> torch.Tensor:
        if subj_ids is None:
            x_aligned = self.canonical_norm(x)
        else:
            x_aligned = torch.empty_like(x)
            for s in torch.unique(subj_ids):
                mask = subj_ids == s
                x_aligned[mask] = self.adapters[int(s.item())](x[mask])
        return self.backbone(x_aligned)


