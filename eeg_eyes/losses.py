"""Shared loss functions for EEGEYES semantic alignment and layout reconstruction."""

import torch
import torch.nn.functional as F


def clip_loss(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE contrastive loss + MSE alignment in CLIP space."""
    logits = scale * (pred @ target.T)
    labels = torch.arange(len(pred), device=pred.device)
    loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss_nce + 2.0 * F.mse_loss(pred, target)


def ssim_score(pred: torch.Tensor, target: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Computes per-image SSIM in [0, 1] using fast box pooling."""
    pad = window // 2
    mu_x = F.avg_pool2d(pred, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(pred * pred, window, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, window, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, window, stride=1, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return (num / den.clamp(min=1e-6)).mean(dim=(1, 2, 3))


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserves object silhouettes via horizontal and vertical spatial gradients."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))
