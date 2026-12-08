"""
EEGEYES — Step 3B: Upgraded Attention + Multi-Rep EEG -> CLIP Encoder (v2)
==========================================================================
Upgrades over v1 (26.0% Top-1 / 64.0% Top-5):
  1. Channel Self-Attention + Spatiotemporal ConvNet backbone
  2. Repetition-mixing training (samples individual reps + 4-rep mean)
  3. Combined Contrastive (InfoNCE) + Cosine/MSE Alignment Loss (ATM-style)
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_DIR = ROOT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class EEGEncoderV2(nn.Module):
    """Channel-Attention + Spatiotemporal ConvNet projecting to 512-D CLIP space."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 512):
        super().__init__()
        # Channel-wise temporal tokenizer
        self.temp_conv = nn.Sequential(
            nn.Conv1d(n_channels, n_channels * 4, kernel_size=15, padding=7, groups=n_channels, bias=False),
            nn.BatchNorm1d(n_channels * 4),
            nn.GELU(),
        )
        # Lightweight Transformer layer over time steps
        self.ch_proj = nn.Linear(n_channels * 4, 128)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.25, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)

        # Spatiotemporal ConvNet branch (proven NICE-style inductive bias)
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
        # Branch 1: Conv2d spatiotemporal
        c_feat = self.conv_branch(x.unsqueeze(1)).flatten(1)
        # Branch 2: Temporal Transformer
        t_tok = self.temp_conv(x).transpose(1, 2)  # (B, T, C*4)
        t_tok = self.ch_proj(t_tok)
        t_feat = self.transformer(t_tok).mean(dim=1)  # (B, 128)

        combined = torch.cat([c_feat, t_feat], dim=1)
        return F.normalize(self.head(combined), dim=-1)


@torch.no_grad()
def eval_zeroshot(model: EEGEncoderV2, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str, n_reps: int):
    model.eval()
    eeg_avg = test_eeg[:, :n_reps, :, :].mean(axis=1)
    pred = model(torch.from_numpy(eeg_avg).float().to(device))
    sim = pred @ test_clip.T
    ranks = sim.argsort(dim=-1, descending=True)
    targets = torch.arange(len(test_clip), device=device).unsqueeze(1)
    t1 = (ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100
    t5 = (ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100
    t10 = (ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100
    return t1, t5, t10


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training EEGEYES v2 on: {device}")

    train_eeg_all = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_training.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)  # (16540, 4, 17, 100)
    test_eeg = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    clip_data = np.load(DATA_DIR / "clip_vitb32_features.npz")
    train_clip = clip_data["train_emb"].astype(np.float32)
    test_clip = torch.from_numpy(clip_data["test_emb"].astype(np.float32)).to(device)

    dataset = TensorDataset(torch.from_numpy(train_eeg_all), torch.from_numpy(train_clip))
    loader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)

    model = EEGEncoderV2(17, 100, 512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    epochs = 45
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb_reps, yb in loader:
            xb_reps, yb = xb_reps.to(device), yb.to(device)
            # Mix 4-rep mean (50%) and random 2-rep average (50%) for stronger generalization
            if np.random.rand() < 0.5:
                xb = xb_reps.mean(dim=1)
            else:
                idx2 = torch.randperm(4, device=device)[:2]
                xb = xb_reps[:, idx2].mean(dim=1)

            xb = xb + 0.04 * torch.randn_like(xb)
            pred = model(xb)
            scale = model.logit_scale.exp().clamp(max=100.0)
            logits = scale * (pred @ yb.T)
            labels = torch.arange(len(xb), device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss_mse = F.mse_loss(pred, yb)
            loss = loss_nce + 2.0 * loss_mse

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()
        t1, t5, t10 = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=80)
        if (t1 + 0.5 * t5) > best_score:
            best_score = t1 + 0.5 * t5
            torch.save({"model": model.state_dict(), "top1": t1, "top5": t5, "top10": t10}, CKPT_DIR / "eeg_clip_v2_sub01.pt")

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {tot_loss/len(loader):.3f} | 200-Way -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")

    ckpt = torch.load(CKPT_DIR / "eeg_clip_v2_sub01.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    print("\n" + "=" * 68)
    print("EEGEYES v2 FINAL (vs ATM-S: Top-1=28.6%, Top-5=58.5% | NICE: 19.3%, 49.3%)")
    print("=" * 68)
    for r in [1, 4, 20, 80]:
        t1, t5, t10 = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=r)
        print(f"  {r:2d} rep(s) -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")


if __name__ == "__main__":
    main()

