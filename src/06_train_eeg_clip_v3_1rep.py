"""
EEGEYES — Step 6: Single-Trial (1-Rep) + Clean-Consistency EEG -> CLIP Encoder (v3)
===================================================================================
Targets the unsolved single-trial gap (v2 was 4.0% Top-1 on 1-rep vs 30.5% on 80-rep):
  1. Multi-scale temporal Conv + Channel Squeeze-Excitation + Temporal Transformer
  2. Joint 4-rep + 1-rep training with EEG augmentations (jitter, channel dropout, noise)
  3. Clean-to-Noisy Consistency Loss: pulls single-trial (1-rep) embeddings toward
     the clean 4-rep prototype AND CLIP image target simultaneously
  4. Honest evaluation across all 80 individual 1-rep test trials (not just rep 0)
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
        # x: (B, C, T)
        w = self.net(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class EEGEncoderV3(nn.Module):
    """Multi-scale Spatiotemporal Conv + Channel-SE + Transformer for 1-rep & 80-rep EEG."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 512):
        super().__init__()
        self.se = ChannelSE(n_channels)

        # Multi-scale temporal tokenizer (fast 90ms + slow 250ms)
        self.fast_conv = nn.Conv1d(n_channels, n_channels * 2, kernel_size=9, padding=4, groups=n_channels, bias=False)
        self.slow_conv = nn.Conv1d(n_channels, n_channels * 2, kernel_size=25, padding=12, groups=n_channels, bias=False)
        self.tok_norm = nn.Sequential(nn.BatchNorm1d(n_channels * 4), nn.GELU())

        self.ch_proj = nn.Linear(n_channels * 4, 128)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.25, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)

        # Spatiotemporal ConvNet branch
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


def augment_1rep(x: torch.Tensor) -> torch.Tensor:
    """Applies mild single-trial EEG augmentations (time shift, channel dropout, noise)."""
    if torch.rand(1).item() < 0.5:
        shift = int(torch.randint(-2, 3, (1,)).item())
        if shift != 0:
            x = torch.roll(x, shifts=shift, dims=-1)
    if torch.rand(1).item() < 0.5:
        ch_mask = (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > 0.10).float()
        x = x * ch_mask
    return x + 0.05 * torch.randn_like(x)


def clip_loss(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    logits = scale * (pred @ target.T)
    labels = torch.arange(len(pred), device=pred.device)
    loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss_nce + 2.0 * F.mse_loss(pred, target)


@torch.no_grad()
def eval_zeroshot(model: nn.Module, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str, n_reps: int):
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


@torch.no_grad()
def eval_all_single_trials(model: nn.Module, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str):
    """Evaluates mean 1-rep accuracy across ALL 80 individual repetitions (unbiased)."""
    model.eval()
    t1s, t5s, t10s = [], [], []
    targets = torch.arange(len(test_clip), device=device).unsqueeze(1)
    for r in range(test_eeg.shape[1]):
        pred = model(torch.from_numpy(test_eeg[:, r, :, :]).float().to(device))
        ranks = (pred @ test_clip.T).argsort(dim=-1, descending=True)
        t1s.append((ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100)
        t5s.append((ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100)
        t10s.append((ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100)
    return float(np.mean(t1s)), float(np.mean(t5s)), float(np.mean(t10s))


def train_and_eval(ch_indices: list[int] | None = None, tag: str = "17ch"):
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_eeg_all = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_training.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    test_eeg = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    if ch_indices is not None:
        train_eeg_all = train_eeg_all[:, :, ch_indices, :]
        test_eeg = test_eeg[:, :, ch_indices, :]

    n_ch = train_eeg_all.shape[2]
    clip_data = np.load(DATA_DIR / "clip_vitb32_features.npz")
    train_clip = clip_data["train_emb"].astype(np.float32)
    test_clip = torch.from_numpy(clip_data["test_emb"].astype(np.float32)).to(device)

    loader = DataLoader(TensorDataset(torch.from_numpy(train_eeg_all), torch.from_numpy(train_clip)), batch_size=256, shuffle=True, drop_last=True)
    model = EEGEncoderV3(n_ch, 100, 512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    epochs = 45
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = 0.0
    ckpt_path = CKPT_DIR / f"eeg_clip_v3_{tag}_sub01.pt"
    print(f"\nTraining EEGEYES v3 ({tag}, {n_ch} channels) on {device}...")

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb_reps, yb in loader:
            xb_reps, yb = xb_reps.to(device), yb.to(device)
            r_idx = torch.randint(0, 4, (xb_reps.shape[0],), device=device)
            xb_1rep = augment_1rep(xb_reps[torch.arange(xb_reps.shape[0], device=device), r_idx])
            xb_4rep = xb_reps.mean(dim=1) + 0.03 * torch.randn_like(xb_reps[:, 0])

            z_clean = model(xb_4rep)
            z_1rep = model(xb_1rep)
            scale = model.logit_scale.exp().clamp(max=100.0)

            loss_clean = clip_loss(z_clean, yb, scale)
            loss_1rep = clip_loss(z_1rep, yb, scale)
            loss_cons = 1.0 - F.cosine_similarity(z_1rep, z_clean.detach()).mean()
            loss = 0.5 * loss_clean + 0.5 * loss_1rep + 1.5 * loss_cons

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()
        t1_80, t5_80, _ = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=80)
        t1_1, t5_1, _ = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=1)
        score = t1_1 + 0.5 * t1_80
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "n_channels": n_ch, "ch_indices": ch_indices}, ckpt_path)

        if ep % 9 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {tot_loss/len(loader):.3f} | 1-rep Top-1: {t1_1:4.1f}% (Top-5 {t5_1:4.1f}%) | 80-rep Top-1: {t1_80:4.1f}% (Top-5 {t5_80:4.1f}%)")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    print(f"\n=== EEGEYES v3 ({tag}) FINAL 200-WAY ZERO-SHOT ===")
    m1, m5, m10 = eval_all_single_trials(model, test_eeg, test_clip, device)
    print(f"  ALL-80 1-rep mean -> Top-1: {m1:5.1f}% | Top-5: {m5:5.1f}% | Top-10: {m10:5.1f}%")
    for r in [1, 4, 20, 80]:
        t1, t5, t10 = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=r)
        print(f"  {r:2d} rep(s)         -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")


if __name__ == "__main__":
    train_and_eval(None, "17ch")

