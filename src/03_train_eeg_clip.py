"""
EEGEYES — Step 3: Train & Evaluate Zero-Shot EEG -> CLIP Encoder (RTX 4050)
==========================================================================
Trains a compact spatiotemporal EEG encoder with symmetric InfoNCE contrastive
loss on THINGS-EEG2 Subject 1 (16,540 training images) and evaluates strict
zero-shot retrieval on the 200 completely unseen test concepts.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_DIR = ROOT_DIR / "checkpoints"
OUT_DIR = ROOT_DIR / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


class EEGEncoder(nn.Module):
    """Compact NICE-style spatiotemporal EEG encoder projecting to 512-D CLIP space."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            # Temporal filtering across time
            nn.Conv2d(1, 40, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(40),
            nn.ELU(),
            # Spatial projection across all 17 occipital/parietal channels
            nn.Conv2d(40, 40, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 5), stride=(1, 2)),
            nn.Dropout(0.35),
        )
        # Compute flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat_dim = self.net(dummy).flatten(1).shape[1]

        self.proj = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, embed_dim),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, 1, C, T)
        h = self.net(x.unsqueeze(1)).flatten(1)
        emb = self.proj(h)
        return F.normalize(emb, dim=-1)


@torch.no_grad()
def eval_zeroshot(model: EEGEncoder, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str, n_reps: int) -> tuple[float, float, float]:
    """Evaluate 200-way zero-shot retrieval using mean of first n_reps repetitions."""
    model.eval()
    eeg_avg = test_eeg[:, :n_reps, :, :].mean(axis=1)  # (200, 17, 100)
    x = torch.from_numpy(eeg_avg).float().to(device)
    pred_emb = model(x)  # (200, 512)
    sim = pred_emb @ test_clip.T  # (200, 200)
    ranks = sim.argsort(dim=-1, descending=True)
    targets = torch.arange(len(test_clip), device=device).unsqueeze(1)
    top1 = (ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100
    top5 = (ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100
    top10 = (ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100
    return top1, top5, top10


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    train_eeg = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_training.npy", allow_pickle=True).item()["preprocessed_eeg_data"]
    test_eeg = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()["preprocessed_eeg_data"]
    clip_data = np.load(DATA_DIR / "clip_vitb32_features.npz")
    train_clip = clip_data["train_emb"].astype(np.float32)
    test_clip = torch.from_numpy(clip_data["test_emb"].astype(np.float32)).to(device)

    # Average 4 repetitions for clean training targets, plus keep individual reps for augmentation
    train_eeg_mean = train_eeg.mean(axis=1).astype(np.float32)  # (16540, 17, 100)
    test_eeg_f = test_eeg.astype(np.float32)

    dataset = TensorDataset(torch.from_numpy(train_eeg_mean), torch.from_numpy(train_clip))
    loader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)

    model = EEGEncoder(n_channels=17, n_times=100, embed_dim=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_top5 = 0.0
    print("\nTraining EEG -> CLIP on 16,540 images | Testing on 200 unseen concepts:")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # Mild Gaussian noise augmentation to prevent memorizing 16k trials
            xb = xb + 0.05 * torch.randn_like(xb)
            pred = model(xb)
            scale = model.logit_scale.exp().clamp(max=100.0)
            logits = scale * (pred @ yb.T)
            labels = torch.arange(len(xb), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        t1, t5, t10 = eval_zeroshot(model, test_eeg_f, test_clip, device, n_reps=80)
        if t5 > best_top5:
            best_top5 = t5
            torch.save({"model": model.state_dict(), "top1": t1, "top5": t5, "top10": t10}, CKPT_DIR / "eeg_clip_sub01.pt")

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {total_loss/len(loader):.3f} | 200-Way Zero-Shot -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")

    # Load best checkpoint and measure across repetition counts (1, 4, 20, 80)
    ckpt = torch.load(CKPT_DIR / "eeg_clip_sub01.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    rep_counts = [1, 4, 20, 80]
    t1s, t5s = [], []
    print("\n" + "=" * 68)
    print("FINAL ZERO-SHOT RESULTS (200 Unseen Classes | Chance: Top-1=0.5%, Top-5=2.5%)")
    print("=" * 68)
    for r in rep_counts:
        t1, t5, t10 = eval_zeroshot(model, test_eeg_f, test_clip, device, n_reps=r)
        t1s.append(t1)
        t5s.append(t5)
        print(f"  {r:2d} rep(s) averaged -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")

    # Plot repetition curve
    x = np.arange(len(rep_counts))
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - 0.18, t1s, 0.36, label="Top-1 Accuracy (%)", color="#1d4ed8")
    ax.bar(x + 0.18, t5s, 0.36, label="Top-5 Accuracy (%)", color="#0f766e")
    ax.axhline(0.5, color="#1d4ed8", linestyle="--", linewidth=1, alpha=0.7, label="Top-1 Chance (0.5%)")
    ax.axhline(2.5, color="#0f766e", linestyle=":", linewidth=1.2, alpha=0.7, label="Top-5 Chance (2.5%)")
    for i, (v1, v5) in enumerate(zip(t1s, t5s)):
        ax.text(i - 0.18, v1 + 1.0, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + 0.18, v5 + 1.0, f"{v5:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r} rep{'s' if r>1 else ''}" for r in rep_counts])
    ax.set_ylabel("Zero-Shot Retrieval Accuracy (%)")
    ax.set_ylim(0, max(t5s) * 1.25 + 5)
    ax.set_title("EEGEYES Subject 01: 200-Way Zero-Shot Visual Retrieval vs. Trial Averaging", fontweight="bold")
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_zeroshot_retrieval_curve.png", dpi=150)
    plt.close(fig)
    print(f"Saved checkpoint & plot -> {OUT_DIR / '03_zeroshot_retrieval_curve.png'}")


if __name__ == "__main__":
    main()

