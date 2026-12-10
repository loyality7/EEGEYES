"""Train EEGEncoderV3 on THINGS-EEG2 for single-trial (1-rep) and 80-rep zero-shot retrieval."""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from eeg_eyes.models import EEGEncoderV3
from eeg_eyes.losses import clip_loss

DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_DIR = ROOT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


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


@torch.no_grad()
def eval_zeroshot(model: EEGEncoderV3, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str, n_reps: int):
    model.eval()
    eeg_avg = test_eeg[:, :n_reps, :, :].mean(axis=1)
    pred = model(torch.from_numpy(eeg_avg).float().to(device))
    ranks = (pred @ test_clip.T).argsort(dim=-1, descending=True)
    targets = torch.arange(len(test_clip), device=device).unsqueeze(1)
    t1 = (ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100
    t5 = (ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100
    t10 = (ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100
    return t1, t5, t10


@torch.no_grad()
def eval_all_single_trials(model: EEGEncoderV3, test_eeg: np.ndarray, test_clip: torch.Tensor, device: str):
    """Evaluates mean 1-rep accuracy across all 80 individual repetitions."""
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
    train_clip_all = clip_data["train_emb"].astype(np.float32)
    test_clip = torch.from_numpy(clip_data["test_emb"].astype(np.float32)).to(device)

    # Concept-disjoint validation split (200 held-out concepts, 1,454 train concepts)
    train_concepts = np.asarray(
        np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()["train_img_concepts"]
    )
    unique_concepts = sorted(set(train_concepts.tolist()))
    rng = np.random.RandomState(42)
    perm_concepts = rng.permutation(unique_concepts)
    val_concept_set = set(perm_concepts[:200].tolist())

    val_idx = []
    seen_val = set()
    train_idx = []
    for i, c in enumerate(train_concepts):
        if c in val_concept_set:
            if c not in seen_val:
                seen_val.add(c)
                val_idx.append(i)
        else:
            train_idx.append(i)

    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)

    val_eeg = train_eeg_all[val_idx]  # (200, 4, n_ch, 100)
    val_clip = torch.from_numpy(train_clip_all[val_idx]).to(device)  # (200, 512)

    train_eeg = train_eeg_all[train_idx]
    train_clip = train_clip_all[train_idx]
    print(f"[{tag}] Train: {len(train_idx)} trials ({len(unique_concepts) - len(val_concept_set)} concepts) | Val: {len(val_idx)} concepts (untouched Test: {len(test_eeg)} concepts)")

    loader = DataLoader(TensorDataset(torch.from_numpy(train_eeg), torch.from_numpy(train_clip)), batch_size=256, shuffle=True, drop_last=True)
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

            loss = 0.5 * clip_loss(z_clean, yb, scale) + 0.5 * clip_loss(z_1rep, yb, scale) + 1.5 * (1.0 - F.cosine_similarity(z_1rep, z_clean.detach()).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()
        val_1, val_5_1, _ = eval_zeroshot(model, val_eeg, val_clip, device, n_reps=1)
        val_4, val_5_4, _ = eval_zeroshot(model, val_eeg, val_clip, device, n_reps=4)
        score = val_1 + 0.5 * val_4
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "n_channels": n_ch, "ch_indices": ch_indices}, ckpt_path)

        if ep % 9 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {tot_loss/len(loader):.3f} | Val 1-rep Top-1: {val_1:4.1f}% (Top-5 {val_5_1:4.1f}%) | Val 4-rep Top-1: {val_4:4.1f}% (Top-5 {val_5_4:4.1f}%)")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    print(f"\n=== EEGEYES v3 ({tag}) FINAL 200-WAY ZERO-SHOT (UNTOUCHED TEST, VAL-SELECTED) ===")
    m1, m5, m10 = eval_all_single_trials(model, test_eeg, test_clip, device)
    print(f"  ALL-80 1-rep mean -> Top-1: {m1:5.1f}% | Top-5: {m5:5.1f}% | Top-10: {m10:5.1f}%")
    for r in [1, 4, 20, 80]:
        t1, t5, t10 = eval_zeroshot(model, test_eeg, test_clip, device, n_reps=r)
        print(f"  {r:2d} rep(s)         -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")


if __name__ == "__main__":
    train_and_eval(None, "17ch")

