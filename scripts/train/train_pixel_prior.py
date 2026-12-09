"""Train Stage A low-level 64x64 EEG layout/color prior with SSIM + edge loss."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from eeg_eyes.models import EEGPixelDecoder
from eeg_eyes.losses import edge_loss, ssim_score

DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_DIR = ROOT_DIR / "checkpoints"
OUT_DIR = ROOT_DIR / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_resized_images(paths: list[Path], size: int = 64) -> np.ndarray:
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
    return np.transpose(np.stack(imgs, axis=0), (0, 3, 1, 2))


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training Low-Level Layout Prior on: {device}")

    meta = np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()
    train_eeg_reps = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_training.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    test_eeg_reps = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    test_eeg = test_eeg_reps.mean(axis=1)
    test_eeg_1rep = test_eeg_reps[:, 0, :, :]

    cache_imgs = DATA_DIR / "imgs_64x64.npz"
    if cache_imgs.exists():
        d = np.load(cache_imgs)
        train_imgs, test_imgs = d["train"], d["test"]
    else:
        print("Caching 64x64 resized target images...")
        train_paths = [DATA_DIR / "training_images" / c / f for c, f in zip(meta["train_img_concepts"], meta["train_img_files"])]
        test_paths = [DATA_DIR / "test_images" / c / f for c, f in zip(meta["test_img_concepts"], meta["test_img_files"])]
        train_imgs = load_resized_images(train_paths, 64)
        test_imgs = load_resized_images(test_paths, 64)
        np.savez_compressed(cache_imgs, train=train_imgs, test=test_imgs)

    loader = DataLoader(TensorDataset(torch.from_numpy(train_eeg_reps), torch.from_numpy(train_imgs)), batch_size=128, shuffle=True)
    model = EEGPixelDecoder(17, 100).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb_reps, yb in loader:
            xb_reps, yb = xb_reps.to(device), yb.to(device)
            if np.random.rand() < 0.5:
                xb = xb_reps.mean(dim=1)
            else:
                r_idx = torch.randint(0, 4, (xb_reps.shape[0],), device=device)
                xb = xb_reps[torch.arange(xb_reps.shape[0], device=device), r_idx]
            pred = model(xb)
            loss = 0.35 * F.mse_loss(pred, yb) + 0.35 * F.l1_loss(pred, yb) + 0.30 * (1.0 - ssim_score(pred, yb).mean()) + 0.15 * edge_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        scheduler.step()
        if ep % 5 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                t_pred = model(torch.from_numpy(test_eeg).to(device))
                t_tgt = torch.from_numpy(test_imgs).to(device)
                print(f"  Epoch {ep:02d}/{epochs} | Train Loss: {tot/len(loader):.4f} | Test MSE: {F.mse_loss(t_pred, t_tgt).item():.4f} | Test SSIM: {ssim_score(t_pred, t_tgt).mean().item():.3f}")

    torch.save({"model": model.state_dict()}, CKPT_DIR / "eeg_pixel_sub01.pt")

    model.eval()
    with torch.no_grad():
        t_tgt = torch.from_numpy(test_imgs).to(device)
        t_pred_t = model(torch.from_numpy(test_eeg).to(device))
        t_pred_1t = model(torch.from_numpy(test_eeg_1rep).to(device))
        ssim_80 = ssim_score(t_pred_t, t_tgt).mean().item()
        ssim_1 = ssim_score(t_pred_1t, t_tgt).mean().item()
        t_pred = t_pred_t.cpu().numpy()
        t_pred_1 = t_pred_1t.cpu().numpy()

    corrs = [np.corrcoef(t_pred[i].ravel(), test_imgs[i].ravel())[0, 1] for i in range(len(test_imgs))]
    corrs_1 = [np.corrcoef(t_pred_1[i].ravel(), test_imgs[i].ravel())[0, 1] for i in range(len(test_imgs))]
    print(f"80-rep Mean Pixel Corr: {np.nanmean(corrs):.3f} | SSIM: {ssim_80:.3f}")
    print(f" 1-rep Mean Pixel Corr: {np.nanmean(corrs_1):.3f} | SSIM: {ssim_1:.3f}")

    best_idx = np.argsort(np.nan_to_num(corrs, nan=-1))[::-1][:6]
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
    for col, idx in enumerate(best_idx):
        name = meta["test_img_concepts"][idx].split("_", 1)[1].replace("_", " ")
        axes[0, col].imshow(np.transpose(test_imgs[idx], (1, 2, 0))); axes[0, col].set_title(name, fontsize=9.5, fontweight="bold"); axes[0, col].axis("off")
        axes[1, col].imshow(np.transpose(t_pred[idx], (1, 2, 0))); axes[1, col].set_title(f"r = {corrs[idx]:.2f}", fontsize=8.5, color="#1d4ed8"); axes[1, col].axis("off")
    axes[0, 0].set_ylabel("Seen (64x64)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("EEG Prior", fontsize=10, fontweight="bold")
    fig.suptitle("EEGEYES Stage A: Low-Level 64x64 Layout/Color Prior from 1s EEG", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_blurry_prior_samples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
