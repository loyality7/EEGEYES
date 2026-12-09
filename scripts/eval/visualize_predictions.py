"""
EEGEYES — Step 4: Visual Showcase of Zero-Shot Brain-to-Image Retrieval
=======================================================================
Picks 5 examples from the 200 unseen test concepts (including Top-1 hits)
and plots:
  - What the person actually saw (Ground Truth Image)
  - Their 1-second Oz visual cortex EEG wave
  - Top-5 predicted images retrieved purely from their brain waves
"""

import importlib.util
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_PATH = ROOT_DIR / "checkpoints" / "eeg_clip_sub01.pt"
OUT_PATH = ROOT_DIR / "results" / "04_top5_retrieval_examples.png"


def load_encoder():
    spec = importlib.util.spec_from_file_location("train_mod", ROOT_DIR / "legacy" / "03_train_eeg_clip_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EEGEncoder


def clean_name(concept: str) -> str:
    return concept.split("_", 1)[1].replace("_", " ")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()
    test_dict = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()
    test_eeg = test_dict["preprocessed_eeg_data"].mean(axis=1).astype(np.float32)  # (200, 17, 100)
    times_ms = test_dict["times"] * 1000.0
    oz_idx = test_dict["ch_names"].index("Oz")

    test_clip = torch.from_numpy(np.load(DATA_DIR / "clip_vitb32_features.npz")["test_emb"].astype(np.float32)).to(device)

    EEGEncoder = load_encoder()
    model = EEGEncoder(n_channels=17, n_times=100, embed_dim=512).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with torch.no_grad():
        pred_emb = model(torch.from_numpy(test_eeg).to(device))
        sim = (pred_emb @ test_clip.T).cpu().numpy()  # (200, 200)

    # Pick 5 diverse Top-1 hits to showcase
    top1_hits = [i for i in range(200) if int(np.argmax(sim[i])) == i]
    chosen = top1_hits[:5] if len(top1_hits) >= 5 else list(range(5))
    print(f"Total Top-1 exact hits out of 200 unseen classes: {len(top1_hits)} ({len(top1_hits)/2:.1f}%)")

    fig, axes = plt.subplots(len(chosen), 7, figsize=(15, 2.5 * len(chosen)))
    col_titles = ["Seen by Human", "Oz Brain Wave", "Guess #1", "Guess #2", "Guess #3", "Guess #4", "Guess #5"]

    for row, idx in enumerate(chosen):
        ranks = np.argsort(sim[idx])[::-1][:5]

        # Col 0: Ground truth image
        ax = axes[row, 0]
        c_true = meta["test_img_concepts"][idx]
        f_true = meta["test_img_files"][idx]
        ax.imshow(Image.open(DATA_DIR / "test_images" / c_true / f_true))
        ax.set_xlabel(clean_name(c_true), fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

        # Col 1: Oz EEG waveform
        ax = axes[row, 1]
        ax.plot(times_ms, test_eeg[idx, oz_idx], color="#1d4ed8", linewidth=1.3)
        ax.axvline(0, color="#18181b", linestyle="--", linewidth=0.8)
        ax.set_xticks([-200, 0, 400, 800])
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

        # Col 2..6: Top-5 retrieved images
        for k, r_idx in enumerate(ranks):
            ax = axes[row, 2 + k]
            c_pred = meta["test_img_concepts"][r_idx]
            f_pred = meta["test_img_files"][r_idx]
            ax.imshow(Image.open(DATA_DIR / "test_images" / c_pred / f_pred))
            is_match = (r_idx == idx)
            ax.set_xlabel(clean_name(c_pred), fontsize=8.5, color="#15803d" if is_match else "#52525b", fontweight="bold" if is_match else "normal")
            for spine in ax.spines.values():
                spine.set_edgecolor("#15803d" if is_match else "#e4e4e7")
                spine.set_linewidth(2.5 if is_match else 1.0)
            ax.set_xticks([]); ax.set_yticks([])

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold", pad=8)

    fig.suptitle(
        "EEGEYES Zero-Shot Retrieval: 1-Second Brain Wave -> Top-5 Predicted Unseen Images (200 Choices)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved visual retrieval showcase -> {OUT_PATH}")


if __name__ == "__main__":
    main()
