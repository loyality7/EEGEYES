"""
EEGEYES — Step 1: Explore & Visualize THINGS-EEG2 Subject 1
=========================================================
Inspects channels, time axis, visual cortex ERP (P100/N170) at O1/Oz/O2,
and sample stimulus images.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
OUT_DIR = ROOT_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    meta = np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()
    test_dict = np.load(DATA_DIR / "sub-01" / "preprocessed_eeg_test.npy", allow_pickle=True).item()

    eeg = test_dict["preprocessed_eeg_data"]  # (200, 80, 17, 100)
    ch_names = test_dict["ch_names"]
    times_ms = test_dict["times"] * 1000.0

    print("=" * 68)
    print("THINGS-EEG2 SUBJECT 01 — PREPROCESSED DATA SUMMARY")
    print("=" * 68)
    print(f"Test EEG shape : {eeg.shape} (200 concepts x 80 reps x 17 ch x 100 timepoints)")
    print(f"Channels (17)  : {ch_names}")
    print(f"Time window    : {times_ms[0]:.0f} ms to {times_ms[-1]:.0f} ms")

    # Grand-average ERP across all 200 images x 80 reps
    grand_erp = eeg.mean(axis=(0, 1))  # (17, 100)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for ch, color in [("O1", "#1d4ed8"), ("Oz", "#18181b"), ("O2", "#b91c1c"), ("Pz", "#71717a")]:
        if ch in ch_names:
            idx = ch_names.index(ch)
            ax.plot(times_ms, grand_erp[idx], label=ch, color=color, linewidth=1.8)

    ax.axvline(0, color="#18181b", linestyle="--", linewidth=1.2, label="Image Onset (0 ms)")
    ax.axhline(0, color="#e4e4e7", linewidth=1.0)
    ax.set_xlabel("Time relative to image onset (ms)")
    ax.set_ylabel("Amplitude (standardized)")
    ax.set_title("Subject 01 Grand-Average Visual Cortex Response (200 images x 80 reps)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_visual_erp.png", dpi=150)
    plt.close(fig)

    # Sample 4x4 grid of unseen test stimuli
    test_img_dir = DATA_DIR / "test_images"
    fig, axes = plt.subplots(3, 5, figsize=(11, 6.8))
    for i, ax in enumerate(axes.flat):
        concept = meta["test_img_concepts"][i]
        fname = meta["test_img_files"][i]
        img_path = test_img_dir / concept / fname
        if img_path.exists():
            ax.imshow(Image.open(img_path))
        clean_name = concept.split("_", 1)[1].replace("_", " ")
        ax.set_title(clean_name, fontsize=9.5)
        ax.axis("off")

    fig.suptitle("Sample Unseen Test Concepts (15 of 200 Zero-Shot Categories)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_sample_stimuli.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots to: {OUT_DIR}")


if __name__ == "__main__":
    main()

