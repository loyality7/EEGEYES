"""
EEGEYES — Step 2: Extract CLIP Image Embeddings on RTX 4050 GPU
===============================================================
Computes normalized 512-D CLIP (ViT-B-32) embeddings for:
  - 16,540 training images
  -    200 unseen zero-shot test images
Caches them in datasets/things_eeg2/clip_vitb32_features.npz.
"""

from pathlib import Path
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
OUT_PATH = DATA_DIR / "clip_vitb32_features.npz"


@torch.no_grad()
def encode_images(model, preprocess, img_paths: list[Path], device: str, batch_size: int = 128) -> np.ndarray:
    feats = []
    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i : i + batch_size]
        imgs = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in batch_paths]).to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            emb = model.encode_image(imgs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    if OUT_PATH.exists():
        print(f"CLIP features already cached at: {OUT_PATH}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()

    meta = np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()

    train_paths = [
        DATA_DIR / "training_images" / c / f
        for c, f in zip(meta["train_img_concepts"], meta["train_img_files"])
    ]
    test_paths = [
        DATA_DIR / "test_images" / c / f
        for c, f in zip(meta["test_img_concepts"], meta["test_img_files"])
    ]

    print(f"Encoding {len(train_paths)} training images...")
    train_emb = encode_images(model, preprocess, train_paths, device)
    print(f"Encoding {len(test_paths)} test images...")
    test_emb = encode_images(model, preprocess, test_paths, device)

    np.savez_compressed(OUT_PATH, train_emb=train_emb, test_emb=test_emb)
    print(f"Saved CLIP embeddings -> {OUT_PATH} | train={train_emb.shape}, test={test_emb.shape}")


if __name__ == "__main__":
    main()

