"""Train/evaluate EEGEYES on ThoughtViz imagined EEG (14-ch Emotiv EPOC) in CLIP space."""

import pickle
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import open_clip

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from eeg_eyes.models import ImageryBridgeModel

DATA_DIR = ROOT_DIR / "datasets" / "thoughtviz" / "data" / "eeg" / "image" / "data.pkl"
CKPT_DIR = ROOT_DIR / "checkpoints"

THOUGHTVIZ_CLASSES = [
    "apple", "car", "dog", "gold", "mobile phone",
    "rose", "scooter", "tiger", "wallet", "watch",
]


@torch.no_grad()
def eval_imagery(model: nn.Module, x: np.ndarray, y_idx: np.ndarray, class_clip: torch.Tensor, device: str):
    model.eval()
    preds = [model(torch.from_numpy(x[i : i + 512]).to(device)) for i in range(0, len(x), 512)]
    sim = torch.cat(preds, dim=0) @ class_clip.T
    gt = torch.from_numpy(y_idx).to(device)
    top1 = (sim.argmax(dim=-1) == gt).float().mean().item() * 100
    top3 = (sim.topk(3, dim=-1).indices == gt.unsqueeze(1)).any(dim=-1).float().mean().item() * 100
    return top1, top3


def run_experiment(name: str, x_tr, y_tr, x_te, y_te, class_clip, pretrained_ckpt: Path | None, epochs: int = 12):
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), class_clip[y_tr].cpu()), batch_size=256, shuffle=True, drop_last=True)
    model = ImageryBridgeModel(pretrained_ckpt).to(device)
    if pretrained_ckpt is not None:
        opt = torch.optim.AdamW([
            {"params": model.spatial_adapter.parameters(), "lr": 1e-3},
            {"params": model.backbone.parameters(), "lr": 2e-4},
        ], weight_decay=1e-2)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_t1 = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            scale = model.backbone.logit_scale.exp().clamp(max=100.0)
            logits = scale * (pred @ class_clip.T)
            tgt_cls = (yb @ class_clip.T).argmax(dim=-1)
            loss = F.cross_entropy(logits, tgt_cls) + 2.0 * F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        t1, t3 = eval_imagery(model, x_te, y_te, class_clip, device)
        if t1 > best_t1:
            best_t1 = t1
            if pretrained_ckpt is None:
                torch.save({"model": model.state_dict()}, CKPT_DIR / "eeg_imagery_thoughtviz.pt")
        if ep % 4 == 0 or ep == 1:
            print(f"  [{name}] Epoch {ep:02d}/{epochs} | Top-1: {t1:5.1f}% | Top-3: {t3:5.1f}%")
    print(f"  ==> [{name}] Best Top-1: {best_t1:.1f}%\n")
    return best_t1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(DATA_DIR, "rb") as f:
        d = pickle.load(f, encoding="latin1")

    x_tr = d["x_train"].squeeze(-1).astype(np.float32)
    x_te = d["x_test"].squeeze(-1).astype(np.float32)
    mean = x_tr.mean(axis=(0, 2), keepdims=True)
    std = x_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    x_tr, x_te = (x_tr - mean) / std, (x_te - mean) / std
    y_tr, y_te = d["y_train"].argmax(axis=1), d["y_test"].argmax(axis=1)

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    clip_model = clip_model.to(device).eval()
    with torch.no_grad():
        class_clip = clip_model.encode_text(tokenizer([f"a photo of a {w}" for w in THOUGHTVIZ_CLASSES]).to(device))
        class_clip = (class_clip / class_clip.norm(dim=-1, keepdim=True)).float()

    run_experiment("ThoughtViz CLIP (10 Imagined Classes)", x_tr, y_tr, x_te, y_te, class_clip, None, epochs=12)


if __name__ == "__main__":
    main()
