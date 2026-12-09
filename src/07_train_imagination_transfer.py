"""
EEGEYES — Step 7: Perception -> Mental Imagery Transfer (THINGS-EEG2 -> ThoughtViz)
===================================================================================
Tests whether pretraining on SEEN visual EEG (THINGS-EEG2) improves decoding of
IMAGINED visual EEG (ThoughtViz: 10 imagined object classes, 14-ch Emotiv EPOC):
  1. Maps ThoughtViz (14 ch, 32 steps) -> (17 ch, 100 steps) via temporal
     interpolation + learnable spatial channel adapter.
  2. Compares From-Scratch vs. THINGS-EEG2 Pretrained Transfer on:
     - All 10 imagined classes (45,390 train / 5,706 test)
     - Held-out UNSEEN imagined classes (train on 8 imagined, test zero-shot on 2)
  3. Maps imagined EEG directly into 512-D CLIP space (ready for Diffusion).
"""

import importlib.util
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import open_clip

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "thoughtviz" / "data" / "eeg" / "image" / "data.pkl"
CKPT_DIR = ROOT_DIR / "checkpoints"

THOUGHTVIZ_CLASSES = [
    "apple", "car", "dog", "gold", "mobile phone",
    "rose", "scooter", "tiger", "wallet", "watch",
]

# Load EEGEncoderV3 from Step 6
_spec = importlib.util.spec_from_file_location("m_v3", ROOT_DIR / "src" / "06_train_eeg_clip_v3_1rep.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
EEGEncoderV3 = _mod.EEGEncoderV3


class ImageryBridgeModel(nn.Module):
    """Adapts 14-ch 32-step imagined EEG into the 17-ch 100-step EEGEncoderV3 CLIP space."""

    def __init__(self, pretrained_ckpt: Path | None = None):
        super().__init__()
        self.spatial_adapter = nn.Sequential(
            nn.Conv1d(14, 17, kernel_size=1),
            nn.BatchNorm1d(17),
            nn.GELU(),
        )
        self.backbone = EEGEncoderV3(n_channels=17, n_times=100, embed_dim=512)
        if pretrained_ckpt is not None and pretrained_ckpt.exists():
            state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)["model"]
            self.backbone.load_state_dict(state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 14, 32) -> interpolate time to 100 -> adapt 14ch to 17ch
        x = F.interpolate(x, size=100, mode="linear", align_corners=False)
        x = self.spatial_adapter(x)
        return self.backbone(x)


@torch.no_grad()
def eval_imagery(model: nn.Module, x: np.ndarray, y_idx: np.ndarray, class_clip: torch.Tensor, device: str):
    model.eval()
    preds = []
    for i in range(0, len(x), 512):
        xb = torch.from_numpy(x[i : i + 512]).to(device)
        preds.append(model(xb))
    pred = torch.cat(preds, dim=0)
    sim = pred @ class_clip.T
    gt = torch.from_numpy(y_idx).to(device)
    top1 = (sim.argmax(dim=-1) == gt).float().mean().item() * 100
    top3 = (sim.topk(3, dim=-1).indices == gt.unsqueeze(1)).any(dim=-1).float().mean().item() * 100
    return top1, top3


def run_experiment(name: str, x_tr, y_tr, x_te, y_te, class_clip, pretrained_ckpt: Path | None, epochs: int = 12, unseen_classes: list[int] | None = None):
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if unseen_classes is not None:
        tr_mask = ~np.isin(y_tr, unseen_classes)
        te_mask = np.isin(y_te, unseen_classes)
        x_tr, y_tr = x_tr[tr_mask], y_tr[tr_mask]
        x_te, y_te = x_te[te_mask], y_te[te_mask]

    y_tr_emb = class_clip[y_tr].cpu()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), y_tr_emb), batch_size=256, shuffle=True, drop_last=True)

    model = ImageryBridgeModel(pretrained_ckpt).to(device)
    # Use lower LR on pretrained backbone so perception knowledge isn't overwritten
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
            # Supervised CLIP-prototype cross-entropy + MSE (handles duplicate classes in batch cleanly)
            logits = scale * (pred @ class_clip.T)
            # Map target embedding back to class index
            tgt_cls = (yb @ class_clip.T).argmax(dim=-1)
            loss = F.cross_entropy(logits, tgt_cls) + 2.0 * F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        t1, t3 = eval_imagery(model, x_te, y_te, class_clip, device)
        if t1 > best_t1:
            best_t1 = t1
            if unseen_classes is None and pretrained_ckpt is not None:
                torch.save({"model": model.state_dict()}, CKPT_DIR / "eeg_imagery_thoughtviz.pt")
        if ep % 4 == 0 or ep == 1:
            print(f"  [{name}] Epoch {ep:02d}/{epochs} | Top-1: {t1:5.1f}% | Top-3: {t3:5.1f}%")
    print(f"  ==> [{name}] Best Top-1: {best_t1:.1f}%\n")
    return best_t1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading ThoughtViz imagined EEG on {device}...")
    with open(DATA_DIR, "rb") as f:
        d = pickle.load(f, encoding="latin1")

    x_tr = d["x_train"].squeeze(-1).astype(np.float32)  # (45390, 14, 32)
    x_te = d["x_test"].squeeze(-1).astype(np.float32)   # (5706, 14, 32)
    # Channel-wise z-score standardization (matching THINGS-EEG2 scale)
    mean = x_tr.mean(axis=(0, 2), keepdims=True)
    std = x_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    y_tr = d["y_train"].argmax(axis=1)
    y_te = d["y_test"].argmax(axis=1)

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    clip_model = clip_model.to(device).eval()
    with torch.no_grad():
        toks = tokenizer([f"a photo of a {w}" for w in THOUGHTVIZ_CLASSES]).to(device)
        class_clip = clip_model.encode_text(toks)
        class_clip = (class_clip / class_clip.norm(dim=-1, keepdim=True)).float()

    ckpt = CKPT_DIR / "eeg_clip_v3_17ch_sub01.pt"
    print("=== Experiment 1: 10 Imagined Classes (Chance = 10.0%) ===")
    s_10 = run_experiment("From Scratch", x_tr, y_tr, x_te, y_te, class_clip, None, epochs=12)
    t_10 = run_experiment("THINGS-EEG2 Transfer", x_tr, y_tr, x_te, y_te, class_clip, ckpt, epochs=12)

    print("=== Experiment 2: Zero-Shot Unseen Imagined Classes (Train 8, Test 2: rose & watch) ===")
    s_zs = run_experiment("From Scratch (Unseen)", x_tr, y_tr, x_te, y_te, class_clip, None, epochs=12, unseen_classes=[5, 9])
    t_zs = run_experiment("THINGS-EEG2 Transfer (Unseen)", x_tr, y_tr, x_te, y_te, class_clip, ckpt, epochs=12, unseen_classes=[5, 9])

    print("=" * 64)
    print(f"SUMMARY (ThoughtViz Imagined EEG -> CLIP):")
    print(f"  10-Class Imagination: Scratch={s_10:.1f}% vs Transfer={t_10:.1f}%")
    print(f"   2-Class Unseen Imag: Scratch={s_zs:.1f}% vs Transfer={t_zs:.1f}%")
    print("=" * 64)


if __name__ == "__main__":
    main()

