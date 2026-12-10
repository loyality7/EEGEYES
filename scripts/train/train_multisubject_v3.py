"""Train MultiSubjectEEGEncoderV3 across THINGS-EEG2 Subjects 01-10 (Within-Subject & LOSO)."""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from eeg_eyes.models import MultiSubjectEEGEncoderV3
from eeg_eyes.losses import clip_loss
from scripts.train.train_clip_v3 import augment_1rep

DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
CKPT_DIR = ROOT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class MultiSubjectEEGDataset(Dataset):
    """Memory-efficient dataset holding float16 EEG across multiple subjects."""

    def __init__(self, eeg_list: list[np.ndarray], clip_emb: np.ndarray, subj_indices: list[int]):
        self.eeg_list = eeg_list  # each (N_tr, 4, C, T) float16
        self.clip_emb = clip_emb  # (N_tr, 512) float32
        self.subj_indices = subj_indices
        self.n_trials = eeg_list[0].shape[0]

    def __len__(self) -> int:
        return len(self.eeg_list) * self.n_trials

    def __getitem__(self, idx: int):
        s_pos = idx // self.n_trials
        t_pos = idx % self.n_trials
        return self.eeg_list[s_pos][t_pos], self.clip_emb[t_pos], self.subj_indices[s_pos]


def get_concept_split():
    """Returns deterministic (train_idx, val_idx) splitting 1,654 concepts into 1,454 train / 200 val."""
    train_concepts = np.asarray(
        np.load(DATA_DIR / "image_metadata.npy", allow_pickle=True).item()["train_img_concepts"]
    )
    unique_concepts = sorted(set(train_concepts.tolist()))
    rng = np.random.RandomState(42)
    perm_concepts = rng.permutation(unique_concepts)
    val_concept_set = set(perm_concepts[:200].tolist())

    val_idx, train_idx, seen_val = [], [], set()
    for i, c in enumerate(train_concepts):
        if c in val_concept_set:
            if c not in seen_val:
                seen_val.add(c)
                val_idx.append(i)
        else:
            train_idx.append(i)
    return np.asarray(train_idx), np.asarray(val_idx)


@torch.no_grad()
def eval_subject(
    model: MultiSubjectEEGEncoderV3,
    eeg: np.ndarray,
    clip_emb: torch.Tensor,
    device: str,
    n_reps: int,
    subj_id: int | None,
) -> tuple[float, float, float]:
    model.eval()
    eeg_avg = torch.from_numpy(eeg[:, :n_reps, :, :].mean(axis=1)).float().to(device)
    s_tensor = None if subj_id is None else torch.full((len(eeg_avg),), subj_id, dtype=torch.long, device=device)
    pred = model(eeg_avg, s_tensor)
    ranks = (pred @ clip_emb.T).argsort(dim=-1, descending=True)
    targets = torch.arange(len(clip_emb), device=device).unsqueeze(1)
    t1 = (ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100
    t5 = (ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100
    t10 = (ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100
    return t1, t5, t10


@torch.no_grad()
def eval_all_single_trials(
    model: MultiSubjectEEGEncoderV3,
    eeg: np.ndarray,
    clip_emb: torch.Tensor,
    device: str,
    subj_id: int | None,
) -> tuple[float, float, float]:
    model.eval()
    t1s, t5s, t10s = [], [], []
    s_tensor = None if subj_id is None else torch.full((len(eeg),), subj_id, dtype=torch.long, device=device)
    for r in range(eeg.shape[1]):
        xb = torch.from_numpy(eeg[:, r, :, :]).float().to(device)
        pred = model(xb, s_tensor)
        ranks = (pred @ clip_emb.T).argsort(dim=-1, descending=True)
        targets = torch.arange(len(clip_emb), device=device).unsqueeze(1)
        t1s.append((ranks[:, :1] == targets).any(dim=1).float().mean().item() * 100)
        t5s.append((ranks[:, :5] == targets).any(dim=1).float().mean().item() * 100)
        t10s.append((ranks[:, :10] == targets).any(dim=1).float().mean().item() * 100)
    return float(np.mean(t1s)), float(np.mean(t5s)), float(np.mean(t10s))


def load_subject_split(subj_num: int, train_idx: np.ndarray, val_idx: np.ndarray):
    sub_dir = DATA_DIR / f"sub-{subj_num:02d}"
    tr_all = np.load(sub_dir / "preprocessed_eeg_training.npy", allow_pickle=True).item()["preprocessed_eeg_data"]
    tr_eeg = tr_all[train_idx].astype(np.float16)
    va_eeg = tr_all[val_idx].astype(np.float32)
    te_eeg = np.load(sub_dir / "preprocessed_eeg_test.npy", allow_pickle=True).item()["preprocessed_eeg_data"].astype(np.float32)
    return tr_eeg, va_eeg, te_eeg


def run_training(mode: str, holdout: int = 1, epochs: int = 25, batch_size: int = 512):
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_idx, val_idx = get_concept_split()
    clip_data = np.load(DATA_DIR / "clip_vitb32_features.npz")
    train_clip = clip_data["train_emb"][train_idx].astype(np.float32)
    val_clip = torch.from_numpy(clip_data["train_emb"][val_idx].astype(np.float32)).to(device)
    test_clip = torch.from_numpy(clip_data["test_emb"].astype(np.float32)).to(device)

    all_subjects = list(range(1, 11))
    train_subjects = all_subjects if mode == "within" else [s for s in all_subjects if s != holdout]
    subj_to_id = {s: i for i, s in enumerate(train_subjects)}

    print(f"Loading subjects {train_subjects} (mode={mode}, holdout={holdout if mode == 'loso' else 'none'})...")
    tr_eegs, va_eegs, te_eegs = [], {}, {}
    for s in train_subjects:
        tr_e, va_e, te_e = load_subject_split(s, train_idx, val_idx)
        tr_eegs.append(tr_e)
        va_eegs[s] = va_e
        te_eegs[s] = te_e

    if mode == "loso":
        _, _, holdout_test_eeg = load_subject_split(holdout, train_idx, val_idx)

    ds = MultiSubjectEEGDataset(tr_eegs, train_clip, [subj_to_id[s] for s in train_subjects])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    model = MultiSubjectEEGEncoderV3(n_subjects=len(train_subjects), n_channels=17, n_times=100, embed_dim=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_name = f"clip_v3_multisubject_{mode}" + (f"_holdout{holdout:02d}" if mode == "loso" else "") + ".pt"
    ckpt_path = CKPT_DIR / ckpt_name
    best_score = -1.0

    print(f"\nTraining MultiSubjectEEGEncoderV3 ({mode}, {len(train_subjects)} train subjects, {len(ds)} trials/epoch) on {device}...")
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb, sb in loader:
            xb = xb.float().to(device)
            yb = yb.to(device)
            sb = sb.to(device)

            perm = torch.rand(xb.size(0), 4, device=device).argsort(dim=1)
            k = int(torch.randint(1, 5, (1,)).item())
            xb_krep = torch.gather(xb, 1, perm[:, :k, None, None].expand(-1, k, 17, 100)).mean(dim=1)
            xb_1rep = augment_1rep(xb[torch.arange(xb.size(0), device=device), perm[:, 0]])

            use_canonical = torch.rand(1).item() < 0.15
            s_arg = None if use_canonical else sb
            z_clean = model(xb_krep, s_arg)
            z_1rep = model(xb_1rep, s_arg)
            scale = model.logit_scale.exp().clamp(max=100.0)

            loss = (
                0.5 * clip_loss(z_clean, yb, scale)
                + 0.5 * clip_loss(z_1rep, yb, scale)
                + 1.5 * (1.0 - F.cosine_similarity(z_1rep, z_clean.detach()).mean())
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()

        # Strict validation on 200 held-out val concepts (zero test-set access)
        val_1_list, val_4_list = [], []
        for s in train_subjects:
            eval_sid = None if mode == "loso" else subj_to_id[s]
            v1, _, _ = eval_subject(model, va_eegs[s], val_clip, device, n_reps=1, subj_id=eval_sid)
            v4, _, _ = eval_subject(model, va_eegs[s], val_clip, device, n_reps=4, subj_id=eval_sid)
            val_1_list.append(v1)
            val_4_list.append(v4)
        mean_v1, mean_v4 = float(np.mean(val_1_list)), float(np.mean(val_4_list))
        score = mean_v1 + 0.5 * mean_v4
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "train_subjects": train_subjects, "mode": mode, "holdout": holdout}, ckpt_path)

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/{epochs} | Loss: {tot_loss/len(loader):.3f} | Mean Val 1-rep: {mean_v1:4.1f}% | Mean Val 4-rep: {mean_v4:4.1f}%")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])

    if mode == "within":
        print("\n=== WITHIN-SUBJECT 200-WAY ZERO-SHOT (UNTOUCHED TEST, VAL-SELECTED) ===")
        all_1m, all_80_t1, all_80_t5, all_80_t10 = [], [], [], []
        for s in train_subjects:
            sid = subj_to_id[s]
            m1, _, _ = eval_all_single_trials(model, te_eegs[s], test_clip, device, subj_id=sid)
            t1_80, t5_80, t10_80 = eval_subject(model, te_eegs[s], test_clip, device, n_reps=80, subj_id=sid)
            all_1m.append(m1)
            all_80_t1.append(t1_80)
            all_80_t5.append(t5_80)
            all_80_t10.append(t10_80)
            print(f"  sub-{s:02d} -> 1-rep mean: {m1:5.1f}% | 80-rep Top-1: {t1_80:5.1f}% | Top-5: {t5_80:5.1f}% | Top-10: {t10_80:5.1f}%")
        print(
            f"  MEAN (10 subjects) -> 1-rep mean: {np.mean(all_1m):5.1f}% | "
            f"80-rep Top-1: {np.mean(all_80_t1):5.1f}% | Top-5: {np.mean(all_80_t5):5.1f}% | Top-10: {np.mean(all_80_t10):5.1f}%"
        )
    else:
        print(f"\n=== LEAVE-ONE-SUBJECT-OUT (UNSEEN sub-{holdout:02d}, UNTOUCHED TEST, VAL-SELECTED) ===")
        m1, m5, m10 = eval_all_single_trials(model, holdout_test_eeg, test_clip, device, subj_id=None)
        print(f"  ALL-80 1-rep mean -> Top-1: {m1:5.1f}% | Top-5: {m5:5.1f}% | Top-10: {m10:5.1f}%")
        for r in [1, 4, 20, 80]:
            t1, t5, t10 = eval_subject(model, holdout_test_eeg, test_clip, device, n_reps=r, subj_id=None)
            print(f"  {r:2d} rep(s)         -> Top-1: {t1:5.1f}% | Top-5: {t5:5.1f}% | Top-10: {t10:5.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Multi-Subject & LOSO training for EEGEYES v3.")
    parser.add_argument("--mode", choices=["within", "loso", "both"], default="both")
    parser.add_argument("--holdout", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    if args.mode in ("within", "both"):
        run_training("within", holdout=args.holdout, epochs=args.epochs, batch_size=args.batch_size)
    if args.mode in ("loso", "both"):
        run_training("loso", holdout=args.holdout, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

