# EEGEYES

**Problem:** Existing EEG-to-image models rely on 64-channel hospital caps, average 40–80 repeated trials per image, and fail when moving from seen photos to mental imagery or affordable headsets.

**Solution:** EEGEYES trains a lightweight brain-to-image pipeline designed to work from **1 single trial** and **8 occipital sensors**, separating **spatial layout** (shape/color) from **object semantics** (`CLIP`) before Diffusion reconstruction.

### How It Works
1. **Layout Prior (`scripts/train/train_pixel_prior.py`):** Predicts a `64×64` color and shape layout from 1 second of EEG using MSE, L1, SSIM, and edge losses.
2. **Semantic Alignment (`scripts/train/train_clip_v3.py`):** Maps single-trial and 8-channel EEG into `512-D` `CLIP` space using multi-scale temporal convolutions, channel attention, and clean-to-noisy consistency.
3. **Image Generation ([notebooks/EEGEYES_Colab.ipynb](notebooks/EEGEYES_Colab.ipynb)):** Translates the EEG-predicted `CLIP` vector into text-aligned conditioning and refines the `64×64` layout with `SDXL-Turbo`.

---

## Verified Benchmarks (`THINGS-EEG2`, Subject `01`, 200 Unseen Categories)
*(Random guessing across 200 unseen categories = `0.5%` Top-1 / `2.5%` Top-5)*

| Method | Channels | 1-Look Top-1 | 80-Look Top-1 | 80-Look Top-5 | 80-Look Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Chance** | — | `0.5%` | `0.5%` | `2.5%` | `5.0%` |
| **NICE** *(Literature Baseline)* | 17 | — | `19.3%` | `49.3%` | — |
| **ATM-S** *([arXiv:2403.07721](https://arxiv.org/abs/2403.07721))* | 17 | — | `28.6%` | `58.5%` | — |
| **EEGEYES v1** *(ConvNet, `legacy/`)* | 17 | — | `26.0%` | `64.0%` | `79.0%` |
| **EEGEYES v2** *(Transformer + Conv, `legacy/`)* | 17 | `4.0%` | `30.5%` | `65.5%` | `79.5%` |
| **EEGEYES v3 (8ch)** *(`O1, Oz, O2, PO7, PO3, POz, PO4, PO8`, val-selected)* | **8** | **`7.5%`** *(5.9% mean)* | **`22.0%`** | **`51.5%`** | **`71.0%`** |
| **EEGEYES v3 (17ch)** *(`scripts/train/train_clip_v3.py`, val-selected)* | **17** | **`5.0%`** *(6.7% mean)* | **`28.5%`** | **`59.5%`** | **`77.5%`** |
| **Multi-Subject v3 (Within-Subject, 10-subj mean)** *(`train_multisubject_v3.py`)* | **17** | **`7.6%`** *(mean)* | **`23.3%`** | **`57.1%`** | **`72.5%`** |
| **Multi-Subject v3 (LOSO, unseen `sub-01`)** *(`train_multisubject_v3.py`)* | **17** | **`3.5%`** *(3.5% mean)* | **`7.0%`** *(9.0% @20)* | **`35.0%`** | **`47.0%`** |

> *Protocol note: `EEGEYES v3` trains on `1,454` concepts, selects checkpoints strictly on a `200`-concept disjoint validation split, and evaluates the `200` official `THINGS-EEG2` test concepts only once at the end.*

### Stage A Layout Prior & Mental Imagery
- **Low-Level `64×64` Layout Prior (`scripts/train/train_pixel_prior.py`, MSE + L1 + SSIM + Edge):**
  **`0.314`** mean pixel correlation (`SSIM = 0.330`) on 80-look; **`0.256`** (`SSIM = 0.318`) on 1-look.
- **Mental Imagery (`scripts/train/train_imagination.py`, `ThoughtViz` 14-ch Emotiv EPOC):**
  **`73.7%`** Top-1 (`82.8%` Top-3) across 10 imagined object classes directly in `512-D CLIP` space.
- **Google Colab `EEG → Image` Pipeline:** [notebooks/EEGEYES_Colab.ipynb](notebooks/EEGEYES_Colab.ipynb) combines the `64×64` layout prior + `EEGEYES v3` + a zero-shot `CLIP Image → Text` bridge with `SDXL-Turbo`.

### End-to-End `EEG → Image` Reconstruction (`SDXL-Turbo` on Unseen Categories)
![EEG to Image Reconstruction](results/06_colab_eeg_to_image.jpg)

![Zero-Shot Retrieval Curve](results/03_zeroshot_retrieval_curve.png)
![Blurry Layout Prior](results/05_blurry_prior_samples.png)

---

## Project Structure

```text
EEGEYES/
├── eeg_eyes/                   # Reusable models (EEGEncoderV3, EEGPixelDecoder, ImageryBridgeModel) & losses
├── scripts/
│   ├── data/                   # download_thingseeg.py, explore_thingseeg.py, extract_clip.py
│   ├── train/                  # train_clip_v3.py, train_multisubject_v3.py, train_pixel_prior.py, train_imagination.py
│   └── eval/                   # visualize_predictions.py
├── legacy/                     # Early v1/v2 baselines kept for reference
├── notebooks/                  # EEGEYES_Colab.ipynb (end-to-end Colab T4 Diffusion demo)
└── results/                    # Saved plots & benchmark figures
```

---

## Quickstart

```bash
# 1. Create Python 3.11 environment with CUDA PyTorch
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe open_clip_torch numpy scipy matplotlib scikit-learn requests tqdm pillow

# 2. Download THINGS-EEG2 Subject 01 + extract CLIP embeddings
.venv/Scripts/python.exe scripts/data/download_thingseeg.py
.venv/Scripts/python.exe scripts/data/extract_clip.py

# 3. Train EEGEYES v3 (1-rep + 80-rep) and Stage A Layout Prior
.venv/Scripts/python.exe scripts/train/train_clip_v3.py
.venv/Scripts/python.exe scripts/train/train_pixel_prior.py
```
