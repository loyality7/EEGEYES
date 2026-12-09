# EEGEYES — Turning Brainwaves Into Images

> **In plain English:** You wear an EEG headset, look at (or imagine) an object for 1 second, and **EEGEYES** turns your brainwaves back into a picture on screen — without needing a hospital MRI machine, 64 lab wires, or staring at the same image 80 times.

### How It Works (3 Simple Steps)
1. **Rough Shape & Color Sketch (`Stage A`):** Reads early brainwaves to draw a blurry layout of colors and shapes (`scripts/train/train_pixel_prior.py`).
2. **Object Meaning (`Stage B`):** Decodes *what* the object is into `CLIP` space — even from **just 1 look** or **only 8 back-of-head sensors** (`scripts/train/train_clip_v3.py`).
3. **Final Image (`Diffusion`):** Combines the blurry sketch + decoded meaning inside `SDXL-Turbo` to draw the final picture ([notebooks/EEGEYES_Colab.ipynb](notebooks/EEGEYES_Colab.ipynb)).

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
| **EEGEYES v3 (8ch)** *(`O1, Oz, O2, PO7, PO3, POz, PO4, PO8`)* | **8** | **`8.5%`** *(6.5% mean)* | **`28.5%`** | **`59.0%`** | **`75.0%`** |
| **EEGEYES v3 (17ch)** *(`scripts/train/train_clip_v3.py`)* | **17** | **`8.5%`** *(7.1% mean)* | **`34.5%`** | **`67.5%`** | **`83.0%`** |

### Stage A Layout Prior & Mental Imagery
- **Low-Level `64×64` Layout Prior (`scripts/train/train_pixel_prior.py`, MSE + L1 + SSIM + Edge):**
  **`0.314`** mean pixel correlation (`SSIM = 0.330`) on 80-look; **`0.256`** (`SSIM = 0.318`) on 1-look.
- **Mental Imagery (`scripts/train/train_imagination.py`, `ThoughtViz` 14-ch Emotiv EPOC):**
  **`73.7%`** Top-1 (`82.8%` Top-3) across 10 imagined object classes directly in `512-D CLIP` space.
- **Google Colab `EEG → Image` Pipeline:** [notebooks/EEGEYES_Colab.ipynb](notebooks/EEGEYES_Colab.ipynb) combines the `64×64` layout prior + `EEGEYES v3` + a zero-shot `CLIP Image → Text` bridge with `SDXL-Turbo`.

![Zero-Shot Retrieval Curve](results/03_zeroshot_retrieval_curve.png)
![Blurry Layout Prior](results/05_blurry_prior_samples.png)

---

## Project Structure

```text
EEGEYES/
├── eeg_eyes/                   # Reusable models (EEGEncoderV3, EEGPixelDecoder, ImageryBridgeModel) & losses
├── scripts/
│   ├── data/                   # download_thingseeg.py, explore_thingseeg.py, extract_clip.py
│   ├── train/                  # train_clip_v3.py, train_pixel_prior.py, train_imagination.py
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
