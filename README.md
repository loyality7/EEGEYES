# EEGEYES — Zero-Shot Visual Decoding & EEG-to-Image Reconstruction

Independent Neuro-AI research mapping 64-channel human scalp EEG (`THINGS-EEG2`) into `CLIP` (`ViT-B-32`) vision-language space and `64×64` spatial layout priors for zero-shot object retrieval and Diffusion-guided image reconstruction.

---

## Literature Benchmark (`THINGS-EEG2`, Subject `01`, 200-Way Zero-Shot)
*(Random guessing across 200 unseen categories = `0.5%` Top-1 / `2.5%` Top-5)*

| Method | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy |
| :--- | :---: | :---: | :---: |
| **Random Chance** | `0.5%` | `2.5%` | `5.0%` |
| **NICE** *(Literature Baseline)* | `19.3%` | `49.3%` | — |
| **ATM-S** *([arXiv:2403.07721](https://arxiv.org/abs/2403.07721))* | `28.6%` | `58.5%` | — |
| **EEGEYES v1** *(ConvNet, `src/03_train_eeg_clip.py`)* | `26.0%` | `64.0%` | `79.0%` |
| **EEGEYES v2** *(Transformer + Conv + InfoNCE+MSE, `src/03b_train_eeg_clip_v2.py`)* | **`30.5%`** | **`65.5%`** | **`79.5%`** |

### Single-Look vs. Trial-Averaging (`EEGEYES v2` Honest Breakdown)
| Test Averaging | Top-1 | Top-5 | Top-10 |
| :--- | :---: | :---: | :---: |
| **`1` rep** *(single noisy look)* | `4.0%` | `19.5%` | `27.5%` |
| **`4` reps** | `16.5%` | `41.5%` | `54.5%` |
| **`20` reps** | `21.0%` | `55.0%` | `72.5%` |
| **`80` reps** | **`30.5%`** | **`65.5%`** | **`79.5%`** |

![Zero-Shot Retrieval Curve](results/03_zeroshot_retrieval_curve.png)

### Visual Retrieval & Low-Level Layout Prior
![Top-5 Retrieval Examples](results/04_top5_retrieval_examples.png)
![Blurry Layout Prior](results/05_blurry_prior_samples.png)

- **Low-Level `64×64` Layout Prior (`src/05_train_eeg_pixel_prior.py`):** **`0.280`** mean pixel correlation across `200` unseen images (up to `r = 0.84`).
- **Google Colab `EEG → Image` Pipeline:** Open [notebooks/EEGEYES_Colab.ipynb](https://colab.research.google.com/github/loyality7/EEGEYES/blob/main/notebooks/EEGEYES_Colab.ipynb) on a `T4` / `L4` GPU to combine the `64×64` layout prior + `EEGEYES v2` CLIP prediction with `SDXL-Turbo` (`Img2Img`).

---

## Quickstart

```bash
# 1. Create Python 3.11 environment with CUDA PyTorch
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe open_clip_torch numpy scipy matplotlib scikit-learn requests tqdm pillow

# 2. Download THINGS-EEG2 Subject 1 + images (~1.65 GB)
.venv/Scripts/python.exe src/download_thingseeg.py

# 3. Explore ERP, extract CLIP embeddings, train v2 & layout prior
.venv/Scripts/python.exe src/01_explore_thingseeg.py
.venv/Scripts/python.exe src/02_extract_clip.py
.venv/Scripts/python.exe src/03b_train_eeg_clip_v2.py
.venv/Scripts/python.exe src/05_train_eeg_pixel_prior.py
```
