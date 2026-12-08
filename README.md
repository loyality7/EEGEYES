# EEGEYES — Zero-Shot Visual Decoding from Human Brain Signals

Independent Neuro-AI research mapping 64-channel human scalp EEG (`THINGS-EEG2`) into `CLIP` (`ViT-B-32`) vision-language space to identify unseen visual object categories from `1 second` of brain activity.

---

## Phase 1 Results (`THINGS-EEG2`, Subject `01`, RTX 4050)

Trained on `16,540` images (`1,654` concepts) with symmetric `InfoNCE` contrastive loss and evaluated **zero-shot** on **`200` completely unseen object categories**.

### 200-Way Zero-Shot Retrieval Accuracy
*(Random guessing across 200 unseen classes = `0.5%` Top-1 / `2.5%` Top-5)*

| Test Averaging | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy |
| :--- | :---: | :---: | :---: |
| **`1` rep** *(single noisy look)* | `3.5%` | `14.5%` | `22.5%` |
| **`4` reps** | `11.0%` | `35.0%` | `52.5%` |
| **`20` reps** | `19.5%` | `51.0%` | `67.0%` |
| **`80` reps** | **`26.0%`** *(52× chance)* | **`64.0%`** *(25.6× chance)* | **`79.0%`** |

![Zero-Shot Retrieval Curve](results/03_zeroshot_retrieval_curve.png)

### Visual Retrieval Showcase (Unseen Test Concepts)
![Top-5 Retrieval Examples](results/04_top5_retrieval_examples.png)

Notice the semantic clustering even in runner-up guesses: viewing an **antelope** retrieves *antelope, elephant, seagull, flamingo, crow* (all animals); viewing a **bike** retrieves *bike, unicycle, buggy, golf cart* (all wheeled vehicles).

### Visual Cortex ERP (`O1 / Oz / O2`)
![Visual Cortex ERP](results/01_visual_erp.png)

### Low-Level Layout Prior (`64×64` from `1s` EEG)
![Blurry Layout Prior](results/05_blurry_prior_samples.png)

- Mean pixel correlation across `200` unseen test images: **`0.280`**.

### Google Colab Diffusion Reconstruction
Open [notebooks/EEGEYES_Colab.ipynb](notebooks/EEGEYES_Colab.ipynb) in Google Colab (`T4` / `L4` GPU) to combine the `64×64` EEG layout prior + `EEG → CLIP` semantic vector with `SDXL-Turbo` (`Img2Img`) and generate full `512×512` reconstructions.

---

## Quickstart

```bash
# 1. Create Python 3.11 environment with CUDA PyTorch
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe open_clip_torch numpy scipy matplotlib scikit-learn requests tqdm pillow

# 2. Download THINGS-EEG2 Subject 1 + images (~1.65 GB)
.venv/Scripts/python.exe src/download_thingseeg.py

# 3. Explore ERP, extract CLIP embeddings, train & visualize
.venv/Scripts/python.exe src/01_explore_thingseeg.py
.venv/Scripts/python.exe src/02_extract_clip.py
.venv/Scripts/python.exe src/03_train_eeg_clip.py
.venv/Scripts/python.exe src/04_visualize_predictions.py
```
