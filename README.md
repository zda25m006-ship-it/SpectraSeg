# SpectraSeg (WaveMedCLIPSeg)

**Spectrally Factorized Cross-Modal Attention for Shift-Robust Text-Guided Polyp Segmentation**

> **Ryali Sai Ganga Leela Krishna** and **Hitika Tiwari**
> Department of Data Science and AI, Indian Institute of Technology Madras, Zanzibar Campus
> *IEEE Signal Processing Letters (Manuscript)*

[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1.0-ee4c2c.svg)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-Frozen%20CLIP%20ViT--B%2F16-blue.svg)](https://github.com/openai/CLIP)

> **Naming note:** The manuscript introduces the model as **SpectraSeg** (earlier working name **WaveMedCLIPSeg**, which remains in the repository/PDF filename and qualitative figure headers).

---

## Highlights

- **Exact spectral nuisance isolation:** Decomposes ViT patch tokens (`14 × 14`) with an orthonormal **2D Haar Discrete Wavelet Transform (DWT)** so locally constant illumination/color-cast shifts remain isolated in the low-pass band (`LL`), while thin lesion rims and specular glare occupy the detail bands (`HL`, `LH`, `HH`).
- **6.02M trainable parameters:** Adapts a strictly frozen **OpenAI CLIP ViT-B/16** (`D = 768`, text encoder `D_t = 512`) with four **Spectrally Factorized Attention (SFA)** blocks at layers `{3, 6, 9, 12}`.
- **Best in-domain accuracy on 3 benchmarks:** Outperforms 22 prior unimodal and vision-language baselines on **Kvasir-SEG** (`90.90 ± 0.83%` DSC over 3 seeds; `91.67%` seed 42), **CVC-ClinicDB** (`91.04%` DSC), and **BKAI-IGH** (`91.70%` DSC).
- **Best 4-center zero-shot generalization:** Raises average out-of-distribution (OOD) DSC to **80.12%** among 12 vision-language methods (`+3.20%` over the identically trained spatial counterpart, `+1.95%` over MedCLIPSeg).
- **50% label efficiency:** With only 400 training images (`50%` of Kvasir-SEG), achieves **90.09% DSC / 92.14% NSD**, matching the strongest prior method trained on 100% of labels (`90.15% / 92.32%`).
- **Real-time single-pass inference:** Runs at **47.18 FPS** (`21.20 ms/img`, `48.69 GFLOPs`, `1253 MB VRAM`) at `S = 1`, while supporting `S = 30` Monte Carlo stochastic passes for rim-localized uncertainty maps.
- **Prompt robustness:** Retains **91.33% DSC** and **93.32% NSD** on Kvasir-SEG across five prompt rephrasings.

---

## Architecture

### Overall SpectraSeg Pipeline — Fig. 1(a)

![SpectraSeg overall architecture diagram (Fig. 1a)](assets/fig1a_spectraseg_pipeline.png)

*Four spectrally factorized attention (SFA) blocks connect the frozen CLIP ViT-B/16 image encoder and text encoder at layers 3, 6, 9, and 12, returning band-aligned tokens and patch uncertainties `U^(l)` that weight inverse-uncertainty depth fusion and gate the detail bands of the spectral decoder. A wavelet stem adds input-resolution detail skips (`B_112`, `B_224`), and `L_BC` is used only during training.*

### SFA Block & Uncertainty-Gated Decoder Stage — Fig. 1(b)

![Spectrally Factorized Attention (SFA) block and Uncertainty-Gated Decoder Stage (Fig. 1b)](assets/fig1b_sfa_and_decoder.png)

*Left: one SFA block performing separate probabilistic cross-modal attention per Haar subband (`X_LL` and `X_H`) with exact IDWT recombination. Right: one uncertainty-gated decoder stage where high-frequency detail energy passes only where the low-pass band supports an object and is amplified along rims where the encoder is uncertain.*

---

## Method Overview

SpectraSeg factorizes cross-modal alignment, uncertainty propagation, decoding, and contrastive supervision in the orthonormal **2D Haar wavelet domain**:

1. **Orthonormal 2D Haar DWT & Offset Isolation**
   Each `2 × 2` block `(a, b; c, d)` is mapped to `X_LL = ½(a+b+c+d)`, `X_HL = ½(a−b+c−d)`, `X_LH = ½(a+b−c−d)`, `X_HH = ½(a−b−c+d)`.
   - *Property 1 (lossless):* Orthonormal transform (`IDWT(DWT(X)) = X`), preserving Frobenius energy exactly.
   - *Property 2 (offset isolation):* A block-constant shift `δ` changes only `X_LL` (by `2δ`); detail bands `X_H = [X_HL, X_LH, X_HH]` remain invariant.

2. **Spectrally Factorized Attention (SFA)** — layers `l ∈ {3, 6, 9, 12}`
   - Projects frozen CLIP tokens to `d_a = 128`, reshapes the 196 patch tokens to `14 × 14`, and applies Haar DWT.
   - Refines `X_LL` with a 4-direction state-space module and `X_H` with tri-axis attention.
   - Performs **per-band probabilistic cross-modal attention** with diagonal-Gaussian text keys/values (log-variances clamped to `[−8, 4]`, confidence penalty `β = 2.35`, masked KL regularization `L_KL` to `N(0, I)`).
   - Recombines aligned bands exactly via `IDWT`, updates text prompts through reverse attention, re-injects both streams through `tanh` gates (initialized at `0.1`), and predicts a patch uncertainty map `U^(l) ∈ R_+^(14×14)` via a Softplus head.

3. **Uncertainty Propagation Across Frequency & Spectral Decoder**
   - Fuses SFA depth features (64 channels, `14 × 14`) via pixel-wise inverse-uncertainty weights: `w_l = softmax(−U^(l))`, `F_f = ∑_l w_l ⊙ F^(l)`, with mean uncertainty `Ū = ¼ ∑_l U^(l)`.
   - Four uncertainty-gated decoder stages upsample `14² → 28² → 56² → 112² → 224²`, gating detail energy by both low-pass object support and propagated uncertainty:
     `H = GELU(Conv1×1(X_H)) ⊙ G_ms(X_LL) ⊙ (1 + γ tanh Ũ)`.
   - A lightweight wavelet stem applies Haar DWT to the input image and injects sub-patch detail skips into the final two stages (`+0.3 B_112`, `+0.2 B_224`).

4. **Band-Wise Contrastive Objective (`L_BC`)** *(training only, zero inference cost)*
   - Contrasts predicted polyp features `Z^a = F_d ⊙ P` against stop-gradient positives `Z^+ = sg(F_d ⊙ Y)` and two hard negatives: the peri-lesional ring `Z_1^-` (`MaxPool9×9(Y) − Y`) and glare regions `Z_2^-` (using per-image luminance threshold `θ = μ_bg + s_bg`).
   - Computed per Haar subband using L2-normalized mean-std descriptors with temperature `τ = 0.1` and subband weights `w = (1, 1.2, 1.2, 1)` for `(LL, HL, LH, HH)`.
   - Total training objective:
     `L = 0.4 L_eBCE + 0.4 L_Dice + 0.2 L_IoU + 0.1 L_SC + λ L_BC + 0.01 L_KL` (`λ = 0.15`; `λ = 0.08` on CVC-ClinicDB).

5. **Test-Time Inference & Uncertainty**
   - Over `S` stochastic passes (`S = 30` in paper evaluation): mean mask `P̄ = (1/S) ∑_t P^(t)` and uncertainty `U_MC = ½ norm(std_t P^(t)) + ½ H(P̄)`.

---

## Benchmarks & Training Recipes

Following the splits and zero-shot protocol of **MedCLIPSeg** (CVPR 2026), models trained on Kvasir-SEG are evaluated on four unseen centers without adaptation. Metrics are per-sample **DSC (%)**, **mIoU (%)**, **Brier score (↓)**, and **NSD (%)** at 2 px tolerance at original resolution (`S = 30`).

| Dataset | Role | Train / Val / Test | Label Subsets |
| --- | --- | --- | --- |
| **Kvasir-SEG** | In-domain | 800 / 100 / 100 | 10% (80), 25% (200), 50% (400), 100% (800) |
| **CVC-ClinicDB** | In-domain & Zero-shot OOD | 490 / 61 / 61 | — |
| **BKAI-IGH** | In-domain & Zero-shot OOD | 800 / 100 / 100 | — |
| **CVC-ColonDB** | Zero-shot OOD | — / — / 360 | — |
| **CVC-300** | Zero-shot OOD | — / — / 60 | — |

- **Recipe A (batch size 24):** MedCLIPSeg reference setting — Adam (`3×10⁻⁴ → 10⁻⁴`), Dice + BCE.
- **Recipe B (batch size 8):** 100 epochs, Adam (`10⁻⁴ → 10⁻⁶`, 5-epoch warm-up, weight decay `10⁻³`, grad clip `1.0`). On CVC-ClinicDB: dropout `0.2`, weight decay `5×10⁻³`, `λ = 0.08`.

---

## Paper Results

*All tables below are transcribed directly from the attached manuscript (prior method values from MedCLIPSeg [24]). Best in **bold**, second best underlined (`3-seed` row not ranked).*

### Table I — Zero-Shot Cross-Center DSC (%), Trained on Kvasir-SEG

`Δ`: average OOD DSC relative to MedCLIPSeg.

| Method | Kv. (ID) | ColonDB | ClinicDB | C300 | BKAI | OOD Avg. | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LViT | 85.29 | 60.01 | 75.27 | 70.22 | 67.17 | 68.17 | −10.00 |
| CLIPSeg | 81.98 | 59.93 | 66.46 | 71.49 | 72.74 | 67.66 | −10.51 |
| DenseCLIP | 79.32 | 68.08 | 56.38 | 64.71 | 61.63 | 62.70 | −15.47 |
| ZegCLIP | 78.46 | 53.46 | 65.60 | 69.31 | 61.19 | 62.39 | −15.78 |
| SAN | 83.16 | 69.75 | 74.46 | 80.36 | 61.39 | 71.49 | −6.68 |
| MaPLe | 76.12 | 60.73 | 61.82 | 59.64 | 46.29 | 57.12 | −21.05 |
| MaPLe+Dec. | 83.46 | **74.62** | 71.20 | 61.53 | 66.93 | 68.57 | −9.60 |
| VLSM-Adapter | 85.89 | 63.51 | 76.09 | 75.24 | 71.59 | 71.61 | −6.56 |
| CausalCLIPSeg | 78.77 | 52.56 | 45.77 | 41.65 | 57.54 | 49.38 | −28.79 |
| CAT-Seg | 86.43 | 68.49 | 78.12 | 71.90 | 72.81 | 72.83 | −5.34 |
| MedCLIPSeg | 90.15 | 71.90 | 82.74 | **84.31** | 73.72 | 78.17 | 0.00 |
| *Recipe A (batch size 24)* — Spatial counterpart | 88.40 | 69.54 | 77.42 | 81.29 | 79.44 | 76.92 | −1.25 |
| *Recipe A (batch size 24)* — **SpectraSeg** | 90.24 | 71.82 | **83.34** | <u>84.26</u> | **81.06** | **80.12** | **+1.95** |
| *Recipe B (batch size 8)* — Spatial counterpart (seed 42) | 89.20 | 70.14 | 81.92 | 82.77 | 79.03 | 78.47 | +0.30 |
| *Recipe B (batch size 8)* — SpectraSeg (3 seeds) | 90.90 | 70.59 | 81.18 | 82.14 | 78.83 | 78.19 | +0.02 |
| *Recipe B (batch size 8)* — **SpectraSeg (seed 42)** | **91.67** | 71.36 | 81.69 | 83.57 | <u>80.65</u> | <u>79.32</u> | <u>+1.15</u> |

*Note: Under Recipe B, four-center NSD improves from 81.60% (spatial counterpart) to **82.40%** (SpectraSeg).*

### Table II — In-Domain Results on Kvasir-SEG (`N = 100`, %)

| Category | Method | DSC | mIoU | NSD |
| --- | --- | ---: | ---: | ---: |
| Unimodal CNN / Transformer | U-Net | 80.26 | 68.12 | 83.53 |
| | Attn U-Net | 78.59 | 65.94 | 81.79 |
| | Swin-Unet | 58.69 | 53.81 | 63.87 |
| | TransUNet | 58.69 | 56.14 | 63.87 |
| | nnU-Net | 85.44 | 71.85 | 89.29 |
| Vision-language & ensembles | LViT | 85.29 | – | 87.30 |
| | CRIS | 83.04 | 74.11 | – |
| | BiomedCLIPSeg | 81.46 | 71.92 | – |
| | BiomedCLIPSeg-A | 83.98 | 75.38 | – |
| | CLIPSeg | 81.98 | 77.63 | 84.61 |
| | DenseCLIP | 79.32 | – | 81.37 |
| | ZegCLIP | 78.46 | – | 80.43 |
| | SAN | 83.16 | – | 85.23 |
| | MaPLe | 76.12 | – | 78.27 |
| | MaPLe+Dec. | 83.46 | – | 85.96 |
| | VLSM-Adapter | 85.89 | – | 88.34 |
| | CausalCLIPSeg | 78.77 | – | 80.79 |
| | CAT-Seg | 86.43 | – | 88.83 |
| | CLIPSeg-B | 86.52 | 78.71 | – |
| | Ensemble-C | 86.80 | 79.14 | – |
| | MedCLIP-SAMv2 | 88.42 | 81.35 | – |
| | MedCLIPSeg | <u>90.15</u> | <u>83.84</u> | <u>92.32</u> |
| Ours | Spatial counterpart | 89.20 | 82.89 | 91.24 |
| | SpectraSeg (3 seeds) | 90.90 ± 0.83 | 84.78 ± 1.09 | 92.93 ± 0.81 |
| | **SpectraSeg (seed 42)** | **91.67** | **85.76** | **93.67** |

### Table III — In-Domain Results on CVC-ClinicDB (`N = 61`) and BKAI-IGH (`N = 100`) (%)

| Method | ClinicDB DSC | ClinicDB mIoU | ClinicDB NSD | BKAI DSC | BKAI mIoU | BKAI NSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 76.34 | 65.81 | – | 74.12 | 63.45 | – |
| Attn U-Net | 77.18 | 66.75 | – | 75.04 | 64.28 | – |
| Swin-Unet | 66.42 | 55.19 | – | 63.85 | 52.40 | – |
| TransUNet | 71.50 | 60.42 | – | 68.91 | 57.83 | – |
| nnU-Net | 82.61 | 73.14 | – | 79.84 | 69.92 | – |
| CRIS | 79.39 | 69.85 | – | 85.12 | 77.34 | – |
| BiomedCLIPSeg | 75.97 | 65.41 | – | 75.12 | 64.58 | – |
| BiomedCLIPSeg-A | 80.64 | 71.24 | – | 81.42 | 72.19 | – |
| CLIPSeg | 77.34 | 67.12 | – | 82.65 | 73.85 | – |
| CLIPSeg-B | 78.97 | 69.31 | – | 85.23 | 77.51 | – |
| Ensemble-C | 81.17 | 72.08 | – | 84.06 | 75.89 | – |
| MedCLIP-SAMv2 | 86.74 | 78.92 | – | 83.41 | 75.12 | – |
| MedCLIPSeg | 88.92 | <u>81.65</u> | – | 84.95 | 77.42 | – |
| Spatial counterpart | <u>88.95</u> | 81.35 | <u>93.03</u> | <u>87.29</u> | <u>80.14</u> | <u>89.61</u> |
| **SpectraSeg (seed 42)** | **91.04** | **84.81** | **94.61** | **91.70** | **85.79** | **93.45** |

*Note: On the small CVC-ClinicDB training set, omitting `L_BC` yields an even higher NSD (**95.48%**), indicating `λ` should be lowered further for very small datasets.*

### Table IV — Factorization Depth Ablation on Kvasir-SEG (Recipe B, seed 42, `S = 30`)

`S`: spatial map; `W`: Haar subbands.

| Enc. | Dec. | Stem | `L_BC` | Params | DSC | mIoU | NSD | Brier ↓ |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| S | S | – | – | 2.75M | 89.20 | 82.89 | 91.24 | 0.0220 |
| W | S | – | – | 5.64M | 88.62 | 82.10 | 90.66 | 0.0263 |
| W | W | – | – | 5.76M | 89.63 | 83.11 | 91.71 | 0.0236 |
| W | W | ✓ | – | 6.02M | 90.49 | 84.66 | 92.52 | 0.0214 |
| **W** | **W** | **✓** | **✓** | **6.02M** | **91.67** | **85.76** | **93.67** | **0.0187** |

*Key finding:* Partial factorization (`W` encoder + `S` decoder) **hurts** accuracy (`−0.58%` DSC) and calibration (`0.0263` Brier) despite having more parameters (`5.64M` vs. `2.75M`). Keeping the bands factorized end-to-end across encoder, decoder, wavelet stem, and `L_BC` drives the gain.

### Table V — Label Efficiency on Kvasir-SEG (seed 42, `S = 30`)

| Train Split (images) | DSC | mIoU | NSD | Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| 10% (80) | 78.40 | 68.52 | 80.65 | 0.0382 |
| 25% (200) | 87.54 | 80.13 | 89.62 | 0.0267 |
| 50% (400) | 90.09 | 83.67 | 92.14 | 0.0219 |
| **100% (800)** | **91.67** | **85.76** | **93.67** | **0.0187** |

### Table VI — Computational Cost (`224 × 224` Input)

| Model | `S` | Train. Params | GFLOPs | ms/img | FPS | VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial counterpart | 1 | 2.75M | 46.12 | 13.26 | 75.42 | 1209 |
| Spatial counterpart | 5 | 2.75M | 46.12 | 68.98 | 14.50 | 1210 |
| Spatial counterpart | 30 | 2.75M | 46.12 | 284.17 | 3.52 | 1215 |
| SpectraSeg | 1 | 6.02M | 48.69 | 21.20 | 47.18 | 1253 |
| SpectraSeg | 5 | 6.02M | 48.69 | 108.74 | 9.20 | 1257 |
| SpectraSeg | 30 | 6.02M | 48.69 | 661.32 | 1.51 | 1262 |

---

## Qualitative Examples (Included Logs)

The repository includes qualitative outputs and CSV logs from earlier ablation runs under `outputs/`:

![Qualitative visualization (BiomedCLIP, epoch 100)](outputs/kvasir_qualitative_biomedclip_frac100_ep100_sz224_pvl1_dff1_stem1_wfc1.png)

*Additional visualizations available in `outputs/`: EndoViT (`ep100`) and BiomedCLIP (`ep1`). Note that the manuscript reports the full qualitative comparisons (Fig. 2 glare-induced FP suppression: CVC-ClinicDB `26.9% → 92.5%`, BKAI-IGH `58.2% → 83.2%`, Kvasir-SEG `5.9% → 57.0%`, ColonDB `86.1% → 94.3%`) and Fig. 3 MC (`S = 30`) uncertainty maps across all five centers.*

---

## Repository Structure

```text
.
├── README.md                             # Paper summary, benchmark tables, and usage
├── assets/                               # Architecture diagrams extracted from manuscript
│   ├── fig1a_spectraseg_pipeline.png
│   └── fig1b_sfa_and_decoder.png
├── train_medclipseg_ablation_server.py   # UniMed-CLIP MedCLIPSeg baseline & ablation suite
├── setup_env.sh                          # Installs dependencies & clones HealthX-Lab/MedCLIPSeg
├── download_datasets.sh                  # Downloads all 5 polyp datasets via kagglehub
├── run_all.sh                            # Background launcher script (see note below)
├── requirements.txt                      # Python package requirements
├── pip_constraints.txt                   # Optional NumPy version constraint
└── outputs/                              # Experiment CSV logs & qualitative PNGs
    ├── kvasir_biomedclip_full_model_test_results.csv
    ├── kvasir_endovit_full_model_test_results.csv
    ├── results_*_unimedclip_frac100_ep100_seed42.csv
    ├── kvasir_qualitative_*.png
    └── runs_v2.2/                        # BiomedCLIP v2.2 5-prompt ablation CSV summaries
```

### Important Notes on Current Code Snapshot

- `train_medclipseg_ablation_server.py` implements the **UniMed-CLIP** (`ViT-B/16 QuickGELU + BiomedBERT`) official MedCLIPSeg baseline (`10`-layer `PVL_Adapter`, `2× ScaleBlock`) together with 3 lean residual additions (`PrePVLFreqCrossGate`, dual-prompt hard-negative `FN-SoftCon`, and `UGRADecoder`). Supported `--ablation` presets: `baseline`, `pre_pvl`, `dual_prompt`, `ra_no_u`, `full`.
- `run_all.sh` currently calls `wavemedclipseg_prl_server.py`, which is **not** included in this snapshot; invoke `train_medclipseg_ablation_server.py` directly as shown below.
- Model checkpoints (`*.pth`, ~736 MB in local runs) and raw datasets (`data/`) are excluded from git via `.gitignore`.
- The `outputs/` directory contains CSV logs from exploratory UniMed-CLIP, BiomedCLIP, and EndoViT experiments — distinct from the OpenAI CLIP ViT-B/16 **SpectraSeg** numbers reported in Tables I–VI of the manuscript above.

---

## Quickstart

### 1. Environment Setup

Install dependencies and clone [`HealthX-Lab/MedCLIPSeg`](https://github.com/HealthX-Lab/MedCLIPSeg) for the official `SurfaceDice.py` NSD metric:

```bash
bash setup_env.sh
```

### 2. Download Datasets

Configure Kaggle credentials if any dataset is private (`~/.kaggle/kaggle.json` with `chmod 600`, or export `KAGGLE_USERNAME` and `KAGGLE_KEY`), then download Kvasir-SEG, CVC-ColonDB, CVC-ClinicDB, CVC-300, and BKAI-IGH into `./data/`:

```bash
bash download_datasets.sh
```

### 3. Train & Evaluate (`train_medclipseg_ablation_server.py`)

Override the default server paths explicitly so everything stays inside the repo directory:

```bash
python3 -u train_medclipseg_ablation_server.py \
  --ablation full \
  --epochs 100 \
  --batch_size 24 \
  --lr 3e-4 \
  --img_size 224 \
  --data_fraction 100 \
  --mc_samples 30 \
  --seed 42 \
  --medclipseg_repo ./MedCLIPSeg \
  --kvasir_dir ./data/kvasir \
  --clinicdb_dir ./data/clinicdb \
  --colondb_dir ./data/colondb \
  --cvc300_dir ./data/cvc300 \
  --bkai_dir ./data/bkai \
  --ckpt_dir ./checkpoints \
  --out_dir ./outputs
```

Available `--ablation` choices: `baseline`, `pre_pvl`, `dual_prompt`, `ra_no_u`, `full`.
Additional flags: `--data_fraction {10,25,50,100}`, `--eval_only`, `--unimed_ckpt <path>`, `--val_mc_samples 5`, `--no-use_latest`, `--no-skip_existing`.

---

## Citation

If you find this work useful, please cite the manuscript:

```bibtex
@article{krishna2026spectraseg,
  title   = {Spectrally Factorized Cross-Modal Attention for Shift-Robust Text-Guided Polyp Segmentation},
  author  = {Krishna, Ryali Sai Ganga Leela and Tiwari, Hitika},
  journal = {IEEE Signal Processing Letters (Manuscript)},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [OpenAI CLIP](https://github.com/openai/CLIP), [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg) (Koleilat et al., CVPR 2026), [UniMed-CLIP](https://arxiv.org/abs/2412.10372), and the public colonoscopy benchmarks Kvasir-SEG, CVC-ClinicDB, BKAI-IGH, CVC-ColonDB, and CVC-300.
