# Speckle Denoising + 2× Super-Resolution — KLA AI Hack x IIT-H 2026

A PyTorch pipeline that restores clean, high-resolution (256×256) images from noisy, low-resolution (128×128) inputs corrupted with multiplicative speckle noise. Built for the **KLA AI Hack x IIT-H 2026** Kaggle competition.

---

## 📊 Task & Data

- **Input**: `NoisyLR` — 128×128 float32 arrays, speckle-corrupted, low-resolution
- **Target**: `GT` — 256×256 float32 arrays, clean, range `[0, 1]`
- **Train set**: 3,200 paired samples (`train/train/NoisyLR`, `train/train/GT`)
- **Test set**: 400 unpaired noisy samples (`Test_NoisyLR/NoisyLR`)
- The task is effectively **joint denoising + 2× super-resolution**: the model must both remove speckle noise and upsample by a factor of 2.

---

## 🏗️ Pipeline overview

```
NoisyLR (128×128, noisy)
        │
        ▼
FastSRNet  (UNet + residual blocks + PixelShuffle upsampling)
        │
        ▼
Prediction (256×256, denoised + super-resolved)
```

### Model — `FastSRNet`

A lightweight (~11.4M param) UNet-style network optimized for speed on a T4 GPU:

- **Stem**: single conv + LeakyReLU
- **Encoder**: 2 stages of residual blocks (`ResBlock`, scaled residual connections) with strided-conv downsampling
- **Bottleneck**: 8 stacked residual blocks
- **Decoder**: transposed-conv upsampling with skip connections back to encoder features
- **Head**: `PixelShuffle(2)` for the final 2× upsampling, followed by two refinement convs

Forward pass: ~93 ms for a batch of 32 on a single T4 (mixed precision).

### Loss function — `CombinedLoss`

A weighted sum of four terms, computed in float32 (FFT and SSIM aren't safe under float16 autocast):

| Term | Weight | Purpose |
|---|---|---|
| L1 | 1.0 | Pixel-level fidelity |
| SSIM | 0.5 | Structural similarity |
| Perceptual (VGG16, up to `relu2_2`) | 0.1 | Perceptual/texture quality |
| Frequency (FFT L1, real + imaginary) | 0.05 | Spectral consistency |

### Data augmentation

- **Geometric**: random horizontal/vertical flip + random 90° rotation, applied consistently to both noisy and GT
- **Synthetic noisy generation** (30% of samples by default): re-simulates the degradation process directly from GT —
  1. Multiplicative speckle noise: `y = x * exp(n)`, `n ~ N(0, σ)`, `σ ∈ [0.1, 0.4]`
  2. Optional additive Gaussian noise (50% chance)
  3. 2× average-pool downsampling to match the LR input size

This lets the model see a wider distribution of noise realizations than the fixed 3,200 real pairs alone provide.

---

## 🎯 Training

Three-phase schedule, ~100 epochs total (~40–90 min on 2×T4 depending on config):

| Phase | Epochs | LR | Scheduler | Perceptual loss |
|---|---|---|---|---|
| 1 — Warmup | 20 | 2e-4 | OneCycleLR | Off (faster, stabilizes early training) |
| 2 — Full training | 60 | 2e-4 | CosineAnnealingLR | On |
| 3 — Fine-tune | 20 | 1e-5 | None (constant) | On |

- **Optimizer**: AdamW (`weight_decay=1e-4`), gradient clipping at norm 1.0
- **Mixed precision** (`torch.amp.autocast` + `GradScaler`) for speed
- **Multi-GPU**: wraps the model in `nn.DataParallel` when more than one GPU is available
- **Validation metric**: SSIM (via `skimage.metrics.structural_similarity`), computed each epoch on a held-out 10% split
- Best checkpoint (by validation SSIM) is saved after every improving epoch

**Result**: best validation SSIM = **0.7733** (achieved in Phase 3).

---

## 🔍 Inference & submission

- Loads the best checkpoint (highest validation SSIM across all phases)
- **Test-time augmentation**: predicts on the original image plus horizontal-flip, vertical-flip, and both-flip variants, then averages the four predictions
- Clips output to `[0, 1]`
- Saves each 256×256 prediction as an individual `.npy` file, and also writes a `submission.csv` where each row contains the sample `id` and its prediction base64-encoded as a `.npy` byte blob (`npy_base64` column)
- Includes shape/NaN/Inf assertions on every prediction before saving

---

## 📁 Expected directory structure

```
/kaggle/input/competitions/kla-ai-hack-x-iit-h-2026/
├── train/train/
│   ├── NoisyLR/     # 3,200 .npy files, 128×128
│   └── GT/          # 3,200 .npy files, 256×256
└── Test_NoisyLR/
    └── NoisyLR/     # 400 .npy files, 128×128

/kaggle/working/
├── best_model.pth       # best checkpoint (by val SSIM)
├── submission/           # per-sample .npy predictions
└── submission.csv        # final Kaggle submission file
```

---

## ⚙️ Requirements

- Python 3.12, CUDA-capable GPU (developed on 2× Tesla T4)
- `torch`, `torchvision`
- `timm`, `einops`
- `numpy`, `pandas`
- `scikit-image` (for SSIM metric)

Install the extra packages with:

```bash
pip install timm einops
```

---

## 🚀 Running

The notebook is organized as a linear sequence of cells:

1. **Data exploration** — verify shapes, counts, and value ranges
2. **Setup** — installs, imports, seeding, device/GPU detection
3. **Dataset** (`SRDataset`) — loading, synthetic noise generation, augmentation
4. **Model** (`FastSRNet`) — architecture + speed benchmark
5. **Loss functions** (`CombinedLoss`) — L1 + SSIM + perceptual + frequency
6. **Training setup** — dataloaders, config (`CFG`), speed diagnostics
7. **Training** — run `train_phase(1)` → `train_phase(2)` → `train_phase(3)` in sequence, reloading the best checkpoint between phases
8. **Inference** — TTA prediction on all test samples, writes `submission.csv`

Run all cells top-to-bottom on a Kaggle GPU (T4 ×2) instance with the competition dataset attached.
