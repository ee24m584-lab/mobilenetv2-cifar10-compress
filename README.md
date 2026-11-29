# MobileNet-v2 on CIFAR-10 with custom weight and activation quantization

CS6886W Assignment 2. All compression code is written from scratch (no compression libraries).
Size is measured as in-memory bytes of the tensors the model holds, not file size.

## Environment
- Python 3.14, torch 2.14.1+cu126, torchvision 0.29.1+cu126, wandb 0.31.0, numpy 2.5.4,
  pillow 13.0.0, matplotlib 3.11.2 (see `requirements.txt`).
- Tested on an RTX 2000 Ada laptop GPU. CPU works but is slow.
- Seed: 42 for Python, NumPy and torch (`utils.set_seed`); cuDNN deterministic, benchmark off.
  The data loader shuffle order and Cutout RNG are seeded as well.

```
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
wandb login
```

## Layout
| Path | Purpose |
|---|---|
| `models/mobilenetv2.py` | MobileNet-v2 (torchvision structure, adapted to 32x32) |
| `data.py` | CIFAR-10 loading, normalisation, augmentation |
| `train.py` | Baseline training (Q1) |
| `evaluate.py` | Loss / top-1 evaluation |
| `compress/quant.py` | Bit packing, weight and activation quantisers |
| `compress/qmodel.py` | BN folding, quantised layers, calibration, size accounting |
| `test.py` | Compress one setting and report accuracy and sizes |
| `sweep.py` | The 14-run compression sweep (Q3), logged to W&B |
| `plot_curves.py` | Baseline loss/accuracy curves |

## Reproduce
```
# Q1: baseline (40 epochs, about 93.5% top-1)
python train.py --epochs 40
python plot_curves.py

# Q2 / Q4: compress one configuration
python test.py --weight_quant_bits 8 --activation_quant_bits 8
python test.py --weight_quant_bits 3 --activation_quant_bits 6 --qat_epochs 3 --act_pct 99.99

# Q3: full sweep (14 runs, W&B project cs6886w-a2-compression)
python sweep.py
```
The trained baseline is committed at `checkpoints/mbv2_baseline.pt`, so `test.py` and
`sweep.py` run without retraining.

## Baseline (Q1)
- Data: random crop 32 (pad 4), horizontal flip, Cutout (1 hole, 16 px), CIFAR mean/std normalisation.
- Model: MobileNet-v2, width 1.0, dropout 0.2, standard BatchNorm, 2.24 M parameters.
  Stem stride 1 and the first 24-channel stage stride 1 (total downsampling 8x instead of 32x).
- Training: SGD Nesterov, momentum 0.9, peak lr 0.1 with OneCycle, weight decay 5e-4,
  label smoothing 0.1, batch size 128, 40 epochs, mixed precision.
- Result: **93.48%** best test top-1 (93.41% at the final epoch). Curves: `baseline_curves.png`.
- The test set is used for evaluation each epoch (no separate validation split).
- Baseline in-memory size: 8.66 MB (fp32 parameters and BN buffers).

## Compression method (Q2)
1. **BN folding.** Every Conv+BN pair is folded into one conv with a bias, so BN disappears.
2. **Weights.** Per-output-channel asymmetric uniform quantisation to N bits (2 to 8), or
   per-tensor as an option. The scale is rounded to fp16 before use, so quantise and
   dequantise use the same value. Codes are bit-packed into a uint8 stream, so memory
   really shrinks. Weights are dequantised on the fly in the forward pass.
3. **Activations.** The output of every conv layer (after ReLU6) and every residual-add
   output goes through a static affine quantiser. Ranges come from calibration batches,
   with an optional percentile clip (`--act_pct`). Activation memory is measured by really
   packing the codes of each layer output for one image.
4. **Layer policy.** All 52 convs and the classifier are quantised. The first conv and the
   classifier use `--first_last_bits` (default 8). The input image and the pooled/logit
   tensors are not quantised.
5. **QAT.** Optional fine-tune with straight-through estimators (`--qat_epochs`),
   which recovers most of the accuracy at low bit-widths.

### Storage overheads (counted in every size)
Packed weights, fp16 per-channel scales (2 bytes/channel), uint8 zero-points (1 byte/channel),
fp32 folded biases, activation scale and offset per layer (8 bytes), and 16 bytes of
per-layer metadata (shape and bit-width). Example, 4-bit weights: 1,108,112 B packed,
34,132 B scales, 17,066 B zero-points, 68,264 B biases, 496 B activation parameters,
848 B metadata, total 1,228,918 B (1.17 MB).

### Compression ratios
- Weight ratio = baseline in-memory model bytes / compressed model bytes (including overheads).
- Activation ratio = fp32 bytes of all quantised layer outputs / bit-packed bytes, for one image.
- Total ratio = (baseline model + fp32 activations) / (compressed model + packed activations).

## Sweep results (Q3, 14 runs)
Baseline 93.48% at 8.66 MB. Sweep is evaluated on the 10k CIFAR-10 test set.
First/last layer bits are 8 in all runs. "pct" is the activation clip percentile.

| # | W bits | A bits | Granularity | pct | QAT ep | Acc (%) | PTQ acc (%) | Weight x | Act x | Total x | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 8 | channel | 100 | 0 | 93.45 | 93.45 | 3.91 | 4.00 | 3.95 | 2.216 |
| 1 | 8 | 8 | tensor | 100 | 0 | 93.45 | 93.45 | 4.00 | 4.00 | 4.00 | 2.167 |
| 2 | 6 | 8 | channel | 100 | 0 | 93.31 | 93.31 | 5.11 | 4.00 | 4.57 | 1.694 |
| 3 | 6 | 6 | channel | 99.99 | 0 | 93.17 | 93.17 | 5.11 | 5.33 | 5.21 | 1.694 |
| 4 | 4 | 8 | channel | 100 | 0 | 92.48 | 92.48 | 7.39 | 4.00 | 5.42 | 1.172 |
| 5 | 4 | 6 | channel | 99.99 | 0 | 92.58 | 92.58 | 7.39 | 5.33 | 6.34 | 1.172 |
| 6 | 4 | 8 | channel | 100 | 3 | 93.00 | 92.47 | 7.39 | 4.00 | 5.42 | 1.172 |
| 7 | 4 | 6 | channel | 99.99 | 3 | 92.93 | 92.47 | 7.39 | 5.33 | 6.34 | 1.172 |
| 8 | 4 | 4 | channel | 99.99 | 3 | 91.63 | 79.80 | 7.39 | 8.00 | 7.64 | 1.172 |
| 9 | 3 | 6 | channel | 99.99 | 3 | 92.66 | 86.28 | 9.51 | 5.33 | 7.12 | 0.911 |
| 10 | 3 | 4 | channel | 99.99 | 3 | 91.37 | 67.66 | 9.51 | 8.00 | 8.80 | 0.911 |
| 11 | 2 | 6 | channel | 99.99 | 5 | 90.83 | 32.20 | 13.33 | 5.33 | 8.11 | 0.650 |
| 12 | 2 | 4 | channel | 99.99 | 5 | 89.45 | 24.34 | 13.33 | 8.00 | 10.36 | 0.650 |
| 13 | 3 | 8 | channel | 100 | 3 | 92.99 | 87.60 | 9.51 | 4.00 | 5.97 | 0.911 |

Observations: 8-bit is lossless; 4-bit weights cost under 1 point even without QAT.
Below 4 bits post-training quantisation collapses and QAT is required. The per-tensor
8-bit run matches per-channel accuracy here and is slightly smaller because it stores fewer scales.
The 8-bit weight ratio is a little under 4x because of the fp32 biases, scales and zero-points.

## Notes and limitations
- Test accuracy is used for model selection in the sweep (no held-out split).
- Dequantisation happens per forward pass; the persistent in-memory model is the packed one.
- Activation memory is the sum of all stored layer outputs for one image, not a live-memory peak.
  A peak-based ratio (largest single tensor) is logged as `act_peak_ratio`.
