# Dual Low-Resolution Image Super-Resolution

A dual-input super-resolution system using modified EDSR architecture that takes two aligned low-resolution images with different degradations and reconstructs a high-resolution output.

## Project Overview

This project implements a dual-branch EDSR network for 4× super-resolution:
- **LR1**: Bicubic downsampled image
- **LR2**: Gaussian blur + bicubic downsampled image
- **Output**: High-resolution reconstruction (256×256 from 64×64 inputs)

## Project Structure

```
dual-sr/
├── config/
│   └── config.yaml          # Model and training configuration
├── data/
│   ├── dataset.py           # PyTorch dataset classes
│   └── prepare_data.py      # UC Merced data preparation
├── models/
│   ├── blocks.py            # ResidualBlock, Upsampler
│   └── dual_edsr.py         # DualEDSR and SingleEDSR models
├── utils/
│   ├── losses.py            # L1, SSIM, Combined loss
│   └── metrics.py           # PSNR, SSIM, NIQE, BRISQUE
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── inference.py             # Sentinel-2 inference
└── requirements.txt         # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Dataset

Download and prepare UC Merced Land Use dataset:

```bash
python data/prepare_data.py --dataset_dir dataset
```

This will:
- Download UC Merced dataset (100 images per class, 21 classes)
- Create dual LR pairs (LR1: bicubic, LR2: blur+bicubic)
- Split into train (70%), val (15%), test (15%)

### 2. Train Model

```bash
python train.py --config config/config.yaml --dataset_dir dataset
```

Options:
- `--epochs N`: Override number of epochs
- `--batch_size N`: Override batch size
- `--resume PATH`: Resume from checkpoint
- `--device cuda/cpu`: Specify device

### 3. Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --dataset_dir dataset
```

### 4. Sentinel-2 Inference

For blind evaluation on Sentinel-2 imagery:

```bash
python inference.py --checkpoint checkpoints/best_model.pth --input_dir sentinel_images --method native
```

## Model Architecture

```
LR1 (64×64) → ShallowConv → feat1 ─┐
                                    ├→ Concat → FusionConv → 
LR2 (64×64) → ShallowConv → feat2 ─┘
    → ResBlocks (×16) → PixelShuffle (×4) → ReconConv → HR (256×256)
```

## Configuration

Key parameters in `config/config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_residual_blocks` | 16 | Number of residual blocks |
| `num_features` | 64 | Feature channels |
| `scale` | 4 | Upscaling factor |
| `learning_rate` | 1e-4 | Initial learning rate |
| `l1_weight` | 1.0 | L1 loss weight |
| `ssim_weight` | 0.1 | SSIM loss weight |

## Metrics

**Reference metrics** (require ground truth):
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)

**Blind metrics** (no reference):
- NIQE (Natural Image Quality Evaluator)
- BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)

## License

MIT
