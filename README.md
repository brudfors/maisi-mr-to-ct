# MR-to-CT Image Translation using NVIDIA MAISI

This extension of the [MAISI generative model](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR) enables **MR-to-CT image translation** - generating synthetic CT images from input MR images. 

Only the MAISI ControlNet is trained (72M), whilst the VAE (21M) and Diffusion U-Net (181M) uses already learned weights from MAISI.

- [Overview](#overview)
  - [Technical Approach](#technical-approach)
  - [Why ControlNet?](#why-controlnet)
- [Quick Start](#quick-start)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Run the Tutorial](#2-run-the-tutorial-single-subject-overfitting-test)
  - [Sample Data](#sample-data)
  - [Expected Results](#expected-results-overfitting-test)
- [Architecture](#architecture)
  - [Key Changes from Original MAISI](#key-changes-from-original-maisi)
- [Model Parameters](#model-parameters)
- [Hardware Requirements](#hardware-requirements)
- [Expected Training and Inference Times](#expected-training-and-inference-times)
- [Data Requirements](#data-requirements)
  - [Paired MR-CT Data](#paired-mr-ct-data-required)
  - [Alternatives for Unpaired Data](#alternatives-for-unpaired-data)
- [Step-by-Step Training on Larger Datasets](#step-by-step-training-on-larger-datasets)
  - [Step 1: Organize Your Data](#step-1-organize-your-data)
  - [Step 2: Prepare Data](#step-2-prepare-data)
  - [Step 3: Train](#step-3-train)
  - [Step 4: Inference](#step-4-inference)
  - [Training Tips](#training-tips-for-large-datasets)
  - [Compute Requirements for Production](#compute-requirements-for-production-training)
- [Output Files](#output-files)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Overview

The original MAISI model generates CT/MR images conditioned on segmentation masks. This modification replaces the segmentation conditioning with MR image conditioning, enabling direct MR→CT translation while leveraging the pre-trained CT generation capabilities.

### Technical Approach

The MR-to-CT pipeline uses **transfer learning** with minimal architectural changes:

1. **Frozen Components** (pre-trained, not modified):
   - **VAE Encoder/Decoder**: Compresses CT images to/from a 4-channel latent space (4× spatial downsampling)
   - **Diffusion U-Net**: Generates CT latent representations through iterative denoising

2. **Trained Component** (fine-tuned on your data):
   - **ControlNet**: A trainable copy of the U-Net encoder that injects MR conditioning into the frozen U-Net via residual connections

### Why ControlNet?

ControlNet provides an efficient way to add new conditioning to a pre-trained diffusion model without modifying its weights. During training:
- The ControlNet learns to extract features from MR images
- These features are injected into the frozen Diffusion U-Net at multiple resolution levels
- The U-Net uses both the noisy latent and the MR-derived features to predict the denoised CT latent

This approach is **parameter-efficient** (only 72M of 273M total parameters are trained) and **preserves the CT generation quality** learned during MAISI pre-training.

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n maisi python=3.11 -y
conda activate maisi

# Install dependencies
pip install -r requirements.txt
```

> **Note:** The requirements file includes PyTorch with CUDA 12.1. For other CUDA versions, see [pytorch.org](https://pytorch.org/get-started/locally/) and modify `requirements.txt` accordingly.

### 2. Run the Tutorial (Single-Subject Overfitting Test)

<p align="center">
  <img src="figures/synthetic_ct_from_mr.png" alt="MR-to-CT Result" width="800"/>
  <br>
  Results from single-subject overfitting (1000 epochs): Input MR (left), Synthetic CT (middle), Ground Truth CT (right) -- trainable in ~20 mins using <12GB VRAM.
</p>

The easiest way to test the pipeline is using the command-line script:

```bash
# Run complete pipeline on sample data (prepare + train + infer)
python run.py all
```

The script covers:
1. Downloading pre-trained models
2. Preparing training data (encoding to latent space)
3. Training the ControlNet
4. Running inference
5. Visualizing and evaluating results

### Pre-trained Models (Auto-Downloaded)

On first run, the following pre-trained models are automatically downloaded from [HuggingFace](https://huggingface.co/nvidia/NV-Generate-CT) to the `models/` folder:

| File | Size | Description |
|------|------|-------------|
| `autoencoder_v1.pt` | 80 MB | VAE encoder/decoder for CT images (frozen during training) |
| `diff_unet_3d_rflow-ct.pt` | 2.1 GB | Diffusion U-Net for CT generation (frozen during training) |

These models are used as the foundation for transfer learning - only the ControlNet is trained on your data.

### Sample Data

A sample paired MR-CT scan is provided (from the [RIRE Dataset](https://rire.insight-journal.org/)):

```
data/
└── patient_001/
    ├── mr_T1.nii.gz    # T1-weighted MR image (96×96×96)
    └── ct.nii.gz       # Registered CT image (96×96×96)
```

Note that this sample data pair has been aligned and resampled to `96x96x96` dimensions (for quicker training).

### Expected Results (Overfitting Test)

After ~1000 epochs of training on this single pair:

| Metric | Value |
|--------|-------|
| MAE | ~89 HU |
| Pearson Correlation | ~0.77 |
| Training Time | ~18 minutes (RTX 6000) |
| Inference Time | ~1 second |

This demonstrates the model can learn the MR→CT mapping. For production use, train on a larger dataset of paired images, without excessive down-sampling (see [Training on Larger Datasets](#training-on-larger-datasets)).

## Architecture

```
┌─────────────┐      ┌─────────────┐     ┌─────────────┐      ┌─────────────┐
│   MR Image  │────▶│  ControlNet │────▶│ Diffusion   │────▶│  CT Image   │
│  (1 channel)│      │  (trained)  │     │   U-Net     │      │ (1 channel) │
└─────────────┘      └─────────────┘     │  (frozen)   │      └─────────────┘
                            │            └─────────────┘            ▲
                            │                   │                   │
                            │            ┌──────┴──────┐            │
                            └───────────▶│   Latent   │────────────┘
                                         │   Space     │      VAE Decoder
                                         └─────────────┘
```

### Key Changes from Original MAISI

| Aspect | Original MAISI | MR-to-CT Version |
|--------|---------------|------------------|
| **Conditioning Input** | 8-channel binary segmentation mask | 1-channel MR image |
| **ControlNet Input Channels** | 8 | 1 |
| **Input Resolution** | Full image resolution | Full image resolution |
| **Training Data** | CT + Segmentation pairs | Paired MR + CT images |
| **Use Case** | Generate CT from anatomy labels | Translate MR to CT |

## Model Parameters

| Component | Parameters | Disk Size | Trainable |
|-----------|-----------|-----------|-----------|
| Autoencoder (VAE) | 20.9M | 80 MB | No (frozen) |
| Diffusion U-Net | 180.5M | 2.1 GB | No (frozen) |
| ControlNet | 72.0M | 275 MB | **Yes** |
| **Total** | **273.4M** | **~2.4 GB** | 72.0M |

## Hardware Requirements

### Minimum Requirements
- **GPU**: NVIDIA GPU with 8GB+ VRAM
- **RAM**: 16GB system memory
- **Storage**: 5GB for models + training data

### Recommended Requirements
- **GPU**: NVIDIA GPU with 24GB+ VRAM (e.g., RTX 3090, RTX 4090, A5000)
- **RAM**: 32GB+ system memory
- **Storage**: SSD with 50GB+ free space

### GPU Memory Usage by Image Size

| Image Size | Latent Size | Training VRAM | Inference VRAM |
|------------|-------------|---------------|----------------|
| 96³ | 24³ | ~5 GB | ~4 GB |
| 128³ | 32³ | ~8 GB | ~6 GB |
| 256³ | 64³ | ~16 GB | ~12 GB |
| 512³ | 128³ | ~40 GB | ~32 GB |

## Expected Training and Inference Times

### Training Time (per epoch, batch_size=1)

| Image Size | GPU | Time/Epoch | 500 Epochs |
|------------|-----|------------|------------|
| 96³ | RTX 6000 Ada | ~1 sec | ~9 min |
| 256³ | RTX 6000 Ada | ~10 sec | ~1.5 hrs |
| 512³ | A100 80GB | ~60 sec | ~8 hrs |

### Inference Time (single image)

| Image Size | GPU | Diffusion (10 steps) | VAE Decode | Total |
|------------|-----|---------------------|------------|-------|
| 96³ | RTX 6000 Ada | 0.5 sec | 0.3 sec | ~1 sec |
| 256³ | RTX 6000 Ada | 3 sec | 2 sec | ~5 sec |
| 512³ | A100 80GB | 15 sec | 10 sec | ~30 sec |

## Data Requirements

### Paired MR-CT Data (Required)

This model requires **paired and spatially registered** MR and CT images:

- **Same patient**: MR and CT must be from the same individual
- **Registered**: Images must be spatially aligned (same coordinate system)
- **Similar FOV**: Both modalities should cover the same anatomical region
- **Same dimensions**: The images should have same dimensions

#### Why Paired Data?

The ControlNet learns a supervised mapping: given MR input X, produce CT output Y. During training, it compares the generated CT with the ground truth CT using L1 loss. Without paired data, there's no ground truth to compare against.

#### Alternatives for Unpaired Data

If you only have unpaired MR and CT datasets, consider:
- **CycleGAN**: Unsupervised image-to-image translation
- **UNIT**: Unsupervised image translation with shared latent space
- **Contrastive Unpaired Translation (CUT)**: Patch-based contrastive learning

These approaches don't leverage the pre-trained MAISI model but can work with unpaired data.

## Step-by-Step Training on Larger Datasets

### Step 1: Organize Your Data

Follow the same structure as the sample data. Each patient should have a folder containing registered MR and CT images:

```
data/
├── patient_001/          # Sample data (included)
│   ├── mr_T1.nii.gz
│   └── ct.nii.gz
├── patient_002/          # Add your own data
│   ├── mr_T1.nii.gz
│   └── ct.nii.gz
├── patient_003/
│   ├── mr_T1.nii.gz
│   └── ct.nii.gz
└── ...
```

**Requirements:**
- MR and CT must be spatially registered (same coordinate system)
- NIfTI format (`.nii` or `.nii.gz` both supported)
- Any image size (will be resampled during preprocessing)

### Step 2: Prepare Data

```bash
python run.py prepare --data_dir ./data --output_dir ./data/training
```

This will:
- Find all `patient_XXX` folders in `--data_dir`
- Read original image dimensions (automatically rounded to multiples of 4 for VAE compatibility)
- Encode CT images to VAE latent space (for training targets)
- Copy original MR images to the output directory (for ControlNet conditioning)
- Generate `datalist.json` with 5-fold cross-validation splits

**Optional:** To resample all images to a specific size:
```bash
python run.py prepare --data_dir ./data --output_dir ./data/training --target_dim 256 256 256
```

### Step 3: Train

```bash
python run.py train --epochs 1000 --lr 5e-4 --batch_size 1
```

Options:
- `--epochs`: Number of training epochs (default: 1000)
- `--lr`: Learning rate (default: 5e-4)
- `--batch_size`: Batch size (default: 1, increase if GPU memory allows)
- `--num_gpus`: Number of GPUs for distributed training (default: 1)

### Step 4: Inference

```bash
# Using sample data
python run.py infer --input ./data/patient_001/mr_T1.nii.gz --output ./outputs/synthetic_ct_from_mr.nii.gz --gt_ct ./data/patient_001/ct.nii.gz

# Or for your own data (without ground truth comparison)
python run.py infer --input ./data/patient_XXX/mr_T1.nii.gz --output ./outputs/synthetic_ct_from_mr.nii.gz
```

### Training Tips for Large Datasets

1. **Data Augmentation**: Add random flips, rotations, and intensity shifts
2. **Learning Rate Schedule**: Use cosine annealing or reduce on plateau
3. **Validation**: Monitor validation loss to prevent overfitting
4. **Checkpointing**: Model saves best checkpoint automatically
5. **Multi-GPU**: Set `num_gpus > 1` for distributed training

### Recommended Dataset Sizes

| Dataset Size | Expected Quality | Training Time (A100) |
|--------------|------------------|---------------------|
| 10-50 pairs | Proof of concept | 1-2 hours |
| 100-500 pairs | Good generalization | 4-12 hours |
| 1000+ pairs | Production quality | 1-3 days |

### Compute Requirements for Production Training

> **Important:** Training a generalizable MR-to-CT model requires significant compute resources. The single-GPU overfitting test in this tutorial is only for pipeline validation.

For reference, the original MAISI ControlNet was trained on:
- **8× NVIDIA A100 80GB GPUs**
- **10,000 optimization steps**
- **~6,300 CT volumes**

For MR-to-CT production training, expect similar requirements:

| Scale | Hardware | Batch Size | Training Time |
|-------|----------|------------|---------------|
| **Proof of concept** | 1× RTX 3090/4090 (24GB) | 1-2 | Hours |
| **Research quality** | 1-2× A100 40GB | 2-4 | Days |
| **Production quality** | 4-8× A100 80GB | 8-16 | Days |

**Why large compute is needed:**
- Large 3D medical images (512³) require significant memory
- Diffusion models need many optimization steps to converge
- Batch size affects gradient stability and convergence
- Multi-GPU training enables larger effective batch sizes

**Tips for limited compute:**
- Start with smaller image patches (256³ instead of 512³)
- Use gradient accumulation to simulate larger batch sizes
- Train for more epochs with smaller batch size (slower but works)
- Use mixed precision (FP16) to reduce memory usage

## Output Files

After running training and inference, the following outputs are generated:

### Trained Models (`models/`)
| File | Description |
|------|-------------|
| `controlnet_mr2ct_best.pt` | Best model checkpoint (lowest validation loss) |
| `controlnet_mr2ct_current.pt` | Latest model checkpoint |

### Training Logs (`outputs/tfevent/`)
| File | Description |
|------|-------------|
| `controlnet_mr2ct/` | TensorBoard logs (view with `tensorboard --logdir outputs/tfevent`) |

### Inference Results (`outputs/`)
| File | Description |
|------|-------------|
| `synthetic_ct_from_mr.nii.gz` | Generated CT image in NIfTI format (Hounsfield Units) |
| `synthetic_ct_from_mr.png` | Side-by-side comparison of MR input, synthetic CT, and ground truth CT (if provided) |

### Preprocessed Data (`data/training/`)
| File | Description |
|------|-------------|
| `mr_T1.nii.gz` | Original MR image (copied from patient folder, used as ControlNet conditioning input) |
| `mr_T1_emb.nii.gz` | MR image encoded to VAE latent space (generated but not used for training) |
| `ct_emb.nii.gz` | CT image encoded to VAE latent space (4 channels, used as training target) |
| `datalist.json` | JSON file listing all training samples with metadata |

## Limitations

1. **Requires paired data**: Cannot train on unpaired MR/CT datasets
2. **Registration quality**: Output quality depends on MR-CT registration accuracy
3. **Domain shift**: May not generalize well to different MR sequences or scanners
4. **Bone detail**: CT bone detail may be limited by MR signal characteristics

## Citation

If you use this work, please cite the original MAISI paper:

```bibtex
@article{he2024maisi,
  title={MAISI: Medical AI for Synthetic Imaging},
  author={He, Pengfei and others},
  journal={arXiv preprint arXiv:2409.11169},
  year={2024}
}
```

## License

See LICENSE.weights for model weights license.
