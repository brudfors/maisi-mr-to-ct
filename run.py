#!/usr/bin/env python
"""
MR-to-CT Image Translation using MAISI ControlNet

This script provides a command-line interface for:
1. Preparing training data (encoding MR/CT pairs to latent space)
2. Training the MR-to-CT ControlNet
3. Running inference to generate CT from MR

Usage:
    # Prepare data
    python run.py prepare --data_dir ./data --output_dir ./data/training

    # Train
    python run.py train --epochs 1000 --lr 5e-4

    # Inference (generates NIfTI + comparison PNG)
    python run.py infer --input ./data/patient_001/mr_T1.nii.gz --output ./outputs/synthetic_ct.nii.gz

    # Inference with ground truth CT for comparison metrics
    python run.py infer --input ./mr.nii.gz --output ./synth_ct.nii.gz --gt_ct ./gt_ct.nii.gz

    # Run all (prepare + train + infer on sample data)
    python run.py all
"""

import argparse
import json
import os
import shutil
import sys

import torch


def download_models():
    """Download pre-trained models if not present."""
    from scripts.download_model_data import download_model_data
    
    model_dir = "./models"
    if not os.path.exists(os.path.join(model_dir, "autoencoder_v1.pt")):
        print("Downloading pre-trained models...")
        download_model_data("rflow-ct", ".", model_only=True)
        print("Models downloaded successfully!")
    else:
        print("Pre-trained models already present.")


def prepare_data(data_dir: str, output_dir: str, target_dim: tuple = None):
    """Prepare training data by encoding MR/CT pairs to latent space."""
    from scripts.diff_model_setting import setup_logging, load_config
    from scripts.utils import define_instance
    from scripts.prepare_data import prepare_mr2ct_training_data
    
    logger = setup_logging("mr2ct.prepare")
    os.makedirs(output_dir, exist_ok=True)
    
    # Download models if needed
    download_models()
    
    # Load autoencoder
    logger.info("Loading autoencoder...")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Create minimal config for autoencoder
    with open("./configs/config_network.json", "r") as f:
        model_def = json.load(f)
    
    from monai.bundle import ConfigParser
    parser = ConfigParser()
    parser.update(model_def)
    autoencoder = parser.get_parsed_content("autoencoder_def", instantiate=True).to(device)
    
    checkpoint = torch.load("./models/autoencoder_v1.pt", map_location=device)
    if "unet_state_dict" in checkpoint:
        checkpoint = checkpoint["unet_state_dict"]
    autoencoder.load_state_dict(checkpoint)
    autoencoder.eval()
    
    # Find all patient folders
    patient_dirs = sorted([d for d in os.listdir(data_dir) 
                          if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("patient")])
    
    if not patient_dirs:
        logger.error(f"No patient folders found in {data_dir}")
        logger.error("Expected structure: data/patient_XXX/mr_T1.nii.gz and ct.nii.gz")
        return
    
    results = []
    for i, patient_id in enumerate(patient_dirs):
        patient_path = os.path.join(data_dir, patient_id)
        
        # Find MR and CT files
        mr_files = [f for f in os.listdir(patient_path) if 'mr' in f.lower() and f.endswith(('.nii', '.nii.gz'))]
        ct_files = [f for f in os.listdir(patient_path) if 'ct' in f.lower() and f.endswith(('.nii', '.nii.gz'))]
        
        if not mr_files or not ct_files:
            logger.warning(f"Skipping {patient_id}: missing MR or CT file")
            continue
        
        mr_path = os.path.join(patient_path, mr_files[0])
        ct_path = os.path.join(patient_path, ct_files[0])
        
        logger.info(f"Processing {patient_id} ({i+1}/{len(patient_dirs)})")
        
        # Prepare training data (encode CT to latent, copy MR)
        result = prepare_mr2ct_training_data(
            mr_path=mr_path,
            ct_path=ct_path,
            output_dir=output_dir,
            autoencoder=autoencoder,
            device=device,
            target_dim=target_dim,
            logger=logger,
        )
        
        # Copy original MR to output dir for training
        mr_dest = os.path.join(output_dir, os.path.basename(mr_path))
        if not os.path.exists(mr_dest):
            shutil.copy(mr_path, mr_dest)
        
        # Use original MR (not embedding) for training
        result_clean = {
            "mr_image": os.path.basename(mr_path),
            "ct_image": result["ct_image"],
            "dim": [int(x) for x in result["dim"]],
            "spacing": [float(x) for x in result["spacing"]],
            "fold": i % 5,  # 5-fold cross-validation
        }
        results.append(result_clean)
    
    # Save datalist
    datalist = {"training": results}
    datalist_path = os.path.join(output_dir, "datalist.json")
    with open(datalist_path, "w") as f:
        json.dump(datalist, f, indent=4)
    
    logger.info(f"Prepared {len(results)} samples")
    logger.info(f"Datalist saved to: {datalist_path}")


def train(epochs: int = None, lr: float = None, batch_size: int = None, 
          data_dir: str = "./data/training", num_gpus: int = 1):
    """Train the MR-to-CT ControlNet."""
    from scripts.train import train as train_controlnet_mr2ct
    from scripts.diff_model_setting import setup_logging
    
    logger = setup_logging("mr2ct.train")
    
    # Download models if needed
    download_models()
    
    # Check if training data exists
    datalist_path = os.path.join(data_dir, "datalist.json")
    if not os.path.exists(datalist_path):
        logger.error(f"Training data not found at {datalist_path}")
        logger.error("Run 'python run.py prepare' first")
        return
    
    # Load existing config if present, otherwise use defaults
    train_config_path = "./configs/config_train.json"
    if os.path.exists(train_config_path):
        with open(train_config_path, "r") as f:
            train_config = json.load(f)
    else:
        train_config = {
            "controlnet_train": {
                "batch_size": 1,
                "cache_rate": 1.0,
                "fold": 0,
                "lr": 5e-4,
                "n_epochs": 1000,
                "weighted_loss_label": [],
                "weighted_loss": 1
            },
            "controlnet_infer": {
                "num_inference_steps": 10,
                "autoencoder_sliding_window_infer_size": [64, 64, 64],
                "autoencoder_sliding_window_infer_overlap": 0.4
            }
        }
    
    # Override with CLI arguments if provided
    if epochs is not None:
        train_config["controlnet_train"]["n_epochs"] = epochs
    if lr is not None:
        train_config["controlnet_train"]["lr"] = lr
    if batch_size is not None:
        train_config["controlnet_train"]["batch_size"] = batch_size
    
    os.makedirs("./configs", exist_ok=True)
    with open(train_config_path, "w") as f:
        json.dump(train_config, f, indent=4)
    
    # Load existing env config if present, otherwise use defaults
    env_config_path = "./configs/config_environment.json"
    if os.path.exists(env_config_path):
        with open(env_config_path, "r") as f:
            env_config = json.load(f)
        # Update data paths (these may change between runs)
        env_config["data_base_dir"] = data_dir
        env_config["json_data_list"] = datalist_path
    else:
        env_config = {
            "model_dir": "./models/",
            "output_dir": "./outputs",
            "tfevent_path": "./outputs/tfevent",
            "trained_autoencoder_path": "./models/autoencoder_v1.pt",
            "trained_diffusion_path": "./models/diff_unet_3d_rflow-ct.pt",
            "existing_ckpt_filepath": None,
            "exp_name": "controlnet_mr2ct",
            "data_base_dir": data_dir,
            "json_data_list": datalist_path,
            "trained_controlnet_path": "./models/controlnet_mr2ct_current.pt"
        }
    
    with open(env_config_path, "w") as f:
        json.dump(env_config, f, indent=4)
    
    # Log actual values being used
    actual_epochs = train_config["controlnet_train"]["n_epochs"]
    actual_lr = train_config["controlnet_train"]["lr"]
    actual_batch_size = train_config["controlnet_train"]["batch_size"]
    logger.info(f"Training with {actual_epochs} epochs, lr={actual_lr}, batch_size={actual_batch_size}")
    
    train_controlnet_mr2ct(
        env_config_path=env_config_path,
        model_config_path=train_config_path,
        model_def_path="./configs/config_network.json",
        num_gpus=num_gpus
    )
    
    logger.info("Training completed!")


def infer(input_path: str, output_path: str = None, num_inference_steps: int = 10, 
          gt_ct_path: str = None, save_png: bool = True):
    """Run inference to generate CT from MR."""
    import nibabel as nib
    import numpy as np
    from scripts.diff_model_setting import setup_logging, load_config
    from scripts.utils import define_instance
    from scripts.infer import mr2ct_sample_one_image
    from monai.networks.utils import copy_model_state
    
    logger = setup_logging("mr2ct.infer")
    
    # Download models if needed
    download_models()
    
    # Check for trained ControlNet
    controlnet_path = "./models/controlnet_mr2ct_best.pt"
    if not os.path.exists(controlnet_path):
        controlnet_path = "./models/controlnet_mr2ct_current.pt"
    if not os.path.exists(controlnet_path):
        logger.error("No trained ControlNet found. Run training first.")
        return
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load configs
    args = load_config(
        "./configs/config_environment.json",
        "./configs/config_train.json",
        "./configs/config_network.json"
    )
    
    # Load models
    logger.info("Loading models...")
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    checkpoint = torch.load(args.trained_autoencoder_path, map_location=device)
    if "unet_state_dict" in checkpoint:
        checkpoint = checkpoint["unet_state_dict"]
    autoencoder.load_state_dict(checkpoint)
    autoencoder.eval()
    
    unet = define_instance(args, "diffusion_unet_def").to(device)
    checkpoint_unet = torch.load(args.trained_diffusion_path, map_location=device, weights_only=False)
    unet.load_state_dict(checkpoint_unet["unet_state_dict"], strict=False)
    scale_factor = checkpoint_unet["scale_factor"].to(device)
    unet.eval()
    
    controlnet = define_instance(args, "controlnet_def").to(device)
    copy_model_state(controlnet, unet.state_dict())
    checkpoint_cn = torch.load(controlnet_path, map_location=device, weights_only=False)
    controlnet.load_state_dict(checkpoint_cn["controlnet_state_dict"], strict=False)
    controlnet.eval()
    logger.info(f"Loaded ControlNet from {controlnet_path}")
    
    noise_scheduler = define_instance(args, "noise_scheduler")
    
    # Load and preprocess MR image
    logger.info(f"Loading MR image: {input_path}")
    mr_nii = nib.load(input_path)
    mr_data = mr_nii.get_fdata()
    
    # Normalize MR
    mr_data = (mr_data - np.percentile(mr_data, 0)) / (np.percentile(mr_data, 99.5) - np.percentile(mr_data, 0) + 1e-8)
    mr_data = np.clip(mr_data, 0, 1)
    
    mr_image = torch.from_numpy(mr_data).float().unsqueeze(0).unsqueeze(0).to(device)
    logger.info(f"MR image shape: {mr_image.shape}")
    
    # Set parameters
    spacing = list(mr_nii.header.get_zooms()[:3])
    spacing_tensor = torch.FloatTensor(spacing).unsqueeze(0).to(device) * 100
    output_size = mr_data.shape
    latent_shape = (4, output_size[0]//4, output_size[1]//4, output_size[2]//4)
    
    # Generate CT
    logger.info("Generating CT from MR...")
    synthetic_ct = mr2ct_sample_one_image(
        autoencoder=autoencoder,
        diffusion_unet=unet,
        controlnet=controlnet,
        noise_scheduler=noise_scheduler,
        scale_factor=scale_factor,
        device=device,
        mr_image=mr_image,
        spacing_tensor=spacing_tensor,
        latent_shape=latent_shape,
        output_size=output_size,
        num_inference_steps=num_inference_steps,
        autoencoder_sliding_window_infer_size=[64, 64, 64],
        autoencoder_sliding_window_infer_overlap=0.4,
    )
    
    # Save result
    if output_path is None:
        output_path = input_path.replace('.nii', '_synthetic_ct.nii')
        if output_path == input_path:
            output_path = "./outputs/synthetic_ct.nii.gz"
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    synth_data = synthetic_ct.squeeze().cpu().numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(synth_data, mr_nii.affine), output_path)
    logger.info(f"Saved synthetic CT to: {output_path}")
    
    # Generate comparison PNG
    if save_png:
        png_path = output_path.replace('.nii.gz', '.png').replace('.nii', '.png')
        if png_path == output_path:
            png_path = output_path + ".png"
        
        try:
            import matplotlib.pyplot as plt
            
            # Load ground truth CT if provided
            if gt_ct_path and os.path.exists(gt_ct_path):
                gt_nii = nib.load(gt_ct_path)
                gt_data = gt_nii.get_fdata()
                n_cols = 3
            else:
                gt_data = None
                n_cols = 2
            
            # Get middle slices
            mid_slice = synth_data.shape[2] // 2
            
            fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
            
            # MR image (reload original for display)
            mr_display = nib.load(input_path).get_fdata()
            axes[0].imshow(mr_display[:, :, mid_slice].T, cmap='gray', origin='lower')
            axes[0].set_title('Input MR')
            axes[0].axis('off')
            
            # Synthetic CT
            axes[1].imshow(synth_data[:, :, mid_slice].T, cmap='gray', origin='lower', 
                          vmin=-1000, vmax=1000)
            axes[1].set_title('Synthetic CT')
            axes[1].axis('off')
            
            # Ground truth CT if available
            if gt_data is not None:
                axes[2].imshow(gt_data[:, :, mid_slice].T, cmap='gray', origin='lower',
                              vmin=-1000, vmax=1000)
                axes[2].set_title('Ground Truth CT')
                axes[2].axis('off')
                
                # Calculate metrics
                mask = gt_data > -900
                mae = np.mean(np.abs(synth_data[mask] - gt_data[mask]))
                corr = np.corrcoef(synth_data[mask].flatten(), gt_data[mask].flatten())[0, 1]
                fig.suptitle(f'MAE: {mae:.1f} HU | Correlation: {corr:.3f}', fontsize=12)
            
            plt.tight_layout()
            plt.savefig(png_path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved comparison PNG to: {png_path}")
        except ImportError:
            logger.warning("matplotlib not installed, skipping PNG generation")
        except Exception as e:
            logger.warning(f"Failed to generate PNG: {e}")
    
    return output_path


def run_all():
    """Run complete pipeline on sample data."""
    from scripts.diff_model_setting import setup_logging
    
    logger = setup_logging("mr2ct.all")
    
    # Check sample data exists
    sample_mr = "./data/patient_001/mr_T1.nii.gz"
    sample_ct = "./data/patient_001/ct.nii.gz"
    
    if not os.path.exists(sample_mr) or not os.path.exists(sample_ct):
        logger.error("Sample data not found!")
        logger.error(f"Expected: {sample_mr} and {sample_ct}")
        return
    
    logger.info("=" * 60)
    logger.info("Running complete MR-to-CT pipeline on sample data")
    logger.info("=" * 60)
    
    # Step 1: Prepare data (uses original image dimensions)
    logger.info("\n[Step 1/3] Preparing training data...")
    prepare_data(
        data_dir="./data",
        output_dir="./data/training",
    )
    
    # Step 2: Train (uses config file values, or defaults if no config exists)
    logger.info("\n[Step 2/3] Training ControlNet...")
    train()
    
    # Step 3: Inference
    logger.info("\n[Step 3/3] Running inference...")
    output_path = infer(
        input_path=sample_mr,
        output_path="./outputs/synthetic_ct_from_mr.nii.gz",
        gt_ct_path=sample_ct,  # Include ground truth for comparison PNG
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline completed!")
    logger.info(f"Output: {output_path}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="MR-to-CT Image Translation using MAISI ControlNet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline on sample data
  python run.py all

  # Prepare training data
  python run.py prepare --data_dir ./data --output_dir ./data/training

  # Train model
  python run.py train --epochs 1000 --lr 5e-4

  # Run inference (generates NIfTI + comparison PNG)
  python run.py infer --input ./data/patient_001/mr_T1.nii.gz --output ./outputs/synthetic_ct.nii.gz

  # Inference with ground truth for metrics
  python run.py infer --input ./mr.nii.gz --gt_ct ./ct.nii.gz
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Prepare command
    prepare_parser = subparsers.add_parser("prepare", help="Prepare training data")
    prepare_parser.add_argument("--data_dir", type=str, default="./data",
                                help="Directory containing patient folders (default: ./data)")
    prepare_parser.add_argument("--output_dir", type=str, default="./data/training",
                                help="Output directory for prepared data (default: ./data/training)")
    prepare_parser.add_argument("--target_dim", type=int, nargs=3, default=None,
                                help="Target dimensions for resampling (default: use original dimensions, rounded to multiples of 4)")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train ControlNet")
    train_parser.add_argument("--epochs", type=int, default=None,
                              help="Number of training epochs (default: from config or 1000)")
    train_parser.add_argument("--lr", type=float, default=None,
                              help="Learning rate (default: from config or 5e-4)")
    train_parser.add_argument("--batch_size", type=int, default=None,
                              help="Batch size (default: from config or 1)")
    train_parser.add_argument("--data_dir", type=str, default="./data/training",
                              help="Training data directory (default: ./data/training)")
    train_parser.add_argument("--num_gpus", type=int, default=1,
                              help="Number of GPUs (default: 1)")
    
    # Infer command
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--input", type=str, required=True,
                              help="Input MR image path")
    infer_parser.add_argument("--output", type=str, default=None,
                              help="Output CT image path (default: auto-generated)")
    infer_parser.add_argument("--gt_ct", type=str, default=None,
                              help="Ground truth CT for comparison (optional)")
    infer_parser.add_argument("--steps", type=int, default=10,
                              help="Number of diffusion steps (default: 10)")
    infer_parser.add_argument("--no_png", action="store_true",
                              help="Skip PNG visualization")
    
    # All command
    all_parser = subparsers.add_parser("all", help="Run complete pipeline on sample data")
    
    args = parser.parse_args()
    
    if args.command == "prepare":
        prepare_data(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            target_dim=tuple(args.target_dim) if args.target_dim else None
        )
    elif args.command == "train":
        train(
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            data_dir=args.data_dir,
            num_gpus=args.num_gpus
        )
    elif args.command == "infer":
        infer(
            input_path=args.input,
            output_path=args.output,
            num_inference_steps=args.steps,
            gt_ct_path=args.gt_ct,
            save_png=not args.no_png
        )
    elif args.command == "all":
        run_all()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
