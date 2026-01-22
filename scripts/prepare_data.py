# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Data preparation script for MR-to-CT ControlNet training.

This script encodes paired MR and CT images into latent embeddings 
using the pre-trained VAE, which are then used for training the
MR-to-CT ControlNet.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers.inferer import SlidingWindowInferer
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    Resized,
    ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd,
)

from .diff_model_setting import load_config, setup_logging
from .utils import define_instance, dynamic_infer


def round_number(number: int, base_number: int = 4) -> int:
    """Round the number to the nearest multiple of the base number."""
    new_number = max(round(float(number) / float(base_number)), 1.0) * float(base_number)
    return int(new_number)


def create_mr_transform(target_dim=None):
    """Create transforms for MR images."""
    base_transforms = [
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        EnsureTyped(keys=["image"], dtype=torch.float32),
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.0, upper=99.5, b_min=0.0, b_max=1, clip=False),
    ]
    if target_dim is not None:
        base_transforms.append(Resized(keys=["image"], spatial_size=target_dim, mode="trilinear"))
    return Compose(base_transforms)


def create_ct_transform(target_dim=None):
    """Create transforms for CT images."""
    base_transforms = [
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        EnsureTyped(keys=["image"], dtype=torch.float32),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True),
    ]
    if target_dim is not None:
        base_transforms.append(Resized(keys=["image"], spatial_size=target_dim, mode="trilinear"))
    return Compose(base_transforms)


def encode_image(image_tensor, autoencoder, device, sliding_window_size=[64, 64, 64], overlap=0.4):
    """
    Encode an image to latent space using the VAE encoder.
    
    Args:
        image_tensor: Input image tensor [1, 1, X, Y, Z]
        autoencoder: The autoencoder model
        device: Device to run on
        sliding_window_size: Size of sliding window for encoding
        overlap: Overlap for sliding window inference
        
    Returns:
        Latent embedding tensor
    """
    with torch.no_grad(), torch.amp.autocast("cuda"):
        inferer = SlidingWindowInferer(
            roi_size=sliding_window_size,
            sw_batch_size=1,
            progress=True,
            mode="gaussian",
            overlap=overlap,
            sw_device=device,
            device=device,
        )
        z = dynamic_infer(inferer, autoencoder.encode_stage_2_inputs, image_tensor)
    return z


def prepare_mr2ct_training_data(
    mr_path: str,
    ct_path: str,
    output_dir: str,
    autoencoder,
    device,
    target_dim=None,
    sliding_window_size=[64, 64, 64],
    logger=None,
):
    """
    Prepare a single MR-CT pair for training.
    
    Args:
        mr_path: Path to MR image
        ct_path: Path to CT image
        output_dir: Output directory for embeddings
        autoencoder: VAE model
        device: Device to run on
        target_dim: Target dimension (optional, if None uses rounded original dim)
        sliding_window_size: Size of sliding window for encoding
        logger: Logger instance
        
    Returns:
        Dictionary with paths and metadata for the training JSON
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # First, get the original dimensions
    mr_loader = Compose([LoadImaged(keys=["image"]), EnsureChannelFirstd(keys=["image"])])
    mr_data = mr_loader({"image": mr_path})
    original_dim = list(mr_data["image"].shape[1:])  # [X, Y, Z]
    
    # Calculate target dimension (round to multiple of 4 for VAE compatibility)
    if target_dim is None:
        target_dim = tuple(round_number(d, 4) for d in original_dim)
    
    logger.info(f"Original MR dimension: {original_dim}")
    logger.info(f"Target dimension: {target_dim}")
    
    # Get spacing from original image
    nii = nib.load(mr_path)
    spacing = list(nii.header.get_zooms()[:3])
    affine = nii.affine
    logger.info(f"Spacing: {spacing}")
    
    # Create transforms
    mr_transform = create_mr_transform(target_dim)
    ct_transform = create_ct_transform(target_dim)
    
    # Process MR image
    logger.info(f"Processing MR image: {mr_path}")
    mr_data = mr_transform({"image": mr_path})
    mr_image = mr_data["image"].unsqueeze(0).to(device)
    logger.info(f"MR image shape after transform: {mr_image.shape}")
    
    mr_latent = encode_image(mr_image, autoencoder, device, sliding_window_size)
    logger.info(f"MR latent shape: {mr_latent.shape}")
    
    # Process CT image
    logger.info(f"Processing CT image: {ct_path}")
    ct_data = ct_transform({"image": ct_path})
    ct_image = ct_data["image"].unsqueeze(0).to(device)
    logger.info(f"CT image shape after transform: {ct_image.shape}")
    
    ct_latent = encode_image(ct_image, autoencoder, device, sliding_window_size)
    logger.info(f"CT latent shape: {ct_latent.shape}")
    
    # Save embeddings
    mr_basename = Path(mr_path).stem.replace('.nii', '')
    ct_basename = Path(ct_path).stem.replace('.nii', '')
    
    mr_emb_filename = f"{mr_basename}_emb.nii.gz"
    ct_emb_filename = f"{ct_basename}_emb.nii.gz"
    
    mr_emb_path = os.path.join(output_dir, mr_emb_filename)
    ct_emb_path = os.path.join(output_dir, ct_emb_filename)
    
    # Convert to numpy and save (latent shape is [1, 4, X/4, Y/4, Z/4])
    mr_latent_np = mr_latent.squeeze().cpu().numpy().transpose(1, 2, 3, 0)  # [X/4, Y/4, Z/4, 4]
    ct_latent_np = ct_latent.squeeze().cpu().numpy().transpose(1, 2, 3, 0)  # [X/4, Y/4, Z/4, 4]
    
    # Adjust affine for latent space (4x downsampling)
    latent_affine = affine.copy()
    latent_affine[:3, :3] *= 4  # Scale the spacing
    
    nib.save(nib.Nifti1Image(np.float32(mr_latent_np), affine=latent_affine), mr_emb_path)
    nib.save(nib.Nifti1Image(np.float32(ct_latent_np), affine=latent_affine), ct_emb_path)
    
    logger.info(f"Saved MR embedding to: {mr_emb_path}")
    logger.info(f"Saved CT embedding to: {ct_emb_path}")
    
    return {
        "mr_image": mr_emb_filename,
        "ct_image": ct_emb_filename,
        "dim": list(target_dim),
        "spacing": spacing,
    }


@torch.inference_mode()
def main(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    input_json: str = None,
    mr_path: str = None,
    ct_path: str = None,
    output_dir: str = None,
    output_json: str = None,
    target_dim: tuple = None,
):
    """
    Main function to prepare MR-CT training data.
    
    Can be run in two modes:
    1. Single pair mode: Provide mr_path and ct_path directly
    2. Batch mode: Provide input_json with list of MR-CT pairs
    
    Input JSON format for batch mode:
    {
        "pairs": [
            {"mr": "path/to/mr.nii", "ct": "path/to/ct.nii", "fold": 0},
            ...
        ]
    }
    """
    logger = setup_logging("prepare_data")
    
    # Load config
    args = load_config(env_config_path, model_config_path, model_def_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load autoencoder
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    checkpoint_autoencoder = torch.load(args.trained_autoencoder_path)
    if "unet_state_dict" in checkpoint_autoencoder.keys():
        checkpoint_autoencoder = checkpoint_autoencoder["unet_state_dict"]
    autoencoder.load_state_dict(checkpoint_autoencoder)
    autoencoder.eval()
    logger.info(f"Loaded autoencoder from: {args.trained_autoencoder_path}")
    
    # Determine output directory
    if output_dir is None:
        output_dir = args.data_base_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    training_data = []
    
    if input_json is not None:
        # Batch mode
        with open(input_json, "r") as f:
            pairs_data = json.load(f)
        
        for pair in pairs_data["pairs"]:
            result = prepare_mr2ct_training_data(
                mr_path=pair["mr"],
                ct_path=pair["ct"],
                output_dir=output_dir,
                autoencoder=autoencoder,
                device=device,
                target_dim=target_dim,
                logger=logger,
            )
            result["fold"] = pair.get("fold", 1)
            training_data.append(result)
    else:
        # Single pair mode
        if mr_path is None or ct_path is None:
            raise ValueError("Either input_json or both mr_path and ct_path must be provided")
        
        result = prepare_mr2ct_training_data(
            mr_path=mr_path,
            ct_path=ct_path,
            output_dir=output_dir,
            autoencoder=autoencoder,
            device=device,
            target_dim=target_dim,
            logger=logger,
        )
        result["fold"] = 1  # Default to training fold
        training_data.append(result)
    
    # Save output JSON
    if output_json is None:
        output_json = os.path.join(output_dir, "mr2ct_datalist.json")
    
    output_data = {"training": training_data}
    with open(output_json, "w") as f:
        json.dump(output_data, f, indent=4)
    
    logger.info(f"Saved training data list to: {output_json}")
    logger.info(f"Total training pairs: {len(training_data)}")
    
    return output_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MR-CT training data")
    parser.add_argument(
        "-e", "--env_config_path",
        type=str,
        default="./configs/environment_maisi_controlnet_train_mr2ct.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "-c", "--model_config_path",
        type=str,
        default="./configs/config_maisi_controlnet_train_mr2ct.json",
        help="Path to model configuration file",
    )
    parser.add_argument(
        "-t", "--model_def_path",
        type=str,
        default="./configs/config_network_mr2ct.json",
        help="Path to model definition file",
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="Path to JSON file with MR-CT pairs (for batch processing)",
    )
    parser.add_argument(
        "--mr_path",
        type=str,
        default=None,
        help="Path to MR image (for single pair processing)",
    )
    parser.add_argument(
        "--ct_path",
        type=str,
        default=None,
        help="Path to CT image (for single pair processing)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for embeddings",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--target_dim",
        type=int,
        nargs=3,
        default=None,
        help="Target dimension (X Y Z), e.g., --target_dim 96 96 96",
    )

    args = parser.parse_args()
    
    target_dim = tuple(args.target_dim) if args.target_dim else None
    
    main(
        env_config_path=args.env_config_path,
        model_config_path=args.model_config_path,
        model_def_path=args.model_def_path,
        input_json=args.input_json,
        mr_path=args.mr_path,
        ct_path=args.ct_path,
        output_dir=args.output_dir,
        output_json=args.output_json,
        target_dim=target_dim,
    )
