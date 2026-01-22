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
Training script for MR-to-CT ControlNet.

This script trains a ControlNet that takes MR image embeddings as conditioning
to generate CT image embeddings. The architecture reuses the pre-trained 
diffusion model and trains only the ControlNet portion.

Key differences from standard ControlNet training:
- Uses MR latent embeddings (4 channels) as conditioning instead of binary labels (8 channels)
- No binarize_labels() - MR embeddings are used directly
- Data loading expects paired MR and CT embeddings
"""

import argparse
import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from monai.data import CacheDataset, DataLoader, partition_dataset
from monai.networks.utils import copy_model_state
from monai.utils import RankFilter
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from monai.transforms import Compose, EnsureTyped, Lambdad, LoadImaged, Orientationd
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from .utils import define_instance, setup_ddp
from .diff_model_setting import load_config, setup_logging


def compute_model_output_mr2ct(
    ct_latent,
    mr_image,
    noise,
    timesteps,
    noise_scheduler,
    controlnet,
    unet,
    spacing_tensor,
    return_controlnet_blocks=False
):
    """
    Run ControlNet + U-Net to obtain the denoising network output for MR-to-CT generation.

    Pipeline:
      1) Use full-resolution MR image as ControlNet condition (1 channel).
      2) Add noise to CT latent at timesteps via the scheduler.
      3) Pass noisy CT latent and MR condition to ControlNet to get down/mid features.
      4) Pass everything to U-Net to produce model_output.

    Args:
        ct_latent (torch.Tensor):
            CT latent/embedding tensor to be noised. Shape [B, 4, X/4, Y/4, Z/4].
        mr_image (torch.Tensor):
            Full-resolution MR image used as conditioning. Shape [B, 1, X, Y, Z].
        noise (torch.Tensor):
            Noise tensor aligned with ct_latent.
        timesteps (torch.Tensor):
            Diffusion timesteps for the scheduler and networks.
        noise_scheduler:
            Object exposing add_noise(original_samples, noise, timesteps).
        controlnet (torch.nn.Module):
            Control network returning (down_block_res_samples, mid_block_res_sample).
        unet (torch.nn.Module):
            Denoising network that accepts additional residuals from ControlNet.
        spacing_tensor (torch.Tensor):
            Per-sample spacing encoding; passed into U-Net.
        return_controlnet_blocks (bool, optional):
            If True, also return controlnet intermediate features.

    Returns:
        Tuple containing model_output and optionally controlnet features.
    """
    # Use full MR image as controlnet condition (1 channel, full resolution)
    # The conditioning embedding in ControlNet will downsample to match latent
    controlnet_cond = mr_image.float()

    # Create noisy CT latent
    noisy_latent = noise_scheduler.add_noise(original_samples=ct_latent, noise=noise, timesteps=timesteps)

    # Get controlnet output
    controlnet_inputs = {
        "x": noisy_latent,
        "timesteps": timesteps,
        "controlnet_cond": controlnet_cond,
    }
    down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)

    # Get diffusion network output
    unet_inputs = {
        "x": noisy_latent,
        "timesteps": timesteps,
        "spacing_tensor": spacing_tensor,
        "down_block_additional_residuals": down_block_res_samples,
        "mid_block_additional_residual": mid_block_res_sample,
    }
    model_output = unet(**unet_inputs)
    
    if return_controlnet_blocks:
        return model_output, down_block_res_samples, mid_block_res_sample
    else:
        return model_output, None, None


def prepare_dataloader(
    json_data_list: str,
    data_base_dir: str,
    batch_size: int = 1,
    fold: int = 0,
    cache_rate: float = 0.0,
    rank: int = 0,
    world_size: int = 1,
):
    """
    Prepare dataloaders for MR-to-CT training.

    Expects JSON with format:
    {
        "training": [
            {
                "mr_image": "path/to/mr.nii.gz",      # Full MR image (not embedding)
                "ct_image": "path/to/ct_emb.nii.gz", # CT latent embedding
                "dim": [96, 96, 96],
                "spacing": [1.5, 1.5, 1.5],
                "fold": 0
            },
            ...
        ]
    }
    """
    from monai.transforms import ScaleIntensityRangePercentilesd
    
    use_ddp = world_size > 1
    
    with open(json_data_list, "r") as f:
        json_data = json.load(f)["training"]
    
    # Split into train/val based on fold
    list_train = []
    list_valid = []
    for d in json_data:
        d_copy = d.copy()
        d_copy["mr_image"] = os.path.join(data_base_dir, d["mr_image"])
        d_copy["ct_image"] = os.path.join(data_base_dir, d["ct_image"])
        if d["fold"] == fold:
            list_valid.append(d_copy)
        else:
            list_train.append(d_copy)
    
    # Handle single-sample overfitting case: use same data for train and val
    if len(list_train) == 0 and len(list_valid) > 0:
        list_train = list_valid.copy()
    if len(list_valid) == 0 and len(list_train) > 0:
        list_valid = list_train.copy()

    common_transform = [
        LoadImaged(keys=["mr_image", "ct_image"], image_only=True, ensure_channel_first=True),
        Orientationd(keys=["mr_image", "ct_image"], axcodes="RAS"),
        # Normalize MR image to [0, 1]
        ScaleIntensityRangePercentilesd(keys=["mr_image"], lower=0.0, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
        Lambdad(keys="spacing", func=lambda x: x * 1e2),
    ]
    train_transforms = Compose(common_transform)
    val_transforms = Compose(common_transform)

    if use_ddp:
        list_train = partition_dataset(
            data=list_train,
            shuffle=True,
            num_partitions=world_size,
            even_divisible=True,
        )[rank]
        
    train_ds = CacheDataset(data=list_train, transform=train_transforms, cache_rate=cache_rate, num_workers=4)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    
    if use_ddp:
        list_valid = partition_dataset(
            data=list_valid,
            shuffle=False,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]
        
    val_ds = CacheDataset(data=list_valid, transform=val_transforms, cache_rate=cache_rate, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
    
    return train_loader, val_loader


def train(
    env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int
) -> None:
    """
    Train ControlNet for MR-to-CT image translation.
    
    This function trains a ControlNet that uses MR image embeddings as conditioning
    to guide the generation of CT image embeddings from a pre-trained diffusion model.
    """
    # Step 0: configuration
    logger = logging.getLogger("maisi.controlnet_mr2ct.training")
    
    # Whether to use distributed data parallel
    use_ddp = num_gpus > 1
    if use_ddp:
        rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = setup_ddp(rank, world_size)
        logger.addFilter(RankFilter())
    else:
        rank = 0
        world_size = 1
        device = torch.device(f"cuda:{rank}")

    torch.cuda.set_device(device)
    logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
    logger.info(f"World_size: {world_size}")

    args = load_config(env_config_path, model_config_path, model_def_path)

    # Initialize tensorboard writer
    if rank == 0:
        tensorboard_path = os.path.join(args.tfevent_path, args.exp_name)
        Path(tensorboard_path).mkdir(parents=True, exist_ok=True)
        tensorboard_writer = SummaryWriter(tensorboard_path)

    # Step 1: Define diffusion model and controlnet
    unet = define_instance(args, "diffusion_unet_def").to(device)

    # Load trained diffusion model
    if args.trained_diffusion_path is not None:
        if not os.path.exists(args.trained_diffusion_path):
            raise ValueError(f"Please download the trained diffusion unet checkpoint to {args.trained_diffusion_path}.")
        diffusion_model_ckpt = torch.load(args.trained_diffusion_path, map_location=device, weights_only=False)
        unet.load_state_dict(diffusion_model_ckpt["unet_state_dict"], strict=False)
        scale_factor = diffusion_model_ckpt["scale_factor"]
        logger.info(f"Load trained diffusion model from {args.trained_diffusion_path}.")
        logger.info(f"Loaded scale_factor from diffusion model ckpt -> {scale_factor}.")
    else:
        raise ValueError(f"'trained_diffusion_path' in {env_config_path} cannot be null.")

    # Define ControlNet (with 4 input channels for MR conditioning)
    controlnet = define_instance(args, "controlnet_def").to(device)
    
    # Copy weights from the diffusion model to the controlnet
    copy_model_state(controlnet, unet.state_dict())
    
    # Load existing controlnet checkpoint if provided
    if args.existing_ckpt_filepath is not None:
        if os.path.exists(args.existing_ckpt_filepath):
            controlnet.load_state_dict(
                torch.load(args.existing_ckpt_filepath, map_location=device, weights_only=False)["controlnet_state_dict"]
            )
            logger.info(f"Load trained controlnet model from {args.existing_ckpt_filepath}")
        else:
            logger.info(f"Checkpoint {args.existing_ckpt_filepath} not found. Training from scratch.")
    else:
        logger.info("Train controlnet model from scratch.")
    
    # Freeze the parameters of the diffusion model
    for p in unet.parameters():
        p.requires_grad = False

    noise_scheduler = define_instance(args, "noise_scheduler")

    if use_ddp:
        controlnet = DDP(controlnet, device_ids=[device], output_device=rank, find_unused_parameters=True)

    # Set data loader
    train_loader, val_loader = prepare_dataloader(
        json_data_list=args.json_data_list,
        data_base_dir=args.data_base_dir,
        rank=rank,
        world_size=world_size,
        batch_size=args.controlnet_train["batch_size"],
        cache_rate=args.controlnet_train["cache_rate"],
        fold=args.controlnet_train["fold"],
    )
    
    logger.info(f"Training samples: {len(train_loader.dataset)}, Validation samples: {len(val_loader.dataset)}")

    # Step 2: Training config
    optimizer = torch.optim.AdamW(params=controlnet.parameters(), lr=args.controlnet_train["lr"])
    total_steps = (args.controlnet_train["n_epochs"] * len(train_loader.dataset)) / args.controlnet_train["batch_size"]
    logger.info(f"Total number of training steps: {total_steps}.")

    lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)

    # Step 3: Training loop
    n_epochs = args.controlnet_train["n_epochs"]
    scaler = GradScaler("cuda")
    total_step = 0
    best_loss = 1e4

    controlnet.train()
    unet.eval()
    prev_time = time.time()
    
    for epoch in range(n_epochs):
        epoch_loss_ = 0
        for step, batch in enumerate(train_loader):
            # Get CT latent embedding, scale by the provided scale_factor
            ct_latent = batch["ct_image"].to(device) * scale_factor
            # Get full MR image (normalized to [0,1], NOT scaled by scale_factor)
            mr_image = batch["mr_image"].to(device)
            
            # Get spacing
            spacing_tensor = batch["spacing"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=True):
                # Randomly sample noise
                noise_shape = list(ct_latent.shape)
                noise = torch.randn(noise_shape, dtype=ct_latent.dtype).to(device)
                
                # Randomly sample timesteps
                if isinstance(noise_scheduler, RFlowScheduler):
                    timesteps = noise_scheduler.sample_timesteps(ct_latent)
                else:
                    timesteps = torch.randint(
                        0, noise_scheduler.num_train_timesteps, (ct_latent.shape[0],), device=ct_latent.device
                    ).long()
                
                # Compute model output
                model_output, _, _ = compute_model_output_mr2ct(
                    ct_latent, mr_image, noise, timesteps, noise_scheduler,
                    controlnet, unet,
                    spacing_tensor,
                    return_controlnet_blocks=False
                )

                # Compute target based on prediction type
                if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                    model_gt = noise
                elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                    model_gt = ct_latent
                elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                    model_gt = ct_latent - noise
                else:
                    raise ValueError(
                        f"noise scheduler prediction type must be one of: "
                        f"{DDPMPredictionType.EPSILON}, {DDPMPredictionType.SAMPLE}, {DDPMPredictionType.V_PREDICTION}"
                    )

                loss = F.l1_loss(model_output.float(), model_gt.float())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            total_step += 1

            if rank == 0:
                tensorboard_writer.add_scalar(
                    "train/train_controlnet_loss_iter", loss.detach().cpu().item(), total_step
                )
                batches_done = step + 1
                batches_left = len(train_loader) - batches_done
                time_left = timedelta(seconds=batches_left * (time.time() - prev_time))
                prev_time = time.time()
                logger.info(
                    "\r[Epoch %d/%d] [Batch %d/%d] [LR: %.8f] [loss: %.4f] ETA: %s "
                    % (
                        epoch + 1,
                        n_epochs,
                        step + 1,
                        len(train_loader),
                        lr_scheduler.get_last_lr()[0],
                        loss.detach().cpu().item(),
                        time_left,
                    )
                )
            epoch_loss_ += loss.detach()

        epoch_loss = epoch_loss_ / (step + 1)

        if use_ddp:
            dist.barrier()
            dist.all_reduce(epoch_loss, op=torch.distributed.ReduceOp.AVG)

        if rank == 0:
            tensorboard_writer.add_scalar("train/train_controlnet_loss_epoch", epoch_loss.cpu().item(), total_step)
            
            # Save controlnet only on master GPU (rank 0)
            controlnet_state_dict = controlnet.module.state_dict() if world_size > 1 else controlnet.state_dict()
            torch.save(
                {
                    "epoch": epoch + 1,
                    "loss": epoch_loss,
                    "controlnet_state_dict": controlnet_state_dict,
                    "scale_factor": scale_factor,
                },
                f"{args.model_dir}/{args.exp_name}_current.pt",
            )
            logger.info(f"Save trained model to {args.model_dir}/{args.exp_name}_current.pt")

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                logger.info(f"Best loss -> {best_loss}.")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "loss": best_loss,
                        "controlnet_state_dict": controlnet_state_dict,
                        "scale_factor": scale_factor,
                    },
                    f"{args.model_dir}/{args.exp_name}_best.pt",
                )
                logger.info(f"Save trained model to {args.model_dir}/{args.exp_name}_best.pt")

        torch.cuda.empty_cache()
        
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MR-to-CT ControlNet Training")
    parser.add_argument(
        "-e",
        "--env_config_path",
        type=str,
        default="./configs/environment_maisi_controlnet_train_mr2ct.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "-c",
        "--model_config_path",
        type=str,
        default="./configs/config_maisi_controlnet_train_mr2ct.json",
        help="Path to model training/inference configuration",
    )
    parser.add_argument(
        "-t",
        "--model_def_path", 
        type=str, 
        default="./configs/config_network_mr2ct.json", 
        help="Path to model definition file"
    )
    parser.add_argument(
        "-g",
        "--num_gpus", 
        type=int, 
        default=1, 
        help="Number of GPUs to use for training"
    )

    args = parser.parse_args()
    train(args.env_config_path, args.model_config_path, args.model_def_path, args.num_gpus)
