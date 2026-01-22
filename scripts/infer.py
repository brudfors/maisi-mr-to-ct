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
Inference script for MR-to-CT ControlNet.

This script generates CT images from MR images using a trained ControlNet.
The MR image is encoded to latent space, used as conditioning for the
ControlNet, and the generated CT latent is decoded back to image space.
"""

import argparse
import gc
import json
import logging
import os
import time
from datetime import datetime

import monai
import torch
import torch.distributed as dist
from monai.data import MetaTensor, CacheDataset, DataLoader
from monai.inferers.inferer import SlidingWindowInferer
from monai.networks.utils import copy_model_state
from monai.networks.schedulers import RFlowScheduler, DDPMScheduler
from monai.transforms import Compose, SaveImage, LoadImaged, EnsureChannelFirstd, Orientationd, Lambdad
from monai.utils import RankFilter
from tqdm import tqdm

from .utils import define_instance, setup_ddp, dynamic_infer
from .diff_model_setting import load_config
from .transforms import define_fixed_intensity_transform


class ReconModel(torch.nn.Module):
    """
    A PyTorch module for reconstructing images from latent representations.
    """
    def __init__(self, autoencoder, scale_factor):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor

    def forward(self, z):
        recon_pt_nda = self.autoencoder.decode_stage_2_outputs(z / self.scale_factor)
        return recon_pt_nda


class EncodeModel(torch.nn.Module):
    """
    A PyTorch module for encoding images to latent representations.
    """
    def __init__(self, autoencoder, scale_factor):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor

    def forward(self, x):
        z = self.autoencoder.encode_stage_2_inputs(x)
        return z * self.scale_factor


def initialize_noise_latents(latent_shape, device):
    """Initialize random noise latents for image generation with float16."""
    return torch.randn([1] + list(latent_shape)).half().to(device)


def mr2ct_sample_one_image(
    autoencoder,
    diffusion_unet,
    controlnet,
    noise_scheduler,
    scale_factor,
    device,
    mr_image,
    spacing_tensor,
    latent_shape,
    output_size,
    num_inference_steps=10,
    autoencoder_sliding_window_infer_size=[64, 64, 64],
    autoencoder_sliding_window_infer_overlap=0.4,
):
    """
    Generate a CT image from an MR image using the trained MR-to-CT ControlNet.

    Args:
        autoencoder: The autoencoder model for encoding/decoding.
        diffusion_unet: The diffusion U-Net model.
        controlnet: The trained MR-to-CT controlnet model.
        noise_scheduler: The noise scheduler for the diffusion process.
        scale_factor: Scaling factor for the latent space.
        device: The device to run the computation on.
        mr_image: The input MR image tensor [1, 1, X, Y, Z] (normalized to [0,1]).
        spacing_tensor: Tensor specifying the spacing.
        latent_shape: The shape of the latent space.
        output_size: The desired output size of the image.
        num_inference_steps: Number of inference steps for the diffusion process.
        autoencoder_sliding_window_infer_size: Size of the sliding window for inference.
        autoencoder_sliding_window_infer_overlap: Overlap ratio for sliding window inference.

    Returns:
        torch.Tensor: The generated CT image.
    """
    # CT image intensity range
    a_min = -1000
    a_max = 1000
    b_min = 0.0
    b_max = 1

    recon_model = ReconModel(autoencoder=autoencoder, scale_factor=scale_factor).to(device)

    with torch.no_grad(), torch.amp.autocast("cuda"):
        logging.info("---- Using full MR image as conditioning... ----")
        
        # Use full MR image directly as conditioning (not encoded to latent)
        # The ControlNet conditioning embedding will handle the downsampling
        controlnet_cond = mr_image.half()

        logging.info("---- Start generating CT latent features... ----")
        start_time = time.time()

        # Generate random noise as starting point for CT latent
        latents = initialize_noise_latents(latent_shape, device)

        # Set up noise scheduler
        if isinstance(noise_scheduler, RFlowScheduler):
            noise_scheduler.set_timesteps(
                num_inference_steps=num_inference_steps,
                input_img_size_numel=torch.prod(torch.tensor(latents.shape[-3:])),
            )
        else:
            noise_scheduler.set_timesteps(num_inference_steps=num_inference_steps)

        all_timesteps = noise_scheduler.timesteps
        all_next_timesteps = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))
        
        progress_bar = tqdm(
            zip(all_timesteps, all_next_timesteps),
            total=min(len(all_timesteps), len(all_next_timesteps)),
            desc="Diffusion sampling"
        )

        for t, next_t in progress_bar:
            # Get controlnet output
            controlnet_inputs = {
                "x": latents,
                "timesteps": torch.Tensor((t,)).to(device),
                "controlnet_cond": controlnet_cond,
            }
            down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)

            # Get diffusion network output
            unet_inputs = {
                "x": latents,
                "timesteps": torch.Tensor((t,)).to(device),
                "spacing_tensor": spacing_tensor,
                "down_block_additional_residuals": down_block_res_samples,
                "mid_block_additional_residual": mid_block_res_sample,
            }
            model_output = diffusion_unet(**unet_inputs)

            # Step
            if not isinstance(noise_scheduler, RFlowScheduler):
                latents, _ = noise_scheduler.step(model_output, t, latents)
            else:
                latents, _ = noise_scheduler.step(model_output, t, latents, next_t)

        end_time = time.time()
        logging.info(f"---- Diffusion sampling time: {end_time - start_time:.2f} seconds ----")

        # Clean up
        del controlnet_inputs, unet_inputs, model_output, controlnet_cond
        del down_block_res_samples, mid_block_res_sample
        gc.collect()
        torch.cuda.empty_cache()

        # Decode latents to CT image
        logging.info("---- Decoding latent features to CT image... ----")
        start_time = time.time()

        inferer_decode = SlidingWindowInferer(
            roi_size=autoencoder_sliding_window_infer_size,
            sw_batch_size=1,
            progress=True,
            mode="gaussian",
            overlap=autoencoder_sliding_window_infer_overlap,
            sw_device=device,
            device=torch.device("cpu"),
        )
        synthetic_ct = dynamic_infer(inferer_decode, recon_model, latents)
        synthetic_ct = torch.clip(synthetic_ct, b_min, b_max).cpu()
        
        end_time = time.time()
        logging.info(f"---- CT decoding time: {end_time - start_time:.2f} seconds ----")

        # Post processing: project output to CT intensity range
        synthetic_ct = (synthetic_ct - b_min) / (b_max - b_min)  # [0, 1]
        synthetic_ct = synthetic_ct * (a_max - a_min) + a_min  # [-1000, 1000]

        torch.cuda.empty_cache()

    return synthetic_ct


@torch.inference_mode()
def infer(
    env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int
) -> None:
    """
    Run inference to generate CT images from MR images.
    """
    logger = logging.getLogger("maisi.controlnet_mr2ct.infer")
    
    # Setup device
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

    # Load autoencoder
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    checkpoint_autoencoder = torch.load(args.trained_autoencoder_path)
    if "unet_state_dict" in checkpoint_autoencoder.keys():
        checkpoint_autoencoder = checkpoint_autoencoder["unet_state_dict"]
    autoencoder.load_state_dict(checkpoint_autoencoder)
    logger.info(f"Load trained VAE model from {args.trained_autoencoder_path}.")

    # Load diffusion UNet
    unet = define_instance(args, "diffusion_unet_def").to(device)
    checkpoint_diffusion_unet = torch.load(args.trained_diffusion_path, weights_only=False)
    unet.load_state_dict(checkpoint_diffusion_unet["unet_state_dict"], strict=False)
    scale_factor = checkpoint_diffusion_unet["scale_factor"].to(device)
    logger.info(f"Load trained diffusion model from {args.trained_diffusion_path}.")

    # Load ControlNet
    controlnet = define_instance(args, "controlnet_def").to(device)
    checkpoint_controlnet = torch.load(args.trained_controlnet_path, weights_only=False)
    monai.networks.utils.copy_model_state(controlnet, unet.state_dict())
    controlnet.load_state_dict(checkpoint_controlnet["controlnet_state_dict"], strict=False)
    logger.info(f"Load trained controlnet model from {args.trained_controlnet_path}.")

    noise_scheduler = define_instance(args, "noise_scheduler")

    # Prepare data loader for MR images
    with open(args.json_data_list, "r") as f:
        json_data = json.load(f)["training"]
    
    # Filter for validation set (fold == 0 for inference)
    infer_list = []
    for d in json_data:
        d_copy = d.copy()
        d_copy["mr_image"] = os.path.join(args.data_base_dir, d["mr_image"])
        if "ct_image" in d:
            d_copy["ct_image"] = os.path.join(args.data_base_dir, d["ct_image"])
        if d["fold"] == args.controlnet_train["fold"]:
            infer_list.append(d_copy)
    
    # Define transforms for MR input
    # Load MR and normalize
    infer_transforms = Compose([
        LoadImaged(keys=["mr_image"], image_only=True, ensure_channel_first=True),
        Orientationd(keys=["mr_image"], axcodes="RAS"),
    ] + define_fixed_intensity_transform(modality='mri', image_keys=["mr_image"]) + [
        Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
        Lambdad(keys="spacing", func=lambda x: x * 1e2),
    ])

    # Set models to eval mode
    autoencoder.eval()
    controlnet.eval()
    unet.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    for idx, data_item in enumerate(infer_list):
        logger.info(f"Processing {idx+1}/{len(infer_list)}: {data_item['mr_image']}")
        
        # Load and preprocess MR image
        batch = infer_transforms(data_item)
        mr_image = batch["mr_image"].unsqueeze(0).to(device)
        spacing_tensor = batch["spacing"].unsqueeze(0).half().to(device)
        
        # Get dimensions
        dim = batch.get("dim", list(mr_image.shape[2:]))
        output_size = (dim[0], dim[1], dim[2]) if isinstance(dim, list) else (dim[0].item(), dim[1].item(), dim[2].item())
        latent_shape = (args.latent_channels, output_size[0] // 4, output_size[1] // 4, output_size[2] // 4)

        logger.info(f"MR image shape: {mr_image.shape}, Output size: {output_size}, Latent shape: {latent_shape}")

        # Generate CT from MR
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
            num_inference_steps=args.controlnet_infer["num_inference_steps"],
            autoencoder_sliding_window_infer_size=args.controlnet_infer["autoencoder_sliding_window_infer_size"],
            autoencoder_sliding_window_infer_overlap=args.controlnet_infer["autoencoder_sliding_window_infer_overlap"],
        )

        # Save output
        output_postfix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        # Create MetaTensor with proper metadata
        synthetic_ct_meta = MetaTensor(synthetic_ct.squeeze(0), meta=batch["mr_image"].meta)
        synthetic_ct_meta.meta["filename_or_obj"] = "mr2ct_output.nii.gz"
        
        ct_saver = SaveImage(
            output_dir=args.output_dir,
            output_postfix=output_postfix + "_synthetic_ct",
            separate_folder=False,
        )
        ct_saver(synthetic_ct_meta)
        logger.info(f"Saved synthetic CT to {args.output_dir}")

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MR-to-CT ControlNet Inference")
    parser.add_argument(
        "--env_config_path",
        type=str,
        default="./configs/environment_maisi_controlnet_train_mr2ct.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "--model_config_path",
        type=str,
        default="./configs/config_maisi_controlnet_train_mr2ct.json",
        help="Path to model training/inference configuration",
    )
    parser.add_argument(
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
        help="Number of GPUs to use for inference"
    )

    args = parser.parse_args()
    infer(args.env_config_path, args.model_config_path, args.model_def_path, args.num_gpus)
