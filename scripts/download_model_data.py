import os
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Optional

from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm


def fetch_from_hf(
    items: List[Dict[str, str]],
    root_dir: str = "./",
    revision: str = "main",
    overwrite: bool = False,
    token: Optional[str] = None,
) -> List[str]:
    """
    Download files from HuggingFace Hub using the Python API.
    
    Args:
        items: list of {"repo_id": "...", "filename": "path/in/repo.ext", "path": "local/target.ext"}
        root_dir: Root directory for downloads
        revision: Git revision (branch, tag, or commit)
        overwrite: Whether to overwrite existing files
        token: HuggingFace token (optional)
    
    Returns:
        List of saved local paths (in the same order as items).
    """
    saved = []
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    for it in tqdm(items, desc="Downloading files"):
        repo_id = it["repo_id"]
        repo_file = it["filename"]
        dst = root / it["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() and not overwrite:
            print(f"File already exists: {dst}")
            saved.append(str(dst))
            continue

        try:
            # Download using Python API
            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                revision=revision,
                token=token,
                local_dir=str(root),
                local_dir_use_symlinks=False,
            )
            
            # The file is downloaded to root/repo_file, move to dst if different
            src = Path(downloaded_path)
            if src.resolve() != dst.resolve():
                if dst.exists() and overwrite:
                    dst.unlink()
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src), str(dst))
            
            print(f"Downloaded: {dst}")
            saved.append(str(dst))
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to download {repo_file} from {repo_id}: {e}\n"
                f"Tip: You may need to authenticate with `huggingface-cli login` "
                f"or set the HUGGINGFACE_HUB_TOKEN environment variable."
            )

    return saved


def download_model_data(generate_version: str, root_dir: str, model_only: bool = False):
    """
    Download pre-trained models from HuggingFace Hub.
    
    Args:
        generate_version: Model version ('ddpm-ct', 'rflow-ct', or 'rflow-mr')
        root_dir: Root directory for downloads
        model_only: If True, only download models (not datasets)
    """
    # Define files to download based on version
    if generate_version == "ddpm-ct" or generate_version == "rflow-ct":
        files = [
            {
                "path": "models/autoencoder_v1.pt",
                "repo_id": "nvidia/NV-Generate-CT",
                "filename": "models/autoencoder_v1.pt",
            },
        ]
        if not model_only:
            files += [
                {
                    "path": "models/mask_generation_autoencoder.pt",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "models/mask_generation_autoencoder.pt",
                },
                {
                    "path": "models/mask_generation_diffusion_unet.pt",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "models/mask_generation_diffusion_unet.pt",
                },
                {
                    "path": "datasets/all_anatomy_size_conditions.json",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "datasets/all_anatomy_size_conditions.json",
                },
                {
                    "path": "datasets/all_masks_flexible_size_and_spacing_4000.zip",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "datasets/all_masks_flexible_size_and_spacing_4000.zip",
                },
            ]
    elif generate_version == "rflow-mr":
        files = [
            {
                "path": "models/autoencoder_v2.pt",
                "repo_id": "nvidia/NV-Generate-MR",
                "filename": "models/autoencoder_v2.pt",
            },
            {
                "path": "models/diff_unet_3d_rflow-mr.pt",
                "repo_id": "nvidia/NV-Generate-MR",
                "filename": "models/diff_unet_3d_rflow-mr.pt",
            }
        ]
    else:
        raise ValueError(
            f"generate_version must be one of ['ddpm-ct', 'rflow-ct', 'rflow-mr'], "
            f"got '{generate_version}'."
        )
    
    # Add version-specific diffusion model
    if generate_version == "ddpm-ct":
        files += [
            {
                "path": "models/diff_unet_3d_ddpm-ct.pt",
                "repo_id": "nvidia/NV-Generate-CT",
                "filename": "models/diff_unet_3d_ddpm-ct.pt",
            },
        ]
        if not model_only:
            files += [
                {
                    "path": "models/controlnet_3d_ddpm-ct.pt",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "models/controlnet_3d_ddpm-ct.pt",
                },
                {
                    "path": "datasets/candidate_masks_flexible_size_and_spacing_3000.json",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "datasets/candidate_masks_flexible_size_and_spacing_3000.json",
                },
            ]
    elif generate_version == "rflow-ct":
        files += [
            {
                "path": "models/diff_unet_3d_rflow-ct.pt",
                "repo_id": "nvidia/NV-Generate-CT",
                "filename": "models/diff_unet_3d_rflow-ct.pt",
            },
        ]
        if not model_only:
            files += [
                {
                    "path": "models/controlnet_3d_rflow-ct.pt",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "models/controlnet_3d_rflow-ct.pt",
                },
                {
                    "path": "datasets/candidate_masks_flexible_size_and_spacing_4000.json",
                    "repo_id": "nvidia/NV-Generate-CT",
                    "filename": "datasets/candidate_masks_flexible_size_and_spacing_4000.json",
                },
            ]
    
    # Download all files
    fetch_from_hf(files, root_dir=root_dir, revision="main")
    print("Download complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pre-trained models from HuggingFace Hub")
    parser.add_argument(
        "--version",
        type=str,
        default="rflow-ct",
        choices=["ddpm-ct", "rflow-ct", "rflow-mr"],
        help="Model version to download",
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default="./",
        help="Root directory for downloads",
    )
    parser.add_argument(
        "--model_only",
        action="store_true",
        help="Download models only (not datasets)",
    )

    args = parser.parse_args()
    download_model_data(args.version, args.root_dir, args.model_only)
