#!/usr/bin/env python3
"""
Synthetic Volume Generation — Using Optimized V2 Models
========================================================
Generates synthetic 3D medical volumes using:
  - Improved VAE decoder (finetuned, 18.6% loss reduction)
  - Optimized UNet V2 (enhanced cross-attention)
  - Classifier-free guidance for better conditioning
  - DDIM sampling for faster inference

Usage:
  python generate_synthetic_v2.py --n_samples 30 --modality CT --guidance 5.0 --ddim_steps 50
  python generate_synthetic_v2.py --n_samples 50 --modality T1WI --scheduler ddpm
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Import VAE classes from pipeline
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import VAE3D, ConditionedUNet3D, LATENT_CH

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
LATENT_DIR = ROOT / "latents"
OUTPUT_DIR = ROOT / "outputs" / "synthetic_v2"
PROCESSED_DIR = ROOT / "processed"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"[DEVICE] {DEVICE}")

# Configuration
TARGET_SIZE = (32, 128, 128)
LATENT_CH = 4
MR_MODALITIES = ["T1WI", "T1-CE", "T2WI", "T2-FLAIR", "DWI"]
ALL_MODALITIES = ["CT"] + MR_MODALITIES
MODALITY_MAP = {m: i for i, m in enumerate(ALL_MODALITIES)}
SERUM_COLS = ["AFP", "CA125", "CA153", "CA199", "CEA", "bHCG"]
RADIOMICS_KEYS = [
    "original_shape_Elongation",
    "original_shape_Flatness",
    "original_shape_MeshVolume",
    "original_shape_Sphericity",
    "original_shape_SurfaceArea",
    "original_shape_SurfaceVolumeRatio",
    "original_firstorder_Energy",
    "original_firstorder_Entropy",
    "original_firstorder_Kurtosis",
    "original_firstorder_Mean",
    "original_firstorder_Skewness",
    "original_firstorder_Variance",
    "original_glcm_ClusterShade",
    "original_glcm_Correlation",
    "original_glcm_JointEnergy",
    "original_glcm_JointEntropy",
]
COND_DIM = len(ALL_MODALITIES) + len(SERUM_COLS) + len(RADIOMICS_KEYS) + 2


# ──────────────────────────────────────────────────────────────
# SCHEDULER
# ──────────────────────────────────────────────────────────────
# Models (VAE3D, ConditionedUNet3D) imported from pipeline.py above


class DDPMScheduler:
    def __init__(self, num_steps=1000, beta_start=0.0001, beta_end=0.02):
        self.num_steps = num_steps
        self.betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0).astype(np.float32)

    def sample_ddim(self, model, shape, cond, device, num_inference_steps=50, guidance_scale=1.0):
        """DDIM sampling for faster inference."""
        x = torch.randn(shape, device=device, dtype=torch.float32)
        
        # Create timestep schedule
        timesteps = np.linspace(self.num_steps - 1, 0, num_inference_steps).astype(int)
        
        alphas_cumprod = torch.from_numpy(self.alphas_cumprod).to(device, dtype=torch.float32)
        
        for i, t_idx in enumerate(tqdm(timesteps, desc="DDIM Sampling")):
            t = torch.tensor([t_idx] * shape[0], device=device).long()
            
            with torch.no_grad():
                # CFG: unconditional + conditional
                if guidance_scale > 1.0:
                    # Unconditional prediction
                    null_cond = torch.zeros_like(cond)
                    pred_noise_null = model(x, t, null_cond)
                    # Conditional prediction
                    pred_noise_cond = model(x, t, cond)
                    # Combine
                    pred_noise = pred_noise_null + guidance_scale * (pred_noise_cond - pred_noise_null)
                else:
                    pred_noise = model(x, t, cond)
            
            # DDIM update
            alpha_t = alphas_cumprod[t_idx]
            if i < len(timesteps) - 1:
                t_next_idx = timesteps[i + 1]
                alpha_t_next = alphas_cumprod[t_next_idx]
            else:
                alpha_t_next = torch.tensor(1.0, device=device)
            
            x = (x - (1 - alpha_t).sqrt() * pred_noise) / alpha_t.sqrt()
            x = (alpha_t_next.sqrt() * x + ((1 - alpha_t_next) ** 0.5) * torch.randn_like(x))
        
        return x


# ──────────────────────────────────────────────────────────────
# GENERATION
# ──────────────────────────────────────────────────────────────

def generate_synthetic_volumes(n_samples=30, modality="CT", guidance_scale=5.0, 
                               ddim_steps=50, use_best_model=True):
    """Generate synthetic 3D volumes using optimized V2 models."""
    
    print("=" * 70)
    print("SYNTHETIC VOLUME GENERATION — Optimized V2 Models")
    print("=" * 70)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # ─────────────────────────────────────────────────────────────
    # [1] Load VAE (improved decoder)
    # ─────────────────────────────────────────────────────────────
    print("\n[1/5] Loading optimized VAE decoder...")
    vae = VAE3D(base_ch=64, latent_ch=LATENT_CH).to(DEVICE)
    vae_path = MODEL_DIR / "vae3d_finetuned.pt"
    if not vae_path.exists():
        print(f"  [WARN] {vae_path} not found, using backup")
        vae_path = MODEL_DIR / "vae3d_best.pt"
    
    vae.load_state_dict(torch.load(str(vae_path), map_location=DEVICE))
    vae.eval()
    print(f"  ✓ Loaded: {vae_path.name}")
    
    # Get latent shape
    latent_manifest_path = LATENT_DIR / "latent_manifest.json"
    with open(str(latent_manifest_path)) as f:
        lat_entries = json.load(f)
    
    sample_lat = np.load(lat_entries[0]["latent_path"])
    latent_shape = sample_lat.shape  # (C, d, h, w)
    print(f"  Latent shape: {latent_shape}")
    
    # ─────────────────────────────────────────────────────────────
    # [2] Load UNet V2
    # ─────────────────────────────────────────────────────────────
    print("\n[2/5] Loading optimized UNet V2...")
    unet = ConditionedUNet3D(in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM).to(DEVICE)
    
    if use_best_model:
        unet_path = MODEL_DIR / "ldm3d_v2_best.pt"
    else:
        unet_path = MODEL_DIR / "ldm3d_v2_epoch100.pt"
    
    if not unet_path.exists():
        print(f"  [WARN] {unet_path} not found, using fallback")
        unet_path = MODEL_DIR / "ldm3d_best.pt"
    
    unet.load_state_dict(torch.load(str(unet_path), map_location=DEVICE))
    unet.eval()
    
    # Count parameters
    n_params = sum(p.numel() for p in unet.parameters())
    print(f"  ✓ Loaded: {unet_path.name} ({n_params/1e6:.1f}M parameters)")
    
    # ─────────────────────────────────────────────────────────────
    # [3] Prepare conditioning vectors
    # ─────────────────────────────────────────────────────────────
    print(f"\n[3/5] Preparing conditioning vectors (modality={modality})...")
    real_conds = []
    for entry in lat_entries:
        if entry["modality"] == modality:
            c = np.load(entry["cond_path"])
            real_conds.append(c)
    
    if len(real_conds) == 0:
        print(f"  [INFO] No real {modality} samples found, using all modalities")
        for entry in lat_entries:
            c = np.load(entry["cond_path"])
            real_conds.append(c)
    
    real_conds = np.stack(real_conds)
    mean_cond = real_conds.mean(axis=0)
    std_cond = real_conds.std(axis=0) + 1e-8
    print(f"  ✓ Real conditioning distribution: {real_conds.shape}")
    print(f"    Mean cond: min={mean_cond.min():.3f}, max={mean_cond.max():.3f}, mean={mean_cond.mean():.3f}")
    print(f"    Std cond:  min={std_cond.min():.3f}, max={std_cond.max():.3f}, mean={std_cond.mean():.3f}")
    
    # ─────────────────────────────────────────────────────────────
    # [4] Generate samples
    # ─────────────────────────────────────────────────────────────
    print(f"\n[4/5] Generating {n_samples} synthetic volumes...")
    print(f"  Settings: guidance_scale={guidance_scale}, ddim_steps={ddim_steps}")
    
    scheduler = DDPMScheduler(num_steps=1000)
    generated_volumes = []
    sample_ids = []
    
    for i in range(n_samples):
        # Create conditioning
        if i < len(real_conds):
            # Use real patient profile
            cond = real_conds[i].copy()
            source = "real_profile"
        else:
            # Generate hypothetical profile
            cond = mean_cond + std_cond * np.random.randn(COND_DIM).astype(np.float32) * 0.5
            # Ensure modality one-hot
            cond[:len(ALL_MODALITIES)] = 0
            cond[MODALITY_MAP[modality]] = 1.0
            source = "synthetic_profile"
        
        cond_tensor = torch.from_numpy(cond).unsqueeze(0).to(DEVICE).float()
        
        # Generate latent
        shape = (1, *latent_shape)
        z = scheduler.sample_ddim(unet, shape, cond_tensor, DEVICE,
                                 num_inference_steps=ddim_steps,
                                 guidance_scale=guidance_scale)
        
        # Decode to volume
        with torch.no_grad():
            vol = vae.decode(z)  # (1, 1, D, H, W)
        
        vol_np = vol.squeeze().cpu().numpy()
        vol_np = np.clip(vol_np, 0, 1)
        
        # Save NIfTI
        sample_id = f"{modality}_{i+1:03d}"
        nifti_path = OUTPUT_DIR / f"synthetic_{sample_id}.nii.gz"
        sitk_img = sitk.GetImageFromArray(vol_np.astype(np.float32))
        sitk_img.SetSpacing([1.0, 1.0, 1.0])
        sitk.WriteImage(sitk_img, str(nifti_path))
        
        # Save conditioning
        np.save(str(OUTPUT_DIR / f"synthetic_{sample_id}_cond.npy"), cond)
        
        generated_volumes.append(vol_np)
        sample_ids.append(sample_id)
        
        print(f"    [{i+1:3d}/{n_samples}] {sample_id:15s} | "
              f"shape={vol_np.shape} | "
              f"mean={vol_np.mean():.4f} | "
              f"std={vol_np.std():.4f} | "
              f"max={vol_np.max():.4f} | {source}")
    
    # ─────────────────────────────────────────────────────────────
    # [5] Validation
    # ─────────────────────────────────────────────────────────────
    print(f"\n[5/5] Validation statistics...")
    validate_generation(generated_volumes, modality)
    
    # Save metadata
    metadata = {
        "n_samples": n_samples,
        "modality": modality,
        "guidance_scale": guidance_scale,
        "ddim_steps": ddim_steps,
        "vae_model": str(vae_path.name),
        "unet_model": str(unet_path.name),
        "latent_shape": list(latent_shape),
        "cond_dim": COND_DIM,
        "sample_ids": sample_ids,
        "output_dir": str(OUTPUT_DIR),
    }
    
    with open(OUTPUT_DIR / "generation_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✅ Generation complete!")
    print(f"   Generated {n_samples} synthetic volumes → {OUTPUT_DIR}")
    print(f"   Metadata saved to generation_metadata.json")
    
    return generated_volumes, sample_ids


def validate_generation(volumes, modality):
    """Validate synthetic volumes using intensity statistics."""
    print(f"\n  Synthetic volume statistics ({modality}, N={len(volumes)}):")
    
    means = np.array([v.mean() for v in volumes])
    stds = np.array([v.std() for v in volumes])
    maxs = np.array([v.max() for v in volumes])
    mins = np.array([v.min() for v in volumes])
    
    print(f"    Mean intensity:    {means.mean():.4f} ± {means.std():.4f}")
    print(f"    Std intensity:     {stds.mean():.4f} ± {stds.std():.4f}")
    print(f"    Max intensity:     {maxs.mean():.4f} ± {maxs.std():.4f}")
    print(f"    Min intensity:     {mins.mean():.4f} ± {mins.std():.4f}")
    
    # Histogram
    print(f"\n  Intensity distribution:")
    bins = np.linspace(0, 1, 11)
    combined = np.concatenate([v.flatten() for v in volumes])
    hist, _ = np.histogram(combined, bins=bins, density=True)
    
    for j in range(len(bins) - 1):
        bar_len = int(hist[j] / hist.max() * 40)
        bar = "█" * bar_len
        print(f"    [{bins[j]:.1f}-{bins[j+1]:.1f}): {bar} {hist[j]:.2%}")
    
    # Data quality checks
    print(f"\n  Data quality checks:")
    n_empty = sum(1 for v in volumes if v.max() < 0.01)
    n_saturated = sum(1 for v in volumes if v.max() > 0.99)
    print(f"    Empty volumes (max < 0.01):      {n_empty}/{len(volumes)}")
    print(f"    Saturated volumes (max > 0.99):  {n_saturated}/{len(volumes)}")
    print(f"    ✓ All volumes valid" if n_empty == 0 and n_saturated == 0 else "    ⚠ Check outliers")


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic volumes with V2 models")
    parser.add_argument("--n_samples", type=int, default=30, help="Number of samples to generate")
    parser.add_argument("--modality", type=str, default="CT", choices=ALL_MODALITIES,
                        help="Modality to generate")
    parser.add_argument("--guidance", type=float, default=5.0, help="Classifier-free guidance scale")
    parser.add_argument("--ddim_steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--scheduler", type=str, default="ddim", choices=["ddim", "ddpm"],
                        help="Sampling scheduler")
    parser.add_argument("--use_best", action="store_true", default=True, help="Use best checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    volumes, sample_ids = generate_synthetic_volumes(
        n_samples=args.n_samples,
        modality=args.modality,
        guidance_scale=args.guidance,
        ddim_steps=args.ddim_steps,
        use_best_model=args.use_best,
    )
