"""
Continue the 4-Phase Germinoma Pipeline from where it stopped.
- Phase 2b: Encode all processed scans to latent space (VAE already trained)
- Phase 3:  Train cross-attention conditioned LDM on latents
- Phase 4:  Generate synthetic samples + validate

Usage:
    python continue_pipeline.py          # run all remaining steps
    python continue_pipeline.py encode   # just encode latents
    python continue_pipeline.py phase3   # just train LDM
    python continue_pipeline.py phase4   # just generate + validate
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from pipeline import (
    VAE3D, ConditionedUNet3D, DDPMScheduler, LatentDataset, GerminomaDataset,
    LATENT_CH, COND_DIM, ALL_MODALITIES, MODALITY_MAP,
    PROCESSED_DIR, LATENT_DIR, MODEL_DIR, OUTPUT_DIR, DEVICE,
    TARGET_SIZE, validate_synthetic,
)

import json, math, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import SimpleITK as sitk


# ──────────────────────────────────────────────────
# Phase 2b: Encode all scans to latent space
# ──────────────────────────────────────────────────
def encode_latents():
    print("=" * 60)
    print("PHASE 2b — Encoding all scans to latent space")
    print("=" * 60)

    manifest_path = PROCESSED_DIR / "manifest.json"
    if not manifest_path.exists():
        print("[ERROR] No processed manifest. Run Phase 1 first.")
        return

    vae_path = MODEL_DIR / "vae3d_best.pt"
    if not vae_path.exists():
        print("[ERROR] No trained VAE found. Run Phase 2 training first.")
        return

    # Load VAE
    print(f"  Loading VAE from {vae_path}...")
    vae = VAE3D(base_ch=64, latent_ch=LATENT_CH).to(DEVICE)
    vae.load_state_dict(torch.load(str(vae_path), map_location=DEVICE, weights_only=True))
    vae.eval()

    # Load dataset (no augmentation for encoding)
    dataset = GerminomaDataset(manifest_path, augment=False)
    with open(str(manifest_path)) as f:
        manifest = json.load(f)

    print(f"  Encoding {len(dataset)} scans...")
    LATENT_DIR.mkdir(parents=True, exist_ok=True)

    latent_manifest = []
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc="  Encoding"):
            vol, mask, cond = dataset[i]
            vol = vol.unsqueeze(0).to(DEVICE)  # (1, 1, D, H, W)
            z = vae.encode(vol)                # (1, C, d, h, w)
            
            entry = manifest[i]
            mod = entry["modality"]
            pid = entry["patient_id"]

            lat_path = LATENT_DIR / f"{mod}_{pid:03d}_latent.npy"
            cond_path = LATENT_DIR / f"{mod}_{pid:03d}_cond.npy"

            np.save(str(lat_path), z.cpu().numpy().squeeze(0))  # (C, d, h, w)
            np.save(str(cond_path), cond.numpy())

            latent_manifest.append({
                "patient_id": pid,
                "modality": mod,
                "latent_path": str(lat_path),
                "cond_path": str(cond_path),
            })

    # Save latent manifest
    manifest_out = LATENT_DIR / "latent_manifest.json"
    with open(str(manifest_out), "w") as f:
        json.dump(latent_manifest, f, indent=2)

    sample_lat = np.load(latent_manifest[0]["latent_path"])
    print(f"\n✓ Encoding complete: {len(latent_manifest)} latents")
    print(f"  Latent shape: {sample_lat.shape}")
    print(f"  Latent stats: mean={sample_lat.mean():.4f}, std={sample_lat.std():.4f}")
    print(f"  Saved to: {LATENT_DIR}")


# ──────────────────────────────────────────────────
# Phase 3: Train conditioned LDM
# ──────────────────────────────────────────────────
def train_ldm(epochs=100, batch_size=2, lr=2e-4, num_diffusion_steps=1000):
    print("=" * 60)
    print("PHASE 3 — Cross-Attention Conditioned Diffusion")
    print("=" * 60)

    latent_manifest = LATENT_DIR / "latent_manifest.json"
    if not latent_manifest.exists():
        print("[ERROR] No latent manifest. Run encode_latents() first.")
        return

    dataset = LatentDataset(latent_manifest)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, drop_last=True)
    print(f"  Dataset: {len(dataset)} latent samples, batch_size={batch_size}")

    # Get latent shape
    sample_lat, _ = dataset[0]
    latent_shape = sample_lat.shape  # (C, d, h, w)
    print(f"  Latent shape: {latent_shape}")

    model = ConditionedUNet3D(
        in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  UNet parameters: {n_params:.1f}M")
    print(f"  Conditioning dim: {COND_DIM}")
    print(f"  Device: {DEVICE}")
    print(f"  Diffusion steps: {num_diffusion_steps}")

    scheduler = DDPMScheduler(num_steps=num_diffusion_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    cfg_drop_prob = 0.1  # classifier-free guidance dropout

    # Check if we can resume from checkpoint
    resume_epoch = 0
    latest_ckpt = None
    for ep in range(epochs, 0, -1):
        ckpt = MODEL_DIR / f"ldm3d_epoch{ep}.pt"
        if ckpt.exists():
            latest_ckpt = ckpt
            resume_epoch = ep
            break

    if latest_ckpt is not None:
        print(f"\n  Resuming from checkpoint: {latest_ckpt} (epoch {resume_epoch})")
        model.load_state_dict(torch.load(str(latest_ckpt), map_location=DEVICE, weights_only=True))

    print(f"\n  Training for {epochs - resume_epoch} epochs ({resume_epoch+1} → {epochs})...\n")

    for epoch in range(resume_epoch + 1, epochs + 1):
        model.train()
        total_loss = 0
        n_batches = 0

        for latent, cond in tqdm(loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            latent = latent.to(DEVICE)
            cond = cond.to(DEVICE)

            # Random timestep
            t = torch.randint(0, num_diffusion_steps, (latent.shape[0],), device=DEVICE)
            noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)

            # Classifier-free guidance: randomly zero out conditioning
            if np.random.rand() < cfg_drop_prob:
                cond = torch.zeros_like(cond)

            pred_noise = model(noisy, t, cond)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        lr_sched.step()
        avg_loss = total_loss / max(n_batches, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.6f} | LR: {lr_now:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), str(MODEL_DIR / "ldm3d_best.pt"))

        if epoch % 20 == 0 or epoch == epochs:
            torch.save(model.state_dict(), str(MODEL_DIR / f"ldm3d_epoch{epoch}.pt"))

    print(f"\n✓ Phase 3 complete: Best loss = {best_loss:.6f}")
    print(f"  Model saved: {MODEL_DIR / 'ldm3d_best.pt'}")


# ──────────────────────────────────────────────────
# Phase 4: Generate + Validate
# ──────────────────────────────────────────────────
def generate_and_validate(n_samples=20, modality="T1WI", guidance_scale=2.5,
                          use_ddim=True, ddim_steps=50):
    print("=" * 60)
    print("PHASE 4 — Synthetic Generation & Validation")
    print("=" * 60)

    # Load VAE
    print("\n[1/4] Loading models...")
    vae = VAE3D(base_ch=64, latent_ch=LATENT_CH).to(DEVICE)
    vae.load_state_dict(torch.load(str(MODEL_DIR / "vae3d_best.pt"),
                                    map_location=DEVICE, weights_only=True))
    vae.eval()

    # Get latent shape
    latent_manifest = LATENT_DIR / "latent_manifest.json"
    with open(str(latent_manifest)) as f:
        lat_entries = json.load(f)
    sample_lat = np.load(lat_entries[0]["latent_path"])
    latent_shape = sample_lat.shape  # (C, d, h, w)
    print(f"  Latent shape: {latent_shape}")

    # Load UNet
    unet = ConditionedUNet3D(
        in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM,
    ).to(DEVICE)
    unet.load_state_dict(torch.load(str(MODEL_DIR / "ldm3d_best.pt"),
                                     map_location=DEVICE, weights_only=True))
    unet.eval()

    scheduler = DDPMScheduler(num_steps=1000)

    # Gather real conditioning vectors for the target modality
    print(f"\n[2/4] Preparing conditioning for modality={modality}...")
    real_conds = []
    for entry in lat_entries:
        if entry["modality"] == modality:
            c = np.load(entry["cond_path"])
            real_conds.append(c)

    if len(real_conds) == 0:
        print(f"  [WARN] No samples for {modality}, using all modalities")
        for entry in lat_entries:
            c = np.load(entry["cond_path"])
            real_conds.append(c)

    real_conds = np.stack(real_conds)
    mean_cond = real_conds.mean(axis=0)
    std_cond = real_conds.std(axis=0) + 1e-8
    print(f"  Using {len(real_conds)} real conditioning vectors as reference")

    # Generate
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[3/4] Generating {n_samples} synthetic {modality} volumes...")
    print(f"  Method: {'DDIM' if use_ddim else 'DDPM'}, "
          f"steps={'50' if use_ddim else '1000'}, guidance={guidance_scale}")

    generated_volumes = []
    for i in range(n_samples):
        # Condition: use real if available, else sample from distribution
        if i < len(real_conds):
            cond = real_conds[i].copy()
        else:
            cond = mean_cond + std_cond * np.random.randn(COND_DIM).astype(np.float32) * 0.3
            cond[:len(ALL_MODALITIES)] = 0
            cond[MODALITY_MAP[modality]] = 1.0

        cond_tensor = torch.from_numpy(cond).unsqueeze(0).to(DEVICE)

        shape = (1, *latent_shape)
        if use_ddim:
            z = scheduler.sample_ddim(unet, shape, cond_tensor, DEVICE,
                                      num_inference_steps=ddim_steps,
                                      guidance_scale=guidance_scale)
        else:
            z = scheduler.sample_ddpm(unet, shape, cond_tensor, DEVICE,
                                      guidance_scale=guidance_scale)

        # Decode
        with torch.no_grad():
            vol = vae.decode(z)  # (1, 1, D, H, W)

        vol_np = vol.squeeze().cpu().numpy()
        vol_np = np.clip(vol_np, 0, 1)

        # Save NIfTI
        nifti_path = OUTPUT_DIR / f"synthetic_{modality}_{i+1:03d}.nii.gz"
        sitk_img = sitk.GetImageFromArray(vol_np.astype(np.float32))
        sitk_img.SetSpacing([1.0, 1.0, 1.0])
        sitk.WriteImage(sitk_img, str(nifti_path))

        # Save conditioning
        np.save(str(OUTPUT_DIR / f"synthetic_{modality}_{i+1:03d}_cond.npy"), cond)

        generated_volumes.append(vol_np)
        print(f"    [{i+1}/{n_samples}] shape={vol_np.shape}, "
              f"mean={vol_np.mean():.3f}, std={vol_np.std():.3f}, "
              f"max={vol_np.max():.3f} → {nifti_path.name}")

    # Validate
    print(f"\n[4/4] Validation: synthetic vs real...")
    validate_synthetic(generated_volumes, modality)

    # Generate for multiple modalities
    print(f"\n✓ Phase 4 complete!")
    print(f"  {n_samples} synthetic {modality} volumes → {OUTPUT_DIR}")


# ──────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", default="all",
                        choices=["encode", "phase3", "phase4", "all"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--modality", type=str, default="T1WI")
    parser.add_argument("--guidance", type=float, default=2.5)
    args = parser.parse_args()

    if args.step in ("encode", "all"):
        encode_latents()

    if args.step in ("phase3", "all"):
        train_ldm(epochs=args.epochs, batch_size=args.batch_size)

    if args.step in ("phase4", "all"):
        generate_and_validate(n_samples=args.n_samples, modality=args.modality,
                              guidance_scale=args.guidance)
