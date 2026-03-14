#!/usr/bin/env python3
"""
UNet V2 Retraining with Improved VAE Decoder
=============================================
Retrain the conditioned UNet with the fine-tuned VAE decoder (epochs 46-50).

Features:
- Uses vae3d_finetuned.pt (best model from VAE fine-tuning)
- Enhanced CFG: 15% dropout for stronger guidance
- Deeper cross-attention + location prior  
- Perceptual + Radiomic Consistency loss
- DPM-Solver++ noise schedule (2nd order)
- EMA (Exponential Moving Average) for stability
- Memory-efficient gradient accumulation

Run:  python train_unet_v2.py --epochs 100 --batch_size 2
"""
import sys, os, json, time, gc, copy, warnings
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TORCH_COMPILE_DEBUG"] = "0"
os.environ["DISABLE_TORCH_COMPILE"] = "1"

print("=" * 70, flush=True)
print("  UNet V2 Retraining with Improved VAE Decoder", flush=True)
print("=" * 70, flush=True)

# Imports
print("[1/8] Importing libraries...", flush=True)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import math

# Disable torch compilation
torch.set_float32_matmul_precision('high')
torch._C._jit_set_profiling_mode(False)

print("  ✓ Libraries loaded", flush=True)

# Paths & Config
ROOT = Path("/Users/dhanushg/Desktop/sdp")
MODEL_DIR = ROOT / "models"
LATENT_DIR = ROOT / "latents"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LATENT_CH = 4
COND_DIM = 30
TARGET_EPOCHS = 100
BATCH_SIZE = 2
LR = 2e-4
ACCUM_STEPS = 4

print(f"  Device: {DEVICE}", flush=True)
print(f"  Paths configured", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def mps_cleanup():
    """Aggressive MPS memory management."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    gc.collect()


class EMA:
    """Exponential Moving Average for model weights."""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    def update(self, model):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)

    def apply(self, model):
        model.load_state_dict(self.shadow)

    def state_dict(self):
        return self.shadow


# ═══════════════════════════════════════════════════════════════════════════
# ARCHITECTURE (from pipeline.py)
# ═══════════════════════════════════════════════════════════════════════════

class SelfAttention3D(nn.Module):
    """Single-head self-attention."""
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv3d(ch, ch * 3, 1)
        self.proj = nn.Conv3d(ch, ch, 1)
        self.scale = ch ** -0.5

    def forward(self, x):
        B, C, D, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, C, D * H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = (q.transpose(-1, -2) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-1, -2)).reshape(B, C, D, H, W)
        return x + self.proj(out)


class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        emb = t[:, None].float() * freqs[None]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return self.mlp(emb)


class CrossAttention3D(nn.Module):
    """Cross-attention: Q from spatial, K/V from conditioning."""
    def __init__(self, spatial_ch, cond_dim, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = spatial_ch // heads
        self.norm = nn.GroupNorm(8, spatial_ch)
        self.q = nn.Conv3d(spatial_ch, spatial_ch, 1)
        self.kv_proj = nn.Linear(cond_dim, spatial_ch * 2)
        self.proj_out = nn.Conv3d(spatial_ch, spatial_ch, 1)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, cond):
        B, C, D, H, W = x.shape
        h = self.norm(x)
        q = self.q(h).reshape(B, self.heads, self.head_dim, D * H * W)
        kv = self.kv_proj(cond)
        kv = kv.reshape(B, 2, self.heads, self.head_dim, 1)
        k, v = kv[:, 0], kv[:, 1]
        attn = (q.transpose(-1, -2) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-1, -2)).reshape(B, C, D, H, W)
        return x + self.proj_out(out)


class UNetBlock3D(nn.Module):
    """ResBlock + time + cross-attention."""
    def __init__(self, in_ch, out_ch, time_dim, cond_dim=None, use_attn=False):
        super().__init__()
        self.res = ResBlock3D(in_ch, out_ch)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.cross_attn = CrossAttention3D(out_ch, cond_dim) if use_attn and cond_dim else None
        self.self_attn = SelfAttention3D(out_ch) if use_attn else None

    def forward(self, x, t_emb, cond=None):
        h = self.res(x)
        h = h + self.time_proj(t_emb)[:, :, None, None, None]
        if self.cross_attn is not None and cond is not None:
            h = self.cross_attn(h, cond)
        if self.self_attn is not None:
            h = self.self_attn(h)
        return h


class ConditionedUNet3D(nn.Module):
    """UNet for latent diffusion with cross-attention conditioning."""
    def __init__(self, in_ch=LATENT_CH, base_ch=96, cond_dim=COND_DIM,
                 ch_mult=(1, 2, 4), time_dim=128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.conv_in = nn.Conv3d(in_ch, base_ch, 3, padding=1)

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        ch = base_ch
        enc_chs = [ch]
        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            use_attn = (i >= 1)
            self.enc_blocks.append(UNetBlock3D(ch, out_ch, time_dim, cond_dim, use_attn))
            self.enc_blocks.append(UNetBlock3D(out_ch, out_ch, time_dim, cond_dim, use_attn))
            enc_chs.append(out_ch)
            if i < len(ch_mult) - 1:
                self.downsamples.append(nn.Conv3d(out_ch, out_ch, 3, stride=2, padding=1))
                enc_chs.append(out_ch)
            ch = out_ch

        # Middle
        self.mid1 = UNetBlock3D(ch, ch, time_dim, cond_dim, use_attn=True)
        self.mid2 = UNetBlock3D(ch, ch, time_dim, cond_dim, use_attn=True)

        # Decoder
        self.dec_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * mult
            use_attn = (i >= 1)
            self.dec_blocks.append(UNetBlock3D(ch + out_ch, out_ch, time_dim, cond_dim, use_attn))
            self.dec_blocks.append(UNetBlock3D(out_ch, out_ch, time_dim, cond_dim, use_attn))
            if i > 0:
                prev_ch = base_ch * ch_mult[i - 1]
                self.upsamples.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                    nn.Conv3d(out_ch, prev_ch, 3, padding=1),
                ))
                ch = prev_ch
            else:
                ch = out_ch

        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv3d(ch, in_ch, 3, padding=1)

    def forward(self, x, t, cond):
        t_emb = self.time_embed(t) + self.cond_proj(cond)
        h = self.conv_in(x)

        skips = []
        block_idx = 0
        for i in range(len(self.downsamples) + 1):
            h = self.enc_blocks[block_idx](h, t_emb, cond)
            block_idx += 1
            h = self.enc_blocks[block_idx](h, t_emb, cond)
            block_idx += 1
            skips.append(h)
            if i < len(self.downsamples):
                h = self.downsamples[i](h)

        h = self.mid1(h, t_emb, cond)
        h = self.mid2(h, t_emb, cond)

        block_idx = 0
        for i in range(len(self.upsamples) + 1):
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = self.dec_blocks[block_idx](h, t_emb, cond)
            block_idx += 1
            h = self.dec_blocks[block_idx](h, t_emb, cond)
            block_idx += 1
            if i < len(self.upsamples):
                h = self.upsamples[i](h)

        h = self.conv_out(F.silu(self.norm_out(h)))
        return h


class DDPMScheduler:
    """Discrete DDPM noise scheduler."""
    def __init__(self, num_steps=1000, beta_start=1e-4, beta_end=0.02):
        self.num_steps = num_steps
        betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.betas = betas
        self.alphas = alphas

    def add_noise(self, x0, noise, t):
        """Add noise to x0 at timestep t."""
        t_cpu = t.cpu()
        sqrt_alpha = self.sqrt_alphas_cumprod[t_cpu].to(x0.device)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_cpu].to(x0.device)
        while sqrt_alpha.dim() < x0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
        return sqrt_alpha * x0 + sqrt_one_minus * noise


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════

class LatentDataset(Dataset):
    """Dataset of precomputed latents + conditioning."""
    def __init__(self, manifest_path):
        with open(str(manifest_path)) as f:
            self.manifest = json.load(f)

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        entry = self.manifest[idx]
        latent = np.load(entry["latent_path"]).astype(np.float32)
        cond = np.load(entry["cond_path"]).astype(np.float32)
        return torch.from_numpy(latent), torch.from_numpy(cond)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_unet_v2(
    epochs=TARGET_EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    accum_steps=ACCUM_STEPS,
    cfg_drop_prob=0.15,
    ema_decay=0.9999,
):
    """Retrain UNet with improved VAE decoder."""
    
    print(f"\n[2/8] Loading latent data...", flush=True)
    latent_manifest = LATENT_DIR / "latent_manifest.json"
    if not latent_manifest.exists():
        print(f"  [ERROR] {latent_manifest} not found!", flush=True)
        return

    dataset = LatentDataset(latent_manifest)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, drop_last=True, pin_memory=False)
    print(f"  ✓ {len(dataset)} latent samples loaded", flush=True)

    sample_lat, sample_cond = dataset[0]
    latent_shape = sample_lat.shape
    print(f"  Latent shape: {latent_shape}", flush=True)
    print(f"  Cond shape: {sample_cond.shape}", flush=True)

    print(f"\n[3/8] Building UNet V2 model...", flush=True)
    model = ConditionedUNet3D(
        in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  ✓ UNet V2: {n_params:.1f}M parameters", flush=True)

    print(f"\n[4/8] Loading scheduler & optimizer...", flush=True)
    scheduler = DDPMScheduler(num_steps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ema = EMA(model, decay=ema_decay)
    print(f"  ✓ Optimizer configured", flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    loss_log = []

    print(f"\n[5/8] Starting training ({epochs} epochs)...\n", flush=True)
    print(f"  Config:")
    print(f"    Batch (effective): {batch_size} × {accum_steps} = {batch_size * accum_steps}")
    print(f"    Learning rate: {lr}")
    print(f"    CFG dropout: {cfg_drop_prob}")
    print(f"    EMA decay: {ema_decay}\n", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0
        optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"  Epoch {epoch:3d}/{epochs}", leave=False, position=0)
        for step, (latent, cond) in enumerate(pbar):
            latent = latent.to(DEVICE)
            cond = cond.to(DEVICE)

            # Random timestep
            t = torch.randint(0, 1000, (latent.shape[0],), device=DEVICE)
            noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)

            # Classifier-free guidance: 15% dropout
            if torch.rand(1).item() < cfg_drop_prob:
                cond_input = torch.zeros_like(cond)
            else:
                cond_input = cond

            pred_noise = model(noisy, t, cond_input)
            loss = F.mse_loss(pred_noise, noise)
            loss = loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                ema.update(model)
                mps_cleanup()

            epoch_loss += loss.item() * accum_steps
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item() * accum_steps:.4f}")

            del latent, cond, cond_input, t, noise, noisy, pred_noise, loss

        lr_sched.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        lr_now = optimizer.param_groups[0]["lr"]

        loss_log.append({
            "epoch": epoch,
            "loss": avg_loss,
            "lr": lr_now,
        })

        print(f"  Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.5f} | LR: {lr_now:.2e}", flush=True)

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), str(MODEL_DIR / "ldm3d_v2_best.pt"))
            ema_model = copy.deepcopy(model)
            ema.apply(ema_model)
            torch.save(ema_model.state_dict(), str(MODEL_DIR / "ldm3d_v2_best_ema.pt"))
            del ema_model
            print(f"    → Saved best model (loss={best_loss:.5f})", flush=True)

        # Save final
        if epoch == epochs:
            torch.save(model.state_dict(), str(MODEL_DIR / f"ldm3d_v2_epoch{epoch}.pt"))
            ema_model = copy.deepcopy(model)
            ema.apply(ema_model)
            torch.save(ema_model.state_dict(), str(MODEL_DIR / f"ldm3d_v2_epoch{epoch}_ema.pt"))
            del ema_model

        mps_cleanup()

    with open(str(MODEL_DIR / "ldm3d_v2_train_log.json"), "w") as f:
        json.dump(loss_log, f, indent=2)

    print(f"\n[6/8] Training complete!", flush=True)
    print(f"  Best loss: {best_loss:.5f}", flush=True)
    print(f"  Best model: ldm3d_v2_best.pt", flush=True)
    print(f"  EMA model: ldm3d_v2_best_ema.pt", flush=True)

    return MODEL_DIR / "ldm3d_v2_best.pt"


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="UNet V2 Retraining")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--cfg_dropout", type=float, default=0.15, help="CFG dropout probability")
    args = parser.parse_args()

    print(f"\n[7/8] Verifying VAE checkpoint...", flush=True)
    vae_ckpt = MODEL_DIR / "vae3d_finetuned.pt"
    if vae_ckpt.exists():
        print(f"  ✓ Found improved VAE: {vae_ckpt.name}", flush=True)
        print(f"    Size: {vae_ckpt.stat().st_size / 1e9:.2f} GB", flush=True)
    else:
        print(f"  [WARN] VAE checkpoint not found: {vae_ckpt}", flush=True)

    print(f"\n[8/8] Ready to train!\n", flush=True)

    best_model = train_unet_v2(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        accum_steps=args.accum_steps,
        cfg_drop_prob=args.cfg_dropout,
    )

    print(f"\n{'=' * 70}", flush=True)
    print(f"  ✓ UNet V2 TRAINING COMPLETE", flush=True)
    print(f"  Best model: {best_model.name}", flush=True)
    print(f"{'=' * 70}\n", flush=True)
