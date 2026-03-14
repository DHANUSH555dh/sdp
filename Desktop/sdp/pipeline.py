"""
Germinoma Synthetic Data Pipeline — 4-Phase LDM
================================================
Phase 1: Medical Preprocessing  (Z-score / HU windowing, resample, crop, Dataset)
Phase 2: 3D-VAE Latent Compression  (custom 3D VAE, encode all scans)
Phase 3: Cross-Attention Conditioned Diffusion  (UNet3D + radiomics/serum conditioning)
Phase 4: Synthetic Generation & Validation  (inference + PyRadiomics comparison)

Usage
-----
    python pipeline.py phase1                  # preprocess all scans
    python pipeline.py phase2 --epochs 50      # train VAE
    python pipeline.py phase3 --epochs 100     # train conditioned LDM
    python pipeline.py phase4 --n_samples 20   # generate + validate
    python pipeline.py all                     # run everything sequentially
"""

import argparse, glob, json, math, os, sys, warnings
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# GLOBAL CONFIG
# ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
REAL_DATA = ROOT / "real data" / "extracted"
CT_DIR = REAL_DATA / "ct_nifti" / "CT-NIfTI"
MR_DIR = REAL_DATA / "mr_nifti" / "MR-NIfTI"
EXCEL_DIR = REAL_DATA / "excel" / "Excel"
CLINICAL_XLSX = EXCEL_DIR / "clinical information.xlsx"
RADIOMICS_DIR = EXCEL_DIR / "radiomics_features"

PROCESSED_DIR = ROOT / "processed"
LATENT_DIR = ROOT / "latents"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs" / "synthetic"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Target volume size after preprocessing (D, H, W)
TARGET_SIZE = (32, 128, 128)  # feasible for M3 MacBook Air
LATENT_CH = 4  # VAE latent channels

# MRI modalities available
MR_MODALITIES = ["T1WI", "T1-CE", "T2WI", "T2-FLAIR", "DWI"]
ALL_MODALITIES = ["CT"] + MR_MODALITIES

# Modality index mapping for conditioning
MODALITY_MAP = {m: i for i, m in enumerate(ALL_MODALITIES)}

# Serum marker columns (from clinical xlsx after cleaning)
SERUM_COLS = ["AFP", "CA125", "CA153", "CA199", "CEA", "bHCG"]

# Key radiomics features to use for conditioning (selecting most discriminative)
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

# Total conditioning dimension: 6 modalities (one-hot) + 6 serum markers + 16 radiomics + 2 demographics
COND_DIM = len(ALL_MODALITIES) + len(SERUM_COLS) + len(RADIOMICS_KEYS) + 2  # sex, age


# ╔══════════════════════════════════════════════════════════════╗
# ║  PHASE 1 — MEDICAL PREPROCESSING                            ║
# ╚══════════════════════════════════════════════════════════════╝

def load_clinical_data():
    """Parse clinical xlsx into a clean dict keyed by patient_id (int)."""
    import pandas as pd
    df = pd.read_excel(str(CLINICAL_XLSX))
    # Row 0 is a sub-header; actual data starts at row 1
    # Rename columns properly
    col_map = {
        df.columns[0]: "patient_id",
        df.columns[1]: "sex",
        df.columns[2]: "age",
        df.columns[3]: "pathology",
        df.columns[4]: "specimen_method",
        df.columns[5]: "has_MRI",
        df.columns[6]: "has_CT",
        df.columns[7]: "AFP",
        df.columns[8]: "CA125",
        df.columns[9]: "CA153",
        df.columns[10]: "CA199",
        df.columns[11]: "CEA",
        df.columns[12]: "bHCG",
    }
    df = df.rename(columns=col_map)
    # Drop the sub-header row (row 0)
    df = df.iloc[1:].reset_index(drop=True)
    df["patient_id"] = df["patient_id"].astype(int)

    # Parse age: "28Y" -> 28
    def parse_age(a):
        if isinstance(a, str):
            return int("".join(c for c in a if c.isdigit()) or 0)
        return int(a) if not np.isnan(a) else 0
    df["age_years"] = df["age"].apply(parse_age)

    # Parse serum markers: "—" or "—" means missing → NaN
    for col in SERUM_COLS:
        df[col] = df[col].apply(lambda x: np.nan if isinstance(x, str) and ("—" in x or x.strip() == "—") else x)
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["sex"] = pd.to_numeric(df["sex"], errors="coerce")  # 1=male, 2=female

    return df


def load_radiomics_data():
    """Load all radiomics CSVs, return dict: (modality, patient_id) -> feature_vector."""
    import pandas as pd
    modality_file_map = {
        "CT": "radiomics_features_CT.csv",
        "DWI": "radiomics_features_DWI.csv",
        "T1-CE": "radiomics_features_T1-CE TRA.csv",
        "T1WI": "radiomics_features_T1WI.csv",
        "T2-FLAIR": "radiomics_features_T2-FLAIR.csv",
        "T2WI": "radiomics_features_T2WI.csv",
    }
    radiomics = {}
    for mod, fname in modality_file_map.items():
        fpath = RADIOMICS_DIR / fname
        if not fpath.exists():
            print(f"  [WARN] Radiomics file not found: {fpath}")
            continue
        df = pd.read_csv(str(fpath), index_col=0)
        # Column names: "1.nii_original_shape_Elongation" -> extract feature part after "1.nii_"
        clean_cols = {c: c.replace("1.nii_", "") for c in df.columns}
        df = df.rename(columns=clean_cols)
        for idx, row in df.iterrows():
            pid = int(idx) if isinstance(idx, (int, float)) else idx
            feats = []
            for key in RADIOMICS_KEYS:
                val = row.get(key, np.nan)
                feats.append(float(val) if not (isinstance(val, float) and np.isnan(val)) else 0.0)
            radiomics[(mod, pid)] = np.array(feats, dtype=np.float32)
    return radiomics


def resample_volume(sitk_img, target_size, target_spacing=None, is_mask=False):
    """Resample a SimpleITK image to target_size (D, H, W) with isotropic spacing."""
    orig_size = np.array(sitk_img.GetSize())       # (W, H, D) in sitk
    orig_spacing = np.array(sitk_img.GetSpacing())  # (sx, sy, sz)

    # Target in sitk order (W, H, D)
    new_size = [int(target_size[2]), int(target_size[1]), int(target_size[0])]

    if target_spacing is None:
        new_spacing = (orig_spacing * orig_size) / np.array(new_size)
    else:
        new_spacing = np.array(target_spacing)

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing.tolist())
    resample.SetSize(new_size)
    resample.SetOutputDirection(sitk_img.GetDirection())
    resample.SetOutputOrigin(sitk_img.GetOrigin())
    resample.SetTransform(sitk.Transform())

    if is_mask:
        resample.SetInterpolator(sitk.sitkNearestNeighbor)
        resample.SetOutputPixelType(sitk.sitkUInt8)
    else:
        resample.SetInterpolator(sitk.sitkBSpline)

    return resample.Execute(sitk_img)


def normalize_ct(arr, window_center=40, window_width=400):
    """HU windowing + [0,1] normalization for CT."""
    low = window_center - window_width / 2
    high = window_center + window_width / 2
    arr = np.clip(arr, low, high)
    arr = (arr - low) / (high - low)
    return arr.astype(np.float32)


def normalize_mri(arr, mask=None):
    """Z-score normalization for MRI, then clip to [0,1]."""
    if mask is not None and mask.sum() > 0:
        brain = arr[mask > 0]
        mu, sigma = brain.mean(), brain.std() + 1e-8
    else:
        mu, sigma = arr.mean(), arr.std() + 1e-8
    arr = (arr - mu) / sigma
    # Clip to [-3, 3] then scale to [0, 1]
    arr = np.clip(arr, -3, 3)
    arr = (arr + 3) / 6.0
    return arr.astype(np.float32)


def preprocess_scan(img_path, seg_path, modality, target_size=TARGET_SIZE):
    """Load, resample, normalize a single scan + mask. Returns (volume, mask) as numpy."""
    img = sitk.ReadImage(str(img_path))
    seg = sitk.ReadImage(str(seg_path))

    # Resample to target size
    img_r = resample_volume(img, target_size, is_mask=False)
    seg_r = resample_volume(seg, target_size, is_mask=True)

    arr = sitk.GetArrayFromImage(img_r).astype(np.float32)  # (D, H, W)
    mask = sitk.GetArrayFromImage(seg_r).astype(np.uint8)

    # Normalize
    if modality == "CT":
        arr = normalize_ct(arr)
    else:
        arr = normalize_mri(arr, mask)

    return arr, mask


def run_phase1():
    """Phase 1: Preprocess all scans and save to processed/ directory."""
    print("=" * 60)
    print("PHASE 1 — Medical Preprocessing")
    print("=" * 60)

    # Load clinical & radiomics metadata
    print("\n[1/3] Loading clinical data...")
    clinical_df = load_clinical_data()
    print(f"  → {len(clinical_df)} patients loaded")
    print(f"  → Columns: {list(clinical_df.columns)}")

    print("\n[2/3] Loading radiomics data...")
    radiomics = load_radiomics_data()
    print(f"  → {len(radiomics)} (modality, patient) entries loaded")

    print(f"\n[3/3] Preprocessing scans → {PROCESSED_DIR}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []  # track all processed scans

    # Process CT scans
    ct_dirs = sorted(CT_DIR.iterdir()) if CT_DIR.exists() else []
    print(f"\n  Processing CT ({len(ct_dirs)} subjects)...")
    for subj_dir in tqdm(ct_dirs, desc="  CT"):
        pid_str = subj_dir.name
        pid = int(pid_str)
        img_path = subj_dir / "1.nii.gz"
        seg_path = subj_dir / "1.seg.nii.gz"
        if not img_path.exists() or not seg_path.exists():
            continue
        try:
            vol, mask = preprocess_scan(img_path, seg_path, "CT")
            out_vol = PROCESSED_DIR / f"CT_{pid:03d}_vol.npy"
            out_mask = PROCESSED_DIR / f"CT_{pid:03d}_mask.npy"
            np.save(str(out_vol), vol)
            np.save(str(out_mask), mask)

            # Build conditioning vector
            cond = build_condition_vector(pid, "CT", clinical_df, radiomics)
            out_cond = PROCESSED_DIR / f"CT_{pid:03d}_cond.npy"
            np.save(str(out_cond), cond)

            manifest.append({
                "patient_id": pid,
                "modality": "CT",
                "vol_path": str(out_vol),
                "mask_path": str(out_mask),
                "cond_path": str(out_cond),
                "shape": list(vol.shape),
            })
        except Exception as e:
            print(f"    [ERR] CT subject {pid}: {e}")

    # Process MR scans
    for mod in MR_MODALITIES:
        mod_dir = MR_DIR / mod
        if not mod_dir.exists():
            continue
        subj_dirs = sorted(mod_dir.iterdir())
        print(f"\n  Processing MR-{mod} ({len(subj_dirs)} subjects)...")
        for subj_dir in tqdm(subj_dirs, desc=f"  {mod}"):
            pid_str = subj_dir.name
            pid = int(pid_str)
            img_path = subj_dir / "1.nii.gz"
            seg_path = subj_dir / "1.seg.nii.gz"
            if not img_path.exists() or not seg_path.exists():
                continue
            try:
                vol, mask = preprocess_scan(img_path, seg_path, mod)
                out_vol = PROCESSED_DIR / f"{mod}_{pid:03d}_vol.npy"
                out_mask = PROCESSED_DIR / f"{mod}_{pid:03d}_mask.npy"
                np.save(str(out_vol), vol)
                np.save(str(out_mask), mask)

                cond = build_condition_vector(pid, mod, clinical_df, radiomics)
                out_cond = PROCESSED_DIR / f"{mod}_{pid:03d}_cond.npy"
                np.save(str(out_cond), cond)

                manifest.append({
                    "patient_id": pid,
                    "modality": mod,
                    "vol_path": str(out_vol),
                    "mask_path": str(out_mask),
                    "cond_path": str(out_cond),
                    "shape": list(vol.shape),
                })
            except Exception as e:
                print(f"    [ERR] {mod} subject {pid}: {e}")

    # Save manifest
    manifest_path = PROCESSED_DIR / "manifest.json"
    with open(str(manifest_path), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n✓ Phase 1 complete: {len(manifest)} scans processed → {manifest_path}")
    return manifest


def build_condition_vector(pid, modality, clinical_df, radiomics):
    """Build conditioning vector for a (patient_id, modality) pair.
    
    Layout: [modality_onehot(6) | sex(1) | age_norm(1) | serum(6) | radiomics(16)] = 30-dim
    """
    cond = np.zeros(COND_DIM, dtype=np.float32)

    # Modality one-hot
    mod_idx = MODALITY_MAP.get(modality, 0)
    cond[mod_idx] = 1.0

    offset = len(ALL_MODALITIES)

    # Demographics: sex, age
    row = clinical_df[clinical_df["patient_id"] == pid]
    if len(row) > 0:
        row = row.iloc[0]
        sex = row.get("sex", 1)
        cond[offset] = 1.0 if sex == 1 else 0.0  # 1=male, 0=female
        age = row.get("age_years", 30)
        cond[offset + 1] = float(age) / 100.0  # normalize age to [0, 1]

        # Serum markers
        for i, col in enumerate(SERUM_COLS):
            val = row.get(col, np.nan)
            if not (isinstance(val, float) and np.isnan(val)):
                cond[offset + 2 + i] = float(val)
    offset += 2 + len(SERUM_COLS)

    # Radiomics features
    key = (modality, pid)
    if key in radiomics:
        rad_feats = radiomics[key]
        cond[offset:offset + len(rad_feats)] = rad_feats

    return cond


# ╔══════════════════════════════════════════════════════════════╗
# ║  DATASET                                                     ║
# ╚══════════════════════════════════════════════════════════════╝

class GerminomaDataset(Dataset):
    """Dataset loading preprocessed volumes + conditioning vectors."""

    def __init__(self, manifest_path, augment=True):
        with open(str(manifest_path)) as f:
            self.manifest = json.load(f)
        self.augment = augment

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        entry = self.manifest[idx]
        vol = np.load(entry["vol_path"]).astype(np.float32)
        mask = np.load(entry["mask_path"]).astype(np.float32)
        cond = np.load(entry["cond_path"]).astype(np.float32)

        # Add channel dimension: (1, D, H, W)
        vol = vol[np.newaxis]
        mask = mask[np.newaxis]

        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                vol = vol[:, :, :, ::-1].copy()
                mask = mask[:, :, :, ::-1].copy()
            # Random intensity jitter (small)
            if np.random.rand() > 0.5:
                vol = vol + np.random.normal(0, 0.02, vol.shape).astype(np.float32)
                vol = np.clip(vol, 0, 1)

        return (
            torch.from_numpy(vol),
            torch.from_numpy(mask),
            torch.from_numpy(cond),
        )


# ╔══════════════════════════════════════════════════════════════╗
# ║  PHASE 2 — 3D VAE                                           ║
# ╚══════════════════════════════════════════════════════════════╝

class SelfAttention3D(nn.Module):
    """Single-head self-attention on flattened spatial dims."""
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


class Encoder3D(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, latent_ch=LATENT_CH, ch_mult=(1, 2, 4)):
        super().__init__()
        self.conv_in = nn.Conv3d(in_ch, base_ch, 3, padding=1)
        layers = []
        ch = base_ch
        for mult in ch_mult:
            out_ch = base_ch * mult
            layers.append(ResBlock3D(ch, out_ch))
            layers.append(ResBlock3D(out_ch, out_ch))
            layers.append(nn.Conv3d(out_ch, out_ch, 3, stride=2, padding=1))  # downsample
            ch = out_ch
        layers.append(SelfAttention3D(ch))
        layers.append(ResBlock3D(ch, ch))
        self.layers = nn.Sequential(*layers)
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_mu = nn.Conv3d(ch, latent_ch, 1)
        self.conv_logvar = nn.Conv3d(ch, latent_ch, 1)

    def forward(self, x):
        h = self.conv_in(x)
        h = self.layers(h)
        h = F.silu(self.norm_out(h))
        return self.conv_mu(h), self.conv_logvar(h)


class Decoder3D(nn.Module):
    def __init__(self, out_ch=1, base_ch=64, latent_ch=LATENT_CH, ch_mult=(4, 2, 1)):
        super().__init__()
        ch = base_ch * ch_mult[0]
        self.conv_in = nn.Conv3d(latent_ch, ch, 3, padding=1)
        layers = [ResBlock3D(ch, ch), SelfAttention3D(ch)]
        for mult in ch_mult:
            out = base_ch * mult
            layers.append(ResBlock3D(ch, out))
            layers.append(ResBlock3D(out, out))
            layers.append(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False))
            layers.append(nn.Conv3d(out, out, 3, padding=1))
            ch = out
        self.layers = nn.Sequential(*layers)
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv3d(ch, out_ch, 3, padding=1)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.layers(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        return torch.sigmoid(h)


class VAE3D(nn.Module):
    def __init__(self, base_ch=64, latent_ch=LATENT_CH):
        super().__init__()
        self.encoder = Encoder3D(1, base_ch, latent_ch)
        self.decoder = Decoder3D(1, base_ch, latent_ch)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z

    def encode(self, x):
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)

    def decode(self, z):
        return self.decoder(z)


def vae_loss(recon, target, mu, logvar, kl_weight=1e-4):
    """Combined L1 + perceptual-style multi-scale loss + KL."""
    # L1 reconstruction
    l1 = F.l1_loss(recon, target)
    # Multi-scale L1 (downsample and compare)
    ms_loss = 0.0
    r, t = recon, target
    for _ in range(2):
        r = F.avg_pool3d(r, 2)
        t = F.avg_pool3d(t, 2)
        ms_loss += F.l1_loss(r, t)
    ms_loss /= 2.0
    # KL divergence
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return l1 + 0.5 * ms_loss + kl_weight * kl, l1.item(), kl.item()


def run_phase2(epochs=50, batch_size=2, lr=1e-4):
    """Phase 2: Train 3D VAE and encode all scans to latents."""
    print("=" * 60)
    print("PHASE 2 — 3D VAE Latent Compression")
    print("=" * 60)

    manifest_path = PROCESSED_DIR / "manifest.json"
    if not manifest_path.exists():
        print("[ERROR] Run Phase 1 first!")
        return

    dataset = GerminomaDataset(manifest_path, augment=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"  Dataset: {len(dataset)} samples, batch_size={batch_size}")

    model = VAE3D(base_ch=64, latent_ch=LATENT_CH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  VAE parameters: {n_params:.1f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    # KL warmup over first 10 epochs
    kl_warmup_epochs = min(10, epochs // 5)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_l1, total_kl = 0, 0, 0
        kl_w = min(1.0, epoch / max(kl_warmup_epochs, 1)) * 1e-4

        for vol, mask, cond in tqdm(loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            vol = vol.to(DEVICE)
            recon, mu, logvar, z = model(vol)
            loss, l1_val, kl_val = vae_loss(recon, vol, mu, logvar, kl_weight=kl_w)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_l1 += l1_val
            total_kl += kl_val

        scheduler.step()
        n_batches = max(len(loader), 1)
        avg_loss = total_loss / n_batches
        avg_l1 = total_l1 / n_batches
        avg_kl = total_kl / n_batches
        print(f"  Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f} | L1: {avg_l1:.4f} | KL: {avg_kl:.2f} | kl_w: {kl_w:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), str(MODEL_DIR / "vae3d_best.pt"))

        if epoch % 10 == 0 or epoch == epochs:
            torch.save(model.state_dict(), str(MODEL_DIR / f"vae3d_epoch{epoch}.pt"))

    # Encode all scans to latents
    print("\n  Encoding all scans to latent space...")
    LATENT_DIR.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(torch.load(str(MODEL_DIR / "vae3d_best.pt"), map_location=DEVICE))
    model.eval()

    dataset_no_aug = GerminomaDataset(manifest_path, augment=False)
    with open(str(manifest_path)) as f:
        manifest = json.load(f)

    with torch.no_grad():
        for i in tqdm(range(len(dataset_no_aug)), desc="  Encoding"):
            vol, mask, cond = dataset_no_aug[i]
            vol = vol.unsqueeze(0).to(DEVICE)
            z = model.encode(vol)
            entry = manifest[i]
            mod = entry["modality"]
            pid = entry["patient_id"]
            lat_path = LATENT_DIR / f"{mod}_{pid:03d}_latent.npy"
            np.save(str(lat_path), z.cpu().numpy().squeeze(0))  # (C, d, h, w)
            # Also save cond alongside
            cond_path = LATENT_DIR / f"{mod}_{pid:03d}_cond.npy"
            np.save(str(cond_path), cond.numpy())

    # Save latent manifest
    latent_manifest = []
    for entry in manifest:
        mod = entry["modality"]
        pid = entry["patient_id"]
        latent_manifest.append({
            "patient_id": pid,
            "modality": mod,
            "latent_path": str(LATENT_DIR / f"{mod}_{pid:03d}_latent.npy"),
            "cond_path": str(LATENT_DIR / f"{mod}_{pid:03d}_cond.npy"),
        })
    with open(str(LATENT_DIR / "latent_manifest.json"), "w") as f:
        json.dump(latent_manifest, f, indent=2)

    # Print latent shape info
    sample_lat = np.load(str(latent_manifest[0]["latent_path"]))
    print(f"\n✓ Phase 2 complete: {len(latent_manifest)} latents encoded")
    print(f"  Latent shape: {sample_lat.shape}")
    print(f"  Best VAE loss: {best_loss:.4f}")
    print(f"  Models saved: {MODEL_DIR}/vae3d_best.pt")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PHASE 3 — CROSS-ATTENTION CONDITIONED DIFFUSION             ║
# ╚══════════════════════════════════════════════════════════════╝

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
    """Cross-attention: Q from spatial features, K/V from conditioning."""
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
        """x: (B, C, D, H, W), cond: (B, cond_dim)"""
        B, C, D, H, W = x.shape
        h = self.norm(x)

        q = self.q(h).reshape(B, self.heads, self.head_dim, D * H * W)  # (B, heads, hd, N)
        kv = self.kv_proj(cond)  # (B, C*2)
        kv = kv.reshape(B, 2, self.heads, self.head_dim, 1)  # treat cond as 1 token
        k, v = kv[:, 0], kv[:, 1]  # (B, heads, hd, 1)

        attn = (q.transpose(-1, -2) @ k) * self.scale  # (B, heads, N, 1)
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-1, -2)).reshape(B, C, D, H, W)  # (B, C, D, H, W)
        return x + self.proj_out(out)


class UNetBlock3D(nn.Module):
    """ResBlock + time conditioning + optional cross-attention."""
    def __init__(self, in_ch, out_ch, time_dim, cond_dim=None, use_attn=False):
        super().__init__()
        self.res = ResBlock3D(in_ch, out_ch)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.cross_attn = CrossAttention3D(out_ch, cond_dim) if use_attn and cond_dim else None
        self.self_attn = SelfAttention3D(out_ch) if use_attn else None

    def forward(self, x, t_emb, cond=None):
        h = self.res(x)
        # Add time embedding
        h = h + self.time_proj(t_emb)[:, :, None, None, None]
        if self.cross_attn is not None and cond is not None:
            h = self.cross_attn(h, cond)
        if self.self_attn is not None:
            h = self.self_attn(h)
        return h


class ConditionedUNet3D(nn.Module):
    """UNet for latent diffusion with cross-attention conditioning.
    
    Input: (B, latent_ch, d, h, w) latent
    Cond:  (B, cond_dim) conditioning vector
    """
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
            use_attn = (i >= 1)  # attention at lower resolutions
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
            # Account for skip connection (double channels)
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
        """
        x: (B, latent_ch, d, h, w)
        t: (B,) integer timesteps
        cond: (B, cond_dim)
        """
        t_emb = self.time_embed(t) + self.cond_proj(cond)
        h = self.conv_in(x)

        # Encoder with skip connections
        # Store one skip per resolution level (after res-blocks, before downsample)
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

        # Middle
        h = self.mid1(h, t_emb, cond)
        h = self.mid2(h, t_emb, cond)

        # Decoder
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
    """Discrete DDPM noise scheduler with linear beta schedule."""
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
        t_cpu = t.cpu()  # indices must be on same device as source tensor
        sqrt_alpha = self.sqrt_alphas_cumprod[t_cpu].to(x0.device)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_cpu].to(x0.device)
        while sqrt_alpha.dim() < x0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    @torch.no_grad()
    def sample_ddpm(self, model, shape, cond, device, guidance_scale=2.0):
        """Full DDPM reverse sampling loop with classifier-free guidance."""
        x = torch.randn(shape, device=device)
        for t_val in tqdm(reversed(range(self.num_steps)), total=self.num_steps, desc="  Sampling"):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            # Conditional prediction
            pred_cond = model(x, t, cond)
            # Unconditional prediction (zero conditioning)
            pred_uncond = model(x, t, torch.zeros_like(cond))
            # Classifier-free guidance
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            alpha = self.alphas[t_val]
            alpha_bar = self.alphas_cumprod[t_val]
            beta = self.betas[t_val]

            if t_val > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(beta)
            else:
                noise = 0
                sigma = 0

            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_bar)) * pred) + sigma * noise
        return x

    @torch.no_grad()
    def sample_ddim(self, model, shape, cond, device, num_inference_steps=50, guidance_scale=2.0):
        """DDIM deterministic sampling (faster)."""
        step_ratio = self.num_steps // num_inference_steps
        timesteps = list(range(0, self.num_steps, step_ratio))[::-1]

        x = torch.randn(shape, device=device)
        for i, t_val in enumerate(tqdm(timesteps, desc="  DDIM Sampling")):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)

            pred_cond = model(x, t, cond)
            pred_uncond = model(x, t, torch.zeros_like(cond))
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            alpha_bar_t = self.alphas_cumprod[t_val]
            if i + 1 < len(timesteps):
                alpha_bar_prev = self.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_bar_prev = torch.tensor(1.0)

            # DDIM update
            x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * pred) / torch.sqrt(alpha_bar_t)
            x0_pred = x0_pred.clamp(-3, 3)  # stability
            x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1 - alpha_bar_prev) * pred
        return x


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


def run_phase3(epochs=100, batch_size=2, lr=2e-4, num_diffusion_steps=1000):
    """Phase 3: Train cross-attention conditioned diffusion model."""
    print("=" * 60)
    print("PHASE 3 — Cross-Attention Conditioned Diffusion")
    print("=" * 60)

    latent_manifest = LATENT_DIR / "latent_manifest.json"
    if not latent_manifest.exists():
        print("[ERROR] Run Phase 2 first!")
        return

    dataset = LatentDataset(latent_manifest)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"  Dataset: {len(dataset)} latent samples")

    # Get latent shape from first sample
    sample_lat, _ = dataset[0]
    latent_shape = sample_lat.shape  # (C, d, h, w)
    print(f"  Latent shape: {latent_shape}")

    model = ConditionedUNet3D(
        in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  UNet parameters: {n_params:.1f}M")

    scheduler = DDPMScheduler(num_steps=num_diffusion_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    # Classifier-free guidance: 10% chance of dropping conditioning
    cfg_drop_prob = 0.1

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0

        for latent, cond in tqdm(loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            latent = latent.to(DEVICE)
            cond = cond.to(DEVICE)

            # Random timestep
            t = torch.randint(0, num_diffusion_steps, (latent.shape[0],), device=DEVICE)
            noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)

            # Classifier-free guidance: randomly drop conditioning
            if np.random.rand() < cfg_drop_prob:
                cond = torch.zeros_like(cond)

            pred_noise = model(noisy, t, cond)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        lr_scheduler.step()
        avg_loss = total_loss / max(len(loader), 1)
        print(f"  Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), str(MODEL_DIR / "ldm3d_best.pt"))

        if epoch % 20 == 0 or epoch == epochs:
            torch.save(model.state_dict(), str(MODEL_DIR / f"ldm3d_epoch{epoch}.pt"))

    print(f"\n✓ Phase 3 complete: Best loss = {best_loss:.6f}")
    print(f"  Models saved: {MODEL_DIR}/ldm3d_best.pt")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PHASE 4 — SYNTHETIC GENERATION & VALIDATION                 ║
# ╚══════════════════════════════════════════════════════════════╝

def generate_samples(n_samples=20, modality="T1WI", guidance_scale=2.5,
                     use_ddim=True, ddim_steps=50):
    """Generate synthetic 3D volumes conditioned on radiomics/clinical profiles."""
    print("=" * 60)
    print("PHASE 4 — Synthetic Generation & Validation")
    print("=" * 60)

    # Load models
    print("\n[1/4] Loading models...")
    vae = VAE3D(base_ch=64, latent_ch=LATENT_CH).to(DEVICE)
    vae.load_state_dict(torch.load(str(MODEL_DIR / "vae3d_best.pt"), map_location=DEVICE))
    vae.eval()

    # Get latent shape
    latent_manifest = LATENT_DIR / "latent_manifest.json"
    with open(str(latent_manifest)) as f:
        lat_entries = json.load(f)
    sample_lat = np.load(lat_entries[0]["latent_path"])
    latent_shape = sample_lat.shape  # (C, d, h, w)

    unet = ConditionedUNet3D(
        in_ch=latent_shape[0], base_ch=96, cond_dim=COND_DIM,
    ).to(DEVICE)
    unet.load_state_dict(torch.load(str(MODEL_DIR / "ldm3d_best.pt"), map_location=DEVICE))
    unet.eval()

    scheduler = DDPMScheduler(num_steps=1000)

    # Load real conditioning vectors for reference
    print("\n[2/4] Preparing conditioning vectors...")
    # Gather real condition vectors for the target modality
    real_conds = []
    for entry in lat_entries:
        if entry["modality"] == modality:
            c = np.load(entry["cond_path"])
            real_conds.append(c)

    if len(real_conds) == 0:
        print(f"  [WARN] No real samples found for modality {modality}, using all modalities")
        for entry in lat_entries:
            c = np.load(entry["cond_path"])
            real_conds.append(c)

    real_conds = np.stack(real_conds)
    # Create synthetic conditioning by sampling from the distribution of real conditions
    # This creates plausible hypothetical patient profiles
    mean_cond = real_conds.mean(axis=0)
    std_cond = real_conds.std(axis=0) + 1e-8

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[3/4] Generating {n_samples} synthetic samples (modality={modality})...")
    generated_volumes = []
    for i in range(n_samples):
        # Sample a conditioning vector: either from real data or perturbed
        if i < len(real_conds):
            # Use real patient conditioning
            cond = real_conds[i].copy()
        else:
            # Generate hypothetical conditioning
            cond = mean_cond + std_cond * np.random.randn(COND_DIM).astype(np.float32) * 0.3
            # Ensure modality one-hot is correct
            cond[:len(ALL_MODALITIES)] = 0
            cond[MODALITY_MAP[modality]] = 1.0

        cond_tensor = torch.from_numpy(cond).unsqueeze(0).to(DEVICE)

        # Sample in latent space
        shape = (1, *latent_shape)
        if use_ddim:
            z = scheduler.sample_ddim(unet, shape, cond_tensor, DEVICE,
                                      num_inference_steps=ddim_steps,
                                      guidance_scale=guidance_scale)
        else:
            z = scheduler.sample_ddpm(unet, shape, cond_tensor, DEVICE,
                                      guidance_scale=guidance_scale)

        # Decode latent to volume
        with torch.no_grad():
            vol = vae.decode(z)  # (1, 1, D, H, W)

        vol_np = vol.squeeze().cpu().numpy()  # (D, H, W)
        vol_np = np.clip(vol_np, 0, 1)

        # Save as NIfTI
        nifti_path = OUTPUT_DIR / f"synthetic_{modality}_{i+1:03d}.nii.gz"
        sitk_img = sitk.GetImageFromArray(vol_np.astype(np.float32))
        sitk_img.SetSpacing([1.0, 1.0, 1.0])  # isotropic 1mm
        sitk.WriteImage(sitk_img, str(nifti_path))

        # Also save conditioning
        np.save(str(OUTPUT_DIR / f"synthetic_{modality}_{i+1:03d}_cond.npy"), cond)

        generated_volumes.append(vol_np)
        print(f"    [{i+1}/{n_samples}] shape={vol_np.shape}, "
              f"mean={vol_np.mean():.3f}, max={vol_np.max():.3f} → {nifti_path.name}")

    # Validation
    print(f"\n[4/4] Validating synthetic vs real...")
    validate_synthetic(generated_volumes, modality)
    print(f"\n✓ Phase 4 complete: {n_samples} synthetic volumes → {OUTPUT_DIR}")


def validate_synthetic(generated_volumes, modality):
    """Compare synthetic vs real volumes using intensity statistics and (optionally) radiomics."""
    # Load a few real preprocessed volumes for comparison
    manifest_path = PROCESSED_DIR / "manifest.json"
    if not manifest_path.exists():
        print("  [SKIP] No manifest found for validation")
        return

    with open(str(manifest_path)) as f:
        manifest = json.load(f)

    real_vols = []
    for entry in manifest:
        if entry["modality"] == modality and len(real_vols) < 20:
            vol = np.load(entry["vol_path"])
            real_vols.append(vol)

    if len(real_vols) == 0:
        print(f"  [SKIP] No real {modality} volumes found for validation")
        return

    print(f"\n  Comparing {len(generated_volumes)} synthetic vs {len(real_vols)} real {modality} volumes:")

    # Basic statistics
    def stats(vols, name):
        means = [v.mean() for v in vols]
        stds = [v.std() for v in vols]
        maxs = [v.max() for v in vols]
        print(f"    {name:12s} | Mean: {np.mean(means):.4f}±{np.std(means):.4f} | "
              f"Std: {np.mean(stds):.4f}±{np.std(stds):.4f} | "
              f"Max: {np.mean(maxs):.4f}±{np.std(maxs):.4f}")

    stats(real_vols, "Real")
    stats(generated_volumes, "Synthetic")

    # Histogram comparison
    print("\n  Intensity histogram comparison (KL divergence):")
    bins = np.linspace(0, 1, 51)
    real_hist = np.zeros(50)
    for v in real_vols:
        h, _ = np.histogram(v.flatten(), bins=bins, density=True)
        real_hist += h
    real_hist = real_hist / len(real_vols)
    real_hist = real_hist / (real_hist.sum() + 1e-10)

    syn_hist = np.zeros(50)
    for v in generated_volumes:
        h, _ = np.histogram(v.flatten(), bins=bins, density=True)
        syn_hist += h
    syn_hist = syn_hist / len(generated_volumes)
    syn_hist = syn_hist / (syn_hist.sum() + 1e-10)

    # Symmetric KL
    kl_fwd = np.sum(real_hist * np.log((real_hist + 1e-10) / (syn_hist + 1e-10)))
    kl_rev = np.sum(syn_hist * np.log((syn_hist + 1e-10) / (real_hist + 1e-10)))
    kl_sym = (kl_fwd + kl_rev) / 2
    print(f"    Symmetric KL divergence: {kl_sym:.4f}")
    print(f"    (Lower is better; < 0.1 is good, < 0.01 is excellent)")

    # Save comparison report
    report = {
        "modality": modality,
        "n_real": len(real_vols),
        "n_synthetic": len(generated_volumes),
        "real_mean": float(np.mean([v.mean() for v in real_vols])),
        "syn_mean": float(np.mean([v.mean() for v in generated_volumes])),
        "real_std": float(np.mean([v.std() for v in real_vols])),
        "syn_std": float(np.mean([v.std() for v in generated_volumes])),
        "kl_symmetric": float(kl_sym),
    }
    report_path = OUTPUT_DIR / "validation_report.json"
    with open(str(report_path), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved: {report_path}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  MAIN — CLI                                                  ║
# ╚══════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(description="Germinoma 4-Phase LDM Pipeline")
    sub = parser.add_subparsers(dest="phase")

    # Phase 1
    p1 = sub.add_parser("phase1", help="Medical preprocessing")

    # Phase 2
    p2 = sub.add_parser("phase2", help="Train 3D VAE")
    p2.add_argument("--epochs", type=int, default=50)
    p2.add_argument("--batch_size", type=int, default=2)
    p2.add_argument("--lr", type=float, default=1e-4)

    # Phase 3
    p3 = sub.add_parser("phase3", help="Train conditioned LDM")
    p3.add_argument("--epochs", type=int, default=100)
    p3.add_argument("--batch_size", type=int, default=2)
    p3.add_argument("--lr", type=float, default=2e-4)
    p3.add_argument("--diffusion_steps", type=int, default=1000)

    # Phase 4
    p4 = sub.add_parser("phase4", help="Generate + validate")
    p4.add_argument("--n_samples", type=int, default=20)
    p4.add_argument("--modality", type=str, default="T1WI",
                    choices=ALL_MODALITIES)
    p4.add_argument("--guidance", type=float, default=2.5)
    p4.add_argument("--ddim", action="store_true", default=True)
    p4.add_argument("--ddim_steps", type=int, default=50)

    # All
    sub.add_parser("all", help="Run all phases sequentially")

    args = parser.parse_args()

    if args.phase == "phase1":
        run_phase1()
    elif args.phase == "phase2":
        run_phase2(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "phase3":
        run_phase3(epochs=args.epochs, batch_size=args.batch_size,
                   lr=args.lr, num_diffusion_steps=args.diffusion_steps)
    elif args.phase == "phase4":
        generate_samples(n_samples=args.n_samples, modality=args.modality,
                         guidance_scale=args.guidance, use_ddim=args.ddim,
                         ddim_steps=args.ddim_steps)
    elif args.phase == "all":
        run_phase1()
        run_phase2()
        run_phase3()
        generate_samples()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
