"""
End-to-End Germinoma Synthetic Data Pipeline
=============================================
Orchestrates all modules in sequence:

  1. Clinical Metadata Generation   (tabular patient cohort)
  2. 3D Volume Generation           (anatomically-guided NIfTI + masks)
  3. DICOM Compliance Validation    (header / spacing checks)
  4. VAE Pre-Training               (latent-space compression)
  5. Conditional 3D LDM Training    (diffusion model with CFG)
  6. LDM Sampling                   (generate new 3D volumes)
  7. Radiomic Feature Extraction    (1,688 features via PyRadiomics)
  8. Histogram Consistency Check    (distribution divergence)

Usage:
  python run_pipeline.py                  # full pipeline
  python run_pipeline.py --skip-train     # skip VAE + LDM training
  python run_pipeline.py --only-generate  # only sample from trained models
"""

import subprocess
import os
import sys
import argparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "germinoma_ldm", "scripts")
PYTHON = sys.executable


def run(script, desc, args=None):
    """Run a script and abort on failure."""
    path = os.path.join(BASE, script)
    cmd = [PYTHON, path] + (args or [])
    print(f"\n{'='*60}")
    print(f"▶  {desc}")
    print(f"   {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n❌ FAILED: {script}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Germinoma LDM Pipeline")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip VAE and LDM training steps")
    parser.add_argument("--only-generate", action="store_true",
                        help="Only run sampling + validation (requires trained models)")
    parser.add_argument("--n-patients", type=int, default=100,
                        help="Number of synthetic patients to generate")
    parser.add_argument("--epochs-vae", type=int, default=20)
    parser.add_argument("--epochs-ldm", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=2.0)
    args = parser.parse_args()

    print("\n🚀 Germinoma Synthetic Data Pipeline")
    print("   Based on 2025 Scientific Data journal specifications\n")

    if not args.only_generate:
        # Step 1: Clinical Metadata
        run("clinical_metadata.py",
            "Step 1/8 — Generating clinical metadata (demographics, biomarkers)")

        # Step 2: 3D Volume Generation
        run("volume_generator.py",
            "Step 2/8 — Generating 3D NIfTI volumes + segmentation masks")

        # Step 3: DICOM Validation
        run("dicom_validator.py",
            "Step 3/8 — Validating NIfTI header compliance")

    if not args.skip_train and not args.only_generate:
        # Step 4: VAE Training
        run("train_vae.py",
            "Step 4/8 — Training 3D Variational Autoencoder")

        # Step 5: LDM Training
        run("ldm_3d.py",
            "Step 5/8 — Training Conditional 3D Latent Diffusion Model",
            args=["--train", "--epochs", str(args.epochs_ldm)])

    # Step 6: LDM Sampling
    run("ldm_3d.py",
        "Step 6/8 — Sampling synthetic volumes with CFG",
        args=["--sample",
               "--n_samples", str(args.n_samples),
               "--guidance", str(args.guidance)])

    # Step 7: Radiomic Validation
    run("radiomic_validation.py",
        "Step 7/8 — Extracting & validating radiomic features (1,688 per volume)")

    # Step 8: Histogram Consistency
    run("histogram_consistency.py",
        "Step 8/8 — Histogram consistency check (L1 / KL / EMD divergence)")

    print("\n" + "=" * 60)
    print("✅ PIPELINE FINISHED SUCCESSFULLY!")
    print("=" * 60)
    print("\n📁 Output locations:")
    print("   Clinical metadata  → germinoma_ldm/outputs/clinical_metadata.csv")
    print("   NIfTI volumes      → germinoma_ldm/outputs/synthetic_nifti/")
    print("   Segmentation masks → germinoma_ldm/outputs/segmentations/")
    print("   LDM samples        → germinoma_ldm/outputs/ldm_samples/")
    print("   Radiomic features  → germinoma_ldm/outputs/radiomic_features.csv")
    print()


if __name__ == "__main__":
    main()