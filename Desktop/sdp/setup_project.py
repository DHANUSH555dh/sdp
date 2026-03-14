import os

print("Starting project setup...")

base = "germinoma_ldm"

folders = [
    f"{base}/data/raw",
    f"{base}/data/processed",
    f"{base}/data/augmented",
    f"{base}/data/latents",
    f"{base}/models",
    f"{base}/outputs/generated_latents",
    f"{base}/outputs/synthetic_images",
    f"{base}/scripts"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print("Created:", folder)

# create requirements file
with open(f"{base}/requirements.txt", "w") as f:
    f.write("""torch
torchvision
numpy
pillow
matplotlib
tqdm
opencv-python
""")

print("\n✅ Project folder created successfully!")