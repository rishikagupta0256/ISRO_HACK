import sys
sys.path.append(".")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from preprocessing.preprocess import load_processed_band, load_rgb_composite
from training.dataset import extract_patches, IRColorizationDataset
from models.generator import GeneratorUNet
from models.discriminator import PatchGANDiscriminator

# Placeholders — replace with YOUR actual file paths and MTL.txt values
IR_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"

RED_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B4.TIF"

GREEN_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B3.TIF"

BLUE_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B2.TIF"
MULT, ADD = 2.75e-05, -0.2

# --- Load full scene (no resizing here — we want the FULL scene to tile) ---
ir_full = load_processed_band(IR_PATH, MULT, ADD, target_size=(1024, 1024))
scales = {'B2': (MULT, ADD), 'B3': (MULT, ADD), 'B4': (MULT, ADD)}
rgb_full = load_rgb_composite(RED_PATH, GREEN_PATH, BLUE_PATH, scales, target_size=(1024, 1024))

ir_patches, rgb_patches = extract_patches(ir_full, rgb_full, patch_size=256, stride=64
                                          )
print(f"Extracted {len(ir_patches)} training patches from this scene.")

dataset = IRColorizationDataset(ir_patches, rgb_patches)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator = GeneratorUNet().to(device)
discriminator = PatchGANDiscriminator().to(device)

criterion_gan = nn.MSELoss()   # LSGAN-style adversarial loss (more stable than plain GAN loss)
criterion_l1 = nn.L1Loss()
lambda_l1 = 100

opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

EPOCHS = 20   # Start with 20 for the hackathon. Increase later if needed.

print("Starting training...")

for epoch in range(EPOCHS):

    print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

    for batch_idx, (ir_batch, rgb_batch) in enumerate(dataloader):

        if batch_idx == 0:
            print("First batch started...")

        ir_batch = ir_batch.to(device)
        rgb_batch = rgb_batch.to(device)

        # ---------------- Generator ----------------
        opt_g.zero_grad()

        fake_rgb = generator(ir_batch)

        pred_fake = discriminator(ir_batch, fake_rgb)

        valid = torch.ones_like(pred_fake)

        loss_gan = criterion_gan(pred_fake, valid)
        loss_l1 = criterion_l1(fake_rgb, rgb_batch)

        loss_g = loss_gan + lambda_l1 * loss_l1

        loss_g.backward()
        opt_g.step()

        # ---------------- Discriminator ----------------
        opt_d.zero_grad()

        pred_real = discriminator(ir_batch, rgb_batch)
        loss_real = criterion_gan(pred_real, torch.ones_like(pred_real))

        pred_fake = discriminator(ir_batch, fake_rgb.detach())
        loss_fake = criterion_gan(pred_fake, torch.zeros_like(pred_fake))

        loss_d = (loss_real + loss_fake) * 0.5

        loss_d.backward()
        opt_d.step()

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"G Loss: {loss_g.item():.4f} | "
        f"D Loss: {loss_d.item():.4f}"
    )

    # Save every 5 epochs
    if (epoch + 1) % 5 == 0:
        checkpoint_path = f"weights/pix2pix_generator_epoch_{epoch+1}.pth"
        torch.save(generator.state_dict(), checkpoint_path)
        print(f"✅ Saved checkpoint: {checkpoint_path}")

# Final model
torch.save(generator.state_dict(), "weights/pix2pix_generator.pth")
print("\n🎉 Training complete!")