"""
mnist_gan.py — DCGAN trained on MNIST.
Results are mid — digits are recognizable but blurry. Architecture is probably too small.
Saves sample images every 10 epochs to samples/ directory.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
import matplotlib.pyplot as plt

# hyperparameters
LATENT_DIM = 100
BATCH_SIZE = 128
LR_G = 2e-4
LR_D = 2e-4
BETAS = (0.5, 0.999)  # Adam betas — 0.5 for first moment is standard for GANs
EPOCHS = 50
SAMPLE_EVERY = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLES_DIR = "samples"


def get_dataloader() -> torch.utils.data.DataLoader:
    """Load MNIST with normalization to [-1, 1] (to match tanh output of generator)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # mean=0.5, std=0.5 -> [-1, 1]
    ])
    dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    return torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)


class Generator(nn.Module):
    """
    Takes a random noise vector (latent_dim,) and generates a 28x28 image.
    Using transpose convolutions to upsample from the latent vector.

    Architecture: Linear -> reshape -> ConvTranspose2d blocks -> tanh
    """

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        # project and reshape noise to (256, 7, 7)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7),
            nn.ReLU(inplace=True),
        )

        # upsample: 7x7 -> 14x14 -> 28x28
        self.conv_blocks = nn.Sequential(
            # 256 x 7 x 7 -> 128 x 14 x 14
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 128 x 14 x 14 -> 64 x 28 x 28
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 64 x 28 x 28 -> 1 x 28 x 28
            nn.Conv2d(64, 1, kernel_size=3, padding=1),
            nn.Tanh(),  # output in [-1, 1], matches our data normalization
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(-1, 256, 7, 7)
        return self.conv_blocks(x)


class Discriminator(nn.Module):
    """
    Takes a 28x28 image and outputs a probability of it being real.
    Standard conv + leaky relu architecture.

    Using LeakyReLU instead of ReLU — helps with gradient flow for discriminator.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # 1 x 28 x 28 -> 64 x 14 x 14
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 64 x 14 x 14 -> 128 x 7 x 7
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 128 x 7 x 7 -> flatten -> binary output
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def weights_init(m: nn.Module):
    """Initialize conv and batchnorm weights — standard DCGAN trick."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def save_samples(generator: nn.Module, epoch: int, fixed_noise: torch.Tensor):
    """Generate and save a grid of sample images."""
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        samples = generator(fixed_noise)
        # denormalize from [-1, 1] to [0, 1] for saving
        samples = (samples + 1) / 2
        path = os.path.join(SAMPLES_DIR, f"epoch_{epoch:03d}.png")
        save_image(samples, path, nrow=8)
        print(f"  saved samples to {path}")
    generator.train()


def train():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    dataloader = get_dataloader()

    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    optimizer_G = optim.Adam(generator.parameters(), lr=LR_G, betas=BETAS)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D, betas=BETAS)

    criterion = nn.BCELoss()

    # fixed noise for consistent sample comparison across epochs
    fixed_noise = torch.randn(64, LATENT_DIM, device=DEVICE)

    real_label = 1.0
    fake_label = 0.0

    print(f"Training DCGAN on MNIST | device: {DEVICE}")
    print(f"Generator params: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}\n")

    g_losses, d_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0

        for i, (real_imgs, _) in enumerate(dataloader):
            real_imgs = real_imgs.to(DEVICE)
            current_batch = real_imgs.size(0)

            real_labels = torch.full((current_batch,), real_label, device=DEVICE)
            fake_labels = torch.full((current_batch,), fake_label, device=DEVICE)

            # --- train discriminator ---
            discriminator.zero_grad()

            # real images should be classified as real
            d_real = discriminator(real_imgs)
            loss_d_real = criterion(d_real, real_labels)
            loss_d_real.backward()

            # fake images should be classified as fake
            noise = torch.randn(current_batch, LATENT_DIM, device=DEVICE)
            fake_imgs = generator(noise)
            d_fake = discriminator(fake_imgs.detach())  # detach so we don't backprop into G
            loss_d_fake = criterion(d_fake, fake_labels)
            loss_d_fake.backward()

            optimizer_D.step()
            loss_D = loss_d_real.item() + loss_d_fake.item()

            # --- train generator ---
            generator.zero_grad()

            # generator wants discriminator to classify fakes as real
            d_fake_for_g = discriminator(fake_imgs)
            loss_G = criterion(d_fake_for_g, real_labels)  # trick: use real labels
            loss_G.backward()
            optimizer_G.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D

        avg_g = epoch_g_loss / len(dataloader)
        avg_d = epoch_d_loss / len(dataloader)
        g_losses.append(avg_g)
        d_losses.append(avg_d)

        print(f"epoch [{epoch:>3}/{EPOCHS}] | D loss: {avg_d:.4f} | G loss: {avg_g:.4f}")

        if epoch % SAMPLE_EVERY == 0:
            save_samples(generator, epoch, fixed_noise)

    # save final samples
    save_samples(generator, EPOCHS, fixed_noise)

    # plot loss curves
    plt.figure(figsize=(8, 4))
    plt.plot(g_losses, label="Generator")
    plt.plot(d_losses, label="Discriminator")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("DCGAN Training Losses")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLES_DIR, "loss_curve.png"), dpi=150)
    print(f"\nloss curve saved to {SAMPLES_DIR}/loss_curve.png")
    plt.close()


if __name__ == "__main__":
    train()
