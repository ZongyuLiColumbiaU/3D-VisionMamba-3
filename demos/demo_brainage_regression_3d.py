from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.vision_mamba3d import VisionMamba3DRegressor, VisionMamba3DConfig


@dataclass
class DemoConfig:
    image_size: tuple[int, int, int] = (96, 96, 96)
    num_samples: int = 32
    batch_size: int = 2
    epochs: int = 1
    lr: float = 1e-4
    device: str = "cuda"


class SyntheticBrainAgeDataset(Dataset):
    """
    Synthetic 3D regression dataset for brain-age-style prediction.

    The label is a pseudo-age in years. The synthetic MRI volume is generated
    with age-dependent ventricle enlargement, cortical thinning, and intensity shift.
    """

    def __init__(self, num_samples: int, image_size: tuple[int, int, int]) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.grid = self._make_grid(image_size)

    @staticmethod
    def _make_grid(image_size: tuple[int, int, int]):
        d, h, w = image_size
        zz, yy, xx = np.meshgrid(
            np.linspace(-1, 1, d),
            np.linspace(-1, 1, h),
            np.linspace(-1, 1, w),
            indexing="ij",
        )
        return zz, yy, xx

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(seed=idx + 2026)
        age = rng.uniform(20.0, 85.0)

        zz, yy, xx = self.grid

        # Brain envelope.
        brain_radius = 0.88 - 0.0025 * ((age - 20.0) / 65.0)
        brain = (zz**2 + (yy / 0.95) ** 2 + (xx / 0.92) ** 2) <= brain_radius**2

        # Ventricle-like structure enlarges with age.
        ventricle_radius = 0.12 + 0.08 * ((age - 20.0) / 65.0)
        ventricle = ((zz / 0.6) ** 2 + (yy / 0.35) ** 2 + (xx / 0.35) ** 2) <= ventricle_radius**2

        # Cortical ribbon proxy gets thinner with age.
        dist = np.sqrt(zz**2 + yy**2 + xx**2)
        cortical_shell = (dist < brain_radius) & (dist > brain_radius - (0.12 - 0.03 * ((age - 20.0) / 65.0)))

        image = np.zeros(self.image_size, dtype=np.float32)
        image += brain.astype(np.float32) * 0.55
        image += cortical_shell.astype(np.float32) * (0.20 - 0.05 * ((age - 20.0) / 65.0))
        image -= ventricle.astype(np.float32) * 0.35

        # Smooth bias field and aging-dependent contrast reduction.
        bias = 1.0 + 0.12 * (0.4 * zz - 0.2 * yy + 0.15 * xx)
        contrast_scale = 1.0 - 0.18 * ((age - 20.0) / 65.0)
        image *= bias.astype(np.float32) * contrast_scale
        image += rng.normal(0.0, 0.04, size=self.image_size).astype(np.float32)

        image = (image - image.mean()) / (image.std() + 1e-6)
        image = torch.from_numpy(image[None, ...])
        target = torch.tensor([age], dtype=torch.float32)
        return image, target


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo for 3D VisionMamba-3 regression.")
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--batch-size", default=2, type=int)
    parser.add_argument("--num-samples", default=32, type=int)
    parser.add_argument("--image-size", default=96, type=int)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    cfg = DemoConfig(
        image_size=(args.image_size, args.image_size, args.image_size),
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=str(device),
    )

    dataset = SyntheticBrainAgeDataset(num_samples=cfg.num_samples, image_size=cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)

    model_cfg = VisionMamba3DConfig(
        in_channels=1,
        out_channels=1,
        patch_size=4,
        dims=(64, 128, 256, 384),
        depths=(1, 1, 2, 2),
        d_state=64,
        expand=2,
        headdim=32,
        chunk_size=64,
    )
    model = VisionMamba3DRegressor(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    print(f"Running on device: {device}")
    print(f"Training samples: {len(dataset)}, batch size: {cfg.batch_size}")

    model.train()
    for epoch in range(cfg.epochs):
        running_loss = 0.0
        running_mae = 0.0
        for step, (image, target) in enumerate(loader, start=1):
            image = image.to(device)
            target = target.to(device)

            pred = model(image)
            loss = F.mse_loss(pred, target)
            mae = F.l1_loss(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_mae += mae.item()
            if step == 1:
                print(f"Epoch {epoch + 1} first batch input shape : {tuple(image.shape)}")
                print(f"Epoch {epoch + 1} first batch output shape: {tuple(pred.shape)}")

        avg_loss = running_loss / max(len(loader), 1)
        avg_mae = running_mae / max(len(loader), 1)
        print(f"Epoch {epoch + 1}/{cfg.epochs} - avg MSE: {avg_loss:.4f}, avg MAE: {avg_mae:.4f}")

    print("Demo finished successfully.")


if __name__ == "__main__":
    main()
