import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split


@dataclass
class GridInfo:
    nx: int
    ny: int
    nz: int
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_grid_info(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> GridInfo:
    xs = np.unique(x)
    ys = np.unique(y)
    zs = np.unique(z)
    return GridInfo(nx=len(xs), ny=len(ys), nz=len(zs), xs=xs, ys=ys, zs=zs)


def npz_to_volume(path: Path, class_map: dict[int, int]) -> tuple[np.ndarray, GridInfo]:
    with np.load(path) as data:
        required = {"x", "y", "z", "category"}
        if not required.issubset(data.files):
            missing = required.difference(data.files)
            raise ValueError(f"{path} missing keys: {sorted(missing)}")

        x = data["x"].astype(np.float64)
        y = data["y"].astype(np.float64)
        z = data["z"].astype(np.float64)
        category = data["category"].astype(np.int64)

    grid = infer_grid_info(x, y, z)
    xi = np.searchsorted(grid.xs, x)
    yi = np.searchsorted(grid.ys, y)
    zi = np.searchsorted(grid.zs, z)

    volume = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.int64)
    for raw_value in np.unique(category):
        if int(raw_value) not in class_map:
            raise ValueError(
                f"Unexpected category {raw_value} in {path}. "
                f"Expected one of {sorted(class_map.keys())}."
            )
    mapped = np.vectorize(class_map.get, otypes=[np.int64])(category)
    volume[xi, yi, zi] = mapped
    return volume, grid


class NPZVoxelDataset(Dataset):
    def __init__(self, file_paths: Sequence[Path], categories: Sequence[int]) -> None:
        self.file_paths = [Path(p) for p in file_paths]
        self.categories = [int(c) for c in categories]
        self.class_map = {cat: idx for idx, cat in enumerate(self.categories)}
        self.inverse_map = {idx: cat for cat, idx in self.class_map.items()}

        self.volumes: list[torch.Tensor] = []
        self.grid_info: GridInfo | None = None
        for path in self.file_paths:
            volume, grid = npz_to_volume(path, self.class_map)
            if self.grid_info is None:
                self.grid_info = grid
            else:
                if (grid.nx, grid.ny, grid.nz) != (
                    self.grid_info.nx,
                    self.grid_info.ny,
                    self.grid_info.nz,
                ):
                    raise ValueError(
                        f"Grid shape mismatch in {path}: "
                        f"{grid.nx, grid.ny, grid.nz} vs "
                        f"{self.grid_info.nx, self.grid_info.ny, self.grid_info.nz}"
                    )
            self.volumes.append(torch.from_numpy(volume))

        if self.grid_info is None:
            raise ValueError("Dataset is empty")

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.volumes[idx].long()


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VoxelVAE(nn.Module):
    def __init__(self, in_classes: int = 3, latent_channels: int = 8) -> None:
        super().__init__()

        self.enc1 = ConvBlock3D(in_classes, 16)
        self.down1 = nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1)
        self.enc2 = ConvBlock3D(32, 32)
        self.down2 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.enc3 = ConvBlock3D(64, 64)
        self.down3 = nn.Conv3d(64, 64, kernel_size=3, stride=2, padding=1)

        # VAE: separate 1x1 conv heads for mean and log-variance
        self.mu_head = nn.Conv3d(64, latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv3d(64, latent_channels, kernel_size=1)

        self.up1 = nn.ConvTranspose3d(latent_channels, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(64, 64)
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(32, 32)
        self.up3 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(16, 16)

        self.out_head = nn.Conv3d(16, in_classes, kernel_size=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mu, logvar), each shape (B, latent_channels, Lx, Ly, Lz)."""
        x = self.enc1(x)
        x = F.relu(self.down1(x), inplace=True)
        x = self.enc2(x)
        x = F.relu(self.down2(x), inplace=True)
        x = self.enc3(x)
        x = F.relu(self.down3(x), inplace=True)
        mu = self.mu_head(x)
        logvar = self.logvar_head(x)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z ~ N(mu, exp(logvar)) during training; return mu at eval time."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.up1(z), inplace=True)
        x = self.dec1(x)
        x = F.relu(self.up2(x), inplace=True)
        x = self.dec2(x)
        x = F.relu(self.up3(x), inplace=True)
        x = self.dec3(x)
        return self.out_head(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits, mu, logvar)."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# Alias kept for any existing code that imports VoxelAutoencoder
VoxelAutoencoder = VoxelVAE


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    beta: float = 1e-4,
) -> tuple[float, float, float, float]:
    """Returns (total_loss, recon_loss, kl_loss, accuracy)."""
    model.eval()
    running_total = 0.0
    running_recon = 0.0
    running_kl = 0.0
    running_acc = 0.0
    count = 0

    for target in loader:
        target = target.to(device)
        one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

        logits, mu, logvar = model(one_hot)
        recon_loss = F.cross_entropy(logits, target)
        kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
        loss = recon_loss + beta * kl_loss

        pred = logits.argmax(dim=1)
        acc = (pred == target).float().mean()

        batch_size = target.shape[0]
        running_total += float(loss.item()) * batch_size
        running_recon += float(recon_loss.item()) * batch_size
        running_kl += float(kl_loss.item()) * batch_size
        running_acc += float(acc.item()) * batch_size
        count += batch_size

    n = max(1, count)
    return running_total / n, running_recon / n, running_kl / n, running_acc / n


def save_reconstruction_example(
    model: nn.Module,
    dataset: NPZVoxelDataset,
    device: torch.device,
    output_dir: Path,
) -> None:
    model.eval()
    sample = dataset[0].unsqueeze(0).to(device)
    num_classes = len(dataset.categories)

    with torch.no_grad():
        one_hot = F.one_hot(sample, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
        logits, mu, logvar = model(one_hot)
        pred_class = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        latent_np = mu.squeeze(0).cpu().numpy()  # save mean as canonical latent

    pred_values = np.vectorize(dataset.inverse_map.get)(pred_class)

    grid = dataset.grid_info
    assert grid is not None
    xx, yy, zz = np.meshgrid(grid.xs, grid.ys, grid.zs, indexing="ij")

    out_npz = output_dir / "reconstruction_example.npz"
    np.savez_compressed(
        out_npz,
        x=xx.ravel(),
        y=yy.ravel(),
        z=zz.ravel(),
        category=pred_values.ravel(),
    )

    latent_file = output_dir / "latent_example.npy"
    np.save(latent_file, latent_np)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 3D convolutional autoencoder on categorical voxel grids")
    parser.add_argument("--data-glob", type=str, default="gift1_isim_*.npz")
    parser.add_argument("--categories", type=str, default="1,2,3")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="ae_runs")
    parser.add_argument("--beta", type=float, default=1e-4,
                        help="KL divergence weight. Small values preserve reconstruction; increase if you need tighter N(0,1) latent.")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)

    categories = [int(v.strip()) for v in args.categories.split(",") if v.strip()]
    if not categories:
        raise ValueError("categories cannot be empty")

    file_paths = sorted(Path(".").glob(args.data_glob))
    if not file_paths:
        raise ValueError(f"No files matched pattern: {args.data_glob}")

    dataset = NPZVoxelDataset(file_paths=file_paths, categories=categories)

    val_size = max(1, int(round(len(dataset) * args.val_fraction))) if len(dataset) > 1 else 0
    train_size = len(dataset) - val_size
    if train_size <= 0:
        train_size = len(dataset)
        val_size = 0

    if val_size > 0:
        train_ds, val_ds = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )
    else:
        train_ds = dataset
        val_ds = None

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        if val_ds is not None
        else None
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        if not args.allow_cpu:
            raise RuntimeError("CUDA GPU not available. Run on a GPU machine or pass --allow-cpu.")
        device = torch.device("cpu")
        print("CUDA not available. Falling back to CPU.")

    model = VoxelVAE(in_classes=len(categories), latent_channels=args.latent_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        count = 0

        for target in train_loader:
            target = target.to(device, non_blocking=True)
            one_hot = F.one_hot(target, num_classes=len(categories)).permute(0, 4, 1, 2, 3).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, mu, logvar = model(one_hot)
                recon_loss = F.cross_entropy(logits, target)
                kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
                loss = recon_loss + args.beta * kl_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            pred = logits.argmax(dim=1)
            acc = (pred == target).float().mean()

            batch_size = target.shape[0]
            running_loss += float(loss.item()) * batch_size
            running_acc += float(acc.item()) * batch_size
            count += batch_size

        train_loss = running_loss / max(1, count)
        train_acc = running_acc / max(1, count)

        if val_loader is not None:
            val_loss, val_recon, val_kl, val_acc = evaluate(
                model, val_loader, device, len(categories), beta=args.beta
            )
        else:
            val_loss, val_recon, val_kl, val_acc = train_loss, train_loss, 0.0, train_acc

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_recon={val_recon:.4f} "
            f"val_kl={val_kl:.4f} val_acc={val_acc:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_recon": val_recon,
                "val_kl": val_kl,
                "val_acc": val_acc,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / "best_model.pt")

    torch.save(model.state_dict(), output_dir / "last_model.pt")
    with open(output_dir / "train_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    save_reconstruction_example(model, dataset, device, output_dir)
    print(f"Saved outputs in: {output_dir}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
