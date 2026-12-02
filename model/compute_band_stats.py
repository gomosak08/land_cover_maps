# compute_band_stats.py
import numpy as np
from pathlib import Path
import argparse
import random

def main(img_dir: str, out_path: str = "band_stats.npz", sample: int = 200):
    img_dir = Path(img_dir)
    files = sorted([p for p in img_dir.glob("*.npy")], key=lambda p: int(p.stem))
    if not files:
        raise RuntimeError(f"No .npy files found in {img_dir}")

    if sample and sample < len(files):
        files = random.sample(files, sample)

    write_band_stats(files, out_path)


def write_band_stats(files, out_path):
    total = None
    squares = None
    pixels = 0
    for path in files:
        tile = np.load(path, allow_pickle=False)
        values = tile.reshape(tile.shape[0], -1).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"La imagen contiene valores inválidos: {path}")
        band_sum = values.sum(axis=1)
        band_squares = np.square(values).sum(axis=1)
        if total is None:
            total = band_sum
            squares = band_squares
        else:
            total += band_sum
            squares += band_squares
        pixels += values.shape[1]

    if not pixels:
        raise ValueError("Se necesitan tiles de entrenamiento para calcular estadísticas.")
    mean = total / pixels
    std = np.sqrt(np.maximum(squares / pixels - np.square(mean), 0))
    std[std == 0] = 1
    np.savez(out_path, mean=mean.astype(np.float32), std=std.astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True, help="Folder with (C,H,W) .npy tiles")
    ap.add_argument("--out_path", default="band_stats.npz")
    ap.add_argument("--sample", type=int, default=200, help="Number of tiles to sample (0 = all)")
    args = ap.parse_args()
    main(args.img_dir, args.out_path, args.sample)
