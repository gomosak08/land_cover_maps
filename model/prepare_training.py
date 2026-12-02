"""Genera las estadísticas y pesos de entrenamiento a partir de tiles ya cortados."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from compute_band_stats import write_band_stats
from compute_class_weights import write_class_weights
from tile_split import find_pairs, train_val_split

DEFAULT_TILES = Path(__file__).resolve().parents[1] / "data" / "entrenamiento" / "tiles_256"
NUM_CLASSES = 7
NUM_BANDS = 25
TILE_SIZE = 256


def add_split_arguments(parser):
    parser.add_argument("--minority", default="4,5,6", help="Clases minoritarias separadas por coma")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed_split", type=int, default=1337, help="Semilla para el split train/val")


def prepare_training(tiles_dir, val_ratio, seed, minority_classes):
    img_dir = tiles_dir / "img_data"
    mask_dir = tiles_dir / "img_mask"
    pairs = find_pairs(img_dir, mask_dir)
    if len(pairs) < 2:
        raise ValueError(f"Se necesitan al menos dos pares .npy en {img_dir} y {mask_dir}.")
    if any(len(list(directory.glob("*.npy"))) != len(pairs) for directory in (img_dir, mask_dir)):
        raise ValueError("Cada imagen debe tener una máscara con el mismo nombre y viceversa.")
    if not 0 < val_ratio < 1:
        raise ValueError("--val_ratio debe estar entre 0 y 1.")

    for image_path, mask_path in pairs:
        image = np.load(image_path, mmap_mode="r", allow_pickle=False)
        mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if image.shape != (NUM_BANDS, TILE_SIZE, TILE_SIZE):
            raise ValueError(f"Forma de imagen inesperada en {image_path}: {image.shape}")
        if mask.shape != (TILE_SIZE, TILE_SIZE) or not np.isin(mask, np.arange(NUM_CLASSES)).all():
            raise ValueError(f"Se espera una máscara de 256 × 256 con clases de 0 a 6: {mask_path}")

    train, val = train_val_split(pairs, val_ratio, seed, minority_classes)
    if not train or not val:
        raise ValueError("La partición produjo un conjunto vacío. Ajusta --val_ratio o agrega pares.")

    stats_path = tiles_dir / "band_stats.npz"
    weights_path = tiles_dir / "class_weights.json"
    with TemporaryDirectory(dir=tiles_dir) as temp_dir:
        stats_tmp = Path(temp_dir) / stats_path.name
        weights_tmp = Path(temp_dir) / weights_path.name
        write_band_stats((image for image, _ in train), stats_tmp)
        write_class_weights((mask for _, mask in train), NUM_CLASSES, weights_tmp)
        stats_tmp.replace(stats_path)
        weights_tmp.replace(weights_path)

    print(f"{len(train)} pares de entrenamiento y {len(val)} de validación.")
    print(f"Archivos generados en {tiles_dir}: {stats_path.name}, {weights_path.name}")
    return stats_path, weights_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles_dir", type=Path, default=DEFAULT_TILES)
    add_split_arguments(parser)
    args = parser.parse_args()
    try:
        minority = [int(value) for value in args.minority.split(",") if value.strip()]
        prepare_training(args.tiles_dir, args.val_ratio, args.seed_split, minority)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
