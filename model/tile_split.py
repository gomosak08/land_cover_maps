"""Emparejamiento de tiles y partición reproducible para entrenamiento y validación."""

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

def find_pairs(img_dir: str, mask_dir: str, require_mask: bool = True) -> List[Tuple[str, str]]:
    img_dir = Path(img_dir); mask_dir = Path(mask_dir)
    img_paths = {p.stem: p for p in img_dir.glob('*.npy')}
    mask_paths = {p.stem: p for p in mask_dir.glob('*.npy')}
    keys = sorted(set(img_paths.keys()) & set(mask_paths.keys())) if require_mask else sorted(img_paths.keys())
    pairs = []
    for k in keys:
        ip = img_paths[k]
        mp = mask_paths.get(k, None)
        if require_mask and mp is None:
            continue
        pairs.append((str(ip), str(mp)))
    return pairs

def stratify_key(mask_path: str, minority_set: set) -> int:
    """0: sin minoritarias; 1: contiene alguna minoritaria."""
    try:
        m = np.load(mask_path)
        return int(np.isin(m, list(minority_set)).any())
    except Exception:
        return 0

def train_val_split(
    pairs: List[Tuple[str, str]],
    val_ratio: float = 0.2,
    seed: int = 1337,
    minority_classes: Optional[List[int]] = None,
    stratify: bool = True
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    rng = random.Random(seed)
    if stratify and minority_classes is not None:
        minority_set = set(minority_classes)
        group0, group1 = [], []
        for ip, mp in pairs:
            (group1 if stratify_key(mp, minority_set) == 1 else group0).append((ip, mp))
        def split_group(group):
            rng.shuffle(group); n_val = int(round(len(group) * val_ratio))
            return group[n_val:], group[:n_val]
        tr0, va0 = split_group(group0); tr1, va1 = split_group(group1)
        train = tr0 + tr1; val = va0 + va1
    else:
        pairs = pairs.copy(); rng.shuffle(pairs)
        n_val = int(round(len(pairs) * val_ratio))
        val = pairs[:n_val]; train = pairs[n_val:]
    rng.shuffle(train); rng.shuffle(val)
    return train, val
