import numpy as np
from pathlib import Path
import argparse, json

def main(mask_dir: str, num_classes: int, out_json: str = "class_weights.json", scheme: str = "median_freq"):
    write_class_weights(Path(mask_dir).glob("*.npy"), num_classes, out_json, scheme)


def write_class_weights(files, num_classes, out_json, scheme="median_freq"):
    counts = np.zeros(num_classes, dtype=np.int64)
    for p in files:
        y = np.load(p, allow_pickle=False)
        if not np.isin(y, np.arange(num_classes)).all():
            raise ValueError(f"Etiquetas fuera de rango en {p}")
        counts += np.bincount(y.astype(np.int64).ravel(), minlength=num_classes)

    present = counts > 0
    if not present.any():
        raise ValueError("Se necesitan máscaras de entrenamiento para calcular pesos.")
    freqs = counts[present] / counts.sum()

    if scheme == "median_freq":
        w = np.median(freqs[freqs>0]) / np.clip(freqs, 1e-12, None)
    elif scheme == "inv_log":
        w = 1.0 / np.log1p(np.clip(freqs, 1e-12, None))
    elif scheme == "inv":
        w = 1.0 / np.clip(freqs, 1e-12, None)
    else:
        raise ValueError("Unknown scheme")

    # normalize so mean ≈ 1 (keeps CE scale reasonable)
    weights = np.ones(num_classes, dtype=float)
    weights[present] = w / w.mean()
    with open(out_json, "w") as output:
        json.dump({"counts": counts.tolist(), "weights": weights.tolist()}, output)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_dir", required=True)
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--out_json", default="class_weights.json")
    ap.add_argument("--scheme", default="median_freq", choices=["median_freq","inv_log","inv"])
    args = ap.parse_args()
    main(args.mask_dir, args.num_classes, args.out_json, args.scheme)
