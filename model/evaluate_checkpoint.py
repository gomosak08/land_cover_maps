"""Evalúa un checkpoint y genera gráficas y un resumen de arquitectura."""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_loading import build_val_dataset
from evaluation_plots import plot_class_metrics, plot_confusion, plot_examples, plot_history, write_model_summary
from experiments_runner import load_band_stats, load_class_weights
from metrics import confusion_iou, pixel_confusion
from model_creation import build_model
from prepare_training import DEFAULT_TILES, NUM_BANDS, NUM_CLASSES, TILE_SIZE, add_split_arguments


def print_metrics(matrix, output_dir):
    true_count = matrix.sum(dim=1)
    predicted_count = matrix.sum(dim=0)
    correct = matrix.diag()
    iou = confusion_iou(matrix)
    precision = correct / predicted_count
    recall = correct / true_count
    f1 = 2 * correct / (true_count + predicted_count)

    print("Matriz de confusión (filas: clase real; columnas: clase predicha)")
    print("Real/Predicho" + "".join(f"{i:>12}" for i in range(NUM_CLASSES)))
    for class_id, row in enumerate(matrix.tolist()):
        print(f"{class_id:>13}" + "".join(f"{value:>12,d}" for value in row))

    print(f"\n{'Clase':>5} {'Píxeles reales':>16} {'Predichos':>12} {'IoU':>9} {'Precisión':>10} {'Recall':>9} {'F1/Dice':>9}")
    for i in range(NUM_CLASSES):
        scores = [f"{metric[i]:.2%}" if metric[i].isfinite() else "—"
                  for metric in (iou, precision, recall, f1)]
        print(f"{i:>5} {true_count[i]:>16,d} {predicted_count[i]:>12,d}"
              f" {scores[0]:>9} {scores[1]:>10} {scores[2]:>9} {scores[3]:>9}")
    print(f"\nExactitud por píxel: {correct.sum() / matrix.sum():.2%}")
    print(f"mIoU global: {iou.nanmean():.2%}")
    print(f"mIoU global de clases 1–6: {iou[1:].nanmean():.2%}")
    plot_class_metrics(iou, precision, recall, f1, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tiles_dir", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--band_stats", type=Path)
    parser.add_argument("--logit_adjustment", type=float, default=0.0,
                        help="Resta este factor por el logaritmo de cada peso de clase antes de predecir")
    parser.add_argument("--class_weights", type=Path, help="JSON de pesos de clase usados al entrenar")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--history", type=Path, help="Ruta a metrics_log.csv")
    parser.add_argument("--output_dir", type=Path, help="Carpeta del informe y las gráficas")
    add_split_arguments(parser)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch debe ser positivo.")

    if not math.isfinite(args.logit_adjustment) or args.logit_adjustment < 0:
        parser.error("--logit_adjustment debe ser un número finito y no negativo.")

    root = args.tiles_dir
    adjustment = None
    if args.logit_adjustment:
        weights_path = args.class_weights or root / "class_weights.json"
        if not weights_path.is_file():
            parser.error(f"No se encontraron los pesos de clase: {weights_path}")
        weights = load_class_weights(weights_path, NUM_CLASSES)
        if not torch.isfinite(weights).all() or not (weights > 0).all():
            parser.error("El ajuste requiere pesos de clase positivos y finitos.")
        adjustment = args.logit_adjustment * weights.log().view(1, NUM_CLASSES, 1, 1)

    mean, std = load_band_stats(args.band_stats or root / "band_stats.npz", expect_c=NUM_BANDS)
    dataset = build_val_dataset(
        mean, std, TILE_SIZE, [int(value) for value in args.minority.split(",") if value.strip()],
        str(root / "img_data"), str(root / "img_mask"), val_ratio=args.val_ratio, seed=args.seed_split,
    )
    if not dataset:
        parser.error("La partición de validación está vacía.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    run_dir = args.checkpoint.parent
    if run_dir.name == "ckpt":
        run_dir = run_dir.parent
    report_name = f"evaluacion_{args.checkpoint.stem}"
    if adjustment is not None:
        report_name += f"_ajuste_{args.logit_adjustment}"
    output_dir = args.output_dir or run_dir / report_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg["model_variant"], NUM_BANDS, NUM_CLASSES,
                        encoder_name=cfg.get("encoder_name", "resnet34"), encoder_weights=None)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    if adjustment is not None:
        adjustment = adjustment.to(device)
        print(f"Ajuste de logits: {args.logit_adjustment} con {weights_path}.")
    example, _ = dataset[0]
    write_model_summary(model, example.unsqueeze(0).to(device), cfg, output_dir / "arquitectura.txt")
    plot_history(args.history or run_dir / "metrics_log.csv", cfg["run_name"], output_dir,
                 selection_metric=cfg.get("selection_metric", "mIoU"))
    loader = DataLoader(dataset, batch_size=args.batch)
    examples = []
    matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), device=device, dtype=torch.int64)
    print(f"Evaluando {len(dataset)} tiles de validación en {device}.", flush=True)
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            if not torch.isfinite(logits).all():
                raise RuntimeError("El modelo produjo logits no finitos durante la validación.")
            if adjustment is not None:
                logits = logits - adjustment
            predictions = logits.argmax(dim=1)
            remaining = 4 - len(examples)
            if remaining:
                examples.extend(zip(images[:remaining], labels[:remaining], predictions[:remaining].cpu()))
            matrix += pixel_confusion(predictions, labels.to(device), NUM_CLASSES)

    matrix = matrix.cpu()
    if matrix.sum().item() != len(dataset) * TILE_SIZE ** 2:
        raise RuntimeError("El conteo de la matriz no coincide con los píxeles de validación.")
    print_metrics(matrix, output_dir)
    plot_confusion(matrix, output_dir)
    plot_examples(examples, mean, std, output_dir)
    print(f"Informe y gráficas guardados en {output_dir}")


if __name__ == "__main__":
    main()
