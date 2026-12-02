"""Figuras y resumen de arquitectura para la evaluación de segmentación."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
import torch

CLASSES = ("No aplica", "Forestal", "Agrícola", "Praderas", "Agua", "Asentamientos", "Otras tierras")


def write_model_summary(model, example, cfg, path):
    layers = []
    handles = []

    def register(name, layer):
        def record(module, inputs, output):
            parameters = sum(p.numel() for p in module.parameters(recurse=False))
            shape = tuple(output.shape) if isinstance(output, torch.Tensor) else type(output).__name__
            layers.append(f"{name:<75} {type(module).__name__:<22} {str(shape):<25} {parameters:>12,}")

        handles.append(layer.register_forward_hook(record))

    for name, layer in model.named_modules():
        if not list(layer.children()):
            register(name, layer)
    try:
        with torch.inference_mode():
            output = model(example)
    finally:
        for handle in handles:
            handle.remove()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = [
        f"{name:<65} {sum(p.numel() for p in module.parameters()):>12,}"
        for name, module in model.named_modules()
        if name in {"model.encoder", "model.encoder.optical", "model.encoder.auxiliary",
                    "model.encoder.fuse", "model.decoder", "model.segmentation_head", "proj"}
    ]
    path.write_text(
        f"Configuración del checkpoint\n{cfg}\n\n"
        f"Entrada de ejemplo: {tuple(example.shape)}\nSalida: {tuple(output.shape)}\n"
        f"Módulos hoja: {len(handles)}\nLlamadas a módulos hoja: {len(layers)}\n"
        f"Parámetros totales: {total:,}\nEntrenables: {trainable:,}\nCongelados: {total - trainable:,}\n"
        f"Memoria de parámetros: {sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20:.2f} MiB\n\n"
        "Parámetros por bloque (los subbloques del encoder se incluyen en su total)\n"
        + "\n".join(groups) + "\n\n"
        + f"{'Capa':<75} {'Tipo':<22} {'Forma de salida':<25} {'Parámetros':>12}\n"
        + "\n".join(layers) + f"\n\nArquitectura completa\n{model}\n",
        encoding="utf-8",
    )
    print(f"Parámetros: {total:,} totales, {trainable:,} entrenables.")


def plot_confusion(matrix, output_dir):
    counts = matrix.numpy()
    total_by_class = counts.sum(axis=1, keepdims=True)
    percent = np.divide(counts * 100.0, total_by_class, where=total_by_class > 0,
                        out=np.zeros_like(counts, dtype=float))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for ax, colors, values, title, fmt in (
        (axes[0], np.log1p(counts), counts, "Conteo de píxeles (color en escala log)", ",d"),
        (axes[1], percent, percent, "Porcentaje dentro de la clase real", ".1f"),
    ):
        ax.imshow(colors, cmap="Blues")
        threshold = colors.max() * 0.55
        for (row, col), value in np.ndenumerate(values):
            annotation = "—" if fmt == ".1f" and not total_by_class[row, 0] else format(value, fmt)
            ax.text(col, row, annotation, ha="center", va="center", fontsize=8,
                    color="white" if colors[row, col] > threshold else "#101828")
        ax.set(title=title, xlabel="Clase predicha", ylabel="Clase real")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
    save(fig, output_dir / "matriz_confusion.png")


def plot_class_metrics(iou, precision, recall, f1, output_dir):
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    positions = np.arange(len(CLASSES))
    for i, (name, values) in enumerate((("IoU", iou), ("Precisión", precision), ("Recall", recall), ("F1 / Dice", f1))):
        ax.bar(positions + (i - 1.5) * .19, values.numpy() * 100, .19, label=name)
    ax.set_xticks(positions, CLASSES, rotation=25, ha="right")
    ax.set(ylabel="Porcentaje", ylim=(0, 100), title="Métricas acumuladas por clase")
    ax.legend(ncols=4)
    save(fig, output_dir / "metricas_por_clase.png")


def plot_history(path, run_name, output_dir, selection_metric="mIoU"):
    if not path.is_file():
        print(f"Historial no disponible: {path}")
        return
    history = pd.read_csv(path)
    if "run_name" in history:
        history = history[history["run_name"] == run_name]
    if history.empty or "epoch" not in history:
        print(f"El historial no contiene épocas de {run_name}: {path}")
        return
    history = history.sort_values("epoch")
    per_class = {f"IoU_{i}": label for i, label in enumerate(CLASSES)}
    panels = [
        ("Pérdida", {"train_loss": "Entrenamiento", "val_loss": "Validación"}, 1),
        ("Validación", {"mIoU": "mIoU por lote", "mIoU_1_6": "mIoU global 1–6", "val_accuracy": "Exactitud por píxel"}, 100),
        ("IoU por clase", per_class, 100),
        ("Tasa de aprendizaje al final de cada época", {"lr": "LR"}, 1),
    ]
    available = []
    for title, columns, scale in panels:
        columns = {key: label for key, label in columns.items() if key in history and history[key].notna().any()}
        if columns:
            available.append((title, columns, scale))
    if not available:
        print(f"El historial no contiene métricas gráficas: {path}")
        return
    fig, axes = plt.subplots(len(available), 1, figsize=(10, 2.9 * len(available)), layout="constrained")
    if selection_metric in history and history[selection_metric].notna().any():
        best_epoch = history.loc[history[selection_metric].idxmax(), "epoch"]
    else:
        best_epoch = None
    for ax, (title, columns, scale) in zip(np.atleast_1d(axes), available):
        for key, label in columns.items():
            ax.plot(history["epoch"], history[key] * scale, label=label, marker="." if len(history) == 1 else None)
        if best_epoch is not None:
            ax.axvline(best_epoch, color="0.45", linestyle="--", alpha=.65)
        ax.set(title=title, xlabel="Época", ylabel="%" if scale == 100 else None)
        ax.legend(ncols=min(4, len(columns)))
        ax.grid(alpha=.2)
    save(fig, output_dir / "curvas_entrenamiento.png")
    missing = [label for key, label in (("val_loss", "pérdida de validación"), ("lr", "tasa de aprendizaje"))
               if key not in history or not history[key].notna().any()]
    if missing:
        print("El historial no registró: " + ", ".join(missing) + ".")


def plot_examples(examples, mean, std, output_dir):
    cmap = ListedColormap(["#d1d5db", "#176537", "#f1be43", "#a4c969", "#2879c9", "#cc4556", "#8d705e"])
    norm = BoundaryNorm(np.arange(len(CLASSES) + 1) - 0.5, cmap.N)
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 2.8 * len(examples)), squeeze=False, layout="constrained")
    for row, (image, label, prediction) in zip(axes, examples):
        rgb = image[[2, 1, 0]].numpy() * np.asarray(std)[[2, 1, 0], None, None]
        rgb += np.asarray(mean)[[2, 1, 0], None, None]
        low, high = np.percentile(rgb, [2, 98])
        row[0].imshow(np.clip((rgb - low) / max(high - low, 1e-8), 0, 1).transpose(1, 2, 0))
        row[1].imshow(label, cmap=cmap, norm=norm, interpolation="nearest")
        plotted = row[2].imshow(prediction, cmap=cmap, norm=norm, interpolation="nearest")
        for ax in row:
            ax.set_axis_off()
    for ax, title in zip(axes[0], ("Imagen RGB", "Máscara de referencia", "Predicción")):
        ax.set_title(title)
    bar = fig.colorbar(plotted, ax=axes.ravel(), orientation="horizontal", ticks=range(len(CLASSES)), shrink=.92)
    bar.ax.set_xticklabels(CLASSES, rotation=25, ha="right")
    save(fig, output_dir / "ejemplos_validacion.png")


def save(fig, path: Path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
