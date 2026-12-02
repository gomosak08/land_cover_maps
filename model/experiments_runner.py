# experiments_runner.py
from __future__ import annotations
import os, time, math, json, random, argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# === Módulos del proyecto ===
from data_loading import build_train_dataset, build_val_dataset
from loss_functions import build_losses
from model_creation import build_model
from metrics import confusion_iou, iou_per_class, pixel_confusion
from samplers import MinorityOversampler, build_aggressive_weighted_sampler
from prepare_training import DEFAULT_TILES, TILE_SIZE, add_split_arguments, prepare_training

# ------------------------------
# Configuración global
# ------------------------------
@dataclass
class GlobalCfg:
    seed: int = 1337
    in_channels: int = 25
    num_classes: int = 7
    tile_size: int = 512
    train_batch: int = 12
    val_batch: int = 12
    num_workers: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    amp: bool = True
    grad_clip: float = 1.0
    max_epochs: int = 80
    warmup_epochs: int = 5
    tta_scales: Tuple[float, ...] = (1.0,)

GC = GlobalCfg()

RESULTS_DIR = "results"
CKPT_DIR = os.path.join(RESULTS_DIR, "ckpt")

# ------------------------------
# Utilidades
# ------------------------------
def set_seed(s: int):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def load_band_stats(path: str, expect_c: Optional[int] = None) -> Tuple[List[float], List[float]]:
    d = np.load(path)
    mean = d["mean"].astype(float)
    std  = d["std"].astype(float)
    if expect_c is not None and len(mean) != expect_c:
        raise ValueError(f"band_stats ({len(mean)}) != in_channels ({expect_c})")
    return mean.tolist(), std.tolist()

def load_class_weights(path: str, num_classes: int) -> torch.Tensor:
    if not os.path.exists(path):
        # Fallback: pesos uniformes
        print(f"[WARN] {path} no encontrado. Usando pesos uniformes.")
        return torch.ones(num_classes, dtype=torch.float32)
    obj = json.load(open(path, "r"))
    w = obj.get("weights", None)
    if not isinstance(w, list) or len(w) != num_classes:
        raise ValueError(f"class_weights en {path} no coincide con num_classes={num_classes}")
    return torch.tensor(w, dtype=torch.float32)

def build_manual_multipliers(num_classes: int, boosts: Dict[int, float]) -> torch.Tensor:
    v = np.ones(num_classes, dtype=np.float32)
    for c, m in boosts.items():
        if 0 <= c < num_classes:
            v[c] = float(m)
    return torch.tensor(v, dtype=torch.float32)

def combine_weights(base: torch.Tensor, mult: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    w = base * mult
    if normalize:
        w = w * (len(w) / w.sum().clamp(min=1e-8))
    return w

# ------------------------------
# Config por ejecución
# ------------------------------
@dataclass
class RunConfig:
    run_name: str
    seed: int
    model_variant: str                     # 'dual_branch' | 'inflated' | 'projection'
    loss_name: str = 'ce'                  # 'ce'|'focal'|'tversky'|'cb_focal_tversky_lovasz'
    drw: bool = False                      # deferred re-weighting (warmup sin pesos)
    ohem_topk: Optional[float] = 0.3
    sampler: str = 'minority_oversampler'  # 'random'|'weighted'|'minority_oversampler'
    minority_center_prob: float = 0.95     # prob. de crops centrados en minoritarias (train)
    use_manual_boosts: bool = True         # aplicar boosts manuales a clases minoritarias
    encoder_weights: str | None = "imagenet"
    encoder_name: str = "resnet34"
    init_checkpoint: str | None = None
    weight_power: float = 1.0
    selection_metric: str = "mIoU"

# ------------------------------
# Entrenamiento / Validación
# ------------------------------
def train_validate(
    cfg: RunConfig,
    device: torch.device,
    band_mean: List[float],
    band_std: List[float],
    img_dir: str,
    mask_dir: str,
    val_ratio: float,
    seed_split: int,
    minority_classes: List[int],
    class_w_base: torch.Tensor,
    manual_mult: torch.Tensor,
    ckpt_dir: str = CKPT_DIR,
) -> Dict[str, Any]:

    set_seed(cfg.seed)

    # Datasets
    train_ds = build_train_dataset(
        band_mean=band_mean, band_std=band_std,
        tile_size=GC.tile_size, minority_classes=minority_classes,
        minority_center_prob=cfg.minority_center_prob,
        img_dir=img_dir, mask_dir=mask_dir,
        val_ratio=val_ratio, seed=seed_split, stratify=True,
        min_minor_pixels=256, max_center_tries=8,
        cutmix_p=0.30, cutmix_lam=0.5
    )
    val_ds = build_val_dataset(
        band_mean=band_mean, band_std=band_std,
        tile_size=GC.tile_size, minority_classes=minority_classes,
        img_dir=img_dir, mask_dir=mask_dir,
        val_ratio=val_ratio, seed=seed_split, stratify=True
    )

    # Sampler
    if cfg.sampler == 'weighted':
        sampler = build_aggressive_weighted_sampler(train_ds, alpha=0.85, gamma=2.0)
        train_loader = DataLoader(train_ds, batch_size=GC.train_batch, sampler=sampler,
                                  num_workers=GC.num_workers, pin_memory=True)
    elif cfg.sampler == 'minority_oversampler':
        sampler = MinorityOversampler(train_ds, minority_boost=6.0, epoch_mult=1.25)
        train_loader = DataLoader(train_ds, batch_size=GC.train_batch, sampler=sampler,
                                  num_workers=GC.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=GC.train_batch, shuffle=True,
                                  num_workers=GC.num_workers, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=GC.val_batch, shuffle=False,
                            num_workers=GC.num_workers, pin_memory=True)

    # Modelo
    model = build_model(
        variant=cfg.model_variant, in_channels=GC.in_channels, num_classes=GC.num_classes,
        encoder_weights=None if cfg.init_checkpoint else cfg.encoder_weights,
        encoder_name=cfg.encoder_name,
    )
    if cfg.init_checkpoint:
        checkpoint = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        print(f"Pesos inicializados desde {cfg.init_checkpoint}. Optimizador y scheduler nuevos.", flush=True)
    model = model.to(device)

    # Pérdidas: pesos combinados
    class_weights = combine_weights(
        base=class_w_base.to(device).pow(cfg.weight_power),
        mult=manual_mult.to(device) if cfg.use_manual_boosts else torch.ones_like(class_w_base).to(device),
        normalize=False
    )

    warm_loss = build_losses('focal' if cfg.drw else cfg.loss_name, class_weights=None, ohem_topk=None)
    full_loss = build_losses(cfg.loss_name, class_weights=class_weights, ohem_topk=cfg.ohem_topk)

    # Optimizador + LR schedule
    opt = torch.optim.AdamW(model.parameters(), lr=GC.lr, weight_decay=GC.weight_decay)

    def lr_lambda(step):
        total_steps = GC.max_epochs * max(1, len(train_loader))
        warmup_steps = GC.warmup_epochs * max(1, len(train_loader))
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = GC.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Loop
    history = []
    best_miou = -1.0
    best_epoch = -1
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, f"{cfg.run_name}_best.pth")

    for epoch in range(GC.max_epochs):
        model.train(); run_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(imgs)
                loss = warm_loss(logits, masks) if (cfg.drw and epoch < GC.warmup_epochs) else full_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if GC.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GC.grad_clip)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                sched.step()
            run_loss += loss.item() * imgs.size(0)
        train_loss = run_loss / len(train_loader.dataset)

        # Validación
        model.eval(); iou_sum = torch.zeros(GC.num_classes, dtype=torch.float32); n = 0
        val_loss_sum = torch.zeros((), device=device)
        confusion = torch.zeros((GC.num_classes, GC.num_classes), device=device, dtype=torch.long)
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                val_loss_sum += full_loss(logits, masks) * imgs.size(0)
                preds = torch.argmax(logits, dim=1)
                confusion += pixel_confusion(preds, masks, GC.num_classes)
                ious = iou_per_class(preds.cpu(), masks.cpu(), GC.num_classes)
                ious[torch.isnan(ious)] = 0.0
                iou_sum += ious; n += 1
        per_class = (iou_sum / max(1, n)).tolist()
        miou = float(np.mean(per_class))
        global_iou = confusion_iou(confusion)
        foreground_miou = global_iou[1:].nanmean().item()
        selection_score = foreground_miou if cfg.selection_metric == "mIoU_1_6" else miou

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss_sum.item() / max(1, len(val_loader.dataset)),
            'val_accuracy': (confusion.diag().sum() / confusion.sum()).item(),
            'lr': opt.param_groups[0]['lr'],
            'mIoU': miou,
            'mIoU_1_6': foreground_miou,
            **{f'global_IoU_{c}': score for c, score in enumerate(global_iou.tolist())},
            **{f'IoU_{c}': per_class[c] for c in range(GC.num_classes)}
        })

        if selection_score > best_miou:
            best_miou = selection_score; best_epoch = epoch + 1
            torch.save({'model': model.state_dict(), 'cfg': asdict(cfg)}, best_path)

        print(f"[{cfg.run_name}] {epoch+1}/{GC.max_epochs} loss={train_loss:.4f} mIoU={miou:.4f} mIoU_1_6={foreground_miou:.4f}", flush=True)

    return {
        'cfg': asdict(cfg),
        'history': history,
        'best_miou': best_miou,
        'best_epoch': best_epoch,
        'best_ckpt': best_path,
        'per_class_best': {k: history[best_epoch-1][k] for k in history[best_epoch-1] if k.startswith(('IoU_', 'global_IoU_')) or k == 'mIoU_1_6'}
    }

# ------------------------------
# Main
# ------------------------------
def build_experimental_runs(args):
    runs: List[RunConfig] = []
    seeds = [GC.seed]
    variants = ['inflated', 'projection'] if not args.runs_quick else ['inflated']

    for seed in seeds:
        for variant in variants:
            runs += [
                RunConfig(run_name=f"{variant}-ce-manual-{args.sampler}-mcp95-s{seed}", seed=seed,
                          model_variant=variant, loss_name='ce', drw=False, ohem_topk=0.3,
                          sampler=args.sampler, minority_center_prob=0.95,
                          use_manual_boosts=(not args.no_manual_boosts)),
                RunConfig(run_name=f"{variant}-focal-manual-{args.sampler}-mcp95-s{seed}", seed=seed,
                          model_variant=variant, loss_name='focal', drw=False, ohem_topk=0.3,
                          sampler=args.sampler, minority_center_prob=0.95,
                          use_manual_boosts=(not args.no_manual_boosts)),
                RunConfig(run_name=f"{variant}-cb_focal_tversky_lovasz-{args.sampler}-mcp95-s{seed}", seed=seed,
                          model_variant=variant, loss_name='cb_focal_tversky_lovasz', drw=True, ohem_topk=None,
                          sampler=args.sampler, minority_center_prob=0.95,
                          use_manual_boosts=False),
            ]

    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles_dir", type=Path, help="Carpeta con img_data e img_mask")
    parser.add_argument("--img_dir", help="Carpeta con imágenes .npy (C,H,W)")
    parser.add_argument("--mask_dir", help="Carpeta con máscaras .npy (H,W)")
    parser.add_argument("--band_stats")
    parser.add_argument("--class_weights")
    parser.add_argument("--weight_power", type=float, default=1.0,
                        help="Exponente de pesos de clase (0.5 usa su raíz cuadrada)")
    parser.add_argument("--selection_metric", choices=["mIoU", "mIoU_1_6"], default="mIoU",
                        help="Métrica de validación usada para guardar el mejor checkpoint")
    add_split_arguments(parser)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int, default=GC.num_workers)
    parser.add_argument("--tile_size", type=int, help="Lado del recorte en píxeles")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sampler", choices=["minority_oversampler", "weighted", "random"])
    parser.add_argument("--no_manual_boosts", action="store_true", help="Desactiva multiplicadores manuales a minoritarias")
    parser.add_argument("--model_variant", choices=["dual_branch", "inflated", "projection", "segformer_b2"],
                        help="Modelo de la corrida individual (por defecto: dual_branch)")
    parser.add_argument("--encoder", choices=["resnet34", "resnet50", "resnet101", "resnet152"],
                        help="Encoder ResNet de la corrida individual (por defecto: resnet34)")
    parser.add_argument("--init_checkpoint", type=Path, help="Carga pesos de un checkpoint en una corrida nueva")
    parser.add_argument("--output_dir", type=Path, help="Carpeta de resultados de la corrida")
    parser.add_argument("--from_scratch", action="store_true", help="Inicializa el encoder sin pesos de ImageNet")
    parser.add_argument("--experimental", action="store_true", help="Compara variantes y funciones de pérdida")
    parser.add_argument("--runs_quick", action="store_true", help="Activa el modo experimental con solo la variante inflated")
    args = parser.parse_args()
    if not 0 <= args.weight_power <= 1:
        parser.error("--weight_power debe estar entre 0 y 1.")
    experiments = args.experimental or args.runs_quick
    if experiments and (args.model_variant is not None or args.encoder is not None):
        parser.error("--model_variant y --encoder se usan en la corrida individual.")
    if args.model_variant == "segformer_b2" and args.encoder is not None:
        parser.error("segformer_b2 usa el encoder MiT-B2.")
    if args.init_checkpoint:
        if experiments or args.from_scratch:
            parser.error("--init_checkpoint requiere una corrida individual y reemplaza --from_scratch.")
        if not args.init_checkpoint.is_file():
            parser.error(f"No se encontró el checkpoint: {args.init_checkpoint}")
    if args.sampler is None:
        args.sampler = "minority_oversampler" if experiments else "random"
    if args.batch is None:
        args.batch = 12 if torch.cuda.is_available() else 2
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("--epochs y --batch deben ser positivos, y --workers no puede ser negativo.")
    explicit_dirs = args.img_dir is not None or args.mask_dir is not None
    if explicit_dirs and (args.tiles_dir is not None or not (args.img_dir and args.mask_dir)):
        parser.error("Indica --tiles_dir o el par --img_dir y --mask_dir.")
    if args.tile_size is None:
        args.tile_size = GC.tile_size if explicit_dirs else TILE_SIZE
    if args.tile_size <= 0 or args.tile_size % 32:
        parser.error("--tile_size debe ser un múltiplo positivo de 32")

    # Config dinámico desde CLI
    GC.max_epochs = args.epochs
    GC.tile_size = args.tile_size
    GC.train_batch = GC.val_batch = args.batch
    GC.lr = args.lr
    GC.num_workers = args.workers

    try:
        minority_classes = [int(x) for x in args.minority.split(",") if x.strip()]
        if explicit_dirs:
            stats_path = args.band_stats or "band_stats.npz"
            weights_path = args.class_weights or "class_weights.json"
        else:
            tiles_dir = args.tiles_dir or DEFAULT_TILES
            args.img_dir = str(tiles_dir / "img_data")
            args.mask_dir = str(tiles_dir / "img_mask")
            if args.band_stats and args.class_weights:
                stats_path, weights_path = args.band_stats, args.class_weights
            elif args.band_stats or args.class_weights:
                parser.error("Indica juntos --band_stats y --class_weights.")
            else:
                stats_path, weights_path = prepare_training(
                    tiles_dir, args.val_ratio, args.seed_split, minority_classes
                )
        band_mean, band_std = load_band_stats(stats_path, expect_c=GC.in_channels)
        base_w = load_class_weights(weights_path, num_classes=GC.num_classes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Minority classes: {minority_classes}")

    manual_mult = build_manual_multipliers(GC.num_classes, boosts={4:6.0, 5:7.0, 6:8.0})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if experiments:
        results_dir = RESULTS_DIR
        runs = build_experimental_runs(args)
    else:
        variant = args.model_variant or "dual_branch"
        encoder = "mit_b2" if variant == "segformer_b2" else args.encoder or "resnet34"
        model_name = variant if encoder in {"resnet34", "mit_b2"} else f"{variant}-{encoder}"
        results_dir = os.path.join(RESULTS_DIR, "final", model_name)
        run_name = f"{model_name}-ce-weighted"
        if args.init_checkpoint:
            results_dir += "-continued"
            run_name += "-continued"
        runs = [RunConfig(
            run_name=run_name,
            seed=GC.seed,
            model_variant=variant,
            encoder_name=encoder,
            init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
            loss_name="ce",
            ohem_topk=None,
            sampler=args.sampler,
            minority_center_prob=0.0,
            use_manual_boosts=False,
        )]

    if args.output_dir is not None:
        results_dir = str(args.output_dir)
    ckpt_dir = os.path.join(results_dir, "ckpt")
    if args.init_checkpoint:
        output_checkpoint = Path(ckpt_dir) / f"{runs[0].run_name}_best.pth"
        if output_checkpoint.resolve() == args.init_checkpoint.resolve():
            parser.error("--output_dir debe apuntar a otra carpeta para conservar el checkpoint de origen.")

    # Ejecutar runs
    os.makedirs(results_dir, exist_ok=True)
    all_rows = []; runs_meta = []
    t0 = time.time()

    for rcfg in runs:
        rcfg.weight_power = args.weight_power
        rcfg.selection_metric = args.selection_metric
        if args.from_scratch or rcfg.init_checkpoint:
            rcfg.encoder_weights = None
        print(f"Entrenando {rcfg.run_name} en {device} durante {GC.max_epochs} épocas.", flush=True)
        res = train_validate(
            cfg=rcfg, device=device, band_mean=band_mean, band_std=band_std,
            img_dir=args.img_dir, mask_dir=args.mask_dir,
            val_ratio=args.val_ratio, seed_split=args.seed_split,
            minority_classes=minority_classes,
            class_w_base=base_w, manual_mult=manual_mult,
            ckpt_dir=ckpt_dir,
        )

        # Log por época
        for row in res['history']:
            all_rows.append({'run_name': rcfg.run_name, **res['cfg'], **row})

        # Resumen best
        runs_meta.append({
            'run_name': rcfg.run_name,
            **res['cfg'],
            'best_epoch': res['best_epoch'],
            'best_mIoU': res['best_miou'],
            **res['per_class_best'],
            'best_ckpt': res['best_ckpt']
        })

    # Guardar resultados
    hist_df = pd.DataFrame(all_rows)
    best_df = pd.DataFrame(runs_meta).sort_values(by='best_mIoU', ascending=False)

    csv_path = os.path.join(results_dir, 'metrics_log.csv')
    xlsx_path = os.path.join(results_dir, 'metrics_log.xlsx')

    hist_df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as w:
        hist_df.to_excel(w, sheet_name='history', index=False)
        best_df.to_excel(w, sheet_name='best_by_run', index=False)
        grp = best_df.groupby(['model_variant', 'loss_name', 'sampler']).agg({'best_mIoU':'mean'}).reset_index().sort_values('best_mIoU', ascending=False)
        grp.to_excel(w, sheet_name='group_summary', index=False)

    dt = time.time() - t0
    print(f"Hecho en {dt/60:.1f} min. Resultados: {xlsx_path} | {csv_path}")

if __name__ == "__main__":
    main()
