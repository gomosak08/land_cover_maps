

# Segmentación Multibanda — Pipeline completo (Datos → Tiles → Entrenamiento)

Este repositorio implementa un **pipeline de segmentación semántica** para datos de teledetección multibanda (25 canales), desde la **generación del stack** (Google Earth Engine), creación de **tiles** `.npy`, hasta el **entrenamiento** con manejo de **clases minoritarias** (oversampling, crops garantizados y pérdidas ponderadas).

## Organización

| Ruta | Contenido |
| --- | --- |
| `preprocesamiento/` | Exportación, mosaico, rasterización, alineación, visualización y tiles. |
| `data/entrada/` | Fragmentos GeoTIFF y shapefile de referencia. |
| `data/procesados/` | Mosaicos, máscaras GeoTIFF y vistas de revisión. |
| `data/entrenamiento/` | Pares NumPy, estadísticas de bandas y pesos de clase. |
| `model/` | Datasets, aumentaciones, modelos, pérdidas y entrenamiento. |
| `herramientas_legacy/`, `split_images/` | Utilidades históricas y cortador C++ anterior. |

La [guía de preprocesamiento](docs/preprocesamiento.md) cubre el flujo completo desde las fuentes hasta los pares listos para entrenar.

## Entrenamiento

### Modelos
- **`inflated`**: Unet++ con primera conv **inflada** a 25 canales (mantiene *encoder_weights* con réplica de filtros RGB).
- **`projection`**: Conv **1×1** (25→3) + Unet++ preentrenado (aprovecha `encoder_weights='imagenet'`).

### Dataset y augmentations
- **Crops garantizados** hacia minoritarias con reintentos (`minority_center_prob` ~ 0.95, `min_minor_pixels`).
- **CutMix condicionado**: inserta parches desde tiles que contienen minoritarias.
- **Channel dropout** multibanda.
- **Albumentations**: flips/rotaciones, `Affine`, `GridDistortion`, ruido gaussiano (según versión) y **Normalize** (con `band_stats.npz`).

### Samplers
- `random`: muestreo uniforme (baseline).
- `weighted`: favorece tiles con minoritarias según `rare_score`.
- `minority_oversampler`: **agresivo** (duplica probabilidades y alarga época con `epoch_mult`).

### Pérdidas
- `ce`, `focal`, `tversky`, `cb_focal_tversky_lovasz` (combinación).  
- **Pesos**: `class_weights.json` × **boosts manuales** (por defecto `{4:6, 5:7, 6:8}`).  
- OHEM opcional vía `ohem_topk` en CE/Focal.

### Ejecutar

Consulta el [comando de entrenamiento con los tiles de 256 × 256](docs/preprocesamiento.md#6-entregar-los-datos-al-entrenamiento). Usa `--sampler weighted` o `--sampler minority_oversampler` para escoger el muestreo. `--runs_quick` reduce el número de variantes del modelo.

**Salida** en `results/`:
- `metrics_log.csv` y `metrics_log.xlsx` (hojas: `history`, `best_by_run`, `group_summary`).
- `ckpt/VARIANTE-...-best.pth` (mejor checkpoint por run).

---

## 🧪 Métricas

- `iou_per_class` (PyTorch puro), `mean_iou`, y métricas fastai (`MeanIoU`, `PerClassIoU`).  
- En `metrics_log.*`: columnas `epoch`, `mIoU`, `IoU_0..IoU_6`, `run_name`, etc.

---

## ⚙️ Requisitos (sugerencia)

- **Python ≥ 3.10**, CUDA si hay GPU.
- PyTorch (instala según tu CUDA): https://pytorch.org
- Paquetes:
  ```bash
  pip install segmentation-models-pytorch albumentations opencv-python               numpy pandas openpyxl fastai
  ```
- (Opcional) **Earth Engine** para generar el stack:
  ```bash
  pip install earthengine-api
  python -c "import ee; ee.Authenticate(); ee.Initialize()"
  ```
- **GDAL con bindings de Python**, NumPy y Matplotlib para el preprocesamiento.

---

## 🛠️ Solución de problemas

- **Albumentations `Affine`:** evita `shear=None` y parámetros deprecados; ya está configurado en `data_loading.py`.
- **Multiprocessing + Lambda:** se reemplazó por un transform custom (`GaussianNoiseManual`).  
- **`ImportError: iou_per_class`**: usa `metrics.py` provisto (incluye la función PyTorch).  
- **`ImportError: build_model`**: usa `model_creation.py` con la función `build_model(...)`.  
- **`band_stats` vs canales**: asegúrate que la longitud de `mean/std` coincida con `in_channels` (25).  
- **Datasets vacíos**: el tiler descarta tiles todo‑fondo; si necesitas negativos, modifica el tiler para guardar 1/N tiles vacíos.

---

## 📜 Licencia

Este código se distribuye **tal cual**, sin garantías. Adapta la licencia según las políticas de tu organización.

---

## ✍️ Créditos rápidos

- **SMP** (segmentation_models_pytorch) para Unet++.  
- **Albumentations** para augmentations.  
- **GDAL** y **NumPy** para preparar los pares de entrenamiento.
- **Google Earth Engine** para componer el stack multibanda.