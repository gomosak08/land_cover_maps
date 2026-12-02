# Preprocesamiento para segmentación de cobertura terrestre

El flujo transforma fragmentos GeoTIFF de 25 bandas y polígonos de cobertura en pares NumPy de **256 × 256 píxeles**. Ejecuta los comandos desde la raíz del repositorio con un Python que tenga GDAL (`osgeo`) y NumPy. La visualización requiere Matplotlib y una exportación nueva requiere acceso a Google Earth Engine y el paquete `earthengine-api`.

## 1. Exportar o reunir las imágenes

`preprocesamiento/exportar_earth_engine.py` compone las bandas ópticas, índices y variables auxiliares, y crea una tarea de exportación a Google Drive. Antes de exportar, revisa el año, los códigos WRS-2, el CRS, la resolución y el nombre de la exportación. Mantén el mismo orden de las 25 bandas para todos los fragmentos.

Coloca los TIFF de **una misma exportación** en `data/entrada/fragmentos/`. El ejemplo usa la exportación existente cuyos nombres contienen `033041_034041`. Para unir un conjunto nuevo, usa un código que identifique sus fragmentos sin mezclar exportaciones distintas.

```bash
python3 preprocesamiento/crear_mosaico.py 033041
```

El resultado es `data/procesados/mosaicos/033041.tif`. Si ya existe, reutilízalo o indica otro directorio con `--salida`.

## 2. Rasterizar y recodificar la cobertura

Coloca juntos los archivos `.shp`, `.shx`, `.dbf` y `.prj` en `data/entrada/cobertura/`. Indica el campo de los códigos originales, `ID_SAMOF` en este ejemplo. El script reproyecta y recorta los polígonos a la extensión del mosaico y los rasteriza en su cuadrícula, a 30 m para el mosaico actual.

```bash
python3 preprocesamiento/rasterizar_mascara.py \
  data/entrada/cobertura/mc2020v1_mx_chh_vis_1.shp \
  data/procesados/mosaicos/033041.tif ID_SAMOF data/procesados/033041_mask.tif
```

| ID de salida | Cobertura | Códigos de origen |
| --- | --- | --- |
| 0 | No aplica | 0, −5 |
| 1 | Tierras forestales | 1–20, 190 |
| 2 | Tierras agrícolas | 29, 290 |
| 3 | Praderas | 21–28, 280 |
| 4 | Cuerpos de agua | 32, 33 |
| 5 | Asentamientos humanos | 30 |
| 6 | Otras tierras | 31 |

Las zonas fuera de los polígonos quedan como `NoData` (255). Los bloques completamente vacíos se omiten del GeoTIFF. Si el script encuentra un código sin equivalencia dentro del recorte, indica cuál es antes de escribir la máscara.

## 3. Verificar la alineación e inspeccionar la cobertura

```bash
python3 preprocesamiento/verificar_alineacion.py \
  data/procesados/mosaicos/033041.tif data/procesados/033041_mask.tif
python3 preprocesamiento/visualizar_geotiff.py --completo
```

**Misma cuadrícula: sí** significa que dimensiones, CRS, origen y transformación coinciden. Si hay diferencias, el verificador genera una máscara con sufijo `_alineada.tif` mediante vecino más cercano. Usa esa ruta en los pasos siguientes. El visualizador acepta el TIFF y la máscara como argumentos. Sin `--completo`, muestra un recorte aleatorio. El blanco indica zonas sin datos en cada panel.

## 4. Crear los pares de entrenamiento

```bash
python3 preprocesamiento/crear_tiles.py
```

Las rutas predeterminadas apuntan al mosaico y la máscara del ejemplo. Para usar otros archivos o repetir el corte en un directorio nuevo, indica ambos GeoTIFF y `--salida`.

```text
data/entrenamiento/tiles_256/
├── img_data/000002.npy    # float32, forma (25, 256, 256)
└── img_mask/000002.npy    # uint8, forma (256, 256)
```

Cada nombre es el índice de su ventana en la cuadrícula, calculado por filas. Los saltos indican ventanas omitidas. Solo se conserva un tile si contiene algún píxel con RGB válido y etiqueta de clase 1 a 6. Los bordes incompletos se rellenan con ceros. El cargador actual espera etiquetas de 0 a 6, así que los píxeles sin etiqueta válida o sin RGB válido se guardan como clase 0 en los pares NumPy. Los valores inválidos de las bandas se rellenan con cero.

## 5. Preparar los tiles existentes

```bash
python3 model/prepare_training.py
```

El script empareja los archivos de `img_data/` e `img_mask/` por nombre y verifica las dimensiones y las etiquetas. Las máscaras ya contienen los IDs de clase de 0 a 6. La partición de entrenamiento y validación es reproducible y se estratifica por presencia de clases minoritarias. Por defecto usa una proporción de validación de 0.2, la semilla 1337 y las clases minoritarias 4, 5 y 6.

En la carpeta de los tiles se generan `band_stats.npz` con la media y la desviación estándar por banda y `class_weights.json` con los conteos y pesos por clase. Ambos archivos se calculan únicamente con los pares de entrenamiento. Para preparar otra carpeta, usa `--tiles_dir`.

## 6. Entregar los datos al entrenamiento

Con las dependencias del [entrenamiento](../README.md) instaladas, ejecuta:

```bash
python3 model/experiments_runner.py --tiles_dir data/entrenamiento/tiles_256
```

Por defecto el runner entrena un U-Net++ de dos ramas con entropía cruzada ponderada. ResNet34 recibe las primeras 14 bandas (reflectancia e índices) y una rama convolucional ligera recibe las 11 variables auxiliares. Las ramas se combinan en cinco escalas antes del decodificador. Usa los mismos tiles de 256 × 256, con el orden de bandas de la exportación de Earth Engine.

El mejor checkpoint por mIoU de validación queda en `results/final/dual_branch/ckpt/` y las métricas en `results/final/dual_branch/`. Agrega `--model_variant inflated` para entrenar con el encoder anterior y la misma pérdida, o `--from_scratch` para inicializar el encoder sin descargar pesos de ImageNet.

El runner recalcula los archivos del paso 5 automáticamente. Si los tiles y la partición siguen iguales, puedes reutilizar ambos archivos pasando `--band_stats` y `--class_weights`. Vuelve a calcularlos si cambias los tiles, el orden o la escala de las bandas, o la partición de entrenamiento. Los parámetros de partición son `--val_ratio`, `--seed_split` y `--minority`.

Para entrenar la rama óptica con ResNet152 durante 80 épocas:

```bash
python3 -u model/experiments_runner.py --tiles_dir data/entrenamiento/tiles_256 \
  --encoder resnet152 --epochs 80 --batch 2
```

Esta corrida escribe sus resultados en `results/final/dual_branch-resnet152/`. Se pueden reutilizar las estadísticas por banda y los pesos de clase del mismo conjunto y de la misma partición.

Para probar SegFormer-B2 con los mismos tiles y la misma pérdida ponderada:

```bash
python3 -u model/experiments_runner.py --tiles_dir data/entrenamiento/tiles_256 \
  --model_variant segformer_b2 --lr 1e-4 --epochs 40 --batch 12 --workers 0
```

MiT-B2 se inicializa con pesos de ImageNet. Los resultados quedan en
`results/final/segformer_b2/` y el checkpoint se puede usar directamente con
`model/evaluate_checkpoint.py`.
