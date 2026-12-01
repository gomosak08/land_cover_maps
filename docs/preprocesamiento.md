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

## 5. Calcular estadísticas y pesos

```bash
python3 model/compute_band_stats.py --img_dir data/entrenamiento/tiles_256/img_data \
  --out_path data/entrenamiento/tiles_256/band_stats.npz --sample 0
python3 model/compute_class_weights.py --mask_dir data/entrenamiento/tiles_256/img_mask \
  --num_classes 7 --out_json data/entrenamiento/tiles_256/class_weights.json
```

El primer script calcula la media y el promedio de las desviaciones estándar de los tiles por banda para normalizar las entradas. El segundo cuenta píxeles por clase y calcula pesos con frecuencia mediana por defecto. Estos comandos usan todos los pares de la carpeta. Si ya separaste un conjunto de validación o prueba, calcula ambos archivos solo con los pares de entrenamiento.

## 6. Entregar los datos al entrenamiento

Con las dependencias del [entrenamiento](../README.md) instaladas, usa los pares y los dos archivos de estadísticas:

```bash
python3 model/experiments_runner.py --tile_size 256 \
  --img_dir data/entrenamiento/tiles_256/img_data \
  --mask_dir data/entrenamiento/tiles_256/img_mask \
  --band_stats data/entrenamiento/tiles_256/band_stats.npz \
  --class_weights data/entrenamiento/tiles_256/class_weights.json
```
