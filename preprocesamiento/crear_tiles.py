"""Divide un mosaico y su máscara alineada en pares .npy de 256 × 256."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from osgeo import gdal

TAMANO = 256


def cuadricula(dataset):
    return (dataset.RasterXSize, dataset.RasterYSize, dataset.GetGeoTransform(can_return_null=True))


def crear_tiles(imagen_path, mascara_path, salida):
    imagen = gdal.Open(str(imagen_path))
    mascara = gdal.Open(str(mascara_path))
    crs_imagen = imagen.GetSpatialRef()
    crs_mascara = mascara.GetSpatialRef()
    ancho, alto, grid = cuadricula(imagen)
    if (crs_imagen is None or crs_mascara is None or not crs_imagen.IsSame(crs_mascara)
            or grid is None or cuadricula(imagen) != cuadricula(mascara)):
        raise ValueError("Alinea los TIFF con verificar_alineacion.py antes de cortarlos.")
    if imagen.RasterCount < 3 or mascara.RasterCount != 1:
        raise ValueError("Se espera un mosaico con al menos tres bandas y una máscara de una banda.")
    if salida.exists():
        raise ValueError(f"Indica un directorio de salida nuevo: {salida}")

    banda_mascara = mascara.GetRasterBand(1)
    nodata_mascara = banda_mascara.GetNoDataValue()
    nodata_imagen = [
        imagen.GetRasterBand(i).GetNoDataValue() for i in range(1, imagen.RasterCount + 1)
    ]
    columnas = (ancho + TAMANO - 1) // TAMANO
    guardados = 0
    salida.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=salida.parent) as temporal:
        datos = Path(temporal) / "pares"
        img_dir = datos / "img_data"
        mask_dir = datos / "img_mask"
        img_dir.mkdir(parents=True)
        mask_dir.mkdir()
        for fila, y in enumerate(range(0, alto, TAMANO)):
            for columna, x in enumerate(range(0, ancho, TAMANO)):
                w, h = min(TAMANO, ancho - x), min(TAMANO, alto - y)
                etiquetas = banda_mascara.ReadAsArray(x, y, w, h)
                validas = np.isfinite(etiquetas)
                if nodata_mascara is not None:
                    validas &= etiquetas != nodata_mascara
                if not np.isin(etiquetas[validas], np.arange(7)).all():
                    raise ValueError("La máscara debe contener clases de 0 a 6 y, opcionalmente, NoData.")
                if not (validas & (etiquetas > 0)).any():
                    continue

                pixeles = imagen.ReadAsArray(x, y, w, h, buf_type=gdal.GDT_Float32)
                rgb_validos = np.ones((h, w), dtype=bool)
                for indice, (banda, nodata) in enumerate(zip(pixeles, nodata_imagen)):
                    validos = np.isfinite(banda)
                    if nodata is not None:
                        validos &= banda != nodata
                    if indice < 3:
                        rgb_validos &= validos
                    banda[~validos] = 0

                validas &= rgb_validos
                if not (validas & (etiquetas > 0)).any():
                    continue
                tile_img = np.zeros((imagen.RasterCount, TAMANO, TAMANO), dtype=np.float32)
                tile_mask = np.zeros((TAMANO, TAMANO), dtype=np.uint8)
                tile_img[:, :h, :w] = pixeles
                tile_mask[:h, :w][validas] = etiquetas[validas]

                nombre = f"{fila * columnas + columna:06d}.npy"
                np.save(img_dir / nombre, tile_img)
                np.save(mask_dir / nombre, tile_mask)
                guardados += 1
        if guardados == 0:
            raise ValueError("No hay ventanas con píxeles RGB y etiquetas de clase 1 a 6 en común.")
        if salida.exists():
            raise ValueError(f"El directorio de salida ya existe: {salida}")
        datos.rename(salida)

    print(f"{guardados} pares guardados en {salida}")


if __name__ == "__main__":
    gdal.UseExceptions()
    datos = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", nargs="?", type=Path,
                        default=datos / "procesados" / "mosaicos" / "033041.tif")
    parser.add_argument("mascara", nargs="?", type=Path, default=datos / "procesados" / "033041_mask.tif")
    parser.add_argument("--salida", type=Path, default=datos / "entrenamiento" / "tiles_256")
    args = parser.parse_args()
    try:
        crear_tiles(args.imagen, args.mascara, args.salida)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
