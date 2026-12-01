"""Comprueba que una máscara y una imagen compartan la misma cuadrícula."""

import argparse
from pathlib import Path

from osgeo import gdal


def verificar_proyeccion(imagen_path, mascara_path, salida):
    imagen = gdal.Open(str(imagen_path))
    mascara = gdal.Open(str(mascara_path))
    crs_imagen = imagen.GetSpatialRef()
    crs_mascara = mascara.GetSpatialRef()
    grid_imagen = imagen.GetGeoTransform(can_return_null=True)
    grid_mascara = mascara.GetGeoTransform(can_return_null=True)
    if crs_imagen is None or crs_mascara is None or grid_imagen is None or grid_mascara is None:
        raise ValueError("Ambos archivos deben tener CRS y transformación de píxeles.")
    if mascara.RasterCount != 1:
        raise ValueError("La máscara debe tener una sola banda.")

    mismo_crs = bool(crs_imagen.IsSame(crs_mascara))
    dimensiones = (imagen.RasterXSize, imagen.RasterYSize)
    misma_grid = (
        mismo_crs
        and grid_imagen == grid_mascara
        and dimensiones == (mascara.RasterXSize, mascara.RasterYSize)
    )
    print(f"Mismo CRS: {'sí' if mismo_crs else 'no'}")
    print(f"Misma cuadrícula: {'sí' if misma_grid else 'no'}")
    if misma_grid:
        print(f"Usa la máscara existente: {mascara_path}")
        return

    if salida.exists() or salida.resolve() in {imagen_path.resolve(), mascara_path.resolve()}:
        raise ValueError(f"Indica una ruta de salida nueva: {salida}")

    banda = mascara.GetRasterBand(1)
    nodata = banda.GetNoDataValue()
    opciones = ["TILED=YES", "COMPRESS=LZW", "SPARSE_OK=YES"]
    destino = gdal.GetDriverByName("GTiff").Create(
        str(salida), *dimensiones, 1, banda.DataType, options=opciones
    )
    destino.SetGeoTransform(grid_imagen)
    destino.SetSpatialRef(crs_imagen)
    destino.SetMetadata(mascara.GetMetadata())
    if nodata is not None:
        destino.GetRasterBand(1).SetNoDataValue(nodata)
    if gdal.Warp(destino, mascara, resampleAlg="near", dstNodata=nodata,
                 warpOptions=["INIT_DEST=NO_DATA" if nodata is not None else "INIT_DEST=0"]) != 1:
        raise RuntimeError("No se pudo alinear la máscara.")
    destino.Close()
    print(f"Máscara alineada: {salida}")


if __name__ == "__main__":
    gdal.UseExceptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", type=Path, help="GeoTIFF que define la cuadrícula final")
    parser.add_argument("mascara", type=Path, help="GeoTIFF de etiquetas")
    parser.add_argument("--salida", type=Path, help="Se genera solo si hay diferencias")
    args = parser.parse_args()
    salida = args.salida or args.mascara.with_name(f"{args.mascara.stem}_alineada.tif")
    try:
        verificar_proyeccion(args.imagen, args.mascara, salida)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
