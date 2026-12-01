
import argparse
from pathlib import Path
import re
import time

from osgeo import gdal


def unir_geotiff(code, carpeta_entrada, carpeta_salida):

    inicio = time.perf_counter()

    carpeta = carpeta_entrada / code

    archivos = sorted(
        str(p) for p in carpeta.glob("*")
        if p.is_file()
        and p.suffix.lower() in [".tif", ".tiff"]
    )

    if not archivos:
        patron = re.compile(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])")
        archivos = sorted(
            str(p) for p in carpeta_entrada.glob("*")
            if p.is_file()
            and p.suffix.lower() in [".tif", ".tiff"]
            and patron.search(p.stem)
        )

    if not archivos:
        raise ValueError(f"No hay imágenes para {code} en {carpeta} ni en {carpeta_entrada}")

    print(f"Cuadrante: {code}")
    print(f"Imagenes encontradas: {len(archivos)}")

    # Crear mosaico virtual
    vrt = gdal.BuildVRT(
        "",
        archivos,
        options=gdal.BuildVRTOptions(
            strict=True
        )
    )

    # Archivo final
    salida = carpeta_salida / f"{code}.tif"
    if salida.exists():
        raise ValueError(f"Ya existe {salida}. Indica otro directorio de salida.")
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # Exportar GeoTIFF
    resultado = gdal.Translate(
        str(salida),
        vrt,
        format="GTiff",
        creationOptions=[
            "COMPRESS=LZW",
            "TILED=YES",
            "BIGTIFF=IF_SAFER",
            "NUM_THREADS=ALL_CPUS",
            "BLOCKXSIZE=512",
            "BLOCKYSIZE=512"
        ],
        callback=gdal.TermProgress_nocb
    )

    print(f"Ancho: {resultado.RasterXSize}")
    print(f"Alto: {resultado.RasterYSize}")
    print(f"Bandas: {resultado.RasterCount}")

    resultado = None
    vrt = None

    tiempo = time.perf_counter() - inicio

    print(f"Archivo generado: {salida}")
    print(f"Tiempo: {tiempo:.2f} segundos")


if __name__ == "__main__":
    gdal.UseExceptions()
    gdal.SetCacheMax(1024 * 1024 * 1024)
    datos = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description="Une los fragmentos GeoTIFF de una exportación.")
    parser.add_argument("codigo", help="Código incluido en los nombres de los fragmentos")
    parser.add_argument("--entrada", type=Path, default=datos / "entrada" / "fragmentos")
    parser.add_argument("--salida", type=Path, default=datos / "procesados" / "mosaicos")
    args = parser.parse_args()
    try:
        unir_geotiff(args.codigo, args.entrada, args.salida)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
