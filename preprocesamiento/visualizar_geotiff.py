"""Visualiza el mismo recorte aleatorio de 256 × 256 en dos GeoTIFF."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from osgeo import gdal


TAMANO = 256
CLASES = ["0 · No aplica", "1 · Tierras forestales", "2 · Tierras agrícolas",
          "3 · Praderas", "4 · Cuerpos de agua", "5 · Asentamientos", "6 · Otras tierras"]


def cuadricula(dataset):
    return (dataset.RasterXSize, dataset.RasterYSize, dataset.GetGeoTransform(can_return_null=True))


def leer_banda(banda, ventana):
    valores = banda.ReadAsArray(*ventana)
    nodata = banda.GetNoDataValue()
    validos = np.isfinite(valores)
    if nodata is not None:
        validos &= valores != nodata
    return valores, validos


def visualizar(imagen_path, mascara_path, semilla, guardar, completo=False):
    imagen = gdal.Open(str(imagen_path))
    mascara = gdal.Open(str(mascara_path))
    crs = imagen.GetSpatialRef()
    crs_mascara = mascara.GetSpatialRef()
    ancho, alto, grid = cuadricula(imagen)
    if (crs is None or crs_mascara is None or not crs.IsSame(crs_mascara)
            or grid is None or cuadricula(imagen) != cuadricula(mascara)):
        raise ValueError("Alinea los TIFF con verificar_alineacion.py antes de visualizar.")
    if imagen.RasterCount < 3 or mascara.RasterCount != 1:
        raise ValueError("Se espera una imagen de al menos tres bandas y una máscara de una banda.")
    if not completo and min(ancho, alto) < TAMANO:
        raise ValueError("La imagen y la máscara deben medir al menos 256 × 256 píxeles.")

    if completo:
        factor = min(1, 1800 / max(ancho, alto))
        ancho_vista = max(1, round(ancho * factor))
        alto_vista = max(1, round(alto * factor))
        ventana = (0, 0, ancho, alto, ancho_vista, alto_vista)
        titulo = f"Extensión completa · {ancho} × {alto} píxeles"
    else:
        rng = np.random.default_rng(semilla)
        x = int(rng.integers(ancho - TAMANO + 1))
        y = int(rng.integers(alto - TAMANO + 1))
        ancho_vista = alto_vista = TAMANO
        ventana = (x, y, TAMANO, TAMANO)
        titulo = f"Recorte de 256 × 256 · columna {x}, fila {y}"

    rgb = np.zeros((alto_vista, ancho_vista, 4), dtype=np.float32)
    rgb[:, :, 3] = 1
    for canal, numero in enumerate((3, 2, 1)):
        valores, validos = leer_banda(imagen.GetRasterBand(numero), ventana)
        rgb[:, :, 3] *= validos
        if validos.any():
            bajo, alto = np.percentile(valores[validos], [2, 98])
            if alto > bajo:
                rgb[:, :, canal][validos] = np.clip((valores[validos] - bajo) / (alto - bajo), 0, 1)

    etiquetas, validas = leer_banda(mascara.GetRasterBand(1), ventana)
    colores = ListedColormap(["#bababa", "#226641", "#eaaa34", "#a4c95d", "#287ebe", "#d14f46", "#ab744e"])
    colores.set_bad("white")
    escala = BoundaryNorm(np.arange(len(CLASES) + 1) - 0.5, colores.N)

    fig, (ax_rgb, ax_mask) = plt.subplots(
        1, 2, figsize=(16, 8) if completo else (11, 5), layout="constrained"
    )
    ax_rgb.imshow(rgb, interpolation="nearest")
    ax_rgb.set_title("Mosaico RGB (B4, B3, B2 · blanco = sin datos)")
    mapa = ax_mask.imshow(np.ma.array(etiquetas, mask=~validas), cmap=colores,
                         norm=escala, interpolation="nearest")
    ax_mask.set_title("Máscara (blanco = sin datos)")
    for eje in (ax_rgb, ax_mask):
        eje.set_axis_off()
    fig.colorbar(mapa, ax=ax_mask, ticks=np.arange(len(CLASES))).ax.set_yticklabels(CLASES)
    fig.suptitle(titulo)
    if guardar:
        fig.savefig(guardar, dpi=150)
        plt.close(fig)
        print(f"Vista guardada en {guardar}")
    else:
        plt.show()


if __name__ == "__main__":
    gdal.UseExceptions()
    datos = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", nargs="?", type=Path,
                        default=datos / "procesados" / "mosaicos" / "033041.tif")
    parser.add_argument("mascara", nargs="?", type=Path, default=datos / "procesados" / "033041_mask.tif")
    parser.add_argument("--semilla", type=int, help="Repite el mismo recorte")
    parser.add_argument("--completo", action="store_true", help="Muestra toda la extensión")
    parser.add_argument("--guardar", type=Path, help="Guarda la vista como PNG")
    args = parser.parse_args()
    try:
        visualizar(args.imagen, args.mascara, args.semilla, args.guardar, args.completo)
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
