"""Rasteriza un shapefile de coberturas en la cuadrícula de un GeoTIFF."""

import argparse
from pathlib import Path

from osgeo import gdal, ogr


CLASES = {
    -5: 0, 0: 0,
    **dict.fromkeys(range(1, 21), 1), 190: 1,
    29: 2, 290: 2,
    **dict.fromkeys(range(21, 29), 3), 280: 3,
    32: 4, 33: 4,
    30: 5, 31: 6,
}


def generar_mascara(shp, referencia, campo, salida):
    if salida.resolve() == referencia.resolve():
        raise ValueError("La salida debe ser distinta del GeoTIFF de referencia.")
    if salida.exists():
        raise ValueError(f"Ya existe {salida}. Indica otro archivo de salida.")

    imagen = gdal.Open(str(referencia))
    grid = imagen.GetGeoTransform(can_return_null=True)
    crs = imagen.GetSpatialRef()
    if grid is None or crs is None:
        raise ValueError("El TIFF de referencia debe tener cuadrícula y CRS.")

    vector = gdal.OpenEx(str(shp), gdal.OF_VECTOR)
    capa = vector.GetLayer(0)
    if capa.GetSpatialRef() is None:
        raise ValueError("El shapefile debe incluir su CRS (.prj).")
    campos = capa.GetLayerDefn()
    indice = campos.GetFieldIndex(campo)
    if indice < 0:
        disponibles = ", ".join(campos.GetFieldDefn(i).GetName() for i in range(campos.GetFieldCount()))
        raise ValueError(f"El campo {campo!r} no existe. Campos disponibles: {disponibles}")

    esquinas = [
        gdal.ApplyGeoTransform(grid, x, y)
        for x, y in [(0, 0), (imagen.RasterXSize, 0),
                     (imagen.RasterXSize, imagen.RasterYSize), (0, imagen.RasterYSize)]
    ]
    xs, ys = zip(*esquinas)
    recorte = gdal.VectorTranslate(
        "", vector, format="Memory", dstSRS=crs.ExportToWkt(),
        clipDst=[min(xs), min(ys), max(xs), max(ys)], selectFields=[campo],
    )
    etiquetas = recorte.GetLayer(0)
    if etiquetas.GetFeatureCount() == 0:
        raise ValueError("El shapefile no intersecta la extensión de la imagen.")

    nombres = etiquetas.GetLayerDefn()
    nombre_clase = "mask_id"
    while nombres.GetFieldIndex(nombre_clase) >= 0:
        nombre_clase += "_"
    etiquetas.CreateField(ogr.FieldDefn(nombre_clase, ogr.OFTInteger))
    desconocidos = set()
    for entidad in etiquetas:
        valor = entidad.GetField(0)
        try:
            codigo = float(valor)
            clase = CLASES[codigo]
        except (TypeError, ValueError, KeyError):
            desconocidos.add(str(valor))
            continue
        entidad.SetField(nombre_clase, clase)
        etiquetas.SetFeature(entidad)
    if desconocidos:
        raise ValueError(f"Códigos sin equivalencia en {campo}: {', '.join(sorted(desconocidos))}")

    mascara = gdal.GetDriverByName("GTiff").Create(
        str(salida), imagen.RasterXSize, imagen.RasterYSize, 1, gdal.GDT_Byte,
        options=["TILED=YES", "COMPRESS=LZW", "SPARSE_OK=YES"],
    )
    mascara.SetGeoTransform(grid)
    mascara.SetSpatialRef(crs)
    mascara.SetMetadataItem("LAND_COVER_CLASS_IDS", "0-6")
    mascara.GetRasterBand(1).SetNoDataValue(255)
    gdal.RasterizeLayer(mascara, [1], etiquetas, options=[f"ATTRIBUTE={nombre_clase}"])
    mascara.FlushCache()
    mascara = None


if __name__ == "__main__":
    gdal.UseExceptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shp", type=Path)
    parser.add_argument("referencia", type=Path)
    parser.add_argument("campo", help="Campo del SHP con los códigos numéricos originales")
    parser.add_argument("salida", type=Path)
    args = parser.parse_args()
    try:
        generar_mascara(args.shp, args.referencia, args.campo, args.salida)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Máscara generada: {args.salida}")
