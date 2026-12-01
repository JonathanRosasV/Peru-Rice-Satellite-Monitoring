"""
Del barrido grueso a las teselas finas: qué recuadros de 20 m vale la pena descargar.

Un departamento entero a 20 m es inabordable con la cuota gratuita de Copernicus (San Martín:
236 millones de píxeles por compuesto). Pero el arroz ocupa fondos de valle. El flujo es:
  1. superficie_arroz.py --zonas san_martin --res 100 --guardar_mascara  (un año o dos, ~100 PU por capa)
     deja mascara_arroz_san_martin_100m.npz: los píxeles de 1 ha que dibujaron un ciclo de arroz.
  2. Este programa parte ese recuadro en celdas cuadradas (20 km por defecto), suma las hectáreas de
     arroz de cada una y se queda con las que superan un mínimo. Escribe un CSV de teselas con su
     recuadro en grados, los distritos que toca y el costo estimado en unidades de procesamiento.
  3. superficie_arroz.py --teselas <csv> --desde 2017-12-25 --sin_radar --mascara doble corre todas
     las teselas y suma por distrito.

Las celdas se alinean a la rejilla UTM de la máscara en múltiplos de 20 m, así que al volver a
proyectarlas superficie_arroz.py recupera exactamente los mismos bordes y las teselas no se solapan.

Uso:
    python 02_datos/scripts/teselas_arroz.py 03_analisis/superficie_arroz/san_martin/mascara_arroz_san_martin_100m.npz
        [--celda_km 20] [--min_ha 100] [--salida 03_analisis/superficie_arroz/san_martin/teselas_san_martin.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from superficie_arroz import distritos_geojson  # noqa: E402

PU_POR_MPX_CAPA = 11     # int16, 3 bandas, ~3 órbitas por compuesto de 15 días (medido en set-2026: ~30 con FLOAT32 y 4 bandas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mascara", help="archivo .npz de superficie_arroz.py --guardar_mascara")
    ap.add_argument("--celda_km", type=float, default=20.0)
    ap.add_argument("--min_ha", type=float, default=100.0, help="hectáreas de arroz (según la máscara) para incluir la celda")
    ap.add_argument("--res_fina", type=int, default=20, help="resolución a la que se correrán las teselas (para el costo)")
    ap.add_argument("--capas", type=int, default=213, help="compuestos que tendrá la serie fina (2018-2026 son 213)")
    ap.add_argument("--prefijo", default="t", help="prefijo del nombre de las teselas")
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()

    z = np.load(args.mascara, allow_pickle=False)
    arroz, res = z["arroz"], int(z["res"])
    min_x, min_y, max_x, max_y = z["bbox"]
    epsg = int(z["epsg"])
    alto, ancho = arroz.shape
    ha_px = res * res / 1e4
    lado = int(round(args.celda_km * 1000 / res))                  # píxeles por celda
    print(f"máscara {ancho} x {alto} px a {res} m ({arroz.sum() * ha_px:,.0f} ha de arroz); celdas de {lado} px")

    tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    gj = distritos_geojson()
    tr_inv = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    dist = [(f["properties"]["IDDIST"], f["properties"].get("NOMBDIST", ""), shp_transform(tr_inv.transform, shape(f["geometry"])))
            for f in gj["features"] if f.get("geometry")]          # algún distrito viene sin geometría
    # Solo los distritos que tocan el recuadro de la máscara
    marco = box(min_x, min_y, max_x, max_y)
    dist = [(c, n, g) for c, n, g in dist if g.intersects(marco)]

    filas = []
    for r0 in range(0, alto, lado):
        for c0 in range(0, ancho, lado):
            bloque = arroz[r0:r0 + lado, c0:c0 + lado]
            ha = float(bloque.sum() * ha_px)
            if ha < args.min_ha:
                continue
            x0, x1 = min_x + c0 * res, min_x + min(c0 + lado, ancho) * res
            y1, y0 = max_y - r0 * res, max_y - min(r0 + lado, alto) * res
            celda = box(x0, y0, x1, y1)
            codigos = [c for c, _, g in dist if g.intersects(celda)]
            o, s = tr.transform(x0, y0)
            e, n = tr.transform(x1, y1)
            px_fino = ((x1 - x0) / args.res_fina) * ((y1 - y0) / args.res_fina)
            filas.append({"nombre": f"{args.prefijo}{r0 // lado:02d}_{c0 // lado:02d}", "oeste": round(o, 6), "sur": round(s, 6),
                          "este": round(e, 6), "norte": round(n, 6), "ha_arroz_mascara": round(ha),
                          "km2": round((x1 - x0) * (y1 - y0) / 1e6, 1), "distritos": " ".join(codigos),
                          "mpx_fino": round(px_fino / 1e6, 2),
                          "pu_estimado": round(px_fino / 1e6 * PU_POR_MPX_CAPA * args.capas)})
    t = pd.DataFrame(filas).sort_values("ha_arroz_mascara", ascending=False)
    salida = Path(args.salida) if args.salida else Path(args.mascara).with_name(Path(args.mascara).stem.replace("mascara_arroz_", "teselas_") + ".csv")
    t.to_csv(salida, index=False)
    print(t.to_string(index=False))
    print(f"\n{len(t)} teselas, {t.km2.sum():,.0f} km2, {t.ha_arroz_mascara.sum():,.0f} ha de arroz en la máscara, "
          f"{t.pu_estimado.sum():,.0f} PU estimadas para {args.capas} capas (cuota gratuita: 30,000 al mes).")
    print(f"Escrito: {salida}\nSiguiente: python 02_datos/scripts/superficie_arroz.py --teselas {salida} --desde 2017-12-25 --sin_radar --mascara doble")


if __name__ == "__main__":
    main()
