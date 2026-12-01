"""
Qué parte de cada distrito cae dentro de las teselas procesadas.

Un distrito cortado por el borde de las teselas no puede dar la cifra oficial, así que la razón
satélite / MIDAGRI solo se interpreta junto con esta cobertura. Lee los ciclos_<tesela>.npz de las
carpetas de diagnóstico (diagnostico_mascara.py extraer), que guardan cuántos píxeles de 20 m de cada
distrito hay en cada tesela, y los compara con el área del distrito en el límite del INEI (proyectada
a UTM 17S).

Uso: python 02_datos/scripts/cobertura_teselas.py <carpeta_diag> [<carpeta_diag> ...]
        [--salida 03_analisis/superficie_arroz/cobertura_distritos_teselas.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import superficie_arroz as S  # noqa: E402

HA = 0.04


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpetas", nargs="+")
    ap.add_argument("--salida", default="03_analisis/superficie_arroz/cobertura_distritos_teselas.csv")
    a = ap.parse_args()
    pix = {}
    for carpeta in a.carpetas:
        for f in sorted((S.RAIZ / carpeta).glob("ciclos_*.npz")):
            z = np.load(f, allow_pickle=False)
            for c, n in zip(z["cod_dist"], z["n_pix_dist"]):
                pix[str(c)] = pix.get(str(c), 0) + int(n)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32717", always_xy=True)
    filas = []
    for feat in S.distritos_geojson()["features"]:
        c = feat["properties"]["IDDIST"]
        if c not in pix or feat.get("geometry") is None:
            continue
        area = shp_transform(tr.transform, shape(feat["geometry"])).area / 1e4
        filas.append({"cod_dist": c, "distrito": feat["properties"]["NOMBDIST"].title(),
                      "ha_en_teselas": round(pix[c] * HA), "ha_distrito": round(area),
                      "cobertura_pct": round(min(pix[c] * HA / area, 1) * 100)})
    t = pd.DataFrame(filas).sort_values("cod_dist")
    t.to_csv(S.RAIZ / a.salida, index=False)
    print(f"{len(t)} distritos; {int((t.cobertura_pct < 50).sum())} con menos de la mitad cubierta -> {a.salida}")


if __name__ == "__main__":
    main()
