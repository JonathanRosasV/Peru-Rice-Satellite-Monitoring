"""
Extrae la base distrital que vive dentro de un Excel de tablas dinámicas del MIDAGRI.

El archivo "Nueva_Dinamica_..." solo muestra tablas dinámicas, pero un .xlsx guarda junto a ellas
la caché completa de registros (xl/pivotCache/pivotCacheRecords1.xml): unos tres millones de filas
por distrito, producto, año y mes, con siembras, cosechas, superficie verde, pérdidas y producción.
Aquí se lee esa caché en flujo (pesa más de 700 MB descomprimida, no cabe cómodamente en memoria
como árbol XML) y se escribe a CSV el subconjunto pedido.

Uso:
    python 02_datos/scripts/extraer_dinamica_midagri.py --cultivo ARROZ
Salida: 02_datos/crudos/midagri_<cultivo>_distrital.csv (en crudos/: no se versiona)
"""
from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
# Dentro del proyecto la raíz está dos niveles arriba; en el repositorio público de código los
# scripts viven sueltos y todo (caché, salidas) se resuelve respecto de su propia carpeta.
_AQUI = Path(__file__).resolve()
EN_PROYECTO = (_AQUI.parents[2] / "02_datos").is_dir()
RAIZ = _AQUI.parents[2] if EN_PROYECTO else _AQUI.parent
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def campos_y_compartidos(z: zipfile.ZipFile, definicion: str):
    """Nombres de campo y, por campo, la lista de valores compartidos (los registros los citan por índice)."""
    raiz = ET.fromstring(z.read(definicion))
    nombres, compartidos = [], []
    for cf in raiz.find(f"{NS}cacheFields"):
        nombres.append(cf.get("name"))
        si = cf.find(f"{NS}sharedItems")
        compartidos.append([it.get("v") for it in si] if si is not None and len(si) else None)
    return nombres, compartidos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archivo", default="02_datos/crudos/Nueva_Dinamica_2018_26_agosto _2026.xlsx")
    ap.add_argument("--cultivo", default="ARROZ", help="texto que debe contener CULTIVO o dsc_producto (mayúsculas)")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--distritos", nargs="*", default=None,
                    help="nombres de distrito (mayúsculas); si se dan, se extraen TODOS los cultivos de esos "
                         "distritos y --cultivo se ignora")
    args = ap.parse_args()

    z = zipfile.ZipFile(args.archivo if Path(args.archivo).is_absolute() or not EN_PROYECTO else RAIZ / args.archivo)
    nombres, compartidos = campos_y_compartidos(z, "xl/pivotCache/pivotCacheDefinition1.xml")
    i_cult, i_prod, i_dist = nombres.index("CULTIVO"), nombres.index("dsc_producto"), nombres.index("Dist")
    if args.distritos and not args.salida:
        args.salida = ("02_datos/crudos/midagri_todos_los_cultivos_distritos_piloto.csv" if EN_PROYECTO
                       else "extracto_distritos.csv")
    por_defecto = f"02_datos/crudos/midagri_{args.cultivo.lower()}_distrital.csv" if EN_PROYECTO else f"extracto_{args.cultivo.lower()}.csv"
    salida = RAIZ / (args.salida or por_defecto)
    n_total = n_ok = 0
    with z.open("xl/pivotCache/pivotCacheRecords1.xml") as fh, open(salida, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(nombres)
        raiz = None
        for evento, el in ET.iterparse(fh, events=("start", "end")):
            if raiz is None:
                raiz = el                                  # para vaciarlo: si no, acumula 3 M de nodos
            if evento == "start" or el.tag != f"{NS}r":
                continue
            n_total += 1
            fila = []
            for j, c in enumerate(el):
                v = c.get("v")
                if c.tag == f"{NS}x":                      # índice a los valores compartidos del campo
                    v = compartidos[j][int(v)]
                elif c.tag == f"{NS}m":                    # vacío
                    v = ""
                fila.append(v)
            if (fila[i_dist] in args.distritos) if args.distritos else (
                    args.cultivo in (fila[i_cult] or "").upper() or args.cultivo in (fila[i_prod] or "").upper()):
                w.writerow(fila)
                n_ok += 1
            raiz.clear()
            if n_total % 500_000 == 0:
                print(f"  {n_total:,} registros leídos, {n_ok:,} de {args.cultivo}")
    print(f"✓ {salida}  ({n_ok:,} de {n_total:,} registros)")


if __name__ == "__main__":
    main()
