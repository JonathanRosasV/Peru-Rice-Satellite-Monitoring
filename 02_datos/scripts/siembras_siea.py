"""
Siembras mensuales de arroz por región según el MIDAGRI (boletín "El Agro en Cifras" del SIEA).

El boletín mensual trae, en su anexo de cuadros en Excel, la superficie sembrada ACUMULADA de la
campaña agrícola (agosto a julio) por región y cultivo, para la campaña en curso y la anterior
(cuadro "Superficie sembrada de principales cultivos transitorios, por región"). Restando el
acumulado de un boletín al del siguiente se obtiene la siembra de cada mes. Es el dato oficial
contra el cual contrastar lo que el satélite ve emerger.

Los archivos se publican en gob.pe (una página por año); el servidor rechaza clientes sin
cabecera de navegador, por eso se envía un User-Agent. Los zip se guardan en
02_datos/crudos/siea/ (no versionado) y la tabla resultante en 02_datos/procesados/.

Uso:
    python 02_datos/scripts/siembras_siea.py [--anios 2024 2025 2026] [--cultivo Arroz]
Salida: 02_datos/procesados/siembras_siea_<cultivo>.csv
        (region, campana, mes, ha_acumulada, ha_mes, boletin)
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import unicodedata
import warnings
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", module="openpyxl")     # extensiones de Excel que openpyxl no conoce
# Dentro del proyecto la raíz está dos niveles arriba; en el repositorio público de código los
# scripts viven sueltos y todo (caché, salidas) se resuelve respecto de su propia carpeta.
_AQUI = Path(__file__).resolve()
EN_PROYECTO = (_AQUI.parents[2] / "02_datos").is_dir()
RAIZ = _AQUI.parents[2] if EN_PROYECTO else _AQUI.parent
CRUDOS = RAIZ / "02_datos" / "crudos" / "siea" if EN_PROYECTO else RAIZ / "siea_boletines"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
      "Accept-Language": "es-PE,es;q=0.9"}
COLECCION = "https://www.gob.pe/institucion/midagri/colecciones/388-boletin-estadistico-mensual-el-agro-en-cifras"
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "setiembre",
         "octubre", "noviembre", "diciembre"]
ORDEN_CAMPANA = [8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7]     # agosto a julio


def sin_tildes(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")


def enlaces(anios: list[int]) -> dict[tuple[int, int], str]:
    """{(año, mes): url del zip de cuadros en Excel} leyendo las páginas anuales de gob.pe."""
    indice = requests.get(COLECCION, headers=UA, timeout=90).text
    out = {}
    for anio in anios:
        m = re.search(rf'/institucion/midagri/informes-publicaciones/\d+-boletin-estadistico-mensual-el-agro-en-cifras-{anio}', indice)
        if not m:
            print(f"  sin página para {anio}")
            continue
        html = requests.get("https://www.gob.pe" + m.group(0), headers=UA, timeout=90).text
        for url in sorted(set(re.findall(r'https://cdn\.www\.gob\.pe/uploads/document/file/[^"?]*\.zip', html))):
            nombre = sin_tildes(url.lower())
            for k, mes in enumerate(MESES, 1):
                # Los nombres no son uniformes: "diciembre-2025", "diciembre2024", "septiembre-..."
                if re.search(rf"cifras-{mes}-?{anio}", nombre) or (mes == "setiembre" and re.search(rf"septiembre-?{anio}", nombre)):
                    out[(anio, k)] = url
    return out


def descargar(url: str, destino: Path) -> Path:
    if not destino.exists() or destino.stat().st_size < 10_000:
        r = requests.get(url, headers=UA, timeout=600)
        r.raise_for_status()
        destino.write_bytes(r.content)
    return destino


def cuadro_por_region(zip_path: Path, cultivo: str) -> pd.DataFrame:
    """Filas (region, campana, ha_acumulada) del cuadro de superficie sembrada por región."""
    with zipfile.ZipFile(zip_path) as z:
        nombres = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".xls")) and re.match(r"\s*1", Path(n).name)]
        if not nombres:
            nombres = [n for n in z.namelist() if "AGR" in sin_tildes(n).upper() and n.lower().endswith((".xlsx", ".xls"))]
        libro = pd.read_excel(io.BytesIO(z.read(nombres[0])), sheet_name=None, header=None)
    for hoja in libro.values():
        cab = sin_tildes(" ".join(str(v) for v in hoja.iloc[:4, 0].dropna())).upper()
        if "SUPERFICIE SEMBRADA" in cab and "POR REGION" in cab and "SEGUN MES" not in cab:
            break
    else:
        raise ValueError(f"{zip_path.name}: no se encontró el cuadro de superficie sembrada por región")
    # Fila de encabezados: la que contiene el cultivo; la columna del cultivo es la primera coincidencia
    fila_cab = next(i for i in range(12) if any(sin_tildes(v).strip().lower().startswith(cultivo.lower())
                                                for v in hoja.iloc[i].dropna().astype(str)))
    col = next(j for j, v in enumerate(hoja.iloc[fila_cab]) if sin_tildes(v).strip().lower().startswith(cultivo.lower()))
    # Cada región ocupa dos filas: campaña anterior y campaña en curso, en ese orden. La campaña se
    # asigna por POSICIÓN y no por la etiqueta, porque algunos boletines traen la etiqueta sin
    # actualizar (agosto y setiembre de 2023 dicen 21-22 y 22-23 cuando son 22-23 y 23-24).
    filas, region, k = [], None, 0
    for _, r in hoja.iloc[fila_cab + 1:].iterrows():
        if isinstance(r[0], str) and r[0].strip():
            region, k = " ".join(r[0].split()).title().replace("Total Nacional", "Total nacional"), 0
        camp = str(r[1]).strip() if pd.notna(r[1]) else ""
        if region and re.match(r"(?:20)?\d{2}\s*[-/]\s*(?:20)?\d{2}", camp) and pd.notna(r[col]) and k < 2:
            filas.append({"region": region, "posicion": ("anterior", "actual")[k], "etiqueta_boletin": camp,
                          "ha_acumulada": float(r[col])})
            k += 1
    return pd.DataFrame(filas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anios", nargs="*", type=int, default=[2024, 2025, 2026])
    ap.add_argument("--cultivo", default="Arroz")
    args = ap.parse_args()

    CRUDOS.mkdir(parents=True, exist_ok=True)
    tablas = []
    for (anio, mes), url in sorted(enlaces(args.anios).items()):
        z = descargar(url, CRUDOS / f"cuadros_{anio}_{mes:02d}.zip")
        try:
            t = cuadro_por_region(z, args.cultivo)
        except Exception as e:
            print(f"  {anio}-{mes:02d}: {e}")
            continue
        # El boletín del mes m cubre de agosto a m: define a qué campaña pertenece el acumulado
        a0 = anio if mes >= 8 else anio - 1
        t["campana"] = t.posicion.map({"actual": f"{a0}/{(a0 + 1) % 100:02d}", "anterior": f"{a0 - 1}/{a0 % 100:02d}"})
        t["mes"], t["boletin"] = mes, f"{anio}-{mes:02d}"
        tablas.append(t)
        print(f"  {anio}-{mes:02d}: {len(t)} filas")
    d = pd.concat(tablas, ignore_index=True)

    # Una campaña aparece en dos boletines (como actual y como anterior): manda el más reciente, que trae la cifra revisada
    d = d.sort_values("boletin").drop_duplicates(["region", "campana", "mes"], keep="last").drop(columns="posicion")
    d["orden"] = d.mes.map({m: i for i, m in enumerate(ORDEN_CAMPANA)})
    d = d.sort_values(["region", "campana", "orden"])
    d["ha_mes"] = d.groupby(["region", "campana"]).ha_acumulada.diff()
    primero = d.orden == 0
    d.loc[primero, "ha_mes"] = d.loc[primero, "ha_acumulada"]
    # Si falta el boletín anterior la resta no es la siembra del mes: se deja vacío
    hueco = d.groupby(["region", "campana"]).orden.diff().fillna(1) != 1
    d.loc[hueco & ~primero, "ha_mes"] = float("nan")
    salida = (RAIZ / "02_datos" / "procesados" if EN_PROYECTO else RAIZ) / f"siembras_siea_{sin_tildes(args.cultivo).lower()}.csv"
    d.drop(columns="orden").to_csv(salida, index=False)
    print(f"\n✓ {salida}")


if __name__ == "__main__":
    main()
