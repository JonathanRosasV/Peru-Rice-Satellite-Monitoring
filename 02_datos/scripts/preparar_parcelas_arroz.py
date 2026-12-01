"""Convierte el cuadro de estaciones SENAMHI en el insumo que espera fenologias_cafe.py.

Lee `02_datos/crudos/Cuadro_SENAMHI_estaciones_monitoreo.xlsx`, se queda con las
estaciones que tienen un cultivo activo, pasa las coordenadas de grados-minutos-segundos
a decimales (Perú: latitud sur y longitud oeste, ambas negativas) y escribe un CSV con
las columnas id, lat, lon, hectareas, region que el script de NDRE necesita. Conserva
la fase fenológica declarada por SENAMHI para poder contrastarla con la serie satelital.

Uso:
    python 02_datos/scripts/preparar_parcelas_arroz.py
    python 02_datos/scripts/preparar_parcelas_arroz.py --hectareas 4 --todas
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# Coordenadas de estaciones que en el cuadro original vienen mal transcritas.
# Cada entrada documenta el valor del archivo y el motivo de la corrección, para
# que quede rastro en el CSV de salida (columna coord_corregida).
CORRECCIONES = {
    "Picota": {
        "lat": -6.9203,
        "lon": -76.3319,
        "motivo": "el cuadro repite la coordenada de Tarapoto (06 30 46 S, 76 22 17 W); "
                  "se usa la ubicacion de la estacion de Picota, por verificar con SENAMHI",
    },
}

# Estas se anotan pero no se corrigen: hoy estan en descanso, asi que no entran
# a la corrida salvo que se pida --todas.
SOSPECHOSAS = {
    "Bellavista": "03 29 01 S / 73 05 01 W cae en Loreto, no en San Martin",
}


def dms_a_decimal(texto, hemisferio):
    """Pasa una coordenada tipo 76°22'17\" a grados decimales con signo.

    Acepta el grado tipográfico (°) y la ordinal masculina (º), que en el cuadro
    aparecen mezclados. `hemisferio` es "S" o "W": ambos van en negativo.
    """
    if texto is None or (isinstance(texto, float) and pd.isna(texto)):
        return None

    s = str(texto).strip()
    if not s:
        return None

    # Si ya viene en decimales, se respeta.
    try:
        return float(s)
    except ValueError:
        pass

    # Normaliza los distintos símbolos de grado, minuto y segundo a separadores simples.
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("º", " ").replace("°", " ").replace("’", " ").replace("'", " ")
    s = s.replace("”", " ").replace("″", " ").replace('"', " ").replace(",", ".")

    partes = re.findall(r"\d+(?:\.\d+)?", s)
    if not partes:
        return None

    grados = float(partes[0])
    minutos = float(partes[1]) if len(partes) > 1 else 0.0
    segundos = float(partes[2]) if len(partes) > 2 else 0.0

    dec = grados + minutos / 60.0 + segundos / 3600.0
    if hemisferio.upper() in ("S", "W", "O"):
        dec = -dec
    return round(dec, 6)


def slug(texto):
    """Identificador sin tildes ni espacios, para nombres de archivo."""
    s = unicodedata.normalize("NFKD", str(texto))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="02_datos/crudos/Cuadro_SENAMHI_estaciones_monitoreo.xlsx")
    parser.add_argument("--output", default="02_datos/crudos/parcelas_arroz.csv")
    parser.add_argument("--hectareas", type=float, default=1.0,
                        help="area nominal por estacion; el script de NDRE arma un cuadrado "
                             "de lado sqrt(ha*10000)*3 (1 ha da 300 m de lado)")
    parser.add_argument("--lado_m", type=float, default=None,
                        help="lado del cuadrado en metros; si se indica, ignora --hectareas. "
                             "Mas intuitivo para fijar la escala de la ventana de analisis")
    parser.add_argument("--cultivo", default="Arroz",
                        help="cultivo a filtrar (vacio para no filtrar)")
    parser.add_argument("--todas", action="store_true",
                        help="incluye tambien las estaciones en descanso")
    args = parser.parse_args()

    # El script de NDRE deriva el lado del cuadrado como sqrt(ha*10000)*3, asi que
    # para fijar un lado en metros hay que invertir esa relacion.
    if args.lado_m:
        args.hectareas = (args.lado_m / 3.0) ** 2 / 10000.0

    df = pd.read_excel(args.input)
    df.columns = [str(c).strip() for c in df.columns]

    col_dep = "Departamento"
    col_est = "Estación"
    col_lon = "Longitud"
    col_lat = "Latitud"

    faltan = [c for c in (col_dep, col_est, col_lon, col_lat) if c not in df.columns]
    if faltan:
        print(f"ERROR: el archivo no tiene las columnas {faltan}")
        print(f"       columnas encontradas: {list(df.columns)}")
        sys.exit(1)

    total_original = len(df)

    if not args.todas and args.cultivo:
        df = df[df.get("Cultivo").astype(str).str.strip().str.lower()
                == args.cultivo.strip().lower()].copy()

    if df.empty:
        print(f"ERROR: ninguna estacion con cultivo '{args.cultivo}'.")
        sys.exit(1)

    filas = []
    for _, r in df.iterrows():
        estacion = str(r[col_est]).strip()
        lat = dms_a_decimal(r[col_lat], "S")
        lon = dms_a_decimal(r[col_lon], "W")
        nota = ""

        fix = CORRECCIONES.get(estacion)
        if fix:
            lat, lon = fix["lat"], fix["lon"]
            nota = fix["motivo"]
        elif estacion in SOSPECHOSAS:
            nota = "REVISAR: " + SOSPECHOSAS[estacion]

        if lat is None or lon is None:
            print(f"  aviso: {estacion} sin coordenada legible, se omite")
            continue
        if not (-19 <= lat <= 0) or not (-82 <= lon <= -68):
            print(f"  aviso: {estacion} cae fuera del Peru (lat={lat}, lon={lon}), se omite")
            continue

        filas.append({
            "id": f"AR-{slug(estacion)}",
            "lat": lat,
            "lon": lon,
            "hectareas": args.hectareas,
            "region": str(r[col_dep]).strip(),
            "estacion": estacion,
            "altitud_msnm": r.get("Altitud (msnm)"),
            "cultivo": str(r.get("Cultivo", "")).strip(),
            "variedad": str(r.get("Variedad", "")).strip(),
            "fecha_siembra": r.get("Fecha de siembra"),
            "fase_senamhi": str(r.get("Fase fenológica", "")).strip(),
            "fase_desde": r.get("Fecha inicio de fase"),
            "estado_senamhi": str(r.get("Estado", "")).strip(),
            "coord_corregida": nota,
        })

    out = pd.DataFrame(filas)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\n{len(out)} de {total_original} estaciones -> {out_path}")
    print(f"Area nominal por estacion: {args.hectareas} ha "
          f"(cuadrado de {(args.hectareas * 10000) ** 0.5 * 3:.0f} m de lado)\n")
    cols = ["id", "region", "lat", "lon", "fase_senamhi", "fase_desde"]
    print(out[[c for c in cols if c in out.columns]].to_string(index=False))

    avisos = out[out["coord_corregida"] != ""]
    if not avisos.empty:
        print("\nNotas de coordenadas:")
        for _, r in avisos.iterrows():
            print(f"  {r['estacion']}: {r['coord_corregida']}")


if __name__ == "__main__":
    main()
