import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from sentinelhub import (
    SHConfig,
    SentinelHubStatistical,
    DataCollection,
    Geometry,
    CRS,
)

# Las reglas de fase viven aparte (no necesitan la API) para poder reclasificar sin descargar.
from fenologia_heuristica import INFERIR, clasificar_vigor, inferir_fenologia, inferir_fenologia_arroz  # noqa: F401

warnings.filterwarnings("ignore", category=FutureWarning)

# En consolas Windows (cp1252) evita UnicodeEncodeError al imprimir caracteres
# Unicode (flechas, checks). No afecta a Linux/Mac.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


EVALSCRIPT = """
//VERSION=3
// Enmascarado por SCL (clasificacion de escena de Sentinel-2 L2A). Sin esto, los
// pixeles con nube entran a la mediana y la serie salta de forma imposible
// (NDRE de 0.6 a -0.04 en diez dias). Clases excluidas:
//   0 sin dato, 1 saturado, 2 sombra de relieve, 3 sombra de nube,
//   8 nube probable, 9 nube muy probable, 10 cirro, 11 nieve.
// Se conserva la clase 6 (agua) a proposito: en arroz inundado el agua es senal
// real, no error, y su NDRE cercano a cero describe la fase de establecimiento.
function setup() {
  return {
    input: [{ bands: ["B04","B05","B8A","SCL","dataMask"] }],
    output: [
      { id: "ndre",  bands: 1, sampleType: "FLOAT32" },
      { id: "ndvi",  bands: 1, sampleType: "FLOAT32" },
      { id: "dataMask", bands: 1 }
    ]
  };
}

function evaluatePixel(s) {
  let scl = s.SCL;
  let malo = (scl == 0 || scl == 1 || scl == 2 || scl == 3 ||
              scl == 8 || scl == 9 || scl == 10 || scl == 11);
  let valido = (s.dataMask == 1 && !malo) ? 1 : 0;

  let ndre = (s.B8A - s.B05) / (s.B8A + s.B05 + 1e-6);
  let ndvi = (s.B8A - s.B04) / (s.B8A + s.B04 + 1e-6);
  return { ndre: [ndre], ndvi: [ndvi], dataMask: [valido] };
}
"""


# Variante compuesta. Con mosaicking SIMPLE (el de arriba) el servicio entrega, por
# pixel, la escena MAS RECIENTE del intervalo, nublada o no, y recien despues se
# enmascara: alargar el intervalo no suma fechas limpias, solo cambia cual escena se
# mira. Con ORBIT el evalscript recibe todas las pasadas del intervalo y se queda,
# por pixel, con la mediana de las que estan libres de nube. Un intervalo de 20 dias
# en Moyobamba (6 a 7 pasadas) tiene asi muchas mas chances de completar el predio.
EVALSCRIPT_COMPUESTO = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B04","B05","B8A","SCL","dataMask"] }],
    output: [
      { id: "ndre",  bands: 1, sampleType: "FLOAT32" },
      { id: "ndvi",  bands: 1, sampleType: "FLOAT32" },
      { id: "nobs",  bands: 1, sampleType: "UINT8" },
      { id: "dataMask", bands: 1 }
    ],
    mosaicking: "ORBIT"
  };
}
function mediana(v) {
  v.sort(function(a, b) { return a - b; });
  var n = v.length;
  return (n % 2 == 1) ? v[(n - 1) / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
function evaluatePixel(samples) {
  var ndre = [], ndvi = [];
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i], scl = s.SCL;
    var malo = (scl == 0 || scl == 1 || scl == 2 || scl == 3 ||
                scl == 8 || scl == 9 || scl == 10 || scl == 11);
    if (s.dataMask != 1 || malo) continue;
    ndre.push((s.B8A - s.B05) / (s.B8A + s.B05 + 1e-6));
    ndvi.push((s.B8A - s.B04) / (s.B8A + s.B04 + 1e-6));
  }
  if (ndre.length == 0) return { ndre: [NaN], ndvi: [NaN], nobs: [0], dataMask: [0] };
  return { ndre: [mediana(ndre)], ndvi: [mediana(ndvi)],
           nobs: [Math.min(ndre.length, 255)], dataMask: [1] };
}
"""


# Proveedores del servicio Sentinel Hub. Se elige con la variable SH_PROVEEDOR (entorno o
# .env): "planet" (Planet Insights Platform, por defecto) o "cdse" (Copernicus Data Space,
# gratuito, 30 000 unidades de procesamiento al mes; solo Sentinel, no PlanetScope).
# Cada uno lee sus propias credenciales, asi las dos cuentas conviven en el mismo .env:
#   planet -> SH_CLIENT_ID / SH_CLIENT_SECRET      cdse -> CDSE_CLIENT_ID / CDSE_CLIENT_SECRET
# SH_BASE_URL y SH_TOKEN_URL siguen mandando si se definen (p. ej. Sentinel Hub clasico).
PROVEEDORES = {
    "planet": {
        "prefijo": "SH",
        "base": "https://services.sentinel-hub.com",
        "token": "https://services.sentinel-hub.com/auth/realms/main/protocol/openid-connect/token",
    },
    "cdse": {
        "prefijo": "CDSE",
        "base": "https://sh.dataspace.copernicus.eu",
        "token": "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
    },
}


def cargar_dotenv(ruta=None):
    """Lee KEY=VALUE del .env de la raiz del proyecto; no pisa variables ya definidas.

    Sin `ruta` busca en la carpeta desde donde se corre y luego subiendo desde la del script
    (en este proyecto la raiz esta dos niveles arriba; en el repo publico el script y el
    .env conviven en la misma carpeta)."""
    aqui = Path(__file__).resolve()
    candidatos = [Path(ruta)] if ruta else [Path.cwd() / ".env"] + [d / ".env" for d in aqui.parents[:3]]
    p = next((c for c in candidatos if c.exists()), None)
    if p is None:
        return
    for linea in p.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        k, v = linea.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def configurar_sh():
    """SHConfig del proveedor elegido con SH_PROVEEDOR. Credenciales SOLO por entorno o .env."""
    cargar_dotenv()
    nombre = os.environ.get("SH_PROVEEDOR", "planet").strip().lower()
    if nombre not in PROVEEDORES:
        print(f"ERROR: SH_PROVEEDOR={nombre!r} no existe; opciones: {', '.join(PROVEEDORES)}.")
        sys.exit(1)
    prov = PROVEEDORES[nombre]
    config = SHConfig()
    config.sh_client_id = os.environ.get(f"{prov['prefijo']}_CLIENT_ID", "")
    config.sh_client_secret = os.environ.get(f"{prov['prefijo']}_CLIENT_SECRET", "")
    if not config.sh_client_id or not config.sh_client_secret:
        print(f"ERROR: define {prov['prefijo']}_CLIENT_ID y {prov['prefijo']}_CLIENT_SECRET "
              f"(entorno o .env) para el proveedor '{nombre}'.")
        sys.exit(1)
    if nombre == "planet":
        config.sh_base_url = os.environ.get("SH_BASE_URL", prov["base"])
        config.sh_token_url = os.environ.get("SH_TOKEN_URL", prov["token"])
    else:
        config.sh_base_url, config.sh_token_url = prov["base"], prov["token"]
    return config


def coleccion_sh(coleccion, config):
    """La coleccion atada al servicio de `config`. Las DataCollection de sentinelhub traen
    fija la URL de services.sentinel-hub.com y el pedido se va alli aunque sh_base_url diga
    otra cosa; para Copernicus Data Space hay que redefinirlas con su service_url."""
    base = config.sh_base_url.rstrip("/")
    if (coleccion.service_url or "").rstrip("/") == base:
        return coleccion
    nombre = f"{coleccion.name}_{base.split('//')[-1].split('.')[1].upper()}"
    if nombre in DataCollection.__members__:
        return DataCollection[nombre]
    return coleccion.define_from(nombre, service_url=base)


def parcela_a_poligono(lat, lon, hectareas, factor=3.0):
    """Cuadrado centrado en (lat, lon) cubriendo el área indicada.

    `factor` multiplica el LADO del cuadrado, no el área: con factor=3 la ventana
    cubre nueve veces las hectáreas declaradas. Ese margen absorbe el error de la
    coordenada (el punto rara vez cae en el centro geométrico del cultivo), pero a
    cambio mete en la mediana todo lo que rodea a la parcela. Con factor=1 la
    ventana equivale al área declarada.
    """
    if hectareas <= 0:
        raise ValueError("hectareas debe ser > 0")
    side_m = np.sqrt(hectareas * 10000.0) * factor
    lat_off = (side_m / 2) / 111320.0
    lon_off = (side_m / 2) / (111320.0 * np.cos(np.radians(lat)))
    coords = [
        [lon - lon_off, lat - lat_off],
        [lon + lon_off, lat - lat_off],
        [lon + lon_off, lat + lat_off],
        [lon - lon_off, lat + lat_off],
        [lon - lon_off, lat - lat_off],
    ]
    return Geometry({"type": "Polygon", "coordinates": [coords]}, crs=CRS.WGS84)


def cargar_geometrias(ruta, solo_contenidos=True):
    """Lee el GeoJSON de predios producido por descargar_catastro.py.

    Devuelve {parcela_id: (Geometry, propiedades)}. Por defecto descarta los
    predios marcados como 'cercano': ese polígono es un predio vecino, no la
    parcela, y usarlo mediría otro pedazo de tierra.
    """
    with open(ruta, encoding="utf-8") as fh:
        fc = json.load(fh)
    geoms = {}
    for ft in fc.get("features", []):
        props = ft.get("properties", {})
        pid = props.get("parcela_id")
        if pid is None:
            continue
        if solo_contenidos and props.get("relacion") != "contiene":
            continue
        geoms[str(pid)] = (Geometry(ft["geometry"], crs=CRS.WGS84), props)
    return geoms


TRAMO_INTERVALOS = 36   # intervalos por petición (36 decenas = un año)


def tramos(start, end, aggregation_days, n=TRAMO_INTERVALOS):
    """Parte [start, end] en tramos de n intervalos completos, alineados con start."""
    t0, fin = pd.Timestamp(start), pd.Timestamp(end)
    paso = pd.Timedelta(days=aggregation_days * n)
    while t0 < fin:
        t1 = min(t0 + paso, fin)
        yield t0.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d")
        t0 = t1


def fetch_ndre_timeseries(geom, start, end, config, aggregation_days=10, min_valid=0.40,
                          resolucion_m=0, compuesto=False):
    """Serie temporal de NDRE y NDVI (mediana por intervalo).

    `min_valid` es la fraccion minima de pixeles libres de nube que debe tener un
    intervalo para conservarlo. Con el enmascarado por SCL este filtro si opera:
    los intervalos muy nublados se descartan en lugar de devolver una mediana falsa.
    """
    # Ademas de la mediana se piden percentiles bajos y altos. Cuando la ventana mezcla
    # coberturas (cultivo anual dentro de un paisaje perenne), el cultivo es minoria y no
    # mueve el p50, pero si mueve la cola baja: un arrozal inundado hunde el p10 mientras
    # el p50 ni se entera. La amplitud p90-p10 mide cuanta mezcla hay en la ventana.
    calculations = {
        "default": {"statistics": {"default": {"percentiles": {"k": [10, 25, 50, 75, 90]}}}}
    }

    # Rejilla de muestreo. Con size=(30,30) el servicio reparte 900 muestras sobre el
    # recuadro de la geometria, sea del tamano que sea: en un predio de 1.5 ha eso son
    # muestras cada 4 m sobre bandas que nacen a 20 m, asi que se remuestrea y el
    # valid_ratio deja de contar pixeles reales. Con resolucion_m se pide la rejilla
    # nativa, para lo cual hay que pasar la geometria a UTM (la resolucion va en las
    # unidades del CRS, y en WGS84 serian grados).
    agg_kwargs = {}
    if resolucion_m and resolucion_m > 0:
        centro = geom.geometry.centroid
        geom = geom.transform(CRS.get_utm_from_wgs84(centro.x, centro.y))
        agg_kwargs["resolution"] = (resolucion_m, resolucion_m)
    else:
        agg_kwargs["size"] = (30, 30)

    # Una serie de varios años no cabe en una sola petición (el servicio corta por tiempo).
    # Se pide por tramos de TRAMO_INTERVALOS intervalos, todos alineados con la fecha de
    # inicio para que las decenas no se corran entre tramos.
    intervalos = []
    for t0, t1 in tramos(start, end, aggregation_days):
        request = SentinelHubStatistical(
            aggregation=SentinelHubStatistical.aggregation(
                evalscript=EVALSCRIPT_COMPUESTO if compuesto else EVALSCRIPT,
                time_interval=(t0, t1),
                aggregation_interval=f"P{aggregation_days}D",
                **agg_kwargs,
            ),
            input_data=[
                SentinelHubStatistical.input_data(
                    coleccion_sh(DataCollection.SENTINEL2_L2A, config),
                    maxcc=0.80,
                )
            ],
            geometry=geom,
            calculations=calculations,
            config=config,
        )
        try:
            intervalos += request.get_data()[0].get("data", [])
        except Exception as e:
            print(f"    Error API ({t0} a {t1}): {e}")

    # Denominador del filtro. sampleCount cuenta TODOS los pixeles del recuadro
    # envolvente, incluidos los que quedan fuera del poligono (el servicio los marca
    # como noData). Con un predio irregular eso hace que valid_ratio sature muy por
    # debajo de 1 (El Zacuy: 120 de 210 px, tope 0.57) y min_valid=0.40 exija en
    # realidad ~70% del predio despejado. Se usa como denominador el maximo de pixeles
    # validos observado en la serie: el intervalo mas limpio define cuantos pixeles
    # tiene el predio. Con un cuadrado sin predio coincide con sampleCount.
    def _validos(iv):
        st = iv.get("outputs", {}).get("ndre", {}).get("bands", {}).get("B0", {}).get("stats", {})
        return st.get("sampleCount", 0) - st.get("noDataCount", 0)
    pixeles_predio = max((_validos(iv) for iv in intervalos), default=0)

    rows = []
    for interval in intervalos:
        out = interval.get("outputs", {})
        ndre_stats = out.get("ndre", {}).get("bands", {}).get("B0", {}).get("stats", {})
        ndvi_stats = out.get("ndvi", {}).get("bands", {}).get("B0", {}).get("stats", {})
        nobs_stats = out.get("nobs", {}).get("bands", {}).get("B0", {}).get("stats", {})

        sample_count = ndre_stats.get("sampleCount", 0)
        no_data = ndre_stats.get("noDataCount", 0)
        valid_pixels = sample_count - no_data
        valid_ratio = valid_pixels / pixeles_predio if pixeles_predio else 0

        pct = ndre_stats.get("percentiles", {})
        ndre_p50 = pct.get("50.0")
        ndvi_p50 = ndvi_stats.get("percentiles", {}).get("50.0")
        if ndre_p50 in (None, "NaN") or valid_ratio < min_valid:
            continue

        rows.append({
            "fecha": interval["interval"]["from"][:10],
            "ndre_mean": ndre_p50,
            "ndvi_mean": ndvi_p50,
            "ndre_p10": pct.get("10.0"),
            "ndre_p25": pct.get("25.0"),
            "ndre_p75": pct.get("75.0"),
            "ndre_p90": pct.get("90.0"),
            "ndre_stDev": ndre_stats.get("stDev"),
            "valid_pixels": valid_pixels,
            "total_pixels": sample_count,
            "pixeles_predio": pixeles_predio,
            "valid_ratio": round(valid_ratio, 2),
            "pasadas_limpias_por_pixel": nobs_stats.get("mean"),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("fecha").reset_index(drop=True)
        df["ndre_smooth"] = df["ndre_mean"].rolling(3, center=True, min_periods=1).mean()
        df["ndvi_smooth"] = df["ndvi_mean"].rolling(3, center=True, min_periods=1).mean()
    return df


def plot_parcela(ts_df, parcela_id, out_path, region="", hectareas=None):
    # Backend no interactivo: el script solo guarda archivos, nunca abre ventanas.
    # Sin esto, en Windows matplotlib toma Tk y falla al cerrar ("Tcl_AsyncDelete").
    import matplotlib
    matplotlib.use("Agg")
    import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    if ts_df.empty:
        return

    df = ts_df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 4.5))

    ax.axhspan(0.00, 0.20, color="#DD6140", alpha=0.10)
    ax.axhspan(0.20, 0.30, color="#F4B6A0", alpha=0.10)
    ax.axhspan(0.30, 0.40, color="#FFE48A", alpha=0.10)
    ax.axhspan(0.40, 0.50, color="#C8EBED", alpha=0.20)
    ax.axhspan(0.50, 0.75, color="#72D2D5", alpha=0.20)

    ax.scatter(df["fecha"], df["ndre_mean"], s=18, color="#2D8B8E", alpha=0.45, zorder=2)
    ax.scatter(df["fecha"], df["ndvi_mean"], s=18, color="#FFC41D", alpha=0.35, zorder=2)
    # Corta la linea donde la serie tiene huecos. Sin esto, un tramo sin observacion
    # valida (nubes persistentes) se dibuja como un segmento recto y se lee como si
    # hubiera medicion continua.
    def cortar(col):
        f, v = [], []
        for i in range(len(df)):
            if i > 0 and (df["fecha"].iloc[i] - df["fecha"].iloc[i - 1]).days > 25:
                f.append(df["fecha"].iloc[i - 1] + pd.Timedelta(days=1))
                v.append(np.nan)
            f.append(df["fecha"].iloc[i])
            v.append(df[col].iloc[i])
        return f, v

    if "ndre_smooth" in df.columns:
        fx, vy = cortar("ndre_smooth")
        ax.plot(fx, vy, color="#2D8B8E", lw=2.2, label="NDRE (suav.)", zorder=3)
        fx, vy = cortar("ndvi_smooth")
        ax.plot(fx, vy, color="#FFC41D", lw=1.6, alpha=0.85, label="NDVI (suav.)", zorder=3)
    else:
        fx, vy = cortar("ndre_mean")
        ax.plot(fx, vy, color="#2D8B8E", lw=1.8, label="NDRE")
        fx, vy = cortar("ndvi_mean")
        ax.plot(fx, vy, color="#FFC41D", lw=1.2, alpha=0.7, label="NDVI")

    ax.set_ylim(0, 0.75)
    ax.set_xlim(df["fecha"].min(), df["fecha"].max())

    sub = [s for s in (region, f"{hectareas:.1f} ha" if hectareas is not None else None) if s]
    title = f"{parcela_id}" + (f", {', '.join(sub)}" if sub else "")
    ax.set_title(title, color="#111149", fontsize=15.6, weight="bold")
    ax.set_ylabel("NDRE / NDVI")

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)
        lbl.set_horizontalalignment("center")

    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def redibujar(out_dir):
    """Rehace un gráfico por parcela con la serie ya descargada."""
    ts = pd.read_csv(out_dir / "resultados_ndre_timeseries.csv")
    fen = pd.read_csv(out_dir / "resultados_fenologia.csv").set_index("parcela_id")
    (out_dir / "graficos").mkdir(exist_ok=True)
    for pid, s in ts.groupby("parcela_id", sort=False):
        fila = fen.loc[pid] if pid in fen.index else None
        plot_parcela(s, pid, out_dir / "graficos" / f"parcela_{pid}.png",
                     region=(fila["region"] if fila is not None and pd.notna(fila.get("region")) else ""),
                     hectareas=(float(fila["hectareas"]) if fila is not None and pd.notna(fila.get("hectareas")) else None))
    print(f"✓ {len(ts.parcela_id.unique())} gráficos → {out_dir / 'graficos'}")


def main():
    parser = argparse.ArgumentParser(description="Análisis fenológico de café (Sentinel-2 NDRE)")
    # Rutas por defecto relativas a la raíz del proyecto (ejecutar desde ahí).
    parser.add_argument("--input", default="02_datos/crudos/parcelas.xlsx",
                        help="Excel/CSV con columnas id,lat,lon,hectareas[,region] "
                             "(por defecto, las parcelas de café del proyecto)")
    parser.add_argument("--output", default="03_analisis/resultados_cafe/",
                        help="Directorio de salida")
    parser.add_argument("--meses_atras", type=int, default=12)
    parser.add_argument("--desde", default=None,
                        help="fecha inicial AAAA-MM-DD; tiene prioridad sobre --meses_atras "
                             "(línea base multianual: Sentinel-2 L2A existe desde 2015-2017)")
    parser.add_argument("--hasta", default=None, help="fecha final AAAA-MM-DD (por defecto, hoy)")
    parser.add_argument("--parcelas", nargs="*", default=None, help="limitar a estos ids")
    parser.add_argument("--agg_days", type=int, default=10)
    parser.add_argument("--min_valid", type=float, default=0.40,
                        help="fraccion minima de pixeles libres de nube por intervalo "
                             "(0.40 por defecto; bajarlo en zonas muy nubladas a costa de ruido)")
    parser.add_argument("--graficos", action="store_true")
    parser.add_argument("--geometrias", default=None,
                        help="GeoJSON de predios del catastro rural (lo genera "
                             "descargar_catastro.py). Las parcelas que aparezcan ahi se "
                             "recortan por el limite real del predio; el resto sigue con "
                             "el cuadrado centrado en la coordenada")
    parser.add_argument("--incluir_cercanos", action="store_true",
                        help="usa tambien los predios marcados como 'cercano'. NO se "
                             "recomienda: ese poligono es un predio vecino, no la parcela")
    parser.add_argument("--factor", type=float, default=3.0,
                        help="multiplica el LADO del cuadrado cuando no hay predio "
                             "(3.0 por defecto = nueve veces el area declarada)")
    parser.add_argument("--compuesto", action="store_true",
                        help="compuesto por pixel dentro de cada intervalo (mediana de las "
                             "pasadas libres de nube) en vez de la escena mas reciente. "
                             "Recomendado con --agg_days 20 en zonas nubladas")
    parser.add_argument("--cultivo", choices=sorted(INFERIR), default="cafe",
                        help="regla de fase: 'cafe' (perenne, nivel y tendencia) o 'arroz' "
                             "(anual, por campañas: emergencia, pico, maduración, cosecha)")
    parser.add_argument("--resolucion_m", type=float, default=0,
                        help="resolucion de muestreo en metros (p. ej. 20, la nativa de "
                             "las bandas red-edge). 0 mantiene la rejilla fija de 30x30")
    parser.add_argument("--solo_graficos", action="store_true",
                        help="redibuja los gráficos desde resultados_ndre_timeseries.csv de "
                             "--output, sin llamar a la API ni recalcular nada")
    args = parser.parse_args()

    if args.solo_graficos:
        redibujar(Path(args.output))
        return

    config = configurar_sh()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.graficos:
        (out_dir / "graficos").mkdir(exist_ok=True)

    input_path = Path(args.input)
    if input_path.suffix.lower() in (".xlsx", ".xlsm"):
        parcelas = pd.read_excel(input_path)
    else:
        parcelas = pd.read_csv(input_path)
    requeridas = {"id", "lat", "lon", "hectareas"}
    if not requeridas.issubset(parcelas.columns):
        print(f"ERROR: CSV debe tener columnas {requeridas}")
        sys.exit(1)
    if "region" not in parcelas.columns:
        parcelas["region"] = ""

    geometrias = {}
    if args.geometrias:
        geometrias = cargar_geometrias(args.geometrias,
                                       solo_contenidos=not args.incluir_cercanos)
        print(f"→ {len(geometrias)} parcelas con poligono de catastro")

    today = datetime.strptime(args.hasta, "%Y-%m-%d") if args.hasta else datetime.now()
    start = args.desde or (today - timedelta(days=30 * args.meses_atras)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")
    if args.parcelas:
        parcelas = parcelas[parcelas["id"].astype(str).isin(args.parcelas)].reset_index(drop=True)

    print(f"\n→ {len(parcelas)} parcelas a procesar")
    print(f"→ Ventana: {start} a {end}")
    print(f"→ Output: {out_dir.absolute()}\n")

    all_ts = []
    fenologia_rows = []

    for idx, row in parcelas.iterrows():
        pid = str(row["id"])
        print(f"[{idx+1:>3}/{len(parcelas)}] {pid} ({row['region']}) "
              f"lat={row['lat']:.4f}, lon={row['lon']:.4f}, {row['hectareas']:.2f} ha")

        try:
            if pid in geometrias:
                geom, props = geometrias[pid]
                fuente_geom = f"catastro:{props.get('cod_predio')}"
                area_geom = props.get("area_ha_catastro")
                print(f"    predio {props.get('cod_predio')}  {area_geom:.2f} ha "
                      f"({props.get('relacion')})")
            else:
                geom = parcela_a_poligono(row["lat"], row["lon"], row["hectareas"],
                                          factor=args.factor)
                fuente_geom = f"cuadrado_x{args.factor:g}"
                area_geom = row["hectareas"] * args.factor ** 2
            ts = fetch_ndre_timeseries(geom, start, end, config, args.agg_days,
                                       min_valid=args.min_valid,
                                       resolucion_m=args.resolucion_m,
                                       compuesto=args.compuesto)
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        if ts.empty:
            print(f"    sin datos válidos")
            fenologia_rows.append({
                "parcela_id": pid, "region": row["region"],
                "lat": row["lat"], "lon": row["lon"], "hectareas": row["hectareas"],
                "geometria": fuente_geom, "area_geometria_ha": area_geom,
                "fecha_ultimo": "", "ndre_actual": np.nan, "ndvi_actual": np.nan,
                "vigor": "sin datos", "fase": "sin datos",
                "confianza": "baja", "tendencia_30d": np.nan,
                "n_observaciones": 0,
            })
            continue

        ts["parcela_id"] = pid
        ts["region"] = row["region"]
        ts["geometria"] = fuente_geom
        all_ts.append(ts)

        fen = INFERIR[args.cultivo](ts, today, row["region"])
        ultimo = ts.sort_values("fecha").iloc[-1]
        fenologia_rows.append({
            "parcela_id": pid, "region": row["region"],
            "lat": row["lat"], "lon": row["lon"], "hectareas": row["hectareas"],
            "geometria": fuente_geom, "area_geometria_ha": area_geom,
            "fecha_ultimo": ultimo["fecha"],
            "ndre_actual": fen["ndre_actual"],
            "ndvi_actual": round(ultimo["ndvi_mean"], 3) if ultimo["ndvi_mean"] else None,
            "vigor": clasificar_vigor(fen["ndre_actual"]),
            "fase": fen["fase"],
            "confianza": fen["confianza"],
            "tendencia_30d": fen["tendencia_30d"],
            "n_observaciones": len(ts),
        })
        print(f"    NDRE={fen['ndre_actual']:.3f}  Δ30d={fen['tendencia_30d']:+.3f}  "
              f"→ {fen['fase']} ({fen['confianza']})")

        if args.graficos:
            plot_parcela(ts, pid, out_dir / "graficos" / f"parcela_{pid}.png",
                         region=row["region"], hectareas=row["hectareas"])

    if all_ts:
        ts_total = pd.concat(all_ts, ignore_index=True)
        ts_total = ts_total[["parcela_id", "region", "geometria", "fecha",
                             "ndre_mean", "ndvi_mean",
                             "ndre_p10", "ndre_p25", "ndre_p75", "ndre_p90",
                             "ndre_stDev", "valid_pixels", "total_pixels", "pixeles_predio",
                             "valid_ratio", "pasadas_limpias_por_pixel"]]
        ts_total.to_csv(out_dir / "resultados_ndre_timeseries.csv", index=False)

    fen_df = pd.DataFrame(fenologia_rows)
    fen_df.to_csv(out_dir / "resultados_fenologia.csv", index=False)

    print(f"\n✓ Time series → {out_dir / 'resultados_ndre_timeseries.csv'}")
    print(f"✓ Fenología   → {out_dir / 'resultados_fenologia.csv'}")
    if args.graficos:
        print(f"✓ Gráficos    → {out_dir / 'graficos/'}")

    print("\n=== RESUMEN ===")
    if not fen_df.empty:
        print("\nDistribución de fases:")
        for f, n in fen_df["fase"].value_counts().items():
            print(f"  {f:.<30} {n}")
        if fen_df["region"].any():
            print("\nVigor promedio por región:")
            for reg, g in fen_df.dropna(subset=["ndre_actual"]).groupby("region"):
                print(f"  {reg:.<20} NDRE = {g['ndre_actual'].mean():.3f}  ({len(g)} parcelas)")


if __name__ == "__main__":
    main()
