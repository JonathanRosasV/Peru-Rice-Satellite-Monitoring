"""
Del "cuándo" al "cuánto": superficie de arroz por campaña dentro de un recuadro, píxel a píxel.

La serie por lote dice cuándo emergió y cuándo terminó la campaña de UN lote. Aquí la misma
regla (cruces de NDRE = 0.30, pico de al menos 0.50) se aplica a cada píxel de 20 m de un
recuadro, con compuestos quincenales de Sentinel-2, y se cuentan las hectáreas que emergen en
cada quincena. Un píxel cuenta como arroz en una campaña si:
  1. su NDRE sube de menos de 0.30 a 0.50 o más y vuelve a caer bajo 0.30 en 45 a 165 días
     (el plátano y la caña no bajan; un pasto no llega a 0.50 tan rápido), y
  2. el radar lo vio inundado (percentil 25 del VV del mes < -15 dB) en el mes de la
     emergencia o en alguno de los dos anteriores. Es el criterio que separa al arroz de
     otros cultivos anuales de ciclo corto, y se reporta aparte para ver cuánto pesa.
     Se usa un percentil y no "el segundo valor más bajo", como en los mapas de inundación,
     porque desde mediados de 2025 Sentinel-1C duplicó las pasadas (de 4 a 6 por mes a 8 a
     10): con un estadístico de orden fijo, más pasadas son más oportunidades de ver agua y
     la superficie "con inundación" se duplicaba de un año al otro sin que cambiara el campo.
Las campañas que emergieron y todavía no caen se reportan como "en curso".

Nació como un recuadro de demostración alrededor de los lotes conocidos; hoy corre también sobre
distritos completos (recorte con el límite del INEI y siembra oficial del MIDAGRI al lado) y sobre
zonas grandes, partidas en teselas de hasta 2,400 píxeles por petición. Para un departamento:
    1. barrido grueso:  --zonas san_martin --res 100 --desde 2024-07-01 --sin_radar --guardar_mascara
    2. teselas_arroz.py sobre la máscara resultante elige las celdas de 20 km con arroz
    3. --teselas <csv> --desde 2017-12-25 --sin_radar --mascara doble corre todas y suma por distrito
Costo (Copernicus, set-2026): ~11 unidades de procesamiento por millón de píxeles y compuesto de
15 días (NDRE en int16 y tres bandas; la cuota gratuita es de 30,000 al mes).

Uso:
    python 02_datos/scripts/superficie_arroz.py [--zonas chira tumbes] [--desde 2025-07-01]
        [--mascara seca|seca_local|suelo|doble|barrial|ninguna] [--suelo_max 0.10] [--pendiente_max 5] [--sierra_seca] [--res 20]
        [--teselas archivo.csv] [--guardar_mascara] [--estimar]
Salidas: 03_analisis/superficie_arroz/superficie_<zona>.png, superficie_por_quincena.csv,
         superficie_por_semestre.csv (con la siembra oficial), superficie_por_distrito.csv
         (y _total al sumar teselas), superficie_por_campana.csv y validacion_predios.csv.
         ha_arroz suma las quincenas de emergencia (un píxel con dos emergencias en el semestre
         cuenta dos veces); ha_arroz_pix cuenta cada píxel una sola vez por semestre.

Definición única de la cifra satelital (auditoría del 22-nov-2026, A7): la que se reporta es ha_arroz de ESTE script
(suma de emergencias, comparable con "siembras" del MIDAGRI, que también cuenta cada siembra), corrida con la regla del
bloque en la línea de comandos: en la costa, --mascara suelo --pendiente_max 5 --sierra_seca. diagnostico_mascara.py
queda como diagnóstico (comparar reglas desde la caché); contaba píxeles distintos (ha_arroz_pix), de ahí ~8 % menos.
Desde el 22-nov también: --hasta obligatorio, --mascara obligatoria con --teselas/--bbox, --solo_cache (0 PU), campañas
en curso con pico mínimo (--en_curso), interpolación sin rellenar huecos largos, y columnas meses_previos / reportable
(regla de arranque, MESES_PREVIOS) en los cuadros por semestre y por distrito.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
try:
    import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed; opcional fuera del proyecto)
except ImportError:
    pass
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform
from sentinelhub import (CRS, BBox, DataCollection, MimeType, SentinelHubRequest,
                         bbox_to_dimensions)

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fenologia_heuristica import MIN_PICO, UMBRAL  # noqa: E402
from fenologias_cafe import coleccion_sh, configurar_sh  # noqa: E402
from serie_sentinel1 import UMBRAL_INUND_DB  # noqa: E402

# Dentro del proyecto la raíz está dos niveles arriba; en el repositorio público de código los
# scripts viven sueltos y todo (caché, salidas) se resuelve respecto de su propia carpeta.
_AQUI = Path(__file__).resolve()
EN_PROYECTO = (_AQUI.parents[2] / "02_datos").is_dir()
RAIZ = _AQUI.parents[2] if EN_PROYECTO else _AQUI.parent
CACHE = RAIZ / "02_datos" / "procesados" / "imagenes" / "superficie" if EN_PROYECTO else RAIZ / "cache_superficie"
TINTA, TENUE, TEAL, NARANJA = "#1B1F4B", "#6B7280", "#0093A0", "#D4562F"
RES = 20                      # metros; se cambia con --res (100 m para un barrido grueso de un departamento)
PASO_DIAS = 15
DOBLE_MESES = 24         # separación máxima entre las dos emergencias de la regla doble (--doble_meses)
FILAS_FRANJA = 200            # filas de píxeles que se procesan a la vez
DURACION = (45, 165)          # días entre emergencia y fin de campaña que admite un arrozal
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]
MAX_PX = 2400                 # lado máximo de una petición al Process API (el servicio admite 2,500)
ESCALA_INT16 = 10000          # el NDRE se guarda como entero de 16 bits (NDRE x 10,000); -32768 = sin dato
NODATA_INT16 = -32768
# Máscara que separa el arroz de otros ciclos verdes:
#   seca    = píxel con algún ciclo que emergió en estación seca (costa norte: solo cicla lo regado)
#   doble   = píxel con dos ciclos en 24 meses o menos (selva alta: el arroz es el único que dobla campaña)
#   ninguna = todo ciclo de NDRE cuenta
MASCARAS = ("seca", "seca_local", "suelo", "doble", "doble_local", "barrial", "ninguna")
BARRIAL_ANTES = (1, 8)  # máscara "barrial" (selva baja, Loreto): el arroz de barrial se siembra en el barro que deja el río
                        # al bajar (jun-set) y el barrial estuvo bajo agua en la creciente anterior. Un ciclo cuenta si el
                        # radar vio el píxel inundado (VV p25 mensual < UMBRAL_INUND_DB) en alguno de los meses entre
                        # BARRIAL_ANTES[0] y BARRIAL_ANTES[1] meses antes de la emergencia, y el píxel no es agua
                        # permanente. El pasto de restinga que se inunda también pasa la condición de agua, pero no la
                        # de duración (sigue verde hasta la creciente siguiente, más de 165 días); el bosque y la tierra
                        # firme nunca se inundan. Se cambia con --barrial_antes. Con (1, 1) o (1, 2) se exige que la
                        # última inundación sea del mes anterior (o de los dos anteriores) a la emergencia: así se queda
                        # el barrial de playa (emerge del agua y se siembra enseguida) y cae la restinga cultivada y el
                        # pasto de cocha, inundados en la creciente pero ya verdes desde junio (diagnóstico del 2-nov-2026,
                        # lanzadores/diag_restinga.py: barrial confirmado conserva 0.86-1.0 con (1,1), restinga 0.05-0.23).
SUELO_MAX = 0.10      # NDRE máximo del suelo antes de emerger para la máscara "suelo" (--suelo_max)
PENDIENTE_MAX = None  # grados; con --pendiente_max solo cuentan los píxeles más planos que esto (bajo ALT_COSTA)
ALT_COSTA = 300       # metros; por encima no se aplica la pendiente (el arroz de sierra está en ladera)
SIERRA_SECA = False   # --sierra_seca: por encima de ALT_COSTA un ciclo cuenta solo si el mismo píxel tuvo un ciclo completo de
                      # estación seca a 12 meses o menos (la ladera reverdece con las lluvias y no tiene ciclo seco; el arroz de
                      # riego sí). Con --mascara suelo --pendiente_max 5 es la regla de referencia de la costa (9-nov-2026); el
                      # ciclo seco que valida no necesita cumplir el suelo, como en diagnostico_mascara.py.
RADAR_RES = None      # metros del píxel del radar (--radar_res); None = igual que RES. A 40 m cuesta un cuarto que a 20 m
                      # y una parcela inundada de varias hectáreas se ve igual; al leerlo se repite cada píxel
RADAR_HASTA = None    # último mes de radar que se descarga (--radar_hasta AAAA-MM); las emergencias posteriores
                      # quedan "sin inundación" (sirve para pagar solo los meses de la campaña que se compara)
TIMEOUT_S = 900       # segundos de espera por petición (--timeout_s); también para las sesiones nuevas de los reintentos
INTERP_HUECOS_LARGOS = False  # --interp_huecos_largos: comportamiento anterior al 22-nov-2026 (rellenaba el inicio de huecos largos)
EN_CURSO = "pico"     # --en_curso: "pico" = una campaña en curso cuenta solo si ya llegó al pico mínimo (MIN_PICO); "aparte" =
                      # se reporta en ha_en_curso pero no entra en ha_arroz; "todas" = comportamiento anterior al 22-nov-2026
                      # (cualquier cruce del umbral, sin pico). Auditoría del 22-nov, hallazgo A3.
SOLO_CACHE = False    # --solo_cache: no descarga nada; si falta una capa, la lista y se detiene (recálculos de 0 PU)
CORTE_CACHE = pd.Timestamp("2026-10-16")   # todas las cachés se bajaron con --hasta 2026-10-16: el último compuesto (y el último
                      # mes de radar) quedó cortado en esa fecha. Con un --hasta posterior esos archivos NO valen (hallazgo M8).
# Meses de serie que exige cada máscara ANTES del inicio de un semestre para que ese semestre sea reportable (regla de
# arranque, hallazgo A1): el suelo previo y el primer cruce necesitan pasos anteriores; las reglas que validan un ciclo
# con otro (seca, doble, doble_local) necesitan la ventana completa; el barrial, la creciente previa en el radar.
MESES_PREVIOS = {"suelo": 6, "seca": 12, "seca_local": 12, "doble": 24, "doble_local": 12, "ninguna": 3,
                 "barrial": 6}   # barrial: 8 meses de radar antes de la emergencia; el radar empieza 2 meses antes que el NDRE
DIAS_DESPUES = 90     # y la serie debe seguir al menos 90 días tras el fin del semestre (las emergencias de junio llegan al pico)
AGUA_CONTEXTO = None  # (dB, metros, fracción) con --agua_contexto: el radar como contexto y no por píxel. En la selva el
                      # percentil 25 mensual casi nunca ve la lámina del trasplante en el píxel (15 a 20 % del arrozal
                      # conocido del Alto Mayo bajo -15 dB), pero un bloque de arrozales tiene lámina en alguna parte cada
                      # campaña y un claro de pasto o purma en ninguna. Un píxel de la máscara cuenta en un semestre solo si,
                      # en su vecindario, esa fracción de los píxeles de la máscara con ciclo en el semestre tuvo VV p25
                      # mensual mínimo (meses del semestre y los dos anteriores) bajo el umbral. Huallaga Central 2025-26
                      # con (-13, 1000, 0.2): Picota 2.00 -> 1.33, Buenos Aires 1.42 -> 0.10, Alto Mayo 0.84 -> 0.82.

# Recuadros en grados (oeste, sur, este, norte) y predios conocidos para validar
ZONAS = {
    "chira": {"titulo": "Valle del Chira (Marcavelica e Ignacio Escudero, Sullana)",
              "bbox": (-80.860, -4.892, -80.770, -4.830),
              "predios": "02_datos/procesados/catastro/predios_chira.geojson",
              "parcelas": "02_datos/procesados/parcelas_chira.csv"},
    "tumbes": {"titulo": "Corrales, Tumbes",
               "bbox": (-80.4735, -3.6405, -80.4465, -3.6135),
               "predios": "02_datos/procesados/catastro/predios_fotos.geojson",
               "parcelas": None},
    # Distritos completos, para contrastar con la estadística distrital del MIDAGRI. El recuadro
    # cubre la franja irrigada; "distritos" recorta el conteo al límite distrital (códigos INEI).
    "distritos_chira": {"titulo": "Distritos de Marcavelica e Ignacio Escudero (Sullana, Piura)",
                        "bbox": (-80.970, -4.905, -80.630, -4.740),
                        "distritos": ["200605", "200603"],
                        "predios": "02_datos/procesados/catastro/predios_chira.geojson",
                        "parcelas": "02_datos/procesados/parcelas_chira.csv"},
    "distrito_corrales": {"titulo": "Distrito de Corrales (Tumbes)",
                          "bbox": (-80.556, -3.676, -80.441, -3.502),
                          "distritos": ["240102"],
                          "predios": "02_datos/procesados/catastro/predios_fotos.geojson",
                          "parcelas": None},
    # San Martín. Los códigos de menos de seis dígitos son prefijos: "22" = todos los distritos del
    # departamento, "2208" = los de la provincia de Rioja.
    "altomayo": {"titulo": "Yuracyacu y San Fernando (Rioja, San Martín)",
                 "bbox": (-77.314, -5.980, -77.149, -5.776),
                 "distritos": ["220809", "220807"], "mascara": "doble",
                 "predios": None, "parcelas": None},
    # Costa norte completa: Tumbes, Piura, Lambayeque y La Libertad (franja irrigada hasta ~78.2 O). 356 x 630 km:
    # solo con --res 200 (barrido para ubicar los valles; la serie fina va por teselas).
    "costa_norte": {"titulo": "Costa norte: Tumbes, Piura, Lambayeque y La Libertad",
                    "bbox": (-81.40, -9.10, -78.20, -3.40),
                    # solo distritos con siembra oficial de arroz >= 200 ha/año (2022-2025): fuera de ellos el bosque seco y la caña
                    # dibujan ciclos que el filtro de riego no separa del arroz
                    "distritos": ["130401", "130402", "130403", "130701", "130702", "130703", "130705", "131101", "131202", "131203", "140101", "140102", "140105", "140106", "140107", "140108", "140109", "140110", "140111", "140112", "140115", "140201", "140203", "140204", "140205", "140206", "140301", "140305", "140306", "140311", "140312", "200101", "200105", "200107", "200108", "200109", "200110", "200111", "200114", "200207", "200210", "200401", "200402", "200405", "200407", "200408", "200502", "200505", "200506", "200601", "200603", "200605", "200607", "200608", "200801", "200802", "200803", "200804", "200805", "200806", "240101", "240102", "240103", "240105", "240106", "240304"],
                    "mascara": "seca",
                    "predios": None, "parcelas": None},
    # Departamento de Tumbes completo a 20 m: los cinco distritos con arroz (Tumbes, Corrales, La Cruz, San Juan de la
    # Virgen y Papayal). San Jacinto se excluye: el MIDAGRI le registra ~200 ha al año y el barrido de 200 m le asignaba
    # 29,000 (bosque seco). Los lotes visitados en Corrales sirven de validación.
    "tumbes_dpto": {"titulo": "Departamento de Tumbes (distritos arroceros)",
                    "bbox": (-80.593, -3.773, -80.192, -3.485),
                    "distritos": ["240101", "240102", "240103", "240106", "240304"], "mascara": "seca",
                    "predios": "02_datos/procesados/catastro/predios_fotos.geojson", "parcelas": None},
    "san_martin": {"titulo": "Departamento de San Martín",
                   "bbox": (-77.78, -8.80, -75.48, -5.40),      # 250 x 375 km: solo tiene sentido con --res 100
                   "distritos": ["22"], "mascara": "doble",
                   "predios": None, "parcelas": None},
}
DISTRITOS_GEOJSON = "02_datos/procesados/geo/peru_distrital_simple.geojson" if EN_PROYECTO else "peru_distrital_simple.geojson"
# Siembra oficial por distrito y mes (la escribe extraer_dinamica_midagri.py); si no está, las tablas salen sin esa columna
MIDAGRI_CSV = "02_datos/crudos/midagri_arroz_distrital.csv" if EN_PROYECTO else "midagri_arroz_distrital.csv"
DISTRITOS_URL = "https://raw.githubusercontent.com/juaneladio/peru-geojson/master/peru_distrital_simple.geojson"

# Mediana del NDRE de las pasadas limpias del periodo, como entero de 16 bits. Tres bandas de entrada
# (SCL = 0 ya marca el "sin dato", no hace falta dataMask) y salida entera: la mitad de unidades de
# procesamiento que la versión anterior en FLOAT32 con cuatro bandas, y la mitad de disco.
EVALSCRIPT_NDRE = """
//VERSION=3
function setup() {
  return { input: [{ bands: ["B05", "B8A", "SCL"] }],
           output: { bands: 1, sampleType: "INT16" }, mosaicking: "ORBIT" };
}
function evaluatePixel(samples) {
  var v = [];
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i], c = s.SCL;
    if (c == 0 || c == 1 || c == 2 || c == 3 || c == 8 || c == 9 || c == 10 || c == 11) continue;
    v.push((s.B8A - s.B05) / (s.B8A + s.B05 + 1e-6));
  }
  if (v.length == 0) return [%(nodata)d];
  v.sort(function(a, b) { return a - b; });
  var n = v.length;
  var m = n %% 2 ? v[(n - 1) / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  return [Math.round(m * %(escala)d)];
}
""" % {"nodata": NODATA_INT16, "escala": ESCALA_INT16}


EVALSCRIPT_VV_P25 = """
//VERSION=3
function setup() {
  return { input: [{ bands: ["VV", "dataMask"] }],
           output: { bands: 2, sampleType: "FLOAT32" }, mosaicking: "ORBIT" };
}
function evaluatePixel(samples) {
  var v = [];
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i];
    if (s.dataMask != 1 || !(s.VV > 0)) continue;
    v.push(10.0 * Math.log(s.VV) / Math.LN10);
  }
  if (v.length == 0) return [NaN, 0];
  v.sort(function(a, b) { return a - b; });
  var pos = 0.25 * (v.length - 1), k = Math.floor(pos), f = pos - k;
  var q = (k + 1 < v.length) ? v[k] * (1 - f) + v[k + 1] * f : v[k];
  return [q, v.length];
}
"""


def pedir_con_reintentos(hacer, other_args, intentos=12, espera=45):
    """`hacer(other_args, config)` construye la petición. Si el servicio devuelve un 500, espera y
    vuelve a intentar con una sesión nueva (token nuevo). El 500 más frecuente en oct-2026 es el del
    DEM ("Could not load necessary digital elevation model for orthorectification") al ortorrectificar
    Sentinel-1: es intermitente pero puede repetirse muchas veces seguidas en la misma petición, así
    que a partir del segundo fallo se rota el DEM entre COPERNICUS, COPERNICUS_90 y COPERNICUS_30
    (la gamma0 de terreno cambia poco y un mes con otro DEM no mueve el percentil 25).
    También se reintenta (con sesión nueva) cuando la red deja la petición colgada o se corta: tiempo de
    espera agotado, conexión cerrada o nombre no resuelto (hotspot, oct-2026). Cualquier otro error se propaga."""
    import copy, time
    dems = ["COPERNICUS", "COPERNICUS_90", "COPERNICUS_30"]
    red = ("timed out", "Timeout", "Connection", "Max retries", "RemoteDisconnected", "getaddrinfo")
    oa = other_args
    config = None                                      # None = la de la zona; luego una nueva por intento
    for i in range(intentos):
        try:
            return hacer(oa, config).get_data()[0]
        except Exception as e:                         # DownloadFailedException envuelve el HTTPError
            texto = str(e)
            dem = "elevation model" in texto
            if i == intentos - 1 or not ("500" in texto or dem or any(r in texto for r in red)):
                raise
            if dem and i >= 1 and oa and "demInstance" in oa.get("processing", {}):
                actual = oa["processing"]["demInstance"]
                oa = copy.deepcopy(oa); oa["processing"]["demInstance"] = dems[(dems.index(actual) + 1) % 3]
            motivo = ("DEM " + oa["processing"]["demInstance"] if dem else
                      "500 del servicio" if "500" in texto else "red: " + texto.strip().splitlines()[-1][:90])
            print(f"    {motivo}; reintento {i + 1} en {espera} s con sesión nueva", flush=True)
            time.sleep(espera)
            config = configurar_sh(); config.download_timeout_seconds = TIMEOUT_S; config.max_download_attempts = 3


def pedir(evalscript, coleccion, bbox, intervalo, config, other_args=None, optico=False, res=None):
    """Una petición al Process API, partida en teselas de hasta MAX_PX de lado si el recuadro es
    mayor (el servicio no sirve más de 2,500 píxeles por lado). Devuelve el arreglo completo
    (alto, ancho, bandas), ensamblado en el mismo orden de filas y columnas que una petición única.
    `res` permite pedir una capa a otra resolución que RES (el radar con --radar_res)."""
    res = res or RES
    ancho, alto = bbox_to_dimensions(bbox, resolution=res)
    cortes = lambda n: list(range(0, n, MAX_PX)) + [n]        # noqa: E731
    filas = []
    for r0, r1 in zip(cortes(alto)[:-1], cortes(alto)[1:]):
        fila = []
        for c0, c1 in zip(cortes(ancho)[:-1], cortes(ancho)[1:]):
            sub = BBox((bbox.min_x + c0 * res, bbox.max_y - r1 * res,
                        bbox.min_x + c1 * res, bbox.max_y - r0 * res), crs=bbox.crs)
            def hacer(oa, cfg, sub=sub, c0=c0, c1=c1, r0=r0, r1=r1):
                cfg = cfg or config
                return SentinelHubRequest(
                    evalscript=evalscript,
                    input_data=[SentinelHubRequest.input_data(coleccion_sh(coleccion, cfg), time_interval=intervalo,
                                                              maxcc=0.9 if optico else None, other_args=oa)],
                    responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
                    bbox=sub, size=(c1 - c0, r1 - r0), config=cfg)
            arr = pedir_con_reintentos(hacer, other_args)
            fila.append(arr if arr.ndim == 3 else arr[..., None])
        filas.append(np.concatenate(fila, axis=1))
    return np.concatenate(filas, axis=0)


def vv_p25_mensual(bbox, desde, hasta, config):
    """Percentil 25 del VV (dB) de todas las pasadas del mes y número de pasadas, por píxel."""
    arr = pedir(EVALSCRIPT_VV_P25, DataCollection.SENTINEL1_IW, bbox, (desde, hasta), config,
                other_args={"dataFilter": {"acquisitionMode": "IW", "polarization": "DV"},
                            "processing": {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True,
                                           "demInstance": "COPERNICUS"}}, res=RADAR_RES)
    return arr[..., 0], arr[..., 1]


def uso_pu(config):
    """Unidades de procesamiento consumidas en el mes, según la cuenta del proveedor (accounting/usage)."""
    import requests
    r = requests.get(f"{config.sh_base_url}/api/v1/accounting/usage", headers={"Authorization": f"Bearer {_token(config)}"}, timeout=60)
    return float(r.json()["processingUnitsMonthly"]["consumed"])


def _token(config):
    import requests
    r = requests.post(config.sh_token_url, data={"grant_type": "client_credentials", "client_id": config.sh_client_id,
                                                 "client_secret": config.sh_client_secret}, timeout=60)
    return r.json()["access_token"]


def pu_de_peticion(config, bbox, ancho, alto, evalscript, tipo, t0, t1, filtro=None, procesamiento=None):
    """Hace una petición al Process API y devuelve lo que cobró, leído de la cabecera x-processingunits-spent
    (es exacto e inmediato; la cuenta de accounting/usage se retrasa y no sirve para medir una petición)."""
    import requests
    dato = {"type": tipo, "dataFilter": {"timeRange": {"from": f"{t0}T00:00:00Z", "to": f"{t1}T23:59:59Z"}, **(filtro or {})}}
    if procesamiento:
        dato["processing"] = procesamiento
    cuerpo = {"input": {"bounds": {"bbox": [bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y],
                                   "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{bbox.crs.epsg}"}},
                        "data": [dato]},
              "output": {"width": ancho, "height": alto, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
              "evalscript": evalscript}
    r = requests.post(f"{config.sh_base_url}/api/v1/process", headers={"Authorization": f"Bearer {_token(config)}"},
                      json=cuerpo, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"Process API {r.status_code}: {r.text[:200]}")
    return float(r.headers["x-processingunits-spent"])


def estimar(zonas, desde, hasta, config, con_radar=True, lado_ndre=512, lado_radar=256):
    """Mide el costo ANTES de una corrida: pide una ventana pequeña, en el CENTRO de cada zona, de cada tipo de
    capa (NDRE en tres fechas repartidas en el periodo y un mes de radar), lee lo que cobró cada petición y lo
    escala por píxeles y capas. El cobro es casi lineal en píxeles pero depende de cuántas escenas entran en cada
    compuesto: por eso el NDRE se mide en tres fechas y la estimación usa la más cara como techo.
    Ojo: elegir zonas con tierra (una ventana sobre el mar o sin escenas cobra el mínimo, 0.005 PU, y subestima).
    Gasta del orden de 10 a 60 PU por zona."""
    quincenas = pd.date_range(desde, hasta, freq=f"{PASO_DIAS}D")
    meses = pd.period_range(pd.Timestamp(desde) - pd.DateOffset(months=2), hasta, freq="M")
    fechas_prueba = [quincenas[i] for i in sorted({0, len(quincenas) // 2, len(quincenas) - 1})]
    filtro_vv = {"acquisitionMode": "IW", "polarization": "DV"}
    proc_vv = {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True, "demInstance": "COPERNICUS"}
    filas = []
    for zona in zonas:
        bbox = bbox_utm(*ZONAS[zona]["bbox"])
        ancho, alto = bbox_to_dimensions(bbox, resolution=RES)
        mpx = ancho * alto / 1e6
        cx, cy = (bbox.min_x + bbox.max_x) / 2, (bbox.min_y + bbox.max_y) / 2

        def ventana(lado):
            w, h = min(lado, ancho), min(lado, alto)
            x0 = round((cx - w * RES / 2) / RES) * RES
            y0 = round((cy - h * RES / 2) / RES) * RES
            return BBox((x0, y0, x0 + w * RES, y0 + h * RES), crs=bbox.crs), w, h
        vb, w, h = ventana(lado_ndre)
        costos = []
        for q in fechas_prueba:
            fin = min(q + pd.Timedelta(days=PASO_DIAS - 1), pd.Timestamp(hasta))
            pu = pu_de_peticion(config, vb, w, h, EVALSCRIPT_NDRE, "sentinel-2-l2a", f"{q:%Y-%m-%d}", f"{fin:%Y-%m-%d}",
                                filtro={"maxCloudCoverage": 90})
            costos.append(pu / (w * h / 1e6))
        pu_vv = np.nan
        if con_radar:
            rb, w, h = ventana(lado_radar)
            m = meses[len(meses) // 2]
            pu_vv = pu_de_peticion(config, rb, w, h, EVALSCRIPT_VV_P25, "sentinel-1-grd", f"{m.start_time:%Y-%m-%d}",
                                   f"{m.end_time:%Y-%m-%d}", filtro=filtro_vv, procesamiento=proc_vv) / (w * h / 1e6)
        filas.append({"zona": zona, "mpx": round(mpx, 2), "capas_ndre": len(quincenas), "meses_radar": len(meses) if con_radar else 0,
                      "pu_mpx_ndre_tipico": round(float(np.mean(costos)), 1), "pu_mpx_ndre_techo": round(float(np.max(costos)), 1),
                      "pu_mpx_radar": round(pu_vv, 1) if con_radar else np.nan,
                      "pu_ndre_tipico": round(mpx * float(np.mean(costos)) * len(quincenas)),
                      "pu_ndre_techo": round(mpx * float(np.max(costos)) * len(quincenas)),
                      "pu_radar": round(mpx * pu_vv * len(meses)) if con_radar else 0})
    t = pd.DataFrame(filas)
    t["pu_total_techo"] = t.pu_ndre_techo + t.pu_radar
    return t


def bbox_utm(oeste, sur, este, norte) -> BBox:
    crs = CRS.get_utm_from_wgs84((oeste + este) / 2, (sur + norte) / 2)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{crs.epsg}", always_xy=True)
    x0, y0 = tr.transform(oeste, sur)
    x1, y1 = tr.transform(este, norte)
    red = lambda v: round(v / RES) * RES      # noqa: E731  (rejilla alineada a 20 m)
    return BBox((red(x0), red(y0), red(x1), red(y1)), crs=crs)


def ndre_compuesto(bbox, d0, d1, config):
    """Mediana del NDRE del periodo como int16 (NDRE x 10,000; -32768 sin dato)."""
    return pedir(EVALSCRIPT_NDRE, DataCollection.SENTINEL2_L2A, bbox, (d0, d1), config, optico=True)[..., 0].astype("int16")


def carpeta_cache(zona):
    """Una carpeta por zona; si la resolución no es la de 20 m, se agrega al nombre."""
    return CACHE / (zona if RES == 20 else f"{zona}_{RES}m")


def pendiente_dem(oeste, sur, este, norte, bbox, forma):
    """Pendiente (grados) y altitud (m) de cada píxel de la rejilla de la zona, del Copernicus DEM de
    30 m leído de los archivos públicos en AWS (sin cuota ni credenciales, como topografia_parcelas.py).
    El bosque seco que reverdece con la lluvia está en ladera; el arroz de la costa, en valle plano
    (el 90% de sus píxeles tiene menos de 2 grados). Devuelve (pendiente float32, altitud int16)."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds
    alto, ancho = forma
    z = np.full((alto, ancho), np.nan, dtype="float32")
    dst_tr = from_origin(bbox.min_x, bbox.max_y, RES, RES)
    m = 0.02                                   # margen en grados para que el borde tenga vecinos
    for lat in range(int(np.floor(sur - m)), int(np.floor(norte + m)) + 1):
        for lon in range(int(np.floor(oeste - m)), int(np.floor(este + m)) + 1):
            nombre = (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
                      f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")
            # Si la tesela del DEM está bajada (lanzadores/bajar_dem.py -> 02_datos/procesados/dem/), se lee de ahí:
            # en redes lentas la lectura remota por rangos de GDAL se corta o tarda horas.
            local = RAIZ / "02_datos" / "procesados" / "dem" / f"{nombre}.tif"
            ruta = str(local) if local.exists() else f"https://copernicus-dem-30m.s3.amazonaws.com/{nombre}/{nombre}.tif"
            with rasterio.open(ruta) as src:
                x0, y0, x1, y1 = max(oeste - m, lon), max(sur - m, lat), min(este + m, lon + 1), min(norte + m, lat + 1)
                win = from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
                reproject(src.read(1, window=win).astype("float32"), z, src_transform=src.window_transform(win),
                          src_crs=src.crs, dst_transform=dst_tr, dst_crs=f"EPSG:{bbox.crs.epsg}",
                          resampling=Resampling.bilinear, dst_nodata=np.nan, init_dest_nodata=False)
    gy, gx = np.gradient(z, RES)
    pend = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
    return pend, np.nan_to_num(z, nan=-1).astype("int16")


def pendiente_zona(zona, bbox, forma):
    """Pendiente y altitud de la zona, en caché junto a las capas (pendiente.npz)."""
    f = carpeta_cache(zona) / "pendiente.npz"
    if not f.exists() and SOLO_CACHE:
        raise SystemExit(f"SOLO_CACHE: a {zona} le falta pendiente.npz (DEM); no se descarga")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        pend, alt = pendiente_dem(*ZONAS[zona]["bbox"], bbox, forma)
        np.savez_compressed(f, pend=pend.astype("float16"), alt=alt)
        print(f"    DEM: pendiente mediana {np.nanmedian(pend):.1f} grados")
    p = np.load(f, allow_pickle=False)
    return p["pend"].astype("float32"), p["alt"]


def comprobar_bbox(carpeta, bbox):
    """La caché va por nombre de zona: si otra zona con el mismo nombre ya dejó capas de otro recuadro,
    se detiene antes de mezclarlas (bbox.json se escribe la primera vez). Loreto, 31-oct-2026."""
    f = carpeta / "bbox.json"
    actual = [round(float(v)) for v in (bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y)]
    if f.exists():
        previo = json.loads(f.read_text())
        if previo != actual:
            raise SystemExit(f"{carpeta.name}: la caché es de otro recuadro ({previo}, ahora {actual}); "
                             "cambie el nombre de la zona o borre la carpeta")
    elif not any(carpeta.glob("*.npy")):
        f.write_text(json.dumps(actual))


def capas(zona, bbox, desde, hasta, config, con_radar=True):
    """Descarga lo que falte y devuelve (fechas, rutas NDRE, meses, rutas VV). Las capas quedan en
    disco, una por archivo: el cálculo las lee por franjas y nunca carga el cubo entero."""
    carpeta = carpeta_cache(zona)
    carpeta.mkdir(parents=True, exist_ok=True)
    comprobar_bbox(carpeta, bbox)
    quincenas = pd.date_range(desde, hasta, freq=f"{PASO_DIAS}D")
    faltan = []
    def vale(f, fin_periodo):
        """Existe y no es un compuesto cortado en CORTE_CACHE que esta corrida necesita completo (M8)."""
        return f.exists() and not (fin_periodo > CORTE_CACHE and pd.Timestamp(hasta) > CORTE_CACHE)
    r_ndre = []
    for q in quincenas:
        f = carpeta / f"ndre_{q:%Y%m%d}.npy"
        if not vale(f, q + pd.Timedelta(days=PASO_DIAS - 1)):
            if SOLO_CACHE:
                faltan.append(f.name)
                r_ndre.append(f)
                continue
            fin = min(q + pd.Timedelta(days=PASO_DIAS - 1), pd.Timestamp(hasta))
            np.save(f, ndre_compuesto(bbox, f"{q:%Y-%m-%d}", f"{fin:%Y-%m-%d}", config))
            print(f"    NDRE {q:%Y-%m-%d}")
        r_ndre.append(f)
    meses = pd.period_range(pd.Timestamp(desde) - pd.DateOffset(months=2), hasta, freq="M")
    if con_radar and RADAR_HASTA:
        meses = meses[meses <= pd.Period(RADAR_HASTA, freq="M")]
    sufijo_r = f"_r{RADAR_RES}" if RADAR_RES and RADAR_RES != RES else ""
    r_vv = []
    for m in meses if con_radar else []:
        f = carpeta / f"vvp25_{m}{sufijo_r}.npy"
        if not vale(f, m.end_time):
            if SOLO_CACHE:
                faltan.append(f.name)
                r_vv.append(f)
                continue
            fin = min(m.end_time, pd.Timestamp(hasta))
            q, n = vv_p25_mensual(bbox, f"{m.start_time:%Y-%m-%d}", f"{fin:%Y-%m-%d}", config)
            np.save(f, q.astype("float32"))
            print(f"    VV   {m}  ({int(np.nanmedian(n))} pasadas)")
        r_vv.append(f)
    if faltan:
        raise SystemExit(f"SOLO_CACHE: a {zona} le faltan {len(faltan)} capas en {carpeta} (no se descarga nada): "
                         f"{', '.join(faltan[:8])}{' ...' if len(faltan) > 8 else ''}")
    return quincenas, r_ndre, meses, r_vv


def leer_capa(ruta, f0=None, f1=None):
    """Capa (o sus filas f0:f1) como float32 con NaN donde no hay dato. Lee tanto las capas nuevas en
    int16 (NDRE x 10,000) como las anteriores en float32, para no tener que rebajar las cachés."""
    a = np.load(ruta, mmap_mode="r")
    a = a if f0 is None else a[f0:f1]
    if a.dtype == np.int16:
        out = a.astype("float32") / ESCALA_INT16
        out[a == NODATA_INT16] = np.nan
        return out
    return a.astype("float32")


def franja(rutas, f0, f1):
    """Cubo (t, filas, ancho) de las filas f0:f1, leyendo cada capa mapeada en memoria."""
    return np.stack([leer_capa(r, f0, f1) for r in rutas])


def largo_hueco(plano):
    """Para cada celda sin dato de un plano (t, n), el largo del hueco de NaN consecutivos al que pertenece (0 si hay dato)."""
    nan = ~np.isfinite(plano)
    t = plano.shape[0]
    ade = np.zeros(plano.shape, "int32")          # NaN consecutivos que terminan en el paso (contando hacia adelante)
    atr = np.zeros(plano.shape, "int32")          # ... que empiezan en el paso (contando hacia atrás)
    for i in range(t):
        ade[i] = np.where(nan[i], (ade[i - 1] if i else 0) + 1, 0)
    for i in range(t - 1, -1, -1):
        atr[i] = np.where(nan[i], (atr[i + 1] if i < t - 1 else 0) + 1, 0)
    return np.where(nan, ade + atr - 1, 0)


def interpolar(cubo, limite=2):
    """Rellena huecos de nube por interpolación lineal en el tiempo, solo si el hueco tiene `limite` pasos o menos.
    pandas.interpolate(limit=n) rellena los n PRIMEROS pasos de cualquier hueco, también de uno largo: eso creaba un
    cruce del umbral dentro de la nube y fechaba la emergencia antes de la primera imagen limpia (auditoría del
    22-nov-2026, hallazgo M1). Con INTERP_HUECOS_LARGOS = True se vuelve al comportamiento anterior."""
    t, alto, ancho = cubo.shape
    plano = cubo.reshape(t, -1).astype("float32")
    # Por bloques de columnas: con un distrito entero (casi dos millones de píxeles) no cabe de una vez
    for c0 in range(0, plano.shape[1], 200_000):
        orig = plano[:, c0:c0 + 200_000]
        lleno = pd.DataFrame(orig).interpolate(limit=limite, limit_area="inside").to_numpy()
        if not INTERP_HUECOS_LARGOS:
            lleno[largo_hueco(orig) > limite] = np.nan
        plano[:, c0:c0 + 200_000] = lleno
    return plano.reshape(t, alto, ancho)


def campanas_pixel(ndre, desplazamiento=0, suelo_max=None, con_piso=False):
    """Campañas de cada píxel de un cubo (t, filas, ancho), en forma compacta.

    Devuelve (completas, en_curso): dos pares de vectores (índice plano del píxel, paso de emergencia). Con
    `con_piso` (y `suelo_max` dado) no filtra por el suelo y devuelve en cada par un tercer vector con el piso
    de NDRE previo a la emergencia, para que quien llama filtre (sirve para conocer también los ciclos que no
    cumplen el suelo, p. ej. el ciclo seco que valida a un píxel de sierra con --sierra_seca).
    El índice plano es global si se da el `desplazamiento` de la franja. Con `suelo_max`, solo cuentan las
    campañas cuyo NDRE mínimo en los cinco pasos previos a la emergencia (el suelo: inundado, desnudo o
    recién preparado) quedó por debajo de ese valor; el bosque seco y otros cultivos no bajan tanto. Guardar solo los píxeles con
    campaña, y no una copia del estado en cada paso, es lo que permite procesar ocho años de un distrito.

    Los cruces del umbral se buscan entre observaciones VÁLIDAS consecutivas, no entre pasos
    consecutivos: si una quincena quedó nublada (y la interpolación no la rellenó), el cruce se
    detecta igual en la siguiente observación. Exigir dos pasos seguidos con dato hacía que los
    semestres más nublados perdieran campañas enteras.
    """
    t, alto, ancho = ndre.shape
    abierta = np.zeros((alto, ancho), bool)
    inicio = np.full((alto, ancho), -1, dtype="int32")
    pico = np.zeros((alto, ancho), dtype="float32")
    piso = np.full((alto, ancho), np.nan, dtype="float32")
    visto = np.isfinite(ndre[0])                      # ya hubo alguna observación válida
    arriba_prev = np.where(visto, ndre[0] >= UMBRAL, False)
    idx, ini, pisos = [], [], []
    for i in range(1, t):
        ok = np.isfinite(ndre[i])
        arriba = ok & (ndre[i] >= UMBRAL)
        sube = ok & visto & arriba & ~arriba_prev & ~abierta
        inicio[sube], pico[sube], abierta[sube] = i, 0.0, True
        if suelo_max is not None and sube.any():
            with np.errstate(all="ignore"):
                ventana = ndre[max(0, i - 4):i + 1][:, sube]
                piso[sube] = np.where(np.isfinite(ventana).any(axis=0), np.nanmin(np.where(np.isfinite(ventana), ventana, np.inf), axis=0), np.nan)
        pico = np.where(abierta & ok, np.maximum(pico, ndre[i]), pico)
        baja = ok & ~arriba & arriba_prev & abierta
        if baja.any():
            dur = (i - inicio) * PASO_DIAS
            valida = baja & (pico >= MIN_PICO) & (dur >= DURACION[0]) & (dur <= DURACION[1])
            if suelo_max is not None and not con_piso:
                valida &= piso < suelo_max
            valida = np.flatnonzero(valida)
            idx.append(valida + desplazamiento)
            ini.append(inicio.ravel()[valida])
            pisos.append(piso.ravel()[valida])
            abierta[baja] = False
        arriba_prev = np.where(ok, arriba, arriba_prev)
        visto |= ok
    # Campañas en curso: emergieron hace 165 días o menos y siguen sobre el umbral. Desde el 22-nov-2026 (A3) además
    # tienen que haber llegado al pico mínimo, salvo con --en_curso todas (un reverdecimiento de pasto que apenas cruza
    # 0.30 no es una campaña).
    curso = abierta & ((t - 1 - inicio) * PASO_DIAS <= DURACION[1])
    if EN_CURSO != "todas":
        curso &= pico >= MIN_PICO
    if suelo_max is not None and not con_piso:
        curso &= piso < suelo_max
    curso = np.flatnonzero(curso)
    vacio = np.zeros(0, dtype="int64")
    completas = (np.concatenate(idx) if idx else vacio, np.concatenate(ini) if ini else vacio.astype("int32"))
    en_curso = (curso + desplazamiento, inicio.ravel()[curso])
    if con_piso:
        completas += (np.concatenate(pisos) if pisos else vacio.astype("float32"),)
        en_curso += (piso.ravel()[curso],)
    return completas, en_curso


def predios_en_rejilla(ruta, bbox, forma):
    """{parcela_id: máscara de píxeles} para los predios que CONTIENEN su coordenada."""
    alto, ancho = forma
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{bbox.crs.epsg}", always_xy=True)
    xs = bbox.min_x + (np.arange(ancho) + 0.5) * RES
    ys = bbox.max_y - (np.arange(alto) + 0.5) * RES
    out = {}
    for ft in json.loads(Path(ruta).read_text(encoding="utf-8"))["features"]:
        pr = ft["properties"]
        if pr.get("relacion") != "contiene":
            continue
        g = shp_transform(tr.transform, shape(ft["geometry"]))
        x0, y0, x1, y1 = g.bounds
        cols = np.where((xs >= x0) & (xs <= x1))[0]
        filas = np.where((ys >= y0) & (ys <= y1))[0]
        m = np.zeros(forma, bool)
        for r in filas:
            for c in cols:
                m[r, c] = g.contains(Point(xs[c], ys[r]))
        if m.any():
            out[str(pr["parcela_id"])] = m
    return out


def es_distrito(iddist, codigos):
    """Un código de seis dígitos es un distrito; uno más corto es un prefijo (2 = departamento, 4 = provincia)."""
    return any(iddist == c if len(c) == 6 else iddist.startswith(c) for c in codigos)


def distritos_geojson():
    ruta = RAIZ / DISTRITOS_GEOJSON
    if not ruta.exists():                    # límites distritales del INEI, de un repositorio público
        import urllib.request
        ruta.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DISTRITOS_URL, ruta)
    return json.loads(ruta.read_text(encoding="utf-8"))


def mascara_distritos(codigos, bbox, forma):
    """Ráster de distritos: en cada píxel, 1 + posición del distrito en la lista `codigos_vistos` si su
    centro cae dentro de alguno (códigos INEI de seis dígitos o prefijos), 0 fuera. Devuelve
    (ráster int32, lista de códigos de seis dígitos en el orden de los índices)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{bbox.crs.epsg}", always_xy=True)
    fts = [f for f in distritos_geojson()["features"] if f.get("geometry") and es_distrito(f["properties"]["IDDIST"], codigos)]
    vistos = [f["properties"]["IDDIST"] for f in fts]
    shapes = [(shp_transform(tr.transform, shape(f["geometry"])), k + 1) for k, f in enumerate(fts)]
    ras = rasterize(shapes, out_shape=forma, transform=from_origin(bbox.min_x, bbox.max_y, RES, RES),
                    fill=0, dtype="int32", all_touched=False)
    return ras, vistos


def mascara_recuadros(recuadros, bbox, forma):
    """True en los píxeles de la rejilla de la zona cuyo centro cae dentro de alguno de los recuadros (grados: lista de
    (oeste, sur, este, norte)); los recuadros se proyectan a la UTM de la zona como polígonos de cuatro esquinas."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import Polygon
    if not recuadros:
        return np.zeros(forma, bool)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{bbox.crs.epsg}", always_xy=True)
    polis = []
    for o, s, e, n in recuadros:
        xs, ys = tr.transform([o, e, e, o], [s, s, n, n])
        polis.append((Polygon(zip(xs, ys)), 1))
    return rasterize(polis, out_shape=forma, transform=from_origin(bbox.min_x, bbox.max_y, RES, RES),
                     fill=0, dtype="uint8", all_touched=False).astype(bool)


def leer_excluir(texto):
    """Columna `excluir` de un CSV de teselas: recuadros 'oeste sur este norte' separados por ';'."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)) or not str(texto).strip():
        return []
    return [tuple(float(v) for v in parte.split()) for parte in str(texto).split(";") if parte.strip()]


def siembra_oficial_mensual(codigos):
    """Siembra de arroz (ha) por distrito y mes, de la base distrital del MIDAGRI ya extraída
    (extraer_dinamica_midagri.py), con el semestre calendario. Vacío si la base no está."""
    ruta = RAIZ / MIDAGRI_CSV
    if not ruta.exists():
        return pd.DataFrame(columns=["cod_dist", "semestre", "SIEMBRAS (ha)"])
    d = pd.read_csv(ruta, dtype={"cod_dist": str}, usecols=["cod_dist", "ANHO", "MES", "SIEMBRAS (ha)"], low_memory=False)
    d = d[[es_distrito(c, codigos) for c in d.cod_dist]].copy()
    d["semestre"] = d.ANHO.astype(str) + "-" + np.where(d.MES >= 7, "2", "1")
    return d


def siembra_oficial_semestral(codigos):
    """Siembra oficial (ha) por semestre, sumada sobre los distritos."""
    d = siembra_oficial_mensual(codigos)
    return d.groupby("semestre")["SIEMBRAS (ha)"].sum() if len(d) else pd.Series(dtype=float)


def siembra_oficial_semestral_distrito(codigos):
    """Siembra oficial (ha) por distrito y semestre: columnas cod_dist, semestre, siembra_oficial_ha."""
    d = siembra_oficial_mensual(codigos)
    if not len(d):
        return pd.DataFrame(columns=["cod_dist", "semestre", "siembra_oficial_ha"])
    return d.groupby(["cod_dist", "semestre"], as_index=False)["SIEMBRAS (ha)"].sum().rename(columns={"SIEMBRAS (ha)": "siembra_oficial_ha"})


def etiqueta_quincena(f):
    """Los pasos son de 15 días corridos desde --desde, no quincenas de calendario."""
    return f"{f.day} {MESES[f.month - 1]} {f.year % 100:02d}"


def meses_previos_requeridos(mascara):
    """Meses de serie antes del semestre que exige la regla (MESES_PREVIOS); con --sierra_seca el ciclo seco que valida
    puede estar 12 meses antes, pero solo sobre ALT_COSTA: se exige lo de la máscara base (decisión anotada, 22-nov)."""
    m = MESES_PREVIOS.get(mascara, 12)
    if mascara == "doble":
        m = max(m, int(np.ceil(DOBLE_MESES)))
    return m


def marcar_reportable(t, desde, hasta, mascara):
    """Columnas meses_previos (de serie antes del inicio del semestre), desde, hasta y reportable: el semestre vale solo
    si la serie tiene los meses previos que exige la regla y sigue DIAS_DESPUES días tras su fin (hallazgo A1)."""
    if not len(t) or "semestre" not in t:
        return t
    t = t.copy()
    ini = pd.to_datetime(t.semestre.str[:4] + np.where(t.semestre.str[-1] == "2", "-07-01", "-01-01"))
    fin = ini + pd.DateOffset(months=6) - pd.Timedelta(days=1)
    t["meses_previos"] = ((ini - pd.Timestamp(desde)).dt.days / 30.44).round(1)
    t["desde"], t["hasta"] = str(pd.Timestamp(desde).date()), str(pd.Timestamp(hasta).date())
    t["reportable"] = (t.meses_previos >= meses_previos_requeridos(mascara)) & (fin + pd.Timedelta(days=DIAS_DESPUES) <= pd.Timestamp(hasta))
    return t


def mascara_doble(eventos, n_pix, meses_max=24):
    """Píxeles con al menos dos emergencias COMPLETAS separadas por `meses_max` meses o menos: en la selva
    alta, donde llueve todo el año y cualquier pasto o maíz dibuja un ciclo, el arroz es lo que dobla campaña.
    Las campañas en curso al cierre de la serie no cuentan como segunda emergencia: con una serie que termina
    al inicio de las lluvias, un pasto con un ciclo y un reverdecimiento reciente quedaba validado (San
    Martín 2025-26: 1.64 contra 1.17 con ciclos completos)."""
    idx = np.concatenate([i for i, _, en_curso in eventos if not en_curso])
    paso = np.concatenate([s for _, s, en_curso in eventos if not en_curso])
    orden = np.lexsort((paso, idx))
    idx, paso = idx[orden], paso[orden]
    mismo = idx[1:] == idx[:-1]
    cerca = (paso[1:] - paso[:-1]) * PASO_DIAS <= meses_max * 30.5
    out = np.zeros(n_pix, bool)
    out[idx[1:][mismo & cerca]] = True
    return out


def procesar(zona, desde, hasta, config, salida, con_radar=True, mascara=None, guardar_mascara=False):
    Z = ZONAS[zona]
    mascara = mascara or Z.get("mascara")
    if not mascara:          # antes caía en "seca" sin avisar (hallazgo M6)
        raise SystemExit(f"ERROR: {zona} no tiene máscara propia; dé --mascara ({', '.join(MASCARAS)})")
    etiqueta = mascara + (f"+pend{PENDIENTE_MAX:g}" if PENDIENTE_MAX is not None else "") \
        + (f"+seca>{ALT_COSTA:g}m" if SIERRA_SECA else "") + ("+agua" if AGUA_CONTEXTO else "") + (f"+d{DOBLE_MESES:g}" if mascara in ("doble", "doble_local") and DOBLE_MESES != 24 else "")   # en las tablas
    bbox = bbox_utm(*Z["bbox"])
    ancho, alto = bbox_to_dimensions(bbox, resolution=RES)
    print(f"\n{zona}: recuadro de {ancho * RES / 1000:.1f} x {alto * RES / 1000:.1f} km "
          f"({ancho * alto * RES * RES / 1e4:,.0f} ha) a {RES} m; máscara '{mascara}'")
    fechas, r_ndre, meses, r_vv = capas(zona, bbox, desde, hasta, config, con_radar)
    forma = (alto, ancho)
    if Z.get("distritos"):
        id_dist, cod_dist = mascara_distritos(Z["distritos"], bbox, forma)
    else:
        id_dist, cod_dist = np.ones(forma, "int32"), [None]
    if Z.get("excluir"):
        # Solape con teselas que ya cuentan esa área (23-nov-2026): los píxeles cuyo centro cae en alguno de esos recuadros
        # no se cuentan aquí, para no sumar dos veces la misma superficie (lanzadores/solapes_teselas.py)
        excl = mascara_recuadros(Z["excluir"], bbox, forma)
        id_dist = np.where(excl, 0, id_dist)
        print(f"    excluir: {excl.sum() * RES * RES / 1e4:,.0f} ha de solape con otras teselas no se cuentan aquí")
    dentro = id_dist > 0
    dentro_f, id_f = dentro.ravel(), id_dist.ravel()

    # Campañas por píxel, por franjas de filas (el cubo entero de un distrito y ocho años no cabe en memoria).
    # De paso se cuenta, por compuesto, qué parte de la zona tuvo dato: en la selva la temporada de lluvias
    # deja compuestos casi vacíos y las emergencias de esas semanas se fechan en la primera imagen limpia.
    comp, curso, completos_todos = [], [], []     # completos_todos: ciclos completos con o sin suelo (para --sierra_seca)
    validos = np.zeros(len(r_ndre))
    for f0 in range(0, alto, FILAS_FRANJA):
        cubo = franja(r_ndre, f0, f0 + FILAS_FRANJA)
        validos += np.isfinite(cubo[:, dentro[f0:f0 + FILAS_FRANJA]]).sum(axis=1)
        if mascara == "suelo" and SIERRA_SECA:
            (ci, cs, cp), (ei, es, ep) = campanas_pixel(interpolar(cubo), desplazamiento=f0 * ancho, suelo_max=SUELO_MAX, con_piso=True)
            completos_todos.append((ci, cs))
            c, e = (ci[cp < SUELO_MAX], cs[cp < SUELO_MAX]), (ei[ep < SUELO_MAX], es[ep < SUELO_MAX])
        else:
            c, e = campanas_pixel(interpolar(cubo), desplazamiento=f0 * ancho, suelo_max=SUELO_MAX if mascara == "suelo" else None)
        comp.append(c)
        curso.append(e)
    validos /= max(dentro.sum(), 1)
    ultimo_bueno = pd.Series(np.where(validos >= 0.5, np.arange(len(validos)), np.nan)).ffill().fillna(0).astype(int)
    hueco_previo = ((np.arange(len(validos)) - ultimo_bueno.to_numpy()) * PASO_DIAS)
    eventos = [(np.concatenate([c[0] for c in comp]), np.concatenate([c[1] for c in comp]), False),
               (np.concatenate([e[0] for e in curso]), np.concatenate([e[1] for e in curso]), True)]
    eventos = [(i[dentro_f[i]], s[dentro_f[i]], en_curso) for i, s, en_curso in eventos]

    # Radar (opcional): inundado por mes y agua permanente
    if r_vv:
        def capa_vv(r):
            v = np.nan_to_num(np.load(r, mmap_mode="r"), nan=0.0).astype("float32")
            if v.shape != forma:          # radar a menor resolución: se repite cada píxel y se ajusta al borde
                k = int(round(forma[0] / v.shape[0]))
                v = np.repeat(np.repeat(v, k, axis=0), k, axis=1)
                v = np.pad(v, ((0, max(0, alto - v.shape[0])), (0, max(0, ancho - v.shape[1]))))[:alto, :ancho]
            return v
        vv = np.stack([capa_vv(r) for r in r_vv]).reshape(len(r_vv), -1)
        inund = vv < UMBRAL_INUND_DB
        permanente = inund.mean(axis=0) >= 0.7
        if not AGUA_CONTEXTO:
            vv = None
    else:
        inund, permanente, vv = None, np.zeros(alto * ancho, bool), None

    ha = RES * RES / 1e4
    filas, mapa_ultima, mapa_curso = [], np.full(alto * ancho, -1), np.full(alto * ancho, -1)
    # Máscara que separa el arroz de otros ciclos verdes (la variable se sigue llamando `riego` porque
    # así nació en la costa; con --mascara puede ser otra):
    #   seca: en la costa norte el bosque seco y los pastos reverdecen con las lluvias de enero a abril
    #         y dibujan un ciclo de NDRE igual al de un cultivo anual; en estación seca (emergencia del
    #         16 de julio al 15 de enero) solo cicla lo que tiene riego. Un píxel es "de riego" si alguna
    #         vez tuvo un ciclo en estación seca, y solo esos cuentan, también en la campaña de lluvias.
    #   doble: dos ciclos en 24 meses o menos (selva alta, donde no hay estación seca que filtre).
    #   ninguna: todo ciclo cuenta.
    mes_paso = (fechas - pd.Timedelta(days=15)).month.to_numpy()          # mes (corrido 15 días) de cada paso
    seco_local = None
    if mascara == "seca_local":
        # Con series largas, "algún ciclo seco alguna vez" deja pasar el bosque seco que reverdece en años
        # lluviosos (El Niño costero 2023): el ciclo de lluvias solo cuenta si ese píxel tuvo un ciclo
        # completo de estación seca a 12 meses o menos (24 pasos de 15 días).
        T = len(fechas) + 100
        llaves = np.sort(np.concatenate([idx.astype("int64") * T + pasos for idx, pasos, en_curso in eventos
                                         if not en_curso for idx, pasos in [(idx[mes_paso[pasos] >= 7], pasos[mes_paso[pasos] >= 7])]]))
        def seco_local(sel, i):
            k = sel.astype("int64") * T + i
            return np.searchsorted(llaves, k + 25) - np.searchsorted(llaves, k - 24) > 0
        riego = np.ones(alto * ancho, bool)
    elif mascara == "seca":
        riego = np.zeros(alto * ancho, bool)
        # Solo ciclos COMPLETOS: una campaña en curso que arranca en octubre puede ser el bosque seco que
        # empieza a reverdecer, y validaría retroactivamente todos sus ciclos de lluvias (Tumbes, oct-2026)
        for idx, pasos, en_curso in eventos:
            if not en_curso:
                riego[idx[mes_paso[pasos] >= 7]] = True
    elif mascara == "doble":
        riego = mascara_doble(eventos, alto * ancho, meses_max=DOBLE_MESES)
    elif mascara == "doble_local":
        # Como "doble", pero por ciclo y no por píxel: un ciclo cuenta solo si ESE píxel tiene otro ciclo completo
        # a --doble_meses meses o menos de él. La máscara por píxel depende del largo de la serie (con 28 meses
        # un pasto con un reverdecimiento al año ya tiene "dos ciclos a 24 meses o menos" y todos sus ciclos
        # cuentan); esta no: cada ciclo se valida con su vecino en el tiempo.
        T = len(fechas) + 100
        ventana = int(np.floor(DOBLE_MESES * 30.5 / PASO_DIAS))   # el mismo límite que mascara_doble (antes round: un paso más, M11)
        llaves = np.sort(np.concatenate([idx.astype("int64") * T + pasos for idx, pasos, en_curso in eventos if not en_curso]))
        def seco_local(sel, i):
            k = sel.astype("int64") * T + i
            otros = np.searchsorted(llaves, k + ventana + 1) - np.searchsorted(llaves, k - ventana)
            propio = np.searchsorted(llaves, k + 1) - np.searchsorted(llaves, k)      # 1 si el ciclo es completo
            return otros - propio > 0            # algún OTRO ciclo completo a `ventana` pasos o menos
        riego = np.ones(alto * ancho, bool)
    elif mascara == "barrial":
        if inund is None:
            sys.exit("ERROR: la máscara barrial necesita el radar (quitar --sin_radar)")
        riego = np.ones(alto * ancho, bool)
        meses_radar = list(meses)
        sin_radar_paso = set()
        def seco_local(sel, i):       # inundado en la creciente previa a la emergencia (y no agua permanente)
            m = (fechas[i] - pd.Timedelta(days=15)).to_period("M")
            m_idx = [j for j, mm in enumerate(meses_radar) if BARRIAL_ANTES[0] <= (m - mm).n <= BARRIAL_ANTES[1]]
            if len(m_idx) < min(3, BARRIAL_ANTES[1] - BARRIAL_ANTES[0] + 1):   # la serie de radar no cubre la creciente previa: ese paso no cuenta
                sin_radar_paso.add(i)
                return np.zeros(len(sel), bool)
            return inund[m_idx][:, sel].any(axis=0) & ~permanente[sel]
    elif mascara == "suelo":
        riego = np.ones(alto * ancho, bool)       # el filtro ya se aplicó al detectar las campañas
    else:
        riego = np.ones(alto * ancho, bool)
    if PENDIENTE_MAX is not None:
        # Pendiente del DEM: en la costa el arroz es plano y el bosque seco que pasa la máscara de suelo
        # (suelo desnudo en seca) está en ladera. Por encima de ALT_COSTA no se aplica: el arroz de sierra
        # (Ayabaca, Morropón) también está en pendiente.
        pend, alt = pendiente_zona(zona, bbox, forma)
        riego &= (pend.ravel() < PENDIENTE_MAX) | (alt.ravel() >= ALT_COSTA)
    if SIERRA_SECA:
        # Sobre ALT_COSTA la pendiente no separa (el arroz de sierra también está en ladera) y la ladera reverdece con
        # las lluvias: allí un ciclo cuenta solo si ESE píxel tuvo un ciclo completo de estación seca (emergencia de
        # julio a diciembre) a 12 meses o menos, antes o después; el propio ciclo vale si es de estación seca. El ciclo
        # seco que valida no necesita cumplir el suelo (igual que "costa pend<5 / sierra seca_local" del diagnóstico).
        # Verificado en imagen (ronda 18): quita ladera de lluvias y bosque de altura, no quita arroz; en la sierra de
        # Piura conserva bosque nublado, así que esos distritos se leen aparte.
        pend, alt = pendiente_zona(zona, bbox, forma)
        sobre = alt.ravel() >= ALT_COSTA
        T = len(fechas) + 100
        fuente = completos_todos or [(idx, pasos) for idx, pasos, en_curso in eventos if not en_curso]
        llaves_secas = np.sort(np.concatenate([idx[mes_paso[pasos] >= 7].astype("int64") * T + pasos[mes_paso[pasos] >= 7]
                                               for idx, pasos in fuente]))
        previo = seco_local
        def seco_local(sel, i, previo=previo):
            k = sel.astype("int64") * T + i
            ok = ~sobre[sel] | (np.searchsorted(llaves_secas, k + 25) - np.searchsorted(llaves_secas, k - 24) > 0)
            return ok & previo(sel, i) if previo is not None else ok
        print(f"    sierra_seca: {sobre.sum() * RES * RES / 1e4:,.0f} ha sobre {ALT_COSTA:g} m exigen ciclo seco propio")
    # Contexto de agua (--agua_contexto): por semestre, fracción del vecindario (entre los píxeles de la máscara con
    # ciclo en el semestre) que tuvo lámina bajo el umbral en los meses del semestre y los dos anteriores
    sem_paso = [f"{(f - pd.Timedelta(days=15)).year}-{2 if (f - pd.Timedelta(days=15)).month >= 7 else 1}" for f in fechas]
    contexto = {}
    if AGUA_CONTEXTO and vv is not None:
        from scipy.ndimage import uniform_filter
        db, metros, fraccion = AGUA_CONTEXTO
        tam = max(3, int(round(metros / RES)) | 1)
        for sem in sorted(set(sem_paso)):
            pasos_sem = [i for i, s_ in enumerate(sem_paso) if s_ == sem]
            a = np.zeros(alto * ancho, bool)
            for idx, pasos, _ in eventos:
                a[idx[np.isin(pasos, pasos_sem)]] = True
            a &= riego
            m0 = (fechas[pasos_sem[0]] - pd.Timedelta(days=15)).to_period("M") - 2
            m1 = (fechas[pasos_sem[-1]] - pd.Timedelta(days=15)).to_period("M")
            m_idx = [j for j, m in enumerate(meses) if m0 <= m <= m1]
            n_ventana = (m1 - m0).n + 1
            if len(m_idx) < 0.5 * n_ventana or not a.any():     # p. ej. el semestre en curso con --radar_hasta
                contexto[sem] = np.ones(alto * ancho, bool)
                print(f"    agua_contexto {sem}: radar en {len(m_idx)} de {n_ventana} meses, no se aplica")
                continue
            agua = a & (vv[m_idx].min(axis=0) < db)
            a2, w2 = a.reshape(forma).astype("float32"), agua.reshape(forma).astype("float32")
            frac = uniform_filter(w2, size=tam, mode="constant") / np.maximum(uniform_filter(a2, size=tam, mode="constant"), 1e-6)
            contexto[sem] = (frac >= fraccion).ravel()
            ha_ = RES * RES / 1e4
            print(f"    agua_contexto {sem}: {a.sum() * ha_:,.0f} ha de máscara, {agua.sum() * ha_:,.0f} con lámina < {db:g} dB, "
                  f"quedan {(a & contexto[sem]).sum() * ha_:,.0f} ha")
        vv = None
    if mascara == "barrial":
        print(f"    barrial: agua permanente {permanente.sum() * RES * RES / 1e4:,.0f} ha; inundado alguna vez "
              f"{inund.any(axis=0).sum() * RES * RES / 1e4:,.0f} ha; radar de {meses[0]} a {meses[-1]}")
    arroz_alguna = np.zeros(alto * ancho, bool)
    # Por semestre de emergencia (corrido 15 días, como en el contraste con MIDAGRI): qué píxeles
    # tuvieron ciclo de NDRE y cuáles además inundación. Sirve para medir el acierto campaña a campaña.
    por_sem = {}
    filas_dist = []          # hectáreas por distrito y paso, para el contraste distrito a distrito
    for idx, pasos, en_curso in eventos:
        for i in np.unique(pasos):
            sel = idx[pasos == i]
            sel_r = sel[riego[sel] & (seco_local(sel, i) if seco_local is not None else True)]
            if contexto:
                sel_r = sel_r[contexto[sem_paso[i]][sel_r]]
            f0 = fechas[i]
            if inund is not None:     # ¿inundado en el mes de la emergencia o en los dos anteriores? Mes corrido 15 días,
                m_emerg = (f0 - pd.Timedelta(days=15)).to_period("M")    # como el barrial y el semestre (M12)
                m_idx = [j for j, m in enumerate(meses) if 0 <= (m_emerg - m).n <= 2]
                con_agua = sel[inund[m_idx][:, sel].any(axis=0) & ~permanente[sel]] if m_idx else sel[:0]
            else:
                con_agua = sel[:0]
            if cod_dist[0] is not None and (len(sel_r) or len(con_agua)):
                cuenta = np.bincount(id_f[sel_r], minlength=len(cod_dist) + 1)[1:]
                # inundación por distrito: todo ciclo con agua (sin máscara) y ciclo con máscara y agua
                c_agua = np.bincount(id_f[con_agua], minlength=len(cod_dist) + 1)[1:]
                c_arroz_agua = np.bincount(id_f[sel_r[np.isin(sel_r, con_agua)]], minlength=len(cod_dist) + 1)[1:]
                filas_dist += [{"zona": zona, "emergencia": f0.date(), "estado": "en curso" if en_curso else "completa",
                                "cod_dist": c, "ha_arroz": round(n * ha, 1),
                                "ha_agua": round(na * ha, 1) if inund is not None else np.nan,
                                "ha_arroz_agua": round(nr * ha, 1) if inund is not None else np.nan}
                               for c, n, na, nr in zip(cod_dist, cuenta, c_agua, c_arroz_agua) if n or na]
            filas.append({"zona": zona, "emergencia": f0.date(), "estado": "en curso" if en_curso else "completa",
                          "ha_ciclo_ndre": round(len(sel) * ha, 1), "ha_ciclo_riego": round(len(sel_r) * ha, 1),
                          "ha_ciclo_e_inundacion": round(len(con_agua) * ha, 1) if inund is not None else np.nan,
                          "pct_valido_compuesto": round(100 * validos[i]), "hueco_previo_d": int(hueco_previo[i])})
            (mapa_curso if en_curso else mapa_ultima)[sel_r] = i
            arroz_alguna[sel_r] = True
            f_sem = f0 - pd.Timedelta(days=15)
            sem = f"{f_sem.year}-{2 if f_sem.month >= 7 else 1}"
            a, b = por_sem.setdefault(sem, (np.zeros(alto * ancho, bool), np.zeros(alto * ancho, bool)))
            if not (en_curso and EN_CURSO == "aparte"):
                a[sel_r] = True
            b[con_agua] = True
    if mascara == "barrial" and sin_radar_paso:
        print(f"    barrial: {len(sin_radar_paso)} pasos de emergencia sin radar en su creciente previa "
              f"({fechas[min(sin_radar_paso)]:%Y-%m-%d} a {fechas[max(sin_radar_paso)]:%Y-%m-%d}): no cuentan")
    # Hectáreas por píxel DISTINTO en el semestre: un píxel con dos emergencias en el mismo semestre
    # (un ciclo corto espurio seguido del verdadero, o una resiembra) entra dos veces en la suma de
    # quincenas (ha_arroz) y una sola vez aquí (ha_arroz_pix). En Piura 2026-1 la diferencia fue ~8%.
    ha_pix = {sem: round(float(a.sum()) * ha, 1) for sem, (a, b) in por_sem.items()}
    pix_dist = pd.DataFrame(columns=["cod_dist", "semestre", "ha_arroz_pix"])
    if cod_dist[0] is not None and por_sem:
        filas_pix = [{"cod_dist": c, "semestre": sem, "ha_arroz_pix": round(n * ha, 1)}
                     for sem, (a, b) in por_sem.items()
                     for c, n in zip(cod_dist, np.bincount(id_f[a], minlength=len(cod_dist) + 1)[1:]) if n]
        if filas_pix:                                  # vacío si lo poco que queda cae fuera de los distritos
            pix_dist = pd.DataFrame(filas_pix)
    mapa_ultima, mapa_curso, permanente = mapa_ultima.reshape(forma), mapa_curso.reshape(forma), permanente.reshape(forma)
    arroz_alguna = arroz_alguna.reshape(forma)
    por_sem = {s: (a.reshape(forma), b.reshape(forma)) for s, (a, b) in por_sem.items()}
    if not filas:                                      # recuadro sin ningún ciclo de arroz (p. ej. Tambo alto, 2-nov-2026)
        print(f"    {zona}: ningún píxel con ciclo de arroz en la máscara; cuadros vacíos")
    por_quincena = (pd.DataFrame(filas, columns=["zona", "emergencia", "estado", "ha_ciclo_ndre", "ha_ciclo_riego",
                                                 "ha_ciclo_e_inundacion", "pct_valido_compuesto", "hueco_previo_d"])
                    .groupby(["zona", "emergencia", "estado"], as_index=False)
                    .agg({"ha_ciclo_ndre": "sum", "ha_ciclo_riego": "sum", "ha_ciclo_e_inundacion": "sum",
                          "pct_valido_compuesto": "first", "hueco_previo_d": "first"}))
    por_quincena["mascara"] = etiqueta

    # Por semestre calendario de la emergencia (corrida 15 días hacia la siembra), con la siembra oficial
    # del MIDAGRI al lado cuando la zona son distritos: es la unidad del contraste, y la única que
    # sobrevive en zonas de siembra continua o con huecos largos de nube.
    pq = por_quincena.copy()
    f_sem = pd.to_datetime(pq.emergencia) - pd.Timedelta(days=15)
    pq["semestre"] = f_sem.dt.year.astype(str) + "-" + np.where(f_sem.dt.month >= 7, "2", "1")
    cuenta_q = pq.estado.ne("en curso") | (EN_CURSO != "aparte")      # con --en_curso aparte, las en curso no suman
    pq["ha_arroz_q"] = pq.ha_ciclo_riego.where(cuenta_q, 0.0)
    por_semestre = pq.groupby("semestre").agg(ha_arroz=("ha_arroz_q", "sum"), ha_ciclo_ndre=("ha_ciclo_ndre", "sum"),
                                              ha_en_curso=("ha_ciclo_riego", lambda s: s[pq.loc[s.index, "estado"] == "en curso"].sum()),
                                              ha_agua=("ha_ciclo_e_inundacion", lambda s: s.sum(min_count=1)))
    # Cobertura de datos del semestre, contada sobre TODOS los compuestos (no solo los que tuvieron emergencias)
    f_paso = fechas - pd.Timedelta(days=15)
    pasos = pd.DataFrame({"semestre": f_paso.year.astype(str) + "-" + np.where(f_paso.month >= 7, "2", "1"), "valido": validos})
    cob = pasos.groupby("semestre").agg(compuestos=("valido", "size"), compuestos_vacios=("valido", lambda s: int((s < 0.2).sum())),
                                        pct_valido_medio=("valido", lambda s: round(100 * s.mean())))
    por_semestre.insert(1, "ha_arroz_pix", pd.Series(ha_pix).reindex(por_semestre.index))
    por_semestre = por_semestre.join(cob, how="left")
    if Z.get("distritos"):
        por_semestre["siembra_oficial_ha"] = siembra_oficial_semestral(Z["distritos"]).reindex(por_semestre.index)
        por_semestre["razon"] = (por_semestre.ha_arroz / por_semestre.siembra_oficial_ha).round(2)
        por_semestre["razon_pix"] = (por_semestre.ha_arroz_pix / por_semestre.siembra_oficial_ha).round(2)
    por_semestre = por_semestre.reset_index().assign(zona=zona, mascara=etiqueta)
    por_semestre = marcar_reportable(por_semestre, desde, hasta, mascara)

    # Lo mismo distrito por distrito (solo si la zona son distritos)
    por_distrito = pd.DataFrame(filas_dist)
    if len(por_distrito):
        f_sem = pd.to_datetime(por_distrito.emergencia) - pd.Timedelta(days=15)
        por_distrito["semestre"] = f_sem.dt.year.astype(str) + "-" + np.where(f_sem.dt.month >= 7, "2", "1")
        por_distrito["ha_arroz_q"] = por_distrito.ha_arroz.where(por_distrito.estado.ne("en curso") | (EN_CURSO != "aparte"), 0.0)
        por_distrito = por_distrito.groupby(["cod_dist", "semestre"], as_index=False).agg(
            ha_arroz=("ha_arroz_q", "sum"),
            ha_en_curso=("ha_arroz", lambda s: s[por_distrito.loc[s.index, "estado"] == "en curso"].sum()),
            ha_agua=("ha_agua", lambda s: s.sum(min_count=1)), ha_arroz_agua=("ha_arroz_agua", lambda s: s.sum(min_count=1)))
        ha_dist = pd.Series(np.bincount(id_f, minlength=len(cod_dist) + 1)[1:] * ha, index=cod_dist)
        por_distrito["ha_distrito_en_recuadro"] = por_distrito.cod_dist.map(ha_dist).round()
        por_distrito = por_distrito.merge(pix_dist, how="left", on=["cod_dist", "semestre"])
        por_distrito = por_distrito.merge(siembra_oficial_semestral_distrito(cod_dist), how="left", on=["cod_dist", "semestre"])
        por_distrito["razon"] = (por_distrito.ha_arroz / por_distrito.siembra_oficial_ha).round(2)
        por_distrito["razon_pix"] = (por_distrito.ha_arroz_pix / por_distrito.siembra_oficial_ha).round(2)
        por_distrito = marcar_reportable(por_distrito.assign(zona=zona, mascara=etiqueta), desde, hasta, mascara)

    if inund is not None:    # por semestre: píxeles con ciclo y máscara, y píxeles con ciclo e inundación (para verificar celdas)
        sems = sorted(por_sem)
        np.savez_compressed(salida / f"inundacion_{zona}.npz", semestres=np.array(sems, dtype="U6"),
                            arroz=np.stack([por_sem[s][0] for s in sems]), agua=np.stack([por_sem[s][1] for s in sems]),
                            permanente=permanente, bbox=np.array([bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y]),
                            epsg=bbox.crs.epsg, res=RES)
    if guardar_mascara:      # dónde hubo arroz alguna vez: sirve para elegir las teselas de una corrida fina
        np.savez_compressed(salida / f"mascara_arroz_{zona}_{RES}m.npz", arroz=(arroz_alguna & dentro), dentro=dentro,
                            bbox=np.array([bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y]), epsg=bbox.crs.epsg,
                            res=RES, desde=str(desde), hasta=str(hasta))

    # Validación con los predios conocidos
    val = []
    # Los predios visitados son la validación del proyecto; una zona nueva puede no tenerlos
    hay_predios = bool(Z.get("predios")) and (RAIZ / Z["predios"]).exists()
    predios = predios_en_rejilla(RAIZ / Z["predios"], bbox, forma) if hay_predios else {}
    cultivo = {}
    if Z.get("parcelas") and (RAIZ / Z["parcelas"]).exists():
        cultivo = pd.read_csv(RAIZ / Z["parcelas"], encoding="utf-8-sig").set_index("id").cultivo.to_dict()
    for pid, m in predios.items():
        base = {"zona": zona, "parcela_id": pid, "cultivo_declarado": cultivo.get(pid, "arroz" if "0422" in pid else "café"),
                "pixeles": int(m.sum())}
        val.append({**base, "semestre": "alguna campaña", "pct_clasificado_arroz": round(100 * float(arroz_alguna[m].mean())),
                    "pct_con_inundacion_radar": np.nan})
        for sem, (a, b) in sorted(por_sem.items()):
            val.append({**base, "semestre": sem, "pct_clasificado_arroz": round(100 * float(a[m].mean())),
                        "pct_con_inundacion_radar": round(100 * float(b[m].mean()))})

    figura(zona, Z["titulo"], bbox, fechas, mapa_ultima, mapa_curso, permanente & dentro, por_quincena, predios, cultivo,
           salida / f"superficie_{zona}.png", mascara)
    return por_quincena, por_semestre, por_distrito, pd.DataFrame(val), dentro.sum() * ha


TEXTO_MASCARA = {"suelo": "con suelo previo despejado (NDRE mínimo antes de emerger bajo el umbral)",
                 "seca": "en tierra bajo riego (con algún ciclo en estación seca)",
                 "seca_local": "en píxeles con un ciclo de estación seca a menos de 12 meses",
                 "doble": "en píxeles con dos ciclos en 24 meses o menos",
                 "barrial": "en píxeles que el radar vio bajo agua en la creciente previa (barrial)",
                 "doble_local": "ciclos con otro ciclo completo del mismo píxel a pocos meses (doble campaña, por ciclo)",
                 "ninguna": "sin máscara adicional"}
LEYENDA_MASCARA = {"suelo": "ciclo de NDRE sin suelo previo despejado",
                   "seca": "ciclo de NDRE fuera de la tierra bajo riego",
                   "seca_local": "ciclo de NDRE sin ciclo seco a menos de 12 meses",
                   "doble": "ciclo de NDRE en píxeles sin doble campaña",
                   "doble_local": "ciclo de NDRE sin otro ciclo cercano en el píxel",
                   "barrial": "ciclo de NDRE sin agua en la creciente previa",
                   "ninguna": "ciclo de NDRE"}


def figura(zona, titulo, bbox, fechas, mapa_ultima, mapa_curso, permanente, tabla, predios, cultivo, ruta, mascara="seca"):
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], hspace=0.28, wspace=0.30)
    ext = [bbox.min_x, bbox.max_x, bbox.min_y, bbox.max_y]
    fondo = ListedColormap(["#F1F1EC", "#9AA5B1"])
    # Barra de escala: 1 km en un recuadro de lotes, 10 km en un valle, 50 km en un departamento
    km = 1 if bbox.max_x - bbox.min_x < 60_000 else 10 if bbox.max_x - bbox.min_x < 250_000 else 50
    paso_x = max(1, len(tabla.emergencia.unique()) // 45)      # con ocho años no caben todas las etiquetas
    for col, (mapa, nombre) in enumerate([(mapa_ultima, "Última campaña completa de cada píxel: cuándo emergió"),
                                          (mapa_curso, "Campaña en curso: cuándo emergió")]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(permanente.astype(int), cmap=fondo, vmin=0, vmax=1, extent=ext, interpolation="nearest")
        if (mapa >= 0).any():
            # La escala de color cubre solo las fechas presentes en este panel (p2 a p98)
            lo, hi = np.percentile(mapa[mapa >= 0], [2, 98]).astype(int)
            hi = min(max(hi, lo + 1), len(fechas) - 1)   # si todo emergió en la última quincena, lo + 1 se salía del índice
            lo = max(min(lo, hi - 1), 0)
            im = ax.imshow(np.ma.masked_less(mapa, 0), cmap="viridis", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015, ticks=[lo, (lo + hi) // 2, hi])
            cb.ax.set_yticklabels([etiqueta_quincena(fechas[k]) for k in (lo, (lo + hi) // 2, hi)], fontsize=9.6)
            cb.outline.set_visible(False)
        ax.set_title(nombre, fontsize=12, color=TINTA, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        # Barra de escala con halo blanco: el rótulo cae sobre el mapa, que puede ser oscuro
        m0 = 300 * km
        ax.plot([ext[0] + m0, ext[0] + m0 + 1000 * km], [ext[2] + m0] * 2, color=TINTA, lw=3,
                path_effects=[pe.withStroke(linewidth=6, foreground="white")])
        ax.text(ext[0] + m0 + 500 * km, ext[2] + m0 + 220 * km, f"{km} km", ha="center", va="bottom", fontsize=9.6, color=TINTA,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax = fig.add_subplot(gs[1, :])
    piv = tabla.pivot_table(index="emergencia", columns="estado", values="ha_ciclo_riego", aggfunc="sum").fillna(0)
    solo = tabla.groupby("emergencia").ha_ciclo_ndre.sum()
    x = np.arange(len(piv))
    ax.bar(x, solo.reindex(piv.index), color="#D9DEE3", width=0.8, label=LEYENDA_MASCARA[mascara])
    ax.bar(x, piv.get("completa", 0), color=TEAL, width=0.8, label="arroz, campaña completa")
    ax.bar(x, piv.get("en curso", 0), bottom=piv.get("completa", 0), color=NARANJA, width=0.8, label="arroz, campaña en curso")
    ax.set_xticks(x[::paso_x])
    ax.set_xticklabels([etiqueta_quincena(pd.Timestamp(f)) for f in piv.index[::paso_x]], rotation=60, ha="right", fontsize=9.6)
    ax.set_ylabel("Hectáreas que emergen", color=TINTA)
    ax.legend(frameon=False, fontsize=10.2, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle(f"Superficie de arroz por fecha de emergencia (pasos de 15 días). {titulo}", x=0.01, ha="left",
                 fontsize=15.6, weight="bold", color=TINTA)
    fig.text(0.01, -0.06, f"Píxel de {RES} m = arroz si su NDRE cruza 0.30, llega a 0.50 y vuelve a caer en 45 a 165 días, "
             f"{TEXTO_MASCARA[mascara]}. Gris: agua permanente.\nLa campaña en curso es un piso: siguen emergiendo lotes. "
             "Fuente: Sentinel-2 L2A; agua permanente con Sentinel-1.", fontsize=10.2, color=TENUE)
    fig.savefig(ruta, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zonas", nargs="*", default=["chira", "tumbes"],
                    help=f"zonas predefinidas ({', '.join(ZONAS)}) o el --nombre de una zona propia")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("OESTE", "SUR", "ESTE", "NORTE"), default=None,
                    help="zona propia en grados decimales; úsese con --nombre y, si se quiere recortar "
                         "el conteo a distritos, con --distritos")
    ap.add_argument("--nombre", default="zona", help="nombre de la zona propia (carpeta de caché y archivos)")
    ap.add_argument("--titulo", default=None, help="título de la figura de la zona propia")
    ap.add_argument("--distritos", nargs="*", default=None, help="códigos INEI de seis dígitos, p. ej. 200605")
    ap.add_argument("--desde", default="2025-07-01")
    ap.add_argument("--hasta", required=True,
                    help="último día de la serie (obligatorio desde el 22-nov-2026: antes era la fecha del día y la corrida no se "
                         "podía repetir; las cachés existentes están cortadas en 2026-10-16)")
    ap.add_argument("--solo_cache", action="store_true",
                    help="no descarga nada: si falta una capa en la caché, la lista y se detiene (0 PU)")
    ap.add_argument("--en_curso", choices=("pico", "aparte", "todas"), default="pico",
                    help="campañas en curso al cierre: pico = cuentan si ya llegaron al pico mínimo (por defecto); aparte = solo "
                         "en ha_en_curso, fuera de ha_arroz; todas = como antes del 22-nov-2026 (sin pico)")
    ap.add_argument("--interp_huecos_largos", action="store_true",
                    help="interpolación anterior al 22-nov-2026 (rellenaba los dos primeros pasos de cualquier hueco)")
    ap.add_argument("--output", default="03_analisis/superficie_arroz" if EN_PROYECTO else "resultados_superficie")
    ap.add_argument("--sufijo", default="", help="se agrega al nombre de las tablas, p. ej. _distritos")
    ap.add_argument("--sin_radar", action="store_true",
                    help="no descarga Sentinel-1 (la columna de inundación queda vacía). El estimador de "
                         "superficie no lo usa; ahorra la mitad de la descarga en series largas")
    ap.add_argument("--res", type=int, default=20, help="tamaño de píxel en metros (20; 100 para un barrido grueso)")
    ap.add_argument("--radar_res", type=int, default=None,
                    help="metros del píxel del radar (por defecto --res); 40 cuesta un cuarto y ve igual una parcela inundada")
    ap.add_argument("--radar_hasta", default=None,
                    help="último mes de radar que se descarga (AAAA-MM); las emergencias posteriores quedan sin inundación")
    ap.add_argument("--timeout_s", type=int, default=900,
                    help="segundos de espera por petición antes de reintentar (900). Con radar a 40 m basta 300; en redes "
                         "que dejan conexiones colgadas (hotspot, oct-2026) un valor largo cuesta 3 x timeout por petición")
    ap.add_argument("--doble_meses", type=float, default=24,
                    help="regla doble: meses máximos entre las dos emergencias (24; con series de más de 16 meses, 9 exige dos campañas en un año)")
    ap.add_argument("--agua_contexto", action="store_true",
                    help="selva: el píxel de la máscara cuenta en el semestre solo si en su vecindario (--agua_ventana m) al menos "
                         "--agua_fraccion de la máscara tuvo lámina (VV p25 mensual mínimo < --agua_db); quita pasto y purma")
    ap.add_argument("--agua_db", type=float, default=-13.0, help="umbral de lámina para --agua_contexto (dB; -13 en la selva)")
    ap.add_argument("--agua_ventana", type=float, default=1000, help="lado del vecindario para --agua_contexto (metros)")
    ap.add_argument("--agua_fraccion", type=float, default=0.2, help="fracción mínima de la máscara con lámina en el vecindario")
    ap.add_argument("--mascara", choices=MASCARAS, default=None,
                    help="seca (costa: ciclo en estación seca), doble (selva alta: dos ciclos en 24 meses), barrial "
                         "(selva baja: el radar vio el píxel bajo agua en la creciente previa) o ninguna; "
                         "si no se da, la de la zona o 'seca'")
    ap.add_argument("--barrial_antes", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="con --mascara barrial: meses antes de la emergencia en los que buscar el agua (1 8 por defecto)")
    ap.add_argument("--suelo_max", type=float, default=None,
                    help="con --mascara suelo: NDRE máximo del suelo antes de emerger (0.10 por defecto)")
    ap.add_argument("--pendiente_max", type=float, default=None,
                    help="grados: descarta los píxeles con más pendiente (DEM Copernicus 30 m) por debajo de --alt_costa; "
                         "quita el bosque seco de ladera que pasa la máscara suelo (5 en la costa norte)")
    ap.add_argument("--alt_costa", type=float, default=None,
                    help="metros: por encima no se aplica --pendiente_max (300 por defecto)")
    ap.add_argument("--sierra_seca", action="store_true",
                    help="por encima de --alt_costa, un ciclo cuenta solo si el mismo píxel tuvo un ciclo completo de estación "
                         "seca a 12 meses o menos (quita la ladera que reverdece con las lluvias); con --mascara suelo "
                         "--pendiente_max 5 es la regla de referencia de la costa")
    ap.add_argument("--guardar_mascara", action="store_true",
                    help="guarda en la salida un .npz con los píxeles que alguna vez fueron arroz (para teselas_arroz.py)")
    ap.add_argument("--estimar", action="store_true",
                    help="no corre nada: mide el costo en PU con ventanas de prueba (50-150 PU por zona) y lo escala "
                         "a la zona, el periodo y la resolución pedidos")
    ap.add_argument("--teselas", default=None,
                    help="CSV de teselas_arroz.py: corre cada tesela como una zona y suma por distrito al final")
    args = ap.parse_args()

    global RES, SUELO_MAX, PENDIENTE_MAX, ALT_COSTA, RADAR_RES, RADAR_HASTA, AGUA_CONTEXTO, BARRIAL_ANTES, TIMEOUT_S, SIERRA_SECA
    RES = args.res
    SIERRA_SECA = args.sierra_seca
    global SOLO_CACHE, EN_CURSO, INTERP_HUECOS_LARGOS
    SOLO_CACHE, EN_CURSO, INTERP_HUECOS_LARGOS = args.solo_cache, args.en_curso, args.interp_huecos_largos
    if (args.teselas or args.bbox) and not args.mascara:
        sys.exit("ERROR: con --teselas o --bbox hay que dar --mascara (antes caía en 'seca' sin avisar)")
    RADAR_RES, RADAR_HASTA = args.radar_res, args.radar_hasta
    if args.agua_contexto:
        if args.sin_radar:
            sys.exit("ERROR: --agua_contexto necesita el radar (quitar --sin_radar)")
        AGUA_CONTEXTO = (args.agua_db, args.agua_ventana, args.agua_fraccion)
    global DOBLE_MESES
    DOBLE_MESES = args.doble_meses
    if args.suelo_max is not None:
        SUELO_MAX = args.suelo_max
    if args.barrial_antes is not None:
        BARRIAL_ANTES = tuple(args.barrial_antes)
    if args.mascara == "barrial" and args.sin_radar:
        sys.exit("ERROR: la máscara barrial necesita el radar (quitar --sin_radar)")
    if args.pendiente_max is not None:
        PENDIENTE_MAX = args.pendiente_max
    if args.alt_costa is not None:
        ALT_COSTA = args.alt_costa
    if args.bbox:
        ZONAS[args.nombre] = {"titulo": args.titulo or args.nombre, "bbox": tuple(args.bbox),
                              "distritos": args.distritos, "predios": None, "parcelas": None}
        args.zonas = [args.nombre]
    if args.teselas:
        tt = pd.read_csv(args.teselas, dtype={"distritos": str})
        for _, r in tt.iterrows():
            ZONAS[r.nombre] = {"titulo": f"Tesela {r.nombre}", "bbox": (r.oeste, r.sur, r.este, r.norte),
                               "distritos": str(r.distritos).split() or None, "predios": None, "parcelas": None,
                               "excluir": leer_excluir(r.get("excluir"))}
        args.zonas = list(tt.nombre)
        print(f"{len(tt)} teselas de {args.teselas}")
    desconocidas = [z for z in args.zonas if z not in ZONAS]
    if desconocidas:
        sys.exit(f"ERROR: zona desconocida {desconocidas}; opciones: {', '.join(ZONAS)} o --bbox con --nombre")
    if args.solo_cache:
        config = None          # sin credenciales ni conexión: cualquier intento de descarga falla
    else:
        config = configurar_sh()
        config.download_timeout_seconds = args.timeout_s   # el radar mensual de un recuadro grande tarda más que los 120 s por defecto
        config.max_download_attempts = 3
    TIMEOUT_S = args.timeout_s
    import socket
    socket.setdefaulttimeout(TIMEOUT_S)       # sentinelhub pide el token sin timeout: una conexión colgada ahí
    #                                           bloqueaba la corrida hasta que el sistema la daba por muerta (~50 min)
    salida = RAIZ / args.output
    if args.estimar:
        t = estimar(args.zonas, args.desde, args.hasta, config, con_radar=not args.sin_radar)
        print(f"\nCosto estimado a {RES} m, {args.desde} a {args.hasta} (PU):")
        print(t.to_string(index=False))
        print(f"\nTOTAL techo: {t.pu_total_techo.sum():,.0f} PU.")
        return
    salida.mkdir(parents=True, exist_ok=True)
    tablas, semestres, distritos, vals = [], [], [], []
    for zona in args.zonas:
        t, s, dd, v, ha_total = procesar(zona, args.desde, args.hasta, config, salida, con_radar=not args.sin_radar,
                                         mascara=args.mascara, guardar_mascara=args.guardar_mascara)
        t["ha_recuadro"] = round(ha_total)
        s["ha_distritos"] = round(ha_total)
        tablas.append(t); semestres.append(s); distritos.append(dd); vals.append(v)
        if len(v):      # una zona sin predios visitados no tiene con qué validarse
            print(v[v.semestre == "alguna campaña"].drop(columns=["semestre", "pct_con_inundacion_radar"]).to_string(index=False))
        print("\nPor semestre de emergencia (siembra oficial del MIDAGRI al lado, si la zona son distritos):")
        with pd.option_context("display.float_format", lambda v: f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}"):
            print(s.drop(columns=["zona", "mascara"]).to_string(index=False))
    q = pd.concat(tablas)
    q.to_csv(salida / f"superficie_por_quincena{args.sufijo}.csv", index=False)
    pd.concat(semestres).to_csv(salida / f"superficie_por_semestre{args.sufijo}.csv", index=False)
    if any(len(d) for d in distritos):
        dd = pd.concat(distritos)
        dd.to_csv(salida / f"superficie_por_distrito{args.sufijo}.csv", index=False)
        if len(args.zonas) > 1:      # un distrito puede repartirse en varias teselas: se suma
            tot = dd.groupby(["cod_dist", "semestre"], as_index=False).agg(
                ha_arroz=("ha_arroz", "sum"), ha_arroz_pix=("ha_arroz_pix", "sum"), ha_en_curso=("ha_en_curso", "sum"),
                ha_agua=("ha_agua", lambda s: s.sum(min_count=1)), ha_arroz_agua=("ha_arroz_agua", lambda s: s.sum(min_count=1)),
                ha_distrito_en_recuadro=("ha_distrito_en_recuadro", "sum"), siembra_oficial_ha=("siembra_oficial_ha", "first"),
                teselas=("zona", "nunique"), reportable=("reportable", "all"))
            tot["razon"] = (tot.ha_arroz / tot.siembra_oficial_ha).round(2)
            tot["razon_pix"] = (tot.ha_arroz_pix / tot.siembra_oficial_ha).round(2)
            tot.to_csv(salida / f"superficie_por_distrito_total{args.sufijo}.csv", index=False)
            print("\nPor distrito y semestre, sumando teselas:")
            print(tot.round(1).to_string(index=False))
    pd.concat(vals).to_csv(salida / f"validacion_predios{args.sufijo}.csv", index=False)

    # Campañas = rachas de quincenas de emergencia separadas por más de 45 días sin emergencias relevantes
    filas = []
    for zona, g in q.groupby("zona"):
        s = g.groupby("emergencia").ha_ciclo_riego.sum()
        s = s[s >= 0.02 * s.max()]
        grupo = (pd.Series(pd.to_datetime(s.index)).diff().dt.days.fillna(0) > 45).cumsum().to_numpy()
        for _, idx in pd.Series(s.index).groupby(grupo):
            sub = g[g.emergencia.isin(idx)]
            filas.append({"zona": zona, "emergencia_desde": min(idx), "emergencia_hasta": max(idx),
                          "ha_arroz": round(sub.ha_ciclo_riego.sum(), 1),
                          "ha_ciclo_ndre_sin_mascara": round(sub.ha_ciclo_ndre.sum(), 1),
                          "ha_con_inundacion_radar": round(sub.ha_ciclo_e_inundacion.sum(), 1),
                          "en_curso": bool(sub[sub.estado == "en curso"].ha_ciclo_riego.sum() > 0.5 * sub.ha_ciclo_riego.sum()),
                          "pct_del_area": round(100 * sub.ha_ciclo_riego.sum() / g.ha_recuadro.iloc[0], 1)})
    c = pd.DataFrame(filas)
    c.to_csv(salida / f"superficie_por_campana{args.sufijo}.csv", index=False)
    print("\n" + c.to_string(index=False))


if __name__ == "__main__":
    main()
