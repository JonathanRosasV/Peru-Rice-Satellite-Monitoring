"""
Serie temporal de radar Sentinel-1 (GRD, IW, VV+VH) por parcela, con la misma
estructura que fenologias_cafe.py: recorte por predio catastral o cuadrado, intervalos
fijos, compuesto por píxel dentro de cada intervalo y salida CSV + gráficos.

Por qué radar: la nube no lo detiene. Sobre Moyobamba hay ~135 pasadas en 14 meses
(cada 3 días, hueco máximo 12 días) frente a ~24 observaciones ópticas útiles.

Qué mide: retrodispersión gamma0 con corrección de terreno, en decibeles.
  VV   sensible a superficie y humedad; en arroz inundado cae de forma inconfundible.
  VH   sensible a volumen del dosel (hojas, ramas); sube con biomasa, baja con cosecha/poda.
  VH/VV (diferencia en dB) proxy de vegetación menos dependiente de la humedad del suelo.

Las órbitas ascendente y descendente miran la parcela desde ángulos distintos y NO se
mezclan: se produce una serie por dirección (--orbita ambas, por defecto).

Uso (desde la raíz del proyecto, con SH_CLIENT_ID/SH_CLIENT_SECRET en el entorno):
    python 02_datos/scripts/serie_sentinel1.py --input 02_datos/procesados/parcelas_fotos.csv \
        --geometrias 02_datos/procesados/catastro/predios_fotos.geojson \
        --output 03_analisis/resultados_fotos_s1/ --graficos
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentinelhub import CRS, DataCollection, SentinelHubStatistical, SHConfig

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fenologias_cafe import (cargar_geometrias, coleccion_sh, configurar_sh,  # noqa: E402
                             parcela_a_poligono)

TINTA, SUAVE, VV_C, VH_C, ALERTA, NARANJA = "#1B1F4B", "#5A5A6E", "#0093A0", "#1B1F4B", "#B87D00", "#D4562F"

# Mediana por píxel de las pasadas del intervalo, en dB. Con mosaicking ORBIT el
# evalscript recibe todas las adquisiciones del intervalo (ya filtradas por dirección
# de órbita en input_data). Los píxeles sin dato (fuera de la escena) quedan fuera.
UMBRAL_INUND_DB = -15.0
EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "dataMask"] }],
    output: [
      { id: "vv", bands: 1, sampleType: "FLOAT32" },
      { id: "vh", bands: 1, sampleType: "FLOAT32" },
      { id: "ratio", bands: 1, sampleType: "FLOAT32" },
      { id: "nobs", bands: 1, sampleType: "UINT8" },
      { id: "inund", bands: 1, sampleType: "UINT8" },
      { id: "dataMask", bands: 1 }
    ],
    mosaicking: "ORBIT"
  };
}
function db(x) { return 10.0 * Math.log(x) / Math.LN10; }
function mediana(v) {
  v.sort(function(a, b) { return a - b; });
  var n = v.length;
  return (n % 2 == 1) ? v[(n - 1) / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
function evaluatePixel(samples) {
  var vv = [], vh = [];
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i];
    if (s.dataMask != 1 || !(s.VV > 0) || !(s.VH > 0)) continue;
    vv.push(db(s.VV)); vh.push(db(s.VH));
  }
  if (vv.length == 0) return { vv: [NaN], vh: [NaN], ratio: [NaN], nobs: [0], inund: [0], dataMask: [0] };
  var mvv = mediana(vv), mvh = mediana(vh);
  // Agua en superficie (arrozal inundado): el radar rebota lejos del sensor y VV se hunde.
  // Umbral -15 dB en gamma0; la media de esta bandera es la fraccion inundada de la geometria.
  return { vv: [mvv], vh: [mvh], ratio: [mvh - mvv], nobs: [Math.min(vv.length, 255)],
           inund: [(mvv < UMBRAL_INUND) ? 1 : 0], dataMask: [1] };
}
""".replace("UMBRAL_INUND", str(UMBRAL_INUND_DB))


def configurar() -> SHConfig:
    return configurar_sh()


def serie_s1(geom, start, end, config, orbita, agg_days=12, resolucion_m=10, min_valid=0.4):
    centro = geom.geometry.centroid
    geom = geom.transform(CRS.get_utm_from_wgs84(centro.x, centro.y))
    otros = {
        "dataFilter": {"orbitDirection": orbita.upper(), "acquisitionMode": "IW", "polarization": "DV"},
        "processing": {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True, "demInstance": "COPERNICUS"},
    }
    req = SentinelHubStatistical(
        aggregation=SentinelHubStatistical.aggregation(
            evalscript=EVALSCRIPT, time_interval=(start, end),
            aggregation_interval=f"P{agg_days}D", resolution=(resolucion_m, resolucion_m)),
        input_data=[SentinelHubStatistical.input_data(
            coleccion_sh(DataCollection.SENTINEL1_IW, config), other_args=otros)],
        geometry=geom,
        calculations={"default": {"statistics": {"default": {"percentiles": {"k": [10, 50, 90]}}}}},
        config=config)
    datos = req.get_data()[0].get("data", [])

    def st(iv, k):
        return iv.get("outputs", {}).get(k, {}).get("bands", {}).get("B0", {}).get("stats", {})

    def validos(iv):
        s = st(iv, "vv")
        return s.get("sampleCount", 0) - s.get("noDataCount", 0)
    px_predio = max((validos(iv) for iv in datos), default=0)
    filas = []
    for iv in datos:
        v = validos(iv)
        ratio = v / px_predio if px_predio else 0
        p = st(iv, "vv").get("percentiles", {})
        if p.get("50.0") in (None, "NaN") or ratio < min_valid:
            continue
        filas.append({
            "fecha": iv["interval"]["from"][:10], "orbita": orbita,
            "vv_db": p.get("50.0"), "vv_p10": p.get("10.0"), "vv_p90": p.get("90.0"),
            "vh_db": st(iv, "vh").get("percentiles", {}).get("50.0"),
            "vh_p10": st(iv, "vh").get("percentiles", {}).get("10.0"),
            "vh_p90": st(iv, "vh").get("percentiles", {}).get("90.0"),
            "ratio_db": st(iv, "ratio").get("percentiles", {}).get("50.0"),
            "valid_pixels": v, "pixeles_predio": px_predio, "valid_ratio": round(ratio, 2),
            "pasadas_por_pixel": st(iv, "nobs").get("mean"),
            "frac_inundada": st(iv, "inund").get("mean"),
        })
    df = pd.DataFrame(filas)
    if not df.empty:
        df["fecha"] = pd.to_datetime(df["fecha"])
        for c in ("vv_db", "vh_db", "ratio_db"):
            df[c + "_suav"] = df[c].rolling(3, center=True, min_periods=1).median()
    return df


def marcas_terreno(fila) -> list[tuple[pd.Timestamp, str, str]]:
    """Fechas con verdad de terreno que traiga la tabla de parcelas (arroz SENAMHI, fotos)."""
    out = []
    for col, etiqueta in (("fecha_siembra", "siembra"), ("fase_desde", None)):
        if col in fila and pd.notna(fila[col]) and str(fila[col]).strip():
            f = pd.to_datetime(str(fila[col]), dayfirst=True, errors="coerce")
            if pd.notna(f):
                out.append((f, etiqueta or str(fila.get("fase_senamhi", "fase")), "senamhi"))
    if "fecha_hora" in fila and pd.notna(fila.get("fecha_hora")):
        f = pd.to_datetime(fila["fecha_hora"], errors="coerce")
        if pd.notna(f):
            out.append((f, "visita", "foto"))
    return out


def grafico(pid, fila, df, out_path, marcas):
    fig, axs = plt.subplots(3, 1, figsize=(13, 9.2), sharex=True,
                            gridspec_kw={"height_ratios": [1.4, 1.0, 0.8], "hspace": 0.14})
    fig.patch.set_facecolor("white")
    estilos = {"ascending": "-", "descending": "--"}
    for orb, g in df.groupby("orbita"):
        g = g.sort_values("fecha")
        axs[0].plot(g["fecha"], g["vv_db"], color=VV_C, ls=estilos[orb], lw=1.6, marker="o", ms=3.5,
                    label=f"VV {orb}")
        axs[0].plot(g["fecha"], g["vh_db"], color=VH_C, ls=estilos[orb], lw=1.6, marker="o", ms=3.5,
                    label=f"VH {orb}")
        axs[0].fill_between(g["fecha"], g["vv_p10"], g["vv_p90"], color=VV_C, alpha=0.08, lw=0)
        axs[1].plot(g["fecha"], g["ratio_db"], color=NARANJA, ls=estilos[orb], lw=1.6, marker="o", ms=3.5,
                    label=f"VH − VV {orb}")
        axs[2].plot(g["fecha"], 100 * g["frac_inundada"], color=ALERTA, ls=estilos[orb], lw=1.6, marker="o",
                    ms=3.5, label=f"área con VV < {UMBRAL_INUND_DB:.0f} dB {orb}")
    for f, txt, tipo in marcas:
        col = NARANJA if tipo == "foto" else SUAVE
        for ax in axs:
            ax.axvline(f, color=col, lw=1.2, ls=(0, (3, 3)))
        axs[0].annotate(txt, xy=(f, 0.97), xycoords=("data", "axes fraction"), fontsize=10.2,
                        color=col, ha="left", va="top", xytext=(3, 0))
    axs[0].set_ylabel("γ⁰ (dB)", color=TINTA)
    axs[1].set_ylabel("VH − VV (dB)", color=TINTA)
    axs[2].set_ylabel("% inundado", color=TINTA)
    axs[2].set_ylim(0, max(5, float((100 * df["frac_inundada"]).max()) * 1.15))
    axs[0].legend(loc="lower left", ncol=4, fontsize=9.6, frameon=False)
    axs[1].legend(loc="lower left", ncol=2, fontsize=9.6, frameon=False)
    axs[2].legend(loc="upper left", ncol=2, fontsize=9.6, frameon=False)
    for ax in axs:
        ax.grid(axis="y", color="#e5e5e5")
        ax.tick_params(colors=SUAVE, labelsize=10.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    n = df.groupby("orbita").size().to_dict()
    fig.suptitle(f"{pid}  ·  {fila.get('region', '')}  ·  Sentinel-1 gamma0 con corrección de terreno  ·  "
                 + "  ".join(f"{k}: {v} intervalos" for k, v in n.items()),
                 fontsize=13.8, color=TINTA, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Mediana por píxel de las pasadas de cada intervalo, mediana espacial sobre la geometría; "
             "banda clara: p10–p90 de VV. Línea sólida órbita ascendente, a trazos descendente. "
             "% inundado: fracción de píxeles con VV bajo el umbral (agua en superficie, típico de arrozal recién sembrado). "
             "Sentinel-1 GRD IW (Copernicus / ESA) vía Sentinel Hub.", fontsize=9, color=SUAVE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.09)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def redibujar(out_dir, input_parcelas, solo=None):
    """Rehace un gráfico por parcela con la serie de radar ya descargada."""
    res = pd.read_csv(out_dir / "resultados_s1_timeseries.csv", parse_dates=["fecha"])
    ruta = Path(input_parcelas)
    parc = (pd.read_excel(ruta) if ruta.suffix.lower() in (".xlsx", ".xlsm")
            else pd.read_csv(ruta, encoding="utf-8-sig")).set_index("id")
    (out_dir / "graficos").mkdir(parents=True, exist_ok=True)
    n = 0
    for pid, df in res.groupby("parcela_id", sort=False):
        if solo and pid not in solo:
            continue
        if pid not in parc.index:
            print(f"  {pid}: no está en {ruta.name}, se omite")
            continue
        fila = parc.loc[pid]
        grafico(pid, fila, df, out_dir / "graficos" / f"s1_{pid}.png", marcas_terreno(fila))
        n += 1
    print(f"✓ {n} gráficos → {out_dir / 'graficos'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="02_datos/crudos/parcelas.xlsx")
    ap.add_argument("--geometrias", default=None)
    ap.add_argument("--incluir_cercanos", action="store_true")
    ap.add_argument("--output", default="03_analisis/resultados_cafe_s1/")
    ap.add_argument("--meses_atras", type=int, default=14)
    ap.add_argument("--agg_days", type=int, default=12,
                    help="12 días = ~2 pasadas por órbita y por intervalo con 3 satélites")
    ap.add_argument("--orbita", choices=["ascending", "descending", "ambas"], default="ambas")
    ap.add_argument("--factor", type=float, default=3.0)
    ap.add_argument("--resolucion_m", type=float, default=10)
    ap.add_argument("--min_valid", type=float, default=0.4)
    ap.add_argument("--graficos", action="store_true")
    ap.add_argument("--parcelas", nargs="*", default=None)
    ap.add_argument("--solo_graficos", action="store_true",
                    help="redibuja los gráficos desde resultados_s1_timeseries.csv de --output, "
                         "sin llamar a la API")
    args = ap.parse_args()

    if args.solo_graficos:
        redibujar(Path(args.output), args.input, args.parcelas)
        return

    config = configurar()
    p = Path(args.input)
    parcelas = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xlsm") else pd.read_csv(p)
    parcelas["id"] = parcelas["id"].astype(str)
    if "region" not in parcelas.columns:
        parcelas["region"] = ""
    if args.parcelas:
        parcelas = parcelas[parcelas["id"].isin(args.parcelas)]
    # marcas de terreno de las fotos, si el input son parcelas de foto
    fotos = Path("07_fotos/fotos_campo.csv")
    if fotos.exists():
        ft = pd.read_csv(fotos, dtype=str)[["parcela_id", "fecha_hora"]].drop_duplicates("parcela_id")
        parcelas = parcelas.merge(ft, left_on="id", right_on="parcela_id", how="left").drop(columns=["parcela_id"])
    geoms = cargar_geometrias(args.geometrias, solo_contenidos=not args.incluir_cercanos) if args.geometrias else {}
    orbitas = ["ascending", "descending"] if args.orbita == "ambas" else [args.orbita]

    hoy = datetime.now()
    start = (hoy - timedelta(days=30 * args.meses_atras)).strftime("%Y-%m-%d")
    end = hoy.strftime("%Y-%m-%d")
    out_dir = Path(args.output)
    (out_dir / "graficos").mkdir(parents=True, exist_ok=True)
    print(f"→ {len(parcelas)} parcelas · {start} a {end} · órbitas {orbitas} · {args.agg_days} d")

    todas = []
    for _, fila in parcelas.iterrows():
        pid = fila["id"]
        if pid in geoms:
            geom, props = geoms[pid]
            fuente = f"catastro:{props.get('cod_predio')}"
        else:
            geom = parcela_a_poligono(fila["lat"], fila["lon"], fila["hectareas"], factor=args.factor)
            fuente = f"cuadrado_x{args.factor:g}"
        partes = []
        for orb in orbitas:
            try:
                d = serie_s1(geom, start, end, config, orb, args.agg_days, args.resolucion_m, args.min_valid)
            except Exception as e:
                print(f"  {pid} {orb}: ERROR {str(e)[:160]}")
                continue
            partes.append(d)
            if not d.empty:
                print(f"  {pid} {orb:<10} {len(d):>3} intervalos  VV {d['vv_db'].median():6.1f} dB  "
                      f"VH {d['vh_db'].median():6.1f} dB  VH−VV {d['ratio_db'].median():5.1f} dB  "
                      f"px {int(d['pixeles_predio'].iloc[0])}")
        df = pd.concat([x for x in partes if not x.empty], ignore_index=True) if partes else pd.DataFrame()
        if df.empty:
            continue
        df.insert(0, "geometria", fuente)
        df.insert(0, "region", fila["region"])
        df.insert(0, "parcela_id", pid)
        todas.append(df)
        if args.graficos:
            grafico(pid, fila, df, out_dir / "graficos" / f"s1_{pid}.png", marcas_terreno(fila))

    if todas:
        res = pd.concat(todas, ignore_index=True)
        res.to_csv(out_dir / "resultados_s1_timeseries.csv", index=False)
        print(f"✓ {out_dir / 'resultados_s1_timeseries.csv'}  ({len(res)} filas)")


if __name__ == "__main__":
    main()
