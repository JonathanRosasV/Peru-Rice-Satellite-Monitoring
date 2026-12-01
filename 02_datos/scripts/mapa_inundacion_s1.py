"""
Mapa de inundación por píxel con Sentinel-1 alrededor de cada estación de arroz: en qué
mes se inundó cada píxel del recuadro. Un arrozal recién trasplantado tiene el suelo bajo
agua durante semanas y el VV cae por debajo del umbral; el agua permanente (ríos, lagunas)
está bajo el umbral todos los meses y se separa sola.

Sirve para responder dónde están los arrozales cerca de la estación SENAMHI (cuya
coordenada no es la parcela observada) y si el mes de inundación coincide con la fecha
de siembra declarada.

Uso:
    python 02_datos/scripts/mapa_inundacion_s1.py [--desde 2026-02-01 --hasta 2026-09-18]
Salidas: 03_analisis/resultados_arroz_s1/mapas/inundacion_<id>.png y resumen_inundacion.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sentinelhub import (CRS, BBox, DataCollection, MimeType, SentinelHubRequest, SHConfig,
                         bbox_to_dimensions)

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fenologias_cafe import coleccion_sh  # noqa: E402
from serie_sentinel1 import UMBRAL_INUND_DB, configurar  # noqa: E402

TINTA, SUAVE, NARANJA = "#1B1F4B", "#5A5A6E", "#D4562F"

# Segundo valor más bajo del VV mensual por píxel, con las dos órbitas (para un umbral de
# agua la diferencia de ángulo importa poco y duplica las pasadas: 4 a 6 por mes). Un
# arrozal está bajo agua dos o tres semanas: la mediana del mes no lo ve y el mínimo lo
# exagera por el moteado. "Dos pasadas por debajo del umbral" es el punto medio.
EVALSCRIPT = """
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
  var n = v.length;
  var m = (n >= 2) ? v[1] : v[0];
  return [m, n];
}
"""


def recuadro(lat, lon, lado_m):
    crs = CRS.get_utm_from_wgs84(lon, lat)
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{crs.epsg}", always_xy=True)
    x, y = tr.transform(lon, lat)
    h = lado_m / 2
    return BBox((x - h, y - h, x + h, y + h), crs=crs), (x, y)


def vv_mensual(bbox, desde, hasta, config, res=10):
    req = SentinelHubRequest(
        evalscript=EVALSCRIPT,
        input_data=[SentinelHubRequest.input_data(
            coleccion_sh(DataCollection.SENTINEL1_IW, config), time_interval=(desde, hasta),
            other_args={"dataFilter": {"acquisitionMode": "IW", "polarization": "DV"},
                        "processing": {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True,
                                       "demInstance": "COPERNICUS"}})],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox, size=bbox_to_dimensions(bbox, resolution=res), config=config)
    arr = req.get_data()[0]
    return arr[..., 0], arr[..., 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="02_datos/crudos/parcelas_arroz_1500m.csv")
    ap.add_argument("--output", default="03_analisis/resultados_arroz_s1/mapas")
    ap.add_argument("--desde", default="2026-02-01")
    ap.add_argument("--hasta", default="2026-09-18")
    ap.add_argument("--lado_m", type=int, default=1500)
    ap.add_argument("--parcelas", nargs="*", default=None)
    args = ap.parse_args()

    config = configurar()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    parcelas = pd.read_csv(args.input)
    if args.parcelas:
        parcelas = parcelas[parcelas["id"].isin(args.parcelas)]
    meses = pd.period_range(args.desde, args.hasta, freq="M")
    resumen = []
    for _, f in parcelas.iterrows():
        pid, lat, lon = f["id"], float(f["lat"]), float(f["lon"])
        bbox, (cx, cy) = recuadro(lat, lon, args.lado_m)
        capas = []
        for m in meses:
            d0 = max(pd.Timestamp(args.desde), m.start_time).strftime("%Y-%m-%d")
            d1 = min(pd.Timestamp(args.hasta), m.end_time).strftime("%Y-%m-%d")
            vv, _ = vv_mensual(bbox, d0, d1, config)
            capas.append(vv)
        cubo = np.stack(capas)                                  # (mes, y, x)
        inund = np.where(np.isnan(cubo), False, cubo < UMBRAL_INUND_DB)
        n_meses = inund.sum(axis=0)
        permanente = n_meses >= max(3, int(0.7 * len(meses)))
        estacional = (n_meses >= 1) & ~permanente
        primer = np.where(estacional, inund.argmax(axis=0), -1)  # índice del primer mes inundado

        # resumen numérico
        tot = float(np.isfinite(cubo[0]).sum())
        pct_perm = 100 * permanente.sum() / tot
        pct_est = 100 * estacional.sum() / tot
        conteo = {str(meses[i]): int((primer == i).sum()) for i in range(len(meses))}
        mes_modal = max(conteo, key=conteo.get) if estacional.any() else ""
        siembra = pd.to_datetime(str(f.get("fecha_siembra", "")), dayfirst=True, errors="coerce")
        resumen.append({"parcela_id": pid, "region": f.get("region", ""), "pct_agua_permanente": round(pct_perm, 1),
                        "pct_inundacion_estacional": round(pct_est, 1), "mes_modal_inundacion": mes_modal,
                        "siembra_senamhi": siembra.date() if pd.notna(siembra) else "",
                        **{f"px_{k}": v for k, v in conteo.items()}})
        print(f"{pid:<16} agua permanente {pct_perm:5.1f}%  inundación estacional {pct_est:5.1f}%  "
              f"mes modal {mes_modal}  siembra SENAMHI {siembra.date() if pd.notna(siembra) else '—'}")

        # mapa
        colores = plt.get_cmap("viridis", len(meses))
        cmap = ListedColormap(["#EDEDE8", "#6E7B8B"] + [colores(i) for i in range(len(meses))])
        clase = np.full(primer.shape, 0, dtype=int)
        clase[permanente] = 1
        clase[estacional] = primer[estacional] + 2
        fig, ax = plt.subplots(figsize=(7.6, 7.6))
        x0, y0, x1, y1 = bbox
        ax.imshow(clase, cmap=cmap, vmin=-0.5, vmax=len(meses) + 1.5, extent=[x0, x1, y0, y1],
                  interpolation="nearest")
        ax.plot(cx, cy, marker="o", ms=9, mfc="white", mec=NARANJA, mew=2.2, ls="none")
        ax.annotate("estación", xy=(cx, cy), xytext=(8, 8), textcoords="offset points", color=NARANJA,
                    fontsize=10.8, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#d0d0d0")
        ax.plot([x0 + 0.05 * args.lado_m, x0 + 0.05 * args.lado_m + 500], [y0 + 0.05 * args.lado_m] * 2,
                color=TINTA, lw=3, solid_capstyle="butt")
        ax.text(x0 + 0.05 * args.lado_m + 250, y0 + 0.07 * args.lado_m, "500 m", ha="center", fontsize=9.6,
                color=TINTA, fontweight="bold")
        leyenda = [Patch(color="#6E7B8B", label="agua permanente")] + \
                  [Patch(color=colores(i), label=f"inundado desde {meses[i].strftime('%b %Y')}") for i in range(len(meses))
                   if conteo[str(meses[i])] > 0]
        ax.legend(handles=leyenda, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9.6, frameon=False)
        sub = (f"agua permanente {pct_perm:.1f}%  ·  inundación estacional {pct_est:.1f}% del recuadro"
               + (f"  ·  siembra SENAMHI {siembra:%d-%b-%Y}" if pd.notna(siembra) else ""))
        ax.set_title(f"{pid}  ·  {f.get('region', '')}  ·  recuadro {args.lado_m} m\n{sub}", fontsize=12,
                     color=TINTA, loc="left")
        fig.text(0.01, 0.01, f"Sentinel-1 VV gamma0 (terreno), ambas órbitas; inundado en el mes = al menos dos pasadas con "
                 f"VV < {UMBRAL_INUND_DB:.0f} dB. Permanente: bajo el umbral en ≥ 70% de los meses.",
                 fontsize=9, color=SUAVE)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"inundacion_{pid}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(resumen).to_csv(out / "resumen_inundacion.csv", index=False)
    print(f"✓ {out / 'resumen_inundacion.csv'}")


if __name__ == "__main__":
    main()
