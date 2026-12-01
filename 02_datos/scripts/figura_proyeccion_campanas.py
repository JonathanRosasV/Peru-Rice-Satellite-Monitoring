"""
De la fenología a la proyección: calendario de campañas de arroz leído en la serie NDRE y
ventana de cosecha proyectada para la campaña en curso.

Por cada lote se interpola la serie NDRE a paso diario y se marcan tres hitos por campaña:
    emergencia  el NDRE cruza UMBRAL hacia arriba (el verdor cubre el agua)
    pico        máximo del NDRE entre la emergencia y la cosecha
    cosecha     el NDRE cruza UMBRAL hacia abajo
Con las campañas completas se mide cuánto tarda el cultivo de la emergencia al pico y a la
cosecha. A una campaña abierta (emergió y aún no cae) se le suma esa duración: mediana como
fecha central, mínimo y máximo observados como ventana. No es un modelo de rendimiento: es
un calendario, y solo vale mientras las campañas nuevas se parezcan a las ya vistas.

Uso:
    python 02_datos/scripts/figura_proyeccion_campanas.py
Lee 03_analisis/resultados_chira/ y resultados_fotos/ (solo lotes de arroz).
Salidas: 03_analisis/figuras/proyeccion_campanas_arroz.png
         03_analisis/tablas/campanas_arroz.csv y proyeccion_campanas_arroz.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(__file__).resolve().parents[2]
C_NDRE, C_PROY = "#0093A0", "#D4562F"
TINTA, TENUE, REJILLA = "#1B1F4B", "#6B7280", "#E5E7EB"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]
# La detección de campañas se comparte con la regla de fase del arroz
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fenologia_heuristica import HUECO_DIAS, MIN_PICO, UMBRAL, campanas  # noqa: E402,F401


def lotes_arroz() -> dict[str, tuple[str, pd.DataFrame]]:
    """id -> (zona, serie). Chira: puntos declarados como arroz; Tumbes: sitios de foto de arroz."""
    lotes = {}
    parc = pd.read_csv(RAIZ / "02_datos" / "procesados" / "parcelas_chira.csv")
    ts = pd.read_csv(RAIZ / "03_analisis" / "resultados_chira" / "resultados_ndre_timeseries.csv",
                     parse_dates=["fecha"])
    for pid in sorted(parc[parc.cultivo == "arroz"].id):
        lotes[pid] = ("Chira, Piura", ts[ts.parcela_id == pid].sort_values("fecha"))
    fotos = pd.read_csv(RAIZ / "07_fotos" / "fotos_campo.csv", dtype=str).fillna("")
    sitios = sorted(set(fotos[fotos.cultivo.str.lower() == "arroz"].parcela_id) - {""})
    ts = pd.read_csv(RAIZ / "03_analisis" / "resultados_fotos" / "resultados_ndre_timeseries.csv",
                     parse_dates=["fecha"])
    for pid in sitios:
        s = ts[ts.parcela_id == pid].sort_values("fecha")
        if len(s):
            lotes[pid] = ("Corrales, Tumbes", s)
    return lotes


def main() -> None:
    lotes = lotes_arroz()
    filas = []
    for pid, (zona, s) in lotes.items():
        for k, c in enumerate(campanas(s), 1):
            filas.append({"lote": pid, "zona": zona, "campana": k, **c})
    df = pd.DataFrame(filas)
    df["dias_a_pico"] = (df.pico - df.emergencia).dt.days
    df["dias_a_cosecha"] = (df.cosecha - df.emergencia).dt.days
    completas = df[df.cosecha.notna()]
    abiertas = df[df.cosecha.isna()].copy()

    dur = completas.dias_a_cosecha
    med, lo, hi = int(dur.median()), int(dur.min()), int(dur.max())
    # Error esperable: cada campaña completa se predice con la mediana de las demás
    errores = [abs(d - np.median(dur.drop(i))) for i, d in dur.items()]
    mae, peor = float(np.mean(errores)), int(max(errores))
    abiertas["cosecha_proy"] = abiertas.emergencia + pd.Timedelta(days=med)
    abiertas["cosecha_proy_min"] = abiertas.emergencia + pd.Timedelta(days=lo)
    abiertas["cosecha_proy_max"] = abiertas.emergencia + pd.Timedelta(days=hi)

    tablas = RAIZ / "03_analisis" / "tablas"
    df.to_csv(tablas / "campanas_arroz.csv", index=False, date_format="%Y-%m-%d")
    abiertas.to_csv(tablas / "proyeccion_campanas_arroz.csv", index=False, date_format="%Y-%m-%d")
    print(f"Campañas completas: {len(completas)} en {completas.lote.nunique()} lotes")
    print(f"Emergencia a pico:    mediana {int(completas.dias_a_pico.median())} d "
          f"(rango {completas.dias_a_pico.min()} a {completas.dias_a_pico.max()})")
    print(f"Emergencia a cosecha: mediana {med} d (rango {lo} a {hi})")
    print(f"Error dejando una fuera: medio {mae:.0f} d, peor caso {peor} d")
    for r in abiertas.itertuples():
        print(f"  {r.lote}: emergió {r.emergencia:%d-%b-%Y}; cosecha proyectada {r.cosecha_proy:%d-%b-%Y} "
              f"({r.cosecha_proy_min:%d-%b} a {r.cosecha_proy_max:%d-%b})")

    # --- figura: un renglón por lote, barras de campaña y ventana proyectada -----------
    orden = list(lotes)
    fig, ax = plt.subplots(figsize=(13.3, 6.2))
    for y, pid in enumerate(orden):
        ax.text(-0.01, y, pid, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12, color=TINTA, fontweight="bold")
        ax.text(-0.01, y + 0.33, lotes[pid][0], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9.6, color=TENUE)
        for c in df[df.lote == pid].itertuples():
            if pd.notna(c.cosecha):
                ax.barh(y, (c.cosecha - c.emergencia).days, left=c.emergencia, height=0.46,
                        color=C_NDRE, alpha=0.85, lw=0)
                ax.text(c.cosecha - pd.Timedelta(days=3), y, f"{int(c.dias_a_cosecha)} d",
                        ha="right", va="center", fontsize=10.2, color="white", fontweight="bold")
                ax.plot(c.pico, y - 0.34, marker="v", ms=6, color=TINTA, zorder=5, clip_on=False)
            else:
                ax.barh(y, (c.ultima_obs - c.emergencia).days, left=c.emergencia, height=0.46,
                        color=C_NDRE, alpha=0.85, lw=0)
        for c in abiertas[abiertas.lote == pid].itertuples():
            ax.barh(y, (c.cosecha_proy_max - c.ultima_obs).days, left=c.ultima_obs, height=0.46,
                    facecolor="none", edgecolor=C_PROY, hatch="////", lw=1.2)
            ax.barh(y, (c.cosecha_proy_max - c.cosecha_proy_min).days, left=c.cosecha_proy_min,
                    height=0.46, color=C_PROY, alpha=0.30, lw=0)
            ax.plot([c.cosecha_proy] * 2, [y - 0.30, y + 0.30], color=C_PROY, lw=2.4)
            ax.text(c.cosecha_proy_max + pd.Timedelta(days=5), y, f"{c.cosecha_proy:%d} {MESES[c.cosecha_proy.month - 1]}",
                    va="center", fontsize=10.8, color=C_PROY, fontweight="bold")

    hoy = df.ultima_obs.max()
    ax.axvline(hoy, color=TINTA, lw=1, ls=(0, (3, 2)))
    ax.text(hoy + pd.Timedelta(days=4), -0.62, f"último dato: {hoy:%d} {MESES[hoy.month - 1]} {hoy:%Y}", ha="left", va="center",
            fontsize=10.2, color=TINTA)
    ax.set_ylim(len(orden) - 0.4, -1.0)
    ax.set_yticks([])
    ax.set_xlim(df.emergencia.min() - pd.Timedelta(days=20), abiertas.cosecha_proy_max.max() + pd.Timedelta(days=45))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: f"{MESES[mdates.num2date(x).month - 1]}\n{mdates.num2date(x).year}"))
    ax.grid(axis="x", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.tick_params(colors=TENUE, labelsize=10.8, length=0)

    fig.suptitle("Del calendario observado a la cosecha proyectada: arroz en Chira y Tumbes",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=TINTA)
    fig.text(0.02, 0.875, f"{len(completas)} campañas completas en {completas.lote.nunique()} lotes: de la emergencia a la cosecha "
             f"pasan {med} días (mediana; rango {lo} a {hi}).\n"
             f"Prediciendo cada campaña con las demás el error medio es de {mae:.0f} días. "
             "Esa duración se suma a la campaña que acaba de emerger.",
             fontsize=12, color=TENUE)
    ax.legend(handles=[
        Patch(color=C_NDRE, alpha=0.85, label=f"Campaña observada (NDRE ≥ {UMBRAL:.2f})"),
        Line2D([], [], marker="v", ls="", color=TINTA, label="Pico de NDRE"),
        Patch(facecolor="none", edgecolor=C_PROY, hatch="////", label="Campaña en curso, tramo proyectado"),
        Patch(color=C_PROY, alpha=0.30, label="Ventana de cosecha (mín. a máx. observado)"),
        Line2D([], [], color=C_PROY, lw=2.4, label="Cosecha proyectada (mediana)")],
        loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3, frameon=False, fontsize=10.2, labelcolor=TINTA)
    fig.text(0.02, 0.012, "Sentinel-2 L2A, compuesto por píxel cada 10 días a 20 m, mediana del predio. Emergencia y cosecha: cruce de "
             f"NDRE = {UMBRAL:.2f} en la serie interpolada a paso diario. Proyección de calendario, no de rendimiento.",
             fontsize=9.6, color=TENUE)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.84, bottom=0.20)
    salida = RAIZ / "03_analisis" / "figuras" / "proyeccion_campanas_arroz.png"
    fig.savefig(salida, dpi=170, facecolor="white")
    print(f"✓ {salida}")


if __name__ == "__main__":
    main()
