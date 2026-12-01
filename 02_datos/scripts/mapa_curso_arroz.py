"""Mapa temático final para el curso "Python aplicado a los recursos naturales" (GEOCAJ-PERÚ).

Variable: número de campañas de arroz detectadas por píxel entre 2018 y 2026 en Yuracyacu y San Fernando
(Rioja, Alto Mayo, San Martín), a partir de compuestos quincenales de NDRE de Sentinel-2 L2A (20 m).
Reutiliza la detección de superficie_arroz.py (cruce de NDRE = 0.30, pico >= 0.50, 45 a 165 días,
máscara de doble campaña) y lee la caché local: no consume cuota de Copernicus.

    python 02_datos/scripts/mapa_curso_arroz.py [--salida 05_entregables/mapa_curso]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import estilo  # noqa: F401,E402
import superficie_arroz as sa  # noqa: E402

RAIZ = AQUI.parents[1]
DESDE, HASTA = "2017-12-25", "2026-09-24"
DISTRITOS = ["220809", "220807"]          # Yuracyacu, San Fernando
AZUL, TURQ, NARANJA = "#1B1F4B", "#0093A0", "#D4562F"
PALETA = ["#FFF3B0", "#F4B942", "#D4562F", "#8C2D19"]   # 2-5, 6-10, 11-15, 16+ campañas
CORTES = [2, 6, 11, 16]


def contar_campanas(carpeta: Path):
    """Campañas por píxel (con la máscara de doble campaña) y recuadro, desde la caché."""
    sa.RES = 20
    bbox = sa.bbox_utm(*sa.ZONAS["altomayo"]["bbox"])
    ancho, alto = sa.bbox_to_dimensions(bbox, resolution=20)
    fechas = pd.date_range(DESDE, HASTA, freq=f"{sa.PASO_DIAS}D")
    rutas = [sa.carpeta_cache("altomayo") / f"ndre_{q:%Y%m%d}.npy" for q in fechas]
    faltan = [r.name for r in rutas if not r.exists()]
    if faltan:
        raise SystemExit(f"Faltan {len(faltan)} capas en la caché (p. ej. {faltan[0]}); correr superficie_arroz.py antes.")
    comp, curso = [], []
    for f0 in range(0, alto, sa.FILAS_FRANJA):
        cubo = sa.franja(rutas, f0, f0 + sa.FILAS_FRANJA)
        c, e = sa.campanas_pixel(sa.interpolar(cubo), desplazamiento=f0 * ancho)
        comp.append(c)
        curso.append(e)
    eventos = [(np.concatenate([c[0] for c in comp]), np.concatenate([c[1] for c in comp]), False),
               (np.concatenate([e[0] for e in curso]), np.concatenate([e[1] for e in curso]), True)]
    riego = sa.mascara_doble(eventos, alto * ancho)
    n = np.zeros(alto * ancho, "int16")
    for idx, _, _ in eventos:
        n += np.bincount(idx[riego[idx]], minlength=alto * ancho).astype("int16")
    # Fondo: mediana del NDRE de todos los compuestos (contexto de vegetación), cada tres capas
    fondo = np.nanmedian(np.stack([sa.leer_capa(r)[::2, ::2] for r in rutas[::3]]), axis=0)
    return n.reshape(alto, ancho), fondo, bbox, (alto, ancho)


def barra_escala(ax, x0, y0, largo_km, alto_m=350):
    """Barra de escala alternada negro/blanco en coordenadas del mapa (metros)."""
    paso = largo_km * 1000 / 4
    for k in range(4):
        ax.add_patch(Rectangle((x0 + k * paso, y0), paso, alto_m, fc="black" if k % 2 == 0 else "white",
                               ec="black", lw=0.8, zorder=12))
    for k in range(5):
        ax.text(x0 + k * paso, y0 + alto_m * 1.8, f"{k * largo_km / 4:g}", ha="center", va="bottom", fontsize=11, zorder=12)
    ax.text(x0 + 4 * paso + 450, y0 + alto_m / 2, "km", ha="left", va="center", fontsize=11, zorder=12)


def flecha_norte(ax, x, y, alto):
    ax.annotate("", xy=(x, y + alto), xytext=(x, y), zorder=12,
                arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=1.0", lw=2.4, color="black"))
    ax.text(x, y + alto * 1.06, "N", ha="center", va="bottom", fontsize=20, fontweight="bold", zorder=12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "05_entregables" / "mapa_curso"))
    ap.add_argument("--logo", default=str(RAIZ / "05_entregables" / "mapa_curso" / "logo_geocaj.png"))
    ap.add_argument("--autor", default="Jonathan Rosas")
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    cache_npz = salida / "campanas_por_pixel.npz"
    if cache_npz.exists():
        z = np.load(cache_npz)
        n, fondo, caja, forma = z["n"], z["fondo"], z["caja"], tuple(z["forma"])
        epsg = int(z["epsg"])
    else:
        n, fondo, bbox, forma = contar_campanas(salida)
        caja, epsg = np.array([bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y]), int(bbox.crs.epsg)
        np.savez_compressed(cache_npz, n=n, fondo=fondo, caja=caja, forma=np.array(forma), epsg=epsg)
    x0, y0, x1, y1 = caja
    sa.RES = 20
    dentro = sa.mascara_distritos(DISTRITOS, sa.bbox_utm(*sa.ZONAS['altomayo']['bbox']), forma)[0] > 0
    n = np.where(dentro, n, 0)
    ext = [x0, x1, y0, y1]
    ha_pix = 0.04

    # Límites distritales (INEI) en UTM
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    gj = json.loads((RAIZ / "02_datos/procesados/geo/peru_distrital_simple.geojson").read_text(encoding="utf-8"))
    dist = []
    for f in gj["features"]:
        if not f.get("geometry"):
            continue
        g = shp_transform(tr.transform, shape(f["geometry"]))
        if g.intersects(box(x0, y0, x1, y1)):
            dist.append((f["properties"]["IDDIST"], f["properties"]["NOMBDIST"], g))
    dep = json.loads((RAIZ / "02_datos/procesados/geo/peru_departamental_simple.geojson").read_text(encoding="utf-8"))

    # ---- Lienzo A4 horizontal a 200 ppp
    W, H = 16.54, 11.69
    fig = plt.figure(figsize=(W, H), dpi=200)
    fig.patch.set_facecolor("white")
    ax_m = fig.add_axes([0.065, 0.085, 0.58, 0.82])
    ax_m.set_facecolor("#E9EEF0")

    # Fondo de vegetación (mediana de NDRE) en grises claros y arroz encima
    ax_m.imshow(fondo, extent=ext, origin="upper", cmap="Greys", vmin=-0.1, vmax=0.9, alpha=0.55, zorder=1,
                interpolation="bilinear")
    clases = np.where(n >= CORTES[0], np.digitize(n, CORTES[1:]), np.nan)       # 0..3
    cmap = ListedColormap(PALETA)
    ax_m.imshow(clases, extent=ext, origin="upper", cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
                interpolation="nearest", zorder=3)
    for iddist, nombre, g in dist:
        es_obj = iddist in DISTRITOS
        geoms = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in geoms:
            xs, ys = p.exterior.xy
            ax_m.plot(xs, ys, color=AZUL if es_obj else "#6B7280", lw=2.4 if es_obj else 1.0,
                      ls="-" if es_obj else (0, (5, 3)), zorder=6)
        c = g.representative_point()
        if x0 < c.x < x1 and y0 < c.y < y1:
            ax_m.text(c.x, c.y, nombre.title(), fontsize=13 if es_obj else 10, fontweight="bold" if es_obj else "normal",
                      color=AZUL if es_obj else "#4B5563", ha="center", va="center", zorder=9,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax_m.set_xlim(x0, x1)
    ax_m.set_ylim(y0, y1)
    ax_m.set_aspect("equal")
    ax_m.ticklabel_format(style="plain")
    ax_m.tick_params(labelsize=11, length=4)
    ax_m.grid(True, color="#9CA3AF", lw=0.6, ls=(0, (2, 3)), alpha=0.8, zorder=2)
    ax_m.set_xlabel(f"Este (m), WGS 84 / UTM zona {'18S' if epsg == 32718 else epsg}", fontsize=12)
    ax_m.set_ylabel("Norte (m)", fontsize=12)
    for s in ax_m.spines.values():
        s.set_linewidth(1.6)
    barra_escala(ax_m, x0 + 1200, y0 + 900, 8)
    flecha_norte(ax_m, x1 - 1500, y1 - 3600, 2000)

    # ---- Columna derecha
    # Inserto de ubicación
    ax_i = fig.add_axes([0.665, 0.56, 0.31, 0.34])
    ax_i.set_facecolor("#DCEBF5")
    tr_pe = Transformer.from_crs("EPSG:4326", "EPSG:32718", always_xy=True)
    for f in dep["features"]:
        g = shp_transform(tr_pe.transform, shape(f["geometry"]))
        sm = f["properties"]["NOMBDEP"] == "SAN MARTIN" or f["properties"]["NOMBDEP"] == "SAN MARTÍN"
        for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            xs, ys = p.exterior.xy
            ax_i.fill(xs, ys, fc="#F1B27F" if sm else "#F4F4F0", ec="#6B7280", lw=0.5)
    ax_i.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=NARANJA, lw=2.2, zorder=10))
    ax_i.annotate("Alto Mayo\n(área de estudio)", xy=(x0, y1), xytext=(x0 - 520000, y1 + 380000), fontsize=11, color=NARANJA,
                  fontweight="bold", arrowprops=dict(arrowstyle="-", color=NARANJA, lw=1.2), ha="center")
    ax_i.set_aspect("equal")
    ax_i.set_xlim(150000, 1200000)
    ax_i.set_ylim(8200000, 10050000)
    ax_i.set_xticks([])
    ax_i.set_yticks([])
    ax_i.set_title("Mapa de ubicación: Perú", fontsize=15, fontweight="bold", color=AZUL, pad=4)
    ax_i.text(0.97, 0.03, "WGS 84 / UTM 18S", transform=ax_i.transAxes, fontsize=9, ha="right", color="#374151")
    for s in ax_i.spines.values():
        s.set_linewidth(1.2)

    # Leyenda
    ax_l = fig.add_axes([0.665, 0.335, 0.31, 0.215])
    ax_l.axis("off")
    ax_l.text(0, 0.97, "Leyenda", fontsize=16, fontweight="bold", color=AZUL, va="top")
    ax_l.text(0, 0.84, "Campañas de arroz detectadas por píxel, 2018-2026", fontsize=11.5, va="top")
    etiquetas = ["2 a 5 campañas", "6 a 10 campañas", "11 a 15 campañas", "16 o más campañas"]
    handles = [Patch(fc=c, ec="#6B7280", lw=0.5) for c in PALETA]
    handles += [Patch(fc="white", ec=AZUL, lw=2.0), Patch(fc="white", ec="#6B7280", lw=1.0, ls="--"), Patch(fc="#BDBDBD", ec="none")]
    etiquetas += ["Distritos de estudio (Yuracyacu, San Fernando)", "Otros distritos (INEI)", "Fondo: mediana de NDRE 2018-2026 (más oscuro = más vegetación)"]
    ax_l.legend(handles, etiquetas, loc="lower left", bbox_to_anchor=(0, 0), frameon=False, fontsize=11.5, labelspacing=0.55,
                handlelength=2.2)

    # Texto de apoyo
    tot = int((n > 0).sum()) * ha_pix
    import textwrap
    ax_t = fig.add_axes([0.665, 0.20, 0.31, 0.125])
    ax_t.axis("off")
    texto = ("Elaborado con Python (rasterio, numpy, pandas, matplotlib, sentinelhub) sobre compuestos quincenales de NDRE "
             "de Sentinel-2 L2A. Un píxel de 20 m suma una campaña cada vez que su NDRE sube de 0.30, alcanza 0.50 y vuelve "
             "a bajar de 0.30 en 45 a 165 días; solo se retienen los píxeles con dos ciclos en 24 meses o menos, que es la "
             f"firma del arroz bajo riego en Alto Mayo. Área con arroz detectado dentro de los dos distritos: {tot:,.0f} ha. "
             "Dos campañas por año equivalen a unas 16 en el periodo.")
    ax_t.text(0, 1, textwrap.fill(texto, 78), fontsize=10.5, va="top", linespacing=1.35)

    # Cuadro de rótulo
    ax_r = fig.add_axes([0.665, 0.085, 0.31, 0.105])
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    for s in ax_r.spines.values():
        s.set_linewidth(1.4)
    ax_r.plot([0, 1], [0.5, 0.5], color="black", lw=0.8)
    ax_r.plot([0.70, 0.70], [0, 0.5], color="black", lw=0.8)
    ax_r.text(0.02, 0.97, "PYTHON APLICADO A LOS RECURSOS NATURALES", fontsize=12, fontweight="bold", color=AZUL, va="top")
    ax_r.text(0.02, 0.74, "Arroz en Alto Mayo (Yuracyacu y San Fernando, Rioja, San Martín):\n"
                          "campañas detectadas por píxel con NDRE Sentinel-2, 2018-2026", fontsize=10.5, va="top", linespacing=1.3)
    ax_r.text(0.02, 0.45, f"Autor: {args.autor}", fontsize=10.5, va="top")
    fig.canvas.draw()
    ancho_in = ax_m.get_window_extent().width / fig.dpi
    escala = round((x1 - x0) / (ancho_in * 0.0254) / 1000) * 1000
    ax_r.text(0.02, 0.22, f"Datum: WGS 84 / UTM 18S (EPSG:32718)   Escala 1:{escala:,.0f}".replace(",", " ")
              + " (A4 horizontal)", fontsize=10, va="top")
    logo = Path(args.logo)
    if logo.exists():
        ax_g = fig.add_axes([0.665 + 0.31 * 0.705, 0.088, 0.31 * 0.285, 0.105 * 0.47])
        ax_g.imshow(Image.open(logo))
        ax_g.axis("off")

    # Título y fuente
    fig.text(0.03, 0.972, "Campañas de arroz detectadas por satélite en Alto Mayo, San Martín (2018-2026)",
             fontsize=24, fontweight="bold", color=AZUL, va="top")
    fig.text(0.045, 0.026,
             "Fuente: Sentinel-2 L2A (ESA/Copernicus), compuestos quincenales de NDRE (bandas B05 y B8A, máscara SCL) procesados vía "
             "Copernicus Data Space; límites distritales INEI. Sistema de coordenadas: WGS 84 / UTM zona 18S. Elaboración propia.",
             fontsize=10.5, color="#374151", va="bottom")
    fig.add_artist(Rectangle((0.012, 0.012), 0.976, 0.976, transform=fig.transFigure, fill=False, ec="black", lw=2.0))

    for ext_ in ("png", "jpg"):
        ruta = salida / f"mapa_arroz_alto_mayo.{ext_}"
        fig.savefig(ruta, dpi=200, **({"pil_kwargs": {"quality": 95}} if ext_ == "jpg" else {}))
        print("Guardado", ruta)


if __name__ == "__main__":
    main()
