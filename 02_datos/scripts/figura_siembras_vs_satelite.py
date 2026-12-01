"""
Contraste entre la estadística oficial de siembras de arroz (MIDAGRI, por región y mes) y la
superficie que el satélite ve emerger en los recuadros de demostración.

No son la misma cosa y la figura no pretende que lo sean: la cifra oficial es de toda la región
(Piura, Tumbes) y la satelital es de un recuadro de 6 826 ha del Chira y otro de 900 ha en Corrales.
Lo que sí se puede comparar es (1) el calendario, con el desfase esperable entre la siembra que
reporta el agricultor y la emergencia que ve el satélite, y (2) el cambio entre un año y el
siguiente para la misma campaña, que no depende de la escala.

Semestres. Oficial: siembras de julio a diciembre y de enero a junio (julio se cuenta con la
campaña que empieza, no con el año agrícola que cierra). Satélite: emergencias del 16 de julio al
15 de enero y del 16 de enero al 15 de julio, es decir, los mismos semestres corridos quince días.

Entradas: 02_datos/procesados/siembras_siea_arroz.csv (siembras_siea.py) y
          03_analisis/superficie_arroz/superficie_por_quincena.csv (superficie_arroz.py)
Salidas:  03_analisis/figuras/siembras_vs_satelite.png y 03_analisis/tablas/siembras_vs_satelite.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(__file__).resolve().parents[2]
TINTA, TENUE, TEAL, NARANJA, REJILLA = "#1B1F4B", "#6B7280", "#0093A0", "#D4562F", "#E5E7EB"
PARES = [("Piura", "chira", "Piura (región, MIDAGRI)", "Recuadro del Chira, 6 826 ha (satélite)"),
         ("Tumbes", "tumbes", "Tumbes (región, MIDAGRI)", "Recuadro de Corrales, 900 ha (satélite)")]


def oficial() -> pd.DataFrame:
    d = pd.read_csv(RAIZ / "02_datos" / "procesados" / "siembras_siea_arroz.csv")
    anio0 = d.campana.str[:4].astype(int)
    d["fecha"] = pd.to_datetime(dict(year=anio0 + (d.mes < 8), month=d.mes, day=1))
    d["semestre"] = d.fecha.dt.year.astype(str) + "-" + (1 + (d.fecha.dt.month >= 7)).astype(str)
    return d.dropna(subset=["ha_mes"])


def satelite() -> pd.DataFrame:
    s = pd.read_csv(RAIZ / "03_analisis" / "superficie_arroz" / "superficie_por_quincena.csv", parse_dates=["emergencia"])
    corrida = s.emergencia - pd.Timedelta(days=15)          # semestres corridos quince días
    s["semestre"] = corrida.dt.year.astype(str) + "-" + (1 + (corrida.dt.month >= 7)).astype(str)
    return s


def main() -> None:
    of, sa = oficial(), satelite()
    desde = sa.emergencia.min() - pd.Timedelta(days=45)
    fig, ejes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    filas = []
    for col, (region, zona, t_of, t_sa) in enumerate(PARES):
        o = of[(of.region == region) & (of.fecha >= desde)]
        z = sa[sa.zona == zona]
        ax = ejes[0, col]
        ax.bar(o.fecha + pd.Timedelta(days=14), o.ha_mes, width=26, color=TINTA, alpha=0.85)
        ax.set_title(t_of, fontsize=13.2, color=TINTA, loc="left", weight="bold")
        ax.set_ylabel("Hectáreas sembradas en el mes", color=TINTA)
        ult = of[of.region == region].fecha.max()
        ax.axvspan(ult + pd.offsets.MonthEnd(1), sa.emergencia.max() + pd.Timedelta(days=20), color=NARANJA, alpha=0.08, lw=0)
        ax.text(ult + pd.offsets.MonthEnd(1) + pd.Timedelta(days=4), ax.get_ylim()[1] * 0.92, "aún sin\ndato oficial",
                fontsize=10.2, color=NARANJA, va="top")
        bx = ejes[1, col]
        g = z.groupby(["emergencia", "estado"]).ha_ciclo_ndre.sum().unstack(fill_value=0)
        comp = g.get("completa", pd.Series(0, index=g.index))
        bx.bar(g.index + pd.Timedelta(days=7), comp, width=13, color=TEAL, label="campaña completa")
        bx.bar(g.index + pd.Timedelta(days=7), g.get("en curso", 0), bottom=comp, width=13, color=NARANJA, label="en curso")
        bx.set_title(t_sa, fontsize=13.2, color=TINTA, loc="left", weight="bold")
        bx.set_ylabel("Hectáreas que emergen (15 días)", color=TINTA)
        bx.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        bx.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        if col == 0:
            bx.legend(frameon=False, fontsize=10.2, loc="upper left")
        for a in (ax, bx):
            a.grid(axis="y", color=REJILLA)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)

        # La tabla usa toda la serie oficial (la figura solo la ventana del satélite)
        so = of[of.region == region].groupby("semestre").agg(ha_oficial=("ha_mes", "sum"), meses=("ha_mes", "size"))
        ss = z.groupby("semestre").agg(ha_satelite=("ha_ciclo_ndre", "sum"))
        # "En curso" si más de la mitad de la superficie del semestre sigue sin caer bajo el umbral
        abierta = z[z.estado == "en curso"].groupby("semestre").ha_ciclo_ndre.sum()
        ss["en_curso"] = abierta.reindex(ss.index).fillna(0) > 0.5 * ss.ha_satelite
        t = so.join(ss, how="outer").reset_index()
        t.insert(0, "region", region)
        filas.append(t)

    tabla = pd.concat(filas, ignore_index=True)
    # Un semestre oficial solo es comparable si están sus seis meses; uno satelital, si la ventana lo cubre entero
    tabla["oficial_completo"] = tabla.meses == 6
    primero = sa.emergencia.min()
    inicio_sem = pd.to_datetime(tabla.semestre.str[:4] + tabla.semestre.str[-1].map({"1": "-01-16", "2": "-07-16"}))
    tabla["satelite_completo"] = (inicio_sem >= primero - pd.Timedelta(days=16)) & ~tabla.en_curso.fillna(True).astype(bool)
    for c_in, c_out, ok in [("ha_oficial", "var_oficial_pct", "oficial_completo"), ("ha_satelite", "var_satelite_pct", "satelite_completo")]:
        tabla[c_out] = float("nan")
        for (reg, sem), g in tabla.groupby(["region", tabla.semestre.str[-1]]):
            g = g.sort_values("semestre")
            v = g[c_in].where(g[ok])
            tabla.loc[g.index, c_out] = (100 * (v / v.shift(1) - 1)).round(1)
    tabla = tabla.sort_values(["region", "semestre"])
    tabla.to_csv(RAIZ / "03_analisis" / "tablas" / "siembras_vs_satelite.csv", index=False)
    print(tabla.round(0).to_string(index=False))

    fig.suptitle("Arroz: lo que el agricultor declara sembrar y lo que el satélite ve emerger", x=0.01, ha="left",
                 fontsize=16.2, weight="bold", color=TINTA)
    fig.text(0.01, 0.01, "Arriba: superficie sembrada por mes, diferencia entre acumulados de boletines consecutivos de El Agro en Cifras (MIDAGRI-SIEA). "
             "Abajo: píxeles de 20 m con ciclo de NDRE de arroz (cruza 0.30, llega a 0.50 y cae en 45 a 165 días), por fecha de emergencia.\n"
             "Las escalas no son comparables (región frente a recuadro); sí lo son el calendario y la variación entre años.",
             fontsize=10.2, color=TENUE)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(RAIZ / "03_analisis" / "figuras" / "siembras_vs_satelite.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
