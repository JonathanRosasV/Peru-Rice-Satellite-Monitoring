"""
Contraste con la estadística distrital del MIDAGRI (siembras, cosechas y superficie verde de arroz
por distrito y mes, 2018 a 2026), extraída con extraer_dinamica_midagri.py.

  1. Calendario. Fecha media (ponderada por hectáreas) de las siembras y de las cosechas de cada
     campaña en los distritos de los lotes, frente a la mediana de la emergencia y del fin de
     campaña que el satélite midió en esos lotes (campanas_arroz_historico.csv). El desfase
     siembra-emergencia y cosecha-fin es lo que permite traducir una fecha satelital a la fecha
     que maneja la estadística.
  2. Superficie. Hectáreas sembradas por semestre en el distrito frente a las hectáreas que el
     satélite ve emerger dentro del mismo límite distrital (superficie_arroz.py --zonas
     distritos_chira distrito_corrales --sufijo _distritos).

Semestres: siembras de julio a diciembre (campaña chica) y de enero a junio (campaña grande);
para el satélite, emergencias del 16-jul al 15-ene y del 16-ene al 15-jul.

Salidas: 02_datos/procesados/midagri_arroz_distritos_piloto.csv,
         03_analisis/tablas/contraste_calendario_midagri.csv, contraste_superficie_midagri.csv,
         03_analisis/figuras/contraste_midagri.png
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

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(__file__).resolve().parents[2]
TINTA, TENUE, TEAL, NARANJA, REJILLA = "#1B1F4B", "#6B7280", "#0093A0", "#D4562F", "#E5E7EB"
GRUPOS = {
    "Marcavelica e Ignacio Escudero": {"dpto": "PIURA", "dist": ["MARCAVELICA", "IGNACIO ESCUDERO"],
                                       "zona_lotes": "Chira, Piura", "zona_sat": "distritos_chira"},
    "Corrales": {"dpto": "TUMBES", "dist": ["CORRALES"],
                 "zona_lotes": "Corrales, Tumbes", "zona_sat": "distrito_corrales"},
}


def semestre(fecha: pd.Series, corrimiento_dias=0) -> pd.Series:
    f = fecha - pd.Timedelta(days=corrimiento_dias)
    return f.dt.year.astype(str) + "-" + np.where(f.dt.month >= 7, "2", "1")


def oficial() -> pd.DataFrame:
    d = pd.read_csv(RAIZ / "02_datos" / "crudos" / "midagri_arroz_distrital.csv", low_memory=False)
    filas = []
    for grupo, g in GRUPOS.items():
        s = d[(d.Dpto == g["dpto"]) & d.Dist.isin(g["dist"])]
        m = s.groupby(["ANHO", "MES"])[["SIEMBRAS (ha)", "COSECHAS (ha)", "SUP VERDE (ha)", "PRODUCCION (t)"]].sum().reset_index()
        m.insert(0, "grupo", grupo)
        filas.append(m)
    o = pd.concat(filas, ignore_index=True)
    o.columns = ["grupo", "anio", "mes", "siembras_ha", "cosechas_ha", "sup_verde_ha", "produccion_t"]
    o["fecha"] = pd.to_datetime(dict(year=o.anio, month=o.mes, day=15))     # mitad del mes
    return o


def fecha_media(fechas: pd.Series, pesos: pd.Series):
    if pesos.sum() <= 0:
        return pd.NaT
    ref = fechas.min()
    return ref + pd.Timedelta(days=float(np.average((fechas - ref).dt.days, weights=pesos)))


def calendario(o: pd.DataFrame) -> pd.DataFrame:
    lotes = pd.read_csv(RAIZ / "03_analisis" / "tablas" / "campanas_arroz_historico.csv", parse_dates=["emergencia", "cosecha"])
    lotes = lotes[lotes.cosecha.notna() & lotes.dias_a_cosecha.between(45, 165)]
    lotes["sem"] = semestre(lotes.emergencia, 15)
    filas = []
    for grupo, g in GRUPOS.items():
        og = o[o.grupo == grupo].copy()
        og["sem_siembra"] = semestre(og.fecha)
        # Las cosechas de mayo a julio son de la campaña sembrada en enero-marzo y las de noviembre a enero,
        # de la sembrada en julio-setiembre: restando cuatro meses caen en el semestre de su siembra
        og["sem_cosecha"] = semestre(og.fecha - pd.DateOffset(months=4))
        lg = lotes[lotes.zona == g["zona_lotes"]]
        for sem, l in lg.groupby("sem"):
            s, c = og[og.sem_siembra == sem], og[og.sem_cosecha == sem]
            f_s, f_c = fecha_media(s.fecha, s.siembras_ha), fecha_media(c.fecha, c.cosechas_ha)
            e, fin = l.emergencia.median(), l.cosecha.median()
            filas.append({"grupo": grupo, "semestre": sem, "lotes": len(l),
                          "siembra_oficial": f_s, "emergencia_satelite": e,
                          "dias_siembra_a_emergencia": (e - f_s).days if pd.notna(f_s) else np.nan,
                          "cosecha_oficial": f_c, "fin_campana_satelite": fin,
                          "dias_fin_a_cosecha": (f_c - fin).days if pd.notna(f_c) else np.nan})
    return pd.DataFrame(filas)


def superficie(o: pd.DataFrame) -> pd.DataFrame | None:
    ruta = RAIZ / "03_analisis" / "superficie_arroz" / "superficie_por_quincena_distritos.csv"
    if not ruta.exists():
        return None
    sa = pd.read_csv(ruta, parse_dates=["emergencia"])
    sa["sem"] = semestre(sa.emergencia, 15)
    filas = []
    for grupo, g in GRUPOS.items():
        og = o[o.grupo == grupo].copy()
        og["sem"] = semestre(og.fecha)
        of = og.groupby("sem").agg(siembras_oficial_ha=("siembras_ha", "sum"), ultimo_mes=("fecha", "max"))
        z = sa[sa.zona == g["zona_sat"]]
        st = z.groupby("sem").agg(satelite_arroz_ha=("ha_ciclo_e_inundacion", "sum"), satelite_ciclo_ndre_ha=("ha_ciclo_riego", "sum"), satelite_sin_mascara_ha=("ha_ciclo_ndre", "sum"))
        abierta = z[z.estado == "en curso"].groupby("sem").ha_ciclo_riego.sum()
        st["en_curso"] = abierta.reindex(st.index).fillna(0) > 0.5 * st.satelite_ciclo_ndre_ha
        t = st.join(of, how="left").reset_index()
        # El primer semestre satelital solo vale si la ventana lo cubre desde su inicio
        inicio = pd.to_datetime(t["sem"].str[:4] + np.where(t["sem"].str[-1] == "1", "-01-16", "-07-16"))
        t = t[inicio >= sa.emergencia.min() - pd.Timedelta(days=16)]
        t.insert(0, "grupo", grupo)
        # Estimador principal: píxeles con ciclo de NDRE de arroz (acierta 95 a 100% de los lotes conocidos en
        # cada campaña). El que exige además inundación en el radar se conserva como referencia: confirma
        # menos de la mitad de esos mismos lotes.
        t = t.rename(columns={"satelite_arroz_ha": "satelite_ciclo_e_inundacion_ha"})
        t["razon_ndre_oficial"] = (t.satelite_ciclo_ndre_ha / t.siembras_oficial_ha).round(2)
        t["razon_inundacion_oficial"] = (t.satelite_ciclo_e_inundacion_ha / t.siembras_oficial_ha).round(2)
        # Un semestre oficial con meses aún sin reportar no es comparable
        # (las siembras de arroz terminan en abril y en octubre: basta que la base llegue hasta ahí)
        fin_sem = pd.to_datetime(t["sem"].str[:4] + np.where(t["sem"].str[-1] == "1", "-04-15", "-10-15"))
        t["oficial_completo"] = o[o.grupo == grupo].fecha.max() >= fin_sem
        t.loc[~t.oficial_completo, ["razon_ndre_oficial", "razon_inundacion_oficial"]] = np.nan
        filas.append(t)
    return pd.concat(filas, ignore_index=True)


def figura(o: pd.DataFrame, cal: pd.DataFrame, sup: pd.DataFrame | None) -> None:
    fig, ejes = plt.subplots(2, 2, figsize=(14.5, 7.6), gridspec_kw={"width_ratios": [2.4, 1]})
    lotes = pd.read_csv(RAIZ / "03_analisis" / "tablas" / "campanas_arroz_historico.csv", parse_dates=["emergencia", "cosecha"])
    for fila, (grupo, g) in enumerate(GRUPOS.items()):
        ax, og = ejes[fila, 0], o[(o.grupo == grupo) & (o.fecha >= "2018-01-01")]
        ax.bar(og.fecha, og.siembras_ha, width=24, color=TINTA, alpha=0.85, label="siembras (MIDAGRI)")
        ax.bar(og.fecha, -og.cosechas_ha, width=24, color=TENUE, alpha=0.55, label="cosechas (MIDAGRI), hacia abajo")
        lg = lotes[lotes.zona == g["zona_lotes"]]
        tope = og.siembras_ha.max()
        ax.plot(lg.emergencia, np.full(len(lg), tope * 1.12), "|", color=TEAL, ms=11, mew=1.6, label="emergencia de un lote (satélite)")
        fin = lg.cosecha.dropna()
        ax.plot(fin, np.full(len(fin), -tope * 1.12), "|", color=NARANJA, ms=11, mew=1.6, label="fin de campaña de un lote (satélite)")
        ax.axhline(0, color=TINTA, lw=0.8)
        ax.set_title(f"{grupo}: calendario oficial y calendario observado", fontsize=13.2, color=TINTA, loc="left", weight="bold")
        ax.set_ylabel("Hectáreas por mes", color=TINTA)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):,.0f}".replace(",", " ")))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(pd.Timestamp("2018-01-01"), pd.Timestamp("2026-12-31"))
        if fila == 0:
            ax.legend(frameon=False, fontsize=9.6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.07))

        bx = ejes[fila, 1]
        if sup is not None and (sup.grupo == grupo).any():
            t = sup[sup.grupo == grupo]
            x = np.arange(len(t))
            oficial_ha = t.siembras_oficial_ha.where(t.oficial_completo)
            bx.bar(x - 0.27, oficial_ha, width=0.27, color=TINTA, alpha=0.85, label="sembrado (MIDAGRI)")
            bx.bar(x, t.satelite_ciclo_ndre_ha, width=0.27, color=np.where(t.en_curso, NARANJA, TEAL), label="ciclo de NDRE en tierra bajo riego (satélite)")
            bx.bar(x + 0.27, t.satelite_ciclo_e_inundacion_ha, width=0.27, color="#9CCFD4", label="ciclo + inundación en radar")
            bx.set_xticks(x)
            bx.set_xticklabels([f"{s[:4]}\n{'ene-jun' if s[-1] == '1' else 'jul-dic'}" for s in t["sem"]], fontsize=10.2)
            bx.set_title("Superficie por campaña en el distrito (ha)", fontsize=13.2, color=TINTA, loc="left", weight="bold")
            if fila == 0:
                bx.legend(frameon=False, fontsize=9.6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
        else:
            bx.axis("off")
        for a in (ax, bx):
            a.grid(axis="y", color=REJILLA)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    fig.suptitle("Arroz: la estadística distrital del MIDAGRI frente a lo que mide el satélite", x=0.01, ha="left",
                 fontsize=16.2, weight="bold", color=TINTA)
    fig.text(0.01, 0.01, "Izquierda: siembras y cosechas mensuales del distrito; las marcas son los lotes seguidos por satélite. "
             "Derecha: naranja = campaña en curso (piso) o aún sin dato oficial.\nFuente: MIDAGRI (base distrital) y Sentinel-2 y Sentinel-1.",
             fontsize=10.2, color=TENUE)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(RAIZ / "03_analisis" / "figuras" / "contraste_midagri.png", dpi=140)
    plt.close(fig)


def main() -> None:
    o = oficial()
    o.drop(columns="fecha").to_csv(RAIZ / "02_datos" / "procesados" / "midagri_arroz_distritos_piloto.csv", index=False)
    cal = calendario(o)
    cal.to_csv(RAIZ / "03_analisis" / "tablas" / "contraste_calendario_midagri.csv", index=False, date_format="%Y-%m-%d")
    print(cal.to_string(index=False, formatters={c: (lambda v: "" if pd.isna(v) else f"{v:%Y-%m-%d}") for c in
                                                 ["siembra_oficial", "emergencia_satelite", "cosecha_oficial", "fin_campana_satelite"]}))
    for grupo, c in cal.groupby("grupo"):
        print(f"\n{grupo}: siembra a emergencia, mediana {c.dias_siembra_a_emergencia.median():.0f} d "
              f"(de {c.dias_siembra_a_emergencia.min():.0f} a {c.dias_siembra_a_emergencia.max():.0f}); "
              f"fin de campaña a cosecha, mediana {c.dias_fin_a_cosecha.median():.0f} d "
              f"(de {c.dias_fin_a_cosecha.min():.0f} a {c.dias_fin_a_cosecha.max():.0f})")
    sup = superficie(o)
    if sup is not None:
        sup.to_csv(RAIZ / "03_analisis" / "tablas" / "contraste_superficie_midagri.csv", index=False, date_format="%Y-%m-%d")
        print("\n" + sup.to_string(index=False))
    figura(o, cal, sup)


if __name__ == "__main__":
    main()
