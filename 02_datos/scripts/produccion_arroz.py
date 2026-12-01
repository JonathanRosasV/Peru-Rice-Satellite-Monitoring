"""
De la superficie a la producción: ¿la superficie de arroz que ve el satélite sirve para anticipar
la producción que registrará la estadística?

Con el conteo por píxel de 2018 a 2026 dentro del límite distrital (superficie_arroz.py --sin_radar
--desde 2017-12-25) y la base distrital del MIDAGRI se hacen tres ejercicios, todos fuera de la
muestra (para cada campaña solo se usa información de campañas anteriores):

  1. Superficie. Razón entre hectáreas emergidas (satélite) y sembradas (MIDAGRI) por campaña, y
     si sus variaciones entre años van en la misma dirección.
  2. Producción. Tres proyecciones de la producción de cada campaña, comparadas con la registrada:
       ingenua    = producción de la misma campaña del año anterior;
       satélite   = superficie satelital x factor de calibración x rendimiento reciente, donde el
                    factor (oficial / satélite) y el rendimiento son medias de las cuatro campañas
                    anteriores del mismo semestre;
       referencia = superficie sembrada OFICIAL x rendimiento reciente (no disponible a tiempo:
                    es el techo de lo que puede lograrse conociendo el área sin error).
  3. Calendario de cosecha. Perfil mensual de la cosecha que se deduce de las fechas de emergencia
     por píxel (emergencia + duración mediana + desfase fin-cosecha) frente al perfil mensual de
     las cosechas registradas.

Salidas: 03_analisis/tablas/produccion_arroz_campanas.csv, produccion_arroz_errores.csv,
         perfil_cosecha_arroz.csv y 03_analisis/figuras/produccion_arroz.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import estilo  # noqa: F401  (tipografía común del proyecto: Barlow Condensed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(__file__).resolve().parents[2]
HIST = RAIZ / "03_analisis" / "superficie_arroz" / "historico"
TINTA, TENUE, TEAL, NARANJA, REJILLA = "#1B1F4B", "#6B7280", "#0093A0", "#D4562F", "#E5E7EB"
GRUPOS = {"Marcavelica e Ignacio Escudero": ("distritos_chira", "superficie_por_quincena_chira.csv",
                                             {"1": 91 + 10, "2": 100 + 10}),
          "Corrales": ("distrito_corrales", "superficie_por_quincena_corrales.csv", {"1": 88 + 14, "2": 87 + 14})}
VENTANA = 4          # campañas anteriores del mismo semestre para calibrar factor y rendimiento
PRIMER_SEM = "2018-2"  # el primer semestre completo de la ventana satelital


def sem(fecha: pd.Series, corrimiento=0) -> pd.Series:
    f = fecha - pd.Timedelta(days=corrimiento)
    return f.dt.year.astype(str) + "-" + np.where(f.dt.month >= 7, "2", "1")


def oficial() -> pd.DataFrame:
    o = pd.read_csv(RAIZ / "02_datos" / "procesados" / "midagri_arroz_distritos_piloto.csv")
    o["fecha"] = pd.to_datetime(dict(year=o.anio, month=o.mes, day=15))
    o["sem_siembra"] = sem(o.fecha)
    o["sem_cosecha"] = sem(o.fecha - pd.DateOffset(months=4))      # cosechas de may-jul -> campaña de ene-jun
    return o


def campanas(o: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for grupo, (zona, archivo, _) in GRUPOS.items():
        og = o[o.grupo == grupo]
        a = og.groupby("sem_siembra").siembras_ha.sum().rename("sembrado_ha")
        b = og.groupby("sem_cosecha").agg(cosechado_ha=("cosechas_ha", "sum"), produccion_t=("produccion_t", "sum"),
                                         ultima_cosecha=("fecha", "max"))
        s = pd.read_csv(HIST / archivo, parse_dates=["emergencia"])
        s["sem"] = sem(s.emergencia, 15)
        c = s.groupby("sem").ha_ciclo_riego.sum().rename("satelite_ha")
        abierta = s[s.estado == "en curso"].groupby("sem").ha_ciclo_riego.sum()
        t = pd.concat([a, b, c], axis=1).sort_index()
        t["en_curso"] = abierta.reindex(t.index).fillna(0) > 0.5 * t.satelite_ha
        t = t[(t.index >= PRIMER_SEM) & t.satelite_ha.notna()]
        t.insert(0, "grupo", grupo)
        # Una campaña está cerrada en la estadística si ya pasó su último mes habitual de cosecha (julio o enero)
        fin_cosecha = pd.to_datetime([f"{int(i[:4]) + (i[-1] == '2')}-{'07' if i[-1] == '1' else '01'}-15" for i in t.index])
        t["oficial_cerrada"] = fin_cosecha <= o[o.grupo == grupo].fecha.max()
        t.loc[~t.oficial_cerrada, ["cosechado_ha", "produccion_t"]] = np.nan
        t["rend_t_ha"] = t.produccion_t / t.cosechado_ha
        t["razon_sat_oficial"] = t.satelite_ha / t.sembrado_ha
        filas.append(t.reset_index(names="semestre"))
    return pd.concat(filas, ignore_index=True)


def proyecciones(t: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for grupo, g in t.groupby("grupo"):
        for tipo in ("1", "2"):
            h = g[g.semestre.str[-1] == tipo].sort_values("semestre").reset_index(drop=True)
            for k in range(len(h)):
                r, prev = h.loc[k], h.loc[:k - 1][h.loc[:k - 1].oficial_cerrada & ~h.loc[:k - 1].en_curso].tail(VENTANA)
                if len(prev) < 2 or not r.oficial_cerrada or r.en_curso or pd.isna(r.produccion_t):
                    continue
                rend = prev.rend_t_ha.mean()
                factor = (prev.sembrado_ha / prev.satelite_ha).mean()
                filas.append({"grupo": grupo, "semestre": r.semestre, "produccion_t": r.produccion_t,
                              "ingenua": prev.produccion_t.iloc[-1],
                              "satelite": r.satelite_ha * factor * rend,
                              "referencia": r.sembrado_ha * rend,
                              "factor": round(factor, 3), "rend_usado": round(rend, 2)})
    p = pd.DataFrame(filas)
    for m in ("ingenua", "satelite", "referencia"):
        p[f"err_{m}_pct"] = (100 * (p[m] / p.produccion_t - 1)).round(1)
    return p


def perfil_cosecha(o: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for grupo, (zona, archivo, dias) in GRUPOS.items():
        s = pd.read_csv(HIST / archivo, parse_dates=["emergencia"])
        s = s[s.estado == "completa"].copy()
        s["sem"] = sem(s.emergencia, 15)
        # La emergencia de un paso de 15 días se fecha a su mitad
        s["cosecha_prevista"] = s.emergencia + pd.Timedelta(days=7) + pd.to_timedelta(s["sem"].str[-1].map(dias), unit="D")
        s["mes"] = s.cosecha_prevista.dt.to_period("M")
        og = o[o.grupo == grupo].copy()
        og["mes"] = og.fecha.dt.to_period("M")
        for semestre, ss in s.groupby("sem"):
            oc = og[og.sem_cosecha == semestre]
            if oc.cosechas_ha.sum() <= 0 or semestre < PRIMER_SEM:
                continue
            a = (ss.groupby("mes").ha_ciclo_riego.sum() / ss.ha_ciclo_riego.sum()).rename("satelite")
            b = (oc.groupby("mes").cosechas_ha.sum() / oc.cosechas_ha.sum()).rename("oficial")
            j = pd.concat([a, b], axis=1).fillna(0)
            mes_medio = lambda col: float((j[col] * np.arange(len(j))).sum())      # noqa: E731
            filas.append({"grupo": grupo, "semestre": semestre, "solapamiento": round(float(j.min(axis=1).sum()), 2),
                          "desfase_meses": round(mes_medio("oficial") - mes_medio("satelite"), 2)})
    return pd.DataFrame(filas)


def figura(t: pd.DataFrame, p: pd.DataFrame) -> None:
    fig, ejes = plt.subplots(2, 2, figsize=(14, 7.4))
    for fila, grupo in enumerate(GRUPOS):
        g = t[t.grupo == grupo]
        x = np.arange(len(g))
        ax = ejes[fila, 0]
        ax.bar(x - 0.2, g.sembrado_ha, width=0.4, color=TINTA, alpha=0.85, label="sembrado (MIDAGRI)")
        ax.bar(x + 0.2, g.satelite_ha, width=0.4, color=np.where(g.en_curso, NARANJA, TEAL), label="emergido (satélite)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s[2:4]}-{'I' if s[-1] == '1' else 'II'}" for s in g.semestre], fontsize=9.6)
        ax.set_title(f"{grupo}: superficie por campaña (ha)", fontsize=13.2, color=TINTA, loc="left", weight="bold")
        bx, q = ejes[fila, 1], p[p.grupo == grupo].sort_values("semestre")
        xq = np.arange(len(q))
        bx.bar(xq, q.produccion_t / 1000, width=0.75, color="#D9DEE3", label="producción registrada")
        for m, c, mk in (("ingenua", TENUE, "x"), ("satelite", TEAL, "o"), ("referencia", TINTA, "_")):
            bx.plot(xq, q[m] / 1000, mk, color=c, ms=7, mew=2, label={"ingenua": "misma campaña del año anterior",
                    "satelite": "superficie satelital x rendimiento reciente", "referencia": "superficie oficial x rendimiento reciente"}[m])
        bx.set_xticks(xq)
        bx.set_xticklabels([f"{s[2:4]}-{'I' if s[-1] == '1' else 'II'}" for s in q.semestre], fontsize=9.6)
        bx.set_title("Producción por campaña (miles de t): registrada y proyectada", fontsize=13.2, color=TINTA, loc="left", weight="bold")
        for a in (ax, bx):
            a.grid(axis="y", color=REJILLA)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    fig.suptitle("Arroz: de la superficie observada a la producción registrada, 2018 a 2026", x=0.01, ha="left",
                 fontsize=16.2, weight="bold", color=TINTA)
    asas = [h for a in ejes[0] for h in a.get_legend_handles_labels()[0]]
    etiquetas = [e for a in ejes[0] for e in a.get_legend_handles_labels()[1]]
    fig.legend(asas, etiquetas, frameon=False, fontsize=10.2, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.055))
    fig.text(0.01, 0.01, "I = campaña sembrada de enero a junio; II = de julio a diciembre. Naranja: campaña en curso. Las proyecciones usan solo campañas anteriores.\n"
             "Fuente: MIDAGRI (base distrital) y Sentinel-2.", fontsize=10.2, color=TENUE)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(RAIZ / "03_analisis" / "figuras" / "produccion_arroz.png", dpi=140)
    plt.close(fig)


def main() -> None:
    o = oficial()
    t = campanas(o)
    t.to_csv(RAIZ / "03_analisis" / "tablas" / "produccion_arroz_campanas.csv", index=False, date_format="%Y-%m-%d")
    print(t.drop(columns="ultima_cosecha").round(2).to_string(index=False))
    comp = t[t.oficial_cerrada & ~t.en_curso]
    for grupo, g in comp.groupby("grupo"):
        dv = g.sort_values("semestre").groupby(g.semestre.str[-1])[["sembrado_ha", "satelite_ha"]].pct_change().dropna()
        print(f"\n{grupo}: razón satélite/oficial mediana {g.razon_sat_oficial.median():.2f} "
              f"(de {g.razon_sat_oficial.min():.2f} a {g.razon_sat_oficial.max():.2f}); "
              f"correlación de variaciones interanuales {dv.sembrado_ha.corr(dv.satelite_ha):.2f} (n={len(dv)}); "
              f"mismo signo en {(np.sign(dv.sembrado_ha) == np.sign(dv.satelite_ha)).mean():.0%}")
    p = proyecciones(t)
    p.to_csv(RAIZ / "03_analisis" / "tablas" / "produccion_arroz_errores.csv", index=False)
    print("\nError absoluto medio de la proyección de producción (%), fuera de la muestra:")
    print(p.groupby("grupo")[["err_ingenua_pct", "err_satelite_pct", "err_referencia_pct"]].agg(lambda e: e.abs().mean()).round(1).to_string())
    print(f"n = {p.groupby('grupo').size().to_dict()}")
    h = perfil_cosecha(o)
    h.to_csv(RAIZ / "03_analisis" / "tablas" / "perfil_cosecha_arroz.csv", index=False)
    print("\nPerfil mensual de cosecha (solapamiento 0 a 1; desfase = oficial menos satélite, en meses):")
    print(h.groupby("grupo")[["solapamiento", "desfase_meses"]].agg(["median", "min", "max"]).round(2).to_string())
    figura(t, p)


if __name__ == "__main__":
    main()
