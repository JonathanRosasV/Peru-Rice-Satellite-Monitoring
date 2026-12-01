"""
Línea base multianual: qué dice la historia de Sentinel-2 (2018 a hoy) de los mismos lotes.

Usa las series de 03_analisis/historico/ (fenologias_cafe.py --desde 2015-07-01 --compuesto).
Se trabaja desde 2018: antes solo volaba Sentinel-2A y hay una docena de observaciones al año.

  Arroz (Chira y Tumbes). Todas las campañas de cada lote con la misma regla de la proyección
  (cruces de NDRE = 0.30, pico de al menos 0.50). Con eso la duración de campaña deja de
  estimarse con 16 casos de un solo año y, sobre todo, el error de la proyección se puede medir
  FUERA de la muestra: cada campaña se predice solo con las campañas de años anteriores.

  Café. Climatología mensual de cada parcela (mediana y percentiles 10 a 90 de 2018 al año
  pasado) contra los últimos doce meses, y la anomalía del nivel actual respecto de su mes.

Uso:
    python 02_datos/scripts/figura_linea_base.py
Salidas: 03_analisis/figuras/calendario_arroz_historico.png, linea_base_cafe.png y
         03_analisis/tablas/campanas_arroz_historico.csv, error_proyeccion_historico.csv,
         proyeccion_campanas_arroz_historico.csv, linea_base_cafe.csv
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fenologia_heuristica import campanas, marcar_espurias  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
HIST = RAIZ / "03_analisis" / "historico"
FIG, TAB = RAIZ / "03_analisis" / "figuras", RAIZ / "03_analisis" / "tablas"
TINTA, TENUE, TEAL, NARANJA, REJILLA = "#1B1F4B", "#6B7280", "#0093A0", "#D4562F", "#E5E7EB"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]
DESDE = pd.Timestamp("2018-01-01")
MIN_PREVIAS = 8      # campañas de años anteriores que hacen falta para proyectar fuera de muestra


def series(zona: str) -> pd.DataFrame:
    d = pd.read_csv(HIST / zona / "resultados_ndre_timeseries.csv", parse_dates=["fecha"])
    return d[d.fecha >= DESDE].sort_values(["parcela_id", "fecha"])


# --------------------------------------------------------------------------- arroz
def campanas_historicas() -> pd.DataFrame:
    lotes = [(pid, "Chira, Piura", s) for pid, s in series("chira").groupby("parcela_id") if pid.startswith("AR-")]
    lotes += [(pid, "Corrales, Tumbes", s) for pid, s in series("fotos").groupby("parcela_id") if "0422" in pid]
    filas = []
    for pid, zona, s in lotes:
        for c in campanas(s):
            filas.append({"lote": pid, "zona": zona, **c})
    df = pd.DataFrame(filas)
    df["dias_a_pico"] = (df.pico - df.emergencia).dt.days
    df["dias_a_cosecha"] = (df.cosecha - df.emergencia).dt.days
    # Año agrícola de julio a junio: las dos campañas del año caen en la misma fila
    df["anio_agricola"] = np.where(df.emergencia.dt.month >= 7, df.emergencia.dt.year, df.emergencia.dt.year - 1)
    df["semestre"] = np.where(df.emergencia.dt.month.isin([7, 8, 9, 10, 11, 12]), "segunda mitad del año", "primera mitad del año")
    return df


def error_fuera_de_muestra(df: pd.DataFrame) -> pd.DataFrame:
    """Cada campaña completa se proyecta con la mediana de las campañas de AÑOS ANTERIORES."""
    comp = df[df.cosecha.notna() & df.dias_a_cosecha.between(45, 165)].copy()
    filas = []
    for r in comp.itertuples():
        previas = comp[comp.emergencia.dt.year < r.emergencia.year].dias_a_cosecha
        if len(previas) < MIN_PREVIAS:
            continue
        filas.append({"lote": r.lote, "zona": r.zona, "emergencia": r.emergencia, "cosecha": r.cosecha,
                      "dias_observados": r.dias_a_cosecha, "dias_proyectados": int(previas.median()),
                      "n_previas": len(previas), "error_dias": int(r.dias_a_cosecha - previas.median())})
    return pd.DataFrame(filas)


def proyeccion_con_historia(df: pd.DataFrame) -> pd.DataFrame:
    """Campañas abiertas: fin proyectado con la duración histórica de SU zona y SU semestre."""
    comp = df[df.cosecha.notna() & df.dias_a_cosecha.between(45, 165)]
    filas = []
    for r in df[df.cosecha.isna()].itertuples():
        ref = comp[(comp.zona == r.zona) & (comp.semestre == r.semestre)].dias_a_cosecha
        if len(ref) < MIN_PREVIAS:
            ref = comp[comp.zona == r.zona].dias_a_cosecha
        q = ref.quantile([0.1, 0.5, 0.9]).round().astype(int)
        filas.append({"lote": r.lote, "zona": r.zona, "emergencia": r.emergencia, "ultima_obs": r.ultima_obs,
                      "n_campanas_de_referencia": len(ref), "dias_mediana": q[0.5],
                      "fin_proyectado": r.emergencia + pd.Timedelta(days=int(q[0.5])),
                      "fin_p10": r.emergencia + pd.Timedelta(days=int(q[0.1])),
                      "fin_p90": r.emergencia + pd.Timedelta(days=int(q[0.9]))})
    return pd.DataFrame(filas)


def figura_arroz(df: pd.DataFrame, err: pd.DataFrame) -> None:
    zonas = list(df.zona.unique())
    fig, ejes = plt.subplots(1, len(zonas) + 1, figsize=(15, 6.2),
                             gridspec_kw={"width_ratios": [1.5] * len(zonas) + [1]})
    anios = sorted(df.anio_agricola.unique())
    for ax, zona in zip(ejes, zonas):
        g = df[df.zona == zona]
        lotes = sorted(g.lote.unique())
        for r in g.itertuples():
            y = anios.index(r.anio_agricola) + (lotes.index(r.lote) - (len(lotes) - 1) / 2) * (0.8 / len(lotes))
            x0 = (r.emergencia - pd.Timestamp(r.anio_agricola, 7, 1)).days
            fin = r.cosecha if pd.notna(r.cosecha) else r.ultima_obs
            ax.plot([x0, x0 + (fin - r.emergencia).days], [y, y], lw=2.6, solid_capstyle="butt",
                    color=TEAL if pd.notna(r.cosecha) else NARANJA)
        ax.set_yticks(range(len(anios)))
        ax.set_yticklabels([f"{a}-{(a + 1) % 100:02d}" for a in anios], fontsize=10.8)
        ax.invert_yaxis()
        ticks = [(pd.Timestamp(2001, 7, 1) + pd.DateOffset(months=k) - pd.Timestamp(2001, 7, 1)).days for k in range(0, 15, 1)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([MESES[(6 + k) % 12] for k in range(15)], fontsize=10.2)
        ax.set_xlim(-5, 440)
        ax.grid(axis="x", color=REJILLA)
        for k in range(len(anios)):
            ax.axhline(k + 0.5, color=REJILLA, lw=0.8)
        ax.set_title(f"{zona}: {len(lotes)} lotes, {g.cosecha.notna().sum()} campañas completas",
                     fontsize=12.6, color=TINTA, loc="left", weight="bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    ejes[0].set_ylabel("Año agrícola (julio a junio)", color=TINTA)

    ax = ejes[-1]
    ax.hist(err.error_dias, bins=np.arange(-45, 50, 7), color=TEAL, edgecolor="white")
    ax.axvline(0, color=TINTA, lw=1)
    mae, p90 = err.error_dias.abs().mean(), err.error_dias.abs().quantile(0.9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_title("Error fuera de la muestra", fontsize=12.6, color=TINTA, loc="left", weight="bold")
    ax.set_xlabel("Días (observado menos proyectado)", color=TINTA)
    ax.set_ylabel("Campañas", color=TINTA)
    ax.text(0.98, 0.95, f"{len(err)} campañas\nerror absoluto medio {mae:.0f} d\n9 de cada 10 dentro de {p90:.0f} d",
            transform=ax.transAxes, ha="right", va="top", fontsize=10.8, color=TINTA)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("Calendario observado del arroz, 2018 a 2026: cada barra es una campaña de un lote (de la emergencia al fin)",
                 x=0.01, ha="left", fontsize=15.6, weight="bold", color=TINTA)
    fig.text(0.01, 0.01, "Naranja: campaña en curso. La proyección de cada campaña usa solo la duración mediana de las campañas de años anteriores. "
             "Fuente: Sentinel-2 L2A, NDRE compuesto por píxel y decena.", fontsize=10.2, color=TENUE)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "calendario_arroz_historico.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- café
def linea_base_cafe() -> pd.DataFrame:
    d = series("cafe")
    hoy = d.fecha.max()
    # Eje de doce meses calendario completos que termina en el mes de la última observación
    corte = (hoy.to_period("M") - 11).start_time
    fig, ejes = plt.subplots(3, 5, figsize=(15, 8.2), sharex=True, sharey=True)
    filas = []
    for ax, (pid, s) in zip(ejes.ravel(), d.groupby("parcela_id")):
        s = s[~marcar_espurias(s).to_numpy()]
        base, rec = s[s.fecha < corte], s[s.fecha >= corte]
        clima = base.groupby(base.fecha.dt.month).ndre_mean.quantile([0.1, 0.5, 0.9]).unstack().reindex(range(1, 13))
        orden = [(corte.month - 1 + k) % 12 + 1 for k in range(12)]
        x = np.arange(12)
        ax.fill_between(x, clima.loc[orden, 0.1], clima.loc[orden, 0.9], color=TEAL, alpha=0.18, lw=0)
        ax.plot(x, clima.loc[orden, 0.5], color=TEAL, lw=1.6)
        xr = (rec.fecha - corte).dt.days / 30.44 - 0.5      # la climatología va al centro del mes
        # La línea se corta en huecos de más de 40 días: no se dibuja lo que no se observó
        tramo = (rec.fecha.diff().dt.days > 40).cumsum()
        for _, idx in rec.groupby(tramo).groups.items():
            ax.plot(xr.loc[idx], rec.ndre_mean.loc[idx], "o-", color=NARANJA, ms=3.2, lw=1.2)
        ax.set_title(pid.replace("CO-", ""), fontsize=12, color=TINTA, loc="left", weight="bold")
        ax.set_xticks(x[::2])
        ax.set_xticklabels([MESES[m - 1] for m in orden][::2], fontsize=9.6)
        ax.set_ylim(0, 0.75)
        ax.grid(color=REJILLA)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # Anomalía del nivel actual (mediana de los últimos 30 días) respecto de su mes
        ult = rec[rec.fecha >= rec.fecha.max() - pd.Timedelta(days=30)]
        mes = int(rec.fecha.max().month)
        ref = base[base.fecha.dt.month == mes].ndre_mean
        filas.append({"parcela_id": pid, "ultima_obs": rec.fecha.max().date(), "ndre_actual": round(ult.ndre_mean.median(), 3),
                      "mediana_historica_del_mes": round(ref.median(), 3), "p10": round(ref.quantile(0.1), 3),
                      "p90": round(ref.quantile(0.9), 3), "n_historico_del_mes": len(ref),
                      "anomalia": round(ult.ndre_mean.median() - ref.median(), 3),
                      "fuera_de_banda": bool(not ref.quantile(0.1) <= ult.ndre_mean.median() <= ref.quantile(0.9)),
                      "amplitud_estacional": round(clima[0.5].max() - clima[0.5].min(), 3),
                      "mes_maximo": MESES[int(clima[0.5].idxmax()) - 1], "mes_minimo": MESES[int(clima[0.5].idxmin()) - 1]})
    fig.suptitle(f"Café: los últimos doce meses (naranja) contra la historia de cada parcela, 2018 a {corte.year} "
                 "(mediana y banda p10 a p90 por mes)", x=0.01, ha="left", fontsize=15, weight="bold", color=TINTA)
    fig.text(0.01, 0.01, "Fuente: Sentinel-2 L2A, NDRE compuesto por píxel y decena, sin las caídas de una sola decena.",
             fontsize=10.2, color=TENUE)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "linea_base_cafe.png", dpi=140)
    plt.close(fig)
    return pd.DataFrame(filas)


def main() -> None:
    df = campanas_historicas()
    df.to_csv(TAB / "campanas_arroz_historico.csv", index=False, date_format="%Y-%m-%d")
    err = error_fuera_de_muestra(df)
    err.to_csv(TAB / "error_proyeccion_historico.csv", index=False, date_format="%Y-%m-%d")
    figura_arroz(df, err)
    comp = df[df.cosecha.notna() & df.dias_a_cosecha.between(45, 165)]
    print(f"Arroz: {len(df)} campañas detectadas, {len(comp)} completas de 45 a 165 días, en {df.lote.nunique()} lotes")
    print(comp.groupby("zona").dias_a_cosecha.describe().round(0).to_string())
    print("\nPor semestre de emergencia:")
    print(comp.groupby(["zona", "semestre"]).dias_a_cosecha.agg(["count", "median", "min", "max"]).to_string())
    print(f"\nFuera de la muestra: {len(err)} campañas, error absoluto medio {err.error_dias.abs().mean():.1f} d, "
          f"mediana {err.error_dias.abs().median():.0f} d, p90 {err.error_dias.abs().quantile(0.9):.0f} d, "
          f"sesgo {err.error_dias.mean():+.1f} d")
    print(err.groupby(err.emergencia.dt.year).error_dias.agg(["count", "mean", lambda e: e.abs().mean()]).round(1).to_string())

    proy = proyeccion_con_historia(df)
    proy.to_csv(TAB / "proyeccion_campanas_arroz_historico.csv", index=False, date_format="%Y-%m-%d")
    print("\nCampañas abiertas, fin proyectado con la historia de su zona y semestre:")
    print(proy[["lote", "emergencia", "dias_mediana", "fin_p10", "fin_proyectado", "fin_p90"]].to_string(index=False))

    cafe = linea_base_cafe()
    cafe.to_csv(TAB / "linea_base_cafe.csv", index=False)
    print("\n" + cafe.to_string(index=False))


if __name__ == "__main__":
    main()
