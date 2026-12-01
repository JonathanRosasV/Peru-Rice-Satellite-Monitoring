"""Heurísticas de fase fenológica a partir de una serie de NDRE (sin llamar a ninguna API).

Aquí vive todo lo que convierte una serie ya descargada en una fase: el filtro de caídas
espurias, la tendencia robusta, la regla de café (perenne) y la de arroz (anual, por
campañas). `fenologias_cafe.py` lo usa al descargar; también se puede correr solo para
reclasificar una carpeta de resultados sin gastar unidades de procesamiento:

    python 02_datos/scripts/fenologia_heuristica.py --resultados 03_analisis/resultados_chira --cultivo arroz
    python 02_datos/scripts/fenologia_heuristica.py --resultados 03_analisis/resultados_cafe_20m_compuesto

Por qué se reescribió (setiembre de 2026):
  1. La tendencia a 30 días se calculaba contra UNA sola observación. Una bruma que el SCL no
     atrapa hunde ese punto 0.2 y la tendencia sale +0.25 (El Zacuy, 9-jul-2026).
  2. El mes de la regla era el de la fecha de corrida, no el de la última observación: con un
     hueco de nubes de cuatro meses se clasificaba con un dato viejo como si fuera de hoy.
  3. La regla de café aplicada a un arrozal llamaba "Post-cosecha" a la emergencia de la
     campaña siguiente. Un cultivo anual se lee por campañas, no por nivel y mes.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# --- Filtro de caídas espurias y tendencia -------------------------------------------------
SALTO_ESPURIO = 0.10     # caída respecto de AMBOS vecinos que delata bruma o sombra
VECINO_DIAS = 30         # los vecinos solo cuentan si están a esta distancia o menos
NIVEL_DIAS = 20          # "ahora" = mediana de las observaciones de los últimos 20 días
PREVIO_DIAS = (25, 60)   # "antes" = mediana de las observaciones de hace 25 a 60 días
DATO_VIEJO_DIAS = 45     # con la última observación más vieja que esto no se infiere fase

# --- Arroz: mismas constantes que la proyección de campañas ---------------------------------
UMBRAL = 0.30          # NDRE que separa suelo o agua de cultivo establecido
MIN_PICO = 0.50        # una subida que no llega aquí no cuenta como campaña
HUECO_DIAS = 40        # no se interpola sobre huecos más largos
CAIDA_MADURACION = 0.08  # caída desde el pico que marca el paso a maduración
DIAS_MIN_PICO = 20     # antes de esto no se declara pico aunque la serie deje de subir


def clasificar_vigor(ndre):
    if ndre is None or pd.isna(ndre):
        return "sin datos"
    if ndre < 0.20: return "Estrés alto"
    if ndre < 0.30: return "Estrés moderado"
    if ndre < 0.40: return "Vigor medio"
    if ndre < 0.50: return "Vigor alto"
    return "Vigor óptimo"


def _ordenada(ts_df: pd.DataFrame) -> pd.DataFrame:
    df = ts_df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df.sort_values("fecha").reset_index(drop=True)


def marcar_espurias(ts_df: pd.DataFrame) -> pd.Series:
    """True donde la observación es una caída puntual que no se sostiene.

    Bruma, sombra de nube y cirros bajan el NDRE, nunca lo suben, así que solo se buscan
    caídas: un punto más de SALTO_ESPURIO por debajo de sus dos vecinos cercanos. Una caída
    real (cosecha, poda, seca) dura más de una observación y por eso no se marca. El último
    punto no tiene vecino derecho; se marca solo si además la evidencia es floja (una sola
    pasada limpia por píxel o menos del 60% del predio despejado).
    """
    df = _ordenada(ts_df)
    v, f = df["ndre_mean"].to_numpy(float), df["fecha"]
    espuria = np.zeros(len(df), dtype=bool)
    for i in range(1, len(df)):
        if (f[i] - f[i - 1]).days > VECINO_DIAS or v[i - 1] - v[i] <= SALTO_ESPURIO:
            continue
        if i + 1 < len(df):
            espuria[i] = (f[i + 1] - f[i]).days <= VECINO_DIAS and v[i + 1] - v[i] > SALTO_ESPURIO
        else:
            pasadas = df.get("pasadas_limpias_por_pixel", pd.Series([np.nan] * len(df))).iloc[i]
            ratio = df.get("valid_ratio", pd.Series([np.nan] * len(df))).iloc[i]
            espuria[i] = (pd.notna(pasadas) and pasadas <= 1.5) or (pd.notna(ratio) and ratio < 0.60)
    return pd.Series(espuria, index=df.index)


def tendencia_robusta(df: pd.DataFrame) -> tuple[float, float]:
    """(nivel actual, tendencia a ~30 días) con medianas de ventana; la tendencia es NaN si
    no hay ninguna observación entre 25 y 60 días antes de la última."""
    ult = df["fecha"].iloc[-1]
    dias = (ult - df["fecha"]).dt.days
    nivel = float(df.loc[dias <= NIVEL_DIAS, "ndre_mean"].median())
    previo = df.loc[dias.between(*PREVIO_DIAS), "ndre_mean"]
    return nivel, (nivel - float(previo.median()) if len(previo) else np.nan)


def _base(ts_df, fecha_referencia):
    """Limpieza común: serie sin caídas espurias, nivel, tendencia y antigüedad del dato."""
    df = _ordenada(ts_df)
    espurias = marcar_espurias(df)
    limpia = df[~espurias].reset_index(drop=True)
    nivel, tendencia = tendencia_robusta(limpia)
    ult = limpia["fecha"].iloc[-1]
    base = {"ndre_actual": round(nivel, 3),
            "tendencia_30d": round(tendencia, 3) if pd.notna(tendencia) else np.nan,
            "obs_descartadas": int(espurias.sum()),
            "ultima_descartada": bool(espurias.iloc[-1]),
            "dias_sin_dato": (pd.Timestamp(fecha_referencia).normalize() - ult).days}
    return limpia, base


def inferir_fenologia(ts_df, fecha_referencia, region=""):
    """Fase de un cultivo perenne (café). Mismos umbrales de siempre; cambia con qué se comparan."""
    if ts_df.empty or len(ts_df) < 3:
        return {"fase": "datos insuficientes", "confianza": "baja",
                "ndre_actual": np.nan, "tendencia_30d": np.nan}

    limpia, base = _base(ts_df, fecha_referencia)
    ndre_actual, tendencia = base["ndre_actual"], base["tendencia_30d"]
    if base["dias_sin_dato"] > DATO_VIEJO_DIAS:
        return {**base, "fase": "Sin dato reciente", "confianza": "baja"}

    mes = limpia["fecha"].iloc[-1].month
    if pd.isna(tendencia):
        if ndre_actual < 0.30:
            return {**base, "fase": "Post-cosecha / estrés", "confianza": "baja"}
        return {**base, "fase": "Indeterminada (sin tendencia)", "confianza": "baja"}

    if mes in [5, 6, 7, 8, 9] and tendencia < -0.08:
        return {**base, "fase": "Cosecha activa", "confianza": "alta"}
    if mes in [9, 10, 11] and ndre_actual < 0.32 and tendencia < -0.04:
        return {**base, "fase": "Floración", "confianza": "media"}
    if 0.40 <= ndre_actual <= 0.55 and abs(tendencia) < 0.03:
        return {**base, "fase": "Maduración", "confianza": "media"}
    if 0.30 <= ndre_actual < 0.45 and tendencia > 0.03:
        return {**base, "fase": "Crecimiento vegetativo", "confianza": "alta"}
    if ndre_actual < 0.30:
        return {**base, "fase": "Post-cosecha / estrés", "confianza": "media"}
    return {**base, "fase": "Indeterminada", "confianza": "baja"}


def campanas(s: pd.DataFrame) -> list[dict]:
    """Hitos de cada campaña; 'cosecha' es NaT si la campaña sigue abierta al final de la serie."""
    d = s.set_index("fecha").ndre_mean
    diario = d.resample("D").mean().interpolate(limit=HUECO_DIAS, limit_area="inside")
    arriba = (diario >= UMBRAL).astype(float).where(diario.notna())
    cambio = arriba.diff()
    subidas, bajadas = list(cambio[cambio == 1].index), list(cambio[cambio == -1].index)
    out = []
    for t0 in subidas:
        t1 = next((b for b in bajadas if b > t0), pd.NaT)
        tramo = diario[t0:(t1 if pd.notna(t1) else diario.index[-1])]
        if tramo.max() < MIN_PICO and pd.notna(t1):
            continue
        out.append({"emergencia": t0, "pico": tramo.idxmax(), "ndre_pico": round(float(tramo.max()), 3),
                    "cosecha": t1, "ultima_obs": d.index[-1]})
    return out


def inferir_fenologia_arroz(ts_df, fecha_referencia, region=""):
    """Fase de un arrozal leyendo la serie por campañas (cruces de NDRE = 0.30).

    El NDRE satura en el pico y no separa macollamiento tardío de panoja (Tumbes, 22-abr-2026:
    dos lotes con la misma curva, uno vegetativo y otro en floración). Por eso el pico se
    reporta como una sola fase y se añaden los días desde la emergencia, que sí los separan.
    El arroz pasa de 0.30 a 0.60 en dos semanas: estar sobre MIN_PICO no basta para decir
    "pico", hace falta además que la serie haya dejado de subir.
    """
    if ts_df.empty or len(ts_df) < 3:
        return {"fase": "datos insuficientes", "confianza": "baja",
                "ndre_actual": np.nan, "tendencia_30d": np.nan}

    limpia, base = _base(ts_df, fecha_referencia)
    ult, ndre_ult = limpia["fecha"].iloc[-1], float(limpia["ndre_mean"].iloc[-1])
    base["ndre_actual"] = round(ndre_ult, 3)   # en un anual manda el último dato, no la mediana de 20 d
    tendencia = base["tendencia_30d"]
    # Cambio respecto de la observación anterior (si está a 20 días o menos)
    subiendo = len(limpia) > 1 and (ult - limpia["fecha"].iloc[-2]).days <= 20         and ndre_ult - float(limpia["ndre_mean"].iloc[-2]) > 0.03
    cs = campanas(limpia)
    abierta = cs[-1] if cs and pd.isna(cs[-1]["cosecha"]) else None
    base["campanas_completas"] = sum(pd.notna(c["cosecha"]) for c in cs)
    base["emergencia"] = abierta["emergencia"].strftime("%Y-%m-%d") if abierta else ""
    base["dias_desde_emergencia"] = (ult - abierta["emergencia"]).days if abierta else np.nan

    if base["dias_sin_dato"] > DATO_VIEJO_DIAS:
        return {**base, "fase": "Sin dato reciente", "confianza": "baja"}

    if abierta is None:
        if ndre_ult >= UMBRAL:      # serie que empieza ya sobre el umbral: no se vio la emergencia
            return {**base, "fase": "Cultivo en pie (emergencia no observada)", "confianza": "baja"}
        if pd.notna(tendencia) and tendencia > 0.03:
            return {**base, "fase": "Siembra / emergencia temprana", "confianza": "media"}
        if cs and (ult - cs[-1]["cosecha"]).days <= 30:
            return {**base, "fase": "Recién cosechado", "confianza": "alta"}
        return {**base, "fase": "Descanso o preparación (suelo o agua)", "confianza": "media"}

    if ult > abierta["pico"] and abierta["ndre_pico"] >= MIN_PICO \
            and base["dias_desde_emergencia"] >= DIAS_MIN_PICO \
            and abierta["ndre_pico"] - ndre_ult > CAIDA_MADURACION:
        return {**base, "fase": "Maduración / senescencia", "confianza": "alta"}
    if ndre_ult >= MIN_PICO and subiendo:
        return {**base, "fase": "Macollamiento (dosel en expansión)", "confianza": "alta"}
    if ndre_ult >= MIN_PICO and base["dias_desde_emergencia"] < DIAS_MIN_PICO:
        # Dejó de subir pero emergió hace muy poco: es ruido entre decenas, no el pico
        return {**base, "fase": "Macollamiento (dosel en expansión)", "confianza": "media"}
    if ndre_ult >= MIN_PICO:
        return {**base, "fase": "Pico de dosel (macollamiento tardío a floración)", "confianza": "alta"}
    return {**base, "fase": "Emergencia / macollamiento", "confianza": "alta"}


INFERIR = {"cafe": inferir_fenologia, "arroz": inferir_fenologia_arroz}


def main() -> None:
    ap = argparse.ArgumentParser(description="Reclasifica una carpeta de resultados sin volver a descargar")
    ap.add_argument("--resultados", required=True,
                    help="carpeta con resultados_ndre_timeseries.csv (salida de fenologias_cafe.py)")
    ap.add_argument("--cultivo", choices=sorted(INFERIR), default="cafe")
    ap.add_argument("--fecha", default=None, help="fecha de referencia AAAA-MM-DD (por defecto, hoy)")
    ap.add_argument("--parcelas", nargs="*", default=None, help="limitar a estos ids")
    args = ap.parse_args()

    carpeta = Path(args.resultados)
    ts = pd.read_csv(carpeta / "resultados_ndre_timeseries.csv")
    ref = datetime.strptime(args.fecha, "%Y-%m-%d") if args.fecha else datetime.now()
    filas = []
    for pid, s in ts.groupby("parcela_id", sort=False):
        if args.parcelas and pid not in args.parcelas:
            continue
        fen = INFERIR[args.cultivo](s, ref)
        filas.append({"parcela_id": pid, "fecha_ultimo": s["fecha"].max(),
                      "vigor": clasificar_vigor(fen["ndre_actual"]),
                      "n_observaciones": len(s), **fen})
    nuevo = pd.DataFrame(filas).set_index("parcela_id")

    ruta = carpeta / "resultados_fenologia.csv"
    if ruta.exists():     # conserva lat, lon, geometría, etc. y las parcelas que no se tocaron
        viejo = pd.read_csv(ruta).set_index("parcela_id")
        for col in nuevo.columns.difference(viejo.columns):
            viejo[col] = np.nan
        viejo = viejo.astype(object)    # columnas nuevas mezclan texto, booleanos y números
        viejo.loc[nuevo.index, nuevo.columns] = nuevo.astype(object)
        nuevo = viejo
    nuevo.reset_index().to_csv(ruta, index=False)

    ver = [c for c in ("ndre_actual", "tendencia_30d", "obs_descartadas", "dias_sin_dato",
                       "dias_desde_emergencia", "fase", "confianza") if c in nuevo.columns]
    print(nuevo.loc[[f["parcela_id"] for f in filas], ver].to_string())
    print(f"\n✓ {ruta}")


if __name__ == "__main__":
    main()
