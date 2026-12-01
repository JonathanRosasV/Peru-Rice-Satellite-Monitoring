"""Cifra oficial (siembra de arroz del MIDAGRI) y razón satélite / oficial: una sola definición para todos los resúmenes.

Auditoría del 22-nov-2026 (hallazgos M2, M3, M13): cada script armaba el denominador a su manera. Aquí:
  - semestre oficial = semestre calendario del MES de siembra (mes >= 7 -> "-2"); el satelital es el de la emergencia
    corrida 15 días (superficie_arroz.py). La razón es SUMA satélite / SUMA oficial (nunca mediana de razones).
  - la oficial se toma de TODOS los distritos cubiertos por las teselas (la lista `distritos` de cada tesela), no solo de
    los que tuvieron hectáreas satelitales: superficie_arroz.py no escribe filas de distritos con satélite 0 (M2).
  - los distritos creados después del geojson del INEI se suman a su distrito padre (PADRE), en todos los bloques; los que
    no tienen padre conocido se reportan aparte (`oficial_sin_padre`) para que no desaparezcan en silencio (M13).
  - las hectáreas satelitales en distritos sin siembra oficial en el período se reportan aparte (`sat_sin_oficial`) y
    SÍ entran en el numerador, en la costa y en la selva por igual (M3: antes la selva las excluía).
  - un bloque con teselas pendientes o con semestres no reportables (regla de arranque) se marca "no reportable".
0 PU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
MIDAGRI = RAIZ / "02_datos" / "crudos" / "midagri_arroz_distrital.csv"

# Distritos de la base del MIDAGRI que no están en el geojson del INEI, con el distrito del que se segregaron.
# Confirmados (figuras_documento_huanuco_ancash.py, figuras_documento_mdd_oxapampa.py, documento sección de Huánuco):
PADRE = {"100704": "100702",                                   # La Morada -> Cholón
         "100607": "100604", "100609": "100604", "100610": "100604",   # Pucayacu, Pueblo Nuevo, Sto. Domingo de Anda -> José Crespo y Castillo
         "100608": "100601",                                   # Castillo Grande -> Rupa-Rupa
         "190308": "190306"}                                   # Constitución -> Puerto Bermúdez
# POR CONFIRMAR (22-nov-2026): padres probables según la ley de creación; no se aplican si no se pide con usar_probables.
PADRE_PROBABLE = {"250304": "250302", "250305": "250302",      # Neshuya, Alexander von Humboldt -> Irazola (Padre Abad, Ucayali)
                  "250306": "250301", "250307": "250301",      # Huipoca, Boquerón -> Padre Abad
                  "221006": "221005"}                          # Santa Lucía -> Uchiza (Tocache, San Martín)

_CACHE = {}


def semestre_de_mes(anho, mes):
    return anho.astype(str) + "-" + np.where(mes.astype(int) >= 7, "2", "1")


def cargar(usar_probables: bool = False) -> pd.DataFrame:
    """Siembra oficial por cod_dist (ya con el padre aplicado), semestre: columnas cod_dist, cod_original, semestre, mes, ha."""
    k = ("m", usar_probables)
    if k not in _CACHE:
        m = pd.read_csv(MIDAGRI, dtype={"cod_dist": str}, usecols=["cod_dist", "ANHO", "MES", "SIEMBRAS (ha)"], low_memory=False)
        m = m.rename(columns={"SIEMBRAS (ha)": "ha"})
        m["semestre"] = semestre_de_mes(m.ANHO, m.MES)
        m["cod_original"] = m.cod_dist
        mapa = {**PADRE, **(PADRE_PROBABLE if usar_probables else {})}
        m["cod_dist"] = m.cod_dist.replace(mapa)
        _CACHE[k] = m
    return _CACHE[k]


def meses_con_dato(semestres) -> pd.Series:
    """Meses del semestre que tiene la base (el último semestre suele estar incompleto: 2026-I llega a mayo)."""
    m = cargar()
    return m[m.semestre.isin(list(semestres))].groupby("semestre").MES.apply(lambda s: s.astype(int).nunique())


def oficial(cods, semestres, usar_probables: bool = False) -> pd.DataFrame:
    """Siembra oficial por distrito y semestre para la lista de distritos cubiertos (todos, tengan o no satélite)."""
    m = cargar(usar_probables)
    x = m[m.cod_dist.isin(set(cods)) & m.semestre.isin(list(semestres))]
    return x.groupby(["cod_dist", "semestre"], as_index=False).ha.sum().rename(columns={"ha": "ha_oficial"})


def oficial_sin_padre(prefijos, semestres, geo_cods) -> pd.DataFrame:
    """Siembra oficial de distritos del departamento que no están en el geojson ni tienen padre confirmado."""
    m = cargar()
    x = m[m.cod_dist.str[:2].isin(prefijos) & ~m.cod_dist.isin(set(geo_cods)) & m.semestre.isin(list(semestres))]
    return x.groupby(["cod_dist", "semestre"], as_index=False).ha.sum()


def razon(sat: float, ofi: float):
    """Suma / suma; None si no hay oficial."""
    return round(sat / ofi, 2) if ofi and ofi > 0 else None


def contraste(sat_dist: pd.DataFrame, cods, semestres, usar_probables: bool = False) -> pd.DataFrame:
    """sat_dist: cod_dist, semestre, ha_satelite (suma sobre teselas). Devuelve por distrito y semestre la satelital, la
    oficial (todos los distritos cubiertos) y la marca de distrito sin oficial."""
    cods = sorted(set(cods) | set(sat_dist.cod_dist))
    rej = pd.MultiIndex.from_product([cods, list(semestres)], names=["cod_dist", "semestre"]).to_frame(index=False)
    s = sat_dist.groupby(["cod_dist", "semestre"], as_index=False).ha_satelite.sum()
    t = rej.merge(s, how="left").merge(oficial(cods, semestres, usar_probables), how="left")
    t[["ha_satelite", "ha_oficial"]] = t[["ha_satelite", "ha_oficial"]].fillna(0.0)
    tot_ofi = t.groupby("cod_dist").ha_oficial.transform("sum")
    t["sin_oficial"] = tot_ofi <= 0
    return t


def resumen_campana(t: pd.DataFrame, semestres) -> dict:
    """Totales de una campaña (lista de semestres) a partir de contraste()."""
    x = t[t.semestre.isin(list(semestres))]
    sat, ofi = x.ha_satelite.sum(), x.ha_oficial.sum()
    return {"ha_satelite": round(sat), "ha_oficial": round(ofi), "razon": razon(sat, ofi),
            "sat_sin_oficial": round(x[x.sin_oficial].ha_satelite.sum())}
