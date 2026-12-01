"""
Diagnóstico de las máscaras de superficie_arroz.py sin volver a recorrer las teselas por cada regla.

Paso 1 (extraer): recorre una vez las capas en caché de cada tesela y guarda TODOS los ciclos de
NDRE de cada píxel (emergencia, duración, pico, piso de NDRE antes de emerger, distrito), sin
aplicar ninguna regla. Un archivo .npz por tesela.

Paso 2 (evaluar): sobre esa tabla prueba reglas distintas (umbral del piso, ventana de duración,
ciclo seco cercano, combinaciones) y las contrasta con la siembra oficial del MIDAGRI por distrito,
semestre y campaña. Cada regla tarda segundos; recorrer las teselas con el script principal
tardaba hora y media por configuración.

Uso (desde la raíz del proyecto):
    python 02_datos/scripts/diagnostico_mascara.py extraer --teselas lote1.csv lote2.csv ... \
        --desde 2025-07-01 --hasta 2026-10-16 --salida 03_analisis/superficie_arroz/piura_2026_diag
    python 02_datos/scripts/diagnostico_mascara.py evaluar --salida 03_analisis/superficie_arroz/piura_2026_diag
    python 02_datos/scripts/diagnostico_mascara.py pendiente --teselas lote1.csv ... --salida <misma carpeta>
        (pendiente y altitud del DEM por tesela, sin cuota; evaluar agrega entonces las reglas con pendiente)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import superficie_arroz as S  # noqa: E402

HA = 0.04                     # hectáreas por píxel de 20 m
MESES_LOCAL = 24              # pasos de 15 días: ciclo seco "cercano" a 12 meses o menos
ALT_COSTA = 300               # metros: por debajo se aplica la máscara de pendiente (arroz de valle plano)


VERDE_PASOS = 24      # quincenas de historia que se miran antes de la emergencia (doce meses)
VERDE_ALTO = 0.40     # NDRE de verde pleno; la bajada se mide desde la última vez que lo superó
VERDE_PLENO = 0.50    # NDRE de arrozal en pleno desarrollo (= pico mínimo del script principal); mide la forma del ciclo


def ciclos_pixel(ndre, desplazamiento):
    """Todos los ciclos de NDRE del cubo (t, filas, ancho), sin filtrar.

    Devuelve un DataFrame con: pix (índice plano global), ini (paso de emergencia), dur (pasos hasta
    volver a bajar; -1 si sigue en curso al final), pico, piso5 y piso3 (NDRE mínimo en los 5 y 3
    pasos hasta la emergencia inclusive). Misma lógica de cruces entre observaciones válidas que
    superficie_arroz.campanas_pixel."""
    t, alto, ancho = ndre.shape
    abierta = np.zeros((alto, ancho), bool)
    inicio = np.full((alto, ancho), -1, dtype="int32")
    pico = np.zeros((alto, ancho), dtype="float32")
    piso5 = np.full((alto, ancho), np.nan, dtype="float32")
    piso3 = np.full((alto, ancho), np.nan, dtype="float32")
    piso8 = np.full((alto, ancho), np.nan, dtype="float32")     # ventana larga: ocho quincenas (cuatro meses)
    # Historia previa: racha más larga de pasos con NDRE >= umbral en las VERDE_PASOS quincenas anteriores a
    # la emergencia. La caña que se cosecha o renueva viene de muchos meses de verde continuo; un arrozal, de
    # otro ciclo corto o de barbecho. verde_borde marca que la racha toca el inicio de la ventana (o de la
    # serie), es decir, que el valor es una cota inferior.
    verde = np.zeros((alto, ancho), dtype="int8")
    verde_borde = np.zeros((alto, ancho), bool)
    # bajada: pasos entre la última observación >= VERDE_ALTO y la última >= umbral del verde previo (antes
    # del suelo desnudo). La caña madura tarda 4 a 6 quincenas en apagarse; el arroz, 1 o 2. -1 si no hubo
    # verde pleno en la ventana.
    bajada = np.full((alto, ancho), -1, dtype="int8")
    # Forma del ciclo (selva: separar el arrozal del pasto que reverdece dos veces al año sin caer a suelo):
    # subida = pasos de la emergencia al primer NDRE >= VERDE_PLENO (-1 si nunca llega); alto_n = pasos del
    # ciclo con NDRE >= VERDE_PLENO; piso_post3 y piso_post5 = NDRE mínimo en los 3 y 5 pasos desde el cierre
    # (el arroz cosechado cae a suelo o rastrojo; el pasto apenas roza el umbral y vuelve a subir).
    subida = np.full((alto, ancho), -1, dtype="int8")
    alto_n = np.zeros((alto, ancho), dtype="int8")
    visto = np.isfinite(ndre[0])
    arriba_prev = np.where(visto, ndre[0] >= S.UMBRAL, False)
    partes = []

    def minimo(ventana):
        v = np.where(np.isfinite(ventana), ventana, np.inf).min(axis=0)
        return np.where(np.isfinite(v), v, np.nan).astype("float32")

    def racha(ventana):
        # racha más larga de pasos >= umbral (los huecos no la cortan); y si la racha más larga empieza en el
        # primer paso de la ventana
        arriba = np.where(np.isfinite(ventana), ventana >= S.UMBRAL, True)
        actual = np.zeros(ventana.shape[1], dtype="int8"); mejor = actual.copy()
        desde = np.zeros(ventana.shape[1], dtype="int8"); mejor_desde = desde.copy()
        for k in range(ventana.shape[0]):
            desde = np.where(actual == 0, k, desde)
            actual = np.where(arriba[k], actual + 1, 0)
            nuevo = actual > mejor
            mejor = np.where(nuevo, actual, mejor); mejor_desde = np.where(nuevo, desde, mejor_desde)
        return mejor, (mejor > 0) & (mejor_desde == 0)

    def pasos_bajada(ventana):
        n = ventana.shape[1]
        ult_arriba = np.full(n, -1, dtype="int16"); ult_alto = np.full(n, -1, dtype="int16")
        for k in range(ventana.shape[0]):
            ok = np.isfinite(ventana[k])
            ult_arriba = np.where(ok & (ventana[k] >= S.UMBRAL), k, ult_arriba)
            ult_alto = np.where(ok & (ventana[k] >= VERDE_ALTO), k, ult_alto)
        return np.where(ult_alto >= 0, ult_arriba - ult_alto, -1).astype("int8")

    for i in range(1, t):
        ok = np.isfinite(ndre[i])
        arriba = ok & (ndre[i] >= S.UMBRAL)
        sube = ok & visto & arriba & ~arriba_prev & ~abierta
        if sube.any():
            inicio[sube], pico[sube], abierta[sube] = i, 0.0, True
            subida[sube], alto_n[sube] = -1, 0
            piso5[sube] = minimo(ndre[max(0, i - 4):i + 1][:, sube])
            piso3[sube] = minimo(ndre[max(0, i - 2):i + 1][:, sube])
            piso8[sube] = minimo(ndre[max(0, i - 7):i + 1][:, sube])
            if i > 1:
                ventana = ndre[max(0, i - VERDE_PASOS):i - 1][:, sube]
                verde[sube], verde_borde[sube] = racha(ventana)
                bajada[sube] = pasos_bajada(ventana)
            else:
                verde[sube], verde_borde[sube], bajada[sube] = 0, False, -1
        pico = np.where(abierta & ok, np.maximum(pico, ndre[i]), pico)
        pleno = abierta & ok & (ndre[i] >= VERDE_PLENO)
        subida = np.where(pleno & (subida < 0), i - inicio, subida).astype("int8")
        alto_n = np.where(pleno, alto_n + 1, alto_n).astype("int8")
        baja = ok & ~arriba & arriba_prev & abierta
        if baja.any():
            sel = np.flatnonzero(baja)
            partes.append((sel + desplazamiento, inicio.ravel()[sel], (i - inicio.ravel()[sel]).astype("int16"),
                           pico.ravel()[sel], piso5.ravel()[sel], piso3.ravel()[sel], piso8.ravel()[sel],
                           verde.ravel()[sel], verde_borde.ravel()[sel], bajada.ravel()[sel],
                           subida.ravel()[sel], alto_n.ravel()[sel],
                           minimo(ndre[i:i + 3][:, baja]), minimo(ndre[i:i + 5][:, baja])))
            abierta[baja] = False
        arriba_prev = np.where(ok, arriba, arriba_prev)
        visto |= ok
    sel = np.flatnonzero(abierta)
    nan = np.full(len(sel), np.nan, dtype="float32")
    partes.append((sel + desplazamiento, inicio.ravel()[sel], np.full(len(sel), -1, dtype="int16"),
                   pico.ravel()[sel], piso5.ravel()[sel], piso3.ravel()[sel], piso8.ravel()[sel],
                   verde.ravel()[sel], verde_borde.ravel()[sel], bajada.ravel()[sel],
                   subida.ravel()[sel], alto_n.ravel()[sel], nan, nan))
    cols = ["pix", "ini", "dur", "pico", "piso5", "piso3", "piso8", "verde", "verde_borde", "bajada",
            "subida", "alto", "piso_post3", "piso_post5"]
    return pd.DataFrame({c: np.concatenate([p[k] for p in partes]) for k, c in enumerate(cols)})


def extraer(args):
    tt = pd.concat([pd.read_csv(f, dtype={"distritos": str}) for f in args.teselas])
    salida = S.RAIZ / args.salida
    salida.mkdir(parents=True, exist_ok=True)
    config = S.configurar_sh()
    for _, r in tt.iterrows():
        destino = salida / f"ciclos_{r.nombre}.npz"
        if destino.exists() and not args.rehacer:
            print(f"{r.nombre}: ya extraída")
            continue
        S.ZONAS[r.nombre] = {"titulo": r.nombre, "bbox": (r.oeste, r.sur, r.este, r.norte),
                             "distritos": str(r.distritos).split(), "predios": None, "parcelas": None}
        bbox = S.bbox_utm(r.oeste, r.sur, r.este, r.norte)
        ancho, alto = S.bbox_to_dimensions(bbox, resolution=S.RES)
        fechas, r_ndre, _, _ = S.capas(r.nombre, bbox, args.desde, args.hasta, config, con_radar=False)
        id_dist, cod_dist = S.mascara_distritos(S.ZONAS[r.nombre]["distritos"], bbox, (alto, ancho))
        partes = []
        for f0 in range(0, alto, S.FILAS_FRANJA):
            cubo = S.interpolar(S.franja(r_ndre, f0, f0 + S.FILAS_FRANJA))
            partes.append(ciclos_pixel(cubo, f0 * ancho))
        ev = pd.concat(partes, ignore_index=True)
        ev["id_dist"] = id_dist.ravel()[ev.pix].astype("int16")
        ev = ev[ev.id_dist > 0]                       # solo píxeles dentro de los distritos de la tesela
        np.savez_compressed(destino, **{c: ev[c].to_numpy() for c in ev.columns},
                            cod_dist=np.array(cod_dist, dtype="U6"), fechas=np.array(fechas.strftime("%Y-%m-%d"), dtype="U10"),
                            n_pix_dist=np.bincount(id_dist.ravel(), minlength=len(cod_dist) + 1)[1:])
        print(f"{r.nombre}: {len(ev):,} ciclos en {(id_dist > 0).sum():,} píxeles de distrito")


def pendiente(args):
    """Pendiente (grados) y altitud de cada píxel de la rejilla de 20 m de cada tesela, del Copernicus
    DEM de 30 m (S.pendiente_dem: archivos públicos en AWS, sin cuota). Un pendiente_<tesela>.npz por
    tesela, que `evaluar` usa si existe."""
    tt = pd.concat([pd.read_csv(f, dtype={"distritos": str}) for f in args.teselas])
    salida = S.RAIZ / args.salida
    for _, r in tt.iterrows():
        destino = salida / f"pendiente_{r.nombre}.npz"
        if destino.exists():
            print(f"{r.nombre}: ya tiene pendiente")
            continue
        bbox = S.bbox_utm(r.oeste, r.sur, r.este, r.norte)
        ancho, alto = S.bbox_to_dimensions(bbox, resolution=S.RES)
        pend, alt = S.pendiente_dem(r.oeste, r.sur, r.este, r.norte, bbox, (alto, ancho))
        np.savez_compressed(destino, pend=pend.astype("float16"), alt=alt)
        print(f"{r.nombre}: pendiente mediana {np.nanmedian(pend):.1f} grados, "
              f"{np.nanmean(pend < 3) * 100:.0f}% de píxeles con menos de 3")


def cargar(salida):
    evs, pix_dist = [], {}
    for k, f in enumerate(sorted(Path(salida).glob("ciclos_*.npz"))):
        z = np.load(f, allow_pickle=False)
        cod = z["cod_dist"]
        ev = pd.DataFrame({c: z[c] for c in ["pix", "ini", "dur", "pico", "piso5", "piso3", "id_dist"]
                           + [c for c in ("piso8", "verde", "verde_borde", "bajada", "subida", "alto",
                                          "piso_post3", "piso_post5") if c in z]})
        ev["cod_dist"] = cod[ev.id_dist - 1]
        ev["gid"] = k * 10_000_000 + ev.pix.astype("int64")       # píxel único entre teselas
        ev["tesela"] = f.stem[7:]
        fp = f.with_name(f"pendiente_{f.stem[7:]}.npz")
        if fp.exists():
            p = np.load(fp, allow_pickle=False)
            ev["pend"] = p["pend"].ravel()[ev.pix].astype("float32")
            ev["alt"] = p["alt"].ravel()[ev.pix]
        evs.append(ev)
        for c, n in zip(cod, z["n_pix_dist"]):
            pix_dist[c] = pix_dist.get(c, 0) + int(n)
        fechas = pd.to_datetime(z["fechas"])
    ev = pd.concat(evs, ignore_index=True)
    f_em = fechas[ev.ini.to_numpy()] - pd.Timedelta(days=15)
    ev["semestre"] = f_em.year.astype(str) + "-" + np.where(f_em.month >= 7, "2", "1")
    ev["seco"] = f_em.month >= 7
    ev["dias"] = ev.dur * S.PASO_DIAS
    ev["curso"] = ev.dur < 0
    # Un ciclo en curso vale si emergió hace 165 días o menos (como en el script principal)
    ev.loc[ev.curso, "dias"] = (len(fechas) - 1 - ev.ini[ev.curso]) * S.PASO_DIAS
    return ev, fechas, pix_dist


def base(ev, dmin=S.DURACION[0], dmax=S.DURACION[1], pico=S.MIN_PICO):
    """Ciclo de NDRE admisible: pico y duración del script principal (los en curso solo por edad)."""
    completo = ~ev.curso & (ev.pico >= pico) & (ev.dias >= dmin) & (ev.dias <= dmax)
    en_curso = ev.curso & (ev.dias <= dmax)
    return (completo | en_curso).to_numpy()


def otro_ciclo(ev, valido, pasos):
    """Otro ciclo COMPLETO y válido del mismo píxel a `pasos` o menos (antes o después), en cualquier
    estación: la máscara 'doble' del script principal (allí, dos ciclos en 24 meses)."""
    T = ev.ini.max() + 100
    otros = ev[valido & ~ev.curso.to_numpy()]
    llaves = np.sort(otros.gid.to_numpy() * T + otros.ini.to_numpy())
    k = ev.gid.to_numpy() * T + ev.ini.to_numpy()
    # se resta el propio ciclo (está en llaves si es completo y válido)
    propio = (valido & ~ev.curso.to_numpy()).astype(int)
    return (np.searchsorted(llaves, k + pasos + 1) - np.searchsorted(llaves, k - pasos) - propio) > 0


def seca_local(ev, valido, pasos=MESES_LOCAL):
    """Ciclo seco COMPLETO y válido del mismo píxel a `pasos` o menos (antes o después), como en el script."""
    T = ev.ini.max() + 100
    secos = ev[valido & ev.seco.to_numpy() & ~ev.curso.to_numpy()]
    llaves = np.sort(secos.gid.to_numpy() * T + secos.ini.to_numpy())
    k = ev.gid.to_numpy() * T + ev.ini.to_numpy()
    return (np.searchsorted(llaves, k + pasos + 1) - np.searchsorted(llaves, k - pasos)) > 0


def seca_alguna(ev, valido):
    """Algún ciclo seco completo y válido del píxel en toda la serie (máscara `seca`)."""
    con = set(ev.gid[valido & ev.seco.to_numpy() & ~ev.curso.to_numpy()])
    return ev.gid.isin(con).to_numpy()


def hectareas(ev, sel, dedupe=True):
    """Hectáreas por distrito y semestre; con dedupe cada píxel cuenta una vez por semestre."""
    e = ev[sel]
    if dedupe:
        e = e.drop_duplicates(["gid", "semestre"])
    return e.groupby(["cod_dist", "semestre"]).size().mul(HA).rename("ha")


def evaluar(args):
    ev, fechas, pix_dist = cargar(S.RAIZ / args.salida)
    print(f"{len(ev):,} ciclos, {ev.gid.nunique():,} píxeles, {ev.cod_dist.nunique()} distritos, "
          f"{fechas[0]:%Y-%m-%d} a {fechas[-1]:%Y-%m-%d}")
    b = base(ev)
    reglas = {"ninguna": b}
    for s in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        reglas[f"suelo<{s:.2f}"] = b & (ev.piso5.to_numpy() < s)
    reglas["suelo3<0.10"] = b & (ev.piso3.to_numpy() < 0.10)
    sl = seca_local(ev, b)
    reglas["seca"] = b & seca_alguna(ev, b)
    reglas["seca_local"] = b & sl
    reglas["suelo<0.10 y seca_local"] = b & (ev.piso5.to_numpy() < 0.10) & sl
    reglas["suelo<0.10 o seca_local"] = b & ((ev.piso5.to_numpy() < 0.10) | sl)
    for n in (12, 24, 48):
        reglas[f"doble (otro ciclo <= {n} pasos)"] = b & otro_ciclo(ev, b, n)
    d24 = otro_ciclo(ev, b, 24)
    reglas["doble 24 o suelo<0.10"] = b & (d24 | (ev.piso5.to_numpy() < 0.10))
    reglas["doble 24 o suelo<0.15"] = b & (d24 | (ev.piso5.to_numpy() < 0.15))
    b2 = base(ev, 60, 150)
    reglas["suelo<0.10, 60-150 d"] = b2 & (ev.piso5.to_numpy() < 0.10)
    reglas["suelo<0.10, pico>=0.55"] = base(ev, pico=0.55) & (ev.piso5.to_numpy() < 0.10)
    reglas["suelo<0.10, pico>=0.60"] = base(ev, pico=0.60) & (ev.piso5.to_numpy() < 0.10)
    if "pend" in ev:
        pend = ev.pend.fillna(0).to_numpy()
        s10 = ev.piso5.to_numpy() < 0.10
        for g in (2, 3, 5, 8):
            reglas[f"suelo<0.10, pend<{g}"] = b & s10 & (pend < g)
        # La pendiente separa el bosque seco de ladera del arroz en la costa (valle plano, p90 < 2
        # grados), pero el arroz de sierra (Ayabaca, Morropón) también está en pendiente: la condición
        # se aplica solo por debajo de ALT_COSTA metros.
        costa = ev.alt.to_numpy() < ALT_COSTA
        reglas[f"suelo<0.10, pend<5 (<{ALT_COSTA} m)"] = b & s10 & ((pend < 5) | ~costa)
        # Sierra: la pendiente no discrimina (el arroz está en ladera); se prueba exigir allí el ciclo seco
        reglas["costa pend<5 / sierra seca_local"] = b & s10 & np.where(costa, pend < 5, sl)
        reglas["costa pend<5 / sierra seca"] = b & s10 & np.where(costa, pend < 5, seca_alguna(ev, b))
        # Ciclos en curso al cierre de la serie: en los distritos cañeros de Chiclayo son 30 a 80 % del
        # semestre (la caña sigue verde meses después de que un arrozal se habría cosechado); en los
        # arroceros, 2 a 11 %. Se mide cuánto cambia no contarlos, o contarlos solo si son jóvenes.
        curso = ev.curso.to_numpy()
        reglas["suelo<0.10, pend<5 (<300 m), sin en curso"] = b & s10 & ((pend < 5) | ~costa) & ~curso
        reglas["suelo<0.10, pend<5 (<300 m), en curso<=120 d"] = (b & s10 & ((pend < 5) | ~costa)
                                                                & (~curso | (ev.dias.to_numpy() <= 120)))
    if "piso8" in ev:
        # Ventana de suelo larga (ocho quincenas): para el arroz del Bajo Piura cuyo suelo ya estaba
        # verdoso en las cinco quincenas previas
        for s in (0.08, 0.10, 0.12):
            reglas[f"suelo8<{s:.2f}"] = b & (ev.piso8.to_numpy() < s)
        if "pend" in ev:
            reglas["suelo8<0.10, pend<5 (<300 m)"] = b & (ev.piso8.to_numpy() < 0.10) & ((pend < 5) | ~costa)
        reglas["ninguna, pend<3"] = b & (pend < 3)
        reglas["doble 24, pend<5"] = b & d24 & (pend < 5)
        reglas["doble 24 o suelo<0.15, pend<5"] = b & (d24 | (ev.piso5.to_numpy() < 0.15)) & (pend < 5)
    if "verde" in ev and "pend" in ev:
        # Anticaña: rechazar el ciclo si antes del suelo desnudo hubo una racha de verde más larga que la de un
        # ciclo de arroz. La caña de Tumán llevaba >= 7 quincenas sobre el umbral desde el inicio de la serie.
        v = ev.verde.to_numpy()
        for n in (6, 8, 10):
            reglas[f"suelo<0.10, pend<5 (<300 m), verde<{n}"] = b & s10 & ((pend < 5) | ~costa) & (v < n)
    if "bajada" in ev and "pend" in ev:
        # Anticaña por la forma del apagado previo: la caña madura tarda varias quincenas en bajar de 0.40 a
        # 0.30; el arroz se apaga en una o dos. -1 (sin verde pleno previo) pasa.
        bj = ev.bajada.to_numpy()
        for n in (2, 3, 4):
            reglas[f"suelo<0.10, pend<5 (<300 m), bajada<={n}"] = b & s10 & ((pend < 5) | ~costa) & (bj <= n)
        reglas["suelo<0.12, pend<3"] = b & (ev.piso5.to_numpy() < 0.12) & (pend < 3)
        reglas["suelo<0.15, pend<3"] = b & (ev.piso5.to_numpy() < 0.15) & (pend < 3)

    if "piso_post3" in ev:
        # Forma del ciclo (selva): el arrozal sube rápido a NDRE >= 0.50, se mantiene ahí varias quincenas y al
        # cosecharse cae a suelo o rastrojo; el pasto y la purma oscilan alrededor del umbral sin caer. Se
        # combina con la regla doble (ciclo completo a 24 pasos o menos), que es la máscara de San Martín.
        pp3 = ev.piso_post3.to_numpy(); pp5 = ev.piso_post5.to_numpy()
        piso_min = np.fmin(ev.piso5.to_numpy(), pp3)      # el lado más bajo: antes de emerger o después de cosechar
        sub = ev.subida.to_numpy(); al = ev.alto.to_numpy(); pk = ev.pico.to_numpy()
        formas = {
            "pico>=0.55": pk >= 0.55,
            "pico>=0.60": pk >= 0.60,
            "subida<=3": (sub >= 0) & (sub <= 3),
            "alto>=2": al >= 2,
            "alto>=3": al >= 3,
            "post3<0.20": pp3 < 0.20,
            "post3<0.25": pp3 < 0.25,
            "post5<0.20": pp5 < 0.20,
            "piso_min<0.20": piso_min < 0.20,
            "piso_min<0.15": piso_min < 0.15,
            "piso_min<0.25": piso_min < 0.25,
            "pico>=0.55 y piso_min<0.20": (pk >= 0.55) & (piso_min < 0.20),
            "alto>=2 y piso_min<0.20": (al >= 2) & (piso_min < 0.20),
            "alto>=2 y piso_min<0.25": (al >= 2) & (piso_min < 0.25),
            "pico-piso_min>=0.35": (pk - piso_min) >= 0.35,
            "pico-piso_min>=0.40": (pk - piso_min) >= 0.40,
        }
        for nombre, f in formas.items():
            f = np.where(np.isnan(f.astype("float32")), False, f) if f.dtype != bool else f
            reglas[f"doble 24, {nombre}"] = b & d24 & f
        # las dos campañas con forma de arroz: el otro ciclo también debe cumplirla
        for nombre in ("piso_min<0.20", "alto>=2 y piso_min<0.20", "pico-piso_min>=0.35"):
            bf = b & formas[nombre]
            reglas[f"doble 24 ambos, {nombre}"] = bf & otro_ciclo(ev, bf, 24)
        reglas["forma sola: alto>=2 y piso_min<0.20"] = b & formas["alto>=2 y piso_min<0.20"]

    codigos = sorted(ev.cod_dist.unique())
    ofi = S.siembra_oficial_semestral_distrito(codigos).set_index(["cod_dist", "semestre"]).siembra_oficial_ha
    sems = [s for s in sorted(ev.semestre.unique()) if s in set(ofi.index.get_level_values(1))]
    # La cobertura de la tesela importa: un distrito cortado por el borde no puede dar la cifra oficial
    cobertura = pd.Series(pix_dist).mul(HA).rename("ha_en_teselas")
    filas, por_prov = [], []
    for nombre, sel in reglas.items():
        h = hectareas(ev, sel).rename("sat").reset_index()
        h = h[h.semestre.isin(sems)].merge(ofi.reset_index(), on=["cod_dist", "semestre"], how="outer").fillna(0)
        h = h[h.semestre.isin(sems)]
        fila = {"regla": nombre}
        for s in sems:
            d = h[h.semestre == s]
            fila[f"{s}"] = round(d.sat.sum() / d.siembra_oficial_ha.sum(), 2)
        camp = h.groupby("cod_dist")[["sat", "siembra_oficial_ha"]].sum()
        fila["campaña"] = round(camp.sat.sum() / camp.siembra_oficial_ha.sum(), 2)
        grandes = camp[camp.siembra_oficial_ha >= args.min_oficial]
        err = np.abs(np.log(grandes.sat.clip(lower=1) / grandes.siembra_oficial_ha))
        fila["n_dist"] = len(grandes)
        fila["mediana_|log razon|"] = round(float(err.median()), 2)
        fila["dist_dentro_0.8-1.25"] = int(((grandes.sat / grandes.siembra_oficial_ha).between(0.8, 1.25)).sum())
        filas.append(fila)
        p = camp.assign(prov=camp.index.str[:4]).groupby("prov")[["sat", "siembra_oficial_ha"]].sum()
        por_prov.append((p.sat / p.siembra_oficial_ha).round(2).rename(nombre))
    res = pd.DataFrame(filas)
    pd.set_option("display.width", 250)
    print("\nRazón satélite / MIDAGRI (suma de distritos con dato oficial), por semestre y campaña;")
    print(f"error por distrito sobre los que siembran >= {args.min_oficial:,} ha en la campaña:")
    print(res.to_string(index=False))
    prov = pd.concat(por_prov, axis=1).T
    prov.columns = [f"{c} {PROV.get(c, '')}".strip() for c in prov.columns]
    print("\nRazón por provincia (campaña completa):")
    print(prov.to_string())
    salida = S.RAIZ / args.salida
    res.to_csv(salida / "reglas_resumen.csv", index=False)
    prov.to_csv(salida / "reglas_por_provincia.csv")
    # Detalle de la regla elegida por distrito
    sel = reglas[args.detalle]
    h = hectareas(ev, sel).rename("sat").reset_index().merge(ofi.reset_index(), on=["cod_dist", "semestre"], how="outer")
    h["razon"] = (h.sat / h.siembra_oficial_ha).round(2)
    h["ha_en_teselas"] = h.cod_dist.map(cobertura)
    # mismo nombre que antes (espacios a guion bajo, sin '<'), quitando además lo que Windows no admite
    nombre_csv = "detalle_" + "".join("_" if c == " " else "" if c in '<>:|?*"/' else c for c in args.detalle) + ".csv"
    h.sort_values(["cod_dist", "semestre"]).to_csv(salida / nombre_csv, index=False)
    print(f"\nDetalle por distrito de '{args.detalle}' en {salida}")


PROV = {"2001": "Piura", "2002": "Ayabaca", "2003": "Huancabamba", "2004": "Morropón", "2005": "Paita",
        "2006": "Sullana", "2007": "Talara", "2008": "Sechura", "2401": "Tumbes", "2402": "Contralmirante Villar",
        "2403": "Zarumilla", "1401": "Chiclayo", "1402": "Ferreñafe", "1403": "Lambayeque", "1304": "Chepén",
        "1307": "Pacasmayo", "1312": "Virú", "1305": "Julcán", "2201": "Moyobamba", "2202": "Bellavista",
        "2203": "El Dorado", "2204": "Huallaga", "2205": "Lamas", "2206": "Mariscal Cáceres", "2207": "Picota",
        "2208": "Rioja", "2209": "San Martín", "2210": "Tocache"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="paso", required=True)
    a = sub.add_parser("extraer")
    a.add_argument("--teselas", nargs="+", required=True)
    a.add_argument("--desde", default="2025-07-01")
    a.add_argument("--hasta", default="2026-10-16")
    a.add_argument("--salida", required=True)
    a.add_argument("--rehacer", action="store_true", help="volver a extraer aunque exista el npz")
    a.set_defaults(f=extraer)
    p = sub.add_parser("pendiente")
    p.add_argument("--teselas", nargs="+", required=True)
    p.add_argument("--salida", required=True)
    p.set_defaults(f=pendiente)
    e = sub.add_parser("evaluar")
    e.add_argument("--salida", required=True)
    e.add_argument("--min_oficial", type=float, default=500)
    e.add_argument("--detalle", default="suelo<0.10")
    e.set_defaults(f=evaluar)
    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
