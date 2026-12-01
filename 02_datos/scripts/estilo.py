"""
Tipografía y estilo común de todas las figuras del proyecto: Barlow Condensed.

Es la familia que la Revista Moneda usa en sus gráficos y cuadros, y está bajo licencia SIL Open
Font License, de modo que puede acompañar al repositorio. Los archivos viven en `fuentes/`, junto
a este módulo, y se registran en matplotlib al importarlo: no hace falta instalar nada en el
sistema ni en el equipo de quien replique el proyecto.

Uso: importarlo ANTES de crear cualquier figura (basta la importación, que ya aplica el estilo).

    import matplotlib
    matplotlib.use("Agg")
    import estilo  # noqa: F401

Si por cualquier motivo las fuentes no están, se avisa una vez y matplotlib sigue con su
tipografía por defecto: ninguna figura deja de generarse por esto.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
from matplotlib import font_manager

# matplotlib avisa por consola cada vez que sustituye un peso que no encuentra ("Failed to find
# font weight bold, now using 600"): en mathtext cae en la SemiBold, que es justamente la que usa
# la revista para resaltar, así que la sustitución es la deseada. Aquí abajo se comprueba por
# nuestra cuenta que la familia esté disponible, de modo que silenciar este aviso no oculta nada.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

FUENTES = Path(__file__).resolve().parent / "fuentes"
FAMILIA = "Barlow Condensed"
# Barlow Condensed es más angosta y de ojo menor que DejaVu Sans, la tipografía por defecto de
# matplotlib: con el mismo cuerpo se lee bastante más chica. El tamaño base compensa esa diferencia
# (afecta a los rótulos que no piden un tamaño explícito: ejes y marcas); los tamaños escritos a
# mano en los scripts de figuras se subieron un 20% de una vez, en la misma proporción.
TAMANO_BASE = 13.0
_aplicado = False


def registrar() -> bool:
    """Registra los .ttf de fuentes/ en matplotlib. True si la familia quedó disponible."""
    for ttf in sorted(FUENTES.glob("*.ttf")):
        try:
            font_manager.fontManager.addfont(str(ttf))
        except Exception:
            pass
    return FAMILIA in {f.name for f in font_manager.fontManager.ttflist}


def aplicar(tamano: float = TAMANO_BASE) -> bool:
    """Aplica la tipografía y los rasgos comunes a los rcParams. Idempotente."""
    global _aplicado
    hay = registrar()
    if not hay and not _aplicado:
        warnings.warn(f"No se encontró {FAMILIA} en {FUENTES}; se usa la tipografía por defecto.")
    if hay:
        # Barlow Condensed no trae alfabeto griego (γ de gamma0, σ) ni superíndices (⁰), que sí
        # aparecen en los rótulos del radar. Para que matplotlib complete glifo por glifo hay que
        # dar la lista de familias en font.family: con font.family="sans-serif" más una lista en
        # font.sans-serif solo se elige la primera que exista y los glifos faltantes salen en blanco.
        matplotlib.rcParams["font.family"] = [FAMILIA, "DejaVu Sans"]
        matplotlib.rcParams["font.sans-serif"] = [FAMILIA, "DejaVu Sans"]
        matplotlib.rcParams["font.size"] = tamano
        # mathtext (los pocos rótulos con $...$) en la misma familia, no en Computer Modern
        matplotlib.rcParams["mathtext.fontset"] = "custom"
        for k in ("mathtext.rm", "mathtext.it", "mathtext.bf"):
            matplotlib.rcParams[k] = FAMILIA + {"mathtext.it": ":italic", "mathtext.bf": ":bold"}.get(k, "")
        matplotlib.rcParams["axes.unicode_minus"] = False   # el signo menos tipográfico no está en Barlow
    _aplicado = True
    return hay


aplicar()
