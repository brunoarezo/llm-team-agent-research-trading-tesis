"""Paleta y estilo común de todas las figuras de la tesis.

La paleta está validada para daltonismo: la separación entre el azul y el
naranja es de ΔE 24,7 bajo simulación de protanopía, muy por encima del piso
de 8. Eso importa porque **dentro y fuera de muestra es la distinción que más
se repite en toda la tesis**, y no puede depender de que el lector distinga
dos colores.

CONVENCIÓN DE COLOR, FIJA EN TODO EL DOCUMENTO
    Azul     = dentro de muestra (in-sample)
    Naranja  = fuera de muestra (out-of-sample)

    El color sigue a la entidad, nunca a su valor: el naranja no se vuelve
    rojo porque los resultados sean malos. Para eso están las anotaciones.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.dates as mdates

# Categóricos — dentro/fuera de muestra
IS = "#2a78d6"
OOS = "#eb6834"

# Rampa categórica, en orden fijo. El orden ES el mecanismo de seguridad para
# daltonismo: se validó que cada par adyacente mantiene separación suficiente,
# así que asignar por posición y nunca ciclar es lo que la conserva.
#
# Con más de cuatro series no se añade un quinto color: se agrupa el resto en
# "otros" o se separa en gráficos pequeños. Un color inventado rompe la
# validación en silencio.
CATEGORICO = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")

# Para dispersión y gráficos pequeños, donde TODOS los pares coexisten en
# pantalla y no solo los adyacentes, el límite baja a tres.
CATEGORICO_DISPERSION = CATEGORICO[:3]

# Estado. Nunca se usan como serie, y siempre acompañados de texto: un color
# de estado no debe cargar significado por sí solo.
BIEN = "#0ca30c"
AVISO = "#fab219"
GRAVE = "#ec835a"
CRITICO = "#d03b3b"

# Superficie y tinta
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
APAGADO = "#898781"
REJILLA = "#e1e0d9"
EJE = "#c3c2b7"


def aplicar() -> None:
    """Fija el estilo global. Se llama una vez por notebook."""
    mpl.rcParams.update({
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": TINTA,
        "axes.labelcolor": TINTA_2,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 12,
        "axes.titleweight": "600",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": 9,
        # Sin marco: los ejes son chrome, no dato. Solo se conservan los dos
        # que sitúan la escala.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": EJE,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "xtick.color": APAGADO,
        "ytick.color": APAGADO,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,     # marcas finas, 2px
        "lines.solid_capstyle": "round",
        "figure.dpi": 110,
        "figure.autolayout": False,
    })


def eje_fechas(ax) -> None:
    """Rótulos de fecha que se adaptan a la densidad del eje.

    Sin esto, un eje de varios años en un panel estrecho apila las fechas unas
    sobre otras hasta volverlas ilegibles. `ConciseDateFormatter` elige la
    granularidad según el rango y no repite el año en cada marca.
    """
    localizador = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(localizador)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(localizador))


def anotar(ax, texto: str, x, y, color: str = TINTA_2, **kw) -> None:
    """Etiqueta directa sobre el gráfico.

    Se usan de forma selectiva —el final de una curva, un extremo— y nunca
    sobre cada punto: una etiqueta en todos los puntos deja de ser una
    etiqueta y pasa a ser ruido.
    """
    ax.annotate(texto, xy=(x, y), color=color, fontsize=9,
                fontweight="600", va="center", **kw)
