"""Estilo común de todas las figuras de la tesis.

Cada script de figuras importa este módulo y llama a `aplicar()` antes de dibujar, así
todas comparten letra, tamaños, colores y resolución.

Colores (una sola paleta para toda la tesis):
- Equipos, fijos en todas las figuras de resultados: AZUL la mesa autónoma y AZUL_CLARO
  el pipeline lineal (línea de base). Ver EQUIPOS.
- AZUL es también el color de una serie única (volatilidad, el instrumento de cada panel),
  el acento de los diagramas (lo que distingue a un equipo de otro) y el tramo de
  evaluación; AZUL_CLARO, el tramo de ajuste.
- NARANJA: solo los datos posteriores al experimento (test hacia adelante) y el polo
  negativo de la escala divergente.
- GRIS / GRIS_CLARO: contexto neutro (las otras series de un panel).

Las figuras se dibujan a 6 pulgadas de ancho, el ancho con que se insertan en el
documento (432 pt), así que los tamaños de letra son los que se imprimen.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

ANCHO = 6.0          # pulgadas
DPI = 300

AZUL = "#1f5bb5"
AZUL_CLARO = "#7ea7e6"
AZUL_TINTE = "#dce6f5"   # fondo de las cajas destacadas en los diagramas
NARANJA = "#e0661f"
GRIS = "#9a9a9a"
GRIS_CLARO = "#dadada"
GRILLA = "#e6e6e6"
TINTA = "#222222"
TENUE = "#666666"
BORDE = "#4a4a4a"

# Nombre y color de cada equipo, con la clave que usan las bases de datos.
EQUIPOS = {"control": ("Pipeline lineal", AZUL_CLARO), "mesa": ("Mesa autónoma", AZUL)}

# Escala divergente (correlaciones): naranja negativo, gris casi blanco en cero, azul positivo.
DIVERGENTE = LinearSegmentedColormap.from_list("tesis_divergente", [NARANJA, "#f4f4f4", AZUL])

# Orden de las clases de activo en todas las figuras y tablas.
ORDEN_CLASES = ["Divisas", "Índices EE. UU.", "Índices intl.", "Metales", "Energía",
                "Acciones EE. UU.", "Cripto"]


def aplicar():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "text.color": TINTA,
        "axes.labelcolor": TINTA,
        "xtick.color": BORDE,
        "ytick.color": BORDE,
        "axes.edgecolor": BORDE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRILLA,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=[AZUL, AZUL_CLARO, NARANJA, GRIS]),
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "figure.constrained_layout.use": True,
    })


def figura(alto, **kw):
    """Figura de ANCHO pulgadas por `alto`."""
    return plt.subplots(figsize=(ANCHO, alto), **kw)


def coma_decimal(eje, decimales=None):
    """Números del eje con coma decimal y punto de miles, como en el texto."""
    def f(x, _):
        s = f"{x:,.{decimales}f}" if decimales is not None else f"{x:,g}"
        return s.replace(",", "§").replace(".", ",").replace("§", ".").replace("-", "−")
    eje.set_major_formatter(FuncFormatter(f))


def guardar(fig, ruta):
    """Guarda sin recortar, para que la figura conserve el ancho de inserción."""
    fig.savefig(ruta, dpi=DPI)
    plt.close(fig)
