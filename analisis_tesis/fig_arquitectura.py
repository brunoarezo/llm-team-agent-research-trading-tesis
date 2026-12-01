"""Figuras de la arquitectura.

- Figura 1 (fig0_arquitectura.png): los dos equipos que se comparan en H1, el pipeline
  lineal (línea de base) y la mesa autónoma, con el laboratorio común.
- Figura 2 (fig0b_ablacion_lider.png): los equipos A1 y A2 del reemplazo del líder (H3),
  variantes del pipeline lineal.

Cada panel es una columna que se lee de arriba abajo. 1 unidad = 0,1 pulgada y la figura
se inserta a su tamaño, así que los tamaños de letra son los que se imprimen.

Uso: python analisis_tesis/fig_arquitectura.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Times New Roman"})
SALIDA = Path(__file__).parent / "salida_mesa"

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import estilo as E  # noqa: E402

ACENTO = E.AZUL          # quién decide dónde buscar (colores comunes en estilo.py)
FONDO_ACENTO = E.AZUL_TINTE
BORDE = E.BORDE
FONDO = "#f3f3f3"
LAB = "#e6e6e6"
TXT = 8.6                # letra de las cajas, en puntos impresos
YLAB = 9.0               # altura del laboratorio


class Lienzo:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 10, h / 10))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def caja(self, x, y, w, h, texto, tipo="normal", tam=TXT):
        borde, fondo, lw = {"normal": (BORDE, FONDO, 0.8),
                            "acento": (ACENTO, FONDO_ACENTO, 1.6),
                            "blanco": (BORDE, "white", 0.8)}[tipo]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=0.8",
                                         linewidth=lw, edgecolor=borde, facecolor=fondo))
        self.ax.text(x, y, texto, ha="center", va="center", fontsize=tam, linespacing=1.2)

    def flecha(self, x0, y0, x1, y1, doble=False):
        self.ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                         arrowprops=dict(arrowstyle="<|-|>" if doble else "-|>", color=BORDE,
                                         lw=0.9, mutation_scale=9, shrinkA=0, shrinkB=0))

    def linea(self, xs, ys):
        self.ax.plot(xs, ys, color=BORDE, lw=0.9)

    def etiqueta(self, x, y, texto, ha="left"):
        self.ax.text(x, y, texto, ha=ha, va="center", fontsize=7.6, style="italic", color="#333333")

    def titulo(self, x, l1, l2):
        self.ax.text(x, self.h - 1.8, l1, ha="center", va="center", fontsize=9.6, fontweight="bold")
        self.ax.text(x, self.h - 4.0, l2, ha="center", va="center", fontsize=8.4, style="italic")

    def laboratorio(self, titulo, detalle):
        self.ax.add_patch(FancyBboxPatch((1.0, YLAB - 2.6), self.w - 2.0, 5.2,
                                         boxstyle="round,pad=0,rounding_size=0.8",
                                         linewidth=0.9, edgecolor=BORDE, facecolor=LAB))
        self.ax.text(self.w / 2, YLAB + 0.9, titulo, ha="center", va="center",
                     fontsize=9.0, fontweight="bold")
        self.ax.text(self.w / 2, YLAB - 1.1, detalle, ha="center", va="center", fontsize=7.9)

    def leyenda(self, texto):
        self.ax.add_patch(FancyBboxPatch((1.4, 1.6), 2.6, 1.8, boxstyle="round,pad=0,rounding_size=0.4",
                                         linewidth=1.6, edgecolor=ACENTO, facecolor=FONDO_ACENTO))
        self.ax.text(4.8, 2.5, texto, ha="left", va="center", fontsize=8.2)

    def guardar(self, nombre):
        SALIDA.mkdir(exist_ok=True)
        self.fig.savefig(SALIDA / nombre, dpi=300)
        print(SALIDA / nombre)


def alto(t):
    return 5.2 if t.count("\n") < 2 else 6.4


# =============== Figura 1: pipeline lineal y mesa autónoma ===============
L = Lienzo(59, 66)
CW = 17.0
XA, XB = 14.5, 42.5

L.titulo(XA, "(a) Pipeline lineal", "línea de base (baseline)")
pasos = [(57.0, "Orquestador\nregla fija: explorar\no explotar", "acento"),
         (48.5, "Investigador\npropone 20 ideas", "normal"),
         (41.0, "Programador\nescribe el código", "normal"),
         (33.5, "Crítico y gestor\nde riesgo filtran", "normal"),
         (26.0, "Mejora y\naprendizaje", "normal"),
         (18.5, "Memoria", "blanco")]
for y, t, tipo in pasos:
    L.caja(XA, y, CW, alto(t), t, tipo)
for (y0, t0, _), (y1, t1, _) in zip(pasos, pasos[1:]):
    L.flecha(XA, y0 - alto(t0) / 2, XA, y1 + alto(t1) / 2)
# la idea programada va al laboratorio (afuera) y el veredicto vuelve al crítico (adentro)
x_env, x_ver = XA + CW / 2 + 2.4, XA + CW / 2 + 1.1
L.linea([XA + CW / 2, x_env], [41.0, 41.0])
L.flecha(x_env, 41.0, x_env, YLAB + 2.6)
L.linea([x_ver, x_ver], [YLAB + 2.6, 33.5])
L.flecha(x_ver, 33.5, XA + CW / 2, 33.5)
L.etiqueta(x_env + 0.6, 37.0, "envía\nla idea")
L.etiqueta(x_env + 0.6, 29.0, "vuelve el\nveredicto")
# memoria -> sesión siguiente (bucle por la izquierda)
x_b = XA - CW / 2 - 1.0
L.linea([XA - CW / 2, x_b, x_b], [18.5, 18.5, 48.5])
L.flecha(x_b, 48.5, XA - CW / 2, 48.5)
L.ax.text(x_b - 0.6, 33.5, "sesión siguiente", rotation=90, ha="center", va="center",
          fontsize=7.4, style="italic", color="#333333")

L.titulo(XB, "(b) Mesa autónoma", "arquitectura evaluada")
sw, dx = 8.2, 4.4
for x_off, y, t in [(-dx, 56.8, "Investigador"), (dx, 56.8, "Forense"),
                    (-dx, 50.6, "Escéptico\nestadístico"), (dx, 50.6, "Escéptico\noperativo")]:
    L.caja(XB + x_off, y, sw, 5.2, t)
L.caja(XB, 40.0, CW, 6.4, "Líder\nplanifica y reparte\nlos 23 envíos", "acento")
L.flecha(XB, 48.0, XB, 43.2, doble=True)
L.caja(XB, 29.0, CW, 6.4, "Memoria v2 y\nherramientas MCP", "blanco")
L.flecha(XB, 36.8, XB, 32.2, doble=True)
# solo el líder habla con el laboratorio: envío a la izquierda, veredicto a la derecha
xl, xr = XB - CW / 2 - 0.9, XB + CW / 2 + 0.9
L.linea([XB - CW / 2, xl, xl], [40.0, 40.0, 20.0])
L.flecha(xl, 20.0, xl, YLAB + 2.6)
L.flecha(xr, YLAB + 2.6, xr, 20.0)
L.linea([xr, xr, XB + CW / 2], [20.0, 40.0, 40.0])
L.etiqueta(xl + 0.8, 17.0, "envía\nideas")
L.etiqueta(xr - 0.8, 17.0, "recibe el\nveredicto", ha="right")

L.laboratorio("Laboratorio de validación, el mismo para los dos equipos",
              "backtest con costos · optimización por meseta · Deflated Sharpe Ratio · "
              "estrés de costos · fuera de muestra")
L.leyenda("En azul, quién decide dónde buscar: es lo que distingue a los dos equipos.")
L.guardar("fig0_arquitectura.png")

# =============== Figura 2: reemplazo del líder (H3) ===============
L = Lienzo(40, 58)
X, CW2 = 20.0, 26.0
L.titulo(X, "Reemplazo del líder (H3)", "equipos A1 y A2, variantes del pipeline lineal")
top = L.h - 9.0
L.caja(X, top, CW2, 5.2, "Pipeline lineal de la Figura 1\ncon memoria v2")
bw, bdx = 12.2, 6.6
ya = top - 11.0
L.caja(X - bdx, ya, bw, 7.6, "A1\nel investigador\nelige la celda", "acento")
L.caja(X + bdx, ya, bw, 7.6, "A2\nThompson sampling\nelige la celda", "acento")
for s in (-1, 1):
    L.flecha(X + s * bdx, top - 2.6, X + s * bdx, ya + 3.8)
yi = ya - 11.0
L.caja(X, yi, CW2, 5.2, "Investigador\npropone una idea por celda")
for s in (-1, 1):
    L.flecha(X + s * bdx, ya - 3.8, X + s * bdx, yi + 2.6)
yp = yi - 9.5
L.caja(X, yp, CW2, 6.4, "Programador, crítico, gestor\nde riesgo y mejora, como en\nel pipeline lineal")
L.flecha(X, yi - 2.6, X, yp + 3.2)
L.flecha(X, yp - 3.2, X, YLAB + 2.6)
L.laboratorio("Laboratorio de validación, el mismo de la Figura 1",
              "backtest con costos · meseta · Deflated Sharpe Ratio · estrés de costos")
L.leyenda("En azul, lo único que cambia entre A1 y A2.")
L.guardar("fig0b_ablacion_lider.png")
