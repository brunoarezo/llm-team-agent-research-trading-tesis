"""Figuras del diseño temporal de los datos: esquema (Figura 2) y cobertura por instrumento (Figura 4).

Usa el inicio de cada serie (eda/resumen.csv) y los cortes congelados del laboratorio
(team_agent/config/splits_congelados.json, mediana entre marcos temporales).
Uso: python analisis_tesis/fig_datos.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from matplotlib.patches import Patch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "salida_datos"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import estilo as E  # noqa: E402

# Colores comunes (estilo.py): ajuste en azul claro, evaluación en azul, datos posteriores en naranja.
AJUSTE, EVAL, ADEL = E.AZUL_CLARO, E.AZUL, E.NARANJA
INK, MUTED = E.TINTA, E.TENUE
FWD0, FWD1 = pd.Timestamp("2026-09-19"), pd.Timestamp("2026-11-27")

res = pd.read_csv(REPO / "analisis_tesis/eda/resumen.csv", parse_dates=["inicio", "fin"])
sp = json.load(open(REPO / "team_agent/config/splits_congelados.json", encoding="utf-8"))
filas = []
for k, v in sp.items():
    s = k.split("@")[0]
    sym, tf = s.rsplit("_", 1)
    filas.append((sym, pd.Timestamp(v["es_hasta"][:10]), pd.Timestamp(v["oos_desde"][:10])))
cortes = pd.DataFrame(filas, columns=["sym", "es1", "oos0"]).groupby("sym").median()
res = res.join(cortes, on="instrumento")

ORDEN = E.ORDEN_CLASES

# ---------------- Ejemplo A: una barra por instrumento ----------------
fig, ax = plt.subplots(figsize=(6.0, 7.4))
y, ticks, labs, grupos = 0, [], [], []
for coh, titulo in [("nucleo", "Núcleo (19 instrumentos, desde la sesión 1)"),
                    ("ampliacion", "Ampliación (16 instrumentos, desde la sesión 281)")]:
    sub = res[res.cohorte == coh].copy()
    sub["o"] = sub.clase.map(ORDEN.index)
    sub = sub.sort_values(["o", "inicio", "instrumento"])
    grupos.append((y, titulo))
    y += 1.3
    clase_prev = None
    for _, r in sub.iterrows():
        if clase_prev is not None and r.clase != clase_prev:
            y += 0.35
        clase_prev = r.clase
        h = 0.72
        ax.barh(y, (r.es1 - r.inicio).days, left=r.inicio, height=h, color=AJUSTE, lw=0)
        ax.barh(y, (r.fin - r.oos0).days, left=r.oos0, height=h, color=EVAL, lw=0)
        ax.barh(y, (FWD1 - FWD0).days, left=FWD0, height=h, color=ADEL, lw=0)
        ticks.append(y); labs.append(f"{r.instrumento}  ({r.clase})")
        y += 1
    y += 0.6
for y0, t in grupos:
    ax.text(pd.Timestamp("2017-12-01"), y0 + 0.2, t, ha="left", va="center", fontsize=9, fontweight="bold")
ax.set_yticks(ticks, labs, fontsize=7.2)
ax.invert_yaxis()
ax.set_xlim(pd.Timestamp("2017-12-01"), pd.Timestamp("2027-01-15"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color=AJUSTE, label="Tramo de ajuste (se eligen parámetros)"),
                   Patch(color=EVAL, label="Tramo de evaluación fuera de muestra"),
                   Patch(color=ADEL, label="Test hacia adelante (19/09 al 27/11/2026)")],
          loc="upper center", bbox_to_anchor=(0.42, -0.04), ncol=1, frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_datos_por_instrumento.png", dpi=300)

# ---------------- Ejemplo B: esquema del diseño de datos ----------------
fig, ax = plt.subplots(figsize=(6.0, 3.6))
X0, X1 = pd.Timestamp("2017-07-01"), pd.Timestamp("2027-06-01")
ax.set_xlim(X0, X1)
ax.set_ylim(0, 10)
ax.axis("off")
t0, es1, oos0, t1 = pd.Timestamp("2018-01-01"), pd.Timestamp("2022-05-11"), pd.Timestamp("2022-06-13"), pd.Timestamp("2026-09-18")
yb, hb = 7.0, 1.7
ax.barh(yb, (es1 - t0).days, left=t0, height=hb, color=AJUSTE, lw=0)
ax.barh(yb, (t1 - oos0).days, left=oos0, height=hb, color=EVAL, lw=0)
ax.barh(yb, (FWD1 - FWD0).days, left=FWD0, height=hb, color=ADEL, lw=0)
ax.text(t0 + (es1 - t0) / 2, yb, "Ajuste\n(primera mitad de las barras)", ha="center", va="center", fontsize=10, color=INK)
ax.text(oos0 + (t1 - oos0) / 2, yb, "Evaluación fuera de muestra\n(segunda mitad)", ha="center", va="center", fontsize=10, color="white")
ax.annotate("embargo", xy=(es1 + (oos0 - es1) / 2, yb + hb / 2), xytext=(es1, yb + 2.2),
            ha="center", fontsize=9.5, style="italic", color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("hacia adelante (H4)", xy=(FWD0 + (FWD1 - FWD0) / 2, yb + hb / 2), xytext=(pd.Timestamp("2025-10-01"), yb + 2.2),
            ha="center", fontsize=9.5, style="italic", color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
for d, lab in [(t0, "ene. 2018"), (es1, "may. 2022"), (t1, "sep. 2026")]:
    ax.plot([d, d], [yb - hb / 2 - 0.1, yb - hb / 2 - 0.55], color=MUTED, lw=0.8)
    ax.text(d, yb - hb / 2 - 1.0, lab, ha="center", va="center", fontsize=9.5, color=MUTED)
cajas = [("Universo", "19 del núcleo: divisas, índices,\nmetales y energía; 16 de la\nampliación: acciones, cripto\ny dos índices"),
         ("Datos", "Barras de 5 minutos del bróker,\nremuestreadas a 15 y 30\nminutos y a 1, 2 y 4 horas"),
         ("Criptomonedas", "Casi todas empiezan en 2021:\nsu corte cae entre fines\nde 2022 y 2024")]
ancho = (X1 - X0) / 3
for i, (tt, tx) in enumerate(cajas):
    xl = X0 + ancho * i + pd.Timedelta(days=40)
    w = ancho - pd.Timedelta(days=80)
    ax.add_patch(FancyBboxPatch((mdates.date2num(xl), 0.2), mdates.date2num(xl + w) - mdates.date2num(xl), 3.6,
                                boxstyle="round,pad=0,rounding_size=40", lw=0.8, ec="#bdbdbd", fc="#f6f6f6",
                                mutation_aspect=0.02))
    xc = xl + w / 2
    ax.text(xc, 3.25, tt, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(xc, 1.75, tx, ha="center", va="center", fontsize=9, color=INK, linespacing=1.2)
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
fig.savefig(OUT / "fig_datos_esquema.png", dpi=300)
print("ok")
