"""Genera `notebooks/panorama.ipynb`.

Se construye desde un script y no se edita a mano para que el diff en git sea
legible: un `.ipynb` editado directamente se llena de ids de celda y salidas.

Se regenera con:  python notebooks/_build_panorama.py
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
celdas = []

celdas.append(md("""\
# Panorama del experimento

Todo lo que ha producido el sistema, de un vistazo: cuántas ideas se propusieron,
**dónde se van muriendo**, qué sobrevive y qué aspecto tienen las que llegan al
final.

El cuaderno hermano, [estrategia.ipynb](estrategia.ipynb), mira **una** estrategia
en detalle. Éste mira **todas**.

> Convención de color, fija en toda la tesis: **azul = dentro de muestra**,
> **naranja = fuera de muestra**. Los colores de estado —verde, rojo— siempre van
> acompañados de texto: un color nunca carga el significado solo.
"""))

celdas.append(code("""\
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

from team_agent.analysis import carga, estilo
from team_agent.analysis import panorama as pan

estilo.aplicar()
_defecto = "../experiment" if Path.cwd().name == "notebooks" else "experiment"
EXPERIMENTO = Path(os.environ.get("TESIS_EXPERIMENT_DIR", _defecto))

# Cuántas estrategias mostrar en las rejillas de curvas.
TOP_N = 50

est = pan.estrategias(EXPERIMENTO)
ses = pan.sesiones(EXPERIMENTO)

print(f"{len(ses)} sesiones · {len(est)} ideas con código pedido · "
      f"{int(est.aprobada.sum())} aprobadas")"""))


celdas.append(md("""\
## Dónde mueren las ideas

El embudo es el resumen del sistema entero. Cada peldaño es una etapa que hay
que superar, y el ancho de la barra dice cuántas llegan.

**La proporción de cada caída es un dato de la tesis, no ruido operativo**: un
modelo que falla escribiendo código y otro que falla produciendo robustez son
diferencias distintas y comparables.
"""))

celdas.append(code("""\
emb = pan.embudo(est)
etapas = est.etapa.value_counts()

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.6),
                              gridspec_kw={"width_ratios": [1.25, 1]})

# --- El embudo: cuantas quedan vivas en cada peldano ---
y = np.arange(len(emb))
ax.barh(y, emb.values, height=0.62, color=estilo.IS, alpha=0.85)
for i, (nombre, v) in enumerate(emb.items()):
    pct = v / emb.iloc[0] if emb.iloc[0] else 0
    ax.annotate(f"{v}   ({pct:.0%})", xy=(v, i), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9,
                color=estilo.TINTA_2, fontweight="600")
ax.set_yticks(y, emb.index)
ax.invert_yaxis()
ax.set_xticks([])
ax.grid(False)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(0, emb.iloc[0] * 1.45 if emb.iloc[0] else 1)
ax.set_title("Cuántas sobreviven a cada etapa")

# --- Donde cae cada una ---
ORDEN = ["coder", "optimizer", "gates", "aprobada"]
NOMBRES = {"coder": "Cae escribiendo el código", "optimizer": "Cae en el optimizador",
           "gates": "Cae en los gates", "aprobada": "Aprobada"}
vals = [int(etapas.get(k, 0)) for k in ORDEN]
colores = list(estilo.CATEGORICO[:3]) + [estilo.BIEN]

y2 = np.arange(len(ORDEN))
ax2.barh(y2, vals, height=0.62, color=colores, alpha=0.85)
for i, v in enumerate(vals):
    if v:
        ax2.annotate(str(v), xy=(v, i), xytext=(7, 0), textcoords="offset points",
                     va="center", fontsize=9, color=estilo.TINTA_2, fontweight="600")
ax2.set_yticks(y2, [NOMBRES[k] for k in ORDEN])
ax2.invert_yaxis()
ax2.set_xticks([])
ax2.grid(False)
ax2.spines["bottom"].set_visible(False)
ax2.set_xlim(0, max(vals + [1]) * 1.35)
ax2.set_title("Dónde cae cada idea")

fig.tight_layout()"""))


celdas.append(md("""\
## Por qué se rechazan

El texto de cada veto lleva cifras concretas —*"DSR 0.41 tras 25 ensayos"*—, así
que contar cadenas literales daría un motivo distinto por estrategia y ningún
patrón. Aquí se agrupan en familias comparables.

Una estrategia puede caer por varios motivos a la vez; se cuenta el primero.
"""))

celdas.append(code("""\
fam = est[~est.aprobada].familia_rechazo.value_counts()

fig, ax = plt.subplots(figsize=(11, 0.42 * len(fam) + 1.6))
y = np.arange(len(fam))
ax.barh(y, fam.values, height=0.6, color=estilo.OOS, alpha=0.85)
for i, v in enumerate(fam.values):
    ax.annotate(f"{v}", xy=(v, i), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9, color=estilo.TINTA_2, fontweight="600")
ax.set_yticks(y, fam.index)
ax.invert_yaxis()
ax.set_xticks([])
ax.grid(False)
ax.spines["bottom"].set_visible(False)
ax.set_xlim(0, fam.max() * 1.2)
ax.set_title(f"Motivo de rechazo  ·  {len(est[~est.aprobada])} ideas descartadas")
fig.tight_layout()"""))


celdas.append(md("""\
## Qué propone el investigador

Sobre qué instrumentos, en qué marcos temporales. Un reparto muy concentrado
significaría que el equipo está explorando poco, y eso es medible.
"""))

celdas.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))

for ax, col, titulo in ((axes[0], "symbol", "Por instrumento"),
                        (axes[1], "timeframe", "Por marco temporal"),
                        (axes[2], "session_num", "Por sesión")):
    cuenta = est[col].value_counts()
    if col == "timeframe":
        orden = [t for t in ("15min", "30min", "1h", "2h", "4h") if t in cuenta.index]
        cuenta = cuenta.reindex(orden)
    elif col == "session_num":
        cuenta = cuenta.sort_index()

    aprob = est[est.aprobada][col].value_counts().reindex(cuenta.index).fillna(0)

    x = np.arange(len(cuenta))
    ax.bar(x, cuenta.values, color=estilo.EJE, width=0.68, label="Propuestas")
    ax.bar(x, aprob.values, color=estilo.BIEN, width=0.68, label="Aprobadas")
    ax.set_xticks(x, [str(i) for i in cuenta.index], rotation=90 if col == "symbol" else 0,
                  fontsize=8)
    ax.set_title(titulo)
    ax.grid(axis="y")

axes[0].set_ylabel("Ideas")
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncols=2, borderaxespad=0,
               fontsize=8.5)
fig.tight_layout()"""))


celdas.append(md("""\
## Las que llegaron a backtestearse

Cada punto es una estrategia que sobrevivió al optimizador. El eje horizontal es
lo que consiguió **donde se ajustó**; el vertical, **donde no había visto los
datos**.

La diagonal es la línea de "se comporta igual en los dos tramos". Los puntos muy
por debajo son sobreajuste: brillaban donde se las entrenó y se apagaron
después.
"""))

celdas.append(code("""\
con_bt = est[est.sharpe_oos.notna()]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

# --- Dentro frente a fuera de muestra ---
if len(con_bt):
    lim = float(max(abs(con_bt.sharpe_is).max(), abs(con_bt.sharpe_oos).max())) * 1.15
    ax.plot([-lim, lim], [-lim, lim], color=estilo.EJE, linewidth=1,
            linestyle=(0, (4, 4)), zorder=1)
    ax.axhline(0, color=estilo.EJE, linewidth=0.8)
    ax.axvline(0, color=estilo.EJE, linewidth=0.8)

    for aprobada, grupo in con_bt.groupby("aprobada"):
        ax.scatter(grupo.sharpe_is, grupo.sharpe_oos, s=58,
                   color=estilo.BIEN if aprobada else estilo.APAGADO,
                   edgecolor=estilo.SUPERFICIE, linewidth=1.4, zorder=3,
                   label="Aprobada" if aprobada else "Vetada")
    for _, f in con_bt[con_bt.aprobada].iterrows():
        ax.annotate(f["symbol"].upper(), xy=(f.sharpe_is, f.sharpe_oos),
                    xytext=(8, 6), textcoords="offset points", fontsize=8.5,
                    color=estilo.TINTA_2, fontweight="600")

    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Sharpe donde se ajustó")
    ax.set_ylabel("Sharpe fuera de muestra")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
    ax.set_title("Dentro frente a fuera de muestra", pad=28)

# --- Frente a comprar y esperar ---
comp = con_bt[con_bt.exceso_sobre_referencia.notna()] if "exceso_sobre_referencia" in con_bt else con_bt.iloc[:0]
if len(comp):
    ax2.axhline(0, color=estilo.EJE, linewidth=1.2, linestyle=(0, (4, 4)))
    for aprobada, grupo in comp.groupby("aprobada"):
        ax2.scatter(grupo.tiempo_en_mercado, grupo.exceso_sobre_referencia, s=58,
                    color=estilo.BIEN if aprobada else estilo.APAGADO,
                    edgecolor=estilo.SUPERFICIE, linewidth=1.4, zorder=3,
                    label="Aprobada" if aprobada else "Vetada")
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax2.set_xlabel("Tiempo dentro del mercado")
    ax2.set_ylabel("Sharpe menos el de comprar y esperar")
    ax2.annotate("por encima: aporta sobre el activo", xy=(0.02, 0.96),
                 xycoords="axes fraction", fontsize=8.5, color=estilo.APAGADO)
    ax2.annotate("por debajo: es el activo, con fricción", xy=(0.02, 0.03),
                 xycoords="axes fraction", fontsize=8.5, color=estilo.APAGADO)
    ax2.set_title("Frente a comprar y esperar", pad=28)
    ax2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
else:
    ax2.text(0.5, 0.5, "sin contraste registrado todavía\\n(decisions/0039)",
             transform=ax2.transAxes, ha="center", color=estilo.APAGADO)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.grid(False)

fig.tight_layout()"""))


celdas.append(md("""\
## Las mejores, una a una

Rejilla de curvas de capital, ordenadas por Sharpe **fuera de muestra**. Ordenar
por el tramo de dentro premiaría el sobreajuste, que es justo lo contrario de lo
que interesa.

Cada panel: azul donde se ajustó, naranja la prueba de verdad, encadenadas. La
línea de puntos marca el corte.
"""))

celdas.append(code("""\
SOLO_APROBADAS = False   # False incluye las vetadas que llegaron a backtest

top = pan.mejores(est, TOP_N, solo_aprobadas=SOLO_APROBADAS)
print(f"{len(top)} estrategias con curva "
      f"({'solo aprobadas' if SOLO_APROBADAS else 'aprobadas y vetadas'})")

if len(top):
    cols = min(4, len(top))
    filas = -(-len(top) // cols)
    fig, axes = plt.subplots(filas, cols, figsize=(3.1 * cols, 2.3 * filas),
                             squeeze=False)

    for ax, (_, f) in zip(axes.flat, top.iterrows()):
        try:
            e = carga.cargar(f["id"], EXPERIMENTO)
        except Exception:
            ax.axis("off"); continue

        eq_is = e.dentro.equity
        eq_oos = e.fuera.equity * (eq_is.iloc[-1] if len(eq_is) else 1.0)
        ax.plot(eq_is.index, eq_is.values, color=estilo.IS, linewidth=1.4)
        ax.plot(eq_oos.index, eq_oos.values, color=estilo.OOS, linewidth=1.4)
        if len(eq_is):
            ax.axvline(eq_is.index[-1], color=estilo.EJE, linewidth=0.8,
                       linestyle=(0, (3, 3)))
        ax.axhline(1.0, color=estilo.EJE, linewidth=0.7)

        marca = "APROBADA · " if f["aprobada"] else ""
        ax.set_title(f"{marca}{f['symbol'].upper()} {f['timeframe']}   "
                     f"Sharpe {f['sharpe_oos']:.2f}",
                     fontsize=9.5,
                     color=estilo.BIEN if f["aprobada"] else estilo.TINTA_2)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_visible(False)

    for ax in axes.flat[len(top):]:
        ax.axis("off")

    fig.suptitle("Curvas de capital, de mejor a peor Sharpe fuera de muestra",
                 x=0.008, ha="left", fontsize=12, fontweight="600", color=estilo.TINTA)
    fig.tight_layout()"""))


celdas.append(md("""\
## La tabla completa

Todo lo anterior en números, ordenable. `etapa` dice hasta dónde llegó cada idea.
"""))

celdas.append(code("""\
COLUMNAS = ["session_num", "symbol", "timeframe", "name", "etapa",
            "n_trades_oos", "sharpe_is", "sharpe_oos", "deflated_sharpe",
            "plateau_width", "familia_rechazo"]

tabla = est[COLUMNAS].rename(columns={
    "session_num": "sesión", "symbol": "activo", "timeframe": "marco",
    "name": "idea", "n_trades_oos": "ops OOS", "sharpe_is": "Sharpe IS",
    "sharpe_oos": "Sharpe OOS", "deflated_sharpe": "DSR",
    "plateau_width": "meseta", "familia_rechazo": "motivo",
})
tabla["idea"] = tabla["idea"].str.slice(0, 44)

display(tabla.sort_values("Sharpe OOS", ascending=False, na_position="last")
        .style.format({"Sharpe IS": "{:.2f}", "Sharpe OOS": "{:.2f}",
                       "DSR": "{:.2f}", "meseta": "{:.0%}", "ops OOS": "{:.0f}"},
                      na_rep="—")
        .background_gradient(subset=["Sharpe OOS"], cmap="Blues"))"""))


celdas.append(md("""\
## Las sesiones

Qué se lanzó, cuánto costó y qué produjo. Los modelos de cada rol se registran
porque un equipo es **una familia de modelos y no un modelo repetido ocho
veces** (`decisions/0034`): sin saber qué gama ocupó cada rol, el resultado no
se puede interpretar.
"""))

celdas.append(code("""\
if len(ses):
    cols = ["team", "session_num", "n_ideas_generated", "aprobadas_vigentes",
            "dropped_at_coder", "dropped_at_optimizer", "dropped_at_gates",
            "duration_seconds", "output_tokens", "off_universe_dropped"]
    t = ses[[c for c in cols if c in ses.columns]].copy()
    if "duration_seconds" in t:
        t["duration_seconds"] = (t["duration_seconds"] / 60).round(1)
    t = t.rename(columns={
        "team": "equipo", "session_num": "sesión", "n_ideas_generated": "ideas",
        "aprobadas_vigentes": "aprobadas", "dropped_at_coder": "cae coder",
        "dropped_at_optimizer": "cae optim.", "dropped_at_gates": "cae gates",
        "duration_seconds": "minutos", "output_tokens": "tokens salida",
        "off_universe_dropped": "fuera del universo"})
    display(t.style.format(na_rep="—", thousands="."))

    modelos = pan.modelos_por_sesion(ses)
    if len(modelos.columns) > 2:
        print("\\nModelos por rol:")
        display(modelos)
else:
    print("Todavía no hay sesiones registradas.")"""))

nb = nbf.v4.new_notebook(cells=celdas)
# El kernel del venv, no el "python3" del sistema. Se registra con:
#   .venv/Scripts/python -m ipykernel install --user --name tesis
nb.metadata.kernelspec = {"display_name": "Python (tesis)", "language": "python",
                          "name": "tesis"}
nb.metadata.language_info = {"name": "python"}

destino = Path(__file__).parent / "panorama.ipynb"
nbf.write(nb, destino)
print(f"escrito: {destino}  ({len(celdas)} celdas)")
