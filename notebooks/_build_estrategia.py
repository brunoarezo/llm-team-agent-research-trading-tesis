"""Genera `notebooks/estrategia.ipynb`.

El notebook se construye desde un script en vez de editarse a mano para que el
diff en git sea legible: un `.ipynb` editado a mano ensucia el historial con
ids de celda y salidas incrustadas.

Se regenera con:  python notebooks/_build_estrategia.py
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
celdas = []

celdas.append(md("""\
# Una estrategia, dentro y fuera de muestra

Cómo se comportó una estrategia concreta en el tramo con el que se optimizó
(**dentro de muestra**) frente al tramo que nunca vio hasta el final
(**fuera de muestra**).

La pregunta que responde este cuaderno es una sola: **¿se parece la curva de
fuera a la de dentro, o solo funcionaba donde se la ajustó?**

> Convención de color, fija en toda la tesis: **azul = dentro de muestra**,
> **naranja = fuera de muestra**. El color sigue al tramo, nunca al resultado —
> el naranja no se vuelve rojo porque los números sean malos.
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
from team_agent.config import gates

estilo.aplicar()
# TESIS_EXPERIMENT_DIR permite apuntar el cuaderno a otra corrida sin editarlo,
# que es lo que usa el test de humo para ejercitarlo con datos sintéticos.
_defecto = "../experiment" if Path.cwd().name == "notebooks" else "experiment"
EXPERIMENTO = Path(os.environ.get("TESIS_EXPERIMENT_DIR", _defecto))

inventario = carga.listar(EXPERIMENTO)
inventario"""))

celdas.append(md("""\
## Elegir la estrategia

Por defecto toma la primera aprobada; si no hay ninguna, la más reciente que
haya llegado a los gates. Para fijar una concreta, pon su id en `ID`.
"""))

celdas.append(code("""\
ID = None  # ej. "BREA_xauusd_1h_ab12cd34"

if ID is None:
    aprobadas = inventario[inventario.status == "ACTIVE"]
    candidatas = aprobadas if len(aprobadas) else inventario[inventario.sharpe_oos.notna()]
    if not len(candidatas):
        raise SystemExit("No hay ninguna estrategia persistida todavía. Corre run_pilot.py.")
    ID = candidatas.iloc[0].id

e = carga.cargar(ID, EXPERIMENTO)
dentro, fuera = e.dentro, e.fuera

print(f"{e.nombre}")
print(f"{e.simbolo.upper()} {e.timeframe} · equipo {e.equipo} · {'APROBADA' if e.aprobada else 'VETADA'}")
if e.veto:
    print(f"motivo del veto: {e.veto}")
print(f"\\nparámetros: {e.params}")
print(f"config_sha: {e.config_sha[:16]}…")"""))

celdas.append(md("## Las cifras de cada tramo\n\nLo primero que hay que mirar: el número de operaciones y el Sharpe."))

celdas.append(code("""\
FILAS = [
    ("Operaciones",       "n_trades",     "{:.0f}"),
    ("Sharpe",            "sharpe",       "{:.2f}"),
    ("Sortino",           "sortino",      "{:.2f}"),
    ("Calmar",            "calmar",       "{:.2f}"),
    ("Retorno total",     "total_return", "{:.1%}"),
    ("Caída máxima",      "max_dd",       "{:.1%}"),
    ("Profit factor",     "profit_factor","{:.2f}"),
    ("Aciertos",          "win_rate",     "{:.1%}"),
]

tabla = pd.DataFrame(
    {"Dentro de muestra": [dentro.metricas[k] for _, k, _ in FILAS],
     "Fuera de muestra":  [fuera.metricas[k] for _, k, _ in FILAS]},
    index=[n for n, _, _ in FILAS],
)
tabla.loc["Periodo"] = [f"{dentro.inicio} → {dentro.fin}", f"{fuera.inicio} → {fuera.fin}"]

def _fmt(col):
    salida = []
    for (_, _, f), v in zip(FILAS, col[:len(FILAS)]):
        salida.append("—" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v))
    return salida + [col.iloc[-1]]

tabla.apply(_fmt).style.set_caption(f"{e.nombre} — {e.simbolo.upper()} {e.timeframe}")"""))

celdas.append(md("""\
## Cómo habría ido el capital, de principio a fin

**El gráfico central del cuaderno.** Una sola curva: los mismos parámetros
corriendo desde 2018 hasta hoy, sin interrupción.

Encadenarlos es legítimo porque **es la misma estrategia con los mismos
parámetros**: el Optimizer los eligió sobre el primer tramo y el segundo los
recibe tal cual, sin volver a ajustar nada.

Lo que hay que leer con cuidado es el **tramo azul**: ahí es donde se eligieron
los parámetros, así que favorece a la estrategia por construcción. **El tramo
naranja es la prueba de verdad** — datos que la estrategia no vio hasta el
final. La franja gris del medio es el embargo, las barras que se descartan a
ambos lados del corte para que una operación abierta no filtre información de
un tramo al otro.
"""))

celdas.append(code("""\
eq_is = dentro.equity
# El tramo de fuera arranca donde lo dejo el de dentro: son los MISMOS
# parametros corriendo sin interrupcion, no dos backtests que haya que rebasar.
eq_oos = fuera.equity * eq_is.iloc[-1]

fig, ax = plt.subplots(figsize=(12, 5.2))

ax.plot(eq_is.index, eq_is.values, color=estilo.IS, linewidth=2,
        label="Donde se eligieron los parámetros")
ax.plot(eq_oos.index, eq_oos.values, color=estilo.OOS, linewidth=2,
        label="Fuera de muestra — la prueba de verdad")

# El area bajo la curva de fuera de muestra: es la que importa, y el relleno
# la separa visualmente sin necesidad de explicarlo.
ax.fill_between(eq_oos.index, eq_oos.values, eq_is.iloc[-1],
                where=(eq_oos.values >= eq_is.iloc[-1]),
                color=estilo.OOS, alpha=0.12, linewidth=0)

fin_is, ini_oos = eq_is.index[-1], eq_oos.index[0]
if ini_oos > fin_is:
    ax.axvspan(fin_is, ini_oos, color=estilo.REJILLA, zorder=0)

ax.axhline(1.0, color=estilo.EJE, linewidth=1, zorder=1)
ax.axhline(eq_is.iloc[-1], color=estilo.EJE, linewidth=0.8,
           linestyle=(0, (4, 4)), zorder=1)

# Etiquetas directas en los dos puntos que se leen: el corte y el final.
estilo.anotar(ax, f"×{eq_is.iloc[-1]:.2f}", fin_is, eq_is.iloc[-1],
              color=estilo.IS, xytext=(-4, 12), textcoords="offset points", ha="right")
estilo.anotar(ax, f"×{eq_oos.iloc[-1]:.2f}", eq_oos.index[-1], eq_oos.iloc[-1],
              color=estilo.OOS, xytext=(8, 0), textcoords="offset points")

ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"×{v:.2f}"))
ax.set_title(f"{e.nombre}  ·  {e.simbolo.upper()} {e.timeframe}", pad=30, fontsize=13)
ax.set_ylabel("Capital acumulado")
estilo.eje_fechas(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
ax.margins(x=0.06)
fig.tight_layout()

multiplo = eq_oos.iloc[-1] / eq_is.iloc[-1]
anios = (eq_oos.index[-1] - eq_oos.index[0]).days / 365.25
print(f"Fuera de muestra: x{multiplo:.2f} en {anios:.1f} anos "
      f"({multiplo ** (1 / anios) - 1:+.1%} anual)")"""))


celdas.append(md("""\
## Qué hace la estrategia, sobre el precio

Cada segmento es una operación, dibujada sobre el precio real: va de donde
entró a donde salió. **Su pendiente es el resultado** — sube en las ganadoras,
baja en las perdedoras — así que la forma lo cuenta antes de mirar el color.

Es el gráfico que dice si la estrategia hace lo que su tesis promete. Una de
ruptura debería aparecer operando en los tramos direccionales y quieta en los
laterales; si estuviera dentro del mercado todo el rato, o entrando justo en los
techos, se vería aquí y en ningún otro sitio.
"""))

celdas.append(code("""\
from team_agent.data.provider import SplitProvider

COL_ENT, COL_SAL = "Entry Timestamp", "Exit Timestamp"

# El precio REAL del instrumento, no una linea reconstruida uniendo entradas y
# salidas: esa version parecia el precio y no lo era.
_datos = SplitProvider()
_split = _datos.get(e.simbolo, e.timeframe)

fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))

for ax, ohlcv, tramo, color, nombre in (
    (axes[0], _split.in_sample, dentro, estilo.IS, "Donde se eligieron los parámetros"),
    (axes[1], _split.out_of_sample, fuera, estilo.OOS, "Fuera de muestra"),
):
    ax.plot(ohlcv.index, ohlcv["close"], color=estilo.EJE, linewidth=1.0, zorder=1)

    ops = tramo.operaciones
    ganan = int((ops["PnL"] > 0).sum()) if len(ops) else 0

    # Cada operacion, un segmento sobre el precio: de donde entro a donde salio.
    # La pendiente del segmento ES el resultado, asi que la forma ya lo cuenta
    # antes de mirar el color.
    for _, op in ops.iterrows():
        gana = op["PnL"] > 0
        ax.plot([op[COL_ENT], op[COL_SAL]],
                [op["Avg Entry Price"], op["Avg Exit Price"]],
                color=estilo.BIEN if gana else estilo.CRITICO,
                linewidth=2.2, solid_capstyle="round", alpha=0.9, zorder=2)
        ax.plot([op[COL_ENT]], [op["Avg Entry Price"]], marker="o", markersize=3.5,
                color=estilo.BIEN if gana else estilo.CRITICO, zorder=3)

    ax.set_title(f"{nombre}  ·  {len(ops)} operaciones, {ganan} en ganancia "
                 f"({ganan / len(ops):.0%})" if len(ops) else nombre, color=color)
    ax.set_ylabel(f"Precio de {e.simbolo.upper()}")
    estilo.eje_fechas(ax)
    ax.grid(axis="y")

# El color de estado nunca carga el significado solo: va con su texto.
from matplotlib.lines import Line2D
axes[0].legend(handles=[
    Line2D([], [], color=estilo.BIEN, linewidth=2.2, label="Operación ganadora"),
    Line2D([], [], color=estilo.CRITICO, linewidth=2.2, label="Operación perdedora"),
    Line2D([], [], color=estilo.EJE, linewidth=1.0, label=f"Precio de {e.simbolo.upper()}"),
], loc="lower left", bbox_to_anchor=(0, 1.16), ncols=3, borderaxespad=0)
fig.tight_layout()"""))


celdas.append(md("""\
## Mes a mes

Un Sharpe alto puede venir de un solo mes extraordinario. Esta rejilla lo
enseña: si el color se concentra en pocas casillas, el resultado depende de
unas pocas fechas y no de un comportamiento sostenido.

Azul es ganancia, rojo es pérdida, gris es plano.
"""))

celdas.append(code("""\
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# Divergente azul <-> rojo con gris neutro en el centro: el punto medio tiene
# que leerse como "nada", y por eso no se usa un arcoiris ni dos tonos frios.
DIVERGENTE = LinearSegmentedColormap.from_list(
    "gan_perd", [estilo.CRITICO, "#f0efec", estilo.IS])

mensual = pd.concat([dentro.retornos, fuera.retornos]).sort_index()
mensual = (1 + mensual).resample("ME").prod() - 1

rejilla = mensual.to_frame("r")
rejilla["anio"] = rejilla.index.year
rejilla["mes"] = rejilla.index.month
tabla = rejilla.pivot_table(index="anio", columns="mes", values="r")

limite = tabla.abs().max().max()
fig, ax = plt.subplots(figsize=(12, 0.55 * len(tabla) + 2.0))
im = ax.imshow(tabla.values, cmap=DIVERGENTE, aspect="auto",
               norm=TwoSlopeNorm(vmin=-limite, vcenter=0, vmax=limite))

MESES = ["ene", "feb", "mar", "abr", "may", "jun",
         "jul", "ago", "sep", "oct", "nov", "dic"]
ax.set_xticks(range(len(tabla.columns)), [MESES[m - 1] for m in tabla.columns])
ax.set_yticks(range(len(tabla.index)), tabla.index)
ax.set_xticks([x - 0.5 for x in range(1, len(tabla.columns))], minor=True)
ax.set_yticks([y - 0.5 for y in range(1, len(tabla.index))], minor=True)
# La rejilla de 2px separa las celdas: sin ella dos meses contiguos del mismo
# signo se leen como un solo bloque.
ax.grid(which="minor", color=estilo.SUPERFICIE, linewidth=2)
ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)

# Etiqueta solo donde cabe y dice algo: los meses fuertes.
for i, anio in enumerate(tabla.index):
    for j, mes in enumerate(tabla.columns):
        v = tabla.iloc[i, j]
        if pd.notna(v) and abs(v) > limite * 0.45:
            ax.text(j, i, f"{v:+.0%}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff", fontweight="600")

corte = dentro.retornos.index[-1]
ax.set_title(f"Retorno por mes  ·  hasta {corte.year} son los datos con los que "
             f"se ajustó; después, fuera de muestra", pad=14)
fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025,
             format=mticker.FuncFormatter(lambda v, _: f"{v:+.0%}"))
fig.tight_layout()"""))


celdas.append(md("""\
## Operación a operación

Lo mismo que la curva de capital, pero contando operaciones en vez de tiempo.
Aquí se ve si el resultado se construye poco a poco o si depende de un puñado
de aciertos: una escalera regular es una cosa, un salto vertical es otra muy
distinta.
"""))

celdas.append(code("""\
fig, ax = plt.subplots(figsize=(12, 4.2))

corrido = 0.0
for tramo, color, nombre in ((dentro, estilo.IS, "Donde se eligieron los parámetros"),
                             (fuera, estilo.OOS, "Fuera de muestra")):
    pnl = tramo.operaciones["PnL"].reset_index(drop=True)
    acum = pnl.cumsum() + corrido
    x = range(len(acum)) if not corrido else range(int(corrido and 0) + inicio, inicio + len(acum))
    inicio = 0 if not corrido else inicio
    ax.step(list(x), acum.values, where="post", color=color, linewidth=1.8, label=nombre)
    inicio = (list(x)[-1] + 1) if len(acum) else 0
    corrido = acum.iloc[-1] if len(acum) else corrido

ax.axhline(0, color=estilo.EJE, linewidth=1)
ax.set_title("Resultado acumulado, operación a operación", pad=28)
ax.set_xlabel("Operación número")
ax.set_ylabel("Resultado acumulado")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
fig.tight_layout()"""))

celdas.append(md("""\
## ¿Y si no hubiera hecho nada?

La pregunta que ningún gate hacía. Todos miden la estrategia **contra sí
misma** —su dispersión, su meseta, cuánto se degrada con costes— y ninguno la
compara con la alternativa trivial: comprar el activo y esperar.

Dos estrategias llegaron a los gates con Sharpe de 1,13 y 1,35 y pasaban todo.
Rendían peor que no hacer nada.

La línea gris es comprar y mantener. Si la curva de la estrategia va por debajo,
todo lo demás da igual.
"""))

celdas.append(code("""\
from team_agent.backtesting.referencia import contrastar
from team_agent.agents.code_contract import compile_strategy

modulo = compile_strategy(e.codigo)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
contrastes = {}

for ax, ohlcv_t, tramo, color, nombre in (
    (axes[0], _split.in_sample, dentro, estilo.IS, "Donde se ajustó"),
    (axes[1], _split.out_of_sample, fuera, estilo.OOS, "Fuera de muestra"),
):
    ent, sal = modulo.generate_signals(ohlcv_t, **e.params)
    c = contrastar(ohlcv_t, tramo.retornos, ent, sal, e.timeframe)
    contrastes[nombre] = c

    ref = ohlcv_t["close"] / ohlcv_t["close"].iloc[0]
    est = tramo.equity

    ax.plot(ref.index, ref.values, color=estilo.APAGADO, linewidth=1.6,
            label=f"Comprar {e.simbolo.upper()} y esperar")
    ax.plot(est.index, est.values, color=color, linewidth=2, label="La estrategia")

    # El area entre ambas: verde donde gana, roja donde pierde. Es la lectura
    # que importa y se ve sin leer un solo numero.
    comun = est.index.intersection(ref.index)
    ax.fill_between(comun, est.reindex(comun), ref.reindex(comun),
                    where=(est.reindex(comun) >= ref.reindex(comun)),
                    color=estilo.BIEN, alpha=0.15, linewidth=0)
    ax.fill_between(comun, est.reindex(comun), ref.reindex(comun),
                    where=(est.reindex(comun) < ref.reindex(comun)),
                    color=estilo.CRITICO, alpha=0.15, linewidth=0)

    veredicto = ("gana al activo" if c.bate_a_la_referencia
                 else "NO gana al activo")
    ax.set_title(f"{nombre}  ·  dentro del mercado {c.tiempo_en_mercado:.0%}  ·  "
                 f"{veredicto}", color=color)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"×{v:.1f}"))
    estilo.eje_fechas(ax)
    ax.grid(axis="y")

axes[0].set_ylabel("Capital")
axes[0].legend(loc="upper left", fontsize=8.5)
fig.suptitle("La estrategia frente a comprar y esperar", x=0.008, ha="left",
             fontsize=12, fontweight="600", color=estilo.TINTA)
fig.tight_layout()

display(pd.DataFrame({
    n: {
        "Dentro del mercado": f"{c.tiempo_en_mercado:.0%}",
        "Sharpe de la estrategia": f"{c.sharpe_estrategia:.2f}",
        "Sharpe de comprar y esperar": f"{c.sharpe_referencia:.2f}",
        "Exceso": f"{c.exceso_sharpe:+.2f}",
        "Retorno de la estrategia": f"{c.retorno_estrategia:+.1%}",
        "Retorno de comprar y esperar": f"{c.retorno_referencia:+.1%}",
    } for n, c in contrastes.items()
}))

_oos = contrastes["Fuera de muestra"]
if _oos.es_practicamente_comprar_y_mantener:
    print()
    print("AVISO: dentro del mercado casi siempre y sin superar al activo.")
    print("Esto no es elegir momentos: es el activo, con la friccion de intentarlo.")
elif not _oos.bate_a_la_referencia:
    print()
    print(f"No supera a comprar y esperar (exceso de Sharpe {_oos.exceso_sharpe:+.2f}),")
    print(f"pero solo esta dentro del mercado el {_oos.tiempo_en_mercado:.0%} del tiempo.")
    print("Puede aportar al portfolio por baja correlacion; eso lo decide el HRP.")"""))

celdas.append(md("""\
## Las caídas

La curva de capital cuenta lo que se gana; ésta cuenta lo que se sufre por el
camino. Una estrategia cuya caída máxima fuera de muestra dobla a la de dentro
está diciendo algo aunque el Sharpe aguante.
"""))

celdas.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)

for ax, tramo, color, nombre in ((axes[0], dentro, estilo.IS, "Dentro de muestra"),
                                 (axes[1], fuera, estilo.OOS, "Fuera de muestra")):
    dd = tramo.drawdown
    ax.fill_between(dd.index, dd.values, 0, color=color, alpha=0.22, linewidth=0)
    ax.plot(dd.index, dd.values, color=color, linewidth=1.4)
    peor = dd.min()
    # La etiqueta va encima del mínimo, no debajo: debajo la recorta el borde.
    ax.annotate(f"peor: {peor:.1%}", xy=(dd.idxmin(), peor), xytext=(0, -16),
                textcoords="offset points", ha="center", va="top", color=color,
                fontsize=9, fontweight="600", annotation_clip=False)
    ax.set_title(nombre, color=color)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y")
    estilo.eje_fechas(ax)

axes[0].set_ylabel("Caída desde máximo")
# Aire abajo para que la etiqueta del mínimo no toque el eje.
axes[0].set_ylim(min(dentro.drawdown.min(), fuera.drawdown.min()) * 1.22, 0.01)
fig.suptitle("Cuánto se pierde desde el máximo anterior", x=0.008, ha="left",
             fontsize=12, fontweight="600", color=estilo.TINTA)
fig.tight_layout()"""))

celdas.append(md("""\
## El reparto de las operaciones

Dos estrategias con el mismo Sharpe pueden tener repartos muy distintos.
Un solo acierto enorme sosteniendo el resultado no es lo mismo que muchas
ganancias pequeñas, y solo se ve aquí.
"""))

celdas.append(code("""\
COL_PNL = next((c for c in ("PnL", "Pnl", "pnl") if c in dentro.operaciones.columns), None)

if COL_PNL is None:
    print("Las operaciones no traen columna de PnL; se omite el reparto.")
else:
    pnl_is, pnl_oos = dentro.operaciones[COL_PNL], fuera.operaciones[COL_PNL]
    limite = np.nanpercentile(np.abs(pd.concat([pnl_is, pnl_oos])), 99)
    bins = np.linspace(-limite, limite, 41)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, serie, color, nombre in ((axes[0], pnl_is, estilo.IS, "Dentro de muestra"),
                                     (axes[1], pnl_oos, estilo.OOS, "Fuera de muestra")):
        ax.hist(serie.clip(-limite, limite), bins=bins, color=color, alpha=0.85,
                edgecolor=estilo.SUPERFICIE, linewidth=0.5)
        ax.axvline(0, color=estilo.EJE, linewidth=1)
        ax.axvline(serie.mean(), color=estilo.TINTA, linewidth=1.4, linestyle=(0, (4, 3)))
        ax.annotate(f"media {serie.mean():+.2f}", xy=(serie.mean(), ax.get_ylim()[1]),
                    xytext=(6, -8), textcoords="offset points", fontsize=9,
                    color=estilo.TINTA_2, fontweight="600")
        ax.set_title(f"{nombre}  ·  {len(serie)} ops", color=color)
        ax.set_xlabel("Resultado por operación")

    axes[0].set_ylabel("Operaciones")
    fig.suptitle("Reparto de resultados por operación", x=0.008, ha="left",
                 fontsize=12, fontweight="600", color=estilo.TINTA)
    fig.tight_layout()

    reparto = pd.DataFrame({
        "Dentro": [len(pnl_is), (pnl_is > 0).mean(), pnl_is.max() / pnl_is[pnl_is > 0].sum(),
                   pnl_is.median()],
        "Fuera":  [len(pnl_oos), (pnl_oos > 0).mean(), pnl_oos.max() / pnl_oos[pnl_oos > 0].sum(),
                   pnl_oos.median()],
    }, index=["Operaciones", "Aciertos", "Peso de la mejor sobre las ganancias", "Mediana"])
    display(reparto.style.format({"Dentro": "{:.3g}", "Fuera": "{:.3g}"}))"""))

celdas.append(md("""\
## ¿Se degrada con el tiempo?

Un Sharpe agregado esconde el momento en que una estrategia deja de funcionar.
El Sharpe móvil lo enseña. La línea de referencia en cero separa aportar de
restar.
"""))

celdas.append(code("""\
VENTANA = 24 * 60  # ~60 días en barras de 1h

fig, ax = plt.subplots(figsize=(11, 3.6))
for tramo, color, nombre in ((dentro, estilo.IS, "Dentro de muestra"),
                             (fuera, estilo.OOS, "Fuera de muestra")):
    r = tramo.retornos
    if len(r) < VENTANA:
        continue
    movil = r.rolling(VENTANA).mean() / r.rolling(VENTANA).std() * np.sqrt(365 * 24)
    ax.plot(movil.index, movil.values, color=color, label=nombre, linewidth=1.8)

ax.axhline(0, color=estilo.EJE, linewidth=1)
if fuera.retornos.index[0] > dentro.retornos.index[-1]:
    ax.axvspan(dentro.retornos.index[-1], fuera.retornos.index[0],
               color=estilo.REJILLA, zorder=0)
ax.set_title(f"Sharpe móvil ({VENTANA // 24} días), anualizado", pad=28)
ax.set_ylabel("Sharpe")
estilo.eje_fechas(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
fig.tight_layout()"""))

celdas.append(md("""\
## Los seis gates

Qué exigió el sistema y qué obtuvo la estrategia. Los tres primeros y el sexto
vetan; el cuarto y el quinto se registran pero todavía no vetan
(`decisions/0018`).

El estado va con **texto además de color**: un color por sí solo no debe cargar
el significado.
"""))

celdas.append(code("""\
v = e.validacion
if not v:
    print("Esta estrategia no llegó a los gates: no hay informe de validación.")
else:
    import json
    lookahead = json.loads(v["lookahead_columns"] or "[]")
    GATES = [
        ("1 · Lookahead",        float(len(lookahead)), 0.0, "{:.0f} columnas", "menor", True),
        ("2 · Costes al doble",  v["sharpe_at_2x_costs"], gates.COST_STRESS_MIN_SHARPE, "Sharpe {:.2f}", "mayor", True),
        ("3 · Ancho de meseta",  v["plateau_width"], gates.MIN_PLATEAU_WIDTH, "{:.0%}", "mayor", True),
        ("4 · R² del walk-forward", v["wf_equity_r2"], None, "{:.2f}", "mayor", False),
        ("5 · Monkey test",      v["monkey_p_value"], None, "p = {:.3f}", "menor", False),
        ("6 · Deflated Sharpe",  v["deflated_sharpe"], gates.MIN_DEFLATED_SHARPE, "{:.2f}", "mayor", True),
    ]

    fig, ax = plt.subplots(figsize=(11, 3.6))
    etiquetas, y = [], np.arange(len(GATES))

    for i, (nombre, valor, umbral, fmt, sentido, veta) in enumerate(GATES):
        if valor is None or (isinstance(valor, float) and np.isnan(valor)):
            ax.annotate("sin dato", xy=(0, i), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=estilo.APAGADO)
            continue

        pasa = None if umbral is None else (valor >= umbral if sentido == "mayor" else valor <= umbral)
        texto = fmt.format(valor)

        if umbral is None:
            # Métrica que se registra pero no veta: no hay umbral contra el que
            # normalizar, así que **no se dibuja barra**. Una barra cuya
            # longitud no codifica nada finge una comparación que no existe.
            largo = 0.0
            texto += "   ·  se registra, no veta"
            color = estilo.APAGADO
        else:
            color = estilo.BIEN if pasa else estilo.CRITICO
            # Margen sobre el propio umbral: 1,0 = justo en el listón. Es lo que
            # permite poner en un mismo eje magnitudes de unidades distintas.
            # Con umbral cero no hay cociente posible —el gate es pasa o no
            # pasa— y la barra se limita a decir cuál de los dos.
            largo = min(valor / umbral, 3.0) if umbral else float(bool(pasa))
            exige = f"exige {fmt.format(umbral)}" if umbral else (
                "exige ninguna" if sentido == "menor" else "exige positivo")
            texto = f"{'PASA' if pasa else 'FALLA'}   {texto}   ({exige})"
            ax.barh(i, largo, height=0.45, color=color, alpha=0.85)

        ax.annotate(texto, xy=(largo, i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=estilo.TINTA_2, fontweight="600")

    ax.axvline(1.0, color=estilo.TINTA, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate("el listón", xy=(1.0, -0.75), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=estilo.APAGADO, annotation_clip=False)
    ax.set_yticks(y, [g[0] for g in GATES])
    ax.set_xlim(0, 3.6)
    ax.set_ylim(len(GATES) - 0.4, -1.0)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Los seis gates: margen sobre lo exigido", pad=22)
    fig.tight_layout()"""))

celdas.append(md("""\
## El código que escribió el modelo

Tal cual salió, sin retocar. Es el objeto de estudio de la tesis: lo que varía
entre equipos es esto, no el andamiaje que lo evalúa.
"""))

celdas.append(code("""\
print(e.codigo or "(no se guardó el código de esta estrategia)")"""))

nb = nbf.v4.new_notebook(cells=celdas)
# El kernel del venv, no el "python3" del sistema: éste no tiene pyarrow ni
# vectorbt, y el cuaderno fallaría al leer los parquet. Se registra con:
#   .venv/Scripts/python -m ipykernel install --user --name tesis
nb.metadata.kernelspec = {"display_name": "Python (tesis)", "language": "python",
                          "name": "tesis"}
nb.metadata.language_info = {"name": "python"}

destino = Path(__file__).parent / "estrategia.ipynb"
nbf.write(nb, destino)
print(f"escrito: {destino}  ({len(celdas)} celdas)")
