"""Genera `notebooks/mt5.ipynb`.

Mismo criterio que `_build_estrategia.py`: el notebook se construye desde un
script para que el diff en git sea legible.

Se regenera con:  python notebooks/_build_mt5.py
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
celdas = []

celdas.append(md("""\
# El port a MQL5, frente al motor propio

Cada estrategia aprobada se reimplementó en MQL5 y se backtesteó en MetaTrader 5.
Este cuaderno responde dos preguntas distintas, y **conviene no mezclarlas**:

1. **¿El port es fiel?** Se compara contra el motor propio sobre *los mismos
   datos* — el parquet del repo, sembrado en MT5 como símbolo personalizado.
   Cualquier diferencia acá es de lógica.
2. **¿Cuánto cuesta el mundo real?** El mismo EA, ya verificado, sobre la
   historia real del bróker con su spread y sus swaps. Esta diferencia **no se
   corrigió**: es un resultado, no un defecto.

> Convención de color de la tesis: **azul = dentro de muestra**, **naranja =
> fuera de muestra**. Acá se añade el trazo: **línea llena = motor propio**,
> **línea punteada = MT5**.

El porqué de cada decisión está en `decisions/0059` y `decisions/0061`.
"""))

celdas.append(code("""\
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

from team_agent.analysis import estilo

estilo.aplicar()

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
SALIDAS = RAIZ / "experiment" / "mt5"

trades = pd.read_csv(SALIDAS / "trades.csv", parse_dates=[
    "barra_senal_entrada", "barra_ejecucion_entrada",
    "barra_senal_salida", "barra_ejecucion_salida",
])
metricas = pd.read_csv(SALIDAS / "metricas.csv")

print(f"{len(trades)} operaciones, {trades['strategy_id'].nunique()} estrategias")
trades.groupby(["motor", "etapa", "tramo"]).size().rename("operaciones").to_frame()"""))

celdas.append(md("""\
## 1. ¿El port es fiel?

Sobre los mismos datos, las dos curvas deberían superponerse. Donde no lo hagan,
la tabla de operaciones sin emparejar dice exactamente en qué barra se separaron.
"""))

celdas.append(code("""\
def curva(sub):
    \"\"\"Equity acumulada a lo largo de las operaciones de una corrida.\"\"\"
    s = sub.sort_values("barra_senal_entrada")
    return s["barra_ejecucion_salida"], s["equity_tras"]


mismos = trades[trades["etapa"] == "mismos_datos"]

for sid, grupo in mismos.groupby("strategy_id"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, tramo in zip(axes, ["insample", "outsample"]):
        color = estilo.IS if tramo == "insample" else estilo.OOS
        for motor, trazo in (("python", "-"), ("mt5", ":")):
            sub = grupo[(grupo["tramo"] == tramo) & (grupo["motor"] == motor)]
            if sub.empty:
                continue
            x, y = curva(sub)
            ax.plot(x, y, trazo, color=color, lw=1.8,
                    label="motor propio" if motor == "python" else "MT5")
        ax.set_title(f"{'dentro' if tramo == 'insample' else 'fuera'} de muestra")
        estilo.eje_fechas(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(grupo["nombre"].iloc[0], y=1.02)
    plt.tight_layout()
    plt.show()"""))

celdas.append(md("""\
### Las métricas, lado a lado

Se calculan con **un solo código** sobre las dos listas de operaciones, nunca
leyéndolas del informe del Strategy Tester: su Sharpe usa otra convención de
anualización y mostraría una divergencia que no existe.
"""))

celdas.append(code("""\
CAMPOS = ["n_trades", "sharpe_ratio", "sortino_ratio", "calmar_ratio",
          "max_drawdown", "total_return", "win_rate", "profit_factor", "expectancy"]

comparativa = (
    metricas[metricas["etapa"] == "mismos_datos"]
    .pivot_table(index=["strategy_id", "tramo"], columns="motor", values=CAMPOS)
)
for campo in CAMPOS:
    a, b = comparativa[(campo, "python")], comparativa[(campo, "mt5")]
    comparativa[(campo, "dif rel")] = (b - a).abs() / a.abs().replace(0, np.nan)

comparativa.sort_index(axis=1).round(4)"""))

celdas.append(md("""\
### Lo que no emparejó

Cada fila es una operación que existe en un motor y no en el otro. **La lista
vacía es el objetivo**; cualquier fila acá tiene que estar explicada en la
bitácora de iteraciones de esa estrategia.
"""))

celdas.append(code("""\
sin_par = mismos[mismos["emparejada_con"].isna()]
if sin_par.empty:
    print("Todas las operaciones emparejaron.")
else:
    display(sin_par[["strategy_id", "motor", "tramo", "n", "direccion",
                     "barra_senal_entrada", "motivo_no_emparejada"]])

print()
print("Porcentaje emparejado por estrategia:")
metricas[metricas["etapa"] == "mismos_datos"][
    ["strategy_id", "tramo", "motor", "pct_emparejadas", "n_iteraciones"]
].drop_duplicates()"""))

celdas.append(md("""\
## 2. ¿Cuánto cuesta el mundo real?

El mismo EA sobre la historia real del bróker. **Esta diferencia no se corrigió**
y no debe corregirse: iterar contra ella sería ajustar el port a un bróker
concreto. Es la medida de cuánto se degrada una estrategia validada cuando la
ejecuta una plataforma real.
"""))

celdas.append(code("""\
real = metricas[metricas["etapa"] == "broker_real"]
if real.empty:
    print("Todavía no se corrió la etapa 2.")
else:
    base = metricas[(metricas["etapa"] == "mismos_datos") & (metricas["motor"] == "mt5")]
    lado_a_lado = (
        pd.concat([base.assign(escenario="datos del repo"),
                   real.assign(escenario="bróker real")])
        .pivot_table(index=["strategy_id", "tramo"], columns="escenario",
                     values=["sharpe_ratio", "total_return", "max_drawdown", "n_trades"])
    )
    display(lado_a_lado.round(4))
    print()
    print("Procedencia de la corrida real:")
    display(real[["terminal", "broker", "servidor", "fecha_corrida"]].drop_duplicates())"""))

celdas.append(md("""\
## Advertencias al leer esto

- **Las estrategias de un instrumento son solo-largas.** El motor abre largo en
  cada señal, sin importar lo que el código Python creyera hacer. La Donchian de
  oro ejecuta sus rupturas bajistas como compras (`decisions/0061`), así que su
  título no describe lo que se midió.
- **En la etapa 1 el coste lo aplica Python**, no MT5: el símbolo personalizado
  tiene spread y comisión en cero. En la etapa 2 lo cobra el tester y no se
  vuelve a sumar.
- **MT5 corre con un depósito realista**, no con los 100 de VectorBT — con 100 el
  lote redondearía a cero. Los tamaños ya vienen normalizados a la base de
  Python, así que el `expectancy` es comparable.
"""))

nb = nbf.v4.new_notebook(cells=celdas)
# El kernel del venv, no el "python3" del sistema. Se registra con:
#   .venv/Scripts/python -m ipykernel install --user --name tesis
nb.metadata.kernelspec = {"display_name": "Python (tesis)", "language": "python",
                          "name": "tesis"}
nb.metadata.language_info = {"name": "python"}

destino = Path(__file__).parent / "mt5.ipynb"
nbf.write(nb, destino)
print(f"escrito: {destino}  ({len(celdas)} celdas)")
