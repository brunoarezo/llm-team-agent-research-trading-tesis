"""Gates de validación y pisos mínimos de evidencia.

Fuente: decisions/0006 (la batería de gates) y decisions/0013 (los pisos).

Los cinco gates vetan en todos los timeframes. Lo que decide si una estrategia
puede validarse no es su timeframe sino **cuántas operaciones produce**, que se
mide por estrategia en vez de suponerse. Eso reemplaza al régimen por timeframe
de decisions/0012, que era una aproximación gruesa: un 4h sobre oro y uno sobre
Nasdaq tenían la misma etiqueta y evidencia muy distinta.

Igualar el período experimental a 2018+ para todos los instrumentos
(decisions/0013) eliminó esa disparidad en origen.

Evidencia medida sobre 2018+ con split 50/50 (mediana / peor estrategia):

    timeframe   IS                OOS
    15min       ~1.100 / ~350     ~1.130 / ~370
    30min         ~550 / ~180       ~560 / ~190
    1h            ~280 /  ~91       ~275 /  ~92
    2h            ~140 /  ~46       ~146 /  ~48
    4h             ~71 /  ~24        ~73 /  ~26

PRE-REGISTRO: estos pisos son parte de la configuración congelada. Cada
estrategia persiste sus conteos IS/OOS y su timeframe, de modo que un análisis
de sensibilidad restringido a los timeframes con más evidencia sea posible
(decisions/0012, instrumentación que se conserva).
"""

from enum import Enum


class Gate(str, Enum):
    LOOKAHEAD = "lookahead"
    COST_STRESS = "cost_stress"
    # El mismo estrés, sobre el tramo de AJUSTE y antes de evaluar
    # (decisions/0143). Es un gate aparte y no una variante del anterior
    # porque veta en otro momento y su motivo sí vuelve al equipo.
    COST_STRESS_AJUSTE = "cost_stress_ajuste"
    PLATEAU = "plateau"
    WALK_FORWARD = "walk_forward"
    MONKEY_TEST = "monkey_test"
    DEFLATED_SHARPE = "deflated_sharpe"


ALL_GATES = tuple(Gate)

ALL_TIMEFRAMES = ("15min", "30min", "1h", "2h", "4h")

# Timeframes altos: menos operaciones por su propia naturaleza, con un piso
# más bajo acordado explícitamente (decisions/0013).
HIGH_TIMEFRAMES = ("2h", "4h")

# Piso mínimo de operaciones, en in-sample y en out-of-sample por separado.
#
# 50 en todos los timeframes (decisions/0027). Sustituye al esquema anterior de
# 100 / 45, que rechazaba estrategias por muy poco: en el piloto una cayó con 96
# operaciones fuera de muestra contra un piso de 100.
#
# 50 sigue por encima del mínimo habitual de 30-40 para que una métrica agregada
# signifique algo, y por debajo de las ~150 que exige el R² del walk-forward —
# que precisamente por eso no veta (decisions/0013).
MIN_TRADES = {
    "default": 50,
    "high_timeframe": 50,
}

# Piso POR TRAMO. Con tres tramos (decisions/0049) el de ajuste dura 4 años y
# los de validación y prueba, 2 cada uno.
#
# El piso NO se escala con la duración: mide cuántas observaciones hacen falta
# para que un Sharpe agregado signifique algo, y eso no depende de cuántos años
# abarquen. Pero sí se reconoce que exigir 50 en un tramo de 2 años pide el
# doble de frecuencia que en uno de 4.
#
# 30 es el mínimo de la literatura que el comentario de arriba ya citaba —"por
# encima del mínimo habitual de 30-40"—, así que es el suelo defendible y no
# una concesión. Exigir 50 en los tres habría rechazado la única estrategia
# aprobada hasta hoy, que produce ~36 operaciones en dos años.
MIN_TRADES_POR_TRAMO = {
    "in_sample": 50,
    "validation": 30,
    "test": 30,
}


def min_trades(timeframe: str) -> int:
    """Operaciones mínimas exigidas, tanto en IS como en OOS."""
    if timeframe not in ALL_TIMEFRAMES:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {ALL_TIMEFRAMES}.")
    key = "high_timeframe" if timeframe in HIGH_TIMEFRAMES else "default"
    return MIN_TRADES[key]


def has_sufficient_evidence(timeframe: str, n_trades_is: int, n_trades_oos: int) -> bool:
    """Gate de evidencia: se exige el piso en ambos tramos, no en la suma.

    Cumplirlo solo en uno dejaría pasar estrategias validadas sobre un tramo y
    sin muestra en el otro, que es justo lo que el piso busca evitar.
    """
    floor = min_trades(timeframe)
    return n_trades_is >= floor and n_trades_oos >= floor


# --- Umbrales de los gates 1-3, independientes del tamaño de muestra ---------

# Gate 2 — estrés de costes. Una estrategia cuyo edge no sobrevive a costes al
# doble no se aprueba: el margen es demasiado fino para ser real.
#
# El mismo umbral rige el gate de ajuste (`Gate.COST_STRESS_AJUSTE`,
# `backtesting/estres_ajuste.py`), que hace la misma pregunta sobre el tramo de
# ajuste y veta antes de evaluar. Dos umbrales serían dos criterios que
# justificar por separado para una sola pregunta.
COST_STRESS_MIN_SHARPE = 0.0

# Gate 3 — meseta. Fracción mínima de la malla que debe superar el piso para
# considerar que hay una zona robusta y no un óptimo aislado.
MIN_PLATEAU_WIDTH = 0.10

# Piso que debe superar una configuración para contar como parte de la meseta.
# Cero significa que el entorno del óptimo al menos no pierde dinero.
#
# Vive aquí y no en cada módulo porque decide qué estrategias se aprueban: el
# Optimizer y la batería de gates DEBEN usar el mismo valor. Tenerlo duplicado
# como argumento por defecto en dos sitios ya produjo una incoherencia real —
# la misma malla daba 59% de meseta en uno y 0% en el otro.
PLATEAU_FLOOR = 0.0

# Gate 4 — walk-forward. En cuántas sub-ventanas se parten las operaciones del
# tramo de ajuste para medir si el edge es regular o viene de un tramo
# afortunado. Cuatro sobre cuatro años es un año por ventana.
#
# NO VETA (decisions/0006, 0013): el R² de la curva de equity necesita del
# orden de 150 operaciones y el piso de evidencia son 50. Se registra como
# métrica, y entra en el hash porque cambiar k cambiaría lo que dice el informe
# sobre cada estrategia.
WF_VENTANAS_AJUSTE = 4

# Gate 6 — Deflated Sharpe Ratio (decisions/0018). Es una probabilidad, no un
# ratio: mide la confianza en que el edge no es un artefacto de haber probado
# muchas configuraciones. Veta siempre, porque el sesgo de selección no depende
# del tamaño de muestra sino de cuánto se buscó.
#
# 0,70 y no el 0,95 convencional (decisions/0030). El 95% es el nivel habitual
# para un test aislado, pero aquí se aplica en cadena con otros cinco gates: una
# estrategia que ya pasó lookahead, costes al doble, meseta y evidencia no
# enfrenta la misma probabilidad previa que una sin filtrar. Es provisional,
# a la espera de ver la distribución de DSR sobre más estrategias.
MIN_DEFLATED_SHARPE = 0.70
