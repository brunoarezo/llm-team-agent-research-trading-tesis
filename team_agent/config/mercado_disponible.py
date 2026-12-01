"""Qué se puede operar y qué se puede calcular, en texto para los prompts.

POR QUÉ EXISTE
    El prompt del Researcher no mencionaba ni los instrumentos ni los datos
    disponibles. Pedía "ideas de estrategia de trading" a secas, y el modelo
    —razonablemente— proponía lo que propone la literatura: momentum transversal
    en G10, carry por estructura de curva de futuros, pairs trading en acciones,
    prima de riesgo de volatilidad con futuros del VIX, reversión de la pendiente
    2s10s.

    Todas buenas ideas. Ninguna ejecutable aquí: no tenemos panel de acciones,
    ni curva de futuros, ni VIX, ni curva de tipos. Y todas se backtesteaban
    igualmente sobre el instrumento de la sesión, produciendo cifras que no
    describían la tesis (decisions/0036).

QUÉ HACE FALTA DECIR, Y POR QUÉ CADA COSA
    No basta con listar los símbolos. Una idea puede nombrar un instrumento
    válido y aun así ser inexpresable, porque el contrato del Coder recibe **un
    solo DataFrame OHLCV**: cualquier estrategia que necesite comparar varios
    activos a la vez —transversal, pares, rotación, spread— no cabe, por muy
    bien especificada que esté.

    Por eso el texto separa tres cosas: qué instrumentos hay, qué columnas trae
    cada barra, y qué formas de estrategia son estructuralmente imposibles.
"""

from __future__ import annotations

import pandas as pd

from team_agent.config.costs import cost_for
from team_agent.config.gates import MIN_TRADES
from team_agent.config.universe import EXPERIMENT_START, UNIVERSE

# El piso de evidencia, tal como lo aplica el Risk Manager. Se lee de `gates`
# y no se escribe a mano: si el umbral cambia y el prompt sigue diciendo otro
# numero, el modelo propone contra un requisito que ya no existe.
MIN_OPERACIONES = MIN_TRADES["default"]

# Timeframes admitidos. El universo es intradía: por debajo de 15min el coste
# de transacción se come cualquier edge, y por encima de 4h no salen operaciones
# suficientes en el período (decisions/0013).
TIMEFRAMES = ("15min", "30min", "1h", "2h", "4h")

_NOMBRES_CLASE = {
    "forex": "Divisas",
    "index_us": "Índices de EE. UU.",
    "index_intl": "Índices internacionales",
    "metals": "Metales",
    "energy": "Energía",
    "stocks_us": "Acciones de EE. UU.",
    "crypto": "Criptomonedas",
}


def instrumentos_validos() -> set[str]:
    return {i.symbol for i in UNIVERSE}


def _por_clase() -> dict[str, list]:
    grupos: dict[str, list] = {}
    for i in UNIVERSE:
        grupos.setdefault(i.asset_class, []).append(i)
    return grupos


def _en_lineas(items: list[str], ancho: int = 78, sangria: str = "  ") -> str:
    """Empaqueta `items` separados por coma sin partir ninguno entre dos líneas."""
    lineas: list[str] = []
    actual = sangria
    for k, item in enumerate(items):
        pieza = item + ("," if k < len(items) - 1 else "")
        if actual.strip() and len(actual) + 1 + len(pieza) > ancho:
            lineas.append(actual)
            actual = sangria + pieza
        else:
            actual += (" " if actual.strip() else "") + pieza
    lineas.append(actual)
    return "\n".join(lineas)


def _notas_de_clase() -> str:
    """Avisos que solo se escriben si hay a quien avisar (como el del volumen)."""
    clases = {i.asset_class for i in UNIVERSE}
    notas = []
    if "stocks_us" in clases:
        notas.append(
            "  Acciones: solo hay barras en la sesión regular de EE. UU. (unas 6,5 h"
            "\n  por día hábil (7 barras de 1h)). Entre sesiones el precio salta (gap"
            "\n  overnight) y no hay barras intermedias: un stop no puede ejecutarse"
            "\n  dentro del gap."
        )
    if "crypto" in clases:
        notas.append(
            "  Criptomonedas: cotizan 24 horas los 7 días, también en fines de semana,"
            "\n  así que no hay gaps de cierre de mercado ni efecto de apertura de sesión."
            "\n  Excepción: hasta 2020 el CFD de BTC no cotiza en fines de semana (solo días"
            "\n  hábiles); los fines de semana aparecen desde 2021."
        )
    # Más de seis meses tarde: `xauusd` (4 meses) y `qqq` (4) no cuentan como historia corta.
    limite = pd.Timestamp(EXPERIMENT_START) + pd.Timedelta(days=180)
    tardios = sorted(
        (i for i in UNIVERSE if pd.Timestamp(i.start) > limite), key=lambda i: (i.start, i.symbol)
    )
    if tardios:
        detalle = _en_lineas([f"{i.symbol} (desde {i.start})" for i in tardios])
        notas.append(
            "  Historia más corta que el resto (el período común arranca en"
            f" {EXPERIMENT_START}):\n{detalle}.\n  Sus mitades son más cortas y les"
            " cuesta más reunir las operaciones\n  exigidas: prefiere timeframes bajos ahí."
            " Si emparejas dos instrumentos, que\n  arranquen en fechas parecidas: un par"
            " solo usa las barras comunes y un\n  instrumento de historia corta recorta"
            " el tramo de ajuste del otro."
        )
    return ("\nNOTAS SOBRE CLASES E HISTORIAL\n" + "\n".join(notas) + "\n") if notas else ""


def describe_universo() -> str:
    """Bloque de texto para los prompts. Idéntico para los cuatro equipos."""
    lineas = []
    for clase, items in _por_clase().items():
        simbolos = [
            f"{i.symbol} ({cost_for(i.symbol).round_trip_bps:.1f} bps)"
            f"{'' if i.has_volume else ' (sin volumen)'}" for i in items
        ]
        nombre = _NOMBRES_CLASE.get(clase, clase)
        lineas.append(f"  {nombre}:\n{_en_lineas(simbolos)}")
    cuerpo = "\n".join(lineas)

    sin_volumen = sorted(i.symbol for i in UNIVERSE if not i.has_volume)
    # El aviso solo se escribe si hay a quien avisar: desde decisions/0037 la
    # fuente primaria trae volumen para todos, y una lista vacia con su
    # parrafo de advertencia seria ruido que el modelo tiene que descartar.
    aviso_volumen = (
        "\n  Estos instrumentos NO traen volumen y cualquier estrategia que lo"
        f" use\n  fallará sobre ellos: {', '.join(sin_volumen)}.\n"
        if sin_volumen else ""
    )
    notas = _notas_de_clase()

    return f"""INSTRUMENTOS DISPONIBLES ({len(UNIVERSE)} CFD al contado)
{cuerpo}

  Cada idea debe declarar en `instruments` uno o varios de esos símbolos
  exactamente como aparecen escritos. Una idea que nombre cualquier otra cosa
  no se puede evaluar y se descarta.

DATOS DISPONIBLES POR BARRA
  open, high, low, close, volume, indexados por fecha y hora.
  Timeframes: {", ".join(TIMEFRAMES)}. Declara uno en `timeframe`.

  El volumen de un CFD es volumen de tics del bróker —cuántas veces actualizó
  el precio— y no contratos negociados. Sirve como medida de actividad, no de
  volumen real de mercado.
{aviso_volumen}{notas}
  No hay nada más. En concreto NO hay: datos fundamentales, beneficios ni
  balances; tipos de interés, curva de tipos ni puntos forward; curva de
  futuros, vencimientos ni estructura temporal; opciones, VIX ni volatilidad
  implícita; libro de órdenes ni profundidad; noticias ni sentimiento;
  posicionamiento (COT) ni flujos.

COSTE POR OPERACIÓN
  Entre paréntesis, el coste de ida y vuelta en puntos básicos del nocional
  (horquilla más comisión; ver config/costs.py). Cada operación cerrada lo
  paga, y el laboratorio exige que el edge **sobreviva al doble** ya en el
  tramo con el que se ajusta. Una señal muy frecuente en un timeframe corto
  paga ese coste muchas veces: antes de proponerla, estima cuánto tiene que
  ganar cada operación solo para cubrirlo.

FORMA QUE DEBE TENER LA ESTRATEGIA
  Con **un instrumento**: una función recibe su DataFrame y devuelve entradas
  y salidas booleanas. Solo se opera en largo.

  Con **dos instrumentos (un par)**: la función recibe los dos marcos y
  devuelve cuándo el spread está barato y cuándo caro. Ahí sí hay pata corta,
  porque es el objeto de la estrategia.

  **También caben los PARES**: declara DOS instrumentos en `instruments` y la
  estrategia opera el spread entre ellos —comprando uno y vendiendo el otro a
  la vez—. Sirve para reversión del spread, valor relativo y arbitraje
  estadístico entre dos series.

  Un par se invierte al 50% en cada pata. No hay ratio de cobertura ajustable,
  así que **empareja instrumentos de escala y comportamiento comparables**:
  dos divisas del mismo grupo, dos índices, dos metales, dos energías, dos
  acciones o dos criptomonedas. Un par entre un índice y una divisa no queda
  cubierto y su spread es ruido.

  Siguen siendo imposibles, por construcción y no por criterio, las que
  necesitan mirar TRES O MÁS activos a la vez:
    - transversales o de factores (rankear activos entre sí)
    - rotación entre varios activos o clases
    - carteras neutrales con varias patas de cobertura

  Si una idea tuya necesita más de dos instrumentos, no la propongas: no hay
  forma de evaluarla y se descartará.

  Sí caben: seguimiento de tendencia, reversión a la media, rupturas,
  volatilidad, estacionalidad y calendario, patrones intradía —sobre una sola
  serie— y reversión del spread entre dos.

CUÁNTAS VECES TIENE QUE OPERAR
  El periodo se parte en dos mitades de unos 4 años cada una, y una estrategia
  necesita **{MIN_OPERACIONES} operaciones en cada mitad** para que sus métricas
  signifiquen algo. Por debajo se descarta, por buena que parezca.

  Eso descarta familias enteras antes de escribirlas. Sobre cuatro años:

    | Con qué frecuencia opera | Operaciones por mitad |          |
    |--------------------------|-----------------------|----------|
    | varias veces por semana  |            +de 400    | de sobra |
    | semanal                  |               ~200    | vale     |
    | quincenal                |               ~100    | justo    |
    | mensual                  |                ~48    | NO llega |
    | trimestral o estacional  |             4 a 16    | NO llega |

  Antes de proponer una idea, estima cuántas veces dispararía en cuatro años.
  Si la respuesta es "una o dos al año" —efecto Halloween, sell in May, rally de
  fin de año, estacionalidad de una materia prima— **no la propongas**: no hay
  forma de que reúna evidencia suficiente y se descartará sin llegar a
  evaluarse.

  Un patrón de calendario solo cabe si dispara al menos cada dos semanas: día
  de la semana sí, día del mes no.

QUÉ DE BUENA TIENE QUE SER
  El listón no es "ganar dinero". Medido sobre las estrategias evaluadas hasta
  ahora, el filtro que decide es el **Deflated Sharpe**, que corrige el Sharpe
  por haber probado 25 configuraciones de parámetros. En la práctica exige un
  **Sharpe anualizado de alrededor de 1,15** en el tramo que la estrategia no
  vio al ajustarse.

  De 19 estrategias con Sharpe positivo tras costes, solo 4 llegaron ahí.

  Lo que eso descarta: una idea que "funciona un poco" no sirve. Un Sharpe de
  0,5 es rentable y se rechaza igual, porque tras probar 25 configuraciones no
  se distingue de la suerte.

  Lo que eso premia: **edges simples y fuertes, no ajustes finos**. Una idea con
  una razón económica clara de por qué el mercado paga —una prima de riesgo que
  alguien cobra, una fricción estructural, un comportamiento forzado de otro
  participante— tiene más probabilidad de dar 1,15 que una combinación
  ingeniosa de indicadores.

  Antes de proponer una idea, pregúntate: si funciona, ¿POR QUÉ funciona? Si la
  respuesta es "porque estos indicadores se alinean", probablemente dé 0,4. Si
  es "porque alguien está obligado a operar en contra de esto", puede dar 1,5."""
