"""Las mediciones que arbitran el debate adversarial (decisions/0095).

QUÉ SON
    Tres pruebas deterministas que se corren cuando el Challenger emite una
    objeción falsable. La objeción no se responde con prosa: se responde con el
    número que el propio Challenger dijo que le haría retirarla.

POR QUÉ ESTAS TRES Y NO OTRAS
    Cubren los ejes donde el `ValidationReport` está más flojo, y ninguno tiene
    hoy una medición sobre el tramo de EVALUACIÓN:

    - `subperiodo` — dependencia de régimen. `wf_profitable_windows` se calcula
      con walk-forward anclado dentro del in-sample, para no hacer double-dipping
      contra la evaluación (decisions/0006), así que no dice nada sobre cómo se
      comporta la estrategia a lo largo del tramo con el que se la juzga.
    - `sin_mejores_operaciones` — ¿el resultado sale de unas pocas operaciones?
      Hoy solo hay el proxy `wf_equity_r2`, y también sobre el in-sample.
    - `retardo_de_ejecucion` — implementabilidad. No hay nada.

    Se descartaron `coste` (el informe ya trae 1x, 1,5x y 2x),
    `sensibilidad_parametro` (lo cubre `plateau_width`, que ya es un gate) y
    `otro_instrumento` (reevaluar en otro símbolo cambia la estrategia declarada
    en vez de medirla).

    El catálogo está CERRADO. Entra en el hash congelado del pre-registro, así
    que agregar una cuarta sonda parte el experimento en dos.

TODAS DEVUELVEN LA MISMA ESCALA, Y NO ES UN DETALLE
    `valor` es siempre un Sharpe anualizado, comparable con los que el
    Challenger ya vio en el `ValidationReport`. Por eso
    `sin_mejores_operaciones` re-corre el backtest sin las entradas de las
    mejores operaciones, en lugar de calcular un Sharpe sobre el PnL por
    operación: eso daría un número en otra escala, y el umbral que el modelo
    fijó dejaría de significar lo que él creía.

EL CONTEO VIAJA CON EL DATO
    Cada `resumen` dice sobre cuántas operaciones se midió. Una sonda puede no
    ser concluyente —tres operaciones en un subperíodo dan un Sharpe que no
    significa nada— y el Challenger tiene que poder verlo antes de sostener o
    retirar su objeción: no se le pide un veredicto sobre una medición vacía
    sin decirle que está vacía.

`None` ES "NO CONCLUYENTE", NO "REFUTADO"
    Un tramo sin operaciones da un Sharpe NaN. Si NaN llegara a la comparación,
    `NaN >= umbral` sale `False` en silencio, que es indistinguible de haber
    medido y encontrado que la objeción se sostiene. Se convierte a `None` y
    `refuta()` devuelve `None`: no se midió, y eso se dice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from team_agent.backtesting.engine import BacktestResult, run_backtest

SONDAS: tuple[str, ...] = (
    "subperiodo", "sin_mejores_operaciones", "retardo_de_ejecucion")

# Cotas de los parámetros que propone el modelo. Un modelo puede pedir 40
# subperíodos sobre un tramo que no da para eso; acotar es preferible a
# devolver una medición vacía y llamarla evidencia.
MAX_SUBPERIODOS = 4
MIN_SUBPERIODOS = 2
MAX_OPERACIONES_QUITADAS = 5


@dataclass(frozen=True)
class ContextoSonda:
    """Todo lo que una sonda necesita, tal como `session.py` ya lo tiene."""

    ohlcv: pd.DataFrame
    entries: pd.Series
    exits: pd.Series
    symbol: str
    timeframe: str
    # La distancia de stop que la estrategia declaró (decisions/0117). Las
    # sondas arbitran el debate sobre la MISMA estrategia que juzgan los gates,
    # y esa estrategia incluye su stop: medirla sin él le daría al Challenger
    # cifras de un objeto que nadie va a operar. Con `None` —el brazo de
    # referencia— el motor se comporta exactamente como antes.
    stop_atr: float | None = None


@dataclass(frozen=True)
class ResultadoSonda:
    sonda: str
    parametro: int | None
    valor: float | None  # la ÚNICA cifra que se compara con el umbral
    detalle: dict[str, float] = field(default_factory=dict)
    # Sobre cuántas operaciones se midió. Va DENTRO de `resumen`, que es lo
    # que el Challenger lee: una sonda con seis operaciones y otra con
    # doscientas dan la misma cifra y no valen lo mismo, y el diseño promete
    # que el conteo llegue con el dato para que no se fuerce un veredicto
    # sobre una medición casi vacía.
    n_operaciones: int | None = None
    resumen: str = ""


def _limpio(x: float) -> float | None:
    """NaN e infinitos son 'no se pudo medir', no un número."""
    return None if x is None or not math.isfinite(x) else float(x)


def _corre(ctx: ContextoSonda, entries: pd.Series, exits: pd.Series,
           ohlcv: pd.DataFrame | None = None) -> BacktestResult:
    return run_backtest(
        ctx.ohlcv if ohlcv is None else ohlcv,
        entries, exits, ctx.symbol, ctx.timeframe,
        stop_atr=ctx.stop_atr,
    )


def _subperiodo(ctx: ContextoSonda, parametro: int | None) -> ResultadoSonda:
    n = max(MIN_SUBPERIODOS, min(int(parametro or 3), MAX_SUBPERIODOS))
    corte = len(ctx.ohlcv) // n

    detalle: dict[str, float] = {}
    operaciones = 0
    for i in range(n):
        ini = i * corte
        fin = len(ctx.ohlcv) if i == n - 1 else (i + 1) * corte
        bt = _corre(ctx, ctx.entries.iloc[ini:fin], ctx.exits.iloc[ini:fin],
                    ctx.ohlcv.iloc[ini:fin])
        s = _limpio(bt.sharpe_ratio)
        detalle[f"tramo_{i + 1}"] = float("nan") if s is None else s
        operaciones += bt.n_trades

    finitos = [v for v in detalle.values() if math.isfinite(v)]
    valor = min(finitos) if finitos else None

    partes = ", ".join(
        f"{k}: {'sin operaciones' if not math.isfinite(v) else f'{v:.2f}'}"
        for k, v in detalle.items())
    return ResultadoSonda(
        "subperiodo", n, valor, detalle, operaciones,
        f"Sharpe por subperíodo del tramo de evaluación ({partes}), sobre "
        f"{operaciones} operaciones en total. "
        f"El peor tramo es la cifra que decide.",
    )


def _sin_mejores_operaciones(ctx: ContextoSonda, parametro: int | None) -> ResultadoSonda:
    k = max(1, min(int(parametro or 3), MAX_OPERACIONES_QUITADAS))
    base = _corre(ctx, ctx.entries, ctx.exits)

    if base.n_trades == 0:
        return ResultadoSonda(
            "sin_mejores_operaciones", k, None, {}, 0,
            "No hay operaciones que quitar: la sonda no mide nada.")

    registros = base.portfolio.trades.records_readable
    k_real = min(k, len(registros))
    mejores = registros.nlargest(k_real, "PnL")["Entry Timestamp"]

    entries = ctx.entries.copy()
    entries.loc[entries.index.isin(mejores)] = False
    bt = _corre(ctx, entries, ctx.exits)

    valor = _limpio(bt.sharpe_ratio)
    # `or float("nan")` convertía un Sharpe base de exactamente 0.0 —que es
    # una medición válida— en NaN, porque 0.0 es falsy. La ausencia se
    # pregunta con `is None`.
    base_limpio = _limpio(base.sharpe_ratio)
    detalle = {"sharpe_con_todas":
               float("nan") if base_limpio is None else base_limpio}
    return ResultadoSonda(
        "sin_mejores_operaciones", k, valor, detalle, bt.n_trades,
        f"Quitando las {k_real} operaciones más rentables de las "
        f"{base.n_trades}, el Sharpe pasa de "
        f"{base.sharpe_ratio:.2f} a "
        f"{'no medible' if valor is None else f'{valor:.2f}'} "
        f"sobre las {bt.n_trades} que quedan.",
    )


def _retardo_de_ejecucion(ctx: ContextoSonda, parametro: int | None) -> ResultadoSonda:
    barras = 1  # el motor ya ejecuta en la apertura siguiente; esto añade una más
    entries = ctx.entries.shift(barras, fill_value=False)
    exits = ctx.exits.shift(barras, fill_value=False)
    bt = _corre(ctx, entries, exits)

    valor = _limpio(bt.sharpe_ratio)
    return ResultadoSonda(
        "retardo_de_ejecucion", barras, valor, {}, bt.n_trades,
        f"Con una barra más de retardo en la ejecución, el Sharpe es "
        f"{'no medible' if valor is None else f'{valor:.2f}'} "
        f"sobre {bt.n_trades} operaciones.",
    )


_DESPACHO = {
    "subperiodo": _subperiodo,
    "sin_mejores_operaciones": _sin_mejores_operaciones,
    "retardo_de_ejecucion": _retardo_de_ejecucion,
}


def correr_sonda(nombre: str, parametro: int | None,
                 ctx: ContextoSonda) -> ResultadoSonda:
    if nombre not in _DESPACHO:
        raise ValueError(f"sonda desconocida: {nombre!r}. Usar {SONDAS}")
    return _DESPACHO[nombre](ctx, parametro)


def refuta(resultado: ResultadoSonda, umbral: float,
           direccion: str) -> bool | None:
    """¿La medición refuta la objeción, según el criterio que el propio
    Challenger fijó antes de verla?

    `None` cuando no se pudo medir. No se interpreta como refutación: una
    objeción no medida sigue en pie.
    """
    if resultado.valor is None:
        return None
    if direccion == "por_encima":
        return resultado.valor >= umbral
    if direccion == "por_debajo":
        return resultado.valor <= umbral
    raise ValueError(f"dirección desconocida: {direccion!r}")
