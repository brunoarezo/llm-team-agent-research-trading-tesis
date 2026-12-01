"""Motor de backtesting sobre VectorBT.

Fuente: roadmap_tesis.md §8 (backtesting realista) y decisions/0014 (costes).

REGLA ANTI-LOOKAHEAD, LA MÁS IMPORTANTE DEL MOTOR
    Una señal se calcula con el cierre de la barra `i` y se ejecuta en la
    **apertura de la barra `i+1`**. Ejecutar al cierre de la misma barra que
    generó la señal equivale a operar con información que en ese instante no
    existía, y es el error que más infla los resultados de un backtest.

    Se implementa pasando `price = open.shift(-1)`: en el índice `i`, el precio
    de ejecución es la apertura de `i+1`. La última barra queda sin precio de
    ejecución, así que sus señales se anulan en lugar de rellenarse.

    OJO al leer los registros de operaciones: `Entry Timestamp` es la barra que
    **generó la señal**, no la barra en la que se ejecutó. El precio de llenado
    sí corresponde a la barra siguiente. Confundirlas al analizar resultados
    llevaría a creer que hay lookahead donde no lo hay.

COSTES
    Por instrumento, desde config/costs.py. `fees` en VectorBT es la fracción
    aplicada por orden, así que recibe el coste **por lado**; el de ida y
    vuelta sale solo al haber entrada y salida.

    El multiplicador permite el gate de estrés de decisions/0006: la misma
    estrategia se re-evalúa a 1,5x y 2x y la que solo sobrevive con el coste
    nominal se descarta.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import pandas as pd
import vectorbt as vbt
from vectorbt.portfolio.enums import OppositeEntryMode

from team_agent.config.costs import cost_for

# Frecuencia que VectorBT usa para anualizar. Sin esto, el Sharpe sale mal
# escalado y en silencio.
_FREQ = {"15min": "15min", "30min": "30min", "1h": "1h", "2h": "2h", "4h": "4h"}


@dataclass(frozen=True)
class BacktestResult:
    portfolio: vbt.Portfolio
    n_trades: int
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    total_return: float
    win_rate: float
    profit_factor: float
    expectancy: float
    # Cuántas operaciones cerró el stop del motor. 0 en el brazo `sin_stop`.
    # Es lo que permite comprobar que un stop declarado llegó a actuar, en vez
    # de suponerlo (decisions/0117).
    n_stops: int = 0


def _execution_price(ohlcv: pd.DataFrame) -> pd.Series:
    """Apertura de la barra siguiente (anti-lookahead)."""
    return ohlcv["open"].shift(-1)


def atr(ohlcv: pd.DataFrame, n: int) -> pd.Series:
    """Average True Range: la unidad en la que se mide la distancia del stop.

    Se usa ATR y no un porcentaje fijo porque un 1% significa cosas distintas en
    el oro a 4h y en el euro-dólar a 15min. El ATR normaliza esa diferencia, así
    que un `stop_atr` de 2,0 es comparable entre estrategias -- y esa
    comparabilidad es lo que el análisis del brazo necesita.

    El desplazamiento del cierre previo es lo que evita mirar al futuro: el TR
    de la barra `i` usa el cierre de `i-1`, nunca el de `i+1`.
    """
    previo = ohlcv["close"].shift(1)
    tr = pd.concat([
        ohlcv["high"] - ohlcv["low"],
        (ohlcv["high"] - previo).abs(),
        (ohlcv["low"] - previo).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def run_backtest(
    ohlcv: pd.DataFrame,
    entries: pd.Series,
    exits: pd.Series,
    symbol: str,
    timeframe: str,
    cost_multiplier: float = 1.0,
    stop_atr: float | None = None,
) -> BacktestResult:
    """Backtestea una estrategia con ejecución en la barra siguiente.

    `cost_multiplier` implementa el gate de estrés de costes; con 1.0 usa el
    coste nominal del instrumento.

    `stop_atr` es la distancia del stop en múltiplos de ATR, y solo llega con
    valor en el brazo `declarado` (decisions/0117). Con `None` el motor se
    comporta EXACTAMENTE como antes: `sl_stop=np.nan` desactiva el stop en
    VectorBT, así que el brazo de referencia no se mueve ni un decimal.
    """
    if timeframe not in _FREQ:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {tuple(_FREQ)}.")
    if not (len(ohlcv) == len(entries) == len(exits)):
        raise ValueError("ohlcv, entries y exits deben tener la misma longitud.")

    price = _execution_price(ohlcv)
    executable = price.notna()  # la última barra no tiene precio de ejecución

    fees = cost_for(symbol).fees * cost_multiplier

    extra: dict = {}
    if stop_atr is not None:
        from vectorbt.portfolio.enums import StopEntryPrice, StopExitPrice

        from team_agent.config.settings import STOP_ATR_N

        # `sl_stop` es una FRACCIÓN del precio de entrada, no una distancia
        # absoluta: hay que dividir por un precio o el stop quedaría a una
        # distancia de varios cientos por ciento y no saltaría nunca.
        #
        # Divide por `price` (el precio de LLENADO, `open.shift(-1)`) y no por
        # `close`: `stop_entry_price=StopEntryPrice.FillPrice` aplica la
        # fracción sobre ese precio de llenado, así que dividir por `close`
        # dejaba la distancia real en `stop_atr*ATR*(open[i+1]/close[i])` en
        # vez de `stop_atr*ATR` -- justo el factor de comparabilidad entre
        # estrategias que el ATR existe para dar (decisions/0117).
        #
        # `price` no tiene valor en la última barra (no hay barra siguiente,
        # regla anti-lookahead): ahí se usa `close` como relleno inerte, sólo
        # para no dividir por NaN. Da igual qué valor tenga: `executable` ya
        # excluye esa barra de poder abrir o cerrar cualquier operación.
        divisor = price.fillna(ohlcv["close"])
        distancia = (stop_atr * atr(ohlcv, STOP_ATR_N)) / divisor
        extra = {
            "high": ohlcv["high"],
            "low": ohlcv["low"],
            "sl_stop": distancia,
            # Mide desde el precio de LLENADO --nuestra apertura de la barra
            # siguiente--, no desde el cierre que generó la señal. Sin esto el
            # stop miraría al futuro (decisions/0074).
            "stop_entry_price": StopEntryPrice.FillPrice,
            "stop_exit_price": StopExitPrice.StopMarket,
        }

    pf = vbt.Portfolio.from_signals(
        close=ohlcv["close"],
        entries=entries.fillna(False) & executable,
        exits=exits.fillna(False) & executable,
        price=price,
        fees=fees,
        freq=_FREQ[timeframe],
        **extra,
    )
    resultado = _summarize(pf)
    if stop_atr is None:
        return resultado

    # VectorBT no dice por qué cerró cada operación, así que se deduce -- pero
    # NO mirando si esa barra tenía señal de salida: cuando el stop y la señal
    # caen en la MISMA barra, VectorBT ejecuta por el stop (el precio de
    # salida queda en el nivel del stop, no en la apertura de la barra
    # siguiente que habría usado la señal) y sin embargo `exits` en esa barra
    # es True, así que compararla contra `exits` clasifica el cierre como
    # "señal" y sub-cuenta `n_stops` justo en el caso límite en el que compiten.
    #
    # Se compara en cambio el PRECIO de salida contra el nivel de stop de la
    # operación: si coinciden (con tolerancia por redondeo), lo cerró el stop,
    # haya o no señal en esa barra. El nivel se reconstruye con la misma
    # fracción (`distancia`) que se le dio a VectorBT, tomada en la barra de
    # la SEÑAL de entrada -- `Entry Timestamp` -- porque el motor no mira al
    # futuro: la fracción que rigió esa operación es la que existía en el
    # instante en que se generó la señal, no una recalculada después.
    registros = pf.trades.records_readable
    n_stops = 0
    for _, fila in registros.iterrows():
        if fila["Status"] != "Closed":
            continue
        sl_frac = distancia.loc[fila["Entry Timestamp"]]
        if pd.isna(sl_frac):
            # ATR todavía en calentamiento cuando se generó la señal: VectorBT
            # recibió sl_stop=NaN para esa entrada y el stop estuvo inactivo,
            # así que este cierre no puede ser un stop.
            continue
        nivel_stop = fila["Avg Entry Price"] * (1 - sl_frac)
        if math.isclose(fila["Avg Exit Price"], nivel_stop, rel_tol=1e-6, abs_tol=1e-9):
            n_stops += 1
    return dataclasses.replace(resultado, n_stops=n_stops)


def _summarize(pf: vbt.Portfolio, contar_por_apertura: bool = False) -> BacktestResult:
    """Resume el portfolio.

    `contar_por_apertura` cuenta **cuántas veces se abrió la posición** en vez
    de cuántos apuntes hay. Importa para los pares: cada operación deja dos
    apuntes, uno por pata, y contarlos duplicaría su cifra frente a una
    estrategia de un solo instrumento. El piso de evidencia se aplica igual a
    todas, así que una asimetría de conteo relajaría el listón solo para los
    pares (decisions/0043).
    """
    trades = pf.trades
    n = int(trades.count())

    if n == 0:
        return BacktestResult(pf, 0, *(float("nan"),) * 8)

    registros = trades.records_readable
    if contar_por_apertura:
        n = int(registros["Entry Timestamp"].nunique())

    pnl = registros["PnL"]
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_loss = float(-losses.sum())

    if contar_por_apertura:
        # Ganar la operación es que la suma de las dos patas sea positiva, no
        # que una pata individual lo sea: una pata puede ganar y la otra
        # perder más, y el par en conjunto perder igual. Contar patas
        # ganadoras sueltas contra aperturas en el denominador es lo que
        # producía win_rate > 100%.
        pnl_por_apertura = registros.groupby("Entry Timestamp")["PnL"].sum()
        n_ganadoras = int((pnl_por_apertura > 0).sum())
    else:
        n_ganadoras = len(wins)

    return BacktestResult(
        portfolio=pf,
        n_trades=n,
        sharpe_ratio=float(pf.sharpe_ratio()),
        sortino_ratio=float(pf.sortino_ratio()),
        calmar_ratio=float(pf.calmar_ratio()),
        max_drawdown=float(pf.max_drawdown()),
        total_return=float(pf.total_return()),
        win_rate=n_ganadoras / n,
        # Sin pérdidas brutas el profit factor es infinito, no un número grande.
        profit_factor=float(wins.sum()) / gross_loss if gross_loss > 0 else float("inf"),
        expectancy=float(pnl.mean()),
    )


# --------------------------------------------------------------------------
# Pares: dos instrumentos, una pata larga y otra corta
# --------------------------------------------------------------------------
#
# NOCIONAL IGUAL EN CADA PATA, Y POR QUÉ NO SE ESTIMA UNA RATIO DE COBERTURA
#     Un par "de libro" ajusta la proporción entre patas por regresión o
#     cointegración. Aquí se reparte 50/50 a propósito.
#
#     Estimar esa ratio es **un procedimiento de ajuste más**, con su propio
#     riesgo de mirar al futuro: calculada sobre todo el histórico filtra
#     información del tramo de evaluación, y calculada de forma móvil añade su
#     propia ventana como parámetro libre. Merece su propio control y su propia
#     decisión, no colarse como detalle de implementación.
#
#     La consecuencia se asume y se declara: los pares que se pueden expresar
#     son los de instrumentos de escala comparable —eurusd contra gbpusd,
#     sp500 contra ndx, oro contra plata— y no los que necesitan una cobertura
#     desigual (decisions/0043).
#
# EL REPARTO NO ES OPCIONAL
#     Con `cash_sharing` las dos patas compiten por el mismo efectivo y, sin
#     tamaño explícito, la primera columna se lo lleva todo: medido, 27
#     operaciones en una pata y 11 en la otra. Con `size=0.5` en porcentaje
#     salen 27 y 27, que es lo que un par debe producir.

_LADO_A, _LADO_B = "A", "B"


def _marco(serie_a: pd.Series, serie_b: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({_LADO_A: serie_a, _LADO_B: serie_b})


def run_pair_backtest(
    ohlcv_a: pd.DataFrame,
    ohlcv_b: pd.DataFrame,
    entradas_largo: pd.Series,
    salidas_largo: pd.Series,
    entradas_corto: pd.Series,
    salidas_corto: pd.Series,
    symbol_a: str,
    symbol_b: str,
    timeframe: str,
    cost_multiplier: float = 1.0,
) -> BacktestResult:
    """Backtestea un par: largo el spread compra A y vende B; corto, al revés.

    Las señales describen el **spread**, no cada pata: la estrategia dice
    cuándo el spread está barato o caro, y el motor traduce eso a las dos patas.
    Que el modelo no tenga que expresar las cuatro combinaciones por separado
    elimina toda una familia de errores de signo.

    Los dos marcos deben venir ya alineados al mismo índice.
    """
    if timeframe not in _FREQ:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {tuple(_FREQ)}.")
    if not ohlcv_a.index.equals(ohlcv_b.index):
        raise ValueError(
            "Los dos instrumentos deben venir alineados al mismo índice: "
            f"{len(ohlcv_a)} frente a {len(ohlcv_b)} barras."
        )

    precio = _marco(_execution_price(ohlcv_a), _execution_price(ohlcv_b))
    ejecutable = precio.notna().all(axis=1)  # ambas patas o ninguna

    def _limpia(s: pd.Series) -> pd.Series:
        return s.fillna(False).astype(bool) & ejecutable

    largo, salida_l = _limpia(entradas_largo), _limpia(salidas_largo)
    corto, salida_c = _limpia(entradas_corto), _limpia(salidas_corto)

    # La pata A sigue el signo del spread; la B hace lo contrario.
    entradas = _marco(largo, corto)
    cortos = _marco(corto, largo)
    salidas = _marco(salida_l | salida_c, salida_l | salida_c)

    fees = pd.DataFrame(
        {_LADO_A: cost_for(symbol_a).fees * cost_multiplier,
         _LADO_B: cost_for(symbol_b).fees * cost_multiplier},
        index=ohlcv_a.index,
    )

    pf = vbt.Portfolio.from_signals(
        close=_marco(ohlcv_a["close"], ohlcv_b["close"]),
        price=precio,
        entries=entradas, exits=salidas,
        short_entries=cortos, short_exits=salidas,
        fees=fees,
        freq=_FREQ[timeframe],
        group_by=True, cash_sharing=True,
        size=0.5, size_type="percent", call_seq="auto",
        # Un giro directo de largo a corto sin salida por medio revienta con
        # tamano porcentual —"SizeType.Percent does not support position
        # reversal"— y se llevo dos ideas de una sesion. `Close` cierra en vez
        # de invertir, asi que no cae.
        #
        # Pero cerrar sin abrir PIERDE la operacion del giro en silencio, que
        # es peor que un error. Por eso el contrato exige salir antes de girar
        # y `smoke_test_par` lo comprueba: esto es solo la red de seguridad
        # (decisions/0048).
        upon_opposite_entry=OppositeEntryMode.Close,
    )
    return _summarize(pf, contar_por_apertura=True)
