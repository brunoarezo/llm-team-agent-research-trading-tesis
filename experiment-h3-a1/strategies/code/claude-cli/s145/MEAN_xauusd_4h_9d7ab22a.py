import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: "Compra del cierre semanal débil en XAUUSD 4h"
#
# Tesis: el viernes por la tarde, mesas con límites de riesgo de fin de
# semana reducen posición por mandato (no por opinión), empujando el precio
# por debajo de su valor sin información nueva. Se compra esa debilidad
# forzada SOLO si la tendencia de fondo sigue intacta (close > SMA larga).
#
# Definición causal de "última barra de la semana":
#   En vez de mirar hacia adelante para saber si una barra es la última de
#   su semana (lo cual usaría información futura), se detecta el evento
#   equivalente y 100% causal: la barra que abre una semana NUEVA. En ese
#   instante ya se conoce todo lo necesario sobre la barra anterior (la
#   última de la semana que acaba de cerrar), porque esa barra ya ocurrió.
#   Así, la señal de entrada se evalúa en la barra que abre la nueva semana,
#   usando exclusivamente datos de la barra previa (shift(1)) y anteriores.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_trend": (10, 100, "int"),   # ventana de la SMA de tendencia de fondo
    "hold_bars": (5, 60, "int"),   # barras máximas en la operación
    "k_atr": (0.5, 5.0, "float"),  # múltiplo de ATR para el objetivo de salida
    "n_atr": (5, 30, "int"),       # ventana del ATR
}


def _week_id(df):
    # Identificador de semana ISO único (año*100 + semana) para no mezclar
    # la semana 1 de un año con la semana 1 de otro. Se deriva únicamente
    # del propio timestamp de cada barra: no usa información futura.
    iso = df.index.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int))


def _base_series(df, n_trend, n_atr):
    week_id = _week_id(df)

    # Apertura de la primera barra de cada semana. groupby(...).transform("first")
    # asigna, a cada fila de una semana, el valor de la fila cronológicamente
    # más temprana de esa misma semana. Como los datos están ordenados en el
    # tiempo, esa fila más temprana siempre ocurrió antes (o es la propia
    # fila actual): no hay filtración de información futura.
    week_open = df.groupby(week_id)["open"].transform("first")

    # SMA de tendencia de fondo (solo usa cierres pasados y el actual).
    sma_trend = df["close"].rolling(n_trend, min_periods=n_trend).mean()

    # ATR clásico (True Range con el cierre previo, causal).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # True si la barra actual es la primera de una semana nueva (se compara
    # únicamente con la barra anterior, dato ya conocido).
    new_week_start = week_id.ne(week_id.shift(1))

    return week_id, week_open, sma_trend, atr, new_week_start


def indicators(df, n_trend, hold_bars, k_atr, n_atr):
    week_id, week_open, sma_trend, atr, new_week_start = _base_series(
        df, n_trend, n_atr
    )

    close = df["close"]
    week_gap = close - week_open              # <0 => semana bajista hasta el momento
    trend_gap = close - sma_trend              # >0 => por encima de la tendencia
    target_price = close + k_atr * atr         # objetivo de salida si se entrara ahora
    new_week_flag = new_week_start.astype(float)

    out = pd.DataFrame(
        {
            "week_id": week_id.astype(float),
            "week_open": week_open,
            "sma_trend": sma_trend,
            "atr": atr,
            "week_gap": week_gap,
            "trend_gap": trend_gap,
            "target_price": target_price,
            "new_week_start": new_week_flag,
        },
        index=df.index,
    )
    # hold_bars no interviene en el cálculo de indicadores continuos (solo
    # gobierna el temporizador de salida), pero se declara para respetar
    # el contrato de parámetros compartidos con generate_signals.
    _ = hold_bars
    return out


def generate_signals(df, n_trend, hold_bars, k_atr, n_atr):
    week_id, week_open, sma_trend, atr, new_week_start = _base_series(
        df, n_trend, n_atr
    )

    close = df["close"]

    # Condición evaluada EN la última barra de la semana (aún desconocida
    # como tal en ese momento): semana bajista + tendencia de fondo intacta.
    bearish_week_close = close < week_open
    trend_ok = close > sma_trend
    last_bar_condition = (bearish_week_close & trend_ok).astype(bool)

    # Se traslada esa condición un paso adelante (shift(1)): en la barra que
    # abre la semana nueva, se comprueba lo que hizo la barra anterior (la
    # última de la semana que acaba de cerrar). Todo lo que usa shift(1)
    # es información estrictamente pasada respecto de la barra actual.
    prev_condition = last_bar_condition.shift(1).fillna(False).astype(bool)

    entries = (new_week_start & prev_condition).fillna(False).astype(bool)
    # La primerísima barra del histórico no tiene barra anterior válida.
    entries.iloc[0] = False

    n = len(df)
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_i = i
                entry_close = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_since = i - entry_i
            time_exit = bars_since >= hold_bars
            atr_ok = not np.isnan(entry_atr)
            target_exit = atr_ok and (close_vals[i] > entry_close + k_atr * entry_atr)
            if time_exit or target_exit:
                exits[i] = True
                in_position = False

    exits = pd.Series(exits, index=df.index)

    return entries, exits