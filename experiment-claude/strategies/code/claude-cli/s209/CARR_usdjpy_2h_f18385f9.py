import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pre_roll_bars": (1, 8, "int"),      # barras antes del corte diario en que se permite entrar
    "ma_n": (10, 60, "int"),             # media movil que marca "carry vivo"
    "lookback": (5, 40, "int"),          # ventana para el maximo reciente (retroceso)
    "pullback_max": (0.2, 2.5, "float"), # retroceso maximo permitido, en multiplos de ATR20
    "hold_bars": (1, 12, "int"),         # barras que se mantiene la posicion tras cruzar el corte
}

# Corte de financiacion diario fijo (hora UTC de cierre de barra). No es un
# parametro libre: es una constante de calendario del mercado, igual para
# todas las evaluaciones.
ROLLOVER_HOUR = 22


def indicators(df, pre_roll_bars, ma_n, lookback, pullback_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media movil de referencia del carry ("vivo" si el precio esta por encima)
    ma = close.rolling(ma_n).mean()

    # ATR de 20 barras, causal: solo usa el cierre anterior y precios de la
    # barra actual/pasadas.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Maximo de las ultimas `lookback` barras (incluida la actual): solo
    # datos ya cerrados, ventana deslizante causal.
    rolling_max = high.rolling(lookback).max()
    pullback = rolling_max - close

    # Barras que faltan hasta el proximo corte de financiacion, calculado
    # UNICAMENTE a partir de la hora de cierre de la propia barra (dato ya
    # conocido en el momento de la barra, no requiere ver barras futuras ni
    # el largo total del dia). bar_hours se infiere de la mediana de los
    # deltas del indice para no asumir un timeframe fijo.
    idx = df.index
    hours = idx.hour + idx.minute / 60.0
    deltas = idx.to_series().diff().dropna()
    if len(deltas) > 0:
        bar_hours = deltas.dt.total_seconds().median() / 3600.0
    else:
        bar_hours = 2.0
    if not np.isfinite(bar_hours) or bar_hours <= 0:
        bar_hours = 2.0

    diff_hours = (ROLLOVER_HOUR - hours) % 24
    bars_to_rollover = np.round(diff_hours / bar_hours).astype(int)
    bars_to_rollover = pd.Series(bars_to_rollover, index=df.index)

    in_pre_roll_window = bars_to_rollover.between(1, pre_roll_bars)

    # Barras transcurridas desde el ultimo cruce del corte (bars_to_rollover
    # == 0), calculado con un contador acumulado causal: en cada fila solo
    # se usa informacion de filas pasadas y de la propia fila.
    rollover_flag = (bars_to_rollover == 0)
    rollover_group = rollover_flag.cumsum()
    bars_since_rollover = rollover_group.groupby(rollover_group).cumcount()
    bars_since_rollover = pd.Series(bars_since_rollover.values, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr20": atr20,
            "rolling_max": rolling_max,
            "pullback": pullback,
            "pullback_atr_ratio": pullback / atr20.replace(0, np.nan),
            "bars_to_rollover": bars_to_rollover,
            "in_pre_roll_window": in_pre_roll_window.astype(float),
            "rollover_flag": rollover_flag.astype(float),
            "bars_since_rollover": bars_since_rollover,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pre_roll_bars, ma_n, lookback, pullback_max, hold_bars):
    ind = indicators(df, pre_roll_bars, ma_n, lookback, pullback_max, hold_bars)
    close = df["close"]

    valid = ind[["ma", "atr20", "rolling_max"]].notna().all(axis=1)

    carry_alive = close > ind["ma"]
    shallow_pullback = ind["pullback"] < (pullback_max * ind["atr20"])
    in_window = ind["in_pre_roll_window"] > 0.5

    entries = valid & in_window & carry_alive & shallow_pullback

    lost_ma = close < ind["ma"]
    held_enough = ind["bars_since_rollover"] >= hold_bars
    exits = valid & (held_enough | lost_ma)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits