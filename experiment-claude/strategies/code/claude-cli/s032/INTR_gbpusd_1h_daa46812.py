import pandas as pd
import numpy as np

# Hora (en el huso horario del feed) en la que abre la sesión de Londres.
# No se declara como parámetro libre porque es un ancla de calendario fija,
# no un valor a optimizar; el parámetro parametrizable es el inicio del
# solapamiento (overlap_hour).
LONDON_OPEN_HOUR = 8

PARAM_SPACE = {
    "overlap_hour": (11, 16, "int"),      # hora de arranque del solapamiento Londres-NY
    "threshold_atr": (0.2, 2.0, "float"), # desplazamiento mínimo desde apertura de Londres, en múltiplos de ATR
    "atr_period": (5, 30, "int"),         # periodo del ATR
    "range_pct": (0.3, 0.9, "float"),     # posición mínima del cierre dentro del rango de la barra de arranque
    "hold_bars": (2, 8, "int"),           # barras máximas en mercado tras la entrada
}


def indicators(df, overlap_hour, threshold_atr, atr_period, range_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # True range / ATR causales: usan solo la barra actual y el cierre previo.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Precio de apertura de la sesión de Londres del día en curso, propagado
    # hacia adelante SOLO dentro del mismo día (ffill: nunca usa el futuro).
    session_date = df.index.normalize()
    is_london_open_bar = df.index.hour == LONDON_OPEN_HOUR
    london_open_price = open_.where(is_london_open_bar)
    london_open_price = london_open_price.groupby(session_date).ffill()

    # Desplazamiento acumulado desde la apertura de Londres hasta el cierre actual.
    displacement = close - london_open_price

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo).
    bar_range = (high - low).replace(0, np.nan)
    range_position = (close - low) / bar_range

    # Nivel de umbral en unidades de precio (múltiplo de ATR).
    threshold_level = threshold_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "london_open_price": london_open_price,
            "displacement": displacement,
            "range_position": range_position,
            "threshold_level": threshold_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, overlap_hour, threshold_atr, atr_period, range_pct, hold_bars):
    ind = indicators(df, overlap_hour, threshold_atr, atr_period, range_pct, hold_bars)

    is_overlap_start_bar = df.index.hour == overlap_hour

    raw_entry_condition = (
        is_overlap_start_bar
        & ind["displacement"].notna()
        & ind["threshold_level"].notna()
        & ind["range_position"].notna()
        & (ind["displacement"] > ind["threshold_level"])
        & (ind["range_position"] >= range_pct)
    )

    n = len(df)
    cond = raw_entry_condition.to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_hit = close[i] < entry_low
            time_hit = bars_since_entry >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_low = np.nan
                bars_since_entry = 0
            continue

        if cond[i]:
            entries_arr[i] = True
            in_position = True
            entry_low = low[i]
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits