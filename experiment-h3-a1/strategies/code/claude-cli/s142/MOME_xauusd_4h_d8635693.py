import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "exp_k": (1.2, 4.0, "float"),
    "rango_n": (5, 30, "int"),
    "trend_n": (20, 200, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, exp_k, rango_n, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    # mediana del rango de las 'rango_n' barras PREVIAS (sin incluir la barra actual)
    median_range = rng.shift(1).rolling(rango_n).median()
    expansion_ratio = rng / median_range

    rng_safe = rng.replace(0.0, np.nan)
    close_pos = (close - low) / rng_safe

    trend_sma = close.rolling(trend_n).mean()

    out = pd.DataFrame(
        {
            "range": rng,
            "median_range": median_range,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "trend_sma": trend_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, exp_k, rango_n, trend_n, hold_bars):
    ind = indicators(df, exp_k, rango_n, trend_n, hold_bars)

    close = df["close"]
    low = df["low"]

    raw_signal = (
        (ind["expansion_ratio"] > exp_k)
        & (ind["close_pos"] > 0.5)
        & (close > ind["trend_sma"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    signal_vals = raw_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                stop_level = -np.inf
                # tras cerrar, esta misma barra puede re-evaluarse como nueva entrada
                if signal_vals[i]:
                    entries_arr[i] = True
                    in_position = True
                    bars_since_entry = 0
                    stop_level = low_vals[i]
        else:
            if signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
                stop_level = low_vals[i]

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits