import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 220, "int"),
    "pendiente_n": (3, 30, "int"),
    "ruptura_n": (5, 40, "int"),
    "estancamiento_n": (2, 15, "int"),
}


def indicators(df, sma_n, pendiente_n, ruptura_n, estancamiento_n):
    close = df["close"]

    sma = close.rolling(sma_n).mean()
    sma_prev = sma.shift(pendiente_n)
    sma_slope = sma - sma_prev

    rolling_max_close = close.rolling(ruptura_n).max()
    is_breakout = close >= rolling_max_close

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["rolling_max_close"] = rolling_max_close
    out["is_breakout"] = is_breakout.astype(float)
    return out


def generate_signals(df, sma_n, pendiente_n, ruptura_n, estancamiento_n):
    close = df["close"]
    n = len(df)

    ind = indicators(df, sma_n, pendiente_n, ruptura_n, estancamiento_n)
    sma = ind["sma"]
    sma_slope = ind["sma_slope"]

    trend_up = close > sma
    slope_positive = sma_slope > 0
    is_breakout = ind["is_breakout"] > 0.5

    valid = sma.notna() & sma_slope.notna()

    entries_raw = trend_up & slope_positive & is_breakout & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = -np.inf
    bars_since_new_peak = 0

    close_vals = close.values
    trend_up_vals = trend_up.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]

        if in_position:
            # Chequear condiciones de salida sobre la barra actual (cerrada)
            if c > peak_close:
                peak_close = c
                bars_since_new_peak = 0
            else:
                bars_since_new_peak += 1

            lost_trend = not trend_up_vals[i]

            if bars_since_new_peak >= estancamiento_n or lost_trend:
                exits_arr[i] = True
                in_position = False
                peak_close = -np.inf
                bars_since_new_peak = 0
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                peak_close = c
                bars_since_new_peak = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits