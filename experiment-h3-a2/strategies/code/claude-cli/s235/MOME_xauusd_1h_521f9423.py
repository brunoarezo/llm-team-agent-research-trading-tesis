import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "exp_mult": (1.2, 3.0, "float"),    # umbral de expansión de rango sobre su media
    "range_len": (20, 80, "int"),       # ventana de la media de rango (referencia ~50)
    "close_pct": (0.5, 0.95, "float"),  # cierre mínimo dentro del propio rango de la barra
    "trend_len": (20, 100, "int"),      # ventana de la media de tendencia
    "hold_max": (2, 12, "int"),         # barras máximas en posición (salida por tiempo)
}


def indicators(df, exp_mult, range_len, close_pct, trend_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_len, min_periods=range_len).mean()

    denom = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / denom  # posición del cierre dentro de la barra, en [0,1]

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "avg_range": avg_range,
            "close_pos": close_pos,
            "trend_ma": trend_ma,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, exp_mult, range_len, close_pct, trend_len, hold_max):
    ind = indicators(df, exp_mult, range_len, close_pct, trend_len, hold_max)

    expansion = ind["bar_range"] > (exp_mult * ind["avg_range"])
    absorption = ind["close_pos"] > close_pct
    session = (ind["hour"] >= 11.0) & (ind["hour"] < 21.0)
    trend_ok = df["close"] > ind["trend_ma"]

    signal = expansion & absorption & session & trend_ok
    signal = signal.fillna(False).to_numpy(dtype=bool)

    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    signal_low = math.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            early_exit = close_arr[i] < signal_low
            time_exit = bars_held >= hold_max
            if early_exit or time_exit:
                exits[i] = True
                in_position = False
        else:
            if i > 0 and signal[i - 1]:
                entries[i] = True
                in_position = True
                signal_low = low_arr[i - 1]
                bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits