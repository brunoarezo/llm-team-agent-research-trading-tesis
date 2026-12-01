import pandas as pd
import numpy as np
import math

# Hora UTC aproximada de reapertura del mercado de Oceania (Wellington/Sidney)
# tras el fin de semana / rollover diario. Se usa como ancla fija de la
# ventana de baja profundidad; no es un parámetro libre porque no determina
# "si" hay señal sino "cuándo" se permite evaluarla.
OCEANIA_OPEN_HOUR = 21  # UTC

PARAM_SPACE = {
    "vol_len": (20, 300, "int"),
    "drop_len": (2, 10, "int"),
    "k_sigma": (0.5, 3.5, "float"),
    "window_hours": (2, 12, "int"),
    "max_hold": (4, 36, "int"),
}


def indicators(df, vol_len, drop_len, k_sigma, window_hours, max_hold):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(vol_len).std()

    cum_ret = np.log(close / close.shift(drop_len))
    threshold = -k_sigma * sigma * math.sqrt(drop_len)

    vol_avg100 = volume.rolling(100).mean()

    sma_drop = close.rolling(drop_len).mean()

    hours = pd.Series(df.index.hour, index=df.index)
    hours_since_open = (hours - OCEANIA_OPEN_HOUR) % 24
    low_depth_window = (hours_since_open < window_hours).astype(float)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["cum_ret"] = cum_ret
    out["threshold"] = threshold
    out["vol_avg100"] = vol_avg100
    out["sma_drop"] = sma_drop
    out["low_depth_window"] = low_depth_window
    return out


def generate_signals(df, vol_len, drop_len, k_sigma, window_hours, max_hold):
    ind = indicators(df, vol_len, drop_len, k_sigma, window_hours, max_hold)

    close = df["close"]
    volume = df["volume"]

    raw_entry = (
        (ind["cum_ret"] < ind["threshold"])
        & (ind["low_depth_window"] > 0.5)
        & (volume > ind["vol_avg100"])
        & ind["cum_ret"].notna()
        & ind["threshold"].notna()
        & ind["vol_avg100"].notna()
        & ind["sma_drop"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_drop_vals = ind["sma_drop"].values
    raw_entry_vals = raw_entry.values

    n = len(df)
    in_position = False
    bars_held = 0
    entry_sma_drop = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = close_vals[i] >= entry_sma_drop
            timed_out = bars_held >= max_hold
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_sma_drop = np.nan
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_sma_drop = sma_drop_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits