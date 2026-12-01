import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "close_pct": (0.1, 0.5, "float"),
    "hold_max": (2, 30, "int"),
}


def indicators(df, lookback, range_mult, close_pct, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    # mediana de rango de las ultimas `lookback` barras, excluyendo la barra actual
    median_range_prev = rng.shift(1).rolling(lookback, min_periods=lookback).median()
    # posicion del cierre dentro de su propio rango (0 = low, 1 = high)
    close_pos = (close - low) / rng.replace(0, np.nan)

    # mediana de volumen (proxy de tics) de las ultimas `lookback` barras, excluyendo la actual
    median_vol_prev = volume.shift(1).rolling(lookback, min_periods=lookback).median()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["median_range_prev"] = median_range_prev
    out["close_pos"] = close_pos
    out["volume"] = volume
    out["median_vol_prev"] = median_vol_prev
    out["capitulation_bar"] = (rng > range_mult * median_range_prev) & (close_pos <= close_pct)
    out["calm_bar"] = volume < median_vol_prev
    out["midpoint"] = low + 0.5 * rng
    return out


def generate_signals(df, lookback, range_mult, close_pct, hold_max):
    ind = indicators(df, lookback, range_mult, close_pct, hold_max)

    # La barra de capitulacion es la barra PREVIA a la barra de calma actual.
    # Ambas condiciones (capitulacion en t-1 y colapso de tics en t, la barra actual ya cerrada)
    # se evaluan sobre barras cerradas: entramos al cierre de la barra de calma (t).
    capitulation_prev = ind["capitulation_bar"].shift(1).fillna(False)
    calm_now = ind["calm_bar"].fillna(False)

    entries = (capitulation_prev & calm_now).astype(bool)

    # El punto medio de referencia para la salida es el de la barra de capitulacion,
    # que quedo fijado un periodo antes de la entrada.
    midpoint_ref = ind["midpoint"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]

    in_position = False
    entry_idx = -1
    ref_mid = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = midpoint_ref.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] >= ref_mid or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            ref_mid = mid_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits