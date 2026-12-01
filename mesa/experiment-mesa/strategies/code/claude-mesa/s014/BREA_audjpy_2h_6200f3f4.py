import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_in": (30, 300, "int"),
    "n_out": (12, 120, "int"),
}


def indicators(df, n_in, n_out):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo rodante en barras: maximo de los n_in highs previos ya cerrados
    # (excluye la barra actual -> shift(1) antes del rolling)
    roof = high.shift(1).rolling(window=n_in, min_periods=n_in).max()

    # Suelo rodante en barras: minimo de los n_out lows previos ya cerrados
    floor = low.shift(1).rolling(window=n_out, min_periods=n_out).min()

    out = pd.DataFrame(index=df.index)
    out["roof"] = roof
    out["floor"] = floor
    out["close"] = close
    out["dist_to_roof"] = close - roof
    out["dist_to_floor"] = close - floor
    return out


def generate_signals(df, n_in, n_out):
    ind = indicators(df, n_in, n_out)
    close = df["close"]
    roof = ind["roof"]
    floor = ind["floor"]

    idx = df.index
    n = len(idx)

    # hora de la barra: se opera salvo en la barra de las 00:00 del broker
    try:
        hours = idx.hour
    except AttributeError:
        hours = pd.to_datetime(idx).hour
    is_midnight = pd.Series(hours == 0, index=idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    bars_held = 0
    hold_budget = 2 * n_in

    close_vals = close.values
    roof_vals = roof.values
    floor_vals = floor.values
    midnight_vals = is_midnight.values

    pending_exit = False  # salida disparada en barra 00:00, se ejecuta en la siguiente

    for i in range(n):
        c = close_vals[i]
        r = roof_vals[i]
        f = floor_vals[i]
        is_mid = midnight_vals[i]

        if in_position:
            bars_held += 1

            if pending_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                pending_exit = False
                continue

            trail_exit = (not np.isnan(f)) and (c < f)
            time_exit = bars_held >= hold_budget
            exit_signal = trail_exit or time_exit

            if exit_signal:
                if is_mid:
                    # no se opera en la barra de las 00:00: se posterga
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_held = 0
        else:
            if is_mid:
                continue
            if (not np.isnan(r)) and (c > r):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                pending_exit = False

    return entries, exits