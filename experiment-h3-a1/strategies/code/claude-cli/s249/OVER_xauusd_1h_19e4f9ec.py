import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_hour": (11, 16, "int"),
    "close_hour": (18, 23, "int"),
    "exit_hour": (0, 8, "int"),
    "threshold": (-0.005, 0.002, "float"),
    "hold_max": (6, 30, "int"),
}


def indicators(df, open_hour, close_hour, exit_hour, threshold, hold_max):
    hours = df.index.hour
    dates = df.index.normalize()
    close = df["close"]

    # Precio de cierre de la barra de open_hour, propagado hacia adelante
    # solo dentro del mismo día (no usa información futura: en cada barra
    # solo se conoce el valor de open_hour si ya ocurrió ese día).
    open_marker = close.where(hours == open_hour)
    open_ref = open_marker.groupby(dates).ffill()

    session_return = close / open_ref - 1.0

    is_close_bar = pd.Series(hours == close_hour, index=df.index)
    is_exit_bar = pd.Series(hours == exit_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["open_ref"] = open_ref
    out["session_return"] = session_return
    out["is_close_bar"] = is_close_bar
    out["is_exit_bar"] = is_exit_bar
    return out


def generate_signals(df, open_hour, close_hour, exit_hour, threshold, hold_max):
    ind = indicators(df, open_hour, close_hour, exit_hour, threshold, hold_max)

    ret_vals = ind["session_return"].to_numpy()
    has_ref = ind["open_ref"].notna().to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()
    is_exit_bar = ind["is_exit_bar"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if is_exit_bar[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
            continue

        if (
            is_close_bar[i]
            and has_ref[i]
            and not np.isnan(ret_vals[i])
            and ret_vals[i] < threshold
        ):
            entries[i] = True
            in_position = True
            bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s