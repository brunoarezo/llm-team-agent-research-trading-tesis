import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (5, 9, "int"),
    "exit_hour": (14, 18, "int"),
    "overnight_ref_hour": (19, 23, "int"),
    "stop_pct": (0.3, 2.0, "float"),
}


def indicators(df, entry_hour, exit_hour, overnight_ref_hour, stop_pct):
    hour = df.index.hour
    close = df["close"]

    # Precio de cierre en la hora de referencia nocturna (p.ej. 21:00 del día
    # anterior). ffill solo propaga hacia adelante valores YA conocidos, sin
    # mirar al futuro.
    ref_mask = hour == overnight_ref_hour
    ref_close = close.where(ref_mask).ffill()

    # Retorno del tramo nocturno: cierre actual frente al último cierre de
    # referencia disponible (solo pasado).
    overnight_return = (close - ref_close) / ref_close

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ref_close"] = ref_close
    out["overnight_return"] = overnight_return
    return out


def generate_signals(df, entry_hour, exit_hour, overnight_ref_hour, stop_pct):
    ind = indicators(df, entry_hour, exit_hour, overnight_ref_hour, stop_pct)

    hour = df.index.hour
    close = df["close"].values
    low = df["low"].values
    overnight_return = ind["overnight_return"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = np.nan
    stop_frac = stop_pct / 100.0

    for i in range(n):
        h = hour[i]

        if in_position:
            hit_stop = low[i] <= stop_price
            is_exit_time = h == exit_hour
            if hit_stop or is_exit_time:
                exits[i] = True
                in_position = False
                stop_price = np.nan
            continue

        ret = overnight_return[i]
        if h == entry_hour and not np.isnan(ret) and ret < 0:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            stop_price = entry_price * (1.0 - stop_frac)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits