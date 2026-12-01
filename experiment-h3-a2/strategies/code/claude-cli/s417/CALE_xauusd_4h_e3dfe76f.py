import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (2, 5, "int"),
    "entry_hour": (0, 23, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_bars": (3, 20, "int"),
}


def indicators(df, entry_dow, entry_hour, hold_bars, stop_bars):
    out = pd.DataFrame(index=df.index)

    dow = df.index.dayofweek
    hour = df.index.hour

    out["dow"] = dow
    out["hour"] = hour

    # Marca continua: 1 si la barra cerrada corresponde al dia/hora objetivo
    # de entrada (dow == entry_dow y hour >= entry_hour), 0 si no.
    out["is_entry_window"] = ((dow == entry_dow) & (hour >= entry_hour)).astype(float)

    # Minimo movil de las stop_bars barras previas (sin mirar la barra actual),
    # usado como nivel de stop continuo.
    out["stop_level"] = df["low"].shift(1).rolling(stop_bars).min()

    return out


def generate_signals(df, entry_dow, entry_hour, hold_bars, stop_bars):
    n = len(df)
    dow = df.index.dayofweek
    hour = df.index.hour

    in_entry_window = (dow == entry_dow) & (hour >= entry_hour)

    # Solo disparamos en la primera barra cerrada que entra en la ventana
    # objetivo (evita reentradas repetidas cada barra de la misma ventana).
    prev_in_window = np.r_[False, in_entry_window[:-1]]
    raw_entry = in_entry_window & (~prev_in_window)

    stop_level = df["low"].shift(1).rolling(stop_bars).min()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    bars_in_trade = 0
    current_stop = np.nan

    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy() if hasattr(raw_entry, "to_numpy") else np.asarray(raw_entry)
    stop_arr = stop_level.to_numpy()

    for i in range(n):
        if not position_open:
            if raw_entry_arr[i] and not np.isnan(stop_arr[i]):
                entries[i] = True
                position_open = True
                bars_in_trade = 0
                current_stop = stop_arr[i]
        else:
            bars_in_trade += 1
            hit_stop = low_arr[i] < current_stop
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                position_open = False
                bars_in_trade = 0
                current_stop = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits