import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "entry_weekday": (2, 3, "int"),
    "return_threshold": (-0.02, 0.02, "float"),
    "holding_bars": (2, 48, "int"),
    "session_lookback": (8, 48, "int"),
}


def indicators(df, entry_hour, entry_weekday, return_threshold, holding_bars, session_lookback):
    close = df["close"]

    # Retorno de la sesion previa ya cerrada: se usa solo close.shift(1)
    # (ultimo cierre disponible) contra un cierre anterior en session_lookback
    # barras, evitando cualquier dato de la barra actual o futuras.
    prev_close = close.shift(1)
    session_ago_close = close.shift(1 + session_lookback)
    session_return = prev_close / session_ago_close - 1.0

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    is_entry_window = (hour == entry_hour) & (weekday == entry_weekday)
    return_below_threshold = session_return < return_threshold

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["hour"] = hour
    out["weekday"] = weekday
    out["is_entry_window"] = is_entry_window
    out["return_below_threshold"] = return_below_threshold
    return out


def generate_signals(df, entry_hour, entry_weekday, return_threshold, holding_bars, session_lookback):
    ind = indicators(df, entry_hour, entry_weekday, return_threshold, holding_bars, session_lookback)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    entry_window = ind["is_entry_window"].to_numpy()
    below_thresh = ind["return_below_threshold"].fillna(False).to_numpy()

    valid_entry = entry_window & below_thresh

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = (close[i] < entry_low) or (bars_held >= holding_bars)
            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
            continue

        if valid_entry[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_low = low[i]

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits