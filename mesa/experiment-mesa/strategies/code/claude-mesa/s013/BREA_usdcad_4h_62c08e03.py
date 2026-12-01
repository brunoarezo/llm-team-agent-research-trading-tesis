import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_in": (20, 60, "int"),
    "hold": (2, 10, "int"),
}

_ALLOWED_ENTRY_HOURS = {4, 8, 12}
_FORBIDDEN_EXIT_HOUR = 0


def indicators(df, w_in, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Maximo de high sobre las w_in barras previas ya cerradas (excluye la barra actual)
    prior_high_max = high.shift(1).rolling(window=w_in, min_periods=w_in).max()

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["close"] = close
    out["low"] = low
    out["hour"] = hour
    out["breakout_margin"] = close - prior_high_max
    return out


def generate_signals(df, w_in, hold):
    ind = indicators(df, w_in, hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour = ind["hour"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    prior_high_max = ind["prior_high_max"].to_numpy()

    entry_allowed_hour = np.isin(hour, list(_ALLOWED_ENTRY_HOURS))
    breakout = close > prior_high_max
    valid_setup = breakout & entry_allowed_hour & ~np.isnan(prior_high_max)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_hit = low[t] < entry_low
            time_exit = bars_held >= hold
            should_exit = stop_hit or time_exit

            if should_exit:
                if hour[t] == _FORBIDDEN_EXIT_HOUR:
                    # diferir la salida: no se opera en esta barra, se intenta en la siguiente
                    pass
                else:
                    exits_arr[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_low = np.nan
                    continue

        if not in_position:
            if valid_setup[t]:
                entries_arr[t] = True
                in_position = True
                entry_idx = t
                entry_low = low[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits