import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_in": (10, 80, "int"),
    "n_out": (4, 72, "int"),
    "hold_cap": (10, 60, "int"),
}


def indicators(df, n_in, n_out, hold_cap):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo rodante: max de los n_in highs previos ya cerrados (excluye la barra actual)
    roof = high.shift(1).rolling(window=n_in, min_periods=n_in).max()

    # Suelo rodante: min de los n_out lows previos ya cerrados (excluye la barra actual)
    floor = low.shift(1).rolling(window=n_out, min_periods=n_out).min()

    out = pd.DataFrame(index=df.index)
    out["roof"] = roof
    out["floor"] = floor
    out["close"] = close
    out["dist_to_roof"] = close - roof
    out["dist_to_floor"] = close - floor
    return out


def generate_signals(df, n_in, n_out, hold_cap):
    ind = indicators(df, n_in, n_out, hold_cap)
    close = df["close"]
    hour = df.index.hour

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Restriccion dura de construccion: n_out debe ser estrictamente menor que n_in
    if n_out >= n_in:
        return entries, exits

    roof = ind["roof"].to_numpy()
    floor = ind["floor"].to_numpy()
    close_arr = close.to_numpy()
    hour_arr = np.asarray(hour)

    position_open = False
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if position_open:
            bars_held += 1
            cond_floor = (not np.isnan(floor[t])) and (close_arr[t] < floor[t])
            cond_cap = bars_held >= hold_cap
            if cond_floor or cond_cap:
                exits_arr[t] = True
                position_open = False
                bars_held = 0
        else:
            if np.isnan(roof[t]):
                continue
            if hour_arr[t] == 0:
                continue
            if close_arr[t] > roof[t]:
                entries_arr[t] = True
                position_open = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits