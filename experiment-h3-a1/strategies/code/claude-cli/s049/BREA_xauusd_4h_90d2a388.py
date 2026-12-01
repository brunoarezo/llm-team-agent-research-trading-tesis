import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_salida": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.rolling(n_entrada).max().shift(1)
    donchian_low_exit = low.rolling(n_salida).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["stop_distance"] = atr * stop_atr

    return out


def generate_signals(df, n_entrada, n_salida, atr_n, stop_atr):
    close = df["close"]

    ind = indicators(df, n_entrada, n_salida, atr_n, stop_atr)
    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    stop_distance = ind["stop_distance"]

    entries = (close > donchian_high_entry) & donchian_high_entry.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    close_vals = close.values
    entries_vals = entries.values
    donchian_low_vals = donchian_low_exit.values
    stop_dist_vals = stop_distance.values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]

        if in_position:
            if c > running_max:
                running_max = c

            channel_exit = (
                not np.isnan(donchian_low_vals[i]) and c < donchian_low_vals[i]
            )
            stop_exit = (
                not np.isnan(stop_dist_vals[i])
                and c < (running_max - stop_dist_vals[i])
            )

            if channel_exit or stop_exit:
                exits_vals[i] = True
                in_position = False
                running_max = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                running_max = c

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits