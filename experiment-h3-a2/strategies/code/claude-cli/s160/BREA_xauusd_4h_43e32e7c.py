import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ratio_tics": (1.0, 3.0, "float"),
    "lookback_tics": (10, 60, "int"),
    "salida_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, ratio_tics, lookback_tics, salida_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(salida_n).min()

    vol_avg = volume.shift(1).rolling(lookback_tics).mean()
    vol_ratio = volume / vol_avg

    breakout = close > donchian_high
    volume_confirmed = vol_ratio >= ratio_tics

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg_tics"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout"] = breakout.astype(float)
    out["volume_confirmed"] = volume_confirmed.astype(float)

    return out


def generate_signals(df, donchian_n, ratio_tics, lookback_tics, salida_n, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_n, ratio_tics, lookback_tics, salida_n, hold_max)

    entries = (ind["breakout"] > 0) & (ind["volume_confirmed"] > 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    donchian_low_exit = ind["donchian_low_exit"]

    in_position = False
    bars_held = 0

    close_vals = close.values
    exit_level_vals = donchian_low_exit.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            level = exit_level_vals[i]
            hit_stop = (not np.isnan(level)) and (close_vals[i] < level)
            hit_time = bars_held >= hold_max
            if hit_stop or hit_time:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
                # No permitir reabrir en la misma barra de salida
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits