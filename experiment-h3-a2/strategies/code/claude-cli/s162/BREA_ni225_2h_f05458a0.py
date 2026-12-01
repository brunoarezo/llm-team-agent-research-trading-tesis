import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_win": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_mult, vol_win, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(donchian_n).max()
    prior_low_exit = low.shift(1).rolling(exit_n).min()
    vol_avg = volume.shift(1).rolling(vol_win).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    breakout_strength = close - prior_high

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low_exit"] = prior_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["breakout_strength"] = breakout_strength
    return out


def generate_signals(df, donchian_n, vol_mult, vol_win, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, vol_win, exit_n, hold_max)
    close = df["close"]

    cond_breakout = close > ind["prior_high"]
    cond_volume = ind["vol_ratio"] > vol_mult
    cond_position = ind["close_pos_in_range"] > (2.0 / 3.0)

    raw_entries = cond_breakout & cond_volume & cond_position
    raw_entries = raw_entries.fillna(False)

    exit_trailing = close < ind["prior_low_exit"]
    exit_trailing = exit_trailing.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    raw_entries_arr = raw_entries.to_numpy()
    exit_trailing_arr = exit_trailing.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_trailing_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits