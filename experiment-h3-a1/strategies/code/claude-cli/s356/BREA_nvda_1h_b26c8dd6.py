import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (15, 60, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "n_exit": (5, 25, "int"),
    "hold_max": (15, 70, "int"),
    "close_pos": (0.5, 0.85, "float"),
}


def indicators(df, n_break, vol_mult, n_exit, hold_max, close_pos):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high_max = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    vol_sma = volume.rolling(window=100, min_periods=100).mean()
    vol_ratio = volume / vol_sma

    bar_range = (high - low).replace(0, np.nan)
    close_rel = (close - low) / bar_range

    prior_low_min = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["close_rel"] = close_rel
    out["prior_low_min"] = prior_low_min

    return out


def generate_signals(df, n_break, vol_mult, n_exit, hold_max, close_pos):
    ind = indicators(df, n_break, vol_mult, n_exit, hold_max, close_pos)
    close = df["close"]

    breakout = close > ind["prior_high_max"]
    vol_confirm = ind["vol_ratio"] > vol_mult
    strong_close = ind["close_rel"] > close_pos

    entries = (breakout & vol_confirm & strong_close).fillna(False)

    donchian_exit = close < ind["prior_low_min"]
    donchian_exit = donchian_exit.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    donchian_exit_arr = donchian_exit.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if donchian_exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits