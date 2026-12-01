import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, donchian_n, vol_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(donchian_n).max()
    prior_low = low.shift(1).rolling(donchian_n).min()
    exit_low = low.shift(1).rolling(exit_n).min()

    vol_avg_prior = volume.shift(1).rolling(donchian_n).mean()
    vol_ratio = volume / vol_avg_prior

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    breakout_level = close > prior_high
    volume_expansion = vol_ratio > vol_mult
    upper_third = close_position > 0.66

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["exit_low"] = exit_low
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["breakout_level"] = breakout_level
    out["volume_expansion"] = volume_expansion
    out["upper_third"] = upper_third
    return out


def generate_signals(df, donchian_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, exit_n, hold_max)

    entries = (
        ind["breakout_level"].fillna(False)
        & ind["volume_expansion"].fillna(False)
        & ind["upper_third"].fillna(False)
    )

    exit_signal = (df["close"] < ind["exit_low"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()

    exits_out = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits