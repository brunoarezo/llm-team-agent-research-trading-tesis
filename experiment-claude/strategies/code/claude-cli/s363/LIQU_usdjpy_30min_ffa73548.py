import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 80, "int"),
    "range_mult": (1.1, 2.5, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "close_pos_thresh": (0.05, 0.3, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, lookback, range_mult, vol_mult, close_pos_thresh, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = (high - low).replace(0, np.nan)

    close_pos = (close - low) / bar_range

    median_range = bar_range.rolling(lookback, min_periods=lookback).median()
    range_ratio = bar_range / median_range

    mean_volume = volume.rolling(lookback, min_periods=lookback).mean()
    volume_ratio = volume / mean_volume

    sma_exit = close.rolling(10, min_periods=10).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["mean_volume"] = mean_volume
    out["volume_ratio"] = volume_ratio
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, lookback, range_mult, vol_mult, close_pos_thresh, hold_max):
    ind = indicators(df, lookback, range_mult, vol_mult, close_pos_thresh, hold_max)
    close = df["close"]

    setup = (
        (ind["close_pos"] <= close_pos_thresh)
        & (ind["range_ratio"] >= range_mult)
        & (ind["volume_ratio"] >= vol_mult)
    )

    # La entrada se dispara en la apertura de la barra siguiente a la que
    # cumplió la condición, es decir, usamos la señal de la barra previa
    # (shift(1)) para decidir la entrada en la barra actual.
    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1

    sma_exit = ind["sma_exit"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            sma_val = sma_exit[i]
            cond_sma = (not np.isnan(sma_val)) and (close_vals[i] >= sma_val)
            cond_time = bars_held >= hold_max
            if cond_sma or cond_time:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits