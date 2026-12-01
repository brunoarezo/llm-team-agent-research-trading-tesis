import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_len": (8, 60, "int"),
    "vol_len": (24, 200, "int"),
    "z_entry": (1.5, 4.0, "float"),
    "hold_max": (8, 60, "int"),
    "stop_mult": (1.5, 5.0, "float"),
}


def indicators(df, drop_len, vol_len, z_entry, hold_max, stop_mult):
    close = df["close"]
    volume = df["volume"]

    ret = np.log(close / close.shift(1))
    sigma = ret.rolling(vol_len).std()

    roll_max = close.rolling(drop_len).max()
    drop = np.log(close / roll_max)

    threshold = -z_entry * sigma * np.sqrt(drop_len)

    sma_drop = close.rolling(drop_len).mean()

    vol_median = volume.rolling(vol_len).median()

    stop_level = -stop_mult * sigma * np.sqrt(drop_len)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["drop"] = drop
    out["threshold"] = threshold
    out["sma_drop"] = sma_drop
    out["vol_median"] = vol_median
    out["stop_level"] = stop_level
    return out


def generate_signals(df, drop_len, vol_len, z_entry, hold_max, stop_mult):
    close = df["close"]
    volume = df["volume"]
    ind = indicators(df, drop_len, vol_len, z_entry, hold_max, stop_mult)

    entries = (ind["drop"] < ind["threshold"]) & (volume > ind["vol_median"])
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.to_numpy()
    sma_vals = ind["sma_drop"].to_numpy()
    stop_vals = ind["stop_level"].to_numpy()
    entries_vals = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (
                not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]
            )
            log_move = np.log(close_vals[i] / entry_price)
            stopped = (
                not np.isnan(stop_vals[i]) and log_move < stop_vals[i]
            )
            timed_out = bars_held >= hold_max

            if recovered or stopped or timed_out:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    entries = entries & ~entries.shift(1).fillna(False).infer_objects(copy=False).astype(bool)

    return entries, exits