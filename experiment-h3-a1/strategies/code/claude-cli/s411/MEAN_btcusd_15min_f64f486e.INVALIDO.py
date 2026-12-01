import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_barras": (3, 12, "int"),
    "z_min": (1.0, 2.2, "float"),
    "hold_bars": (16, 96, "int"),
    "stop_z": (1.0, 2.0, "float"),
}


def indicators(df, n_barras, z_min, hold_bars, stop_z):
    close = df["close"]

    ret_1 = close / close.shift(1) - 1
    vol_ref = ret_1.rolling(96, min_periods=96).std()

    ret_n = close / close.shift(n_barras) - 1
    drop_threshold = -z_min * vol_ref * np.sqrt(n_barras)

    is_weekend = df.index.dayofweek >= 5

    low_n = df["low"].rolling(n_barras, min_periods=n_barras).min()
    stop_level = low_n - stop_z * vol_ref * np.sqrt(n_barras)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_ref"] = vol_ref
    out["drop_threshold"] = drop_threshold
    out["is_weekend"] = is_weekend
    out["low_n"] = low_n
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_barras, z_min, hold_bars, stop_z):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_barras, z_min, hold_bars, stop_z)
    ret_n = ind["ret_n"]
    drop_threshold = ind["drop_threshold"]
    is_weekend = ind["is_weekend"]
    stop_level = ind["stop_level"]

    valid = ret_n.notna() & drop_threshold.notna()
    raw_entry = valid & is_weekend & (ret_n <= drop_threshold)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    stop_vals = stop_level.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_pos = 0
    entry_stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            time_exit = bars_in_pos >= hold_bars
            stop_hit = (not np.isnan(entry_stop_level)) and (close_vals[i] < entry_stop_level)
            if time_exit or stop_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_stop_level = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_stop_level = stop_vals[i]

    return entries, exits