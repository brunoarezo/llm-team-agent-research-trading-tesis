import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (1.2, 2.6, "float"),
    "R": (20, 80, "int"),
    "upper_frac": (0.55, 0.85, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, K, R, upper_frac, hold_bars):
    rng = df["high"] - df["low"]
    avg_range = rng.rolling(window=R, min_periods=R).mean()
    range_ratio = rng / avg_range

    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    avg_volume = df["volume"].rolling(window=R, min_periods=R).mean()
    volume_ratio = df["volume"] / avg_volume

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, K, R, upper_frac, hold_bars):
    ind = indicators(df, K, R, upper_frac, hold_bars)

    range_expansion = ind["range_ratio"] > K
    close_upper_third = ind["close_pos"] > upper_frac
    volume_confirm = ind["volume_ratio"] > 1.0

    entries = range_expansion & close_upper_third & volume_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_indices = np.flatnonzero(entries.to_numpy())
    signal_low = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    in_position = False
    position_end = -1
    stop_level = np.nan

    exit_arr = np.zeros(n, dtype=bool)
    entry_set = set(entry_indices.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                position_end = i + hold_bars
                stop_level = signal_low[i]
        else:
            hit_time = i >= position_end
            hit_stop = close_arr[i] < stop_level
            if hit_time or hit_stop:
                exit_arr[i] = True
                in_position = False
                stop_level = np.nan
                position_end = -1

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits