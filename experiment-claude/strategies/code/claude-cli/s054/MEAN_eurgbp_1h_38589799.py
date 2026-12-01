import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "entry_z": (1.5, 3.0, "float"),
    "exit_z": (-0.5, 0.5, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "max_bars": (10, 48, "int"),
}


def indicators(df, n, entry_z, exit_z, stop_z, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std()
    std_safe = std.replace(0.0, np.nan)
    z = (close - sma) / std_safe

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    prev_true_range = true_range.shift(1)

    hour = pd.Series(df.index.hour, index=df.index)

    entry_threshold = pd.Series(-entry_z, index=df.index)
    exit_threshold = pd.Series(exit_z, index=df.index)
    stop_threshold = pd.Series(-stop_z, index=df.index)
    max_bars_hold = pd.Series(float(max_bars), index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "z": z,
            "true_range": true_range,
            "prev_true_range": prev_true_range,
            "hour": hour,
            "entry_threshold": entry_threshold,
            "exit_threshold": exit_threshold,
            "stop_threshold": stop_threshold,
            "max_bars_hold": max_bars_hold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, entry_z, exit_z, stop_z, max_bars):
    ind = indicators(df, n, entry_z, exit_z, stop_z, max_bars)
    z = ind["z"]
    prev_z = z.shift(1)
    tr = ind["true_range"]
    prev_tr = ind["prev_true_range"]
    hour = ind["hour"]

    cross_up_from_oversold = (prev_z <= -entry_z) & (z > -entry_z)
    vol_exhausted = tr < prev_tr
    london_session = (hour >= 7) & (hour <= 16)

    raw_entries = cross_up_from_oversold & vol_exhausted & london_session
    raw_entries = raw_entries.fillna(False)

    exit_cond = (z >= exit_z) | (z < -stop_z)
    exit_cond = exit_cond.fillna(False)

    n_bars = len(df)
    entry_arr = raw_entries.to_numpy()
    exit_cond_arr = exit_cond.to_numpy()
    entries_out = np.zeros(n_bars, dtype=bool)
    exits_out = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= max_bars:
                exits_out[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and entry_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits