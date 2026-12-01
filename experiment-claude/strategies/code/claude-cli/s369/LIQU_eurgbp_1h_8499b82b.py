import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_in": (1.0, 2.5, "float"),
    "mult_r": (0.8, 2.0, "float"),
    "z_stop": (2.0, 4.5, "float"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, n, z_in, mult_r, z_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    m = close.rolling(n, min_periods=n).mean()
    s = close.rolling(n, min_periods=n).std()

    lower_band = m - z_in * s
    stop_band = m - z_stop * s

    rng = high - low
    rng_avg = rng.rolling(n, min_periods=n).mean()

    n_dir = 4
    down_bar = (close < open_).astype(float)
    down_count = down_bar.rolling(n_dir, min_periods=n_dir).sum()

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["range"] = rng
    out["range_avg"] = rng_avg
    out["down_count"] = down_count
    return out


def generate_signals(df, n, z_in, mult_r, z_stop, hold_max):
    close = df["close"]
    ind = indicators(df, n, z_in, mult_r, z_stop, hold_max)

    m = ind["m"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]
    rng = ind["range"]
    rng_avg = ind["range_avg"]
    down_count = ind["down_count"]

    min_dir = 3

    close_prev = close.shift(1)
    m_prev = m.shift(1)
    lower_band_prev = lower_band.shift(1)
    rng_prev = rng.shift(1)
    rng_avg_prev = rng_avg.shift(1)
    down_count_prev = down_count.shift(1)

    displaced = close_prev < lower_band_prev
    abrupt = down_count_prev >= min_dir
    big_range = rng_prev > mult_r * rng_avg_prev

    entries = displaced & abrupt & big_range
    entries = entries.fillna(False)

    reverted = close >= m
    stopped = close < stop_band

    reverted = reverted.fillna(False)
    stopped = stopped.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    reverted_arr = reverted.to_numpy()
    stopped_arr = stopped.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)
    entries_final = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                entry_idx = i
                entries_final[i] = True
        else:
            bars_held = i - entry_idx
            exit_now = reverted_arr[i] or stopped_arr[i] or (bars_held >= hold_max)
            if exit_now:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits