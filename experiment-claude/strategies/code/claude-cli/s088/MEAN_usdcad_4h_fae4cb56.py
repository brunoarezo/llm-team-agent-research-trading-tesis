import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k_dev": (1.0, 3.0, "float"),
    "n_down": (2, 6, "int"),
    "atr_mult": (0.6, 1.5, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, n_ma, k_dev, n_down, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma).mean()
    ret = close.pct_change()
    dev = ret.rolling(n_ma).std()
    lower_band = ma - k_dev * dev * close

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_n = tr.rolling(n_ma).mean()
    atr_5 = tr.rolling(5).mean()

    down_bar = (close < prev_close).astype(int)
    consecutive_down = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumsum()
    consecutive_down = consecutive_down.where(down_bar == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dev"] = dev
    out["lower_band"] = lower_band
    out["atr_5"] = atr_5
    out["atr_n"] = atr_n
    out["consecutive_down"] = consecutive_down
    out["n_down_threshold"] = n_down
    out["atr_ratio"] = atr_5 / atr_n
    return out


def generate_signals(df, n_ma, k_dev, n_down, atr_mult, hold_max):
    ind = indicators(df, n_ma, k_dev, n_down, atr_mult, hold_max)
    close = df["close"]

    ma_prev = ind["ma"].shift(1)
    lower_band_prev = ind["lower_band"].shift(1)
    atr_ratio_prev = ind["atr_ratio"].shift(1)
    consecutive_down_prev = ind["consecutive_down"].shift(1)
    close_prev = close.shift(1)

    cond_below_band = close_prev < lower_band_prev
    cond_down_streak = consecutive_down_prev >= n_down
    cond_contracted_range = atr_ratio_prev < atr_mult

    entries = cond_below_band & cond_down_streak & cond_contracted_range
    entries = entries.fillna(False)

    exit_ma = close_prev > ma_prev
    exit_ma = exit_ma.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_ma_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits