import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 60, "int"),
    "comp_pct": (0.10, 0.50, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, comp_n, comp_pct, vol_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_n = high.rolling(comp_n).max() - low.rolling(comp_n).min()
    range_threshold = range_n.rolling(300, min_periods=comp_n).quantile(comp_pct)

    breakout_level = high.shift(1).rolling(comp_n).max()
    exit_level = low.shift(1).rolling(exit_n).min()

    vol_ma = volume.rolling(50).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["range_n"] = range_n
    out["range_threshold"] = range_threshold
    out["breakout_level"] = breakout_level
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["exit_level"] = exit_level
    return out


def generate_signals(df, comp_n, comp_pct, vol_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_n = high.rolling(comp_n).max() - low.rolling(comp_n).min()
    range_threshold = range_n.rolling(300, min_periods=comp_n).quantile(comp_pct)

    range_prev = range_n.shift(1)
    threshold_prev = range_threshold.shift(1)
    compression = range_prev < threshold_prev

    breakout_level = high.shift(1).rolling(comp_n).max()
    long_breakout = close > breakout_level

    vol_ma = volume.rolling(50).mean()
    vol_confirm = volume > (vol_mult * vol_ma.shift(1))

    raw_signal = compression & long_breakout & vol_confirm
    raw_signal = raw_signal.fillna(False).astype(bool)

    entry_at_open = raw_signal.shift(1).fillna(False).astype(bool)

    exit_level = low.shift(1).rolling(exit_n).min()
    exit_donchian = (close < exit_level).fillna(False).astype(bool)

    entry_arr = entry_at_open.to_numpy()
    exit_arr = exit_donchian.to_numpy()
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_arr[i] or bars_since_entry >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_since_entry = 0

        if (not in_position) and entry_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)

    return entries, exits