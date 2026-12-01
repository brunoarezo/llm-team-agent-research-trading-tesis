import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_n": (5, 30, "int"),
    "tick_mult": (1.2, 3.5, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "atr_mult": (0.2, 1.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, look_n, tick_mult, close_pos, atr_mult, hold_max):
    eps = 1e-12
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rolling_low = low.rolling(look_n, min_periods=look_n).min()
    is_sweep_low = (low <= rolling_low + eps)

    vol_ma50 = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / (vol_ma50 + eps)
    tick_expansion = vol_ratio >= tick_mult

    bar_range = (high - low)
    close_position = (close - low) / (bar_range + eps)

    close_ma = close.rolling(look_n, min_periods=look_n).mean()
    below_ma = close < close_ma

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_low"] = rolling_low
    out["is_sweep_low"] = is_sweep_low.astype(float)
    out["vol_ma50"] = vol_ma50
    out["vol_ratio"] = vol_ratio
    out["tick_expansion"] = tick_expansion.astype(float)
    out["close_position"] = close_position
    out["close_ma"] = close_ma
    out["below_ma"] = below_ma.astype(float)
    out["atr14"] = atr14
    return out


def generate_signals(df, look_n, tick_mult, close_pos, atr_mult, hold_max):
    ind = indicators(df, look_n, tick_mult, close_pos, atr_mult, hold_max)

    setup = (
        (ind["is_sweep_low"] > 0)
        & (ind["vol_ratio"] >= tick_mult)
        & (ind["close_position"] >= close_pos)
        & (ind["below_ma"] > 0)
    )
    setup = setup.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    setup_arr = setup.to_numpy()

    in_position = False
    entry_bar_idx = -1
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if close[i] > entry_high:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_bar_idx = -1
                entry_high = np.nan
                stop_level = np.nan
                bars_held = 0
            continue

        if i > 0 and setup_arr[i - 1] and not np.isnan(atr[i - 1]):
            entries[i] = True
            in_position = True
            entry_bar_idx = i - 1
            entry_high = high[i - 1]
            stop_level = low[i - 1] - atr_mult * atr[i - 1]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s