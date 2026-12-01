import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_window": (10, 30, "int"),
    "squeeze_ratio": (0.5, 0.95, "float"),
    "ref_window": (60, 150, "int"),
    "exit_window": (5, 12, "int"),
    "max_hold": (12, 40, "int"),
}


def indicators(df, squeeze_window, squeeze_ratio, ref_window, exit_window, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_short = tr.rolling(squeeze_window).mean()
    atr_ref = tr.rolling(ref_window).mean()

    squeeze_threshold = squeeze_ratio * atr_ref
    is_squeezed = atr_short < squeeze_threshold

    breakout_level = high.shift(1).rolling(squeeze_window).max()
    exit_level = low.shift(1).rolling(exit_window).min()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_ref"] = atr_ref
    out["squeeze_threshold"] = squeeze_threshold
    out["is_squeezed"] = is_squeezed.astype(float)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    return out


def generate_signals(df, squeeze_window, squeeze_ratio, ref_window, exit_window, max_hold):
    ind = indicators(df, squeeze_window, squeeze_ratio, ref_window, exit_window, max_hold)
    close = df["close"]

    entries = (ind["is_squeezed"] > 0) & (close > ind["breakout_level"])
    entries = entries.fillna(False)

    exit_channel = close < ind["exit_level"]
    exit_channel = exit_channel.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_channel_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits