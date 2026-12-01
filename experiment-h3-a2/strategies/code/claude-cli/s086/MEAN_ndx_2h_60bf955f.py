import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 30, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "trend_n": (50, 200, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, bb_n, bb_k, trend_n, hold_max):
    close = df["close"]

    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_lower = bb_mid - bb_k * bb_std
    bb_upper = bb_mid + bb_k * bb_std

    trend_ma = close.rolling(trend_n).mean()

    two_bar_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["trend_ma"] = trend_ma
    out["two_bar_down"] = two_bar_down.astype(float)
    out["below_lower_band"] = (close < bb_lower).astype(float)
    out["above_trend"] = (close > trend_ma).astype(float)

    return out


def generate_signals(df, bb_n, bb_k, trend_n, hold_max):
    close = df["close"]

    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_lower = bb_mid - bb_k * bb_std

    trend_ma = close.rolling(trend_n).mean()

    two_bar_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))
    below_lower_band = close < bb_lower
    above_trend = close > trend_ma

    entries = two_bar_down & below_lower_band & above_trend
    entries = entries.fillna(False)

    cross_back_above_mid = close > bb_mid
    cross_back_above_mid = cross_back_above_mid.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = cross_back_above_mid.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits