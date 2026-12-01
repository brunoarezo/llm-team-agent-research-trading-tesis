import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_window": (10, 60, "int"),
    "vol_window": (5, 40, "int"),
    "vol_pct": (0.4, 0.9, "float"),
    "vol_ref": (50, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_window, vol_window, vol_pct, vol_ref, hold_max):
    close = df["close"]

    prior_high = close.shift(1).rolling(donchian_window).max()
    prior_low = close.shift(1).rolling(donchian_window).min()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_window).std()

    vol_threshold = realized_vol.rolling(vol_ref, min_periods=vol_window).quantile(vol_pct)

    exit_window = max(int(round(donchian_window / 2)), 2)
    exit_ma = close.rolling(exit_window).mean()
    exit_low = close.shift(1).rolling(exit_window).min()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["exit_ma"] = exit_ma
    out["exit_low"] = exit_low
    return out


def generate_signals(df, donchian_window, vol_window, vol_pct, vol_ref, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_window, vol_window, vol_pct, vol_ref, hold_max)

    breakout = close > ind["prior_high"]
    vol_expansion = ind["realized_vol"] > ind["vol_threshold"]

    entries = (breakout & vol_expansion).fillna(False)

    exit_ma_cond = close < ind["exit_ma"]
    exit_low_cond = close < ind["exit_low"]
    exit_signal = (exit_ma_cond | exit_low_cond).fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits