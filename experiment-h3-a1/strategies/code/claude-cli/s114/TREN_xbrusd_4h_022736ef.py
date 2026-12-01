import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "slow_ma": (30, 120, "int"),
    "slope_lag": (5, 30, "int"),
    "exit_n": (10, 50, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, donchian_n, slow_ma, slope_lag, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()
    slow_ma_series = close.rolling(slow_ma).mean()
    slow_ma_lag = slow_ma_series.shift(slope_lag)
    slope = slow_ma_series - slow_ma_lag

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["slow_ma"] = slow_ma_series
    out["slow_ma_lag"] = slow_ma_lag
    out["slope"] = slope
    return out


def generate_signals(df, donchian_n, slow_ma, slope_lag, exit_n, hold_max):
    ind = indicators(df, donchian_n, slow_ma, slope_lag, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    positive_slope = ind["slope"] > 0

    raw_entries = breakout & positive_slope
    raw_exit_signal = close < ind["donchian_low_exit"]

    valid = ~(
        ind["donchian_high"].isna()
        | ind["slow_ma"].isna()
        | ind["slow_ma_lag"].isna()
    )
    raw_entries = raw_entries & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = raw_entries.to_numpy()
    exit_signal_arr = raw_exit_signal.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits