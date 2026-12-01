import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 50, "int"),
    "slow_ma": (60, 200, "int"),
    "donchian_window": (20, 60, "int"),
    "hold_bars": (30, 180, "int"),
}


def indicators(df, fast_ma, slow_ma, donchian_window, hold_bars):
    close = df["close"]

    fast_ma_line = close.rolling(fast_ma).mean()
    slow_ma_line = close.rolling(slow_ma).mean()

    cum_return_slow = close / close.shift(slow_ma) - 1.0

    donchian_low = df["low"].rolling(donchian_window).min()
    donchian_high = df["high"].rolling(donchian_window).max()
    donchian_range = donchian_high - donchian_low
    buffer_level = donchian_low + 0.25 * donchian_range

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma_line
    out["slow_ma"] = slow_ma_line
    out["cum_return_slow"] = cum_return_slow
    out["donchian_low"] = donchian_low
    out["donchian_high"] = donchian_high
    out["buffer_level"] = buffer_level
    out["ma_diff"] = fast_ma_line - slow_ma_line
    return out


def generate_signals(df, fast_ma, slow_ma, donchian_window, hold_bars):
    close = df["close"]
    ind = indicators(df, fast_ma, slow_ma, donchian_window, hold_bars)

    ma_bullish = ind["fast_ma"] > ind["slow_ma"]
    trend_positive = ind["cum_return_slow"] > 0
    above_buffer = close > ind["buffer_level"]

    entry_signal = ma_bullish & trend_positive & above_buffer
    entry_signal = entry_signal.fillna(False)

    ma_cross_down = (ind["fast_ma"] < ind["slow_ma"]).fillna(False)
    donchian_break = (close < ind["donchian_low"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_signal.values
    ma_cross_vals = ma_cross_down.values
    donchian_vals = donchian_break.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_now = ma_cross_vals[i] or donchian_vals[i] or (bars_in_position >= hold_bars)
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits