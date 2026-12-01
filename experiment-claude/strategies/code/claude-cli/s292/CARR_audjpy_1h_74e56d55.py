import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 300, "int"),
    "slope_n": (10, 60, "int"),
    "ma_short": (5, 40, "int"),
    "exit_band": (0.001, 0.02, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df, ma_long, slope_n, ma_short, exit_band, hold_max):
    close = df["close"]

    ma_long_series = close.rolling(ma_long).mean()
    ma_short_series = close.rolling(ma_short).mean()
    ma_long_slope = ma_long_series - ma_long_series.shift(slope_n)

    upper_exit_band = ma_short_series * (1.0 + exit_band)

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long_series
    out["ma_short"] = ma_short_series
    out["ma_long_slope"] = ma_long_slope
    out["upper_exit_band"] = upper_exit_band
    return out


def generate_signals(df, ma_long, slope_n, ma_short, exit_band, hold_max):
    close = df["close"]
    ind = indicators(df, ma_long, slope_n, ma_short, exit_band, hold_max)

    ma_long_series = ind["ma_long"]
    ma_short_series = ind["ma_short"]
    slope = ind["ma_long_slope"]
    upper_exit_band = ind["upper_exit_band"]

    uptrend_regime = (close > ma_long_series) & (slope > 0)
    pullback = close < ma_short_series
    recovering = close > close.shift(1)

    raw_entry = uptrend_regime & pullback & recovering
    raw_entry = raw_entry.fillna(False)

    take_profit = close > upper_exit_band
    regime_break = close < ma_long_series

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    entry_vals = raw_entry.values
    tp_vals = take_profit.fillna(False).values
    rb_vals = regime_break.fillna(False).values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = tp_vals[i] or rb_vals[i] or (bars_in_trade >= hold_max)
            if exit_signal:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits