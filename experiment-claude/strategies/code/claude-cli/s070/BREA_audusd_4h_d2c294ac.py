import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ch": (25, 90, "int"),
    "n_trend": (30, 150, "int"),
    "n_exit": (10, 50, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_ch, n_trend, n_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    upper_channel = high.shift(1).rolling(window=n_ch, min_periods=n_ch).max()
    lower_exit = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()
    trend_sma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_exit"] = lower_exit
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, n_ch, n_trend, n_exit, hold_max):
    ind = indicators(df, n_ch, n_trend, n_exit, hold_max)

    close = df["close"]
    upper_channel = ind["upper_channel"]
    lower_exit = ind["lower_exit"]
    trend_sma = ind["trend_sma"]

    valid = upper_channel.notna() & trend_sma.notna() & lower_exit.notna()

    entries = (close > upper_channel) & (close > trend_sma) & valid
    exit_signal = (close < lower_exit) & lower_exit.notna()

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits