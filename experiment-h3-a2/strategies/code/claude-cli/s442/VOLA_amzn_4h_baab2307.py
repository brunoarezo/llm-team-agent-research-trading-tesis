import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_window": (5, 20, "int"),
    "long_window": (40, 140, "int"),
    "enter_ratio": (0.5, 1.1, "float"),
    "exit_ratio": (1.1, 2.2, "float"),
}


def indicators(df, short_window, long_window, enter_ratio, exit_ratio):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    var_short = log_ret.rolling(window=short_window, min_periods=short_window).var()
    var_long = log_ret.rolling(window=long_window, min_periods=long_window).var()

    ratio = var_short / var_long

    price_above_past = close > close.shift(short_window)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["var_short"] = var_short
    out["var_long"] = var_long
    out["ratio"] = ratio
    out["price_above_past"] = price_above_past.astype(float)

    return out


def generate_signals(df, short_window, long_window, enter_ratio, exit_ratio):
    ind = indicators(df, short_window, long_window, enter_ratio, exit_ratio)
    ratio = ind["ratio"]

    ratio_prev = ratio.shift(1)

    cross_down_enter = (ratio_prev >= enter_ratio) & (ratio < enter_ratio)
    cross_up_exit = (ratio_prev <= exit_ratio) & (ratio > exit_ratio)

    price_above_past = df["close"] > df["close"].shift(short_window)

    entries = cross_down_enter & price_above_past
    exits = cross_up_exit

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits