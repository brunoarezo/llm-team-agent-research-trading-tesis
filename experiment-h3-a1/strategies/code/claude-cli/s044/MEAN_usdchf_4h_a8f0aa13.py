import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "tol": (0.005, 0.05, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_ma, k_entry, k_stop, tol, hold_max):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    std = close.rolling(window=n_ma, min_periods=n_ma).std()

    n_long = n_ma * 3
    ma_long = close.rolling(window=n_long, min_periods=n_long).mean()
    ma_long_ref = ma_long.shift(n_ma)

    lower_entry = ma - k_entry * std
    lower_stop = ma - k_stop * std

    zscore = (close - ma) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["ma_long"] = ma_long
    out["ma_long_ref"] = ma_long_ref
    out["lower_entry"] = lower_entry
    out["lower_stop"] = lower_stop
    out["zscore"] = zscore
    return out


def generate_signals(df, n_ma, k_entry, k_stop, tol, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_entry, k_stop, tol, hold_max)

    ma = ind["ma"]
    ma_long = ind["ma_long"]
    ma_long_ref = ind["ma_long_ref"]
    lower_entry = ind["lower_entry"]
    lower_stop = ind["lower_stop"]

    valid = ma.notna() & ma_long.notna() & ma_long_ref.notna()

    not_bearish = ma_long >= ma_long_ref * (1.0 - tol)
    oversold = close < lower_entry

    entries = valid & not_bearish & oversold
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    lower_stop_vals = lower_stop.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            m = ma_vals[i]
            ls = lower_stop_vals[i]

            exit_now = False
            if not np.isnan(m) and c >= m:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True
            elif not np.isnan(ls) and c < ls:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0

    return entries, exits