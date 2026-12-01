import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "ma_exit": (3, 20, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, ma_n, k_entry, ma_exit, max_hold):
    close = df["close"]

    ma_entry_line = close.rolling(ma_n).mean()
    std_entry_line = close.rolling(ma_n).std()
    lower_band = ma_entry_line - k_entry * std_entry_line
    ma_exit_line = close.rolling(ma_exit).mean()
    bar_return = close.pct_change()

    out = pd.DataFrame(
        {
            "ma_entry": ma_entry_line,
            "std_entry": std_entry_line,
            "lower_band": lower_band,
            "ma_exit": ma_exit_line,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_entry, ma_exit, max_hold):
    close = df["close"]
    ind = indicators(df, ma_n, k_entry, ma_exit, max_hold)

    raw_entry_cond = (close < ind["lower_band"]) & (ind["bar_return"] < 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_exit_vals = ind["ma_exit"].values
    raw_entry_vals = raw_entry_cond.fillna(False).values

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            ma_exit_val = ma_exit_vals[i]
            cross_exit = (not np.isnan(ma_exit_val)) and (close_vals[i] > ma_exit_val)
            time_exit = bars_held >= max_hold
            if cross_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits