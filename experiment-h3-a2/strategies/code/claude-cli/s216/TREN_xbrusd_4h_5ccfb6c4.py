import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "mom_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, mom_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()
    cum_return = close.pct_change(mom_n)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["cum_return"] = cum_return
    out["close"] = close
    return out


def generate_signals(df, donchian_n, mom_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()
    cum_return = close.pct_change(mom_n)

    breakout = close > donchian_high
    momentum_ok = cum_return > 0

    raw_entry = (breakout & momentum_ok).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_exit_vals = donchian_low_exit.values
    entry_ok_vals = raw_entry.values

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_by_channel = (
                not np.isnan(low_exit_vals[i]) and close_vals[i] < low_exit_vals[i]
            )
            exit_by_time = bars_since_entry >= hold_max
            if exit_by_channel or exit_by_time:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_ok_vals[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits