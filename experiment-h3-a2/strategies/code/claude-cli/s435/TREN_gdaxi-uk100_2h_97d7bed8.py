import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (15, 220, "int"),
    "confirm_bars": (1, 8, "int"),
    "exit_window": (5, 60, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df_a, df_b, mom_window, confirm_bars, exit_window, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a / close_b)
    spread_ma = spread.rolling(window=mom_window, min_periods=mom_window).mean()
    exit_ma = spread.rolling(window=exit_window, min_periods=exit_window).mean()

    above = spread > spread_ma
    below = spread < spread_ma

    above_confirmed = above.rolling(window=confirm_bars, min_periods=confirm_bars).sum() == confirm_bars
    below_confirmed = below.rolling(window=confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    df = pd.DataFrame(index=spread.index)
    df["spread"] = spread
    df["spread_ma"] = spread_ma
    df["exit_ma"] = exit_ma
    df["above_ma"] = above
    df["below_ma"] = below
    df["above_confirmed"] = above_confirmed
    df["below_confirmed"] = below_confirmed

    return df


def generate_signals(df_a, df_b, mom_window, confirm_bars, exit_window, max_hold):
    ind = indicators(df_a, df_b, mom_window, confirm_bars, exit_window, max_hold)

    spread = ind["spread"]
    exit_ma = ind["exit_ma"]
    above_confirmed = ind["above_confirmed"]
    below_confirmed = ind["below_confirmed"]

    n = len(spread)
    entries_long = pd.Series(False, index=spread.index)
    exits_long = pd.Series(False, index=spread.index)
    entries_short = pd.Series(False, index=spread.index)
    exits_short = pd.Series(False, index=spread.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    spread_vals = spread.values
    exit_ma_vals = exit_ma.values
    above_vals = above_confirmed.values
    below_vals = below_confirmed.values

    valid_start = max(mom_window, confirm_bars, exit_window)

    for i in range(n):
        if i < valid_start:
            continue

        s = spread_vals[i]
        em = exit_ma_vals[i]

        if position == 0:
            if bool(above_vals[i]):
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif bool(below_vals[i]):
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if not np.isnan(em) and s < em:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if not np.isnan(em) and s > em:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short