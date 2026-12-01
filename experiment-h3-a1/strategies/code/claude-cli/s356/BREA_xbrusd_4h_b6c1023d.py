import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "exit_ma": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_break, vol_mult, close_pos, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high = high.rolling(n_break).max().shift(1)

    vol_avg = volume.rolling(n_break).mean().shift(1)
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_in_range = (close - low) / bar_range

    exit_sma = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["vol_ratio"] = vol_ratio
    out["close_in_range"] = close_in_range
    out["exit_sma"] = exit_sma
    return out


def generate_signals(df, n_break, vol_mult, close_pos, exit_ma, hold_max):
    ind = indicators(df, n_break, vol_mult, close_pos, exit_ma, hold_max)
    close = df["close"]

    breakout = close > ind["prior_high"]
    vol_confirm = ind["vol_ratio"] > vol_mult
    strong_close = ind["close_in_range"] > close_pos

    entries = (breakout & vol_confirm & strong_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    exit_sma_vals = ind["exit_sma"].values
    break_level_vals = ind["prior_high"].values
    entries_vals = entries.values

    in_position = False
    bars_in_pos = 0
    break_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cond_ma = (not np.isnan(exit_sma_vals[i])) and close_vals[i] < exit_sma_vals[i]
            cond_hold = bars_in_pos >= hold_max
            cond_fail = (not np.isnan(break_level)) and close_vals[i] < break_level

            if cond_ma or cond_hold or cond_fail:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                break_level = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_in_pos = 0
            break_level = break_level_vals[i]

    return entries, exits