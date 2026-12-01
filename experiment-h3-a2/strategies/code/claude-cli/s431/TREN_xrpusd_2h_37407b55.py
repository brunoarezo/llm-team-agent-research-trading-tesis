import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (10, 80, "int"),
    "up_thresh": (0.5, 0.75, "float"),
    "exit_thresh": (0.35, 0.55, "float"),
    "max_hold": (6, 80, "int"),
}


def indicators(df, n_bars, up_thresh, exit_thresh, max_hold):
    close = df["close"]
    up_move = (close.diff() > 0).astype(float)
    up_frac = up_move.rolling(window=n_bars, min_periods=n_bars).mean()
    close_n_ago = close.shift(n_bars)

    out = pd.DataFrame(index=df.index)
    out["up_frac"] = up_frac
    out["close_n_ago"] = close_n_ago
    out["trend_confirm"] = close > close_n_ago
    return out


def generate_signals(df, n_bars, up_thresh, exit_thresh, max_hold):
    ind = indicators(df, n_bars, up_thresh, exit_thresh, max_hold)
    up_frac = ind["up_frac"]
    trend_confirm = ind["trend_confirm"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    up_frac_vals = up_frac.values
    trend_confirm_vals = trend_confirm.values

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(up_frac_vals[i])
                and up_frac_vals[i] >= up_thresh
                and trend_confirm_vals[i]
            ):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            cond_exit_persist = (
                not np.isnan(up_frac_vals[i]) and up_frac_vals[i] < exit_thresh
            )
            cond_exit_hold = bars_held >= max_hold
            if cond_exit_persist or cond_exit_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits