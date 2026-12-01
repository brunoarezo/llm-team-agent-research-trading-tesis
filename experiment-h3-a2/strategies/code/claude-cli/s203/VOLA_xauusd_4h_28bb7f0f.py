import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "n_long": (50, 300, "int"),
    "act_thresh": (0.3, 0.9, "float"),
    "hold_min": (1, 10, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n, n_long, act_thresh, hold_min, hold_max):
    volume_mean = df["volume"].rolling(n, min_periods=n).mean()
    activity = df["volume"] / volume_mean

    bar_range = df["high"] - df["low"]
    range_mean = bar_range.rolling(n, min_periods=n).mean()

    close_mean_long = df["close"].rolling(n_long, min_periods=n_long).mean()

    out = pd.DataFrame(
        {
            "activity": activity,
            "volume_mean": volume_mean,
            "range": bar_range,
            "range_mean": range_mean,
            "close_mean_long": close_mean_long,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, n_long, act_thresh, hold_min, hold_max):
    ind = indicators(df, n, n_long, act_thresh, hold_min, hold_max)

    activity = ind["activity"]
    activity_prev = activity.shift(1)

    cond_contraction = (activity < act_thresh) & (activity_prev < act_thresh)
    cond_trend = df["close"] > ind["close_mean_long"]
    cond_range = ind["range"] < ind["range_mean"]

    entry_cond = (cond_contraction & cond_trend & cond_range).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_cond.to_numpy()
    activity_vals = activity.to_numpy()
    n_bars = len(df)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            act_i = activity_vals[i]
            act_ok = (not np.isnan(act_i)) and (act_i > 1.0)

            if (act_ok and bars_held >= hold_min) or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits