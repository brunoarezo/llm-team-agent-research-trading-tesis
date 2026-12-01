import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (40, 220, "int"),
    "pullback_window": (8, 40, "int"),
    "pullback_low_window": (2, 8, "int"),
    "max_hold": (5, 25, "int"),
}


def indicators(df, trend_window, pullback_window, pullback_low_window, max_hold):
    close = df["close"]

    trend_ma = close.rolling(trend_window).mean()
    trend_ma_past = trend_ma.shift(trend_window)
    trend_slope = trend_ma - trend_ma_past

    pullback_ma = close.rolling(pullback_window).mean()
    below_pullback_ma = close - pullback_ma

    recent_low = close.rolling(pullback_low_window).min()
    dist_to_recent_low = close - recent_low

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "trend_ma_past": trend_ma_past,
            "trend_slope": trend_slope,
            "pullback_ma": pullback_ma,
            "below_pullback_ma": below_pullback_ma,
            "recent_low": recent_low,
            "dist_to_recent_low": dist_to_recent_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_window, pullback_window, pullback_low_window, max_hold):
    close = df["close"]
    ind = indicators(df, trend_window, pullback_window, pullback_low_window, max_hold)

    positive_drift = ind["trend_slope"] > 0
    below_pullback_ma = close < ind["pullback_ma"]
    stopped_making_lows = close > ind["recent_low"]

    valid = ind["trend_ma"].notna() & ind["trend_ma_past"].notna() & ind["pullback_ma"].notna() & ind["recent_low"].notna()

    entries = positive_drift & below_pullback_ma & stopped_making_lows & valid
    entries = entries.fillna(False)

    back_above_pullback_ma = (close > ind["pullback_ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1

    entries_arr = entries.to_numpy()
    back_above_arr = back_above_pullback_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held = i - entry_idx
            if back_above_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits