import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 50, "int"),
    "bb_k": (1.0, 3.5, "float"),
    "trend_ma": (100, 300, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, bb_n, bb_k, trend_ma, max_hold):
    close = df["close"]

    bb_mid = close.rolling(bb_n, min_periods=bb_n).mean()
    bb_std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    bb_lower = bb_mid - bb_k * bb_std

    trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    zscore = (close - bb_mid) / bb_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "bb_mid": bb_mid,
            "bb_std": bb_std,
            "bb_lower": bb_lower,
            "trend_ma": trend,
            "zscore": zscore,
        },
        index=df.index,
    )
    return out


def generate_signals(df, bb_n, bb_k, trend_ma, max_hold):
    close = df["close"]

    bb_mid = close.rolling(bb_n, min_periods=bb_n).mean()
    bb_std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    bb_lower = bb_mid - bb_k * bb_std
    trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    raw_entry = (close < bb_lower) & (close > trend)
    raw_exit = close > bb_mid

    raw_entry = raw_entry.fillna(False).to_numpy()
    raw_exit = raw_exit.fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits