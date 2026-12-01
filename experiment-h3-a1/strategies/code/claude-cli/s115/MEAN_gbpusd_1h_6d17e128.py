import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "n": (20, 100, "int"),
    "v": (0.5, 1.2, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, k, n, v, hold_max):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    is_down = close < close.shift(1)
    reset_groups = (~is_down).cumsum()
    down_streak = is_down.groupby(reset_groups).cumsum().astype(float)

    vol_ma_prev = volume.shift(1).rolling(n, min_periods=n).mean()
    vol_ratio = volume / vol_ma_prev

    sma_n = close.rolling(n, min_periods=n).mean()

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "vol_ma_prev": vol_ma_prev,
            "vol_ratio": vol_ratio,
            "sma_n": sma_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, n, v, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, k, n, v, hold_max)

    entry_raw = (
        (ind["down_streak"] >= k)
        & (ind["vol_ratio"] < v)
        & (close < ind["sma_n"])
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    entry_vals = entry_raw.to_numpy()
    n_bars = len(df)

    in_position = False
    entry_high = None
    bars_since_entry = 0
    up_streak = 0

    for i in range(n_bars):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_since_entry = 0
                up_streak = 0
        else:
            bars_since_entry += 1
            if i > 0 and close_vals[i] > close_vals[i - 1]:
                up_streak += 1
            else:
                up_streak = 0

            exit_cond = (
                (close_vals[i] > entry_high)
                or (up_streak >= 2)
                or (bars_since_entry >= hold_max)
            )

            if exit_cond:
                exits.iloc[i] = True
                in_position = False

    return entries, exits