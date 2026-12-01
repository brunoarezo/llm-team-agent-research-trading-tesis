import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (60, 160, "int"),
    "S": (10, 35, "int"),
    "lookback": (2, 6, "int"),
    "hold_max": (15, 50, "int"),
}


def indicators(df, L, S, lookback, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ma_long = close.rolling(window=L, min_periods=L).mean()
    ma_short = close.rolling(window=S, min_periods=S).mean()

    uptrend = close > ma_long

    pullback_touch = low < ma_short
    pullback_recent = (
        pullback_touch.rolling(window=lookback, min_periods=1).max().astype(bool)
    )

    resumption = close > high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long
    out["ma_short"] = ma_short
    out["uptrend"] = uptrend
    out["pullback_touch"] = pullback_touch
    out["pullback_recent"] = pullback_recent
    out["resumption"] = resumption
    out["prev_high"] = high.shift(1)
    return out


def generate_signals(df, L, S, lookback, hold_max):
    ind = indicators(df, L, S, lookback, hold_max)

    valid = ind["ma_long"].notna() & ind["ma_short"].notna() & ind["prev_high"].notna()

    entries_raw = (
        ind["uptrend"] & ind["pullback_recent"] & ind["resumption"] & valid
    )

    close = df["close"]
    ma_short = ind["ma_short"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    ma_short_arr = ma_short.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            below_ma = (
                not np.isnan(ma_short_arr[i]) and close_arr[i] < ma_short_arr[i]
            )
            if below_ma or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits