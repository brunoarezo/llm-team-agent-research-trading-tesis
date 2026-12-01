import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "ma_long": (100, 300, "int"),
    "max_hold_bars": (5, 60, "int"),
}


def indicators(df, ma_n, k, ma_long, max_hold_bars):
    close = df["close"]

    ma_short = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std_short = close.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)
    lower_band = ma_short - k * std_short

    ma_long_series = close.rolling(window=ma_long, min_periods=ma_long).mean()

    dist_to_band = close - lower_band
    dist_to_ma = close - ma_short
    trend_gap = close - ma_long_series

    out = pd.DataFrame(
        {
            "ma_short": ma_short,
            "std_short": std_short,
            "lower_band": lower_band,
            "ma_long": ma_long_series,
            "dist_to_band": dist_to_band,
            "dist_to_ma": dist_to_ma,
            "trend_gap": trend_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k, ma_long, max_hold_bars):
    close = df["close"]
    ind = indicators(df, ma_n, k, ma_long, max_hold_bars)

    below_band = close < ind["lower_band"]
    trend_intact = close > ind["ma_long"]
    valid = ind["lower_band"].notna() & ind["ma_long"].notna()

    entries_raw = below_band & trend_intact & valid

    touch_ma = close >= ind["ma_short"]
    exit_ma_raw = touch_ma & ind["ma_short"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_arr = entries_raw.to_numpy()
    exit_ma_arr = exit_ma_raw.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            hit_ma = exit_ma_arr[i]
            timed_out = bars_in_position >= max_hold_bars
            if hit_ma or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits