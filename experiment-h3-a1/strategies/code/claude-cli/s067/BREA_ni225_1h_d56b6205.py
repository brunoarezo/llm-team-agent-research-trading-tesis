import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (20, 60, "int"),
    "exit_period": (8, 30, "int"),
    "atr_period": (7, 25, "int"),
    "atr_median_period": (50, 150, "int"),
    "max_bars_held": (30, 100, "int"),
}


def indicators(df, entry_period, exit_period, atr_period, atr_median_period, max_bars_held):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    donchian_high = high.rolling(entry_period).max().shift(1)
    donchian_low_exit = low.rolling(exit_period).min().shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period).mean()
    atr_median = atr.rolling(atr_median_period).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["range_filter"] = atr > atr_median
    return out


def generate_signals(df, entry_period, exit_period, atr_period, atr_median_period, max_bars_held):
    ind = indicators(
        df,
        entry_period=entry_period,
        exit_period=exit_period,
        atr_period=atr_period,
        atr_median_period=atr_median_period,
        max_bars_held=max_bars_held,
    )

    close = df["close"]

    breakout = close > ind["donchian_high"]
    entries = breakout & ind["range_filter"]
    entries = entries.fillna(False)

    exit_by_band = close < ind["donchian_low_exit"]
    exit_by_band = exit_by_band.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_band_arr = exit_by_band.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_band_arr[i] or bars_in_trade >= max_bars_held:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits