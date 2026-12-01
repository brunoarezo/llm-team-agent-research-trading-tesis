import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_lookback": (10, 150, "int"),
    "trend_filter": (50, 450, "int"),
    "atr_window": (5, 100, "int"),
    "giveback_mult": (1.0, 4.0, "float"),
}


def indicators(df, donchian_lookback, trend_filter, atr_window, giveback_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    donchian_high = close.shift(1).rolling(donchian_lookback).max()
    trend_ma = close.rolling(trend_filter).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["giveback_dist"] = giveback_mult * atr
    return out


def generate_signals(df, donchian_lookback, trend_filter, atr_window, giveback_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    donchian_high = close.shift(1).rolling(donchian_lookback).max()
    trend_ma = close.rolling(trend_filter).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean().shift(1)

    entry_cond = (close > donchian_high) & (close > trend_ma)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    atr_vals = atr.values

    in_position = False
    running_max = -np.inf

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                running_max = close_vals[i]
        else:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            cur_atr = atr_vals[i]
            if np.isnan(cur_atr):
                exit_now = False
            else:
                exit_now = close_vals[i] <= running_max - giveback_mult * cur_atr

            if exit_now:
                exits[i] = True
                in_position = False
                running_max = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits