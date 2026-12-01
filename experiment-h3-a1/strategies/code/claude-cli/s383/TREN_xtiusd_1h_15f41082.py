import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (150, 600, "int"),
    "pullback_n": (10, 50, "int"),
    "atr_n": (7, 28, "int"),
    "d_mult": (0.5, 2.0, "float"),
    "stop_atr": (1.0, 3.5, "float"),
}


def indicators(df, trend_n, pullback_n, atr_n, d_mult, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    rolling_high_prev = high.rolling(pullback_n).max().shift(1)
    pullback = rolling_high_prev - close
    pullback_norm = pullback / atr

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "rolling_high_prev": rolling_high_prev,
            "pullback": pullback,
            "pullback_norm": pullback_norm,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, pullback_n, atr_n, d_mult, stop_atr):
    close = df["close"]
    ind = indicators(df, trend_n, pullback_n, atr_n, d_mult, stop_atr)

    sma_trend = ind["sma_trend"]
    atr = ind["atr"]
    rolling_high_prev = ind["rolling_high_prev"]
    pullback_norm = ind["pullback_norm"]

    trend_up = close > sma_trend
    pullback_cond = pullback_norm >= d_mult
    stops_falling = close > close.shift(1)

    valid = sma_trend.notna() & atr.notna() & rolling_high_prev.notna()

    entries = valid & trend_up & pullback_cond & stops_falling

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_high_prev_arr = rolling_high_prev.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_threshold = np.nan
    stop_price = np.nan
    hold_max = pullback_n

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_resolve = close_arr[i] > entry_threshold
            hit_time = bars_held >= hold_max
            hit_stop = close_arr[i] <= stop_price

            if hit_resolve or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_threshold = rolling_high_prev_arr[i]
            stop_price = entry_price - stop_atr * atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits