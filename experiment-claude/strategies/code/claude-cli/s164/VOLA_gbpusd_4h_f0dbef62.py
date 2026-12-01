import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (10, 60, "int"),
    "pct_comp": (0.05, 0.40, "float"),
    "salida_n": (5, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, comp_n, pct_comp, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    channel_high = high.rolling(comp_n).max()
    channel_low = low.rolling(comp_n).min()
    range_pct = (channel_high - channel_low) / close

    comp_threshold = range_pct.rolling(250, min_periods=50).quantile(pct_comp)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(comp_n).mean()

    exit_channel_low = low.rolling(salida_n).min()

    return pd.DataFrame(
        {
            "channel_high": channel_high,
            "channel_low": channel_low,
            "range_pct": range_pct,
            "comp_threshold": comp_threshold,
            "atr": atr,
            "exit_channel_low": exit_channel_low,
        },
        index=df.index,
    )


def generate_signals(df, comp_n, pct_comp, salida_n, stop_atr):
    ind = indicators(df, comp_n, pct_comp, salida_n, stop_atr)
    close = df["close"]

    channel_high_prev = ind["channel_high"].shift(1)
    range_pct_prev = ind["range_pct"].shift(1)
    threshold_prev = ind["comp_threshold"].shift(1)
    exit_low_prev = ind["exit_channel_low"].shift(1)
    atr = ind["atr"]

    compression_prev = (range_pct_prev < threshold_prev).fillna(False)
    breakout = (close > channel_high_prev).fillna(False)
    entries_raw = (compression_prev & breakout).fillna(False)

    channel_exit_raw = (close < exit_low_prev).fillna(False)

    n = len(df)
    close_vals = close.values
    atr_vals = atr.values
    entries_raw_vals = entries_raw.values
    channel_exit_vals = channel_exit_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]
            atr_i = atr_vals[i]
            trailing_hit = (not np.isnan(atr_i)) and (
                close_vals[i] < highest_since_entry - stop_atr * atr_i
            )
            if channel_exit_vals[i] or trailing_hit:
                exits[i] = True
                in_position = False
                highest_since_entry = -np.inf
                continue

        if (not in_position) and entries_raw_vals[i]:
            entries[i] = True
            in_position = True
            highest_since_entry = close_vals[i]

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )