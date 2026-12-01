import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 60, "int"),
    "exit_n": (5, 25, "int"),
    "atr_n": (7, 28, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, entry_n, exit_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_upper = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    exit_lower = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    long_signal = close > entry_upper
    in_position = long_signal.copy()
    running_peak = pd.Series(np.nan, index=df.index)
    vol_stop = pd.Series(np.nan, index=df.index)

    pos_open = False
    peak = np.nan
    for i in range(len(df)):
        c = close.iloc[i]
        a = atr.iloc[i]
        eu = entry_upper.iloc[i]
        el = exit_lower.iloc[i]

        if not pos_open:
            if not np.isnan(eu) and c > eu:
                pos_open = True
                peak = c
        else:
            if c > peak:
                peak = c
            stop_level = peak - atr_mult * a if not np.isnan(a) else np.nan
            hit_channel_exit = (not np.isnan(el)) and (c < el)
            hit_vol_stop = (not np.isnan(stop_level)) and (c < stop_level)
            if hit_channel_exit or hit_vol_stop:
                pos_open = False
                peak = np.nan

        running_peak.iloc[i] = peak
        vol_stop.iloc[i] = (peak - atr_mult * a) if (not np.isnan(peak) and not np.isnan(a)) else np.nan

    out = pd.DataFrame(
        {
            "entry_upper": entry_upper,
            "exit_lower": exit_lower,
            "atr": atr,
            "running_peak": running_peak,
            "vol_stop": vol_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_upper = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    exit_lower = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_open = False
    peak = np.nan

    for i in range(len(df)):
        c = close.iloc[i]
        a = atr.iloc[i]
        eu = entry_upper.iloc[i]
        el = exit_lower.iloc[i]

        if not pos_open:
            if not np.isnan(eu) and c > eu:
                entries.iloc[i] = True
                pos_open = True
                peak = c
        else:
            if c > peak:
                peak = c
            stop_level = peak - atr_mult * a if not np.isnan(a) else np.nan
            hit_channel_exit = (not np.isnan(el)) and (c < el)
            hit_vol_stop = (not np.isnan(stop_level)) and (c < stop_level)
            if hit_channel_exit or hit_vol_stop:
                exits.iloc[i] = True
                pos_open = False
                peak = np.nan

    return entries, exits