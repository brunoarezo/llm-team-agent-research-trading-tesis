import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (60, 160, "int"),
    "M": (20, 80, "int"),
    "H": (100, 300, "int"),
    "vol_fast": (3, 12, "int"),
    "vol_slow": (60, 150, "int"),
}


def indicators(df, N, M, H, vol_fast, vol_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high_N = high.shift(1).rolling(window=N, min_periods=N).max()
    prior_low_M = low.shift(1).rolling(window=M, min_periods=M).min()
    vol_median_fast = volume.rolling(window=vol_fast, min_periods=vol_fast).median()
    vol_median_slow = volume.rolling(window=vol_slow, min_periods=vol_slow).median()

    out = pd.DataFrame(index=df.index)
    out["prior_high_N"] = prior_high_N
    out["prior_low_M"] = prior_low_M
    out["vol_median_fast"] = vol_median_fast
    out["vol_median_slow"] = vol_median_slow
    out["breakout_margin"] = close - prior_high_N
    out["volume_confirmation"] = vol_median_fast - vol_median_slow
    out["H_param"] = H
    return out


def generate_signals(df, N, M, H, vol_fast, vol_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high_N = high.shift(1).rolling(window=N, min_periods=N).max()
    prior_low_M = low.shift(1).rolling(window=M, min_periods=M).min()
    vol_median_fast = volume.rolling(window=vol_fast, min_periods=vol_fast).median()
    vol_median_slow = volume.rolling(window=vol_slow, min_periods=vol_slow).median()

    breakout = close > prior_high_N
    vol_confirm = vol_median_fast > vol_median_slow

    entries = (breakout & vol_confirm).fillna(False)

    channel_exit = (close < prior_low_M).fillna(False)

    idx = pd.Series(np.arange(len(df)), index=df.index)
    last_entry_idx = idx.where(entries).ffill()
    bars_since_entry = idx - last_entry_idx
    time_exit = (bars_since_entry >= H) & last_entry_idx.notna()

    exits = (channel_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits