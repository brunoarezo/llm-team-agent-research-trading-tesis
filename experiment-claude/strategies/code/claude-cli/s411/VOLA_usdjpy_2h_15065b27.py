import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_comp": (6, 20, "int"),
    "pct_comp": (0.10, 0.40, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "n_ref": (50, 300, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, n_comp, pct_comp, vol_mult, n_ref, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_high = high.rolling(n_comp).max()
    roll_low = low.rolling(n_comp).min()
    width = (roll_high - roll_low) / close

    width_percentile = width.rolling(n_ref).apply(
        lambda x: (x.iloc[:-1] <= x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    vol_mean = volume.rolling(n_ref).mean()
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(index=df.index)
    out["width"] = width
    out["width_percentile"] = width_percentile
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_comp, pct_comp, vol_mult, n_ref, hold_bars):
    ind = indicators(df, n_comp, pct_comp, vol_mult, n_ref, hold_bars)
    close = df["close"]
    volume = df["volume"]

    compression = ind["width_percentile"] < pct_comp
    compression_prev = compression.shift(1)

    roll_high_prev = ind["roll_high"].shift(1)
    roll_low_at_entry = ind["roll_low"]

    breakout_up = close > roll_high_prev

    vol_confirm = volume > (vol_mult * ind["vol_mean"])

    raw_entry = (
        compression_prev.fillna(False)
        & breakout_up.fillna(False)
        & vol_confirm.fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    failure_low = np.nan

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    roll_low_vals = roll_low_at_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            failed = close_vals[i] < failure_low
            timed_out = bars_in_trade >= hold_bars
            if failed or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                failure_low = np.nan
        else:
            if raw_entry_vals[i] and not math.isnan(roll_low_vals[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                failure_low = roll_low_vals[i]

    return entries, exits