import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (200, 500, "int"),
    "percentile": (0.65, 0.90, "float"),
    "ma_period": (30, 100, "int"),
    "max_hold": (30, 100, "int"),
    "atr_mult": (1.5, 4.0, "float"),
}


def indicators(df, lookback, percentile, ma_period, max_hold, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    lookback_i = int(lookback)
    ma_period_i = int(ma_period)

    roll_high = high.rolling(lookback_i, min_periods=lookback_i).max()
    roll_low = low.rolling(lookback_i, min_periods=lookback_i).min()
    range_pos = (close - roll_low) / (roll_high - roll_low)

    ret_lookback = close / close.shift(lookback_i) - 1.0

    ma = close.rolling(ma_period_i, min_periods=ma_period_i).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["range_pos"] = range_pos
    out["ret_lookback"] = ret_lookback
    out["ma"] = ma
    out["atr"] = atr
    out["threshold_price"] = roll_low + percentile * (roll_high - roll_low)

    return out


def generate_signals(df, lookback, percentile, ma_period, max_hold, atr_mult):
    close = df["close"]
    ind = indicators(df, lookback, percentile, ma_period, max_hold, atr_mult)

    max_hold_i = int(max_hold)

    valid = (
        ind["roll_high"].notna()
        & ind["roll_low"].notna()
        & ind["ma"].notna()
        & ind["atr"].notna()
    )

    raw_entry = (
        valid
        & (ind["ret_lookback"] > 0)
        & (close > ind["threshold_price"])
        & (close > ind["ma"])
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    close_vals = close.values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                atr_at_entry = atr_vals[i]
                stop_price = entry_price - atr_mult * atr_at_entry if not math.isnan(atr_at_entry) else -np.inf
        else:
            bars_held = i - entry_idx
            ma_val = ma_vals[i]
            price = close_vals[i]

            exit_signal = False
            if not math.isnan(ma_val) and price < ma_val:
                exit_signal = True
            if bars_held >= max_hold_i:
                exit_signal = True
            if price <= stop_price:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits