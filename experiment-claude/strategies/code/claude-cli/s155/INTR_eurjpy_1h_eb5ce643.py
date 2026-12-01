import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "med_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "q": (0.2, 0.9, "float"),
    "f": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, med_n, atr_n, q, f, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tick_volume = volume
    median_volume = volume.rolling(med_n, min_periods=med_n).median().shift(1)
    volume_ratio = tick_volume / median_volume

    log_return = np.log(close) - np.log(prev_close)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    vol_adj_drop_threshold = -f * (atr / prev_close)

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    cond_volume = tick_volume <= q * median_volume
    cond_drop = log_return <= vol_adj_drop_threshold
    cond_lower_third = close <= (low + 0.33 * (high - low))

    cond_signal = (cond_volume & cond_drop & cond_lower_third).fillna(False)

    out = pd.DataFrame(
        {
            "tick_volume": tick_volume,
            "median_volume": median_volume,
            "volume_ratio": volume_ratio,
            "log_return": log_return,
            "atr": atr,
            "vol_adj_drop_threshold": vol_adj_drop_threshold,
            "close_position_in_range": close_position_in_range,
            "cond_volume": cond_volume.astype(float),
            "cond_drop": cond_drop.astype(float),
            "cond_lower_third": cond_lower_third.astype(float),
            "cond_signal": cond_signal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, med_n, atr_n, q, f, hold_max):
    ind = indicators(df, med_n, atr_n, q, f, hold_max)
    cond_signal = ind["cond_signal"].fillna(0).astype(bool)

    entries_raw = cond_signal.shift(1).fillna(False).astype(bool).to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    mid_price = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] >= mid_price or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                mid_price = np.nan
                continue

        if (not in_position) and entries_raw[i]:
            signal_idx = i - 1
            if signal_idx >= 0:
                entries[i] = True
                in_position = True
                bars_held = 0
                mid_price = (high[signal_idx] + low[signal_idx]) / 2.0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits