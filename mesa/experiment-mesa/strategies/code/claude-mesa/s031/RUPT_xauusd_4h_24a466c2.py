import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (4, 20, "int"),
    "q": (0.2, 0.6, "float"),
    "h": (3, 12, "int"),
    "tgt": (1.0, 3.5, "float"),
}


def indicators(df, w, q, h, tgt):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high = high.shift(1).rolling(window=w, min_periods=w).max()
    prior_low = low.shift(1).rolling(window=w, min_periods=w).min()
    window_range = prior_high - prior_low

    bar_range = high - low

    absorption_ratio = bar_range / window_range.replace(0, np.nan)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    breakout = close > prior_high

    target_level = close + tgt * bar_range

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["window_range"] = window_range
    out["bar_range"] = bar_range
    out["absorption_ratio"] = absorption_ratio
    out["close_position"] = close_position
    out["breakout"] = breakout
    out["target_level"] = target_level
    return out


def generate_signals(df, w, q, h, tgt):
    ind = indicators(df, w, q, h, tgt)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    not_midnight = df.index.hour != 0

    cond_breakout = ind["breakout"]
    cond_absorption = ind["absorption_ratio"] >= q
    cond_close_top = ind["close_position"] >= (2.0 / 3.0)

    raw_entry = cond_breakout & cond_absorption & cond_close_top & not_midnight
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_bar_range = np.nan
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1

            target_price = entry_price + tgt * entry_bar_range
            hit_target = close.iloc[i] >= target_price
            hit_time_stop = bars_in_position >= h

            should_exit = hit_target or hit_time_stop

            if should_exit:
                if df.index[i].hour == 0:
                    # defer exit to the 04:00 bar if possible
                    if i + 1 < n and df.index[i + 1].hour == 4:
                        exits.iloc[i + 1] = True
                        in_position = False
                        bars_in_position = 0
                    else:
                        # no 04:00 bar available, exit now as fallback
                        exits.iloc[i] = True
                        in_position = False
                        bars_in_position = 0
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_position = 0
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close.iloc[i]
            entry_bar_range = high.iloc[i] - low.iloc[i]
            bars_in_position = 0

    return entries, exits