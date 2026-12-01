import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 120, "int"),
    "vol_mult": (1.5, 4.0, "float"),
    "hold_max": (3, 25, "int"),
    "sl_mult": (1.0, 5.0, "float"),
}


def indicators(df, vol_len, vol_mult, hold_max, sl_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rel_range = (high - low) / close
    avg_range = rel_range.rolling(window=vol_len, min_periods=vol_len).mean()

    range_hl = (high - low)
    lower_third_level = low + 0.33 * range_hl
    bar_return = close - open_

    out = pd.DataFrame(index=df.index)
    out["rel_range"] = rel_range
    out["avg_range"] = avg_range
    out["lower_third_level"] = lower_third_level
    out["bar_return"] = bar_return
    out["range_hl"] = range_hl

    return out


def generate_signals(df, vol_len, vol_mult, hold_max, sl_mult):
    ind = indicators(df, vol_len, vol_mult, hold_max, sl_mult)

    rel_range = ind["rel_range"]
    avg_range = ind["avg_range"]
    close = df["close"]

    # Condiciones evaluadas sobre la barra anterior ya cerrada (shift(1))
    prev_rel_range = rel_range.shift(1)
    prev_avg_range = avg_range.shift(1)
    prev_close = close.shift(1)
    prev_lower_third = ind["lower_third_level"].shift(1)
    prev_bar_return = ind["bar_return"].shift(1)
    prev_range_hl = ind["range_hl"].shift(1)

    vol_spike = prev_rel_range > (vol_mult * prev_avg_range)
    closed_lower_third = prev_close < prev_lower_third
    negative_return = prev_bar_return < 0

    valid = prev_avg_range.notna() & prev_rel_range.notna()

    entries = valid & vol_spike & closed_lower_third & negative_return
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_bar_range = np.nan

    entries_arr = entries.values
    rel_range_arr = rel_range.values
    avg_range_arr = avg_range.values
    close_arr = close.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            vol_normalized = (
                not np.isnan(rel_range_arr[i])
                and not np.isnan(avg_range_arr[i])
                and rel_range_arr[i] < avg_range_arr[i]
            )
            stop_hit = False
            if not np.isnan(entry_bar_range) and not np.isnan(close_arr[i]):
                stop_level = entry_price - sl_mult * entry_bar_range
                if close_arr[i] < stop_level:
                    stop_hit = True

            time_exit = bars_held >= hold_max

            if vol_normalized or stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_bar_range = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                prev_i = i - 1
                if prev_i >= 0:
                    entry_bar_range = ind["range_hl"].iloc[prev_i]
                else:
                    entry_bar_range = np.nan

    return entries, exits