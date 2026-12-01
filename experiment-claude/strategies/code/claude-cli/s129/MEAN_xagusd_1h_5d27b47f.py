import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_n": (10, 60, "int"),
    "ratio_iliq": (0.3, 0.9, "float"),
    "atr_n": (10, 40, "int"),
    "drop_k": (1.0, 3.0, "float"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, norm_n, ratio_iliq, atr_n, drop_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    hour = df.index.hour

    hour_series = pd.Series(hour, index=df.index)
    vol_prev = volume.shift(1)

    hourly_median = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = hour_series == h
        if not mask.any():
            continue
        vol_h = vol_prev.where(mask)
        med_h = vol_h.rolling(window=norm_n, min_periods=1).median()
        med_h = med_h.ffill()
        hourly_median.loc[mask] = med_h.loc[mask]

    ret_std = ret.rolling(window=atr_n, min_periods=max(2, atr_n // 2)).std()
    ret_std_prev = ret_std.shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    vol_ratio = volume / hourly_median

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["hourly_median_vol"] = hourly_median
    out["vol_ratio"] = vol_ratio
    out["ret_std_prev"] = ret_std_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_range"] = high - low
    return out


def generate_signals(df, norm_n, ratio_iliq, atr_n, drop_k, hold_max):
    ind = indicators(df, norm_n, ratio_iliq, atr_n, drop_k, hold_max)

    close = df["close"]
    high = df["high"]

    low_participation = ind["vol_ratio"] < ratio_iliq
    sharp_drop = (ind["ret"] < 0) & (ind["ret"].abs() > drop_k * ind["ret_std_prev"])
    close_low_third = ind["close_pos_in_range"] < (1.0 / 3.0)

    entry_condition = low_participation & sharp_drop & close_low_third
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_high = np.nan
    entry_range = np.nan
    stop_k = 2.0

    close_vals = close.values
    high_vals = high.values
    vol_ratio_vals = ind["vol_ratio"].values
    bar_range_vals = ind["bar_range"].values
    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_high = high_vals[i]
                entry_range = bar_range_vals[i]
                if not np.isfinite(entry_range) or entry_range <= 0:
                    entry_range = entry_price * 0.01
        else:
            bars_held = i - entry_idx
            exit_now = False

            if high_vals[i] >= entry_high:
                exit_now = True

            if not exit_now and np.isfinite(vol_ratio_vals[i]) and vol_ratio_vals[i] > 1.0:
                exit_now = True

            if not exit_now and bars_held >= hold_max:
                exit_now = True

            stop_level = entry_price - stop_k * entry_range
            if not exit_now and close_vals[i] <= stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_high = np.nan
                entry_range = np.nan

    return entries, exits