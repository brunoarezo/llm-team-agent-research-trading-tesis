import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "med_len": (20, 120, "int"),
    "entry_mad": (1.0, 4.5, "float"),
    "fast_bars": (1, 5, "int"),
    "trend_len": (100, 600, "int"),
    "max_hold_bars": (3, 20, "int"),
}

STOP_MAD = 8.0


def indicators(df, med_len, entry_mad, fast_bars, trend_len, max_hold_bars):
    close = df["close"]
    volume = df["volume"]

    center = close.rolling(med_len, min_periods=med_len).median()
    abs_dev = (close - center).abs()
    scale = abs_dev.rolling(med_len, min_periods=med_len).median()

    dislocation = (close - center) / scale.replace(0, np.nan)

    fast_ret = close.pct_change(fast_bars)

    vol_median = volume.rolling(50, min_periods=50).median()

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["center"] = center
    out["scale"] = scale
    out["dislocation"] = dislocation
    out["fast_ret"] = fast_ret
    out["volume"] = volume
    out["vol_median"] = vol_median
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, med_len, entry_mad, fast_bars, trend_len, max_hold_bars):
    close = df["close"]
    ind = indicators(df, med_len, entry_mad, fast_bars, trend_len, max_hold_bars)

    center = ind["center"]
    scale = ind["scale"]
    fast_ret = ind["fast_ret"]
    volume = ind["volume"]
    vol_median = ind["vol_median"]
    trend_ma = ind["trend_ma"]

    valid = center.notna() & scale.notna() & (scale > 0) & fast_ret.notna() & vol_median.notna() & trend_ma.notna()

    cond_dislocation = close < (center - entry_mad * scale)
    cond_fast = (fast_ret < 0) & (fast_ret.abs() > (0.5 * entry_mad * scale / close.shift(fast_bars)))
    cond_volume = volume > vol_median
    cond_trend = close > trend_ma

    entries_raw = valid & cond_dislocation & cond_fast & cond_volume & cond_trend
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    close_vals = close.values
    center_vals = center.values
    scale_vals = scale.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(center_vals[i]) and close_vals[i] > center_vals[i]:
                exit_now = True
            if bars_held >= max_hold_bars:
                exit_now = True
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                if not np.isnan(scale_vals[i]):
                    stop_level = close_vals[i] - STOP_MAD * scale_vals[i]
                else:
                    stop_level = np.nan

    return entries, exits