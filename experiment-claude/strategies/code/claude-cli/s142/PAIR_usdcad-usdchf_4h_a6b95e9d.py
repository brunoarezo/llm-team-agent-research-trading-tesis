import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "calm_mult": (0.6, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _ratio_ohlc(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    ratio_close = a["close"] / b["close"]
    ratio_high = a["high"] / b["low"]
    ratio_low = a["low"] / b["high"]
    ratio_high = pd.concat([ratio_high, ratio_close], axis=1).max(axis=1)
    ratio_low = pd.concat([ratio_low, ratio_close], axis=1).min(axis=1)
    return idx, ratio_close, ratio_high, ratio_low


def indicators(df_a, df_b, z_win, z_in, atr_n, calm_mult, hold_max):
    idx, ratio_close, ratio_high, ratio_low = _ratio_ohlc(df_a, df_b)

    log_ratio = np.log(ratio_close)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    prev_close = ratio_close.shift(1)
    tr = pd.concat(
        [
            (ratio_high - ratio_low),
            (ratio_high - prev_close).abs(),
            (ratio_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(window=z_win, min_periods=z_win).median()
    calm_threshold = atr_median * calm_mult
    is_calm = atr <= calm_threshold

    out = pd.DataFrame(index=idx)
    out["ratio_close"] = ratio_close
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["calm_threshold"] = calm_threshold
    out["is_calm"] = is_calm
    return out


def generate_signals(df_a, df_b, z_win, z_in, atr_n, calm_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, atr_n, calm_mult, hold_max)
    idx = ind.index

    zscore = ind["zscore"]
    is_calm = ind["is_calm"].fillna(False)

    valid = zscore.notna() & ind["atr"].notna() & ind["atr_median"].notna()

    raw_long_entry = valid & is_calm & (zscore < -z_in)
    raw_short_entry = valid & is_calm & (zscore > z_in)

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = zscore.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    prev_z = np.nan

    for i in range(n):
        z = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            crossed_zero = (not np.isnan(prev_z)) and (not np.isnan(z)) and (prev_z < 0.0) and (z >= 0.0)
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or timed_out:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = (not np.isnan(prev_z)) and (not np.isnan(z)) and (prev_z > 0.0) and (z <= 0.0)
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or timed_out:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

        if not np.isnan(z):
            prev_z = z

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short