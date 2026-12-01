import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_n": (3, 6, "int"),
    "vol_n": (10, 40, "int"),
    "z_drop": (1.2, 3.0, "float"),
    "trend_n": (100, 300, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, drop_n, vol_n, z_drop, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    ret_1 = log_close.diff()

    r_k = log_close - log_close.shift(drop_n)

    sigma_1 = ret_1.rolling(vol_n).std()
    sigma_k = sigma_1 * np.sqrt(drop_n)

    sma_trend = close.rolling(trend_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    upper_half = close > (low + 0.5 * bar_range)

    drop_threshold = -z_drop * sigma_k
    z_score = r_k / sigma_k.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["r_k"] = r_k
    out["sigma_1"] = sigma_1
    out["sigma_k"] = sigma_k
    out["z_score"] = z_score
    out["drop_threshold"] = drop_threshold
    out["sma_trend"] = sma_trend
    out["upper_half"] = upper_half.astype(float)
    out["close_above_trend"] = (close > sma_trend).astype(float)

    return out


def generate_signals(df, drop_n, vol_n, z_drop, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    ret_1 = log_close.diff()

    r_k = log_close - log_close.shift(drop_n)
    sigma_1 = ret_1.rolling(vol_n).std()
    sigma_k = sigma_1 * np.sqrt(drop_n)

    sma_trend = close.rolling(trend_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    upper_half = close > (low + 0.5 * bar_range)

    panic_drop = r_k < (-z_drop * sigma_k)
    uptrend = close > sma_trend
    confirmation = upper_half

    valid = sigma_k.notna() & sma_trend.notna() & bar_range.notna()

    entry_signal = panic_drop & uptrend & confirmation & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_sigma_bar = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    sigma1_vals = sigma_1.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                entry_sigma_bar = sigma1_vals[i] if not np.isnan(sigma1_vals[i]) else 0.0
        else:
            bars_held = i - entry_idx
            target = entry_close + 0.5 * entry_sigma_bar * entry_close
            hit_target = close_vals[i] > target
            trend_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            time_stop = bars_held >= hold_max

            if hit_target or trend_broken or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_sigma_bar = np.nan

    return entries, exits