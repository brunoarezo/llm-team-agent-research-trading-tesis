import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "window_start": (18, 23, "int"),
    "window_len": (2, 5, "int"),
    "tick_quantile": (0.15, 0.45, "float"),
    "lookback_days": (15, 70, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, window_start, window_len, tick_quantile, lookback_days, hold_bars):
    hour = df.index.hour
    in_window = (hour >= window_start) & (hour < (window_start + window_len) % 24) \
        if (window_start + window_len) <= 24 else \
        ((hour >= window_start) | (hour < (window_start + window_len) - 24))

    tick_vol = df["volume"]
    bars_per_day = 48  # 30min bars

    # historical average tick volume for the same hour-of-day, using only past data
    # shift by bars_per_day*lookback_days to ensure no lookahead, then rolling mean
    # over lookback_days observations of the same hour slot
    same_hour_hist_mean = tick_vol.shift(bars_per_day).rolling(
        window=lookback_days, min_periods=max(5, lookback_days // 3)
    ).mean()
    same_hour_hist_std = tick_vol.shift(bars_per_day).rolling(
        window=lookback_days, min_periods=max(5, lookback_days // 3)
    ).std()

    # approximate the "below percentile" threshold using a normal approximation
    # z-score corresponding to the quantile (inverse CDF approximation)
    def _norm_ppf(p):
        # Acklam's algorithm approximation for inverse normal CDF
        if p <= 0 or p >= 1:
            return 0.0
        a = [-3.969683028665376e+01, 2.209460984245205e+02,
             -2.759285104469687e+02, 1.383577518672690e+02,
             -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02,
             -1.556989798598866e+02, 6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
             4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01,
             2.445134137142996e+00, 3.754408661907416e+00]
        p_low = 0.02425
        p_high = 1 - p_low
        if p < p_low:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        elif p <= p_high:
            q = p - 0.5
            r = q*q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
                   (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        else:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                    ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

    z = _norm_ppf(tick_quantile)
    tick_threshold = same_hour_hist_mean + z * same_hour_hist_std

    close_2_back = df["close"].shift(2)
    close_lt_2back = df["close"] < close_2_back

    hl_range = df["high"] - df["low"]
    hl_range_hist_median = hl_range.shift(bars_per_day).rolling(
        window=lookback_days, min_periods=max(5, lookback_days // 3)
    ).median()
    range_not_exceed_median = hl_range <= hl_range_hist_median

    out = pd.DataFrame(index=df.index)
    out["in_window"] = in_window.astype(float)
    out["tick_vol"] = tick_vol
    out["tick_threshold"] = tick_threshold
    out["below_tick_threshold"] = (tick_vol < tick_threshold).astype(float)
    out["close_2_back"] = close_2_back
    out["close_lt_2back"] = close_lt_2back.astype(float)
    out["hl_range"] = hl_range
    out["hl_range_hist_median"] = hl_range_hist_median
    out["range_not_exceed_median"] = range_not_exceed_median.astype(float)

    return out


def generate_signals(df, window_start, window_len, tick_quantile, lookback_days, hold_bars):
    ind = indicators(df, window_start, window_len, tick_quantile, lookback_days, hold_bars)

    signal = (
        (ind["in_window"] > 0)
        & (ind["below_tick_threshold"] > 0)
        & (ind["close_lt_2back"] > 0)
        & (ind["range_not_exceed_median"] > 0)
    )

    # Entry at the open of the bar following the signal bar
    entries = signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    close_2_back_at_signal = ind["close_2_back"].values
    entries_arr = entries.values

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reverted = (not np.isnan(target_level)) and (close[i] >= target_level)
            timed_out = bars_held >= hold_bars
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                target_level = np.nan

        if entries_arr[i] and not in_position:
            in_position = True
            entry_idx = i
            # target is the close-2-bars-back value from the SIGNAL bar (i-1)
            if i - 1 >= 0:
                target_level = close_2_back_at_signal[i - 1]
            else:
                target_level = np.nan

    return entries, exits