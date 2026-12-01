import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_quantile": (0.1, 0.5, "float"),
    "push_lookback": (3, 10, "int"),
    "push_atr": (0.5, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, vol_quantile, push_lookback, push_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    vol_median_500 = volume.rolling(500, min_periods=500).median()
    vol_quantile_level = volume.rolling(500, min_periods=500).quantile(vol_quantile)
    vol_avg_3 = volume.rolling(3, min_periods=3).mean()

    rolling_max_close = close.rolling(push_lookback, min_periods=push_lookback).max()
    rolling_low = low.rolling(push_lookback, min_periods=push_lookback).min()
    rolling_high = high.rolling(push_lookback, min_periods=push_lookback).max()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    push_distance = rolling_max_close - close
    push_threshold = push_atr * atr

    out = pd.DataFrame({
        "atr": atr,
        "vol_median_500": vol_median_500,
        "vol_quantile_level": vol_quantile_level,
        "vol_avg_3": vol_avg_3,
        "rolling_max_close": rolling_max_close,
        "push_distance": push_distance,
        "push_threshold": push_threshold,
        "close_pos_in_range": close_pos_in_range,
    }, index=df.index)
    return out


def generate_signals(df, vol_quantile, push_lookback, push_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, vol_quantile, push_lookback, push_atr, hold_bars)

    low_liquidity = ind["vol_avg_3"] < ind["vol_quantile_level"]
    pushed_down = ind["push_distance"] >= ind["push_threshold"]
    exhausted = ind["close_pos_in_range"] > (1.0 / 3.0)

    entry_signal = low_liquidity & pushed_down & exhausted
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_recovery_level = np.nan
    stop_level = np.nan

    rolling_max_close_vals = ind["rolling_max_close"].to_numpy()
    push_threshold_vals = ind["push_threshold"].to_numpy()
    close_vals = close.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= target_recovery_level
            timed_out = bars_held >= hold_bars
            stopped = close_vals[i] <= stop_level

            if recovered or timed_out or stopped:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_recovery_level = np.nan
                stop_level = np.nan
            continue

        if entry_signal_vals[i] and not np.isnan(rolling_max_close_vals[i]) and not np.isnan(push_threshold_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            target_recovery_level = rolling_max_close_vals[i]
            stop_level = entry_price - push_threshold_vals[i]

    return entries, exits