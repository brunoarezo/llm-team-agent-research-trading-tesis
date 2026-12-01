import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 150, "int"),
    "slope_n": (5, 30, "int"),
    "pullback_n": (3, 15, "int"),
    "fast_n": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, slope_n, pullback_n, fast_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_ref = trend_ma.shift(slope_n)
    slope_up = trend_ma > trend_ma_ref

    fast_ma = close.rolling(fast_n).mean()

    close_ref_pullback = close.shift(pullback_n)
    in_pullback = close < close_ref_pullback

    below_fast = close < fast_ma

    bar_up = close > open_

    above_trend = close > trend_ma

    recovery_level = high_rolling_prev = df["high"].rolling(pullback_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_ma_ref"] = trend_ma_ref
    out["slope_up"] = slope_up.astype(float)
    out["fast_ma"] = fast_ma
    out["close_ref_pullback"] = close_ref_pullback
    out["in_pullback"] = in_pullback.astype(float)
    out["below_fast"] = below_fast.astype(float)
    out["bar_up"] = bar_up.astype(float)
    out["above_trend"] = above_trend.astype(float)
    out["recovery_level"] = recovery_level
    return out


def generate_signals(df, trend_n, slope_n, pullback_n, fast_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_ref = trend_ma.shift(slope_n)
    slope_up = trend_ma > trend_ma_ref
    above_trend = close > trend_ma

    fast_ma = close.rolling(fast_n).mean()
    close_ref_pullback = close.shift(pullback_n)
    in_pullback = close < close_ref_pullback
    below_fast = close < fast_ma

    bar_up = close > open_

    entries = (above_trend & slope_up & in_pullback & below_fast & bar_up).fillna(False)

    # Nivel de recuperación: máximo de las `pullback_n` barras previas a la barra actual
    # (no incluye la barra actual, evita usar información futura).
    recovery_level = df["high"].rolling(pullback_n).max().shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    recovery_arr = recovery_level.to_numpy()

    exits = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_pos = 0
    entry_recovery_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            structural_exit = (not np.isnan(entry_recovery_level)) and (close_arr[i] > entry_recovery_level)
            time_exit = bars_in_pos >= hold_max
            if structural_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_recovery_level = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            entry_recovery_level = recovery_arr[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits