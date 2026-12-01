import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
    "pullback_bars": (2, 4, "int"),
    "exit_lookback": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_window, slope_lag, pullback_bars, exit_lookback, hold_max):
    close = df["close"]

    sma = close.rolling(trend_window, min_periods=trend_window).mean()
    sma_shifted = sma.shift(slope_lag)
    sma_slope_up = sma > sma_shifted

    above_sma = close > sma

    down_streak = pd.Series(0, index=df.index, dtype=int)
    is_down = close < close.shift(1)
    streak = 0
    streak_values = []
    for val in is_down.values:
        if val:
            streak += 1
        else:
            streak = 0
        streak_values.append(streak)
    down_streak = pd.Series(streak_values, index=df.index, dtype=int)

    pullback_condition = down_streak >= pullback_bars

    exit_high = close.shift(1).rolling(exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_shifted"] = sma_shifted
    out["sma_slope_up"] = sma_slope_up.astype(float)
    out["above_sma"] = above_sma.astype(float)
    out["down_streak"] = down_streak.astype(float)
    out["pullback_condition"] = pullback_condition.astype(float)
    out["exit_high"] = exit_high

    return out


def generate_signals(df, trend_window, slope_lag, pullback_bars, exit_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, trend_window, slope_lag, pullback_bars, exit_lookback, hold_max)

    trend_intact = ind["sma_slope_up"].astype(bool) & ind["above_sma"].astype(bool)
    setup = trend_intact & ind["pullback_condition"].astype(bool)

    # La entrada se arma en la barra siguiente al cumplimiento de las condiciones
    entry_signal = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    exit_high_at_entry = np.nan

    close_vals = close.values
    sma_vals = ind["sma"].values
    exit_high_vals = ind["exit_high"].values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                exit_high_at_entry = exit_high_vals[i]
        else:
            bars_held += 1
            price = close_vals[i]
            sma_now = sma_vals[i]

            broke_structure = not np.isnan(sma_now) and price < sma_now
            retraced_undone = not np.isnan(exit_high_at_entry) and price > exit_high_at_entry
            time_stop = bars_held >= hold_max

            if broke_structure or retraced_undone or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                exit_high_at_entry = np.nan

    return entries, exits