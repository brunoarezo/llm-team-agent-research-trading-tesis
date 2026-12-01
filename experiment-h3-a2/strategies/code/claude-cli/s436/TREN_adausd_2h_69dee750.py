import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (20, 140, "int"),
    "mom_lookback": (8, 40, "int"),
    "climax_mult": (1.5, 4.0, "float"),
    "atr_window": (10, 60, "int"),
    "max_hold": (8, 40, "int"),
}


def indicators(df, trend_ma, mom_lookback, climax_mult, atr_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    mom_return = close.pct_change(mom_lookback)
    rolling_high_close = close.rolling(mom_lookback, min_periods=mom_lookback).max()
    is_period_high = (close >= rolling_high_close)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_window, min_periods=atr_window).mean()

    bar_range = high - low
    range_vs_atr = bar_range / atr.replace(0, np.nan)

    denom = bar_range.replace(0, np.nan)
    close_position_in_range = (close - low) / denom

    is_climax_bar = (range_vs_atr >= climax_mult) & (close_position_in_range >= (2.0 / 3.0))

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["mom_return"] = mom_return
    out["rolling_high_close"] = rolling_high_close
    out["is_period_high"] = is_period_high.astype(float)
    out["atr"] = atr
    out["true_range"] = true_range
    out["range_vs_atr"] = range_vs_atr
    out["close_position_in_range"] = close_position_in_range
    out["is_climax_bar"] = is_climax_bar.astype(float)
    out["below_trend_ma"] = (close < sma_trend).astype(float)

    return out


def generate_signals(df, trend_ma, mom_lookback, climax_mult, atr_window, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_ma, mom_lookback, climax_mult, atr_window, max_hold)

    sma_trend = ind["sma_trend"]
    mom_return = ind["mom_return"]
    is_period_high = ind["is_period_high"] > 0.5
    is_climax_bar = ind["is_climax_bar"] > 0.5
    below_trend_ma = ind["below_trend_ma"] > 0.5

    entry_cond = (
        (close > sma_trend)
        & (mom_return > 0)
        & is_period_high
        & sma_trend.notna()
        & mom_return.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_cond.to_numpy()
    climax_vals = is_climax_bar.to_numpy()
    below_vals = below_trend_ma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            should_exit = climax_vals[i] or below_vals[i] or (bars_held >= max_hold)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits