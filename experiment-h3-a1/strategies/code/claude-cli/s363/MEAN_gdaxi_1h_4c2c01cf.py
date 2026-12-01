import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.2, 3.0, "float"),
    "trend_n": (100, 300, "int"),
    "trend_tol": (0.01, 0.08, "float"),
    "hold_max": (6, 20, "int"),
}


def indicators(df, n, k, trend_n, trend_tol, hold_max):
    close = df["close"]

    sma_n = close.rolling(n).mean()
    ret = close.pct_change()
    std_ret = ret.rolling(n).std()
    lower_band = sma_n - k * std_ret * close

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_rising = sma_trend > sma_trend.shift(1)
    trend_floor = sma_trend * (1 - trend_tol)
    trend_ceiling_break = sma_trend * (1 - 2 * trend_tol)

    out = pd.DataFrame(index=df.index)
    out["sma_n"] = sma_n
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["sma_trend"] = sma_trend
    out["sma_trend_rising"] = sma_trend_rising.astype(float)
    out["trend_floor"] = trend_floor
    out["trend_ceiling_break"] = trend_ceiling_break
    out["close_above_sma_n"] = (close > sma_n).astype(float)

    return out


def generate_signals(df, n, k, trend_n, trend_tol, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, trend_n, trend_tol, hold_max)

    valid = ind["sma_n"].notna() & ind["sma_trend"].notna() & ind["std_ret"].notna()

    long_condition = (
        (close < ind["lower_band"])
        & (ind["sma_trend_rising"] > 0)
        & (close > ind["trend_floor"])
        & valid
    )

    exit_revert = close > ind["sma_n"]
    exit_trend_break = close < ind["trend_ceiling_break"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    long_arr = long_condition.values
    revert_arr = exit_revert.values
    trendbreak_arr = exit_trend_break.values

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if long_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            should_exit = revert_arr[i] or trendbreak_arr[i] or (bars_held >= hold_max)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits