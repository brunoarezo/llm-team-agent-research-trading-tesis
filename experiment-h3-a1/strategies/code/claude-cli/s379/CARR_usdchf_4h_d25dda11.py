import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (5, 30, "int"),
    "trend_bars": (20, 100, "int"),
    "take_pct": (0.5, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, lookback_bars, trend_bars, take_pct, hold_max):
    close = df["close"]

    pullback_return = close.pct_change(lookback_bars)
    sma_trend = close.rolling(trend_bars).mean()
    above_trend = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["pullback_return"] = pullback_return
    out["sma_trend"] = sma_trend
    out["above_trend"] = above_trend.astype(float)
    return out


def generate_signals(df, lookback_bars, trend_bars, take_pct, hold_max):
    close = df["close"]

    pullback_return = close.pct_change(lookback_bars)
    sma_trend = close.rolling(trend_bars).mean()
    above_trend = close > sma_trend

    entries = (pullback_return < 0) & above_trend
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = sma_trend.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cum_ret = (close_vals[i] / entry_price) - 1.0

            below_trend = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])

            if (cum_ret > take_pct / 100.0) or (bars_in_trade >= hold_max) or below_trend:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits