import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 60, "int"),
    "exit_k": (10, 35, "int"),
    "ma_period": (60, 200, "int"),
    "slope_lookback_frac": (0.3, 0.7, "float"),
}


def indicators(df, entry_n, exit_k, ma_period, slope_lookback_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_upper = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    donchian_lower = low.shift(1).rolling(window=exit_k, min_periods=exit_k).min()

    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    slope_lb = max(int(round(ma_period * slope_lookback_frac)), 1)
    ma_prev = ma.shift(slope_lb)
    ma_slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, entry_n, exit_k, ma_period, slope_lookback_frac):
    close = df["close"]
    ind = indicators(df, entry_n, exit_k, ma_period, slope_lookback_frac)

    regime_up = ind["ma_slope"] > 0
    breakout_up = close > ind["donchian_upper"]

    entries = (breakout_up & regime_up).fillna(False)

    breakdown = close < ind["donchian_lower"]
    below_ma = close < ind["ma"]

    exits = (breakdown | below_ma).fillna(False)

    return entries, exits