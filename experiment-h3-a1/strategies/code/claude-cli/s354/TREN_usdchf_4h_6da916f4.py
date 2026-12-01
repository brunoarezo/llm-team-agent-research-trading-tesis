import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "exit_n": (5, 30, "int"),
    "slope_n": (10, 60, "int"),
    "slope_lag": (3, 30, "int"),
    "atr_n": (7, 30, "int"),
}


def indicators(df, donchian_n, exit_n, slope_n, slope_lag, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    exit_low = low.rolling(exit_n).min().shift(1)

    regime_ma = close.rolling(slope_n).mean()
    regime_ma_lagged = regime_ma.shift(slope_lag)
    slope = regime_ma - regime_ma_lagged

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_pct80 = atr.rolling(250, min_periods=30).quantile(0.8)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["regime_ma"] = regime_ma
    out["regime_ma_lagged"] = regime_ma_lagged
    out["slope"] = slope
    out["atr"] = atr
    out["atr_pct80"] = atr_pct80
    return out


def generate_signals(df, donchian_n, exit_n, slope_n, slope_lag, atr_n):
    ind = indicators(df, donchian_n, exit_n, slope_n, slope_lag, atr_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    positive_slope = ind["slope"] > 0
    vol_ok = ind["atr"] < ind["atr_pct80"]

    entries = breakout & positive_slope & vol_ok
    entries = entries.fillna(False)

    exit_channel = close < ind["exit_low"]
    exit_regime = close < ind["regime_ma"]
    exits = exit_channel | exit_regime
    exits = exits.fillna(False)

    return entries, exits