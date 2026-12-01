import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_lookback": (15, 90, "int"),
    "vol_window": (5, 30, "int"),
    "exit_quantile": (0.6, 0.97, "float"),
    "reentry_quantile": (0.3, 0.75, "float"),
}


def indicators(df, trend_lookback, vol_window, exit_quantile, reentry_quantile):
    close = df["close"]

    prev_max = close.shift(1).rolling(trend_lookback).max()
    trend_mean = close.rolling(trend_lookback).mean()
    above_mean = close > trend_mean

    returns = close.pct_change()
    realized_var = returns.rolling(vol_window).var()

    quantile_window = 500
    min_periods = max(50, vol_window * 2)

    def rolling_rank(x):
        if np.isnan(x[-1]) or len(x) < 2:
            return np.nan
        last = x[-1]
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return np.nan
        return (valid <= last).sum() / len(valid)

    var_quantile = realized_var.rolling(
        quantile_window, min_periods=min_periods
    ).apply(rolling_rank, raw=True)

    out = pd.DataFrame(index=df.index)
    out["prev_max"] = prev_max
    out["trend_mean"] = trend_mean
    out["above_mean"] = above_mean.astype(float)
    out["realized_var"] = realized_var
    out["var_quantile"] = var_quantile

    return out


def generate_signals(df, trend_lookback, vol_window, exit_quantile, reentry_quantile):
    close = df["close"]
    ind = indicators(df, trend_lookback, vol_window, exit_quantile, reentry_quantile)

    broke_high = close > ind["prev_max"]
    trend_ok = broke_high | (ind["above_mean"] > 0.5)

    low_var = ind["var_quantile"] < reentry_quantile
    high_var = ind["var_quantile"] > exit_quantile
    below_trend_mean = close < ind["trend_mean"]

    valid = ind["var_quantile"].notna() & ind["prev_max"].notna() & ind["trend_mean"].notna()

    entries = (trend_ok & low_var & valid).fillna(False)
    exits = (high_var | below_trend_mean).fillna(False) & valid

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits