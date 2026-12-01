import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_period": (100, 500, "int"),
    "disp_window": (10, 60, "int"),
    "disp_percentile": (50.0, 95.0, "float"),
    "percentile_window": (500, 2000, "int"),
}


def indicators(df, n_period, disp_window, disp_percentile, percentile_window):
    close = df["close"]

    sma = close.rolling(n_period, min_periods=n_period).mean()
    cum_return = close / close.shift(n_period) - 1.0

    returns = close.pct_change()
    rolling_std = returns.rolling(disp_window, min_periods=disp_window).std()

    disp_threshold = rolling_std.rolling(
        percentile_window, min_periods=percentile_window
    ).quantile(disp_percentile / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["cum_return"] = cum_return
    out["rolling_std"] = rolling_std
    out["disp_threshold"] = disp_threshold

    return out


def generate_signals(df, n_period, disp_window, disp_percentile, percentile_window):
    ind = indicators(df, n_period, disp_window, disp_percentile, percentile_window)
    close = df["close"]

    trend_up = (close > ind["sma"]) & (ind["cum_return"] > 0)
    trend_down = (close < ind["sma"]) | (ind["cum_return"] < 0)
    dispersion_ok = ind["rolling_std"] < ind["disp_threshold"]

    entries = (trend_up & dispersion_ok).fillna(False)
    exits = trend_down.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits