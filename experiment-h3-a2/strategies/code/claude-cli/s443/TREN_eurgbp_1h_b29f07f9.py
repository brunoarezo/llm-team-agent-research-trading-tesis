import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "slope_window": (40, 400, "int"),
    "entry_tstat": (0.5, 3.5, "float"),
    "exit_tstat": (-1.0, 1.5, "float"),
    "exit_lookback": (8, 96, "int"),
}


def _rolling_slope_tstat(log_close, window):
    n = window
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    sxx = np.sum(x_centered ** 2)

    def calc(arr):
        if np.any(np.isnan(arr)):
            return np.nan, np.nan
        y = arr
        y_mean = y.mean()
        y_centered = y - y_mean
        sxy = np.sum(x_centered * y_centered)
        slope = sxy / sxx
        intercept = y_mean - slope * x_mean
        resid = y - (intercept + slope * x)
        sse = np.sum(resid ** 2)
        if n <= 2:
            return slope, np.nan
        dof = n - 2
        mse = sse / dof
        if mse <= 0 or sxx <= 0:
            se_slope = np.nan
        else:
            se_slope = math.sqrt(mse / sxx)
        if se_slope is np.nan or se_slope == 0 or np.isnan(se_slope):
            tstat = np.nan
        else:
            tstat = slope / se_slope
        return slope, tstat

    slopes = np.full(len(log_close), np.nan)
    tstats = np.full(len(log_close), np.nan)
    vals = log_close.values
    for i in range(n - 1, len(vals)):
        window_vals = vals[i - n + 1: i + 1]
        s, t = calc(window_vals)
        slopes[i] = s
        tstats[i] = t
    return slopes, tstats


def indicators(df, slope_window, entry_tstat, exit_tstat, exit_lookback):
    log_close = np.log(df["close"])
    slopes, tstats = _rolling_slope_tstat(log_close, int(slope_window))

    slope_series = pd.Series(slopes, index=df.index)
    tstat_series = pd.Series(tstats, index=df.index)

    exit_lookback_min = df["close"].shift(1).rolling(
        window=int(exit_lookback), min_periods=int(exit_lookback)
    ).min()

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["slope"] = slope_series
    out["slope_tstat"] = tstat_series
    out["exit_lookback_min"] = exit_lookback_min
    return out


def generate_signals(df, slope_window, entry_tstat, exit_tstat, exit_lookback):
    ind = indicators(df, slope_window, entry_tstat, exit_tstat, exit_lookback)

    tstat = ind["slope_tstat"]
    slope = ind["slope"]
    exit_lb_min = ind["exit_lookback_min"]

    entries = (tstat > entry_tstat) & (slope > 0) & tstat.notna()
    exits = ((tstat < exit_tstat) & tstat.notna()) | (
        (df["close"] < exit_lb_min) & exit_lb_min.notna()
    )

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits