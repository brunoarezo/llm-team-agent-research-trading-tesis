import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "reg_len": (10, 60, "int"),
    "t_entry": (1.0, 4.5, "float"),
    "t_exit": (-1.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _rolling_regression_tstat(log_close, reg_len):
    n = reg_len
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    sxx = np.sum(x_centered ** 2)

    values = log_close.values
    size = len(values)
    t_stats = np.full(size, np.nan)

    for i in range(n - 1, size):
        window = values[i - n + 1: i + 1]
        if np.any(np.isnan(window)):
            continue
        y_mean = window.mean()
        y_centered = window - y_mean
        sxy = np.sum(x_centered * y_centered)
        slope = sxy / sxx

        fitted = y_mean + slope * x_centered
        resid = window - fitted
        if n > 2:
            dof = n - 2
            ssr = np.sum(resid ** 2)
            sigma2 = ssr / dof
            se_slope = math.sqrt(sigma2 / sxx) if sigma2 > 0 and sxx > 0 else 0.0
            if se_slope > 0:
                t_stats[i] = slope / se_slope
            else:
                t_stats[i] = 0.0 if slope == 0 else np.sign(slope) * 1e6
        else:
            t_stats[i] = np.nan

    return pd.Series(t_stats, index=log_close.index)


def indicators(df, reg_len, t_entry, t_exit, hold_max):
    log_close = np.log(df["close"])
    t_stat = _rolling_regression_tstat(log_close, reg_len)

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["t_stat"] = t_stat
    return out


def generate_signals(df, reg_len, t_entry, t_exit, hold_max):
    ind = indicators(df, reg_len, t_entry, t_exit, hold_max)
    t_stat = ind["t_stat"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    t_vals = t_stat.values

    for i in range(n):
        t_val = t_vals[i]

        if in_position:
            bars_in_position += 1
            should_exit = False
            if not np.isnan(t_val) and t_val < t_exit:
                should_exit = True
            if bars_in_position >= hold_max:
                should_exit = True
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if not np.isnan(t_val) and t_val > t_entry:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits