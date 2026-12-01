import numpy as np
import pandas as pd

PARAM_SPACE = {
    "slope_bars": (20, 150, "int"),
    "slope_in": (0.03, 0.30, "float"),
    "slope_out": (-0.08, 0.05, "float"),
    "max_hold": (40, 260, "int"),
}


def _rolling_norm_slope(log_close, n):
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    vals = log_close.values
    out = np.full(len(vals), np.nan)

    for i in range(n - 1, len(vals)):
        window = vals[i - n + 1 : i + 1]
        y_mean = window.mean()
        slope = ((x - x_mean) * (window - y_mean)).sum() / x_var

        rets = np.diff(window)
        vol = rets.std(ddof=0)
        if vol <= 1e-12 or np.isnan(vol):
            out[i] = np.nan
        else:
            out[i] = slope / vol

    return pd.Series(out, index=log_close.index)


def indicators(df, slope_bars, slope_in, slope_out, max_hold):
    log_close = np.log(df["close"])
    norm_slope = _rolling_norm_slope(log_close, slope_bars)

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["norm_slope"] = norm_slope
    return out


def generate_signals(df, slope_bars, slope_in, slope_out, max_hold):
    ind = indicators(df, slope_bars, slope_in, slope_out, max_hold)
    norm_slope = ind["norm_slope"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    slope_vals = norm_slope.values

    for i in range(n):
        s = slope_vals[i]

        if in_position:
            bars_in_position += 1
            should_exit = False

            if not np.isnan(s) and s < slope_out:
                should_exit = True
            if bars_in_position >= max_hold:
                should_exit = True

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if not np.isnan(s) and s > slope_in:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits