import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "L": (60, 200, "int"),
    "V": (20, 120, "int"),
    "vol_window": (250, 750, "int"),
    "exit_pct": (0.80, 0.97, "float"),
}


def indicators(df, L, V, vol_window, exit_pct):
    close = df["close"]

    ema = close.ewm(span=L, adjust=False).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=V, min_periods=V).std()

    vol_median = realized_vol.rolling(window=vol_window, min_periods=vol_window).median()
    vol_high_thresh = realized_vol.rolling(window=vol_window, min_periods=vol_window).quantile(exit_pct)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_high_thresh"] = vol_high_thresh
    return out


def generate_signals(df, L, V, vol_window, exit_pct):
    ind = indicators(df, L, V, vol_window, exit_pct)
    close = df["close"]

    ema = ind["ema"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    vol_high_thresh = ind["vol_high_thresh"]

    trend_up = close > ema
    low_vol = realized_vol < vol_median

    entries = trend_up & low_vol
    entries = entries.fillna(False)

    trend_down = close < ema
    high_vol = realized_vol > vol_high_thresh

    exits = trend_down | high_vol
    exits = exits.fillna(False)

    return entries, exits