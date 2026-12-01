import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_lb": (20, 100, "int"),
    "dip_lb": (3, 20, "int"),
    "dip_k": (0.5, 3.0, "float"),
    "vol_lb": (100, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_lb, dip_lb, dip_k, vol_lb, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_lb, min_periods=trend_lb).mean()
    dip_ret = close.pct_change(dip_lb)
    dip_std = dip_ret.rolling(vol_lb, min_periods=max(20, vol_lb // 5)).std()
    trend_up = (close > sma_trend).astype(float)
    dip_threshold = -dip_k * dip_std

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "dip_ret": dip_ret,
            "dip_std": dip_std,
            "dip_threshold": dip_threshold,
            "trend_up": trend_up,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_lb, dip_lb, dip_k, vol_lb, hold_max):
    ind = indicators(df, trend_lb, dip_lb, dip_k, vol_lb, hold_max)
    close = df["close"]

    trend_up = close > ind["sma_trend"]
    dip_signal = ind["dip_ret"] < ind["dip_threshold"]
    raw_entry = (trend_up & dip_signal).fillna(False).to_numpy(copy=True)

    n = len(df)
    close_vals = close.to_numpy(copy=True)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            ret_since_entry = close_vals[i] / entry_price - 1.0
            if ret_since_entry > 0.0 or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_price = 0.0
                continue

        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s