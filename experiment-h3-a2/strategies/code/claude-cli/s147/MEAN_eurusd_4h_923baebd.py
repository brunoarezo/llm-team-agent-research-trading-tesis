import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "slope_n": (5, 30, "int"),
    "flat_thr": (0.1, 2.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, ma_n, z_entry, slope_n, flat_thr, max_hold):
    close = df["close"]

    ma = close.rolling(ma_n).mean()

    ret = close.pct_change()
    ret_std = ret.rolling(ma_n).std()
    dev_price = ret_std * ma.abs()

    lower_band = ma - z_entry * dev_price

    ma_shifted = ma.shift(slope_n)
    scale = dev_price * np.sqrt(float(slope_n))
    scale_safe = scale.replace(0.0, np.nan)
    slope = (ma - ma_shifted) / scale_safe

    is_flat = slope.abs() < flat_thr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dev_price"] = dev_price
    out["lower_band"] = lower_band
    out["slope"] = slope
    out["is_flat"] = is_flat
    return out


def generate_signals(df, ma_n, z_entry, slope_n, flat_thr, max_hold):
    ind = indicators(
        df,
        ma_n=ma_n,
        z_entry=z_entry,
        slope_n=slope_n,
        flat_thr=flat_thr,
        max_hold=max_hold,
    )

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    is_flat = ind["is_flat"]

    raw_entry = (close < lower_band) & is_flat
    cross_up = (close > ma) & (close.shift(1) <= ma.shift(1))

    raw_entry_vals = raw_entry.fillna(False).to_numpy()
    cross_up_vals = cross_up.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if cross_up_vals[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits