import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "max_bars": (8, 48, "int"),
    "stop_pct": (0.004, 0.020, "float"),
}


def indicators(df, n, z_entry, max_bars, stop_pct):
    close = df["close"]
    sma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()
    z = (close - sma) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["bullish_bar"] = (df["close"] > df["open"]).astype(int)
    return out


def generate_signals(df, n, z_entry, max_bars, stop_pct):
    ind = indicators(df, n, z_entry, max_bars, stop_pct)
    z = ind["z"]
    close = df["close"]
    open_ = df["open"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    z_vals = z.values
    close_vals = close.values
    open_vals = open_.values

    for i in range(n_bars):
        zi = z_vals[i]
        ci = close_vals[i]

        if in_position:
            bars_in_trade += 1
            hit_mean = (not np.isnan(zi)) and (zi >= 0.0)
            hit_time = bars_in_trade >= max_bars
            hit_stop = ci < entry_price * (1.0 - stop_pct)

            if hit_mean or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if np.isnan(zi):
                continue
            oi = open_vals[i]
            condition = (zi < -z_entry) and (ci > oi)
            if condition:
                entries.iloc[i] = True
                in_position = True
                entry_price = ci
                bars_in_trade = 0

    return entries, exits