import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_bars": (10, 50, "int"),
    "lookback": (50, 200, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_cap": (0.8, 2.0, "float"),
    "tp_frac": (0.2, 1.0, "float"),
}


def indicators(df, n_bars, lookback, k, vol_cap, tp_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r = np.log(close / close.shift(n_bars))
    sd = r.rolling(lookback, min_periods=lookback).std()

    rng = high - low
    avg_range_recent = rng.rolling(n_bars, min_periods=n_bars).mean()
    avg_range_lookback = rng.rolling(lookback, min_periods=lookback).mean()
    vol_ratio = avg_range_recent / avg_range_lookback

    threshold = -k * sd

    out = pd.DataFrame(
        {
            "r": r,
            "sd": sd,
            "vol_ratio": vol_ratio,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bars, lookback, k, vol_cap, tp_frac):
    ind = indicators(df, n_bars, lookback, k, vol_cap, tp_frac)
    r = ind["r"]
    sd = ind["sd"]
    vol_ratio = ind["vol_ratio"]
    close = df["close"].values

    n = len(df)
    valid = r.notna() & sd.notna() & vol_ratio.notna()
    raw_entry_cond = ((r < -k * sd) & (vol_ratio <= vol_cap) & valid).values
    r_vals = r.values

    hold_max = 3 * n_bars

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_r_abs = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target = entry_price * (1.0 + tp_frac * entry_r_abs)
            if close[i] >= target or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
        else:
            if raw_entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_r_abs = abs(r_vals[i])
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s